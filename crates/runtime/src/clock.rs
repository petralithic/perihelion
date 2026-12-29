//! The clocks the guest reads, all from one monotonic host clock and one origin.
//!
//! Absolute host time is time since the *host* booted: after two weeks of uptime it is about 1.3
//! million seconds, where a 32-bit float only holds steps of an eighth of a second, and a game
//! that keeps a float clock animates in steps of that size. A PS3 counts from power-on, so the
//! guest's clocks count from its first read of one, 30 s in. The timebase,
//! `sys_time_get_system_time` and the audio and GCM timestamps all subtract
//! the same origin ([`epoch`]). `APH_GUEST_CLOCK=host` keeps absolute host time.
//!
//! [`timebase`] is the hot one: every `mftb` in lifted code, millions a second in some games.

use std::sync::atomic::{AtomicI32, AtomicPtr, AtomicU64, Ordering};
use std::time::Duration;

/// The PS3 timebase, in Hz.
pub const TIMEBASE_HZ: u64 = 79_800_000;
/// What a guest clock reads at its first use, in seconds.
const LEAD_S: u64 = 30;

/// `n` ticks of a `from` Hz clock as ticks of a `to` Hz one, without overflow.
#[inline]
const fn rescale(n: u64, from: u64, to: u64) -> u64 {
    (n / from) * to + (n % from) * to / from
}

#[cfg(windows)]
mod host {
    //! Ticks of `QueryPerformanceCounter`.
    use std::sync::atomic::{AtomicU64, Ordering};
    use windows_sys::Win32::System::Performance::{
        QueryPerformanceCounter, QueryPerformanceFrequency,
    };

    #[inline]
    pub fn ticks() -> u64 {
        let mut t = 0;
        // SAFETY: an out-parameter of our own.
        unsafe { QueryPerformanceCounter(&raw mut t) };
        t.cast_unsigned()
    }

    #[inline]
    pub fn hz() -> u64 {
        static HZ: AtomicU64 = AtomicU64::new(0);
        let hz = HZ.load(Ordering::Relaxed);
        if hz != 0 {
            return hz;
        }
        let mut f = 0;
        // SAFETY: as `ticks`.
        unsafe { QueryPerformanceFrequency(&raw mut f) };
        let hz = f.cast_unsigned().max(1);
        HZ.store(hz, Ordering::Relaxed);
        hz
    }
}

#[cfg(target_vendor = "apple")]
mod host {
    //! Nanoseconds of `mach_absolute_time`: `clock_gettime` costs several times as much here.
    use std::sync::atomic::{AtomicU64, Ordering};

    #[repr(C)]
    struct Ratio {
        numer: u32,
        denom: u32,
    }
    unsafe extern "C" {
        fn mach_absolute_time() -> u64;
        fn mach_timebase_info(info: *mut Ratio) -> i32;
    }

    /// Both halves of the ratio in one word, so a racing first reader sees a whole one.
    static RATIO: AtomicU64 = AtomicU64::new(0);
    /// Apple Silicon's 24 MHz clock: the compiler divides by a constant without a divide.
    const M_SERIES: u64 = 125 << 32 | 3;

    #[cold]
    fn read_ratio() -> u64 {
        let mut r = Ratio { numer: 1, denom: 1 };
        // SAFETY: an out-parameter of our own.
        unsafe { mach_timebase_info(&raw mut r) };
        let v = u64::from(r.numer) << 32 | u64::from(r.denom);
        RATIO.store(v, Ordering::Relaxed);
        v
    }

    #[inline]
    pub fn ticks() -> u64 {
        // SAFETY: a plain read of the clock.
        let t = unsafe { mach_absolute_time() };
        let mut ratio = RATIO.load(Ordering::Relaxed);
        if ratio == 0 {
            ratio = read_ratio();
        }
        if ratio == M_SERIES && t <= u64::MAX / 125 {
            return t * 125 / 3;
        }
        super::rescale(t, ratio & 0xFFFF_FFFF, ratio >> 32)
    }

    pub const fn hz() -> u64 {
        1_000_000_000
    }
}

#[cfg(not(any(windows, target_vendor = "apple")))]
mod host {
    //! Nanoseconds of `CLOCK_MONOTONIC`.
    #[inline]
    #[allow(
        clippy::cast_sign_loss,
        clippy::unnecessary_cast,
        clippy::useless_conversion,
        reason = "never negative; the field types differ by target"
    )]
    pub fn ticks() -> u64 {
        let mut t = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: an out-parameter of our own.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut t) };
        t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
    }

    pub const fn hz() -> u64 {
        1_000_000_000
    }
}

/// Where the guest's clocks stand, in one word so that no reader sees half a change: running,
/// their origin in host ticks; stopped ([`stop`]), [`STOPPED`] and the guest ticks they show.
static STATE: AtomicU64 = AtomicU64::new(UNSET);
const STOPPED: u64 = 1 << 63;
const UNSET: u64 = u64::MAX;
/// [`stop`] is reading the clock: what it shows is known in a moment.
const CHANGING: u64 = u64::MAX - 1;

#[cold]
fn set_origin() -> u64 {
    let absolute = std::env::var_os("APH_GUEST_CLOCK").is_some_and(|v| v == "host");
    let origin = if absolute {
        0
    } else {
        host::ticks().saturating_sub(LEAD_S * host::hz())
    };
    // The first caller's origin wins.
    STATE
        .compare_exchange(UNSET, origin, Ordering::Relaxed, Ordering::Relaxed)
        .map_or_else(|now| now, |_| origin)
}

#[inline]
fn state() -> u64 {
    let s = STATE.load(Ordering::Acquire);
    if s < CHANGING { s } else { settle() }
}

#[cold]
fn settle() -> u64 {
    loop {
        match STATE.load(Ordering::Acquire) {
            UNSET => return set_origin(),
            CHANGING => crate::platform::yield_now(),
            s => return s,
        }
    }
}

/// The guest clocks' reading, in host ticks since their origin.
#[inline]
fn guest_ticks() -> u64 {
    loop {
        let s = state();
        if s >= STOPPED {
            return s & !STOPPED;
        }
        let now = host::ticks().saturating_sub(s);
        // Stopped since: `now` may be later than what the clocks show from here on (this
        // thread can have lost its CPU for long between the two reads above).
        if STATE.load(Ordering::Acquire) == s {
            return now;
        }
    }
}

/// The origin, for the C that subtracts it from its own reading of the host clock. Stopped, the
/// origin moves with the host clock, so that reading stays put too.
fn epoch() -> u64 {
    let s = state();
    if s < STOPPED {
        s
    } else {
        host::ticks().saturating_sub(s & !STOPPED)
    }
}

/// Stops every guest clock where it is; false when they were stopped already. Only the thread
/// holding the world calls this and [`start`] ([`crate::world`]).
///
/// Readers wait out [`CHANGING`] and check after reading that the clocks still ran, so every
/// reading of a running clock is from before the one taken here.
pub(crate) fn stop() -> bool {
    let origin = state();
    if origin >= STOPPED {
        return false;
    }
    // SeqCst: the store is out before the clock is read.
    STATE.swap(CHANGING, Ordering::SeqCst);
    // A millisecond ahead: the TSC's estimate (Windows) may lead the clock read here a little.
    let shown = host::ticks().saturating_sub(origin) + host::hz() / 1000;
    STATE.store(STOPPED | shown, Ordering::Release);
    true
}

/// Starts the clocks again from what they show, however long they were stopped.
pub(crate) fn start() {
    let s = state();
    if s < STOPPED {
        return;
    }
    let run = || {
        let origin = host::ticks().saturating_sub(s & !STOPPED);
        STATE.store(origin, Ordering::Release);
    };
    #[cfg(all(windows, target_arch = "x86_64"))]
    tsc::restart(run);
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    run();
}

/// Nanoseconds on the host's monotonic clock.
#[must_use]
pub fn host_ns() -> u64 {
    rescale(host::ticks(), host::hz(), 1_000_000_000)
}

/// Not 0 while a GPU replay runs a pass: the time that pass had in the recorded run, so that the
/// walker's time-outs come out as they did.
pub static REPLAY_MS: AtomicU64 = AtomicU64::new(0);

/// Milliseconds for the runtime's own time-outs. Not [`host_ns`]'s clock on a Mac, which stands
/// still while the machine sleeps.
#[must_use]
pub fn ms() -> u64 {
    match REPLAY_MS.load(Ordering::Relaxed) {
        0 => us() / 1000,
        replay => replay,
    }
}

/// Microseconds for profiling: one origin for C and Rust, that of `ps3_ftrace.h`.
#[must_use]
pub fn us() -> u64 {
    #[cfg(windows)]
    let us = rescale(host::ticks(), host::hz(), 1_000_000);
    #[cfg(not(windows))]
    let us = crate::ftrace::now() / 1000;
    us
}

/// Guest clock microseconds: `sys_time_get_system_time`.
#[must_use]
pub fn guest_us() -> u64 {
    rescale(guest_ticks(), host::hz(), 1_000_000)
}

/// Whether the guest's clocks are stopped.
#[inline]
pub(crate) fn stopped() -> bool {
    let s = STATE.load(Ordering::Acquire);
    s >= STOPPED && s != UNSET
}

/// Nanoseconds on the guest's clock.
pub fn guest_ns() -> u64 {
    rescale(guest_ticks(), host::hz(), 1_000_000_000)
}

/// When a guest's timed wait ends, on the guest's clock: a wait under way when the clocks stop
/// ([`crate::world`]) has as much left when they start again, so no time-out comes of a pause.
#[derive(Clone, Copy, Debug)]
pub struct Deadline(u64);

impl Deadline {
    /// How long a wait parks at a time while the clocks stand still. Its own time left may be
    /// microseconds, and it would spin; after the pause it ends at most this late.
    const LOOK: Duration = Duration::from_millis(5);

    /// `None` when that is past what the clock counts to.
    #[must_use]
    pub fn after(t: Duration) -> Option<Self> {
        let ns = u64::try_from(t.as_nanos()).ok()?;
        guest_ns().checked_add(ns).map(Self)
    }

    /// How long to park for before asking again; `None` once it has passed.
    #[must_use]
    pub fn left(self) -> Option<Duration> {
        let left = self.0.checked_sub(guest_ns()).filter(|&ns| ns != 0)?;
        let left = Duration::from_nanos(left);
        Some(if stopped() {
            left.max(Self::LOOK)
        } else {
            left
        })
    }
}

/// After a sleep on the host's clock that began at `mark` ([`sleep_mark`]) and was to last `t`:
/// sleeps what the guest's clock says is left when the clocks stopped meanwhile.
pub fn sleep_out(mark: SleepMark) {
    if STATE.load(Ordering::Acquire) == mark.state {
        return;
    }
    while let Some(left) = mark.end.and_then(Deadline::left) {
        std::thread::sleep(left);
    }
}

/// Where the guest's clocks stood when a sleep began.
#[derive(Clone, Copy, Debug)]
pub struct SleepMark {
    state: u64,
    end: Option<Deadline>,
}

#[must_use]
pub fn sleep_mark(t: Duration) -> SleepMark {
    SleepMark {
        state: state(),
        end: Deadline::after(t),
    }
}

/// SPU lanes asleep on a lock line, and the call that wakes any whose line has changed
/// (`spu_channels.c`, `spu_lr_kick`). A PPU thread waiting on SPU work reads the timebase in its
/// loop, so this is where it can hand a job posted by a plain store to a lane that would
/// otherwise sleep out its timeout.
#[allow(non_upper_case_globals, reason = "the C name")]
#[unsafe(no_mangle)]
pub static g_spu_lr_parked: AtomicI32 = AtomicI32::new(0);
/// `void (*)(void)`, null until the SPU runtime sets it, before any lane counts as parked.
#[allow(non_upper_case_globals, reason = "the C name")]
#[unsafe(no_mangle)]
pub static g_spu_lr_kick: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

#[cold]
fn kick_parked_lanes() {
    let f = g_spu_lr_kick.load(Ordering::Acquire);
    if !f.is_null() {
        // SAFETY: the only values stored are null and a `void (*)(void)`.
        unsafe { std::mem::transmute::<*mut (), extern "C" fn()>(f)() }
    }
}

/// The PPU timebase (`mftb`).
#[inline]
#[must_use]
pub fn timebase() -> u64 {
    if g_spu_lr_parked.load(Ordering::Relaxed) > 0 {
        kick_parked_lanes();
    }
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        tsc::timebase()
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    rescale(guest_ticks(), host::hz(), TIMEBASE_HZ)
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod tsc {
    //! The timebase off the TSC. QPC and two 64-bit divisions a read were a tenth of a main
    //! thread that reads it 7 million times a second. With an invariant TSC, which QPC itself
    //! runs on, a read is the TSC scaled by a ratio measured against QPC: calibrated over the
    //! first 50 ms, re-anchored on a QPC reading once a second over an ever longer baseline, and
    //! never stepping back. `PS3_TB_QPC=1` reads QPC every time.
    use super::{Ordering, STATE, STOPPED, TIMEBASE_HZ, guest_ticks, host, rescale};
    use std::arch::x86_64::{__cpuid, _rdtsc};
    use std::sync::atomic::{AtomicU64, AtomicUsize};
    use std::sync::{Mutex, OnceLock, PoisonError};

    /// timebase = `tb` + (TSC - `tsc`) * `mul` / 2^32
    struct Anchor {
        tsc: AtomicU64,
        tb: AtomicU64,
        mul: AtomicU64,
    }
    static ANCHORS: [Anchor; 2] = [const {
        Anchor {
            tsc: AtomicU64::new(0),
            tb: AtomicU64::new(0),
            mul: AtomicU64::new(0),
        }
    }; 2];
    const NONE: usize = usize::MAX;
    /// The anchor in use. Release when set, so its reader sees the anchor's fields; the other
    /// one is rewritten a second later at the earliest.
    static CURRENT: AtomicUsize = AtomicUsize::new(NONE);
    /// The TSC at which to anchor again.
    static NEXT: AtomicU64 = AtomicU64::new(0);
    /// The first (TSC, QPC ticks from the epoch) pair, and the lock to anchor under.
    static BASE: Mutex<Option<(u64, u64)>> = Mutex::new(None);

    #[inline]
    fn read_tsc() -> u64 {
        // SAFETY: every x86-64 has the instruction.
        unsafe { _rdtsc() }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation, reason = "decades of ticks fit")]
    fn at(a: &Anchor, tsc: u64) -> u64 {
        // The CPU may read the TSC before it loads which anchor to use, so another thread's new
        // anchor can be a little ahead of this reading. Wrapped round, that was a jump of 195
        // years; the C had it too.
        let since = tsc.saturating_sub(a.tsc.load(Ordering::Relaxed));
        let mul = a.mul.load(Ordering::Relaxed);
        a.tb.load(Ordering::Relaxed) + ((u128::from(since) * u128::from(mul)) >> 32) as u64
    }

    #[inline]
    pub fn timebase() -> u64 {
        loop {
            let state = STATE.load(Ordering::Acquire);
            if state >= STOPPED {
                return rescale(guest_ticks(), host::hz(), TIMEBASE_HZ);
            }
            let tb = running();
            // As in [`guest_ticks`]: a reading from after the clocks stopped is none.
            if STATE.load(Ordering::Acquire) == state {
                return tb;
            }
        }
    }

    #[inline]
    fn running() -> u64 {
        let i = CURRENT.load(Ordering::Acquire);
        if let Some(a) = ANCHORS.get(i) {
            let tsc = read_tsc();
            if tsc < NEXT.load(Ordering::Relaxed) {
                return at(a, tsc);
            }
        }
        anchor()
    }

    /// Starts the clocks with `run` and forgets the anchors, which count the time they stood
    /// still. The lock keeps an anchor from being made out of both sides of it.
    pub fn restart(run: impl FnOnce()) {
        let mut base = BASE.lock().unwrap_or_else(PoisonError::into_inner);
        *base = None;
        CURRENT.store(NONE, Ordering::Release);
        run();
    }

    fn usable() -> bool {
        static OK: OnceLock<bool> = OnceLock::new();
        *OK.get_or_init(|| {
            __cpuid(0x8000_0000).eax >= 0x8000_0007
                && __cpuid(0x8000_0007).edx & (1 << 8) != 0
                && std::env::var_os("PS3_TB_QPC").is_none()
        })
    }

    #[cold]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "ratios near 1 and one second"
    )]
    fn anchor() -> u64 {
        let before = STATE.load(Ordering::Acquire);
        let qpc = guest_ticks();
        let tsc = read_tsc();
        let hz = host::hz();
        let tb = rescale(qpc, hz, TIMEBASE_HZ);
        if !usable() {
            return tb;
        }
        let current = CURRENT.load(Ordering::Acquire);
        let estimate = ANCHORS.get(current).map(|a| at(a, tsc));
        // Another thread is at it.
        let Ok(mut base) = BASE.try_lock() else {
            return estimate.unwrap_or(tb);
        };
        // Stopped, or started again since the readings above: they are no pair to measure by.
        if before >= STOPPED || STATE.load(Ordering::Acquire) != before {
            return tb;
        }
        let Some((tsc0, qpc0)) = *base else {
            *base = Some((tsc, qpc));
            return tb;
        };
        let (dq, dt) = (qpc.saturating_sub(qpc0), tsc.saturating_sub(tsc0));
        if dq < hz / 20 || dt == 0 {
            return tb;
        }
        let now = estimate.map_or(tb, |e| e.max(tb));
        let mul = (u128::from(tb - rescale(qpc0, hz, TIMEBASE_HZ)) << 32) / u128::from(dt);
        let next = usize::from(current == 0);
        let a = &ANCHORS[next];
        a.tsc.store(tsc, Ordering::Relaxed);
        a.tb.store(now, Ordering::Relaxed);
        a.mul.store(mul as u64, Ordering::Relaxed);
        let second = u128::from(dt) * u128::from(hz) / u128::from(dq);
        NEXT.store(tsc + second as u64, Ordering::Relaxed);
        CURRENT.store(next, Ordering::Release);
        now
    }
}

pub mod named;

pub mod ffi {
    //! The clocks under the names lifted code and the C libraries call.

    /// `uint64_t ppu_timebase_now(void)`: every lifted `mftb` and `mftbu`.
    #[unsafe(no_mangle)]
    pub extern "C" fn ppu_timebase_now() -> u64 {
        super::timebase()
    }

    /// `uint64_t host_monotonic_ns(void)`.
    #[cfg(not(windows))]
    #[unsafe(no_mangle)]
    pub extern "C" fn host_monotonic_ns() -> u64 {
        super::host::ticks()
    }

    /// `uint64_t ps3_guest_clock_epoch_ns(void)`: the origin, in [`host_monotonic_ns`].
    #[cfg(not(windows))]
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_guest_clock_epoch_ns() -> u64 {
        super::epoch()
    }

    /// `uint64_t ps3_guest_clock_ns(void)`: nanoseconds since the origin.
    #[cfg(not(windows))]
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_guest_clock_ns() -> u64 {
        super::guest_ticks()
    }

    /// `uint64_t ps3_guest_clock_epoch_qpc(void)`: the origin, in QPC ticks.
    #[cfg(windows)]
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_guest_clock_epoch_qpc() -> u64 {
        super::epoch()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Deadline, LEAD_S, TIMEBASE_HZ, epoch, guest_ticks, guest_us, host, rescale, start, stop,
        timebase,
    };
    use std::time::{Duration, Instant};

    #[test]
    fn rescaling_is_exact_and_does_not_overflow() {
        assert_eq!(rescale(3, 3, TIMEBASE_HZ), TIMEBASE_HZ);
        // A year of nanoseconds.
        let year = 365 * 86_400;
        assert_eq!(
            rescale(year * 1_000_000_000, 1_000_000_000, TIMEBASE_HZ),
            year * TIMEBASE_HZ
        );
        assert_eq!(rescale(999, 1000, 1_000_000), 999_000);
    }

    #[test]
    fn the_clocks_agree_run_at_the_hosts_rate_and_never_step_back() {
        let _one = crate::world::test_lock();
        let mut last = timebase();
        for _ in 0..200_000 {
            let now = timebase();
            assert!(now >= last);
            last = now;
        }
        let (i0, tb0, us0) = (Instant::now(), timebase(), guest_us());
        std::thread::sleep(Duration::from_millis(150));
        let (tb1, us1, real) = (timebase(), guest_us(), i0.elapsed().as_micros());
        for (what, us) in [
            ("timebase", rescale(tb1 - tb0, TIMEBASE_HZ, 1_000_000)),
            ("system time", us1 - us0),
        ] {
            assert!(
                u128::from(us).abs_diff(real) < 5000,
                "{what}: {us} us of {real}"
            );
        }
        // One origin: the two read the same time.
        let (a, tb, b) = (guest_us(), timebase(), guest_us());
        let us = rescale(tb, TIMEBASE_HZ, 1_000_000);
        assert!((a - 1000..=b + 1000).contains(&us), "{a} {us} {b}");
    }

    #[test]
    fn the_guest_starts_thirty_seconds_in() {
        let _one = crate::world::test_lock();
        let up = host::ticks() / host::hz();
        if up > LEAD_S + 3600 {
            assert!(guest_us() < up * 1_000_000 - 1_000_000);
        }
        assert!(guest_ticks() >= LEAD_S.min(up) * host::hz());
    }

    /// Stopped, every clock shows one time; started, they go on from it, and no thread reading
    /// all along ever sees one step back or jump by the time they stood still.
    #[test]
    fn stopped_clocks_stand_still_and_go_on_from_there() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let _one = crate::world::test_lock();
        let done = AtomicBool::new(false);
        std::thread::scope(|t| {
            let readers: Vec<_> = (0..3)
                .map(|_| {
                    t.spawn(|| {
                        let (mut last, mut worst) = (timebase(), 0);
                        while !done.load(Ordering::Relaxed) {
                            let now = timebase();
                            assert!(now >= last, "stepped back by {}", last - now);
                            worst = worst.max(now - last);
                            last = now;
                        }
                        rescale(worst, TIMEBASE_HZ, 1000)
                    })
                })
                .collect();
            for _ in 0..5 {
                assert!(stop() && !stop(), "stopped once");
                let (tb, us) = (timebase(), guest_us());
                std::thread::sleep(Duration::from_millis(300));
                assert_eq!((timebase(), guest_us()), (tb, us));
                assert!((host::ticks() - epoch()).abs_diff(guest_ticks()) < host::hz() / 1000);
                start();
                let on = rescale(timebase() - tb, TIMEBASE_HZ, 1000);
                assert!(on < 100, "jumped {on} ms");
                std::thread::sleep(Duration::from_millis(20));
                assert!(timebase() > tb);
            }
            done.store(true, Ordering::Relaxed);
            for r in readers {
                let worst = r.join().expect("a reader");
                assert!(worst < 250, "a reader saw a {worst} ms jump");
            }
        });
    }

    /// A pause in the middle of timed waits: none of them ends because of it, and each ends
    /// about when its time is up afterwards.
    #[test]
    fn a_timed_wait_outlasts_a_pause() {
        use std::sync::atomic::{AtomicU32, Ordering};
        let _one = crate::world::test_lock();
        let wait = Duration::from_millis(120);
        let done = AtomicU32::new(0);
        std::thread::scope(|t| {
            let spawn = |f: fn(Duration)| {
                let done = &done;
                t.spawn(move || {
                    f(wait);
                    done.fetch_add(1, Ordering::Relaxed);
                    Instant::now()
                })
            };
            let waits = [
                spawn(|d| {
                    let end = Deadline::after(d);
                    while let Some(left) = end.and_then(Deadline::left) {
                        std::thread::park_timeout(left);
                    }
                }),
                spawn(|d| {
                    let us = u64::try_from(d.as_micros()).unwrap();
                    crate::lv2::time::usleep(us, 1);
                }),
            ];
            std::thread::sleep(Duration::from_millis(40));
            assert!(stop());
            std::thread::sleep(Duration::from_millis(400));
            assert_eq!(done.load(Ordering::Relaxed), 0, "ended in the pause");
            start();
            let on = Instant::now();
            for w in waits {
                let took = w.join().expect("a wait").duration_since(on);
                assert!(took > Duration::from_millis(30), "too early: {took:?}");
                assert!(took < Duration::from_millis(400), "too late: {took:?}");
            }
        });
    }
}
