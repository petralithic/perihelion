//! lv2 sleeps and clocks (syscalls 141, 142, 144, 145 and 147), ported from
//! `runtime/syscalls/sys_timer.c`.
//!
//! [`usleep`] is a poll loop's pause as often as it is a sleep: a game's main thread waits for its
//! SPU jobs with thousands of 30 to 50 us sleeps a second. A host sleep that short overshoots by
//! half again, and every poll whose job lands early adds that to the frame, while spinning each
//! one to its deadline holds a CPU that the job may need. So a run of short sleeps from one call
//! site spins for its first `APH_USLEEP_SPIN_US` microseconds, and then really sleeps.
//!
//! The periodic timers (70 to 76) have no handler: see "Removed libraries" in
//! docs/ARCHITECTURE.md.

use std::cell::Cell;
use std::sync::OnceLock;
use std::time::Duration;

use super::cell::{EAGAIN, OK};
use crate::clock::{self, host_ns};

/// How long a run spins: always, or for its first this many microseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Spin {
    Always,
    For(u64),
}

impl Spin {
    /// `APH_USLEEP_SPIN_US` as C's `atol` reads it (0 when it is no number), negative for always;
    /// without it 100 on a CPU whose waits sleep early, and always on a bigger one.
    fn new(setting: Option<&str>, few_cpus: bool) -> Self {
        let us = setting.map_or(if few_cpus { 100 } else { -1 }, atol);
        u64::try_from(us).map_or(Self::Always, Self::For)
    }

    fn get() -> Self {
        static SPIN: OnceLock<Spin> = OnceLock::new();
        *SPIN.get_or_init(|| {
            let setting = std::env::var("APH_USLEEP_SPIN_US").ok();
            Self::new(setting.as_deref(), crate::cpu::few_cpus())
        })
    }
}

fn atol(s: &str) -> i64 {
    let s = s.trim_start();
    let (negative, digits) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let n = digits
        .bytes()
        .take_while(u8::is_ascii_digit)
        .fold(0i64, |n, d| {
            n.saturating_mul(10).saturating_add(i64::from(d - b'0'))
        });
    if negative { -n } else { n }
}

/// Short sleeps from one call site, each starting within [`Run::GAP`] of the last one's end.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Run {
    site: u32,
    first: u64,
    last: u64,
}

impl Run {
    const GAP: u64 = 200_000;

    /// Counts a sleep that starts at `now` (ns) into the run or starts a new one: whether it
    /// spins.
    const fn spins(&mut self, site: u32, now: u64, spin: Spin) -> bool {
        if site != self.site || now > self.last + Self::GAP {
            self.site = site;
            self.first = now;
        }
        match spin {
            Spin::Always => true,
            Spin::For(us) => now - self.first < us.saturating_mul(1000),
        }
    }
}

/// Sleeps `us` microseconds for the call site that returns to `site`.
pub fn usleep(us: u64, site: u32) {
    thread_local!(static RUN: Cell<Run> = const { Cell::new(Run { site: 0, first: 0, last: 0 }) });
    if us == 0 {
        return;
    }
    // The clocks stopped: a poll loop's short sleeps wait for the end of the pause as well.
    if us >= 1000 || clock::stopped() {
        let mark = clock::sleep_mark(Duration::from_micros(us));
        host::sleep(us);
        clock::sleep_out(mark);
        return;
    }
    let now = host_ns();
    let mut run = RUN.get();
    if run.spins(site, now, Spin::get()) {
        let deadline = now + us * 1000;
        run.last = deadline;
        RUN.set(run);
        while host_ns() < deadline {
            crate::platform::yield_now();
        }
    } else {
        host::sleep(us);
        run.last = host_ns();
        RUN.set(run);
    }
}

#[cfg(not(windows))]
mod host {
    /// To the end: a signal that arrives meanwhile does not cut it short.
    pub fn sleep(us: u64) {
        std::thread::sleep(super::Duration::from_micros(us));
    }
}

#[cfg(windows)]
mod host {
    //! Waitable timers, one of each kind kept per thread.
    use std::time::Instant;

    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, INFINITE, SetWaitableTimer,
        TIMER_ALL_ACCESS, WaitForSingleObject,
    };

    struct Timer(HANDLE);

    impl Timer {
        fn new(flags: u32) -> Self {
            // SAFETY: plain object creation; null on failure.
            Self(unsafe {
                CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), flags, TIMER_ALL_ACCESS)
            })
        }

        fn sleep(&self, t: super::Duration) {
            // In 100 ns, rounded up.
            let due = -i64::try_from(t.as_nanos().div_ceil(100)).unwrap_or(i64::MAX);
            // SAFETY: a live handle (or null, which fails) and a due time of our own.
            let set = !self.0.is_null()
                && unsafe {
                    SetWaitableTimer(self.0, &raw const due, 0, None, std::ptr::null(), 0) != 0
                };
            if set {
                // SAFETY: as above.
                unsafe { WaitForSingleObject(self.0, INFINITE) };
            } else {
                std::thread::sleep(t);
            }
        }
    }

    impl Drop for Timer {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: a handle this timer created.
                unsafe { CloseHandle(self.0) };
            }
        }
    }

    /// To the end: a timer now and then goes off a little early, which no PS3 sleep does.
    pub fn sleep(us: u64) {
        thread_local! {
            static COARSE: Timer = Timer::new(0);
            static FINE: Timer = Timer::new(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION);
        }
        let (start, asked) = (Instant::now(), super::Duration::from_micros(us));
        let mut left = asked;
        while !left.is_zero() {
            // What an early one leaves is short, and the coarse timer would make it a millisecond.
            let timer = if left.as_micros() >= 1000 {
                &COARSE
            } else {
                &FINE
            };
            timer.with(|t| t.sleep(left));
            left = asked.saturating_sub(start.elapsed());
        }
    }
}

/// `sys_time_get_timezone`: minutes east of UTC in standard time, and what daylight saving adds
/// now.
///
/// # Errors
/// `EAGAIN` when the host does not know.
#[cfg(not(windows))]
pub fn timezone() -> Result<[i32; 2], i32> {
    // SAFETY: a plain query.
    zone(unsafe { libc::time(std::ptr::null_mut()) }).ok_or(EAGAIN)
}

#[cfg(not(windows))]
fn zone(now: libc::time_t) -> Option<[i32; 2]> {
    // SAFETY: `tm` is plain data, valid as zeros.
    let mut local: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: two objects of our own.
    if unsafe { libc::localtime_r(&raw const now, &raw mut local) }.is_null() {
        return None;
    }
    let mut daylight = 0;
    if local.tm_isdst > 0 {
        // The same wall time in standard time: not every zone shifts by an hour.
        let mut standard = local;
        standard.tm_isdst = 0;
        // SAFETY: as above.
        let t = unsafe { libc::mktime(&raw mut standard) };
        if t == -1 {
            return None;
        }
        daylight = i32::try_from((t - now) / 60).ok()?;
    }
    let total = i32::try_from(local.tm_gmtoff / 60).ok()?;
    Some([total - daylight, daylight])
}

/// `sys_time_get_timezone`: minutes east of UTC in standard time, and what daylight saving adds
/// now.
///
/// # Errors
/// `EAGAIN` when the host does not know.
#[cfg(windows)]
pub fn timezone() -> Result<[i32; 2], i32> {
    use windows_sys::Win32::System::Time::{
        GetTimeZoneInformation, TIME_ZONE_ID_INVALID, TIME_ZONE_INFORMATION,
    };
    const DAYLIGHT: u32 = 2;
    // SAFETY: plain data, valid as zeros.
    let mut tz: TIME_ZONE_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: an out-parameter of our own.
    let id = unsafe { GetTimeZoneInformation(&raw mut tz) };
    if id == TIME_ZONE_ID_INVALID {
        return Err(EAGAIN);
    }
    // Biases are minutes west.
    let daylight = if id == DAYLIGHT {
        tz.StandardBias - tz.DaylightBias
    } else {
        0
    };
    Ok([-(tz.Bias + tz.StandardBias), daylight])
}

/// `sys_time_get_current_time`: seconds and nanoseconds since 1970.
#[must_use]
pub fn wall_clock() -> (u64, u32) {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or((0, 0), |d| (d.as_secs(), d.subsec_nanos()))
}

mod watch {
    //! What the usleep diagnostics see of each call. All off, a call costs one load.
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::fmt::Write;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Mutex, OnceLock, PoisonError};

    use super::super::cell::first;
    use crate::hle::guest;
    use crate::ppu::context::PpuContext;
    use crate::timeline;

    struct Settings {
        /// `PS3_POLLTOP=<seconds>`: every so often, the call sites that slept most often. A hung
        /// title is usually not blocked: its threads spin on usleep waiting for a flag, and this
        /// names the place.
        top_us: u64,
        /// `PS3_WAIT_OBJ=<return address>`: the first 8 sleeps from there, and
        /// `PS3_USLEEP_REGS=<return address>`: every 256th: the registers that may hold what the
        /// loop waits on, the memory they point at, and the callers.
        object: u32,
        object_often: u32,
        timeline: bool,
    }

    impl Settings {
        fn get() -> Option<&'static Self> {
            static S: OnceLock<Option<Settings>> = OnceLock::new();
            S.get_or_init(|| {
                let address = |name| {
                    std::env::var(name)
                        .ok()
                        .and_then(|v| {
                            u32::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()
                        })
                        .unwrap_or(0)
                };
                let seconds = std::env::var("PS3_POLLTOP").map_or(0, |v| super::atol(&v));
                let s = Self {
                    top_us: u64::try_from(seconds).unwrap_or(0) * 1_000_000,
                    object: address("PS3_WAIT_OBJ"),
                    object_often: address("PS3_USLEEP_REGS"),
                    timeline: timeline::on(),
                };
                (s.top_us != 0 || s.object != 0 || s.object_often != 0 || s.timeline).then_some(s)
            })
            .as_ref()
        }
    }

    /// One thread's consecutive sleeps from a site, as one `W` event of the timeline: site and
    /// length, recorded when the thread sleeps elsewhere.
    fn span(site: u32, us: u64) {
        thread_local!(static SPAN: Cell<(u32, u64, u64)> = const { Cell::new((0, 0, 0)) });
        let now = timeline::now_us();
        let (at, mut start, end) = SPAN.get();
        if site != at || now > end + 500 {
            if at != 0 {
                let us = u32::try_from(end - start).unwrap_or(u32::MAX);
                timeline::at(start, b'W', at, us);
            }
            start = now;
        }
        SPAN.set((site, start, now + us));
    }

    #[derive(Default)]
    struct Top {
        since: Option<u64>,
        /// Calls, microseconds and the first thread, by site.
        sites: HashMap<u32, (u32, u64, u64)>,
    }

    fn top(every: u64, site: u32, tid: u64, us: u64) {
        static TOP: OnceLock<Mutex<Top>> = OnceLock::new();
        let mut t = TOP
            .get_or_init(Mutex::default)
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let s = t.sites.entry(site).or_insert((0, 0, tid));
        s.0 += 1;
        s.1 += us;
        let now = timeline::now_us();
        if now - *t.since.get_or_insert(now) < every {
            return;
        }
        t.since = Some(now);
        let mut sites: Vec<_> = t.sites.drain().collect();
        drop(t);
        sites.sort_unstable_by_key(|s| std::cmp::Reverse(s.1.0));
        let mut out = format!("--- usleep poll sites (last {}s) ---\n", every / 1_000_000);
        for (site, (n, us, tid)) in sites.iter().take(8) {
            let _ = writeln!(
                out,
                "  {n:>8} calls  {:>6}ms slept  tid={tid:<3} lr=0x{site:08X}",
                us / 1000
            );
        }
        eprint!("{out}");
    }

    /// Guest addresses worth reading: small numbers are counts.
    fn pointer(ea: u32) -> bool {
        (0x1_0000..0x4000_0000).contains(&ea)
    }

    fn object(c: &PpuContext, us: u64) {
        #[allow(clippy::cast_possible_truncation, reason = "32-bit guest values")]
        let reg = |r: usize| c.gpr[r] as u32;
        #[allow(clippy::cast_possible_truncation, reason = "a 32-bit guest address")]
        let mut out = format!("[wait-obj] lr=0x{:08X} sleep={us}us", c.lr as u32);
        for r in [28, 29, 30, 31, 3] {
            let _ = write!(out, "  r{r}=0x{:08X}", reg(r));
            if pointer(reg(r)) {
                let words = [0, 4, 8, 12].map(|o| format!("{:08X}", guest::r32(reg(r) + o)));
                let _ = write!(out, "[{}]", words.join(" "));
            }
        }
        // Up the stack's back chain: each caller's saved LR is 16 bytes into its frame.
        out.push_str("  callers");
        let mut sp = reg(1);
        for _ in 0..3 {
            if !pointer(sp) {
                break;
            }
            sp = guest::r32(sp + 4);
            if pointer(sp) {
                let _ = write!(out, " {:08X}", guest::r32(sp + 20));
            }
        }
        eprintln!("{out}");
    }

    pub fn note(c: &PpuContext, us: u64) {
        static LOGGED: AtomicU32 = AtomicU32::new(0);
        #[allow(clippy::cast_possible_truncation, reason = "32-bit guest addresses")]
        let (lr, cia) = (c.lr as u32, c.cia as u32);
        if first(&LOGGED, 60) {
            eprintln!(
                "[WAIT] t={}us timer_usleep({us} us) lr=0x{lr:08X} cia=0x{cia:08X}",
                timeline::now_us()
            );
        }
        let Some(s) = Settings::get() else { return };
        if s.timeline {
            span(lr, us);
        }
        if s.top_us != 0 {
            top(s.top_us, lr, c.thread_id, us);
        }
        static OBJECTS: AtomicU32 = AtomicU32::new(0);
        static OFTEN: AtomicU32 = AtomicU32::new(0);
        if (s.object != 0 && s.object == lr && first(&OBJECTS, 8))
            || (s.object_often != 0
                && [lr, cia].contains(&s.object_often)
                && OFTEN.fetch_add(1, Ordering::Relaxed).is_multiple_of(256))
        {
            object(c, us);
        }
    }
}

pub mod ffi {
    //! The syscall handlers as `lv2_syscall_register` takes them.
    use super::super::cell::{EFAULT, Table, ret};
    use super::super::event_flag::ffi::w64;
    use super::{Duration, OK};
    use crate::clock::{self, TIMEBASE_HZ};
    use crate::hle::guest;
    use crate::ppu::context::PpuContext;

    /// Return addresses of a 100 ms sleep that waits for a game's sound streams to stop
    /// (A Crack in Time's `func_00997840`, 1.00 and 1.20): the loop re-checks a flag, and one
    /// poll that came too early held the main thread a whole 100 ms. It polls every 1 ms.
    /// To move to the game's project once the runtime has a hook for it.
    const STREAM_STOP_POLLS: [u32; 2] = [0x0099_986C, 0x0099_9E6C];

    /// `int64_t sys_timer_usleep(ppu_context*)`: r3 = microseconds.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_timer_usleep(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let mut us = c.arg64(0);
        super::watch::note(c, us);
        #[allow(clippy::cast_possible_truncation, reason = "a 32-bit guest address")]
        let site = c.lr as u32;
        if us == 100_000 && STREAM_STOP_POLLS.contains(&site) {
            us = 1000;
        }
        super::usleep(us, site);
        ret(OK)
    }

    /// `int64_t sys_timer_sleep(ppu_context*)`: r3 = seconds.
    ///
    /// # Safety
    /// As [`sys_timer_usleep`].
    pub unsafe extern "C" fn sys_timer_sleep(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let t = Duration::from_secs(u64::from(c.arg32(0)));
        let mark = clock::sleep_mark(t);
        super::host::sleep(u64::from(c.arg32(0)) * 1_000_000);
        clock::sleep_out(mark);
        ret(OK)
    }

    /// `int64_t sys_time_get_timezone(ppu_context*)`: r3, r4 = minutes out (s32*).
    ///
    /// # Safety
    /// As [`sys_timer_usleep`].
    pub unsafe extern "C" fn sys_time_get_timezone(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let out = [c.arg32(0), c.arg32(1)];
        if out.iter().any(|&ea| ea == 0 || ea > u32::MAX - 3) {
            return ret(EFAULT);
        }
        match super::timezone() {
            Ok(minutes) => {
                for (ea, m) in out.into_iter().zip(minutes) {
                    guest::wi32(ea, m);
                }
                0
            }
            Err(e) => ret(e),
        }
    }

    /// `int64_t sys_time_get_current_time(ppu_context*)`: r3 = seconds out (u64*), r4 =
    /// nanoseconds out (u64*).
    ///
    /// # Safety
    /// As [`sys_timer_usleep`].
    pub unsafe extern "C" fn sys_time_get_current_time(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let (s, ns) = super::wall_clock();
        for (ea, v) in [(c.arg32(0), s), (c.arg32(1), u64::from(ns))] {
            if ea != 0 {
                w64(ea, v);
            }
        }
        0
    }

    /// `int64_t sys_time_get_timebase_frequency(ppu_context*)`.
    ///
    /// # Safety
    /// None beyond the signature's.
    pub unsafe extern "C" fn sys_time_get_timebase_frequency(_: *mut PpuContext) -> i64 {
        TIMEBASE_HZ.cast_signed()
    }

    /// `void sys_timer_init(lv2_syscall_table*)`: registers the sleep and time calls.
    ///
    /// # Safety
    /// `tbl` is the dispatch table.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_timer_init(tbl: *mut Table) {
        // SAFETY: the caller's contract.
        let t = unsafe { &mut *tbl };
        t.set(141, sys_timer_usleep);
        t.set(142, sys_timer_sleep);
        t.set(144, sys_time_get_timezone);
        t.set(145, sys_time_get_current_time);
        t.set(147, sys_time_get_timebase_frequency);
    }
}

#[cfg(test)]
mod tests {
    use super::{Run, Spin, atol, usleep, wall_clock};
    use std::time::{Duration, Instant};

    #[test]
    fn the_spin_setting_reads_as_it_did() {
        assert_eq!(Spin::new(None, true), Spin::For(100));
        assert_eq!(Spin::new(None, false), Spin::Always);
        for (s, spin) in [
            ("0", Spin::For(0)),
            ("250", Spin::For(250)),
            (" +40us", Spin::For(40)),
            ("-1", Spin::Always),
            ("-2", Spin::Always),
            ("junk", Spin::For(0)),
            ("", Spin::For(0)),
        ] {
            assert_eq!(Spin::new(Some(s), true), spin, "{s:?}");
            assert_eq!(Spin::new(Some(s), false), spin, "{s:?}");
        }
        assert_eq!(atol("99999999999999999999"), i64::MAX);
    }

    #[test]
    fn a_run_spins_for_its_first_microseconds_only() {
        const US: u64 = 1000;
        let spin = Spin::For(100);
        let mut r = Run::default();
        let mut now = 10_000_000;
        let mut spun = Vec::new();
        for _ in 0..5 {
            spun.push(r.spins(7, now, spin));
            now += 40 * US;
            r.last = now;
            now += 5 * US;
        }
        assert_eq!(spun, [true, true, true, false, false]);
        assert!(r.spins(8, now, spin), "another site");
        r.last = now;
        assert!(r.spins(8, now + 99 * US, spin));
        assert!(
            !r.spins(8, now + 200 * US, spin),
            "the gap is still the run"
        );
        assert!(r.spins(8, now + 201 * US, spin), "past it is a new one");
        assert!(!Run::default().spins(1, now, Spin::For(0)));
        assert!(Run::default().spins(1, now, Spin::Always));
    }

    #[test]
    fn sleeps_last_at_least_what_was_asked() {
        for us in [30, 999, 1000, 3000] {
            for _ in 0..8 {
                let t = Instant::now();
                usleep(us, 0x1234);
                assert!(t.elapsed() >= Duration::from_micros(us), "{us} us");
            }
        }
        usleep(0, 0);
    }

    /// The Windows C answered the time since boot.
    #[test]
    fn the_current_time_is_the_wall_clock() {
        const Y2026: u64 = 1_767_225_600;
        let (s, ns) = wall_clock();
        assert!(s > Y2026 && ns < 1_000_000_000);
    }

    #[cfg(unix)]
    mod zones {
        use super::super::zone;

        const JANUARY: libc::time_t = 1_705_320_000;
        const JULY: libc::time_t = 1_721_044_800;

        /// Prints both offsets for the zone in `TZ`, for [`offsets_split_standard_and_daylight`].
        #[test]
        #[ignore = "run by the test below, in a process with its own TZ"]
        fn child() {
            println!("zones {:?} {:?}", zone(JANUARY), zone(JULY));
        }

        #[test]
        fn offsets_split_standard_and_daylight() {
            for (tz, january, july) in [
                ("UTC0", [0, 0], [0, 0]),
                ("PST8PDT,M3.2.0,M11.1.0", [-480, 0], [-480, 60]),
                ("NPT-5:45", [345, 0], [345, 0]),
                ("LHST-10:30LHDT-11,M10.1.0,M4.1.0", [630, 30], [630, 0]),
            ] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .env("TZ", tz)
                    .args(["--exact", "lv2::time::tests::zones::child"])
                    .args(["--ignored", "--nocapture"])
                    .output()
                    .unwrap();
                let out = String::from_utf8_lossy(&out.stdout).into_owned();
                let want = format!("zones Some({january:?}) Some({july:?})");
                assert!(out.contains(&want), "{tz}: wanted {want} in {out}");
            }
        }
    }
}
