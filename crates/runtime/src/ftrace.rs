//! `PS3_FTRACE`: a timeline of who waits for whom, frame by frame.
//!
//! `PS3_FTRACE=<start s>:<seconds>:<path>` records spans from the system calls, the SPU channel
//! waits and the RSX for that long, from `start` after the first hook ran (about boot), and
//! writes them to `path` as text for `tools/ftrace_report.py`:
//!
//! ```text
//! # ps3_ftrace start_us=<n> end_us=<n> spans=<n> dropped=<n>
//! T <tid> <name>
//! <kind> <who> <a hex> <b hex> <t0 us> <t1 us>
//! ```
//!
//! A profile says where CPU time goes, not why a frame takes 130 ms when no thread is busy for
//! that long: the PPU waits for SPU tasks that wait for the RSX that waits for the GPU.
//!
//! `PS3_FTRACE_MIN_US` is the shortest span kept (20), `PS3_FTRACE_MERGE_US` how close one
//! thread's sleeps from one place are to become one span (300), `PS3_FTRACE_CAP` how many spans
//! are kept (4M, 128 MB, allocated only when recording).

use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

#[derive(Clone, Copy)]
struct Rec {
    t0: u64,
    t1: u64,
    a: u32,
    b: u32,
    who: u32,
    kind: u32,
}

impl Rec {
    #[cfg(test)]
    const NONE: Self = Self {
        t0: 0,
        t1: 0,
        a: 0,
        b: 0,
        who: 0,
        kind: 0,
    };
}

/// Threads the timeline keeps names for, and the room for each.
const TIDS: usize = 256;
const NAME: usize = 28;

/// A thread's run of sleeps being merged into one span.
#[derive(Clone, Copy)]
struct Sleeps {
    t0: u64,
    t1: u64,
    lr: u32,
    n: u32,
}

impl Sleeps {
    const fn span(&self, who: u32) -> Rec {
        Rec {
            t0: self.t0,
            t1: self.t1,
            a: self.n,
            b: self.lr,
            who,
            kind: USLEEP,
        }
    }

    /// One more sleep: true when it goes on the run, which it does from the same call site at
    /// most `merge` ns after the last.
    const fn join(&mut self, lr: u32, t0: u64, t1: u64, merge: u64) -> bool {
        let joins = self.n != 0 && self.lr == lr && t0.saturating_sub(self.t1) <= merge;
        if joins {
            self.t1 = t1;
            self.n += 1;
        }
        joins
    }
}

struct State {
    on: i32,
    dumped: i32,
    n: u32,
    cap: u32,
    dropped: u32,
    base: u64,
    start: u64,
    end: u64,
    min: u64,
    merge: u64,
    buf: *mut Rec,
    path: [u8; 1024],
    sleeps: [Sleeps; TIDS],
    names: [[u8; NAME]; TIDS],
}

/// Span kinds, and what `who`, `a` and `b` are: a system call's thread, number and caller; a sleep's
/// thread, how many, and caller; the RSX's label offset and value; whether a drain ended on an
/// acquire; a flip's buffer; an import's thread, number and caller.
pub const SYSCALL: u32 = 1;
pub const USLEEP: u32 = 2;
pub const SEMA: u32 = 5;
pub const DRAIN: u32 = 7;
pub const FLIP_FIFO: u32 = 8;
pub const FLIP_REQ: u32 = 9;
pub const HLE: u32 = 15;

/// `on`: 0 before the first hook, 1 while it reads the switches, then one of these two.
const ON: i32 = 2;
const OFF: i32 = 3;

fn on_cell() -> &'static AtomicI32 {
    // SAFETY: `on` is an aligned int, only touched atomically.
    unsafe { AtomicI32::from_ptr(&raw mut (*state::get()).on) }
}

/// True while spans are being recorded: one relaxed load once the first hook has run.
#[inline]
#[must_use]
pub fn on() -> bool {
    match on_cell().load(Ordering::Relaxed) {
        ON => true,
        0 => init(),
        _ => false,
    }
}

/// When the first hook ran, in nanoseconds on the monotonic clock; 0 before.
#[cfg(unix)]
pub fn base() -> u64 {
    // SAFETY: an aligned word; at worst read before the first hook sets it.
    unsafe { (&raw const (*state::get()).base).read_volatile() }
}

/// `<start s>:<seconds>:<path>`.
fn parse(text: &str) -> Option<(f64, f64, &str)> {
    let (start, rest) = text.split_once(':')?;
    let (secs, path) = rest.split_once(':')?;
    let (start, secs) = (start.trim().parse().ok()?, secs.trim().parse().ok()?);
    (secs > 0.0 && !path.is_empty()).then_some((start, secs, path))
}

/// The first hook: reads the switches once. Others see "off" meanwhile, which only loses spans
/// before the window.
#[cold]
fn init() -> bool {
    if let Err(now) = on_cell().compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire) {
        return now == ON;
    }
    let recording = std::env::var("PS3_FTRACE").is_ok_and(|e| !e.is_empty() && set_up(&e));
    on_cell().store(if recording { ON } else { OFF }, Ordering::Release);
    recording
}

fn set_up(text: &str) -> bool {
    let Some((start, secs, path)) = parse(text) else {
        eprintln!("[ftrace] PS3_FTRACE=<start s>:<seconds>:<path>, got '{text}'");
        return false;
    };
    let number = |name: &str, otherwise: u64| {
        std::env::var(name).map_or(otherwise, |v| v.trim().parse().unwrap_or(0))
    };
    let cap = u32::try_from(number("PS3_FTRACE_CAP", 4 << 20)).unwrap_or(u32::MAX);
    // Zeroed by the system, so pages no span reaches take no memory. It stays for good.
    let spans = match std::alloc::Layout::array::<Rec>(cap as usize) {
        // SAFETY: not of size 0. All zeroes is a span without a kind.
        Ok(l) if l.size() != 0 => unsafe { std::alloc::alloc_zeroed(l) }.cast::<Rec>(),
        _ => std::ptr::null_mut(),
    };
    if spans.is_null() {
        eprintln!("[ftrace] no memory for {cap} spans");
        return false;
    }
    let s = state::get();
    // SAFETY: this thread took `on` from 0 to 1, so it alone has the state until the release
    // store after this; the names are other fields.
    unsafe {
        let len = path.len().min((*s).path.len() - 1);
        (&mut (*s).path)[..len].copy_from_slice(&path.as_bytes()[..len]);
        (*s).path[len] = 0;
        (*s).min = number("PS3_FTRACE_MIN_US", 20).saturating_mul(1000);
        (*s).merge = number("PS3_FTRACE_MERGE_US", 300).saturating_mul(1000);
        (*s).buf = spans;
        (*s).cap = cap;
        (*s).base = now();
        (*s).start = (*s).base.saturating_add(nanos(start));
        (*s).end = (*s).start.saturating_add(nanos(secs));
        #[cfg(not(target_family = "wasm"))]
        atexit(at_exit);
    }
    eprintln!("[ftrace] recording {secs:.1} s from t={start:.1} s into {path}");
    true
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a time the user wrote, below zero taken as zero"
)]
fn nanos(secs: f64) -> u64 {
    (secs * 1e9) as u64
}

#[cfg(not(target_family = "wasm"))]
unsafe extern "C" {
    /// The C library's, which `libc` leaves out for Windows.
    fn atexit(f: extern "C" fn()) -> std::ffi::c_int;
}

#[cfg(not(target_family = "wasm"))]
extern "C" fn at_exit() {
    dump();
}

/// Writes the file, once.
#[cold]
fn dump() {
    let s = state::get();
    // SAFETY: the switches and the buffer were written before `on` became `ON`, and only a
    // recording state gets here. The rest is atomic, or as `name` and `usleep` say.
    unsafe {
        if AtomicI32::from_ptr(&raw mut (*s).dumped).swap(1, Ordering::AcqRel) != 0 {
            return;
        }
        on_cell().store(OFF, Ordering::Release);
        // The runs of sleeps still open; their threads may be in them.
        let sleeps = (&raw const (*s).sleeps).read();
        for (tid, u) in (0..).zip(&sleeps).filter(|(_, u)| u.n != 0) {
            let i = AtomicU32::from_ptr(&raw mut (*s).n).fetch_add(1, Ordering::Relaxed);
            if i >= (*s).cap {
                break;
            }
            (*s).buf.add(i as usize).write(u.span(tid));
        }
        let n = AtomicU32::from_ptr(&raw mut (*s).n)
            .load(Ordering::Acquire)
            .min((*s).cap);
        let text = |b: &[u8]| {
            let len = b.iter().position(|&c| c == 0).unwrap_or(b.len());
            String::from_utf8_lossy(&b[..len]).into_owned()
        };
        let path = text(&(&raw const (*s).path).read());
        let names = (&raw const (*s).names).read().map(|n| text(&n));
        let file = File {
            base: (*s).base,
            window: ((*s).start, (*s).end),
            dropped: (*s).dropped,
            names: &names,
            spans: std::slice::from_raw_parts((*s).buf, n as usize),
        };
        let wrote =
            std::fs::File::create(&path).and_then(|f| file.write(&mut std::io::BufWriter::new(f)));
        match wrote {
            Ok(()) => eprintln!(
                "[ftrace] wrote {n} spans ({} dropped) to {path}",
                file.dropped
            ),
            Err(e) => eprintln!("[ftrace] cannot write {path}: {e}"),
        }
    }
}

/// What the file holds.
struct File<'a> {
    base: u64,
    window: (u64, u64),
    dropped: u32,
    names: &'a [String],
    spans: &'a [Rec],
}

impl File<'_> {
    fn write(&self, f: &mut impl std::io::Write) -> std::io::Result<()> {
        #[allow(clippy::cast_precision_loss, reason = "microseconds to print")]
        let us = |t: u64| t.wrapping_sub(self.base).cast_signed() as f64 / 1e3;
        writeln!(
            f,
            "# ps3_ftrace start_us={:.3} end_us={:.3} spans={} dropped={}",
            us(self.window.0),
            us(self.window.1),
            self.spans.len(),
            self.dropped
        )?;
        for (tid, name) in self.names.iter().enumerate().filter(|(_, n)| !n.is_empty()) {
            writeln!(f, "T {tid} {name}")?;
        }
        // A span claimed but not yet written has no kind.
        for r in self.spans.iter().filter(|r| r.kind != 0) {
            let (t0, t1) = (us(r.t0), us(r.t1));
            writeln!(
                f,
                "{} {} {:x} {:x} {t0:.3} {t1:.3}",
                r.kind, r.who, r.a, r.b
            )?;
        }
        f.flush()
    }
}

/// Monotonic nanoseconds, the clock the C hooks use.
#[must_use]
pub fn now() -> u64 {
    #[cfg(unix)]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: a valid out-pointer.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut ts) };
        #[allow(clippy::useless_conversion, reason = "tv_nsec is 32-bit on wasm32")]
        let nsec = u64::from(ts.tv_nsec.cast_unsigned());
        ts.tv_sec.cast_unsigned() * 1_000_000_000 + nsec
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Performance::{
            QueryPerformanceCounter, QueryPerformanceFrequency,
        };
        let (mut c, mut f) = (0i64, 0i64);
        // SAFETY: valid out-pointers.
        unsafe {
            QueryPerformanceCounter(&raw mut c);
            QueryPerformanceFrequency(&raw mut f);
        }
        // The header's formula, so Rust and C spans share one time base.
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "the C header's conversion, kept so both sides agree"
        )]
        let ns = (c as f64 * 1e9 / f as f64) as u64;
        ns
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::sync::OnceLock;
        use std::time::Instant;
        static T0: OnceLock<Instant> = OnceLock::new();
        T0.get_or_init(Instant::now).elapsed().as_nanos() as u64
    }
}

/// Whether a span this long, in nanoseconds, is kept.
pub fn long_enough(ns: u64) -> bool {
    // SAFETY: `min` is written before `on` became `ON`.
    on() && ns >= unsafe { (*state::get()).min }
}

/// [`span`] for spans at least `PS3_FTRACE_MIN_US` long. The first past the window's end
/// writes the file.
pub fn span(kind: u32, who: u32, a: u32, b: u32, t0: u64, t1: u64) {
    if !on() {
        return;
    }
    // SAFETY: `min` is written before `on` became `ON`.
    if t1 - t0 >= unsafe { (*state::get()).min } {
        keep(Rec {
            t0,
            t1,
            a,
            b,
            who,
            kind,
        });
    }
}

/// A span however short, while recording.
fn keep(r: Rec) {
    let s = state::get();
    // SAFETY: the window fields are written once before `on` became `ON` (a release store, and
    // this thread saw it); `n` and `dropped` are only touched atomically.
    unsafe {
        if r.t1 < (*s).start {
            return;
        }
        if r.t0 > (*s).end {
            return dump();
        }
        let i = AtomicU32::from_ptr(&raw mut (*s).n).fetch_add(1, Ordering::Relaxed);
        if i >= (*s).cap {
            AtomicU32::from_ptr(&raw mut (*s).dropped).fetch_add(1, Ordering::Relaxed);
            return;
        }
        (*s).buf.add(i as usize).write(r);
    }
}

/// A sleep of guest thread `tid`, called from `lr`. Polls come tens of thousands
/// a second, so those of one call site close together become one span.
pub fn usleep(tid: u32, lr: u32, t0: u64, t1: u64) {
    if tid as usize >= TIDS || !on() {
        return;
    }
    let s = state::get();
    // SAFETY: in bounds, and only the sleeping thread touches its slot (the dump may read a
    // half-written one). `merge` is written before `on` became `ON`.
    let (slot, merge) = unsafe { (&raw mut (*s).sleeps[tid as usize], (*s).merge) };
    // SAFETY: as above.
    let mut run = unsafe { slot.read() };
    if !run.join(lr, t0, t1, merge) {
        if run.n != 0 {
            keep(run.span(tid));
        }
        run = Sleeps { t0, t1, lr, n: 1 };
    }
    // SAFETY: as above.
    unsafe { slot.write(run) };
}

/// Guest thread `tid` is called `name` in the timeline.
pub fn name(tid: u32, name: &str) {
    if cfg!(test) || tid as usize >= TIDS {
        return;
    }
    let len = name.len().min(NAME - 1);
    let mut text = [0; NAME];
    text[..len].copy_from_slice(&name.as_bytes()[..len]);
    // SAFETY: in bounds. Only this thread's creator or renamer writes its name; the dump at
    // exit may read a half-written one.
    unsafe { (&raw mut (*state::get()).names[tid as usize]).write(text) };
}

mod state {
    use super::State;
    struct S(std::cell::UnsafeCell<State>);
    // SAFETY: `on` says who may touch what: one thread sets the state up before it is ON, a
    // recorder writes only the slots it claimed with an atomic add.
    unsafe impl Sync for S {}
    static G: S = S(std::cell::UnsafeCell::new(State {
        // Nothing records in the unit tests.
        on: if cfg!(test) { super::OFF } else { 0 },
        dumped: 0,
        n: 0,
        cap: 0,
        dropped: 0,
        base: 0,
        start: 0,
        end: 0,
        min: 0,
        merge: 0,
        buf: std::ptr::null_mut(),
        path: [0; 1024],
        sleeps: [super::Sleeps {
            t0: 0,
            t1: 0,
            lr: 0,
            n: 0,
        }; super::TIDS],
        names: [[0; super::NAME]; super::TIDS],
    }));
    pub fn get() -> *mut State {
        G.0.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch() {
        assert_eq!(
            parse("40:2.5:/tmp/a:b.txt"),
            Some((40.0, 2.5, "/tmp/a:b.txt"))
        );
        for bad in ["", "40", "40:2", "40:2:", "x:2:a", "40:0:a", "40:-1:a"] {
            assert_eq!(parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn sleeps_of_one_call_site_become_one_span() {
        let mut run = Sleeps {
            t0: 0,
            t1: 0,
            lr: 0,
            n: 0,
        };
        assert!(!run.join(0, 0, 5, 300), "no run yet");
        run = Sleeps {
            t0: 100,
            t1: 200,
            lr: 8,
            n: 1,
        };
        assert!(run.join(8, 500, 600, 300));
        assert!(!run.join(8, 901, 950, 300), "too long after");
        assert!(!run.join(12, 610, 620, 300), "another call site");
        let s = run.span(3);
        assert_eq!(
            (s.t0, s.t1, s.a, s.b, s.who, s.kind),
            (100, 600, 2, 8, 3, USLEEP)
        );
    }

    #[test]
    fn the_file() {
        let mut names = vec![String::new(); 3];
        names[2] = "main".into();
        let span = Rec {
            t0: 3_500,
            t1: 9_000,
            a: 0x8D,
            b: 0x1_0000,
            who: 2,
            kind: SYSCALL,
        };
        let mut out = Vec::new();
        File {
            base: 1_000,
            window: (2_000, 11_000),
            dropped: 1,
            names: &names,
            spans: &[span, Rec::NONE],
        }
        .write(&mut out)
        .expect("memory");
        assert_eq!(
            String::from_utf8(out).expect("text"),
            "# ps3_ftrace start_us=1.000 end_us=10.000 spans=2 dropped=1\nT 2 main\n1 2 8d 10000 2.500 8.000\n"
        );
    }
}
