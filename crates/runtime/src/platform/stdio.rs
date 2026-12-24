//! Buffering of the C streams the runtime logs through.
//!
//! The runtime logs from every guest thread. Unbuffered, `MinGW`'s `printf` writes each character
//! on its own, and lines of two threads mix. [`init`] gives `stdout` and `stderr` 64 KiB each and
//! has a thread flush both every `PS3_STDIO_FLUSH_MS` (50), so a run killed from outside loses at
//! most that much: "the line is not in the log" stays usable as evidence. They are also flushed at
//! exit, on `abort` and on a crash.
//!
//! `PS3_STDIO_UNBUFFERED=1` leaves `stdout` unbuffered and `stderr` as it was. Use it when the
//! order of lines between the two streams matters. Rust's own `println!` and `eprintln!` do not go
//! through these buffers.

use std::ffi::{c_char, c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Duration;

const BUFFER: usize = 64 * 1024;
const FLUSH_MS: u32 = 50;
const FLUSH_MS_MAX: u32 = 10_000;
/// How long a crash waits for the flush. The thread that crashed may hold a stream's lock, and
/// then the flush never ends.
const CRASH_WAIT_MS: usize = 1000;

/// The flush thread runs.
static BUFFERED: AtomicBool = AtomicBool::new(false);
/// `exit` has begun and flushes by itself.
static EXITING: AtomicBool = AtomicBool::new(false);
/// Flushes a crashing thread asked for, and how many of them are done.
static ASKED: AtomicU32 = AtomicU32::new(0);
static DONE: AtomicU32 = AtomicU32::new(0);

/// Buffers `stdout` and `stderr` and starts the flush thread. Only the first call counts.
pub fn init() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    if crate::env::value(b"PS3_STDIO_UNBUFFERED").is_some_and(|v| v.starts_with(b"1")) {
        c::unbuffer(c::stdout());
        return;
    }
    let every = flush_ms(crate::env::value(b"PS3_STDIO_FLUSH_MS"));
    flush();
    c::buffer(c::stdout());
    c::buffer(c::stderr());
    if std::thread::Builder::new()
        .name("log flush".into())
        .spawn(move || flusher(every))
        .is_err()
    {
        c::unbuffer(c::stdout());
        c::unbuffer(c::stderr());
        eprintln!("[stdio] flush thread failed to start; stdout/stderr unbuffered");
        return;
    }
    BUFFERED.store(true, Ordering::Release);
    c::at_exit();
    crash::install();
    eprintln!(
        "[stdio] stdout/stderr buffered ({} KB each), flushed every {every} ms \
         (PS3_STDIO_UNBUFFERED=1: unbuffered)",
        BUFFER / 1024
    );
}

fn flush_ms(set: Option<&[u8]>) -> u32 {
    let Some(set) = set.filter(|s| !s.is_empty()) else {
        return FLUSH_MS;
    };
    let text = String::from_utf8_lossy(set);
    text.parse()
        .ok()
        .filter(|ms| (1..=FLUSH_MS_MAX).contains(ms))
        .unwrap_or_else(|| {
            eprintln!(
                "[stdio] PS3_STDIO_FLUSH_MS={text} ignored (1..{FLUSH_MS_MAX}), using {FLUSH_MS}"
            );
            FLUSH_MS
        })
}

/// Flushes every `every` ms, and within [`FLUSH_MS`] when a crash asks. It looks for the request
/// rather than being woken: a signal handler may not take the lock a wake-up needs.
fn flusher(every: u32) {
    let nap = every / every.div_ceil(FLUSH_MS);
    let mut since = 0;
    loop {
        std::thread::sleep(Duration::from_millis(nap.into()));
        if EXITING.load(Ordering::Acquire) {
            return;
        }
        since += nap;
        let asked = ASKED.load(Ordering::Acquire);
        if since >= every || asked != DONE.load(Ordering::Relaxed) {
            flush();
            since = 0;
            DONE.store(asked, Ordering::Release);
        }
    }
}

/// Flushes both streams from this thread.
pub fn flush() {
    c::flush(c::stdout());
    c::flush(c::stderr());
}

/// Flushes both streams from a crash: a signal handler, or a thread that may have died inside
/// `printf`.
///
/// The flush thread does it, and this waits for it, a second at most. Code that ends the
/// process without `exit` calls it first.
pub fn flush_in_crash() {
    if !BUFFERED.load(Ordering::Acquire) || EXITING.load(Ordering::Acquire) {
        return;
    }
    let want = ASKED.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
    for _ in (0..CRASH_WAIT_MS).step_by(5) {
        // Done once a flush has covered this request, or a later one of another thread.
        if DONE
            .load(Ordering::Acquire)
            .wrapping_sub(want)
            .cast_signed()
            >= 0
        {
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

extern "C" fn on_exit() {
    EXITING.store(true, Ordering::Release);
    flush();
}

/// The C library's streams.
mod c {
    use super::{BUFFER, c_char, c_int, c_void};

    /// `FILE`.
    pub type Stream = *mut c_void;
    const FULL: c_int = 0;
    const NONE: c_int = if cfg!(windows) { 4 } else { 2 };

    unsafe extern "C" {
        fn setvbuf(stream: Stream, buffer: *mut c_char, mode: c_int, size: usize) -> c_int;
        fn fflush(stream: Stream) -> c_int;
        fn atexit(f: extern "C" fn()) -> c_int;
        #[cfg(target_vendor = "apple")]
        static __stdoutp: Stream;
        #[cfg(target_vendor = "apple")]
        static __stderrp: Stream;
        #[cfg(windows)]
        fn __acrt_iob_func(index: std::ffi::c_uint) -> Stream;
        #[cfg(not(any(target_vendor = "apple", windows)))]
        #[link_name = "stdout"]
        static STDOUT: Stream;
        #[cfg(not(any(target_vendor = "apple", windows)))]
        #[link_name = "stderr"]
        static STDERR: Stream;
    }

    pub fn stdout() -> Stream {
        // SAFETY: the C library sets it before main and nothing here changes it.
        unsafe {
            #[cfg(target_vendor = "apple")]
            return __stdoutp;
            #[cfg(windows)]
            return __acrt_iob_func(1);
            #[cfg(not(any(target_vendor = "apple", windows)))]
            return STDOUT;
        }
    }

    pub fn stderr() -> Stream {
        // SAFETY: as `stdout`.
        unsafe {
            #[cfg(target_vendor = "apple")]
            return __stderrp;
            #[cfg(windows)]
            return __acrt_iob_func(2);
            #[cfg(not(any(target_vendor = "apple", windows)))]
            return STDERR;
        }
    }

    pub fn flush(s: Stream) {
        // SAFETY: a stream of the C library.
        unsafe { fflush(s) };
    }

    pub fn buffer(s: Stream) {
        let buffer = Box::leak(vec![0u8; BUFFER].into_boxed_slice());
        // SAFETY: the stream may use the buffer until the process ends.
        unsafe { setvbuf(s, buffer.as_mut_ptr().cast(), FULL, BUFFER) };
    }

    pub fn unbuffer(s: Stream) {
        // SAFETY: no buffer to hand over.
        unsafe { setvbuf(s, std::ptr::null_mut(), NONE, 0) };
    }

    pub fn at_exit() {
        // SAFETY: a function of this library, which is not unloaded.
        unsafe { atexit(super::on_exit) };
    }
}

/// Flushes before the process dies of a signal. Whoever handled it before has it first: the
/// runtime's write watch and fast memory resolve faults by the thousand, and a flush for each held
/// the thread for up to 50 ms (Android films ran at 1 FPS).
#[cfg(all(unix, not(target_family = "wasm")))]
mod crash {
    use super::{c_int, c_void};
    use std::sync::OnceLock;

    const SIGNALS: [c_int; 5] = [
        libc::SIGSEGV,
        libc::SIGBUS,
        libc::SIGILL,
        libc::SIGFPE,
        libc::SIGABRT,
    ];
    static BEFORE: OnceLock<[libc::sigaction; SIGNALS.len()]> = OnceLock::new();

    pub fn install() {
        // SAFETY: sigaction is plain data, and all zero is a valid one.
        let mut before: [libc::sigaction; SIGNALS.len()] = unsafe { std::mem::zeroed() };
        // Read them all first: the handler may run as soon as it is in place.
        for (&sig, old) in SIGNALS.iter().zip(&mut before) {
            // SAFETY: only reads the current action.
            unsafe { libc::sigaction(sig, std::ptr::null(), old) };
        }
        if BEFORE.set(before).is_err() {
            return;
        }
        // SAFETY: as above.
        let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
        action.sa_sigaction = on_signal as *const () as usize;
        action.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
        for sig in SIGNALS {
            // SAFETY: a handler of the form SA_SIGINFO asks for.
            unsafe { libc::sigaction(sig, &raw const action, std::ptr::null_mut()) };
        }
    }

    /// The handler before may resolve the fault and let the thread go on, so the thread's `errno`
    /// is kept.
    extern "C" fn on_signal(sig: c_int, info: *mut libc::siginfo_t, context: *mut c_void) {
        // SAFETY: the calling thread's errno.
        let errno = unsafe { &mut *errno() };
        let was = *errno;
        // Only these two can be resolved; the others may not come back from the handler before.
        let may_go_on = matches!(sig, libc::SIGSEGV | libc::SIGBUS);
        if !may_go_on {
            super::flush_in_crash();
        }
        let before = SIGNALS
            .iter()
            .position(|&s| s == sig)
            .and_then(|i| BEFORE.get().map(|b| &b[i]));
        match before {
            Some(b) if !matches!(b.sa_sigaction, libc::SIG_DFL | libc::SIG_IGN) => {
                let now = action(sig);
                if b.sa_flags & libc::SA_SIGINFO == 0 {
                    // SAFETY: a handler installed without SA_SIGINFO has this form.
                    let f: extern "C" fn(c_int) = unsafe { std::mem::transmute(b.sa_sigaction) };
                    f(sig);
                } else {
                    // SAFETY: and one installed with it, this form.
                    let f: extern "C" fn(c_int, *mut libc::siginfo_t, *mut c_void) =
                        unsafe { std::mem::transmute(b.sa_sigaction) };
                    f(sig, info, context);
                }
                // A handler that gives up leaves the default action, or the one before its own,
                // and the thread dies next.
                if may_go_on && action(sig) != now {
                    super::flush_in_crash();
                }
            }
            // The instruction runs again, or abort goes on, and the process dies of the signal.
            // SAFETY: restores the default action.
            _ => unsafe {
                if may_go_on {
                    super::flush_in_crash();
                }
                libc::signal(sig, libc::SIG_DFL);
            },
        }
        *errno = was;
    }

    /// What handles `sig` now.
    fn action(sig: c_int) -> libc::sighandler_t {
        // SAFETY: sigaction is plain data, and this only reads the current action.
        unsafe {
            let mut now: libc::sigaction = std::mem::zeroed();
            libc::sigaction(sig, std::ptr::null(), &raw mut now);
            now.sa_sigaction
        }
    }

    unsafe fn errno() -> *mut c_int {
        // SAFETY: always valid for the calling thread.
        unsafe {
            #[cfg(target_vendor = "apple")]
            return libc::__error();
            #[cfg(target_os = "android")]
            return libc::__errno();
            #[cfg(not(any(target_vendor = "apple", target_os = "android")))]
            return libc::__errno_location();
        }
    }
}

/// As above, with Windows' filter for exceptions nothing handled and the C library's `SIGABRT`.
#[cfg(windows)]
mod crash {
    use super::{c_int, c_void};
    use std::sync::atomic::{AtomicUsize, Ordering};

    type Filter = unsafe extern "system" fn(*mut c_void) -> i32;
    const CONTINUE_SEARCH: i32 = 0;
    const CONTINUE_EXECUTION: i32 = -1;
    const SIGABRT: c_int = 22;
    const SIG_DFL: usize = 0;
    const SIG_IGN: usize = 1;
    const SIG_ERR: usize = usize::MAX;

    /// The filter and the handler before: 0 for none.
    static FILTER: AtomicUsize = AtomicUsize::new(0);
    static ABORT: AtomicUsize = AtomicUsize::new(0);

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetUnhandledExceptionFilter(filter: Option<Filter>) -> Option<Filter>;
    }
    unsafe extern "C" {
        fn signal(sig: c_int, handler: usize) -> usize;
    }

    pub fn install() {
        // SAFETY: a handler of the form `signal` takes.
        let before = unsafe { signal(SIGABRT, on_abort as *const () as usize) };
        if !matches!(before, SIG_DFL | SIG_IGN | SIG_ERR) {
            ABORT.store(before, Ordering::Release);
        }
        // SAFETY: a filter of the right form, in code that is not unloaded.
        let before = unsafe { SetUnhandledExceptionFilter(Some(on_exception)) };
        FILTER.store(before.map_or(0, |f| f as usize), Ordering::Release);
    }

    extern "C" fn on_abort(sig: c_int) {
        super::flush_in_crash();
        let before = ABORT.load(Ordering::Acquire);
        if before != 0 {
            // SAFETY: the handler `signal` returned.
            let f: extern "C" fn(c_int) = unsafe { std::mem::transmute(before) };
            f(sig);
        }
    }

    unsafe extern "system" fn on_exception(exception: *mut c_void) -> i32 {
        super::flush_in_crash();
        let before = FILTER.load(Ordering::Acquire);
        if before == 0 {
            return CONTINUE_SEARCH;
        }
        // SAFETY: the filter SetUnhandledExceptionFilter returned, with the argument it gets.
        let answer = unsafe { std::mem::transmute::<usize, Filter>(before)(exception) };
        if answer != CONTINUE_EXECUTION {
            // What it reported.
            super::flush_in_crash();
        }
        answer
    }
}

#[cfg(target_family = "wasm")]
mod crash {
    pub const fn install() {}
}

#[cfg(all(test, unix, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read};
    use std::os::unix::process::ExitStatusExt;
    use std::process::{Child, Command, Stdio};
    use std::time::Instant;

    const END: &str = "PERIHELION_TEST_STDIO_END";
    const READY: &str = "printed";

    unsafe extern "C" {
        fn fputs(s: *const c_char, stream: c::Stream) -> c_int;
    }

    /// The other side of the tests below, in a process of its own: logs a line to each stream,
    /// says so past the C library, and ends the way it was told to.
    #[test]
    fn child() {
        let Ok(end) = std::env::var(END) else { return };
        if matches!(end.as_str(), "handled" | "given up" | "handed back") {
            handled::install(end == "handed back");
        }
        init();
        // SAFETY: NUL-terminated text and the C library's streams.
        unsafe {
            fputs(c"out-line\n".as_ptr(), c::stdout());
            fputs(c"err-line\n".as_ptr(), c::stderr());
        }
        eprintln!("{READY}");
        match end.as_str() {
            "abort" => std::process::abort(),
            // SAFETY: not sound, and the point: the process dies of it.
            "crash" => unsafe { (8 as *mut u32).write_volatile(1) },
            // SAFETY: the handler opens the page and the write runs again.
            "handled" => unsafe {
                for _ in 0..400 {
                    handled::close();
                    handled::page().write_volatile(1);
                }
            },
            // SAFETY: as "crash": this address is none of the handler's.
            "given up" | "handed back" => unsafe { (8 as *mut u32).write_volatile(1) },
            _ => {}
        }
        // Held here until the parent is done, or until `exit` for "exit".
        if end != "exit" {
            let _ = std::io::stdin().read(&mut [0]);
        }
        // SAFETY: ends the process, running the C library's exit functions.
        unsafe { libc::exit(0) };
    }

    /// A fault some other part of the runtime resolves.
    mod handled {
        use super::super::{c_int, c_void};
        use std::sync::atomic::{AtomicUsize, Ordering};

        static PAGE: AtomicUsize = AtomicUsize::new(0);
        /// The action [`open`] leaves for a fault that isn't its own.
        static BEFORE: AtomicUsize = AtomicUsize::new(libc::SIG_DFL);
        const LEN: usize = 0x1_0000;

        pub fn page() -> *mut u32 {
            PAGE.load(Ordering::Relaxed) as *mut u32
        }

        /// `hand_back`: to a handler that ends the process and flushes nothing.
        pub fn install(hand_back: bool) {
            if hand_back {
                BEFORE.store(die as *const () as usize, Ordering::Relaxed);
            }
            // SAFETY: a new mapping, and a handler for the two signals its faults arrive as.
            unsafe {
                let flags = libc::MAP_PRIVATE | libc::MAP_ANON;
                let p = libc::mmap(std::ptr::null_mut(), LEN, libc::PROT_NONE, flags, -1, 0);
                PAGE.store(p as usize, Ordering::Relaxed);
                let mut a: libc::sigaction = std::mem::zeroed();
                a.sa_sigaction = open as *const () as usize;
                a.sa_flags = libc::SA_SIGINFO;
                libc::sigaction(libc::SIGSEGV, &raw const a, std::ptr::null_mut());
                libc::sigaction(libc::SIGBUS, &raw const a, std::ptr::null_mut());
            }
        }

        pub fn close() {
            // SAFETY: the test's own page.
            unsafe { libc::mprotect(page().cast(), LEN, libc::PROT_NONE) };
        }

        extern "C" fn open(sig: c_int, info: *mut libc::siginfo_t, _: *mut c_void) {
            // SAFETY: the test's own page, or the default action for a fault anywhere else.
            unsafe {
                if (*info).si_addr() == page().cast() {
                    libc::mprotect(page().cast(), LEN, libc::PROT_READ | libc::PROT_WRITE);
                } else {
                    libc::signal(sig, BEFORE.load(Ordering::Relaxed));
                }
            }
        }

        extern "C" fn die(_: c_int) {
            // SAFETY: ends the process at once.
            unsafe { libc::_exit(0) };
        }
    }

    /// Starts the child; returns once it has logged, with whatever its stderr had by then.
    fn start(end: &str, vars: &[(&str, &str)]) -> (Child, BufReader<impl Read>, String) {
        let mut child = Command::new(std::env::current_exe().expect("this test"))
            .args(["--exact", "platform::stdio::tests::child", "--nocapture"])
            .env(END, end)
            .envs(vars.iter().copied())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start");
        let mut err = BufReader::new(child.stderr.take().expect("piped"));
        let mut seen = String::new();
        while !seen.ends_with(&format!("{READY}\n")) {
            assert_ne!(err.read_line(&mut seen).expect("read"), 0, "{seen}");
        }
        (child, err, seen)
    }

    /// Ends the child and returns the rest of its stderr and all its stdout.
    fn finish(mut child: Child, mut err: impl Read) -> (std::process::ExitStatus, String, String) {
        drop(child.stdin.take());
        let (mut out, mut rest) = (String::new(), String::new());
        err.read_to_string(&mut rest).expect("read");
        let mut stdout = child.stdout.take().expect("piped");
        stdout.read_to_string(&mut out).expect("read");
        (child.wait().expect("wait"), out, rest)
    }

    /// Kills the child and waits for it. Its stdin stays open until then: closed any sooner, its
    /// end would let the child exit by itself before the signal arrives.
    fn kill(child: &mut Child) {
        let stdin = child.stdin.take();
        child.kill().expect("kill");
        child.wait().expect("wait");
        drop(stdin);
    }

    #[test]
    fn a_killed_run_loses_only_the_last_interval() {
        let (mut child, mut err, before) = start("wait", &[("PS3_STDIO_FLUSH_MS", "300")]);
        assert!(!before.contains("err-line"), "buffered at first: {before}");
        let mut line = String::new();
        err.read_line(&mut line).expect("read");
        assert_eq!(line, "err-line\n", "only the timer can have flushed it");
        // Both streams go out in one flush, stdout first.
        kill(&mut child);
        let (status, out, _) = finish(child, err);
        assert_eq!(status.signal(), Some(libc::SIGKILL));
        assert!(out.contains("out-line\n"), "{out}");
    }

    /// The timer is ten seconds here, so each ending has to flush by itself.
    #[test]
    fn every_ending_flushes() {
        for (end, signals) in [
            ("exit", &[][..]),
            ("abort", &[libc::SIGABRT]),
            ("crash", &[libc::SIGSEGV, libc::SIGBUS]),
            ("given up", &[libc::SIGSEGV, libc::SIGBUS]),
            ("handed back", &[]),
            // 400 faults: a wait for each would take 20 seconds.
            ("handled", &[]),
        ] {
            let t = Instant::now();
            let (child, err, _) = start(end, &[("PS3_STDIO_FLUSH_MS", "10000")]);
            let (status, out, rest) = finish(child, err);
            assert!(out.contains("out-line\n"), "{end}: {out}");
            assert!(rest.contains("err-line\n"), "{end}: {rest}");
            assert!(t.elapsed() < Duration::from_secs(8), "{end}");
            match status.signal() {
                Some(s) => assert!(signals.contains(&s), "{end}: signal {s}"),
                None => assert!(signals.is_empty() && status.success(), "{end}: {status}"),
            }
        }
    }

    #[test]
    fn unbuffered_on_request() {
        let (mut child, err, before) = start("wait", &[("PS3_STDIO_UNBUFFERED", "1")]);
        assert!(before.contains("err-line\n"), "{before}");
        kill(&mut child);
        assert!(finish(child, err).1.contains("out-line\n"));
    }

    #[test]
    fn interval() {
        assert_eq!(flush_ms(None), FLUSH_MS);
        assert_eq!(flush_ms(Some(b"")), FLUSH_MS);
        assert_eq!(flush_ms(Some(b"200")), 200);
        for bad in [&b"0"[..], b"10001", b"-5", b"5x"] {
            assert_eq!(flush_ms(Some(bad)), FLUSH_MS);
        }
    }
}
