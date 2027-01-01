//! Host threads: what the runtime does when one of its threads starts and names itself.
//!
//! `ps3_thread_name` (ps3recomp/include/ps3emu/thread_name.h) calls [`ps3_host_thread_started`]
//! from each runtime thread as it starts: the guest's main PPU thread, the SPU lanes, the
//! RSX walker and the draw backend's worker among them. On Apple platforms it names the thread
//! (so profilers and the spike sampler see "ppu main" rather than a number) and, with
//! unless `PS3_THREAD_QOS=0`, gives it a scheduling class by its role:
//!
//! - the threads a frame waits on in sequence ([`Role::Critical`]: the main PPU thread, the
//!   RSX walker, the draw backend's worker) get `QOS_CLASS_USER_INTERACTIVE`;
//! - the SPU lanes ([`Role::Worker`]) get `QOS_CLASS_USER_INTERACTIVE` as well: the main thread
//!   spins on their jobs (about a third of its frame), so a lane that wakes or is scheduled late
//!   is main-thread time. On a 2x 1.20 route (2026-12-08) the lanes almost never ran on
//!   efficiency cores at `USER_INITIATED` either, but at the critical class the frame tail
//!   came in: present p99 8.55 / 8.45 to 7.91 / 8.16 ms in a trace ABBA, and 1% low 70.6 to
//!   91.9 FPS with fewer hitches in a two-pair route A/B (pairs +38.8 and +3.7, load over the
//!   limit). `PS3_WORKER_QOS=initiated` gives them the old class, one step below;
//! - the audio threads ([`Role::Audio`]: the cellAudio mixer, which feeds the host output and
//!   carries the clock the game's synth runs on) get `QOS_CLASS_USER_INTERACTIVE` too (cellAudio
//!   already sets it itself unless `APH_AUDIO_BOOST=0`; this makes it one table). The host
//!   output callback is SDL's own CoreAudio thread, which SDL raises itself and the runtime
//!   never names;
//! - shader and pipeline compile helpers ([`Role::Background`]: the async pipeline builder,
//!   the pre-warm threads, shader preparation, cache warm and save) get `QOS_CLASS_UTILITY`,
//!   so they use spare cores and never preempt the threads above. Metal compiles shaders in
//!   its own `MTLCompilerService` process, out of reach here;
//! - the async pipeline builders are the exception when draws wait for them
//!   (`APH_ASYNC_PIPELINES=wait`, the desktop game's mode): the picture stands still until they
//!   are done, so they get `QOS_CLASS_USER_INITIATED`, and so do the requests they make of Metal.
//!   At the utility class, on a busy Mac with nothing in Metal's cache, one of the main menu's
//!   pipelines took 19 s;
//! - everything else keeps the class it was created with.
//!
//! The class decides performance or efficiency cores on Apple silicon. Before this, every
//! thread but the audio ones ran at the default class, so with other work on the machine the
//! main thread competed as an equal for performance cores with its own eight busy threads.
//! Only the calling thread can set its own class, which is why this runs from the thread.
//! On Linux and Android it names the thread, and on Android also tells the host which thread
//! has which role (the host places them itself). Windows keeps its C naming.

use std::ffi::{CStr, c_char};

/// What a thread is for, from the name it gives itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// On the frame's critical path: the main PPU thread, the RSX walker, the backend worker.
    Critical,
    /// An SPU lane: work the main thread waits on, but in parallel and sometimes spinning.
    Worker,
    /// Audio: the cellAudio mixer (host output feeder and the synth's clock).
    Audio,
    /// Shader and pipeline compile helpers: only spare cores.
    Background,
    /// Anything else: left as created.
    Other,
}

/// The role of a thread named `name` by `ps3_thread_name`.
pub fn role_of(name: &str) -> Role {
    const CRITICAL: [&str; 4] = ["ppu main", "rsx walker", "rsx geometry", "rsx backend"];
    const WORKER_PREFIXES: [&str; 7] = [
        "spurs pm",
        "spurs kernel",
        "spurs jc",
        "spu ",
        "spu-hle ",
        "spu job",
        "pool ",
    ];
    // "shader compile ..." (the compile and pre-warm workers: prewarm N, prewarm list,
    // build N, prepare) falls under "shader ".
    const BACKGROUND_PREFIXES: [&str; 2] = ["shader ", "pipeline "];
    if CRITICAL.contains(&name) {
        Role::Critical
    } else if name == "audio mix" {
        Role::Audio
    } else if BACKGROUND_PREFIXES.iter().any(|p| name.starts_with(p)) {
        Role::Background
    } else if name == "raw spu" || WORKER_PREFIXES.iter().any(|p| name.starts_with(p)) {
        Role::Worker
    } else {
        Role::Other
    }
}

/// Whether the picture waits on the thread named `name`: a pipeline builder, in the mode
/// (`APH_ASYNC_PIPELINES`) where a draw waits for its pipeline.
#[cfg(any(test, target_vendor = "apple"))]
fn waited_on(name: &str, pipelines: Option<&str>) -> bool {
    name.starts_with("pipeline build") && pipelines == Some("wait")
}

/// Whether threads get classes by role: on unless `PS3_THREAD_QOS=0` (on by default since the
/// 2026-12-03 A/B on 1.20: about even on a quiet host, 102 vs 71 FPS with four busy background cores).
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn qos_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PS3_THREAD_QOS").is_none_or(|v| v != "0"))
}

/// SPU lanes at the critical threads' class unless `PS3_WORKER_QOS=initiated` (module docs).
#[cfg(target_vendor = "apple")]
fn worker_interactive() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("PS3_WORKER_QOS").map_or(true, |v| v != "initiated"))
}

#[cfg(target_vendor = "apple")]
mod apple {
    use std::ffi::{c_char, c_int};

    // <sys/qos.h>: qos_class_t is an unsigned int.
    pub const USER_INTERACTIVE: u32 = 0x21;
    pub const USER_INITIATED: u32 = 0x19;
    pub const UTILITY: u32 = 0x11;

    unsafe extern "C" {
        pub fn pthread_setname_np(name: *const c_char) -> c_int;
        pub fn pthread_set_qos_class_self_np(class: u32, relative_priority: c_int) -> c_int;
        pub fn qos_class_self() -> u32;
    }
}

/// The class a role gets (unless `PS3_THREAD_QOS=0`), or `None` to leave the thread alone.
pub fn qos_for(role: Role) -> Option<u32> {
    #[cfg(target_vendor = "apple")]
    {
        match role {
            Role::Critical | Role::Audio => Some(apple::USER_INTERACTIVE),
            Role::Background => Some(apple::UTILITY),
            Role::Worker => Some(if worker_interactive() {
                apple::USER_INTERACTIVE
            } else {
                apple::USER_INITIATED
            }),
            Role::Other => None,
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = role;
        None
    }
}

/// Name the calling thread and, unless `PS3_THREAD_QOS=0`, set its class by role. Returns the
/// class it now has (Apple only), for the log and the tests.
pub fn thread_started(name: &CStr) -> Option<u32> {
    #[cfg(target_vendor = "apple")]
    {
        // SAFETY: `name` is a valid NUL-terminated string; macOS copies at most 63 bytes of it.
        unsafe { apple::pthread_setname_np(name.as_ptr()) };
        let n = name.to_string_lossy();
        let mode = std::env::var("APH_ASYNC_PIPELINES").ok();
        let class = if waited_on(&n, mode.as_deref()) {
            Some(apple::USER_INITIATED)
        } else {
            qos_for(role_of(&n))
        }
        .filter(|_| qos_enabled())?;
        // SAFETY: plain calls on the calling thread; a bad class only makes the call fail.
        let (before, rc, after) = unsafe {
            let before = apple::qos_class_self();
            let rc = apple::pthread_set_qos_class_self_np(class, 0);
            (before, rc, apple::qos_class_self())
        };
        use std::io::Write;
        let _ = writeln!(
            std::io::stderr(),
            "[thread-qos] {}: class 0x{before:02X} -> 0x{after:02X}{}",
            name.to_string_lossy(),
            if rc == 0 {
                String::new()
            } else {
                format!(" (error {rc})")
            }
        );
        Some(after)
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        linux_name(name);
        None
    }
    #[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
    {
        let _ = (name, qos_enabled());
        None
    }
}

/// A compile helper's class for what it is doing now: `foreground` while the player waits for
/// the compile (the game held at its title screen, or a draw), `USER_INITIATED`, so the helpers take the
/// performance cores and the requests they make of Metal's compiler service carry that class;
/// otherwise its [`Role::Background`] class. Set only when it changes (a thread-local), so a
/// call per pipeline costs a load. Apple only, and only with classes on (`PS3_THREAD_QOS`).
pub fn compile_class(foreground: bool) {
    #[cfg(target_vendor = "apple")]
    {
        use std::cell::Cell;
        thread_local! {
            /// 0: not set here yet, 1: background, 2: foreground.
            static NOW: Cell<u8> = const { Cell::new(0) };
        }
        let want = if foreground { 2 } else { 1 };
        if NOW.get() == want || !qos_enabled() {
            return;
        }
        NOW.set(want);
        let class = if foreground {
            apple::USER_INITIATED
        } else {
            apple::UTILITY
        };
        // SAFETY: a plain call on the calling thread; a bad class only makes the call fail.
        let rc = unsafe { apple::pthread_set_qos_class_self_np(class, 0) };
        if rc != 0 {
            eprintln!("[thread-qos] compile helper: class 0x{class:02X} refused (error {rc})");
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = foreground;
    }
}

/// Puts the calling thread at the class of the frame's critical threads. Apple only.
#[cfg(target_vendor = "apple")]
pub fn interactive() {
    // SAFETY: a plain call on the calling thread; a bad class only makes the call fail.
    unsafe { apple::pthread_set_qos_class_self_np(apple::USER_INTERACTIVE, 0) };
}

/// The calling thread's number as the system's own tools show it.
#[must_use]
pub fn host_id() -> u64 {
    #[cfg(target_vendor = "apple")]
    {
        let mut id = 0;
        // SAFETY: a valid out-pointer; 0 names the calling thread.
        unsafe { libc::pthread_threadid_np(0, &raw mut id) };
        id
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        // SAFETY: gettid has no preconditions.
        u64::from(unsafe { libc::gettid() }.cast_unsigned())
    }
    #[cfg(windows)]
    {
        // SAFETY: a plain query.
        u64::from(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() })
    }
    #[cfg(not(any(
        target_vendor = "apple",
        target_os = "linux",
        target_os = "android",
        windows
    )))]
    0
}

/// Linux and Android: the thread gets its name (the kernel keeps 15 bytes), so `top -H`,
/// profilers and `/proc` show the role instead of the name of the thread that made it. On
/// Android the host places its threads and gives them performance hints by role from the log
/// (Aphelion `boot/android/plan.rs`, `thread_named`), so the thread also says who it is there:
/// `[thread] <tid> <name>`. Before this the SPU lanes were never named on Android: they kept
/// the main thread's name, got no core placement and were left out of the hint session.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn linux_name(name: &CStr) {
    let bytes = name.to_bytes();
    let mut short = [0u8; 16];
    let n = bytes.len().min(15);
    short[..n].copy_from_slice(&bytes[..n]);
    // SAFETY: PR_SET_NAME reads a NUL-terminated string of at most 16 bytes from the pointer.
    unsafe { libc::prctl(libc::PR_SET_NAME, short.as_ptr() as libc::c_ulong, 0, 0, 0) };
    #[cfg(target_os = "android")]
    {
        use std::io::Write;
        // SAFETY: gettid has no preconditions.
        let tid = unsafe { libc::gettid() };
        // One write, so another thread's print can't split the line.
        let line = format!("[thread] {tid} {}\n", name.to_string_lossy());
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
}

/// C entry point, called by `ps3_thread_name` from the thread that just started.
///
/// # Safety
/// `name` is null or a NUL-terminated string valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ps3_host_thread_started(name: *const c_char) {
    if name.is_null() {
        return;
    }
    // SAFETY: the caller passes a NUL-terminated string (see above).
    let name = unsafe { CStr::from_ptr(name) };
    // Nothing in here panics on purpose; keep any panic on this side of the FFI boundary.
    let _ = std::panic::catch_unwind(|| thread_started(name));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roles_from_runtime_names() {
        for n in ["ppu main", "rsx walker", "rsx backend"] {
            assert_eq!(role_of(n), Role::Critical, "{n}");
        }
        for n in [
            "spurs pm",
            "spurs kernel",
            "spurs jc 3",
            "spu job",
            "spu group:0",
            "spu-hle ix:2",
            "raw spu",
        ] {
            assert_eq!(role_of(n), Role::Worker, "{n}");
        }
        for n in [
            "ppu snd_stream_thread",
            "lv2 timer",
            "spurs",
            "ppu main2",
            "",
        ] {
            assert_eq!(role_of(n), Role::Other, "{n}");
        }
        assert_eq!(role_of("audio mix"), Role::Audio);
        for n in [
            "pipeline build",
            "pipeline prewarm",
            "pipeline cache save",
            "shader prepare",
            "shader cache warm",
            "shader compile prewarm 3",
            "shader compile prewarm list",
            "shader compile build 0",
            "shader compile prepare",
        ] {
            assert_eq!(role_of(n), Role::Background, "{n}");
        }
    }

    #[test]
    fn builders_are_waited_on_only_in_wait_mode() {
        assert!(waited_on("pipeline build 0", Some("wait")));
        assert!(!waited_on("pipeline build 0", Some("1")));
        assert!(!waited_on("pipeline build 0", None));
        assert!(!waited_on("pipeline prewarm", Some("wait")));
        assert!(!waited_on("shader compile keys 0", Some("wait")));
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn critical_thread_gets_user_interactive() {
        // The switch is read once per process, so this sets it before anything reads it and
        // runs the check on a fresh thread of its own.
        // SAFETY: no other test in this crate reads or writes the environment.
        unsafe { std::env::set_var("PS3_THREAD_QOS", "1") };
        let got = std::thread::spawn(|| {
            let class = thread_started(c"rsx walker");
            // SAFETY: a plain query of the calling thread.
            (class, unsafe { apple::qos_class_self() })
        })
        .join()
        .unwrap();
        assert_eq!(
            got,
            (Some(apple::USER_INTERACTIVE), apple::USER_INTERACTIVE)
        );
        let worker = std::thread::spawn(|| thread_started(c"spurs pm"))
            .join()
            .unwrap();
        assert_eq!(worker, Some(apple::USER_INTERACTIVE));
        let other = std::thread::spawn(|| thread_started(c"lv2 timer"))
            .join()
            .unwrap();
        assert_eq!(other, None);
        let compile = std::thread::spawn(|| thread_started(c"pipeline build"))
            .join()
            .unwrap();
        assert_eq!(compile, Some(apple::UTILITY));
        let audio = std::thread::spawn(|| thread_started(c"audio mix"))
            .join()
            .unwrap();
        assert_eq!(audio, Some(apple::USER_INTERACTIVE));
    }
}
