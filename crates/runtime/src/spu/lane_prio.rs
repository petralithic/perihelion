//! A SPURS worker's priority while it runs the game's audio workload, and only then.
//!
//! The audio workload (the one whose jobs write the finished audio blocks, marked by cellAudio's
//! final-block hook, `spurs_mark_audio_workload`) has to finish 187.5 blocks a second whatever
//! else the lanes are doing: on the console it had an SPU to itself. When the host's cores are
//! saturated (a phone under 60 fps, a desktop under load) it queued behind the game's other
//! workloads, and the game finished as few as 156 to 160 blocks a second while the read index ran
//! at 183: the output then stretched the sound 60% of the time, heard as garbled or slurred
//! audio.
//!
//! cellAudio's hook raised the thread that wrote a block, once per thread for good
//! (`_Thread_local`), on Windows, Linux and Android (nice -12 there). SPURS moves the audio
//! workload between lanes, so after a while every lane it had touched carried the boost into
//! every other workload too, and the audio work had no edge left. Here the worker raises itself
//! just before it runs a policy module of the audio workload and returns to its own priority as
//! soon as the module returns, which also undoes the hook's raise. Every other workload runs at
//! the lane's own priority.
//!
//! The raise: `PS3RECOMP_SPURS_AUDIO_NICE` (Linux and Android; default -12 on Android, -5 on
//! Linux, the levels the hook used; 0 turns the lane boost off). Without `CAP_SYS_NICE` or an
//! `RLIMIT_NICE` grant, Linux refuses a nice below the thread's own and the call does nothing.
//! On Windows the module runs at `THREAD_PRIORITY_ABOVE_NORMAL`. On Apple platforms every lane is
//! already `QOS_CLASS_USER_INTERACTIVE` (crate::thread), the class the hook set, so nothing
//! changes there.

/// The raise for the audio workload, from `PS3RECOMP_SPURS_AUDIO_NICE`: `None` when it is off.
#[cfg(any(target_os = "linux", target_os = "android", windows))]
fn audio_nice() -> Option<i32> {
    use std::sync::OnceLock;
    static NICE: OnceLock<Option<i32>> = OnceLock::new();
    *NICE.get_or_init(|| {
        parse_nice(
            std::env::var("PS3RECOMP_SPURS_AUDIO_NICE").ok().as_deref(),
            cfg!(target_os = "android"),
        )
    })
}

/// `PS3RECOMP_SPURS_AUDIO_NICE`'s value: unset or unparsable gives the platform default, 0 off.
pub fn parse_nice(v: Option<&str>, android: bool) -> Option<i32> {
    let default = if android { -12 } else { -5 };
    let n = v
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(default);
    (n != 0).then_some(n.clamp(-20, 19))
}

/// The lane's own priority, read when the worker starts, and whether it is raised now.
#[derive(Debug)]
pub struct Lane {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    base: Option<i32>,
    #[cfg(windows)]
    base: Option<i32>,
    raised: bool,
}

impl Lane {
    /// The calling worker thread's lane.
    pub fn current() -> Self {
        Self {
            #[cfg(any(target_os = "linux", target_os = "android", windows))]
            base: sys::get(),
            raised: false,
        }
    }

    /// Before a policy module runs: raised for the audio workload, at the lane's own priority
    /// otherwise.
    pub fn before_run(&mut self, audio: bool) {
        if audio {
            #[cfg(any(target_os = "linux", target_os = "android", windows))]
            if let (Some(n), Some(_)) = (audio_nice(), self.base) {
                sys::set_audio(n);
                self.raised = true;
            }
        }
    }

    /// After the module: back to the lane's own priority if the module was the audio one (the
    /// hook may also have raised the thread while it ran).
    pub fn after_run(&mut self, audio: bool) {
        if audio || self.raised {
            #[cfg(any(target_os = "linux", target_os = "android", windows))]
            if let Some(b) = self.base {
                sys::set_base(b);
            }
            self.raised = false;
        }
    }

    /// Whether the lane is raised now (for the tests).
    pub const fn raised(&self) -> bool {
        self.raised
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod sys {
    // The calling thread: PRIO_PROCESS with a thread id sets that one thread on Linux.
    fn tid() -> libc::id_t {
        // SAFETY: gettid has no preconditions.
        #[allow(clippy::cast_sign_loss)]
        let t = unsafe { libc::gettid() } as libc::id_t;
        t
    }

    pub fn get() -> Option<i32> {
        // getpriority returns -1 both as a nice value and as an error: errno tells them apart.
        // SAFETY: errno is thread-local; getpriority only reads.
        unsafe {
            *errno() = 0;
            let n = libc::getpriority(libc::PRIO_PROCESS, tid());
            (n != -1 || *errno() == 0).then_some(n)
        }
    }

    #[cfg(target_os = "linux")]
    unsafe fn errno() -> *mut libc::c_int {
        // SAFETY: the calling thread's errno.
        unsafe { libc::__errno_location() }
    }
    #[cfg(target_os = "android")]
    unsafe fn errno() -> *mut libc::c_int {
        // SAFETY: the calling thread's errno.
        unsafe { libc::__errno() }
    }

    pub fn set_audio(n: i32) {
        // SAFETY: setpriority on the calling thread; a refusal leaves it as it was.
        unsafe { libc::setpriority(libc::PRIO_PROCESS, tid(), n) };
    }

    pub fn set_base(n: i32) {
        // SAFETY: as above. Raising the nice value back (lowering priority) is always allowed.
        unsafe { libc::setpriority(libc::PRIO_PROCESS, tid(), n) };
    }
}

#[cfg(windows)]
mod sys {
    use std::ffi::{c_int, c_void};

    // kernel32 (processthreadsapi.h); declared here so the runtime needs no Windows crate.
    const THREAD_PRIORITY_ABOVE_NORMAL: c_int = 1;
    const THREAD_PRIORITY_ERROR_RETURN: c_int = 0x7FFF_FFFF;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn GetThreadPriority(thread: *mut c_void) -> c_int;
        fn SetThreadPriority(thread: *mut c_void, priority: c_int) -> i32;
    }

    pub fn get() -> Option<i32> {
        // SAFETY: the pseudo-handle of the calling thread is always valid.
        let p = unsafe { GetThreadPriority(GetCurrentThread()) };
        (p != THREAD_PRIORITY_ERROR_RETURN).then_some(p)
    }

    pub fn set_audio(_: i32) {
        // SAFETY: as above.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
    }

    pub fn set_base(p: i32) {
        // SAFETY: as above.
        unsafe { SetThreadPriority(GetCurrentThread(), p) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nice_setting() {
        assert_eq!(parse_nice(None, true), Some(-12));
        assert_eq!(parse_nice(None, false), Some(-5));
        assert_eq!(parse_nice(Some("0"), true), None);
        assert_eq!(parse_nice(Some("-30"), false), Some(-20));
        assert_eq!(parse_nice(Some("x"), true), Some(-12));
    }

    #[test]
    fn only_the_audio_module_is_raised_and_the_lane_comes_back() {
        let mut lane = Lane::current();
        lane.before_run(false);
        assert!(!lane.raised());
        lane.after_run(false);
        lane.before_run(true);
        #[cfg(any(target_os = "linux", target_os = "android", windows))]
        let before = sys::get();
        lane.after_run(true);
        assert!(!lane.raised());
        #[cfg(any(target_os = "linux", target_os = "android", windows))]
        assert_eq!(sys::get(), lane.base.or(before));
    }
}
