//! Long work on a thread of its own while the calling thread keeps answering.
//!
//! On macOS the window belongs to the process's main thread, and the window server shows the
//! spinning cursor when that thread stops taking events for a couple of seconds. Some of the
//! renderer's setup runs there and can take far longer: MoltenVK compiles every Metal library
//! in a saved pipeline cache when the cache is created, 135 s for a 36 MB cache on a new build's
//! first launch (Metal's own compiler cache cold) against 0.1 s once warm. The window stayed
//! black with the spinning cursor all that time, and the game behind it waited on the renderer.
//! [`run_pumping`] moves such work to a scoped thread and calls a pump on the caller's thread
//! until it is done.

use std::thread;
use std::time::Duration;

/// Runs `work` on a scoped thread, calling `pump` on this thread every `period` until it ends,
/// and returns what `work` returned. `pump` is also called once after it ends.
pub fn run_pumping<T: Send>(
    work: impl FnOnce() -> T + Send,
    mut pump: impl FnMut(),
    period: Duration,
) -> T {
    thread::scope(|s| {
        let h = thread::Builder::new()
            .name("pumped work".into())
            .spawn_scoped(s, work)
            .expect("spawning a thread");
        while !h.is_finished() {
            pump();
            thread::sleep(period);
        }
        pump();
        match h.join() {
            Ok(v) => v,
            Err(p) => std::panic::resume_unwind(p),
        }
    })
}

pub mod ffi {
    //! The C side (`libs/video/rsx_vulkan_backend.c`).
    use super::run_pumping;
    use std::ffi::{c_int, c_uint, c_void};
    use std::time::Duration;

    /// A C pointer carried to the work thread; the caller keeps what it points at alive and
    /// untouched until [`phl_run_pumping`] returns.
    struct Arg(*mut c_void);
    // SAFETY: only the work thread uses the pointer while the call runs (see `phl_run_pumping`).
    unsafe impl Send for Arg {}

    /// `int phl_run_pumping(int (*work)(void*), void* arg, void (*pump)(void*), void* pump_arg,
    /// unsigned period_ms)`: `work(arg)` on a thread of its own while this thread calls
    /// `pump(pump_arg)` every `period_ms` (at least 1); returns what `work` returned, or -1 if
    /// the thread could not be started or `work` is null (then nothing ran).
    ///
    /// # Safety
    /// `work` and `pump` are valid C functions (`pump` may be null); `work` may be called from
    /// another thread with `arg`, and `pump` from this one with `pump_arg`, until this returns.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn phl_run_pumping(
        work: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
        arg: *mut c_void,
        pump: Option<unsafe extern "C" fn(*mut c_void)>,
        pump_arg: *mut c_void,
        period_ms: c_uint,
    ) -> c_int {
        let Some(work) = work else { return -1 };
        let a = Arg(arg);
        let period = Duration::from_millis(u64::from(period_ms.max(1)));
        // A C callback cannot unwind, and thread start failure panics in run_pumping: keep it
        // from crossing the FFI boundary.
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_pumping(
                move || {
                    let a = a;
                    // SAFETY: the caller's contract above.
                    unsafe { work(a.0) }
                },
                || {
                    if let Some(p) = pump {
                        // SAFETY: the caller's contract above.
                        unsafe { p(pump_arg) }
                    }
                },
                period,
            )
        }))
        .unwrap_or(-1)
    }
}

#[cfg(test)]
mod tests {
    use super::run_pumping;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    #[test]
    fn pumps_on_the_caller_until_the_work_ends() {
        let caller = std::thread::current().id();
        let done = AtomicBool::new(false);
        let mut pumps = 0;
        let mut pumped_while_running = false;
        let v = run_pumping(
            || {
                assert_ne!(std::thread::current().id(), caller);
                std::thread::sleep(Duration::from_millis(60));
                // Release: the pump's Acquire load sees the work as over only after this.
                done.store(true, Ordering::Release);
                7
            },
            || {
                assert_eq!(std::thread::current().id(), caller);
                pumps += 1;
                pumped_while_running |= !done.load(Ordering::Acquire);
            },
            Duration::from_millis(5),
        );
        assert_eq!(v, 7);
        assert!(pumped_while_running);
        assert!(pumps >= 3, "{pumps} pumps");
    }

    #[test]
    fn c_entry_returns_the_work_result() {
        unsafe extern "C" fn work(p: *mut std::ffi::c_void) -> i32 {
            // SAFETY: the test passes a valid i32.
            unsafe { *p.cast::<i32>() * 2 }
        }
        let mut x = 21;
        // SAFETY: valid callbacks, `x` outlives the call.
        let r = unsafe {
            super::ffi::phl_run_pumping(
                Some(work),
                (&raw mut x).cast(),
                None,
                std::ptr::null_mut(),
                1,
            )
        };
        assert_eq!(r, 42);
        // SAFETY: null work is refused.
        assert_eq!(
            unsafe {
                super::ffi::phl_run_pumping(
                    None,
                    std::ptr::null_mut(),
                    None,
                    std::ptr::null_mut(),
                    1,
                )
            },
            -1
        );
    }
}
