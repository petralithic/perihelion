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
}
