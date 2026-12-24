//! What the runtime asks of the host system: a yield that keeps its place, thread priority,
//! the address space, and the log streams' buffering.
//!
//! [`ffi`] has the few Win32 names that C not ported yet calls off Windows
//! (`ps3recomp/runtime/platform/win32_compat.h` declares them). Each goes with its last caller.

pub mod event;
#[cfg(unix)]
pub mod ffi;
#[cfg(all(windows, target_env = "gnu", target_arch = "x86_64"))]
pub mod jump;
#[cfg(unix)]
pub mod memory;
pub mod stdio;

/// Lets another thread run, without giving up more than this turn. Spin loops use it instead of
/// [`std::thread::yield_now`].
///
/// On macOS `sched_yield` also lowers the caller's priority for a scheduler quantum (about
/// 10 ms): with more runnable threads than cores, an SPU lane that yielded while it waited for
/// the lock-line lock sat out those 10 ms, and the main thread's request waited with it, once a
/// second or more. `thread_switch` with no option hands the core over and nothing else.
pub fn yield_now() {
    #[cfg(target_vendor = "apple")]
    {
        const SWITCH_OPTION_NONE: i32 = 0;
        unsafe extern "C" {
            fn thread_switch(thread: u32, option: i32, option_time_ms: u32) -> i32;
        }
        // SAFETY: no thread named (MACH_PORT_NULL) and no option: it only reschedules.
        unsafe { thread_switch(0, SWITCH_OPTION_NONE, 0) };
    }
    #[cfg(not(target_vendor = "apple"))]
    std::thread::yield_now();
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn yielding_lets_another_thread_run() {
        let set = AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| set.store(true, Ordering::Release));
            while !set.load(Ordering::Acquire) {
                super::yield_now();
            }
        });
    }
}
