//! Where the threads that build pipelines run on a phone, whose cores differ. One the render thread
//! starts inherits its cores, where it would compete with the SPU lanes.

use std::ffi::CStr;

/// This thread, a helper, off the top core, which is the main thread's. `background`: on the small
/// ones only, at a low priority.
#[allow(clippy::missing_const_for_fn, reason = "not on Android")]
pub(super) fn place(name: &CStr, background: bool) {
    #[cfg(target_os = "android")]
    {
        unsafe extern "C" {
            /// The game's (`aph_hooks.h`).
            fn aph_place_helper(name: *const std::ffi::c_char, background: std::ffi::c_int);
        }
        // SAFETY: a C string.
        unsafe { aph_place_helper(name.as_ptr(), background.into()) };
    }
    #[cfg(not(target_os = "android"))]
    let _ = (name, background);
}

/// This thread on any core: nothing else runs meanwhile.
#[allow(clippy::missing_const_for_fn, reason = "not on Android")]
pub(super) fn every_core() {
    #[cfg(target_os = "android")]
    // SAFETY: plain calls; the set is all zeros, which is an empty one, and every core is within it.
    unsafe {
        let mut all: libc::cpu_set_t = std::mem::zeroed();
        let n = usize::try_from(libc::sysconf(libc::_SC_NPROCESSORS_CONF)).unwrap_or(0);
        for core in 0..n.min(libc::CPU_SETSIZE) {
            libc::CPU_SET(core, &mut all);
        }
        libc::sched_setaffinity(0, size_of_val(&all), &raw const all);
    }
}
