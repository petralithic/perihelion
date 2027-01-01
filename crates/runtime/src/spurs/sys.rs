//! The rest of the runtime the SPURS HLE calls: the SPU's runs, the coherence watch
//! (`spu::coherency`) and lv2's event objects.
//!
//! Each is a safe wrapper here. In a test build most do nothing.

use std::ffi::{c_int, c_void};

use crate::spu::mfc::ctx::SpuCtx;

/// A lifted SPU entry point.
pub type Entry = crate::spu::run::SpuFn;

pub use crate::spu::coherency::Watch;

#[cfg(not(test))]
mod c {
    use super::c_int;

    unsafe extern "C" {
        pub fn sys_event_flag_create_host(id_out: u32, init: u64) -> i64;
        pub fn sys_event_queue_push_by_id(q: u32, source: u64, d1: u64, d2: u64, d3: u64) -> c_int;
        pub fn sys_event_queue_cancel_by_id(q: u32);
        pub fn sys_event_queue_uncancel_by_id(q: u32);
    }
}

/// Installs the SPU line-commit hook (an atomic committed to a 128-byte line).
pub fn set_commit_hook(f: extern "C" fn(u32)) {
    crate::spu::hooks::g_spu_line_commit_hook.store(
        f as *mut std::ffi::c_void,
        std::sync::atomic::Ordering::Release,
    );
}

macro_rules! wrap {
    ($(fn $name:ident($($a:ident: $t:ty),*) $(-> $r:ty)? = $dflt:expr;)*) => {$(
        #[allow(unused_variables, clippy::missing_const_for_fn, clippy::unused_unit, reason = "a no-op in tests")]
        pub fn $name($($a: $t),*) $(-> $r)? {
            #[cfg(not(test))]
            // SAFETY: a C runtime entry point taking plain values.
            return unsafe { c::$name($($a),*) };
            #[cfg(test)]
            return $dflt;
        }
    )*};
}

wrap! {
    fn sys_event_flag_create_host(id_out: u32, init: u64) -> i64 = 0;
    fn sys_event_queue_push_by_id(q: u32, source: u64, d1: u64, d2: u64, d3: u64) -> c_int = 0;
    fn sys_event_queue_cancel_by_id(q: u32) = ();
    fn sys_event_queue_uncancel_by_id(q: u32) = ();
}

/// Adds `w` to `line`'s watch list. The caller holds the lock-line lock, and keeps `w` alive
/// and in place until [`watch_remove`].
pub fn watch_add(w: *mut Watch, line: u32, wake: unsafe extern "C" fn(*mut c_void), opaque: usize) {
    #[cfg(not(test))]
    // SAFETY: the caller's contract.
    unsafe {
        crate::spu::coherency::spu_coh_watch_add(w, line, wake, opaque as *mut c_void);
    }
    #[cfg(test)]
    let _ = (w, line, wake, opaque);
}

/// Takes `w` off its watch list, under the lock-line lock.
pub fn watch_remove(w: *mut Watch) {
    #[cfg(not(test))]
    // SAFETY: `w` was added by `watch_add` (or never: the C ignores an unlisted node).
    unsafe {
        crate::spu::coherency::spu_coh_watch_remove(w);
    }
    #[cfg(test)]
    let _ = w;
}

/// Runs `entry` on `ctx` until the SPU halts, and says how it ended. A test build calls
/// `entry` itself.
///
/// `ctx` is a live context that only this thread uses.
pub fn run_until_halt(entry: Entry, ctx: *mut SpuCtx) -> c_int {
    #[cfg(not(test))]
    // SAFETY: the caller's contract, and `entry` is a lifted function.
    return unsafe { crate::spu::run::spu_run_with_halt(entry, ctx) };
    #[cfg(test)]
    {
        // SAFETY: as above.
        unsafe { entry(ctx) };
        0
    }
}

/// Takes a context off the coherence lists, before it is reset or freed. Nothing runs on it.
pub fn retire_context(ctx: *mut SpuCtx) {
    #[cfg(not(test))]
    // SAFETY: the caller's contract.
    unsafe {
        crate::spu::coherency::spu_coh_unregister(ctx);
    }
    #[cfg(test)]
    let _ = ctx;
}

/// Runs `entry` on `ctx` until it stops, then retires the context.
pub fn run_lifted(entry: Entry, ctx: &mut SpuCtx) {
    let ctx = std::ptr::from_mut(ctx);
    run_until_halt(entry, ctx);
    retire_context(ctx);
}
