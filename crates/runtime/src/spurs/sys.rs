//! The rest of the runtime the SPURS HLE calls: the SPU taskset engine and workload dispatch
//! (`spu_workload.c`), the policy-module runner (`spurs_policy.c`), lv2 event objects
//! (`sys_event.c`) and the coherence watch (`spu_coherency.c`), all still C.
//!
//! Each is a safe wrapper here. A test build links none of the C, so the wrappers do nothing
//! there (and report "not found" or "no image").

use std::ffi::{c_int, c_void};

use crate::spu::mfc::ctx::SpuCtx;

/// A lifted SPU entry point.
pub type Entry = unsafe extern "C" fn(*mut SpuCtx);

/// `struct spu_coh_watch` (`spu_coherency.h`): a caller-owned node on a line's watch list.
#[repr(C)]
pub struct Watch {
    line: u32,
    wake: Option<unsafe extern "C" fn(*mut c_void)>,
    opaque: *mut c_void,
    next: *mut Watch,
}

impl Watch {
    pub const fn new() -> Self {
        Self {
            line: 0,
            wake: None,
            opaque: std::ptr::null_mut(),
            next: std::ptr::null_mut(),
        }
    }
}

#[cfg(not(test))]
mod c {
    use super::{Entry, SpuCtx, Watch, c_int, c_void};

    unsafe extern "C" {
        pub static mut g_spu_line_commit_hook: Option<extern "C" fn(u32)>;
        pub fn spu_taskset_signal_task(ts: u32, task: u32);
        pub fn spu_ef_bits_post(obj: u32, bits: u16);
        pub fn spu_taskset_signal_parked_obj(ts: u32, obj: u32) -> c_int;
        pub fn spu_taskset_latch_wake(ts: u32);
        pub fn spu_taskset_register(ts: u32);
        pub fn spu_taskset2_register(ts: u32);
        pub fn spu_taskset_mark_running(ts: u32, task: u32);
        pub fn spu_taskset2_set_exit(ts: u32, task: u32, exited: c_int, code: u32);
        pub fn sys_event_flag_create_host(id_out: u32, init: u64) -> i64;
        pub fn sys_event_queue_push_by_id(q: u32, source: u64, d1: u64, d2: u64, d3: u64) -> c_int;
        pub fn sys_event_queue_cancel_by_id(q: u32);
        pub fn sys_event_queue_uncancel_by_id(q: u32);
        pub fn spu_elf_image_size(image: *const u8, max: usize) -> usize;
        pub fn spu_workload_dispatch_async(image: *const u8, size: u32, args: u64) -> c_int;
        pub fn spu_workload_dispatch_job(image: *const u8, size: u32, job: u32, desc: u32)
        -> c_int;
        pub fn spu_workload_fingerprint(data: *const c_void, n: usize) -> u64;
        pub fn spu_workload_find_img(fp: u64, image_id: *mut c_int) -> Option<Entry>;
        pub fn spu_run_policy_module(
            entry: Entry,
            image_id: c_int,
            pm: *const u8,
            pm_size: u32,
            data: u64,
            wid: u32,
            spurs: u32,
            spu_num: u32,
        ) -> c_int;
        pub fn spurs_policy_release_instance(ea: u32);
        pub fn spurs_policy_release_workload(ea: u32, wid: u32) -> c_int;
        pub fn spu_coh_watch_add(
            w: *mut Watch,
            line: u32,
            wake: unsafe extern "C" fn(*mut c_void),
            opaque: *mut c_void,
        );
        pub fn spu_coh_watch_remove(w: *mut Watch);
        pub fn spu_run_with_halt(entry: Entry, ctx: *mut SpuCtx) -> c_int;
        pub fn spu_mfc_release(ctx: *mut SpuCtx);
        pub fn spu_coh_unregister(ctx: *mut SpuCtx);
    }
}

/// Installs the SPU line-commit hook (an atomic committed to a 128-byte line).
pub fn set_commit_hook(f: extern "C" fn(u32)) {
    #[cfg(not(test))]
    // SAFETY: a plain function-pointer store; the C reads it on each commit, and only this
    // module writes it, always the same function.
    unsafe {
        c::g_spu_line_commit_hook = Some(f);
    }
    #[cfg(test)]
    let _ = f;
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
    fn spu_taskset_signal_task(ts: u32, task: u32) = on_signal(ts, task);
    fn spu_ef_bits_post(obj: u32, bits: u16) = ();
    fn spu_taskset_signal_parked_obj(ts: u32, obj: u32) -> c_int = 0;
    fn spu_taskset_latch_wake(ts: u32) = ();
    fn spu_taskset_register(ts: u32) = ();
    fn spu_taskset2_register(ts: u32) = ();
    fn spu_taskset_mark_running(ts: u32, task: u32) = ();
    fn spu_taskset2_set_exit(ts: u32, task: u32, exited: c_int, code: u32) = ();
    fn sys_event_flag_create_host(id_out: u32, init: u64) -> i64 = 0;
    fn sys_event_queue_push_by_id(q: u32, source: u64, d1: u64, d2: u64, d3: u64) -> c_int = 0;
    fn sys_event_queue_cancel_by_id(q: u32) = ();
    fn sys_event_queue_uncancel_by_id(q: u32) = ();
    fn spurs_policy_release_instance(ea: u32) = ();
    fn spurs_policy_release_workload(ea: u32, wid: u32) -> c_int = 0;
}

#[cfg(test)]
type OnSignal = Option<fn(u32, u32)>;

#[cfg(test)]
thread_local! {
    /// What a test does when a task is signalled.
    pub static ON_SIGNAL: std::cell::Cell<OnSignal> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn on_signal(ts: u32, task: u32) {
    if let Some(f) = ON_SIGNAL.get() {
        f(ts, task);
    }
}

/// The size of the SPU ELF at `image` (host bytes), 0 when it isn't one.
pub fn elf_image_size(image: *const u8, max: usize) -> usize {
    #[cfg(not(test))]
    // SAFETY: `image` points into guest memory, which spans `max` bytes past it.
    return unsafe { c::spu_elf_image_size(image, max) };
    #[cfg(test)]
    return {
        let _ = (image, max);
        0
    };
}

/// Starts the lifted SPU program `image` on its own thread.
pub fn dispatch_async(image: *const u8, size: u32, args: u64) {
    #[cfg(not(test))]
    // SAFETY: `image..image+size` is guest memory.
    unsafe {
        c::spu_workload_dispatch_async(image, size, args);
    }
    #[cfg(test)]
    let _ = (image, size, args);
}

/// Runs a job's lifted image on the calling thread.
pub fn dispatch_job(image: *const u8, size: u32, job: u32, desc: u32) {
    #[cfg(not(test))]
    // SAFETY: `image..image+size` is guest memory.
    unsafe {
        c::spu_workload_dispatch_job(image, size, job, desc);
    }
    #[cfg(test)]
    let _ = (image, size, job, desc);
}

/// The lifted image whose bytes fingerprint as `data`: its entry and image id.
pub fn find_image(data: *const u8, len: u32) -> (u64, Option<(Entry, c_int)>) {
    #[cfg(not(test))]
    {
        // SAFETY: `data..data+len` is guest memory.
        let fp = unsafe { c::spu_workload_fingerprint(data.cast(), len as usize) };
        let mut id: c_int = 0;
        // SAFETY: `id` outlives the call.
        let f = unsafe { c::spu_workload_find_img(fp, &raw mut id) };
        (fp, f.map(|f| (f, id)))
    }
    #[cfg(test)]
    {
        let _ = (data, len);
        (0, None)
    }
}

/// Runs a policy module to its return on the calling thread.
#[allow(clippy::too_many_arguments, reason = "the C runner's parameters")]
pub fn run_policy_module(
    entry: Entry,
    image_id: c_int,
    pm: *const u8,
    pm_size: u32,
    data: u64,
    wid: u32,
    spurs: u32,
    spu_num: u32,
) {
    #[cfg(not(test))]
    // SAFETY: `pm..pm+pm_size` is guest memory and `entry` a lifted function.
    unsafe {
        c::spu_run_policy_module(entry, image_id, pm, pm_size, data, wid, spurs, spu_num);
    }
    #[cfg(test)]
    let _ = (entry, image_id, pm, pm_size, data, wid, spurs, spu_num);
}

/// Adds `w` to `line`'s watch list. The caller holds the lock-line lock, and keeps `w` alive
/// and in place until [`watch_remove`].
pub fn watch_add(w: *mut Watch, line: u32, wake: unsafe extern "C" fn(*mut c_void), opaque: usize) {
    #[cfg(not(test))]
    // SAFETY: the caller's contract.
    unsafe {
        c::spu_coh_watch_add(w, line, wake, opaque as *mut c_void);
    }
    #[cfg(test)]
    let _ = (w, line, wake, opaque);
}

/// Takes `w` off its watch list, under the lock-line lock.
pub fn watch_remove(w: *mut Watch) {
    #[cfg(not(test))]
    // SAFETY: `w` was added by `watch_add` (or never: the C ignores an unlisted node).
    unsafe {
        c::spu_coh_watch_remove(w);
    }
    #[cfg(test)]
    let _ = w;
}

/// Runs `entry` on `ctx` until it stops, then releases the context's MFC engine and takes it
/// off the coherence lists.
pub fn run_lifted(entry: Entry, ctx: &mut SpuCtx) {
    #[cfg(not(test))]
    // SAFETY: `ctx` is a reset context whose `ls` is its own store, alive for the calls.
    unsafe {
        c::spu_run_with_halt(entry, ctx);
        c::spu_mfc_release(ctx);
        c::spu_coh_unregister(ctx);
    }
    #[cfg(test)]
    let _ = (entry, ctx);
}
