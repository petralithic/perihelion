//! What the MFC engine needs from the rest of the runtime: guest memory, the reservation
//! (coherence) protocol, the title and tool hooks, and a clock.
//!
//! The engine is generic over [`Host`], so the runtime's [`CHost`] (the C globals and
//! functions, reached directly) compiles to the same code a hand-written engine would, and
//! tests run the same engine against an in-memory host.

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, AtomicPtr, AtomicU8, AtomicU32, Ordering};
use std::time::Instant;

use super::ctx::Spu;
use super::repeat::Backoff;

/// `g_spu_get_copy_hook`: a title's own copy of a GET (nonzero: it copied).
pub type CopyHook = unsafe extern "C" fn(
    spu: *mut c_void,
    ls: *const u8,
    lsa: u32,
    ea: u32,
    size: u32,
    dst: *mut u8,
    src: *const u8,
) -> c_int;
/// `g_spu_put_skip_hook`: a title's look at a PUT into a reserved line, under the lock-line
/// lock (nonzero: drop the copy).
pub type PutSkipHook =
    unsafe extern "C" fn(spu: *mut c_void, ls: *const u8, lsa: u32, ea: u32, size: u32) -> c_int;
/// `g_spu_xfer_hook`: told of every transfer after its copy.
pub type XferHook =
    unsafe extern "C" fn(spu: *const c_void, cmd: u32, lsa: u32, ea: u32, size: u32);
/// `g_spu_put_hook`.
pub type PutHook = unsafe extern "C" fn(ea: u32, size: u32);
/// `g_audio_put_hook`.
pub type AudioPutHook = unsafe extern "C" fn(ea: u32, lsa: u32, size: u32);

/// `g_spu_get_copy_hook_size`: the one GET size the title's copy hook can take (it returns 0 for
/// every other size without looking further), or 0 when it may take any size. A title sets it
/// beside the hook, before any SPU runs, and the engine then skips the call for other sizes. A
/// gather list calls the hook once per element, so a hook that saves registers and checks a
/// stack guard before its size test (A Crack in Time's collision record copy) costs about 10 ns
/// an element otherwise.
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static g_spu_get_copy_hook_size: AtomicU32 = AtomicU32::new(0);

/// The runtime around the engine.
///
/// # Safety
///
/// [`Host::guest`] is the base of the 4 GiB guest space (or null), and every range
/// [`Host::committed`] accepts is readable and writable there.
pub unsafe trait Host {
    /// Guest memory's base (`vm_base`), or null before the VM is up.
    fn guest(&self) -> *mut u8;
    /// Whether `[ea, ea + size)` is committed guest memory (committing it on first touch).
    fn committed(&self, ea: u32, size: u32) -> bool;
    /// Whether some SPU holds a reservation on the 128-byte line at `line`.
    fn reserved(&self, line: u32) -> bool;
    /// Whether some SPU holds a reservation on any line of `[ea, ea + size)`; `size` > 0.
    fn any_reserved(&self, ea: u32, size: u32) -> bool {
        lines(ea, size).any(|l| self.reserved(l))
    }
    /// Takes and releases the lock-line lock (`spu_lockline_lock`).
    fn lock(&self);
    fn unlock(&self);
    /// Under the lock: shuts lock-free PPU stores out of `[ea, ea + n)` until the unlock.
    fn soft_enter(&self, ea: u32, n: u32);
    /// The line at `line` was written by `spu`: every other holder loses its reservation.
    fn notify_except(&self, line: u32, spu: Spu);
    /// Sibling lane `ea`'s local store (the 0xF0000000 window), or null.
    fn lane_window(&self, spu: Spu, ea: u32) -> *mut u8;
    /// A title's copy of a GET into `dst` from `src`: true when it made the copy.
    fn copy_hook(
        &self,
        spu: Spu,
        lsa: u32,
        ea: u32,
        size: u32,
        dst: *mut u8,
        src: *const u8,
    ) -> bool;
    /// Whether a title PUT hook is installed (it sees reserved spans whole, under the lock).
    fn has_put_skip(&self) -> bool;
    /// The title PUT hook: true to drop the copy.
    fn put_skip(&self, spu: Spu, lsa: u32, ea: u32, size: u32) -> bool;
    /// After a GET's copy: the transfer hook and the overlay bookkeeping.
    fn after_get(&self, spu: Spu, cmd: u32, lsa: u32, ea: u32, size: u32);
    /// After a PUT's copy: the line ring, the PUT, transfer and audio hooks, the watch address.
    fn after_put(&self, spu: Spu, cmd: u32, lsa: u32, ea: u32, size: u32);
    /// A list parked at a stall-and-notify element (event bit 2 is already raised): defer the
    /// interrupt and wake the SPU's waiters.
    fn stalled(&self, spu: Spu);
    /// A monotonic clock in milliseconds, never 0.
    fn now_ms(&self) -> u64;
    /// The repeat watchdog's wait.
    fn backoff(&self, b: Backoff);
    /// Tool hooks a diagnostic switches on (`SPU_LOCKGUARD`, `SPU_DMA_RING`, `SPU_LS_WATCH`).
    fn lockguard(&self, _spu: Spu, _ea: u32, _src: *const u8, _size: u32) {}
    fn ring_note(&self, _cmd: u32, _lsa: u32, _ea: u32, _size: u32) {}
    fn ls_watch(&self) -> &[u32] {
        &[]
    }
    /// `g_barrier_sync_watch`: the guest address the PPU barrier probe armed, or 0.
    fn barrier_watch(&self) -> u32 {
        0
    }
}

/// The 128-byte lines of `[ea, ea + size)`, by address; `size` > 0.
pub fn lines(ea: u32, size: u32) -> impl Iterator<Item = u32> {
    let last = (u64::from(ea) + u64::from(size) - 1).min(u64::from(u32::MAX)) & !127;
    (u64::from(ea & !127)..=last).step_by(128).map(|l| l as u32)
}

// ---------------------------------------------------------------------------------------------
// The runtime's host: ps3recomp's globals and functions.

/// `MEMORY_BASIC_INFORMATION`. Win32 keeps a `PartitionId` halfword in the padding after
/// `AllocationProtect`; the field offsets the engine reads are the same in ps3recomp's POSIX
/// shim (`win32_compat.h`).
#[repr(C)]
struct Mbi {
    base: *mut c_void,
    alloc_base: *mut c_void,
    alloc_protect: u32,
    region_size: usize,
    state: u32,
    protect: u32,
    kind: u32,
}
const MEM_COMMIT: u32 = 0x1000;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_NOACCESS: u32 = 0x01;
const PAGE_GUARD: u32 = 0x100;

unsafe extern "system" {
    fn VirtualQuery(p: *const c_void, mbi: *mut Mbi, len: usize) -> usize;
    fn VirtualAlloc(p: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
}

#[allow(non_upper_case_globals)]
unsafe extern "C" {
    static vm_base: *mut u8;
    /// `spu_coherency.c`'s reservation bitmap (a bit per 128-byte line) and whether any SPU has
    /// reserved a line yet.
    static spu_coh_bitmap_g: AtomicU8;
    static spu_coh_armed_g: AtomicI32;
    static g_spu_coh_soft_enter_fn: AtomicPtr<c_void>;
    static g_spu_get_copy_hook: AtomicPtr<c_void>;
    static g_spu_put_skip_hook: AtomicPtr<c_void>;
    static g_spu_put_hook: AtomicPtr<c_void>;
    static g_spu_xfer_hook: AtomicPtr<c_void>;
    static g_audio_put_hook: AtomicPtr<c_void>;
    static g_aph_ring_on: AtomicI32;
    static g_aph_watch_ea: AtomicU32;
    static g_barrier_sync_watch: AtomicU32;
    static g_sn_defer_ctx: AtomicPtr<c_void>;
    static g_sn_defer: AtomicU32;
    fn spu_lockline_lock();
    fn spu_lockline_unlock();
    fn spu_coh_notify_write_except(ea: u32, spu: *const c_void);
    fn spurs_lane_ls_window(spu: *mut c_void, ea: u32) -> *mut u8;
    fn spu_overlay_note_get(spu: *mut c_void, ea: u32, ls: *const u8, size: u32);
    fn spu_lockguard_check(
        spu: *mut c_void,
        ea: u32,
        src: *const u8,
        size: u32,
        what: *const c_char,
    );
    fn spu_ls_watch_list(n: *mut c_int) -> *const c_uint;
    fn spu_sn_defer_ticks() -> c_uint;
    fn spu_ch_wake(spu: *mut c_void);
    fn spu_dma_ring_note(cmd: u32, lsa: u32, ea: u32, size: u32);
    fn aph_ring_note(op: c_char, id: u32, pc: u32, ea: u32, only_if_changed: c_int);
    fn aph_watch_hit(spu: *const c_void, ea: u32, size: u32);
}

/// A C hook pointer as the function type it is.
///
/// # Safety
///
/// `p` holds null or a function of type `F`.
unsafe fn hook<F: Copy>(p: &AtomicPtr<c_void>, order: Ordering) -> Option<F> {
    let f = p.load(order);
    // SAFETY: as this function's; `F` is a function pointer, the size of a data pointer.
    (!f.is_null()).then(|| unsafe { std::mem::transmute_copy::<*mut c_void, F>(&f) })
}

/// `vm_base`, as it is now (C writes it once, before any SPU runs).
///
/// # Safety
///
/// The runtime is linked.
unsafe fn vm_base_now() -> *mut u8 {
    // SAFETY: as this function's; a pointer-sized global.
    unsafe { std::ptr::read_volatile(&raw const vm_base) }
}

/// ps3recomp's runtime.
pub struct CHost;

/// Whether 64 KiB guest page `page` is committed, committing it on first touch. A cache of
/// `VirtualQuery`: the fault handler seeds the bitmap, regions the host commits directly (a
/// backend's VRAM window) are learnt on first touch, so the steady state is a bit test.
fn page_committed(base: *mut u8, page: u32) -> bool {
    let byte = &crate::spu::pagemap::g_vm_page_bitmap[(page >> 3) as usize & 8191];
    let bit = 1u8 << (page & 7);
    if byte.load(Ordering::Relaxed) & bit != 0 {
        return true;
    }
    let p = base.wrapping_add((page as usize) << 16).cast::<c_void>();
    let mut mbi = std::mem::MaybeUninit::<Mbi>::zeroed();
    // SAFETY: a query of an address in the reservation; `mbi` is writable.
    if unsafe { VirtualQuery(p, mbi.as_mut_ptr(), size_of::<Mbi>()) } == 0 {
        return false;
    }
    // SAFETY: zeroed, then filled by the query.
    let mbi = unsafe { mbi.assume_init() };
    if mbi.state != MEM_COMMIT {
        // SAFETY: commits one page inside the guest reservation.
        if unsafe { VirtualAlloc(p, 0x1_0000, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
            return false;
        }
    } else if mbi.protect & (PAGE_NOACCESS | PAGE_GUARD) != 0 {
        return false;
    }
    byte.fetch_or(bit, Ordering::Relaxed);
    true
}

/// `mfc_ea_range_committed`: whether `[ea, ea + size)` (the low 32 bits of `ea`) is committed.
pub fn range_committed(ea: u32, size: u32) -> bool {
    // SAFETY: a C global, set before any SPU runs.
    let base = unsafe { vm_base_now() };
    if size == 0 || u64::from(ea) + u64::from(size) > 1 << 32 || base.is_null() {
        return false;
    }
    let (first, last) = (ea >> 16, (ea + (size - 1)) >> 16);
    page_committed(base, first) && (first == last || page_committed(base, last))
}

/// A monotonic millisecond clock from 1.
fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

// SAFETY: `vm_base` is the guest space, and `range_committed` accepts committed ranges only.
unsafe impl Host for CHost {
    #[inline]
    fn guest(&self) -> *mut u8 {
        // SAFETY: a C global.
        unsafe { vm_base_now() }
    }

    #[inline]
    fn committed(&self, ea: u32, size: u32) -> bool {
        range_committed(ea, size)
    }

    #[inline]
    fn reserved(&self, line: u32) -> bool {
        // SAFETY: the bitmap covers every line of the 4 GiB space.
        unsafe {
            spu_coh_armed_g.load(Ordering::Relaxed) != 0
                && (*(&raw const spu_coh_bitmap_g).add((line >> 10) as usize))
                    .load(Ordering::Relaxed)
                    >> (line >> 7 & 7)
                    & 1
                    != 0
        }
    }

    /// A byte of the bitmap (eight lines, 1 KiB) at a time, and nothing at all until some SPU
    /// has reserved a line.
    #[inline]
    fn any_reserved(&self, ea: u32, size: u32) -> bool {
        // SAFETY: C globals; the bitmap covers every line of the 4 GiB space.
        unsafe {
            if spu_coh_armed_g.load(Ordering::Relaxed) == 0 {
                return false;
            }
            let (lo, hi) = (ea >> 7, (ea + (size - 1)) >> 7);
            let (b0, b1) = (lo >> 3, hi >> 3);
            (b0..=b1).any(|b| {
                let from = if b == b0 { lo & 7 } else { 0 };
                let to = if b == b1 { hi & 7 } else { 7 };
                let mask = (0xFFu32 << from & 0xFF >> (7 - to)) as u8;
                (*(&raw const spu_coh_bitmap_g).add(b as usize)).load(Ordering::Relaxed) & mask != 0
            })
        }
    }

    fn lock(&self) {
        // SAFETY: the runtime's lock-line lock.
        unsafe { spu_lockline_lock() }
    }

    fn unlock(&self) {
        // SAFETY: as `lock`, held by this thread.
        unsafe { spu_lockline_unlock() }
    }

    fn soft_enter(&self, ea: u32, n: u32) {
        // SAFETY: set (release) before the first soft line exists; a `fn(u32, u32)`.
        if let Some(f) = unsafe {
            hook::<unsafe extern "C" fn(u32, u32)>(&g_spu_coh_soft_enter_fn, Ordering::Acquire)
        } {
            // SAFETY: called with the lock held, as its contract asks.
            unsafe { f(ea, n) }
        }
    }

    fn notify_except(&self, line: u32, spu: Spu) {
        // SAFETY: the coherence protocol's notice.
        unsafe { spu_coh_notify_write_except(line, spu.as_c()) }
    }

    fn lane_window(&self, spu: Spu, ea: u32) -> *mut u8 {
        // SAFETY: the SPURS lane table's lookup.
        unsafe { spurs_lane_ls_window(spu.as_c(), ea) }
    }

    #[inline]
    fn copy_hook(
        &self,
        spu: Spu,
        lsa: u32,
        ea: u32,
        size: u32,
        dst: *mut u8,
        src: *const u8,
    ) -> bool {
        #![allow(
            clippy::not_unsafe_ptr_arg_deref,
            reason = "`Host` is an unsafe trait: the engine passes ranges it checked"
        )]
        let only = g_spu_get_copy_hook_size.load(Ordering::Relaxed);
        if only != 0 && only != size {
            return false;
        }
        // SAFETY: a `CopyHook` or null; it receives valid ranges.
        unsafe {
            hook::<CopyHook>(&g_spu_get_copy_hook, Ordering::Relaxed)
                .is_some_and(|h| h(spu.as_c(), spu.ls_ptr(), lsa, ea, size, dst, src) != 0)
        }
    }

    fn has_put_skip(&self) -> bool {
        // SAFETY: a C global.
        !unsafe { g_spu_put_skip_hook.load(Ordering::Relaxed) }.is_null()
    }

    fn put_skip(&self, spu: Spu, lsa: u32, ea: u32, size: u32) -> bool {
        // SAFETY: a `PutSkipHook` or null.
        unsafe {
            hook::<PutSkipHook>(&g_spu_put_skip_hook, Ordering::Relaxed)
                .is_some_and(|h| h(spu.as_c(), spu.ls_ptr(), lsa, ea, size) != 0)
        }
    }

    #[inline]
    fn after_get(&self, spu: Spu, cmd: u32, lsa: u32, ea: u32, size: u32) {
        // SAFETY: the hooks' types; acquire pairs with the release that installs the transfer
        // hook (aph_xfer_hook_set).
        unsafe {
            if let Some(h) = hook::<XferHook>(&g_spu_xfer_hook, Ordering::Acquire) {
                h(spu.as_c(), cmd, lsa, ea, size);
            }
            spu_overlay_note_get(spu.as_c(), ea, spu.ls_ptr().add(lsa as usize), size);
        }
    }

    #[inline]
    fn after_put(&self, spu: Spu, cmd: u32, lsa: u32, ea: u32, size: u32) {
        // SAFETY: C globals and the hooks' types, as `after_get`.
        unsafe {
            if g_aph_ring_on.load(Ordering::Relaxed) != 0 {
                for l in lines(ea, size) {
                    aph_ring_note(b'D' as c_char, spu.spu_id(), spu.pc(), l, 0);
                }
            }
            if let Some(h) = hook::<PutHook>(&g_spu_put_hook, Ordering::Relaxed) {
                h(ea, size);
            }
            if let Some(h) = hook::<XferHook>(&g_spu_xfer_hook, Ordering::Acquire) {
                h(spu.as_c(), cmd, lsa, ea, size);
            }
            if let Some(h) = hook::<AudioPutHook>(&g_audio_put_hook, Ordering::Relaxed) {
                h(ea, lsa, size);
            }
            if g_aph_watch_ea.load(Ordering::Relaxed) != 0 {
                aph_watch_hit(spu.as_c(), ea, size);
            }
        }
    }

    #[cold]
    fn stalled(&self, spu: Spu) {
        // SAFETY: the drain loop's deferral globals and the SPU's wake.
        unsafe {
            // A real MFC runs a queued list asynchronously, so the notification lands after
            // the arming code finishes; the drain holds the interrupt off a few ticks to match.
            let ticks = spu_sn_defer_ticks();
            if ticks != 0 {
                g_sn_defer_ctx.store(spu.as_c(), Ordering::Relaxed);
                g_sn_defer.store(ticks, Ordering::Relaxed);
            }
            spu_ch_wake(spu.as_c());
        }
    }

    fn now_ms(&self) -> u64 {
        now_ms()
    }

    #[cold]
    fn backoff(&self, b: Backoff) {
        match b {
            Backoff::None => {}
            Backoff::Yield => std::thread::yield_now(),
            Backoff::Sleep => std::thread::sleep(std::time::Duration::from_millis(1)),
        }
    }

    #[cold]
    fn lockguard(&self, spu: Spu, ea: u32, src: *const u8, size: u32) {
        #![allow(
            clippy::not_unsafe_ptr_arg_deref,
            reason = "`Host` is an unsafe trait: the engine passes ranges it checked"
        )]
        // SAFETY: the guard reads `size` bytes at `src`, which the PUT is about to copy.
        unsafe { spu_lockguard_check(spu.as_c(), ea, src, size, c"PUT".as_ptr()) }
    }

    #[cold]
    fn ring_note(&self, cmd: u32, lsa: u32, ea: u32, size: u32) {
        // SAFETY: the runtime's transfer ring.
        unsafe { spu_dma_ring_note(cmd, lsa, ea, size) }
    }

    #[cold]
    fn ls_watch(&self) -> &[u32] {
        let mut n: c_int = 0;
        // SAFETY: the armed list, `n` entries, static in the runtime.
        unsafe {
            let p = spu_ls_watch_list(&raw mut n);
            if p.is_null() || n <= 0 {
                &[]
            } else {
                std::slice::from_raw_parts(p.cast::<u32>(), n as usize)
            }
        }
    }

    fn barrier_watch(&self) -> u32 {
        // SAFETY: a C global.
        unsafe { g_barrier_sync_watch.load(Ordering::Relaxed) }
    }
}

#[cfg(test)]
mod tests {
    use super::lines;

    #[test]
    fn lines_cover_the_span() {
        assert_eq!(lines(0x1000, 16).collect::<Vec<_>>(), [0x1000]);
        assert_eq!(lines(0x1070, 32).collect::<Vec<_>>(), [0x1000, 0x1080]);
        assert_eq!(lines(0x1000, 0x4000).count(), 128);
        assert_eq!(lines(0x1008, 0x4000).count(), 129);
        assert_eq!(lines(0xFFFF_FF80, 128).collect::<Vec<_>>(), [0xFFFF_FF80]);
    }
}
