//! PPU <-> SPU lock-line coherence: the lock-line lock, the reserved-line bitmap, soft lines,
//! the reservation holders and the lost-reservation notice.
//!
//! An SPU that issues GETLLAR holds a reservation on a 128-byte line and then waits for
//! someone else to change it; on hardware a store by any other processor to the line kills the
//! reservation and raises `SPU_EVENT_LR`. Here every line an SPU reserves is marked in a
//! bitmap, the PPU store paths check it and, on a hit, commit under the same lock-line lock the
//! SPU's GETLLAR/PUTLLC takes and then notify. The design notes for each part (the lock, soft
//! lines and their handshake, softening, the lock-free GETLLAR) are at the items below.
//!
//! Ported from ps3recomp's `runtime/spu/spu_coherency.c` (MIT, Copyright (c) 2026 Ned Heller /
//! sp00nznet and contributors, notice in `ps3recomp/LICENSE`). The C names and layouts stay,
//! since the C SPU runtime, the PPU loader and lifted code use them (`spu_coherency.h`,
//! `spu_coh_bitmap.h`). Changes from the C: Windows waits with `WaitOnAddress` directly (no
//! `LoadLibrary` lookup), and the `SPU_PUTLLC_WHY` log is gone.

#![allow(non_upper_case_globals)]

use std::cell::UnsafeCell;
use std::ffi::{c_int, c_void};
use std::ptr::null_mut;
use std::sync::OnceLock;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release, SeqCst};
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, fence,
};

use super::mfc::ctx::SpuCtx;

/// 128-byte lines.
pub const LINE_SHIFT: u32 = 7;
const LINES: usize = 1 << (32 - LINE_SHIFT);
/// A bit per line of the 32-bit space: 4 MiB, of which only the pages around reserved lines
/// are ever touched.
const BITMAP: usize = LINES / 8;
/// The SPU external event: lock-line reservation lost.
pub const EVENT_LR: u32 = 0x400;
const WAKE_MAX: usize = 16;
/// Soft lines with a quad mask, `(line + 1) << 8 | mask`; 0 is empty.
const SOFT_TAB: usize = 4096;
/// Lock-free soft stores in flight, `line + 1`; 0 is free.
const SOFT_SLOTS: usize = 16;
const SOFT_ALL: u32 = u32::MAX;
/// Lines a title wanted hard that the soft table had no room for; when this fills too,
/// softening stops for the run.
const SOFT_PINS: usize = 64;
const PREFETCH: usize = 4;

/// C `unsigned long`.
#[cfg(any(windows, target_pointer_width = "32"))]
pub type CULong = AtomicU32;
#[cfg(not(any(windows, target_pointer_width = "32")))]
pub type CULong = AtomicU64;

/// `spu_coh_bitmap_g`: the reserved-line bitmap, read inline by the PPU store paths.
#[unsafe(no_mangle)]
pub static spu_coh_bitmap_g: [AtomicU8; BITMAP] = [const { AtomicU8::new(0) }; BITMAP];
/// `spu_coh_soft_g`: a line's soft bit (see [`spu_coh_soft_mark`]).
#[unsafe(no_mangle)]
pub static spu_coh_soft_g: [AtomicU8; BITMAP] = [const { AtomicU8::new(0) }; BITMAP];
/// `spu_coh_armed_g`: nonzero from the first reservation on.
#[unsafe(no_mangle)]
pub static spu_coh_armed_g: AtomicI32 = AtomicI32::new(0);

/// Lost-reservation events delivered.
#[unsafe(no_mangle)]
pub static g_spu_lr_raise: CULong = CULong::new(0);
/// Lines marked in the bitmap.
#[unsafe(no_mangle)]
pub static g_spu_coh_lines: CULong = CULong::new(0);
/// Writes [`spu_coh_notify_write`] was told of.
#[unsafe(no_mangle)]
pub static g_spu_coh_writes: CULong = CULong::new(0);
/// Of those, PPU stores (counted by the PPU loader).
#[unsafe(no_mangle)]
pub static g_ppu_coh_stores: CULong = CULong::new(0);
/// PPU stores into soft lines that took the lock-free path.
#[unsafe(no_mangle)]
pub static g_ppu_coh_soft_stores: CULong = CULong::new(0);
/// Lines softened.
#[unsafe(no_mangle)]
pub static g_spu_coh_softened: CULong = CULong::new(0);
/// [`aph_spu_kick`] calls that kicked.
#[unsafe(no_mangle)]
pub static g_spu_kicks: CULong = CULong::new(0);

/// Title hooks (null for every other title): `g_coh_write_hook(ea)` sees every write
/// [`spu_coh_notify_write`] is told of, lock held; `g_spu_get_copy_hook` may make a DMA GET's
/// copy itself; `g_spu_put_skip_hook` may drop a DMA PUT into a reserved line's copy.
#[unsafe(no_mangle)]
pub static g_coh_write_hook: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
#[unsafe(no_mangle)]
pub static g_spu_get_copy_hook: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
#[unsafe(no_mangle)]
pub static g_spu_put_skip_hook: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

/// The lifted PPU stores' gate (`PPU_FASTMEM`): nonzero for every line whose stores must take
/// the slow path, set with the line's bitmap bit and never cleared. The C header defines it
/// weak in every C file; this strong definition is the one when both are linked.
#[cfg(all(
    target_arch = "aarch64",
    any(target_vendor = "apple", target_os = "linux", target_os = "android")
))]
#[unsafe(no_mangle)]
pub static ppu_st_slow_g: [AtomicU8; LINES] = [const { AtomicU8::new(0) }; LINES];

/// The reserved-line bitmap, for the lifted PPU stores' inline test. Null until the first
/// reservation.
#[unsafe(no_mangle)]
pub static g_spu_coh_bits: AtomicPtr<u8> = AtomicPtr::new(null_mut());

/// The reserved-line bitmap, a bit per 128-byte line; null until the first reservation.
pub fn bitmap() -> *const u8 {
    g_spu_coh_bits.load(Acquire)
}

#[cfg(not(test))]
fn wake_sleeper(c: *mut SpuCtx) {
    super::wait::wake(c.addr());
}
#[cfg(test)]
use tests::wake_sleeper;

/// Ends PPU reservations of `ea`'s line.
#[cfg(not(test))]
use crate::ppu::reserve::ffi::ppu_resv_break_line;
#[cfg(test)]
const extern "C" fn ppu_resv_break_line(_: u32) {}

/// State only touched with the lock-line lock held.
struct Locked<T>(UnsafeCell<T>);
// SAFETY: every access holds the lock-line lock (see each use).
unsafe impl<T> Sync for Locked<T> {}

/// The contexts that may hold a reservation (every live virtual context may, between
/// scheduling quanta). A contiguous array: every notifier walks all of it, prefetching ahead.
static HOLDERS: Locked<Vec<*mut SpuCtx>> = Locked(UnsafeCell::new(Vec::new()));
/// Wakes the lock holder queued for after the unlock (a wake is a system call when the SPU
/// sleeps, and the woken SPU's first move is to take this lock).
static WAKES: [AtomicPtr<SpuCtx>; WAKE_MAX] = [const { AtomicPtr::new(null_mut()) }; WAKE_MAX];
static WAKE_N: AtomicUsize = AtomicUsize::new(0);
/// The lock holder's thread id, 0 when free; a thread only sees its own id here while it holds
/// the lock.
static OWNER: AtomicUsize = AtomicUsize::new(0);
/// The line whose lock-free soft stores the holder has shut out (`line + 1`, or all), 0 when
/// none; the unlock reopens it, with release.
static SOFT_GATE: AtomicU32 = AtomicU32::new(0);
static WATCHES: AtomicPtr<Watch> = AtomicPtr::new(null_mut());
/// A line was ever marked soft: the store paths start asking (lock held to write).
static SOFT_ANY: AtomicBool = AtomicBool::new(false);
static SOFT_TABLE: [AtomicU64; SOFT_TAB] = [const { AtomicU64::new(0) }; SOFT_TAB];
#[repr(C, align(128))]
struct Slot(AtomicU32);
static SOFT_SLOT: [Slot; SOFT_SLOTS] = [const { Slot(AtomicU32::new(0)) }; SOFT_SLOTS];
static PINS: [AtomicU32; SOFT_PINS] = [const { AtomicU32::new(0) }; SOFT_PINS];
static PIN_N: AtomicUsize = AtomicUsize::new(0);
static SOFTEN_OFF: AtomicBool = AtomicBool::new(false);
/// The last notify's line and whether it ended a reservation there (for softening).
static NOTIFY_LINE: AtomicU32 = AtomicU32::new(u32::MAX);
static NOTIFY_HIT: AtomicBool = AtomicBool::new(false);

#[inline]
fn pause() {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: a hint instruction.
    unsafe {
        std::arch::asm!("yield", options(nomem, nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    std::hint::spin_loop();
}

#[inline]
fn self_id() -> usize {
    #[cfg(unix)]
    // SAFETY: always callable.
    return unsafe { libc::pthread_self() } as usize;
    #[cfg(windows)]
    // SAFETY: always callable.
    return unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as usize;
}

// Field views of a context the C declares plain and accesses with `__atomic` builtins.
fn resv_valid<'a>(c: *mut SpuCtx) -> &'a AtomicI32 {
    // SAFETY: a live registered context; the field is aligned and only accessed atomically
    // across threads.
    unsafe { &(*c).resv_valid }
}
fn resv_ea<'a>(c: *mut SpuCtx) -> &'a AtomicU32 {
    // SAFETY: as `resv_valid`.
    unsafe { &(*c).resv_ea }
}
fn coh_listed<'a>(c: *mut SpuCtx) -> &'a AtomicI32 {
    // SAFETY: as `resv_valid`.
    unsafe { AtomicI32::from_ptr(&raw mut (*c).coh_listed) }
}
fn raise_lr(c: *mut SpuCtx) {
    // SAFETY: a live registered context.
    unsafe { (*c).event_status.fetch_or(EVENT_LR, SeqCst) };
}
fn holds(c: *mut SpuCtx, line: u32) -> bool {
    resv_valid(c).load(Relaxed) != 0 && resv_ea(c).load(Relaxed) & !127 == line
}
/// By the context's address alone, so a wake taken before the context went away does no harm.
fn wake(c: *mut SpuCtx) {
    wake_sleeper(c);
}

/// The holders (lock held, no other borrow live).
///
/// # Safety
/// The caller holds the lock-line lock.
#[allow(clippy::mut_from_ref)]
unsafe fn holders() -> &'static mut Vec<*mut SpuCtx> {
    // SAFETY: the caller's.
    unsafe { &mut *HOLDERS.0.get() }
}

fn take_wakes(out: &mut [*mut SpuCtx; WAKE_MAX]) -> usize {
    let n = WAKE_N.load(Relaxed);
    for (o, w) in out.iter_mut().zip(&WAKES).take(n) {
        *o = w.load(Relaxed);
    }
    WAKE_N.store(0, Relaxed);
    OWNER.store(0, Relaxed);
    n
}

fn run_wakes(w: &[*mut SpuCtx]) {
    for &c in w {
        wake(c);
    }
}

fn wake_later(c: *mut SpuCtx) {
    if OWNER.load(Relaxed) != self_id() {
        wake(c);
        return;
    }
    let n = WAKE_N.load(Relaxed);
    if WAKES[..n].iter().any(|w| w.load(Relaxed) == c) {
        return;
    }
    if n < WAKE_MAX {
        WAKES[n].store(c, Relaxed);
        WAKE_N.store(n + 1, Relaxed);
    } else {
        wake(c);
    }
}

fn soft_leave() {
    if SOFT_GATE.load(Relaxed) != 0 {
        SOFT_GATE.store(0, Release);
    }
}

#[cfg(not(windows))]
static LOCKLINE: AtomicI32 = AtomicI32::new(0);

/// Test-and-test-and-set: a waiter spins on a plain load and swaps only when the lock reads
/// free, so it doesn't keep taking the lock's cache line from the holder. The holder is an
/// ordinary host thread that can lose its CPU, so after 200 us of spinning a waiter sleeps,
/// 50 us at first and doubling to 1 ms, until the lock reads free (a sleep keeps the
/// uncontended unlock a single store). Parking sooner cost a frame on an M1 Pro, where the
/// lanes trade the lock with the main thread hundreds of times a frame.
#[cfg(not(windows))]
fn wait_free() {
    use std::time::{Duration, Instant};
    let mut t0: Option<Instant> = None;
    let mut n = 0u32;
    let mut sleep_ns = 0u64;
    while LOCKLINE.load(Relaxed) != 0 {
        pause();
        n = n.wrapping_add(1);
        if n & 63 != 0 {
            continue;
        }
        let now = Instant::now();
        let Some(t) = t0 else {
            t0 = Some(now);
            continue;
        };
        if now.duration_since(t) < Duration::from_micros(200) {
            continue;
        }
        sleep_ns = match sleep_ns {
            0 => 50_000,
            s if s < 500_000 => s * 2,
            _ => 1_000_000,
        };
        std::thread::sleep(Duration::from_nanos(sleep_ns));
    }
}

/// Takes the lock-line lock: one process-wide lock over every lock-line transaction, SPU and
/// PPU alike.
#[cfg(not(windows))]
#[inline]
pub fn lock() {
    while LOCKLINE.swap(1, Acquire) != 0 {
        wait_free();
    }
    OWNER.store(self_id(), Relaxed);
}

/// `spu_lockline_lock`: [`lock`].
#[unsafe(no_mangle)]
pub extern "C" fn spu_lockline_lock() {
    lock();
}

/// `spu_lockline_unlock`: [`unlock`].
#[unsafe(no_mangle)]
pub extern "C" fn spu_lockline_unlock() {
    unlock();
}

/// Releases the lock-line lock, then runs the wakes queued under it.
#[inline]
pub fn unlock() {
    if WAKE_N.load(Relaxed) != 0 {
        unlock_and_wake();
        return;
    }
    OWNER.store(0, Relaxed);
    release();
}

/// Reopens the soft lines and frees the lock.
#[inline]
fn release() {
    soft_leave();
    #[cfg(not(windows))]
    LOCKLINE.store(0, Release);
    #[cfg(windows)]
    win::release();
}

/// [`unlock`] with wakes queued. On its own, so the usual unlock has no list to clear.
#[cold]
#[inline(never)]
fn unlock_and_wake() {
    let mut w = [null_mut(); WAKE_MAX];
    let n = take_wakes(&mut w);
    release();
    run_wakes(&w[..n]);
}

/// Windows: the same test-and-test-and-set with a pause, a yield after a while, and then a
/// real wait on the lock word (`WaitOnAddress`), which frees the CPU a preempted holder needs.
#[cfg(windows)]
mod win {
    use super::{OWNER, Relaxed, self_id};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicI32, Ordering};
    use windows_sys::Win32::System::Threading::{
        SwitchToThread, WaitOnAddress, WakeByAddressSingle,
    };

    static LOCKLINE: AtomicI32 = AtomicI32::new(0);
    static WAITERS: AtomicI32 = AtomicI32::new(0);

    unsafe extern "C" {
        fn aph_few_cpus() -> std::ffi::c_int;
        fn aph_spin_count(legacy: u32, ns: u32) -> u32;
    }

    fn spin() -> u32 {
        static S: OnceLock<u32> = OnceLock::new();
        // SAFETY: plain C queries. 1.5 us or 49 us in this CPU's pauses.
        *S.get_or_init(|| unsafe {
            if aph_few_cpus() != 0 {
                aph_spin_count(128, 1500)
            } else {
                aph_spin_count(4096, 49_000)
            }
        })
    }

    pub fn lock() {
        if LOCKLINE.swap(1, Ordering::Acquire) == 0 {
            OWNER.store(self_id(), Relaxed);
            return;
        }
        let limit = spin();
        let (mut spins, mut rounds) = (0u32, 0u32);
        loop {
            while LOCKLINE.load(Relaxed) != 0 {
                std::hint::spin_loop();
                spins += 1;
                if spins < limit {
                    continue;
                }
                spins = 0;
                rounds += 1;
                if rounds < 3 {
                    // SAFETY: always callable.
                    unsafe { SwitchToThread() };
                    continue;
                }
                let held: i32 = 1;
                WAITERS.fetch_add(1, Ordering::SeqCst);
                if LOCKLINE.load(Ordering::SeqCst) != 0 {
                    // SAFETY: both pointers are valid for 4 bytes; a 1 ms bound.
                    unsafe {
                        WaitOnAddress(LOCKLINE.as_ptr().cast(), (&raw const held).cast(), 4, 1)
                    };
                }
                WAITERS.fetch_sub(1, Ordering::SeqCst);
            }
            if LOCKLINE.swap(1, Ordering::Acquire) == 0 {
                break;
            }
        }
        OWNER.store(self_id(), Relaxed);
    }

    pub fn release() {
        LOCKLINE.swap(0, Ordering::SeqCst);
        if WAITERS.load(Ordering::SeqCst) != 0 {
            // SAFETY: the lock word's address.
            unsafe { WakeByAddressSingle(LOCKLINE.as_ptr().cast()) };
        }
    }

    /// The short locks' wait: on a plain read with a pause; a yield every 1024.
    ///
    /// # Safety
    /// `lock` is a live `long`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn spu_spin_wait(lock: *const AtomicI32) {
        let mut spins = 0u32;
        // SAFETY: the caller's.
        while unsafe { &*lock }.load(Relaxed) != 0 {
            std::hint::spin_loop();
            spins += 1;
            if spins >= 1024 {
                spins = 0;
                // SAFETY: always callable.
                unsafe { SwitchToThread() };
            }
        }
    }
}
#[cfg(windows)]
pub use win::lock;

/// Takes the lock, runs `f`, releases it.
pub fn locked<R>(f: impl FnOnce() -> R) -> R {
    lock();
    let r = f();
    unlock();
    r
}

// --- Soft lines -------------------------------------------------------------------------------
//
// A title marks a line soft when it wants the PPU's stores into a few 16-byte quads of it under
// the lock (through `g_coh_write_hook`), as A Crack in Time's collision command record does;
// marking the whole line hard sent every PPU store into it through the lock. On a soft line
// only stores overlapping a marked quad take the lock; the rest are stored lock-free, and still
// break PPU reservations in the line.
//
// A lock-free soft store must never land inside a lock-line critical section that touches its
// line. Each such section calls `spu_coh_soft_enter` for its bytes once it holds the lock: on a
// soft line that closes the gate to soft stores (until the unlock) and waits out the ones in
// flight. The handshake, every access SEQ_CST but the release that ends a store:
//
//   PPU (spu_coh_soft_store)             lock holder (spu_coh_soft_enter)
//     CAS a free slot 0 -> line+1          gate = line+1 (or all)
//     load the gate: ours -> locked        load each slot: while it holds a gated line, spin
//     load the soft bit: 0 -> locked       ... the critical section ...
//     load the quad mask: hit -> locked    unlock: gate = 0
//     store, break PPU reservations
//     slot = 0 (release)
//
// Store buffering with SEQ_CST on both sides: either the holder's load of our slot comes after
// our CAS (it waits for us), or our load of the gate comes after its store and we take the
// lock. Line states (union bit, soft bit): (0,0) plain, (1,1) soft, (1,0) hard. A union bit is
// never cleared. No SPU holds a reservation on a soft line: the first reservation hardens it.
//
// Softening: a PPU store that took the locked path and found no holder, watch or pin softens
// the line again (one that ended a reservation does not: that SPU is likely to come back, and
// its GETLLAR fast path needs the line hard). See `spu_coh_soft_try_impl`.

fn soft_bit(line: u32, order: std::sync::atomic::Ordering) -> bool {
    spu_coh_soft_g[(line >> 3) as usize].load(order) >> (line & 7) & 1 != 0
}

const fn soft_hash(line: u32) -> usize {
    (line.wrapping_mul(0x9E37_79B1) >> (32 - 12)) as usize
}

/// The line's quad mask, 0 when it has no entry. Lock-free reader.
fn soft_mask(line: u32) -> u32 {
    let key = u64::from(line) + 1;
    let h = soft_hash(line);
    for p in 0..SOFT_TAB {
        let e = SOFT_TABLE[(h + p) & (SOFT_TAB - 1)].load(SeqCst);
        if e == 0 {
            return 0;
        }
        if e >> 8 == key {
            return (e & 0xFF) as u32;
        }
    }
    0
}

/// The quads of a line that `[off, off + n)` covers, as a mask (clipped to the line).
const fn quads(off: u32, n: u32) -> u32 {
    let n = if n == 0 { 1 } else { n };
    let end = if off + n > 128 { 128 } else { off + n };
    let (lo, hi) = (off >> 4, (end - 1) >> 4);
    ((2u32 << hi) - 1) & !((1u32 << lo) - 1) & 0xFF
}

/// A PPU store of `n` bytes from `src` to `host_dst` (guest `ea`) into a soft line, without the
/// lock: 1 when stored, 0 when the caller must take the locked path.
///
/// # Safety
/// `host_dst` and `src` are valid for `n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_coh_soft_store_impl(
    ea: u32,
    host_dst: *mut c_void,
    src: *const c_void,
    n: u32,
) -> c_int {
    let line = ea >> LINE_SHIFT;
    if !soft_bit(line, Relaxed) || (ea & 127) + n > 128 {
        return 0; // hard, or spills into the next line
    }
    // A slot from the stack address: distinct threads, distinct stacks.
    let probe = 0u8;
    let mut k = (((&raw const probe as usize) >> 14) as u32).wrapping_mul(0x9E37_79B1) >> 28;
    let mut slot = None;
    for _ in 0..SOFT_SLOTS {
        let s = &SOFT_SLOT[k as usize].0;
        if s.compare_exchange(0, line + 1, SeqCst, Relaxed).is_ok() {
            slot = Some(s);
            break;
        }
        k = (k + 1) & (SOFT_SLOTS as u32 - 1);
    }
    let Some(slot) = slot else { return 0 };
    let gate = SOFT_GATE.load(SeqCst);
    if gate == line + 1
        || gate == SOFT_ALL
        || !soft_bit(line, SeqCst)
        || soft_mask(line) & quads(ea & 127, n) != 0
    {
        slot.store(0, Release);
        return 0;
    }
    // One access per guest store, as the plain path compiles to.
    let (d, s) = (host_dst.cast::<u8>(), src.cast::<u8>());
    // SAFETY: the caller's; unaligned single accesses, as guest stores may be.
    unsafe {
        match n {
            1 => d.write_volatile(s.read()),
            2 => d
                .cast::<u16>()
                .write_unaligned(s.cast::<u16>().read_unaligned()),
            4 => d
                .cast::<u32>()
                .write_unaligned(s.cast::<u32>().read_unaligned()),
            8 => d
                .cast::<u64>()
                .write_unaligned(s.cast::<u64>().read_unaligned()),
            16 => {
                let (a, b) = (
                    s.cast::<u64>().read_unaligned(),
                    s.add(8).cast::<u64>().read_unaligned(),
                );
                d.cast::<u64>().write_unaligned(a);
                d.add(8).cast::<u64>().write_unaligned(b);
            }
            _ => std::ptr::copy_nonoverlapping(s, d, n as usize),
        }
        ppu_resv_break_line(ea);
    }
    slot.store(0, Release); // orders both before a holder's look
    g_ppu_coh_soft_stores.fetch_add(1, Relaxed);
    1
}

/// [`spu_coh_soft_enter_impl`], and only a load while there are no soft lines. Lock held.
#[inline]
pub fn soft_enter(ea: u32, n: u32) {
    if SOFT_ANY.load(Relaxed) {
        spu_coh_soft_enter_impl(ea, n);
    }
}

/// Shuts soft stores out of `[ea, ea + n)`'s soft lines until the unlock (all of them for
/// `n == 0`) and waits out those in flight. Lock held.
#[unsafe(no_mangle)]
pub extern "C" fn spu_coh_soft_enter_impl(ea: u32, n: u32) {
    if !SOFT_ANY.load(Relaxed) {
        return;
    }
    let mut gate = 0u32;
    if n == 0 {
        gate = SOFT_ALL;
    } else {
        let first = ea >> LINE_SHIFT;
        let last = ea.wrapping_add(n - 1) >> LINE_SHIFT;
        let mut l = first;
        loop {
            if soft_bit(l, Relaxed) {
                gate = if gate != 0 { SOFT_ALL } else { l + 1 };
            }
            if l == last {
                break;
            }
            l = l.wrapping_add(1);
        }
    }
    if gate == 0 {
        return;
    }
    let cur = SOFT_GATE.load(Relaxed);
    if cur != 0 && cur != gate {
        gate = SOFT_ALL; // a second line in one section
    }
    shut(gate);
}

/// Closes the gate and waits out the soft stores that read it open.
fn shut(gate: u32) {
    SOFT_GATE.store(gate, SeqCst);
    for s in &SOFT_SLOT {
        loop {
            let v = s.0.load(SeqCst);
            if v == 0 || (gate != SOFT_ALL && v != gate) {
                break;
            }
            pause();
        }
    }
}

/// Soft lines start here: the lock holders start asking. Lock held, before any soft bit is set.
fn soft_publish() {
    SOFT_ANY.store(true, Relaxed);
}

fn pinned(line: u32) -> bool {
    PINS[..PIN_N.load(Relaxed)]
        .iter()
        .any(|p| p.load(Relaxed) == line)
}

fn mark_union(line: u32) {
    let bit = 1u8 << (line & 7);
    let b = &spu_coh_bitmap_g[(line >> 3) as usize];
    if b.load(Relaxed) & bit == 0 {
        // Release: a reader that sees the bit (`spu_coh_is_hard`, acquire) sees a soft mark's
        // soft bit set before it.
        b.fetch_or(bit, Release);
        #[cfg(all(
            target_arch = "aarch64",
            any(target_vendor = "apple", target_os = "linux", target_os = "android")
        ))]
        ppu_st_slow_g[line as usize].store(1, Relaxed);
        g_spu_coh_lines.fetch_add(1, Relaxed);
    }
    let bits = &g_spu_coh_bits;
    if bits.load(Relaxed).is_null() {
        soft_publish(); // before the bitmap: no store path asks it first
        bits.store(spu_coh_bitmap_g.as_ptr().cast_mut().cast(), Release);
    }
    if spu_coh_armed_g.load(Relaxed) == 0 {
        spu_coh_armed_g.store(1, Release);
    }
}

/// Marks the quads `[ea, ea + n)` covers soft: the PPU's stores into them take the lock, the
/// line's other stores don't. Lock held. A full table pins the line hard for good.
#[unsafe(no_mangle)]
pub extern "C" fn spu_coh_soft_mark(ea: u32, n: u32) {
    let line = ea >> LINE_SHIFT;
    let bit = 1u8 << (line & 7);
    let q = u64::from(quads(ea & 127, n));
    let key = u64::from(line) + 1;
    let h = soft_hash(line);
    let (mut hit, mut reuse) = (None, None);
    for p in 0..SOFT_TAB {
        let e = &SOFT_TABLE[(h + p) & (SOFT_TAB - 1)];
        let v = e.load(Relaxed);
        if v >> 8 == key {
            hit = Some(e);
            break;
        }
        if v == 0 {
            reuse = reuse.or(Some(e));
            break;
        }
        if v & 0xFF == 0 && reuse.is_none() {
            reuse = Some(e); // mask 0: no quad of its line is marked
        }
    }
    let Some(e) = hit.or(reuse) else {
        static TOLD: AtomicBool = AtomicBool::new(false);
        if !TOLD.swap(true, Relaxed) {
            eprintln!(
                "[spu-coh] soft line table full: line 0x{:08X} marked hard",
                line << LINE_SHIFT
            );
        }
        if !pinned(line) {
            let n = PIN_N.load(Relaxed);
            if n < SOFT_PINS {
                PINS[n].store(line, Relaxed);
                PIN_N.store(n + 1, Relaxed);
            } else {
                SOFTEN_OFF.store(true, Relaxed);
            }
        }
        // SAFETY: a null context only marks the line.
        unsafe { spu_coh_reserve(null_mut(), ea) };
        return;
    };
    soft_publish();
    let old = e.load(Relaxed);
    let mask = if old >> 8 == key { old & 0xFF } else { 0 } | q;
    e.store(key << 8 | mask, SeqCst);
    // A hard line keeps its mask for when it softens; its stores are locked.
    if spu_coh_bitmap_g[(line >> 3) as usize].load(Relaxed) & bit != 0 && !soft_bit(line, Relaxed) {
        return;
    }
    spu_coh_soft_g[(line >> 3) as usize].fetch_or(bit, SeqCst);
    // Union bit last (release): a GETLLAR fast path that sees it sees the soft bit too.
    mark_union(line);
    // A store that read the old mask finishes before the caller goes on.
    spu_coh_soft_enter_impl(line << LINE_SHIFT, 128);
}

/// Unmarks quads of a soft line. Lock held. The union bit stays: a PPU store that read it
/// clear would go on as a plain store and could land inside a later GETLLAR's reservation.
#[unsafe(no_mangle)]
pub extern "C" fn spu_coh_soft_unmark(ea: u32, n: u32) {
    let line = ea >> LINE_SHIFT;
    let q = u64::from(quads(ea & 127, n));
    let key = u64::from(line) + 1;
    let h = soft_hash(line);
    for p in 0..SOFT_TAB {
        let e = &SOFT_TABLE[(h + p) & (SOFT_TAB - 1)];
        let v = e.load(Relaxed);
        if v == 0 {
            return;
        }
        if v >> 8 == key {
            e.store(key << 8 | (v & 0xFF & !q), SeqCst);
            return;
        }
    }
}

/// Marked, and not soft: every PPU store into it takes the locked notify.
#[unsafe(no_mangle)]
pub extern "C" fn spu_coh_is_hard(ea: u32) -> c_int {
    let line = ea >> LINE_SHIFT;
    // Union bit first: a soft mark sets the soft bit before it, and only hardening clears it.
    if spu_coh_bitmap_g[(line >> 3) as usize].load(Acquire) >> (line & 7) & 1 == 0 {
        return 0;
    }
    c_int::from(!soft_bit(line, Acquire))
}

/// Marks `ea`'s line SPU-reserved (hardening a soft one) and registers `ctx` (if not null) as a
/// possible holder. Lock held (the SPU's GETLLAR).
///
/// # Safety
/// `ctx` is null or a context that unregisters before it goes away.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_coh_reserve(ctx: *mut SpuCtx, ea: u32) {
    let line = ea >> LINE_SHIFT;
    mark_union(line);
    if soft_bit(line, Relaxed) {
        // Soft stores in flight finish first and the gate keeps new ones out until the unlock,
        // so the caller's copy holds every one; after it they read the soft bit clear.
        spu_coh_soft_enter_impl(line << LINE_SHIFT, 128);
        spu_coh_soft_g[(line >> 3) as usize].fetch_and(!(1u8 << (line & 7)), SeqCst);
    }
    if ctx.is_null() {
        return;
    }
    // SAFETY: the lock is held.
    let h = unsafe { holders() };
    if !h.contains(&ctx) {
        h.push(ctx);
    }
    coh_listed(ctx).store(1, Relaxed);
}

/// A caller-owned node on a line's watch list (`struct spu_coh_watch`).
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
            opaque: null_mut(),
            next: null_mut(),
        }
    }
}

impl Default for Watch {
    fn default() -> Self {
        Self::new()
    }
}

/// Adds `watch` for `ea`'s line: `wake(opaque)` on every real write there. Lock held; the
/// caller keeps the node alive and in place until [`spu_coh_watch_remove`].
///
/// # Safety
/// As above.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_coh_watch_add(
    watch: *mut Watch,
    ea: u32,
    wake: unsafe extern "C" fn(*mut c_void),
    opaque: *mut c_void,
) {
    // Arming the bitmap sends PPU stores and MFC writes there through the notify.
    // SAFETY: a null context only marks the line.
    unsafe { spu_coh_reserve(null_mut(), ea) };
    // SAFETY: the caller's node.
    unsafe {
        (*watch).line = ea & !127;
        (*watch).wake = Some(wake);
        (*watch).opaque = opaque;
        (*watch).next = WATCHES.load(Relaxed);
    }
    WATCHES.store(watch, Relaxed);
}

/// Takes `watch` off the list (a node not on it is ignored). Lock held.
///
/// # Safety
/// `watch` is a live node.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_coh_watch_remove(watch: *mut Watch) {
    // SAFETY: the list's nodes are live until removed, under the lock.
    unsafe {
        let mut link: *mut *mut Watch = WATCHES.as_ptr();
        while !(*link).is_null() {
            if *link == watch {
                *link = (*watch).next;
                (*watch).next = null_mut();
                return;
            }
            link = &raw mut (**link).next;
        }
    }
}

/// The most lines [`sleep_until_written`] watches.
pub const WATCHED: usize = 4;

/// Sleeps until something writes one of the lines of `eas` (the first [`WATCHED`]), at most `limit`; not at all when `moved`, asked once
/// the watch is up, says it was written before. May return early. For a thread that polls memory
/// without a reservation: a timed sleep lasts half a millisecond at least on Windows, and this one
/// ends within microseconds of the store. `limit` is for stores the runtime isn't told of.
///
/// The lock-line lock is not held, and `ctx` is the calling thread's.
pub fn sleep_until_written(
    ctx: *mut SpuCtx,
    eas: &[u32],
    limit: std::time::Duration,
    moved: impl FnOnce() -> bool,
) {
    struct Sleeper {
        ctx: *mut SpuCtx,
        written: AtomicBool,
    }
    /// Under the lock: the wake itself waits for the unlock.
    unsafe extern "C" fn written(s: *mut c_void) {
        // SAFETY: the sleeper outlives its watch.
        let s = unsafe { &*s.cast::<Sleeper>() };
        s.written.store(true, Release);
        wake_later(s.ctx);
    }
    let s = Sleeper {
        ctx,
        written: AtomicBool::new(false),
    };
    let mut watches = [const { Watch::new() }; WATCHED];
    let nodes = (&raw mut watches).cast::<Watch>();
    let n = eas.len().min(WATCHED);
    locked(|| {
        for (i, &ea) in eas[..n].iter().enumerate() {
            // SAFETY: the lock is held, and nodes and sleeper stay in place until the removal
            // below.
            unsafe {
                spu_coh_watch_add(nodes.add(i), ea, written, (&raw const s).cast_mut().cast());
            }
        }
    });
    if !moved() {
        super::wait::sleep(ctx.addr(), limit, || s.written.load(Acquire));
    }
    // SAFETY: as above.
    locked(|| (0..n).for_each(|i| unsafe { spu_coh_watch_remove(nodes.add(i)) }));
}

fn wake_watches(line: u32) {
    let mut w = WATCHES.load(Relaxed);
    while !w.is_null() {
        // SAFETY: a live node, under the lock.
        unsafe {
            if (*w).line == line
                && let Some(f) = (*w).wake
            {
                f((*w).opaque);
            }
            w = (*w).next;
        }
    }
}

/// Drops `ctx` from the holders. Must run before a transient (stack or heap) context goes away: a
/// notifier would otherwise write a dead one.
///
/// # Safety
/// `ctx` is null or a context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_coh_unregister(ctx: *mut SpuCtx) {
    if ctx.is_null() {
        return;
    }
    locked(|| {
        // SAFETY: the lock is held.
        let h = unsafe { holders() };
        if let Some(i) = h.iter().position(|&c| c == ctx) {
            h.swap_remove(i);
        }
        coh_listed(ctx).store(0, Relaxed);
    });
}

/// Drops every holder in `[lo, hi)` (a host thread's stack, as the thread exits): a context
/// still registered there leaked past its unregister.
#[unsafe(no_mangle)]
pub extern "C" fn spu_coh_forget_range(lo: usize, hi: usize) {
    static LOGGED: AtomicU32 = AtomicU32::new(0);
    locked(|| {
        // SAFETY: the lock is held.
        let h = unsafe { holders() };
        h.retain(|&c| {
            let inside = (lo..hi).contains(&(c as usize));
            if inside && LOGGED.fetch_add(1, Relaxed) < 16 {
                // SAFETY: a registered context, still mapped (its thread is exiting).
                let img = unsafe { (*c).image_id };
                eprintln!("[spu-coh] leaked ctx {c:p} (img={img}) dropped at thread exit");
            }
            !inside
        });
    });
}

/// Is `addr`'s line marked?
#[unsafe(no_mangle)]
pub extern "C" fn spu_coh_is_reserved(addr: u32) -> c_int {
    c_int::from(is_reserved(addr))
}

/// Is `addr`'s line marked? Lock-free.
#[inline]
pub fn is_reserved(addr: u32) -> bool {
    if spu_coh_armed_g.load(Relaxed) == 0 {
        return false;
    }
    let line = addr >> LINE_SHIFT;
    spu_coh_bitmap_g[(line >> 3) as usize].load(Relaxed) >> (line & 7) & 1 != 0
}

// --- GETLLAR without the lock-line lock --------------------------------------------------------
//
// A policy module polls its workload lines with GETLLAR; taking the lock for each poll
// serialized every SPU on a 128-byte copy. For a context already registered, re-reading a hard
// line, the lock buys nothing the reservation does not:
//
//   reader (reserve_fast + caller)    writer (any notifier)
//     resv_valid = 0, resv_ea = ea,     store the new line data
//     resv_valid = 1                    seq_cst fence
//     seq_cst fence                     load resv_valid / resv_ea
//     copy the line                     if they cover the line: LR, resv_valid = 0
//
// The store-buffering shape: with a fence on both sides at least one sees the other, so either
// the copy holds the write or the writer ends the reservation (and the PUTLLC fails). The line
// must be hard before and after the fence (softening pairs with the second look), and the
// context already a holder.

/// GETLLAR fast path: publishes `ctx`'s reservation of `ea` without the lock when it may (1);
/// 0 when the caller must take the lock and call [`spu_coh_reserve`].
///
/// # Safety
/// `ctx` is null or a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_coh_reserve_fast(ctx: *mut SpuCtx, ea: u32) -> c_int {
    // SAFETY: the caller's.
    c_int::from(!ctx.is_null() && unsafe { reserve_fast(ctx, ea) })
}

/// [`spu_coh_reserve_fast`] for a non-null context.
///
/// # Safety
/// `ctx` is a live context.
#[inline]
pub unsafe fn reserve_fast(ctx: *mut SpuCtx, ea: u32) -> bool {
    if coh_listed(ctx).load(Relaxed) == 0 || spu_coh_is_hard(ea) == 0 {
        return false;
    }
    let (v, e) = (resv_valid(ctx), resv_ea(ctx));
    v.store(0, Relaxed); // retire any older reservation before retargeting it
    e.store(ea, Relaxed);
    v.store(1, Relaxed);
    fence(SeqCst);
    // Softened since the check: the softener's walk may have missed this reservation.
    if spu_coh_is_hard(ea) == 0 {
        v.store(0, Relaxed);
        return false;
    }
    true
}

/// Softens a hard line no SPU holds any more. Lock held, from a PPU store's locked path after
/// its notify.
#[unsafe(no_mangle)]
pub extern "C" fn spu_coh_soft_try_impl(ea: u32) {
    let line = ea >> LINE_SHIFT;
    let la = line << LINE_SHIFT;
    if SOFTEN_OFF.load(Relaxed)
        || soft_bit(line, Relaxed)
        || spu_coh_bitmap_g[(line >> 3) as usize].load(Relaxed) >> (line & 7) & 1 == 0
    {
        return;
    }
    // A store that just ended a reservation leaves the line hard.
    let notified = NOTIFY_LINE.load(Relaxed) == la;
    let ended = NOTIFY_HIT.load(Relaxed);
    NOTIFY_LINE.store(u32::MAX, Relaxed);
    if notified && ended {
        return;
    }
    let mut w = WATCHES.load(Relaxed);
    while !w.is_null() {
        // SAFETY: a live node, under the lock.
        unsafe {
            if (*w).line == la {
                return;
            }
            w = (*w).next;
        }
    }
    // SAFETY: the lock is held.
    let h = unsafe { holders() };
    if !notified && h.iter().any(|&c| holds(c, la)) {
        return; // else the notify just walked the holders
    }
    if pinned(line) {
        return;
    }
    soft_publish();
    // Shut the line's soft stores out and wait out any that read the gate open.
    let cur = SOFT_GATE.load(Relaxed);
    shut(if cur == 0 || cur == line + 1 {
        line + 1
    } else {
        SOFT_ALL
    });
    let bit = 1u8 << (line & 7);
    let b = &spu_coh_soft_g[(line >> 3) as usize];
    b.fetch_or(bit, SeqCst);
    fence(SeqCst); // pairs with reserve_fast's fence and second look
    if h.iter().any(|&c| holds(c, la)) {
        b.fetch_and(!bit, SeqCst);
        return;
    }
    g_spu_coh_softened.fetch_add(1, Relaxed);
}

/// Ends every reservation of `line` but `except`'s (an SPU's own DMA PUT does not cost it its
/// reservation), raising the lost-reservation event. Returns whether any ended.
fn notify(ea: u32, except: *const SpuCtx) -> bool {
    let line = ea & !127;
    // SAFETY: always callable.
    ppu_resv_break_line(ea);
    fence(SeqCst); // the writer's side of the fast GETLLAR
    wake_watches(line);
    // SAFETY: the lock is held.
    let h = unsafe { holders() };
    let prefetch = |i: usize| {
        if let Some(&c) = h.get(i) {
            prefetch_read(c);
        }
    };
    (0..PREFETCH).for_each(prefetch);
    let mut hit = false;
    for (i, &c) in h.iter().enumerate() {
        prefetch(i + PREFETCH);
        if c.cast_const() == except || !holds(c, line) {
            continue;
        }
        raise_lr(c);
        resv_valid(c).store(0, Relaxed); // reservation lost: PUTLLC must fail
        g_spu_lr_raise.fetch_add(1, Relaxed);
        hit = true;
        wake_later(c);
    }
    hit
}

#[inline]
fn prefetch_read(c: *mut SpuCtx) {
    // SAFETY: only the address is taken.
    let p = unsafe { &raw const (*c).resv_valid }.cast::<i8>();
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a prefetch never faults.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p);
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: a prefetch never faults.
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = p;
}

/// As [`spu_coh_notify_write`] but leaves `self_`'s own reservation alone. Lock held.
#[unsafe(no_mangle)]
pub extern "C" fn spu_coh_notify_write_except(ea: u32, self_: *const c_void) {
    notify(ea, self_.cast());
}

/// A write landed on `ea`'s line: raise `SPU_EVENT_LR` on every SPU whose reservation covers
/// it, end the reservation and wake the SPU. Lock held, so the write and the cleared
/// reservation look like one transaction to a PUTLLC.
#[unsafe(no_mangle)]
pub extern "C" fn spu_coh_notify_write(ea: u32) {
    g_spu_coh_writes.fetch_add(1, Relaxed);
    let h = g_coh_write_hook.load(Relaxed);
    if !h.is_null() {
        // SAFETY: a title's `void (*)(uint32_t)`.
        unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn(u32)>(h)(ea) };
    }
    let hit = notify(ea, std::ptr::null());
    NOTIFY_LINE.store(ea & !127, Relaxed);
    NOTIFY_HIT.store(hit, Relaxed);
}

/// Wakes every parked SPU with a lost-reservation event (`SPU_KICK_ON_WAIT=1`; off by
/// default: measured with no effect on A Crack in Time's frame waits, 2026-10-18).
#[unsafe(no_mangle)]
pub extern "C" fn aph_spu_kick() {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| {
        std::env::var("SPU_KICK_ON_WAIT")
            .is_ok_and(|v| v.trim().parse::<i64>().is_ok_and(|n| n != 0))
    }) {
        return;
    }
    locked(|| {
        // SAFETY: the lock is held.
        for &c in unsafe { holders() }.iter() {
            if resv_valid(c).load(Relaxed) == 0 {
                continue;
            }
            raise_lr(c);
            resv_valid(c).store(0, Relaxed);
            g_spu_lr_raise.fetch_add(1, Relaxed);
            wake(c);
        }
    });
    g_spu_kicks.fetch_add(1, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spu::lifted_thread;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;
    use std::time::{Duration, Instant};

    static WAKES_SEEN: AtomicUsize = AtomicUsize::new(0);
    pub fn wake_sleeper(c: *mut SpuCtx) {
        WAKES_SEEN.fetch_add(1, Relaxed);
        crate::spu::wait::wake(c.addr());
    }

    /// The coherence state is process-wide: one test at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn ctx(id: u32) -> Box<SpuCtx> {
        // SAFETY: every field of the mirror is valid as zeroes.
        let mut c: Box<SpuCtx> = unsafe { Box::new_zeroed().assume_init() };
        lifted_thread::reset(&mut c, id);
        c
    }

    #[test]
    fn quads_cover_the_bytes() {
        assert_eq!(quads(0, 1), 1);
        assert_eq!(quads(0x10, 0x20), 0b110);
        assert_eq!(quads(0x7F, 8), 0x80); // clipped to the line
        assert_eq!(quads(0, 128), 0xFF);
        assert_eq!(quads(5, 0), 1);
    }

    /// From `test_spu_lockline_wait.c`: a waiter on a held lock sleeps instead of burning a
    /// core, and the lock excludes and publishes.
    #[cfg(unix)]
    #[test]
    fn lock_waits_politely_and_excludes() {
        let _s = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        static MIRROR: AtomicU64 = AtomicU64::new(u64::MAX);
        static WAITING: AtomicBool = AtomicBool::new(false);
        spu_lockline_lock();
        let waiter = std::thread::spawn(|| {
            let cpu0 = cpu_now();
            let wall0 = std::time::Instant::now();
            WAITING.store(true, Release);
            spu_lockline_lock();
            let (cpu, wall) = (cpu_now() - cpu0, wall0.elapsed().as_secs_f64());
            assert_eq!(COUNTER.load(Relaxed), 42);
            assert_eq!(MIRROR.load(Relaxed), !42);
            spu_lockline_unlock();
            (cpu, wall)
        });
        while !WAITING.load(Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
        COUNTER.store(42, Relaxed);
        MIRROR.store(!42, Relaxed);
        spu_lockline_unlock();
        let (cpu, wall) = waiter.join().unwrap();
        assert!(wall >= 0.20, "waited {wall}");
        assert!(cpu < 0.05, "burned {cpu} s of CPU waiting");

        COUNTER.store(0, Relaxed);
        MIRROR.store(!0, Relaxed);
        let writers: Vec<_> = (0..8)
            .map(|_| {
                std::thread::spawn(|| {
                    for _ in 0..50_000 {
                        locked(|| {
                            let c = COUNTER.load(Relaxed);
                            assert_eq!(MIRROR.load(Relaxed), !c);
                            COUNTER.store(c + 1, Relaxed);
                            MIRROR.store(!(c + 1), Relaxed);
                        });
                    }
                })
            })
            .collect();
        writers.into_iter().for_each(|w| w.join().unwrap());
        assert_eq!(COUNTER.load(Relaxed), 400_000);
    }

    #[cfg(unix)]
    fn cpu_now() -> f64 {
        let mut t = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: a valid out-pointer.
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut t) };
        t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
    }

    /// A write to a held line raises LR, ends the reservation and wakes the holder; the
    /// writer's own reservation survives its own write (`_except`).
    #[test]
    fn notify_ends_other_reservations() {
        let _s = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        const L: u32 = 0x20_0000;
        let (mut a, mut b) = (ctx(1), ctx(2));
        let (pa, pb): (*mut SpuCtx, *mut SpuCtx) = (&raw mut *a, &raw mut *b);
        locked(|| unsafe {
            spu_coh_reserve(pa, L);
            spu_coh_reserve(pb, L);
        });
        assert!(is_reserved(L + 5));
        assert_eq!(unsafe { spu_coh_reserve_fast(pa, L) }, 1);
        assert_eq!(unsafe { spu_coh_reserve_fast(pb, L + 0x10) }, 1);
        let woke = WAKES_SEEN.load(Relaxed);
        locked(|| spu_coh_notify_write_except(L + 8, pa.cast()));
        assert_eq!(resv_valid(pa).load(Relaxed), 1);
        assert_eq!(resv_valid(pb).load(Relaxed), 0);
        assert_ne!(b.event_status.load(Relaxed) & EVENT_LR, 0);
        assert_eq!(a.event_status.load(Relaxed) & EVENT_LR, 0);
        assert!(
            WAKES_SEEN.load(Relaxed) > woke,
            "the wake ran after the unlock"
        );
        unsafe {
            spu_coh_unregister(pa);
            spu_coh_unregister(pb);
        }
        assert_eq!(
            unsafe { spu_coh_reserve_fast(pa, L) },
            0,
            "unregistered: the locked path"
        );
    }

    /// A soft line: stores outside its marked quads go lock-free, stores into them and stores
    /// while a section holds the line take the lock; a reservation hardens the line and a
    /// locked store that finds no holder softens it again.
    #[test]
    fn soft_lines_harden_and_soften() {
        let _s = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        const L: u32 = 0x30_0000;
        let mut buf = [0u8; 128];
        let d = buf.as_mut_ptr();
        let v = 0x1122_3344u32.to_ne_bytes();
        locked(|| spu_coh_soft_mark(L + 0x10, 4)); // quad 1
        assert_eq!(spu_coh_is_hard(L), 0);
        assert!(is_reserved(L));
        let store = |off: u32| unsafe {
            spu_coh_soft_store_impl(L + off, d.add(off as usize).cast(), v.as_ptr().cast(), 4)
        };
        assert_eq!(store(0x40), 1, "outside the marked quads: lock-free");
        assert_eq!(buf[0x40..0x44], v);
        assert_eq!(store(0x14), 0, "a marked quad: locked");
        assert_eq!(store(0x7E), 0, "spills into the next line");
        spu_lockline_lock();
        spu_coh_soft_enter_impl(L, 128);
        assert_eq!(store(0x40), 0, "a section holds the line");
        spu_lockline_unlock();
        assert_eq!(store(0x40), 1, "the unlock reopens it");

        let mut c = ctx(9);
        let p: *mut SpuCtx = &raw mut *c;
        locked(|| unsafe { spu_coh_reserve(p, L) });
        assert_eq!(spu_coh_is_hard(L), 1, "a reservation hardens it");
        assert_eq!(store(0x40), 0);
        assert_eq!(unsafe { spu_coh_reserve_fast(p, L) }, 1);
        // A store that ends the reservation leaves the line hard.
        locked(|| {
            spu_coh_notify_write(L);
            spu_coh_soft_try_impl(L);
        });
        assert_eq!(spu_coh_is_hard(L), 1);
        // The next finds no holder and softens it.
        locked(|| {
            spu_coh_notify_write(L);
            spu_coh_soft_try_impl(L);
        });
        assert_eq!(spu_coh_is_hard(L), 0);
        assert_eq!(soft_mask(L >> LINE_SHIFT), 0b10, "its quads kept");
        assert_eq!(
            unsafe { spu_coh_reserve_fast(p, L) },
            0,
            "soft: the locked path"
        );
        locked(|| spu_coh_soft_unmark(L + 0x10, 4));
        assert_eq!(soft_mask(L >> LINE_SHIFT), 0);
        unsafe { spu_coh_unregister(p) };
    }

    /// A watch on a line is woken by writes there, and not after its removal.
    #[test]
    fn watches_wake_on_their_line() {
        let _s = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        static HITS: AtomicU32 = AtomicU32::new(0);
        unsafe extern "C" fn hit(o: *mut c_void) {
            HITS.fetch_add(o as u32, Relaxed);
        }
        const L: u32 = 0x40_0000;
        let mut w = Watch::new();
        let pw: *mut Watch = &raw mut w;
        locked(|| unsafe { spu_coh_watch_add(pw, L + 3, hit, 5 as *mut c_void) });
        assert!(is_reserved(L));
        locked(|| {
            spu_coh_notify_write(L + 0x40);
            spu_coh_notify_write(L + 0x80); // another line
        });
        assert_eq!(HITS.load(Relaxed), 5);
        locked(|| unsafe { spu_coh_watch_remove(pw) });
        locked(|| spu_coh_notify_write(L));
        assert_eq!(HITS.load(Relaxed), 5);
    }

    /// Two threads hand a word back and forth, each asleep until the other's store. One lost wake
    /// is a 20 s sleep.
    #[test]
    fn a_store_ends_the_sleep_on_its_line() {
        let _s = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        const L: u32 = 0x48_0000;
        const N: u32 = 4_000;
        const LONG: Duration = Duration::from_secs(20);
        static WORD: AtomicU32 = AtomicU32::new(0);
        let start = Instant::now();
        std::thread::scope(|t| {
            for me in 0..2 {
                t.spawn(move || {
                    let mut c = ctx(me);
                    let c: *mut SpuCtx = &raw mut *c;
                    for i in (me..N).step_by(2) {
                        while WORD.load(Relaxed) != i {
                            sleep_until_written(c, &[L - 0x80, L + 0x30], LONG, || {
                                WORD.load(Relaxed) == i
                            });
                        }
                        locked(|| {
                            WORD.store(i + 1, Relaxed);
                            spu_coh_notify_write(L + 0x40);
                        });
                    }
                });
            }
        });
        assert_eq!(WORD.load(Relaxed), N);
        assert!(start.elapsed() < LONG, "{:?}", start.elapsed());
        assert!(WATCHES.load(Relaxed).is_null());
    }

    #[test]
    fn a_sleep_until_written_is_bounded() {
        let _s = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut c = ctx(0);
        let start = Instant::now();
        sleep_until_written(&raw mut *c, &[0x4A_0000], Duration::from_millis(20), || {
            false
        });
        assert!(start.elapsed() < Duration::from_secs(10));
        assert!(WATCHES.load(Relaxed).is_null());
    }

    /// A section that entered a soft line sees no soft store land inside it: the line reads the
    /// same at both ends, whatever a PPU thread is storing into it (outside the marked quad). That
    /// takes both the closed gate and the wait for a store already in flight. Runs until enough
    /// stores took the lock-free way, with a gap between sections for them, or a busy machine
    /// could check nothing.
    #[test]
    fn no_soft_store_lands_inside_a_section() {
        let _s = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        const L: u32 = 0x38_0000;
        static STOP: AtomicBool = AtomicBool::new(false);
        static LINE: [AtomicU32; 32] = [const { AtomicU32::new(0) }; 32];
        static SOFT: AtomicU64 = AtomicU64::new(0);
        locked(|| spu_coh_soft_mark(L + 0x30, 16));
        let ppu = std::thread::spawn(|| {
            let store = |off: u32, v: u32| {
                let d = LINE[off as usize / 4].as_ptr().cast::<c_void>();
                let src = v.to_ne_bytes();
                // SAFETY: a 4-byte word of the line.
                if unsafe { spu_coh_soft_store_impl(L + off, d, src.as_ptr().cast(), 4) } == 0 {
                    locked(|| {
                        spu_coh_soft_enter_impl(L + off, 4);
                        LINE[off as usize / 4].store(v, Relaxed);
                        spu_coh_notify_write(L + off);
                    });
                } else {
                    SOFT.fetch_add(1, Relaxed);
                }
            };
            let mut v = 1u32;
            while !STOP.load(Acquire) {
                store(0x00, v);
                store(0x60, v);
                v += 1;
            }
        });
        let (mut inside, mut sections) = (0u32, 0u32);
        let end = Instant::now() + Duration::from_secs(30);
        while (sections < 200_000 || SOFT.load(Relaxed) < 20_000) && Instant::now() < end {
            sections += 1;
            for _ in 0..sections % 64 {
                std::hint::spin_loop();
            }
            locked(|| {
                spu_coh_soft_enter_impl(L, 128);
                let look = || [0x00, 0x60].map(|o| LINE[o / 4].load(Relaxed));
                let before = look();
                for _ in 0..32 {
                    std::hint::spin_loop();
                }
                inside += u32::from(look() != before);
            });
        }
        STOP.store(true, Release);
        ppu.join().unwrap();
        assert_eq!(inside, 0, "soft stores landed inside a section");
        let soft = SOFT.load(Relaxed);
        assert!(soft >= 20_000, "only {soft} stores went the soft way");
    }

    /// Holders on a dying thread's stack are dropped.
    #[test]
    fn forget_range_drops_contexts_inside() {
        let _s = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut c = ctx(3);
        let p: *mut SpuCtx = &raw mut *c;
        locked(|| unsafe { spu_coh_reserve(p, 0x50_0000) });
        spu_coh_forget_range(p as usize, p as usize + 1);
        assert!(!locked(|| unsafe { holders() }.contains(&p)));
    }
}
