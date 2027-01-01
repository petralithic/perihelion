//! One transfer between local store and guest memory: the checks the hardware MFC makes, the
//! copy, the reservation notices a PUT owes other SPUs, and the hooks.

use std::ffi::c_int;

use super::cmd::{Command, Kind};
use super::ctx::{Spu, ls_word};
use super::diag::Diag;
use super::host::{Host, lines};
use crate::spu::ls::LS_SIZE;

/// The largest transfer (and list element): 16 KiB.
pub const MAX_SIZE: u32 = 0x4000;
const MASK: u32 = LS_SIZE as u32 - 1;
/// Sibling lanes' local stores, 1 MiB apart from 0xF0000000.
pub const LANES: std::ops::Range<u32> = 0xF000_0000..0xF060_0000;

/// Why the engine refused a transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rejected {
    /// A shape the hardware raises an alignment exception for: nothing moves, but the command
    /// still completes (its tag reports done), as the C engine had it.
    Malformed,
    /// Empty or larger than 16 KiB.
    Size,
    /// Past the end of local store.
    LocalStore,
    /// Guest memory that isn't committed: a garbage address, not a host fault.
    Uncommitted,
    /// An SDCRZ this engine can't perform (alignment, size, behind a parked list).
    Sdcrz,
}

impl Rejected {
    /// The C interface's return code: 0 for a malformed transfer, -1 for the rest.
    #[must_use]
    pub const fn rc(self) -> c_int {
        match self {
            Self::Malformed => 0,
            _ => -1,
        }
    }
}

/// The SDK's `dma.h` rules: a nonzero size of at most 16 KiB, a multiple of 16 from 16 bytes on,
/// local store and guest address sharing their 16-byte alignment; and no PUT into the null
/// page (lv2 reserves the low 64 KiB, so a PUT there is a descriptor whose address came through
/// as zero).
#[must_use]
pub const fn malformed(lsa: u32, ea: u32, size: u32, kind: Kind) -> bool {
    size == 0
        || size > MAX_SIZE
        || (size >= 16 && !size.is_multiple_of(16))
        || (lsa ^ ea) & 15 != 0
        || (matches!(kind, Kind::Put) && ea < 0x1_0000)
}

/// Runs one GET, PUT or SDCRZ (`mfc_do_transfer`); other commands move nothing.
// Always inline: a list runs one per element, and a call each costs 7% more instructions on the
// replay. As a plain hint it came and went with unrelated changes.
#[inline(always)]
pub fn transfer<H: Host>(
    h: &H,
    d: &Diag,
    spu: Spu,
    lsa: u32,
    ea: u64,
    size: u32,
    cmd: Command,
) -> Result<(), Rejected> {
    match cmd.kind {
        Kind::Get | Kind::Put => {}
        Kind::Sdcrz => return sdcrz(h, d, spu, ea, size),
        Kind::Order | Kind::Other => return Ok(()),
    }
    // Transfers use the low word of the address (EAH is only ever 0 for a valid one).
    let ea = ea as u32;
    if d.on {
        before(d, spu, lsa, ea, size, cmd);
    }
    if !d.lax && malformed(lsa, ea, size, cmd.kind) {
        report_malformed(d, spu, lsa, ea, size, cmd);
        return Err(Rejected::Malformed);
    }
    if size == 0 || size > MAX_SIZE {
        return Err(Rejected::Size);
    }
    let lsa = lsa & MASK;
    if lsa + size > LS_SIZE as u32 {
        return Err(Rejected::LocalStore);
    }
    if !h.committed(ea, size) {
        report_uncommitted(d, spu, lsa, ea, size, cmd);
        return Err(Rejected::Uncommitted);
    }
    let mut far = h.guest().wrapping_add(ea as usize);
    if LANES.contains(&ea) {
        far = lane(h, spu, ea, size).unwrap_or(far);
    }
    let near = spu.ls_ptr().wrapping_add(lsa as usize);
    if cmd.kind == Kind::Get {
        // SAFETY: `near` is inside local store and `far` inside committed guest memory (or a
        // sibling's local store), both for `size` bytes.
        if !h.copy_hook(spu, lsa, ea, size, near, far) {
            unsafe { copy(far, near, size) };
        }
        h.after_get(spu, cmd.raw, lsa, ea, size);
        if d.on {
            after_get(h, d, spu, lsa, ea, size);
        }
    } else {
        if d.lockguard {
            h.lockguard(spu, ea, near, size);
        }
        // SAFETY: as above.
        unsafe { put(h, spu, lsa, ea, size, near, far) };
        h.after_put(spu, cmd.raw, lsa, ea, size);
        let b = h.barrier_watch();
        if b != 0 && ea < b + 0xC0 && u64::from(ea) + u64::from(size) > u64::from(b) + 0x40 {
            report_sync_put(d, spu, lsa, ea, b);
        }
    }
    Ok(())
}

/// A transfer that was checked, `lsa` inside local store, for [`super::direct`]: the copy, and what
/// [`transfer`] does around it with no diagnostic on.
#[inline(always)]
pub fn moved<H: Host>(h: &H, spu: Spu, lsa: u32, ea: u32, size: u32, cmd: Command) {
    let far = h.guest().wrapping_add(ea as usize);
    let near = spu.ls_ptr().wrapping_add(lsa as usize);
    if cmd.kind == Kind::Get {
        if !h.copy_hook(spu, lsa, ea, size, near, far) {
            // SAFETY: `near` is inside local store and `far` inside committed guest memory, both
            // for `size` bytes.
            unsafe { copy(far, near, size) };
        }
        h.after_get(spu, cmd.raw, lsa, ea, size);
        return;
    }
    if h.any_reserved(ea, size) {
        // SAFETY: as above.
        unsafe { put(h, spu, lsa, ea, size, near, far) };
    } else {
        // SAFETY: as above.
        unsafe { copy(near, far, size) };
        // As in `put`: a line reserved during the copy.
        if h.any_reserved(ea, size) {
            notify_reserved(h, spu, ea, size);
        }
    }
    h.after_put(spu, cmd.raw, lsa, ea, size);
}

/// Tells the holders of the lines of `[ea, ea + size)` that they were written.
#[cold]
fn notify_reserved<H: Host>(h: &H, spu: Spu, ea: u32, size: u32) {
    for l in lines(ea, size).filter(|&l| h.reserved(l)) {
        h.lock();
        h.notify_except(l, spu);
        h.unlock();
    }
}

/// A PUT's copy and the notices it owes.
///
/// A plain PUT is a store by another processor to every SPU holding a reservation on the lines
/// it covers: on hardware those SPUs lose the reservation and take `SPU_EVENT_LR`. So a reserved
/// line's copy and its notice run as one critical section under the lock-line lock, the same
/// contract the PPU's stores and the PUTLLC commit keep: the copy can't land inside a peer's
/// compare-and-commit. Only reserved lines need it. In a span with some, the unreserved lines
/// are copied first without the lock and the locked pass copies the rest and notifies every
/// reserved line; a line reserved after its unlocked copy is notified but not copied again (a
/// peer may already have committed on top of it). With a title PUT hook installed the whole
/// reserved span is copied under the lock, so the hook sees and may drop the whole transfer. A
/// span with no reserved line takes no lock at all, then checks again, since a line can be
/// reserved during the copy (that peer's snapshot may be torn, so it loses its reservation).
///
/// # Safety
///
/// `src` (local store) and `dst` (guest memory) are valid for `size` bytes; `size` > 0.
// Out of line, with `sdcrz`: with the lock-line code in them they are large, and `transfer` goes
// into each of its callers.
#[inline(never)]
unsafe fn put<H: Host>(
    h: &H,
    spu: Spu,
    lsa: u32,
    ea: u32,
    size: u32,
    src: *const u8,
    dst: *mut u8,
) {
    // SAFETY (all copies below): parts of the two ranges, as this function's.
    if !h.any_reserved(ea, size) {
        unsafe { copy(src, dst, size) };
        if h.any_reserved(ea, size) {
            notify_reserved(h, spu, ea, size);
        }
        return;
    }
    let part = |l: u32| {
        let lo = l.max(ea) - ea;
        let hi = (u64::from(l) + 128).min(u64::from(ea) + u64::from(size)) as u32 - ea;
        (lo as usize, (hi - lo) as usize)
    };
    if h.has_put_skip() || lines(ea, size).nth(1).is_none() {
        h.lock();
        h.soft_enter(ea, size);
        if !h.put_skip(spu, lsa, ea, size) {
            unsafe { copy(src, dst, size) };
        }
        for l in lines(ea, size).filter(|&l| h.reserved(l)) {
            h.notify_except(l, spu);
        }
        h.unlock();
        return;
    }
    // At most 129 lines in 16 KiB: the ones left for the locked pass, a bit each.
    let mut held = [0u64; 3];
    for (i, l) in lines(ea, size).enumerate() {
        if h.reserved(l) {
            held[i >> 6] |= 1 << (i & 63);
        } else {
            let (off, n) = part(l);
            unsafe { copy_any(src.add(off), dst.add(off), n) };
        }
    }
    h.lock();
    h.soft_enter(ea, size);
    for (i, l) in lines(ea, size).enumerate() {
        if held[i >> 6] >> (i & 63) & 1 != 0 {
            let (off, n) = part(l);
            unsafe { copy_any(src.add(off), dst.add(off), n) };
            h.notify_except(l, spu);
        } else if h.reserved(l) {
            h.notify_except(l, spu);
        }
    }
    h.unlock();
}

/// SDCRZ (CBEA 1.02 section 7.7.3): zeroes guest memory, with no local store operand. Whole
/// 128-byte blocks up to 16 KiB only (the storage-control alignment is implementation-specific);
/// anything else is refused visibly rather than reported done. It orders behind its tag group,
/// and a parked list in that group hasn't finished, so it is refused behind one. Every touched
/// line is notified even when it was already zero: comparing bytes can't tell a peer its
/// reservation was lost.
#[inline(never)]
fn sdcrz<H: Host>(h: &H, d: &Diag, spu: Spu, ea: u64, size: u32) -> Result<(), Rejected> {
    let tag = spu.regs().tag;
    let bad = size == 0
        || size > MAX_SIZE
        || !size.is_multiple_of(128)
        || !ea.is_multiple_of(128)
        || ea >> 32 != 0
        || !h.committed(ea as u32, size);
    if bad || spu.is_parked(tag) {
        if Diag::first(&d.n.sdcrz, 64) {
            if bad {
                eprintln!("[mfc] REJECTED SDCRZ range: ea=0x{ea:016X} size={size}");
            } else {
                eprintln!("[mfc] REJECTED SDCRZ behind stalled tag {tag}");
            }
        }
        return Err(Rejected::Sdcrz);
    }
    let ea = ea as u32;
    h.lock();
    h.soft_enter(ea, size);
    // SAFETY: committed guest memory, `size` bytes.
    unsafe { h.guest().add(ea as usize).write_bytes(0, size as usize) };
    for l in lines(ea, size) {
        h.notify_except(l, spu);
    }
    h.unlock();
    Ok(())
}

/// The sibling lane's local store behind a window address, when it has one and the transfer
/// fits.
#[cold]
fn lane<H: Host>(h: &H, spu: Spu, ea: u32, size: u32) -> Option<*mut u8> {
    let w = h.lane_window(spu, ea);
    if !w.is_null() && (ea & 0xF_FFFF) + size <= LS_SIZE as u32 {
        return Some(w);
    }
    if Diag::first(&Diag::get().n.lane, 8) {
        eprintln!(
            "[spu-dma] img={} LS-window EA 0x{ea:08X} size={size} has no sibling lane",
            spu.image_id()
        );
    }
    None
}

// ---------------------------------------------------------------------------------------------
// Copies.

/// `size` bytes from `src` to `dst`. The sizes gather lists use most are copied inline, as
/// fixed-size loads and stores, rather than through `memcpy`'s size dispatch.
///
/// # Safety
///
/// Both ranges are valid for `size` bytes and don't overlap.
#[inline(always)]
pub unsafe fn copy(src: *const u8, dst: *mut u8, size: u32) {
    use std::ptr::copy_nonoverlapping as c;
    // SAFETY: as this function's.
    unsafe {
        match size {
            16 => c(src, dst, 16),
            32 => c(src, dst, 32),
            48 => c(src, dst, 48),
            64 => c(src, dst, 64),
            128 => c(src, dst, 128),
            n if n.is_multiple_of(16) => copy_short(src, dst, n as usize),
            n => c(src, dst, n as usize),
        }
    }
}

/// A copy of any length.
///
/// # Safety
///
/// As [`copy`].
#[inline]
unsafe fn copy_any(src: *const u8, dst: *mut u8, n: usize) {
    // SAFETY: as this function's.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, n) }
}

/// A copy of a multiple of 16 bytes, 64 at a time as quadword quads.
///
/// # Safety
///
/// As [`copy`]; `n` is a multiple of 16.
#[inline]
unsafe fn copy_short(src: *const u8, dst: *mut u8, n: usize) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: as this function's: every access is inside the two ranges.
    unsafe {
        use std::arch::aarch64::{
            vld1q_u8, vld1q_u8_x2, vld1q_u8_x4, vst1q_u8, vst1q_u8_x2, vst1q_u8_x4,
        };
        let mut i = 0;
        while i + 64 <= n {
            vst1q_u8_x4(dst.add(i), vld1q_u8_x4(src.add(i)));
            i += 64;
        }
        while i + 32 <= n {
            vst1q_u8_x2(dst.add(i), vld1q_u8_x2(src.add(i)));
            i += 32;
        }
        if i < n {
            vst1q_u8(dst.add(i), vld1q_u8(src.add(i)));
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    // SAFETY: as this function's.
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, n);
    }
}

/// Asks for the cache lines of `[p, p + n)` (the first and the last), without waiting.
#[inline(always)]
pub fn prefetch(p: *const u8, n: u32) {
    prefetch_line(p);
    prefetch_line(p.wrapping_add(n as usize - 1));
}

/// Asks for the cache line at `p`, wherever that points.
#[inline(always)]
pub fn prefetch_line(p: *const u8) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: PRFM reads nothing architecturally and never faults.
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: as above, PREFETCHT0.
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(p.cast());
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = p;
}

// ---------------------------------------------------------------------------------------------
// Reports.

#[cold]
fn report_malformed(d: &Diag, spu: Spu, lsa: u32, ea: u32, size: u32, cmd: Command) {
    // An empty transfer is nothing to the console either. Job managers' copy loops end with one.
    if (size != 0 || d.on) && Diag::first(&d.n.malformed, 300) {
        eprintln!(
            "[mfc] REJECTED malformed transfer: img={} pc=0x{:05X} cmd=0x{:X} lsa=0x{lsa:05X} \
             ea=0x{ea:08X} size={size}",
            spu.image_id(),
            spu.pc(),
            cmd.raw
        );
    }
}

#[cold]
fn report_uncommitted(d: &Diag, spu: Spu, lsa: u32, ea: u32, size: u32, cmd: Command) {
    if !Diag::first(&d.n.uncommitted, 32) {
        return;
    }
    let misaligned = size <= 8 && ea & size.wrapping_sub(1) != 0;
    eprintln!(
        "[spu-dma] SKIP {} img={} pc=0x{:05X} lsa=0x{lsa:05X} ea=0x{ea:08X} size={size}{} \
         (EA not committed -- bad/garbage DMA target)",
        cmd.name(),
        spu.image_id(),
        spu.pc(),
        if misaligned { " MISALIGNED" } else { "" }
    );
    // SPU_DMA_SKIP_DUMP: a job PUTting a small buffer to a garbage address in a loop is usually
    // an assert or print path, and the payload names the complaint.
    if d.skip_dump && d.n.uncommitted.load(std::sync::atomic::Ordering::Relaxed) <= 2 {
        let ls = spu.ls();
        let text: String = (0..128)
            .map(|i| ls[(lsa as usize + i) & (LS_SIZE - 1)])
            .map(|b| {
                if (32..127).contains(&b) {
                    b as char
                } else {
                    '.'
                }
            })
            .collect();
        eprintln!("  LS[0x{lsa:05X}] ascii: {text}");
    }
}

/// PUTs into the per-SPU lane counters of the sync area the PPU barrier probe armed, with the
/// SPURS kernel's `spuNum` (local store 0x1C8) and the 16 bytes PUT.
#[cold]
fn report_sync_put(d: &Diag, spu: Spu, lsa: u32, ea: u32, b: u32) {
    if Diag::first(&d.n.sync_put, 64) {
        let ls = spu.ls();
        let row: String = (0..16)
            .map(|i| format!("{:02X}", ls[(lsa as usize + i) & (LS_SIZE - 1)]))
            .collect();
        eprintln!(
            "[sync-PUT] spuNum={} pc=0x{:05X} ea=0x{ea:08X} (sync+0x{:X}) row={{{row}}}",
            ls_word(ls, 0x1C8),
            spu.pc(),
            ea - b
        );
    }
}

/// Before a transfer, with some diagnostic on.
#[cold]
fn before(d: &Diag, spu: Spu, lsa: u32, ea: u32, size: u32, cmd: Command) {
    if d.in_range(ea, size) && Diag::first(&d.n.range, d.range_max) {
        let job = ls_word(spu.ls(), 0x100);
        eprintln!(
            "[dma-range] img={} job={job:08x} pc=0x{:05X} {} cmd=0x{:X} lsa=0x{lsa:05X} \
             ea=0x{ea:08X} size={size}",
            spu.image_id(),
            spu.pc(),
            cmd.name(),
            cmd.raw
        );
    }
    if d.mfc_trace != 0 {
        let n =
            d.n.mfc_trace
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                + 1;
        if (d.mfc_trace >= 2 && n <= 192) || n & 0xFFFF == 0 {
            eprintln!(
                "[mfc-trace] img={} pc=0x{:05X} cmd=0x{:X} lsa=0x{lsa:05X} ea=0x{ea:08X} \
                 size={size} (#{n})",
                spu.image_id(),
                spu.pc(),
                cmd.raw
            );
        }
    }
}

/// After a GET's copy, with some diagnostic on.
#[cold]
fn after_get<H: Host>(h: &H, d: &Diag, spu: Spu, lsa: u32, ea: u32, size: u32) {
    if d.dump_get == Some(ea) && Diag::first(&d.n.dump_get, 1) {
        eprintln!(
            "[get-dump] img{} GET 0x{ea:08X} size={size} pc=0x{:05X}",
            spu.image_id(),
            spu.pc()
        );
        let ls = spu.ls();
        for o in (0..size.min(128)).step_by(16) {
            let words: String = (0..16)
                .step_by(4)
                .map(|i| format!(" {:08X}", ls_word(ls, lsa + o + i)))
                .collect();
            eprintln!("  +0x{o:03X}:{words}");
        }
    }
    if d.ls_watch {
        for &w in h.ls_watch() {
            if (lsa..lsa + size).contains(&w) {
                let at = w & MASK & !15;
                let ls = spu.ls();
                let q: String = (0..16)
                    .step_by(4)
                    .map(|i| format!(" {:08X}", ls_word(ls, at + i)))
                    .collect();
                eprintln!(
                    "[spu-watch DMA-GET 0x{w:05X} <- ea=0x{ea:08X} sz={size} img={}]{q}",
                    spu.image_id()
                );
            }
        }
    }
}
