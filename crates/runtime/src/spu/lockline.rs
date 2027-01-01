//! The MFC's lock-line commands: GETLLAR, PUTLLC, PUTLLUC and PUTQLLUC, on 128-byte lines.
//!
//! What a console guarantees, and how it holds here:
//!
//! - GETLLAR reads the line in one step and reserves it. The line and the reservation's snapshot
//!   are one copy: guest memory is read once. Two reads could straddle a store, leaving the SPU an
//!   old line and a new snapshot, and then nothing would ever tell it that the line had changed.
//! - PUTLLC stores only if nobody wrote the line since. The compare, the store and the notice to
//!   other holders are one step under the lock-line lock, which coherent PPU stores and the DMA
//!   PUTs that touch reserved lines take too.
//! - PUTLLC writes only the bytes the SPU changed. A PPU store that saw no reservation takes no
//!   lock and can land between the compare and the store; a console would fail the PUTLLC. Here
//!   the store survives, unless it hit a byte that the SPU changed as well.
//! - Every line write ends every other reservation on the line. A PUTLLC uses up the SPU's own
//!   reservation first, so that the SPU isn't told it lost it. PUTLLUC ends its own as well.
//! - After the lock is free, a committed line is announced: to the taskset emulation, then to the
//!   title's hook. Both may take locks of their own.
//!
//! Based on ps3recomp's `spu_mfc_atomic` (`runtime/spu/spu_channels.c`, MIT, Copyright (c) 2026
//! Ned Heller / sp00nznet and contributors, notice in `ps3recomp/LICENSE`).

use std::sync::atomic::Ordering;

use super::coherency::{self, reserve_fast, spu_coh_notify_write, spu_coh_reserve};
use super::lockstep::yz_lockstep_tick;
use super::ls::LS_SIZE;
use super::mfc::{SpuCtx, guest, line_committed};
use super::{hooks, idle, watch};

pub const GETLLAR: u32 = 0xD0;
pub const PUTLLC: u32 = 0xB4;
pub const PUTLLUC: u32 = 0xB0;
pub const PUTQLLUC: u32 = 0xB8;

/// Bytes in a line.
pub const LINE: u32 = 128;

/// A line's bytes, as eight quadwords in host order.
pub type Line = [u128; 8];

/// `MFC_RdAtomicStat` after each command. A PUTLLC that failed reads 1.
const DONE_PUTLLC: u32 = 0;
const FAILED_PUTLLC: u32 = 1;
const DONE_PUTLLUC: u32 = 2;
const DONE_GETLLAR: u32 = 4;

pub const fn is_lock_line(cmd: u32) -> bool {
    matches!(cmd, GETLLAR | PUTLLC | PUTLLUC | PUTQLLUC)
}

/// The line at `p`. Guest memory can change under a lock-free PPU store while it is read; a
/// torn read only makes a compare fail, which the protocol allows.
///
/// # Safety
///
/// `p` is valid for 128 bytes.
#[inline(always)]
pub unsafe fn load(p: *const u8) -> Line {
    // SAFETY: as this function's; unaligned reads.
    unsafe { std::array::from_fn(|i| p.add(i * 16).cast::<u128>().read_volatile()) }
}

/// # Safety
///
/// `p` is valid for 128 bytes of writes.
#[inline(always)]
unsafe fn store(p: *mut u8, v: &Line) {
    for (i, w) in v.iter().enumerate() {
        // SAFETY: as this function's; unaligned writes.
        unsafe { p.add(i * 16).cast::<u128>().write_unaligned(*w) };
    }
}

/// PUTLLC's store: only the bytes that differ between the SPU's line and the snapshot. A
/// quadword whose every byte changed is stored whole.
///
/// # Safety
///
/// `mem` is valid for 128 bytes of writes.
unsafe fn commit_changed(mem: *mut u8, ls: &Line, old: &Line) {
    for i in 0..8 {
        let d = ls[i] ^ old[i];
        if d == 0 {
            continue;
        }
        let every = (0..16).all(|k| (d >> (k * 8)) & 0xFF != 0);
        // SAFETY: inside the 128-byte line.
        unsafe {
            let q = mem.add(i * 16);
            if every {
                q.cast::<u128>().write_unaligned(ls[i]);
            } else {
                let (n, o) = (ls[i].to_ne_bytes(), old[i].to_ne_bytes());
                for k in 0..16 {
                    if n[k] != o[k] {
                        q.add(k).write_volatile(n[k]);
                    }
                }
            }
        }
    }
}

/// Whether the reserved line holds other bytes than GETLLAR read.
///
/// # Safety
///
/// `ctx` is a live context whose snapshot nobody writes meanwhile.
pub unsafe fn changed(ctx: *const SpuCtx) -> bool {
    // SAFETY: the caller's; a line once reserved is committed guest memory.
    unsafe {
        let ea = (*ctx).resv_ea.load(Ordering::Relaxed);
        ea != 0 && !guest().is_null() && load(guest().add(ea as usize)) != (*ctx).resv_line
    }
}

/// Runs a lock-line command ([`is_lock_line`]) from the MFC registers, and tells the transfer
/// hook. Both addresses drop their low seven bits, as the MFC does.
///
/// # Safety
///
/// `ctx` is the calling thread's live context.
pub unsafe fn command(ctx: *mut SpuCtx, cmd: u32) {
    // SAFETY: the caller's; the line is inside the local store.
    let (ea, lsa, ls) = unsafe {
        let lsa = (*ctx).mfc_lsa & !(LINE - 1);
        let ls = (*ctx).ls.add((lsa & (LS_SIZE as u32 - 1)) as usize);
        ((*ctx).mfc_eal & !(LINE - 1), lsa, ls)
    };
    // SAFETY: the context is this thread's but for its reservation, which other threads change
    // only through the coherence functions; `ls` is 128 bytes of its store, and the guest line is
    // committed where it is used.
    unsafe {
        if line_committed(ea) {
            match cmd {
                GETLLAR => getllar(ctx, ea, ls),
                PUTLLC => putllc(ctx, ea, ls),
                _ => putlluc(ctx, ea, ls),
            }
        } else {
            refuse(ctx, cmd, ea, ls);
        }
        if let Some(h) =
            hooks::get::<super::mfc::XferHook>(&hooks::g_spu_xfer_hook, Ordering::Acquire)
        {
            h(ctx.cast(), cmd, lsa, ea, LINE);
        }
    }
}

/// # Safety
///
/// As in [`command`].
unsafe fn getllar(ctx: *mut SpuCtx, ea: u32, ls: *mut u8) {
    // SAFETY: the caller's.
    unsafe {
        // A guest's GETLLAR loop may never leave its function, so the lockstep gate ticks here,
        // or the SPU that must write the line would never get its turn.
        yz_lockstep_tick(ctx);
        // A holder that reads its line again publishes its reservation without the lock; a write
        // the copy misses ends that reservation (`reserve_fast`).
        let fast = reserve_fast(ctx, ea);
        if !fast {
            coherency::lock();
            spu_coh_reserve(ctx, ea);
        }
        let line = load(guest().add(ea as usize));
        store(ls, &line);
        (*ctx).resv_line = line;
        if !fast {
            (*ctx).resv_ea.store(ea, Ordering::Relaxed);
            (*ctx).resv_valid.store(1, Ordering::Relaxed);
        }
        (*ctx).atomic_stat = DONE_GETLLAR;
        if watch::lines_watched() {
            watch::ring_note(b'g', (*ctx).spu_id, (*ctx).pc, ea, true);
        }
        if !fast {
            coherency::unlock();
        }
        idle::after_getllar(ctx, ea, &line);
    }
}

/// # Safety
///
/// As in [`command`].
unsafe fn putllc(ctx: *mut SpuCtx, ea: u32, ls: *const u8) {
    // SAFETY: the caller's.
    unsafe {
        let mem = guest().add(ea as usize);
        let watched = watch::lines_watched();
        coherency::lock();
        let old = (*ctx).resv_line;
        let ok = (*ctx).resv_valid.load(Ordering::Relaxed) != 0
            && (*ctx).resv_ea.load(Ordering::Relaxed) == ea
            && load(mem) == old;
        if ok {
            if watched {
                watch::before_store(ctx, ea, ls, LINE, "PUTLLC");
            }
            commit_changed(mem, &load(ls), &old);
            (*ctx).resv_valid.store(0, Ordering::Relaxed);
            spu_coh_notify_write(ea);
        }
        (*ctx).atomic_stat = if ok { DONE_PUTLLC } else { FAILED_PUTLLC };
        (*ctx).resv_valid.store(0, Ordering::Relaxed);
        if watched {
            if ok {
                watch::line_stored(ctx, ea, "PUTLLC");
            }
            watch::ring_note(
                if ok { b'P' } else { b'p' },
                (*ctx).spu_id,
                (*ctx).pc,
                ea,
                false,
            );
        }
        coherency::unlock();
        if ok {
            announce(ea);
        }
    }
}

/// # Safety
///
/// As in [`command`].
unsafe fn putlluc(ctx: *mut SpuCtx, ea: u32, ls: *const u8) {
    // SAFETY: the caller's.
    unsafe {
        let watched = watch::lines_watched();
        coherency::lock();
        coherency::soft_enter(ea, LINE); // no lock-free PPU store lands inside the copy
        if watched {
            watch::before_store(ctx, ea, ls, LINE, "PUTLLUC");
        }
        store(guest().add(ea as usize), &load(ls));
        spu_coh_notify_write(ea);
        (*ctx).resv_valid.store(0, Ordering::Relaxed);
        (*ctx).atomic_stat = DONE_PUTLLUC;
        if watched {
            watch::line_stored(ctx, ea, "PUTLLUC");
            watch::ring_note(b'U', (*ctx).spu_id, (*ctx).pc, ea, false);
        }
        coherency::unlock();
        announce(ea);
    }
}

/// A command on memory the guest never mapped, from a program that computed a nonsense address.
/// It must not take the host down: GETLLAR reads zeroes and reserves nothing, a store fails.
///
/// # Safety
///
/// As in [`command`].
#[cold]
unsafe fn refuse(ctx: *mut SpuCtx, cmd: u32, ea: u32, ls: *mut u8) {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    // SAFETY: the caller's.
    unsafe {
        if super::mfc::Diag::first(&N, 16) {
            eprintln!(
                "[spu-atomic] cmd=0x{cmd:X} ea=0x{ea:08X} pc=0x{:05X} img={} uncommitted -- skipped",
                (*ctx).pc & (LS_SIZE as u32 - 1),
                (*ctx).image_id
            );
        }
        if cmd == GETLLAR {
            store(ls, &[0; 8]);
            (*ctx).resv_ea.store(ea, Ordering::Relaxed);
            (*ctx).resv_valid.store(0, Ordering::Relaxed);
            (*ctx).atomic_stat = DONE_GETLLAR;
        } else {
            (*ctx).atomic_stat = FAILED_PUTLLC;
        }
    }
}

/// Tells who follows committed lines. No lock is held.
fn announce(ea: u32) {
    // SAFETY: a runtime function taking a line; the hook's type.
    unsafe {
        crate::spurs::task_run::spu_taskset_line_committed(ea);
        if let Some(h) =
            hooks::get::<hooks::CommitHook>(&hooks::g_spu_line_commit_hook, Ordering::Acquire)
        {
            h(ea);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_changed_bytes_only() {
        let mut mem = [7u8; 128];
        let old = [0u128; 8];
        let mut ls = [0u128; 8];
        ls[0] = 0xFF; // one byte changed in quadword 0
        ls[1] = u128::MAX; // every byte changed in quadword 1
        // SAFETY: a 128-byte buffer.
        unsafe { commit_changed(mem.as_mut_ptr(), &ls, &old) };
        assert_eq!(mem[0], 0xFF);
        assert_eq!(&mem[1..16], &[7; 15]);
        assert_eq!(&mem[16..32], &[0xFF; 16]);
        assert_eq!(&mem[32..], &[7; 96]);
    }
}
