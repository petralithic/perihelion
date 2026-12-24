//! DMA list commands (scatter and gather), including a list parked at a stall-and-notify element
//! until `MFC_WrListStallAck` resumes it.
//!
//! A list lives in local store, 8 bytes an element: word 0 is `[S:1][reserved:16][size:15]`,
//! word 1 the low word of the element's guest address (the list command's high word carries).
//! Each element's data starts a new local store quadword at its guest address's offset in one.
//! An element with S set raises SPU event 2 (stall-and-notify) once its own transfer is done and
//! parks the rest of the list in the context; the job's interrupt handler processes what has
//! arrived and acknowledges the tag to run the rest.

use std::ffi::c_int;

use super::cmd::{Command, Kind};
use super::ctx::{Spu, ls_word};
use super::diag::Diag;
use super::host::Host;
use super::xfer::{self, prefetch};
use crate::spu::ls::LS_SIZE;

const MASK: u32 = LS_SIZE as u32 - 1;

/// How many elements ahead a GET list prefetches its sources. A Crack in Time's tie render job
/// gathers about 8,900 records of 128 bytes a frame through lists, a quarter of them far from
/// the one before: each element's copy otherwise waits on its own cache misses in turn. A
/// synthetic gather of 8,900 such records from a 512 MiB buffer with cold caches (M1 Pro):
/// 955 µs a list without prefetching, 167 µs 8 ahead, 146 µs 12 ahead, 122 µs 24 ahead.
const AHEAD: u32 = 12;

/// Where a list is in its run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cursor {
    /// The next element's local store address.
    pub elem_lsa: u32,
    /// Elements left, from that one.
    pub left: u32,
    /// Where the next element's data lands.
    pub dest_lsa: u32,
    /// The list command's guest address; its high word carries into every element.
    pub ea_base: u64,
}

/// Runs a list's elements from `at` as `cmd` (the element command, without the list bit) in tag
/// group `tag` (`mfc_run_list`): to the end, to a refused element (its code returned), or to a
/// stall-and-notify element, where the rest is parked and 0 returned.
pub fn run<H: Host>(h: &H, d: &Diag, mut spu: Spu, at: Cursor, cmd: Command, tag: u32) -> c_int {
    let mut dest = at.dest_lsa;
    let el = |i: u32| at.elem_lsa.wrapping_add(i.wrapping_mul(8)) & MASK;
    for i in 0..at.left {
        let (flags, eal, ahead) = {
            let ls = spu.ls();
            let ahead = (cmd.kind == Kind::Get && i + AHEAD < at.left).then(|| {
                (
                    ls_word(ls, el(i + AHEAD)) & 0x7FFF,
                    ls_word(ls, el(i + AHEAD) + 4),
                )
            });
            (ls_word(ls, el(i)), ls_word(ls, el(i) + 4), ahead)
        };
        if let Some((n, ea)) = ahead
            && n != 0
        {
            prefetch(h.guest().wrapping_add(ea as usize), n);
        }
        let size = flags & 0x7FFF;
        if size != 0 {
            let ea = at.ea_base & !0xFFFF_FFFF | u64::from(eal);
            let lsa = (dest & !15) | (eal & 15);
            if let Err(e) = xfer::transfer(h, d, spu, lsa, ea, size, cmd)
                && e.rc() != 0
            {
                return e.rc();
            }
            dest = (dest & !15).wrapping_add((size + 15) & !15);
        }
        if flags >> 31 != 0 {
            let t = (tag & 31) as usize;
            let bit = 1u32 << t;
            let p = spu.parked();
            p.elem_lsa[t] = (el(i) + 8) & MASK;
            p.remaining[t] = at.left - i - 1;
            p.dest_lsa[t] = dest;
            p.ea_base[t] = at.ea_base;
            p.cmd[t] = cmd.raw;
            p.mask |= bit;
            p.stat |= bit;
            // `SPU_EVENT_SET` is an atomic fetch-or: an LR raised from another thread and a
            // WrEventAck on this one can't erase the notification.
            spu.raise(0x2);
            h.stalled(spu);
            report_stall(d, spu, t, el(i), at.left - i - 1, dest);
            return 0;
        }
    }
    0
}

/// `MFC_WrListStallAck`: resumes tag `tag`'s parked list (`mfc_list_stall_ack`), which may park
/// again; true in `done` when it ran to the end, so the tag group completes.
pub fn resume<H: Host>(h: &H, d: &Diag, mut spu: Spu, tag: u32) -> (c_int, bool) {
    let t = (tag & 31) as usize;
    let bit = 1u32 << t;
    if spu.parked().mask & bit == 0 {
        if Diag::first(&d.n.ack_unparked, 8) {
            eprintln!(
                "[mfc-list] StallAck tag={t} but no parked list (parked mask=0x{:X})",
                spu.parked().mask
            );
        }
        return (0, false);
    }
    let p = spu.parked();
    p.mask &= !bit;
    let (at, cmd) = (
        Cursor {
            elem_lsa: p.elem_lsa[t],
            left: p.remaining[t],
            dest_lsa: p.dest_lsa[t],
            ea_base: p.ea_base[t],
        },
        Command::decode(p.cmd[t]),
    );
    report_resume(d, spu, t, at);
    let rc = run(h, d, spu, at, cmd, t as u32);
    (rc, spu.parked().mask & bit == 0)
}

#[cold]
fn report_stall(d: &Diag, spu: Spu, t: usize, el: u32, left: u32, dest: u32) {
    if Diag::first(&d.n.stall, 16) {
        let mut s = spu;
        eprintln!(
            "[mfc-list] STALL img={} tag={t} elem@0x{el:05X} left={left} dest=0x{dest:05X} \
             (SN raised, parked mask=0x{:X})",
            spu.image_id(),
            s.parked().mask
        );
    }
}

/// What the stall handler left in the remaining elements and where they land: elements the
/// handler should have filled in and didn't read back empty, and the transfer is then a no-op
/// that looks just like a pipeline that never ran.
#[cold]
fn report_resume(d: &Diag, spu: Spu, t: usize, at: Cursor) {
    if Diag::first(&d.n.resume, 16) {
        let ls = spu.ls();
        let words: String = (0..16)
            .step_by(4)
            .map(|o| format!(" {:08X}", ls_word(ls, at.elem_lsa + o)))
            .collect();
        eprintln!(
            "[mfc-list] RESUME img={} tag={t} elem@0x{:05X} left={} dest=0x{:05X} elems:{words}",
            spu.image_id(),
            at.elem_lsa,
            at.left,
            at.dest_lsa
        );
    }
}
