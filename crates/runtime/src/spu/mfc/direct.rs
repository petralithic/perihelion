//! The memory flow controller for a job that runs as native code: the same transfers without the
//! channels in front of them, and guest memory read where it is.
//!
//! What other threads can see of a transfer stays as [`super::xfer`] has it, since these run its
//! copy and tell the same [`Host`]: the reserved lines a PUT covers, the transfer, PUT and copy
//! hooks, the audio blocks, the code a GET brings and the uncommitted-memory check. What goes is
//! the way there: the channel writes, decoding the command and the tag group's busy bit, which no
//! one can see set.
//!
//! Every function here takes only the ordinary case and says so. The rest (a list, a lock line, a
//! refused shape, a sibling lane's window, a tag group with a parked list, a context whose channels
//! something else answers, a recorder or a trace that is on, the same transfer again, which the
//! watchdog counts) is the caller's to send through the channels, with nothing done yet.

use std::ptr::NonNull;
use std::sync::atomic::Ordering;

use super::cmd::{Command, Kind};
use super::ctx::{Spu, SpuCtx};
use super::diag::Diag;
use super::host::{CHost, Host, g_spu_get_copy_hook_size};
use super::repeat::Repeat;
use super::xfer;
use crate::spu::coherency::g_spu_get_copy_hook;
use crate::spu::hooks;
use crate::spu::io;
use crate::spu::ls::{LS_SIZE, View};

/// The tag groups' event ([`transfer`]'s callers wait with [`wait_all`]).
const EVENT_TG: u32 = 1;

/// Whether nothing follows this context's commands one by one.
///
/// # Safety
/// `ctx` is the calling thread's live context.
#[inline(always)]
unsafe fn plain(ctx: *const SpuCtx, d: &Diag) -> bool {
    // SAFETY: the caller's.
    unsafe { !io::watched() && (*ctx).chan_override.is_null() && !d.on && !d.lax }
}

/// Runs the GET or PUT `raw` (or one with a fence or barrier, which order nothing more here: each
/// transfer is done before the next) between `lsa` in local store and `ea`. False, with nothing
/// done, when it is one for the channels.
///
/// # Safety
/// `ctx` is the calling thread's live context, and the MFC's registers are its to set.
pub unsafe fn transfer(ctx: *mut SpuCtx, lsa: u32, ea: u32, size: u32, tag: u32, raw: u32) -> bool {
    // SAFETY: the caller's.
    unsafe {
        let d = Diag::get();
        plain(ctx, d) && (*ctx).mfc_eah == 0 && {
            let h = &CHost;
            let done = run(
                h,
                d,
                Spu::new(NonNull::new_unchecked(ctx)),
                lsa,
                ea,
                size,
                tag,
                raw,
            );
            if done {
                (*ctx).mfc_lsa = lsa;
                (*ctx).mfc_eal = ea;
                (*ctx).mfc_size = size;
                (*ctx).mfc_tag = tag & 31;
            }
            done
        }
    }
}

/// [`transfer`] on any host.
///
/// # Safety
/// As [`transfer`].
#[inline(always)]
#[allow(clippy::too_many_arguments, reason = "a command's operands")]
pub(super) unsafe fn run<H: Host>(
    h: &H,
    d: &Diag,
    spu: Spu,
    lsa: u32,
    ea: u32,
    size: u32,
    tag: u32,
    raw: u32,
) -> bool {
    let kind = match raw {
        0x40..=0x42 => Kind::Get,
        0x20..=0x22 => Kind::Put,
        _ => return false,
    };
    let at = lsa & (LS_SIZE as u32 - 1);
    if xfer::malformed(lsa, ea, size, kind)
        || at + size > LS_SIZE as u32
        || xfer::LANES.contains(&ea)
        || !h.committed(ea, size)
    {
        return false;
    }
    // SAFETY: the caller's; only this thread uses these fields.
    let engine = unsafe { &mut (*spu.as_ptr()).mfc };
    let again = (engine.repeat.last_ea, engine.repeat.last_lsa) == (ea, lsa);
    if again || engine.repeat.rep >= d.repeat.limit || engine.busy >> (tag & 31) & 1 != 0 {
        return false;
    }
    // The first `96` commands of a policy module's life are reported, and more at a barrier.
    if spu.policy_mode() && (d.n.pm.load(Ordering::Relaxed) <= 96 || h.barrier_watch() != 0) {
        return false;
    }
    if kind == Kind::Put && h.barrier_watch() != 0 {
        return false;
    }
    engine.repeat = Repeat::new(ea, lsa);
    let cmd = Command {
        raw,
        kind,
        list: false,
    };
    xfer::moved(h, spu, at, ea, size, cmd);
    true
}

/// Waits for the tag groups in `mask`: every one is done, so this leaves what the channels would.
/// False, with nothing done, when it is one for the channels.
///
/// # Safety
/// As [`transfer`].
#[inline]
pub unsafe fn wait_all(ctx: *mut SpuCtx, mask: u32) -> bool {
    // SAFETY: the caller's.
    unsafe {
        let open = plain(ctx, Diag::get())
            && !io::stop_asked(ctx)
            && (*ctx).event_mask & EVENT_TG == 0
            && hooks::g_spu_chan_hook.load(Ordering::Relaxed).is_null();
        if open {
            (*ctx).mfc_tag_mask = mask;
            (*ctx).mfc_tag_status = (*ctx).mfc.tag_status(mask);
        }
        open
    }
}

/// `[ea, ea + size)` of guest memory, to be read in place of a GET that would bring it: none when
/// the GET has to be made (something copies or follows this context's GETs, or the memory isn't
/// all there).
///
/// # Safety
/// As [`transfer`].
pub unsafe fn view(ctx: *mut SpuCtx, ea: u32, size: u32) -> Option<View> {
    let only = g_spu_get_copy_hook_size.load(Ordering::Relaxed);
    let copied = (only == 0 || size.is_multiple_of(only))
        && !g_spu_get_copy_hook.load(Ordering::Relaxed).is_null();
    // SAFETY: the caller's.
    let open = unsafe { plain(ctx, Diag::get()) && (*ctx).mfc_eah == 0 };
    if !open || copied || !hooks::g_spu_xfer_hook.load(Ordering::Acquire).is_null() {
        return None;
    }
    view_of(&CHost, ea, size)
}

/// [`view`] on any host.
pub(super) fn view_of<H: Host>(h: &H, ea: u32, size: u32) -> Option<View> {
    /// A page of the committed-memory map.
    const PAGE: u32 = 0x1_0000;
    let end = ea.checked_add(size)?;
    let lanes = xfer::LANES.start < end && ea < xfer::LANES.end;
    let there = |at: u32| h.committed(at, PAGE.min(end - at));
    if size == 0 || lanes || !(ea..end).step_by(PAGE as usize).all(there) {
        return None;
    }
    let p = h.guest().wrapping_add(ea as usize);
    // SAFETY: committed guest memory, which stays mapped for good.
    Some(unsafe { View::new(p, size) })
}

#[cfg(test)]
mod tests;
