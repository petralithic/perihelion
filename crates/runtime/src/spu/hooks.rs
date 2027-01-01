//! What a title or another part of the runtime installs to hear about SPU work: the C names,
//! each null until its owner sets it.
//!
//! A hook's owner stores it once, before or while SPUs run. The two recorder hooks are read with
//! acquire, since their owner prepares state first and stores them with release.

#![allow(non_upper_case_globals, reason = "the C names")]

use std::ffi::{c_int, c_void};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicPtr, Ordering};

use super::mfc::SpuCtx;

/// [`CommitHook`]: an SPU atomic committed to this 128-byte line; the lock-line lock
/// is free again. SPURS wakes a PPU waiting on an event flag from here.
#[unsafe(no_mangle)]
pub static g_spu_line_commit_hook: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
/// `int (spu_context*, uint32_t value)`: an interrupt mailbox write that may be an event for
/// a port of the SPU's thread group. Nonzero when it was.
#[unsafe(no_mangle)]
pub static g_spu_user_event_hook: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
/// `void (uint32_t group, uint32_t spu, int is_intr, uint32_t value)`: an interrupt mailbox
/// word for the PPU's event queue.
#[unsafe(no_mangle)]
pub static g_spu_out_mbox_hook: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
/// [`PutHook`]: GCM finds the pushbuffer an SPU builds by its DMA.
#[unsafe(no_mangle)]
pub static g_spu_put_hook: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
/// [`XferHook`](super::mfc::XferHook): a recorder that replays SPU functions elsewhere. Every
/// transfer once its bytes have moved, and every lock-line command, done or refused.
#[unsafe(no_mangle)]
pub static g_spu_xfer_hook: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
/// `void (const spu_context*, uint32_t channel, uint32_t value)`: every channel read and what
/// the SPU got, for the same recorder.
#[unsafe(no_mangle)]
pub static g_spu_chan_hook: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

/// The function in `p`, or `None`.
///
/// # Safety
///
/// `p` holds null or a function of type `F`.
#[inline]
pub unsafe fn get<F: Copy>(p: &AtomicPtr<c_void>, order: Ordering) -> Option<F> {
    const { assert!(size_of::<F>() == size_of::<*mut c_void>()) };
    let f = p.load(order);
    // SAFETY: as this function's.
    (!f.is_null()).then(|| unsafe { std::mem::transmute_copy::<*mut c_void, F>(&f) })
}

pub type PutHook = unsafe extern "C" fn(ea: u32, size: u32);
pub type CommitHook = unsafe extern "C" fn(line: u32);
pub type UserEventHook = unsafe extern "C" fn(*mut SpuCtx, u32) -> c_int;
pub type OutMboxHook = unsafe extern "C" fn(group: u32, spu: u32, is_intr: c_int, value: u32);
pub type ChanHook = unsafe extern "C" fn(*const SpuCtx, u32, u32);
