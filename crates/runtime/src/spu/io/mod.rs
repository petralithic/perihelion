//! An SPU's channels: what `wrch`, `rdch` and `rchcnt` do.
//!
//! The channels reach three places. The MFC's are latched parameters and commands ([`mfc`],
//! [`lockline`]). The mailboxes and signal registers are [`Channel`]s the PPU has the other end
//! of. The rest is the SPU's own: events, the decrementer, the interrupt return address.
//!
//! A read of an empty mailbox or signal register, or of the event status with nothing pending,
//! blocks on a console. Here it does when somebody can answer it: an lv2 SPU thread or a raw SPU
//! runs beside the PPU threads that write its mailboxes ([`block_on_empty`]). A SPURS kernel runs
//! under a scheduler that calls it again, so its reads return 0, and its event read only naps
//! ([`lost`]).
//!
//! Lifted code calls the three C functions. Most calls store or load one field, so each begins
//! with those cases; whatever watches the channels (a private context, the recorder, the
//! histogram, a stop from outside) is behind them.
//!
//! Ported from ps3recomp's `runtime/spu/spu_channels.c` (MIT, Copyright (c) 2026 Ned Heller /
//! sp00nznet and contributors, notice in `ps3recomp/LICENSE`), whose blocking reads came from
//! canersaka's fork.

mod histogram;

use std::cell::Cell;
use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::time::{Duration, Instant};

use super::channel::Channel;
use super::coherency;
use super::dma_rec::{
    ch as mfc_ch, g_spu_dma_rec_on, spu_dma_rec_post, spu_dma_rec_pre, spu_dma_rec_rdch,
};
use super::hooks;
use super::lockstep::{yz_lockstep_block_begin, yz_lockstep_block_end};
use super::ls::LS_SIZE;
use super::mfc::{self, CHost, Spu, SpuCtx};
use super::private::ffi::Override;
use super::run::spu_halt;
use super::{lockline, lost, wait};
use histogram::Op;

/// The channel numbers. The MFC's are in [`mfc_ch`].
pub mod ch {
    pub const RD_EVENT_STAT: u32 = 0;
    pub const WR_EVENT_MASK: u32 = 1;
    pub const WR_EVENT_ACK: u32 = 2;
    pub const RD_SIG_NOTIFY_1: u32 = 3;
    pub const RD_SIG_NOTIFY_2: u32 = 4;
    pub const WR_DEC: u32 = 7;
    pub const RD_DEC: u32 = 8;
    pub const RD_EVENT_MASK: u32 = 11;
    pub const RD_MACH_STAT: u32 = 13;
    pub const WR_SRR0: u32 = 14;
    pub const RD_SRR0: u32 = 15;
    pub const MFC_LSA: u32 = 16;
    pub const MFC_EAH: u32 = 17;
    pub const MFC_EAL: u32 = 18;
    pub const MFC_SIZE: u32 = 19;
    pub const MFC_TAG_ID: u32 = 20;
    pub const WR_TAG_MASK: u32 = 22;
    pub const WR_OUT_MBOX: u32 = 28;
    pub const RD_IN_MBOX: u32 = 29;
    pub const WR_OUT_INTR_MBOX: u32 = 30;
}

/// A tag group finished (`MFC_TAG_STATUS_UPDATE_EVENT`).
const EVENT_TG: u32 = 0x1;
/// A list stalled (`MFC_LIST_STALL_NOTIFY_EVENT`).
const EVENT_SN: u32 = 0x2;

/// `SPU_STATUS_*`.
const STOPPED: u32 = 0;
const RUNNING: u32 = 1;
const WAITING: u32 = 8;

/// The PS3 timebase, which the decrementer counts at.
const DECREMENTER_HZ: u64 = 79_800_000;
/// What the guest is told of the command queue's depth. Every command is done when it is issued.
const MFC_QUEUE: u32 = 16;
/// How often a blocked read looks for itself, in case a producer forgot to wake it.
const LOOK_AGAIN: Duration = Duration::from_millis(10);

/// How long a raw SPU's read of the event status looks again before it sleeps. ARM64 hasn't been
/// timed.
const RAW_SPIN_US: u64 = if cfg!(target_arch = "x86_64") { 30 } else { 0 };

/// A register as the C interface passes it (`u128` in `ps3types.h`): four words, the first the
/// preferred slot.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct Quad(pub [u32; 4]);

impl Quad {
    const fn preferred(v: u32) -> Self {
        Self([v, 0, 0, 0])
    }
}

static BLOCK: AtomicBool = AtomicBool::new(false);

/// From now on a read of an empty mailbox or signal register sleeps until there is a word, for
/// the whole process. `SPU_CH_BLOCK=1` does the same.
pub fn block_on_empty() {
    BLOCK.store(true, Ordering::Relaxed);
}

fn blocks() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    BLOCK.load(Ordering::Relaxed)
        || *ASKED.get_or_init(|| std::env::var_os("SPU_CH_BLOCK").is_some())
}

/// [`RAW_SPIN_US`], or `SPU_RAW_SPIN_US`: 0 sleeps at once.
fn raw_spin() -> Duration {
    static SPIN: OnceLock<Duration> = OnceLock::new();
    *SPIN.get_or_init(|| {
        let us = std::env::var("SPU_RAW_SPIN_US").ok();
        let us = us.and_then(|v| v.trim().parse().ok());
        Duration::from_micros(us.unwrap_or(RAW_SPIN_US))
    })
}

/// Whether `ctx` is a raw SPU's: its local store is the guest's window, not its own.
///
/// # Safety
/// As [`honour_stop`].
unsafe fn is_raw(ctx: *mut SpuCtx) -> bool {
    // SAFETY: the caller's.
    unsafe { (*ctx).ls != (&raw mut (*ctx).ls_store).cast() }
}

/// Ends the run if another thread asked for it ([`Context::stop`](super::lifted_thread)).
///
/// # Safety
/// `ctx` is the calling thread's live context.
#[inline(always)]
unsafe fn honour_stop(ctx: *mut SpuCtx) {
    // SAFETY: the caller's.
    unsafe {
        if stop_asked(ctx) {
            (*ctx).status = STOPPED;
            spu_halt(ctx);
        }
    }
}

/// # Safety
/// As [`honour_stop`].
#[inline(always)]
pub(super) unsafe fn stop_asked(ctx: *mut SpuCtx) -> bool {
    // SAFETY: the caller's; other threads store it atomically.
    unsafe { AtomicI32::from_ptr(&raw mut (*ctx).stop_request) }.load(Ordering::Relaxed) != 0
}

/// The channels of a private context, which answer in place of these.
///
/// # Safety
/// As [`honour_stop`].
#[inline(always)]
unsafe fn overridden<'a>(ctx: *mut SpuCtx) -> Option<&'a Override> {
    // SAFETY: the caller's; the override outlives the context's runs.
    unsafe { (*ctx).chan_override.cast::<Override>().as_ref() }
}

/// Whether something other than the SPU follows its channels.
#[inline(always)]
pub(super) fn watched() -> bool {
    histogram::g_spu_chhist_wr.load(Ordering::Relaxed) != 0
        || g_spu_dma_rec_on.load(Ordering::Relaxed) != 0
}

/// `void spu_wrch(spu_context*, uint32_t channel, u128 value)`.
///
/// # Safety
/// `ctx` is the calling thread's live context, inside a run ([`super::run`]).
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn spu_wrch(ctx: *mut SpuCtx, channel: u32, value: Quad) {
    let v = value.0[0];
    // SAFETY: the caller's.
    unsafe {
        if watched() {
            return write_watched(ctx, channel, v);
        }
        if !latch(ctx, channel, v) {
            write(ctx, channel, v);
        }
    }
}

/// The MFC's parameter channels, which only keep a value for the command that follows: most
/// channel writes.
///
/// # Safety
/// As [`spu_wrch`].
#[inline(always)]
unsafe fn latch(ctx: *mut SpuCtx, channel: u32, v: u32) -> bool {
    // SAFETY: the caller's.
    unsafe {
        match channel {
            ch::MFC_LSA => (*ctx).mfc_lsa = v,
            ch::MFC_EAH => (*ctx).mfc_eah = v,
            ch::MFC_EAL => (*ctx).mfc_eal = v,
            ch::MFC_SIZE => (*ctx).mfc_size = v,
            ch::MFC_TAG_ID => (*ctx).mfc_tag = v & 0x1F,
            ch::WR_TAG_MASK => (*ctx).mfc_tag_mask = v,
            _ => return false,
        }
    }
    true
}

/// A write with the histogram or the recorder on.
///
/// # Safety
/// As [`spu_wrch`].
#[cold]
unsafe fn write_watched(ctx: *mut SpuCtx, channel: u32, v: u32) {
    // SAFETY: the caller's.
    unsafe {
        histogram::note(ctx, Op::Write, channel);
        if latch(ctx, channel, v) {
            return;
        }
        let recorded = (*ctx).chan_override.is_null()
            && g_spu_dma_rec_on.load(Ordering::Relaxed) != 0
            && spu_dma_rec_pre(ctx.cast(), channel, v) != 0;
        write(ctx, channel, v);
        if recorded {
            spu_dma_rec_post(ctx.cast());
        }
    }
}

/// Every write but the parameters'.
///
/// # Safety
/// As [`spu_wrch`].
unsafe fn write(ctx: *mut SpuCtx, channel: u32, v: u32) {
    // SAFETY: the caller's. The engine is this context's, and nothing reached through the
    // `Spu` handle touches it.
    unsafe {
        if let Some(o) = overridden(ctx) {
            if (o.wrch)((*ctx).chan_user, ctx, channel, v) != 0 {
                spu_halt(ctx);
            }
            return;
        }
        match channel {
            mfc_ch::MFC_CMD if lockline::is_lock_line(v) => lockline::command(ctx, v),
            mfc_ch::MFC_CMD => {
                (*ctx).mfc.submit(&CHost, handle(ctx), v);
            }
            mfc_ch::WR_TAG_UPDATE => {
                (*ctx).mfc_tag_status = (*ctx).mfc.tag_status((*ctx).mfc_tag_mask);
                // Whichever groups the SPU asked about, they are complete already.
                if v != 0 && (*ctx).event_mask & EVENT_TG != 0 {
                    (*ctx).event_status.fetch_or(EVENT_TG, Ordering::SeqCst);
                }
            }
            mfc_ch::WR_LIST_STALL_ACK => {
                (*ctx).mfc.stall_ack(&CHost, handle(ctx), v);
            }
            ch::WR_OUT_MBOX => write_out_mbox(ctx, v),
            ch::WR_OUT_INTR_MBOX => write_out_intr_mbox(ctx, v),
            ch::WR_DEC => {
                (*ctx).decrementer = v;
                (*ctx).dec_base_ns = crate::clock::host_ns();
            }
            ch::WR_EVENT_MASK => (*ctx).event_mask = v,
            ch::WR_EVENT_ACK => ack_events(ctx, v),
            ch::WR_SRR0 => (*ctx).srr0 = v & 0x3_FFFC,
            _ => {}
        }
    }
}

/// # Safety
/// As [`honour_stop`].
#[inline(always)]
unsafe fn handle(ctx: *mut SpuCtx) -> Spu {
    // SAFETY: the caller's; a context is never null.
    unsafe { Spu::new(NonNull::new_unchecked(ctx)) }
}

/// A raw SPU's outbound mailbox holds one word, and the write stalls while the PPU has not read
/// it: a PPU that polls for a count of 1 would take 2 for empty. An lv2 thread's or a SPURS
/// kernel's word is taken by paths that wake no writer.
///
/// # Safety
/// As [`spu_wrch`].
unsafe fn write_out_mbox(ctx: *mut SpuCtx, v: u32) {
    // SAFETY: the caller's; the reader takes the word under the channel's lock, then wakes us.
    unsafe {
        let out = &raw mut (*ctx).ch_out_mbox;
        if is_raw(ctx) {
            while Channel::len(out) != 0 {
                honour_stop(ctx);
                wait::sleep(ctx.addr(), LOOK_AGAIN, || {
                    Channel::len(out) == 0 || stop_asked(ctx)
                });
            }
        }
        Channel::push(out, v, Channel::ROOM);
    }
}

/// # Safety
/// As [`spu_wrch`].
unsafe fn write_out_intr_mbox(ctx: *mut SpuCtx, v: u32) {
    // SAFETY: the caller's, and the hooks' types.
    unsafe {
        let event =
            hooks::get::<hooks::UserEventHook>(&hooks::g_spu_user_event_hook, Ordering::Acquire);
        if event.is_some_and(|h| h(ctx, v) != 0) {
            return;
        }
        Channel::push(&raw mut (*ctx).ch_out_intr_mbox, v, Channel::ROOM);
        if let Some(h) =
            hooks::get::<hooks::OutMboxHook>(&hooks::g_spu_out_mbox_hook, Ordering::Acquire)
        {
            h((*ctx).spu_group_id, (*ctx).spu_id, 1, v);
        }
    }
}

/// Under the lock-line lock, as everything that raises the lost-reservation event is: a loss that
/// lands between the SPU's read and its acknowledgement must not be acknowledged unseen.
///
/// # Safety
/// As [`spu_wrch`].
unsafe fn ack_events(ctx: *mut SpuCtx, v: u32) {
    coherency::lock();
    // SAFETY: the caller's.
    unsafe {
        (*ctx).event_status.fetch_and(!v, Ordering::SeqCst);
        // A list resumed by its handler stalls again before the handler acknowledges the first
        // stall, since it runs inside the resuming write. The new one is still pending.
        if v & EVENT_SN != 0 && (*ctx).parked.stat != 0 {
            (*ctx).event_status.fetch_or(EVENT_SN, Ordering::SeqCst);
        }
    }
    coherency::unlock();
}

/// `u128 spu_rdch(spu_context*, uint32_t channel)`: the value in the preferred slot.
///
/// # Safety
/// As [`spu_wrch`].
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn spu_rdch(ctx: *mut SpuCtx, channel: u32) -> Quad {
    // SAFETY: the caller's.
    unsafe {
        let status = matches!(
            channel,
            mfc_ch::RD_TAG_STAT | mfc_ch::RD_ATOMIC_STAT | mfc_ch::RD_TAG_MASK
        );
        if status
            && !watched()
            && (*ctx).chan_override.is_null()
            && !stop_asked(ctx)
            && hooks::g_spu_chan_hook.load(Ordering::Relaxed).is_null()
        {
            return Quad::preferred(mfc_status(ctx, channel));
        }
        Quad::preferred(read(ctx, channel))
    }
}

/// The MFC status channels that are a field. They never block.
///
/// # Safety
/// As [`honour_stop`].
#[inline(always)]
const unsafe fn mfc_status(ctx: *const SpuCtx, channel: u32) -> u32 {
    // SAFETY: the caller's.
    unsafe {
        match channel {
            mfc_ch::RD_TAG_STAT => (*ctx).mfc_tag_status,
            mfc_ch::RD_ATOMIC_STAT => (*ctx).atomic_stat,
            _ => (*ctx).mfc_tag_mask,
        }
    }
}

/// # Safety
/// As [`spu_wrch`].
unsafe fn read(ctx: *mut SpuCtx, channel: u32) -> u32 {
    // SAFETY: the caller's.
    unsafe {
        if let Some(o) = overridden(ctx) {
            let mut v = 0;
            if (o.rdch)((*ctx).chan_user, ctx, channel, &raw mut v) != 0 {
                spu_halt(ctx);
            }
            return v;
        }
        honour_stop(ctx);
        histogram::note(ctx, Op::Read, channel);
        let v = value(ctx, channel);
        if g_spu_dma_rec_on.load(Ordering::Relaxed) != 0 {
            spu_dma_rec_rdch(ctx.cast(), channel, v);
        }
        if let Some(h) = hooks::get::<hooks::ChanHook>(&hooks::g_spu_chan_hook, Ordering::Acquire) {
            h(ctx, channel, v);
        }
        v
    }
}

/// Waits until `channel` can be read, where it blocks, and reads it.
///
/// # Safety
/// As [`spu_wrch`].
unsafe fn value(ctx: *mut SpuCtx, channel: u32) -> u32 {
    // SAFETY: the caller's.
    unsafe {
        match channel {
            mfc_ch::RD_TAG_STAT | mfc_ch::RD_ATOMIC_STAT | mfc_ch::RD_TAG_MASK => {
                mfc_status(ctx, channel)
            }
            mfc_ch::RD_LIST_STALL_STAT => mfc::spu_mfc_read_list_stall_stat(ctx),
            ch::RD_IN_MBOX => {
                block(ctx, channel);
                (*ctx).next_reply().unwrap_or_else(|| {
                    let c = &raw mut (*ctx).ch_in_mbox;
                    Channel::pop(c).unwrap_or((*c).value)
                })
            }
            ch::RD_SIG_NOTIFY_1 | ch::RD_SIG_NOTIFY_2 => {
                block(ctx, channel);
                let c = signal(ctx, channel);
                Channel::pop(c).unwrap_or((*c).value)
            }
            ch::RD_EVENT_STAT => {
                // With every event masked off, nothing could end a wait.
                if (*ctx).event_mask != 0 {
                    if blocks() {
                        block(ctx, channel);
                    } else {
                        lost::wait(ctx);
                    }
                }
                lost::poll(ctx);
                pending(ctx)
            }
            ch::RD_DEC => decrementer(ctx),
            ch::RD_EVENT_MASK => (*ctx).event_mask,
            // Bit 0 says whether interrupts are on. The isolation bit is never set here.
            ch::RD_MACH_STAT => (*ctx).int_enable & 1,
            ch::RD_SRR0 => (*ctx).srr0,
            _ => 0,
        }
    }
}

/// The events that are pending and that the SPU has enabled. One it hasn't enabled stays out of
/// both the status and the count, or a wait for another event would end on it.
///
/// # Safety
/// As [`honour_stop`].
unsafe fn pending(ctx: *const SpuCtx) -> u32 {
    // SAFETY: the caller's.
    unsafe { (*ctx).event_status.load(Ordering::Acquire) & (*ctx).event_mask }
}

/// # Safety
/// As [`honour_stop`].
const unsafe fn signal(ctx: *mut SpuCtx, channel: u32) -> *mut Channel {
    // SAFETY: the caller's; only an address.
    unsafe { (&raw mut (*ctx).ch_sig_notify[(channel != ch::RD_SIG_NOTIFY_1) as usize]).cast() }
}

/// The decrementer, which counts down from what the SPU wrote last. One never written counts from
/// its first read.
///
/// # Safety
/// As [`honour_stop`].
unsafe fn decrementer(ctx: *mut SpuCtx) -> u32 {
    let now = crate::clock::host_ns();
    // SAFETY: the caller's.
    unsafe {
        if (*ctx).dec_base_ns == 0 {
            (*ctx).dec_base_ns = now;
        }
        (*ctx)
            .decrementer
            .wrapping_sub(decrementer_ticks(now.saturating_sub((*ctx).dec_base_ns)))
    }
}

/// `ns` in decrementer ticks, modulo 2^32. Seconds apart from the rest: the product of the whole
/// overflows 64 bits after 231 s.
const fn decrementer_ticks(ns: u64) -> u32 {
    let (s, rest) = (ns / 1_000_000_000, ns % 1_000_000_000);
    (s.wrapping_mul(DECREMENTER_HZ) + rest * DECREMENTER_HZ / 1_000_000_000) as u32
}

/// Whether a read of `channel`, one that can block, has something to return.
///
/// # Safety
/// As [`honour_stop`].
unsafe fn ready(ctx: *mut SpuCtx, channel: u32) -> bool {
    // SAFETY: the caller's.
    unsafe {
        match channel {
            ch::RD_IN_MBOX => {
                (*ctx).rcv_evt_n != 0 || Channel::len(&raw const (*ctx).ch_in_mbox) != 0
            }
            ch::RD_EVENT_STAT => {
                lost::poll(ctx);
                pending(ctx) != 0
            }
            _ => Channel::len(signal(ctx, channel)) != 0,
        }
    }
}

/// Sleeps until `channel` is ready, if empty channels block.
///
/// # Safety
/// As [`spu_wrch`].
unsafe fn block(ctx: *mut SpuCtx, channel: u32) {
    // SAFETY: the caller's.
    unsafe {
        if blocks() && !ready(ctx, channel) {
            block_until_ready(ctx, channel);
        }
    }
}

/// # Safety
/// As [`spu_wrch`].
#[cold]
unsafe fn block_until_ready(ctx: *mut SpuCtx, channel: u32) {
    // SAFETY: the caller's.
    unsafe {
        let from = crate::ftrace::on().then(crate::ftrace::now);
        let start = Instant::now();
        let mut report = Duration::from_secs(2);
        (*ctx).status = WAITING;
        // The peer that is to post the word may need the run token.
        yz_lockstep_block_begin(ctx);
        // A raw SPU can answer the PPU hundreds of times a frame, a few microseconds apart. To
        // sleep and be woken for each takes longer than the answer.
        if channel == ch::RD_EVENT_STAT && is_raw(ctx) {
            while start.elapsed() < raw_spin() && !ready(ctx, channel) && !stop_asked(ctx) {
                std::hint::spin_loop();
            }
        }
        while !ready(ctx, channel) {
            if stop_asked(ctx) {
                yz_lockstep_block_end(ctx);
                honour_stop(ctx);
            }
            wait::sleep(ctx.addr(), LOOK_AGAIN, || {
                ready(ctx, channel) || stop_asked(ctx)
            });
            if start.elapsed() >= report {
                report_wait(ctx, channel, start.elapsed());
                report *= 2;
            }
        }
        yz_lockstep_block_end(ctx);
        if let Some(from) = from {
            trace_wait(ctx, channel, from);
        }
        (*ctx).status = RUNNING;
    }
}

/// Names a read that has waited for seconds: after 2 s, then each time that has doubled.
///
/// # Safety
/// As [`honour_stop`].
unsafe fn report_wait(ctx: *const SpuCtx, channel: u32, waited: Duration) {
    // SAFETY: the caller's.
    unsafe {
        eprintln!(
            "[ch-wait] spu={:X} pc=0x{:05X} ch={channel} waited={}ms evstat=0x{:X} evmask=0x{:X} \
             resv[valid={} ea=0x{:08X}]",
            (*ctx).spu_id,
            (*ctx).pc & (LS_SIZE as u32 - 1),
            waited.as_millis(),
            (*ctx).event_status.load(Ordering::Relaxed),
            (*ctx).event_mask,
            (*ctx).resv_valid.load(Ordering::Relaxed),
            (*ctx).resv_ea.load(Ordering::Relaxed)
        );
    }
}

/// `PS3_FTRACE`: a wait since `from`, and the busy time between the thread's last wait and it,
/// under the lifted image and the SPURS workload id its kernel keeps at 0x1DC. A wait too short to
/// be kept doesn't split the busy time.
///
/// # Safety
/// As [`honour_stop`].
unsafe fn trace_wait(ctx: *const SpuCtx, channel: u32, from: u64) {
    const SPU_WAIT: u32 = 3;
    const SPU_BUSY: u32 = 4;
    const WORKLOAD: u32 = 0x1DC;
    thread_local! {
        static BUSY_SINCE: Cell<u64> = const { Cell::new(0) };
    }
    let to = crate::ftrace::now();
    // SAFETY: the caller's.
    let (spu, image, pc, workload) = unsafe {
        let ls = &*(*ctx).ls.cast::<[u8; LS_SIZE]>();
        (
            (*ctx).spu_id,
            (*ctx).image_id.cast_unsigned(),
            (*ctx).pc & (LS_SIZE as u32 - 1),
            mfc::ctx::ls_word(ls, WORKLOAD),
        )
    };
    if !crate::ftrace::long_enough(to - from) {
        return;
    }
    crate::ftrace::span(SPU_WAIT, spu, channel, pc, from, to);
    let busy = BUSY_SINCE.replace(to);
    if busy != 0 && from > busy {
        crate::ftrace::span(SPU_BUSY, spu, image, workload, busy, from);
    }
}

/// `uint32_t spu_rchcnt(spu_context*, uint32_t channel)`: how many reads, or writes, `channel`
/// takes before one blocks.
///
/// # Safety
/// As [`spu_wrch`].
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn spu_rchcnt(ctx: *mut SpuCtx, channel: u32) -> u32 {
    // SAFETY: the caller's.
    unsafe {
        if let Some(o) = overridden(ctx) {
            let mut n = 0;
            if (o.rchcnt)((*ctx).chan_user, ctx, channel, &raw mut n) != 0 {
                spu_halt(ctx);
            }
            return n;
        }
        honour_stop(ctx);
        histogram::note(ctx, Op::Count, channel);
        match channel {
            ch::RD_IN_MBOX => {
                let n = (*ctx).rcv_evt_n.cast_unsigned()
                    + Channel::len(&raw const (*ctx).ch_in_mbox) as u32;
                // A worker run from a PPU thread ends its run rather than poll for commands that
                // only that thread can send.
                if n == 0 && (*ctx).park_on_empty_inmbox != 0 {
                    spu_halt(ctx);
                }
                n
            }
            // The queue holds more than the one word the guest is told of.
            ch::WR_OUT_MBOX => u32::from(Channel::len(&raw const (*ctx).ch_out_mbox) == 0),
            ch::WR_OUT_INTR_MBOX => {
                u32::from(Channel::len(&raw const (*ctx).ch_out_intr_mbox) == 0)
            }
            ch::RD_SIG_NOTIFY_1 | ch::RD_SIG_NOTIFY_2 => Channel::len(signal(ctx, channel)) as u32,
            // The guest reads the status only if this says it won't block.
            ch::RD_EVENT_STAT => u32::from(ready(ctx, channel)),
            mfc_ch::MFC_CMD => MFC_QUEUE,
            // An interrupt handler asks this to tell a stall from any other interrupt.
            mfc_ch::RD_LIST_STALL_STAT => u32::from((*ctx).parked.stat != 0),
            _ => 1,
        }
    }
}

const _: () = assert!(size_of::<Quad>() == 16);

#[cfg(test)]
mod tests;
