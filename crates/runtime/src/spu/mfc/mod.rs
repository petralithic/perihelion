//! The SPU's Memory Flow Controller: DMA between an SPU's 256 KiB local store and guest memory,
//! scatter and gather lists, tag groups, and the identical-transfer watchdog.
//!
//! Ported from ps3recomp's `runtime/spu/spu_dma.h` (MIT, Copyright (c) 2026 Ned Heller /
//! sp00nznet and contributors, notice in `ps3recomp/LICENSE`), as a redesign rather than a
//! translation:
//!
//! - Commands complete as they are issued, as they did in C, so there is no queue: the engine
//!   is the tag group status and the watchdog's state, owned per SPU context ([`MfcEngine`]).
//! - A command is decoded once into a [`Command`] whose [`Kind`] the paths match on.
//! - The rest of the runtime (guest memory, the reservation protocol, the hooks, the clock) is
//!   a [`Host`] the engine is generic over: the runtime's [`CHost`] for the game, an in-memory
//!   host for the tests.
//! - The C engine ran every transfer past about fifty environment-gated checks, each a static
//!   of its own; the general ones are in [`Diag`], read once, behind one flag.
//! - Nothing allocates per command.
//!
//! C reaches it through `spu_dma.h`, which keeps only the inline field reads and writes of the
//! channel interface (a tag status update and read is one AND and a load, and costs less than
//! a call) and declares the rest, which is here under the C names.

mod cmd;
pub(crate) mod ctx;
mod diag;
mod host;
mod list;
mod repeat;
mod xfer;

use std::ffi::c_int;
use std::ptr::NonNull;

pub use cmd::{Command, Kind};
pub use ctx::{Spu, SpuCtx};
pub use diag::Diag;
pub use host::{CHost, CopyHook, Host, XferHook, g_spu_get_copy_hook_size};
pub use list::Cursor;
pub use repeat::{Backoff, Policy, Repeat, Step};
pub use xfer::{MAX_SIZE, Rejected, malformed};

use crate::spu::ls::LS_SIZE;

const MASK: u32 = LS_SIZE as u32 - 1;

/// The repeat episode being reported (`SPU_DMA_REPEAT_LOG`): where and when it started, and the
/// repeated transfer's size.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Episode {
    pub start_ms: u64,
    pub pc: u32,
    pub size: u32,
}

/// One SPU context's MFC (`mfc_engine` in `spu_dma.h`, which C sizes and embeds).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MfcEngine {
    /// Bit `t`: tag group `t` has no transfer outstanding.
    pub tag_completed: u32,
    /// Commands in flight: always 0, since every command completes as it is issued. C reports
    /// `MFC_Cmd`'s channel count from it.
    pub queue_count: u32,
    pub repeat: Repeat,
    pub episode: Episode,
}

const _: () = assert!(size_of::<MfcEngine>() == 48 && align_of::<MfcEngine>() == 8);

impl Default for MfcEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl MfcEngine {
    /// Every tag group idle.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tag_completed: u32::MAX,
            queue_count: 0,
            repeat: Repeat::new(0, 0),
            episode: Episode {
                start_ms: 0,
                pc: 0,
                size: 0,
            },
        }
    }

    /// `MFC_WrTagUpdate` with the mask in `MFC_WrTagMask`: the completed groups among them. Every
    /// update type (immediate, any, all) answers at once, since nothing is ever in flight.
    #[must_use]
    pub const fn tag_status(&self, mask: u32) -> u32 {
        self.tag_completed & mask
    }

    /// An `MFC_Cmd` write (`mfc_submit`): runs the command in the MFC registers and completes its
    /// tag group (unless a list parked in it, or an SDCRZ was refused). Returns the C interface's
    /// code: 0, or -1 for a refused transfer.
    pub fn submit<H: Host>(&mut self, h: &H, spu: Spu, raw: u32) -> c_int {
        let d = Diag::get();
        let r = spu.regs();
        let cmd = Command::decode(raw);
        let step = self
            .repeat
            .step(r.ea as u32, r.lsa, d.repeat, || h.now_ms());
        if step.backoff != Backoff::None || step.ended.is_some() {
            self.back_off(h, d, spu, step, r.size);
        }
        let bit = 1u32 << r.tag;
        self.tag_completed &= !bit;
        if cmd.kind == Kind::Order {
            self.tag_completed |= bit;
            return 0;
        }
        if spu.policy_mode() {
            pm_trace(h, d, r, raw);
        }
        if d.on {
            trace_before(d, spu, r, raw);
        }
        let rc = if cmd.list {
            report_issue(d, spu, r, raw);
            let at = Cursor {
                elem_lsa: r.ea as u32 & MASK,
                left: r.size / 8,
                dest_lsa: r.lsa & MASK,
                ea_base: r.ea & !0xFFFF_FFFF,
            };
            list::run(h, d, spu, at, cmd.element(), r.tag)
        } else {
            xfer::transfer(h, d, spu, r.lsa, r.ea, r.size, cmd).map_or_else(Rejected::rc, |()| 0)
        };
        if d.on {
            trace_after(h, d, spu, r, raw);
        }
        if !spu.is_parked(r.tag) && (cmd.kind != Kind::Sdcrz || rc == 0) {
            self.tag_completed |= bit;
        }
        rc
    }

    /// `MFC_WrListStallAck` (`mfc_list_stall_ack`): resumes the tag's parked list, completing
    /// the tag group when it runs to the end.
    pub fn stall_ack<H: Host>(&mut self, h: &H, spu: Spu, tag: u32) -> c_int {
        let (rc, done) = list::resume(h, Diag::get(), spu, tag);
        if done {
            self.tag_completed |= 1 << (tag & 31);
        }
        rc
    }

    /// The watchdog's slow path: the episode reports and the wait.
    #[cold]
    fn back_off<H: Host>(&mut self, h: &H, d: &Diag, spu: Spu, step: Step, size: u32) {
        if let Some(run) = step.ended
            && d.repeat_log != 0
            && Diag::first(&d.n.repeat_log, d.repeat_log)
        {
            eprintln!(
                "[dma-repeat] spu={} img={} pc=0x{:05X} ea=0x{:08X} lsa=0x{:05X} size={} \
                 repeats={} ms={}",
                spu.spu_id() & 7,
                spu.image_id(),
                self.episode.pc,
                run.last_ea,
                run.last_lsa,
                self.episode.size,
                run.rep,
                h.now_ms().saturating_sub(self.episode.start_ms)
            );
        }
        if step.began {
            self.episode = Episode {
                start_ms: self.repeat.since_ms,
                pc: spu.pc(),
                size,
            };
        }
        if step.warn {
            eprintln!(
                "[spu-dma] img={} pc=0x{:05X}: {} identical transfers to ea=0x{:08X} (after {}s) \
                 -- yielding",
                spu.image_id(),
                spu.pc(),
                self.repeat.rep,
                self.repeat.last_ea,
                h.now_ms().saturating_sub(self.repeat.since_ms) / 1000
            );
        }
        if step.backoff != Backoff::None {
            h.backoff(step.backoff);
        }
    }
}

/// The policy-module trace: a SPURS policy module's first 96 commands, always (its DMA pattern is
/// the first bring-up signal: job list fetch, job module loads, output stores), and 256 more once
/// the PPU is at the job barrier (the barrier watch armed). Once closed it costs a load.
fn pm_trace<H: Host>(h: &H, d: &Diag, r: ctx::Regs, raw: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let n = d.n.pm.load(Relaxed);
    let watch = h.barrier_watch() != 0;
    if n > 96 && !watch {
        return;
    }
    if n < 96 || (watch && d.n.pm_post.load(Relaxed) < 256) {
        if n >= 96 {
            d.n.pm_post.fetch_add(1, Relaxed);
        }
        eprintln!(
            "[spurs-pm] DMA cmd=0x{raw:02X} lsa=0x{:05X} ea=0x{:09X} size=0x{:X} tag={}",
            r.lsa, r.ea, r.size, r.tag
        );
    } else if n == 96 {
        eprintln!("[spurs-pm] DMA trace suppressed from here");
    }
    d.n.pm.fetch_add(1, Relaxed);
}

/// List commands are rare and skip the per-element traces, so the issue is always reported:
/// the destination is what the whole transfer hangs on.
fn report_issue(d: &Diag, spu: Spu, r: ctx::Regs, raw: u32) {
    if Diag::first(&d.n.list_issue, 32) {
        eprintln!(
            "[mfc-list] ISSUE img={} cmd=0x{raw:02X} dest_lsa=0x{:05X} list 0x{:05X} size=0x{:X} \
             ({} elems) tag={}",
            spu.image_id(),
            r.lsa,
            r.ea as u32 & MASK,
            r.size,
            r.size / 8,
            r.tag
        );
    }
}

/// `SPU_DMATRACE`: the command.
#[cold]
fn trace_before(d: &Diag, spu: Spu, r: ctx::Regs, raw: u32) {
    if d.traces(spu.image_id()) && Diag::first(&d.n.trace, 160) {
        eprintln!(
            "[DMA] img{} cmd=0x{raw:02X} lsa=0x{:05X} ea=0x{:09X} size=0x{:X} tag={}",
            spu.image_id(),
            r.lsa,
            r.ea,
            r.size,
            r.tag
        );
    }
}

/// After a command, with some diagnostic on: what a traced GET delivered (a job computing a
/// nonsense address from an empty parameter block shows here), and the watched words.
#[cold]
fn trace_after<H: Host>(h: &H, d: &Diag, spu: Spu, r: ctx::Regs, raw: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let ea = r.ea as u32;
    let word = |at: u32| {
        // SAFETY: a committed guest word.
        h.committed(at, 4).then(|| unsafe {
            u32::from_be_bytes(
                h.guest()
                    .add(at as usize)
                    .cast::<[u8; 4]>()
                    .read_unaligned(),
            )
        })
    };
    let kind = Command::decode(raw).kind;
    if d.traces(spu.image_id())
        && kind == Kind::Get
        && r.size <= 64
        && d.n.trace.load(Relaxed) <= 160
        && h.committed(ea, r.size)
    {
        let ls = spu.ls();
        let got: String = (0..r.size)
            .map(|k| format!(" {:02X}", ls[((r.lsa + k) & MASK) as usize]))
            .collect();
        eprintln!("        got:{got}");
    }
    let covers = |w: u32, at: u32, n: u32| at <= w && u64::from(w) < u64::from(at) + u64::from(n);
    if let Some(w) = d.watch_ea
        && covers(w, ea, r.size)
    {
        let n = d.n.watch_ea.fetch_add(1, Relaxed);
        if n <= 12 || n.is_multiple_of(d.watch_ea_every) {
            eprintln!(
                "[watchea] n={n} spu{} cmd=0x{:02X} ea=0x{ea:08X} size={} lsa=0x{:05X} pc=0x{:05X} \
                 -> [0x{w:08X}]=0x{:08X}",
                spu.spu_id() & 7,
                raw & 0xFF,
                r.size,
                r.lsa,
                spu.pc(),
                word(w).unwrap_or(0)
            );
        }
    }
    if let Some(w) = d.watch_lsa
        && covers(w, r.lsa, r.size)
    {
        let n = d.n.watch_lsa.fetch_add(1, Relaxed) + 1;
        if n <= 12 || n.is_multiple_of(256) {
            eprintln!(
                "[watchlsa] n={n} spu{} cmd=0x{:02X} ea=0x{ea:08X} lsa=0x{:05X} size={} \
                 pc=0x{:05X} -> LS[0x{w:05X}]=0x{:08X}",
                spu.spu_id() & 7,
                raw & 0xFF,
                r.lsa,
                r.size,
                spu.pc(),
                ctx::ls_word(spu.ls(), w)
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The C interface (`spu_dma.h`).

/// A context pointer from C as a handle.
///
/// # Safety
///
/// `p` is null or a live `spu_context` owned by the calling thread, as [`Spu::new`] requires.
unsafe fn spu(p: *mut SpuCtx) -> Option<Spu> {
    // SAFETY: as this function's.
    NonNull::new(p).map(|p| unsafe { Spu::new(p) })
}

/// `void mfc_engine_init(mfc_engine*)`: every tag group idle.
///
/// # Safety
///
/// `m` is null or points to a writable `mfc_engine`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mfc_engine_init(m: *mut MfcEngine) {
    // SAFETY: as this function's.
    if let Some(m) = unsafe { m.as_mut() } {
        *m = MfcEngine::new();
    }
}

/// `int mfc_submit(mfc_engine*, spu_context*, uint32_t cmd)`: an `MFC_Cmd` write.
///
/// # Safety
///
/// `m` is the context's engine and `spu` a live context, both used only by the calling thread
/// (or null: -1).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mfc_submit(m: *mut MfcEngine, spu: *mut SpuCtx, cmd: u32) -> c_int {
    // SAFETY: as this function's.
    match unsafe { (m.as_mut(), self::spu(spu)) } {
        (Some(m), Some(s)) => m.submit(&CHost, s, cmd),
        _ => -1,
    }
}

/// `int mfc_list_stall_ack(mfc_engine*, spu_context*, uint32_t tag)`.
///
/// # Safety
///
/// As [`mfc_submit`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mfc_list_stall_ack(
    m: *mut MfcEngine,
    spu: *mut SpuCtx,
    tag: u32,
) -> c_int {
    // SAFETY: as this function's.
    match unsafe { (m.as_mut(), self::spu(spu)) } {
        (Some(m), Some(s)) => m.stall_ack(&CHost, s, tag),
        _ => -1,
    }
}

/// `int mfc_do_transfer(spu_context*, uint32_t lsa, uint64_t ea, uint32_t size, uint32_t cmd)`:
/// one transfer, outside any command's tag bookkeeping. 0, or -1 when refused.
///
/// # Safety
///
/// `spu` is a live context used only by the calling thread (or null: -1).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mfc_do_transfer(
    spu: *mut SpuCtx,
    lsa: u32,
    ea: u64,
    size: u32,
    cmd: u32,
) -> c_int {
    // SAFETY: as this function's.
    unsafe { self::spu(spu) }.map_or(-1, |s| {
        xfer::transfer(&CHost, Diag::get(), s, lsa, ea, size, Command::decode(cmd))
            .map_or_else(Rejected::rc, |()| 0)
    })
}

/// `int mfc_run_list(spu_context*, uint32_t elem_lsa, uint32_t num_left, uint32_t dest_lsa,
/// uint64_t ea_base, uint32_t base_cmd, uint32_t tag)`.
///
/// # Safety
///
/// As [`mfc_do_transfer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mfc_run_list(
    spu: *mut SpuCtx,
    elem_lsa: u32,
    num_left: u32,
    dest_lsa: u32,
    ea_base: u64,
    base_cmd: u32,
    tag: u32,
) -> c_int {
    let at = Cursor {
        elem_lsa: elem_lsa & MASK,
        left: num_left,
        dest_lsa,
        ea_base,
    };
    // SAFETY: as this function's.
    unsafe { self::spu(spu) }.map_or(-1, |s| {
        list::run(
            &CHost,
            Diag::get(),
            s,
            at,
            Command::decode(base_cmd).element(),
            tag,
        )
    })
}

/// `int mfc_ea_range_committed(uint64_t ea, uint32_t size)`: 1 when `[ea, ea + size)` (the low
/// word of `ea`) is committed guest memory, committing it on first touch.
#[unsafe(no_mangle)]
pub extern "C" fn mfc_ea_range_committed(ea: u64, size: u32) -> c_int {
    c_int::from(host::range_committed(ea as u32, size))
}

/// `uint32_t spu_mfc_read_list_stall_stat(spu_context*)`: `MFC_RdListStallStat`, the tags whose
/// lists parked since the last read, cleared by the read.
///
/// # Safety
///
/// As [`mfc_do_transfer`] (null: 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_mfc_read_list_stall_stat(spu: *mut SpuCtx) -> u32 {
    // SAFETY: as this function's.
    let Some(mut s) = (unsafe { self::spu(spu) }) else {
        return 0;
    };
    let m = s.take_stall_stat();
    let d = Diag::get();
    if d.irq_trace && Diag::first(&d.n.irq, 64) {
        eprintln!(
            "[irq] rdch ListStallStat -> 0x{m:X} img={} pc=0x{:05X} ls12A0={:08X}",
            s.image_id(),
            s.pc(),
            ctx::ls_word(s.ls(), 0x12A0)
        );
    }
    m
}

#[cfg(test)]
mod tests;
