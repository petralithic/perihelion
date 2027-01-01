//! Code a program writes for itself: register save and restore stubs, patched call sites.
//!
//! It exists only at run time, so nothing can lift it. These are short and use few instructions,
//! which [`run`] does here, up to their branch; at the first other one the interpreter goes on by
//! itself.

use std::sync::atomic::AtomicU32;

use super::{LS_MASK, lifted, resolve};
use crate::spu::interp::word::Word;
use crate::spu::interp::{self, Cpu, End, Flow, table};
use crate::spu::ls::{LS_SIZE, Ls};
use crate::spu::mfc::ctx::SpuCtx;
use crate::spu::run::spu_indirect_branch;
use crate::spurs::first;

const RUNNING: u32 = 1;
/// The instructions run before giving up on a stub that doesn't end.
const LIMIT: u32 = 4096;

/// Runs the code at `ctx.pc` as it is in local store, to its first branch, and queues that.
/// False when nothing could be run.
///
/// # Safety
/// `ctx` is this thread's running context, and no frame up to its runner needs dropping.
pub(super) unsafe fn run(ctx: *mut SpuCtx) -> bool {
    // SAFETY: the caller's.
    unsafe {
        (*ctx).pc &= LS_MASK & !3;
        let cpu = Cpu::new(ctx);
        for _ in 0..LIMIT {
            let pc = (*ctx).pc;
            if !table::is_simple(Word(Ls::from_ptr((*ctx).ls).w(pc))) {
                // A module is entered at its 16-byte header, which runs into its first function.
                if lifted(ctx, pc) {
                    return go(ctx, pc);
                }
                return interpret(ctx, pc);
            }
            match interp::step(cpu) {
                Flow::Next => (*ctx).pc = (pc + 4) & LS_MASK,
                Flow::Jump(to) => return go(ctx, to & LS_MASK & !3),
                Flow::Stop => return true,
            }
        }
    }
    static N: AtomicU32 = AtomicU32::new(0);
    if first(&N, 4) {
        // SAFETY: the caller's.
        let (image, pc) = unsafe { ((*ctx).image_id, (*ctx).pc & LS_MASK) };
        eprintln!("[spu-smc] img={image}: no end after {LIMIT} instructions from 0x{pc:05X}");
    }
    false
}

/// Queues a branch to `to`.
unsafe fn go(ctx: *mut SpuCtx, to: u32) -> bool {
    // SAFETY: the caller's context.
    unsafe {
        (*ctx).pc = to;
        (*ctx).tramp_fn = Some(spu_indirect_branch);
    }
    true
}

/// Goes on at `pc` in the interpreter, until it is back in lifted code or where the caller's
/// drain loop returns: that is in the middle of a function, so nothing is lifted at it, and the
/// interpreter would run on through the caller.
unsafe fn interpret(ctx: *mut SpuCtx, pc: u32) -> bool {
    // SAFETY: the caller's context.
    unsafe {
        static N: AtomicU32 = AtomicU32::new(0);
        if first(&N, 8) {
            eprintln!(
                "[spu-smc] img={} interpreting from 0x{pc:05X} (0x{:08X})",
                (*ctx).image_id,
                Ls::from_ptr((*ctx).ls).w(pc)
            );
        }
        let back = (*ctx).drain_ret_pc;
        let end = interp::run(ctx, pc, (back != 0).then_some(back));
        // A queued branch, not a return: with no loop above to see where the pc is, the run would
        // end here.
        let at = (*ctx).pc & LS_MASK;
        if (*ctx).image_id >= 0
            && (*ctx).status & RUNNING != 0
            && (back == 0 || at != back)
            && resolve(ctx, at).is_some()
        {
            (*ctx).tramp_fn = Some(spu_indirect_branch);
            return true;
        }
        end == End::HandedBack || (*ctx).stop_code != 0
    }
}

/// Skips a call into empty local store: `bisl r0, rX` to `at`, where there is nothing.
///
/// An empty word is `stop 0`, which would end the SPU's program and with it everything waiting for
/// it. A program calls a handler from a table only when the entry isn't null, so a stale entry
/// is treated as a null one. `SPU_EMPTY_CALL_HALT=1` stops there instead.
pub(super) unsafe fn skip_empty_call(ctx: *mut SpuCtx, at: u32) -> bool {
    /// Above this is the stack.
    const STACK: usize = 0x3_E000;
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // SAFETY: the caller's context; only read until the end.
    unsafe {
        let ls = &*(*ctx).ls.cast::<[u8; LS_SIZE]>();
        let from = at as usize;
        let lr = (*ctx).gpr[0][0] & LS_MASK;
        if *OFF.get_or_init(|| std::env::var("SPU_EMPTY_CALL_HALT").is_ok_and(|v| v == "1"))
            || from + 16 > STACK
            || ls[from..from + 16] != [0; 16]
            || lr < 4
            || lr as usize + 4 > LS_SIZE
        {
            return false;
        }
        let call = Word(Ls::from_ptr((*ctx).ls).w(lr - 4));
        if call.0 >> 21 != 0x1A9 || call.rt() != 0 || (*ctx).gpr[call.ra()][0] & LS_MASK != at {
            return false;
        }
        static N: AtomicU32 = AtomicU32::new(0);
        if first(&N, 16) {
            let start = ls[..from]
                .iter()
                .rposition(|&b| b != 0)
                .map_or(0, |i| i + 1);
            let end = ls[from..]
                .iter()
                .position(|&b| b != 0)
                .map_or(LS_SIZE, |i| from + i);
            eprintln!(
                "[spu] img={}: call from LS 0x{:05X} into empty local store 0x{at:05X} (0x{start:05X}-0x{end:05X}) skipped, r3=0x{:05X}",
                (*ctx).image_id,
                lr - 4,
                (*ctx).gpr[3][0] & LS_MASK,
            );
        }
        (*ctx).pc = lr;
        (*ctx).tramp_fn = None;
    }
    true
}
