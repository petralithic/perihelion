//! The entry lifted SPU code calls for a call through a register (`bisl`): `spu_call_indirect(ctx)`
//! runs the code at `ctx->pc`.
//!
//! The SPURS kernel's select-workload service, which a policy module calls to ask whether to
//! keep running, is answered here and counted per policy-module run: the scheduler backs a
//! workload off when a run never polled. Everything else goes to the full resolver,
//! `spu_indirect_branch`, as a tail call. Branches and returns (`bi`) leave
//! `spu_indirect_branch` itself in the trampoline slot, since the drain loop recognises it there.
//!
//! Replaces ps3recomp's `runtime/spu/spu_dispatch_mt.c` (a fast path no lifted code reached) and
//! the select-workload half of `spu_indirect_branch`, MIT, see CREDITS.md.

use std::cell::Cell;
use std::ffi::c_int;

use super::mfc::ctx::SpuCtx;

const LS_MASK: u32 = 0x3_FFFF;
/// The SPURS kernel's select-workload service, at a reserved address a policy module branches
/// to (`SPURS_PM_SELECT_WORKLOAD_LS`).
const PM_SELECT_WORKLOAD: u32 = 0x9D0;

#[cfg(not(test))]
unsafe extern "C-unwind" {
    fn spu_indirect_branch(ctx: *mut SpuCtx);
    fn spu_irq_regs_maybe_restore(ctx: *mut SpuCtx) -> c_int;
}

#[cfg(test)]
use tests::{spu_indirect_branch, spu_irq_regs_maybe_restore};

thread_local! {
    /// Select-workload calls in this thread's current policy-module run.
    static POLLS: Cell<u32> = const { Cell::new(0) };
}

/// Starts counting a policy-module run's select-workload calls on this thread.
pub fn begin_policy_run() {
    POLLS.with(|p| p.set(0));
}

/// The select-workload calls of this thread's current policy-module run so far.
pub fn policy_polls() -> u32 {
    POLLS.with(Cell::get)
}

/// cellSpursModulePoll: "no contention, keep running". The kernel's selection copies the
/// instance's first line into the context's tempArea (LS 0x100) on every call, not only at
/// module entry, and jobs that ran since may have overwritten it. Returns to the caller.
#[cold]
fn select_workload(ctx: &mut SpuCtx) {
    POLLS.with(|p| p.set(p.get() + 1));
    ctx.gpr[3] = [0; 4];
    // SAFETY: `ls` is this context's 256 KB local store.
    let ls = unsafe { std::slice::from_raw_parts_mut(ctx.ls, LS_MASK as usize + 1) };
    let sp = u32::from_be_bytes([ls[0x1C4], ls[0x1C5], ls[0x1C6], ls[0x1C7]]);
    #[cfg(not(test))]
    if sp != 0 {
        // SAFETY: the guest space spans every 32-bit address; 0x80 bytes from the kernel's
        // instance pointer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                crate::vm::base().add(sp as usize),
                ls[0x100..].as_mut_ptr(),
                0x80,
            );
        }
    }
    #[cfg(test)]
    let _ = sp;
    ctx.pc = ctx.gpr[0][0] & LS_MASK;
}

/// Runs the code at `ctx->pc` (a lifted `bisl`).
///
/// # Safety
/// `ctx` is the calling SPU thread's live context.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn spu_call_indirect(ctx: *mut SpuCtx) {
    // SAFETY: the caller's.
    let c = unsafe { &mut *ctx };
    if c.policy_mode != 0 && c.pc & LS_MASK == PM_SELECT_WORKLOAD {
        c.pc &= LS_MASK;
        // SAFETY: as above. An interrupt return restores registers on the first dispatch at
        // the saved address, as the full resolver does before its own checks.
        unsafe { spu_irq_regs_maybe_restore(ctx) };
        // SAFETY: as above; the restore is done with the context.
        select_workload(unsafe { &mut *ctx });
        return;
    }
    // SAFETY: as above.
    unsafe { spu_indirect_branch(ctx) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spu::lifted_thread;

    thread_local! {
        static RESOLVED: Cell<u32> = const { Cell::new(0) };
    }

    pub unsafe extern "C-unwind" fn spu_indirect_branch(_: *mut SpuCtx) {
        RESOLVED.with(|r| r.set(r.get() + 1));
    }
    pub unsafe extern "C" fn spu_irq_regs_maybe_restore(_: *mut SpuCtx) -> c_int {
        0
    }

    fn ctx() -> Box<SpuCtx> {
        // SAFETY: every field of the mirror is valid as zeroes.
        let mut c: Box<SpuCtx> = unsafe { Box::new_zeroed().assume_init() };
        lifted_thread::reset(&mut c, 0);
        c
    }

    #[test]
    fn select_workload_is_answered_and_counted() {
        let mut c = ctx();
        c.policy_mode = 1;
        c.gpr[0][0] = 0x4_1234;
        c.gpr[3] = [9; 4];
        begin_policy_run();
        for n in 1..=2 {
            c.pc = 0x7A00_0000 | PM_SELECT_WORKLOAD;
            unsafe { spu_call_indirect(&raw mut *c) };
            assert_eq!((c.pc, c.gpr[3][0], policy_polls()), (0x1234, 0, n));
        }
        assert_eq!(RESOLVED.with(Cell::get), 0);
    }

    #[test]
    fn everything_else_goes_to_the_resolver() {
        let mut c = ctx();
        c.pc = PM_SELECT_WORKLOAD; // not a policy module: an ordinary address
        begin_policy_run();
        unsafe { spu_call_indirect(&raw mut *c) };
        c.policy_mode = 1;
        c.pc = 0x9C0; // exit-to-kernel stays with the resolver
        unsafe { spu_call_indirect(&raw mut *c) };
        assert_eq!((RESOLVED.with(Cell::get), policy_polls()), (2, 0));
    }
}
