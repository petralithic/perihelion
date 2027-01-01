//! A taskset task's calls into its policy module, for a task that runs without one.
//!
//! The call's number is in r3 (bit 4 marks the second version of the interface) and its argument
//! in local store at 0x2FD0.
//!
//! Ported from ps3recomp's `runtime/spu/spu_channels.c`, MIT, see CREDITS.md.

use std::cell::Cell;
use std::ffi::c_int;
use std::sync::atomic::AtomicU32;

use super::{env_on, first, guest, task_signal};
use crate::spu::lockstep::{yz_lockstep_block_begin, yz_lockstep_block_end};
use crate::spu::ls::Ls;
use crate::spu::mfc::ctx::SpuCtx;
use crate::spu::run::{STOPPED_BY_STOP, spu_halt};

const EXIT: u32 = 0;
const WAIT_SIGNAL: u32 = 2;

/// Where the task's context has its taskset and number.
const TASKSET: u32 = 0x27BC;
const TASK: u32 = 0x27D4;
/// The object a wait is for, in the call's argument; the low bits are flags.
const OBJECT: u32 = 0x2FDC;

/// The image of a task that [`super::task_run`] starts at its bootstrap, which exits once before
/// the task's own entry and expects that to return.
const BOOTSTRAPPED: c_int = 22;

/// `void spu_spurs_taskset_syscall(spu_context*)`: the call `ctx` is making. The caller goes on at
/// the link register.
///
/// # Safety
/// `ctx` is this thread's running context, and no frame up to its runner needs dropping.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn spu_spurs_taskset_syscall(ctx: *mut SpuCtx) {
    // SAFETY (whole function): the caller's; `ls` is only read between calls that leave.
    unsafe {
        let raw = (*ctx).gpr[3][0];
        let ls = Ls::from_ptr((*ctx).ls);
        let image = (*ctx).image_id;
        static LINES: AtomicU32 = AtomicU32::new(0);
        if first(&LINES, 24) {
            eprintln!(
                "[spurs-task] system call {} (0x{raw:X}) img={image} link=0x{:05X} object=0x{:08X}",
                raw & 15,
                (*ctx).gpr[0][0] & 0x3_FFFF,
                ls.w(OBJECT)
            );
        }
        match raw & 15 {
            EXIT if image != BOOTSTRAPPED || bootstrapped() => {
                (*ctx).status = STOPPED_BY_STOP;
                spu_halt(ctx);
                return;
            }
            WAIT_SIGNAL => {
                let (ts, id, object) = (ls.w(TASKSET), ls.w(TASK), ls.w(OBJECT) & !15);
                if ts != 0 {
                    wait(ctx, ts, id, object);
                }
            }
            // YIELD, POLL and the workload flag: nothing else wants this SPU.
            _ => {}
        }
        (*ctx).gpr[3][0] = 0;
    }
}

/// Whether this thread's task has exited before. A task has a thread of its own.
fn bootstrapped() -> bool {
    thread_local!(static EXITED: Cell<bool> = const { Cell::new(false) });
    EXITED.replace(true)
}

/// Sleeps until the task is signalled, unless a wake was waiting for it.
unsafe fn wait(ctx: *mut SpuCtx, ts: u32, id: u32, object: u32) {
    if task_signal::park(ts, id, object) {
        // SAFETY: the caller's context. A sleeping task must not hold the lockstep token.
        unsafe { yz_lockstep_block_begin(ctx) };
        task_signal::wait(ts, id);
        task_signal::unpark(ts, id);
        // SAFETY: as above.
        unsafe { yz_lockstep_block_end(ctx) };
    }
    deliver_owed(object);
}

/// `SPURS_EF_OBJ_DELIVER`: puts the event bits a set on the PPU left for `object` into it, where
/// the task reads them next. Here and not at the set: the task can't have looked yet. Which of
/// the object's 16 slots it will look at isn't known, so all get them.
fn deliver_owed(object: u32) {
    if object == 0 || !env_on("SPURS_EF_OBJ_DELIVER") {
        return;
    }
    let bits = task_signal::take_owed(object);
    if bits != 0 {
        guest::raw_w16(object, bits);
        for slot in 0..16 {
            guest::raw_w16(object + 0x30 + 2 * slot, bits);
        }
    }
}
