//! The SPU interpreter, for code that nothing was lifted for: what a program writes itself, and
//! programs the lifter hasn't seen.
//!
//! [`run`] interprets from an address until a jump gets to lifted code, the caller's return point
//! or a stop. [`step`] is one instruction, which [`super::code`]'s stubs use too. The instructions
//! are in [`table`], what they compute in [`ops`].
//!
//! Three environment variables say what runs here: see [`report`].
//!
//! Ported from ps3recomp's `runtime/spu/spu_interp.c`, MIT, see CREDITS.md.

mod ops;
mod report;
pub mod table;
#[cfg(test)]
mod tests;
pub mod word;

use std::cell::Cell;
use std::ffi::c_int;

use super::Q;
use super::channel::Channel;
use super::code::branch::images;
use super::float::Fpu;
use super::io::{Quad, spu_rchcnt, spu_rdch, spu_wrch};
use super::ls::{LS_SIZE, Ls};
use super::mfc::ctx::SpuCtx;
use super::{code, watch};
use crate::spurs::task_syscall::spu_spurs_taskset_syscall;
use word::Word;

const LS_MASK: u32 = LS_SIZE as u32 - 1;
/// Instructions are at multiples of 4.
const PC_MASK: u32 = LS_MASK & !3;

const RUNNING: u32 = 1;
const STOPPED: u32 = 2;
const HALTED: u32 = 4;
/// `stop_code` after a failed assertion.
const ASSERTION: u32 = 0x1000;

/// `SYS_SPU_THREAD_STOP_RECEIVE_EVENT`: the program asks lv2 for its next event.
const RECEIVE_EVENT: u32 = 0x110;
/// Where a SPURS task calls the task set's services.
const TASK_SYSCALL: u32 = 0xA70;
/// Where a task's kernel context keeps that address, if the task has the real one.
const SYSCALL_ENTRY: u32 = 0x27C4;

/// Where an instruction leads.
pub enum Flow {
    Next,
    Jump(u32),
    /// The program stopped, and `status`, `stop_code` and `pc` say how.
    Stop,
}

/// How a run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// At `pc` there is lifted code, or the caller goes on.
    HandedBack,
    Stopped,
}

/// The SPU an instruction runs on. A copy goes to each handler, in registers.
#[derive(Clone, Copy)]
pub struct Cpu {
    ctx: *mut SpuCtx,
    fpu: Fpu,
}

/// All of these need `ctx` to be this thread's running context. No borrow of it is kept, because
/// a channel's other end is in the runtime and writes to it.
impl Cpu {
    /// # Safety
    /// `ctx` is this thread's running context for as long as this is used.
    #[inline]
    pub unsafe fn new(ctx: *mut SpuCtx) -> Self {
        Self {
            ctx,
            fpu: Fpu::current(),
        }
    }

    #[inline]
    unsafe fn reg(self, n: usize) -> Q {
        unsafe { Q((*self.ctx).gpr[n & 127]) }
    }
    #[inline]
    unsafe fn set(self, n: usize, v: Q) {
        unsafe { (*self.ctx).gpr[n & 127] = v.0 }
    }
    /// A register's preferred slot.
    #[inline]
    unsafe fn word(self, n: usize) -> u32 {
        unsafe { (*self.ctx).gpr[n & 127][0] }
    }
    /// The address of the instruction that runs.
    #[inline]
    unsafe fn pc(self) -> u32 {
        unsafe { (*self.ctx).pc }
    }
    #[inline]
    unsafe fn ls<'a>(self) -> Ls<'a> {
        unsafe { Ls::from_ptr((*self.ctx).ls) }
    }

    #[inline]
    unsafe fn load(self, i: Word, at: u32) -> Flow {
        unsafe {
            self.set(i.rt(), self.ls().q(at));
            self.note_access(at, false);
        }
        Flow::Next
    }
    #[inline]
    unsafe fn store(self, i: Word, at: u32) -> Flow {
        unsafe {
            self.ls().set_q(at, self.reg(i.rt()));
            self.note_access(at, true);
        }
        Flow::Next
    }
    /// For `SPU_LS_WATCH`.
    #[inline]
    unsafe fn note_access(self, at: u32, write: bool) {
        if watch::ls_watched().is_empty() {
            return;
        }
        let at = at & LS_MASK & !15;
        unsafe {
            watch::spu_ls_watch_slow(
                at,
                write.into(),
                self.ls().as_ptr().add(at as usize),
                self.pc(),
                self.word(0) & LS_MASK,
            );
        }
    }

    /// Leaves the return address in `rt`.
    #[inline]
    unsafe fn link(self, i: Word) {
        unsafe { self.set(i.rt(), ops::preferred((self.pc() + 4) & PC_MASK)) }
    }
    /// To the address in the instruction.
    #[inline]
    unsafe fn branch_if(self, yes: bool, i: Word) -> Flow {
        if yes {
            Flow::Jump(i.relative(unsafe { self.pc() }))
        } else {
            Flow::Next
        }
    }
    /// To an address from a register. Such a branch can also turn interrupts on or off.
    #[inline]
    unsafe fn jump(self, i: Word, to: u32) -> Flow {
        let on = match i.0 & 0xC_0000 {
            0 => return Flow::Jump(to),
            0x8_0000 => 0,
            _ => 1,
        };
        unsafe { (*self.ctx).int_enable = on };
        Flow::Jump(to)
    }
    #[inline]
    unsafe fn jump_if(self, yes: bool, i: Word) -> Flow {
        unsafe {
            if yes {
                self.jump(i, self.word(i.ra()))
            } else {
                Flow::Next
            }
        }
    }
    /// Back from an interrupt handler, which preserves every register: if it returns to where it
    /// was taken, the registers saved there come back.
    unsafe fn interrupt_return(self, i: Word) -> Flow {
        unsafe {
            let c = self.ctx;
            let to = (*c).srr0 & PC_MASK;
            if (*c).irq_saved != 0 && to == (*c).irq_resume_pc & LS_MASK {
                (*c).gpr = (*c).irq_gpr;
                (*c).irq_saved = 0;
            }
            self.jump(i, to)
        }
    }

    unsafe fn read_channel(self, i: Word) -> Flow {
        unsafe { self.set(i.rt(), Q(spu_rdch(self.ctx, i.ra() as u32).0)) };
        Flow::Next
    }
    unsafe fn count_channel(self, i: Word) -> Flow {
        unsafe {
            let n = spu_rchcnt(self.ctx, i.ra() as u32);
            self.set(i.rt(), ops::preferred(n));
        }
        Flow::Next
    }
    unsafe fn write_channel(self, i: Word) -> Flow {
        unsafe {
            let v = Quad(self.reg(i.rt()).0);
            spu_wrch(self.ctx, i.ra() as u32, v);
        }
        Flow::Next
    }

    unsafe fn stop(self, code: u32) -> Flow {
        unsafe {
            let c = self.ctx;
            (*c).pc = ((*c).pc + 4) & PC_MASK;
            (*c).stop_code = code;
            (*c).status = STOPPED;
        }
        Flow::Stop
    }
    unsafe fn halt_if(self, yes: bool) -> Flow {
        if !yes {
            return Flow::Next;
        }
        unsafe {
            (*self.ctx).stop_code = ASSERTION;
            self.halted()
        }
    }
    unsafe fn halted(self) -> Flow {
        unsafe { (*self.ctx).status = HALTED };
        Flow::Stop
    }
}

/// Runs the instruction at `pc`, which stays there unless the program stopped.
///
/// # Safety
/// `cpu` has this thread's running context. A channel may end the run from inside, so no frame up
/// to its runner needs dropping.
#[inline]
pub unsafe fn step(cpu: Cpu) -> Flow {
    // SAFETY: the caller's.
    unsafe {
        let i = Word(cpu.ls().w(cpu.pc()));
        table::handler(i)(cpu, i)
    }
}

/// Interprets from `at`, to the first jump to lifted code or a stop.
///
/// With `back`, also to that address, once the stack pointer is what it was at the call
/// (`drain_ret_sp`): the caller goes on there. A negative image is one without any lifted code,
/// and another's at the same address isn't its own: that runs to a stop.
///
/// # Safety
/// As [`step`].
pub unsafe fn run(ctx: *mut SpuCtx, at: u32, back: Option<u32>) -> End {
    // SAFETY: the caller's.
    unsafe {
        (*ctx).pc = at & PC_MASK;
        (*ctx).status = RUNNING;
        match report::Run::start(ctx) {
            None => go(ctx, back, |_| ()),
            Some(mut r) => {
                let end = go(ctx, back, |pc| r.step((*ctx).image_id, pc));
                r.end(ctx, end);
                end
            }
        }
    }
}

#[inline]
unsafe fn go(ctx: *mut SpuCtx, back: Option<u32>, mut each: impl FnMut(u32)) -> End {
    // SAFETY: the caller's.
    unsafe {
        let cpu = Cpu::new(ctx);
        loop {
            // At the start and after a jump.
            let pc = (*ctx).pc;
            if pc == TASK_SYSCALL && task_syscall(ctx) {
                continue;
            }
            // Code run into without a jump gives the same here, and asking for each instruction
            // is what an interpreter would mostly do.
            let own = (*ctx).image_id >= 0;
            if own && code::resolve(ctx, pc).is_some() {
                return End::HandedBack;
            }
            let back = back.filter(|_| own);
            loop {
                let pc = (*ctx).pc;
                if back == Some(pc) && returned(ctx) {
                    return End::HandedBack;
                }
                each(pc);
                match step(cpu) {
                    Flow::Next => (*ctx).pc = (pc + 4) & PC_MASK,
                    Flow::Jump(to) => {
                        (*ctx).pc = to & PC_MASK;
                        break;
                    }
                    Flow::Stop if receive_event(ctx) => {}
                    Flow::Stop => return End::Stopped,
                }
            }
        }
    }
}

unsafe fn returned(ctx: *const SpuCtx) -> bool {
    // SAFETY: the caller's.
    unsafe { (*ctx).drain_ret_sp == 0 || (*ctx).gpr[1][0] == (*ctx).drain_ret_sp }
}

/// A task's call to its task set, if that is ours to answer: only tasks the runtime made have no
/// policy module of their own there. Goes on at the link.
unsafe fn task_syscall(ctx: *mut SpuCtx) -> bool {
    // SAFETY: the caller's.
    unsafe {
        let image = (*ctx).image_id;
        let entry = Ls::from_ptr((*ctx).ls).w(SYSCALL_ENTRY);
        if image != images::LONE_TASK && ((*ctx).policy_mode == 0 || entry != TASK_SYSCALL) {
            return false;
        }
        (*ctx).image_id = images::LONE_TASK;
        spu_spurs_taskset_syscall(ctx);
        (*ctx).image_id = image;
        (*ctx).pc = (*ctx).gpr[0][0] & PC_MASK;
    }
    true
}

thread_local! {
    static EVENT: Cell<Option<[u32; 3]>> = const { Cell::new(None) };
}

/// Runs `f`, in which an SPU program that asks lv2 for an event gets `data`. False from `f` means
/// that none ran.
///
/// The thread that sends an event runs the waiting program itself, so what it gets is this
/// thread's.
pub fn with_event(data: [u32; 3], f: impl FnOnce() -> bool) -> bool {
    let outer = EVENT.replace(Some(data));
    let ran = f();
    EVENT.set(outer);
    ran
}

/// Answers a stop that asks for an event, as lv2 does: takes the queue's key from the outbound
/// mailbox, and leaves `CELL_OK` and the event's data in the inbound one. Without an event the
/// program stops, or nothing would ever wake it.
unsafe fn receive_event(ctx: *mut SpuCtx) -> bool {
    // SAFETY: the caller's.
    unsafe {
        if (*ctx).stop_code != RECEIVE_EVENT {
            return false;
        }
        let Some([a, b, c]) = EVENT.take() else {
            return false;
        };
        Channel::pop(&raw mut (*ctx).ch_out_mbox);
        (*ctx).answer([0, a, b, c]);
        (*ctx).status = RUNNING;
    }
    true
}

/// `uint32_t spu_interp_run(spu_context* ctx, uint32_t start_lsa)`: [`run`] for C. Returns the
/// stop code, or the address it handed back at.
///
/// # Safety
/// As [`run`].
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn spu_interp_run(ctx: *mut SpuCtx, at: u32) -> u32 {
    // SAFETY: the caller's.
    unsafe { spu_interp_run_until(ctx, at, 0) }
}

/// `uint32_t spu_interp_run_until(spu_context* ctx, uint32_t start_lsa, uint32_t stop_lsa)`: the
/// same, and it also hands back at `back`, unless that is 0.
///
/// # Safety
/// As [`run`].
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn spu_interp_run_until(ctx: *mut SpuCtx, at: u32, back: u32) -> u32 {
    // SAFETY: the caller's.
    unsafe {
        match run(ctx, at, (back != 0).then_some(back)) {
            End::HandedBack => (*ctx).pc,
            End::Stopped => (*ctx).stop_code,
        }
    }
}

/// `int spu_interp_step(spu_context* ctx)`: one instruction, for the C tests. 1 if the program
/// stopped.
///
/// # Safety
/// As [`step`].
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn spu_interp_step(ctx: *mut SpuCtx) -> c_int {
    // SAFETY: the caller's.
    unsafe {
        match step(Cpu::new(ctx)) {
            Flow::Next => (*ctx).pc = ((*ctx).pc + 4) & PC_MASK,
            Flow::Jump(to) => (*ctx).pc = to & PC_MASK,
            Flow::Stop => return 1,
        }
    }
    0
}
