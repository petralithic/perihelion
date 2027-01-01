//! Running lifted SPU code on a host thread: the halt target, the transfer loop and interrupts.
//!
//! A lifted function that ends in a branch doesn't call its target. It sets `ctx.pc`, queues the
//! target in the context (`tramp_fn`) and returns, and the loop that called it runs the target
//! next, so guest loops never grow the host stack. A lifted call runs the callee and then a loop
//! of its own ([`spu_drain_call_full`]) until the guest is back at the return address.
//!
//! Three things leave the nested host calls behind, by [`escape`]:
//! - a halt or stop ends the run ([`spu_halt`]);
//! - a non-local return (a task resuming, a stack reset) drops the call chain and carries on
//!   from `ctx.pc` ([`spu_restart_dispatch`]);
//! - an interrupt handler's `iret` below the loop that took the interrupt resumes that loop.
//!
//! So no function here, or called on the way to these, may hold a value that needs dropping
//! across a call into lifted code.
//!
//! Ported from ps3recomp's `runtime/spu/spu_channels.c` and `spu_drain.c`, MIT, see CREDITS.md.

use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::mem::MaybeUninit;
use std::ptr::{null, null_mut};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use super::code;
pub(crate) use super::code::branch::spu_indirect_branch;
use super::escape::{self, Point};
use super::float_mode;
use super::lockstep::{yz_lockstep_register, yz_lockstep_unregister};
use super::ls::LS_SIZE;
use super::mfc::ctx::SpuCtx;
use super::steps;
use crate::spurs::first;

/// A lifted function, or the resolver. A halt under one unwinds it on WebAssembly.
pub type SpuFn = unsafe extern "C-unwind" fn(*mut SpuCtx);

const LS_MASK: u32 = LS_SIZE as u32 - 1;
/// `SPU_STATUS_*`, the SPU status register's bits.
pub(crate) const STOPPED_BY_STOP: u32 = 2;
pub(crate) const STOPPED_BY_HALT: u32 = 4;
/// The codes a run is left with.
const HALTED: usize = 1;
const RESTART: usize = 2;

thread_local! {
    /// Where a halt on this thread goes: the innermost run's point, null outside one.
    static HALT: Cell<*const Point> = const { Cell::new(null()) };
}

/// A drain loop that took an interrupt (`ctx.irq_frame`): its `iret` comes back here.
#[repr(C)]
pub struct IrqFrame {
    /// Filled by each `enter` once an interrupt is taken.
    point: MaybeUninit<Point>,
    prev: *mut Self,
    depth: u32,
    image: c_int,
}

/// What [`call`] and [`resume`] run under an [`escape::enter`].
struct Job {
    f: SpuFn,
    ctx: *mut SpuCtx,
}

unsafe extern "C-unwind" fn call(j: *mut c_void) {
    // SAFETY: `under` passes a live `Job`.
    unsafe {
        let j = &*j.cast::<Job>();
        (j.f)(j.ctx);
    }
}

/// `f(ctx)` and every transfer it queues.
unsafe extern "C-unwind" fn call_and_drain(j: *mut c_void) {
    // SAFETY: as `call`.
    unsafe {
        let j = &*j.cast::<Job>();
        (j.f)(j.ctx);
        spu_drain_all(j.ctx);
    }
}

unsafe fn under(at: *mut Point, body: escape::Body, f: SpuFn, ctx: *mut SpuCtx) -> usize {
    let mut j = Job { f, ctx };
    // SAFETY: the caller's; `j` outlives the call.
    unsafe { escape::enter(at, body, (&raw mut j).cast()) }
}

/// Ends the current run on this thread: the runner returns "halted". Returns only when no run is
/// in progress.
///
/// # Safety
/// `ctx` is this thread's running context, and no frame up to its runner needs dropping.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn spu_halt(ctx: *mut SpuCtx) {
    // SAFETY: the caller's.
    let c = unsafe { &*ctx };
    if c.status == STOPPED_BY_HALT {
        report_halt(c);
    }
    let at = HALT.replace(null());
    if !at.is_null() {
        // SAFETY: the innermost run's point, on this thread.
        unsafe { escape::leave(at, HALTED) }
    }
}

/// A halt instruction is a failed assertion of the guest's: its low registers name the input.
#[cold]
fn report_halt(c: &SpuCtx) {
    static N: AtomicU32 = AtomicU32::new(0);
    if first(&N, 6) {
        let regs: String = (3..=16)
            .chain([80, 85])
            .map(|r| format!(" r{r}={:08X}", c.gpr[r][0]))
            .collect();
        eprintln!(
            "[spu-halt] img={} pc=0x{:05X} regs:{regs}",
            c.image_id,
            c.pc & LS_MASK
        );
    }
}

/// An SPU `stop`. Lifted code returns to its caller after it, as a policy module's
/// stop-and-signal expects; a private context has nothing to resume it, so its run ends.
///
/// # Safety
/// As [`spu_halt`].
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn spu_stop(ctx: *mut SpuCtx) {
    // SAFETY: the caller's.
    unsafe {
        (*ctx).status = STOPPED_BY_STOP;
        if !(*ctx).chan_override.is_null() {
            spu_halt(ctx);
        }
    }
}

/// Drops the host call chain and carries on from `ctx.pc` in the runner, with the guest's state
/// as it is.
///
/// # Safety
/// As [`spu_halt`].
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn spu_restart_dispatch(ctx: *mut SpuCtx) {
    // SAFETY: the caller's.
    unsafe {
        (*ctx).tramp_fn = None;
        let at = HALT.get();
        if !at.is_null() {
            escape::leave(at, RESTART);
        }
        eprintln!(
            "[spu] non-local return outside a run at 0x{:05X}",
            (*ctx).pc
        );
        (*ctx).status = STOPPED_BY_HALT;
    }
}

/// Whether a run is in progress on this thread, for a halt or restart to end.
#[unsafe(no_mangle)]
pub extern "C" fn spu_run_armed() -> c_int {
    c_int::from(!HALT.get().is_null())
}

/// Makes `at` this thread's halt target; the returned one goes back with `HALT.set`. A job run
/// synchronously inside another SPU's run nests.
fn arm(at: *const Point) -> *const Point {
    HALT.replace(at)
}

/// Runs a lifted entry until it halts (1), or returns with nothing queued (0).
///
/// # Safety
/// `ctx` is a live context no other thread runs, and `entry` takes it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_run_with_halt(entry: SpuFn, ctx: *mut SpuCtx) -> c_int {
    steps::direct_init();
    let float = float_mode::enter();
    let mut point = Point::new();
    let at = &raw mut point;
    // SAFETY: `ctx` is this thread's.
    unsafe {
        let c = &mut *ctx;
        c.irq_saved = 0;
        c.steps = 0; // step 0 is the entry: a later branch to LS 0 ends a job
        c.tramp_fn = None;
        c.recent = steps::slot();
        fresh_stack(c);
        yz_lockstep_register(ctx);
    }
    let outer = arm(at);
    // SAFETY: `at` lives to the end; the bodies run this thread's context.
    let halted = unsafe {
        let mut code = under(at, call_and_drain, entry, ctx);
        while code == RESTART {
            fresh_stack(&mut *ctx);
            code = under(at, call_and_drain, spu_indirect_branch, ctx);
        }
        code == HALTED
    };
    HALT.set(outer);
    // SAFETY: as above.
    unsafe {
        (*ctx).tramp_fn = None;
        (*ctx).recent = null_mut();
        yz_lockstep_unregister(ctx);
    }
    float_mode::leave(&float);
    c_int::from(halted)
}

/// No lifted caller, no drain loop and no interrupted loop is live. A context that outlives its
/// runs would otherwise carry the depth of the last one, and a stale return address stops the
/// interpreter as soon as the guest passes it.
const fn fresh_stack(c: &mut SpuCtx) {
    c.host_depth = 0;
    c.irq_frame = null_mut();
    c.drain_ret_pc = 0;
}

/// Calls one lifted function on a private context as its caller would (r0 is the return
/// address), to its return (0), a halt (1) or a non-local return, which leaves it for good (2).
///
/// # Safety
/// As [`spu_run_with_halt`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_private_call(ctx: *mut SpuCtx, f: SpuFn) -> c_int {
    unsafe extern "C-unwind" fn body(j: *mut c_void) {
        // SAFETY: as `call`.
        unsafe {
            let j = &*j.cast::<Job>();
            let ret = (*j.ctx).gpr[0][0];
            (*j.ctx).host_depth = 1;
            (j.f)(j.ctx);
            spu_drain_call_full(j.ctx, ret);
        }
    }
    let float = float_mode::enter();
    let mut point = Point::new();
    let at = &raw mut point;
    let outer = arm(at);
    // SAFETY: as `spu_run_with_halt`.
    let code = unsafe {
        (*ctx).tramp_fn = None;
        let code = under(at, body, f, ctx);
        (*ctx).tramp_fn = None;
        code
    };
    HALT.set(outer);
    float_mode::leave(&float);
    code as c_int
}

/// Whether `f` is the resolver, which a return through a register queues.
fn is_resolver(f: SpuFn) -> bool {
    std::ptr::fn_addr_eq(f, spu_indirect_branch as SpuFn)
}

/// The function to run for a queued transfer: the interrupt handler's when one is due and can
/// be taken.
unsafe fn next(ctx: *mut SpuCtx, f: SpuFn) -> (SpuFn, bool) {
    // SAFETY: this thread's context.
    unsafe {
        steps::hop(ctx, f);
        let c = &mut *ctx;
        if c.int_enable != 0 {
            if c.event_status.load(Ordering::Relaxed) & c.event_mask == 0 {
                note_irq_wait(c);
            } else if take_interrupt(c) {
                return (spu_indirect_branch, true);
            }
        }
        (f, false)
    }
}

/// Runs queued transfers until none is left (a run's outermost loop).
///
/// # Safety
/// As [`spu_halt`].
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn spu_drain_all(ctx: *mut SpuCtx) {
    // SAFETY: this thread's context.
    unsafe {
        guard_depth(ctx);
        while let Some(f) = (*ctx).tramp_fn.take() {
            // No frame for an interrupt taken here: its iret, from any depth, restarts the run,
            // which is this loop with an empty stack.
            next(ctx, f).0(ctx);
        }
    }
}

/// After a lifted call: runs the transfers the callee queued until the guest is back at
/// `return_pc`.
///
/// Coming back means the return address with r1 at or above where it was: code of another image
/// loaded over the caller can pass through the same address deeper in its stack. A callee may
/// also come back on a lifted entry that isn't the return address (a function that jumps to
/// where it "returns"): that runs here too. Anywhere else, the host frames no longer match the
/// guest's and the run restarts from the guest's state.
///
/// # Safety
/// `ctx` is this thread's running context.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn spu_drain_call_full(ctx: *mut SpuCtx, return_pc: u32) {
    // SAFETY (whole function): this thread's context, reached by pointer around each call, which
    // changes it. `irq` stays in place until the function returns or its frame is left, and
    // `leave_frame` unlinks it first.
    unsafe {
        guard_depth(ctx);
        let ret = return_pc & LS_MASK;
        let outer = ((*ctx).drain_ret_pc, (*ctx).drain_ret_sp);
        let sp0 = (*ctx).gpr[1][0];
        let mut irq = IrqFrame {
            point: MaybeUninit::uninit(),
            prev: null_mut(),
            depth: 0,
            image: 0,
        };
        let me = &raw mut irq;
        // Whether an interrupt was taken here: until then the context can't name this frame.
        let mut armed = false;
        let leave_frame = |ctx: *mut SpuCtx, me: *mut IrqFrame, armed: bool| {
            if armed && (*ctx).irq_frame == me.cast() {
                (*ctx).irq_frame = (*me).prev.cast();
            }
            ((*ctx).drain_ret_pc, (*ctx).drain_ret_sp) = outer;
        };
        let back = |ctx: *mut SpuCtx| (*ctx).pc & LS_MASK == ret && (*ctx).gpr[1][0] >= sp0;
        loop {
            while let Some(f) = (*ctx).tramp_fn.take() {
                if is_resolver(f) && back(ctx) {
                    leave_frame(ctx, me, armed);
                    return;
                }
                (*ctx).drain_ret_pc = ret; // again: a nested loop changed it
                (*ctx).drain_ret_sp = sp0;
                let (f, taken) = next(ctx, f);
                armed |= taken;
                if taken && (*ctx).irq_frame != me.cast() {
                    (*me).prev = (*ctx).irq_frame.cast();
                    (*me).depth = (*ctx).host_depth;
                    (*me).image = (*ctx).image_id;
                    (*ctx).irq_frame = me.cast();
                }
                // The handler may run on as transfers of this loop, so every step can end in
                // its iret until the frame is popped.
                if !armed || (*ctx).irq_frame != me.cast() {
                    f(ctx);
                } else if under((&raw mut (*me).point).cast(), call, f, ctx) != 0 {
                    // The iret, from deeper down: registers back, pc at the interrupted code.
                    (*ctx).host_depth = (*me).depth;
                    (*ctx).image_id = (*me).image;
                    (*ctx).tramp_fn = Some(spu_indirect_branch);
                    leave_frame(ctx, me, armed);
                }
            }
            if back(ctx) {
                leave_frame(ctx, me, armed);
                return;
            }
            if !code::lifted(ctx, (*ctx).pc & LS_MASK) {
                leave_frame(ctx, me, armed);
                spu_restart_dispatch(ctx);
                return;
            }
            (*ctx).tramp_fn = Some(spu_indirect_branch);
        }
    }
}

/// Takes a pending interrupt when the guest planted a branch at LS 0: the resume point goes to
/// SRR0, interrupts go off, and the pc to the handler. False, and nothing changes, when LS 0
/// holds no branch.
///
/// A handler preserves every register: the guest's own shim for that sits outside any image the
/// lifter sees, so the registers are kept here and put back at the iret.
fn take_interrupt(c: &mut SpuCtx) -> bool {
    // SAFETY: the context's 256 KB local store.
    let w = u32::from_be_bytes(unsafe { *c.ls.cast::<[u8; 4]>() });
    // `bra` (absolute) or `br` (from 0): the same target.
    if !matches!(w >> 23, 0x060 | 0x064) {
        static N: AtomicU32 = AtomicU32::new(0);
        if first(&N, 4) {
            eprintln!("[spu-int] pending, but LS 0 (0x{w:08X}) is no branch: not taken");
        }
        return false;
    }
    c.srr0 = c.pc;
    c.int_enable = 0;
    c.irq_saved = 1;
    c.irq_resume_pc = c.pc;
    c.irq_gpr = c.gpr;
    c.pc = ((w >> 7 & 0xFFFF) << 2) & LS_MASK;
    static N: AtomicU32 = AtomicU32::new(0);
    if first(&N, 16) {
        eprintln!(
            "[spu-int] img={} vector->0x{:05X} (srr0=0x{:05X} events=0x{:X} stalled=0x{:X})",
            c.image_id,
            c.pc,
            c.srr0,
            c.event_status.load(Ordering::Relaxed) & c.event_mask,
            c.parked.mask,
        );
    }
    true
}

/// Puts back the registers an interrupt saved once its handler's `iret` lands: the first
/// dispatch at the resume point with interrupts on again (the handler runs with them off). When
/// that is below the loop that took the interrupt, that loop resumes and this doesn't return.
/// 1 when it restored.
///
/// # Safety
/// As [`spu_halt`].
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn spu_irq_regs_maybe_restore(ctx: *mut SpuCtx) -> c_int {
    // SAFETY: the caller's.
    unsafe {
        let c = &mut *ctx;
        if c.irq_saved == 0 || c.int_enable == 0 || (c.pc ^ c.irq_resume_pc) & LS_MASK != 0 {
            return 0;
        }
        c.gpr = c.irq_gpr;
        c.irq_saved = 0;
        let f = c.irq_frame.cast::<IrqFrame>();
        if f.is_null() {
            if c.host_depth > 0 {
                spu_restart_dispatch(ctx); // taken by the run's outermost loop
            }
        } else if c.host_depth > (*f).depth {
            escape::leave((&raw const (*f).point).cast(), 1);
        } else {
            c.irq_frame = (*f).prev.cast();
        }
    }
    1
}

/// A number from the environment: decimal, or hexadecimal after `0x`.
fn number(v: &str) -> Option<u32> {
    v.strip_prefix("0x")
        .map_or_else(|| v.parse().ok(), |h| u32::from_str_radix(h, 16).ok())
}

/// `SPU_IRQWAIT_DIAG=1`: an SPU with interrupts on and none to take, every 2^22 such steps on a
/// host thread and 24 times at most: which event it waits for, and that it never comes.
/// `SPU_IRQWAIT_LS=<hex>` adds the 16 bytes at that local store address.
#[inline]
fn note_irq_wait(c: &SpuCtx) {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| {
        std::env::var("SPU_IRQWAIT_DIAG").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
    }) {
        report_irq_wait(c);
    }
}

#[cold]
fn report_irq_wait(c: &SpuCtx) {
    thread_local!(static STEPS: Cell<u64> = const { Cell::new(0) });
    static LINES: AtomicU32 = AtomicU32::new(0);
    static AT: OnceLock<Option<usize>> = OnceLock::new();
    let n = STEPS.get() + 1;
    STEPS.set(n);
    if !n.is_multiple_of(1 << 22) || !first(&LINES, 24) {
        return;
    }
    let at = AT.get_or_init(|| {
        let v = std::env::var("SPU_IRQWAIT_LS").ok()?;
        let a = u32::from_str_radix(v.trim_start_matches("0x"), 16).ok()?;
        Some((a & LS_MASK & !15) as usize)
    });
    eprintln!("{}", irq_wait_line(c, n, *at));
}

fn irq_wait_line(c: &SpuCtx, n: u64, at: Option<usize>) -> String {
    let bytes = at.map_or_else(String::new, |a| {
        // SAFETY: a quadword inside the 256 KB local store.
        let q = unsafe { *c.ls.add(a).cast::<[u8; 16]>() };
        let words: Vec<String> = q
            .chunks(4)
            .map(|w| w.iter().map(|b| format!("{b:02X}")).collect())
            .collect();
        format!(" LS[{a:05X}]={}", words.join(" "))
    });
    format!(
        "[irq-wait] img={} pc=0x{:05X} dispatches={n} status=0x{:X} mask=0x{:X} list_stall_mask=0x{:X} list_stall_stat=0x{:X}{bytes}",
        c.image_id,
        c.pc & LS_MASK,
        c.event_status.load(Ordering::Relaxed),
        c.event_mask,
        c.parked.mask,
        c.parked.stat,
    )
}

/// The nesting of lifted calls that halts the SPU: a guest loop lifted as a call.
/// `SPU_HOST_DEPTH_MAX`, read by the first check: 0 until then.
#[unsafe(no_mangle)]
pub static g_spu_depth_guard_limit: AtomicU32 = AtomicU32::new(0);

#[inline]
unsafe fn guard_depth(ctx: *mut SpuCtx) {
    // SAFETY: this thread's context.
    unsafe {
        if (*ctx).host_depth >= g_spu_depth_guard_limit.load(Ordering::Relaxed) / 2 {
            spu_depth_guard(ctx);
        }
    }
}

/// Past half the limit: notes the site, so that the report names the loop and not one point of
/// it; at the limit, reports and halts.
///
/// # Safety
/// As [`spu_halt`].
#[cold]
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn spu_depth_guard(ctx: *mut SpuCtx) {
    const RING: usize = 24;
    thread_local! {
        static SITES: Cell<([u32; RING], usize)> = const { Cell::new(([0; RING], 0)) };
    }
    static MAX: OnceLock<u32> = OnceLock::new();
    static REPORTED: AtomicU32 = AtomicU32::new(0);
    let max = *MAX.get_or_init(|| {
        let n = std::env::var("SPU_HOST_DEPTH_MAX")
            .ok()
            .and_then(|v| number(&v))
            .unwrap_or(2000);
        g_spu_depth_guard_limit.store(n, Ordering::Relaxed);
        n
    });
    // SAFETY: the caller's.
    let c = unsafe { &*ctx };
    if c.host_depth < max / 2 {
        return;
    }
    let (mut sites, mut n) = SITES.get();
    sites[n % RING] = c.pc & LS_MASK;
    n += 1;
    SITES.set((sites, n));
    if c.host_depth < max {
        return;
    }
    if first(&REPORTED, 1) {
        let recent: String = (n.saturating_sub(RING)..n)
            .map(|k| format!(" {:05X}", sites[k % RING]))
            .collect();
        eprintln!(
            "[spu-depth] img={} pc=0x{:05X} lr=0x{:05X} host_depth={} -- lifted call recursion, halting the SPU\n[spu-depth] recent drain sites (oldest first):{recent}",
            c.image_id,
            c.pc & LS_MASK,
            c.gpr[0][0] & LS_MASK,
            c.host_depth
        );
    }
    // SAFETY: the caller's.
    unsafe { spu_halt(ctx) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::sync::atomic::AtomicI32;

    thread_local! {
        /// The lifted code: entry address and function.
        static CODE: RefCell<Vec<(u32, SpuFn)>> = const { RefCell::new(Vec::new()) };
        static LOG: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    }

    fn log(v: u32) {
        LOG.with_borrow_mut(|l| l.push(v));
    }

    fn code_at(addr: u32) -> Option<SpuFn> {
        CODE.with_borrow(|c| c.iter().find(|c| c.0 == addr).map(|c| c.1))
    }

    /// `br to`: queue the target and return.
    unsafe fn br(ctx: *mut SpuCtx, to: u32) {
        unsafe {
            (*ctx).pc = to;
            (*ctx).tramp_fn = Some(spu_indirect_branch);
        }
    }

    /// `brsl r0, to`, as the lifter brackets it.
    unsafe fn brsl(ctx: *mut SpuCtx, to: u32, ret: u32) {
        unsafe {
            (*ctx).gpr[0][0] = ret;
            (*ctx).pc = to;
            (*ctx).host_depth += 1;
            code_at(to).unwrap()(ctx);
            spu_drain_call_full(ctx, ret);
            (*ctx).host_depth -= 1;
        }
    }

    /// `bi r0` with a live host frame.
    unsafe fn ret(ctx: *mut SpuCtx) {
        unsafe { (*ctx).pc = (*ctx).gpr[0][0] };
    }

    fn run(code: &[(u32, SpuFn)], entry: SpuFn) -> (c_int, Vec<u32>, Box<SpuCtx>) {
        static IMAGE: AtomicI32 = AtomicI32::new(9000);
        let image = IMAGE.fetch_add(1, Ordering::Relaxed);
        code::register_all(image, code);
        CODE.set(code.to_vec());
        LOG.set(Vec::new());
        let mut ctx = unsafe { Box::<SpuCtx>::new_zeroed().assume_init() };
        super::super::lifted_thread::reset(&mut ctx, 0);
        ctx.image_id = image;
        ctx.gpr[1][0] = 0x3_0000;
        let r = unsafe { spu_run_with_halt(entry, &raw mut *ctx) };
        assert!(HALT.get().is_null());
        (r, LOG.take(), ctx)
    }

    unsafe extern "C-unwind" fn noop(_: *mut SpuCtx) {}

    #[test]
    fn transfers_run_in_turn_and_a_halt_ends_the_run_from_any_depth() {
        unsafe extern "C-unwind" fn a(c: *mut SpuCtx) {
            log(1);
            unsafe { br(c, 0x200) };
        }
        unsafe extern "C-unwind" fn b(c: *mut SpuCtx) {
            log(2);
            unsafe { brsl(c, 0x300, 0x204) };
            log(99);
        }
        unsafe extern "C-unwind" fn leaf(c: *mut SpuCtx) {
            log(3);
            unsafe { spu_halt(c) };
            log(99);
        }
        let (r, l, _) = run(&[(0x200, b), (0x300, leaf)], a);
        assert_eq!((r, l), (1, vec![1, 2, 3]));
        assert_eq!(run(&[], noop).0, 0);
    }

    #[test]
    fn a_nested_run_halts_alone() {
        unsafe extern "C-unwind" fn outer(c: *mut SpuCtx) {
            let mut inner = unsafe { Box::<SpuCtx>::new_zeroed().assume_init() };
            super::super::lifted_thread::reset(&mut inner, 1);
            log(unsafe { spu_run_with_halt(spu_halt_entry, &raw mut *inner) } as u32);
            drop(inner);
            log(7);
            unsafe { spu_halt(c) };
        }
        unsafe extern "C-unwind" fn spu_halt_entry(c: *mut SpuCtx) {
            unsafe { spu_halt(c) };
        }
        let (r, l, _) = run(&[], outer);
        assert_eq!((r, l), (1, vec![1, 7]));
    }

    /// A non-local return drops the callers and goes on at the pc with an empty stack, again and
    /// again.
    #[test]
    fn a_restart_goes_on_from_the_guests_state() {
        unsafe extern "C-unwind" fn a(c: *mut SpuCtx) {
            unsafe { brsl(c, 0x300, 0x104) };
            log(99);
        }
        unsafe extern "C-unwind" fn away(c: *mut SpuCtx) {
            unsafe {
                log((*c).host_depth);
                (*c).pc = 0x400;
                spu_restart_dispatch(c);
            }
        }
        unsafe extern "C-unwind" fn on(c: *mut SpuCtx) {
            unsafe {
                log(0x400 + (*c).host_depth);
                (*c).gpr[5][0] += 1;
                if (*c).gpr[5][0] < 3 {
                    brsl(c, 0x300, 0x404);
                }
            }
        }
        let (r, l, _) = run(&[(0x300, away), (0x400, on)], a);
        assert_eq!((r, l), (0, vec![1, 0x400, 1, 0x400, 1, 0x400]));
    }

    /// The return address deeper in the stack is other code passing through, not the return.
    #[test]
    fn a_return_needs_the_stack_pointer_back() {
        unsafe extern "C-unwind" fn a(c: *mut SpuCtx) {
            unsafe { brsl(c, 0x300, 0x104) };
            log(5);
        }
        unsafe extern "C-unwind" fn callee(c: *mut SpuCtx) {
            unsafe { br(c, 0x320) };
        }
        unsafe extern "C-unwind" fn deeper(c: *mut SpuCtx) {
            unsafe {
                (*c).gpr[1][0] -= 0x40;
                br(c, 0x104);
            }
        }
        unsafe extern "C-unwind" fn overlay(c: *mut SpuCtx) {
            log(4);
            unsafe {
                (*c).gpr[1][0] += 0x40;
                ret(c);
            }
        }
        let (r, l, _) = run(&[(0x300, callee), (0x320, deeper), (0x104, overlay)], a);
        assert_eq!((r, l), (0, vec![4, 5]));
    }

    /// An interrupt taken in a call's loop: the handler's iret comes from deeper down, either in
    /// its first function or after it has moved on as a transfer of the loop, and the
    /// interrupted code goes on with its registers.
    #[test]
    fn an_iret_resumes_the_loop_that_took_the_interrupt() {
        unsafe extern "C-unwind" fn a(c: *mut SpuCtx) {
            unsafe {
                // `bra 0x500` at LS 0.
                (&mut (*c).ls_store)[..4]
                    .copy_from_slice(&(0x060u32 << 23 | (0x500 >> 2) << 7).to_be_bytes());
                brsl(c, 0x300, 0x104);
            }
            log(9);
        }
        unsafe extern "C-unwind" fn callee(c: *mut SpuCtx) {
            unsafe {
                (*c).gpr[9][0] = 77;
                (*c).event_mask = 1;
                (*c).event_status.store(1, Ordering::Relaxed);
                (*c).int_enable = 1;
                br(c, 0x320);
            }
        }
        unsafe extern "C-unwind" fn handler(c: *mut SpuCtx) {
            unsafe {
                log(6);
                (*c).event_status.store(0, Ordering::Relaxed);
                (*c).gpr[9][0] = 0;
                if (*c).gpr[8][0] == 0 {
                    brsl(c, 0x600, 0x504);
                } else {
                    br(c, 0x520);
                }
            }
        }
        unsafe extern "C-unwind" fn second(c: *mut SpuCtx) {
            unsafe { brsl(c, 0x600, 0x524) };
            log(99);
        }
        unsafe extern "C-unwind" fn iret(c: *mut SpuCtx) {
            unsafe {
                (*c).int_enable = 1;
                br(c, (*c).srr0);
            }
        }
        unsafe extern "C-unwind" fn resumed(c: *mut SpuCtx) {
            unsafe {
                log((*c).gpr[9][0]);
                log((*c).host_depth);
                (*c).int_enable = 0;
                ret(c);
            }
        }
        unsafe extern "C-unwind" fn b(c: *mut SpuCtx) {
            unsafe {
                (*c).gpr[8][0] = 1;
                a(c);
            }
        }
        let code: [(u32, SpuFn); 5] = [
            (0x300, callee),
            (0x320, resumed),
            (0x500, handler),
            (0x520, second),
            (0x600, iret),
        ];
        for entry in [a as SpuFn, b] {
            let (r, l, c) = run(&code, entry);
            assert_eq!((r, l), (0, vec![6, 77, 1, 9]));
            assert!(c.irq_frame.is_null() && c.host_depth == 0);
        }
    }

    /// From `test_spu_irqwait_diag.c`: an SPU waiting for a stall notice that never arrives.
    #[test]
    fn the_interrupt_wait_report_names_what_is_missing() {
        let mut c = unsafe { Box::<SpuCtx>::new_zeroed().assume_init() };
        super::super::lifted_thread::reset(&mut c, 0);
        c.pc = 0x1234;
        c.event_mask = 2;
        c.parked.mask = 0x10;
        (c.ls_store[0x12A0], c.ls_store[0x12AF]) = (0xAB, 0xCD);
        let l = irq_wait_line(&c, 1 << 22, Some(0x12A0));
        for want in [
            "pc=0x01234",
            "status=0x0 mask=0x2",
            "list_stall_mask=0x10",
            "LS[012A0]=AB000000 00000000 00000000 000000CD",
        ] {
            assert!(l.contains(want), "{l}");
        }
    }

    #[test]
    fn numbers_are_decimal_or_hex() {
        assert_eq!(
            ["8", "0x8", "0", "x"].map(number),
            [Some(8), Some(8), Some(0), None]
        );
    }

    #[test]
    fn endless_lifted_recursion_halts() {
        unsafe extern "C-unwind" fn again(c: *mut SpuCtx) {
            unsafe { brsl(c, 0x100, 0x104) };
        }
        unsafe extern "C-unwind" fn first(c: *mut SpuCtx) {
            unsafe {
                (*c).host_depth = 1990; // as if nested so deep already
                again(c);
            }
        }
        unsafe extern "C-unwind" fn deeper(c: *mut SpuCtx) {
            unsafe {
                if (*c).host_depth > 2100 {
                    log(99);
                    return;
                }
                (*c).host_depth += 1;
                (*c).pc = 0x200;
                deeper(c);
                spu_drain_call_full(c, 0x200);
            }
        }
        let _ = first;
        let (r, ..) = run(&[(0x100, deeper)], again);
        assert_eq!(r, 1);
    }
}
