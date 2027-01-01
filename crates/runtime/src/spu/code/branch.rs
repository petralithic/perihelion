//! What an indirect branch does: runs the lifted function at its target, or answers what a real
//! console would have had there (the SPURS kernel, a job manager), or runs what is there now.

use std::ffi::c_int;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

use super::{LS_MASK, dump, lookup, register, resolve, store, stub, with_table};
use crate::spu::interp;
use crate::spu::ls::{LS_SIZE, Ls};
use crate::spu::mfc::ctx::SpuCtx;
use crate::spu::run::{
    STOPPED_BY_HALT, STOPPED_BY_STOP, SpuFn, spu_halt, spu_irq_regs_maybe_restore,
    spu_restart_dispatch, spu_run_armed,
};
use crate::spu::steps;
use crate::spurs::{env_on, first, guest, lock, task_syscall::spu_spurs_taskset_syscall};

/// The kernel services a policy module branches to, at the addresses `spurs::policy` gives it.
const EXIT_TO_KERNEL: u32 = 0x9C0;
const SELECT_WORKLOAD: u32 = 0x9D0;
/// The taskset policy module's system calls.
const TASK_SYSCALL: u32 = 0xA70;
/// The return address `spurs::job` starts a job with.
const JOB_RETURN: u32 = 0x3_FF00;
/// Tasks are loaded from here up; below are the SPURS kernel, the policy module and its context.
const TASKS: u32 = 0x3000;
/// Jobs and their stacks are below this, so that a branch above it to code nobody lifted is a
/// program gone astray.
const ASTRAY: u32 = 0x1_5000;

/// Image numbers the SPURS runtime and the ports agree on.
pub mod images {
    use std::ffi::c_int;
    /// The first job of the job-code buffer.
    pub const JOB: c_int = 1;
    /// A job manager's policy module, whose jobs are streamed to the address in its `CODE`.
    pub const JOB_MANAGER: c_int = 2;
    /// A task run without its policy module.
    pub const LONE_TASK: c_int = 22;
}
/// Where the job manager keeps the address of its job's code.
const CODE: u32 = 0x1320;
const JOB_CODE: std::ops::Range<u32> = 0x4000..0x3_E000;

/// Runs the lifted code at `ctx.pc`, or does what the branch there means.
///
/// # Safety
/// `ctx` is this thread's running context, and no frame up to its runner needs dropping.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn spu_indirect_branch(ctx: *mut SpuCtx) {
    // SAFETY: the caller's.
    unsafe {
        if let Some(f) = target(ctx) {
            f(ctx);
        }
    }
}

/// The function to run for a branch to `ctx.pc`; `None` when the branch is dealt with.
#[inline]
unsafe fn target(ctx: *mut SpuCtx) -> Option<SpuFn> {
    // SAFETY (whole function): this thread's context, reached by pointer around each call that
    // changes it.
    unsafe {
        // The hardware takes an address modulo the local store.
        (*ctx).pc &= LS_MASK;
        // With interrupts on at the address one interrupted, this is its handler's `iret`.
        if (*ctx).irq_saved != 0 {
            spu_irq_regs_maybe_restore(ctx);
        }
        let pc = (*ctx).pc;
        let policy = (*ctx).policy_mode != 0;
        if (policy && kernel_service(ctx)) || (pc == TASK_SYSCALL && answer_task(ctx)) {
            return None;
        }
        select_task(ctx);
        let f = resolve(ctx, pc);
        if pc == JOB_RETURN && !policy {
            note_job_end(&*ctx, "returned");
            spu_halt(ctx);
            return None;
        }
        match f {
            Some(f) => {
                check_stack_reset(ctx, f);
                Some(f)
            }
            None => not_lifted(ctx),
        }
    }
}

/// The two services a policy module calls its kernel for. True when it was one.
unsafe fn kernel_service(ctx: *mut SpuCtx) -> bool {
    static N: AtomicU32 = AtomicU32::new(0);
    let note = |what: &str, r3: u32| {
        if env_on("SPURS_PM_TRACE") && first(&N, 256) {
            eprintln!("[spurs-pm] {what} (r3=0x{r3:08X})");
        }
    };
    // SAFETY: the caller's.
    unsafe {
        let r3 = (*ctx).gpr[3][0];
        match (*ctx).pc {
            EXIT_TO_KERNEL => {
                note("exit to the kernel", r3);
                (*ctx).status = STOPPED_BY_STOP;
                spu_halt(ctx);
            }
            SELECT_WORKLOAD => {
                // Nothing else wants this SPU: workloads are handed to host threads, and none
                // has to give way.
                note("poll", r3);
                (*ctx).gpr[3] = [0; 4];
                // Selecting puts the instance's first line back in the kernel's context, which
                // jobs since may have written over.
                let instance = Ls::from_ptr((*ctx).ls).w(0x1C4);
                if instance != 0 {
                    let line = std::slice::from_raw_parts_mut((*ctx).ls.add(0x100), 0x80);
                    guest::read(instance, line);
                }
                (*ctx).pc = (*ctx).gpr[0][0] & LS_MASK;
            }
            _ => return false,
        }
        true
    }
}

/// A task's call into its policy module, answered here when that isn't loaded.
///
/// A task started on its own has only the context `spurs::task_run` made for it, which names
/// this address. A taskset's policy module is at the same address, and then the call is its.
unsafe fn answer_task(ctx: *mut SpuCtx) -> bool {
    // SAFETY: the caller's.
    unsafe {
        let ours = Ls::from_ptr((*ctx).ls).w(0x27C4) == TASK_SYSCALL;
        let c = &*ctx;
        let has = |image: c_int| lookup(TASK_SYSCALL, image).is_some();
        let loaded = || {
            has(c.image_id)
                || (c.resident_task != 0 && has(c.resident_task))
                || (c.resident_ovl != 0 && has(c.resident_ovl))
        };
        if c.image_id != images::LONE_TASK && !(ours && (c.policy_mode != 0 || !loaded())) {
            return false;
        }
        spu_spurs_taskset_syscall(ctx);
        (*ctx).pc = (*ctx).gpr[0][0] & LS_MASK;
    }
    true
}

/// Whether any taskset task is registered.
static TASKSETS: AtomicBool = AtomicBool::new(false);

pub(super) fn task_registered() {
    TASKSETS.store(true, Ordering::Release);
}

/// Keeps track of which taskset task the pc is in: they are all loaded at the same address.
///
/// The policy module says which ELF it loaded; without that, a task is known by its entry point.
unsafe fn select_task(ctx: *mut SpuCtx) {
    // SAFETY: the caller's.
    unsafe {
        let pc = (*ctx).pc;
        if pc < TASKS {
            (*ctx).resident_task = 0;
            return;
        }
        if !TASKSETS.load(Ordering::Acquire) {
            return;
        }
        let outside = (*ctx).resident_task == 0;
        let loaded = with_table(|t| t.tasks.loaded(store(ctx), (*ctx).resident_ovl));
        if let Some(task) = loaded {
            (*ctx).resident_task = task;
            if outside && (*ctx).host_depth != 0 && spu_run_armed() != 0 && (*ctx).policy_mode == 0
            {
                // The policy module put a task's registers back and went on where it was. The
                // host's frames are the module's, or an earlier task's: none is this one's caller.
                spu_restart_dispatch(ctx);
            }
        } else if outside && let Some(task) = with_table(|t| t.tasks.entered(pc)) {
            (*ctx).resident_task = task;
        }
    }
}

/// A branch to where no lifted code is.
#[cold]
unsafe fn not_lifted(ctx: *mut SpuCtx) -> Option<SpuFn> {
    // SAFETY (whole function): as `target`.
    unsafe {
        let pc = (*ctx).pc;
        let image = (*ctx).image_id;
        let policy = (*ctx).policy_mode != 0;
        let lr = (*ctx).gpr[0][0] & LS_MASK;
        let ls = Ls::from_ptr((*ctx).ls);
        let word = ls.w(pc);
        // A program ends in a `stop` it builds on its stack, with its status in it.
        if word >> 21 == 0 {
            if word == 0 && stub::skip_empty_call(ctx, pc) {
                return None;
            }
            (*ctx).stop_code = word & 0x3FFF;
            static N: AtomicU32 = AtomicU32::new(0);
            if first(&N, 8) {
                eprintln!(
                    "[spu] img={image} stop 0x{:04X} at LS 0x{pc:05X}",
                    word & 0x3FFF
                );
            }
            spu_halt(ctx);
            return None;
        }
        if !policy && pc >= ASTRAY {
            if env_on("SPU_INTERP_UNLIFTED") {
                interp::run(ctx, pc, None);
            } else {
                report_astray(ctx);
                spu_halt(ctx);
            }
            return None;
        }
        if image == images::JOB_MANAGER {
            if let Some(f) = job_code(ctx) {
                check_stack_reset(ctx, f);
                return Some(f);
            }
            // A job goes to LS 0 when it is done, where its own kernel would be. Here that is the
            // module's interrupt handler, and the module that called it waits at the link.
            if policy && pc == 0 && (0xA00..0x3700).contains(&lr) {
                (*ctx).pc = lr;
                return target(ctx);
            }
        }
        // The same for a job started on its own: at LS 0 is its own entry.
        if !policy && pc == 0 && image > 0 {
            note_job_end(&*ctx, "branched to LS 0");
            spu_halt(ctx);
            return None;
        }
        if !stub::run(ctx) {
            report_lost(ctx);
            (*ctx).status = STOPPED_BY_HALT;
        }
        None
    }
}

/// The function at the pc of the job a job manager streamed in: the module its header names, or
/// the job that is always there.
unsafe fn job_code(ctx: *mut SpuCtx) -> Option<SpuFn> {
    // SAFETY: the caller's.
    unsafe {
        let pc = (*ctx).pc;
        if !JOB_CODE.contains(&pc) {
            return None;
        }
        let ls = store(ctx);
        let code = Ls::from_ptr((*ctx).ls).w(CODE) as usize;
        let named = ls
            .get(code..)
            .and_then(<[u8]>::first_chunk)
            .and_then(|head| with_table(|t| t.sources.signed(*head)));
        if let Some(image) = named {
            (*ctx).resident_ovl = image;
            if let Some(f) = lookup(pc, image) {
                return Some(f);
            }
        }
        ((*ctx).policy_mode != 0)
            .then(|| lookup(pc, images::JOB))
            .flatten()
    }
}

pub fn note_job_end(c: &SpuCtx, how: &str) {
    static N: AtomicU32 = AtomicU32::new(0);
    if first(&N, 8) {
        eprintln!("[spurs-job] img={} {how}: done", c.image_id);
    }
}

/// Eight instructions at `at`.
unsafe fn words(ctx: *const SpuCtx, at: u32) -> String {
    // SAFETY: a live context; `w` stays inside the local store.
    let ls = unsafe { Ls::from_ptr((*ctx).ls) };
    (0..8)
        .map(|i| at + 4 * i)
        .take_while(|a| *a < LS_SIZE as u32)
        .map(|a| format!(" {:08X}", ls.w(a)))
        .collect()
}

/// Once per address: the way there, and whether code is there.
unsafe fn report_astray(ctx: *const SpuCtx) {
    static SEEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    // SAFETY: a live context.
    unsafe {
        let (pc, lr) = ((*ctx).pc, (*ctx).gpr[0][0] & LS_MASK);
        let mut seen = lock(&SEEN);
        if seen.len() < 16 && !seen.contains(&pc) {
            seen.push(pc);
            let way: String = steps::recent()
                .iter()
                .map(|p| format!(" {p:05X}"))
                .collect();
            eprintln!(
                "[spu] img={} branched to LS 0x{pc:05X}, where nothing is lifted (lr=0x{lr:05X}): the program ends\n      LS[0x{pc:05X}]:{}\n      LS[0x{lr:05X}]:{}\n      the way there:{way}",
                (*ctx).image_id,
                words(ctx, pc),
                words(ctx, lr),
            );
        }
    }
}

/// A branch nothing could run. At most 12 lines per image, so that one can't hide the others',
/// and the registers for the first two.
unsafe fn report_lost(ctx: *const SpuCtx) {
    static LINES: Mutex<Vec<(c_int, u32)>> = Mutex::new(Vec::new());
    static REGISTERS: AtomicU32 = AtomicU32::new(0);
    // SAFETY: a live context.
    unsafe {
        let c = &*ctx;
        let mut lines = lock(&LINES);
        let n = match lines.iter_mut().find(|l| l.0 == c.image_id) {
            Some(l) => &mut l.1,
            None => &mut lines.push_mut((c.image_id, 0)).1,
        };
        *n += 1;
        if *n > 12 {
            return;
        }
        drop(lines);
        eprintln!(
            "[SPU] BRANCH-TO-0 unresolved pc=0x{:05X} image={} lr=0x{:05X}:{}",
            c.pc,
            c.image_id,
            c.gpr[0][0] & LS_MASK,
            words(ctx, c.pc)
        );
        dump::miss(store(ctx), c.pc);
        if first(&REGISTERS, 2) {
            let regs: String = c
                .gpr
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    let end = if i % 2 == 1 { "\n" } else { "" };
                    format!(
                        " r{i:<3}={:08X} {:08X} {:08X} {:08X}{end}",
                        r[0], r[1], r[2], r[3]
                    )
                })
                .collect();
            eprint!("{regs}");
        }
    }
}

// Entries that switch the guest's stack.

/// How many are registered. `spu_context.h` reads it before calling into here.
#[unsafe(no_mangle)]
pub static g_spu_stack_reset_count: AtomicU32 = AtomicU32::new(0);

/// Nonzero at `(entry >> 2) & 1023` of each, so that `SPU_DIRECT` (`spu_context.h`) can tell with
/// one load that a branch needs the check. Two entries may share one, which costs a detour.
#[unsafe(no_mangle)]
pub static g_spu_stack_reset_hint: [AtomicU8; 1024] = [const { AtomicU8::new(0) }; 1024];

/// `entry` of `image` never returns to its callers: it starts on another stack.
pub(super) fn register_stack_reset(entry: u32, image: c_int) {
    let entry = entry & LS_MASK;
    register(|b| b.stack_resets.push((entry, image)));
    // After the table: whoever sees the hint or the count finds the entry.
    g_spu_stack_reset_hint[(entry >> 2) as usize & 1023].store(1, Ordering::Release);
    g_spu_stack_reset_count.fetch_add(1, Ordering::Release);
}

/// Before `f` runs at `ctx.pc`: when that is an entry that switches stacks, drops the host's
/// calls, which can't be returned to, and starts it again without them. It compares the function
/// too, since other programs have code at the same address.
///
/// # Safety
/// As [`spu_indirect_branch`].
#[inline]
pub unsafe fn check_stack_reset(ctx: *mut SpuCtx, f: SpuFn) {
    // SAFETY: the caller's.
    unsafe {
        if g_spu_stack_reset_count.load(Ordering::Acquire) != 0
            && (*ctx).host_depth != 0
            && (*ctx).policy_mode == 0
            && g_spu_stack_reset_hint[((*ctx).pc >> 2) as usize & 1023].load(Ordering::Acquire) != 0
        {
            reset_stack(ctx, f);
        }
    }
}

#[cold]
unsafe fn reset_stack(ctx: *mut SpuCtx, f: SpuFn) {
    // SAFETY: the caller's.
    unsafe {
        let pc = (*ctx).pc;
        let resets = with_table(|t| {
            t.stack_resets.iter().any(|&(entry, image)| {
                entry == pc
                    && t.lookup(pc, image)
                        .is_some_and(|g| std::ptr::fn_addr_eq(f, g))
            })
        });
        if resets && spu_run_armed() != 0 {
            spu_restart_dispatch(ctx);
        }
    }
}
