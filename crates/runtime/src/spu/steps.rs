//! What happens between two transfers of a run: the last addresses are kept, a job's branch to
//! LS 0 ends it, and the diagnostics that watch every step look.
//!
//! Ported from ps3recomp's `runtime/spu/spu_drain.c`, MIT, see CREDITS.md.

mod jobs;

use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

use super::code::branch;
use super::lockstep::{g_yz_lockstep_on, yz_lockstep_tick};
use super::ls::LS_SIZE;
use super::mfc::ctx::SpuCtx;
use super::run::{SpuFn, spu_halt};
use crate::spurs::first;

const LS_MASK: u32 = LS_SIZE as u32 - 1;
const KEPT: usize = 32;

/// The last addresses a thread's runs went through (`spu_context.recent`).
struct Recent {
    pc: [Cell<u32>; KEPT],
    /// How many there were.
    n: Cell<usize>,
}

impl Recent {
    #[inline]
    fn push(&self, pc: u32) {
        let n = self.n.get();
        self.pc[n % KEPT].set(pc);
        self.n.set(n.wrapping_add(1));
    }

    fn list(&self) -> Vec<u32> {
        let n = self.n.get();
        (n.saturating_sub(KEPT)..n)
            .map(|i| self.pc[i % KEPT].get())
            .collect()
    }
}

thread_local! {
    static RECENT: Recent = const {
        Recent { pc: [const { Cell::new(0) }; KEPT], n: Cell::new(0) }
    };
}

/// This thread's history, for `ctx.recent`: finding a thread-local is a call on some hosts, and
/// every step needs it.
pub(super) fn slot() -> *mut c_void {
    RECENT.with(|r| std::ptr::from_ref(r).cast_mut().cast())
}

/// The last addresses this thread's SPU program went through, oldest first.
#[must_use]
pub fn recent() -> Vec<u32> {
    RECENT.with(Recent::list)
}

/// `unsigned spu_recent_pcs(uint32_t* out, unsigned max)`: the newest `max` of [`recent`], for the
/// C tests; how many.
///
/// # Safety
/// `out` has room for `max` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_recent_pcs(out: *mut u32, max: u32) -> u32 {
    let r = recent();
    let newest = &r[r.len().saturating_sub(max as usize)..];
    // SAFETY: the caller's.
    unsafe { out.copy_from_nonoverlapping(newest.as_ptr(), newest.len()) };
    newest.len() as u32
}

/// Before `f` runs at `ctx.pc`.
///
/// # Safety
/// `ctx` is this thread's running context, and no frame up to its runner needs dropping.
#[inline]
pub(super) unsafe fn hop(ctx: *mut SpuCtx, f: SpuFn) {
    // SAFETY (whole function): the caller's; `recent` is this thread's history or null.
    unsafe {
        // -1 is not read yet, which the tick does.
        if g_yz_lockstep_on.load(Ordering::Relaxed) != 0 {
            yz_lockstep_tick(ctx);
        }
        let pc = (*ctx).pc & LS_MASK;
        match (*ctx).recent.cast::<Recent>().as_ref() {
            Some(r) => r.push(pc),
            None => RECENT.with(|r| r.push(pc)),
        }
        branch::check_stack_reset(ctx, f);
        if let Some(w) = watching() {
            w.step(&*ctx);
        }
        let entry = (*ctx).steps == 0;
        (*ctx).steps = (*ctx).steps.wrapping_add(1);
        // A job is loaded at LS 0 in place of its kernel, and goes there when it is done: to its
        // own entry. Most return through the address `spurs::job` gives them; these don't.
        if pc == 0 && !entry && (*ctx).policy_mode == 0 && (*ctx).image_id > 0 {
            job_done(ctx);
        }
    }
}

#[cold]
unsafe fn job_done(ctx: *mut SpuCtx) {
    // SAFETY: the caller's.
    unsafe {
        branch::note_job_end(&*ctx, "branched to LS 0");
        if watching().is_some_and(|w| w.exit == Some((*ctx).image_id)) {
            let way: String = recent().iter().map(|pc| format!(" {pc:05X}")).collect();
            eprintln!("[spu-exit] img={} last PCs:{way}", (*ctx).image_id);
        }
        spu_halt(ctx);
    }
}

/// The diagnostics that look at every step.
struct Watching {
    /// `SPU_JOB_STATS`: what the jobs of a job manager take.
    stats: bool,
    /// `SPU_EXITTRACE=<image>`: the way to where a job of it ended.
    exit: Option<c_int>,
    /// `SPU_STEPTRACE=<image>`: the first 40 steps with the argument registers, from
    /// `SPU_STEPTRACE_FROM=<hex>` on when that is set.
    trace: Option<c_int>,
    from: Option<u32>,
}

/// An image number: decimal, or hexadecimal after `0x`.
fn image(name: &str) -> Option<c_int> {
    let v = std::env::var(name).ok()?;
    v.strip_prefix("0x")
        .map_or_else(|| v.parse().ok(), |h| c_int::from_str_radix(h, 16).ok())
}

#[inline]
fn watching() -> Option<&'static Watching> {
    static W: OnceLock<Option<Watching>> = OnceLock::new();
    W.get_or_init(|| {
        let from = std::env::var("SPU_STEPTRACE_FROM").ok();
        let w = Watching {
            stats: std::env::var_os("SPU_JOB_STATS").is_some(),
            exit: image("SPU_EXITTRACE"),
            trace: image("SPU_STEPTRACE"),
            from: from.and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok()),
        };
        (w.stats || w.exit.is_some() || w.trace.is_some() || crate::timeline::on()).then_some(w)
    })
    .as_ref()
}

impl Watching {
    #[cold]
    fn step(&self, c: &SpuCtx) {
        let pc = c.pc & LS_MASK;
        jobs::step(c, pc, self.stats);
        if self.trace == Some(c.image_id) {
            self.show(c, pc);
        }
    }

    fn show(&self, c: &SpuCtx, pc: u32) {
        static LINES: AtomicU32 = AtomicU32::new(0);
        static REACHED: AtomicU32 = AtomicU32::new(0);
        if self.from == Some(pc) {
            REACHED.store(1, Ordering::Relaxed);
        }
        if (self.from.is_none() || REACHED.load(Ordering::Relaxed) != 0) && first(&LINES, 40) {
            eprintln!(
                "[step] pc=0x{pc:05X} r1=0x{:05X} r2=0x{:08X} r3=0x{:08X} r4=0x{:08X}",
                c.gpr[1][0], c.gpr[2][0], c.gpr[3][0], c.gpr[4][0]
            );
        }
    }
}

/// Whether lifted branches with a known target call it themselves (`SPU_DIRECT` in
/// `spu_context.h`) instead of going through the run's loop: -1 until read.
#[unsafe(no_mangle)]
pub static g_spu_direct: AtomicI32 = AtomicI32::new(-1);

/// Reads the environment once. `PS3_SPU_DIRECT=0` turns direct branches off, and so does what has
/// to see every step.
pub(super) fn direct_init() {
    const EVERY_STEP: [&str; 5] = [
        "SPU_LOCKSTEP",
        "SPU_EXITTRACE",
        "SPU_STEPTRACE",
        "SPU_JOB_STATS",
        "PS3_TIMELINE",
    ];
    if g_spu_direct.load(Ordering::Relaxed) >= 0 {
        return;
    }
    let off = if std::env::var("PS3_SPU_DIRECT").is_ok_and(|v| v == "0") {
        Some("PS3_SPU_DIRECT=0")
    } else {
        EVERY_STEP
            .into_iter()
            .find(|d| std::env::var(d).is_ok_and(|v| !v.is_empty() && v != "0"))
    };
    if let Some(why) = off {
        eprintln!("[spu] direct tail calls off ({why})");
    }
    g_spu_direct.store(off.is_none().into(), Ordering::Relaxed);
}

/// Puts the image back after a lifted call, so that one the callee switched to doesn't stay. A
/// workload's module that is resident at LS 0xA00 stays the image.
///
/// # Safety
/// `ctx` is this thread's running context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_img_restore(ctx: *mut SpuCtx, saved: i32) {
    // SAFETY: the caller's.
    unsafe {
        let module = (*ctx).module_img_a00;
        (*ctx).image_id = if module == 0 { saved } else { module };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_history_keeps_the_last_ones_oldest_first() {
        let r = Recent {
            pc: [const { Cell::new(0) }; KEPT],
            n: Cell::new(0),
        };
        assert!(r.list().is_empty());
        r.push(7);
        assert_eq!(r.list(), [7]);
        for i in 0..100 {
            r.push(i);
        }
        assert_eq!(r.list(), (68..100).collect::<Vec<_>>());
    }
}
