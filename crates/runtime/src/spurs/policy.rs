//! Runs a workload's policy module on a virtual SPU.
//!
//! The SPURS kernel dispatches a workload by loading its policy module, raw SPU code, at local
//! store 0xA00 and entering it as `cellSpursModuleEntry(context, data)`. The module then stays on
//! its SPU: what it leaves in local store (a job manager's queue and its staged jobs) is there when
//! the kernel comes back to it. So each workload keeps one [`Lane`] per virtual SPU, made on its
//! first run and started over only when the module or the workload's data changes.
//!
//! The module calls the kernel through two addresses below its base ([`EXIT`] and [`SELECT`]),
//! which the dispatcher (`spu_indirect_branch`) answers.
//!
//! Ported from ps3recomp's `runtime/spu/spurs_policy.c`, MIT, see CREDITS.md.

use std::ffi::c_int;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use super::sys::{self, Entry};
use super::{guest, instance};
use crate::spu::channel::Channel;
use crate::spu::ls::LS_SIZE;
use crate::spu::mfc::ctx::SpuCtx;
use crate::spu::{code, lifted_thread, steps};

/// Where the kernel loads a policy module in local store.
const BASE: usize = 0xA00;
/// `exitToKernelAddr` (`SPURS_PM_EXIT_TO_KERNEL_LS`): a run ends here.
const EXIT: u32 = 0x9C0;
/// `selectWorkloadAddr` (`SPURS_PM_SELECT_WORKLOAD_LS`): the module's poll.
const SELECT: u32 = 0x9D0;
/// The `SpursKernelContext`, whose first 128 bytes are the kernel's `tempArea`.
const KERNEL: usize = 0x100;
/// The stack a module starts with; modules load their own.
const STACK: u32 = 0x3_FFB0;
/// A `CellSpurs2` has 32 workloads.
const WORKLOADS: u32 = 32;
const LANES: u32 = 6;
/// Sibling SPUs' local stores in the address space, 1 MiB apart.
const WINDOW: u32 = 0xF000_0000;

/// A policy module and what it was given.
#[derive(Clone, Copy, Debug)]
pub struct Module {
    pub entry: Entry,
    pub image_id: c_int,
    /// The module in guest memory.
    pub ea: u32,
    pub size: u32,
    /// The workload's 64-bit argument, a job list's address for a job manager.
    pub data: u64,
}

impl Module {
    /// Whether a run of `self` goes on from one of `last`. The image says which entry it is.
    fn continues(&self, last: &Self) -> bool {
        (self.image_id, self.ea, self.size, self.data)
            == (last.image_id, last.ea, last.size, last.data)
    }
}

/// Which virtual SPU of which workload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct At {
    pub spurs: u32,
    pub wid: u32,
    pub lane: u32,
}

/// One workload's place on one virtual SPU.
struct Lane {
    at: At,
    ctx: Context,
    /// What the context was last set up for. Held through a run, so one thread runs a lane.
    resident: Mutex<Option<Module>>,
}

/// A lane's own SPU context, at one address for the lane's life.
struct Context(*mut SpuCtx);

// SAFETY: the pointer owns its context. Only the thread that holds the lane's `resident` runs or
// resets it; others reach just its local store, by raw pointer, as sibling SPUs do.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

impl Context {
    fn new() -> Self {
        // SAFETY: every field of the mirror is valid as zeroes.
        let mut c = unsafe { Box::<SpuCtx>::new_zeroed().assume_init() };
        c.ls = c.ls_store.as_mut_ptr();
        Self(Box::into_raw(c))
    }

    /// Takes the context off the coherence lists and frees its DMA state.
    fn retire(&self) {
        sys::retire_context(self.0);
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        self.retire();
        // SAFETY: made by `Box::into_raw`, and nothing holds the lane any more.
        drop(unsafe { Box::from_raw(self.0) });
    }
}

static DIRECTORY: RwLock<Vec<Arc<Lane>>> = RwLock::new(Vec::new());

fn read() -> RwLockReadGuard<'static, Vec<Arc<Lane>>> {
    DIRECTORY.read().unwrap_or_else(PoisonError::into_inner)
}

fn write() -> RwLockWriteGuard<'static, Vec<Arc<Lane>>> {
    DIRECTORY.write().unwrap_or_else(PoisonError::into_inner)
}

impl Lane {
    /// The lane at `at`, made when it has none.
    fn find(at: At) -> Arc<Self> {
        let known = |all: &[Arc<Self>]| all.iter().find(|l| l.at == at).cloned();
        if let Some(l) = known(&read()) {
            return l;
        }
        let mut all = write();
        known(&all).unwrap_or_else(|| {
            let l = Arc::new(Self {
                at,
                ctx: Context::new(),
                resident: Mutex::new(None),
            });
            all.push(l.clone());
            l
        })
    }

    fn hold(&self) -> MutexGuard<'_, Option<Module>> {
        self.resident.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether anyone but the directory has the lane. Only [`Lane::find`] hands lanes out, so
    /// under the directory's write lock a `false` stays true.
    fn in_use(self: &Arc<Self>) -> bool {
        Arc::strong_count(self) > 1
    }
}

/// Runs a workload's policy module on the calling thread until it returns to the kernel. False
/// when it could not run, or stopped anywhere else.
pub fn run(m: &Module, at: At) -> bool {
    if m.size == 0 || m.size as usize > LS_SIZE - BASE || at.wid >= WORKLOADS || at.lane >= LANES {
        return false;
    }
    let lane = Lane::find(at);
    let mut resident = lane.hold();
    // SAFETY: `resident` is held, so this thread alone runs the context, which outlives `lane`.
    // The reference ends before the program runs.
    set_up(unsafe { &mut *lane.ctx.0 }, m, at, *resident, || {
        lane.ctx.retire();
    });
    *resident = Some(*m);

    let trace = trace(m, at);
    let halted = sys::run_until_halt(m.entry, lane.ctx.0);
    // SAFETY: as above; the program has stopped.
    let ctx = unsafe { &*lane.ctx.0 };
    let returned = ctx.pc & (LS_SIZE as u32 - 1) == EXIT;
    if !returned {
        report_end(ctx, at, halted);
    }
    if trace {
        eprintln!(
            "[spurs-pm] END wid={} status=0x{:X} pc=0x{:05X}",
            at.wid, ctx.status, ctx.pc
        );
    }
    returned
}

/// Readies `ctx` for a dispatch of `m`: the local store stays as the last run left it when that
/// was of the same module and data, and everything starts over (after `retire`) when not. A game
/// gives a workload another job list once one is done, and the queue the module had cached would
/// be the old one's.
fn set_up(ctx: &mut SpuCtx, m: &Module, at: At, last: Option<Module>, retire: impl FnOnce()) {
    if !last.is_some_and(|l| m.continues(&l)) {
        if let Some(old) = last {
            retire();
            static LOGS: AtomicU32 = AtomicU32::new(0);
            if LOGS.fetch_add(1, Ordering::Relaxed) < 8 {
                eprintln!(
                    "[spurs-pm] wid={} spu={} workload changed, data 0x{:X} -> 0x{:X}: fresh context",
                    at.wid, at.lane, old.data, m.data
                );
            }
        }
        lifted_thread::reset(ctx, 0);
        guest::read(m.ea, &mut ctx.ls_store[BASE..][..m.size as usize]);
        code::seal(m.image_id, &ctx.ls_store, BASE as u32..BASE as u32 + m.size);
    }
    ctx.image_id = m.image_id;
    ctx.policy_mode = 1;
    fill_kernel_context(&mut ctx.ls_store, at);

    // `cellSpursModuleEntry(uintptr_t context, uint64_t data)` and the poll status.
    ctx.gpr[0][0] = EXIT;
    ctx.gpr[1][0] = STACK;
    ctx.gpr[3][0] = KERNEL as u32;
    // The high word of a job manager's argument is an audit buffer: data in both words would have
    // it write there.
    ctx.gpr[4] = [(m.data >> 32) as u32, m.data as u32, 0, 0];
    ctx.gpr[5][0] = 0;

    // The signal registers the title wrote for this SPU. Titles give SPU `i` the value `i` in the
    // first, so that is what it holds until they do.
    for (n, ch) in ctx.ch_sig_notify.iter_mut().enumerate() {
        let given = instance::snr(at.spurs, at.lane, n as u32);
        if let Some(v) = given.or_else(|| (n == 0).then_some(at.lane)) {
            // SAFETY: a channel of a live context.
            unsafe {
                if Channel::len(ch) == 0 {
                    Channel::set(ch, |_| v);
                }
            }
        }
    }
}

/// The `SpursKernelContext` a module and its jobs read.
fn fill_kernel_context(ls: &mut [u8; LS_SIZE], at: At) {
    // The kernel copies the instance's first line here when it selects a workload. Jobs read it
    // for the instance's flags (God of War: Ascension's, whether it has 32 workloads).
    if at.spurs != 0 {
        guest::read(at.spurs, &mut ls[KERNEL..KERNEL + 0x80]);
    }
    let words: [(usize, u32); 10] = [
        (0x1C0, 0), // the instance, 64 bits
        (0x1C4, at.spurs),
        (0x1C8, at.lane), // spuNum
        (0x1CC, 8),       // dmaTagId
        (0x1D0, 0),       // wklCurrentAddr, 64 bits
        (0x1D4, BASE as u32),
        (0x1D8, at.wid), // wklCurrentUniqueId
        (0x1DC, at.wid), // wklCurrentId
        (0x1E0, EXIT),
        (0x1E4, SELECT),
    ];
    for (to, v) in words {
        ls[to..to + 4].copy_from_slice(&v.to_be_bytes());
    }
}

/// `SPURS_PM_TRACE`: says that a run starts, for the first 64 and one in 4,096 after.
fn trace(m: &Module, at: At) -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("SPURS_PM_TRACE").is_some());
    static RUNS: AtomicU32 = AtomicU32::new(0);
    if !*ON {
        return false;
    }
    let n = RUNS.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    let said = n <= 64 || n.is_multiple_of(4096);
    if said {
        eprintln!(
            "[spurs-pm] RUN#{n} wid={} spu={} data=0x{:X} spurs=0x{:08X} image={} size={}",
            at.wid, at.lane, m.data, at.spurs, m.image_id, m.size
        );
    }
    said
}

/// A run should only end by going back to the kernel: any other end strands the jobs it had
/// claimed, and the game waits for them for ever.
#[cold]
fn report_end(ctx: &SpuCtx, at: At, halted: c_int) {
    static LOGS: AtomicU32 = AtomicU32::new(0);
    if LOGS.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    let recent: String = steps::recent()
        .iter()
        .map(|pc| format!(" {pc:05X}"))
        .collect();
    eprintln!(
        "[pm-end] wid {} lane {} halted={halted} status=0x{:X} pc=0x{:05X} lr=0x{:05X} \
         r3=0x{:08X} recent:{recent}",
        at.wid,
        at.lane,
        ctx.status,
        ctx.pc,
        ctx.gpr[0][0] & (LS_SIZE as u32 - 1),
        ctx.gpr[3][0]
    );
}

/// Forgets a workload, so that the next one with its number starts afresh whatever its module and
/// data. False, with nothing forgotten, while one of its lanes runs.
pub fn release_workload(spurs: u32, wid: u32) -> bool {
    if wid >= WORKLOADS {
        return false;
    }
    let ours = |l: &Arc<Lane>| l.at.spurs == spurs && l.at.wid == wid;
    let mut all = write();
    if all.iter().any(|l| ours(l) && l.in_use()) {
        return false;
    }
    let gone: Vec<_> = all.extract_if(.., |l| ours(l)).collect();
    drop(all);
    drop(gone);
    true
}

/// Forgets an instance, after the last of its lanes stops. Its scheduler has let its workers go,
/// so no new run can start.
pub fn release_instance(spurs: u32) {
    let ours = |l: &Arc<Lane>| l.at.spurs == spurs;
    loop {
        let mut all = write();
        // All at once: a lane that still runs may be reading its siblings.
        let Some(busy) = all.iter().find(|l| ours(l) && l.in_use()).cloned() else {
            let gone: Vec<_> = all.extract_if(.., |l| ours(l)).collect();
            drop(all);
            drop(gone);
            return;
        };
        drop(all);
        drop(busy.hold());
        drop(busy);
        std::thread::yield_now();
    }
}

/// The local store byte that `ea` means to the SPU running `ctx`, when it is in the window where an
/// SPU sees its group's local stores: sibling `n`'s is at `0xF0000000 + n * 0x100000`. A Crack in
/// Time's collision jobs pass their work on this way. The siblings are the workload's other lanes.
pub fn sibling_ls(ctx: *const SpuCtx, ea: u32) -> Option<*mut u8> {
    let off = ea.checked_sub(WINDOW)?;
    let (n, lsa) = (off >> 20, off as usize & 0xF_FFFF);
    if n >= LANES || lsa >= LS_SIZE {
        return None;
    }
    let all = read();
    let at = all.iter().find(|l| std::ptr::eq(l.ctx.0, ctx))?.at;
    let to = all.iter().find(|l| l.at == At { lane: n, ..at })?;
    // SAFETY: the lane is in the directory, so its context is live; `lsa` is inside its store. The
    // caller runs a lane of this workload, which keeps the workload's lanes until it stops.
    Some(unsafe { (&raw mut (*to.ctx.0).ls_store).cast::<u8>().add(lsa) })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A module that notes its visits in local store and goes back to the kernel.
    unsafe extern "C-unwind" fn counts(c: *mut SpuCtx) {
        // SAFETY: the runner's context, on its thread.
        let c = unsafe { &mut *c };
        c.ls_store[0x3000] += 1;
        c.pc = EXIT;
    }

    /// One that stops somewhere else.
    unsafe extern "C-unwind" fn strays(c: *mut SpuCtx) {
        // SAFETY: as `counts`.
        unsafe { (*c).pc = 0x1234 };
    }

    const fn module(entry: Entry, data: u64) -> Module {
        Module {
            entry,
            image_id: 7,
            ea: 0x8000,
            size: 16,
            data,
        }
    }

    const fn at(spurs: u32, wid: u32, lane: u32) -> At {
        At { spurs, wid, lane }
    }

    fn ls(a: At) -> Vec<u8> {
        let l = Lane::find(a);
        // SAFETY: nothing runs in the lane.
        unsafe { (*l.ctx.0).ls_store.to_vec() }
    }

    fn word(ls: &[u8], to: usize) -> u32 {
        u32::from_be_bytes(ls[to..to + 4].try_into().unwrap())
    }

    #[test]
    fn a_module_finds_what_it_left_until_its_work_changes() {
        let a = at(0x1_0000, 3, 2);
        guest::write(0x8000, &[0xAB; 16]);
        guest::write(a.spurs, &[0x5A; 0x80]);
        let m = module(counts, 0x1_2345_6780);
        assert!(run(&m, a) && run(&m, a));
        let s = ls(a);
        assert_eq!(s[0x3000], 2);
        assert_eq!(s[BASE..BASE + 16], [0xAB; 16]);
        assert_eq!(s[KERNEL..KERNEL + 0x80], [0x5A; 0x80]);
        let kernel = [0x1C4, 0x1C8, 0x1D4, 0x1DC, 0x1E0, 0x1E4].map(|o| word(&s, o));
        assert_eq!(kernel, [a.spurs, 2, 0xA00, 3, EXIT, SELECT]);
        {
            let l = Lane::find(a);
            // SAFETY: nothing runs in the lane.
            let c = unsafe { &mut *l.ctx.0 };
            assert_eq!(c.gpr[4], [1, 0x2345_6780, 0, 0]);
            assert_eq!(
                (c.gpr[0][0], c.gpr[1][0], c.gpr[3][0]),
                (EXIT, STACK, 0x100)
            );
            // SAFETY: a channel of a live context.
            let sig = [0, 1].map(|n| unsafe { Channel::take_all(&raw mut c.ch_sig_notify[n]) });
            assert_eq!(sig, [vec![2], vec![]]);
        }

        // Another job list: the module starts over.
        assert!(run(&module(counts, 0x9000), a));
        assert_eq!(ls(a)[0x3000], 1);
        release_instance(a.spurs);
    }

    #[test]
    fn a_run_that_strays_says_so() {
        let a = at(0x2_0000, 1, 0);
        assert!(!run(&module(strays, 0), a));
        assert!(!run(&module(counts, 0), at(0x2_0000, 32, 0)));
        assert!(!run(&module(counts, 0), at(0x2_0000, 0, 6)));
        let long = Module {
            size: LS_SIZE as u32,
            ..module(counts, 0)
        };
        assert!(!run(&long, a));
        release_instance(a.spurs);
    }

    #[test]
    fn five_instances_run_at_once() {
        for i in 1..=5 {
            assert!(run(&module(counts, 0), at(0x3_0000 + i * 0x1000, 0, 0)));
        }
        for i in 1..=5 {
            release_instance(0x3_0000 + i * 0x1000);
        }
    }

    #[test]
    fn a_window_reaches_the_same_workloads_lanes_only() {
        let (a, b) = (at(0x4_0000, 5, 0), at(0x4_0000, 5, 3));
        for l in [a, b, at(0x4_0000, 6, 4), at(0x5_0000, 5, 1)] {
            assert!(run(&module(counts, 0), l));
        }
        let (la, lb) = (Lane::find(a), Lane::find(b));
        // SAFETY: the lane is live.
        let want = unsafe { (&raw mut (*lb.ctx.0).ls_store).cast::<u8>().add(0x7700) };
        assert_eq!(sibling_ls(la.ctx.0, 0xF030_7700), Some(want));
        // Lanes of another workload and another instance, a lane that never ran, one past the
        // last, the registers behind a local store, and memory.
        for ea in [
            0xF040_0000,
            0xF010_0000,
            0xF020_0000,
            0xF060_0000,
            0xF034_0000,
            0x1000,
        ] {
            assert_eq!(sibling_ls(la.ctx.0, ea), None, "{ea:X}");
        }
        assert_eq!(sibling_ls(std::ptr::null(), 0xF030_7700), None);
        drop((la, lb));
        release_instance(0x4_0000);
        release_instance(0x5_0000);
    }

    #[test]
    fn a_workload_goes_only_when_it_is_still() {
        let a = at(0x6_0000, 2, 1);
        let m = module(counts, 0x10);
        assert!(run(&m, a));
        let held = Lane::find(a);
        assert!(!release_workload(a.spurs, a.wid));
        assert_eq!(ls(a)[0x3000], 1);
        drop(held);
        assert!(release_workload(a.spurs, a.wid));
        // The same module and data, and still a new one.
        assert!(run(&m, a));
        assert_eq!(ls(a)[0x3000], 1);
        release_instance(a.spurs);
    }

    static STAGE: AtomicU32 = AtomicU32::new(0);

    /// One that is still at it when its workload's release has been refused.
    unsafe extern "C-unwind" fn dawdles(c: *mut SpuCtx) {
        STAGE.store(1, Ordering::SeqCst);
        while STAGE.load(Ordering::SeqCst) == 1 {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
        STAGE.store(3, Ordering::SeqCst);
        // SAFETY: as `counts`.
        unsafe { (*c).pc = EXIT };
    }

    #[test]
    fn an_instance_waits_for_its_lanes() {
        let a = at(0x7_0000, 0, 0);
        std::thread::scope(|s| {
            s.spawn(|| assert!(run(&module(dawdles, 0), a)));
            while STAGE.load(Ordering::SeqCst) == 0 {
                std::thread::yield_now();
            }
            let released = release_workload(a.spurs, a.wid);
            // Before the check: it would wait for good if that failed.
            STAGE.store(2, Ordering::SeqCst);
            assert!(!released);
            release_instance(a.spurs);
            assert_eq!(STAGE.load(Ordering::SeqCst), 3);
        });
        assert!(!read().iter().any(|l| l.at == a));
    }
}
