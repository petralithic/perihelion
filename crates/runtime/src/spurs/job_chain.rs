//! SPURS job chains: the host-side registry and the walker of a chain's command stream.
//!
//! Ported from ps3recomp's `libs/spurs/cellSpurs.c` (`s_jobchains`, `jc_register`, `jc_execute`,
//! `jc_thread`, `jc_start` and the Shutdown and Join halves), MIT, see CREDITS.md, with upstream
//! #784: a chain keeps its program counter between walks, and a Run carries on from it.
//!
//! That is how a title appends work to a running chain: it pads each new command list with END,
//! links it in by overwriting the END the chain stopped on with a NEXT to it, and Runs the chain
//! again. Starting each walk at the entry re-ran every job ever queued (2, 4, 6 ... 284 jobs a
//! walk) until a walk outlasted a frame, and then the Run for the next list was coalesced into a
//! walk that had already read its END, the list never ran, and the title waited for its results
//! forever. A Run that finds the chain being walked is now taken up by that walk, not dropped.
//!
//! [`super::jobs`] supplies what touches the rest of the SPURS emulation: running a job, waiting
//! on a guard, signalling completion, and the walker thread itself.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

/// Chains the registry holds (the C table's size).
pub const MAX_CHAINS: usize = 32;
/// Commands a walk may read without running a job before it gives the chain up as malformed.
/// Idle steps, not total: a chain is often a service loop meant to run for good.
const IDLE_LIMIT: u32 = 4096;

/// What a walk needs from the rest of the emulation.
pub trait Host {
    /// The big-endian command word at guest address `ea`, as a host integer.
    fn read64(&mut self, ea: u32) -> u64;
    /// Runs the job whose descriptor is at `job_ea`, the `idx`th of this walk.
    fn run_job(&mut self, jc_ea: u32, job_ea: u32, idx: i32, size_desc: u32);
    /// True once the guard at `g_ea` is open; false leaves the chain parked on it.
    fn guard_wait(&mut self, g_ea: u32) -> bool;
    /// Tells the title job `idx` is done (-1: the walk is over).
    fn signal_done(&mut self, jc_ea: u32, idx: i32);
}

/// One registered chain. `jc_ea` 0 marks a free entry.
struct Chain {
    jc_ea: AtomicU32,
    entry_ea: AtomicU32,
    /// Descriptor size (high half) and max grab (low half).
    size_grab: AtomicU32,
    run_count: AtomicI32,
    /// True while a host thread walks the chain.
    running: AtomicBool,
    /// Where the chain stands between walks. Written only by the walker that holds `running`
    /// (and by register, before any walker), read by the next walker after it takes
    /// `running` with Acquire.
    pc: AtomicU32,
    ret_pc: AtomicU32,
    /// The END/RET/ABORT word the last walk stopped on, and whether it is still at `pc`.
    halt_cmd: AtomicU64,
    halted: AtomicBool,
    /// A Run or Kick that no walk has taken up yet.
    kicked: AtomicBool,
    /// Join or Shutdown: the next walk starts at the entry.
    from_entry: AtomicBool,
    /// SPUs the priority table lets run the chain, one bit each (0: no table).
    spu_mask: AtomicU32,
}

impl Chain {
    const fn new() -> Self {
        Self {
            jc_ea: AtomicU32::new(0),
            entry_ea: AtomicU32::new(0),
            size_grab: AtomicU32::new(0),
            run_count: AtomicI32::new(0),
            running: AtomicBool::new(false),
            pc: AtomicU32::new(0),
            ret_pc: AtomicU32::new(0),
            halt_cmd: AtomicU64::new(0),
            halted: AtomicBool::new(false),
            kicked: AtomicBool::new(false),
            from_entry: AtomicBool::new(false),
            spu_mask: AtomicU32::new(0),
        }
    }

    /// Where a walk stopped. `halted`: on an END/RET/ABORT word (`cmd`), which the next walk
    /// reads again; otherwise parked on a closed guard or an idle stretch.
    fn stop(&self, pc: u32, ret_pc: u32, halted: bool, cmd: u64) {
        self.pc.store(pc, Ordering::Relaxed);
        self.ret_pc.store(ret_pc, Ordering::Relaxed);
        self.halted.store(halted, Ordering::Relaxed);
        self.halt_cmd.store(cmd, Ordering::Relaxed);
    }

    fn end_walk(&self) {
        // Release: the next walker (Acquire on `running`) sees where this one stopped.
        self.running.store(false, Ordering::Release);
        let _g = IDLE.0.lock().unwrap_or_else(PoisonError::into_inner);
        IDLE.1.notify_all();
    }
}

static CHAINS: [Chain; MAX_CHAINS] = [const { Chain::new() }; MAX_CHAINS];
/// Serialises registrations.
static REGISTER: Mutex<()> = Mutex::new(());
/// Wakes a Join when a chain stops being walked.
static IDLE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

fn chain(slot: usize) -> Option<&'static Chain> {
    CHAINS.get(slot)
}

/// Registers (or re-registers) the chain at `jc_ea`. A new chain starts at its entry. `None`
/// if the registry is full.
pub fn register(jc_ea: u32, entry_ea: u32, size_desc: u16, max_grab: u16) -> Option<usize> {
    let _g = REGISTER.lock().unwrap_or_else(PoisonError::into_inner);
    let slot = CHAINS.iter().position(|c| {
        let cur = c.jc_ea.load(Ordering::Relaxed);
        cur == 0 || cur == jc_ea
    })?;
    let c = &CHAINS[slot];
    c.entry_ea.store(entry_ea, Ordering::Relaxed);
    c.size_grab.store(
        u32::from(size_desc) << 16 | u32::from(max_grab),
        Ordering::Relaxed,
    );
    c.run_count.store(0, Ordering::Relaxed);
    // A title may create its chain again every frame, and each one runs from the top.
    c.stop(entry_ea, 0, false, 0);
    c.kicked.store(false, Ordering::Relaxed);
    c.from_entry.store(false, Ordering::Relaxed);
    c.spu_mask.store(0, Ordering::Relaxed);
    // Release: a lookup that finds the chain sees its fields.
    c.jc_ea.store(jc_ea, Ordering::Release);
    Some(slot)
}

/// Records the chain's priority table (one byte per SPU of the instance, upstream #803).
///
/// The SPURS kernel picks a workload only on an SPU where its priority is non-zero, and titles key
/// per-SPU resources on the SPU number a job reads: a chain whose table is `00 06 06 06 00 ...`
/// may set up output rings for SPUs 1-3 only, so a job told it is on SPU 0 finds none.
pub fn set_priority(slot: usize, table: [u8; 8]) {
    if let Some(c) = chain(slot) {
        let mask = table
            .iter()
            .enumerate()
            .filter(|&(_, &p)| p != 0)
            .fold(0, |m, (i, _)| m | 1 << i);
        c.spu_mask.store(mask, Ordering::Relaxed);
    }
}

/// The SPU number the chain's jobs see: the lowest its priority table allows, or SPU 0 when
/// it has no table (or an all-zero one).
#[must_use]
pub fn spu(slot: usize) -> u32 {
    chain(slot).map_or(0, |c| {
        let m = c.spu_mask.load(Ordering::Relaxed);
        if m == 0 { 0 } else { m.trailing_zeros() }
    })
}

/// The registry slot of the chain at `jc_ea`.
#[must_use]
pub fn find(jc_ea: u32) -> Option<usize> {
    if jc_ea == 0 {
        return None;
    }
    CHAINS
        .iter()
        .position(|c| c.jc_ea.load(Ordering::Acquire) == jc_ea)
}

/// A Run or Kick: counts it, and says whether the caller must start a walker thread (true) or
/// a walk in progress takes it up (false).
#[must_use]
pub fn run(slot: usize) -> bool {
    let Some(c) = chain(slot) else { return false };
    c.kicked.store(true, Ordering::SeqCst);
    // SeqCst with the walker's re-check after it clears `running`: either it sees this kick,
    // or this sees `running` clear and starts a walker.
    c.running
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::Relaxed)
        .is_ok()
}

/// The walker thread could not be started: the chain is not being walked.
pub fn walker_failed(slot: usize) {
    if let Some(c) = chain(slot) {
        c.end_walk();
    }
}

/// Shutdown: no more passes for Runs not yet taken up, a later Run starts at the entry, and a
/// Join can return.
pub fn shutdown(slot: usize) {
    if let Some(c) = chain(slot) {
        c.kicked.store(false, Ordering::SeqCst);
        c.from_entry.store(true, Ordering::SeqCst);
        c.end_walk();
    }
}

/// Join: waits until the chain is not being walked; a later Run then starts at the entry.
pub fn join(slot: usize) {
    let Some(c) = chain(slot) else { return };
    let mut g = IDLE.0.lock().unwrap_or_else(PoisonError::into_inner);
    while c.running.load(Ordering::Acquire) {
        // Timed: a walker that ends without notifying (none does) can't hang a Join.
        g = IDLE
            .1
            .wait_timeout(g, Duration::from_millis(1))
            .unwrap_or_else(PoisonError::into_inner)
            .0;
    }
    drop(g);
    c.from_entry.store(true, Ordering::SeqCst);
}

/// The walker thread's body: walks the chain from where it stands, again for each Run that
/// landed meanwhile, then clears `running`. The caller signals the end of the walk (-1) after.
pub fn walk(slot: usize, host: &mut impl Host) {
    let Some(c) = chain(slot) else { return };
    for pass in 0.. {
        c.kicked.store(false, Ordering::SeqCst);
        let entry = c.entry_ea.load(Ordering::Relaxed);
        if c.from_entry.swap(false, Ordering::SeqCst) {
            c.stop(entry, 0, false, 0);
        } else if c.halted.load(Ordering::Relaxed) {
            let pc = c.pc.load(Ordering::Relaxed);
            let same = host.read64(pc) == c.halt_cmd.load(Ordering::Relaxed);
            if same && pass == 0 {
                // Run again with nothing new where the chain stopped: from the entry, as every
                // Run used to. A title that runs one fixed list over and over gets what it
                // always got; a title that appends has replaced that END first.
                c.stop(entry, 0, false, 0);
            } else if !same {
                log_carry_on(c.jc_ea.load(Ordering::Relaxed), pc);
            }
        }
        execute(c, host);
        c.end_walk();
        // A Run that landed after this pass read its commands: walk again, unless that Run
        // already started a walker of its own.
        if !c.kicked.load(Ordering::SeqCst)
            || c.running
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::Relaxed)
                .is_err()
        {
            break;
        }
    }
}

/// One walk of the command stream from where the chain stands; leaves it on the command it
/// stopped at.
fn execute(c: &Chain, host: &mut impl Host) {
    let jc_ea = c.jc_ea.load(Ordering::Relaxed);
    let size_desc = c.size_grab.load(Ordering::Relaxed) >> 16;
    let mut pc = c.pc.load(Ordering::Relaxed);
    let mut ret_pc = c.ret_pc.load(Ordering::Relaxed);
    // The first command since the last job: where an idle stretch parks.
    let mut idle_pc = pc;
    let mut jobs: i32 = 0;
    let mut idle = 0;
    while idle <= IDLE_LIMIT {
        idle += 1;
        let cmd = host.read64(pc);
        let op = cmd & 7;
        let ext = cmd & 127;
        let target = addr(cmd & !7);
        if cmd != 0 && op == 0 {
            // JOB. Signalled per job, not per pass: the title waits once for each unit of
            // work it queued.
            let idx = jobs;
            jobs += 1;
            host.run_job(jc_ea, target, idx, size_desc);
            idle = 0;
            host.signal_done(jc_ea, idx);
            pc = pc.wrapping_add(8);
            idle_pc = pc;
            continue;
        }
        match op {
            1 | 3 => {
                // RESET_PC, NEXT
                pc = target;
                continue;
            }
            4 => {
                // CALL
                ret_pc = pc.wrapping_add(8);
                pc = target;
                continue;
            }
            _ => {}
        }
        if op == 7 {
            match ext >> 3 {
                15 => {
                    log_end(jc_ea, jobs);
                    if jobs > 0 {
                        host.signal_done(jc_ea, jobs - 1);
                    }
                    c.stop(pc, ret_pc, true, cmd);
                    return;
                }
                14 => {
                    // RET
                    if ret_pc == 0 {
                        c.stop(pc, 0, true, cmd);
                        return;
                    }
                    pc = ret_pc;
                    ret_pc = 0;
                    continue;
                }
                0 => {
                    println!("[cellSpurs] chain 0x{jc_ea:08X}: ABORT");
                    c.stop(pc, ret_pc, true, cmd);
                    return;
                }
                1 => {
                    // GUARD
                    if !host.guard_wait(addr(cmd & !127)) {
                        c.stop(pc, ret_pc, false, 0); // still closed: wait here again
                        return;
                    }
                    pc = pc.wrapping_add(8);
                    continue;
                }
                _ => {}
            }
        }
        // NOP, SYNC/LWSYNC (one virtual SPU: nothing to wait for), FLUSH, JOBLIST (nested
        // arrays not done), SET_LABEL.
        pc = pc.wrapping_add(8);
    }
    c.stop(idle_pc, ret_pc, false, 0);
    println!(
        "[cellSpurs] chain 0x{jc_ea:08X}: {IDLE_LIMIT} commands with no job run after {jobs} job(s) -- malformed?"
    );
}

/// The guest address in a command word: its low 32 bits (the top half is flags).
#[allow(
    clippy::cast_possible_truncation,
    reason = "the low half is the address"
)]
const fn addr(cmd: u64) -> u32 {
    cmd as u32
}

/// One END a walk, so every frame for an appending title: the first few, then one in 4096.
fn log_end(jc_ea: u32, jobs: i32) {
    static N: AtomicU32 = AtomicU32::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_multiple_of(4096) {
        println!("[cellSpurs] chain 0x{jc_ea:08X}: END after {jobs} job(s) (#{n})");
    }
}

fn log_carry_on(jc_ea: u32, pc: u32) {
    static N: AtomicU32 = AtomicU32::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 4 {
        println!("[cellSpurs] chain 0x{jc_ea:08X}: carries on at 0x{pc:08X}");
    }
}

/// The chain's first command word.
#[must_use]
pub fn entry(slot: usize) -> u32 {
    chain(slot).map_or(0, |c| c.entry_ea.load(Ordering::Relaxed))
}

/// Counts a Run or Kick; the count so far.
pub fn count_run(slot: usize) -> i32 {
    chain(slot).map_or(0, |c| c.run_count.fetch_add(1, Ordering::Relaxed) + 1)
}

#[cfg(test)]
mod tests {
    use super::{CHAINS, Host, find, join, register, run, set_priority, shutdown, spu, walk};
    use std::collections::HashMap;
    use std::sync::atomic::Ordering;

    // Command words (cell/spurs/job_chain.h encodings, as the walker decodes them).
    const fn job(ea: u32) -> u64 {
        ea as u64
    }
    const fn next(ea: u32) -> u64 {
        ea as u64 | 3
    }
    const fn call(ea: u32) -> u64 {
        ea as u64 | 4
    }
    const fn guard(ea: u32) -> u64 {
        ea as u64 | 7 | (1 << 3)
    }
    const END: u64 = 7 | (15 << 3);
    const RET: u64 = 7 | (14 << 3);
    const NOP: u64 = 2;

    /// Guest memory as a map of command words, and a log of what the walk did.
    #[derive(Default)]
    struct Mem {
        words: HashMap<u32, u64>,
        jobs: Vec<u32>,
        done: Vec<i32>,
        guard_open: bool,
    }
    impl Mem {
        fn list(&mut self, at: u32, cmds: &[u64]) {
            for (i, &c) in cmds.iter().enumerate() {
                self.words.insert(at + 8 * u32::try_from(i).unwrap(), c);
            }
        }
    }
    impl Host for Mem {
        fn read64(&mut self, ea: u32) -> u64 {
            self.words.get(&ea).copied().unwrap_or(0)
        }
        fn run_job(&mut self, _: u32, job_ea: u32, _: i32, _: u32) {
            self.jobs.push(job_ea);
        }
        fn guard_wait(&mut self, _: u32) -> bool {
            self.guard_open
        }
        fn signal_done(&mut self, _: u32, idx: i32) {
            self.done.push(idx);
        }
    }

    /// One Run: the caller wins `running` and walks, as the C walker thread does.
    fn run_once(slot: usize, m: &mut Mem) {
        assert!(run(slot));
        walk(slot, m);
    }

    #[test]
    fn walks_jobs_calls_and_returns_then_stops_at_end() {
        let slot = register(0x1000, 0x2000, 64, 4).unwrap();
        assert_eq!(find(0x1000), Some(slot));
        let mut m = Mem::default();
        m.list(0x2000, &[job(0x9000), call(0x3000), NOP, job(0x9100), END]);
        m.list(0x3000, &[job(0x9200), RET]);
        run_once(slot, &mut m);
        assert_eq!(m.jobs, [0x9000, 0x9200, 0x9100]);
        // Per job, then the last again at END.
        assert_eq!(m.done, [0, 1, 2, 2]);
        let c = &CHAINS[slot];
        assert!(c.halted.load(Ordering::Relaxed));
        assert_eq!(c.pc.load(Ordering::Relaxed), 0x2020);
    }

    #[test]
    fn a_rerun_of_an_unchanged_chain_starts_from_the_entry() {
        let slot = register(0x1100, 0x2100, 64, 4).unwrap();
        let mut m = Mem::default();
        m.list(0x2100, &[job(0x9000), END]);
        run_once(slot, &mut m);
        run_once(slot, &mut m);
        assert_eq!(
            m.jobs,
            [0x9000, 0x9000],
            "a fixed list runs every time, as before"
        );
    }

    /// Upstream #784: a title links a new list over the END the chain stopped on and Runs it
    /// again. Only the new jobs run.
    #[test]
    fn an_appended_list_carries_on_from_where_the_chain_stopped() {
        let slot = register(0x1200, 0x2200, 64, 4).unwrap();
        let mut m = Mem::default();
        m.list(0x2200, &[job(0x9000), END]);
        run_once(slot, &mut m);
        // Frame 2: a new list at 0x4000, linked over the END at 0x2208.
        m.list(0x4000, &[job(0x9100), END]);
        m.words.insert(0x2208, next(0x4000));
        run_once(slot, &mut m);
        // Frame 3.
        m.list(0x5000, &[job(0x9200), job(0x9300), END]);
        m.words.insert(0x4008, next(0x5000));
        run_once(slot, &mut m);
        assert_eq!(m.jobs, [0x9000, 0x9100, 0x9200, 0x9300]);
    }

    #[test]
    fn a_closed_guard_parks_the_chain_on_it() {
        let slot = register(0x1300, 0x2300, 64, 4).unwrap();
        let mut m = Mem::default();
        m.list(0x2300, &[job(0x9000), guard(0x7000), job(0x9100), END]);
        run_once(slot, &mut m);
        assert_eq!(m.jobs, [0x9000]);
        m.guard_open = true;
        run_once(slot, &mut m);
        assert_eq!(
            m.jobs,
            [0x9000, 0x9100],
            "the next Run carries on past the guard"
        );
    }

    #[test]
    fn join_and_shutdown_send_the_next_run_to_the_entry() {
        let slot = register(0x1400, 0x2400, 64, 4).unwrap();
        let mut m = Mem::default();
        m.list(0x2400, &[job(0x9000), END]);
        run_once(slot, &mut m);
        m.list(0x4400, &[job(0x9100), END]);
        m.words.insert(0x2408, next(0x4400));
        join(slot);
        run_once(slot, &mut m);
        // From the entry: the first job again, then through the link.
        assert_eq!(m.jobs, [0x9000, 0x9000, 0x9100]);
        shutdown(slot);
        run_once(slot, &mut m);
        assert_eq!(m.jobs, [0x9000, 0x9000, 0x9100, 0x9000, 0x9100]);
    }

    #[test]
    fn a_run_during_a_walk_is_taken_up_not_dropped() {
        // A host whose job appends a list and Runs the chain, as a PPU thread would while the
        // walker is busy.
        struct Appending {
            m: Mem,
            slot: usize,
            appended: bool,
        }
        impl Host for Appending {
            fn read64(&mut self, ea: u32) -> u64 {
                self.m.read64(ea)
            }
            fn run_job(&mut self, j: u32, job_ea: u32, i: i32, s: u32) {
                self.m.run_job(j, job_ea, i, s);
                if !self.appended {
                    self.appended = true;
                    self.m.list(0x4500, &[job(0x9100), END]);
                    self.m.words.insert(0x2508, next(0x4500));
                    assert!(!run(self.slot), "the walk in progress takes it up");
                }
            }
            fn guard_wait(&mut self, g: u32) -> bool {
                self.m.guard_wait(g)
            }
            fn signal_done(&mut self, j: u32, i: i32) {
                self.m.signal_done(j, i);
            }
        }
        let slot = register(0x1500, 0x2500, 64, 4).unwrap();
        let mut h = Appending {
            m: Mem::default(),
            slot,
            appended: false,
        };
        h.m.list(0x2500, &[job(0x9000), END]);
        assert!(run(slot));
        walk(slot, &mut h);
        assert_eq!(h.m.jobs, [0x9000, 0x9100]);
        assert!(!CHAINS[slot].running.load(Ordering::Relaxed));
    }

    #[test]
    fn the_priority_table_picks_the_lowest_allowed_spu() {
        let slot = register(0x1700, 0x2700, 64, 4).unwrap();
        assert_eq!(spu(slot), 0, "no table: SPU 0");
        set_priority(slot, [0, 6, 6, 6, 0, 0, 0, 0]);
        assert_eq!(spu(slot), 1);
        set_priority(slot, [0; 8]);
        assert_eq!(spu(slot), 0);
        set_priority(slot, [0, 0, 0, 0, 0, 1, 0, 0]);
        register(0x1700, 0x2700, 64, 4).unwrap();
        assert_eq!(spu(slot), 0, "a new chain forgets the old table");
    }

    #[test]
    fn an_idle_loop_gives_up() {
        let slot = register(0x1600, 0x2600, 64, 4).unwrap();
        let mut m = Mem::default();
        m.list(0x2600, &[NOP, next(0x2600)]);
        run_once(slot, &mut m);
        assert_eq!(m.jobs, [0u32; 0]);
        assert!(!CHAINS[slot].halted.load(Ordering::Relaxed));
    }
}
