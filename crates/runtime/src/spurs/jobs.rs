//! Job chains: their attributes, creation, the Run/Kick/Shutdown/Join calls, job guards, and
//! the host side of the walk ([`job_chain::walk`]): running a job, waiting on a guard, and
//! telling the application a lap of work is done.
//!
//! Ported from ps3recomp's `libs/spurs/cellSpurs.c`, MIT, see CREDITS.md.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::{TASK_AGAIN, TASK_INVAL, TASK_NULL, env_on, first, guest, job, job_chain, lock, sys};
use crate::spu::images;

// `CellSpursJobChainAttribute`.
const JCATTR_REVISION: u32 = 0x00;
const JCATTR_SDKVERSION: u32 = 0x04;
const JCATTR_ENTRY: u32 = 0x08;
const JCATTR_SIZE_DESC: u32 = 0x0C; // be u16 sizeJobDescriptor, be u16 maxGrabbedJob
const JCATTR_PRIORITY: u32 = 0x10;
const JCATTR_MAX_CONT: u32 = 0x18;
const JCATTR_NAME: u32 = 0x34;
const JCATTR_BYTES: u32 = 0x38;

// CellSpursJobHeader.
const JH_EA_BINARY: u32 = 0x00;
const JH_SIZE_BINARY: u32 = 0x08;
const JH_JOB_TYPE: u32 = 0x2C;

/// Guest addresses past this are not plausible job binaries, entries or tables.
const PLAUSIBLE: u32 = 0x1000_0000;

fn dump_commands(tag: &str, ea: u32, max: u32) {
    let mut s = format!("[cellSpurs] {tag} chain@0x{ea:08X} commands:");
    for k in 0..max {
        let cmd = guest::r64(ea + 8 * k);
        s.push_str(&format!("\n    [{k:2}] 0x{cmd:016X}"));
        if cmd == 0 {
            s.push_str(" (halt/empty)");
            break;
        }
    }
    println!("{s}");
}

fn name_at(ea: u32) -> String {
    if ea == 0 {
        return "-".into();
    }
    let b = guest::bytes(ea, 64);
    String::from_utf8_lossy(b.split(|&c| c == 0).next().unwrap_or(&[])).into_owned()
}

/// SDK order, revisions first: (jmRevision, sdkRevision, attr, entry, sizeJobDescriptor,
/// maxGrabbedJob, priorityTable, maxContention, ...stack arguments left at their defaults).
#[allow(clippy::too_many_arguments, reason = "the firmware call")]
pub fn _cellSpursJobChainAttributeInitialize(
    jm_rev: u32,
    sdk_rev: u32,
    attr: u32,
    entry: u32,
    size_desc: u32,
    max_grab: u32,
    prio: u32,
    max_cont: u32,
) -> i32 {
    if attr == 0 {
        return TASK_NULL;
    }
    guest::fill(attr, 0, JCATTR_BYTES);
    guest::st32(attr + JCATTR_REVISION, jm_rev);
    guest::st32(attr + JCATTR_SDKVERSION, sdk_rev);
    guest::st32(attr + JCATTR_ENTRY, entry);
    guest::st32(
        attr + JCATTR_SIZE_DESC,
        ((size_desc & 0xFFFF) << 16) | (max_grab & 0xFFFF),
    );
    if prio != 0 {
        guest::store(attr + JCATTR_PRIORITY, &guest::bytes(prio, 8));
    }
    guest::st32(attr + JCATTR_MAX_CONT, max_cont);
    println!(
        "[cellSpurs] _JobChainAttributeInitialize(attr=0x{attr:08X} entry=0x{entry:08X} sizeDesc={size_desc} maxGrab={max_grab} maxCont={max_cont})"
    );
    0
}

pub fn cellSpursJobChainAttributeSetName(attr: u32, name: u32) -> i32 {
    if attr == 0 {
        return TASK_NULL;
    }
    guest::st32(attr + JCATTR_NAME, name);
    println!(
        "[cellSpurs] JobChainAttributeSetName(attr=0x{attr:08X}, \"{}\")",
        name_at(name)
    );
    0
}

/// Registers (or re-registers: a title may create it again each frame) a chain, and its
/// priority table, which decides the SPU number its jobs see.
fn register(jc: u32, entry: u32, size_desc: u16, max_grab: u16, prio: u32, who: &str) -> i32 {
    match job_chain::register(jc, entry, size_desc, max_grab) {
        Some(slot) if prio != 0 && prio < PLAUSIBLE => {
            let mut t = [0u8; 8];
            guest::read(prio, &mut t);
            job_chain::set_priority(slot, t);
        }
        Some(_) => {}
        None => println!("[cellSpurs] {who}: registry full"),
    }
    0
}

static WA_LOGS: AtomicU32 = AtomicU32::new(0);

pub fn cellSpursCreateJobChainWithAttribute(spurs: u32, jc: u32, attr: u32) -> i32 {
    if spurs == 0 || jc == 0 || attr == 0 {
        return TASK_NULL;
    }
    let entry = guest::r32(attr + JCATTR_ENTRY);
    let sd_mg = guest::r32(attr + JCATTR_SIZE_DESC);
    if first(&WA_LOGS, 3) && entry != 0 && entry < PLAUSIBLE {
        dump_commands("CreateJobChainWA", entry, 16);
    }
    println!(
        "[cellSpurs] CreateJobChainWithAttribute(jc=0x{jc:08X} entry=0x{entry:08X} sizeDesc={} maxGrab={} name=\"{}\")",
        sd_mg >> 16,
        sd_mg & 0xFFFF,
        name_at(guest::r32(attr + JCATTR_NAME))
    );
    register(
        jc,
        entry,
        (sd_mg >> 16) as u16,
        sd_mg as u16,
        attr + JCATTR_PRIORITY,
        "CreateJobChainWithAttribute",
    )
}

static CREATE_LOGS: AtomicU32 = AtomicU32::new(0);

/// The no-attribute form (the WWS job manager's): (spurs, chain, entry, sizeJobDescriptor,
/// maxGrabbedJob, priorityTable, maxContention, autoRequestSpuCount, ...).
#[allow(clippy::too_many_arguments, reason = "the firmware call")]
pub fn cellSpursCreateJobChain(
    _spurs: u32,
    jc: u32,
    entry: u32,
    size_desc: u32,
    max_grab: u32,
    prio: u32,
    max_cont: u32,
    auto_req: u32,
) -> i32 {
    if jc == 0 {
        return TASK_NULL;
    }
    if first(&CREATE_LOGS, 3) {
        println!(
            "[cellSpurs] CreateJobChain(jc=0x{jc:08X} entry=0x{entry:08X} sizeDesc={size_desc} maxGrab={max_grab} maxCont={max_cont} autoReq={auto_req})"
        );
        if entry != 0 && entry < PLAUSIBLE {
            dump_commands("CreateJobChain", entry, 16);
        }
    }
    register(
        jc,
        entry,
        size_desc as u16,
        max_grab as u16,
        prio,
        "CreateJobChain",
    )
}

// ---- Job guards --------------------------------------------------------------------------
//
// A chain may begin with a GUARD command: it blocks there until the guard's notify count is
// met, and with autoReset waits again on its next lap. Notifies count as credits, so ones that
// arrive while a lap runs still count.

#[derive(Clone, Copy)]
struct Guard {
    ea: u32,
    reset: u32,
    pending: u32,
    auto_reset: bool,
}

const MAX_GUARDS: usize = 32;
static GUARDS: Mutex<Vec<Guard>> = Mutex::new(Vec::new());
/// Wakes a walker parked on a guard when it is notified.
static GUARD_CV: Condvar = Condvar::new();
const GUARD_LIMIT: Duration = Duration::from_secs(20);

pub fn cellSpursJobGuardInitialize(
    jc: u32,
    guard: u32,
    notify: u32,
    _req: u32,
    auto_reset: u32,
) -> i32 {
    if guard == 0 {
        return TASK_NULL;
    }
    {
        let mut g = lock(&GUARDS);
        let e = Guard {
            ea: guard,
            reset: notify,
            pending: 0,
            auto_reset: auto_reset != 0,
        };
        if let Some(x) = g.iter_mut().find(|x| x.ea == guard) {
            *x = e;
        } else if g.len() < MAX_GUARDS {
            g.push(e);
        } else {
            return TASK_AGAIN;
        }
    }
    // The count in guest memory too, as the SPU side would see it.
    guest::st32(guard, notify);
    println!(
        "[cellSpurs] JobGuardInitialize(guard=0x{guard:08X} chain=0x{jc:08X} notify={notify} autoReset={auto_reset})"
    );
    0
}

static NOTIFY_LOGS: AtomicU32 = AtomicU32::new(0);

pub fn cellSpursJobGuardNotify(guard: u32) -> i32 {
    let remaining = {
        let mut g = lock(&GUARDS);
        let Some(x) = g.iter_mut().find(|x| x.ea == guard) else {
            println!("[cellSpurs] JobGuardNotify(0x{guard:08X}) -- unknown guard");
            return TASK_INVAL;
        };
        x.pending += 1;
        let r = x.reset.saturating_sub(x.pending);
        guest::st32(guard, r);
        GUARD_CV.notify_all();
        r
    };
    if first(&NOTIFY_LOGS, 8) {
        println!("[cellSpurs] JobGuardNotify(0x{guard:08X}) -> {remaining} remaining");
    }
    0
}

/// Restores the initial count.
pub fn cellSpursJobGuardReset(guard: u32) -> i32 {
    let g = lock(&GUARDS);
    let Some(x) = g.iter().find(|x| x.ea == guard) else {
        return TASK_INVAL;
    };
    guest::st32(guard, x.reset);
    0
}

/// Waits for a guard to open, consuming one release worth of credits. An unknown guard opens
/// at once (a chain guarded by something never initialised must not deadlock the walker);
/// false after 20 s, and the chain gives up this lap.
fn guard_wait(ea: u32) -> bool {
    let deadline = Instant::now() + GUARD_LIMIT;
    let mut g = lock(&GUARDS);
    loop {
        let Some(x) = g.iter_mut().find(|x| x.ea == ea) else {
            return true;
        };
        if x.pending >= x.reset {
            x.pending -= x.reset;
            if !x.auto_reset {
                x.reset = 0;
            }
            guest::st32(ea, x.reset);
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            println!("[cellSpurs] guard 0x{ea:08X} still closed after 20 s -- chain gives up");
            return false;
        }
        g = GUARD_CV
            .wait_timeout(g, deadline - now)
            .unwrap_or_else(PoisonError::into_inner)
            .0;
    }
}

// ---- The walk's host side ----------------------------------------------------------------

/// The two queries whose answer (a bus count) the job posts in its mailbox and the PPU reads
/// from the completion event's data3; neighbouring commands answer with LS addresses.
const SGX_Q_IN_BUSES: u32 = 0x105;
const SGX_Q_OUT_BUSES: u32 = 0x106;

static DONE_LOGS: AtomicU32 = AtomicU32::new(0);

/// Tells the application a lap of chain work is done: an event on each attached queue, with
/// the chain in data1, which job in data2 (0 for the chain), and a count query's answer in
/// data3.
fn signal_done(jc: u32, idx: i32) {
    let d2 = u64::try_from(idx).unwrap_or(0);
    let cmd = job::last_cmd();
    let mbox = job::take_mbox().map_or(0, |m| m.0);
    let d3 = if cmd == SGX_Q_IN_BUSES || cmd == SGX_Q_OUT_BUSES {
        u64::from(mbox)
    } else {
        0
    };
    for q in super::instance::attached_queues() {
        let rc = sys::sys_event_queue_push_by_id(q, 0, u64::from(jc), d2, d3);
        if first(&DONE_LOGS, 8) {
            println!(
                "[cellSpurs] chain 0x{jc:08X} job {idx} done -> event queue {q} (data2={d2} rc={rc})"
            );
        }
    }
}

static JOB_LOGS: AtomicU32 = AtomicU32::new(0);
static SKIP_LOGS: AtomicU32 = AtomicU32::new(0);

/// Runs one job on this thread, staged as jm2 would.
fn run_job(jc: u32, job: u32, idx: i32, size_desc: u32) {
    job::LS_HANDLE.store(jc, Ordering::Relaxed);
    let ea_bin = (guest::r64(job + JH_EA_BINARY) & !7) as u32;
    let size_bin = u32::from(guest::r16(job + JH_SIZE_BINARY)) << 4;
    if first(&JOB_LOGS, 8) {
        println!(
            "[cellSpurs]   job[{idx}] @0x{job:08X} eaBinary=0x{ea_bin:08X} size={size_bin} type=0x{:02X}",
            guest::r8(job + JH_JOB_TYPE)
        );
    }
    if ea_bin == 0 || size_bin == 0 || ea_bin >= PLAUSIBLE {
        if first(&SKIP_LOGS, 4) {
            println!(
                "[cellSpurs]   job[{idx}]: implausible binary (ea=0x{ea_bin:08X} size={size_bin}) -- skipped"
            );
        }
        return;
    }
    // SAFETY: the job's binary, which the game leaves alone until the job is done.
    let binary = unsafe { guest::slice(ea_bin, size_bin) };
    match images::find(binary) {
        (_, Some(image)) => job::run(image, job, size_desc),
        (fp, None) => images::missing("SPURS job", fp, binary, job),
    }
}

struct Walker;

impl job_chain::Host for Walker {
    fn read64(&mut self, ea: u32) -> u64 {
        guest::r64(ea)
    }
    fn run_job(&mut self, jc: u32, job: u32, idx: i32, size_desc: u32) {
        run_job(jc, job, idx, size_desc);
    }
    fn guard_wait(&mut self, g: u32) -> bool {
        guard_wait(g)
    }
    fn signal_done(&mut self, jc: u32, idx: i32) {
        signal_done(jc, idx);
    }
}

/// Run and Kick: walks the chain on its own host thread, as the real one runs async on SPUs.
/// A Run that finds the chain being walked is taken up by that walk.
fn start(jc: u32, who: &str) -> i32 {
    let Some(slot) = job_chain::find(jc) else {
        println!("[cellSpurs] {who}(jc=0x{jc:08X}) -- UNKNOWN chain (no Create seen)");
        return 0;
    };
    let entry = job_chain::entry(slot);
    let runs = job_chain::count_run(slot);
    if runs <= 3 {
        println!("[cellSpurs] {who}(jc=0x{jc:08X}) run#{runs} entry=0x{entry:08X}");
        if entry != 0 && entry < PLAUSIBLE {
            dump_commands(who, entry, 16);
        }
    }
    if env_on("PS3_NO_JOBCHAIN") || entry == 0 || !job_chain::run(slot) {
        return 0;
    }
    let spawned = std::thread::Builder::new()
        .stack_size(1 << 20)
        .spawn(move || {
            let name = std::ffi::CString::new(format!("spurs jc {slot}")).unwrap_or_default();
            let _ = crate::thread::thread_started(&name);
            // Jobs this walk runs see the chain's SPU number.
            job::set_spu_num(job_chain::spu(slot));
            job_chain::walk(slot, &mut Walker);
            // The walk ended: a thread waiting on the attached queue runs again.
            signal_done(jc, -1);
        });
    if spawned.is_err() {
        job_chain::walker_failed(slot);
    }
    0
}

pub fn cellSpursRunJobChain(jc: u32) -> i32 {
    start(jc, "RunJobChain")
}

/// Another `numReadyCount` units of an existing chain: the WWS job manager's way to start one.
pub fn cellSpursKickJobChain(jc: u32, _ready: u32) -> i32 {
    start(jc, "KickJobChain")
}

static SHUTDOWN_LOGS: AtomicU32 = AtomicU32::new(0);
static JOIN_LOGS: AtomicU32 = AtomicU32::new(0);
static ERROR_LOGS: AtomicU32 = AtomicU32::new(0);

/// Stops the walker taking up more Runs, lets Join return, and sends a later Run to the
/// entry. A chain not ours is trivially not running.
pub fn cellSpursShutdownJobChain(jc: u32) -> i32 {
    if first(&SHUTDOWN_LOGS, 8) {
        println!("[cellSpurs] ShutdownJobChain(jc=0x{jc:08X})");
    }
    if let Some(slot) = job_chain::find(jc) {
        job_chain::shutdown(slot);
    }
    0
}

/// Sleeps until the walk ends; a later Run starts at the entry.
pub fn cellSpursJoinJobChain(jc: u32) -> i32 {
    if first(&JOIN_LOGS, 8) {
        println!("[cellSpurs] JoinJobChain(jc=0x{jc:08X})");
    }
    if let Some(slot) = job_chain::find(jc) {
        job_chain::join(slot);
    }
    0
}

pub fn cellSpursJobChainGetError(jc: u32, cause: u32) -> i32 {
    if first(&ERROR_LOGS, 8) {
        println!("[cellSpurs] JobChainGetError(jc=0x{jc:08X})");
    }
    if cause != 0 {
        guest::st32(cause, 0);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_credits_and_auto_reset() {
        guest::reset();
        let g = 0x4000;
        assert_eq!(cellSpursJobGuardInitialize(0x100, g, 2, 1, 1), 0);
        assert_eq!(cellSpursJobGuardNotify(g), 0);
        assert_eq!(guest::r32(g), 1);
        // Three notifies before the walker looks: one lap opens, one credit carries.
        assert_eq!(cellSpursJobGuardNotify(g), 0);
        assert_eq!(cellSpursJobGuardNotify(g), 0);
        assert!(guard_wait(g));
        assert_eq!(guest::r32(g), 2);
        let pending = lock(&GUARDS).iter().find(|x| x.ea == g).map(|x| x.pending);
        assert_eq!(pending, Some(1));
        assert!(guard_wait(0x9999), "an unknown guard opens");
        assert_eq!(cellSpursJobGuardNotify(0x9999), TASK_INVAL);
    }

    #[test]
    fn guard_wakes_on_notify_without_polling() {
        guest::reset();
        let g = 0x4100;
        assert_eq!(cellSpursJobGuardInitialize(0x100, g, 1, 1, 0), 0);
        let t = std::thread::spawn(move || {
            let t0 = Instant::now();
            assert!(guard_wait(g));
            t0.elapsed()
        });
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(cellSpursJobGuardNotify(g), 0);
        assert!(t.join().expect("walker") < Duration::from_secs(5));
    }

    #[test]
    fn attribute_layout() {
        guest::reset();
        guest::fill(0x800, 3, 8);
        assert_eq!(
            _cellSpursJobChainAttributeInitialize(1, 2, 0x400, 0x9000, 256, 4, 0x800, 2),
            0
        );
        assert_eq!(guest::r32(0x400 + JCATTR_SIZE_DESC), (256 << 16) | 4);
        assert_eq!(guest::r8(0x400 + JCATTR_PRIORITY + 7), 3);
        assert_eq!(guest::r32(0x400 + JCATTR_MAX_CONT), 2);
    }
}
