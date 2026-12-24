//! The SPURS instance: initialise and finalise, attributes, workloads, the kernel's guest-memory
//! side ([`Kernel`], the [`spurs_sched::Host`] the scheduler calls), the attached lv2 event
//! queues and the SPU signal-notification values of the virtual SPUs.
//!
//! The `CellSpurs` instance (4096 bytes, 8192 for a `CellSpurs2`) is the guest's, in the real
//! big-endian kernel layout: the game's engine stores ready counts and signal bits into it
//! with inlined atomics, and policy modules DMA it. The host keeps only its own bookkeeping in
//! side tables keyed by the instance's address.
//!
//! Ported from ps3recomp's `libs/spurs/cellSpurs.c`, MIT, see CREDITS.md.

use std::cell::Cell;
use std::ffi::{CStr, c_int};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use super::sys::{self, Entry, Watch};
use super::{
    CORE_ALIGN, CORE_BUSY, CORE_INVAL, CORE_NOMEM, CORE_NULL, CORE_PERM, CORE_SRCH, CORE_STAT,
    POLICY_BUSY, first, guest, lock,
};
use crate::spu::spurs_admit::{Admit, Kick, Pass, Rule};
use crate::spu::spurs_sched::{self as sched, ClaimCtx, MAX_INST, MAX_SLOTS, Options, Refused};

// The instance's fields.
const WKL_READY1: u32 = 0x00;
const WKL_IDLE2: u32 = 0x10;
const WKL_CURCONT: u32 = 0x20;
const WKL_MINCONT: u32 = 0x40;
const WKL_MAXCONT: u32 = 0x50;
const WKL_FLAG: u32 = 0x60;
const WKL_FLAG_WORD: u32 = 0x6C;
const WKL_SIGNAL1: u32 = 0x70;
const FLAGS1: u32 = 0x74;
const NSPUS: u32 = 0x76;
const WKL_FLAG_RECV: u32 = 0x77;
const WKL_SIGNAL2: u32 = 0x78;
const WKL_STATE1: u32 = 0x80;
const WKL_ENABLED: u32 = 0xB0;
const SYSSRV_MSG: u32 = 0xBD;
const WKL_STATE2: u32 = 0xC0;
const WKL_INFO1: u32 = 0xB00;
const WKL_INFO2: u32 = 0x1000;
const WKL_INFO_SZ: u32 = 0x20;
const SF1_32_WORKLOADS: u8 = 0x40;
pub const INST_SIZE: u32 = 0x1000;
pub const INST2_SIZE: u32 = 0x2000;

/// Workload ids (a `CellSpurs2` has 32, a `CellSpurs` 16) and virtual SPUs.
pub const MAX_WID: usize = 32;
pub const MAX_SPU: u32 = 8;

// `CellSpursAttribute` (our own initialiser writes it and our own Initialize reads it).
const ATTR_NSPUS: u32 = 0x08;
const ATTR_SPU_PRIORITY: u32 = 0x0C;
const ATTR_PREFIX: u32 = 0x15;
const ATTR_PREFIX_SIZE: u32 = 0x24;
const ATTR_SIZE: u32 = 0x40;

// `CellSpursWorkloadAttribute`, as the game's inlined SDK code writes it.
const WKATTR_REVISION: u32 = 0x00;
const WKATTR_SDKVERSION: u32 = 0x04;
const WKATTR_PM: u32 = 0x08;
const WKATTR_SIZE: u32 = 0x0C;
const WKATTR_DATA: u32 = 0x10;
const WKATTR_PRIORITY: u32 = 0x18;
const WKATTR_MIN_CONT: u32 = 0x20;
const WKATTR_MAX_CONT: u32 = 0x24;
const WKATTR_NAME_CLASS: u32 = 0x28;
const WKATTR_NAME_INST: u32 = 0x2C;
const WKATTR_HOOK: u32 = 0x30;
const WKATTR_HOOK_ARG: u32 = 0x34;

// Where a workload's fields are. A CellSpurs2 keeps wid 16-31 in fields of its own: ready
// count in the idle-SPU bytes, state at 0xC0, signal bits at 0x78, info at 0x1000; its current
// and maximum contention bytes hold two 4-bit counts (wid & 15 low, wid | 16 high).
const fn ready_off(wid: u32) -> u32 {
    if wid < 16 {
        WKL_READY1 + wid
    } else {
        WKL_IDLE2 + (wid - 16)
    }
}
const fn state_off(wid: u32) -> u32 {
    if wid < 16 {
        WKL_STATE1 + wid
    } else {
        WKL_STATE2 + (wid - 16)
    }
}
const fn info_off(wid: u32) -> u32 {
    if wid < 16 {
        WKL_INFO1 + wid * WKL_INFO_SZ
    } else {
        WKL_INFO2 + (wid - 16) * WKL_INFO_SZ
    }
}
const fn signal_off(wid: u32) -> u32 {
    if wid < 16 { WKL_SIGNAL1 } else { WKL_SIGNAL2 }
}
const fn signal_bit(wid: u32) -> u16 {
    0x8000 >> (wid & 15)
}
const fn enabled_bit(wid: u32) -> u32 {
    0x8000_0000 >> wid
}
fn count_get(ea: u32, field: u32, wid: u32, is2: bool) -> u32 {
    let b = guest::r8(ea + field + (wid & 15));
    u32::from(match (is2, wid < 16) {
        (false, _) => b,
        (true, true) => b & 0x0F,
        (true, false) => b >> 4,
    })
}
/// Raw: the caller holds the line lock, or nothing else writes the byte.
fn count_set(ea: u32, field: u32, wid: u32, is2: bool, v: u32) {
    let a = ea + field + (wid & 15);
    let b = guest::r8(a);
    let v = v as u8;
    guest::raw_w8(
        a,
        match (is2, wid < 16) {
            (false, _) => v,
            (true, true) => (b & 0xF0) | (v & 0x0F),
            (true, false) => (b & 0x0F) | (v << 4),
        },
    );
}

/// A workload's policy module: not looked up yet, the lifted image, or none.
#[derive(Clone, Copy, Default)]
enum Pm {
    #[default]
    Untried,
    Found(Entry, c_int),
    Missing,
}

#[derive(Clone, Copy, Default)]
struct Workload {
    in_use: bool,
    pm: u32,
    size_pm: u32,
    data: u64,
    spurs: u32,
    priority: [u8; 8],
    min: u32,
    max: u32,
    module: Pm,
    signal: LaneSignal,
}

/// Whether a lane may start a policy module before the title has written its SNR1.
///
/// A module that reads SNR1 blocks there on hardware, and a title may use the write to say that
/// what the module reads next is ready. A Crack in Time's job manager does: it raises the ready
/// count, fills the module's parameter block, then writes each SPU's index. A lane started in
/// between took a zero queue base, watched the wrong line from then on, and the game stopped at
/// the first job posted to it.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
enum LaneSignal {
    /// The module hasn't been looked at.
    #[default]
    Unknown,
    /// The module never reads SNR1.
    Unread,
    /// It does: how each lane's wait stands. A lane has its own, so one that was answered
    /// doesn't spend the time of the next.
    Read([Wait; 8]),
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
enum Wait {
    /// It hasn't had to.
    #[default]
    None,
    Since(Instant),
    /// The title wrote none in [`SIGNAL_GRACE`]: the lane starts with its index.
    Over,
}

/// How long a lane waits for a title that may never write its SNR1.
const SIGNAL_GRACE: Duration = Duration::from_secs(2);

/// `rdch $n, SPU_RdSigNotify1` in a policy module's image.
fn reads_snr1(image: &[u8]) -> bool {
    image
        .as_chunks::<4>()
        .0
        .iter()
        .any(|w| matches!(*w, [0x01, 0xA0, 0x01, r] if r & 0x80 != 0))
}

impl LaneSignal {
    /// True when `lane` may start at `now`. `written`: whether its SNR1 is.
    fn ready(
        &mut self,
        lane: usize,
        now: Instant,
        image: impl FnOnce() -> bool,
        written: impl FnOnce() -> bool,
    ) -> bool {
        if *self == Self::Unknown {
            *self = if image() {
                Self::Read([Wait::None; 8])
            } else {
                Self::Unread
            };
        }
        let Self::Read(waits) = self else {
            return true;
        };
        let wait = &mut waits[lane % 8];
        match *wait {
            Wait::Over => true,
            _ if written() => true,
            Wait::Since(t) if now.saturating_duration_since(t) >= SIGNAL_GRACE => {
                *wait = Wait::Over;
                println!("[cellSpurs] no SNR1 written for SPU {lane}: it starts with its index");
                true
            }
            Wait::Since(_) => false,
            Wait::None => {
                *wait = Wait::Since(now);
                false
            }
        }
    }
}

static WORKLOADS: Mutex<[Workload; MAX_WID]> = Mutex::new(
    [Workload {
        in_use: false,
        pm: 0,
        size_pm: 0,
        data: 0,
        spurs: 0,
        priority: [0; 8],
        min: 0,
        max: 0,
        module: Pm::Untried,
        signal: LaneSignal::Unknown,
    }; MAX_WID],
);

/// The workload `wid` of instance `ea`, if it is one.
fn owned(t: &[Workload; MAX_WID], wid: u32, ea: u32) -> bool {
    t.get(wid as usize)
        .is_some_and(|w| w.in_use && w.spurs == ea)
}

/// What a claimed slot runs: filled by the claim, read by its worker.
#[derive(Clone, Copy)]
struct Slot {
    entry: Option<(Entry, c_int)>,
    pm: u32,
    pm_size: u32,
    data: u64,
    wid: u32,
    ea: u32,
    busy: bool,
}

const FREE_SLOT: Slot = Slot {
    entry: None,
    pm: 0,
    pm_size: 0,
    data: 0,
    wid: 0,
    ea: 0,
    busy: false,
};

#[derive(Clone, Copy)]
struct Inst {
    ea: u32,
    nspus: u32,
    is2: bool,
    slots: [Slot; MAX_SLOTS],
}

impl Inst {
    /// The virtual SPU slot `sn` stands for: its own number, and SPU 0 for the sound's extra slot
    /// (`sched::State::audio_slot`), where the policy module's resident state is.
    #[allow(clippy::cast_possible_truncation, reason = "under MAX_SLOTS")]
    const fn lane(&self, sn: usize) -> u32 {
        if (sn as u32) < self.nspus {
            sn as u32
        } else {
            0
        }
    }
}

const FREE_INST: Inst = Inst {
    ea: 0,
    nspus: 0,
    is2: false,
    slots: [FREE_SLOT; MAX_SLOTS],
};

/// Instance `i` here is instance `i` of the scheduler.
static INSTS: Mutex<[Inst; MAX_INST]> = Mutex::new([FREE_INST; MAX_INST]);

/// The request-line watch nodes (#820), one per instance, in place while listed.
struct Watches([std::cell::UnsafeCell<Watch>; MAX_INST]);
// SAFETY: a node is touched only under the lock-line lock (`guest::lockline`).
unsafe impl Sync for Watches {}
static WATCHES: Watches = Watches([const { std::cell::UnsafeCell::new(Watch::new()) }; MAX_INST]);

fn inst(i: usize) -> Inst {
    lock(&INSTS)[i]
}

fn refused(r: Refused) -> i32 {
    match r {
        Refused::Stat => CORE_STAT,
        Refused::Busy => CORE_BUSY,
        Refused::NoMem => CORE_NOMEM,
    }
}

/// Runs `f` with instance `ea` locked (and the registry after it), for a change to admission.
fn with_api(ea: u32, f: impl FnOnce(usize, Inst) -> i32) -> i32 {
    match sched::api_lock(ea) {
        Ok(i) => {
            let r = f(i, inst(i));
            sched::api_unlock(i);
            r
        }
        Err(r) => refused(r),
    }
}

/// As [`with_api`], for workload `wid` of the instance (`CELL_SPURS_CORE_ERROR_SRCH` if it
/// isn't one).
fn with_workload(spurs: u32, wid: u32, f: impl FnOnce(usize, Inst) -> i32) -> i32 {
    if spurs == 0 {
        return CORE_NULL;
    }
    if wid as usize >= MAX_WID {
        return CORE_INVAL;
    }
    with_api(spurs, |i, si| {
        if owned(&lock(&WORKLOADS), wid, si.ea) {
            f(i, si)
        } else {
            CORE_SRCH
        }
    })
}

extern "C" fn commit_hook(line: u32) {
    super::event_flag::line_committed(line);
    sched::line_committed(line);
}

/// An SPU atomic commit wakes event-flag waiters and the instance coordinator on its line.
pub fn install_commit_hook() {
    sys::set_commit_hook(commit_hook);
}

fn initialize(ea: u32, nspus: u32, prefix: [u8; 16], size: u32) -> i32 {
    if nspus == 0 || nspus as usize > MAX_SLOTS {
        return CORE_INVAL;
    }
    let i = match sched::reserve(ea) {
        Ok(i) => i,
        Err(r) => return refused(r),
    };
    let is2 = size == INST2_SIZE;
    {
        let mut t = lock(&INSTS);
        t[i] = Inst {
            ea,
            nspus,
            is2,
            ..FREE_INST
        };
    }
    // The workload table is not wiped: a title may initialise several instances before adding
    // workloads to any.
    guest::fill(ea, 0, size);
    guest::st8(ea + NSPUS, nspus as u8);
    guest::st64(ea + WKL_FLAG, u64::MAX);
    guest::st32(ea + WKL_FLAG_WORD, u32::MAX);
    guest::st8(ea + WKL_FLAG_RECV, 0xFF);
    if is2 {
        // SPU code tests SF1_32_WORKLOADS before it looks a wid >= 16 up.
        guest::st8(ea + FLAGS1, guest::r8(ea + FLAGS1) | SF1_32_WORKLOADS);
    }
    install_commit_hook();
    clear_snrs(ea);
    if !sched::start(i, nspus as usize, is2, &Kernel, Options::from_env()) {
        lock(&INSTS)[i].ea = 0;
        return CORE_NOMEM;
    }
    let name = CStr::from_bytes_until_nul(&prefix)
        .map(CStr::to_string_lossy)
        .unwrap_or_default();
    println!(
        "[cellSpurs] Initialize{} \"{name}\" ea=0x{ea:08X} nSpus={nspus} (real BE instance + kernel poll)",
        if is2 { "2" } else { "" }
    );
    0
}

fn attr_prefix(attr: u32) -> [u8; 16] {
    let mut p = [0u8; 16];
    guest::read(attr + ATTR_PREFIX, &mut p[..15]);
    p
}

pub fn cellSpursInitialize(
    spurs: u32,
    nspus: i32,
    _spu_prio: i32,
    _ppu_prio: i32,
    _exit: u8,
) -> i32 {
    if spurs == 0 {
        return CORE_NULL;
    }
    initialize(spurs, nspus as u32, [0; 16], INST_SIZE)
}

pub fn cellSpursInitializeWithAttribute(spurs: u32, attr: u32) -> i32 {
    if spurs == 0 || attr == 0 {
        return CORE_NULL;
    }
    initialize(
        spurs,
        guest::r32(attr + ATTR_NSPUS),
        attr_prefix(attr),
        INST_SIZE,
    )
}

/// The `CellSpurs2` form (8192 bytes, 32 workloads).
pub fn cellSpursInitializeWithAttribute2(spurs: u32, attr: u32) -> i32 {
    if spurs == 0 || attr == 0 {
        return CORE_NULL;
    }
    if spurs & 0x7F != 0 {
        return CORE_ALIGN;
    }
    if !guest::range_valid(spurs, INST2_SIZE) {
        return CORE_INVAL;
    }
    initialize(
        spurs,
        guest::r32(attr + ATTR_NSPUS),
        attr_prefix(attr),
        INST2_SIZE,
    )
}

pub fn cellSpursFinalize(spurs: u32) -> i32 {
    if spurs == 0 {
        return CORE_NULL;
    }
    let Some(i) = sched::find(spurs) else {
        return CORE_STAT;
    };
    if let Err(r) = sched::stop(i, spurs) {
        // BUSY changes neither admission nor the attached queues.
        return refused(r);
    }
    sys::spurs_policy_release_instance(spurs);
    retire(spurs);
    cancel_attached_queues(spurs);
    lock(&INSTS)[i].ea = 0;
    sched::release(i);
    0
}

/// Drops every workload of a finalised instance.
fn retire(ea: u32) {
    sched::with_registry(|| {
        for w in lock(&WORKLOADS)
            .iter_mut()
            .filter(|w| w.in_use && w.spurs == ea)
        {
            *w = Workload::default();
        }
    });
}

pub fn cellSpursAttributeInitialize(
    attr: u32,
    nspus: i32,
    spu_prio: i32,
    ppu_prio: i32,
    exit: u8,
) -> i32 {
    if attr == 0 {
        return CORE_NULL;
    }
    guest::fill(attr, 0, ATTR_SIZE);
    let n = u32::try_from(nspus)
        .ok()
        .filter(|n| (1..=MAX_SPU).contains(n))
        .unwrap_or(1);
    guest::st32(attr + ATTR_NSPUS, n);
    guest::st32(attr + ATTR_SPU_PRIORITY, spu_prio as u32);
    guest::st32(attr + 0x10, ppu_prio as u32);
    guest::st8(attr + 0x14, exit);
    println!("[cellSpurs] AttributeInitialize(nSpus={nspus})");
    0
}

/// The internal export the SDK's inline `cellSpursAttributeInitialize` calls: (attr,
/// revision, sdkVersion, nSpus, spuPriority, ppuPriority, exitIfNoWork).
pub fn _cellSpursAttributeInitialize(
    attr: u32,
    revision: u32,
    sdk: u32,
    nspus: i32,
    spu_prio: i32,
    ppu_prio: i32,
    exit: u8,
) -> i32 {
    let r = cellSpursAttributeInitialize(attr, nspus, spu_prio, ppu_prio, exit);
    if r == 0 {
        guest::st32(attr, revision);
        guest::st32(attr + 4, sdk);
    }
    r
}

pub fn cellSpursAttributeSetNamePrefix(attr: u32, prefix: u32, size: u32) -> i32 {
    if attr == 0 {
        return CORE_NULL;
    }
    if prefix != 0 && size > 0 {
        let n = size.min(15);
        let mut p = [0u8; 16];
        guest::read(prefix, &mut p[..n as usize]);
        guest::store(attr + ATTR_PREFIX, &p[..15]);
        guest::st32(attr + ATTR_PREFIX_SIZE, n);
    }
    0
}

pub fn cellSpursAttributeSetSpuThreadGroupType(attr: u32, _type: i32) -> i32 {
    if attr == 0 { CORE_NULL } else { 0 }
}

pub fn cellSpursAttributeEnableSpuPrintfIfAvailable(attr: u32) -> i32 {
    if attr == 0 { CORE_NULL } else { 0 }
}

/// The system workload is the firmware's own service work; there is none to run.
pub fn cellSpursAttributeEnableSystemWorkload(
    attr: u32,
    priority: u32,
    _max_spu: u32,
    _preempt: u32,
) -> i32 {
    if attr == 0 || priority == 0 {
        CORE_NULL
    } else if attr & 7 != 0 {
        CORE_ALIGN
    } else {
        0
    }
}

pub fn cellSpursGetNumSpuThread(spurs: u32, out: u32) -> i32 {
    if spurs == 0 || out == 0 {
        return CORE_NULL;
    }
    let Some(i) = sched::find(spurs) else {
        return CORE_STAT;
    };
    guest::st32(out, inst(i).nspus);
    0
}

/// No workload can occupy more than 8 SPUs, and the instance keeps it in a byte.
const fn clamp_contention(c: u32) -> u32 {
    if c > MAX_SPU { MAX_SPU } else { c }
}

pub fn cellSpursSetMaxContention(spurs: u32, wid: u32, max: u32) -> i32 {
    with_workload(spurs, wid, |_, si| {
        let max = clamp_contention(max);
        lock(&WORKLOADS)[wid as usize].max = max;
        guest::line_locked(si.ea, || count_set(si.ea, WKL_MAXCONT, wid, si.is2, max));
        0
    })
}

pub fn cellSpursSetPriorities(spurs: u32, wid: u32, priorities: u32) -> i32 {
    if priorities == 0 {
        return CORE_NULL;
    }
    with_workload(spurs, wid, |_, si| {
        let mut p = [0u8; 8];
        guest::read(priorities, &mut p);
        lock(&WORKLOADS)[wid as usize].priority = p;
        guest::store(si.ea + info_off(wid) + 0x18, &p);
        0
    })
}

// ---- Workloads ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments, reason = "the firmware call")]
pub fn cellSpursAddWorkload(
    spurs: u32,
    wid_out: u32,
    pm: u32,
    size_pm: u32,
    data: u64,
    priority: u32,
    min: u32,
    max: u32,
) -> i32 {
    if spurs == 0 || wid_out == 0 {
        return CORE_NULL;
    }
    let max = clamp_contention(max);
    with_api(spurs, |i, si| {
        let nwid = if si.is2 { MAX_WID as u32 } else { 16 };
        let mut t = lock(&WORKLOADS);
        let Some(wid) = (0..nwid).find(|&w| !t[w as usize].in_use) else {
            return CORE_NOMEM;
        };
        // SAFETY: the API lock is held.
        unsafe { sched::idle_reset(i, Some(wid as usize)) };
        guest::line_locked(spurs, || {
            guest::raw_w8(spurs + ready_off(wid), 0);
            count_set(spurs, WKL_CURCONT, wid, si.is2, 0);
            let s = spurs + signal_off(wid);
            guest::raw_w16(s, guest::r16(s) & !signal_bit(wid));
        });
        let mut prio = [1u8; 8];
        if priority != 0 {
            guest::read(priority, &mut prio);
        }
        t[wid as usize] = Workload {
            in_use: true,
            pm,
            size_pm,
            data,
            spurs,
            priority: prio,
            min,
            max,
            module: Pm::Untried,
            signal: LaneSignal::Unknown,
        };
        drop(t);
        // Publish the workload in the instance, for the game's inlined kernel protocol and
        // the policy module's own DMAs.
        let info = spurs + info_off(wid);
        guest::st64(info, u64::from(pm));
        guest::st64(info + 8, data);
        guest::st32(info + 0x10, size_pm);
        guest::st32(info + 0x14, wid << 24);
        guest::store(info + 0x18, &prio);
        guest::st8(spurs + state_off(wid), 2);
        if wid < 16 {
            guest::st8(
                spurs + WKL_MINCONT + wid,
                if min == 0 { 1 } else { min as u8 },
            );
        }
        guest::line_locked(spurs, || {
            count_set(spurs, WKL_MAXCONT, wid, si.is2, max.max(1))
        });
        guest::st32(
            spurs + WKL_ENABLED,
            guest::r32(spurs + WKL_ENABLED) | enabled_bit(wid),
        );
        guest::st8(spurs + SYSSRV_MSG, 0xFF);
        guest::st32(wid_out, wid);
        println!("[cellSpurs] AddWorkload(wid={wid}, pm=0x{pm:08X}, size={size_pm})");
        0
    })
}

static WA_LOGS: AtomicU32 = AtomicU32::new(0);

fn cstr_at(ea: u32) -> String {
    if ea == 0 {
        return "-".into();
    }
    let b = guest::bytes(ea, 64);
    CStr::from_bytes_until_nul(&b).map_or_else(
        |_| String::from_utf8_lossy(&b).into_owned(),
        |s| s.to_string_lossy().into_owned(),
    )
}

pub fn cellSpursAddWorkloadWithAttribute(spurs: u32, wid: u32, attr: u32) -> i32 {
    if attr == 0 {
        return CORE_NULL;
    }
    let pm = guest::r32(attr + WKATTR_PM);
    let size = guest::r32(attr + WKATTR_SIZE);
    let data = guest::r64(attr + WKATTR_DATA);
    let min = guest::r32(attr + WKATTR_MIN_CONT);
    let max = guest::r32(attr + WKATTR_MAX_CONT);
    if first(&WA_LOGS, 3) {
        let words: Vec<String> = (0..16)
            .map(|k| format!("{:08X}", guest::r32(attr + 4 * k)))
            .collect();
        println!(
            "[cellSpurs] AddWorkloadWA attr=0x{attr:08X} raw: {}",
            words.join(" ")
        );
    }
    println!(
        "[cellSpurs] AddWorkloadWA: pm=0x{pm:08X} size={size} data=0x{data:016X} minC={min} maxC={max} name={}/{}",
        cstr_at(guest::r32(attr + WKATTR_NAME_CLASS)),
        cstr_at(guest::r32(attr + WKATTR_NAME_INST))
    );
    cellSpursAddWorkload(spurs, wid, pm, size, data, attr + WKATTR_PRIORITY, min, max)
}

/// `cellSpursGetWorkloadFlag(spurs, CellSpursWorkloadFlag** flag)`: the flag the PPU stores 0
/// into to make the receiver workload ready.
pub fn cellSpursGetWorkloadFlag(spurs: u32, flag: u32) -> i32 {
    if spurs == 0 || flag == 0 {
        return CORE_NULL;
    }
    guest::st32(flag, spurs + WKL_FLAG);
    0
}

/// Names (or stops naming) the workload a raised flag makes ready; one at a time.
pub fn _cellSpursWorkloadFlagReceiver(spurs: u32, wid: u32, is_set: u32) -> i32 {
    if spurs == 0 {
        return CORE_NULL;
    }
    if spurs & 0x7F != 0 {
        return CORE_ALIGN;
    }
    let is2 = sched::find(spurs).is_some_and(|i| inst(i).is2);
    if wid >= if is2 { MAX_WID as u32 } else { 16 } {
        return CORE_INVAL;
    }
    if guest::r32(spurs + WKL_ENABLED) & enabled_bit(wid) == 0 {
        return CORE_SRCH;
    }
    let set = is_set != 0;
    let rc = guest::line_locked(spurs, || {
        let receiver = guest::r8(spurs + WKL_FLAG_RECV);
        if set && receiver != 0xFF {
            CORE_BUSY
        } else if !set && u32::from(receiver) != wid {
            CORE_PERM
        } else {
            guest::raw_w32(spurs + WKL_FLAG_WORD, u32::MAX);
            guest::raw_w8(spurs + WKL_FLAG_RECV, if set { wid as u8 } else { 0xFF });
            0
        }
    });
    println!(
        "[cellSpurs] WorkloadFlagReceiver(spurs=0x{spurs:08X} wid={wid} set={is_set}) -> 0x{:08X}",
        rc as u32
    );
    rc
}

/// Writes the attribute as the game's SDK lays it out; the ninth argument, maxContention, is
/// in the caller's parameter save area (`r1 + 0x70`).
#[allow(clippy::too_many_arguments, reason = "the firmware call")]
fn workload_attribute(
    attr: u32,
    revision: u32,
    sdk: u32,
    pm: u32,
    size: u32,
    data: u64,
    prio: u32,
    min: u32,
    max: u32,
) -> i32 {
    if attr == 0 {
        return CORE_NULL;
    }
    guest::st32(attr + WKATTR_REVISION, revision);
    guest::st32(attr + WKATTR_SDKVERSION, sdk);
    guest::st32(attr + WKATTR_PM, pm);
    guest::st32(attr + WKATTR_SIZE, size);
    guest::st64(attr + WKATTR_DATA, data);
    let mut p = [0u8; 8];
    if prio != 0 {
        guest::read(prio, &mut p);
    }
    guest::store(attr + WKATTR_PRIORITY, &p);
    guest::st32(attr + WKATTR_MIN_CONT, min);
    guest::st32(attr + WKATTR_MAX_CONT, max);
    for o in [
        WKATTR_NAME_CLASS,
        WKATTR_NAME_INST,
        WKATTR_HOOK,
        WKATTR_HOOK_ARG,
    ] {
        guest::st32(attr + o, 0);
    }
    println!(
        "[cellSpurs] _WorkloadAttributeInitialize(attr=0x{attr:08X} pm=0x{pm:08X} size={size} data=0x{data:X} minC={min} maxC={max})"
    );
    0
}

/// `_cellSpursWorkloadAttributeInitialize`, nine arguments: a context handler.
pub fn workload_attribute_initialize_ctx(c: &mut crate::hle::Ctx) {
    let g = c.gpr;
    let v = guest::r64(g[1] as u32 + 0x70) as u32;
    let max = clamp_contention(v).max(1);
    let r = workload_attribute(
        g[3] as u32,
        g[4] as u32,
        g[5] as u32,
        g[6] as u32,
        g[7] as u32,
        g[8],
        g[9] as u32,
        g[10] as u32,
        max,
    );
    c.gpr[3] = u64::from(r as u32);
}

/// The public form, nine arguments too (maxContention on the stack): a context handler.
pub fn public_workload_attribute_initialize_ctx(c: &mut crate::hle::Ctx) {
    let g = c.gpr;
    let max = guest::r64(g[1] as u32 + 0x70) as u32;
    let r = workload_attribute(
        g[3] as u32,
        g[4] as u32,
        g[5] as u32,
        g[6] as u32,
        g[7] as u32,
        g[8],
        g[9] as u32,
        g[10] as u32,
        max,
    );
    c.gpr[3] = u64::from(r as u32);
}

pub fn cellSpursWorkloadAttributeSetName(attr: u32, class: u32, instance: u32) -> i32 {
    if attr == 0 {
        return CORE_NULL;
    }
    guest::st32(attr + WKATTR_NAME_CLASS, class);
    guest::st32(attr + WKATTR_NAME_INST, instance);
    println!(
        "[cellSpurs] WorkloadAttributeSetName(attr=0x{attr:08X}, \"{}\", \"{}\")",
        cstr_at(class),
        cstr_at(instance)
    );
    0
}

pub fn cellSpursRemoveWorkload(spurs: u32, wid: u32) -> i32 {
    with_workload(spurs, wid, |i, si| {
        // SAFETY: the API lock is held.
        if unsafe { sched::active(i, wid as usize) } != 0 {
            return POLICY_BUSY; // #711: a policy module runs
        }
        if sys::spurs_policy_release_workload(si.ea, wid) != 0 {
            return CORE_BUSY;
        }
        let old = std::mem::take(&mut lock(&WORKLOADS)[wid as usize]);
        if matches!(old.signal, LaneSignal::Read(_)) {
            // They were for this module: the next one waits for its own.
            clear_snrs(si.ea);
        }
        guest::st8(si.ea + state_off(wid), 3);
        guest::st32(
            si.ea + WKL_ENABLED,
            guest::r32(si.ea + WKL_ENABLED) & !enabled_bit(wid),
        );
        println!("[cellSpurs] RemoveWorkload(wid={wid})");
        0
    })
}

// ---- The kernel's guest-memory side ------------------------------------------------------

/// The audio workload (`spurs_mark_audio_workload`): `ea << 32 | wid | 1 << 31`, 0 unknown.
static AUDIO_WKL: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The (instance, slot) this policy-module worker serves.
    static PM_SLOT: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

/// The thread that wrote a finished audio block: on a policy-module worker, marks the
/// workload it runs as the audio one.
#[unsafe(no_mangle)]
pub extern "C" fn spurs_mark_audio_workload() {
    let Some((i, sn)) = PM_SLOT.with(Cell::get) else {
        return;
    };
    let s = inst(i).slots[sn];
    if !s.busy {
        return;
    }
    let v = (u64::from(s.ea) << 32) | u64::from(s.wid) | 0x8000_0000;
    if AUDIO_WKL.swap(v, Ordering::Relaxed) != v {
        println!(
            "[cellSpurs] audio workload: wid {}, first claim on a free policy-module slot{}",
            s.wid,
            if Options::from_env().audio_first {
                ""
            } else {
                " off (SPURS_AUDIO_FIRST=0)"
            }
        );
    }
}

/// The policy module of `w`, looked up once.
fn resolve(wid: u32, w: &mut Workload) -> Option<(Entry, c_int)> {
    match w.module {
        Pm::Found(f, id) => return Some((f, id)),
        Pm::Missing => return None,
        Pm::Untried => {}
    }
    let (fp, found) = sys::find_image(guest::ptr(w.pm), w.size_pm);
    if let Some((f, id)) = found {
        w.module = Pm::Found(f, id);
        println!("[cellSpurs] wid={wid} PM resolved (fp=0x{fp:016X} image={id})");
        return Some((f, id));
    }
    w.module = Pm::Missing;
    println!(
        "[cellSpurs] wid={wid} PM NOT LIFTED (fp=0x{fp:016X} size={}) -- workload will not run",
        w.size_pm
    );
    // SPU_DUMP_MISS=<dir>: the module exactly as fingerprinted.
    if let Some(dir) = std::env::var_os("SPU_DUMP_MISS").filter(|d| !d.is_empty()) {
        let path = std::path::Path::new(&dir).join(format!("spujob_{fp:016X}_{}.bin", w.size_pm));
        if std::fs::write(&path, guest::bytes(w.pm, w.size_pm)).is_ok() {
            println!("[cellSpurs] wid={wid} PM dumped to {}", path.display());
        }
    }
    None
}

/// The scheduler's view of guest memory. Called with the instance lock held, except `run`,
/// `worker_enter`/`exit` and `kernel_enter`.
pub struct Kernel;

impl sched::Host for Kernel {
    fn enabled(&self, i: usize) -> u32 {
        guest::r32(inst(i).ea + WKL_ENABLED)
    }

    fn audio_wid(&self, i: usize) -> Option<u32> {
        let aw = AUDIO_WKL.load(Ordering::Relaxed);
        (aw != 0 && (aw >> 32) as u32 == inst(i).ea).then_some(aw as u32 & 0xFFFF)
    }

    fn claim(&self, i: usize, sn: usize, wid: u32, c: ClaimCtx) -> Admit {
        let si = inst(i);
        let ea = si.ea;
        let mut t = lock(&WORKLOADS);
        if wid as usize >= MAX_WID
            || c.enabled & enabled_bit(wid) == 0
            || guest::r8(ea + state_off(wid)) != 2
            || !owned(&t, wid, ea)
        {
            return Admit::No;
        }
        // Priority zero makes this lane ineligible.
        if guest::r8(ea + info_off(wid) + 0x18 + si.lane(sn)) == 0 {
            return Admit::No;
        }
        let max = count_get(ea, WKL_MAXCONT, wid, si.is2);
        if max == 0 || c.active >= max {
            return Admit::No;
        }
        let w = &mut t[wid as usize];
        let Some(entry) = resolve(wid, w) else {
            return Admit::No;
        };
        let signal = guest::r16(ea + signal_off(wid));
        // The workload flag: the PPU stores 0 into it to make the receiver ready.
        let flagged =
            u32::from(guest::r8(ea + WKL_FLAG_RECV)) == wid && guest::r32(ea + WKL_FLAG_WORD) == 0;
        let rule = Rule::current();
        let admit = rule.admit(
            Kick {
                ready: u32::from(guest::r8(ea + ready_off(wid))),
                active: c.active,
                signalled: signal & signal_bit(wid) != 0,
                flagged,
            },
            Pass {
                kick_pass: c.kick_pass,
                pass_no: c.pass_no,
                idle: c.idle,
            },
        );
        if admit == Admit::No {
            return Admit::No;
        }
        let (pm, size) = (w.pm, w.size_pm);
        let lane = si.lane(sn);
        if lanes_wait()
            && !w.signal.ready(
                lane as usize,
                Instant::now(),
                || reads_snr1(&guest::bytes(pm, size)),
                || snr(ea, lane, 0).is_some(),
            )
        {
            return Admit::No;
        }
        guest::line_locked(ea, || {
            let ready = guest::r8(ea + ready_off(wid));
            if ready != 0 && rule.spends_ready() {
                guest::raw_w8(ea + ready_off(wid), ready - 1);
            }
            let signal = guest::r16(ea + signal_off(wid));
            if signal & signal_bit(wid) != 0 {
                guest::raw_w16(ea + signal_off(wid), signal & !signal_bit(wid));
            }
            if u32::from(guest::r8(ea + WKL_FLAG_RECV)) == wid {
                guest::raw_w32(ea + WKL_FLAG_WORD, u32::MAX);
            }
        });
        let slot = Slot {
            entry: Some(entry),
            pm: w.pm,
            pm_size: w.size_pm,
            data: guest::r64(ea + info_off(wid) + 8),
            wid,
            ea,
            busy: true,
        };
        drop(t);
        lock(&INSTS)[i].slots[sn] = slot;
        admit
    }

    fn contention(&self, i: usize, wid: u32, active: u32) {
        let si = inst(i);
        guest::line_locked(si.ea, || count_set(si.ea, WKL_CURCONT, wid, si.is2, active));
    }

    fn run(&self, i: usize, sn: usize) -> u32 {
        let s = inst(i).slots[sn];
        let polls = s.entry.map_or(0, |(f, id)| {
            crate::spu::dispatch::begin_policy_run();
            sys::run_policy_module(
                f,
                id,
                guest::ptr(s.pm),
                s.pm_size,
                s.data,
                s.wid,
                s.ea,
                inst(i).lane(sn),
            );
            crate::spu::dispatch::policy_polls()
        });
        lock(&INSTS)[i].slots[sn].busy = false;
        polls
    }

    fn worker_enter(&self, i: usize, sn: usize) {
        let _ = crate::thread::thread_started(c"spurs pm");
        PM_SLOT.with(|p| p.set(Some((i, sn))));
        crate::tprof::ps3_tprof_thread(b'S' as std::ffi::c_char, sn as u32);
    }

    fn worker_exit(&self, _i: usize, _sn: usize) {
        PM_SLOT.with(|p| p.set(None));
        crate::tprof::ps3_tprof_thread_exit();
    }

    fn kernel_enter(&self, _i: usize) {
        let _ = crate::thread::thread_started(c"spurs kernel");
    }

    fn request_watch(&self, i: usize, on: bool) {
        let ea = inst(i).ea;
        let w = WATCHES.0[i].get();
        guest::lockline(|| {
            if on {
                sys::watch_add(w, ea & !127, sched::request_watch_fired, i);
            } else {
                sys::watch_remove(w);
            }
        });
    }
}

/// Microseconds on a monotonic clock (diagnostics in the C runtime).
#[unsafe(no_mangle)]
pub extern "C" fn ps3_us_now_dbg() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros() as u64
}

static READY_LOGS: AtomicU32 = AtomicU32::new(0);

/// A test switch's value, read once.
fn switch(cell: &'static OnceLock<Option<u64>>, name: &str) -> Option<u64> {
    *cell.get_or_init(|| std::env::var(name).ok()?.trim().parse().ok())
}

/// `SPURS_READY_LATE_MS=<n>`: the title goes on `n` ms after raising a ready count, so the lanes
/// always start first. With `SPURS_LANE_SIGNAL=0` (lanes don't wait for their SNR1) it provokes
/// the freeze [`LaneSignal`] is there for.
fn late_ready() {
    static MS: OnceLock<Option<u64>> = OnceLock::new();
    if let Some(ms) = switch(&MS, "SPURS_READY_LATE_MS") {
        std::thread::sleep(Duration::from_millis(ms));
    }
}

fn lanes_wait() -> bool {
    static ON: OnceLock<Option<u64>> = OnceLock::new();
    switch(&ON, "SPURS_LANE_SIGNAL") != Some(0)
}

pub fn cellSpursReadyCountStore(spurs: u32, wid: u32, value: u32) -> i32 {
    let rc = with_workload(spurs, wid, |_, si| {
        guest::st8(si.ea + ready_off(wid), value as u8);
        let n = READY_LOGS.fetch_add(1, Ordering::Relaxed);
        if n < 32 {
            println!("[cellSpurs] ReadyCountStore(wid={wid}, value={value})");
        } else if n == 32 {
            println!("[cellSpurs] ReadyCountStore further logs suppressed");
        }
        0
    });
    late_ready();
    rc
}

fn ready_exchange(spurs: u32, wid: u32, old: u32, compare: Option<u32>, value: u32) -> i32 {
    if old == 0 {
        return CORE_NULL;
    }
    with_workload(spurs, wid, |_, si| {
        let a = si.ea + ready_off(wid);
        let previous = guest::line_locked(si.ea, || {
            let p = guest::r8(a);
            if compare.is_none_or(|c| u32::from(p) == c) {
                guest::raw_w8(a, value as u8);
            }
            p
        });
        guest::st32(old, u32::from(previous));
        0
    })
}

pub fn cellSpursReadyCountSwap(spurs: u32, wid: u32, old: u32, value: u32) -> i32 {
    ready_exchange(spurs, wid, old, None, value)
}

pub fn cellSpursReadyCountCompareAndSwap(
    spurs: u32,
    wid: u32,
    old: u32,
    compare: u32,
    value: u32,
) -> i32 {
    ready_exchange(spurs, wid, old, Some(compare), value)
}

/// Work is admitted only by the coordinator: a wake resets every idle back-off.
pub fn cellSpursWakeUp(spurs: u32) -> i32 {
    if spurs == 0 {
        return CORE_NULL;
    }
    with_api(spurs, |i, _| {
        // SAFETY: the API lock is held.
        unsafe { sched::idle_reset(i, None) };
        0
    })
}

static IDLE_LOGS: AtomicU32 = AtomicU32::new(0);

pub fn cellSpursRequestIdleSpu(spurs: u32, wid: u32, count: u32) -> i32 {
    if wid >= 16 && spurs != 0 {
        return CORE_INVAL;
    }
    with_workload(spurs, wid, |_, si| {
        // A CellSpurs2 has the ready counts of workloads 16 to 31 there.
        if si.is2 {
            return CORE_STAT;
        }
        guest::st8(si.ea + WKL_IDLE2 + wid, count as u8);
        if first(&IDLE_LOGS, 8) {
            println!("[cellSpurs] RequestIdleSpu(spurs=0x{spurs:08X} wid={wid} count={count})");
        }
        0
    })
}

/// #711: stops new admissions of the workload (requests dropped, state 3, enabled bit clear);
/// policy modules already running finish.
pub fn cellSpursShutdownWorkload(spurs: u32, wid: u32) -> i32 {
    with_workload(spurs, wid, |_, si| {
        let ea = si.ea;
        guest::line_locked(ea, || {
            guest::raw_w8(ea + ready_off(wid), 0);
            let s = ea + signal_off(wid);
            guest::raw_w16(s, guest::r16(s) & !signal_bit(wid));
        });
        guest::st8(ea + state_off(wid), 3);
        guest::st32(
            ea + WKL_ENABLED,
            guest::r32(ea + WKL_ENABLED) & !enabled_bit(wid),
        );
        0
    })
}

pub fn cellSpursWaitForWorkloadShutdown(spurs: u32, wid: u32) -> i32 {
    if spurs == 0 {
        return CORE_NULL;
    }
    if wid as usize >= MAX_WID {
        return CORE_INVAL;
    }
    let i = match sched::api_lock(spurs) {
        Ok(i) => i,
        Err(r) => return refused(r),
    };
    if !owned(&lock(&WORKLOADS), wid, inst(i).ea) {
        sched::api_unlock(i);
        return CORE_SRCH;
    }
    // Returns with both locks released.
    if sched::wait_idle(i, wid as usize, sched::shutdown_limit()) {
        0
    } else {
        println!(
            "[cellSpurs] WaitForWorkloadShutdown(wid={wid}): a policy module still runs after {} ms",
            sched::shutdown_limit().as_millis()
        );
        POLICY_BUSY
    }
}

static WINFO_LOGS: AtomicU32 = AtomicU32::new(0);

/// Fills the guest `CellSpursWorkloadInfo` (big-endian, 32-bit pointers).
pub fn cellSpursGetWorkloadInfo(spurs: u32, wid: u32, info: u32) -> i32 {
    if first(&WINFO_LOGS, 8) {
        println!("[cellSpurs] GetWorkloadInfo(wid={wid} info=0x{info:08X})");
    }
    if spurs == 0 || info == 0 {
        return CORE_NULL;
    }
    let Some(w) = lock(&WORKLOADS)
        .get(wid as usize)
        .copied()
        .filter(|w| w.in_use && w.spurs == spurs)
    else {
        return CORE_INVAL;
    };
    guest::fill(info, 0, 0x30);
    guest::st64(info, w.data);
    guest::store(info + 8, &w.priority);
    guest::st32(info + 0x10, w.pm);
    guest::st32(info + 0x14, w.size_pm);
    let is2 = sched::find(spurs).is_some_and(|i| inst(i).is2);
    guest::st8(info + 0x20, count_get(spurs, WKL_CURCONT, wid, is2) as u8);
    guest::st8(info + 0x21, w.min as u8);
    guest::st8(info + 0x22, w.max as u8);
    guest::st8(info + 0x23, guest::r8(spurs + ready_off(wid)));
    // idleSpuRequest; a CellSpurs2 uses those bytes for its second ready counts.
    guest::st8(
        info + 0x24,
        if is2 {
            0
        } else {
            guest::r8(spurs + WKL_IDLE2 + wid)
        },
    );
    guest::st8(
        info + 0x25,
        u8::from(guest::r16(spurs + signal_off(wid)) & signal_bit(wid) != 0),
    );
    0
}

static INFO_LOGS: AtomicU32 = AtomicU32::new(0);

pub fn cellSpursGetInfo(spurs: u32, info: u32) -> i32 {
    if first(&INFO_LOGS, 4) {
        println!("[cellSpurs] GetInfo(spurs=0x{spurs:08X} info=0x{info:08X})");
    }
    if info != 0 {
        let n = sched::find(spurs).map_or(1, |i| inst(i).nspus);
        guest::st32(info, n);
        guest::fill(info + 4, 0, 0x24);
        // spuThreads[8]: no real SPU threads under HLE SPURS, but titles address them (one
        // writes each one's SNR1 with its index): ids `sys_spu_thread_write_snr` recognises.
        for k in 0..8 {
            guest::st32(
                info + 0x28 + 4 * k,
                if k < n { spu_tid(spurs, k) } else { 0 },
            );
        }
    }
    0
}

// ---- Signal-notification values of the virtual SPUs --------------------------------------

#[derive(Clone, Copy)]
struct Snr {
    spurs: u32,
    val: [[Option<u32>; 2]; 8],
}

static SNRS: Mutex<[Snr; 4]> = Mutex::new(
    [Snr {
        spurs: 0,
        val: [[None; 2]; 8],
    }; 4],
);

fn spu_tid(spurs: u32, spu: u32) -> u32 {
    let mut t = lock(&SNRS);
    t.iter_mut()
        .enumerate()
        .find(|(_, e)| e.spurs == spurs || e.spurs == 0)
        .map_or(0x7E00_0300 | (spu & 0xFF), |(k, e)| {
            e.spurs = spurs;
            0x7E00_0000 | ((k as u32) << 8) | (spu & 0xFF)
        })
}

/// `sys_spu_thread_write_snr` on a virtual SPU's id: 1 when it was one.
#[unsafe(no_mangle)]
pub extern "C" fn spurs_hle_write_snr(tid: u32, num: u32, val: u32) -> c_int {
    if tid & 0xFFFF_F000 != 0x7E00_0000 || num > 1 {
        return 0;
    }
    let (k, spu) = (((tid >> 8) & 0xF) as usize, (tid & 0xFF) as usize);
    let mut t = lock(&SNRS);
    let Some(e) = t.get_mut(k).filter(|_| spu < 8) else {
        return 0;
    };
    e.val[spu][num as usize] = Some(val);
    println!(
        "[cellSpurs] SNR{} of SPURS 0x{:08X} spu {spu} <- 0x{val:X}",
        num + 1,
        e.spurs
    );
    1
}

fn snr(spurs: u32, spu: u32, num: u32) -> Option<u32> {
    let t = lock(&SNRS);
    let e = t.iter().find(|e| e.spurs == spurs)?;
    *e.val.get(spu as usize)?.get(num as usize)?
}

/// Forgets what an earlier instance at `spurs` was given.
fn clear_snrs(spurs: u32) {
    if let Some(e) = lock(&SNRS).iter_mut().find(|e| e.spurs == spurs) {
        e.val = [[None; 2]; 8];
    }
}

/// The SNR value a virtual SPU was given: 1 and `*out` when there is one.
///
/// # Safety
/// `out` is valid for a write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spurs_hle_get_snr(spurs: u32, spu: u32, num: u32, out: *mut u32) -> c_int {
    match snr(spurs, spu, num) {
        Some(v) if !out.is_null() => {
            // SAFETY: the caller's contract.
            unsafe { *out = v };
            1
        }
        _ => 0,
    }
}

static EXC_LOGS: AtomicU32 = AtomicU32::new(0);

pub fn cellSpursSetExceptionEventHandler(spurs: u32, handler: u32, _arg: u32) -> i32 {
    if first(&EXC_LOGS, 4) {
        println!(
            "[cellSpurs] SetExceptionEventHandler(spurs=0x{spurs:08X} handler=0x{handler:08X})"
        );
    }
    0
}

pub fn cellSpursSetGlobalExceptionEventHandler(_spurs: u32, _handler: u32, _arg: u32) -> i32 {
    0
}

// ---- Attached lv2 event queues -----------------------------------------------------------

const MAX_QUEUES: usize = 8;

struct Queues {
    /// (queue, the instance that attached it; 0 from before owners were tracked).
    attached: Vec<(u32, u32)>,
    /// SPU user-event port -> lv2 queue, for SPU code under SPURS (no lv2 thread group holds
    /// the binding).
    ports: [u32; 64],
}

static QUEUES: RwLock<Queues> = RwLock::new(Queues {
    attached: Vec::new(),
    ports: [0; 64],
});

/// The queues attached (by job chains' completions, too).
pub fn attached_queues() -> Vec<u32> {
    QUEUES
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .attached
        .iter()
        .map(|q| q.0)
        .collect()
}

/// The lv2 queue bound to SPU event `port` under SPURS, 0 for none.
#[unsafe(no_mangle)]
pub extern "C" fn spurs_port_queue(port: u32) -> u32 {
    let q = QUEUES
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    q.ports.get(port as usize).copied().unwrap_or(0)
}

/// Cancels the queues the finalised instance attached, releasing their receivers; another
/// instance's stay.
fn cancel_attached_queues(spurs: u32) {
    let mut q = QUEUES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Queues { attached, ports } = &mut *q;
    attached.retain(|&(id, owner)| {
        if spurs == 0 || owner == 0 || owner == spurs {
            ports.iter_mut().filter(|p| **p == id).for_each(|p| *p = 0);
            sys::sys_event_queue_cancel_by_id(id);
            false
        } else {
            true
        }
    });
}

pub fn cellSpursAttachLv2EventQueue(spurs: u32, queue: u32, port: u32, dynamic: i32) -> i32 {
    if spurs == 0 || port == 0 {
        return CORE_NULL;
    }
    let mut q = QUEUES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if queue != 0 && q.attached.len() < MAX_QUEUES {
        // A finalize may have cancelled it; attaching gives it a producer again.
        sys::sys_event_queue_uncancel_by_id(queue);
        if !q.attached.iter().any(|a| a.0 == queue) {
            q.attached.push((queue, spurs));
        }
    }
    // Static: the caller names the port. Dynamic: a free one, 0x10..0x3F first.
    let p = if dynamic != 0 {
        let Some(p) = (0x10..64).chain(0..0x10).find(|&p| q.ports[p] == 0) else {
            return CORE_BUSY;
        };
        guest::st8(port, p as u8);
        p
    } else {
        let p = usize::from(guest::r8(port));
        if p >= 64 {
            return CORE_INVAL;
        }
        if q.ports[p] != 0 {
            return CORE_BUSY;
        }
        p
    };
    q.ports[p] = queue;
    println!(
        "[cellSpurs] AttachLv2EventQueue(queue={queue}) port={p}{}",
        if dynamic != 0 { " (dynamic)" } else { "" }
    );
    0
}

pub fn cellSpursDetachLv2EventQueue(spurs: u32, port: u8) -> i32 {
    if spurs == 0 {
        return CORE_NULL;
    }
    if let Some(p) = QUEUES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .ports
        .get_mut(usize::from(port))
    {
        *p = 0;
    }
    println!("[cellSpurs] DetachLv2EventQueue(port={port})");
    0
}

/// Whether `spurs` is an initialised instance.
pub fn is_instance(spurs: u32) -> bool {
    sched::find(spurs).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workload_fields_of_both_sets() {
        assert_eq!((ready_off(3), ready_off(19)), (3, 0x13));
        assert_eq!((state_off(3), state_off(19)), (0x83, 0xC3));
        assert_eq!((info_off(1), info_off(17)), (0xB20, 0x1020));
        assert_eq!(
            (signal_off(5), signal_off(21), signal_bit(21)),
            (0x70, 0x78, 0x0400)
        );
        guest::reset();
        count_set(0x100, WKL_MAXCONT, 2, true, 5);
        count_set(0x100, WKL_MAXCONT, 18, true, 7);
        assert_eq!(guest::r8(0x152), 0x75);
        assert_eq!(
            (
                count_get(0x100, WKL_MAXCONT, 2, true),
                count_get(0x100, WKL_MAXCONT, 18, true)
            ),
            (5, 7)
        );
    }

    #[test]
    fn a_lane_waits_for_the_snr_its_module_reads() {
        assert!(reads_snr1(&[0x40, 0x20, 0, 0, 0x01, 0xA0, 0x01, 0xD1]));
        assert!(!reads_snr1(&[
            0x01, 0xA0, 0x00, 0x02, 0x01, 0xA0, 0x02, 0x51
        ])); // other channels
        let t = Instant::now();
        let mut s = LaneSignal::default();
        assert!(
            !s.ready(0, t, || true, || false),
            "started before the title's write"
        );
        assert!(s.ready(0, t, || unreachable!(), || true));
        let late = t + SIGNAL_GRACE;
        assert!(
            !s.ready(3, late, || unreachable!(), || false),
            "lane 0's wait is not lane 3's"
        );
        assert!(
            s.ready(3, late + SIGNAL_GRACE, || unreachable!(), || false),
            "a title that writes none"
        );
        assert!(s.ready(3, late, || unreachable!(), || false));
        let mut s = LaneSignal::default();
        assert!(
            s.ready(0, t, || false, || false),
            "a module that reads none"
        );
    }

    #[test]
    fn a_new_instance_forgets_the_old_ones_snrs() {
        let tid = spu_tid(0x5_0000, 2);
        assert_eq!(spurs_hle_write_snr(tid, 0, 2), 1);
        assert_eq!(snr(0x5_0000, 2, 0), Some(2));
        clear_snrs(0x5_0000);
        assert_eq!(snr(0x5_0000, 2, 0), None);
    }

    #[test]
    fn snr_ids_round_trip() {
        let tid = spu_tid(0x4_0000, 3);
        assert_eq!(tid & 0xFFFF_F0FF, 0x7E00_0003);
        assert_eq!(spurs_hle_write_snr(tid, 0, 0x55), 1);
        let mut v = 0;
        // SAFETY: a local out-parameter.
        assert_eq!(unsafe { spurs_hle_get_snr(0x4_0000, 3, 0, &raw mut v) }, 1);
        assert_eq!(v, 0x55);
        assert_eq!(spurs_hle_write_snr(0x1234, 0, 1), 0);
    }

    #[test]
    fn attribute_round_trips_nspus_and_prefix() {
        guest::reset();
        let a = 0x2000;
        assert_eq!(
            _cellSpursAttributeInitialize(a, 2, 0x47_0000, 5, 100, 200, 0),
            0
        );
        guest::write(0x3000, b"audio\0");
        assert_eq!(cellSpursAttributeSetNamePrefix(a, 0x3000, 5), 0);
        assert_eq!(guest::r32(a + ATTR_NSPUS), 5);
        assert_eq!(&attr_prefix(a)[..6], b"audio\0");
        assert_eq!(cellSpursAttributeInitialize(a, 99, 0, 0, 0), 0);
        assert_eq!(guest::r32(a + ATTR_NSPUS), 1);
    }

    /// More than there are SPUs means as many as there are, not one.
    #[test]
    fn no_limit_on_contention_is_all_the_spus() {
        for (asked, max) in [(0, 1), (3, 3), (16, MAX_SPU)] {
            guest::reset();
            let mut c = crate::hle::Ctx::zeroed();
            c.gpr[1] = 0x8000;
            guest::st64(0x8070, asked);
            for (r, v) in [(3, 0x2000), (4, 1), (6, 0x3000), (7, 16), (10, 1)] {
                c.gpr[r] = v;
            }
            workload_attribute_initialize_ctx(&mut c);
            assert_eq!(c.gpr[3], 0);
            let w = |max| {
                guest::reset();
                workload_attribute(0x2000, 1, 0, 0x3000, 16, 0, 0, 1, max);
                guest::bytes(0x2000, 64)
            };
            let got = guest::bytes(0x2000, 64);
            assert_eq!(got, w(max), "{asked}");
        }
    }

    #[test]
    fn ports_static_and_dynamic() {
        guest::reset();
        guest::raw_w8(0x500, 2);
        assert_eq!(cellSpursAttachLv2EventQueue(0x9_0000, 7, 0x500, 0), 0);
        assert_eq!(spurs_port_queue(2), 7);
        assert_eq!(
            cellSpursAttachLv2EventQueue(0x9_0000, 8, 0x500, 0),
            CORE_BUSY
        );
        assert_eq!(cellSpursAttachLv2EventQueue(0x9_0000, 8, 0x501, 1), 0);
        assert_eq!(guest::r8(0x501), 0x10);
        cancel_attached_queues(0x9_0000);
        assert_eq!((spurs_port_queue(2), spurs_port_queue(0x10)), (0, 0));
    }
}
