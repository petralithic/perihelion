//! `CellSpursEventFlag`: the 128-byte big-endian flag in guest memory that SPU tasks update
//! with GETLLAR/PUTLLC, and the PPU side of it (initialise, set, wait, clear).
//!
//! The flag is the guest's; a host side table keyed by its address adds only the lock and
//! condition variable PPU waiters sleep on. Every PPU read-modify-write of the flag holds the
//! lock-line lock for its whole span ([`guest::line_locked`]), or an SPU PUTLLC landing between
//! the read and the write would be undone and a registered wait lost.
//!
//! Ported from ps3recomp's `libs/spurs/cellSpurs.c`, MIT, see CREDITS.md.

use std::sync::atomic::{AtomicI64, AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use super::{TASK_ALIGN, TASK_BUSY, TASK_NOMEM, TASK_NULL, TASK_STAT, env_on, first, guest, sys};

// The flag's layout (offsets into the 128 bytes).
const EVENTS: u32 = 0x00; // be u16
const SPU_PENDING_RECV: u32 = 0x02; // be u16
const SPU_USED_SLOTS: u32 = 0x08; // be u16, slot s is bit 0x8000 >> s
const SPU_WAIT_MODE: u32 = 0x0A; // be u16, 1 = AND
const IS_IWL: u32 = 0x0D;
const DIRECTION: u32 = 0x0E;
const CLEAR_MODE: u32 = 0x0F;
const SPU_WAIT_MASK: u32 = 0x10; // be u16 [16]
const PENDING_RECV_EVT: u32 = 0x30; // be u16 [16]
const WAITING_TASK: u32 = 0x50; // u8 [16]
const ADDR: u32 = 0x70; // be u64, the taskset
const SIZE: u32 = 0x80;

pub const CLEAR_AUTO: u8 = 0;
pub const MODE_AND: u32 = 1;
const MAX_FLAGS: usize = 64;

struct Sync {
    ea: AtomicU32,
    lock: Mutex<()>,
    cv: Condvar,
    /// Sets so far, changed under `lock`: what a wait on no bits sleeps for.
    sets: AtomicU32,
}

static SYNCS: [Sync; MAX_FLAGS] = [const {
    Sync {
        ea: AtomicU32::new(0),
        lock: Mutex::new(()),
        cv: Condvar::new(),
        sets: AtomicU32::new(0),
    }
}; MAX_FLAGS];
/// Serialises allocating and freeing table slots.
static ALLOC: Mutex<()> = Mutex::new(());
/// PPU threads inside [`cellSpursEventFlagWait`]: a commit to a flag's line wakes them only
/// while there are any.
static PPU_WAITERS: AtomicI64 = AtomicI64::new(0);

fn guard(s: &Sync) -> MutexGuard<'_, ()> {
    s.lock.lock().unwrap_or_else(PoisonError::into_inner)
}

fn find(ea: u32) -> Option<&'static Sync> {
    SYNCS.iter().find(|s| s.ea.load(Ordering::Acquire) == ea)
}

fn alloc(ea: u32) -> Option<&'static Sync> {
    let _a = ALLOC.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(s) = find(ea) {
        return Some(s);
    }
    super::install_commit_hook();
    let s = SYNCS.iter().find(|s| s.ea.load(Ordering::Acquire) == 0)?;
    s.ea.store(ea, Ordering::Release);
    Some(s)
}

fn free(ea: u32) {
    let _a = ALLOC.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(s) = find(ea) {
        s.ea.store(0, Ordering::Release);
    }
}

/// The flag's slot; one touched before its Initialize (another init path) gets one too.
fn get(ea: u32) -> Option<&'static Sync> {
    find(ea).or_else(|| {
        let s = alloc(ea);
        if s.is_some() {
            eprintln!("[cellSpurs] event flag 0x{ea:08X} used before Initialize -- sync slot auto-allocated");
        }
        s
    })
}

/// A write committed to `line`: wakes PPU waiters on a flag in it. The SPU sets a flag with
/// GETLLAR/PUTLLC, which never touched the waiter's condition variable.
pub fn line_committed(line: u32) {
    if PPU_WAITERS.load(Ordering::Acquire) == 0 {
        return;
    }
    for s in &SYNCS {
        let ea = s.ea.load(Ordering::Acquire);
        if ea != 0 && ea & !127 == line {
            // Under the waiter's lock, so the wake can't fall between its check and its sleep.
            let _g = guard(s);
            s.cv.notify_all();
        }
    }
}

/// The Set protocol on the guest flag, as the real kernel does it: satisfies registered SPU
/// task wait slots, hands each its received events, clears consumed bits under AUTO, then
/// wakes the tasks. PPU waiters poll the events word, so no PPU wait slot is written.
fn set_locked(ea: u32, bits: u16) {
    let (pending, taskset, tasks) = guest::line_locked(ea, || {
        let r16 = |o: u32| guest::r16(ea + o);
        let mut events = r16(EVENTS);
        let used = r16(SPU_USED_SLOTS) & !r16(SPU_PENDING_RECV);
        let wait_mode = r16(SPU_WAIT_MODE);
        let mut to_clear = 0u16;
        let mut pending = 0u16;
        for s in 0..16u32 {
            let bit = 0x8000u16 >> s;
            if used & bit == 0 {
                continue;
            }
            let mask = r16(SPU_WAIT_MASK + 2 * s);
            let rel = (events | bits) & mask;
            let and = wait_mode & bit != 0;
            // As libsre: an empty mask is satisfied by any Set.
            if mask & !rel == 0 || (!and && rel != 0) {
                to_clear |= rel;
                pending |= bit;
                guest::raw_w16(ea + PENDING_RECV_EVT + 2 * s, rel);
            }
        }
        events |= bits;
        if pending != 0 {
            guest::raw_w16(ea + SPU_PENDING_RECV, r16(SPU_PENDING_RECV) | pending);
        }
        if guest::r8(ea + CLEAR_MODE) == CLEAR_AUTO {
            events &= !to_clear;
        }
        guest::raw_w16(ea + EVENTS, events);
        // The waiting tasks as of this Set: once the first is signalled, the slots may change
        // hands.
        let mut tasks = [0u8; 16];
        guest::read(ea + WAITING_TASK, &mut tasks);
        (pending, guest::r64(ea + ADDR) as u32, tasks)
    });
    for (s, &task) in tasks.iter().enumerate() {
        if pending & (0x8000 >> s) != 0 {
            sys::spu_taskset_signal_task(taskset, u32::from(task));
        }
    }
    deliver(ea, bits, pending);
}

static WAKE_LOGS: AtomicU32 = AtomicU32::new(0);

/// The flag sits 0x80 past the wait object its SPU tasks park on: hand them the bits, and wake
/// a parked task when no slot was satisfied (SPU-to-SPU flags whose waiters park instead of
/// registering a slot).
fn deliver(ea: u32, bits: u16, pending: u16) {
    if ea <= 0x80 {
        return;
    }
    let obj = ea - 0x80;
    if env_on("SPURS_EF_OBJ_DELIVER") {
        guest::st16(obj, bits);
        for s in 0..16 {
            guest::st16(obj + 0x30 + 2 * s, bits);
        }
    }
    sys::spu_ef_bits_post(obj, bits);
    if pending == 0 && env_on("SPURS_EF_WAKE_PARKED") && guest::r8(ea + DIRECTION) == 2 {
        let ts = guest::r64(ea + ADDR) as u32;
        let woke = sys::spu_taskset_signal_parked_obj(ts, obj) != 0
            || sys::spu_taskset_signal_parked_obj(ts, 0) != 0;
        if !woke {
            sys::spu_taskset_latch_wake(ts);
        }
        if first(&WAKE_LOGS, 12) {
            eprintln!(
                "[cellSpurs] EventFlagSet 0x{ea:08X} bits=0x{bits:04X}: no slot, parked wake {}",
                if woke { "sent" } else { "latched" }
            );
        }
    }
}

fn set(sync: &Sync, ea: u32, bits: u16) {
    let _g = guard(sync);
    set_locked(ea, bits);
    sync.sets.fetch_add(1, Ordering::Relaxed);
    sync.cv.notify_all();
}

/// An SPU task's set (the taskset syscall).
#[unsafe(no_mangle)]
pub extern "C" fn spurs_ef_set_from_spu(flag: u32, bits: u16) {
    if let Some(s) = get(flag) {
        set(s, flag, bits);
    }
}

/// Sets `bits` on the flag at `ea` (the Edge zlib queue's completion).
pub fn set_bits(ea: u32, bits: u16) {
    if ea != 0
        && let Some(s) = get(ea)
    {
        set(s, ea, bits);
    }
}

pub fn cellSpursEventFlagInitialize(taskset: u32, flag: u32, clear: u32, direction: u32) -> i32 {
    if flag == 0 {
        return TASK_NULL;
    }
    if flag & 0x7F != 0 {
        return TASK_ALIGN;
    }
    free(flag);
    guest::fill(flag, 0, SIZE);
    guest::st8(flag + DIRECTION, direction as u8);
    guest::st8(flag + CLEAR_MODE, clear as u8);
    guest::st8(flag + IS_IWL, 0);
    guest::st64(flag + ADDR, u64::from(taskset));
    if alloc(flag).is_none() {
        return TASK_NOMEM;
    }
    println!(
        "[cellSpurs] EventFlagInitialize(flag=0x{flag:08X} taskset=0x{taskset:08X} clear={clear} dir={direction})"
    );
    0
}

pub fn _cellSpursEventFlagInitialize(
    _spurs: u32,
    taskset: u32,
    flag: u32,
    clear: u32,
    direction: u32,
) -> i32 {
    cellSpursEventFlagInitialize(taskset, flag, clear, direction)
}

pub fn cellSpursEventFlagAttachLv2EventQueue(flag: u32) -> i32 {
    if flag == 0 {
        return TASK_NULL;
    }
    println!("[cellSpurs] EventFlagAttachLv2EventQueue(flag=0x{flag:08X})");
    0
}

pub fn cellSpursEventFlagDetachLv2EventQueue(flag: u32) -> i32 {
    if flag == 0 {
        return TASK_NULL;
    }
    println!("[cellSpurs] EventFlagDetachLv2EventQueue(flag=0x{flag:08X})");
    0
}

static SET_LOGS: AtomicU32 = AtomicU32::new(0);

pub fn cellSpursEventFlagSet(flag: u32, bits: u16) -> i32 {
    if flag == 0 {
        return TASK_NULL;
    }
    let Some(s) = get(flag) else { return TASK_STAT };
    let n = SET_LOGS.fetch_add(1, Ordering::Relaxed);
    if n < 40 || n.is_multiple_of(1000) {
        println!("[cellSpurs] EventFlagSet(flag=0x{flag:08X} bits=0x{bits:04X}) #{n}");
    }
    set(s, flag, bits);
    0
}

fn met(current: u16, pattern: u16, mode: u32) -> bool {
    if mode == MODE_AND {
        current & pattern == pattern
    } else {
        current & pattern != 0
    }
}

/// Hands back the received bits and consumes them under AUTO clear, from the
/// current word: bits an SPU set since `current` was read survive.
fn received(flag: u32, bits: u32, current: u16, pattern: u16) {
    let got = current & pattern;
    guest::st16(bits, got);
    if guest::r8(flag + CLEAR_MODE) == CLEAR_AUTO {
        guest::line_locked(flag, || {
            guest::raw_w16(flag + EVENTS, guest::r16(flag + EVENTS) & !got);
        });
    }
}

static BLOCK_LOGS: AtomicU32 = AtomicU32::new(0);
static WAKE_WAIT_LOGS: AtomicU32 = AtomicU32::new(0);

/// Blocks until the pattern is met in the guest flag. A wait no SPU satisfies is a real
/// deadlock and presents as one: a report each second naming the flag.
pub fn cellSpursEventFlagWait(flag: u32, bits: u32, mode: u32) -> i32 {
    if flag == 0 || bits == 0 {
        return TASK_NULL;
    }
    let Some(s) = get(flag) else { return TASK_STAT };
    let pattern = guest::r16(bits);
    let mut g = guard(s);
    PPU_WAITERS.fetch_add(1, Ordering::AcqRel);
    let mut waits = 0u32;
    // An OR wait on no bits is never met, but any Set ends it (libsre's Set satisfies an empty
    // mask). An SPU's own Set shows only as a change of the events.
    let start = (s.sets.load(Ordering::Relaxed), guest::r16(flag + EVENTS));
    let current = loop {
        let current = guest::r16(flag + EVENTS);
        let set_since = || (s.sets.load(Ordering::Relaxed), current) != start;
        if met(current, pattern, mode) || (pattern == 0 && set_since()) {
            break current;
        }
        let (ng, t) =
            s.cv.wait_timeout(g, Duration::from_millis(2))
                .unwrap_or_else(PoisonError::into_inner);
        g = ng;
        if t.timed_out() {
            waits += 1;
            if waits.is_multiple_of(500) && first(&BLOCK_LOGS, 24) {
                eprintln!(
                    "[cellSpurs] EventFlagWait BLOCKED {}s on pattern 0x{pattern:04X} (mode={}, bits=0x{current:04X}) flagEA=0x{flag:08X} -- waiting for an SPU workload to cellSpursEventFlagSet it",
                    waits / 500,
                    if mode == MODE_AND { "AND" } else { "OR" }
                );
            }
        }
    };
    PPU_WAITERS.fetch_sub(1, Ordering::AcqRel);
    if first(&WAKE_WAIT_LOGS, 40) {
        eprintln!(
            "[cellSpurs] EventFlagWait WAKE flagEA=0x{flag:08X} pattern=0x{pattern:04X} got=0x{current:04X} (waits={waits})"
        );
    }
    received(flag, bits, current, pattern);
    drop(g);
    0
}

pub fn cellSpursEventFlagTryWait(flag: u32, bits: u32, mode: u32) -> i32 {
    if flag == 0 || bits == 0 {
        return TASK_NULL;
    }
    let Some(s) = get(flag) else { return TASK_STAT };
    let pattern = guest::r16(bits);
    let _g = guard(s);
    let current = guest::r16(flag + EVENTS);
    if !met(current, pattern, mode) {
        return TASK_BUSY;
    }
    received(flag, bits, current, pattern);
    0
}

pub fn cellSpursEventFlagClear(flag: u32, bits: u16) -> i32 {
    if flag == 0 {
        return TASK_NULL;
    }
    let Some(s) = get(flag) else { return TASK_STAT };
    let _g = guard(s);
    guest::line_locked(flag, || {
        guest::raw_w16(flag + EVENTS, guest::r16(flag + EVENTS) & !bits);
    });
    0
}

pub fn cellSpursEventFlagGetDirection(flag: u32, direction: u32) -> i32 {
    if flag == 0 || direction == 0 {
        return TASK_NULL;
    }
    guest::st32(direction, u32::from(guest::r8(flag + DIRECTION)));
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    const TS: u32 = 0x8000;
    const F: u32 = 0x1_0000;

    #[test]
    fn set_satisfies_slots_and_auto_clears() {
        guest::reset();
        assert_eq!(
            cellSpursEventFlagInitialize(TS, F, u32::from(CLEAR_AUTO), 1),
            0
        );
        // Slot 0: AND on 0x0003; slot 1: OR on 0x0010.
        guest::raw_w16(F + SPU_USED_SLOTS, 0xC000);
        guest::raw_w16(F + SPU_WAIT_MODE, 0x8000);
        guest::raw_w16(F + SPU_WAIT_MASK, 0x0003);
        guest::raw_w16(F + SPU_WAIT_MASK + 2, 0x0010);
        assert_eq!(cellSpursEventFlagSet(F, 0x0001), 0);
        assert_eq!(guest::r16(F + SPU_PENDING_RECV), 0);
        assert_eq!(guest::r16(F + EVENTS), 0x0001);
        assert_eq!(cellSpursEventFlagSet(F, 0x0012), 0);
        // Slot 0 got 0x0003 (AND met), slot 1 got 0x0010; consumed bits cleared.
        assert_eq!(guest::r16(F + SPU_PENDING_RECV), 0xC000);
        assert_eq!(guest::r16(F + PENDING_RECV_EVT), 0x0003);
        assert_eq!(guest::r16(F + PENDING_RECV_EVT + 2), 0x0010);
        assert_eq!(guest::r16(F + EVENTS), 0);
        free(F);
    }

    /// A signalled task may run, and another take over a wait slot, before the rest are
    /// signalled: each signal goes to the task that was waiting when the bits were set.
    #[test]
    fn set_signals_the_tasks_that_were_waiting() {
        thread_local! {
            static SIGNALLED: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        const G: u32 = F + 0x200;
        guest::reset();
        assert_eq!(cellSpursEventFlagInitialize(TS, G, 0, 1), 0);
        guest::raw_w16(G + SPU_USED_SLOTS, 0xC000);
        guest::raw_w16(G + SPU_WAIT_MASK, 1);
        guest::raw_w16(G + SPU_WAIT_MASK + 2, 1);
        guest::st8(G + WAITING_TASK, 5);
        guest::st8(G + WAITING_TASK + 1, 6);
        sys::ON_SIGNAL.set(Some(|ts, task| {
            assert_eq!(ts, TS);
            SIGNALLED.with_borrow_mut(|v| v.push(task));
            guest::st8(G + WAITING_TASK + 1, 99);
        }));
        assert_eq!(cellSpursEventFlagSet(G, 1), 0);
        sys::ON_SIGNAL.set(None);
        assert_eq!(SIGNALLED.with_borrow(Clone::clone), [5, 6]);
        free(G);
    }

    /// As libsre's Set has it: nothing is missing from an empty mask, so any Set satisfies it.
    #[test]
    fn an_empty_mask_is_satisfied_by_any_set() {
        let g = F + 0x300;
        guest::reset();
        assert_eq!(cellSpursEventFlagInitialize(TS, g, 0, 1), 0);
        guest::raw_w16(g + SPU_USED_SLOTS, 0x8000);
        assert_eq!(cellSpursEventFlagSet(g, 4), 0);
        assert_eq!(guest::r16(g + SPU_PENDING_RECV), 0x8000);
        assert_eq!(guest::r16(g + PENDING_RECV_EVT), 0);
        free(g);
    }

    /// An OR wait on no bits sleeps, and the next Set ends it with no bits received, as in
    /// libsre. Guest memory is per test thread; the sync slot is shared.
    #[test]
    fn an_or_wait_on_nothing_ends_at_the_next_set() {
        const G: u32 = F + 0x400;
        const BITS: u32 = 0x2_0000;
        guest::reset();
        assert_eq!(cellSpursEventFlagInitialize(TS, G, 0, 1), 0);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            guest::reset();
            assert_eq!(cellSpursEventFlagTryWait(G, BITS, 0), TASK_BUSY);
            let r = cellSpursEventFlagWait(G, BITS, 0);
            tx.send((r, guest::r16(BITS))).unwrap();
        });
        assert!(
            rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "it waits"
        );
        assert_eq!(cellSpursEventFlagSet(G, 2), 0);
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok((0, 0)));
        free(G);
    }

    /// The caller gets the bits it asked for, not every bit set in the flag.
    #[test]
    fn wait_returns_only_the_bits_asked_for() {
        let (g, bits) = (F + 0x500, 0x2_0000);
        guest::reset();
        assert_eq!(cellSpursEventFlagInitialize(TS, g, 0, 1), 0);
        assert_eq!(cellSpursEventFlagSet(g, 0x000B), 0);
        guest::raw_w16(bits, 0x0006);
        assert_eq!(cellSpursEventFlagTryWait(g, bits, 0), 0);
        assert_eq!(guest::r16(bits), 0x0002);
        guest::raw_w16(bits, 0x0001);
        assert_eq!(cellSpursEventFlagWait(g, bits, MODE_AND), 0);
        assert_eq!(guest::r16(bits), 0x0001);
        assert_eq!(guest::r16(g + EVENTS), 0x0008);
        free(g);
    }

    #[test]
    fn wait_and_try_wait() {
        guest::reset();
        let f = F + 0x100;
        assert_eq!(
            cellSpursEventFlagInitialize(TS, f, u32::from(CLEAR_AUTO), 1),
            0
        );
        let bits = 0x2_0000;
        guest::raw_w16(bits, 0x0006);
        assert_eq!(cellSpursEventFlagTryWait(f, bits, MODE_AND), TASK_BUSY);
        assert_eq!(cellSpursEventFlagSet(f, 0x0004), 0);
        assert_eq!(cellSpursEventFlagTryWait(f, bits, 0), 0);
        assert_eq!(guest::r16(bits), 0x0004);
        assert_eq!(guest::r16(f + EVENTS), 0);
        guest::raw_w16(bits, 0x0001);
        assert_eq!(cellSpursEventFlagSet(f, 0x0003), 0);
        assert_eq!(cellSpursEventFlagWait(f, bits, MODE_AND), 0);
        assert_eq!(guest::r16(f + EVENTS), 0x0002);
        assert_eq!(cellSpursEventFlagInitialize(TS, f | 1, 0, 0), TASK_ALIGN);
        free(f);
    }
}
