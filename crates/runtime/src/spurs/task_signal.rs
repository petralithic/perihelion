//! Signals to SPURS tasks, and the tasks that wait for one.
//!
//! A task waits in the `WAIT_SIGNAL` system call for its bit in the task set's `signalled`
//! bitset, which is guest memory: the game's threads set it through `_cellSpursSendSignal`, and
//! SPU tasks set each other's with GETLLAR and PUTLLC. The bit alone decides. The host side only
//! sleeps and wakes: a waiting task watches the bitset's line, so every store to it wakes the task
//! to look again.
//!
//! What else is kept is which tasks are parked, and on what, for an event flag that must reach a
//! task which never registered with it.
//!
//! Ported from ps3recomp's `runtime/spu/spu_workload.c`, MIT, see CREDITS.md.

use std::collections::BTreeMap;
use std::ffi::{c_int, c_void};
use std::sync::atomic::AtomicU32;
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

use super::taskset::{self, CSTS_SIGNALLED, Guest, MAX_TASK};
use super::{first, guest, lock, sys};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Task {
    ts: u32,
    id: u32,
}

#[derive(Clone, Copy, Debug)]
struct Parked {
    task: Task,
    /// The object it waits on, 0 when it named none.
    object: u32,
}

struct Waits {
    parked: Vec<Parked>,
    /// The tasks that have waited at least once. They work in rounds: a signal starts one and the
    /// next wait ends it. One that never waits holds nothing up.
    rounds: Vec<Task>,
    /// Task sets with a wake no task was parked for. It is for the next that parks. A signal is
    /// latched, not counted, so there is at most one each.
    latched: Vec<u32>,
    /// Event bits for whoever waits on an object, handed over as the wait ends: the task reads
    /// them the moment it goes on.
    owed: BTreeMap<u32, u16>,
}

static WAITS: Mutex<Waits> = Mutex::new(Waits {
    parked: Vec::new(),
    rounds: Vec::new(),
    latched: Vec::new(),
    owed: BTreeMap::new(),
});

/// Held to look at the bit and go to sleep in one step. Taken under the lock-line lock, so nothing
/// takes that one while it holds this.
static ASLEEP: Mutex<()> = Mutex::new(());
static WRITTEN: Condvar = Condvar::new();

/// The line of a waited-for bitset was written.
unsafe extern "C" fn on_written(_: *mut c_void) {
    drop(lock(&ASLEEP));
    WRITTEN.notify_all();
}

fn signalled(t: Task) -> bool {
    guest::r8(t.ts + CSTS_SIGNALLED + t.id / 8) & (0x80 >> (t.id % 8)) != 0
}

/// Signals a task.
#[cfg_attr(test, allow(clippy::missing_panics_doc, reason = "tests hook it"))]
pub fn signal(ts: u32, id: u32) {
    if ts == 0 || id >= MAX_TASK {
        return;
    }
    // This wakes the task: the store is notified, and the task watches the line before it looks.
    taskset::bitset_update(&mut Guest, ts + CSTS_SIGNALLED, id, true);
    static LOGS: AtomicU32 = AtomicU32::new(0);
    if first(&LOGS, 24) {
        eprintln!("[spurs-task] signal task {id} (taskset 0x{ts:08X})");
    }
    #[cfg(test)]
    if let Some(f) = ON_SIGNAL.get() {
        f(ts, id);
    }
}

#[cfg(test)]
type OnSignal = Option<fn(u32, u32)>;

#[cfg(test)]
thread_local! {
    /// What a test does when a task is signalled.
    pub static ON_SIGNAL: std::cell::Cell<OnSignal> = const { std::cell::Cell::new(None) };
}

/// Sleeps until task `id` is signalled, and takes the signal.
pub(super) fn wait(ts: u32, id: u32) {
    if ts == 0 || id >= MAX_TASK {
        return;
    }
    let task = Task { ts, id };
    static LOGS: AtomicU32 = AtomicU32::new(0);
    if first(&LOGS, 24) {
        eprintln!("[spurs-task] task {id} waits for a signal (taskset 0x{ts:08X})");
    }
    let mut watch = sys::Watch::new();
    guest::lockline(|| {
        sys::watch_add(&raw mut watch, ts + CSTS_SIGNALLED, on_written, 0);
    });
    let mut asleep = lock(&ASLEEP);
    let mut secs = 0;
    while !signalled(task) {
        // A guest store outside the coherence layer would not wake it, so it looks each second.
        let (guard, slept) = WRITTEN
            .wait_timeout(asleep, Duration::from_secs(1))
            .unwrap_or_else(PoisonError::into_inner);
        asleep = guard;
        if slept.timed_out() {
            secs += 1;
            static LONG: AtomicU32 = AtomicU32::new(0);
            if first(&LONG, 16) {
                eprintln!("[spurs-task] task {id} (taskset 0x{ts:08X}) has waited {secs} s");
            }
        }
    }
    drop(asleep);
    guest::lockline(|| sys::watch_remove(&raw mut watch));
    // Signals are one bit, so one that came since is part of this one.
    taskset::bitset_update(&mut Guest, ts + CSTS_SIGNALLED, id, false);
}

/// Lists a task as parked on `object`, unless a wake is latched for its set: then takes that, and
/// the task need not wait.
pub(super) fn park(ts: u32, id: u32, object: u32) -> bool {
    let task = Task { ts, id };
    let mut w = lock(&WAITS);
    if !w.rounds.contains(&task) {
        w.rounds.push(task);
    }
    if let Some(i) = w.latched.iter().position(|&l| l == ts) {
        w.latched.swap_remove(i);
        return false;
    }
    w.parked.push(Parked { task, object });
    true
}

pub(super) fn unpark(ts: u32, id: u32) {
    let task = Task { ts, id };
    let mut w = lock(&WAITS);
    if let Some(i) = w.parked.iter().position(|p| p.task == task) {
        w.parked.remove(i);
    }
}

/// Signals the tasks of `ts` parked on `object`, or with none there every parked task of `ts`.
/// With none parked at all, latches the wake for the next that parks and says false.
pub fn wake_parked(ts: u32, object: u32) -> bool {
    if ts == 0 {
        return false;
    }
    let woken: Vec<u32> = {
        let mut w = lock(&WAITS);
        let of = |any: bool| -> Vec<u32> {
            w.parked
                .iter()
                .filter(|p| p.task.ts == ts && (any || p.object == 0 || p.object == object))
                .map(|p| p.task.id)
                .collect()
        };
        let mut ids = of(false);
        if ids.is_empty() {
            ids = of(true);
        }
        if ids.is_empty() && !w.latched.contains(&ts) {
            w.latched.push(ts);
        }
        ids
    };
    for &id in &woken {
        signal(ts, id);
    }
    !woken.is_empty()
}

/// Event bits for whoever waits on `object`.
pub fn owe(object: u32, bits: u16) {
    *lock(&WAITS).owed.entry(object).or_default() |= bits;
}

/// The event bits owed to `object`, once.
pub(super) fn take_owed(object: u32) -> u16 {
    lock(&WAITS).owed.remove(&object).unwrap_or(0)
}

/// A task that ended works in no more rounds.
pub fn ended(ts: u32, id: u32) {
    lock(&WAITS).rounds.retain(|&t| t != Task { ts, id });
}

/// How many round tasks are at work (not waiting, or signalled and about to go on), with the task
/// set and number of the first.
#[must_use]
pub fn busy() -> Option<(c_int, u32, u32)> {
    let w = lock(&WAITS);
    let waits = |t: Task| w.parked.iter().any(|p| p.task == t) && !signalled(t);
    let mut at_work = w.rounds.iter().copied().filter(|&t| !waits(t));
    let t = at_work.next()?;
    Some((1 + at_work.count() as c_int, t.ts, t.id))
}

/// The C tests' view of this.
mod exports {
    use super::c_int;

    /// `int spu_taskset_park(uint32_t taskset, uint32_t task, uint32_t object)`: 0 when a wake was
    /// latched and the task goes on at once.
    #[unsafe(no_mangle)]
    pub extern "C" fn spu_taskset_park(ts: u32, id: u32, object: u32) -> c_int {
        super::park(ts, id, object).into()
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn spu_taskset_unpark(ts: u32, id: u32) {
        super::unpark(ts, id);
    }

    /// `void spu_taskset_wait_signal(uint32_t taskset, uint32_t task)`.
    #[unsafe(no_mangle)]
    pub extern "C" fn spu_taskset_wait_signal(ts: u32, id: u32) {
        super::wait(ts, id);
    }

    /// `void spu_taskset_signal_task(uint32_t taskset, uint32_t task)`.
    #[unsafe(no_mangle)]
    pub extern "C" fn spu_taskset_signal_task(ts: u32, id: u32) {
        super::signal(ts, id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The table is every test's, so each has task sets of its own.

    #[test]
    fn a_wait_takes_only_its_own_signal() {
        guest::reset();
        const TS: u32 = 0x1_0000;
        signal(TS, 3);
        signal(TS, 127);
        wait(TS, 3);
        assert_eq!(guest::r32(TS + CSTS_SIGNALLED), 0);
        assert_eq!(guest::r32(TS + CSTS_SIGNALLED + 12), 1);
        signal(TS, 128);
        assert_eq!(guest::r32(TS + CSTS_SIGNALLED + 16), 0);
    }

    #[test]
    fn a_wake_reaches_the_task_parked_on_the_object() {
        guest::reset();
        const TS: u32 = 0x1_2000;
        assert!(park(TS, 0, 0x500) && park(TS, 1, 0x600));
        assert!(wake_parked(TS, 0x600));
        assert_eq!(guest::r8(TS + CSTS_SIGNALLED), 0x40);
        // Nobody waits on this one: it is for any of them.
        assert!(wake_parked(TS, 0x700));
        assert_eq!(guest::r8(TS + CSTS_SIGNALLED), 0xC0);
        unpark(TS, 0);
        unpark(TS, 1);
    }

    /// Looking for a latched wake and being listed as parked were two steps, and a wake between
    /// them was lost.
    #[test]
    fn a_wake_before_the_park_is_kept_once() {
        const TS: u32 = 0x1_4000;
        assert!(!wake_parked(TS, 0x500));
        assert!(!wake_parked(TS, 0x500));
        assert!(!park(TS, 2, 0x500), "takes the latched wake");
        assert!(park(TS, 2, 0x500), "there was one");
        unpark(TS, 2);
    }

    #[test]
    fn owed_bits_add_up_and_are_taken_once() {
        owe(0x1_6000, 1);
        owe(0x1_6000, 4);
        assert_eq!(take_owed(0x1_6000), 5);
        assert_eq!(take_owed(0x1_6000), 0);
    }
}
