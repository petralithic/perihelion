//! `sys_lwcond`: the condition variables a guest pairs with an lwmutex, ported from
//! `runtime/ppu/ppu_sysprx.cpp`.
//!
//! The guest's object is two words (its lwmutex and an id); the waiting is here, in a slot found
//! by the object's address. Waiters hold tickets in arrival order and a signal marks the oldest,
//! so a thread that starts waiting after a signal can't take the wake of one that was there.
//!
//! A wait also returns after `LWCOND_SLICE_US` (2000; 0 for never) with nothing signalled. That is
//! always legal, since the guest checks its predicate again, and it bounds what a signal sent
//! without holding the lwmutex can cost. A thread that waits again at once found nothing: its next
//! slice is twice as long, up to 16 times, so idle file threads don't wake 500 times a second
//! each. A signal, or work done in between, brings the short slice back. The guest's own timeout counts on its clock, which a
//! pause stops ([`crate::world`]); the slice counts on the host's, because the title's other
//! threads go on during a pause and a lost wake must not hold them until it ends.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Condvar, Mutex as HostMutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use super::cell::deadline;
use crate::clock::Deadline;

const SLOTS: usize = 1 << 16;
/// A destroyed condition's slot: skipped by lookups, reused by inserts.
const TOMB: u32 = u32::MAX;

struct Waiters {
    /// Ticket and whether a signal picked it, oldest first. Boxed, so that an empty slot is all
    /// zero bytes and the table takes no memory until it is used.
    #[allow(clippy::box_collection, reason = "an empty VecDeque is not zero bytes")]
    queue: Option<Box<VecDeque<(u64, bool)>>>,
    next: u64,
}

struct Slot {
    addr: AtomicU32,
    waiters: HostMutex<Waiters>,
    wake: Condvar,
}

static TABLE: [Slot; SLOTS] = [const {
    Slot {
        addr: AtomicU32::new(0),
        waiters: HostMutex::new(Waiters {
            queue: None,
            next: 0,
        }),
        wake: Condvar::new(),
    }
}; SLOTS];
/// Serialises inserts and destroys; lookups don't take it.
static ADMIN: HostMutex<()> = HostMutex::new(());

fn probe(addr: u32) -> impl Iterator<Item = &'static Slot> {
    let home = (addr.wrapping_mul(2_654_435_761) as usize) & (SLOTS - 1);
    (0..SLOTS).map(move |i| &TABLE[(home + i) & (SLOTS - 1)])
}

fn lock(s: &'static Slot) -> MutexGuard<'static, Waiters> {
    s.waiters.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The slot of the condition at `addr`, if it has one.
fn find(addr: u32) -> Option<&'static Slot> {
    if addr == 0 || addr == TOMB {
        return None;
    }
    probe(addr)
        .map(|s| (s, s.addr.load(Ordering::Acquire)))
        .find(|&(_, a)| a == addr || a == 0)
        .and_then(|(s, a)| (a == addr).then_some(s))
}

/// The slot of the condition at `addr`, locked, and made if it has none. `None` for a bad
/// address or a full table.
fn enter(addr: u32) -> Option<(&'static Slot, MutexGuard<'static, Waiters>)> {
    loop {
        let s = match find(addr) {
            Some(s) => s,
            None => insert(addr)?,
        };
        let g = lock(s);
        // A destroy retires a slot under its lock: past this check it can't change hands.
        if s.addr.load(Ordering::Relaxed) == addr {
            return Some((s, g));
        }
    }
}

fn insert(addr: u32) -> Option<&'static Slot> {
    if addr == 0 || addr == TOMB {
        return None;
    }
    let _admin = ADMIN.lock().unwrap_or_else(PoisonError::into_inner);
    let mut free = None;
    for s in probe(addr) {
        match s.addr.load(Ordering::Relaxed) {
            a if a == addr => return Some(s),
            0 => {
                free.get_or_insert(s);
                break;
            }
            TOMB => {
                free.get_or_insert(s);
            }
            _ => {}
        }
    }
    let s = free?;
    s.addr.store(addr, Ordering::Release);
    Some(s)
}

/// `sys_lwcond_destroy`: gives the slot up, unless threads still wait in it.
pub fn forget(addr: u32) {
    let _admin = ADMIN.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(s) = find(addr) {
        let g = lock(s);
        if g.queue.as_ref().is_none_or(|q| q.is_empty()) {
            s.addr.store(TOMB, Ordering::Release);
        }
    }
}

/// `sys_lwcond_signal` (the oldest waiter) and `sys_lwcond_signal_all`.
pub fn signal(addr: u32, all: bool) {
    // No slot: nothing ever waited there.
    let Some(s) = find(addr) else { return };
    let mut g = lock(s);
    if s.addr.load(Ordering::Relaxed) != addr {
        return;
    }
    let mut any = false;
    for w in g
        .queue
        .iter_mut()
        .flat_map(|q| q.iter_mut())
        .filter(|w| !w.1)
    {
        w.1 = true;
        any = true;
        if !all {
            break;
        }
    }
    drop(g);
    if any {
        s.wake.notify_all();
    }
}

/// Waits for a signal: `release` gives the lwmutex up once the wait is registered, so that a
/// thread that takes it next finds the waiter. False if `timeout_us` (0: none) ran out.
pub fn wait(addr: u32, timeout_us: u64, release: impl FnOnce()) -> bool {
    static SLICE: OnceLock<u64> = OnceLock::new();
    let slice = *SLICE.get_or_init(|| {
        std::env::var("LWCOND_SLICE_US")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(2000)
    });
    let (last, doubled, since) = QUIET.get();
    let doubled = if last == addr && since.is_some_and(|t| t.elapsed() < AT_ONCE) {
        (doubled + 1).min(MOST_DOUBLED)
    } else {
        0
    };
    let ended = wait_sliced(addr, timeout_us, slice << doubled, release);
    let looked = (ended == Ended::Slice).then(Instant::now);
    QUIET.set((addr, doubled, looked));
    ended != Ended::TimedOut
}

/// The next wait comes this soon when the guest found nothing.
const AT_ONCE: Duration = Duration::from_micros(200);
const MOST_DOUBLED: u32 = 4;

thread_local! {
    /// This thread's last wait: its condition, how often its slice was doubled, and when it ended
    /// if it was the slice that ended it.
    static QUIET: Cell<(u32, u32, Option<Instant>)> = const { Cell::new((0, 0, None)) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ended {
    Signalled,
    Slice,
    TimedOut,
}

fn wait_sliced(addr: u32, timeout_us: u64, slice_us: u64, release: impl FnOnce()) -> Ended {
    let Some((s, mut g)) = enter(addr) else {
        release();
        return Ended::Signalled;
    };
    let ticket = g.next;
    g.next += 1;
    g.queue
        .get_or_insert_with(Box::default)
        .push_back((ticket, false));
    release();
    // Whichever comes first ends the wait; only the guest's own timeout counts as one.
    let timed = timeout_us != 0 && (slice_us == 0 || timeout_us <= slice_us);
    let end = timed.then(|| deadline(timeout_us)).flatten();
    let slice = (slice_us != 0)
        .then(|| Instant::now().checked_add(Duration::from_micros(slice_us)))
        .flatten();
    let answer = loop {
        let picked = g
            .queue
            .iter()
            .flat_map(|q| q.iter())
            .any(|&(t, p)| t == ticket && p);
        if picked {
            break Ended::Signalled;
        }
        let guest = match end.map(Deadline::left) {
            Some(None) => break Ended::TimedOut,
            Some(left) => left,
            None => None,
        };
        // A timed wait is the shorter of the two, so the slice only ends it when the guest's
        // clock stands still.
        let host = slice
            .filter(|_| !timed || crate::clock::stopped())
            .map(|t| t.saturating_duration_since(Instant::now()));
        if host.is_some_and(|left| left.is_zero()) {
            break Ended::Slice;
        }
        g = match guest.into_iter().chain(host).min() {
            None => s.wake.wait(g).unwrap_or_else(PoisonError::into_inner),
            Some(left) => {
                s.wake
                    .wait_timeout(g, left)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0
            }
        };
    };
    if let Some(q) = &mut g.queue {
        q.retain(|&(t, _)| t != ticket);
    }
    drop(g);
    answer
}

/// Threads waiting on the condition at `addr` (tests).
#[cfg(test)]
pub fn waiters(addr: u32) -> usize {
    find(addr).map_or(0, |s| lock(s).queue.as_ref().map_or(0, |q| q.len()))
}

/// The pause between two calls of a wait that is only meant to end by a signal (tests).
#[cfg(test)]
pub fn wait_strict(addr: u32, timeout_us: u64, release: impl FnOnce()) -> bool {
    wait_sliced(addr, timeout_us, 0, release) != Ended::TimedOut
}

/// The slice as a duration (tests).
#[cfg(test)]
pub const SLICE: std::time::Duration = std::time::Duration::from_millis(2);

#[cfg(test)]
mod tests {
    use super::{AT_ONCE, MOST_DOUBLED, QUIET};
    use super::{SLICE, find, forget, signal, wait, wait_strict, waiters};
    use crate::lv2::sync_tests::until;
    use std::sync::mpsc;
    use std::thread;
    use std::time::{Duration, Instant};

    // Each test uses its own addresses: the table is process-wide.

    #[test]
    fn a_signal_wakes_the_oldest_waiter_and_signal_all_the_rest() {
        const AT: u32 = 0x9000_0010;
        let (tx, rx) = mpsc::channel();
        let ts: Vec<_> = (0..4)
            .map(|i| {
                let tx = tx.clone();
                let t = thread::spawn(move || {
                    assert!(wait_strict(AT, 0, || {}));
                    tx.send(i).unwrap();
                });
                assert!(until(|| waiters(AT) == i + 1));
                t
            })
            .collect();
        for i in 0..2 {
            signal(AT, false);
            assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(i));
        }
        assert!(rx.recv_timeout(Duration::from_millis(20)).is_err());
        signal(AT, true);
        for t in ts {
            t.join().unwrap();
        }
        assert_eq!(waiters(AT), 0);
    }

    /// The C counted pending wakes, and whichever thread looked first took one.
    #[test]
    fn a_later_waiter_cannot_take_an_earlier_ones_signal() {
        const AT: u32 = 0x9000_0020;
        // No test may stop the guest's clock meanwhile: these time out by it.
        let _one = crate::world::test_lock();
        for _ in 0..200 {
            let first = thread::spawn(|| wait_strict(AT, 5_000_000, || {}));
            assert!(until(|| waiters(AT) == 1));
            signal(AT, false);
            assert!(!wait_strict(AT, 100, || {}), "nobody signalled this one");
            assert!(first.join().unwrap());
        }
    }

    #[test]
    fn the_lwmutex_is_released_once_the_wait_is_registered() {
        const AT: u32 = 0x9000_0030;
        // A signal from inside the release finds the waiter, so it is not lost.
        assert!(wait_strict(AT, 5_000_000, || {
            thread::spawn(|| signal(AT, false));
        }));
    }

    #[test]
    fn timeouts_and_slices() {
        const AT: u32 = 0x9000_0040;
        let _one = crate::world::test_lock();
        let t = Instant::now();
        assert!(!wait_strict(AT, 5000, || {}));
        assert!(t.elapsed() >= Duration::from_millis(5));
        let t = Instant::now();
        assert!(wait(AT, 0, || {}), "a slice is not a timeout");
        assert!(t.elapsed() >= SLICE && t.elapsed() < Duration::from_secs(1));
        assert!(wait(AT, 60_000_000, || {}));
        assert!(!wait(AT, 500, || {}), "shorter than a slice");
    }

    #[test]
    fn a_thread_that_finds_nothing_looks_less_often() {
        const AT: u32 = 0x9000_00A0;
        let doubled = || QUIET.get().1;
        let _one = crate::world::test_lock();
        // Work in between is no idling, whatever the host's load does to the waits below.
        for _ in 0..2 {
            std::thread::sleep(AT_ONCE);
            assert!(wait(AT, 0, || {}));
            assert_eq!(doubled(), 0);
        }
        for n in 1..=6 {
            // As if it came back at once.
            QUIET.set((AT, doubled(), Some(Instant::now())));
            let t = Instant::now();
            assert!(wait(AT, 0, || {}));
            if doubled() != 0 {
                assert_eq!(doubled(), n.min(MOST_DOUBLED));
                assert!(t.elapsed() >= SLICE * (1 << doubled()));
            }
        }
        // Its own timeout is still kept.
        QUIET.set((AT, MOST_DOUBLED, Some(Instant::now())));
        assert!(!wait(AT, 3000, || {}) || doubled() == 0);
        // A signal ends the quiet.
        let signalled = (0..20).any(|_| {
            QUIET.set((AT, MOST_DOUBLED, Some(Instant::now())));
            assert!(wait(AT, 0, || signal_from_another_thread(AT)));
            QUIET.get().2.is_none()
        });
        assert!(signalled);
    }

    fn signal_from_another_thread(addr: u32) {
        std::thread::spawn(move || signal(addr, true));
    }

    /// A pause stops the guest's clock: no time-out comes of it, and the waits still come back to
    /// look again, as the C's did.
    #[test]
    fn a_pause_neither_times_a_wait_out_nor_holds_it() {
        const AT: u32 = 0x9000_0060;
        let _one = crate::world::test_lock();
        assert!(crate::clock::stop());
        let t = Instant::now();
        let (untimed, long, short) = (
            wait(AT, 0, || {}),
            wait(AT, 60_000_000, || {}),
            wait(AT, 500, || {}),
        );
        let took = t.elapsed();
        crate::clock::start();
        assert!(untimed && long && short, "a look, not a time-out");
        assert!(
            took >= SLICE * 3 && took < Duration::from_secs(1),
            "{took:?}"
        );
        assert!(!wait(AT, 500, || {}), "the clock runs again");
    }

    #[test]
    fn a_destroyed_condition_gives_its_slot_up_unless_waited_on() {
        const AT: u32 = 0x9000_0050;
        let _one = crate::world::test_lock();
        let t = thread::spawn(|| wait_strict(AT, 0, || {}));
        assert!(until(|| waiters(AT) == 1));
        forget(AT);
        assert_eq!(waiters(AT), 1, "still there");
        signal(AT, true);
        t.join().unwrap();
        forget(AT);
        assert!(find(AT).is_none());
        signal(AT, true);
        assert!(find(AT).is_none(), "a signal makes no slot");
        assert!(!wait_strict(AT, 100, || {}));
        assert!(find(AT).is_some());
        forget(0);
        signal(0, true);
        assert!(wait(0, 0, || {}));
    }
}
