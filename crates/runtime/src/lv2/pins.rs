//! Lifetimes of lv2 object slots, pinned by the calls inside them.
//!
//! A call pins the slot it works on, from its admission check to its return, so a destroy can't retire the object, and a create can't re-initialise the slot's
//! lock, under a call still inside it.
//!
//! The fix is ps3recomp #794 (sync calls pin their slot) and #804 (an object is published only
//! once initialised), MIT, see CREDITS.md. Upstream counts the pins under each table's lock; here each slot has one atomic
//! word, so a call's admission takes no shared lock.
//!
//! The word holds the pin count, [`LIVE`] (published: calls are admitted) and [`RETIRING`]
//! (being destroyed: calls are refused, the slot can't be reused until the pins drain). A slot
//! is free for a create when the word is 0.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Slots per kind; ids are 1-based. The semaphore and rwlock tables have one each.
pub const SLOTS: usize = 256;

const COUNT: u32 = (1 << 30) - 1;
const LIVE: u32 = 1 << 30;
const RETIRING: u32 = 1 << 31;

/// The object tables that pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Semaphore,
    Rwlock,
}

const KINDS: usize = 2;
static WORDS: [[AtomicU32; SLOTS]; KINDS] = [const { [const { AtomicU32::new(0) }; SLOTS] }; KINDS];

/// Wakes a destroy waiting for pins to drain. Only the last pin out of a retiring slot takes
/// it, so calls on live objects never touch it.
static DRAINED: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

fn word(kind: Kind, id: u32) -> Option<&'static AtomicU32> {
    let i = usize::try_from(id).ok()?.checked_sub(1)?;
    WORDS[kind as usize].get(i)
}

/// True if no call is pinned, nothing is published and no destroy is under way: a create may
/// take the slot.
#[must_use]
pub fn idle(kind: Kind, id: u32) -> bool {
    word(kind, id).is_some_and(|w| w.load(Ordering::Acquire) == 0)
}

/// Publishes an initialised object: calls are admitted from here on. Release pairs with the
/// pin's Acquire, so an admitted call sees the object's initialised lock and fields.
pub fn publish(kind: Kind, id: u32) {
    if let Some(w) = word(kind, id) {
        // An RMW, not a store: a failed pin may be passing through the count right now.
        w.fetch_or(LIVE, Ordering::Release);
    }
}

/// Admits a call: true if the object is published and not being destroyed, and the slot is
/// then pinned until [`unpin`]. False for an unknown id.
#[must_use]
pub fn pin(kind: Kind, id: u32) -> bool {
    let Some(w) = word(kind, id) else {
        return false;
    };
    // Acquire pairs with publish's Release. One RMW on the word orders this against a
    // destroy's retire: either the retire sees the pin, or the pin sees RETIRING.
    let old = w.fetch_add(1, Ordering::Acquire);
    if old & LIVE != 0 && old & RETIRING == 0 {
        return true;
    }
    release(w);
    false
}

/// Ends a call admitted by [`pin`].
pub fn unpin(kind: Kind, id: u32) {
    if let Some(w) = word(kind, id) {
        release(w);
    }
}

fn release(w: &AtomicU32) {
    // Release: the call's last touches of the object happen before a destroy that sees the
    // count reach 0 (drain loads with Acquire).
    let old = w.fetch_sub(1, Ordering::Release);
    if old & RETIRING != 0 && old & COUNT == 1 {
        // Taking the lock orders this against a drain between its check and its wait.
        let _g = DRAINED.0.lock().unwrap_or_else(PoisonError::into_inner);
        DRAINED.1.notify_all();
    }
}

/// Starts a destroy: new calls are refused from here on, and calls already pinned carry on.
/// False if the object isn't published or is already being destroyed.
#[must_use]
pub fn retire(kind: Kind, id: u32) -> bool {
    let Some(w) = word(kind, id) else {
        return false;
    };
    w.try_update(Ordering::AcqRel, Ordering::Acquire, |old| {
        (old & LIVE != 0 && old & RETIRING == 0).then_some((old & COUNT) | RETIRING)
    })
    .is_ok()
}

/// Waits for the pinned calls of a retired object to return, then frees the slot.
///
/// Waits at most `limit` (`None`: for good). False if they were still inside at the limit (the slot stays
/// retired; [`revive`] undoes the retire).
pub fn drain(kind: Kind, id: u32, limit: Option<Duration>) -> bool {
    let Some(w) = word(kind, id) else {
        return false;
    };
    let deadline = limit.map(|l| Instant::now() + l);
    let mut g = DRAINED.0.lock().unwrap_or_else(PoisonError::into_inner);
    loop {
        if w.load(Ordering::Acquire) & COUNT == 0 {
            // Only failed pins can touch the word now, and they leave it as they found it.
            w.fetch_and(!RETIRING, Ordering::Release);
            return true;
        }
        let wait = match deadline {
            None => Duration::from_millis(100),
            Some(d) => {
                let now = Instant::now();
                if now >= d {
                    return false;
                }
                d - now
            }
        };
        g = DRAINED
            .1
            .wait_timeout(g, wait)
            .unwrap_or_else(PoisonError::into_inner)
            .0;
    }
}

/// Undoes a [`retire`] whose drain gave up: the object is live again.
pub fn revive(kind: Kind, id: u32) {
    if let Some(w) = word(kind, id) {
        let _ = w.try_update(Ordering::AcqRel, Ordering::Acquire, |old| {
            (old & RETIRING != 0).then_some((old & COUNT) | LIVE)
        });
    }
}

/// [`retire`], then [`drain`] for at most `limit`, then [`revive`] if calls were still inside:
/// 0 destroyed (the slot is free), 1 busy (calls inside; the object stays live), 2 not live.
#[must_use]
pub fn close(kind: Kind, id: u32, limit: Duration) -> i32 {
    if !retire(kind, id) {
        return 2;
    }
    if drain(kind, id, Some(limit)) {
        0
    } else {
        revive(kind, id);
        1
    }
}

#[cfg(test)]
mod tests {
    use super::{Kind, SLOTS, close, drain, idle, pin, publish, retire, revive, unpin, word};
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::{Duration, Instant};

    // Each test uses its own ids: the tables are process-wide.

    #[test]
    fn ids_are_one_based_and_bounded() {
        const TOP: u32 = 256;
        assert_eq!(TOP as usize, SLOTS);
        assert!(word(Kind::Rwlock, 0).is_none());
        assert!(word(Kind::Rwlock, 1).is_some());
        assert!(word(Kind::Rwlock, TOP).is_some());
        assert!(word(Kind::Rwlock, TOP + 1).is_none());
        assert!(!pin(Kind::Rwlock, 0));
        assert!(!idle(Kind::Rwlock, TOP + 1));
    }

    #[test]
    fn calls_are_admitted_only_once_published() {
        let (k, id) = (Kind::Rwlock, 250);
        assert!(idle(k, id));
        assert!(
            !pin(k, id),
            "a claimed slot that isn't initialised refuses calls (#804)"
        );
        assert!(idle(k, id), "a refused pin leaves the word as it was");
        publish(k, id);
        assert!(!idle(k, id));
        assert!(pin(k, id));
        unpin(k, id);
        assert!(retire(k, id));
        assert!(!pin(k, id));
        assert!(!idle(k, id), "retiring: not reusable yet");
        assert!(drain(k, id, None));
        assert!(idle(k, id));
    }

    #[test]
    fn a_destroy_waits_for_the_calls_inside() {
        let (k, id) = (Kind::Rwlock, 251);
        publish(k, id);
        assert!(pin(k, id));
        assert!(retire(k, id));
        assert!(!retire(k, id), "one destroy at a time");
        let out = thread::spawn(move || {
            thread::sleep(Duration::from_millis(30));
            // Stamped first: the drain may return before this thread runs again.
            let t = Instant::now();
            unpin(k, id);
            t
        });
        assert!(drain(k, id, None));
        let drained = Instant::now();
        let unpinned = out.join().unwrap();
        assert!(
            drained >= unpinned,
            "the slot was freed under a pinned call"
        );
        assert!(idle(k, id));
    }

    #[test]
    fn close_is_busy_while_a_call_is_inside() {
        let (k, id) = (Kind::Semaphore, 250);
        publish(k, id);
        assert!(pin(k, id));
        assert_eq!(close(k, id, Duration::from_millis(5)), 1);
        // Revived: still live, the call can finish and new ones come in.
        assert!(pin(k, id));
        unpin(k, id);
        unpin(k, id);
        assert_eq!(close(k, id, Duration::ZERO), 0);
        assert!(idle(k, id));
        assert_eq!(close(k, id, Duration::ZERO), 2);
    }

    #[test]
    fn close_waits_out_a_short_call() {
        let (k, id) = (Kind::Semaphore, 251);
        publish(k, id);
        assert!(pin(k, id));
        let h = thread::spawn(move || {
            thread::sleep(Duration::from_millis(10));
            unpin(k, id);
        });
        assert_eq!(close(k, id, Duration::from_secs(5)), 0);
        h.join().unwrap();
        assert!(idle(k, id));
    }

    #[test]
    fn revive_restores_the_pins_it_kept() {
        let (k, id) = (Kind::Rwlock, 252);
        publish(k, id);
        assert!(pin(k, id));
        assert!(retire(k, id));
        revive(k, id);
        assert_eq!(
            word(k, id).unwrap().load(Ordering::Relaxed),
            super::LIVE | 1
        );
        unpin(k, id);
        assert_eq!(close(k, id, Duration::ZERO), 0);
    }

    /// Pins racing a destroy: every admitted call finishes before the slot is free, and no
    /// call is admitted after the retire.
    #[test]
    fn pins_never_outlive_the_drain() {
        let (k, id) = (Kind::Rwlock, 253);
        for _ in 0..50 {
            publish(k, id);
            let go = Arc::new(Barrier::new(5));
            let hs: Vec<_> = (0..4)
                .map(|_| {
                    let go = Arc::clone(&go);
                    thread::spawn(move || {
                        go.wait();
                        let mut admitted = 0;
                        while pin(k, id) {
                            admitted += 1;
                            // Inside: the slot must still be live or retiring, never free.
                            assert_ne!(
                                word(k, id).unwrap().load(Ordering::Acquire) & !super::COUNT,
                                0
                            );
                            unpin(k, id);
                        }
                        admitted
                    })
                })
                .collect();
            go.wait();
            thread::sleep(Duration::from_micros(200));
            assert!(retire(k, id));
            assert!(drain(k, id, None));
            for h in hs {
                h.join().unwrap();
            }
            assert!(idle(k, id));
        }
    }
}
