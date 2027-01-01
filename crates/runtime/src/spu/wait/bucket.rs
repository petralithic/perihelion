//! One lock and condition variable that sleeping contexts share, and its wake protocol.
//!
//! The primitives come from the parent module, so that `loom_tests` can include this
//! file with loom's and try every interleaving.

use super::sync::{AtomicU32, Condvar, Mutex, MutexGuard, Ordering, fence};
use std::sync::{PoisonError, TryLockError};
use std::time::Duration;

/// A cache line pair of its own: a producer reads `sleepers` on every notice.
#[repr(align(128))]
pub struct Bucket {
    pub(super) sleepers: AtomicU32,
    pub(super) lock: Mutex<()>,
    pub(super) wake: Condvar,
}

impl Bucket {
    fn locked(&self) -> MutexGuard<'_, ()> {
        self.lock.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Sleeps until woken, at most `limit`; not at all when `ready` already holds.
    pub fn sleep(&self, limit: Duration, ready: impl FnOnce() -> bool) {
        self.sleepers.fetch_add(1, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        let g = self.locked();
        if !ready() {
            drop(self.wake.wait_timeout(g, limit));
        }
        self.sleepers.fetch_sub(1, Ordering::Release);
    }

    /// Wakes the sleepers, if there are any, after a change one of them may be waiting for.
    #[inline]
    pub fn wake(&self) {
        fence(Ordering::SeqCst);
        if self.sleepers.load(Ordering::Relaxed) != 0 {
            self.wake_sleepers();
        }
    }

    #[cold]
    fn wake_sleepers(&self) {
        // Through the lock, so a sleeper has either not looked yet or is already asleep.
        drop(self.locked());
        self.wake.notify_all();
    }

    /// Wakes the sleepers without ever waiting. False, and nobody woken, when one of them holds
    /// the lock: it is about to look for itself.
    pub fn try_wake(&self) -> bool {
        match self.lock.try_lock() {
            Ok(g) => drop(g),
            Err(TryLockError::Poisoned(e)) => drop(e.into_inner()),
            Err(TryLockError::WouldBlock) => return false,
        }
        self.wake.notify_all();
        true
    }
}
