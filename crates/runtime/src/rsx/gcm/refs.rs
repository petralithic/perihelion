//! The reference values (`SET_REFERENCE`) on their way to the title's `ref` register.
//!
//! `cellGcmFinish` waits for `ref` to *equal* its value. On the RSX a value stays there until the
//! next one, about a frame later. The walker reads a whole backlog in microseconds, so it queues
//! the values here and they reach the register one at a time: one at the end of each pass, and one
//! at most every [`GAP`] while a guest thread polls the register.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed, Ordering::Release, fence};
use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};

use crate::lv2::cell::first;

pub const LEN: u32 = 4096;
/// How long a value stays before a poll may replace it, in ns. Any waiter that spins sees it, and
/// a loading screen's thousands of values still go by in seconds.
pub const GAP: u64 = 200_000;

/// The words are atomics by the layout a capture records; they change only under the lock.
pub struct References {
    pub queue: [AtomicU32; LEN as usize],
    pub head: AtomicU32,
    pub tail: AtomicU32,
    /// When the register last changed, or a poll last found nothing for it.
    last: Mutex<u64>,
}

impl References {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            queue: [const { AtomicU32::new(0) }; LEN as usize],
            head: AtomicU32::new(0),
            tail: AtomicU32::new(0),
            last: Mutex::new(0),
        }
    }

    fn lock(&self) -> MutexGuard<'_, u64> {
        self.last.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Queues `value`. A full queue loses its oldest, so that the title goes on.
    pub fn push(&self, value: u32) {
        let _last = self.lock();
        let (head, tail) = (self.head.load(Relaxed), self.tail.load(Relaxed));
        if tail.wrapping_sub(head) >= LEN {
            static LOGS: AtomicU32 = AtomicU32::new(0);
            self.head.store(head.wrapping_add(1), Relaxed);
            if first(&LOGS, 4) {
                eprintln!("[cellGcmSys] fence queue overflow -- oldest dropped");
            }
        }
        self.queue[(tail % LEN) as usize].store(value, Relaxed);
        self.tail.store(tail.wrapping_add(1), Relaxed);
    }

    fn empty(&self) -> bool {
        self.head.load(Relaxed) == self.tail.load(Relaxed)
    }

    /// Hands the oldest value to `store`, with the lock held.
    fn pop(&self, store: impl FnOnce(u32)) -> bool {
        if self.empty() {
            return false;
        }
        let head = self.head.load(Relaxed);
        // Who sees the reference must see the labels and reports written before it too, also when
        // another thread than the walker publishes it.
        fence(Release);
        store(self.queue[(head % LEN) as usize].load(Relaxed));
        self.head.store(head.wrapping_add(1), Relaxed);
        true
    }

    /// The end of a pass: one value. A poll leaves it there for [`GAP`] as it does its own.
    pub fn publish(&self, now: impl FnOnce() -> u64, store: impl FnOnce(u32)) {
        let mut last = self.lock();
        if self.pop(store) {
            *last = now();
        }
    }

    /// A guest thread is about to read the register: the next value if the one there has had its
    /// time. True when the queue is empty after that. Never waits.
    pub fn poll(&self, now: impl FnOnce() -> u64, store: impl FnOnce(u32)) -> bool {
        let mut last = match self.last.try_lock() {
            Ok(last) => last,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return false,
        };
        let now = now();
        if now.saturating_sub(*last) < GAP {
            return false;
        }
        self.pop(store);
        *last = now;
        self.empty()
    }
}

impl Default for References {
    fn default() -> Self {
        Self::new()
    }
}
