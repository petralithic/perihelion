//! See [`super`]. What a waiter does while it sleeps (its deadline, the Windows events, reports)
//! is its caller's: a wait takes a `park`, which sleeps on the held lock and says whether time ran
//! out.

use std::collections::VecDeque;
use std::sync::PoisonError;

use super::sync::{
    AtomicBool, AtomicI32, AtomicU32, AtomicU64, Condvar, Mutex, MutexGuard,
    Ordering::{self, Relaxed, SeqCst},
    new_fn,
};

fn lock(m: &Mutex<()>) -> MutexGuard<'_, ()> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A semaphore's count, taken and given by compare-and-swap, and the threads that wait for it.
pub struct Count {
    value: AtomicI32,
    /// Threads parked, or about to park.
    waiters: AtomicI32,
    park: Mutex<()>,
}

impl Count {
    new_fn! {
        Self {
            value: AtomicI32::new(0),
            waiters: AtomicI32::new(0),
            park: Mutex::new(()),
        }
    }

    /// Starts over at `value`, with nobody inside.
    pub fn reset(&self, value: i32) {
        self.value.store(value, Relaxed);
        self.waiters.store(0, Relaxed);
    }

    pub fn value(&self) -> i32 {
        self.value.load(SeqCst)
    }

    pub fn waiters(&self) -> i32 {
        self.waiters.load(SeqCst)
    }

    /// Takes one if there is one. `look` orders the loads that find none.
    fn take(&self, look: Ordering) -> bool {
        let mut v = self.value.load(look);
        while v > 0 {
            match self.value.compare_exchange_weak(v, v - 1, SeqCst, look) {
                Ok(_) => return true,
                Err(now) => v = now,
            }
        }
        false
    }

    /// Takes one if there is one.
    pub fn try_take(&self) -> bool {
        // Relaxed: nothing sleeps on this answer.
        self.take(Relaxed)
    }

    /// Takes one, parking until there is one; false when `park` says that time ran out.
    pub fn wait(
        &self,
        mut park: impl for<'a> FnMut(&'a Mutex<()>, MutexGuard<'a, ()>) -> (MutexGuard<'a, ()>, bool),
    ) -> bool {
        let mut g = lock(&self.park);
        self.waiters.fetch_add(1, SeqCst);
        let got = loop {
            // SeqCst, with `give`: one that read no waiters gave before the add above, and this
            // finds what it gave.
            if self.take(SeqCst) {
                break true;
            }
            let late;
            (g, late) = park(&self.park, g);
            if late {
                break false;
            }
        };
        self.waiters.fetch_sub(1, SeqCst);
        drop(g);
        got
    }

    /// Adds `n`, unless that makes more than `max` (false), and has `wake` wake as many waiters as
    /// it can satisfy.
    pub fn give(&self, n: i32, max: i32, wake: impl FnOnce(i32)) -> bool {
        let mut v = self.value.load(Relaxed);
        loop {
            if i64::from(v) + i64::from(n) > i64::from(max) {
                return false;
            }
            match self.value.compare_exchange_weak(v, v + n, SeqCst, Relaxed) {
                Ok(_) => break,
                Err(now) => v = now,
            }
        }
        let waiting = self.waiters.load(SeqCst);
        if waiting > 0 {
            // Through the parking lock, so a waiter between its failed take and its park has
            // parked.
            drop(lock(&self.park));
            wake(n.min(waiting));
        }
        true
    }
}

/// Set in an [`Owner`]'s word while it has heirs: its release hands it to the oldest.
const HEIRS: u64 = 1 << 63;

/// The threads an [`Owner`] goes to next, oldest first. Boxed, so that none is all zero bytes and a
/// table of owners takes no room in the binary.
#[allow(clippy::box_collection, reason = "an empty VecDeque is not zero bytes")]
pub type Heirs = Option<Box<VecDeque<u64>>>;

/// A mutex's owner: a thread id (below 2^63), 0 when free.
///
/// Threads that want it take it in any order, whoever finds it free. A thread that a condition's
/// signal picked is an heir instead: it has the mutex from the signal on if it was free, else from
/// a release on, and at no time between can another thread take it.
pub struct Owner {
    /// The owner, with [`HEIRS`] exactly while `heirs` holds any (which only changes with it
    /// locked).
    id: AtomicU64,
    /// Threads parked acquiring it.
    waiters: AtomicU32,
    /// A wake is on its way to a parked thread: further releases need not send another until
    /// it has run (each one is a syscall the owner pays for).
    woken: AtomicBool,
    park: Mutex<()>,
    wake: Condvar,
    heirs: Mutex<Heirs>,
    /// Heirs that sleep until they own it.
    inherited: Condvar,
}

impl Owner {
    new_fn! {
        Self {
            id: AtomicU64::new(0),
            waiters: AtomicU32::new(0),
            woken: AtomicBool::new(false),
            park: Mutex::new(()),
            wake: Condvar::new(),
            heirs: Mutex::new(None),
            inherited: Condvar::new(),
        }
    }

    pub fn id(&self, order: Ordering) -> u64 {
        self.id.load(order) & !HEIRS
    }

    /// Threads parked acquiring it, all its heirs counted as one.
    pub fn waiters(&self) -> u32 {
        self.waiters.load(SeqCst) + u32::from(self.id.load(SeqCst) & HEIRS != 0)
    }

    pub fn try_take(&self, id: u64) -> bool {
        self.id.compare_exchange(0, id, SeqCst, Relaxed).is_ok()
    }

    /// Takes it for `id`, parking until it is free; false when `park` says that time ran out.
    pub fn take(
        &self,
        id: u64,
        mut park: impl for<'a> FnMut(&'a Condvar, MutexGuard<'a, ()>) -> (MutexGuard<'a, ()>, bool),
    ) -> bool {
        // SeqCst on both sides: a releaser that reads no waiters stored 0 before this
        // increment, so the swap below sees the mutex free.
        self.waiters.fetch_add(1, SeqCst);
        let mut g = lock(&self.park);
        let got = loop {
            // Under the parking lock: a wake sent before this thread held it found nobody, and
            // one sent after waits for this thread to park.
            self.woken.store(false, SeqCst);
            // Its failure too: that is the look this thread goes to sleep on.
            if self.id.compare_exchange(0, id, SeqCst, SeqCst).is_ok() {
                break true;
            }
            let late;
            (g, late) = park(&self.wake, g);
            if late {
                break false;
            }
        };
        drop(g);
        self.waiters.fetch_sub(1, SeqCst);
        got
    }

    /// Gives it to thread `id`, which must not be waiting for it in [`Self::take`]: now if it is
    /// free, else when those before it are done. The thread finds out in [`Self::inherit`].
    pub fn bequeath(&self, id: u64) {
        let mut heirs = self.heirs();
        let mut now = self.id.load(SeqCst);
        while now & HEIRS == 0 {
            let to = if now == 0 { id } else { now | HEIRS };
            match self.id.compare_exchange(now, to, SeqCst, SeqCst) {
                Ok(0) => return,
                Ok(_) => break,
                Err(other) => now = other,
            }
        }
        heirs.get_or_insert_with(Box::default).push_back(id);
    }

    /// Waits until `id`, already an heir ([`Self::bequeath`]), owns it. `park` sleeps on the held
    /// lock.
    pub fn inherit(
        &self,
        id: u64,
        mut park: impl for<'a> FnMut(&'a Condvar, MutexGuard<'a, Heirs>) -> MutexGuard<'a, Heirs>,
    ) {
        if self.id(Ordering::Acquire) == id {
            return;
        }
        // It changes hands to an heir under this lock, so none is missed between look and sleep.
        let mut g = self.heirs();
        while self.id(SeqCst) != id {
            g = park(&self.inherited, g);
        }
    }

    fn heirs(&self) -> MutexGuard<'_, Heirs> {
        self.heirs.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[cold]
    fn hand_over(&self) {
        let mut g = self.heirs();
        let next = g.as_deref_mut().and_then(VecDeque::pop_front);
        let more = g.as_deref().is_some_and(|q| !q.is_empty());
        self.id
            .store(next.unwrap_or(0) | if more { HEIRS } else { 0 }, SeqCst);
        drop(g);
        self.inherited.notify_all();
    }

    /// Hands it to the oldest heir. With none, frees it and wakes one parked thread, if any and
    /// none is already waking.
    pub fn release(&self) {
        let now = self.id.load(Relaxed);
        // Only heirs change the word of an owned mutex: a swap that fails has found the first.
        if now & HEIRS != 0 || self.id.compare_exchange(now, 0, SeqCst, Relaxed).is_err() {
            self.hand_over();
            return;
        }
        if self.waiters.load(SeqCst) > 0 && !self.woken.swap(true, SeqCst) {
            // Pass through the parking lock so a waiter between its failed swap and its park
            // has parked, then wake one after dropping it (a waiter woken under the lock
            // would only block on it again).
            drop(lock(&self.park));
            self.wake.notify_one();
        }
    }
}

/// The write bit of a [`Shared`]'s state word; the low bits count readers.
const WRITER: u32 = 1 << 31;

/// A reader-writer lock's state.
pub struct Shared {
    /// [`WRITER`] | read count.
    state: AtomicU32,
    /// Threads parked (or about to park) on `wake`.
    parked: AtomicU32,
    /// Writers among them: new readers wait while there are any.
    writers_waiting: AtomicU32,
    park: Mutex<()>,
    wake: Condvar,
}

impl Shared {
    new_fn! {
        Self {
            state: AtomicU32::new(0),
            parked: AtomicU32::new(0),
            writers_waiting: AtomicU32::new(0),
            park: Mutex::new(()),
            wake: Condvar::new(),
        }
    }

    pub fn reset(&self) {
        self.state.store(0, Relaxed);
    }

    pub fn written(&self) -> bool {
        self.state.load(Relaxed) & WRITER != 0
    }

    pub fn parked(&self) -> u32 {
        self.parked.load(SeqCst)
    }

    /// Adds a reader, unless a writer holds the lock or waits for it. The count only ever holds
    /// real readers: one added on trial and taken back could be dropped in between by a guest
    /// that unlocks twice, or be wiped by a destroy, and it woke parked threads for nothing.
    ///
    /// Its failures are `SeqCst` as well: a thread sleeps on them.
    pub fn try_read(&self) -> bool {
        self.writers_waiting.load(SeqCst) == 0
            && self
                .state
                .try_update(SeqCst, SeqCst, |s| (s & WRITER == 0).then_some(s + 1))
                .is_ok()
    }

    /// Drops a reader: false (and nothing changed) when none holds it.
    pub fn drop_reader(&self) -> bool {
        let was = self.state.try_update(SeqCst, Relaxed, |s| {
            (s & WRITER == 0 && s != 0).then(|| s - 1)
        });
        if was == Ok(1) {
            self.wake_parked();
        }
        was.is_ok()
    }

    /// As [`Self::try_read`], a thread sleeps on its failure.
    pub fn try_write(&self) -> bool {
        self.state
            .compare_exchange(0, WRITER, SeqCst, SeqCst)
            .is_ok()
    }

    /// Drops the writer without a wake.
    pub fn drop_writer(&self) {
        self.state.fetch_and(!WRITER, SeqCst);
    }

    /// Wakes parked threads, if any, after a release.
    pub fn wake_parked(&self) {
        if self.parked.load(SeqCst) != 0 {
            drop(lock(&self.park));
            self.wake.notify_all();
        }
    }

    /// Parks until `take` succeeds; false when `park` says that time ran out.
    pub fn wait(
        &self,
        write: bool,
        take: impl Fn() -> bool,
        mut park: impl for<'a> FnMut(&'a Condvar, MutexGuard<'a, ()>) -> (MutexGuard<'a, ()>, bool),
    ) -> bool {
        let mut g = lock(&self.park);
        self.parked.fetch_add(1, SeqCst);
        if write {
            self.writers_waiting.fetch_add(1, SeqCst);
        }
        let got = loop {
            if take() {
                break true;
            }
            let late;
            (g, late) = park(&self.wake, g);
            if late {
                break false;
            }
        };
        self.parked.fetch_sub(1, SeqCst);
        if write && self.writers_waiting.fetch_sub(1, SeqCst) == 1 && !got {
            // The last waiting writer gave up: readers it held back may go.
            drop(g);
            self.wake.notify_all();
        }
        got
    }
}

/// One thread at a time does the work that several post. A poster stores its work (`SeqCst`),
/// then asks for the turn; refused, it leaves the work to whoever has it. So who gives the turn
/// up looks for work once more after that, with a `SeqCst` load.
pub struct Turn(AtomicBool);

impl Turn {
    new_fn! {
        Self(AtomicBool::new(false))
    }

    /// False when another thread has it.
    pub fn take(&self) -> bool {
        // Its failure too: a poster leaves its work on it.
        self.0.compare_exchange(false, true, SeqCst, SeqCst).is_ok()
    }

    /// SeqCst, not `Release`: the look for more work must not come before it.
    pub fn give(&self) {
        self.0.store(false, SeqCst);
    }

    pub fn taken(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}
