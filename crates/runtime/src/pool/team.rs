//! The threads that help, and the batches they help with. The primitives come from the parent
//! module, so that `loom_tests` can include this file with loom's.
//!
//! A batch lives on its caller's stack. Helpers find it in the list under the lock and count
//! themselves in there, so once the caller has taken it off the list and the count is 0, nobody
//! has it any more.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::PoisonError;

use super::sync::{AtomicBool, AtomicUsize, Condvar, Mutex, MutexGuard, Ordering, pause};

/// Looks at a helper that is at its last task before the caller sleeps: about 10 us.
const LOOKS: u32 = if cfg!(test) { 1 } else { 700 };

struct Batch<'a> {
    task: &'a (dyn Fn(usize) + Sync),
    tasks: usize,
    /// The first task nobody has taken; may go past `tasks`.
    next: AtomicUsize,
    /// Helpers in it. Changed under the lock only.
    inside: AtomicUsize,
    panicked: AtomicBool,
}

impl Batch<'_> {
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.tasks {
                return;
            }
            (self.task)(i);
        }
    }
    fn open(&self) -> bool {
        self.next.load(Ordering::Relaxed) < self.tasks
    }
}

/// A batch in the list, without its lifetime.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Listed(*const Batch<'static>);

// SAFETY: a `Batch` is `Sync`: its task is, and the rest are atomics. That it's still there is what
// the list and the count are for (above).
unsafe impl Send for Listed {}

struct State {
    batches: Vec<Listed>,
    helpers: usize,
    asleep: usize,
    stopping: bool,
}

pub struct Team {
    state: Mutex<State>,
    /// There is a batch, or the end.
    work: Condvar,
    /// The last helper left some batch.
    left: Condvar,
}

impl Default for Team {
    fn default() -> Self {
        Self::new()
    }
}

/// Takes the batch off the list and waits for its helpers, also when a task of the caller's own
/// panics: they work with what's on its stack.
struct Listing<'a> {
    team: &'a Team,
    batch: &'a Batch<'a>,
    listed: Listed,
}

impl Drop for Listing<'_> {
    fn drop(&mut self) {
        // Tasks are left only after a panic.
        self.batch
            .next
            .fetch_max(self.batch.tasks, Ordering::Relaxed);
        let inside = || self.batch.inside.load(Ordering::Acquire);
        let mut state = self.team.lock();
        state.batches.retain(|b| *b != self.listed);
        if inside() == 0 {
            return;
        }
        drop(state);
        for _ in 0..LOOKS {
            if inside() == 0 {
                return;
            }
            pause();
        }
        let mut state = self.team.lock();
        while inside() != 0 {
            state = self
                .team
                .left
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

impl Team {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Mutex::new(State {
                batches: Vec::new(),
                helpers: 0,
                asleep: 0,
                stopping: false,
            }),
            work: Condvar::new(),
            left: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// How many threads help.
    #[must_use]
    pub fn helpers(&self) -> usize {
        self.lock().helpers
    }

    /// Runs `task(0)` to `task(tasks - 1)`, each once, on this thread and on helpers that are free,
    /// and returns when all are done. They start in order.
    ///
    /// # Panics
    /// When a task does.
    pub fn run(&self, tasks: usize, task: impl Fn(usize) + Sync) {
        // With one task there is nothing to share.
        self.go(tasks, tasks.saturating_sub(1), &task, || {});
    }

    /// [`Team::run`], but this thread does `own` first, while helpers begin on the tasks. Without
    /// helpers `own` comes before all of them.
    ///
    /// # Panics
    /// When a task or `own` does.
    pub fn run_beside<R>(
        &self,
        tasks: usize,
        task: impl Fn(usize) + Sync,
        own: impl FnOnce() -> R,
    ) -> R {
        self.go(tasks, tasks, &task, own)
    }

    /// `wanted`: how many helpers have something to do.
    fn go<R>(
        &self,
        tasks: usize,
        wanted: usize,
        task: &(dyn Fn(usize) + Sync),
        own: impl FnOnce() -> R,
    ) -> R {
        let batch = Batch {
            task,
            tasks,
            next: AtomicUsize::new(0),
            inside: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
        };
        let listed = Listed((&raw const batch).cast());
        let listing = {
            let mut state = self.lock();
            if state.helpers == 0 || wanted == 0 {
                None
            } else {
                state.batches.push(listed);
                let wake = wanted.min(state.asleep);
                drop(state);
                for _ in 0..wake {
                    self.work.notify_one();
                }
                Some(Listing {
                    team: self,
                    batch: &batch,
                    listed,
                })
            }
        };
        let r = own();
        batch.work();
        drop(listing);
        assert!(
            !batch.panicked.load(Ordering::Relaxed),
            "a task panicked on another thread"
        );
        r
    }

    /// Makes the calling thread a helper, until [`Team::stop`].
    pub fn serve(&self) {
        let mut state = self.lock();
        state.helpers += 1;
        while !state.stopping {
            // SAFETY: a batch in the list is still there while the lock is held.
            let open = |b: &&Listed| unsafe { (*b.0).open() };
            let Some(&found) = state.batches.iter().find(open) else {
                state.asleep += 1;
                state = self
                    .work
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
                state.asleep -= 1;
                continue;
            };
            // SAFETY: counted in below, before the lock goes, so the caller waits for this thread.
            let batch = unsafe { &*found.0 };
            batch.inside.fetch_add(1, Ordering::Relaxed);
            drop(state);
            if catch_unwind(AssertUnwindSafe(|| batch.work())).is_err() {
                batch.panicked.store(true, Ordering::Relaxed);
            }
            state = self.lock();
            // The last touch of the batch: with 0 the caller may be gone.
            if batch.inside.fetch_sub(1, Ordering::Release) == 1 {
                self.left.notify_all();
            }
        }
        state.helpers -= 1;
    }

    /// Ends the helpers, once each is done with what it's at.
    pub fn stop(&self) {
        self.lock().stopping = true;
        self.work.notify_all();
    }
}
