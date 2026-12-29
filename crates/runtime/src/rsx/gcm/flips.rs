//! Flips: what a title asks for, when the RSX has done it, and the status the title polls.
//!
//! A flip is outstanding from the call until a beat of the display clock finds that the RSX has
//! executed it ([`Flips::beat`]). A flip in the command stream is executed when the walker reaches
//! its marker, one outside the stream at once. The completion then waits for a guest thread to
//! deliver it ([`super::pump`]), so a title may have asked for another flip by then: each request
//! has a number, and a completion only marks the status done when no newer one has been made.

use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU32, AtomicU64};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// `CELL_GCM_FLIP_STATUS_*`.
pub const DONE: u32 = 0;
pub const WAITING: u32 = 1;
/// `CELL_GCM_DISPLAY_VSYNC`.
pub const VSYNC: u32 = 2;

/// Where a flip goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Via {
    /// Into the command stream, where its marker is already.
    Stream,
    /// Past it: the RSX has done it now.
    Direct,
}

/// Words, by the names a capture records them under. The lock is held over every change that takes
/// more than one of them.
pub struct Flips {
    lock: Mutex<()>,
    pub mode: AtomicU32,
    pub status: AtomicU32,
    /// The number of the last request.
    pub asked: AtomicU32,
    /// The request the last completion stands for.
    pub completing: AtomicU32,
    /// Flips of the command stream: asked for, and seen executed by a beat.
    announced: AtomicU32,
    pub completed: AtomicU32,
    /// Flips past the stream since the last beat that completed them.
    pub direct: AtomicU32,
    pub last_time: AtomicU64,
    /// Low half: the flips to show so far. High half: 1 while one waits to be presented. One word,
    /// or a present between the two would show the flip twice.
    pub shown: AtomicU64,
}

const UNPRESENTED: u64 = 1 << 32;

impl Flips {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lock: Mutex::new(()),
            mode: AtomicU32::new(VSYNC),
            status: AtomicU32::new(DONE),
            asked: AtomicU32::new(0),
            completing: AtomicU32::new(0),
            announced: AtomicU32::new(0),
            completed: AtomicU32::new(0),
            direct: AtomicU32::new(0),
            last_time: AtomicU64::new(0),
            shown: AtomicU64::new(0),
        }
    }

    fn lock(&self) -> MutexGuard<'_, ()> {
        self.lock.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The caller has the lock.
    fn wait_for_a_new_one(&self) {
        self.status.store(WAITING, Relaxed);
        self.asked.fetch_add(1, Relaxed);
    }

    /// The title asks for a flip at guest time `now`. All of it is one step to a beat: one that
    /// took the flip before the status said so would leave the title waiting for good.
    pub fn request(&self, via: Via, now: u64) {
        let _g = self.lock();
        let count = match via {
            Via::Stream => &self.announced,
            Via::Direct => &self.direct,
        };
        count.fetch_add(1, Relaxed);
        self.wait_for_a_new_one();
        self.last_time.store(now, Relaxed);
    }

    /// `cellGcmResetFlipStatus`: before a flip the title makes itself.
    pub fn expect(&self) {
        let _g = self.lock();
        self.wait_for_a_new_one();
    }

    /// The status is done, whatever is outstanding.
    pub fn set_done(&self) {
        let _g = self.lock();
        self.status.store(DONE, Release);
    }

    /// Nothing is outstanding any more. `reached` flips of the stream have been executed.
    pub fn reset(&self, reached: u32, now: u64) {
        let _g = self.lock();
        self.mode.store(VSYNC, Relaxed);
        self.status.store(DONE, Release);
        // A completion still on its way is for a request before this.
        self.asked.fetch_add(1, Relaxed);
        self.completed.store(self.known(reached), Relaxed);
        self.direct.store(0, Relaxed);
        self.last_time.store(now, Relaxed);
    }

    /// Of `reached` flips, those the title has announced. The walker can be past a marker before
    /// the call that wrote it has got to [`Self::request`]; that flip is the next beat's.
    fn known(&self, reached: u32) -> u32 {
        let announced = self.announced.load(Relaxed);
        if announced.wrapping_sub(reached).cast_signed() < 0 {
            announced
        } else {
            reached
        }
    }

    /// A beat of the display clock: whether it completes a flip, with `reached` flips of the stream
    /// executed. All there are complete together, those of the stream and those past it on a beat
    /// of their own. With none outstanding there is nothing to report: a title that has just reset
    /// the status would take that for its next flip.
    pub fn beat(&self, reached: u32) -> bool {
        let _g = self.lock();
        let reached = self.known(reached);
        let done =
            self.completed.swap(reached, Relaxed) != reached || self.direct.swap(0, Relaxed) != 0;
        if done {
            self.stamp();
        }
        done
    }

    /// `GCM_FLIP_NEEDS_FIFO`: a completion for the last request, outstanding or not.
    pub fn complete_last(&self) {
        let _g = self.lock();
        self.stamp();
    }

    /// The caller has the lock.
    fn stamp(&self) {
        self.completing.store(self.asked.load(Relaxed), Relaxed);
    }

    /// A completion reaches the title.
    pub fn deliver(&self) {
        let _g = self.lock();
        if self.completing.load(Relaxed) == self.asked.load(Relaxed) {
            self.status.store(DONE, Release);
        }
    }

    pub fn status(&self) -> u32 {
        self.status.load(Acquire)
    }

    /// `cellGcmSetWaitFlip`: until the flip is done, 64 checks a millisecond apart at most.
    ///
    /// The thread delivers what is due itself; in a title with one thread nobody else would. A
    /// flip still outstanding after that is left to its beat. Calling it done skipped its handler,
    /// and inFAMOUS 2, which writes its next `put` there, hung.
    pub fn wait(&self, deliver: impl Fn(), sleep: impl Fn(Duration)) {
        for _ in 0..64 {
            if self.status() != WAITING {
                return;
            }
            deliver();
            if self.status() != WAITING {
                return;
            }
            sleep(Duration::from_millis(1));
        }
    }

    /// There is a flip to show. `now` also asks for its present before the walker goes on, so that
    /// no command of the next frame gets into it.
    pub fn show(&self, now: bool) {
        let flag = if now { UNPRESENTED } else { 0 };
        let next = |v: u64| {
            let count = v as u32;
            v & UNPRESENTED | flag | u64::from(count.wrapping_add(1))
        };
        self.shown.update(AcqRel, Acquire, next);
    }

    /// The flips to show so far: a frame boundary for whoever presents.
    pub fn count(&self) -> u32 {
        self.shown.load(Acquire) as u32
    }

    /// Whether a flip waits to be presented. Once for each.
    pub fn take_unpresented(&self) -> bool {
        self.shown.fetch_and(!UNPRESENTED, AcqRel) & UNPRESENTED != 0
    }
}

impl Default for Flips {
    fn default() -> Self {
        Self::new()
    }
}
