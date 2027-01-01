//! Holding the world: the title stands still, wherever it is, while the host's menu is open.
//!
//! The title's main thread calls [`point`] once a frame. While the host wants the world held
//! ([`want`]) that call does not return: the guest's clocks stop ([`crate::clock`]), the mixer
//! stops asking for sound and the output pauses with what it had queued, and the vblank stops
//! counting ([`held`]). The host goes on presenting the last frame with its menu over it. Then
//! everything goes on from the same instant, so a movie, a cutscene's speech and a race's timer
//! are where they were, with nothing skipped or made up for.
//!
//! Only the main thread is stopped by force. The title's other threads run out of work by
//! themselves: they wait on the main thread, on sound being used up or on the clock. Reading
//! from disc goes on, and a title that doesn't call [`point`] while it loads loads behind the
//! menu.
//!
//! Timed waits count on the guest's clock ([`crate::clock::Deadline`]), so those threads' sleeps
//! and time-outs stand still with it, and nothing times out because of a pause.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// Who wants the world held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Who {
    Menu = 1,
    /// The app is in the background.
    Background = 2,
}

/// The [`Who`]s that want it, a bit each. Relaxed reads on the frame's path: a hold a frame
/// late is no harm, and the lock below orders what matters.
static WANTED: AtomicU32 = AtomicU32::new(0);
/// The world stands still now.
static HELD: AtomicBool = AtomicBool::new(false);
/// Pairs [`WANTED`] and [`HELD`]'s changes with [`CHANGED`], so no wait misses one.
static GATE: Mutex<()> = Mutex::new(());
static CHANGED: Condvar = Condvar::new();

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Asks for the world to be held, or lets it go. It stands still from the next [`point`] on.
pub fn want(who: Who, on: bool) {
    let _g = lock(&GATE);
    if on {
        WANTED.fetch_or(who as u32, Ordering::Relaxed);
    } else {
        WANTED.fetch_and(!(who as u32), Ordering::Relaxed);
    }
    CHANGED.notify_all();
}

/// Whether anyone wants the world held.
#[inline]
#[must_use]
pub fn wanted() -> bool {
    WANTED.load(Ordering::Relaxed) != 0
}

/// Whether the world stands still now.
#[inline]
#[must_use]
pub fn held() -> bool {
    HELD.load(Ordering::Acquire)
}

/// The main thread, once a frame, where it holds no lock of the title's: returns at once unless
/// the world is to be held. `tick` runs every few milliseconds of a hold: the title is not
/// reading the controllers then, and the menu needs them.
#[inline]
pub fn point(tick: impl FnMut()) {
    if wanted() {
        stand_still(tick);
    }
}

/// Starts the world again however the hold ends.
struct Standing(Instant);

impl Standing {
    fn new() -> Self {
        crate::clock::stop();
        HELD.store(true, Ordering::Release);
        eprintln!("[world] held at {} ms", crate::clock::guest_us() / 1000);
        Self(Instant::now())
    }
}

impl Drop for Standing {
    fn drop(&mut self) {
        let _g = lock(&GATE);
        crate::clock::start();
        HELD.store(false, Ordering::Release);
        CHANGED.notify_all();
        eprintln!(
            "[world] goes on at {} ms, after {} ms",
            crate::clock::guest_us() / 1000,
            self.0.elapsed().as_millis()
        );
    }
}

#[cold]
fn stand_still(mut tick: impl FnMut()) {
    let _still = Standing::new();
    loop {
        tick();
        let g = lock(&GATE);
        if !wanted() {
            return;
        }
        drop(CHANGED.wait_timeout(g, Duration::from_millis(4)));
    }
}

/// The mixer's thread between blocks: returns at once unless the world stands still, and then
/// only when it goes on, with the output paused in between.
#[inline]
pub fn audio_wait() {
    if held() {
        audio_stand_still();
    }
}

#[cold]
fn audio_stand_still() {
    crate::audio::device::hold();
    let mut g = lock(&GATE);
    while held() {
        g = CHANGED.wait(g).unwrap_or_else(PoisonError::into_inner);
    }
    drop(g);
    crate::audio::device::release();
}

/// The world is one: tests that stop it take turns.
#[cfg(test)]
pub(crate) fn test_lock() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    lock(&ONE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::timebase;
    use std::sync::atomic::AtomicUsize;

    fn until(what: &str, f: impl Fn() -> bool) {
        let t = Instant::now();
        while !f() {
            assert!(t.elapsed() < Duration::from_secs(5), "{what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_frame_passes_straight_through() {
        let _one = test_lock();
        point(|| panic!("nothing holds the world"));
        assert!(!held());
    }

    /// Lets the world and the test's threads go when a check fails: the test hung without a word.
    struct Ends<'a>(&'a AtomicBool);

    impl Drop for Ends<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
            want(Who::Menu, false);
            want(Who::Background, false);
        }
    }

    /// The whole hold: the clock, the mixer and the main thread stop, and all go on from the same
    /// instant.
    #[test]
    fn the_world_stops_and_goes_on() {
        let _one = test_lock();
        let (frames, blocks) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let (stop, ticks) = (AtomicBool::new(false), AtomicUsize::new(0));
        std::thread::scope(|t| {
            let _ends = Ends(&stop);
            t.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    point(|| {
                        ticks.fetch_add(1, Ordering::Relaxed);
                    });
                    frames.fetch_add(1, Ordering::Relaxed);
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
            t.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    audio_wait();
                    blocks.fetch_add(1, Ordering::Relaxed);
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
            until("the world runs", || frames.load(Ordering::Relaxed) > 5);

            want(Who::Menu, true);
            until("held", held);
            std::thread::sleep(Duration::from_millis(60));
            let was = (
                timebase(),
                frames.load(Ordering::Relaxed),
                blocks.load(Ordering::Relaxed),
            );
            std::thread::sleep(Duration::from_millis(200));
            assert_eq!(timebase(), was.0, "the clock stands still");
            assert_eq!(frames.load(Ordering::Relaxed), was.1, "no frame");
            assert_eq!(blocks.load(Ordering::Relaxed), was.2, "no sound");
            // On a full machine the thread seldom gets its turn.
            until("the menu is served", || ticks.load(Ordering::Relaxed) > 10);

            // The app went to the background with the menu open: closing the menu isn't enough.
            want(Who::Background, true);
            want(Who::Menu, false);
            std::thread::sleep(Duration::from_millis(30));
            assert!(held());
            want(Who::Background, false);
            until("let go", || !held());
            until("frames again", || frames.load(Ordering::Relaxed) > was.1);
            until("sound again", || blocks.load(Ordering::Relaxed) > was.2);
            assert!(timebase() - was.0 < crate::clock::TIMEBASE_HZ, "no jump");
        });
    }
}
