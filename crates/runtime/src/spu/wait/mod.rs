//! Host threads asleep in an SPU channel read, and what wakes them.
//!
//! An SPU thread that waits for a mailbox word, a signal or an event sleeps here, named by its
//! context's address. The table is shared: contexts that fall in the same bucket share a lock,
//! which costs one of them a needless wake now and then.
//!
//! The rules, for whoever adds a producer:
//!
//! 1. A producer makes its change first, then calls [`wake`]. It holds no bucket lock.
//! 2. A sleeper counts itself, then looks for the change under the bucket's lock, then sleeps.
//!    Both sides have a sequentially consistent fence between their write and their read, so at
//!    least one of them sees the other: either the sleeper finds the change or the producer finds
//!    the sleeper.
//! 3. A producer that found a sleeper passes through the bucket's lock before it notifies, so the
//!    notice can't fall between the sleeper's look and its sleep.
//! 4. A thread that must never wait on an SPU (the PPU reading its clock) uses [`try_wake`].
//! 5. Every sleep is bounded as well.

mod bucket;
mod sync {
    pub use std::sync::atomic::{AtomicU32, Ordering, fence};
    pub use std::sync::{Condvar, Mutex, MutexGuard};
}

use std::time::Duration;

use bucket::Bucket;

use super::mfc::SpuCtx;

const BUCKETS: usize = 64;

static TABLE: [Bucket; BUCKETS] = [const {
    Bucket {
        sleepers: sync::AtomicU32::new(0),
        lock: sync::Mutex::new(()),
        wake: sync::Condvar::new(),
    }
}; BUCKETS];

/// Contexts are large and 16-byte aligned, on heaps and stacks: fold the page bits in.
const fn bucket(ctx: usize) -> &'static Bucket {
    &TABLE[((ctx >> 6) ^ (ctx >> 14)) % BUCKETS]
}

/// Sleeps until [`wake`] is called for `ctx`, at most `limit`; not at all when `ready` already
/// holds. May return early. `ready` runs under the bucket's lock: it must not block, wake
/// anything or leave the function.
pub fn sleep(ctx: usize, limit: Duration, ready: impl FnOnce() -> bool) {
    bucket(ctx).sleep(limit, ready);
}

/// Wakes `ctx`'s thread if it sleeps, after a change it may be waiting for. A load when nobody
/// does, which is nearly always: this runs for every write to a reserved line.
#[inline]
pub fn wake(ctx: usize) {
    bucket(ctx).wake();
}

/// [`wake`] for a thread that must never wait: false, and nobody woken, when a sleeper holds the
/// lock just now. It is then about to look for itself.
pub fn try_wake(ctx: usize) -> bool {
    bucket(ctx).try_wake()
}

/// `void spu_ch_wake(spu_context*)`: [`wake`] for a C producer (a mailbox word, a signal).
#[unsafe(no_mangle)]
pub extern "C" fn spu_ch_wake(ctx: *mut SpuCtx) {
    if !ctx.is_null() {
        wake(ctx.addr());
    }
}

#[cfg(test)]
mod loom_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::Instant;

    const LONG: Duration = Duration::from_secs(20);

    /// Two threads hand a counter back and forth, each asleep until the other has moved it. One
    /// lost wake is a 20 s sleep.
    #[test]
    fn no_wake_is_lost() {
        const N: u32 = 40_000;
        let turn = Arc::new(AtomicU32::new(0));
        let (a, b) = (0x10_0040usize, 0x20_0080usize);
        let start = Instant::now();
        let play = |me: usize, other: usize, parity: u32| {
            let turn = Arc::clone(&turn);
            std::thread::spawn(move || {
                for i in (parity..N).step_by(2) {
                    while turn.load(Ordering::Relaxed) != i {
                        sleep(me, LONG, || turn.load(Ordering::Relaxed) == i);
                    }
                    turn.store(i + 1, Ordering::Relaxed);
                    wake(other);
                }
            })
        };
        let (x, y) = (play(a, b, 0), play(b, a, 1));
        x.join().unwrap();
        y.join().unwrap();
        assert_eq!(turn.load(Ordering::Relaxed), N);
        assert!(start.elapsed() < LONG, "{:?}", start.elapsed());
        assert_eq!(bucket(a).sleepers.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_ready_waiter_does_not_sleep_and_a_sleep_is_bounded() {
        let start = Instant::now();
        sleep(0x4_0000, LONG, || true);
        assert!(start.elapsed() < Duration::from_secs(5));
        sleep(0x4_0000, Duration::from_millis(20), || false);
        assert!(start.elapsed() < LONG);
    }

    #[test]
    fn a_kick_never_waits_for_a_sleeper() {
        const C: usize = 0x7_0000;
        let g = bucket(C).lock.lock().unwrap();
        assert!(!try_wake(C));
        drop(g);
        let t = std::thread::spawn(|| {
            let start = Instant::now();
            sleep(C, LONG, || false);
            start.elapsed()
        });
        while bucket(C).sleepers.load(Ordering::Relaxed) == 0 {
            std::thread::yield_now();
        }
        while !t.is_finished() {
            try_wake(C);
            std::thread::yield_now();
        }
        assert!(t.join().unwrap() < LONG);
    }
}
