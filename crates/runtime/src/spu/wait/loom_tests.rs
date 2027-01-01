//! [`super::bucket`] and the slots of [`crate::spu::lost`] on loom: every interleaving, with every
//! stale value a load may return.

use std::sync::Arc;
use std::time::Duration;

use loom::thread;

/// What the two files use, on loom. Its `wait_timeout` never times out, so a wake that is lost is
/// a deadlock, which loom reports.
mod sync {
    pub use loom::hint::spin_loop as pause;
    pub use loom::sync::atomic::{AtomicU32, AtomicUsize, Ordering, fence};
    pub use loom::sync::{Condvar, Mutex, MutexGuard};
}

#[path = "bucket.rs"]
#[allow(clippy::duplicate_mod, reason = "on loom's types here")]
#[allow(dead_code, reason = "some of it is for the callers alone")]
mod bucket;
#[path = "../lost/slots.rs"]
#[allow(clippy::duplicate_mod, reason = "on loom's types here")]
mod slots;

use bucket::Bucket;
use slots::Slots;
use sync::{AtomicU32, AtomicUsize, Condvar, Mutex, Ordering};

const LONG: Duration = Duration::from_secs(1);

fn model(f: impl Fn() + Sync + Send + 'static) {
    let mut b = loom::model::Builder::new();
    b.preemption_bound = Some(3);
    b.check(f);
}

fn bucket() -> Bucket {
    Bucket {
        sleepers: AtomicU32::new(0),
        lock: Mutex::new(()),
        wake: Condvar::new(),
    }
}

/// The change and the count of sleepers are different words, and neither side orders its own: the
/// fences are what makes one of them see the other.
#[test]
fn a_change_reaches_the_thread_that_is_about_to_sleep() {
    model(|| {
        let s = Arc::new((bucket(), AtomicU32::new(0)));
        let t = Arc::clone(&s);
        let sleeper = thread::spawn(move || {
            while t.1.load(Ordering::Relaxed) == 0 {
                t.0.sleep(LONG, || t.1.load(Ordering::Relaxed) != 0);
            }
        });
        s.1.store(1, Ordering::Relaxed);
        s.0.wake();
        sleeper.join().unwrap();
        assert_eq!(s.0.sleepers.load(Ordering::Relaxed), 0);
    });
}

/// Two contexts share a bucket: a wake for one of them reaches it with the other asleep too.
#[test]
fn sharing_a_bucket_loses_no_wake() {
    model(|| {
        let s = Arc::new((bucket(), [AtomicU32::new(0), AtomicU32::new(0)]));
        let sleepers = [0, 1].map(|i| {
            let t = Arc::clone(&s);
            thread::spawn(move || {
                while t.1[i].load(Ordering::Relaxed) == 0 {
                    t.0.sleep(LONG, || t.1[i].load(Ordering::Relaxed) != 0);
                }
            })
        });
        for change in &s.1 {
            change.store(1, Ordering::Relaxed);
            s.0.wake();
        }
        for t in sleepers {
            t.join().unwrap();
        }
    });
}

/// A context's memory is gone once it has left its slot: no visitor may have it then.
#[test]
fn no_visitor_has_a_context_that_left() {
    model(|| {
        let s = Arc::new((Slots([AtomicUsize::new(0)]), AtomicU32::new(1)));
        let t = Arc::clone(&s);
        let visitor = thread::spawn(move || {
            t.0.visit(|_| assert_eq!(t.1.load(Ordering::Relaxed), 1, "it had left"));
        });
        let at = s.0.enter(0x100).unwrap();
        s.0.leave(0x100, at);
        s.1.store(0, Ordering::Relaxed);
        visitor.join().unwrap();
    });
}
