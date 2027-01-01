//! [`super::words`] on loom: every interleaving, with every stale value a load may return.

use loom::thread;
use std::sync::Arc;

/// What `words` uses, on loom.
///
/// loom takes a `SeqCst` access for `AcqRel` and only a `SeqCst` fence for what it is, so it
/// would find fault with correct code. Here a `SeqCst` load or swap that follows a `SeqCst` write
/// of the same thread has that fence in between, as the CPU orders them; behind a weaker write it
/// has none. A swap that fails is first a load in its failure ordering: loom's own always reads
/// the newest value.
mod sync {
    use loom::sync::atomic as la;
    pub use loom::sync::{Mutex, MutexGuard};
    use std::cell::Cell;
    pub use std::sync::atomic::Ordering;
    use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, SeqCst};

    loom::thread_local!(static WROTE_SC: Cell<bool> = Cell::new(false));

    fn before(o: Ordering) {
        if o == SeqCst && WROTE_SC.with(Cell::get) {
            la::fence(SeqCst);
        }
    }

    fn wrote(o: Ordering) {
        WROTE_SC.with(|w| w.set(o == SeqCst));
    }

    macro_rules! new_fn {
        ($($body:tt)*) => {
            pub fn new() -> Self {
                $($body)*
            }
        };
    }
    pub(super) use new_fn;

    macro_rules! atomic {
        ($name:ident, $t:ty) => {
            pub struct $name(la::$name);
            #[allow(dead_code, reason = "each type uses some")]
            impl $name {
                pub fn new(v: $t) -> Self {
                    Self(la::$name::new(v))
                }
                pub fn load(&self, o: Ordering) -> $t {
                    before(o);
                    self.0.load(if o == SeqCst { Acquire } else { o })
                }
                pub fn store(&self, v: $t, o: Ordering) {
                    self.0
                        .store(v, if o == SeqCst { Ordering::Release } else { o });
                    wrote(o);
                }
                pub fn swap(&self, v: $t, o: Ordering) -> $t {
                    before(o);
                    let was = self.0.swap(v, if o == SeqCst { AcqRel } else { o });
                    wrote(o);
                    was
                }
                pub fn compare_exchange(
                    &self,
                    from: $t,
                    to: $t,
                    o: Ordering,
                    fail: Ordering,
                ) -> Result<$t, $t> {
                    let seen = self.load(fail);
                    if seen != from {
                        return Err(seen);
                    }
                    let o = if o == SeqCst { AcqRel } else { o };
                    let r = self.0.compare_exchange(from, to, o, Relaxed);
                    if r.is_ok() {
                        wrote(SeqCst);
                    }
                    r
                }
                pub fn compare_exchange_weak(
                    &self,
                    from: $t,
                    to: $t,
                    o: Ordering,
                    fail: Ordering,
                ) -> Result<$t, $t> {
                    self.compare_exchange(from, to, o, fail)
                }
            }
        };
    }
    atomic!(AtomicBool, bool);
    atomic!(AtomicI32, i32);
    atomic!(AtomicU32, u32);
    atomic!(AtomicU64, u64);

    macro_rules! arithmetic {
        ($name:ident, $t:ty) => {
            #[allow(dead_code, reason = "each type uses some")]
            impl $name {
                pub fn fetch_add(&self, v: $t, o: Ordering) -> $t {
                    before(o);
                    let was = self.0.fetch_add(v, AcqRel);
                    wrote(o);
                    was
                }
                pub fn fetch_sub(&self, v: $t, o: Ordering) -> $t {
                    before(o);
                    let was = self.0.fetch_sub(v, AcqRel);
                    wrote(o);
                    was
                }
                pub fn fetch_and(&self, v: $t, o: Ordering) -> $t {
                    before(o);
                    let was = self.0.fetch_and(v, AcqRel);
                    wrote(o);
                    was
                }
                pub fn try_update(
                    &self,
                    o: Ordering,
                    fail: Ordering,
                    f: impl Fn($t) -> Option<$t>,
                ) -> Result<$t, $t> {
                    let mut v = self.load(fail);
                    while let Some(to) = f(v) {
                        match self.compare_exchange(v, to, o, fail) {
                            Ok(was) => return Ok(was),
                            Err(now) => v = now,
                        }
                    }
                    Err(v)
                }
            }
        };
    }
    arithmetic!(AtomicI32, i32);
    arithmetic!(AtomicU32, u32);

    pub struct Condvar(loom::sync::Condvar);
    impl Condvar {
        pub fn new() -> Self {
            Self(loom::sync::Condvar::new())
        }
        pub fn wait<'a, T>(&self, g: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
            self.0.wait(g).unwrap()
        }
        pub fn notify_one(&self) {
            self.0.notify_one();
        }
        pub fn notify_all(&self) {
            self.0.notify_all();
        }
    }
}

#[path = "words.rs"]
#[allow(dead_code, reason = "some of it is for the callers alone")]
#[allow(clippy::duplicate_mod, reason = "on loom's types here")]
mod words;

use sync::{AtomicU32, Condvar, Ordering::SeqCst};
use words::{Count, Owner, Shared, Turn};

/// loom reports a thread that sleeps for good as a deadlock.
fn model(f: impl Fn() + Sync + Send + 'static) {
    let mut b = loom::model::Builder::new();
    b.preemption_bound = Some(3);
    b.check(f);
}

#[test]
fn a_post_reaches_the_thread_that_is_about_to_wait() {
    model(|| {
        let s = Arc::new((Count::new(), Condvar::new()));
        s.0.reset(0);
        let t = Arc::clone(&s);
        let waiter = thread::spawn(move || {
            assert!(t.0.wait(|_, g| (t.1.wait(g), false)));
        });
        assert!(s.0.give(1, 1, |n| (0..n).for_each(|_| s.1.notify_one())));
        waiter.join().unwrap();
        assert_eq!((s.0.value(), s.0.waiters()), (0, 0));
    });
}

#[test]
fn an_unlock_reaches_the_thread_that_is_about_to_wait() {
    model(|| {
        let m = Arc::new(Owner::new());
        assert!(m.try_take(1));
        let t = Arc::clone(&m);
        let waiter = thread::spawn(move || {
            assert!(t.take(2, |cv, g| (cv.wait(g), false)));
            t.release();
        });
        m.release();
        waiter.join().unwrap();
        assert_eq!((m.id(SeqCst), m.waiters()), (0, 0));
    });
}

/// A signal races the owner's unlock. From the signal on the heir is next: the signaller's own
/// try fails until the heir has had the mutex.
#[test]
fn a_signalled_thread_gets_the_mutex_before_the_signaller() {
    model(|| {
        let s = Arc::new((Owner::new(), AtomicU32::new(0)));
        assert!(s.0.try_take(1));
        let t = Arc::clone(&s);
        let owner = thread::spawn(move || t.0.release());
        s.0.bequeath(2);
        // As in `sys_cond_wait`: an heir looks only once a signal has named it.
        let t = Arc::clone(&s);
        let heir = thread::spawn(move || {
            t.0.inherit(2, |cv, g| cv.wait(g));
            t.1.store(1, SeqCst);
            t.0.release();
        });
        if s.0.try_take(3) {
            assert_eq!(s.1.load(SeqCst), 1, "the heir was passed over");
            s.0.release();
        }
        owner.join().unwrap();
        heir.join().unwrap();
        assert_eq!((s.0.id(SeqCst), s.0.waiters()), (0, 0));
    });
}

/// Two heirs, and a thread that parks for the mutex the ordinary way: all get it.
#[test]
fn heirs_and_a_parked_thread_all_get_the_mutex() {
    model(|| {
        let m = Arc::new(Owner::new());
        assert!(m.try_take(1));
        m.bequeath(2);
        m.bequeath(3);
        let heirs = [2, 3].map(|id| {
            let t = Arc::clone(&m);
            thread::spawn(move || {
                t.inherit(id, |cv, g| cv.wait(g));
                t.release();
            })
        });
        m.release();
        assert!(m.take(1, |cv, g| (cv.wait(g), false)));
        m.release();
        for h in heirs {
            h.join().unwrap();
        }
        assert_eq!((m.id(SeqCst), m.waiters()), (0, 0));
    });
}

#[test]
fn the_end_of_a_write_reaches_a_reader_and_a_writer_about_to_wait() {
    for write in [false, true] {
        model(move || {
            let l = Arc::new(Shared::new());
            assert!(l.try_write());
            let t = Arc::clone(&l);
            let waiter = thread::spawn(move || {
                let take = || if write { t.try_write() } else { t.try_read() };
                assert!(t.wait(write, take, |cv, g| (cv.wait(g), false)));
            });
            l.drop_writer();
            l.wake_parked();
            waiter.join().unwrap();
            assert_eq!(l.parked(), 0);
        });
    }
}

#[test]
fn the_last_reader_reaches_a_writer_about_to_wait() {
    model(|| {
        let l = Arc::new(Shared::new());
        assert!(l.try_read());
        let t = Arc::clone(&l);
        let waiter = thread::spawn(move || {
            assert!(t.wait(true, || t.try_write(), |cv, g| (cv.wait(g), false)));
        });
        assert!(l.drop_reader());
        waiter.join().unwrap();
    });
}

/// Work posted while another thread has the turn is that thread's, or the poster gets the turn.
#[test]
fn no_work_is_left_when_the_turn_is_given_up() {
    model(|| {
        let s = Arc::new((Turn::new(), AtomicU32::new(0), AtomicU32::new(0)));
        // As the job chains' walker and the callback pump do it.
        fn work((turn, due, done): &(Turn, AtomicU32, AtomicU32)) {
            while turn.take() {
                done.fetch_add(due.swap(0, SeqCst), SeqCst);
                turn.give();
                if due.load(SeqCst) == 0 {
                    break;
                }
            }
        }
        let t = Arc::clone(&s);
        let other = thread::spawn(move || {
            t.1.fetch_add(1, SeqCst);
            work(&t);
        });
        s.1.fetch_add(1, SeqCst);
        work(&s);
        other.join().unwrap();
        assert_eq!(s.2.load(SeqCst), 2);
    });
}
