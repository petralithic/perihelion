//! A wake-up one thread sends another, kept until it is taken.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// What a wait does to a set event.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reset {
    /// One wait takes it.
    Auto,
    /// It stays set: every wait returns from then on.
    Never,
}

/// A flag to sleep on. Each has its own lock, so events do not hold each other up.
#[derive(Debug)]
pub struct Event {
    set: Mutex<bool>,
    changed: Condvar,
    reset: Reset,
}

impl Event {
    #[must_use]
    pub const fn new(reset: Reset, set: bool) -> Self {
        Self {
            set: Mutex::new(set),
            changed: Condvar::new(),
            reset,
        }
    }

    fn lock(&self) -> MutexGuard<'_, bool> {
        self.set.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Sets it. Setting a set event changes nothing.
    pub fn set(&self) {
        let was = std::mem::replace(&mut *self.lock(), true);
        if !was {
            match self.reset {
                Reset::Auto => self.changed.notify_one(),
                Reset::Never => self.changed.notify_all(),
            }
        }
    }

    /// Waits until it is set, at most `limit` (`None`: for as long as it takes). Whether it was.
    pub fn wait(&self, limit: Option<Duration>) -> bool {
        let mut set = self.lock();
        match limit {
            None => {
                set = self
                    .changed
                    .wait_while(set, |set| !*set)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            Some(limit) if !*set && !limit.is_zero() => {
                set = self
                    .changed
                    .wait_timeout_while(set, limit, |set| !*set)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
            Some(_) => {}
        }
        let was = *set;
        if self.reset == Reset::Auto {
            *set = false;
        }
        was
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::thread;
    use std::time::Instant;

    const NOW: Option<Duration> = Some(Duration::ZERO);

    #[test]
    fn one_wait_takes_an_auto_event() {
        let e = Event::new(Reset::Auto, true);
        assert!(e.wait(NOW));
        assert!(!e.wait(NOW));
        e.set();
        e.set();
        assert!(e.wait(None));
        assert!(!e.wait(NOW), "two sets before a wait are one wake-up");
    }

    #[test]
    fn a_lasting_event_stays_set() {
        let e = Event::new(Reset::Never, false);
        assert!(!e.wait(NOW));
        e.set();
        assert!(e.wait(NOW) && e.wait(None));
    }

    #[test]
    fn an_unset_event_times_out() {
        let e = Event::new(Reset::Auto, false);
        let t = Instant::now();
        assert!(!e.wait(Some(Duration::from_millis(20))));
        assert!(t.elapsed() >= Duration::from_millis(20));
    }

    /// Each set is taken by one of several waiters; none is lost and none counts twice.
    #[test]
    fn each_set_wakes_one_waiter() {
        const N: u32 = 2000;
        let (ready, taken) = (
            Event::new(Reset::Auto, false),
            Event::new(Reset::Auto, false),
        );
        let got = AtomicU32::new(0);
        thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| {
                    loop {
                        ready.wait(None);
                        let n = got.fetch_add(1, Ordering::AcqRel);
                        if n >= N {
                            ready.set();
                            return;
                        }
                        taken.set();
                    }
                });
            }
            for _ in 0..N {
                ready.set();
                assert!(taken.wait(Some(Duration::from_secs(10))));
            }
            assert_eq!(got.load(Ordering::Acquire), N);
            ready.set();
        });
    }
}
