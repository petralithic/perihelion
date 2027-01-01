//! One pool of helper threads for everything that can split its work: the game's jobs, and drawing.
//!
//! The thread that has the work calls [`Team::run`] with a number of tasks and does them itself;
//! helpers that are free take some of them ([`team`]). The caller only ever does tasks of its own
//! batch, never another's, and returns once all of them are done. So a batch takes no longer than
//! on its thread alone but for the wake, and any thread may call, a helper in the middle of a task
//! too. Without helpers (a phone, a small Mac) the tasks run in a row on the calling thread.
//!
//! Idle helpers sleep until a batch wakes them. Nothing here waits by the clock: no sleep on
//! Windows is shorter than about half a millisecond.
//!
//! `PS3_POOL_THREADS` sets the number of helpers, 0 for none.

use std::sync::OnceLock;

mod sync {
    pub use std::hint::spin_loop as pause;
    pub use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    pub use std::sync::{Condvar, Mutex, MutexGuard};
}
mod team;
pub use team::Team;

#[cfg(test)]
mod loom_tests;

/// Cores left to the game's own threads: the main thread, the walker, the backend, and one for the
/// job lanes, sound and the rest, which together need less than one.
const TAKEN: usize = 4;
const MOST: usize = 6;

/// How many helpers a machine with `cores` fast cores gets.
#[must_use]
pub fn helpers_for(cores: usize) -> usize {
    cores.saturating_sub(TAKEN).min(MOST)
}

/// Everybody's pool. Its threads start at the first call.
pub fn shared() -> &'static Team {
    static SHARED: OnceLock<&'static Team> = OnceLock::new();
    SHARED.get_or_init(|| {
        let set = std::env::var("PS3_POOL_THREADS").ok();
        let helpers = set
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or_else(|| helpers_for(crate::cpu::fast_cores()))
            .min(64);
        let team: &'static Team = Box::leak(Box::new(Team::new()));
        let mut started = 0;
        for i in 0..helpers {
            let name = format!("pool {i}");
            let run = move || {
                let name = std::ffi::CString::new(format!("pool {i}")).unwrap_or_default();
                crate::thread::thread_started(&name);
                team.serve();
            };
            match std::thread::Builder::new().name(name).spawn(run) {
                Ok(_) => started += 1,
                Err(e) => {
                    eprintln!("[pool] no more than {started} helpers: {e}");
                    break;
                }
            }
        }
        eprintln!("[pool] {started} helpers");
        team
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    use std::sync::{Arc, Barrier};

    use super::{Team, helpers_for};

    /// `f` with a team of `helpers` threads, which end with it.
    fn with(helpers: usize, f: impl FnOnce(&Arc<Team>)) {
        let team = Arc::new(Team::new());
        let threads: Vec<_> = (0..helpers)
            .map(|_| {
                let team = Arc::clone(&team);
                std::thread::spawn(move || team.serve())
            })
            .collect();
        while team.helpers() < helpers {
            std::thread::yield_now();
        }
        f(&team);
        team.stop();
        for t in threads {
            t.join().unwrap();
        }
    }

    fn each_once(team: &Team, tasks: usize) {
        let done: Vec<AtomicU32> = (0..tasks).map(|_| AtomicU32::new(0)).collect();
        team.run(tasks, |i| {
            done[i].fetch_add(1, Relaxed);
        });
        assert!(done.iter().all(|d| d.load(Relaxed) == 1));
    }

    #[test]
    fn small_machines_get_no_helpers() {
        assert_eq!([1, 4, 6, 8, 12, 64].map(helpers_for), [0, 0, 2, 4, 6, 6]);
    }

    #[test]
    fn every_task_runs_once() {
        for helpers in [0, 1, 5] {
            with(helpers, |team| {
                for tasks in (0..200).chain([5000]) {
                    each_once(team, tasks);
                }
            });
        }
    }

    #[test]
    fn without_helpers_the_tasks_run_in_order_on_the_caller() {
        let me = std::thread::current().id();
        let order = std::sync::Mutex::new(Vec::new());
        Team::new().run(4, |i| {
            assert_eq!(std::thread::current().id(), me);
            order.lock().unwrap().push(i);
        });
        assert_eq!(order.into_inner().unwrap(), [0, 1, 2, 3]);
    }

    #[test]
    fn helpers_do_help() {
        with(3, |team| {
            // Passes only once four threads are in it together.
            let all = Barrier::new(4);
            team.run(4, |_| {
                all.wait();
            });
        });
    }

    #[test]
    fn many_callers_and_batches_within_tasks() {
        with(3, |team| {
            std::thread::scope(|s| {
                for _ in 0..4 {
                    s.spawn(|| {
                        for _ in 0..300 {
                            let n = AtomicU32::new(0);
                            team.run(5, |_| {
                                team.run(3, |_| {
                                    n.fetch_add(1, Relaxed);
                                });
                            });
                            assert_eq!(n.load(Relaxed), 15);
                        }
                    });
                }
            });
        });
    }

    #[test]
    fn a_caller_does_only_its_own_batch() {
        with(1, |team| {
            let (long, end) = (Barrier::new(3), Barrier::new(3));
            std::thread::scope(|s| {
                // Holds the helper and its caller.
                s.spawn(|| {
                    team.run(2, |_| {
                        long.wait();
                        end.wait();
                    });
                });
                long.wait();
                let me = std::thread::current().id();
                team.run(8, |_| assert_eq!(std::thread::current().id(), me));
                end.wait();
            });
        });
    }

    #[test]
    fn a_task_that_panics_does_so_in_the_caller_and_the_team_goes_on() {
        with(2, |team| {
            for bad in 0..6 {
                let run = || team.run(6, |i| assert_ne!(i, bad));
                assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).is_err());
                each_once(team, 50);
            }
        });
    }

    /// How long a sleeping helper takes to join in. `cargo test -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement"]
    fn wake_time() {
        with(4, |team| {
            let mut us: Vec<f64> = (0..500)
                .map(|_| {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    let t = std::time::Instant::now();
                    let both = Barrier::new(2);
                    team.run(2, |_| {
                        both.wait();
                    });
                    t.elapsed().as_secs_f64() * 1e6
                })
                .collect();
            us.sort_by(f64::total_cmp);
            println!(
                "us: median {:.1}, 90% {:.1}, most {:.1}",
                us[250], us[450], us[499]
            );
        });
    }
}
