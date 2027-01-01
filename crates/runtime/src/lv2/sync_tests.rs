//! Mutex, condition, semaphore and rwlock semantics, from `tests/sync_stress`
//! (`test_mutex_destroy.c`, `test_cond_semantics.c`, `test_sync_semantics.c`, and `main.c`'s
//! tests 1, 1b, 2 and 6).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use super::cell::{EBUSY, EDEADLK, EPERM, ESRCH, ETIMEDOUT, OK};
use super::{cond, mutex, semaphore};

const NAME: [u8; 8] = *b"MTXNAME\0";

fn new_mutex(recursive: bool) -> u32 {
    mutex::create(1, recursive, NAME).unwrap()
}

pub(super) fn until(f: impl Fn() -> bool) -> bool {
    let end = Instant::now() + Duration::from_secs(20);
    while !f() {
        if Instant::now() > end {
            return false;
        }
        thread::sleep(Duration::from_millis(1));
    }
    true
}

/// `t` waits, and still does after a while. A full machine makes that say less, never fail.
fn still_waits<T>(t: &thread::JoinHandle<T>, waiters: impl Fn() -> bool) {
    assert!(until(|| waiters() || t.is_finished()));
    thread::sleep(Duration::from_millis(50));
    assert!(!t.is_finished(), "it waits for what it is to get");
}

fn m(id: u32) -> &'static mutex::Mutex {
    mutex::get(id).unwrap()
}

#[test]
fn ownership_deadlock_and_busy() {
    let id = new_mutex(false);
    assert_eq!(m(id).name(), NAME);
    assert_eq!(mutex::trylock(id, 1), OK);
    assert_eq!(mutex::trylock(id, 1), EDEADLK, "the owner again");
    assert_eq!(m(id).count(), 1);
    assert_eq!(mutex::lock(id, 1, 0, 0), EDEADLK);
    assert_eq!(mutex::unlock(id, 2), EPERM, "not the owner");
    assert_eq!(mutex::unlock(id, 1), OK);
    assert_eq!(mutex::unlock(id, 1), EPERM, "no longer held");

    let (held, done) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
    );
    let (h2, d2) = (held.clone(), done.clone());
    let t = thread::spawn(move || {
        assert_eq!(mutex::lock(id, 2, 0, 0), OK);
        h2.store(true, Ordering::SeqCst);
        while !d2.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(mutex::unlock(id, 2), OK);
    });
    assert!(until(|| held.load(Ordering::SeqCst)));
    assert_eq!(mutex::trylock(id, 1), EBUSY);
    done.store(true, Ordering::SeqCst);
    t.join().unwrap();
    assert_eq!(mutex::destroy(id), OK);
    assert_eq!(mutex::lock(id, 1, 0, 0), ESRCH);
}

#[test]
fn huge_timeouts_wait_for_the_holder() {
    let id = new_mutex(false);
    for huge in [1u64 << 63, u64::MAX, (1 << 40) + 1] {
        assert_eq!(mutex::lock(id, 2, 0, 0), OK);
        let t = thread::spawn(move || (mutex::lock(id, 1, huge, 0), mutex::unlock(id, 1)));
        still_waits(&t, || m(id).waiters() == 1);
        assert_eq!(mutex::unlock(id, 2), OK);
        assert_eq!(t.join().unwrap(), (OK, OK));
    }
    assert_eq!(mutex::destroy(id), OK);
}

#[test]
fn a_recursive_mutex_nests_and_excludes_until_the_last_unlock() {
    // main.c test 6: between the two unlocks the owner still holds it.
    let id = new_mutex(true);
    assert_eq!(mutex::lock(id, 1, 0, 0), OK);
    assert_eq!(mutex::trylock(id, 1), OK);
    assert_eq!(mutex::lock(id, 1, 0, 0), OK);
    assert_eq!(m(id).count(), 3);
    for left in [2, 1] {
        assert_eq!(mutex::unlock(id, 1), OK);
        assert_eq!(m(id).count(), left);
        let probe = thread::spawn(move || mutex::trylock(id, 2));
        assert_eq!(probe.join().unwrap(), EBUSY, "still held at depth {left}");
    }
    assert_eq!(mutex::unlock(id, 1), OK);
    let probe = thread::spawn(move || {
        let r = mutex::trylock(id, 2);
        assert_eq!(mutex::unlock(id, 2), OK);
        r
    });
    assert_eq!(probe.join().unwrap(), OK);
    assert_eq!(mutex::destroy(id), OK);
}

#[test]
fn excludes_under_contention() {
    let id = new_mutex(false);
    let inside = Arc::new(AtomicI32::new(0));
    let total = Arc::new(AtomicU32::new(0));
    let ts: Vec<_> = (0..8u64)
        .map(|t| {
            let (inside, total) = (inside.clone(), total.clone());
            thread::spawn(move || {
                for i in 0..2000 {
                    let r = if i % 3 == 0 {
                        loop {
                            match mutex::trylock(id, t + 10) {
                                EBUSY => thread::yield_now(),
                                r => break r,
                            }
                        }
                    } else {
                        mutex::lock(id, t + 10, if i % 2 == 0 { 0 } else { 1_000_000 }, 0)
                    };
                    assert_eq!(r, OK);
                    assert_eq!(inside.fetch_add(1, Ordering::SeqCst), 0, "two holders");
                    total.fetch_add(1, Ordering::Relaxed);
                    inside.fetch_sub(1, Ordering::SeqCst);
                    assert_eq!(mutex::unlock(id, t + 10), OK);
                }
            })
        })
        .collect();
    for t in ts {
        t.join().unwrap();
    }
    assert_eq!(total.load(Ordering::Relaxed), 16000);
    assert_eq!(m(id).waiters(), 0);
    assert_eq!(mutex::destroy(id), OK);
}

#[test]
fn destroy_refuses_a_held_or_awaited_mutex() {
    let id = new_mutex(false);
    // 1. Held.
    assert_eq!(mutex::lock(id, 1, 0, 0), OK);
    assert_eq!(mutex::destroy(id), EBUSY);
    // 2. Held with a thread parked on it, which gets it once released.
    let t = thread::spawn(move || {
        let r = mutex::lock(id, 2, 0, 0);
        if r == OK {
            assert_eq!(mutex::unlock(id, 2), OK);
        }
        r
    });
    assert!(until(|| m(id).waiters() == 1));
    assert_eq!(mutex::destroy(id), EBUSY);
    assert_eq!(mutex::unlock(id, 1), OK);
    assert_eq!(t.join().unwrap(), OK);
    assert_eq!(m(id).waiters(), 0);
    // 3. A timed lock that times out gives its count back.
    assert_eq!(mutex::lock(id, 1, 0, 0), OK);
    let t = thread::spawn(move || mutex::lock(id, 2, 20_000, 0));
    assert_eq!(t.join().unwrap(), ETIMEDOUT);
    assert_eq!(m(id).waiters(), 0);
    // 4. A condition wait's re-lock counts as a waiter.
    let cid = cond::create(id, *b"CONDNAME").unwrap();
    let t = thread::spawn(move || {
        assert_eq!(mutex::lock(id, 3, 0, 0), OK);
        assert_eq!(cond::signal(cid, false), OK);
        assert!(until(|| m(id).waiters() == 1));
        assert_eq!(mutex::destroy(id), EBUSY);
        assert_eq!(mutex::unlock(id, 3), OK);
    });
    // Still held by this thread: the helper gets it only once the wait releases it.
    assert_eq!(cond::wait(cid, 1, 0), OK);
    t.join().unwrap();
    assert_eq!(mutex::unlock(id, 1), OK);
    assert_eq!(cond::destroy(cid), OK);
    // 5. Free: destroyed, then gone.
    assert_eq!(mutex::destroy(id), OK);
    assert_eq!(mutex::destroy(id), ESRCH);
}

#[test]
fn a_condition_wait_needs_the_mutex_and_restores_its_depth() {
    /// 20 s: only a lost wake-up lasts so long.
    const LONG: u64 = 20_000_000;
    let id = new_mutex(true);
    let cid = cond::create(id, *b"CONDNAME").unwrap();
    assert_eq!(cond::wait(cid, 1, 1000), EPERM, "not holding the mutex");
    assert_eq!(cond::create(0xFFFF, NAME), Err(ESRCH));

    // Signalled at depth 2.
    assert_eq!(mutex::lock(id, 1, 0, 0), OK);
    assert_eq!(mutex::lock(id, 1, 0, 0), OK);
    let t = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        assert_eq!(mutex::lock(id, 2, LONG, 0), OK, "the waiter released it");
        assert_eq!(cond::signal(cid, false), OK);
        assert_eq!(mutex::unlock(id, 2), OK);
    });
    assert_eq!(cond::wait(cid, 1, LONG), OK);
    assert_eq!((m(id).owner(), m(id).count()), (1, 2));
    t.join().unwrap();

    // A host wakeup that picked nobody: the wait goes back to sleep and times out.
    let t = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        cond::wake_spuriously(cid);
    });
    assert_eq!(cond::wait(cid, 1, 100_000), ETIMEDOUT);
    assert_eq!((m(id).owner(), m(id).count()), (1, 2));
    t.join().unwrap();
    assert_eq!(mutex::unlock(id, 1), OK);
    assert_eq!(mutex::unlock(id, 1), OK);
    assert_eq!(cond::destroy(cid), OK);
    assert_eq!(cond::destroy(cid), ESRCH);
    assert_eq!(mutex::destroy(id), OK);
}

#[test]
fn a_timed_wait_ends_near_its_timeout() {
    let id = new_mutex(false);
    let cid = cond::create(id, NAME).unwrap();
    assert_eq!(mutex::lock(id, 1, 0, 0), OK);
    let mut ms: Vec<f64> = (0..9)
        .map(|_| {
            let t0 = Instant::now();
            assert_eq!(cond::wait(cid, 1, 2000), ETIMEDOUT);
            assert_eq!(m(id).count(), 1, "re-acquired");
            t0.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    assert!(ms[0] >= 2.0, "never before the timeout: {ms:?}");
    // The fastest: on a full machine any of them can be late.
    assert!(ms[0] < 40.0, "{ms:?}");
    assert_eq!(mutex::unlock(id, 1), OK);
    assert_eq!(cond::destroy(cid), OK);
    assert_eq!(mutex::destroy(id), OK);
}

#[test]
fn no_lost_wakeups() {
    // main.c tests 1 and 1b: consumers wait for produced > consumed; every product is consumed.
    const PRODUCERS: u64 = 4;
    const CONSUMERS: u64 = 4;
    const EACH: u32 = 500;
    let id = new_mutex(false);
    let cid = cond::create(id, NAME).unwrap();
    let produced = Arc::new(AtomicU32::new(0));
    let consumed = Arc::new(AtomicU32::new(0));
    let total = EACH * u32::try_from(PRODUCERS).unwrap();
    let mut ts = Vec::new();
    for c in 0..CONSUMERS {
        let (p, k) = (produced.clone(), consumed.clone());
        ts.push(thread::spawn(move || {
            let tid = 100 + c;
            loop {
                assert_eq!(mutex::lock(id, tid, 0, 0), OK);
                while p.load(Ordering::SeqCst) == k.load(Ordering::SeqCst) {
                    if k.load(Ordering::SeqCst) == total {
                        assert_eq!(mutex::unlock(id, tid), OK);
                        return;
                    }
                    // Long, for nothing may be produced while the producers have no processor.
                    let r = cond::wait(cid, tid, 20_000_000);
                    if r != OK {
                        let (p, k) = (p.load(Ordering::SeqCst), k.load(Ordering::SeqCst));
                        // Else the other threads wait for this one for ever.
                        assert_eq!(mutex::unlock(id, tid), OK);
                        panic!("a wakeup was lost: {r}, produced {p}, consumed {k} of {total}");
                    }
                }
                k.fetch_add(1, Ordering::SeqCst);
                assert_eq!(mutex::unlock(id, tid), OK);
            }
        }));
    }
    for p in 0..PRODUCERS {
        let pr = produced.clone();
        ts.push(thread::spawn(move || {
            let tid = 200 + p;
            for _ in 0..EACH {
                assert_eq!(mutex::lock(id, tid, 0, 0), OK);
                pr.fetch_add(1, Ordering::SeqCst);
                assert_eq!(cond::signal(cid, false), OK);
                assert_eq!(mutex::unlock(id, tid), OK);
            }
        }));
    }
    for t in ts.drain(usize::try_from(CONSUMERS).unwrap()..) {
        t.join().unwrap();
    }
    // Release consumers parked after the last product.
    assert!(until(|| consumed.load(Ordering::SeqCst) == total));
    assert_eq!(mutex::lock(id, 1, 0, 0), OK);
    assert_eq!(cond::signal(cid, true), OK);
    assert_eq!(mutex::unlock(id, 1), OK);
    for t in ts {
        t.join().unwrap();
    }
    assert_eq!(consumed.load(Ordering::SeqCst), total);
    assert_eq!(cond::destroy(cid), OK);
    assert_eq!(mutex::destroy(id), OK);
}

#[test]
fn a_signal_before_parking_is_kept() {
    // main.c test 1b: the signal lands while the waiter is between its entry and its park.
    let id = new_mutex(false);
    let cid = cond::create(id, NAME).unwrap();
    for _ in 0..200 {
        assert_eq!(mutex::lock(id, 1, 0, 0), OK);
        let t = thread::spawn(move || {
            assert_eq!(mutex::lock(id, 2, 0, 0), OK);
            assert_eq!(cond::signal(cid, false), OK);
            assert_eq!(mutex::unlock(id, 2), OK);
        });
        // Long, for the other thread may have to wait for a processor. A lost signal still ends here.
        assert_eq!(cond::wait(cid, 1, 20_000_000), OK);
        assert_eq!(mutex::unlock(id, 1), OK);
        t.join().unwrap();
    }
    assert_eq!(cond::destroy(cid), OK);
    assert_eq!(mutex::destroy(id), OK);
}

/// Quest for Booty's loader: the main thread signals with the mutex free and tries it at once.
#[test]
fn a_signalled_thread_has_the_mutex_before_the_signaller_can_take_it() {
    let id = new_mutex(false);
    let cid = cond::create(id, NAME).unwrap();
    for all in [false, true] {
        for held in [false, true] {
            for _ in 0..200 {
                assert_eq!(mutex::lock(id, 1, 0, 0), OK);
                let t = thread::spawn(move || {
                    assert_eq!(mutex::lock(id, 2, 0, 0), OK, "free: thread 1 waits");
                    if held {
                        assert_eq!(cond::signal(cid, all), OK);
                    }
                    assert_eq!(mutex::unlock(id, 2), OK);
                    if !held {
                        assert_eq!(cond::signal(cid, all), OK);
                    }
                    let tried = mutex::trylock(id, 2);
                    if tried == OK {
                        assert_eq!(mutex::unlock(id, 2), OK);
                    }
                    tried
                });
                assert_eq!(cond::wait(cid, 1, 0), OK);
                assert_eq!((m(id).owner(), m(id).count()), (1, 1));
                // Held until the other thread has tried it.
                assert_eq!(t.join().unwrap(), EBUSY, "all {all}, held {held}");
                assert_eq!(mutex::unlock(id, 1), OK);
            }
        }
    }
    assert_eq!(cond::destroy(cid), OK);
    assert_eq!(mutex::destroy(id), OK);
}

#[test]
fn a_signal_to_a_thread_wakes_that_one() {
    let id = new_mutex(false);
    let cid = cond::create(id, NAME).unwrap();
    let waiters = [11, 12].map(|tid| {
        thread::spawn(move || {
            assert_eq!(mutex::lock(id, tid, 0, 0), OK);
            let r = cond::wait(cid, tid, if tid == 12 { 0 } else { 150_000 });
            assert_eq!(mutex::unlock(id, tid), OK);
            r
        })
    });
    assert!(until(|| cond::signal_to(cid, 12) == OK));
    assert_eq!(cond::signal_to(cid, 13), EPERM, "not waiting");
    assert_eq!(cond::signal_to(0xFFFF, 12), ESRCH);
    let r = waiters.map(|t| t.join().unwrap());
    assert_eq!(r, [ETIMEDOUT, OK]);
    assert_eq!(cond::destroy(cid), OK);
    assert_eq!(mutex::destroy(id), OK);
}

#[test]
fn the_syscalls_read_their_guest_arguments() {
    use crate::hle::guest;
    use crate::ppu::context::PpuContext;
    guest::reset();
    let mut c = PpuContext::zeroed();
    c.thread_id = 7;
    guest::w32(0x100, 1);
    guest::w32(0x104, mutex::RECURSIVE);
    guest::write(0x118, b"WRONG!!\0");
    guest::write(0x120, b"MTXNAME\0");
    c.gpr[3] = 0x200;
    c.gpr[4] = 0x100;
    // SAFETY: a context of our own.
    assert_eq!(unsafe { mutex::ffi::sys_mutex_create(&raw mut c) }, 0);
    let id = guest::r32(0x200);
    assert_eq!(m(id).name(), NAME);
    c.gpr[3] = u64::from(id);
    c.gpr[4] = 0;
    // SAFETY: as above.
    unsafe {
        assert_eq!(mutex::ffi::sys_mutex_lock(&raw mut c), 0);
        assert_eq!(mutex::ffi::sys_mutex_trylock(&raw mut c), 0, "recursive");
    }
    guest::write(0x308, b"WRONG!!!");
    guest::write(0x310, b"CONDNAME");
    c.gpr[3] = 0x210;
    c.gpr[4] = u64::from(id);
    c.gpr[5] = 0x300;
    // SAFETY: as above.
    assert_eq!(unsafe { cond::ffi::sys_cond_create(&raw mut c) }, 0);
    let cid = guest::r32(0x210);
    assert_eq!(cond::name(cid), Some(*b"CONDNAME"));
    assert_eq!(cond::destroy(cid), OK);
    c.gpr[3] = u64::from(id);
    // SAFETY: as above.
    unsafe {
        assert_eq!(mutex::ffi::sys_mutex_unlock(&raw mut c), 0);
        assert_eq!(mutex::ffi::sys_mutex_unlock(&raw mut c), 0);
        assert_eq!(
            mutex::ffi::sys_mutex_unlock(&raw mut c),
            i64::from(EPERM),
            "sign-extended"
        );
        assert_eq!(mutex::ffi::sys_mutex_destroy(&raw mut c), 0);
    }
}

#[test]
fn unlocking_a_free_mutex_is_eperm_even_from_thread_zero() {
    // The C compared the caller with an owner of 0 and let thread 0 "unlock" a free mutex:
    // the count went to -1 and it released a host mutex nobody held.
    let id = new_mutex(false);
    assert_eq!(mutex::unlock(id, 0), EPERM);
    assert_eq!(m(id).count(), 0);
    assert_eq!(mutex::trylock(id, 1), OK);
    assert_eq!(mutex::unlock(id, 1), OK);
    assert_eq!(mutex::destroy(id), OK);
}

mod semaphores {
    use super::super::cell::{EBUSY, EINVAL, ESRCH, ETIMEDOUT, OK};
    use super::super::semaphore as sem;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn create_checks_its_counts() {
        assert_eq!(sem::create(*b"SEMNAME\0", 0, 0), Err(EINVAL));
        assert_eq!(sem::create(*b"SEMNAME\0", -1, 4), Err(EINVAL));
        assert_eq!(sem::create(*b"SEMNAME\0", 5, 4), Err(EINVAL));
        let id = sem::create(*b"SEMNAME\0", 2, 4).unwrap();
        assert_eq!(sem::name(id), Some(*b"SEMNAME\0"));
        assert_eq!(sem::value(id), Ok(2));
        assert_eq!(sem::trywait(id), OK);
        assert_eq!(sem::trywait(id), OK);
        assert_eq!(sem::trywait(id), EBUSY);
        assert_eq!(sem::post(id, 0), EINVAL);
        assert_eq!(sem::post(id, 5), EBUSY, "past the maximum");
        assert_eq!(sem::post(id, 4), OK);
        assert_eq!(sem::destroy(id), OK);
        assert_eq!(sem::destroy(id), ESRCH);
        assert_eq!(sem::post(id, 1), ESRCH);
        assert_eq!(sem::value(id), Err(ESRCH));
    }

    #[test]
    fn a_huge_post_is_busy_rather_than_wrapping_the_count() {
        // The C added in 32 bits: 1 + i32::MAX wrapped negative, passed the maximum check, and
        // left the count negative.
        let id = sem::create([0; 8], 1, i32::MAX).unwrap();
        assert_eq!(sem::post(id, i32::MAX), EBUSY);
        assert_eq!(sem::value(id), Ok(1));
        assert_eq!(sem::destroy(id), OK);
    }

    #[test]
    fn destroy_refuses_a_waited_semaphore_and_huge_timeouts_wait() {
        let id = sem::create([0; 8], 0, 10).unwrap();
        let t = thread::spawn(move || sem::wait(id, 0));
        assert!(super::until(|| sem::waiters(id) == 1));
        assert_eq!(sem::destroy(id), EBUSY);
        assert_eq!(sem::post(id, 1), OK);
        assert_eq!(t.join().unwrap(), OK);
        for huge in [1u64 << 63, u64::MAX, (1 << 40) + 1] {
            let t = thread::spawn(move || sem::wait(id, huge));
            super::still_waits(&t, || sem::waiters(id) == 1);
            assert_eq!(sem::post(id, 1), OK);
            assert_eq!(t.join().unwrap(), OK);
        }
        let t0 = Instant::now();
        assert_eq!(sem::wait(id, 3000), ETIMEDOUT);
        assert!(t0.elapsed() >= Duration::from_millis(3));
        assert_eq!(sem::destroy(id), OK);
    }

    #[test]
    fn the_count_stays_within_bounds_under_a_storm() {
        // main.c test 3: posters and waiters hammer one semaphore; every post is consumed once.
        const MAXV: i32 = 8;
        const EACH: u32 = 3000;
        let id = sem::create([0; 8], 0, MAXV).unwrap();
        let posted = Arc::new(AtomicU32::new(0));
        let taken = Arc::new(AtomicU32::new(0));
        let low = Arc::new(AtomicI32::new(0));
        let mut ts = Vec::new();
        for _ in 0..3 {
            let p = posted.clone();
            ts.push(thread::spawn(move || {
                let mut n = 0;
                while n < EACH {
                    match sem::post(id, 1) {
                        OK => n += 1,
                        EBUSY => thread::yield_now(),
                        r => panic!("post {r}"),
                    }
                }
                p.fetch_add(n, Ordering::SeqCst);
            }));
        }
        for _ in 0..3 {
            let (k, low) = (taken.clone(), low.clone());
            ts.push(thread::spawn(move || {
                for _ in 0..EACH {
                    assert_eq!(sem::wait(id, 5_000_000), OK);
                    k.fetch_add(1, Ordering::SeqCst);
                    let v = sem::value(id).unwrap();
                    assert!((0..=MAXV).contains(&v), "value {v}");
                    low.fetch_min(v, Ordering::Relaxed);
                }
            }));
        }
        for t in ts {
            t.join().unwrap();
        }
        assert_eq!(posted.load(Ordering::SeqCst), 3 * EACH);
        assert_eq!(taken.load(Ordering::SeqCst), 3 * EACH);
        assert_eq!(sem::value(id), Ok(0));
        assert_eq!(sem::waiters(id), 0);
        assert_eq!(sem::destroy(id), OK);
    }

    #[test]
    fn the_syscalls_read_their_guest_arguments() {
        use crate::hle::guest;
        use crate::ppu::context::PpuContext;
        guest::reset();
        let mut c = PpuContext::zeroed();
        guest::write(0x108, b"WRONG!!\0");
        guest::write(0x118, b"SEMNAME\0");
        c.gpr[3] = 0x200;
        c.gpr[4] = 0x100;
        c.gpr[5] = 1;
        c.gpr[6] = 3;
        // SAFETY: a context of our own.
        assert_eq!(unsafe { sem::ffi::sys_semaphore_create(&raw mut c) }, 0);
        let id = guest::r32(0x200);
        assert_eq!(sem::name(id), Some(*b"SEMNAME\0"));
        c.gpr[3] = u64::from(id);
        c.gpr[4] = 0x300;
        // SAFETY: as above.
        unsafe {
            assert_eq!(sem::ffi::sys_semaphore_get_value(&raw mut c), 0);
            assert_eq!(guest::r32(0x300), 1);
            c.gpr[4] = 0;
            assert_eq!(sem::ffi::sys_semaphore_post(&raw mut c), i64::from(EINVAL));
            c.gpr[3] = 0;
            assert_eq!(
                sem::ffi::sys_semaphore_trywait(&raw mut c),
                i64::from(ESRCH)
            );
            c.gpr[3] = u64::from(id);
            assert_eq!(sem::ffi::sys_semaphore_destroy(&raw mut c), 0);
        }
    }
}

mod rwlocks {
    use super::super::cell::{EBUSY, EDEADLK, EPERM, ESRCH, ETIMEDOUT, OK};
    use super::super::rwlock as rw;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn readers_share_and_the_writer_excludes() {
        let id = rw::create(1, *b"RWNAME\0\0").unwrap();
        assert_eq!(rw::name(id), Some(*b"RWNAME\0\0"));
        assert_eq!(rw::rlock(id, 1, 0), OK);
        assert_eq!(rw::tryrlock(id), OK);
        assert_eq!(rw::trywlock(id, 2), EBUSY);
        assert_eq!(rw::destroy(id), EBUSY, "readers hold it");
        assert_eq!(rw::runlock(id), OK);
        assert_eq!(rw::runlock(id), OK);
        assert_eq!(rw::runlock(id), EPERM, "no reader left");
        assert_eq!(rw::wlock(id, 2, 0), OK);
        assert_eq!(rw::wlock(id, 2, 0), EDEADLK);
        assert_eq!(rw::trywlock(id, 2), EDEADLK);
        assert_eq!(rw::tryrlock(id), EBUSY);
        assert_eq!(rw::wunlock(id, 3), EPERM, "not the holder");
        assert_eq!(rw::runlock(id), EPERM, "a write lock is not a read lock");
        assert_eq!(rw::destroy(id), EBUSY, "the writer holds it");
        assert_eq!(rw::wunlock(id, 2), OK);
        assert_eq!(rw::wunlock(id, 2), EPERM);
        assert_eq!(rw::destroy(id), OK);
        assert_eq!(rw::destroy(id), ESRCH);
        assert_eq!(rw::rlock(id, 1, 0), ESRCH);
    }

    #[test]
    fn a_read_lock_by_the_writer_is_edeadlk_not_a_hang() {
        // The C took the host lock again and waited on itself for good.
        let id = rw::create(1, [0; 8]).unwrap();
        assert_eq!(rw::wlock(id, 7, 0), OK);
        assert_eq!(rw::rlock(id, 7, 0), EDEADLK);
        assert_eq!(rw::wunlock(id, 7), OK);
        assert_eq!(rw::destroy(id), OK);
    }

    #[test]
    fn another_thread_may_release_a_read_lock() {
        // Read locks are counted, not owned: the host rwlock made this undefined.
        let id = rw::create(1, [0; 8]).unwrap();
        assert_eq!(rw::rlock(id, 1, 0), OK);
        assert_eq!(thread::spawn(move || rw::runlock(id)).join().unwrap(), OK);
        assert_eq!(rw::trywlock(id, 1), OK);
        assert_eq!(rw::wunlock(id, 1), OK);
        assert_eq!(rw::destroy(id), OK);
    }

    #[test]
    fn timed_locks_wake_on_release_and_time_out_near_the_deadline() {
        let id = rw::create(1, [0; 8]).unwrap();
        assert_eq!(rw::wlock(id, 1, 0), OK);
        let t0 = Instant::now();
        assert_eq!(rw::rlock(id, 2, 20_000), ETIMEDOUT);
        assert_eq!(rw::wlock(id, 2, 20_000), ETIMEDOUT);
        assert!(t0.elapsed() >= Duration::from_millis(40));
        // A huge timeout waits for the release (and a waiter keeps destroy off).
        let t = thread::spawn(move || rw::rlock(id, 2, u64::MAX));
        super::still_waits(&t, || rw::parked(id) == 1);
        assert_eq!(rw::wunlock(id, 1), OK);
        assert_eq!(t.join().unwrap(), OK);
        assert_eq!(rw::runlock(id), OK);
        assert_eq!(rw::destroy(id), OK);
    }

    #[test]
    fn a_waiting_writer_is_not_starved_by_readers() {
        let id = rw::create(1, [0; 8]).unwrap();
        assert_eq!(rw::rlock(id, 1, 0), OK);
        let w = thread::spawn(move || rw::wlock(id, 2, 0));
        assert!(super::until(|| rw::parked(id) == 1));
        assert_eq!(
            rw::tryrlock(id),
            EBUSY,
            "new readers queue behind the writer"
        );
        assert_eq!(rw::runlock(id), OK);
        assert_eq!(w.join().unwrap(), OK);
        assert_eq!(rw::wunlock(id, 2), OK);
        // A writer that gives up lets the readers it held back in.
        assert_eq!(rw::rlock(id, 1, 0), OK);
        let w = thread::spawn(move || rw::wlock(id, 2, 30_000));
        // On a full machine it may have given up before we look.
        assert!(super::until(|| rw::parked(id) == 1 || w.is_finished()));
        let r = thread::spawn(move || rw::rlock(id, 3, 0));
        assert_eq!(w.join().unwrap(), ETIMEDOUT);
        assert_eq!(r.join().unwrap(), OK);
        assert_eq!(rw::runlock(id), OK);
        assert_eq!(rw::runlock(id), OK);
        assert_eq!(rw::destroy(id), OK);
    }

    #[test]
    fn excludes_under_contention() {
        let id = rw::create(1, [0; 8]).unwrap();
        let writing = Arc::new(AtomicBool::new(false));
        let readers = Arc::new(AtomicU32::new(0));
        let ts: Vec<_> = (0..6u64)
            .map(|t| {
                let (writing, readers) = (writing.clone(), readers.clone());
                thread::spawn(move || {
                    for i in 0..3000 {
                        if (i + t) % 3 == 0 {
                            assert_eq!(rw::wlock(id, 100 + t, 0), OK);
                            assert!(!writing.swap(true, Ordering::SeqCst));
                            assert_eq!(readers.load(Ordering::SeqCst), 0);
                            writing.store(false, Ordering::SeqCst);
                            assert_eq!(rw::wunlock(id, 100 + t), OK);
                        } else {
                            assert_eq!(rw::rlock(id, 100 + t, 0), OK);
                            readers.fetch_add(1, Ordering::SeqCst);
                            assert!(!writing.load(Ordering::SeqCst));
                            readers.fetch_sub(1, Ordering::SeqCst);
                            assert_eq!(rw::runlock(id), OK);
                        }
                    }
                })
            })
            .collect();
        for t in ts {
            t.join().unwrap();
        }
        assert_eq!(rw::parked(id), 0);
        assert_eq!(rw::destroy(id), OK);
    }

    #[test]
    fn the_syscalls_read_their_guest_arguments() {
        use crate::hle::guest;
        use crate::ppu::context::PpuContext;
        guest::reset();
        let mut c = PpuContext::zeroed();
        guest::w32(0x400, 2);
        guest::write(0x408, b"WRONG!!\0");
        guest::write(0x418, b"RWNAME\0\0");
        c.gpr[3] = 0x500;
        c.gpr[4] = 0x400;
        c.thread_id = 9;
        // SAFETY: a context of our own.
        unsafe {
            assert_eq!(rw::ffi::sys_rwlock_create(&raw mut c), 0);
            let id = guest::r32(0x500);
            assert_eq!(rw::name(id), Some(*b"RWNAME\0\0"));
            c.gpr[3] = u64::from(id);
            c.gpr[4] = 0;
            assert_eq!(rw::ffi::sys_rwlock_wlock(&raw mut c), 0);
            assert_eq!(rw::ffi::sys_rwlock_trywlock(&raw mut c), i64::from(EDEADLK));
            assert_eq!(rw::ffi::sys_rwlock_wunlock(&raw mut c), 0);
            assert_eq!(rw::ffi::sys_rwlock_tryrlock(&raw mut c), 0);
            assert_eq!(rw::ffi::sys_rwlock_runlock(&raw mut c), 0);
            assert_eq!(rw::ffi::sys_rwlock_destroy(&raw mut c), 0);
        }
    }
}

/// A lock that had looked the mutex up before its destroy took the retired slot, or the next
/// mutex in it: `OK`, and then an unlock that failed or let a second thread in.
#[test]
fn a_lock_racing_a_destroy_never_gets_another_mutex() {
    let (id, stop) = (
        Arc::new(AtomicU32::new(0)),
        Arc::new(AtomicBool::new(false)),
    );
    id.store(new_mutex(false), Ordering::SeqCst);
    let ts: Vec<_> = (1..=3)
        .map(|tid| {
            let (id, stop) = (id.clone(), stop.clone());
            thread::spawn(move || {
                while !stop.load(Ordering::SeqCst) {
                    let i = id.load(Ordering::SeqCst);
                    let r = if tid == 1 {
                        mutex::trylock(i, tid)
                    } else {
                        mutex::lock(i, tid, 0, 0)
                    };
                    if r == OK {
                        assert_eq!(mutex::unlock(i, tid), OK, "held a mutex it can't unlock");
                    } else {
                        assert!(r == ESRCH || r == EBUSY, "{r:#X}");
                    }
                }
            })
        })
        .collect();
    // Fewer than there are slots, so that these threads never meet another test's mutex.
    let end = Instant::now() + Duration::from_millis(400);
    let mut left = mutex::MAX / 2;
    while left > 0 && Instant::now() < end {
        if mutex::destroy(id.load(Ordering::SeqCst)) == OK {
            id.store(new_mutex(false), Ordering::SeqCst);
            left -= 1;
        }
    }
    stop.store(true, Ordering::SeqCst);
    for t in ts {
        t.join().unwrap();
    }
    assert_eq!(mutex::destroy(id.load(Ordering::SeqCst)), OK);
}

/// A destroyed mutex's slot goes to the back of the line, out of the way of its late locks.
#[test]
fn a_destroyed_mutexs_id_is_not_the_next_one_handed_out() {
    let ids: Vec<u32> = (0..8)
        .map(|_| {
            let id = new_mutex(false);
            assert_eq!(mutex::destroy(id), OK);
            id
        })
        .collect();
    assert!(ids.windows(2).all(|w| w[0] != w[1]), "{ids:?}");
}

/// Readers that failed were counted for a moment: an unlock too many took such a count, and the
/// write lock with it; a destroy wiped it.
#[test]
fn failing_readers_leave_the_rwlock_as_it_was() {
    use super::rwlock as rw;
    let id = rw::create(0, NAME).unwrap();
    assert_eq!(rw::wlock(id, 1, 0), OK);
    let stop = Arc::new(AtomicBool::new(false));
    let t = {
        let stop = stop.clone();
        thread::spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                assert_eq!(rw::tryrlock(id), EBUSY, "read a lock held for writing");
            }
        })
    };
    let end = Instant::now() + Duration::from_millis(200);
    while Instant::now() < end {
        assert_eq!(rw::runlock(id), EPERM);
        assert_eq!(rw::destroy(id), EBUSY);
    }
    stop.store(true, Ordering::SeqCst);
    t.join().unwrap();
    assert_eq!(rw::wunlock(id, 1), OK);
    assert_eq!(rw::wlock(id, 2, 1000), OK);
    assert_eq!(rw::wunlock(id, 2), OK);
    assert_eq!(rw::destroy(id), OK);
}

#[test]
fn concurrent_creates_get_slots_of_their_own() {
    use super::rwlock as rw;
    let ts: Vec<_> = (0..6)
        .map(|_| {
            std::thread::spawn(|| {
                (0..8)
                    .map(|_| rw::create(0, [0; 8]).unwrap())
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    let mut ids: Vec<u32> = ts.into_iter().flat_map(|t| t.join().unwrap()).collect();
    ids.sort_unstable();
    let n = ids.len();
    ids.dedup();
    assert_eq!(ids.len(), n, "never two locks in one slot");
    for id in ids {
        assert_eq!(rw::destroy(id), super::cell::OK);
    }
}

#[test]
fn the_ports_job_hook_runs_before_every_wait() {
    use std::sync::atomic::{AtomicU32, Ordering};
    static RUNS: AtomicU32 = AtomicU32::new(0);
    unsafe extern "C" fn hook() {
        RUNS.fetch_add(1, Ordering::Relaxed);
    }
    // SAFETY: `hook` runs anywhere. It stays set for the other tests, which it doesn't touch.
    unsafe { semaphore::ffi::ps3_set_spu_job_complete_hook(Some(hook)) };
    let before = RUNS.load(Ordering::Relaxed);
    assert_ne!(semaphore::wait(0, 1), 0);
    assert_ne!(semaphore::trywait(0), 0);
    assert!(RUNS.load(Ordering::Relaxed) >= before + 2);
}
