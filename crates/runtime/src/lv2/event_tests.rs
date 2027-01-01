//! Event queue, port and flag semantics, from `tests/sync_stress`
//! (`test_event_queue_destroy.c` and `main.c`'s tests 4a and 4b), and what the port changed.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use super::cell::{
    EBUSY, ECANCELED, EINVAL, EISCONN, ENOTCONN, ESRCH, ETIMEDOUT, OK, Syscall, ret,
};
use super::event_queue::{Event, Refused};
use super::sync_tests::until;
use super::{event_flag as flag, event_port as port, event_queue as queue};
use crate::hle::guest;
use crate::ppu::context::PpuContext;

const AND: u32 = 1;
const OR: u32 = 2;
const CLEAR: u32 = 0x10;
const CLEAR_ALL: u32 = 0x20;

/// One queue or port test at a time: the tables are process-wide, and a receiver that comes back
/// for more after its queue is destroyed must not find another test's queue there.
fn alone() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Creates queues until one has the id `q`, which was destroyed.
fn again(q: u32) {
    for _ in 0..queue::MAX {
        let new = queue::create(0, 8).unwrap();
        if new == q {
            return;
        }
        assert_eq!(queue::destroy(new, false), OK);
    }
    panic!("queue {q}'s id never came back");
}

const fn ev(source: u64, d1: u64) -> Event {
    Event {
        source,
        data: [d1, 0, 0],
    }
}

fn call(f: Syscall, args: &[u64]) -> (i64, PpuContext) {
    let mut c = PpuContext::zeroed();
    c.gpr[3..3 + args.len()].copy_from_slice(args);
    // SAFETY: a context of our own.
    let r = unsafe { f(&raw mut c) };
    (r, c)
}

fn parked(q: u32, n: u32) {
    assert!(until(|| queue::waiters(q) == n), "receivers never parked");
}

#[test]
fn destroy_is_busy_under_receivers_and_force_cancels_them() {
    let _one = alone();
    let q = queue::create(0, 8).unwrap();
    let p = port::create(7).unwrap();
    assert_eq!(port::connect(p, q), OK);
    assert_eq!(port::connect(p, q), EISCONN);
    assert_eq!(port::send(p, [1, 2, 3]), OK);
    let sent = Event {
        source: 7,
        data: [1, 2, 3],
    };
    assert_eq!(queue::receive(q, 0), Ok(sent));
    let rs: Vec<_> = (0..2)
        .map(|_| thread::spawn(move || queue::receive(q, 0)))
        .collect();
    parked(q, 2);
    assert_eq!(queue::destroy(q, false), EBUSY);
    thread::sleep(Duration::from_millis(20));
    parked(q, 2);
    assert_eq!(queue::destroy(q, true), OK);
    for r in rs {
        assert_eq!(r.join().unwrap(), Err(ECANCELED));
    }
    assert_eq!(queue::destroy(q, false), ESRCH);
    assert_eq!(port::send(p, [1, 2, 3]), ENOTCONN);
    assert_eq!(port::disconnect(p), ENOTCONN);

    // A queue that takes the slot gets nothing from the old connection.
    again(q);
    assert_eq!(port::send(p, [1, 2, 3]), ENOTCONN);
    assert_eq!(queue::receive(q, 1000), Err(ETIMEDOUT));
    assert_eq!(port::connect(p, q), OK);
    assert_eq!(port::disconnect(p), OK);
    assert_eq!(port::destroy(p), OK);
    assert_eq!(port::destroy(p), ESRCH);
    assert_eq!(queue::destroy(q, false), OK);
}

/// A receiver that was busy with an event while its queue went, and a sender that was late, are told
/// so and don't reach what was made next.
#[test]
fn the_next_object_gets_another_id() {
    let _one = alone();
    let q = queue::create(0, 4).unwrap();
    let p = port::create(1).unwrap();
    let f = flag::create(0).unwrap();
    assert_eq!(queue::destroy(q, true), OK);
    assert_eq!(port::destroy(p), OK);
    assert_eq!(flag::destroy(f), OK);
    let (q2, p2) = (queue::create(0, 4).unwrap(), port::create(2).unwrap());
    let f2 = flag::create(0).unwrap();
    assert_eq!(port::connect(p2, q2), OK);
    assert_eq!(queue::push(q2, ev(1, 1)), Ok(()));
    assert_eq!(queue::receive(q, 0), Err(ESRCH));
    assert_eq!(port::send(p, [0; 3]), ESRCH);
    assert_eq!(flag::set(f, 1), ESRCH);
    assert_eq!(queue::try_receive(q2, 8), Ok(vec![ev(1, 1)]));
    assert_eq!(flag::destroy(f2), OK);
    assert_eq!(port::destroy(p2), OK);
    assert_eq!(queue::destroy(q2, false), OK);
}

/// Two threads that make and destroy queues never find the table full.
#[test]
fn creates_do_not_chase_each_other_round_the_table() {
    let _one = alone();
    thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for _ in 0..20_000 {
                    let q = queue::create(0, 1).expect("a free slot");
                    assert_eq!(queue::destroy(q, false), OK);
                }
            });
        }
    });
}

/// The C handed back only the slot, so a connection made before a destroy and a create that it
/// did not see could reach the new queue; the receivers it had parked had to be waited out.
#[test]
fn a_queue_that_reuses_the_slot_is_not_the_old_one() {
    let _one = alone();
    let q = queue::create(0, 8).unwrap();
    let old = queue::generation(q).unwrap();
    let r = thread::spawn(move || queue::receive(q, 0));
    parked(q, 1);
    assert_eq!(queue::destroy(q, true), OK);
    again(q);
    assert_eq!(queue::push(q, ev(1, 1)), Ok(()));
    assert_eq!(
        r.join().unwrap(),
        Err(ECANCELED),
        "not the new queue's event"
    );
    assert_eq!(queue::push_to(q, old, ev(1, 1)), Err(Refused::Gone));
    assert_eq!(queue::waiters(q), 0);
    assert_eq!(queue::try_receive(q, 8), Ok(vec![ev(1, 1)]));
    assert_eq!(queue::destroy(q, false), OK);
}

#[test]
fn unknown_modes_and_ids() {
    use queue::ffi::{sys_event_queue_destroy, sys_event_queue_receive};
    let _one = alone();
    let q = queue::create(0, 8).unwrap();
    let id = u64::from(q);
    assert_eq!(call(sys_event_queue_destroy, &[id, 7]).0, ret(EINVAL));
    assert_eq!(call(sys_event_queue_destroy, &[0, 7]).0, ret(ESRCH));
    assert_eq!(call(sys_event_queue_receive, &[999, 0, 0]).0, ret(ESRCH));
    assert_eq!(call(sys_event_queue_destroy, &[id, 1]).0, 0);
    assert_eq!(queue::push(q, ev(0, 0)), Err(Refused::Gone));
}

#[test]
fn a_receive_returns_the_event_in_registers_and_memory() {
    let _one = alone();
    guest::reset();
    let q = queue::create(0, 2).unwrap();
    let id = u64::from(q);
    assert_eq!(
        queue::ffi::sys_event_queue_push_by_id(q, 0x1122_3344_5566_7788, 2, 3, 4),
        0
    );
    let (r, c) = call(queue::ffi::sys_event_queue_receive, &[id, 0x100, 0]);
    assert_eq!(r, 0);
    assert_eq!(c.gpr[4..8], [0x1122_3344_5566_7788, 2, 3, 4]);
    assert_eq!(guest::r32(0x100), 0x1122_3344);
    assert_eq!(guest::r32(0x104), 0x5566_7788);
    assert_eq!(guest::r32(0x11C), 4);

    // Full at its size, then read in one go.
    for i in 0..2 {
        assert_eq!(queue::push(q, ev(i, i)), Ok(()));
    }
    assert_eq!(queue::push(q, ev(9, 9)), Err(Refused::Full));
    let (r, _) = call(
        queue::ffi::sys_event_queue_tryreceive,
        &[id, 0x200, 8, 0x300],
    );
    assert_eq!((r, guest::r32(0x300)), (0, 2));
    assert_eq!((guest::r32(0x204), guest::r32(0x224)), (0, 1));
    assert_eq!(queue::push(q, ev(1, 1)), Ok(()));
    assert_eq!(queue::drain(q), OK);
    assert_eq!(queue::try_receive(q, 1), Ok(vec![]));
    assert_eq!(queue::destroy(q, false), OK);
}

/// Wakes that find nothing neither end a timed receive early nor start its timeout over.
#[test]
fn a_timed_receive_ends_at_its_deadline() {
    let _one = alone();
    let q = queue::create(0, 8).unwrap();
    let r = thread::spawn(move || {
        let t = Instant::now();
        (queue::receive(q, 120_000), t.elapsed())
    });
    while !r.is_finished() {
        queue::wake_spuriously(q);
        thread::sleep(Duration::from_millis(5));
    }
    let (r, took) = r.join().unwrap();
    assert_eq!(r, Err(ETIMEDOUT));
    assert!(
        took >= Duration::from_millis(120) && took < Duration::from_secs(2),
        "{took:?}"
    );
    assert_eq!(queue::destroy(q, false), OK);
}

#[test]
fn a_huge_timeout_waits_for_the_event() {
    let _one = alone();
    let q = queue::create(0, 8).unwrap();
    for huge in [u64::MAX, 1 << 63, (1 << 40) + 1] {
        let r = thread::spawn(move || queue::receive(q, huge));
        parked(q, 1);
        assert_eq!(queue::push(q, ev(1, 2)), Ok(()));
        assert_eq!(r.join().unwrap(), Ok(ev(1, 2)));
    }
    assert_eq!(queue::destroy(q, false), OK);
}

#[test]
fn a_cancelled_queue_releases_its_receivers_until_it_has_a_producer_again() {
    let _one = alone();
    let q = queue::create(0, 8).unwrap();
    let r = thread::spawn(move || queue::receive(q, 0));
    parked(q, 1);
    assert!(queue::set_cancelled(q, true));
    assert_eq!(r.join().unwrap(), Err(ECANCELED));
    assert_eq!(queue::receive(q, 0), Err(ECANCELED));
    assert_eq!(queue::push(q, ev(1, 1)), Ok(()));
    assert_eq!(queue::receive(q, 0), Ok(ev(1, 1)), "queued events count");
    assert!(queue::set_cancelled(q, false));
    assert_eq!(queue::receive(q, 2000), Err(ETIMEDOUT));
    assert_eq!(queue::destroy(q, false), OK);
}

#[test]
fn keys_find_live_queues_only() {
    const KEY: u64 = 0x5E17_0000_0000_0001;
    let _one = alone();
    assert_eq!(queue::find(KEY), None);
    let q = queue::create(KEY, 8).unwrap();
    assert_eq!(queue::find(KEY), Some(q));
    assert_eq!(queue::find(0), None);
    assert_eq!(queue::destroy(q, false), OK);
    assert_eq!(queue::find(KEY), None);
}

/// Pushes `each` events from each of `sources` threads, retrying while the queue is full.
fn produce(q: u32, sources: u64, each: u64) -> Vec<thread::JoinHandle<()>> {
    (0..sources)
        .map(|s| {
            thread::spawn(move || {
                for i in 0..each {
                    while queue::push(q, ev(s, i)).is_err() {
                        thread::yield_now();
                    }
                }
            })
        })
        .collect()
}

#[test]
fn one_receiver_sees_each_source_in_order() {
    const SOURCES: usize = 6;
    const EACH: u64 = 1667;
    let _one = alone();
    let q = queue::create(0, 96).unwrap();
    let ps = produce(q, SOURCES as u64, EACH);
    let mut next = [0; SOURCES];
    while next != [EACH; SOURCES] {
        let e = queue::receive(q, 10_000_000).unwrap();
        let n = &mut next[usize::try_from(e.source).unwrap()];
        assert_eq!(e.data[0], *n, "source {} out of order", e.source);
        *n += 1;
    }
    for p in ps {
        p.join().unwrap();
    }
    assert_eq!(queue::destroy(q, false), OK);
}

#[test]
fn many_receivers_take_each_event_once() {
    const SOURCES: u64 = 6;
    const EACH: u64 = 2000;
    let _one = alone();
    let q = queue::create(0, 8).unwrap();
    let seen: Arc<Vec<AtomicU32>> =
        Arc::new((0..SOURCES * EACH).map(|_| AtomicU32::new(0)).collect());
    let rs: Vec<_> = (0..4)
        .map(|_| {
            let seen = seen.clone();
            thread::spawn(move || {
                while let Ok(e) = queue::receive(q, 0) {
                    let i = usize::try_from(e.source * EACH + e.data[0]).unwrap();
                    seen[i].fetch_add(1, Ordering::Relaxed);
                }
            })
        })
        .collect();
    for p in produce(q, SOURCES, EACH) {
        p.join().unwrap();
    }
    assert!(until(|| seen
        .iter()
        .all(|n| n.load(Ordering::Relaxed) == 1)));
    assert_eq!(queue::destroy(q, true), OK);
    for r in rs {
        r.join().unwrap();
    }
}

/// Sends, receives and force-destroys racing over one slot: every receiver returns, and no
/// event reaches a later queue.
#[test]
fn destroys_race_sends_and_receives() {
    let _one = alone();
    for round in 0..200 {
        let q = queue::create(0, 4).unwrap();
        let p = port::create(round).unwrap();
        assert_eq!(port::connect(p, q), OK);
        let rs: Vec<_> = (0..2)
            .map(|_| {
                thread::spawn(move || {
                    loop {
                        match queue::receive(q, 0) {
                            Ok(e) => assert_eq!(e.source, round),
                            Err(e) => break e,
                        }
                    }
                })
            })
            .collect();
        let s = thread::spawn(move || while port::send(p, [0; 3]) != ENOTCONN {});
        thread::yield_now();
        assert_eq!(queue::destroy(q, true), OK);
        s.join().unwrap();
        assert_eq!(port::destroy(p), OK);
        for r in rs {
            let e = r.join().unwrap();
            assert!(e == ECANCELED || e == ESRCH, "{e:#X}");
        }
    }
}

/// The C delivered it to the queue whose id happened to be the port's.
#[test]
fn a_send_on_a_dead_port_reaches_no_queue() {
    let _one = alone();
    let q = queue::create(0, 4).unwrap();
    assert_eq!(port::send(q, [1, 2, 3]), ESRCH);
    assert_eq!(queue::try_receive(q, 8), Ok(vec![]));
    assert_eq!(queue::destroy(q, false), OK);
}

#[test]
fn flag_modes() {
    let f = flag::create(0b0011).unwrap();
    assert_eq!(flag::trywait(f, 0b0110, AND), (EBUSY, Some(0b0011)));
    assert_eq!(flag::trywait(f, 0b0110, OR), (OK, Some(0b0011)));
    assert_eq!(flag::trywait(f, 0b0110, OR | CLEAR), (OK, Some(0b0011)));
    assert_eq!(flag::get(f), Ok(0b0001));
    assert_eq!(flag::set(f, 0b1000), OK);
    assert_eq!(
        flag::wait(f, 0b1001, AND | CLEAR_ALL, 0),
        (OK, Some(0b1001))
    );
    assert_eq!(flag::get(f), Ok(0));
    assert_eq!(flag::set(f, 0xF0), OK);
    assert_eq!(flag::clear(f, 0x30), OK);
    assert_eq!(flag::wait(f, 0x40, OR, 2000), (ETIMEDOUT, Some(0x30)));
    assert_eq!(flag::destroy(f), OK);
    assert_eq!(flag::set(0, 1), ESRCH);
    assert_eq!(flag::wait(257, 1, OR, 0), (ESRCH, None));
}

/// A wait for no bits returns at once and touches nothing but its result. The C "completed" it
/// by copying the word at r29 over the one at r29 + 0x24, for one title's polling loop.
#[test]
fn a_wait_for_no_bits_leaves_guest_memory_alone() {
    guest::reset();
    guest::w32(0x400, 0xAAAA_AAAA);
    let f = flag::create(5).unwrap();
    let mut c = PpuContext::zeroed();
    c.gpr[3] = u64::from(f);
    c.gpr[5] = u64::from(OR);
    c.gpr[6] = 0x500;
    c.gpr[29] = 0x400;
    // SAFETY: a context of our own.
    let r = unsafe { flag::ffi::sys_event_flag_wait(&raw mut c) };
    assert_eq!(r, 0);
    assert_eq!(guest::r32(0x424), 0);
    assert_eq!(guest::r32(0x504), 5);
    assert_eq!(flag::destroy(f), OK);
}

/// The C deleted the lock under the waiter and answered OK.
#[test]
fn destroying_a_flag_under_a_waiter_is_busy() {
    let f = flag::create(0).unwrap();
    let w = thread::spawn(move || flag::wait(f, 1, OR, 0));
    assert!(until(|| flag::waiters(f) == 1));
    assert_eq!(flag::destroy(f), EBUSY);
    assert_eq!(flag::set(f, 1), OK);
    assert_eq!(w.join().unwrap(), (OK, Some(1)));
    assert_eq!(flag::destroy(f), OK);
}

/// lv2 decides a wait when the set happens; waking and only then looking loses it to a clear
/// or a cancel right behind the set.
#[test]
fn a_set_followed_at_once_by_a_clear_still_wakes_the_waiter() {
    let f = flag::create(0).unwrap();
    for cancel in [false, true] {
        for _ in 0..200 {
            let w = thread::spawn(move || flag::wait(f, 1, OR, 5_000_000));
            assert!(until(|| flag::waiters(f) == 1));
            assert_eq!(flag::set(f, 1), OK);
            assert_eq!(flag::clear(f, 0), OK);
            if cancel {
                assert_eq!(flag::cancel(f), Ok(0));
            }
            assert_eq!(w.join().unwrap(), (OK, Some(1)));
        }
    }
    assert_eq!(flag::destroy(f), OK);
}

/// Every waiter is met in turn, and each takes its bits before the next looks.
#[test]
fn one_set_meets_the_waiters_in_order() {
    let f = flag::create(0).unwrap();
    let first = thread::spawn(move || flag::wait(f, 1, OR | CLEAR, 0));
    assert!(until(|| flag::waiters(f) == 1));
    let second = thread::spawn(move || flag::wait(f, 3, AND, 0));
    assert!(until(|| flag::waiters(f) == 2));
    assert_eq!(flag::set(f, 3), OK);
    assert_eq!(first.join().unwrap(), (OK, Some(3)));
    assert_eq!((flag::waiters(f), flag::get(f)), (1, Ok(2)));
    assert_eq!(flag::set(f, 1), OK);
    assert_eq!(second.join().unwrap(), (OK, Some(3)));
    assert_eq!(flag::destroy(f), OK);
}

/// It wrote one event into a buffer the guest said holds none.
#[test]
fn a_try_receive_writes_no_more_than_it_was_given_room_for() {
    let _one = alone();
    guest::reset();
    let q = queue::create(0, 4).unwrap();
    assert_eq!(queue::push(q, ev(1, 2)), Ok(()));
    let args = |size: i64| [u64::from(q), 0x100, size.cast_unsigned(), 0x200];
    let f = queue::ffi::sys_event_queue_tryreceive;
    assert_eq!(call(f, &args(0)).0, 0);
    assert_eq!(guest::r32(0x200), 0);
    assert_ne!(call(f, &args(-1)).0, 0);
    assert_eq!(guest::read(0x100, 32), [0; 32]);
    assert_eq!(call(f, &args(1)).0, 0);
    assert_eq!((guest::r32(0x200), guest::r32(0x104)), (1, 1));
    assert_eq!(queue::destroy(q, false), OK);
}

/// Not implemented in the C: the syscall answered `ENOSYS` and the waiters stayed.
#[test]
fn cancel_releases_every_flag_waiter() {
    guest::reset();
    let f = flag::create(4).unwrap();
    let ws: Vec<_> = (0..3)
        .map(|_| thread::spawn(move || flag::wait(f, 3, AND, 0)))
        .collect();
    assert!(until(|| flag::waiters(f) == 3));
    let (r, _) = call(flag::ffi::sys_event_flag_cancel, &[u64::from(f), 0x600]);
    assert_eq!((r, guest::r32(0x600)), (0, 3));
    for w in ws {
        assert_eq!(w.join().unwrap(), (ECANCELED, Some(4)));
    }
    assert_eq!(flag::wait(f, 4, OR, 0), (OK, Some(4)), "later waits work");
    assert_eq!(flag::destroy(f), OK);
}

/// Two waiters that clear what they take: every set is taken by exactly one.
#[test]
fn clearing_waiters_never_share_a_set() {
    const SETS: u32 = 5000;
    let f = flag::create(0).unwrap();
    let taken = Arc::new(AtomicU32::new(0));
    let ws: Vec<_> = (0..2)
        .map(|_| {
            let taken = taken.clone();
            thread::spawn(move || {
                while flag::wait(f, 1, AND | CLEAR, 0).0 == OK {
                    taken.fetch_add(1, Ordering::SeqCst);
                }
            })
        })
        .collect();
    for i in 0..SETS {
        assert_eq!(flag::set(f, 1), OK);
        while taken.load(Ordering::SeqCst) == i {
            thread::yield_now();
        }
    }
    assert!(until(|| flag::waiters(f) == 2));
    assert_eq!(flag::cancel(f), Ok(2));
    for w in ws {
        w.join().unwrap();
    }
    assert_eq!(taken.load(Ordering::SeqCst), SETS);
    assert_eq!(flag::destroy(f), OK);
}
