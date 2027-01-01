use super::ring::{Ring, SLOTS, bump};
use super::semaphores;
use super::timing::count;
use crate::rsx::gpu_time::PassTime;
use ash::vk::{self, Handle};

#[test]
fn slots_take_turns_and_numbers_go_up() {
    let mut r = Ring::default();
    for n in 1..=7 {
        assert_eq!((r.now(), r.open()), ((n as usize - 1) % SLOTS, n));
        assert!(r.is_open() && !r.is_submitted(r.now()));
        r.submit();
        assert!(!r.is_open());
        r.done((n as usize - 1) % SLOTS);
    }
}

#[test]
fn what_is_destroyed_waits_for_the_last_batch_that_may_use_it() {
    let mut r = Ring::default();
    assert_eq!(r.last_user(), None);
    r.open();
    assert_eq!(r.last_user(), Some(0));
    r.submit();
    // Between batches it is the one just submitted, until that is done.
    assert_eq!(r.last_user(), Some(0));
    r.open();
    assert_eq!(r.last_user(), Some(1));
    r.submit();
    r.done(0);
    assert_eq!(r.last_user(), Some(1));
    r.done(1);
    assert_eq!(r.last_user(), None);
}

#[test]
fn the_oldest_batch_not_done_is_what_geometry_waits_for() {
    let mut r = Ring::default();
    assert_eq!(r.oldest(), 1);
    r.open();
    assert_eq!(r.oldest(), 1);
    r.submit();
    r.open();
    assert_eq!(r.oldest(), 1);
    r.done(0);
    assert_eq!(r.oldest(), 2);
    r.submit();
    r.done(1);
    assert_eq!(r.oldest(), 3);
}

#[test]
fn a_dropped_batch_leaves_its_slot_for_the_next() {
    let mut r = Ring::default();
    r.open();
    r.drop_open();
    assert_eq!((r.now(), r.is_open(), r.last_user()), (0, false, None));
    assert_eq!((r.oldest(), r.open()), (2, 2));
}

#[test]
fn the_arena_gives_aligned_room_until_it_is_full() {
    assert_eq!(bump(0, 100, 10, 0, 16), Some((0, 10)));
    assert_eq!(bump(10, 100, 10, 0, 16), Some((16, 26)));
    assert_eq!(bump(90, 100, 4, 0, 16), Some((96, 100)));
    assert_eq!(bump(90, 100, 5, 0, 16), None);
    // A short copy whose descriptor spans more: all of it must lie inside.
    assert_eq!(bump(10, 100, 10, 84, 16), Some((16, 26)));
    assert_eq!(bump(10, 100, 10, 85, 16), None);
    assert_eq!(bump(1, u64::MAX, u64::MAX, 0, 16), None);
    // No batch is open.
    assert_eq!(bump(0, 0, 1, 0, 1), None);
}

#[test]
fn a_submit_names_the_semaphores_it_has() {
    let [present, tracer] = [1, 2].map(vk::Semaphore::from_raw);
    let none = vk::Semaphore::null();
    let s = semaphores(none, (none, 5));
    assert_eq!((s.n, s.timeline), (0, false));
    let s = semaphores(present, (tracer, 0));
    assert_eq!((s.n, s.timeline, s.all[0]), (1, false, present));
    let s = semaphores(none, (tracer, 7));
    assert_eq!((s.n, s.all[0], s.values[0]), (1, tracer, 7));
    let s = semaphores(present, (tracer, 7));
    assert_eq!((s.n, s.all, s.values), (2, [present, tracer], [0, 7]));
}

#[test]
fn a_pass_counts_its_draws_by_program() {
    let mut p = PassTime {
        ns: 0,
        w: 1,
        h: 1,
        draws: 0,
        progs: Vec::new(),
    };
    for (vertex, fragment) in [(1, 2), (1, 3), (1, 2)] {
        count(&mut p, vertex, fragment);
    }
    assert_eq!((p.draws, &p.progs[..]), (3, &[(1, 2, 2), (1, 3, 1)][..]));
    for n in 0..100 {
        count(&mut p, 9, n);
    }
    assert_eq!((p.draws, p.progs.len()), (103, 24));
}
