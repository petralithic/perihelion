//! Groups of SPU threads against programs that are Rust functions, with threads made to stumble
//! at the points where their order matters.

use super::cell::{EBUSY, EINVAL, EISCONN, ENOTCONN, ESRCH, ESTAT, OK};
use super::spu_group::{self as group, ALL_THREADS_EXIT, Exit, GROUP_EXIT, TERMINATED};
use super::spu_image::Image;
use super::{event_queue as queue, spu_calls};
use crate::spu::lifted_thread::{Segment, engine};
use crate::spu::mfc::ctx::{Channel, SpuCtx};
use crate::spu::ppu_fallback::{FALLBACKS, Fallback};
use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::time::{Duration, Instant};

/// Sometimes yields or sleeps a little, another way each time.
pub fn stumble() {
    static N: AtomicU32 = AtomicU32::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E37_79B9) >> 24;
    match n {
        0..64 => std::thread::yield_now(),
        64..96 => std::thread::sleep(Duration::from_micros(u64::from(n))),
        _ => {}
    }
}

// What a program does, on its own context.

fn stopping(c: *mut SpuCtx) -> bool {
    // SAFETY (here and below): the program's own live context.
    unsafe { AtomicI32::from_ptr(&raw mut (*c).stop_request) }.load(Ordering::SeqCst) != 0
}

/// `rdch SPU_RdInMbox`: `None` when the SPU is stopped instead.
fn read_mailbox(c: *mut SpuCtx) -> Option<u32> {
    loop {
        if stopping(c) {
            return None;
        }
        if let Some(v) = unsafe { Channel::pop(&raw mut (*c).ch_in_mbox) } {
            return Some(v);
        }
        std::thread::yield_now();
    }
}

fn read_signal(c: *mut SpuCtx) -> Option<u32> {
    loop {
        if stopping(c) {
            return None;
        }
        if let Some(v) = unsafe { Channel::pop(&raw mut (*c).ch_sig_notify[0]) } {
            return Some(v);
        }
        std::thread::yield_now();
    }
}

fn exit(c: *mut SpuCtx, code: u32, status: u32) {
    unsafe {
        Channel::push(&raw mut (*c).ch_out_mbox, status, 1);
        ((*c).status, (*c).stop_code) = (2, code);
    }
}

/// `sys_spu_thread_send_event`: the answer.
fn send(c: *mut SpuCtx, port: u32, data: u32) -> Option<u32> {
    unsafe {
        Channel::push(&raw mut (*c).ch_out_mbox, data, 1);
        assert!(spu_calls::request(c, port << 24 | 1));
    }
    read_mailbox(c)
}

/// Exits with its first argument.
unsafe extern "C" fn quick(c: *mut SpuCtx) {
    exit(c, 0x102, unsafe { (*c).gpr[3][1] });
}
/// Sends each word on port 5 and exits at 0.
unsafe extern "C" fn echo(c: *mut SpuCtx) {
    while let Some(v) = read_mailbox(c) {
        if v == 0 {
            return exit(c, 0x102, 0);
        }
        let Some(answer) = send(c, 5, v) else { return };
        if answer != 0 {
            return exit(c, 0x102, answer);
        }
    }
}
/// Waits to be stopped.
unsafe extern "C" fn sleeper(c: *mut SpuCtx) {
    let _ = read_mailbox(c);
}
/// Ends its group with 9.
unsafe extern "C" fn quitter(c: *mut SpuCtx) {
    exit(c, 0x101, 9);
}
/// Reads signals until bit 31.
unsafe extern "C" fn listener(c: *mut SpuCtx) {
    let mut seen = 0;
    while seen >> 31 == 0 {
        let Some(v) = read_signal(c) else { return };
        seen |= v;
    }
    exit(c, 0x102, seen & 0x7FFF_FFFF);
}
/// A worker: takes one word, passes it on, and ends.
unsafe extern "C" fn one_word(c: *mut SpuCtx) {
    if let Some(v) = unsafe { Channel::pop(&raw mut (*c).ch_in_mbox) } {
        unsafe {
            (*c).ls_store[0] = (*c).ls_store[0].wrapping_add(1);
            Channel::push(&raw mut (*c).ch_out_mbox, v, 1);
        }
    }
}

const QUICK: u32 = 0x100;
const ECHO: u32 = 0x200;
const SLEEPER: u32 = 0x300;
const QUITTER: u32 = 0x400;
const LISTENER: u32 = 0x500;
/// Found by its image, not its entry.
const ONE_WORD: u32 = 0x8000_0600;
const STAND_IN: u32 = 0x700;

fn group_of(programs: &[u32]) -> (u32, Vec<u32>) {
    engine::PROGRAMS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get_or_insert_with(|| {
            [
                (QUICK, (1, quick as crate::spu::lifted_thread::SpuFn)),
                (ECHO, (2, echo)),
                (SLEEPER, (3, sleeper)),
                (QUITTER, (4, quitter)),
                (LISTENER, (5, listener)),
                (ONE_WORD, (6, one_word)),
            ]
            .into()
        });
    // Other tests hold groups too, and there are 32.
    let id = loop {
        match group::create(programs.len() as u32, String::new()) {
            Ok(id) => break id,
            Err(_) => std::thread::sleep(Duration::from_millis(1)),
        }
    };
    let tids = (0..)
        .zip(programs)
        .map(|(i, &p)| {
            let image = Image {
                // A program of this kind has no function at its entry point.
                entry: if p == ONE_WORD { 0x9_9990 } else { p },
                elf: if p == ONE_WORD { p } else { 0 },
                segments: Vec::new(),
            };
            group::initialize(id, i, image, 0, [u64::from(i) + 1, 0, 0, 0]).expect("a thread")
        })
        .collect();
    (id, tids)
}

fn new_queue() -> u32 {
    queue::create(0, 127).expect("a queue")
}

fn next(q: u32) -> Option<[u64; 3]> {
    queue::receive(q, 5_000_000).ok().map(|e| e.data)
}

/// A user event's answer.
fn ask(id: u32, tid: u32, port: u32, value: u32, data: u32) -> i32 {
    let mut told = None;
    group::user_event(id, tid, port, value, data, |code| told = Some(code));
    told.expect("an answer")
}

const ENDED_WELL: Option<Exit> = Some(Exit {
    cause: ALL_THREADS_EXIT,
    status: 0,
});

/// Runs `f` and fails if it takes long: what these tests look for is a thread that never wakes.
fn soon<R>(limit: u64, f: impl FnOnce() -> R) -> R {
    let t = Instant::now();
    let r = f();
    let took = t.elapsed();
    assert!(took < Duration::from_millis(limit), "took {took:?}");
    r
}

#[test]
fn start_and_join_from_several_threads() {
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                let (id, tids) = group_of(&[QUICK; 5]);
                for _ in 0..200 {
                    assert_eq!(group::start(id), OK);
                    assert_eq!(group::join(id), ENDED_WELL);
                    assert!(
                        (1..)
                            .zip(&tids)
                            .all(|(i, &t)| group::exit_status(t) == Ok(i))
                    );
                }
                assert_eq!(group::destroy(id), OK);
                assert_eq!(group::start(id), ESRCH);
                assert_eq!(group::exit_status(tids[0]), Err(ESRCH));
            });
        }
    });
}

/// A joiner woke, or not, on a record that the next start had already cleared, or that belonged
/// to another group by then.
#[test]
fn a_joiner_gets_its_run_whatever_comes_next() {
    let (id, _) = group_of(&[QUITTER, SLEEPER]);
    let ended = Some(Exit {
        cause: GROUP_EXIT,
        status: 9,
    });
    for _ in 0..200 {
        assert_eq!(group::start(id), OK);
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| assert_eq!(group::join(id), ended));
            }
            assert_eq!(group::join(id), ended);
            assert_eq!(group::start(id), OK);
        });
        assert_eq!(group::join(id), ended);
    }
    std::thread::scope(|s| {
        assert_eq!(group::start(id), OK);
        s.spawn(|| assert!([ended, None].contains(&group::join(id))));
        assert_eq!(group::join(id), ended);
        assert_eq!(group::destroy(id), OK);
    });
}

/// Only the status was noted, and a join waited for the other threads for ever.
#[test]
fn a_group_exit_stops_every_thread() {
    let (id, _) = group_of(&[SLEEPER, QUITTER, SLEEPER, ECHO]);
    for _ in 0..50 {
        assert_eq!(group::start(id), OK);
        let exit = soon(5000, || group::join(id)).expect("a group");
        assert_eq!((exit.cause, exit.status), (GROUP_EXIT, 9));
    }
    assert_eq!(group::destroy(id), OK);
}

/// Terminate changed the record alone: the threads ran on in memory the title then reused, and
/// the group could never be destroyed.
#[test]
fn terminate_stops_every_thread() {
    let (id, tids) = group_of(&[SLEEPER, ECHO, LISTENER]);
    for _ in 0..50 {
        assert_eq!(group::start(id), OK);
        std::thread::scope(|s| {
            s.spawn(|| {
                let exit = group::join(id).expect("a group");
                assert_eq!((exit.cause, exit.status), (TERMINATED, -3));
            });
            // The joiner may come before or after.
            stumble();
            group::terminate(id, -3);
            assert!(tids.iter().all(|&t| group::exit_status(t) == Ok(0)));
        });
    }
    // Nothing runs now, so the end stands.
    group::terminate(id, 7);
    assert_eq!(group::join(id).map(|e| e.status), Some(-3));
    assert_eq!(group::destroy(id), OK);
}

/// A terminate that found the threads gone took their group's own exit away.
#[test]
fn the_first_reason_to_end_stands() {
    let (id, _) = group_of(&[QUITTER, QUICK]);
    for _ in 0..200 {
        assert_eq!(group::start(id), OK);
        let before = group::join(id);
        group::terminate(id, 1);
        assert_eq!(group::join(id), before);
        assert_eq!(before.map(|e| e.cause), Some(GROUP_EXIT));
    }
    assert_eq!(group::destroy(id), OK);
}

#[test]
fn a_running_group_is_neither_started_nor_destroyed() {
    let (id, tids) = group_of(&[SLEEPER]);
    assert_eq!(group::start(id), OK);
    assert_eq!(group::start(id), ESTAT);
    assert_eq!(group::exit_status(tids[0]), Err(ESTAT));
    let t = Instant::now();
    assert_eq!(group::destroy(id), EBUSY);
    assert!(t.elapsed() >= Duration::from_millis(200));
    // One told to quit is waited for.
    assert_eq!(group::mail(tids[0], 0), OK);
    assert_eq!(group::destroy(id), OK);
    assert_eq!(group::destroy(id), OK, "titles destroy twice");
}

/// A stand-in had no context, so it was not seen to run: it was started again beside itself, and
/// destroyed under itself, after which it marked another group's thread as ended.
#[test]
fn a_stand_in_counts_as_running() {
    static GO: AtomicU32 = AtomicU32::new(0);
    static RUNS: AtomicU32 = AtomicU32::new(0);
    unsafe extern "C" fn stand_in(tid: u32, _: u32, _: u32, _: *mut c_void) -> i32 {
        RUNS.fetch_add(1, Ordering::SeqCst);
        while GO.load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }
        let ls = spu_calls::ffi::spu_thread_get_local_store(tid);
        // SAFETY: the thread's own local store.
        i32::from(unsafe { ls.add(16).read() })
    }
    FALLBACKS.register(
        STAND_IN,
        Fallback {
            run: stand_in,
            user: std::ptr::null_mut(),
        },
    );
    let (id, tids) = group_of(&[STAND_IN]);
    // It finds in its local store what the PPU put there before.
    assert!(
        group::context(tids[0])
            .expect("a thread")
            .write_ls(16, [42])
    );
    assert_eq!(group::start(id), OK);
    assert_eq!(group::start(id), ESTAT);
    assert_eq!(group::destroy(id), EBUSY);
    GO.store(1, Ordering::SeqCst);
    assert_eq!(group::join(id), ENDED_WELL);
    assert_eq!(group::exit_status(tids[0]), Ok(42));
    assert_eq!(RUNS.load(Ordering::SeqCst), 1);
    // A word for it is one more call.
    assert_eq!(group::mail(tids[0], 1), OK);
    assert_eq!(RUNS.load(Ordering::SeqCst), 2);
    assert_eq!(group::kept(tids[0]), 0, "and is not kept for later");
    assert_eq!(group::destroy(id), OK);
}

/// The event woke the PPU before its answer was in the SPU's mailbox, and the SPU took the PPU's
/// next word for the answer.
#[test]
fn every_word_reaches_the_spu_in_order() {
    let (id, tids) = group_of(&[ECHO]);
    let q = new_queue();
    assert_eq!(group::connect(tids[0], q, 5), OK);
    for round in 1..20 {
        assert_eq!(group::start(id), OK);
        std::thread::scope(|s| {
            s.spawn(|| {
                for v in 1..200 {
                    assert_eq!(next(q).map(|d| d[2]), Some(v), "round {round}");
                    assert_eq!(group::mail(tids[0], v as u32 + 1), OK);
                }
                assert_eq!(next(q).map(|d| d[2]), Some(200));
                assert_eq!(group::mail(tids[0], 0), OK);
            });
            assert_eq!(group::mail(tids[0], 1), OK);
        });
        assert_eq!(group::join(id), ENDED_WELL);
    }
    assert_eq!(queue::destroy(q, true), OK);
    assert_eq!(group::destroy(id), OK);
}

/// A word that came as a worker ended went into a context that was being given up, and nobody
/// answered it. Two threads that wrote to one that had ended ran it twice at once.
#[test]
fn a_worker_answers_every_word() {
    const EACH: u32 = 2000;
    let (id, tids) = group_of(&[ONE_WORD]);
    let q = new_queue();
    assert_eq!(group::connect(tids[0], q, 0x3F), OK);
    assert_eq!(group::start(id), OK);
    let (sent, taken) = (&AtomicU32::new(0), &AtomicU32::new(0));
    let mut got = std::thread::scope(|s| {
        for w in 0..2 {
            let tid = tids[0];
            s.spawn(move || {
                for i in 0..EACH {
                    // A full queue would refuse the worker's event.
                    while sent.load(Ordering::SeqCst) > taken.load(Ordering::SeqCst) + 64 {
                        std::thread::yield_now();
                    }
                    sent.fetch_add(1, Ordering::SeqCst);
                    assert_eq!(group::mail(tid, 1 + w * EACH + i), OK);
                    if i % 8 == 0 {
                        stumble();
                    }
                }
            });
        }
        let mut got = Vec::new();
        while got.len() < 2 * EACH as usize {
            match next(q) {
                Some([v, 0, 0]) => {
                    taken.fetch_add(1, Ordering::SeqCst);
                    got.push(v);
                }
                other => panic!("{other:?} after {} words", got.len()),
            }
        }
        got
    });
    got.sort_unstable();
    assert!(got.into_iter().eq(1..=u64::from(2 * EACH)));
    assert_eq!(queue::destroy(q, true), OK);
    assert_eq!(group::destroy(id), OK);
}

#[test]
fn a_word_before_the_start_is_kept_and_a_full_mailbox_says_so() {
    let (id, tids) = group_of(&[ECHO, QUICK, LISTENER]);
    assert_eq!(group::mail(tids[0], 0), OK);
    assert_eq!(group::start(id), OK);
    // The listener never reads its mailbox.
    assert!((0..4).all(|_| group::mail(tids[2], 1) == OK));
    assert_eq!(group::mail(tids[2], 1), EBUSY);
    assert!(group::signal(tids[2], 0, 1 << 31));
    assert_eq!(group::join(id), ENDED_WELL);
    assert_eq!(group::mail(tids[1], 1), OK, "it has exited");
    assert_eq!(group::mail(0xDEAD, 1), OK, "titles take an error badly");
    assert_eq!(group::destroy(id), OK);
}

#[test]
fn no_signal_is_lost() {
    let (id, tids) = group_of(&[LISTENER]);
    assert_eq!(group::set_config(tids[0], 1), OK);
    assert_eq!(group::set_config(tids[0], 4), EINVAL);
    assert_eq!(group::config(tids[0]), Some(1));
    for _ in 0..200 {
        assert_eq!(group::start(id), OK);
        std::thread::scope(|s| {
            for w in 0..4 {
                let tid = tids[0];
                s.spawn(move || {
                    for b in 0..7 {
                        assert!(group::signal(tid, 0, 1 << (w * 7 + b)));
                        stumble();
                    }
                });
            }
        });
        assert!(group::signal(tids[0], 0, 1 << 31));
        assert_eq!(group::join(id), ENDED_WELL);
        assert_eq!(group::exit_status(tids[0]), Ok(0x0FFF_FFFF));
    }
    assert!(!group::signal(0xDEAD, 0, 1));
    assert_eq!(group::destroy(id), OK);
}

/// The SPU starts while the PPU is on its way to the call that binds the port it sends to.
#[test]
fn an_event_waits_for_its_port() {
    for of_group in [false, true] {
        for i in 0..30 {
            let (id, tids) = group_of(&[ECHO]);
            let q = new_queue();
            assert_eq!(group::mail(tids[0], 7), OK);
            assert_eq!(group::start(id), OK);
            std::thread::sleep(Duration::from_millis(i % 6 * 8));
            if of_group {
                assert_eq!(group::group_connect_ports(id, q, 1 << 5), Ok(5));
            } else {
                assert_eq!(group::connect(tids[0], q, 5), OK);
            }
            let tid = u64::from(tids[0]);
            assert_eq!(next(q), Some([tid, 5 << 32 | 1, 7]));
            assert_eq!(group::mail(tids[0], 0), OK);
            assert_eq!(group::join(id), ENDED_WELL);
            assert_eq!(queue::destroy(q, false), OK);
            assert_eq!(group::destroy(id), OK);
        }
    }
}

#[test]
fn an_event_nobody_takes_is_answered() {
    let (id, tids) = group_of(&[QUICK]);
    let t = Instant::now();
    assert_eq!(ask(id, tids[0], 9, 0, 0), ENOTCONN);
    let took = t.elapsed();
    assert!((150..1000).contains(&took.as_millis()), "{took:?}");
    // No such thread, no such group: nothing to wait for.
    soon(100, || {
        assert_eq!(ask(id, 0xDEAD, 9, 0, 0), ENOTCONN);
        assert_eq!(ask(0xDEAD, tids[0], 9, 0, 0), ENOTCONN);
    });
    let q = queue::create(0, 1).expect("a queue");
    assert_eq!(group::connect(tids[0], q, 9), OK);
    assert_eq!(ask(id, tids[0], 9, 0, 0), OK);
    assert_eq!(ask(id, tids[0], 9, 0, 0), EBUSY, "full");
    assert_eq!(queue::destroy(q, true), OK);
    assert_eq!(ask(id, tids[0], 9, 0, 0), ENOTCONN, "gone");
    assert_eq!(group::destroy(id), OK);
}

/// Terminating a group whose SPU waits for a port took the whole wait.
#[test]
fn a_stopped_thread_does_not_wait_for_a_port() {
    let (id, tids) = group_of(&[ECHO]);
    assert_eq!(group::mail(tids[0], 7), OK);
    assert_eq!(group::start(id), OK);
    std::thread::sleep(Duration::from_millis(5));
    soon(150, || group::terminate(id, 0));
    assert_eq!(group::destroy(id), OK);
}

/// Disconnect did nothing: the SPU's events went on to the old queue, or, once that was gone, to
/// a new one that had been given its id.
#[test]
fn nothing_comes_after_a_disconnect() {
    let (id, tids) = group_of(&[QUICK]);
    let (tid, q) = (tids[0], new_queue());
    for _ in 0..300 {
        assert_eq!(group::connect(tid, q, 6), OK);
        std::thread::scope(|s| {
            s.spawn(|| group::out_word(id, tid, 0x0600_0000, true));
            stumble();
            assert_eq!(group::disconnect(tid, 6), OK);
            let _ = queue::drain(q);
            assert!(queue::try_receive(q, 8).is_ok_and(|e| e.is_empty()));
        });
        assert!(queue::try_receive(q, 8).is_ok_and(|e| e.is_empty()));
    }
    assert_eq!(group::disconnect(tid, 6), ENOTCONN);
    assert_eq!(group::disconnect(0xDEAD, 6), ESRCH);

    assert_eq!(group::connect(tid, q, 6), OK);
    assert_eq!(queue::destroy(q, false), OK);
    let same = std::iter::repeat_with(new_queue)
        .take(127)
        .find(|n| *n == q);
    group::out_word(id, tid, 0x0600_0000, true);
    if same.is_some() {
        assert!(queue::try_receive(q, 8).is_ok_and(|e| e.is_empty()));
    }
    assert_eq!(group::destroy(id), OK);
}

/// A thread had eight places for ports and dropped the ninth; one port of two got the other's.
#[test]
fn each_port_has_its_queue() {
    let (id, tids) = group_of(&[QUICK]);
    let (a, b) = (new_queue(), new_queue());
    for port in 0..64 {
        let q = if port % 2 == 0 { a } else { b };
        assert_eq!(group::connect(tids[0], q, port), OK);
    }
    for port in 0..64 {
        assert_eq!(ask(id, tids[0], port, 1, port), OK);
        let q = if port % 2 == 0 { a } else { b };
        assert_eq!(next(q).map(|d| d[2]), Some(u64::from(port)));
    }
    // The thread's own port goes before the group's.
    assert_eq!(group::group_connect_ports(id, a, 0b110), Ok(1));
    assert_eq!(group::group_connect_ports(id, b, 0b110), Ok(2));
    assert_eq!(group::group_connect_ports(id, b, 0b110), Err(EISCONN));
    assert_eq!(group::group_connect_ports(id, b, 0), Err(EINVAL));
    assert_eq!(ask(id, tids[0], 1, 0, 77), OK);
    assert_eq!(next(b).map(|d| d[2]), Some(77));
    assert_eq!(group::disconnect(tids[0], 1), OK);
    assert_eq!(ask(id, tids[0], 1, 0, 78), OK);
    assert_eq!(next(a).map(|d| d[2]), Some(78));
    assert_eq!(group::group_disconnect_port(id, 1), OK);
    assert_eq!(group::group_disconnect_port(id, 1), ENOTCONN);
    // A word for no port goes to the first queue the thread bound.
    group::out_word(id, tids[0], 0xF000_0001, true);
    assert_eq!(next(a).map(|d| d[0]), Some(0xF000_0001));
    assert_eq!(group::connect(tids[0], 0x7FFF, 1), ESRCH);
    for q in [a, b] {
        assert_eq!(queue::destroy(q, true), OK);
    }
    assert_eq!(group::destroy(id), OK);
}

/// The event came with a join: never without one, and once for each of two.
#[test]
fn a_run_raises_one_event_as_it_ends() {
    let (id, _) = group_of(&[QUITTER, SLEEPER]);
    let (q, other) = (new_queue(), new_queue());
    assert_eq!(group::group_connect(id, q, 1), OK);
    // Another type's connection, made and gone, takes nothing from the first.
    assert_eq!(group::group_connect(id, other, 2), OK);
    group::group_disconnect(id, 2);
    for _ in 0..50 {
        assert_eq!(group::start(id), OK);
        assert_eq!(next(q), Some([9, u64::from(GROUP_EXIT), 0]));
        let _ = group::join(id);
        let _ = group::join(id);
        assert!(queue::try_receive(q, 8).is_ok_and(|e| e.is_empty()));
    }
    group::group_disconnect(id, 1);
    assert_eq!(group::start(id), OK);
    let _ = group::join(id);
    for q in [q, other] {
        assert!(queue::try_receive(q, 8).is_ok_and(|e| e.is_empty()));
        assert_eq!(queue::destroy(q, true), OK);
    }
    assert_eq!(group::destroy(id), OK);
}

/// A thread's place could be past the group's, and it never started; one made twice lost the
/// first for good.
#[test]
fn a_group_has_the_threads_it_was_made_for() {
    let id = group::create(2, String::new()).expect("a group");
    let make = |slot| group::initialize(id, slot, Image::default(), 0, [0; 4]);
    assert!(make(0).is_ok());
    assert_eq!(make(0), Err(EBUSY));
    assert_eq!(make(2), Err(EINVAL));
    assert_eq!(
        group::initialize(0xDEAD, 0, Image::default(), 0, [0; 4]),
        Err(ESRCH)
    );
    // No code for it: it ends at once.
    assert_eq!(group::start(id), OK);
    assert_eq!(group::join(id), ENDED_WELL);
    assert_eq!(group::join(0xDEAD), None);
    assert_eq!(group::destroy(id), OK);
}

#[test]
fn the_worst_status_is_the_groups() {
    let (id, tids) = group_of(&[QUICK, QUICK]);
    group::set_argument(tids[1], 0, [u64::from((-7i32).cast_unsigned()), 0, 0, 0]);
    assert_eq!(group::start(id), OK);
    assert_eq!(group::join(id).map(|e| e.status), Some(-7));
    assert_eq!(group::destroy(id), OK);
}

/// Start and terminate, connect and disconnect, mail and destroy, all at once: every call
/// returns, and the group ends.
#[test]
fn everything_at_once_ends() {
    for _ in 0..20 {
        let (id, tids) = group_of(&[ECHO, SLEEPER, QUICK, LISTENER]);
        let q = new_queue();
        soon(20_000, || {
            std::thread::scope(|s| {
                s.spawn(|| {
                    for _ in 0..30 {
                        let _ = group::start(id);
                        stumble();
                        group::terminate(id, 1);
                    }
                });
                s.spawn(|| {
                    for _ in 0..30 {
                        let _ = group::connect(tids[0], q, 5);
                        let _ = group::mail(tids[0], 3);
                        let _ = group::disconnect(tids[0], 5);
                        let _ = group::signal(tids[3], 0, 1);
                    }
                });
                for _ in 0..2 {
                    s.spawn(|| {
                        for _ in 0..30 {
                            let _ = group::join(id);
                            stumble();
                        }
                    });
                }
            });
            group::terminate(id, 1);
            assert_eq!(group::destroy(id), OK);
        });
        assert_eq!(queue::destroy(q, true), OK);
    }
}

/// Titles rewrite one image and one block of arguments for each thread.
#[test]
fn a_thread_keeps_the_image_it_was_made_from() {
    use crate::hle::guest;
    guest::reset();
    let words = |at: u32, w: &[u32]| {
        for (i, w) in (0..).zip(w) {
            guest::w32(at + i * 4, *w);
        }
    };
    guest::write(0x3000, &[1, 2, 3, 4]);
    words(0x2000, &[1, 0x40, 4, 0, 0x3000, 0x3000]);
    words(0x1000, &[0, SLEEPER, 0x2000, 1]);
    let image = Image::read(0x1000);
    assert_eq!(
        image.segments,
        [Segment {
            kind: 1,
            ls: 0x40,
            size: 4,
            src: 0x3000
        }]
    );
    let (id, _) = group_of(&[QUICK]);
    let own = group::create(1, String::new()).expect("a group");
    let tid = group::initialize(own, 0, image, 0, [0; 4]).expect("a thread");
    words(0x1000, &[0, QUICK, 0, 0]);
    words(0x2000, &[0; 6]);
    assert_eq!(group::start(own), OK);
    let ctx = group::context(tid).expect("a thread");
    assert_eq!(ctx.read_ls(0x40), Some([1, 2, 3, 4]));
    group::terminate(own, 0);
    assert_eq!(group::destroy(own), OK);
    assert_eq!(group::destroy(id), OK);
}
