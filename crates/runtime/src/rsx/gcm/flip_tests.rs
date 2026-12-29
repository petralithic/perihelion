//! Flips and callbacks: a title's threads against the display clock, the walker and each other.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Arc, Barrier, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use super::flips::{DONE, Flips, VSYNC, Via, WAITING};
use super::handlers::{Handlers, Pending};
use super::pump::{FLIP, Pump, VBLANK, thread::Worker};
use crate::hle::guest;

const VBLANK_OPD: u32 = 0x300;
const FLIP_OPD: u32 = 0x400;
const USER_OPD: u32 = 0x500;

/// One title: its flips, its callbacks, and the walker's count.
struct Title {
    flips: Flips,
    pump: Pump,
    handlers: Handlers,
    user: Pending,
    reached: AtomicU32,
}

impl Title {
    fn new() -> Self {
        guest::reset();
        let t = Self {
            flips: Flips::new(),
            pump: Pump::new(),
            handlers: Handlers::new(),
            user: Pending::new(),
            reached: AtomicU32::new(0),
        };
        t.handlers.vblank.set(VBLANK_OPD);
        t.handlers.flip.set(FLIP_OPD);
        t.handlers.user.set(USER_OPD);
        t
    }

    /// `cellGcm_request_tick`; whether it completed a flip.
    fn tick(&self) -> bool {
        let done = self.flips.beat(self.reached.load(SeqCst));
        self.pump.vblanks.fetch_add(1, Relaxed);
        self.pump.post(if done { VBLANK | FLIP } else { VBLANK });
        done
    }

    fn pump(&self, call: impl Fn(u32, u64)) -> bool {
        self.pump.run(&self.flips, &self.handlers, &self.user, call)
    }

    fn pump_log(&self) -> Vec<(u32, u64)> {
        let log = RefCell::new(Vec::new());
        self.pump(|opd, arg| log.borrow_mut().push((opd, arg)));
        log.into_inner()
    }

    fn deliver(&self) {
        self.pump(|_, _| {});
    }

    /// The walker comes to a flip.
    fn reach(&self) {
        self.reached.fetch_add(1, SeqCst);
    }
}

// What `test_gcm_flip_status.c` checked.

#[test]
fn a_flip_is_done_once_the_rsx_has_done_it_and_the_title_is_told() {
    let t = Title::new();
    t.flips.request(Via::Stream, 7);
    assert_eq!(t.flips.last_time.load(Relaxed), 7);
    assert!(!t.tick(), "still ahead of the walker");
    assert_eq!(t.pump_log(), [(VBLANK_OPD, 1)]);
    assert_eq!(t.flips.status(), WAITING);
    t.reach();
    assert!(t.tick());
    assert_eq!(t.flips.status(), WAITING, "not before a guest thread pumps");
    assert_eq!(t.pump_log(), [(VBLANK_OPD, 2), (FLIP_OPD, 1)]);
    assert_eq!(t.flips.status(), DONE);
    assert!(!t.tick(), "once");
}

/// inFAMOUS 2 writes its next `put` in the flip handler, and hung when a late completion took a
/// newer flip for done.
#[test]
fn a_late_completion_leaves_a_newer_flip_waiting() {
    let t = Title::new();
    t.flips.request(Via::Stream, 0);
    t.reach();
    assert!(t.tick());
    t.flips.request(Via::Stream, 0);
    assert!(t.pump_log().contains(&(FLIP_OPD, 1)));
    assert_eq!(t.flips.status(), WAITING);
    t.reach();
    assert!(t.tick());
    t.deliver();
    assert_eq!(t.flips.status(), DONE);
}

#[test]
fn a_wait_ends_after_64_ms_and_leaves_the_flip_to_its_beat() {
    let t = Title::new();
    t.flips.request(Via::Stream, 0);
    let slept = Cell::new(Duration::ZERO);
    let nap = |d| slept.set(slept.get() + d);
    t.flips.wait(|| t.deliver(), nap);
    assert_eq!(slept.get(), Duration::from_millis(64));
    assert_eq!(t.flips.status(), WAITING);
    t.reach();
    assert!(t.tick());
    assert!(t.pump_log().contains(&(FLIP_OPD, 1)));
}

/// It slept out its 64 ms: nobody else delivered the flip.
#[test]
fn a_title_with_one_thread_waits_no_longer_than_its_flip_takes() {
    let t = Title::new();
    t.flips.request(Via::Direct, 0);
    let slept = Cell::new(0);
    t.flips.wait(
        || t.deliver(),
        |_| {
            slept.set(slept.get() + 1);
            if slept.get() == 16 {
                assert!(t.tick());
            }
        },
    );
    assert_eq!((slept.get(), t.flips.status()), (16, DONE));
}

// What `test_gcm_flip_stream.c` checked, past what `fifo_tests` and the walker's tests do.

/// Twisted Metal resets the status and builds its next frame for a second. A beat in between that
/// reported a flip made it write over commands the walker was still to read.
#[test]
fn a_beat_with_nothing_outstanding_completes_nothing() {
    let t = Title::new();
    t.flips.expect();
    assert!(!t.tick());
    t.flips.request(Via::Stream, 0);
    assert!(!t.tick());
    // A newer one behind it, not executed yet, does not hold it back.
    t.reach();
    t.flips.request(Via::Stream, 0);
    assert!(t.tick());
    assert!(!t.tick());
}

#[test]
fn a_flip_past_the_stream_completes_on_the_next_beat_once() {
    let t = Title::new();
    t.flips.request(Via::Direct, 0);
    assert!(t.tick());
    assert!(!t.tick());
    // Two at once are one completion, as two in the stream are.
    t.flips.request(Via::Direct, 0);
    t.flips.request(Via::Direct, 0);
    assert!(t.tick());
    assert!(!t.tick());
    // One of each kind take a beat each.
    t.flips.request(Via::Direct, 0);
    t.flips.request(Via::Stream, 0);
    t.reach();
    assert!(t.tick() && t.tick() && !t.tick());
}

/// With two flips on their way, the first completion makes the status done. The beat of the second
/// was skipped then: its handler came with the flip after it, before that one was executed.
#[test]
fn a_flip_completes_on_its_beat_though_the_status_is_done() {
    let t = Title::new();
    t.flips.request(Via::Stream, 0);
    t.flips.request(Via::Stream, 0);
    t.reach();
    assert!(t.tick());
    t.deliver();
    assert_eq!(t.flips.status(), DONE);
    t.reach();
    assert!(t.tick());
    t.deliver();
    t.flips.request(Via::Stream, 0);
    assert!(!t.tick(), "nothing left over for the next flip");
}

/// A walker already at the marker, and a beat, before the title's call has got to the status. The
/// beat used to take the flip, and the status then waited for good.
#[test]
fn a_flip_reached_before_the_title_has_asked_is_left_to_the_next_beat() {
    let t = Title::new();
    t.reach();
    assert!(!t.tick());
    t.flips.request(Via::Stream, 0);
    assert!(t.tick());
    t.deliver();
    assert_eq!(t.flips.status(), DONE);
}

/// Every flip is done in the end, whenever its request comes in a beat.
fn none_is_lost(via: Via) {
    const N: u32 = 30_000;
    let t = Arc::new(Title::new());
    let stop = Arc::new(AtomicBool::new(false));
    let clock = {
        let (t, stop) = (Arc::clone(&t), Arc::clone(&stop));
        thread::spawn(move || {
            while !stop.load(Relaxed) {
                t.tick();
                t.deliver();
            }
        })
    };
    for n in 0..N {
        if via == Via::Stream {
            t.reach();
        }
        t.flips.request(via, 0);
        let since = Instant::now();
        while t.flips.status() == WAITING {
            assert!(since.elapsed() < Duration::from_secs(5), "flip {n} is lost");
            std::hint::spin_loop();
        }
    }
    stop.store(true, Relaxed);
    clock.join().unwrap();
    assert!(!t.tick(), "and none is left over");
}

#[test]
fn no_flip_past_the_stream_is_lost_to_a_beat() {
    none_is_lost(Via::Direct);
}

#[test]
fn no_flip_of_the_stream_is_lost_to_a_beat() {
    none_is_lost(Via::Stream);
}

/// Two clocks, as a port with both `cellGcm_request_tick` and `cellGcmTickFlip` has.
#[test]
fn two_beats_at_once_complete_a_flip_once() {
    let t = Title::new();
    let gate = Barrier::new(3);
    let done = AtomicU32::new(0);
    thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| {
                for _ in 0..5_000 {
                    gate.wait();
                    if t.flips.beat(t.reached.load(SeqCst)) {
                        done.fetch_add(1, Relaxed);
                    }
                    gate.wait();
                }
            });
        }
        for n in 0..5_000 {
            if n % 2 == 0 {
                t.flips.request(Via::Direct, 0);
            } else {
                t.flips.request(Via::Stream, 0);
                t.reach();
            }
            gate.wait();
            gate.wait();
            assert_eq!(done.swap(0, Relaxed), 1);
        }
    });
}

/// The present loop: it takes a waiting flip, or sees that the count has moved. Either way it has
/// the whole flip, and shows it once.
#[test]
fn a_flip_is_presented_once() {
    const N: u32 = 20_000;
    let f = Flips::new();
    let presents = AtomicU32::new(0);
    thread::scope(|s| {
        s.spawn(|| {
            let mut last = 0;
            while last != N {
                if f.take_unpresented() || f.count() != last {
                    // As the count's branch does.
                    let now = f.count();
                    f.take_unpresented();
                    last = now;
                    presents.fetch_add(1, SeqCst);
                }
            }
        });
        for n in 1..=N {
            f.show(true);
            while presents.load(SeqCst) != n {
                std::hint::spin_loop();
            }
        }
    });
    assert_eq!((presents.into_inner(), f.count()), (N, N));
    assert!(!f.take_unpresented());
}

#[test]
fn no_flip_is_lost_between_a_look_and_a_clear() {
    let f = Flips::new();
    let (taken, stop) = (AtomicU32::new(0), AtomicBool::new(false));
    thread::scope(|s| {
        s.spawn(|| {
            while !stop.load(Relaxed) {
                if f.take_unpresented() {
                    taken.fetch_add(1, SeqCst);
                }
            }
        });
        for n in 1..=50_000 {
            f.show(true);
            let since = Instant::now();
            while taken.load(SeqCst) != n {
                assert!(since.elapsed() < Duration::from_secs(5), "flip {n} is lost");
                std::hint::spin_loop();
            }
        }
        stop.store(true, Relaxed);
    });
}

#[test]
fn the_count_wraps_without_a_flip_to_present() {
    let f = Flips::new();
    f.shown.store(u32::MAX.into(), Relaxed);
    f.show(false);
    assert_eq!((f.count(), f.take_unpresented()), (0, false));
    f.show(true);
    assert_eq!((f.count(), f.take_unpresented()), (1, true));
}

/// What one run leaves outstanding does not call the next one's handlers or complete its flips.
#[test]
fn a_run_ends_with_nothing_on_its_way() {
    let t = Title::new();
    t.flips.request(Via::Direct, 5);
    t.flips.request(Via::Stream, 5);
    t.reach();
    t.tick();
    t.flips.request(Via::Direct, 5);
    t.pump.reset();
    t.flips.reset(t.reached.load(SeqCst), 0);
    assert_eq!(t.flips.status(), DONE);
    assert_eq!(t.flips.mode.load(Relaxed), VSYNC);
    assert_eq!(t.flips.last_time.load(Relaxed), 0);
    assert!(t.pump_log().is_empty());
    t.flips.expect();
    assert!(!t.tick());
}

/// A title waits for a flip that never comes, and another of its threads ends the run.
#[test]
fn a_wait_ends_with_the_run() {
    let t = Title::new();
    let (waits, at_wait) = mpsc::channel();
    thread::scope(|s| {
        s.spawn(|| {
            let naps = Cell::new(0);
            t.flips.request(Via::Stream, 0);
            t.flips.wait(
                || t.deliver(),
                |_| {
                    naps.set(naps.get() + 1);
                    waits.send(()).unwrap();
                    while t.flips.status() == WAITING {
                        thread::yield_now();
                    }
                },
            );
            assert_eq!(naps.get(), 1);
        });
        at_wait.recv().unwrap();
        t.handlers.reset();
        t.flips.reset(0, 0);
    });
    // One claimed before the end and delivered after it is not the new run's.
    t.flips.expect();
    t.pump.post(FLIP);
    t.deliver();
    assert_eq!(t.flips.status(), WAITING);
}

// What `test_gcm_user_command.c` checked.

#[test]
fn a_command_posted_from_a_handler_waits_for_the_next_pump() {
    let t = Title::new();
    let seen = RefCell::new(Vec::new());
    let pump = || {
        t.pump(|opd, arg| {
            seen.borrow_mut().push((opd, arg));
            if arg == 0xAA {
                t.user.post(0xBB);
                assert!(!t.pump(|_, _| panic!("nested")));
            }
            if opd == VBLANK_OPD {
                t.user.post(0xDD);
            }
        })
    };
    t.user.post(1);
    t.user.post(0xAA);
    assert!(pump());
    assert_eq!(seen.take(), [(USER_OPD, 0xAA)], "the last of two");
    assert!(pump() && pump());
    assert_eq!(seen.take(), [(USER_OPD, 0xBB)]);
    t.user.post(0);
    pump();
    assert_eq!(seen.take(), [(USER_OPD, 0)]);
    // Claimed before the vblank's handler posts another.
    t.user.post(0xCC);
    t.tick();
    pump();
    assert_eq!(seen.take(), [(VBLANK_OPD, 1), (USER_OPD, 0xCC)]);
    pump();
    assert_eq!(seen.take(), [(USER_OPD, 0xDD)]);
    assert!(t.pump.idle(&t.user));
}

#[test]
fn a_second_pump_does_not_overtake_the_first() {
    let t = Title::new();
    let (paused, at_pause) = mpsc::channel();
    let (go, resume) = mpsc::channel::<()>();
    let seen = std::sync::Mutex::new(Vec::new());
    thread::scope(|s| {
        t.user.post(0xE1);
        t.tick();
        let first = s.spawn(|| {
            let resume = resume;
            t.pump(|opd, arg| {
                if opd == VBLANK_OPD {
                    paused.send(()).unwrap();
                    resume.recv().unwrap();
                }
                seen.lock().unwrap().push(arg);
            })
        });
        at_pause.recv().unwrap();
        t.user.post(0xE2);
        assert!(!t.pump(|_, _| panic!("overtook")));
        assert!(!t.pump.idle(&t.user), "it stays");
        go.send(()).unwrap();
        assert!(first.join().unwrap());
    });
    assert_eq!(t.pump_log(), [(USER_OPD, 0xE2)]);
    assert_eq!(seen.into_inner().unwrap(), [1, 0xE1]);
}

/// Four threads pump while a clock ticks: no handler nests or meets itself, and none is lost.
#[test]
fn pumps_take_turns_at_full_speed() {
    const N: u32 = 20_000;
    let t = Title::new();
    let (inside, flips, stop) = (
        AtomicBool::new(false),
        AtomicU32::new(0),
        AtomicBool::new(false),
    );
    thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                while !stop.load(Relaxed) {
                    if t.pump.idle(&t.user) {
                        continue;
                    }
                    t.pump(|opd, _| {
                        assert!(!inside.swap(true, SeqCst), "two at once");
                        if opd == FLIP_OPD {
                            flips.fetch_add(1, SeqCst);
                        }
                        inside.store(false, SeqCst);
                    });
                }
            });
        }
        for n in 1..=N {
            t.flips.request(Via::Direct, 0);
            assert!(t.tick());
            let since = Instant::now();
            while flips.load(SeqCst) != n {
                assert!(since.elapsed() < Duration::from_secs(5), "flip {n} is lost");
                std::hint::spin_loop();
            }
        }
        stop.store(true, Relaxed);
    });
    assert_eq!(t.flips.status(), DONE);
}

/// `GCM_HANDLER_THREAD`: one thread runs every handler, is woken for each, and callers do not.
#[test]
fn the_handler_thread_gets_every_post() {
    const N: u32 = 20_000;
    let worker: &'static Worker = Box::leak(Box::new(Worker::new()));
    let t: &'static Title = Box::leak(Box::new(Title::new()));
    let (tell, told) = mpsc::channel();
    let run = move || {
        t.pump(|opd, _| {
            if opd == FLIP_OPD {
                tell.send(thread::current().id()).unwrap();
            }
        }) && !t.pump.idle(&t.user)
    };
    let mut on = None;
    for n in 0..N {
        t.flips.request(Via::Direct, 0);
        assert!(t.tick());
        worker.kick();
        if n == 0 {
            // Posted before there was a thread.
            assert!(worker.takes_over(run.clone()));
        }
        let id = told.recv_timeout(Duration::from_secs(5)).expect("a flip");
        assert_ne!(id, thread::current().id());
        assert_eq!(*on.get_or_insert(id), id);
    }
    assert!(worker.takes_over(run));
}

mod whole {
    //! The firmware's functions over the statics, in one test: there is one of each.
    use super::*;
    use crate::rsx::gcm::exports::*;
    use crate::rsx::gcm::{DISPLAYS, FLIPS, HANDLERS, PUMP, RING, USER, ffi, flip_reached, pump};

    /// Nothing is mapped at IO 0 here, so no context holds a flip.
    #[test]
    fn a_title_from_init_to_terminate() {
        const INVALID: i32 = 0x8021_0003_u32.cast_signed();
        guest::reset();
        assert_eq!(cellGcmInit(0x1_0000, 0, 0), 0);
        assert_eq!(cellGcmInit(0x1_0000, 0, 0), 0x8021_00FF_u32.cast_signed());
        assert_eq!(cellGcmSetFlipCommand(1), INVALID, "no such buffer yet");
        assert_eq!(cellGcmSetPrepareFlip(0, 1), INVALID);
        assert_eq!(cellGcmSetDisplayBuffer(1, 0, 0x1400, 1280, 720), 0);
        cellGcmSetFlipHandler(FLIP_OPD);
        cellGcmSetVBlankHandler(VBLANK_OPD);
        guest::CALLS.take();
        let calls = || {
            let c = guest::CALLS.take();
            c.into_iter().map(|(o, a)| (o, a[0])).collect::<Vec<_>>()
        };

        assert_eq!(cellGcmSetFlip(0, 1), 0);
        assert_eq!(calls(), [(FLIP_OPD, 0)], "the early call");
        assert_eq!(cellGcmGetFlipStatus(), WAITING);
        assert_eq!(ffi::cellGcm_take_flip_pending(), 1);
        assert_eq!(ffi::cellGcm_take_flip_pending(), 0);
        ffi::cellGcmTickVBlank();
        ffi::cellGcmTickFlip();
        assert!(calls().is_empty(), "a tick runs no guest code");
        cellGcmSetWaitFlip();
        assert_eq!(calls(), [(VBLANK_OPD, 1), (FLIP_OPD, 1)]);
        assert_eq!(cellGcmGetFlipStatus(), DONE);
        ffi::cellGcm_request_tick();
        assert_eq!([(); 3].map(|()| cellGcmGetVBlankCount()), [2; 3]);
        pump::pump();
        assert_eq!(calls(), [(VBLANK_OPD, 2)]);

        // A buffer's id, a byte through a pointer.
        guest::w32(0x8000, 0xFFFF_FFFF);
        assert_eq!(cellGcmGetCurrentDisplayBufferId(0x8000), 0);
        assert_eq!(guest::r32(0x8000), 0x01FF_FFFF);
        assert_eq!(cellGcmGetCurrentDisplayBufferId(0), INVALID);

        // The label a flip past the stream cannot wait for.
        assert_eq!(_cellGcmSetFlipCommandWithWaitLabel(0, 1, 0x42, 7), 0);
        assert_eq!(guest::r32(cellGcmGetLabelAddress(0x42)), 7);
        assert_eq!(_cellGcmSetFlipCommandWithWaitLabel(0, 1, 256, 7), INVALID);
        assert_eq!(ffi::cellGcm_flip_request_count(), 2);
        cellGcmSetFlipStatus();
        assert_eq!(cellGcmGetFlipStatus(), DONE);
        assert_eq!(cellGcmSetPrepareFlip(0, 1), 1, "the id");
        assert_eq!(ffi::cellGcm_flip_request_count(), 3);

        // The walker's half shows it; only the title's makes it wait.
        flip_reached(1);
        assert_eq!(ffi::cellGcm_flip_request_count(), 4);
        assert_eq!(cellGcmGetFlipStatus(), DONE);

        ffi::cellGcm_request_tick();
        USER.post(9);
        cellGcmTerminate();
        calls();
        pump::pump();
        assert!(calls().is_empty() && PUMP.idle(&USER));
        assert_eq!(cellGcmGetVBlankCount(), 0);
        assert_eq!(cellGcmGetLastFlipTime(), 0);
        assert!(DISPLAYS.get(1).is_none());
        assert_eq!(HANDLERS.flip.get(false), 0);
        assert!(!FLIPS.beat(RING.markers.executed()));
        assert_eq!(cellGcmInit(0x1_0000, 0, 0), 0, "and again");
        cellGcmTerminate();
    }
}
