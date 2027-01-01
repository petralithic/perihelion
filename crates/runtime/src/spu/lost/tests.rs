//! The wait for a lost reservation. What finds a plain store ([`poll`]) needs guest memory, and is
//! tested with it in `crates/ctests` (`spu_lockline_peer`).

use std::sync::atomic::AtomicU32;

use super::*;
use crate::spu::private;

/// A context that holds a reservation and has asked to hear of its loss.
fn holder() -> Box<SpuCtx> {
    // SAFETY: a context is plain data, for which zeroes are a value; `fresh` fills it.
    unsafe {
        let mut c: Box<SpuCtx> = Box::new_zeroed().assume_init();
        private::fresh(&raw mut *c);
        c.event_mask = EVENT_LR;
        c.resv_valid.store(1, Ordering::Release);
        c
    }
}

#[test]
fn a_wait_that_nothing_ends_is_bounded() {
    let mut c = holder();
    let start = Instant::now();
    // SAFETY: this thread's context.
    unsafe { wait(&raw mut *c) };
    let waited = start.elapsed();
    assert!(waited >= Config::get().limit, "{waited:?}");
    assert_eq!(c.event_status.load(Ordering::Relaxed), 0);
    assert!(u128::from(spu_lr_waited_us()) >= Config::get().limit.as_micros());
}

#[test]
fn there_is_no_wait_without_a_reservation_or_the_event() {
    for (mask, valid) in [(0, 1), (EVENT_LR, 0)] {
        let mut c = holder();
        c.event_mask = mask;
        c.resv_valid.store(valid, Ordering::Relaxed);
        let before = spu_lr_waited_us();
        // SAFETY: this thread's context.
        unsafe { wait(&raw mut *c) };
        assert_eq!(spu_lr_waited_us(), before);
    }
}

/// More lanes than slots: those without one still sleep and wake, and no slot is left taken.
#[test]
fn slots_run_out_and_come_back() {
    let s: slots::Slots<2> = slots::Slots([const { sync::AtomicUsize::new(0) }; 2]);
    let (a, b) = (s.enter(0x100), s.enter(0x200));
    assert_eq!((a, b, s.enter(0x300)), (Some(0), Some(1), None));
    let mut seen = Vec::new();
    s.visit(|c| seen.push(c));
    assert_eq!(seen, [0x100, 0x200]);
    s.leave(0x100, 0);
    assert_eq!(s.enter(0x300), Some(0));
}

/// Nobody leaves while a visitor has it.
#[test]
fn a_visited_context_stays() {
    let s: slots::Slots<1> = slots::Slots([const { sync::AtomicUsize::new(0) }; 1]);
    let inside = AtomicU32::new(0);
    let done = AtomicU32::new(0);
    std::thread::scope(|t| {
        t.spawn(|| {
            for _ in 0..20_000 {
                let at = s.enter(0x100).unwrap();
                inside.store(1, Ordering::SeqCst);
                s.leave(0x100, at);
                inside.store(0, Ordering::SeqCst);
                // What a visitor that came too late would see.
                std::hint::black_box(&inside);
            }
            done.store(1, Ordering::SeqCst);
        });
        while done.load(Ordering::SeqCst) == 0 {
            s.visit(|c| assert_eq!(c, 0x100));
        }
    });
    assert_eq!(s.enter(0x200), Some(0));
}
