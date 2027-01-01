//! The title's thread against the walker's: the ring, references, flips, resyncs. Where the order
//! of two threads matters, a [`Shared`] stops one of them at a chosen store.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed, Ordering::SeqCst};
use std::thread;
use std::time::Duration;

use super::refs::{GAP, LEN, References};
use super::resync::{self, From, Sink};
use super::ring::{FLIP_MARKER, Markers, Ring, World, parse_size};
use super::spu_blocks::SpuBlocks;
use crate::rsx::walker::drain::{Host, Local, Regs, Settings, drain};
use crate::rsx::walker::{Word, decode};

/// Guest memory both threads see: 8 MB mapped at IO 0, from [`BASE`].
struct Shared {
    mem: Vec<AtomicU32>,
    /// Called before each store, with its address and value.
    before: Box<dyn Fn(u32, u32) + Send + Sync>,
    woken: AtomicU32,
    nap: Duration,
}

const BASE: u32 = 0x0100_0000;
const SIZE: u32 = 0x80_0000;
/// Not in IO space: contexts, control registers, the callback's descriptor.
const CTX: u32 = BASE + SIZE;
const OUT: u32 = CTX + 0x40;
const CONTROL: u32 = CTX + 0x100;
const CODE: u32 = 0x2F00;
const RING: u32 = 0x10_0000;

impl Shared {
    fn new() -> Self {
        Self {
            mem: (0..(SIZE + 0x1000) / 4)
                .map(|_| AtomicU32::new(0))
                .collect(),
            before: Box::new(|_, _| {}),
            woken: AtomicU32::new(0),
            nap: Duration::ZERO,
        }
    }

    fn put(&self) -> u32 {
        self.r32(CONTROL)
    }

    fn write(&self, io: u32, words: &[u32]) {
        for (i, &w) in (0..).zip(words) {
            self.w32(BASE + io + i * 4, w);
        }
    }
}

impl World for Shared {
    fn r32(&self, ea: u32) -> u32 {
        self.mem[((ea - BASE) / 4) as usize].load(Relaxed)
    }
    fn w32(&self, ea: u32, v: u32) {
        (self.before)(ea, v);
        self.mem[((ea - BASE) / 4) as usize].store(v, Relaxed);
    }
    fn io(&self, ea: u32) -> Option<u32> {
        ea.checked_sub(BASE).filter(|&io| io < SIZE)
    }
    fn ea(&self, io: u32) -> Option<u32> {
        (io < SIZE).then(|| BASE + io)
    }
    fn control(&self) -> u32 {
        CONTROL
    }
    fn callback(&self) -> u32 {
        CODE
    }
    fn sleep(&self, _: u32) {
        if self.nap.is_zero() {
            thread::yield_now();
        } else {
            thread::sleep(self.nap);
        }
    }
    fn wake(&self) {
        self.woken.fetch_add(1, Relaxed);
    }
}

fn set_up(w: &Shared, segment: Option<u32>) -> Ring {
    let ring = Ring::new();
    let next = Cell::new(CTX);
    let alloc = |size: u32, _| next.replace(next.get() + size);
    assert_eq!(ring.set_up(w, OUT, BASE, RING, segment, alloc), CTX);
    ring
}

fn context(w: &Shared) -> [u32; 4] {
    [0, 4, 8, 12].map(|n| w.r32(CTX + n))
}

#[test]
fn a_context_leaves_the_last_word_for_the_jump_back() {
    let w = Shared::new();
    let ring = set_up(&w, None);
    let [begin, end, current, callback] = context(&w);
    assert_eq!((begin, end, current), (BASE, BASE + RING - 4, BASE));
    assert_eq!(w.r32(callback), CODE);
    assert_eq!(w.r32(OUT), CTX);
    assert!(ring.is_up());
    let ring = set_up(&w, Some(0x8000));
    assert_eq!(context(&w)[1], BASE + 0x8000 - 4);
    assert_eq!(ring.end.load(Relaxed), BASE + RING);
    // Neither a size that is no multiple of 4 KB nor one the ring does not hold twice.
    for bad in [0x8010, 0x800, RING] {
        assert_eq!(set_up(&w, Some(bad)).segment.load(Relaxed), 0);
    }
    assert_eq!(parse_size("0x8000"), Some(0x8000));
    assert_eq!(parse_size("32768"), Some(0x8000));
}

/// The walker's part of a recycle: takes the JUMP at `put`'s old place.
fn take_jump(w: &Shared, r: &Regs) {
    let Word::Jump(to) = decode(w.r32(BASE + r.getoff.get())) else {
        panic!("no JUMP at 0x{:X}", r.getoff.get());
    };
    r.getoff.set(to);
    r.back_jumps.fetch_add(1, SeqCst);
}

/// The JUMP is in memory before `put` lets the walker reach it, and the title gets the ring back
/// only once the walker has taken it.
#[test]
fn a_full_ring_goes_back_once_the_walker_has_taken_the_jump() {
    let (r, waited) = (Regs::new(), AtomicBool::new(false));
    let mut w = Shared::new();
    let ring = set_up(&w, None);
    let full = BASE + RING - 4;
    w.w32(CTX + 8, full);
    w.w32(CONTROL, RING - 4);
    r.getoff.set(RING - 4);
    w.nap = Duration::from_millis(1);
    thread::scope(|s| {
        s.spawn(|| {
            ring.recycle(&w, &r, CTX);
            assert!(
                waited.load(SeqCst),
                "handed back before the walker was there"
            );
            assert_eq!(w.r32(CTX + 8), BASE);
        });
        while w.put() != 0 {
            thread::yield_now();
        }
        thread::sleep(Duration::from_millis(20));
        assert_eq!(w.r32(CTX + 8), full, "still the title's place");
        waited.store(true, SeqCst);
        take_jump(&w, &r);
    });
    assert_eq!(ring.waiting.load(Relaxed), 0);
}

/// A title that fills the ring while the walker still stands at its start: `put` at the start again
/// looked like nothing to read, so the title waited 2 s for a JUMP the walker never came to, and then
/// wrote over the lap.
#[test]
fn a_lap_written_while_the_walker_stands_at_the_start_is_read() {
    let r = Regs::new();
    let mut w = Shared::new();
    let ring = set_up(&w, None);
    let full = BASE + RING - 4;
    w.w32(CTX + 8, full);
    w.w32(CONTROL, 0x4_0000);
    w.nap = Duration::from_millis(1);
    thread::scope(|s| {
        s.spawn(|| ring.recycle(&w, &r, CTX));
        while ring.waiting.load(SeqCst) == 0 {
            thread::yield_now();
        }
        thread::sleep(Duration::from_millis(20));
        assert_eq!(w.put(), RING - 4, "the walker has the lap to read");
        r.getoff.set(RING - 4);
        while w.put() != 0 {
            thread::yield_now();
        }
        take_jump(&w, &r);
    });
    assert_eq!(w.r32(CTX + 8), BASE);
}

/// Between the store of `put` and the wait the walker could take the ring for one whose title does
/// not recycle, and put `get` at its start: the tail was never read. The mark came after `put`.
#[test]
fn the_walker_never_recycles_a_ring_its_title_is_recycling() {
    let mut w = Shared::new();
    let r = Regs::new();
    let ring: &'static Ring = Box::leak(Box::new(set_up(&w, None)));
    // Past `end`: the title has overrun, which makes the walker act at once.
    w.w32(CTX + 8, BASE + RING);
    w.w32(CONTROL, 0x4_0000);
    r.getoff.set(0x3_0000);
    let seen = &*Box::leak(Box::new(AtomicU32::new(u32::MAX)));
    w.before = Box::new(move |ea, _| {
        if ea == CONTROL {
            seen.store(ring.waiting.load(SeqCst), SeqCst);
        }
    });
    thread::scope(|s| {
        s.spawn(|| ring.recycle(&w, &r, CTX));
        while w.put() != 0 {
            thread::yield_now();
        }
        assert_eq!(seen.load(SeqCst), 1, "put moves with the mark already up");
        let mut overran = true;
        assert_eq!(ring.recycle_for(&w, &r, &mut overran, 0, false), 0);
        assert_eq!(
            r.getoff.get(),
            0x3_0000,
            "the walker still has the tail to read"
        );
        r.back_jumps.fetch_add(1, SeqCst);
    });
}

/// A second title thread's wait ended the first one's mark.
#[test]
fn two_recycling_threads_are_both_waited_for() {
    let mut w = Shared::new();
    w.nap = Duration::from_millis(1);
    let r = Regs::new();
    let ring = set_up(&w, None);
    let other = CTX + 0x80;
    for (at, v) in [
        (0, BASE + 0x20_0000),
        (4, BASE + 0x30_0000),
        (8, BASE + 0x20_1000),
    ] {
        w.w32(other + at, v);
    }
    w.w32(CTX + 8, BASE + 0x1000);
    thread::scope(|s| {
        let a = s.spawn(|| ring.recycle(&w, &r, CTX));
        while ring.waiting.load(SeqCst) != 1 {
            thread::yield_now();
        }
        let b = s.spawn(|| ring.recycle(&w, &r, other));
        while ring.waiting.load(SeqCst) != 2 {
            thread::yield_now();
        }
        r.back_jumps.fetch_add(1, SeqCst);
        while !(a.is_finished() || b.is_finished()) {
            thread::yield_now();
        }
        r.back_jumps.fetch_add(1, SeqCst);
    });
    assert_eq!(ring.waiting.load(Relaxed), 0);
}

#[test]
fn a_walker_that_has_stopped_does_not_hold_the_title_for_good() {
    let w = Shared::new();
    let (ring, r) = (set_up(&w, None), Regs::new());
    w.w32(CTX + 8, BASE + 0x1000);
    ring.recycle(&w, &r, CTX);
    assert_eq!(w.r32(CTX + 8), BASE);
}

/// Only when its title has written past the end, and never over what has not been read.
#[test]
fn the_walker_recycles_for_a_title_that_does_not() {
    let w = Shared::new();
    let (ring, r) = (set_up(&w, None), Regs::new());
    let mut overran = false;
    let mut go = |current: u32, get: u32, put: u32, at_flip| {
        w.w32(CTX + 8, BASE + current);
        r.getoff.set(get);
        let put = ring.recycle_for(&w, &r, &mut overran, put, at_flip);
        (put, r.getoff.get(), w.r32(CTX + 8) - BASE)
    };
    let end = RING - 4;
    let near = (end - 8, 0x8_0000);
    assert_eq!(
        go(near.0, near.1, near.1, false).0,
        near.1,
        "not seen to overrun"
    );
    assert_eq!(
        go(end, near.1, near.1, false).0,
        near.1,
        "full is not overrun"
    );
    assert_eq!(go(end + 8, 0x10, 0x8_0000, true), (0, 0, 0));
    assert_eq!(w.r32(BASE + end), 0x2000_0000, "the JUMP has its slot");
    assert_eq!(r.back_jumps.load(Relaxed), 1);
    assert_eq!(
        go(near.0, 0x1_0000, 0x8_0000, false).0,
        0x8_0000,
        "too near the start"
    );
    assert_eq!(
        go(near.0, 0x8_0000, 0x9_0000, true).0,
        0x9_0000,
        "a flip with more behind it"
    );
    // In a list the title CALLs, past the ring: its place there says nothing about the start.
    assert_eq!(go(near.0, RING + 0x8_0000, 0x9_0000, false).0, 0x9_0000);
    assert_eq!(go(near.0, 0x8_0000, 0x9_0000, false), (0, 0, 0));
}

#[test]
fn segments_follow_one_another_and_wait_a_lap_behind() {
    const SEG: u32 = 0x8000;
    let mut w = Shared::new();
    w.nap = Duration::from_millis(1);
    let r = Regs::new();
    let ring = set_up(&w, Some(SEG));
    r.getoff.set(0x10);
    w.w32(CTX + 8, BASE + SEG - 4);
    ring.recycle(&w, &r, CTX);
    assert_eq!(
        context(&w)[..3],
        [BASE + SEG, BASE + 2 * SEG - 4, BASE + SEG]
    );
    assert_eq!(decode(w.r32(BASE + SEG - 4)), Word::Jump(SEG));
    assert_eq!((w.put(), w.woken.load(Relaxed)), (SEG - 4, 1));
    // The last one goes back to the first, where the walker still is.
    w.w32(CTX + 4, BASE + RING - 4);
    w.w32(CTX + 8, BASE + RING - 4);
    thread::scope(|s| {
        let t = s.spawn(|| ring.recycle(&w, &r, CTX));
        thread::sleep(Duration::from_millis(20));
        assert!(!t.is_finished());
        r.getoff.set(SEG);
    });
    assert_eq!(context(&w)[0], BASE);
}

#[test]
fn a_wrapped_ring_is_the_longest_way_behind() {
    let w = Shared::new();
    let ring = set_up(&w, None);
    assert_eq!(ring.backlog(&w, 0x500, 0x100), 0x400);
    assert_eq!(
        ring.backlog(&w, 0x100, 0xF_0000),
        RING - 4 - 0xF_0000 + 0x100
    );
    assert_eq!(ring.backlog(&w, 0x100, RING + 0x100), 0, "not in the ring");
}

/// `test_gcm_flip_wrap.c`: near the end a flip wraps the runtime's ring and no other.
#[test]
fn a_flip_wraps_only_the_runtimes_own_ring() {
    let w = Shared::new();
    let (ring, r) = (set_up(&w, None), Regs::new());
    let at = BASE + RING - 0x2_0000;
    let flip = |get| {
        w.w32(CTX + 8, at);
        r.getoff.set(get);
        assert!(ring.queue_flip(&w, &r, CTX, 1));
        assert_eq!(w.r32(at), FLIP_MARKER | 1);
        w.r32(CTX + 8)
    };
    assert_eq!(flip(0x2_8000), BASE);
    assert_eq!(decode(w.r32(at + 4)), Word::Jump(0));
    assert_eq!(flip(0x2_8000), at + 4, "the walker has not taken that yet");
    r.back_jumps.fetch_add(1, Relaxed);
    assert_eq!(flip(0x1_0000), at + 4, "the walker is at the start");
    w.w32(context(&w)[3], 0x0001_2340);
    assert_eq!(flip(0x2_8000), at + 4, "the title's own callback");
    w.w32(CTX + 8, BASE + RING - 0x800);
    assert!(!ring.queue_flip(&w, &r, CTX, 1), "the title's reserve");
    assert_eq!(ring.markers.queued.load(Relaxed), 4);
}

/// A flip had ended the ring and the walker had not come to that JUMP when the ring was full
/// again. `put` went to the start, where the JUMP led the walker: it stopped there, and a whole
/// ring of commands was never read.
#[test]
fn a_ring_full_again_before_the_walker_wrapped_loses_nothing() {
    let mut w = Shared::new();
    w.nap = Duration::from_millis(1);
    let (ring, r) = (set_up(&w, None), Regs::new());
    let at = RING - 0x2_0000;
    w.w32(CTX + 8, BASE + at);
    r.getoff.set(0x3_0000);
    assert!(ring.queue_flip(&w, &r, CTX, 0));
    assert_eq!(w.r32(CTX + 8), BASE);
    w.w32(CTX + 8, BASE + RING - 4);
    thread::scope(|s| {
        let t = s.spawn(|| ring.recycle(&w, &r, CTX));
        while w.put() == 0 {
            thread::yield_now();
        }
        assert_eq!(
            w.put(),
            RING - 4,
            "the walker is sent through the whole ring"
        );
        thread::sleep(Duration::from_millis(20));
        r.getoff.set(at + 4);
        take_jump(&w, &r);
        while w.put() != 0 {
            thread::yield_now();
        }
        assert!(!t.is_finished());
        r.getoff.set(RING - 4);
        take_jump(&w, &r);
    });
    assert_eq!(w.r32(CTX + 8), BASE);
}

#[test]
fn a_flip_after_a_label_waits_for_it_in_the_stream() {
    let w = Shared::new();
    let (ring, r) = (set_up(&w, None), Regs::new());
    assert!(ring.queue_flip_after(&w, &r, CTX, 2, (0x30, 7)));
    let words: Vec<u32> = (0..5).map(|i| w.r32(BASE + i * 4)).collect();
    assert_eq!(words, [0x4_0064, 0x30, 0x4_0068, 7, FLIP_MARKER | 2]);
    assert_eq!(w.r32(CTX + 8), BASE + 20);
}

/// The marker was counted after it was written. A walker already waiting there read it, found no
/// flip outstanding and did not count it, and every flip after that was a flip late: at the last
/// one the title waited for good.
#[test]
fn a_flip_is_counted_before_the_walker_can_read_it() {
    let mut w = Shared::new();
    let r = Regs::new();
    let ring: &'static Ring = Box::leak(Box::new(set_up(&w, None)));
    let missed = &*Box::leak(Box::new(AtomicU32::new(0)));
    w.before = Box::new(move |_, v| {
        // The walker comes by as the marker lands.
        if v & 0xFFFF_FF00 == FLIP_MARKER && !ring.markers.reach() {
            missed.fetch_add(1, Relaxed);
        }
    });
    for _ in 0..3 {
        assert!(ring.queue_flip(&w, &r, CTX, 0));
    }
    assert_eq!(missed.load(Relaxed), 0);
    assert_eq!(ring.markers.reached.load(Relaxed), 3);
}

/// Two threads at full speed: every marker the walker reads was counted.
#[test]
fn flips_and_the_walker_agree_at_full_speed() {
    const N: u32 = 200_000;
    let w = Shared::new();
    let (ring, r) = (set_up(&w, None), Regs::new());
    thread::scope(|s| {
        s.spawn(|| {
            for i in 0..N {
                let at = i % 1024;
                w.w32(CTX + 8, BASE + at * 4);
                assert!(ring.queue_flip(&w, &r, CTX, 0));
                while w.r32(BASE + at * 4) != 0 {
                    std::hint::spin_loop();
                }
            }
        });
        for i in 0..N {
            let at = BASE + i % 1024 * 4;
            while w.r32(at) == 0 {
                std::hint::spin_loop();
            }
            assert!(ring.markers.reach(), "flip {i} was not counted yet");
            w.w32(at, 0);
        }
    });
}

#[test]
fn a_user_command_goes_into_the_command_stream() {
    let w = Shared::new();
    let (ring, r) = (set_up(&w, None), Regs::new());
    let no = |_| panic!("there is room");
    assert!(ring.write_method(&w, &r, CTX, (0xEB00, 0x55), no));
    assert_eq!(w.r32(CTX + 8), BASE + 8);
    let Word::Methods {
        method,
        count,
        subch,
        incrementing,
    } = decode(w.r32(BASE))
    else {
        panic!()
    };
    assert_eq!(
        (subch << 13 | method, count, incrementing),
        (0xEB00, 1, true)
    );
    assert_eq!(w.r32(BASE + 4), 0x55);
    // A full buffer of the title's own: its callback makes room, or nothing is written.
    w.w32(context(&w)[3], 0x1234);
    let full = BASE + RING - 8;
    w.w32(CTX + 8, full);
    assert!(!ring.write_method(&w, &r, CTX, (0xEB00, 1), |_| {}));
    assert_eq!((w.r32(full), w.r32(CTX + 8)), (0, full));
    let room = |_| w.w32(CTX + 8, BASE + 0x100);
    assert!(ring.write_method(&w, &r, CTX, (0xEB00, 1), room));
    assert_eq!(w.r32(BASE + 0x104), 1);
}

#[test]
fn every_reference_stays_for_a_poll_to_see() {
    let refs = References::new();
    let register = Cell::new(0);
    for v in 1..=3 {
        refs.push(v);
    }
    let poll = |now| refs.poll(|| now, |v| register.set(v));
    assert!(!poll(GAP));
    assert_eq!(register.get(), 1);
    poll(GAP + GAP / 2);
    assert_eq!(register.get(), 1, "its time is not up");
    poll(2 * GAP);
    assert_eq!(register.get(), 2);
    assert!(poll(3 * GAP), "that was the last");
    assert_eq!(register.get(), 3);
}

/// The walker's own publication did not start the clock. The next poll replaced it at once, and a
/// thread waiting for just that value never saw it.
#[test]
fn a_reference_the_walker_published_stays_for_a_poll_too() {
    let refs = References::new();
    let register = Cell::new(0);
    refs.push(1);
    refs.push(2);
    let t = 10 * GAP;
    refs.publish(|| t, |v| register.set(v));
    refs.poll(|| t + 1, |v| register.set(v));
    assert_eq!(register.get(), 1);
    refs.poll(|| t + GAP, |v| register.set(v));
    assert_eq!(register.get(), 2);
}

/// A full queue drops its oldest value. That moved the head without the lock, and a poll at the
/// same moment moved it back: a value came twice, or the queue held one too many and a new value
/// overwrote one still to come.
#[test]
fn references_come_in_order_while_the_queue_overflows() {
    const N: u32 = 300_000;
    let refs = Box::new(References::new());
    let done = AtomicBool::new(false);
    let last = AtomicU32::new(0);
    let store = |v: u32| {
        // Under the queue's lock, so load and store are one step.
        assert!(v > last.load(Relaxed), "{v} after {}", last.load(Relaxed));
        last.store(v, Relaxed);
    };
    let clock = AtomicU32::new(1);
    let now = || u64::from(clock.fetch_add(1, Relaxed)) * GAP;
    thread::scope(|s| {
        s.spawn(|| {
            for v in 1..=N {
                refs.push(v);
            }
            done.store(true, SeqCst);
        });
        for _ in 0..2 {
            s.spawn(|| {
                while !(done.load(SeqCst) && refs.poll(now, store)) {
                    std::hint::spin_loop();
                }
            });
        }
    });
    assert_eq!(last.load(Relaxed), N);
    assert!(refs.tail.load(Relaxed) - refs.head.load(Relaxed) <= LEN);
}

#[test]
fn an_spus_command_buffer_is_found_by_where_it_ends() {
    let b = SpuBlocks::new();
    assert_eq!(b.ending_at(0x1000), None);
    b.note(0x1000, 0x100);
    b.note(0x1100, 0x80);
    b.note(0x4000, 0x200);
    assert_eq!(
        b.ending_at(0x1188),
        Some(0x1000),
        "two transfers, one block"
    );
    assert_eq!(b.ending_at(0x4200), Some(0x4000));
    assert_eq!(b.ending_at(0x4241), None, "too far back");
    assert_eq!(b.ending_at(0x4100), None, "put is inside it");
    // Two that end together: the one written last, wherever in the list it is.
    for k in 0..12 {
        b.note(0x10_0000 + k * 0x1000, 0x10);
    }
    b.note(0x4100, 0x100);
    b.note(0x9000, 0x10);
    assert_eq!(b.ending_at(0x4200), Some(0x4100));
    b.reset();
    assert_eq!(b.ending_at(0x4200), None);
}

/// Several SPUs store at once while the walker looks: a block's start and end are from one
/// transfer. They were two words.
#[test]
fn no_block_is_half_of_two() {
    let b = SpuBlocks::new();
    let done = AtomicBool::new(false);
    thread::scope(|s| {
        let writers: Vec<_> = (0..3u32)
            .map(|t| {
                let b = &b;
                s.spawn(move || {
                    for k in 0..200_000 {
                        // All end at a multiple of 0x10000, each with a start only it uses.
                        let end = (1 + (k + t) % 4) * 0x1_0000;
                        b.note(end - 0x1000 * (end >> 16), 0x1000 * (end >> 16));
                    }
                })
            })
            .collect();
        s.spawn(|| {
            while !done.load(Relaxed) {
                for end in (1..=4).map(|n| n * 0x1_0000) {
                    if let Some(start) = b.ending_at(end) {
                        assert_eq!(start, end - 0x1000 * (end >> 16));
                    }
                }
            }
        });
        for t in writers {
            t.join().unwrap();
        }
        done.store(true, Relaxed);
    });
}

#[derive(Default)]
struct Out {
    references: Vec<u32>,
    offset: u32,
    released: Vec<(u32, u32)>,
    methods: Vec<(u32, u32)>,
}

impl Sink for Out {
    fn reference(&mut self, value: u32) {
        self.references.push(value);
    }
    fn semaphore_offset(&mut self, offset: u32) {
        self.offset = offset;
    }
    fn release(&mut self, value: u32) {
        self.released.push((self.offset, value));
    }
    fn method(&mut self, method: u32, data: u32) {
        self.methods.push((method, data));
    }
}

fn sweep(w: &Shared, get: u32, land: u32, block: Option<u32>) -> (Out, Markers) {
    let (mut out, m) = (Out::default(), Markers::new());
    m.queued.store(5, Relaxed);
    let last_ring = 0x100;
    resync::sweep(w, &mut out, &m, From { get, last_ring }, land, block);
    (out, m)
}

/// `test_gcm_resync_labels.c`: a park, a NOP, releases of both kinds, a JUMP over data; and the
/// references and flips.
#[test]
fn a_resync_carries_out_what_a_title_waits_for() {
    let w = Shared::new();
    let stream = [
        0x2000_0000,
        0,
        0x4_0064,
        0x30,
        0x4_006C,
        0xC0_FFEE,
        0x2000_0000 | 36,
        0xDEAD_BEEF,
        0xFFFF_FFFF,
        0x8_1D6C,
        0x40,
        0x133,
        FLIP_MARKER,
        0x4_0050,
        9,
    ];
    w.write(0, &stream);
    let (out, m) = sweep(&w, 0, 60, None);
    assert_eq!(out.released, [(0x30, 0xC0_FFEE)]);
    assert_eq!(out.methods, [(0x1D6C, 0x40), (0x1D70, 0x133)]);
    assert_eq!(out.references, [9]);
    assert_eq!(m.reached.load(Relaxed), 1);
}

/// A CALL was read as the header of a packet, up to 2,047 words long, and the releases in those
/// were lost.
#[test]
fn a_resync_goes_on_after_a_call() {
    let w = Shared::new();
    w.write(0, &[0x3F_0002, 0x4_0064, 0x20, 0x4_006C, 5, 0, 0, 0]);
    assert_eq!(sweep(&w, 0, 32, None).0.released, [(0x20, 5)]);
}

/// `test_gcm_resync_excursion.c`: the walker left the ring for data megabytes below. Only the head
/// of `put`'s block was skipped; the old frames in between hold references long passed.
#[test]
fn a_resync_from_outside_the_ring_looks_at_puts_block_only() {
    let w = Shared::new();
    for io in (0x1_0000..0x60_0000).step_by(0x1000) {
        w.write(io, &[0x4_0050, 0xBAD]);
    }
    let block = 0x60_0000;
    w.write(block, &[0x4_0050, 7, 0x4_0064, 0x10, 0x4_006C, 1]);
    let (out, _) = sweep(&w, 0x3_C780, block + 24, Some(block));
    assert_eq!((out.references, out.released), (vec![7], vec![(0x10, 1)]));
    // In the ring, all of it was.
    let (out, _) = sweep(&w, block - 0x2000, block + 24, Some(block));
    assert_eq!(out.references, [0xBAD, 0xBAD, 7]);
}

/// A `put` far outside IO space: the sweep looked at every word up to it, a billion of them.
#[test]
fn a_resync_to_a_put_nowhere_near_is_quick() {
    let w = Shared::new();
    let t0 = std::time::Instant::now();
    sweep(&w, 0, 0xFFFF_FFFC, None);
    // A billion take over ten seconds here; a busy computer has made the few it looks at take half of one.
    assert!(t0.elapsed() < Duration::from_secs(4));
}

/// The walker's loop on [`Shared`], with a title's thread on the other side.
struct Walker<'a> {
    w: &'a Shared,
    r: &'a Regs,
    ring: &'a Ring,
    seen: RefCell<Vec<u32>>,
    overran: bool,
}

static TABLE: [std::sync::atomic::AtomicU16; 65536] = {
    let mut t = [const { std::sync::atomic::AtomicU16::new(0xFFFF) }; 65536];
    let mut i = 0;
    while i < 8 {
        t[i] = std::sync::atomic::AtomicU16::new((BASE >> 20) as u16 + i as u16);
        i += 1;
    }
    t
};

impl Host for Walker<'_> {
    fn begin(&mut self) -> Option<crate::rsx::walker::drain::Env> {
        Some(crate::rsx::walker::drain::Env {
            ea_table: &TABLE,
            control: CONTROL,
            labels: CTX + 0x200,
            legacy_live: false,
            engine: true,
            run_ok: false,
            fast_ok: true,
            get_eq_put: false,
        })
    }
    fn read32(&mut self, ea: u32) -> u32 {
        self.w.r32(ea)
    }
    fn write32(&mut self, ea: u32, v: u32) {
        self.w.w32(ea, v);
    }
    fn plain_span(&mut self, _: u32, _: u32) -> *const u8 {
        std::ptr::null()
    }
    fn ms_now(&mut self) -> u64 {
        0
    }
    fn ww_poll(&mut self) {}
    fn ww_poll_heap(&mut self) {}
    fn cf_push(&mut self, _: u8, _: u32, _: u32, _: u32) {}
    fn jump_taken(&mut self, _: u32) {}
    fn plain_run(
        &mut self,
        _: &[u8],
        _: u32,
        _: u32,
        _: &crate::rsx::fifo::Trace,
    ) -> Option<crate::rsx::fifo::Run> {
        None
    }
    fn stats_add(&mut self, _: u32, _: u32, _: u32) {}
    fn flip(&mut self, _: u32, _: u32) -> bool {
        assert!(self.ring.markers.reach());
        false
    }
    fn flips_written_off(&mut self) {
        panic!("get left IO space");
    }
    fn bad_branch(&mut self, _: &str, _: u32, w: u32) {
        panic!("read 0x{w:08X} as a branch");
    }
    fn dump_around(&mut self, _: u32) {}
    fn resync(&mut self, why: &str, _: u32) {
        panic!("resync: {why}");
    }
    fn park_grace_ms(&mut self) -> u64 {
        50
    }
    fn report_hold(&mut self) -> bool {
        false
    }
    fn ft_now(&mut self) -> u64 {
        0
    }
    fn ft_sema(&mut self, _: u32, _: u32, _: u64, _: u64) {}
    fn method_3d(&mut self, _: u32, v: u32, _: bool, _: u32) {
        self.seen.borrow_mut().push(v);
    }
    fn vp_run(&mut self, _: u32, _: u32, _: u32) -> bool {
        false
    }
    fn engine_methods(&mut self, _: u32, _: &[u8], _: u32, _: bool) {}
    fn engine_method(&mut self, _: u32, v: u32) {
        self.seen.borrow_mut().push(v);
    }
    fn method_2d(&mut self, _: u32, _: u32, _: u32) {}
    fn subch1_object(&mut self, _: u32) {}
    fn nv0039(&mut self, _: u32, _: u32) -> bool {
        false
    }
    fn user_command(&mut self, _: u32) {}
    fn queue_user_command(&mut self, _: u32) {}
    fn set_flip_command(&mut self, _: u32) {}
    fn recycle(&mut self, put: u32, at_flip: bool) -> u32 {
        self.ring
            .recycle_for(self.w, self.r, &mut self.overran, put, at_flip)
    }
    fn publish_ref(&mut self) {}
}

/// A title writes numbered commands round and round, flips and moves `put` at odd places, while
/// the walker drains: it must read every command once, in order, on a ring and on one in segments.
#[test]
fn the_walker_reads_every_command_once_through_many_laps() {
    const N: u32 = 1_500_000;
    for (segment, flips) in [(None, false), (None, true), (Some(0x8000), true)] {
        let mut w = Shared::new();
        // A real millisecond, so that a title gives up on a walker the host has not run for 2 s, as
        // in a game, and not for 0.1.
        w.nap = Duration::from_millis(1);
        let r = Regs::new();
        let ring = set_up(&w, segment);
        let done = AtomicBool::new(false);
        thread::scope(|s| {
            s.spawn(|| {
                let mut rng = 0x9E37_79B9_u32;
                for n in 1..=N {
                    // What gcmReserve does.
                    if w.r32(CTX + 8) + 8 > w.r32(CTX + 4) {
                        ring.recycle(&w, &r, CTX);
                    }
                    let at = w.r32(CTX + 8);
                    w.w32(at, 0x4_0100);
                    w.w32(at + 4, n);
                    w.w32(CTX + 8, at + 8);
                    rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    if flips && rng >> 24 == 0 && ring.queue_flip(&w, &r, CTX, 0) {
                        // cellGcmSetWaitFlip. Nothing else keeps a title that flips behind.
                        super::kick::before_put();
                        w.w32(CONTROL, w.r32(CTX + 8) - BASE);
                        while ring.markers.reached.load(SeqCst) != ring.markers.queued.load(SeqCst)
                        {
                            thread::yield_now();
                        }
                    }
                    if rng >> 22 & 63 == 1 || n == N {
                        super::kick::before_put();
                        w.w32(CONTROL, w.r32(CTX + 8) - BASE);
                    }
                }
                done.store(true, SeqCst);
            });
            let mut l = Local::new();
            let mut h = Walker {
                w: &w,
                r: &r,
                ring: &ring,
                seen: RefCell::default(),
                overran: false,
            };
            let mut next = 1;
            let settings = Settings::default();
            loop {
                let last = done.load(SeqCst);
                drain(&r, &mut l, &settings, &mut h);
                for v in h.seen.get_mut().drain(..) {
                    assert_eq!(v, next, "segment {segment:?}");
                    next += 1;
                }
                if last && r.getoff.get() == w.put() {
                    break;
                }
            }
            assert_eq!(next, N + 1);
        });
        let m = &ring.markers;
        assert_eq!(m.reached.load(Relaxed), m.queued.load(Relaxed));
    }
}
