//! The channels as an SPU program sees them.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_int;
use std::sync::atomic::AtomicU32;

use super::*;
use crate::spu::private;
use crate::spu::run::spu_run_with_halt;

/// A context at a fixed address, which two threads share as they do in the runtime.
struct Spu1(*mut SpuCtx);

// SAFETY: the tests touch it from other threads only as a peer may: its mailboxes and its events.
unsafe impl Sync for Spu1 {}

impl Spu1 {
    const LAYOUT: Layout = Layout::new::<SpuCtx>();

    fn new() -> Self {
        // SAFETY: a context's size; `fresh` fills it.
        unsafe {
            let p = alloc_zeroed(Self::LAYOUT).cast();
            private::fresh(p);
            Self(p)
        }
    }

    fn write(&self, channel: u32, v: u32) {
        // SAFETY: the owner's thread, on a live context.
        unsafe { spu_wrch(self.0, channel, Quad::preferred(v)) }
    }

    fn read(&self, channel: u32) -> u32 {
        // SAFETY: as in `write`.
        unsafe { spu_rdch(self.0, channel) }.0[0]
    }

    fn count(&self, channel: u32) -> u32 {
        // SAFETY: as in `write`.
        unsafe { spu_rchcnt(self.0, channel) }
    }

    fn raise(&self, events: u32) {
        // SAFETY: a live context; the field is atomic.
        unsafe { &(*self.0).event_status }.fetch_or(events, Ordering::SeqCst);
    }

    fn run(&self, entry: unsafe extern "C-unwind" fn(*mut SpuCtx)) -> c_int {
        // SAFETY: as in `write`.
        unsafe { spu_run_with_halt(entry, self.0) }
    }

    /// What a peer does to post a word.
    fn post(&self, v: u32) {
        // SAFETY: a live context; the channel has its own lock.
        unsafe { Channel::push(&raw mut (*self.0).ch_in_mbox, v, Channel::ROOM) };
        wait::wake(self.0.addr());
    }
}

impl Drop for Spu1 {
    fn drop(&mut self) {
        // SAFETY: from `new`, and no thread has it any more.
        unsafe {
            coherency::spu_coh_unregister(self.0.cast());
            dealloc(self.0.cast(), Self::LAYOUT);
        }
    }
}

/// `rounds`, each from a wake to its answer, are of reads that sleep in most of them. If the wakes were
/// lost, those rounds would last until the read looks again; a busy machine makes only some that long.
fn were_woken(mut rounds: Vec<Duration>) {
    rounds.sort_unstable();
    let usual = rounds[rounds.len() * 2 / 5];
    assert!(usual < LOOK_AGAIN / 2, "{usual:?}");
}

/// Every word arrives, in order, by its own wake. Without it a word waits for the 10 ms re-look.
#[test]
fn a_word_wakes_the_read_that_sleeps_for_it() {
    const N: u32 = 2000;
    block_on_empty();
    let (spu, taken) = (Spu1::new(), AtomicU32::new(0));
    let mut rounds = Vec::new();
    std::thread::scope(|s| {
        s.spawn(|| {
            for i in 0..N {
                assert_eq!(spu.read(ch::RD_IN_MBOX), 0xC0DE_0000 + i);
                taken.store(i + 1, Ordering::SeqCst);
            }
        });
        for i in 0..N {
            for _ in 0..i * 7 % 300 {
                std::hint::spin_loop(); // lands at another point of the read each time
            }
            let posted = Instant::now();
            spu.post(0xC0DE_0000 + i);
            while taken.load(Ordering::SeqCst) != i + 1 {
                std::thread::yield_now();
            }
            rounds.push(posted.elapsed());
        }
    });
    were_woken(rounds);
}

#[test]
fn the_event_status_is_what_is_pending_and_enabled() {
    let spu = Spu1::new();
    spu.write(ch::WR_EVENT_MASK, 0x2);
    spu.raise(0x2 | 0x10);
    assert_eq!(spu.read(ch::RD_EVENT_STAT), 0x2);
    spu.write(ch::WR_EVENT_MASK, 0x2 | 0x10);
    assert_eq!(spu.read(ch::RD_EVENT_STAT), 0x12);
    spu.write(ch::WR_EVENT_ACK, 0x10);
    assert_eq!(spu.read(ch::RD_EVENT_STAT), 0x2);
    // Only an event that isn't enabled is pending.
    spu.write(ch::WR_EVENT_MASK, 0x4);
    assert_eq!(spu.count(ch::RD_EVENT_STAT), 0);
    spu.write(ch::WR_EVENT_MASK, 0);
    assert_eq!(spu.read(ch::RD_EVENT_STAT), 0);
}

/// The list stalled again while its handler resumed it: the acknowledgement is of the first stall.
#[test]
fn a_stall_that_is_still_there_outlives_its_acknowledgement() {
    let spu = Spu1::new();
    spu.raise(EVENT_SN | 0x10);
    // SAFETY: this thread's context.
    unsafe { (*spu.0).parked.stat = 1 << 4 };
    spu.write(ch::WR_EVENT_ACK, EVENT_SN | 0x10);
    spu.write(ch::WR_EVENT_MASK, !0);
    assert_eq!(spu.read(ch::RD_EVENT_STAT), EVENT_SN);
}

#[test]
fn srr0_is_a_word_address_in_local_store() {
    let spu = Spu1::new();
    for (written, read) in [
        (0x1234_5678, 0x1234_5678 & 0x3_FFFC),
        (!0, 0x3_FFFC),
        (0x2040, 0x2040),
    ] {
        spu.write(ch::WR_SRR0, written);
        assert_eq!(spu.read(ch::RD_SRR0), read);
    }
}

#[test]
fn the_decrementer_counts_down_at_the_timebase() {
    let spu = Spu1::new();
    spu.write(ch::WR_DEC, 0x8000_0000);
    let mut last = spu.read(ch::RD_DEC);
    assert!(last <= 0x8000_0000);
    let mut step = u32::MAX;
    for _ in 0..2_000_000 {
        let now = spu.read(ch::RD_DEC);
        assert!(now <= last, "counted up from {last:#X} to {now:#X}");
        if now != last {
            step = step.min(last - now);
        }
        last = now;
        if step < 40 {
            break;
        }
    }
    assert!(step < 40, "the smallest step is {step} ticks");

    // The clock is read outside the two counter reads, so a pause anywhere is in it too.
    let start = Instant::now();
    let from = spu.read(ch::RD_DEC);
    std::thread::sleep(Duration::from_millis(50));
    let ticks = f64::from(from - spu.read(ch::RD_DEC));
    let most = start.elapsed().as_secs_f64();
    let hz = DECREMENTER_HZ as f64;
    assert!(
        ticks >= hz * 0.049 && ticks <= hz * (most + 0.001),
        "{ticks}"
    );
}

/// `ns * 79.8 MHz` leaves 64 bits after 231 s.
#[test]
fn the_decrementer_goes_on_after_minutes() {
    for s in [1, 230, 231, 232, 3600, 1_000_000] {
        let exact = u128::from(s * 1_000_000_000 + 500_000_000_u64) * u128::from(DECREMENTER_HZ);
        assert_eq!(
            decrementer_ticks(s * 1_000_000_000 + 500_000_000),
            (exact / 1_000_000_000) as u32
        );
    }
}

/// The guest is told of one word's room, though the queue has more.
#[test]
fn a_mailbox_counts_one_free_place() {
    let spu = Spu1::new();
    for channel in [ch::WR_OUT_MBOX, ch::WR_OUT_INTR_MBOX] {
        assert_eq!(spu.count(channel), 1);
        spu.write(channel, 1);
        assert_eq!(spu.count(channel), 0);
        spu.write(channel, 2);
        assert_eq!(spu.count(channel), 0);
    }
    spu.post(1);
    spu.post(2);
    assert_eq!(spu.count(ch::RD_IN_MBOX), 2);
}

/// A raw SPU, whose local store is elsewhere, waits with a second word until the first is read.
#[test]
fn a_raw_spu_waits_for_its_outbound_mailbox() {
    let spu = Spu1::new();
    let mut window = vec![0_u8; LS_SIZE];
    // SAFETY: this thread's context, and the store outlives it.
    unsafe { (*spu.0).ls = window.as_mut_ptr() };
    // SAFETY: a live context; the channel has its own lock.
    let out = || unsafe { &raw mut (*spu.0).ch_out_mbox };
    std::thread::scope(|s| {
        s.spawn(|| (1..=50).for_each(|v| spu.write(ch::WR_OUT_MBOX, v)));
        for v in 1..=50 {
            // SAFETY: as above.
            let got = loop {
                let n = unsafe { Channel::len(out()) };
                assert!(n <= 1, "{n} words");
                if let Some(got) = unsafe { Channel::pop(out()) } {
                    break got;
                }
                std::thread::yield_now();
            };
            wait::wake(spu.0.addr());
            assert_eq!(got, v);
        }
    });
}

/// A raw SPU's event arrives by its own wake, whether the read still spins or sleeps by then: it
/// sleeps in two rounds of three.
#[test]
fn an_event_ends_a_raw_spu_read_at_any_moment() {
    const N: u32 = 1000;
    block_on_empty();
    let (spu, taken) = (Spu1::new(), AtomicU32::new(0));
    let mut window = vec![0_u8; LS_SIZE];
    // SAFETY: this thread's context, and the store outlives it.
    unsafe { (*spu.0).ls = window.as_mut_ptr() };
    spu.write(ch::WR_EVENT_MASK, 0x10);
    let mut rounds = Vec::new();
    std::thread::scope(|s| {
        s.spawn(|| {
            for i in 0..N {
                assert_eq!(spu.read(ch::RD_EVENT_STAT), 0x10);
                spu.write(ch::WR_EVENT_ACK, 0x10);
                taken.store(i + 1, Ordering::SeqCst);
            }
        });
        for i in 0..N {
            // Up to three times the spin.
            let late = Instant::now() + Duration::from_micros(u64::from(i * 7 % 90));
            while Instant::now() < late {
                std::hint::spin_loop();
            }
            let raised = Instant::now();
            spu.raise(0x10);
            wait::wake(spu.0.addr());
            while taken.load(Ordering::SeqCst) != i + 1 {
                std::thread::yield_now();
            }
            rounds.push(raised.elapsed());
        }
    });
    were_woken(rounds);
}

/// Another thread asks a context to stop: a read asleep on an empty mailbox ends the run.
#[test]
fn a_stop_request_ends_a_blocked_read() {
    unsafe extern "C-unwind" fn reads(ctx: *mut SpuCtx) {
        // SAFETY: the context the run was started with.
        unsafe {
            spu_rdch(ctx, ch::RD_IN_MBOX);
            unreachable!("a word came from nowhere");
        }
    }
    block_on_empty();
    let spu = Spu1::new();
    std::thread::scope(|s| {
        let run = s.spawn(|| spu.run(reads));
        std::thread::sleep(Duration::from_millis(5));
        // SAFETY: a live context; the run reads it atomically.
        unsafe { AtomicI32::from_ptr(&raw mut (*spu.0).stop_request) }.store(1, Ordering::Relaxed);
        wait::wake(spu.0.addr());
        assert_eq!(run.join().unwrap(), 1);
    });
    // SAFETY: the run is over.
    assert_eq!(unsafe { (*spu.0).status }, STOPPED);
}
