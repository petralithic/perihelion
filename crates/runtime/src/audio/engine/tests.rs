//! The engine against a simulated game, clock and device, a millisecond a turn.

use std::cell::{Cell, RefCell};

use super::super::ports::{MAX_BLOCK_BYTES, Ports, WINDOW};
use super::*;

const START: u64 = 1_000_000;

/// The port window's memory, the clock, the device and the notified periods.
struct World {
    mem: RefCell<Vec<u8>>,
    now: Cell<u64>,
    queued: Cell<f64>,
    /// The device is there.
    device: Cell<bool>,
    stretched: Cell<bool>,
    out: RefCell<Vec<f32>>,
    events: RefCell<Vec<(u64, u64)>>,
}

impl World {
    fn new() -> Self {
        Self {
            mem: RefCell::new(vec![0; 0x40_0000]),
            now: Cell::new(START),
            queued: Cell::new(0.0),
            device: Cell::new(true),
            stretched: Cell::new(true),
            out: RefCell::default(),
            events: RefCell::default(),
        }
    }
    fn pass(&self, us: u64) {
        self.now.set(self.now.get() + us);
        self.queued
            .set((self.queued.get() - us as f64 * 0.048).max(0.0));
    }
    fn index(&self, port: u32) -> u64 {
        let at = (Ports::addresses(port).1 - WINDOW) as usize;
        u64::from_be_bytes(self.mem.borrow()[at..at + 8].try_into().unwrap())
    }
}

impl Memory for &World {
    fn commit(&self, _: u32, _: u32) -> bool {
        true
    }
    fn read(&self, ea: u32, out: &mut [u8]) {
        out.copy_from_slice(&self.mem.borrow()[(ea - WINDOW) as usize..][..out.len()]);
    }
    fn clear(&self, ea: u32, len: u32) {
        self.mem.borrow_mut()[(ea - WINDOW) as usize..][..len as usize].fill(0);
    }
    fn write64(&self, ea: u32, v: u64) {
        self.mem.borrow_mut()[(ea - WINDOW) as usize..][..8].copy_from_slice(&v.to_be_bytes());
    }
}

impl Host for &World {
    fn now_us(&self) -> u64 {
        self.now.get()
    }
    fn room(&mut self, dev_min: u32) -> Option<usize> {
        let low = self.queued.get() < f64::from(dev_min * BLOCK as u32);
        self.device.get().then_some(if low { BLOCK } else { 0 })
    }
    fn queued(&mut self) -> u32 {
        self.queued.get() as u32
    }
    fn write(&mut self, stereo: &[f32]) {
        self.out.borrow_mut().extend_from_slice(stereo);
        self.queued
            .set(self.queued.get() + (stereo.len() / 2) as f64);
    }
    fn wait(&mut self) {
        self.pass(1000);
    }
    fn stretched(&self) -> bool {
        self.stretched.get()
    }
    fn notify(&self, key: u64) -> bool {
        self.events.borrow_mut().push((self.now.get(), key));
        true
    }
    fn speaker(&mut self) {}
}

const OPTIONS: Options = Options {
    depth: Depth {
        min: 8,
        max: 20,
        base: 6,
        gentle: true,
    },
    fps_cap: 0,
    nowait: false,
    cadence: false,
};

/// A game that fills port 0 (stereo, 8 blocks) up to the read index, as a synth does.
struct Game<'a> {
    world: &'a World,
    shared: &'a Shared,
    blocks: u64,
}

impl<'a> Game<'a> {
    fn new(world: &'a World, shared: &'a Shared) -> Self {
        let mut s = shared.lock();
        s.ports.open(&shared.filled, &world, 2, 8).unwrap();
        s.ports.set_running(0, true).unwrap();
        assert!(s.queues.add(7));
        drop(s);
        Self {
            world,
            shared,
            blocks: 0,
        }
    }

    /// Writes at most `most` blocks of a steady tone.
    fn fill(&mut self, most: u64) {
        for _ in 0..most {
            if self.blocks % 8 == self.world.index(0) {
                return;
            }
            let at = (self.blocks % 8) as usize * BLOCK * 8;
            let from = self.blocks as usize * BLOCK;
            let tone = (from..from + BLOCK).flat_map(|i| {
                let v = 0.5 * (std::f32::consts::TAU * ((i * 300) % 48_000) as f32 / 48e3).sin();
                [v.to_be_bytes(), v.to_be_bytes()].concat()
            });
            let tone: Vec<u8> = tone.collect();
            self.world.mem.borrow_mut()[at..at + tone.len()].copy_from_slice(&tone);
            assert!(
                self.shared
                    .filled
                    .put(WINDOW + at as u32, 0x12000, tone.len() as u32)
            );
            self.blocks += 1;
        }
    }
}

/// Runs `engine` for `ms`, the game filling at most `most` blocks every `every` ms.
fn run(e: &mut Engine<'_, &World>, g: &mut Game<'_>, ms: u64, every: u64, most: u64) {
    let from = g.world.now.get();
    while g.world.now.get() < from + ms * 1000 {
        e.turn();
        if (g.world.now.get() / 1000).is_multiple_of(every) {
            g.fill(most);
        }
    }
}

/// The longest run of silence in `out`, in frames.
fn silence(out: &[f32]) -> usize {
    let (mut most, mut now) = (0, 0);
    for f in out.chunks(2) {
        now = if f[0].abs() < 1e-3 { now + 1 } else { 0 };
        most = most.max(now);
    }
    most
}

#[test]
fn full_supply_plays_untouched_with_an_event_a_period() {
    let (w, shared) = (World::new(), Shared::new());
    let mut g = Game::new(&w, &shared);
    let mut e = Engine::new(&shared, &w, OPTIONS);
    run(&mut e, &mut g, 2000, 16, 8);
    let stretched = e.stats().stretched_steps;
    w.events.borrow_mut().clear();
    w.out.borrow_mut().clear();
    run(&mut e, &mut g, 8000, 16, 8);
    assert_eq!(e.stats().stretched_steps, stretched);
    assert_eq!(e.target(), 6);
    // 187.5 a second, give or take the read index's 1%.
    let n = w.events.borrow().len();
    assert!((1485..=1515).contains(&n), "{n} periods in 8 s");
    assert!(w.events.borrow().iter().all(|e| e.1 == 7));
    assert!(silence(&w.out.borrow()) < 8);
}

#[test]
fn a_slow_game_is_stretched_without_holes() {
    let (w, shared) = (World::new(), Shared::new());
    let mut g = Game::new(&w, &shared);
    let mut e = Engine::new(&shared, &w, OPTIONS);
    run(&mut e, &mut g, 2000, 16, 8);
    w.out.borrow_mut().clear();
    // 156 blocks a second of 187.5.
    run(&mut e, &mut g, 5000, 32, 5);
    assert!(e.stats().stretched_steps > 100);
    assert_eq!(e.stats().fades, 0);
    assert!(silence(&w.out.borrow()) < 16, "a hole");
}

#[test]
fn a_stall_fades_once_and_a_new_run_starts_afresh() {
    let (w, shared) = (World::new(), Shared::new());
    let mut g = Game::new(&w, &shared);
    let mut e = Engine::new(&shared, &w, OPTIONS);
    run(&mut e, &mut g, 1000, 16, 8);
    run(&mut e, &mut g, 500, 1000, 0);
    assert_eq!((e.stats().fades, e.target()), (1, 8));
    run(&mut e, &mut g, 1000, 16, 8);
    assert_eq!(e.stats().fades, 1);
    // The C kept the last run's counters: after a Quit and an Init, 0 less 1 fades made four
    // billion dropouts, and more latency for nothing.
    let mut e = Engine::new(&shared, &w, OPTIONS);
    run(&mut e, &mut g, 1000, 16, 8);
    assert_eq!((e.report.dropouts, e.target()), (0, 6));
}

#[test]
fn the_index_goes_on_through_a_stall_of_the_thread_without_a_burst() {
    let (w, shared) = (World::new(), Shared::new());
    let mut g = Game::new(&w, &shared);
    let mut e = Engine::new(&shared, &w, OPTIONS);
    run(&mut e, &mut g, 1000, 16, 8);
    w.pass(200_000);
    w.events.borrow_mut().clear();
    e.turn();
    assert_eq!(w.events.borrow().len(), 1);
    // A shorter one is made up: the game's clock stays with real time.
    w.pass(30_000);
    w.events.borrow_mut().clear();
    e.turn();
    assert!((5..=6).contains(&w.events.borrow().len()));
}

#[test]
fn a_stopped_port_waits_and_goes_on_where_it_was() {
    let (w, shared) = (World::new(), Shared::new());
    let mut g = Game::new(&w, &shared);
    let mut e = Engine::new(&shared, &w, OPTIONS);
    run(&mut e, &mut g, 1000, 16, 8);
    shared.lock().ports.set_running(0, false).unwrap();
    let index = w.index(0);
    let events = w.events.borrow().len();
    run(&mut e, &mut g, 500, 1000, 0);
    assert_eq!(w.index(0), index);
    assert!(w.events.borrow().len() > events + 90, "periods go on");
    shared.lock().ports.set_running(0, true).unwrap();
    w.out.borrow_mut().clear();
    run(&mut e, &mut g, 1000, 16, 8);
    assert_eq!(e.report.jumps, 0);
    let out = w.out.borrow();
    assert!(silence(&out[out.len() / 2..]) < 8);
}

#[test]
fn a_port_filled_without_puts_paces_itself() {
    let (w, shared) = (World::new(), Shared::new());
    Game::new(&w, &shared);
    let mut e = Engine::new(&shared, &w, OPTIONS);
    let mut last = 0;
    let mut moved = 0;
    while w.now.get() < START + 4_000_000 {
        e.turn();
        let i = w.index(0);
        moved += (i + 8 - last) % 8;
        last = i;
    }
    assert!((750..790).contains(&moved), "{moved} blocks in 4 s");
}

#[test]
fn without_a_device_the_clock_paces_and_a_backlog_is_dropped() {
    let (w, shared) = (World::new(), Shared::new());
    w.device.set(false);
    Game::new(&w, &shared);
    let mut e = Engine::new(&shared, &w, OPTIONS);
    let count = |e: &mut Engine<'_, &World>, us: u64| {
        w.events.borrow_mut().clear();
        let end = w.now.get() + us;
        while w.now.get() < end {
            e.turn();
        }
        w.events.borrow().len()
    };
    let n = count(&mut e, 4_000_000);
    assert!((749..=752).contains(&n), "{n}");
    w.pass(3_000_000);
    let n = count(&mut e, 1_000_000);
    assert!((187..=199).contains(&n), "a burst of {n}");
}

#[test]
fn an_output_that_is_not_stretched_paces_by_its_room() {
    let (w, shared) = (World::new(), Shared::new());
    w.stretched.set(false);
    Game::new(&w, &shared);
    let mut e = Engine::new(&shared, &w, OPTIONS);
    while w.now.get() < START + 4_000_000 {
        e.turn();
    }
    let n = w.out.borrow().len() / 2 / BLOCK;
    assert!((750..=760).contains(&n), "{n}");
    assert_eq!(w.events.borrow().len(), n);
}

#[test]
fn only_the_finished_pass_of_a_block_counts() {
    let (w, shared) = (World::new(), Shared::new());
    let f = &shared.filled;
    assert!(!f.put(WINDOW, 0x12000, 2048), "no port is open");
    let mut s = shared.lock();
    s.ports.open(f, &&w, 2, 8).unwrap();
    assert!(!f.put(WINDOW, 0x10000, 2048), "a scratch pass");
    assert!(!f.put(WINDOW, 0x12000, 1024), "half a block");
    assert!(!f.put(WINDOW + 8 * 2048, 0x12000, 2048), "past the ring");
    assert!(!f.put(WINDOW - 2048, 0x12000, 2048));
    assert!(f.put(WINDOW + 7 * 2048, 0x12000, 2048));
    // The C went on taking blocks for a closed port, and a new one began with them.
    s.ports.close(f, 0).unwrap();
    assert!(!f.put(WINDOW, 0x12000, 2048));
    s.ports.open(f, &&w, 8, 32).unwrap();
    assert_eq!(f.finished(0), 1);
    assert!(!f.put(WINDOW, 0x12000, 2048), "the old port's size");
    assert!(f.put(WINDOW, 0x12000, MAX_BLOCK_BYTES as u32));
}

/// The C looked at the ports without their lock from every SPU thread.
#[test]
fn puts_race_opens_and_closes() {
    let shared = Shared::new();
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        for _ in 0..3 {
            s.spawn(|| {
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    for i in 0..8 {
                        shared.filled.put(WINDOW + i * 2048, 0x12000, 2048);
                    }
                }
            });
        }
        let w = World::new();
        for _ in 0..500 {
            let mut st = shared.lock();
            let n = st.ports.open(&shared.filled, &&w, 2, 8).unwrap();
            assert_eq!(w.index(n), 0);
            st.ports.set_running(n, true).unwrap();
            let mut mix = [0.0; 2 * BLOCK];
            st.ports.mix(&shared.filled, &&w, true, &mut mix, |_| {});
            st.ports.close(&shared.filled, n).unwrap();
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
    });
}

#[test]
fn a_full_ring_holds_the_index_and_a_lag_only_once() {
    let (w, shared) = (World::new(), Shared::new());
    let f = &shared.filled;
    let mut s = shared.lock();
    s.ports.open(f, &&w, 2, 8).unwrap();
    s.ports.set_running(0, true).unwrap();
    for i in 0..8 {
        assert!(f.put(WINDOW + i * 2048, 0x12000, 2048));
    }
    assert_eq!(s.ports.tick(f, &&w).steps, 0, "all unread");
    let mut mix = [0.0; 2 * BLOCK];
    for _ in 0..8 {
        s.ports.mix(f, &&w, true, &mut mix, |_| {});
    }
    // 8 finished: 14 steps bring it 6 ahead, then one hold, then on.
    let steps: Vec<u32> = (0..18).map(|_| s.ports.tick(f, &&w).steps).collect();
    assert_eq!(steps.iter().position(|&n| n == 0), Some(14));
    assert_eq!(steps.iter().sum::<u32>(), 17);
}

#[test]
fn a_queue_registered_twice_hears_each_period_once() {
    let mut q = Queues::default();
    assert!(q.add(5) && !q.add(5));
    assert!((10..17).all(|k| q.add(k)) && q.is_full() && !q.add(99));
    assert!(q.remove(5) && !q.remove(5) && q.add(99));
}

#[test]
fn a_steady_30_keeps_more_in_hand() {
    let d = Depth::platform();
    assert_eq!([0, 30, 60].map(|c| d.floor(c)), [6, 12, 6]);
}
