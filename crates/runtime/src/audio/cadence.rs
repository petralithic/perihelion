//! How far apart the game hands its audio over, and how much the output keeps in hand for it.
//!
//! The game mixes its audio on the SPUs once a frame, so its blocks arrive in bursts: about 3
//! blocks every 16.7 ms at 60 FPS, 6.25 every 33 ms at 30, 9.4 every 50 ms at 20. The output
//! has to hold enough to play on until the next burst. cellAudio.c's target is 6 blocks
//! (32 ms), right for 60 FPS. It raises it to 12 when `APH_FPS_CAP` is under 60 at start, and
//! otherwise only by 2 after each dropout, once the sound has already stopped. A game running
//! slow on its own, or Automatic (cooler) stepping down to 30, starts from 6.
//!
//! Here every hand-off is timed, on every pass of the mixing loop, whatever the output holds:
//! a hand-off is a block finished since the last look at the port's ring. The reserve goes up
//! once long gaps make up most of the last [`SLOW_MS`], about six frames at 30 FPS and four at
//! 20, so a hitch or two leaves it alone. It goes to twice the gap in blocks, at most
//! [`MAX_DEPTH`]. It stays there [`HOLD_MS`] past the last gap
//! that long, then comes down [`RELEASE`] blocks a second. While gaps stay under [`LONG_MS`]
//! (60 FPS and a little below) nothing is raised and cellAudio.c's own numbers pass through
//! unchanged. The read index's lean fills to it ([`effective_want`]) at a faster rate
//! than its usual 1%, and the ratio doesn't play it fast ([`effective_target`]).
//! Once the target is back the lean drains what is left over ([`reserve`]).
//!
//! What this can't do: when the game is so short of CPU that it finishes fewer than 187.5
//! blocks a second, no reserve lasts. `PS3_AUDIO_CADENCE=0` turns this module off, for an A/B.
//!
//! All of it runs on the mixing thread (the cursor step, the ratio and the lean are its
//! calls), so the state is that thread's own.

use super::lean::Reserve;
use std::cell::RefCell;
use std::sync::OnceLock;
use std::time::Instant;

/// One block: 256 samples at 48 kHz.
pub const BLOCK_MS: f64 = 256.0 * 1000.0 / 48_000.0;
/// The most blocks the measured cadence asks for (128 ms, cellAudio.c's own ceiling).
pub const MAX_DEPTH: f64 = 24.0;
/// Hand-offs further apart than this need more than the 60 FPS reserve.
pub const LONG_MS: f64 = 25.0;
/// A slow game: over this long, at least [`SLOW_GAPS`] long gaps that make up [`SLOW_SHARE`] of it.
/// A hitch or two, on a machine that is only busy, is neither.
pub const SLOW_MS: f64 = 300.0;
pub const SLOW_GAPS: usize = 3;
pub const SLOW_SHARE: f64 = 0.6;
/// A gap this long is a load or a stall, not the frame rate.
pub const IGNORE_MS: f64 = 250.0;
/// How long the reserve stays after the last gap that needed it.
pub const HOLD_MS: f64 = 3000.0;
/// Then how fast it comes down, in blocks a second.
pub const RELEASE: f64 = 2.0;
/// Blocks finished within this of the one before belong to the same hand-off.
const SAME_BURST_MS: f64 = 4.0;
/// Long gaps kept a port: all that fit in [`SLOW_MS`].
const KEPT: usize = 12;
/// Ports tracked (`CELL_AUDIO_PORT_MAX`).
const PORTS: usize = 8;

/// One port's hand-offs.
#[derive(Clone, Copy, Debug, Default)]
struct Port {
    /// The ring's address, to tell the ports apart (0: unused).
    key: usize,
    /// The finished blocks at the last look, a bit each.
    done: u32,
    /// When the current hand-off began, and its latest block.
    began: Option<f64>,
    latest: f64,
    /// The latest long gaps, newest first: when each ended, and how long it was.
    long: [(f64, f64); KEPT],
}

impl Port {
    /// The port's finished blocks at `now_ms`. While the game is slow, the second
    /// longest of the long gaps that say so (the longest may be a hitch).
    fn saw(&mut self, now_ms: f64, done: u32) -> Option<f64> {
        let new = done & !self.done;
        self.done = done;
        if new == 0 {
            return None;
        }
        let same = self.began.is_some() && now_ms - self.latest < SAME_BURST_MS;
        self.latest = now_ms;
        if same {
            return None;
        }
        let gap = now_ms - self.began.replace(now_ms)?;
        if gap > IGNORE_MS {
            self.long = Default::default();
            return None;
        }
        if gap <= LONG_MS {
            return None;
        }
        self.long.rotate_right(1);
        self.long[0] = (now_ms, gap);
        let recent = self
            .long
            .iter()
            .take_while(|&&(end, gap)| gap > 0.0 && now_ms - end < SLOW_MS);
        let (mut n, mut total, mut top, mut second) = (0, 0.0, 0.0f64, 0.0f64);
        for &(_, gap) in recent {
            n += 1;
            total += gap;
            second = second.max(gap.min(top));
            top = top.max(gap);
        }
        (n >= SLOW_GAPS && total >= SLOW_SHARE * SLOW_MS).then_some(second)
    }
}

/// The mixing thread's view of the game's hand-offs.
#[derive(Clone, Debug)]
pub struct Cadence {
    ports: [Port; PORTS],
    /// cellAudio.c's own stretcher target, as the ratio last passed it.
    c_target: f64,
    /// Blocks the hand-offs need (0: no more than cellAudio.c keeps), when a gap last needed
    /// that many, and when it was last brought down.
    depth: f64,
    needed_at: f64,
    released_at: f64,
    /// The reserve was raised and what it put in hand has not drained yet.
    over: bool,
    /// The longest gap that raised the reserve since the last report.
    worst_gap: f64,
    worst_depth: f64,
}

impl Default for Cadence {
    fn default() -> Self {
        Self {
            ports: [Port::default(); PORTS],
            // AUDIO_Q_TARGET0 until the first ratio call says otherwise.
            c_target: 6.0,
            depth: 0.0,
            needed_at: 0.0,
            released_at: 0.0,
            over: false,
            worst_gap: 0.0,
            worst_depth: 0.0,
        }
    }
}

impl Cadence {
    /// The mixing loop looked at the port whose ring is `key` at `now_ms`: bit `i` of `done` is
    /// set when block `i` is finished and unread.
    pub fn saw(&mut self, key: usize, now_ms: f64, done: u32) {
        let slot = self
            .ports
            .iter()
            .position(|p| p.key == key)
            .or_else(|| self.ports.iter().position(|p| p.key == 0));
        let gap = slot.and_then(|i| {
            let p = &mut self.ports[i];
            p.key = key;
            p.saw(now_ms, done)
        });
        if let Some(gap) = gap {
            let need = (2.0 * gap / BLOCK_MS).min(MAX_DEPTH);
            self.worst_gap = self.worst_gap.max(gap);
            // Within half a block it is the same frame rate, jitter included.
            if need >= self.depth - 0.5 {
                self.depth = self.depth.max(need);
                self.needed_at = now_ms;
            }
            self.worst_depth = self.worst_depth.max(self.depth);
        }
        let from = self.released_at.max(self.needed_at + HOLD_MS);
        self.released_at = now_ms;
        if self.depth > 0.0 && now_ms > from {
            self.depth -= (now_ms - from) * RELEASE / 1000.0;
            if self.depth <= self.c_target {
                self.depth = 0.0;
            }
        }
    }

    /// Blocks beyond cellAudio.c's own target that the hand-offs need now.
    fn extra(&self) -> f64 {
        (self.depth - self.c_target).max(0.0)
    }

    /// What the stretcher may hold without playing fast: cellAudio.c's `target`, or what the
    /// hand-offs need when more.
    pub fn effective_target(&mut self, target: f64) -> f64 {
        self.c_target = target;
        target + self.extra()
    }

    /// The read index lean's `want` (cellAudio.c's target plus the device's minimum), raised
    /// by as much as the hand-offs need beyond that target.
    pub fn effective_want(&self, want: f64) -> f64 {
        want + self.extra()
    }

    /// Where the reserve stands against cellAudio.c's own.
    pub fn reserve(&self) -> Reserve {
        if self.extra() > 0.0 {
            Reserve::Raised
        } else if self.over {
            Reserve::Lowering
        } else {
            Reserve::Usual
        }
    }

    /// The lean saw `level` blocks in hand on average against `want`.
    pub fn level(&mut self, level: f64, want: f64) {
        self.over = self.extra() > 0.0 || (self.over && level > want);
    }

    /// The longest gap that raised the reserve (ms) and the most blocks it asked for since the
    /// last call; zeros when nothing was raised.
    pub fn report(&mut self) -> (f64, f64) {
        let r = (self.worst_gap, self.worst_depth.max(self.depth));
        self.worst_gap = 0.0;
        self.worst_depth = 0.0;
        r
    }
}

thread_local! {
    static CADENCE: RefCell<Cadence> = RefCell::new(Cadence::default());
    static EPOCH: Instant = Instant::now();
}

/// Off with `PS3_AUDIO_CADENCE=0`.
fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PS3_AUDIO_CADENCE").is_none_or(|v| v != "0"))
}

/// [`Cadence::saw`] on this thread's state, at the current time.
pub fn saw(key: usize, done: u32) {
    if !enabled() {
        return;
    }
    let now = EPOCH.with(|e| e.elapsed().as_secs_f64() * 1000.0);
    CADENCE.with(|c| c.borrow_mut().saw(key, now, done));
}

/// [`Cadence::saw`] on this thread's state at `now_ms`.
#[cfg(test)]
pub(crate) fn saw_at(key: usize, now_ms: f64, done: u32) {
    CADENCE.with(|c| c.borrow_mut().saw(key, now_ms, done));
}

/// [`Cadence::effective_target`] on this thread's state.
pub fn effective_target(target: f64) -> f64 {
    CADENCE.with(|c| c.borrow_mut().effective_target(target))
}

/// [`Cadence::effective_want`] on this thread's state.
pub fn effective_want(want: f64) -> f64 {
    CADENCE.with(|c| c.borrow().effective_want(want))
}

/// [`Cadence::reserve`] on this thread's state.
pub fn reserve() -> Reserve {
    CADENCE.with(|c| c.borrow().reserve())
}

/// [`Cadence::level`] on this thread's state.
pub fn level(level: f64, want: f64) {
    CADENCE.with(|c| c.borrow_mut().level(level, want));
}

/// [`Cadence::report`] on this thread's state, for the 30 s report.
pub fn report() -> (f64, f64) {
    CADENCE.with(|c| c.borrow_mut().report())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::lean::{Lean, Level};

    /// The device queue's minimum on macOS and Android.
    const DEVICE: f64 = 8.0;

    /// The output against a game that hands over what the read index let through since its last
    /// frame, in one burst a frame. The loop looks every 1 ms, as the mixing thread does.
    struct Sim {
        c: Cadence,
        lean: Lean,
        now: f64,
        next_tick: f64,
        next_frame: f64,
        next_block: usize,
        owed: usize,
        /// Device queue plus stretcher, in blocks.
        level: f64,
        /// The least in hand since it was last reset.
        least: f64,
    }

    impl Sim {
        fn new() -> Self {
            Self {
                c: Cadence::default(),
                lean: Lean {
                    ema: 14.0,
                    ..Lean::default()
                },
                now: 0.0,
                next_tick: 0.0,
                next_frame: 0.0,
                next_block: 0,
                owed: 3,
                level: 14.0,
                least: 14.0,
            }
        }

        /// `frames` frames of `frame_ms` each.
        fn run(&mut self, frame_ms: f64, frames: usize) {
            for _ in 0..frames {
                self.next_frame += frame_ms;
                while self.now < self.next_frame {
                    self.now += 1.0;
                    self.level -= 1.0 / BLOCK_MS;
                    self.least = self.least.min(self.level);
                    while self.now >= self.next_tick {
                        self.owed += 1;
                        let l = Level {
                            device: DEVICE,
                            stretcher: self.level - DEVICE,
                            unread: 0.0,
                            want: self.c.effective_want(6.0 + DEVICE),
                            max_lag: -1,
                        };
                        self.next_tick += BLOCK_MS * self.lean.step(l, false, self.c.reserve());
                        self.c.level(self.lean.ema, l.want);
                    }
                    self.c.saw(1, self.now, 0);
                }
                // The burst, read out of the ring at once.
                let bits =
                    (0..self.owed.min(8)).fold(0, |b, i| b | 1 << ((self.next_block + i) % 8));
                self.next_block = (self.next_block + self.owed) % 8;
                self.level += self.owed as f64;
                self.owed = 0;
                self.c.saw(1, self.now, bits);
                self.c.saw(1, self.now, 0);
            }
        }
    }

    const F60: f64 = 1000.0 / 60.0;
    const F30: f64 = 1000.0 / 30.0;
    const F20: f64 = 50.0;

    #[test]
    fn steady_60_changes_nothing() {
        let mut s = Sim::new();
        for _ in 0..1200 {
            s.run(F60, 1);
            assert_eq!(s.c.effective_target(6.0), 6.0);
            assert_eq!(s.c.effective_want(14.0), 14.0);
            assert_eq!(s.c.reserve(), Reserve::Usual);
        }
        // Not raised either by a frame that comes a few ms late now and then.
        for _ in 0..300 {
            s.run(F60 + 6.0, 1);
            s.run(F60 - 6.0, 1);
            assert_eq!(s.c.reserve(), Reserve::Usual);
        }
        assert_eq!(s.c.report(), (0.0, 0.0));
    }

    /// The reserve is asked for within 0.2 s and in hand a second after the drop.
    /// Leaning 1% took over three seconds at 30 FPS and six at 20.
    #[test]
    fn a_drop_to_30_fills_the_reserve_within_a_second() {
        let mut s = Sim::new();
        s.run(F60, 300);
        s.run(F30, 7);
        let t = s.c.effective_target(6.0);
        assert!((12.0..=13.2).contains(&t), "{t}");
        s.run(F30, 23);
        s.least = f64::MAX;
        s.run(F30, 30);
        // A whole frame spare at the lowest point, just before a burst.
        assert!(s.least > DEVICE + F30 / BLOCK_MS, "{}", s.least);
    }

    #[test]
    fn a_drop_to_20_fills_the_reserve_within_two_seconds() {
        let mut s = Sim::new();
        s.run(F60, 300);
        s.run(F20, 5);
        let t = s.c.effective_target(6.0);
        assert!((18.0..=19.5).contains(&t), "{t}");
        s.run(F20, 35);
        s.least = f64::MAX;
        s.run(F20, 20);
        assert!(s.least > DEVICE + F20 / BLOCK_MS, "{}", s.least);
    }

    #[test]
    fn one_74_ms_hitch_changes_nothing() {
        let mut s = Sim::new();
        s.run(F60, 300);
        s.run(74.0, 1);
        for _ in 0..300 {
            assert_eq!(s.c.reserve(), Reserve::Usual);
            s.run(F60, 1);
        }
        assert_eq!(s.c.effective_target(6.0), 6.0);
    }

    /// A busy machine at 60: two late frames in a row, a few times a second. On 2026-12-21 two
    /// within half a second were enough, and play at 70 FPS and more kept 11 blocks, not 6.
    #[test]
    fn hitches_at_60_change_nothing() {
        let mut s = Sim::new();
        for _ in 0..60 {
            s.run(F60, 12);
            s.run(31.0, 2);
            assert_eq!(s.c.reserve(), Reserve::Usual);
        }
    }

    #[test]
    fn a_load_is_not_a_frame_rate() {
        let mut s = Sim::new();
        s.run(F60, 60);
        s.run(2000.0, 1);
        s.run(74.0, 1);
        s.run(F60, 10);
        assert_eq!(s.c.reserve(), Reserve::Usual);
    }

    #[test]
    fn back_at_60_the_reserve_holds_then_comes_down_to_what_it_was() {
        let mut s = Sim::new();
        s.run(F60, 300);
        s.run(F20, 60);
        // Two seconds back at 60: a fight dips again, so it is still there.
        s.run(F60, 120);
        assert!(s.c.effective_target(6.0) > 18.0);
        // Ten more: back to 6, exactly.
        s.run(F60, 600);
        assert_eq!(s.c.effective_target(6.0), 6.0);
        // And what is really in hand is back a few seconds later, not left up to 5 blocks over.
        s.run(F60, 300);
        assert_eq!(s.c.reserve(), Reserve::Usual);
        assert!(s.lean.ema <= 14.5, "{}", s.lean.ema);
    }

    #[test]
    fn hand_offs_are_timed_while_the_ring_still_holds_blocks() {
        let mut c = Cadence::default();
        // Block 0 is never read; the game keeps finishing others 40 ms apart.
        for i in 0..6u8 {
            c.saw(1, f64::from(i) * 40.0, 1 | 2 << i);
        }
        assert!((c.depth - 15.0).abs() < 1e-9, "{}", c.depth);
    }

    #[test]
    fn a_burst_spread_over_a_few_ms_is_one_hand_off() {
        let mut c = Cadence::default();
        for f in 0..20 {
            let t = f64::from(f) * F30;
            for b in 0..6u32 {
                c.saw(1, t + f64::from(b) * 1.5, (2 << b) - 1);
            }
            c.saw(1, t + 10.0, 0);
        }
        assert!((c.depth - 12.5).abs() < 0.01, "{}", c.depth);
    }

    #[test]
    fn never_lowers_cellaudio_target_and_caps_the_depth() {
        let mut c = Cadence::default();
        for i in 0..5 {
            c.saw(1, f64::from(i) * 100.0, 1);
            c.saw(1, f64::from(i) * 100.0 + 1.0, 0);
        }
        assert_eq!(c.effective_target(6.0), MAX_DEPTH);
        assert_eq!(c.effective_want(14.0), 14.0 + MAX_DEPTH - 6.0);
        assert_eq!(c.effective_target(30.0), 30.0);
        assert_eq!(c.effective_want(38.0), 38.0);
    }

    #[test]
    fn ports_are_kept_apart() {
        // Two ports a frame apart by 8 ms, both at 60 FPS: neither gap is long, and one going
        // quiet does not make the other look slow.
        let mut c = Cadence::default();
        for f in 0..60 {
            let t = f64::from(f) * F60;
            c.saw(1, t, 1);
            c.saw(1, t + 1.0, 0);
            c.saw(2, t + 8.0, 1);
            c.saw(2, t + 9.0, 0);
        }
        assert_eq!(c.depth, 0.0);
    }
}
