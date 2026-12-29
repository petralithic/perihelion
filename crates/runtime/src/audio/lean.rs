//! The read index's lean: how much longer or shorter the next audio period is, so what is
//! buffered for the device stays near its target ([`super::engine`]). The device's clock is not the host's, so the period the game sees
//! leans 1% either way.
//!
//! The level is the device queue plus the stretcher. Blocks the game has finished but the
//! stretcher has not taken yet are left out: the stretcher stops taking them once it holds its
//! target, and the game writes ahead as far as its ring lets it whatever the period, so they
//! sat at 5 or more blocks for good. Counted, they kept the period 1% long all through play
//! (185.6 blocks a second of 187.5 on macOS, and the stretcher always stretching to cover it).
//! `APH_AUDIO_LEAN_UNREAD=1` counts them again, for A/B.

use std::sync::OnceLock;

/// The period while a raised reserve fills: a slow game's 6 extra blocks are in hand in about a
/// second, where 1% took over three, long enough to run dry first. Only the clock the game sees
/// moves; the output still plays at its own rate.
pub const FILL: f64 = 0.96;

/// The lean's state and what it saw since the last report. Zeroed to start.
#[derive(Clone, Copy, Debug, Default)]
pub struct Lean {
    pub ema: f64,
    pub sum_device: f64,
    pub sum_stretcher: f64,
    pub sum_unread: f64,
    pub steps: u64,
    pub long: u64,
    pub short: u64,
}

/// Where the reserve stands against the engine's own ([`crate::audio::cadence`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reserve {
    /// Its own target, and the usual band around it.
    Usual,
    /// Raised: the game's frames run long.
    Raised,
    /// Back at its own target with more than that still in hand.
    Lowering,
}

/// One step's inputs, in blocks.
#[derive(Clone, Copy, Debug)]
pub struct Level {
    pub device: f64,
    pub stretcher: f64,
    pub unread: f64,
    /// What the device and the stretcher should hold together.
    pub want: f64,
    /// How far the game's oldest port is ahead of the read index (negative: behind).
    pub max_lag: i32,
}

impl Lean {
    /// The next period as a multiple of one block's time. `reserve` says
    /// whether `want` is raised for a slow game (fill to it at [`FILL`]) or has just come back
    /// down (drain all that is over it, not only what is over by 5).
    pub fn step(&mut self, l: Level, count_unread: bool, reserve: Reserve) -> f64 {
        let level = l.device + l.stretcher + if count_unread { l.unread } else { 0.0 };
        self.ema += (level - self.ema) / 32.0;
        self.sum_device += l.device;
        self.sum_stretcher += l.stretcher;
        self.sum_unread += l.unread;
        self.steps += 1;
        let over = if reserve == Reserve::Lowering {
            0.0
        } else {
            5.0
        };
        if self.ema < l.want - 2.0 && l.max_lag < 0 {
            self.short += 1;
            if reserve == Reserve::Raised {
                FILL
            } else {
                0.99
            }
        } else if self.ema > l.want + over {
            self.long += 1;
            1.01
        } else {
            1.0
        }
    }

    /// The report line since the last one, then a fresh count. None with no steps.
    pub fn report(&mut self) -> Option<String> {
        if self.steps == 0 {
            return None;
        }
        let n = self.steps as f64;
        let line = format!(
            "[cellAudio] read index lean: long {:.0}% and short {:.0}% of periods; on average {:.1} blocks in the device, {:.1} in the stretcher, {:.1} finished and waiting{}",
            self.long as f64 * 100.0 / n,
            self.short as f64 * 100.0 / n,
            self.sum_device / n,
            self.sum_stretcher / n,
            self.sum_unread / n,
            if count_unread() {
                " (counted, APH_AUDIO_LEAN_UNREAD=1)"
            } else {
                ""
            },
        );
        *self = Self {
            ema: self.ema,
            ..Self::default()
        };
        Some(line)
    }
}

/// `APH_AUDIO_LEAN_UNREAD=1`.
pub(super) fn count_unread() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("APH_AUDIO_LEAN_UNREAD").is_ok_and(|v| v == "1"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::cadence::Cadence;

    fn run(unread: f64, count: bool) -> (Lean, f64) {
        let mut s = Lean::default();
        let l = Level {
            device: 8.0,
            stretcher: 6.0,
            unread,
            want: 14.0,
            max_lag: 0,
        };
        let last = (0..400).fold(1.0, |_, _| s.step(l, count, Reserve::Usual));
        (s, last)
    }

    #[test]
    fn waiting_blocks_no_longer_stretch_the_period() {
        // The stretcher at its target and 6 blocks waiting, as in play on macOS.
        assert_eq!(run(6.0, false).1, 1.0);
        // The old rule: 1% long for good.
        assert_eq!(run(6.0, true).1, 1.01);
    }

    #[test]
    fn leans_both_ways_on_the_device_level() {
        let mut s = Lean::default();
        let mut at = |device: f64, max_lag| {
            let l = Level {
                device,
                stretcher: 0.0,
                unread: 0.0,
                want: 14.0,
                max_lag,
            };
            (0..400).fold(1.0, |_, _| s.step(l, false, Reserve::Usual))
        };
        assert_eq!(at(30.0, 0), 1.01);
        assert_eq!(at(5.0, -1), 0.99);
        // Short only when the game is not ahead of the read index.
        assert_eq!(at(5.0, 1), 1.0);
    }

    /// The lean at `want` 14 (6 in the stretcher plus 8 in the device) as `cadence` moves it, with
    /// the level there and the game ahead of the read index.
    fn lean_at_target(cadence: &Cadence) -> f64 {
        let mut s = Lean::default();
        let l = Level {
            device: 8.0,
            stretcher: 6.0,
            unread: 0.0,
            want: cadence.effective_want(14.0),
            max_lag: -1,
        };
        (0..400).fold(1.0, |_, _| s.step(l, false, cadence.reserve()))
    }

    #[test]
    fn a_slower_frame_rate_raises_the_level_it_keeps() {
        let mut c = Cadence::default();
        // At 60 FPS the game's audio arrives every 16.7 ms: 6 blocks in hand is enough.
        let mut t = 0.0;
        for _ in 0..20 {
            c.saw(1, t, 1);
            c.saw(1, t + 1.0, 0);
            t += 1000.0 / 60.0;
        }
        assert_eq!(lean_at_target(&c), 1.0);
        // At 30 FPS (Automatic stepping down, or the game slow on its own, with no cap set) it
        // arrives every 33 ms: the period shortens until a frame's worth more is in hand.
        for _ in 0..8 {
            c.saw(1, t, 1);
            c.saw(1, t + 1.0, 0);
            t += 1000.0 / 30.0;
        }
        assert_eq!(lean_at_target(&c), FILL);
    }

    #[test]
    fn report_counts_and_resets() {
        let (mut s, _) = run(6.0, false);
        let line = s.report().unwrap();
        assert!(line.contains("long 0%"), "{line}");
        assert!(line.contains("6.0 finished and waiting"), "{line}");
        assert_eq!(s.steps, 0);
        assert!(s.report().is_none());
    }
}
