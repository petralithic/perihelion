//! Present pacing (`APH_PRESENT_PACE`): when to let each present through.
//!
//! A frame reaches the window when the render thread has drained it, and that drain varies
//! with the frame: with a game limiting itself to a frame every 16.67 ms, drains of 12.6 to
//! 16.9 ms put presents 12.7 to 20.9 ms apart, and a 60 or 120 Hz display showed some frames
//! a refresh longer than others: a judder at a steady 60 fps. Each present now waits until
//! one average frame period after the previous one (the period learnt from when frames become
//! ready), so frames ready early are held and presents land evenly; a late frame goes at once.
//!
//! This is the decision only, over microsecond timestamps, so it is tested without a clock.

/// The switches, read per present.
#[derive(Clone, Copy, Debug)]
pub struct PaceCfg {
    /// Hold early frames.
    pub pace: bool,
    /// Learn and log even when not holding (`APH_PACE_STATS`).
    pub stats: bool,
    /// After a late frame, hold the next by at most half a period, unwinding 0.5 ms a frame
    /// (`APH_PACE_SLIP=0`: the old rule, which let it go at once).
    pub slip: bool,
}

/// The pacing state, on the worker.
#[derive(Default)]
pub struct Pacer {
    last_surface: u32,
    last_call: Option<u64>,
    last_ready: Option<u64>,
    last_present: Option<u64>,
    /// EMA of ready-to-ready, microseconds.
    period: f64,
    ready: u64,
    hist: [u64; 6],
    hold_us: u64,
    n: u64,
    t0: Option<u64>,
}

/// The period to hold presents to, from the learnt one. Near 60 or 30 fps the game paces
/// itself to that: use it, not the noisy average.
#[cfg(not(target_os = "android"))]
fn cadence(period: f64) -> f64 {
    match period {
        p if p > 15_000.0 && p < 18_500.0 => 1e6 / 60.0,
        p if p > 30_000.0 && p < 36_000.0 => 1e6 / 30.0,
        p => p,
    }
}

/// Android holds only at the game's own 60 fps cadence (0: present when ready). The hold runs
/// on the render thread there, so a held frame starts the next one late, and below the cap
/// the learnt period never falls and every frame is held again: 37 fps with an 11 ms hold in
/// every frame against 49 to 50 with pacing off (13k draws a frame, a 2026 Android handheld);
/// the 1/30 snap did the same to anything able to run between 28 and 33 fps.
#[cfg(target_os = "android")]
fn cadence(period: f64) -> f64 {
    if period > 15_000.0 && period < 18_500.0 {
        1e6 / 60.0
    } else {
        0.0
    }
}

impl Pacer {
    /// The period learnt so far, microseconds (0 before two frames).
    #[cfg(test)]
    pub const fn period(&self) -> f64 {
        self.period
    }

    /// A present of `surface` is ready at `ready`: `None` to present it untouched (pacing off,
    /// or the repeat of the frame just shown), else the time to present it at, then call
    /// [`Self::presented`]. `work_behind` says whether more work is queued behind it.
    pub fn decide(
        &mut self,
        cfg: PaceCfg,
        ready: u64,
        surface: u32,
        work_behind: impl FnOnce() -> bool,
    ) -> Option<u64> {
        if !cfg.pace && !cfg.stats {
            return None;
        }
        // Each flip is presented twice (the FIFO's flip word and the present thread's own),
        // the second up to half a frame behind. The game alternates its display buffers, so a
        // new frame never comes on the surface just shown: the same one within 14 ms is the
        // repeat, and goes straight through.
        let dup = surface == self.last_surface
            && self
                .last_call
                .is_some_and(|c| ready.saturating_sub(c) < 14_000);
        self.last_surface = surface;
        self.last_call = Some(ready);
        if dup {
            return None;
        }
        if let Some(last) = self.last_ready {
            let d = ready.saturating_sub(last) as f64;
            if d > 4_000.0 && d < 100_000.0 {
                self.period = if self.period > 0.0 {
                    self.period + (d - self.period) / 32.0
                } else {
                    d
                };
            }
        }
        self.last_ready = Some(ready);
        self.ready = ready;
        let mut at = ready;
        // Paced only for a steady game between 25 and 100 fps.
        if let Some(last_present) = self
            .last_present
            .filter(|_| cfg.pace && (10_000.0..=40_000.0).contains(&self.period))
        {
            let per = cadence(self.period);
            let due = last_present + per as u64;
            // `per` 0: not at a cadence this platform holds to (Android below 60 fps).
            if per > 0.0 && due > ready {
                let hold = due - ready;
                let (half, quarter) = ((per / 2.0) as u64, (per / 4.0) as u64);
                if !cfg.slip {
                    if hold <= half {
                        at = due;
                    }
                } else {
                    at = ready
                        + if hold > quarter {
                            hold.min(half) - 500
                        } else {
                            hold
                        };
                }
            }
            // Never while more work is queued behind this present: the hold runs on the
            // worker, which also replays the next frame, so it would only stall it.
            if at > ready && work_behind() {
                at = ready;
            }
        }
        Some(at)
    }

    /// The present decided last went out at `now`; with stats on, every 5 s, the line to log.
    pub fn presented(&mut self, cfg: PaceCfg, now: u64) -> Option<String> {
        let mut line = None;
        if cfg.stats {
            if let Some(last) = self.last_present {
                let iv = now.saturating_sub(last);
                let bucket = [15_000, 16_000, 17_500, 20_000, 25_000]
                    .iter()
                    .take_while(|&&b| iv >= b)
                    .count();
                self.hist[bucket] += 1;
            }
            self.hold_us += now.saturating_sub(self.ready);
            self.n += 1;
            let t0 = *self.t0.get_or_insert(now);
            if now - t0 >= 5_000_000 {
                let h = self.hist;
                line = Some(format!(
                    "[pace] present intervals <15 {}, 15-16 {}, 16-17.5 {}, 17.5-20 {}, 20-25 {}, >25 {}; \
                     period {:.2} ms, held {:.2} ms avg",
                    h[0],
                    h[1],
                    h[2],
                    h[3],
                    h[4],
                    h[5],
                    self.period / 1e3,
                    self.hold_us as f64 / 1e3 / self.n as f64
                ));
                self.hist = [0; 6];
                self.hold_us = 0;
                self.n = 0;
                self.t0 = Some(now);
            }
        }
        self.last_present = Some(now);
        self.last_call = Some(now);
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ON: PaceCfg = PaceCfg {
        pace: true,
        stats: false,
        slip: true,
    };

    /// Present frames ready at `readies` (alternating surfaces), presenting each when decided;
    /// the present times.
    fn run(p: &mut Pacer, cfg: PaceCfg, readies: &[u64]) -> Vec<u64> {
        readies
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let at = p
                    .decide(cfg, r, 1 + (i as u32 & 1), || false)
                    .unwrap_or(r)
                    .max(r);
                p.presented(cfg, at);
                at
            })
            .collect()
    }

    #[test]
    fn cadence_snaps_per_platform() {
        assert!((cadence(16_900.0) - 1e6 / 60.0).abs() < 1e-9);
        let thirty = cadence(33_000.0);
        if cfg!(target_os = "android") {
            assert!(thirty == 0.0 && cadence(25_000.0) == 0.0);
        } else {
            assert!(
                (thirty - 1e6 / 30.0).abs() < 1e-9 && (cadence(25_000.0) - 25_000.0).abs() < 1e-9
            );
        }
    }

    #[test]
    fn off_does_nothing() {
        let mut p = Pacer::default();
        let cfg = PaceCfg {
            pace: false,
            stats: false,
            slip: true,
        };
        assert_eq!(p.decide(cfg, 1_000_000, 1, || false), None);
    }

    #[test]
    fn learns_the_period_and_snaps_to_60() {
        let mut p = Pacer::default();
        // Ready every 16.7 ms on average but jittered by the drain.
        let readies: Vec<u64> = (0..200u64)
            .map(|i| 1_000_000 + i * 16_667 + [0, 3_000, 500, 2_500][i as usize % 4])
            .collect();
        let at = run(&mut p, ON, &readies);
        assert!((p.period() - 16_667.0).abs() < 400.0);
        // Once learnt, presents land 16.67 ms apart wherever a frame was early.
        let gaps: Vec<u64> = at.windows(2).skip(150).map(|w| w[1] - w[0]).collect();
        assert!(
            gaps.iter().all(|&g| (16_000..=17_400).contains(&g)),
            "{gaps:?}"
        );
    }

    #[test]
    fn repeat_of_the_same_surface_goes_straight_through() {
        let mut p = Pacer::default();
        assert_eq!(p.decide(ON, 1_000_000, 1, || false), Some(1_000_000));
        p.presented(ON, 1_000_000);
        assert_eq!(
            p.decide(ON, 1_008_000, 1, || false),
            None,
            "same surface 8 ms later"
        );
        assert!(p.decide(ON, 1_016_000, 2, || false).is_some());
    }

    #[test]
    fn holds_at_most_half_a_period_and_never_with_work_behind() {
        let mut p = Pacer::default();
        let readies: Vec<u64> = (0..64u64).map(|i| 1_000_000 + i * 16_667).collect();
        let at = run(&mut p, ON, &readies);
        let last = *at.last().unwrap();
        // A frame ready 2 ms after the last present: due 14.67 ms later, held by at most half
        // a period less 0.5 ms.
        let r = last + 2_000;
        let held = p.decide(ON, r, 1, || false).unwrap();
        assert_eq!(held - r, 8_333 - 500);
        let mut q = Pacer::default();
        let at = run(&mut q, ON, &readies);
        let r = at.last().unwrap() + 2_000;
        assert_eq!(
            q.decide(ON, r, 1, || true),
            Some(r),
            "work queued behind: no hold"
        );
        // The old rule (no slip): a frame more than half a period early goes at once.
        let mut s = Pacer::default();
        let old = PaceCfg { slip: false, ..ON };
        let at = run(&mut s, old, &readies);
        let r = at.last().unwrap() + 2_000;
        assert_eq!(s.decide(old, r, 1, || false), Some(r));
    }

    #[test]
    fn stats_log_every_five_seconds() {
        let mut p = Pacer::default();
        let cfg = PaceCfg {
            pace: false,
            stats: true,
            slip: true,
        };
        let mut lines = 0;
        for i in 0..400u64 {
            let t = 1_000_000 + i * 16_667;
            assert_eq!(p.decide(cfg, t, 1 + (i as u32 & 1), || false), Some(t));
            lines += usize::from(p.presented(cfg, t).is_some());
        }
        assert_eq!(lines, 1);
    }
}
