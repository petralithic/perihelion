//! The output's stretch ratio: how much longer to play the sound in hand, from how much of it
//! is buffered (ps3recomp `libs/audio/cellAudio.c`, `audio_output_stretched`).
//!
//! Two shapes. Gentle (macOS since its hitch fixes, Android since 2026-12-05): a burst after a
//! hitch is just buffer, played fast only when the level stays high (a third of a second on
//! average); from dry it stretches gently and only out of the dry zone, at most 1.25, while the
//! read index's 1% lean refills the rest through the game at ratio 1. Classic (Windows, Linux,
//! or APH_AUDIO_LEGACY=1): answers each instant, up to 1.8 from dry and 0.92 on a burst,
//! which is the stretching that is heard. Either way the ratio is smoothed, and settles to
//! exactly 1 at full supply.

use std::ffi::c_int;

/// The controller's state. `smooth` starts at 1.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RatioCtl {
    pub smooth: f64,
    pub slow: f64,
    pub filling: c_int,
    pub pad: c_int,
}

impl Default for RatioCtl {
    fn default() -> Self {
        Self {
            smooth: 1.0,
            slow: 0.0,
            filling: 0,
            pad: 0,
        }
    }
}

impl RatioCtl {
    /// The next ratio from `have` blocks buffered against `target`. `keep` is `target`, or more
    /// while the game's frames run long: the sound plays fast only above that. Stretching from
    /// dry still stops at `target`. The read index's lean fills the rest, which isn't heard.
    pub fn next(&mut self, have: f64, target: f64, keep: f64, gentle: bool) -> f64 {
        let mut r = 1.0;
        if gentle {
            self.slow += (have - self.slow) / 64.0;
            if have < 1.0 {
                self.filling = 1;
            } else if have >= 4.0 {
                self.filling = 0;
            }
            if self.filling != 0 {
                r = 1.03 + (4.0 - have) * 0.05;
            } else if self.slow - keep > 20.0 {
                r = 0.95;
            } else if self.slow - keep > 8.0 {
                r = 0.98;
            }
            r = r.min(1.25);
        } else {
            let err = target - have;
            if have < 1.0 {
                self.filling = 1;
            } else if err <= 0.0 {
                self.filling = 0;
            }
            if self.filling != 0 {
                r = 1.02 + err.max(0.0) * 0.1;
            } else if keep - have < -20.0 {
                r = 0.92;
            } else if keep - have < -6.0 {
                r = 0.97;
            }
            r = r.min(1.8);
        }
        self.smooth += (r - self.smooth) * 0.1;
        if r == 1.0 && (self.smooth - 1.0).abs() < 0.01 {
            self.smooth = 1.0;
        }
        self.smooth
    }
}

/// `double ps3_audio_ratio(ps3_ratio_ctl* c, double have, double target, int gentle)`:
/// [`RatioCtl::next`]; 1 for a null `c`.
///
/// # Safety
///
/// `c` is null or points at a `RatioCtl` only this thread uses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ps3_audio_ratio(
    c: *mut RatioCtl,
    have: f64,
    target: f64,
    gentle: c_int,
) -> f64 {
    // SAFETY: the caller's contract.
    // What the game's frame rate needs in hand, when more than cellAudio.c's own.
    let keep = crate::audio::cadence::effective_target(target);
    unsafe { c.as_mut() }.map_or(1.0, |c| c.next(have, target, keep, gentle != 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settle(c: &mut RatioCtl, have: f64, n: usize, gentle: bool) -> f64 {
        (0..n).fold(1.0, |_, _| c.next(have, 6.0, 6.0, gentle))
    }

    #[test]
    fn full_supply_is_exactly_one() {
        for gentle in [false, true] {
            let mut c = RatioCtl::default();
            assert_eq!(settle(&mut c, 6.0, 200, gentle), 1.0);
        }
    }

    #[test]
    fn gentle_caps_the_stretch_and_ignores_a_short_burst() {
        let (mut g, mut k) = (RatioCtl::default(), RatioCtl::default());
        assert!(settle(&mut g, 0.0, 200, true) <= 1.25 + 1e-9);
        assert!(settle(&mut k, 0.0, 200, false) > 1.5);
        // A burst of 30 blocks for a few steps: classic plays fast at once, gentle doesn't.
        let (mut g, mut k) = (RatioCtl::default(), RatioCtl::default());
        let (rg, rk) = (
            settle(&mut g, 30.0, 5, true),
            settle(&mut k, 30.0, 5, false),
        );
        assert_eq!(rg, 1.0);
        assert!(rk < 0.97);
    }

    #[test]
    fn a_raised_reserve_is_not_filled_by_stretching() {
        // Classic from dry: stretches the same with 18 blocks to keep as with 6, and stops at 6.
        let (mut usual, mut raised) = (RatioCtl::default(), RatioCtl::default());
        for have in [0.0, 1.0, 3.0, 5.0, 6.0, 7.0] {
            for _ in 0..50 {
                let (u, r) = (
                    usual.next(have, 6.0, 6.0, false),
                    raised.next(have, 6.0, 18.0, false),
                );
                assert_eq!(u, r, "at {have}");
            }
        }
        assert_eq!(raised.smooth, 1.0);
        // And 18 in hand is what was asked for, not too much: it doesn't play fast.
        assert_eq!(
            (0..200).fold(1.0, |_, _| raised.next(18.0, 6.0, 18.0, false)),
            1.0
        );
        assert!((0..200).fold(1.0, |_, _| usual.next(18.0, 6.0, 6.0, false)) < 0.98);
    }

    #[test]
    fn gentle_plays_fast_only_when_the_level_stays_high() {
        let mut g = RatioCtl::default();
        assert!(settle(&mut g, 40.0, 300, true) < 0.96);
    }
}
