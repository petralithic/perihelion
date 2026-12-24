//! When a widening game's render targets follow a change of the aspect setting or the window's
//! shape while it runs (the Vulkan backend's `vk_reshape_check`): which presents look, and when
//! a wanted shape has held long enough to rebuild the targets for it.
//!
//! Reading the wanted shape costs a settings read and a window query, so it happens on every
//! 8th present. A shape has to be wanted at 4 looks in a row (32 presents, about half a second)
//! before the targets change, so dragging a window's edge doesn't rebuild them every frame.
//! `RSX_RESHAPE_TEST=N:KX:KY` forces targets KX wide and KY tall (times the resolution scale)
//! from present N with no wait: a headless check of the rebuild (gpu-replay).

use std::sync::Mutex;

/// Presents between looks.
pub const EVERY: u32 = 8;
/// Looks in a row a new shape needs before the targets follow it.
pub const HOLD: u32 = 4;

/// What the backend does at this present.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tick {
    /// Nothing.
    Skip,
    /// Read the wanted axes (setting and window) and call [`Poll::decide`].
    Look,
    /// Use these axes (the test override) and call [`Poll::decide`].
    Test([f32; 2]),
}

#[derive(Debug, Default)]
pub struct Poll {
    presents: u32,
    held: u32,
    want: [f32; 2],
    test: Option<(u32, [f32; 2])>,
}

impl Poll {
    #[must_use]
    pub const fn new(test: Option<(u32, [f32; 2])>) -> Self {
        Self {
            presents: 0,
            held: 0,
            want: [0.0; 2],
            test,
        }
    }

    /// Called once per present.
    pub fn tick(&mut self, widens: bool) -> Tick {
        self.presents = self.presents.wrapping_add(1);
        if let Some((at, k)) = self.test {
            return if self.presents >= at {
                Tick::Test(k)
            } else {
                Tick::Skip
            };
        }
        if !widens || !self.presents.is_multiple_of(EVERY) {
            return Tick::Skip;
        }
        Tick::Look
    }

    /// With the wanted axes `k`, the resolution scale `rs`, the guest's frame size and the
    /// display image's current size: the new per-axis scales once they are due, else `None`.
    pub fn decide(
        &mut self,
        k: [f32; 2],
        rs: f32,
        guest: (u32, u32),
        current: (u32, u32),
    ) -> Option<[f32; 2]> {
        let s = [rs * k[0], rs * k[1]];
        if (scaled(guest.0, s[0]), scaled(guest.1, s[1])) == current {
            self.held = 0;
            return None;
        }
        if s != self.want {
            self.want = s;
            self.held = 0;
        }
        if self.test.is_none() {
            self.held += 1;
            if self.held < HOLD {
                return None;
            }
        }
        self.held = 0;
        Some(s)
    }
}

/// `v` scaled by `s` the way the backend sizes a target (`vk_rsx`).
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "target sizes are at most 16384"
)]
pub fn scaled(v: u32, s: f32) -> u32 {
    if s == 1.0 {
        v
    } else {
        (v as f32).mul_add(s, 0.5) as u32
    }
}

/// `RSX_RESHAPE_TEST`'s value: `N:KX:KY`.
#[must_use]
pub fn parse_test(text: &str) -> Option<(u32, [f32; 2])> {
    let mut it = text.split(':').map(str::trim);
    let at = it.next()?.parse().ok()?;
    let kx: f32 = it.next()?.parse().ok()?;
    let ky: f32 = it.next()?.parse().ok()?;
    (it.next().is_none() && kx > 0.0 && ky > 0.0).then_some((at, [kx, ky]))
}

static POLL: Mutex<Option<Poll>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Poll) -> R) -> R {
    let mut g = POLL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let p = g.get_or_insert_with(|| {
        Poll::new(
            std::env::var("RSX_RESHAPE_TEST")
                .ok()
                .and_then(|t| parse_test(&t)),
        )
    });
    f(p)
}

/// The process's [`Poll::tick`].
pub fn tick(widens: bool) -> Tick {
    with(|p| p.tick(widens))
}

/// The process's [`Poll::decide`].
pub fn decide(k: [f32; 2], rs: f32, guest: (u32, u32), current: (u32, u32)) -> Option<[f32; 2]> {
    with(|p| p.decide(k, rs, guest, current))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looks_every_eighth_present_while_widening() {
        let mut p = Poll::new(None);
        let looks = (1..=24).filter(|_| p.tick(true) == Tick::Look).count();
        assert_eq!(looks, 3);
        let mut q = Poll::new(None);
        assert!((0..32).all(|_| q.tick(false) == Tick::Skip));
    }

    #[test]
    fn waits_for_a_shape_to_hold() {
        let mut p = Poll::new(None);
        let guest = (1280, 720);
        // At 16:9 x2 (2560x1440) and wanting 21:9: due on the 4th look.
        for _ in 0..HOLD - 1 {
            assert_eq!(p.decide([1.3125, 1.0], 2.0, guest, (2560, 1440)), None);
        }
        assert_eq!(
            p.decide([1.3125, 1.0], 2.0, guest, (2560, 1440)),
            Some([2.625, 2.0])
        );
        // A shape that changes on the way starts the count again.
        for _ in 0..HOLD - 1 {
            assert_eq!(p.decide([1.3125, 1.0], 2.0, guest, (2560, 1440)), None);
        }
        assert_eq!(p.decide([1.75, 1.0], 2.0, guest, (2560, 1440)), None);
        // Already that size: nothing.
        assert_eq!(p.decide([1.3125, 1.0], 2.0, guest, (3360, 1440)), None);
    }

    #[test]
    fn test_override_is_at_once() {
        let mut p = Poll::new(parse_test("3:1.3125:1"));
        assert_eq!(p.tick(true), Tick::Skip);
        assert_eq!(p.tick(true), Tick::Skip);
        assert_eq!(p.tick(false), Tick::Test([1.3125, 1.0]));
        assert_eq!(
            p.decide([1.3125, 1.0], 2.0, (1280, 720), (2560, 1440)),
            Some([2.625, 2.0])
        );
    }

    #[test]
    fn parses_test_values() {
        assert_eq!(parse_test("40:1.3125:1"), Some((40, [1.3125, 1.0])));
        assert_eq!(parse_test("40:1.3"), None);
        assert_eq!(parse_test("40:0:1"), None);
        assert_eq!(parse_test("x:1:1"), None);
    }

    #[test]
    fn scales_like_the_backend() {
        assert_eq!(scaled(1280, 1.0), 1280);
        assert_eq!(scaled(1280, 2.625), 3360);
        assert_eq!(scaled(704, 2.0), 1408);
    }
}
