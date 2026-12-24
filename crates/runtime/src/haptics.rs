//! Weapon-aware rumble for controllers with plain motors (Xbox, Switch, Android pads through
//! SDL's Android vibrator path): each shot of the weapon in hand gives its own pulse, a charging
//! weapon ramps with its meter, and a sudden heavy rumble from the game (a hit, an explosion)
//! lands as a short, strong knock. The game's own rumble always plays underneath; a pattern only
//! adds to it, and every pattern follows the player's Rumble strength.
//!
//! The pad poll thread owns the [`Shaper`] ([`poll`], once a poll); the game's requests arrive on
//! another thread through `pad::dev::rumble` and meet the shaper only through two atomics: the
//! request ([`game_request`]) and the shaper's current overlay ([`merged`]). No locks or
//! allocation per call. A DualSense is left alone: its triggers carry the weapon feel and SDL
//! rumble would stop its audio haptics.

use crate::ds_trigger::{FULL, preset};
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

/// Two motor levels: `lo` the large (low-frequency) motor, `hi` the small one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Motors {
    pub lo: u16,
    pub hi: u16,
}

impl Motors {
    pub const OFF: Self = Self { lo: 0, hi: 0 };

    #[must_use]
    pub fn max(self, o: Self) -> Self {
        Self {
            lo: self.lo.max(o.lo),
            hi: self.hi.max(o.hi),
        }
    }

    const fn pack(self) -> u32 {
        (self.lo as u32) << 16 | self.hi as u32
    }

    #[allow(clippy::cast_possible_truncation, reason = "unpacks two u16 halves")]
    const fn unpack(v: u32) -> Self {
        Self {
            lo: (v >> 16) as u16,
            hi: v as u16,
        }
    }

    const fn is_off(self) -> bool {
        self.lo == 0 && self.hi == 0
    }
}

/// A pattern before the strength setting: motor levels in permille and a length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pulse {
    pub lo: u16,
    pub hi: u16,
    pub ms: u16,
}

/// The fire pulse per [`preset`], indexed by preset.
const FIRE: [Pulse; preset::COUNT as usize] = [
    Pulse {
        lo: 450,
        hi: 550,
        ms: 70,
    }, // MEDIUM
    Pulse {
        lo: 200,
        hi: 450,
        ms: 45,
    }, // LIGHT
    Pulse {
        lo: 850,
        hi: 700,
        ms: 120,
    }, // HEAVY
    Pulse {
        lo: 250,
        hi: 350,
        ms: 50,
    }, // THROW
    Pulse {
        lo: 300,
        hi: 500,
        ms: 60,
    }, // BEAM
    Pulse {
        lo: 300,
        hi: 250,
        ms: 60,
    }, // DEPLOY
    Pulse {
        lo: 150,
        hi: 500,
        ms: 35,
    }, // AUTO
    Pulse {
        lo: 1000,
        hi: 650,
        ms: 130,
    }, // SNIPER
    Pulse {
        lo: 500,
        hi: 600,
        ms: 90,
    }, // CHARGE, meter unknown
    Pulse {
        lo: 0,
        hi: 0,
        ms: 0,
    }, // NONE
];
/// A charge weapon's shot with an empty meter, and with a full one.
const CHARGE_LOW: Pulse = Pulse {
    lo: 120,
    hi: 250,
    ms: 50,
};
const CHARGE_HIGH: Pulse = Pulse {
    lo: 1000,
    hi: 1000,
    ms: 170,
};
/// The small motor while a charge weapon's meter fills, at full.
const RAMP_HI: u32 = 400;
/// An impact: the game's large motor jumping from below `IMPACT_FROM` to `IMPACT_AT` (permille
/// of the strength), not just after a shot (that is the shot's own rumble).
const IMPACT_FROM: u32 = 300;
const IMPACT_AT: u32 = 600;
const IMPACT: Pulse = Pulse {
    lo: 1000,
    hi: 700,
    ms: 90,
};
const SHOT_ECHO_MS: u64 = 60;
/// How long a held level lasts on the pad before the next send renews it (cellPad.c's
/// `PAD_RUMBLE_HOLD_MS`).
pub const HOLD_MS: u32 = 1000;

/// The fire pulse for weapon `profile` with charge `permille` (`< 0` unknown).
#[must_use]
pub fn fire_pulse(profile: i32, permille: i32) -> Pulse {
    if profile == preset::CHARGE && permille >= 0 {
        let t = u32::try_from(permille.min(FULL)).unwrap_or(0);
        let full = u32::try_from(FULL).unwrap_or(1);
        let lerp = |a: u16, b: u16| {
            let v = u32::from(a) + (u32::from(b) - u32::from(a)) * t / full;
            u16::try_from(v).unwrap_or(u16::MAX)
        };
        return Pulse {
            lo: lerp(CHARGE_LOW.lo, CHARGE_HIGH.lo),
            hi: lerp(CHARGE_LOW.hi, CHARGE_HIGH.hi),
            ms: lerp(CHARGE_LOW.ms, CHARGE_HIGH.ms),
        };
    }
    usize::try_from(profile)
        .ok()
        .and_then(|i| FIRE.get(i))
        .copied()
        .unwrap_or(FIRE[0])
}

/// A permille level at `strength` percent, as a motor value.
#[must_use]
pub fn scale(permille: u16, strength: u8) -> u16 {
    let v = u64::from(permille.min(1000)) * u64::from(strength.min(100)) * 65535 / 100_000;
    u16::try_from(v).unwrap_or(u16::MAX)
}

fn scaled(p: Pulse, strength: u8) -> Motors {
    Motors {
        lo: scale(p.lo, strength),
        hi: scale(p.hi, strength),
    }
}

/// The weapon in hand, from `ds_trigger::weapon_state`.
#[derive(Clone, Copy, Debug)]
pub struct Weapon {
    pub profile: i32,
    pub charge: i32,
    pub shots: u32,
}

/// The shaping state, owned by the pad poll thread.
#[derive(Clone, Copy, Debug, Default)]
pub struct Shaper {
    /// Shot count last seen; `None` before the first poll (a count carried from before is no
    /// shot).
    seen: Option<u32>,
    /// The game's large motor last poll, for impact onsets.
    game_lo: u16,
    pulse: Motors,
    until: u64,
    last_shot: u64,
    /// What the pad was last sent.
    sent: Motors,
}

impl Shaper {
    /// One poll: the weapon, the game's current (strength-scaled) request, the strength
    /// (percent) and the time. Returns the overlay (what the patterns add) and, when the pad's
    /// level changes, the level to send and for how long.
    pub fn step(
        &mut self,
        w: Weapon,
        game: Motors,
        strength: u8,
        now: u64,
    ) -> (Motors, Option<(Motors, u32)>) {
        let shot = self.seen.is_some_and(|s| s != w.shots);
        self.seen = Some(w.shots);
        if strength == 0 {
            self.pulse = Motors::OFF;
            self.until = 0;
        } else if shot {
            let p = fire_pulse(w.profile, w.charge);
            if p.ms > 0 {
                self.pulse = scaled(p, strength);
                self.until = now + u64::from(p.ms);
            }
            self.last_shot = now;
        } else {
            let of = |permille: u32| u32::from(scale(1000, strength)) * permille / 1000;
            let rise =
                u32::from(self.game_lo) < of(IMPACT_FROM) && u32::from(game.lo) >= of(IMPACT_AT);
            if rise && now.saturating_sub(self.last_shot) > SHOT_ECHO_MS {
                self.pulse = scaled(IMPACT, strength);
                self.until = now + u64::from(IMPACT.ms);
            }
        }
        self.game_lo = game.lo;
        let overlay = if now < self.until {
            self.pulse
        } else if strength > 0 && w.profile == preset::CHARGE && w.charge > 0 {
            let c = u32::try_from(w.charge.min(FULL)).unwrap_or(0);
            let hi = RAMP_HI * c / u32::try_from(FULL).unwrap_or(1);
            Motors {
                lo: 0,
                hi: scale(u16::try_from(hi).unwrap_or(0), strength),
            }
        } else {
            Motors::OFF
        };
        let out = game.max(overlay);
        if out == self.sent {
            return (overlay, None);
        }
        self.sent = out;
        let ms = if out.is_off() {
            0
        } else if now < self.until {
            u32::try_from(self.until - now).unwrap_or(HOLD_MS)
        } else {
            HOLD_MS
        };
        (overlay, Some((out, ms)))
    }
}

/// The game's last request for port 0 (strength-scaled, before the boost curve).
static GAME: AtomicU32 = AtomicU32::new(0);
/// The shaper's current overlay, merged into the game's requests between polls.
static OVERLAY: AtomicU32 = AtomicU32::new(0);
/// The Rumble strength in percent, `-1` until read.
static STRENGTH: AtomicI32 = AtomicI32::new(-1);

fn strength() -> u8 {
    let mut s = STRENGTH.load(Ordering::Relaxed);
    if s < 0 {
        let off = std::env::var("PAD_IGNORE_REAL").is_ok_and(|v| v.starts_with('1'));
        s = if off {
            0
        } else {
            std::env::var("APH_DS_RUMBLE")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(100)
        };
        STRENGTH.store(s.clamp(0, 100), Ordering::Relaxed);
    }
    u8::try_from(s.clamp(0, 100)).unwrap_or(100)
}

/// Port 0's game request: remembered for the poll, merged with the current overlay.
pub fn game_request(lo: u16, hi: u16) -> Motors {
    let m = Motors { lo, hi };
    GAME.store(m.pack(), Ordering::Relaxed);
    m.max(Motors::unpack(OVERLAY.load(Ordering::Relaxed)))
}

/// Port 0 takes no weapon patterns (a DualSense, which keeps its own trigger feel and audio
/// haptics, or no pad): later game requests pass through without the last overlay.
pub fn clear_overlay() {
    OVERLAY.store(Motors::OFF.pack(), Ordering::Relaxed);
}

/// One poll of port 0 at `now` ms: the level to send and its length, when it changed.
pub fn poll(now: u64) -> Option<(Motors, u32)> {
    thread_local! {
        #[allow(clippy::missing_const_for_thread_local, reason = "already const: the lint misfires on emulated-TLS targets (Android)")]
        static SHAPER: std::cell::Cell<Shaper> = const { std::cell::Cell::new(Shaper {
            seen: None, game_lo: 0, pulse: Motors::OFF, until: 0, last_shot: 0, sent: Motors::OFF,
        }) };
    }
    let (profile, charge, shots) = crate::ds_trigger::weapon_state();
    let w = Weapon {
        profile,
        charge,
        shots,
    };
    let game = Motors::unpack(GAME.load(Ordering::Relaxed));
    let st = strength();
    SHAPER.with(|c| {
        let mut s = c.get();
        let (overlay, send) = s.step(w, game, st, now);
        c.set(s);
        OVERLAY.store(overlay.pack(), Ordering::Relaxed);
        send
    })
}

/// The Rumble setting as cellPad applies it (0 off, 100 full).
pub fn set_strength(percent: i32) {
    STRENGTH.store(percent.clamp(0, 100), Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn w(profile: i32, charge: i32, shots: u32) -> Weapon {
        Weapon {
            profile,
            charge,
            shots,
        }
    }

    #[test]
    fn eruptor_pulse_grows_with_its_meter() {
        let low = fire_pulse(preset::CHARGE, 0);
        let mid = fire_pulse(preset::CHARGE, 500);
        let high = fire_pulse(preset::CHARGE, 1000);
        assert_eq!(low, CHARGE_LOW);
        assert_eq!(high, CHARGE_HIGH);
        assert!(low.lo < mid.lo && mid.lo < high.lo && low.ms < high.ms);
        assert_eq!(
            fire_pulse(preset::CHARGE, -1),
            FIRE[preset::CHARGE as usize]
        );
    }

    #[test]
    fn heavy_weapons_kick_harder_than_light_and_none_is_silent() {
        assert!(fire_pulse(preset::HEAVY, -1).lo > fire_pulse(preset::LIGHT, -1).lo);
        assert!(fire_pulse(preset::SNIPER, -1).lo > fire_pulse(preset::AUTO, -1).lo);
        assert_eq!(fire_pulse(preset::NONE, -1).ms, 0);
        assert_eq!(fire_pulse(99, -1), FIRE[0]);
    }

    #[test]
    fn strength_scales_everything() {
        assert_eq!(scale(1000, 100), 65535);
        assert_eq!(scale(1000, 0), 0);
        assert_eq!(scale(500, 50), 16383);
    }

    #[test]
    fn a_shot_pulses_then_returns_to_the_game() {
        let mut s = Shaper::default();
        let game = Motors { lo: 1000, hi: 0 };
        assert_eq!(
            s.step(w(preset::HEAVY, -1, 7), game, 100, 0).1,
            Some((game, HOLD_MS))
        );
        let (o, send) = s.step(w(preset::HEAVY, -1, 8), game, 100, 10);
        let p = scaled(FIRE[preset::HEAVY as usize], 100);
        assert_eq!(o, p);
        assert_eq!(send, Some((game.max(p), 120)));
        assert_eq!(s.step(w(preset::HEAVY, -1, 8), game, 100, 50).1, None);
        assert_eq!(
            s.step(w(preset::HEAVY, -1, 8), game, 100, 200).1,
            Some((game, HOLD_MS))
        );
    }

    #[test]
    fn the_first_poll_is_no_shot_and_off_is_silent() {
        let mut s = Shaper::default();
        assert_eq!(
            s.step(w(preset::HEAVY, -1, 40), Motors::OFF, 100, 0),
            (Motors::OFF, None)
        );
        assert_eq!(
            s.step(w(preset::HEAVY, -1, 41), Motors::OFF, 0, 5),
            (Motors::OFF, None)
        );
    }

    #[test]
    fn a_sudden_heavy_rumble_is_an_impact_but_a_shot_echo_is_not() {
        let mut s = Shaper::default();
        let big = Motors { lo: 50_000, hi: 0 };
        s.step(w(preset::MEDIUM, -1, 0), Motors::OFF, 100, 0);
        let (o, _) = s.step(w(preset::MEDIUM, -1, 0), big, 100, 100);
        assert_eq!(o, scaled(IMPACT, 100));
        let mut s = Shaper::default();
        s.step(w(preset::MEDIUM, -1, 0), Motors::OFF, 100, 0);
        s.step(w(preset::MEDIUM, -1, 1), Motors::OFF, 100, 10);
        let (o, _) = s.step(w(preset::MEDIUM, -1, 1), big, 100, 30);
        assert_eq!(o, scaled(FIRE[0], 100));
    }

    #[test]
    fn a_charging_meter_ramps_the_small_motor() {
        let mut s = Shaper::default();
        let (a, _) = s.step(w(preset::CHARGE, 200, 0), Motors::OFF, 100, 0);
        let (b, _) = s.step(w(preset::CHARGE, 800, 0), Motors::OFF, 100, 10);
        assert!(a.hi > 0 && b.hi > a.hi && b.lo == 0);
        let (c, _) = s.step(w(preset::CHARGE, -1, 0), Motors::OFF, 100, 20);
        assert_eq!(c, Motors::OFF);
    }

    #[test]
    fn a_cleared_overlay_no_longer_rides_on_game_requests() {
        OVERLAY.store(Motors { lo: 0, hi: 0xFFFF }.pack(), Ordering::Relaxed);
        clear_overlay();
        let m = game_request(10, 20);
        assert_eq!((m.lo, m.hi), (10, 20));
    }

    #[test]
    fn motors_pack_round_trips() {
        let m = Motors {
            lo: 0xBEEF,
            hi: 0x1234,
        };
        assert_eq!(Motors::unpack(m.pack()), m);
    }
}
