//! DualSense adaptive triggers: the effect blocks and the weapon-aware state machine.
//!
//! Ported from cellPad.c (RACiT's design, MIT; see CREDITS.md), which keeps the transport
//! (`ds5_send`, the readback) and asks here what to send.
//!
//! A game drives the fire trigger (R2 in the Rift Apart layout) through a few calls:
//! - `aph_ds_weapon_profile(p)` when the weapon in hand changes (the presets below);
//! - `aph_ds_weapon_shot()` on each of the player's shots: a kick inside the trigger;
//! - `aph_ds_weapon_empty()` when the weapon runs dry: the trigger goes slack;
//! - `aph_ds_weapon_ammo(permille)`: the last quarter of a clip lightens the pull on light weapons;
//! - `aph_ds_weapon_charge(permille)` for a charging weapon (`CHARGE`): the pull stiffens as it
//!   fills, in step with the meter (a weak meter is a weak pull), and at full it becomes a hard
//!   wall that snaps, so the trigger alone says how strong the shot will be (the owner's Sonic
//!   Eruptor idea). Firing stays the player's call: the shot comes at the same point of the pull
//!   whatever the charge;
//! - `aph_ds_weapon_shot_left()`: a kick in L2 (a missile), then L2's aim resistance again.
//!
//! The pad thread calls [`weapon_poll`] every frame and sends what it fills in.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};

/// One trigger's effect: 11 bytes, mode first (SDL's DS5EffectsState_t layout).
pub type Effect = [u8; 11];

/// No effect: the trigger moves freely.
pub const fn off() -> Effect {
    let mut d = [0u8; 11];
    d[0] = 0x05;
    d
}

/// Zones `from..10` active, each with a 3-bit value: the layout of feedback and vibration.
fn zoned(mode: u8, from: usize, value: u8) -> Effect {
    let mut d = [0u8; 11];
    let (mut active, mut zones) = (0u16, 0u64);
    for i in from.min(10)..10 {
        zones |= u64::from(value & 7) << (3 * i);
        active |= 1 << i;
    }
    d[0] = mode;
    d[1..3].copy_from_slice(&active.to_le_bytes());
    d[3..7].copy_from_slice(&(zones as u32).to_le_bytes());
    d
}

/// Even resistance from `position` (0-9) to the end, `strength` 1-8 (below 1: off).
pub fn feedback(position: i32, strength: i32) -> Effect {
    if strength < 1 {
        return off();
    }
    zoned(
        0x21,
        position.clamp(0, 9) as usize,
        (strength.clamp(1, 8) - 1) as u8,
    )
}

/// A weapon trigger: resistance from zone `start` (2-7) that gives way with a click at `end`
/// (`start + 1`..=8), `strength` 1-8.
pub fn weapon(start: i32, end: i32, strength: i32) -> Effect {
    let start = start.clamp(2, 7);
    let end = end.clamp(start + 1, 8);
    let mut d = [0u8; 11];
    let zones: u16 = (1 << start) | (1 << end);
    d[0] = 0x25;
    d[1..3].copy_from_slice(&zones.to_le_bytes());
    d[3] = (strength.clamp(1, 8) - 1) as u8;
    d
}

/// Vibration inside the trigger from `position` (0-9) on: `amplitude` 1-8, `frequency` in Hz.
pub fn vibration(position: i32, amplitude: i32, frequency: i32) -> Effect {
    if amplitude < 1 || frequency < 1 {
        return off();
    }
    let mut d = zoned(
        0x26,
        position.clamp(0, 9) as usize,
        (amplitude.clamp(1, 8) - 1) as u8,
    );
    d[9] = frequency.min(255) as u8;
    d
}

/// Continuous resistance (DualSense mode `0x01`): holds `force` from `start` to full pull.
///
/// Valid ranges: `start` in `0x00..=0xFF` (trigger travel, `0x00` released to `0xFF` full pull)
/// and `force` in `0x00..=0xFF` (`0x00` off to `0xFF` full motor stall torque).
pub const fn continuous(start: u8, force: u8) -> Effect {
    [0x01, start, force, 0, 0, 0, 0, 0, 0, 0, 0]
}

/// Section resistance (DualSense mode `0x02`): holds `force` across `start..end`, then releases.
///
/// Valid ranges: `start` and `end` in `0x00..=0xFF` (trigger travel, with `start < end` for a
/// wall that breaks at `end`), and `force` in `0x00..=0xFF` (`0x00` off to `0xFF` full motor
/// stall torque).
pub const fn section(start: u8, end: u8, force: u8) -> Effect {
    [0x02, start, end, force, 0, 0, 0, 0, 0, 0, 0]
}

/// The weapon presets, in the order games pass them (RACiT's first six, then Aphelion's).
pub mod preset {
    pub const MEDIUM: i32 = 0;
    pub const LIGHT: i32 = 1;
    pub const HEAVY: i32 = 2;
    pub const THROW: i32 = 3;
    pub const BEAM: i32 = 4;
    pub const DEPLOY: i32 = 5;
    /// Automatic fire: a light click, and short high buzzes per shot that run together.
    pub const AUTO: i32 = 6;
    /// A sniper: a long take-up and a crisp, heavy break at the very end.
    pub const SNIPER: i32 = 7;
    /// A charging weapon: the pull follows `aph_ds_weapon_charge`.
    pub const CHARGE: i32 = 8;
    /// Nothing on the trigger (melee, gadgets).
    pub const NONE: i32 = 9;
    pub const COUNT: i32 = 10;
}

/// The kick per shot: amplitude (1-8, before the strength setting), frequency (lower is a
/// deeper thump), length.
#[derive(Clone, Copy)]
struct Kick {
    amp: i32,
    hz: i32,
    ms: u64,
}

const KICK: [Kick; preset::COUNT as usize] = [
    Kick {
        amp: 8,
        hz: 28,
        ms: 90,
    },
    Kick {
        amp: 7,
        hz: 38,
        ms: 60,
    },
    Kick {
        amp: 8,
        hz: 18,
        ms: 160,
    },
    Kick {
        amp: 8,
        hz: 24,
        ms: 110,
    },
    Kick {
        amp: 6,
        hz: 45,
        ms: 100,
    },
    Kick {
        amp: 6,
        hz: 32,
        ms: 70,
    },
    Kick {
        amp: 5,
        hz: 60,
        ms: 45,
    },
    Kick {
        amp: 8,
        hz: 22,
        ms: 140,
    },
    Kick {
        amp: 8,
        hz: 16,
        ms: 180,
    },
    Kick {
        amp: 0,
        hz: 0,
        ms: 0,
    },
];

/// The charge at or above which a charging weapon counts as full (permille).
pub const FULL: i32 = 950;

/// Default trigger strength percentage when a caller passes `<= 0` (unset).
pub const DEFAULT_STRENGTH_PCT: i32 = 100;

/// Normalize a strength percentage: `<= 0` uses [`DEFAULT_STRENGTH_PCT`], otherwise `10..=100`.
fn normalize_pct(pct: i32) -> i32 {
    if pct <= 0 {
        DEFAULT_STRENGTH_PCT
    } else {
        pct.clamp(10, 100)
    }
}

/// The strength setting (10-100%, or `<= 0` for 100%) applied to a 1-8 value; never below 1.
fn scale(v: i32, pct: i32) -> i32 {
    let pct = normalize_pct(pct);
    ((v * pct + 50) / 100).max(1)
}

/// What the game has said, read once per poll.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inputs {
    pub profile: i32,
    pub empty: bool,
    pub shots: u32,
    pub left_shots: u32,
    /// Permille, -1 unknown.
    pub ammo: i32,
    /// Permille, -1 unknown.
    pub charge: i32,
}

/// The resting effect for a profile, ammo and charge, at strength `pct`.
pub fn rest(i: &Inputs, pct: i32) -> Effect {
    if i.empty {
        return off();
    }
    // The last quarter of a clip lightens the pull on light weapons, down to 60% at the last shot.
    let lean = |v: i32| -> i32 {
        let v = scale(v, pct);
        if (0..250).contains(&i.ammo) {
            ((v * (600 + 400 * i.ammo / 250) + 500) / 1000).max(1)
        } else {
            v
        }
    };
    match i.profile {
        preset::LIGHT => weapon(4, 6, lean(6)),
        preset::HEAVY => weapon(2, 7, scale(8, pct)),
        preset::THROW => weapon(4, 6, scale(7, pct)),
        preset::BEAM => feedback(2, scale(5, pct)),
        preset::DEPLOY => weapon(3, 5, scale(7, pct)),
        preset::AUTO => weapon(3, 5, lean(5)),
        preset::SNIPER => weapon(5, 8, scale(8, pct)),
        preset::CHARGE if i.charge >= FULL => weapon(2, 6, scale(8, pct)),
        // Stiffens in step with the meter: 1 empty, 7 just short of full, from early in the pull.
        preset::CHARGE if i.charge >= 0 => feedback(1, scale(1 + 6 * i.charge / FULL, pct)),
        preset::CHARGE => weapon(2, 7, scale(8, pct)),
        preset::NONE => off(),
        _ => weapon(3, 6, scale(8, pct)),
    }
}

/// What the game's fire button does for a pull of R2 (0-32767), weapon `i`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fire {
    /// Leave the pad mapping's answer alone.
    Keep,
    Release,
    Press,
}

/// The pull (0-32767) where a weapon's shot happens: its trigger effect's click, or the wall.
pub fn break_point(profile: i32) -> Option<i32> {
    // A weapon effect's zones cover the travel in tenths; the click lands near its end zone.
    let zone = match profile {
        preset::LIGHT | preset::THROW => 6,
        preset::HEAVY => 7,
        preset::CHARGE => 6,
        preset::DEPLOY | preset::AUTO => 5,
        preset::SNIPER => 8,
        preset::MEDIUM => 6,
        _ => return None,
    };
    Some(zone * 32767 / 10)
}

/// Tap fire under a half pull of an automatic weapon: pressed this long, every this often.
pub const TAP_MS: u64 = 60;
pub const TAP_EVERY_MS: u64 = 250;
/// Below this the trigger is at rest (the pad mapping's own threshold).
pub const REST_PULL: i32 = 3000;

/// Half-pull actions (the owner's ask, after Rift Apart): the shot comes at the click you feel,
/// not at the first touch, and a half pull does something of its own:
/// - an automatic weapon taps out single aimed shots, full auto past the click;
/// - the Sonic Eruptor fires at the same point whatever its charge, so timing stays the
///   player's skill; the pull's stiffness is what tells the charge;
/// - the sniper fires only at the very end, so a nervous half pull never wastes a shot;
/// - the others just fire at their click.
///
/// Beams, sprays and weapons with no effect keep the plain mapping. `since` is when the current
/// half pull began (the tap rhythm starts with a shot).
pub fn fire(i: &Inputs, pull: i32, now: u64, since: u64) -> Fire {
    if i.empty {
        return Fire::Keep; // the game plays its empty click
    }
    let Some(at) = break_point(i.profile) else {
        return Fire::Keep;
    };
    if pull >= at {
        return Fire::Press;
    }
    if pull < REST_PULL {
        return Fire::Release;
    }
    if i.profile == preset::AUTO && now.saturating_sub(since) % TAP_EVERY_MS < TAP_MS {
        return Fire::Press;
    }
    Fire::Release
}

/// A click shorter than this is a single shot on a keyboard and mouse; held longer, full auto.
pub const CLICK_MS: u64 = 200;

/// Keyboard and mouse have no analog trigger, so the half pull becomes click against hold: an
/// automatic weapon fires one aimed shot per click (the fire key pressed for [`TAP_MS`]) and full
/// auto once the key has been held [`CLICK_MS`]. Everything else keeps the plain mapping.
/// `down_at` is when the fire key went down (0 when it is up).
pub fn kbm_fire(i: &Inputs, held: bool, now: u64, down_at: u64) -> Fire {
    if !held || i.empty || i.profile != preset::AUTO || down_at == 0 {
        return Fire::Keep;
    }
    let t = now.saturating_sub(down_at);
    if !(TAP_MS..CLICK_MS).contains(&t) {
        Fire::Press
    } else {
        Fire::Release
    }
}

/// The pad thread's state between polls.
#[derive(Default)]
pub struct Machine {
    applied: Option<Effect>,
    kicking: bool,
    until: u64,
    seen: u32,
    left_seen: u32,
    left_kick: bool,
    left_until: u64,
}

/// What a poll sends: R2 and L2 effects, each when it changed.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Out {
    pub right: Option<Effect>,
    pub left: Option<Effect>,
}

impl Machine {
    /// Forget what was sent: the base triggers were re-sent over it.
    pub fn reapply(&mut self) {
        self.applied = None;
    }

    pub fn step(&mut self, i: &Inputs, now: u64, pct: i32) -> Out {
        let mut out = Out::default();
        if i.left_shots != self.left_seen {
            self.left_seen = i.left_shots;
            out.left = Some(vibration(2, scale(8, pct), 22));
            self.left_kick = true;
            self.left_until = now + 140;
        } else if self.left_kick && now >= self.left_until {
            self.left_kick = false;
            out.left = Some(feedback(2, scale(5, pct)));
        }
        let p = i.profile.clamp(0, preset::COUNT - 1) as usize;
        if i.shots != self.seen {
            self.seen = i.shots;
            let k = KICK[p];
            if k.amp > 0 {
                out.right = Some(vibration(2, scale(k.amp, pct), k.hz));
                self.kicking = true;
                self.until = now + k.ms;
                self.applied = None;
                return out;
            }
        }
        if self.kicking && now < self.until {
            return out;
        }
        self.kicking = false;
        let r = rest(i, pct);
        if self.applied != Some(r) {
            self.applied = Some(r);
            out.right = Some(r);
        }
        out
    }
}

static PROFILE: AtomicI32 = AtomicI32::new(preset::MEDIUM);
static EMPTY: AtomicBool = AtomicBool::new(false);
static EVENTS: AtomicBool = AtomicBool::new(false);
static SHOTS: AtomicU32 = AtomicU32::new(0);
static LEFT_SHOTS: AtomicU32 = AtomicU32::new(0);
static AMMO: AtomicI32 = AtomicI32::new(-1);
static CHARGE: AtomicI32 = AtomicI32::new(-1);
static REAPPLY: AtomicBool = AtomicBool::new(false);
static MACHINE: Mutex<Option<Machine>> = Mutex::new(None);

/// The equipped weapon's preset, its charge (permille, -1 unknown) and the shot count, for
/// the trackpad's taps (`trackpad.rs`).
pub fn weapon_state() -> (i32, i32, u32) {
    (
        PROFILE.load(Ordering::Relaxed),
        CHARGE.load(Ordering::Relaxed),
        SHOTS.load(Ordering::Relaxed),
    )
}

/// Whether the equipped weapon is out of ammo (the game plays its empty click).
pub fn weapon_empty() -> bool {
    EMPTY.load(Ordering::Relaxed)
}

/// `APH_DS_DEBUG=1`: log each change of the resting effect.
fn debug() -> bool {
    static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("APH_DS_DEBUG").is_ok_and(|v| v.starts_with('1')))
}

/// `void aph_ds_weapon_profile(int p)`: the weapon in hand changed (a [`preset`]).
#[unsafe(no_mangle)]
pub extern "C" fn aph_ds_weapon_profile(p: i32) {
    PROFILE.store(
        if (0..preset::COUNT).contains(&p) {
            p
        } else {
            preset::MEDIUM
        },
        Ordering::Relaxed,
    );
    EMPTY.store(false, Ordering::Relaxed);
    AMMO.store(-1, Ordering::Relaxed);
    CHARGE.store(-1, Ordering::Relaxed);
    EVENTS.store(true, Ordering::Relaxed);
}

/// `void aph_ds_weapon_shot(void)`: one of the player's shots.
#[unsafe(no_mangle)]
pub extern "C" fn aph_ds_weapon_shot() {
    EMPTY.store(false, Ordering::Relaxed);
    SHOTS.fetch_add(1, Ordering::Relaxed);
    EVENTS.store(true, Ordering::Relaxed);
}

/// `void aph_ds_weapon_empty(void)`: out of ammo; slack until the next shot or weapon.
#[unsafe(no_mangle)]
pub extern "C" fn aph_ds_weapon_empty() {
    EMPTY.store(true, Ordering::Relaxed);
    EVENTS.store(true, Ordering::Relaxed);
}

/// `void aph_ds_weapon_shot_left(void)`: a missile; L2 kicks.
#[unsafe(no_mangle)]
pub extern "C" fn aph_ds_weapon_shot_left() {
    LEFT_SHOTS.fetch_add(1, Ordering::Relaxed);
    EVENTS.store(true, Ordering::Relaxed);
}

/// `void aph_ds_weapon_ammo(int permille)`: ammo left in the weapon in hand, -1 unknown.
#[unsafe(no_mangle)]
pub extern "C" fn aph_ds_weapon_ammo(permille: i32) {
    AMMO.store(permille.clamp(-1, 1000), Ordering::Relaxed);
}

/// `void aph_ds_weapon_charge(int permille)`: a charging weapon's charge, -1 unknown.
#[unsafe(no_mangle)]
pub extern "C" fn aph_ds_weapon_charge(permille: i32) {
    CHARGE.store(permille.clamp(-1, 1000), Ordering::Relaxed);
}

/// Whether the game has driven the triggers yet (until then the rumble-driven kick stays in
/// charge).
pub fn weapon_events() -> bool {
    EVENTS.load(Ordering::Relaxed)
}

/// The base triggers were re-sent; send the weapon's again.
pub fn weapon_reapply() {
    REAPPLY.store(true, Ordering::Relaxed);
}

/// The effect report to send now (SDL's DS5EffectsState_t: flags at 0, R2 at 10, L2 at 21),
/// if any.
pub fn weapon_poll(now_ms: u64, strength_pct: i32) -> Option<[u8; 47]> {
    let Ok(mut g) = MACHINE.lock() else {
        return None;
    };
    let m = g.get_or_insert_with(Machine::default);
    if REAPPLY.swap(false, Ordering::Relaxed) {
        m.reapply();
    }
    if !EVENTS.load(Ordering::Relaxed) {
        return None;
    }
    let i = Inputs {
        profile: PROFILE.load(Ordering::Relaxed),
        empty: EMPTY.load(Ordering::Relaxed),
        shots: SHOTS.load(Ordering::Relaxed),
        left_shots: LEFT_SHOTS.load(Ordering::Relaxed),
        ammo: AMMO.load(Ordering::Relaxed),
        charge: CHARGE.load(Ordering::Relaxed),
    };
    let before = m.applied;
    let o = m.step(&i, now_ms, normalize_pct(strength_pct));
    if o.right.is_none() && o.left.is_none() {
        return None;
    }
    if o.right.is_some() && m.applied != before && debug() {
        eprintln!(
            "[ds-trigger] rest profile {}{} charge {} ammo {} (kicks so far {})",
            i.profile,
            if i.empty { " EMPTY" } else { "" },
            i.charge,
            i.ammo,
            i.shots
        );
    }
    let mut st = [0u8; 47];
    if let Some(r) = o.right {
        st[0] |= 0x04;
        st[10..21].copy_from_slice(&r);
    }
    if let Some(l) = o.left {
        st[0] |= 0x08;
        st[21..32].copy_from_slice(&l);
    }
    Some(st)
}

/// Whether the half-pull gate is off: `APH_DS_HALF_PULL=0`, or the setting hidden in this
/// release (the DualSense extras send nothing then, so the trigger fires as mapped).
fn half_pull_off(hidden: bool, value: Option<&str>) -> bool {
    hidden || value.is_some_and(|v| v.starts_with('0'))
}

/// The half-pull gate for the fire button ([`fire`]): 0 release, 1 keep the mapping's answer,
/// 2 press. `APH_DS_HALF_PULL=0`, or the setting hidden in this release, turns it off (always
/// 1).
pub fn weapon_fire(pull: i32, now_ms: u64) -> i32 {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SINCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if *OFF.get_or_init(|| {
        half_pull_off(
            crate::release::hidden("APH_DS_HALF_PULL"),
            std::env::var("APH_DS_HALF_PULL").ok().as_deref(),
        )
    }) {
        return 1;
    }
    if pull < REST_PULL {
        SINCE.store(0, Ordering::Relaxed);
    } else if SINCE.load(Ordering::Relaxed) == 0 {
        SINCE.store(now_ms.max(1), Ordering::Relaxed);
    }
    let i = Inputs {
        profile: PROFILE.load(Ordering::Relaxed),
        empty: EMPTY.load(Ordering::Relaxed),
        shots: 0,
        left_shots: 0,
        ammo: AMMO.load(Ordering::Relaxed),
        charge: CHARGE.load(Ordering::Relaxed),
    };
    match fire(&i, pull, now_ms, SINCE.load(Ordering::Relaxed)) {
        Fire::Release => 0,
        Fire::Keep => 1,
        Fire::Press => 2,
    }
}
/// The keyboard and mouse fire gate ([`kbm_fire`]): 0 release, 1 keep, 2 press.
/// `APH_KBM_CLICK_ACTIONS=0` turns it off.
pub fn kbm_fire_gate(held: bool, now_ms: u64) -> i32 {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static DOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if *OFF.get_or_init(|| std::env::var("APH_KBM_CLICK_ACTIONS").is_ok_and(|v| v.starts_with('0')))
    {
        return 1;
    }
    if !held {
        DOWN.store(0, Ordering::Relaxed);
    } else if DOWN.load(Ordering::Relaxed) == 0 {
        DOWN.store(now_ms.max(1), Ordering::Relaxed);
    }
    let i = Inputs {
        profile: PROFILE.load(Ordering::Relaxed),
        empty: EMPTY.load(Ordering::Relaxed),
        shots: 0,
        left_shots: 0,
        ammo: -1,
        charge: -1,
    };
    match kbm_fire(&i, held, now_ms, DOWN.load(Ordering::Relaxed)) {
        Fire::Release => 0,
        Fire::Keep => 1,
        Fire::Press => 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hidden_half_pull_fires_as_mapped() {
        assert!(half_pull_off(true, None));
        assert!(half_pull_off(true, Some("1")));
        assert!(half_pull_off(false, Some("0")));
        assert!(!half_pull_off(false, Some("1")));
        assert!(!half_pull_off(false, None));
    }

    fn inputs(profile: i32) -> Inputs {
        Inputs {
            profile,
            empty: false,
            shots: 0,
            left_shots: 0,
            ammo: -1,
            charge: -1,
        }
    }

    #[test]
    fn blocks_match_the_c_encoders() {
        // Values the C encoders produced (cellPad.c before the port).
        assert_eq!(weapon(3, 6, 8), [0x25, 0x48, 0, 7, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            feedback(2, 5),
            [0x21, 0xFC, 0x03, 0x00, 0x49, 0x92, 0x24, 0, 0, 0, 0]
        );
        assert_eq!(vibration(2, 8, 22)[..3], [0x26, 0xFC, 0x03]);
        assert_eq!(vibration(2, 8, 22)[9], 22);
        assert_eq!(feedback(2, 0), off());
        assert_eq!(vibration(2, 0, 30), off());
    }

    #[test]
    fn a_shot_kicks_then_the_rest_comes_back() {
        let mut m = Machine::default();
        let mut i = inputs(preset::HEAVY);
        assert_eq!(m.step(&i, 0, 100).right, Some(weapon(2, 7, 8)));
        assert_eq!(m.step(&i, 10, 100), Out::default());
        i.shots = 1;
        assert_eq!(m.step(&i, 20, 100).right, Some(vibration(2, 8, 18)));
        assert_eq!(m.step(&i, 100, 100), Out::default());
        assert_eq!(m.step(&i, 200, 100).right, Some(weapon(2, 7, 8)));
    }

    #[test]
    fn empty_goes_slack() {
        let mut i = inputs(preset::LIGHT);
        i.empty = true;
        assert_eq!(rest(&i, 100), off());
    }

    #[test]
    fn feedback_and_vibration_clamp_above_eight() {
        assert_eq!(feedback(2, 9), feedback(2, 8));
        assert_ne!(feedback(2, 9), feedback(2, 1));
        assert_eq!(feedback(2, 100), feedback(2, 8));
        assert_eq!(feedback(2, i32::MAX), feedback(2, 8));

        assert_eq!(vibration(2, 9, 22), vibration(2, 8, 22));
        assert_ne!(vibration(2, 9, 22), vibration(2, 1, 22));
        assert_eq!(vibration(2, 100, 22), vibration(2, 8, 22));
        assert_eq!(vibration(2, i32::MAX, 22), vibration(2, 8, 22));
    }

    #[test]
    fn weapon_clamps_start_and_end_to_hardware_zones() {
        assert_eq!(weapon(0, 1, 8), [0x25, 0x0C, 0, 7, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(weapon(0, 1, 8), weapon(2, 3, 8));
        assert_eq!(weapon(9, 10, 8), [0x25, 0x80, 0x01, 7, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(weapon(9, 10, 8), weapon(7, 8, 8));
        assert_eq!(weapon(5, 5, 6), weapon(5, 6, 6));
        assert_eq!(weapon(5, 2, 6), weapon(5, 6, 6));
        assert_eq!(weapon(3, 6, 9), weapon(3, 6, 8));
    }

    #[test]
    fn section_and_continuous_encode_raw_mode_bytes() {
        assert_eq!(
            section(0x70, 0xB8, 0xFF),
            [0x02, 0x70, 0xB8, 0xFF, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            section(0x00, 0xFF, 0x80),
            [0x02, 0x00, 0xFF, 0x80, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            continuous(0x40, 0xFF),
            [0x01, 0x40, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            continuous(0x00, 0x00),
            [0x01, 0x00, 0x00, 0, 0, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn low_ammo_lightens_light_weapons() {
        let mut i = inputs(preset::LIGHT);
        i.ammo = 1000;
        assert_eq!(rest(&i, 100), weapon(4, 6, 6));
        i.ammo = 125;
        assert_eq!(rest(&i, 100), weapon(4, 6, 5));
        i.ammo = 0;
        assert_eq!(rest(&i, 100), weapon(4, 6, 4));

        let mut a = inputs(preset::AUTO);
        a.ammo = 1000;
        assert_eq!(rest(&a, 100), weapon(3, 5, 5));
        a.ammo = 125;
        assert_eq!(rest(&a, 100), weapon(3, 5, 4));
        a.ammo = 0;
        assert_eq!(rest(&a, 100), weapon(3, 5, 3));
    }

    #[test]
    fn heavy_sniper_and_charge_keep_full_force_late_in_clip() {
        for ammo in [1000, 125, 0] {
            let mut heavy = inputs(preset::HEAVY);
            heavy.ammo = ammo;
            assert_eq!(rest(&heavy, 100), weapon(2, 7, 8));

            let mut sniper = inputs(preset::SNIPER);
            sniper.ammo = ammo;
            assert_eq!(rest(&sniper, 100), weapon(5, 8, 8));

            let mut charge_unknown = inputs(preset::CHARGE);
            charge_unknown.ammo = ammo;
            assert_eq!(rest(&charge_unknown, 100), weapon(2, 7, 8));

            let mut charge_full = inputs(preset::CHARGE);
            charge_full.ammo = ammo;
            charge_full.charge = FULL;
            assert_eq!(rest(&charge_full, 100), weapon(2, 6, 8));

            let mut charge_mid = inputs(preset::CHARGE);
            charge_mid.ammo = ammo;
            charge_mid.charge = 500;
            assert_eq!(rest(&charge_mid, 100), feedback(1, 4));
        }

        // Unset strength (<= 0) defaults to 100% rather than clamping down to 10%.
        assert_eq!(rest(&inputs(preset::HEAVY), 0), weapon(2, 7, 8));
        assert_eq!(rest(&inputs(preset::SNIPER), -1), weapon(5, 8, 8));
        assert_eq!(rest(&inputs(preset::CHARGE), 0), weapon(2, 7, 8));
    }

    #[test]
    fn charge_stiffens_in_step_with_the_meter_then_walls() {
        let mut m = Machine::default();
        let mut i = inputs(preset::CHARGE);
        i.charge = 0;
        assert_eq!(m.step(&i, 0, 100).right, Some(feedback(1, 1)));
        i.charge = 500;
        assert_eq!(m.step(&i, 50, 100).right, Some(feedback(1, 4)));
        i.charge = 900;
        assert_eq!(m.step(&i, 100, 100).right, Some(feedback(1, 6)));
        i.charge = 1000;
        assert_eq!(m.step(&i, 150, 100).right, Some(weapon(2, 6, 8)));
        assert_eq!(m.step(&i, 300, 100), Out::default());
        // Fired at full: the kick, then the meter starts over and so does the pull.
        i.shots = 1;
        i.charge = 0;
        assert_eq!(m.step(&i, 310, 100).right, Some(vibration(2, 8, 16)));
        assert_eq!(m.step(&i, 600, 100).right, Some(feedback(1, 1)));
    }

    #[test]
    fn the_left_trigger_kicks_and_returns_to_aim() {
        let mut m = Machine::default();
        let mut i = inputs(preset::MEDIUM);
        m.step(&i, 0, 100);
        i.left_shots = 1;
        assert_eq!(m.step(&i, 10, 100).left, Some(vibration(2, 8, 22)));
        assert_eq!(m.step(&i, 200, 100).left, Some(feedback(2, 5)));
    }

    #[test]
    fn strength_setting_scales_the_rest() {
        assert_eq!(rest(&inputs(preset::HEAVY), 50), weapon(2, 7, 4));
        assert_eq!(rest(&inputs(preset::HEAVY), 10), weapon(2, 7, 1));
    }

    #[test]
    fn none_is_free() {
        assert_eq!(rest(&inputs(preset::NONE), 100), off());
    }
    #[test]
    fn half_pull_taps_an_automatic_weapon() {
        let i = inputs(preset::AUTO);
        let half = 10_000;
        assert_eq!(fire(&i, half, 1000, 1000), Fire::Press);
        assert_eq!(fire(&i, half, 1100, 1000), Fire::Release);
        assert_eq!(fire(&i, half, 1250, 1000), Fire::Press);
        assert_eq!(fire(&i, 30_000, 1100, 1000), Fire::Press);
        assert_eq!(fire(&i, 1000, 1100, 1000), Fire::Release);
    }

    #[test]
    fn the_eruptor_fires_at_the_same_point_whatever_its_charge() {
        let mut i = inputs(preset::CHARGE);
        for c in [0, 400, 980] {
            i.charge = c;
            assert_eq!(fire(&i, 15_000, 0, 0), Fire::Release);
            assert_eq!(fire(&i, 20_000, 0, 0), Fire::Press);
        }
    }

    #[test]
    fn sniper_fires_only_at_the_end_and_beams_keep_the_mapping() {
        assert_eq!(fire(&inputs(preset::SNIPER), 24_000, 0, 0), Fire::Release);
        assert_eq!(fire(&inputs(preset::SNIPER), 27_000, 0, 0), Fire::Press);
        assert_eq!(fire(&inputs(preset::BEAM), 5_000, 0, 0), Fire::Keep);
        assert_eq!(fire(&inputs(preset::NONE), 5_000, 0, 0), Fire::Keep);
        let mut e = inputs(preset::HEAVY);
        e.empty = true;
        assert_eq!(fire(&e, 5_000, 0, 0), Fire::Keep);
    }

    #[test]
    fn a_click_is_one_shot_and_a_hold_is_full_auto_on_the_mouse() {
        let i = inputs(preset::AUTO);
        assert_eq!(kbm_fire(&i, true, 1000, 1000), Fire::Press);
        assert_eq!(kbm_fire(&i, true, 1100, 1000), Fire::Release);
        assert_eq!(kbm_fire(&i, true, 1250, 1000), Fire::Press);
        assert_eq!(kbm_fire(&i, false, 1250, 0), Fire::Keep);
        assert_eq!(
            kbm_fire(&inputs(preset::HEAVY), true, 1100, 1000),
            Fire::Keep
        );
        assert_eq!(
            kbm_fire(&inputs(preset::CHARGE), true, 1100, 1000),
            Fire::Keep
        );
    }
}
