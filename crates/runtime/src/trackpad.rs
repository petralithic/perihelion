//! Force Touch trackpads (Mac laptops and the Magic Trackpad) as a trigger.
//!
//! A Force Touch trackpad reports how hard a click presses: stage 1 is the normal click, stage 2
//! the deeper "force click", which the trackpad answers with its own firmer click. That is a
//! two-step trigger, so the half-pull actions of [`crate::ds_trigger`] carry over: a normal
//! click is a half pull (single aimed shots from automatic weapons, the sniper aims without
//! firing) and a force click is the full pull. The trackpad can't push back, but its haptic
//! engine can tap: a tap per shot, a soft tick each time the Sonic Eruptor's meter climbs a
//! quarter, and a firmer one when it is full, felt only while a finger is on the pad.
//!
//! `APH_TRACKPAD=0` turns it all off; trackpads without Force Touch and other mice never send
//! pressure, so they keep the plain mapping.

use crate::ds_trigger::Fire;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};

/// A haptic pattern the trackpad can play (`NSHapticFeedbackPattern`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tap {
    /// A plain tap: a shot.
    Generic = 0,
    /// A soft tick: the meter climbed a step.
    Level = 2,
    /// A firmer one: the meter is full.
    Align = 1,
}

/// The fire button's answer for a trackpad press of `stage` (0 not yet reported, 1 click,
/// 2 force click) with weapon `profile`. A normal click fires every weapon as it always did,
/// except that an automatic weapon taps out single aimed shots and the sniper only aims; a force
/// click is the full pull. `since` is when the press began (the tap rhythm starts with a shot).
pub fn fire(profile: i32, empty: bool, stage: i32, now: u64, since: u64) -> Fire {
    use crate::ds_trigger::{TAP_EVERY_MS, TAP_MS, break_point, preset};
    if empty || stage <= 0 || break_point(profile).is_none() {
        return Fire::Keep;
    }
    if stage >= 2 {
        return Fire::Press;
    }
    match profile {
        preset::AUTO if now.saturating_sub(since) % TAP_EVERY_MS < TAP_MS => Fire::Press,
        preset::AUTO | preset::SNIPER => Fire::Release,
        _ => Fire::Press,
    }
}

/// What to tap this poll, from the weapon state: a shot, or the Eruptor's meter (permille,
/// negative when unknown) crossing a quarter or reaching full.
#[derive(Default)]
pub struct Haptics {
    shots: u32,
    step: i32,
    charging: bool,
}

impl Haptics {
    pub fn step(&mut self, shots: u32, charge: i32, charging: bool) -> Option<Tap> {
        let shot = shots != self.shots;
        self.shots = shots;
        let step = if charging && charge >= 0 {
            if charge >= crate::ds_trigger::FULL {
                4
            } else {
                charge * 4 / crate::ds_trigger::FULL
            }
        } else {
            0
        };
        // Equipping the Eruptor part-charged is not the meter climbing.
        let up = charging == self.charging && step > self.step;
        self.charging = charging;
        self.step = step;
        if shot {
            Some(Tap::Generic)
        } else if up && step == 4 {
            Some(Tap::Align)
        } else if up {
            Some(Tap::Level)
        } else {
            None
        }
    }
}

static STAGE: AtomicI32 = AtomicI32::new(0);
/// A pressure event has been seen: this pointer is a Force Touch trackpad.
static FORCE: AtomicBool = AtomicBool::new(false);
/// A pressure event arrived during the current press: only then is the press the trackpad's
/// (a fire key or a plain mouse on a Mac with a Force Touch pad keeps the mouse's gate).
static PRESS: AtomicBool = AtomicBool::new(false);

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("APH_TRACKPAD").is_ok_and(|v| v.starts_with('0')))
}

/// The fire button's answer for a Force
/// Touch trackpad ([`fire`]): 0 release, 1 keep, 2 press, or -1 when there is no Force Touch
/// trackpad (or it is turned off), so the caller uses the mouse's gate instead. Called every
/// poll; a released button clears the stage, so a press that ended while the app was in the
/// background is not read again. One caller (the pad poll thread) owns `SINCE`.
pub fn trackpad_fire(held: bool, now_ms: u64) -> i32 {
    static SINCE: AtomicU64 = AtomicU64::new(0);
    if !enabled() || !FORCE.load(Ordering::Relaxed) {
        return -1;
    }
    if !held {
        STAGE.store(0, Ordering::Relaxed);
        SINCE.store(0, Ordering::Relaxed);
        return if PRESS.swap(false, Ordering::Relaxed) {
            1
        } else {
            -1
        };
    }
    if !PRESS.load(Ordering::Relaxed) {
        return -1;
    }
    if SINCE.load(Ordering::Relaxed) == 0 {
        SINCE.store(now_ms.max(1), Ordering::Relaxed);
    }
    let (profile, _, _) = crate::ds_trigger::weapon_state();
    match fire(
        profile,
        crate::ds_trigger::weapon_empty(),
        STAGE.load(Ordering::Relaxed),
        now_ms,
        SINCE.load(Ordering::Relaxed),
    ) {
        Fire::Release => 0,
        Fire::Keep => 1,
        Fire::Press => 2,
    }
}

/// `void aph_trackpad_poll(void)`: once a frame from the window event pump. AppKit's monitor
/// and haptics are main-thread APIs, so a call from any other thread does nothing. Installs the pressure listener the first time and plays the taps the weapon state asks for.
#[unsafe(no_mangle)]
pub extern "C" fn aph_trackpad_poll() {
    #[cfg(target_os = "macos")]
    if enabled() {
        mac::poll();
    }
}

#[cfg(target_os = "macos")]
mod mac {
    use super::{FORCE, Haptics, PRESS, STAGE, Tap};
    use objc2::MainThreadMarker;
    use objc2_app_kit::{
        NSEvent, NSEventMask, NSHapticFeedbackManager, NSHapticFeedbackPattern,
        NSHapticFeedbackPerformanceTime, NSHapticFeedbackPerformer,
    };
    use std::cell::RefCell;
    use std::ptr::NonNull;
    use std::sync::atomic::Ordering;

    // Only the main thread gets here, so this is the one state.
    thread_local! {
        static STATE: RefCell<Option<Haptics>> = const { RefCell::new(None) };
    }

    pub fn poll() {
        if MainThreadMarker::new().is_none() {
            return;
        }
        STATE.with_borrow_mut(|s| {
            let h = s.get_or_insert_with(|| {
                install();
                Haptics::default()
            });
            let (profile, charge, shots) = crate::ds_trigger::weapon_state();
            let tap = h.step(shots, charge, profile == crate::ds_trigger::preset::CHARGE);
            if let Some(t) = tap
                && FORCE.load(Ordering::Relaxed)
                && STAGE.load(Ordering::Relaxed) > 0
            {
                play(t);
            }
        });
    }

    fn install() {
        let block = block2::RcBlock::new(|ev: NonNull<NSEvent>| -> *mut NSEvent {
            // SAFETY: AppKit hands the monitor a live event for the call.
            let e = unsafe { ev.as_ref() };
            STAGE.store(i32::try_from(e.stage()).unwrap_or(0), Ordering::Relaxed);
            FORCE.store(true, Ordering::Relaxed);
            if e.stage() > 0 {
                PRESS.store(true, Ordering::Relaxed);
            }
            ev.as_ptr()
        });
        // SAFETY: called on the main thread (checked in `poll`); the monitor lives for the whole run, so the
        // returned token is leaked on purpose.
        let token = unsafe {
            NSEvent::addLocalMonitorForEventsMatchingMask_handler(NSEventMask::Pressure, &block)
        };
        std::mem::forget(token);
    }

    fn play(t: Tap) {
        let p = match t {
            Tap::Generic => NSHapticFeedbackPattern::Generic,
            Tap::Level => NSHapticFeedbackPattern::LevelChange,
            Tap::Align => NSHapticFeedbackPattern::Alignment,
        };
        let performer = NSHapticFeedbackManager::defaultPerformer();
        performer.performFeedbackPattern_performanceTime(p, NSHapticFeedbackPerformanceTime::Now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_click_fires_as_before_and_only_automatics_and_the_sniper_hold_back() {
        use crate::ds_trigger::preset;
        for p in [
            preset::LIGHT,
            preset::MEDIUM,
            preset::HEAVY,
            preset::THROW,
            preset::DEPLOY,
            preset::CHARGE,
        ] {
            assert_eq!(fire(p, false, 1, 500, 1), Fire::Press, "profile {p}");
            assert_eq!(fire(p, false, 2, 500, 1), Fire::Press, "profile {p}");
        }
        assert_eq!(fire(preset::SNIPER, false, 1, 500, 1), Fire::Release);
        assert_eq!(fire(preset::SNIPER, false, 2, 500, 1), Fire::Press);
        // An automatic taps: a shot at the start of each beat, then a pause.
        assert_eq!(fire(preset::AUTO, false, 1, 10, 10), Fire::Press);
        assert_eq!(fire(preset::AUTO, false, 1, 110, 10), Fire::Release);
        assert_eq!(fire(preset::AUTO, false, 1, 265, 10), Fire::Press);
        assert_eq!(fire(preset::AUTO, false, 2, 110, 10), Fire::Press);
        // Before the first pressure event, out of ammo, or a beam: the plain mapping.
        assert_eq!(fire(preset::AUTO, false, 0, 110, 10), Fire::Keep);
        assert_eq!(fire(preset::AUTO, true, 1, 110, 10), Fire::Keep);
        assert_eq!(fire(preset::BEAM, false, 1, 110, 10), Fire::Keep);
    }

    #[test]
    fn taps_for_shots_and_each_quarter_of_the_meter() {
        let mut h = Haptics::default();
        assert_eq!(h.step(0, 0, true), None);
        assert_eq!(h.step(0, 260, true), Some(Tap::Level));
        assert_eq!(h.step(0, 300, true), None);
        assert_eq!(h.step(0, 960, true), Some(Tap::Align));
        assert_eq!(h.step(1, 0, true), Some(Tap::Generic));
        assert_eq!(h.step(1, 500, false), None);
        // Equipping the Eruptor part-charged is silent; the next quarter ticks.
        assert_eq!(h.step(1, 600, true), None);
        assert_eq!(h.step(1, 760, true), Some(Tap::Level));
    }
}
