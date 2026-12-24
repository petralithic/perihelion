//! Which SDL controller events cellPad takes from the queue.
//!
//! cellPad reads controllers by state, but with no window nothing else reads SDL's joystick and
//! controller events, so each poll drains them (`pad_sdl_drain_events` in
//! `libs/input/cellPad.c`). Once the game's window is up, its event pump reads the queue anyway,
//! and the controller's button and stick events belong to the host UI: the Settings menu and the
//! save screen. Draining those too left a controller unable to move in either, or to open the
//! menu with the touchpad or the PS button.
//!
//! Ported from RACiT (HighDrexler/RACiT c518c58, MIT, Copyright (c) 2026 HighDrexler).

use std::sync::atomic::{AtomicBool, Ordering};

/// `SDL_JOYAXISMOTION`: the first joystick event; the joystick and controller events run up to
/// the touch events at 0x700.
pub const JOY_FIRST: u32 = 0x600;
pub const JOY_LAST: u32 = JOY_FIRST + 0xFF;
/// `SDL_CONTROLLERAXISMOTION` and `SDL_CONTROLLERBUTTONUP`: the controller's sticks and buttons.
pub const PAD_FIRST: u32 = 0x650;
pub const PAD_LAST: u32 = 0x652;

static PUMPS: AtomicBool = AtomicBool::new(false);

/// The game's window is up (`true`) or gone, and with it the host loop's event pump.
pub fn set_pumps(on: bool) {
    PUMPS.store(on, Ordering::Release);
}

pub fn pumps() -> bool {
    PUMPS.load(Ordering::Acquire)
}

/// The event type ranges, inclusive, that cellPad drains: every joystick and controller event,
/// or, with the window's pump running, all but the controller's sticks and buttons.
pub const fn drain_ranges(pumps: bool) -> &'static [(u32, u32)] {
    if pumps {
        &[(JOY_FIRST, PAD_FIRST - 1), (PAD_LAST + 1, JOY_LAST)]
    } else {
        &[(JOY_FIRST, JOY_LAST)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pump_keeps_the_controller_events() {
        assert_eq!(drain_ranges(false), &[(0x600, 0x6FF)]);
        let kept = |t: u32| {
            !drain_ranges(true)
                .iter()
                .any(|&(lo, hi)| (lo..=hi).contains(&t))
        };
        // SDL_CONTROLLERAXISMOTION, BUTTONDOWN and BUTTONUP stay; device add/remove is drained.
        assert!((0x650..=0x652).all(kept));
        assert!(!kept(0x653) && !kept(0x64F) && !kept(0x600) && !kept(0x6FF));
    }
}
