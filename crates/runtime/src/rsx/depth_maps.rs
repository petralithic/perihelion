//! Which depth buffers the draw engine treats as shadow maps:
//! sized to their own pass rather than the canvas, and freed by the shadow sweep once a later
//! map is drawn over them.
//!
//! The square rule is ported from RACiT 0032c5f (`RACACIT_Z_SQUARE`, MIT, notice in
//! `ps3recomp/LICENSE.RACiT`). A Crack in Time's shadow pool isn't always powers of two:
//! Zolar Forest has 544x544 to 640x640 maps, at addresses that move each frame as the pool
//! repacks. Each covered over a quarter of the canvas, so the canvas rule gave every address a
//! canvas-sized buffer, and the sweep (powers of two only) left them to the once-a-second
//! scan. In RACiT's heavy Zolar fights, shadow and depth memory went from 2.0 to 2.9 GB down to
//! about 0.5 GB. `RSX_ENG_Z_SQUARE=0` turns the rule off (the canvas rule again).

use std::sync::OnceLock;

/// A power-of-two map from 32 to 1024 a side, the kind the backend may draw at its own shadow
/// scale (`rsx_depth_target_scale`).
#[must_use]
pub const fn is_map(w: u32, h: u32) -> bool {
    w >= 32 && h >= 32 && w <= 1024 && h <= 1024 && w.is_power_of_two() && h.is_power_of_two()
}

/// A square map from 32 to 1024 a side, a power of two or not.
#[must_use]
pub const fn is_square_map(w: u32, h: u32) -> bool {
    w == h && w >= 32 && w <= 1024
}

/// `RSX_ENG_Z_SQUARE`: on unless it starts with `0`.
#[must_use]
pub fn square_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| knob_on(std::env::var("RSX_ENG_Z_SQUARE").ok().as_deref()))
}

/// `RSX_ENG_ZONLY_SCENE`: a depth-only pass at the scene's scale leaves its colour target without an image; on
/// unless it starts with `0`.
#[must_use]
pub fn zonly_scene_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| knob_on(std::env::var("RSX_ENG_ZONLY_SCENE").ok().as_deref()))
}

/// A knob that is on unless set to something starting with `0`.
#[must_use]
pub fn knob_on(v: Option<&str>) -> bool {
    !v.is_some_and(|s| s.starts_with('0'))
}

/// A pass of `w` x `h` keeps a depth buffer of its own size instead of the canvas's.
#[must_use]
pub const fn own_size(w: u32, h: u32, square: bool) -> bool {
    w != 0 && h != 0 && (is_map(w, h) || (square && is_square_map(w, h)))
}

/// The shadow sweep may free a `w` x `h` depth buffer that a later one was drawn over: a map,
/// a map past the memory cap (made one pixel wider, `eng_zdepth_get`) or a square map.
#[must_use]
pub const fn sweepable(w: u32, h: u32, square: bool) -> bool {
    is_map(w, h) || (square && ((w > 0 && is_map(w - 1, h)) || is_square_map(w, h)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_are_powers_of_two_from_32_to_1024() {
        assert!(is_map(32, 32) && is_map(512, 256) && is_map(1024, 1024));
        assert!(!is_map(16, 32) && !is_map(2048, 1024) && !is_map(544, 544) && !is_map(1280, 720));
    }

    #[test]
    fn zolar_squares_keep_their_own_size_with_the_rule_on() {
        for s in [544, 576, 608, 640] {
            assert!(own_size(s, s, true), "{s}");
            assert!(!own_size(s, s, false), "{s}");
        }
        assert!(own_size(512, 256, false));
        assert!(!own_size(1280, 720, true) && !own_size(960, 704, true) && !own_size(0, 0, true));
        assert!(!own_size(1088, 1088, true));
    }

    #[test]
    fn the_sweep_takes_squares_and_past_cap_maps_with_the_rule_on() {
        assert!(sweepable(512, 512, false));
        assert!(sweepable(513, 512, true) && !sweepable(513, 512, false));
        assert!(sweepable(640, 640, true) && !sweepable(640, 640, false));
        assert!(!sweepable(1280, 720, true) && !sweepable(0, 0, true));
    }

    #[test]
    fn the_knob_is_on_unless_zero() {
        assert!(knob_on(None) && knob_on(Some("1")) && knob_on(Some("")));
        assert!(!knob_on(Some("0")));
    }
}
