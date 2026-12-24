//! How many samples a pixel of an antialiased surface is drawn at.
//!
//! `SURFACE_FORMAT` bits 12-15 name the antialias mode. In guest memory such a surface holds
//! its samples side by side: a two-sample one (mode 3, `DIAGONAL_CENTERED_2`) is twice as wide
//! as its pixels, a four-sample one (4 and 5) twice as wide and twice as high. The game reads
//! that memory as an ordinary texture of that size and averages the samples itself, with one
//! fetch a pixel through the texture unit's convolution filter ([`resolves`]).
//!
//! The four-sample modes are always drawn at their grid. The two-sample mode costs about twice
//! the scene's pixels, so it is a setting (`APH_MSAA`, off by default): off, the scene is drawn
//! at one sample a pixel and the game's resolve averages that pixel with itself.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// The two-sample mode.
const DIAGONAL_CENTERED_2: u32 = 3;

/// What the setting asks for, and what the frame being drawn uses.
static WANTED: AtomicU32 = AtomicU32::new(0);
static ACTIVE: AtomicU32 = AtomicU32::new(0);

/// Samples a pixel along x and y for a `SURFACE_FORMAT` value.
#[must_use]
pub const fn grid(surface_format: u32, two_samples: bool) -> (u32, u32) {
    match (surface_format >> 12) & 0xF {
        DIAGONAL_CENTERED_2 if two_samples => (2, 1),
        4 | 5 => (2, 2),
        _ => (1, 1),
    }
}

/// Sets the option. The next frame uses it.
pub fn set(on: bool) {
    WANTED.store(u32::from(on), Relaxed);
}

/// Between two frames: the frame about to start draws as the option says. A change inside a
/// frame would split one scene over targets of two sizes. Says whether it changed.
pub fn new_frame() -> bool {
    let now = WANTED.load(Relaxed);
    ACTIVE.swap(now, Relaxed) != now
}

/// Whether the frame being drawn uses two samples.
#[must_use]
pub fn active() -> bool {
    ACTIVE.load(Relaxed) != 0
}

/// Whether a target of `w` x `h` guest pixels is a scene drawn at its two samples: twice as wide
/// as the frame's other passes, whose shape (at most 16:9 for a PS3 frame) it exceeds.
#[must_use]
pub fn is_wide(w: u32, h: u32) -> bool {
    active() && w > 2 * h
}

/// `int rsx_msaa_is_wide(uint32_t w, uint32_t h)`: [`is_wide`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_msaa_is_wide(w: u32, h: u32) -> std::ffi::c_int {
    is_wide(w, h).into()
}

/// Whether a unit with this `SET_TEXTURE_FILTER` value resolves two-sample targets: its
/// minification (bits 16-18) or magnification (bits 24-26) filter is the convolution one.
///
/// The RSX then weighs samples round the fetched point (quincunx for the scene's resolve). It
/// keeps a pixel's samples at its centre and a corner; ours are side by side inside the pixel,
/// and the point is halfway between them, so a linear fetch is their average with no blur
/// from the pixels around. As nearest it would throw one of them away.
#[must_use]
pub const fn resolves(filter: u32, two_samples: bool) -> bool {
    two_samples && ((filter >> 16) & 7 == 7 || (filter >> 24) & 7 == 4)
}

/// `int rsx_msaa_resolves(uint32_t filter)`: [`resolves`] for the frame being drawn.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_msaa_resolves(filter: u32) -> std::ffi::c_int {
    resolves(filter, active()).into()
}

/// `uint32_t rsx_msaa_grid(uint32_t surface_format)`: samples a pixel for the frame being
/// drawn, x in bits 0-7 and y in bits 8-15.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_msaa_grid(surface_format: u32) -> u32 {
    let (x, y) = grid(surface_format, active());
    x | y << 8
}

/// `int rsx_msaa_new_frame(void)`: [`new_frame`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_msaa_new_frame() -> std::ffi::c_int {
    new_frame().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_two_sample_mode_follows_the_setting() {
        // The scene's own format: A8R8G8B8, Z24S8, linear, mode 3.
        assert_eq!(grid(0x3148, false), (1, 1));
        assert_eq!(grid(0x3148, true), (2, 1));
        for on in [false, true] {
            assert_eq!(grid(0x0148, on), (1, 1));
            assert_eq!(grid(0x4148, on), (2, 2));
            assert_eq!(grid(0x5148, on), (2, 2));
        }
    }

    #[test]
    fn the_convolution_filter_resolves() {
        // The scene's resolve: convolution both ways, quincunx. Then nearest, and linear.
        assert!(resolves(0x0407_2000, true));
        assert!(!resolves(0x0407_2000, false));
        assert!(!resolves(0x0101_2000, true));
        assert!(!resolves(0x0202_2000, true));
    }

    #[test]
    fn a_change_waits_for_the_next_frame() {
        new_frame();
        let before = active();
        set(!before);
        assert_eq!(active(), before);
        assert!(new_frame() && !new_frame());
        assert_eq!(active(), !before);
        set(before);
        new_frame();
    }
}
