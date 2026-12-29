//! The colour targets a draw renders into, as `SET_SURFACE_COLOR_TARGET` names them.

use crate::rsx::be_proxy::backend::MAX_COLOR_TARGETS;
use crate::rsx::dispatch::ffi::Surface;

/// `CELL_GCM_SURFACE_TARGET_1`: B alone. Every other value starts at A.
const TARGET_B: u32 = 0x02;
/// `CELL_GCM_SURFACE_TARGET_MRT1` to `_MRT3`: the values from which B, C and D join A.
const JOINS: [u32; MAX_COLOR_TARGETS - 1] = [0x13, 0x17, 0x1F];

/// How many targets the draw has.
#[must_use]
#[inline]
pub fn count(s: &Surface) -> u32 {
    1 + JOINS
        .iter()
        .map(|&from| u32::from(s.color_target >= from))
        .sum::<u32>()
}

/// One target (`rsx_draw_target`): where it is and how its bytes lie there.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Target {
    pub location: u32,
    pub offset: u32,
    pub pitch: u32,
    /// `SURFACE_FORMAT`'s colour field.
    pub rsx_format: u32,
    /// `SURFACE_FORMAT`'s type: 2 is swizzled.
    pub raster: u32,
}

impl Target {
    /// The draw's target `i`, below [`count`]. All have one format and layout, as there is one
    /// `SURFACE_FORMAT` for the four.
    ///
    /// # Panics
    ///
    /// When there is no register for `i`.
    #[must_use]
    #[inline]
    pub const fn of(s: &Surface, i: usize) -> Self {
        let i = if s.color_target == TARGET_B { 1 } else { i };
        Self {
            location: s.color_location[i],
            offset: s.color_offset[i],
            pitch: s.color_pitch[i],
            rsx_format: s.color_format & 0x1F,
            raster: s.raster_type,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn targets(color_target: u32) -> Vec<Target> {
        let s = Surface {
            color_format: 8,
            raster_type: 1,
            color_offset: [0x100, 0x200, 0x300, 0x400],
            color_pitch: [64, 128, 192, 256],
            color_location: [0, 1, 0, 1],
            color_target,
            ..Surface::default()
        };
        (0..count(&s)).map(|i| Target::of(&s, i as usize)).collect()
    }

    #[test]
    fn the_selector_names_the_targets() {
        let offsets = |sel| targets(sel).iter().map(|t| t.offset).collect::<Vec<_>>();
        assert_eq!(offsets(0x01), [0x100]);
        assert_eq!(offsets(0x02), [0x200]);
        assert_eq!(offsets(0x13), [0x100, 0x200]);
        assert_eq!(offsets(0x17), [0x100, 0x200, 0x300]);
        assert_eq!(offsets(0x1F), [0x100, 0x200, 0x300, 0x400]);
    }

    /// The old engine told only the first target. With format 0 the others passed for the
    /// targets of copies: never written back, and left out when the CPU copied from them.
    #[test]
    fn every_target_of_a_set_has_its_format_and_layout() {
        for (t, i) in targets(0x1F).iter().zip(0..) {
            assert_eq!((t.rsx_format, t.raster), (8, 1), "{i}");
            assert_eq!((t.location, t.pitch), (i % 2, 64 * (i + 1)));
        }
    }
}
