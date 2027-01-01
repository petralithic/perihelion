//! The depth-bounds test on a backend without one (Metal).
//!
//! A fragment survives only where the depth already stored at its pixel lies between two bounds; its
//! own depth plays no part. Deferred renderers bound their light volumes with it. The fragment
//! program does the test here: a copy of the depth buffer, taken before the draw, goes on a unit
//! the program does not sample, and `rsx_fp_apply_depth_bounds` reads it and discards. Not with the
//! dynamic texture modes, whose constants take that place.

use super::Drawing;
use super::memory::{guest, world};
use crate::rsx::dispatch::Rsx;
use crate::rsx::draw::render_state::RenderState;
use crate::rsx::draw::watched::Watched;

const MIN: u32 = 0x384;
const MAX: u32 = 0x388;

/// What the pipeline, the units and the constants need for such a draw.
#[derive(Clone, Copy, Debug)]
pub(super) struct Bounds {
    pub unit: u32,
    /// The copy.
    pub handle: u32,
    pub range: [f32; 2],
}

/// The registers' bounds, raw.
pub(super) const fn raw(rsx: &Rsx) -> [f32; 2] {
    [f32::from_bits(rsx.reg(MIN)), f32::from_bits(rsx.reg(MAX))]
}

/// The bounds as the hardware clamps them, NaN to 0, or None when they let every depth pass.
fn limited([least, most]: [f32; 2]) -> Option<[f32; 2]> {
    let clamp = |v: f32| if v > 0.0 { v.min(1.0) } else { 0.0 };
    let range = [clamp(least), clamp(most)];
    (range[0] > 0.0 || range[1] < 1.0).then_some(range)
}

impl Drawing {
    /// The copy and the unit for this draw, if it needs them.
    pub(super) fn bounds(
        &mut self,
        rsx: &Rsx,
        state: &RenderState,
        depth: Option<usize>,
    ) -> Option<Bounds> {
        let be = self.be;
        if state.depth_bounds_test == 0
            || self.options.dynamic
            || !self.options.bounds
            || be.set_depth_bounds.is_some()
            || be.depth_snapshot.is_none()
        {
            return None;
        }
        let depth = depth?;
        let range = limited(raw(rsx))?;
        // The built-in pair has no test to add.
        let (_, program) = self.shaders.programs.pair()?;
        let Some(unit) = self.shaders.pipelines.free_unit(program, rsx, be) else {
            if self.said.bounds.say(4) {
                eprintln!(
                    "[rsx engine] depth bounds {:.4}..{:.4} not applied: no free texture unit",
                    range[0], range[1]
                );
            }
            return None;
        };
        let guest = guest();
        let mut mem = Watched(&guest);
        let world = world(be, &mut mem, self.frames);
        let handle = self.held.bounds_copy(&world, depth)?;
        Some(Bounds {
            unit,
            handle,
            range,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_that_let_all_pass_are_none() {
        assert_eq!(limited([0.0, 1.0]), None);
        assert_eq!(limited([-3.0, 7.0]), None);
        assert_eq!(limited([f32::NAN, 1.0]), None);
        assert_eq!(limited([0.25, 2.0]), Some([0.25, 1.0]));
        assert_eq!(limited([0.0, f32::NAN]), Some([0.0, 0.0]));
    }
}
