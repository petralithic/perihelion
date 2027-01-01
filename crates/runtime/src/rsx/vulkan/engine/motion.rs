//! The frame's motion in one image, for a draw that reads `rsx_motion` ([`motion`]).

use super::Engine;
use super::bound::Bindings;
use super::screens::{Passes, Screens};
use crate::rsx::motion;
use ash::vk;

#[derive(Default)]
pub struct Motion {
    pub(super) screens: Screens,
    /// The frame it was last made in, as the history counts them.
    made_in: Option<u32>,
}

impl Engine {
    /// The image, made by the frame's first draw that reads it, as large as its texture 0. None without a
    /// program for it, or when it can't be made.
    ///
    /// # Safety
    /// What `b` points to is readable, and its objects live.
    pub(super) unsafe fn motion_image(&mut self, b: &mut Bindings, frame: u32) -> Option<u32> {
        let there = self.inputs.motion.screens.result();
        if self.inputs.motion.made_in == Some(frame) && there != 0 {
            return Some(there);
        }
        let program = motion::program()?;
        let scene = (b.units & 1 != 0).then_some(b.textures[0])?;
        if self.sampled_view(scene) == vk::ImageView::null() {
            return None;
        }
        let size = self.objects.at(scene).size;
        // Its program reads the draws' own.
        self.motion_read();
        let passes = Passes {
            name: "motion image",
            format: (vk::Format::R16G16_SFLOAT, 4),
            programs: &[program],
        };
        let mut screens = std::mem::take(&mut self.inputs.motion.screens);
        // SAFETY: the caller's contract.
        let result = unsafe { self.run_screens(&mut screens, &passes, size, b) };
        self.inputs.motion.screens = screens;
        self.inputs.motion.made_in = result.map(|_| frame);
        result
    }
}
