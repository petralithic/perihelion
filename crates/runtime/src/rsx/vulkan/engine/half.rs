//! The half-resolution passes before a draw that reads `rsx_fx_half` ([`fx_half`]): a downsample of the draw's
//! texture 1 into an image of half its size, then a pass over that into another.

use super::Engine;
use super::bound::Bindings;
use super::screens::Passes;
use crate::rsx::fx_half::{self, Plan};
use ash::vk;

impl Engine {
    /// The passes' result, after running them when [`fx_half`] says to. None when they aren't wanted or can't
    /// run.
    ///
    /// # Safety
    /// What `b` points to is readable, and its objects live.
    pub(super) unsafe fn half_passes(&mut self, b: &mut Bindings) -> Option<u32> {
        match fx_half::plan() {
            Plan::None => return None,
            Plan::Bind => {
                let there = self.inputs.half.result();
                return (there != 0).then_some(there);
            }
            Plan::Run => {}
        }
        let from = (b.units & 2 != 0).then_some(b.textures[1])?;
        if self.sampled_view(from) == vk::ImageView::null() {
            return None;
        }
        let size = self.objects.at(from).size.map(|v| v.div_ceil(2));
        let passes = Passes {
            name: "half-resolution passes",
            format: (vk::Format::R16G16B16A16_SFLOAT, 8),
            programs: &fx_half::programs()?,
        };
        let mut half = std::mem::take(&mut self.inputs.half);
        // SAFETY: the caller's contract.
        let result = unsafe { self.run_screens(&mut half, &passes, size, b) };
        self.inputs.half = half;
        result
    }
}
