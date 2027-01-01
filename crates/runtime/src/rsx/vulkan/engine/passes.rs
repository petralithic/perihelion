//! The draws' render passes, made on first use.

use crate::rsx::vulkan::pipelines::TARGETS;
use ash::vk;

/// Which pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Pass {
    /// Colour targets, 1 to 4.
    pub targets: u32,
    /// Their format: 0 RGBA8, 1 half floats.
    pub floats: u32,
    /// The colours are left undefined.
    pub depth_only: u32,
    /// What it clears as it begins, `pipelines::clears`' bits.
    pub clear: u32,
}

const CLEARS: usize = 256;

impl Pass {
    fn place(self) -> Option<usize> {
        let [targets, floats, depth_only, clear] =
            [self.targets, self.floats, self.depth_only, self.clear].map(|n| n as usize);
        let is = (1..=TARGETS).contains(&targets) && floats < 2 && depth_only < 2 && clear < CLEARS;
        is.then(|| (((targets - 1) * 2 + floats) * 2 + depth_only) * CLEARS + clear)
    }
}

/// Every pass there can be, null until it is made.
pub struct Passes(Box<[vk::RenderPass]>);

impl Default for Passes {
    fn default() -> Self {
        Self(vec![vk::RenderPass::null(); TARGETS * 2 * 2 * CLEARS].into())
    }
}

impl Passes {
    /// It, by `make` when there is none yet; null when it can't be made.
    pub fn get(
        &mut self,
        pass: Pass,
        make: impl FnOnce(Pass) -> Option<vk::RenderPass>,
    ) -> vk::RenderPass {
        let Some(at) = pass.place().and_then(|i| self.0.get_mut(i)) else {
            return vk::RenderPass::null();
        };
        if *at == vk::RenderPass::null() {
            *at = make(pass).unwrap_or_default();
        }
        *at
    }

    /// Those there are.
    pub fn made(&self) -> impl Iterator<Item = vk::RenderPass> {
        let made = |p: &vk::RenderPass| *p != vk::RenderPass::null();
        self.0.iter().copied().filter(made)
    }
}
