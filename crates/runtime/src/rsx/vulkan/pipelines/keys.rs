//! The renderer's side of the shader keys ([`crate::rsx::shader_keys`]): a first play's programs,
//! found in the game's memory from a shipped list that names them by hash, made into text, SPIR-V,
//! modules and the listed variants before they are drawn. A draw that first needs one takes it; on a
//! new profile compiling it there was a 30 to 100 ms frame each time a new area came into view.
//! `RSX_SHADER_KEYS=0` is off.

use super::Pipelines;
use crate::rsx::draw::programs::text::{Inputs, VERSION};
use crate::rsx::shader_cache::{Id, translated};
use crate::rsx::shader_keys::{self, Renderer};
use crate::rsx::vulkan::lists::regen::{room, texts};
use crate::rsx::vulkan::lists::variants::{BYTES, Variant};
use ash::vk::{self, Handle};
use std::sync::Arc;

struct Keys(Arc<Pipelines>);

/// Starts them, once the start's pre-warm is set up.
pub(super) fn start(p: &Arc<Pipelines>) {
    let base = crate::vm::base();
    if !super::prepare::wanted() && !base.is_null() {
        // SAFETY: the guest's memory stays mapped for the process's life.
        unsafe {
            shader_keys::start(
                Box::new(Keys(Arc::clone(p))),
                size_of::<Inputs>() as u32,
                BYTES as u32,
                base,
            );
        }
    }
}

fn variant(bytes: &[u8]) -> Option<Variant> {
    Some(Variant::from_bytes(bytes.try_into().ok()?))
}

impl Renderer for Keys {
    #[cfg(test)]
    fn regions(&self, _: &mut [u32; 64]) -> usize {
        0
    }

    #[cfg(not(test))]
    fn regions(&self, pairs: &mut [u32; 64]) -> usize {
        crate::rsx::gcm::capture::ranges(pairs)
    }

    /// The text exactly as a draw's pipeline gets it for these inputs, so its SPIR-V is what the
    /// draw will ask for.
    fn translate(&self, inputs: &[u8], vp: &[u8], fp: &[u8]) -> Option<([Id; 2], [u64; 2])> {
        if inputs.len() != size_of::<Inputs>() {
            return None;
        }
        // SAFETY: as long as the struct, which is integers; read unaligned.
        let inputs = unsafe { inputs.as_ptr().cast::<Inputs>().read_unaligned() };
        if inputs.version != VERSION || inputs.fixed == 0 && (vp.is_empty() || fp.is_empty()) {
            return None;
        }
        let texts = texts(&inputs, vp, fp)?;
        let mut words = room();
        let mut one = |stage: usize| {
            let n = translated(&texts[stage], stage as i32, &mut words).ok()?;
            let words = words.get(..n).filter(|w| !w.is_empty())?;
            // SAFETY: the device lives until the keys are stopped.
            let module = unsafe { self.0.builder.module(words) }.ok()?;
            Some((Id::of(words), module.as_raw()))
        };
        let (vs, vertex) = one(0)?;
        let Some((fs, fragment)) = one(1) else {
            self.destroy_modules([vertex, 0]);
            return None;
        };
        Some(([vs, fs], [vertex, fragment]))
    }

    fn variant(&self, listed: &[u8], programs: [Id; 2]) -> Option<(u64, Vec<u8>)> {
        let v = variant(listed)?.with_programs(programs);
        let key = v.key();
        let ours = v.is_valid(self.0.builder.clamps) && !self.0.warm.keeps(key);
        ours.then(|| (key, v.bytes().to_vec()))
    }

    fn build(&self, bytes: &[u8], modules: [u64; 2]) -> Option<u64> {
        let v = variant(bytes)?;
        let (b, none) = (&self.0.builder, vk::PipelineCreateFlags::empty());
        let modules = modules.map(vk::ShaderModule::from_raw);
        let _building = self.0.cache.building.read();
        // SAFETY: the device lives until the keys are stopped; the modules are `translate`'s, and
        // the variant is one `variant` found valid.
        unsafe {
            let pass = b
                .pass(v.targets as usize, v.target_format != 0, false, 0)
                .ok()?;
            let made = b.build(&v, modules, pass, none, self.0.cache.handle);
            b.device.destroy_render_pass(pass, None);
            made.ok().map(Handle::as_raw)
        }
    }

    fn destroy_pipeline(&self, pipeline: u64) {
        // SAFETY: one of `build`'s that no draw took.
        unsafe {
            self.0
                .builder
                .device
                .destroy_pipeline(vk::Pipeline::from_raw(pipeline), None);
        }
    }

    fn destroy_modules(&self, modules: [u64; 2]) {
        for m in modules {
            // SAFETY: one of `translate`'s or null, and no pipeline is being created with it.
            unsafe {
                self.0
                    .builder
                    .device
                    .destroy_shader_module(vk::ShaderModule::from_raw(m), None);
            }
        }
    }

    fn busy(&self) -> bool {
        self.0.load.is_busy()
    }
}
