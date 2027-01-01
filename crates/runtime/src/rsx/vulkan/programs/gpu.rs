//! The attached device and the open caches as the pairs' [`Maker`].

use super::shaders::Stage;
use super::{Ahead, Cache, Maker};
use crate::rsx::shader_cache::{self, Id};
use crate::rsx::shader_keys;
use crate::rsx::vulkan::batches::{self, Garbage};
use crate::rsx::vulkan::lists::ffi as lists;
use crate::rsx::vulkan::lists::variants::Variant;
use crate::rsx::vulkan::pipelines::{self, Pipelines, prewarm};
use ash::vk::{self, Handle};
use std::ffi::CStr;
use std::sync::{Arc, Mutex, PoisonError};

pub struct Gpu {
    at: Arc<Pipelines>,
    /// A builder's own each: a driver locks one for a whole compile, and a look in the main one
    /// waited all of them out. Empty when no file is kept: nothing would ever read them, and each
    /// held every pipeline its builder made.
    caches: Vec<vk::PipelineCache>,
    /// By half floats and targets. Any with the same ones is compatible with a draw's.
    passes: Mutex<[[vk::RenderPass; pipelines::TARGETS + 1]; 2]>,
}

impl Gpu {
    /// With caches for up to `threads` builders, and how many can run.
    pub fn new(at: Arc<Pipelines>, threads: u32) -> (Self, u32) {
        let mut caches = Vec::new();
        let mut run = threads;
        if pipelines::on_disk() {
            let info = vk::PipelineCacheCreateInfo::default();
            caches.extend((0..threads).map_while(|_| {
                // SAFETY: the device is live while `at` is open.
                unsafe { at.device().create_pipeline_cache(&info, None) }.ok()
            }));
            run = caches.len() as u32;
        }
        let gpu = Self {
            at,
            caches,
            passes: Mutex::default(),
        };
        (gpu, run)
    }

    fn pass(&self, v: &Variant) -> Result<vk::RenderPass, vk::Result> {
        let (floats, targets) = (v.target_format != 0, v.targets as usize);
        let mut passes = self.passes.lock().unwrap_or_else(PoisonError::into_inner);
        let pass = passes[usize::from(floats)]
            .get_mut(targets)
            .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
        if pass.is_null() {
            // SAFETY: the device is live while this is.
            *pass = unsafe { self.at.pass(targets, floats, false, 0) }?;
        }
        Ok(*pass)
    }
}

impl Maker for Gpu {
    fn is_cached(&self, hlsl: &CStr, stage: Stage, words: &mut [u32]) -> bool {
        matches!(
            shader_cache::cached(hlsl.to_bytes(), stage as i32, words),
            Some(Ok(_))
        )
    }

    fn shader(&self, hlsl: &CStr, stage: Stage, words: &mut [u32]) -> Result<(u64, Id), String> {
        let n = shader_cache::translated(hlsl, stage as i32, words)?;
        let words = &words[..n];
        // SAFETY: the device is live while this is, and these are the translator's words.
        let module = unsafe { self.at.module(words) }.map_err(|e| e.to_string())?;
        Ok((module.as_raw(), Id::of(words)))
    }

    fn pipeline(&self, v: &Variant, modules: [u64; 2], cache: Cache) -> Result<u64, vk::Result> {
        let pass = self.pass(v)?;
        let none = vk::PipelineCreateFlags::empty();
        let (cache, flags) = match cache {
            Cache::Worker(i) => (self.caches.get(i).copied().unwrap_or_default(), none),
            Cache::Main => (self.at.cache(), none),
            Cache::MainAlone => (
                self.at.cache(),
                vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
            ),
        };
        let modules = modules.map(vk::ShaderModule::from_raw);
        // SAFETY: all of them are the device's, live while this is; the pass has the variant's
        // targets, and a `Shape` makes only valid ones.
        unsafe { self.at.build(v, modules, pass, flags, cache) }.map(Handle::as_raw)
    }

    fn ahead(&self, v: &Variant) -> Ahead {
        let key = v.key();
        match self.at.take(key) {
            prewarm::Take::Building => return Ahead::Building,
            prewarm::Take::Ready(p) => {
                return Ahead::Ready {
                    pipeline: p.as_raw(),
                    listed: true,
                };
            }
            prewarm::Take::None => {}
        }
        match shader_keys::take(key) {
            shader_keys::Take::Building => Ahead::Building,
            shader_keys::Take::Ready(pipeline) => Ahead::Ready {
                pipeline,
                listed: false,
            },
            shader_keys::Take::None => Ahead::None,
        }
    }

    fn made(&self, v: &Variant, compiled: bool) {
        lists::add_variant(v);
        if compiled {
            self.at.changed();
        }
    }

    fn destroy_shader(&self, module: u64) {
        // SAFETY: one of `shader`'s, and no pipeline is being created with it.
        unsafe {
            self.at
                .device()
                .destroy_shader_module(vk::ShaderModule::from_raw(module), None);
        }
    }

    fn destroy_pipeline(&self, pipeline: u64) {
        // SAFETY: one of `pipeline`'s that no batch uses.
        unsafe {
            self.at
                .device()
                .destroy_pipeline(vk::Pipeline::from_raw(pipeline), None);
        }
    }

    fn retire(&self, pipeline: u64) {
        if batches::defer(Garbage::Pipeline(vk::Pipeline::from_raw(pipeline))).is_err() {
            self.destroy_pipeline(pipeline);
        }
    }

    fn frame(&self, more: bool) -> bool {
        let others = if more { &self.caches[..] } else { &[] };
        // SAFETY: the caches are the device's, and only this merges them.
        unsafe { self.at.frame(others) }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let device = self.at.device();
        let passes = self
            .passes
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        // SAFETY: the device is live, and the last user of these is gone.
        unsafe {
            for c in self.caches.drain(..) {
                device.destroy_pipeline_cache(c, None);
            }
            for pass in passes.as_flattened() {
                device.destroy_render_pass(*pass, None);
            }
        }
    }
}
