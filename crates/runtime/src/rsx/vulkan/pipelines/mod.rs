//! The game's pipelines: what one is built from ([`Builder`]), the driver's cache of them on disk
//! ([`cache`]), and the threads that build listed ones before a draw needs them: this start's
//! ([`prewarm`]), the first play's from the shipped shader keys ([`keys`]) and the launcher's
//! "Prepare shaders" ([`prepare`]).

pub mod cache;
pub mod ffi;
pub mod keys;
pub mod prepare;
pub mod prewarm;

#[cfg(test)]
mod tests;

pub(super) use cache::{on_disk, sibling};

use super::lists::variants::{MAX_WORDS, Variant};
use super::programs::Load;
use crate::rsx::shader_cache::{Id, Programs};
use ash::vk;
use std::sync::{Arc, PoisonError, RwLock};

/// The most colour targets of a pass.
pub(super) const TARGETS: usize = 4;

/// Everything here, from [`Pipelines::open`] until [`close`].
pub struct Pipelines {
    builder: Builder,
    cache: cache::Cache,
    warm: prewarm::Prewarm,
    /// While draws need pipelines, the threads here hold off.
    pub(super) load: Arc<Load>,
}

static OPEN: RwLock<Option<Arc<Pipelines>>> = RwLock::new(None);

/// The ones open. Any thread.
pub(super) fn current() -> Option<Arc<Pipelines>> {
    OPEN.read().unwrap_or_else(PoisonError::into_inner).clone()
}

/// Stops the threads and destroys what no draw took. No draw is building one.
fn close() {
    crate::rsx::shader_keys::stop();
    let open = OPEN.write().unwrap_or_else(PoisonError::into_inner).take();
    if let Some(p) = open {
        p.warm.close(&p.builder.device);
        p.cache.close(&p.builder.device);
    }
    super::lists::ffi::close();
}

/// `NAME`'s value when it has one that isn't empty.
pub(super) fn setting(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

impl Pipelines {
    pub(super) const fn device(&self) -> &ash::Device {
        &self.builder.device
    }

    /// Programs may read cube maps.
    pub(super) const fn has_cubes(&self) -> bool {
        self.builder.cubes
    }

    /// The driver's cache, null for none.
    pub(super) const fn cache(&self) -> vk::PipelineCache {
        self.cache.handle
    }

    /// A pipeline was built that the cache's file may lack.
    pub(super) fn changed(&self) {
        self.cache.changed();
    }

    /// A draw's first need of the variant with this key.
    pub(super) fn take(&self, key: u64) -> prewarm::Take {
        self.warm.take(key)
    }

    /// [`Builder::pass`].
    ///
    /// # Safety
    /// As there.
    pub(super) unsafe fn pass(
        &self,
        targets: usize,
        floats: bool,
        depth_only: bool,
        clear: u32,
    ) -> Result<vk::RenderPass, vk::Result> {
        // SAFETY: the caller's contract.
        unsafe { self.builder.pass(targets, floats, depth_only, clear) }
    }

    /// [`Builder::module`].
    ///
    /// # Safety
    /// As there.
    pub(super) unsafe fn module(&self, words: &[u32]) -> Result<vk::ShaderModule, vk::Result> {
        // SAFETY: the caller's contract.
        unsafe { self.builder.module(words) }
    }

    /// [`Builder::build`].
    ///
    /// # Safety
    /// As there.
    pub(super) unsafe fn build(
        &self,
        v: &Variant,
        modules: [vk::ShaderModule; 2],
        pass: vk::RenderPass,
        flags: vk::PipelineCreateFlags,
        cache: vk::PipelineCache,
    ) -> Result<vk::Pipeline, vk::Result> {
        // SAFETY: the caller's contract.
        unsafe { self.builder.build(v, modules, pass, flags, cache) }
    }
}

/// What every pipeline and pass is made with.
pub struct Builder {
    device: ash::Device,
    layout: vk::PipelineLayout,
    depth: vk::Format,
    /// The GPU has depth clamping.
    clamps: bool,
    /// The shading rate is dynamic (`VK_KHR_fragment_shading_rate`).
    rates: bool,
    /// The layout has cube units. A GPU with few sampled images leaves them out.
    cubes: bool,
    /// `RSX_PIPELINE_SALT=<n>` (tests only): a specialization constant no shader declares, so the
    /// driver's own shader cache misses as after a driver update. It changes nothing drawn.
    salt: u32,
}

/// What a pass clears or drops when it starts, beside a bit for each colour target.
mod clears {
    pub const DEPTH: u32 = 1 << 4;
    pub const STENCIL: u32 = 1 << 5;
    /// The depth is the scratch one, which no pass hands on to another: it starts at the far plane
    /// and is not stored.
    pub const SCRATCH: u32 = 1 << 6;
    /// Nothing reads the stencil.
    pub const NO_STENCIL: u32 = 1 << 7;
}

const fn constant(factor: u32) -> bool {
    let factor = factor as i32;
    factor >= vk::BlendFactor::CONSTANT_COLOR.as_raw()
        && factor <= vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA.as_raw()
}

const fn raw(v: u32) -> i32 {
    v.cast_signed()
}

fn stencil(s: &[u32; 6]) -> vk::StencilOpState {
    vk::StencilOpState {
        fail_op: vk::StencilOp::from_raw(raw(s[0])),
        pass_op: vk::StencilOp::from_raw(raw(s[1])),
        depth_fail_op: vk::StencilOp::from_raw(raw(s[2])),
        compare_op: vk::CompareOp::from_raw(raw(s[3])),
        compare_mask: s[4],
        write_mask: s[5],
        reference: 0, // dynamic
    }
}

impl Builder {
    /// A pass with `targets` colour targets, half floats when `floats`, and the depth. `depth_only`
    /// leaves the colours undefined; `clear` is [`clears`]' bits.
    ///
    /// # Safety
    /// The device is live.
    unsafe fn pass(
        &self,
        targets: usize,
        floats: bool,
        depth_only: bool,
        clear: u32,
    ) -> Result<vk::RenderPass, vk::Result> {
        use vk::{AttachmentLoadOp as Load, AttachmentStoreOp as Store};
        let load = |clears: bool| if clears { Load::CLEAR } else { Load::LOAD };
        let layout = vk::ImageLayout::GENERAL;
        let attachment = |format| {
            vk::AttachmentDescription::default()
                .format(format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .stencil_load_op(Load::LOAD)
                .stencil_store_op(Store::STORE)
                .initial_layout(layout)
                .final_layout(layout)
        };
        let format = if floats {
            vk::Format::R16G16B16A16_SFLOAT
        } else {
            vk::Format::R8G8B8A8_UNORM
        };
        let has = |bit| clear & bit != 0;
        let mut all: Vec<_> = (0..targets)
            .map(|i| {
                let a = attachment(format);
                if depth_only {
                    a.load_op(Load::DONT_CARE).store_op(Store::DONT_CARE)
                } else {
                    a.load_op(load(has(1 << i))).store_op(Store::STORE)
                }
            })
            .collect();
        let depth = attachment(self.depth);
        all.push(if has(clears::SCRATCH) {
            depth
                .load_op(Load::CLEAR)
                .store_op(Store::DONT_CARE)
                .stencil_load_op(Load::CLEAR)
                .stencil_store_op(Store::DONT_CARE)
        } else {
            let depth = depth
                .load_op(load(has(clears::DEPTH)))
                .store_op(Store::STORE);
            match (has(clears::STENCIL), has(clears::NO_STENCIL)) {
                (true, _) => depth.stencil_load_op(Load::CLEAR),
                (false, true) => depth
                    .stencil_load_op(Load::DONT_CARE)
                    .stencil_store_op(Store::DONT_CARE),
                (false, false) => depth,
            }
        });
        let reference = |i: usize| vk::AttachmentReference {
            attachment: i as u32,
            layout,
        };
        let colours: Vec<_> = (0..targets).map(reference).collect();
        let depth = reference(targets);
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&colours)
            .depth_stencil_attachment(&depth)];
        let info = vk::RenderPassCreateInfo::default()
            .attachments(&all)
            .subpasses(&subpass);
        // SAFETY: the caller's contract; the info borrows live locals.
        unsafe { self.device.create_render_pass(&info, None) }
    }

    /// The pipeline of `v`. Any thread: a cache is synchronised by the driver for this.
    ///
    /// # Safety
    /// The device is live, `modules` (vertex, fragment), `pass` and `cache` are its own, the pass
    /// has `v`'s targets, and `v` is valid.
    unsafe fn build(
        &self,
        v: &Variant,
        modules: [vk::ShaderModule; 2],
        pass: vk::RenderPass,
        flags: vk::PipelineCreateFlags,
        cache: vk::PipelineCache,
    ) -> Result<vk::Pipeline, vk::Result> {
        let salt = self.salt.to_ne_bytes();
        let entry = [vk::SpecializationMapEntry {
            constant_id: 0x7FFF,
            offset: 0,
            size: 4,
        }];
        let special = vk::SpecializationInfo::default()
            .map_entries(&entry)
            .data(&salt);
        let stage = |stage, module| {
            let s = vk::PipelineShaderStageCreateInfo::default()
                .stage(stage)
                .module(module)
                .name(c"main");
            if self.salt == 0 {
                s
            } else {
                s.specialization_info(&special)
            }
        };
        let stages = [
            stage(vk::ShaderStageFlags::VERTEX, modules[0]),
            stage(vk::ShaderStageFlags::FRAGMENT, modules[1]),
        ];
        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: v.stride,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attributes: Vec<_> = (0..v.slots)
            .map(|location| vk::VertexInputAttributeDescription {
                location,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: location * 16,
            })
            .collect();
        let input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding)
            .vertex_attribute_descriptions(&attributes);
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::from_raw(raw(v.topology)));
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(v.depth_clamp != 0)
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::from_raw(v.cull))
            .front_face(vk::FrontFace::from_raw(raw(v.front_face)))
            .depth_bias_enable(v.depth_bias != 0)
            .line_width(1.0);
        let samples = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(v.depth_test != 0)
            .depth_write_enable(v.depth_write != 0)
            .depth_compare_op(vk::CompareOp::from_raw(raw(v.depth_compare)))
            .stencil_test_enable(v.stencil_test != 0)
            .front(stencil(&v.stencil[0]))
            .back(stencil(&v.stencil[1]));
        let [src, dst, op, src_a, dst_a, op_a] = v.blend_factors;
        let factor = |f| vk::BlendFactor::from_raw(raw(f));
        let blended = [vk::PipelineColorBlendAttachmentState {
            blend_enable: v.blend,
            src_color_blend_factor: factor(src),
            dst_color_blend_factor: factor(dst),
            color_blend_op: vk::BlendOp::from_raw(raw(op)),
            src_alpha_blend_factor: factor(src_a),
            dst_alpha_blend_factor: factor(dst_a),
            alpha_blend_op: vk::BlendOp::from_raw(raw(op_a)),
            color_write_mask: vk::ColorComponentFlags::from_raw(v.write_mask),
        }; TARGETS];
        let blend = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(&blended[..v.targets as usize]);
        // The blend constant is dynamic only where a factor uses it: every other pipeline stays as
        // it was, and so does its entry in the players' caches.
        let mut dynamic = vec![
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::DEPTH_BIAS,
        ];
        if v.blend != 0 && [src, dst, src_a, dst_a].into_iter().any(constant) {
            dynamic.push(vk::DynamicState::BLEND_CONSTANTS);
        }
        if self.rates {
            dynamic.push(vk::DynamicState::FRAGMENT_SHADING_RATE_KHR);
        }
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let info = [vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(self.layout)
            .render_pass(pass)];
        // SAFETY: the caller's contract; the info borrows live locals.
        let made = unsafe { self.device.create_graphics_pipelines(cache, &info, None) };
        match made {
            Ok(p) => Ok(p[0]),
            Err((_, why)) => Err(why),
        }
    }

    /// # Safety
    /// The device is live, and `words` is SPIR-V.
    unsafe fn module(&self, words: &[u32]) -> Result<vk::ShaderModule, vk::Result> {
        let info = vk::ShaderModuleCreateInfo::default().code(words);
        // SAFETY: the caller's contract.
        unsafe { self.device.create_shader_module(&info, None) }
    }
}

/// What a thread that builds one listed variant after another keeps between them: each stage's
/// module while the variants that follow use the same program, and the passes.
struct Bench<'a> {
    builder: &'a Builder,
    programs: &'a Programs,
    words: Vec<u32>,
    stages: [Option<(Id, vk::ShaderModule)>; 2],
    /// By half floats or not, then targets.
    passes: [[vk::RenderPass; TARGETS + 1]; 2],
}

/// Why [`Bench::build`] built nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unbuilt {
    /// The shader cache lacks one of its programs.
    Absent,
    Failed,
}

impl<'a> Bench<'a> {
    fn new(builder: &'a Builder, programs: &'a Programs) -> Self {
        Self {
            builder,
            programs,
            words: vec![0; MAX_WORDS as usize],
            stages: [None; 2],
            passes: Default::default(),
        }
    }

    /// # Safety
    /// The device is live.
    unsafe fn module(&mut self, stage: usize, id: Id) -> Option<vk::ShaderModule> {
        if let Some((was, module)) = self.stages[stage] {
            if was == id {
                return Some(module);
            }
            self.stages[stage] = None;
            // SAFETY: a module of this device, and no pipeline is being created with it.
            unsafe { self.builder.device.destroy_shader_module(module, None) };
        }
        let words = &mut self.words[..id.parts().1 as usize];
        if !self.programs.read(id, words) {
            return None;
        }
        // SAFETY: the caller's contract; the words are the program's by its hash.
        let module = unsafe { self.builder.module(words) }.ok()?;
        self.stages[stage] = Some((id, module));
        Some(module)
    }

    /// # Safety
    /// The device is live, `cache` its own or null, and `v` valid.
    unsafe fn build(
        &mut self,
        v: &Variant,
        cache: vk::PipelineCache,
    ) -> Result<vk::Pipeline, Unbuilt> {
        let ids = v.programs();
        if !ids.iter().all(|&id| self.programs.has(id)) {
            return Err(Unbuilt::Absent);
        }
        let (floats, targets) = (v.target_format as usize, v.targets as usize);
        // SAFETY: the caller's contract; the pass is made for `v`'s targets.
        unsafe {
            let vs = self.module(0, ids[0]).ok_or(Unbuilt::Failed)?;
            let fs = self.module(1, ids[1]).ok_or(Unbuilt::Failed)?;
            let pass = &mut self.passes[floats][targets];
            if *pass == vk::RenderPass::null() {
                *pass = self
                    .builder
                    .pass(targets, floats != 0, false, 0)
                    .map_err(|_| Unbuilt::Failed)?;
            }
            let none = vk::PipelineCreateFlags::empty();
            self.builder
                .build(v, [vs, fs], *pass, none, cache)
                .map_err(|_| Unbuilt::Failed)
        }
    }
}

impl Drop for Bench<'_> {
    fn drop(&mut self) {
        let device = &self.builder.device;
        // SAFETY: this device's, which outlives the threads that build; both may be null, and
        // nothing is being created with them.
        unsafe {
            for (_, module) in self.stages.iter().flatten() {
                device.destroy_shader_module(*module, None);
            }
            for pass in self.passes.iter().flatten() {
                device.destroy_render_pass(*pass, None);
            }
        }
    }
}
