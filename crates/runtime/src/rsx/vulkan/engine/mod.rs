//! Records the draw engine's draws, with their samplers, descriptor sets and framebuffers, and render
//! passes with the clears that wait for them; and keeps the images they draw into and sample ([`objects`]).
//! One [`Engine`] from the engine's start to its end, used by the thread that draws alone, so that nothing is
//! locked for a draw.

pub(super) mod backend;
mod begin;
#[cfg(target_os = "macos")]
mod between;
pub(super) mod bound;
mod clears;
mod copies;
pub mod display;
mod draw;
mod framebuffers;
mod half;
mod inputs;
mod lists;
mod motion;
mod objects;
mod open;
mod passes;
pub(super) mod rays;
pub(super) mod report;
mod samplers;
mod screens;
pub(super) mod sets;
mod snapshots;
mod state;
mod stores;
pub(super) mod table;
pub(super) mod targets;
mod textures;
mod upscaled;
mod visible;

#[cfg(test)]
mod tests;

use begin::Splits;
use bound::With;
use clears::Clears;
use copies::Stage;
use draw::Draws;
use framebuffers::{Framebuffers, Key};
use inputs::Inputs;
use lists::Lists;
use objects::{Axes, Objects, Over};
use open::{Open, Trace};
use passes::{Pass, Passes};
use samplers::Samplers;
use sets::Sets;
use snapshots::Dumps;
use stores::Stores;
use targets::Scratch;
use visible::Visible;

use super::geometry::Gpu;
use super::layout::Layout;
use super::memory::{Buffer, memory};
use super::programs::Can;
use super::{batches, features, pipelines};
use ash::vk::{self, FormatFeatureFlags as Features};

/// Whether the environment variable `name` doesn't start with 0.
fn is_on(name: &str) -> bool {
    !std::env::var(name).is_ok_and(|v| v.starts_with('0'))
}

/// What draws: the open render pass and everything made for the game's draws.
pub struct Engine {
    device: ash::Device,
    with: With,
    layout: Layout,
    draws: Draws,
    sets: Sets,
    samplers: Samplers,
    passes: Passes,
    framebuffers: Framebuffers,
    clears: Clears,
    splits: Splits,
    /// The open pass neither loads nor stores its depth's stencil.
    stencil_left: bool,
    /// `begin::narrow`.
    narrow: bool,
    /// The GPU's time is measured, and what takes it counted.
    timed: bool,
    trace: Trace,
    open: Option<Open>,
    objects: Objects,
    stores: Stores,
    inputs: Inputs,
    scene: upscaled::Scene,
    visible: Visible,
    lists: Lists,
    /// Draws in the open batch.
    batch_draws: u32,
    /// How many pixels of the scene's images a guest pixel is, each way.
    axes: Axes,
    over: Over,
    /// Clears wait for a pass on their target (`RSX_RP_CLEAR`).
    clears_wait: bool,
    /// Uploads go ahead of the open batch when nothing in it has used their texture (`RSX_UPLOAD_HOIST`).
    hoists: bool,
    /// A depth read whole is read where it is (`RSX_ZDIRECT`), which needs one sampled with a filter.
    depth_in_place: bool,
    /// The GPU can blit depths.
    blits_depth: bool,
    /// Depths at a scale of their own: made, and put back to the scene's.
    shadows: [u64; 2],
    /// What copies go through: a buffer, and an image at each size of a depth's blit.
    between: Buffer,
    stages: [Stage; 2],
    /// The depths of draws without one: of those that test it, and of those that ignore it.
    scratch: [Scratch; 2],
    /// By format, the colour target of depth-only passes.
    unwritten: [u32; 2],
    /// A texture's level as it is decoded.
    decoded: Vec<u8>,
    dumps: Dumps,
    /// Depths read in place, and through a copy because the draw had them as its own.
    in_place_reads: u64,
    apart_reads: u64,
    blits_failed: u32,
    says_samplers: bool,
    /// Said once each.
    said_in_place: bool,
    said_format: bool,
    said_staged: bool,
}

impl Engine {
    /// What pixel and vertex programs can do on this device, now.
    fn programs_can(&self) -> Can {
        Can {
            write: self.with.stores != 0,
            velocity: self.layout.velocity,
            trace: rays::there(),
        }
    }

    fn new(device: ash::Device, with: With, layout: Layout, stores: Stores) -> Self {
        use vk::Format as F;
        let stencil = layout.depth_aspects.contains(vk::ImageAspectFlags::STENCIL);
        let timed = batches::tick().is_some_and(|t| t > 0.0);
        let depth = features(layout.depth);
        let filtered = Features::SAMPLED_IMAGE | Features::SAMPLED_IMAGE_FILTER_LINEAR;
        let float = matches!(layout.depth, F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT);
        let blits_depth = depth.contains(Features::BLIT_SRC | Features::BLIT_DST);
        if !blits_depth {
            eprintln!(
                "[RSX vulkan] engine: depth format {} cannot be blitted; scaled depth copies go through a colour \
                 image",
                layout.depth.as_raw()
            );
        }
        let dumps = std::env::var("RSX_VK_ZSNAP_DUMP").ok();
        Self {
            device,
            with,
            layout,
            draws: Draws::default(),
            sets: Sets::default(),
            samplers: Samplers::default(),
            passes: Passes::default(),
            framebuffers: Framebuffers::default(),
            clears: Clears::new(stencil && is_on("RSX_STENCIL_SKIP")),
            splits: Splits::default(),
            stencil_left: false,
            narrow: begin::narrow(),
            timed,
            trace: Trace::new(timed),
            open: None,
            objects: Objects::default(),
            stores,
            inputs: Inputs::default(),
            scene: upscaled::Scene::default(),
            visible: Visible::default(),
            lists: Lists::default(),
            batch_draws: 0,
            axes: display::axes(),
            over: Over::default(),
            clears_wait: is_on("RSX_RP_CLEAR"),
            hoists: is_on("RSX_UPLOAD_HOIST"),
            depth_in_place: float && depth.contains(filtered) && is_on("RSX_ZDIRECT"),
            blits_depth,
            shadows: [0; 2],
            between: Buffer::default(),
            stages: Default::default(),
            scratch: Default::default(),
            unwritten: [0; 2],
            decoded: Vec::new(),
            dumps: Dumps::new(dumps.as_deref()),
            in_place_reads: 0,
            apart_reads: 0,
            blits_failed: 0,
            says_samplers: std::env::var("RSX_VK_SAMPLER_LOG").is_ok_and(|v| v == "1"),
            said_in_place: false,
            said_format: false,
            said_staged: false,
        }
    }

    /// `passes::Passes::get`, made with the pipelines' formats.
    fn pass(&mut self, pass: Pass) -> vk::RenderPass {
        self.passes.get(pass, |p| {
            let at = pipelines::current()?;
            let (targets, floats) = (p.targets as usize, p.floats != 0);
            // SAFETY: the device is live while the pipelines are open.
            unsafe { at.pass(targets, floats, p.depth_only != 0, p.clear) }.ok()
        })
    }

    /// The framebuffer of `of`, whose pass and views are live; null when it can't be made.
    fn framebuffer(&mut self, of: &Key) -> vk::Framebuffer {
        let device = &self.device;
        self.framebuffers.get(of, |k| {
            let mut views = k.views;
            let targets = (k.targets as usize).min(views.len() - 1);
            views[targets] = k.views[k.views.len() - 1];
            let info = vk::FramebufferCreateInfo::default()
                .render_pass(k.pass)
                .attachments(&views[..=targets])
                .width(k.size[0])
                .height(k.size[1])
                .layers(1);
            // SAFETY: they are the engine's own, on its live device.
            unsafe { device.create_framebuffer(&info, None) }.ok()
        })
    }

    /// Everything made goes, some of it once the GPU is done with it.
    fn close(mut self) {
        self.leave_all();
        self.release_all();
        self.samplers.clear();
        if let Some(m) = memory() {
            std::mem::take(&mut self.stores).close(&m);
        }
        std::mem::take(&mut self.lists).close(&Gpu);
        // SAFETY: the device is live and idle.
        unsafe {
            std::mem::take(&mut self.inputs.half).close(&self.device);
            std::mem::take(&mut self.inputs.motion.screens).close(&self.device);
            std::mem::take(&mut self.inputs.upscaled).close();
            std::mem::take(&mut self.scene).close();
            std::mem::take(&mut self.visible).close(&self.device);
        }
        for pass in self.passes.made() {
            // SAFETY: the engine's own, on a live device that is idle.
            unsafe { self.device.destroy_render_pass(pass, None) };
        }
    }
}
