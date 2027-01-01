//! Passes of ours that a draw needs first: full-screen programs a game gives, one after the other, each into an
//! image of its own. They bind as the draw's own program does, and each reads the result of the one before it
//! where a program finds its pass's colour.

use super::Engine;
use super::bound::Bindings;
use super::inputs::at;
use super::open::{First, here};
use crate::rsx::vulkan::batches::{Garbage, Room, alignment, barrier, let_go};
use crate::rsx::vulkan::present::screen_pipeline;
use ash::vk::{self, ImageUsageFlags as Usage};
use std::ffi::CStr;

/// The most passes before a draw.
const MOST: usize = 2;

struct Pipelines {
    pass: vk::RenderPass,
    /// Null after the last.
    each: [vk::Pipeline; MOST],
}

#[derive(Default)]
pub struct Screens {
    /// Some(None) when they couldn't be made: they are off for the run.
    pipelines: Option<Option<Pipelines>>,
    size: [u32; 2],
    /// Engine objects, 0 after the last.
    images: [u32; MOST],
    framebuffers: [vk::Framebuffer; MOST],
    runs: u64,
}

/// What the passes are.
pub struct Passes<'a> {
    /// For the log.
    pub name: &'static str,
    /// The images' format, and its bytes a pixel.
    pub format: (vk::Format, u32),
    pub programs: &'a [&'a CStr],
}

impl Screens {
    /// The images are the engine's objects and go with them.
    ///
    /// # Safety
    /// `d` is live and idle.
    pub(super) unsafe fn close(self, d: &ash::Device) {
        // SAFETY: its own, and the caller's contract.
        unsafe {
            for f in self.framebuffers {
                d.destroy_framebuffer(f, None);
            }
            if let Some(Some(p)) = self.pipelines {
                for one in p.each {
                    d.destroy_pipeline(one, None);
                }
                d.destroy_render_pass(p.pass, None);
            }
        }
    }

    /// The last pass's image, 0 before the first run.
    pub(super) fn result(&self) -> u32 {
        self.images.into_iter().rfind(|n| *n != 0).unwrap_or(0)
    }
}

fn render_pass(d: &ash::Device, format: vk::Format) -> Result<vk::RenderPass, vk::Result> {
    let attachments = [vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::DONT_CARE)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .final_layout(vk::ImageLayout::GENERAL)];
    let colours = [vk::AttachmentReference::default().layout(vk::ImageLayout::GENERAL)];
    let subpasses = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&colours)];
    let info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpasses);
    // SAFETY: the device is live.
    unsafe { d.create_render_pass(&info, None) }
}

fn pipelines(d: &ash::Device, layout: vk::PipelineLayout, of: &Passes<'_>) -> Option<Pipelines> {
    debug_assert!((1..=MOST).contains(&of.programs.len()));
    let pass = render_pass(d, of.format.0).ok()?;
    let mut each = [vk::Pipeline::null(); MOST];
    for (i, program) in of.programs.iter().enumerate() {
        if let Ok(p) = screen_pipeline(d, program, layout, pass) {
            each[i] = p;
            continue;
        }
        // SAFETY: nothing has used them, and null is none.
        unsafe {
            for one in each {
                d.destroy_pipeline(one, None);
            }
            d.destroy_render_pass(pass, None);
        }
        return None;
    }
    Some(Pipelines { pass, each })
}

impl Engine {
    fn drop_screens(&mut self, s: &mut Screens) {
        s.size = [0; 2];
        for f in std::mem::take(&mut s.framebuffers) {
            if f != vk::Framebuffer::null() {
                let_go(Garbage::Framebuffer(f));
            }
        }
        for n in std::mem::take(&mut s.images) {
            self.release(n);
        }
    }

    /// Whether the images are there, `size` large.
    fn screen_images(&mut self, s: &mut Screens, of: &Passes<'_>, size: [u32; 2]) -> bool {
        if s.size == size {
            return true;
        }
        self.drop_screens(s);
        let Some(Some(Pipelines { pass, .. })) = s.pipelines else {
            return false;
        };
        for i in 0..of.programs.len() {
            let made = self.own_texture(of.format, size, size, Usage::COLOR_ATTACHMENT);
            let Some(n) = made else {
                self.drop_screens(s);
                return false;
            };
            s.images[i] = n;
            let views = [self.objects.at(n).image.view];
            let info = vk::FramebufferCreateInfo::default()
                .render_pass(pass)
                .attachments(&views)
                .width(size[0])
                .height(size[1])
                .layers(1);
            // SAFETY: a live view of the pass's format, that large.
            let Ok(f) = (unsafe { self.device.create_framebuffer(&info, None) }) else {
                self.drop_screens(s);
                return false;
            };
            s.framebuffers[i] = f;
        }
        s.size = size;
        true
    }

    /// Runs the passes over images `size` large, and gives the last one's. None when they can't run.
    ///
    /// # Safety
    /// What `b` points to is readable, and its objects live.
    pub(super) unsafe fn run_screens(
        &mut self,
        s: &mut Screens,
        of: &Passes<'_>,
        size: [u32; 2],
        b: &mut Bindings,
    ) -> Option<u32> {
        let layout = self.layout.pipeline;
        let made = s.pipelines.get_or_insert_with(|| {
            let made = pipelines(&self.device, layout, of);
            let how = if made.is_some() {
                "ready"
            } else {
                "unavailable"
            };
            eprintln!("[RSX vulkan] {} {how}", of.name);
            made
        });
        let (pass, each) = made.as_ref().map(|p| (p.pass, p.each))?;
        if size.contains(&0) || !self.screen_images(s, of, size) {
            return None;
        }

        // Outside the draw's pass.
        let now = self.operation(First::All, here())?;
        // The constants as the draw will have them.
        // SAFETY: the caller's contract.
        let pixel = unsafe { b.pixel_block() };
        let rooms = [b.vertex_bytes, b.pixel_bytes].map(|n| if n == 0 { 16 } else { n });
        let mut blocks = [
            Room::take(rooms[0].into(), 0, alignment())?,
            Room::take(rooms[1].into(), 0, alignment())?,
        ];
        blocks[0].bytes().fill(0);
        match pixel {
            Some(p) => blocks[1].bytes().copy_from_slice(p),
            None => blocks[1].bytes().fill(0),
        }
        let offsets = blocks.map(|r| r.at() as u32);
        b.objects = self.objects.generation;
        b.inputs = self.inputs.bound;
        let mut sets = [vk::DescriptorSet::null(); MOST];
        for i in 0..of.programs.len() {
            if i > 0 {
                b.inputs[at::COLOUR] = s.images[i - 1];
            }
            // SAFETY: the caller's contract.
            sets[i] = unsafe { self.set(b, rooms) }?;
        }

        let area = vk::Rect2D::default().extent(vk::Extent2D {
            width: size[0],
            height: size[1],
        });
        let viewport = vk::Viewport {
            width: size[0] as f32,
            height: size[1] as f32,
            max_depth: 1.0,
            ..Default::default()
        };
        let (d, cmd) = (&self.device, now.cmd);
        let graphics = vk::PipelineBindPoint::GRAPHICS;
        for i in 0..of.programs.len() {
            let begin = vk::RenderPassBeginInfo::default()
                .render_pass(pass)
                .framebuffer(s.framebuffers[i])
                .render_area(area);
            // SAFETY: all live, in a batch outside a pass.
            unsafe {
                d.cmd_begin_render_pass(cmd, &begin, vk::SubpassContents::INLINE);
                d.cmd_set_viewport(cmd, 0, &[viewport]);
                d.cmd_set_scissor(cmd, 0, &[area]);
                d.cmd_bind_pipeline(cmd, graphics, each[i]);
                d.cmd_bind_descriptor_sets(cmd, graphics, layout, 0, &[sets[i]], &offsets);
                d.cmd_draw(cmd, 3, 1, 0, 0);
                d.cmd_end_render_pass(cmd);
                barrier(d, cmd);
            }
        }
        // The draw binds its own again.
        b.foreign = 1;
        s.runs += 1;
        if s.runs.is_power_of_two() {
            let [w, h] = size;
            eprintln!("[RSX vulkan] {}: {w}x{h}, run {}", of.name, s.runs);
        }
        Some(s.result())
    }
}
