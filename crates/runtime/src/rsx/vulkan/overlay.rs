//! The on-screen touch controls, drawn over the finished frame as plain coloured triangles.

use super::batches::{self, Recording};
use super::module;
use crate::rsx::present;
use crate::touch::{Button, Controls, Stick};
use ash::vk;
use std::f32::consts::TAU;
use std::slice::from_raw_parts;

/// The frame they are drawn over.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    /// The image, in pixels.
    pub size: [u32; 2],
    /// The window it is shown in; 0 for none.
    pub window: [u32; 2],
    /// The size the game renders for.
    pub guest: [u32; 2],
    /// The aspect setting (`rsx_host_options.aspect`).
    pub aspect: i32,
    /// The buttons with a picture were drawn with it (`rsx_host_ui_touch_icon`), so they are left
    /// out here.
    pub icons: i32,
}

type Colour = [f32; 4];

/// A corner: where it is, in Vulkan's -1 to 1, and its colour, with straight alpha.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    at: [f32; 2],
    colour: Colour,
}

type Point = [f32; 2];

/// Shapes in the image's pixels.
struct Pen {
    out: Vec<Vertex>,
    size: [f32; 2],
    /// How much narrower a circle is in the image, to be round once shown.
    squash: f32,
}

/// A name's letters, as polylines in a 0.8 x 1 box.
const L: &[&[Point]] = &[&[[0.0, 0.0], [0.0, 1.0], [0.8, 1.0]]];
const R: &[&[Point]] = &[
    &[
        [0.0, 1.0],
        [0.0, 0.0],
        [0.6, 0.0],
        [0.8, 0.15],
        [0.8, 0.35],
        [0.6, 0.5],
        [0.0, 0.5],
    ],
    &[[0.35, 0.5], [0.8, 1.0]],
];
const ONE: &[&[Point]] = &[&[[0.15, 0.2], [0.45, 0.0], [0.45, 1.0]]];
const TWO: &[&[Point]] = &[&[
    [0.0, 0.2],
    [0.15, 0.0],
    [0.65, 0.0],
    [0.8, 0.15],
    [0.8, 0.4],
    [0.0, 1.0],
    [0.8, 1.0],
]];
const THREE: &[&[Point]] = &[&[
    [0.0, 0.0],
    [0.8, 0.0],
    [0.35, 0.42],
    [0.6, 0.42],
    [0.8, 0.6],
    [0.8, 0.85],
    [0.65, 1.0],
    [0.0, 1.0],
]];

impl Pen {
    fn tri(&mut self, corners: [Point; 3], colour: Colour) {
        let [w, h] = self.size;
        self.out.extend(corners.map(|[x, y]| Vertex {
            at: [x * (2.0 / w) - 1.0, y * (2.0 / h) - 1.0],
            colour,
        }));
    }

    fn quad(&mut self, [a, b, c, d]: [Point; 4], colour: Colour) {
        self.tri([a, b, c], colour);
        self.tri([a, c, d], colour);
    }

    /// The points of an ellipse, two by two.
    fn around() -> impl Iterator<Item = [(f32, f32); 2]> {
        const SIDES: u8 = 28;
        (0..SIDES).map(|i| {
            [i, i + 1].map(|i| {
                let (sin, cos) = (TAU * f32::from(i) / f32::from(SIDES)).sin_cos();
                (cos, sin)
            })
        })
    }

    fn disc(&mut self, [x, y]: Point, [rx, ry]: Point, colour: Colour) {
        for ends in Self::around() {
            let [a, b] = ends.map(|(c, s)| [x + c * rx, y + s * ry]);
            self.tri([[x, y], a, b], colour);
        }
    }

    /// `width` is inwards from the radius.
    fn ring(&mut self, [x, y]: Point, [rx, ry]: Point, width: f32, colour: Colour) {
        let (ix, iy) = (rx - width * self.squash, ry - width);
        for ends in Self::around() {
            let [(c0, s0), (c1, s1)] = ends;
            self.quad(
                [
                    [x + c0 * ix, y + s0 * iy],
                    [x + c0 * rx, y + s0 * ry],
                    [x + c1 * rx, y + s1 * ry],
                    [x + c1 * ix, y + s1 * iy],
                ],
                colour,
            );
        }
    }

    /// `width` is as shown, so the line's normal is taken where circles are round.
    fn line(&mut self, [x0, y0]: Point, [x1, y1]: Point, width: f32, colour: Colour) {
        let (dx, dy) = ((x1 - x0) / self.squash, y1 - y0);
        let length = dx.hypot(dy);
        if length <= 0.0 {
            return;
        }
        let nx = -dy / length * width * 0.5 * self.squash;
        let ny = dx / length * width * 0.5;
        self.quad(
            [
                [x0 + nx, y0 + ny],
                [x1 + nx, y1 + ny],
                [x1 - nx, y1 - ny],
                [x0 - nx, y0 - ny],
            ],
            colour,
        );
    }

    fn lines(&mut self, points: &[Point], width: f32, colour: Colour) {
        for w in points.windows(2) {
            self.line(w[0], w[1], width, colour);
        }
    }

    /// A shoulder's or stick click's name in strokes, centred, `h` pixels tall.
    fn name(&mut self, [x, y]: Point, h: f32, width: f32, name: [&[&[Point]]; 2], colour: Colour) {
        let (advance, glyph) = (1.2 * h * self.squash, 0.8 * h * self.squash);
        let mut left = x - f32::midpoint(advance, glyph);
        let top = y - h * 0.5;
        for strokes in name {
            for stroke in strokes {
                let on: Vec<Point> = stroke
                    .iter()
                    .map(|p| [left + p[0] * h * self.squash, top + p[1] * h])
                    .collect();
                self.lines(&on, width, colour);
            }
            left += advance;
        }
    }
}

/// `TC_SHAPE_*`.
mod shape {
    pub const CROSS: i32 = 0;
    pub const CIRCLE: i32 = 1;
    pub const SQUARE: i32 = 2;
    pub const TRIANGLE: i32 = 3;
    pub const UP: i32 = 4;
    pub const DOWN: i32 = 5;
    pub const LEFT: i32 = 6;
    pub const RIGHT: i32 = 7;
    pub const PILL: i32 = 8;
    pub const STICK: i32 = 9;
    /// Fire (R1) and, dragged, the camera.
    pub const FIRE: i32 = 10;
    pub const RIGHT_STICK: i32 = 11;
}

/// `CELL_PAD_CTRL_*`, as the layout's masks have them.
mod pad {
    pub const START: u16 = 0x0008;
    pub const L1: u16 = 0x0400;
    pub const L2: u16 = 0x0100;
    pub const L3: u16 = 0x0002;
    pub const R1: u16 = 0x0800;
    pub const R2: u16 = 0x0200;
    pub const R3: u16 = 0x0004;
}

/// The controls' colours at the player's opacity.
struct Look {
    fill: Colour,
    pressed: Colour,
    edge: Colour,
    glyph: Colour,
    cross: Colour,
    circle: Colour,
    square: Colour,
    triangle: Colour,
    fire: Colour,
}

impl Look {
    fn new(opacity: f32) -> Self {
        let c = |r, g, b, a: f32| [r, g, b, a * opacity];
        Self {
            fill: c(0.0, 0.0, 0.0, 0.22),
            pressed: c(1.0, 1.0, 1.0, 0.35),
            edge: c(1.0, 1.0, 1.0, 0.50),
            glyph: c(1.0, 1.0, 1.0, 0.80),
            cross: c(0.49, 0.66, 1.00, 0.90),
            circle: c(1.00, 0.42, 0.42, 0.90),
            square: c(0.95, 0.61, 0.88, 0.90),
            triangle: c(0.44, 0.88, 0.71, 0.90),
            fire: c(1.00, 0.71, 0.24, 0.95),
        }
    }
}

impl Pen {
    fn stick(&mut self, centre: Point, [rx, ry]: Point, held: Option<Stick>, look: &Look) {
        let on = |p: Point| [p[0] * self.size[0], p[1] * self.size[1]];
        let base = held.map_or(centre, |s| on(s.anchor));
        let mut thumb = held.map_or(base, |s| on(s.thumb));
        self.disc(base, [rx, ry], look.fill);
        self.ring(base, [rx, ry], ry * 0.08, look.edge);
        let limit = ry * 0.85;
        let (dx, dy) = ((thumb[0] - base[0]) / self.squash, thumb[1] - base[1]);
        let away = dx.hypot(dy);
        if away > limit {
            thumb = [
                base[0] + dx / away * limit * self.squash,
                base[1] + dy / away * limit,
            ];
        }
        let colour = if held.is_some() {
            look.pressed
        } else {
            look.edge
        };
        self.disc(thumb, [rx * 0.45, ry * 0.45], colour);
    }

    fn button(&mut self, b: &Button, [x, y]: Point, ry: f32, pressed: bool, look: &Look) {
        let rx = ry * self.squash * if b.shape == shape::PILL { 1.7 } else { 1.0 };
        let fill = if pressed { look.pressed } else { look.fill };
        self.disc([x, y], [rx, ry], fill);
        self.ring([x, y], [rx, ry], ry * 0.08, look.edge);
        let g = ry * 0.45;
        let gx = g * self.squash;
        let width = ry * 0.14;
        // A point of the glyph, in its radii from the centre.
        let at = |dx: f32, dy: f32| [x + gx * dx, y + g * dy];
        match b.shape {
            shape::CROSS => {
                self.line(at(-1.0, -1.0), at(1.0, 1.0), width, look.cross);
                self.line(at(-1.0, 1.0), at(1.0, -1.0), width, look.cross);
            }
            shape::CIRCLE => self.ring([x, y], [gx, g], width, look.circle),
            shape::SQUARE => {
                let corners = [
                    at(-1.0, -1.0),
                    at(1.0, -1.0),
                    at(1.0, 1.0),
                    at(-1.0, 1.0),
                    at(-1.0, -1.0),
                ];
                self.lines(&corners, width, look.square);
            }
            shape::TRIANGLE => {
                let corners = [at(0.0, -1.0), at(1.0, 0.8), at(-1.0, 0.8), at(0.0, -1.0)];
                self.lines(&corners, width, look.triangle);
            }
            shape::UP => self.tri([at(0.0, -1.0), at(1.0, 0.6), at(-1.0, 0.6)], look.glyph),
            shape::DOWN => self.tri([at(0.0, 1.0), at(-1.0, -0.6), at(1.0, -0.6)], look.glyph),
            shape::LEFT => self.tri([at(-1.0, 0.0), at(0.6, -1.0), at(0.6, 1.0)], look.glyph),
            shape::RIGHT => self.tri([at(1.0, 0.0), at(-0.6, 1.0), at(-0.6, -1.0)], look.glyph),
            shape::FIRE => {
                self.ring([x, y], [gx * 1.2, g * 1.2], width, look.fire);
                for (near, far) in [(-1.75, -0.85), (0.85, 1.75)] {
                    self.line(at(0.0, near), at(0.0, far), width, look.fire);
                }
                for (near, far) in [(-1.75, -0.85), (0.85, 1.75)] {
                    self.line(at(near, 0.0), at(far, 0.0), width, look.fire);
                }
                self.disc([x, y], [gx * 0.25, g * 0.25], look.fire);
            }
            shape::PILL => self.pill(b.mask, &at, [g, width], look.glyph),
            _ => {}
        }
    }

    /// The shoulders and stick clicks by name, START as a play triangle, SELECT as a bar, and the
    /// settings menu, which is no pad button, as three short bars.
    fn pill(
        &mut self,
        mask: u16,
        at: &dyn Fn(f32, f32) -> Point,
        [g, width]: [f32; 2],
        colour: Colour,
    ) {
        let name = match mask {
            0 => {
                for y in [-0.45, 0.0, 0.45] {
                    self.line(at(-0.9, y), at(0.9, y), width, colour);
                }
                return;
            }
            pad::START => {
                self.tri([at(-0.6, -0.7), at(0.8, 0.0), at(-0.6, 0.7)], colour);
                return;
            }
            pad::L1 => [L, ONE],
            pad::L2 => [L, TWO],
            pad::L3 => [L, THREE],
            pad::R1 => [R, ONE],
            pad::R2 => [R, TWO],
            pad::R3 => [R, THREE],
            _ => {
                self.line(at(-1.2, 0.0), at(1.2, 0.0), width, colour);
                return;
            }
        };
        self.name(at(0.0, 0.0), g * 1.5, width * 0.8, name, colour);
    }
}

/// The controls over a frame. A button is round only in the shape the frame is shown at: the
/// aspect setting's, between bars, or the whole screen's. The touches are tested against the same
/// rectangle, so a tap lands where the button is drawn.
fn vertices(f: &Frame, controls: &dyn Controls, out: Vec<Vertex>) -> Vec<Vertex> {
    let size = f.size.map(|v| v as f32);
    let own = size[0] / size[1];
    let mut shown = own;
    if f.window.iter().all(|v| *v != 0) {
        let r = present::present(f.aspect.max(0) as usize, f.window.into(), f.guest.into());
        if r[2] > 0 && r[3] > 0 {
            let [w, h] = f.window.map(|v| v as f32);
            shown = r[2] as f32 / r[3] as f32;
            let to = [(r[0] + r[2]) as f32 / w, (r[1] + r[3]) as f32 / h];
            controls.set_frame([r[0] as f32 / w, r[1] as f32 / h, to[0], to[1]], shown);
        }
    }
    let mut pen = Pen {
        out,
        size,
        squash: own / shown,
    };
    pen.out.clear();
    // Buttons and stick from the same touch update.
    let held = controls.held();
    let look = Look::new(controls.opacity());
    for (i, b) in controls.layout().iter().enumerate() {
        let centre = [b.x * size[0], b.y * size[1]];
        let ry = b.r * size[1];
        let stick = match b.shape {
            shape::STICK => Some(held.stick),
            shape::RIGHT_STICK => Some(held.right_stick),
            _ => None,
        };
        if b.r <= 0.0 {
            // Hidden by the player.
        } else if let Some(on) = stick {
            pen.stick(centre, [ry * pen.squash, ry], on, &look);
        } else if f.icons == 0 || controls.icon(i).is_none() {
            let pressed = held.buttons.unbounded_shr(i as u32) & 1 != 0;
            pen.button(b, centre, ry, pressed, &look);
        }
    }
    pen.out
}

/// What the overlay draws with.
#[derive(Clone, Copy, Default)]
struct Pass {
    render_pass: vk::RenderPass,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

#[derive(Default)]
pub struct Overlay {
    vertices: Vec<Vertex>,
    /// None before the first draw; an error is not tried again.
    pass: Option<Result<Pass, vk::Result>>,
    framebuffer: vk::Framebuffer,
}

/// The frame is drawn into and kept in the general layout, as every image of the backend is.
const GENERAL: vk::ImageLayout = vk::ImageLayout::GENERAL;

impl Pass {
    /// # Safety
    /// `d` is live.
    unsafe fn new(d: &ash::Device) -> Result<Self, vk::Result> {
        let mut p = Self::default();
        // SAFETY: the caller's contract; what was made before a failure is destroyed.
        unsafe { p.make(d).inspect_err(|_| p.destroy(d)) }?;
        Ok(p)
    }

    unsafe fn make(&mut self, d: &ash::Device) -> Result<(), vk::Result> {
        let colour = [vk::AttachmentDescription::default()
            .format(vk::Format::R8G8B8A8_UNORM)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(GENERAL)
            .final_layout(GENERAL)];
        let refs = [vk::AttachmentReference::default().layout(GENERAL)];
        let sub = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&refs)];
        let rp = vk::RenderPassCreateInfo::default()
            .attachments(&colour)
            .subpasses(&sub);
        // SAFETY: the caller's contract, with create infos that outlive the calls.
        unsafe {
            self.render_pass = d.create_render_pass(&rp, None)?;
            self.layout =
                d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)?;
            let vs = module(d, include_bytes!("spv/overlay.vert.spv"))?;
            let pipeline = module(d, include_bytes!("spv/overlay.frag.spv")).and_then(|fs| {
                let p = self.pipeline(d, vs, fs);
                d.destroy_shader_module(fs, None);
                p
            });
            d.destroy_shader_module(vs, None);
            self.pipeline = pipeline?;
        }
        Ok(())
    }

    unsafe fn pipeline(
        &self,
        d: &ash::Device,
        vs: vk::ShaderModule,
        fs: vk::ShaderModule,
    ) -> Result<vk::Pipeline, vk::Result> {
        let stage = |stage, module| {
            vk::PipelineShaderStageCreateInfo::default()
                .stage(stage)
                .module(module)
                .name(c"main")
        };
        let stages = [
            stage(vk::ShaderStageFlags::VERTEX, vs),
            stage(vk::ShaderStageFlags::FRAGMENT, fs),
        ];
        let binding = [vk::VertexInputBindingDescription::default()
            .stride(size_of::<Vertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let attributes = [
            vk::VertexInputAttributeDescription::default()
                .location(0)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(std::mem::offset_of!(Vertex, at) as u32),
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(std::mem::offset_of!(Vertex, colour) as u32),
        ];
        let input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding)
            .vertex_attribute_descriptions(&attributes);
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let samples = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ZERO)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blending = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
        let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .color_blend_state(&blending)
            .dynamic_state(&dynamic)
            .layout(self.layout)
            .render_pass(self.render_pass)];
        // SAFETY: the caller's contract, with create infos that outlive the call.
        unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &info, None) }
            .map(|p| p[0])
            .map_err(|(_, e)| e)
    }

    /// # Safety
    /// `d` is live and no longer runs any of it.
    unsafe fn destroy(&mut self, d: &ash::Device) {
        // SAFETY: the caller's contract; null handles are ignored.
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_render_pass(self.render_pass, None);
        }
        *self = Self::default();
    }
}

impl Overlay {
    /// This frame's controls, for [`Self::draw`]: whether there is something to draw.
    pub fn build(&mut self, f: &Frame, controls: &dyn Controls) -> bool {
        self.vertices = vertices(f, controls, std::mem::take(&mut self.vertices));
        !self.vertices.is_empty()
    }

    /// Records what was last built, in the open batch, over the `size` image `view` shows. Whether it did.
    ///
    /// # Safety
    /// The batch is outside a render pass, and it and the view are live `d`'s. The image is RGBA8, in the
    /// general layout.
    pub(super) unsafe fn draw(
        &mut self,
        d: &ash::Device,
        now: Recording,
        view: vk::ImageView,
        [width, height]: [u32; 2],
    ) -> bool {
        let cmd = now.cmd;
        let made = self.pass.get_or_insert_with(|| {
            // SAFETY: the caller's contract.
            unsafe { Pass::new(d) }
                .inspect_err(|e| eprintln!("[RSX vulkan] touch controls: no pipeline ({e})"))
        });
        let Ok(pass) = *made else { return false };
        // SAFETY: a vertex is six floats, without padding.
        let bytes = unsafe {
            from_raw_parts(
                self.vertices.as_ptr().cast::<u8>(),
                size_of_val(&*self.vertices),
            )
        };
        let Some(at) = batches::keep(bytes) else {
            return false;
        };
        if self.framebuffer == vk::Framebuffer::null() {
            let views = [view];
            let info = vk::FramebufferCreateInfo::default()
                .render_pass(pass.render_pass)
                .attachments(&views)
                .width(width)
                .height(height)
                .layers(1);
            // SAFETY: the caller's contract.
            let Ok(f) = (unsafe { d.create_framebuffer(&info, None) }) else {
                return false;
            };
            self.framebuffer = f;
        }
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D { width, height },
        };
        let viewport = vk::Viewport {
            width: width as f32,
            height: height as f32,
            max_depth: 1.0,
            ..Default::default()
        };
        let begin = vk::RenderPassBeginInfo::default()
            .render_pass(pass.render_pass)
            .framebuffer(self.framebuffer)
            .render_area(area);
        // SAFETY: the caller's contract, with the pass's own objects.
        unsafe {
            d.cmd_begin_render_pass(cmd, &begin, vk::SubpassContents::INLINE);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pass.pipeline);
            d.cmd_set_viewport(cmd, 0, &[viewport]);
            d.cmd_set_scissor(cmd, 0, &[area]);
            d.cmd_bind_vertex_buffers(cmd, 0, &[now.arena], &[at]);
            d.cmd_draw(cmd, self.vertices.len() as u32, 1, 0, 0);
            d.cmd_end_render_pass(cmd);
        }
        true
    }

    /// Drops the framebuffer: its image is about to go.
    ///
    /// # Safety
    /// `d` is live and no longer uses the image.
    pub unsafe fn forget(&mut self, d: &ash::Device) {
        // SAFETY: the caller's contract; null is ignored.
        unsafe { d.destroy_framebuffer(std::mem::take(&mut self.framebuffer), None) };
    }

    /// # Safety
    /// As [`Self::forget`], for everything the overlay made.
    pub unsafe fn destroy(&mut self, d: &ash::Device) {
        // SAFETY: the caller's contract.
        unsafe {
            self.forget(d);
            if let Some(Ok(mut p)) = self.pass.take() {
                p.destroy(d);
            }
        }
    }
}

#[cfg(test)]
mod tests;
