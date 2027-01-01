//! The passes' objects: shaders, layouts, render passes, pipelines and the images they draw into.

use super::super::batches::{Garbage, let_go};
use super::super::memory::{Desc, Image, Memory};
use crate::host_draw::Vtx;
use crate::rsx::hdr;
use crate::rsx::shader_cache;
use crate::rsx::vulkan::lists::variants::MAX_WORDS;
use ash::vk;
use std::ffi::CStr;
use std::mem::{offset_of, take};

/// Every image of the backend is kept in this layout.
pub(super) const GENERAL: vk::ImageLayout = vk::ImageLayout::GENERAL;
/// The image shown, before the frame goes into it and after.
pub(in super::super) const SHOWN: vk::ImageLayout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
/// What a pass's constants are for.
pub(super) const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw(),
);
/// Photo mode's 32 floats; the others are given 12 or fewer.
const CONSTANTS: u32 = 128;
/// `RSX_SPIRV_TEXTURE_BINDING` and `RSX_SPIRV_SAMPLER_BINDING`: where the translator puts t0 and s0.
const TEXTURES: u32 = 16;
const SAMPLERS: u32 = 48;

/// A shader's text, its files one after another.
macro_rules! hlsl {
    ($($file:literal),+) => {
        match CStr::from_bytes_with_nul(
            concat!($(include_str!(concat!("hlsl/", $file, ".hlsl"))),+, "\0").as_bytes(),
        ) {
            Ok(s) => s,
            Err(_) => panic!("a zero in a shader"),
        }
    };
}
pub(super) const SCREEN_VS: &CStr = hlsl!("screen.vert");
pub(super) const FRAME_PS: &CStr = hlsl!("pq", "frame.frag");
pub(super) const OVERLAY_VS: &CStr = hlsl!("overlay.vert");
pub(super) const OVERLAY_PS: &CStr = hlsl!("pq", "overlay.frag");

/// Why there is no pass.
#[derive(Clone, Copy, Debug)]
pub(in crate::rsx::vulkan) enum Error {
    /// A shader could not be translated, which was said.
    Shader,
    /// The overlay's has no letters.
    Font,
    Vulkan(vk::Result),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shader => f.write_str("a shader"),
            Self::Font => f.write_str("no font"),
            Self::Vulkan(e) => e.fmt(f),
        }
    }
}

impl From<vk::Result> for Error {
    fn from(e: vk::Result) -> Self {
        Self::Vulkan(e)
    }
}

/// A shader module until it is dropped.
struct Module<'a>(&'a ash::Device, vk::ShaderModule);

impl<'a> Module<'a> {
    fn new(d: &'a ash::Device, hlsl: &CStr, stage: i32) -> Result<Self, Error> {
        let mut words = vec![0; MAX_WORDS as usize];
        let n = shader_cache::translated(hlsl, stage, &mut words).map_err(|e| {
            eprintln!("[RSX vulkan] presentation shader: {e}");
            Error::Shader
        })?;
        let info = vk::ShaderModuleCreateInfo::default().code(&words[..n]);
        // SAFETY: the device is live, and these are the translator's words.
        Ok(Self(d, unsafe { d.create_shader_module(&info, None) }?))
    }
}

impl Drop for Module<'_> {
    fn drop(&mut self) {
        // SAFETY: made in `new`, and a pipeline keeps none.
        unsafe { self.0.destroy_shader_module(self.1, None) };
    }
}

/// A pipeline that fills its target from no vertices, with the pixel shader `ps`.
pub(in crate::rsx::vulkan) fn screen_pipeline(
    d: &ash::Device,
    ps: &CStr,
    layout: vk::PipelineLayout,
    pass: vk::RenderPass,
) -> Result<vk::Pipeline, Error> {
    pipeline(d, [SCREEN_VS, ps], false, layout, pass)
}

/// `vertices`: it draws the overlay's, blended; else a triangle over everything.
fn pipeline(
    d: &ash::Device,
    [vs, ps]: [&CStr; 2],
    vertices: bool,
    layout: vk::PipelineLayout,
    pass: vk::RenderPass,
) -> Result<vk::Pipeline, Error> {
    let vs = Module::new(d, vs, 0)?;
    let ps = Module::new(d, ps, 1)?;
    let stage = |stage, m: &Module<'_>| {
        vk::PipelineShaderStageCreateInfo::default()
            .stage(stage)
            .module(m.1)
            .name(c"main")
    };
    let stages = [
        stage(vk::ShaderStageFlags::VERTEX, &vs),
        stage(vk::ShaderStageFlags::FRAGMENT, &ps),
    ];
    let binding = [vk::VertexInputBindingDescription::default()
        .stride(size_of::<Vtx>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attribute = |location, format, offset: usize| {
        vk::VertexInputAttributeDescription::default()
            .location(location)
            .format(format)
            .offset(offset as u32)
    };
    let attributes = [
        attribute(0, vk::Format::R32G32_SFLOAT, offset_of!(Vtx, x)),
        attribute(1, vk::Format::R32G32_SFLOAT, offset_of!(Vtx, u)),
        attribute(2, vk::Format::R8G8B8A8_UNORM, offset_of!(Vtx, rgba)),
    ];
    let mut input = vk::PipelineVertexInputStateCreateInfo::default();
    if vertices {
        input = input
            .vertex_binding_descriptions(&binding)
            .vertex_attribute_descriptions(&attributes);
    }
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
        .blend_enable(vertices)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ZERO)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE)
        .alpha_blend_op(vk::BlendOp::ADD)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blending = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default();
    let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
    let info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&samples)
        .depth_stencil_state(&depth)
        .color_blend_state(&blending)
        .dynamic_state(&dynamic)
        .layout(layout)
        .render_pass(pass)];
    // SAFETY: live handles, with create infos that outlive the call.
    let made = unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &info, None) };
    made.map(|p| p[0]).map_err(|(_, e)| e.into())
}

/// How a pass finds its one image, and how it leaves it.
#[derive(Clone, Copy)]
enum Over {
    /// Cleared to black, or `Anything`: not looked at.
    Black,
    Anything,
    /// Drawn on.
    Picture,
    /// Cleared, and in the layout the caller has the shown image in.
    Shown,
}

fn render_pass(
    d: &ash::Device,
    format: vk::Format,
    over: Over,
) -> Result<vk::RenderPass, vk::Result> {
    let (load, before, after, within) = match over {
        Over::Black => (
            vk::AttachmentLoadOp::CLEAR,
            vk::ImageLayout::UNDEFINED,
            GENERAL,
            GENERAL,
        ),
        Over::Anything => (
            vk::AttachmentLoadOp::DONT_CARE,
            vk::ImageLayout::UNDEFINED,
            GENERAL,
            GENERAL,
        ),
        Over::Picture => (vk::AttachmentLoadOp::LOAD, GENERAL, GENERAL, GENERAL),
        Over::Shown => (
            vk::AttachmentLoadOp::CLEAR,
            SHOWN,
            SHOWN,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        ),
    };
    let colour = [vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(load)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(before)
        .final_layout(after)];
    let refs = [vk::AttachmentReference::default().layout(within)];
    let sub = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&refs)];
    let mut info = vk::RenderPassCreateInfo::default()
        .attachments(&colour)
        .subpasses(&sub);
    let (draws, reads) = (
        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        vk::PipelineStageFlags::FRAGMENT_SHADER,
    );
    let written = vk::AccessFlags::COLOR_ATTACHMENT_WRITE;
    // The caller's barriers around the shown image are a copy's.
    let order = [
        vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::TRANSFER | draws | reads)
            .dst_stage_mask(draws | reads)
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE | written)
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_READ | written | vk::AccessFlags::SHADER_READ,
            ),
        vk::SubpassDependency::default()
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(draws)
            .dst_stage_mask(
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            )
            .src_access_mask(written)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE),
    ];
    if matches!(over, Over::Shown) {
        info = info.dependencies(&order);
    }
    // SAFETY: the device is live, and the create infos outlive the call.
    unsafe { d.create_render_pass(&info, None) }
}

/// What every pass shares.
#[derive(Clone, Copy, Default)]
pub(super) struct Common {
    set_layout: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    pub linear: vk::Sampler,
    pub nearest: vk::Sampler,
}

impl Common {
    pub fn new(d: &ash::Device) -> Result<Self, Error> {
        let mut c = Self::default();
        if let Err(e) = c.make(d) {
            c.destroy(d);
            return Err(e.into());
        }
        Ok(c)
    }

    fn make(&mut self, d: &ash::Device) -> Result<(), vk::Result> {
        // t0 and s0: the image. t1 and s1: HDR10's lookup, always linear. t2: the highlights, read
        // with s1.
        let texture = vk::DescriptorType::SAMPLED_IMAGE;
        let sampler = vk::DescriptorType::SAMPLER;
        let bindings = [
            (TEXTURES, texture),
            (SAMPLERS, sampler),
            (TEXTURES + 1, texture),
            (SAMPLERS + 1, sampler),
            (TEXTURES + 2, texture),
        ]
        .map(|(binding, kind)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(kind)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        });
        let set = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let constants = [vk::PushConstantRange::default()
            .stage_flags(STAGES)
            .size(CONSTANTS)];
        let edge = vk::SamplerAddressMode::CLAMP_TO_EDGE;
        let sampler = |filter| {
            vk::SamplerCreateInfo::default()
                .mag_filter(filter)
                .min_filter(filter)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(edge)
                .address_mode_v(edge)
                .address_mode_w(edge)
                .border_color(vk::BorderColor::FLOAT_OPAQUE_BLACK)
        };
        // SAFETY: the device is live, and the create infos outlive the calls.
        unsafe {
            self.set_layout = d.create_descriptor_set_layout(&set, None)?;
            let sets = [self.set_layout];
            let layout = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&sets)
                .push_constant_ranges(&constants);
            self.layout = d.create_pipeline_layout(&layout, None)?;
            self.linear = d.create_sampler(&sampler(vk::Filter::LINEAR), None)?;
            self.nearest = d.create_sampler(&sampler(vk::Filter::NEAREST), None)?;
        }
        Ok(())
    }

    /// The set a draw reads: the image with its sampler, the lookup and the highlights.
    pub fn set(
        &self,
        d: &ash::Device,
        pool: vk::DescriptorPool,
        (image, sampler): (vk::ImageView, vk::Sampler),
        lookup: vk::ImageView,
        highlights: vk::ImageView,
    ) -> Result<vk::DescriptorSet, vk::Result> {
        let layouts = [self.set_layout];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: the open batch's pool, used on the thread that draws alone.
        let set = unsafe { d.allocate_descriptor_sets(&info) }?[0];
        let read = |view| {
            [vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(GENERAL)]
        };
        let with = |sampler| [vk::DescriptorImageInfo::default().sampler(sampler)];
        let (images, samplers) = (
            [image, lookup, highlights].map(read),
            [sampler, self.linear].map(with),
        );
        let write = |binding, kind, info| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(binding)
                .descriptor_type(kind)
                .image_info(info)
        };
        let texture = vk::DescriptorType::SAMPLED_IMAGE;
        let sampler = vk::DescriptorType::SAMPLER;
        let writes = [
            write(TEXTURES, texture, &images[0]),
            write(TEXTURES + 1, texture, &images[1]),
            write(TEXTURES + 2, texture, &images[2]),
            write(SAMPLERS, sampler, &samplers[0]),
            write(SAMPLERS + 1, sampler, &samplers[1]),
        ];
        // SAFETY: a new set, which nothing reads yet, and live views and samplers.
        unsafe { d.update_descriptor_sets(&writes, &[]) };
        Ok(set)
    }

    /// Nothing uses it any more.
    pub fn destroy(self, d: &ash::Device) {
        // SAFETY: made here; null handles are ignored.
        unsafe {
            d.destroy_sampler(self.linear, None);
            d.destroy_sampler(self.nearest, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// The pass that draws the frame and the overlay over it, for one image format.
#[derive(Clone, Copy, Default)]
pub(super) struct Pass {
    pub pass: vk::RenderPass,
    pub frame: vk::Pipeline,
    pub overlay: vk::Pipeline,
}

impl Pass {
    /// `shown`: into the shown image itself.
    fn new(d: &ash::Device, c: &Common, format: vk::Format, shown: bool) -> Result<Self, Error> {
        let mut p = Self::default();
        let over = if shown { Over::Shown } else { Over::Black };
        let made = (|| {
            p.pass = render_pass(d, format, over)?;
            p.frame = screen_pipeline(d, FRAME_PS, c.layout, p.pass)?;
            p.overlay = pipeline(d, [OVERLAY_VS, OVERLAY_PS], true, c.layout, p.pass)?;
            Ok(())
        })();
        if let Err(e) = made {
            p.destroy(d);
            return Err(e);
        }
        Ok(p)
    }

    /// Nothing uses it any more.
    fn destroy(self, d: &ash::Device) {
        // SAFETY: made here; null handles are ignored.
        unsafe {
            d.destroy_pipeline(self.frame, None);
            d.destroy_pipeline(self.overlay, None);
            d.destroy_render_pass(self.pass, None);
        }
    }
}

/// One pipeline and a pass of its own.
#[derive(Clone, Copy, Default)]
pub(super) struct Lone {
    pub pass: vk::RenderPass,
    pub pipeline: vk::Pipeline,
}

impl Lone {
    /// Nothing uses it any more.
    fn destroy(self, d: &ash::Device) {
        // SAFETY: made here; null handles are ignored.
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_render_pass(self.pass, None);
        }
    }
}

fn framebuffer(
    d: &ash::Device,
    pass: vk::RenderPass,
    view: vk::ImageView,
    [width, height]: [u32; 2],
) -> Result<vk::Framebuffer, vk::Result> {
    let views = [view];
    let info = vk::FramebufferCreateInfo::default()
        .render_pass(pass)
        .attachments(&views)
        .width(width)
        .height(height)
        .layers(1);
    // SAFETY: live handles, with a create info that outlives the call.
    unsafe { d.create_framebuffer(&info, None) }
}

/// An image a pass draws into, the size of what is shown.
#[derive(Default)]
pub(super) struct Canvas {
    pub image: Image,
    pub framebuffer: vk::Framebuffer,
    pub size: [u32; 2],
}

impl Canvas {
    fn fit(
        &mut self,
        (d, m): (&ash::Device, &Memory),
        pass: vk::RenderPass,
        format: vk::Format,
        size: [u32; 2],
    ) -> Result<(), vk::Result> {
        if self.size == size {
            return Ok(());
        }
        self.drop_image(m);
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::SAMPLED;
        self.image = m.image(&Desc::flat(format, size, usage))?;
        match framebuffer(d, pass, self.image.view, size) {
            Ok(f) => self.framebuffer = f,
            Err(e) => {
                self.drop_image(m);
                return Err(e);
            }
        }
        self.size = size;
        Ok(())
    }

    /// Once the GPU is done with it.
    fn drop_image(&mut self, m: &Memory) {
        let was = take(self);
        if was.framebuffer != vk::Framebuffer::null() {
            let_go(Garbage::Framebuffer(was.framebuffer));
        }
        m.destroy_image(was.image);
    }
}

/// `make`, unless it was tried: what can't be made isn't tried again.
fn once<T: Copy>(
    slot: &mut Option<Result<T, Error>>,
    make: impl FnOnce() -> Result<T, Error>,
) -> Result<T, Error> {
    *slot.get_or_insert_with(make)
}

/// The frame drawn into an image of its own first: RGBA8, or half floats of linear light for HDR.
#[derive(Default)]
pub(super) struct Drawn {
    pub format: vk::Format,
    pass: Option<Result<Pass, Error>>,
    pub canvas: Canvas,
    /// Photo mode's pipeline, for `pass`, and the pass that draws the overlay over its picture once
    /// that was copied.
    photo: Option<Result<Lone, Error>>,
}

impl Drawn {
    pub fn fit(
        &mut self,
        (d, m): (&ash::Device, &Memory),
        c: &Common,
        hdr: bool,
        size: [u32; 2],
    ) -> Result<Pass, Error> {
        let format = if hdr {
            vk::Format::R16G16B16A16_SFLOAT
        } else {
            vk::Format::R8G8B8A8_UNORM
        };
        if self.format != format {
            if self.pass.is_some() {
                idle(d);
                self.destroy((d, m));
            }
            self.format = format;
        }
        let p = once(&mut self.pass, || {
            Pass::new(d, c, format, false)
                .inspect(|_| {
                    eprintln!(
                        "[RSX vulkan] presentation pass ready (upscaling, brightness, settings overlay)"
                    );
                })
                .inspect_err(|e| {
                    eprintln!(
                        "[RSX vulkan] presentation pass unavailable; plain blit to the window ({e})"
                    );
                })
        })?;
        self.canvas.fit((d, m), p.pass, format, size)?;
        Ok(p)
    }

    /// For the pass [`Self::fit`] gave.
    pub fn photo(&mut self, d: &ash::Device, c: &Common, p: &Pass) -> Result<Lone, Error> {
        let format = self.format;
        once(&mut self.photo, || {
            photo(d, c, p, format)
                .inspect(|_| eprintln!("[RSX vulkan] photo mode pass ready"))
                .inspect_err(|e| {
                    eprintln!(
                        "[RSX vulkan] photo mode pass unavailable; the frame is shown unfiltered ({e})"
                    );
                })
        })
    }

    /// The GPU is idle.
    fn destroy(&mut self, (d, m): (&ash::Device, &Memory)) {
        let mut was = take(self);
        was.canvas.drop_image(m);
        if let Some(Ok(p)) = was.photo {
            p.destroy(d);
        }
        if let Some(Ok(p)) = was.pass {
            p.destroy(d);
        }
    }
}

fn photo(d: &ash::Device, c: &Common, p: &Pass, format: vk::Format) -> Result<Lone, Error> {
    let ps = std::ffi::CString::new(perihelion_photo::POST_HLSL).map_err(|_| Error::Shader)?;
    let mut photo = Lone {
        pass: render_pass(d, format, Over::Picture)?,
        ..Lone::default()
    };
    match screen_pipeline(d, &ps, c.layout, p.pass) {
        Ok(pipeline) => photo.pipeline = pipeline,
        Err(e) => {
            photo.destroy(d);
            return Err(e);
        }
    }
    Ok(photo)
}

/// HDR10's image where the frame can't be drawn into the shown one: [`Drawn`]'s in BT.2020 and PQ.
#[derive(Default)]
pub(super) struct Encoded {
    pass: Option<Result<Lone, Error>>,
    pub canvas: Canvas,
}

const HDR10: vk::Format = vk::Format::A2B10G10R10_UNORM_PACK32;

impl Encoded {
    pub fn fit(
        &mut self,
        (d, m): (&ash::Device, &Memory),
        c: &Common,
        size: [u32; 2],
    ) -> Result<Lone, Error> {
        let p = once(&mut self.pass, || {
            encode(d, c)
                .inspect_err(|e| eprintln!("[RSX vulkan] HDR10 encode pass unavailable ({e})"))
        })?;
        self.canvas.fit((d, m), p.pass, HDR10, size)?;
        Ok(p)
    }
}

fn encode(d: &ash::Device, c: &Common) -> Result<Lone, Error> {
    let mut p = Lone {
        pass: render_pass(d, HDR10, Over::Anything)?,
        ..Lone::default()
    };
    match screen_pipeline(d, hdr::ENCODE_PS, c.layout, p.pass) {
        Ok(pipeline) => p.pipeline = pipeline,
        Err(e) => {
            p.destroy(d);
            return Err(e);
        }
    }
    Ok(p)
}

/// HDR drawn into the shown image in one pass: the scale, the 2.2 decode and, for HDR10, BT.2020 and
/// PQ happen in its shader, so there is no half-float image, no encode and no blit.
#[derive(Default)]
pub(super) struct Direct {
    format: vk::Format,
    pass: Option<Result<Pass, Error>>,
    /// The images it has drawn into: a swapchain has a few.
    images: Vec<(vk::Image, [u32; 2], vk::ImageView, vk::Framebuffer)>,
}

impl Direct {
    pub fn fit(
        &mut self,
        (d, m): (&ash::Device, &Memory),
        c: &Common,
        (image, format, size): (vk::Image, vk::Format, [u32; 2]),
    ) -> Result<(Pass, vk::Framebuffer), Error> {
        if self.format != format {
            if self.pass.is_some() {
                idle(d);
                self.destroy((d, m));
            }
            self.format = format;
        }
        let p = once(&mut self.pass, || {
            Pass::new(d, c, format, true)
                .inspect(|_| {
                    eprintln!(
                        "[RSX vulkan] HDR presentation pass draws straight into the output image ({format:?}), one pass"
                    );
                })
                .inspect_err(|e| {
                    eprintln!(
                        "[RSX vulkan] HDR presentation pass into the output image unavailable ({e})"
                    );
                })
        })?;
        if let Some(i) = self.images.iter().find(|i| (i.0, i.1) == (image, size)) {
            return Ok((p, i.3));
        }
        if self.images.len() == 8 {
            let old = self.images.remove(0);
            Self::let_go(m, old.2, old.3);
        }
        let info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(COLOUR);
        // SAFETY: the shown image is live and of this format.
        let view = unsafe { d.create_image_view(&info, None) }?;
        let f = framebuffer(d, p.pass, view, size)
            .inspect_err(|_| m.destroy_image(Image::view_alone(view)))?;
        self.images.push((image, size, view, f));
        Ok((p, f))
    }

    fn let_go(m: &Memory, view: vk::ImageView, f: vk::Framebuffer) {
        let_go(Garbage::Framebuffer(f));
        m.destroy_image(Image::view_alone(view));
    }

    /// The images it drew into are going.
    pub fn forget(&mut self, m: &Memory) {
        for (_, _, view, f) in self.images.drain(..) {
            Self::let_go(m, view, f);
        }
    }

    /// The GPU is idle.
    fn destroy(&mut self, (d, m): (&ash::Device, &Memory)) {
        self.forget(m);
        if let Some(Ok(p)) = take(self).pass {
            p.destroy(d);
        }
    }
}

/// All of a plain colour image.
pub(in super::super) const COLOUR: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

fn idle(d: &ash::Device) {
    // SAFETY: called on the thread that submits. A lost device is idle too.
    let _ = unsafe { d.device_wait_idle() };
}

#[derive(Default)]
pub(super) struct Passes {
    common: Option<Result<Common, Error>>,
    pub drawn: Drawn,
    pub encoded: Encoded,
    pub direct: Direct,
}

impl Passes {
    pub fn common(&mut self, d: &ash::Device) -> Result<Common, Error> {
        once(&mut self.common, || Common::new(d))
    }

    /// The GPU is idle.
    pub fn destroy(&mut self, (d, m): (&ash::Device, &Memory)) {
        let mut was = take(self);
        was.direct.destroy((d, m));
        was.drawn.destroy((d, m));
        was.encoded.canvas.drop_image(m);
        if let Some(Ok(p)) = was.encoded.pass {
            p.destroy(d);
        }
        if let Some(Ok(c)) = was.common {
            c.destroy(d);
        }
    }
}
