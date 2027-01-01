//! Puts the finished frame on the screen: its shape, upscaling, brightness and HDR, and the host's
//! overlay (the settings menu, the FPS counter and the rest of [`host_ui`]).
//!
//! The frame gets there one of two ways:
//! - blitted, fitted between black bars, when that is all there is to do;
//! - through a pass, for the sharp upscaler, a brightness, HDR, photo mode or an overlay: a shader draws
//!   it into an image the size of the window, the overlay goes over that at the window's own
//!   resolution, and the result is blitted 1:1. HDR is drawn into the shown image itself where it can
//!   be.
//!
//! Whatever fails here leaves the blit.

mod offscreen;
mod passes;
mod pictures;
mod textures;

use super::batches::{self, Recording};
use super::memory::{self, Image, Memory};
use super::{Gpu, gpu};
use crate::host_draw::Vtx;
use crate::host_options::{HostOptions, UPSCALE_NEAREST, UPSCALE_SHARP};
use crate::rsx::{hdr, present};
use crate::{host_overlays, host_ui, photo};
use ash::vk;
pub(super) use passes::{COLOUR, SHOWN, screen_pipeline};
use passes::{Error, GENERAL, Passes, STAGES};
use pictures::{For, Pictures};
use std::mem::take;
use std::sync::OnceLock;
use textures::{Atlas, Lookup};

/// The most vertices of an overlay.
const VERTICES: usize = 98_304;

/// A finished frame and what it is shown in.
#[derive(Clone, Copy, Debug, Default)]
pub struct Shown {
    /// RGBA8, in the general layout.
    pub(super) image: vk::Image,
    view: vk::ImageView,
    /// Where it goes: the swapchain's image or the offscreen one, in [`SHOWN`].
    pub(super) to: vk::Image,
    /// This frame's highlights (`rsx_hdr_gain`), null for none.
    highlights: vk::ImageView,
    /// Transparent black.
    nothing: vk::ImageView,
    pub(super) size: [u32; 2],
    /// The size the game renders for.
    guest: [u32; 2],
    pub(super) to_size: [u32; 2],
    /// Its format when a pass can draw into it, else undefined.
    pub(super) to_format: vk::Format,
    /// `hdr::OUT_*`.
    pub(super) out: i32,
}

impl Shown {
    /// Not in anything yet.
    pub(super) fn new(
        image: &Image,
        [highlights, nothing]: [vk::ImageView; 2],
        size: [u32; 2],
        guest: [u32; 2],
    ) -> Self {
        Self {
            image: image.image,
            view: image.view,
            highlights,
            nothing,
            size,
            guest,
            ..Self::default()
        }
    }
}

/// Where the frame is in the shown image: x, y, width, height.
type Rect = [i32; 4];

/// The pass's constants (`frame.frag.hlsl`): the image's size and its inverse, then the sharp
/// upscaler, its sharpness, the brightness as an exponent and the scale, then the highlights'
/// headroom.
fn frame_constants(
    f: &Shown,
    o: &HostOptions,
    sharp: bool,
    scale: f32,
    headroom: f32,
) -> [f32; 12] {
    let [w, h] = f.size.map(|v| v as f32);
    let sharp = if sharp { 1.0 } else { 0.0 };
    [
        w,
        h,
        w.recip(),
        h.recip(),
        sharp,
        o.sharpness as f32 / 10.0,
        gamma(o),
        scale,
        headroom,
        0.0,
        0.0,
        0.0,
    ]
}

/// The brightness setting as an exponent of the picture's values.
fn gamma(o: &HostOptions) -> f32 {
    (-0.1 * o.brightness as f32).exp2()
}

/// How far past paper white a highlight can go on this display.
fn headroom(o: &HostOptions) -> f32 {
    if o.hdr_paper > 0 && o.hdr_peak > o.hdr_paper {
        o.hdr_peak as f32 / o.hdr_paper as f32 - 1.0
    } else {
        0.0
    }
}

/// The part of the `canvas` a photo takes: its rectangle within the picture's, `rect`. None: nothing of
/// it is there.
fn photo_area(p: &photo::Post, rect: Rect, canvas: [u32; 2]) -> Option<([i32; 2], [u32; 2])> {
    let along = |from: i32, length: i32, at: i32, size: i32, all: u32| {
        let start = (at + from.max(0)).max(0);
        let end = (at + from + length).min(at + size).min(all.cast_signed());
        (end > start).then(|| (start, (end - start).cast_unsigned()))
    };
    let (x, w) = along(p.x, p.w, rect[0], rect[2], canvas[0])?;
    let (y, h) = along(p.y, p.h, rect[1], rect[3], canvas[1])?;
    Some(([x, y], [w, h]))
}

fn bytes(constants: &[f32]) -> Vec<u8> {
    constants.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

/// The device, its memory and what is being recorded.
#[derive(Clone, Copy)]
struct At<'a> {
    d: &'a ash::Device,
    m: &'a Memory,
    r: Recording,
}

/// A draw's pipeline, what it reads and its constants.
struct Draw<'a> {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSet,
    constants: &'a [f32],
}

impl At<'_> {
    /// # Safety
    /// No pass is open.
    unsafe fn barrier(&self) {
        // SAFETY: the caller's contract.
        unsafe { batches::barrier(self.d, self.r.cmd) };
    }

    /// # Safety
    /// No pass is open, and `pass` and `framebuffer` go together, `size` large.
    unsafe fn begin(&self, pass: vk::RenderPass, framebuffer: vk::Framebuffer, size: [u32; 2]) {
        let black = [vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            },
        }];
        let info = vk::RenderPassBeginInfo::default()
            .render_pass(pass)
            .framebuffer(framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: extent(size),
            })
            .clear_values(&black);
        // SAFETY: the caller's contract.
        unsafe {
            self.d
                .cmd_begin_render_pass(self.r.cmd, &info, vk::SubpassContents::INLINE);
        }
    }

    /// # Safety
    /// In a pass the draw was made for.
    unsafe fn draw(&self, draw: &Draw<'_>, [x, y, w, h]: Rect, vertices: u32) {
        let (d, cmd) = (self.d, self.r.cmd);
        let viewport = vk::Viewport {
            x: x as f32,
            y: y as f32,
            width: w as f32,
            height: h as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x, y },
            extent: extent([w, h].map(i32::cast_unsigned)),
        };
        let graphics = vk::PipelineBindPoint::GRAPHICS;
        // SAFETY: the caller's contract, with live handles.
        unsafe {
            d.cmd_set_viewport(cmd, 0, &[viewport]);
            d.cmd_set_scissor(cmd, 0, &[scissor]);
            d.cmd_bind_pipeline(cmd, graphics, draw.pipeline);
            d.cmd_bind_descriptor_sets(cmd, graphics, draw.layout, 0, &[draw.set], &[]);
            d.cmd_push_constants(cmd, draw.layout, STAGES, 0, &bytes(draw.constants));
            d.cmd_draw(cmd, vertices, 1, 0, 0);
        }
    }

    /// # Safety
    /// In a pass.
    unsafe fn end(&self) {
        // SAFETY: the caller's contract.
        unsafe { self.d.cmd_end_render_pass(self.r.cmd) };
    }
}

const fn extent([width, height]: [u32; 2]) -> vk::Extent2D {
    vk::Extent2D { width, height }
}

const fn whole([w, h]: [u32; 2]) -> Rect {
    [0, 0, w.cast_signed(), h.cast_signed()]
}

/// A blit of all of a `from` large image into `to` of another.
fn blit(from: [u32; 2], to: Rect) -> vk::ImageBlit {
    let layers = vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1);
    let corners = |[x, y, w, h]: Rect| {
        [
            vk::Offset3D { x, y, z: 0 },
            vk::Offset3D {
                x: x + w,
                y: y + h,
                z: 1,
            },
        ]
    };
    vk::ImageBlit::default()
        .src_subresource(layers)
        .src_offsets(corners(whole(from)))
        .dst_subresource(layers)
        .dst_offsets(corners(to))
}

#[derive(Default)]
pub struct Presenter {
    passes: Passes,
    atlas: Atlas,
    lookup: Lookup,
    vertices: Vec<Vtx>,
    /// The next composed frame goes into this file.
    shot: Option<String>,
    pictures: Pictures,
    offscreen: offscreen::Offscreen,
}

impl Presenter {
    /// Records the frame into the shown image. Whether the touch buttons were drawn with their
    /// pictures.
    ///
    /// # Safety
    /// A batch is being recorded outside a pass, and `f`'s handles are live.
    unsafe fn show(&mut self, at: At<'_>, f: &Shown) -> bool {
        let o = host_ui::options();
        let rect = present::present(o.aspect.max(0) as usize, f.to_size.into(), f.guest.into());
        // SAFETY: the caller's contract.
        let composed = unsafe { self.compose(at, f, &o, rect) };
        match composed {
            Ok(Some(icons)) => icons,
            Ok(None) | Err(_) => {
                // SAFETY: the caller's contract; `compose` opened nothing.
                unsafe { plain(at, f, &o, rect) };
                false
            }
        }
    }

    /// The frame through the pass. None: it needs none.
    ///
    /// # Safety
    /// As [`Self::show`].
    unsafe fn compose(
        &mut self,
        at: At<'_>,
        f: &Shown,
        o: &HostOptions,
        rect: Rect,
    ) -> Result<Option<bool>, Error> {
        if self.shot.is_none() {
            self.shot = host_ui::script::take_shot();
        }
        let shown = [rect[2], rect[3]].map(i32::cast_unsigned);
        let overlay = host_ui::visible();
        // The blit can't turn a frame into light.
        let hdr = f.out != hdr::OUT_SDR;
        // Shown 1:1 the bicubic is the image itself, so a frame that isn't scaled needs no pass.
        let sharp = o.upscale == UPSCALE_SHARP && shown != f.size;
        // It is in SDR alone.
        let photo = photo::post(shown[0], shown[1]).filter(|_| !hdr);
        if !(sharp || o.brightness != 0 || overlay || self.shot.is_some() || hdr || photo.is_some())
        {
            return Ok(None);
        }

        let gpu = (at.d, at.m);
        let common = self.passes.common(at.d)?;
        // A screenshot needs the image between.
        let direct = (hdr && f.to_format != vk::Format::UNDEFINED && self.shot.is_none())
            .then(|| {
                let to = (f.to, f.to_format, f.to_size);
                self.passes.direct.fit(gpu, &common, to).ok()
            })
            .flatten();
        let mut encode = None;
        let (pass, framebuffer) = if let Some(direct) = direct {
            direct
        } else {
            let drawn = &mut self.passes.drawn;
            let pass = drawn.fit(gpu, &common, hdr, f.to_size)?;
            if f.out == hdr::OUT_PQ {
                encode = Some(self.passes.encoded.fit(gpu, &common, f.to_size)?);
            }
            (pass, drawn.canvas.framebuffer)
        };
        let photo = photo.and_then(|p| {
            let drawn = &mut self.passes.drawn;
            Some((p, drawn.photo(at.d, &common, &pass).ok()?))
        });

        // Paper white in the shown image's units, and what the shaders are given: 1 into the image that
        // HDR10's encode then scales, below 0 for HDR10 encoded by them.
        let paper = if hdr {
            hdr::scale(f.out, o.hdr_paper, cfg!(target_vendor = "apple"))
        } else {
            0.0
        };
        let scale = match (f.out, direct) {
            (hdr::OUT_PQ, Some(_)) => -paper,
            (hdr::OUT_PQ, None) => 1.0,
            _ => paper,
        };
        let atlas = if overlay {
            Some(self.atlas.fit((at.d, at.m, &at.r), f.to_size)?)
        } else {
            None
        };
        if scale < 0.0 {
            self.lookup.fit((at.d, at.m, &at.r), gamma(o), paper)?;
        }
        let highlights = Some(f.highlights).filter(|v| hdr && *v != vk::ImageView::null());
        let headroom = highlights.map_or(0.0, |_| headroom(o));
        let lookup = Some(self.lookup.view()).filter(|v| *v != vk::ImageView::null());
        let set = |image, sampler| {
            let lookup = lookup.unwrap_or(image);
            let highlights = highlights.unwrap_or(f.nothing);
            common.set(at.d, at.r.sets, (image, sampler), lookup, highlights)
        };
        let sampler = if o.upscale == UPSCALE_NEAREST && photo.is_none() {
            common.nearest
        } else {
            common.linear
        };
        let layout = common.layout;
        let constants;
        let frame = Draw {
            pipeline: photo.map_or(pass.frame, |(_, p)| p.pipeline),
            layout,
            set: set(f.view, sampler)?,
            constants: if let Some((p, _)) = &photo {
                &p.k
            } else {
                constants = frame_constants(f, o, sharp, scale, headroom);
                &constants
            },
        };
        let letters = atlas.and_then(|v| set(v, common.linear).ok());
        let encoded = encode
            .map(|p| set(self.passes.drawn.canvas.image.view, common.nearest).map(|s| (p, s)))
            .transpose()?;
        let overlay = letters.and_then(|set| {
            let (at, n) = self.overlay(f.to_size)?;
            Some((set, at, n))
        });
        let [w, h] = f.to_size.map(|v| v as f32);
        let mut icons = false;

        // SAFETY: the caller's contract. Nothing from here on returns early, and each pass is ended.
        unsafe {
            // What was copied, and the final pass's highlights, before they are read.
            at.barrier();
            at.begin(pass.pass, framebuffer, f.to_size);
            at.draw(&frame, rect, 3);
            let mut open = true;
            if let Some((p, lone)) = &photo
                && p.capture != 0
                && self.photograph(at, p, rect)
            {
                // It is without the overlay, which goes on after it.
                open = overlay.is_some();
                if open {
                    at.begin(lone.pass, framebuffer, f.to_size);
                }
            }
            if let Some((set, offset, n)) = overlay {
                let draw = Draw {
                    pipeline: pass.overlay,
                    layout,
                    set,
                    constants: &[2.0 / w, 2.0 / h, 0.0, scale, 0.0, 0.0, 0.0, 0.0],
                };
                at.d.cmd_bind_vertex_buffers(at.r.cmd, 0, &[at.r.arena], &[offset]);
                at.draw(&draw, whole(f.to_size), n);
                icons = host_overlays::touch_icons_shown();
            }
            if open {
                at.end();
            }
            if direct.is_some() {
                // The pass's own dependency orders what follows.
                return Ok(Some(icons));
            }
            at.barrier();
            let mut image = self.passes.drawn.canvas.image.image;
            if let Some((lone, set)) = encoded {
                let canvas = &self.passes.encoded.canvas;
                let draw = Draw {
                    pipeline: lone.pipeline,
                    layout,
                    set,
                    constants: &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, paper],
                };
                at.begin(lone.pass, canvas.framebuffer, f.to_size);
                at.draw(&draw, whole(f.to_size), 3);
                at.end();
                at.barrier();
                image = canvas.image.image;
            }
            // Not a copy: a swapchain is usually BGRA.
            let region = [blit(f.to_size, whole(f.to_size))];
            at.d.cmd_blit_image(
                at.r.cmd,
                image,
                GENERAL,
                f.to,
                SHOWN,
                &region,
                vk::Filter::NEAREST,
            );
            if let Some(path) = self.shot.take() {
                let what = For::Shot { path, floats: hdr };
                let image = self.passes.drawn.canvas.image.image;
                at.barrier();
                let to = (at.d, at.m, at.r.cmd);
                // One that doesn't fit in memory is left out.
                let _ = self.pictures.record(to, image, what, [0; 2], f.to_size);
            }
        }
        Ok(Some(icons))
    }

    /// The overlay's vertices for a `size` large image in the arena: where, and how many. None when
    /// there are none, or no room.
    fn overlay(&mut self, size: [u32; 2]) -> Option<(u64, u32)> {
        self.vertices.resize(VERTICES, Vtx::default());
        let [w, h] = size.map(u32::cast_signed);
        let n = host_ui::layout::vertices(&self.atlas.font, w, h, &mut self.vertices);
        let v = &self.vertices[..n];
        // SAFETY: vertices are plain floats and a colour, without padding.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) };
        (n != 0).then(|| Some((batches::keep(bytes)?, n as u32)))?
    }

    /// Ends the pass and records photo mode's picture out of its image. False with nothing recorded.
    ///
    /// # Safety
    /// In the pass that draws into the canvas.
    unsafe fn photograph(&mut self, at: At<'_>, p: &photo::Post, rect: Rect) -> bool {
        let canvas = &self.passes.drawn.canvas;
        let Some((from, size)) = photo_area(p, rect, canvas.size) else {
            return false;
        };
        let Ok((to, region)) = self.pictures.take(at.m, For::Photo, from, size) else {
            return false;
        };
        // SAFETY: the caller's contract; the buffer holds the region.
        unsafe {
            at.end();
            at.barrier();
            let image = canvas.image.image;
            at.d.cmd_copy_image_to_buffer(at.r.cmd, image, GENERAL, to, &[region]);
            at.barrier();
        }
        true
    }

    /// Something recorded waits for its batch to be done: [`Self::save`] then.
    const fn waits(&self) -> bool {
        !self.pictures.is_empty() || self.offscreen.waits()
    }

    fn save(&mut self, d: &ash::Device, m: &Memory) {
        self.offscreen.report(d);
        self.pictures.save(m);
    }

    /// The GPU is idle, and no batch is open.
    pub(super) fn destroy(&mut self, d: &ash::Device) {
        let mut was = take(self);
        let Some(m) = memory::memory() else { return };
        was.passes.destroy((d, &m));
        was.atlas.destroy(&m);
        was.lookup.destroy(&m);
        was.pictures.lose(&m);
        was.offscreen.destroy(d, &m);
    }
}

/// `f` on the presenter and the open batch, when there is one.
fn recorded(f: impl FnOnce(&mut Presenter, At<'_>) -> bool) -> bool {
    let mut gpu = gpu();
    let Some(Gpu {
        device, presenter, ..
    }) = &mut *gpu
    else {
        return false;
    };
    let (Some(m), Some(r)) = (memory::memory(), batches::recording()) else {
        return false;
    };
    let at = At {
        d: device,
        m: &m,
        r,
    };
    f(presenter, at)
}

/// Records a finished frame, with the host's overlay, into the image it is shown in. Whether the touch
/// buttons were drawn with their pictures.
///
/// # Safety
/// `f`'s handles are live, and a batch is being recorded outside a pass.
pub(super) unsafe fn show(f: &Shown) -> bool {
    // SAFETY: the caller's contract.
    recorded(|p, at| unsafe { p.show(at, f) })
}

/// The kind (`hdr::OUT_*`) of image `RSX_PP_OFFSCREEN` asks for.
pub(super) fn offscreen() -> Option<i32> {
    static OUT: OnceLock<Option<i32>> = OnceLock::new();
    *OUT.get_or_init(|| offscreen::asked().map(|(_, out)| out))
}

/// As [`show`], into `RSX_PP_OFFSCREEN`'s image: what `f` says of the shown one is not looked at.
///
/// # Safety
/// As [`show`].
pub(super) unsafe fn show_offscreen(f: &Shown) -> bool {
    // SAFETY: the caller's contract.
    recorded(|p, at| unsafe { p.show_offscreen(at, f) })
}

/// A frame was copied for a file, or timed. Once its batch is done: [`done`].
pub(super) fn waits() -> bool {
    gpu().as_ref().is_some_and(|g| g.presenter.waits())
}

/// Writes them, or gives them up when the batch never `ran`.
pub(super) fn done(ran: bool) {
    if let (Some(g), Some(m)) = (&mut *gpu(), memory::memory()) {
        if ran {
            g.presenter.save(&g.device, &m);
        } else {
            g.presenter.pictures.lose(&m);
        }
    }
}

/// The images frames were shown in are about to go.
pub(super) fn forget() {
    if let (Some(g), Some(m)) = (&mut *gpu(), memory::memory()) {
        g.presenter.passes.direct.forget(&m);
    }
}

/// The frame blitted into `rect` of the shown image, with black around it.
///
/// # Safety
/// As [`Presenter::show`].
unsafe fn plain(at: At<'_>, f: &Shown, o: &HostOptions, rect: Rect) {
    let filter = if o.upscale == UPSCALE_NEAREST {
        vk::Filter::NEAREST
    } else {
        vk::Filter::LINEAR
    };
    let region = [blit(f.size, rect)];
    let (d, cmd) = (at.d, at.r.cmd);
    // SAFETY: the caller's contract.
    unsafe {
        if rect != whole(f.to_size) {
            let black = vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            };
            d.cmd_clear_color_image(cmd, f.to, SHOWN, &black, &[COLOUR]);
            let cleared = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
            let transfer = vk::PipelineStageFlags::TRANSFER;
            let none = vk::DependencyFlags::empty();
            d.cmd_pipeline_barrier(cmd, transfer, transfer, none, &cleared, &[], &[]);
        }
        d.cmd_blit_image(cmd, f.image, GENERAL, f.to, SHOWN, &region, filter);
    }
}

#[cfg(test)]
mod tests;
