//! The game's textures. The draw engine decodes each level to rows and hands them over; the order of the
//! channels is the view's.

use super::Engine;
use super::objects::{Kind, Object};
use super::open::{First, here, settle};
use super::targets::{MOST, count};
use crate::rsx::soft_texture::rsx_soft_decode;
use crate::rsx::texmask;
use crate::rsx::texture::{REMAP_ONE, component_remap_env};
use crate::rsx::vulkan::batches::{self, Room, barrier};
use crate::rsx::vulkan::features;
use crate::rsx::vulkan::memory::{Buffer, Desc, Image, memory};
use ash::vk::{self, ImageAspectFlags as Aspects, ImageUsageFlags as Usage};
use std::slice::from_ref;

/// What one of `rsx_be_format` is here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    pub vulkan: vk::Format,
    /// Bytes a texel, or a block of 4x4.
    pub bytes: u32,
    pub blocks: bool,
}

pub const R16: u32 = 7;
pub const R16G16: u32 = 8;
const ASTC: u32 = 15;

pub const fn format(f: u32) -> Option<Format> {
    use vk::Format as F;
    let (vulkan, bytes) = match f {
        1 => (F::R8_UNORM, 1),
        2 => (F::R8G8_UNORM, 2),
        3 => (F::R8G8B8A8_UNORM, 4),
        4 => (F::BC1_RGBA_UNORM_BLOCK, 8),
        5 => (F::BC2_UNORM_BLOCK, 16),
        6 => (F::BC3_UNORM_BLOCK, 16),
        R16 => (F::R16_UNORM, 2),
        R16G16 => (F::R16G16_UNORM, 4),
        9 => (F::R16G16_SFLOAT, 4),
        10 => (F::R16G16B16A16_SFLOAT, 8),
        11 => (F::R32_SFLOAT, 4),
        12 => (F::R32G32B32A32_SFLOAT, 16),
        13 => (F::BC5_UNORM_BLOCK, 16),
        14 => (F::BC7_UNORM_BLOCK, 16),
        ASTC => (F::ASTC_4X4_UNORM_BLOCK, 16),
        16 => (F::BC4_UNORM_BLOCK, 8),
        _ => return None,
    };
    let blocks = matches!(f, 4..=6 | 13..=16);
    Some(Format {
        vulkan,
        bytes,
        blocks,
    })
}

/// The formats a target can have, which have render passes, and their bytes a pixel. A Crack in Time draws
/// its pause menu's backdrop in half floats.
pub fn colour_format(f: u32) -> Option<(vk::Format, u32)> {
    matches!(f, 3 | 10)
        .then(|| format(f).map(|f| (f.vulkan, f.bytes)))
        .flatten()
}

/// How a texture is decoded as it is uploaded, `soft_texture`'s kind, and into what.
///
/// BC is optional in Vulkan, and Mali and PowerVR don't have it; 16-bit UNORM is optional too. They become
/// what every GPU has: BC takes 4 to 8 times the memory.
pub fn decoded(f: u32, has_bc: bool, has_16: impl Fn(vk::Format) -> bool) -> Option<(u8, Format)> {
    let native = format(f)?;
    let to = |vulkan| Format { vulkan, ..native };
    match f {
        4..=6 if !has_bc => Some((f as u8 - 3, to(vk::Format::R8G8B8A8_UNORM))),
        R16 if !has_16(native.vulkan) => Some((4, to(vk::Format::R16_SFLOAT))),
        R16G16 if !has_16(native.vulkan) => Some((4, to(vk::Format::R16G16_SFLOAT))),
        _ => Some((0, native)),
    }
}

/// NV4097's TEXTURE_CONTROL1 crossbar.
pub fn channels(remap: u32, rsx_format: u32) -> vk::ComponentMapping {
    use vk::ComponentSwizzle as S;
    // In the order A, R, G, B: which uploaded channel each takes, or a constant.
    let sel = component_remap_env(remap, rsx_format & 0x9F);
    let of = |sel| match sel {
        0 => S::R,
        1 => S::G,
        2 => S::B,
        3 => S::A,
        REMAP_ONE => S::ONE,
        _ => S::ZERO,
    };
    vk::ComponentMapping {
        r: of(sel[1]),
        g: of(sel[2]),
        b: of(sel[3]),
        a: of(sel[0]),
    }
}

/// Rows of texels or blocks in main memory.
#[derive(Clone, Copy)]
pub struct Rows {
    pub from: *const u8,
    /// From one to the next.
    pub pitch: u32,
    pub rows: u32,
    /// What there is of each.
    pub bytes: usize,
}

impl Rows {
    /// # Safety
    /// They are readable, and `to` as long as all of them.
    unsafe fn copy(&self, to: *mut u8) {
        for y in 0..self.rows as usize {
            // SAFETY: the caller's contract.
            unsafe {
                let from = self.from.add(y * self.pitch as usize);
                std::ptr::copy_nonoverlapping(from, to.add(y * self.bytes), self.bytes);
            }
        }
    }
}

impl Engine {
    /// A command buffer that runs just before the open batch, for what nothing in it has used yet: it ends
    /// no pass.
    fn ahead(&self) -> Option<vk::CommandBuffer> {
        (self.hoists && batches::open()).then(batches::ahead)?
    }

    /// Copies `rows` to a layer and level of an image in the general layout, `size` texels, in `ahead` or
    /// else in the batch. False when there is no room for them. No clear waits for what it writes.
    ///
    /// The rows are the caller's to have made sure of: they are readable.
    pub(super) fn upload_rows(
        &mut self,
        image: vk::Image,
        [layer, level]: [u32; 2],
        size: [u32; 2],
        rows: &Rows,
        ahead: Option<vk::CommandBuffer>,
    ) -> bool {
        let rows = Rows {
            bytes: rows.bytes.min(rows.pitch as usize),
            ..*rows
        };
        let now = if ahead.is_some() {
            batches::recording()
        } else {
            self.operation(First::None, here())
        };
        let (Some(now), Some(m)) = (now, memory()) else {
            return false;
        };
        let bytes = rows.bytes as u64 * u64::from(rows.rows);
        // From the batch's arena when they fit, else from a buffer that goes with the batch.
        let mut own = Buffer::default();
        let (from, at) = if let Some(mut room) = Room::take(bytes, 0, 16) {
            // SAFETY: the caller's contract, and the room is theirs.
            unsafe { rows.copy(room.bytes().as_mut_ptr()) };
            (now.arena, room.at())
        } else {
            let made = m.buffer(bytes, vk::BufferUsageFlags::TRANSFER_SRC, true);
            match made.inspect_err(|&e| batches::failed(e)) {
                Ok(b) => own = b,
                Err(_) => return false,
            }
            if own.coherent == 0 {
                m.destroy_buffer(own);
                return false;
            }
            // SAFETY: as above.
            unsafe { rows.copy(own.at.cast()) };
            (own.buffer, 0)
        };
        let region = vk::BufferImageCopy {
            buffer_offset: at,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: Aspects::COLOR,
                mip_level: level,
                base_array_layer: layer,
                layer_count: 1,
            },
            image_extent: vk::Extent3D {
                width: size[0],
                height: size[1],
                depth: 1,
            },
            ..Default::default()
        };
        let layout = vk::ImageLayout::GENERAL;
        let d = &self.device;
        // SAFETY: a command buffer being recorded outside a pass, and live images and buffers.
        unsafe {
            if let Some(cmd) = ahead {
                barrier(d, cmd);
            }
            let cmd = ahead.unwrap_or(now.cmd);
            d.cmd_copy_buffer_to_image(cmd, from, image, layout, from_ref(&region));
        }
        m.destroy_buffer(own);
        true
    }

    /// A texture whose levels are still to come. None for what the GPU has no format for.
    pub(super) fn texture(
        &mut self,
        f: u32,
        size: [u32; 2],
        levels: u32,
        cube: bool,
        swizzle: vk::ComponentMapping,
    ) -> Option<u32> {
        let native = format(f)?;
        // BC4, BC5 and BC7 come from texture packs alone, which pick another format without BC. A linear 3D
        // texture comes as its slices on top of each other, so it can be taller than others.
        let has = match f {
            13 | 14 | 16 => self.with.bc != 0,
            ASTC => self.with.astc != 0,
            _ => true,
        };
        let [w, h] = size;
        let fits =
            (1..=MOST).contains(&w) && h != 0 && h <= texmask::height_limit(self.with.tallest);
        if !has || !fits || (cube && w != h) {
            return None;
        }
        let samples = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_DST;
        let has_16 = |f| features(f).contains(samples);
        let (soft, made) = decoded(f, self.with.bc != 0, has_16)?;
        let n = self.objects.free()?;
        count(2);
        let desc = Desc::flat(made.vulkan, size, Usage::SAMPLED | Usage::TRANSFER_DST)
            .levels(levels.max(1))
            .swizzle(swizzle);
        let image = Self::image(&if cube { desc.cube() } else { desc })?;
        let (bpp, block) = if native.blocks {
            (0, native.bytes)
        } else {
            (native.bytes, 0)
        };
        *self.objects.at_mut(n) = Object {
            soft,
            cube: u8::from(cube),
            block,
            ..Object::texture(made.vulkan, bpp, size, image)
        };
        // Ahead of the batch when it can, so that its uploads can go there too.
        let cmd = self
            .ahead()
            .or_else(|| self.operation(First::None, here()).map(|now| now.cmd));
        let Some(cmd) = cmd else {
            self.release(n);
            return None;
        };
        // SAFETY: a command buffer being recorded outside a pass, and a live image.
        unsafe { settle(&self.device, cmd, image.image, Aspects::COLOR) };
        Some(n)
    }

    /// A level of a texture's face.
    ///
    /// # Safety
    /// `rows` rows are readable at `from`, `pitch` bytes each.
    pub(super) unsafe fn upload(
        &mut self,
        n: u32,
        [face, level]: [u32; 2],
        size: [u32; 2],
        (from, pitch, rows): (*const u8, u32, u32),
    ) {
        let o = *self.objects.at(n);
        let faces = if o.cube != 0 { 6 } else { 1 };
        let nothing = from.is_null() || pitch == 0 || rows == 0;
        if n == 0 || o.kind != Kind::Texture || nothing || face >= faces {
            return;
        }
        let [w, h] = size;
        let bytes = if o.block != 0 {
            w.div_ceil(4) as usize * o.block as usize
        } else {
            w as usize * o.bpp as usize
        };
        // In the batch, in its place, once a draw of it has sampled the texture.
        let unused = batches::open() && batches::recording().is_some_and(|n| n.epoch != o.epoch);
        let ahead = unused.then(|| self.ahead()).flatten();
        let image = o.image.image;
        if o.soft == 0 {
            let rows = Rows {
                from,
                pitch,
                rows,
                bytes,
            };
            self.upload_rows(image, [face, level], size, &rows, ahead);
            return;
        }
        let (bytes, out) = if o.soft == 4 {
            (bytes, rows)
        } else {
            (w as usize * 4, h)
        };
        let need = bytes * out as usize;
        let mut decoded = std::mem::take(&mut self.decoded);
        if decoded.len() < need {
            decoded.resize(need, 0);
        }
        let to = decoded.as_mut_ptr();
        // SAFETY: the caller's contract, and there is room for the level.
        unsafe { rsx_soft_decode(o.soft.into(), w, out, from, pitch, rows, to, need) };
        let rows = Rows {
            from: to,
            pitch: bytes as u32,
            rows: out,
            bytes,
        };
        self.upload_rows(image, [face, level], size, &rows, ahead);
        // Kept for the next, unless it is a rare large one's.
        if decoded.len() <= 16 << 20 {
            self.decoded = decoded;
        }
    }

    /// A replacement's normals, roughness and metal, and light given off, bound beside it on unit 0.
    pub(super) fn texture_maps(&mut self, n: u32, maps: [u32; 3]) {
        if self.objects.is(n, Kind::Texture) {
            let maps = maps.map(|m| {
                if self.objects.is(m, Kind::Texture) {
                    m
                } else {
                    0
                }
            });
            self.objects.at_mut(n).maps = maps;
            self.objects.changed();
        }
    }

    /// A colour target with its channels in another order: a view of the same image, which stays until the
    /// target goes.
    pub(super) fn surface_view(&mut self, target: u32, remap: u32, rsx_format: u32) -> Option<u32> {
        let of = self.get(target, Kind::Colour)?;
        // Of its own views alone: a search of all objects was 7% of the thread in Zolar Forest.
        let mut n = of.views;
        while n != 0 {
            let v = self.objects.at(n);
            if (v.remap, v.rsx_format) == (remap, rsx_format) {
                return Some(n);
            }
            n = v.next_view;
        }
        let n = self.objects.free()?;
        let view = Self::view(&of, channels(remap, rsx_format), Aspects::COLOR)?;
        *self.objects.at_mut(n) = Object {
            kind: Kind::View,
            format: of.format,
            size: of.size,
            guest: of.guest,
            image: Image::view_alone(view),
            copy: target,
            remap,
            rsx_format,
            next_view: of.views,
            ..Object::default()
        };
        self.objects.at_mut(target).views = n;
        Some(n)
    }

    /// Another view of a target's image.
    pub(super) fn view(
        o: &Object,
        swizzle: vk::ComponentMapping,
        aspects: Aspects,
    ) -> Option<vk::ImageView> {
        let desc = Desc::flat(o.format, o.size, Usage::SAMPLED)
            .swizzle(swizzle)
            .aspects(aspects);
        // SAFETY: a live object's image is live.
        unsafe { memory()?.view(o.image.image, &desc) }.ok()
    }
}
