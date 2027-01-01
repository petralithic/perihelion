//! What the passes read beside the frame: the overlay's atlas, and HDR10's encode as a lookup.

use super::super::batches::{self, Recording};
use super::super::memory::{Desc, Image, Memory};
use super::passes::{COLOUR, Error, GENERAL};
use crate::host_font::Font;
use crate::host_sheet;
use crate::host_ui::layout;
use crate::rsx::hdr;
use ash::vk;
use std::mem::take;

/// Records `bytes`, tightly packed, into all of a `w` x `h` image, whatever it held.
fn fill(
    (d, m, r): (&ash::Device, &Memory, &Recording),
    image: vk::Image,
    [width, height]: [u32; 2],
    bytes: &[u8],
) -> Result<(), vk::Result> {
    let mut own = None;
    let (buffer, offset) = if let Some(offset) = batches::keep(bytes) {
        (r.arena, offset)
    } else {
        let b = m.buffer(bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
        let written = m.write(&b, bytes);
        let buffer = b.buffer;
        own = Some(b);
        if let Err(e) = written {
            if let Some(b) = own {
                m.destroy_buffer(b);
            }
            return Err(e);
        }
        (buffer, 0)
    };
    let region = [vk::BufferImageCopy::default()
        .buffer_offset(offset)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1),
        )
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })];
    let all = vk::PipelineStageFlags::ALL_COMMANDS;
    let new = [vk::ImageMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(GENERAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(COLOUR)];
    // SAFETY: recording outside a pass, with live handles; the buffer holds the image's bytes.
    unsafe {
        d.cmd_pipeline_barrier(
            r.cmd,
            all,
            all,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &new,
        );
        d.cmd_copy_buffer_to_image(r.cmd, buffer, image, GENERAL, &region);
    }
    if let Some(b) = own {
        m.destroy_buffer(b);
    }
    Ok(())
}

const READ: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::SAMPLED.as_raw() | vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
);

/// The font, white with its coverage in alpha, and the sheet of pictures below it.
#[derive(Default)]
pub(super) struct Atlas {
    pub font: Font,
    image: Image,
    size: [u32; 2],
    /// The generations of what the image holds.
    holds: (u32, u32),
}

impl Atlas {
    /// The atlas for a target of `size`.
    pub fn fit(
        &mut self,
        (d, m, r): (&ash::Device, &Memory, &Recording),
        size: [u32; 2],
    ) -> Result<vk::ImageView, Error> {
        let [w, h] = size.map(u32::cast_signed);
        layout::fit(&mut self.font, w, h);
        if self.font.pixels.is_empty() {
            return Err(Error::Font);
        }
        if self.size != [0; 2] && self.holds == (self.font.gen_, host_sheet::generation()) {
            return Ok(self.image.view);
        }
        let (aw, ah) = layout::atlas_size(&self.font);
        let size = [aw, ah].map(i32::cast_unsigned);
        let (px, sheet) = host_sheet::with(|sheet| pixels(&self.font, sheet, size));
        if self.size != size {
            m.destroy_image(take(&mut self.image));
            self.size = [0; 2];
            let desc = Desc::flat(vk::Format::R8G8B8A8_UNORM, size, READ);
            self.image = m.image(&desc)?;
        }
        // Not its size until it is filled.
        self.size = [0; 2];
        fill((d, m, r), self.image.image, size, &px)
            .inspect_err(|_| m.destroy_image(take(&mut self.image)))?;
        self.size = size;
        self.holds = (self.font.gen_, sheet);
        Ok(self.image.view)
    }

    pub fn destroy(&mut self, m: &Memory) {
        m.destroy_image(take(self).image);
    }
}

/// The atlas's pixels, `w` x `h` of RGBA8.
fn pixels(font: &Font, sheet: &[u8], [w, h]: [u32; 2]) -> Vec<u8> {
    let row = w as usize * 4;
    let mut px = vec![0; row * h as usize];
    let fw = font.atlas_w.cast_unsigned() as usize;
    let top = font.pixels.chunks_exact(fw);
    let below = sheet.as_chunks::<{ host_sheet::W * 4 }>().0;
    let (letters, pictures) = px.split_at_mut(row * top.len());
    for (to, from) in letters.chunks_exact_mut(row).zip(top) {
        for (to, &alpha) in to.as_chunks_mut::<4>().0.iter_mut().zip(from) {
            *to = [255, 255, 255, alpha];
        }
    }
    for (to, from) in pictures.chunks_exact_mut(row).zip(below) {
        to[..from.len()].copy_from_slice(from);
    }
    px
}

/// HDR10's encode for one brightness and scale, made again when a setting changes either. Measured on
/// `MoltenVK` (M1 Pro, 2026-12-16): the encode's exp2 and log2 per channel cost about 1 ms a frame at
/// 4K.
#[derive(Default)]
pub(super) struct Lookup {
    image: Image,
    /// The exponent and scale it holds.
    holds: Option<[f32; 2]>,
}

impl Lookup {
    pub fn fit(
        &mut self,
        (d, m, r): (&ash::Device, &Memory, &Recording),
        gamma: f32,
        scale: f32,
    ) -> Result<vk::ImageView, vk::Result> {
        if self.holds != Some([gamma, scale]) {
            const N: u32 = hdr::PQ_LUT_N as u32;
            let size = [N * N, N];
            if self.holds.take().is_none() {
                let desc = Desc::flat(vk::Format::R16G16B16A16_UNORM, size, READ);
                m.destroy_image(take(&mut self.image));
                self.image = m.image(&desc)?;
            }
            let px: Vec<u8> = hdr::pq_lut(hdr::PQ_LUT_N, gamma, scale)
                .into_iter()
                .flat_map(u16::to_ne_bytes)
                .collect();
            fill((d, m, r), self.image.image, size, &px)?;
            self.holds = Some([gamma, scale]);
            eprintln!(
                "[RSX vulkan] HDR10 encode lookup {}x{N} for gamma {gamma:.3}, scale {scale:.4}",
                N * N
            );
        }
        Ok(self.image.view)
    }

    /// What it holds now, the null view for nothing.
    pub fn view(&self) -> vk::ImageView {
        self.image.view
    }

    pub fn destroy(&mut self, m: &Memory) {
        m.destroy_image(take(self).image);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sheet_goes_below_the_letters_at_its_own_width() {
        let font = Font {
            atlas_w: 2,
            atlas_h: 2,
            pixels: vec![1, 2, 3, 4],
            ..Font::default()
        };
        let sheet = vec![9; host_sheet::W * host_sheet::H * 4];
        let (w, h) = (host_sheet::W + 1, host_sheet::H + 2);
        let px = pixels(&font, &sheet, [w as u32, h as u32]);
        let at = |x: usize, y: usize| &px[(y * w + x) * 4..][..4];
        assert_eq!(at(1, 1), [255, 255, 255, 4]);
        assert_eq!(at(2, 1), [0; 4]);
        assert_eq!(at(host_sheet::W - 1, 2), [9; 4]);
        assert_eq!(at(host_sheet::W, h - 1), [0; 4]);
        assert_eq!(at(0, h - 1), [9; 4]);
    }
}
