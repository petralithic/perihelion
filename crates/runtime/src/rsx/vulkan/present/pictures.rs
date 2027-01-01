//! Frames read back from the GPU: photo mode's pictures and the screenshots the developer's script
//! asks for. The copy is recorded with the frame, and saved once its batch is done.

use super::super::memory::{Buffer, Memory};
use super::passes::GENERAL;
use crate::photo;
use crate::rsx::hdr;
use ash::vk;

/// What becomes of a picture.
#[derive(Debug)]
pub(super) enum For {
    Photo,
    /// A file of the frame as it was composed: RGBA8, or half floats of linear light.
    Shot {
        path: String,
        floats: bool,
    },
    /// A file of the offscreen image, an `hdr::OUT_*`, as PQ.
    Offscreen {
        path: String,
        out: i32,
    },
}

impl For {
    const fn pixel(&self) -> u64 {
        match self {
            Self::Shot { floats: true, .. } => 8,
            Self::Offscreen { out, .. } if *out == hdr::OUT_LINEAR => 8,
            _ => 4,
        }
    }
}

struct Picture {
    buffer: Buffer,
    size: [u32; 2],
    what: For,
}

#[derive(Default)]
pub(super) struct Pictures(Vec<Picture>);

impl Pictures {
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// A buffer for `size` pixels, and the copy from `at` in the image into it.
    pub fn take(
        &mut self,
        m: &Memory,
        what: For,
        [x, y]: [i32; 2],
        size: [u32; 2],
    ) -> Result<(vk::Buffer, vk::BufferImageCopy), vk::Result> {
        let bytes = u64::from(size[0]) * u64::from(size[1]) * what.pixel();
        let buffer = m.buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST, true)?;
        let region = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D { x, y, z: 0 })
            .image_extent(vk::Extent3D {
                width: size[0],
                height: size[1],
                depth: 1,
            });
        let to = buffer.buffer;
        self.0.push(Picture { buffer, size, what });
        Ok((to, region))
    }

    /// Records a picture of an image in the general layout.
    ///
    /// # Safety
    /// `cmd` is being recorded outside a pass, after a barrier for the image.
    pub unsafe fn record(
        &mut self,
        (d, m, cmd): (&ash::Device, &Memory, vk::CommandBuffer),
        image: vk::Image,
        what: For,
        at: [i32; 2],
        size: [u32; 2],
    ) -> Result<(), vk::Result> {
        let (to, region) = self.take(m, what, at, size)?;
        // SAFETY: the caller's contract; the buffer holds the region.
        unsafe { d.cmd_copy_image_to_buffer(cmd, image, GENERAL, to, &[region]) };
        Ok(())
    }

    /// Their batch is done.
    pub fn save(&mut self, m: &Memory) {
        for p in self.0.drain(..) {
            // SAFETY: the GPU is done with it, and nothing else has it.
            let px = m
                .read_back(&p.buffer)
                .ok()
                .map(|()| unsafe { p.buffer.bytes() });
            save(&p.what, px, p.size);
            m.destroy_buffer(p.buffer);
        }
    }

    /// Their batch never ran.
    pub fn lose(&mut self, m: &Memory) {
        for p in self.0.drain(..) {
            save(&p.what, None, p.size);
            m.destroy_buffer(p.buffer);
        }
    }
}

fn save(what: &For, px: Option<&[u8]>, [w, h]: [u32; 2]) {
    if matches!(what, For::Photo) {
        photo::picture(px, w, h);
        return;
    }
    let Some(px) = px else { return };
    let (path, bytes, said) = match what {
        For::Photo => return,
        For::Shot { path, floats: true } => {
            let (pfm, peak) = hdr::pfm_from_f16(px, w, h, w as usize * 8);
            let said = format!(
                "composed HDR frame (linear, 1.0 = paper white in the swapchain's units; brightest {peak:.3})"
            );
            (format!("{path}.pfm"), pfm, said)
        }
        For::Shot { path, .. } => (path.clone(), ppm(px, w, h), "composed frame".to_owned()),
        For::Offscreen { path, out } => {
            let bytes = w as usize * what.pixel() as usize;
            let Some((ppm, peak)) = hdr::pq_ppm(px, w, h, bytes, *out) else {
                return;
            };
            let primaries = if *out == hdr::OUT_PQ {
                "BT.2020"
            } else {
                "BT.709"
            };
            let said = format!(
                "[pp-offscreen] frame (PQ, {primaries} primaries; brightest {peak:.0} nits)"
            );
            (path.clone(), ppm, said)
        }
    };
    match std::fs::write(&path, bytes) {
        Ok(()) => eprintln!("[RSX vulkan] {said} written to {path}"),
        Err(e) => eprintln!("[RSX vulkan] {path}: {e}"),
    }
}

fn ppm(rgba: &[u8], w: u32, h: u32) -> Vec<u8> {
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    ppm.reserve(w as usize * h as usize * 3);
    ppm.extend(
        rgba.as_chunks::<4>()
            .0
            .iter()
            .flat_map(|&[r, g, b, _]| [r, g, b]),
    );
    ppm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ppm_leaves_the_alpha_out() {
        let ppm = ppm(&[1, 2, 3, 4, 5, 6, 7, 8], 2, 1);
        assert_eq!(ppm, b"P6\n2 1\n255\n\x01\x02\x03\x05\x06\x07");
    }

    #[test]
    fn a_pixel_of_each() {
        let shot = |floats| For::Shot {
            path: String::new(),
            floats,
        };
        let offscreen = |out| For::Offscreen {
            path: String::new(),
            out,
        };
        let sizes = [
            For::Photo,
            shot(false),
            shot(true),
            offscreen(hdr::OUT_LINEAR),
            offscreen(hdr::OUT_PQ),
        ]
        .map(|f| f.pixel());
        assert_eq!(sizes, [4, 4, 8, 8, 4]);
    }
}
