//! Parts of targets copied to others, at other sizes too, and to main memory.

use super::Engine;
use super::objects::Kind;
use super::open::{First, here, pixels, settle};
use super::targets::COPIED;
use crate::rsx::vulkan::batches::{self, Recording, barrier};
use crate::rsx::vulkan::memory::{Buffer, Desc, Image, memory};
use ash::vk::{self, ImageAspectFlags as Aspects};
use std::slice::from_ref;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Rect {
    pub at: [u32; 2],
    pub size: [u32; 2],
}

impl Rect {
    pub const fn whole(size: [u32; 2]) -> Self {
        Self { at: [0; 2], size }
    }

    /// Where it ends, when that is within `size` and it has any pixels.
    pub(super) fn end_in(&self, size: [u32; 2]) -> Option<[u32; 2]> {
        let end = |i: usize| {
            self.at[i]
                .checked_add(self.size[i])
                .filter(|&e| e <= size[i])
        };
        let ends = [end(0)?, end(1)?];
        (!self.size.contains(&0)).then_some(ends)
    }

    /// Between the pixels its corners become.
    pub(super) fn mapped(&self, to: impl Fn([u32; 2]) -> [u32; 2]) -> Self {
        let (at, end) = (to(self.at), to([0, 1].map(|i| self.at[i] + self.size[i])));
        Self {
            at,
            size: [0, 1].map(|i| end[i] - at[i]),
        }
    }

    fn offsets(&self) -> [vk::Offset3D; 2] {
        let corner = |[x, y]: [u32; 2], z| vk::Offset3D {
            x: x as i32,
            y: y as i32,
            z,
        };
        [
            corner(self.at, 0),
            corner([0, 1].map(|i| self.at[i] + self.size[i]), 1),
        ]
    }
}

const fn layers(aspect_mask: Aspects) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask,
        mip_level: 0,
        base_array_layer: 0,
        layer_count: 1,
    }
}

pub fn blit(aspects: Aspects, from: Rect, to: Rect) -> vk::ImageBlit {
    vk::ImageBlit {
        src_subresource: layers(aspects),
        src_offsets: from.offsets(),
        dst_subresource: layers(aspects),
        dst_offsets: to.offsets(),
    }
}

/// Between part of an image and the start of a buffer, its rows without room between them.
pub fn copy_region(aspects: Aspects, part: Rect) -> vk::BufferImageCopy {
    vk::BufferImageCopy {
        image_subresource: layers(aspects),
        image_offset: part.offsets()[0],
        image_extent: vk::Extent3D {
            width: part.size[0],
            height: part.size[1],
            depth: 1,
        },
        ..Default::default()
    }
}

/// An image that depths go through at one size.
#[derive(Default)]
pub struct Stage {
    image: Image,
    size: [u32; 2],
}

impl Engine {
    /// # Safety
    /// `cmd` is being recorded, outside a pass; the images are live, in the general layout, and have the
    /// rectangles.
    pub(super) unsafe fn blit_image(
        &self,
        cmd: vk::CommandBuffer,
        from: vk::Image,
        to: vk::Image,
        info: &vk::ImageBlit,
        filter: vk::Filter,
    ) {
        let [a, b] = info.dst_offsets;
        self.count(2, pixels([a.x.abs_diff(b.x), a.y.abs_diff(b.y)]));
        let layout = vk::ImageLayout::GENERAL;
        // SAFETY: the caller's contract.
        unsafe {
            let d = &self.device;
            d.cmd_blit_image(cmd, from, layout, to, layout, from_ref(info), filter);
        }
    }

    /// Part of target `from` over part of target `to`, of the same kind, in guest pixels and without a
    /// filter, as the RSX does. A Crack in Time makes the depth of its half-size effects pass so: in main
    /// memory alone, that pass ran against no depth.
    pub(super) fn blit(&mut self, (from, a): (u32, Rect), (to, b): (u32, Rect)) -> bool {
        match self.try_blit((from, a), (to, b)) {
            Ok(done) => done,
            Err(why) => {
                if self.blits_failed < 12 {
                    self.blits_failed += 1;
                    let size = |n: u32| self.objects.at(n).guest_size();
                    eprintln!(
                        "[RSX vulkan] engine: blit {from} -> {to} failed: {why} ({a:?} of {:?}, {b:?} of {:?})",
                        size(from),
                        size(to)
                    );
                }
                false
            }
        }
    }

    fn try_blit(
        &mut self,
        (from, a): (u32, Rect),
        (to, b): (u32, Rect),
    ) -> Result<bool, &'static str> {
        let depths = self.objects.is(from, Kind::Depth) && self.objects.is(to, Kind::Depth);
        let kind = if depths { Kind::Depth } else { Kind::Colour };
        let source = self
            .get(from, kind)
            .ok_or("source is neither a depth nor a colour target")?;
        let target = self
            .get(to, kind)
            .ok_or("destination is not a target of the same kind")?;
        if source.format != target.format {
            return Err("formats differ");
        }
        if a.end_in(source.guest_size()).is_none() || b.end_in(target.guest_size()).is_none() {
            return Err("rectangle outside a target");
        }
        let a = a.mapped(|p| source.pixels(p, &self.axes));
        let b = b.mapped(|p| target.pixels(p, &self.axes));
        self.read(from);
        self.read(to);
        let Some(now) = self.operation(First::All, here()) else {
            return Ok(false);
        };
        let (source, target) = (source.image.image, target.image.image);
        let done = if depths {
            self.blit_depth(now, (source, a), (target, b))
        } else {
            let info = blit(Aspects::COLOR, a, b);
            // SAFETY: live images, in a batch outside a pass, and the rectangles are within them.
            unsafe { self.blit_image(now.cmd, source, target, &info, vk::Filter::NEAREST) };
            true
        };
        // After the operation's start, which made the target's waiting clear and so took it for clear.
        self.clears.written(to);
        Ok(done)
    }

    /// Part of a depth image over part of another. `now` is the operation this is in.
    pub(super) fn blit_depth(
        &mut self,
        now: Recording,
        from: (vk::Image, Rect),
        to: (vk::Image, Rect),
    ) -> bool {
        if !self.blits_depth {
            return self.blit_depth_staged(from, to);
        }
        let info = blit(Aspects::DEPTH, from.1, to.1);
        // SAFETY: live images, in a batch outside a pass, and the rectangles are within them.
        unsafe { self.blit_image(now.cmd, from.0, to.0, &info, vk::Filter::NEAREST) };
        true
    }

    /// The same where the GPU can't blit depths: no Radeon does D32S8, and without these A Crack in Time's
    /// fire, smoke and sparks were drawn through every wall. Through a buffer into an image every GPU can
    /// blit, and back through the buffer.
    fn blit_depth_staged(&mut self, from: (vk::Image, Rect), to: (vk::Image, Rect)) -> bool {
        let sizes = [from.1.size, to.1.size];
        let bytes = sizes.map(|s| pixels(s) * 4);
        let (Some(a), Some(b), Some(between)) = (
            self.stage(0, sizes[0]),
            self.stage(1, sizes[1]),
            self.transfer(bytes[0].max(bytes[1])),
        ) else {
            return false;
        };
        let Some(now) = self.operation(First::None, here()) else {
            return false;
        };
        let (cmd, layout, between) = (now.cmd, vk::ImageLayout::GENERAL, between.buffer);
        let d = &self.device;
        // SAFETY: live images and a live buffer with room, in a batch outside a pass.
        unsafe {
            let out = |image, aspects, part| {
                let region = copy_region(aspects, part);
                d.cmd_copy_image_to_buffer(cmd, image, layout, between, from_ref(&region));
                barrier(d, cmd);
            };
            let back = |image, aspects, part| {
                let region = copy_region(aspects, part);
                d.cmd_copy_buffer_to_image(cmd, between, image, layout, from_ref(&region));
            };
            settle(d, cmd, a, Aspects::COLOR);
            settle(d, cmd, b, Aspects::COLOR);
            out(from.0, Aspects::DEPTH, from.1);
            back(a, Aspects::COLOR, Rect::whole(sizes[0]));
            barrier(d, cmd);
            let info = blit(Aspects::COLOR, Rect::whole(sizes[0]), Rect::whole(sizes[1]));
            self.blit_image(cmd, a, b, &info, vk::Filter::NEAREST);
            barrier(d, cmd);
            out(b, Aspects::COLOR, Rect::whole(sizes[1]));
            back(to.0, Aspects::DEPTH, to.1);
        }
        if !std::mem::replace(&mut self.said_staged, true) {
            let [[a, b], [c, e]] = sizes;
            eprintln!(
                "[RSX vulkan] engine: scaled depth copy through a colour image ({a}x{b} -> {c}x{e})"
            );
        }
        true
    }

    fn stage(&mut self, which: usize, size: [u32; 2]) -> Option<vk::Image> {
        let s = &self.stages[which];
        if s.size[0] >= size[0] && s.size[1] >= size[1] {
            return Some(s.image.image);
        }
        let was = std::mem::take(&mut self.stages[which]);
        memory()?.destroy_image(was.image);
        // D24's words as they are: as floats, the nearer half of them are too small to be sure to survive.
        let format = if self.layout.depth == vk::Format::D24_UNORM_S8_UINT {
            vk::Format::R32_UINT
        } else {
            vk::Format::R32_SFLOAT
        };
        let image = Self::image(&Desc::flat(format, size, COPIED))?;
        self.stages[which] = Stage { image, size };
        Some(image.image)
    }

    pub(super) fn drop_copies(&mut self) {
        self.drop_transfer();
        if let Some(m) = memory() {
            for s in std::mem::take(&mut self.stages) {
                m.destroy_image(s.image);
            }
        }
    }

    /// Part of a colour target or of a depth's copy, in guest pixels, in rows of `pitch` bytes at `out`. One
    /// drawn at another scale is brought to the guest's size first.
    ///
    /// # Safety
    /// `out` is writable for them.
    pub(super) unsafe fn read_back(
        &mut self,
        n: u32,
        part: Rect,
        out: *mut u8,
        pitch: u32,
    ) -> bool {
        let Some((n, o)) = self.readable(n) else {
            return false;
        };
        let row = part.size[0] as usize * o.bpp as usize;
        let inside = part.end_in(o.guest_size()).is_some();
        if out.is_null() || !inside || row == 0 || (pitch as usize) < row {
            return false;
        }
        self.read(n);
        let small = (o.size != o.guest_size())
            .then(|| Self::image(&Desc::flat(o.format, part.size, COPIED)));
        if small == Some(None) {
            return false;
        }
        let small = small.flatten();
        let done = self.operation(First::All, here()).and_then(|now| {
            let Some(small) = small else {
                return self.fetch(now, o.image.image, part, o.bpp);
            };
            // Colours are averaged; an average of depths is no depth at all.
            let filter = if o.format == vk::Format::R8G8B8A8_UNORM {
                vk::Filter::LINEAR
            } else {
                vk::Filter::NEAREST
            };
            let from = part.mapped(|p| o.pixels(p, &self.axes));
            let info = blit(Aspects::COLOR, from, Rect::whole(part.size));
            // SAFETY: live images, in a batch outside a pass, and the rectangles are within them.
            unsafe {
                settle(&self.device, now.cmd, small.image, Aspects::COLOR);
                self.blit_image(now.cmd, o.image.image, small.image, &info, filter);
                barrier(&self.device, now.cmd);
            }
            self.fetch(now, small.image, Rect::whole(part.size), o.bpp)
        });
        let Some(m) = memory() else { return false };
        if let Some(small) = small {
            m.destroy_image(small);
        }
        let Some(done) = done else { return false };
        // SAFETY: mapped, and the GPU is done with it; and the caller's contract.
        unsafe {
            let rows = done.bytes().chunks_exact(row).take(part.size[1] as usize);
            for (y, from) in rows.enumerate() {
                let to = out.add(y * pitch as usize);
                std::ptr::copy_nonoverlapping(from.as_ptr(), to, row);
            }
        }
        m.destroy_buffer(done);
        true
    }

    /// `n`, or for a depth read in place, which has no image of its own, the copy of that depth.
    fn readable(&mut self, n: u32) -> Option<(u32, super::objects::Object)> {
        if let Some(o) = self.get(n, Kind::Colour) {
            return Some((n, o));
        }
        let o = self.get(n, Kind::Texture)?;
        if o.source == 0 {
            return Some((n, o));
        }
        let n = self.depth_apart(o.source)?;
        Some((n, *self.objects.at(n)))
    }

    /// Part of an image in main memory, once the GPU has done everything so far. `now` is the operation this
    /// is in, and ends with it.
    pub(super) fn fetch(
        &mut self,
        now: Recording,
        image: vk::Image,
        part: Rect,
        bpp: u32,
    ) -> Option<Buffer> {
        let m = memory()?;
        let to = vk::BufferUsageFlags::TRANSFER_DST;
        let made = m.buffer(pixels(part.size) * u64::from(bpp), to, true);
        let b = made.inspect_err(|&e| batches::failed(e)).ok()?;
        let region = copy_region(Aspects::COLOR, part);
        let written = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        let (copy, host) = (
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
        );
        let none = vk::DependencyFlags::empty();
        let layout = vk::ImageLayout::GENERAL;
        let d = &self.device;
        // SAFETY: a live image and buffer, in a batch outside a pass.
        let sent = unsafe {
            d.cmd_copy_image_to_buffer(now.cmd, image, layout, b.buffer, from_ref(&region));
            d.cmd_pipeline_barrier(now.cmd, copy, host, none, &[written], &[], &[]);
            self.submit(true, vk::Semaphore::null(), vk::Semaphore::null())
        };
        if sent && m.read_back(&b).is_ok() {
            return Some(b);
        }
        m.destroy_buffer(b);
        None
    }
}
