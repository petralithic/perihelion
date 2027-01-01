//! Targets read as textures: a copy, or the depth itself in place.

use super::Engine;
use super::copies::{Rect, blit, copy_region};
use super::objects::{Kind, Object};
use super::open::{First, here, pixels, settle};
use super::targets::{MOST, count};
use crate::rsx::vulkan::batches::{self, barrier};
use crate::rsx::vulkan::d24;
use crate::rsx::vulkan::memory::{Buffer, Desc, Image, memory};
use ash::vk::{self, ImageAspectFlags as Aspects, ImageUsageFlags as Usage};
use std::slice::from_ref;

/// Which copy of a depth is wanted.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Read {
    /// One that costs nothing, when the depth can be read where it is.
    Any,
    /// One apart from the depth, which the draw has as its own.
    Apart,
}

/// How a depth is read without a compare: in R, G and B, as the RSX gives it. In R alone, A Crack in Time's
/// light pass read nothing in .z of the hero's shadow map, and the hero stood in a dark square.
const DEPTH: vk::ComponentMapping = vk::ComponentMapping {
    r: vk::ComponentSwizzle::R,
    g: vk::ComponentSwizzle::R,
    b: vk::ComponentSwizzle::R,
    a: vk::ComponentSwizzle::ONE,
};

impl Engine {
    /// A copy of the first `guest` pixels of a colour target, for a draw that samples what it writes: A
    /// Crack in Time resolves its multisampled scene in place, reading at 1920x704 what it writes at
    /// 960x704. One for each target, which the next copy replaces.
    pub(super) fn colour_copy(&mut self, n: u32, guest: [u32; 2]) -> Option<u32> {
        let from = self.get(n, Kind::Colour)?;
        let guest = least(guest, from.guest_size());
        if guest.contains(&0) {
            return None;
        }
        let size = least(from.pixels(guest, &self.axes), from.size);
        let mut to = from.copy;
        let same =
            |o: &Object| o.kind == Kind::Texture && o.size == size && o.format == from.format;
        let fresh = !same(self.objects.at(to));
        if fresh {
            self.objects.at_mut(n).copy = 0;
            if self.objects.is(to, Kind::Texture) {
                self.release(to);
            }
            to = self.objects.free()?;
            count(3);
            let usage = Usage::SAMPLED | Usage::TRANSFER_DST;
            let image = Self::image(&Desc::flat(from.format, size, usage))?;
            *self.objects.at_mut(to) = Object::texture(from.format, from.bpp, size, image);
            self.objects.at_mut(n).copy = to;
        }
        self.objects.at_mut(to).guest = guest;
        self.read(n);
        let now = self.operation(First::Of(n), here())?;
        let (a, b) = (from.image.image, self.objects.at(to).image.image);
        // SAFETY: live images, in a batch outside a pass.
        unsafe {
            if fresh {
                settle(&self.device, now.cmd, b, Aspects::COLOR);
            }
            self.copy_image(now.cmd, a, b, size);
        }
        Some(to)
    }

    /// A texture for what the backend itself makes, `usage` besides sampled.
    pub(super) fn own_texture(
        &mut self,
        (format, bpp): (vk::Format, u32),
        size: [u32; 2],
        guest: [u32; 2],
        usage: Usage,
    ) -> Option<u32> {
        let n = self.objects.free()?;
        let image = Self::image(&Desc::flat(format, size, usage | Usage::SAMPLED))?;
        *self.objects.at_mut(n) = Object {
            guest,
            ..Object::texture(format, bpp, size, image)
        };
        let Some(now) = self.operation(First::None, here()) else {
            self.release(n);
            return None;
        };
        // SAFETY: a live image, in a batch outside a pass.
        unsafe { settle(&self.device, now.cmd, image.image, Aspects::COLOR) };
        Some(n)
    }

    /// Fills texture `to`, one of `own_texture`'s, from target `n`, which is at least as large.
    pub(super) fn copy_into(&mut self, n: u32, to: u32) -> bool {
        let into = *self.objects.at(to);
        let from = *self.objects.at(n);
        if into.kind != Kind::Texture || into.size[0] > from.size[0] || into.size[1] > from.size[1]
        {
            return false;
        }
        if from.kind == Kind::Depth {
            return self.copies_depth() && self.copy_depth(n, to, into.size);
        }
        if from.format != into.format || self.get(n, Kind::Colour).is_none() {
            return false;
        }
        self.read(n);
        let Some(now) = self.operation(First::Of(n), here()) else {
            return false;
        };
        let (a, b) = (self.objects.at(n).image.image, into.image.image);
        // SAFETY: live images, in a batch outside a pass.
        unsafe { self.copy_image(now.cmd, a, b, into.size) };
        true
    }

    /// Depth `n` read in place: a texture that has only a view of the depth's own image, one for each
    /// target. Copying it took two transfers and ended a pass, 6 times a frame in A Crack in Time.
    pub(super) fn in_place(&mut self, n: u32) -> Option<u32> {
        let of = *self.objects.at(n);
        if !self.depth_in_place || of.kind != Kind::Depth || of.image.image == vk::Image::null() {
            return None;
        }
        let had = *self.objects.at(of.alias);
        // Its number may be something else's by now.
        let had = Some(had).filter(|o| o.kind == Kind::Texture && o.source == n);
        // It is of the image the target has: another scale puts another behind the same number.
        if had.is_some_and(|o| o.source_image == of.image.image && o.size == of.size) {
            return Some(of.alias);
        }
        let Some(view) = Self::view(&of, DEPTH, Aspects::DEPTH) else {
            if !std::mem::replace(&mut self.said_in_place, true) {
                eprintln!(
                    "[RSX vulkan] engine: no in-place depth view (format {}): depth snapshots copy",
                    of.format.as_raw()
                );
            }
            return None;
        };
        let to = if had.is_some() {
            Some(of.alias)
        } else {
            self.objects.free()
        };
        let old = had.map_or_else(vk::ImageView::null, |o| o.image.view);
        let gone = Image::view_alone(if to.is_some() { old } else { view });
        if let Some(m) = memory() {
            m.destroy_image(gone);
        }
        let to = to?;
        *self.objects.at_mut(to) = Object {
            guest: of.guest,
            scale: of.scale,
            source: n,
            source_image: of.image.image,
            ..Object::texture(vk::Format::R32_SFLOAT, 4, of.size, Image::view_alone(view))
        };
        // Another view under a number already bound.
        self.objects.changed();
        self.objects.at_mut(n).alias = to;
        Some(to)
    }

    /// Whether depths copy out as floats, or can be made them.
    fn copies_depth(&mut self) -> bool {
        use vk::Format as F;
        let format = self.layout.depth;
        let can = matches!(
            format,
            F::D24_UNORM_S8_UINT | F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT
        );
        if !can && !std::mem::replace(&mut self.said_format, true) {
            eprintln!(
                "[RSX vulkan] engine: unsupported depth snapshot format {}",
                format.as_raw()
            );
        }
        can
    }

    /// The first `guest` pixels of a depth target as a texture of `whole`, the far plane outside them.
    ///
    /// Each target has one, filled again each time, and a spare for a second size: two passes that read a
    /// depth at different sizes don't make a texture each time.
    pub(super) fn depth_copy(
        &mut self,
        n: u32,
        guest: [u32; 2],
        whole: [u32; 2],
        how: Read,
    ) -> Option<u32> {
        if !self.objects.is(n, Kind::Depth) || !self.copies_depth() {
            return None;
        }
        let of = *self.objects.at(n);
        let whole = if whole.contains(&0) { guest } else { whole };
        let guest = least(least(guest, of.guest_size()), whole);
        if whole.iter().any(|&v| v > MOST) || guest.contains(&0) {
            return None;
        }
        // From here on in the image's pixels.
        let size = of.pixels(whole, &self.axes);
        let part = least(least(of.pixels(guest, &self.axes), of.size), size);
        let all = part == of.size && size == part;
        if how == Read::Any {
            self.objects.at_mut(n).copied = 0;
            if all && let Some(to) = self.in_place(n) {
                self.read(n);
                self.in_place_reads += 1;
                return Some(to);
            }
        }
        let to = match self.copy_of_size(n, size) {
            Some(to) => to,
            None => self.new_depth_copy(n, size)?,
        };
        let o = self.objects.at_mut(to);
        (o.guest, o.scale) = (whole, of.scale);
        if !self.copy_depth(n, to, part) {
            return None;
        }
        // Only one of all of it does for a draw that has the depth as its own.
        if all {
            self.objects.at_mut(n).copied = 1;
        }
        self.dump(to, whole, part);
        Some(to)
    }

    /// Depth `n`'s copy when it has one this large, which may be its spare.
    fn copy_of_size(&mut self, n: u32, size: [u32; 2]) -> Option<u32> {
        let of = *self.objects.at(n);
        let is = |e: &Self, n: u32| e.objects.is(n, Kind::Texture);
        if !is(self, of.copy) {
            self.objects.at_mut(n).copy = 0;
            return None;
        }
        if self.objects.at(of.copy).size == size {
            return Some(of.copy);
        }
        let spare = Some(of.spare).filter(|&s| is(self, s));
        let found = spare.filter(|&s| self.objects.at(s).size == size);
        let o = self.objects.at_mut(n);
        (o.spare, o.copy) = (of.copy, found.unwrap_or(0));
        if found.is_none()
            && let Some(s) = spare
        {
            self.release(s);
        }
        found
    }

    fn new_depth_copy(&mut self, n: u32, size: [u32; 2]) -> Option<u32> {
        let to = self.objects.free()?;
        count(4);
        let format = vk::Format::R32_SFLOAT;
        let usage = Usage::SAMPLED | Usage::TRANSFER_DST | Usage::TRANSFER_SRC;
        let image = Self::image(&Desc::flat(format, size, usage).swizzle(DEPTH))?;
        *self.objects.at_mut(to) = Object::texture(format, 4, size, image);
        self.objects.at_mut(n).copy = to;
        let now = self.operation(First::None, here())?;
        // SAFETY: a live image, in a batch outside a pass.
        unsafe { settle(&self.device, now.cmd, image.image, Aspects::COLOR) };
        Some(to)
    }

    /// The first `part` pixels of depth `n` into R32F texture `to`, through a buffer: D32's copy out as
    /// floats, and D24's are made floats there. The far plane fills the rest of `to`.
    pub(super) fn copy_depth(&mut self, n: u32, to: u32, part: [u32; 2]) -> bool {
        let packed = self.layout.depth == vk::Format::D24_UNORM_S8_UINT;
        let Some(between) = self.transfer(pixels(part) * 4) else {
            return false;
        };
        if packed && !d24::ready(&between, part) {
            return false;
        }
        self.read(n);
        let Some(now) = self.operation(First::Of(n), here()) else {
            return false;
        };
        let (from, o) = (self.objects.at(n).image.image, *self.objects.at(to));
        let (layout, whole) = (vk::ImageLayout::GENERAL, Rect::whole(part));
        let d = &self.device;
        // SAFETY: live images and a live buffer with room, in a batch outside a pass.
        unsafe {
            if part != o.size {
                self.clear_colour_image(now.cmd, o.image.image, [1.0; 4]);
                barrier(d, now.cmd);
            }
            let out = copy_region(Aspects::DEPTH, whole);
            d.cmd_copy_image_to_buffer(now.cmd, from, layout, between.buffer, from_ref(&out));
            if packed {
                d24::convert(now.cmd, part);
            } else {
                barrier(d, now.cmd);
            }
            let back = copy_region(Aspects::COLOR, whole);
            let to = o.image.image;
            d.cmd_copy_buffer_to_image(now.cmd, between.buffer, to, layout, from_ref(&back));
        }
        true
    }

    /// Depth `n` for a draw that has it as its own depth too: the copy, made once each time the engine asks
    /// for the depth, as it does after every write to it.
    pub(super) fn depth_apart(&mut self, n: u32) -> Option<u32> {
        let of = *self.objects.at(n);
        if of.kind != Kind::Depth {
            return None;
        }
        if of.copied != 0 && self.objects.is(of.copy, Kind::Texture) {
            return Some(of.copy);
        }
        let guest = of.guest_size();
        let to = self.depth_copy(n, guest, guest, Read::Apart)?;
        self.apart_reads += 1;
        if self.apart_reads.is_power_of_two() {
            let ([w, h], copies) = (guest, self.apart_reads);
            eprintln!(
                "[RSX vulkan] engine: depth {w}x{h} read through a copy ({copies} copies, {} in place)",
                self.in_place_reads
            );
        }
        Some(to)
    }

    /// `RSX_VK_ZSNAP_DUMP`: writes the copy just made, when it is one it wants.
    fn dump(&mut self, to: u32, guest: [u32; 2], part: [u32; 2]) {
        let Some(path) = self.dumps.wants(guest, part) else {
            return;
        };
        let image = self.objects.at(to).image.image;
        let Some(now) = self.operation(First::None, here()) else {
            return;
        };
        let Some(depths) = self.fetch(now, image, Rect::whole(part), 4) else {
            return;
        };
        let mut file = format!("P5 {} {} 255\n", part[0], part[1]).into_bytes();
        // SAFETY: mapped, and the GPU is done with it.
        let (floats, _) = unsafe { depths.bytes() }.as_chunks::<4>();
        file.extend(floats.iter().map(|b| grey(f32::from_ne_bytes(*b))));
        if let Err(e) = std::fs::write(&path, file) {
            eprintln!("[RSX vulkan] {path}: {e}");
        }
        if let Some(m) = memory() {
            m.destroy_buffer(depths);
        }
    }

    /// A buffer of the GPU's of at least `bytes`, for a copy between images through it. The next copy uses it
    /// again, after a barrier.
    pub(super) fn transfer(&mut self, bytes: u64) -> Option<Buffer> {
        if self.between.size >= bytes {
            return Some(self.between);
        }
        self.drop_transfer();
        use vk::BufferUsageFlags as B;
        let converts = if self.layout.depth == vk::Format::D24_UNORM_S8_UINT {
            B::STORAGE_BUFFER
        } else {
            B::empty()
        };
        let usage = B::TRANSFER_SRC | B::TRANSFER_DST | converts;
        let made = memory()?.buffer(bytes.next_power_of_two().max(4 << 20), usage, false);
        self.between = made.inspect_err(|&e| batches::failed(e)).ok()?;
        Some(self.between)
    }

    pub(super) fn drop_transfer(&mut self) {
        d24::forget();
        if let Some(m) = memory() {
            m.destroy_buffer(std::mem::take(&mut self.between));
        }
    }

    /// # Safety
    /// `cmd` is being recorded, outside a pass; the images are live, of one format, in the general layout,
    /// and at least `size` large.
    unsafe fn copy_image(
        &self,
        cmd: vk::CommandBuffer,
        from: vk::Image,
        to: vk::Image,
        size: [u32; 2],
    ) {
        self.count(3, pixels(size));
        let layers = blit(Aspects::COLOR, Rect::default(), Rect::default()).src_subresource;
        let region = vk::ImageCopy {
            src_subresource: layers,
            dst_subresource: layers,
            extent: vk::Extent3D {
                width: size[0],
                height: size[1],
                depth: 1,
            },
            ..Default::default()
        };
        let layout = vk::ImageLayout::GENERAL;
        // SAFETY: the caller's contract.
        unsafe {
            let d = &self.device;
            d.cmd_copy_image(cmd, from, layout, to, layout, from_ref(&region));
        }
    }
}

fn least(a: [u32; 2], b: [u32; 2]) -> [u32; 2] {
    [a[0].min(b[0]), a[1].min(b[1])]
}

fn grey(depth: f32) -> u8 {
    (depth.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// `RSX_VK_ZSNAP_DUMP=DIR[,SKIP]`: after SKIP copies of depths (20,000), the next of each guest size as
/// `z_GUEST_IMAGE.pgm`, near black and far white: what a shadow map holds. 16 files at most.
#[derive(Default)]
pub struct Dumps {
    to: Option<(String, u64)>,
    seen: u64,
    done: Vec<[u32; 2]>,
}

impl Dumps {
    pub fn new(setting: Option<&str>) -> Self {
        let to = setting.map(|s| {
            let (dir, skip) = s.split_once(',').unwrap_or((s, "20000"));
            (dir.to_owned(), skip.trim().parse().unwrap_or(0))
        });
        Self {
            to,
            ..Self::default()
        }
    }

    /// The file for this one, when it is wanted.
    pub fn wants(&mut self, guest: [u32; 2], part: [u32; 2]) -> Option<String> {
        let (dir, skip) = self.to.as_ref()?;
        self.seen += 1;
        if self.seen <= *skip || self.done.len() == 16 || self.done.contains(&guest) {
            return None;
        }
        self.done.push(guest);
        let ([w, h], [pw, ph]) = (guest, part);
        Some(format!("{dir}/z_{w}x{h}_{pw}x{ph}.pgm"))
    }
}
