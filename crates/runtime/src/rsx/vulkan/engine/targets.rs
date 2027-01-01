//! What the game draws into: colour and depth targets, their clears, and what goes with them.

use super::Engine;
use super::clears::{Target, Value};
use super::copies::{Rect, blit};
use super::objects::{Axes, Kind, LIMIT, Object, Over, scaled};
use super::open::{First, here, pixels, settle};
use super::textures::{Rows, channels, colour_format};
use crate::rsx::depth_maps;
use crate::rsx::draw::engine::ffi::rsx_depth_target_scale;
use crate::rsx::ffi::rsx_fx_released;
use crate::rsx::vulkan::batches::{self, barrier};
use crate::rsx::vulkan::memory::{Desc, Image, Like, Memory, memory};
use ash::vk::{self, ImageAspectFlags as Aspects, ImageUsageFlags as Usage};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The largest a target can be, a side.
pub const MOST: u32 = 4096;
/// The far plane, where a depth target starts.
pub const FAR: vk::ClearDepthStencilValue = vk::ClearDepthStencilValue {
    depth: 1.0,
    stencil: 0,
};
pub const COPIED: Usage =
    Usage::from_raw(Usage::TRANSFER_SRC.as_raw() | Usage::TRANSFER_DST.as_raw());
/// A colour target's.
pub const COLOUR: Usage =
    Usage::from_raw(Usage::COLOR_ATTACHMENT.as_raw() | Usage::SAMPLED.as_raw() | COPIED.as_raw());

/// Images made, for the stats: colour and depth targets, textures, and copies of colours and depths.
pub static MADE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

pub fn count(purpose: usize) {
    MADE[purpose].fetch_add(1, Relaxed);
}

/// A depth image that is no target: for draws without one of their own.
#[derive(Default)]
pub struct Scratch {
    image: Image,
    size: [u32; 2],
}

/// Why a shadow map goes back to the scene's scale, for the log.
#[derive(Clone, Copy)]
pub struct Shared {
    pub colour_mask: u32,
    pub targets: u32,
    pub reads_position: bool,
}

impl Engine {
    fn like(&self, kind: Kind, format: vk::Format, size: [u32; 2]) -> Like {
        Like {
            kind: kind as u32,
            format: format.as_raw(),
            size,
        }
    }

    /// An image for a target: a released one like it, or a new one. Its contents are nothing yet.
    fn target_image(&self, kind: Kind, format: vk::Format, size: [u32; 2]) -> Option<Image> {
        let kept = memory()?.unpark(self.like(kind, format, size));
        if kept.is_some() {
            return kept;
        }
        if kind == Kind::Colour {
            count(0);
            return Self::image(&Desc::flat(format, size, COLOUR));
        }
        count(1);
        let read = if self.depth_in_place {
            Usage::SAMPLED
        } else {
            Usage::empty()
        };
        let usage = Usage::DEPTH_STENCIL_ATTACHMENT | read | COPIED;
        Self::image(&Desc::flat(format, size, usage).aspects(self.layout.depth_aspects))
    }

    /// Keeps a target's image for the next one like it.
    fn park(&self, o: &Object) {
        let each = match (o.kind, o.bpp) {
            (Kind::Depth, _) => 8,
            (_, 0) => 4,
            (_, bpp) => bpp,
        };
        if let Some(m) = memory() {
            let like = self.like(o.kind, o.format, o.size);
            m.park(o.image, like, pixels(o.size) * u64::from(each));
        }
    }

    /// Object `n` when it is a `kind`. A colour target nothing used yet gets its image: asking for it is
    /// using it.
    pub(super) fn get(&mut self, n: u32, kind: Kind) -> Option<Object> {
        self.is_there(n, kind).then(|| *self.objects.at(n))
    }

    /// Whether [`Self::get`] would give it.
    pub(super) fn is_there(&mut self, n: u32, kind: Kind) -> bool {
        let o = self.objects.at(n);
        n != 0 && o.kind == kind && (o.imageless == 0 || self.fill(n))
    }

    /// Gives a colour target its image, transparent black, so that its contents are something.
    pub(super) fn fill(&mut self, n: u32) -> bool {
        let o = *self.objects.at(n);
        let Some(image) = self.target_image(Kind::Colour, o.format, o.size) else {
            return false;
        };
        let to = self.objects.at_mut(n);
        (to.image, to.imageless) = (image, 0);
        // Nothing waits for an image that has just come.
        let Some(now) = self.operation(First::None, here()) else {
            return false;
        };
        // SAFETY: a live image, in a batch outside a pass.
        unsafe {
            settle(&self.device, now.cmd, image.image, Aspects::COLOR);
            self.clear_colour_image(now.cmd, image.image, [0.0; 4]);
        }
        true
    }

    /// # Safety
    /// `cmd` is being recorded, outside a pass, and `image` live, in the general layout.
    pub(super) unsafe fn clear_colour_image(
        &self,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        colour: [f32; 4],
    ) {
        self.count(1, 0);
        let value = vk::ClearColorValue { float32: colour };
        let layout = vk::ImageLayout::GENERAL;
        // SAFETY: the caller's contract.
        unsafe {
            let d = &self.device;
            d.cmd_clear_color_image(cmd, image, layout, &value, &[first(Aspects::COLOR)]);
        }
    }

    /// Clears a new depth image to the far plane.
    ///
    /// # Safety
    /// `cmd` is being recorded, outside a pass, and `image` a live depth one, in the general layout.
    unsafe fn clear_far(&self, cmd: vk::CommandBuffer, image: vk::Image) {
        self.count(1, 0);
        let layout = vk::ImageLayout::GENERAL;
        let range = first(self.layout.depth_aspects);
        // SAFETY: the caller's contract.
        unsafe {
            let d = &self.device;
            d.cmd_clear_depth_stencil_image(cmd, image, layout, &FAR, &[range]);
        }
    }

    pub(super) fn target(&self, n: u32) -> Target {
        let o = self.objects.at(n);
        Target {
            image: o.image.image,
            object: n,
            size: o.size,
        }
    }

    /// A colour target of `guest` pixels, holding `seed`.
    ///
    /// It has no image until something uses it. Every shadow map has a colour target at its address, which
    /// its passes never touch: 64 MB for a map of 1024x1024 at 4x, made and cleared for nothing, as often
    /// as the game's shadow pool moves the map.
    pub(super) fn colour_target(
        &mut self,
        format: u32,
        guest: [u32; 2],
        seed: Option<Rows>,
    ) -> Option<u32> {
        let Some((vulkan, bpp)) = colour_format(format).filter(|_| fits(guest)) else {
            let [w, h] = guest;
            eprintln!("[RSX vulkan] engine: colour target format {format} {w}x{h} not supported");
            return None;
        };
        let n = self.objects.free()?;
        let size = scaled(guest, self.axes.of(guest));
        *self.objects.at_mut(n) = Object {
            kind: Kind::Colour,
            imageless: 1,
            format: vulkan,
            bpp,
            size,
            guest,
            ..Object::default()
        };
        let Some(seed) = seed else { return Some(n) };
        if !self.fill(n) {
            self.release(n);
            return None;
        }
        // It holds the seed, not the clear.
        self.clears.written(n);
        let image = self.objects.at(n).image.image;
        if size == guest {
            self.upload_rows(image, [0, 0], guest, &seed, None);
        } else {
            self.stretch(image, size, vulkan, guest, &seed);
        }
        Some(n)
    }

    /// Fills a target drawn at another scale from what the guest has, through an image of its size.
    fn stretch(
        &mut self,
        to: vk::Image,
        size: [u32; 2],
        format: vk::Format,
        guest: [u32; 2],
        seed: &Rows,
    ) {
        let Some(small) = Self::image(&Desc::flat(format, guest, COPIED)) else {
            return;
        };
        if let Some(now) = self.operation(First::None, here()) {
            // SAFETY: a live image, in a batch outside a pass.
            unsafe { settle(&self.device, now.cmd, small.image, Aspects::COLOR) };
            if self.upload_rows(small.image, [0, 0], guest, seed, None)
                && let Some(now) = self.operation(First::None, here())
            {
                let info = blit(Aspects::COLOR, Rect::whole(guest), Rect::whole(size));
                // SAFETY: as above, and the rectangles are the images'.
                unsafe { self.blit_image(now.cmd, small.image, to, &info, vk::Filter::LINEAR) };
            }
        }
        if let Some(m) = memory() {
            m.destroy_image(small);
        }
    }

    pub(super) fn depth_target(&mut self, guest: [u32; 2]) -> Option<u32> {
        self.new_depth(guest, false)
    }

    /// The depth of a draw over the picture, in place of the title's `of`. 0 without one.
    pub(super) fn over_depth(&mut self, of: u32) -> u32 {
        if !self.objects.is(self.over.depth, Kind::Depth) {
            self.over.depth = self.new_depth(self.axes.picture, true).unwrap_or(0);
        } else if self.over.of != of {
            self.clear_depth(self.over.depth, self.layout.depth_aspects, 1.0, 0);
        }
        self.over.of = of;
        self.over.depth
    }

    fn new_depth(&mut self, guest: [u32; 2], sharp: bool) -> Option<u32> {
        if !fits(guest) {
            return None;
        }
        let [w, h] = guest;
        let n = self.objects.free()?;
        let mut o = Object {
            kind: Kind::Depth,
            format: self.layout.depth,
            guest,
            sharp: sharp.into(),
            scale: if !sharp && depth_maps::is_map(w, h) {
                rsx_depth_target_scale(w, h)
            } else {
                0.0
            },
            ..Object::default()
        };
        o.size = o.pixels(guest, &self.axes);
        o.image = self.target_image(Kind::Depth, o.format, o.size)?;
        *self.objects.at_mut(n) = o;
        self.shadows[0] += u64::from(o.scale > 0.0);
        let Some(now) = self.operation(First::None, here()) else {
            self.release(n);
            return None;
        };
        let aspects = self.layout.depth_aspects;
        // SAFETY: a live image, in a batch outside a pass.
        unsafe { settle(&self.device, now.cmd, o.image.image, aspects) };
        // With the first pass that draws into it, when that can.
        self.clears.add(self.target(n), aspects, &far());
        self.clear_waits(n);
        Some(n)
    }

    /// `n` got a clear, which waits for a pass on it unless `RSX_RP_CLEAR=0`.
    fn clear_waits(&mut self, n: u32) {
        if !self.clears_wait {
            self.flush(First::Of(n), here());
        } else if self.trace.on {
            let [w, h] = self.objects.at(n).size;
            eprintln!("[pass-trace] clear #{n} {w}x{h} waits");
        }
    }

    pub(super) fn clear_colour(&mut self, n: u32, colour: [f32; 4]) {
        if self.get(n, Kind::Colour).is_none() {
            return;
        }
        self.overwritten(n);
        let value = Value {
            colour,
            ..Value::default()
        };
        self.clears.add(self.target(n), Aspects::COLOR, &value);
        self.clear_waits(n);
    }

    pub(super) fn clear_depth(&mut self, n: u32, aspects: Aspects, depth: f32, stencil: u8) {
        let mut aspects = aspects & self.layout.depth_aspects;
        if !self.objects.is(n, Kind::Depth) || aspects.is_empty() {
            return;
        }
        if self.over.of == n && self.over.depth != n {
            self.clear_depth(self.over.depth, aspects, depth, stencil);
        }
        let target = self.target(n);
        // A clear of the whole stencil only sets what its texels hold: a draw that uses it gets the value
        // back first.
        if aspects.contains(Aspects::STENCIL) && self.clears.stencil_is(target, stencil) {
            aspects &= !Aspects::STENCIL;
            if aspects.is_empty() {
                return;
            }
        }
        if aspects.contains(Aspects::DEPTH) {
            self.overwritten(n);
        }
        let value = Value {
            depth,
            stencil,
            ..Value::default()
        };
        self.clears.add(target, aspects, &value);
        self.clear_waits(n);
    }

    /// Gives up the framebuffers with target `n` in them, and ends the pass open in one.
    fn leave(&mut self, n: u32) {
        if self.framebuffers.drop_using(n, self.in_pass()) {
            self.end_pass(here());
        }
    }

    pub(super) fn leave_all(&mut self) {
        self.end_pass(here());
        self.framebuffers.clear();
    }

    /// Releases what was made of a target's image: its views, its copies, and its depth read in place. The
    /// draw engine asks for each again when it wants one.
    fn release_made(&mut self, n: u32) {
        rsx_fx_released(n);
        self.inputs.released(n);
        let o = *self.objects.at(n);
        if o.kind == Kind::Colour {
            let mut next = o.views;
            while next != 0 {
                let (view, v) = (next, *self.objects.at(next));
                next = v.next_view;
                if v.kind == Kind::View && v.copy == n {
                    self.leave(view);
                    self.destroy(&v);
                    *self.objects.at_mut(view) = Object::default();
                }
            }
        } else if o.kind != Kind::Depth {
            return;
        }
        let to = self.objects.at_mut(n);
        (to.copy, to.alias, to.spare, to.views) = (0, 0, 0, 0);
        for made in [o.copy, o.spare] {
            if self.objects.is(made, Kind::Texture) {
                self.release(made);
            }
        }
        if self.objects.is(o.alias, Kind::Texture) && self.objects.at(o.alias).source == n {
            self.release(o.alias);
        }
    }

    fn destroy(&self, o: &Object) {
        if let Some(m) = memory() {
            m.destroy_image(o.image);
        }
    }

    pub(super) fn release(&mut self, n: u32) {
        if n == 0 || n >= LIMIT || self.objects.is(n, Kind::Free) {
            return;
        }
        // A clear that waits for it goes with it.
        self.overwritten(n);
        self.clears.forget(n);
        self.release_made(n);
        let o = *self.objects.at(n);
        match o.kind {
            Kind::View if self.objects.is(o.copy, Kind::Colour) => self.unlink(o.copy, n, &o),
            Kind::Texture if self.objects.is(o.source, Kind::Depth) => {
                let depth = self.objects.at_mut(o.source);
                if depth.alias == n {
                    depth.alias = 0;
                }
            }
            _ => {}
        }
        if matches!(o.kind, Kind::Colour | Kind::Depth) {
            self.leave(n);
            if o.imageless == 0 {
                self.park(&o);
            }
        } else {
            if o.kind == Kind::View {
                self.leave(n);
            }
            self.destroy(&o);
        }
        *self.objects.at_mut(n) = Object::default();
        // Its number can become another's.
        if self.over.of == n {
            self.over.of = 0;
        }
        if self.over.depth == n {
            self.over = Over::default();
        }
    }

    /// Takes view `n`, which is `o`, from its target's.
    fn unlink(&mut self, target: u32, n: u32, o: &Object) {
        let first = &mut self.objects.at_mut(target).views;
        if *first == n {
            *first = o.next_view;
            return;
        }
        let mut at = *first;
        while at != 0 {
            let next = self.objects.at(at).next_view;
            if next == n {
                self.objects.at_mut(at).next_view = o.next_view;
                return;
            }
            at = next;
        }
    }

    /// Puts a shadow map back to the scene's scale for good, its depth stretched onto another image: a pass
    /// also draws colour into it, or reads its position there, or has several targets, and can't be drawn
    /// at its own. The stencil starts at 0 again; shadow passes leave it alone. False when it stays.
    pub(super) fn demote(&mut self, n: u32, why: Shared) -> bool {
        let was = *self.objects.at(n);
        if was.kind != Kind::Depth || was.scale <= 0.0 {
            return true;
        }
        let size = scaled(was.guest, self.axes.scene);
        let Some(image) = self.target_image(Kind::Depth, was.format, size) else {
            return false;
        };
        self.read(n);
        if !self.shrink(n, &was, image, size) {
            if let Some(m) = memory() {
                m.destroy_image(image);
            }
            return false;
        }
        self.leave(n);
        self.park(&was);
        self.shadows[1] += 1;
        if self.shadows[1] <= 8 {
            let [w, h] = was.guest;
            let reads = if why.reads_position {
                ", its position read"
            } else {
                ""
            };
            eprintln!(
                "[RSX vulkan] engine: shadow-scale depth {w}x{h} (x{:.2}) back to the scene's scale: drawn \
                 with colour mask {:08X}, {} targets{reads}",
                was.scale, why.colour_mask, why.targets
            );
        }
        let o = self.objects.at_mut(n);
        (o.image, o.size, o.scale) = (image, size, 0.0);
        // The engine goes on binding the copy it has until the depth is written again, and this draw may
        // not write it: read in place, it is of the new image from now on, under the same number.
        let alias = o.alias;
        if alias != 0 && self.in_place(n).is_none() {
            self.release(alias);
        }
        self.clears.written(n);
        true
    }

    /// `n`'s depth onto `image`, `size` large.
    fn shrink(&mut self, n: u32, from: &Object, image: Image, size: [u32; 2]) -> bool {
        let Some(now) = self.operation(First::Of(n), here()) else {
            return false;
        };
        let (from, to) = (
            (from.image.image, Rect::whole(from.size)),
            (image.image, Rect::whole(size)),
        );
        // SAFETY: live images, in a batch outside a pass.
        unsafe {
            settle(
                &self.device,
                now.cmd,
                image.image,
                self.layout.depth_aspects,
            );
            self.clear_far(now.cmd, image.image);
            barrier(&self.device, now.cmd);
        }
        self.blit_depth(now, from, to)
    }

    /// All targets but shadow maps are drawn at `axes` from now on, once the GPU has nothing left. How
    /// many there were, and how many could not be made. The next frame fills them, as every frame does.
    ///
    /// A colour's views keep their numbers: the queue in front of the engine (`be_proxy`) asks for each once,
    /// for as long as the target lives.
    pub(super) fn rescale(&mut self, axes: Axes) -> Option<[u32; 2]> {
        if batches::recording().is_some() {
            return None;
        }
        // SAFETY: the device is live. A device that is lost has nothing left either.
        let _ = unsafe { self.device.device_wait_idle() };
        self.axes = axes;
        self.leave_all();
        let mut done = [0; 2];
        for n in 1..LIMIT {
            let o = *self.objects.at(n);
            let target = matches!(o.kind, Kind::Colour | Kind::Depth);
            if !target || o.scale > 0.0 || o.guest.contains(&0) {
                continue;
            }
            self.overwritten(n);
            self.objects.at_mut(n).views = 0;
            self.release_made(n);
            self.drop_views(o.views);
            if o.imageless == 0 {
                self.destroy(&o);
            }
            self.clears.forget(n);
            done[0] += 1;
            let to = self.objects.at_mut(n);
            to.size = scaled(o.guest, o.axes(&axes));
            (to.copied, to.image, to.views) = (0, Image::default(), o.views);
            to.imageless = u8::from(o.kind == Kind::Colour);
            let made = match o.kind {
                Kind::Depth => self.refill(n),
                _ => o.views == 0 || self.fill(n) && self.remake_views(n),
            };
            done[1] += u32::from(!made);
        }
        self.objects.changed();
        Some(done)
    }

    /// The views from `first` on lose their image's, and stay in their list.
    fn drop_views(&mut self, first: u32) {
        let mut n = first;
        while n != 0 {
            let v = *self.objects.at(n);
            self.destroy(&v);
            self.objects.at_mut(n).image = Image::default();
            n = v.next_view;
        }
    }

    /// Colour target `n`'s views, of the image it has now.
    fn remake_views(&mut self, n: u32) -> bool {
        let of = *self.objects.at(n);
        let (mut at, mut all) = (of.views, true);
        while at != 0 {
            let v = *self.objects.at(at);
            let view = Self::view(&of, channels(v.remap, v.rsx_format), Aspects::COLOR);
            all &= view.is_some();
            let to = self.objects.at_mut(at);
            to.size = of.size;
            to.image = view.map_or_else(Image::default, Image::view_alone);
            at = v.next_view;
        }
        all
    }

    /// Another image for a depth target, at the far plane.
    fn refill(&mut self, n: u32) -> bool {
        let o = *self.objects.at(n);
        let Some(image) = self.target_image(Kind::Depth, o.format, o.size) else {
            return false;
        };
        self.objects.at_mut(n).image = image;
        let Some(now) = self.operation(First::None, here()) else {
            return false;
        };
        // SAFETY: a live image, in a batch outside a pass.
        unsafe {
            settle(
                &self.device,
                now.cmd,
                image.image,
                self.layout.depth_aspects,
            );
            self.clear_far(now.cmd, image.image);
        }
        true
    }

    /// The colour image a depth-only pass draws with when its own won't do: the pass writes no colour, but
    /// has a colour attachment, and a shadow map's own target is at the scene's scale. One for each
    /// format, as large as the largest map.
    pub(super) fn scratch_colour(&mut self, floats: bool, size: [u32; 2]) -> Option<u32> {
        let (format, bpp) = if floats {
            (vk::Format::R16G16B16A16_SFLOAT, 8)
        } else {
            (vk::Format::R8G8B8A8_UNORM, 4)
        };
        let which = usize::from(floats);
        let (n, mut size) = (self.unwritten[which], size);
        if let Some(o) = self.get(n, Kind::Colour).filter(|o| o.format == format) {
            if covers(o.size, size) {
                return Some(n);
            }
            size = larger(o.size, size);
            self.release(n);
        }
        self.unwritten[which] = 0;
        let n = self.objects.free()?;
        let image = self.target_image(Kind::Colour, format, size)?;
        *self.objects.at_mut(n) = Object {
            kind: Kind::Colour,
            format,
            bpp,
            size,
            guest: size,
            image,
            ..Object::default()
        };
        let Some(now) = self.operation(First::None, here()) else {
            self.release(n);
            return None;
        };
        // SAFETY: a live image, in a batch outside a pass.
        unsafe { settle(&self.device, now.cmd, image.image, Aspects::COLOR) };
        self.unwritten[which] = n;
        Some(n)
    }

    /// A depth at least `size` large for draws without one, or null. With `ignored`, for draws that test
    /// neither depth nor stencil: cleared as each pass begins, and never stored. The other one's contents
    /// carry from pass to pass, from the far plane.
    ///
    /// It grows both ways at once, so that targets wide and tall in turn settle.
    pub(super) fn scratch_depth(&mut self, ignored: bool, size: [u32; 2]) -> vk::ImageView {
        let which = usize::from(ignored);
        let Scratch {
            image: was,
            size: had,
        } = self.scratch[which];
        let made = was.view != vk::ImageView::null();
        if made && covers(had, size) {
            return was.view;
        }
        let size = if made { larger(had, size) } else { size };
        self.leave_all();
        self.scratch[which] = Scratch::default();
        if let Some(m) = memory() {
            m.destroy_image(was);
        }
        let usage = Usage::DEPTH_STENCIL_ATTACHMENT
            | if ignored {
                Usage::TRANSIENT_ATTACHMENT
            } else {
                Usage::TRANSFER_DST
            };
        let aspects = self.layout.depth_aspects;
        let desc = Desc::flat(self.layout.depth, size, usage).aspects(aspects);
        let Some(image) = Self::image(&desc) else {
            return vk::ImageView::null();
        };
        self.scratch[which] = Scratch { image, size };
        let Some(now) = self.operation(First::None, here()) else {
            return vk::ImageView::null();
        };
        // SAFETY: a live image, in a batch outside a pass.
        unsafe {
            settle(&self.device, now.cmd, image.image, aspects);
            if !ignored {
                self.clear_far(now.cmd, image.image);
            }
        }
        image.view
    }

    /// Everything the objects and the scratch images have goes.
    pub(super) fn release_all(&mut self) {
        for n in 1..LIMIT {
            self.release(n);
        }
        if let Some(m) = memory() {
            for s in std::mem::take(&mut self.scratch) {
                m.destroy_image(s.image);
            }
            m.empty_parked();
        }
        self.drop_copies();
    }
}

fn fits(guest: [u32; 2]) -> bool {
    guest.iter().all(|v| (1..=MOST).contains(v))
}

fn covers(has: [u32; 2], size: [u32; 2]) -> bool {
    has[0] >= size[0] && has[1] >= size[1]
}

fn larger(a: [u32; 2], b: [u32; 2]) -> [u32; 2] {
    [a[0].max(b[0]), a[1].max(b[1])]
}

fn far() -> Value {
    Value {
        depth: FAR.depth,
        ..Value::default()
    }
}

/// An image's first level.
fn first(aspect_mask: Aspects) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask,
        level_count: 1,
        layer_count: 1,
        ..Default::default()
    }
}

/// An RGBA8 image of one texel, for a binding with nothing on it: flat (`kind` 0), a cube (1), or one that can be
/// stored to (2). Made with what `begin` starts, and whether it has its texel.
pub fn filled(
    begin: impl FnOnce() -> Option<(Arc<Memory>, vk::CommandBuffer)>,
    kind: u32,
    texel: [u8; 4],
) -> (Image, bool) {
    let stored = if kind == 2 {
        Usage::STORAGE
    } else {
        Usage::empty()
    };
    let usage = Usage::SAMPLED | Usage::TRANSFER_DST | stored;
    let desc = Desc::flat(vk::Format::R8G8B8A8_UNORM, [1, 1], usage);
    let desc = if kind == 1 { desc.cube() } else { desc };
    let Some(image) = Engine::image(&desc) else {
        return (Image::default(), false);
    };
    let Some((m, cmd)) = begin() else {
        return (image, false);
    };
    let value = vk::ClearColorValue {
        float32: texel.map(|v| f32::from(v) / 255.0),
    };
    let faces = vk::ImageSubresourceRange {
        layer_count: vk::REMAINING_ARRAY_LAYERS,
        ..first(Aspects::COLOR)
    };
    let layout = vk::ImageLayout::GENERAL;
    // SAFETY: a live image, in a batch outside a pass.
    unsafe {
        let d = m.device();
        settle(d, cmd, image.image, Aspects::COLOR);
        d.cmd_clear_color_image(cmd, image.image, layout, &value, &[faces]);
    }
    (image, true)
}
