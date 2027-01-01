//! What a replacement pixel program can read and store besides the draw's own textures (`rsx_draw_engine.h`,
//! "Frame inputs"): its pass's depth and colour, textures kept from earlier draws, its own picture of the last
//! frame, the half-resolution passes' result ([`super::half`]), the frame's motion ([`super::motion`]), an
//! upscaler's picture ([`super::upscaled`]), and the highlights for an HDR display.
//! [`frame_fx`] decides which copies are needed.

use super::Engine;
use super::bound::{Bindings, units};
use super::motion::Motion;
use super::objects::{Kind, Object};
use super::open::{First, here};
use super::screens::Screens;
use super::snapshots::Read;
use super::upscaled::Upscaled;
use crate::rsx::be_proxy::backend::MAX_TEXTURES;
use crate::rsx::ffi::frame_fx;
use crate::rsx::frame_fx::{
    self, COLOR, DEPTH, HDR_GAIN, HISTORY_OUT, LIGHTS, PREVIOUS, jitter, jitter_cycle,
};
use crate::rsx::vulkan::screen;
use ash::vk::{self, Format, Handle, ImageUsageFlags as Usage};

/// Places in `Bindings::inputs`: first what is read, in `Views::inputs`'s order, then what is stored to, in
/// `Views::stored`'s.
pub mod at {
    pub const DEPTH: usize = 0;
    pub const COLOUR: usize = 1;
    pub const KEPT: [usize; 2] = [2, 3];
    pub const PREVIOUS: usize = 4;
    pub const NEXT: usize = 5;
    pub const HIGHLIGHTS: usize = 6;
}

/// A draw, before it is recorded.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct Drawing {
    pub(super) framebuffer: vk::Framebuffer,
    /// What its program needs, `frame_fx`'s.
    pub(super) needs: u32,
    /// It reads the half-resolution passes' result.
    pub(super) half: u32,
    /// It reads the frame's motion.
    pub(super) motion: u32,
    /// It reads an upscaler's picture of the frame.
    pub(super) upscaled: u32,
    /// The units it keeps for later programs, each plus one, in the two low bytes.
    pub(super) keeps: u32,
    /// Its first colour target, and its depth, 0 for none of its own.
    pub(super) colour: u32,
    pub(super) depth: u32,
    pub(super) tests_depth: u32,
    pub(super) writes_depth: u32,
    /// Its colours are never read: `colour` is a stand-in.
    pub(super) depth_only: u32,
    /// As `bound::Draw`'s.
    pub(super) size: [u32; 2],
    pub(super) scale: [f32; 2],
}
const _: () = assert!(size_of::<Drawing>() == 64);

/// The scene's depth for a temporal pass, which has none of its own: the frame's largest depth of the
/// history's shape, as it was after the most draws into it, so that a small pass that uses the scene's buffer
/// again later in the frame doesn't replace it. Always that moment's depth, where a snapshot could be one
/// from earlier.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Scene {
    /// The frame this is about.
    frame: u32,
    depth: u32,
    /// Its size in the guest's pixels.
    area: u32,
    /// Since its last clear, and at the best moment so far.
    draws: u32,
    best: u32,
    /// How far the draws' viewports went: a game may draw the scene into a corner and scale it up.
    drawn: [u32; 2],
    /// Ours, and the frame it was filled in.
    copy: u32,
    kept_in: u32,
}

impl Scene {
    /// A draw into `depth` in `frame`, which `area` gives the guest's size of, 0 for one that can't be the
    /// scene's. The viewport ends at `end`, None without one.
    pub(super) fn drawn(
        &mut self,
        frame: u32,
        depth: u32,
        area: impl FnOnce() -> u32,
        end: Option<[u32; 2]>,
    ) {
        if self.frame != frame {
            *self = Self {
                frame,
                copy: self.copy,
                kept_in: self.kept_in,
                ..Self::default()
            };
        }
        if depth == self.depth {
            self.draws += 1;
        } else {
            let area = area();
            if area <= self.area {
                return;
            }
            (self.depth, self.area, self.draws, self.best) = (depth, area, 1, 0);
            self.drawn = [0; 2];
        }
        let end = end.unwrap_or([u32::MAX; 2]);
        self.drawn = std::array::from_fn(|i| self.drawn[i].max(end[i]));
    }

    /// Whether the depth is worth keeping as it is now.
    pub(super) const fn is_better(&self, frame: u32) -> bool {
        self.frame == frame && self.depth != 0 && self.draws > self.best
    }

    pub(super) const fn cleared(&mut self) {
        self.draws = 0;
        self.drawn = [0; 2];
    }
}

/// A temporal pass's picture of the last frame, saved before a HUD draws over it.
#[derive(Default)]
struct History {
    /// It, and the image its pass stores this frame's in, which change places after the draw. A pass that
    /// stores nothing has its target copied instead.
    images: [u32; 2],
    /// Which can be stored to.
    storable: [bool; 2],
    /// The target of the draw that read it last, and in which frame; 0 for never.
    target: u32,
    read_in: u32,
    /// Stored to in this frame.
    stored: bool,
    /// Frames presented.
    frame: u32,
    /// The frame before read it, so this one's scene is moved by `jitter` pixels.
    on: bool,
    jitter: [f32; 2],
    scene: Scene,
}

/// The image the final pass stores its picture from before the HUD in, with how bright its highlights are.
#[derive(Default)]
struct Highlights {
    image: u32,
    /// Stored to since the last present.
    fresh: bool,
}

/// What the draw being recorded has bound for itself alone, to put back after it.
#[derive(Default)]
struct Undo {
    /// Units whose texture was the draw's own depth, and what they had.
    units: u32,
    textures: [u32; MAX_TEXTURES],
    colour: Option<u32>,
    depth: Option<u32>,
}

#[derive(Default)]
pub struct Inputs {
    /// The objects bound, as [`at`]; 0 for none.
    pub bound: [u32; 7],
    history: History,
    highlights: Highlights,
    pub(super) half: Screens,
    pub(super) motion: Motion,
    pub(super) upscaled: Upscaled,
    #[cfg(target_os = "macos")]
    pub(super) between: super::between::Between,
    undo: Undo,
}

impl Inputs {
    /// This frame's shift of the scene.
    pub(super) const fn jitter(&self) -> [f32; 2] {
        self.history.jitter
    }

    /// The frame being drawn, by its number.
    #[cfg(target_os = "macos")]
    pub(super) const fn frame(&self) -> u32 {
        self.history.frame
    }

    /// Object `n` is going, and its number can become another's.
    pub(super) fn released(&mut self, n: u32) {
        if n == 0 {
            return;
        }
        let h = &mut self.history;
        for held in h
            .images
            .iter_mut()
            .chain([&mut h.scene.copy])
            .chain(&mut self.bound)
        {
            if *held == n {
                *held = 0;
            }
        }
        if self.highlights.image == n {
            self.highlights = Highlights::default();
        }
        #[cfg(target_os = "macos")]
        self.between.released(n);
    }
}

/// Whether the two shapes are within 2% of each other.
pub(super) fn alike(a: [u32; 2], b: [u32; 2]) -> bool {
    let [across, down] = [(a[0], b[1]), (a[1], b[0])].map(|(x, y)| f64::from(x) * f64::from(y));
    down > 0.0 && (across - down).abs() <= 0.02 * down
}

impl Engine {
    /// Our own texture `held`, made again when it isn't of this size and format, and whether it was. None when
    /// it can't be; the old one is gone then too.
    pub(super) fn remade(
        &mut self,
        held: u32,
        (format, bpp): (Format, u32),
        size: [u32; 2],
        guest: [u32; 2],
        usage: Usage,
    ) -> Option<(u32, bool)> {
        let o = self.objects.at(held);
        if o.kind == Kind::Texture {
            if o.size == size && o.format == format {
                return Some((held, false));
            }
            self.release(held);
        }
        Some((self.own_texture((format, bpp), size, guest, usage)?, true))
    }

    /// Before a draw is recorded: binds what its program needs, and what it reads that is its own target.
    /// [`Self::after`] follows it.
    ///
    /// # Safety
    /// What `b` points to is readable, and its objects live.
    pub(super) unsafe fn before(&mut self, b: &mut Bindings, d: &Drawing) {
        if d.depth != 0 {
            if d.tests_depth != 0 && d.writes_depth != 0 {
                frame_fx(|f| f.depth_written(d.depth));
                self.scene_drawn(b, d);
            }
            self.own_depth_apart(b, d.depth);
        }
        let plain = d.depth_only != 0;
        let needs = if plain { 0 } else { d.needs };
        if needs & LIGHTS != 0 {
            self.turn_lights();
        }
        if needs & (DEPTH | COLOR) != 0 {
            self.frame_inputs(needs & (DEPTH | COLOR), d);
        }
        // SAFETY: the caller's contract.
        if d.half != 0
            && !plain
            && let Some(result) = unsafe { self.half_passes(b) }
        {
            let was = std::mem::replace(&mut self.inputs.bound[at::COLOUR], result);
            self.inputs.undo.colour = Some(was);
        }
        self.keep(b, d.keeps);
        if needs & PREVIOUS != 0 {
            self.previous(b, d);
        }
        // After the scene's depth is bound, which its program reads.
        let frame = self.inputs.history.frame;
        if d.motion != 0 && !plain {
            // SAFETY: the caller's contract.
            let result = unsafe { self.motion_image(b, frame) }.unwrap_or(0);
            let was = std::mem::replace(&mut self.inputs.bound[at::COLOUR], result);
            self.inputs.undo.colour.get_or_insert(was);
        }
        if d.upscaled != 0 && !plain {
            // SAFETY: the caller's contract.
            let result = unsafe { self.upscaled_image(b, d, frame) }.unwrap_or(0);
            let was = std::mem::replace(&mut self.inputs.bound[at::COLOUR], result);
            self.inputs.undo.colour.get_or_insert(was);
        }
        #[cfg(target_os = "macos")]
        if needs & PREVIOUS != 0 {
            // SAFETY: the caller's contract.
            unsafe { self.scene_seen(b, frame) };
        }
        if d.needs & HDR_GAIN != 0 {
            let shown = !plain && screen::is_hdr();
            self.inputs.bound[at::HIGHLIGHTS] = if shown { self.highlights(d.colour) } else { 0 };
        }
        // The scene's draws, those of a depth pass before the colours too, so that the two still meet. Not the
        // temporal pass's own target, where the HUD comes after it.
        let h = &self.inputs.history;
        let moved = h.on && d.tests_depth != 0 && needs & PREVIOUS == 0 && d.colour != h.target;
        b.jitter = if moved { h.jitter } else { [0.0; 2] };
    }

    /// After that draw.
    pub(super) fn after(&mut self, b: &mut Bindings, d: &Drawing) {
        let plain = d.depth_only != 0;
        let bound = self.inputs.bound;
        if d.needs & HDR_GAIN != 0 && bound[at::HIGHLIGHTS] != 0 {
            self.inputs.highlights.fresh = true;
        }
        if d.needs & PREVIOUS != 0 && !plain {
            if bound[at::NEXT] == 0 {
                self.save(d.colour);
            } else {
                // What the draw stored is the next frame's: no copy, and the pass goes on.
                let h = &mut self.inputs.history;
                h.images.swap(0, 1);
                h.storable.swap(0, 1);
                h.stored = true;
            }
            let h = &mut self.inputs.history;
            (h.read_in, h.target) = (h.frame, d.colour);
            #[cfg(target_os = "macos")]
            self.scene_shown(d.colour, self.inputs.history.frame);
        }
        let i = &mut self.inputs;
        for u in units(std::mem::take(&mut i.undo.units)) {
            b.textures[u] = i.undo.textures[u];
            b.textures_new = 1;
        }
        if let Some(was) = i.undo.colour.take() {
            i.bound[at::COLOUR] = was;
        }
        // The pass's own again, so that a later pass that finds it bound has its own copy.
        if let Some(was) = i.undo.depth.take() {
            i.bound[at::DEPTH] = was;
        }
    }

    /// A depth read in place that is the draw's own: a copy of it instead, for this draw.
    fn own_depth_apart(&mut self, b: &mut Bindings, depth: u32) {
        // No texture reads it in place.
        if self.objects.at(depth).alias == 0 {
            return;
        }
        for i in units(b.units) {
            let t = self.objects.at(b.textures[i]);
            if t.kind != Kind::Texture || t.source != depth {
                continue;
            }
            if let Some(copy) = self.depth_apart(depth) {
                let undo = &mut self.inputs.undo;
                undo.units |= 1 << i;
                undo.textures[i] = std::mem::replace(&mut b.textures[i], copy);
                b.textures_new = 1;
            }
        }
    }

    /// Counts a draw that writes its depth towards the frame's [`Scene`].
    fn scene_drawn(&mut self, b: &Bindings, d: &Drawing) {
        let h = &mut self.inputs.history;
        if !h.on {
            return;
        }
        let objects = &self.objects;
        let previous = objects.at(h.images[0]);
        let area = || {
            let z = objects.at(d.depth);
            // Not a shadow map, which is square.
            let scene = z.kind == Kind::Depth
                && previous.kind == Kind::Texture
                && alike(z.size, previous.size);
            let [w, h] = z.guest_size();
            if scene { w.wrapping_mul(h) } else { 0 }
        };
        let end = b
            .viewport()
            .map(|v| std::array::from_fn(|i| ((v[i] + v[i + 2]) * d.scale[i] + 0.5) as u32));
        h.scene.drawn(h.frame, d.depth, area, end);
    }

    /// Keeps the scene's depth when this moment's is the best so far.
    fn keep_scene(&mut self) {
        let (frame, scene) = (self.inputs.history.frame, &self.inputs.history.scene);
        let (depth, drawn, held) = (scene.depth, scene.drawn, scene.copy);
        if !scene.is_better(frame) || !self.objects.is(depth, Kind::Depth) {
            return;
        }
        let z = *self.objects.at(depth);
        let guest = z.guest_size();
        let all = z.pixels(guest, &self.axes);
        let all: [u32; 2] = std::array::from_fn(|i| all[i].min(z.size[i]));
        let size = std::array::from_fn(|i| match drawn[i] {
            0 => all[i],
            to => to.min(all[i]),
        });
        if size.contains(&0) {
            return;
        }
        let as_float = (Format::R32_SFLOAT, 4);
        let made = self.remade(held, as_float, size, guest, Usage::TRANSFER_DST);
        self.inputs.history.scene.copy = made.map_or(0, |(n, _)| n);
        let Some((copy, new)) = made else { return };
        if new {
            eprintln!(
                "[RSX vulkan] engine: TAA scene depth {}x{} of {}x{}, kept for the history pass",
                size[0], size[1], all[0], all[1]
            );
        }
        if self.copy_into(depth, copy) {
            let scene = &mut self.inputs.history.scene;
            (scene.best, scene.kept_in) = (scene.draws, frame);
        }
    }

    /// Before depth target `n` is cleared, its `depth` and not only its stencil.
    pub(super) fn clears_scene(&mut self, n: u32, depth: bool) {
        frame_fx(|f| f.depth_written(n));
        let h = &self.inputs.history;
        let is_scene = n != 0 && h.scene.depth == n && h.scene.frame == h.frame;
        if depth && h.on && is_scene && self.objects.is(n, Kind::Depth) {
            self.keep_scene();
            self.inputs.history.scene.cleared();
        }
    }

    /// Copies of the pass's depth and colour as they are now, for the program `needs` them, taken outside the
    /// pass: once for all the draws of a pass, and again after it breaks. The pass still has the depth
    /// attached, so it is never read in place.
    fn frame_inputs(&mut self, needs: u32, d: &Drawing) {
        let z = if self.objects.is(d.depth, Kind::Depth) {
            *self.objects.at(d.depth)
        } else {
            Object::default()
        };
        let depth = if z.kind == Kind::Depth { d.depth } else { 0 };
        let framebuffer = d.framebuffer.as_raw();
        let in_pass = self.in_pass() != vk::Framebuffer::null();
        let plan = frame_fx(|f| f.plan(needs, depth, z.copy, in_pass, framebuffer));
        if plan.done != 0 {
            return;
        }
        let mut copies = [plan.reuse_depth, 0];
        if plan.copy_depth != 0 {
            let all = z.guest_size();
            copies[0] = self.depth_copy(depth, all, all, Read::Apart).unwrap_or(0);
        }
        if plan.copy_color != 0 && self.objects.is(d.colour, Kind::Colour) {
            let all = self.objects.at(d.colour).guest_size();
            copies[1] = self.colour_copy(d.colour, all).unwrap_or(0);
        }
        let [of_depth, of_colour] = copies;
        let (new, counts) = frame_fx(|f| {
            let new = f.taken(plan, needs, d.depth, of_depth, of_colour, framebuffer);
            (new.then_some([f.depth, f.color]), [f.copies, f.reused])
        });
        if let Some([depth, colour]) = new {
            self.inputs.bound[at::DEPTH] = depth;
            self.inputs.bound[at::COLOUR] = colour;
        }
        if (plan.copy_depth != 0 || plan.copy_color != 0) && counts[0].is_power_of_two() {
            let what = match copies.map(|c| c != 0) {
                [true, true] => "depth and colour",
                [true, false] => "depth",
                [false, true] => "colour",
                [false, false] => "none",
            };
            eprintln!(
                "[RSX vulkan] engine: frame inputs for a replacement program ({what}), {} copies, {} depth \
                 copies reused",
                counts[0], counts[1]
            );
        }
    }

    fn keep(&mut self, b: &Bindings, keeps: u32) {
        for (i, place) in at::KEPT.into_iter().enumerate() {
            let unit = (keeps >> (8 * i)) & 0xFF;
            if unit == 0 || unit as usize > MAX_TEXTURES || b.units & (1 << (unit - 1)) == 0 {
                continue;
            }
            let texture = b.textures[unit as usize - 1];
            let held = &mut self.inputs.bound[place];
            // `frame_fx` knows of the first alone.
            if *held != texture && (i != 0 || frame_fx(|f| f.keep(texture))) {
                *held = texture;
            }
        }
    }

    /// Binds what a temporal pass reads and stores.
    fn previous(&mut self, b: &Bindings, d: &Drawing) {
        // Only the frame's first can store: a second would store over the image the first has just read. And
        // only one that covers its target, or the rest would be from two frames before. The others' targets
        // are copied.
        let stores =
            d.needs & HISTORY_OUT != 0 && !self.inputs.history.stored && b.covers(d.size, d.scale);
        self.inputs.bound[at::NEXT] = if stores {
            self.next_picture(d.colour)
        } else {
            0
        };
        let target = self.get(d.colour, Kind::Colour);
        let h = &self.inputs.history;
        let last = self.objects.at(h.images[0]);
        let fits = last.kind == Kind::Texture && target.is_some_and(|t| t.size == last.size);
        let read = if fits && h.read_in.wrapping_add(1) == h.frame {
            h.images[0]
        } else {
            0
        };
        self.inputs.bound[at::PREVIOUS] = read;
        if d.needs & DEPTH != 0 && read != 0 {
            self.keep_scene();
            let h = &self.inputs.history;
            if h.scene.kept_in == h.frame && h.scene.copy != 0 {
                let copy = h.scene.copy;
                let was = std::mem::replace(&mut self.inputs.bound[at::DEPTH], copy);
                self.inputs.undo.depth = Some(was);
            }
        }
    }

    /// The image a temporal pass into `colour` stores the next frame's history in; 0 where it can't: the
    /// program declares it as RGBA8.
    fn next_picture(&mut self, colour: u32) -> u32 {
        let Some(c) = self.get(colour, Kind::Colour) else {
            return 0;
        };
        if c.format != Format::R8G8B8A8_UNORM || self.with.stores == 0 {
            return 0;
        }
        let h = &self.inputs.history;
        let mut held = h.images[1];
        if held != 0 && !h.storable[1] {
            // `save`'s.
            self.release(held);
            held = 0;
        }
        let usage = Usage::STORAGE | Usage::TRANSFER_DST;
        let made = self.remade(held, (c.format, c.bpp), c.size, c.guest_size(), usage);
        let h = &mut self.inputs.history;
        h.images[1] = made.map_or(0, |(n, _)| n);
        if made.is_some_and(|(_, new)| new) {
            h.storable[1] = true;
            eprintln!(
                "[RSX vulkan] engine: TAA history {}x{} stored by its pass's draw (no copy)",
                c.size[0], c.size[1]
            );
        }
        h.images[1]
    }

    /// Copies a temporal pass's target for the same draw in the next frame. The pass ends for it, and the HUD
    /// starts another.
    fn save(&mut self, colour: u32) {
        let Some(c) = self.get(colour, Kind::Colour) else {
            return;
        };
        let held = self.inputs.history.images[0];
        let made = self.remade(
            held,
            (c.format, c.bpp),
            c.size,
            c.guest_size(),
            Usage::TRANSFER_DST,
        );
        let h = &mut self.inputs.history;
        h.images[0] = made.map_or(0, |(n, _)| n);
        let Some((image, new)) = made else { return };
        if new {
            h.storable[0] = false;
            eprintln!(
                "[RSX vulkan] engine: TAA history {}x{} (VkFormat {}), saved after its pass's draw",
                c.size[0],
                c.size[1],
                c.format.as_raw()
            );
        }
        self.copy_into(colour, image);
    }

    /// The highlights' image for the final pass into `colour`, or 0: the picture is then shown without any.
    fn highlights(&mut self, colour: u32) -> u32 {
        let Some(c) = self.get(colour, Kind::Colour) else {
            return 0;
        };
        if self.with.stores == 0 {
            return 0;
        }
        let held = self.inputs.highlights.image;
        let format = (Format::R8G8B8A8_UNORM, 4);
        let made = self.remade(held, format, c.size, c.guest_size(), Usage::STORAGE);
        let h = &mut self.inputs.highlights;
        h.image = made.map_or(0, |(n, _)| n);
        if made.is_none_or(|(_, new)| new) {
            h.fresh = false;
        }
        if made.is_some_and(|(_, new)| new) {
            eprintln!(
                "[RSX vulkan] engine: HDR highlights {}x{}, stored by the final pass before the HUD",
                c.size[0], c.size[1]
            );
        }
        h.image
    }

    /// The highlights of the frame about to be shown, null for none.
    pub(super) fn fresh_highlights(&self) -> vk::ImageView {
        let h = &self.inputs.highlights;
        if h.fresh {
            self.objects.at(h.image).image.view
        } else {
            vk::ImageView::null()
        }
    }

    /// The frame was shown, or won't be.
    pub(super) const fn highlights_shown(&mut self) {
        self.inputs.highlights.fresh = false;
    }

    /// The frame's draws are over.
    pub(super) fn frame_drawn(&mut self) {
        frame_fx(frame_fx::FrameFx::presented);
        // What this frame stored before the next reads it, and what it read before the next stores there.
        if std::mem::take(&mut self.inputs.history.stored) {
            self.operation(First::All, here());
        }
        self.motion_presented();
        let sharper = self.axes.shown[1] / self.axes.scene[1].max(f32::MIN_POSITIVE);
        let h = &mut self.inputs.history;
        h.frame = h.frame.wrapping_add(1);
        h.on = h.read_in != 0 && h.read_in.wrapping_add(1) == h.frame;
        h.jitter = if h.on {
            jitter(h.frame, jitter_cycle(sharper)).into()
        } else {
            [0.0; 2]
        };
    }
}
