//! What a draw's texture units sample.
//!
//! A unit that names a colour target samples that image, not guest memory: every post-process,
//! shadow and reflection is a picture drawn and then read back. A depth format samples a copy of
//! the depth buffer at its address. Everything else comes from the texture cache.

use std::sync::atomic::Ordering::Relaxed;

use crate::rsx::be_proxy::backend::{Backend, MAX_COLOR_TARGETS, MAX_TEXTURES, SamplerDesc};
use crate::rsx::dispatch::ffi::Texture;
use crate::rsx::dispatch::{NUM_VERTEX_TEXTURES, Rsx};
use crate::rsx::draw::diag::{counts::count, view};
use crate::rsx::draw::geometry::guest::Live;
use crate::rsx::draw::held::{Held, Often, Sought, Within, World};
use crate::rsx::draw::programs::pipelines::Pipelines;
use crate::rsx::draw::textures::ask::Ask;
use crate::rsx::draw::textures::ffi::{Cache, UPLOAD_BYTES, UPLOADS};
use crate::rsx::draw::watched::Watched;
use crate::rsx::msaa;
use crate::rsx::texture::component_remap_env;

/// `RSX_BE_FMT_R8G8B8A8`.
const RGBA8: i32 = 3;
/// The texture format without its layout bits.
const BASE: u32 = 0x9F;
const Y16_X16: u32 = 0x95;

/// The engine around the units, for one draw.
pub(super) struct Around<'a, 'w, 'm> {
    pub be: &'a Backend,
    pub rsx: &'a Rsx,
    pub held: &'a mut Held,
    pub textures: &'a mut Cache,
    pub pipelines: &'a mut Pipelines,
    pub world: &'a mut World<'w, Watched<'m>>,
    pub guest: Live<'m>,
    /// The texture modes are the draw's, not the program's.
    pub dynamic: bool,
    /// The colour targets the draw writes, and its depth buffer.
    pub targets: &'a [usize],
    pub depth: Option<usize>,
    /// A pass of the engine's own ran and bound its constants.
    pub rebound: bool,
}

impl Around<'_, '_, '_> {
    /// The image of what a unit names, 0 for none, and whether units resolve anew.
    fn fetch(&mut self, ask: Option<Ask>) -> (u32, bool) {
        let Some(ask) = ask else { return (0, false) };
        let bound = self
            .textures
            .get(&ask, self.world.frame, &self.guest, self.be);
        let totals = self.textures.totals();
        UPLOADS.store(totals.uploads, Relaxed);
        UPLOAD_BYTES.store(totals.upload_bytes, Relaxed);
        if bound.rebind {
            self.held.rebind();
        }
        (bound.handle, bound.rebind)
    }
}

/// What the units sample and how, for the backend and the shader's constants.
#[derive(Clone, Debug)]
pub(super) struct Bound {
    /// The units the program samples that are enabled.
    pub mask: u32,
    pub handles: [u32; MAX_TEXTURES],
    pub samplers: [SamplerDesc; MAX_TEXTURES],
    /// The units on a colour target whose last draw packed it as sRGB.
    pub srgb: u32,
    /// The units whose texture is kept as offset binary ([`stored_signed`]).
    pub signed: u32,
    /// A target larger than the texture at its address: the texture is its top left, which is what
    /// the RSX reads. A Crack in Time copies one patch of the screen for each particle of a heat
    /// haze into a target sized for the largest so far.
    pub share: [[f32; 2]; MAX_TEXTURES],
    /// [`halves`], or 0.
    pub halves: [u32; MAX_TEXTURES],
}

impl Default for Bound {
    fn default() -> Self {
        Self {
            mask: 0,
            handles: [0; MAX_TEXTURES],
            samplers: [SamplerDesc::default(); MAX_TEXTURES],
            srgb: 0,
            signed: 0,
            share: [[1.0; 2]; MAX_TEXTURES],
            halves: [0; MAX_TEXTURES],
        }
    }
}

impl Bound {
    /// Whether two draws sample the same. The units outside the mask are as they were made
    /// ([`Units::bind`]), so only those in it are looked at: two or three of the sixteen.
    pub fn same(&self, o: &Self) -> bool {
        (self.mask, self.srgb, self.signed) == (o.mask, o.srgb, o.signed)
            && view::units(self.mask).all(|u| {
                let u = u as usize;
                self.handles[u] == o.handles[u]
                    && self.samplers[u] == o.samplers[u]
                    && self.share[u] == o.share[u]
                    && self.halves[u] == o.halves[u]
            })
    }

    /// Becomes `o`, for [`Self::same`]: what is outside its mask is left as it is.
    pub fn follow(&mut self, o: &Self) {
        (self.mask, self.srgb, self.signed) = (o.mask, o.srgb, o.signed);
        for u in view::units(o.mask) {
            let u = u as usize;
            self.handles[u] = o.handles[u];
            self.samplers[u] = o.samplers[u];
            self.share[u] = o.share[u];
            self.halves[u] = o.halves[u];
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Answer {
    #[default]
    Unknown,
    Disabled,
    /// A colour target's slot, and whether another target or a depth buffer shares its address.
    Target {
        slot: usize,
        shared: bool,
    },
    Cached,
}

/// A unit's last answer. It holds until its registers change or the held images' epoch moves, and
/// that of the texture cache only for a frame.
#[derive(Clone, Copy, Debug, Default)]
struct Memo {
    answer: Answer,
    unit: Texture,
    /// Of its registers.
    generation: u32,
    epoch: u32,
    frame: u32,
    handle: u32,
    sampler: SamplerDesc,
}

/// Answers remembered, a power of two.
const PAST: usize = 128;

#[derive(Debug, Default)]
pub(super) struct Units {
    pub bound: Bound,
    /// The units bound to an image the GPU drew or a copy of one.
    pub from_gpu: u32,
    /// This draw's targets that it samples too, through a copy: its own write leaves that current.
    pub own: Vec<usize>,
    /// `RSX_ENG_SNAP_REUSE` is not 0: a run of draws that read their own target shares one copy.
    pub share_copies: bool,
    memo: [Memo; MAX_TEXTURES],
    /// The answers of the last textures any unit read, each at a place its address names, with its
    /// registers. Materials share maps and take turns: a unit goes back to one it had some draws ago.
    past: Vec<([u32; 9], Memo)>,
    said: Said,
}

#[derive(Debug, Default)]
struct Said {
    undrawn: Often,
    overwritten: Often,
    no_depth: Often,
    /// Each pairing of a target's format with the format it is read as.
    pairings: Vec<u32>,
    /// The compressed textures a GPU image stood in for, by address, and how many reads.
    suspects: Vec<u32>,
    suspicious: u64,
}

pub(super) const fn is_depth(format: u32) -> bool {
    matches!(format & BASE, 0x90..=0x93)
}

const fn is_dxt(format: u32) -> bool {
    matches!(format & BASE, 0x86..=0x88)
}

/// A texture whose every channel the unit reads as signed, in a plain 8-bit format, is kept as
/// offset binary, so that the sampler filters its values in their signed order. Filtered as they
/// are, two texels on either side of zero (0x02 and 0xFE) blend to 0x80, which is -1: the normals
/// of A Crack in Time's water were spikes wherever a wave crossed zero. The cache decides the same
/// for itself ([`Ask`]).
const fn stored_signed(t: &Texture, dynamic: bool) -> bool {
    dynamic && t.filter >> 28 == 0xF && matches!(t.format & BASE, 0x85 | 0x8B) && t.cubemap == 0
}

/// A colour target read as `Y16_X16`: the RSX takes each texel's four bytes as two 16-bit numbers,
/// where a view of it gives four 8-bit ones. A Crack in Time's water reads the scene's depth this
/// way, and with bytes for halves every pixel was deep. The unit gets a plain view, and this for
/// the shader to rebuild the halves by: 16, and from bit 5 three bits each for A, R, G and B: 0 to
/// 3 for a component of (Y, X, 0, 1), 4 zero, 5 one.
fn halves(t: &Texture, format: i32) -> u32 {
    if t.format & BASE != Y16_X16 || format != RGBA8 {
        return 0;
    }
    let from = component_remap_env(t.remap & 0xFFFF, Y16_X16).map(u32::from);
    16 | from[0] << 5 | from[1] << 8 | from[2] << 11 | from[3] << 14
}

const fn size(t: &Texture) -> Option<[u32; 2]> {
    if t.width == 0 {
        None
    } else {
        Some([t.width, t.height])
    }
}

/// The colour target the unit means.
fn sought(t: &Texture) -> Option<Sought> {
    /// `CELL_GCM_TEXTURE_LN`: a swizzled texture has no pitch.
    const LINEAR: u32 = 0x20;
    size(t).map(|size| Sought {
        size,
        pitch: if t.format & LINEAR == 0 { 0 } else { t.pitch },
    })
}

impl Units {
    /// `share_copies`: a run of draws reading their own target shares one copy.
    pub fn new(share_copies: bool) -> Self {
        Self {
            share_copies,
            past: vec![Default::default(); PAST],
            ..Self::default()
        }
    }

    /// No unit remembers anything.
    pub fn forget(&mut self) {
        self.memo = [Memo::default(); MAX_TEXTURES];
        self.past.fill(Default::default());
        self.own.clear();
    }

    /// Resolves the units of `mask` into [`Self::bound`].
    pub fn bind(&mut self, mask: u32, cx: &mut Around) {
        // The rest is as it was made: most draws sample two or three units.
        for u in view::units(self.bound.mask) {
            let u = u as usize;
            self.bound.handles[u] = 0;
            self.bound.samplers[u] = SamplerDesc::default();
            // Looked at first: few units have either, and storing the pair is a call to
            // memset_pattern16 on Apple's systems.
            if self.bound.share[u] != [1.0; 2] {
                self.bound.share[u] = [1.0; 2];
            }
            self.bound.halves[u] = 0;
        }
        (self.bound.mask, self.bound.srgb, self.bound.signed) = (0, 0, 0);
        self.from_gpu = 0;
        self.own.clear();
        for unit in view::units(mask & 0xFFFF) {
            let u = unit as usize;
            let generation = cx.rsx.tex_gen[u];
            let memo = &self.memo[u];
            if memo.generation == generation && memo.holds(cx) {
                self.again(u, cx);
                continue;
            }
            let raw = cx.rsx.texture_registers(unit);
            let place = (raw[0] >> 7 ^ raw[0] >> 14 ^ raw[1] >> 8) as usize % PAST;
            let (of, past) = &self.past[place];
            if *of == raw && past.holds(cx) {
                self.memo[u] = *past;
                self.memo[u].generation = generation;
                self.again(u, cx);
                continue;
            }
            let t = cx.rsx.texture(unit);
            if t.enabled == 0 {
                self.memo[u] = Memo {
                    answer: Answer::Disabled,
                    generation,
                    epoch: cx.held.bind_epoch(),
                    ..Memo::default()
                };
                continue;
            }
            self.bound.mask |= 1 << u;
            count!(units_resolved);
            let answer = self.resolve(u, &t, cx);
            self.memo[u] = Memo {
                answer,
                unit: t,
                generation,
                epoch: cx.held.bind_epoch(),
                frame: cx.world.frame,
                handle: self.bound.handles[u],
                sampler: self.bound.samplers[u],
            };
            self.past[place] = (raw, self.memo[u]);
        }
    }

    /// Whether every unit bound would resolve the same for a draw of the same state, as long as
    /// nothing else touches the images held.
    pub fn settled(&self) -> bool {
        view::units(self.bound.mask).all(|u| {
            matches!(
                self.memo[u as usize].answer,
                Answer::Cached | Answer::Target { shared: false, .. }
            )
        })
    }

    /// Binds a unit's last answer.
    fn again(&mut self, u: usize, cx: &mut Around) {
        // By reference: a copy of the whole memo is as long as the rest of this.
        let memo = &self.memo[u];
        if memo.answer == Answer::Disabled {
            return;
        }
        count!(units_kept);
        self.bound.mask |= 1 << u;
        self.bound.handles[u] = memo.handle;
        self.bound.samplers[u] = memo.sampler;
        if let Answer::Target { slot, .. } = memo.answer {
            let unit = memo.unit;
            self.target(u, &unit, slot, cx);
        } else if stored_signed(&memo.unit, cx.dynamic) {
            self.bound.signed |= 1 << u;
        }
    }

    /// Unit `u` samples colour target `slot`.
    fn target(&mut self, u: usize, t: &Texture, slot: usize, cx: &mut Around) {
        let c = cx.held.colour()[slot];
        // What lies past the texture in a target only copies made is nothing the game drew.
        if c.rsx_format == 0 && c.copied != 0 {
            cx.held
                .spread_edges(cx.world, slot, [t.width, t.height], t.wrap);
        }
        let share = |of: u32, all: u32| {
            if of != 0 && all > of {
                of as f32 / all as f32
            } else {
                1.0
            }
        };
        self.bound.share[u] = [share(t.width, c.w), share(t.height, c.h)];
        self.bound.halves[u] = halves(t, c.format);
        self.from_gpu |= 1 << u;
        self.bound.srgb |= u32::from(c.srgb) << u;
    }

    /// A copy of a depth buffer, if there can be one.
    fn depth(&mut self, u: usize, t: &Texture, slot: usize, cx: &mut Around) -> bool {
        let Some(copy) = cx.held.snapshot(cx.world, slot, size(t), false) else {
            return false;
        };
        self.bound.handles[u] = copy.handle;
        self.from_gpu |= 1 << u;
        cx.held.touch_depth(slot);
        true
    }

    /// Finds what the unit samples. The answer is what may be kept of it.
    fn resolve(&mut self, u: usize, t: &Texture, cx: &mut Around) -> Answer {
        let mut sampler = SamplerDesc::decode(t.filter, t.wrap, t.control0, t.border_color);
        if msaa::resolves(t.filter, msaa::active()) {
            (sampler.min_linear, sampler.mag_linear) = (1, 1);
        }
        self.bound.samplers[u] = sampler;
        let at = [t.location, t.offset];
        let drawn = cx.held.last_drawn(t.location, t.offset);
        if is_depth(t.format) {
            // Whichever was written last at that address: the depth buffer, unless a colour draw
            // came after it. A Crack in Time's shadow passes bind a colour target at each shadow
            // map's own address with colour writes off, and its bloom later draws colour where the
            // shadow maps start.
            let newer = cx.held.depth_newer(cx.world, at, drawn, cx.depth);
            if newer.is_some_and(|z| self.depth(u, t, z, cx)) {
                return Answer::Unknown;
            }
        } else if drawn == 0
            && let Some(z) = cx.held.depth_newer(cx.world, at, 0, None)
            && self.depth_bytes(u, t, z, cx)
        {
            return Answer::Unknown;
        }

        if is_dxt(t.format) {
            // No draw makes these, so a target at the address is not what is meant. The subtitle
            // bar of A Crack in Time's install movie is a compressed texture at the address of a
            // display buffer.
            if cx.held.find(t.location, t.offset, sought(t)).is_some() {
                let what = "colour target (decoded from memory instead)";
                self.suspect(t, what, [t.width, t.height], cx.world.frame);
            }
        } else if let Some(slot) = cx.held.find(t.location, t.offset, sought(t)) {
            match self.colour(u, t, slot, cx) {
                Colour::Bound(answer) => return answer,
                Colour::Memory => {}
            }
        }

        if let Some(answer) = self.part(u, t, cx) {
            return answer;
        }
        if is_depth(t.format) {
            let there = cx
                .held
                .depth_at(t.location, t.offset)
                .find(|&z| Some(z) != cx.depth);
            if there.is_some_and(|z| self.depth(u, t, z, cx)) {
                return Answer::Unknown;
            }
            // A shadow compare that reads memory the GPU never wrote: a whole light's volume dark.
            if self.said.no_depth.say(16) {
                let first = cx.held.depth_at(t.location, t.offset).next();
                let what = first.map_or("none", |z| {
                    if cx.held.depth()[z].written {
                        "one written"
                    } else {
                        "one never written"
                    }
                });
                eprintln!(
                    "[rsx engine] depth read {} found no depth buffer drawn there ({what}) -> \
                     memory, frame {} ({} so far)",
                    named(t),
                    cx.world.frame,
                    self.said.no_depth.count()
                );
            }
        }
        if stored_signed(t, cx.dynamic) {
            self.bound.signed |= 1 << u;
        }
        let volumes = cx.be.texture_create_3d.is_some() && cx.be.texture_upload_3d.is_some();
        let (handle, moved) = cx.fetch(Ask::fragment(t, cx.dynamic, volumes));
        self.bound.handles[u] = handle;
        if handle != 0 && !moved {
            Answer::Cached
        } else {
            Answer::Unknown
        }
    }

    /// Rows of a colour target by their own address, as an image of just those.
    fn part(&mut self, u: usize, t: &Texture, cx: &mut Around) -> Option<Answer> {
        /// `CELL_GCM_TEXTURE_LN`: in lines, not swizzled.
        const LINEAR: u32 = 0x20;
        let pixel = match t.format & BASE {
            0x85 | 0x9E => 4,
            0x9A => 8,
            _ => return None,
        };
        if t.format & LINEAR == 0 || t.cubemap != 0 || t.dimension != 2 {
            return None;
        }
        let within = Within {
            location: t.location,
            offset: t.offset,
            pitch: t.pitch,
            size: [t.width, t.height],
            pixel,
        };
        let (handle, slot) = cx.held.part(cx.world, within)?;
        self.bound.handles[u] = view_of(cx.be, handle, t.remap & 0xFFFF, t.format);
        self.from_gpu |= 1 << u;
        self.bound.srgb |= u32::from(cx.held.colour()[slot].srgb) << u;
        Some(Answer::Unknown)
    }

    /// Reads a depth buffer's raw D24S8 bytes as colour, where nothing has drawn into a colour
    /// target.
    fn depth_bytes(&mut self, u: usize, t: &Texture, z: usize, cx: &mut Around) -> bool {
        let pipelines = &mut *cx.pipelines;
        let made = cx
            .held
            .depth_as_colour(cx.world, z, |be| pipelines.depth_as_color(be));
        let Some((handle, drew)) = made else {
            return false;
        };
        cx.rebound |= drew;
        if handle == 0 {
            return false;
        }
        self.bound.handles[u] = view_of(cx.be, handle, t.remap & 0xFFFF, t.format);
        self.from_gpu |= 1 << u;
        let from = cx.held.depth()[z];
        self.suspect(t, "depth buffer", [from.w, from.h], cx.world.frame);
        cx.held.touch_depth(z);
        true
    }

    fn colour(&mut self, u: usize, t: &Texture, mut slot: usize, cx: &mut Around) -> Colour {
        if cx.targets.contains(&slot) {
            // Reading a target that the pass writes is undefined on every API. A copy taken now has
            // what it held before this draw, which is what a pass in place needs.
            if let Some(copy) = cx.held.own_copy(cx.world, slot, self.share_copies) {
                self.bound.handles[u] = copy;
                self.from_gpu |= 1 << u;
                if self.own.len() < MAX_COLOR_TARGETS {
                    self.own.push(slot);
                }
                return Colour::Bound(Answer::Unknown);
            }
            return Colour::Memory;
        }
        // One that a pass made with colour writes off has only the guest's bytes from then, and the
        // game may have streamed a level's textures there since.
        if cx.held.colour()[slot].last_write == 0 {
            let other = cx.held.last_written(t.location, t.offset);
            if self.said.undrawn.say(24) {
                let c = &cx.held.colour()[slot];
                eprintln!(
                    "[rsx engine] texture {}: the target there ({}x{}) was never drawn or cleared \
                     -> {} ({} so far)",
                    named(t),
                    c.w,
                    c.h,
                    if other.is_some() {
                        "another target there"
                    } else {
                        "decoding memory"
                    },
                    self.said.undrawn.count()
                );
            }
            match other {
                Some(other) if !cx.targets.contains(&other) => slot = other,
                _ => return Colour::Memory,
            }
        }
        if cx.held.colour_stale(cx.world, slot) {
            if self.said.overwritten.say(24) {
                eprintln!(
                    "[rsx engine] texture {}: target there overwritten by the game -> decoding \
                     memory ({} so far)",
                    named(t),
                    self.said.overwritten.count()
                );
            }
            return Colour::Memory;
        }
        let from = cx.held.colour()[slot];
        let base = t.format & BASE;
        // A format the view cannot say is a wrong picture, so each pairing is said once.
        let pairing = from.format.cast_unsigned() << 24 | base << 16 | t.remap & 0xFFFF;
        if self.said.pairings.len() < 64 && !self.said.pairings.contains(&pairing) {
            self.said.pairings.push(pairing);
            eprintln!(
                "[rsx engine] target 0x{:08X} ({}x{}, be fmt {}) read as texture fmt 0x{base:02X} \
                 remap {:04X} {}x{}",
                from.offset,
                from.w,
                from.h,
                from.format,
                t.remap & 0xFFFF,
                t.width,
                t.height
            );
        }
        // The halves are rebuilt from the bytes as they are.
        let (remap, format) = if cx.dynamic && halves(t, from.format) != 0 {
            (0xAAE4, 0x85)
        } else {
            (t.remap & 0xFFFF, t.format)
        };
        self.bound.handles[u] = view_of(cx.be, from.handle, remap, format);
        cx.held.touch_colour(slot);
        self.target(u, t, slot, cx);
        // Not a depth format's: which of depth and colour was written last decides it each time.
        Colour::Bound(if is_depth(t.format) {
            Answer::Unknown
        } else {
            Answer::Target {
                slot,
                shared: !cx.held.alone(slot),
            }
        })
    }

    /// A compressed texture whose address the GPU has an image at. Bound to that image, a level's
    /// texture is stripes of neon.
    fn suspect(&mut self, t: &Texture, what: &str, [w, h]: [u32; 2], frame: u32) {
        if !is_dxt(t.format) {
            return;
        }
        self.said.suspicious += 1;
        if self.said.suspects.len() >= 64 || self.said.suspects.contains(&t.offset) {
            return;
        }
        self.said.suspects.push(t.offset);
        eprintln!(
            "[tex-suspect] frame {frame}: DXT texture {} bound from a {what} ({w}x{h}) -- {} such \
             reads",
            named(t),
            self.said.suspicious
        );
    }
}

/// What a colour target at a unit's address came to.
enum Colour {
    /// It is bound, and this may be kept.
    Bound(Answer),
    /// Guest memory is what the unit reads.
    Memory,
}

impl Memo {
    /// Whether the answer is still right, its registers being the same. Counts as a use of a
    /// target.
    fn holds(&self, cx: &mut Around) -> bool {
        if self.epoch != cx.held.bind_epoch() {
            return false;
        }
        match self.answer {
            Answer::Unknown => false,
            Answer::Disabled => true,
            Answer::Cached => self.frame == cx.world.frame,
            // One the game has not written over, and still the one meant where others share its
            // address.
            Answer::Target { slot, shared } => {
                !cx.targets.contains(&slot)
                    && cx.held.keep(
                        cx.world,
                        slot,
                        [self.unit.location, self.unit.offset],
                        sought(&self.unit),
                        shared,
                    )
            }
        }
    }
}

fn named(t: &Texture) -> String {
    format!(
        "{}:0x{:08X} {}x{} fmt 0x{:02X}",
        t.location, t.offset, t.width, t.height, t.format
    )
}

/// The backend's view of an image as the unit reads it, or the image.
fn view_of(be: &Backend, handle: u32, remap: u32, format: u32) -> u32 {
    let view = be.surface_view.map_or(0, |f| {
        // SAFETY: the live backend's function with its own `user` and a handle it gave.
        unsafe { f(be.user, handle, remap, format) }
    });
    if view == 0 { handle } else { view }
}

/// The vertex program's units, always out of the texture cache.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct VertexUnits {
    pub mask: u32,
    pub handles: [u32; NUM_VERTEX_TEXTURES],
    pub samplers: [SamplerDesc; NUM_VERTEX_TEXTURES],
}

impl VertexUnits {
    pub fn bind(mask: u32, cx: &mut Around) -> Self {
        let mut bound = Self::default();
        for unit in view::units(mask & ((1 << NUM_VERTEX_TEXTURES) - 1)) {
            let u = unit as usize;
            let t = cx.rsx.vertex_texture(unit);
            bound.samplers[u] = SamplerDesc::decode(t.filter, t.wrap, t.control0, t.border_color);
            bound.handles[u] = cx.fetch(Ask::vertex(&t)).0;
            bound.mask |= u32::from(bound.handles[u] != 0) << u;
        }
        bound
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mask_gives_its_units_in_order() {
        for mask in 0..=0xFFFF {
            let slow = (0..16).filter(|u| mask >> u & 1 != 0);
            assert!(view::units(mask).eq(slow), "{mask:04X}");
        }
        assert_eq!(view::units(0xFFFF_0000).count(), 0, "there are sixteen");
    }

    #[test]
    fn two_draws_sample_the_same_only_when_every_unit_does() {
        let mut now = Bound {
            mask: 0b1000_0000_0000_0101,
            ..Bound::default()
        };
        for u in [0, 2, 15] {
            now.handles[u] = u as u32 + 7;
            now.share[u] = [0.5, 1.0];
        }
        let mut last = Bound::default();
        assert!(!last.same(&now));
        last.follow(&now);
        assert!(last.same(&now));
        let changes: [fn(&mut Bound); 7] = [
            |b| b.mask ^= 1 << 2,
            |b| b.srgb ^= 1,
            |b| b.signed ^= 1,
            |b| b.handles[15] += 1,
            |b| b.samplers[2].wrap_t += 1,
            |b| b.share[0][1] = 0.25,
            |b| b.halves[15] = 16,
        ];
        for (i, change) in changes.into_iter().enumerate() {
            let mut other = now.clone();
            change(&mut other);
            assert!(!last.same(&other), "change {i}");
            let mut after = last.clone();
            after.follow(&other);
            assert!(after.same(&other), "change {i}");
        }
    }
}
