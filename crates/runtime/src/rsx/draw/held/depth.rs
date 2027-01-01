//! Depth buffers: one for each address, and the copies of them that textures read.

use super::{Held, MAX_SIDE, Verdict, Watch, World, make_colour, oldest, release_colour, settle};
use crate::rsx::be_proxy::backend::{Backend, MAX_TEXTURES, SamplerDesc};
use crate::rsx::depth_maps;
use crate::rsx::dispatch::NUM_CONSTANTS;
use crate::rsx::draw::coherence::{self, BE_RGBA8};
use crate::rsx::draw::diag::{counts::count, hitch};

/// `RSX_BE_MAX_VERTEX_TEXTURES`.
const MAX_VERTEX_TEXTURES: usize = 4;
/// `RSX_TOPOLOGY_TRIANGLES`.
const TRIANGLES: i32 = 4;
/// The vertex programs' constants: the title's, the position's scale and one more.
const BLOCK: usize = NUM_CONSTANTS + 2;
/// The frames without a larger pass after which a shadow map's buffer takes its own size again.
const SHRINK_AFTER: u32 = 120;
/// Shadow maps under this many texels a side share half of the shadow maps' memory.
const SMALL: u32 = 512;

/// What a texture unit reads a depth buffer through.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Read {
    pub handle: u32,
    /// The share of the image that the drawn area is.
    pub share: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Snapshot {
    read: Read,
    /// The size its reader declared, where that is not the drawn area's.
    size: Option<[u32; 2]>,
    whole: bool,
    /// Nothing was drawn since.
    current: bool,
}

/// An image of the buffer's words as colour, and its size.
type Words = (u32, [u32; 2]);

/// A depth buffer. It starts with a [`crate::rsx::draw::diag::view::Depth`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Depth {
    pub location: u32,
    pub offset: u32,
    pub w: u32,
    pub h: u32,
    pub handle: u32,
    /// The area the last pass drew, 0 before one did.
    pub used_w: u32,
    pub used_h: u32,
    /// The pitch at its last write.
    pub pitch: u32,
    /// The order of its last depth write or clear among all writes, 0 for none.
    pub write: u64,
    /// The clock then.
    pub last_write: u64,
    /// The clock when it was last bound or sampled.
    pub last_use: u64,
    /// The write watch's epoch at the last write, or 0.
    pub ww_epoch: u32,
    /// Guest bytes a pixel, 2 or 4, 0 when nothing says.
    pub pixel: u32,
    /// The GPU's image holds something.
    pub cleared: bool,
    /// Depth was written into it, or cleared by the title.
    pub written: bool,

    snapshot: Option<Snapshot>,
    /// Its words as colour, whether they are of the last write, and the image for the other size
    /// it is used at.
    words: Option<Words>,
    words_current: bool,
    spare_words: Option<Words>,
    /// The copy that the emulated depth-bounds test reads, its size, and `write` when it was made.
    bounds: Option<(u32, [u32; 2], u64)>,
    verdict: Verdict,
    /// The frame in which the watch last looked at its memory for a write, and how much of it.
    settled: Option<(u32, u64)>,
    /// The largest shadow map drawn at its address.
    shadow: [u32; 2],
    /// The last frame in which a pass needed more than those.
    larger: Option<u32>,
}

impl Depth {
    /// The area the last pass drew.
    const fn used(&self) -> [u32; 2] {
        [
            if self.used_w == 0 {
                self.w
            } else {
                self.used_w
            },
            if self.used_h == 0 {
                self.h
            } else {
                self.used_h
            },
        ]
    }

    /// The guest bytes that area covers. The rest of the image is this engine's, not the title's.
    pub(super) const fn span(&self) -> u64 {
        let [w, h] = self.used();
        let pixel = if self.pixel == 0 { 4 } else { self.pixel };
        w as u64 * h as u64 * pixel as u64
    }

    /// What it takes on the GPU: the buffer and its copy at the depth scale, the words as colour at
    /// the scene's.
    pub(super) fn bytes<M>(&self, world: &World<'_, M>) -> u64 {
        let area = |[w, h]: [u32; 2]| u64::from(w) * u64::from(h);
        let mut depth = area([self.w, self.h]) * u64::from(world.scales.depth_bytes.max(1));
        if let Some(s) = self.snapshot {
            depth += area(s.size.unwrap_or([self.w, self.h])) * 4;
        }
        let words = [self.words, self.spare_words];
        let words = words.iter().flatten();
        let words: u64 = words.map(|w| world.scales.bytes(area(w.1) * 4, w.1)).sum();
        let depth = if world.scales.as_scene(self.w, self.h) {
            super::config::scaled(depth, f64::from(world.scales.x) * f64::from(world.scales.y))
        } else {
            let scale = f64::from(world.scales.depth(self.w, self.h));
            super::config::scaled(depth, scale * scale)
        };
        depth + words
    }

    /// Gives back all its images. Its snapshot is the backend's and goes with the buffer.
    pub(super) fn release(&self, be: &Backend) {
        for (handle, _) in [self.words, self.spare_words].into_iter().flatten() {
            release_colour(be, handle);
        }
        if let Some((copy, ..)) = self.bounds {
            release_texture(be, copy);
        }
        if let Some(release) = be.depth_target_release.filter(|_| self.handle != 0) {
            // SAFETY: the live backend's function with its own `user`, and a handle it gave.
            unsafe { release(be.user, self.handle) };
        }
    }

    /// Later readers must see what was just written, not a copy from before it.
    fn outdate(&mut self) {
        if let Some(s) = &mut self.snapshot {
            s.current = false;
        }
        self.words_current = false;
    }
}

fn release_texture(be: &Backend, handle: u32) {
    if let Some(release) = be.texture_release {
        // SAFETY: the live backend's function with its own `user`, and a handle it gave.
        unsafe { release(be.user, handle) };
    }
}

impl Held {
    /// The slots of the depth buffers at an address.
    pub fn depth_at(&self, location: u32, offset: u32) -> impl Iterator<Item = usize> + '_ {
        self.depth_at.at(location, offset)
    }

    /// The depth buffer at an address that was written after `than`, and not by the game since. Not
    /// the one in `but`, which the draw writes.
    pub fn depth_newer<M: Watch>(
        &mut self,
        world: &mut World<'_, M>,
        [location, offset]: [u32; 2],
        than: u64,
        but: Option<usize>,
    ) -> Option<usize> {
        let slots: Vec<usize> = self.depth_at(location, offset).collect();
        slots.into_iter().find(|&i| {
            let z = &self.depth[i];
            Some(i) != but && z.written && z.last_write > than && !self.depth_stale(world, i)
        })
    }

    pub fn touch_depth(&mut self, slot: usize) {
        self.depth[slot].last_use = self.next();
    }

    /// The depth buffer for a pass of `pass` pixels, whose words are `pixel` bytes. It covers at
    /// least those, and remembers them: a reader samples the drawn area. `cover` is what it has to
    /// cover besides.
    pub fn depth_for<M: Watch>(
        &mut self,
        world: &mut World<'_, M>,
        at: [u32; 2],
        pass: [u32; 2],
        cover: [u32; 2],
        pixel: u32,
    ) -> Option<usize> {
        let slot = self.depth_covering(world, at, pass, cover)?;
        self.touch_depth(slot);
        let z = &mut self.depth[slot];
        z.pixel = pixel;
        if pass[0] != 0 && pass[1] != 0 {
            let used = [pass[0].min(z.w), pass[1].min(z.h)];
            if used != [z.used_w, z.used_h] {
                [z.used_w, z.used_h] = used;
                z.outdate();
            }
        }
        Some(slot)
    }

    /// The size a new buffer for the pass has.
    ///
    /// The canvas's at least, for one an early pass draws a part of before a larger one does. But a
    /// shadow map or another small pass gets its own: a canvas for each of a pool's dozens was most
    /// of a gigabyte.
    fn depth_size(&self, [w, h]: [u32; 2]) -> [u32; 2] {
        let [canvas_w, canvas_h] = self.config.canvas;
        let quarter = u64::from(w) * u64::from(h) * 4 >= u64::from(canvas_w) * u64::from(canvas_h);
        let own = depth_maps::own_size(w, h, self.config.square);
        if !own && (w == 0 || h == 0 || quarter) {
            [w.max(canvas_w), h.max(canvas_h)]
        } else {
            [w, h]
        }
    }

    fn depth_covering<M: Watch>(
        &mut self,
        world: &mut World<'_, M>,
        [location, offset]: [u32; 2],
        pass: [u32; 2],
        cover: [u32; 2],
    ) -> Option<usize> {
        let [w, h] = self.depth_size(pass);
        let mut want = [w.max(cover[0]), h.max(cover[1])];
        if want[0] > MAX_SIDE || want[1] > MAX_SIDE {
            return None;
        }
        let shadow = depth_maps::is_map(pass[0], pass[1]);
        let here = self.depth_at(location, offset).next();
        let mut shrinks = false;
        if let Some(i) = here {
            let z = &mut self.depth[i];
            if shadow {
                z.shadow = [z.shadow[0].max(pass[0]), z.shadow[1].max(pass[1])];
            } else if want[0] > z.shadow[0] || want[1] > z.shadow[1] {
                z.larger = Some(world.frame);
            }
            let z = *z;
            let fits = z.w >= want[0] && z.h >= want[1];
            // A pool lays its maps out anew all the time. An address that had a larger pass once
            // would keep the scene's scale for good, so a shadow map takes its buffer back.
            shrinks = shadow
                && fits
                && !depth_maps::is_map(z.w, z.h)
                && depth_maps::is_map(z.shadow[0], z.shadow[1])
                && z.larger
                    .is_none_or(|at| world.frame.wrapping_sub(at) > SHRINK_AFTER)
                && self.may_be_sharp(world, z.shadow, here);
            if fits && !shrinks {
                return Some(i);
            }
            want = if shrinks {
                z.shadow
            } else {
                [want[0].max(z.w), want[1].max(z.h)]
            };
        }
        if !self.may_be_sharp(world, want, here) {
            if self.said.past_cap.say(8) {
                eprintln!(
                    "[rsx engine] shadow maps past their memory cap: depth {location}:0x{offset:08X} {}x{} made at the scene's scale ({} so far)",
                    want[0], want[1], self.said.past_cap.0
                );
            }
            // No power of two any more: the backend draws it at the scene's scale, and so does
            // `Scales::depth`.
            want[0] += 1;
        }
        self.make_depth(world, [location, offset], want, pass, here, shrinks)
    }

    fn make_depth<M: Watch>(
        &mut self,
        world: &World<'_, M>,
        [location, offset]: [u32; 2],
        want: [u32; 2],
        pass: [u32; 2],
        here: Option<usize>,
        shrinks: bool,
    ) -> Option<usize> {
        let slot = here.unwrap_or_else(|| self.depth_room());
        let began = hitch::ticks();
        let create = world.be.depth_target_create?;
        // SAFETY: the live backend's function with its own `user`.
        let handle = unsafe { create(world.be.user, want[0], want[1]) };
        if handle == 0 {
            return here;
        }
        let why = if shrinks {
            " (back to its shadow maps' size)"
        } else {
            ""
        };
        if self.said.depth_made.say(64) {
            eprintln!(
                "[rsx engine] depth {location}:0x{offset:08X} {}x{} for a {}x{} pass, x{:.2}{why}",
                want[0],
                want[1],
                pass[0],
                pass[1],
                world.scales.depth(want[0], want[1])
            );
        }
        let shadow = depth_maps::is_map(pass[0], pass[1]);
        let mut made = Depth {
            location,
            offset,
            w: want[0],
            h: want[1],
            handle,
            last_use: self.next(),
            shadow: if shadow { pass } else { [0; 2] },
            larger: (!shadow).then_some(world.frame),
            ..Depth::default()
        };
        if let Some(old) = self.depth.get(slot).copied() {
            if here.is_some() {
                made.shadow = old.shadow;
                made.larger = old.larger;
                made.pixel = old.pixel;
                if old.written
                    && old.last_write > self.frame_began
                    && self.said.depth_remade.say(32)
                {
                    eprintln!(
                        "[rsx engine] depth {location}:0x{offset:08X} {}x{} drawn this frame, remade {}x{} for a {}x{} pass{why}, frame {} ({} so far)",
                        old.w,
                        old.h,
                        want[0],
                        want[1],
                        pass[0],
                        pass[1],
                        world.frame,
                        self.said.depth_remade.0
                    );
                }
            }
            old.release(world.be);
            self.depth[slot] = made;
        } else {
            self.depth.push(made);
        }
        count!(target_ticks, hitch::ticks().wrapping_sub(began));
        count!(depth_targets);
        self.moved();
        Some(slot)
    }

    /// Whether a depth buffer of this size may be drawn at the scale that is its own: it is the
    /// scene's, or there is room among the shadow maps' memory. `but` makes room for it.
    ///
    /// A fight makes dozens of maps a frame. Past the card's memory each failed image waits for the
    /// GPU, a tenth of a second.
    fn may_be_sharp<M>(&self, world: &World<'_, M>, [w, h]: [u32; 2], but: Option<usize>) -> bool {
        let scale = world.scales.depth(w, h);
        if scale <= world.scales.scene {
            return true;
        }
        if world.tight {
            return false;
        }
        let small = |w, h| w < SMALL && h < SMALL;
        // The buffer and its copy.
        let texels = u64::from(w) * u64::from(h);
        let new = super::config::scaled(texels * 12, f64::from(scale) * f64::from(scale));
        let (mut all, mut of_small) = (new, new);
        for (i, z) in self.depth.iter().enumerate() {
            if Some(i) != but && !world.scales.as_scene(z.w, z.h) {
                let bytes = z.bytes(world);
                all += bytes;
                of_small += if small(z.w, z.h) { bytes } else { 0 };
            }
        }
        let most = self.config.shadow_bytes;
        all <= most && (!small(w, h) || of_small <= most / 2)
    }

    /// The slot for a new buffer: past the end, or of the oldest one that loses nothing, or of the
    /// oldest.
    fn depth_room(&mut self) -> usize {
        if self.depth.len() < self.config.depths {
            return self.depth.len();
        }
        let old = oldest(
            self.depth.iter().map(|z| z.last_use),
            self.frame_began,
            None,
        );
        let slot = old
            .iter()
            .copied()
            .find(|&i| self.depth_is_dead(i))
            .unwrap_or_else(|| {
                let slot = old.first().copied().unwrap_or_else(|| {
                    let uses = self.depth.iter().map(|z| z.last_use);
                    uses.zip(0..).min().map_or(0, |(_, i)| i)
                });
                self.lost(slot, "depth list full");
                slot
            });
        if self.said.depth_full.say(4) {
            eprintln!(
                "[rsx engine] depth list full: 0x{:08X} goes",
                self.depth[slot].offset
            );
        }
        slot
    }

    /// Nothing was written into it, or it was drawn over since.
    pub(super) fn depth_is_dead(&self, slot: usize) -> bool {
        let z = &self.depth[slot];
        !z.written || self.drawn_over(z.location, z.offset, z.span(), z.last_write)
    }

    /// A written buffer goes: a shadow map shown again later comes back empty.
    pub(super) fn lost(&mut self, slot: usize, why: &str) {
        if self.said.lossy.say(32) {
            let z = &self.depth[slot];
            eprintln!(
                "[rsx mem] depth {}:0x{:08X} {}x{} dropped ({why}; idle {} binds; {} so far): its contents are lost",
                z.location,
                z.offset,
                z.w,
                z.h,
                self.serial - z.last_use,
                self.said.lossy.0
            );
        }
    }

    /// The image holds something. Of the title's too, unless the engine cleared its `own` new image
    /// before the first draw.
    pub fn cleared_depth(&mut self, slot: usize, own: bool) {
        let z = &mut self.depth[slot];
        z.cleared = true;
        z.written &= !own;
    }

    /// After a draw or a clear wrote depth. A clear is a write too: a shadow map with nothing in it
    /// reads as the far plane.
    pub fn wrote_depth<M: Watch>(&mut self, world: &mut World<'_, M>, slot: usize, pitch: u32) {
        self.writes += 1;
        let last_write = self.next();
        if !self.depth[slot].written {
            self.rebind();
        }
        let z = &mut self.depth[slot];
        z.cleared = true;
        z.written = true;
        z.write = self.writes;
        z.last_write = last_write;
        z.pitch = pitch;
        let span = z.span();
        settle(world, &mut z.settled, [z.location, z.offset], span);
        z.ww_epoch = world.mem.epoch().unwrap_or(0);
        // What the game had written over is drawn over now.
        if z.verdict.stale {
            z.verdict = Verdict::default();
        }
        z.outdate();
    }

    /// Whether the game has written over it since the GPU last did: whole pages of it alone.
    pub fn depth_stale<M: Watch>(&mut self, world: &mut World<'_, M>, slot: usize) -> bool {
        let z = &mut self.depth[slot];
        if world.mem.epoch().is_none() || z.last_write == 0 || z.ww_epoch == 0 {
            return false;
        }
        if z.verdict.frame != Some(world.frame) {
            let was = z.verdict.stale;
            let span = u32::try_from(z.span()).unwrap_or(u32::MAX);
            let stale = coherence::written(world.mem, z.location, z.offset, span, z.ww_epoch);
            z.verdict = Verdict {
                frame: Some(world.frame),
                stale,
            };
            if stale && !was && self.said.depth_over.say(24) {
                eprintln!(
                    "[rsx engine] depth {}:0x{:08X} {}x{} overwritten by the game since its last write: reads decode memory ({} so far)",
                    z.location, z.offset, z.w, z.h, self.said.depth_over.0
                );
            }
        }
        z.verdict.stale
    }

    /// A copy of a depth buffer to sample, made at most once after each write.
    ///
    /// `size` is what the reader declares. A swizzled map drawn at 512x256 and read as 512x512 is
    /// that texture's top half, so where it is not the drawn area's the copy has the reader's.
    ///
    /// With `whole` the reader looks only inside the drawn area and scales by [`Read::share`], so
    /// that a backend that can read a buffer in place need not copy a part of it.
    pub fn snapshot<M>(
        &mut self,
        world: &World<'_, M>,
        slot: usize,
        size: Option<[u32; 2]>,
        whole: bool,
    ) -> Option<Read> {
        let be = world.be;
        let z = &mut self.depth[slot];
        if !z.written {
            return None;
        }
        let used = z.used();
        let sized = be.depth_snapshot_sized;
        let size = size.filter(|&s| sized.is_some() && s != used && s[0] != 0 && s[1] != 0);
        let part = used != [z.w, z.h];
        let whole = whole
            && size.is_none()
            && part
            && be.depth_reads_whole.is_some_and(|f| {
                // SAFETY: the live backend's function with its own `user`.
                unsafe { f(be.user) != 0 }
            });
        if let Some(s) = z.snapshot
            && s.current
            && (s.size, s.whole) == (size, whole)
        {
            return Some(s.read);
        }
        let plain = be.depth_snapshot?;
        let [w, h] = if whole { [z.w, z.h] } else { used };
        count!(depth_snapshots);
        let began = hitch::ticks();
        // SAFETY: the live backend's functions with its own `user`, and a handle it gave.
        let handle = unsafe {
            match (size, sized) {
                (Some([to_w, to_h]), Some(f)) => f(be.user, z.handle, w, h, to_w, to_h),
                _ => plain(be.user, z.handle, w, h),
            }
        };
        count!(snapshot_ticks, hitch::ticks().wrapping_sub(began));
        if handle == 0 {
            return None;
        }
        #[allow(clippy::cast_precision_loss, reason = "sides of images")]
        let share = if whole {
            [used[0] as f32 / z.w as f32, used[1] as f32 / z.h as f32]
        } else {
            [1.0; 2]
        };
        // The one before is still the backend's own: it has one for each buffer.
        let read = Read { handle, share };
        z.snapshot = Some(Snapshot {
            read,
            size,
            whole,
            current: true,
        });
        Some(read)
    }

    /// The copy that the emulated depth-bounds test reads: the whole buffer before the draw.
    pub fn bounds_copy<M>(&mut self, world: &World<'_, M>, slot: usize) -> Option<u32> {
        let be = world.be;
        let z = &mut self.depth[slot];
        let size = [z.w, z.h];
        if let Some((copy, of, at)) = z.bounds
            && (of, at) == (size, z.write)
        {
            return Some(copy);
        }
        let snapshot = be.depth_snapshot?;
        // SAFETY: the live backend's function with its own `user`, and a handle it gave.
        let copy = unsafe { snapshot(be.user, z.handle, z.w, z.h) };
        if copy == 0 {
            return None;
        }
        if let Some((old, ..)) = z.bounds.filter(|b| b.0 != copy) {
            release_texture(be, old);
        }
        z.bounds = Some((copy, size, z.write));
        Some(copy)
    }

    /// A depth buffer's own words as colour, D24S8 read as A8R8G8B8, and whether they had to be
    /// drawn just now, which leaves other things bound than the engine last did.
    ///
    /// Titles rebuild depth that way, for shadows and decals laid on the ground. `pipeline` is the
    /// one that draws them from a snapshot.
    pub fn depth_as_colour<M>(
        &mut self,
        world: &World<'_, M>,
        slot: usize,
        pipeline: impl FnOnce(&Backend) -> Option<u32>,
    ) -> Option<(u32, bool)> {
        if let (Some((handle, _)), true) = (self.depth[slot].words, self.depth[slot].words_current)
        {
            return Some((handle, false));
        }
        count!(depth_as_color);
        let from = self.snapshot(world, slot, None, true)?;
        let z = &mut self.depth[slot];
        let size = z.used();
        if z.words.is_some_and(|w| w.1 != size) {
            // One used at two sizes in turn keeps an image for each.
            std::mem::swap(&mut z.words, &mut z.spare_words);
            if let Some((other, _)) = z.words.take_if(|w| w.1 != size) {
                release_colour(world.be, other);
            }
        }
        let handle = if let Some((handle, _)) = z.words {
            handle
        } else {
            let handle = make_colour(world.be, BE_RGBA8, size[0], size[1], None)?;
            z.words = Some((handle, size));
            handle
        };
        draw_words(world, handle, size, from, pipeline(world.be)?)?;
        z.words_current = true;
        Some((handle, true))
    }
}

/// One draw over all of `target`.
fn draw_words<M>(
    world: &World<'_, M>,
    target: u32,
    [w, h]: [u32; 2],
    from: Read,
    pipeline: u32,
) -> Option<()> {
    const QUAD: [[f32; 4]; 6] = [
        [-1.0, -1.0, 0.0, 1.0],
        [1.0, -1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [-1.0, -1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [-1.0, 1.0, 0.0, 1.0],
    ];
    static CONSTANTS: [[f32; 4]; BLOCK] = {
        let mut block = [[0.0; 4]; BLOCK];
        // The scale of a position.
        block[NUM_CONSTANTS] = [1.0, 1.0, 1.0, 0.0];
        block
    };
    // The shader finds the snapshot's texel under each of the target's pixels: one over the size in
    // those, by the share that was drawn.
    #[allow(
        clippy::cast_precision_loss,
        clippy::float_cmp,
        reason = "sides of images, and a scale that is exactly one"
    )]
    let pixels = |side: u32, scale: f32| {
        if scale == 1.0 {
            side as f32
        } else {
            (side as f32).mul_add(scale, 0.5).floor()
        }
    };
    let mut bias = [0.0f32; 8];
    let [x, y] = world.scales.of([w, h]);
    bias[0] = from.share[0] / pixels(w, x);
    bias[1] = from.share[1] / pixels(h, y);
    let mut textures = [0; MAX_TEXTURES];
    textures[0] = from.handle;
    let samplers = [SamplerDesc::default(); MAX_TEXTURES];
    let (no_textures, no_samplers) = (
        [0u32; MAX_VERTEX_TEXTURES],
        [SamplerDesc::default(); MAX_VERTEX_TEXTURES],
    );
    let (be, user) = (world.be, world.be.user);
    #[allow(clippy::cast_precision_loss, reason = "sides of images")]
    let (across, down) = (w as f32, h as f32);
    // SAFETY: the live backend's functions with its own `user`; it copies what each is given before
    // it returns.
    unsafe {
        be.bind_targets?(user, &raw const target, 1, 0);
        be.bind_pipeline?(user, pipeline);
        #[allow(clippy::cast_possible_truncation, reason = "8 KB")]
        be.bind_vs_constants?(
            user,
            CONSTANTS.as_ptr().cast(),
            size_of_val(&CONSTANTS) as u32,
        );
        be.bind_ps_constants?(user, bias.as_ptr().cast(), 32);
        be.bind_textures?(user, textures.as_ptr(), samplers.as_ptr(), 1);
        be.bind_vertex_textures?(user, no_textures.as_ptr(), no_samplers.as_ptr(), 0);
        be.set_viewport?(user, 0.0, 0.0, across, down);
        be.set_scissor?(user, 0, 0, w, h);
        be.set_stencil_ref?(user, 0);
        be.draw?(
            user,
            TRIANGLES,
            QUAD.as_ptr().cast(),
            6,
            16,
            std::ptr::null(),
            0,
        );
    }
    Some(())
}
