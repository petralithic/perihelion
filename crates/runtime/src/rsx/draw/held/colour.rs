//! Colour targets: found, made, let go, and kept in step with guest memory.

use super::{
    Held, MAIN, MAX_SIDE, Verdict, Watch, World, make_colour, oldest, overlap, release_colour,
    settle,
};
use crate::rsx::be_proxy::backend::{Enum, MAX_COLOR_TARGETS};
use crate::rsx::dispatch::ffi::Surface;
use crate::rsx::draw::coherence::{self, BE_FP16, BE_RGBA8, Image, SWIZZLED, Stored};
use crate::rsx::draw::diag::{counts::count, hitch};
use crate::rsx::draw::render_state::surface_format;
use crate::rsx::draw::targets::{self, Target};
use crate::rsx::texture::decode::decode;
use crate::rsx::texture::layout::Layout;
use crate::rsx::tiling;

/// `RSX_BE_FMT_R32G32B32A32F`.
const BE_FP32: Enum = 12;
/// One sample a pixel, as `rsx_msaa_grid` says it.
pub(super) const ONE_SAMPLE: u32 = 0x101;
/// Two samples side by side.
const TWO_SAMPLES: u32 = 0x102;

/// A colour target. It starts with a [`crate::rsx::draw::diag::view::Surface`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Colour {
    pub location: u32,
    pub offset: u32,
    pub w: u32,
    pub h: u32,
    /// Guest bytes a row, 0 when it is not known.
    pub pitch: u32,
    /// Samples a pixel, `x | y << 8`.
    pub grid: u32,
    pub format: Enum,
    pub handle: u32,
    /// The order of its last colour write among all writes, 0 for none.
    pub write: u64,
    /// The clock at its last write, 0 while the GPU has written nothing into it.
    pub last_write: u64,
    /// The clock when it was last bound or sampled.
    pub last_use: u64,
    /// `SURFACE_FORMAT`'s colour field when last bound, 0 for a target only copies made.
    pub rsx_format: u32,
    /// Its type then.
    pub raster: u32,
    /// The rows copies have filled, 0 for a target that was drawn into: it holds all of them.
    pub copied: u32,
    /// The write watch's epoch at the GPU's last write, or 0.
    pub ww_epoch: u32,
    /// More than a clear has written it.
    pub drawn: bool,
    /// Its last draw packed it as sRGB.
    pub srgb: bool,

    /// Where pages are watched only when asked for: the epoch from which its own have been.
    pub(super) armed: Option<u32>,
    /// `last_write` when guest memory last got its pixels.
    pub(super) synced: u64,
    pub(super) verdict: Verdict,
    /// The frame in which the watch last looked at its memory for a write, and how much of it.
    settled: Option<(u32, u64)>,
    /// The copy that a draw into it samples, of which handle, and `last_write` when it was made.
    own: (u32, u32, u64),
    /// The texture size its edges were last spread for, and `last_write` then.
    edge: ([u32; 2], u64),
}

impl Colour {
    /// Bytes a pixel in guest memory.
    pub(super) const fn pixel(&self) -> u32 {
        match self.format {
            BE_FP16 => 8,
            BE_FP32 => 16,
            _ => 4,
        }
    }

    /// The rows it holds: those copies filled, or all.
    pub(super) const fn rows(&self) -> u32 {
        if self.copied == 0 {
            self.h
        } else {
            self.copied
        }
    }

    const fn row(&self) -> u32 {
        if self.raster == SWIZZLED || self.pitch == 0 {
            self.w * self.pixel()
        } else {
            self.pitch
        }
    }

    /// The guest bytes its pixels stand for. A copy's target holds the rows its copies filled, not
    /// the rest of the size it was grown to.
    pub(super) const fn span(&self) -> u64 {
        let rows = if self.rsx_format == 0 && self.copied != 0 && self.copied < self.h {
            self.copied
        } else {
            self.h
        };
        self.row() as u64 * rows as u64
    }

    pub(super) const fn image(&self) -> Image {
        Image {
            handle: self.handle,
            location: self.location,
            offset: self.offset,
            w: self.w,
            h: self.h,
            pitch: self.pitch,
            format: self.format,
            rsx_format: self.rsx_format,
            raster: self.raster,
            rows: if self.last_write == 0 {
                0
            } else if self.copied != 0 {
                self.copied
            } else {
                self.h
            },
            ww_epoch: self.ww_epoch,
        }
    }

    /// What it takes on the GPU, at the guest's size. The backend makes no image before the first
    /// write, and keeps the copy that a draw into it samples for as long as the target.
    pub(super) const fn bytes(&self) -> u64 {
        if self.last_write == 0 {
            return 0;
        }
        let one = self.w as u64 * self.h as u64 * self.pixel() as u64;
        if self.own.0 != 0 && self.own.1 == self.handle {
            one * 2
        } else {
            one
        }
    }
}

/// The image a reader takes to be at an address.
#[derive(Clone, Copy, Debug)]
pub struct Sought {
    pub size: [u32; 2],
    /// Bytes from row to row, 0 when it is not known.
    pub pitch: u32,
}

impl Sought {
    /// Whether the target's rows may lie as the reader has them.
    const fn fits(self, c: &Colour) -> bool {
        self.pitch == 0 || c.pitch == 0 || c.raster == SWIZZLED || c.pitch == self.pitch
    }
}

/// What a target would lose if it went.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Loss {
    /// Never drawn into, or drawn or written over since.
    Nothing,
    /// Guest memory can have its pixels.
    WriteBack,
    Pixels,
}

/// What came of putting a target's pixels into guest memory before it goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Retired {
    /// It may go.
    Saved,
    /// The GPU has the only copy.
    Stays,
}

impl Held {
    /// The slots of the targets at an address.
    pub fn colour_at(&self, location: u32, offset: u32) -> impl Iterator<Item = usize> + '_ {
        self.colour_at.at(location, offset)
    }

    /// The target a reader at an address means: the last one written of exactly its size, or else
    /// of any. Without a size, of any.
    ///
    /// One of its size whose rows lie otherwise is not the image it reads, once a later one's lie
    /// as it says. Into the Nexus copies its scene to 320x180 at 640 bytes a row, then draws its
    /// bloom there as 320x192 at 1280 and reads 320x180 of that: the old copy, taken for its size,
    /// was added over the whole screen.
    #[must_use]
    pub fn find(&self, location: u32, offset: u32, sought: Option<Sought>) -> Option<usize> {
        let write = |i: usize| self.colour[i].last_write;
        let newest = |which: &dyn Fn(&Colour) -> bool| {
            let here = self.colour_at(location, offset);
            here.filter(|&i| which(&self.colour[i]))
                .reduce(|best, i| if write(i) > write(best) { i } else { best })
        };
        let any = newest(&|_| true)?;
        let Some(s) = sought else { return Some(any) };
        let sized = |c: &Colour| s.size == [c.w, c.h];
        if sized(&self.colour[any]) && s.fits(&self.colour[any]) {
            return Some(any);
        }
        newest(&|c| sized(c) && s.fits(c)).or_else(|| {
            let Some(exact) = newest(&sized) else {
                return Some(any);
            };
            newest(&|c| s.fits(c))
                .filter(|&i| write(i) > write(exact))
                .or(Some(exact))
        })
    }

    /// The target a display buffer of `size` shows: the last one written that covers most of it, as
    /// the console shows what its memory holds. Quest for Booty registers 1280x720 and draws its last
    /// pass into 1280x704, and an older target of just the size must not hide that. A small one, a
    /// step of a post process that has the address for a while, is taken only when there is no
    /// other.
    #[must_use]
    pub fn front(&self, location: u32, offset: u32, size: [u32; 2]) -> Option<usize> {
        self.colour_at(location, offset)
            .filter(|&i| {
                let c = &self.colour[i];
                c.last_write != 0 && c.w == size[0] && c.h >= size[1] - size[1] / 4
            })
            .max_by_key(|&i| self.colour[i].last_write)
            .or_else(|| self.find(location, offset, Some(Sought { size, pitch: 0 })))
    }

    /// The last target written at an address, by a clear at least.
    #[must_use]
    pub fn last_written(&self, location: u32, offset: u32) -> Option<usize> {
        self.find(location, offset, None)
            .filter(|&i| self.colour[i].last_write != 0)
    }

    /// The clock at the last draw into any target at an address, 0 when none was drawn into.
    #[must_use]
    pub fn last_drawn(&self, location: u32, offset: u32) -> u64 {
        self.colour_at(location, offset)
            .map(|i| &self.colour[i])
            .filter(|c| c.drawn)
            .map(|c| c.last_write)
            .max()
            .unwrap_or(0)
    }

    /// Whether nothing else, colour or depth, is at this target's address.
    #[must_use]
    pub fn alone(&self, slot: usize) -> bool {
        let c = &self.colour[slot];
        self.colour_at(c.location, c.offset).eq([slot])
            && self.depth_at(c.location, c.offset).next().is_none()
    }

    /// A draw samples it, which is as much a use as drawing into it: a target drawn once and read
    /// in every frame since must not look idle.
    pub fn touch_colour(&mut self, slot: usize) {
        self.colour[slot].last_use = self.next();
    }

    /// The target of this address, size and format, made when there is none.
    ///
    /// One block of memory is drawn into at several sizes within a frame, and the reader of each
    /// wants its own: so another size is another target, never the same one remade.
    pub fn colour_for<M: Watch>(
        &mut self,
        world: &mut World<'_, M>,
        [location, offset]: [u32; 2],
        [w, h]: [u32; 2],
        format: Enum,
        grid: u32,
    ) -> Option<usize> {
        let [canvas_w, canvas_h] = self.config.canvas;
        let w = if w == 0 { canvas_w } else { w };
        let h = if h == 0 { canvas_h } else { h };
        let found = self.colour_at(location, offset).find(|&i| {
            let c = &self.colour[i];
            (c.w, c.h, c.format) == (w, h, format)
        });
        if let Some(i) = found {
            self.touch_colour(i);
            return Some(i);
        }
        if w > MAX_SIDE || h > MAX_SIDE {
            if self.said.implausible.say(8) {
                eprintln!("[rsx engine] rejected implausible surface 0x{offset:X} {w}x{h}");
            }
            return self.find(location, offset, None);
        }
        let slot = self.colour_room(world, [location, offset], [w, h])?;

        let row = self.first_pixels(world, [location, offset], [w, h], format);
        let first = row.map(|row| (&self.pixels[..row as usize * h as usize], row));
        let began = hitch::ticks();
        let handle = make_colour(world.be, format, w, h, first)?;
        let made = Colour {
            location,
            offset,
            w,
            h,
            grid,
            format,
            handle,
            last_use: self.next(),
            ..Colour::default()
        };
        if let Some(old) = self.colour.get_mut(slot) {
            release_colour(world.be, old.handle);
            *old = made;
        } else {
            self.colour.push(made);
        }
        count!(target_ticks, hitch::ticks().wrapping_sub(began));
        count!(color_targets);
        self.moved();
        if self.said.made.say(16) {
            let seeded = if row.is_some() {
                " (seeded from guest memory)"
            } else {
                ""
            };
            eprintln!(
                "[rsx engine] surface {location}:0x{offset:08X} {w}x{h} fmt {format}{seeded}"
            );
        }
        Some(slot)
    }

    /// The slot for a new target: past the end, or that of one that may go.
    fn colour_room<M: Watch>(
        &mut self,
        world: &mut World<'_, M>,
        [location, offset]: [u32; 2],
        [w, h]: [u32; 2],
    ) -> Option<usize> {
        let n = self.colour.len();
        if n < self.config.targets {
            return Some(n);
        }
        if let Some(slot) = self.colour_victim(world) {
            return Some(slot);
        }
        // Rather than lose a target's pixels, the list grows. Past that this target is not made,
        // and its draws are skipped.
        if n < self.config.targets + self.config.spare {
            if self.said.grown.say(8) {
                eprintln!(
                    "[rsx engine] target list full of targets whose pixels are only on the GPU: grown to {} ({} so far)",
                    n + 1,
                    self.said.grown.0
                );
            }
            return Some(n);
        }
        if self.said.refused.say(8) {
            eprintln!(
                "[rsx engine] target list full ({n}) of targets whose pixels are only on the GPU: {location}:0x{offset:08X} {w}x{h} not made ({} so far)",
                self.said.refused.0
            );
        }
        None
    }

    /// What the title put into memory before it draws there, as the rows of a new target in
    /// `pixels`, and the bytes of one.
    ///
    /// Main memory only. Video memory is reserved, and may not be backed where nothing was put.
    fn first_pixels<M: Watch>(
        &mut self,
        world: &mut World<'_, M>,
        [location, offset]: [u32; 2],
        [w, h]: [u32; 2],
        format: Enum,
    ) -> Option<u32> {
        /// A8R8G8B8, in rows.
        const LINEAR_ARGB: u32 = 0x85 | 0x20;
        if location != MAIN || format != BE_RGBA8 {
            return None;
        }
        let layout = Layout::new(LINEAR_ARGB, w, h, 0);
        let mut guest = vec![0; layout.face_bytes as usize];
        if guest.is_empty() || !tiling::read(world.mem, location, offset, &mut guest) {
            return None;
        }
        let row = layout.dst_row_bytes;
        let px = coherence::room(&mut self.pixels, row as usize * h as usize);
        decode(px, row as usize, &guest, w, h, &layout, world.argb_as_rgba);
        Some(row)
    }

    /// The targets `SET_SURFACE_COLOR_TARGET` names, A first, and how many: up to the first that
    /// cannot be made or was named before, which no host attaches twice. A has `w` x `h` pixels.
    pub fn targets<M: Watch>(
        &mut self,
        world: &mut World<'_, M>,
        surface: &Surface,
        [w, h]: [u32; 2],
        grid: u32,
    ) -> ([usize; MAX_COLOR_TARGETS], usize) {
        let mut slots = [0; MAX_COLOR_TARGETS];
        let format = surface_format(surface.color_format);
        let mut size = [w.saturating_mul(grid & 0xFF), h.saturating_mul(grid >> 8)];
        for n in 0..targets::count(surface) as usize {
            let t = Target::of(surface, n);
            let at = [t.location, t.offset];
            let slot = match self.colour_for(world, at, size, format, grid) {
                Some(slot) if !slots[..n].contains(&slot) => slot,
                _ => return (slots, n),
            };
            let c = &mut self.colour[slot];
            c.pitch = t.pitch;
            c.rsx_format = t.rsx_format;
            c.raster = t.raster;
            // The host draws in the extent of A, which every other must cover.
            size = [c.w, c.h];
            // Drawn into from here on: every row is the GPU's.
            c.copied = 0;
            slots[n] = slot;
        }
        (slots, targets::count(surface) as usize)
    }

    /// After a draw wrote colour into these, or a clear filled them.
    pub fn wrote_colour<M: Watch>(
        &mut self,
        world: &mut World<'_, M>,
        slots: &[usize],
        drew: bool,
    ) {
        self.writes += 1;
        for &i in slots {
            let last_write = self.next();
            if drew && !self.colour[i].drawn {
                self.rebind();
                self.colour[i].drawn = true;
            }
            let c = &mut self.colour[i];
            // The first write of any kind: a cleared target is written back too.
            if c.last_write == 0 && world.mem.watches_when_asked() {
                c.armed = arm(world.mem, c);
            }
            c.write = self.writes;
            c.last_write = last_write;
            // Every row, those a copy is about to fill too.
            let span = u64::from(c.row()) * u64::from(c.h);
            settle(world, &mut c.settled, [c.location, c.offset], span);
            c.ww_epoch = world.mem.epoch().unwrap_or(0);
            // What the game had written over is drawn over now.
            if c.verdict.stale {
                c.verdict = Verdict::default();
            }
        }
    }

    /// Whether its last draw packed it as sRGB.
    pub fn packs_srgb(&mut self, slot: usize, srgb: bool) {
        self.colour[slot].srgb = srgb;
    }

    /// Whether the game has written over a target since the GPU last wrote it: a read there takes
    /// the game's bytes.
    pub fn colour_stale<M: Watch>(&mut self, world: &mut World<'_, M>, slot: usize) -> bool {
        let c = &mut self.colour[slot];
        if world.mem.epoch().is_none() || c.last_write == 0 || c.ww_epoch == 0 {
            return false;
        }
        if c.verdict.frame != Some(world.frame) {
            let span = u32::try_from(c.span()).unwrap_or(u32::MAX);
            let stale = coherence::written(world.mem, c.location, c.offset, span, c.ww_epoch);
            c.verdict = Verdict {
                frame: Some(world.frame),
                stale,
            };
            if stale && self.said.colour_over.say(16) {
                eprintln!(
                    "[rsx engine] target {}:0x{:08X} {}x{} overwritten by the game since its last draw: reads decode memory",
                    c.location, c.offset, c.w, c.h
                );
            }
        }
        c.verdict.stale
    }

    /// A unit's last answer was this target, and nothing it names changed since: whether it is still
    /// the answer, which counts as a use. Where images are `shared`, others at its address, the
    /// search has to find it again.
    pub fn keep<M: Watch>(
        &mut self,
        world: &mut World<'_, M>,
        slot: usize,
        at: [u32; 2],
        sought: Option<Sought>,
        shared: bool,
    ) -> bool {
        let [location, offset] = at;
        let keeps = !self.colour_stale(world, slot)
            && (!shared
                || (self.find(location, offset, sought) == Some(slot)
                    && self.colour[slot].last_write != 0
                    // Else a depth buffer there is read as colour.
                    && (self.last_drawn(location, offset) != 0
                        || self.depth_newer(world, at, 0, None).is_none())));
        if keeps {
            self.touch_colour(slot);
        }
        keeps
    }

    /// What a draw samples that also writes this target: a copy of what it held before.
    ///
    /// Draws that each read the target through a copy share one ([`Self::own_copy_kept`]), as the
    /// RSX's texture cache would give them; anything else that writes it outdates the copy. Without
    /// `reuse` each draw gets its own.
    pub fn own_copy<M>(&mut self, world: &World<'_, M>, slot: usize, reuse: bool) -> Option<u32> {
        let c = &mut self.colour[slot];
        let (copy, of, at) = c.own;
        if !(reuse && copy != 0 && (of, at) == (c.handle, c.last_write)) {
            let snapshot = world.be.color_snapshot?;
            // SAFETY: the live backend's function with its own `user`, and a handle it gave.
            let copy = unsafe { snapshot(world.be.user, c.handle, c.w, c.h) };
            c.own = (copy, c.handle, c.last_write);
        }
        let copy = c.own.0;
        self.touch_colour(slot);
        (copy != 0).then_some(copy)
    }

    /// After a draw that read the target through its copy wrote it: the copy still serves.
    pub fn own_copy_kept(&mut self, slot: usize) {
        let c = &mut self.colour[slot];
        c.own.2 = c.last_write;
    }

    /// Before a texture smaller than a copy's target is read from it with a clamp: spreads the
    /// texture's last column and row over the texels past them.
    ///
    /// The RSX clamps at the texture's edge, the sampler here at the target's, and the texels in
    /// between hold nothing. Only copies' targets: past a texture in any other lies what was drawn.
    pub fn spread_edges<M>(
        &mut self,
        world: &World<'_, M>,
        slot: usize,
        size: [u32; 2],
        wrap: u32,
    ) {
        let c = &mut self.colour[slot];
        let [w, h] = size;
        let Some(blit) = world.be.blit else { return };
        if c.rsx_format != 0
            || w == 0
            || h == 0
            || h > c.copied
            || w > c.w
            || h > c.h
            || size == [c.w, c.h]
            || c.edge == (size, c.last_write)
        {
            return;
        }
        // CLAMP_TO_EDGE, CLAMP and MIRROR_ONCE's two.
        let clamps = |mode| matches!(mode & 0xF, 3 | 5 | 6 | 8);
        let across = clamps(wrap) && w < c.w;
        let down = clamps(wrap >> 8) && h < c.h;
        let copy = |from: [u32; 4], to: [u32; 4]| {
            // SAFETY: the live backend's function with its own `user`; both rectangles are in it.
            unsafe {
                blit(
                    world.be.user,
                    c.handle,
                    from[0],
                    from[1],
                    from[2],
                    from[3],
                    c.handle,
                    to[0],
                    to[1],
                    to[2],
                    to[3],
                )
            };
        };
        if across {
            copy([w - 1, 0, 1, h], [w, 0, c.w - w, h]);
        }
        if down {
            copy([0, h - 1, w, 1], [0, h, w, c.h - h]);
        }
        if across && down {
            copy([w - 1, h - 1, 1, 1], [w, h, c.w - w, c.h - h]);
        }
        c.edge = (size, c.last_write);
    }

    /// The target that a 2D transfer's bytes at `offset` are in. The rows of one in lines must be
    /// the transfer's `pitch` apart. Where several overlap, the one that starts last.
    fn holding(&self, location: u32, offset: u32, pitch: u32) -> Option<usize> {
        let inside = |c: &Colour| {
            let at = offset.checked_sub(c.offset)?;
            let pixel = match c.format {
                BE_RGBA8 => 4,
                BE_FP16 => 8,
                _ => return None,
            };
            (c.location == location
                && if c.raster == SWIZZLED {
                    u64::from(at) < c.span()
                } else {
                    c.pitch == pitch && at / pitch < c.h && at % pitch < c.w * pixel
                })
            .then_some(c.offset)
        };
        self.colour
            .iter()
            .enumerate()
            .filter_map(|(i, c)| Some((inside(c)?, i)))
            .max()
            .map(|(_, i)| i)
    }

    /// Before a 2D transfer reads `h` rows of `w` 32-bit words, `pitch` bytes apart, at an address:
    /// puts what the GPU drew there into guest memory.
    pub fn guest_read<M: Watch>(
        &mut self,
        world: &mut World<'_, M>,
        [location, offset]: [u32; 2],
        pitch: u32,
        [w, h]: [u32; 2],
    ) {
        if pitch == 0 || w == 0 || h == 0 {
            return;
        }
        let Some(slot) = self.holding(location, offset, pitch) else {
            return;
        };
        let c = &mut self.colour[slot];
        if c.synced == c.last_write {
            return;
        }
        let stored = coherence::store_rect(
            world.be,
            world.mem,
            &c.image(),
            offset,
            w,
            h,
            world.argb_as_rgba,
            &mut self.pixels,
        );
        if stored == Stored::All {
            c.synced = c.last_write;
        }
    }

    /// After one wrote them: the GPU's copy gets them too.
    pub fn guest_wrote<M: Watch>(
        &mut self,
        world: &mut World<'_, M>,
        [location, offset]: [u32; 2],
        pitch: u32,
        [w, h]: [u32; 2],
    ) {
        if pitch == 0 || w == 0 || h == 0 {
            return;
        }
        if let Some(slot) = self.holding(location, offset, pitch) {
            let c = &self.colour[slot];
            let image = c.image();
            let (rgba, px) = (world.argb_as_rgba, &mut self.pixels);
            if c.raster == SWIZZLED {
                let newer = c.last_write != c.synced;
                let rows = coherence::Rows {
                    offset,
                    pitch,
                    w,
                    h,
                };
                coherence::load_swizzled(world.be, world.mem, &image, &rows, newer, rgba, px);
            } else {
                coherence::load_rect(world.be, world.mem, &image, offset, w, h, rgba, px);
            }
        }
    }

    /// Before the CPU copies out of `[offset, offset + bytes)`: every target there puts what guest
    /// memory has not seen into it. How many did.
    pub fn sync_range<M: Watch>(
        &mut self,
        world: &mut World<'_, M>,
        [location, offset]: [u32; 2],
        bytes: u32,
    ) -> u32 {
        let mut n = 0;
        for c in &mut self.colour {
            if !c.drawn || c.location != location || c.synced == c.last_write {
                continue;
            }
            let image = c.image();
            let span = u64::from(image.span());
            if span == 0
                || !overlap(c.offset, span, offset, u64::from(bytes))
                || image.rows_written(world.mem, 0, c.h)
            {
                continue;
            }
            let px = &mut self.pixels;
            if coherence::store(world.be, world.mem, &image, world.argb_as_rgba, px) {
                c.synced = c.last_write;
                n += 1;
            }
        }
        if n != 0 && self.said.synced.say(16) {
            eprintln!(
                "[rsx engine] {n} target(s) in {location}:0x{offset:08X}+0x{bytes:X} read back for a CPU copy out of it"
            );
        }
        n
    }

    /// Before a target goes: guest memory gets what was drawn into it, as the RSX would have left
    /// it there, unless the game has written there since.
    pub(super) fn retire<M: Watch>(&mut self, world: &mut World<'_, M>, slot: usize) -> Retired {
        let c = &self.colour[slot];
        if !c.drawn || c.synced == c.last_write {
            return Retired::Saved;
        }
        let image = c.image();
        let span = image.span();
        let at = format!("{}:0x{:08X} {}x{}", c.location, c.offset, c.w, c.h);
        if self.said.retired.say(64) {
            let idle = self.serial - c.last_use;
            eprintln!(
                "[rsx engine] retiring target {at} (idle {idle} binds; {} retired)",
                self.said.retired.0
            );
        }
        if span == 0 || world.be.readback.is_none() {
            return Retired::Stays;
        }
        let when_asked = world.mem.watches_when_asked();
        // Every write counts there, the engine's own too: which it was is not kept.
        let since = if when_asked {
            c.armed
        } else {
            Some(c.ww_epoch)
        };
        let written = match (world.mem.epoch(), since) {
            // In main memory the title reuses such ranges for other data, SPU code among it, and
            // pixels written over that hung the game. Video memory only ever holds graphics.
            (None, _) if c.location == MAIN => return Retired::Stays,
            (None, _) if !when_asked => false,
            (_, None) => true,
            (_, Some(epoch)) => coherence::pieces(c.location, c.offset, span).any(|(at, n)| {
                world.mem.ptr(c.location, at, n).is_none_or(|p| {
                    if when_asked {
                        world.mem.touched_since(p, n, epoch)
                    } else {
                        world.mem.game_touched_since(p, n, epoch)
                    }
                })
            }),
        };
        if written {
            if self.said.not_stored.say(16) {
                eprintln!(
                    "[rsx engine] retired target {at} not written back: its memory was written since, or could not be watched ({} so far)",
                    self.said.not_stored.0
                );
            }
            return Retired::Saved;
        }
        let px = &mut self.pixels;
        if !coherence::store(world.be, world.mem, &image, world.argb_as_rgba, px) {
            return Retired::Stays;
        }
        if self.said.stored.say(16) {
            eprintln!(
                "[rsx engine] retired target {at} written back to guest memory ({} so far)",
                self.said.stored.0
            );
        }
        Retired::Saved
    }

    /// Whether [`Self::retire`] can save its pixels.
    fn writes_back<M: Watch>(world: &World<'_, M>, c: &Colour) -> bool {
        (world.mem.epoch().is_some() || c.location != MAIN)
            && world.be.readback.is_some()
            && c.image().span() != 0
    }

    pub(super) fn loss<M: Watch>(&mut self, world: &mut World<'_, M>, slot: usize) -> Loss {
        let c = self.colour[slot];
        let back = Self::writes_back(world, &c);
        let over = if world.mem.epoch().is_some() || back {
            self.drawn_over(c.location, c.offset, c.span(), c.last_write)
        } else {
            // The GPU has the only copy, which something drawn over a part of it does not replace.
            self.covered(&c)
        };
        if !c.drawn || over || self.colour_stale(world, slot) {
            Loss::Nothing
        } else if back {
            Loss::WriteBack
        } else {
            Loss::Pixels
        }
    }

    /// What was written after `last_write` at this location: where it starts, and its bytes. Never
    /// the image that `last_write` is of.
    fn newer(&self, location: u32, last_write: u64) -> impl Iterator<Item = (u32, u64)> + '_ {
        let colour = self
            .colour
            .iter()
            .filter(move |c| c.location == location && c.last_write > last_write)
            .map(|c| (c.offset, c.span()));
        let depth = self
            .depth
            .iter()
            .filter(move |z| z.location == location && z.last_write > last_write)
            .map(|z| (z.offset, z.span()));
        colour.chain(depth)
    }

    /// Whether anything was drawn over a part of these bytes since. On the RSX they hold that now,
    /// so no read of the older image can be right again.
    pub(super) fn drawn_over(
        &self,
        location: u32,
        offset: u32,
        span: u64,
        last_write: u64,
    ) -> bool {
        self.newer(location, last_write)
            .any(|(at, n)| overlap(offset, span, at, n))
    }

    /// Whether what was drawn since covers every byte of it.
    fn covered(&self, c: &Colour) -> bool {
        let mut over: Vec<_> = self.newer(c.location, c.last_write).collect();
        over.sort_unstable();
        let mut to = u64::from(c.offset);
        for (at, n) in over {
            if u64::from(at) > to {
                break;
            }
            to = to.max(u64::from(at) + n);
        }
        to >= u64::from(c.offset) + c.span()
    }

    /// The target a full list gives up, whose pixels are safe: of the oldest one that loses
    /// nothing, else one that guest memory has now, else the same of all.
    fn colour_victim<M: Watch>(&mut self, world: &mut World<'_, M>) -> Option<usize> {
        let first = oldest(
            self.colour.iter().map(|c| c.last_use),
            self.frame_began,
            self.shown,
        );
        if let Some(slot) = self.first_to_go(world, &first) {
            return Some(slot);
        }
        let rest: Vec<usize> = (0..self.colour.len())
            .filter(|i| {
                Some(*i) != self.shown
                    && self.colour[*i].last_use <= self.frame_began
                    && !first.contains(i)
            })
            .collect();
        self.first_to_go(world, &rest)
    }

    fn first_to_go<M: Watch>(
        &mut self,
        world: &mut World<'_, M>,
        slots: &[usize],
    ) -> Option<usize> {
        let mut order: Vec<_> = slots
            .iter()
            .map(|&i| (self.loss(world, i), self.colour[i].last_use, i))
            .collect();
        order.sort_unstable();
        order
            .into_iter()
            .find(|&(loss, _, i)| loss == Loss::Nothing || self.retire(world, i) == Retired::Saved)
            .map(|(.., i)| i)
    }

    /// The multisampling setting changed: the targets of two samples a pixel go. A reader asks for
    /// the scene by its size in samples, and would keep getting the last frame drawn with it on.
    /// The one last shown stays.
    pub fn drop_two_sample<M>(&mut self, world: &World<'_, M>) {
        let mut i = 0;
        let gone: Vec<bool> = self
            .colour
            .iter()
            .map(|c| {
                let gone = c.grid == TWO_SAMPLES && Some(i) != self.shown;
                i += 1;
                gone
            })
            .collect();
        self.let_colour_go(world, &gone);
    }

    /// Takes the marked targets off the list. The others keep their order, the shown one its mark.
    pub(super) fn let_colour_go<M>(&mut self, world: &World<'_, M>, gone: &[bool]) {
        let n = gone.iter().filter(|&&g| g).count();
        if n == 0 {
            return;
        }
        self.shown = self
            .shown
            .filter(|&s| s < gone.len() && !gone[s])
            .map(|s| s - gone[..s].iter().filter(|&&g| g).count());
        let mut marks = gone.iter();
        self.colour.retain(|c| {
            let gone = marks.next().is_some_and(|&g| g);
            if gone {
                release_colour(world.be, c.handle);
            }
            !gone
        });
        self.evicted.colour += n as u64;
        self.moved();
    }

    /// This target is shown.
    pub fn show(&mut self, slot: usize) {
        self.touch_colour(slot);
        self.shown = Some(slot);
    }

    /// The target last shown.
    #[must_use]
    pub const fn shown(&self) -> Option<usize> {
        self.shown
    }
}

/// Watches a target's memory from its first write on. None when a part cannot be.
fn arm<M: Watch>(mem: &mut M, c: &Colour) -> Option<u32> {
    let image = c.image();
    let span = image.span();
    if span == 0 || mem.epoch().is_none() {
        return None;
    }
    for (at, n) in coherence::pieces(c.location, c.offset, span) {
        let p = mem.ptr(c.location, at, n)?;
        // Asking arms the pages. What it answers is about the past.
        mem.touched_since(p, n, 0);
    }
    // After asking: no page was armed in a later epoch than this.
    mem.epoch()
}
