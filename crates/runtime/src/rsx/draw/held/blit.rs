//! 2D copies that the GPU makes, between images it has.

use super::colour::ONE_SAMPLE;
use super::{Held, MAX_SIDE, Watch, World, make_colour, release_colour};
use crate::rsx::draw::coherence::BE_RGBA8;

/// One end of a copy.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Side {
    pub location: u32,
    pub offset: u32,
    /// Bytes a row, 0 when the caller does not say.
    pub pitch: u32,
    /// In pixels of 32 bits.
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl Side {
    fn end(&self) -> Option<[u32; 2]> {
        Some([self.x.checked_add(self.w)?, self.y.checked_add(self.h)?])
            .filter(|end| end.iter().all(|&side| side <= MAX_SIDE))
    }

    /// A copy out of a two-sample surface names its samples, two a pixel along a row, and with the
    /// MSAA setting off that surface is drawn at one: Quest for Booty's scene is 960x704 here and
    /// 1920x704 to the copy that shrinks it. Only a rectangle past the right edge of an image `w`
    /// wide is taken for one: as it is, it would be refused.
    pub(super) const fn in_pixels(mut self, w: u32) -> Self {
        let end = self.x as u64 + self.w as u64;
        let wide = end > w as u64 && end <= 2 * w as u64;
        if wide && (self.pitch == 0 || self.pitch as u64 >= 8 * w as u64) {
            self.x /= 2;
            self.w = end.div_ceil(2) as u32 - self.x;
        }
        self
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Copy {
    pub from: Side,
    pub to: Side,
}

/// A side of a copy's target: with a power of two it settles after a size or two.
fn grown(side: u32) -> u32 {
    side.next_power_of_two().max(16)
}

impl Held {
    /// Makes the copy on the GPU where that has the newest pixels. False when it has not, or could
    /// not: guest memory's are to be copied.
    pub fn blit<M: Watch>(&mut self, world: &mut World<'_, M>, copy: Copy) -> bool {
        if world.be.blit.is_none() || copy.to.end().is_none() || copy.from.end().is_none() {
            return false;
        }
        let [location, offset] = [copy.from.location, copy.from.offset];
        // The last write to an address wins, whichever image it went to.
        let drawn = self.last_drawn(location, offset);
        let depth = self.depth_at(location, offset).find(|&i| {
            let z = &self.depth[i];
            z.written && z.last_write > drawn
        });
        match depth {
            Some(slot) => self.blit_depth(world, slot, &copy),
            None => self.blit_colour(world, copy),
        }
    }

    /// A depth buffer copied as 32-bit pixels is a copy of its depth: the bytes are the same.
    fn blit_depth<M: Watch>(
        &mut self,
        world: &mut World<'_, M>,
        from: usize,
        Copy { from: s, to: d }: &Copy,
    ) -> bool {
        if self.depth_stale(world, from) {
            return false;
        }
        let source = self.depth[from].handle;
        // The source must outlive the other's making.
        self.touch_depth(from);
        let Some(end) = d.end() else { return false };
        let pixel = self.depth[from].pixel;
        let Some(to) = self.depth_for(world, [d.location, d.offset], end, end, pixel) else {
            return false;
        };
        // Where no larger one could be made, the one there may be too small.
        let small = end[0] > self.depth[to].w || end[1] > self.depth[to].h;
        if to == from || small || self.depth[from].handle != source {
            return false;
        }
        let s = s.in_pixels(self.depth[from].w);
        if !gpu_copy(world, source, &s, self.depth[to].handle, d) {
            return false;
        }
        self.wrote_depth(world, to, d.pitch);
        true
    }

    fn blit_colour<M: Watch>(&mut self, world: &mut World<'_, M>, copy: Copy) -> bool {
        let Copy { from: mut s, to: d } = copy;
        let Some(from) = self.source(&mut s) else {
            return false;
        };
        let c = self.colour[from];
        if c.format == BE_RGBA8 {
            s = s.in_pixels(c.w);
        }
        let at = format!("{}:0x{:08X} rows {}+{}", c.location, c.offset, s.y, s.h);
        // Grown to a power of two, a copy's target claims rows that only guest memory has.
        if c.copied != 0 && s.y + s.h > c.copied {
            if self.said.copy_past.say(16) {
                eprintln!(
                    "[rsx engine] blit out of copy target {at}, past the {} it holds -- copied from memory ({} so far)",
                    c.copied, self.said.copy_past.0
                );
            }
            return false;
        }
        if c.image().rows_written(world.mem, s.y, s.h) {
            if self.said.copy_stale.say(16) {
                eprintln!(
                    "[rsx engine] blit out of target {at}: the game has written them since the GPU did -- copied from memory ({} so far)",
                    self.said.copy_stale.0
                );
            }
            return false;
        }
        self.touch_colour(from);
        let Some(to) = self.destination(world, from, &d) else {
            return false;
        };
        if to == from || self.colour[from].handle != c.handle {
            return false;
        }
        if !gpu_copy(world, c.handle, &s, self.colour[to].handle, &d) {
            return false;
        }
        self.wrote_colour(world, &[to], true);
        let t = &mut self.colour[to];
        if t.rsx_format == 0 {
            t.copied = t.copied.max(d.y + d.h);
        }
        true
    }

    /// The target the copy reads: the newest at its address, or one the address is inside of. Then
    /// `s` is moved to where that is in it, and cut at its edges.
    fn source(&self, s: &mut Side) -> Option<usize> {
        // Another pitch is another image: what lies there says nothing about these bytes.
        let here = self.find(s.location, s.offset, None).filter(|&i| {
            let c = &self.colour[i];
            s.pitch == 0 || c.pitch == 0 || c.pitch == s.pitch
        });
        if here.is_some() {
            return here;
        }
        if s.pitch == 0 {
            return None;
        }
        let (_, i, x, y) = self
            .colour
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let pitch = if c.pitch == 0 { c.w * 4 } else { c.pitch };
                let at = s.offset.checked_sub(c.offset)?;
                let (x, y) = (at % s.pitch / 4, at / s.pitch);
                let rows = if c.copied == 0 { c.h } else { c.copied };
                (c.location == s.location
                    && c.format == BE_RGBA8
                    && c.drawn
                    && pitch == s.pitch
                    && x < c.w
                    && y < rows)
                    .then_some((c.last_write, i, x, y))
            })
            .max()?;
        let c = &self.colour[i];
        s.x += x;
        s.y += y;
        s.w = s.w.min(c.w.checked_sub(s.x)?);
        s.h = s.h.min(c.h.checked_sub(s.y)?);
        s.offset = c.offset;
        (s.w != 0 && s.h != 0).then_some(i)
    }

    /// The target the copy writes. Memory that no target covers becomes one: only the GPU has the
    /// source's pixels, and a texture read there then finds them.
    fn destination<M: Watch>(
        &mut self,
        world: &mut World<'_, M>,
        from: usize,
        d: &Side,
    ) -> Option<usize> {
        let [w, h] = d.end()?;
        if let Some(i) = self.find(d.location, d.offset, None) {
            let c = &self.colour[i];
            let small = w > c.w || h > c.h;
            if !small {
                return Some(i);
            }
            if c.rsx_format == 0 {
                return self.grow(world, i, [w, h]);
            }
            // A target drawn there that the copy doesn't fit in is what the memory held before:
            // the copy is another image.
        }
        let c = &self.colour[from];
        if !c.drawn || c.format != BE_RGBA8 || d.w == 0 || d.h == 0 {
            return None;
        }
        // The whole row, as a reader will declare it.
        let row = Some(d.pitch / 4)
            .filter(|&row| row <= MAX_SIDE)
            .unwrap_or(0);
        let size = [grown(w.max(row)), grown(h)];
        let at = [d.location, d.offset];
        let slot = self.colour_for(world, at, size, BE_RGBA8, ONE_SAMPLE)?;
        // Its format stays unknown: it is never written back.
        self.colour[slot].pitch = d.pitch;
        if self.said.copy_made.say(8) {
            eprintln!(
                "[rsx engine] copy target {}:0x{:08X} {}x{} made for a blit",
                d.location, d.offset, size[0], size[1]
            );
        }
        Some(slot)
    }

    /// A copy's target takes a larger image in its own slot, with what it held. A target for each
    /// size, one per particle, filled the list within minutes.
    fn grow<M: Watch>(
        &mut self,
        world: &World<'_, M>,
        slot: usize,
        [w, h]: [u32; 2],
    ) -> Option<usize> {
        let old = self.colour[slot];
        let size = [grown(w.max(old.w)), grown(h.max(old.h))];
        let handle = make_colour(world.be, old.format, size[0], size[1], None)?;
        let held = Side {
            w: old.w,
            h: old.copied.min(old.h),
            ..Side::default()
        };
        let kept = held.h != 0 && gpu_copy(world, old.handle, &held, handle, &held);
        release_colour(world.be, old.handle);
        let c = &mut self.colour[slot];
        c.handle = handle;
        [c.w, c.h] = size;
        if !kept {
            // Nothing is in it.
            c.drawn = false;
            c.copied = 0;
            c.last_write = 0;
        }
        self.rebind();
        if self.said.copy_grown.say(8) {
            eprintln!(
                "[rsx engine] copy target {}:0x{:08X} grown to {}x{}",
                old.location, old.offset, size[0], size[1]
            );
        }
        Some(slot)
    }
}

fn gpu_copy<M>(world: &World<'_, M>, from: u32, s: &Side, to: u32, d: &Side) -> bool {
    world.be.blit.is_some_and(|blit| {
        // SAFETY: the live backend's function with its own `user`, and handles it gave.
        unsafe {
            blit(
                world.be.user,
                from,
                s.x,
                s.y,
                s.w,
                s.h,
                to,
                d.x,
                d.y,
                d.w,
                d.h,
            ) != 0
        }
    })
}
