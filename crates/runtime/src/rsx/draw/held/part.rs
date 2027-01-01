//! A texture that starts inside a colour target.
//!
//! A title may name the rows of a target it wants by their own address. Quest for Booty draws its
//! scene from row 8 of a buffer on, and its bloom reads the buffer from there. No target starts at
//! that address, and guest memory does not have what the GPU drew: the glow was black.
//!
//! The rows are copied into an image of their own, which is made again once the target is newer.
//! It is not a target: nothing else finds it.

use super::colour::ONE_SAMPLE;
use super::{Held, Watch, World, make_colour, release_colour};
use crate::rsx::be_proxy::backend::Enum;
use crate::rsx::draw::coherence::SWIZZLED;

/// More of them than a title reads in a frame.
const MOST: usize = 8;

/// The texture asked for: linear, `pixel` bytes a texel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Within {
    pub location: u32,
    pub offset: u32,
    pub pitch: u32,
    pub size: [u32; 2],
    pub pixel: u32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Part {
    of: Within,
    format: Enum,
    handle: u32,
    /// The target's image and its last write when this was copied.
    from: (u32, u64),
    last_use: u64,
}

impl Part {
    pub(super) const fn handle(&self) -> u32 {
        self.handle
    }
}

impl Held {
    /// The image of a texture inside a target that was drawn into, and that target's slot. None
    /// when a target starts at its address, or the game has written those rows since.
    pub fn part<M: Watch>(&mut self, world: &mut World<'_, M>, t: Within) -> Option<(u32, usize)> {
        let [w, h] = t.size;
        let blit = world.be.blit?;
        if t.pitch == 0 || w == 0 || h == 0 || self.last_written(t.location, t.offset).is_some() {
            return None;
        }
        let (_, slot, x, y) = self
            .colour
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let at = t.offset.checked_sub(c.offset)?;
                let (x, y) = (at % t.pitch, at / t.pitch);
                (c.drawn
                    && c.last_write != 0
                    && c.location == t.location
                    && c.pitch == t.pitch
                    && c.raster != SWIZZLED
                    && c.grid == ONE_SAMPLE
                    && c.pixel() == t.pixel
                    && x.is_multiple_of(t.pixel)
                    && u64::from(x / t.pixel) + u64::from(w) <= u64::from(c.w)
                    && u64::from(y) + u64::from(h) <= u64::from(c.rows()))
                .then_some((c.last_write, i, x / t.pixel, y))
            })
            .max()?;
        let c = self.colour[slot];
        if c.image().rows_written(world.mem, y, h) {
            return None;
        }
        self.touch_colour(slot);
        let now = self.next();
        let from = (c.handle, c.last_write);
        let known = |p: &Part| (p.of, p.format) == (t, c.format);
        let i = if let Some(i) = self.parts.iter().position(known) {
            i
        } else {
            let handle = make_colour(world.be, c.format, w, h, None)?;
            if self.parts.len() >= MOST
                && let Some(i) = (0..MOST).min_by_key(|&i| self.parts[i].last_use)
            {
                release_colour(world.be, self.parts.swap_remove(i).handle);
            }
            if self.said.part.say(8) {
                eprintln!(
                    "[rsx engine] texture {}:0x{:08X} {w}x{h} is in target 0x{:08X} ({}x{}) from \
                     {x},{y}: copied",
                    t.location, t.offset, c.offset, c.w, c.h
                );
            }
            self.parts.push(Part {
                of: t,
                format: c.format,
                handle,
                from: (0, 0),
                last_use: 0,
            });
            self.parts.len() - 1
        };
        let part = &mut self.parts[i];
        part.last_use = now;
        if part.from != from {
            // SAFETY: the live backend's function with its own `user`, and handles it gave; both
            // rectangles are in their images.
            let copied =
                unsafe { blit(world.be.user, c.handle, x, y, w, h, part.handle, 0, 0, w, h) };
            if copied == 0 {
                part.from = (0, 0);
                return None;
            }
            part.from = from;
        }
        Some((part.handle, slot))
    }

    /// Lets the parts go that nothing has read since `idle`.
    pub(super) fn trim_parts<M>(&mut self, world: &World<'_, M>, idle: u64) {
        self.parts.retain(|p| {
            let stays = p.last_use > idle;
            if !stays {
                release_colour(world.be, p.handle);
            }
            stays
        });
    }
}
