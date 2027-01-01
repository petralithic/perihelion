//! What a unit's registers name.

use std::hash::{Hash, Hasher};

use crate::rsx::dispatch::ffi::{Texture, VertexTexture};
use crate::rsx::draw::geometry::streams::Range;
use crate::rsx::draw::texels::{self, Extent};
use crate::rsx::texmask;
use crate::rsx::texture::layout::{Level, MAX_LEVELS, mip_chain};

/// The crossbar that changes nothing: a vertex unit has none of its own.
pub const IDENTITY: u16 = 0xAAE4;

/// What makes two textures the same image. The number of levels and of slices are part of it: units
/// that name the same bytes with other ones sample other images.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Id {
    pub location: u32,
    pub offset: u32,
    /// The format byte.
    pub format: u32,
    pub w: u32,
    /// Of all slices together when they are stacked.
    pub h: u32,
    pub pitch: u32,
    /// The crossbar, `SET_TEXTURE_CONTROL1`'s low half.
    pub remap: u16,
    /// Every channel is read signed, so the image holds them as offset binary: filtered as they
    /// are, two values on either side of zero would meet at -1.
    pub signed: bool,
    pub extent: Extent,
    /// The levels there are, at least 1.
    pub levels: u32,
}

/// Everything in five words: units are looked up many times a draw.
impl Hash for Id {
    fn hash<H: Hasher>(&self, h: &mut H) {
        let two = |a: u32, b: u32| u64::from(a) << 32 | u64::from(b);
        h.write_u64(two(self.location, self.offset));
        h.write_u64(two(self.w, self.h));
        h.write_u64(two(self.pitch, self.levels));
        h.write_u64(two(
            self.format,
            u32::from(self.signed) << 16 | u32::from(self.remap),
        ));
        h.write_u64(match self.extent {
            Extent::Flat => 0,
            Extent::Cube => 1,
            Extent::Volume(depth) => two(2, depth),
        });
    }
}

impl Id {
    #[must_use]
    pub fn chain(&self) -> ([Level; MAX_LEVELS], usize) {
        let mut chain = [Level::default(); MAX_LEVELS];
        let n = mip_chain(
            self.format,
            self.w,
            self.h,
            self.levels,
            self.pitch,
            &mut chain,
        );
        (chain, n as usize)
    }

    /// Its guest bytes as the RSX sees them, every level, face and slice.
    #[must_use]
    pub fn range(&self) -> Range {
        Range {
            location: self.location,
            offset: self.offset,
            len: texels::span(
                self.format,
                self.w,
                self.h,
                self.levels,
                self.pitch,
                self.extent,
            ),
        }
    }
}

/// How many levels [`Id::chain`] finds, without the chain: every lookup asks. Neither side is 0.
const fn level_count(w: u32, h: u32, levels: u32) -> u32 {
    let longest = if w > h { w } else { h };
    let halvings = longest.ilog2() + 1;
    let asked = if levels == 0 { 1 } else { levels };
    let most = MAX_LEVELS as u32;
    let kept = if asked < most { asked } else { most };
    if kept < halvings { kept } else { halvings }
}

/// A texture to look up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ask {
    pub id: Id,
    /// The level count as the registers have it, which a texture pack is told.
    pub levels: u32,
}

impl Ask {
    /// None for a size no image has.
    fn new(mut id: Id, stacked: bool) -> Option<Self> {
        if !texmask::size_ok(id.w, id.h, stacked) {
            return None;
        }
        let levels = id.levels;
        id.levels = level_count(id.w, id.h, id.levels);
        Some(Self { id, levels })
    }

    /// Of a fragment program's unit. With `dynamic` texture modes the program can pick slices out
    /// of a linear volume stacked into one image, and decode signed channels. Without `volumes` in
    /// the backend any other volume is its first slice.
    #[must_use]
    pub fn fragment(t: &Texture, dynamic: bool, volumes: bool) -> Option<Self> {
        let cube = t.cubemap != 0;
        let stacked = texmask::stackable(
            t.dimension,
            t.depth,
            t.format,
            cube,
            t.width,
            t.height,
            dynamic,
        );
        let extent = if cube {
            Extent::Cube
        } else if volumes && !stacked && t.dimension == 3 && t.depth > 1 {
            Extent::Volume(t.depth)
        } else {
            Extent::Flat
        };
        let plain_bytes = matches!(t.format & 0x9F, 0x85 | 0x8B);
        let id = Id {
            location: t.location,
            offset: t.offset,
            format: t.format,
            w: t.width,
            h: if stacked {
                t.height * t.depth
            } else {
                t.height
            },
            pitch: t.pitch,
            remap: t.remap as u16,
            signed: dynamic && !cube && plain_bytes && t.filter >> 28 == 0xF,
            extent,
            levels: if stacked { 1 } else { t.mipmaps },
        };
        Self::new(id, stacked)
    }

    /// Of a vertex program's unit.
    #[must_use]
    pub fn vertex(t: &VertexTexture) -> Option<Self> {
        let id = Id {
            location: t.location,
            offset: t.offset,
            format: t.format,
            w: t.width,
            h: t.height,
            pitch: t.pitch,
            remap: IDENTITY,
            signed: false,
            extent: Extent::Flat,
            levels: t.mipmaps,
        };
        Self::new(id, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_level_count_is_that_of_the_chain() {
        let sides = [
            1, 2, 3, 4, 5, 7, 8, 9, 127, 128, 129, 1023, 1024, 2047, 4095, 4096,
        ];
        for (w, h) in sides.into_iter().flat_map(|w| sides.map(|h| (w, h))) {
            for levels in (0..=20).chain([0xFFFF, u32::MAX]) {
                let mut chain = [Level::default(); MAX_LEVELS];
                let n = mip_chain(0x85, w, h, levels, 0, &mut chain);
                assert_eq!(level_count(w, h, levels), n, "{w}x{h}, {levels} asked");
            }
        }
    }
}
