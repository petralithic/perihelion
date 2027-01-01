//! A texture's bytes in guest memory: how many there are, and each slice of each level as the
//! host takes it.
//!
//! A volume's level holds its slices in one of three ways. A swizzled one is a single Morton
//! block. A block-compressed one whose sides are powers of two is in NVIDIA's VTC layout. Any
//! other is slice after slice. A 2D image or a cube's face is a level of one slice, which all
//! three agree on.

use crate::rsx::texture::decode::{Depth, decode_slice};
use crate::rsx::texture::layout::{
    Layout, Level, MAX_LEVELS, cube_face_stride, log2_ceil, mip_chain,
};

/// What a texture is besides its width and height.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Extent {
    Flat,
    Cube,
    /// This many slices at the first level, half as many at each next.
    Volume(u32),
}

/// The slices a level of `depth` takes room for. A Morton block has a power of two each way.
const fn stored_slices(tl: &Layout, depth: u32) -> u32 {
    if tl.swizzled != 0 {
        1 << log2_ceil(depth)
    } else {
        depth
    }
}

/// The guest bytes of one level of `depth` slices.
#[must_use]
pub const fn level_bytes(level: &Level, depth: u32) -> u64 {
    let tl = &level.tl;
    (tl.row_bytes as u64 * tl.rows as u64).saturating_mul(stored_slices(tl, depth) as u64)
}

/// The guest bytes of a whole texture, every level and face: what its content hash must cover,
/// or a title animating one face or one lower level keeps its stale upload. More than 4 GB is
/// `u32::MAX`, which no guest memory backs.
#[must_use]
pub fn span(format: u32, w: u32, h: u32, levels: u32, pitch: u32, extent: Extent) -> u32 {
    let mut chain = [Level::default(); MAX_LEVELS];
    let n = mip_chain(format, w, h, levels, pitch, &mut chain) as usize;
    let depth = if let Extent::Volume(d) = extent {
        d.max(1)
    } else {
        1
    };
    let bytes = chain[..n].iter().zip(0..).fold(0u64, |sum, (level, m)| {
        sum.saturating_add(level_bytes(level, (depth >> m).max(1)))
    });
    let bytes = match (extent, u32::try_from(bytes)) {
        // The faces are aligned, the last one too.
        (Extent::Cube, Ok(_)) => {
            u64::from(cube_face_stride(format, w, h, levels, pitch)).saturating_mul(6)
        }
        _ => bytes,
    };
    u32::try_from(bytes).unwrap_or(u32::MAX)
}

/// Slice `z` of a level of `depth`, from the level's [`level_bytes`] at `src`, into rows of
/// `dst_row_bytes` in the host's format. With `signed` each byte is stored as offset binary
/// (XOR 0x80), so that the sampler filters signed channels in their order.
///
/// # Panics
///
/// When `src` or `dst` is short, or `z` is not below `depth`.
pub fn slice(
    level: &Level,
    depth: u32,
    z: u32,
    src: &[u8],
    argb_as_rgba: bool,
    signed: bool,
    dst: &mut [u8],
) {
    assert!(z < depth);
    let tl = &level.tl;
    let face = tl.row_bytes as usize * tl.rows as usize;
    let dst = &mut dst[..tl.dst_row_bytes as usize * tl.rows as usize];
    if tl.compressed != 0 && level.w.is_power_of_two() && level.h.is_power_of_two() {
        match tl.block_bytes {
            8 => vtc_slice::<8>(depth, z, src, dst),
            _ => vtc_slice::<16>(depth, z, src, dst),
        }
    } else {
        let (src, at) = if tl.swizzled != 0 {
            let log2 = log2_ceil(depth);
            (src, Depth { z, log2 })
        } else {
            (&src[z as usize * face..][..face], Depth::default())
        };
        let pitch = tl.dst_row_bytes as usize;
        decode_slice(dst, pitch, src, level.w, level.h, tl, at, argb_as_rgba);
    }
    if signed {
        for b in dst {
            *b ^= 0x80;
        }
    }
}

/// Slice `z` of a block-compressed level in the VTC layout
/// (<https://registry.khronos.org/OpenGL/extensions/NV/NV_texture_compression_vtc.txt>), as
/// plain blocks.
///
/// Slices go in groups of four, and each 4x4x4 block is four 4x4 blocks in a row, one for each
/// layer; the `depth % 4` slices left over form a last group of thinner blocks. For full groups
/// that is the specification's `blockIndex`. For the last one its formula stores slice after
/// slice, which contradicts its prose, and the prose is followed.
fn vtc_slice<const B: usize>(depth: u32, z: u32, src: &[u8], dst: &mut [u8]) {
    let (first, layer) = (z & !3, (z & 3) as usize);
    let layers = (depth - first).min(4) as usize;
    let group = &src[first as usize * dst.len()..][..layers * dst.len()];
    let blocks = group.as_chunks::<B>().0;
    let column = blocks[layer..].iter().step_by(layers);
    for (d, s) in dst.as_chunks_mut::<B>().0.iter_mut().zip(column) {
        *d = *s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rsx::texture::layout::swizzle_offset_3d;

    const ARGB: u32 = 0x85;
    const B8: u32 = 0x81;
    const DXT1: u32 = 0x86;
    const DXT5: u32 = 0x88;
    const LINEAR: u32 = 0x20;

    fn level(format: u32, w: u32, h: u32) -> Level {
        let tl = Layout::new(format, w, h, 0);
        Level {
            w,
            h,
            offset: 0,
            tl,
        }
    }

    fn slices(level: &Level, depth: u32, src: &[u8], signed: bool) -> Vec<Vec<u8>> {
        assert_eq!(src.len() as u64, level_bytes(level, depth));
        let n = (level.tl.dst_row_bytes * level.tl.rows) as usize;
        (0..depth)
            .map(|z| {
                let mut dst = vec![0; n];
                slice(level, depth, z, src, false, signed, &mut dst);
                dst
            })
            .collect()
    }

    #[test]
    fn a_span_covers_every_level_face_and_slice() {
        assert_eq!(
            span(ARGB | LINEAR, 8, 4, 3, 64, Extent::Flat),
            64 * 4 + 4 * 2 * 4 + 2 * 4
        );
        assert_eq!(span(B8, 4, 4, 1, 0, Extent::Cube), 128 * 6);
        assert_eq!(span(B8, 4, 4, 3, 0, Extent::Volume(4)), 16 * 4 + 4 * 2 + 1);
        assert_eq!(span(B8, 0, 4, 1, 0, Extent::Volume(4)), 0);
    }

    /// The sum wrapped: the memory was checked for a few bytes and read for gigabytes.
    #[test]
    fn a_span_past_four_gigabytes_does_not_wrap() {
        let volume = Extent::Volume(4096);
        assert_eq!(span(0x9B | LINEAR, 4096, 4096, 1, 0, volume), u32::MAX);
        assert_eq!(
            span(0x9B | LINEAR, 512, 512, 1, 0, Extent::Volume(1024)),
            u32::MAX
        );
    }

    /// The old engine took three slices of a block of four, and read past them.
    #[test]
    fn a_swizzled_volume_takes_room_for_a_power_of_two_of_slices() {
        assert_eq!(span(B8, 4, 4, 1, 0, Extent::Volume(3)), 64);
        let l = level(B8, 4, 4);
        let src: Vec<u8> = (0..64).collect();
        for (z, s) in (0..).zip(slices(&l, 3, &src, false)) {
            assert_eq!(u32::from(s[0]), swizzle_offset_3d(0, 0, z, 2, 2, 2));
            assert_eq!(u32::from(s[15]), swizzle_offset_3d(3, 3, z, 2, 2, 2));
        }
    }

    #[test]
    fn linear_slices_follow_one_another() {
        let l = level(ARGB | LINEAR, 2, 1);
        let src: Vec<u8> = (0..24).collect();
        let s = slices(&l, 3, &src, false);
        // A,R,G,B to R,G,B,A.
        assert_eq!(s[1], [9, 10, 11, 8, 13, 14, 15, 12]);
        assert_eq!(s[2], [17, 18, 19, 16, 21, 22, 23, 20]);
    }

    /// Upstream 53d9ecdb: full groups interleave four layers, the last one what is left.
    #[test]
    fn vtc_groups_of_four_and_what_is_left() {
        for (format, block) in [(DXT1, 8), (DXT5, 16)] {
            let l = level(format, 8, 4);
            // Two blocks a slice, six slices: each block is filled with its place in memory.
            let src: Vec<u8> = (0..12u8).flat_map(|i| vec![i; block]).collect();
            let places: Vec<_> = slices(&l, 6, &src, false)
                .iter()
                .map(|s| (s[0], s[block]))
                .collect();
            assert_eq!(places, [(0, 4), (1, 5), (2, 6), (3, 7), (8, 10), (9, 11)]);
        }
        // Not a power of two wide: slice after slice.
        let l = level(DXT1, 12, 4);
        let src: Vec<u8> = (0..6u8).flat_map(|i| [i; 8]).collect();
        assert_eq!(slices(&l, 2, &src, false)[1][0], 3);
    }

    /// The program decodes such a unit as offset binary whether it is a volume or not, but the
    /// old engine stored a volume's bytes as they were.
    #[test]
    fn signed_volumes_are_stored_as_offset_binary() {
        let l = level(ARGB, 2, 2);
        let src: Vec<u8> = (0..32).collect();
        let (plain, signed) = (slices(&l, 2, &src, false), slices(&l, 2, &src, true));
        for (p, s) in plain.iter().flatten().zip(signed.iter().flatten()) {
            assert_eq!(p ^ 0x80, *s);
        }
    }
}
