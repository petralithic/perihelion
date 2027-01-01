//! What a texture replacement may be (`rsx_draw_engine_set_texture_replace2`): its formats, and where
//! each mip level of it sits. [`super::draw::textures`] asks the game for them and uploads them.
//!
//! A pack hands over a whole image: a format the backend may or may not have (RGBA8, BC1, BC2, BC3,
//! BC4, BC5, BC7, ASTC 4x4), its size and every mip level back to back.

/// `rsx_be_format` values (`rsx_draw_engine.h`) this module lays out.
pub const FMT_R8G8B8A8: u32 = 3;
pub const FMT_BC1: u32 = 4;
pub const FMT_BC2: u32 = 5;
pub const FMT_BC3: u32 = 6;
pub const FMT_BC5: u32 = 13;
pub const FMT_BC7: u32 = 14;
pub const FMT_ASTC_4X4: u32 = 15;
/// One channel, 8 bytes a block: a material map with a single channel used (roughness).
pub const FMT_BC4: u32 = 16;

/// Bytes per 4x4 block, or `None` for an uncompressed format (RGBA8 is the only one a
/// replacement uses).
#[must_use]
pub const fn block_bytes(fmt: u32) -> Option<u32> {
    match fmt {
        FMT_BC1 | FMT_BC4 => Some(8),
        FMT_BC2 | FMT_BC3 | FMT_BC5 | FMT_BC7 | FMT_ASTC_4X4 => Some(16),
        _ => None,
    }
}

/// One mip level's layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Level {
    pub w: u32,
    pub h: u32,
    /// Bytes per row of texels, or per row of 4x4 blocks.
    pub row_bytes: u32,
    /// Rows of texels, or of blocks.
    pub rows: u32,
    /// Where the level starts in the image's bytes.
    pub offset: u64,
}

/// How many levels a `w` x `h` image has down to 1x1 (0 for an empty one).
#[must_use]
pub const fn full_chain(w: u32, h: u32) -> u32 {
    if w == 0 || h == 0 {
        0
    } else {
        let m = if w > h { w } else { h };
        m.ilog2() + 1
    }
}

/// Level `level` of a `w` x `h` image in `fmt`, or `None` for a format a replacement can't have,
/// a level past the image's chain (Vulkan and Metal refuse more levels than that) or a row too
/// long to count in 32 bits.
#[must_use]
pub fn level(fmt: u32, w: u32, h: u32, level: u32) -> Option<Level> {
    if level >= full_chain(w, h) {
        return None;
    }
    let dims = |l: u32| ((w >> l).max(1), (h >> l).max(1));
    let size = |lw: u32, lh: u32| -> Option<(u32, u32)> {
        match block_bytes(fmt) {
            Some(b) => Some((lw.div_ceil(4).checked_mul(b)?, lh.div_ceil(4))),
            None if fmt == FMT_R8G8B8A8 => Some((lw.checked_mul(4)?, lh)),
            None => None,
        }
    };
    let mut offset = 0u64;
    for l in 0..level {
        let (lw, lh) = dims(l);
        let (rb, rows) = size(lw, lh)?;
        offset = offset.checked_add(u64::from(rb) * u64::from(rows))?;
    }
    let (lw, lh) = dims(level);
    let (row_bytes, rows) = size(lw, lh)?;
    Some(Level {
        w: lw,
        h: lh,
        row_bytes,
        rows,
        offset,
    })
}

/// `int rsx_texrep_level(u32 fmt, u32 w, u32 h, u32 level, rsx_texrep_level_t* out)`: 1 with
/// `out` filled, 0 for a format a replacement can't have.
///
/// # Safety
/// `out` is null or points at a writable `Level`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_texrep_level(
    fmt: u32,
    w: u32,
    h: u32,
    l: u32,
    out: *mut Level,
) -> i32 {
    match (level(fmt, w, h, l), out.is_null()) {
        (Some(v), false) => {
            // SAFETY: the caller passes a writable Level.
            unsafe { *out = v };
            1
        }
        _ => 0,
    }
}

/// How many replaced images there may be: `RSX_TEX_REPLACE_MAX`, 0 for no limit.
pub(crate) fn cap_from(v: Option<&str>) -> usize {
    match v.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => 16_384,
    }
}

/// Material maps a replacement carries, by slot: [`MAP_NORMAL`], [`MAP_ROUGH`], [`MAP_EMISSIVE`].
/// 0 is no map.
pub type Maps = [u32; 3];
/// Tangent-space normal map: X and Y in R and G (BC5, or RGBA8), Z rebuilt.
pub const MAP_NORMAL: usize = 0;
/// Roughness in R, metal in G.
pub const MAP_ROUGH: usize = 1;
/// Emitted light, linear RGB.
pub const MAP_EMISSIVE: usize = 2;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgba_levels_halve_and_follow_each_other() {
        let l0 = level(FMT_R8G8B8A8, 8, 4, 0).unwrap();
        assert_eq!(
            (l0.w, l0.h, l0.row_bytes, l0.rows, l0.offset),
            (8, 4, 32, 4, 0)
        );
        let l1 = level(FMT_R8G8B8A8, 8, 4, 1).unwrap();
        assert_eq!((l1.w, l1.h, l1.offset), (4, 2, 128));
        let l3 = level(FMT_R8G8B8A8, 8, 4, 3).unwrap();
        assert_eq!((l3.w, l3.h, l3.offset), (1, 1, 128 + 32 + 8));
    }

    #[test]
    fn block_levels_round_up_to_whole_blocks() {
        // BC7 8x4: 2 blocks, then 4x2, 2x1 and 1x1 one block each.
        let offsets: Vec<u64> = (0..4)
            .map(|l| level(FMT_BC7, 8, 4, l).unwrap().offset)
            .collect();
        assert_eq!(offsets, [0, 32, 48, 64]);
        let l2 = level(FMT_BC1, 8, 4, 2).unwrap();
        assert_eq!((l2.w, l2.h, l2.row_bytes, l2.rows), (2, 1, 8, 1));
        assert_eq!(level(FMT_ASTC_4X4, 16, 16, 0).unwrap().row_bytes, 64);
        assert_eq!(level(FMT_BC4, 8, 8, 0).unwrap().row_bytes, 16);
        assert_eq!(level(FMT_BC4, 8, 8, 1).unwrap().offset, 32);
    }

    #[test]
    fn formats_a_replacement_cannot_have_are_refused() {
        assert!(level(1, 4, 4, 0).is_none());
        assert!(level(FMT_BC7, 0, 4, 0).is_none());
    }

    #[test]
    fn levels_past_the_chain_and_overflowing_rows_are_refused() {
        assert_eq!(full_chain(2048, 1024), 12);
        assert!(level(FMT_BC7, 2048, 1024, 11).is_some());
        assert!(level(FMT_BC7, 2048, 1024, 12).is_none());
        assert!(level(FMT_R8G8B8A8, 4, 4, 40).is_none());
        assert!(
            level(FMT_R8G8B8A8, u32::MAX, 1, 0).is_none(),
            "w * 4 overflows"
        );
        assert!(
            level(FMT_BC7, u32::MAX, 4, 0).is_none(),
            "blocks * 16 overflow"
        );
    }
}
