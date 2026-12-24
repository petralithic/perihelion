//! What shape a guest texture is (`libs/video/rsx_texture_layout.h`, ported from
//! `rsx_texture_layout.c` 2026-12-21): its format class, row and face sizes, whether its texels
//! are Morton-ordered, where each mip level and cube face starts, and the per-lane gamma and
//! bias masks its sampler state asks for. RSX semantics, nothing about the host API, which only
//! needs the answers.
//!
//! Ported from ps3recomp (MIT, Copyright (c) 2026 Ned Heller / sp00nznet and contributors,
//! notice in `ps3recomp/LICENSE`).

use super::{REMAP_ZERO, component_remap_env};

/// Host-neutral class of the DECODED image (`rsx_texfmt`), which is not always what the guest
/// stored. Formats the host has a match for keep their bits, byte-swapped out of big-endian;
/// the packed 16-bit colour formats number their fields from the high bit of a big-endian
/// half-word, which no host format does, so they unpack to RGBA8.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexFmt {
    /// B8, and the fallback for anything unrecognised.
    R8 = 0,
    /// G8B8, HILO8, HILO_S8.
    R8G8,
    /// A8R8G8B8, D8R8G8B8, and the packed 16-bit ones.
    R8G8B8A8,
    /// DXT1.
    Bc1,
    /// DXT23.
    Bc2,
    /// DXT45.
    Bc3,
    /// X16 and DEPTH16.
    R16,
    /// Y16_X16.
    R16G16,
    /// Y16_X16_FLOAT.
    R16G16F,
    /// W16_Z16_Y16_X16_FLOAT.
    R16G16B16A16F,
    /// X32_FLOAT, and DEPTH24_D8 converted to it.
    R32F,
    /// W32_Z32_Y32_X32_FLOAT.
    R32G32B32A32F,
}

/// A texture's layout (`rsx_tex_layout`), shared with C as is. `fmt` is a [`TexFmt`] value,
/// kept as a plain integer so a layout C filled in can never hold an invalid enum.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub fmt: u32,
    /// SET_TEXTURE_FORMAT byte with LN/UN masked off.
    pub base_format: u32,
    /// Block-compressed: rows are rows of 4x4 blocks.
    pub compressed: i32,
    /// Texels are Morton-ordered, not row-major.
    pub swizzled: i32,
    /// Source bytes per texel; 0 when compressed.
    pub bytes_per_texel: u32,
    /// 0 when not compressed (8 for BC1, else 16).
    pub block_bytes: u32,
    /// Source row stride: one texel row, or block row.
    pub row_bytes: u32,
    /// Texel rows, or block rows.
    pub rows: u32,
    /// `row_bytes * rows`: one face, one mip level.
    pub face_bytes: u32,
    /// Decoded bytes per texel; 0 when compressed.
    pub dst_bytes_per_texel: u32,
    /// Decoded row, tightly packed.
    pub dst_row_bytes: u32,
}

/// 1x1 is 13 halvings below 4096, the largest texture the hardware takes
/// (`RSX_MAX_TEXTURE_LEVELS`).
pub const MAX_LEVELS: usize = 14;

/// One mip level (`rsx_tex_level`): its size, byte offset from the start of the face, and its
/// own layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Level {
    pub w: u32,
    pub h: u32,
    pub offset: u32,
    pub tl: Layout,
}

impl Layout {
    /// The decoded class; R8 for a value no layout here writes.
    #[must_use]
    pub const fn tex_fmt(&self) -> TexFmt {
        match self.fmt {
            1 => TexFmt::R8G8,
            2 => TexFmt::R8G8B8A8,
            3 => TexFmt::Bc1,
            4 => TexFmt::Bc2,
            5 => TexFmt::Bc3,
            6 => TexFmt::R16,
            7 => TexFmt::R16G16,
            8 => TexFmt::R16G16F,
            9 => TexFmt::R16G16B16A16F,
            10 => TexFmt::R32F,
            11 => TexFmt::R32G32B32A32F,
            _ => TexFmt::R8,
        }
    }

    /// Classify `rsx_fmt` (the NV4097 SET_TEXTURE_FORMAT byte) at `w` x `h`, with
    /// SET_TEXTURE_CONTROL3's row `pitch` (0 for none) (`rsx_texture_layout_pitched`).
    ///
    /// Swizzled when the LN bit (0x20) is clear, the format is not compressed and both sides
    /// are powers of two; the hardware swizzles only then. A linear image's rows are `pitch`
    /// apart when that is wider than a row; a swizzled or compressed one has no pitch, and a
    /// narrower pitch cannot describe the image.
    #[must_use]
    pub const fn new(rsx_fmt: u32, w: u32, h: u32, pitch: u32) -> Self {
        let base = rsx_fmt & 0x9F;
        // (class, source bytes, decoded bytes, block bytes)
        let (fmt, src_bpp, dst_bpp, block) = match base {
            // Four bytes, A,R,G,B. D8R8G8B8's alpha byte means nothing; the decode forces it.
            0x85 | 0x9E => (TexFmt::R8G8B8A8, 4, 4, 0),
            // Two 8-bit channels; HILO_S8's sign is not modelled (unorm, as before).
            // (0x8D is really a packed 4:2:2 format, not decoded as one yet.)
            0x8B..=0x8D | 0x98 | 0x99 => (TexFmt::R8G8, 2, 2, 0),
            // Packed 16-bit colour: two source bytes unpacked to four.
            0x82..=0x84 | 0x97 | 0x9D => (TexFmt::R8G8B8A8, 2, 4, 0),
            0x86 => (TexFmt::Bc1, 1, 1, 8),
            0x87 => (TexFmt::Bc2, 1, 1, 16),
            0x88 => (TexFmt::Bc3, 1, 1, 16),
            // Depth read as colour, one red channel. DEPTH24_D8 becomes a float (exact).
            0x90 | 0x9C => (TexFmt::R32F, 4, 4, 0),
            0x92 | 0x94 => (TexFmt::R16, 2, 2, 0),
            0x95 => (TexFmt::R16G16, 4, 4, 0),
            // Float render targets sampled back: bit for bit, component order swapped.
            0x9A => (TexFmt::R16G16B16A16F, 8, 8, 0),
            0x9B => (TexFmt::R32G32B32A32F, 16, 16, 0),
            0x9F => (TexFmt::R16G16F, 4, 4, 0),
            // R8, one byte per texel: the fallback.
            _ => (TexFmt::R8, 1, 1, 0),
        };
        let linear_flag = rsx_fmt & 0x20 != 0;
        let mut l = Self {
            fmt: fmt as u32,
            base_format: base,
            compressed: 0,
            swizzled: 0,
            bytes_per_texel: 0,
            block_bytes: block,
            row_bytes: 0,
            rows: 0,
            face_bytes: 0,
            dst_bytes_per_texel: 0,
            dst_row_bytes: 0,
        };
        if block != 0 {
            // Linear rows of 4x4 blocks, never swizzled.
            l.compressed = 1;
            l.row_bytes = w.div_ceil(4).wrapping_mul(block);
            l.rows = h.div_ceil(4);
            l.dst_row_bytes = l.row_bytes;
        } else {
            l.swizzled = (!linear_flag && w.is_power_of_two() && h.is_power_of_two()) as i32;
            l.bytes_per_texel = src_bpp;
            l.row_bytes = w.wrapping_mul(src_bpp);
            if pitch > l.row_bytes && linear_flag {
                l.row_bytes = pitch;
            }
            l.rows = h;
            l.dst_bytes_per_texel = dst_bpp;
            l.dst_row_bytes = w.wrapping_mul(dst_bpp);
        }
        l.face_bytes = l.row_bytes.wrapping_mul(l.rows);
        l
    }
}

/// The mip chain of a `w` x `h` `rsx_fmt` texture (`rsx_texture_mip_chain`): `levels`
/// (SET_TEXTURE_FORMAT's count, 0 read as 1) clamped to [`MAX_LEVELS`] and to the halvings down
/// to 1x1, packed one after another. `pitch` applies to level 0 only. Returns how many levels
/// `out` holds; 0 for an empty texture.
pub fn mip_chain(
    rsx_fmt: u32,
    w: u32,
    h: u32,
    levels: u32,
    pitch: u32,
    out: &mut [Level; MAX_LEVELS],
) -> u32 {
    if w == 0 || h == 0 {
        return 0;
    }
    let levels = levels.clamp(1, MAX_LEVELS as u32);
    let (mut mw, mut mh, mut off, mut n) = (w, h, 0u32, 0u32);
    while n < levels {
        let tl = Layout::new(rsx_fmt, mw, mh, if n == 0 { pitch } else { 0 });
        out[n as usize] = Level {
            w: mw,
            h: mh,
            offset: off,
            tl,
        };
        off = off.wrapping_add(tl.face_bytes);
        n += 1;
        if mw == 1 && mh == 1 {
            break;
        }
        mw = (mw >> 1).max(1);
        mh = (mh >> 1).max(1);
    }
    n
}

/// Bytes from one cube face to the next (`rsx_texture_cube_face_stride`): each face is its own
/// complete mip pyramid, aligned to 128 bytes. 0 for an empty texture.
#[must_use]
pub fn cube_face_stride(rsx_fmt: u32, w: u32, h: u32, levels: u32, pitch: u32) -> u32 {
    let mut lv = [Level::default(); MAX_LEVELS];
    let n = mip_chain(rsx_fmt, w, h, levels, pitch, &mut lv);
    if n == 0 {
        return 0;
    }
    let last = &lv[n as usize - 1];
    last.offset
        .wrapping_add(last.tl.face_bytes)
        .wrapping_add(127)
        & !127
}

/// `ceil(log2(v))`; 0 for `v <= 1`.
#[must_use]
pub const fn log2_ceil(v: u32) -> u32 {
    if v <= 1 {
        0
    } else {
        32 - (v - 1).leading_zeros()
    }
}

/// Texel offset of (x, y) in a swizzled image of 2^`log2w` by 2^`log2h` texels
/// (`rsx_swizzle_offset`): the low bits of x and y interleave, x first, then whichever axis
/// still has bits goes on above them.
#[must_use]
pub const fn swizzle_offset(mut x: u32, mut y: u32, log2w: u32, log2h: u32) -> u32 {
    let (mut off, mut shift) = (0u32, 0u32);
    let n = if log2w < log2h { log2w } else { log2h };
    let mut i = 0;
    while i < n {
        off |= (x & 1) << shift;
        x >>= 1;
        shift += 1;
        off |= (y & 1) << shift;
        y >>= 1;
        shift += 1;
        i += 1;
    }
    // Only one of x and y still has bits.
    off | (x | y).wrapping_shl(shift)
}

/// The same for a 3D image (`rsx_swizzle_offset_3d`): x, y and z bits interleave in that order
/// while all have bits, then whichever still do.
#[must_use]
pub const fn swizzle_offset_3d(
    mut x: u32,
    mut y: u32,
    mut z: u32,
    mut log2w: u32,
    mut log2h: u32,
    mut log2d: u32,
) -> u32 {
    let (mut off, mut shift) = (0u32, 0u32);
    while log2w != 0 || log2h != 0 || log2d != 0 {
        if log2w != 0 {
            off |= (x & 1).wrapping_shl(shift);
            x >>= 1;
            shift += 1;
            log2w -= 1;
        }
        if log2h != 0 {
            off |= (y & 1).wrapping_shl(shift);
            y >>= 1;
            shift += 1;
            log2h -= 1;
        }
        if log2d != 0 {
            off |= (z & 1).wrapping_shl(shift);
            z >>= 1;
            shift += 1;
            log2d -= 1;
        }
    }
    off
}

/// Final RGBA lane of each crossbar field (A, R, G, B).
const RGBA_LANE: [u32; 4] = [3, 0, 1, 2];

/// Per-final-RGBA-lane gamma flags from TEXTURE_ADDRESS bits 20..23 (`rsx_texture_gamma_mask`).
/// Float, depth and other non-gamma formats give 0; a source channel SET_TEXTURE_FILTER flags
/// signed (bits 28..31, by crossbar source) wins over its lane's gamma.
#[must_use]
pub fn gamma_mask(format: u32, control1: u32, filter: u32, address: u32) -> u8 {
    if !matches!(format & 0x9F, 0x81..=0x88 | 0x8B | 0x8D..=0x8F | 0x97 | 0x9D | 0x9E) {
        return 0;
    }
    let mut gamma = (address >> 20) & 15;
    if gamma == 0 {
        return 0;
    }
    let control1 = if control1 & 0xFFFF == 0 {
        0xAAE4
    } else {
        control1
    };
    let remap = component_remap_env(control1, format);
    for (i, r) in remap.iter().enumerate() {
        let source = (control1 >> (2 * i)) & 3;
        if *r < REMAP_ZERO && (filter >> (28 + source)) & 1 != 0 {
            gamma &= !(1 << RGBA_LANE[i]);
        }
    }
    gamma as u8
}

/// Per-final-RGBA-lane mask (bits 0..3) of the lanes every fetch re-centres to the signed range
/// (`rsx_texture_expand_mask`): with SET_TEXTURE_ADDRESS's UNSIGNED_REMAP_BIASED (bit 12), each
/// lane the crossbar fills from a source channel not flagged signed. Bit 4 marks 16-bit
/// channels (X16, Y16_X16). Only the formats with biased normalization (the 8-bit colour
/// formats, depth, X16, Y16_X16, HILO8) give non-zero.
#[must_use]
pub fn expand_mask(format: u32, control1: u32, filter: u32, address: u32) -> u8 {
    let base = format & 0x9F;
    if !matches!(base, 0x81..=0x88 | 0x8B | 0x8D..=0x95 | 0x97 | 0x98 | 0x9D | 0x9E) {
        return 0;
    }
    if (address >> 12) & 1 == 0 {
        return 0; // UNSIGNED_REMAP_NORMAL
    }
    let control1 = if control1 & 0xFFFF == 0 {
        0xAAE4
    } else {
        control1
    };
    let remap = component_remap_env(control1, format);
    let mut mask = 0u8;
    for (i, r) in remap.iter().enumerate() {
        let source = (control1 >> (2 * i)) & 3;
        if *r < REMAP_ZERO && (filter >> (28 + source)) & 1 == 0 {
            mask |= 1 << RGBA_LANE[i];
        }
    }
    if mask != 0 && matches!(base, 0x94 | 0x95) {
        mask |= 0x10;
    }
    mask
}
