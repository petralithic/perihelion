//! One face and level of a guest texture into host-ready rows (`rsx_texture_decode`, ported
//! from `rsx_texture_layout.c` 2026-12-21).
//!
//! Undoes Morton order where the layout says the source is swizzled, and puts every channel
//! where the host wants it: A8R8G8B8's A,R,G,B becomes R,G,B,A, the packed 16-bit formats unpack
//! to RGBA8, DEPTH24_D8's integer depth becomes a float, and anything wider than a byte the host
//! takes natively is swapped out of big-endian. Compressed formats are copied block row by
//! block row (BC1/2/3 are DXT1/23/45 bit for bit). Output rows are tightly packed.
//!
//! What changed from the C: the format is matched once per image, not once per texel, and each
//! format's loop is its own monomorphised copy with fixed texel sizes; the swizzled column
//! offsets come from one table per image at any width (the C fell back to a per-texel bit
//! interleave past 4096); `RSX_TEX_DECODE_SLOW` is gone, its reference walk kept for the tests.
//!
//! Ported from ps3recomp (MIT, Copyright (c) 2026 Ned Heller / sp00nznet and contributors,
//! notice in `ps3recomp/LICENSE`).

#[cfg(test)]
use super::layout::swizzle_offset;
use super::layout::{Layout, TexFmt, log2_ceil, swizzle_offset_3d};

/// A 5-, 6- or 4-bit field widened to 8 bits, as the draw engine widens them.
#[inline(always)]
const fn expand5(v: u32) -> u8 {
    (v * 255 / 31) as u8
}
#[inline(always)]
const fn expand6(v: u32) -> u8 {
    (v * 255 / 63) as u8
}
#[inline(always)]
const fn expand4(v: u32) -> u8 {
    (v * 17) as u8
}

/// How one texel converts, decided once per image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// A8R8G8B8 / D8R8G8B8: `rgba` keeps the bytes, else A,R,G,B to R,G,B,A; `opaque` forces A.
    Argb32 {
        rgba: bool,
        opaque: bool,
    },
    /// A1R5G5B5 and D1R5G5B5 (`opaque`).
    A1r5g5b5 {
        opaque: bool,
    },
    A4r4g4b4,
    R5g6b5,
    /// R5G5B5A1: alpha is the LOW bit.
    R5g5b5a1,
    /// DEPTH24_D8: depth in the top 24 bits, to a float.
    Depth24,
    /// `N` big-endian components of `W` bytes each, swapped.
    Swap16x1,
    Swap16x2,
    Swap16x4,
    Swap32x1,
    Swap32x4,
    /// Bytes kept: R8 (1) or R8G8 (2).
    Copy1,
    Copy2,
}

impl Kind {
    const fn of(tl: &Layout, argb_as_rgba: bool) -> Self {
        match tl.base_format {
            0x85 => {
                return Self::Argb32 {
                    rgba: argb_as_rgba,
                    opaque: false,
                };
            }
            0x9E => {
                return Self::Argb32 {
                    rgba: argb_as_rgba,
                    opaque: true,
                };
            }
            0x82 => return Self::A1r5g5b5 { opaque: false },
            0x9D => return Self::A1r5g5b5 { opaque: true },
            0x83 => return Self::A4r4g4b4,
            0x84 => return Self::R5g6b5,
            0x97 => return Self::R5g5b5a1,
            0x90 => return Self::Depth24,
            _ => {}
        }
        match tl.tex_fmt() {
            TexFmt::R16 => Self::Swap16x1,
            TexFmt::R16G16 | TexFmt::R16G16F => Self::Swap16x2,
            TexFmt::R16G16B16A16F => Self::Swap16x4,
            TexFmt::R32F => Self::Swap32x1,
            TexFmt::R32G32B32A32F => Self::Swap32x4,
            _ if tl.dst_bytes_per_texel >= 2 => Self::Copy2,
            _ => Self::Copy1,
        }
    }
}

/// Every component of width `W` in `s` byte-reversed.
#[inline(always)]
fn swap<const N: usize, const W: usize>(s: [u8; N]) -> [u8; N] {
    let mut d = [0u8; N];
    for c in 0..N / W {
        for b in 0..W {
            d[c * W + b] = s[c * W + (W - 1 - b)];
        }
    }
    d
}

/// One texel by kind (the reference conversion; the row loops below inline it).
#[inline(always)]
fn texel<const S: usize, const D: usize>(k: Kind, s: [u8; S]) -> [u8; D] {
    let mut d = [0u8; D];
    let be16 = || u32::from(u16::from_be_bytes([s[0], s[1 % S]]));
    match k {
        Kind::Argb32 { rgba, opaque } => {
            let v = u32::from_le_bytes([s[0], s[1 % S], s[2 % S], s[3 % S]]);
            // Guest bytes A,R,G,B load little-endian as A|R<<8|G<<16|B<<24; R,G,B,A is that
            // rotated right by 8.
            let v = if rgba { v } else { v.rotate_right(8) } | if opaque { 0xFF00_0000 } else { 0 };
            d[..4.min(D)].copy_from_slice(&v.to_le_bytes()[..4.min(D)]);
        }
        Kind::A1r5g5b5 { opaque } => {
            let v = be16();
            let a = if opaque || v & 0x8000 != 0 { 255 } else { 0 };
            put4(
                &mut d,
                [
                    expand5((v >> 10) & 0x1F),
                    expand5((v >> 5) & 0x1F),
                    expand5(v & 0x1F),
                    a,
                ],
            );
        }
        Kind::A4r4g4b4 => {
            let v = be16();
            put4(
                &mut d,
                [
                    expand4((v >> 8) & 0xF),
                    expand4((v >> 4) & 0xF),
                    expand4(v & 0xF),
                    expand4((v >> 12) & 0xF),
                ],
            );
        }
        Kind::R5g6b5 => {
            let v = be16();
            put4(
                &mut d,
                [
                    expand5((v >> 11) & 0x1F),
                    expand6((v >> 5) & 0x3F),
                    expand5(v & 0x1F),
                    255,
                ],
            );
        }
        Kind::R5g5b5a1 => {
            let v = be16();
            let a = if v & 1 != 0 { 255 } else { 0 };
            put4(
                &mut d,
                [
                    expand5((v >> 11) & 0x1F),
                    expand5((v >> 6) & 0x1F),
                    expand5((v >> 1) & 0x1F),
                    a,
                ],
            );
        }
        Kind::Depth24 => {
            let v = u32::from_be_bytes([s[0], s[1 % S], s[2 % S], s[3 % S]]) >> 8;
            #[allow(clippy::cast_precision_loss)] // 24 bits fit an f32 mantissa
            let f = v as f32 / 16_777_215.0;
            put4(&mut d, f.to_ne_bytes());
        }
        Kind::Swap16x1 | Kind::Swap16x2 | Kind::Swap16x4 => {
            d.copy_from_slice(&swap::<D, 2>(head(s)));
        }
        Kind::Swap32x1 | Kind::Swap32x4 => d.copy_from_slice(&swap::<D, 4>(head(s))),
        Kind::Copy1 | Kind::Copy2 => d.copy_from_slice(&head::<S, D>(s)),
    }
    d
}

#[inline(always)]
fn put4<const D: usize>(d: &mut [u8; D], v: [u8; 4]) {
    d[..4.min(D)].copy_from_slice(&v[..4.min(D)]);
}

#[inline(always)]
fn head<const S: usize, const D: usize>(s: [u8; S]) -> [u8; D] {
    let mut d = [0u8; D];
    let n = S.min(D);
    d[..n].copy_from_slice(&s[..n]);
    d
}

/// Where a slice is in a swizzled volume of 2^`log2` slices. The default is a 2D image.
#[derive(Clone, Copy, Debug, Default)]
pub struct Depth {
    pub z: u32,
    pub log2: u32,
}

/// Decode `w` x `h` texels of `src` into `dst` rows `dst_pitch` apart (`rsx_texture_decode`).
/// `tl` is the layout of the same format and size; `argb_as_rgba` is [`super::argb_is_rgba`].
/// Nothing is written for an empty request.
///
/// # Panics
///
/// When `src` is shorter than the layout reads or `dst` shorter than `dst_pitch` times the
/// rows (callers size both from the layout).
pub fn decode(
    dst: &mut [u8],
    dst_pitch: usize,
    src: &[u8],
    w: u32,
    h: u32,
    tl: &Layout,
    argb_as_rgba: bool,
) {
    decode_slice(
        dst,
        dst_pitch,
        src,
        w,
        h,
        tl,
        Depth::default(),
        argb_as_rgba,
    );
}

/// [`decode`] of one slice of a volume. A swizzled one is picked out of `src`, the whole Morton
/// block; any other starts at `src`, and `at` means nothing.
///
/// # Panics
///
/// As [`decode`].
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)] // one arm per format's monomorphised loop
pub fn decode_slice(
    dst: &mut [u8],
    dst_pitch: usize,
    src: &[u8],
    w: u32,
    h: u32,
    tl: &Layout,
    at: Depth,
    argb_as_rgba: bool,
) {
    if w == 0 || h == 0 {
        return;
    }
    let row_bytes = tl.row_bytes as usize;
    if tl.compressed != 0 {
        // Only the row stride changes.
        for y in 0..tl.rows as usize {
            dst[y * dst_pitch..][..row_bytes].copy_from_slice(&src[y * row_bytes..][..row_bytes]);
        }
        return;
    }
    let sbpp = tl.bytes_per_texel as usize;
    let swizzled = tl.swizzled != 0;
    // R8 and R8G8 reach the host byte for byte: a linear one is a row copy (Bink planes, the
    // G8B8 font atlas), by far the commonest and fastest case.
    if matches!(tl.tex_fmt(), TexFmt::R8 | TexFmt::R8G8) && !swizzled {
        let n = w as usize * sbpp;
        for y in 0..h as usize {
            dst[y * dst_pitch..][..n].copy_from_slice(&src[y * row_bytes..][..n]);
        }
        return;
    }
    // A swizzled texel's offset is a column part OR a row part (the bit interleave is
    // disjoint), each from one table.
    let (l2w, l2h) = (log2_ceil(w), log2_ceil(h));
    let cols: Vec<u32> = if swizzled {
        (0..w)
            .map(|x| swizzle_offset_3d(x, 0, 0, l2w, l2h, at.log2))
            .collect()
    } else {
        (0..w).collect()
    };
    let row_at = |y: u32| -> usize {
        if swizzled {
            swizzle_offset_3d(0, y, at.z, l2w, l2h, at.log2) as usize * sbpp
        } else {
            y as usize * row_bytes
        }
    };
    let k = Kind::of(tl, argb_as_rgba);
    macro_rules! run {
        ($s:literal, $d:literal, $k:expr) => {
            rows::<$s, $d>(
                dst,
                dst_pitch,
                src,
                h,
                swizzled.then_some(&cols[..]),
                w as usize,
                row_at,
                |t| texel::<$s, $d>($k, t),
            )
        };
    }
    match (k, sbpp, tl.dst_bytes_per_texel) {
        (
            Kind::Argb32 {
                rgba: false,
                opaque: false,
            },
            4,
            4,
        ) => run!(
            4,
            4,
            Kind::Argb32 {
                rgba: false,
                opaque: false
            }
        ),
        (
            Kind::Argb32 {
                rgba: false,
                opaque: true,
            },
            4,
            4,
        ) => run!(
            4,
            4,
            Kind::Argb32 {
                rgba: false,
                opaque: true
            }
        ),
        (
            Kind::Argb32 {
                rgba: true,
                opaque: false,
            },
            4,
            4,
        ) => run!(
            4,
            4,
            Kind::Argb32 {
                rgba: true,
                opaque: false
            }
        ),
        (
            Kind::Argb32 {
                rgba: true,
                opaque: true,
            },
            4,
            4,
        ) => run!(
            4,
            4,
            Kind::Argb32 {
                rgba: true,
                opaque: true
            }
        ),
        (Kind::A1r5g5b5 { opaque: false }, 2, 4) => run!(2, 4, Kind::A1r5g5b5 { opaque: false }),
        (Kind::A1r5g5b5 { opaque: true }, 2, 4) => run!(2, 4, Kind::A1r5g5b5 { opaque: true }),
        (Kind::A4r4g4b4, 2, 4) => run!(2, 4, Kind::A4r4g4b4),
        (Kind::R5g6b5, 2, 4) => run!(2, 4, Kind::R5g6b5),
        (Kind::R5g5b5a1, 2, 4) => run!(2, 4, Kind::R5g5b5a1),
        (Kind::Depth24, 4, 4) => run!(4, 4, Kind::Depth24),
        (Kind::Swap16x1, 2, 2) => run!(2, 2, Kind::Swap16x1),
        (Kind::Copy2, 2, 2) => run!(2, 2, Kind::Copy2),
        (Kind::Swap16x2, 4, 4) => run!(4, 4, Kind::Swap16x2),
        (Kind::Swap32x1, 4, 4) => run!(4, 4, Kind::Swap32x1),
        (Kind::Swap16x4, 8, 8) => run!(8, 8, Kind::Swap16x4),
        (Kind::Swap32x4, 16, 16) => run!(16, 16, Kind::Swap32x4),
        (Kind::Copy1, 1, 1) => run!(1, 1, Kind::Copy1),
        // A layout this module did not make: the general walk.
        _ => general(dst, dst_pitch, src, w, h, tl, &cols, row_at, k),
    }
}

/// The rows of one format: `S` source and `D` decoded bytes a texel, `f` the conversion.
/// `cols` holds a swizzled image's column offsets in texels; a linear row is read in order.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rows<const S: usize, const D: usize>(
    dst: &mut [u8],
    dst_pitch: usize,
    src: &[u8],
    h: u32,
    cols: Option<&[u32]>,
    w: usize,
    row_at: impl Fn(u32) -> usize,
    f: impl Fn([u8; S]) -> [u8; D],
) {
    for y in 0..h {
        let srow = &src[row_at(y)..];
        let drow = dst[y as usize * dst_pitch..][..w * D]
            .as_chunks_mut::<D>()
            .0;
        match cols {
            Some(cols) => {
                for (d, &c) in drow.iter_mut().zip(cols) {
                    let at = c as usize * S;
                    let s: &[u8; S] = srow[at..at + S].try_into().expect("S bytes");
                    *d = f(*s);
                }
            }
            None => {
                for (d, s) in drow.iter_mut().zip(srow[..w * S].as_chunks::<S>().0) {
                    *d = f(*s);
                }
            }
        }
    }
}

/// Any layout: per-texel sizes from the layout, the conversion through 16-byte buffers.
#[allow(clippy::too_many_arguments)]
#[cold]
fn general(
    dst: &mut [u8],
    dst_pitch: usize,
    src: &[u8],
    w: u32,
    h: u32,
    tl: &Layout,
    cols: &[u32],
    row_at: impl Fn(u32) -> usize,
    k: Kind,
) {
    let (sbpp, dbpp) = (tl.bytes_per_texel as usize, tl.dst_bytes_per_texel as usize);
    for y in 0..h {
        let srow = &src[row_at(y)..];
        for x in 0..w as usize {
            let mut s = [0u8; 16];
            let n = sbpp.min(16);
            s[..n].copy_from_slice(&srow[cols[x] as usize * sbpp..][..n]);
            let d = texel::<16, 16>(k, s);
            let m = dbpp.min(16);
            dst[y as usize * dst_pitch + x * dbpp..][..m].copy_from_slice(&d[..m]);
        }
    }
}

/// The texel-by-texel walk with the bit interleave per texel (the C's `rsx_texture_decode_slow`),
/// the reference the tests hold [`decode`] to.
#[cfg(test)]
pub fn decode_reference(
    dst: &mut [u8],
    dst_pitch: usize,
    src: &[u8],
    w: u32,
    h: u32,
    tl: &Layout,
    argb_as_rgba: bool,
) {
    let (l2w, l2h) = (log2_ceil(w), log2_ceil(h));
    let (sbpp, dbpp) = (tl.bytes_per_texel as usize, tl.dst_bytes_per_texel as usize);
    let k = Kind::of(tl, argb_as_rgba);
    for y in 0..h {
        for x in 0..w {
            let at = if tl.swizzled != 0 {
                swizzle_offset(x, y, l2w, l2h) as usize * sbpp
            } else {
                y as usize * tl.row_bytes as usize + x as usize * sbpp
            };
            let mut s = [0u8; 16];
            s[..sbpp].copy_from_slice(&src[at..at + sbpp]);
            let d = texel::<16, 16>(k, s);
            dst[y as usize * dst_pitch + x as usize * dbpp..][..dbpp].copy_from_slice(&d[..dbpp]);
        }
    }
}
