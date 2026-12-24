//! The layout, swizzle, decode and mask cases from ps3recomp's
//! `libs/video/tests/test_texture_layout.c`, and [`decode`] held to the texel-by-texel walk on
//! every format at every power-of-two size up to 64 and a set of linear and pitched ones.

#![allow(clippy::cast_possible_truncation)] // byte patterns from counters

use super::decode::{decode, decode_reference};
use super::layout::{
    Layout, Level, MAX_LEVELS, TexFmt, cube_face_stride, expand_mask, gamma_mask, log2_ceil,
    mip_chain, swizzle_offset, swizzle_offset_3d,
};

const B8: u32 = 0x81;
const A1R5G5B5: u32 = 0x82;
const A4R4G4B4: u32 = 0x83;
const R5G6B5: u32 = 0x84;
const A8R8G8B8: u32 = 0x85;
const DXT1: u32 = 0x86;
const DXT23: u32 = 0x87;
const DXT45: u32 = 0x88;
const G8B8: u32 = 0x8B;
const HILO8: u32 = 0x98;
const HILO_S8: u32 = 0x99;
const DEPTH24: u32 = 0x90;
const DEPTH16: u32 = 0x92;
const X16: u32 = 0x94;
const Y16X16: u32 = 0x95;
const R5G5B5A1: u32 = 0x97;
const W16F: u32 = 0x9A;
const W32F: u32 = 0x9B;
const X32F: u32 = 0x9C;
const D1R5G5B5: u32 = 0x9D;
const D8R8G8B8: u32 = 0x9E;
const Y16X16F: u32 = 0x9F;
const LN: u32 = 0x20;

fn lay(fmt: u32, w: u32, h: u32) -> Layout {
    Layout::new(fmt, w, h, 0)
}

#[test]
fn argb_and_swizzle_rules() {
    let l = lay(A8R8G8B8, 256, 256);
    assert_eq!(l.tex_fmt(), TexFmt::R8G8B8A8);
    assert_eq!((l.bytes_per_texel, l.compressed, l.swizzled), (4, 0, 1));
    assert_eq!(
        (l.row_bytes, l.rows, l.face_bytes),
        (1024, 256, 256 * 256 * 4)
    );
    let l = lay(A8R8G8B8 | LN, 256, 256);
    assert_eq!((l.swizzled, l.face_bytes), (0, 256 * 256 * 4));
    // Non-power-of-two, or one power-of-two side, is never swizzled.
    assert_eq!(
        (
            lay(A8R8G8B8, 100, 100).swizzled,
            lay(A8R8G8B8, 100, 100).row_bytes
        ),
        (0, 400)
    );
    assert_eq!(lay(A8R8G8B8, 256, 100).swizzled, 0);
}

#[test]
fn two_byte_and_compressed() {
    let l = lay(G8B8 | LN, 1024, 2048);
    assert_eq!(
        (
            l.tex_fmt(),
            l.bytes_per_texel,
            l.swizzled,
            l.row_bytes,
            l.face_bytes
        ),
        (TexFmt::R8G8, 2, 0, 2048, 1024 * 2048 * 2)
    );
    let l = lay(DXT1, 512, 512);
    assert_eq!(
        (
            l.tex_fmt(),
            l.compressed,
            l.block_bytes,
            l.bytes_per_texel,
            l.swizzled
        ),
        (TexFmt::Bc1, 1, 8, 0, 0)
    );
    assert_eq!(
        (l.row_bytes, l.rows, l.face_bytes),
        (128 * 8, 128, 128 * 8 * 128)
    );
    let l = lay(DXT23, 512, 512);
    assert_eq!(
        (l.tex_fmt(), l.block_bytes, l.row_bytes),
        (TexFmt::Bc2, 16, 128 * 16)
    );
    let l = lay(DXT45, 64, 32);
    assert_eq!((l.tex_fmt(), l.block_bytes, l.rows), (TexFmt::Bc3, 16, 8));
    // Not a multiple of 4: whole blocks.
    let l = lay(DXT1, 10, 10);
    assert_eq!((l.row_bytes, l.rows), (24, 3));
}

#[test]
fn unknown_formats_degrade_to_one_byte() {
    for f in [0x8F, B8] {
        let l = lay(f, 64, 64);
        assert_eq!(
            (
                l.tex_fmt(),
                l.bytes_per_texel,
                l.dst_bytes_per_texel,
                l.compressed,
                l.face_bytes
            ),
            (TexFmt::R8, 1, 1, 0, 64 * 64)
        );
    }
}

#[test]
fn formats_and_row_sizes() {
    for f in [A1R5G5B5, A4R4G4B4, R5G6B5, R5G5B5A1, D1R5G5B5] {
        let l = lay(f | LN, 64, 32);
        assert_eq!(
            (l.tex_fmt(), l.bytes_per_texel, l.dst_bytes_per_texel),
            (TexFmt::R8G8B8A8, 2, 4)
        );
        assert_eq!(
            (l.row_bytes, l.dst_row_bytes, l.rows, l.face_bytes),
            (128, 256, 32, 64 * 32 * 2)
        );
    }
    let l = lay(D8R8G8B8 | LN, 8, 8);
    assert_eq!(
        (
            l.tex_fmt(),
            l.bytes_per_texel,
            l.dst_bytes_per_texel,
            l.row_bytes,
            l.dst_row_bytes
        ),
        (TexFmt::R8G8B8A8, 4, 4, 32, 32)
    );
    let l = lay(DEPTH16 | LN, 16, 4);
    assert_eq!(
        (l.tex_fmt(), l.bytes_per_texel, l.row_bytes, l.dst_row_bytes),
        (TexFmt::R16, 2, 32, 32)
    );
    let l = lay(DEPTH24 | LN, 16, 4);
    assert_eq!(
        (l.tex_fmt(), l.bytes_per_texel, l.dst_row_bytes),
        (TexFmt::R32F, 4, 64)
    );
    assert_eq!(
        (
            lay(X16 | LN, 32, 8).tex_fmt(),
            lay(X16 | LN, 32, 8).row_bytes
        ),
        (TexFmt::R16, 64)
    );
    let l = lay(Y16X16 | LN, 32, 8);
    assert_eq!(
        (l.tex_fmt(), l.bytes_per_texel, l.row_bytes, l.dst_row_bytes),
        (TexFmt::R16G16, 4, 128, 128)
    );
    assert_eq!(
        (
            lay(Y16X16F | LN, 64, 64).tex_fmt(),
            lay(Y16X16F | LN, 64, 64).row_bytes
        ),
        (TexFmt::R16G16F, 256)
    );
    assert_eq!(
        (
            lay(W16F | LN, 64, 64).tex_fmt(),
            lay(W16F | LN, 64, 64).bytes_per_texel
        ),
        (TexFmt::R16G16B16A16F, 8)
    );
    assert_eq!(
        (
            lay(X32F | LN, 64, 64).tex_fmt(),
            lay(X32F | LN, 64, 64).bytes_per_texel
        ),
        (TexFmt::R32F, 4)
    );
    assert_eq!(
        (
            lay(W32F | LN, 64, 64).tex_fmt(),
            lay(W32F | LN, 64, 64).row_bytes
        ),
        (TexFmt::R32G32B32A32F, 1024)
    );
    for f in [HILO8, HILO_S8] {
        let l = lay(f | LN, 128, 128);
        assert_eq!(
            (l.tex_fmt(), l.bytes_per_texel, l.row_bytes, l.dst_row_bytes),
            (TexFmt::R8G8, 2, 256, 256)
        );
    }
}

/// One texel of `fmt` decoded.
fn one<const N: usize>(fmt: u32, s: &[u8]) -> [u8; N] {
    let mut d = [0u8; N];
    decode(&mut d, N, s, 1, 1, &lay(fmt | LN, 1, 1), false);
    d
}

#[test]
fn texels() {
    assert_eq!(one::<4>(A1R5G5B5, &[0xFC, 0x1F]), [255, 0, 255, 255]);
    assert_eq!(one::<4>(A1R5G5B5, &[0x7C, 0x1F]), [255, 0, 255, 0]);
    assert_eq!(one::<4>(D1R5G5B5, &[0x7C, 0x1F]), [255, 0, 255, 255]);
    assert_eq!(one::<4>(A4R4G4B4, &[0x8F, 0x00]), [0xFF, 0, 0, 0x88]);
    assert_eq!(one::<4>(R5G6B5, &[0x07, 0xE0]), [0, 255, 0, 255]);
    assert_eq!(one::<4>(R5G5B5A1, &[0xF8, 0x01]), [255, 0, 0, 255]);
    assert_eq!(
        one::<4>(D8R8G8B8, &[0x00, 0x12, 0x34, 0x56]),
        [0x12, 0x34, 0x56, 255]
    );
    assert_eq!(one::<2>(DEPTH16, &[0x12, 0x34]), [0x34, 0x12]);
    assert_eq!(
        f32::from_ne_bytes(one::<4>(DEPTH24, &[0xFF, 0xFF, 0xFF, 0x7B])),
        1.0
    );
    assert_eq!(f32::from_ne_bytes(one::<4>(DEPTH24, &[0, 0, 0, 0xFF])), 0.0);
    assert_eq!(
        one::<4>(Y16X16, &[0x11, 0x22, 0x33, 0x44]),
        [0x22, 0x11, 0x44, 0x33]
    );
    let d = one::<8>(W16F, &[0x3C, 0, 0, 0, 0xBC, 0, 0x3C, 0]);
    assert_eq!((d[0], d[1], d[4], d[5]), (0, 0x3C, 0, 0xBC));
    assert_eq!(f32::from_ne_bytes(one::<4>(X32F, &[0x3F, 0x80, 0, 0])), 1.0);
    assert_eq!(one::<2>(HILO8, &[0x40, 0xC0]), [0x40, 0xC0]);
}

#[test]
fn control3_pitch() {
    let l = Layout::new(A8R8G8B8 | LN, 16, 4, 128);
    assert_eq!((l.row_bytes, l.dst_row_bytes, l.face_bytes), (128, 64, 512));
    let l = Layout::new(A8R8G8B8, 16, 4, 128);
    assert_eq!((l.swizzled, l.row_bytes), (1, 64));
    assert_eq!(Layout::new(A8R8G8B8 | LN, 16, 4, 32).row_bytes, 64);
    let mut src = [0u8; 256];
    src[..4].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
    src[128..132].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
    let mut dst = [0u8; 8];
    decode(
        &mut dst,
        4,
        &src,
        1,
        2,
        &Layout::new(A8R8G8B8 | LN, 1, 2, 128),
        false,
    );
    assert_eq!((dst[0], dst[3], dst[4], dst[7]), (0xBB, 0xAA, 0x22, 0x11));
}

#[test]
fn swizzle_offsets() {
    for (x, y, o) in [
        (0, 0, 0),
        (1, 0, 1),
        (0, 1, 2),
        (1, 1, 3),
        (2, 0, 4),
        (3, 3, 15),
    ] {
        assert_eq!(swizzle_offset(x, y, 2, 2), o);
    }
    assert_eq!(swizzle_offset_3d(1, 0, 0, 1, 1, 1), 1);
    assert_eq!(swizzle_offset_3d(0, 1, 0, 1, 1, 1), 2);
    assert_eq!(swizzle_offset_3d(0, 0, 1, 1, 1, 1), 4);
    assert_eq!(swizzle_offset_3d(1, 1, 1, 1, 1, 1), 7);
    assert_eq!(swizzle_offset_3d(3, 3, 3, 2, 2, 2), 63);
    assert_eq!(swizzle_offset_3d(2, 0, 1, 2, 2, 2), 12);
    assert_eq!(
        swizzle_offset_3d(3, 3, 0, 2, 2, 0),
        swizzle_offset(3, 3, 2, 2)
    );
    assert_eq!(swizzle_offset(5, 1, 3, 1), 11);
    for (l2w, l2h) in [(2, 2), (3, 1)] {
        let mut seen = [false; 16];
        for y in 0..1 << l2h {
            for x in 0..1 << l2w {
                let o = swizzle_offset(x, y, l2w, l2h) as usize;
                assert!(!seen[o]);
                seen[o] = true;
            }
        }
    }
    for (v, l) in [
        (0, 0),
        (1, 0),
        (2, 1),
        (3, 2),
        (4, 2),
        (256, 8),
        (1024, 10),
        (1025, 11),
    ] {
        assert_eq!(log2_ceil(v), l);
    }
}

#[test]
fn decode_rows_and_padding() {
    let src: Vec<u8> = vec![
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF,
        0x01,
    ];
    let l = lay(A8R8G8B8 | LN, 2, 2);
    let mut dst = [0xA5u8; 32];
    decode(&mut dst, 16, &src, 2, 2, &l, false);
    assert_eq!(dst[..8], [0x22, 0x33, 0x44, 0x11, 0x66, 0x77, 0x88, 0x55]);
    assert_eq!((dst[16], dst[19], dst[8]), (0xAA, 0x99, 0xA5));
    let mut dst = [0xA5u8; 32];
    decode(&mut dst, 16, &src, 2, 2, &l, true);
    assert_eq!(dst[..4], [0x11, 0x22, 0x33, 0x44]);
    // Compressed: verbatim, padding untouched.
    let l = lay(DXT1, 8, 8);
    let src: Vec<u8> = (0..32u32).map(|i| (i * 7 + 1) as u8).collect();
    let mut dst = [0xA5u8; 48];
    decode(&mut dst, 24, &src, 8, 8, &l, false);
    assert_eq!(dst[..16], src[..16]);
    assert_eq!(dst[24..40], src[16..]);
    assert_eq!(dst[16], 0xA5);
    // Empty requests write nothing.
    let mut dst = [0xA5u8; 16];
    decode(
        &mut dst,
        8,
        &[0; 16],
        0,
        2,
        &lay(A8R8G8B8 | LN, 2, 2),
        false,
    );
    assert_eq!(dst, [0xA5; 16]);
}

#[test]
fn swizzled_images_come_out_in_raster_order() {
    for l2w in 0..=7 {
        for l2h in 0..=7 {
            let (w, h) = (1u32 << l2w, 1u32 << l2h);
            let l = lay(G8B8, w, h);
            assert_eq!(l.swizzled, 1);
            let mut src = vec![0u8; (w * h * 2) as usize];
            for y in 0..h {
                for x in 0..w {
                    let o = swizzle_offset(x, y, l2w, l2h) as usize * 2;
                    let i = y * w + x;
                    src[o] = (i >> 8) as u8;
                    src[o + 1] = i as u8;
                }
            }
            let mut dst = vec![0xA5u8; src.len()];
            decode(&mut dst, (w * 2) as usize, &src, w, h, &l, false);
            for i in 0..w * h {
                assert_eq!(
                    (dst[i as usize * 2], dst[i as usize * 2 + 1]),
                    ((i >> 8) as u8, i as u8),
                    "{w}x{h}"
                );
            }
        }
    }
}

/// Every format the layout knows, and some it does not, swizzled, linear and pitched, decoded
/// the fast way and the texel-by-texel way.
#[test]
fn decode_matches_the_reference_walk() {
    let mut fmts: Vec<u32> = (0x81..=0x9F).collect();
    fmts.push(0x80);
    let mut seed = 0x2545_F491u32;
    for f in fmts {
        for (w, h, pitch, ln) in [
            (1, 1, 0, 0),
            (2, 8, 0, 0),
            (64, 16, 0, 0),
            (32, 32, 0, 0),
            (16, 64, 0, 0),
            (37, 11, 0, LN),
            (64, 4, 0, LN),
            (13, 5, 999, LN),
            (8, 8, 0, LN),
        ] {
            let l = Layout::new(f | ln, w, h, pitch);
            if l.compressed != 0 {
                continue;
            }
            let src: Vec<u8> = (0..l.face_bytes as usize + 16)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed as u8
                })
                .collect();
            for rgba in [false, true] {
                let pitch = l.dst_row_bytes as usize + 12;
                let mut a = vec![0x5Au8; pitch * h as usize];
                let mut b = a.clone();
                decode(&mut a, pitch, &src, w, h, &l, rgba);
                decode_reference(&mut b, pitch, &src, w, h, &l, rgba);
                assert_eq!(
                    a, b,
                    "format 0x{f:X} {w}x{h} ln {ln} pitch {pitch} rgba {rgba}"
                );
            }
        }
    }
}

#[test]
fn mip_chains_and_cube_faces() {
    let mut lv = [Level::default(); MAX_LEVELS];
    // 0 levels read as one; more than the halvings to 1x1 are clamped.
    assert_eq!(mip_chain(A8R8G8B8, 8, 2, 0, 0, &mut lv), 1);
    assert_eq!(mip_chain(A8R8G8B8, 8, 2, 14, 0, &mut lv), 4);
    let sizes: Vec<_> = lv[..4].iter().map(|l| (l.w, l.h, l.offset)).collect();
    assert_eq!(sizes, [(8, 2, 0), (4, 1, 64), (2, 1, 80), (1, 1, 88)]);
    assert_eq!(mip_chain(A8R8G8B8, 0, 2, 3, 0, &mut lv), 0);
    // Only level 0 takes the pitch.
    assert_eq!(mip_chain(A8R8G8B8 | LN, 16, 16, 2, 256, &mut lv), 2);
    assert_eq!(
        (lv[0].tl.row_bytes, lv[1].offset, lv[1].tl.row_bytes),
        (256, 4096, 32)
    );
    // A face is its whole pyramid, 128-byte aligned.
    assert_eq!(cube_face_stride(A8R8G8B8, 8, 2, 14, 0), 128);
    assert_eq!(
        cube_face_stride(DXT1, 64, 64, 7, 0),
        (2048 + 512 + 128 + 32 + 8 + 8 + 8_u32).div_ceil(128) * 128
    );
    assert_eq!(cube_face_stride(A8R8G8B8, 0, 0, 1, 0), 0);
}

#[test]
fn expand_masks() {
    assert_eq!(expand_mask(A8R8G8B8, 0xAAE4, 0, 0x1000), 0xF);
    assert_eq!(expand_mask(A8R8G8B8, 0xAAE4, 0, 0), 0);
    assert_eq!(expand_mask(A8R8G8B8, 0xA9E4, 0, 0x1000), 0x7);
    assert_eq!(expand_mask(A8R8G8B8, 0xAAE4, 0x8000_0000, 0x1000), 0xB);
    assert_eq!(expand_mask(0x9A, 0xAAE4, 0, 0x1000), 0);
    assert_eq!(expand_mask(0x9B, 0xAAE4, 0, 0x1000), 0);
    assert_eq!(expand_mask(0x90, 0xAAE4, 0, 0x1000), 0xF);
    assert_eq!(expand_mask(A8R8G8B8, 0, 0, 0x1000), 0xF);
    assert_eq!(expand_mask(0x94, 0xAAE4, 0, 0x1000) & 0x10, 0x10);
    assert_eq!(expand_mask(0x95, 0xAAE4, 0, 0x1000) & 0x10, 0x10);
    assert_eq!(expand_mask(0x94, 0xAAE4, 0, 0), 0);
}

#[test]
fn gamma_masks() {
    for f in [
        0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x8B, 0x8D, 0x8E, 0x8F, 0x97, 0x9D, 0x9E,
    ] {
        for m in 0..16 {
            assert_eq!(gamma_mask(f, 0xAAE4, 0, m << 20), m as u8);
        }
    }
    for f in [
        0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x98, 0x99, 0x9A, 0x9B, 0x9C, 0x9F, 0x80,
    ] {
        assert_eq!(gamma_mask(f, 0xAAE4, 0, 15 << 20), 0);
    }
    assert_eq!(gamma_mask(0x85, 0xAAE4, 1 << 29, 15 << 20), 14);
    assert_eq!(gamma_mask(0x85, 0xAAE4, 1 << 28, 15 << 20), 7);
    assert_eq!(gamma_mask(0x85, 0xAA1B, 1 << 28, 15 << 20), 11);
    assert_eq!(gamma_mask(0x85, 0, 0, 7 << 20), 7);
}
