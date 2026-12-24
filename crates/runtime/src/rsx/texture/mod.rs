//! Guest textures: their layout and decode ([`layout`], [`decode`], the C names in `ffi.rs`,
//! replacing ps3recomp's `libs/video/rsx_texture_layout.c`), and their sampling state: the
//! TEXTURE_CONTROL1 component crossbar.
//!
//! Ported from ps3recomp's `libs/video/rsx_texture_layout.c` (`rsx_texture_component_remap`),
//! MIT, Copyright (c) 2026 Ned Heller / sp00nznet and contributors (notice in
//! `ps3recomp/LICENSE`), with the G8B8 order fixed for big-endian texels and upstream's Y16_X16_FLOAT lanes
//! (sp00nznet/ps3recomp#836, Mathieu Rancourt).

// Format names (A8R8G8B8, DXT1) are hardware names, not code; texel math keeps the short names
// (s, d, x, y, w, h) and bounded narrowing casts of channel values; the per-texel helpers are
// forced inline into each format's monomorphised row loop.
#![allow(
    clippy::doc_markdown,
    clippy::too_long_first_doc_paragraph,
    clippy::inline_always,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::cast_possible_truncation,
    clippy::verbose_bit_mask
)]

pub mod decode;
mod ffi;
pub mod layout;
#[cfg(test)]
mod layout_tests;

use std::sync::OnceLock;

/// `RSX_TEX_G8B8_OLD=1`: the G8B8 crossbar order from before its fix, read once.
fn g8b8_old() -> bool {
    static OLD: OnceLock<bool> = OnceLock::new();
    *OLD.get_or_init(|| {
        std::env::var_os("RSX_TEX_G8B8_OLD")
            .is_some_and(|v| v.as_encoded_bytes().first() == Some(&b'1'))
    })
}

/// [`component_remap`] with the G8B8 order `RSX_TEX_G8B8_OLD` picks.
#[must_use]
pub fn component_remap_env(control1: u32, rsx_fmt: u32) -> [u8; 4] {
    component_remap(control1, rsx_fmt, g8b8_old())
}

/// `TEX_RGBA`: treat A8R8G8B8 source bytes as already R,G,B,A (`rsx_texture_argb_is_rgba`).
/// PSGL uploads its converted textures as `GL_RGBA`/`GL_UNSIGNED_INT_8_8_8_8`, which on the
/// big-endian PPU lays the bytes down R,G,B,A under an A8R8G8B8 format field. Off by default
/// (with the crossbar read the right way round it rotates twice); read once, here, so the
/// backends cannot disagree.
#[must_use]
pub fn argb_is_rgba() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // atoi: an optional sign and leading digits; anything else is 0.
        std::env::var("TEX_RGBA").is_ok_and(|v| {
            let t = v.trim_start();
            let t = t.strip_prefix(['+', '-']).unwrap_or(t);
            t.bytes().take_while(u8::is_ascii_digit).any(|d| d != b'0')
        })
    })
}

/// A remap output forced to 0.0 (`RSX_REMAP_ZERO` in `rsx_texture_layout.h`).
pub const REMAP_ZERO: u8 = 4;
/// A remap output forced to 1.0 (`RSX_REMAP_ONE`).
pub const REMAP_ONE: u8 = 5;

/// The crossbar of an unset CONTROL1 word: the identity.
const IDENTITY: u32 = 0xAAE4;

/// Source codes index the presented vector {A,R,G,B}. The uploaded resource holds R,G,B,A at
/// components 0..3, so A is component 3 and R,G,B are 0,1,2.
const LANES_ARGB: [u8; 4] = [3, 0, 1, 2];
/// G8B8 is a big-endian 16-bit texel with G in the high byte, uploaded unswapped as R = G,
/// G = B, and presented {A,R,G,B} = {G,B,G,B}. With the old {1,0,1,0}, a fur shader sampling its
/// noise through remap AAFE (alpha from G, colour from B) got the two channels swapped.
const LANES_G8B8: [u8; 4] = [0, 1, 0, 1];
/// The order before that fix, kept behind `RSX_TEX_G8B8_OLD=1`.
const LANES_G8B8_OLD: [u8; 4] = [1, 0, 1, 0];
/// B8 and X16 decode to one channel, presented as R, G and B with an opaque A.
const LANES_B8: [u8; 4] = [REMAP_ONE, 0, 0, 0];
/// The depth formats decode to one channel and present it on every source.
const LANES_DEPTH: [u8; 4] = [0, 0, 0, 0];
/// Y16_X16_FLOAT (0x9F): Y is the high half of the big-endian word and X the low half. Decode
/// keeps memory order (resource 0 = Y, 1 = X), while the sampler presents X first (X,Y,X,Y).
const LANES_Y16_X16_FLOAT: [u8; 4] = [0, 1, 0, 1];

/// Which resource component (0..3, or [`REMAP_ZERO`] / [`REMAP_ONE`]) each output reads, in the
/// crossbar's field order A, R, G, B.
///
/// `control1` is NV4097 TEXTURE_CONTROL1 (0 means the identity crossbar). `rsx_fmt` is the
/// texture format byte; its LN and UN flags are ignored. `g8b8_old` picks the G8B8 order from
/// before that fix.
#[must_use]
pub fn component_remap(control1: u32, rsx_fmt: u32, g8b8_old: bool) -> [u8; 4] {
    let base = rsx_fmt & 0x9F;
    let src2res = match base {
        0x9F => &LANES_Y16_X16_FLOAT,
        0x8B if g8b8_old => &LANES_G8B8_OLD,
        0x8B => &LANES_G8B8,
        0x81 | 0x94 => &LANES_B8,
        0x90..=0x93 => &LANES_DEPTH,
        _ => &LANES_ARGB,
    };

    let mut control1 = if control1 & 0xFFFF == 0 {
        IDENTITY
    } else {
        control1
    };

    // Y16_X16 (and HILO8): two 16-bit channels whose crossbar is encoded in 16-bit blocks, 0xE4
    // or 0x4E only, and presented R-G-R-G, or R-R-R-G when CONTROL1's high word (the remap
    // override) is set.
    if matches!(base, 0x95 | 0x98 | 0x99) {
        let ovr = (control1 >> 16) & 0xFFFF != 0;
        let lo = match control1 & 0xFF {
            0xE4 if ovr => 0x56,
            0xE4 => 0x66,
            0x4E if ovr => 0xA9,
            0x4E => 0x99,
            0xEE => 0xAA,
            0x44 => 0x55,
            lo => lo,
        };
        control1 = (control1 & !0xFF) | lo;
    }

    // i runs A, R, G, B: the crossbar's field order, LSB first.
    std::array::from_fn(|i| {
        let s = (control1 >> (i * 2)) & 3;
        match (control1 >> (8 + i * 2)) & 3 {
            0 => REMAP_ZERO,
            1 => REMAP_ONE,
            _ => src2res[s as usize],
        }
    })
}

/// The bytes [`sparse_hash`] reads: 64 out of every `SPARSE_STRIDE`, plus the last 64.
pub const SPARSE_STRIDE: usize = 2048;

/// Blocks ahead of the one being hashed that [`sparse_hash`] asks the CPU to fetch. Each
/// sampled block is a separate miss from memory, 2 KB from the last; fetched ahead, about
/// eight of them overlap.
const PREFETCH_BLOCKS: usize = 8;

/// Asks the CPU to start loading the cache line at `p` (a hint: no effect on results).
#[inline(always)]
fn prefetch(p: *const u8) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm` only hints; it never faults, even on an unmapped address.
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = p;
}

/// The cheap per-use change check of a cached texture's guest bytes (the draw engine's
/// `eng_texture_sparse_hash`): the first 64 bytes of every 2 KB, then the last 64. A rewrite
/// of the whole texture (a video frame, a UI redraw, a streamed replacement) changes it at
/// once; a small write between the sampled blocks is left to the full hash, which the engine
/// still runs every few frames. Each block's eight words go through four FNV-style lanes (two
/// words a lane, so the multiplies don't wait on each other) and the next blocks are fetched
/// ahead; the value is only ever compared with an earlier value of the same function.
#[must_use]
pub fn sparse_hash(src: &[u8]) -> u64 {
    const PRIME: u64 = 1_099_511_628_211;
    const OFFSET: u64 = 1_469_598_103_934_665_603;
    let mut lane = [OFFSET, OFFSET ^ 1, OFFSET ^ 2, OFFSET ^ 3];
    let block = |lane: &mut [u64; 4], w: &[[u8; 8]]| {
        for (k, h) in lane.iter_mut().enumerate() {
            *h = (*h ^ u64::from_ne_bytes(w[k])).wrapping_mul(PRIME);
            *h = (*h ^ u64::from_ne_bytes(w[k + 4])).wrapping_mul(PRIME);
        }
    };
    let n = src.len();
    let mut at = 0;
    while at + 64 <= n {
        if let Some(ahead) = src.get(at + PREFETCH_BLOCKS * SPARSE_STRIDE) {
            prefetch(ahead);
        }
        block(&mut lane, src[at..at + 64].as_chunks::<8>().0);
        at += SPARSE_STRIDE;
    }
    // The last 64 bytes go through the lanes as one more block: a byte at a time they were
    // 64 dependent multiplies, longer than the rest of a small texture's hash.
    let short = n < 64;
    if !short {
        block(&mut lane, src[n - 64..].as_chunks::<8>().0);
    }
    let mut h =
        lane[0] ^ lane[1].rotate_left(16) ^ lane[2].rotate_left(32) ^ lane[3].rotate_left(48);
    if short {
        for &b in src {
            h = (h ^ u64::from(b)).wrapping_mul(PRIME);
        }
    }
    h
}

#[cfg(test)]
mod tests {
    //! The cases from ps3recomp's `libs/video/tests/test_texture_layout.c`, with the G8B8 order
    //! this runtime uses, and upstream's Y16_X16_FLOAT case.

    use super::*;

    const A: usize = 0;
    const R: usize = 1;
    const G: usize = 2;
    const B: usize = 3;
    const A8R8G8B8: u32 = 0x85;
    const G8B8: u32 = 0x8B;
    const B8: u32 = 0x81;
    const X16: u32 = 0x94;
    const DXT1: u32 = 0x86;
    const LN: u32 = 0x20;

    fn remap(control1: u32, fmt: u32) -> [u8; 4] {
        component_remap(control1, fmt, false)
    }

    #[test]
    fn identity_and_unset() {
        let m = remap(0xAAE4, A8R8G8B8);
        assert_eq!((m[R], m[G], m[B], m[A]), (0, 1, 2, 3));
        assert_eq!(remap(0, A8R8G8B8), m);
        // Packed for D3D12 it is D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING.
        let packed =
            u32::from(m[R]) | u32::from(m[G]) << 3 | u32::from(m[B]) << 6 | u32::from(m[A]) << 9;
        assert_eq!(packed | 1 << 12, 0x1688);
    }

    #[test]
    fn field_order_is_not_reversed() {
        let b1 = remap(0xAA1B, A8R8G8B8);
        assert_eq!(b1, [2, 1, 0, 3]);
        assert_ne!(b1, remap(0xAAE4, A8R8G8B8));
    }

    #[test]
    fn force_zero_and_one() {
        assert_eq!(remap(0x00E4, A8R8G8B8), [REMAP_ZERO; 4]);
        assert_eq!(remap(0x55E4, A8R8G8B8), [REMAP_ONE; 4]);
        let m = remap(0xA1E4, A8R8G8B8);
        assert_eq!(m, [REMAP_ONE, REMAP_ZERO, 1, 2]);
    }

    #[test]
    fn g8b8_lanes() {
        let m = remap(0xAAE4, G8B8);
        assert_eq!((m[A], m[R], m[G], m[B]), (0, 1, 0, 1));
        assert_eq!(remap(0xAAE4, G8B8 | LN), m);
        let old = component_remap(0xAAE4, G8B8, true);
        assert_eq!((old[A], old[R], old[G], old[B]), (1, 0, 1, 0));
        // Fur noise through AAFE: alpha from G, colour from B.
        let fur = remap(0xAAFE, G8B8);
        assert_eq!((fur[A], fur[R]), (0, 1));
    }

    #[test]
    fn one_channel_lanes() {
        assert_eq!(remap(0xAAFF, B8 | LN), [0; 4]);
        assert_eq!(remap(0xAAE4, B8), [REMAP_ONE, 0, 0, 0]);
        assert_eq!(remap(0xAAEE, X16 | LN), [0; 4]);
        assert_eq!(remap(0xAAE4, X16), [REMAP_ONE, 0, 0, 0]);
    }

    #[test]
    fn depth_lanes() {
        for fmt in 0x90..=0x93 {
            assert_eq!(remap(0xA900, fmt | LN | 0x40), [REMAP_ONE, 0, 0, 0]);
            assert_eq!(remap(0xAAE4, fmt), [0; 4]);
        }
        let c = remap(0xA900, A8R8G8B8);
        assert_eq!((c[R], c[A]), (3, REMAP_ONE));
    }

    #[test]
    fn dxt_matches_argb() {
        assert_eq!(remap(0xAAE4, DXT1), remap(0xAAE4, A8R8G8B8));
    }

    #[test]
    fn y16_x16_lanes() {
        let m = remap(0xAAE4, 0x95);
        assert_eq!((m[R], m[G], m[B], m[A]), (0, 1, 0, 1));
        let m = remap(0x0001_AAE4, 0x95);
        assert_eq!((m[R], m[G], m[B], m[A]), (0, 0, 0, 1));
        let m = remap(0xAA4E, 0x95);
        assert_eq!((m[R], m[G], m[B], m[A]), (1, 0, 1, 0));
        let m = remap(0x0001_AA4E, 0x95);
        assert_eq!((m[R], m[G], m[B], m[A]), (1, 1, 1, 0));
    }

    /// sp00nznet/ps3recomp#836: the identity crossbar presents X (resource 1) in R and Y
    /// (resource 0) in G. Through the ARGB lanes R read Y and G read the empty third component.
    #[test]
    fn y16_x16_float_lanes() {
        let m = remap(0xAAE4, 0x9F);
        assert_eq!((m[A], m[R], m[G], m[B]), (0, 1, 0, 1));
        assert_eq!(remap(0xAAE4, 0x9F | LN), m);
    }

    #[test]
    fn sparse_hash_sees_every_sampled_byte() {
        let bytes: Vec<u8> = (0..70_000u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        for n in [64, 65, 2111, 2112, 4096, 65_536, 70_000] {
            let h = sparse_hash(&bytes[..n]);
            let mut b = bytes[..n].to_vec();
            // every byte of every sampled block, and of the tail
            let sampled = (0..n.saturating_sub(63))
                .step_by(SPARSE_STRIDE)
                .flat_map(|at| at..at + 64)
                .chain(n.saturating_sub(64)..n);
            for i in sampled {
                b[i] ^= 0x5A;
                assert_ne!(sparse_hash(&b), h, "{n} bytes, byte {i}");
                b[i] ^= 0x5A;
            }
        }
    }

    #[test]
    fn sparse_hash_sees_words_trade_places() {
        let mut b: Vec<u8> = (0..4096u32).map(|i| (i * 7 + 3) as u8).collect();
        let h = sparse_hash(&b);
        let (w0, w5) = (b[2048..2056].to_vec(), b[2088..2096].to_vec());
        b[2048..2056].copy_from_slice(&w5);
        b[2088..2096].copy_from_slice(&w0);
        assert_ne!(sparse_hash(&b), h);
    }

    #[test]
    fn sparse_hash_sees_the_sampled_bytes_only() {
        let mut b = vec![7u8; 16_384];
        let h = sparse_hash(&b);
        b[100] = 8; // between samples
        assert_eq!(sparse_hash(&b), h);
        b[2048 + 3] = 8; // in a sampled block
        assert_ne!(sparse_hash(&b), h);
        b[2048 + 3] = 7;
        b[16_383] = 9; // the tail
        assert_ne!(sparse_hash(&b), h);
    }
}
