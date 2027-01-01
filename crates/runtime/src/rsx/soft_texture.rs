//! Formats a GPU may lack, decoded on upload into ones every GPU has.
//!
//! Vulkan makes BC optional, and Mali and PowerVR have none: nearly every texture of a game is BC. 16-bit
//! UNORM is optional too. BC comes out as RGBA8, 4 to 8 times the memory (`g_rsx_tex_expand`).

use super::draw::engine::scale::g_rsx_tex_expand;
use super::vulkan::memory::physical_mb;
use crate::host_ui::g_rsx_tex_quality_floor;
use std::ffi::c_int;
use std::sync::atomic::Ordering::{Relaxed, Release};

/// What a texture is decoded from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum From {
    Bc1,
    Bc2,
    Bc3,
    /// 16-bit UNORM channels, to half floats.
    Unorm16,
}

impl From {
    /// `VK_SOFT_*`.
    const fn new(kind: u32) -> Option<Self> {
        match kind {
            1 => Some(Self::Bc1),
            2 => Some(Self::Bc2),
            3 => Some(Self::Bc3),
            4 => Some(Self::Unorm16),
            _ => None,
        }
    }
}

/// The colours a block chooses from. `four` when the format always has four (BC2, BC3); BC1's fourth
/// is transparent when its first endpoint isn't above its second.
fn palette(block: &[u8], four: bool) -> [[u8; 4]; 4] {
    let ends = [0, 2].map(|i| u16::from_le_bytes([block[i], block[i + 1]]));
    let [a, b] = ends.map(|c| {
        let [r, g, b] = [c >> 11, (c >> 5) & 63, c & 31];
        [
            (r << 3) | (r >> 2),
            (g << 2) | (g >> 4),
            (b << 3) | (b >> 2),
        ]
    });
    let mix = |f: fn(u16, u16) -> u16, alpha: u8| {
        let c: [u8; 3] = std::array::from_fn(|k| f(a[k], b[k]) as u8);
        [c[0], c[1], c[2], alpha]
    };
    let [first, second] = [mix(|a, _| a, 255), mix(|_, b| b, 255)];
    if four || ends[0] > ends[1] {
        let third = mix(|a, b| (2 * a + b + 1) / 3, 255);
        [first, second, third, mix(|a, b| (a + 2 * b + 1) / 3, 255)]
    } else {
        [first, second, mix(|a, b| (a + b).div_ceil(2), 255), [0; 4]]
    }
}

/// BC3's alphas.
fn alphas(block: &[u8]) -> [u8; 8] {
    let [a, b] = [block[0], block[1]].map(u32::from);
    std::array::from_fn(|i| match (i as u32, a > b) {
        (0, _) => a as u8,
        (1, _) => b as u8,
        (i, true) => (((8 - i) * a + (i - 1) * b + 3) / 7) as u8,
        (6, false) => 0,
        (7, false) => 255,
        (i, false) => (((6 - i) * a + (i - 1) * b + 2) / 5) as u8,
    })
}

/// `size` texels as RGBA8 into `out`, from rows of 4x4 blocks `pitch` bytes apart. Rows `src` lacks are
/// left as they were.
fn blocks(from: From, size: [usize; 2], src: &[u8], pitch: usize, out: &mut [u8]) {
    let [w, h] = size;
    let step = if from == From::Bc1 { 8 } else { 16 };
    for (row, line) in src.chunks(pitch).take(h.div_ceil(4)).enumerate() {
        for (column, block) in line.chunks_exact(step).take(w.div_ceil(4)).enumerate() {
            let colours = &block[step - 8..];
            let palette = palette(colours, from != From::Bc1);
            let picks = u32::from_le_bytes([colours[4], colours[5], colours[6], colours[7]]);
            let wide = u64::from_le_bytes(std::array::from_fn(|i| block[i]));
            let alphas = alphas(block);
            for i in 0..16 {
                let [x, y] = [column * 4 + i % 4, row * 4 + i / 4];
                if x >= w || y >= h {
                    continue;
                }
                let mut texel = palette[(picks >> (2 * i)) as usize & 3];
                match from {
                    From::Bc2 => texel[3] = ((wide >> (4 * i)) & 15) as u8 * 17,
                    From::Bc3 => texel[3] = alphas[(wide >> (16 + 3 * i)) as usize & 7],
                    From::Bc1 | From::Unorm16 => {}
                }
                out[(y * w + x) * 4..][..4].copy_from_slice(&texel);
            }
        }
    }
}

/// `v / 65535` as a half float, to the nearest and to even between two.
fn half(v: u16) -> u16 {
    let f = f32::from(v) / 65535.0;
    // Halves below 2^-14 are multiples of 2^-24.
    if f < 1.0 / 16384.0 {
        return (f * 16_777_216.0).round_ties_even() as u16;
    }
    let bits = f.to_bits() - ((127 - 15) << 23);
    let (kept, rest) = (bits >> 13, bits & 0x1FFF);
    (kept + u32::from(rest > 0x1000 || (rest == 0x1000 && kept & 1 != 0))) as u16
}

/// Rows of `row` bytes of 16-bit channels, `pitch` apart in `src`.
fn unorm16(row: usize, src: &[u8], pitch: usize, out: &mut [u8]) {
    for (line, out) in src.chunks(pitch).zip(out.chunks_exact_mut(row)) {
        for (v, out) in line.as_chunks().0.iter().zip(out.as_chunks_mut().0) {
            *out = half(u16::from_ne_bytes(*v)).to_ne_bytes();
        }
    }
}

/// `void rsx_soft_textures(int on)`: whether BC is decoded. Then textures take about five times the
/// memory, and high quality's full levels are for the rare phone with it to spare.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_soft_textures(on: c_int) {
    g_rsx_tex_expand.store(if on == 0 { 1 } else { 5 }, Relaxed);
    if on == 0 {
        return;
    }
    eprintln!("[RSX vulkan] no BC textures: decoding them on upload (more texture memory)");
    let high = std::env::var("APH_TEX_QUALITY").map_or(true, |q| q == "high");
    if high && (1..11_000).contains(&physical_mb()) {
        g_rsx_tex_quality_floor.store(1, Release);
    }
}

/// `void rsx_soft_decode(u32 kind, u32 w, u32 h, const void* src, u32 pitch, u32 rows, void* out, size_t
/// size)`: a level of `kind` (`VK_SOFT_*`) into `out`, tightly packed: RGBA8 for BC, half floats for
/// 16-bit channels, whose `size` says how many.
///
/// # Safety
/// `src` is `rows` rows, `pitch` apart, and `out` `size` writable bytes apart from it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_soft_decode(
    kind: u32,
    w: u32,
    h: u32,
    src: *const u8,
    pitch: u32,
    rows: u32,
    out: *mut u8,
    size: usize,
) {
    let (Some(from), false) = (From::new(kind), w == 0 || h == 0 || pitch == 0) else {
        return;
    };
    let [w, h, pitch, rows] = [w, h, pitch, rows].map(|n| n as usize);
    // The last row may end before its pitch does.
    let row = match from {
        From::Bc1 => w.div_ceil(4) * 8,
        From::Bc2 | From::Bc3 => w.div_ceil(4) * 16,
        From::Unorm16 => size / h,
    };
    if rows == 0 || pitch < row || row == 0 {
        return;
    }
    // SAFETY: the caller's contract.
    let (src, out) = unsafe {
        (
            std::slice::from_raw_parts(src, (rows - 1) * pitch + row),
            std::slice::from_raw_parts_mut(out, size),
        )
    };
    if from == From::Unorm16 {
        unorm16(row, src, pitch, out);
    } else if size >= w * h * 4 {
        blocks(from, [w, h], src, pitch, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Red, then blue; texel i picks colour i % 4.
    const COLOURS: [u8; 8] = [0x00, 0xF8, 0x1F, 0x00, 0xE4, 0xE4, 0xE4, 0xE4];

    fn decoded(kind: u32, w: u32, h: u32, src: &[u8], pitch: u32) -> Vec<u8> {
        let mut out = vec![9; (w * h * 4) as usize];
        let rows = h.div_ceil(4);
        // SAFETY: `src` holds the rows.
        unsafe {
            rsx_soft_decode(
                kind,
                w,
                h,
                src.as_ptr(),
                pitch,
                rows,
                out.as_mut_ptr(),
                out.len(),
            )
        };
        out
    }

    #[test]
    fn a_blocks_colours_are_its_ends_and_thirds() {
        let out = decoded(1, 4, 4, &COLOURS, 8);
        let row = [
            [255, 0, 0, 255],
            [0, 0, 255, 255],
            [170, 0, 85, 255],
            [85, 0, 170, 255],
        ];
        assert_eq!(out[..16], *row.as_flattened());
        assert_eq!(out[48..], *row.as_flattened());
        // The lower end first: half way, and nothing.
        let mut other = COLOURS;
        other[..4].copy_from_slice(&[0x1F, 0x00, 0x00, 0xF8]);
        let out = decoded(1, 4, 4, &other, 8);
        assert_eq!(out[8..16], [128, 0, 128, 255, 0, 0, 0, 0]);
    }

    #[test]
    fn alpha_is_four_bits_or_between_two_ends() {
        let mut block = [0x10; 16];
        block[8..].copy_from_slice(&COLOURS);
        let out = decoded(2, 4, 4, &block, 16);
        assert_eq!([out[3], out[7]], [0, 17]);
        let mut block = [0; 16];
        block[..8].copy_from_slice(&[240, 30, 0b10_001_000, 0b1, 0, 0, 0, 0]);
        block[8..].copy_from_slice(&COLOURS);
        let out = decoded(3, 4, 4, &block, 16);
        // Picks 0, 1, 6 (binary 110 across two bytes), 0.
        assert_eq!([out[3], out[7], out[11], out[15]], [240, 30, 90, 240]);
        block[..2].copy_from_slice(&[30, 240]);
        assert_eq!(decoded(3, 4, 4, &block, 16)[11], 0);
    }

    #[test]
    fn a_level_smaller_than_a_block_takes_its_part() {
        assert_eq!(
            decoded(1, 2, 1, &COLOURS, 8),
            [255, 0, 0, 255, 0, 0, 255, 255]
        );
        // Two rows of blocks, with room between them.
        let mut two = [0; 20];
        two[..8].copy_from_slice(&COLOURS);
        two[12..].copy_from_slice(&COLOURS);
        let out = decoded(1, 1, 5, &two, 12);
        assert_eq!(out[16..], [255, 0, 0, 255]);
    }

    #[test]
    fn halves_are_the_nearest() {
        assert_eq!(
            [0, 1, 32768, 65534, 65535].map(half),
            [0, 0x0100, 0x3800, 0x3C00, 0x3C00]
        );
        let value = |h: u16| {
            let (e, m) = (i32::from(h >> 10), f64::from(h & 0x3FF));
            if e == 0 {
                m / 16_777_216.0
            } else {
                (1.0 + m / 1024.0) * 2.0_f64.powi(e - 15)
            }
        };
        for v in 0..=u16::MAX {
            let (h, want) = (half(v), f64::from(f32::from(v) / 65535.0));
            let off = |h: u16| (value(h) - want).abs();
            assert!(
                off(h) <= off(h + 1) && (h == 0 || off(h) <= off(h - 1)),
                "{v}"
            );
        }
    }
}
