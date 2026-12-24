//! cellAudio's mixer arithmetic: one 256-sample block of each guest port into the stereo
//! mix, then the clip and the splice glide (ps3recomp `libs/audio/cellAudio.c`,
//! `audio_mix_one_block`). Bit for bit what the C did: the same operations in the same order,
//! in f32, with no fused multiply-add.
//!
//! The ring cursor's search is in [`cursor`]; the rest of the port bookkeeping (the diagnostics,
//! the locks) stays in the C for now.

pub mod cadence;
pub mod cursor;
pub mod device;
pub mod lean;
pub mod ratio;
pub mod resample;
pub mod stretch;
pub use cursor::ffi::*;
pub use device::ffi::*;
pub use lean::ffi::*;
pub use stretch::ffi::*;

use std::ffi::c_int;

/// Samples per block, per channel (`CELL_AUDIO_BLOCK_SAMPLES`).
pub const BLOCK: usize = 256;
/// The glide after a jump in the game's ring: 2 ms at 48 kHz.
const GLIDE: usize = 96;

#[inline]
fn be(src: &[u8], i: usize) -> f32 {
    f32::from_be_bytes([src[i * 4], src[i * 4 + 1], src[i * 4 + 2], src[i * 4 + 3]])
}

/// Adds one block of a port (big-endian f32, `nch` interleaved channels: mono, stereo or 7.1)
/// at `level` to `mix` (host f32 stereo, `2 * BLOCK`). 7.1's centre, LFE, rears and sides fold
/// into both sides. Any other count above 2 plays its first two channels.
pub fn mix_port(mix: &mut [f32], src: &[u8], nch: usize, level: f32) {
    debug_assert!(mix.len() >= 2 * BLOCK && src.len() >= 4 * BLOCK * nch.max(1));
    for s in 0..BLOCK {
        let (mut left, mut right);
        if nch >= 2 {
            left = be(src, s * nch) * level;
            right = be(src, s * nch + 1) * level;
        } else {
            left = be(src, s) * level;
            right = left;
        }
        if nch == 8 {
            let center = be(src, s * 8 + 2) * level * 0.707;
            let lfe = be(src, s * 8 + 3) * level * 0.5;
            let rl = be(src, s * 8 + 4) * level * 0.5;
            let rr = be(src, s * 8 + 5) * level * 0.5;
            let sl = be(src, s * 8 + 6) * level * 0.3;
            let sr = be(src, s * 8 + 7) * level * 0.3;
            left += center + lfe + rl + sl;
            right += center + lfe + rr + sr;
        }
        mix[s * 2] += left;
        mix[s * 2 + 1] += right;
    }
}

/// Clips the mix to [-1, 1] (NaN passes, as before), glides from `last` into it over 2 ms when
/// `splice`, and leaves its last frame in `last`.
pub fn finish(mix: &mut [f32], splice: bool, last: &mut [f32; 2]) {
    for v in mix[..2 * BLOCK].iter_mut() {
        *v = v.clamp(-1.0, 1.0); // NaN stays NaN, as the C's two compares left it
    }
    if splice {
        for i in 0..GLIDE {
            let g = i as f32 / GLIDE as f32;
            mix[i * 2] = mix[i * 2] * g + last[0] * (1.0 - g);
            mix[i * 2 + 1] = mix[i * 2 + 1] * g + last[1] * (1.0 - g);
        }
    }
    *last = [mix[(BLOCK - 1) * 2], mix[(BLOCK - 1) * 2 + 1]];
}

/// `void ps3_audio_mix_port(float* mix, const float* src_be, uint32_t nch, float level)`:
/// [`mix_port`].
///
/// # Safety
///
/// `mix` holds `2 * 256` floats and `src_be` `256 * nch` (any alignment); they don't overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ps3_audio_mix_port(
    mix: *mut f32,
    src_be: *const u8,
    nch: u32,
    level: f32,
) {
    if mix.is_null() || src_be.is_null() || nch == 0 {
        return;
    }
    let nch = nch as usize;
    // SAFETY: the caller's contract.
    let (mix, src) = unsafe {
        (
            std::slice::from_raw_parts_mut(mix, 2 * BLOCK),
            std::slice::from_raw_parts(src_be, 4 * BLOCK * nch),
        )
    };
    mix_port(mix, src, nch, level);
}

/// `void ps3_audio_finish_block(float* mix, int splice, float last[2])`: [`finish`].
///
/// # Safety
///
/// `mix` holds `2 * 256` floats and `last` two.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ps3_audio_finish_block(mix: *mut f32, splice: c_int, last: *mut f32) {
    if mix.is_null() || last.is_null() {
        return;
    }
    // SAFETY: the caller's contract.
    let (mix, last) = unsafe {
        (
            std::slice::from_raw_parts_mut(mix, 2 * BLOCK),
            &mut *(last as *mut [f32; 2]),
        )
    };
    finish(mix, splice != 0, last);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(nch: usize, f: impl Fn(usize) -> f32) -> Vec<u8> {
        (0..BLOCK * nch).flat_map(|i| f(i).to_be_bytes()).collect()
    }

    #[test]
    fn stereo_and_mono() {
        let mut mix = vec![0.0f32; 2 * BLOCK];
        mix_port(
            &mut mix,
            &block(2, |i| if i % 2 == 0 { 0.5 } else { -0.25 }),
            2,
            0.5,
        );
        assert_eq!((mix[0], mix[1]), (0.25, -0.125));
        mix_port(&mut mix, &block(1, |_| 0.1), 1, 1.0);
        assert_eq!((mix[2], mix[3]), (0.25 + 0.1, -0.125 + 0.1));
    }

    #[test]
    fn seven_one_folds_down() {
        let mut mix = vec![0.0f32; 2 * BLOCK];
        mix_port(&mut mix, &block(8, |i| (i % 8 + 1) as f32 * 0.01), 8, 1.0);
        let c = 0.03f32 * 0.707;
        let l = 0.01 + (c + 0.04 * 0.5 + 0.05 * 0.5 + 0.07 * 0.3);
        assert_eq!(mix[0].to_bits(), l.to_bits());
    }

    #[test]
    fn clips_glides_and_keeps_the_last_frame() {
        let mut mix = vec![2.0f32; 2 * BLOCK];
        mix[5] = -3.0;
        mix[7] = f32::NAN;
        let mut last = [0.5, -0.5];
        finish(&mut mix, false, &mut last);
        assert_eq!((mix[0], mix[5]), (1.0, -1.0));
        assert!(mix[7].is_nan());
        assert_eq!(last, [1.0, 1.0]);
        let mut mix = vec![1.0f32; 2 * BLOCK];
        let mut last = [0.0, 0.0];
        finish(&mut mix, true, &mut last);
        assert_eq!((mix[0], mix[2]), (0.0, 1.0 / 96.0));
        assert_eq!(mix[2 * GLIDE], 1.0);
    }
}
