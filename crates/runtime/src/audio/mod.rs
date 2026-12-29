//! The game's sound: cellAudio's ports ([`ports`]) through the mixing thread ([`engine`]) to the
//! host's output ([`device`], or `wasapi` on a Windows build without SDL), and the DualSense's own
//! sounds ([`ds_player`], [`speaker`]). The firmware's calls are `libs/audio/cell.rs`.
//!
//! Here is the mixer's arithmetic: one 256-sample block of a guest port into the stereo mix, then
//! the clip and the splice glide, bit for bit what ps3recomp's `cellAudio.c` did: the same
//! operations in the same order, in f32, with no fused multiply-add.

pub mod cadence;
pub mod cursor;
pub mod device;
pub mod ds_player;
pub mod engine;
pub mod lean;
pub mod live;
pub mod ports;
pub mod ratio;
pub mod resample;
pub mod speaker;
pub mod stretch;
pub mod tap;
#[cfg(windows)]
mod wasapi;
pub mod writer;
pub use ds_player::ffi::*;

/// The console's one sample rate.
pub const RATE: u32 = 48_000;
/// Samples per block, per channel (`CELL_AUDIO_BLOCK_SAMPLES`).
pub const BLOCK: usize = 256;
/// The glide after a jump in the game's ring: 2 ms at 48 kHz.
const GLIDE: usize = 96;

/// A variable's value, as the settings have it now ([`crate::env`]).
pub(crate) fn var(name: &str) -> Option<String> {
    crate::env::value(name.as_bytes()).map(|v| String::from_utf8_lossy(v).into_owned())
}

/// A variable's number; `None` when it is unset or none.
fn var_num<T: std::str::FromStr>(name: &str) -> Option<T> {
    var(name)?.trim().parse().ok()
}

fn var_f32(name: &str) -> Option<f32> {
    var_num(name)
}

/// Adds one block of a port (big-endian f32, `nch` interleaved channels: mono, stereo or 7.1)
/// at `level` to `mix` (host f32 stereo, `2 * BLOCK`). 7.1's centre, LFE, rears and sides fold
/// into both sides. Any other count above 2 plays its first two channels.
pub fn mix_port(mix: &mut [f32], src: &[u8], nch: usize, level: f32) {
    let mix = &mut mix.as_chunks_mut::<2>().0[..BLOCK];
    let samples = &src.as_chunks::<4>().0[..BLOCK * nch.max(1)];
    let at = |s: [u8; 4]| f32::from_be_bytes(s) * level;
    match nch {
        8 => {
            for (out, frame) in mix.iter_mut().zip(samples.as_chunks::<8>().0) {
                let [l, r, center, lfe, rl, rr, sl, sr] = frame.map(at);
                let (center, lfe) = (center * 0.707, lfe * 0.5);
                out[0] += l + (center + lfe + rl * 0.5 + sl * 0.3);
                out[1] += r + (center + lfe + rr * 0.5 + sr * 0.3);
            }
        }
        0 | 1 => {
            for (out, &s) in mix.iter_mut().zip(samples) {
                *out = out.map(|o| o + at(s));
            }
        }
        _ => {
            for (out, frame) in mix.iter_mut().zip(samples.chunks_exact(nch)) {
                out[0] += at(frame[0]);
                out[1] += at(frame[1]);
            }
        }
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
