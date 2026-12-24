//! Stereo `f32` linear resampler between the guest mixer rate (typically 48 kHz) and the host
//! audio device's native rate (for example 44.1 kHz on Bluetooth headphones).

/// Stereo interleaved `f32` resampler (`in_rate` Hz to `out_rate` Hz).
///
/// Maintains fractional phase and the previous block's final frame so consecutive blocks resample
/// seamlessly with no boundary discontinuity.
#[derive(Clone, Debug)]
pub struct Resampler {
    in_rate: u32,
    out_rate: u32,
    /// Fractional position in `[prev, input[0], ..., input[n - 1]]`.
    /// Starts at `1.0` so the very first output frame reads `input[0]` with zero startup lag.
    phase: f64,
    /// Last stereo frame of the previous input block.
    prev: [f32; 2],
}

impl Resampler {
    /// Creates a resampler converting `in_rate` Hz stereo audio to `out_rate` Hz.
    #[must_use]
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        Self {
            in_rate: in_rate.max(1),
            out_rate: out_rate.max(1),
            phase: 1.0,
            prev: [0.0, 0.0],
        }
    }

    /// Input sample rate in Hz.
    #[must_use]
    pub const fn in_rate(&self) -> u32 {
        self.in_rate
    }

    /// Output sample rate in Hz.
    #[must_use]
    pub const fn out_rate(&self) -> u32 {
        self.out_rate
    }

    /// Whether input and output rates match (no interpolation required).
    #[must_use]
    pub const fn is_passthrough(&self) -> bool {
        self.in_rate == self.out_rate
    }

    /// Resamples interleaved stereo `f32` frames into `out` (replacing its contents).
    /// Returns the number of output stereo frames written.
    pub fn process(&mut self, stereo: &[f32], out: &mut Vec<f32>) -> usize {
        out.clear();
        let frames = stereo.len() / 2;
        if frames == 0 {
            return 0;
        }
        let last = [stereo[(frames - 1) * 2], stereo[(frames - 1) * 2 + 1]];
        if self.is_passthrough() {
            out.extend_from_slice(&stereo[..frames * 2]);
            self.prev = last;
            return frames;
        }

        let step = f64::from(self.in_rate) / f64::from(self.out_rate);
        #[allow(clippy::cast_precision_loss)]
        let limit = frames as f64;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let est_frames = ((limit / step).ceil() as usize).saturating_add(2);
        out.reserve(est_frames.saturating_mul(2));

        let sample = |k: usize| -> [f32; 2] {
            if k == 0 {
                self.prev
            } else {
                let base = (k - 1) * 2;
                [stereo[base], stereo[base + 1]]
            }
        };

        while self.phase < limit {
            let idx = self.phase.floor();
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let i = (idx as usize).min(frames - 1);
            #[allow(clippy::cast_possible_truncation)]
            let frac = (self.phase - idx) as f32;
            let a = sample(i);
            let b = sample(i + 1);
            out.push(a[0] + (b[0] - a[0]) * frac);
            out.push(a[1] + (b[1] - a[1]) * frac);
            self.phase += step;
        }

        self.phase -= limit;
        self.prev = last;
        out.len() / 2
    }
}

/// Converts `device_frames` queued at `out_rate` Hz back to equivalent frames at `in_rate` Hz,
/// rounded to the nearest frame.
#[must_use]
pub fn to_input_frames(device_frames: u32, in_rate: u32, out_rate: u32) -> u32 {
    if in_rate == out_rate || out_rate == 0 {
        return device_frames;
    }
    let num = u64::from(device_frames)
        .saturating_mul(u64::from(in_rate))
        .saturating_add(u64::from(out_rate) / 2);
    u32::try_from(num / u64::from(out_rate)).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passthrough_copies_exact_samples() {
        let mut r = Resampler::new(48_000, 48_000);
        assert!(r.is_passthrough());
        let input = [0.25f32, -0.5, 0.75, -1.0, 0.125]; // trailing odd sample ignored
        let mut out = Vec::new();
        let n = r.process(&input, &mut out);
        assert_eq!(n, 2);
        assert_eq!(out, [0.25, -0.5, 0.75, -1.0]);
    }

    #[test]
    fn empty_or_single_sample_input_is_a_noop() {
        let mut r = Resampler::new(48_000, 44_100);
        let mut out = vec![1.0f32; 4];
        assert_eq!(r.process(&[], &mut out), 0);
        assert!(out.is_empty());
        assert_eq!(r.process(&[0.5], &mut out), 0);
        assert!(out.is_empty());
    }

    #[test]
    fn downsampling_48k_to_44k1_preserves_rate_and_waveform_across_blocks() {
        let mut r = Resampler::new(48_000, 44_100);
        assert!(!r.is_passthrough());
        let freq = 440.0_f64;
        let block_frames = 256usize;
        let total_blocks = 375usize; // 2 seconds at 48 kHz (96_000 input frames)
        let mut out = Vec::new();
        let mut all_left = Vec::new();
        let mut all_right = Vec::new();

        for b in 0..total_blocks {
            let mut input = Vec::with_capacity(block_frames * 2);
            for i in 0..block_frames {
                #[allow(clippy::cast_precision_loss)]
                let t = (b * block_frames + i) as f64 / 48_000.0;
                #[allow(clippy::cast_possible_truncation)]
                let s = (std::f64::consts::TAU * freq * t).sin() as f32;
                input.push(s);
                input.push(-s);
            }
            r.process(&input, &mut out);
            for frame in out.as_chunks::<2>().0 {
                all_left.push(frame[0]);
                all_right.push(frame[1]);
            }
        }

        // Two seconds at 44.1 kHz = 88_200 frames (within 1 frame of exact).
        let diff = all_left.len().abs_diff(88_200);
        assert!(diff <= 1, "expected ~88200 frames, got {}", all_left.len());

        // Check accuracy against the analytical 440 Hz sine wave, including across block boundaries.
        let mut max_err = 0.0_f32;
        for (k, (&l, &ri)) in all_left.iter().zip(&all_right).enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let t = k as f64 / 44_100.0;
            #[allow(clippy::cast_possible_truncation)]
            let want = (std::f64::consts::TAU * freq * t).sin() as f32;
            max_err = max_err.max((l - want).abs()).max((ri + want).abs());
        }
        assert!(
            max_err < 2e-3,
            "max interpolation error too high: {max_err}"
        );
    }

    #[test]
    fn upsampling_48k_to_96k_doubles_frame_count() {
        let mut r = Resampler::new(48_000, 96_000);
        let mut out = Vec::new();
        let mut total = 0usize;
        let block = vec![0.5f32; 256 * 2];
        for _ in 0..10 {
            total += r.process(&block, &mut out);
            assert!(out.iter().all(|&v| (v - 0.5).abs() < 1e-6));
        }
        // First block starts at phase 1.0 over [0..256), producing 510 frames; each subsequent
        // block produces 512 frames -> 5118 frames total (within 2 of 5120).
        assert!(total.abs_diff(5120) <= 2, "got {total}");
    }

    #[test]
    fn queued_frame_conversion_round_trips_44k1_and_96k() {
        assert_eq!(to_input_frames(2048, 48_000, 48_000), 2048);
        assert_eq!(to_input_frames(235, 48_000, 44_100), 256);
        assert_eq!(to_input_frames(1882, 48_000, 44_100), 2048);
        assert_eq!(to_input_frames(512, 48_000, 96_000), 256);
        assert_eq!(to_input_frames(100, 48_000, 0), 100);
    }
}
