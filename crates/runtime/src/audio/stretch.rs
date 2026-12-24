//! Pitch-preserving time stretch for the audio output (WSOLA), in place of ps3recomp's
//! `libs/audio/audio_stretch.h`.
//!
//! A host that can't make the 187.5 blocks a second a PS3's SPU always makes has no sound for
//! the difference, and playing what there is with silence between crackles. Here the sound plays
//! a little longer instead, at the same pitch. With nothing to stretch (a stall) it carries on
//! from the sound just played, and fades out if that goes on.
//!
//! Overlap-add of 1024-sample periodic Hann frames every 512 samples. At ratio 1 a frame follows
//! the last exactly and the sum is the input. Otherwise each frame is taken near where the ratio
//! says, at the spot that best continues the last one, so waveforms line up in the overlap (no
//! comb filtering, no clicks).
//!
//! What changed from the C: the search scores every candidate on every sample (the C compared
//! every 4th sample at every 4th offset, then refined) against a contiguous copy of the window,
//! with each candidate's energy from a running sum and the dot products in eight lanes the
//! compiler vectorises. Better matches for about the same work. Output is not bit for bit the
//! C's once the ratio leaves 1.
//!
//! One thread only. No allocation after [`Stretch::new`].

/// Samples per channel in a frame: 21 ms at 48 kHz.
pub const FRAME: usize = 1024;
/// Output per step.
pub const HOP: usize = 512;
/// How far a frame may move each way: 6 ms.
const SEARCH: u64 = 288;
/// Input kept, played and not: 680 ms.
const RING: usize = 32768;
const MASK: u64 = RING as u64 - 1;
/// No new input for this many steps (85 ms): fade out.
const FADE_STEPS: u32 = 8;
/// Coarse search stride, then a refine around the best.
const COARSE: u64 = 2;

/// Counters for the output's 30 s report.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Stats {
    pub dry_steps: u64,
    pub stretched_steps: u64,
    pub steps: u64,
    pub fades: u64,
    /// Input frames the read position moved on (what was played, at ratio 1).
    pub advanced: u64,
    /// Steps whose read position had fallen out of the ring's safe past and was pulled up to it.
    pub lagged: u64,
}

pub struct Stretch {
    ring: Box<[f32]>, // stereo input, RING frames
    mono: Box<[f32]>, // L + R of the same, for the search
    win: Box<[f32]>,
    ola: Box<[f32]>, // output being summed, FRAME stereo frames
    out: Box<[f32]>, // a finished hop
    out_pos: usize,  // frames of `out` already taken; HOP = none left
    wr: u64,         // input frames ever written
    a_prev: u64,     // where the last frame came from
    nom: f64,        // where the ratio says the next frame comes from
    ratio: f64,      // output time / input time
    gain: f32,       // the fade, 0..1
    dry: u32,        // steps with no new input
    wr_seen: u64,
    started: bool,
    // The search's scratch: the target hop, the candidate window and its running energy.
    target: Box<[f32]>,
    window: Box<[f32]>,
    energy: Box<[f64]>,
    pub stats: Stats,
}

impl Default for Stretch {
    fn default() -> Self {
        Self::new()
    }
}

/// Eight-lane dot product: the lanes let the compiler use vector registers (f32 adds don't
/// reassociate on their own).
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (x, y) in ca.iter().zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

impl Stretch {
    pub fn new() -> Self {
        let win = (0..FRAME)
            .map(|i| {
                (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / FRAME as f64).cos()) as f32
            })
            .collect();
        let span = (2 * SEARCH) as usize + HOP + 1;
        Self {
            ring: vec![0.0; RING * 2].into_boxed_slice(),
            mono: vec![0.0; RING].into_boxed_slice(),
            win,
            ola: vec![0.0; FRAME * 2].into_boxed_slice(),
            out: vec![0.0; HOP * 2].into_boxed_slice(),
            out_pos: HOP,
            wr: 0,
            a_prev: 0,
            nom: 0.0,
            ratio: 1.0,
            gain: 1.0,
            dry: 0,
            wr_seen: 0,
            started: false,
            target: vec![0.0; HOP].into_boxed_slice(),
            window: vec![0.0; span].into_boxed_slice(),
            energy: vec![0.0; span + 1].into_boxed_slice(),
            stats: Stats::default(),
        }
    }

    pub fn reset(&mut self) {
        self.ring.fill(0.0);
        self.mono.fill(0.0);
        self.ola.fill(0.0);
        self.out.fill(0.0);
        self.out_pos = HOP;
        self.wr = 0;
        self.a_prev = 0;
        self.nom = 0.0;
        self.ratio = 1.0;
        self.gain = 1.0;
        self.dry = 0;
        self.wr_seen = 0;
        self.started = false;
        self.stats = Stats::default();
    }

    /// Frames per channel waiting to be played, in time as they will sound at ratio 1.
    pub fn level(&self) -> f64 {
        if !self.started {
            return self.wr as f64;
        }
        (self.wr as f64 - self.nom).max(0.0) + (HOP - self.out_pos) as f64
    }

    /// Interleaved stereo input.
    pub fn push(&mut self, stereo: &[f32]) {
        for f in stereo.as_chunks::<2>().0 {
            let w = (self.wr & MASK) as usize;
            self.ring[w * 2] = f[0];
            self.ring[w * 2 + 1] = f[1];
            self.mono[w] = f[0] + f[1];
            self.wr += 1;
        }
    }

    /// Output time over input time; within 0.2% of 1 is 1 (no search, the input untouched).
    pub fn set_ratio(&mut self, r: f64) {
        self.ratio = if (r - 1.0).abs() < 0.002 || !r.is_finite() || r <= 0.0 {
            1.0
        } else {
            r
        };
    }

    /// Copies `n` mono frames from `at` into `dst`, across the ring's end.
    fn mono_span(mono: &[f32], at: u64, dst: &mut [f32]) {
        let start = (at & MASK) as usize;
        let first = dst.len().min(RING - start);
        dst[..first].copy_from_slice(&mono[start..start + first]);
        let rest = dst.len() - first;
        dst[first..].copy_from_slice(&mono[..rest]);
    }

    /// The candidate in `lo..=hi` whose next HOP frames best continue those at `natural`
    /// (normalised cross-correlation).
    fn search(&mut self, lo: u64, hi: u64, natural: u64) -> u64 {
        let n = (hi - lo) as usize;
        let span = n + HOP;
        Self::mono_span(&self.mono, natural, &mut self.target);
        Self::mono_span(&self.mono, lo, &mut self.window[..span]);
        self.energy[0] = 0.0;
        for i in 0..span {
            let x = f64::from(self.window[i]);
            self.energy[i + 1] = self.energy[i] + x * x;
        }
        // The target's own energy is the same for every candidate: compare dot / sqrt(energy).
        let score = |p: usize, window: &[f32], energy: &[f64], target: &[f32]| -> f64 {
            let e = (energy[p + HOP] - energy[p]).max(1e-9);
            f64::from(dot(&window[p..p + HOP], target)) / e.sqrt()
        };
        let (mut best, mut at) = (f64::NEG_INFINITY, 0usize);
        let mut p = 0usize;
        while p <= n {
            let s = score(p, &self.window, &self.energy, &self.target);
            if s > best {
                best = s;
                at = p;
            }
            p += COARSE as usize;
        }
        let (r0, r1) = (
            at.saturating_sub(COARSE as usize - 1),
            (at + COARSE as usize - 1).min(n),
        );
        for p in r0..=r1 {
            let s = score(p, &self.window, &self.energy, &self.target);
            if s > best {
                best = s;
                at = p;
            }
        }
        lo + at as u64
    }

    /// Sums in the next frame and finishes a hop. False if the input hasn't filled the first
    /// frame yet.
    fn step(&mut self) -> bool {
        if !self.started {
            if self.wr < FRAME as u64 {
                return false;
            }
            self.started = true;
            self.a_prev = self.wr - FRAME as u64;
            self.nom = self.a_prev as f64;
        } else {
            let natural = self.a_prev + HOP as u64;
            let newest = self.wr - FRAME as u64; // the last whole frame
            // The past that is still safely in the ring.
            let keep = (RING - FRAME * 2) as u64;
            let oldest = self.wr.saturating_sub(keep);
            let a = if self.ratio == 1.0 && natural <= newest && natural >= oldest {
                self.nom = natural as f64; // exact: no search, the sound unchanged
                natural
            } else {
                self.nom += HOP as f64 / self.ratio;
                if self.nom < oldest as f64 {
                    self.stats.lagged += 1;
                }
                // Ran out: no debt, reuse what was played.
                self.nom = self.nom.clamp(oldest as f64, newest as f64);
                let c = self.nom as u64;
                let mut lo = if c > oldest + SEARCH {
                    c - SEARCH
                } else {
                    oldest
                };
                let hi = (c + SEARCH).min(newest);
                // Dry, a frame right behind the last would repeat it: look further back so the
                // loop is at least a period long.
                if c == newest && lo + SEARCH * 2 > hi {
                    lo = if hi > oldest + SEARCH * 2 {
                        hi - SEARCH * 2
                    } else {
                        oldest
                    };
                }
                self.stats.stretched_steps += 1;
                if lo >= hi {
                    c.min(newest)
                } else {
                    self.search(lo, hi, natural)
                }
            };
            self.stats.advanced += a.saturating_sub(self.a_prev);
            self.a_prev = a;
        }
        // The fade: only a real stall, not a slow writer.
        self.stats.steps += 1;
        if self.wr == self.wr_seen {
            self.dry += 1;
            self.stats.dry_steps += 1;
        } else {
            self.dry = 0;
        }
        self.wr_seen = self.wr;
        let want = if self.dry >= FADE_STEPS { 0.0f32 } else { 1.0 };
        if want == 0.0 && self.gain > 0.0 {
            self.stats.fades += 1;
        }
        for i in 0..FRAME {
            let w = ((self.a_prev + i as u64) & MASK) as usize;
            self.ola[i * 2] += self.win[i] * self.ring[w * 2];
            self.ola[i * 2 + 1] += self.win[i] * self.ring[w * 2 + 1];
        }
        let dg = (want - self.gain) / HOP as f32 * 2.0; // a whole fade takes 5 ms
        let mut g = self.gain;
        for i in 0..HOP {
            if (dg > 0.0 && g < want) || (dg < 0.0 && g > want) {
                g += dg;
                if (dg > 0.0 && g > want) || (dg < 0.0 && g < want) {
                    g = want;
                }
            }
            self.out[i * 2] = self.ola[i * 2] * g;
            self.out[i * 2 + 1] = self.ola[i * 2 + 1] * g;
        }
        self.gain = g;
        self.ola.copy_within(HOP * 2.., 0);
        self.ola[HOP * 2..].fill(0.0);
        self.out_pos = 0;
        true
    }

    /// Fills `stereo` (interleaved) with output. False, and nothing written, only before the
    /// first frame; a stall after it pads with silence.
    pub fn pull(&mut self, stereo: &mut [f32]) -> bool {
        let n = stereo.len() / 2;
        let mut got = 0;
        while got < n {
            if self.out_pos >= HOP && !self.step() {
                if got == 0 {
                    return false;
                }
                stereo[got * 2..n * 2].fill(0.0);
                return true;
            }
            let k = (HOP - self.out_pos).min(n - got);
            stereo[got * 2..(got + k) * 2]
                .copy_from_slice(&self.out[self.out_pos * 2..(self.out_pos + k) * 2]);
            self.out_pos += k;
            got += k;
        }
        true
    }
}

pub mod ffi {
    //! The C side, for `libs/audio/audio_stretch.h`.
    use super::{Stats, Stretch};
    use std::ffi::c_int;

    /// `void* ps3_ast_new(void)`: a stretcher, never null (allocation failure aborts).
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_ast_new() -> *mut Stretch {
        Box::into_raw(Box::new(Stretch::new()))
    }

    /// # Safety
    /// `s` is null or from [`ps3_ast_new`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ps3_ast_reset(s: *mut Stretch) {
        // SAFETY: the caller's contract.
        if let Some(s) = unsafe { s.as_mut() } {
            s.reset();
        }
    }

    /// # Safety
    /// `s` is null or from [`ps3_ast_new`]; `stereo` holds `2 * n` floats.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ps3_ast_push(s: *mut Stretch, stereo: *const f32, n: u32) {
        // SAFETY: the caller's contract.
        if let (Some(s), false) = (unsafe { s.as_mut() }, stereo.is_null()) {
            s.push(unsafe { std::slice::from_raw_parts(stereo, n as usize * 2) });
        }
    }

    /// # Safety
    /// `s` is null or from [`ps3_ast_new`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ps3_ast_set_ratio(s: *mut Stretch, r: f64) {
        // SAFETY: the caller's contract.
        if let Some(s) = unsafe { s.as_mut() } {
            s.set_ratio(r);
        }
    }

    /// # Safety
    /// `s` is null or from [`ps3_ast_new`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ps3_ast_level(s: *const Stretch) -> f64 {
        // SAFETY: the caller's contract.
        unsafe { s.as_ref() }.map_or(0.0, Stretch::level)
    }

    /// 1 with `2 * n` floats of output in `stereo`, 0 (nothing written) before the first frame.
    ///
    /// # Safety
    /// `s` is null or from [`ps3_ast_new`]; `stereo` holds `2 * n` floats.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ps3_ast_pull(s: *mut Stretch, stereo: *mut f32, n: u32) -> c_int {
        // SAFETY: the caller's contract.
        match (unsafe { s.as_mut() }, stereo.is_null()) {
            (Some(s), false) => {
                s.pull(unsafe { std::slice::from_raw_parts_mut(stereo, n as usize * 2) }) as c_int
            }
            _ => 0,
        }
    }

    /// Copies the report counters to `out`.
    ///
    /// # Safety
    /// `s` is null or from [`ps3_ast_new`]; `out` is null or points at a `Stats`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ps3_ast_stats(s: *const Stretch, out: *mut Stats) {
        // SAFETY: the caller's contract.
        if let (Some(s), Some(out)) = (unsafe { s.as_ref() }, unsafe { out.as_mut() }) {
            *out = s.stats;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(n: usize, start: usize, hz: f32) -> Vec<f32> {
        (start..start + n)
            .flat_map(|i| {
                let v = 0.5 * (2.0 * std::f32::consts::PI * hz * i as f32 / 48_000.0).sin();
                [v, -v]
            })
            .collect()
    }

    #[test]
    fn ratio_one_plays_the_input() {
        let mut s = Stretch::new();
        let input = sine(48_000, 0, 440.0);
        let mut out = vec![0.0f32; 256 * 2];
        let mut played = Vec::new();
        for block in input.chunks(256 * 2) {
            s.push(block);
            if s.pull(&mut out) {
                played.extend_from_slice(&out);
            }
        }
        // The first hop is the first frame's rising half; after it, the input exactly (to
        // rounding). The last short block (48000 isn't a whole number of blocks) leaves the
        // final step without a whole frame, which it stretches: stop before it.
        let (skip, end) = (HOP * 2, played.len().min(input.len()) - FRAME * 4);
        for (i, (&o, &x)) in played[skip..end].iter().zip(&input[skip..end]).enumerate() {
            assert!(
                (o - x).abs() < 1e-6,
                "frame {} off by {}",
                i / 2 + HOP,
                o - x
            );
        }
        assert!(s.stats.stretched_steps <= 1, "{:?}", s.stats);
    }

    #[test]
    fn a_slow_writer_is_stretched_without_clicks_or_fades() {
        let mut s = Stretch::new();
        s.set_ratio(1.5);
        let (mut fed, mut out) = (0usize, vec![0.0f32; 256 * 2]);
        let mut played = Vec::new();
        for k in 0..600 {
            // Two blocks in for every three out.
            if k % 3 != 2 {
                s.push(&sine(256, fed, 440.0));
                fed += 256;
            }
            if s.pull(&mut out) {
                played.extend_from_slice(&out);
            }
        }
        assert_eq!(s.stats.fades, 0);
        assert!(s.stats.stretched_steps > 100);
        // A 440 Hz sine at 0.5 moves at most 0.029 a sample; a seam would jump.
        let left: Vec<f32> = played.iter().step_by(2).copied().skip(HOP * 2).collect();
        let worst = left
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 0.06, "worst step {worst}");
    }

    #[test]
    fn a_stall_fades_out() {
        let mut s = Stretch::new();
        s.push(&sine(4096, 0, 220.0));
        let mut out = vec![0.0f32; 256 * 2];
        for _ in 0..64 {
            assert!(s.pull(&mut out));
        }
        assert!(s.stats.fades >= 1);
        assert!(out.iter().all(|&v| v == 0.0), "silent once faded");
    }

    #[test]
    fn nothing_before_the_first_frame() {
        let mut s = Stretch::new();
        s.push(&sine(512, 0, 220.0));
        assert!(!s.pull(&mut [0.0; 64]));
        assert_eq!(s.level(), 512.0);
    }
}
