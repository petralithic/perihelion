//! `PH_RT_LOG`'s ten-second summary: whether slow frames come with the ray tracing's own work
//! (structure builds, more GPU time) or arrive without it. One line a window, whatever the
//! backend: its GPU times (Metal command buffers, native Vulkan timestamps) and world builds.

use std::time::{Duration, Instant};

/// How often a summary line is printed (the game's own `[perf]` windows are ten seconds).
pub const WINDOW: Duration = Duration::from_secs(10);
/// A frame slower than this counts as a long one (30 FPS).
pub const LONG_MS: f32 = 33.0;

/// One frame's sample.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sample {
    /// Wall time since the previous frame's end.
    pub frame_ms: f32,
    /// GPU time read back since the last frame: building, tracing, GI rays (Metal command buffer
    /// times, native Vulkan timestamps; 0 on the CPU tracer).
    pub gpu_ms: [f32; 3],
    /// World mode: bottom levels built this frame and their triangles.
    pub builds: u32,
    pub built_triangles: u64,
    /// The frame's light draws that traced, and those left untraced (no late bit free, or the
    /// trace not ready: their raster shadows, or none for point lights).
    pub lights: [u32; 2],
}

/// Samples of the current window.
#[derive(Debug)]
pub struct Window {
    start: Option<Instant>,
    last: Option<Instant>,
    frames: Vec<Sample>,
}

impl Default for Window {
    fn default() -> Self {
        Self::new()
    }
}

impl Window {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            start: None,
            last: None,
            frames: Vec::new(),
        }
    }

    /// Records a frame ended at `now`; returns the summary line when a window is complete.
    pub fn frame(
        &mut self,
        now: Instant,
        gpu_ms: [f32; 3],
        builds: u32,
        built_triangles: u64,
        lights: [u32; 2],
    ) -> Option<String> {
        let start = *self.start.get_or_insert(now);
        if let Some(last) = self.last.replace(now) {
            self.frames.push(Sample {
                frame_ms: now.duration_since(last).as_secs_f32() * 1e3,
                gpu_ms,
                builds,
                built_triangles,
                lights,
            });
        }
        if now.duration_since(start) < WINDOW || self.frames.is_empty() {
            return None;
        }
        self.start = Some(now);
        let line = summary(&self.frames);
        self.frames.clear();
        Some(line)
    }
}

/// Mean, 99th percentile and largest of `v` (zeros when empty).
fn spread(mut v: Vec<f32>) -> [f32; 3] {
    if v.is_empty() {
        return [0.0; 3];
    }
    v.sort_by(f32::total_cmp);
    let n = v.len();
    let mean = v.iter().sum::<f32>() / n as f32;
    let p99 = v[((n - 1) * 99).div_ceil(100)];
    [mean, p99, v[n - 1]]
}

/// The window's line: frame times; each GPU phase; builds; then the long frames against
/// the rest (their mean builds, triangles built and RT GPU time), which says whether the long
/// frames are the ray tracing's own bursts.
#[must_use]
pub fn summary(frames: &[Sample]) -> String {
    let f = spread(frames.iter().map(|s| s.frame_ms).collect());
    let g: Vec<[f32; 3]> = (0..3)
        .map(|i| spread(frames.iter().map(|s| s.gpu_ms[i]).collect()))
        .collect();
    let builds: u32 = frames.iter().map(|s| s.builds).sum();
    let most = frames.iter().map(|s| s.builds).max().unwrap_or(0);
    let tris: u64 = frames.iter().map(|s| s.built_triangles).sum();
    let side = |long: bool| {
        let v: Vec<&Sample> = frames
            .iter()
            .filter(|s| (s.frame_ms > LONG_MS) == long)
            .collect();
        let n = v.len().max(1) as f32;
        (
            v.len(),
            v.iter().map(|s| s.builds as f32).sum::<f32>() / n,
            v.iter().map(|s| s.built_triangles as f32).sum::<f32>() / n,
            v.iter().map(|s| s.gpu_ms.iter().sum::<f32>()).sum::<f32>() / n,
        )
    };
    let (ln, lb, lt, lg) = side(true);
    let (_, ob, ot, og) = side(false);
    let lit = |k: usize| {
        let v: Vec<u32> = frames.iter().map(|s| s.lights[k]).collect();
        let n = v.len().max(1) as f32;
        (
            v.iter().sum::<u32>() as f32 / n,
            v.iter().copied().max().unwrap_or(0),
        )
    };
    let (tm, tx) = lit(0);
    let (um, ux) = lit(1);
    let missed = frames.iter().filter(|s| s.lights[1] > 0).count();
    format!(
        "[rt] window: {} frames, frame ms mean {:.1} p99 {:.1} max {:.1}; RT GPU ms (mean/p99/max) building {:.2}/{:.2}/{:.2}, tracing {:.2}/{:.2}/{:.2}, GI {:.2}/{:.2}/{:.2}; {builds} builds ({most} most in a frame), {tris} triangles built; {ln} frames over {LONG_MS:.0} ms with {lb:.2} builds, {lt:.0} triangles built, {lg:.2} ms RT GPU each, against {ob:.2}, {ot:.0}, {og:.2} for the rest; light draws a frame traced {tm:.1} (most {tx}), untraced {um:.1} (most {ux}, in {missed} frames)",
        frames.len(),
        f[0],
        f[1],
        f[2],
        g[0][0],
        g[0][1],
        g[0][2],
        g[1][0],
        g[1][1],
        g[1][2],
        g[2][0],
        g[2][1],
        g[2][2],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_a_window_with_long_frames_set_apart() {
        let mut w = Window::new();
        let t0 = Instant::now();
        assert_eq!(w.frame(t0, [0.0; 3], 0, 0, [0, 0]), None);
        let mut line = None;
        let mut t = t0;
        for i in 0..400u32 {
            // Every tenth frame is long and builds.
            let long = i % 10 == 0;
            t += Duration::from_millis(if long { 40 } else { 25 });
            let builds = u32::from(long) * 3;
            // 34 lights on the long frames: two past the 32 bits.
            let lights = if long { [32, 2] } else { [9, 0] };
            if let Some(l) = w.frame(t, [1.0, 2.0, 0.5], builds, u64::from(builds) * 1000, lights) {
                line = Some(l);
                break;
            }
        }
        let line = line.expect("a window ends after ten seconds");
        assert!(line.contains("frames over 33 ms with 3.00 builds, 3000 triangles built"));
        assert!(
            line.contains("against 0.00, 0, 3.50 for the rest"),
            "{line}"
        );
        assert!(line.contains("max 40.0"), "{line}");
        assert!(line.contains("(most 2, in "), "{line}");
        assert!(
            line.contains("traced 11.") && line.contains("(most 32)"),
            "{line}"
        );
        // The next window starts empty.
        assert_eq!(w.frames.len(), 0);
    }

    #[test]
    fn spread_of_nothing_and_of_one() {
        assert_eq!(spread(Vec::new()), [0.0; 3]);
        assert_eq!(spread(vec![5.0]), [5.0; 3]);
        let v: Vec<f32> = (1..=100).map(|x| x as f32).collect();
        assert_eq!(spread(v), [50.5, 100.0, 100.0]);
    }
}
