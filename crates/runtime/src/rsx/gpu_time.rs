//! GPU time a frame, from the renderer's command-batch timestamps (`RSX_GPU_TIME=1`).
//!
//! The Vulkan backend brackets every command batch it submits with two timestamps and, once
//! the batch's fence has signalled, hands the GPU time between them to [`Window::batch`]. Each
//! guest present closes a frame ([`Window::frame`]). Every 5 s of host time the window prints
//! one `[gpu-time]` line: frames, the average, median, 99th percentile and worst GPU time a
//! frame, and the share of wall time the GPU was busy. Batches finish after the present that
//! submitted them, so a frame is the GPU work that completed between two presents; over a
//! window the totals are the same.
//!
//! A GPU replay (crates/gpu-replay) also keeps every frame's numbers ([`Window::keep_frames`],
//! [`Window::take_frames`]), and a capture records the last window's line
//! ([`Window::last`]).

use std::time::{Duration, Instant};

/// The kinds [`Window::op`] counts, in the order the line prints them: render passes, clears
/// (outside a pass), blits, copies, and per attachment of each pass begun: loaded, cleared
/// on load, stored.
pub const OPS: [&str; 7] = [
    "passes",
    "clears",
    "blits",
    "copies",
    "loads",
    "load-clears",
    "stores",
];

/// One render pass's GPU time (`RSX_GPU_PASSES=1`): its target size, its draws, and per
/// pair of programs its draws used (vertex and fragment SPIR-V hashes) how many draws.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PassTime {
    pub ns: u64,
    pub w: u32,
    pub h: u32,
    pub draws: u32,
    pub progs: Vec<(u64, u64, u64)>,
}

/// One frame: its GPU time and, per kind of [`OPS`], how many and the pixels they covered;
/// with frames kept and `RSX_GPU_PASSES=1`, each render pass, in the order they retired.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Frame {
    pub ns: u64,
    pub ops: [(u64, u64); 7],
    pub passes: Vec<PassTime>,
}

/// Folds the last frame of `frames` (a trailing part-frame: batches that retired after the
/// last present) into the one before it. A lone frame is kept as it is.
pub fn fold_trailing(frames: &mut Vec<Frame>) {
    if frames.len() < 2 {
        return;
    }
    let Some(tail) = frames.pop() else { return };
    let Some(last) = frames.last_mut() else {
        return;
    };
    last.ns += tail.ns;
    for (a, b) in last.ops.iter_mut().zip(tail.ops) {
        a.0 += b.0;
        a.1 += b.1;
    }
    last.passes.extend(tail.passes);
}

/// One reporting window's GPU frame times.
pub struct Window {
    start: Option<Instant>,
    every: Duration,
    cur: Frame,
    frames: Vec<u64>,
    ops: [(u64, u64); 7],
    kept: Option<Vec<Frame>>,
    last: Option<Summary>,
}

/// What a window measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    pub frames: usize,
    pub avg_ms: f64,
    pub p50_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    /// GPU busy time over the window's wall time, 0 to 1 (can pass 1 when batches overlap).
    pub busy: f64,
    pub secs: f64,
    /// Per kind of [`OPS`]: how many a frame, and megapixels a frame where counted.
    pub ops: [(f64, f64); 7],
}

impl Summary {
    pub fn line(&self) -> String {
        format!(
            "[gpu-time] {:.1} s: {} frames, GPU a frame avg {:.3} ms, p50 {:.3}, p99 {:.3}, max {:.3}; busy {:.1}%",
            self.secs,
            self.frames,
            self.avg_ms,
            self.p50_ms,
            self.p99_ms,
            self.max_ms,
            self.busy * 100.0
        ) + &self
            .ops
            .iter()
            .zip(OPS)
            .map(|((n, mp), k)| format!("; {k} {n:.1}/frame ({mp:.2} MPix)"))
            .collect::<String>()
    }
}

/// Nearest-rank percentile of sorted values, `p` in 0..=100.
pub fn rank(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let k = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[k.clamp(1, sorted.len()) - 1]
}

impl Window {
    pub const fn new(every: Duration) -> Self {
        Self {
            start: None,
            every,
            cur: Frame {
                ns: 0,
                ops: [(0, 0); 7],
                passes: Vec::new(),
            },
            frames: Vec::new(),
            ops: [(0, 0); 7],
            kept: None,
            last: None,
        }
    }

    /// GPU time of one finished command batch.
    pub fn batch(&mut self, ns: u64) {
        self.cur.ns = self.cur.ns.saturating_add(ns);
    }

    /// One operation of kind `kind` (an index into [`OPS`]; others are ignored) covering
    /// `pixels` (0 when the call does not say).
    pub fn op(&mut self, kind: u32, pixels: u64) {
        if let Some(o) = self.cur.ops.get_mut(kind as usize) {
            o.0 += 1;
            o.1 = o.1.saturating_add(pixels);
        }
    }

    /// One render pass's GPU time, kept only while frames are kept.
    pub fn pass(&mut self, p: PassTime) {
        if self.kept.is_some() {
            self.cur.passes.push(p);
        }
    }

    /// From now on keep every frame for [`Window::take_frames`] (`false`: stop and drop them).
    pub fn keep_frames(&mut self, on: bool) {
        self.kept = on.then(Vec::new);
    }

    /// The frames kept since the last call.
    pub fn take_frames(&mut self) -> Vec<Frame> {
        self.kept.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// The last window's summary.
    pub fn last(&self) -> Option<Summary> {
        self.last
    }

    /// A present at `now`: closes the frame, and returns the window's summary when it has
    /// run its length (starting the next one).
    pub fn frame(&mut self, now: Instant) -> Option<Summary> {
        let start = *self.start.get_or_insert(now);
        let f = std::mem::take(&mut self.cur);
        self.frames.push(f.ns);
        for (a, b) in self.ops.iter_mut().zip(f.ops) {
            a.0 += b.0;
            a.1 = a.1.saturating_add(b.1);
        }
        if let Some(k) = self.kept.as_mut() {
            k.push(f);
        }
        let wall = now.saturating_duration_since(start);
        if wall < self.every {
            return None;
        }
        self.start = Some(now);
        let mut f = std::mem::take(&mut self.frames);
        f.sort_unstable();
        let total: u64 = f.iter().sum();
        let ms = |ns: u64| ns as f64 / 1e6;
        let nf = f.len() as f64;
        let ops =
            std::mem::take(&mut self.ops).map(|(n, px)| (n as f64 / nf, px as f64 / 1e6 / nf));
        let s = Summary {
            frames: f.len(),
            avg_ms: total as f64 / f.len() as f64 / 1e6,
            p50_ms: ms(rank(&f, 50.0)),
            p99_ms: ms(rank(&f, 99.0)),
            max_ms: ms(*f.last().unwrap_or(&0)),
            busy: total as f64 / wall.as_nanos() as f64,
            secs: wall.as_secs_f64(),
            ops,
        };
        self.last = Some(s);
        Some(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trailing_part_frame_folds_into_the_last_and_a_lone_one_stays() {
        let f = |ns| Frame {
            ns,
            ..Frame::default()
        };
        let mut v = vec![f(5)];
        fold_trailing(&mut v);
        assert_eq!(v, vec![f(5)]);
        let mut v = vec![f(5), f(7), f(2)];
        fold_trailing(&mut v);
        assert_eq!(v, vec![f(5), f(9)]);
        let mut v: Vec<Frame> = Vec::new();
        fold_trailing(&mut v);
        assert!(v.is_empty());
    }

    #[test]
    fn summarizes_after_the_window() {
        let t0 = Instant::now();
        let mut w = Window::new(Duration::from_secs(1));
        assert!(w.frame(t0).is_none()); // empty first frame opens the window
        for i in 1..=100u64 {
            w.batch(4_000_000);
            w.batch(i * 10_000);
            w.op(0, 1000);
            w.op(9, 5);
            let s = w.frame(t0 + Duration::from_millis(10 * i));
            if i < 100 {
                assert!(s.is_none());
            } else {
                let s = s.expect("window closed");
                assert_eq!(s.frames, 101);
                assert!((s.max_ms - 5.0).abs() < 1e-9);
                assert!((s.p50_ms - 4.50).abs() < 1e-9);
                assert!((s.p99_ms - 4.99).abs() < 1e-9);
                assert!((s.secs - 1.0).abs() < 1e-9);
                assert!(s.busy > 0.4 && s.busy < 0.5);
                assert!((s.ops[0].0 - 100.0 / 101.0).abs() < 1e-9);
                assert_eq!(s.ops[1], (0.0, 0.0));
                assert!(
                    s.line()
                        .contains("; passes 1.0/frame (0.00 MPix); clears 0.0/frame")
                );
                assert_eq!(w.last(), Some(s));
            }
        }
    }

    #[test]
    fn keeps_frames_when_asked() {
        let t0 = Instant::now();
        let mut w = Window::new(Duration::from_secs(60));
        w.batch(5);
        w.frame(t0);
        w.keep_frames(true);
        w.batch(7);
        w.op(4, 10);
        w.op(4, 10);
        w.op(6, 3);
        w.frame(t0);
        w.batch(9);
        w.frame(t0);
        let f = w.take_frames();
        assert_eq!(f.len(), 2);
        assert_eq!(f[0].ns, 7);
        assert_eq!(f[0].ops[4], (2, 20));
        assert_eq!(f[0].ops[6], (1, 3));
        assert_eq!(f[1].ns, 9);
        assert!(w.take_frames().is_empty());
        w.keep_frames(false);
        w.frame(t0);
        assert!(w.take_frames().is_empty());
    }

    #[test]
    fn keeps_passes_only_with_frames() {
        let t0 = Instant::now();
        let mut w = Window::new(Duration::from_secs(60));
        let p = PassTime {
            ns: 3,
            w: 2560,
            h: 1440,
            draws: 4,
            progs: vec![(1, 2, 4)],
        };
        w.pass(p.clone());
        w.frame(t0);
        w.keep_frames(true);
        w.pass(p.clone());
        w.frame(t0);
        let f = w.take_frames();
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].passes, vec![p]);
    }

    #[test]
    fn rank_edges() {
        assert_eq!(rank(&[], 99.0), 0);
        assert_eq!(rank(&[7], 0.0), 7);
        assert_eq!(rank(&[1, 2, 3, 4], 100.0), 4);
    }
}
