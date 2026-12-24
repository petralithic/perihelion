//! The GPU replay's (crates/gpu-replay) per-render-pass report (`RSX_GPU_PASSES=1`): which passes and which programs
//! the frame's GPU time goes to.
//!
//! Passes are grouped by target size and the set of (vertex, fragment) program pairs their
//! draws used, so the same pass in every frame adds up. Programs are the engine pipeline's
//! SPIR-V hashes (the names pipelinelist.bin uses), printed as their low 32 bits. A pass's
//! time is split over its programs by their share of its draws to rank fragment programs: an
//! estimate, since a draw's cost depends on the pixels it covers, not on how many draws
//! there are.

use super::gpu_time::{Frame, PassTime};
use std::collections::HashMap;
use std::fmt::Write;

#[derive(Default)]
struct Group {
    ns: u64,
    passes: u64,
    draws: u64,
    /// (vertex, fragment) -> draws.
    progs: HashMap<(u64, u64), u64>,
}

/// Target width and height, and the sorted (vertex, fragment) pairs.
type Key = (u32, u32, Vec<(u64, u64)>);

fn key(p: &PassTime) -> Key {
    let mut v: Vec<(u64, u64)> = p.progs.iter().map(|t| (t.0, t.1)).collect();
    v.sort_unstable();
    (p.w, p.h, v)
}

fn short(h: u64) -> String {
    if h == 0 {
        "-".into()
    } else {
        format!("{:08x}", h as u32)
    }
}

/// The report over `frames` (every timed loop's): the top `top` pass groups by GPU time a
/// frame, then the top fragment programs by apportioned time.
pub fn report(frames: &[&Frame], top: usize) -> String {
    let mut out = String::new();
    let nf = frames.len().max(1) as f64;
    let frame_ns: u64 = frames.iter().map(|f| f.ns).sum();
    let pass_ns: u64 = frames
        .iter()
        .flat_map(|f| f.passes.iter())
        .map(|p| p.ns)
        .sum();
    let npass: usize = frames.iter().map(|f| f.passes.len()).sum();
    if npass == 0 {
        let _ = writeln!(
            out,
            "passes: none timed (RSX_GPU_PASSES needs GPU timestamps)"
        );
        return out;
    }
    let mut groups: HashMap<Key, Group> = HashMap::new();
    let mut fs_ns: HashMap<u64, (f64, u64)> = HashMap::new();
    for p in frames.iter().flat_map(|f| f.passes.iter()) {
        let g = groups.entry(key(p)).or_default();
        g.ns += p.ns;
        g.passes += 1;
        g.draws += u64::from(p.draws);
        let drawn: u64 = p.progs.iter().map(|t| t.2).sum();
        for &(vs, fs, n) in &p.progs {
            *g.progs.entry((vs, fs)).or_default() += n;
            let e = fs_ns.entry(fs).or_default();
            e.0 += p.ns as f64 * n as f64 / drawn.max(1) as f64;
            e.1 += n;
        }
    }
    let ms = |ns: f64| ns / 1e6 / nf;
    let _ = writeln!(
        out,
        "passes: {:.1} a frame; their GPU time {:.3} ms a frame = {:.1}% of the frame's ({} groups by target and programs)",
        npass as f64 / nf,
        ms(pass_ns as f64),
        pass_ns as f64 / frame_ns.max(1) as f64 * 100.0,
        groups.len()
    );
    let mut gs: Vec<_> = groups.into_iter().collect();
    gs.sort_by_key(|a| std::cmp::Reverse(a.1.ns));
    let _ = writeln!(
        out,
        "  {:>4} {:>8} {:>6} {:>6} {:>8} {:>11} {:>7}  programs (vertex/fragment x draws)",
        "rank", "ms/frm", "share", "n/frm", "ms each", "target", "draws"
    );
    for (i, ((w, h, _), g)) in gs.iter().take(top).enumerate() {
        let mut p: Vec<_> = g.progs.iter().collect();
        p.sort_by_key(|a| std::cmp::Reverse(*a.1));
        let mut list = p
            .iter()
            .take(4)
            .map(|((vs, fs), n)| format!("{}/{} x{:.0}", short(*vs), short(*fs), **n as f64 / nf))
            .collect::<Vec<_>>()
            .join(", ");
        if p.len() > 4 {
            let _ = write!(list, ", +{} more", p.len() - 4);
        }
        let _ = writeln!(
            out,
            "  {:>4} {:>8.3} {:>5.1}% {:>6.1} {:>8.3} {:>11} {:>7.1}  {}",
            i + 1,
            ms(g.ns as f64),
            g.ns as f64 / pass_ns.max(1) as f64 * 100.0,
            g.passes as f64 / nf,
            g.ns as f64 / 1e6 / g.passes.max(1) as f64,
            format!("{w}x{h}"),
            g.draws as f64 / nf,
            if list.is_empty() { "-".into() } else { list }
        );
    }
    let mut fs: Vec<_> = fs_ns.into_iter().collect();
    fs.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    let _ = writeln!(
        out,
        "  fragment programs by GPU time (each pass's time split by draws), top {}:",
        top.min(fs.len())
    );
    for (fsh, (ns, n)) in fs.iter().take(top) {
        let _ = writeln!(
            out,
            "    {} {:>8.3} ms/frame {:>7.1} draws/frame",
            short(*fsh),
            ms(*ns),
            *n as f64 / nf
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pass(ns: u64, w: u32, progs: Vec<(u64, u64, u64)>) -> PassTime {
        let draws = progs.iter().map(|t| t.2 as u32).sum();
        PassTime {
            ns,
            w,
            h: 720,
            draws,
            progs,
        }
    }

    #[test]
    fn groups_same_passes_across_frames_and_ranks_them() {
        let a = Frame {
            ns: 10_000_000,
            passes: vec![
                pass(6_000_000, 2560, vec![(1, 0xAA, 3), (1, 0xBB, 1)]),
                pass(1_000_000, 640, vec![(2, 0xCC, 1)]),
            ],
            ..Default::default()
        };
        let b = a.clone();
        let r = report(&[&a, &b], 10);
        assert!(r.contains("passes: 2.0 a frame; their GPU time 7.000 ms a frame = 70.0%"));
        let first = r.lines().nth(2).expect("a row");
        assert!(first.contains("2560x720") && first.contains("6.000"), "{r}");
        // 0xAA gets three quarters of the big pass.
        assert!(r.contains("000000aa    4.500 ms/frame"), "{r}");
    }
}
