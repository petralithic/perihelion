//! Where a frame's render passes come from (`RSX_GPU_TIME=1`, with the `[gpu-time]` line).
//!
//! On a tile-based GPU every render pass loads its attachments into tile memory and stores
//! them back, so a pass costs its area in memory traffic on top of its drawing. The Vulkan
//! backend reports each pass it opens and closes, each target clear and each store nothing
//! read; [`Passes::line`] prints, per frame of a reporting window:
//!
//! - `ends`: why passes ended, by the backend source line that ended them (a draw into other
//!   targets, a transfer, a clear, the end of a command batch), with the pixels they covered;
//! - `reopened`: passes that opened on the same targets the previous pass had just closed,
//!   by what closed it: splits that load and store the same pixels again;
//! - `loads`: passes that loaded colour or depth from memory instead of clearing it;
//! - `clears`: target clears, by how they reached the GPU (folded into the next pass's load,
//!   cleared inside an open pass, or recorded on their own);
//! - `dead stores`: passes whose stored colour or depth was next cleared or released
//!   without being read, which a store-don't-care pass would not have written.

use std::collections::BTreeMap;

/// How a clear reached the GPU (the `mode` of [`Passes::clear`]).
pub const CLEAR_MODES: [&str; 3] = ["into load", "in pass", "own"];

/// A pass's load flags (the `flags` of [`Passes::begin`]).
pub const LOAD_COLOR: u32 = 1;
pub const CLEAR_COLOR: u32 = 2;
pub const LOAD_DEPTH: u32 = 4;
pub const CLEAR_DEPTH: u32 = 8;

#[derive(Default)]
pub struct Passes {
    ends: BTreeMap<u32, (u64, u64)>,
    reopened: BTreeMap<u32, (u64, u64)>,
    /// The last pass closed: its targets and why it closed. Cleared by a begin.
    last: Option<(u64, u32)>,
    loads: [(u64, u64); 2],
    clears: [(u64, u64); 3],
    dead: [(u64, u64); 2],
}

/// Count and pixels, added.
fn add(e: &mut (u64, u64), px: u64) {
    e.0 += 1;
    e.1 = e.1.saturating_add(px);
}

impl Passes {
    pub const fn new() -> Self {
        Self {
            ends: BTreeMap::new(),
            reopened: BTreeMap::new(),
            last: None,
            loads: [(0, 0); 2],
            clears: [(0, 0); 3],
            dead: [(0, 0); 2],
        }
    }

    /// A pass opened on the targets `fb` (an opaque key), covering `px` pixels.
    pub fn begin(&mut self, fb: u64, px: u64, flags: u32) {
        if let Some((last_fb, why)) = self.last.take()
            && last_fb == fb
        {
            add(self.reopened.entry(why).or_default(), px);
        }
        if flags & LOAD_COLOR != 0 {
            add(&mut self.loads[0], px);
        }
        if flags & LOAD_DEPTH != 0 {
            add(&mut self.loads[1], px);
        }
    }

    /// The pass on `fb` closed by source line `why`.
    pub fn end(&mut self, fb: u64, why: u32, px: u64) {
        add(self.ends.entry(why).or_default(), px);
        self.last = Some((fb, why));
    }

    pub fn clear(&mut self, mode: u32, px: u64) {
        if let Some(c) = self.clears.get_mut(mode as usize) {
            add(c, px);
        }
    }

    /// A stored colour (`depth` false) or depth target next cleared or released unread.
    pub fn dead_store(&mut self, depth: bool, px: u64) {
        add(&mut self.dead[usize::from(depth)], px);
    }

    /// The window's line, per frame of `frames`; resets the counts.
    pub fn line(&mut self, frames: usize) -> String {
        let nf = frames.max(1) as f64;
        let per = |(n, px): (u64, u64)| {
            format!("{:.1} ({:.2} MPix)", n as f64 / nf, px as f64 / 1e6 / nf)
        };
        let by_line = |m: &BTreeMap<u32, (u64, u64)>| {
            let mut v: Vec<_> = m.iter().map(|(k, e)| (*k, *e)).collect();
            v.sort_by(|a, b| b.1.1.cmp(&a.1.1).then(a.0.cmp(&b.0)));
            v.iter()
                .map(|(k, e)| format!(" L{k} {}", per(*e)))
                .collect::<Vec<_>>()
                .join(",")
        };
        let reopened: (u64, u64) = self
            .reopened
            .values()
            .fold((0, 0), |a, e| (a.0 + e.0, a.1 + e.1));
        let s = format!(
            "[gpu-pass] per frame: ends{}; reopened {}:{}; loads colour {}, depth {}; clears {}; dead stores colour {}, depth {}",
            by_line(&self.ends),
            per(reopened),
            by_line(&self.reopened),
            per(self.loads[0]),
            per(self.loads[1]),
            self.clears
                .iter()
                .zip(CLEAR_MODES)
                .map(|(e, k)| format!("{k} {}", per(*e)))
                .collect::<Vec<_>>()
                .join(", "),
            per(self.dead[0]),
            per(self.dead[1]),
        );
        *self = Self::new();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_reopens_by_what_closed_the_pass() {
        let mut p = Passes::new();
        p.begin(1, 100, LOAD_COLOR | LOAD_DEPTH);
        p.end(1, 4702, 100);
        p.begin(1, 100, LOAD_COLOR | CLEAR_DEPTH); // same targets again: a split
        p.end(1, 8104, 100);
        p.begin(2, 50, 0);
        p.end(2, 8104, 50);
        p.begin(3, 50, CLEAR_COLOR); // other targets: not a reopen
        p.clear(0, 100);
        p.clear(2, 50);
        p.clear(7, 1);
        p.dead_store(true, 100);
        let l = p.line(2);
        assert!(
            l.contains("ends L8104 1.0 (0.00 MPix), L4702 0.5 (0.00 MPix);"),
            "{l}"
        );
        assert!(l.contains("reopened 0.5 (0.00 MPix): L4702 0.5"), "{l}");
        assert!(l.contains("loads colour 1.0 (0.00 MPix), depth 0.5"), "{l}");
        assert!(
            l.contains("clears into load 0.5 (0.00 MPix), in pass 0.0 (0.00 MPix), own 0.5"),
            "{l}"
        );
        assert!(
            l.contains("dead stores colour 0.0 (0.00 MPix), depth 0.5"),
            "{l}"
        );
        assert_eq!(p.line(1).matches("0.0 (0.00 MPix)").count(), 8);
    }
}
