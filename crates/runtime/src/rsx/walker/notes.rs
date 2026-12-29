//! What the walker notes from flip to flip and from report to report.

use std::ffi::c_int;
use std::sync::atomic::AtomicU32;

use crate::lv2::cell::first;

/// `GCM_REPORT_SPU_HOLD_MS=<ms>`: a `GET_REPORT` waits that long while SPU tasks that work in
/// rounds are in one. The RSX draws between two reports for much of a frame, this walker for no
/// time, so a title that turns reports into signals can signal the next round while one runs, and
/// a busy task takes the signal for another. God of War: Ascension stops that way. After
/// arnaldolima1/gow-ascension-pc (ps3kit patch 0029).
#[derive(Default)]
pub struct Hold {
    get: u32,
    since: Option<u64>,
    gave_up: u32,
}

impl Hold {
    pub const fn new() -> Self {
        Self {
            get: 0,
            since: None,
            gave_up: 0,
        }
    }

    /// Whether the report at `get` still waits. `busy`: how many tasks, and the first one.
    pub fn on(&mut self, ms: u64, get: u32, now: u64, busy: Option<(c_int, u32, u32)>) -> bool {
        static LOGS: AtomicU32 = AtomicU32::new(0);
        let here = self.since.filter(|_| self.get == get);
        let Some((n, set, task)) = busy else {
            self.since = None;
            if let Some(t0) = here
                && first(&LOGS, 16)
            {
                eprintln!("[report-hold] get=0x{get:08X} held {} ms", now - t0);
            }
            return false;
        };
        let t0 = here.unwrap_or(now);
        if now.wrapping_sub(t0) < ms {
            (self.get, self.since) = (get, Some(t0));
            return true;
        }
        self.since = None;
        self.gave_up += 1;
        eprintln!(
            "[report-hold] get=0x{get:08X} held {} ms, gave up with {n} tasks still busy, first task {task} of 0x{set:08X} ({} given up so far)",
            now - t0,
            self.gave_up
        );
        false
    }
}

/// The time between flips. `RSX_FLIP_HIST` prints how they spread every 5 s, which an average
/// hides.
#[derive(Default)]
pub struct Pace {
    last: Option<u64>,
    since: Option<u64>,
    counts: [u32; 6],
    worst: u64,
    lost: u64,
}

impl Pace {
    pub const fn new() -> Self {
        Self {
            last: None,
            since: None,
            counts: [0; 6],
            worst: 0,
            lost: 0,
        }
    }

    /// A flip at `now`, in us: how long since the last, and the line to print, every 5 s.
    pub fn flip(&mut self, now: u64) -> Option<(u64, Option<String>)> {
        let d = now.saturating_sub(self.last.replace(now)?);
        Some((d, self.count(now, d)))
    }

    #[allow(clippy::cast_precision_loss, reason = "ms to print")]
    fn count(&mut self, now: u64, d: u64) -> Option<String> {
        const EDGES: [u64; 5] = [17_500, 20_000, 25_000, 33_400, 50_000];
        self.counts[EDGES.partition_point(|&e| e <= d)] += 1;
        self.worst = self.worst.max(d);
        self.lost += d.saturating_sub(16_667);
        if now.saturating_sub(*self.since.get_or_insert(now)) < 5_000_000 {
            return None;
        }
        let [a, b, c, e, f, g] = std::mem::take(&mut self.counts);
        let line = format!(
            "[flip-hist] <17.5ms {a}, 17.5-20 {b}, 20-25 {c}, 25-33 {e}, 33-50 {f}, >50 {g}; worst {:.1} ms, {:.0} ms over 16.7",
            self.worst as f64 / 1e3,
            self.lost as f64 / 1e3
        );
        (self.worst, self.lost, self.since) = (0, 0, Some(now));
        Some(line)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_report_waits_for_busy_tasks_and_not_for_good() {
        let mut h = Hold::new();
        let busy = Some((1, 0x100, 2));
        assert!(!h.on(10, 0x40, 0, None));
        assert!(h.on(10, 0x40, 5, busy));
        assert!(h.on(10, 0x40, 14, busy));
        assert!(!h.on(10, 0x40, 15, busy), "10 ms are up");
        assert!(h.on(10, 0x80, 16, busy), "another report waits anew");
        assert!(!h.on(10, 0x80, 17, None));
        assert!(h.on(10, 0x80, 30, busy), "and once more after that");
    }

    #[test]
    fn flips_are_counted_by_how_late_they_are() {
        let mut p = Pace::new();
        assert_eq!(p.flip(1000), None);
        assert_eq!(p.flip(17_667), Some((16_667, None)));
        assert_eq!(p.flip(57_667), Some((40_000, None)));
        let (_, line) = p.flip(5_017_667).unwrap();
        assert_eq!(
            line.unwrap(),
            "[flip-hist] <17.5ms 1, 17.5-20 0, 20-25 0, 25-33 0, 33-50 1, >50 1; worst 4960.0 ms, 4967 ms over 16.7"
        );
    }
}
