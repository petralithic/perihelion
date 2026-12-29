//! The `[rsx-stats]` line: what the walker has done so far, every five seconds. The logs of
//! single methods stop after a few, and a capped count reads like a stall.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// How often the clock is looked at, in methods.
const EVERY: u64 = 1024;
const SECONDS: u64 = 5;

/// Counts, written by the walker's thread alone: plain loads and stores.
pub struct Stats {
    methods: AtomicU64,
    draws: AtomicU64,
    flips: AtomicU64,
    clears: AtomicU64,
    /// When the last line was due, in seconds on the clock; 0 before the first look.
    last: AtomicU64,
}

fn add(to: &AtomicU64, n: u64) -> u64 {
    let v = to.load(Relaxed).wrapping_add(n);
    to.store(v, Relaxed);
    v
}

impl Stats {
    pub const fn new() -> Self {
        Self {
            methods: AtomicU64::new(0),
            draws: AtomicU64::new(0),
            flips: AtomicU64::new(0),
            clears: AtomicU64::new(0),
            last: AtomicU64::new(0),
        }
    }

    /// Counts a batch. True when it is time to look at the clock.
    #[inline]
    pub fn add(&self, methods: u32, draws: u32, clears: u32) -> bool {
        if draws != 0 {
            add(&self.draws, draws.into());
        }
        if clears != 0 {
            add(&self.clears, clears.into());
        }
        let now = add(&self.methods, methods.into());
        now / EVERY != now.wrapping_sub(methods.into()) / EVERY
    }

    /// Counts one method. True when it is time to look at the clock.
    #[inline]
    pub fn count(&self, method: u32) -> bool {
        use super::nv;
        match method {
            nv::DRAW_ARRAYS | nv::DRAW_INDEX_ARRAY => _ = add(&self.draws, 1),
            nv::CLEAR_SURFACE => _ = add(&self.clears, 1),
            _ => {}
        }
        add(&self.methods, 1).is_multiple_of(EVERY)
    }

    /// Counts a flip command, a method already counted.
    pub fn flip(&self) {
        add(&self.flips, 1);
    }

    pub fn draws(&self) -> u64 {
        self.draws.load(Relaxed)
    }

    /// Whether a line is due at `now` (seconds, from 1).
    pub fn due(&self, now: u64) -> bool {
        let last = self.last.load(Relaxed);
        if last != 0 && now < last + SECONDS {
            return false;
        }
        self.last.store(now, Relaxed);
        last != 0
    }

    pub fn line(&self, gcm_flips: u32, uploads: u64, upload_bytes: u64, us: u64) -> String {
        format!(
            "[rsx-stats] methods={} draws={} flips={} gcmflips={gcm_flips} clears={} texups={uploads} texMB={} us={us}",
            self.methods.load(Relaxed),
            self.draws(),
            self.flips.load(Relaxed),
            self.clears.load(Relaxed),
            upload_bytes >> 20,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_batch_that_crosses_the_mark_asks_for_the_clock_once() {
        let s = Stats::new();
        assert!(!s.add(1023, 2, 1));
        assert!(s.count(0x1814));
        assert!(!s.count(0xE920));
        s.flip();
        assert!(s.add(5000, 0, 0));
        assert!(!s.count(0x1D94));
        assert_eq!(
            s.line(7, 3, 5 << 20, 9),
            "[rsx-stats] methods=6026 draws=3 flips=1 gcmflips=7 clears=2 texups=3 texMB=5 us=9"
        );
    }

    #[test]
    fn a_line_every_five_seconds() {
        let s = Stats::new();
        let due: Vec<u64> = (1..=20).filter(|&t| s.due(t)).collect();
        assert_eq!(due, [6, 11, 16]);
    }
}
