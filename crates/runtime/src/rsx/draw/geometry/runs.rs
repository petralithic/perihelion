//! What is known of the guest's 16-bit index runs from draw to draw: where they lie, the span of
//! elements they name, and what the backend calls them.
//!
//! A heavy frame draws thousands of runs, each in several passes. One pushed out of here is read
//! again and sent to the backend again under a new name, so there is room for those of a few
//! frames, and a run gives way only to three others of its set used after it.

use super::lists::Name;
use super::streams::{Range, mix};
use super::table::{Entry, Table};

/// A run that lay in order at `at` when guest memory was `arranged` so.
#[derive(Clone, Copy, Debug)]
pub struct Run {
    pub range: Range,
    /// The restart index, or [`u64::MAX`].
    pub restart: u64,
    pub at: *const u8,
    pub arranged: u32,
    /// The write epoch before its bytes were read.
    pub epoch: u32,
    /// The last epoch it was found unwritten in: writes are only seen when the epoch moves.
    pub clean_at: u32,
    pub lo: u16,
    pub hi: u16,
    pub name: Name,
}

// SAFETY: integers and a pointer that may be null.
unsafe impl Entry for Run {}

/// The runs, by their guest range and restart index.
#[derive(Default)]
pub struct Runs(Table<Run, 4096>);

/// Where the table looks for it: never 0, which is an empty place.
fn key(range: Range, restart: u64) -> u64 {
    let place = u64::from(range.location) << 32 | u64::from(range.offset);
    mix(0x7275_6E73, place, u64::from(range.len) << 32 ^ restart).max(1)
}

impl Runs {
    /// What is known of the run, if anything is. The caller finds out whether it still holds.
    #[inline]
    pub fn find(&mut self, range: Range, restart: u64) -> Option<&mut Run> {
        let at = self.0.find(key(range, restart))?;
        Some(&mut self.0[at]).filter(|run| run.range == range && run.restart == restart)
    }

    /// Keeps `run`.
    pub fn keep(&mut self, run: Run) -> &mut Run {
        let key = key(run.range, run.restart);
        let old = self.0.find(key);
        let at = old.unwrap_or_else(|| self.0.place(key, |r| r.clean_at));
        self.0.put(at, key, run);
        &mut self.0[at]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RUN: Run = Run {
        range: Range {
            location: 1,
            offset: 64,
            len: 6,
        },
        restart: 9,
        at: std::ptr::null(),
        arranged: 0,
        epoch: 0,
        clean_at: 0,
        lo: 0,
        hi: 0,
        name: Name::NONE,
    };

    #[test]
    fn a_run_is_known_by_its_range_and_restart_index() {
        let (mut runs, mut range, restart) = (Runs::default(), RUN.range, u64::MAX);
        assert!(runs.find(range, 9).is_none());
        for hi in 4..6 {
            runs.keep(Run { hi, ..RUN });
        }
        assert!(runs.find(range, restart).is_none());
        runs.keep(Run { restart, ..RUN });
        assert_eq!(runs.find(range, 9).unwrap().hi, 5);
        assert_eq!(runs.find(range, restart).unwrap().hi, 0);
        range.len = 4;
        assert!(runs.find(range, 9).is_none());
        range = Range {
            location: 0,
            ..RUN.range
        };
        assert!(runs.find(range, 9).is_none());
    }

    /// A frame of a heavy level's runs, after three others: hardly one is pushed out.
    #[test]
    fn the_runs_of_a_frame_fit() {
        let mut runs = Runs::default();
        let range = |clean_at: u32, i: u32| Range {
            location: 1,
            offset: (clean_at << 24) + i * 640,
            len: 600,
        };
        for (clean_at, i) in (0..4).flat_map(|f| (0..5000).map(move |i| (f, i))) {
            let range = range(clean_at, i);
            runs.keep(Run {
                range,
                clean_at,
                ..RUN
            });
        }
        let lost = (0..5000).filter(|&i| runs.find(range(3, i), 9).is_none());
        assert!(lost.count() < 100);
    }
}
