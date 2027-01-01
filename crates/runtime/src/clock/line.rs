//! The arithmetic of the timebase read off the TSC ([`super::tsc`]): a line through two
//! measurements, and the next line from it, so that no reader sees time step back at the change.
//!
//! Apart from the reading of the clocks, so that its tests run on every host.

use super::TIMEBASE_HZ;
use std::sync::atomic::{AtomicU64, Ordering, fence};

/// A measurement: the TSC, and the timebase read off QPC right after it.
#[derive(Clone, Copy, Debug)]
pub struct Pair {
    pub tsc: u64,
    pub tb: u64,
}

/// How far apart, in TSC ticks, the TSC may lie before and after a measurement: 1 to 3 us, several
/// times what reading QPC takes. The line starts ahead by up to as much, and [`LEAD`] and what a
/// stop allows for are more. A thread that lost its CPU in between is off by milliseconds.
const APART: u64 = 5000;

/// The closest of three measurements, each with how far apart it is; None when that is too far.
pub fn closest(mut once: impl FnMut() -> (u64, Pair)) -> Option<Pair> {
    let (apart, pair) = [once(), once(), once()].into_iter().min_by_key(|t| t.0)?;
    (apart <= APART).then_some(pair)
}

/// timebase = `tb` + (TSC - `tsc`) * `mul` / 2^32
#[derive(Clone, Copy, Debug)]
pub struct Line {
    pub tsc: u64,
    pub tb: u64,
    pub mul: u64,
}

/// How far the first line starts ahead of QPC: 10 us. Other threads still read QPC for a moment
/// after the measurement, and it moves in steps of up to 100 ns.
const LEAD: u64 = TIMEBASE_HZ / 100_000;

#[allow(clippy::cast_possible_truncation, reason = "decades of ticks fit")]
const fn scaled(ticks: u64, mul: u64) -> u64 {
    ((ticks as u128 * mul as u128) >> 32) as u64
}

impl Line {
    #[inline]
    #[must_use]
    pub const fn at(self, tsc: u64) -> u64 {
        // The CPU may read the TSC before it loads which line to use, so another thread's new
        // line can start a little ahead of this reading. Wrapped round, that was a jump of 195
        // years; the C had it too.
        self.tb + scaled(tsc.saturating_sub(self.tsc), self.mul)
    }

    /// The line from `now` on, its slope measured since `base`, and the TSC ticks in a second.
    /// `None` until 50 ms lie between the two.
    ///
    /// For that second it is nowhere behind `old`: a thread that lost its CPU between `now` and
    /// the change leaves the others reading `old` meanwhile.
    #[must_use]
    pub fn next(old: Option<Self>, base: Pair, now: Pair) -> Option<(Self, u64)> {
        let (tb, ticks) = (
            now.tb.saturating_sub(base.tb),
            now.tsc.saturating_sub(base.tsc),
        );
        if tb < TIMEBASE_HZ / 20 || ticks == 0 {
            return None;
        }
        let ratio = |a: u128, b: u64| u64::try_from(a / u128::from(b)).ok();
        let mul = ratio(u128::from(tb) << 32, ticks)?;
        let second = ratio(u128::from(ticks) * u128::from(TIMEBASE_HZ), tb)?;
        let tb = old.map_or(now.tb + LEAD, |old| {
            // One more for what the two divisions drop.
            let behind = scaled(second, old.mul.saturating_sub(mul)) + 1;
            now.tb.max(old.at(now.tsc) + behind)
        });
        let tsc = now.tsc;
        Some((Self { tsc, tb, mul }, second))
    }
}

/// The line in use and the one before it, where every thread finds them.
///
/// The next line goes where the one before was, so a thread that lost its CPU in the middle of
/// reading that could take a new start with an old time, a second or more behind. The count tells
/// it: it goes up with every line, and a reading during which it did is made again.
pub struct Lines {
    /// How many there have been, the last bit saying which place the line is in, or [`NONE`].
    count: AtomicU64,
    /// The TSC at which the next one is due.
    due: AtomicU64,
    places: [[AtomicU64; 3]; 2],
}

/// No line now; the count goes on from the rest.
const NONE: u64 = 1 << 63;

/// What one look at the lines found.
#[derive(Clone, Copy, Debug)]
pub struct Look {
    pub count: u64,
    pub line: Option<Line>,
    pub tsc: u64,
    /// The next line is.
    pub due: bool,
}

impl Lines {
    pub const fn new() -> Self {
        Self {
            count: AtomicU64::new(NONE),
            due: AtomicU64::new(0),
            places: [const { [const { AtomicU64::new(0) }; 3] }; 2],
        }
    }

    pub fn count(&self) -> u64 {
        self.count.load(Ordering::Acquire)
    }

    #[inline]
    pub fn look(&self, clock: impl Fn() -> u64) -> Look {
        loop {
            let count = self.count();
            let tsc = clock();
            let (mut line, mut due) = (None, true);
            if count & NONE == 0 {
                let [from, tb, mul] = &self.places[(count & 1) as usize];
                line = Some(Line {
                    tsc: from.load(Ordering::Relaxed),
                    tb: tb.load(Ordering::Relaxed),
                    mul: mul.load(Ordering::Relaxed),
                });
                due = tsc >= self.due.load(Ordering::Relaxed);
            }
            // With the fence in `publish`: who read any of a later line sees the count it came after.
            fence(Ordering::Acquire);
            if self.count.load(Ordering::Relaxed) == count {
                return Look {
                    count,
                    line,
                    tsc,
                    due,
                };
            }
        }
    }

    /// `line` from now on, the next one due at `due`. One thread at a time, under a lock.
    pub fn publish(&self, line: Line, due: u64) {
        let count = (self.count.load(Ordering::Relaxed) & !NONE) + 1;
        fence(Ordering::Release);
        let new = [line.tsc, line.tb, line.mul];
        for (to, x) in self.places[(count & 1) as usize].iter().zip(new) {
            to.store(x, Ordering::Relaxed);
        }
        self.due.store(due, Ordering::Relaxed);
        self.count.store(count, Ordering::Release);
    }

    /// No line until the next. Under the same lock.
    pub fn forget(&self) {
        let count = (self.count.load(Ordering::Relaxed) & !NONE) + 1;
        self.count.store(count | NONE, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::{APART, Line, Lines, Pair, closest};
    use crate::clock::{TIMEBASE_HZ, rescale};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, Ordering};

    const TSC_HZ: u64 = 3_693_000_000;
    const QPC_HZ: u64 = 10_000_000;

    /// The two clocks at `ns`.
    fn tsc(ns: u64) -> u64 {
        rescale(ns, 1_000_000_000, TSC_HZ)
    }
    fn qpc(ns: u64) -> u64 {
        rescale(rescale(ns, 1_000_000_000, QPC_HZ), QPC_HZ, TIMEBASE_HZ)
    }

    /// Threads go on with what they read by while another measures and changes the line, for up
    /// to 20 ms on QPC and 100 ms on the line before; none of them then reads less than it had.
    #[test]
    fn no_change_of_line_steps_back() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut some = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        for _ in 0..2000 {
            // QPC is read up to 3 us after the TSC.
            let mut t = 30_000_000_000 + some(1_000_000);
            let mut pair = |t: u64| Pair {
                tsc: tsc(t),
                tb: qpc(t + some(3000)),
            };
            let base = pair(t);
            t += 50_100_000;
            let (mut line, _) = Line::next(None, base, pair(t)).expect("50 ms on");
            for late in [0, 100, 5000, 1_000_000, 20_000_000] {
                let (had, reads) = (qpc(t + late), line.at(tsc(t + late)));
                assert!(reads >= had, "{late} ns: {had}, then {reads}");
            }
            for _ in 0..8 {
                t += 1_000_000_000;
                let old = line;
                line = Line::next(Some(old), base, pair(t)).expect("a second on").0;
                for late in [0, 100, 5000, 1_000_000, 100_000_000] {
                    let (had, reads) = (old.at(tsc(t + late)), line.at(tsc(t + late)));
                    assert!(reads >= had, "{late} ns: {had}, then {reads}");
                }
                // And it stays the same clock: 0.2 ms of it, well under what a stop allows for.
                let off = line.at(tsc(t)).abs_diff(qpc(t));
                assert!(off < TIMEBASE_HZ / 5000, "{off} ticks off");
            }
        }
    }

    /// All three tries were interrupted: the line made of the best of them put a thread milliseconds
    /// ahead of those that still read QPC.
    #[test]
    fn no_measurement_is_better_than_a_wide_one() {
        let of = |apart: [u64; 3]| {
            let mut n = 0;
            closest(|| {
                n += 1;
                (
                    apart[n - 1],
                    Pair {
                        tsc: n as u64,
                        tb: 0,
                    },
                )
            })
            .map(|p| p.tsc)
        };
        assert_eq!(of([900_000, 200, 100]), Some(3));
        assert_eq!(of([900_000, APART, 80_000]), Some(2));
        assert_eq!(of([APART + 1, 400_000, 7_000_000]), None);
    }

    /// Its numbers belong together, which shows when a reader mixes two.
    const fn whole(n: u64) -> Line {
        Line {
            tsc: n,
            tb: 3 * n,
            mul: !n,
        }
    }

    /// A thread is held up in its look while two lines pass: it answered with half of each, or by
    /// the first of the three.
    #[test]
    fn a_look_held_up_for_two_lines_is_made_again() {
        let lines = Lines::new();
        assert!(lines.look(|| 1).line.is_none());
        for n in 1..=2 {
            lines.publish(whole(n), 10 * n);
        }
        let held = Cell::new(false);
        let look = lines.look(|| {
            if !held.replace(true) {
                lines.publish(whole(3), 30);
                lines.publish(whole(4), 40);
            }
            35
        });
        assert_eq!(look.line.map(|l| (l.tsc, l.tb, l.mul)), Some((4, 12, !4)));
        assert!(!look.due);
        assert_eq!((look.count, look.tsc), (lines.count(), 35));
        // Forgotten, and another made at once: no count comes back.
        lines.forget();
        assert!(lines.look(|| 35).line.is_none());
        lines.publish(whole(5), 50);
        assert!(lines.count() > look.count);
        assert!(lines.look(|| 50).due);
    }

    #[test]
    fn no_look_mixes_two_lines() {
        let lines = Lines::new();
        lines.publish(whole(1), 0);
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| {
                    let mut last = 0;
                    while !stop.load(Ordering::Relaxed) {
                        let Some(l) = lines.look(|| 0).line else {
                            continue;
                        };
                        let whole = whole(l.tsc);
                        assert_eq!((l.tb, l.mul), (whole.tb, whole.mul), "{}", l.tsc);
                        assert!(l.tsc >= last, "{last}, then {}", l.tsc);
                        last = l.tsc;
                    }
                });
            }
            for n in 2..400_000 {
                if n % 1000 == 0 {
                    lines.forget();
                }
                lines.publish(whole(n), 0);
            }
            stop.store(true, Ordering::Relaxed);
        });
    }

    #[test]
    fn a_line_waits_for_fifty_milliseconds() {
        let at = |ns| Pair {
            tsc: tsc(ns),
            tb: qpc(ns),
        };
        let base = at(1_000_000_000);
        assert!(Line::next(None, base, at(1_049_000_000)).is_none());
        assert!(Line::next(None, base, base).is_none());
        let (line, second) = Line::next(None, base, at(1_051_000_000)).expect("a line");
        assert!(second.abs_diff(TSC_HZ) < TSC_HZ / 10_000);
        // A reading from just before it starts.
        assert_eq!(line.at(line.tsc - 5), line.tb);
    }
}
