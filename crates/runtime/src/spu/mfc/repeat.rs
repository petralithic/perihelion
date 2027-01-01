//! The identical-transfer watchdog: a job re-issuing the same DMA is polling a value another
//! agent writes (a SPURS queue, an RSX label, a ring-space counter, a peer's completion flag),
//! and spinning its host thread on it starves whoever is meant to write it.
//!
//! After [`Policy::limit`] identical transfers in a row the watchdog backs off: it yields the
//! host thread for the first [`Policy::backoff_ms`] of the episode, where a healthy wait ends,
//! then takes short naps (20 us growing to 160, as [`super::super::idle`] does), since a game
//! thread may be waiting for this one to see the value. Only after [`Policy::sleep_ms`], longer
//! than any frame, does it sleep a millisecond per repeat. A GET within one line does better: it
//! sleeps until something writes that line ([`super::MfcEngine`]), and once it has, a later wait at
//! the same place doesn't yield first. Once the episode has lasted
//! [`Policy::warn_ms`] it says so, once, and keeps backing off.
//!
//! A run ends as soon as the transfer moves other data than the time before: the awaited value
//! came, and what follows is a new wait. The data is compared only past the limit.
//!
//! It never halts the SPU. The C engine used to halt it after the time limit, which stranded a
//! SPURS policy module waiting on a slow producer: the SPU stopped, nothing re-ran the policy,
//! and the PPU side waiting on that SPURS instance froze for good (the SPURS freeze). A real
//! SPU in that state is descheduled, not stopped, and that is what the back-off models.

/// The watchdog's state for one MFC engine: the last transfer, how often it came in a row,
/// whether this episode's warning is out, when the run reached the limit (0 before), and the hash
/// of the data it moved since then (0 before).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Repeat {
    pub last_ea: u32,
    pub last_lsa: u32,
    pub rep: u32,
    pub warned: u16,
    /// A run at this place got past yielding.
    pub slept: u16,
    pub since_ms: u64,
    pub data: u64,
}

/// Thresholds (`SPU_DMA_REPEAT_LIMIT`, `SPU_DMA_REPEAT_BACKOFF_MS`, `SPU_DMA_REPEAT_SLEEP_MS`,
/// `SPU_DMA_REPEAT_SECS`, `SPU_DMA_REPEAT_DATA`, `SPU_DMA_REPEAT_WAKE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    /// Repeats in a row before backing off (256).
    pub limit: u32,
    /// How long into an episode to yield rather than nap (2 ms).
    pub backoff_ms: u64,
    /// How long into an episode to nap rather than sleep a millisecond (100 ms: a game at 30 fps
    /// hands work over every 33).
    pub sleep_ms: u64,
    /// How long an episode lasts before the one warning (30 s).
    pub warn_ms: u64,
    /// Other data ends a run (`SPU_DMA_REPEAT_DATA=0`: only another address does,
    /// and nothing sleeps until a write, which takes knowing the data).
    pub data: bool,
    /// Sleep until the line is written, where that can be told (`SPU_DMA_REPEAT_WAKE=0`: naps).
    pub wake: bool,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            limit: 256,
            backoff_ms: 2,
            sleep_ms: 100,
            warn_ms: 30_000,
            data: true,
            wake: true,
        }
    }
}

/// How the issuing thread waits before the transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backoff {
    /// No wait.
    None,
    /// Yield the host thread.
    Yield,
    /// Sleep this many microseconds.
    Nap(u32),
    /// Sleep a millisecond.
    Sleep,
}

/// One transfer's verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    pub backoff: Backoff,
    /// The episode just passed [`Policy::warn_ms`]: report it (once per episode).
    pub warn: bool,
    /// The run just reached the limit: an episode starts.
    pub began: bool,
    /// A new transfer ended a run that had reached the limit: the run, as it ended.
    pub ended: Option<Repeat>,
}

impl Step {
    const PASS: Self = Self {
        backoff: Backoff::None,
        warn: false,
        began: false,
        ended: None,
    };
}

impl Repeat {
    /// A new run at `ea` and `lsa`.
    #[must_use]
    pub const fn new(last_ea: u32, last_lsa: u32) -> Self {
        Self {
            last_ea,
            last_lsa,
            rep: 0,
            warned: 0,
            slept: 0,
            since_ms: 0,
            data: 0,
        }
    }

    /// Whether the run is past the limit, so that [`Self::moved`] wants the data.
    #[must_use]
    pub const fn waiting(&self) -> bool {
        self.since_ms != 0
    }

    /// The transfer just counted moved `data`. If that isn't what the one before it moved, the
    /// run starts again: returns it as it ended.
    pub fn moved(&mut self, data: &[u8]) -> Option<Self> {
        let hash = hash(data);
        if self.data == 0 || self.data == hash {
            self.data = hash;
            return None;
        }
        let ended = *self;
        *self = Self {
            slept: self.slept,
            ..Self::new(self.last_ea, self.last_lsa)
        };
        Some(ended)
    }

    /// Whether `data` is what the last transfer past the limit moved.
    #[must_use]
    pub fn same(&self, data: &[u8]) -> bool {
        self.data == hash(data)
    }

    /// Counts one transfer to `ea` from `lsa` at `now_ms` (read only once the run reaches the
    /// limit, so the common case never reads a clock).
    pub fn step(
        &mut self,
        ea: u32,
        lsa: u32,
        policy: Policy,
        now_ms: impl FnOnce() -> u64,
    ) -> Step {
        if (ea, lsa) != (self.last_ea, self.last_lsa) {
            let ended = (self.rep >= policy.limit).then_some(*self);
            *self = Self::new(ea, lsa);
            return Step {
                ended,
                ..Step::PASS
            };
        }
        self.rep = self.rep.saturating_add(1);
        if self.rep < policy.limit {
            return Step::PASS;
        }
        let now = now_ms();
        let began = self.since_ms == 0;
        if began {
            self.since_ms = now;
        }
        let elapsed = now.saturating_sub(self.since_ms);
        let warn = self.warned == 0 && elapsed >= policy.warn_ms;
        if warn {
            self.warned = 1;
        }
        let yields = elapsed < policy.backoff_ms && !(policy.wake && self.slept != 0);
        // The first one: its data is what the next is compared with.
        let backoff = if began || yields {
            Backoff::Yield
        } else if elapsed < policy.sleep_ms {
            // Doubled every 8 ms.
            Backoff::Nap(20 << (elapsed.saturating_sub(policy.backoff_ms) / 8).min(3))
        } else {
            Backoff::Sleep
        };
        self.slept |= u16::from(backoff != Backoff::Yield);
        Step {
            backoff,
            warn,
            began,
            ended: None,
        }
    }
}

/// Never 0.
fn hash(data: &[u8]) -> u64 {
    const PRIME: u64 = 0x0100_0000_01B3;
    let (words, rest) = data.as_chunks::<8>();
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    let last = rest.iter().fold(0, |a, &b| a << 8 | u64::from(b));
    for w in words.iter().map(|w| u64::from_ne_bytes(*w)).chain([last]) {
        h = (h ^ w).wrapping_mul(PRIME);
        h ^= h >> 32;
    }
    h | 1
}

#[cfg(test)]
mod tests {
    use super::*;

    const EA: u32 = 0xF6_ED80;
    const LSA: u32 = 0xD00;

    #[test]
    fn yields_naps_sleeps_warns_once_and_never_stops_backing_off() {
        let policy = Policy {
            limit: 4,
            ..Policy::default()
        };
        let mut r = Repeat::default();
        let at = |r: &mut Repeat, ms: u64| r.step(EA, LSA, policy, || ms);
        // The first transfer starts the run; three repeats stay below the limit.
        for _ in 0..4 {
            assert_eq!(at(&mut r, 1_000), Step::PASS);
        }
        let s = at(&mut r, 1_000);
        assert_eq!((s.backoff, s.began, s.warn), (Backoff::Yield, true, false));
        assert_eq!(at(&mut r, 1_001).backoff, Backoff::Yield);
        for (ms, us) in [
            (1_002, 20),
            (1_010, 40),
            (1_018, 80),
            (1_026, 160),
            (1_099, 160),
        ] {
            assert_eq!(at(&mut r, ms).backoff, Backoff::Nap(us));
        }
        assert_eq!(at(&mut r, 1_100).backoff, Backoff::Sleep);
        assert_eq!(at(&mut r, 30_999).backoff, Backoff::Sleep);
        let s = at(&mut r, 31_000);
        assert_eq!((s.backoff, s.warn, s.began), (Backoff::Sleep, true, false));
        // The freeze fix: past the time limit nothing halts; it warns once and keeps waiting.
        for ms in [31_001, 90_000, 3_600_000] {
            let s = at(&mut r, ms);
            assert_eq!((s.backoff, s.warn), (Backoff::Sleep, false));
        }
        // A different transfer ends the episode and re-arms the warning.
        let before = r;
        let s = r.step(0xF6_F200, LSA, policy, || {
            unreachable!("no clock below the limit")
        });
        assert_eq!(s.ended, Some(before));
        assert_eq!(r, Repeat::new(0xF6_F200, LSA));
    }

    #[test]
    fn other_data_ends_the_run() {
        let mut r = Repeat {
            rep: 300,
            since_ms: 5,
            ..Repeat::new(EA, LSA)
        };
        assert!(r.waiting());
        for _ in 0..3 {
            assert_eq!(r.moved(&[0; 16]), None);
        }
        let before = r;
        let mut b = [0; 16];
        b[15] = 1;
        assert_eq!(r.moved(&b), Some(before));
        assert_eq!(r, Repeat::new(EA, LSA));
        assert!(!r.waiting());
    }

    #[test]
    fn a_place_that_slept_before_yields_only_once() {
        for wake in [true, false] {
            let policy = Policy {
                limit: 4,
                wake,
                ..Policy::default()
            };
            let mut r = Repeat::new(EA, LSA);
            let run = |r: &mut Repeat, ms| {
                while r.step(EA, LSA, policy, || ms).backoff == Backoff::None {}
                r.step(EA, LSA, policy, || ms + 1).backoff
            };
            assert_eq!(run(&mut r, 10), Backoff::Yield);
            assert_eq!(r.step(EA, LSA, policy, || 12).backoff, Backoff::Nap(20));
            r.moved(&[0]);
            assert!(r.moved(&[1]).is_some());
            let again = if wake {
                Backoff::Nap(20)
            } else {
                Backoff::Yield
            };
            assert_eq!(run(&mut r, 20), again);
        }
    }

    #[test]
    fn every_byte_counts_at_every_size() {
        for size in [1, 2, 4, 8, 16, 20, 128] {
            let zero = hash(&vec![0; size]);
            for i in 0..size {
                let mut b = vec![0; size];
                b[i] = 0x80;
                assert_ne!(hash(&b), zero, "byte {i} of {size}");
            }
        }
    }

    #[test]
    fn the_count_saturates_instead_of_wrapping_back_below_the_limit() {
        let mut r = Repeat {
            rep: u32::MAX - 1,
            since_ms: 5,
            ..Repeat::new(EA, LSA)
        };
        for _ in 0..3 {
            assert_ne!(
                r.step(EA, LSA, Policy::default(), || 6).backoff,
                Backoff::None
            );
        }
        assert_eq!(r.rep, u32::MAX);
    }

    #[test]
    fn a_run_below_the_limit_ends_without_an_episode() {
        let mut r = Repeat::new(EA, LSA);
        r.rep = 10;
        assert_eq!(r.step(EA + 16, LSA, Policy::default(), || 0).ended, None);
    }
}
