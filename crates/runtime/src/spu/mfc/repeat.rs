//! The identical-transfer watchdog: a job re-issuing the same DMA is polling a value another
//! agent writes (a SPURS queue, an RSX label, a ring-space counter, a peer's completion flag),
//! and spinning its host thread on it starves whoever is meant to write it.
//!
//! After [`Policy::limit`] identical transfers in a row the watchdog backs off: it yields the
//! host thread for the first [`Policy::backoff_ms`] of the episode, where a healthy wait ends,
//! then sleeps a millisecond per repeat. Once the episode has lasted [`Policy::warn_ms`] it says
//! so, once, and keeps backing off.
//!
//! It never halts the SPU. The C engine used to halt it after the time limit, which stranded a
//! SPURS policy module waiting on a slow producer: the SPU stopped, nothing re-ran the policy,
//! and the PPU side waiting on that SPURS instance froze for good (the SPURS freeze). A real
//! SPU in that state is descheduled, not stopped, and that is what the back-off models.

/// The watchdog's state for one MFC engine: the last transfer, how often it came in a row,
/// whether this episode's warning is out, and when the run reached the limit (0 before).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Repeat {
    pub last_ea: u32,
    pub last_lsa: u32,
    pub rep: u32,
    pub warned: u32,
    pub since_ms: u64,
}

/// Thresholds (`SPU_DMA_REPEAT_LIMIT`, `SPU_DMA_REPEAT_BACKOFF_MS`, `SPU_DMA_REPEAT_SECS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    /// Repeats in a row before backing off (256).
    pub limit: u32,
    /// How long into an episode to yield rather than sleep (2 ms).
    pub backoff_ms: u64,
    /// How long an episode lasts before the one warning (30 s).
    pub warn_ms: u64,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            limit: 256,
            backoff_ms: 2,
            warn_ms: 30_000,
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
            since_ms: 0,
        }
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
        let backoff = if elapsed < policy.backoff_ms {
            Backoff::Yield
        } else {
            Backoff::Sleep
        };
        Step {
            backoff,
            warn,
            began,
            ended: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EA: u32 = 0xF6_ED80;
    const LSA: u32 = 0xD00;

    #[test]
    fn yields_then_sleeps_then_warns_once_and_never_stops_backing_off() {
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
        assert_eq!(at(&mut r, 1_002).backoff, Backoff::Sleep);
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
