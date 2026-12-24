//! SPURS kernel admission: whether a pass offers a free policy-module slot to a workload, and
//! what admitting it spends.
//!
//! Ported from ps3recomp's `libs/spurs/cellSpurs.c` (`spurs_try_claim`'s admission test and
//! `spurs_idle_max`), MIT, see CREDITS.md, with upstream #756's opt-in real-kernel admission.
//!
//! The default admits on a ready count, a signal bit or the workload flag, and spends one unit
//! of the ready count each time. Work that arrives without a kick is found by idle probes,
//! backed off per workload to every 2^n-th kernel pass.
//!
//! `SPURS_IDLE_PROBE=0` admits the way the real kernel does: no probes, and the ready count is
//! not spent. It is the number of SPUs the workload asks for, the workload stays runnable while
//! the count exceeds its contention, and its own policy module stores it back to zero when it
//! runs out of work. Signal bits and the workload flag are consumed either way. A WWS job
//! manager that asks once with a count of 1, clears it when its list is drained, and asserts
//! when it finds its workload still contended by a probe needs this.

use std::sync::OnceLock;

/// What the guest's workload state says this pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Kick {
    /// The workload's ready count (`wklReadyCount`).
    pub ready: u32,
    /// Policy modules of this workload running now (its contention).
    pub active: u32,
    /// Its signal bit is set.
    pub signalled: bool,
    /// The PPU stored 0 into the workload flag naming it.
    pub flagged: bool,
}

/// The kernel's pass state for the workload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pass {
    /// This pass was started by a kick (a probe pass is not).
    pub kick_pass: bool,
    /// The kernel's pass counter.
    pub pass_no: u32,
    /// The workload's idle back-off, as log2 of its probe cadence.
    pub idle: u32,
}

/// The admission rule (`SPURS_IDLE_PROBE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// Probes, and each admission spends one ready unit (the default).
    Probing,
    /// The real kernel's: no probes, the ready count left as the guest wrote it.
    Real,
}

/// What the pass does with the workload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admit {
    /// Not this pass.
    No,
    /// Admitted on a kick: the idle back-off resets.
    Kicked,
    /// Admitted as an idle probe.
    Probe,
}

impl Rule {
    /// The rule `SPURS_IDLE_PROBE` selects. Read once.
    #[must_use]
    pub fn current() -> Self {
        static RULE: OnceLock<Rule> = OnceLock::new();
        *RULE.get_or_init(|| {
            let real = std::env::var_os("SPURS_IDLE_PROBE")
                .is_some_and(|v| v.as_encoded_bytes().first() == Some(&b'0'));
            if real { Self::Real } else { Self::Probing }
        })
    }

    /// Whether admitting spends a unit of the ready count.
    #[must_use]
    pub const fn spends_ready(self) -> bool {
        matches!(self, Self::Probing)
    }

    /// Whether the workload is offered a slot this pass.
    #[must_use]
    pub const fn admit(self, k: Kick, p: Pass) -> Admit {
        let ready = match self {
            Self::Probing => k.ready != 0,
            Self::Real => k.ready > k.active,
        };
        if ready || k.signalled || k.flagged {
            return Admit::Kicked;
        }
        let off_cadence = match 1u32.checked_shl(p.idle) {
            Some(n) => p.pass_no & (n - 1) != 0,
            None => true,
        };
        if p.kick_pass || matches!(self, Self::Real) || off_cadence {
            Admit::No
        } else {
            Admit::Probe
        }
    }
}

/// `SPURS_IDLE_MAX=<n>` (default 4, clamped to 0..=8): the cap of the idle back-off.
///
/// A module
/// run that finds no work doubles its workload's probe interval up to every 2^n-th pass; 0
/// probes every enabled workload every pass. Read once.
#[must_use]
pub fn idle_max() -> u32 {
    static MAX: OnceLock<u32> = OnceLock::new();
    *MAX.get_or_init(|| parse_idle_max(std::env::var("SPURS_IDLE_MAX").ok().as_deref()))
}

/// `SPURS_IDLE_MAX`'s value as C's `atoi` read it, clamped; unset or empty gives 4.
fn parse_idle_max(v: Option<&str>) -> u32 {
    let Some(s) = v.filter(|s| !s.is_empty()) else {
        return 4;
    };
    // atoi: leading whitespace, an optional sign, then digits; anything else stops it.
    let s = s.trim_start();
    let (neg, digits) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let n: u32 = digits
        .bytes()
        .take_while(u8::is_ascii_digit)
        .fold(0u32, |n, d| {
            n.saturating_mul(10).saturating_add(u32::from(d - b'0'))
        });
    if neg { 0 } else { n.min(8) }
}

#[cfg(test)]
mod tests {
    use super::{Admit, Kick, Pass, Rule, parse_idle_max};

    /// The C test before #756, as it was: kicked, or offered (probe) when not skipped.
    fn old(k: Kick, p: Pass) -> Admit {
        let kicked = k.ready != 0 || k.signalled || k.flagged;
        if kicked {
            return Admit::Kicked;
        }
        if p.kick_pass || (p.pass_no & ((1u32 << p.idle) - 1)) != 0 {
            Admit::No
        } else {
            Admit::Probe
        }
    }

    fn all() -> impl Iterator<Item = (Kick, Pass)> {
        let mut v = Vec::new();
        for ready in 0..4 {
            for active in 0..3 {
                for bits in 0..8u32 {
                    for pass_no in 0..20 {
                        for idle in 0..=8 {
                            v.push((
                                Kick {
                                    ready,
                                    active,
                                    signalled: bits & 1 != 0,
                                    flagged: bits & 2 != 0,
                                },
                                Pass {
                                    kick_pass: bits & 4 != 0,
                                    pass_no,
                                    idle,
                                },
                            ));
                        }
                    }
                }
            }
        }
        v.into_iter()
    }

    #[test]
    fn the_default_matches_the_old_c() {
        for (k, p) in all() {
            assert_eq!(Rule::Probing.admit(k, p), old(k, p), "{k:?} {p:?}");
        }
        assert!(Rule::Probing.spends_ready());
    }

    #[test]
    fn the_real_rule_never_probes_and_admits_past_contention() {
        for (k, p) in all() {
            let a = Rule::Real.admit(k, p);
            assert_ne!(a, Admit::Probe);
            let kicked = k.ready > k.active || k.signalled || k.flagged;
            assert_eq!(a == Admit::Kicked, kicked, "{k:?} {p:?}");
        }
        assert!(!Rule::Real.spends_ready());
        // A count of 1 with one module running is satisfied: not admitted again.
        let k = Kick {
            ready: 1,
            active: 1,
            ..Kick::default()
        };
        assert_eq!(Rule::Real.admit(k, Pass::default()), Admit::No);
    }

    #[test]
    fn idle_max_reads_as_atoi_did() {
        assert_eq!(parse_idle_max(None), 4);
        assert_eq!(parse_idle_max(Some("")), 4);
        assert_eq!(parse_idle_max(Some("0")), 0);
        assert_eq!(parse_idle_max(Some("6")), 6);
        assert_eq!(parse_idle_max(Some("12")), 8);
        assert_eq!(parse_idle_max(Some("-3")), 0);
        assert_eq!(parse_idle_max(Some(" 3x")), 3);
        assert_eq!(parse_idle_max(Some("x")), 0);
    }
}
