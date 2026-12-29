//! The GCM FIFO walker.
//!
//! What lives here: how a command word decodes (JUMP, CALL, RETURN, a method header), when a
//! semaphore release publishes `get` before its label lands, when an SPU transfer wakes the
//! walker, and the clock `GET_REPORT` stamps its reports with. The drain pass that asks these
//! is [`drain`], and [`host`] runs it.
//!
//! Upstream ps3recomp fixes brought in here (MIT, see CREDITS.md):
//! - #797: an NV4097 back-end or texture-read semaphore release (0x1D70, 0x1D74) publishes
//!   `get` past its command before the label lands, as the NV406E release (0x6C) already did.
//! - #816: `PS3RECOMP_GCM_SPU_PUT_KICK=1` wakes the walker when an SPU transfer covers the
//!   control register's put word. Off, the walker sleeps out its idle wait as before.
//! - #753: `PS3RECOMP_GCM_REPORT_BUSY_SCALE=<0..1>` leaves that share of the walker's own
//!   drain time out of the report clock. 1 (the default) is the plain host time.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{MutexGuard, OnceLock, PoisonError};

/// A FIFO command word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Word {
    /// JUMP, old (`0x20000000 | offset`) or new (`offset | 1`) form, to an IO offset.
    Jump(u32),
    /// CALL (`offset | 2`).
    Call(u32),
    /// RETURN (`0x00020000`).
    Ret,
    /// A method header: `count` data words follow for subchannel `subch`, to `method`
    /// and on (`incrementing`) or all to `method`.
    Methods {
        method: u32,
        count: u32,
        subch: u32,
        incrementing: bool,
    },
    /// Anything else (the walker's own special words included).
    Other,
}

/// Decodes `w` in the order the walker tests it: a JUMP first, then CALL, RETURN and a
/// method header.
#[must_use]
pub const fn decode(w: u32) -> Word {
    if w >> 29 == 1 {
        return Word::Jump(w & 0x1FFF_FFFC);
    }
    if w & 0xE000_0003 == 1 {
        return Word::Jump(w & 0xFFFF_FFFC);
    }
    if w & 3 == 2 {
        return Word::Call(w & 0x1FFF_FFFC);
    }
    if w == 0x0002_0000 {
        return Word::Ret;
    }
    let ty = w >> 29;
    if ty == 0 || ty == 2 {
        return Word::Methods {
            method: w & 0x1FFC,
            count: (w >> 18) & 0x7FF,
            subch: (w >> 13) & 7,
            incrementing: ty == 0,
        };
    }
    Word::Other
}

/// Whether a 3D-engine method is a semaphore release that publishes `get` past its command
/// before its label lands (#797): a guest that sees the label must also see `get` past it.
#[must_use]
pub const fn nv4097_release_publishes_get(method: u32) -> bool {
    method == 0x1D70 || method == 0x1D74
}

fn flag_is_1(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v.as_encoded_bytes() == b"1")
}

static SPU_PUT_KICKS: AtomicU64 = AtomicU64::new(0);

/// `PS3RECOMP_GCM_SPU_PUT_KICK=1` (#816), read once.
#[must_use]
pub fn spu_put_kick_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = flag_is_1("PS3RECOMP_GCM_SPU_PUT_KICK");
        if on {
            eprintln!("[gcm] an SPU DMA over the put word wakes the FIFO walker");
        }
        on
    })
}

/// A transfer `[ea, ea + size)` covers the 32-bit word at `put_ea` (wrapping, as unsigned).
#[must_use]
pub const fn covers(ea: u32, size: u32, put_ea: u32) -> bool {
    size != 0 && put_ea.wrapping_sub(ea) < size
}

/// Whether an SPU transfer wakes the walker (#816): the setting is on and it covers put.
#[must_use]
pub fn spu_put_kick(ea: u32, size: u32, put_ea: u32) -> bool {
    let kick = covers(ea, size, put_ea) && spu_put_kick_on();
    if kick {
        SPU_PUT_KICKS.fetch_add(1, Ordering::Relaxed);
    }
    kick
}

/// The clock `GET_REPORT` stamps reports with (#753).
///
/// The host's monotonic time less `1 - scale` of the time the walker spent in drain passes:
/// a report's stamp is when the RSX reached the command, and the walker reaches it only after
/// converting every draw before it on the host. Scale 1 is the plain host time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReportClock {
    pub scale: f64,
    pub busy_ns: u64,
    pub drain_t0: u64,
    pub in_drain: bool,
}

impl ReportClock {
    /// A scale outside 0..=1 (or not a number) is 1.
    #[must_use]
    pub const fn new(scale: f64) -> Self {
        Self {
            scale: if scale >= 0.0 && scale <= 1.0 {
                scale
            } else {
                1.0
            },
            busy_ns: 0,
            drain_t0: 0,
            in_drain: false,
        }
    }

    /// A `PS3RECOMP_GCM_REPORT_BUSY_SCALE` value: unset, empty, not a number or with trailing
    /// text (other than blanks) is 1, so a value meant to turn the knob off never turns it
    /// fully on.
    #[must_use]
    pub fn parse_scale(s: Option<&str>) -> f64 {
        let Some(s) = s.filter(|s| !s.is_empty()) else {
            return 1.0;
        };
        // strtod skips leading whitespace; trailing blanks are allowed.
        s.trim_start()
            .trim_end_matches([' ', '\t'])
            .parse::<f64>()
            .unwrap_or(1.0)
    }

    /// The report clock counts drain time at all.
    #[must_use]
    pub fn hides_drain(&self) -> bool {
        self.scale < 1.0
    }

    pub const fn drain_begin(&mut self, now: u64) {
        self.drain_t0 = now;
        self.in_drain = true;
    }

    pub const fn drain_end(&mut self, now: u64) {
        if self.in_drain && now > self.drain_t0 {
            self.busy_ns += now - self.drain_t0;
        }
        self.in_drain = false;
    }

    /// The stamp for host time `now`, strictly after `last`.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the C it replaces converts the same way"
    )]
    pub fn stamp(&self, now: u64, last: u64) -> u64 {
        let t = if self.scale < 1.0 {
            let mut busy = self.busy_ns;
            if self.in_drain && now > self.drain_t0 {
                busy += now - self.drain_t0;
            }
            let hidden = (busy as f64 * (1.0 - self.scale)) as u64;
            now.saturating_sub(hidden)
        } else {
            now
        };
        if t <= last { last + 1 } else { t }
    }
}

/// The walker's report clock; only the walker touches it, under its FIFO lock.
struct Shared {
    clock: std::sync::Mutex<ReportClock>,
    hides: AtomicBool,
}

fn shared() -> &'static Shared {
    static S: OnceLock<Shared> = OnceLock::new();
    S.get_or_init(|| {
        let v = std::env::var("PS3RECOMP_GCM_REPORT_BUSY_SCALE").ok();
        let c = ReportClock::new(ReportClock::parse_scale(v.as_deref()));
        Shared {
            hides: AtomicBool::new(c.hides_drain()),
            clock: std::sync::Mutex::new(c),
        }
    })
}

/// The stamp for host time `now`, strictly after `last`, the one handed out before.
pub fn report_stamp(now: u64, last: u64) -> u64 {
    shared()
        .clock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .stamp(now, last)
}

/// The report clock over a pass.
pub mod report_clock {
    use super::{MutexGuard, Ordering, PoisonError, ReportClock, shared};
    use crate::clock::guest_ns;

    fn clock() -> MutexGuard<'static, ReportClock> {
        shared()
            .clock
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// A pass, from here to where this is dropped. `None` when nothing is left out of the clock.
    #[must_use]
    pub fn in_drain() -> Option<Timed> {
        shared().hides.load(Ordering::Relaxed).then(|| {
            clock().drain_begin(guest_ns());
            Timed
        })
    }

    pub struct Timed;

    impl Drop for Timed {
        fn drop(&mut self) {
            clock().drain_end(guest_ns());
        }
    }
}

pub mod drain;
#[cfg(not(test))]
pub mod host;
pub mod notes;

#[cfg(test)]
mod tests;
