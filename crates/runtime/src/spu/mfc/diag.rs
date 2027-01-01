//! The engine's switches and reports, read from the environment once.
//!
//! The C engine tested about fifty environment-gated diagnostics on every command, each a
//! static of its own, many of them probes for one title's bring-up. These are the general ones;
//! with none set, a transfer tests the single [`Diag::on`] flag. The reports the engine always
//! makes (a rejected transfer, a parked list) are rate-limited through [`Diag::first`].

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use super::repeat::Policy;

/// `SPU_DMATRACE`: which images' commands to trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trace {
    Image(i32),
    All,
}

/// Rate limits for the reports, each a running count.
#[derive(Default)]
pub struct Counts {
    pub malformed: AtomicU32,
    pub sdcrz: AtomicU32,
    pub uncommitted: AtomicU32,
    pub lane: AtomicU32,
    pub list_issue: AtomicU32,
    pub stall: AtomicU32,
    pub resume: AtomicU32,
    pub ack_unparked: AtomicU32,
    pub sync_put: AtomicU32,
    pub trace: AtomicU32,
    pub range: AtomicU32,
    pub watch_ea: AtomicU32,
    pub watch_lsa: AtomicU32,
    pub dump_get: AtomicU32,
    pub mfc_trace: AtomicU32,
    pub irq: AtomicU32,
    pub repeat_log: AtomicU32,
    /// Policy-module trace lines printed (the first 96 commands in policy mode, then 256 more
    /// while the barrier watch is armed).
    pub pm: AtomicU32,
    pub pm_post: AtomicU32,
}

pub struct Diag {
    /// Any per-transfer diagnostic is on.
    pub on: bool,
    /// `SPU_DMA_LAX`: perform malformed transfers instead of rejecting them.
    pub lax: bool,
    pub trace: Option<Trace>,
    /// `SPU_DMA_RANGE=<lo>-<hi>` (or `lo:hi`, hex guest addresses): transfers touching it, the
    /// first `SPU_DMA_RANGE_MAX` (64).
    pub range: Option<(u32, u32)>,
    pub range_max: u32,
    /// `SPU_WATCHEA=<hex>`: transfers covering this guest word, the first 12 then every
    /// `SPU_WATCHEA_EVERY`-th (64), with the word after the transfer.
    pub watch_ea: Option<u32>,
    pub watch_ea_every: u32,
    /// `SPU_WATCHLSA=<hex>`: the same for a local store word.
    pub watch_lsa: Option<u32>,
    /// `SPU_DUMP_GET=<ea>`: the source bytes of the first GET from that address.
    pub dump_get: Option<u32>,
    /// `SPU_LS_WATCH`: GETs landing on the runtime's watched local store lines.
    pub ls_watch: bool,
    /// `SPU_LOCKGUARD`: the runtime's lock guard sees every PUT.
    pub lockguard: bool,
    /// `SPU_MFC_TRACE`: every 65536th transfer (level 2: the first 192 too).
    pub mfc_trace: u32,
    /// `SPU_DMA_SKIP_DUMP`: the payload of a transfer skipped for uncommitted memory.
    pub skip_dump: bool,
    /// `SPU_IRQTRACE`: `MFC_RdListStallStat` reads.
    pub irq_trace: bool,
    pub repeat: Policy,
    /// `SPU_DMA_REPEAT_LOG=<n>`: the first n repeat episodes as they end.
    pub repeat_log: u32,
    pub n: Counts,
}

fn var(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// A hexadecimal number, with or without `0x`.
fn hex(s: &str) -> Option<u32> {
    let s = s.trim();
    u32::from_str_radix(
        s.strip_prefix("0x")
            .or_else(|| s.strip_prefix("0X"))
            .unwrap_or(s),
        16,
    )
    .ok()
}

/// A number in C's `strtoul(s, 0, 0)` bases: `0x` hex, a leading 0 octal, else decimal.
fn num(s: &str) -> Option<u64> {
    let s = s.trim();
    if let Some(h) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(h, 16).ok()
    } else if s.len() > 1 && s.starts_with('0') {
        u64::from_str_radix(&s[1..], 8).ok()
    } else {
        s.parse().ok()
    }
}

/// `lo-hi` or `lo:hi`, hex.
fn hex_range(s: &str) -> Option<(u32, u32)> {
    let (lo, hi) = s.split_once(['-', ':', ','])?;
    Some((hex(lo)?, hex(hi)?)).filter(|(lo, hi)| lo < hi)
}

impl Diag {
    fn from_env() -> Self {
        let set = |name| var(name).is_some();
        let trace = var("SPU_DMATRACE").map(|e| match e.as_str() {
            "all" | "ALL" => Trace::All,
            n => Trace::Image(num(n).map_or(-1, |n| n as i32)),
        });
        if let Some(t) = trace {
            eprintln!(
                "[DMA] SPU_DMATRACE armed for {}",
                match t {
                    Trace::All => "ALL images".into(),
                    Trace::Image(i) =>
                        format!("image id {i} (a bare number is an IMAGE ID, not on/off)"),
                }
            );
        }
        let range = var("SPU_DMA_RANGE").as_deref().and_then(hex_range);
        let watch_ea = var("SPU_WATCHEA").as_deref().and_then(hex);
        let watch_lsa = var("SPU_WATCHLSA").as_deref().and_then(hex);
        let dump_get = var("SPU_DUMP_GET")
            .as_deref()
            .and_then(num)
            .map(|n| n as u32)
            .filter(|&n| n != 0);
        let (ls_watch, lockguard) = (set("SPU_LS_WATCH"), set("SPU_LOCKGUARD"));
        let mfc_trace = var("SPU_MFC_TRACE").map_or(0, |e| num(&e).map_or(1, |n| n.max(1) as u32));
        let mut repeat = Policy::default();
        if let Some(n) = var("SPU_DMA_REPEAT_LIMIT").as_deref().and_then(num) {
            repeat.limit = (n as u32).max(1);
        }
        if let Some(n) = var("SPU_DMA_REPEAT_SECS").as_deref().and_then(num) {
            repeat.warn_ms = n.saturating_mul(1000);
        }
        if let Some(n) = var("SPU_DMA_REPEAT_BACKOFF_MS").as_deref().and_then(num) {
            repeat.backoff_ms = n;
        }
        if let Some(n) = var("SPU_DMA_REPEAT_SLEEP_MS").as_deref().and_then(num) {
            repeat.sleep_ms = n;
        }
        if let Some(n) = var("SPU_DMA_REPEAT_DATA").as_deref().and_then(num) {
            repeat.data = n != 0;
        }
        if let Some(n) = var("SPU_DMA_REPEAT_WAKE").as_deref().and_then(num) {
            repeat.wake = n != 0;
        }
        Self {
            on: trace.is_some()
                || range.is_some()
                || watch_ea.is_some()
                || watch_lsa.is_some()
                || dump_get.is_some()
                || ls_watch
                || lockguard
                || mfc_trace != 0,
            lax: set("SPU_DMA_LAX"),
            trace,
            range,
            range_max: var("SPU_DMA_RANGE_MAX")
                .as_deref()
                .and_then(num)
                .map_or(64, |n| n as u32),
            watch_ea,
            watch_ea_every: var("SPU_WATCHEA_EVERY")
                .as_deref()
                .and_then(num)
                .map_or(64, |n| (n as u32).max(1)),
            watch_lsa,
            dump_get,
            ls_watch,
            lockguard,
            mfc_trace,
            skip_dump: set("SPU_DMA_SKIP_DUMP"),
            irq_trace: set("SPU_IRQTRACE"),
            repeat,
            repeat_log: var("SPU_DMA_REPEAT_LOG")
                .as_deref()
                .and_then(num)
                .map_or(0, |n| n as u32),
            n: Counts::default(),
        }
    }

    /// The process's switches.
    #[inline]
    pub fn get() -> &'static Self {
        static D: OnceLock<Diag> = OnceLock::new();
        D.get_or_init(Self::from_env)
    }

    /// Whether report `c` is among its first `limit`.
    pub fn first(c: &AtomicU32, limit: u32) -> bool {
        c.load(Ordering::Relaxed) < limit && c.fetch_add(1, Ordering::Relaxed) < limit
    }

    /// Whether `[ea, ea + size)` touches `SPU_DMA_RANGE`.
    pub fn in_range(&self, ea: u32, size: u32) -> bool {
        self.range
            .is_some_and(|(lo, hi)| ea < hi && u64::from(ea) + u64::from(size) > u64::from(lo))
    }

    /// Whether command tracing covers `image`.
    pub fn traces(&self, image: i32) -> bool {
        match self.trace {
            Some(Trace::All) => true,
            Some(Trace::Image(i)) => i == image,
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_numbers_as_the_c_did() {
        assert_eq!(hex("0x2DF008"), Some(0x2D_F008));
        assert_eq!(hex("10800"), Some(0x1_0800));
        assert_eq!(num("256"), Some(256));
        assert_eq!(num("0x100"), Some(256));
        assert_eq!(num("010"), Some(8));
        assert_eq!(
            hex_range("CB000000-CE000000"),
            Some((0xCB00_0000, 0xCE00_0000))
        );
        assert_eq!(
            hex_range("0xCB000000:0xCE000000"),
            Some((0xCB00_0000, 0xCE00_0000))
        );
        assert_eq!(hex_range("10"), None);
    }

    #[test]
    fn first_counts_up_to_its_limit() {
        let c = AtomicU32::new(0);
        assert_eq!((0..5).filter(|_| Diag::first(&c, 3)).count(), 3);
    }
}
