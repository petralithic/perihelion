//! `SPU_CHHIST=<n>`: which channels each SPU uses, printed every `n` accesses (2000 without a
//! number). Reads, writes and counts are told apart, and SPUs too: a worker that polls a count
//! and one that never issues a command look the same in a sum.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Mutex, PoisonError};

use crate::spu::mfc::SpuCtx;

/// Accesses between reports; 0 when off, and -1 until the first access has read the environment.
/// Lifted code stores the MFC parameters itself while this is 0.
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals, reason = "the C name")]
pub static g_spu_chhist_wr: AtomicI32 = AtomicI32::new(-1);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Op {
    Read,
    Write,
    Count,
}

#[derive(Default)]
struct Seen {
    total: u64,
    /// By SPU, then operation and channel.
    by: BTreeMap<(u32, Op, u32), u64>,
}

static SEEN: Mutex<Seen> = Mutex::new(Seen {
    total: 0,
    by: BTreeMap::new(),
});

/// Counts an access, if the histogram is on.
///
/// # Safety
/// `ctx` is the calling thread's live context.
#[inline(always)]
pub unsafe fn note(ctx: *const SpuCtx, op: Op, channel: u32) {
    if g_spu_chhist_wr.load(Ordering::Relaxed) != 0 {
        // SAFETY: the caller's.
        count(unsafe { (*ctx).spu_id }, op, channel);
    }
}

#[cold]
fn count(spu: u32, op: Op, channel: u32) {
    let mut every = g_spu_chhist_wr.load(Ordering::Relaxed);
    if every < 0 {
        every = std::env::var("SPU_CHHIST").map_or(0, |v| parse(&v));
        g_spu_chhist_wr.store(every, Ordering::Relaxed);
    }
    let Ok(every @ 1..) = u64::try_from(every) else {
        return;
    };
    let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
    seen.total += 1;
    *seen.by.entry((spu, op, channel)).or_default() += 1;
    if seen.total.is_multiple_of(every) {
        eprint!("{}", report(&seen));
    }
}

fn parse(v: &str) -> i32 {
    v.trim().parse().ok().filter(|&n| n > 0).unwrap_or(2000)
}

fn report(seen: &Seen) -> String {
    use std::fmt::Write;
    let mut out = format!("[ch-hist] {} accesses\n", seen.total);
    for ((spu, op, channel), n) in &seen.by {
        let op = match op {
            Op::Read => "rdch",
            Op::Write => "wrch",
            Op::Count => "rchcnt",
        };
        let _ = writeln!(out, "   spu={spu:X} {op} ch{channel}: {n}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_report_names_each_spu_and_operation() {
        let mut s = Seen {
            total: 5,
            ..Seen::default()
        };
        s.by.insert((2, Op::Count, 29), 4);
        s.by.insert((1, Op::Write, 21), 1);
        assert_eq!(
            report(&s),
            "[ch-hist] 5 accesses\n   spu=1 wrch ch21: 1\n   spu=2 rchcnt ch29: 4\n"
        );
        assert_eq!([parse("50"), parse("yes"), parse("0")], [50, 2000, 2000]);
    }
}
