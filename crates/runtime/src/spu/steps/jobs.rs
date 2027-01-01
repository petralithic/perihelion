//! What a job manager's jobs take: `J` and `j` in the timeline, and a table every 5 s under
//! `SPU_JOB_STATS`.
//!
//! A job runs from the first step in its header (LS 0x100, after its 16-byte id) until the SPU is
//! back in the manager's code at the top of local store.

use std::cell::Cell;
use std::collections::HashMap;
use std::fmt::Write;
use std::sync::Mutex;

use crate::spu::lost::spu_lr_waited_us;
use crate::spu::mfc::ctx::SpuCtx;
use crate::spurs::lock;
use crate::timeline;

const ENTRY: std::ops::Range<u32> = 0x100..0x140;
const MANAGER: u32 = 0x3_F000;
const EVERY_US: u64 = 5_000_000;

#[derive(Clone, Copy)]
struct Running {
    job: u32,
    since: u64,
    /// What this thread had waited for lock lines by then.
    waited: u64,
}

#[derive(Default)]
struct Spent {
    runs: u64,
    us: u64,
    longest: u64,
    waited: u64,
}

impl Spent {
    fn add(&mut self, us: u64, waited: u64) {
        self.runs += 1;
        self.us += us;
        self.longest = self.longest.max(us);
        self.waited += waited;
    }
}

pub(super) fn step(c: &SpuCtx, pc: u32, stats: bool) {
    thread_local!(static NOW: Cell<Option<Running>> = const { Cell::new(None) });
    let Some(r) = NOW.get() else {
        if ENTRY.contains(&pc) {
            // SAFETY: the context's local store.
            let job = u32::from_be_bytes(unsafe { *c.ls.add(0x100).cast::<[u8; 4]>() });
            let since = timeline::now_us();
            NOW.set(Some(Running {
                job,
                since,
                waited: spu_lr_waited_us(),
            }));
            timeline::at(since, b'J', job, timeline::thread_index());
        }
        return;
    };
    if pc < MANAGER {
        return;
    }
    NOW.set(None);
    let now = timeline::now_us();
    let us = now - r.since;
    timeline::at(now, b'j', r.job, us as u32);
    if stats {
        count(now, r.job, us, spu_lr_waited_us() - r.waited);
    }
}

fn count(now: u64, job: u32, us: u64, waited: u64) {
    static SPENT: Mutex<Option<(u64, HashMap<u32, Spent>)>> = Mutex::new(None);
    let mut spent = lock(&SPENT);
    let (since, jobs) = spent.get_or_insert_with(|| (now, HashMap::new()));
    jobs.entry(job).or_default().add(us, waited);
    if now.saturating_sub(*since) > EVERY_US {
        *since = now;
        eprint!("{}", table(std::mem::take(jobs)));
    }
}

fn table(jobs: HashMap<u32, Spent>) -> String {
    let mut jobs: Vec<_> = jobs.into_iter().collect();
    jobs.sort_by_key(|(job, s)| (std::cmp::Reverse(s.us), *job));
    let mut out = String::from("[job-stats] 5 s, by total run time:\n");
    for (job, s) in jobs.iter().take(14) {
        let _ = writeln!(
            out,
            "   {job:08x}: {} runs, {:.1} ms total, {:.0} us avg, {:.2} ms max, {:.1} ms in lock-line waits",
            s.runs,
            s.us as f64 / 1e3,
            s.us as f64 / s.runs as f64,
            s.longest as f64 / 1e3,
            s.waited as f64 / 1e3
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_starts_with_what_took_longest() {
        let mut jobs = HashMap::<u32, Spent>::new();
        jobs.entry(1).or_default().add(1000, 0);
        for us in [2000, 4000] {
            jobs.entry(2).or_default().add(us, 500);
        }
        assert_eq!(
            table(jobs),
            "[job-stats] 5 s, by total run time:\n   \
             00000002: 2 runs, 6.0 ms total, 3000 us avg, 4.00 ms max, 1.0 ms in lock-line waits\n   \
             00000001: 1 runs, 1.0 ms total, 1000 us avg, 1.00 ms max, 0.0 ms in lock-line waits\n"
        );
    }
}
