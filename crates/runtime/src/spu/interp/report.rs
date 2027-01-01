//! What the interpreter runs, for finding code that should have been lifted. Off unless one of
//! these is set:
//!
//! - `SPU_INTERP_STATS=<seconds>`: every so often, how many instructions were interpreted, in
//!   which images and 1 KB pages of local store, and where the interpreter was entered. Entries
//!   spread over a body of code mean that its lift isn't used at all; a few busy ones in lifted
//!   code are function starts the lifter didn't find.
//! - `SPU_INTERP_STARTS=<file>`: appends every new address the interpreter is entered at, with the
//!   16 bytes at LS 0x100 that say which job it is: `<guid> <address>`. The lifter takes them as
//!   starts of functions.
//! - `SPU_INTERP_TRACE=<n>`: the last 64 addresses of the first `n` runs that end in a stop.

use std::collections::{HashMap, HashSet};
use std::ffi::c_int;
use std::fs::File;
use std::io::Write as _;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::{End, PC_MASK};
use crate::spu::code;
use crate::spu::ls::Ls;
use crate::spu::mfc::ctx::SpuCtx;
use crate::spurs::lock;

const KEPT: usize = 64;
/// How many steps a run counts by itself before it adds them to the rest.
const BATCH: u64 = 1 << 16;
const GUID: u32 = 0x100;

struct Wanted {
    stats: Option<(Duration, Mutex<Stats>)>,
    starts: Option<Mutex<Starts>>,
    traces: AtomicU32,
}

fn wanted() -> Option<&'static Wanted> {
    static WANTED: OnceLock<Option<Wanted>> = OnceLock::new();
    WANTED
        .get_or_init(|| {
            let number = |name| std::env::var(name).ok()?.trim().parse::<u32>().ok();
            let every = number("SPU_INTERP_STATS").filter(|&s| s > 0);
            let file = std::env::var_os("SPU_INTERP_STARTS").and_then(|path| {
                File::options()
                    .create(true)
                    .append(true)
                    .open(&path)
                    .inspect_err(|e| eprintln!("[spu-interp] {}: {e}", path.display()))
                    .ok()
            });
            let w = Wanted {
                stats: every.map(|s| (Duration::from_secs(s.into()), Mutex::default())),
                starts: file.map(|file| {
                    Mutex::new(Starts {
                        file,
                        seen: HashSet::new(),
                    })
                }),
                traces: AtomicU32::new(number("SPU_INTERP_TRACE").unwrap_or(0)),
            };
            let any =
                w.stats.is_some() || w.starts.is_some() || w.traces.load(Ordering::Relaxed) > 0;
            any.then_some(w)
        })
        .as_ref()
}

/// By image and address.
type Count = HashMap<(c_int, u32), u64>;

#[derive(Default)]
struct Stats {
    steps: u64,
    pages: Count,
    entries: Count,
    since: Option<Instant>,
}

impl Stats {
    fn add(&mut self, every: Duration, steps: u64, pages: &mut Count) {
        self.steps += steps;
        for (at, n) in pages.drain() {
            *self.pages.entry(at).or_default() += n;
        }
        let since = *self.since.get_or_insert_with(Instant::now);
        let passed = since.elapsed();
        if passed < every {
            return;
        }
        let rate = self.steps as f64 / 1e6 / passed.as_secs_f64();
        eprintln!(
            "[spu-interp] {rate:.1}M steps/s over {:.0}s",
            passed.as_secs_f64()
        );
        print_top("pages (steps)", &self.pages, 6);
        print_top("entries (calls)", &self.entries, 8);
        *self = Self {
            since: Some(Instant::now()),
            ..Self::default()
        };
    }
}

fn print_top(what: &str, count: &Count, n: usize) {
    eprintln!("  top {what}:");
    for ((image, at), n) in top(count).into_iter().take(n) {
        eprintln!("    img=0x{image:08X} ls=0x{at:05X}  {n}");
    }
}

fn top(count: &Count) -> Vec<((c_int, u32), u64)> {
    let mut v: Vec<_> = count.iter().map(|(&at, &n)| (at, n)).collect();
    v.sort_unstable_by_key(|&(at, n)| (std::cmp::Reverse(n), at));
    v
}

struct Starts {
    file: File,
    /// Also by the code there: a job loads different modules at the same address, and each has
    /// to be found.
    seen: HashSet<([u8; 16], u32, [u8; 8])>,
}

/// One run, for whoever wants to know.
pub struct Run {
    wanted: &'static Wanted,
    steps: u64,
    /// Those not in the shared count yet.
    new: u64,
    pages: Count,
    /// The page of the last steps and their number.
    page: ((c_int, u32), u64),
    last: [u32; KEPT],
}

impl Run {
    /// `ctx` is about to be interpreted from its `pc`.
    ///
    /// # Safety
    /// `ctx` is this thread's running context.
    #[inline]
    pub unsafe fn start(ctx: *mut SpuCtx) -> Option<Self> {
        let wanted = wanted()?;
        // SAFETY: the caller's.
        unsafe {
            if let Some((_, stats)) = &wanted.stats {
                *lock(stats)
                    .entries
                    .entry(code::owner(ctx, (*ctx).pc))
                    .or_default() += 1;
            }
            if let Some(starts) = &wanted.starts {
                note_start(&mut lock(starts), ctx);
            }
        }
        Some(Self {
            wanted,
            steps: 0,
            new: 0,
            pages: Count::new(),
            page: ((0, 0), 0),
            last: [0; KEPT],
        })
    }

    pub fn step(&mut self, image: c_int, pc: u32) {
        self.last[self.steps as usize % KEPT] = pc;
        self.steps += 1;
        let page = (image, pc & !0x3FF);
        if self.page.0 != page {
            self.close_page();
            self.page.0 = page;
        }
        self.page.1 += 1;
        self.new += 1;
        if self.new == BATCH {
            self.share();
        }
    }

    fn close_page(&mut self) {
        let (page, n) = self.page;
        if n > 0 {
            *self.pages.entry(page).or_default() += n;
            self.page.1 = 0;
        }
    }

    fn share(&mut self) {
        self.close_page();
        let new = std::mem::take(&mut self.new);
        if let Some((every, stats)) = &self.wanted.stats {
            lock(stats).add(*every, new, &mut self.pages);
        }
        self.pages.clear();
    }

    /// # Safety
    /// As [`Run::start`].
    pub unsafe fn end(mut self, ctx: *const SpuCtx, end: End) {
        self.share();
        let more = |n: u32| n.checked_sub(1);
        let traces = &self.wanted.traces;
        if end == End::Stopped
            && traces
                .try_update(Ordering::Relaxed, Ordering::Relaxed, more)
                .is_ok()
        {
            let first = self.steps.saturating_sub(KEPT as u64);
            let last: String = (first..self.steps)
                .map(|n| format!(" {:05X}", self.last[n as usize % KEPT]))
                .collect();
            // SAFETY: the caller's.
            let (image, code, pc) = unsafe { ((*ctx).image_id, (*ctx).stop_code, (*ctx).pc) };
            eprintln!(
                "[spu-interp] img={image} stop 0x{code:X} pc=0x{pc:05X} after {} steps; last:{last}",
                self.steps
            );
        }
    }
}

/// # Safety
/// As [`Run::start`].
unsafe fn note_start(starts: &mut Starts, ctx: *mut SpuCtx) {
    // SAFETY: the caller's.
    let (ls, pc) = unsafe { (Ls::from_ptr((*ctx).ls), (*ctx).pc & PC_MASK) };
    let guid: [u8; 16] = ls
        .bytes_at(GUID, 16)
        .try_into()
        .expect("inside local store");
    let mut code = [0; 8];
    code[..4].copy_from_slice(&ls.w(pc).to_be_bytes());
    code[4..].copy_from_slice(&ls.w(pc + 4).to_be_bytes());
    if !starts.seen.insert((guid, pc, code)) {
        return;
    }
    let guid: String = guid.iter().map(|b| format!("{b:02x}")).collect();
    // One write for the line, since other processes may append to the same file.
    if let Err(e) = starts
        .file
        .write_all(format!("{guid} {pc:05X}\n").as_bytes())
    {
        eprintln!("[spu-interp] SPU_INTERP_STARTS: {e}");
    }
    // SAFETY: the caller's.
    unsafe { code::explain(ctx, pc) };
}
