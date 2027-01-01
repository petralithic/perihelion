//! The write watch from page protection, on Android: only the pages a cache asked about are
//! ever closed.
//!
//! Linux has no write watch (and arm64 no soft-dirty bits), so the pages a cache has just
//! validated are made read-only and the first store into one, by any thread, faults: the
//! handler opens the page again. An open page reads as written until a reader next asks about
//! it, which closes it. Measured on the AYN Thor: the render thread spent 39% of its time
//! hashing what this answers.
//!
//! [`super::chunks`] closes 1 MB at a time and lets the poll close pages again, which a phone
//! can't afford: every closed run splits a mapping, and Linux stops a process at 65,530
//! (`vm.max_map_count`). So here:
//!
//! - **Hot pages.** One written again within [`QUICK_MS`] of being closed, twice running, is
//!   left open for [`HOT_MS`] (vertex data the SPUs rewrite every frame): hashed, with no fault
//!   a frame. The window was 250 ms once: at 60 FPS a frame's rewrite is inside that and at 2
//!   FPS it is not, so a slow level closed all of its dynamic data every frame, and those faults
//!   were what kept it at 2 FPS.
//! - **Groups.** A fault opens the closed pages of its 64 KB: a buffer being filled faults once
//!   and not once a page, and leaves fewer mappings.
//! - **A cap.** Past [`MOST_MAPPINGS`] mappings nothing is closed for the rest of the run.
//!
//! Only the caches of guest bytes (textures, geometry, programs) are answered. Whether the
//! title rewrote a GPU target's memory ([`Watch::guest_written_since`]) is always "no", what
//! Android said before it had a watch: render targets behave as they did.
//!
//! Each page has one word ([`Page::word`]): the epoch it was closed in, or [`OPEN`], or
//! [`BUSY`] while a thread changes its protection. Whoever swaps a page to `BUSY` owns it until
//! it stores the next word; a fault that finds one waits. A page's epoch moves only when it is
//! closed, so a word no greater than the reader's epoch is a page nobody wrote since: one
//! compare a page.

use super::fault::{self, Arena, Retries, View};
use super::{RANGE_SIZE, RANGES, count, g_rsx_ww_pages, guest_range, watched_range, zeroed};
use std::ffi::{c_uint, c_void};
use std::ops::Range;
use std::sync::atomic::Ordering::{AcqRel, Relaxed, SeqCst};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU16, AtomicU32, AtomicU64};

/// [`Page::word`]: writable, and reads as written.
const OPEN: u32 = u32::MAX;
/// [`Page::word`]: a thread is changing the page's protection.
const BUSY: u32 = u32::MAX - 1;
/// No page is closed from this epoch on (days into a run), so none is mistaken for the above.
const LAST_EPOCH: u32 = u32::MAX - 0x1_0000;

/// Written again this soon after it was closed counts toward hot.
const QUICK_MS: u32 = 2_000;
/// How long a hot page stays open.
const HOT_MS: u32 = 10_000;
/// What one fault opens.
const GROUP: u32 = 0x1_0000;
/// The kernel's own limit is 65,530.
const MOST_MAPPINGS: u32 = 30_000;
/// The estimate past which the real count is read.
const MANY_MAPPINGS: u32 = 20_000;

/// The rarely touched half of a page's state. Times are [`Watch::now`]'s.
struct Page {
    closed_ms: AtomicU32,
    /// Hot until then; 0 when it is not.
    hot_until: AtomicU32,
    /// Host writes under way ([`Watch::host_write_begin`]): not closed while there is one.
    host: AtomicU16,
    /// Quick rewrites running.
    strikes: AtomicU8,
    retries: Retries,
}

pub struct Watch {
    arena: Arena,
    /// Pages in a range, and in a [`GROUP`].
    per_range: usize,
    per_group: usize,
    word: Box<[AtomicU32]>,
    page: Box<[Page]>,
    epoch: AtomicU32,
    /// False once the process had too many mappings.
    closing: AtomicBool,
    /// Since the last full poll.
    faults: AtomicU64,
    closed: AtomicU64,
    hot_marks: AtomicU64,
    clock: fn() -> u32,
    /// [`Self::now`] for the checks: the clock, read every 64th.
    asked: AtomicU32,
    asked_ms: AtomicU32,
    maps: Mappings,
}

/// The walker's estimate of the process's mappings. Reading them all from `/proc/self/maps`
/// takes thousands of lines made under the kernel's mmap lock, which every fault's `mprotect`
/// on the title's threads waits for. So the count is the last real one plus what closing pages
/// added since, and the file is read only when that passes [`MANY_MAPPINGS`] (at most every
/// 10 s), every 5 minutes to follow the rest of the process, and always with `RSX_ENG_STATS`.
struct Mappings {
    stats: bool,
    next_ms: AtomicU32,
    /// The process's own, without the watch's.
    base: AtomicU32,
    read: AtomicBool,
    read_ms: AtomicU32,
    count: fn() -> u32,
}

/// Milliseconds on a clock that is cheap to read (and async-signal safe), never 0.
fn coarse_ms() -> u32 {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const CLOCK: libc::clockid_t = libc::CLOCK_MONOTONIC_COARSE;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    const CLOCK: libc::clockid_t = libc::CLOCK_MONOTONIC;
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: a plain read of a clock every kernel has.
    unsafe { libc::clock_gettime(CLOCK, &raw mut t) };
    (t.tv_sec as u32)
        .wrapping_mul(1000)
        .wrapping_add((t.tv_nsec / 1_000_000) as u32)
        | 1
}

/// The process's mappings; 0 when the system does not say.
fn mappings() -> u32 {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open("/proc/self/maps") else {
        return 0;
    };
    let mut buf = vec![0u8; 0x1_0000];
    let mut lines = 0;
    while let Ok(n @ 1..) = f.read(&mut buf) {
        lines += buf[..n].iter().filter(|&&b| b == b'\n').count();
    }
    lines as u32
}

/// Whether time `t` is still ahead at `now`, across the clock's wrap.
const fn ahead(t: u32, now: u32) -> bool {
    t.wrapping_sub(now).cast_signed() > 0
}

impl Watch {
    #[cfg(target_os = "android")]
    pub fn start(base: *mut u8) -> Option<Self> {
        let w = Self::new(base, &fault::VIEW, coarse_ms, mappings)?;
        if !fault::install(|addr| super::running().is_some_and(|w| w.fault(addr))) {
            eprintln!("[rsx ww] no fault handler: cached data is hashed instead");
            return None;
        }
        eprintln!(
            "[rsx ww] write watch on ({}-byte host pages): cached geometry and textures are rechecked only when written",
            w.page_size()
        );
        Some(w)
    }

    fn new(
        base: *mut u8,
        view: &'static View,
        clock: fn() -> u32,
        maps: fn() -> u32,
    ) -> Option<Self> {
        let arena = Arena::new(base, view);
        let page = 1u32 << arena.shift;
        // The arena's own alignment (4 GB) covers any page; a page larger than a group has no
        // group.
        if page > GROUP || !(base as usize).is_multiple_of(page as usize) {
            eprintln!("[rsx ww] {page}-byte host pages: cached data is hashed instead");
            return None;
        }
        let per_range = (RANGE_SIZE >> arena.shift) as usize;
        let pages = RANGES.len() * per_range;
        Some(Self {
            per_range,
            per_group: (GROUP >> arena.shift) as usize,
            word: (0..pages).map(|_| AtomicU32::new(OPEN)).collect(),
            // SAFETY: zero is a valid value of every field.
            page: unsafe { zeroed(pages) },
            epoch: AtomicU32::new(1),
            closing: AtomicBool::new(true),
            faults: AtomicU64::new(0),
            closed: AtomicU64::new(0),
            hot_marks: AtomicU64::new(0),
            clock,
            asked: AtomicU32::new(0),
            asked_ms: AtomicU32::new(0),
            maps: Mappings {
                stats: std::env::var_os("RSX_ENG_STATS").is_some(),
                next_ms: AtomicU32::new(clock()),
                base: AtomicU32::new(0),
                read: AtomicBool::new(false),
                read_ms: AtomicU32::new(0),
                count: maps,
            },
            arena,
        })
    }

    fn now(&self) -> u32 {
        (self.clock)()
    }

    /// [`Self::now`] on the check's usual path, pages the title keeps writing, where a clock
    /// read each was a tenth of the render thread. The rules it serves are in seconds.
    fn now_ish(&self) -> u32 {
        let n = self.asked.load(Relaxed);
        self.asked.store(n.wrapping_add(1), Relaxed);
        if n.is_multiple_of(64) {
            self.asked_ms.store(self.now(), Relaxed);
        }
        self.asked_ms.load(Relaxed)
    }

    /// The page guest offset `off` is in, if it is in one of the watched ranges.
    fn index(&self, off: u64) -> Option<usize> {
        let r = RANGES
            .iter()
            .position(|&(ea, size)| off.wrapping_sub(u64::from(ea)) < u64::from(size))?;
        let at = (off - u64::from(RANGES[r].0)) >> self.arena.shift;
        Some(r * self.per_range + at as usize)
    }

    /// Changes the protection of `pages`, all in one range.
    fn protect(&self, pages: &Range<usize>, write: bool) -> bool {
        let (r, at) = (pages.start / self.per_range, pages.start % self.per_range);
        let off = u64::from(RANGES[r].0) + ((at as u64) << self.arena.shift);
        self.arena
            .protect(off, (pages.len() as u64) << self.arena.shift, write)
    }

    /// Takes page `i` if it is closed: the epoch it was closed in.
    fn claim_closed(&self, i: usize) -> Option<u32> {
        loop {
            match self.word[i].load(SeqCst) {
                OPEN => return None,
                // SAFETY: no preconditions; async-signal safe on Linux.
                BUSY => _ = unsafe { libc::sched_yield() },
                e => {
                    if self.word[i]
                        .compare_exchange_weak(e, BUSY, SeqCst, SeqCst)
                        .is_ok()
                    {
                        return Some(e);
                    }
                }
            }
        }
    }

    /// Opens every closed page of `pages`, one `mprotect` a run. The clock is not read, and no
    /// page counts as rewritten by the title.
    fn open_range(&self, pages: Range<usize>) {
        let mut i = pages.start;
        while i < pages.end {
            let Some(e) = self.claim_closed(i) else {
                i += 1;
                continue;
            };
            // Only pages closed in the same call go into the run, so a refusal can put the
            // same epoch back on all of them. A range's end ends it too.
            let stop = pages.end.min((i / self.per_range + 1) * self.per_range);
            let same = |j: &usize| {
                self.word[*j]
                    .compare_exchange(e, BUSY, SeqCst, SeqCst)
                    .is_ok()
            };
            let run = i..i + 1 + (i + 1..stop).take_while(same).count();
            self.finish_open(&run, e);
            i = run.end;
        }
    }

    /// Opens `run`, all of it `BUSY` and closed in epoch `e` before. False when the host
    /// refused: the pages are still closed then.
    fn finish_open(&self, run: &Range<usize>, e: u32) -> bool {
        let ok = self.protect(run, true);
        if ok {
            self.closed.fetch_sub(run.len() as u64, Relaxed);
        }
        for j in run.clone() {
            self.page[j].retries.reset();
            self.word[j].store(if ok { OPEN } else { e }, SeqCst);
        }
        ok
    }

    /// A store at a host address faulted: true when it can run again. Async-signal safe.
    fn fault(&self, addr: usize) -> bool {
        let Some(i) = self.arena.guest(addr).and_then(|off| self.index(off)) else {
            return false;
        };
        let page = &self.page[i];
        let Some(e) = self.claim_closed(i) else {
            // Another thread opened it between the fault and here.
            return page.retries.again();
        };
        let now = self.now();
        let mut hot = None;
        if now.wrapping_sub(page.closed_ms.load(Relaxed)) < QUICK_MS {
            if page.strikes.load(Relaxed) == 0 {
                page.strikes.store(1, Relaxed);
            } else {
                page.strikes.store(0, Relaxed);
                hot = Some(now.wrapping_add(HOT_MS).max(1));
                self.hot_marks.fetch_add(1, Relaxed);
            }
        } else {
            page.strikes.store(0, Relaxed);
        }
        if let Some(until) = hot {
            page.hot_until.store(until, Relaxed);
        }
        if !self.finish_open(&(i..i + 1), e) {
            // Still closed: a protection or mapping error the crash report should have.
            return false;
        }
        let g = i / self.per_group * self.per_group;
        let group = g..g + self.per_group;
        if let Some(until) = hot {
            for p in &self.page[group.clone()] {
                p.hot_until.store(until, Relaxed);
            }
        }
        self.open_group(group);
        self.faults.fetch_add(1, Relaxed);
        true
    }

    /// Opens what is closed of a faulting page's group, passing over pages another thread has.
    fn open_group(&self, group: Range<usize>) {
        let mut i = group.start;
        while i < group.end {
            let e = self.word[i].load(SeqCst);
            let take = |j: usize| {
                self.word[j]
                    .compare_exchange(e, BUSY, SeqCst, SeqCst)
                    .is_ok()
            };
            if e >= BUSY || !take(i) {
                i += 1;
                continue;
            }
            let run = i..i + 1 + (i + 1..group.end).take_while(|&j| take(j)).count();
            self.finish_open(&run, e);
            i = run.end;
        }
    }

    /// Closes `run` (all `BUSY`) in `epoch`.
    fn close(&self, run: &Range<usize>, epoch: u32, now: u32) {
        let ok = self.protect(run, false);
        if ok {
            self.closed.fetch_add(run.len() as u64, Relaxed);
        }
        for i in run.clone() {
            self.page[i].closed_ms.store(now, Relaxed);
            self.word[i].store(if ok { epoch } else { OPEN }, SeqCst);
        }
    }

    /// Takes open page `i` for closing, unless it is hot or a host write holds it.
    fn claim_open(&self, i: usize, now: u32) -> bool {
        let page = &self.page[i];
        let until = page.hot_until.load(Relaxed);
        if page.host.load(SeqCst) != 0
            || (until != 0 && ahead(until, now))
            || self.word[i]
                .compare_exchange(OPEN, BUSY, SeqCst, SeqCst)
                .is_err()
        {
            return false;
        }
        // A bracket that began in between either sees BUSY, waits and opens the page again,
        // or is seen here.
        if page.host.load(SeqCst) != 0 {
            self.word[i].store(OPEN, SeqCst);
            return false;
        }
        true
    }

    /// Whether a page of `pages` was written after `epoch`; the open ones are closed, so that
    /// the next check has an answer.
    fn ask(&self, pages: Range<usize>, epoch: u32) -> bool {
        if self.word[pages.clone()]
            .iter()
            .all(|w| w.load(SeqCst) <= epoch)
        {
            return false;
        }
        if !self.closing.load(Relaxed) || self.epoch() >= LAST_EPOCH {
            return true;
        }
        // The epoch moves before a page is closed in it: a reader that validated its copy
        // while the page was open sees it as written, and the caller, which reads the epoch
        // after asking, records one the page's does not exceed.
        let mut new_epoch = None;
        let mut now = None;
        let mut i = pages.start;
        while i < pages.end {
            // Closed (or changing) pages need no clock.
            if self.word[i].load(SeqCst) != OPEN {
                i += 1;
                continue;
            }
            let now = *now.get_or_insert_with(|| self.now_ish());
            let n = (i..pages.end)
                .take_while(|&j| self.claim_open(j, now))
                .count();
            if n == 0 {
                i += 1;
                continue;
            }
            let e = *new_epoch.get_or_insert_with(|| self.epoch.fetch_add(1, SeqCst) + 1);
            self.close(&(i..i + n), e, now);
            i += n;
        }
        true
    }

    /// Runs of closed pages. Each splits its mapping in up to three, so they add at most twice
    /// this many. A pass over the words, with no system call.
    fn closed_runs(&self) -> u32 {
        let runs = |r: &[AtomicU32]| {
            let mut prev = false;
            r.iter()
                .filter(|w| {
                    let closed = w.load(Relaxed) != OPEN;
                    let first = closed && !prev;
                    prev = closed;
                    first
                })
                .count()
        };
        self.word.chunks(self.per_range).map(runs).sum::<usize>() as u32
    }

    /// Every 5 s: too many mappings stop the closing ([`Mappings`]).
    fn tick(&self) {
        let (now, m) = (self.now(), &self.maps);
        if ahead(m.next_ms.load(Relaxed), now) {
            return;
        }
        m.next_ms.store(now.wrapping_add(5_000), Relaxed);
        let mut maps = 0;
        if self.closing.load(Relaxed) {
            let views = if self.arena.view.is_some() { 2 } else { 1 };
            let added = 2 * views * self.closed_runs();
            let age = now.wrapping_sub(m.read_ms.load(Relaxed));
            maps = m.base.load(Relaxed) + added;
            if m.stats
                || !m.read.load(Relaxed)
                || age >= 300_000
                || (maps > MANY_MAPPINGS && age >= 10_000)
            {
                maps = (m.count)();
                m.base.store(maps.saturating_sub(added), Relaxed);
                m.read.store(true, Relaxed);
                m.read_ms.store(now, Relaxed);
                // Only a real count stops it.
                if maps > MOST_MAPPINGS {
                    self.closing.store(false, Relaxed);
                    self.open_all();
                    eprintln!(
                        "[rsx ww] {maps} mappings: watching stopped for this run; caches hash again"
                    );
                }
            }
        }
        if m.stats {
            eprintln!(
                "[rsx ww] 5 s: {} pages closed, {} hot marks, {maps} mappings",
                self.closed.load(Relaxed),
                self.hot_marks.swap(0, Relaxed),
            );
        }
    }

    /// The pages of `[host, host + len)` that are watched, a run per range.
    fn host_pages(&self, host: *const c_void, len: usize) -> impl Iterator<Item = Range<usize>> {
        let range = guest_range(self.arena.base, host, len);
        RANGES.iter().filter_map(move |&(ea, size)| {
            let (off, end) = range?;
            let (a, b) = (
                off.max(u64::from(ea)),
                end.min(u64::from(ea) + u64::from(size)),
            );
            (a < b).then_some(())?;
            Some(self.index(a)?..self.index(b - 1)? + 1)
        })
    }

    pub fn poll(&self, ranges: usize) {
        // Never past the last epoch: one that wrapped would call old copies unwritten.
        if self.epoch() < LAST_EPOCH {
            self.epoch.fetch_add(1, SeqCst);
        }
        if ranges > 1 {
            count(&g_rsx_ww_pages, self.faults.swap(0, Relaxed));
            self.tick();
        }
    }

    pub fn epoch(&self) -> u32 {
        self.epoch.load(SeqCst)
    }

    pub const fn page_size(&self) -> u32 {
        1 << self.arena.shift
    }

    #[allow(clippy::unused_self, reason = "the other hosts' interface")]
    pub const fn watched(&self, _: *const c_void, _: c_uint) -> bool {
        false
    }

    #[allow(clippy::unused_self, reason = "the other hosts' interface")]
    pub const fn guest_written_since(&self, _: *const c_void, _: c_uint, _: u32) -> bool {
        false
    }

    pub fn written_since(&self, host: *const c_void, len: c_uint, epoch: u32) -> bool {
        // Ranges are not neighbours, so a watched span is in one of them.
        let pages = watched_range(self.arena.base, host, len)
            .and_then(|(off, end)| Some(self.index(off)?..self.index(end - 1)? + 1));
        pages.is_none_or(|p| self.ask(p, epoch))
    }

    pub fn self_begin(&self, host: *const c_void, len: c_uint) {
        self.host_write_begin(host, len as usize);
    }

    pub fn self_end(&self, host: *const c_void, len: c_uint) {
        self.host_write_end(host, len as usize);
    }

    /// Nothing to do: the store opened the pages, and an open one reads as written.
    #[allow(clippy::unused_self, reason = "the other hosts' interface")]
    pub const fn written_now(&self, _: *const c_void, _: c_uint) {}

    pub fn host_write(&self, host: *const c_void, len: usize) {
        for pages in self.host_pages(host, len) {
            self.open_range(pages);
        }
    }

    pub fn host_write_begin(&self, host: *const c_void, len: usize) {
        for pages in self.host_pages(host, len) {
            for p in &self.page[pages.clone()] {
                p.host.fetch_add(1, SeqCst);
            }
            self.open_range(pages);
        }
    }

    pub fn host_write_end(&self, host: *const c_void, len: usize) {
        for p in self.host_pages(host, len).flat_map(|r| &self.page[r]) {
            // Saturating: a bracket begun before the watch started counted nothing.
            let _ = p.host.try_update(AcqRel, Relaxed, |n| n.checked_sub(1));
        }
    }

    /// Opens every closed page.
    pub fn open_all(&self) {
        for r in 0..RANGES.len() {
            self.open_range(r * self.per_range..(r + 1) * self.per_range);
        }
    }

    #[allow(clippy::unused_self, reason = "the other hosts' interface")]
    pub const fn heap_span_mb(&self) -> u32 {
        0
    }
}

/// Real faults on an arena mapped twice, with a clock the tests move.
#[cfg(test)]
mod tests {
    use super::super::testing::{VIEW_LEN, VIEW_LO, kernel_read, map_twice, put};
    use super::*;
    use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

    static NOW: AtomicU32 = AtomicU32::new(1_000_001);
    static MAPS: AtomicU32 = AtomicU32::new(100);

    struct Rig {
        w: Watch,
        arena: usize,
        view: usize,
    }

    fn new_rig() -> Rig {
        let (a, v) = map_twice();
        let view: &'static View = Box::leak(Box::new(View::none()));
        view.set(v, VIEW_LO, VIEW_LEN - u64::from(VIEW_LO));
        let w = Watch::new(a, view, || NOW.load(Relaxed), || MAPS.load(Relaxed)).unwrap();
        Rig {
            w,
            arena: a as usize,
            view: v as usize,
        }
    }

    /// The watch whose faults are handled; one test at a time, as they move the clock.
    fn rig() -> (&'static Rig, MutexGuard<'static, ()>) {
        static TURN: Mutex<()> = Mutex::new(());
        static RIG: OnceLock<Rig> = OnceLock::new();
        let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        let r = RIG.get_or_init(|| {
            assert!(fault::install(|addr| RIG
                .get()
                .is_some_and(|r| r.w.fault(addr))));
            new_rig()
        });
        (r, turn)
    }

    impl Rig {
        fn at(&self, ea: u32) -> *mut u8 {
            (self.arena + ea as usize) as *mut u8
        }
        fn in_view(&self, ea: u32) -> *mut u8 {
            (self.view + ea as usize) as *mut u8
        }
        fn written(&self, ea: u32, len: u32, epoch: u32) -> bool {
            self.w.written_since(self.at(ea).cast(), len, epoch)
        }
        /// Asks as a cache does: whether to check the copy again, and the epoch to keep.
        fn ask(&self, ea: u32, len: u32, epoch: &mut u32) -> bool {
            let r = self.written(ea, len, *epoch);
            *epoch = self.w.epoch();
            r
        }
        fn closed(&self, ea: u32) -> bool {
            self.w.word[self.w.index(u64::from(ea)).unwrap()].load(SeqCst) < BUSY
        }
    }

    fn sleep(ms: u32) {
        NOW.fetch_add(ms, Relaxed);
    }

    #[test]
    fn a_store_through_either_mapping_is_seen_once() {
        let (r, _turn) = rig();
        let (ea, len, mut e) = (0x2010_0100, 0x5000, 0);
        assert!(r.ask(ea, len, &mut e), "unknown history");
        assert!(!r.ask(ea, len, &mut e));
        r.w.poll(3);
        r.w.poll(1);
        assert!(!r.ask(ea, len, &mut e), "polls change nothing");
        for p in [r.at(ea + 0x4000), r.in_view(ea + 0x4000)] {
            sleep(5_000);
            put(p, 7);
            assert!(r.ask(ea, len, &mut e));
            assert!(!r.ask(ea, len, &mut e));
        }
        // A reader that checked its copy before the last store still sees it.
        assert!(r.written(ea, len, 1));
        // The engine's writes are new bytes for the caches too.
        r.w.self_begin(r.at(ea).cast(), 16);
        put(r.at(ea), 1);
        r.w.self_end(r.at(ea).cast(), 16);
        assert!(r.ask(ea, len, &mut e));
        assert!(!r.w.guest_written_since(r.at(ea).cast(), 16, 0));
        assert!(!r.w.watched(r.at(ea).cast(), 16));
        // Outside the ranges, and across the gap between two.
        assert!(r.written(0x1000_0000, 16, u32::MAX));
        assert!(r.written(0x2FFF_FFF0, 0x1000_0020, u32::MAX));
    }

    #[test]
    fn a_fault_opens_its_64_kb() {
        let (r, _turn) = rig();
        let (ea, mut e) = (0x2100_0000, 0);
        r.ask(ea, 0x3_0000, &mut e);
        put(r.in_view(ea + 0x1_8000), 1);
        let open: Vec<_> = (0..12).map(|i| !r.closed(ea + i * 0x4000)).collect();
        assert_eq!(open, [[false; 4], [true; 4], [false; 4]].concat());
    }

    #[test]
    fn a_page_rewritten_every_frame_is_left_open() {
        let (r, _turn) = rig();
        let (ea, mut e) = (0x2200_0000, 0);
        r.w.asked.store(0, Relaxed);
        r.ask(ea, 4, &mut e);
        for hot in [false, true] {
            // Two frames a second is still every frame.
            sleep(500);
            put(r.at(ea), 1);
            // The check reads the clock every 64th time.
            r.w.asked.store(0, Relaxed);
            assert!(r.ask(ea, 4, &mut e));
            assert_eq!(r.closed(ea), !hot);
        }
        sleep(HOT_MS - 100);
        r.w.asked.store(0, Relaxed);
        assert!(r.ask(ea, 4, &mut e) && !r.closed(ea));
        sleep(200);
        r.w.asked.store(0, Relaxed);
        assert!(r.ask(ea, 4, &mut e) && r.closed(ea));
        // Rewritten slowly, it never goes hot.
        for _ in 0..4 {
            sleep(QUICK_MS + 100);
            put(r.at(ea), 1);
            r.w.asked.store(0, Relaxed);
            assert!(r.ask(ea, 4, &mut e) && r.closed(ea));
        }
    }

    #[test]
    fn the_kernel_writes_inside_a_bracket() {
        let (r, _turn) = rig();
        let (ea, mut e) = (0x4000_0000, 0);
        let p = r.at(ea);
        r.ask(ea, 0x8000, &mut e);
        assert_eq!(kernel_read(p), -1, "EFAULT into a read-only page");
        r.w.host_write_begin(p.cast(), 4);
        // Not closed again while the bracket is open, whoever asks.
        assert!(r.ask(ea, 0x8000, &mut e));
        assert_eq!(kernel_read(p), 4);
        r.w.host_write_end(p.cast(), 4);
        assert!(r.ask(ea, 0x8000, &mut e));
        assert!(!r.ask(ea, 0x8000, &mut e));
    }

    /// A bracket that began before the watch and ends after it: its end counted the page's
    /// writers down from 0 to 65,535, and the page was hashed for the rest of the run.
    #[test]
    fn a_bracket_older_than_the_watch_leaves_its_pages_watched() {
        let (r, _turn) = rig();
        let (ea, mut e) = (0x4100_0000, 0);
        r.w.host_write_end(r.at(ea).cast(), 4);
        r.ask(ea, 4, &mut e);
        assert!(!r.ask(ea, 4, &mut e));
    }

    /// A thread that faulted, lost the race to open the page, and was not scheduled for a while
    /// (Android freezes a whole app in the background): its fault runs again however late, but
    /// a page something else protected is a crash, not a loop.
    #[test]
    fn a_late_fault_runs_again_but_not_for_good() {
        let (r, _turn) = rig();
        let (ea, mut e) = (0x4200_0000, 0);
        r.ask(ea, 4, &mut e);
        put(r.at(ea), 1);
        sleep(60_000);
        let late = r.at(ea) as usize;
        assert!(r.w.fault(late), "the page is open: nothing is wrong");
        assert_eq!((0..1000).filter(|_| r.w.fault(late)).count(), 254);
        // Opened again, it starts over.
        r.ask(ea, 4, &mut e);
        put(r.at(ea), 1);
        assert!(r.w.fault(late));
        // Not a page of the ranges at all.
        assert!(!r.w.fault(r.at(0x1000_0000) as usize));
    }

    /// The mapping count is taken every 5 s, across the millisecond clock's wrap (49.7 days of
    /// uptime): it was next due "at" a time the clock never reached again.
    #[test]
    fn too_many_mappings_stop_the_watch_even_after_the_clock_wraps() {
        let (_, _turn) = rig();
        let was = NOW.swap(u32::MAX - 2_000, Relaxed);
        let r = new_rig();
        let mut e = 0;
        r.w.poll(3);
        r.ask(0x2000_0000, 0x10_0000, &mut e);
        assert_eq!(r.w.closed_runs(), 1);
        MAPS.store(MOST_MAPPINGS + 1, Relaxed);
        for _ in 0..70 {
            sleep(5_001);
            r.w.poll(3);
        }
        MAPS.store(100, Relaxed);
        NOW.store(was, Relaxed);
        assert_eq!(r.w.closed_runs(), 0, "every page is open again");
        assert!(r.ask(0x2000_0000, 0x10_0000, &mut e));
        assert!(r.ask(0x2000_0000, 0x10_0000, &mut e), "and stays so");
    }

    #[test]
    fn epochs_never_wrap() {
        let r = new_rig();
        let mut e = 0;
        r.ask(0x2000_0000, 4, &mut e);
        r.w.epoch.store(LAST_EPOCH - 1, SeqCst);
        assert!(!r.written(0x2000_0000, 4, e));
        for _ in 0..3 {
            r.w.poll(3);
        }
        assert_eq!(r.w.epoch(), LAST_EPOCH);
        assert!(r.ask(0x2010_0000, 4, &mut e) && r.ask(0x2010_0000, 4, &mut e));
    }

    /// Stores through both mappings, checks and brackets from four threads. Each writer's
    /// counter only grows, so a copy that is behind memory while the watch calls it unwritten
    /// is a write the watch lost.
    #[test]
    fn no_write_is_lost_between_threads() {
        let (r, _turn) = rig();
        const EA: u32 = 0xC000_0000;
        let stop = AtomicBool::new(false);
        let lost = std::thread::scope(|s| {
            for t in 0..2u32 {
                let stop = &stop;
                s.spawn(move || {
                    let p = [r.at(EA + t * 64), r.in_view(EA + t * 64)][t as usize].cast::<u32>();
                    let mut n = 0u32;
                    while !stop.load(Relaxed) {
                        n += 1;
                        // SAFETY: this thread's own word of the arena.
                        unsafe { AtomicU32::from_ptr(p) }.store(n, SeqCst);
                        if n.is_multiple_of(8) {
                            std::thread::yield_now();
                        }
                    }
                });
            }
            s.spawn(|| {
                while !stop.load(Relaxed) {
                    r.w.host_write_begin(r.at(EA).cast(), 0x9000);
                    r.w.host_write_end(r.at(EA).cast(), 0x9000);
                    std::thread::yield_now();
                }
            });
            // SAFETY: the writers' words.
            let read =
                |t: u32| unsafe { AtomicU32::from_ptr(r.at(EA + t * 64).cast()) }.load(SeqCst);
            let (mut e, mut copy, mut lost, mut clean) = (0, [0; 2], 0, 0);
            for i in 0..200_000u32 {
                // Past the hot rule, or the page would stay open.
                sleep(QUICK_MS);
                if i.is_multiple_of(16) {
                    r.w.poll(3);
                }
                let before = [read(0), read(1)];
                if r.ask(EA, 0x9000, &mut e) {
                    copy = [read(0), read(1)];
                } else {
                    clean += 1;
                    lost += u32::from(before != copy);
                }
            }
            stop.store(true, Relaxed);
            assert!(clean > 0);
            lost
        });
        assert_eq!(lost, 0);
    }
}
