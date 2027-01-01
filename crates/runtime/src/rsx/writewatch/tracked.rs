//! The write watch on Windows, from the system's own record.
//!
//! The guest space is reserved with `MEM_WRITE_WATCH`, so Windows records every write to it at
//! 4 KB, by the PPU, SPU DMA, file reads, anything, and `GetWriteWatch` hands out and clears the
//! record. A poll stamps the pages it reports with a new epoch.
//!
//! `GetWriteWatch` costs the range it walks, not the pages it finds: about 0.1 ms for each 256
//! MB, five polls a frame, was 7% of a frame on the walker, and most of that memory holds
//! nothing the engine caches. So a poll walks only the 1 MB chunks some check asked about
//! lately. A chunk's first check reads its pages there and then, stamped with a new epoch, later
//! than any a reader has recorded, so a write left pending on a chunk no poll walked is still
//! seen. The set is cleared every [`DECAY`] full polls (about 10 s): it follows the level and
//! cannot grow back to the whole ranges.
//!
//! `RSX_WW_JOIN=N` reads neighbouring chunks in one call across up to N chunks nobody asked about,
//! to measure whether the calls or the pages they find cost the time.
//!
//! A new epoch is published after its stamps. A reader on another thread than the poll's
//! therefore either sees a write's stamp, or records an epoch the stamp will exceed; checks
//! take no lock unless a chunk is new.

use super::{
    RANGES, SPACE, WW_CALLS, WW_HEAP_CALLS, WW_HEAP_PAGES, count, g_rsx_ww_demand_pulls,
    g_rsx_ww_heap_us, g_rsx_ww_pages, g_rsx_ww_poll_us, g_rsx_ww_range_us, span, watched_range,
    zeroed,
};
use std::ffi::{c_uint, c_void};
use std::ops::Range;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Instant;

const PAGE_SHIFT: u32 = 12;
const CHUNK_SHIFT: u32 = 20;
const PAGES_PER_CHUNK: usize = 1 << (CHUNK_SHIFT - PAGE_SHIFT);
/// Full polls between clearings of the interest set.
const DECAY: u32 = 600;
/// Pages one `GetWriteWatch` may report: a 256 MB range. A call never asks about more, or it
/// would clear the record of the pages that did not fit.
const MOST_PAGES: usize = 0x1_0000;

/// The system's record of writes.
pub trait Tracker {
    /// The addresses of the pages of `[at, at + len)` written since the record was cleared,
    /// into `out` (which has room for all of them); their number, or `None` when some of the
    /// memory is not recorded. `clear` clears the record.
    fn written(&self, at: usize, len: usize, clear: bool, out: &mut [usize]) -> Option<usize>;
    /// Clears the record.
    fn clear(&self, at: usize, len: usize);
}

/// `GetWriteWatch` and `ResetWriteWatch`.
#[cfg(windows)]
pub struct Windows;

#[cfg(windows)]
impl Tracker for Windows {
    fn written(&self, at: usize, len: usize, clear: bool, out: &mut [usize]) -> Option<usize> {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetWriteWatch(
                flags: u32,
                base: *mut c_void,
                len: usize,
                addresses: *mut usize,
                count: *mut usize,
                granularity: *mut u32,
            ) -> u32;
        }
        const WRITE_WATCH_FLAG_RESET: u32 = 1;
        let (mut n, mut granularity) = (out.len(), 0);
        // SAFETY: the call only reads the record of `[at, at + len)`, failing for memory that
        // has none, and writes at most `n` addresses.
        let rc = unsafe {
            GetWriteWatch(
                if clear { WRITE_WATCH_FLAG_RESET } else { 0 },
                at as *mut c_void,
                len,
                out.as_mut_ptr(),
                &raw mut n,
                &raw mut granularity,
            )
        };
        (rc == 0).then_some(n)
    }

    fn clear(&self, at: usize, len: usize) {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn ResetWriteWatch(base: *mut c_void, len: usize) -> u32;
        }
        // SAFETY: clears a record and nothing else; it fails for memory that has none.
        unsafe { ResetWriteWatch(at as *mut c_void, len) };
    }
}

/// What polls and first checks change, behind a lock.
struct Polls {
    /// Where the system lists written pages.
    list: Box<[usize]>,
    full: u32,
}

pub struct Watch<T> {
    base: usize,
    tracker: T,
    /// Per page: the epoch it was last seen written in, by the title and by the engine itself.
    /// Laid out over the whole guest space; only the watched ranges' parts are ever touched.
    page: Box<[AtomicU32]>,
    own: Box<[AtomicU32]>,
    /// Chunks the polls walk.
    interest: Box<[AtomicBool]>,
    epoch: AtomicU32,
    polls: Mutex<Polls>,
    /// A poll's call goes on over a gap of so many chunks.
    join: usize,
    /// [`DECAY`].
    decay: u32,
}

/// Microseconds since `t`.
fn us_since(t: Instant) -> u64 {
    t.elapsed().as_micros() as u64
}

#[cfg(windows)]
impl Watch<Windows> {
    pub fn start(base: *mut u8) -> Option<Self> {
        let join = std::env::var("RSX_WW_JOIN").ok();
        let join = join.and_then(|n| n.trim().parse().ok()).unwrap_or(0);
        let w = Self::new(base, Windows, join);
        // It fails on memory that was not reserved with MEM_WRITE_WATCH.
        let mut list = vec![0; 16];
        if Windows
            .written(base as usize + 0x1_0000, 0x1_0000, false, &mut list)
            .is_none()
        {
            eprintln!("[rsx ww] guest memory has no write watch: cached data is hashed instead");
            return None;
        }
        eprintln!(
            "[rsx ww] write watch on: cached geometry and textures are rechecked only when written (polls walk only the memory the caches use)"
        );
        Some(w)
    }
}

impl<T: Tracker> Watch<T> {
    fn new(base: *mut u8, tracker: T, join: usize) -> Self {
        let pages = (SPACE >> PAGE_SHIFT) as usize;
        // SAFETY: zero is a valid value of every one of these.
        unsafe {
            Self {
                base: base as usize,
                tracker,
                page: zeroed(pages),
                own: zeroed(pages),
                interest: zeroed((SPACE >> CHUNK_SHIFT) as usize),
                epoch: AtomicU32::new(1),
                polls: Mutex::new(Polls {
                    list: zeroed(MOST_PAGES),
                    full: 0,
                }),
                join,
                decay: DECAY,
            }
        }
    }

    fn lock(&self) -> MutexGuard<'_, Polls> {
        self.polls.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes the record of `pages` and stamps what was written with `epoch`. False when the
    /// system had none for some of them.
    fn take(&self, pages: &Range<usize>, epoch: u32, list: &mut [usize]) -> bool {
        let (mut found, mut calls, mut all) = (0, 0, true);
        for start in pages.clone().step_by(list.len()) {
            let n = list.len().min(pages.end - start);
            let at = self.base + (start << PAGE_SHIFT);
            calls += 1;
            // Not recorded there: nothing to report.
            let Some(n) = self.tracker.written(at, n << PAGE_SHIFT, true, list) else {
                all = false;
                continue;
            };
            for &a in &list[..n] {
                if let Some(p) = self.page.get(a.wrapping_sub(self.base) >> PAGE_SHIFT) {
                    p.store(epoch, Relaxed);
                }
            }
            found += n;
        }
        count(&g_rsx_ww_pages, found as u64);
        count(&WW_CALLS, calls);
        all
    }

    /// The runs of chunks the polls walk within `chunks`, each going on over up to `gap` others.
    fn runs(&self, chunks: Range<usize>, gap: usize) -> impl Iterator<Item = Range<usize>> {
        let walked = |c: &usize| self.interest[*c].load(Relaxed);
        let mut c = chunks.start;
        std::iter::from_fn(move || {
            let start = (c..chunks.end).find(walked)?;
            let mut end = start + 1;
            while let Some(next) = (end..chunks.end.min(end + gap + 1)).find(walked) {
                end = next + 1;
            }
            c = end;
            Some(start..end)
        })
    }

    pub fn poll(&self, ranges: usize) {
        let t0 = Instant::now();
        let mut polls = self.lock();
        let epoch = self.epoch.load(Relaxed) + 1;
        let now = |c: &AtomicU64| c.load(Relaxed);
        let (calls, pages) = (now(&WW_CALLS), now(&g_rsx_ww_pages));
        for (&(ea, size), us) in RANGES[..ranges].iter().zip(&g_rsx_ww_range_us) {
            let t = Instant::now();
            let (c0, c1) = span(u64::from(ea), u64::from(ea) + u64::from(size), CHUNK_SHIFT);
            for run in self.runs(c0..c1 + 1, self.join) {
                // Memory without a record in a gap, such as another reservation, fails the call for its
                // neighbours too. Pages only reserved do not.
                if !self.take(&chunk_pages(run.clone()), epoch, &mut polls.list) && self.join != 0 {
                    for alone in self.runs(run, 0) {
                        self.take(&chunk_pages(alone), epoch, &mut polls.list);
                    }
                }
            }
            if ranges > 1 {
                count(us, us_since(t));
            }
        }
        self.epoch.store(epoch, Release);
        if ranges > 1 {
            polls.full += 1;
            if polls.full >= self.decay {
                polls.full = 0;
                self.interest.iter().for_each(|i| i.store(false, Relaxed));
            }
        }
        drop(polls);
        let us = us_since(t0);
        count(&g_rsx_ww_poll_us, us);
        if ranges == 1 {
            count(&g_rsx_ww_heap_us, us);
            count(&WW_HEAP_CALLS, now(&WW_CALLS).wrapping_sub(calls));
            count(&WW_HEAP_PAGES, now(&g_rsx_ww_pages).wrapping_sub(pages));
        }
    }

    /// Reads the chunks of `chunks` no poll walks yet, under a new epoch; from now on every
    /// poll walks them.
    #[cold]
    fn pull(&self, chunks: Range<usize>) {
        let mut polls = self.lock();
        let epoch = self.epoch.load(Relaxed) + 1;
        for c in chunks {
            if !self.interest[c].load(Relaxed) {
                self.take(&chunk_pages(c..c + 1), epoch, &mut polls.list);
                self.interest[c].store(true, Release);
                count(&g_rsx_ww_demand_pulls, 1);
            }
        }
        self.epoch.store(epoch, Release);
    }

    fn since(&self, host: *const c_void, len: c_uint, epoch: u32, with_own: bool) -> bool {
        let Some((off, end)) = watched_range(self.base, host, len) else {
            return true;
        };
        let (c0, c1) = span(off, end, CHUNK_SHIFT);
        if self.interest[c0..=c1].iter().any(|i| !i.load(Acquire)) {
            self.pull(c0..c1 + 1);
        }
        let (p0, p1) = span(off, end, PAGE_SHIFT);
        let after = |stamps: &[AtomicU32]| stamps.iter().any(|s| s.load(Relaxed) > epoch);
        after(&self.page[p0..=p1]) || (with_own && after(&self.own[p0..=p1]))
    }

    /// The new epoch's stamps are visible with it.
    pub fn epoch(&self) -> u32 {
        self.epoch.load(Acquire)
    }

    #[allow(clippy::unused_self, reason = "the other hosts' interface")]
    pub const fn page_size(&self) -> u32 {
        1 << PAGE_SHIFT
    }

    pub fn watched(&self, host: *const c_void, len: c_uint) -> bool {
        watched_range(self.base, host, len).is_some()
    }

    pub fn written_since(&self, host: *const c_void, len: c_uint, epoch: u32) -> bool {
        self.since(host, len, epoch, true)
    }

    pub fn guest_written_since(&self, host: *const c_void, len: c_uint, epoch: u32) -> bool {
        self.since(host, len, epoch, false)
    }

    /// The pages of `[host, host + len)`, all of it watched.
    fn pages(&self, host: *const c_void, len: c_uint) -> Option<Range<usize>> {
        let (off, end) = watched_range(self.base, host, len)?;
        let (p0, p1) = span(off, end, PAGE_SHIFT);
        Some(p0..p1 + 1)
    }

    /// Takes the pages' pending writes into the coming epoch, as the next poll would have.
    pub fn self_begin(&self, host: *const c_void, len: c_uint) {
        if let Some(pages) = self.pages(host, len) {
            let mut polls = self.lock();
            let next = self.epoch.load(Relaxed) + 1;
            self.take(&pages, next, &mut polls.list);
        }
    }

    /// Clears the pages' record, which holds only the engine's write by now, and stamps that
    /// write for the caches only. A title's write that lands between the two is lost with it:
    /// the window is one target's copy loop.
    pub fn self_end(&self, host: *const c_void, len: c_uint) {
        if let Some(pages) = self.pages(host, len) {
            let _polls = self.lock();
            let at = self.base + (pages.start << PAGE_SHIFT);
            self.tracker.clear(at, pages.len() << PAGE_SHIFT);
            let next = self.epoch.load(Relaxed) + 1;
            self.own[pages].iter().for_each(|p| p.store(next, Relaxed));
        }
    }

    /// Stamps the pages' record under a new epoch.
    pub fn written_now(&self, host: *const c_void, len: c_uint) {
        if let Some(pages) = self.pages(host, len) {
            let mut polls = self.lock();
            let epoch = self.epoch.load(Relaxed) + 1;
            self.take(&pages, epoch, &mut polls.list);
            self.epoch.store(epoch, Release);
        }
    }

    /// The system records every writer, the kernel included.
    #[allow(clippy::unused_self, reason = "the other hosts' interface")]
    pub const fn host_write(&self, _: *const c_void, _: usize) {}
    #[allow(clippy::unused_self, reason = "the other hosts' interface")]
    pub const fn host_write_begin(&self, _: *const c_void, _: usize) {}
    #[allow(clippy::unused_self, reason = "the other hosts' interface")]
    pub const fn host_write_end(&self, _: *const c_void, _: usize) {}

    /// The heap's chunks in the interest set.
    pub fn heap_span_mb(&self) -> u32 {
        let (ea, size) = RANGES[0];
        let (c0, c1) = span(u64::from(ea), u64::from(ea) + u64::from(size), CHUNK_SHIFT);
        let n = self.interest[c0..=c1].iter().filter(|i| i.load(Relaxed));
        n.count() as u32
    }
}

const fn chunk_pages(chunks: Range<usize>) -> Range<usize> {
    chunks.start * PAGES_PER_CHUNK..chunks.end * PAGES_PER_CHUNK
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::BTreeSet;

    type Inside = fn(&Watch<Fake>);

    /// The system's record, played by a set of pages.
    #[derive(Default)]
    struct Fake {
        dirty: RefCell<BTreeSet<usize>>,
        /// Runs once inside the next `written` that finds something, after it cleared the record.
        inside: Cell<Option<Inside>>,
        /// A page without a record: a call over it fails.
        hole: Cell<Option<usize>>,
        watch: Cell<Option<&'static Watch<Self>>>,
    }

    // SAFETY: each test uses its watch from its one thread.
    unsafe impl Sync for Fake {}

    const BASE: usize = 0x7_0000_0000;

    impl Tracker for Fake {
        fn written(&self, at: usize, len: usize, clear: bool, out: &mut [usize]) -> Option<usize> {
            if self.hole.get().is_some_and(|h| (at..at + len).contains(&h)) {
                return None;
            }
            let found: Vec<_> = self.dirty.borrow().range(at..at + len).copied().collect();
            assert!(found.len() <= out.len());
            out[..found.len()].copy_from_slice(&found);
            if clear {
                found
                    .iter()
                    .for_each(|p| _ = self.dirty.borrow_mut().remove(p));
            }
            if !found.is_empty()
                && let (Some(f), Some(w)) = (self.inside.take(), self.watch.get())
            {
                f(w);
            }
            Some(found.len())
        }
        fn clear(&self, at: usize, len: usize) {
            self.dirty
                .borrow_mut()
                .retain(|p| !(at..at + len).contains(p));
        }
    }

    fn watch() -> &'static Watch<Fake> {
        joining(0)
    }

    fn joining(gap: usize) -> &'static Watch<Fake> {
        let w = Box::leak(Box::new(Watch::new(BASE as *mut u8, Fake::default(), gap)));
        w.tracker.watch.set(Some(w));
        w
    }

    fn host(ea: u32) -> *const c_void {
        (BASE + ea as usize) as *const c_void
    }

    impl Watch<Fake> {
        fn put(&self, ea: u32) {
            let page = BASE + (ea as usize & !0xFFF);
            self.tracker.dirty.borrow_mut().insert(page);
        }
    }

    #[test]
    fn writes_are_seen_at_the_first_check_and_at_polls() {
        let w = watch();
        let (ea, p) = (0x2030_0000, host(0x2030_0000));
        // Written before anything asked about the chunk: no poll reported it, the check does.
        w.put(ea);
        w.poll(3);
        let e = w.epoch();
        assert!(w.written_since(p, 64, e));
        let e = w.epoch();
        assert!(!w.written_since(p, 64, e));
        assert_eq!(w.heap_span_mb(), 1);
        for ranges in [1, 3] {
            let e = w.epoch();
            w.put(ea);
            w.poll(ranges);
            assert!(w.written_since(p, 64, e));
            assert!(!w.written_since(p, 64, w.epoch()));
        }
        // Local memory is not in the heap's poll.
        let q = host(0xC000_0000);
        w.written_since(q, 64, 0);
        let e = w.epoch();
        w.put(0xC000_0000);
        w.poll(1);
        assert!(!w.written_since(q, 64, e));
        w.poll(3);
        assert!(w.written_since(q, 64, e));
    }

    #[test]
    fn joined_chunks_lose_no_write() {
        for (gap, runs) in [(0, 3), (1, 2), (2, 1)] {
            let w = joining(gap);
            // Two chunks with one between them, and one after two more.
            let at = [0x2000_0000, 0x2020_0000, 0x2050_0000];
            for ea in at {
                w.written_since(host(ea), 64, 0);
            }
            assert_eq!(w.runs(0x200..0x300, gap).count(), runs);
            for hole in [None, Some(BASE + 0x2010_8000)] {
                w.tracker.hole.set(hole);
                let e = w.epoch();
                let between = 0x2010_0000;
                for ea in at.into_iter().chain([between]) {
                    w.put(ea);
                }
                w.poll(1);
                assert!(at.iter().all(|&ea| w.written_since(host(ea), 64, e)));
                // Nobody has asked about this one: its first check sees the write all the same.
                if hole.is_some() {
                    w.tracker.hole.set(None);
                    assert!(w.written_since(host(between), 64, e));
                }
            }
        }
    }

    #[test]
    fn a_copy_is_seen_before_the_next_poll() {
        let w = watch();
        let (ea, p) = (0xC000_0000, host(0xC000_0000));
        w.written_since(p, 0x3000, 0);
        let e = w.epoch();
        w.put(ea);
        assert!(!w.written_since(p, 64, e));
        w.written_now(p, 64);
        assert!(w.written_since(p, 64, e) && !w.written_since(host(ea + 0x1000), 64, e));
        assert!(!w.written_since(p, 64, w.epoch()));
    }

    #[test]
    fn the_engines_own_writes_are_not_the_titles() {
        let w = watch();
        let (ea, p) = (0x4000_0000, host(0x4000_0000));
        w.written_since(p, 0x3000, 0);
        let e = w.epoch();
        // The title's pending write to one page is kept, the engine's hidden from it.
        w.put(ea + 0x2000);
        w.self_begin(p, 0x3000);
        w.put(ea);
        w.self_end(p, 0x3000);
        w.poll(3);
        assert!(!w.guest_written_since(p, 0x2000, e) && w.written_since(p, 0x2000, e));
        assert!(w.guest_written_since(p, 0x3000, e));
    }

    #[test]
    fn a_cleared_interest_set_loses_no_write() {
        let w = watch();
        let (ea, p) = (0x2000_0000, host(0x2000_0000));
        w.written_since(p, 64, 0);
        let e = w.epoch();
        for _ in 0..DECAY {
            w.poll(3);
        }
        assert_eq!(w.heap_span_mb(), 0);
        w.put(ea);
        w.poll(3);
        assert!(w.written_since(p, 64, e));
    }

    /// A span whose ends are watched and whose middle is not: the C looked at the ends only and
    /// called writes to the middle unwritten.
    #[test]
    fn a_span_over_a_gap_always_reads_as_written() {
        let w = watch();
        let (p, len) = (host(0x2FFF_F000), 0x1000_2000);
        assert!(!w.watched(p, len));
        assert!(w.written_since(p, len, 0) && w.written_since(p, len, u32::MAX));
        assert!(w.written_since(host(0xFFFF_F000), 0x2000, u32::MAX));
        assert!(w.written_since(std::ptr::null(), 4, u32::MAX));
    }

    /// A reader on another thread, in the middle of a poll that has taken the system's record
    /// and not stamped it yet: the epoch it keeps must be one the stamp exceeds. The C moved
    /// the epoch first, and such a write was never seen.
    #[test]
    fn a_check_during_a_poll_sees_the_write_later() {
        use std::sync::atomic::AtomicU32;
        static KEPT: AtomicU32 = AtomicU32::new(0);
        let w = watch();
        let (ea, p) = (0x2000_0000, host(0x2000_0000));
        w.written_since(p, 64, 0);
        w.put(ea);
        w.tracker
            .inside
            .set(Some(|w| KEPT.store(w.epoch(), Relaxed)));
        w.poll(3);
        assert!(w.written_since(p, 64, KEPT.load(Relaxed)));
    }

    #[cfg(windows)]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(at: *mut c_void, len: usize, kind: u32, protect: u32) -> *mut c_void;
        fn VirtualFree(at: *mut c_void, len: usize, kind: u32) -> i32;
    }
    #[cfg(windows)]
    const RESERVE: u32 = 0x2000;
    #[cfg(windows)]
    const RESERVE_WATCHED: u32 = RESERVE | 0x0020_0000;
    #[cfg(windows)]
    const COMMIT: u32 = 0x1000;
    #[cfg(windows)]
    const READWRITE: u32 = 4;

    /// Two chunks polled in one call over a gap: of pages only reserved, which the system takes, and
    /// of a reservation without a record, which it refuses.
    #[cfg(windows)]
    #[test]
    fn the_system_reports_writes_around_a_gap() {
        const RELEASE: u32 = 0x8000;
        const GAP: usize = 0x2010_0000;
        const AFTER: usize = 0x2020_0000;
        let parts = |cuts: &[(usize, usize, u32)]| {
            // Another thread may take the address between the two steps: then again.
            (0..16).find_map(|_| {
                // SAFETY: fresh reservations, of which nothing is used yet.
                unsafe {
                    let base = VirtualAlloc(std::ptr::null_mut(), 1 << 32, RESERVE, READWRITE);
                    assert!(!base.is_null());
                    assert_ne!(VirtualFree(base, 0, RELEASE), 0);
                    let base = base.cast::<u8>();
                    cuts.iter()
                        .all(|&(at, len, kind)| {
                            !VirtualAlloc(base.add(at).cast(), len, kind, READWRITE).is_null()
                        })
                        .then_some(base)
                }
            })
        };
        let whole = [(0, 1 << 32, RESERVE_WATCHED)];
        let split = [
            (0, GAP, RESERVE_WATCHED),
            (GAP, AFTER - GAP, RESERVE),
            (AFTER, (1 << 32) - AFTER, RESERVE_WATCHED),
        ];
        for (cuts, refused) in [(&whole[..], false), (&split[..], true)] {
            let base = parts(cuts).expect("room for the guest space");
            let at = [0x2000_0000, AFTER];
            // SAFETY: only committed parts are written.
            unsafe {
                for ea in at {
                    let p = VirtualAlloc(base.add(ea).cast(), 0x1_0000, COMMIT, READWRITE);
                    assert!(!p.is_null());
                }
                let all = Windows.written(base as usize + at[0], 3 << 20, false, &mut [0; 768]);
                assert_eq!(all.is_none(), refused);
                let w = Watch::new(base, Windows, 1);
                for ea in at {
                    w.written_since(base.add(ea).cast(), 0x8000, 0);
                }
                assert_eq!(w.runs(0x200..0x300, 1).count(), 1);
                let e = w.epoch();
                for ea in at {
                    base.add(ea + 0x3000).write_volatile(1);
                }
                w.poll(1);
                for ea in at {
                    assert!(w.written_since(base.add(ea).cast(), 0x8000, e));
                    assert!(!w.written_since(base.add(ea).cast(), 0x3000, e));
                }
            }
        }
    }

    /// What the geometry thread relies on, with the system's record.
    #[cfg(windows)]
    #[test]
    fn copies_by_the_epoch_before_them_stay_true() {
        // SAFETY: a fresh reservation, of which only the committed part is used.
        unsafe {
            let base = VirtualAlloc(std::ptr::null_mut(), 1 << 32, RESERVE_WATCHED, READWRITE);
            assert!(!base.is_null());
            let base = base.cast::<u8>();
            let p = base.add(0x2000_0000);
            assert!(!VirtualAlloc(p.cast(), 0x10_0000, COMMIT, READWRITE).is_null());
            let mut w = Watch::start(base).unwrap();
            // Once as the game has it, once with the chunks dropped from the polls all the time.
            super::super::copies_stay_true(&w, p);
            w.decay = 3;
            super::super::copies_stay_true(&w, p);
        }
    }

    /// The system's own record, over guest memory reserved as the hosts reserve it.
    #[cfg(windows)]
    #[test]
    fn the_system_reports_real_writes() {
        // SAFETY: a fresh reservation, of which only committed parts are written.
        unsafe {
            let base = VirtualAlloc(std::ptr::null_mut(), 1 << 32, RESERVE_WATCHED, READWRITE);
            assert!(!base.is_null());
            let base = base.cast::<u8>();
            for ea in [0x1_0000, 0x2000_0000] {
                assert!(!VirtualAlloc(base.add(ea).cast(), 0x1_0000, COMMIT, READWRITE).is_null());
            }
            let w = Watch::start(base).unwrap();
            let p = base.add(0x2000_0000);
            w.written_since(p.cast(), 0x8000, 0);
            let e = w.epoch();
            w.poll(3);
            assert!(!w.written_since(p.cast(), 0x8000, e));
            p.add(0x3000).write_volatile(1);
            w.poll(1);
            assert!(w.written_since(p.cast(), 0x8000, e));
            assert!(!w.written_since(p.cast(), 0x3000, e));
            let e = w.epoch();
            w.self_begin(p.cast(), 0x1000);
            p.write_volatile(2);
            w.self_end(p.cast(), 0x1000);
            w.poll(3);
            assert!(!w.guest_written_since(p.cast(), 0x8000, e));
            assert!(w.written_since(p.cast(), 0x8000, e));
        }
    }
}
