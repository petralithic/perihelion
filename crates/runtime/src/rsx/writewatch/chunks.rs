//! The write watch from page protection, on macOS and Linux.
//!
//! These have no call that says which pages were written, so the draw engine used to hash every
//! cached texture, vertex block and index run again each frame to notice a change: on the GPU
//! replay bench's capture that hashing was about 15% of the RSX walker thread. Here the pages
//! the engine's caches read are made read-only instead; the first store into one faults, the
//! handler records the page and opens it again, and the walker's next poll stamps it with an
//! epoch and closes it. A cached copy whose pages have no later stamp is unchanged, and skips
//! its hash.
//!
//! Each page is in one of these states (one byte, [`St`]):
//!
//! - `Free`: not watched (its 1 MB chunk was never asked about). Every check of it reports
//!   "written"; the first check in a chunk arms the whole chunk.
//! - `Armed`: read-only, unwritten since the last poll.
//! - `Opening`: a store faulted and the handler is making it writable.
//! - `Dirty`: written since the last poll, writable; the poll stamps and re-arms it.
//! - `Hot`: written in several generations (about frames) running; left writable and stamped at every poll (so read
//!   as always written, as with no watch at all) instead of faulting once a frame. Re-armed
//!   every [`HOT_RETRY`] generations in case it has calmed down.
//! - `Arming`: the walker is making it read-only.
//! - `Own`: inside the engine's own write ([`Watch::self_begin`] .. [`Watch::self_end`]).
//!
//! Only the walker moves a page out of `Dirty`, `Hot` and `Own` or into `Armed`, and only the
//! fault handler (or [`Watch::host_write`], its explicit form) moves one out of `Armed`; both
//! change protection before publishing the state that says so, and a fault that finds a
//! transition under way waits for it. A store between a poll's state change and its
//! `mprotect` goes through unrecorded, which is fine: the poll stamps the page after its
//! `mprotect`, so that store is still covered by the poll's epoch.
//!
//! The kernel does not fault on a read-only page: a `read` into one fails with `EFAULT`. Code
//! that has the kernel fill guest memory (file reads) brackets it with
//! [`Watch::host_write_begin`] and [`Watch::host_write_end`]: the pages are opened, and while
//! any bracket holds a page (a count per page) nothing makes it read-only again. Without the
//! count the walker's poll, on its own thread, re-armed a page between the opening and the
//! `read`: the read failed, `fread` came back short and a title's loader waited for data that
//! never came (two runs in nine hung, 2026-12-06). GPU writes into guest memory are not seen (as
//! on Windows); the engine brackets its own with [`Watch::self_begin`]/`end`.
//!
//! `RSX_WW_LOG=1` prints the fault and hot-page counts every 128 generations.

use super::fault::{self, Arena, Retries};
use super::{
    RANGES, SPACE, count, g_rsx_ww_demand_pulls, g_rsx_ww_pages, guest_range, span, watched_range,
    zeroed,
};
use std::ffi::{c_uint, c_void};
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU16, AtomicU32, AtomicU64};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// Interest chunks: 1 MB.
const CHUNK_SHIFT: u32 = 20;
/// A generation: full polls at least this far apart (a title polls at every move of its put
/// pointer, which can be many times a frame).
const GENERATION: Duration = Duration::from_millis(4);
/// Found dirty again within this many generations (32 ms: once a frame down to 30 FPS) counts
/// toward [`HOT_STREAK`]. A page the game rewrites every frame (index and vertex streams,
/// constants) would otherwise fault once a frame on the thread that writes it, which is
/// usually the main PPU thread: in a title at 2x a strict "next generation" rule left those pages
/// faulting and put about 0.5 ms a frame on the main thread.
const STREAK_GAP: u32 = 8;
/// Dirty this many times, each within [`STREAK_GAP`] of the last: `Hot`.
const HOT_STREAK: u8 = 3;
/// `Hot` pages are re-armed every this many generations (about two seconds).
const HOT_RETRY: u32 = 512;

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum St {
    Free = 0,
    Armed = 1,
    Opening = 2,
    Dirty = 3,
    Hot = 4,
    Arming = 5,
    Own = 6,
}

/// What [`Watch::open`] found.
enum Opened {
    /// Not a page of the watch.
    Unwatched,
    /// Armed, and opened by this call.
    Now,
    /// Writable: another thread was first.
    Already,
}

/// The poll's own bookkeeping, whose lock is also held for a chunk's first check and around the
/// engine's own writes: the geometry thread checks pages beside the walker.
struct Polls {
    generation: u32,
    generation_at: Instant,
    /// Pages in `Hot`.
    hot: Vec<u32>,
    /// Per page: the generation it was last found dirty in, and in how many running.
    runs: Vec<(u32, u8)>,
    /// Scratch: pages to re-arm.
    rearm: Vec<u32>,
}

pub struct Watch {
    arena: Arena,
    st: Box<[AtomicU8]>,
    retries: Box<[Retries]>,
    /// Per page: the host writes ([`Watch::host_write_begin`]) under way into it. A page with
    /// one is never made read-only: the arming side moves it to `Arming`, then reads this
    /// (both `SeqCst`), and a bracket adds to it, then reads the state, so one of the two
    /// always sees the other.
    host: Box<[AtomicU16]>,
    /// One bit a page, set by the fault handler once it opened the page.
    dirty: Box<[AtomicU64]>,
    /// Per page: the epoch it was last seen written in (low half) and written by the engine
    /// itself (high half). Written by the walker only.
    stamp: Box<[AtomicU64]>,
    /// Per chunk: the highest epoch of any stamp in it, so a check of a chunk nothing wrote
    /// since reads one word instead of one per page.
    chunk_max: Box<[AtomicU32]>,
    /// Chunks armed (the interest set); a chunk stays in it for good.
    interest: Box<[AtomicBool]>,
    epoch: AtomicU32,
    polls: Mutex<Polls>,
    /// For `RSX_WW_LOG`: faults taken, and `mprotect` calls that failed.
    faults: AtomicU64,
    protect_failed: AtomicU64,
}

impl Watch {
    pub fn start(base: *mut u8) -> Option<Self> {
        let arena = Arena::new(base, &fault::VIEW);
        let pages = (SPACE >> arena.shift) as usize;
        let chunks = (SPACE >> CHUNK_SHIFT) as usize;
        // SAFETY: zero is a valid value of every one of these: atomics, and `St::Free`.
        let w = unsafe {
            Self {
                arena,
                st: zeroed(pages),
                retries: zeroed(pages),
                host: zeroed(pages),
                dirty: zeroed(pages.div_ceil(64)),
                stamp: zeroed(pages),
                chunk_max: zeroed(chunks),
                interest: zeroed(chunks),
                epoch: AtomicU32::new(1),
                polls: Mutex::new(Polls {
                    generation: 1,
                    generation_at: Instant::now(),
                    hot: Vec::new(),
                    runs: vec![(0, 0); pages],
                    rearm: Vec::new(),
                }),
                faults: AtomicU64::new(0),
                protect_failed: AtomicU64::new(0),
            }
        };
        if !fault::install(|addr| super::running().is_some_and(|w| w.fault(addr))) {
            eprintln!("[rsx ww] no fault handler: cached data is hashed instead");
            return None;
        }
        eprintln!(
            "[rsx ww] write watch on (page protection, {} KB pages): cached geometry and textures are rechecked only when written",
            w.page_size() >> 10
        );
        Some(w)
    }

    fn st(&self, p: usize) -> St {
        // SAFETY: only `St` values are ever stored.
        unsafe { std::mem::transmute::<u8, St>(self.st[p].load(SeqCst)) }
    }

    fn set(&self, p: usize, s: St) {
        self.st[p].store(s as u8, Release);
    }

    const fn pages_per_chunk(&self) -> usize {
        1 << (CHUNK_SHIFT - self.arena.shift)
    }

    /// Stamps page `p` written at `epoch`, by the guest (low half) or by the engine itself
    /// (`own`, high half). Walker only.
    fn stamp_as(&self, p: usize, epoch: u32, own: bool) {
        let sh = if own { 32 } else { 0 };
        let keep = self.stamp[p].load(Relaxed) & !(0xFFFF_FFFF << sh);
        self.stamp[p].store(keep | u64::from(epoch) << sh, Relaxed);
        self.chunk_max[p >> (CHUNK_SHIFT - self.arena.shift)].fetch_max(epoch, Relaxed);
    }

    fn stamp(&self, p: usize, epoch: u32) {
        self.stamp_as(p, epoch, false);
    }

    /// `Armed` -> `Opening`, if it is armed.
    fn claim(&self, p: usize) -> bool {
        let (a, o) = (St::Armed as u8, St::Opening as u8);
        self.st[p].compare_exchange(a, o, SeqCst, SeqCst).is_ok()
    }

    /// Page `p` (open) is `Dirty`, then its bit is set: a poll that takes the bit must find
    /// the page Dirty, or it drops the bit and the page stays open and unreported for good
    /// (the poll runs on another thread).
    fn mark_dirty(&self, p: usize) {
        self.retries[p].reset();
        self.set(p, St::Dirty);
        self.dirty[p / 64].fetch_or(1 << (p % 64), AcqRel);
    }

    /// Changes the protection of pages `[p, p + n)`. Async-signal safe.
    fn protect(&self, p: usize, n: usize, write: bool) {
        let (off, len) = (
            (p as u64) << self.arena.shift,
            (n as u64) << self.arena.shift,
        );
        let ok = self.arena.protect(off, len, write);
        self.protect_failed.fetch_add(u64::from(!ok), Relaxed);
    }

    /// A store at a host address faulted: true when it can run again. Async-signal safe:
    /// atomics and `mprotect` only.
    fn fault(&self, addr: usize) -> bool {
        let Some(off) = self.arena.guest(addr) else {
            return false;
        };
        let p = (off >> self.arena.shift) as usize;
        match self.open(p) {
            Opened::Unwatched => false,
            Opened::Now => true,
            Opened::Already => self.retries[p].again(),
        }
    }

    /// Makes page `p` writable and records it, for a store that faulted or one the kernel is
    /// about to make.
    fn open(&self, p: usize) -> Opened {
        let mut spins = 0u32;
        loop {
            match self.st(p) {
                St::Free => return Opened::Unwatched,
                St::Armed if self.claim(p) => {
                    self.protect(p, 1, true);
                    self.mark_dirty(p);
                    self.faults.fetch_add(1, Relaxed);
                    return Opened::Now;
                }
                St::Armed => {}
                St::Opening | St::Arming => {
                    // An `mprotect` or two; past that whoever is at it needs the CPU.
                    spins += 1;
                    if spins < 64 {
                        std::hint::spin_loop();
                    } else {
                        // SAFETY: no preconditions; async-signal safe on Linux and macOS.
                        _ = unsafe { libc::sched_yield() };
                    }
                }
                St::Dirty | St::Hot | St::Own => return Opened::Already,
            }
        }
    }

    /// [`Self::open`] for every `Armed` page of `[p0, p1]`, one `mprotect` a run (a file read
    /// of megabytes would otherwise take a fault, or a call, a page).
    fn open_range(&self, p0: usize, p1: usize) {
        let mut p = p0;
        while p <= p1 {
            if !self.claim(p) {
                // Not armed, or being changed: the single-page path waits it out.
                if self.st(p) != St::Free {
                    self.open(p);
                }
                p += 1;
                continue;
            }
            let mut q = p + 1;
            while q <= p1 && self.claim(q) {
                q += 1;
            }
            self.protect(p, q - p, true);
            (p..q).for_each(|r| self.mark_dirty(r));
            p = q;
        }
    }

    /// Makes `pages` (ascending, each in a state only the walker leaves: `Dirty`, `Hot`, `Own`,
    /// or `Free` from [`Self::pull`]) read-only, one `mprotect` a run. A page a host write
    /// holds ([`Self::host`]) is left writable as `Dirty` with its bit set again, for a later
    /// poll.
    fn arm(&self, pages: impl Iterator<Item = usize>) {
        let flush = |start: usize, n: usize| {
            if n != 0 {
                self.protect(start, n, false);
                for q in start..start + n {
                    self.set(q, St::Armed);
                }
            }
        };
        // The run gathered so far: [start, start + n).
        let (mut start, mut n) = (0, 0);
        for p in pages {
            let was = self.st(p);
            self.st[p].store(St::Arming as u8, SeqCst);
            if self.host[p].load(SeqCst) != 0 {
                if was == St::Free {
                    // Never opened by the watch: make sure the host write can land.
                    self.protect(p, 1, true);
                }
                self.mark_dirty(p);
                flush(start, n);
                n = 0;
            } else if n != 0 && p == start + n {
                n += 1;
            } else {
                flush(start, n);
                (start, n) = (p, 1);
            }
        }
        flush(start, n);
    }

    /// Re-arms `pages` (sorted, each in a state only the walker leaves) and stamps them.
    fn rearm(&self, pages: &[u32], epoch: u32) {
        self.arm(pages.iter().map(|&p| p as usize));
        for &p in pages {
            self.stamp(p as usize, epoch);
        }
    }

    pub fn poll(&self, nr: usize) {
        let mut g = self.lock();
        let w = &mut *g;
        let epoch = self.epoch.load(Relaxed) + 1;
        // A new generation on a full poll at least GENERATION after the last.
        let new_gen = nr > 1 && w.generation_at.elapsed() >= GENERATION;
        if new_gen {
            w.generation += 1;
            w.generation_at = Instant::now();
            if log_on() && w.generation % 128 == 0 {
                let (f, bad) = (self.faults.load(Relaxed), self.protect_failed.load(Relaxed));
                let hot = w.hot.len();
                eprintln!("[rsx ww] {f} faults so far; {hot} hot pages; {bad} mprotect failures");
            }
        }
        let retry = new_gen && w.generation.is_multiple_of(HOT_RETRY);
        let gen_now = w.generation;
        w.rearm.clear();
        for &(ea, size) in &RANGES[..nr] {
            let (p0, p1) = span(
                u64::from(ea),
                u64::from(ea) + u64::from(size),
                self.arena.shift,
            );
            for wi in p0 / 64..=p1 / 64 {
                let mut bits = self.dirty[wi].swap(0, AcqRel);
                while bits != 0 {
                    let p = wi * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if self.st(p) != St::Dirty {
                        continue;
                    }
                    let (last, s) = w.runs[p];
                    let s = match gen_now.wrapping_sub(last) {
                        0 => s.max(1),
                        1..=STREAK_GAP => s.saturating_add(1),
                        _ => 1,
                    };
                    w.runs[p] = (gen_now, s);
                    if s >= HOT_STREAK {
                        self.set(p, St::Hot);
                        w.hot.push(p as u32);
                    } else {
                        w.rearm.push(p as u32);
                    }
                }
            }
        }
        count(&g_rsx_ww_pages, (w.rearm.len() + w.hot.len()) as u64);
        self.rearm(&w.rearm, epoch);
        if retry && !w.hot.is_empty() {
            let mut hot = std::mem::take(&mut w.hot);
            hot.sort_unstable();
            for &p in &hot {
                w.runs[p as usize].1 = 0;
            }
            self.rearm(&hot, epoch);
        } else {
            let lim = u64::from(RANGES[nr - 1].0) + u64::from(RANGES[nr - 1].1);
            for &p in &w.hot {
                if (u64::from(p) << self.arena.shift) < lim {
                    self.stamp(p as usize, epoch);
                }
            }
        }
        self.publish(epoch);
    }

    /// Arms chunk `c` (every page `Free` -> `Armed`), stamping its pages with `epoch`.
    fn pull(&self, c: usize, epoch: u32) {
        let per = self.pages_per_chunk();
        self.arm(c * per..c * per + per);
        (c * per..c * per + per).for_each(|p| self.stamp(p, epoch));
    }

    /// The pages of `[host, host + len)`, all of it in the polled ranges.
    fn polled_pages(&self, host: *const c_void, len: c_uint) -> Option<(usize, usize)> {
        let (off, end) = watched_range(self.arena.base, host, len)?;
        Some(span(off, end, self.arena.shift))
    }

    /// The pages of `[host, host + len)` inside the arena.
    fn host_pages(&self, host: *const c_void, len: usize) -> Option<(usize, usize)> {
        let (off, end) = guest_range(self.arena.base, host, len)?;
        Some(span(off, end, self.arena.shift))
    }

    /// Arms those of the chunks `c0..=c1` never armed, under a new epoch (later than any a reader
    /// has), so this check and every older one read as written once. Once a chunk, so out of line:
    /// inlined it made each check save twelve registers.
    #[cold]
    #[inline(never)]
    fn arm_chunks(&self, c0: usize, c1: usize) {
        let _polls = self.lock();
        let e = self.epoch.load(Relaxed) + 1;
        for (c, armed) in self.interest[c0..=c1].iter().enumerate() {
            if !armed.load(Relaxed) {
                self.pull(c0 + c, e);
                armed.store(true, Release);
                count(&g_rsx_ww_demand_pulls, 1);
            }
        }
        self.publish(e);
    }

    fn since(&self, host: *const c_void, len: c_uint, epoch: u32, with_own: bool) -> bool {
        let Some((off, end)) = watched_range(self.arena.base, host, len) else {
            return true;
        };
        let (c0, c1) = span(off, end, CHUNK_SHIFT);
        if self.interest[c0..=c1].iter().any(|i| !i.load(Acquire)) {
            self.arm_chunks(c0, c1);
        }
        let (p0, p1) = span(off, end, self.arena.shift);
        let per = self.pages_per_chunk();
        (c0..=c1).any(|c| {
            let (a, b) = (p0.max(c * per), p1.min(c * per + per - 1));
            self.chunk_max[c].load(Relaxed) > epoch
                && self.stamp[a..=b].iter().any(|s| {
                    let s = s.load(Relaxed);
                    (s as u32) > epoch || (with_own && ((s >> 32) as u32) > epoch)
                })
        })
    }

    /// Whoever keeps it reads it before the bytes it stands for: every write a stamp up to it was
    /// for is in them.
    pub fn epoch(&self) -> u32 {
        self.epoch.load(Acquire)
    }

    /// `epoch` is there for the readers, all of its stamps before it.
    fn publish(&self, epoch: u32) {
        self.epoch.store(epoch, Release);
    }

    /// Held by whoever stamps pages or arms them.
    fn lock(&self) -> MutexGuard<'_, Polls> {
        self.polls.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub const fn page_size(&self) -> u32 {
        1 << self.arena.shift
    }

    pub fn watched(&self, host: *const c_void, len: c_uint) -> bool {
        watched_range(self.arena.base, host, len).is_some()
    }

    pub fn written_since(&self, host: *const c_void, len: c_uint, epoch: u32) -> bool {
        self.since(host, len, epoch, true)
    }

    pub fn guest_written_since(&self, host: *const c_void, len: c_uint, epoch: u32) -> bool {
        self.since(host, len, epoch, false)
    }

    /// The pages' pending writes go into the coming epoch, and the pages are opened (no fault
    /// per page) as `Own`.
    pub fn self_begin(&self, host: *const c_void, len: c_uint) {
        let Some((p0, p1)) = self.polled_pages(host, len) else {
            return;
        };
        let _polls = self.lock();
        let next = self.epoch() + 1;
        for p in (p0..=p1).filter(|&p| matches!(self.st(p), St::Dirty | St::Hot)) {
            self.stamp(p, next);
        }
        // Armed pages are opened like a fault would, so none of them is left read-only.
        self.open_range(p0, p1);
        for p in (p0..=p1).filter(|&p| self.st(p) == St::Dirty) {
            self.set(p, St::Own);
        }
    }

    /// The pages hold only the engine's write now: re-armed, and recorded for the caches only.
    pub fn self_end(&self, host: *const c_void, len: c_uint) {
        let Some((p0, p1)) = self.polled_pages(host, len) else {
            return;
        };
        let _polls = self.lock();
        let next = self.epoch() + 1;
        for p in (p0..=p1).filter(|&p| self.st(p) != St::Free) {
            self.stamp_as(p, next, true);
        }
        let own = (p0..=p1).filter(|&p| self.st(p) == St::Own);
        self.arm(own.inspect(|&p| _ = self.dirty[p / 64].fetch_and(!(1 << (p % 64)), AcqRel)));
    }

    /// Stamps the pages under a new epoch. They stay as the store left them, for the next poll.
    pub fn written_now(&self, host: *const c_void, len: c_uint) {
        if let Some((p0, p1)) = self.polled_pages(host, len) {
            let _polls = self.lock();
            let epoch = self.epoch.load(Relaxed) + 1;
            (p0..=p1).for_each(|p| self.stamp(p, epoch));
            self.publish(epoch);
        }
    }

    pub fn host_write(&self, host: *const c_void, len: usize) {
        if let Some((p0, p1)) = self.host_pages(host, len) {
            self.open_range(p0, p1);
        }
    }

    pub fn host_write_begin(&self, host: *const c_void, len: usize) {
        let Some((p0, p1)) = self.host_pages(host, len) else {
            return;
        };
        for c in &self.host[p0..=p1] {
            c.fetch_add(1, SeqCst);
        }
        self.open_range(p0, p1);
    }

    /// The pages stay `Dirty`, so the next poll stamps them, after the write, and closes them.
    pub fn host_write_end(&self, host: *const c_void, len: usize) {
        let Some((p0, p1)) = self.host_pages(host, len) else {
            return;
        };
        for c in &self.host[p0..=p1] {
            // Saturating: a bracket begun before the watch started counted nothing.
            let _ = c.try_update(SeqCst, SeqCst, |v| v.checked_sub(1));
        }
    }

    /// Opens every closed page; the next poll closes them again.
    pub fn open_all(&self) {
        self.open_range(0, self.st.len() - 1);
    }

    /// The heap's chunks in the interest set.
    pub fn heap_span_mb(&self) -> u32 {
        let (c0, c1) = span(
            u64::from(RANGES[0].0),
            u64::from(RANGES[0].0) + u64::from(RANGES[0].1),
            CHUNK_SHIFT,
        );
        let n = self.interest[c0..=c1].iter().filter(|b| b.load(Relaxed));
        n.count() as u32
    }
}

fn log_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RSX_WW_LOG").is_some())
}

/// Real faults on a private 4 GiB arena: the watch as the draw engine and the kernel see it.
#[cfg(test)]
mod tests {
    #[cfg(target_vendor = "apple")]
    use super::super::testing::map_twice;
    use super::super::testing::{guest, kernel_read, put};
    use super::super::*;
    use super::*;

    /// The kernel filling watched pages while the walker polls on another thread: every read
    /// lands whole. Without the per-page bracket count the poll re-armed a page between
    /// `rsx_ww_host_write_begin` and the `read`, which then failed with `EFAULT` (a title's
    /// loader waited for good on the short `fread`).
    #[test]
    fn host_writes_survive_a_concurrent_poll() {
        // The second heap's 256 MB, armed whole; each round writes a page no round wrote before,
        // so none goes hot (a hot page is never re-armed, and the race would not show).
        let (ea, size) = RANGES[1];
        let (base, _, _turn) = guest();
        let (start, ps) = (base as usize + ea as usize, rsx_ww_page_size() as usize);
        assert_eq!(rsx_ww_written_since(start as *const c_void, size, 0), 1);
        let stop = AtomicBool::new(false);
        let rounds = 4000.min(size as usize / ps);
        let short = std::thread::scope(|s| {
            s.spawn(|| {
                while !stop.load(Relaxed) {
                    rsx_ww_poll();
                }
            });
            let short = (0..rounds)
                .filter(|i| {
                    let p = (start + i * ps) as *mut u8;
                    // Faults and opens the page, which is then Dirty, the state polls re-arm.
                    put(p, 1);
                    rsx_ww_host_write_begin(p.cast(), 4);
                    let n = kernel_read(p);
                    rsx_ww_host_write_end(p.cast(), 4);
                    n != 4
                })
                .count();
            stop.store(true, Relaxed);
            short
        });
        assert_eq!(
            short, 0,
            "{short} of {rounds} host reads failed with EFAULT"
        );
    }

    #[test]
    fn stores_reads_and_own_writes_are_seen() {
        let (base, _, _turn) = guest();
        // SAFETY: inside the arena.
        let p = unsafe { base.add(0x2000_0100) };
        let len = 64;
        let since = |e| rsx_ww_written_since(p.cast(), len, e);

        // First check of the chunk: armed now, so it reads as written once.
        assert_eq!(since(0), 1);
        let e = rsx_ww_epoch();
        assert_eq!(since(e), 0);
        rsx_ww_poll();
        assert_eq!(since(e), 0, "a poll with no store changes nothing");

        // A store faults, is let through, and the next poll stamps it.
        put(p, 7);
        // SAFETY: inside the arena.
        assert_eq!(unsafe { p.read_volatile() }, 7);
        rsx_ww_poll();
        assert_eq!(since(e), 1);
        let e = rsx_ww_epoch();
        assert_eq!(since(e), 0);
        // Re-armed by that poll: the next store faults again.
        put(p.wrapping_add(1), 8);
        rsx_ww_poll_heap();
        assert_eq!(since(e), 1);

        // A copy of the walker's: seen before the next poll, which arms the page again.
        let e = rsx_ww_epoch();
        put(p, 10);
        assert_eq!(since(e), 0);
        super::super::written_now(p, len);
        assert_eq!(since(e), 1);
        assert_eq!(since(rsx_ww_epoch()), 0);
        rsx_ww_poll();

        // The engine's own write: seen by caches, not as the guest's.
        let e = rsx_ww_epoch();
        rsx_ww_self_begin(p.cast(), len);
        put(p, 9);
        rsx_ww_self_end(p.cast(), len);
        rsx_ww_poll();
        assert_eq!(rsx_ww_guest_written_since(p.cast(), len, e), 0);
        assert_eq!(since(e), 1);

        // The kernel writing into an armed page fails unless it is opened first.
        assert_eq!(kernel_read(p), -1, "EFAULT into a read-only page");
        let e = rsx_ww_epoch();
        rsx_ww_host_write_begin(p.cast(), 4);
        assert_eq!(kernel_read(p), 4);
        rsx_ww_host_write_end(p.cast(), 4);
        // SAFETY: inside the arena.
        assert_eq!(unsafe { std::slice::from_raw_parts(p, 4) }, b"abcd");
        rsx_ww_poll();
        assert_eq!(since(e), 1);

        // Outside the polled ranges: never watched, always "written".
        let q = base.wrapping_add(0x1000_0000);
        assert_eq!(rsx_ww_watched(q.cast(), 4), 0);
        assert_eq!(rsx_ww_written_since(q.cast(), 4, u32::MAX), 1);
    }

    /// Darwin: does protecting arena pages keep them shared with the fastmem view?
    #[cfg(target_vendor = "apple")]
    #[test]
    fn view_stays_shared_through_protection_changes() {
        let (a, v) = map_twice();
        let (off, ps) = (0x200_0000usize, crate::vm::host_page_size() as usize);
        // SAFETY: inside both mappings; protection changed only between accesses.
        unsafe {
            let flip = |o: usize| {
                for prot in [libc::PROT_READ, libc::PROT_READ | libc::PROT_WRITE] {
                    libc::mprotect(a.add(o).cast(), ps, prot);
                    libc::mprotect(v.add(o).cast(), ps, prot);
                }
            };
            let shared = |o: usize, x: u8| {
                a.add(o).write_volatile(x);
                assert_eq!(v.add(o).read_volatile(), x, "view sees an arena store");
                v.add(o).write_volatile(x + 1);
                assert_eq!(a.add(o).read_volatile(), x + 1, "arena sees a view store");
            };
            shared(off, 1);
            flip(off);
            shared(off, 3);
            // An untouched page, protected before its first write.
            flip(off + 4 * ps);
            shared(off + 4 * ps, 5);
        }
    }
}
