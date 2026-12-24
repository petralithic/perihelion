//! Which pages of guest memory were written, and when, on POSIX hosts: the draw engine's write
//! watch (`libs/video/rsx_writewatch.h`), made from page protection.
//!
//! Windows reserves the guest space with `MEM_WRITE_WATCH` and asks the OS which pages were
//! written. macOS, Linux and Android have no such call, so the draw engine used to hash every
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
//! - `Own`: inside the engine's own write ([`rsx_ww_self_begin`] .. [`rsx_ww_self_end`]).
//!
//! Only the walker moves a page out of `Dirty`, `Hot` and `Own` or into `Armed`, and only the
//! fault handler (or [`rsx_ww_host_write`], its explicit form) moves one out of `Armed`; both
//! change protection before publishing the state that says so, and a fault that finds a
//! transition under way waits for it. A store between a poll's state change and its
//! `mprotect` goes through unrecorded, which is fine: the poll stamps the page after its
//! `mprotect`, so that store is still covered by the poll's epoch.
//!
//! The kernel does not fault on a read-only page: a `read` into one fails with `EFAULT`. Code
//! that has the kernel fill guest memory (file reads) brackets it with
//! [`rsx_ww_host_write_begin`] and [`rsx_ww_host_write_end`]: the pages are opened, and while
//! any bracket holds a page (a count per page) nothing makes it read-only again. Without the
//! count the walker's poll, on its own thread, re-armed a page between the opening and the
//! `read`: the read failed, `fread` came back short and a title's loader waited for data that
//! never came (two runs in nine hung, 2026-12-06). GPU writes into guest memory are not seen (as on Windows); the engine brackets
//! its own with `rsx_ww_self_begin`/`end`.
//!
//! The PPU fastmem view (ps3recomp `ppu_loader.cpp`) maps the same pages a second time; a
//! store through it would get past a protection set on the arena only, so every change is made
//! in both mappings, inside the view's ordinary-memory window.
//!
//! On by default on Apple hosts; on Linux off unless `RSX_WRITE_WATCH=1` (it caps a process's
//! mappings, see [`init`]). Not built for Android, where Aphelion's patch carries a C watch. `RSX_WRITE_WATCH=0` or `APH_NO_WRITE_WATCH=1`
//! turns it off whatever else is set (callers then hash, as before); `RSX_WW_LOG=1`
//! prints the fault, hot-page and check counts every 512 generations (about two seconds).

use libc::FILE;
use std::ffi::{c_int, c_uint, c_void};
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU16, AtomicU32, AtomicU64, AtomicUsize};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The 4 GB guest space.
const SPACE: u64 = 1 << 32;
/// Interest chunks: 1 MB.
const CHUNK_SHIFT: u32 = 20;
/// The guest ranges that hold what the RSX reads (`rsx_writewatch.c`'s `s_ranges`): the
/// title's heap, the second heap and RSX local memory.
const RANGES: [(u32, u32); 3] = [
    (0x2000_0000, 0x1000_0000),
    (0x4000_0000, 0x1000_0000),
    (0xC000_0000, 0x1000_0000),
];
/// The ranges above as a mask of `ea >> 28`.
const POLLED_MASK: u32 = 0x1014;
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

/// The poll's own bookkeeping (the walker thread's, behind a lock it alone takes).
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

struct Ww {
    /// `vm_base`.
    base: usize,
    /// The fastmem view and its ordinary-memory window `[lo, lo + span)` (0 = no view).
    view: usize,
    view_lo: u64,
    view_span: u64,
    shift: u32,
    st: Box<[AtomicU8]>,
    /// Per page: the host writes ([`rsx_ww_host_write_begin`]) under way into it. A page with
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

static WW: OnceLock<Option<Ww>> = OnceLock::new();
/// The PPU fastmem view and its ordinary-memory window ([`rsx_ww_set_view`]).
static VIEW: AtomicUsize = AtomicUsize::new(0);
static VIEW_LO: AtomicU64 = AtomicU64::new(0);
static VIEW_SPAN: AtomicU64 = AtomicU64::new(0);
static PREV_ACT: OnceLock<[libc::sigaction; 2]> = OnceLock::new();

unsafe extern "C" {
    static vm_base: *mut u8;
}

fn page_size() -> usize {
    // SAFETY: sysconf has no preconditions.
    let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(p).unwrap_or(4096).max(4096)
}

fn zeroed<T: Default>(n: usize) -> Box<[T]> {
    (0..n).map(|_| T::default()).collect()
}

/// The watch, if wanted (`forced`: whatever the environment says, for tests).
fn init(forced: bool) -> Option<Ww> {
    let set = |k: &str| {
        std::env::var_os(k).is_some_and(|v| !v.is_empty() && v.as_encoded_bytes()[0] != b'0')
    };
    // On by default where the page tables have no small cap on mappings (Apple); Linux and
    // Android split a mapping at every protection change and stop at `vm.max_map_count`
    // (65,530 by default), which per-page protection over the watched ranges can reach, so
    // there it waits for `RSX_WRITE_WATCH=1` until the watch caps its mappings.
    let wanted = match std::env::var_os("RSX_WRITE_WATCH") {
        Some(_) => set("RSX_WRITE_WATCH"),
        None => cfg!(target_vendor = "apple"),
    };
    if !forced && (!wanted || set("APH_NO_WRITE_WATCH")) {
        return None;
    }
    // SAFETY: set by the host before the walker runs.
    let base = unsafe { vm_base } as usize;
    if base == 0 {
        return None;
    }
    let ps = page_size();
    let shift = ps.trailing_zeros();
    let pages = (SPACE >> shift) as usize;
    let chunks = (SPACE >> CHUNK_SHIFT) as usize;
    let (view, view_span) = match VIEW.load(Acquire) {
        v if v == 0 || v == base => (0, 0),
        v => (v, VIEW_SPAN.load(Acquire)),
    };
    let ww = Ww {
        base,
        view,
        view_lo: VIEW_LO.load(Acquire),
        view_span,
        shift,
        st: zeroed(pages),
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
    };
    install_handler();
    let both = ["", ", arena and fastmem view"][usize::from(view != 0)];
    eprintln!(
        "[rsx ww] write watch on (page protection, {} KB pages{both}): cached geometry and textures are rechecked only when written",
        ps >> 10
    );
    Some(ww)
}

fn ww() -> Option<&'static Ww> {
    WW.get_or_init(|| init(false)).as_ref()
}

impl Ww {
    fn st(&self, p: usize) -> St {
        // SAFETY: only `St` values are ever stored.
        unsafe { std::mem::transmute::<u8, St>(self.st[p].load(SeqCst)) }
    }

    fn set(&self, p: usize, s: St) {
        self.st[p].store(s as u8, Release);
    }

    const fn pages_per_chunk(&self) -> usize {
        1 << (CHUNK_SHIFT - self.shift)
    }

    /// Stamps page `p` written at `epoch`, by the guest (low half) or by the engine itself
    /// (`own`, high half). Walker only.
    fn stamp_as(&self, p: usize, epoch: u32, own: bool) {
        let sh = if own { 32 } else { 0 };
        let keep = self.stamp[p].load(Relaxed) & !(0xFFFF_FFFF << sh);
        self.stamp[p].store(keep | u64::from(epoch) << sh, Relaxed);
        self.chunk_max[p >> (CHUNK_SHIFT - self.shift)].fetch_max(epoch, Relaxed);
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
        self.set(p, St::Dirty);
        self.dirty[p / 64].fetch_or(1 << (p % 64), AcqRel);
    }

    /// `mprotect` pages `[p, p + n)` in the arena and, inside its window, the view. Async-signal
    /// safe.
    fn protect(&self, p: usize, n: usize, write: bool) {
        let prot = libc::PROT_READ | if write { libc::PROT_WRITE } else { 0 };
        // SAFETY: whole pages of the guest arena, which stays mapped for the process's life, or
        // the same pages in the view's ordinary-memory window.
        let mp =
            |at: u64, len: u64| unsafe { libc::mprotect(at as *mut c_void, len as usize, prot) };
        let (off, end) = ((p as u64) << self.shift, ((p + n) as u64) << self.shift);
        let mut bad = mp(self.base as u64 + off, end - off);
        let (a, b) = (
            off.max(self.view_lo),
            end.min(self.view_lo + self.view_span),
        );
        if a < b {
            bad |= mp(self.view as u64 + a, b - a);
        }
        self.protect_failed.fetch_add(u64::from(bad != 0), Relaxed);
    }

    /// The page an address in the arena or the view falls in.
    fn page_of(&self, addr: usize) -> Option<usize> {
        // `view_span` is 0 without a view.
        let (a, base, view) = (addr as u64, self.base as u64, self.view as u64);
        let off = if a.wrapping_sub(base) < SPACE {
            a - base
        } else if a.wrapping_sub(view + self.view_lo) < self.view_span {
            a - view
        } else {
            return None;
        };
        Some((off >> self.shift) as usize)
    }

    /// A store into page `p` faulted (or is about to be made by the kernel): make the page
    /// writable and record it. True when the page is watched (the store can go ahead), false
    /// when the fault is not ours. Async-signal safe: atomics and `mprotect` only.
    fn open(&self, p: usize) -> bool {
        loop {
            match self.st(p) {
                St::Free => return false,
                St::Armed if self.claim(p) => {
                    self.protect(p, 1, true);
                    self.mark_dirty(p);
                    self.faults.fetch_add(1, Relaxed);
                    return true;
                }
                St::Armed => {}
                St::Opening | St::Arming => std::hint::spin_loop(),
                // Opened by another thread first.
                St::Dirty | St::Hot | St::Own => return true,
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

    fn poll(&self, nr: usize) {
        let Ok(mut g) = self.polls.lock() else {
            return;
        };
        let w = &mut *g;
        let epoch = self.epoch.fetch_add(1, Relaxed) + 1;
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
        let retry = new_gen && w.generation % HOT_RETRY == 0;
        let gen_now = w.generation;
        w.rearm.clear();
        for &(ea, size) in &RANGES[..nr] {
            let (p0, p1) = span(u64::from(ea), u64::from(ea) + u64::from(size), self.shift);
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
                if (u64::from(p) << self.shift) < lim {
                    self.stamp(p as usize, epoch);
                }
            }
        }
    }

    /// Arms chunk `c` (every page `Free` -> `Armed`), stamping its pages with `epoch`.
    fn pull(&self, c: usize, epoch: u32) {
        let per = self.pages_per_chunk();
        self.arm(c * per..c * per + per);
        (c * per..c * per + per).for_each(|p| self.stamp(p, epoch));
    }

    fn off(&self, host: *const c_void, len: c_uint) -> Option<(u64, u64)> {
        if host.is_null() || len == 0 {
            return None;
        }
        let off = (host as u64).wrapping_sub(self.base as u64);
        let end = off + u64::from(len);
        // Every 256 MB piece it touches polled (a span across two ranges and the gap between
        // them is not watched).
        (end <= SPACE && (off >> 28..=(end - 1) >> 28).all(|r| (POLLED_MASK >> r) & 1 != 0))
            .then_some((off, end))
    }

    fn since(&self, host: *const c_void, len: c_uint, epoch: u32, with_own: bool) -> bool {
        let Some((off, end)) = self.off(host, len) else {
            return true;
        };
        let (c0, c1) = span(off, end, CHUNK_SHIFT);
        if self.interest[c0..=c1].iter().any(|i| !i.load(Relaxed)) {
            // Chunks never armed: armed now, under a new epoch (later than any a reader has),
            // so this check and every older one read as written once.
            let e = self.epoch.fetch_add(1, Relaxed) + 1;
            for (c, armed) in self.interest[c0..=c1].iter().enumerate() {
                if !armed.swap(true, Relaxed) {
                    self.pull(c0 + c, e);
                }
            }
        }
        let (p0, p1) = span(off, end, self.shift);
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
}

/// The units of `1 << shift` bytes that `[off, end)` touches, first and last.
const fn span(off: u64, end: u64, shift: u32) -> (usize, usize) {
    ((off >> shift) as usize, ((end - 1) >> shift) as usize)
}

/// The watch (started if it was not) and the pages of `[host, host + len)`, all of it in the
/// polled ranges.
fn polled_pages(host: *const c_void, len: c_uint) -> Option<(&'static Ww, usize, usize)> {
    let w = ww()?;
    let (p0, p1) = w.off(host, len).map(|(off, end)| span(off, end, w.shift))?;
    Some((w, p0, p1))
}

/// The watch, if it runs, and the pages of `[host, host + len)` inside the arena.
fn host_pages(host: *const c_void, len: usize) -> Option<(&'static Ww, usize, usize)> {
    let w = WW.get()?.as_ref()?;
    let off = (host as u64).wrapping_sub(w.base as u64);
    if host.is_null() || len == 0 || off >= SPACE {
        return None;
    }
    let (p0, p1) = span(off, (off + len as u64).min(SPACE), w.shift);
    Some((w, p0, p1))
}

fn log_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RSX_WW_LOG").is_some())
}

extern "C" fn on_fault(sig: c_int, si: *mut libc::siginfo_t, uc: *mut c_void) {
    // SAFETY: the kernel's siginfo for this fault.
    let addr = || unsafe { (*si).si_addr() } as usize;
    if let Some(Some(w)) = WW.get()
        && !si.is_null()
        && w.page_of(addr()).is_some_and(|p| w.open(p))
    {
        return;
    }
    // Not ours: whatever handled these before.
    let i = usize::from(sig == libc::SIGBUS);
    if let Some(prev) = PREV_ACT.get() {
        let a = &prev[i];
        if a.sa_flags & libc::SA_SIGINFO != 0 && a.sa_sigaction != 0 {
            // SAFETY: the previous handler's own form.
            let f: extern "C" fn(c_int, *mut libc::siginfo_t, *mut c_void) =
                unsafe { std::mem::transmute(a.sa_sigaction) };
            f(sig, si, uc);
            return;
        }
        if a.sa_sigaction != libc::SIG_DFL && a.sa_sigaction != libc::SIG_IGN && a.sa_sigaction != 0
        {
            // SAFETY: as above, the plain form.
            let f: extern "C" fn(c_int) = unsafe { std::mem::transmute(a.sa_sigaction) };
            f(sig);
            return;
        }
    }
    // SAFETY: back to the default action; the access re-runs and the process dies as before.
    unsafe { libc::signal(sig, libc::SIG_DFL) };
}

fn install_handler() {
    // SAFETY: plain sigaction calls; the previous actions are kept for chaining before the new
    // handler can run.
    unsafe {
        let mut prev: [libc::sigaction; 2] = std::mem::zeroed();
        libc::sigaction(libc::SIGSEGV, std::ptr::null(), &raw mut prev[0]);
        libc::sigaction(libc::SIGBUS, std::ptr::null(), &raw mut prev[1]);
        if PREV_ACT.set(prev).is_err() {
            return;
        }
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_fault as *const () as usize;
        sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
        libc::sigemptyset(&raw mut sa.sa_mask);
        libc::sigaction(libc::SIGSEGV, &raw const sa, std::ptr::null_mut());
        libc::sigaction(libc::SIGBUS, &raw const sa, std::ptr::null_mut());
    }
}

/// `int rsx_ww_on(void)`: 1 when the watch runs.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_on() -> c_int {
    c_int::from(ww().is_some())
}

/// `void rsx_ww_poll(void)`: every page written since the last poll gets a new epoch.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_poll() {
    if let Some(w) = ww() {
        w.poll(RANGES.len());
    }
}

/// `void rsx_ww_poll_heap(void)`: the same for the title's heap only.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_poll_heap() {
    if let Some(w) = ww() {
        w.poll(1);
    }
}

/// `unsigned rsx_ww_epoch(void)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_epoch() -> c_uint {
    ww().map_or(0, |w| w.epoch.load(Relaxed))
}

/// `unsigned rsx_ww_page_size(void)`: the watch's granularity.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_page_size() -> c_uint {
    ww().map_or(4096, |w| 1 << w.shift)
}

/// `int rsx_ww_watched(const void* host, unsigned len)`: 1 when all of it is in a polled range,
/// so that the answers below are real ones.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_watched(host: *const c_void, len: c_uint) -> c_int {
    c_int::from(ww().is_some_and(|w| w.off(host, len).is_some()))
}

/// `int rsx_ww_written_since(const void* host, unsigned len, unsigned epoch)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_written_since(host: *const c_void, len: c_uint, epoch: c_uint) -> c_int {
    c_int::from(ww().is_none_or(|w| w.since(host, len, epoch, true)))
}

/// `int rsx_ww_guest_written_since(const void* host, unsigned len, unsigned epoch)`: the same,
/// not counting the engine's own writes.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_guest_written_since(host: *const c_void, len: c_uint, e: c_uint) -> c_int {
    c_int::from(ww().is_none_or(|w| w.since(host, len, e, false)))
}

/// `void rsx_ww_self_begin(const void* host, unsigned len)`: before the engine writes guest
/// memory itself. The pages' pending writes go into the coming epoch, and the pages are opened
/// (no fault per page) as `Own`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_self_begin(host: *const c_void, len: c_uint) {
    let Some((w, p0, p1)) = polled_pages(host, len) else {
        return;
    };
    let next = w.epoch.load(Relaxed) + 1;
    for p in (p0..=p1).filter(|&p| matches!(w.st(p), St::Dirty | St::Hot)) {
        w.stamp(p, next);
    }
    // Armed pages are opened like a fault would, so none of them is left read-only.
    w.open_range(p0, p1);
    for p in (p0..=p1).filter(|&p| w.st(p) == St::Dirty) {
        w.set(p, St::Own);
    }
}

/// `void rsx_ww_self_end(const void* host, unsigned len)`: after it. The pages hold only the
/// engine's write now: re-armed, and recorded for the caches only.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_self_end(host: *const c_void, len: c_uint) {
    let Some((w, p0, p1)) = polled_pages(host, len) else {
        return;
    };
    let next = w.epoch.load(Relaxed) + 1;
    for p in (p0..=p1).filter(|&p| w.st(p) != St::Free) {
        w.stamp_as(p, next, true);
    }
    let own = (p0..=p1).filter(|&p| w.st(p) == St::Own);
    w.arm(own.inspect(|&p| _ = w.dirty[p / 64].fetch_and(!(1 << (p % 64)), AcqRel)));
}

/// `void rsx_ww_host_write(const void* host, size_t len)`: every watched page of the range is
/// opened and recorded as a store would be, with nothing keeping it open afterwards. Any
/// thread. A write the kernel makes (a file read) or a change of protection needs the
/// bracket, [`rsx_ww_host_write_begin`] .. [`rsx_ww_host_write_end`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_host_write(host: *const c_void, len: usize) {
    if let Some((w, p0, p1)) = host_pages(host, len) {
        w.open_range(p0, p1);
    }
}

/// `void rsx_ww_host_write_begin(const void* host, size_t len)`: before the kernel writes into
/// guest memory (a file read), which a read-only page fails with `EFAULT` instead of faulting,
/// or before something else changes a guest page's protection. The range's watched pages are
/// opened, recorded as written, and kept open until the matching [`rsx_ww_host_write_end`].
/// Any thread; brackets may overlap.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_host_write_begin(host: *const c_void, len: usize) {
    let Some((w, p0, p1)) = host_pages(host, len) else {
        return;
    };
    for c in &w.host[p0..=p1] {
        c.fetch_add(1, SeqCst);
    }
    w.open_range(p0, p1);
}

/// `void rsx_ww_host_write_end(const void* host, size_t len)`: after it, with the same range.
/// The pages stay `Dirty`, so the next poll stamps them, after the write, and closes them.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_host_write_end(host: *const c_void, len: usize) {
    let Some((w, p0, p1)) = host_pages(host, len) else {
        return;
    };
    for c in &w.host[p0..=p1] {
        // Saturating: a bracket begun before the watch started counted nothing.
        let _ = c.try_update(SeqCst, SeqCst, |v| v.checked_sub(1));
    }
}

/// `size_t rsx_ww_fread(void* buf, size_t size, size_t n, FILE* f)`: `fread` into guest memory
/// inside [`rsx_ww_host_write_begin`] .. [`rsx_ww_host_write_end`].
///
/// # Safety
///
/// As `fread`: `buf` holds `size * n` writable bytes and `f` is an open stream.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_ww_fread(
    buf: *mut c_void,
    size: usize,
    n: usize,
    f: *mut FILE,
) -> usize {
    let len = size.saturating_mul(n);
    rsx_ww_host_write_begin(buf, len);
    // SAFETY: the caller's contract.
    let got = unsafe { libc::fread(buf, size, n, f) };
    rsx_ww_host_write_end(buf, len);
    got
}

/// `unsigned rsx_ww_heap_span_mb(void)`: the heap's chunks in the interest set.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_heap_span_mb() -> c_uint {
    let Some(w) = ww() else { return 0 };
    let (ea, size) = RANGES[0];
    let c0 = (ea >> CHUNK_SHIFT) as usize;
    let n = w.interest[c0..c0 + (size >> CHUNK_SHIFT) as usize]
        .iter()
        .filter(|b| b.load(Relaxed))
        .count();
    c_uint::try_from(n).unwrap_or(c_uint::MAX)
}

/// `void rsx_ww_set_view(uint8_t* view, uint32_t lo, uint64_t span)`: the PPU fastmem view
/// (ps3recomp `ppu_loader.cpp`), whose window `[lo, lo + span)` maps the arena's pages again.
/// Made before any guest code runs, so before the walker starts the watch.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_set_view(view: *mut u8, lo: u32, span: u64) {
    VIEW_LO.store(u64::from(lo), Release);
    VIEW_SPAN.store(span, Release);
    VIEW.store(view as usize, Release);
    if WW.get().is_some_and(Option::is_some) {
        eprintln!("[rsx ww] the fastmem view came after the watch: its stores are unwatched");
    }
}

/// Real faults on a private 4 GiB arena: the watch as the draw engine and the kernel see it.
#[cfg(test)]
mod tests {
    use super::*;

    // The C host's `vm_base`, which a test binary has no other definition of.
    #[unsafe(no_mangle)]
    #[allow(non_upper_case_globals)]
    static mut vm_base: *mut u8 = std::ptr::null_mut();

    /// An anonymous private reservation.
    fn map(len: usize, prot: c_int) -> *mut u8 {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE;
        // SAFETY: a fresh mapping.
        let m = unsafe { libc::mmap(std::ptr::null_mut(), len, prot, flags, -1, 0) };
        assert_ne!(m, libc::MAP_FAILED);
        m.cast()
    }

    /// The test arena (one for the process, as the watch is) with the watch on.
    fn arena() -> *mut u8 {
        static BASE: OnceLock<usize> = OnceLock::new();
        let base = *BASE.get_or_init(|| {
            let m = map(SPACE as usize, libc::PROT_READ | libc::PROT_WRITE);
            // SAFETY: set as the arena before the watch starts.
            unsafe { vm_base = m };
            m as usize
        });
        assert!(WW.get_or_init(|| init(true)).is_some());
        assert_eq!(rsx_ww_on(), 1);
        base as *mut u8
    }

    /// The kernel reading "abcd" from a pipe into `p`: the bytes it read (-1 on `EFAULT`).
    fn kernel_read(p: *mut u8) -> isize {
        let mut fds = [0; 2];
        // SAFETY: a pipe of this call's own; `p` is 4 bytes inside the arena.
        unsafe {
            assert_eq!(libc::pipe(fds.as_mut_ptr()), 0);
            assert_eq!(libc::write(fds[1], b"abcd".as_ptr().cast(), 4), 4);
            let n = libc::read(fds[0], p.cast(), 4);
            libc::close(fds[0]);
            libc::close(fds[1]);
            n
        }
    }

    /// A store into the arena (faulting, and opened by the handler, if the page is armed).
    fn put(p: *mut u8, v: u8) {
        // SAFETY: callers pass addresses inside the arena.
        unsafe { p.write_volatile(v) };
    }

    /// The kernel filling watched pages while the walker polls on another thread: every read
    /// lands whole. Without the per-page bracket count the poll re-armed a page between
    /// `rsx_ww_host_write_begin` and the `read`, which then failed with `EFAULT` (a title's
    /// loader waited for good on the short `fread`).
    #[test]
    fn host_writes_survive_a_concurrent_poll() {
        // The second heap's 256 MB, armed whole; each round writes a page no round wrote before,
        // so none goes hot (a hot page is never re-armed, and the race would not show).
        let (ea, size) = RANGES[1];
        let (start, ps) = (arena() as usize + ea as usize, page_size());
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
        let base = arena();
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
        use crate::ppu::arena;
        let a = arena::reserve(false);
        assert!(!a.is_null());
        // A view over the arena's first 64 MiB; pages are 16 KiB here.
        let v = map(0x400_0000, libc::PROT_NONE);
        // SAFETY: a fresh PROT_NONE reservation for the view.
        assert!(unsafe { arena::map_view(v, a, 0x400_0000) });
        let (off, ps) = (0x200_0000usize, page_size());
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
