//! Which pages of guest memory were written, and when: the draw engine's write watch
//! (`libs/video/rsx_writewatch.h`).
//!
//! The engine keeps converted geometry and decoded textures, and has to notice when the title
//! rewrites them. Hashing every cached byte on every use was the largest cost of a draw, so the
//! watch answers instead, in epochs: a cached copy whose pages were not written after the epoch
//! it was checked in is unchanged.
//!
//! Three hosts, three ways to know, one interface:
//!
//! - [`tracked`], **Windows**: the guest space is reserved with `MEM_WRITE_WATCH` and the system
//!   reports the pages written.
//! - [`chunks`], **macOS and Linux**: page protection, armed a 1 MB chunk at a time and closed
//!   again by the walker's poll.
//! - [`pages`], **Android**: page protection too, but only on the pages a cache just asked about,
//!   opened 64 KB at a time and with a cap on the mappings that costs.
//!
//! WebAssembly has none of these, so the watch is off there and callers hash.
//!
//! `RSX_WRITE_WATCH=0` or `APH_NO_WRITE_WATCH=1` turns it off everywhere. It is on by default
//! but on Linux, where it waits for `RSX_WRITE_WATCH=1`: a chunk's pages can split more
//! mappings than `vm.max_map_count` (65,530) allows, and [`chunks`] does not count them.

use std::ffi::{c_int, c_uint, c_void};
use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;

#[cfg(all(unix, not(target_os = "android"), not(target_family = "wasm")))]
mod chunks;
#[cfg(all(unix, not(target_family = "wasm")))]
mod fault;
#[cfg(target_family = "wasm")]
mod off;
#[cfg(any(target_os = "android", all(test, unix, not(target_family = "wasm"))))]
#[cfg_attr(
    not(target_os = "android"),
    allow(dead_code, reason = "tested on every Unix, used on Android")
)]
mod pages;
#[cfg(any(windows, all(test, target_pointer_width = "64")))]
#[cfg_attr(
    not(windows),
    allow(dead_code, reason = "tested everywhere, used on Windows")
)]
mod tracked;

#[cfg(all(unix, not(target_os = "android"), not(target_family = "wasm")))]
use chunks::Watch;
#[cfg(target_family = "wasm")]
use off::Watch;
#[cfg(target_os = "android")]
use pages::Watch;
#[cfg(windows)]
type Watch = tracked::Watch<tracked::Windows>;

/// The 4 GB guest space.
#[cfg_attr(target_family = "wasm", allow(dead_code, reason = "no watch there"))]
const SPACE: u64 = 1 << 32;
/// The guest ranges that hold what the RSX reads: the title's heap (vertex, index and texture
/// data), the second heap and RSX local memory. Everything outside them always reads as written.
const RANGES: [(u32, u32); 3] = [
    (0x2000_0000, RANGE_SIZE),
    (0x4000_0000, RANGE_SIZE),
    (0xC000_0000, RANGE_SIZE),
];
const RANGE_SIZE: u32 = 0x1000_0000;

/// Counters the engine's `RSX_ENG_STATS` report prints and clears (plain `unsigned long long`
/// there, bumped by the walker alone).
#[unsafe(no_mangle)]
pub static g_rsx_ww_poll_us: AtomicU64 = AtomicU64::new(0);
#[unsafe(no_mangle)]
pub static g_rsx_ww_polls: AtomicU64 = AtomicU64::new(0);
/// Pages found written.
#[unsafe(no_mangle)]
pub static g_rsx_ww_pages: AtomicU64 = AtomicU64::new(0);
#[unsafe(no_mangle)]
pub static g_rsx_ww_heap_us: AtomicU64 = AtomicU64::new(0);
#[unsafe(no_mangle)]
pub static g_rsx_ww_heap_polls: AtomicU64 = AtomicU64::new(0);
#[unsafe(no_mangle)]
pub static g_rsx_ww_range_us: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// `GetWriteWatch` calls, on Windows; those of the heap polls; the pages the heap polls found.
pub static WW_CALLS: AtomicU64 = AtomicU64::new(0);
pub static WW_HEAP_CALLS: AtomicU64 = AtomicU64::new(0);
pub static WW_HEAP_PAGES: AtomicU64 = AtomicU64::new(0);
/// Chunks read, or armed, by their first check.
#[unsafe(no_mangle)]
pub static g_rsx_ww_demand_pulls: AtomicU64 = AtomicU64::new(0);

/// Adds to a counter only one thread bumps, without the cost of a locked add.
fn count(c: &AtomicU64, n: u64) {
    c.store(c.load(Relaxed).wrapping_add(n), Relaxed);
}

static WW: OnceLock<Option<Watch>> = OnceLock::new();

/// Whether environment switch `k` is set to anything but `0`.
fn set(k: &str) -> bool {
    std::env::var_os(k).is_some_and(|v| !v.is_empty() && v.as_encoded_bytes()[0] != b'0')
}

/// Whether the environment lets the watch run, `default` where it says nothing.
fn wanted(default: bool) -> bool {
    let on = std::env::var_os("RSX_WRITE_WATCH").map_or(default, |_| set("RSX_WRITE_WATCH"));
    on && !set("APH_NO_WRITE_WATCH")
}

/// The watch, started by the first caller once there is guest memory. One before that is told no,
/// and settles nothing.
fn ww() -> Option<&'static Watch> {
    if let Some(settled) = WW.get() {
        return settled.as_ref();
    }
    let base = crate::vm::base();
    if base.is_null() {
        return None;
    }
    WW.get_or_init(|| {
        let linux = cfg!(all(target_os = "linux", not(target_os = "android")));
        wanted(!linux).then(|| Watch::start(base)).flatten()
    })
    .as_ref()
}

/// The watch if it already runs: what other threads ask, so none of them starts it.
fn running() -> Option<&'static Watch> {
    WW.get()?.as_ref()
}

/// Zeroed atomics straight from the allocator, whose untouched pages cost no memory.
///
/// # Safety
/// All-zero bytes are a valid `T`.
#[cfg_attr(target_family = "wasm", allow(dead_code, reason = "no watch there"))]
unsafe fn zeroed<T>(n: usize) -> Box<[T]> {
    // SAFETY: the caller's contract.
    unsafe { Box::new_zeroed_slice(n).assume_init() }
}

/// The units of `1 << shift` bytes that `[off, end)` touches, first and last.
#[cfg_attr(
    any(target_family = "wasm", target_os = "android"),
    allow(dead_code, reason = "not every watch counts in these")
)]
const fn span(off: u64, end: u64, shift: u32) -> (usize, usize) {
    ((off >> shift) as usize, ((end - 1) >> shift) as usize)
}

/// `[host, host + len)` as offsets from `base`, cut at the end of the guest space. `None` when
/// it is empty or starts outside.
#[cfg(all(unix, not(target_family = "wasm")))]
fn guest_range(base: usize, host: *const c_void, len: usize) -> Option<(u64, u64)> {
    let off = (host as u64).wrapping_sub(base as u64);
    (!host.is_null() && len != 0 && off < SPACE)
        .then(|| (off, off.saturating_add(len as u64).min(SPACE)))
}

/// `[host, host + len)` as offsets from `base` when every 256 MB piece it touches is one of
/// [`RANGES`] (a span across two ranges and the gap between them is not watched).
#[cfg_attr(target_family = "wasm", allow(dead_code, reason = "no watch there"))]
fn watched_range(base: usize, host: *const c_void, len: c_uint) -> Option<(u64, u64)> {
    /// [`RANGES`] as a mask of `ea >> 28`.
    const MASK: u32 = 0x1014;
    if host.is_null() || len == 0 {
        return None;
    }
    let off = (host as u64).wrapping_sub(base as u64);
    let end = off.checked_add(u64::from(len))?;
    (end <= SPACE && (off >> 28..=(end - 1) >> 28).all(|r| (MASK >> r) & 1 != 0))
        .then_some((off, end))
}

/// `int rsx_ww_on(void)`: 1 when the watch runs.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_on() -> c_int {
    c_int::from(ww().is_some())
}

/// `void rsx_ww_poll(void)`: once per FIFO pass, after `put` is read. Every page written since
/// the last poll gets a new epoch; the title writes a draw's data before it moves `put`, so that
/// data is stamped before the draw is processed.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_poll() {
    if let Some(w) = ww() {
        w.poll(RANGES.len());
        count(&g_rsx_ww_polls, 1);
    }
}

/// `void rsx_ww_poll_heap(void)`: the same for the title's heap only, at a FIFO semaphore
/// acquire: SPU jobs fill vertex data there after the commands are queued.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_poll_heap() {
    if let Some(w) = ww() {
        w.poll(1);
        count(&g_rsx_ww_heap_polls, 1);
    }
}

/// `unsigned rsx_ww_epoch(void)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_epoch() -> c_uint {
    ww().map_or(0, Watch::epoch)
}

/// `unsigned rsx_ww_page_size(void)`: the watch's granularity.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_page_size() -> c_uint {
    ww().map_or(4096, Watch::page_size)
}

/// `int rsx_ww_watched(const void* host, unsigned len)`: 1 when
/// [`rsx_ww_guest_written_since`]'s answer for all of it is a real one.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_watched(host: *const c_void, len: c_uint) -> c_int {
    c_int::from(ww().is_some_and(|w| w.watched(host, len)))
}

/// `int rsx_ww_written_since(const void* host, unsigned len, unsigned epoch)`: whether any page
/// of it was written after `epoch`, by anyone.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_written_since(host: *const c_void, len: c_uint, epoch: c_uint) -> c_int {
    c_int::from(ww().is_none_or(|w| w.written_since(host, len, epoch)))
}

/// `int rsx_ww_guest_written_since(const void* host, unsigned len, unsigned epoch)`: the same,
/// not counting the engine's own writes (whether the title rewrote a GPU target's memory).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_guest_written_since(host: *const c_void, len: c_uint, e: c_uint) -> c_int {
    c_int::from(ww().is_none_or(|w| w.guest_written_since(host, len, e)))
}

/// `void rsx_ww_self_begin(const void* host, unsigned len)`: before the engine writes guest
/// memory itself (a GPU target read back into it). Such a write is not the title's, and must
/// not mark the other targets on the same pages as rewritten. The walker's thread only.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_self_begin(host: *const c_void, len: c_uint) {
    if let Some(w) = ww() {
        w.self_begin(host, len);
    }
}

/// `void rsx_ww_self_end(const void* host, unsigned len)`: after it, with the same range.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_self_end(host: *const c_void, len: c_uint) {
    if let Some(w) = ww() {
        w.self_end(host, len);
    }
}

/// `void rsx_ww_host_write(const void* host, size_t len)`: records the range as written, as a
/// store would be, with nothing keeping it open afterwards. Any thread. A write the kernel makes
/// (a file read) or a change of protection needs [`rsx_ww_host_write_begin`] and `end`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_host_write(host: *const c_void, len: usize) {
    if let Some(w) = running() {
        w.host_write(host, len);
    }
}

/// `void rsx_ww_host_write_begin(const void* host, size_t len)`: before the kernel writes into
/// guest memory, which a read-only page fails with `EFAULT` instead of faulting, or before
/// something else changes a guest page's protection. The range is opened, recorded as written,
/// and kept open until the matching [`rsx_ww_host_write_end`]. Any thread; brackets may overlap.
/// Nothing on Windows, where the system records every writer.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_host_write_begin(host: *const c_void, len: usize) {
    if let Some(w) = running() {
        w.host_write_begin(host, len);
    }
}

/// `void rsx_ww_host_write_end(const void* host, size_t len)`: after it, with the same range.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_host_write_end(host: *const c_void, len: usize) {
    if let Some(w) = running() {
        w.host_write_end(host, len);
    }
}

/// The walker has just written `len` bytes at `host` for a copy in the command stream: stamped now
/// and not at the next poll, as the draws behind it read them.
pub fn written_now(host: *const u8, len: c_uint) {
    if let Some(w) = ww() {
        w.written_now(host.cast(), len);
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
    f: *mut c_void,
) -> usize {
    unsafe extern "C" {
        fn fread(buf: *mut c_void, size: usize, n: usize, f: *mut c_void) -> usize;
    }
    let len = size.saturating_mul(n);
    rsx_ww_host_write_begin(buf, len);
    // SAFETY: the caller's contract.
    let got = unsafe { fread(buf, size, n, f) };
    rsx_ww_host_write_end(buf, len);
    got
}

/// `unsigned rsx_ww_heap_span_mb(void)`: how much of the title's heap is watched.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_ww_heap_span_mb() -> c_uint {
    ww().map_or(0, Watch::heap_span_mb)
}

/// The PPU fastmem view (`ppu/view.rs`), whose window `[lo, lo + span)` maps the arena's pages again. A
/// store through it would get past a protection set on the arena only, so every change is made
/// in both.
#[cfg(all(unix, not(target_family = "wasm")))]
pub fn set_view(view: *mut u8, lo: u32, span: u64) {
    // Pages closed before the view was known (or under its old window) are open in it: watched
    // no longer, until they are closed again in both.
    if let Some(w) = running() {
        w.open_all();
        fault::VIEW.set(view, lo, span);
        w.open_all();
    } else {
        fault::VIEW.set(view, lo, span);
    }
}

/// The C host's `vm_base`, which a test binary has no other definition of.
#[cfg(test)]
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
static mut vm_base: *mut u8 = std::ptr::null_mut();
/// The C host's bound on guest addresses: the whole space.
#[cfg(test)]
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
static mut ppu_vm_size: u32 = 0;

/// What the geometry thread relies on, with a title that writes and a walker that polls beside it:
/// whoever takes the epoch before it looks at the bytes, and keeps that one, has the bytes as they
/// are for as long as the watch says nothing was written since. `p` is the start of 64 watched
/// pages of `w`. The writer is held only to compare.
#[cfg(all(test, any(unix, windows)))]
fn copies_stay_true(w: &Watch, p: *mut u8) {
    use std::sync::atomic::AtomicBool;
    use std::sync::{Mutex, PoisonError};
    const PAGES: usize = 64;
    let ps = w.page_size() as usize;
    let at = p as usize;
    // One word of each page, the one its number says.
    let word = |i: usize| (at + i * ps + i * 8) as *mut u64;
    let read = |i| {
        // SAFETY: inside the pages, aligned; the writer writes whole words.
        unsafe { AtomicU64::from_ptr(word(i)) }.load(Relaxed)
    };
    let seen = |i: usize, e| w.written_since(word(i).cast(), 8, e);
    let (stop, turn) = (AtomicBool::new(false), Mutex::new(()));
    let hold = || turn.lock().unwrap_or_else(PoisonError::into_inner);
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut n = 1u64;
            while !stop.load(Relaxed) {
                let _held = hold();
                for _ in 0..8 {
                    n = n.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
                    // SAFETY: as in `read`.
                    unsafe { AtomicU64::from_ptr(word((n >> 40) as usize % PAGES)) }
                        .store(n, Relaxed);
                }
            }
        });
        s.spawn(|| {
            while !stop.load(Relaxed) {
                w.poll(1);
                w.poll(3);
            }
        });
        let mut kept = [(0u64, 0u32); PAGES];
        let mut look = |i: usize| {
            let e = w.epoch();
            if seen(i, kept[i].1) {
                kept[i].0 = read(i);
            }
            kept[i].1 = e;
            kept[i]
        };
        let mut wrong = None;
        for round in 0..3_000usize {
            for i in 0..PAGES {
                look((i * 7 + round) % PAGES);
            }
            if round % 10 == 0 {
                let _held = hold();
                // What was written before this poll it finds.
                w.poll(1);
                wrong = (0..PAGES).find(|&i| look(i).0 != read(i));
                if wrong.is_some() {
                    break;
                }
            }
        }
        stop.store(true, Relaxed);
        assert_eq!(wrong, None, "a page's copy is old, and no write was seen");
    });
}

/// What the watches' tests share: guest memory mapped twice, as in the game.
#[cfg(all(test, unix, not(target_family = "wasm")))]
mod testing {
    use super::*;
    use crate::ppu::arena;
    use std::sync::{Mutex, MutexGuard, PoisonError};

    /// What the fastmem view maps of the arena (`ppu/view.rs`), and its window's start.
    pub const VIEW_LEN: u64 = 0xE000_0000;
    pub const VIEW_LO: u32 = 0x1_0000;

    /// An arena and its view.
    pub fn map_twice() -> (*mut u8, *mut u8) {
        let a = arena::reserve(true);
        assert!(!a.is_null());
        let flags = libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE;
        // SAFETY: a fresh reservation, then replaced by the view.
        unsafe {
            let len = VIEW_LEN as usize;
            let v = libc::mmap(std::ptr::null_mut(), len, libc::PROT_NONE, flags, -1, 0);
            assert_ne!(v, libc::MAP_FAILED);
            assert!(arena::map_view(v.cast(), a, VIEW_LEN));
            (a, v.cast())
        }
    }

    /// The process's guest memory (`vm_base`), with the host's watch on it: arena and view.
    /// One test at a time: the polls and checks are the walker thread's.
    pub fn guest() -> (*mut u8, *mut u8, MutexGuard<'static, ()>) {
        static TURN: Mutex<()> = Mutex::new(());
        let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        static MAPPED: OnceLock<(usize, usize)> = OnceLock::new();
        let (a, v) = *MAPPED.get_or_init(|| {
            let (a, v) = map_twice();
            // SAFETY: set before anything reads it, by the one thread in here.
            unsafe { vm_base = a };
            set_view(v, VIEW_LO, VIEW_LEN - u64::from(VIEW_LO));
            assert!(WW.get_or_init(|| Watch::start(a)).is_some());
            (a as usize, v as usize)
        });
        assert_eq!(rsx_ww_on(), 1);
        (a as *mut u8, v as *mut u8, turn)
    }

    /// A store (faulting, and let through by the handler, if the page is closed).
    pub fn put(p: *mut u8, v: u8) {
        // SAFETY: callers pass addresses inside an arena or view.
        unsafe { p.write_volatile(v) };
    }

    /// The kernel reading "abcd" from a pipe into `p`: the bytes it read (-1 on `EFAULT`).
    pub fn kernel_read(p: *mut u8) -> isize {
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

    /// Memory the title frees and allocates again while a texture in it is cached: `vm_commit`
    /// opens the arena, and the view must be open with it. It stayed closed, with the watch no
    /// longer knowing the page, and the title's next write there was a crash (every Android
    /// build with the second mapping, until 2026-12-26).
    #[test]
    fn memory_used_again_is_writable_in_both_mappings() {
        let (a, v, _turn) = guest();
        for ea in (0x4800_0000_u32..0x4804_0000).step_by(0x4000) {
            let (p, q) = (a.wrapping_add(ea as usize), v.wrapping_add(ea as usize));
            put(q, 1);
            assert_eq!(rsx_ww_written_since(p.cast(), 0x4000, 0), 1);
            let e = rsx_ww_epoch();
            assert_eq!(rsx_ww_written_since(p.cast(), 0x4000, e), 0, "closed");
            assert_eq!(crate::vm::vm_commit(ea, 0x4000), 0);
            // Neither store faults: the kernel, which would fail and not fault, can write both.
            assert_eq!(kernel_read(q), 4, "the view is still closed");
            assert_eq!(kernel_read(p), 4);
            put(q, 2);
            rsx_ww_poll();
            assert_eq!(rsx_ww_written_since(p.cast(), 0x4000, e), 1);
        }
    }

    #[test]
    fn copies_by_the_epoch_before_them_stay_true() {
        let (a, _, _turn) = guest();
        copies_stay_true(ww().expect("it runs"), a.wrapping_add(0x2A00_0000));
    }

    /// The same with writes, checks and commits on three threads: nothing crashes, and the last
    /// write is always seen.
    #[test]
    fn commits_race_writes_and_checks() {
        use std::sync::atomic::AtomicBool;
        const EA: usize = 0x4900_0000;
        let (a, v, _turn) = guest();
        let (p, q) = (a.wrapping_add(EA) as usize, v.wrapping_add(EA) as usize);
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut n = 0u8;
                while !stop.load(Relaxed) {
                    n = n.wrapping_add(1);
                    put((q + 64) as *mut u8, n);
                    put((p + 0x4040) as *mut u8, n);
                }
            });
            s.spawn(|| {
                while !stop.load(Relaxed) {
                    assert_eq!(crate::vm::vm_commit(EA as u32, 0x8000), 0);
                }
            });
            for _ in 0..20_000 {
                rsx_ww_poll();
                rsx_ww_written_since(p as *const c_void, 0x8000, rsx_ww_epoch());
            }
            stop.store(true, Relaxed);
        });
        rsx_ww_poll();
        rsx_ww_written_since(p as *const c_void, 0x8000, 0);
        let e = rsx_ww_epoch();
        put(q as *mut u8, 1);
        rsx_ww_poll();
        assert_eq!(rsx_ww_written_since(p as *const c_void, 0x8000, e), 1);
    }
}
