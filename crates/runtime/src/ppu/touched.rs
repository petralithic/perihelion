//! Which guest pages hold anything, and clearing a block without backing the ones that don't.
//!
//! The arena is backed on first touch, so a page nothing has touched already reads as zero.
//! Writing zeros into it, or on a shared arena only reading it, makes the OS back it: a title
//! that allocates its whole pool up front and uses part of it kept all of it in the footprint.
//!
//! Who knows which pages were touched:
//!
//! - macOS: `mincore`, which reports swapped-out pages too.
//! - Linux and Android, ordinary memory: `/proc/self/pagemap` (bit 63 present, bit 62 swapped).
//! - Linux and Android, the shared arena PPU fastmem maps twice ([`super::arena`]): only its
//!   memfd. The page tables say nothing of a page written through the other mapping, or of one
//!   swapped out to zram. The file's data extents hold every page written, swapped ones too.
//! - Windows: nobody; the whole block is cleared.

#[cfg(all(unix, not(target_family = "wasm")))]
use super::arena;
use std::ffi::c_void;

/// Clears `size` bytes at `p`, leaving the pages that were never touched untouched.
///
/// # Safety
/// `p..p + size` is the caller's, writable, and no other thread's to use.
pub unsafe fn zero_block(p: *mut u8, size: usize) {
    // SAFETY: the caller's block; every range below is inside it.
    let clear = |lo: usize, hi: usize| unsafe {
        std::ptr::write_bytes(p.with_addr(lo), 0, hi - lo);
    };
    let (lo, hi) = (p.addr(), p.addr() + size);
    let pg = page();
    let (a, b) = (lo.next_multiple_of(pg), hi & !(pg - 1));
    if b <= a {
        return clear(lo, hi);
    }
    // Partial pages at either end.
    clear(lo, a);
    clear(b, hi);
    if shared_runs(a, b, &clear) {
        return;
    }
    if let Some(rest) = own_runs(a, b, pg, &clear) {
        clear(rest, b);
    }
}

/// Runs `f` over each written stretch of `[a, b)`, when it is in the shared arena.
#[cfg(all(unix, not(target_family = "wasm")))]
fn shared_runs(a: usize, b: usize, f: &dyn Fn(usize, usize)) -> bool {
    let base = arena::shared_base();
    base != 0
        && a >= base
        && b - base <= arena::SPAN as usize
        && arena::data_runs((a - base) as u64, (b - base) as u64, &mut |s, e| {
            f(base + s as usize, base + e as usize);
        })
}

#[cfg(not(all(unix, not(target_family = "wasm"))))]
fn shared_runs(_: usize, _: usize, _: &dyn Fn(usize, usize)) -> bool {
    false
}

fn page() -> usize {
    #[cfg(unix)]
    {
        // SAFETY: no preconditions.
        usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(4096)
    }
    #[cfg(not(unix))]
    4096
}

/// Runs `f` over each stretch of touched pages of ordinary memory in `[a, b)`; where it could
/// not tell any more, the rest starts at the address it returns.
fn own_runs(a: usize, b: usize, pg: usize, f: &dyn Fn(usize, usize)) -> Option<usize> {
    const RUN: usize = 512;
    let mut touched = [false; RUN];
    let mut x = a;
    while x < b {
        let n = ((b - x) / pg).min(RUN);
        if !ask(x, pg, &mut touched[..n]) {
            return Some(x);
        }
        let mut i = 0;
        for run in touched[..n].chunk_by(|p, q| p == q) {
            if run[0] {
                f(x + i * pg, x + (i + run.len()) * pg);
            }
            i += run.len();
        }
        x += n * pg;
    }
    None
}

/// Whether each page from `x` on was touched; false when the system can't say.
#[cfg(target_vendor = "apple")]
fn ask(x: usize, pg: usize, touched: &mut [bool]) -> bool {
    /// `MINCORE_PAGED_OUT` (sys/mman.h): swapped out.
    const PAGED_OUT: i32 = 0x20;
    let mut v = [0 as libc::c_char; 512];
    // SAFETY: a query of mapped pages into as many entries.
    if unsafe { libc::mincore(x as *mut c_void, touched.len() * pg, v.as_mut_ptr()) } != 0 {
        return false;
    }
    for (t, v) in touched.iter_mut().zip(v) {
        *t = i32::from(v) & (libc::MINCORE_INCORE | PAGED_OUT) != 0;
    }
    true
}

/// The flags need no privilege; only the frame numbers do. Without the file (an old kernel, a
/// sandbox) nothing is known.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn ask(x: usize, pg: usize, touched: &mut [bool]) -> bool {
    use std::os::unix::fs::FileExt;
    use std::sync::OnceLock;
    static MAP: OnceLock<Option<std::fs::File>> = OnceLock::new();
    let Some(map) = MAP.get_or_init(|| std::fs::File::open("/proc/self/pagemap").ok()) else {
        return false;
    };
    let mut e = [0u8; 512 * 8];
    let want = &mut e[..touched.len() * 8];
    if map.read_exact_at(want, (x / pg * 8) as u64).is_err() {
        return false;
    }
    for (t, e) in touched.iter_mut().zip(want.as_chunks::<8>().0) {
        *t = u64::from_ne_bytes(*e) >> 62 != 0;
    }
    true
}

#[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
fn ask(_: usize, _: usize, _: &mut [bool]) -> bool {
    false
}

/// `void vm_zero_block(void* p, size_t size)` (`runtime/syscalls/sys_memory.c`): [`zero_block`].
///
/// # Safety
/// As [`zero_block`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vm_zero_block(p: *mut c_void, size: usize) {
    // SAFETY: the caller's.
    unsafe { zero_block(p.cast(), size) };
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn map(len: usize) -> *mut u8 {
        // SAFETY: a fresh anonymous mapping.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert_ne!(p, libc::MAP_FAILED);
        p.cast()
    }

    #[test]
    fn a_used_block_reads_as_zero_and_an_unused_one_stays_untouched() {
        let pg = page();
        let p = map(64 * pg);
        // SAFETY: inside the mapping.
        unsafe {
            for at in [3, pg - 1, 5 * pg, 6 * pg + 7, 63 * pg, 64 * pg - 4] {
                p.add(at).write(0xEE);
            }
            zero_block(p.add(3), 64 * pg - 6);
            assert!((0..64 * pg).all(|i| i >= 64 * pg - 3 || p.add(i).read_volatile() == 0));
            libc::munmap(p.cast(), 64 * pg);
            let q = map(64 * pg);
            zero_block(q, 64 * pg);
            let mut t = [true; 64];
            if ask(q.addr(), pg, &mut t) {
                assert_eq!(t, [false; 64]);
            }
            libc::munmap(q.cast(), 64 * pg);
        }
    }

    #[test]
    fn runs_stop_where_the_system_cannot_say() {
        // Unmapped: mincore refuses it; pagemap says never touched.
        let pg = page();
        let p = map(pg);
        // SAFETY: the mapping above.
        unsafe { libc::munmap(p.cast(), pg) };
        let rest = own_runs(p.addr(), p.addr() + pg, pg, &|_, _| panic!("nothing there"));
        assert!(rest.is_none_or(|r| r == p.addr()));
    }
}
