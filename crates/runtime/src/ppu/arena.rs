//! The 4 GiB guest arena on POSIX hosts, and the second view of it that PPU fastmem reads and
//! writes through ([`super::fastmem`]).
//!
//! The arena is 4 GiB aligned to 4 GiB (every host-pointer-to-guest-address truncation rests
//! on that), readable and writable, and backed lazily: only the pages the title touches cost
//! anything. Darwin maps a second view of ordinary private memory with `mach_vm_remap`.
//! Linux can only map pages twice when they are shared, so a `shared` arena there is a
//! `memfd` mapped `MAP_SHARED`, and the view maps the same file again.

use std::ffi::c_int;
use std::ptr;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::sync::atomic::AtomicI32;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

/// The arena's size and alignment.
pub const SPAN: u64 = 0x1_0000_0000;

/// The arena's memfd, or -1 (Linux shared arenas only).
#[cfg(any(target_os = "linux", target_os = "android"))]
static FD: AtomicI32 = AtomicI32::new(-1);

/// The shared arena's address, 0 without one.
static SHARED: AtomicUsize = AtomicUsize::new(0);

/// The second view once [`map_view`] made it, or null.
static VIEW: AtomicPtr<u8> = AtomicPtr::new(ptr::null_mut());

/// The second view's base, or null before [`map_view`]. A host that write-protects guest
/// pages protects the same offsets here, or stores through the view get past it.
pub fn view_base() -> *mut u8 {
    VIEW.load(std::sync::atomic::Ordering::Acquire)
}

/// The shared arena's host address (Linux and Android, [`reserve`]), 0 where the arena is
/// ordinary memory.
pub fn shared_base() -> usize {
    SHARED.load(Ordering::Acquire)
}

/// Runs `f` over each stretch of `[lo, hi)` (guest addresses) of the shared arena that was ever
/// written, through either mapping, in memory or swapped out: the memfd's data extents. Only
/// reading a page outside them would make the OS back it. False, and nothing run, without a
/// shared arena; where the file can't say, all of it runs.
pub fn data_runs(lo: u64, hi: u64, f: &mut dyn FnMut(u64, u64)) -> bool {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    if shared_base() != 0 {
        let fd = FD.load(Ordering::Acquire);
        // SAFETY: a query of this module's descriptor. Nothing uses its position, and each
        // answer comes from the call's own offset, so threads don't disturb each other.
        let seek = |from: u64, whence| unsafe { libc::lseek64(fd, from as libc::off64_t, whence) };
        let mut x = lo;
        while x < hi {
            let s = seek(x, libc::SEEK_DATA);
            if s < 0 {
                // ENXIO: no data from here to the end.
                if std::io::Error::last_os_error().raw_os_error() != Some(libc::ENXIO) {
                    f(x, hi);
                }
                break;
            }
            let s = (s as u64).max(x);
            if s >= hi {
                break;
            }
            let e = seek(s, libc::SEEK_HOLE);
            let e = if e > 0 {
                (e as u64).clamp(s + 1, hi)
            } else {
                hi
            };
            f(s, e);
            x = e;
        }
        return true;
    }
    let _ = (lo, hi, f);
    false
}

/// Reserves the arena; null on failure. `shared` asks for one a second view can map on Linux
/// (Darwin needs nothing for that and ignores it).
pub fn reserve(shared: bool) -> *mut u8 {
    let span = SPAN as usize;
    // Reserve 8 GiB inaccessible, then open up only the aligned 4 GiB: a writable 8 GiB
    // request is refused outright by heuristic overcommit on phones with less RAM than that.
    // SAFETY: a fresh anonymous mapping; the parts outside the aligned window are unmapped.
    unsafe {
        let p = libc::mmap(
            ptr::null_mut(),
            span * 2,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE,
            -1,
            0,
        );
        if p == libc::MAP_FAILED {
            return ptr::null_mut();
        }
        let lo = p as usize;
        let a = lo.next_multiple_of(span);
        if a > lo {
            libc::munmap(p, a - lo);
        }
        if lo + span * 2 > a + span {
            libc::munmap((a + span) as *mut _, lo + span * 2 - (a + span));
        }
        let ok = if shared && cfg!(any(target_os = "linux", target_os = "android")) {
            map_shared(a as *mut u8)
        } else {
            libc::mprotect(a as *mut _, span, libc::PROT_READ | libc::PROT_WRITE) == 0
        };
        if !ok {
            libc::munmap(a as *mut _, span);
            return ptr::null_mut();
        }
        a as *mut u8
    }
}

/// Replaces the reserved window at `a` with a memfd mapped shared.
#[cfg(any(target_os = "linux", target_os = "android"))]
unsafe fn map_shared(a: *mut u8) -> bool {
    // The raw syscall: bionic's memfd_create wrapper is API 30, the app's floor is lower.
    // SAFETY: plain syscalls on a descriptor this function owns; `a` is the caller's window.
    unsafe {
        let fd =
            libc::syscall(libc::SYS_memfd_create, c"guest".as_ptr(), libc::MFD_CLOEXEC) as c_int;
        if fd < 0 {
            return false;
        }
        if libc::ftruncate(fd, SPAN as libc::off_t) != 0 {
            libc::close(fd);
            return false;
        }
        let p = libc::mmap(
            a.cast(),
            SPAN as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_FIXED,
            fd,
            0,
        );
        if p != a.cast() {
            libc::close(fd);
            return false;
        }
        FD.store(fd, Ordering::Release);
        SHARED.store(a.addr(), Ordering::Release);
        true
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
unsafe fn map_shared(_a: *mut u8) -> bool {
    false
}

/// Maps `[base, base + len)` of the arena again at `view`, over whatever is mapped there,
/// readable and writable, sharing its pages.
///
/// # Safety
///
/// `view..view + len` must be a reservation the caller owns and `base` the arena
/// ([`reserve`], shared on Linux).
pub unsafe fn map_view(view: *mut u8, base: *const u8, len: u64) -> bool {
    #[cfg(target_vendor = "apple")]
    {
        unsafe extern "C" {
            fn mach_vm_remap(
                target_task: libc::mach_port_t,
                target_address: *mut u64,
                size: u64,
                mask: u64,
                flags: c_int,
                src_task: libc::mach_port_t,
                src_address: u64,
                copy: c_int,
                cur_protection: *mut c_int,
                max_protection: *mut c_int,
                inheritance: u32,
            ) -> c_int;
        }
        const VM_FLAGS_FIXED: c_int = 0;
        const VM_FLAGS_OVERWRITE: c_int = 0x4000;
        const VM_INHERIT_NONE: u32 = 2;
        let mut v = view as u64;
        let (mut cur, mut max) = (0, 0);
        // SAFETY: the caller's contract; the view is replaced in place (FIXED | OVERWRITE).
        let kr = unsafe {
            #[allow(deprecated)]
            let task = libc::mach_task_self();
            mach_vm_remap(
                task,
                &mut v,
                len,
                0,
                VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
                task,
                base as u64,
                0,
                &mut cur,
                &mut max,
                VM_INHERIT_NONE,
            )
        };
        let ok = kr == 0 && v == view as u64;
        if ok {
            VIEW.store(view, std::sync::atomic::Ordering::Release);
        }
        ok
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let fd = FD.load(Ordering::Acquire);
        if fd < 0 || base.is_null() {
            return false;
        }
        // The memfd's offsets are guest addresses: the arena maps it from 0.
        let _ = base;
        // SAFETY: the caller's contract; MAP_FIXED replaces the reservation.
        let p = unsafe {
            libc::mmap(
                view.cast(),
                len as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_FIXED,
                fd,
                0,
            )
        };
        let ok = p == view.cast();
        if ok {
            VIEW.store(view, std::sync::atomic::Ordering::Release);
        }
        ok
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_view_sees_the_arena() {
        let shared = cfg!(any(target_os = "linux", target_os = "android"));
        let a = reserve(shared);
        assert!(!a.is_null());
        assert_eq!(a as u64 % SPAN, 0);
        let len = 0x10_0000u64;
        // SAFETY: a fresh reservation for the view; both mappings are this test's.
        unsafe {
            let v = libc::mmap(
                ptr::null_mut(),
                len as usize,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE,
                -1,
                0,
            )
            .cast::<u8>();
            assert!(map_view(v, a, len));
            a.add(0x1234).write(0x5A);
            assert_eq!(v.add(0x1234).read_volatile(), 0x5A);
            v.add(0x8000).write_volatile(0xA5);
            assert_eq!(a.add(0x8000).read_volatile(), 0xA5);
            // Written through the view alone: found, cleared, and its neighbours not backed.
            v.add(0x4_0000).write_volatile(0xA5);
            let runs = |lo, hi| {
                let mut r = Vec::new();
                data_runs(lo, hi, &mut |s, e| r.push((s, e))).then_some(r)
            };
            if let Some(r) = runs(0x4_0000, 0x8_0000) {
                assert!(shared);
                assert_eq!((r.len(), r[0].0), (1, 0x4_0000));
                assert!(r[0].1 < 0x8_0000);
            }
            crate::ppu::touched::zero_block(a.add(0x4_0000), 0x4_0000);
            assert_eq!(v.add(0x4_0000).read_volatile(), 0);
            assert!(runs(0x5_0000, 0x8_0000).is_none_or(|r| r.is_empty()));
            libc::munmap(v.cast(), len as usize);
            libc::munmap(a.cast(), SPAN as usize);
        }
    }
}
