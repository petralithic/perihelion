//! What is mapped at an address of this process, and opening pages reserved without access.

use std::ops::Range;

/// What the pages of a mapping allow.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Access {
    pub read: bool,
    pub write: bool,
    pub exec: bool,
}

impl Access {
    /// Whether anything is allowed: a page reserved but not opened allows nothing.
    #[must_use]
    pub const fn any(self) -> bool {
        self.read || self.write || self.exec
    }
}

/// The mapping at an address.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Region {
    /// Pages around the address that share one access.
    Mapped(Range<usize>, Access),
    /// Nothing is mapped at it; the next mapping starts at `until`, if there is one above.
    Free { until: Option<usize> },
}

/// The mapping at `addr`. The answer is as old as the call: another thread may change it.
#[cfg(target_vendor = "apple")]
#[must_use]
pub fn query(addr: usize) -> Region {
    const VM_REGION_BASIC_INFO_64: i32 = 9;
    /// `struct vm_region_basic_info_64` in 32-bit words; the first is the protection.
    const WORDS: usize = 9;
    const READ: i32 = 1;
    const WRITE: i32 = 2;
    const EXEC: i32 = 4;
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn mach_vm_region(
            task: u32,
            address: *mut u64,
            size: *mut u64,
            flavor: i32,
            info: *mut i32,
            info_words: *mut u32,
            object_name: *mut u32,
        ) -> i32;
    }
    let (mut at, mut size, mut name) = (addr as u64, 0u64, 0u32);
    let mut info = [0i32; WORDS];
    let mut words = info.len() as u32;
    // SAFETY: every pointer is to a local; `info` has the `words` words the flavor writes.
    let rc = unsafe {
        mach_vm_region(
            mach_task_self_,
            &raw mut at,
            &raw mut size,
            VM_REGION_BASIC_INFO_64,
            info.as_mut_ptr(),
            &raw mut words,
            &raw mut name,
        )
    };
    let at = at as usize;
    if rc != 0 {
        return Region::Free { until: None };
    }
    // It searches upwards, so one call also finds the end of a gap.
    if at > addr {
        return Region::Free { until: Some(at) };
    }
    let access = Access {
        read: info[0] & READ != 0,
        write: info[0] & WRITE != 0,
        exec: info[0] & EXEC != 0,
    };
    Region::Mapped(at..at + size as usize, access)
}

/// The mapping at `addr`. The answer is as old as the call: another thread may change it.
///
/// It reads `/proc/self/maps` up to the address, so it is not for hot loops.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[must_use]
pub fn query(addr: usize) -> Region {
    use std::io::BufRead;
    let Ok(maps) = std::fs::File::open("/proc/self/maps") else {
        return Region::Free { until: None };
    };
    let mut maps = std::io::BufReader::new(maps);
    let mut line = Vec::with_capacity(256);
    while maps.read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
        if let Some((range, access)) = parse_line(&line) {
            if range.contains(&addr) {
                return Region::Mapped(range, access);
            }
            if range.start > addr {
                return Region::Free {
                    until: Some(range.start),
                };
            }
        }
        line.clear();
    }
    Region::Free { until: None }
}

/// The mapping at `addr`: the whole linear memory, open to all.
#[cfg(target_family = "wasm")]
#[must_use]
pub const fn query(_addr: usize) -> Region {
    let access = Access {
        read: true,
        write: true,
        exec: false,
    };
    Region::Mapped(0..usize::MAX, access)
}

/// The addresses and access of a line of `/proc/self/maps`: `start-end rwxp ...`, in hex.
#[cfg(any(target_os = "linux", target_os = "android", test))]
fn parse_line(line: &[u8]) -> Option<(Range<usize>, Access)> {
    // A path may hold any bytes: only the first two fields are text.
    let mut fields = line.split(|&b| b == b' ');
    let (range, perms) = (fields.next()?, fields.next()?);
    let (start, end) = std::str::from_utf8(range).ok()?.split_once('-')?;
    let address = |s| usize::from_str_radix(s, 16).ok();
    let access = Access {
        read: perms.first() == Some(&b'r'),
        write: perms.get(1) == Some(&b'w'),
        exec: perms.get(2) == Some(&b'x'),
    };
    Some((address(start)?..address(end)?, access))
}

#[cfg(target_family = "wasm")]
/// Nothing to open.
///
/// # Safety
///
/// None.
pub const unsafe fn commit(_addr: usize, len: usize) -> bool {
    len != 0
}

/// Makes the pages that hold `addr..addr + len` readable and writable. False if the host refuses
/// or the range is empty.
///
/// # Safety
///
/// The pages belong to the caller, who may let the whole process read and write them.
#[cfg(not(target_family = "wasm"))]
#[must_use]
pub unsafe fn commit(addr: usize, len: usize) -> bool {
    // SAFETY: sysconf reads a constant.
    let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(4096);
    let start = addr & !(page - 1);
    let Some(end) = addr
        .checked_add(len)
        .and_then(|end| end.checked_next_multiple_of(page))
    else {
        return false;
    };
    // SAFETY: the caller's contract.
    len != 0
        && unsafe {
            libc::mprotect(
                start as *mut libc::c_void,
                end - start,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        } == 0
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    /// A reservation of 64 pages of 64 KiB, unmapped at the end.
    struct Reserved(usize);
    const PAGE: usize = 0x1_0000;

    impl Reserved {
        fn new() -> Self {
            // SAFETY: a new private mapping.
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    64 * PAGE,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            assert_ne!(p, libc::MAP_FAILED);
            Self(p as usize)
        }
    }
    impl Drop for Reserved {
        fn drop(&mut self) {
            // SAFETY: the mapping this made.
            unsafe { libc::munmap(self.0 as *mut libc::c_void, 64 * PAGE) };
        }
    }

    #[test]
    fn a_reserved_page_opens_and_its_neighbours_stay_shut() {
        let r = Reserved::new();
        let p = r.0 + 8 * PAGE;
        let Region::Mapped(range, access) = query(p) else {
            panic!("the reservation is mapped")
        };
        assert!(range.contains(&p) && !access.any());

        // SAFETY: pages of the test's own reservation.
        assert!(unsafe { commit(p + 100, PAGE - 100) });
        // SAFETY: just opened.
        unsafe { (p as *mut u32).write_volatile(7) };
        let Region::Mapped(range, access) = query(p + 4) else {
            panic!("still mapped")
        };
        assert_eq!(range, p..p + PAGE);
        assert_eq!(
            access,
            Access {
                read: true,
                write: true,
                exec: false
            }
        );
        for shut in [p - 1, p + PAGE] {
            assert!(matches!(query(shut), Region::Mapped(_, a) if !a.any()));
        }
        // SAFETY: nothing is asked for.
        assert!(!unsafe { commit(p, 0) });
        // SAFETY: a range that wraps is refused before any change.
        assert!(!unsafe { commit(usize::MAX - 10, 100) });
    }

    #[test]
    fn code_is_executable_and_page_zero_is_free() {
        let code = code_is_executable_and_page_zero_is_free as fn() as usize;
        assert!(matches!(query(code), Region::Mapped(r, a) if r.contains(&code) && a.exec));
        #[cfg(not(target_vendor = "apple"))]
        assert!(matches!(query(0), Region::Free { until: Some(_) }));
        // The kernel's half of the address space.
        assert_eq!(query(usize::MAX - 0xFFFF), Region::Free { until: None });
    }

    #[test]
    fn maps_lines() {
        let line = b"7f00a000-7f00c000 r-xp 00000000 08:01 42   /tmp/a \xff b\n";
        let (range, a) = parse_line(line).expect("a mapping");
        assert_eq!(range, 0x7f00_a000..0x7f00_c000);
        assert!(a.read && !a.write && a.exec);
        assert_eq!(parse_line(b""), None);
        assert_eq!(parse_line(b"nonsense here\n"), None);
    }
}
