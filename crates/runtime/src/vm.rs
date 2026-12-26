//! Guest memory management: committing and protecting ranges of the 4 GB guest space, the PPU
//! thread stack allocator and the SPU local-store windows (`ps3recomp/runtime/memory/vm.h`,
//! whose functions these were; the header keeps the map's constants and the one-line address
//! translations, which stay inline for the lifted code).
//!
//! The port maps the space itself (`vm_base`, 4 GB aligned, before any guest code runs); these
//! only change what is committed and how it is protected inside it:
//!
//! - **POSIX** (macOS, Linux, Android): `mprotect` over the host pages covering a range. The host
//!   page is 16 KB on Apple Silicon and some Android kernels, so ranges are widened to it while
//!   the guest-visible layout stays 4 KB granular. A protection change is bracketed for the RSX
//!   write watch, which keeps pages it tracks read-only.
//! - **Windows**: `VirtualAlloc(MEM_COMMIT)` and `VirtualProtect`.
//! - **WebAssembly**: the guest space is the module's linear memory itself (`vm_base` is 0), all
//!   of it there from the start and with no page protection, so commits and protection changes
//!   succeed without doing anything and guard pages are not enforced.

use std::ffi::c_int;

/// `CELL_OK`.
const CELL_OK: i32 = 0;
/// `CELL_EINVAL` (the bit pattern of the unsigned constant in `error_codes.h`).
const CELL_EINVAL: i32 = 0x8001_0002_u32.cast_signed();
/// `CELL_ENOMEM`.
const CELL_ENOMEM: i32 = 0x8001_0004_u32.cast_signed();
/// `CELL_EFAULT`.
const CELL_EFAULT: i32 = 0x8001_000D_u32.cast_signed();

/// The guest page size (`VM_PAGE_SIZE`).
pub const PAGE_SIZE: u32 = 0x1000;
/// Main memory (`VM_MAIN_MEM_BASE`, `VM_MAIN_MEM_SIZE`).
pub const MAIN_MEM_BASE: u32 = 0x0001_0000;
pub const MAIN_MEM_SIZE: u32 = 0x1000_0000;
/// RSX-mapped memory (`VM_RSX_BASE`, `VM_RSX_SIZE`).
pub const RSX_BASE: u32 = 0x1000_0000;
pub const RSX_SIZE: u32 = 0x1000_0000;
/// Raw SPU local-store windows (`VM_SPU_BASE`, `VM_SPU_WINDOW_SIZE`), 8 of them.
pub const SPU_BASE: u32 = 0x3000_0000;
pub const SPU_WINDOW_SIZE: u32 = 0x0004_0000;
const SPU_WINDOWS: u32 = 8;
/// The stack region (`VM_STACK_BASE`, `VM_STACK_REGION`).
pub const STACK_BASE: u32 = 0xD000_0000;
pub const STACK_REGION: u32 = 0x1000_0000;
/// The top of the stack region, kept for the per-host-thread callback stacks
/// (`VM_CB_STACK_REGION`); PPU thread stacks stop below it.
pub const CB_STACK_REGION: u32 = 0x0100_0000;
pub const CB_STACK_BASE: u32 = STACK_BASE + STACK_REGION - CB_STACK_REGION;

unsafe extern "C" {
    /// The guest space's host address (`host = vm_base + guest`), written once by the port
    /// before guest code runs.
    static vm_base: *mut u8;
    /// The loader's bounds for guest accesses; nonzero once a port maps a partial space.
    static ppu_vm_size: u32;
}

/// `vm_base` as it is now.
pub(crate) fn base() -> *mut u8 {
    // SAFETY: a plain read of a pointer-sized global the port sets before any caller runs;
    // volatile so a test that maps its own space is seen.
    unsafe { std::ptr::read_volatile(&raw const vm_base) }
}

/// `ppu_vm_size` as it is now: the loader's bound on guest addresses, 0 for the whole space.
#[cfg_attr(
    test,
    allow(dead_code, reason = "the file layer's test host has its own")
)]
pub(crate) fn size() -> u32 {
    // SAFETY: as in `base`.
    unsafe { std::ptr::read_volatile(&raw const ppu_vm_size) }
}

/// Whether guest memory is mapped (`VM_READY`): under native-address mapping `vm_base` is
/// deliberately 0, so the size says it.
fn ready() -> bool {
    // SAFETY: as in `base`.
    !base().is_null() || unsafe { std::ptr::read_volatile(&raw const ppu_vm_size) } != 0
}

/// Whether `[addr, addr + size)` stays inside the 4 GB guest space. A range past it would
/// reach host memory beyond the guest reservation.
const fn in_guest_space(addr: u32, size: u32) -> bool {
    addr as u64 + size as u64 <= 1 << 32
}

/// `size` rounded up to whole guest pages, saturating at the last page of the 4 GB space.
const fn whole_guest_pages(size: u32) -> u32 {
    match size.checked_next_multiple_of(PAGE_SIZE) {
        Some(s) => s,
        None => !(PAGE_SIZE - 1),
    }
}

const fn align_up(value: u64, align: u64) -> u64 {
    (value + align - 1) & !(align - 1)
}

/// The host's page size, what protection changes are made in: 4 KB on Windows and in
/// WebAssembly (which has no protection), the kernel's elsewhere. `vm.h`'s inline
/// `vm_host_page_size` asks the same.
#[cfg(all(unix, not(target_family = "wasm")))]
pub(crate) fn host_page_size() -> u32 {
    use std::sync::OnceLock;
    static PAGE: OnceLock<u32> = OnceLock::new();
    *PAGE.get_or_init(|| {
        // SAFETY: sysconf has no preconditions.
        let v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        u32::try_from(v)
            .ok()
            .filter(|&p| p > 0)
            .unwrap_or(PAGE_SIZE)
    })
}

#[cfg(any(windows, target_family = "wasm"))]
pub(crate) const fn host_page_size() -> u32 {
    PAGE_SIZE
}

/// What a range may be used for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Access {
    read: bool,
    write: bool,
    exec: bool,
}

#[cfg(all(unix, not(target_family = "wasm")))]
const READ_WRITE: Access = Access {
    read: true,
    write: true,
    exec: false,
};

#[cfg(all(unix, not(target_family = "wasm")))]
/// The host pages covering guest `[addr, addr + size)`: (offset from `vm_base`, length).
fn host_span(addr: u32, size: u32) -> (usize, usize) {
    let page = u64::from(host_page_size());
    let start = u64::from(addr) & !(page - 1);
    let end = align_up(u64::from(addr) + u64::from(size), page);
    // Both fit: the guest space is 4 GB and this runs on 64-bit hosts or in wasm32's 4 GB.
    (
        usize::try_from(start).unwrap_or(usize::MAX),
        usize::try_from(end - start).unwrap_or(usize::MAX),
    )
}

/// Applies `access` to the host pages covering the guest range. False when the host refuses.
#[cfg(all(unix, not(target_family = "wasm")))]
fn set_access(addr: u32, size: u32, access: Access) -> bool {
    let mut prot = libc::PROT_NONE;
    if access.read {
        prot |= libc::PROT_READ;
    }
    if access.write {
        prot |= libc::PROT_WRITE;
    }
    if access.exec {
        prot |= libc::PROT_EXEC;
    }
    let (offset, len) = host_span(addr, size);
    let host = base().wrapping_add(offset);
    let bracket = WatchBracket::new(base().wrapping_add(addr as usize), size as usize, host, len);
    // SAFETY: `host..host + len` lies inside the 4 GB guest reservation (the span of a 32-bit
    // range widened to whole pages, and the reservation is 4 GB aligned), so this changes the
    // protection of guest pages only.
    let rc = unsafe { libc::mprotect(host.cast(), len, prot) };
    bracket.done();
    rc == 0
}

/// Commits the guest range read-write. False when the host refuses.
#[cfg(all(unix, not(target_family = "wasm")))]
fn commit(addr: u32, size: u32) -> bool {
    set_access(addr, size, READ_WRITE)
}

/// Tells the RSX write watch about a protection change it did not make, so a page it keeps
/// read-only to see the guest's writes is not opened (or closed) behind its back.
#[cfg(all(unix, not(target_family = "wasm")))]
struct WatchBracket {
    #[cfg_attr(target_os = "android", allow(dead_code))]
    guest: (*const u8, usize),
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    host: (*const u8, usize),
}

#[cfg(all(unix, not(target_family = "wasm")))]
impl WatchBracket {
    fn new(guest: *const u8, guest_len: usize, host: *const u8, host_len: usize) -> Self {
        let b = Self {
            guest: (guest, guest_len),
            host: (host, host_len),
        };
        // Desktop POSIX: perihelion's own watch (rsx::writewatch). The range is held open from
        // here to the end, so the watch cannot re-arm a page between the change and its end.
        #[cfg(not(target_os = "android"))]
        crate::rsx::writewatch::rsx_ww_host_write_begin(b.guest.0.cast(), b.guest.1);
        // Android: the C watch the Android runtime carries (`rsx_writewatch.c`), over whole
        // host pages, held open the same way. That opens a watched page in both of its mappings:
        // the change this brackets reaches the arena only, and a page left read-only in the PPU's
        // fastmem view, with the watch no longer knowing it, crashed the game at its next write
        // (memory freed and allocated again while a texture there was cached).
        #[cfg(target_os = "android")]
        // SAFETY: the Android watch accepts any range and only records it.
        unsafe {
            rsx_ww_host_write_begin(b.host.0.cast(), b.host.1);
        }
        b
    }

    fn done(self) {
        #[cfg(not(target_os = "android"))]
        crate::rsx::writewatch::rsx_ww_host_write_end(self.guest.0.cast(), self.guest.1);
        #[cfg(target_os = "android")]
        // SAFETY: as in `new`.
        unsafe {
            rsx_ww_host_write_end(self.host.0.cast(), self.host.1);
        }
    }
}

#[cfg(target_os = "android")]
unsafe extern "C" {
    fn rsx_ww_host_write_begin(host: *const std::ffi::c_void, len: usize);
    fn rsx_ww_host_write_end(host: *const std::ffi::c_void, len: usize);
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    pub const MEM_COMMIT: u32 = 0x1000;
    pub const PAGE_NOACCESS: u32 = 0x01;
    pub const PAGE_READONLY: u32 = 0x02;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const PAGE_EXECUTE: u32 = 0x10;
    pub const PAGE_EXECUTE_READ: u32 = 0x20;
    pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    unsafe extern "system" {
        pub fn VirtualAlloc(p: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
        pub fn VirtualProtect(p: *mut c_void, size: usize, protect: u32, old: *mut u32) -> i32;
    }
}

#[cfg(windows)]
fn set_access(addr: u32, size: u32, access: Access) -> bool {
    let prot = match (access.read, access.write, access.exec) {
        (true, true, true) => win::PAGE_EXECUTE_READWRITE,
        (true, true, false) => win::PAGE_READWRITE,
        (true, false, true) => win::PAGE_EXECUTE_READ,
        (true, false, false) => win::PAGE_READONLY,
        (false, _, true) => win::PAGE_EXECUTE,
        (false, _, false) => win::PAGE_NOACCESS,
    };
    let mut old = 0u32;
    // SAFETY: the range is inside the guest reservation (32-bit offset, page-sized length).
    unsafe {
        win::VirtualProtect(
            base().wrapping_add(addr as usize).cast(),
            size as usize,
            prot,
            &raw mut old,
        ) != 0
    }
}

#[cfg(windows)]
fn commit(addr: u32, size: u32) -> bool {
    // SAFETY: as in `set_access`; committing reserved guest pages has no other effect.
    unsafe {
        !win::VirtualAlloc(
            base().wrapping_add(addr as usize).cast(),
            size as usize,
            win::MEM_COMMIT,
            win::PAGE_READWRITE,
        )
        .is_null()
    }
}

#[cfg(target_family = "wasm")]
const fn set_access(_addr: u32, _size: u32, _access: Access) -> bool {
    true
}

#[cfg(target_family = "wasm")]
const fn commit(_addr: u32, _size: u32) -> bool {
    true
}

/// `int32_t vm_commit(uint32_t addr, uint32_t size)`: makes the range (rounded up to whole
/// guest pages) readable and writable. `CELL_EFAULT` before the VM is mapped, `CELL_EINVAL` for a
/// range past the 4 GB guest space, `CELL_ENOMEM` when the host refuses.
#[unsafe(no_mangle)]
pub extern "C" fn vm_commit(addr: u32, size: u32) -> i32 {
    if !ready() {
        return CELL_EFAULT;
    }
    let size = whole_guest_pages(size);
    if !in_guest_space(addr, size) {
        return CELL_EINVAL;
    }
    if commit(addr, size) {
        CELL_OK
    } else {
        CELL_ENOMEM
    }
}

/// `int32_t vm_protect_range(uint32_t addr, uint32_t size, int read, int write, int exec)`
/// (`vm_protect` in `vm.h`, an inline forwarder: Mach exports a `vm_protect` of its own, and a
/// C-linkage declaration of the same name clashes with it in any file that sees both).
/// `CELL_EFAULT` before the VM is mapped or when the host refuses, `CELL_EINVAL` for a range past
/// the 4 GB guest space.
#[unsafe(no_mangle)]
pub extern "C" fn vm_protect_range(
    addr: u32,
    size: u32,
    read: c_int,
    write: c_int,
    exec: c_int,
) -> i32 {
    if !ready() {
        return CELL_EFAULT;
    }
    let size = whole_guest_pages(size);
    if !in_guest_space(addr, size) {
        return CELL_EINVAL;
    }
    let access = Access {
        read: read != 0,
        write: write != 0,
        exec: exec != 0,
    };
    if set_access(addr, size, access) {
        CELL_OK
    } else {
        CELL_EFAULT
    }
}

/// `vm_stack_alloc`: a bump allocator over the stack region, one stack per PPU thread, each
/// with a no-access guard page below it. Stacks are never freed.
#[repr(C)]
#[derive(Debug, Default)]
pub struct StackAlloc {
    /// The next stack's base.
    next_addr: u32,
    /// Where PPU thread stacks stop (the callback stacks are above).
    region_end: u32,
}

impl StackAlloc {
    /// An allocator over the whole PPU stack region.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next_addr: STACK_BASE,
            region_end: CB_STACK_BASE,
        }
    }

    /// Takes a stack of at least `size` bytes; returns its lowest usable address (the top is
    /// that plus the size rounded up to host pages), or `None` when the region is full.
    ///
    /// Host page granularity throughout: the guard is exactly one host page and the stack
    /// starts on a host page, or a 16 KB host would refuse the protection change or protect part
    /// of the stack itself.
    pub fn allocate(&mut self, size: u32) -> Option<u32> {
        let page = host_page_size();
        let size = u32::try_from(align_up(u64::from(size), u64::from(page))).ok()?;
        let total = size.checked_add(page)?;
        let end = self.next_addr.checked_add(total)?;
        if end > self.region_end {
            return None;
        }
        let base = self.next_addr;
        self.next_addr = end;
        // The guard. A refusal leaves the stack usable, unguarded, as before.
        let _ = vm_protect_range(base, page, 0, 0, 0);
        Some(base + page)
    }
}

/// `void vm_stack_alloc_init(vm_stack_alloc* sa)`.
///
/// # Safety
/// `sa` points to a writable `vm_stack_alloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vm_stack_alloc_init(sa: *mut StackAlloc) {
    // SAFETY: the caller's contract.
    if let Some(sa) = unsafe { sa.as_mut() } {
        *sa = StackAlloc::new();
    }
}

/// `uint32_t vm_stack_allocate(vm_stack_alloc* sa, uint32_t stack_size)`: the stack's lowest
/// usable address, or 0 when the region is full.
///
/// # Safety
/// `sa` points to a `vm_stack_alloc` no other thread uses during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vm_stack_allocate(sa: *mut StackAlloc, stack_size: u32) -> u32 {
    // SAFETY: the caller's contract.
    unsafe { sa.as_mut() }
        .and_then(|sa| sa.allocate(stack_size))
        .unwrap_or(0)
}

/// `int32_t vm_spu_ls_map(uint32_t spu_index)`: commits SPU `spu_index`'s local-store window.
#[unsafe(no_mangle)]
pub extern "C" fn vm_spu_ls_map(spu_index: u32) -> i32 {
    if spu_index >= SPU_WINDOWS {
        return CELL_EINVAL;
    }
    vm_commit(SPU_BASE + spu_index * SPU_WINDOW_SIZE, SPU_WINDOW_SIZE)
}

/// `int vm_is_valid_addr(uint32_t addr)`: whether `addr` is in one of the fixed regions
/// (main memory, the stacks, the SPU windows, RSX memory).
#[unsafe(no_mangle)]
pub extern "C" fn vm_is_valid_addr(addr: u32) -> c_int {
    let regions = [
        (MAIN_MEM_BASE, MAIN_MEM_SIZE),
        (STACK_BASE, STACK_REGION),
        (SPU_BASE, SPU_WINDOWS * SPU_WINDOW_SIZE),
        (RSX_BASE, RSX_SIZE),
    ];
    c_int::from(
        regions
            .iter()
            .any(|&(start, len)| addr.wrapping_sub(start) < len),
    )
}

/// Reads `buf.len()` bytes of the guest at `host` through the kernel, which reports an
/// unmapped page (or one unmapped concurrently) as an error instead of a fault.
#[cfg(target_vendor = "apple")]
fn kernel_read(host: *const u8, buf: &mut [u8]) -> bool {
    unsafe extern "C" {
        fn mach_vm_read_overwrite(
            task: libc::mach_port_t,
            addr: u64,
            size: u64,
            data: u64,
            out: *mut u64,
        ) -> c_int;
    }
    let mut copied = 0u64;
    // SAFETY: the kernel checks the source; the destination is `buf`, valid for its length.
    let kr = unsafe {
        #[allow(deprecated, reason = "libc's mach_task_self is the documented way in")]
        let task = libc::mach_task_self();
        mach_vm_read_overwrite(
            task,
            host as u64,
            buf.len() as u64,
            buf.as_mut_ptr() as u64,
            &raw mut copied,
        )
    };
    kr == 0 && copied == buf.len() as u64
}

#[cfg(all(unix, not(target_vendor = "apple"), not(target_family = "wasm")))]
fn kernel_read(host: *const u8, buf: &mut [u8]) -> bool {
    let local = libc::iovec {
        iov_base: buf.as_mut_ptr().cast(),
        iov_len: buf.len(),
    };
    let remote = libc::iovec {
        iov_base: host.cast_mut().cast(),
        iov_len: buf.len(),
    };
    // SAFETY: the kernel checks the remote range; the local one is `buf`.
    let n = unsafe {
        libc::process_vm_readv(libc::getpid(), &raw const local, 1, &raw const remote, 1, 0)
    };
    usize::try_from(n) == Ok(buf.len())
}

#[cfg(windows)]
fn kernel_read(host: *const u8, buf: &mut [u8]) -> bool {
    use std::ffi::c_void;
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn ReadProcessMemory(
            process: *mut c_void,
            base: *const c_void,
            buf: *mut c_void,
            size: usize,
            read: *mut usize,
        ) -> i32;
    }
    let mut copied = 0usize;
    // SAFETY: the kernel checks the source; the destination is `buf`.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            host.cast(),
            buf.as_mut_ptr().cast(),
            buf.len(),
            &raw mut copied,
        )
    };
    ok != 0 && copied == buf.len()
}

/// WebAssembly has no unmapping: a read inside the linear memory always succeeds, one past
/// its end would trap, so that is checked instead.
#[cfg(target_family = "wasm")]
fn kernel_read(host: *const u8, buf: &mut [u8]) -> bool {
    let end = core::arch::wasm32::memory_size(0) as u64 * 65536;
    if host as u64 + buf.len() as u64 > end {
        return false;
    }
    // SAFETY: inside the linear memory, checked above; `buf` doesn't overlap the guest read.
    unsafe { std::ptr::copy_nonoverlapping(host, buf.as_mut_ptr(), buf.len()) };
    true
}

/// `bool vm_stack_read(uint32_t ea, uint32_t* word)`: one guest word, read so an unmapped or
/// concurrently unmapped page is a `false` instead of a crash (diagnostics walking a guest
/// stack; deliberately not the fast path). The word is in host order as stored (big-endian
/// guest bytes, unswapped), as `ppu_stack_read.h`'s readers expect.
///
/// # Safety
/// `word` is null or valid for a 4-byte write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vm_stack_read(ea: u32, word: *mut u32) -> bool {
    if word.is_null() || u64::from(ea) + 4 > 1 << 32 {
        return false;
    }
    let mut bytes = [0u8; 4];
    if !kernel_read(base().wrapping_add(ea as usize), &mut bytes) {
        return false;
    }
    // SAFETY: the caller's word, non-null and writable (the contract above).
    unsafe { word.write_unaligned(u32::from_ne_bytes(bytes)) };
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_addresses_match_the_map() {
        assert_eq!(vm_is_valid_addr(0), 0);
        assert_eq!(vm_is_valid_addr(MAIN_MEM_BASE), 1);
        assert_eq!(vm_is_valid_addr(MAIN_MEM_BASE + MAIN_MEM_SIZE - 1), 1);
        // Main memory runs to 0x10010000, overlapping the start of RSX memory.
        assert_eq!(vm_is_valid_addr(0x1000_FFFF), 1);
        assert_eq!(vm_is_valid_addr(RSX_BASE + RSX_SIZE), 0);
        assert_eq!(vm_is_valid_addr(SPU_BASE + 8 * SPU_WINDOW_SIZE - 1), 1);
        assert_eq!(vm_is_valid_addr(SPU_BASE + 8 * SPU_WINDOW_SIZE), 0);
        assert_eq!(vm_is_valid_addr(STACK_BASE), 1);
        assert_eq!(vm_is_valid_addr(0xDFFF_FFFF), 1);
        assert_eq!(vm_is_valid_addr(0xE000_0000), 0);
    }

    #[test]
    fn ranges_stay_inside_the_guest_space() {
        assert!(in_guest_space(0, u32::MAX));
        assert!(in_guest_space(0xFFFF_0000, 0x1_0000));
        assert!(!in_guest_space(0xFFFF_0000, 0x1_0001));
        // A size rounded to whole pages that saturated at the top still fails from a high start.
        assert!(!in_guest_space(0xFFFF_F000, whole_guest_pages(u32::MAX)));
    }

    #[cfg(all(unix, not(target_family = "wasm")))]
    #[test]
    fn host_span_covers_whole_host_pages() {
        let page = host_page_size() as usize;
        let (offset, len) = host_span(0x1234, 0x10);
        assert_eq!(offset, 0x1234 & !(page - 1));
        assert_eq!(len, page);
        let (offset, len) = host_span(page as u32 - 1, 2);
        assert_eq!((offset, len), (0, 2 * page));
    }
}
