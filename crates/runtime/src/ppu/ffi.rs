//! The C side of [`super::arena`] and [`super::fastmem`], for ps3recomp's
//! `runtime/ppu/ppu_loader.cpp` (the fastmem view and its fault handler) and a game's guest
//! arena. Nothing here panics.

use std::ffi::c_int;
#[cfg(all(
    target_arch = "aarch64",
    any(target_vendor = "apple", target_os = "linux", target_os = "android")
))]
use std::ffi::c_void;

use super::arena;
#[cfg(all(
    target_arch = "aarch64",
    any(target_vendor = "apple", target_os = "linux", target_os = "android")
))]
use super::fastmem::{self, MemOps, Regs, context::Uc};

/// `uint8_t* vm_arena_reserve(int shared)`: the 4 GiB guest arena, aligned to 4 GiB, readable,
/// writable and backed lazily, or null. `shared` makes it one `vm_arena_view` can map again on
/// Linux (a memfd); Darwin ignores it.
#[unsafe(no_mangle)]
pub extern "C" fn vm_arena_reserve(shared: c_int) -> *mut u8 {
    arena::reserve(shared != 0)
}

/// `int vm_arena_view(uint8_t* view, const uint8_t* base, uint64_t len)`: maps
/// `[base, base + len)` of the arena again at `view`, readable and writable, sharing its
/// pages. 0 on success, -1 on failure.
///
/// # Safety
///
/// `view..view + len` is a reservation the caller owns and `base` the arena from
/// `vm_arena_reserve` (shared on Linux).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vm_arena_view(view: *mut u8, base: *const u8, len: u64) -> c_int {
    // SAFETY: the caller's contract.
    if unsafe { arena::map_view(view, base, len) } {
        0
    } else {
        -1
    }
}

/// `uint8_t* vm_arena_view_base(void)`: the fastmem view `vm_arena_view` mapped, or null. A
/// host that write-protects guest pages protects the same offsets here too.
#[unsafe(no_mangle)]
pub extern "C" fn vm_arena_view_base() -> *mut u8 {
    arena::view_base()
}

/// `int ppu_fastmem_emulate(void* uc, uintptr_t far, uintptr_t view, const ppu_fastmem_mem* mem)`:
/// from a SIGSEGV or SIGBUS handler, performs the faulting lifted guest access of the thread
/// whose `ucontext_t` is `uc`, through `mem`, and steps past it. 1 when it did, 0 when the
/// fault is something else (nothing changed).
///
/// # Safety
///
/// `uc` is the context the handler was given, `far` the fault address (`si_addr`), `view`
/// the fastmem view's base and `mem` accessors that take any 32-bit guest address.
#[cfg(all(
    target_arch = "aarch64",
    any(target_vendor = "apple", target_os = "linux", target_os = "android")
))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppu_fastmem_emulate(
    uc: *mut c_void,
    far: usize,
    view: usize,
    mem: *const MemOps,
) -> c_int {
    if uc.is_null() || mem.is_null() {
        return 0;
    }
    let mut r = Uc(uc.cast());
    // SAFETY: the pc of a thread that faulted on a load or store points at that instruction.
    let insn = unsafe { (r.pc() as *const u32).read() };
    // SAFETY: the caller's contract for `mem`.
    c_int::from(unsafe { fastmem::emulate(&mut r, insn, far as u64, view as u64, &*mem) })
}

/// Real faults: loads and stores into a `PROT_NONE` view, emulated from the signal handler.
#[cfg(all(
    test,
    target_arch = "aarch64",
    any(target_vendor = "apple", target_os = "linux", target_os = "android")
))]
mod tests {
    use super::*;
    use std::arch::asm;
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Guest bytes at guest address 0x1000. The handler runs on the faulting thread, and only
    // this test's thread faults into the view, so plain statics are enough.
    static mut GUEST: [u8; 64] = [0; 64];
    static VIEW: AtomicUsize = AtomicUsize::new(0);

    fn at(g: u32, n: usize) -> *mut u8 {
        assert!((0x1000..0x1000 + 64 - n as u32 + 1).contains(&g));
        // SAFETY: in bounds (checked above).
        unsafe { (&raw mut GUEST).cast::<u8>().add((g - 0x1000) as usize) }
    }
    fn rd(g: u32, n: usize) -> u64 {
        // SAFETY: `at` checked the range.
        (0..n).fold(0, |v, i| {
            v << 8 | u64::from(unsafe { at(g, n).add(i).read() })
        })
    }
    fn wr(g: u32, n: usize, v: u64) {
        for i in 0..n {
            // SAFETY: `at` checked the range.
            unsafe { at(g, n).add(i).write((v >> (8 * (n - 1 - i))) as u8) };
        }
    }
    unsafe extern "C" fn r1(g: u32) -> u64 {
        rd(g, 1)
    }
    unsafe extern "C" fn r2(g: u32) -> u64 {
        rd(g, 2)
    }
    unsafe extern "C" fn r4(g: u32) -> u64 {
        rd(g, 4)
    }
    unsafe extern "C" fn r8(g: u32) -> u64 {
        rd(g, 8)
    }
    unsafe extern "C" fn w1(g: u32, v: u64) {
        wr(g, 1, v)
    }
    unsafe extern "C" fn w2(g: u32, v: u64) {
        wr(g, 2, v)
    }
    unsafe extern "C" fn w4(g: u32, v: u64) {
        wr(g, 4, v)
    }
    unsafe extern "C" fn w8(g: u32, v: u64) {
        wr(g, 8, v)
    }
    static MEM: MemOps = MemOps {
        read: [r1, r2, r4, r8],
        write: [w1, w2, w4, w8],
    };

    extern "C" fn on_fault(sig: c_int, si: *mut libc::siginfo_t, uc: *mut c_void) {
        // SAFETY: the kernel's siginfo and context for this fault.
        let done = unsafe {
            let far = (*si).si_addr() as usize;
            ppu_fastmem_emulate(uc, far, VIEW.load(Ordering::Relaxed), &MEM)
        };
        if done == 0 {
            // SAFETY: back to the default action; the access re-runs and the test dies.
            unsafe { libc::signal(sig, libc::SIG_DFL) };
        }
    }

    #[test]
    fn real_faults_are_emulated() {
        // SAFETY: a fresh PROT_NONE reservation and handlers for this test's own view.
        let view = unsafe {
            let v = libc::mmap(
                ptr::null_mut(),
                fastmem::VIEW_SIZE as usize,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE,
                -1,
                0,
            );
            assert_ne!(v, libc::MAP_FAILED);
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = on_fault as *const () as usize;
            sa.sa_flags = libc::SA_SIGINFO;
            libc::sigemptyset(&mut sa.sa_mask);
            libc::sigaction(libc::SIGSEGV, &sa, ptr::null_mut());
            libc::sigaction(libc::SIGBUS, &sa, ptr::null_mut());
            v as usize
        };
        VIEW.store(view, Ordering::Relaxed);
        let p = view + 0x1000;
        wr(0x1000, 8, 0x8001_0203_0405_0607);
        let (w, sh, sb, d): (u64, u64, u64, u64);
        let mut post = p;
        // SAFETY: every access faults into the view and the handler performs it on GUEST.
        unsafe {
            asm!("ldr {w:w}, [{p}]", w = out(reg) w, p = in(reg) p);
            asm!("ldrsh {s}, [{p}]", s = out(reg) sh, p = in(reg) p);
            asm!("ldrsb {s}, [{p}]", s = out(reg) sb, p = in(reg) p);
            asm!("ldr d1, [{p}]", "fmov {d}, d1", d = out(reg) d, p = in(reg) p, out("v1") _);
            asm!("str {v:w}, [{q}], #4", v = in(reg) 0xAABB_CCDDu64, q = inout(reg) post);
        }
        // the host sees guest bytes in memory order
        assert_eq!(w, 0x0302_0180);
        assert_eq!(sh, 0x0180);
        assert_eq!(sb, 0xFFFF_FFFF_FFFF_FF80);
        assert_eq!(d, 0x0706_0504_0302_0180);
        assert_eq!(post, p + 4);
        assert_eq!(rd(0x1000, 4), 0xDDCC_BBAA);
    }
}
