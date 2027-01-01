//! The second view of guest memory that lifted arm64 code goes through ([`super::fastmem`]).
//!
//! The lifted code has the view's address as an immediate and makes no range test. The view holds
//! the arena's own pages, except that everything but ordinary memory is `PROT_NONE`: an access
//! there faults, and the handler here performs it and steps past it. If the program has no
//! ordinary memory (span 0), all of its accesses take that way.
//!
//! The program's lifted code asks for the view itself, from a constructor, which is before the
//! process maps much else. Without that call (a lift with `PPU_NO_FASTMEM`) there is none.

use std::ffi::{c_int, c_void};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Once, OnceLock};

use super::fastmem::{self, GUARD, MemOps, Regs, VIEW_SIZE, context::Uc};

/// The guest space.
const SPAN: u64 = 1 << 32;
/// Raw SPUs' windows start here: no ordinary memory above, so nothing to map.
const HIGH: u32 = 0xE000_0000;

/// What the lifted code asked for.
struct Asked {
    /// The view's address.
    base: usize,
    /// Whether nothing else was there.
    free: bool,
    /// `ppu_st_slow_g`: a byte for each 128-byte line, not 0 if a store there needs the runtime.
    slow: AtomicPtr<u8>,
}

static ASKED: OnceLock<Asked> = OnceLock::new();
/// The view once it is mapped, and its ordinary memory. The handler reads them.
static VIEW: AtomicUsize = AtomicUsize::new(0);
static LOW: AtomicU32 = AtomicU32::new(0);
static ORDINARY: AtomicU64 = AtomicU64::new(0);

/// `void ppu_fastmem_reserve(uint64_t base, unsigned char* slow)`: from the lifted code's
/// constructor. Reserves the view with a guard on each side, where a `base + displacement` that
/// wraps past an end of the guest space lands.
///
/// # Safety
/// `slow` is the program's `ppu_st_slow_g`, a byte per 128-byte line.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ppu_fastmem_reserve(base: u64, slow: *mut u8) {
    let (at, size) = ((base - GUARD) as *mut c_void, whole());
    // SAFETY: a new reservation; the address is a hint, so nothing mapped is replaced.
    let free = unsafe {
        let got = libc::mmap(
            at,
            size,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE,
            -1,
            0,
        );
        if got != libc::MAP_FAILED && got != at {
            libc::munmap(got, size);
        }
        got == at
    };
    _ = ASKED.set(Asked {
        base: base as usize,
        free,
        slow: AtomicPtr::new(slow),
    });
}

/// The view with both guards.
const fn whole() -> usize {
    (GUARD + VIEW_SIZE) as usize
}

/// Opens the view of the arena at `base`, with ordinary memory in `[low, low + span)`. `None` if
/// the lifted code doesn't use one. If it does and it can't be had, the program can't run.
pub fn open(base: *const u8, low: u32, span: u64) -> Option<*mut u8> {
    let asked = ASKED.get()?;
    let view = asked.base as *mut u8;
    if let Err(why) = map(asked, base).and_then(|()| protect(view, low, span)) {
        eprintln!("[ppu] fastmem: {why}. The lifted code needs its view: refusing to run");
        std::process::abort();
    }
    let slow = asked.slow.load(Ordering::Relaxed);
    // SAFETY: a byte per line of the whole space.
    unsafe {
        slow.add((HIGH >> 7) as usize)
            .write_bytes(1, ((SPAN - u64::from(HIGH)) >> 7) as usize);
    }
    eprintln!(
        "[ppu] fastmem: guest view {view:p}, faulting outside 0x{low:08X}-0x{:08X}",
        if span == 0 { 0 } else { u64::from(low) + span }
    );
    Some(view)
}

/// Puts the arena's pages in the view and the handler in place, once.
fn map(asked: &Asked, base: *const u8) -> Result<(), String> {
    if VIEW.load(Ordering::Relaxed) != 0 {
        return Ok(());
    }
    if base.is_null() {
        return Err("there is no guest memory".into());
    }
    if !asked.free {
        return Err(format!("0x{:X} is taken", asked.base));
    }
    // SAFETY: the reservation is this module's. An arena from `vm_arena_reserve(1)`, whose pages
    // below HIGH a host always maps.
    if !unsafe { super::arena::map_view(asked.base as *mut u8, base, HIGH.into()) } {
        return Err("mapping the guest view failed (a shared arena from vm_arena_reserve?)".into());
    }
    VIEW.store(asked.base, Ordering::Release);
    static HANDLERS: Once = Once::new();
    HANDLERS.call_once(|| {
        handle(libc::SIGSEGV, &PREVIOUS[0]);
        handle(libc::SIGBUS, &PREVIOUS[1]);
    });
    Ok(())
}

/// Leaves `[low, low + span)` open and shuts the rest.
fn protect(view: *mut u8, low: u32, span: u64) -> Result<(), String> {
    // The write watch shuts pages in both views from here on.
    // (Its own tests share a process with this module's, and have views of their own.)
    #[cfg(not(test))]
    crate::rsx::writewatch::set_view(view, low, span);
    // Nothing is ordinary while the window moves.
    ORDINARY.store(0, Ordering::Release);
    LOW.store(low, Ordering::Release);
    let end = if span == 0 { 0 } else { u64::from(low) + span };
    let set = |from: u64, to: u64, how: c_int| {
        // SAFETY: inside the view.
        from >= to
            || unsafe {
                libc::mprotect(view.add(from as usize).cast(), (to - from) as usize, how) == 0
            }
    };
    let open = libc::PROT_READ | libc::PROT_WRITE;
    let done = if span == 0 {
        set(0, SPAN, libc::PROT_NONE)
    } else {
        set(0, low.into(), libc::PROT_NONE)
            && set(low.into(), end, open)
            && set(end, SPAN, libc::PROT_NONE)
    };
    ORDINARY.store(span, Ordering::Release);
    done.then_some(())
        .ok_or_else(|| "mprotect failed".to_string())
}

/// The handlers that were there before.
static PREVIOUS: [OnceLock<libc::sigaction>; 2] = [const { OnceLock::new() }; 2];

fn handle(signal: c_int, previous: &OnceLock<libc::sigaction>) {
    // SAFETY: plain sigaction calls. The old handler is kept before the new one can run: until
    // then the lifted code, whose faults they are, has not started.
    unsafe {
        let mut old: libc::sigaction = std::mem::zeroed();
        libc::sigaction(signal, std::ptr::null(), &raw mut old);
        _ = previous.set(old);
        let mut new: libc::sigaction = std::mem::zeroed();
        new.sa_sigaction = on_fault as *const () as usize;
        new.sa_flags = libc::SA_SIGINFO;
        libc::sigemptyset(&raw mut new.sa_mask);
        libc::sigaction(signal, &raw const new, null_mut());
    }
}

/// Performs the faulting access through `mem` and steps past it, if it is one of lifted code's
/// to `view`.
///
/// # Safety
/// `uc` is the context a fault handler was given, `far` the address it faulted at, and `mem`
/// takes any guest address.
unsafe fn emulate(uc: *mut c_void, far: usize, view: usize, mem: &MemOps) -> bool {
    if uc.is_null() {
        return false;
    }
    let mut r = Uc(uc.cast());
    // SAFETY: a thread that faulted on a load or store has its pc at that instruction.
    let insn = unsafe { (r.pc() as *const u32).read() };
    // SAFETY: the caller's contract.
    unsafe { fastmem::emulate(&mut r, insn, far as u64, view as u64, mem) }
}

extern "C" fn on_fault(signal: c_int, info: *mut libc::siginfo_t, uc: *mut c_void) {
    static FAULTS: AtomicU64 = AtomicU64::new(0);
    let view = VIEW.load(Ordering::Acquire);
    if view != 0 && !info.is_null() {
        // SAFETY: the kernel's.
        let far = unsafe { (*info).si_addr() } as usize;
        // A fault in ordinary memory is the write watch's, which has shut the page: to perform
        // the store here would fault again, inside the handler.
        let low = LOW.load(Ordering::Relaxed) as usize;
        let ordinary = (far.wrapping_sub(view + low) as u64) < ORDINARY.load(Ordering::Relaxed);
        // SAFETY: this fault's.
        if !ordinary && unsafe { emulate(uc, far, view, mem()) } {
            let n = FAULTS.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 4 || n.is_multiple_of(0x4000) {
                eprintln!(
                    "[ppu] fastmem: {n} faults emulated (last guest 0x{:08X})",
                    far.wrapping_sub(view) as u32
                );
            }
            return;
        }
    }
    // Not ours: on to whoever was here before, or back to the default action, with which the
    // access runs again and the process dies.
    let previous = PREVIOUS[usize::from(signal == libc::SIGBUS)].get();
    let f = previous.map_or(libc::SIG_DFL, |p| p.sa_sigaction);
    if f == libc::SIG_DFL || f == libc::SIG_IGN {
        // SAFETY: the default action.
        unsafe { libc::signal(signal, libc::SIG_DFL) };
    } else if previous.is_some_and(|p| p.sa_flags & libc::SA_SIGINFO != 0) {
        type Handler = extern "C" fn(c_int, *mut libc::siginfo_t, *mut c_void);
        // SAFETY: a handler of this kind, as its flag says.
        let f = unsafe { std::mem::transmute::<usize, Handler>(f) };
        f(signal, info, uc);
    } else {
        // SAFETY: as above, for the older kind.
        let f = unsafe { std::mem::transmute::<usize, extern "C" fn(c_int)>(f) };
        f(signal);
    }
}

#[cfg(not(test))]
const fn mem() -> &'static MemOps {
    &super::memory::ffi::BY_SIZE
}

#[cfg(test)]
use tests::mem;

#[cfg(test)]
mod tests {
    //! Real faults: loads and stores where the view is shut, through the handler.
    use super::*;
    use std::arch::asm;

    /// The arena, for the accessors below.
    static ARENA: AtomicPtr<u8> = AtomicPtr::new(null_mut());

    unsafe extern "C" fn read<const N: usize>(ea: u32) -> u64 {
        let at = ARENA.load(Ordering::Relaxed).wrapping_add(ea as usize);
        // SAFETY: the test touches mapped guest addresses.
        (0..N).fold(0, |v, i| v << 8 | u64::from(unsafe { at.add(i).read() }))
    }
    unsafe extern "C" fn write<const N: usize>(ea: u32, v: u64) {
        let at = ARENA.load(Ordering::Relaxed).wrapping_add(ea as usize);
        for i in 0..N {
            // SAFETY: as in `read`.
            unsafe { at.add(i).write((v >> (8 * (N - 1 - i))) as u8) }
        }
    }
    static MEM: MemOps = MemOps {
        read: [read::<1>, read::<2>, read::<4>, read::<8>],
        write: [write::<1>, write::<2>, write::<4>, write::<8>],
    };
    pub const fn mem() -> &'static MemOps {
        &MEM
    }

    #[test]
    fn accesses_outside_ordinary_memory_are_performed() {
        // As in the lifted code (`PPU_FASTMEM_BASE`).
        const BASE: u64 = if cfg!(target_vendor = "apple") {
            0x2000_0000_0000
        } else {
            0x10_0000_0000
        };
        let slow = Box::leak(vec![0u8; 1 << 25].into_boxed_slice());
        let arena = super::super::arena::reserve(true);
        assert!(!arena.is_null());
        ARENA.store(arena, Ordering::Relaxed);
        // SAFETY: a byte for each line.
        unsafe { ppu_fastmem_reserve(BASE, slow.as_mut_ptr()) };
        let view = open(arena, 0x1_0000, 0x1000_0000).expect("a view");
        assert_eq!(view as u64, BASE);
        assert_eq!(
            (slow[(HIGH >> 7) as usize - 1], slow[(HIGH >> 7) as usize]),
            (0, 1)
        );

        // Ordinary memory is the arena's own.
        // SAFETY: open pages of both.
        unsafe {
            view.add(0x2_0000).write_volatile(0x5A);
            assert_eq!(arena.add(0x2_0000).read_volatile(), 0x5A);
        }
        // The null page, and past the window's end.
        for ea in [0x8000_usize, 0x2000_0000] {
            // SAFETY: the arena is all open. Each access of the view faults and is performed.
            unsafe {
                write::<8>(ea as u32, 0x8001_0203_0405_0607);
                let p = view.add(ea);
                let (w, sh, sb, d): (u64, u64, u64, u64);
                let mut post = p;
                asm!("ldr {w:w}, [{p}]", w = out(reg) w, p = in(reg) p);
                asm!("ldrsh {s}, [{p}]", s = out(reg) sh, p = in(reg) p);
                asm!("ldrsb {s}, [{p}]", s = out(reg) sb, p = in(reg) p);
                asm!("ldr d1, [{p}]", "fmov {d}, d1", d = out(reg) d, p = in(reg) p, out("v1") _);
                asm!("str {v:w}, [{q}], #4", v = in(reg) 0xAABB_CCDD_u64, q = inout(reg) post);
                // The host sees guest bytes in memory order.
                assert_eq!((w, sh), (0x0302_0180, 0x0180));
                assert_eq!(sb, 0xFFFF_FFFF_FFFF_FF80);
                assert_eq!(d, 0x0706_0504_0302_0180);
                assert_eq!(post, p.add(4));
                assert_eq!(read::<4>(ea as u32), 0xDDCC_BBAA);
            }
        }
    }
}
