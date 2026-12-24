//! Guest memory and guest calls for the HLE libraries.
//!
//! Handlers receive pointer arguments as raw 32-bit guest addresses (the HLE adapter passes the
//! PPC registers through), and guest memory is big-endian. Every access goes through the port's
//! out-of-line accessors (`vm_read32`, `vm_write32`, ... in `ppu_loader.cpp`), which check the
//! address and keep the write watch and reservations right, as the C libraries' inline ones did.
//! A test build swaps them for a per-thread buffer, so the libraries run with no C linked.

/// Reads a big-endian `u16`.
#[must_use]
pub fn r16(ea: u32) -> u16 {
    u16::from_be_bytes([imp::r8(ea), imp::r8(ea.wrapping_add(1))])
}

/// Reads a big-endian `u32`.
#[must_use]
pub fn r32(ea: u32) -> u32 {
    imp::r32(ea)
}

/// Reads a big-endian `u64`.
#[must_use]
pub fn r64(ea: u32) -> u64 {
    imp::r64(ea)
}

/// Writes a byte.
pub fn w8(ea: u32, v: u8) {
    imp::w8(ea, v);
}

/// Writes a big-endian `u16`.
pub fn w16(ea: u32, v: u16) {
    imp::w16(ea, v);
}

/// Writes a big-endian `u32`.
pub fn w32(ea: u32, v: u32) {
    imp::w32(ea, v);
}

/// Writes a big-endian `s32`.
pub fn wi32(ea: u32, v: i32) {
    imp::w32(ea, v.cast_unsigned());
}

/// Writes a big-endian `float`.
pub fn wf32(ea: u32, v: f32) {
    imp::w32(ea, v.to_bits());
}

/// Writes a big-endian `u64`.
pub fn w64(ea: u32, v: u64) {
    imp::w64(ea, v);
}

/// Writes `bytes` at `ea`.
pub fn write(ea: u32, bytes: &[u8]) {
    let (words, tail) = bytes.as_chunks::<8>();
    let mut at = ea;
    for w in words {
        imp::w64(at, u64::from_be_bytes(*w));
        at = at.wrapping_add(8);
    }
    for &b in tail {
        imp::w8(at, b);
        at = at.wrapping_add(1);
    }
}

/// Sets `len` bytes at `ea` to zero.
pub fn zero(ea: u32, len: u32) {
    for i in 0..len {
        imp::w8(ea.wrapping_add(i), 0);
    }
}

/// Reads `len` bytes at `ea`.
#[must_use]
pub fn read(ea: u32, len: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(len as usize);
    let words = len / 8;
    for i in 0..words {
        out.extend_from_slice(&imp::r64(ea.wrapping_add(i * 8)).to_be_bytes());
    }
    out.extend((words * 8..len).map(|i| imp::r8(ea.wrapping_add(i))));
    out
}

/// Reads a NUL-terminated string of at most `max` bytes at `ea` (the bytes before the NUL, or
/// the first `max`).
#[must_use]
pub fn cstr(ea: u32, max: u32) -> Vec<u8> {
    (0..max)
        .map(|i| imp::r8(ea.wrapping_add(i)))
        .take_while(|&b| b != 0)
        .collect()
}

/// Reads a NUL-terminated big-endian UTF-16 string of at most `max` units at `ea`.
#[must_use]
pub fn utf16(ea: u32, max: u32) -> Vec<u16> {
    (0..max)
        .map(|i| r16(ea.wrapping_add(i * 2)))
        .take_while(|&c| c != 0)
        .collect()
}

/// Calls the guest function whose descriptor is at `opd` with up to eight arguments in r3..r10,
/// through the port's guest-call hook. Does nothing before the port installs it.
pub fn call(opd: u32, args: &[u64]) {
    let mut a = [0u64; 8];
    for (d, s) in a.iter_mut().zip(args) {
        *d = *s;
    }
    imp::call(opd, a);
}

/// Queues a call of the guest function at `opd` with up to eight arguments for the title's next
/// `cellSysutilCheckCallback`, on the thread that polls it (the firmware's completion
/// callbacks arrive that way, not inside the call that started them).
pub fn queue(opd: u32, args: &[u64]) {
    let mut a = [0u64; 8];
    for (d, s) in a.iter_mut().zip(args) {
        *d = *s;
    }
    imp::queue(opd, a);
}

/// Queues sysutil event `status` with `param` for every callback slot the title may have
/// registered, delivered at its next `cellSysutilCheckCallback`.
pub fn sysutil_broadcast(status: u32, param: u32) {
    imp::sysutil_broadcast(status, param);
}

#[cfg(not(test))]
mod imp {
    unsafe extern "C" {
        fn vm_read8(a: u64) -> u8;
        fn vm_read32(a: u64) -> u32;
        fn vm_read64(a: u64) -> u64;
        fn vm_write8(a: u64, v: u8);
        fn vm_write16(a: u64, v: u16);
        fn vm_write32(a: u64, v: u32);
        fn vm_write64(a: u64, v: u64);
    }

    /// `ps3_guest_caller_fn g_ps3_guest_caller` (`ps3emu/guest_call.h`): calls a guest function
    /// from host code. The port sets it before guest code runs; null until then.
    #[unsafe(no_mangle)]
    pub static mut g_ps3_guest_caller: Option<
        unsafe extern "C" fn(u32, u64, u64, u64, u64, u64, u64, u64, u64),
    > = None;

    pub use crate::libs::system::sysutil::{
        broadcast as sysutil_broadcast, queue_completion as queue,
    };

    pub fn r8(ea: u32) -> u8 {
        // SAFETY: the port's out-of-line load; it checks the address.
        unsafe { vm_read8(u64::from(ea)) }
    }
    pub fn r32(ea: u32) -> u32 {
        // SAFETY: as `r8`.
        unsafe { vm_read32(u64::from(ea)) }
    }
    pub fn r64(ea: u32) -> u64 {
        // SAFETY: as `r8`.
        unsafe { vm_read64(u64::from(ea)) }
    }
    pub fn w64(ea: u32, v: u64) {
        // SAFETY: as `w8`.
        unsafe { vm_write64(u64::from(ea), v) }
    }
    pub fn w8(ea: u32, v: u8) {
        // SAFETY: the port's out-of-line store; it checks the address.
        unsafe { vm_write8(u64::from(ea), v) }
    }
    pub fn w16(ea: u32, v: u16) {
        // SAFETY: as `w8`.
        unsafe { vm_write16(u64::from(ea), v) }
    }
    pub fn w32(ea: u32, v: u32) {
        // SAFETY: as `w8`.
        unsafe { vm_write32(u64::from(ea), v) }
    }
    pub fn call(opd: u32, a: [u64; 8]) {
        // SAFETY: the hook the port installs at start (null until then).
        let f = unsafe { std::ptr::read(&raw const g_ps3_guest_caller) };
        if let Some(f) = f {
            // SAFETY: the hook's own contract: a guest descriptor and eight GPR values.
            unsafe { f(opd, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]) }
        }
    }
}

#[cfg(test)]
pub use imp::{CALLS, EVENTS, QUEUED, grow, reset, set_guest};

#[cfg(test)]
mod imp {
    //! The stand-in: 1 MiB of guest memory per test thread, and a log of guest calls.
    use std::cell::RefCell;

    const SIZE: usize = 1 << 20;
    type Guest = std::rc::Rc<dyn Fn(u32, [u64; 8])>;

    thread_local! {
        static MEM: RefCell<Vec<u8>> = RefCell::new(vec![0; SIZE]);
        static GUEST: RefCell<Option<Guest>> = const { RefCell::new(None) };
        pub static CALLS: RefCell<Vec<(u32, [u64; 8])>> = const { RefCell::new(Vec::new()) };
        pub static QUEUED: RefCell<Vec<(u32, [u64; 8])>> = const { RefCell::new(Vec::new()) };
        pub static EVENTS: RefCell<Vec<(i32, u32, u32)>> = const { RefCell::new(Vec::new()) };
    }

    /// Clears this thread's guest memory and call log.
    pub fn reset() {
        MEM.with_borrow_mut(|m| {
            m.clear();
            m.resize(SIZE, 0);
        });
        GUEST.set(None);
        CALLS.with_borrow_mut(Vec::clear);
        QUEUED.with_borrow_mut(Vec::clear);
        EVENTS.with_borrow_mut(Vec::clear);
    }

    /// Gives this thread guest memory up to `end`, until the next [`reset`].
    pub fn grow(end: usize) {
        MEM.with_borrow_mut(|m| m.resize(end.max(m.len()), 0));
    }

    pub fn r8(ea: u32) -> u8 {
        MEM.with_borrow(|m| m[ea as usize])
    }
    pub fn r32(ea: u32) -> u32 {
        MEM.with_borrow(|m| {
            let i = ea as usize;
            u32::from_be_bytes([m[i], m[i + 1], m[i + 2], m[i + 3]])
        })
    }
    pub fn r64(ea: u32) -> u64 {
        MEM.with_borrow(|m| {
            let mut b = [0; 8];
            b.copy_from_slice(&m[ea as usize..][..8]);
            u64::from_be_bytes(b)
        })
    }
    pub fn w64(ea: u32, v: u64) {
        MEM.with_borrow_mut(|m| m[ea as usize..][..8].copy_from_slice(&v.to_be_bytes()));
    }
    pub fn w8(ea: u32, v: u8) {
        MEM.with_borrow_mut(|m| m[ea as usize] = v);
    }
    pub fn w16(ea: u32, v: u16) {
        MEM.with_borrow_mut(|m| m[ea as usize..][..2].copy_from_slice(&v.to_be_bytes()));
    }
    pub fn w32(ea: u32, v: u32) {
        MEM.with_borrow_mut(|m| m[ea as usize..][..4].copy_from_slice(&v.to_be_bytes()));
    }
    /// The guest function the next calls run, until [`reset`].
    pub fn set_guest(f: impl Fn(u32, [u64; 8]) + 'static) {
        GUEST.set(Some(std::rc::Rc::new(f)));
    }

    pub fn call(opd: u32, a: [u64; 8]) {
        CALLS.with_borrow_mut(|c| c.push((opd, a)));
        let f = GUEST.with_borrow(Clone::clone);
        if let Some(f) = f {
            f(opd, a);
        }
    }
    pub fn queue(opd: u32, a: [u64; 8]) {
        QUEUED.with_borrow_mut(|c| c.push((opd, a)));
    }
    pub fn sysutil_broadcast(status: u32, param: u32) {
        EVENTS.with_borrow_mut(|c| c.extend((0..4).map(|slot| (slot, status, param))));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_of_every_length_and_alignment_round_trip() {
        let bytes: Vec<u8> = (1..=40).collect();
        for at in 0x100..0x108 {
            for n in 0..=bytes.len() {
                reset();
                write(at, &bytes[..n]);
                assert_eq!(read(at, n as u32), &bytes[..n]);
                assert_eq!((imp::r8(at - 1), imp::r8(at + n as u32)), (0, 0));
            }
        }
    }
}
