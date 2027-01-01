//! The host's rounding mode while SPU code runs: toward zero, with denormals as zero, as the SPU's
//! single precision has it. The lifted code's helpers (`spu_helpers.h`) then use the host's own
//! arithmetic. A run can be on a thread that also runs PPU code, which has to get its mode back.
//!
//! Ported from ps3recomp's `runtime/spu/spu_channels.c`, MIT, see CREDITS.md.

use std::ffi::c_void;
use std::hint::black_box;
use std::sync::OnceLock;
use std::sync::atomic::AtomicPtr;

/// The mode to put back.
#[must_use]
pub struct Outer(Option<u64>);

/// `SPU_FLOAT_RZ=0` leaves the host's mode alone, and the helpers compute in integers.
fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SPU_FLOAT_RZ").map_or(true, |v| v != "0"))
}

/// On x86, `spu_helpers.h` keeps a thread-local copy of whether the mode is on, because reading
/// the register is slow there. That is C's to write: lifted code puts the function that does here
/// before `main`. Null without lifted code that wants it.
#[unsafe(no_mangle)]
pub static g_spu_float_flag: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

/// Switches this thread to the SPU's mode. The compiler doesn't model the switch, so the callers
/// do no arithmetic of their own until [`leave`].
pub fn enter() -> Outer {
    if !wanted() {
        return Outer(None);
    }
    let old = host::get();
    // Inside another run, whose end restores it.
    if host::is_spu(old) {
        return Outer(None);
    }
    host::set(host::SPU);
    host::flag(true);
    Outer(Some(old))
}

pub fn leave(outer: &Outer) {
    if let Some(old) = outer.0 {
        host::flag(false);
        host::set(old);
    }
}

/// `f(x)` in the mode the host starts threads with, which rounds to nearest.
pub fn ordinary<X, R>(f: fn(X) -> R, x: X) -> R {
    let mode = host::get();
    if host::is_ordinary(mode) {
        return f(x);
    }
    // The compiler doesn't model the switch, and mustn't move the arithmetic over it.
    host::set(host::ORDINARY);
    let r = black_box(black_box(f)(black_box(x)));
    host::set(mode);
    r
}

#[cfg(target_arch = "aarch64")]
mod host {
    pub const ORDINARY: u64 = 0;
    pub const fn is_ordinary(v: u64) -> bool {
        v == ORDINARY
    }
    /// Round toward zero (bits 22 and 23), and denormals as zero (24).
    pub const SPU: u64 = 0x01C0_0000;

    pub const fn is_spu(v: u64) -> bool {
        v == SPU
    }

    pub fn get() -> u64 {
        let v;
        // SAFETY: reads a control register.
        unsafe { core::arch::asm!("mrs {}, fpcr", out(reg) v, options(nomem, nostack)) };
        v
    }

    pub fn set(v: u64) {
        // SAFETY: this thread's rounding mode, which `leave` puts back.
        unsafe { core::arch::asm!("msr fpcr, {}", in(reg) v, options(nostack)) };
    }

    pub const fn flag(_: bool) {}
}

#[cfg(target_arch = "x86_64")]
mod host {
    use std::ffi::c_int;
    use std::sync::atomic::Ordering;

    /// Every exception masked, results flushed to zero, round toward zero, denormal operands as
    /// zero.
    pub const SPU: u64 = 0xFFC0;
    /// The exception flags, which any operation may set.
    const FLAGS: u64 = 0x3F;
    /// Every exception masked.
    pub const ORDINARY: u64 = 0x1F80;

    pub const fn is_ordinary(v: u64) -> bool {
        v & !FLAGS == ORDINARY
    }

    pub const fn is_spu(v: u64) -> bool {
        v & !FLAGS == SPU
    }

    pub fn get() -> u64 {
        let mut v = 0_u32;
        // SAFETY: stores a control register to `v`.
        unsafe {
            core::arch::asm!("stmxcsr [{}]", in(reg) &raw mut v, options(nostack, preserves_flags));
        }
        v.into()
    }

    pub fn set(v: u64) {
        let v = v as u32;
        // SAFETY: this thread's rounding mode, which `leave` puts back; no reserved bit is set.
        unsafe {
            core::arch::asm!("ldmxcsr [{}]", in(reg) &raw const v, options(nostack, preserves_flags));
        }
    }

    pub fn flag(on: bool) {
        let f = super::g_spu_float_flag.load(Ordering::Acquire);
        if !f.is_null() {
            // SAFETY: the `void (*)(int)` of `spu_helpers.h`.
            unsafe {
                std::mem::transmute::<*mut std::ffi::c_void, unsafe extern "C" fn(c_int)>(f)(
                    on.into(),
                );
            }
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod host {
    pub const SPU: u64 = 0;
    pub const ORDINARY: u64 = 0;
    pub const fn is_ordinary(_: u64) -> bool {
        true
    }
    /// Nothing to switch.
    pub const fn is_spu(_: u64) -> bool {
        true
    }
    pub const fn get() -> u64 {
        0
    }
    pub const fn set(_: u64) {}
    pub const fn flag(_: bool) {}
}

#[cfg(test)]
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn a_nested_run_leaves_the_mode_to_the_outer_one() {
        std::thread::spawn(|| {
            let before = host::get();
            assert!(!host::is_spu(before));
            let outer = enter();
            assert!(host::is_spu(host::get()));
            let inner = enter();
            leave(&inner);
            assert!(host::is_spu(host::get()));
            leave(&outer);
            assert!(!host::is_spu(host::get()));
        })
        .join()
        .unwrap();
    }
}
