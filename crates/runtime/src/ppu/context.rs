//! `ppu_context`: the register file every lifted PPU function takes.
//!
//! It is `runtime/ppu/ppu_context.h` and the lifter's copy in each generated
//! `ppu_recomp.h`. Lifted code is
//! generated per game and compiled against the C layout, so this mirror never changes it;
//! the offsets are asserted below.

use std::ffi::c_void;

/// One PPU thread's architectural state, laid out as the C struct.
#[repr(C, align(16))]
pub struct PpuContext {
    pub gpr: [u64; 32],
    pub fpr: [f64; 32],
    pub vr: [[u64; 2]; 32],
    pub cr: u32,
    pub lr: u64,
    pub ctr: u64,
    pub xer: u32,
    pub fpscr: u32,
    pub vscr: u32,
    pub cia: u64,
    pub thread_id: u64,
    /// The pending cross-fragment transfer (`void (*)(void*)`), drained by the caller.
    pub tramp: *mut c_void,
    pub resv_pad0: [u8; 120],
    pub reserve_addr: u64,
    pub reserve_value: u64,
    pub reserve_valid: i32,
    pub vrsave: u32,
    pub resv_pad1: [u8; 128],
}

const _: () = {
    use std::mem::{align_of, offset_of};
    assert!(offset_of!(PpuContext, fpr) == 256);
    assert!(offset_of!(PpuContext, vr) == 512);
    assert!(offset_of!(PpuContext, cr) == 1024);
    assert!(offset_of!(PpuContext, lr) == 1032);
    assert!(offset_of!(PpuContext, ctr) == 1040);
    assert!(offset_of!(PpuContext, xer) == 1048);
    assert!(offset_of!(PpuContext, cia) == 1064);
    assert!(offset_of!(PpuContext, thread_id) == 1072);
    // The pointer is 4 bytes in wasm32, so the reservation's offsets are for 64-bit hosts.
    #[cfg(target_pointer_width = "64")]
    {
        assert!(offset_of!(PpuContext, reserve_addr) == 1208);
        assert!(offset_of!(PpuContext, vrsave) == 1228);
        assert!(std::mem::size_of::<PpuContext>() == 1360);
    }
    assert!(align_of::<PpuContext>() == 16);
};

impl PpuContext {
    /// A zeroed context, for tests and scratch callers.
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            gpr: [0; 32],
            fpr: [0.0; 32],
            vr: [[0; 2]; 32],
            cr: 0,
            lr: 0,
            ctr: 0,
            xer: 0,
            fpscr: 0,
            vscr: 0,
            cia: 0,
            thread_id: 0,
            tramp: std::ptr::null_mut(),
            resv_pad0: [0; 120],
            reserve_addr: 0,
            reserve_value: 0,
            reserve_valid: 0,
            vrsave: 0,
            resv_pad1: [0; 128],
        }
    }

    /// Argument `n` (0-based, r3 + n) as a guest word.
    #[must_use]
    #[inline]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the low word is the argument"
    )]
    pub const fn arg32(&self, n: usize) -> u32 {
        self.gpr[3 + n] as u32
    }

    /// Argument `n` (0-based, r3 + n) as a doubleword.
    #[must_use]
    #[inline]
    pub const fn arg64(&self, n: usize) -> u64 {
        self.gpr[3 + n]
    }

    /// Floating-point argument `n` (0-based, f1 + n).
    #[must_use]
    #[inline]
    pub const fn argf(&self, n: usize) -> f64 {
        self.fpr[1 + n]
    }

    /// Sets r3 to a firmware return code, sign-extended as the PPC ABI returns an `s32`.
    #[inline]
    pub const fn ret_s32(&mut self, v: i32) {
        self.gpr[3] = (v as i64).cast_unsigned();
    }
}
