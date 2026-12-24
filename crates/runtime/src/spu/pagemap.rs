//! The committed-page bitmap (ported from ps3recomp's `spu_vm_pagemap.c`): one bit per 64 KiB
//! page of the 4 GiB guest space, 8 KiB in all.
//!
//! The MFC engine's guard ([`super::mfc`]) tests these bits instead of asking the OS about each
//! transfer (the `VirtualQuery` version cost 94 CPU-seconds in a 50-second run). It is a
//! self-healing cache: a miss asks once and sets the bit, so a port that never seeds it is
//! correct, only slower on a page's first touch. A title whose demand-commit fault handler
//! seeds it declares `extern unsigned char g_vm_page_bitmap[65536 / 8]` and sets bits (an
//! atomic or, since SPU threads set bits too).

use std::sync::atomic::{AtomicU8, Ordering};

/// Bytes in the bitmap.
pub const BYTES: usize = 65_536 / 8;

/// `g_vm_page_bitmap`. Atomic bytes, so Rust and C threads may set bits concurrently; the
/// layout is C's `unsigned char[8192]`. Cache-line aligned on its own lines, as the C array
/// in `.bss` was, so the per-transfer bit test never shares a line with written statics.
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static g_vm_page_bitmap: Bitmap = Bitmap([const { AtomicU8::new(0) }; BYTES]);

/// The bitmap's storage: C sees `unsigned char[8192]`.
#[repr(C, align(128))]
pub struct Bitmap(pub [AtomicU8; BYTES]);

impl std::ops::Index<usize> for Bitmap {
    type Output = AtomicU8;
    fn index(&self, i: usize) -> &AtomicU8 {
        &self.0[i]
    }
}

/// Whether 64 KiB page `page` is known committed.
pub fn known(page: u32) -> bool {
    g_vm_page_bitmap[(page >> 3) as usize & (BYTES - 1)].load(Ordering::Relaxed) >> (page & 7) & 1
        != 0
}

/// Marks 64 KiB page `page` committed.
pub fn mark(page: u32) {
    g_vm_page_bitmap[(page >> 3) as usize & (BYTES - 1)]
        .fetch_or(1 << (page & 7), Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    #[test]
    fn mark_then_known() {
        assert!(!super::known(0xFFFF));
        super::mark(0xFFFF);
        assert!(super::known(0xFFFF));
        assert!(!super::known(0xFFFE));
    }
}
