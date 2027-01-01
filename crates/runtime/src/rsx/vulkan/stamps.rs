//! Whether a handle still names what it did. A driver gives a destroyed view's, sampler's or buffer's handle to
//! a new one, so who keeps handles from batch to batch keeps each one's stamp too: it changes as the handle's
//! object is destroyed.

use ash::vk::Handle;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Handles share a place now and then, and then have a new stamp for nothing.
const PLACES: usize = 4096;
static STAMPS: [AtomicU32; PLACES] = [const { AtomicU32::new(0) }; PLACES];

fn place(raw: u64) -> &'static AtomicU32 {
    &STAMPS[(raw.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52) as usize % PLACES]
}

pub(super) fn of(handle: impl Handle) -> u32 {
    place(handle.as_raw()).load(Relaxed)
}

/// Said before its object is destroyed. Whoever gets the handle again from the driver sees it: the driver's
/// own lock orders the two.
pub(super) fn gone(handle: impl Handle) {
    let raw = handle.as_raw();
    if raw != 0 {
        place(raw).fetch_add(1, Relaxed);
    }
}
