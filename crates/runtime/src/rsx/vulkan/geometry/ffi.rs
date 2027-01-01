//! The meshes, as the backend's table has them.

use super::{Gpu, close, kept, release, upload, with};
use crate::rsx::vulkan::batches;
use std::slice::from_raw_parts;

/// A mesh's handle, 0 when there is no room: its vertices and indices, or null, and their bytes.
///
/// # Safety
/// They have that many readable bytes.
pub unsafe fn keep(vertices: (*const u8, u32), indices: (*const u8, u32)) -> u32 {
    if !batches::are_open() || vertices.0.is_null() {
        return 0;
    }
    let [vertices, indices] = [vertices, indices].map(|(at, bytes)| {
        if at.is_null() {
            &[][..]
        } else {
            // SAFETY: the caller's contract.
            unsafe { from_raw_parts(at, bytes as usize) }
        }
    });
    upload(&Gpu, vertices, indices)
}

/// Its room is free once the GPU is done with it.
pub fn let_go(mesh: u32) {
    release(&Gpu, mesh, kept);
}

/// All of them, for a new level. No batch is open.
pub fn forget_all() {
    batches::reclaim();
    with(|g| g.reset(&Gpu));
}

/// The batches are closed.
pub fn close_all() {
    close(&Gpu);
}

/// The mesh's indices and how many, until it goes: null and 0 when it has none.
pub fn indices(mesh: u32) -> (*const u32, u32) {
    let found = with(|g| {
        let b = g.heap.lookup(mesh).filter(|b| b.ibytes != 0)?;
        let (chunk, at) = g.at(b.ioff)?;
        Some((
            chunk.at.cast::<u8>().wrapping_add(at as usize),
            b.ibytes / 4,
        ))
    });
    let (at, n) = found.flatten().unwrap_or((std::ptr::null_mut(), 0));
    (at.cast_const().cast(), n)
}
