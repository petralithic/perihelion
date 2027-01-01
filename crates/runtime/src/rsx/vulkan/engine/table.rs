//! The engine that is open, with what is bound, for the draw engine's table ([`super::backend`]).

use super::Engine;
use super::bound::With;
use super::state::Table;
use super::stores::Stores;
use crate::rsx::vulkan::memory::{Memory, memory};
use crate::rsx::vulkan::{batches, device, layout};
use ash::vk;
use std::ptr::null_mut;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering::Relaxed};

/// The open one. The thread that draws has it alone.
static NOW: AtomicPtr<Table> = AtomicPtr::new(null_mut());

/// The last one opened reads a depth where it is. Set before a proxy's thread starts, which asks.
static WHOLE: AtomicBool = AtomicBool::new(false);

pub fn reads_whole() -> bool {
    WHOLE.load(Relaxed)
}

/// Null when none is open.
pub fn current() -> *mut Table {
    NOW.load(Relaxed)
}

pub fn is_open() -> bool {
    !current().is_null()
}

/// Opens one on the attached device, with the open layout: whether it could.
///
/// # Safety
/// What `with` has is the device's, and none is open.
pub unsafe fn open(with: With) -> bool {
    let engine = device().zip(memory()).and_then(|((d, _), m)| {
        let layout = layout::current()?;
        let stores = Stores::new(&m).ok()?;
        Some(Engine::new(d, with, layout, stores))
    });
    let Some(engine) = engine else { return false };
    WHOLE.store(engine.depth_in_place, Relaxed);
    if engine.depth_in_place {
        eprintln!(
            "[RSX vulkan] engine: depth snapshots read the whole depth in place (RSX_ZDIRECT=0: copy)"
        );
    }
    NOW.store(Box::into_raw(Box::new(Table::new(engine))), Relaxed);
    true
}

/// With everything it made, if one is open. The GPU is idle or will be waited for, and the batches are open.
///
/// # Safety
/// Nothing of it is in use.
pub unsafe fn close() {
    let t = NOW.swap(null_mut(), Relaxed);
    if !t.is_null() {
        // SAFETY: the caller's contract; it is `open`'s.
        unsafe { Box::from_raw(t) }.close();
    }
}

/// The open batch without an engine, and so without a pass, after everything before.
pub fn alone() -> Option<(Arc<Memory>, vk::CommandBuffer)> {
    let m = memory()?;
    if !batches::open() {
        return None;
    }
    let now = batches::recording()?;
    // SAFETY: it is being recorded, and no pass is open.
    unsafe { batches::barrier(m.device(), now.cmd) };
    Some((m, now.cmd))
}

/// # Safety
/// On the thread that draws, with nothing of the table in use: these are called by the draw engine, one after
/// another.
unsafe fn now<'a>() -> Option<&'a mut Table> {
    // SAFETY: the caller's contract; one that is there is live until `close`.
    unsafe { NOW.load(Relaxed).as_mut() }
}

/// Draws by what became of them since the last call.
///
/// # Safety
/// As [`now`]'s.
pub unsafe fn counts() -> [u64; 9] {
    // SAFETY: the caller's contract.
    unsafe { now() }.map_or([0; 9], Table::counts)
}

/// Draws that waited for whether something was seen since the last call, and those that were just made.
///
/// # Safety
/// As [`now`]'s.
pub unsafe fn waited() -> [u64; 2] {
    // SAFETY: the caller's contract.
    unsafe { now() }.map_or([0; 2], |t| {
        let v = &mut t.engine.visible;
        [&mut v.waited, &mut v.made].map(std::mem::take)
    })
}

/// One past the last index the pieces use, None when one isn't a range of the `there` are.
pub fn end_of(ranges: &[[u32; 2]], there: u32) -> Option<u32> {
    let mut end = 0;
    for [from, n] in ranges {
        end = end.max(from.checked_add(*n)?);
    }
    (end <= there).then_some(end)
}
