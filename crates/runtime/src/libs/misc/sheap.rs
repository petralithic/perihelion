//! cellSheap (`cellSheap.c`): a bump allocator over a guest buffer the title supplies, with a
//! table of live blocks for `Free`.
//!
//! Change from the C: blocks are guest addresses throughout. The C handed the title a host
//! pointer (`vm_base + offset`), truncated to 32 bits by the HLE adapter, and compared the
//! guest's address against host pointers in `Free`, so no free ever matched.

#![allow(non_snake_case, reason = "the firmware's names")]

use super::super::rc;
use crate::hle::{CELL_OK, err, guest};
use std::sync::{Mutex, PoisonError};

const INVAL: i32 = err(0x8041_0401);
const NOMEM: i32 = err(0x8041_0402);
const ALIGN: i32 = err(0x8041_0403);
const HEAPS: usize = 8;
const BLOCKS: usize = 256;

struct Heap {
    base: u32,
    size: u32,
    align: u32,
    /// The bump offset from `base`.
    offset: u32,
    /// Live blocks: guest address and aligned size.
    blocks: Vec<(u32, u32)>,
}

static HEAPS_: Mutex<[Option<Heap>; HEAPS]> = Mutex::new([const { None }; HEAPS]);

fn heap<R>(handle: u32, f: impl FnOnce(&mut Heap) -> R) -> Option<R> {
    let mut t = HEAPS_.lock().unwrap_or_else(PoisonError::into_inner);
    t.get_mut(handle as usize).and_then(Option::as_mut).map(f)
}

/// `v` rounded up to `align`, a power of two; `None` past the 32-bit space.
const fn align_up(v: u32, align: u32) -> Option<u32> {
    match v.checked_add(align - 1) {
        Some(v) => Some(v & !(align - 1)),
        None => None,
    }
}

/// `CellSheapAttr` is `{ void* base; u32 size; u32 align; ... }` with a 4-byte guest pointer.
pub fn cellSheapInitialize(attr: u32, handle: u32) -> i32 {
    println!("[cellSheap] Initialize()");
    let (base, size, align) = if attr == 0 {
        (0, 0, 0)
    } else {
        (
            guest::r32(attr),
            guest::r32(attr.wrapping_add(4)),
            guest::r32(attr.wrapping_add(8)),
        )
    };
    // A buffer that runs past the 32-bit space is no buffer.
    if attr == 0 || handle == 0 || base == 0 || size == 0 || base.checked_add(size - 1).is_none() {
        return INVAL;
    }
    let align = if align == 0 { 16 } else { align };
    if !align.is_power_of_two() {
        return ALIGN;
    }
    let mut t = HEAPS_.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(i) = t.iter().position(Option::is_none) else {
        return NOMEM;
    };
    t[i] = Some(Heap {
        base,
        size,
        align,
        offset: 0,
        blocks: Vec::new(),
    });
    guest::w32(handle, i as u32);
    CELL_OK
}

pub fn cellSheapFinalize(handle: u32) -> i32 {
    println!("[cellSheap] Finalize({handle})");
    let mut t = HEAPS_.lock().unwrap_or_else(PoisonError::into_inner);
    match t.get_mut(handle as usize) {
        Some(h @ Some(_)) => {
            *h = None;
            CELL_OK
        }
        _ => INVAL,
    }
}

/// The block's guest address, or 0 when it does not fit or the table is full.
pub fn cellSheapAllocate(handle: u32, size: u32) -> u32 {
    heap(handle, |h| {
        let (Some(at), Some(len)) = (align_up(h.offset, h.align), align_up(size, h.align)) else {
            return 0;
        };
        if u64::from(at) + u64::from(len) > u64::from(h.size) || h.blocks.len() >= BLOCKS {
            return 0;
        }
        let ea = h.base + at;
        h.blocks.push((ea, len));
        h.offset = at + len;
        ea
    })
    .unwrap_or(0)
}

/// Forgets the block (the space is not reused: this is a bump allocator).
pub fn cellSheapFree(handle: u32, ptr: u32) -> i32 {
    rc(heap(handle, |h| {
        if ptr == 0 {
            return Err(INVAL);
        }
        let i = h.blocks.iter().position(|b| b.0 == ptr).ok_or(INVAL)?;
        h.blocks.remove(i);
        Ok(())
    })
    .unwrap_or(Err(INVAL)))
}

/// What is left past the bump offset.
pub fn cellSheapQueryMax(handle: u32, max_free: u32) -> i32 {
    rc(heap(handle, |h| {
        if max_free == 0 {
            return Err(INVAL);
        }
        let used = align_up(h.offset, h.align).unwrap_or(u32::MAX);
        guest::w32(max_free, h.size.saturating_sub(used));
        Ok(())
    })
    .unwrap_or(Err(INVAL)))
}

/// The same as `QueryMax` for a bump allocator.
pub fn cellSheapQueryFree(handle: u32, free_bytes: u32) -> i32 {
    cellSheapQueryMax(handle, free_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::guest::{r32, reset, w32};

    #[test]
    fn allocates_frees_and_queries_by_guest_address() {
        reset();
        assert_eq!(cellSheapInitialize(0, 0x10), INVAL);
        w32(0x100, 0x1_0000);
        w32(0x104, 0x100);
        w32(0x108, 3);
        assert_eq!(cellSheapInitialize(0x100, 0x10), ALIGN);
        w32(0x108, 0);
        assert_eq!(cellSheapInitialize(0x100, 0x10), CELL_OK);
        let h = r32(0x10);
        let a = cellSheapAllocate(h, 10);
        let b = cellSheapAllocate(h, 20);
        assert_eq!((a, b), (0x1_0000, 0x1_0010));
        assert_eq!(cellSheapQueryMax(h, 0x20), CELL_OK);
        assert_eq!(r32(0x20), 0x100 - 0x30);
        assert_eq!(cellSheapAllocate(h, 0x100), 0, "does not fit");
        assert_eq!(
            cellSheapAllocate(h, 0xFFFF_FFF8),
            0,
            "a size that wraps when rounded is not a block of no bytes"
        );
        assert_eq!(cellSheapFree(h, a), CELL_OK);
        assert_eq!(cellSheapFree(h, a), INVAL);
        assert_eq!(cellSheapFree(h, 0), INVAL);
        assert_eq!(cellSheapQueryFree(h, 0x24), CELL_OK);
        assert_eq!(r32(0x24), 0xD0);
        assert_eq!(cellSheapFinalize(h), CELL_OK);
        assert_eq!(cellSheapAllocate(h, 1), 0);
        assert_eq!(cellSheapFinalize(h), INVAL);
        w32(0x100, 0xFFFF_F000);
        w32(0x104, 0x2000);
        assert_eq!(
            cellSheapInitialize(0x100, 0x10),
            INVAL,
            "past the guest space"
        );
    }
}
