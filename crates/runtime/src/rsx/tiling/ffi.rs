//! The C side of [`super`]: `rsx_tiling.h`'s functions under their C names, replacing
//! ps3recomp's `libs/video/rsx_tiling.c` and the header's inline `rsx_tile_address`. Nothing
//! here panics.

use std::ffi::{c_int, c_void};

use super::{Guest, Tile};

/// `RSX_TILE_NO_ADDRESS`.
const NO_ADDRESS: u32 = u32::MAX;

/// `rsx_tiled_mem`: how a C client reaches guest memory.
#[repr(C)]
pub struct TiledMem {
    ptr: Option<unsafe extern "C" fn(*mut c_void, u32, u32, u32) -> *mut u8>,
    store: Option<unsafe extern "C" fn(*mut c_void, *mut u8, *const u8, u32)>,
    user: *mut c_void,
}

impl Guest for &TiledMem {
    #[inline]
    fn ptr(&mut self, location: u32, offset: u32, len: u32) -> Option<*mut u8> {
        let f = self.ptr?;
        // SAFETY: the C client's own callback with its own `user`.
        let p = unsafe { f(self.user, location, offset, len) };
        (!p.is_null()).then_some(p)
    }

    #[inline]
    unsafe fn store(&mut self, dst: *mut u8, src: *const u8, len: usize) {
        match self.store {
            // SAFETY: as the trait's contract; `len` is at most 32 or one IO page, a u32.
            #[allow(clippy::cast_possible_truncation)]
            Some(f) => unsafe { f(self.user, dst, src, len as u32) },
            // SAFETY: the trait's contract.
            None => unsafe { std::ptr::copy_nonoverlapping(src, dst, len) },
        }
    }
}

/// `u32 rsx_tile_address(const rsx_tile* t, u32 lin)`: where the RSX keeps the byte at linear
/// location offset `lin` of tile `t`, or `RSX_TILE_NO_ADDRESS`.
///
/// # Safety
///
/// `t` is null (no address) or points to a `rsx_tile`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_tile_address(t: *const Tile, lin: u32) -> u32 {
    // SAFETY: the caller's contract.
    unsafe { t.as_ref() }
        .and_then(|t| t.address(lin))
        .unwrap_or(NO_ADDRESS)
}

/// `void rsx_tiling_set(u32 index, u32 location, u32 offset, u32 size, u32 pitch, u32 bank)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_tiling_set(
    index: u32,
    location: u32,
    offset: u32,
    size: u32,
    pitch: u32,
    bank: u32,
) {
    super::set(index, location, offset, size, pitch, bank);
}

/// `int rsx_tiling_active(void)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_tiling_active() -> c_int {
    c_int::from(super::active())
}

/// `int rsx_tiling_find(u32 location, u32 offset, u32 len, rsx_tile* out)`: 1 and the tile in
/// `*out`, or 0.
///
/// # Safety
///
/// `out` is null or points to a writable `rsx_tile`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_tiling_find(
    location: u32,
    offset: u32,
    len: u32,
    out: *mut Tile,
) -> c_int {
    let Some(t) = super::find(location, offset, len) else {
        return 0;
    };
    // SAFETY: the caller's contract.
    if let Some(o) = unsafe { out.as_mut() } {
        *o = t;
    }
    1
}

/// `int rsx_tiling_footprint(u32 location, u32 offset, u32 len, u32* lo, u32* span)`.
///
/// # Safety
///
/// `lo` and `span` are null or point to writable `u32`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_tiling_footprint(
    location: u32,
    offset: u32,
    len: u32,
    lo: *mut u32,
    span: *mut u32,
) -> c_int {
    let (any, l, s) = super::footprint(location, offset, len);
    // SAFETY: the caller's contract.
    unsafe {
        if let Some(lo) = lo.as_mut() {
            *lo = l;
        }
        if let Some(span) = span.as_mut() {
            *span = s;
        }
    }
    c_int::from(any)
}

/// `int rsx_tiled_read(const rsx_tiled_mem* mem, u32 location, u32 offset, void* dst, u32 len)`.
///
/// # Safety
///
/// `mem` points to a `rsx_tiled_mem` whose callbacks honour [`Guest`]; `dst` has `len`
/// writable bytes that guest memory the copy reaches does not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_tiled_read(
    mem: *const TiledMem,
    location: u32,
    offset: u32,
    dst: *mut c_void,
    len: u32,
) -> c_int {
    // SAFETY: the caller's contract.
    let (Some(mut m), false) = (unsafe { mem.as_ref() }, dst.is_null() && len != 0) else {
        return 0;
    };
    // SAFETY: `dst` has `len` bytes.
    c_int::from(unsafe { super::copy(&mut m, location, offset, len, super::Dir::Read(dst.cast())) })
}

/// `int rsx_tiled_write(const rsx_tiled_mem* mem, u32 location, u32 offset, const void* src, u32 len)`.
///
/// # Safety
///
/// As [`rsx_tiled_read`], with `src` `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_tiled_write(
    mem: *const TiledMem,
    location: u32,
    offset: u32,
    src: *const c_void,
    len: u32,
) -> c_int {
    // SAFETY: the caller's contract.
    let (Some(mut m), false) = (unsafe { mem.as_ref() }, src.is_null() && len != 0) else {
        return 0;
    };
    // SAFETY: `src` has `len` bytes.
    c_int::from(unsafe {
        super::copy(&mut m, location, offset, len, super::Dir::Write(src.cast()))
    })
}
