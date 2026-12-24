//! The C side of [`super::layout`] and [`super::decode`]: `rsx_texture_layout.h`'s functions under
//! their C names, for the draw engine and the backends while they are C. Nothing here panics
//! across the boundary.

// The exports are plain extern fns; const adds nothing at the boundary.
#![allow(clippy::missing_const_for_fn)]

use std::ffi::c_int;

use super::layout::{self, Layout, Level, MAX_LEVELS};

/// `void rsx_texture_layout(u32 rsx_fmt, u32 w, u32 h, rsx_tex_layout* out)`.
///
/// # Safety
///
/// `out` is null or points to a writable `rsx_tex_layout`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_texture_layout(rsx_fmt: u32, w: u32, h: u32, out: *mut Layout) {
    // SAFETY: the caller's contract.
    unsafe { rsx_texture_layout_pitched(rsx_fmt, w, h, 0, out) };
}

/// `void rsx_texture_layout_pitched(u32 rsx_fmt, u32 w, u32 h, u32 pitch, rsx_tex_layout* out)`.
///
/// # Safety
///
/// `out` is null or points to a writable `rsx_tex_layout`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_texture_layout_pitched(
    rsx_fmt: u32,
    w: u32,
    h: u32,
    pitch: u32,
    out: *mut Layout,
) {
    // SAFETY: the caller's contract.
    if let Some(o) = unsafe { out.as_mut() } {
        *o = Layout::new(rsx_fmt, w, h, pitch);
    }
}

/// `u32 rsx_texture_mip_chain(u32 rsx_fmt, u32 w, u32 h, u32 levels, u32 pitch, rsx_tex_level* out)`.
///
/// # Safety
///
/// `out` is null or points to `RSX_MAX_TEXTURE_LEVELS` writable `rsx_tex_level`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_texture_mip_chain(
    rsx_fmt: u32,
    w: u32,
    h: u32,
    levels: u32,
    pitch: u32,
    out: *mut Level,
) -> u32 {
    // SAFETY: the caller's contract: an array of MAX_LEVELS levels.
    unsafe { out.cast::<[Level; MAX_LEVELS]>().as_mut() }
        .map_or(0, |o| layout::mip_chain(rsx_fmt, w, h, levels, pitch, o))
}

/// `u32 rsx_texture_cube_face_stride(u32 rsx_fmt, u32 w, u32 h, u32 levels, u32 pitch)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_texture_cube_face_stride(
    rsx_fmt: u32,
    w: u32,
    h: u32,
    levels: u32,
    pitch: u32,
) -> u32 {
    layout::cube_face_stride(rsx_fmt, w, h, levels, pitch)
}

/// `u32 rsx_swizzle_offset(u32 x, u32 y, u32 log2w, u32 log2h)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_swizzle_offset(x: u32, y: u32, log2w: u32, log2h: u32) -> u32 {
    layout::swizzle_offset(x, y, log2w, log2h)
}

/// `u32 rsx_swizzle_offset_3d(u32 x, u32 y, u32 z, u32 log2w, u32 log2h, u32 log2d)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_swizzle_offset_3d(
    x: u32,
    y: u32,
    z: u32,
    log2w: u32,
    log2h: u32,
    log2d: u32,
) -> u32 {
    layout::swizzle_offset_3d(x, y, z, log2w, log2h, log2d)
}

/// `int rsx_texture_argb_is_rgba(void)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_texture_argb_is_rgba() -> c_int {
    c_int::from(super::argb_is_rgba())
}

/// `u8 rsx_texture_gamma_mask(u32 format, u32 control1, u32 filter, u32 address)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_texture_gamma_mask(
    format: u32,
    control1: u32,
    filter: u32,
    address: u32,
) -> u8 {
    layout::gamma_mask(format, control1, filter, address)
}

/// `u8 rsx_texture_expand_mask(u32 format, u32 control1, u32 filter, u32 address)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_texture_expand_mask(
    format: u32,
    control1: u32,
    filter: u32,
    address: u32,
) -> u8 {
    layout::expand_mask(format, control1, filter, address)
}

/// The bytes a decode of `w` x `h` with `tl` reads from the source and writes to a destination
/// `dst_pitch` apart: exactly the span of the texels it touches.
fn spans(tl: &Layout, w: u32, h: u32, dst_pitch: usize) -> Option<(usize, usize)> {
    let (w, h) = (w as usize, h as usize);
    let row = tl.row_bytes as usize;
    if tl.compressed != 0 {
        let rows = tl.rows as usize;
        if rows == 0 {
            return Some((0, 0));
        }
        return Some((rows * row, (rows - 1) * dst_pitch + row));
    }
    let (sbpp, dbpp) = (tl.bytes_per_texel as usize, tl.dst_bytes_per_texel as usize);
    let src = if tl.swizzled != 0 {
        let (l2w, l2h) = (layout::log2_ceil(w as u32), layout::log2_ceil(h as u32));
        // The highest offset is the last texel's: every bit of both coordinates set.
        layout::swizzle_offset(w as u32 - 1, h as u32 - 1, l2w, l2h) as usize * sbpp + sbpp
    } else {
        (h - 1) * row + w * sbpp
    };
    // Every format here decodes to at least its source size; R8 and R8G8 rows copy at it.
    let out = w * dbpp.max(sbpp);
    Some((src, (h - 1).checked_mul(dst_pitch)? + out))
}

/// `void rsx_texture_decode(void* dst, u32 dst_pitch, const u8* src, u32 w, u32 h,
/// const rsx_tex_layout* tl, int argb_as_rgba)`. A null pointer or an empty size does nothing.
///
/// # Safety
///
/// `tl` describes the source; `src` has the bytes it reads (one face, `tl->face_bytes` for a
/// whole image) and `dst` `dst_pitch` bytes for each row but the last plus one decoded row.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_texture_decode(
    dst: *mut u8,
    dst_pitch: u32,
    src: *const u8,
    w: u32,
    h: u32,
    tl: *const Layout,
    argb_as_rgba: c_int,
) {
    // SAFETY: the caller's contract.
    let Some(tl) = (unsafe { tl.as_ref() }) else {
        return;
    };
    if dst.is_null() || src.is_null() || w == 0 || h == 0 {
        return;
    }
    let pitch = dst_pitch as usize;
    let Some((sn, dn)) = spans(tl, w, h, pitch) else {
        return;
    };
    // SAFETY: the spans are what the decode touches, which the caller provides.
    let (s, d) = unsafe {
        (
            std::slice::from_raw_parts(src, sn),
            std::slice::from_raw_parts_mut(dst, dn),
        )
    };
    let tl = *tl;
    // The spans make every index in range; a panic would still be a bug, and must not unwind
    // into C.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        super::decode::decode(d, pitch, s, w, h, &tl, argb_as_rgba != 0);
    }));
}
