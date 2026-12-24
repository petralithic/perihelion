//! The C names of [`super`] (`libs/video/rsx_fp_decompiler.h`) for the draw engine and the
//! backends, which are still C, and the texture-state globals they set around a decompile.
//!
//! The globals are atomics with the C types' layout, so the C side's plain stores and the
//! decompiler's loads meet in one place. The draw engine sets them, decompiles and clears them
//! again; two threads doing that at once still race, as they did in C, until the engine passes
//! them as [`super::TexState`].

#![allow(non_upper_case_globals, reason = "the C names")]
#![allow(
    clippy::missing_const_for_fn,
    reason = "extern C entry points; no caller is const"
)]

use std::ffi::{CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};

use super::{Options, ShadowDesc, TexState};

#[unsafe(no_mangle)]
pub static rsx_fp_cube_array_style: AtomicI32 = AtomicI32::new(0);
#[unsafe(no_mangle)]
pub static rsx_fp_shadow_mask: AtomicU32 = AtomicU32::new(0);
#[unsafe(no_mangle)]
pub static rsx_fp_shadow_func: [AtomicU8; 16] = [const { AtomicU8::new(0) }; 16];
#[unsafe(no_mangle)]
pub static rsx_fp_biased_mask: AtomicU32 = AtomicU32::new(0);
#[unsafe(no_mangle)]
pub static rsx_fp_gamma_mask: AtomicU64 = AtomicU64::new(0);
#[unsafe(no_mangle)]
pub static rsx_fp_srgb_out: AtomicI32 = AtomicI32::new(0);
#[unsafe(no_mangle)]
pub static rsx_fp_dynamic_tex: AtomicI32 = AtomicI32::new(0);
#[unsafe(no_mangle)]
pub static rsx_fp_tex3d_mask: AtomicU32 = AtomicU32::new(0);
#[unsafe(no_mangle)]
pub static rsx_fp_layered_mask: AtomicU32 = AtomicU32::new(0);
#[unsafe(no_mangle)]
pub static rsx_fp_msdf_mask: AtomicU32 = AtomicU32::new(0);
/// Non-finite inline constants replaced by 0 ([`super::sanitize`]).
#[unsafe(no_mangle)]
pub static g_rsx_fp_nonfinite_constants: AtomicU64 = AtomicU64::new(0);

/// The globals as they are now.
fn tex_state() -> TexState {
    TexState {
        cube_array: rsx_fp_cube_array_style.load(Relaxed) != 0,
        shadow_mask: rsx_fp_shadow_mask.load(Relaxed),
        shadow_func: std::array::from_fn(|i| rsx_fp_shadow_func[i].load(Relaxed)),
        biased_mask: rsx_fp_biased_mask.load(Relaxed),
        gamma_mask: rsx_fp_gamma_mask.load(Relaxed),
        srgb_out: rsx_fp_srgb_out.load(Relaxed) != 0,
        dynamic: rsx_fp_dynamic_tex.load(Relaxed) != 0,
        tex3d_mask: rsx_fp_tex3d_mask.load(Relaxed),
        layered_mask: rsx_fp_layered_mask.load(Relaxed),
        msdf_mask: rsx_fp_msdf_mask.load(Relaxed),
    }
}

/// `max_bytes` at `ucode` (empty for null).
///
/// # Safety
///
/// `ucode` is null or holds `max_bytes` readable bytes.
unsafe fn code<'a>(ucode: *const u8, max_bytes: u32) -> &'a [u8] {
    if ucode.is_null() {
        &[]
    } else {
        // SAFETY: the caller's contract.
        unsafe { std::slice::from_raw_parts(ucode, max_bytes as usize) }
    }
}

/// The NUL-terminated text in the `cap` bytes at `p`, or None (null, no NUL there, not UTF-8).
///
/// # Safety
///
/// `p` is null or points to `cap` readable bytes.
unsafe fn text<'a>(p: *const c_char, cap: usize) -> Option<&'a str> {
    if p.is_null() || cap == 0 {
        return None;
    }
    // SAFETY: the caller's contract.
    let b = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), cap) };
    let n = b.iter().position(|&c| c == 0)?;
    std::str::from_utf8(&b[..n]).ok()
}

/// `s` and its NUL into the `cap` bytes at `out`, or false when it does not fit.
///
/// # Safety
///
/// `out` points to `cap` writable bytes.
unsafe fn put(s: &str, out: *mut c_char, cap: usize) -> bool {
    if s.len() >= cap {
        return false;
    }
    // SAFETY: `s.len() + 1 <= cap` writable bytes at `out`.
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), out.cast::<u8>(), s.len());
        out.add(s.len()).write(0);
    }
    true
}

/// `int rsx_fp_*_ex(...)`: every decompile entry point.
///
/// # Safety
///
/// `ucode` holds `max_bytes` readable bytes, `out` `out_size` writable bytes; `shadow`,
/// `gamma` and `expand` are null or point to 16 entries; `count` is null or writable.
#[allow(clippy::too_many_arguments, reason = "the C entry points' parameters")]
unsafe fn run(
    ucode: *const u8,
    max_bytes: u32,
    ctrl: u32,
    cube_mask: u32,
    vol_mask: u32,
    buffered: bool,
    shadow: *const ShadowDesc,
    gamma: *const u8,
    expand: *const u8,
    out: *mut c_char,
    out_size: u32,
    count: *mut u32,
) -> c_int {
    if ucode.is_null() || out.is_null() || out_size == 0 {
        return -1;
    }
    // SAFETY: the caller's contract: null or 16 entries each.
    let (shadow, gamma, expand) = unsafe {
        (
            shadow.cast::<[ShadowDesc; 16]>().as_ref(),
            gamma.cast::<[u8; 16]>().as_ref(),
            expand.cast::<[u8; 16]>().as_ref(),
        )
    };
    let o = Options {
        ctrl,
        cube_mask,
        vol_mask,
        buffered,
        shadow,
        gamma,
        expand,
        tex: tex_state(),
        cap: out_size as usize,
    };
    // SAFETY: the caller's contract.
    let code = unsafe { code(ucode, max_bytes) };
    let r = catch_unwind(AssertUnwindSafe(|| super::decompile(code, &o)));
    let (n, constants) = match r {
        Ok(Ok(s)) => {
            // SAFETY: `out_size` writable bytes; `decompile` checked the text fits.
            let ok = unsafe { put(&s.hlsl, out, out_size as usize) };
            (if ok { s.instrs } else { -1 }, Some(s.constants))
        }
        Ok(Err(e)) => (-1, e.constants),
        Err(_) => (-1, None),
    };
    if n < 0 {
        // SAFETY: `out_size >= 1` writable bytes.
        unsafe { out.write(0) };
    }
    if let Some(c) = constants
        && !count.is_null()
    {
        // SAFETY: the caller's contract: writable when not null.
        unsafe { count.write(c) };
    }
    n
}

/// `int rsx_fp_decompile(const u8* ucode, u32 max_bytes, u32 ctrl, char* out, u32 out_size)`.
///
/// # Safety
///
/// As [`run`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_decompile(
    ucode: *const u8,
    max_bytes: u32,
    ctrl: u32,
    out: *mut c_char,
    out_size: u32,
) -> c_int {
    // SAFETY: the caller's contract.
    unsafe {
        run(
            ucode,
            max_bytes,
            ctrl,
            0,
            0,
            false,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            out,
            out_size,
            std::ptr::null_mut(),
        )
    }
}

/// `int rsx_fp_decompile_ex(..., u32 tex_cube_mask, char* out, u32 out_size)`.
///
/// # Safety
///
/// As [`run`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_decompile_ex(
    ucode: *const u8,
    max_bytes: u32,
    ctrl: u32,
    cube: u32,
    out: *mut c_char,
    out_size: u32,
) -> c_int {
    // SAFETY: the caller's contract.
    unsafe {
        run(
            ucode,
            max_bytes,
            ctrl,
            cube,
            0,
            false,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            out,
            out_size,
            std::ptr::null_mut(),
        )
    }
}

/// `int rsx_fp_decompile_buffered_ex(..., u32 tex_cube_mask, char* out, u32 out_size,
/// u32* out_constant_count)`.
///
/// # Safety
///
/// As [`run`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_decompile_buffered_ex(
    ucode: *const u8,
    max_bytes: u32,
    ctrl: u32,
    cube: u32,
    out: *mut c_char,
    out_size: u32,
    count: *mut u32,
) -> c_int {
    // SAFETY: the caller's contract.
    unsafe {
        run(
            ucode,
            max_bytes,
            ctrl,
            cube,
            0,
            true,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            out,
            out_size,
            count,
        )
    }
}

/// `int rsx_fp_decompile_buffered_shadow_ex(..., const rsx_fp_shadow_desc shadow[16], ...)`.
///
/// # Safety
///
/// As [`run`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_decompile_buffered_shadow_ex(
    ucode: *const u8,
    max_bytes: u32,
    ctrl: u32,
    cube: u32,
    shadow: *const ShadowDesc,
    out: *mut c_char,
    out_size: u32,
    count: *mut u32,
) -> c_int {
    // SAFETY: the caller's contract.
    unsafe {
        run(
            ucode,
            max_bytes,
            ctrl,
            cube,
            0,
            true,
            shadow,
            std::ptr::null(),
            std::ptr::null(),
            out,
            out_size,
            count,
        )
    }
}

/// `int rsx_fp_decompile_buffered_color_ex(..., const u8 gamma_masks[16], ...)`.
///
/// # Safety
///
/// As [`run`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_decompile_buffered_color_ex(
    ucode: *const u8,
    max_bytes: u32,
    ctrl: u32,
    cube: u32,
    gamma: *const u8,
    out: *mut c_char,
    out_size: u32,
    count: *mut u32,
) -> c_int {
    // SAFETY: the caller's contract.
    unsafe {
        run(
            ucode,
            max_bytes,
            ctrl,
            cube,
            0,
            true,
            std::ptr::null(),
            gamma,
            std::ptr::null(),
            out,
            out_size,
            count,
        )
    }
}

/// `int rsx_fp_decompile_buffered_shadow_color_ex(..., shadow, gamma_masks, ...)`.
///
/// # Safety
///
/// As [`run`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_decompile_buffered_shadow_color_ex(
    ucode: *const u8,
    max_bytes: u32,
    ctrl: u32,
    cube: u32,
    shadow: *const ShadowDesc,
    gamma: *const u8,
    out: *mut c_char,
    out_size: u32,
    count: *mut u32,
) -> c_int {
    // SAFETY: the caller's contract.
    unsafe {
        run(
            ucode,
            max_bytes,
            ctrl,
            cube,
            0,
            true,
            shadow,
            gamma,
            std::ptr::null(),
            out,
            out_size,
            count,
        )
    }
}

/// `int rsx_fp_decompile_buffered_shadow_color_expand_vol_ex(..., u32 tex_cube_mask,
/// u32 tex_vol_mask, shadow, gamma_masks, expand_masks, ...)`.
///
/// # Safety
///
/// As [`run`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_decompile_buffered_shadow_color_expand_vol_ex(
    ucode: *const u8,
    max_bytes: u32,
    ctrl: u32,
    cube: u32,
    vol: u32,
    shadow: *const ShadowDesc,
    gamma: *const u8,
    expand: *const u8,
    out: *mut c_char,
    out_size: u32,
    count: *mut u32,
) -> c_int {
    // SAFETY: the caller's contract.
    unsafe {
        run(
            ucode, max_bytes, ctrl, cube, vol, true, shadow, gamma, expand, out, out_size, count,
        )
    }
}

/// `u32 rsx_fp_read_word(const u8* p)`.
///
/// # Safety
///
/// `p` points to 4 readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_read_word(p: *const u8) -> u32 {
    // SAFETY: the caller's contract.
    super::read_word(unsafe { std::slice::from_raw_parts(p, 4) })
}

/// `u32 rsx_fp_program_size(const u8* ucode, u32 max_bytes)`.
///
/// # Safety
///
/// `ucode` is null or holds `max_bytes` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_program_size(ucode: *const u8, max_bytes: u32) -> u32 {
    // SAFETY: the caller's contract.
    super::program_size(unsafe { code(ucode, max_bytes) })
}

/// `u32 rsx_fp_sanitize_constant_word(u32 w)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fp_sanitize_constant_word(w: u32) -> u32 {
    super::sanitize(w)
}

/// `rsx_fp_constant_block`.
#[repr(C)]
pub struct ConstantBlock {
    count: u32,
    values: [[u32; 4]; super::MAX_CONSTANTS],
}

/// `int rsx_fp_collect_constants(const u8* ucode, u32 max_bytes, rsx_fp_constant_block* out)`.
///
/// # Safety
///
/// `ucode` is null or holds `max_bytes` readable bytes; `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_collect_constants(
    ucode: *const u8,
    max_bytes: u32,
    out: *mut ConstantBlock,
) -> c_int {
    // SAFETY: the caller's contract.
    let Some(out) = (unsafe { out.as_mut() }) else {
        return -1;
    };
    if ucode.is_null() {
        return -1;
    }
    out.count = 0;
    // SAFETY: the caller's contract.
    let Some(k) = super::constants(unsafe { code(ucode, max_bytes) }) else {
        return -1;
    };
    out.values[..k.len()].copy_from_slice(&k);
    out.count = k.len() as u32;
    k.len() as c_int
}

/// `u32 rsx_fp_texture_mask(const u8* ucode, u32 max_bytes)`.
///
/// # Safety
///
/// `ucode` is null or holds `max_bytes` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_texture_mask(ucode: *const u8, max_bytes: u32) -> u32 {
    if ucode.is_null() {
        return 0xFFFF;
    }
    // SAFETY: the caller's contract.
    super::texture_mask(unsafe { code(ucode, max_bytes) })
}

/// `u64 rsx_fp_structural_hash(const u8* ucode, u32 max_bytes, u64 seed)`.
///
/// # Safety
///
/// `ucode` is null or holds `max_bytes` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_structural_hash(
    ucode: *const u8,
    max_bytes: u32,
    seed: u64,
) -> u64 {
    if ucode.is_null() {
        return 0;
    }
    // SAFETY: the caller's contract.
    super::structural_hash(unsafe { code(ucode, max_bytes) }, seed)
}

/// `void rsx_fp_shadow_desc_from_texture(rsx_fp_shadow_desc* out, u32 format, u32 dimension,
/// u32 cube, u32 mips, u32 filter, u32 address, u32 control0)`.
///
/// # Safety
///
/// `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_shadow_desc_from_texture(
    out: *mut ShadowDesc,
    format: u32,
    dimension: u32,
    cube: u32,
    mips: u32,
    filter: u32,
    address: u32,
    control0: u32,
) {
    if !out.is_null() {
        // SAFETY: the caller's contract.
        unsafe {
            out.write(ShadowDesc::from_texture(
                format, dimension, cube, mips, filter, address, control0,
            ));
        }
    }
}

/// `u32 rsx_fp_texture_units(const u8* ucode, u32 max_bytes)`.
///
/// # Safety
///
/// `ucode` is null or holds `max_bytes` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_texture_units(ucode: *const u8, max_bytes: u32) -> u32 {
    // SAFETY: the caller's contract.
    super::texture_units(unsafe { code(ucode, max_bytes) })
}

/// `u32 rsx_fp_texture_gamma_units(const u8* ucode, u32 max_bytes, const u8 gamma_masks[16])`.
///
/// # Safety
///
/// `ucode` is null or holds `max_bytes` readable bytes; `masks` is null or 16 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_texture_gamma_units(
    ucode: *const u8,
    max_bytes: u32,
    masks: *const u8,
) -> u32 {
    // SAFETY: the caller's contract.
    match unsafe { masks.cast::<[u8; 16]>().as_ref() } {
        // SAFETY: the caller's contract.
        Some(m) if !ucode.is_null() => super::gamma_units(unsafe { code(ucode, max_bytes) }, m),
        _ => 0,
    }
}

/// `u32 rsx_fp_texture_expand_units(const u8* ucode, u32 max_bytes, const u8 expand_masks[16])`.
///
/// # Safety
///
/// As [`rsx_fp_texture_gamma_units`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_texture_expand_units(
    ucode: *const u8,
    max_bytes: u32,
    masks: *const u8,
) -> u32 {
    // SAFETY: the caller's contract.
    match unsafe { masks.cast::<[u8; 16]>().as_ref() } {
        // SAFETY: the caller's contract.
        Some(m) if !ucode.is_null() => super::expand_units(unsafe { code(ucode, max_bytes) }, m),
        _ => 0,
    }
}

/// `u32 rsx_fp_texture_bx2_units(const u8* ucode, u32 max_bytes)`.
///
/// # Safety
///
/// `ucode` is null or holds `max_bytes` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_texture_bx2_units(ucode: *const u8, max_bytes: u32) -> u32 {
    // SAFETY: the caller's contract.
    super::bx2_units(unsafe { code(ucode, max_bytes) })
}

/// `float rsx_fp_alpha_ref(u32 raw, u32 surface_color_format)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fp_alpha_ref(raw: u32, surface_color_format: u32) -> f32 {
    super::alpha_ref(raw, surface_color_format)
}

/// `float rsx_fp_alpha_scale(u32 surface_color_format)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fp_alpha_scale(surface_color_format: u32) -> f32 {
    super::alpha_scale(surface_color_format)
}

/// `int rsx_fp_srgb_output_enabled(u32 packer, u32 ctrl, u32 color_format)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fp_srgb_output_enabled(packer: u32, ctrl: u32, color_format: u32) -> c_int {
    c_int::from(super::srgb_output_enabled(packer, ctrl, color_format))
}

/// A pass's result written back: 1, 0 when nothing changed, -1 (unchanged) on failure or
/// when it does not fit.
///
/// # Safety
///
/// `hlsl` points to `cap` writable bytes.
unsafe fn apply(r: super::post::Patched, hlsl: *mut c_char, cap: usize) -> c_int {
    match r {
        Ok(None) => 0,
        // SAFETY: the caller's contract.
        Ok(Some(s)) if unsafe { put(&s, hlsl, cap) } => 1,
        _ => -1,
    }
}

/// True for an alpha function that tests (not ALWAYS or out of range).
fn tests_alpha(func: u32) -> bool {
    (0x200..0x207).contains(&func)
}

/// `int rsx_fp_apply_alpha_test(char* hlsl, u32 out_size, u32 func, float ref)`.
///
/// # Safety
///
/// `hlsl` is null or a NUL-terminated string in `out_size` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_apply_alpha_test(
    hlsl: *mut c_char,
    out_size: u32,
    func: u32,
    reference: f32,
) -> c_int {
    if hlsl.is_null() || out_size == 0 {
        return -1;
    }
    if !tests_alpha(func) {
        return 0;
    }
    let cap = out_size as usize;
    // SAFETY: the caller's contract.
    let Some(t) = (unsafe { text(hlsl, cap) }) else {
        return -1;
    };
    let r = super::alpha_test(t, func, reference);
    // SAFETY: the caller's contract.
    unsafe { apply(r, hlsl, cap) }
}

/// `int rsx_fp_apply_alpha_test_buffered(char* hlsl, u32 out_size, u32 func)`.
///
/// # Safety
///
/// As [`rsx_fp_apply_alpha_test`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_apply_alpha_test_buffered(
    hlsl: *mut c_char,
    out_size: u32,
    func: u32,
) -> c_int {
    if hlsl.is_null() || out_size == 0 {
        return -1;
    }
    if !tests_alpha(func) {
        return 0;
    }
    let cap = out_size as usize;
    // SAFETY: the caller's contract.
    let Some(t) = (unsafe { text(hlsl, cap) }) else {
        return -1;
    };
    let r = super::alpha_test_buffered(t, func);
    // SAFETY: the caller's contract.
    unsafe { apply(r, hlsl, cap) }
}

/// `int rsx_fp_apply_depth_bounds(char* hlsl, u32 capacity, u32 unit)`.
///
/// # Safety
///
/// As [`rsx_fp_apply_alpha_test`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_apply_depth_bounds(
    hlsl: *mut c_char,
    capacity: u32,
    unit: u32,
) -> c_int {
    let cap = capacity as usize;
    // SAFETY: the caller's contract.
    let Some(t) = (unsafe { text(hlsl, cap) }) else {
        return -1;
    };
    let r = super::depth_bounds(t, unit).map(Some);
    // SAFETY: the caller's contract.
    unsafe { apply(r, hlsl, cap) }
}

/// `int rsx_fp_apply_unnorm_scale(char* hlsl, u32 hlsl_size, u32 unnorm_mask,
/// const u32 dim[][3], u32 cube_mask, u32 volume_mask)`: the call sites scaled, or -1
/// (unchanged) when the result does not fit.
///
/// # Safety
///
/// `hlsl` as [`rsx_fp_apply_alpha_test`]; `dim` is null or 16 entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_apply_unnorm_scale(
    hlsl: *mut c_char,
    hlsl_size: u32,
    mask: u32,
    dim: *const [u32; 3],
    cube_mask: u32,
    volume_mask: u32,
) -> c_int {
    if hlsl.is_null() || mask == 0 {
        return 0;
    }
    let cap = hlsl_size as usize;
    // SAFETY: the caller's contract.
    let Some(t) = (unsafe { text(hlsl, cap) }) else {
        return -1;
    };
    // SAFETY: the caller's contract: null or 16 entries.
    let dim = unsafe { dim.cast::<[[u32; 3]; 16]>().as_ref() };
    let (s, n) = super::unnorm_scale(t, mask, dim, cube_mask, volume_mask);
    if n == 0 {
        return 0;
    }
    // SAFETY: the caller's contract.
    if unsafe { put(&s, hlsl, cap) } {
        n as c_int
    } else {
        -1
    }
}

/// `int rsx_fp_apply_wpos_grid(char* hlsl, u32 capacity, u32 sx, u32 sy)`.
///
/// # Safety
///
/// As [`rsx_fp_apply_alpha_test`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_apply_wpos_grid(
    hlsl: *mut c_char,
    capacity: u32,
    sx: u32,
    sy: u32,
) -> c_int {
    if hlsl.is_null() || capacity == 0 || sx == 0 || sy == 0 {
        return -1;
    }
    if sx == 1 && sy == 1 {
        return 0;
    }
    let cap = capacity as usize;
    // SAFETY: the caller's contract.
    let Some(t) = (unsafe { text(hlsl, cap) }) else {
        return -1;
    };
    let r = super::wpos_grid(t, sx, sy);
    // SAFETY: the caller's contract.
    unsafe { apply(r, hlsl, cap) }
}

/// `int rsx_fp_apply_srgb_output(char* hlsl, u32 capacity)`.
///
/// # Safety
///
/// As [`rsx_fp_apply_alpha_test`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_apply_srgb_output(hlsl: *mut c_char, capacity: u32) -> c_int {
    let cap = capacity as usize;
    // SAFETY: the caller's contract.
    let Some(t) = (unsafe { text(hlsl, cap) }) else {
        return -1;
    };
    let r = super::srgb_output(t).map(Some);
    // SAFETY: the caller's contract.
    unsafe { apply(r, hlsl, cap) }
}

/// `const char* rsx_fp_opcode_name(u32 opcode)`: a static string.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fp_opcode_name(op: u32) -> *const c_char {
    static NAMES: OnceLock<Vec<CString>> = OnceLock::new();
    let names = NAMES.get_or_init(|| {
        (0..65)
            .map(|o| CString::new(super::opcode_name(o)).unwrap_or_default())
            .collect()
    });
    names
        .get(op.min(64) as usize)
        .map_or(c"?".as_ptr(), |c| c.as_ptr())
}

const _: () = assert!(std::mem::size_of::<ShadowDesc>() == 4);
const _: () = assert!(std::mem::size_of::<ConstantBlock>() == 4 + 2048 * 16);
