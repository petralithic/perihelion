//! The C names of [`super`] (`libs/video/rsx_vp_decompiler.h`) for the draw engine and the
//! backends, which are still C.

use std::ffi::{CStr, c_char, c_int};

use super::{BRANCH, Options};

/// `max_bytes` of microcode at `ucode` (empty when null).
///
/// # Safety
///
/// `ucode` is null or holds `max_bytes` readable bytes.
const unsafe fn code<'a>(ucode: *const u8, max_bytes: u32) -> &'a [u8] {
    if ucode.is_null() {
        &[]
    } else {
        // SAFETY: the caller's contract.
        unsafe { std::slice::from_raw_parts(ucode, max_bytes as usize) }
    }
}

/// `text` into `out` with its NUL, or false when it does not fit `out_size`.
///
/// # Safety
///
/// `out` holds `out_size` writable bytes.
const unsafe fn put(text: &str, out: *mut c_char, out_size: u32) -> bool {
    if text.len() + 1 > out_size as usize {
        return false;
    }
    // SAFETY: `text.len() + 1 <= out_size` bytes at `out`.
    unsafe {
        std::ptr::copy_nonoverlapping(text.as_ptr(), out.cast(), text.len());
        out.add(text.len()).write(0);
    }
    true
}

/// `u32 rsx_vp_program_size_instrs(const u8* ucode, u32 max_bytes)`.
///
/// # Safety
///
/// `ucode` is null or holds `max_bytes` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vp_program_size_instrs(ucode: *const u8, max_bytes: u32) -> u32 {
    // SAFETY: the caller's contract.
    super::program_size(unsafe { code(ucode, max_bytes) })
}

/// `int rsx_vp_uses_branch_bits(const u8* ucode, u32 max_bytes)`.
///
/// # Safety
///
/// `ucode` is null or holds `max_bytes` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vp_uses_branch_bits(ucode: *const u8, max_bytes: u32) -> c_int {
    // SAFETY: the caller's contract.
    c_int::from(super::uses_branch_bits(unsafe { code(ucode, max_bytes) }))
}

/// `void rsx_vp_set_branch_bits(u32 bits)`: for the next decompiles on this thread.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_vp_set_branch_bits(bits: u32) {
    BRANCH.with(|b| b.set((b.get().0, bits)));
}

/// `rsx_vp_input_analysis`.
#[repr(C)]
pub struct InputAnalysis {
    input_mask: u32,
    exact: c_int,
}

/// `int rsx_vp_analyze_inputs(const u8* ucode, u32 max_bytes, rsx_vp_input_analysis* a)`:
/// the instruction count, or -1 (all inputs, inexact) when no instruction ends the program
/// or `ucode` is null; `analysis` is written either way.
///
/// # Safety
///
/// `ucode` is null or holds `max_bytes` readable bytes; `analysis` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vp_analyze_inputs(
    ucode: *const u8,
    max_bytes: u32,
    analysis: *mut InputAnalysis,
) -> c_int {
    // SAFETY: the caller's contract.
    let Some(a) = (unsafe { analysis.as_mut() }) else {
        return -1;
    };
    // SAFETY: the caller's contract (a null `ucode` is an empty program: all inputs, inexact).
    let (input_mask, exact, n) = super::analyze_inputs(unsafe { code(ucode, max_bytes) })
        .map_or((0xFFFF, false, -1), |(m, e, n)| (m, e, n as c_int));
    *a = InputAnalysis {
        input_mask,
        exact: c_int::from(exact),
    };
    n
}

/// The three decompile entry points: the instruction count, or -1 on a missing pointer, an
/// `out_size` under 256, or text that does not fit.
///
/// # Safety
///
/// `ucode` holds `max_bytes` readable bytes, `out` `out_size` writable bytes.
unsafe fn decompile(
    ucode: *const u8,
    max_bytes: u32,
    vtex_mask: u32,
    inputs: Option<u32>,
    out: *mut c_char,
    out_size: u32,
) -> c_int {
    if ucode.is_null() || out.is_null() || out_size < 256 {
        return -1;
    }
    let (branch_base, branch_bits) = BRANCH.with(std::cell::Cell::get);
    let o = Options {
        vtex_mask,
        inputs,
        branch_base,
        branch_bits,
    };
    // SAFETY: the caller's contract.
    let (text, n) = super::decompile(unsafe { code(ucode, max_bytes) }, &o);
    // SAFETY: the caller's contract.
    if unsafe { put(&text, out, out_size) } {
        n
    } else {
        -1
    }
}

/// `int rsx_vp_decompile(const u8* ucode, u32 max_bytes, char* out, u32 out_size)`.
///
/// # Safety
///
/// As [`decompile`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vp_decompile(
    ucode: *const u8,
    max_bytes: u32,
    out: *mut c_char,
    out_size: u32,
) -> c_int {
    // SAFETY: the caller's contract.
    unsafe { decompile(ucode, max_bytes, 0, None, out, out_size) }
}

/// `int rsx_vp_decompile_ex(const u8* ucode, u32 max_bytes, u32 vtex_mask, char* out,
/// u32 out_size)`.
///
/// # Safety
///
/// As [`decompile`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vp_decompile_ex(
    ucode: *const u8,
    max_bytes: u32,
    vtex_mask: u32,
    out: *mut c_char,
    out_size: u32,
) -> c_int {
    // SAFETY: the caller's contract.
    unsafe { decompile(ucode, max_bytes, vtex_mask, None, out, out_size) }
}

/// `int rsx_vp_decompile_compact_ex(const u8* ucode, u32 max_bytes, u32 vtex_mask,
/// u32 input_mask, char* out, u32 out_size)`.
///
/// # Safety
///
/// As [`decompile`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vp_decompile_compact_ex(
    ucode: *const u8,
    max_bytes: u32,
    vtex_mask: u32,
    input_mask: u32,
    out: *mut c_char,
    out_size: u32,
) -> c_int {
    // SAFETY: the caller's contract.
    unsafe { decompile(ucode, max_bytes, vtex_mask, Some(input_mask), out, out_size) }
}

/// `int rsx_vp_apply_user_clip(char* hlsl, size_t cap, u32 ops)`: 0, or -1 when the text is
/// not the decompiler's or the result does not fit `cap`.
///
/// # Safety
///
/// `hlsl` is null or a NUL-terminated string in `cap` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vp_apply_user_clip(hlsl: *mut c_char, cap: usize, ops: u32) -> c_int {
    if ops == 0 {
        return 0;
    }
    if hlsl.is_null() {
        return -1;
    }
    // SAFETY: the caller's contract.
    let Ok(text) = (unsafe { CStr::from_ptr(hlsl) }).to_str() else {
        return -1;
    };
    let Some(new) = super::apply_user_clip(text, ops) else {
        return -1;
    };
    let cap = u32::try_from(cap).unwrap_or(u32::MAX);
    // SAFETY: `cap` writable bytes.
    if unsafe { put(&new, hlsl, cap) } {
        0
    } else {
        -1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A null program still writes the analysis (the C left it as it was, so a caller with
    /// an uninitialised struct read garbage inputs).
    #[test]
    fn null_ucode_writes_all_inputs() {
        let mut a = InputAnalysis {
            input_mask: 0x1234,
            exact: 1,
        };
        // SAFETY: a null program and a live struct.
        let n = unsafe { rsx_vp_analyze_inputs(std::ptr::null(), 64, &raw mut a) };
        assert_eq!((n, a.input_mask, a.exact), (-1, 0xFFFF, 0));
    }
}
