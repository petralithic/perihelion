//! [`super`] as the backend and the game call it (`rsx_draw_engine.h`), from any thread.

use std::ffi::{c_char, c_int};
use std::sync::PoisonError;
use std::sync::atomic::Ordering::Relaxed;

use super::current::Programs;
use super::pipelines::{BUILDING, HOOKS, Pipelines, ReplacePs, ReplaceVs, SALT};
use super::text::{Inputs, Variant, generate};

/// The draw's programs and the pipelines.
pub struct Shaders {
    pub programs: Programs,
    pub pipelines: Pipelines,
}

impl Shaders {
    /// A capture is loaded: other registers, whose generation numbers may be those of the old
    /// ones, and frames from 0 again.
    pub fn reset(&mut self, frame: u32) {
        self.programs = Programs::default();
        self.pipelines.reset(frame);
    }
}

/// `void rsx_draw_engine_set_ps_replace(rsx_ps_replace_fn fn)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_set_ps_replace(hook: Option<ReplacePs>) {
    HOOKS.write().unwrap_or_else(PoisonError::into_inner).ps = hook;
}

/// `void rsx_draw_engine_set_vs_replace(rsx_vs_replace_fn fn)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_set_vs_replace(hook: Option<ReplaceVs>) {
    HOOKS.write().unwrap_or_else(PoisonError::into_inner).vs = hook;
}

/// `void rsx_draw_engine_set_ps_salt(u64 salt)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_set_ps_salt(salt: u64) {
    SALT.store(salt, Relaxed);
}

/// `u64 rsx_draw_engine_ps_salt_building(void)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_ps_salt_building() -> u64 {
    BUILDING.load(Relaxed)
}

/// # Safety
///
/// `p` is null or points to `n` readable bytes.
const unsafe fn bytes<'a>(p: *const u8, n: u32) -> &'a [u8] {
    if p.is_null() {
        &[]
    } else {
        // SAFETY: the caller's contract.
        unsafe { std::slice::from_raw_parts(p, n as usize) }
    }
}

/// `text` as a C string in the `size` bytes at `out`; false, and an empty one, when it is too
/// long.
///
/// # Safety
///
/// `out` has room for `size` bytes, at least 1.
unsafe fn put(text: &str, out: *mut c_char, size: u32) -> bool {
    let fits = text.len() < size as usize;
    let text = if fits { text.as_bytes() } else { &[] };
    // SAFETY: `text` and the NUL fit.
    unsafe {
        out.cast::<u8>()
            .copy_from_nonoverlapping(text.as_ptr(), text.len());
        out.add(text.len()).write(0);
    }
    fits
}

/// `void rsx_draw_engine_gen_hlsl(const rsx_prog_inputs* in, const u8* vp, const u8* fp, char*
/// vs, u32 vs_size, char* ps, u32 ps_size, int* vi, int* fi, u32* nconst, u32* dbz_bit)`: the
/// text of a recorded pair ([`generate`]).
///
/// # Safety
///
/// `in` is readable, and `vp` and `fp` as long as it says or null; the buffers have room for
/// their sizes; the rest is writable, or null for `dbz_bit`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_gen_hlsl(
    inputs: *const Inputs,
    vp: *const u8,
    fp: *const u8,
    vs: *mut c_char,
    vs_size: u32,
    ps: *mut c_char,
    ps_size: u32,
    vi: *mut c_int,
    fi: *mut c_int,
    constants: *mut u32,
    bounds: *mut u32,
) {
    // SAFETY: the caller's contract.
    unsafe {
        let i = &*inputs;
        let (vertex, fragment) = (bytes(vp, i.vp_bytes), bytes(fp, i.fp_bytes));
        let text = generate(i, vertex, fragment, Variant::default());
        vi.write(if put(&text.vs, vs, vs_size) {
            text.vi
        } else {
            -1
        });
        fi.write(if put(&text.ps, ps, ps_size) {
            text.fi
        } else {
            -1
        });
        constants.write(text.constants);
        if let Some(bounds) = bounds.as_mut() {
            *bounds = text.bounds;
        }
    }
}
