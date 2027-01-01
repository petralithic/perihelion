//! The draw engine's record of the program it is making a pipeline of, which the backend writes to its
//! list of programs: set on the calling thread around each `pipeline_create`. The proxy copies it
//! into a queued create, and its worker sets it on its own thread around the real call.

use std::cell::Cell;

use crate::rsx::draw::programs::text::Inputs;

/// `sizeof(rsx_prog_inputs)` (version 2), `sizeof(rsx_be_render_state)` (36 words and two
/// floats) and `sizeof(rsx_vertex_layout_plan)` (two words, a count, 16 attributes and 16
/// slots, padded to 4).
pub const PROG_INPUTS: usize = 304;
pub const RENDER_STATE: usize = 152;
pub const LAYOUT_PLAN: usize = 44;

thread_local! {
    static CURRENT: Cell<[*const u8; 3]> = const { Cell::new([std::ptr::null(); 3]) };
}

/// The calling thread's record: inputs, vertex program, fragment program.
pub fn get() -> [*const u8; 3] {
    CURRENT.get()
}

/// Sets the calling thread's record, nulls to clear it.
pub fn set(r: [*const u8; 3]) {
    CURRENT.set(r);
}

/// [`set`] as [`crate::rsx::draw::programs::pipelines::Pipelines`] calls it.
pub unsafe extern "C" fn record(inputs: *const Inputs, vp: *const u8, fp: *const u8) {
    set([inputs.cast(), vp, fp]);
}

/// `const rsx_prog_inputs* rsx_draw_engine_current_program(const u8** vp, const u8** fp)`: the
/// calling thread's record, null outside a `pipeline_create`.
///
/// # Safety
///
/// Both are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_current_program(
    vp: *mut *const u8,
    fp: *mut *const u8,
) -> *const Inputs {
    let [inputs, v, f] = get();
    // SAFETY: the caller's contract.
    unsafe {
        vp.write(v);
        fp.write(f);
    }
    inputs.cast()
}

/// The record's payloads as the engine set them: inputs, and the vertex and fragment
/// program bytes unless fixed-function; nothing when there is no record or a program is
/// missing (the backend then records nothing either).
///
/// # Safety
///
/// `r` is the engine's current record on this thread (or nulls).
pub unsafe fn payloads<'a>(r: [*const u8; 3]) -> [&'a [u8]; 3] {
    let [i, vp, fp] = r;
    if i.is_null() {
        return [&[]; 3];
    }
    // SAFETY: the record is PROG_INPUTS bytes; version, fixed, vp_bytes, fp_bytes lead it.
    let all = unsafe { std::slice::from_raw_parts(i, PROG_INPUTS) };
    let w = |k: usize| u32::from_ne_bytes(all[k * 4..k * 4 + 4].try_into().unwrap_or([0; 4]));
    if w(1) != 0 {
        return [all, &[], &[]];
    }
    if vp.is_null() || fp.is_null() {
        return [&[]; 3];
    }
    // SAFETY: the engine's programs, vp_bytes and fp_bytes long.
    unsafe {
        [
            all,
            std::slice::from_raw_parts(vp, w(2) as usize),
            std::slice::from_raw_parts(fp, w(3) as usize),
        ]
    }
}
