//! What the game binary otherwise gives the runtime: its hooks (menus, mouse, frame cap),
//! answered as a game with no window and no input would, and the PPU loader's plain guest
//! memory spans, over this process's whole guest space.

use std::ffi::{c_char, c_int};

fn empty(out: *mut c_char, n: usize) {
    if !out.is_null() && n != 0 {
        // SAFETY: the caller's buffer has `n` bytes.
        unsafe { *out = 0 };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn aph_fps_cap_label(
    _cap: c_int,
    _hz: c_int,
    _vsync: c_int,
    out: *mut c_char,
    n: usize,
) {
    empty(out, n);
}

#[unsafe(no_mangle)]
pub extern "C" fn aph_fps_cap_setting(_cap: c_int, out: *mut c_char, n: usize) {
    empty(out, n);
}

#[unsafe(no_mangle)]
pub extern "C" fn aph_fps_cap_next(cap: c_int, _dir: c_int, _kept: c_int) -> c_int {
    cap
}

#[unsafe(no_mangle)]
pub extern "C" fn aph_fps_cap_parse(_text: *const c_char) -> c_int {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn aph_mouse_captured() {}

#[unsafe(no_mangle)]
pub extern "C" fn aph_look_key() {}

#[unsafe(no_mangle)]
pub extern "C" fn aph_remaster_look() -> i32 {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn aph_mouse_focus(
    _why: c_int,
    _focused: c_int,
    _kbm: c_int,
    _menu: c_int,
    _in_play: c_int,
    _captured: c_int,
) -> c_int {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn aph_mouse_keep_motion() -> c_int {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn aph_camera_active(_now: u64) -> c_int {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn aph_menu_archive_path(_path: *mut c_char, _capacity: usize, _read_only: c_int) {}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn aph_mouse_feed(
    _now: u64,
    _dx: c_int,
    _dy: c_int,
    _capture: c_int,
    _sensitivity: f32,
    _invert: c_int,
    _to_stick: c_int,
    push: *mut f32,
) {
    if !push.is_null() {
        // SAFETY: cellPad passes two floats.
        unsafe { push.cast::<[f32; 2]>().write([0.0; 2]) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn aph_stick_byte(_keys: f32, _mouse: f32) -> c_int {
    128
}

/// 1 only when lifted SPU code was built with SPU_LS_IN_CONTEXT; there is none here.
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static mut g_spu_ls_in_context: c_int = 0;

fn guest() -> *mut u8 {
    // SAFETY: set once before any C code runs.
    unsafe { super::vm_base }
}

/// `uint8_t* vm_plain_span(uint32_t ea, uint32_t n, int write)`: every byte of the guest
/// space is plain memory here.
#[unsafe(no_mangle)]
pub extern "C" fn vm_plain_span(ea: u32, n: u32, _write: c_int) -> *mut u8 {
    if n == 0 || u64::from(ea) + u64::from(n) > 1 << 32 || guest().is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: inside the 4 GiB mapping.
    unsafe { guest().add(ea as usize) }
}

/// `int vm_plain_copy(uint32_t dst, uint32_t src, uint32_t n)`: a memmove in guest space.
#[unsafe(no_mangle)]
pub extern "C" fn vm_plain_copy(dst: u32, src: u32, n: u32) -> c_int {
    if n == 0 {
        return 1;
    }
    let end = |a: u32| u64::from(a) + u64::from(n) > 1 << 32;
    if end(dst) || end(src) || guest().is_null() {
        return 0;
    }
    // SAFETY: both ranges inside the 4 GiB mapping; `copy` allows overlap.
    unsafe {
        std::ptr::copy(
            guest().add(src as usize),
            guest().add(dst as usize),
            n as usize,
        )
    };
    1
}
