//! What the game gives the host UI, for the tests, which have no game: a frame-rate cap with
//! one choice, the classic look.

use std::ffi::{c_char, c_int};
use std::sync::atomic::AtomicI32;

#[unsafe(no_mangle)]
extern "C" fn aph_fps_cap_parse(_: *const c_char) -> c_int {
    60
}
/// # Safety
/// `out` has room for `n` bytes.
#[unsafe(no_mangle)]
unsafe extern "C" fn aph_fps_cap_setting(_: c_int, out: *mut c_char, n: usize) {
    // SAFETY: as the caller promises.
    unsafe { crate::host_rows::put("60", out, n) };
}
#[unsafe(no_mangle)]
extern "C" fn aph_look_key() {}
#[unsafe(no_mangle)]
extern "C" fn aph_remaster_look() -> c_int {
    0
}
#[unsafe(no_mangle)]
static g_aph_bloom: AtomicI32 = AtomicI32::new(1);
#[unsafe(no_mangle)]
static g_aph_spu_spin_us: AtomicI32 = AtomicI32::new(0);
