//! The headless backend: no window, no GPU, nothing drawn. A game that starts with no Vulkan
//! device (or asks for this one) still runs, because the FIFO walker executes the command stream
//! without a backend: labels, references, reports and flips do not need one.
//!
//! Once `libs/video/rsx_null_backend.c`, which also filled triangles into a buffer in host memory
//! (a GDI window on Windows) for hosts that read a pixel back. No host does any more.

use std::ffi::{CStr, c_char, c_int};

/// `int rsx_null_backend_init(u32 width, u32 height, const char* title)`: always 0.
///
/// # Safety
///
/// `title` is null or a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_null_backend_init(
    width: u32,
    height: u32,
    title: *const c_char,
) -> c_int {
    let title = if title.is_null() {
        c""
    } else {
        // SAFETY: the caller's contract.
        unsafe { CStr::from_ptr(title) }
    };
    eprintln!(
        "[RSX null] headless, nothing is drawn: {width}x{height} ({})",
        title.to_string_lossy()
    );
    0
}

/// `void rsx_null_backend_present(void)`: there is no picture to show.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_null_backend_present() {}

/// `int rsx_null_backend_pump_messages(void)`: 0, as there is no window to close.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_null_backend_pump_messages() -> c_int {
    0
}
