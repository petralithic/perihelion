//! What the file layer calls outside itself: guest memory, the C runtime's path hooks, the
//! guest-call bridge, the DualSense player and the write watch. A test build swaps all of it
//! for an in-process stand-in ([`test`]), so the handlers run on real files with no C linked.

use std::ffi::{CStr, c_char};

/// `ppu_context` and the context-handler type, shared with the HLE libraries.
pub use crate::hle::{Ctx, CtxHandler as Handler};

/// Calls a C function that fills a path buffer, with room for `cap` bytes; the buffer starts
/// as `init`. The result is the NUL-terminated text.
#[cfg(not(test))]
fn with_buf(init: &str, cap: usize, f: impl FnOnce(*mut c_char, usize)) -> String {
    let mut buf = vec![0u8; cap.max(init.len() + 1)];
    buf[..init.len()].copy_from_slice(init.as_bytes());
    f(buf.as_mut_ptr().cast(), buf.len());
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

#[cfg(not(test))]
mod real {
    use super::{Handler, with_buf};
    use std::ffi::{CString, c_char, c_int};

    /// A Rust string as a C one; an interior NUL cuts it, as C would.
    fn cstr(s: &str) -> CString {
        let end = s.find('\0').unwrap_or(s.len());
        CString::new(&s[..end]).unwrap_or_default()
    }

    unsafe extern "C" {
        fn vm_write32(a: u64, v: u32);
        fn vm_write64(a: u64, v: u64);
        fn ps3_vfs_override_path(guest: *const c_char, host: *mut c_char, cap: usize) -> c_int;
        fn ps3_vfs_ps3game_fallback(path: *mut c_char, cap: usize);
        fn aph_menu_archive_path(path: *mut c_char, cap: usize, read_only: c_int);
        fn ds_player_enabled() -> c_int;
        fn ds_player_adpcm(
            data: *const u8,
            bytes: u32,
            rate: u32,
            spk: f32,
            felt: f32,
            owner: u32,
            delay_ms: u32,
            name: *const c_char,
        );
        fn ds_player_line(
            data: *const u8,
            bytes: u32,
            rate: u32,
            spk: f32,
            delay_ms: u32,
            name: *const c_char,
        ) -> u32;
        fn ds_player_line_read(token: u32, bytes: u32);
        fn ps3_qpc_us() -> u64;
        static g_aph_wav8_blocks: u64;
    }
    #[cfg(not(all(unix, not(target_os = "android"), not(target_family = "wasm"))))]
    unsafe extern "C" {
        fn rsx_ww_host_write(host: *const std::ffi::c_void, len: usize);
        fn rsx_ww_host_write_begin(host: *const std::ffi::c_void, len: usize);
        fn rsx_ww_host_write_end(host: *const std::ffi::c_void, len: usize);
    }
    #[cfg(all(unix, not(target_os = "android"), not(target_family = "wasm")))]
    use crate::rsx::writewatch::{
        rsx_ww_host_write, rsx_ww_host_write_begin, rsx_ww_host_write_end,
    };

    pub fn base() -> *mut u8 {
        crate::vm::base()
    }
    pub fn size() -> u32 {
        crate::vm::size()
    }
    pub fn write32(a: u32, v: u32) {
        // SAFETY: the port's out-of-line store; it checks the address as the C callers rely on.
        unsafe { vm_write32(u64::from(a), v) }
    }
    pub fn write64(a: u32, v: u64) {
        // SAFETY: as `write32`.
        unsafe { vm_write64(u64::from(a), v) }
    }
    pub fn register(nid: u32, name: &'static std::ffi::CStr, f: Handler) {
        crate::ppu::hle::register_c_ctx(nid, name, f);
    }
    /// `ps3_vfs_override_path`: `Some(None)` for a path the override refuses, `None` for one it
    /// does not take.
    #[allow(
        clippy::option_option,
        reason = "three answers: not taken, refused, a path"
    )]
    pub fn override_path(guest: &str, cap: usize) -> Option<Option<String>> {
        let g = cstr(guest);
        let mut rc = 0;
        // SAFETY: `g` is a C string and the buffer holds `cap` bytes.
        let out = with_buf("", cap, |p, n| {
            rc = unsafe { ps3_vfs_override_path(g.as_ptr(), p, n) }
        });
        match rc {
            0 => None,
            r if r < 0 => Some(None),
            _ => Some(Some(out)),
        }
    }
    pub fn ps3game_fallback(path: &str, cap: usize) -> String {
        // SAFETY: the buffer holds `cap` bytes and starts as `path`.
        with_buf(path, cap, |p, n| unsafe { ps3_vfs_ps3game_fallback(p, n) })
    }
    pub fn menu_archive_path(path: &str, cap: usize, read_only: bool) -> String {
        // SAFETY: the buffer holds `cap` bytes and starts as `path`.
        with_buf(path, cap, |p, n| unsafe {
            aph_menu_archive_path(p, n, c_int::from(read_only));
        })
    }
    pub fn ds_enabled() -> bool {
        // SAFETY: a plain query.
        unsafe { ds_player_enabled() != 0 }
    }
    pub fn ds_adpcm(data: &[u8], rate: u32, spk: f32, owner: u32, delay: u32, name: &str) {
        let n = cstr(name);
        let bytes = u32::try_from(data.len()).unwrap_or(u32::MAX);
        // SAFETY: `data` holds `bytes` bytes; the player copies it.
        unsafe {
            ds_player_adpcm(
                data.as_ptr(),
                bytes,
                rate,
                spk,
                0.0,
                owner,
                delay,
                n.as_ptr(),
            );
        }
    }
    pub fn ds_line(data: &[u8], rate: u32, spk: f32, delay: u32, name: &str) -> u32 {
        let n = cstr(name);
        let bytes = u32::try_from(data.len()).unwrap_or(u32::MAX);
        // SAFETY: as `ds_adpcm`.
        unsafe { ds_player_line(data.as_ptr(), bytes, rate, spk, delay, n.as_ptr()) }
    }
    pub fn ds_line_read(token: u32, bytes: u32) {
        // SAFETY: a plain call.
        unsafe { ds_player_line_read(token, bytes) }
    }
    pub fn qpc_us() -> u64 {
        // SAFETY: a plain call.
        unsafe { ps3_qpc_us() }
    }
    pub fn wav8_blocks() -> u64 {
        // SAFETY: a counter cellAudio.c bumps; read as the C did, without a lock.
        unsafe { std::ptr::read_volatile(&raw const g_aph_wav8_blocks) }
    }
    pub fn invoke_guest(opd: u32, a: [u64; 8]) {
        crate::hle::guest::call(opd, &a);
    }
    pub fn ww_open(host: *const u8, len: usize) {
        // SAFETY: the watch only looks at the range's pages.
        #[allow(unused_unsafe, reason = "C on some hosts, Rust on others")]
        unsafe {
            rsx_ww_host_write(host.cast(), len);
        }
    }
    /// Runs `f`, a kernel write into guest memory, inside the watch's bracket.
    pub fn ww_bracket<R>(host: *const u8, len: usize, f: impl FnOnce() -> R) -> R {
        #[allow(unused_unsafe, reason = "C on some hosts, Rust on others")]
        // SAFETY: as `ww_open`; the end is given the same range.
        unsafe {
            rsx_ww_host_write_begin(host.cast(), len);
        }
        let r = f();
        #[allow(unused_unsafe, reason = "C on some hosts, Rust on others")]
        // SAFETY: as above.
        unsafe {
            rsx_ww_host_write_end(host.cast(), len);
        }
        r
    }
}

/// The C string behind `p` as text (lossy), or `None` for null.
///
/// # Safety
/// `p` is null or a NUL-terminated string.
pub unsafe fn text(p: *const c_char) -> Option<String> {
    // SAFETY: the caller's contract.
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
}

#[cfg(not(test))]
pub use real::*;

#[cfg(test)]
pub use test::*;

#[cfg(test)]
pub mod test {
    //! The stand-in: guest memory is a buffer a test installs, registration is a list, and the
    //! hooks do what the C test fixtures' stubs did.
    use super::Handler;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

    pub static BASE: AtomicPtr<u8> = AtomicPtr::new(std::ptr::null_mut());
    pub static SIZE: AtomicU32 = AtomicU32::new(0);
    pub static REGISTERED: Mutex<Vec<(u32, &'static str, Handler)>> = Mutex::new(Vec::new());

    pub fn base() -> *mut u8 {
        BASE.load(Ordering::Acquire)
    }
    pub fn size() -> u32 {
        SIZE.load(Ordering::Acquire)
    }
    pub fn write32(a: u32, v: u32) {
        // SAFETY: tests write inside the buffer they installed.
        unsafe {
            base()
                .add(a as usize)
                .cast::<[u8; 4]>()
                .write_unaligned(v.to_be_bytes());
        }
    }
    pub fn write64(a: u32, v: u64) {
        // SAFETY: as `write32`.
        unsafe {
            base()
                .add(a as usize)
                .cast::<[u8; 8]>()
                .write_unaligned(v.to_be_bytes());
        }
    }
    pub fn register(nid: u32, name: &'static std::ffi::CStr, f: Handler) {
        let name = name.to_str().unwrap_or("?");
        REGISTERED.lock().unwrap().push((nid, name, f));
    }
    #[allow(
        clippy::option_option,
        reason = "three answers: not taken, refused, a path"
    )]
    pub const fn override_path(_: &str, _: usize) -> Option<Option<String>> {
        None
    }
    pub fn ps3game_fallback(path: &str, _: usize) -> String {
        path.to_owned()
    }
    pub fn menu_archive_path(path: &str, _: usize, _: bool) -> String {
        path.to_owned()
    }
    pub const fn ds_enabled() -> bool {
        false
    }
    pub const fn ds_adpcm(_: &[u8], _: u32, _: f32, _: u32, _: u32, _: &str) {}
    pub const fn ds_line(_: &[u8], _: u32, _: f32, _: u32, _: &str) -> u32 {
        0
    }
    pub const fn ds_line_read(_: u32, _: u32) {}
    pub fn qpc_us() -> u64 {
        u64::try_from(
            std::time::UNIX_EPOCH
                .elapsed()
                .unwrap_or_default()
                .as_micros(),
        )
        .unwrap_or(0)
    }
    pub const fn wav8_blocks() -> u64 {
        0
    }
    pub static CALLS: Mutex<Vec<(u32, [u64; 8])>> = Mutex::new(Vec::new());
    pub fn invoke_guest(opd: u32, a: [u64; 8]) {
        CALLS.lock().unwrap().push((opd, a));
    }
    pub const fn ww_open(_: *const u8, _: usize) {}
    pub fn ww_bracket<R>(_: *const u8, _: usize, f: impl FnOnce() -> R) -> R {
        f()
    }
}
