//! The C side of [`super::texture`]: `rsx_texture_component_remap` under its C name, replacing
//! the C function that was in ps3recomp's `libs/video/rsx_texture_layout.c`.
//!
//! The game links this through its own Rust static library, which depends on this crate
//! (Aphelion: crates/engine), so one copy of Rust's std serves both. A standalone ps3recomp
//! build links `crates/ffi` instead. Nothing here panics.

use std::ffi::{CStr, c_char, c_int};
use std::sync::OnceLock;

use super::texture;
use super::{fp_no_end, hdr, present, present_mode, shader_keys, texmask};

/// `void rsx_texture_component_remap(u32 control1, u32 rsx_fmt, u8 out[4])`
/// (`libs/video/rsx_texture_layout.h`): which resource component each output of the
/// TEXTURE_CONTROL1 crossbar reads, in A, R, G, B order. A null `out` does nothing.
/// `RSX_TEX_G8B8_OLD=1` picks the G8B8 order from before its fix.
///
/// # Safety
///
/// `out` is null or points to 4 writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_texture_component_remap(control1: u32, rsx_fmt: u32, out: *mut u8) {
    if out.is_null() {
        return;
    }
    let m = texture::component_remap_env(control1, rsx_fmt);
    // SAFETY: the caller passes 4 writable bytes (the C signature's `u8 out[4]`).
    unsafe { out.cast::<[u8; 4]>().write_unaligned(m) };
}

/// `int rsx_tex3d_stackable(uint32_t dimension, uint32_t depth, uint32_t format, int cubemap,
/// uint32_t w, uint32_t h, int dyn_tex)`: whether a 3D texture is read as stacked slices
/// ([`texmask::stackable`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_tex3d_stackable(
    dimension: u32,
    depth: u32,
    format: u32,
    cubemap: c_int,
    w: u32,
    h: u32,
    dyn_tex: c_int,
) -> c_int {
    c_int::from(texmask::stackable(
        dimension,
        depth,
        format,
        cubemap != 0,
        w,
        h,
        dyn_tex != 0,
    ))
}

/// `RSX_GPU_TIME=1`, read once.
pub fn gpu_time_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("RSX_GPU_TIME")
            .is_some_and(|v| v.as_encoded_bytes().first() == Some(&b'1'))
    })
}

static GPU_TIME: std::sync::Mutex<super::gpu_time::Window> = std::sync::Mutex::new(
    super::gpu_time::Window::new(std::time::Duration::from_secs(5)),
);

/// `f` on the GPU time window the backend reports into (`None` if its lock is poisoned).
pub fn with_gpu_time<R>(f: impl FnOnce(&mut super::gpu_time::Window) -> R) -> Option<R> {
    GPU_TIME.lock().ok().map(|mut w| f(&mut w))
}

/// `RSX_GPU_PASSES=1` (GPU time per render pass, with `RSX_GPU_TIME=1`), read once.
pub fn gpu_passes_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("RSX_GPU_PASSES")
            .is_some_and(|v| v.as_encoded_bytes().first() == Some(&b'1'))
    })
}

/// `void rsx_gpu_op(uint32_t kind, uint64_t pixels)`: a render pass (0), clear (1), blit (2),
/// copy (3), or one of a pass's attachments loaded (4), cleared on load (5) or stored (6),
/// covering `pixels` (0 when unknown); [`super::gpu_time::OPS`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_gpu_op(kind: u32, pixels: u64) {
    if let Ok(mut w) = GPU_TIME.lock() {
        w.op(kind, pixels);
    }
}

/// `void rsx_gpu_time_frame(void)`: a guest present; prints a `[gpu-time]` line every 5 s.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_gpu_time_frame() {
    let s = match GPU_TIME.lock() {
        Ok(mut w) => w.frame(std::time::Instant::now()),
        Err(_) => None,
    };
    if let Some(s) = s {
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), "{}", s.line());
        if let Ok(mut p) = PASSES.lock() {
            let _ = writeln!(std::io::stderr(), "{}", p.line(s.frames));
        }
    }
}

static PASSES: std::sync::Mutex<super::pass_stats::Passes> =
    std::sync::Mutex::new(super::pass_stats::Passes::new());

fn passes(f: impl FnOnce(&mut super::pass_stats::Passes)) {
    if let Ok(mut p) = PASSES.lock() {
        f(&mut p);
    }
}

/// `void rsx_gpu_pass_begin(uint64_t fb, uint64_t pixels, uint32_t flags)`: a render pass
/// opened on targets `fb`, with the load flags of [`super::pass_stats`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_gpu_pass_begin(fb: u64, pixels: u64, flags: u32) {
    passes(|p| p.begin(fb, pixels, flags));
}

/// `void rsx_gpu_pass_end(uint64_t fb, uint32_t why, uint64_t pixels)`: the pass on `fb`
/// closed by backend source line `why`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_gpu_pass_end(fb: u64, why: u32, pixels: u64) {
    passes(|p| p.end(fb, why, pixels));
}

/// `void rsx_gpu_clear(uint32_t mode, uint64_t pixels)`: a target clear, by how it reached
/// the GPU (0 into the next pass's load, 1 inside an open pass, 2 on its own).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_gpu_clear(mode: u32, pixels: u64) {
    passes(|p| p.clear(mode, pixels));
}

/// `void rsx_gpu_dead_store(uint32_t depth, uint64_t pixels)`: a stored target cleared or
/// released before anything read it.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_gpu_dead_store(depth: u32, pixels: u64) {
    passes(|p| p.dead_store(depth != 0, pixels));
}

/// `void rsx_draw_engine_set_fx_params(const float* v, uint32_t n_float4)`
/// (`libs/video/rsx_draw_engine.h`): the first `n_float4` (at most `RSX_FX_PARAMS`) of the
/// replacement programs' parameters ([`super::fx_params::set`]). Nothing for a null `v`.
///
/// # Safety
/// `v` is null or `n_float4` float4s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_set_fx_params(v: *const f32, n_float4: u32) {
    if v.is_null() {
        return;
    }
    let n = (n_float4 as usize).min(super::fx_params::N);
    // SAFETY: the caller's contract; read unaligned.
    let s: Vec<[f32; 4]> = (0..n)
        .map(|i| unsafe { v.cast::<[f32; 4]>().add(i).read_unaligned() })
        .collect();
    super::fx_params::set(&s);
}

/// `void rsx_draw_engine_wind_mark(float height, float anchor, int hanging)`
/// (`libs/video/rsx_draw_engine.h`): the draw in progress is foliage; its vertex array sways
/// from its next draw on, in every pass, growing to full over `height` units up from `anchor`
/// (down, when `hanging`), in the array's own position units ([`super::wind_set::mark`]).
/// Called from a backend wrapper's draw entry, on the draw engine's thread. Nothing when the
/// wind is off.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_wind_mark(height: f32, anchor: f32, hanging: i32) {
    super::wind_set::mark(super::wind_set::code(height, anchor, hanging != 0));
}

/// The mesh hook's sway word for a draw of a `wind.txt` surface (perihelion-mesh
/// `hook::set_wind_mark`): its sway `(height, anchor, hanging)` at the wind's strength, 0 when
/// the wind is off ([`super::wind_set::word`]). The hook draws with it in `vp_posscale.w`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_wind_word(height: f32, anchor: f32, hanging: i32) -> u32 {
    super::wind_set::word(super::wind_set::code(height, anchor, hanging != 0))
}

/// `int rsx_aspect_parse(const char* v)` (`libs/video/rsx_host_ui.h`): the aspect choice a
/// settings value names, an index into the choices ([`present::parse`]). Null is Native.
///
/// # Safety
///
/// `v` is null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_aspect_parse(v: *const c_char) -> c_int {
    // SAFETY: the caller passes null or a C string.
    let s = (!v.is_null()).then(|| unsafe { CStr::from_ptr(v) }.to_str().unwrap_or(""));
    present::parse(s) as c_int
}

/// `int rsx_aspect_count(void)`: how many aspect choices there are.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_aspect_count() -> c_int {
    present::CHOICES.len() as c_int
}

/// `const char* rsx_aspect_name(int choice, int label)`: the choice's settings-file token, or
/// its menu text when `label` is nonzero. Out of range reads as Native. Static strings.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_aspect_name(choice: c_int, label: c_int) -> *const c_char {
    let c = usize::try_from(choice)
        .ok()
        .and_then(|i| present::CHOICES.get(i))
        .unwrap_or(&present::CHOICES[0]);
    if label != 0 { c.1 } else { c.0 }.as_ptr()
}

/// `double rsx_view_aspect(void)`: the shape (width / height) a game that widens its view should
/// draw it in this frame, or 0 to keep its own ([`present::view_aspect`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_view_aspect() -> f64 {
    present::view_aspect()
}

/// `void rsx_view_set_widens(int on)`: the game says it widens its view to `rsx_view_aspect()`,
/// so the picture is drawn in the chosen shape instead of the frame's own.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_view_set_widens(on: c_int) {
    present::set_widens(on != 0);
}

/// `int rsx_view_widens(void)`: 1 if the game called `rsx_view_set_widens(1)`, so the menu can
/// say when an aspect choice changes nothing.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_view_widens() -> c_int {
    c_int::from(present::widens())
}

/// `int rsx_skeys_register(const uint8_t* data, size_t len)` (`rsx_shader_keys.h`): the game's
/// shader key list ([`shader_keys::register`]), before the renderer starts. 0 when it was
/// read; the bytes are copied.
///
/// # Safety
///
/// `data` is null or points to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_skeys_register(data: *const u8, len: usize) -> c_int {
    if data.is_null() {
        return -1;
    }
    // SAFETY: the caller passes `len` readable bytes at `data`.
    let b = unsafe { std::slice::from_raw_parts(data, len) };
    match shader_keys::register(b) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("[shader keys] {e}");
            -1
        }
    }
}

/// `void rsx_host_ui_set_pumps(int on)`: the game's window is up (1) or gone (0), and with it
/// the host loop's SDL event pump ([`super::host_events`]). Called by `rsx_host_ui_attach`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_set_pumps(on: c_int) {
    super::host_events::set_pumps(on != 0);
}

/// `int rsx_host_ui_pumps_events(void)`: 1 while the game's window pumps SDL's events.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_pumps_events() -> c_int {
    c_int::from(super::host_events::pumps())
}

/// `void rsx_fp_no_end(uint32_t window, uint32_t reg, uint32_t loc, uint32_t off,
/// const uint8_t* first)`: the draw engine walked a fragment program for `window` bytes and
/// found no END ([`fp_no_end`]). `first` is null or its first 16 bytes; with `RSX_ENG_STATS`
/// set, the first eight such walks print them.
///
/// # Safety
///
/// `first` is null or points to 16 readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_no_end(
    window: u32,
    reg: u32,
    loc: u32,
    off: u32,
    first: *const u8,
) {
    static STATS: OnceLock<bool> = OnceLock::new();
    let stats = *STATS.get_or_init(|| std::env::var_os("RSX_ENG_STATS").is_some());
    // SAFETY: the caller passes null or 16 readable bytes.
    let bytes =
        (stats && !first.is_null()).then(|| unsafe { first.cast::<[u8; 16]>().read_unaligned() });
    if let Some(line) = fp_no_end::note(window, reg, loc, off, bytes) {
        eprintln!("{line}");
    }
}

/// `void rsx_fp_no_end_report(void)`: prints and resets the count of [`rsx_fp_no_end`] walks
/// (the draw engine's `RSX_ENG_STATS` report).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fp_no_end_report() {
    eprintln!(
        "[rsx engine] fragment programs with no end: {} walks found none",
        fp_no_end::take()
    );
}

/// `int rsx_present_mode_parse(const char* text)` (`rsx_host_ui.c`): the Presentation setting a
/// settings.txt value names ([`present_mode::parse`]); null is unset.
///
/// # Safety
///
/// `text` is null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_present_mode_parse(text: *const c_char) -> c_int {
    let s = if text.is_null() {
        None
    } else {
        // SAFETY: the caller's contract.
        Some(unsafe { CStr::from_ptr(text) }.to_string_lossy())
    };
    present_mode::parse(s.as_deref())
}

/// `int rsx_present_mode_next(int setting, int dir)`: the menu's next setting.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_present_mode_next(setting: c_int, dir: c_int) -> c_int {
    present_mode::next(setting, dir)
}

/// `const char* rsx_present_mode_token(int setting)`: its settings-file token (static).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_present_mode_token(setting: c_int) -> *const c_char {
    present_mode::choice(setting).0.as_ptr()
}

/// `const char* rsx_present_mode_label(int setting)`: its menu text (static).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_present_mode_label(setting: c_int) -> *const c_char {
    present_mode::choice(setting).1.as_ptr()
}

/// `int rsx_present_fps_limit(int display_hz)`: the most frames a second the present mode wants
/// on a `display_hz` display, 0 for no limit of its own ([`present_mode::fps_limit`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_present_fps_limit(display_hz: c_int) -> c_int {
    present_mode::fps_limit(display_hz)
}

// Frame inputs and flash lights for replacement pixel shaders ([`super::frame_fx`]), for the
// Vulkan backend's render thread. The backend records the Vulkan commands; these decide them.

static FRAME_FX: std::sync::Mutex<Option<super::frame_fx::FrameFx>> = std::sync::Mutex::new(None);

pub(super) fn frame_fx<R>(f: impl FnOnce(&mut super::frame_fx::FrameFx) -> R) -> R {
    let mut g = FRAME_FX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(g.get_or_insert_with(super::frame_fx::FrameFx::new))
}

/// `void rsx_fx_pass_ended(void)`: the open render pass ended.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fx_pass_ended() {
    frame_fx(super::frame_fx::FrameFx::pass_ended);
}

/// Something wrote that depth target.
pub fn rsx_fx_depth_written(depth: u32) {
    frame_fx(|f| f.depth_written(depth));
}

/// `void rsx_fx_released(uint32_t handle)`: the backend released that engine object.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fx_released(handle: u32) {
    frame_fx(|f| f.released(handle));
}

// Per-object motion (rsx::velocity), for the Vulkan backend's velocity twins.

/// `void rsx_velocity_set_wanted(int on)`: a title's motion blur wants per-object motion.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_velocity_set_wanted(on: c_int) {
    super::velocity::set_wanted(on != 0);
}

/// `void rsx_velocity_reset(void)`: forget every draw (a replay's loop starting again).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_velocity_reset() {
    super::velocity::with(super::velocity::History::reset);
}

/// A C string argument as text; null is unset.
///
/// # Safety
///
/// `text` is null or a NUL-terminated string that outlives the result.
unsafe fn opt_text<'a>(text: *const c_char) -> Option<std::borrow::Cow<'a, str>> {
    // SAFETY: the caller's contract.
    (!text.is_null()).then(|| unsafe { CStr::from_ptr(text) }.to_string_lossy())
}

/// `int rsx_hdr_parse(const char* text)` (`rsx_host_ui.c`): the HDR setting `APH_HDR` names
/// ([`hdr::parse`]).
///
/// # Safety
///
/// `text` is null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_hdr_parse(text: *const c_char) -> c_int {
    // SAFETY: the caller's contract.
    hdr::parse(unsafe { opt_text(text) }.as_deref())
}

/// `const char* rsx_hdr_token(int setting)`: its settings-file token (static).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_hdr_token(setting: c_int) -> *const c_char {
    hdr::choice(setting).0.as_ptr()
}

/// `const char* rsx_hdr_label(int setting)`: its menu text (static).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_hdr_label(setting: c_int) -> *const c_char {
    hdr::choice(setting).1.as_ptr()
}

/// `int rsx_hdr_nits_parse(const char* text, int which)`: `APH_HDR_PAPER_WHITE` (`which` 0) or
/// `APH_HDR_PEAK` (1) in nits, clamped, the default when unset ([`hdr::parse_nits`]).
///
/// # Safety
///
/// `text` is null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_hdr_nits_parse(text: *const c_char, which: c_int) -> c_int {
    // SAFETY: the caller's contract.
    let t = unsafe { opt_text(text) };
    if which == 0 {
        hdr::parse_nits(
            t.as_deref(),
            hdr::PAPER_MIN,
            hdr::PAPER_MAX,
            hdr::PAPER_DEFAULT,
        )
    } else {
        hdr::parse_nits(
            t.as_deref(),
            hdr::PEAK_MIN,
            hdr::PEAK_MAX,
            hdr::PEAK_DEFAULT,
        )
    }
}

/// `int rsx_hdr_nits_next(int which, int v, int dir)`: the menu's next paper white (`which` 0)
/// or peak (1).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_hdr_nits_next(which: c_int, v: c_int, dir: c_int) -> c_int {
    if which == 0 {
        hdr::next_paper(v, dir)
    } else {
        hdr::next_peak(v, dir)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_four_bytes_and_ignores_null() {
        let mut out = [0xEEu8; 5];
        unsafe { rsx_texture_component_remap(0xAAE4, 0x85, out.as_mut_ptr()) };
        assert_eq!(out, [3, 0, 1, 2, 0xEE]);
        unsafe { rsx_texture_component_remap(0xAAE4, 0x85, std::ptr::null_mut()) };
    }
}
