//! The C side of [`super::texture`]: `rsx_texture_component_remap` under its C name, replacing
//! the C function that was in ps3recomp's `libs/video/rsx_texture_layout.c`.
//!
//! The game links this through its own Rust static library, which depends on this crate
//! (Aphelion: crates/engine), so one copy of Rust's std serves both. A standalone ps3recomp
//! build links `crates/ffi` instead. Nothing here panics.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::OnceLock;

use super::texture;
#[cfg(all(unix, not(target_os = "android"), not(target_family = "wasm")))]
use super::writewatch;
use super::{
    depth_maps, dispatch, fp_no_end, fp_texmode, hdr, index, present, present_mode, reshape,
    shader_keys, texmask, vk_submit,
};

/// Where the write watch isn't built (Android, Windows, WebAssembly): always off, so callers
/// take their unwatched path.
#[cfg(not(all(unix, not(target_os = "android"), not(target_family = "wasm"))))]
mod writewatch {
    use std::ffi::{c_int, c_uint, c_void};
    pub const fn rsx_ww_on() -> c_int {
        0
    }
    pub const fn rsx_ww_epoch() -> c_uint {
        0
    }
    pub const fn rsx_ww_written_since(_: *const c_void, _: c_uint, _: c_uint) -> c_int {
        1
    }
}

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

/// `uint64_t rsx_texture_sparse_hash(const uint8_t* src, uint32_t span)`
/// (`libs/video/rsx_texture_layout.h`): [`texture::sparse_hash`] of `span` bytes at `src`, the
/// draw engine's per-use check of a cached texture. A null `src` hashes nothing.
///
/// # Safety
///
/// `src` is null or points to `span` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_texture_sparse_hash(src: *const u8, span: u32) -> u64 {
    if src.is_null() {
        return texture::sparse_hash(&[]);
    }
    // SAFETY: the caller passes `span` readable bytes at `src`.
    texture::sparse_hash(unsafe { std::slice::from_raw_parts(src, span as usize) })
}

/// `void rsx_texture_masks(const uint32_t* regs, int dyn_tex, rsx_tex_masks* out)`: the draw
/// engine's texture-derived pipeline modes ([`texmask::compute`]) from the register file.
///
/// # Safety
///
/// `regs` points to the 16384-word register file and `out` to a writable `Masks`, or either
/// is null (nothing is written).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_texture_masks(
    regs: *const u32,
    dyn_tex: c_int,
    out: *mut texmask::Masks,
) {
    if regs.is_null() || out.is_null() {
        return;
    }
    // SAFETY: the caller's register file and output (fn contract).
    unsafe { *out = texmask::compute(std::slice::from_raw_parts(regs, 16384), dyn_tex != 0) };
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

/// `int rsx_tex_size_ok(uint32_t w, uint32_t h, int stacked)`: whether the texture cache takes
/// the image ([`texmask::size_ok`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_tex_size_ok(w: u32, h: u32, stacked: c_int) -> c_int {
    c_int::from(texmask::size_ok(w, h, stacked != 0))
}

/// `uint32_t rsx_tex_height_limit(uint32_t device_max)`: a backend's tallest texture
/// ([`texmask::height_limit`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_tex_height_limit(device_max: u32) -> u32 {
    texmask::height_limit(device_max)
}

/// `uint32_t rsx_index_scan(const uint8_t* src, uint32_t count, uint32_t esz, uint32_t base,
/// int restart_en, uint32_t restart_val, uint32_t* out, uint32_t* lo, uint32_t* hi)`: the draw
/// engine's index read ([`index::scan`]): up to `count` big-endian indices of `esz` bytes (2 or
/// 4) into vertex elements at `out`, stopping before a restart index when `restart_en`; returns
/// how many it converted. Null pointers or a zero count convert nothing.
///
/// # Safety
///
/// `src` points to `count * esz` readable bytes, `out` to `count` writable `u32`s, and `lo`
/// and `hi` to one `u32` each, or any of them is null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rsx_index_scan(
    src: *const u8,
    count: u32,
    esz: u32,
    base: u32,
    restart_en: c_int,
    restart_val: u32,
    out: *mut u32,
    lo: *mut u32,
    hi: *mut u32,
) -> u32 {
    if src.is_null() || out.is_null() || lo.is_null() || hi.is_null() || count == 0 {
        return 0;
    }
    let (n, esz) = (count as usize, if esz == 4 { 4 } else { 2 });
    let restart = (restart_en != 0).then_some(restart_val);
    // SAFETY (these three): the caller passes `count * esz` readable bytes at `src`, `count`
    // writable words at `out` and one word each at `lo` and `hi`; the engine's buffers don't
    // overlap.
    let src = unsafe { std::slice::from_raw_parts(src, n * esz) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, n) };
    let (lo, hi) = unsafe { (&mut *lo, &mut *hi) };
    let n = if esz == 4 {
        index::scan::<4>(src, base, restart, out, lo, hi)
    } else {
        index::scan::<2>(src, base, restart, out, lo, hi)
    };
    n as u32
}

/// `int rsx_index_bounds16_kept(const uint8_t* src, uint32_t count, int restart_en,
/// uint32_t restart_val, uint32_t* lo, uint32_t* hi)`: the smallest and largest of `count`
/// big-endian 16-bit indices ([`index::bounds16`]), kept per index buffer while the write watch
/// sees no write to it ([`index::BoundsMemo`], one per thread; without a write watch every call
/// reads the indices). Returns 0, writing nothing, when `count` is 0, a pointer is null or
/// (with `restart_en`) one of them is the restart index.
///
/// # Safety
///
/// `src` points to `count * 2` readable bytes of guest memory the write watch covers or not at
/// all, and `lo` and `hi` to one `u32` each, or any of them is null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_index_bounds16_kept(
    src: *const u8,
    count: u32,
    restart_en: c_int,
    restart_val: u32,
    lo: *mut u32,
    hi: *mut u32,
) -> c_int {
    use std::cell::RefCell;
    thread_local! {
        #[allow(clippy::missing_const_for_thread_local, reason = "already const: the lint misfires on emulated-TLS targets (Android)")]
        static MEMO: RefCell<index::BoundsMemo> = const { RefCell::new(index::BoundsMemo::new()) };
    }
    if src.is_null() || lo.is_null() || hi.is_null() || count == 0 {
        return 0;
    }
    // SAFETY: the caller passes `count * 2` readable bytes.
    let s = unsafe { std::slice::from_raw_parts(src, count as usize * 2) };
    let restart = (restart_en != 0).then_some(restart_val);
    // Without a write watch the memo is left alone: an answer kept then would carry an epoch
    // from before the watch saw writes, and read as unwritten once it turned on.
    let r = if writewatch::rsx_ww_on() == 0 {
        index::bounds16(s, restart)
    } else {
        let now = writewatch::rsx_ww_epoch();
        let unwritten = |e| writewatch::rsx_ww_written_since(src.cast(), count * 2, e) == 0;
        MEMO.with_borrow_mut(|m| m.get(s, restart, now, unwritten))
    };
    let Some((l, h)) = r else {
        return 0;
    };
    // SAFETY: one writable word each (fn contract).
    unsafe { (*lo, *hi) = (u32::from(l), u32::from(h)) };
    1
}

/// `void rsx_index_swap16(uint8_t* dst, const uint8_t* src, uint32_t count)`: `count`
/// big-endian 16-bit indices copied into `dst` in the host's order ([`index::swap16`]).
///
/// # Safety
///
/// `src` points to `count * 2` readable bytes and `dst` to as many writable ones, not
/// overlapping, or either is null (nothing is copied).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_index_swap16(dst: *mut u8, src: *const u8, count: u32) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let n = count as usize * 2;
    // SAFETY: the caller's two disjoint buffers of `n` bytes.
    let (d, s) = unsafe {
        (
            std::slice::from_raw_parts_mut(dst, n),
            std::slice::from_raw_parts(src, n),
        )
    };
    index::swap16(d, s);
}

/// `void rsx_dispatch_methods(rsx_dispatch* rsx, u32 method, const u8* be, u32 count,
/// int incrementing, void (*slow)(rsx_dispatch*, u32, u32))`: a packet's `count` big-endian
/// data words into the register file ([`dispatch::Dispatch::methods`]), the methods with
/// effects of their own through `slow` (`rsx_dispatch_method`). A null pointer does nothing.
///
/// # Safety
///
/// `rsx` points to a live `rsx_dispatch` only this thread uses during the call, `be` to
/// `count * 4` readable bytes, and `slow` is `rsx_dispatch_method`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_dispatch_methods(
    rsx: *mut c_void,
    method: u32,
    be: *const u8,
    count: u32,
    incrementing: c_int,
    slow: Option<dispatch::SlowFn>,
) {
    let Some(slow) = slow else { return };
    if rsx.is_null() || be.is_null() {
        return;
    }
    // SAFETY: the caller passes `count * 4` readable bytes at `be`.
    let words = unsafe { std::slice::from_raw_parts(be.cast::<[u8; 4]>(), count as usize) };
    // SAFETY: the caller's contract is dispatch::Dispatch's.
    let mut d = unsafe { dispatch::Dispatch::new(rsx, slow) };
    d.methods(method, words, incrementing != 0);
}

/// `int rsx_gpu_time_on(void)`: 1 when `RSX_GPU_TIME=1`, read once.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_gpu_time_on() -> i32 {
    static ON: OnceLock<bool> = OnceLock::new();
    i32::from(*ON.get_or_init(|| {
        std::env::var_os("RSX_GPU_TIME")
            .is_some_and(|v| v.as_encoded_bytes().first() == Some(&b'1'))
    }))
}

static GPU_TIME: std::sync::Mutex<super::gpu_time::Window> = std::sync::Mutex::new(
    super::gpu_time::Window::new(std::time::Duration::from_secs(5)),
);

/// `f` on the GPU time window the backend reports into (`None` if its lock is poisoned).
pub fn with_gpu_time<R>(f: impl FnOnce(&mut super::gpu_time::Window) -> R) -> Option<R> {
    GPU_TIME.lock().ok().map(|mut w| f(&mut w))
}

/// `int rsx_gpu_passes_on(void)`: 1 when `RSX_GPU_PASSES=1` (GPU time per render pass, with
/// `RSX_GPU_TIME=1`), read once.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_gpu_passes_on() -> i32 {
    static ON: OnceLock<bool> = OnceLock::new();
    i32::from(*ON.get_or_init(|| {
        std::env::var_os("RSX_GPU_PASSES")
            .is_some_and(|v| v.as_encoded_bytes().first() == Some(&b'1'))
    }))
}

/// `void rsx_gpu_pass_time(uint64_t ns, uint32_t w, uint32_t h, uint32_t draws,
/// const uint64_t* progs, uint32_t nprogs)`: one retired render pass; `progs` holds `nprogs`
/// (vertex hash, fragment hash, draws) triples.
///
/// # Safety
///
/// `progs` is null or points to `3 * nprogs` readable `u64`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_gpu_pass_time(
    ns: u64,
    w: u32,
    h: u32,
    draws: u32,
    progs: *const u64,
    nprogs: u32,
) {
    let progs = if progs.is_null() || nprogs == 0 {
        Vec::new()
    } else {
        // SAFETY: the caller's contract.
        unsafe { std::slice::from_raw_parts(progs, 3 * nprogs as usize) }
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| (t[0], t[1], t[2]))
            .collect()
    };
    if let Ok(mut win) = GPU_TIME.lock() {
        win.pass(super::gpu_time::PassTime {
            ns,
            w,
            h,
            draws,
            progs,
        });
    }
}

/// `void rsx_gpu_time_batch(uint64_t ns)`: the GPU time of one finished command batch.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_gpu_time_batch(ns: u64) {
    if let Ok(mut w) = GPU_TIME.lock() {
        w.batch(ns);
    }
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

/// `uint32_t rsx_wind_draw(uint32_t a, uint8_t bits, uint32_t strength)`
/// (`libs/video/rsx_draw_engine.c`): the `vp_posscale.w` word of a draw of vertex array `a`
/// (0: the wind is off) with wind bits `bits` at `strength` (float bits), 0 for no sway
/// ([`super::wind_set::draw`]). The draw engine's thread only.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_wind_draw(a: u32, bits: u8, strength: u32) -> u32 {
    super::wind_set::draw(a, bits, strength)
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

/// `void rsx_fx_params_copy(float* out)` (`libs/video/rsx_draw_engine.c`): the parameters,
/// `RSX_FX_PARAMS` float4s, into `out` ([`super::fx_params::get`]). Nothing for a null `out`.
///
/// # Safety
/// `out` is null or `RSX_FX_PARAMS` writable float4s (alignment 1 is enough).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fx_params_copy(out: *mut f32) {
    if out.is_null() {
        return;
    }
    let p = super::fx_params::get();
    // SAFETY: the caller's contract.
    unsafe {
        out.cast::<[[f32; 4]; super::fx_params::N]>()
            .write_unaligned(p)
    };
}

/// `int rsx_fx_half_reads(const char* hlsl)` (`libs/video/rsx_vulkan_backend.c`): 1 when a
/// replacement program reads the half-resolution passes' result ([`super::fx_half::reads`]).
///
/// # Safety
/// `hlsl` is null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fx_half_reads(hlsl: *const std::ffi::c_char) -> i32 {
    if hlsl.is_null() {
        return 0;
    }
    // SAFETY: the caller's contract.
    let s = unsafe { std::ffi::CStr::from_ptr(hlsl) };
    i32::from(super::fx_half::reads(&s.to_string_lossy()))
}

/// `uint32_t rsx_fx_half_plan(void)` (`libs/video/rsx_vulkan_backend.c`): what a draw that
/// reads the half-resolution passes' result does: 0 nothing, 1 bind, 2 run then bind
/// ([`super::fx_half::plan`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fx_half_plan() -> u32 {
    super::fx_half::plan()
}

/// `const char* rsx_fx_half_program(uint32_t which)` (`libs/video/rsx_vulkan_backend.c`): the
/// HLSL of pass `which` (0 the downsample, 1 the second), NUL-terminated and valid for the
/// program's life, or null ([`super::fx_half::program`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fx_half_program(which: u32) -> *const std::ffi::c_char {
    super::fx_half::program(which)
}

/// `uint32_t rsx_fp_texmode_units(const char* text)` (`libs/video/rsx_vulkan_backend.c`): the
/// texture units a fragment program's HLSL passes through `rsx_texmode` (bit N for unit N;
/// [`fp_texmode::units`]), 0 for none or a null or non-UTF-8 text.
///
/// # Safety
/// `text` is null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_texmode_units(text: *const c_char) -> u32 {
    if text.is_null() {
        return 0;
    }
    // SAFETY: the caller's contract.
    let t = unsafe { CStr::from_ptr(text) };
    t.to_str().map_or(0, |t| u32::from(fp_texmode::units(t)))
}

/// `float rsx_fp_texp_w(uint32_t low, int msdf, int layered)`: a unit's `fp_texp[N].w`
/// ([`fp_texmode::texp_w`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fp_texp_w(low: u32, msdf: c_int, layered: c_int) -> f32 {
    fp_texmode::texp_w(low, msdf != 0, layered != 0)
}

/// `void rsx_fp_texmode_classify(const float* texp, uint32_t units, uint32_t unorm, uint8_t
/// out[16])`: each unit's class from the draw's 16 `fp_texp` constants, `unorm` the units whose
/// texture holds values in [0, 1] ([`fp_texmode::classify`]). Nothing is written when a
/// pointer is null.
///
/// # Safety
/// `texp` is null or 64 readable floats (alignment 1 is enough); `out` null or 16 writable
/// bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_texmode_classify(
    texp: *const f32,
    units: u32,
    unorm: u32,
    out: *mut u8,
) {
    if texp.is_null() || out.is_null() {
        return;
    }
    // SAFETY: the caller's contract; read unaligned, the constants sit in a byte buffer.
    let tp: [f32; 64] = unsafe { texp.cast::<[f32; 64]>().read_unaligned() };
    let c = fp_texmode::classify(&tp, units as u16, unorm as u16);
    // SAFETY: 16 writable bytes at `out`.
    unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), out, 16) };
}

/// `int rsx_fp_texmode_specialize(const char* text, const uint8_t class[16], char* out,
/// uint32_t cap)`: the program written for those unit classes ([`fp_texmode::specialize`]).
/// Returns its length, written to `out` with a NUL when it fits in `cap` (length + 1 bytes),
/// so a caller seeing a length of `cap` or more calls again with a bigger buffer; -1 when
/// there is nothing to specialise (or the text is over 2 GB).
///
/// # Safety
/// `text` is null or a NUL-terminated string; `class` null or 16 readable bytes; `out` null or
/// `cap` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fp_texmode_specialize(
    text: *const c_char,
    class: *const u8,
    out: *mut c_char,
    cap: u32,
) -> i32 {
    if text.is_null() || class.is_null() {
        return -1;
    }
    // SAFETY: the caller's contract.
    let (t, c) = unsafe { (CStr::from_ptr(text), class.cast::<[u8; 16]>().read()) };
    let Some(s) = t.to_str().ok().and_then(|t| fp_texmode::specialize(t, &c)) else {
        return -1;
    };
    if !out.is_null() && s.len() < cap as usize {
        // SAFETY: `s.len() + 1 <= cap` writable bytes at `out`, a separate allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(s.as_ptr(), out.cast::<u8>(), s.len());
            out.add(s.len()).write(0);
        }
    }
    i32::try_from(s.len()).unwrap_or(-1)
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

/// `void rsx_present_rect(int choice, u32 w, u32 h, u32 guest_w, u32 guest_h, int32_t r[4])`:
/// where the guest's `guest_w` x `guest_h` frame goes in a `w` x `h` window for aspect `choice`,
/// as x, y, width, height ([`present::present`]). A null `r` only records the present.
///
/// # Safety
///
/// `r` is null or points to 4 writable `int32_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_present_rect(
    choice: c_int,
    w: u32,
    h: u32,
    guest_w: u32,
    guest_h: u32,
    r: *mut i32,
) {
    let rect = present::present(choice.max(0) as usize, (w, h), (guest_w, guest_h));
    if !r.is_null() {
        // SAFETY: the caller passes 4 writable int32_t (the C signature's `int32_t r[4]`).
        unsafe { r.cast::<[i32; 4]>().write_unaligned(rect) };
    }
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

/// `void rsx_view_target_axes(int choice, u32 w, u32 h, u32 guest_w, u32 guest_h, float k[2])`:
/// how much wider (`k[0]`) or taller (`k[1]`) than the guest's frame a widening game's render
/// targets should be, for aspect `choice` in a `w` x `h` window (0 x 0: `APH_WINDOW_SIZE`)
/// ([`present::target_axes`]). (1, 1) unless the game called `rsx_view_set_widens(1)` first.
///
/// # Safety
///
/// `k` points to 2 writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_view_target_axes(
    choice: c_int,
    w: u32,
    h: u32,
    guest_w: u32,
    guest_h: u32,
    k: *mut f32,
) {
    let (x, y) = present::target_axes(choice.max(0) as usize, (w, h), (guest_w, guest_h));
    // SAFETY: the caller passes 2 writable floats (the C signature's `float k[2]`).
    unsafe { k.cast::<[f32; 2]>().write_unaligned([x as f32, y as f32]) };
}

/// `int rsx_vk_early_submit(u32 draws, int recording, int pass_switch)` (`libs/video/rsx_vulkan_backend.c`):
/// 1 when the draw about to be recorded should first submit the open batch of `draws` draws
/// ([`vk_submit::early_submit`] with [`vk_submit::submit_draws`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_vk_early_submit(draws: u32, recording: c_int, pass_switch: c_int) -> c_int {
    c_int::from(vk_submit::early_submit(
        draws,
        vk_submit::submit_draws(),
        recording != 0,
        pass_switch != 0,
    ))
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

/// `void rsx_skeys_start(const rsx_skeys_ops* ops)`: [`shader_keys::start`].
///
/// # Safety
///
/// As [`shader_keys::start`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_skeys_start(ops: *const shader_keys::Ops) {
    // SAFETY: as the caller promises; a panic stops at this boundary.
    let _ = std::panic::catch_unwind(|| unsafe { shader_keys::start(ops) });
}

/// `void rsx_skeys_stop(void)`: [`shader_keys::stop`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_skeys_stop() {
    let _ = std::panic::catch_unwind(shader_keys::stop);
}

/// `void rsx_skeys_kick(void)`: [`shader_keys::kick`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_skeys_kick() {
    let _ = std::panic::catch_unwind(shader_keys::kick);
}

/// `int rsx_skeys_take(uint64_t key, uint64_t* pipe)`: [`shader_keys::take`]. 0 not kept, 1
/// the pipeline (in `*pipe`, now the caller's), 2 being built (ask again).
///
/// # Safety
///
/// `pipe` points to a writable `uint64_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_skeys_take(key: u64, pipe: *mut u64) -> c_int {
    if pipe.is_null() {
        return 0;
    }
    match std::panic::catch_unwind(|| shader_keys::take(key)).unwrap_or(shader_keys::Take::None) {
        shader_keys::Take::None => 0,
        shader_keys::Take::Ready(p) => {
            // SAFETY: the caller passes a writable u64.
            unsafe { pipe.write(p) };
            1
        }
        shader_keys::Take::Building => 2,
    }
}

/// The shader text generator's lock (`rsx_gen_lock` / `rsx_gen_unlock`): the decompilers keep
/// their modes in globals, so the draw engine and the shader-key workers take turns.
static GEN_LOCK: (std::sync::Mutex<bool>, std::sync::Condvar) =
    (std::sync::Mutex::new(false), std::sync::Condvar::new());

/// `void rsx_gen_lock(void)`: waits until no other thread generates shader text.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_gen_lock() {
    let mut held = GEN_LOCK.0.lock().unwrap_or_else(|e| e.into_inner());
    while *held {
        held = GEN_LOCK.1.wait(held).unwrap_or_else(|e| e.into_inner());
    }
    *held = true;
}

/// `void rsx_gen_unlock(void)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_gen_unlock() {
    *GEN_LOCK.0.lock().unwrap_or_else(|e| e.into_inner()) = false;
    GEN_LOCK.1.notify_one();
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

/// `void rsx_fifo_jump_taken(uint32_t to)`: the walker took a JUMP to `to`
/// ([`super::fifo_edge::Jumps`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fifo_jump_taken(to: u32) {
    super::fifo_edge::jumps().push(to);
}

/// `uint32_t rsx_fifo_block_start_for(uint32_t put)`: where put's block starts, from the last
/// JUMPs taken, or `0xFFFFFFFF`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fifo_block_start_for(put: u32) -> u32 {
    super::fifo_edge::jumps()
        .block_start_for(put)
        .unwrap_or(u32::MAX)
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

/// `int rsx_present_mode_pick(int setting, const int* modes, uint32_t n)`
/// (`rsx_vulkan_backend.c`): the `VkPresentModeKHR` for `setting` among the surface's `n`
/// `modes` ([`present_mode::pick`]), recording the limit it sets ([`present_mode::limit`];
/// Apple's Vulkan is MoltenVK).
///
/// # Safety
///
/// `modes` is null or points to `n` readable ints.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_present_mode_pick(
    setting: c_int,
    modes: *const c_int,
    n: u32,
) -> c_int {
    let avail = if modes.is_null() {
        &[][..]
    } else {
        // SAFETY: the caller's contract.
        unsafe { std::slice::from_raw_parts(modes, n as usize) }
    };
    let picked = present_mode::pick(setting, avail);
    present_mode::set_limit(present_mode::limit(
        setting,
        picked,
        cfg!(target_vendor = "apple"),
    ));
    picked
}

/// `void rsx_present_mode_set_limit(int limit)`: a backend that picks its own way (Metal)
/// records how its presents limit the frame rate (`present_mode::LIMIT_*`).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_present_mode_set_limit(limit: c_int) {
    present_mode::set_limit(limit);
}

/// `int rsx_present_mode_limit(void)`: how presents limit the frame rate
/// (`present_mode::LIMIT_*`), -1 before the backend picked a mode.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_present_mode_limit() -> c_int {
    present_mode::current_limit()
}

/// `int rsx_present_fps_limit(int display_hz)`: the most frames a second the present mode wants
/// on a `display_hz` display, 0 for no limit of its own ([`present_mode::fps_limit`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_present_fps_limit(display_hz: c_int) -> c_int {
    present_mode::fps_limit(display_hz)
}

/// `uint32_t rsx_present_image_count(int setting, int picked, uint32_t min, uint32_t max)`
/// (`rsx_vulkan_backend.c`): swapchain images for the setting's picked present mode
/// ([`present_mode::image_count`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_present_image_count(
    setting: c_int,
    picked: c_int,
    min: u32,
    max: u32,
) -> u32 {
    present_mode::image_count(setting, picked, min, max)
}

/// `int rsx_reshape_tick(int widens, float k[2])`: this present's step of the live target
/// reshape ([`reshape::tick`]): 0 nothing, 1 read the wanted axes and call
/// `rsx_reshape_decide`, 2 the same with the test axes written to `k`.
///
/// # Safety
///
/// `k` points to 2 writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_reshape_tick(widens: c_int, k: *mut f32) -> c_int {
    std::panic::catch_unwind(|| match reshape::tick(widens != 0) {
        reshape::Tick::Skip => 0,
        reshape::Tick::Look => 1,
        reshape::Tick::Test(t) => {
            // SAFETY: the caller passes 2 writable floats.
            unsafe { k.cast::<[f32; 2]>().write_unaligned(t) };
            2
        }
    })
    .unwrap_or(0)
}

/// `int rsx_reshape_decide(const float k[2], float rs, u32 guest_w, u32 guest_h, u32 cur_w,
/// u32 cur_h, float out[2])`: 1 with the new per-axis scales in `out` once the wanted shape
/// has held ([`reshape::decide`]), else 0.
///
/// # Safety
///
/// `k` points to 2 readable floats, `out` to 2 writable ones.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_reshape_decide(
    k: *const f32,
    rs: f32,
    guest_w: u32,
    guest_h: u32,
    cur_w: u32,
    cur_h: u32,
    out: *mut f32,
) -> c_int {
    // SAFETY: the caller passes 2 readable floats.
    let k = unsafe { k.cast::<[f32; 2]>().read_unaligned() };
    let due =
        std::panic::catch_unwind(|| reshape::decide(k, rs, (guest_w, guest_h), (cur_w, cur_h)))
            .ok()
            .flatten();
    due.map_or(0, |s| {
        // SAFETY: the caller passes 2 writable floats.
        unsafe { out.cast::<[f32; 2]>().write_unaligned(s) };
        1
    })
}

// Frame inputs and flash lights for replacement pixel shaders ([`super::frame_fx`]), for the
// Vulkan backend's render thread. The backend records the Vulkan commands; these decide them.

static FRAME_FX: std::sync::Mutex<Option<super::frame_fx::FrameFx>> = std::sync::Mutex::new(None);

fn frame_fx<R>(f: impl FnOnce(&mut super::frame_fx::FrameFx) -> R) -> R {
    let mut g = FRAME_FX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(g.get_or_insert_with(super::frame_fx::FrameFx::new))
}

/// `uint32_t rsx_fx_program_inputs(const char* hlsl, int lights_ok, uint32_t max_units,
/// uint32_t* keep)`: the `DEPTH | COLOR | LIGHTS | PREVIOUS` (1, 2, 4, 8) inputs a replacement program's HLSL
/// names, and in `*keep` its first `RSX_KEEP_UNIT_<n>` unit plus one in the low byte and a
/// second one's in the next (0 for none).
///
/// # Safety
/// `hlsl` is null or a NUL-terminated string; `keep` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fx_program_inputs(
    hlsl: *const c_char,
    lights_ok: c_int,
    max_units: u32,
    keep: *mut u32,
) -> u32 {
    if hlsl.is_null() {
        return 0;
    }
    // SAFETY: the caller's contract.
    let t = unsafe { CStr::from_ptr(hlsl) }.to_string_lossy();
    let (need, k) = super::frame_fx::program_inputs(&t, lights_ok != 0, max_units);
    if !keep.is_null() {
        // SAFETY: the caller's contract.
        unsafe { *keep = k };
    }
    need
}

/// `void rsx_fx_jitter(uint32_t frame, float out[2])`: the scene draws' sub-pixel offset for
/// `frame` while a temporal pass reads its history ([`super::frame_fx::jitter`]).
///
/// # Safety
/// `out` is null or points to 2 writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fx_jitter(frame: u32, out: *mut f32) {
    if out.is_null() {
        return;
    }
    let (x, y) = super::frame_fx::jitter(frame);
    // SAFETY: the caller's contract.
    unsafe {
        out.write(x);
        out.add(1).write(y);
    }
}

/// `void rsx_fx_pass_ended(void)`: the open render pass ended.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fx_pass_ended() {
    frame_fx(super::frame_fx::FrameFx::pass_ended);
}

/// `void rsx_fx_presented(void)`: the frame was presented.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fx_presented() {
    frame_fx(super::frame_fx::FrameFx::presented);
}

/// `void rsx_fx_depth_written(uint32_t depth)`: something wrote that depth target.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fx_depth_written(depth: u32) {
    frame_fx(|f| f.depth_written(depth));
}

/// `void rsx_fx_released(uint32_t handle)`: the backend released that engine object.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fx_released(handle: u32) {
    frame_fx(|f| f.released(handle));
}

/// `void rsx_fx_plan(uint32_t need, uint32_t depth, uint32_t surface, int in_pass, uint64_t fb,
/// rsx_fx_plan_t* out)`: what to do for a draw needing frame inputs ([`FrameFx::plan`]).
///
/// [`FrameFx::plan`]: super::frame_fx::FrameFx::plan
///
/// # Safety
/// `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fx_plan(
    need: u32,
    depth: u32,
    surface: u32,
    in_pass: c_int,
    fb: u64,
    out: *mut super::frame_fx::Plan,
) {
    let p = frame_fx(|f| f.plan(need, depth, surface, in_pass != 0, fb));
    if !out.is_null() {
        // SAFETY: the caller's contract.
        unsafe { *out = p };
    }
}

/// `int rsx_fx_taken(const rsx_fx_plan_t* plan, uint32_t need, uint32_t depth, uint32_t d,
/// uint32_t c, uint64_t fb, uint32_t bound[2])`: the copies taken for the plan; `bound` gets the
/// depth and colour copies to bind. Nonzero when they changed.
///
/// # Safety
/// `plan` is null or readable; `bound` is null or two writable words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fx_taken(
    plan: *const super::frame_fx::Plan,
    need: u32,
    depth: u32,
    d: u32,
    c: u32,
    fb: u64,
    bound: *mut u32,
) -> c_int {
    if plan.is_null() {
        return 0;
    }
    // SAFETY: the caller's contract.
    let p = unsafe { *plan };
    let (changed, b) = frame_fx(|f| (f.taken(p, need, depth, d, c, fb), [f.depth, f.color]));
    if !bound.is_null() {
        // SAFETY: the caller's contract.
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), bound, 2) };
    }
    c_int::from(changed)
}

/// `int rsx_fx_keep(uint32_t tex)`: a keeping program drew with `tex`; nonzero when it changed.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fx_keep(tex: u32) -> c_int {
    c_int::from(frame_fx(|f| f.keep(tex)))
}

/// `void rsx_fx_counts(uint64_t out[2])`: copies taken and depth copies reused.
///
/// # Safety
/// `out` is null or two writable words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fx_counts(out: *mut u64) {
    if out.is_null() {
        return;
    }
    let c = frame_fx(|f| [f.copies, f.reused]);
    // SAFETY: the caller's contract.
    unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), out, 2) };
}

/// `uint32_t rsx_fx_light_bytes(void)`: the flash-light buffer's size.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fx_light_bytes() -> u32 {
    super::frame_fx::LIGHT_BYTES
}

/// `uint32_t rsx_fx_contacts(uint8_t* out, uint32_t cap, uint32_t* at)`: the contacts to put in
/// the flash-light buffer at this turn (`frame_fx::take_contacts`): writes up to `cap` bytes to
/// `out`, their offset to `at`, and returns how many (0 if `cap` is too small).
///
/// # Safety
/// `out` is null or writable for `cap` bytes; `at` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fx_contacts(out: *mut u8, cap: u32, at: *mut u32) -> u32 {
    use super::frame_fx::{CONTACTS_AT, CONTACTS_BYTES, take_contacts};
    if out.is_null() || at.is_null() || cap < CONTACTS_BYTES {
        return 0;
    }
    let mut b = [0u8; CONTACTS_BYTES as usize];
    let n = take_contacts(&mut b);
    // SAFETY: the caller's contract; n <= CONTACTS_BYTES <= cap.
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), out, n as usize);
        *at = CONTACTS_AT;
    }
    n
}

/// `int rsx_fx_lights_pending(void)`: a flash-light turn is due.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fx_lights_pending() -> c_int {
    c_int::from(frame_fx(|f| f.lights_pending()))
}

/// `u32 rsx_fx_now_ms(u32 live)`: the time to stamp a flash-light turn with (a replay's
/// recorded clock, else `live`).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_fx_now_ms(live: u32) -> u32 {
    super::frame_fx::now_ms(live)
}

/// `int rsx_fx_lights_turn(rsx_fx_turn_t* out)`: the turn to record now, nonzero when due.
///
/// # Safety
/// `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fx_lights_turn(out: *mut super::frame_fx::Turn) -> c_int {
    match frame_fx(super::frame_fx::FrameFx::lights_turn) {
        Some(t) => {
            if !out.is_null() {
                // SAFETY: the caller's contract.
                unsafe { *out = t };
            }
            1
        }
        None => 0,
    }
}

// Per-object motion (rsx::velocity), for the Vulkan backend's velocity twins.

/// `void rsx_velocity_set_wanted(int on)`: a title's motion blur wants per-object motion.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_velocity_set_wanted(on: c_int) {
    super::velocity::set_wanted(on != 0);
}

/// `int rsx_velocity_wanted(void)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_velocity_wanted() -> c_int {
    c_int::from(super::velocity::wanted())
}

/// A patched program as a C string the caller frees with [`rsx_velocity_free`], or null.
fn velocity_text(hlsl: *const c_char, f: fn(&str) -> Option<String>) -> *mut c_char {
    if hlsl.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: the callers' contract: a NUL-terminated string.
    let t = unsafe { CStr::from_ptr(hlsl) }.to_string_lossy();
    f(&t)
        .and_then(|s| std::ffi::CString::new(s).ok())
        .map_or(std::ptr::null_mut(), std::ffi::CString::into_raw)
}

/// `char* rsx_velocity_patch_vs(const char* hlsl)`: the vertex program's velocity twin, or
/// NULL ([`super::velocity::patch_vs`]).
///
/// # Safety
/// `hlsl` is null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_velocity_patch_vs(hlsl: *const c_char) -> *mut c_char {
    velocity_text(hlsl, super::velocity::patch_vs)
}

/// `char* rsx_velocity_patch_ps(const char* hlsl)`: the pixel program's velocity twin, or
/// NULL ([`super::velocity::patch_ps`]).
///
/// # Safety
/// `hlsl` is null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_velocity_patch_ps(hlsl: *const c_char) -> *mut c_char {
    velocity_text(hlsl, super::velocity::patch_ps)
}

/// `void rsx_velocity_free(char* text)`: a text from the two above.
///
/// # Safety
/// `text` is null or came from `rsx_velocity_patch_vs` or `rsx_velocity_patch_ps`, once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_velocity_free(text: *mut c_char) {
    if !text.is_null() {
        // SAFETY: the caller's contract: CString::into_raw's pointer.
        drop(unsafe { std::ffi::CString::from_raw(text) });
    }
}

/// `uint32_t rsx_velocity_constants_read(const char* vs)`: one past the highest constant the
/// vertex program reads (512 for relative reads).
///
/// # Safety
/// `vs` is null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_velocity_constants_read(vs: *const c_char) -> u32 {
    if vs.is_null() {
        return 512;
    }
    // SAFETY: the caller's contract.
    super::velocity::constants_read(&unsafe { CStr::from_ptr(vs) }.to_string_lossy())
}

/// `int rsx_velocity_draw(uint64_t key, const uint8_t* block, uint32_t bytes, uint32_t top,
/// uint32_t w, uint32_t h, const uint8_t** prev, uint32_t* prev_bytes)`: a scene draw with a
/// twin ([`super::velocity::History::draw`]). 1 when the twin draws it, with last frame's
/// constants in `*prev` (good until the next present).
///
/// # Safety
/// `block` is null or `bytes` readable bytes; `prev` and `prev_bytes` are null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_velocity_draw(
    key: u64,
    block: *const u8,
    bytes: u32,
    top: u32,
    w: u32,
    h: u32,
    prev: *mut *const u8,
    prev_bytes: *mut u32,
) -> c_int {
    if block.is_null() || !super::velocity::wanted() {
        return 0;
    }
    // SAFETY: the caller's contract.
    let b = unsafe { std::slice::from_raw_parts(block, bytes as usize) };
    super::velocity::with(|v| match v.draw(key, b, top, w, h) {
        Some(p) => {
            if !prev.is_null() && !prev_bytes.is_null() {
                // SAFETY: the caller's contract. The bytes stay put until the next present.
                unsafe {
                    *prev = p.as_ptr();
                    *prev_bytes = p.len() as u32;
                }
            }
            1
        }
        None => 0,
    })
}

/// `int rsx_velocity_write_needs(void)`: a twin is about to draw; what to record first: 1 the
/// frame's first (a barrier, clear the pixels and write the header, a barrier), 2 a barrier (a
/// reader drew since the last one), 0 nothing. Changes nothing; `rsx_velocity_wrote` does.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_velocity_write_needs() -> c_int {
    super::velocity::with(|h| h.write_needs()) as c_int
}

/// `void rsx_velocity_wrote(void)`: the twin draws, what `rsx_velocity_write_needs` asked for
/// recorded.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_velocity_wrote() {
    super::velocity::with(super::velocity::History::wrote);
}

/// `void rsx_velocity_cleared_early(void)`: at a present, the backend recorded the next frame's
/// clear and header outside any render pass ([`super::velocity::History::cleared_early`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_velocity_cleared_early() {
    super::velocity::with(super::velocity::History::cleared_early);
}

/// `uint32_t rsx_velocity_read_needs(void)`: a reader is about to draw; what to record first:
/// 0 nothing, 1 a barrier after the twins before it, 2 mark the header invalid. Changes nothing;
/// `rsx_velocity_did_read` does.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_velocity_read_needs() -> u32 {
    super::velocity::with(|h| h.read_needs()) as u32
}

/// `void rsx_velocity_did_read(void)`: the reader draws, what `rsx_velocity_read_needs` asked
/// for recorded.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_velocity_did_read() {
    super::velocity::with(super::velocity::History::did_read);
}

/// `uint32_t rsx_velocity_frame(void)`: the frame count for the header.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_velocity_frame() -> u32 {
    super::velocity::with(|v| v.frame)
}

/// `int rsx_velocity_presented(uint32_t* w, uint32_t* h)`: the frame was presented; 1 with
/// the size the buffer must take when it changes.
///
/// # Safety
/// `w` and `h` are null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_velocity_presented(w: *mut u32, h: *mut u32) -> c_int {
    match super::velocity::with(super::velocity::History::presented) {
        Some((nw, nh)) if !w.is_null() && !h.is_null() => {
            // SAFETY: the caller's contract.
            unsafe {
                *w = nw;
                *h = nh;
            }
            1
        }
        _ => 0,
    }
}

/// `void rsx_velocity_sized(uint32_t w, uint32_t h)`: the buffer now has this size (0 x 0
/// when it could not be made).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_velocity_sized(w: u32, h: u32) {
    super::velocity::with(|v| v.sized((w, h)));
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

/// `int rsx_hdr_pick(int setting, const int* formats, const int* spaces, uint32_t n, int* out)`
/// (`rsx_vulkan_backend.c`): the index of the swapchain format among the surface's `n`
/// (`VkFormat`, `VkColorSpaceKHR`) pairs for the HDR setting, -1 for none, and in `*out`
/// what it carries ([`hdr::pick`]).
///
/// # Safety
///
/// `formats` and `spaces` are null or point to `n` readable ints; `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_hdr_pick(
    setting: c_int,
    formats: *const c_int,
    spaces: *const c_int,
    n: u32,
    out: *mut c_int,
) -> c_int {
    let pairs: Vec<(i32, i32)> = if formats.is_null() || spaces.is_null() {
        Vec::new()
    } else {
        // SAFETY: the caller's contract.
        let (f, s) = unsafe {
            (
                std::slice::from_raw_parts(formats, n as usize),
                std::slice::from_raw_parts(spaces, n as usize),
            )
        };
        f.iter().copied().zip(s.iter().copied()).collect()
    };
    let Some((i, kind)) = hdr::pick(setting, &pairs, cfg!(target_vendor = "apple")) else {
        return -1;
    };
    if !out.is_null() {
        // SAFETY: the caller's contract.
        unsafe { *out = kind };
    }
    c_int::try_from(i).unwrap_or(-1)
}

/// `float rsx_hdr_scale(int out, int paper_nits)`: one unit of the presentation pass's linear
/// light in the swapchain's units ([`hdr::scale`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_hdr_scale(out: c_int, paper_nits: c_int) -> f32 {
    hdr::scale(out, paper_nits, cfg!(target_vendor = "apple"))
}

/// `int rsx_hdr_pq_lut(float gamma, float scale, uint16_t* out, int n)`: HDR10's encode as an
/// `n * n` x `n` RGBA16 lookup ([`hdr::pq_lut`]) into `out` (`n * n * n * 4` values); `n`
/// if written, 0 when `out` is null or `n` is not [`hdr::PQ_LUT_N`].
///
/// # Safety
/// `out` holds `n * n * n * 4` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_hdr_pq_lut(gamma: f32, scale: f32, out: *mut u16, n: c_int) -> c_int {
    if out.is_null() || n != hdr::PQ_LUT_N as c_int {
        return 0;
    }
    let lut = hdr::pq_lut(hdr::PQ_LUT_N, gamma, scale);
    // SAFETY: the caller's buffer holds n^3 * 4 values (checked n above).
    unsafe { std::ptr::copy_nonoverlapping(lut.as_ptr(), out, lut.len()) };
    n
}

/// `const char* rsx_hdr_encode_program(void)`: the HDR10 encode pass's pixel shader (HLSL,
/// static; [`hdr::ENCODE_PS`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_hdr_encode_program() -> *const c_char {
    hdr::ENCODE_PS.as_ptr()
}

/// `int rsx_hdr_write_pfm(const char* path, const uint8_t* rgba, uint32_t w, uint32_t h,
/// uint32_t pitch, float* peak)`: an RGBA16F readback written as a PFM, its largest value in
/// `*peak`; 0 when written.
///
/// # Safety
///
/// `path` is a NUL-terminated string, `rgba` points to `h` rows of `pitch` readable bytes with
/// `pitch >= w * 8`, and `peak` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_hdr_write_pfm(
    path: *const c_char,
    rgba: *const u8,
    w: u32,
    h: u32,
    pitch: u32,
    peak: *mut f32,
) -> c_int {
    if path.is_null() || rgba.is_null() || (pitch as usize) < w as usize * 8 {
        return -1;
    }
    // SAFETY: the caller's contract.
    let (p, px) = unsafe {
        (
            CStr::from_ptr(path).to_string_lossy().into_owned(),
            std::slice::from_raw_parts(rgba, pitch as usize * h as usize),
        )
    };
    let (bytes, top) = hdr::pfm_from_f16(px, w, h, pitch as usize);
    if !peak.is_null() {
        // SAFETY: the caller's contract.
        unsafe { *peak = top };
    }
    if std::fs::write(p, bytes).is_ok() {
        0
    } else {
        -1
    }
}

/// `int rsx_hdr_write_pq_ppm(const char* path, const uint8_t* px, uint32_t w, uint32_t h,
/// uint32_t pitch, int out, float* peak)`: an offscreen HDR readback (`out` 1 linear RGBA16F, 2
/// HDR10) written as a 16-bit PPM of PQ codes ([`hdr::pq_ppm`]), its brightest channel in nits
/// in `*peak`; 0 when written.
///
/// # Safety
///
/// `path` is a NUL-terminated string, `px` points to `h` rows of `pitch` readable bytes, and
/// `peak` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_hdr_write_pq_ppm(
    path: *const c_char,
    px: *const u8,
    w: u32,
    h: u32,
    pitch: u32,
    out: c_int,
    peak: *mut f32,
) -> c_int {
    if path.is_null() || px.is_null() {
        return -1;
    }
    // SAFETY: the caller's contract.
    let (p, bytes) = unsafe {
        (
            CStr::from_ptr(path).to_string_lossy().into_owned(),
            std::slice::from_raw_parts(px, pitch as usize * h as usize),
        )
    };
    let Some((ppm, top)) = hdr::pq_ppm(bytes, w, h, pitch as usize, out) else {
        return -1;
    };
    if !peak.is_null() {
        // SAFETY: the caller's contract.
        unsafe { *peak = top };
    }
    if std::fs::write(p, ppm).is_ok() {
        0
    } else {
        -1
    }
}

/// `int rsx_hdr_offscreen(u32* w, u32* h)`: `RSX_PP_OFFSCREEN`'s output kind (0 SDR, 1 linear,
/// 2 PQ) with its size, or -1 when it isn't set ([`hdr::parse_offscreen`]).
///
/// # Safety
///
/// `w` and `h` point to writable `u32`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_hdr_offscreen(w: *mut u32, h: *mut u32) -> c_int {
    let Some((ow, oh, out)) = std::env::var("RSX_PP_OFFSCREEN")
        .ok()
        .and_then(|t| hdr::parse_offscreen(&t))
    else {
        return -1;
    };
    // SAFETY: the caller passes writable u32s.
    unsafe {
        w.write(ow);
        h.write(oh);
    }
    out
}

/// `int rsx_depth_target_is_map(uint32_t w, uint32_t h)` (`libs/video/rsx_draw_engine.c`): 1 for
/// a power-of-two shadow map from 32 to 1024 a side ([`depth_maps::is_map`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_depth_target_is_map(w: u32, h: u32) -> c_int {
    c_int::from(depth_maps::is_map(w, h))
}

/// `int rsx_depth_target_own_size(uint32_t w, uint32_t h)`: 1 when a `w` x `h` pass keeps a
/// depth buffer of its own size, not the canvas's ([`depth_maps::own_size`], `RSX_ENG_Z_SQUARE`).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_depth_target_own_size(w: u32, h: u32) -> c_int {
    c_int::from(depth_maps::own_size(w, h, depth_maps::square_on()))
}

/// `int rsx_depth_target_sweepable(uint32_t w, uint32_t h)`: 1 when the shadow sweep may free a
/// `w` x `h` depth buffer drawn over since ([`depth_maps::sweepable`]).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_depth_target_sweepable(w: u32, h: u32) -> c_int {
    c_int::from(depth_maps::sweepable(w, h, depth_maps::square_on()))
}

/// `int rsx_zonly_scene_on(void)` (`libs/video/rsx_vulkan_backend.c`): 1 unless
/// `RSX_ENG_ZONLY_SCENE` starts with `0`. On, a depth-only pass at the scene's scale whose
/// colour target has no image draws with the shared stand-in colour image, as shadow maps at
/// their own scale do (RACiT 0032c5f, `RACACIT_ZONLY_SCENE`).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_zonly_scene_on() -> c_int {
    static ON: OnceLock<bool> = OnceLock::new();
    c_int::from(
        *ON.get_or_init(|| {
            depth_maps::knob_on(std::env::var("RSX_ENG_ZONLY_SCENE").ok().as_deref())
        }),
    )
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
