//! The parts of [`super`] as `rsx_draw_engine.c` calls them (`rsx_draw_engine.h`). A null
//! pointer does nothing.

use std::ffi::c_int;
use std::sync::{Mutex, PoisonError};

use super::coherence::{self, Image, Memory};
use super::hash;
use super::render_state::{RenderState, surface_format};
use super::targets::{self, Target};
use super::texels::{self, Extent};
use super::topology::{self, Plan};
use crate::rsx::be_proxy::backend::{Backend, Enum, SamplerDesc};
use crate::rsx::dispatch::Rsx;
use crate::rsx::dispatch::ffi::Surface;
use crate::rsx::texture::argb_is_rgba;
use crate::rsx::texture::layout::Level;
use crate::rsx::tiling::Guest;
use crate::rsx::tiling::ffi::TiledMem;
use crate::rsx::writewatch as ww;

/// `n` elements at `p`, none when it is null.
///
/// # Safety
///
/// `p` is null or points to `n` readable elements that outlive `'a` unchanged.
const unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if p.is_null() {
        &[]
    } else {
        // SAFETY: the caller's contract.
        unsafe { std::slice::from_raw_parts(p, n) }
    }
}

/// `void rsx_draw_engine_decode_render_state(const rsx_dispatch* rsx, rsx_be_render_state*
/// out)`.
///
/// # Safety
///
/// `rsx` is null or a live dispatcher; `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_decode_render_state(
    rsx: *const Rsx,
    out: *mut RenderState,
) {
    // SAFETY: the caller's contract.
    if let (Some(rsx), false) = (unsafe { rsx.as_ref() }, out.is_null()) {
        // SAFETY: the caller's contract.
        unsafe { out.write(RenderState::decode(rsx)) };
    }
}

/// `u64 rsx_draw_engine_hash_render_state(const rsx_be_render_state* rs, u64 hash)`.
///
/// # Safety
///
/// `rs` is null or readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_hash_render_state(
    rs: *const RenderState,
    seed: u64,
) -> u64 {
    // SAFETY: the caller's contract.
    unsafe { rs.as_ref() }.map_or(seed, |rs| rs.hash(seed))
}

/// `rsx_be_format rsx_draw_engine_surface_format(u32 color_format)`.
#[unsafe(no_mangle)]
pub const extern "C" fn rsx_draw_engine_surface_format(color_format: u32) -> Enum {
    surface_format(color_format)
}

/// `void rsx_draw_engine_decode_sampler(u32 filter, u32 wrap, u32 control0, u32 border,
/// rsx_be_sampler_desc* out)`.
///
/// # Safety
///
/// `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_decode_sampler(
    filter: u32,
    wrap: u32,
    control0: u32,
    border: u32,
    out: *mut SamplerDesc,
) {
    // SAFETY: the caller's contract.
    if let Some(out) = unsafe { out.as_mut() } {
        *out = SamplerDesc::decode(filter, wrap, control0, border);
    }
}

/// `int rsx_draw_engine_topology_plan(u32 primitive, int remapped, u32 refs, const u32* cuts,
/// u32 cut_count, u32* n_draw)`: -1 for a primitive that is not drawn as triangles, 0 to draw
/// the first `*n_draw` references in order, 1 to draw `*n_draw` indices.
///
/// # Safety
///
/// `cuts` is null or holds `cut_count` words; `n_draw` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_topology_plan(
    primitive: u32,
    remapped: c_int,
    refs: u32,
    cuts: *const u32,
    cut_count: u32,
    n_draw: *mut u32,
) -> c_int {
    // SAFETY: the caller's contract.
    let cuts = unsafe { slice(cuts, cut_count as usize) };
    let (how, n) = match topology::plan(primitive, remapped != 0, refs, cuts) {
        None => (-1, 0),
        Some(Plan::InOrder(n)) => (0, n),
        Some(Plan::Indexed(n)) => (1, n),
    };
    // SAFETY: the caller's contract.
    if let Some(out) = unsafe { n_draw.as_mut() } {
        *out = n;
    }
    how
}

/// `u32 rsx_draw_engine_topology_index_count(u32 primitive, u32 source_refs, const u32* cuts,
/// u32 cut_count)`.
///
/// # Safety
///
/// `cuts` is null or holds `cut_count` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_topology_index_count(
    primitive: u32,
    refs: u32,
    cuts: *const u32,
    cut_count: u32,
) -> u32 {
    // SAFETY: the caller's contract.
    topology::index_count(primitive, refs, unsafe { slice(cuts, cut_count as usize) })
}

/// `void rsx_draw_engine_write_topology_indices(u32 primitive, u32 source_refs, const u32*
/// cuts, u32 cut_count, const u32* occurrence_to_unique, u32* indices)`.
///
/// # Safety
///
/// `cuts` is null or holds `cut_count` words, none above `source_refs`;
/// `occurrence_to_unique` is null (each reference is its own vertex) or holds `source_refs`;
/// `indices` is null or has room for [`rsx_draw_engine_topology_index_count`] of the same
/// arguments. None of them overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_write_topology_indices(
    primitive: u32,
    refs: u32,
    cuts: *const u32,
    cut_count: u32,
    occurrence_to_unique: *const u32,
    indices: *mut u32,
) {
    if indices.is_null() {
        return;
    }
    // SAFETY: the caller's contract.
    let cuts = unsafe { slice(cuts, cut_count as usize) };
    let n = topology::index_count(primitive, refs, cuts) as usize;
    // SAFETY: room for `n`, by the caller's contract.
    let out = unsafe { std::slice::from_raw_parts_mut(indices, n) };
    if occurrence_to_unique.is_null() {
        topology::write(primitive, refs, cuts, |i| i, out);
    } else {
        // SAFETY: the caller's contract.
        let unique = unsafe { slice(occurrence_to_unique, refs as usize) };
        topology::write(primitive, refs, cuts, |i| unique[i as usize], out);
    }
}

/// `u64 rsx_draw_engine_hash_content(const void* data, size_t n, u64 seed)`.
///
/// # Safety
///
/// `data` is null or points to `n` readable bytes. The game may write them meanwhile: the
/// hash is then of no moment in particular, as it was in C.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_hash_content(data: *const u8, n: usize, seed: u64) -> u64 {
    // SAFETY: the caller's contract.
    hash::content(unsafe { slice(data, n) }, seed)
}

/// `u64 rsx_draw_engine_hash_texture_id(const u32 id[8], u64 seed)`.
///
/// # Safety
///
/// `id` is null or points to 8 readable words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_hash_texture_id(id: *const [u8; 32], seed: u64) -> u64 {
    // SAFETY: the caller's contract; bytes have no alignment.
    unsafe { id.as_ref() }.map_or(0, |id| hash::short(id, seed))
}

/// `u32 rsx_draw_engine_texture_span(u32 fmt, u32 w, u32 h, u32 levels, u32 pitch, int cube,
/// u32 depth)`: [`texels::span`]. `depth` is the slices of a volume, 1 for any other.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_texture_span(
    format: u32,
    w: u32,
    h: u32,
    levels: u32,
    pitch: u32,
    cube: c_int,
    depth: u32,
) -> u32 {
    let extent = match (cube, depth) {
        (0, 0 | 1) => Extent::Flat,
        (0, d) => Extent::Volume(d),
        _ => Extent::Cube,
    };
    texels::span(format, w, h, levels, pitch, extent)
}

/// `u32 rsx_draw_engine_level_bytes(const rsx_tex_level* level, u32 depth)`.
///
/// # Safety
///
/// `level` is null or readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_level_bytes(level: *const Level, depth: u32) -> u32 {
    // SAFETY: the caller's contract.
    let bytes = unsafe { level.as_ref() }.map_or(0, |l| texels::level_bytes(l, depth));
    u32::try_from(bytes).unwrap_or(u32::MAX)
}

/// `void rsx_draw_engine_texture_slice(const rsx_tex_level* level, u32 depth, u32 z, const u8*
/// src, int signed_store, u8* dst)`: [`texels::slice`]. Nothing for a slice the level does not
/// have.
///
/// # Safety
///
/// `level` is null or one of `rsx_texture_mip_chain`'s; `src` is null or has the level's
/// [`rsx_draw_engine_level_bytes`], and `dst` is null or has room for `dst_row_bytes * rows`,
/// not overlapping them.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_texture_slice(
    level: *const Level,
    depth: u32,
    z: u32,
    src: *const u8,
    signed: c_int,
    dst: *mut u8,
) {
    // SAFETY: the caller's contract.
    let Some(level) = (unsafe { level.as_ref() }) else {
        return;
    };
    let Ok(bytes) = usize::try_from(texels::level_bytes(level, depth)) else {
        return;
    };
    if src.is_null() || dst.is_null() || bytes == 0 || z >= depth {
        return;
    }
    // SAFETY: the caller's contract.
    let (src, dst) = unsafe {
        let room = level.tl.dst_row_bytes as usize * level.tl.rows as usize;
        (slice(src, bytes), std::slice::from_raw_parts_mut(dst, room))
    };
    texels::slice(level, depth, z, src, argb_is_rgba(), signed != 0, dst);
}

/// `u32 rsx_draw_engine_target(const rsx_dsp_surface* s, u32 i, rsx_draw_target* out)`: how many
/// targets a draw has, and target `i` of them in `*out`, which is left alone past the last.
///
/// # Safety
///
/// `s` is null or readable; `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_target(
    s: *const Surface,
    i: u32,
    out: *mut Target,
) -> u32 {
    // SAFETY: the caller's contract.
    let Some(s) = (unsafe { s.as_ref() }) else {
        return 0;
    };
    let n = targets::count(s);
    if i < n && !out.is_null() {
        // SAFETY: the caller's contract.
        unsafe { out.write(Target::of(s, i as usize)) };
    }
    n
}

/// Guest memory as the engine reaches it, under the process's write watch.
struct Watched<'a>(&'a TiledMem);

impl Guest for Watched<'_> {
    fn ptr(&mut self, location: u32, offset: u32, len: u32) -> Option<*mut u8> {
        self.0.ptr(location, offset, len)
    }

    unsafe fn store(&mut self, dst: *mut u8, src: *const u8, len: usize) {
        // SAFETY: the caller's contract.
        unsafe { self.0.store(dst, src, len) };
    }
}

impl Memory for Watched<'_> {
    fn page_size(&self) -> usize {
        ww::rsx_ww_page_size() as usize
    }

    fn written_since(&self, p: *const u8, len: u32, epoch: u32) -> bool {
        ww::rsx_ww_watched(p.cast(), len) != 0
            && ww::rsx_ww_guest_written_since(p.cast(), len, epoch) != 0
    }

    fn own_write(&mut self, p: *mut u8, len: u32, begin: bool) {
        if begin {
            ww::rsx_ww_self_begin(p.cast(), len);
        } else {
            ww::rsx_ww_self_end(p.cast(), len);
        }
    }
}

/// What pixels pass through between a target and guest memory, kept from one call to the next.
/// Only the walker's thread asks, so nothing waits here.
static PIXELS: Mutex<Vec<u8>> = Mutex::new(Vec::new());

/// `int rsx_draw_engine_overwritten(const rsx_tiled_mem* mem, u32 location, u32 offset, u32 len,
/// u32 epoch)`: [`coherence::written`].
///
/// # Safety
///
/// `mem` is null or honours [`Guest`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_overwritten(
    mem: *const TiledMem,
    location: u32,
    offset: u32,
    len: u32,
    epoch: u32,
) -> c_int {
    // SAFETY: the caller's contract.
    unsafe { mem.as_ref() }.map_or(0, |mem| {
        c_int::from(
            ww::rsx_ww_on() != 0
                && coherence::written(&mut Watched(mem), location, offset, len, epoch),
        )
    })
}

/// `int rsx_draw_engine_target_rows_written(const rsx_tiled_mem* mem, const rsx_target_image*
/// image, u32 y, u32 h)`: [`Image::rows_written`].
///
/// # Safety
///
/// `mem` is null or honours [`Guest`]; `image` is null or readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_target_rows_written(
    mem: *const TiledMem,
    image: *const Image,
    y: u32,
    h: u32,
) -> c_int {
    // SAFETY: the caller's contract.
    let (Some(mem), Some(image)) = (unsafe { mem.as_ref() }, unsafe { image.as_ref() }) else {
        return 0;
    };
    c_int::from(ww::rsx_ww_on() != 0 && image.rows_written(&mut Watched(mem), y, h))
}

/// `u32 rsx_draw_engine_target_span(const rsx_target_image* image)`: [`Image::span`].
///
/// # Safety
///
/// `image` is null or readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_target_span(image: *const Image) -> u32 {
    // SAFETY: the caller's contract.
    unsafe { image.as_ref() }.map_or(0, Image::span)
}

/// `int rsx_draw_engine_target_store(const rsx_draw_backend* be, const rsx_tiled_mem* mem, const
/// rsx_target_image* image)`: [`coherence::store`], 1 when guest memory has the pixels now.
///
/// # Safety
///
/// Each is null or readable; `be`'s functions and `mem`'s keep their contracts. The walker's
/// thread only.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_target_store(
    be: *const Backend,
    mem: *const TiledMem,
    image: *const Image,
) -> c_int {
    // SAFETY: the caller's contract.
    let (Some(be), Some(mem), Some(image)) =
        (unsafe { (be.as_ref(), mem.as_ref(), image.as_ref()) })
    else {
        return 0;
    };
    let mut px = PIXELS.lock().unwrap_or_else(PoisonError::into_inner);
    c_int::from(coherence::store(
        be,
        &mut Watched(mem),
        image,
        argb_is_rgba(),
        &mut px,
    ))
}

/// `int rsx_draw_engine_target_store_rect(const rsx_draw_backend* be, const rsx_tiled_mem* mem,
/// const rsx_target_image* image, u32 offset, u32 w, u32 h)`: [`coherence::store_rect`], 0 for
/// nothing, 1 for part of the target and 2 for all of it.
///
/// # Safety
///
/// As [`rsx_draw_engine_target_store`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_target_store_rect(
    be: *const Backend,
    mem: *const TiledMem,
    image: *const Image,
    offset: u32,
    w: u32,
    h: u32,
) -> c_int {
    // SAFETY: the caller's contract.
    let (Some(be), Some(mem), Some(image)) =
        (unsafe { (be.as_ref(), mem.as_ref(), image.as_ref()) })
    else {
        return 0;
    };
    let mut px = PIXELS.lock().unwrap_or_else(PoisonError::into_inner);
    coherence::store_rect(
        be,
        &mut Watched(mem),
        image,
        offset,
        w,
        h,
        argb_is_rgba(),
        &mut px,
    )
    .into()
}

/// `void rsx_draw_engine_target_load_rect(const rsx_draw_backend* be, const rsx_tiled_mem* mem,
/// const rsx_target_image* image, u32 offset, u32 w, u32 h)`: [`coherence::load_rect`].
///
/// # Safety
///
/// As [`rsx_draw_engine_target_store`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_target_load_rect(
    be: *const Backend,
    mem: *const TiledMem,
    image: *const Image,
    offset: u32,
    w: u32,
    h: u32,
) {
    // SAFETY: the caller's contract.
    let (Some(be), Some(mem), Some(image)) =
        (unsafe { (be.as_ref(), mem.as_ref(), image.as_ref()) })
    else {
        return;
    };
    let mut px = PIXELS.lock().unwrap_or_else(PoisonError::into_inner);
    coherence::load_rect(
        be,
        &mut Watched(mem),
        image,
        offset,
        w,
        h,
        argb_is_rgba(),
        &mut px,
    );
}
