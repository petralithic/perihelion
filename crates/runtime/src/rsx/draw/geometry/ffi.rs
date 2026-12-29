//! [`super`] as `rsx_draw_engine.c` calls it (`rsx_draw_engine.h`), and the dispatcher's sinks
//! that fill a group. Everything runs on the walker's thread.

use std::ffi::{c_int, c_void};

use super::group::Group;
use super::guest::Live;
use super::{Drawn, Geometry, List, Source};
use crate::rsx::be_proxy::backend::Backend;
use crate::rsx::dispatch::Rsx;
use crate::rsx::tiling::ffi::TiledMem;
use crate::rsx::vertex_fetch::Layout;

/// `rsx_geom_source`: which of the backend's draws takes it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    /// `draw`: `vertices` and `indices`.
    Memory,
    /// `draw_cached`: all of it is in `gpu`.
    Whole,
    /// `draw_cached_vi`: the vertices are in `gpu`, `indices` with `base` name them.
    Block,
    /// `draw_cached_vi16`: the same with `be16`.
    BlockGuest,
}

/// `rsx_geom_drawn`: a draw for the backend, good until the next.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Out {
    pub call: Call,
    pub gpu: u32,
    pub vertices: *const u8,
    pub indices: *const u32,
    pub be16: *const u8,
    pub n_vertices: u32,
    /// Indices to draw, or without them vertices.
    pub n_draw: u32,
    pub base: c_int,
    pub indexed: c_int,
    /// The first element the group names, and whether it is one of the index array.
    pub first: u32,
    pub first_indexed: c_int,
}

impl Out {
    fn new(drawn: &Drawn, group: &Group) -> Self {
        let mut out = Self {
            call: Call::Memory,
            gpu: 0,
            vertices: std::ptr::null(),
            indices: std::ptr::null(),
            be16: std::ptr::null(),
            n_vertices: drawn.vertices,
            n_draw: drawn.draw,
            base: 0,
            indexed: 1,
            first: group.first(),
            first_indexed: c_int::from(!group.indexed.is_empty()),
        };
        match drawn.source {
            Source::Memory { vertices, indices } => {
                (out.vertices, out.indices) = (vertices, indices);
                out.indexed = c_int::from(!indices.is_null());
            }
            Source::Whole { gpu, indexed } => {
                (out.call, out.gpu, out.indexed) = (Call::Whole, gpu, c_int::from(indexed));
            }
            Source::Block { gpu, base, indices } => {
                (out.gpu, out.base) = (gpu, base);
                match indices {
                    List::Elements(p) => (out.call, out.indices) = (Call::Block, p),
                    List::Guest(p) => (out.call, out.be16) = (Call::BlockGuest, p),
                }
            }
        }
        out
    }
}

/// `rsx_geom* rsx_geom_new(void)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_geom_new() -> *mut Geometry {
    let on = |name| {
        let set = std::env::var_os(name);
        set.is_none_or(|v| v.as_encoded_bytes().first() != Some(&b'0'))
    };
    let (caches, blocks) = (on("RSX_ENG_GEOM_CACHE"), on("RSX_ENG_VBLOCK"));
    let resets = on("RSX_GEO_AUTO_RESET");
    Box::into_raw(Box::new(Geometry::new(caches, blocks, resets)))
}

/// `void rsx_geom_free(rsx_geom* geom)`, after [`rsx_geom_clear`].
///
/// # Safety
///
/// `geom` is null or from [`rsx_geom_new`], and not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_geom_free(geom: *mut Geometry) {
    if !geom.is_null() {
        // SAFETY: the caller's contract.
        drop(unsafe { Box::from_raw(geom) });
    }
}

/// `int rsx_geom_ready(const rsx_geom* geom, const rsx_dispatch* rsx)`: at END, whether the group
/// can be drawn.
///
/// # Safety
///
/// `geom` is from [`rsx_geom_new`]; `rsx` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_geom_ready(geom: *const Geometry, rsx: *const Rsx) -> c_int {
    // SAFETY: the caller's contract.
    let (group, rsx) = unsafe { (&(*geom).group, &*rsx) };
    c_int::from(group.drawable(rsx))
}

/// `int rsx_geom_get(rsx_geom* geom, const rsx_dispatch* rsx, const rsx_tiled_mem* mem, const
/// rsx_draw_backend* be, const rsx_vertex_layout_plan* layout, u32 prim, int triangles, u32 frame,
/// rsx_geom_drawn* out)`: the group's draw ([`Geometry::get`]). 0, or why nothing is drawn
/// ([`super::build::Dropped`]).
///
/// # Safety
///
/// As [`rsx_geom_ready`]; `mem` finds guest memory by the reader's rules; `be` is the live
/// backend, the same one until [`rsx_geom_clear`]; `layout` is readable and `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_geom_get(
    geom: *mut Geometry,
    rsx: *const Rsx,
    mem: *const TiledMem,
    be: *const Backend,
    layout: *const Layout,
    prim: u32,
    triangles: c_int,
    frame: u32,
    out: *mut Out,
) -> c_int {
    // SAFETY: the caller's contract.
    let (g, rsx, host, be, layout) = unsafe { (&mut *geom, &*rsx, Live(&*mem), &*be, &*layout) };
    // SAFETY: the caller's contract, and the dispatcher keeps an inline stream until BEGIN.
    match unsafe { g.get(rsx, layout, prim, triangles != 0, frame, &host, be) } {
        Ok(drawn) => {
            // SAFETY: the caller's contract.
            unsafe { out.write(Out::new(&drawn, &g.group)) };
            0
        }
        Err(why) => why as c_int,
    }
}

/// `void rsx_geom_present(rsx_geom* geom, const rsx_draw_backend* be, u64 now_us, u32 frame, u32
/// draws)`: [`Geometry::present`].
///
/// # Safety
///
/// Each is null or live, and `be` is the backend the draws were made with.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_geom_present(
    geom: *mut Geometry,
    be: *const Backend,
    now_us: u64,
    frame: u32,
    draws: u32,
) {
    // SAFETY: the caller's contract.
    if let (Some(g), Some(be)) = unsafe { (geom.as_mut(), be.as_ref()) } {
        g.present(now_us, frame, draws, be);
    }
}

/// `void rsx_geom_reset(rsx_geom* geom, const rsx_draw_backend* be, u32 frame)`:
/// [`Geometry::reset`] for a host that asks for it.
///
/// # Safety
///
/// As [`rsx_geom_present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_geom_reset(geom: *mut Geometry, be: *const Backend, frame: u32) {
    // SAFETY: the caller's contract.
    if let (Some(g), Some(be)) = unsafe { (geom.as_mut(), be.as_ref()) } {
        g.reset(frame, "explicit reset", be);
    }
}

/// `void rsx_geom_clear(rsx_geom* geom, const rsx_draw_backend* be)`: [`Geometry::clear`], before
/// the backend shuts down or its heap is reset.
///
/// # Safety
///
/// As [`rsx_geom_present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_geom_clear(geom: *mut Geometry, be: *const Backend) {
    // SAFETY: the caller's contract.
    if let (Some(g), Some(be)) = unsafe { (geom.as_mut(), be.as_ref()) } {
        g.clear(be);
    }
}

/// `void rsx_geom_held(const rsx_geom* geom, u64* whole, u64* blocks)`: [`Geometry::held`].
///
/// # Safety
///
/// `geom` is null or live; the others are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_geom_held(geom: *const Geometry, whole: *mut u64, blocks: *mut u64) {
    // SAFETY: the caller's contract.
    let held = unsafe { geom.as_ref() }.map_or((0, 0), Geometry::held);
    // SAFETY: the caller's contract.
    unsafe {
        whole.write(held.0);
        blocks.write(held.1);
    }
}

/// The group a sink's `user` holds.
///
/// # Safety
///
/// `user` is a live [`Geometry`] nothing else refers to.
const unsafe fn group<'a>(user: *mut c_void) -> &'a mut Group {
    // SAFETY: the caller's contract.
    unsafe { &mut (*user.cast::<Geometry>()).group }
}

/// `rsx_dispatch_sink.begin`.
///
/// # Safety
///
/// As a sink of a dispatcher whose `user` is an `rsx_geom`: `rsx` is that dispatcher.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_geom_begin(user: *mut c_void, rsx: *const Rsx, _prim: u32) {
    // SAFETY: the caller's contract.
    unsafe { group(user).begin(&*rsx) }
}

/// `rsx_dispatch_sink.draw_arrays`.
///
/// # Safety
///
/// As [`rsx_geom_begin`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_geom_draw_arrays(
    user: *mut c_void,
    _: *const Rsx,
    first: u32,
    n: u32,
) {
    // SAFETY: the caller's contract.
    unsafe { group(user) }.draw_arrays(first, n);
}

/// `rsx_dispatch_sink.draw_index_array`.
///
/// # Safety
///
/// As [`rsx_geom_begin`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_geom_draw_indices(
    user: *mut c_void,
    _: *const Rsx,
    first: u32,
    n: u32,
) {
    // SAFETY: the caller's contract.
    unsafe { group(user) }.draw_indices(first, n);
}

/// `rsx_dispatch_sink.inline_array`.
///
/// # Safety
///
/// As [`rsx_geom_begin`]; `data` holds `bytes` until the next BEGIN.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_geom_inline_array(
    user: *mut c_void,
    rsx: *const Rsx,
    data: *const u8,
    bytes: u32,
) {
    // SAFETY: the caller's contract.
    unsafe { group(user).inline_array(&*rsx, data, bytes) }
}

/// `rsx_dispatch_sink.immediate_vertex`.
///
/// # Safety
///
/// As [`rsx_geom_begin`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_geom_immediate_vertex(user: *mut c_void, rsx: *const Rsx) {
    // SAFETY: the caller's contract.
    unsafe { group(user).immediate_vertex(&*rsx) }
}
