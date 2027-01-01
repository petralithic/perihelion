//! The draw engine's backend: `rsx_draw_backend`, whose header (`rsx_draw_engine.h`) says what each entry
//! does. `user` is not used: the proxy that calls these keeps the table it was given first, and the engine can
//! be opened again. The draw engine calls them one after another, on the thread that draws; what it points to
//! is readable, and so is what is bound, until something else is.

use super::copies::Rect;
use super::lists::{self, Kept};
use super::snapshots::Read;
use super::state::{Call, Table, draw_bound};
use super::table::{self, end_of};
use super::textures::{self, Rows};
use super::{Engine, display};
use crate::rsx::be_proxy::backend::{Backend, Enum, MAX_TEXTURES, SamplerDesc};
use crate::rsx::draw::render_state::RenderState;
use crate::rsx::ffi::rsx_fx_depth_written;
use crate::rsx::vertex_fetch::Layout;
use crate::rsx::vulkan::geometry::{Gpu, ffi::indices};
use crate::rsx::vulkan::programs::ffi as programs;
use crate::rsx::vulkan::start;
use crate::rsx::vulkan::{batches, geometry};
use ash::vk::{self, ImageAspectFlags as Aspects};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

type User = *mut c_void;

const TRIANGLES: u32 = 4;

/// Calls that return something the draw engine waits on, for the stats.
#[derive(Clone, Copy)]
pub enum Asked {
    Texture,
    Colour,
    View,
    Depth,
    DepthCopy,
    ColourCopy,
    Pipeline,
    Mesh,
    ReadBack,
    Blit,
}

const KINDS: usize = Asked::Blit as usize + 1;
static ASKED: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

impl Asked {
    fn count(self) {
        ASKED[self as usize].fetch_add(1, Relaxed);
    }

    /// How many since the last look.
    pub fn take(self) -> u64 {
        ASKED[self as usize].swap(0, Relaxed)
    }
}

/// # Safety
/// As the table's entries: on the thread that draws, with nothing of the engine in use.
unsafe fn now<'a>() -> Option<&'a mut Table> {
    // SAFETY: the caller's contract; one that is there is live until it is closed.
    unsafe { table::current().as_mut() }
}

/// Entries that do nothing, and give 0, without an open engine.
macro_rules! entries {
    ($(
        $(#[$m:meta])*
        fn $name:ident($t:ident $(, $arg:ident: $ty:ty)*) $(-> $r:ty)? $body:block
    )*) => {$(
        $(#[$m])*
        unsafe extern "C" fn $name(_user: User $(, $arg: $ty)*) $(-> $r)? {
            // SAFETY: the table's contract.
            let Some($t) = (unsafe { now() }) else {
                return Default::default();
            };
            $body
        }
    )*};
}

/// The same for what the engine alone does.
macro_rules! engine_entries {
    ($(
        $(#[$m:meta])*
        fn $name:ident($e:ident $(, $arg:ident: $ty:ty)*) $(-> $r:ty)? $body:block
    )*) => {
        entries! {$(
            $(#[$m])*
            fn $name(t $(, $arg: $ty)*) $(-> $r)? {
                let $e: &mut Engine = t.engine();
                $body
            }
        )*}
    };
}

/// The object's number, 0 for none.
fn number(n: Option<u32>) -> u32 {
    n.unwrap_or(0)
}

const fn rect(x: u32, y: u32, w: u32, h: u32) -> Rect {
    Rect {
        at: [x, y],
        size: [w, h],
    }
}

engine_entries! {
    fn release(e, object: u32) {
        e.release(object);
    }

    fn colour_target(e, format: Enum, w: u32, h: u32, seed: *const c_void, pitch: u32) -> u32 {
        Asked::Colour.count();
        let format = format as u32;
        let bytes = textures::colour_format(format).map_or(0, |(_, bpp)| w as usize * bpp as usize);
        let seed = (!seed.is_null() && pitch != 0).then_some(Rows {
            from: seed.cast(),
            pitch,
            rows: h,
            bytes,
        });
        number(e.colour_target(format, [w, h], seed))
    }

    fn depth_target(e, w: u32, h: u32) -> u32 {
        Asked::Depth.count();
        number(e.depth_target([w, h]))
    }

    /// It waits for a pass on the target.
    fn clear_colour(e, colour: u32, rgba: *const f32) {
        // SAFETY: the table's contract: four of them.
        e.clear_colour(colour, unsafe { *rgba.cast::<[f32; 4]>() });
    }

    fn clear_depth(e, depth: u32, flags: u32, value: f32, stencil: u8) {
        // RSX_BE_CLEAR_DEPTH and RSX_BE_CLEAR_STENCIL.
        let mut aspects = Aspects::empty();
        for (bit, aspect) in [(1, Aspects::DEPTH), (2, Aspects::STENCIL)] {
            if flags & bit != 0 {
                aspects |= aspect;
            }
        }
        e.clears_scene(depth, aspects.contains(Aspects::DEPTH));
        e.clear_depth(depth, aspects, value, stencil);
    }

    fn texture(e, format: Enum, w: u32, h: u32, levels: u32, faces: u32, remap: u32, rsx_format: u32) -> u32 {
        Asked::Texture.count();
        let swizzle = textures::channels(remap, rsx_format);
        number(e.texture(format as u32, [w, h], levels, faces == 6, swizzle))
    }

    fn upload(
        e, texture: u32, face: u32, level: u32, w: u32, h: u32, from: *const c_void, pitch: u32, rows: u32
    ) {
        // SAFETY: the table's contract.
        unsafe { e.upload(texture, [face, level], [w, h], (from.cast(), pitch, rows)) };
    }

    /// Bound beside the texture on unit 0, 0 for none: normals, roughness and metal, light given off.
    fn texture_maps(e, texture: u32, maps: *const u32) {
        // SAFETY: the table's contract: three of them.
        e.texture_maps(texture, unsafe { *maps.cast::<[u32; 3]>() });
    }

    fn surface_view(e, colour: u32, remap: u32, rsx_format: u32) -> u32 {
        Asked::View.count();
        number(e.surface_view(colour, remap, rsx_format))
    }

    fn colour_copy(e, colour: u32, w: u32, h: u32) -> u32 {
        Asked::ColourCopy.count();
        number(e.colour_copy(colour, [w, h]))
    }

    fn depth_copy_sized(e, depth: u32, w: u32, h: u32, whole_w: u32, whole_h: u32) -> u32 {
        Asked::DepthCopy.count();
        number(e.depth_copy(depth, [w, h], [whole_w, whole_h], Read::Any))
    }

    fn blit(
        e, from: u32, sx: u32, sy: u32, sw: u32, sh: u32, to: u32, dx: u32, dy: u32, dw: u32, dh: u32
    ) -> c_int {
        Asked::Blit.count();
        rsx_fx_depth_written(to);
        let (a, b) = (rect(sx, sy, sw, sh), rect(dx, dy, dw, dh));
        e.blit((from, a), (to, b)).into()
    }

    /// The built-in renderer's scene, into a corner of two targets.
    fn put_scene(e, colour: u32, depth: u32, w: u32, h: u32) {
        rsx_fx_depth_written(depth);
        // SAFETY: the table's contract: the targets are live, or 0.
        unsafe { e.put_scene([colour, depth], [w, h]) };
    }

    /// For a new level.
    fn forget_meshes(e) {
        if batches::recording().is_some() {
            // SAFETY: there are no semaphores.
            unsafe { e.submit(true, vk::Semaphore::null(), vk::Semaphore::null()) };
        }
        geometry::ffi::forget_all();
    }

    fn pipeline(
        e, vertex: *const c_char, fragment: *const c_char, state: *const c_void, layout: *const c_void, stride: u32,
        format: Enum, targets: u32
    ) -> u32 {
        Asked::Pipeline.count();
        if vertex.is_null() || fragment.is_null() || stride == 0 {
            return 0;
        }
        // SAFETY: the table's contract: an `rsx_be_render_state` and an `rsx_vertex_layout_plan`.
        let (state, layout) = unsafe { (state.cast::<RenderState>().as_ref(), layout.cast::<Layout>().as_ref()) };
        let Some((state, layout)) = state.zip(layout) else {
            return 0;
        };
        // SAFETY: the table's contract.
        let (vertex, fragment) = unsafe { (CStr::from_ptr(vertex), CStr::from_ptr(fragment)) };
        programs::create(&programs::New {
            vertex,
            fragment,
            state: *state,
            slots: layout.count.into(),
            stride,
            format,
            targets,
            can: e.programs_can(),
        })
    }
}

/// 0 when it is there.
unsafe extern "C" fn read_back(
    _user: User,
    object: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    out: *mut c_void,
    pitch: u32,
) -> c_int {
    Asked::ReadBack.count();
    // SAFETY: the table's contract.
    let done = unsafe {
        now().is_some_and(|t| {
            t.engine()
                .read_back(object, rect(x, y, w, h), out.cast(), pitch)
        })
    };
    -c_int::from(!done)
}

unsafe extern "C" fn depth_copy(user: User, depth: u32, w: u32, h: u32) -> u32 {
    // SAFETY: the same contract.
    unsafe { depth_copy_sized(user, depth, w, h, w, h) }
}

unsafe extern "C" fn present(_user: User, surface: u32) {
    // SAFETY: the table's contract.
    unsafe { display::present(surface) };
}

/// Every submission has already completed.
const unsafe extern "C" fn submit_and_wait(_user: User, _reason: u32) {}

/// Whether a depth read whole is read where it is, so that the draw engine takes a copy at the drawn size as the
/// whole target and scales its readers to the drawn area.
unsafe extern "C" fn depth_reads_whole(_user: User) -> c_int {
    table::reads_whole().into()
}

unsafe extern "C" fn mesh_upload(
    _user: User,
    vertices: *const c_void,
    vbytes: u32,
    indices: *const u32,
    ibytes: u32,
) -> u32 {
    Asked::Mesh.count();
    // SAFETY: the table's contract.
    unsafe { geometry::ffi::keep((vertices.cast(), vbytes), (indices.cast(), ibytes)) }
}

unsafe extern "C" fn mesh_release(_user: User, mesh: u32) {
    geometry::ffi::let_go(mesh);
}

/// Any thread.
unsafe extern "C" fn mesh_failed(_user: User, mesh: u32) -> c_int {
    (!geometry::is_live(mesh)).into()
}

unsafe extern "C" fn pipeline_release(_user: User, pipeline: u32) {
    programs::release(pipeline);
    // SAFETY: the table's contract.
    if let Some(t) = unsafe { now() } {
        t.pipeline_released(pipeline);
    }
}

entries! {
    fn bind_targets(t, surfaces: *const u32, count: u32, depth: u32) {
        let none = [0; 4];
        let count = (count as usize).min(none.len());
        let colours = if surfaces.is_null() {
            &none[..count]
        } else {
            // SAFETY: the table's contract.
            unsafe { std::slice::from_raw_parts(surfaces, count) }
        };
        t.bind_targets(colours, depth);
    }

    fn bind_pipeline(t, pipeline: u32) {
        t.bind_pipeline(pipeline);
    }

    fn bind_vertex_constants(t, data: *const c_void, bytes: u32) {
        t.bind_vertex_constants(data.cast(), bytes);
    }

    fn bind_pixel_constants(t, data: *const c_void, bytes: u32) {
        let block = if data.is_null() {
            &[]
        } else {
            // SAFETY: the table's contract.
            unsafe { std::slice::from_raw_parts(data.cast::<u8>(), bytes as usize) }
        };
        t.bind_pixel_constants(block);
    }

    fn bind_textures(t, textures: *const u32, samplers: *const SamplerDesc, units: u32) {
        // SAFETY: the table's contract: both are null or for all 16 units.
        let textures = unsafe { textures.cast::<[u32; MAX_TEXTURES]>().as_ref() };
        // SAFETY: as above.
        let samplers = unsafe { samplers.cast::<[SamplerDesc; MAX_TEXTURES]>().as_ref() };
        t.bind_textures(textures.unwrap_or(&[0; MAX_TEXTURES]), samplers, units);
    }

    fn bind_vertex_textures(t, _textures: *const u32, _samplers: *const SamplerDesc, units: u32) {
        t.bind_vertex_textures(units);
    }

    fn set_viewport(t, x: f32, y: f32, w: f32, h: f32) {
        let b = t.bindings();
        (b.viewport, b.has_viewport) = ([x, y, w, h], 1);
    }

    fn set_scissor(t, x: u32, y: u32, w: u32, h: u32) {
        let b = t.bindings();
        (b.scissor, b.has_scissor) = ([x, y, w, h], 1);
    }

    fn set_stencil_ref(t, stencil: u32) {
        t.bindings().stencil = stencil;
    }

    /// The game's half-resolution particles. On the RSX a 480x352 surface at 4x, so their shader ran once per 2x2
    /// block of the final image while blending and depth still touched every pixel. Drawn at 960x704 it ran four
    /// times as often: nothing on a desktop GPU, but the glass burst at the start of the Great Clock took 500 to
    /// 700 ms a frame on the Thor's Adreno 740. A 2x2 shading rate is the same thing the RSX did.
    /// `APH_HALF_RATE=0` turns it off.
    fn set_half_rate(t, on: u32) {
        t.bindings().half_rate = on;
    }

    fn visibility(t, what: u32, arg: u32) {
        t.engine.visibility(what, arg);
    }

    fn set_blend_color(t, rgba: *const f32) {
        // SAFETY: the table's contract: four of them.
        t.bindings().blend = unsafe { *rgba.cast::<[f32; 4]>() };
    }

    fn set_depth_bias(t, units: f32, factor: f32) {
        t.bindings().bias = [units, factor];
    }
}

/// # Safety
/// As the table's entries; what `c` points to is readable.
unsafe fn draw(c: &Call) {
    let t = table::current();
    // A mesh that gave way to another is not drawn.
    if !t.is_null() && (c.mesh == 0 || geometry::is_live(c.mesh)) {
        // SAFETY: the caller's contract.
        unsafe { draw_bound(&mut *t, c) };
    }
}

unsafe extern "C" fn draw_given(
    _user: User,
    topology: Enum,
    vertices: *const c_void,
    vertex_count: u32,
    stride: u32,
    indices: *const u32,
    index_count: u32,
) {
    let c = Call {
        vertices: vertices.cast(),
        indices: indices.cast(),
        index_count,
        ..Call::new(topology as u32, vertex_count, stride)
    };
    // SAFETY: the table's contract.
    unsafe { draw(&c) };
}

unsafe extern "C" fn draw_mesh(
    _user: User,
    topology: Enum,
    mesh: u32,
    vertex_count: u32,
    stride: u32,
    index_count: u32,
) {
    let c = Call {
        mesh,
        index_count,
        ..Call::new(topology as u32, vertex_count, stride)
    };
    if mesh != 0 {
        // SAFETY: the table's contract.
        unsafe { draw(&c) };
    }
}

/// A mesh's vertices by the draw's own indices.
unsafe extern "C" fn draw_mesh_by(
    _user: User,
    topology: Enum,
    mesh: u32,
    vertex_count: u32,
    stride: u32,
    indices: *const u32,
    index_count: u32,
    base: c_int,
) {
    let c = Call {
        mesh,
        own_indices: true,
        indices: indices.cast(),
        index_count,
        base,
        ..Call::new(topology as u32, vertex_count, stride)
    };
    if mesh != 0 && !indices.is_null() && index_count != 0 {
        // SAFETY: the table's contract.
        unsafe { draw(&c) };
    }
}

/// The same for triangles by the guest's indices, 16 bits and big-endian, swapped as they are copied.
unsafe extern "C" fn draw_mesh_by_guest(
    _user: User,
    mesh: u32,
    vertex_count: u32,
    stride: u32,
    indices: *const u8,
    index_count: u32,
    base: c_int,
) {
    let c = Call {
        mesh,
        own_indices: true,
        indices,
        index_count,
        base,
        guest_indices: true,
        ..Call::new(TRIANGLES, vertex_count, stride)
    };
    if mesh != 0 && !indices.is_null() && index_count != 0 {
        // SAFETY: the table's contract.
        unsafe { draw(&c) };
    }
}

/// The same for a list that is kept: see [`super::lists`].
#[allow(clippy::too_many_arguments, reason = "the table's")]
unsafe extern "C" fn draw_mesh_by_kept(
    _user: User,
    mesh: u32,
    vertex_count: u32,
    stride: u32,
    indices: *const u8,
    index_count: u32,
    base: c_int,
    list: u32,
) -> *const u8 {
    // SAFETY: the table's contract: this thread alone draws, and the indices are readable.
    let kept = unsafe {
        let lists = table::current().as_mut().map(|t| &mut t.engine.lists);
        lists.filter(|_| index_count != 0).and_then(|lists| {
            if indices.is_null() {
                return lists.find(list);
            }
            let from = std::slice::from_raw_parts(indices, index_count as usize * 2);
            Some(lists.keep(list, from, &Gpu))
        })
    };
    let Some(Kept { at, .. }) = kept else {
        return std::ptr::null();
    };
    let c = Call {
        mesh,
        own_indices: true,
        indices: at,
        index_count,
        base,
        kept,
        ..Call::new(TRIANGLES, vertex_count, stride)
    };
    if mesh != 0 {
        // SAFETY: the table's contract.
        unsafe { draw(&c) };
    }
    at
}

/// Pieces of a mesh's triangles, a cluster cut say, each (first, count) of its indices.
unsafe extern "C" fn draw_mesh_pieces(
    _user: User,
    mesh: u32,
    vertex_count: u32,
    stride: u32,
    ranges: *const u32,
    range_count: u32,
) {
    if mesh == 0 || ranges.is_null() || range_count == 0 {
        return;
    }
    let ranges = ranges.cast::<[u32; 2]>();
    let (_, there) = indices(mesh);
    // SAFETY: the table's contract.
    let pieces = unsafe { std::slice::from_raw_parts(ranges, range_count as usize) };
    let Some(index_count) = end_of(pieces, there) else {
        return;
    };
    let c = Call {
        mesh,
        index_count,
        ranges,
        range_count,
        ..Call::new(TRIANGLES, vertex_count, stride)
    };
    // SAFETY: the table's contract.
    unsafe { draw(&c) };
}

/// The size is the display's, which was planned with the start.
unsafe extern "C" fn init(_user: User, _w: u32, _h: u32) -> c_int {
    if !start::open_engine() {
        return -1;
    }
    // SAFETY: the table's contract.
    unsafe { display::texture_options() };
    0
}

unsafe extern "C" fn shutdown(_user: User) {
    start::close_engine();
}

struct Shared(Backend);
// SAFETY: it is never written to again, and its `user` is null.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

/// What the draw engine draws through.
pub fn table() -> *const Backend {
    static TABLE: OnceLock<Shared> = OnceLock::new();
    let t = TABLE.get_or_init(|| {
        Shared(Backend {
            init: Some(init),
            shutdown: Some(shutdown),
            present: Some(present),
            submit_and_wait: Some(submit_and_wait),
            texture_create: Some(texture),
            texture_upload: Some(upload),
            texture_release: Some(release),
            texture_maps: Some(texture_maps),
            color_target_create: Some(colour_target),
            color_target_release: Some(release),
            surface_view: Some(surface_view),
            depth_target_create: Some(depth_target),
            depth_target_release: Some(release),
            depth_snapshot: Some(depth_copy),
            depth_snapshot_sized: Some(depth_copy_sized),
            depth_reads_whole: Some(depth_reads_whole),
            color_snapshot: Some(colour_copy),
            blit: Some(blit),
            clear_color: Some(clear_colour),
            clear_depth_stencil: Some(clear_depth),
            readback: Some(read_back),
            pipeline_create: Some(pipeline),
            pipeline_release: Some(pipeline_release),
            bind_targets: Some(bind_targets),
            bind_pipeline: Some(bind_pipeline),
            bind_vs_constants: Some(bind_vertex_constants),
            bind_ps_constants: Some(bind_pixel_constants),
            bind_textures: Some(bind_textures),
            bind_vertex_textures: Some(bind_vertex_textures),
            set_viewport: Some(set_viewport),
            set_scissor: Some(set_scissor),
            set_stencil_ref: Some(set_stencil_ref),
            set_half_rate: Some(set_half_rate),
            visibility: Some(visibility),
            set_depth_bias: Some(set_depth_bias),
            set_blend_color: Some(set_blend_color),
            geom_upload: Some(mesh_upload),
            geom_release: Some(mesh_release),
            geom_failed: Some(mesh_failed),
            geom_reset: Some(forget_meshes),
            draw: Some(draw_given),
            draw_cached: Some(draw_mesh),
            draw_cached_vi: Some(draw_mesh_by),
            draw_cached_vi16: Some(draw_mesh_by_guest),
            draw_cached_kept16: lists::wanted().then_some(draw_mesh_by_kept as _),
            draw_cached_ranges: Some(draw_mesh_pieces),
            put_scene: Some(put_scene),
            ..Backend::EMPTY
        })
    });
    &raw const t.0
}
