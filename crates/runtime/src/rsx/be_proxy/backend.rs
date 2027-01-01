//! `rsx_draw_backend` (`libs/video/rsx_draw_engine.h`): the draw engine's table of backend
//! functions, field for field, and the one value type the proxy copies, the sampler.

use std::ffi::{c_char, c_int, c_void};

/// `rsx_be_format` and `rsx_topology`: C enums, passed as `int`.
pub type Enum = c_int;
type User = *mut c_void;

/// `rsx_be_sampler_desc`: 20 bytes, `pad` always 0.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SamplerDesc {
    pub min_linear: u8,
    pub mag_linear: u8,
    pub mip_linear: u8,
    pub mip_present: u8,
    pub wrap_s: u8,
    pub wrap_t: u8,
    pub wrap_r: u8,
    pub pad: u8,
    pub min_lod: f32,
    pub max_lod: f32,
    pub border: u32,
}
const _: () = assert!(size_of::<SamplerDesc>() == 20);

/// `RSX_BE_MAX_TEXTURES` (`RSX_DSP_NUM_TEXTURES`).
pub const MAX_TEXTURES: usize = 16;
/// `RSX_BE_MAX_COLOR_TARGETS`.
pub const MAX_COLOR_TARGETS: usize = 4;

/// What the draw engine says about visibility (`RSX_BE_VISIBILITY_*`).
pub mod visibility {
    /// The count of visible pixels begins again.
    pub const CLEAR: u32 = 0;
    /// The draws from here on are counted, or with 0 not.
    pub const COUNT: u32 = 1;
    /// The count so far is this report's, whose numbers go up from 1.
    pub const REPORT: u32 = 2;
    /// The draws from here on are made only when this report's count isn't 0. With 0 they all are.
    pub const WAIT: u32 = 3;
    /// A draw that should have been counted could not be: the count since the last clear is not known.
    pub const LOST: u32 = 4;
}

macro_rules! table {
    ($($(#[$m:meta])* $name:ident: $ty:ty,)*) => {
        /// `rsx_draw_backend`. Every function is optional here; the engine treats the ones the
        /// header calls required as present.
        #[repr(C)]
        #[derive(Clone, Copy)]
        pub struct Backend { $($(#[$m])* pub $name: $ty,)* }
    };
}

table! {
    user: User,
    init: Option<unsafe extern "C" fn(User, u32, u32) -> c_int>,
    shutdown: Option<unsafe extern "C" fn(User)>,
    submit_and_wait: Option<unsafe extern "C" fn(User, u32)>,
    texture_create: Option<unsafe extern "C" fn(User, Enum, u32, u32, u32, u32, u32, u32) -> u32>,
    texture_upload: Option<unsafe extern "C" fn(User, u32, u32, u32, u32, u32, *const c_void, u32, u32)>,
    texture_release: Option<unsafe extern "C" fn(User, u32)>,
    color_target_create: Option<unsafe extern "C" fn(User, Enum, u32, u32, *const c_void, u32) -> u32>,
    color_target_release: Option<unsafe extern "C" fn(User, u32)>,
    color_target_write: Option<unsafe extern "C" fn(User, u32, u32, u32, u32, u32, *const c_void, u32)>,
    surface_view: Option<unsafe extern "C" fn(User, u32, u32, u32) -> u32>,
    depth_target_create: Option<unsafe extern "C" fn(User, u32, u32) -> u32>,
    depth_target_release: Option<unsafe extern "C" fn(User, u32)>,
    depth_snapshot: Option<unsafe extern "C" fn(User, u32, u32, u32) -> u32>,
    color_snapshot: Option<unsafe extern "C" fn(User, u32, u32, u32) -> u32>,
    blit: Option<unsafe extern "C" fn(User, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32) -> c_int>,
    pipeline_create: Option<
        unsafe extern "C" fn(User, *const c_char, *const c_char, *const c_void, *const c_void, u32, Enum, u32) -> u32,
    >,
    pipeline_release: Option<unsafe extern "C" fn(User, u32)>,
    bind_targets: Option<unsafe extern "C" fn(User, *const u32, u32, u32)>,
    bind_pipeline: Option<unsafe extern "C" fn(User, u32)>,
    bind_vs_constants: Option<unsafe extern "C" fn(User, *const c_void, u32)>,
    bind_ps_constants: Option<unsafe extern "C" fn(User, *const c_void, u32)>,
    bind_textures: Option<unsafe extern "C" fn(User, *const u32, *const SamplerDesc, u32)>,
    bind_vertex_textures: Option<unsafe extern "C" fn(User, *const u32, *const SamplerDesc, u32)>,
    set_viewport: Option<unsafe extern "C" fn(User, f32, f32, f32, f32)>,
    set_scissor: Option<unsafe extern "C" fn(User, u32, u32, u32, u32)>,
    set_stencil_ref: Option<unsafe extern "C" fn(User, u32)>,
    set_depth_bounds: Option<unsafe extern "C" fn(User, f32, f32)>,
    /// Draws shade once per 2x2 pixels, as a 4x surface does on the RSX.
    set_half_rate: Option<unsafe extern "C" fn(User, u32)>,
    draw: Option<unsafe extern "C" fn(User, Enum, *const c_void, u32, u32, *const u32, u32)>,
    clear_color: Option<unsafe extern "C" fn(User, u32, *const f32)>,
    clear_depth_stencil: Option<unsafe extern "C" fn(User, u32, u32, f32, u8)>,
    present: Option<unsafe extern "C" fn(User, u32)>,
    readback: Option<unsafe extern "C" fn(User, u32, u32, u32, u32, u32, *mut c_void, u32) -> c_int>,
    depth_snapshot_sized: Option<unsafe extern "C" fn(User, u32, u32, u32, u32, u32) -> u32>,
    depth_reads_whole: Option<unsafe extern "C" fn(User) -> c_int>,
    geom_upload: Option<unsafe extern "C" fn(User, *const c_void, u32, *const u32, u32) -> u32>,
    geom_release: Option<unsafe extern "C" fn(User, u32)>,
    draw_cached: Option<unsafe extern "C" fn(User, Enum, u32, u32, u32, u32)>,
    bind_vs_constants_delta: Option<unsafe extern "C" fn(User, *const c_void, u32, u32, u32)>,
    draw_cached_vi: Option<unsafe extern "C" fn(User, Enum, u32, u32, u32, *const u32, u32, c_int)>,
    set_depth_bias: Option<unsafe extern "C" fn(User, f32, f32)>,
    set_blend_color: Option<unsafe extern "C" fn(User, *const f32)>,
    texture_failed: Option<unsafe extern "C" fn(User, u32) -> c_int>,
    depth_readback: Option<unsafe extern "C" fn(User, u32, u32, u32, u32, u32, *mut f32, u32) -> c_int>,
    texture_create_3d: Option<unsafe extern "C" fn(User, Enum, u32, u32, u32, u32, u32, u32) -> u32>,
    texture_upload_3d: Option<unsafe extern "C" fn(User, u32, u32, u32, u32, u32, *const c_void, u32)>,
    texture_upload_ordered: c_int,
    depth_as_color: Option<unsafe extern "C" fn(User, u32, u32, u32, u32) -> u32>,
    clear_color_rect: Option<unsafe extern "C" fn(User, u32, *const f32, u32, u32, u32, u32)>,
    clear_depth_stencil_rect: Option<unsafe extern "C" fn(User, u32, u32, f32, u8, u32, u32, u32, u32)>,
    draw_cached_vi16: Option<unsafe extern "C" fn(User, u32, u32, u32, *const u8, u32, c_int)>,
    texture_maps: Option<unsafe extern "C" fn(User, u32, *const u32)>,
    draw_cached_ranges: Option<unsafe extern "C" fn(User, u32, u32, u32, *const u32, u32)>,
    geom_failed: Option<unsafe extern "C" fn(User, u32) -> c_int>,
    geom_reset: Option<unsafe extern "C" fn(User)>,
    /// `what` of [`visibility`], in order with the draws.
    visibility: Option<unsafe extern "C" fn(User, u32, u32)>,

    /// `draw_cached_vi16` of a list the backend keeps under the name that comes last, for the frame
    /// whose number is the name's upper half: its bytes come once, and null after that. Gives
    /// where they lie, in the host's order, until a name of another frame comes; null when they are
    /// not there. With geometry 0 nothing is drawn.
    draw_cached_kept16:
        Option<unsafe extern "C" fn(User, u32, u32, u32, *const u8, u32, c_int, u32) -> *const u8>,

    /// The game's own renderer puts its picture and depth in a colour and a depth target, as large as
    /// said from their first corner, before the draws that come next ([`crate::rsx::own_scene`]).
    put_scene: Option<unsafe extern "C" fn(User, u32, u32, u32, u32)>,
}

// 59 pointer-sized slots on 64-bit hosts (the `int` padded to one), as crates/mesh counts them.
#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<Backend>() == 59 * 8);

impl Backend {
    /// A table with every slot empty.
    pub const EMPTY: Self = Self {
        user: std::ptr::null_mut(),
        init: None,
        shutdown: None,
        submit_and_wait: None,
        texture_create: None,
        texture_upload: None,
        texture_release: None,
        color_target_create: None,
        color_target_release: None,
        color_target_write: None,
        surface_view: None,
        depth_target_create: None,
        depth_target_release: None,
        depth_snapshot: None,
        color_snapshot: None,
        blit: None,
        pipeline_create: None,
        pipeline_release: None,
        bind_targets: None,
        bind_pipeline: None,
        bind_vs_constants: None,
        bind_ps_constants: None,
        bind_textures: None,
        bind_vertex_textures: None,
        set_viewport: None,
        set_scissor: None,
        set_stencil_ref: None,
        set_depth_bounds: None,
        set_half_rate: None,
        draw: None,
        clear_color: None,
        clear_depth_stencil: None,
        present: None,
        readback: None,
        depth_snapshot_sized: None,
        depth_reads_whole: None,
        geom_upload: None,
        geom_release: None,
        draw_cached: None,
        bind_vs_constants_delta: None,
        draw_cached_vi: None,
        set_depth_bias: None,
        set_blend_color: None,
        texture_failed: None,
        depth_readback: None,
        texture_create_3d: None,
        texture_upload_3d: None,
        texture_upload_ordered: 0,
        depth_as_color: None,
        clear_color_rect: None,
        clear_depth_stencil_rect: None,
        draw_cached_vi16: None,
        texture_maps: None,
        draw_cached_ranges: None,
        geom_failed: None,
        geom_reset: None,
        visibility: None,
        draw_cached_kept16: None,
        put_scene: None,
    };
}
