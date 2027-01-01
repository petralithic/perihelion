//! The C names of [`super`] (`libs/video/rsx_dispatch.h`) for the draw engine and the
//! backends, which are still C. A null pointer does nothing (or reads as zero).

use std::ffi::c_int;

use super::{
    DMA_HANDLE_MAIN, LOCAL, M_CLEAR_COLOR_VALUE, M_CLEAR_DEPTH_VALUE, M_COLOR0_OFFSET,
    M_COLOR0_PITCH, M_COLOR1_OFFSET, M_COLOR1_PITCH, M_COLOR2_OFFSET, M_COLOR2_PITCH,
    M_COLOR3_OFFSET, M_COLOR3_PITCH, M_DMA_COLOR0, M_DMA_COLOR1, M_DMA_COLOR2, M_DMA_COLOR3,
    M_DMA_ZETA, M_FP_ACTIVE_PROGRAM, M_FP_CONTROL, M_IDXBUF_FORMAT, M_IDXBUF_OFFSET,
    M_RESTART_INDEX, M_RESTART_INDEX_ENABLE, M_RT_ENABLE, M_RT_FORMAT, M_RT_HORIZ, M_RT_VERT,
    M_TEX_OFFSET, M_TEX_SIZE1, M_VB_ELEMENT_BASE, M_VERTEX_DATA_BASE, M_VERTEX_TEXTURE,
    M_VIEWPORT_HORIZ, M_VIEWPORT_SCALE, M_VIEWPORT_TRANSLATE, M_VIEWPORT_VERT, M_VP_START_FROM_ID,
    M_VTXBUF_OFFSET, M_VTXFMT, M_WINDOW_OFFSET, M_ZETA_OFFSET, M_ZETA_PITCH, MAIN, NUM_ATTR,
    NUM_TEXTURES, NUM_VERTEX_TEXTURES, Rsx, Sink,
};

const fn location(dma: u32) -> u32 {
    if dma == DMA_HANDLE_MAIN { MAIN } else { LOCAL }
}

/// A texture format word's location: DMA context 2 is main memory.
const fn tex_location(fmt: u32) -> u32 {
    if fmt & 3 == 2 { MAIN } else { LOCAL }
}

/// `rsx_dsp_surface`.
#[repr(C)]
#[derive(Default, PartialEq, Eq, Debug)]
pub struct Surface {
    pub color_format: u32,
    pub depth_format: u32,
    pub raster_type: u32,
    pub clip_x: u32,
    pub clip_y: u32,
    pub clip_w: u32,
    pub clip_h: u32,
    pub color_offset: [u32; 4],
    pub color_pitch: [u32; 4],
    pub color_location: [u32; 4],
    pub color_target: u32,
    pub zeta_offset: u32,
    pub zeta_pitch: u32,
    pub zeta_location: u32,
    pub antialias: u32,
}

/// `rsx_dsp_viewport`.
#[repr(C)]
#[derive(Default, PartialEq, Debug)]
pub struct Viewport {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub scale: [f32; 4],
    pub translate: [f32; 4],
}

/// `rsx_dsp_vertex_attr`.
#[repr(C)]
#[derive(Default, PartialEq, Eq, Debug)]
pub struct VertexAttr {
    pub kind: u32,
    pub size: u32,
    pub stride: u32,
    pub frequency: u32,
    pub offset: u32,
    pub location: u32,
}

/// `rsx_dsp_index_array`.
#[repr(C)]
#[derive(Default, PartialEq, Eq, Debug)]
pub struct IndexArray {
    pub offset: u32,
    pub location: u32,
    pub is_u32: u32,
}

/// `rsx_dsp_texture`.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Texture {
    pub enabled: u32,
    pub offset: u32,
    pub location: u32,
    pub format: u32,
    pub dimension: u32,
    pub cubemap: u32,
    pub mipmaps: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub depth: u32,
    pub wrap: u32,
    pub remap: u32,
    pub filter: u32,
    pub control0: u32,
    pub border_color: u32,
}

/// `rsx_dsp_vertex_texture`.
#[repr(C)]
#[derive(Default, PartialEq, Eq, Debug)]
pub struct VertexTexture {
    pub enabled: u32,
    pub offset: u32,
    pub location: u32,
    pub format: u32,
    pub dimension: u32,
    pub cubemap: u32,
    pub mipmaps: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub depth: u32,
    pub wrap: u32,
    pub filter: u32,
    pub control0: u32,
    pub border_color: u32,
}

impl Surface {
    /// How far a pass reaches, in pixels: the clip's far corner, as its near one need not be the
    /// surface's. 0 for a side that has none.
    ///
    /// Quest for Booty and Tools of Destruction draw 704 rows into buffers of 720.
    #[must_use]
    pub const fn extent(&self) -> [u32; 2] {
        const fn end(at: u32, len: u32) -> u32 {
            if len == 0 { 0 } else { at + len }
        }
        [end(self.clip_x, self.clip_w), end(self.clip_y, self.clip_h)]
    }
}

impl Rsx {
    /// `SET_WINDOW_OFFSET`: where the window's corner is in the surface, x and y in pixels. The
    /// viewport places vertices in the window.
    #[must_use]
    pub const fn window_offset(&self) -> [i16; 2] {
        let v = self.reg(M_WINDOW_OFFSET);
        [v as i16, (v >> 16) as i16]
    }

    /// The colour field of `SURFACE_FORMAT`.
    #[must_use]
    pub const fn color_format(&self) -> u32 {
        self.reg(M_RT_FORMAT) & 0x1F
    }

    /// `rsx_dsp_get_surface`. The clip rectangle is in pixels, as the registers have it. The
    /// draw engine scales it by the grid it holds an antialiased surface at (`rsx::msaa`), so
    /// scaling it here as well (upstream f752e40f) would count the samples twice.
    #[must_use]
    pub fn surface(&self) -> Surface {
        let fmt = self.reg(M_RT_FORMAT);
        let (h, v) = (self.reg(M_RT_HORIZ), self.reg(M_RT_VERT));
        let r = |m| self.reg(m);
        Surface {
            color_format: fmt & 0x1F,
            depth_format: (fmt >> 5) & 7,
            raster_type: (fmt >> 8) & 0xF,
            clip_x: h & 0xFFFF,
            clip_w: h >> 16,
            clip_y: v & 0xFFFF,
            clip_h: v >> 16,
            color_offset: [
                M_COLOR0_OFFSET,
                M_COLOR1_OFFSET,
                M_COLOR2_OFFSET,
                M_COLOR3_OFFSET,
            ]
            .map(r),
            color_pitch: [
                M_COLOR0_PITCH,
                M_COLOR1_PITCH,
                M_COLOR2_PITCH,
                M_COLOR3_PITCH,
            ]
            .map(r),
            color_location: [M_DMA_COLOR0, M_DMA_COLOR1, M_DMA_COLOR2, M_DMA_COLOR3]
                .map(|m| location(r(m))),
            color_target: r(M_RT_ENABLE),
            zeta_offset: r(M_ZETA_OFFSET),
            zeta_pitch: r(M_ZETA_PITCH),
            zeta_location: location(r(M_DMA_ZETA)),
            antialias: (fmt >> 12) & 0xF,
        }
    }

    #[must_use]
    pub fn viewport(&self) -> Viewport {
        let (h, v) = (self.reg(M_VIEWPORT_HORIZ), self.reg(M_VIEWPORT_VERT));
        Viewport {
            x: h & 0xFFFF,
            w: h >> 16,
            y: v & 0xFFFF,
            h: v >> 16,
            scale: [0, 4, 8, 12].map(|o| f32::from_bits(self.reg(M_VIEWPORT_SCALE + o))),
            translate: [0, 4, 8, 12].map(|o| f32::from_bits(self.reg(M_VIEWPORT_TRANSLATE + o))),
        }
    }

    /// Attribute `index`'s array (VTXFMT and VTXBUF_OFFSET); all zero past the last.
    #[must_use]
    pub fn vertex_attr(&self, index: u32) -> VertexAttr {
        if index as usize >= NUM_ATTR {
            return VertexAttr::default();
        }
        let fmt = self.reg(M_VTXFMT + index * 4);
        let off = self.reg(M_VTXBUF_OFFSET + index * 4);
        VertexAttr {
            kind: fmt & 7,
            size: (fmt >> 4) & 0xF,
            stride: (fmt >> 8) & 0xFF,
            frequency: fmt >> 16,
            offset: off & 0x7FFF_FFFF,
            location: off >> 31,
        }
    }

    /// The registers [`Self::texture`] reads, as they are: OFFSET to BORDER_COLOR and CONTROL3. `unit`
    /// is one of the 16.
    #[must_use]
    pub fn texture_registers(&self, unit: u32) -> [u32; 9] {
        let mut out = [self.reg(M_TEX_SIZE1 + unit * 4); 9];
        let at = ((M_TEX_OFFSET + unit * 0x20) >> 2) as usize;
        out[..8].copy_from_slice(&self.regs[at..at + 8]);
        out
    }

    /// Fragment texture unit `unit`; all zero past the last. The offset is 31 bits (bit 31 is
    /// not part of it, so a main-memory texture at 0x82A22900 is found); the location comes
    /// from the format word.
    #[must_use]
    pub fn texture(&self, unit: u32) -> Texture {
        if unit as usize >= NUM_TEXTURES {
            return Texture::default();
        }
        let b = M_TEX_OFFSET + unit * 0x20;
        let fmt = self.reg(b + 0x04);
        let control0 = self.reg(b + 0x0C);
        let rect = self.reg(b + 0x18);
        let size1 = self.reg(M_TEX_SIZE1 + unit * 4);
        Texture {
            enabled: control0 >> 31,
            offset: self.reg(b) & 0x7FFF_FFFF,
            location: tex_location(fmt),
            format: (fmt >> 8) & 0xFF,
            dimension: (fmt >> 4) & 0xF,
            cubemap: (fmt >> 2) & 1,
            mipmaps: fmt >> 16,
            width: rect >> 16,
            height: rect & 0xFFFF,
            pitch: size1 & 0xF_FFFF,
            depth: size1 >> 20,
            wrap: self.reg(b + 0x08),
            remap: self.reg(b + 0x10),
            filter: self.reg(b + 0x14),
            control0,
            border_color: self.reg(b + 0x1C),
        }
    }

    /// Vertex texture unit `unit` (0x0900 + 0x20u, CONTROL3 at +0x10); all zero past the last.
    #[must_use]
    pub fn vertex_texture(&self, unit: u32) -> VertexTexture {
        if unit as usize >= NUM_VERTEX_TEXTURES {
            return VertexTexture::default();
        }
        let b = M_VERTEX_TEXTURE + unit * 0x20;
        let fmt = self.reg(b + 0x04);
        let control0 = self.reg(b + 0x0C);
        let control3 = self.reg(b + 0x10);
        let rect = self.reg(b + 0x18);
        VertexTexture {
            enabled: control0 >> 31,
            offset: self.reg(b) & 0x7FFF_FFFF,
            location: tex_location(fmt),
            format: (fmt >> 8) & 0xFF,
            dimension: (fmt >> 4) & 0xF,
            cubemap: (fmt >> 2) & 1,
            mipmaps: fmt >> 16,
            width: rect >> 16,
            height: rect & 0xFFFF,
            pitch: control3 & 0xF_FFFF,
            depth: control3 >> 20,
            wrap: self.reg(b + 0x08),
            filter: self.reg(b + 0x14),
            control0,
            border_color: self.reg(b + 0x1C),
        }
    }

    #[must_use]
    pub const fn index_array(&self) -> IndexArray {
        let fmt = self.reg(M_IDXBUF_FORMAT);
        IndexArray {
            offset: self.reg(M_IDXBUF_OFFSET),
            location: fmt & 0xF,
            // Type 0 is 32-bit, 1 16-bit.
            is_u32: ((fmt >> 4) & 0xFF == 0) as u32,
        }
    }

    /// The fragment program's offset (31 bits: bit 31 is not part of it; A Crack in Time binds
    /// about 700 programs a second with it set) and location.
    #[must_use]
    pub const fn fragment_program(&self) -> (u32, u32) {
        let v = self.reg(M_FP_ACTIVE_PROGRAM);
        (v & 0x7FFF_FFFC, tex_location(v))
    }

    /// Primitive restart: on when enabled, except that a 16-bit index buffer turns it off
    /// when the sentinel does not fit 16 bits (rather than truncating it).
    #[must_use]
    pub const fn restart_index_enabled(&self, index_is_u32: bool) -> bool {
        self.reg(M_RESTART_INDEX_ENABLE) != 0
            && (index_is_u32 || self.reg(M_RESTART_INDEX) <= 0xFFFF)
    }
}

/// Reads `rsx` for a getter, or `default` when it is null.
///
/// # Safety
///
/// `rsx` is null or a live dispatcher.
unsafe fn with<T>(rsx: *const Rsx, default: T, f: impl FnOnce(&Rsx) -> T) -> T {
    // SAFETY: the caller's contract.
    unsafe { rsx.as_ref() }.map_or(default, f)
}

/// Writes `v` to `out` unless null.
///
/// # Safety
///
/// `out` is null or writable.
unsafe fn put<T>(out: *mut T, v: T) {
    // SAFETY: the caller's contract.
    if let Some(o) = unsafe { out.as_mut() } {
        *o = v;
    }
}

/// `void rsx_dispatch_init(rsx_dispatch* rsx, const rsx_dispatch_sink* sink)`.
///
/// # Safety
///
/// `rsx` is null or writable; `sink` is null or readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_dispatch_init(rsx: *mut Rsx, sink: *const Sink) {
    if !rsx.is_null() {
        // SAFETY: the caller's contract.
        unsafe { Rsx::init(rsx, sink.as_ref()) };
    }
}

/// Runs `f` on the dispatcher with `count` words at `words`.
///
/// # Safety
///
/// `rsx` is null or a live dispatcher nothing else uses during the call; `words` holds
/// `count` words.
unsafe fn seed(rsx: *mut Rsx, words: *const u32, count: u32, f: fn(&mut Rsx, &[u32])) {
    // SAFETY: the caller's contract.
    if let (Some(r), false) = (unsafe { rsx.as_mut() }, words.is_null()) {
        // SAFETY: as above.
        f(r, unsafe {
            std::slice::from_raw_parts(words, count as usize)
        });
    }
}

/// `void rsx_dispatch_seed_registers(rsx_dispatch*, const u32* regs, u32 count)`.
///
/// # Safety
///
/// As [`seed`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_dispatch_seed_registers(rsx: *mut Rsx, regs: *const u32, count: u32) {
    // SAFETY: the caller's contract.
    unsafe { seed(rsx, regs, count, Rsx::seed_registers) };
}

/// `void rsx_dispatch_seed_transform_program(rsx_dispatch*, const u32* words, u32 count)`.
///
/// # Safety
///
/// As [`seed`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_dispatch_seed_transform_program(
    rsx: *mut Rsx,
    words: *const u32,
    count: u32,
) {
    // SAFETY: the caller's contract.
    unsafe { seed(rsx, words, count, Rsx::seed_program) };
}

/// `void rsx_dispatch_seed_transform_constants(rsx_dispatch*, const u32* words, u32 count)`.
///
/// # Safety
///
/// As [`seed`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_dispatch_seed_transform_constants(
    rsx: *mut Rsx,
    words: *const u32,
    count: u32,
) {
    // SAFETY: the caller's contract.
    unsafe { seed(rsx, words, count, Rsx::seed_constants) };
}

/// `void rsx_dispatch_method(rsx_dispatch* rsx, u32 method, u32 arg)`.
///
/// # Safety
///
/// `rsx` is null or a live dispatcher nothing else uses during the call (its sink may read
/// it).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_dispatch_method(rsx: *mut Rsx, method: u32, arg: u32) {
    // SAFETY: the caller's contract.
    if let Some(r) = unsafe { rsx.as_mut() } {
        r.method(method, arg);
    }
}

/// `void rsx_dispatch_methods(rsx_dispatch* rsx, u32 method, const u8* be, u32 count,
/// int incrementing)`: a packet's `count` big-endian data words ([`Rsx::methods`]).
///
/// # Safety
///
/// As [`rsx_dispatch_method`], and `be` holds `count * 4` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_dispatch_methods(
    rsx: *mut Rsx,
    method: u32,
    be: *const u8,
    count: u32,
    incrementing: c_int,
) {
    // SAFETY: the caller's contract.
    if let (Some(r), false) = (unsafe { rsx.as_mut() }, be.is_null()) {
        // SAFETY: `count * 4` bytes.
        let words = unsafe { std::slice::from_raw_parts(be.cast::<[u8; 4]>(), count as usize) };
        r.methods(method, words, incrementing != 0);
    }
}

macro_rules! reg_getter {
    ($($name:ident => $m:expr;)*) => {$(
        #[doc = concat!("`u32 ", stringify!($name), "(const rsx_dispatch*)`.")]
        ///
        /// # Safety
        ///
        /// `rsx` is null or a live dispatcher.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(rsx: *const Rsx) -> u32 {
            // SAFETY: the caller's contract.
            unsafe { with(rsx, 0, |r| r.reg($m)) }
        }
    )*};
}

reg_getter! {
    rsx_dsp_clear_color => M_CLEAR_COLOR_VALUE;
    rsx_dsp_clear_zstencil => M_CLEAR_DEPTH_VALUE;
    rsx_dsp_vertex_data_base_offset => M_VERTEX_DATA_BASE;
    rsx_dsp_vertex_data_base_index => M_VB_ELEMENT_BASE;
    rsx_dsp_shader_control => M_FP_CONTROL;
    rsx_dsp_vp_start => M_VP_START_FROM_ID;
    rsx_dsp_restart_index => M_RESTART_INDEX;
}

macro_rules! struct_getter {
    ($($name:ident($($i:ident)?) -> $t:ty = $f:expr;)*) => {$(
        #[doc = concat!("`", stringify!($name), "`: zeroed past the last unit.")]
        ///
        /// # Safety
        ///
        /// `rsx` is null or a live dispatcher; `out` is null or writable.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(rsx: *const Rsx, $($i: u32,)? out: *mut $t) {
            // SAFETY: the caller's contract.
            unsafe { put(out, with(rsx, <$t>::default(), |r| $f(r, $($i)?))) };
        }
    )*};
}

struct_getter! {
    rsx_dsp_get_surface() -> Surface = |r: &Rsx| r.surface();
    rsx_dsp_get_viewport() -> Viewport = |r: &Rsx| r.viewport();
    rsx_dsp_get_index_array() -> IndexArray = |r: &Rsx| r.index_array();
    rsx_dsp_get_vertex_attr(index) -> VertexAttr = |r: &Rsx, i| r.vertex_attr(i);
    rsx_dsp_get_texture(unit) -> Texture = |r: &Rsx, i| r.texture(i);
    rsx_dsp_get_vertex_texture(unit) -> VertexTexture = |r: &Rsx, i| r.vertex_texture(i);
}

/// `u32 rsx_dsp_fragment_program(const rsx_dispatch* rsx, u32* location)`.
///
/// # Safety
///
/// `rsx` is null or a live dispatcher; `location` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_dsp_fragment_program(rsx: *const Rsx, location: *mut u32) -> u32 {
    // SAFETY: the caller's contract.
    let (offset, loc) = unsafe { with(rsx, (0, LOCAL), Rsx::fragment_program) };
    // SAFETY: the caller's contract.
    unsafe { put(location, loc) };
    offset
}

/// `int rsx_dsp_restart_index_enabled(const rsx_dispatch* rsx, int index_is_u32)`.
///
/// # Safety
///
/// `rsx` is null or a live dispatcher.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_dsp_restart_index_enabled(
    rsx: *const Rsx,
    index_is_u32: c_int,
) -> c_int {
    // SAFETY: the caller's contract.
    c_int::from(unsafe { with(rsx, false, |r| r.restart_index_enabled(index_is_u32 != 0)) })
}

/// `void rsx_dsp_vertex_default(const rsx_dispatch* rsx, u32 index, float out[4])`.
///
/// # Safety
///
/// `rsx` is null or a live dispatcher; `out` is null or four writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_dsp_vertex_default(rsx: *const Rsx, index: u32, out: *mut [f32; 4]) {
    // SAFETY: the caller's contract.
    unsafe {
        put(
            out,
            with(rsx, [0.0, 0.0, 0.0, 1.0], |r| r.vertex_default(index)),
        )
    };
}
