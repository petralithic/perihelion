//! `rsx_state` (`libs/video/rsx_commands.h`): the decoded subset of the register file that the
//! fixed-function ("vtable") backends draw from. The draw engine keeps its own register file
//! ([`super::dispatch`]); this one is live only when no engine is attached, for the Vulkan
//! backend's vtable path, which is still C and reads the struct directly.

/// `RSX_MAX_TEXTURES`.
pub const TEXTURES: usize = 16;
/// `RSX_MAX_VERTEX_TEXTURES`.
pub const VERTEX_TEXTURES: usize = 4;
/// `RSX_MAX_VERTEX_ATTRIBS`.
pub const ATTRIBS: usize = 16;
/// `RSX_MAX_VERTEX_CONSTANTS`.
pub const CONSTANTS: usize = 512;
/// The vertex program store: 1024 instructions of 16 bytes (Tiny3D's program passes 128, and
/// cutting it dropped the end bit and the position write).
pub const UCODE_BYTES: usize = 1024 * 16;

/// `rsx_texture_state`: one texture unit's registers.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Texture {
    pub offset: u32,
    pub format: u32,
    pub address: u32,
    pub control0: u32,
    pub control1: u32,
    pub filter: u32,
    pub image_rect: u32,
    pub border_color: u32,
    /// Row pitch in bits 0-19, depth in 20-31.
    pub control3: u32,
    pub dirty: i32,
}

/// `rsx_vertex_attrib`: one attribute array.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Attrib {
    pub format: u32,
    pub offset: u32,
    pub stride: u32,
    pub size: u32,
    pub ty: u32,
    pub frequency: u32,
    pub enabled: i32,
}

/// `rsx_state`.
#[repr(C)]
#[derive(Clone, PartialEq, Debug)]
pub struct State {
    pub surface_format: u32,
    pub surface_color_offset: [u32; 4],
    pub surface_color_pitch: [u32; 4],
    pub surface_zeta_offset: u32,
    pub surface_zeta_pitch: u32,
    pub surface_clip_x: u32,
    pub surface_clip_y: u32,
    pub surface_clip_w: u32,
    pub surface_clip_h: u32,
    pub color_target: u32,

    pub viewport_x: u32,
    pub viewport_y: u32,
    pub viewport_w: u32,
    pub viewport_h: u32,
    pub clip_min: f32,
    pub clip_max: f32,

    pub scissor_x: u32,
    pub scissor_y: u32,
    pub scissor_w: u32,
    pub scissor_h: u32,

    pub color_clear_value: u32,
    pub zstencil_clear_value: u32,

    pub blend_enable: i32,
    pub blend_sfactor: u32,
    pub blend_dfactor: u32,
    pub blend_equation: u32,
    pub blend_color: u32,

    pub depth_test_enable: i32,
    pub depth_func: u32,
    pub depth_mask: i32,

    pub stencil_test_enable: i32,
    pub stencil_func: u32,
    pub stencil_ref: u32,
    pub stencil_mask: u32,
    pub stencil_op_fail: u32,
    pub stencil_op_zfail: u32,
    pub stencil_op_zpass: u32,
    pub stencil_write_mask: u32,
    pub two_sided_stencil: i32,
    pub back_stencil_func: u32,
    pub back_stencil_ref: u32,
    pub back_stencil_mask: u32,
    pub back_stencil_write_mask: u32,
    pub back_stencil_op_fail: u32,
    pub back_stencil_op_zfail: u32,
    pub back_stencil_op_zpass: u32,

    pub cull_face_enable: i32,
    pub cull_face: u32,
    pub front_face: u32,

    pub color_mask: u32,
    pub color_mask_dirty: i32,

    pub alpha_test_enable: i32,
    pub alpha_func: u32,
    pub alpha_ref: u32,
    pub alpha_dirty: i32,

    pub textures: [Texture; TEXTURES],
    /// The same registers as a fragment unit's, with CONTROL3 in CONTROL1's place.
    pub vertex_textures: [Texture; VERTEX_TEXTURES],

    pub vertex_attribs: [Attrib; ATTRIBS],
    /// `VERTEX_DATA4F_M`: what a disabled attribute array feeds every vertex.
    pub vertex_data4f: [[f32; 4]; ATTRIBS],
    /// `FREQUENCY_DIVIDER_OPERATION`: bit n set for MODULO on attribute n, clear for DIVIDE.
    pub frequency_divider_op: u32,

    pub primitive_type: u32,
    pub in_begin_end: i32,
    /// Counts `BEGIN_END` openings, so a backend does not merge draws across one.
    pub begin_epoch: u32,
    pub index_array_offset: u32,
    pub index_array_dma: u32,

    pub viewport_offset: [f32; 4],
    pub viewport_scale: [f32; 4],
    pub shader_program: u32,
    pub shader_control: u32,
    pub fragment_program_addr: u32,
    pub vertex_attrib_output_mask: u32,
    pub vertex_attrib_input_mask: u32,
    pub transform_branch_bits: u32,
    pub transform_program_load: u32,
    pub transform_program_start: u32,
    pub transform_constant_load: u32,
    pub shader_dirty: i32,

    pub vertex_constants: [[f32; 4]; CONSTANTS],
    pub vertex_constants_lo: u32,
    pub vertex_constants_hi: u32,
    pub vertex_constants_dirty: i32,

    /// Vertex program words in host order, stored little-endian.
    pub vp_ucode: [u8; UCODE_BYTES],
    pub vp_ucode_write: u32,
    pub vp_ucode_bytes: u32,
    pub vp_dirty: i32,

    pub surface_dirty: i32,
    pub viewport_dirty: i32,
    pub blend_dirty: i32,
    pub depth_dirty: i32,
    pub stencil_dirty: i32,
    pub texture_dirty: i32,
    pub vertex_dirty: i32,
}

// rsx_commands.h asserts the same numbers on the C side.
const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<Texture>() == 40 && size_of::<Attrib>() == 28);
    assert!(size_of::<State>() == 26472);
    assert!(offset_of!(State, viewport_x) == 64 && offset_of!(State, color_clear_value) == 104);
    assert!(offset_of!(State, stencil_test_enable) == 144 && offset_of!(State, color_mask) == 220);
    assert!(offset_of!(State, textures) == 244 && offset_of!(State, vertex_textures) == 884);
    assert!(offset_of!(State, vertex_attribs) == 1044 && offset_of!(State, vertex_data4f) == 1492);
    assert!(offset_of!(State, frequency_divider_op) == 1748);
    assert!(
        offset_of!(State, viewport_offset) == 1772 && offset_of!(State, shader_program) == 1804
    );
    assert!(offset_of!(State, vertex_constants) == 1844 && offset_of!(State, vp_ucode) == 10048);
    assert!(offset_of!(State, vp_ucode_write) == 26432 && offset_of!(State, vertex_dirty) == 26468);
};

#[cfg(test)]
impl State {
    /// All zero, on the heap (26 KB).
    pub(crate) fn boxed() -> Box<Self> {
        // SAFETY: every field is an integer, a float or an array of them.
        unsafe { Box::new_zeroed().assume_init() }
    }
}
