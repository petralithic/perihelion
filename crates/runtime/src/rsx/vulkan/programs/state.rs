//! A program pair's render state, in the game's own values, as the Vulkan state its pipelines are
//! built with.

use crate::rsx::draw::render_state::RenderState;
use crate::rsx::shader_cache::Id;
use crate::rsx::vulkan::lists::variants::Variant;
use ash::vk;

/// The most colour targets, and vertex attributes, a pipeline takes.
pub const TARGETS: u32 = 4;
pub const SLOTS: u32 = 16;

/// The engine's topologies, from points to triangle strips.
pub const TOPOLOGIES: [vk::PrimitiveTopology; 5] = [
    vk::PrimitiveTopology::POINT_LIST,
    vk::PrimitiveTopology::LINE_LIST,
    vk::PrimitiveTopology::LINE_STRIP,
    vk::PrimitiveTopology::TRIANGLE_LIST,
    vk::PrimitiveTopology::TRIANGLE_STRIP,
];

const fn raw(v: i32) -> u32 {
    v.cast_unsigned()
}

fn blend_factor(f: u32) -> vk::BlendFactor {
    use vk::BlendFactor as B;
    match f {
        0x0000 => B::ZERO,
        0x0300 => B::SRC_COLOR,
        0x0301 => B::ONE_MINUS_SRC_COLOR,
        0x0302 => B::SRC_ALPHA,
        0x0303 => B::ONE_MINUS_SRC_ALPHA,
        0x0304 => B::DST_ALPHA,
        0x0305 => B::ONE_MINUS_DST_ALPHA,
        0x0306 => B::DST_COLOR,
        0x0307 => B::ONE_MINUS_DST_COLOR,
        0x0308 => B::SRC_ALPHA_SATURATE,
        0x8001 => B::CONSTANT_COLOR,
        0x8002 => B::ONE_MINUS_CONSTANT_COLOR,
        0x8003 => B::CONSTANT_ALPHA,
        0x8004 => B::ONE_MINUS_CONSTANT_ALPHA,
        _ => B::ONE,
    }
}

fn blend_op(e: u32) -> vk::BlendOp {
    match e {
        0x8007 => vk::BlendOp::MIN,
        0x8008 => vk::BlendOp::MAX,
        0x800A => vk::BlendOp::SUBTRACT,
        0x800B => vk::BlendOp::REVERSE_SUBTRACT,
        _ => vk::BlendOp::ADD,
    }
}

/// The comparisons are in Vulkan's order.
pub fn compare(f: u32) -> vk::CompareOp {
    match f {
        0x0200..=0x0206 => vk::CompareOp::from_raw((f - 0x0200).cast_signed()),
        _ => vk::CompareOp::ALWAYS,
    }
}

fn stencil_op(op: u32) -> vk::StencilOp {
    use vk::StencilOp as S;
    match op {
        0x0000 => S::ZERO,
        0x1E01 => S::REPLACE,
        0x1E02 => S::INCREMENT_AND_CLAMP,
        0x1E03 => S::DECREMENT_AND_CLAMP,
        0x150A => S::INVERT,
        0x8507 => S::INCREMENT_AND_WRAP,
        0x8508 => S::DECREMENT_AND_WRAP,
        _ => S::KEEP,
    }
}

/// Whether a draw with this state blends with the blend constant.
pub fn blends_with_constant(rs: &RenderState) -> bool {
    let constant = |f| {
        let f = blend_factor(f).as_raw();
        (vk::BlendFactor::CONSTANT_COLOR.as_raw()
            ..=vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA.as_raw())
            .contains(&f)
    };
    rs.blend_enable != 0
        && [rs.sf_rgb, rs.df_rgb, rs.sf_a, rs.df_a]
            .into_iter()
            .any(constant)
}

/// The first four operations of a face, in [`Variant::stencil`]'s order, and its masks.
fn stencil(rs: &RenderState, func: u32, [fail, zfail, zpass]: [u32; 3]) -> [u32; 6] {
    [
        raw(stencil_op(fail).as_raw()),
        raw(stencil_op(zpass).as_raw()),
        raw(stencil_op(zfail).as_raw()),
        raw(compare(func).as_raw()),
        rs.s_func_mask & 0xFF,
        rs.s_write_mask & 0xFF,
    ]
}

/// What a pair's pipelines share.
#[derive(Clone, Copy, Debug, Default)]
pub struct Shape {
    pub state: RenderState,
    /// The vertex attributes, and a vertex's bytes.
    pub slots: u32,
    pub stride: u32,
    pub targets: u32,
    /// Its targets are half floats.
    pub floats: bool,
}

/// How a draw's depth is clamped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Clamp {
    /// The GPU can't.
    #[default]
    Never,
    /// As the game asks.
    Asked,
    /// `RSX_DEPTH_CLAMP=1`.
    Always,
}

impl Shape {
    /// The pipeline that draws `topology` (an index into [`TOPOLOGIES`]) with these programs.
    pub fn variant(&self, [vs, fs]: [Id; 2], topology: usize, clamp: Clamp) -> Variant {
        let rs = &self.state;
        let on = |v: u32| u32::from(v != 0);
        let front = stencil(rs, rs.s_func, [rs.s_fail, rs.s_zfail, rs.s_zpass]);
        let back = if rs.stencil_two_sided != 0 {
            stencil(rs, rs.bs_func, [rs.bs_fail, rs.bs_zfail, rs.bs_zpass])
        } else {
            front
        };
        let factor = |f| raw(blend_factor(f).as_raw());
        let op = |e| raw(blend_op(e).as_raw());
        // A byte a channel, in the order blue, green, red, alpha. Every target takes the first
        // one's blending and mask.
        let writes = [
            (16, vk::ColorComponentFlags::R),
            (8, vk::ColorComponentFlags::G),
            (0, vk::ColorComponentFlags::B),
            (24, vk::ColorComponentFlags::A),
        ];
        Variant {
            topology: raw(TOPOLOGIES[topology].as_raw()),
            slots: self.slots,
            stride: self.stride,
            targets: self.targets,
            target_format: self.floats.into(),
            cull: match (rs.cull_enable, rs.cull_face) {
                (0, _) => vk::CullModeFlags::NONE,
                (_, 0x0404 | 0x0408) => vk::CullModeFlags::FRONT,
                _ => vk::CullModeFlags::BACK,
            }
            .as_raw(),
            // Both judge the winding on the screen, and the vertex stage's flip makes this screen
            // the game's.
            front_face: raw(if rs.front_face == 0x0901 {
                vk::FrontFace::COUNTER_CLOCKWISE
            } else {
                vk::FrontFace::CLOCKWISE
            }
            .as_raw()),
            depth_bias: on(rs.poly_offset_fill),
            depth_clamp: match clamp {
                Clamp::Never => 0,
                Clamp::Asked => on(rs.depth_clamp),
                Clamp::Always => 1,
            },
            depth_test: on(rs.depth_test),
            depth_write: on(rs.depth_test) & on(rs.depth_write),
            depth_compare: raw(compare(rs.depth_func).as_raw()),
            stencil_test: on(rs.stencil_enable),
            stencil: [front, back],
            blend: on(rs.blend_enable),
            blend_factors: [
                factor(rs.sf_rgb),
                factor(rs.df_rgb),
                op(rs.eq_rgb),
                factor(rs.sf_a),
                factor(rs.df_a),
                op(rs.eq_a),
            ],
            write_mask: writes
                .into_iter()
                .filter(|(shift, _)| rs.color_mask >> shift & 0xFF != 0)
                .fold(0, |mask, (_, bit)| mask | bit.as_raw()),
            ..Variant::default()
        }
        .with_programs([vs, fs])
    }
}
