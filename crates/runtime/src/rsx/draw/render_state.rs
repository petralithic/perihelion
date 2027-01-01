//! The fixed-function state a draw's registers ask for, as a pipeline needs it.

use crate::rsx::be_proxy::backend::Enum;
use crate::rsx::dispatch::Rsx;

const ALPHA_TEST_ENABLE: u32 = 0x0304;
const ALPHA_FUNC: u32 = 0x0308;
const ALPHA_REF: u32 = 0x030C;
const BLEND_ENABLE: u32 = 0x0310;
const BLEND_SFACTOR: u32 = 0x0314;
const BLEND_DFACTOR: u32 = 0x0318;
const BLEND_EQUATION: u32 = 0x0320;
const SURFACE_COLOR_TARGET: u32 = 0x0220;
const COLOR_MASK: u32 = 0x0324;
const STENCIL_TEST_ENABLE: u32 = 0x0328;
const STENCIL_MASK: u32 = 0x032C;
const STENCIL_FUNC: u32 = 0x0330;
const STENCIL_FUNC_MASK: u32 = 0x0338;
const STENCIL_OP_FAIL: u32 = 0x033C;
const STENCIL_OP_ZFAIL: u32 = 0x0340;
const STENCIL_OP_ZPASS: u32 = 0x0344;
const TWO_SIDED_STENCIL: u32 = 0x0348;
const BACK_STENCIL_FUNC: u32 = 0x0350;
const BACK_STENCIL_OP_FAIL: u32 = 0x035C;
const BACK_STENCIL_OP_ZFAIL: u32 = 0x0360;
const BACK_STENCIL_OP_ZPASS: u32 = 0x0364;
const BLEND_ENABLE_MRT: u32 = 0x036C;
const COLOR_MASK_MRT: u32 = 0x0370;
const DEPTH_BOUNDS_ENABLE: u32 = 0x0380;
const POLY_OFFSET_FILL: u32 = 0x0A68;
const DEPTH_FUNC: u32 = 0x0A6C;
const DEPTH_WRITE: u32 = 0x0A70;
const DEPTH_TEST_ENABLE: u32 = 0x0A74;
const POLY_OFFSET_FACTOR: u32 = 0x0A78;
const POLY_OFFSET_BIAS: u32 = 0x0A7C;
const CULL_FACE: u32 = 0x1830;
const FRONT_FACE: u32 = 0x1834;
const CULL_FACE_ENABLE: u32 = 0x183C;
const ZMIN_MAX_CONTROL: u32 = 0x1D78;

/// `SURFACE_FORMAT` colour format `F_W16Z16Y16X16`.
const SURFACE_FP16: u32 = 0x0B;

const FUNC_ALWAYS: u32 = 0x0207;
const FACTOR_ZERO: u32 = 0;
const FACTOR_ONE: u32 = 1;
const EQUATION_ADD: u32 = 0x8006;
const CULL_BACK: u32 = 0x0405;
const STENCIL_KEEP: u32 = 0x1E00;

/// `rsx_be_render_state`. The guest's own values: each backend has its table for them. A
/// stage that is off reads as its reset values, so junk in its registers is no new pipeline
/// (A Crack in Time leaves some in the blend factors, and filled a table of 8,192 in five
/// minutes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RenderState {
    pub alpha_test_enable: u32,
    pub alpha_func: u32,
    /// The reference and the format it is compared in go in the fragment constants, so they
    /// are not part of [`Self::hash`]: a fade must not build a pipeline a frame.
    pub alpha_ref_raw: u32,
    pub alpha_ref_format: u32,
    pub blend_enable: u32,
    pub sf_rgb: u32,
    pub df_rgb: u32,
    pub sf_a: u32,
    pub df_a: u32,
    pub eq_rgb: u32,
    pub eq_a: u32,
    pub depth_test: u32,
    pub depth_write: u32,
    pub depth_func: u32,
    pub cull_enable: u32,
    pub cull_face: u32,
    /// Kept with culling off: two-sided stencil reads it.
    pub front_face: u32,
    /// Target A's, raw: 0 is a real "no channel" (a depth-only pass). The dispatcher's reset
    /// value tells it from never written.
    pub color_mask: u32,
    /// Targets B to D: a nibble each from bit 4 (A, R, G, B), and a bit each from bit 1.
    pub color_mask_mrt: u32,
    pub blend_mrt: u32,
    pub rt_fp16: u32,
    pub stencil_enable: u32,
    pub stencil_two_sided: u32,
    pub depth_bounds_test: u32,
    pub depth_clamp: u32,
    pub s_func: u32,
    pub s_func_mask: u32,
    pub s_write_mask: u32,
    pub s_fail: u32,
    pub s_zfail: u32,
    pub s_zpass: u32,
    pub bs_func: u32,
    pub bs_fail: u32,
    pub bs_zfail: u32,
    pub bs_zpass: u32,
    pub poly_offset_fill: u32,
    /// Set per draw, so not part of [`Self::hash`]. 0 when the offset is off or not a number.
    pub poly_scale: f32,
    pub poly_bias: f32,
}

/// The C side asserts the same offsets (`crates/ctests/tests/rsx_layouts.rs`).
const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<RenderState>() == 152);
    assert!(offset_of!(RenderState, blend_enable) == 16);
    assert!(offset_of!(RenderState, depth_test) == 44);
    assert!(offset_of!(RenderState, color_mask) == 68);
    assert!(offset_of!(RenderState, depth_clamp) == 96);
    assert!(offset_of!(RenderState, s_func) == 100);
    assert!(offset_of!(RenderState, bs_func) == 124);
    assert!(offset_of!(RenderState, poly_offset_fill) == 140);
    assert!(offset_of!(RenderState, poly_bias) == 148);
};

/// `SET_ZMIN_MAX_CONTROL`: bits 0 to 3 clip at the near and far planes, 4 to 7 clamp the
/// depth. Clamped when the clamp is on or the clipping is off. Shadow passes draw their
/// casters this way: one between the light and the near plane lands on depth 0 instead of
/// being cut away.
const fn depth_clamp(control: u32) -> bool {
    control & 0xF0 != 0 || control & 0x0F == 0
}

impl RenderState {
    #[must_use]
    pub fn decode(rsx: &Rsx) -> Self {
        let r = |m| rsx.reg(m);
        let on = |m| r(m) & 1;
        let color_format = rsx.color_format();
        let mut s = Self {
            alpha_test_enable: on(ALPHA_TEST_ENABLE),
            alpha_func: FUNC_ALWAYS,
            alpha_ref_raw: r(ALPHA_REF),
            alpha_ref_format: color_format,
            blend_enable: on(BLEND_ENABLE),
            sf_rgb: FACTOR_ONE,
            df_rgb: FACTOR_ZERO,
            sf_a: FACTOR_ONE,
            df_a: FACTOR_ZERO,
            eq_rgb: EQUATION_ADD,
            eq_a: EQUATION_ADD,
            depth_test: on(DEPTH_TEST_ENABLE),
            depth_write: 0,
            depth_func: FUNC_ALWAYS,
            cull_enable: on(CULL_FACE_ENABLE),
            cull_face: CULL_BACK,
            front_face: r(FRONT_FACE),
            color_mask: r(COLOR_MASK),
            color_mask_mrt: r(COLOR_MASK_MRT) & 0xFFF0,
            blend_mrt: r(BLEND_ENABLE_MRT) & 0xE,
            rt_fp16: u32::from(color_format == SURFACE_FP16),
            stencil_enable: on(STENCIL_TEST_ENABLE),
            stencil_two_sided: 0,
            depth_bounds_test: on(DEPTH_BOUNDS_ENABLE),
            depth_clamp: u32::from(depth_clamp(r(ZMIN_MAX_CONTROL))),
            s_func: FUNC_ALWAYS,
            s_func_mask: 0xFF,
            s_write_mask: 0xFF,
            s_fail: STENCIL_KEEP,
            s_zfail: STENCIL_KEEP,
            s_zpass: STENCIL_KEEP,
            bs_func: 0,
            bs_fail: 0,
            bs_zfail: 0,
            bs_zpass: 0,
            poly_offset_fill: on(POLY_OFFSET_FILL),
            poly_scale: 0.0,
            poly_bias: 0.0,
        };
        // No target: a pass for depth alone, whatever the mask says. The engine binds A all the same.
        if r(SURFACE_COLOR_TARGET) == 0 {
            (s.color_mask, s.color_mask_mrt) = (0, 0);
        }
        if s.alpha_test_enable != 0 {
            // The RSX takes 0 to 7 for 0x200 to 0x207. A Crack in Time's refraction quads have
            // the test on with 0, NEVER: read as ALWAYS, each was an opaque block.
            let func = r(ALPHA_FUNC);
            s.alpha_func = if func < 8 { func | 0x0200 } else { func };
        }
        if s.blend_enable != 0 {
            let halves = |m| (r(m) & 0xFFFF, r(m) >> 16);
            (s.sf_rgb, s.sf_a) = halves(BLEND_SFACTOR);
            (s.df_rgb, s.df_a) = halves(BLEND_DFACTOR);
            (s.eq_rgb, s.eq_a) = halves(BLEND_EQUATION);
        }
        if s.depth_test != 0 {
            s.depth_func = r(DEPTH_FUNC);
            s.depth_write = on(DEPTH_WRITE);
        }
        if s.cull_enable != 0 {
            s.cull_face = r(CULL_FACE);
        }
        if s.stencil_enable != 0 {
            s.s_func = r(STENCIL_FUNC);
            s.s_func_mask = r(STENCIL_FUNC_MASK) & 0xFF;
            s.s_write_mask = r(STENCIL_MASK) & 0xFF;
            s.s_fail = r(STENCIL_OP_FAIL);
            s.s_zfail = r(STENCIL_OP_ZFAIL);
            s.s_zpass = r(STENCIL_OP_ZPASS);
            s.stencil_two_sided = on(TWO_SIDED_STENCIL);
            if s.stencil_two_sided != 0 {
                s.bs_func = r(BACK_STENCIL_FUNC);
                s.bs_fail = r(BACK_STENCIL_OP_FAIL);
                s.bs_zfail = r(BACK_STENCIL_OP_ZFAIL);
                s.bs_zpass = r(BACK_STENCIL_OP_ZPASS);
            }
        }
        if s.poly_offset_fill != 0 {
            let (scale, bias) = (
                f32::from_bits(r(POLY_OFFSET_FACTOR)),
                f32::from_bits(r(POLY_OFFSET_BIAS)),
            );
            if !scale.is_nan() && !bias.is_nan() {
                (s.poly_scale, s.poly_bias) = (scale, bias);
            }
        }
        s
    }

    /// Folds what makes a pipeline a different one into `seed`. A key of this run only.
    #[must_use]
    pub fn hash(&self, seed: u64) -> u64 {
        // Destructured, so a new field has to be placed here.
        let Self {
            alpha_test_enable,
            alpha_func,
            alpha_ref_raw: _,
            alpha_ref_format: _,
            blend_enable,
            sf_rgb,
            df_rgb,
            sf_a,
            df_a,
            eq_rgb,
            eq_a,
            depth_test,
            depth_write,
            depth_func,
            cull_enable,
            cull_face,
            front_face,
            color_mask,
            color_mask_mrt,
            blend_mrt,
            rt_fp16,
            stencil_enable,
            stencil_two_sided,
            depth_bounds_test,
            depth_clamp,
            s_func,
            s_func_mask,
            s_write_mask,
            s_fail,
            s_zfail,
            s_zpass,
            bs_func,
            bs_fail,
            bs_zfail,
            bs_zpass,
            poly_offset_fill,
            poly_scale: _,
            poly_bias: _,
        } = *self;
        // Two fields a step, each step a bijection of the state so far.
        [
            (alpha_test_enable, alpha_func),
            (blend_enable, sf_rgb),
            (df_rgb, sf_a),
            (df_a, eq_rgb),
            (eq_a, depth_test),
            (depth_write, depth_func),
            (cull_enable, cull_face),
            (front_face, color_mask),
            (color_mask_mrt, blend_mrt),
            (rt_fp16, stencil_enable),
            (stencil_two_sided, depth_bounds_test),
            (depth_clamp, s_func),
            (s_func_mask, s_write_mask),
            (s_fail, s_zfail),
            (s_zpass, bs_func),
            (bs_fail, bs_zfail),
            (bs_zpass, poly_offset_fill),
        ]
        .into_iter()
        .fold(seed, |h, (lo, hi)| {
            let h = (h ^ (u64::from(hi) << 32 | u64::from(lo))).wrapping_mul(0x9E37_79B1_85EB_CA87);
            h ^ h >> 32
        })
    }
}

/// The host format (`rsx_be_format`) of a colour target of `SURFACE_FORMAT`'s colour field.
#[must_use]
pub const fn surface_format(color_format: u32) -> Enum {
    match color_format & 0x1F {
        SURFACE_FP16 => 10,
        0x0C => 12,
        0x0D => 11,
        _ => 3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(regs: &[(u32, u32)]) -> Box<Rsx> {
        let mut r = crate::rsx::dispatch::tests::file();
        for &(m, v) in regs {
            r.regs[m as usize >> 2] = v;
        }
        r
    }

    fn decode(regs: &[(u32, u32)]) -> RenderState {
        RenderState::decode(&file(regs))
    }

    #[test]
    fn alpha_functions_come_in_two_encodings() {
        let f = |v| decode(&[(ALPHA_TEST_ENABLE, 1), (ALPHA_FUNC, v)]).alpha_func;
        for i in 0..8 {
            assert_eq!((f(i), f(0x200 | i)), (0x200 | i, 0x200 | i));
        }
        assert_eq!(f(8), 8);
        assert_eq!(decode(&[(ALPHA_FUNC, 0)]).alpha_func, FUNC_ALWAYS);
    }

    #[test]
    fn a_pass_without_a_colour_target_writes_no_colour() {
        let masks = |target| {
            let s = decode(&[
                (SURFACE_COLOR_TARGET, target),
                (COLOR_MASK, 0x0101_0101),
                (COLOR_MASK_MRT, 0xFFF0),
            ]);
            (s.color_mask, s.color_mask_mrt)
        };
        assert_eq!(masks(0), (0, 0));
        assert_eq!(masks(1), (0x0101_0101, 0xFFF0));
        assert_ne!(decode(&[]).color_mask, 0, "A until a title says");
    }

    #[test]
    fn a_stage_that_is_off_reads_as_reset() {
        let reset = decode(&[]);
        let junk: Vec<(u32, u32)> = [
            BLEND_SFACTOR,
            BLEND_DFACTOR,
            BLEND_EQUATION,
            ALPHA_FUNC,
            DEPTH_FUNC,
            DEPTH_WRITE,
            CULL_FACE,
            TWO_SIDED_STENCIL,
            STENCIL_FUNC,
            STENCIL_FUNC_MASK,
            STENCIL_MASK,
            STENCIL_OP_FAIL,
            STENCIL_OP_ZFAIL,
            STENCIL_OP_ZPASS,
            BACK_STENCIL_FUNC,
            BACK_STENCIL_OP_FAIL,
            BACK_STENCIL_OP_ZFAIL,
            BACK_STENCIL_OP_ZPASS,
            POLY_OFFSET_FACTOR,
            POLY_OFFSET_BIAS,
        ]
        .map(|m| (m, 0x4D_001F))
        .into();
        assert_eq!(decode(&junk), reset);
        let mut on = junk;
        on.extend(
            [
                ALPHA_TEST_ENABLE,
                BLEND_ENABLE,
                DEPTH_TEST_ENABLE,
                CULL_FACE_ENABLE,
                STENCIL_TEST_ENABLE,
                POLY_OFFSET_FILL,
                TWO_SIDED_STENCIL,
            ]
            .map(|m| (m, 1)),
        );
        let s = decode(&on);
        assert_eq!((s.sf_rgb, s.sf_a, s.cull_face), (0x1F, 0x4D, 0x4D_001F));
        assert_eq!(
            (s.s_func_mask, s.bs_zpass, s.depth_write),
            (0x1F, 0x4D_001F, 1)
        );
        assert!(s.poly_bias > 0.0);
    }

    #[test]
    fn depth_is_clamped_by_the_clamp_or_without_clipping() {
        let f = |v| decode(&[(ZMIN_MAX_CONTROL, v)]).depth_clamp;
        assert_eq!([f(1), f(0x100), f(0), f(0x10), f(0x11)], [0, 1, 1, 1, 1]);
    }

    #[test]
    fn a_polygon_offset_that_is_not_a_number_is_none() {
        let f = |scale: f32, bias: f32| {
            let s = decode(&[
                (POLY_OFFSET_FILL, 1),
                (POLY_OFFSET_FACTOR, scale.to_bits()),
                (POLY_OFFSET_BIAS, bias.to_bits()),
            ]);
            [s.poly_scale, s.poly_bias]
        };
        assert_eq!(f(2.0, -1.5), [2.0, -1.5]);
        assert_eq!(f(f32::NAN, 1.0), [0.0; 2]);
        assert_eq!(f(1.0, f32::NAN), [0.0; 2]);
    }

    #[test]
    fn every_field_but_the_per_draw_values_is_identity() {
        // The struct is 38 words; which of them the hash leaves out.
        let words = |w: [u32; 38]| {
            // SAFETY: the struct is 38 words of plain integers and floats.
            unsafe { std::mem::transmute::<[u32; 38], RenderState>(w) }
        };
        let base = std::array::from_fn(|i| i as u32 * 3);
        let h = words(base).hash(7);
        for i in 0..38 {
            for flip in [1, 0x100, 0x8000_0000] {
                let mut w = base;
                w[i] ^= flip;
                let per_draw = [2, 3, 36, 37].contains(&i);
                assert_eq!(words(w).hash(7) == h, per_draw, "word {i}");
            }
        }
        assert_ne!(words(base).hash(8), h);
    }

    #[test]
    fn surface_formats() {
        assert_eq!(
            [0x8, 0xB, 0xC, 0xD, 0x2B].map(surface_format),
            [3, 10, 12, 11, 10]
        );
    }
}
