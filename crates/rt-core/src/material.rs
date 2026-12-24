//! The material word every backend's GI reads for a ray's hit: one `u32`, packed RGBA8.
//!
//! - A = 0: unknown (the kernel falls back to a stand-in albedo).
//! - A = 255: a plain surface, its albedo in RGB.
//! - A = 1..=254: a glowing surface, its glow's hue in RGB (at most 1 a channel) and its
//!   brightness in A, `2^(-4 + 12 (A - 1) / 253)`, 1/16 to 256. Its albedo is the hue.
//!
//! The shaders decode it with `ph_ddgi.h`'s `ph_material_albedo` and `ph_material_emission`,
//! on Metal and on Vulkan alike; [`albedo`] and [`emission`] are the same decode here.

/// log2 of the dimmest glow (A = 1).
pub const EMIT_LOG2_MIN: f32 = -4.0;
/// log2 of the brightest glow (A = 254) less [`EMIT_LOG2_MIN`].
pub const EMIT_LOG2_SPAN: f32 = 12.0;

fn byte(v: f32) -> u32 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u32
}

/// A plain surface's word from its albedo (0 to 1 a channel).
#[must_use]
pub fn plain(rgb: [f32; 3]) -> u32 {
    byte(rgb[0]) | byte(rgb[1]) << 8 | byte(rgb[2]) << 16 | 0xff << 24
}

/// A glowing surface's word from its emitted radiance (linear RGB); `None` for no glow.
#[must_use]
pub fn glowing(rgb: [f32; 3]) -> Option<u32> {
    let [r, g, b] = rgb;
    let m = r.max(g).max(b);
    if !(m.is_finite() && m > 0.0) {
        return None;
    }
    let t = ((m.log2() - EMIT_LOG2_MIN) / EMIT_LOG2_SPAN).clamp(0.0, 1.0);
    let a = 1 + (t * 253.0).round() as u32;
    Some(byte(r / m) | byte(g / m) << 8 | byte(b / m) << 16 | a << 24)
}

fn rgb(m: u32) -> [f32; 3] {
    [m & 255, (m >> 8) & 255, (m >> 16) & 255].map(|c| c as f32 / 255.0)
}

/// The albedo GI bounces off (`ph_material_albedo`): the RGB held to 0.9 a channel, `None`
/// for an unknown material.
#[must_use]
pub fn albedo(m: u32) -> Option<[f32; 3]> {
    (m >> 24 != 0).then(|| rgb(m).map(|c| c.min(0.9)))
}

/// The light a surface gives off (`ph_material_emission`): zero unless it glows.
#[must_use]
pub fn emission(m: u32) -> [f32; 3] {
    let a = m >> 24;
    if a == 0 || a == 255 {
        return [0.0; 3];
    }
    let s = (EMIT_LOG2_MIN + EMIT_LOG2_SPAN * (a - 1) as f32 / 253.0).exp2();
    rgb(m).map(|c| c * s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_glow_round_trips_within_its_steps() {
        for e in [[2.0, 1.0, 0.25], [0.1, 0.3, 0.05], [40.0, 40.0, 10.0]] {
            let m = glowing(e).expect("glows");
            assert!((1..=254).contains(&(m >> 24)));
            let got = emission(m);
            let peak = e[0].max(e[1]).max(e[2]);
            for (g, w) in got.iter().zip(e) {
                // 253 steps over 12 stops (1.7%), plus the hue's 8 bits.
                assert!(
                    (g - w).abs() <= 0.004f32.mul_add(peak, w * 0.02),
                    "{e:?} -> {got:?}"
                );
            }
        }
        assert_eq!(glowing([0.0; 3]), None);
        assert_eq!(glowing([f32::NAN, 0.0, 0.0]), None);
    }

    #[test]
    fn plain_and_unknown_words_give_no_light() {
        let m = plain([1.0, 0.25, 0.0]);
        assert_eq!(m, 0xff00_40ff);
        assert_eq!(emission(m), [0.0; 3]);
        assert_eq!(albedo(m), Some([0.9, 64.0 / 255.0, 0.0]));
        assert_eq!(albedo(0), None);
        assert_eq!(emission(0), [0.0; 3]);
    }

    /// The shaders' decode is the one above: the header states the same constants.
    #[test]
    fn the_shader_decode_uses_the_same_scale() {
        let h = crate::abi::DDGI_H;
        assert!(h.contains("float3 ph_material_emission(uint m)"));
        assert!(h.contains(&format!(
            "exp2({EMIT_LOG2_MIN:.1} + {EMIT_LOG2_SPAN:.1} * float(a - 1u) / 253.0)"
        )));
    }
}
