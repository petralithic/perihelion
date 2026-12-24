//! The sRGB curves the fragment programs evaluate per texel and per pixel, as polynomials.
//!
//! The decompiler (`rsx_fp_decompiler.c`) decodes every gamma texture fetch from sRGB to
//! linear, `((c + 0.055) / 1.055)^2.4`, and with sRGB output encodes every colour export,
//! `1.055 v^(1/2.4) - 0.055`. As `pow` those were most of a frame's GPU time on Apple GPUs (a
//! power is a log and an exponential, both slow there): in a replay of A Crack in Time at 2x
//! internal resolution, 6.7 ms of 16.5 for the decode and 2.4 ms for the encode. Polynomials
//! fitted to the curves cost a handful of multiply-adds and stay within a few millionths of
//! them (under 5e-7), a ten-thousandth of an 8-bit level ([`tests`]).
//!
//! - Decode, on its curved part `c` in [0.04045, 1]: a degree-9 polynomial in `c`. Values
//!   above 1 (a float texture) keep `pow`.
//! - Encode, on its curved part `v` in [0.0031308, 1]: a degree-7 polynomial in `v^(1/4)`
//!   (two square roots, which are fast), where the curve is smooth.

use std::sync::OnceLock;

/// Monomial coefficients, constant first: `((c + 0.055) / 1.055)^2.4` on [0.04045, 1].
pub const DECODE: [f32; 10] = [
    0.000_845_545_26,
    0.035_713_75,
    0.478_570_9,
    0.916_558_74,
    -1.102_228_2,
    1.555_727_8,
    -1.679_375_4,
    1.208_197_1,
    -0.507_612_2,
    0.093_602_08,
];

/// Monomial coefficients in `q = v^(1/4)`, constant first: `1.055 v^(1/2.4) - 0.055` on
/// [0.0031308, 1].
pub const ENCODE: [f32; 8] = [
    -0.058_513_414,
    0.124_537_036,
    1.455_868_8,
    -1.138_208,
    1.177_336_1,
    -0.865_389_76,
    0.376_334_82,
    -0.071_965_836,
];

/// `k` (constant first) evaluated at `x` in Horner form, as HLSL.
pub(crate) fn horner(k: &[f32], x: &str) -> String {
    let (last, rest) = k.split_last().expect("coefficients");
    rest.iter()
        .rev()
        .fold(format!("{last:e}"), |s, c| format!("({s} * {x} + {c:e})"))
}

/// HLSL for `_rsx_srgb_dec_hi(float4 c)` and `_rsx_srgb_enc_hi(float4 v)`, the curved parts of
/// the decode and the encode (each caller keeps its own linear segment and blend).
pub fn hlsl() -> &'static str {
    static TEXT: OnceLock<String> = OnceLock::new();
    TEXT.get_or_init(|| {
        format!(
            "float4 _rsx_srgb_dec_hi(float4 c) {{\n    \
             if (any(c > 1.0)) return pow(max((c + 0.055) / 1.055, 0.0), 2.4);\n    \
             float4 x = max(c, 0.0);\n    \
             return {};\n}}\n\
             float4 _rsx_srgb_enc_hi(float4 v) {{\n    \
             float4 q = sqrt(sqrt(max(v, 0.0)));\n    \
             return {};\n}}\n\0",
            horner(&DECODE, "x"),
            horner(&ENCODE, "q"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The worst error of `got` against `want` over 200,001 points of the curved part from `lo`.
    fn worst(lo: f64, want: impl Fn(f64) -> f64, got: impl Fn(f64) -> f32) -> f64 {
        (0..=200_000)
            .map(|i| lo + (1.0 - lo) * f64::from(i) / 200_000.0)
            .map(|x| (f64::from(got(x)) - want(x)).abs())
            .fold(0.0, f64::max)
    }

    fn eval(k: &[f32], x: f32) -> f32 {
        k.iter().rev().fold(0.0f32, |r, &c| r.mul_add(x, c))
    }

    /// In 8-bit levels: the decode's error scaled by 12.92, the encode's steepest slope, which
    /// bounds it once encoded back.
    #[test]
    fn decode_is_within_two_thousandths_of_a_level() {
        let w = worst(
            0.04045,
            |c| ((c + 0.055) / 1.055).powf(2.4),
            |c| eval(&DECODE, c as f32),
        );
        assert!(w * 12.92 * 255.0 < 0.002, "decode error {w:e}");
    }

    #[test]
    fn encode_is_within_a_ten_thousandth_of_a_level() {
        let w = worst(
            0.003_130_8,
            |v| 1.055 * v.powf(1.0 / 2.4) - 0.055,
            |v| eval(&ENCODE, (v as f32).sqrt().sqrt()),
        );
        assert!(w * 255.0 < 0.000_2, "encode error {w:e}");
    }

    #[test]
    fn text_names_both_helpers() {
        let t = hlsl();
        assert!(t.ends_with('\0'));
        assert!(t.contains("float4 _rsx_srgb_dec_hi(float4 c)"));
        assert!(t.contains("float4 _rsx_srgb_enc_hi(float4 v)"));
        assert!(!t.contains("inf") && !t.contains("NaN"));
    }
}
