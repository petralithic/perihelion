//! HDR output: the `APH_HDR` setting (the host menu's HDR row), the swapchain format and colour
//! space it picks, and the numbers the presentation pass needs to put the game's SDR picture into
//! an HDR signal without changing how it looks.
//!
//! - Off: an 8-bit UNORM swapchain in sRGB (as before).
//! - On: the best HDR swapchain the surface offers (`VK_EXT_swapchain_colorspace`), else SDR.
//!   - Extended linear sRGB (`EXTENDED_SRGB_LINEAR`, RGBA16F; scRGB on Windows): first on Apple,
//!     where `MoltenVK` turns it into a `CAMetalLayer` with `wantsExtendedDynamicRangeContent` and
//!     the extended linear sRGB colour space (EDR). There 1.0 is the display's SDR white, which the
//!     system's brightness sets, and values up to the display's headroom are brighter.
//!     Elsewhere (Windows scRGB) 1.0 is 80 nits.
//!   - HDR10 (`HDR10_ST2084`, 10-bit): first elsewhere. BT.2020 primaries, PQ encoding of
//!     absolute nits, written by a last encode pass ([`ENCODE_PS`]).
//!
//! The presentation pass works in linear light relative to paper white (1.0 is the brightness
//! the game's white gets, `APH_HDR_PAPER_WHITE` nits) and [`scale`] turns that into the
//! swapchain's units. `APH_HDR_PEAK` is the brightest the display shows (nits), for the HDR
//! metadata and for effects that expand highlights past paper white.

use std::ffi::CStr;

/// The settings, as `rsx_host_ui.h` numbers them.
pub const OFF: i32 = 0;
/// See [`OFF`].
pub const ON: i32 = 1;

/// What the swapchain carries ([`pick`]).
pub const OUT_SDR: i32 = 0;
/// Extended linear sRGB (scRGB, EDR on Apple), RGBA16F.
pub const OUT_LINEAR: i32 = 1;
/// HDR10: BT.2020, PQ.
pub const OUT_PQ: i32 = 2;

/// `VkFormat` and `VkColorSpaceKHR` values this module compares.
pub mod vk {
    pub const R8G8B8A8_UNORM: i32 = 37;
    pub const B8G8R8A8_UNORM: i32 = 44;
    pub const A2R10G10B10_UNORM: i32 = 58;
    pub const A2B10G10R10_UNORM: i32 = 64;
    pub const R16G16B16A16_SFLOAT: i32 = 97;
    pub const SRGB_NONLINEAR: i32 = 0;
    pub const EXTENDED_SRGB_LINEAR: i32 = 1_000_104_002;
    pub const HDR10_ST2084: i32 = 1_000_104_008;
}

/// Paper white's range and default in nits (BT.2408's reference white is 203).
pub const PAPER_MIN: i32 = 80;
pub const PAPER_MAX: i32 = 500;
pub const PAPER_DEFAULT: i32 = 203;
/// The display's peak brightness's range and default in nits.
pub const PEAK_MIN: i32 = 400;
pub const PEAK_MAX: i32 = 10_000;
pub const PEAK_DEFAULT: i32 = 1000;

/// The setting a settings value names: `on` (any case, also `1`), else Off.
#[must_use]
pub fn parse(text: Option<&str>) -> i32 {
    match text.map(str::trim) {
        Some(t) if t.eq_ignore_ascii_case("on") || t == "1" => ON,
        _ => OFF,
    }
}

/// (settings-file token, menu text) for a setting.
#[must_use]
pub const fn choice(setting: i32) -> (&'static CStr, &'static CStr) {
    if setting == ON {
        (c"on", c"On")
    } else {
        (c"off", c"Off")
    }
}

/// A nits setting from its text, clamped to `lo..=hi`, `def` when unset or not a number.
#[must_use]
pub fn parse_nits(text: Option<&str>, lo: i32, hi: i32, def: i32) -> i32 {
    text.and_then(|t| t.trim().parse::<i32>().ok())
        .map_or(def, |v| v.clamp(lo, hi))
}

/// The menu's paper white choices (the launcher offers the same).
pub const PAPER_STEPS: [i32; 9] = [80, 100, 120, 160, 203, 250, 300, 400, 500];
/// The menu's peak choices (the launcher offers the same).
pub const PEAK_STEPS: [i32; 9] = [400, 600, 800, 1000, 1200, 1600, 2000, 4000, 10_000];

/// The next of `steps` above (`dir` > 0) or below `v`, staying at the ends.
fn step(steps: &[i32], v: i32, dir: i32) -> i32 {
    let (lo, hi) = (steps[0], steps[steps.len() - 1]);
    if dir > 0 {
        steps.iter().copied().find(|&s| s > v).unwrap_or(hi)
    } else {
        steps.iter().rev().copied().find(|&s| s < v).unwrap_or(lo)
    }
}

/// The menu's next paper white.
#[must_use]
pub fn next_paper(v: i32, dir: i32) -> i32 {
    step(&PAPER_STEPS, v, dir)
}

/// The menu's next peak: the common display peaks.
#[must_use]
pub fn next_peak(v: i32, dir: i32) -> i32 {
    step(&PEAK_STEPS, v, dir)
}

/// The swapchain format for `setting` among the surface's `(format, colour space)` pairs: its
/// index and what it carries ([`OUT_SDR`], [`OUT_LINEAR`], [`OUT_PQ`]). `apple` puts extended
/// linear first (EDR); elsewhere HDR10 comes first. SDR is 8-bit UNORM in sRGB (BGRA first);
/// without one, an 8-bit UNORM pair or else the first, carrying what its colour space does;
/// `None` only for an empty list.
#[must_use]
pub fn pick(setting: i32, formats: &[(i32, i32)], apple: bool) -> Option<(usize, i32)> {
    let find = |f: &[i32], cs: i32| {
        f.iter()
            .find_map(|&want| formats.iter().position(|&p| p == (want, cs)))
    };
    if setting == ON {
        let linear =
            || find(&[vk::R16G16B16A16_SFLOAT], vk::EXTENDED_SRGB_LINEAR).map(|i| (i, OUT_LINEAR));
        let pq = || {
            find(
                &[vk::A2B10G10R10_UNORM, vk::A2R10G10B10_UNORM],
                vk::HDR10_ST2084,
            )
            .map(|i| (i, OUT_PQ))
        };
        let hdr = if apple {
            linear().or_else(pq)
        } else {
            pq().or_else(linear)
        };
        if hdr.is_some() {
            return hdr;
        }
    }
    if let Some(i) = find(
        &[vk::B8G8R8A8_UNORM, vk::R8G8B8A8_UNORM],
        vk::SRGB_NONLINEAR,
    ) {
        return Some((i, OUT_SDR));
    }
    // No sRGB pair: whatever is taken is encoded for its own colour space, so a surface that
    // offers only HDR spaces never gets gamma-encoded SDR in an HDR swapchain.
    formats
        .iter()
        .position(|&(f, _)| f == vk::B8G8R8A8_UNORM || f == vk::R8G8B8A8_UNORM)
        .or_else(|| (!formats.is_empty()).then_some(0))
        .map(|i| (i, carries(formats[i].1)))
}

/// What a swapchain in colour space `cs` carries.
const fn carries(cs: i32) -> i32 {
    match cs {
        vk::EXTENDED_SRGB_LINEAR => OUT_LINEAR,
        vk::HDR10_ST2084 => OUT_PQ,
        _ => OUT_SDR,
    }
}

/// What one unit of the presentation pass's linear light (paper white) is in the swapchain's
/// units: on Apple's EDR, paper white against the 203-nit reference (so the default is the
/// display's own SDR white); in scRGB, paper white over 80 nits; in HDR10, over the 10,000 nits
/// PQ encodes. 1 in SDR.
#[must_use]
pub fn scale(out: i32, paper_nits: i32, apple: bool) -> f32 {
    let p = paper_nits as f32;
    match out {
        OUT_LINEAR if apple => p / PAPER_DEFAULT as f32,
        OUT_LINEAR => p / 80.0,
        OUT_PQ => p / 10_000.0,
        _ => 1.0,
    }
}

/// The display gamma the game's picture is graded for (a TV's): its values are decoded with it
/// before they go out as light.
pub const GAMMA: f32 = 2.2;

/// The HDR10 encode pass: the presentation image (linear BT.709, 1.0 at paper white) times
/// `pc_par.w` ([`scale`]: paper white over 10,000 nits) into BT.2020 and PQ. Push constants as
/// the presentation pass's (`pc_src`, `pc_par`).
pub const ENCODE_PS: &CStr = c"Texture2D src : register(t0);
SamplerState smp : register(s0);
[[vk::push_constant]] cbuffer PC { float4 pc_src; float4 pc_par; };
float3 pq(float3 y) {
    const float m1 = 0.1593017578125, m2 = 78.84375, c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875;
    float3 p = exp2(log2(max(saturate(y), 1e-10)) * m1);
    return exp2(log2((c1 + c2 * p) / (1.0 + c3 * p)) * m2);
}
float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
    float3 c = src.Load(int3(pos.xy, 0)).rgb * pc_par.w;
    float3x3 to2020 = float3x3(0.6274040, 0.3292820, 0.0433136,
                               0.0690970, 0.9195400, 0.0113612,
                               0.0163916, 0.0880132, 0.8955950);
    return float4(pq(mul(to2020, max(c, 0.0))), 1.0);
}
";

/// The PQ curve (SMPTE ST 2084) of `y`, light as a fraction of 10,000 nits: the reference for
/// [`ENCODE_PS`].
#[must_use]
pub fn pq(y: f32) -> f32 {
    const M1: f32 = 0.159_301_76;
    const M2: f32 = 78.843_75;
    const C1: f32 = 0.835_937_5;
    const C2: f32 = 18.851_563;
    const C3: f32 = 18.687_5;
    let p = y.clamp(0.0, 1.0).powf(M1);
    ((C1 + C2 * p) / (1.0 + C3 * p)).powf(M2)
}

/// The HDR10 lookup's size per axis: [`pq_lut`] at 65 points is within 0.6 of a 10-bit code of
/// the exact curve for paper white up to 1,000 nits (sampled at 97 points per axis).
pub const PQ_LUT_N: usize = 65;

/// HDR10's whole encode as a lookup, for the presentation pass: for display values (r, g, b) on
/// a grid in their square roots (so the steep start of the curve gets most points), PQ of the
/// BT.2020 light `scale * v^(2.2 * gamma)`. Laid out as a 2D image `n * n` wide and `n` high:
/// x = blue slice * n + red, y = green, each texel R, G, B, A as 16-bit UNORM (A = 1).
#[must_use]
pub fn pq_lut(n: usize, gamma: f32, scale: f32) -> Vec<u16> {
    const TO2020: [[f32; 3]; 3] = [
        [0.627_404, 0.329_282, 0.043_313_6],
        [0.069_097, 0.919_54, 0.011_361_2],
        [0.016_391_6, 0.088_013_2, 0.895_595],
    ];
    let step = 1.0 / (n - 1) as f32;
    let lin: Vec<f32> = (0..n)
        .map(|i| {
            let u = i as f32 * step;
            (u * u).powf(2.2 * gamma) * scale
        })
        .collect();
    let mut out = vec![0u16; n * n * n * 4];
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let c = [lin[r], lin[g], lin[b]];
                let o = ((g * n * n) + b * n + r) * 4;
                for (k, row) in TO2020.iter().enumerate() {
                    let y = (row[0] * c[0] + row[1] * c[1] + row[2] * c[2]).max(0.0);
                    out[o + k] = (pq(y) * 65535.0 + 0.5) as u16;
                }
                out[o + 3] = u16::MAX;
            }
        }
    }
    out
}

/// A half float's value.
#[must_use]
pub fn f16_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((h >> 10) & 0x1f);
    let m = f32::from(h & 0x3ff);
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => {
            if m == 0.0 {
                s * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// An RGBA16F image (`pitch` bytes a row) as a PFM (three floats a pixel, bottom row first, little
/// endian) and its largest channel value.
#[must_use]
pub fn pfm_from_f16(rgba: &[u8], w: u32, h: u32, pitch: usize) -> (Vec<u8>, f32) {
    let (w, h) = (w as usize, h as usize);
    let mut out = format!("PF\n{w} {h}\n-1.0\n").into_bytes();
    out.reserve(w * h * 12);
    let mut peak = 0.0f32;
    for y in (0..h).rev() {
        let row = &rgba[y * pitch..];
        for x in 0..w {
            for c in 0..3 {
                let o = x * 8 + c * 2;
                let v = f16_to_f32(u16::from_le_bytes([row[o], row[o + 1]]));
                if v.is_finite() {
                    peak = peak.max(v);
                }
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    (out, peak)
}

/// Light in nits for a PQ code value (0 to 1): the inverse of [`pq`] times 10,000.
#[must_use]
pub fn pq_nits(code: f32) -> f32 {
    const M1: f32 = 0.159_301_76;
    const M2: f32 = 78.843_75;
    const C1: f32 = 0.835_937_5;
    const C2: f32 = 18.851_563;
    const C3: f32 = 18.687_5;
    let e = code.clamp(0.0, 1.0).powf(1.0 / M2);
    10_000.0 * ((e - C1).max(0.0) / (C2 - C3 * e)).powf(1.0 / M1)
}

/// An offscreen frame's readback as a binary PPM of 16-bit PQ code values (big endian, top row
/// first) and its brightest channel in nits, so an HDR frame can be turned into an HDR image
/// file. `out` [`OUT_PQ`]: A2B10G10R10 PQ codes in BT.2020, as HDR10 sends them.
/// [`OUT_LINEAR`]: RGBA16F extended linear sRGB with 1.0 at Apple's SDR white, taken as
/// [`PAPER_DEFAULT`] nits and kept in BT.709 primaries (values below 0, outside BT.709, clip).
/// `None` for SDR or a short buffer.
#[must_use]
pub fn pq_ppm(px: &[u8], w: u32, h: u32, pitch: usize, out: i32) -> Option<(Vec<u8>, f32)> {
    let (w, h) = (w as usize, h as usize);
    let bpp = match out {
        OUT_LINEAR => 8,
        OUT_PQ => 4,
        _ => return None,
    };
    if pitch < w * bpp || px.len() < pitch * h.saturating_sub(1) + w * bpp {
        return None;
    }
    let mut ppm = format!("P6\n{w} {h}\n65535\n").into_bytes();
    ppm.reserve(w * h * 6);
    let mut top = 0.0f32;
    for y in 0..h {
        let row = &px[y * pitch..];
        for x in 0..w {
            let codes: [u16; 3] = if out == OUT_PQ {
                let v = u32::from_le_bytes([
                    row[x * 4],
                    row[x * 4 + 1],
                    row[x * 4 + 2],
                    row[x * 4 + 3],
                ]);
                std::array::from_fn(|c| {
                    let ten = ((v >> (10 * c)) & 0x3ff) as u16;
                    (ten << 6) | (ten >> 4)
                })
            } else {
                std::array::from_fn(|c| {
                    let o = x * 8 + c * 2;
                    let lin = f16_to_f32(u16::from_le_bytes([row[o], row[o + 1]]));
                    let nits = if lin.is_finite() {
                        lin.max(0.0) * PAPER_DEFAULT as f32
                    } else {
                        0.0
                    };
                    (pq(nits / 10_000.0) * 65_535.0).round() as u16
                })
            };
            for c in codes {
                top = top.max(pq_nits(f32::from(c) / 65_535.0));
                ppm.extend_from_slice(&c.to_be_bytes());
            }
        }
    }
    Some((ppm, top))
}

/// `RSX_PP_OFFSCREEN=WxH:OUT` (OUT `sdr`, `edr` or `hdr10`): a headless run (gpu-replay)
/// composes each frame into an offscreen image of that size and kind, as a window's present
/// would, and times it on the GPU (with `RSX_GPU_TIME=1`). `(w, h, out)` or `None`.
#[must_use]
pub fn parse_offscreen(text: &str) -> Option<(u32, u32, i32)> {
    let (size, out) = text.trim().split_once(':')?;
    let (w, h) = size.split_once('x')?;
    let (w, h): (u32, u32) = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    let out = match out.trim().to_ascii_lowercase().as_str() {
        "sdr" => OUT_SDR,
        "edr" | "linear" => OUT_LINEAR,
        "hdr10" | "pq" => OUT_PQ,
        _ => return None,
    };
    (w > 0 && h > 0 && w <= 16384 && h <= 16384).then_some((w, h, out))
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_pq_lookup_matches_the_curve_between_its_points() {
        // Trilinear between grid points in sqrt(v), as the pass samples it, against the exact
        // encode, at paper white 203 and 1,000 nits: within one 10-bit code.
        use super::{PQ_LUT_N as N, pq, pq_lut};
        for scale in [0.0203_f32, 0.1] {
            let lut = pq_lut(N, 1.0, scale);
            let at = |r: usize, g: usize, b: usize, k: usize| {
                f32::from(lut[((g * N * N) + b * N + r) * 4 + k]) / 65535.0
            };
            let exact = |v: [f32; 3], k: usize| {
                let m = [
                    [0.627_404, 0.329_282, 0.043_313_6],
                    [0.069_097, 0.919_54, 0.011_361_2],
                    [0.016_391_6, 0.088_013_2, 0.895_595],
                ];
                let l = v.map(|x| x.powf(2.2) * scale);
                pq((m[k][0] * l[0] + m[k][1] * l[1] + m[k][2] * l[2]).max(0.0))
            };
            let mut worst = 0.0_f32;
            for i in 0..=40 {
                for j in 0..=40 {
                    for q in 0..=40 {
                        let v = [i, j, q].map(|x| x as f32 / 40.0);
                        let g = v.map(|x| x.sqrt() * (N - 1) as f32);
                        let c = g.map(|x| (x.floor() as usize).min(N - 2));
                        let t = [g[0] - c[0] as f32, g[1] - c[1] as f32, g[2] - c[2] as f32];
                        for k in 0..3 {
                            let mut s = 0.0;
                            for (dr, dg, db) in [
                                (0, 0, 0),
                                (1, 0, 0),
                                (0, 1, 0),
                                (1, 1, 0),
                                (0, 0, 1),
                                (1, 0, 1),
                                (0, 1, 1),
                                (1, 1, 1),
                            ] {
                                let w = (if dr == 1 { t[0] } else { 1.0 - t[0] })
                                    * (if dg == 1 { t[1] } else { 1.0 - t[1] })
                                    * (if db == 1 { t[2] } else { 1.0 - t[2] });
                                s += w * at(c[0] + dr, c[1] + dg, c[2] + db, k);
                            }
                            worst = worst.max((s - exact(v, k)).abs() * 1023.0);
                        }
                    }
                }
            }
            assert!(worst < 1.0, "scale {scale}: {worst} codes");
        }
    }

    use super::*;

    #[test]
    fn parses_offscreen() {
        assert_eq!(
            parse_offscreen("2560x1440:hdr10"),
            Some((2560, 1440, OUT_PQ))
        );
        assert_eq!(
            parse_offscreen("3840x2160:EDR"),
            Some((3840, 2160, OUT_LINEAR))
        );
        assert_eq!(parse_offscreen("1280x720:sdr"), Some((1280, 720, OUT_SDR)));
        assert_eq!(parse_offscreen("1280x720"), None);
        assert_eq!(parse_offscreen("0x720:sdr"), None);
        assert_eq!(parse_offscreen("1280x720:hdr"), None);
    }

    #[test]
    fn parses_the_setting() {
        assert_eq!(parse(None), OFF);
        assert_eq!(parse(Some(" ON ")), ON);
        assert_eq!(parse(Some("1")), ON);
        assert_eq!(parse(Some("auto")), OFF);
        assert_eq!(choice(ON).0, c"on");
        assert_eq!(
            parse_nits(Some("300"), PAPER_MIN, PAPER_MAX, PAPER_DEFAULT),
            300
        );
        assert_eq!(
            parse_nits(Some("9000"), PAPER_MIN, PAPER_MAX, PAPER_DEFAULT),
            500
        );
        assert_eq!(
            parse_nits(Some("x"), PAPER_MIN, PAPER_MAX, PAPER_DEFAULT),
            203
        );
    }

    #[test]
    fn menu_steps() {
        assert_eq!(next_paper(203, 1), 250);
        assert_eq!(next_paper(210, -1), 203);
        assert_eq!(next_paper(500, 1), 500);
        assert_eq!(next_paper(80, -1), 80);
        assert_eq!(next_peak(1000, 1), 1200);
        assert_eq!(next_peak(1000, -1), 800);
        assert_eq!(next_peak(900, 1), 1000);
        assert_eq!(next_peak(900, -1), 800);
        assert_eq!(next_peak(400, -1), 400);
        assert_eq!(next_peak(10_000, 1), 10_000);
    }

    // Part of MoltenVK 1.4.2's 60 pairs for a CAMetalLayer with the colour space extension
    // (hdr-probe, M1 Pro, 2026-12-15): every format in every colour space, BGRA first.
    const MAC: [(i32, i32); 6] = [
        (vk::B8G8R8A8_UNORM, vk::SRGB_NONLINEAR),
        (vk::B8G8R8A8_UNORM, vk::EXTENDED_SRGB_LINEAR),
        (vk::R16G16B16A16_SFLOAT, vk::SRGB_NONLINEAR),
        (vk::R16G16B16A16_SFLOAT, vk::EXTENDED_SRGB_LINEAR),
        (vk::A2B10G10R10_UNORM, vk::HDR10_ST2084),
        (vk::R8G8B8A8_UNORM, vk::SRGB_NONLINEAR),
    ];

    #[test]
    fn picks_edr_on_apple_and_hdr10_elsewhere() {
        assert_eq!(pick(ON, &MAC, true), Some((3, OUT_LINEAR)));
        assert_eq!(pick(ON, &MAC, false), Some((4, OUT_PQ)));
        assert_eq!(pick(OFF, &MAC, true), Some((0, OUT_SDR)));
        // No HDR offered: SDR.
        assert_eq!(pick(ON, &MAC[..1], true), Some((0, OUT_SDR)));
        // Only HDR10 on Apple: HDR10.
        assert_eq!(
            pick(ON, &[(vk::A2B10G10R10_UNORM, vk::HDR10_ST2084)], true),
            Some((0, OUT_PQ))
        );
        assert_eq!(pick(ON, &[], true), None);
        // An odd list still gets an answer.
        assert_eq!(pick(OFF, &[(123, 7)], false), Some((0, OUT_SDR)));
        // No sRGB pair: the fallback says what its colour space carries.
        let hdr_only = [
            (vk::B8G8R8A8_UNORM, vk::EXTENDED_SRGB_LINEAR),
            (vk::A2B10G10R10_UNORM, vk::HDR10_ST2084),
        ];
        assert_eq!(pick(OFF, &hdr_only, true), Some((0, OUT_LINEAR)));
        assert_eq!(pick(OFF, &hdr_only[1..], false), Some((0, OUT_PQ)));
    }

    #[test]
    fn scales_paper_white() {
        assert!((scale(OUT_LINEAR, PAPER_DEFAULT, true) - 1.0).abs() < 1e-6);
        assert!((scale(OUT_LINEAR, 80, false) - 1.0).abs() < 1e-6);
        assert!((scale(OUT_PQ, 203, false) - 0.0203).abs() < 1e-6);
        assert!((scale(OUT_SDR, 300, true) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn pq_reference_points() {
        // ST 2084: 0 -> 0, 10,000 nits -> 1, 100 nits -> about 0.508, 1,000 -> about 0.752.
        assert!(pq(0.0) < 1e-6);
        assert!((pq(1.0) - 1.0).abs() < 1e-5);
        assert!((pq(0.01) - 0.508).abs() < 2e-3);
        assert!((pq(0.1) - 0.752).abs() < 2e-3);
    }

    #[test]
    fn pq_ppm_of_both_kinds() {
        // Linear: 1.0 is SDR white (203 nits), 0.5 below it; alpha ignored.
        let px: Vec<u8> = [0x3c00u16, 0x3800, 0x0000, 0x3c00]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let (ppm, top) = pq_ppm(&px, 1, 1, 8, OUT_LINEAR).unwrap();
        assert!(ppm.starts_with(b"P6\n1 1\n65535\n"));
        let body = &ppm[ppm.len() - 6..];
        let r = u16::from_be_bytes([body[0], body[1]]);
        assert_eq!(r, (pq(203.0 / 10_000.0) * 65_535.0).round() as u16);
        assert_eq!(u16::from_be_bytes([body[4], body[5]]), 0);
        assert!((top - 203.0).abs() < 1.0, "{top}");
        // PQ: full red, half green, no blue, packed A2B10G10R10.
        let v: u32 = 1023 | (512 << 10) | (3 << 30);
        let (ppm, top) = pq_ppm(&v.to_le_bytes(), 1, 1, 4, OUT_PQ).unwrap();
        let body = &ppm[ppm.len() - 6..];
        assert_eq!(u16::from_be_bytes([body[0], body[1]]), 65_535);
        assert_eq!(
            u16::from_be_bytes([body[2], body[3]]),
            (512 << 6) | (512 >> 4)
        );
        assert_eq!(u16::from_be_bytes([body[4], body[5]]), 0);
        assert!((top - 10_000.0).abs() < 1.0, "{top}");
        assert!(pq_ppm(&v.to_le_bytes(), 1, 1, 4, OUT_SDR).is_none());
        assert!(pq_ppm(&v.to_le_bytes(), 2, 1, 8, OUT_PQ).is_none());
        assert!((pq_nits(pq(0.0203)) - 203.0).abs() < 0.5);
    }

    #[test]
    fn half_floats_and_pfm() {
        assert!((f16_to_f32(0x3c00) - 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0x4000) - 2.0).abs() < 1e-6);
        assert!((f16_to_f32(0xbc00) + 1.0).abs() < 1e-6);
        assert!(f16_to_f32(0x0001) > 0.0);
        let px: Vec<u8> = [0x3c00u16, 0x4000, 0x0000, 0x3c00]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let (pfm, peak) = pfm_from_f16(&px, 1, 1, 8);
        assert!(pfm.starts_with(b"PF\n1 1\n-1.0\n"));
        assert_eq!(pfm.len(), 12 + 12);
        assert!((peak - 2.0).abs() < 1e-6);
    }
}
