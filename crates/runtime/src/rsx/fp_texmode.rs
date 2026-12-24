//! Fragment programs specialised to the texture modes a draw actually uses.
//!
//! With the dynamic texture modes (`RSX_FP_DYNAMIC_TEX`, on by default) the fragment
//! program decompiler (`rsx_fp_decompiler.c`) wraps every texture fetch in
//! `rsx_texmode(fetch, Nu)`, which reads unit N's mode from the constant block `fp_texp[N]`
//! (`.z` the sRGB channel bits or a Y16_X16 remap code, `.w` the biased, signed and 3D
//! bits) and applies it. One program text serves every combination of modes, so a texture
//! with other modes never needs a new pipeline. The price is paid on the GPU: every fetch
//! carries the whole decoder (the remap, the sRGB curve with its `pow` fallback, the signed
//! decodes) and the branches around it, which costs registers and occupancy in every draw,
//! including the draws whose units need nothing (most fetches).
//!
//! The draw's modes are known on the render thread when it draws: they are the constants
//! it hands the GPU. [`classify`] gives each unit the program fetches a class, and
//! [`specialize`] rewrites the program text for them. A unit whose `.w` is 0 or only the
//! biased bit and whose `.z` is 0 or sRGB channel bits (1 to 15) gets the steps
//! `rsx_texmode` runs for it, written out: the sRGB curve on the masked channels through
//! `rsx_tm_g<mask>`, then `* 2.0 - 1.0` when biased; a unit with no mode is the
//! fetch as it is. Any other unit keeps `rsx_texmode`.
//!
//! The arithmetic of each class is the one `rsx_texmode` runs for those modes, so a
//! specialised program computes what the dynamic one does. The Vulkan backend
//! (`rsx_vulkan_backend.c`) builds the specialised pipeline on first use (in the background
//! when its builders run, drawing with the dynamic one until it is ready) and uses it only
//! for draws whose classes match it.

/// A unit `rsx_texmode` handles in full (or one the program doesn't fetch).
pub const GENERIC: u8 = 0;
/// A unit whose modes are written out: `KNOWN | BIASED? | sRGB channel bits`.
pub const KNOWN: u8 = 0x80;
/// The unit's fetch is biased (`* 2.0 - 1.0`), after any sRGB curve.
pub const BIASED: u8 = 0x10;
/// The unit's texture holds values in [0, 1] (a UNORM or block-compressed format), so its sRGB
/// curve needs no branch for values above 1 (set only with channel bits).
pub const UNORM: u8 = 0x20;

use std::collections::BTreeSet;

/// `fp_texp[N].w` bit 24: the unit's texture is a replacement MSDF (`RSX_TEX_REPLACE_MSDF`).
pub const W_MSDF: u32 = 1 << 24;
/// `fp_texp[N].w` bit 26: the unit's texture is a layered replacement
/// (`RSX_TEX_REPLACE_LAYERED`).
pub const W_LAYERED: u32 = 1 << 26;

/// A unit's `fp_texp[N].w` as a float from its mode bits: `low` the biased, signed,
/// stored-offset and 3D bits (0 to 23, exact in a float). A replacement MSDF or layered image
/// is the pack's plain RGBA through an identity view, so the guest texture's modes don't apply
/// to it and its `.w` is the flag alone, exactly [`W_MSDF`] or [`W_LAYERED`] (the low bits
/// beside bit 24 or 26 would not survive the float anyway).
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "every value returned is exact in an f32"
)]
pub fn texp_w(low: u32, msdf: bool, layered: bool) -> f32 {
    if layered {
        W_LAYERED as f32
    } else if msdf {
        W_MSDF as f32
    } else {
        (low & 0x00FF_FFFF) as f32
    }
}

const CALL: &str = "rsx_texmode(";
const DEF: &str = "float4 rsx_texmode(float4 c, uint u) {";

/// The name of the sRGB helper for `key`: the channel bits, and [`UNORM`].
fn gamma_name(key: u8) -> String {
    let u = if key & UNORM != 0 { "u" } else { "" };
    format!("rsx_tm_g{}{u}", key & 0xF)
}

/// The sRGB helper for `key` (channel bits 1 to 15, and [`UNORM`]), inserted before
/// `rsx_texmode`'s definition. It is `rsx_texmode`'s sRGB step (`_rsx_srgb_dec_hi`'s curve,
/// then the linear segment, blended in by the channel mask) on the masked channels alone: the
/// others pass through, as a blend weight of 0 leaves them. With [`UNORM`] the curve's branch
/// for values above 1, which such a texture never takes, is left out.
fn gamma_fn(key: u8) -> String {
    let g = key & 0xF;
    let sw: String = "xyzw"
        .chars()
        .enumerate()
        .filter(|&(i, _)| g >> i & 1 != 0)
        .map(|(_, c)| c)
        .collect();
    let ty = match sw.len() {
        1 => "float".to_string(),
        n => format!("float{n}"),
    };
    let poly = super::fp_srgb::horner(&super::fp_srgb::DECODE, "x");
    let hi = if key & UNORM != 0 {
        format!("{ty} x = max(v, 0.0);\n    {ty} hi = {poly};\n")
    } else {
        format!(
            "{ty} hi;\n    \
             if (any(c > 1.0)) hi = pow(max((v + 0.055) / 1.055, 0.0), 2.4);\n    \
             else {{ {ty} x = max(v, 0.0); hi = {poly}; }}\n"
        )
    };
    format!(
        "float4 {}(float4 c) {{\n    \
         {ty} v = c.{sw};\n    \
         {hi}    \
         float4 r = c;\n    \
         r.{sw} = lerp(v, lerp(hi, v / 12.92, step(v, 0.04045)), 1.0);\n    \
         return r;\n}}\n",
        gamma_name(key)
    )
}

/// The classes of the units in `units` (bit N for unit N) from the draw's `fp_texp` block, 16
/// `float4`s; units outside `units` are [`GENERIC`]. `unorm`: the units whose bound texture
/// holds values in [0, 1].
pub fn classify(texp: &[f32; 64], units: u16, unorm: u16) -> [u8; 16] {
    let mut c = [GENERIC; 16];
    for (u, class) in c
        .iter_mut()
        .enumerate()
        .filter(|&(u, _)| units >> u & 1 != 0)
    {
        let (z, w) = (texp[u * 4 + 2], texp[u * 4 + 3]);
        let biased = match w {
            0.0 => 0,
            1.0 => BIASED,
            _ => continue,
        };
        if (0.0..16.0).contains(&z) && z.fract() == 0.0 {
            let range = UNORM * u8::from(z != 0.0 && unorm >> u & 1 != 0);
            *class = KNOWN | biased | range | z as u8;
        }
    }
    c
}

/// Each `rsx_texmode(expr, Nu)` call in `text`: the byte range of the whole call, of `expr`,
/// and N. Calls whose unit isn't a literal (the definition's own parameters) are left out.
fn calls(text: &str) -> Vec<(usize, usize, usize, usize, usize)> {
    let b = text.as_bytes();
    let call = |start: usize| {
        if start > 0 && (b[start - 1].is_ascii_alphanumeric() || b[start - 1] == b'_') {
            return None;
        }
        let open = start + CALL.len();
        let (mut depth, mut comma) = (0u32, None);
        let close = (open..b.len()).find(|&i| {
            match b[i] {
                b'(' => depth += 1,
                b')' if depth == 0 => return true,
                b')' => depth -= 1,
                b',' if depth == 0 => comma = Some(i),
                _ => {}
            }
            false
        })?;
        let comma = comma?;
        let n = text[comma + 1..close]
            .trim()
            .strip_suffix('u')?
            .parse()
            .ok();
        Some((start, close + 1, open, comma, n.filter(|&n| n < 16)?))
    };
    text.match_indices(CALL)
        .filter_map(|(start, _)| call(start))
        .collect()
}

/// The units `text` calls `rsx_texmode` for (bit N for unit N), 0 when it calls none.
pub fn units(text: &str) -> u16 {
    calls(text).iter().fold(0, |m, c| m | 1 << c.4)
}

/// `text` with each `rsx_texmode` call written for its unit's class. `None` when no unit has
/// a class other than [`GENERIC`] (outside a call kept whole) or the text isn't in the
/// decompiler's form.
pub fn specialize(text: &str, class: &[u8; 16]) -> Option<String> {
    let def = text.find(DEF)?;
    // The calls to write out: those after the definition, but not one inside another call's
    // operand (none in the decompiler's output), which stays as it is.
    let mut outer_end = def;
    let calls: Vec<_> = calls(text)
        .into_iter()
        .filter(|c| {
            let top = c.0 >= outer_end;
            if top {
                outer_end = c.1;
            }
            top && class[c.4] & KNOWN != 0
        })
        .collect();
    if calls.is_empty() {
        return None;
    }
    // The helpers of the channel masks the calls use, once each, before the definition.
    let key = |c: u8| c & (UNORM | 0xF);
    let helpers: String = calls
        .iter()
        .map(|c| key(class[c.4]))
        .filter(|k| k & 0xF != 0)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(gamma_fn)
        .collect();
    let mut out = String::with_capacity(text.len() + helpers.len() + 16 * calls.len());
    out.push_str(&text[..def]);
    out.push_str(&helpers);
    let mut copied = def;
    for &(start, end, open, comma, unit) in &calls {
        let (c, expr) = (class[unit], &text[open..comma]);
        let v = match c & 0xF {
            0 => format!("({expr})"),
            _ => format!("{}({expr})", gamma_name(key(c))),
        };
        out.push_str(&text[copied..start]);
        out.push_str(&if c & BIASED == 0 {
            v
        } else {
            format!("({v} * 2.0 - 1.0)")
        });
        copied = end;
    }
    out.push_str(&text[copied..]);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PRELUDE: &str = "float4 _rsx_srgb_dec_hi(float4 c) { return c; }\n\
                           float4 rsx_texmode(float4 c, uint u) {\n    float4 tp = fp_texp[u];\n    \
                           if (tp.z == 0.0 && tp.w == 0.0) return c;\n    return c;\n}\n";

    fn prog(body: &str) -> String {
        format!("{PRELUDE}float4 main(PSInput input) : SV_TARGET {{\n{body}}}\n")
    }

    #[test]
    fn texp_w_keeps_every_bit_it_holds() {
        for low in [
            0,
            1,
            0x3F,
            0x2A,
            (5 << 6) | (1 << 18) | (3 << 19) | (1 << 23),
        ] {
            assert_eq!(texp_w(low, false, false) as u32, low, "{low:#x}");
        }
        // The flags stand alone, so `.w` reads back as exactly one of them.
        assert_eq!(texp_w(0x2B, true, false) as u32, W_MSDF);
        assert_eq!(texp_w(0x2B, false, true) as u32, W_LAYERED);
        assert_eq!(texp_w(0x2B, true, true) as u32, W_LAYERED);
    }

    #[test]
    fn classifies_by_mode() {
        let mut tp = [0.0f32; 64];
        tp[4 + 2] = 7.0; // unit 1: sRGB rgb
        tp[2 * 4 + 2] = 7.0; // unit 2: sRGB, biased
        tp[2 * 4 + 3] = 1.0;
        tp[3 * 4 + 2] = 0x4A0 as f32; // unit 3: a Y16_X16 remap code
        tp[4 * 4 + 2] = 2.5; // unit 4: not a channel mask
        tp[5 * 4 + 3] = 2.0; // unit 5: a signed channel
        tp[6 * 4 + 3] = 1.0; // unit 6: biased
        let c = classify(&tp, 0b111_1111, 0b11);
        let want = [
            KNOWN, // no channel bits: nothing for UNORM to change
            KNOWN | UNORM | 7,
            KNOWN | BIASED | 7,
            GENERIC,
            GENERIC,
            GENERIC,
            KNOWN | BIASED,
        ];
        assert_eq!(c[..7], want);
        assert_eq!(c[7], GENERIC); // not fetched
    }

    #[test]
    fn finds_the_units_called() {
        let p = prog(
            "    float4 a = rsx_texmode(rsx_tex[0].Sample(rsx_samp[0], (input.tc0).xy * fp_texp[0].xy), 0u);\n    \
             float4 b = rsx_texmode(rsx_tex[11].Sample(rsx_samp[11], float2(dot(a.xy, a.zw), 0.5)), 11u);\n    \
             return a + b;\n",
        );
        assert_eq!(units(&p), 1 << 0 | 1 << 11);
        assert_eq!(units(PRELUDE), 0);
    }

    #[test]
    fn rewrites_each_call_for_its_class() {
        let p = prog(
            "    float4 a = rsx_texmode(rsx_tex[0].Sample(rsx_samp[0], f(1, 2)), 0u);\n    \
             float4 b = rsx_texmode(rsx_tex[1].Sample(rsx_samp[1], a.xy), 1u);\n    \
             float4 c = rsx_texmode(rsx_tex[2].Sample(rsx_samp[2], a.zw), 2u);\n    \
             float4 d = rsx_texmode(rsx_tex[3].Sample(rsx_samp[3], a.zw), 3u);\n    \
             float4 e = rsx_texmode(rsx_tex[4].Sample(rsx_samp[4], a.zw), 4u);\n    \
             return a + b + c;\n",
        );
        let mut class = [GENERIC; 16];
        class[0] = KNOWN;
        class[1] = KNOWN | 7;
        class[3] = KNOWN | BIASED | 1;
        class[4] = KNOWN | UNORM | 7;
        let s = specialize(&p, &class).unwrap();
        for want in [
            "float4 a = (rsx_tex[0].Sample(rsx_samp[0], f(1, 2)));",
            "float4 b = rsx_tm_g7(rsx_tex[1].Sample(rsx_samp[1], a.xy));",
            "float4 c = rsx_texmode(rsx_tex[2].Sample(rsx_samp[2], a.zw), 2u);",
            "float4 d = (rsx_tm_g1(rsx_tex[3].Sample(rsx_samp[3], a.zw)) * 2.0 - 1.0);",
            // UNORM: its own helper, with no branch for values above 1.
            "float4 e = rsx_tm_g7u(rsx_tex[4].Sample(rsx_samp[4], a.zw));",
            "    float3 v = c.xyz;\n",
            "    r.xyz = lerp(v, lerp(hi, v / 12.92",
            "    float v = c.x;\n",
            "    r.x = lerp(v,",
        ] {
            assert!(s.contains(want), "{want}");
        }
        // Each mask's helper goes right before rsx_texmode's definition, once.
        for g in ["1", "7"] {
            let h = format!("float4 rsx_tm_g{g}(float4 c) {{");
            assert_eq!(s.matches(&h).count(), 1);
            assert!(s.find(&h).unwrap() < s.find(DEF).unwrap());
        }
        let u = &s[s.find("float4 rsx_tm_g7u(").unwrap()..];
        let u = &u[..u.find("\n}\n").unwrap()];
        assert!(!u.contains("any(") && u.contains("float3 hi = ("));
        assert_eq!(s.matches("any(c > 1.0)").count(), 2); // g1 and g7 only
        // Everything else is unchanged.
        assert!(s.starts_with("float4 _rsx_srgb_dec_hi"));
        assert!(s.ends_with("    return a + b + c;\n}\n"));
    }

    #[test]
    fn nothing_to_do_is_none() {
        let p = prog("    return rsx_texmode(rsx_tex[0].Sample(rsx_samp[0], input.tc0.xy), 0u);\n");
        assert!(specialize(&p, &[GENERIC; 16]).is_none());
        let mut class = [GENERIC; 16];
        class[3] = KNOWN; // a unit the program doesn't fetch
        assert!(specialize(&p, &class).is_none());
        // A classed unit only inside a call that is kept whole: nothing rewritten.
        let nested = prog(
            "    return rsx_texmode(rsx_tex[0].Sample(rsx_samp[0], rsx_texmode(t1, 1u).xy), 0u);\n",
        );
        let mut inner = [GENERIC; 16];
        inner[1] = KNOWN;
        assert!(specialize(&nested, &inner).is_none());
        // Not the decompiler's form: no definition to put the helper before.
        assert!(specialize("return rsx_texmode(x, 0u);", &[KNOWN; 16]).is_none());
    }
}
