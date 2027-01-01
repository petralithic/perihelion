//! Passes over a decompiled pixel shader's text: the alpha test, the depth-bounds test,
//! unnormalised texture coordinates, WPOS on a multisampled grid and the sRGB export. Each
//! returns the new text, or `Ok(None)` when there is nothing to do; the caller checks it fits
//! its buffer before anything changes.

use super::fmt_g;
use std::fmt::Write;

/// Text a pass cannot patch: not in the decompiler's form, or patched already.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unpatchable;

/// The text after a pass, or `Ok(None)` when it has nothing to do.
pub type Patched = Result<Option<String>, Unpatchable>;

/// The last `    return X;\n}\n` and X (under 96 bytes).
fn last_return(hlsl: &str) -> Result<(usize, &str), Unpatchable> {
    let marker = hlsl.rfind("    return ").ok_or(Unpatchable)?;
    let expr = &hlsl[marker + "    return ".len()..];
    let end = expr.find(";\n}\n").ok_or(Unpatchable)?;
    if end == 0 || end >= 96 {
        return Err(Unpatchable);
    }
    Ok((marker, &expr[..end]))
}

/// The alpha test's comparison (the CELL_GCM function minus 0x200), on target 0's alpha.
fn alpha_pass(cmp: u32, alpha: &str) -> String {
    const OP: [&str; 8] = ["", "<", "==", "<=", ">", "!=", ">=", ""];
    match OP.get(cmp as usize) {
        Some(o) if !o.is_empty() => format!("{alpha}.a {o} _rsx_alpha_ref"),
        _ => "false".into(),
    }
}

/// `quantized`: the test compares what a UNORM target stores, so `fp_alpha.z` (255 there, 0 on
/// float targets) clamps and rounds both sides first. The RSX tests the alpha it writes: an
/// alpha below 0 passes EQUAL 0 (Zolar Forest's shrubs fade with `fade - texture alpha` tested
/// EQUAL 0, so a raw float test dropped every shrub).
fn alpha(hlsl: &str, func: u32, reference: &str, quantized: bool) -> Patched {
    let cmp = if (0x200..=0x207).contains(&func) {
        func - 0x200
    } else {
        7
    };
    if cmp == 7 {
        return Ok(None);
    }
    let (marker, output) = last_return(hlsl)?;
    let mrt = hlsl.contains("struct PSOutput");
    let out = if mrt { "_rsx_out.t0" } else { "_rsx_out" };
    let mut s = String::with_capacity(marker + 400);
    s.push_str(&hlsl[..marker]);
    let _ = writeln!(
        s,
        "    {} _rsx_out = {output};",
        if mrt { "PSOutput" } else { "float4" }
    );
    if quantized {
        let pass = alpha_pass(cmp, "_rsx_a");
        let _ = write!(
            s,
            "    const float _rsx_q = fp_alpha.z;\n    const float4 _rsx_a = _rsx_q > 0.0 ? float4(0.0, 0.0, 0.0, round(saturate({out}.a) * _rsx_q)) : {out};\n    const float _rsx_alpha_ref = _rsx_q > 0.0 ? round({reference} * _rsx_q) : {reference};\n    if (!({pass})) discard;\n    return _rsx_out;\n}}\n"
        );
    } else {
        let pass = alpha_pass(cmp, out);
        let _ = write!(
            s,
            "    const float _rsx_alpha_ref = {reference};\n    if (!({pass})) discard;\n    return _rsx_out;\n}}\n"
        );
    }
    Ok(Some(s))
}

/// `rsx_fp_apply_alpha_test`: the fixed-function alpha test against `reference`, just before
/// the shader returns.
///
/// # Errors
///
/// The text has no final `return` of the decompiler's form.
pub fn alpha_test(hlsl: &str, func: u32, reference: f32) -> Patched {
    alpha(hlsl, func, &fmt_g(f64::from(reference), 9), false)
}

/// `rsx_fp_apply_alpha_test_buffered`: the same against `fp_alpha.x`, on the stored alpha when
/// `fp_alpha.z` ([`super::alpha_scale`]) is set.
///
/// # Errors
///
/// As [`alpha_test`].
pub fn alpha_test_buffered(hlsl: &str, func: u32) -> Patched {
    alpha(hlsl, func, "fp_alpha.x", true)
}

/// Discards what the user clip planes in `ops` cut away, by the distances
/// [`crate::rsx::vp_decompile::user_clip_as_varyings`] hands over. Their inputs come after TEXCOORD8
/// and 9, declared first when the program reads neither, so that the locations match.
///
/// # Errors
///
/// A second application, or text that is not the decompiler's.
pub fn discard_clipped(hlsl: &str, ops: u32) -> Patched {
    if ops == 0 {
        return Ok(None);
    }
    if hlsl.contains("rsx_clip0") {
        return Err(Unpatchable);
    }
    let st = hlsl.find("struct PSInput {\n").ok_or(Unpatchable)?;
    let end = st + hlsl[st..].find("};\n").ok_or(Unpatchable)?;
    let at_main = hlsl.find(" main(PSInput input)").ok_or(Unpatchable)?;
    let body = at_main + hlsl[at_main..].find("{\n").ok_or(Unpatchable)? + 2;
    if end > at_main {
        return Err(Unpatchable);
    }
    let hi = ops >> 8 != 0;
    let mut s = String::with_capacity(hlsl.len() + 256);
    s.push_str(&hlsl[..end]);
    if !hlsl[st..end].contains("TEXCOORD9") {
        s.push_str("    float4 tc8:TEXCOORD8; float4 tc9:TEXCOORD9;\n");
    }
    s.push_str("    float4 rsx_clip0:TEXCOORD12;");
    s.push_str(if hi {
        " float2 rsx_clip1:TEXCOORD13;\n"
    } else {
        "\n"
    });
    s.push_str(&hlsl[end..body]);
    s.push_str("    if (any(input.rsx_clip0 < 0.0)) discard;\n");
    if hi {
        s.push_str("    if (any(input.rsx_clip1 < 0.0)) discard;\n");
    }
    s.push_str(&hlsl[body..]);
    Ok(Some(s))
}

/// `rsx_fp_apply_depth_bounds`: discard outside `[fp_dbounds.x, fp_dbounds.y]`, reading the
/// stored depth from a float copy bound on `unit`.
///
/// # Errors
///
/// A second application, a cube or volume unit, or text not in the buffered form.
pub fn depth_bounds(hlsl: &str, unit: u32) -> Result<String, Unpatchable> {
    const CB: &str = "    float4 fp_alpha;\n";
    if unit >= 16 || hlsl.contains("fp_dbounds") {
        return Err(Unpatchable);
    }
    let name = if hlsl.contains(&format!("Texture2D   rsx_tex{unit} : register(t{unit});\n")) {
        format!("rsx_tex{unit}")
    } else if hlsl.contains("Texture2D    rsx_tex[16] : register(t0);\n") {
        format!("rsx_tex[{unit}]")
    } else {
        return Err(Unpatchable);
    };
    let at_cb = hlsl.find(CB).ok_or(Unpatchable)?;
    let at_main = hlsl.find(" main(PSInput input)").ok_or(Unpatchable)?;
    if at_cb > at_main {
        return Err(Unpatchable);
    }
    let body = at_main + hlsl[at_main..].find("{\n").ok_or(Unpatchable)? + 2;
    let a = at_cb + CB.len();
    let mut s = String::with_capacity(hlsl.len() + 200);
    s.push_str(&hlsl[..a]);
    s.push_str("    float4 fp_dbounds;\n");
    s.push_str(&hlsl[a..body]);
    let _ = write!(
        s,
        "    {{ const float _rsx_zs = {name}.Load(int3(int2(input.position.xy), 0)).r;\n      if (_rsx_zs < fp_dbounds.x || _rsx_zs > fp_dbounds.y) discard; }}\n"
    );
    s.push_str(&hlsl[body..]);
    Ok(s)
}

/// `rsx_fp_apply_unnorm_scale`: texel-space coordinates (`RSX_TEX_FMT_UNNORM`) scaled into
/// 0..1 on the units of `mask`.
///
/// Divided by `dim[u]` (width, height, depth) or, without `dim`, multiplied by
/// `fp_texp[u].xy`. Cube units are skipped; volume units divide by their depth too. Returns
/// the text and the number of call sites scaled.
#[must_use]
pub fn unnorm_scale(
    hlsl: &str,
    mask: u32,
    dim: Option<&[[u32; 3]; 16]>,
    cube_mask: u32,
    volume_mask: u32,
) -> (String, u32) {
    let mut s = hlsl.to_owned();
    let mut patched = 0;
    for u in 0..16usize {
        if (mask >> u) & 1 == 0 || (cube_mask >> u) & 1 != 0 {
            continue;
        }
        let [w, h, d] = dim.map_or([1, 1, 1], |d| d[u]);
        let volume = (volume_mask >> u) & 1 != 0;
        if w == 0 || h == 0 || (volume && d == 0) {
            continue;
        }
        let scale = if dim.is_none() && volume {
            // The constants hold no depth scale: a normalised volume's is 1.
            format!(" * float3(fp_texp[{u}].xy, 1.0)")
        } else if dim.is_none() {
            format!(" * fp_texp[{u}].xy")
        } else if volume {
            format!(
                " * float3({}, {}, {})",
                fmt_g(1.0 / f64::from(w), 9),
                fmt_g(1.0 / f64::from(h), 9),
                fmt_g(1.0 / f64::from(d), 9)
            )
        } else {
            format!(
                " * float2({}, {})",
                fmt_g(1.0 / f64::from(w), 9),
                fmt_g(1.0 / f64::from(h), 9)
            )
        };
        // Every spelling the decompiler gives a 2D unit's fetch, each call scaled once:
        // the search goes on after the site (C marked each one and searched again from the
        // start, and left the marks in the text when it ran out of room).
        for needle in [
            format!("rsx_tex[{u}].Sample(rsx_samp[{u}],"),
            format!("rsx_tex{u}.Sample(rsx_samp[{u}],"),
            format!("rsx_tex2d_{u}("),
        ] {
            let mut from = 0;
            while let Some(at) = s[from..].find(&needle).map(|a| from + a) {
                let Some(open) = s[at..at + needle.len()].rfind('(').map(|o| at + o) else {
                    break;
                };
                let mut depth = 0;
                let Some(close) = s[open..].bytes().position(|c| {
                    depth += i32::from(c == b'(') - i32::from(c == b')');
                    c == b')' && depth == 0
                }) else {
                    break;
                };
                s.insert_str(open + close, &scale);
                from = at + needle.len();
                patched += 1;
            }
        }
        // The other fetches carry arguments after the coordinate, and gradients in texels too.
        // Only with the sizes at hand: `fp_texp[u].xy` also holds the part of a render target a
        // unit reads, and these fetches have never taken that.
        if dim.is_some() {
            patched += scale_arguments(&mut s, u, &scale, &format!("{}, 1.0)", fmt_g2(w, h)));
        }
    }
    (s, patched)
}

/// `float3(1/w, 1/h` for a shadow lookup's coordinate, whose z is the reference.
fn fmt_g2(w: u32, h: u32) -> String {
    format!(
        " * float3({}, {}",
        fmt_g(1.0 / f64::from(w), 9),
        fmt_g(1.0 / f64::from(h), 9)
    )
}

/// [`unnorm_scale`] for unit `u`'s biased, explicit-level, gradient and shadow fetches in the
/// program's body (the helpers before it take coordinates already scaled).
fn scale_arguments(s: &mut String, u: usize, scale: &str, shadow: &str) -> u32 {
    let mut patched = 0;
    let body = s.find("main(").unwrap_or(0);
    for (call, first, count, by) in [
        ("SampleBias", 1, 1, scale),
        ("SampleLevel", 1, 1, scale),
        ("SampleGrad", 1, 3, scale),
        ("shadow", 0, 1, shadow),
    ] {
        let needles = if call == "shadow" {
            vec![format!("rsx_shadow_{u}(")]
        } else {
            vec![
                format!("rsx_tex[{u}].{call}("),
                format!("rsx_tex{u}.{call}("),
            ]
        };
        for needle in needles {
            let mut from = body;
            while let Some(at) = s[from..].find(&needle).map(|a| from + a) {
                let open = at + needle.len();
                from = open;
                let Some(ends) = argument_ends(&s[open..]) else {
                    continue;
                };
                // Last first, so the earlier ends stay where they are.
                for e in ends.iter().skip(first).take(count).rev() {
                    s.insert_str(open + e, by);
                }
                patched += 1;
            }
        }
    }
    patched
}

/// Where each argument of a call ends, given the text after its opening bracket.
fn argument_ends(s: &str) -> Option<Vec<usize>> {
    let (mut depth, mut ends) = (0i32, Vec::new());
    for (i, c) in s.bytes().enumerate() {
        match c {
            b'(' | b'[' => depth += 1,
            b')' if depth == 0 => {
                ends.push(i);
                return Some(ends);
            }
            b')' | b']' => depth -= 1,
            b',' if depth == 0 => ends.push(i),
            _ => {}
        }
    }
    None
}

/// `rsx_fp_apply_wpos_grid`: WPOS as the centre of the pixel its sample belongs to, on a
/// surface kept at its `sx` x `sy` sample grid.
///
/// # Errors
///
/// No entry point, or the grid already applied.
pub fn wpos_grid(hlsl: &str, sx: u32, sy: u32) -> Patched {
    if sx == 0 || sy == 0 {
        return Err(Unpatchable);
    }
    if (sx == 1 && sy == 1) || !hlsl.contains("_rsx_wpos(input.position)") {
        return Ok(None);
    }
    if hlsl.contains("input.position.xy = floor(") {
        return Err(Unpatchable);
    }
    let body = [
        "main(PSInput input) : SV_TARGET {\n",
        "main(PSInput input) {\n",
    ]
    .iter()
    .find_map(|e| hlsl.find(e).map(|at| at + e.len()))
    .ok_or(Unpatchable)?;
    let mut s = hlsl.to_owned();
    s.insert_str(
        body,
        &format!("    input.position.xy = floor(input.position.xy / float2({sx}, {sy})) + 0.5;\n"),
    );
    Ok(Some(s))
}

/// `rsx_fp_apply_srgb_output`: every colour target's RGB encoded linear to sRGB before it is
/// returned (upstream's post pass; the engine uses `rsx_srgb_enc` in the decompile).
///
/// # Errors
///
/// Applied already, or no final `return` ending the text.
pub fn srgb_output(hlsl: &str) -> Result<String, Unpatchable> {
    const HELPER: &str = "float4 _rsx_srgb_output(float4 v) {\n    float3 lo = v.rgb * 12.92;\n    float3 hi = 1.055 * pow(max(v.rgb, (float3)0), (float3)(1.0 / 2.4)) - 0.055;\n    float3 rgb = float3(v.r < 0.0031308 ? lo.r : hi.r,\n                         v.g < 0.0031308 ? lo.g : hi.g,\n                         v.b < 0.0031308 ? lo.b : hi.b);\n    return float4(saturate(rgb), v.a);\n}\n";
    if hlsl.contains("_rsx_srgb_output") {
        return Err(Unpatchable);
    }
    let (marker, output) = last_return(hlsl)?;
    if marker + "    return ".len() + output.len() + 4 != hlsl.len() {
        return Err(Unpatchable);
    }
    let mrt = hlsl.contains("struct PSOutput");
    let mut s = String::with_capacity(HELPER.len() + hlsl.len() + 256);
    s.push_str(HELPER);
    s.push_str(&hlsl[..marker]);
    let _ = writeln!(
        s,
        "    {} _rsx_color_out = {output};",
        if mrt { "PSOutput" } else { "float4" }
    );
    if mrt {
        let mut any = false;
        for t in 0..4 {
            if hlsl.contains(&format!("    float4 t{t} : SV_TARGET{t};")) {
                let _ = writeln!(
                    s,
                    "    _rsx_color_out.t{t} = _rsx_srgb_output(_rsx_color_out.t{t});"
                );
                any = true;
            }
        }
        if !any {
            return Err(Unpatchable);
        }
    } else {
        s.push_str("    _rsx_color_out = _rsx_srgb_output(_rsx_color_out);\n");
    }
    s.push_str("    return _rsx_color_out;\n}\n");
    Ok(s)
}
