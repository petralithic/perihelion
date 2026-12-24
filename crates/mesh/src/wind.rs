//! Foliage wind: a vertex program rewritten so its position input sways.
//!
//! The draw engine hands each new pipeline's translated programs to a vertex replacement
//! hook (`rsx_draw_engine_set_vs_replace`); [`patch`] is the rewrite. It adds `ph_wind` to the
//! object-space position (input register 0) before the program runs, so everything after it,
//! the game's transforms, skinning and the backend's own patches (ray-tracing capture), sees
//! the swayed point. The vertex formats and constant layout stay as they are: the time and
//! the draw's sway arrive in `vp_posoffset.w` and `vp_posscale.w` (`rsx_draw_engine_set_wind`),
//! which the viewport transform does not read, and a sway of 0 is the game's own program.
//!
//! Every pass of a plant (depth, shadow, colour, glow) has to sway alike or they no longer
//! meet, and only some of those passes are alpha-tested. So every vertex program is patched,
//! and the ones that pick out foliage are patched with `mark` (the `// ph_wind_mark` line):
//! the draw engine notes the vertex arrays a marking pipeline draws and gives a sway only to
//! draws of those arrays, in whatever pass; the rest get 0 and are exact.
//!
//! Positions are in each array's own units: float programs (the canopies) keep metres-ish
//! object space, but most world geometry is 16-bit integers that reach the program as
//! -32767..32767. So the sway's shape travels with the array, as one word in `vp_posscale.w`
//! (Perihelion `rsx/wind_set.rs`): a height `h`, an anchor `y0`, whether it hangs, and the
//! strength. The sway grows with the rise above the anchor (`(p.y - y0) / h`, clamped to 0..1,
//! squared; below it for hanging moss), so a plant keeps its base (or its top) still, and its
//! largest offset is [`Wind::amplitude`] of `h`. Two sine waves of different periods, phased
//! by position in units of `h`, keep neighbouring plants out of step, and a faster flutter
//! phased at a finer scale ([`Wind::branch`]) moves a tree's branches apart, more toward their
//! tips (away from the trunk).

/// How far a patched program sways.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wind {
    /// Largest offset at full strength and full rise, as a fraction of the sway's height.
    pub amplitude: f32,
    /// The branches' own flutter on top, as a share of the sway: faster, phased by position
    /// at a finer scale so neighbouring branches move apart, growing out from the trunk (the
    /// object's vertical axis) and bobbing up and down as well as sideways.
    pub branch: f32,
}

impl Default for Wind {
    fn default() -> Self {
        // 6 cm on the canopies' 1.5 m.
        Self {
            amplitude: 0.04,
            branch: 0.3,
        }
    }
}

/// A surface's sway, measured on its mesh ([`sway_of`]), in its position units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sway {
    /// The rise over which it grows to full: a typical plant's height.
    pub height: f32,
    /// Where it starts: the lowest base (or for `hanging`, the highest top).
    pub anchor: f32,
    /// It hangs: still at the top, growing downwards.
    pub hanging: bool,
}

/// `m`'s sway: its plants are its separate pieces; the height is their median size (a piece's
/// rise, or half its width for a card lying flat), the anchor the lowest base (highest top for
/// `hanging`). `None` without triangles.
#[must_use]
pub fn sway_of(m: &crate::Mesh, hanging: bool) -> Option<Sway> {
    let ps = m.semantics().position;
    let (tri, count) = crate::scatter::pieces(m, ps);
    if count == 0 {
        return None;
    }
    let tris = m.indices.as_chunks::<3>().0;
    let mut lo = vec![[f32::MAX; 3]; count];
    let mut hi = vec![[f32::MIN; 3]; count];
    for (t, &p) in tris.iter().zip(&tri) {
        let (l, h) = (&mut lo[p as usize], &mut hi[p as usize]);
        for &v in t {
            let q = m.get(v as usize, ps);
            for c in 0..3 {
                l[c] = l[c].min(q[c]);
                h[c] = h[c].max(q[c]);
            }
        }
    }
    let mut sizes: Vec<f32> = lo
        .iter()
        .zip(&hi)
        .filter(|(l, _)| l[0] <= f32::MAX / 2.0)
        .map(|(l, h)| {
            let rise = h[1] - l[1];
            let wide = (h[0] - l[0]).max(h[2] - l[2]);
            if rise < wide / 4.0 { wide / 2.0 } else { rise }
        })
        .filter(|x| x.is_finite() && *x > 0.0)
        .collect();
    if sizes.is_empty() {
        return None;
    }
    let mid = sizes.len() / 2;
    let height = *sizes.select_nth_unstable_by(mid, f32::total_cmp).1;
    let anchor = if hanging {
        hi.iter().map(|h| h[1]).fold(f32::MIN, f32::max)
    } else {
        lo.iter().map(|l| l[1]).fold(f32::MAX, f32::min)
    };
    Some(Sway {
        height,
        anchor,
        hanging,
    })
}

const MAIN: &str = "VSOutput main(VSInput input) {\n";
/// The program's temporaries, with or without `precise` (the backend may strip it): the
/// sway goes on the line before.
const BODY: &str = "float4 r[32];";

/// Whether a pixel program cuts pixels by alpha (`discard` or `clip(`): leaves, grass and
/// other cards.
#[must_use]
pub fn alpha_tested(ps: &str) -> bool {
    ps.contains("discard") || ps.contains("clip(")
}

/// `vs` with the wind added to its position input, or `None` when it is not a translated
/// vertex program that reads one. `mark`: its draws are foliage (their arrays sway in every
/// pass).
#[must_use]
pub fn patch(vs: &str, w: Wind, mark: bool) -> Option<String> {
    if !vs.contains("v[0]=input.a0;") || vs.contains("ph_wind") {
        return None;
    }
    let main = vs.find(MAIN)?;
    let body = vs[main..].find(BODY).map(|i| main + i)?;
    let body = vs[..body].rfind('\n').map_or(body, |i| i + 1);
    if body < main {
        return None;
    }
    // The word: bits 0-15 the anchor (half float), 16-23 the height (2^(c/8 - 8)), 24-30 the
    // strength (2^(c/8 - 8)), 31 hanging; 0 is no sway.
    let f = format!(
        "float3 ph_wind(float3 p) {{\n\
         \x20   uint w = asuint(vp_posscale.w);\n\
         \x20   if (w == 0u) return (float3)0;\n\
         \x20   float t = vp_posoffset.w;\n\
         \x20   float h = exp2(float((w >> 16) & 0xffu) * 0.125 - 8.0);\n\
         \x20   float s = exp2(float((w >> 24) & 0x7fu) * 0.125 - 8.0);\n\
         \x20   float y0 = f16tof32(w & 0xffffu);\n\
         \x20   float k = saturate(((w >> 31) != 0u ? y0 - p.y : p.y - y0) / h);\n\
         \x20   float ph = dot(p.xz * (1.5 / h), float2(0.37, 0.23));\n\
         \x20   float a = sin(t * 1.9 + ph) * 0.7 + sin(t * 4.3 + ph * 2.7) * 0.3;\n\
         \x20   float b = sin(t * 1.3 + ph * 1.7) * 0.5;\n\
         \x20   float r = saturate(length(p.xz) / h);\n\
         \x20   float q = dot(p, float3(5.3, 3.1, 4.7) / h);\n\
         \x20   float f = sin(t * 7.1 + q) * 0.6 + sin(t * 11.3 + q * 1.9) * 0.4;\n\
         \x20   float3 d = float3(a, 0.0, b) + float3(0.5, 1.0, 0.5) * (f * {branch:.6} * r);\n\
         \x20   return d * ({amp:.6} * h * s * k * k);\n\
         }}\n",
        amp = w.amplitude,
        branch = w.branch,
    );
    let mut out = String::with_capacity(vs.len() + f.len() + 64);
    if mark {
        out.push_str("// ph_wind_mark\n");
    }
    out.push_str(&vs[..main]);
    out.push_str(&f);
    out.push_str(&vs[main..body]);
    out.push_str("    v[0].xyz += ph_wind(v[0].xyz);\n");
    out.push_str(&vs[body..]);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const VS: &str = "cbuffer VPConst : register(b0) { float4 vp_c[512]; float4 vp_posscale; float4 vp_posoffset; };\n\
        VSOutput main(VSInput input) {\n    float4 v[16];\n    v[0]=input.a0;\n    v[8]=input.a8;\n\
        \x20   precise float4 r[32]; precise float4 o[16];\n    o[0] = v[0];\n    return Out;\n}\n";

    #[test]
    fn sways_the_position_before_the_program_reads_it() {
        let p = patch(VS, Wind::default(), true).unwrap();
        let add = p.find("v[0].xyz += ph_wind(v[0].xyz);").unwrap();
        assert!(p.find("v[0]=input.a0;").unwrap() < add);
        assert!(add < p.find("o[0] = v[0];").unwrap());
        assert!(p.find("float3 ph_wind").unwrap() < p.find(MAIN).unwrap());
        assert!(patch(&p, Wind::default(), false).is_none(), "patched once");
        assert!(p.starts_with("// ph_wind_mark\n"));
        assert!(
            !patch(VS, Wind::default(), false)
                .unwrap()
                .contains("ph_wind_mark")
        );
    }

    #[test]
    fn finds_the_body_without_precise() {
        let plain = VS.replace("precise ", "");
        let p = patch(&plain, Wind::default(), false).unwrap();
        assert!(p.contains("ph_wind(v[0].xyz);\n    float4 r[32];"));
    }

    #[test]
    fn leaves_programs_without_a_position_input() {
        assert!(patch(&VS.replace("v[0]=input.a0;", ""), Wind::default(), false).is_none());
        assert!(
            patch(
                "float4 main() : SV_Target { return 0; }",
                Wind::default(),
                false
            )
            .is_none()
        );
    }

    /// A standing quad (two triangles) at `x`, from `y` up by `h`.
    fn quad(m: &mut crate::Mesh, x: f32, y: f32, h: f32) {
        let b = (m.verts.len()) as u32;
        for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (1.0, h), (0.0, h)] {
            m.verts.push([x + dx, y + dy, 0.0, 1.0]);
        }
        m.indices.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
    }

    #[test]
    fn a_sway_is_a_typical_plant_from_the_lowest_base() {
        let mut m = crate::Mesh {
            attrs: vec![0],
            verts: Vec::new(),
            indices: Vec::new(),
        };
        // 16-bit units: plants 2000, 3000 and 9000 tall on a slope.
        quad(&mut m, 0.0, 23_000.0, 2000.0);
        quad(&mut m, 5000.0, 23_500.0, 3000.0);
        quad(&mut m, 9000.0, 24_000.0, 9000.0);
        let s = sway_of(&m, false).unwrap();
        assert_eq!(
            s.height, 3000.0,
            "the median plant, not the slope or the tallest"
        );
        assert_eq!(s.anchor, 23_000.0);
        let s = sway_of(&m, true).unwrap();
        assert_eq!(s.anchor, 33_000.0, "hanging: from the highest top");
        assert!(s.hanging);
        // A card lying flat: half its width.
        let mut flat = crate::Mesh {
            attrs: vec![0],
            verts: vec![
                [0.0, 5.0, 0.0, 1.0],
                [4.0, 5.0, 0.0, 1.0],
                [4.0, 5.0, 4.0, 1.0],
            ],
            indices: vec![0, 1, 2],
        };
        assert_eq!(sway_of(&flat, false).unwrap().height, 2.0);
        flat.indices.clear();
        assert!(sway_of(&flat, false).is_none());
    }

    #[test]
    fn the_program_reads_its_sway_from_the_word() {
        let p = patch(VS, Wind::default(), false).unwrap();
        assert!(p.contains("uint w = asuint(vp_posscale.w);"));
        assert!(p.contains("if (w == 0u) return (float3)0;"));
        assert!(p.contains("f16tof32(w & 0xffffu)"));
        assert!(p.contains("(0.040000 * h * s * k * k)"));
        // Branches: a flutter growing away from the trunk.
        assert!(p.contains("float r = saturate(length(p.xz) / h);"));
        assert!(p.contains("(f * 0.300000 * r)"));
    }

    #[test]
    fn alpha_test_is_discard_or_clip() {
        assert!(alpha_tested("if (c.a < 0.5) discard;"));
        assert!(alpha_tested("clip(c.a - 0.5);"));
        assert!(!alpha_tested("return c;"));
    }
}
