//! The capture edit to a decompiled vertex program (HLSL, before glslang).
//!
//! A scene draw's vertex program also stores each vertex's position in ray space, (x * w,
//! y * w, w) for its viewport pixel (x, y) and clip w, into the capture buffer at the draw's
//! base plus its vertex index. The position is the program's own output before glslang's Y
//! flip (D3D clip space, +y up), mapped through the viewport the draw is drawn with. A vertex
//! at or past the far plane (a sky drawn there) is stored as NaN, which drops its triangles
//! from the structure: a sky would otherwise stand between everything and the sun.
//!
//! In world mode ([`patch_vertex`] with the view-projection's first register) it stores each
//! vertex in world space instead: its clip position solved back through the frame's
//! view-projection (its x, y and w rows), which the game's vertex constants hold in four
//! consecutive rows; with a model register, on through the inverse of the draw's model matrix
//! into its object space. The first vertex of each draw also stores, at the vertex slot the push
//! constant's `pad` names (16-byte aligned), the world-to-ray-space transform (three float4
//! rows), and after it the draw's model matrix (four float3 columns) at the slot `bit` names,
//! for the instance level. In the light shaders' blend (mode 2), `pad` is the visibility
//! buffer's size in words, which bounds their neighbour reads (`GetDimensions` on a storage
//! buffer reads wrong through MoltenVK).
//!
//! The shared declarations ([`PUSH`]) are the light shaders' too: one push-constant block for
//! both stages and three storage buffers in descriptor set 1, which the Vulkan backend's
//! pipeline layout has while ray tracing is available.

/// The push constants and set 1, as both the capture edit and the light shaders declare them.
/// `vp`, `base`, `on`, `scale` (and `width`, the draw's first vertex, and `cap`, its vertex count): the capture (vertex stage). `mode`, `bit`, `width`, `cap`: the
/// light draws (pixel stage; mode 0 no ray tracing, 1 file rays, 2 read the result), with
/// `height` beside `width` (modes 1 and 3) so a GI grid test can tell targets of one width apart,
/// and in mode 3 `list`, the light-list page's offset in a half of the visibility buffer
/// ([`super::list`]).
pub const PUSH: &str = "struct PhRtPush { float4 vp; int base; uint on; float scale; uint pad; uint mode; uint bit; uint width; uint cap; uint height; uint list; };
[[vk::push_constant]] ConstantBuffer<PhRtPush> ph_rt;
";

const CAPTURE: &str = "[[vk::binding(0, 1)]] RWByteAddressBuffer ph_rt_cap;
void ph_rt_store(float4 p, uint vid) {
    if (ph_rt.on == 0u) return;
    float w = p.w;
    float k = (w > 0.0 && p.z >= w * 0.99999) ? asfloat(0x7fc00000u) : ph_rt.scale;
    // Only the draw's own slots: an index past its vertices (never expected) stores nothing.
    if (vid >= ph_rt.cap) return;
    uint i = uint(ph_rt.base + int(vid)) * 12u;
    ph_rt_cap.Store3(i, asuint(float3((ph_rt.vp.x * w + (p.x + w) * 0.5 * ph_rt.vp.z) * k,
                                      (ph_rt.vp.y * w + (w - p.y) * 0.5 * ph_rt.vp.w) * k,
                                      w * k)));
}
";

const CAPTURE_WORLD: &str = "[[vk::binding(0, 1)]] RWByteAddressBuffer ph_rt_cap;
float4x4 ph_rt_inverse(float4x4 m) {
    float4 a = m[0], b = m[1], c = m[2], d = m[3];
    float s0 = a.x * b.y - b.x * a.y, s1 = a.x * b.z - b.x * a.z, s2 = a.x * b.w - b.x * a.w;
    float s3 = a.y * b.z - b.y * a.z, s4 = a.y * b.w - b.y * a.w, s5 = a.z * b.w - b.z * a.w;
    float c5 = c.z * d.w - d.z * c.w, c4 = c.y * d.w - d.y * c.w, c3 = c.y * d.z - d.y * c.z;
    float c2 = c.x * d.w - d.x * c.w, c1 = c.x * d.z - d.x * c.z, c0 = c.x * d.y - d.x * c.y;
    float k = 1.0 / (s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0);
    return float4x4(
        float4( b.y * c5 - b.z * c4 + b.w * c3, -a.y * c5 + a.z * c4 - a.w * c3,  d.y * s5 - d.z * s4 + d.w * s3, -c.y * s5 + c.z * s4 - c.w * s3) * k,
        float4(-b.x * c5 + b.z * c2 - b.w * c1,  a.x * c5 - a.z * c2 + a.w * c1, -d.x * s5 + d.z * s2 - d.w * s1,  c.x * s5 - c.z * s2 + c.w * s1) * k,
        float4( b.x * c4 - b.y * c2 + b.w * c0, -a.x * c4 + a.y * c2 - a.w * c0,  d.x * s4 - d.y * s2 + d.w * s0, -c.x * s4 + c.y * s2 - c.w * s0) * k,
        float4(-b.x * c3 + b.y * c1 - b.z * c0,  a.x * c3 - a.y * c1 + a.z * c0, -d.x * s3 + d.y * s1 - d.z * s0,  c.x * s3 - c.y * s1 + c.z * s0) * k);
}
void ph_rt_store(float4 p, uint vid) {
    if (ph_rt.on == 0u) return;
    float4x4 vp = float4x4(vp_c[PH_RT_VP], vp_c[PH_RT_VP + 1], vp_c[PH_RT_VP + 2], vp_c[PH_RT_VP + 3]);
    float3 ps = vp_posscale.xyz, po = vp_posoffset.xyz;
    float3 cs = float3(ps.x != 0.0 ? ps.x : 1.0, ps.y != 0.0 ? ps.y : 1.0, ps.z != 0.0 ? ps.z : 1.0);
    float4 c = float4((p.xyz - p.w * po) / cs, p.w);
    // Solved from clip x, y and w only: linear in view space and well conditioned, where
    // clip z's depth mapping loses precision with distance.
    float3 r0 = vp[0].xyz, r1 = vp[1].xyz, r2 = vp[3].xyz;
    float3 b = float3(c.x - vp[0].w, c.y - vp[1].w, c.w - vp[3].w);
    float3 k0 = cross(r1, r2), k1 = cross(r2, r0), k2 = cross(r0, r1);
    float det = dot(r0, k0);
    bool sky = !(p.w > 0.0) || p.z >= p.w * 0.99999 || det == 0.0;
    float3 w = sky ? asfloat(uint3(0x7fc00000u, 0x7fc00000u, 0x7fc00000u)) : (b.x * k0 + b.y * k1 + b.z * k2) / det;
    // Object space through the draw's model matrix where it has one that inverts (a stale or
    // unused one still gives back the same world positions through its instance transform).
    float4x4 m = float4x4(float4(1, 0, 0, 0), float4(0, 1, 0, 0), float4(0, 0, 1, 0), float4(0, 0, 0, 1));
#ifdef PH_RT_MODEL
    float4x4 mm = float4x4(vp_c[PH_RT_MODEL], vp_c[PH_RT_MODEL + 1], vp_c[PH_RT_MODEL + 2], float4(0, 0, 0, 1));
    float4x4 mi = ph_rt_inverse(mm);
    bool good = all(isfinite(mi[0])) && all(isfinite(mi[1])) && all(isfinite(mi[2]))
        && all(abs(mi[0].xyz) < 1e6) && all(abs(mi[1].xyz) < 1e6) && all(abs(mi[2].xyz) < 1e6);
    if (good) { m = mm; w = mul(mi, float4(w, 1.0)).xyz; }
#endif
    // Only the draw's own slots: an index past its vertices (never expected) stores nothing.
    if (vid < ph_rt.cap) ph_rt_cap.Store3(uint(ph_rt.base + int(vid)) * 12u, asuint(w));
    // The draw's matrices, once: from the first vertex it runs (ph_rt.width in a capture draw).
    if (vid == ph_rt.width) {
        uint mo = ((ph_rt.pad * 12u + 15u) & ~15u) + 48u + ph_rt.bit * 48u;
        ph_rt_cap.Store4(mo, asuint(float4(m[0].x, m[1].x, m[2].x, m[0].y)));
        ph_rt_cap.Store4(mo + 16u, asuint(float4(m[1].y, m[2].y, m[0].z, m[1].z)));
        ph_rt_cap.Store4(mo + 32u, asuint(float4(m[2].z, m[0].w, m[1].w, m[2].w)));
        // Ray space is K * pos, pos = S * clip, clip = VP * world: rows of K * S * VP.
        float4 r0 = cs.x * vp[0] + po.x * vp[3], r1 = cs.y * vp[1] + po.y * vp[3], r3 = vp[3];
        float k = ph_rt.scale;
        uint o = (ph_rt.pad * 12u + 15u) & ~15u;
        ph_rt_cap.Store4(o, asuint(k * (ph_rt.vp.x * r3 + 0.5 * ph_rt.vp.z * (r0 + r3))));
        ph_rt_cap.Store4(o + 16u, asuint(k * (ph_rt.vp.y * r3 + 0.5 * ph_rt.vp.w * (r3 - r1))));
        ph_rt_cap.Store4(o + 32u, asuint(k * r3));
    }
}
";

/// How much [`patch_vertex`] can add to a program: the backend's output buffer is the program's
/// length plus this (`ph_rt_patch_vs` refuses an edit that doesn't fit).
pub const PATCH_GROWTH: usize = 16384;

const MAIN: &str = "VSOutput main(VSInput input) {";
const RET: &str = "    return Out;\n}";

/// The decompiler's vertex program with the capture added, or `None` when it isn't in the
/// decompiler's form. `world_vp`: the first of the four vertex-constant rows holding the
/// frame's view-projection, for world-space capture.
#[must_use]
pub fn patch_vertex(hlsl: &str, world_vp: Option<u32>, model: Option<u32>) -> Option<String> {
    let main = hlsl.find(MAIN)?;
    let ret = hlsl.rfind(RET)?;
    if ret < main || hlsl.matches(MAIN).count() != 1 {
        return None;
    }
    // A compact program with no attributes already reads the vertex index.
    let (sig, vid) = if hlsl.contains("vertex_id:SV_VertexID") {
        (MAIN.to_owned(), "input.vertex_id")
    } else {
        (
            "VSOutput main(VSInput input, uint ph_rt_vid : SV_VertexID) {".to_owned(),
            "ph_rt_vid",
        )
    };
    let mut out = String::with_capacity(hlsl.len() + PUSH.len() + CAPTURE.len() + 128);
    out.push_str(&hlsl[..main]);
    out.push_str(PUSH);
    match world_vp {
        Some(r) => {
            if !hlsl.contains("vp_posscale") || !hlsl.contains("vp_c[") {
                return None;
            }
            out.push_str(&format!("#define PH_RT_VP {r}\n"));
            if let Some(m) = model {
                out.push_str(&format!("#define PH_RT_MODEL {m}\n"));
            }
            out.push_str(CAPTURE_WORLD);
        }
        None => out.push_str(CAPTURE),
    }
    out.push_str(&sig);
    out.push_str(&hlsl[main + MAIN.len()..ret]);
    out.push_str("    ph_rt_store(Out.pos, ");
    out.push_str(vid);
    out.push_str(");\n");
    out.push_str(&hlsl[ret..]);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The decompiler's shape, cut down.
    const VS: &str = "struct VSInput {
    float4 a0:ATTR0;
};
struct VSOutput {
    float4 pos:SV_Position; float4 t0:TEXCOORD0;
};
cbuffer VPConst : register(b0) {
    float4 vp_c[512];
    float4 vp_posscale;
    float4 vp_posoffset;
};
VSOutput main(VSInput input) {
    float4 o[16];
    o[0] = float4(dot(input.a0, vp_c[0]), dot(input.a0, vp_c[1]), dot(input.a0, vp_c[2]), dot(input.a0, vp_c[3]));
    o[7] = input.a0;
    VSOutput Out;
    float4 _p = o[0];
    precise float4 _hpos = float4(_p.xyz * vp_posscale.xyz + _p.w * vp_posoffset.xyz, _p.w);
    Out.pos = _hpos;
    Out.t0 = o[7];
    return Out;
}
";

    #[test]
    fn the_capture_stores_the_output_position_at_the_draws_base() {
        let p = patch_vertex(VS, None, None).expect("patched");
        assert!(p.contains("VSOutput main(VSInput input, uint ph_rt_vid : SV_VertexID) {"));
        assert!(p.contains("    ph_rt_store(Out.pos, ph_rt_vid);\n    return Out;\n}"));
        assert!(p.find("PhRtPush").unwrap() < p.find("VSOutput main").unwrap());
        assert_eq!(p.matches("return Out;").count(), 1);
    }

    #[test]
    fn a_program_that_reads_the_vertex_index_keeps_its_own() {
        let vs = VS.replace("float4 a0:ATTR0;", "uint vertex_id:SV_VertexID;");
        let p = patch_vertex(&vs, None, None).expect("patched");
        assert!(p.contains("VSOutput main(VSInput input) {"));
        assert!(p.contains("ph_rt_store(Out.pos, input.vertex_id);"));
    }

    /// The backend sizes the edit's buffer as the program plus [`PATCH_GROWTH`]; an edit that
    /// outgrew it was refused for every program (world capture's text passed 4 KiB, and no
    /// draw was captured).
    #[test]
    fn every_edit_fits_the_backends_buffer() {
        for (vp, model) in [(None, None), (Some(8), None), (Some(8), Some(32))] {
            let grown = patch_vertex(VS, vp, model).expect("patched").len() - VS.len();
            eprintln!("capture edit {vp:?} {model:?}: {grown} bytes");
            assert!(grown < PATCH_GROWTH, "{vp:?} {model:?}: {grown} bytes");
        }
    }

    /// A vertex index past the draw's vertex count (`ph_rt.cap` in a capture draw) would store
    /// into the next draw's slots or past the buffer; both capture forms skip it, and world
    /// capture still stores the draw's matrices.
    #[test]
    fn the_capture_stores_only_inside_the_draws_slots() {
        for (vp, model) in [(None, None), (Some(8), Some(32))] {
            let p = patch_vertex(VS, vp, model).expect("patched");
            let store = p.find("ph_rt_cap.Store3(").expect("a position store");
            let guard = p[..store]
                .rfind("ph_rt.cap")
                .expect("a bound before the store");
            assert!(store - guard < 120, "{vp:?}: the bound is not on the store");
        }
        let w = patch_vertex(VS, Some(8), Some(32)).unwrap();
        let bound = w.find("if (vid < ph_rt.cap)").unwrap();
        assert!(w[bound..].contains("if (vid == ph_rt.width)"));
    }

    #[test]
    fn other_programs_are_left_alone() {
        assert!(patch_vertex("float4 main() : SV_Position { return 0; }", None, None).is_none());
    }

    /// glslang takes the edit (with the backend's options) when its CLI is installed.
    #[test]
    fn glslang_compiles_the_edit() {
        let dir = std::env::temp_dir().join(format!("ph-rt-hlsl-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("vs.hlsl");
        std::fs::write(&src, patch_vertex(VS, Some(8), Some(32)).unwrap()).unwrap();
        let out = std::process::Command::new("glslangValidator")
            .args([
                "-D", "-V", "-S", "vert", "-e", "main", "--amb", "--aml", "--iy", "-o",
            ])
            .arg(dir.join("vs.spv"))
            .arg(&src)
            .output();
        let _ = std::fs::remove_dir_all(&dir);
        let Ok(out) = out else { return };
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stdout)
        );
    }
}
