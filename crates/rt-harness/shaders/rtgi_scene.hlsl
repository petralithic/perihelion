// rt-trace's stand-in for a renderer around the RTGI passes: a ray-traced G-buffer (what a
// game's raster pass gives), sun shadows for the direct light, and the composite.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "ph_pathtrace.hlsl"

[[vk::binding(17, PH_RT_SET)]] RWStructuredBuffer<float4> gbuf;     // 2 per pixel: position + t, normal + user
[[vk::binding(18, PH_RT_SET)]] RWStructuredBuffer<float> direct;    // sun visibility * n.l
[[vk::binding(19, PH_RT_SET)]] RWStructuredBuffer<uint> out_rgba;

[numthreads(8, 8, 1)]
void primary(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= f.full_size.x || tid.y >= f.full_size.y) return;
    uint i = tid.y * f.full_size.x + tid.x;
    float3 d = normalize(world_at(tid.xy, 0.5) - f.cam_pos.xyz);
    PhRay r;
    r.o = f.cam_pos.xyz;
    r.tmin = 0.0;
    r.d = d;
    r.tmax = 1e30;
    PhHit h;
    if (ph_trace_closest(r, 0xffu, h)) {
        float3 n = ph_hit_normal(h);
        if (dot(n, d) > 0.0) n = -n;
        float3 p = r.o + d * h.t;
        float4 c = mul(f.view_proj, float4(p, 1.0));
        gbuf[i * 2u] = float4(p, h.t);
        gbuf[i * 2u + 1u] = float4(n, asfloat(h.user));
        depth_in[i] = c.z / c.w;
        normal_in[i] = float4(n, 0.0);
        uint nt, st;
        albedo_table.GetDimensions(nt, st);
        gloss_in[i] = asfloat(albedo_table[min(h.user, nt - 1u)].y);
    } else {
        gloss_in[i] = 0.0;
        gbuf[i * 2u] = float4(0.0, 0.0, 0.0, -1.0);
        gbuf[i * 2u + 1u] = 0.0;
        depth_in[i] = f.reversed_z != 0u ? 0.0 : 1.0;
        normal_in[i] = 0.0;
    }
}

[numthreads(8, 8, 1)]
void shadow(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= f.full_size.x || tid.y >= f.full_size.y) return;
    uint i = tid.y * f.full_size.x + tid.x;
    float4 g0 = gbuf[i * 2u];
    float3 n = gbuf[i * 2u + 1u].xyz;
    float ndl = dot(n, f.sun_dir.xyz);
    float lit = 0.0;
    if (g0.w >= 0.0 && ndl > 0.0) {
        PhRay s;
        s.o = g0.xyz + n * (f.sun_color.w * 1e-3);
        s.tmin = 0.0;
        s.d = f.sun_dir.xyz;
        s.tmax = 1e30;
        lit = ph_trace_any(s, 0xffu) ? 0.0 : ndl;
    }
    direct[i] = lit;
}

uint pack(float3 c) {
    c = c / (1.0 + c * 0.25);
    c = saturate(pow(max(c, 0.0), 1.0 / 2.2));
    return uint(c.r * 255.0 + 0.5) | (uint(c.g * 255.0 + 0.5) << 8) | (uint(c.b * 255.0 + 0.5) << 16) | 0xff000000u;
}

// pc.step: 0 = raster fallback (flat ambient), 1 = with RTGI, 2 = the GI term alone,
// 3 = the path-traced reference.
// pc.dst: which a-trous buffer holds the final GI.
[numthreads(8, 8, 1)]
void composite(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= f.full_size.x || tid.y >= f.full_size.y) return;
    uint i = tid.y * f.full_size.x + tid.x;
    float4 g0 = gbuf[i * 2u];
    if (pc.step == 3u) {
        out_rgba[i] = pack(pt_accum[i].rgb / max(pt_accum[i].w, 1.0));
        return;
    }
    if (g0.w < 0.0) {
        float v = float(tid.y) / float(f.full_size.y);
        out_rgba[i] = pack(f.sky_color.rgb * lerp(1.0, 0.5, v));
        return;
    }
    float4 g1 = gbuf[i * 2u + 1u];
    uint n, stride;
    albedo_table.GetDimensions(n, stride);
    uint mw = albedo_table[min(asuint(g1.w), n - 1u)].x;
    float3 a = ph_material_albedo(mw, float3(0.5, 0.5, 0.5));
    // Depth-aware upsample: of the 2x2 half-res pixels around this one, weight by how close
    // their positions are to this pixel's.
    int2 hp = int2(float2(tid.xy) * float2(f.size) / float2(f.full_size));   // any ratio, odd sizes too
    float3 gi = 0.0;
    float ws = 0.0;
    for (int y = 0; y <= 1; y++) {
        for (int x = 0; x <= 1; x++) {
            int2 q = min(hp + int2(x, y), int2(f.size) - 1);
            uint j = uint(q.y) * f.size.x + uint(q.x);
            float4 gq = gpos[j];
            if (gq.w < 0.0) continue;
            float w = 1.0 / (1e-4 + length(gq.xyz - g0.xyz) / max(gq.w, 1e-3));
            w *= saturate(dot(guide_get(pc.parity, j).xyz, g1.xyz) * 2.0);
            gi += filt_get(pc.dst, j).rgb * w;
            ws += w;
        }
    }
    gi = ws > 0.0 ? gi / ws : 0.0;
    float3 sun = f.sun_color.rgb * direct[i];
    float3 c;
    if (pc.step == 0u) c = a * (sun + f.sky_color.rgb * 0.5);
    else if (pc.step == 1u) c = a * (sun + gi);
    else if (pc.step == 2u) c = gi;
    // RT AO (the ao pass fills the same buffers with visibility): raster ambient times AO,
    // and AO alone.
    else if (pc.step == 4u) c = a * (sun + f.sky_color.rgb * 0.5 * gi.r);
    else if (pc.step == 5u) c = gi.rrr;
    // RT reflections: raster ambient, blended toward the reflection by gloss and Schlick.
    else if (pc.step == 6u || pc.step == 7u) {
        float gl = gloss_in[i];
        float3 v = normalize(g0.xyz - f.cam_pos.xyz);
        float fr = gl * (0.04 + 0.96 * pow(1.0 - saturate(dot(-v, g1.xyz)), 5.0));
        fr = max(fr, gl * 0.25);
        c = pc.step == 7u ? gi * gl : lerp(a * (sun + f.sky_color.rgb * 0.5), gi, fr);
    }
    else c = pt_accum[i].rgb / max(pt_accum[i].w, 1.0);
    // The surface's own glow on the lit views (the path tracer and GI-only views have theirs).
    if (pc.step <= 1u || pc.step == 4u || pc.step == 6u) c += ph_material_emission(mw);
    out_rgba[i] = pack(c);
}
