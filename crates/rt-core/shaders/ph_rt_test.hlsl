// Perihelion ray tracing core: the standalone check. Pass 0 traces one primary ray per pixel
// (closest hit) and stores the hit; pass 1 traces one shadow ray per hit toward the sun
// (any hit) and writes a shaded RGBA8 picture. Two dispatches so each query is timed apart.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "ph_rt.hlsli"

struct Params {
    float4 cam_pos;     // xyz, w = tan(fov / 2)
    float4 cam_fwd;     // xyz, w = aspect
    float4 cam_right;
    float4 cam_up;
    float4 sun;         // xyz toward the sun, w = scene scale for ray offsets
    uint width;
    uint height;
    uint pass_index;
    uint frame;
};
[[vk::binding(5, PH_RT_SET)]] cbuffer P { Params p; };
[[vk::binding(6, PH_RT_SET)]] RWStructuredBuffer<uint> out_rgba;
[[vk::binding(7, PH_RT_SET)]] RWStructuredBuffer<float4> gbuf;   // 2 per pixel: position + t, normal + user

float3 albedo_of(uint user) {
    uint h = user * 2654435761u;
    return float3(float((h >> 8) & 255u), float((h >> 16) & 255u), float((h >> 24) & 255u)) / 255.0 * 0.6 + 0.3;
}

uint pack(float3 c) {
    c = saturate(pow(max(c, 0.0), 1.0 / 2.2));
    return uint(c.r * 255.0 + 0.5) | (uint(c.g * 255.0 + 0.5) << 8) | (uint(c.b * 255.0 + 0.5) << 16) | 0xff000000u;
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= p.width || tid.y >= p.height) return;
    uint i = tid.y * p.width + tid.x;
    if (p.pass_index == 0u) {
        float2 ndc = (float2(tid.xy) + 0.5) / float2(p.width, p.height) * 2.0 - 1.0;
        float3 d = normalize(p.cam_fwd.xyz + p.cam_right.xyz * (ndc.x * p.cam_pos.w * p.cam_fwd.w)
                             - p.cam_up.xyz * (ndc.y * p.cam_pos.w));
        PhRay r;
        r.o = p.cam_pos.xyz;
        r.tmin = 0.0;
        r.d = d;
        r.tmax = 1e30;
        PhHit h;
        if (ph_trace_closest(r, 0xffu, h)) {
            float3 n = ph_hit_normal(h);
            if (dot(n, d) > 0.0) n = -n;
            gbuf[i * 2u] = float4(r.o + d * h.t, h.t);
            gbuf[i * 2u + 1u] = float4(n, asfloat(h.user));
        } else {
            gbuf[i * 2u] = float4(0.0, 0.0, 0.0, -1.0);
            gbuf[i * 2u + 1u] = float4(0.0, 0.0, 0.0, 0.0);
        }
        return;
    }
    float4 g0 = gbuf[i * 2u];
    float4 g1 = gbuf[i * 2u + 1u];
    if (g0.w < 0.0) {
        float v = float(tid.y) / float(p.height);
        out_rgba[i] = pack(lerp(float3(0.55, 0.7, 0.95), float3(0.2, 0.3, 0.55), v));
        return;
    }
    float3 n = g1.xyz;
    float ndl = dot(n, p.sun.xyz);
    float lit = 0.0;
    if (ndl > 0.0) {
        PhRay s;
        s.o = g0.xyz + n * (p.sun.w * 1e-4);
        s.tmin = 0.0;
        s.d = p.sun.xyz;
        s.tmax = 1e30;
        lit = ph_trace_any(s, 0xffu) ? 0.0 : ndl;
    }
    float3 a = albedo_of(asuint(g1.w));
    out_rgba[i] = pack(a * (0.18 + 0.9 * lit));
}
