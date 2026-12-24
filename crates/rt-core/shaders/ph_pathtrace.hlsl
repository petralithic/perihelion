// Perihelion ray tracing core: the path-traced reference. Multi-bounce diffuse with the sun
// sampled at every vertex (next-event estimation) and Russian roulette after two bounces,
// accumulated progressively over frames into a float4 buffer (rgb sum, w = samples). Not a
// real-time effect: it is ground truth for screenshots and for checking RTGI against.
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Shares ph_rtgi.hlsl's frame block and bindings; adds the accumulation buffer at 20.
// pc.step = bounces (1 = direct + one bounce, like RTGI), pc.src = 1 to reset the sum.
#include "ph_rtgi.hlsl"

[[vk::binding(20, PH_RT_SET)]] RWStructuredBuffer<float4> pt_accum;

[numthreads(8, 8, 1)]
void pathtrace(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= f.full_size.x || tid.y >= f.full_size.y) return;
    uint i = tid.y * f.full_size.x + tid.x;
    uint seed = ph_hash(i * 7919u + f.frame * 104729u);
    // Jitter inside the pixel so the sum also anti-aliases.
    float2 jit = float2(ph_rand(seed), ph_rand(seed)) - 0.5;
    float2 uv = (float2(tid.xy) + 0.5 + jit) / float2(f.full_size);
    float4 c = mul(f.inv_view_proj, float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.5, 1.0));
    PhRay r;
    r.o = f.cam_pos.xyz;
    r.tmin = 0.0;
    r.d = normalize(c.xyz / c.w - f.cam_pos.xyz);
    r.tmax = 1e30;
    float3 thr = 1.0;
    float3 L = 0.0;
    float eps = f.sun_color.w * 1e-3;
    uint bounces = max(pc.step, 1u);
    for (uint b = 0u; b <= bounces; b++) {
        PhHit h;
        if (!ph_trace_closest(r, 0xffu, h)) {
            L += thr * sky(r.d);
            break;
        }
        float3 p = r.o + r.d * h.t;
        float3 n = ph_hit_normal(h);
        bool back = dot(n, r.d) > 0.0;
        if (back) n = -n;
        float3 a = albedo_of(h);
        // A glowing surface's own light (front faces, as GI's rays take it).
        if (!back) L += thr * ph_material_emission(material_of(h));
        // Next-event estimation toward a point on the sun's disc.
        float3 ld = ph_cone_dir(f.sun_dir.xyz, cos(f.sun_dir.w), float2(ph_rand(seed), ph_rand(seed)));
        float ndl = dot(n, ld);
        if (ndl > 0.0) {
            PhRay s;
            s.o = p + n * eps;
            s.tmin = 0.0;
            s.d = ld;
            s.tmax = 1e30;
            if (!ph_trace_any(s, 0xffu)) L += thr * a * f.sun_color.rgb * ndl;
        }
        if (b == bounces) break;
        thr *= a;
        if (b >= 2u) {
            float q = max(thr.r, max(thr.g, thr.b));
            if (q <= 0.0 || ph_rand(seed) > q) break;   // a black path ends (and q never divides by 0)
            thr /= q;
        }
        r.o = p + n * eps;
        r.d = ph_cosine_dir(n, float2(ph_rand(seed), ph_rand(seed)));
        r.tmax = 1e30;
    }
    float4 prev = pc.src != 0u ? 0.0 : pt_accum[i];
    pt_accum[i] = prev + float4(L, 1.0);
}
