// Perihelion ray tracing core: ray-traced diffuse GI (one bounce) and its denoiser.
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Entry points (compile each with -e main --source-entrypoint NAME):
//   prepare   full-res depth (and optional normals) -> effect-res position and guide (the
//             effect size is the full size over a whole factor: 2 half res, 4 quarter res)
//   trace     half-res, one thread per ray (dispatch ph_rtgi ray grid, see ray_pixel): cosine rays, sun + sky at the hit, sky on a miss -> radiance
//   temporal  reproject last frame's history through last frame's view-projection, blend
//   atrous    one edge-aware a-trous iteration, 3x3 taps (run with step 1, 2, 4)
//   ao        RT ambient occlusion in place of trace (same temporal and a-trous after it)
//   reflect_pass  RT reflections in place of trace (gloss_in, binding 21)
//
// Everything is in storage buffers so the passes slot into any renderer (a Vulkan backend
// copies its depth in, or a later variant binds its images directly). The radiance is the
// mean incoming radiance over the cosine lobe, so the composite adds
// albedo * radiance * strength to the lit colour (effects::FrameParams documents the block).
//
// Bandwidth is what the denoiser costs, so its inputs are packed: one float4 guide per pixel
// (normal, linear depth) and radiance as four halves (rgb, sample count).
#ifndef PH_RTGI_HLSL
#define PH_RTGI_HLSL
#include "ph_rt.hlsli"
#include "ph_rt_sampling.hlsli"
#include "ph_ddgi.h"

struct Frame {
    row_major float4x4 view_proj;       // world -> clip (column vectors)
    row_major float4x4 inv_view_proj;   // clip -> world
    row_major float4x4 prev_view_proj;  // world -> previous clip
    float4 cam_pos;
    float4 sun_dir;           // toward the sun, w = angular radius
    float4 sun_color;         // w = scene scale (ray offset = w * 1e-3)
    float4 sky_color;         // w = longest GI ray (0 = unbounded)
    uint2 full_size;
    uint2 size;
    uint frame;
    uint rays_x4;             // 4 = a ray per pixel, 2 = half the pixels, 1 = a quarter
    uint reversed_z;
    uint flags;               // 1: normals given (normal_in), else from depth
};
[[vk::binding(5, PH_RT_SET)]] cbuffer F { Frame f; };

struct Push { uint step; uint parity; uint src; uint dst; };
[[vk::push_constant]] ConstantBuffer<Push> pc;

// Inputs.
[[vk::binding(6, PH_RT_SET)]] RWStructuredBuffer<float> depth_in;        // full res, device depth
[[vk::binding(7, PH_RT_SET)]] RWStructuredBuffer<float4> normal_in;      // full res world normal (flags & 1)
[[vk::binding(8, PH_RT_SET)]] StructuredBuffer<uint2> albedo_table;      // by instance user value: material word (ph_ddgi.h), gloss bits
// Half-res working set.
[[vk::binding(9, PH_RT_SET)]] RWStructuredBuffer<float4> gpos;           // world xyz, w = linear depth (<0 sky)
[[vk::binding(10, PH_RT_SET)]] RWStructuredBuffer<float4> guide0;        // normal xyz, w = linear depth (<0 sky);
[[vk::binding(11, PH_RT_SET)]] RWStructuredBuffer<float4> guide1;        //   ping-ponged by pc.parity
[[vk::binding(12, PH_RT_SET)]] RWStructuredBuffer<uint2> radiance;       // half4: rgb, w = 1 sampled this frame
[[vk::binding(13, PH_RT_SET)]] RWStructuredBuffer<uint2> hist0;          // half4: rgb, w = sample count
[[vk::binding(14, PH_RT_SET)]] RWStructuredBuffer<uint2> hist1;
[[vk::binding(15, PH_RT_SET)]] RWStructuredBuffer<uint2> filt0;          // a-trous ping-pong; the last
[[vk::binding(16, PH_RT_SET)]] RWStructuredBuffer<uint2> filt1;          // iteration's is the GI
// DDGI probes (ph_ddgi.h's section, in float4s): world space here, so the header's rows are
// the identity with the camera, then the grid corner and spacing (PH_DDGI_SPACING).
[[vk::binding(22, PH_RT_SET)]] RWStructuredBuffer<float4> ddgi;
#ifndef PH_DDGI_SPACING
#define PH_DDGI_SPACING 2.0
#endif

uint2 pack_h4(float4 v) { return uint2(f32tof16(v.x) | (f32tof16(v.y) << 16), f32tof16(v.z) | (f32tof16(v.w) << 16)); }
float4 unpack_h4(uint2 u) { return float4(f16tof32(u.x), f16tof32(u.x >> 16), f16tof32(u.y), f16tof32(u.y >> 16)); }
// A probe's float4s, and its depth harmonics (distance, squared) unpacked from the fifth.
static const uint DDGI_F4 = PH_DDGI_PROBE_BYTES / 16u;
void ddgi_depth(float4 v, out float4 m1, out float4 m2) {
    uint4 u = asuint(v);
    m1 = float4(f16tof32(u.x), f16tof32(u.y), f16tof32(u.z), f16tof32(u.w));
    m2 = float4(f16tof32(u.x >> 16), f16tof32(u.y >> 16), f16tof32(u.z >> 16), f16tof32(u.w >> 16));
}

float4 guide_get(uint p, uint i) { return p == 0u ? guide0[i] : guide1[i]; }
void guide_set(uint p, uint i, float4 v) { if (p == 0u) guide0[i] = v; else guide1[i] = v; }
float4 hist_get(uint p, uint i) { return unpack_h4(p == 0u ? hist0[i] : hist1[i]); }
void hist_set(uint p, uint i, float4 v) { if (p == 0u) hist0[i] = pack_h4(v); else hist1[i] = pack_h4(v); }
float4 filt_get(uint p, uint i) { return unpack_h4(p == 0u ? filt0[i] : filt1[i]); }
void filt_set(uint p, uint i, float4 v) { if (p == 0u) filt0[i] = pack_h4(v); else filt1[i] = pack_h4(v); }

float3 world_at(uint2 p, float z) {
    float2 uv = (float2(p) + 0.5) / float2(f.full_size);
    float4 c = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
    float4 w = mul(f.inv_view_proj, c);
    return w.xyz / w.w;
}

bool is_sky(float z) {
    return f.reversed_z != 0u ? z <= 0.0 : z >= 1.0;
}

[numthreads(8, 8, 1)]
void prepare(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= f.size.x || tid.y >= f.size.y) return;
    uint2 fp = min(tid.xy * (f.full_size / f.size), f.full_size - 1u);
    uint fi = fp.y * f.full_size.x + fp.x;
    uint i = tid.y * f.size.x + tid.x;
    float z = depth_in[fi];
    if (is_sky(z)) {
        gpos[i] = float4(0.0, 0.0, 0.0, -1.0);
        guide_set(pc.parity, i, float4(0.0, 0.0, 0.0, -1.0));
        return;
    }
    float3 w = world_at(fp, z);
    float3 n;
    if ((f.flags & 1u) != 0u) {
        n = normalize(normal_in[fi].xyz);
    } else {
        // From depth: the smaller-difference neighbour on each axis (keeps edges clean).
        uint2 px = uint2(min(fp.x + 1u, f.full_size.x - 1u), fp.y);
        uint2 mx = uint2(fp.x > 0u ? fp.x - 1u : 0u, fp.y);
        uint2 py = uint2(fp.x, min(fp.y + 1u, f.full_size.y - 1u));
        uint2 my = uint2(fp.x, fp.y > 0u ? fp.y - 1u : 0u);
        float3 wpx = world_at(px, depth_in[px.y * f.full_size.x + px.x]);
        float3 wmx = world_at(mx, depth_in[mx.y * f.full_size.x + mx.x]);
        float3 wpy = world_at(py, depth_in[py.y * f.full_size.x + py.x]);
        float3 wmy = world_at(my, depth_in[my.y * f.full_size.x + my.x]);
        float3 dx = dot(wpx - w, wpx - w) < dot(w - wmx, w - wmx) ? wpx - w : w - wmx;
        float3 dy = dot(wpy - w, wpy - w) < dot(w - wmy, w - wmy) ? wpy - w : w - wmy;
        n = normalize(cross(dy, dx));
        if (dot(n, f.cam_pos.xyz - w) < 0.0) n = -n;
    }
    float lin = mul(f.view_proj, float4(w, 1.0)).w;
    gpos[i] = float4(w, lin);
    guide_set(pc.parity, i, float4(n, lin));
}

float3 sky(float3 d) {
    float up = saturate(d.y * 0.5 + 0.5);
    return f.sky_color.rgb * lerp(0.35, 1.0, up);
}

// The hit's material word (ph_ddgi.h's format, shared with the Metal kernel; 0 unknown).
uint material_of(PhHit h) {
    uint n, stride;
    albedo_table.GetDimensions(n, stride);
    return n > 0u ? albedo_table[min(h.user, n - 1u)].x : 0u;
}
float3 albedo_of(PhHit h) { return ph_material_albedo(material_of(h), float3(0.5, 0.5, 0.5)); }

// The ray budget. trace and ao run one thread per ray, not per pixel, so all of a SIMD
// group's threads trace (no idle lanes for skipped pixels): the dispatch covers ray_grid(),
// ray_pixel maps a thread to the pixel it samples this frame, and sampled_now says whether a
// pixel was one of them. rays_x4 4: every pixel; 2: one of each horizontal pair,
// alternating by row and frame; 1: one of each 2x2 block, cycling over four frames.
uint2 ray_pixel(uint2 t) {
    if (f.rays_x4 >= 4u) return t;
    if (f.rays_x4 >= 2u) return uint2(t.x * 2u + ((t.y + f.frame) & 1u), t.y);
    uint o = f.frame & 3u;
    return t * 2u + uint2(o & 1u, o >> 1);
}

bool sampled_now(uint2 p) {
    if (f.rays_x4 >= 4u) return true;
    if (f.rays_x4 >= 2u) return (p.x & 1u) == ((p.y + f.frame) & 1u);
    uint o = f.frame & 3u;
    return all((p & 1u) == uint2(o & 1u, o >> 1));
}

// The grid's first cell round the camera.
int3 ddgi_corner() {
    float3 c = floor(f.cam_pos.xyz / PH_DDGI_SPACING);
    return int3(c) - int3(int(PH_DDGI_PX / 2u), int(PH_DDGI_PY / 2u), int(PH_DDGI_PZ / 2u));
}
// The probes' light on a surface at `p` facing `n` (mean radiance over its hemisphere);
// w: their weight (0: no settled probe near).
float4 ddgi_light(float3 p, float3 n) {
#ifdef PH_DDGI_OFF
    return (float4)0;  // A/B: the old ambient stand-in only
#endif
    uint np, stride;
    ddgi.GetDimensions(np, stride);
    if (np < PH_DDGI_HEADER_BYTES / 16u + PH_DDGI_PX * PH_DDGI_PY * PH_DDGI_PZ * DDGI_F4) return (float4)0;
    float s = PH_DDGI_SPACING;
    int3 c0 = ddgi_corner();
    float3 gp = (p + n * (0.2 * s)) / s - 0.5;
    float3 bc = floor(gp), fr = gp - bc;
    float3 sum = (float3)0;
    float sw = 0.0;
    [unroll] for (uint k = 0u; k < 8u; k++) {
        int3 o = int3(k & 1u, (k >> 1) & 1u, k >> 2);
        int3 c = int3(bc) + o;
        int3 rel = c - c0;
        if (any(rel < 0) || rel.x >= int(PH_DDGI_PX) || rel.y >= int(PH_DDGI_PY) || rel.z >= int(PH_DDGI_PZ)) continue;
        uint a = PH_DDGI_HEADER_BYTES / 16u + ph_ddgi_slot(c) * DDGI_F4;
        float4 e0 = ddgi[a], e1 = ddgi[a + 1u], e2 = ddgi[a + 2u], e3 = ddgi[a + 3u];
        if (e0.w != ph_ddgi_tag(c) || !(e2.w > 0.0) || e1.w > PH_DDGI_INSIDE) continue;
        float3 tri = lerp(1.0 - fr, fr, float3(o));
        float3 tp = (float3(c) + 0.5) * s - p + 1e-5;
        float3 pd = normalize(tp);
        // Hidden from the probe (a wall or floor in between): it lights the other side.
        float4 m1, m2;
        ddgi_depth(ddgi[a + 4u], m1, m2);
        float vis = ph_ddgi_visibility(m1, m2, -pd, length(tp) / s);
        float wt = ph_ddgi_weight(tri.x * tri.y * tri.z, pd, n, e2.w) * vis;
        float3 irr = ph_ddgi_irradiance(e0.rgb, e1.rgb, e2.rgb, e3.rgb, n);
        if (!all(isfinite(irr))) continue;
        sum += wt * max(irr, 0.0);
        sw += wt;
    }
    return sw > 1e-6 ? float4(sum / sw, saturate(sw * 4.0)) : (float4)0;
}
// The ambient a hit takes: the probes' light where they have it, else the old stand-in (half
// the sky over its normal).
float3 ddgi_ambient(float3 p, float3 n) {
    float4 a = ddgi_light(p, n);
    return lerp(sky(n) * 0.5, a.rgb, a.w);
}
// The light one ray from `o` along unit `d` brings back (a hit lit by the sun and the probes,
// else the sky); w is 1 for a back face.
float4 gi_ray_light(float3 o, float3 d, inout uint seed, out float ht) {
    float eps = f.sun_color.w * 1e-3;
    PhRay r;
    r.o = o;
    r.tmin = 0.0;
    r.d = d;
    r.tmax = f.sky_color.w > 0.0 ? f.sky_color.w : 1e30;
    PhHit h;
    ht = r.tmax;
    if (!ph_trace_closest(r, 0xffu, h)) return float4(sky(d), 0.0);
    ht = h.t;
    float3 hp = r.o + d * h.t;
    float3 hn = ph_hit_normal(h);
    bool back = dot(hn, d) > 0.0;
    if (back) hn = -hn;
    float ndl = dot(hn, f.sun_dir.xyz);
    float vis = 0.0;
    if (ndl > 0.0) {
        PhRay s;
        s.o = hp + hn * eps;
        s.tmin = 0.0;
        s.d = ph_cone_dir(f.sun_dir.xyz, cos(f.sun_dir.w), float2(ph_rand(seed), ph_rand(seed)));
        s.tmax = 1e30;
        vis = ph_trace_any(s, 0xffu) ? 0.0 : ndl;
    }
    // Plus the hit's own glow (front faces only), as on Metal.
    float3 emit = back ? (float3)0 : ph_material_emission(material_of(h));
    return float4(ph_gi_bounce(albedo_of(h), f.sun_color.rgb, vis, ddgi_ambient(hp, hn)) + emit, back ? 1.0 : 0.0);
}
// DDGI: one probe a group (one in PH_DDGI_STRIDE a frame), PH_DDGI_RAYS rays, the same
// update as the Metal kernel (ph_rt_ddgi_update). Dispatch PROBES / STRIDE groups.
groupshared float4 ddgi_acc[4][PH_DDGI_RAYS];
groupshared float2 ddgi_dacc[4][PH_DDGI_RAYS];
[numthreads(32, 1, 1)]
void ddgi_update(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID) {
    uint t = gt.x;
    uint j = gid.x * PH_DDGI_STRIDE + (f.frame % PH_DDGI_STRIDE);
    float s = PH_DDGI_SPACING;
    int3 c0 = ddgi_corner();
    if (gid.x == 0u && t == 0u) {
        ddgi[0] = float4(1, 0, 0, f.cam_pos.x);
        ddgi[1] = float4(0, 1, 0, f.cam_pos.y);
        ddgi[2] = float4(0, 0, 1, f.cam_pos.z);
        ddgi[3] = float4(float3(c0) * s, s);
        ddgi[4] = float4(float2(f.full_size), 0, 0);
    }
    bool live = j < PH_DDGI_PX * PH_DDGI_PY * PH_DDGI_PZ;
    int3 c = ph_ddgi_cell(live ? j : 0u, c0);
    uint a = PH_DDGI_HEADER_BYTES / 16u + j * DDGI_F4;
    float tag = ph_ddgi_tag(c);
    // The whole group returns together, before any barrier (the header is written above).
    if (live && ph_ddgi_rest(ddgi[a], ddgi[a + 2u], tag, gid.x, f.frame)) return;
    float3 d = ph_ddgi_dir(t, ph_hash(f.frame * 7919u + j));
    uint seed = ph_hash(j * 131u + t * 7u + f.frame * 6271u);
    float ht = 0.0;
    float4 L = live ? gi_ray_light((float3(c) + 0.5) * s, d, seed, ht) : (float4)0;
    // How far it went, in spacings, for the depth harmonics: at most 32 (a miss counts as far;
    // the test only ever asks about surfaces within two spacings, and squares stay in a half).
    float rd = min(ht / s, 32.0);
    [unroll] for (uint e = 0u; e < 4u; e++) {
        ddgi_acc[e][t] = float4(ph_ddgi_project(L.rgb, d, e), e == 0u ? L.w : 0.0);
        ddgi_dacc[e][t] = ph_ddgi_depth_project(rd, d, e);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint m = PH_DDGI_RAYS / 2u; m > 0u; m >>= 1) {
        if (t < m) {
            for (uint e2 = 0u; e2 < 4u; e2++) {
                ddgi_acc[e2][t] += ddgi_acc[e2][t + m];
                ddgi_dacc[e2][t] += ddgi_dacc[e2][t + m];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (t != 0u || !live) return;
    bool same = ddgi[a].w == tag && ddgi[a + 2u].w > 0.0;
    float n = same ? min(ddgi[a + 2u].w + 1.0, 32.0) : 1.0;
    float k = 1.0 / n;
    float back = ddgi_acc[0][0].w / float(PH_DDGI_RAYS);
    ddgi[a] = float4(same ? lerp(ddgi[a].rgb, ddgi_acc[0][0].rgb, k) : ddgi_acc[0][0].rgb, tag);
    ddgi[a + 1u] = float4(same ? lerp(ddgi[a + 1u].rgb, ddgi_acc[1][0].rgb, k) : ddgi_acc[1][0].rgb,
                          same ? lerp(ddgi[a + 1u].w, back, k) : back);
    ddgi[a + 2u] = float4(same ? lerp(ddgi[a + 2u].rgb, ddgi_acc[2][0].rgb, k) : ddgi_acc[2][0].rgb, n);
    ddgi[a + 3u] = float4(same ? lerp(ddgi[a + 3u].rgb, ddgi_acc[3][0].rgb, k) : ddgi_acc[3][0].rgb, 0.0);
    // The depth harmonics, as halves (ph_ddgi.h).
    float4 o1, o2;
    ddgi_depth(ddgi[a + 4u], o1, o2);
    uint4 nd;
    [unroll] for (uint e3 = 0u; e3 < 4u; e3++) {
        float2 m = clamp(same ? lerp(float2(o1[e3], o2[e3]), ddgi_dacc[e3][0], k) : ddgi_dacc[e3][0], -65000.0, 65000.0);
        nd[e3] = f32tof16(m.x) | (f32tof16(m.y) << 16);
    }
    ddgi[a + 4u] = asfloat(nd);
}

[numthreads(8, 8, 1)]
void trace(uint3 tid : SV_DispatchThreadID) {
    uint2 p = ray_pixel(tid.xy);
    if (p.x >= f.size.x || p.y >= f.size.y) return;
    uint i = p.y * f.size.x + p.x;
    float4 g = gpos[i];
    if (g.w < 0.0) return;
    float3 n = guide_get(pc.parity, i).xyz;
    uint seed = ph_hash(i * 9781u + f.frame * 6271u);
    float2 u = float2(ph_ign(float2(p), f.frame), ph_rand(seed));
    float3 d = ph_cosine_dir(n, u);
    float eps = f.sun_color.w * 1e-3;
    // A hit takes the sun and the probes' light round it (further bounces; half the sky over
    // its normal where there are none); past the ray's reach (sky_color.w) counts as open sky.
    float ht;
    float3 L = gi_ray_light(g.xyz + n * eps, d, seed, ht).rgb;
    radiance[i] = pack_h4(float4(L, 1.0));
}

[numthreads(8, 8, 1)]
void temporal(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= f.size.x || tid.y >= f.size.y) return;
    uint i = tid.y * f.size.x + tid.x;
    uint cur = pc.parity;
    uint prv = cur ^ 1u;
    float4 g = gpos[i];
    if (g.w < 0.0) {
        hist_set(cur, i, 0.0);
        return;
    }
    // Pixels not traced this frame (ray budget) left radiance stale: count no new sample.
    float4 c = sampled_now(tid.xy) ? unpack_h4(radiance[i]) : 0.0;
    // Reuse (flags & 2): a pixel not traced this frame takes the ray its block-mate traced,
    // at half weight, when the two are the same surface. Twice the samples per frame for
    // the same rays; costs a few loads.
    if (c.w == 0.0 && (f.flags & 2u) != 0u && f.rays_x4 < 4u) {
        uint2 q = f.rays_x4 >= 2u ? uint2((tid.x & ~1u) | ((tid.y + f.frame) & 1u), tid.y)
                                  : (tid.xy & ~1u) + uint2(f.frame & 1u, (f.frame >> 1) & 1u);
        if (all(q < f.size)) {
            uint j = q.y * f.size.x + q.x;
            float4 gq = guide_get(cur, j);
            float4 gi = guide_get(cur, i);
            if (gq.w >= 0.0 && abs(gq.w - gi.w) < 0.05 * gi.w && dot(gq.xyz, gi.xyz) > 0.9) {
                c = float4(unpack_h4(radiance[j]).rgb, 0.5);
            }
        }
    }
    float4 hist = 0.0;
    float4 pc4 = mul(f.prev_view_proj, float4(g.xyz, 1.0));
    if (pc4.w > 0.0) {
        float2 uv = float2(pc4.x / pc4.w * 0.5 + 0.5, 0.5 - pc4.y / pc4.w * 0.5);
        int2 pp = int2(floor(uv * float2(f.size)));
        if (all(pp >= 0) && all(pp < int2(f.size))) {
            uint j = uint(pp.y) * f.size.x + uint(pp.x);
            float4 pg = guide_get(prv, j);
            float3 n = guide_get(cur, i).xyz;
            // Same surface: last frame's depth there matches this point's depth then, and the
            // normals agree.
            if (pg.w >= 0.0 && abs(pg.w - pc4.w) < 0.03 * pc4.w && dot(pg.xyz, n) > 0.8) {
                hist = hist_get(prv, j);
            }
        }
    }
    float count = min(hist.w + c.w, 32.0);
    float3 rgb = c.w > 0.0 ? lerp(hist.rgb, c.rgb, 1.0 / max(count, 1.0)) : hist.rgb;
    hist_set(cur, i, float4(rgb, count));
}

float luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

[numthreads(8, 8, 1)]
void atrous(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= f.size.x || tid.y >= f.size.y) return;
    uint i = tid.y * f.size.x + tid.x;
    float4 g = guide_get(pc.parity, i);
    if (g.w < 0.0) {
        filt_set(pc.dst, i, 0.0);
        return;
    }
    // src 2 = the temporal history, else a ping-pong buffer.
    float4 c0 = pc.src == 2u ? hist_get(pc.parity, i) : filt_get(pc.src, i);
    float l0 = luma(c0.rgb);
    // Fewer samples behind a pixel = trust its neighbours more.
    float inv_l = rsqrt(max(c0.w, 1.0)) * 4.0 * (l0 + 0.05);
    float inv_l_rcp = 1.0 / inv_l;
    float inv_z = 1.0 / (0.02 * g.w * float(pc.step));
    float3 sum = 0.0;
    float wsum = 0.0;
    float cnt = 0.0;
    [unroll] for (int y = -1; y <= 1; y++) {
        [unroll] for (int x = -1; x <= 1; x++) {
            int2 q = clamp(int2(tid.xy) + int2(x, y) * int(pc.step), int2(0, 0), int2(f.size) - 1);
            uint j = uint(q.y) * f.size.x + uint(q.x);
            float4 gq = guide_get(pc.parity, j);
            float4 cq = pc.src == 2u ? hist_get(pc.parity, j) : filt_get(pc.src, j);
            // B3-like 1/4 1/2 1/4 kernel; normal power 16 by squaring; depth and luminance
            // stops as one exponential.
            float w = (x == 0 ? 0.5 : 0.25) * (y == 0 ? 0.5 : 0.25);
            float nd = saturate(dot(g.xyz, gq.xyz));
            nd *= nd; nd *= nd; nd *= nd; nd *= nd;
            w *= nd * exp2(-abs(gq.w - g.w) * inv_z - abs(luma(cq.rgb) - l0) * inv_l_rcp);
            w = (gq.w < 0.0 || cq.w <= 0.0) ? 0.0 : w;
            sum += cq.rgb * w;
            wsum += w;
            cnt = max(cnt, cq.w);
        }
    }
    filt_set(pc.dst, i, wsum > 0.0 ? float4(sum / wsum, max(c0.w, cnt)) : c0);
}

// RT ambient occlusion through the same buffers and denoiser: one cosine any-hit ray of
// length sky_color.w (the AO radius) per sampled pixel, written as (visibility, 1).
[numthreads(8, 8, 1)]
void ao(uint3 tid : SV_DispatchThreadID) {
    uint2 p = ray_pixel(tid.xy);
    if (p.x >= f.size.x || p.y >= f.size.y) return;
    uint i = p.y * f.size.x + p.x;
    float4 g = gpos[i];
    if (g.w < 0.0) return;
    float3 n = guide_get(pc.parity, i).xyz;
    uint seed = ph_hash(i * 9781u + f.frame * 6271u);
    float3 d = ph_cosine_dir(n, float2(ph_ign(float2(p), f.frame), ph_rand(seed)));
    PhRay r;
    r.o = g.xyz + n * (f.sun_color.w * 1e-3);
    r.tmin = 0.0;
    r.d = d;
    r.tmax = f.sky_color.w > 0.0 ? f.sky_color.w : 1.0;
    float v = ph_trace_any(r, 0xffu) ? 0.0 : 1.0;
    radiance[i] = pack_h4(float4(v, v, v, 1.0));
}

// RT reflections through the same buffers and denoiser: per sampled pixel with gloss > 0
// (gloss_in, full res, 0 rough to 1 mirror; the game's material mapping fills it), one ray
// along the view reflection jittered in a cone that widens with roughness, its hit lit like a
// GI hit, a miss taking the sky. Writes the reflected radiance (zero where gloss is 0); the
// composite blends it in by gloss and Fresnel. The temporal pass reprojects by surface, which
// suits glossy reflections; mirror-like ones lag a little under camera motion (planned: a
// reflection-depth reprojection).
[[vk::binding(21, PH_RT_SET)]] RWStructuredBuffer<float> gloss_in;

[numthreads(8, 8, 1)]
void reflect_pass(uint3 tid : SV_DispatchThreadID) {
    uint2 p = ray_pixel(tid.xy);
    if (p.x >= f.size.x || p.y >= f.size.y) return;
    uint i = p.y * f.size.x + p.x;
    float4 g = gpos[i];
    if (g.w < 0.0) return;
    uint2 fp = min(p * (f.full_size / f.size), f.full_size - 1u);
    float gl = saturate(gloss_in[fp.y * f.full_size.x + fp.x]);
    if (gl <= 0.0) {
        radiance[i] = pack_h4(float4(0.0, 0.0, 0.0, 1.0));
        return;
    }
    float3 n = guide_get(pc.parity, i).xyz;
    float3 v = normalize(g.xyz - f.cam_pos.xyz);
    float3 rd = reflect(v, n);
    uint seed = ph_hash(i * 9781u + f.frame * 6271u);
    float rough = 1.0 - gl;
    float2 u = float2(ph_ign(float2(p), f.frame), ph_rand(seed));
    rd = ph_cone_dir(rd, cos(rough * rough * 1.2), u);
    if (dot(rd, n) <= 0.0) rd = reflect(rd, n);
    float eps = f.sun_color.w * 1e-3;
    PhRay r;
    r.o = g.xyz + n * eps;
    r.tmin = 0.0;
    r.d = rd;
    r.tmax = 1e30;
    PhHit h;
    float3 L;
    if (ph_trace_closest(r, 0xffu, h)) {
        float3 hp = r.o + rd * h.t;
        float3 hn = ph_hit_normal(h);
        bool back = dot(hn, rd) > 0.0;   // as GI's rays: a back face doesn't glow
        if (back) hn = -hn;
        float ndl = dot(hn, f.sun_dir.xyz);
        float vis = 0.0;
        if (ndl > 0.0) {
            PhRay s;
            s.o = hp + hn * eps;
            s.tmin = 0.0;
            s.d = f.sun_dir.xyz;
            s.tmax = 1e30;
            vis = ph_trace_any(s, 0xffu) ? 0.0 : ndl;
        }
        L = albedo_of(h) * (f.sun_color.rgb * vis + sky(hn) * 0.5) + (back ? (float3)0 : ph_material_emission(material_of(h)));
    } else {
        L = sky(rd);
    }
    radiance[i] = pack_h4(float4(L, 1.0));
}
#endif
