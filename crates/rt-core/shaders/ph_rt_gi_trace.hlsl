// Perihelion ray tracing core: the GI rays of a renderer's quarter-resolution GI (one ray a
// traced grid pixel), its ambient visibility and sun term, and its glossy reflections, into the
// exchange the renderer's light shaders read. The HLSL twin of the runtime's Metal `ph_rt_gi`
// kernel (rsx/rt/metal.rs) in ray space, for native Vulkan with ray query (PH_RT_RQ): same
// constants, same exchange layout, same maths.
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Set 0: the structure (binding 0, ph_rt_rq.hlsli); 5 the GI passes' positions (xyz in ray
// space, w the view depth, < 0 for none); 6 their guide (view-space normal in xyz); 7 the
// radiance they denoise (half4 a pixel); 8 the exchange (its sun direction at byte 16, the
// sections at the constants' offsets from there); 9 and 10 the traced mesh's indices and
// positions (three floats a vertex), which the hit's normal is taken from. In world mode (the
// constants' pad word nonzero) the structure is an instance level: 11 its hit table (per
// instance the word its geometries' records start at, then the records: first index, first
// vertex, model slot, material) and 12 the capture's transform region (the world-to-ray rows,
// then a model matrix a slot as four float3 columns); indices are local to a draw's vertices.
// 13 and 14 are the arena's indices and world-space vertices (kept scenery not captured this
// frame; a hit record's first index has the top bit set for one).
#define PH_RT_SET 0
#include "ph_rt.hlsli"
#include "ph_ddgi.h"

// GiP as five uint4s (the runtime's GiParams, 80 bytes): size.xy, frame, rays_x4 | f, cx, cy,
// tmax | sun.xyz, pad | xoff, sky, coff, voff | ao_r, poff, pspace, roff.
struct PhGiPush { uint4 a; uint4 b; uint4 c; uint4 d; uint4 e; };
[[vk::push_constant]] ConstantBuffer<PhGiPush> ph_gi;

[[vk::binding(5, PH_RT_SET)]] StructuredBuffer<float4> ph_gi_pos;
[[vk::binding(6, PH_RT_SET)]] StructuredBuffer<float4> ph_gi_guide;
[[vk::binding(7, PH_RT_SET)]] RWStructuredBuffer<uint2> ph_gi_radiance;
[[vk::binding(8, PH_RT_SET)]] RWByteAddressBuffer ph_gi_ex;
[[vk::binding(9, PH_RT_SET)]] ByteAddressBuffer ph_gi_idx;
[[vk::binding(10, PH_RT_SET)]] ByteAddressBuffer ph_gi_verts;
[[vk::binding(11, PH_RT_SET)]] ByteAddressBuffer ph_gi_hits;
[[vk::binding(12, PH_RT_SET)]] ByteAddressBuffer ph_gi_mats;
// World mode's arena (13 its indices, 14 its world-space vertices): kept scenery whose draws
// skipped their capture; a hit record whose first index has the top bit set reads its
// triangle there (the Metal kernel's averts and aidx).
[[vk::binding(13, PH_RT_SET)]] ByteAddressBuffer ph_gi_aidx;
[[vk::binding(14, PH_RT_SET)]] ByteAddressBuffer ph_gi_averts;

// The exchange's sun direction sits at byte 16; the constants' offsets count from there.
#define PH_GI_SUN 16u

struct PhGiP {
    uint2 size; uint frame; uint rays_x4;
    float f; float cx; float cy; float tmax;
    float3 sun; uint world;
    uint coff; uint voff; float sky; float ao_r; uint roff; uint poff; float pspace;
};

PhGiP ph_gi_params() {
    PhGiP p;
    p.size = ph_gi.a.xy; p.frame = ph_gi.a.z; p.rays_x4 = ph_gi.a.w;
    p.f = asfloat(ph_gi.b.x); p.cx = asfloat(ph_gi.b.y); p.cy = asfloat(ph_gi.b.z); p.tmax = asfloat(ph_gi.b.w);
    p.sun = asfloat(ph_gi.c.xyz); p.world = ph_gi.c.w;
    p.sky = asfloat(ph_gi.d.y); p.coff = ph_gi.d.z; p.voff = ph_gi.d.w;
    p.ao_r = asfloat(ph_gi.e.x); p.poff = ph_gi.e.y; p.pspace = asfloat(ph_gi.e.z); p.roff = ph_gi.e.w;
    return p;
}

uint gi_hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
float3 v2r(float3 v, PhGiP p) { return float3(p.f * v.x + p.cx * v.z, -p.f * v.y + p.cy * v.z, v.z); }
float3 r2v(float3 r, PhGiP p) { return float3((r.x - p.cx * r.z) / p.f, -(r.y - p.cy * r.z) / p.f, r.z); }
float3 n2v(float3 n, PhGiP p) { return normalize(float3(p.f * n.x, -p.f * n.y, p.cx * n.x + p.cy * n.y + n.z)); }
// Half floats by hand (f32tof16 compiles to 16-bit types, which need device features): round to
// nearest, small values flushed to zero, too large to infinity.
uint gi_f2h(float f) {
    uint x = asuint(f);
    uint s = (x >> 16) & 0x8000u;
    int e = int((x >> 23) & 0xffu) - 112;
    if ((x & 0x7fffffffu) > 0x7f800000u) return s | 0x7e00u;
    if (e <= 0) return s;
    if (e >= 31) return s | 0x7c00u;
    return min(s | (uint(e) << 10) | (((x & 0x7fffffu) + 0x1000u) >> 13), s | 0x7c00u);
}
float gi_h2f(uint h) {
    uint s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0u) return asfloat(s);
    if (e == 31u) return asfloat(s | 0x7f800000u | (m << 13));
    return asfloat(s | ((e + 112u) << 23) | (m << 13));
}
uint2 pack_half4(float4 v) {
    return uint2(gi_f2h(v.x) | (gi_f2h(v.y) << 16), gi_f2h(v.z) | (gi_f2h(v.w) << 16));
}
float4 unpack_half4(uint2 w) {
    return float4(gi_h2f(w.x & 0xffffu), gi_h2f(w.x >> 16), gi_h2f(w.y & 0xffffu), gi_h2f(w.y >> 16));
}
float3 gi_vert(uint i) { return asfloat(ph_gi_verts.Load3(i * 12u)); }

// The nearest hit along r: its distance, triangle, instance and geometry, or t < 0 for none.
struct PhGiHit { uint prim; uint inst; uint geom; };
float gi_closest(PhRay r, out PhGiHit hit) {
    hit.prim = 0u; hit.inst = 0u; hit.geom = 0u;
#if defined(PH_RT_RQ)
    // Straight from the query: the native tracer has one instance and none of the core's
    // per-triangle buffers that ph_trace_closest reads.
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(ph_rt_accel, 0, 0xffu, ph_rt_desc(r));
    q.Proceed();
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return -1.0;
    hit.prim = q.CommittedPrimitiveIndex();
    hit.inst = q.CommittedInstanceIndex();
    hit.geom = q.CommittedGeometryIndex();
    return q.CommittedRayT();
#else
    PhHit h;
    if (!ph_trace_closest(r, 0xffu, h)) return -1.0;
    hit.prim = h.prim;
    return h.t;
#endif
}

// The light a GI ray takes from its hit (triangle `prim`) at `hp` (ray space), arriving along
// view direction `dv`: one bounce of sunlight off the hit's albedo plus `fill`. w is 1 for a
// back face. As the Metal kernel's `gi_hit_light` in ray space (no material word: the scene
// colour's hue under the hit where the exchange has it, else grey).
// A world-space point through the frame's world-to-ray rows.
float3 gi_world_to_ray(float3 v) {
    float4 r0 = asfloat(ph_gi_mats.Load4(0u)), r1 = asfloat(ph_gi_mats.Load4(16u)), r2 = asfloat(ph_gi_mats.Load4(32u));
    return float3(dot(r0.xyz, v) + r0.w, dot(r1.xyz, v) + r1.w, dot(r2.xyz, v) + r2.w);
}
// World mode: vertex `li` of a draw from `first`, through model slot `s` and the world-to-ray
// rows into ray space.
float3 gi_world_vert(uint first, uint li, uint s) {
    float3 v = gi_vert(first + li);
    if (s != 0xffffffffu) {
        float3x4 m = float3x4(asfloat(ph_gi_mats.Load4(48u + s * 48u)), asfloat(ph_gi_mats.Load4(64u + s * 48u)),
                              asfloat(ph_gi_mats.Load4(80u + s * 48u)));
        // Four float3 columns packed in three float4s: c0 = m[0].xyz, c1 = (m[0].w, m[1].xy),
        // c2 = (m[1].zw, m[2].x), c3 = m[2].yzw.
        float3 c0 = m[0].xyz, c1 = float3(m[0].w, m[1].xy), c2 = float3(m[1].zw, m[2].x), c3 = m[2].yzw;
        v = c0 * v.x + c1 * v.y + c2 * v.z + c3;
    }
    return gi_world_to_ray(v);
}
// World mode: arena vertex `i` (already in world space) into ray space.
float3 gi_arena_vert(uint i) { return gi_world_to_ray(asfloat(ph_gi_averts.Load3(i * 12u))); }

// The DDGI probes' light on a world surface at `wp` facing `wn` (mean radiance over its
// hemisphere; w their weight, 0 with no settled probe near), as the Metal kernel's ddgi_light
// and rt-vk's: the eight probes round it, trilinear, wrap-shaded, settled ones more, and each
// by its visibility (ph_ddgi.h). `c0`: the grid's first cell this frame.
float4 gi_ddgi_light(PhGiP p, int3 c0, float3 wp, float3 wn) {
    float s = p.pspace;
    uint pr0 = PH_GI_SUN + p.poff + PH_DDGI_HEADER_BYTES;
    float3 gp = (wp + wn * (0.2 * s)) / s - 0.5;
    float3 bc = floor(gp), fr = gp - bc;
    float3 sum = float3(0, 0, 0);
    float sw = 0.0;
    for (uint k = 0u; k < 8u; k++) {
        int3 o = int3(int(k & 1u), int((k >> 1) & 1u), int(k >> 2));
        int3 c = int3(bc) + o;
        int3 rel = c - c0;
        if (any(rel < 0) || rel.x >= int(PH_DDGI_PX) || rel.y >= int(PH_DDGI_PY) || rel.z >= int(PH_DDGI_PZ)) continue;
        uint e = pr0 + ph_ddgi_slot(c) * PH_DDGI_PROBE_BYTES;
        float4 e0 = asfloat(ph_gi_ex.Load4(e)), e1 = asfloat(ph_gi_ex.Load4(e + 16u));
        float4 e2 = asfloat(ph_gi_ex.Load4(e + 32u)), e3 = asfloat(ph_gi_ex.Load4(e + 48u));
        if (e0.w != ph_ddgi_tag(c) || !(e2.w > 0.0) || e1.w > PH_DDGI_INSIDE) continue;
        float3 tri = lerp(1.0 - fr, fr, float3(o));
        float3 tp = (float3(c) + 0.5) * s - wp + 1e-5;
        float3 pd = normalize(tp);
        uint4 dh = ph_gi_ex.Load4(e + 64u);
        float4 m1, m2;
        for (uint q = 0u; q < 4u; q++) {
            float2 v = unpack_half4(uint2(dh[q], 0u)).xy;
            m1[q] = v.x;
            m2[q] = v.y;
        }
        float wt = ph_ddgi_weight(tri.x * tri.y * tri.z, pd, wn, e2.w) * ph_ddgi_visibility(m1, m2, -pd, length(tp) / s);
        float3 irr = ph_ddgi_irradiance(e0.rgb, e1.rgb, e2.rgb, e3.rgb, wn);
        if (!all(isfinite(irr))) continue;
        sum += wt * max(irr, 0.0);
        sw += wt;
    }
    return sw > 1e-6 ? float4(sum / sw, saturate(sw * 4.0)) : float4(0, 0, 0, 0);
}

float4 gi_hit_light(PhGiHit ht, float3 hp, float3 dv, PhGiP p, float3 sun, float3 sun_r, float3 fill) {
    float3 v0, v1, v2;
    uint mat = 0u;
    float3 probe = float3(0, 0, 0);
    if (p.world != 0u) {
        uint4 rec = ph_gi_hits.Load4((ph_gi_hits.Load(ht.inst * 4u) + ht.geom * 4u) * 4u);
        // A first index with the top bit is an arena mesh's (uncaptured this frame): its
        // world-space vertices and indices in the arena.
        uint ib = ((rec.x & 0x7fffffffu) + ht.prim * 3u) * 4u;
        if ((rec.x & 0x80000000u) != 0u) {
            uint3 ix = ph_gi_aidx.Load3(ib);
            v0 = gi_arena_vert(rec.y + ix.x);
            v1 = gi_arena_vert(rec.y + ix.y);
            v2 = gi_arena_vert(rec.y + ix.z);
        } else {
            uint3 ix = ph_gi_idx.Load3(ib);
            v0 = gi_world_vert(rec.y, ix.x, rec.z);
            v1 = gi_world_vert(rec.y, ix.y, rec.z);
            v2 = gi_world_vert(rec.y, ix.z, rec.z);
        }
        mat = rec.w;
        // The probes' light round the hit (world mode with probes), as the Metal kernel's: the
        // hit and its triangle back in world space through the inverse of this frame's rows
        // (ddgi_frame's), the normal turned against the ray.
        if (p.poff != 0u && p.pspace > 0.0) {
            float4 t0 = asfloat(ph_gi_mats.Load4(0u)), t1 = asfloat(ph_gi_mats.Load4(16u)), t2 = asfloat(ph_gi_mats.Load4(32u));
            float3 a0 = t0.xyz, a1 = t1.xyz, a2 = t2.xyz, tt = float3(t0.w, t1.w, t2.w);
            float3 x = cross(a1, a2), y = cross(a2, a0), z = cross(a0, a1);
            float det = dot(a0, x);
            x /= det; y /= det; z /= det;
            // Ray space to world: the columns x, y, z of the rows' inverse.
            float3 w0 = x * (v0 - tt).x + y * (v0 - tt).y + z * (v0 - tt).z;
            float3 w1 = x * (v1 - tt).x + y * (v1 - tt).y + z * (v1 - tt).z;
            float3 w2 = x * (v2 - tt).x + y * (v2 - tt).y + z * (v2 - tt).z;
            float3 hr = hp - tt, dr = v2r(dv, p);
            float3 wh = x * hr.x + y * hr.y + z * hr.z;
            float3 wd = x * dr.x + y * dr.y + z * dr.z;
            float3 wn = cross(w1 - w0, w2 - w0);
            if (dot(wn, wd) > 0.0) wn = -wn;
            float3 cam = -(x * tt.x + y * tt.y + z * tt.z);
            int3 c0 = int3(floor(cam / p.pspace)) - int3(int(PH_DDGI_PX / 2u), int(PH_DDGI_PY / 2u), int(PH_DDGI_PZ / 2u));
            float4 pl = gi_ddgi_light(p, c0, wh, normalize(wn));
            if (all(isfinite(pl)) && dot(wn, wn) > 0.0) probe = pl.rgb * pl.w;
        }
    } else {
        uint3 ix = ph_gi_idx.Load3(ht.prim * 12u);
        v0 = gi_vert(ix.x); v1 = gi_vert(ix.y); v2 = gi_vert(ix.z);
    }
    float3 hn = n2v(cross(v1 - v0, v2 - v0), p);
    bool back = dot(hn, dv) > 0.0;
    if (back) hn = -hn;
    float ndl = dot(hn, sun);
    float vis = 0.0;
    if (ndl > 0.0) {
        PhRay s;
        s.o = hp; s.d = sun_r; s.tmin = 0.02 + 0.004 * hp.z; s.tmax = 250.0;
        vis = ph_trace_any(s, 0xffu) ? 0.0 : ndl;
    }
    // The draw's material (world mode's hit record, ph_ddgi.h's word; a glowing one adds its
    // glow on front faces), else the scene colour's hue under the hit, else grey.
    float3 alb = ph_material_albedo(mat, float3(0.5, 0.5, 0.5)), emit = ph_material_emission(mat);
    if ((mat >> 24) == 0u && p.coff != 0u && hp.z > 0.0) {
        float2 sp = hp.xy / hp.z * 0.25;
        if (all(sp >= 0.0) && sp.x < float(p.size.x) && sp.y < float(p.size.y)) {
            uint j = uint(sp.y) * p.size.x + uint(sp.x);
            uint2 cw = ph_gi_ex.Load2(PH_GI_SUN + p.coff + j * 8u);
            float iz = asfloat(cw.y);
            if (iz > 0.0 && abs(1.0 / iz - hp.z) < 0.05 * hp.z + 0.05) {
                float3 c = float3(cw.x & 0xffu, (cw.x >> 8) & 0xffu, (cw.x >> 16) & 0xffu) / 255.0;
                alb = min(c, float3(0.9, 0.9, 0.9));
            }
        }
    }
    // ph_ddgi.h's shared bounce, its ambient the probes' light (further bounces, carried from
    // frame to frame) plus `fill` (0 for GI; reflections take a share of sky light).
    return float4(ph_gi_bounce(alb, float3(1.0, 0.95, 0.85), vis, fill + probe) + (back ? float3(0, 0, 0) : emit), back ? 1.0 : 0.0);
}

// DDGI probes (world mode, p.poff != 0; the Metal kernels' ph_rt_ddgi_frame and _update): the
// layout and maths are ph_ddgi.h's, the section at p.poff from the sun word. The frame's
// header: ray space to world (the inverse of the transform region's rows) with the camera, the
// grid's corner round the camera and the spacing, the target's centre.
[numthreads(1, 1, 1)]
void ddgi_frame() {
    PhGiP p = ph_gi_params();
    float4 t0 = asfloat(ph_gi_mats.Load4(0u)), t1 = asfloat(ph_gi_mats.Load4(16u)), t2 = asfloat(ph_gi_mats.Load4(32u));
    float3 a0 = t0.xyz, a1 = t1.xyz, a2 = t2.xyz, tt = float3(t0.w, t1.w, t2.w);
    float3 x = cross(a1, a2), y = cross(a2, a0), z = cross(a0, a1);
    float det = dot(a0, x);
    x /= det; y /= det; z /= det;
    float3 cam = -(x * tt.x + y * tt.y + z * tt.z);
    uint h = PH_GI_SUN + p.poff;
    ph_gi_ex.Store4(h, asuint(float4(x, cam.x)));
    ph_gi_ex.Store4(h + 16u, asuint(float4(y, cam.y)));
    ph_gi_ex.Store4(h + 32u, asuint(float4(z, cam.z)));
    float3 c0 = floor(cam / p.pspace) - float3(float(PH_DDGI_PX / 2u), float(PH_DDGI_PY / 2u), float(PH_DDGI_PZ / 2u));
    float3 all9 = x + y + z + cam;
    bool ok = !any(isnan(all9)) && !any(isinf(all9));
    ph_gi_ex.Store4(h + 48u, asuint(float4(c0 * p.pspace, ok ? p.pspace : 0.0)));
    ph_gi_ex.Store4(h + 64u, asuint(float4(2.0 * p.cx, 2.0 * p.cy, 0.0, 0.0)));
}

// One probe a workgroup (one in PH_DDGI_STRIDE a frame), one ray a thread (PH_DDGI_RAYS, 32):
// the light its rays bring (gi_hit_light, as the screen rays), projected and blended into its
// running mean.
groupshared float4 ddgi_acc[4][32];
groupshared float2 ddgi_dacc[4][32];

[numthreads(32, 1, 1)]
void ddgi_update(uint3 gid : SV_GroupID, uint t : SV_GroupIndex) {
    PhGiP p = ph_gi_params();
    uint hb = PH_GI_SUN + p.poff;
    float4 h3 = asfloat(ph_gi_ex.Load4(hb + 48u));
    float s = h3.w;
    uint j = gid.x * PH_DDGI_STRIDE + (p.frame % PH_DDGI_STRIDE);
    if (s <= 0.0 || j >= PH_DDGI_PX * PH_DDGI_PY * PH_DDGI_PZ) return;
    int3 c = ph_ddgi_cell(j, int3(round(h3.xyz / s)));
    uint pr = hb + PH_DDGI_HEADER_BYTES + j * PH_DDGI_PROBE_BYTES;
    float4 p0 = asfloat(ph_gi_ex.Load4(pr)), p2 = asfloat(ph_gi_ex.Load4(pr + 32u));
    float tag = ph_ddgi_tag(c);
    // The whole group returns together, before any barrier.
    if (ph_ddgi_rest(p0, p2, tag, gid.x, p.frame)) return;
    float3 pw = (float3(c) + 0.5) * s;
    float4 t0 = asfloat(ph_gi_mats.Load4(0u)), t1 = asfloat(ph_gi_mats.Load4(16u)), t2 = asfloat(ph_gi_mats.Load4(32u));
    float3 o = float3(dot(t0, float4(pw, 1.0)), dot(t1, float4(pw, 1.0)), dot(t2, float4(pw, 1.0)));
    float3 d = ph_ddgi_dir(t, gi_hash(p.frame * 7919u + j));
    // World to ray space: the ray's parameter stays in world units.
    float3 dr = float3(dot(t0.xyz, d), dot(t1.xyz, d), dot(t2.xyz, d));
    PhRay q;
    q.o = o; q.d = dr; q.tmin = 0.0; q.tmax = p.tmax;
    PhGiHit hit;
    float ht = gi_closest(q, hit);
    float3 sr = asfloat(ph_gi_ex.Load3(PH_GI_SUN));
    bool real_sun = dot(sr, sr) > 0.0;
    float3 sun = real_sun ? normalize(r2v(sr, p)) : p.sun;
    float3 sun_r = real_sun ? sr : v2r(sun, p);
    float4 L = float4(p.sky, p.sky, p.sky, 0.0);
    if (ht >= 0.0) L = gi_hit_light(hit, o + dr * ht, r2v(dr, p), p, sun, sun_r, float3(0, 0, 0));
    // How far it went, in spacings, for the depth harmonics: at most 32 (a miss counts as far;
    // the test only asks about surfaces within two spacings, and squares stay in a half).
    float rd = min((ht >= 0.0 ? ht : p.tmax) / s, 32.0);
    for (uint e = 0u; e < 4u; e++) {
        ddgi_acc[e][t] = float4(ph_ddgi_project(L.rgb, d, e), e == 0u ? L.w : 0.0);
        ddgi_dacc[e][t] = ph_ddgi_depth_project(rd, d, e);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint m = PH_DDGI_RAYS / 2u; m > 0u; m >>= 1) {
        if (t < m) {
            for (uint e = 0u; e < 4u; e++) {
                ddgi_acc[e][t] += ddgi_acc[e][t + m];
                ddgi_dacc[e][t] += ddgi_dacc[e][t + m];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (t != 0u) return;
    float4 p1 = asfloat(ph_gi_ex.Load4(pr + 16u)), p3 = asfloat(ph_gi_ex.Load4(pr + 48u));
    bool same = p0.w == tag && p2.w > 0.0;
    float n = same ? min(p2.w + 1.0, 32.0) : 1.0;
    float a = 1.0 / n;
    float back = ddgi_acc[0][0].w / float(PH_DDGI_RAYS);
    ph_gi_ex.Store4(pr, asuint(float4(same ? lerp(p0.rgb, ddgi_acc[0][0].rgb, a) : ddgi_acc[0][0].rgb, tag)));
    ph_gi_ex.Store4(pr + 16u, asuint(float4(same ? lerp(p1.rgb, ddgi_acc[1][0].rgb, a) : ddgi_acc[1][0].rgb, same ? lerp(p1.w, back, a) : back)));
    ph_gi_ex.Store4(pr + 32u, asuint(float4(same ? lerp(p2.rgb, ddgi_acc[2][0].rgb, a) : ddgi_acc[2][0].rgb, n)));
    ph_gi_ex.Store4(pr + 48u, asuint(float4(same ? lerp(p3.rgb, ddgi_acc[3][0].rgb, a) : ddgi_acc[3][0].rgb, 0.0)));
    // The depth harmonics, as halves (ph_ddgi.h): (distance, squared) a coefficient.
    uint4 od = ph_gi_ex.Load4(pr + 64u), nd;
    for (uint e = 0u; e < 4u; e++) {
        float2 o2 = unpack_half4(uint2(od[e], 0u)).xy;
        float2 m2 = clamp(same ? lerp(o2, ddgi_dacc[e][0], a) : ddgi_dacc[e][0], -65000.0, 65000.0);
        nd[e] = pack_half4(float4(m2, 0.0, 0.0)).x;
    }
    ph_gi_ex.Store4(pr + 64u, nd);
}

// The screen GI rays (the default entry; skipped when a DDGI kernel is the one compiled, as
// `compute_source` names it `main`).
#if !defined(ddgi_frame) && !defined(ddgi_update)
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    PhGiP p = ph_gi_params();
    uint2 t = tid.xy;
    uint2 px = t;
    if (p.rays_x4 < 2u) { uint o = p.frame & 3u; px = t * 2u + uint2(o & 1u, o >> 1); }
    else if (p.rays_x4 < 4u) { px = uint2(t.x * 2u + ((t.y + p.frame) & 1u), t.y); }
    if (px.x >= p.size.x || px.y >= p.size.y) return;
    uint i = px.y * p.size.x + px.x;
    float4 g = ph_gi_pos[i];
    if (g.w < 0.0) return;
    float3 n = n2v(ph_gi_guide[i].xyz, p);
    uint h = gi_hash(i * 9781u + p.frame * 6271u);
    float u1 = float(h & 0xffffu) / 65536.0, u2 = float(h >> 16) / 65536.0;
    float3 b1 = normalize(abs(n.x) > 0.5 ? cross(n, float3(0, 1, 0)) : cross(n, float3(1, 0, 0)));
    float3 b2 = cross(n, b1);
    float r = sqrt(u1), a = 6.2831853 * u2;
    float3 dv = r * cos(a) * b1 + r * sin(a) * b2 + sqrt(max(0.0, 1.0 - u1)) * n;
    PhRay q;
    q.o = g.xyz; q.d = v2r(dv, p); q.tmin = 0.02 + 0.004 * g.w; q.tmax = p.tmax;
    PhGiHit hit;
    float ht = gi_closest(q, hit);
    // The light shaders' sun direction in ray space where they stored one (else the stand-in).
    float3 sr = asfloat(ph_gi_ex.Load3(PH_GI_SUN));
    bool real_sun = dot(sr, sr) > 0.0;
    float3 sun = real_sun ? normalize(r2v(sr, p)) : p.sun;
    float3 sun_r = real_sun ? sr : v2r(sun, p);
    float3 L = ht >= 0.0 ? gi_hit_light(hit, g.xyz + q.d * ht, dv, p, sun, sun_r, float3(0, 0, 0)).xyz
                         : float3(p.sky, p.sky, p.sky);
    ph_gi_radiance[i] = pack_half4(float4(L, 1.0));
    uint2 b0 = p.rays_x4 < 2u ? t * 2u : px;
    uint nb = p.rays_x4 < 2u ? 4u : 1u;
    // Visibility (ambient occlusion) and the pixel's own sun term, running means into this
    // pixel and the block-mates the ray stands for on the same surface (the Metal kernel's).
    if (p.voff != 0u) {
        float v = 1.0;
        float3 ov = r2v(g.xyz, p);
        if (ht >= 0.0) {
            float d = length(r2v(g.xyz + q.d * ht, p) - ov);
            v = d < 0.01 * ov.z ? 1.0 : saturate(d / p.ao_r);
        }
        float sl = dot(n, sun);
        if (sl > 0.0) {
            PhRay s0;
            s0.o = g.xyz; s0.d = sun_r; s0.tmin = 0.02 + 0.004 * g.w; s0.tmax = 250.0;
            if (ph_trace_any(s0, 0xffu)) sl = 0.0;
        } else {
            sl = 0.0;
        }
        for (uint k = 0u; k < nb; k++) {
            uint2 bp = b0 + uint2(k & 1u, k >> 1);
            if (bp.x >= p.size.x || bp.y >= p.size.y) continue;
            uint j = bp.y * p.size.x + bp.x;
            float4 gj = ph_gi_pos[j];
            if (gj.w < 0.0 || abs(gj.w - g.w) > 0.05 * g.w) continue;
            uint at = PH_GI_SUN + p.voff + j * 16u;
            float4 hv = asfloat(ph_gi_ex.Load4(at));
            bool same = hv.z > 0.0 && abs(hv.z - gj.w) < 0.03 * gj.w;
            float nn = same ? min(hv.w + 1.0, 16.0) : 1.0;
            float2 m = same ? lerp(hv.xy, float2(v, sl), 1.0 / nn) : float2(v, sl);
            ph_gi_ex.Store4(at, asuint(float4(m, gj.w, nn)));
        }
    }
    // Reflections (p.roff != 0): one ray about the mirror direction where the game stored a
    // gloss, spread by a roughness from it; its light (sun bounce plus a share of sky light) and
    // hit weight into an 8-sample running mean as half4 (the Metal kernel's).
    if (p.roff != 0u) {
        uint rb = PH_GI_SUN + p.roff;
        float gl = asfloat(ph_gi_ex.Load(rb + i * 16u));
        // Water (ph_refl_water): as the Metal kernel.
        bool water = ph_refl_water(gl);
        float3 ro = g.xyz, rn = n;
        float rz = g.w;
        if (water) {
            rz = -gl;
            ro = g.xyz * (rz / max(g.w, 1e-6));
            uint2 pa = uint2(px.x + 1u < p.size.x ? px.x + 1u : px.x - 1u, px.y);
            uint2 pb = uint2(px.x, px.y + 1u < p.size.y ? px.y + 1u : px.y - 1u);
            uint ia = pa.y * p.size.x + pa.x, ib = pb.y * p.size.x + pb.x;
            float wa = asfloat(ph_gi_ex.Load(rb + ia * 16u)), wb = asfloat(ph_gi_ex.Load(rb + ib * 16u));
            float4 ga = ph_gi_pos[ia], gb = ph_gi_pos[ib];
            water = ia != i && ib != i && ph_refl_water(wa) && ph_refl_water(wb) && ga.w > 0.0 && gb.w > 0.0;
            if (water) {
                float3 v0 = r2v(ro, p);
                float3 va = r2v(ga.xyz * (-wa / ga.w), p), vb = r2v(gb.xyz * (-wb / gb.w), p);
                rn = cross(va - v0, vb - v0);
                water = !any(isnan(rn)) && !any(isinf(rn)) && dot(rn, rn) > 0.0;
                if (water) {
                    rn = normalize(rn);
                    if (dot(rn, v0) > 0.0) rn = -rn; // towards the camera
                    gl = PH_REFL_WATER_GLOSS;
                }
            }
        }
        if (gl > 0.02 && !isinf(gl) && !isnan(gl)) {
            float3 vv = normalize(r2v(ro, p));
            float rough = ph_refl_rough(gl);
            uint hr = gi_hash(h ^ 0x9e3779b9u);
            float3 jit = float3(float(hr & 0x3ffu) / 1023.0, float((hr >> 10) & 0x3ffu) / 1023.0, float(hr >> 20) / 4095.0) * 2.0 - 1.0;
            float3 rd = normalize(reflect(vv, rn) + rough * jit);
            float up = dot(rd, rn);
            if (up < 0.02) rd = normalize(rd + rn * (0.02 - up));
            PhRay rq;
            rq.o = ro; rq.d = v2r(rd, p); rq.tmin = 0.02 + 0.004 * rz; rq.tmax = p.tmax * 4.0;
            PhGiHit rp;
            float rt = gl >= PH_REFL_MIN_GLOSS ? gi_closest(rq, rp) : -1.0;
            float4 R = float4(0, 0, 0, 0);
            if (rt >= 0.0) R = float4(gi_hit_light(rp, ro + rq.d * rt, rd, p, sun, sun_r, float3(0.3, 0.3, 0.3)).xyz, 1.0);
            for (uint k = 0u; k < nb; k++) {
                uint2 bp = b0 + uint2(k & 1u, k >> 1);
                if (bp.x >= p.size.x || bp.y >= p.size.y) continue;
                uint j = bp.y * p.size.x + bp.x;
                float4 gj = ph_gi_pos[j];
                uint at = rb + j * 16u;
                uint4 o = ph_gi_ex.Load4(at);
                // A block-mate on the same surface: the water's own depth for water.
                float dj = water ? -asfloat(o.x) : gj.w;
                if (gj.w < 0.0 || (water != ph_refl_water(asfloat(o.x))) || abs(dj - rz) > 0.05 * rz) continue;
                float od = asfloat(o.y);
                float4 prev = unpack_half4(o.zw);
                bool fin = !any(isnan(prev)) && !any(isinf(prev));
                bool same = od > 0.0 && abs(od - dj) < 0.03 * dj && fin;
                float cnt = same ? floor(prev.w) : 0.0;
                float pw = same ? (prev.w - cnt) / 0.875 : 0.0;
                float nn = min(cnt + 1.0, 8.0);
                float3 rgb = same ? lerp(prev.rgb, R.rgb, 1.0 / nn) : R.rgb;
                float wv = same ? lerp(pw, R.w, 1.0 / nn) : R.w;
                ph_gi_ex.Store3(at + 4u, uint3(asuint(dj), pack_half4(float4(rgb, min(nn, 7.0) + wv * 0.875))));
            }
        }
    }
}
#endif
