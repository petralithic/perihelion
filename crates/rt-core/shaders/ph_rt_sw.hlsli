// Perihelion ray tracing core: software traversal of the core's two-level BVH.
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Buffers (abi::binding): 4-wide nodes as 7 float4 each (min x, max x, min y, max y, min z,
// max z as four children each, then the child words), triangles as v0 (w = prim bits), e1,
// e2, attributes as uint4 (material, three half2 UVs) per triangle slot, instances as
// world-to-object rows then (node base, triangle base, flags, user).
//
// One loop walks both levels: entering an instance pushes a sentinel, moves the ray into the
// mesh's space and pushes the mesh's root; popping the sentinel moves it back. The ray's
// direction isn't renormalised, so t means the same in both spaces.
#ifndef PH_RT_SW_HLSLI
#define PH_RT_SW_HLSLI

[[vk::binding(0, PH_RT_SET)]] StructuredBuffer<float4> ph_rt_blas;
[[vk::binding(1, PH_RT_SET)]] StructuredBuffer<float4> ph_rt_tris;
[[vk::binding(2, PH_RT_SET)]] StructuredBuffer<uint4> ph_rt_attrs;
[[vk::binding(3, PH_RT_SET)]] StructuredBuffer<float4> ph_rt_tlas;
[[vk::binding(4, PH_RT_SET)]] StructuredBuffer<float4> ph_rt_inst;

#define PH_RT_LEAF 0x80000000u
#define PH_RT_INVALID 0xffffffffu
#define PH_RT_SENTINEL 0xfffffffeu

float3 ph_rt_rcp(float3 d) {
    float3 a = abs(d);
    return float3(a.x < 1e-30 ? (d.x < 0.0 ? -1e30 : 1e30) : 1.0 / d.x,
                  a.y < 1e-30 ? (d.y < 0.0 ? -1e30 : 1e30) : 1.0 / d.y,
                  a.z < 1e-30 ? (d.z < 0.0 ? -1e30 : 1e30) : 1.0 / d.z);
}

// Moller-Trumbore, both sides. Returns t, or -1 for no hit; u, v out.
float ph_rt_tri(uint slot, float3 o, float3 d, float tmin, float tmax, out float u, out float v) {
    float4 v0 = ph_rt_tris[slot * 3u];
    float3 e1 = ph_rt_tris[slot * 3u + 1u].xyz;
    float3 e2 = ph_rt_tris[slot * 3u + 2u].xyz;
    float3 p = cross(d, e2);
    float det = dot(e1, p);
    float inv = 1.0 / det;
    float3 s = o - v0.xyz;
    u = dot(s, p) * inv;
    float3 q = cross(s, e1);
    v = dot(d, q) * inv;
    float t = dot(e2, q) * inv;
    bool ok = abs(det) > 1e-20 && u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > tmin && t < tmax;
    return ok ? t : -1.0;
}

#define PH_RT_CSWAP(a, b) if (k[b] < k[a]) { float tk = k[a]; k[a] = k[b]; k[b] = tk; uint tc = c[a]; c[a] = c[b]; c[b] = tc; }

// The walk. any_hit: stop at the first hit and skip ordering.
bool ph_rt_walk(PhRay r, uint mask, bool any_hit, inout PhHit hit) {
    uint stack[PH_RT_STACK];
    uint sp = 1u;
    stack[0] = 0u;
    float3 o = r.o;
    float3 d = r.d;
    float3 id = ph_rt_rcp(d);
    bool in_blas = false;
    uint node_base = 0u;
    uint tri_base = 0u;
    uint inst = 0u;
    float tmax = r.tmax;
    bool found = false;
    [loop] while (sp > 0u) {
        uint e = stack[--sp];
        if (e == PH_RT_SENTINEL) {
            in_blas = false;
            o = r.o;
            d = r.d;
            id = ph_rt_rcp(d);
            continue;
        }
        if (!in_blas && (e & PH_RT_LEAF) != 0u) {
            uint first = e & 0x0fffffffu;
            uint count = ((e >> 28) & 7u) + 1u;
            for (uint k2 = 1u; k2 < count; k2++) {
                if (sp < PH_RT_STACK) stack[sp++] = PH_RT_LEAF | (first + k2);
            }
            float4 r0 = ph_rt_inst[first * 4u];
            float4 r1 = ph_rt_inst[first * 4u + 1u];
            float4 r2 = ph_rt_inst[first * 4u + 2u];
            uint4 m = asuint(ph_rt_inst[first * 4u + 3u]);
            if ((m.z & mask & 0xffu) == 0u || sp + 2u > PH_RT_STACK) continue;
            stack[sp++] = PH_RT_SENTINEL;
            stack[sp++] = 0u;
            in_blas = true;
            inst = first;
            node_base = m.x;
            tri_base = m.y;
            o = float3(dot(r0.xyz, r.o) + r0.w, dot(r1.xyz, r.o) + r1.w, dot(r2.xyz, r.o) + r2.w);
            d = float3(dot(r0.xyz, r.d), dot(r1.xyz, r.d), dot(r2.xyz, r.d));
            id = ph_rt_rcp(d);
            continue;
        }
        uint at = ((in_blas ? node_base : 0u) + e) * 7u;
        float4 nx0, nx1, ny0, ny1, nz0, nz1;
        uint4 ch;
        if (in_blas) {
            nx0 = ph_rt_blas[at]; nx1 = ph_rt_blas[at + 1u];
            ny0 = ph_rt_blas[at + 2u]; ny1 = ph_rt_blas[at + 3u];
            nz0 = ph_rt_blas[at + 4u]; nz1 = ph_rt_blas[at + 5u];
            ch = asuint(ph_rt_blas[at + 6u]);
        } else {
            nx0 = ph_rt_tlas[at]; nx1 = ph_rt_tlas[at + 1u];
            ny0 = ph_rt_tlas[at + 2u]; ny1 = ph_rt_tlas[at + 3u];
            nz0 = ph_rt_tlas[at + 4u]; nz1 = ph_rt_tlas[at + 5u];
            ch = asuint(ph_rt_tlas[at + 6u]);
        }
        float4 ax = (nx0 - o.x) * id.x, bx = (nx1 - o.x) * id.x;
        float4 ay = (ny0 - o.y) * id.y, by = (ny1 - o.y) * id.y;
        float4 az = (nz0 - o.z) * id.z, bz = (nz1 - o.z) * id.z;
        float4 tn = max(max(min(ax, bx), min(ay, by)), max(min(az, bz), r.tmin));
        float4 tf = min(min(max(ax, bx), max(ay, by)), min(max(az, bz), tmax));
        float k[4];
        uint c[4];
        [unroll] for (uint i = 0u; i < 4u; i++) {
            uint w = ch[i];
            bool h = tn[i] <= tf[i] && w != PH_RT_INVALID;
            k[i] = 1e38;
            c[i] = PH_RT_INVALID;
            if (!h) continue;
            if (in_blas && (w & PH_RT_LEAF) != 0u) {
                uint first = w & 0x0fffffffu;
                uint count = ((w >> 28) & 7u) + 1u;
                for (uint j = 0u; j < count; j++) {
                    float u, v;
                    uint slot = tri_base + first + j;
                    float t = ph_rt_tri(slot, o, d, r.tmin, tmax, u, v);
                    if (t >= 0.0) {
                        found = true;
                        tmax = t;
                        hit.t = t;
                        hit.bary = float2(u, v);
                        hit.inst = inst;
                        hit.geom = slot;
                        if (any_hit) return true;
                    }
                }
            } else {
                k[i] = tn[i];
                c[i] = w;
            }
        }
        if (!any_hit) {
            // Ascending by entry distance, then pushed far first so the nearest pops first.
            PH_RT_CSWAP(0, 1) PH_RT_CSWAP(2, 3) PH_RT_CSWAP(0, 2) PH_RT_CSWAP(1, 3) PH_RT_CSWAP(1, 2)
        }
        [unroll] for (int i2 = 3; i2 >= 0; i2--) {
            if (c[i2] != PH_RT_INVALID && k[i2] < tmax && sp < PH_RT_STACK) stack[sp++] = c[i2];
        }
    }
    return found;
}

bool ph_trace_any(PhRay r, uint mask) {
    PhHit h = (PhHit)0;
    return ph_rt_walk(r, mask, true, h);
}

bool ph_trace_closest(PhRay r, uint mask, out PhHit h) {
    h = (PhHit)0;
    h.t = -1.0;
    bool f = ph_rt_walk(r, mask, false, h);
    if (f) {
        uint4 m = asuint(ph_rt_inst[h.inst * 4u + 3u]);
        h.prim = asuint(ph_rt_tris[h.geom * 3u].w);
        h.user = m.w;
        h.material = ph_rt_attrs[m.y + h.prim].x;
    }
    return f;
}

float3 ph_hit_normal(PhHit h) {
    float3 e1 = ph_rt_tris[h.geom * 3u + 1u].xyz;
    float3 e2 = ph_rt_tris[h.geom * 3u + 2u].xyz;
    float3 n = cross(e1, e2);
    float3 r0 = ph_rt_inst[h.inst * 4u].xyz;
    float3 r1 = ph_rt_inst[h.inst * 4u + 1u].xyz;
    float3 r2 = ph_rt_inst[h.inst * 4u + 2u].xyz;
    return normalize(r0 * n.x + r1 * n.y + r2 * n.z);
}

float2 ph_hit_uv(PhHit h) {
    uint4 m = asuint(ph_rt_inst[h.inst * 4u + 3u]);
    uint4 a = ph_rt_attrs[m.y + h.prim];
    float2 uv0 = f16tof32(uint2(a.y, a.y >> 16));
    float2 uv1 = f16tof32(uint2(a.z, a.z >> 16));
    float2 uv2 = f16tof32(uint2(a.w, a.w >> 16));
    return uv0 * (1.0 - h.bary.x - h.bary.y) + uv1 * h.bary.x + uv2 * h.bary.y;
}

#endif
