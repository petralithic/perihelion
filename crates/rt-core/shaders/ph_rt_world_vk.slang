// World-space structures on native Vulkan: the kernels `crate::metal::world` runs on Metal
// (ph_wm_*), for the instance level `VK_KHR_acceleration_structure` builds. Each entry reads
// and writes through buffer device addresses in its push constants (no descriptor sets).
//
// Positions are packed float3 (the capture's copy), indices u32 local to a draw's first
// vertex, model matrices four float3 columns (48 bytes) by slot from `mats`, the frame's
// world-to-trace transform three float4 rows before them. A reference record is 20 words:
// four vertex numbers, then four float4 positions.
//
// Built by `rt-spirv` (Slang, one module per entry); `rq.rs` pins this file's hash.

static const uint NO_SLOT = 0xffffffffu;

float3 ld3(float* v, uint i) { return float3(v[i * 3u], v[i * 3u + 1u], v[i * 3u + 2u]); }

// A slot's model matrix (identity for NO_SLOT) as columns.
void cols(float* mats, uint s, out float3 c0, out float3 c1, out float3 c2, out float3 c3) {
    c0 = float3(1, 0, 0); c1 = float3(0, 1, 0); c2 = float3(0, 0, 1); c3 = float3(0, 0, 0);
    if (s != NO_SLOT) {
        float* m = mats + s * 12u;
        c0 = float3(m[0], m[1], m[2]); c1 = float3(m[3], m[4], m[5]);
        c2 = float3(m[6], m[7], m[8]); c3 = float3(m[9], m[10], m[11]);
    }
}

float3 at(float* v, uint first, uint li, float3 c0, float3 c1, float3 c2, float3 c3) {
    float3 p = ld3(v, first + li);
    return c0 * p.x + c1 * p.y + c2 * p.z + c3;
}

bool finite3(float3 p) { return all(!isinf(p) && !isnan(p)); }

// ---- stats: per draw (one workgroup; first vertex, index count, model slot, first index),
// min, max and mean of the finite positions its indices name, in object space and then in
// world space: 18 floats.
struct StatsPush { float* v; uint4* draws; float* outp; float* mats; uint* idx; };
[[vk::push_constant]] ConstantBuffer<StatsPush> sp;
groupshared float3 s_mn[2][64];
groupshared float3 s_mx[2][64];
groupshared float4 s_sm[2][64];

[numthreads(64, 1, 1)]
void stats(uint3 gid : SV_GroupID, uint t : SV_GroupIndex) {
    uint g = gid.x;
    uint4 d = sp.draws[g];
    float3 c0, c1, c2, c3;
    cols(sp.mats, d.z, c0, c1, c2, c3);
    float3 a[2] = { float3(1e38, 1e38, 1e38) * 1e38, float3(1e38, 1e38, 1e38) * 1e38 };
    float3 b[2] = { -a[0], -a[0] };
    float4 s[2] = { float4(0, 0, 0, 0), float4(0, 0, 0, 0) };
    for (uint i = t; i < d.y; i += 64u) {
        float3 p = ld3(sp.v, d.x + sp.idx[d.w + i]);
        float3 w = c0 * p.x + c1 * p.y + c2 * p.z + c3;
        if (finite3(p) && finite3(w)) {
            a[0] = min(a[0], p); b[0] = max(b[0], p); s[0] += float4(p, 1.0);
            a[1] = min(a[1], w); b[1] = max(b[1], w); s[1] += float4(w, 1.0);
        }
    }
    for (uint j = 0u; j < 2u; j++) { s_mn[j][t] = a[j]; s_mx[j][t] = b[j]; s_sm[j][t] = s[j]; }
    GroupMemoryBarrierWithGroupSync();
    for (uint k = 32u; k > 0u; k >>= 1) {
        if (t < k) {
            for (uint j = 0u; j < 2u; j++) {
                s_mn[j][t] = min(s_mn[j][t], s_mn[j][t + k]);
                s_mx[j][t] = max(s_mx[j][t], s_mx[j][t + k]);
                s_sm[j][t] += s_sm[j][t + k];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (t == 0u) {
        for (uint j = 0u; j < 2u; j++) {
            float* o = sp.outp + g * 18u + j * 9u;
            float3 c = s_sm[j][0].w > 0.0 ? s_sm[j][0].xyz / s_sm[j][0].w : float3(0, 0, 0);
            o[0] = s_mn[j][0].x; o[1] = s_mn[j][0].y; o[2] = s_mn[j][0].z;
            o[3] = s_mx[j][0].x; o[4] = s_mx[j][0].y; o[5] = s_mx[j][0].z;
            o[6] = c.x; o[7] = c.y; o[8] = c.z;
        }
    }
}

// ---- rows: each of `n` model matrices (columns) as a VkTransformMatrixKHR (three rows of
// four), for geometries built through their draw's model matrix.
struct RowsPush { float* mats; float* outp; uint n; };
[[vk::push_constant]] ConstantBuffer<RowsPush> rp;

[numthreads(64, 1, 1)]
void rows(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= rp.n) return;
    float* m = rp.mats + i * 12u;
    float* o = rp.outp + i * 12u;
    for (uint r = 0u; r < 3u; r++) {
        for (uint k = 0u; k < 4u; k++) o[r * 4u + k] = m[k * 3u + r];
    }
}

// ---- anchor: a shared bottom level's reference record (one workgroup, for the draw it is
// built from): four well-spread vertices by their place in the draw and their positions as
// built. The first drawn vertex, the one farthest from it, the one farthest from their line,
// the one farthest from their plane.
struct AnchorPush { float* v; float* mats; uint* idx; uint* refs; uint4 d; uint r; };
[[vk::push_constant]] ConstantBuffer<AnchorPush> ap;
groupshared float s_bv[64];
groupshared uint s_bi[64];

uint best(float score, uint li, uint t) {
    s_bv[t] = score; s_bi[t] = li;
    GroupMemoryBarrierWithGroupSync();
    for (uint k = 32u; k > 0u; k >>= 1) {
        if (t < k && s_bv[t + k] > s_bv[t]) { s_bv[t] = s_bv[t + k]; s_bi[t] = s_bi[t + k]; }
        GroupMemoryBarrierWithGroupSync();
    }
    uint r = s_bi[0];
    GroupMemoryBarrierWithGroupSync();
    return r;
}

[numthreads(64, 1, 1)]
void anchor(uint t : SV_GroupIndex) {
    uint4 d = ap.d;
    float3 c0, c1, c2, c3;
    cols(ap.mats, d.z, c0, c1, c2, c3);
    const float NEG = -3.0e38;
    uint first = NO_SLOT;
    for (uint i = t; i < d.y && first == NO_SLOT; i += 64u) {
        if (finite3(at(ap.v, d.x, ap.idx[d.w + i], c0, c1, c2, c3))) first = i;
    }
    uint fi = best(first == NO_SLOT ? NEG : -float(first), first, t);
    uint ia = fi == NO_SLOT ? 0u : ap.idx[d.w + fi];
    float3 a = at(ap.v, d.x, ia, c0, c1, c2, c3);
    float s = -1.0; uint li = ia;
    for (uint i = t; i < d.y; i += 64u) {
        uint j = ap.idx[d.w + i]; float3 p = at(ap.v, d.x, j, c0, c1, c2, c3);
        float k = dot(p - a, p - a);
        if (finite3(p) && k > s) { s = k; li = j; }
    }
    uint ib = best(s, li, t);
    float3 b = at(ap.v, d.x, ib, c0, c1, c2, c3);
    s = -1.0; li = ia;
    for (uint i = t; i < d.y; i += 64u) {
        uint j = ap.idx[d.w + i]; float3 p = at(ap.v, d.x, j, c0, c1, c2, c3);
        float3 x = cross(b - a, p - a);
        float k = dot(x, x);
        if (finite3(p) && k > s) { s = k; li = j; }
    }
    uint ic = best(s, li, t);
    float3 c = at(ap.v, d.x, ic, c0, c1, c2, c3);
    float3 nrm = cross(b - a, c - a);
    s = -1.0; li = ia;
    for (uint i = t; i < d.y; i += 64u) {
        uint j = ap.idx[d.w + i]; float3 p = at(ap.v, d.x, j, c0, c1, c2, c3);
        float k = abs(dot(nrm, p - a));
        if (finite3(p) && k > s) { s = k; li = j; }
    }
    uint id = best(s, li, t);
    if (t == 0u) {
        uint* R = ap.refs + ap.r * 20u;
        R[0] = ia; R[1] = ib; R[2] = ic; R[3] = id;
        float3 q[4] = { a, b, c, at(ap.v, d.x, id, c0, c1, c2, c3) };
        for (uint k = 0u; k < 4u; k++) {
            R[4u + k * 4u] = asuint(q[k].x); R[5u + k * 4u] = asuint(q[k].y);
            R[6u + k * 4u] = asuint(q[k].z); R[7u + k * 4u] = asuint(1.0);
        }
    }
}

// ---- gather: per instance of a shared bottom level (first vertex, model slot, reference
// record, instance), this copy's positions of its record's four vertices.
struct GatherPush { float* v; uint4* tab; float* mats; uint* refs; float* q; uint n; };
[[vk::push_constant]] ConstantBuffer<GatherPush> gp;

[numthreads(64, 1, 1)]
void gather(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= gp.n) return;
    uint4 e = gp.tab[i];
    float3 c0, c1, c2, c3;
    cols(gp.mats, e.y, c0, c1, c2, c3);
    uint* R = gp.refs + e.z * 20u;
    for (uint k = 0u; k < 4u; k++) {
        float3 p = at(gp.v, e.x, R[k], c0, c1, c2, c3);
        float* o = gp.q + (e.w * 4u + k) * 4u;
        o[0] = p.x; o[1] = p.y; o[2] = p.z; o[3] = 1.0;
    }
}

// ---- xform: instance i's transform, the frame's (three float4 rows) times its draw's model
// matrix (identity for NO_SLOT), into its VkAccelerationStructureInstanceKHR (rows of four,
// then the custom index and mask word). An instance of a shared level (its record not
// NO_SLOT) takes instead the affine map carrying the record's four positions onto this
// copy's: a copy the fourth position disagrees with is masked out and its record failed.
struct XformPush { float* rows; float* mats; uint2* slots; uint* inst; uint* refs; float* q; uint* fails; uint n; };
[[vk::push_constant]] ConstantBuffer<XformPush> xp;

float3 qat(uint i, uint k) { float* o = xp.q + (i * 4u + k) * 4u; return float3(o[0], o[1], o[2]); }
float3 rat(uint* R, uint k) {
    return float3(asfloat(R[4u + k * 4u]), asfloat(R[5u + k * 4u]), asfloat(R[6u + k * 4u]));
}

[numthreads(64, 1, 1)]
void xform(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= xp.n) return;
    float3 c[4] = { float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1), float3(0, 0, 0) };
    uint2 s = xp.slots[i];
    uint mask = 0xffu;
    if (s.y != NO_SLOT) {
        uint* R = xp.refs + s.y * 20u;
        float3 p0 = rat(R, 0u), p3 = rat(R, 3u);
        float3 q0 = qat(i, 0u), q3 = qat(i, 3u);
        float3 e1 = rat(R, 1u) - p0, e2 = rat(R, 2u) - p0;
        float3 f1 = qat(i, 1u) - q0, f2 = qat(i, 2u) - q0;
        float3 x = cross(e1, e2), y = cross(f1, f2);
        bool flat = !(length(x) > 1e-6 * dot(e1, e1));
        float3 e3 = x * rsqrt(max(length(x), 1e-30)), f3 = y * rsqrt(max(length(y), 1e-30));
        float det = dot(e1, cross(e2, e3));
        float3 r0 = cross(e2, e3) / det, r1 = cross(e3, e1) / det, r2 = cross(e1, e2) / det;
        for (uint k = 0u; k < 3u; k++) c[k] = f1 * r0[k] + f2 * r1[k] + f3 * r2[k];
        c[3] = q0 - (c[0] * p0.x + c[1] * p0.y + c[2] * p0.z);
        float err = length(c[0] * p3.x + c[1] * p3.y + c[2] * p3.z + c[3] - q3);
        float tol = 2e-3 * (length(f1) + 0.1 * max(length(q0), length(q3)) + 1.0);
        bool seen = finite3(q0) && finite3(q3) && finite3(f1) && finite3(f2);
        bool ok = seen && !flat && err <= tol && finite3(c[0] + c[1] + c[2] + c[3]);
        if (seen && !ok) xp.fails[s.y] = 1u;
        if (!ok) {
            mask = 0u;
            for (uint k = 0u; k < 4u; k++) c[k] = float3(0, 0, 0);
        }
    } else if (s.x != NO_SLOT) {
        cols(xp.mats, s.x, c[0], c[1], c[2], c[3]);
    }
    uint* o = xp.inst + i * 16u;
    for (uint r = 0u; r < 3u; r++) {
        float4 row = float4(xp.rows[r * 4u], xp.rows[r * 4u + 1u], xp.rows[r * 4u + 2u], xp.rows[r * 4u + 3u]);
        for (uint k = 0u; k < 4u; k++) {
            o[r * 4u + k] = asuint(dot(row.xyz, c[k]) + (k == 3u ? row.w : 0.0));
        }
    }
    o[12] = (mask << 24) | (i & 0xffffffu);
}

// ---- arena: per new arena mesh (one workgroup; two table rows: first vertex, vertex count,
// model slot, first arena vertex; then first index, index count, first arena index), its
// vertices through its model matrix (world space, as its kept level was built) and its local
// indices into the arena, for the GI rays' hits on later frames' uncaptured draws of it (the
// Metal kernels ph_wm_place and ph_wm_copy_idx).
struct ArenaPush { float* v; uint* idx; uint4* tab; float* mats; float* av; uint* ai; };
[[vk::push_constant]] ConstantBuffer<ArenaPush> arp;

[numthreads(64, 1, 1)]
void arena(uint3 gid : SV_GroupID, uint t : SV_GroupIndex) {
    uint4 a = arp.tab[gid.x * 2u], b = arp.tab[gid.x * 2u + 1u];
    float3 c0, c1, c2, c3;
    cols(arp.mats, a.z, c0, c1, c2, c3);
    for (uint i = t; i < a.y; i += 64u) {
        float3 p = at(arp.v, a.x, i, c0, c1, c2, c3);
        float* o = arp.av + (a.w + i) * 3u;
        o[0] = p.x; o[1] = p.y; o[2] = p.z;
    }
    for (uint i = t; i < b.y; i += 64u) arp.ai[b.z + i] = arp.idx[b.x + i];
}
