// Perihelion ray tracing core: VK_KHR_ray_query backend (Vulkan drivers with ray tracing).
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The backend builds one bottom-level structure per core mesh (geometry index 0, triangles in
// the caller's order, so CommittedPrimitiveIndex is the mesh-local triangle) and a top-level
// structure per frame whose instance i is the core's instance i (InstanceID = i), with the
// core's mask as the instance mask. Normals and UVs come from the core's triangle and
// attribute buffers, which this backend uploads in the caller's order (a GpuTri per triangle
// at the instance's triangle base), unless PH_RT_POSITION_FETCH says the driver hands back
// the hit triangle's positions.
#ifndef PH_RT_RQ_HLSLI
#define PH_RT_RQ_HLSLI

[[vk::binding(0, PH_RT_SET)]] RaytracingAccelerationStructure ph_rt_accel;
[[vk::binding(1, PH_RT_SET)]] StructuredBuffer<float4> ph_rt_tris;
[[vk::binding(2, PH_RT_SET)]] StructuredBuffer<uint4> ph_rt_attrs;
[[vk::binding(4, PH_RT_SET)]] StructuredBuffer<float4> ph_rt_inst;

RayDesc ph_rt_desc(PhRay r) {
    RayDesc d;
    d.Origin = r.o;
    d.TMin = r.tmin;
    d.Direction = r.d;
    d.TMax = r.tmax;
    return d;
}

bool ph_trace_any(PhRay r, uint mask) {
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(ph_rt_accel, 0, mask & 0xffu, ph_rt_desc(r));
    q.Proceed();
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

bool ph_trace_closest(PhRay r, uint mask, out PhHit h) {
    // PH_RT_OMM / alpha-tested meshes: a later change drops FORCE_OPAQUE for them and runs
    // the alpha test on candidates here (or lets opacity micromaps do it in hardware).
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(ph_rt_accel, 0, mask & 0xffu, ph_rt_desc(r));
    q.Proceed();
    h = (PhHit)0;
    h.t = -1.0;
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return false;
    h.t = q.CommittedRayT();
    h.bary = q.CommittedTriangleBarycentrics();
    h.prim = q.CommittedPrimitiveIndex();
    h.inst = q.CommittedInstanceID();
    uint4 m = asuint(ph_rt_inst[h.inst * 4u + 3u]);
    h.user = m.w;
    h.geom = m.y + h.prim;
    h.material = ph_rt_attrs[h.geom].x;
    return true;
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
    uint4 a = ph_rt_attrs[h.geom];
    float2 uv0 = f16tof32(uint2(a.y, a.y >> 16));
    float2 uv1 = f16tof32(uint2(a.z, a.z >> 16));
    float2 uv2 = f16tof32(uint2(a.w, a.w >> 16));
    return uv0 * (1.0 - h.bary.x - h.bary.y) + uv1 * h.bary.x + uv2 * h.bary.y;
}

#endif
