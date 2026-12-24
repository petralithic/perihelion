// Perihelion ray tracing core: the shadow pass of the native Vulkan backend.
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The game's light shaders file shadow requests during the frame (the runtime's request
// buffer: a 16-byte header whose first word is the count, then 32 bytes a ray: origin and the
// visibility word, end point and the bit); this pass traces them all once the frame is drawn
// and clears the bit of every ray that something blocks, as the Metal kernel and the CPU tracer
// do. Rays are in the capture's space, segment origin to end point (t in 0..1).
//
// Compile with PH_RT_RQ (VK_KHR_ray_query; the acceleration structure the native backend builds
// from the frame's captured triangles, one instance, identity) or PH_RT_SW.
#define PH_RT_SET 0
#include "ph_rt.hlsli"

struct PhShadowPush {
    uint cap;      // the request buffer's capacity in rays
    uint mask;     // instance mask the rays test
    uint words;    // the visibility buffer's length in words (GetDimensions on a storage
                   // buffer reads wrong through some layers, MoltenVK among them)
    uint pad;
};
[[vk::push_constant]] ConstantBuffer<PhShadowPush> ph_shadow;
[[vk::binding(5, PH_RT_SET)]] ByteAddressBuffer ph_shadow_req;
[[vk::binding(6, PH_RT_SET)]] RWByteAddressBuffer ph_shadow_vis;

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint n = min(ph_shadow_req.Load(0), ph_shadow.cap);
    uint i = id.x;
    if (i >= n) return;
    uint at = 16u + i * 32u;
    uint4 a = ph_shadow_req.Load4(at);
    uint4 b = ph_shadow_req.Load4(at + 16u);
    PhRay r;
    r.o = asfloat(a.xyz);
    r.tmin = 0.0;
    r.d = asfloat(b.xyz) - r.o;
    r.tmax = 1.0;
    if (!all(isfinite(r.o)) || !all(isfinite(r.d))) return;
    uint word = a.w, bit = b.w & 31u;
    if (word >= ph_shadow.words) return;
    if (ph_trace_any(r, ph_shadow.mask)) {
        uint old;
        ph_shadow_vis.InterlockedAnd(word * 4u, ~(1u << bit), old);
    }
}
