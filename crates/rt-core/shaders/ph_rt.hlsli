// Perihelion ray tracing core: the types and queries every effect is written against.
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Compile an effect with exactly one backend define:
//   PH_RT_SW     software traversal over the core's storage buffers (ph_rt_sw.hlsli)
//   PH_RT_RQ     VK_KHR_ray_query (ph_rt_rq.hlsli)
//   PH_RT_BATCH  no inline tracing: the effect files PhRayRequests (Metal through interop)
//   PH_RT_OFF    nothing (the effect's raster fallback runs instead)
// and optionally PH_RT_SET (descriptor set of the tracing resources, default 0), PH_RT_STACK
// (traversal stack entries, default 64) and vendor defines from the startup plan (PH_RT_SER,
// PH_RT_OMM, PH_RT_WAVE): hooks a backend may use and every other backend ignores.
#ifndef PH_RT_HLSLI
#define PH_RT_HLSLI

#ifndef PH_RT_SET
#define PH_RT_SET 0
#endif
#ifndef PH_RT_STACK
#define PH_RT_STACK 64
#endif

struct PhRay {
    float3 o;
    float tmin;
    float3 d;     // need not be normalised; t is in units of d
    float tmax;
};

struct PhHit {
    float t;
    float2 bary;  // barycentrics of corners 1 and 2
    uint prim;    // mesh-local triangle (the caller's order)
    uint inst;    // index in this frame's instance buffer
    uint user;    // the instance's user value
    uint material;
    uint geom;    // backend-private: where ph_hit_normal finds the triangle
};

// Instance flags (low 8 bits are the mask).
#define PH_RT_INST_ALPHA_TESTED 0x100u
#define PH_RT_INST_DOUBLE_SIDED 0x200u

// Ray records for PH_RT_BATCH (abi::RayRequest, abi::HitResult).
struct PhRayRequest { float3 o; float tmin; float3 d; float tmax; uint slot; uint flags; uint mask; uint pad; };
struct PhHitResult { float t; float2 bary; uint prim; uint inst; uint user; uint material; uint pad; };
#define PH_RT_RAY_ANY 1u

// Every inline backend provides:
//   bool   ph_trace_any(PhRay r, uint mask);                  // anything in the way?
//   bool   ph_trace_closest(PhRay r, uint mask, out PhHit h); // the nearest hit
//   float3 ph_hit_normal(PhHit h);                            // world geometric normal, unit
//   float2 ph_hit_uv(PhHit h);                                // interpolated texture coordinate
#if defined(PH_RT_SW)
#include "ph_rt_sw.hlsli"
#elif defined(PH_RT_RQ)
#include "ph_rt_rq.hlsli"
#endif

#endif
