// DDGI probe math shared by every backend: included by HLSL effects (rt-vk: ray queries or
// the software tracer) and prepended to the Metal kernels' source, so the probes' layout and
// math are one source. Plain C-like code only (no buffers, no tracing, no matrix
// constructors): it compiles as HLSL and as MSL.
//
// The grid: PH_DDGI_PD probes, world-fixed, `spacing` apart, around the camera, addressed
// toroidally (a probe's slot is its cell modulo the grid), so it scrolls without moving
// data. The section: an 80-byte header (ray space to world as three float4 rows, w the
// camera; the grid's first cell's corner and the spacing; the target's size), then
// PH_DDGI_PROBE_BYTES a probe: L1 spherical harmonics of the light arriving (four float4 of
// rgb coefficients; w of the first the cell it holds plus one, of the second the share of
// its rays that hit back faces, of the third its samples), then its depth: L1 harmonics of
// how far its rays went and of that squared, in spacings, as eight halves (the first
// coefficient of each pair in the low half), for the visibility test (ph_ddgi_visibility).
#ifndef PH_DDGI_H
#define PH_DDGI_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define PH_CONST constant
#else
#define PH_CONST static const
#endif

PH_CONST uint PH_DDGI_PX = 32u;
PH_CONST uint PH_DDGI_PY = 16u;
PH_CONST uint PH_DDGI_PZ = 32u;
PH_CONST uint PH_DDGI_RAYS = 32u;
PH_CONST uint PH_DDGI_HEADER_BYTES = 80u;
PH_CONST uint PH_DDGI_PROBE_BYTES = 80u;
// Probes are updated one in this many a frame.
PH_CONST uint PH_DDGI_STRIDE = 8u;
// A converged probe (a full running mean, 32 updates, still in its cell) takes only one turn
// in this many of its own, staggered by its turn group, at the same blend: the same noise, a
// quarter of its rays, slower only to follow a change in its light. A new or moved probe
// takes every turn.
PH_CONST uint PH_DDGI_REST = 4u;
// Reflection rays only from a surface at least this glossy: below it their spread (0.25 and up)
// blurs the reflection into what the screen-space one already shows. A duller grid pixel takes
// a miss instead, so its running mean fades to the game's fallback rather than keeping a
// reflection it no longer shows.
PH_CONST float PH_REFL_MIN_GLOSS = 0.08;
// Water and glass (a forward pass the game draws after the lit scene, so not in the G-buffer)
// store the negative of their surface's linear depth in the grid pixel's gloss word instead of a
// gloss: the ray starts on that surface, in the plane through it and its right and lower
// neighbours, as a mirror of this gloss.
PH_CONST float PH_REFL_WATER_GLOSS = 0.25;
// Whether gloss word `gl` holds a water surface's depth (-depth).
bool ph_refl_water(float gl) {
    return gl < 0.0 && gl > -1e30;
}
// A reflection ray's spread about the mirror direction for gloss `gl`.
float ph_refl_rough(float gl) {
    return 0.35 + (0.03 - 0.35) * saturate(gl / 0.25);
}
// A probe whose rays hit back faces more than this share is inside geometry.
PH_CONST float PH_DDGI_INSIDE = 0.25;

// The slot of a world cell.
uint ph_ddgi_slot(int3 c) {
    int3 d = int3(int(PH_DDGI_PX), int(PH_DDGI_PY), int(PH_DDGI_PZ));
    int3 s = (c % d + d) % d;
    return uint(s.x) + uint(s.y) * PH_DDGI_PX + uint(s.z) * PH_DDGI_PX * PH_DDGI_PY;
}

// The cell in [c0, c0 + grid) that slot j holds.
int3 ph_ddgi_cell(uint j, int3 c0) {
    int3 d = int3(int(PH_DDGI_PX), int(PH_DDGI_PY), int(PH_DDGI_PZ));
    int3 s = int3(int(j % PH_DDGI_PX), int((j / PH_DDGI_PX) % PH_DDGI_PY), int(j / (PH_DDGI_PX * PH_DDGI_PY)));
    return c0 + ((s - c0) % d + d) % d;
}

// A cell's tag (each coordinate mod 256, exact in a float), plus one: 0 is an empty probe.
float ph_ddgi_tag(int3 c) {
    return float(uint(c.x & 255) | (uint(c.y & 255) << 8) | (uint(c.z & 255) << 16)) + 1.0;
}

// Whether probe record (p0, p2) with the cell's `tag`, in turn group `g`, sits out `frame`.
bool ph_ddgi_rest(float4 p0, float4 p2, float tag, uint g, uint frame) {
    return p0.w == tag && p2.w >= 32.0 && ((frame / PH_DDGI_STRIDE + g) % PH_DDGI_REST) != 0u;
}

// Ray t of PH_DDGI_RAYS: a spherical Fibonacci direction, the set turned by two rotations
// from the hash `rh` (new each frame).
float3 ph_ddgi_dir(uint t, uint rh) {
    float ry = float(rh & 0xffffu) / 65536.0 * 6.2831853;
    float rx = float(rh >> 16) / 65536.0 * 6.2831853;
    float k = (float(t) + 0.5) / float(PH_DDGI_RAYS);
    float zc = 1.0 - 2.0 * k;
    float rr = sqrt(max(0.0, 1.0 - zc * zc));
    float ph = float(t) * 2.3999632;
    float3 d = float3(rr * cos(ph), rr * sin(ph), zc);
    d = float3(d.x * cos(ry) + d.z * sin(ry), d.y, -d.x * sin(ry) + d.z * cos(ry));
    return float3(d.x, d.y * cos(rx) - d.z * sin(rx), d.y * sin(rx) + d.z * cos(rx));
}

// One ray's share of the L1 projection (Y00, then Y1-1, Y10, Y11 as y, z, x), times 4 pi over
// the rays: coefficient e of radiance `l` arriving from direction `d`.
float3 ph_ddgi_project(float3 l, float3 d, uint e) {
    float w = 12.566371 / float(PH_DDGI_RAYS);
    float y = e == 0u ? 0.282095 : 0.488603 * (e == 1u ? d.y : (e == 2u ? d.z : d.x));
    return l * (y * w);
}

// The mean radiance over the hemisphere facing `n` (irradiance over pi, as screen GI's
// cosine-weighted rays give) from a probe's coefficients.
float3 ph_ddgi_irradiance(float3 c0, float3 c1, float3 c2, float3 c3, float3 n) {
    return c0 * 0.282095 + (2.0 / 3.0) * 0.488603 * (c1 * n.y + c2 * n.z + c3 * n.x);
}

// A probe's weight for a surface at its trilinear weight `tri`: probes behind the surface
// weigh less (DDGI's wrap shading), fresh probes less than settled ones.
float ph_ddgi_weight(float tri, float3 to_probe, float3 n, float samples) {
    float wn = (dot(to_probe, n) + 1.0) * 0.5;
    return tri * (wn * wn + 0.05) * clamp(samples / 4.0, 0.0, 1.0);
}

// One ray's share of the probe's depth harmonics: (distance, distance squared) in spacings
// times basis function e, for ray direction `d` (as ph_ddgi_project).
float2 ph_ddgi_depth_project(float r, float3 d, uint e) {
    return ph_ddgi_project(float3(r, r * r, 0.0), d, e).xy;
}

// An L1 harmonic function's value in direction `d` (coefficients Y00, Y1-1, Y10, Y11).
float ph_ddgi_sh_at(float4 c, float3 d) {
    return c.x * 0.282095 + 0.488603 * (c.y * d.y + c.z * d.z + c.w * d.x);
}

// How far a probe sees towards a surface `r` spacings away in direction `d` (probe to
// surface), from its depth harmonics `m1` (distance) and `m2` (squared): Chebyshev's bound on
// the chance nothing is in between, cubed as in DDGI, so a probe behind a wall or a floor
// stops lighting the far side. 1 when the surface is nearer than the probe's mean hit there.
// L1 blurs the depth, so the variance has a floor and a single wall never cuts it off fully
// from a probe that sees past it elsewhere.
float ph_ddgi_visibility(float4 m1, float4 m2, float3 d, float r) {
    float mean = max(ph_ddgi_sh_at(m1, d), 0.05);
    if (r <= mean) return 1.0;
    float var = max(ph_ddgi_sh_at(m2, d) - mean * mean, 0.0) + 0.02;
    float dd = r - mean;
    float p = var / (var + dd * dd);
    return p * p * p;
}

// One bounce of light off a hit: its albedo times the sun on it (N.L times its shadow ray)
// plus the light already round it (the probes' irradiance there, which carries further
// bounces from frame to frame; 0 without them).
float3 ph_gi_bounce(float3 albedo, float3 sun, float sun_ndl_vis, float3 ambient) {
    return albedo * (sun * sun_ndl_vis + ambient);
}

// The material word GI reads for a hit (rt-core material.rs): RGBA8, A 0 unknown, 255 a plain
// albedo in RGB, 1..254 a glow whose hue is the RGB and brightness 2^(-4 + 12 (A - 1) / 253).
float3 ph_material_rgb(uint m) {
    return float3(float(m & 255u), float((m >> 8) & 255u), float((m >> 16) & 255u)) / 255.0;
}
// The albedo a ray's bounce takes: the word's, held to 0.9 a channel, else `fallback`.
float3 ph_material_albedo(uint m, float3 fallback) {
    return (m >> 24) != 0u ? min(ph_material_rgb(m), float3(0.9, 0.9, 0.9)) : fallback;
}
// The light the surface gives off (0 unless it glows).
float3 ph_material_emission(uint m) {
    uint a = m >> 24;
    if (a == 0u || a == 255u) return float3(0.0, 0.0, 0.0);
    return ph_material_rgb(m) * exp2(-4.0 + 12.0 * float(a - 1u) / 253.0);
}

#endif
