// Perihelion ray tracing core: sampling helpers shared by the effects.
// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef PH_RT_SAMPLING_HLSLI
#define PH_RT_SAMPLING_HLSLI

static const float PH_PI = 3.14159265;

// PCG hash (one round): a good 32-bit hash for per-pixel, per-frame seeds.
uint ph_hash(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

float ph_rand(inout uint s) {
    s = ph_hash(s);
    return float(s >> 8) * (1.0 / 16777216.0);
}

// Interleaved gradient noise rotated per frame (cheap, low-discrepancy across a 4x4 area,
// which the a-trous filter averages well).
float ph_ign(float2 p, uint frame) {
    p += float(frame % 64u) * 5.588238;
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

// An orthonormal basis around n (Duff et al. 2017).
void ph_basis(float3 n, out float3 t, out float3 b) {
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float c = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    b = float3(c, s + n.y * n.y * a, -n.y);
}

// Cosine-weighted direction around n from two uniform numbers (pdf = cos / pi).
float3 ph_cosine_dir(float3 n, float2 u) {
    float r = sqrt(u.x);
    float phi = 2.0 * PH_PI * u.y;
    float3 t, b;
    ph_basis(n, t, b);
    return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - u.x)));
}

// A direction in a cone of half-angle acos(cos_max) around d (soft sun shadows).
float3 ph_cone_dir(float3 d, float cos_max, float2 u) {
    float c = 1.0 - u.x * (1.0 - cos_max);
    float s = sqrt(max(0.0, 1.0 - c * c));
    float phi = 2.0 * PH_PI * u.y;
    float3 t, b;
    ph_basis(d, t, b);
    return normalize(t * (s * cos(phi)) + b * (s * sin(phi)) + d * c);
}

#endif
