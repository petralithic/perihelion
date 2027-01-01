// exp2(log2(x) * e). Measured on MoltenVK (M1 Pro, 2026-12-16): pow cost 1.2 ms a frame at 4K for
// one per channel and 5 ms for HDR10's three, where the pass itself costs 0.2 ms.
float3 fpow(float3 x, float e) { return exp2(log2(max(x, 1e-10)) * e); }
// Linear light, 1.0 = 10,000 nits, in BT.2020 and PQ (rsx::hdr ENCODE_PS has the same curve).
float3 pq709(float3 c) {
    c = max(mul(float3x3(0.6274040, 0.3292820, 0.0433136, 0.0690970, 0.9195400, 0.0113612,
                         0.0163916, 0.0880132, 0.8955950), c), 0.0);
    float3 p = fpow(saturate(c), 0.1593017578125);
    return fpow((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p), 78.84375);
}
