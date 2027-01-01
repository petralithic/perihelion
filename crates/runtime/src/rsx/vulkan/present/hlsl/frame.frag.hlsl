// The finished frame, scaled and in the units of what it is drawn into (pc: present/shaders.rs Look).
// pc_src: its w, h, 1/w, 1/h. pc_par: 1 for the sharp upscaler; its sharpness, 0 to 1; the brightness
// as an exponent; the scale. Over 0 the scale makes linear light: the game's values decoded with a 2.2
// gamma, times it. Under 0 it is HDR10's: linear light times minus it, in BT.2020 and PQ.
// pc_hdr.x: how far past paper white a highlight can go.
Texture2D src : register(t0);
SamplerState smp : register(s0);
[[vk::push_constant]] cbuffer PC { float4 pc_src; float4 pc_par; float4 pc_hdr; };
float3 tap(float2 uv) { return src.SampleLevel(smp, uv, 0.0).rgb; }

// HDR10's whole encode (gamma, scale, BT.2020, PQ) from the lookup: 65 points an axis in the square
// root of each channel, a blue slice per 65 columns; two bilinear taps and a lerp.
Texture2D pq_tab : register(t1);
SamplerState pq_smp : register(s1);
float3 pq_lut(float3 c) {
    float3 g = sqrt(saturate(c)) * 64.0;
    float b0 = min(floor(g.z), 63.0);
    float2 uv = float2((b0 * 65.0 + g.x + 0.5) / 4225.0, (g.y + 0.5) / 65.0);
    float3 lo = pq_tab.SampleLevel(pq_smp, uv, 0.0).rgb;
    float3 hi = pq_tab.SampleLevel(pq_smp, uv + float2(65.0 / 4225.0, 0.0), 0.0).rgb;
    return lerp(lo, hi, g.z - b0);
}

// The highlights (rsx_hdr_gain): the final pass's picture before the HUD (rgb) and how far each pixel's
// goes past paper white (a, of pc_hdr.x). Where the frame still shows that picture, light is multiplied;
// where the HUD drew, the pixels differ and stay at paper white. Without highlights a is 0.
Texture2D hdr_gain : register(t2);
float hi_gain(float2 uv) {
    float4 g = hdr_gain.SampleLevel(pq_smp, uv, 0.0);
    float3 d = abs(tap(uv) - g.rgb);
    float keep = saturate(1.0 - (max(d.r, max(d.g, d.b)) - 0.02) * 25.0);
    return 1.0 + g.a * pc_hdr.x * keep;
}

// Catmull-Rom in five bilinear taps.
float3 bicubic(float2 uv) {
    float2 p = uv * pc_src.xy - 0.5;
    float2 f = frac(p);
    float2 tc = (floor(p) + 0.5) * pc_src.zw;
    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    float2 w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2;
    float2 t0 = tc - pc_src.zw, t3 = tc + 2.0 * pc_src.zw, t12 = tc + (w2 / w12) * pc_src.zw;
    float3 c = tap(float2(t12.x, t0.y)) * (w12.x * w0.y) + tap(float2(t0.x, t12.y)) * (w0.x * w12.y)
             + tap(t12) * (w12.x * w12.y) + tap(float2(t3.x, t12.y)) * (w3.x * w12.y)
             + tap(float2(t12.x, t3.y)) * (w12.x * w3.y);
    float ws = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return c / ws;
}

// Contrast-adaptive: weaker where the neighbourhood already has contrast, so edges do not ring.
float3 sharpen(float2 uv, float3 c) {
    float2 t = pc_src.zw;
    float3 n = tap(uv + float2(0.0, -t.y)), s = tap(uv + float2(0.0, t.y));
    float3 e = tap(uv + float2(t.x, 0.0)), w = tap(uv + float2(-t.x, 0.0));
    float3 mn = min(c, min(min(n, s), min(e, w)));
    float3 mx = max(c, max(max(n, s), max(e, w)));
    float3 amp = sqrt(saturate(min(mn, 1.0 - mx) / max(mx, 1e-4)));
    float3 wt = amp * (-1.0 / lerp(8.0, 4.5, pc_par.y));
    return saturate((c + (n + s + e + w) * wt) / (1.0 + 4.0 * wt));
}

float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
    float3 c;
    if (pc_par.x > 0.5) c = sharpen(uv, saturate(bicubic(uv)));
    else c = tap(uv);
    float k = pc_hdr.x > 0.0 ? hi_gain(uv) : 1.0;
    if (pc_par.w > 0.0) return float4(fpow(saturate(c), pc_par.z * 2.2) * (pc_par.w * k), 1.0);
    if (pc_par.w < 0.0) {
        if (k > 1.001) return float4(pq709(fpow(saturate(c), pc_par.z * 2.2) * (-pc_par.w * k)), 1.0);
        return float4(pq_lut(c), 1.0);
    }
    return float4(fpow(saturate(c), pc_par.z), 1.0);
}
