// Text and pictures from the atlas. pc_src.w is the frame's scale; under 0 it is blended in PQ, which
// is fine for text.
Texture2D font : register(t0);
SamplerState smp : register(s0);
[[vk::push_constant]] cbuffer PC { float4 pc_src; float4 pc_par; };
float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0, float4 col : COLOR0) : SV_Target {
    float4 t = font.SampleLevel(smp, uv, 0.0);
    float3 c = col.rgb * t.rgb;
    if (pc_src.w > 0.0) c = fpow(saturate(c), 2.2) * pc_src.w;
    else if (pc_src.w < 0.0) c = pq709(fpow(saturate(c), 2.2) * -pc_src.w);
    return float4(c, col.a * t.a);
}
