// The overlay's vertices, in the target's pixels (pc_src.xy: 2 over its size).
[[vk::push_constant]] cbuffer PC { float4 pc_src; float4 pc_par; };
struct VSIn { float2 pos : POSITION; float2 uv : TEXCOORD0; float4 col : COLOR0; };
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; float4 col : COLOR0; };
VSOut main(VSIn i) {
    VSOut o;
    o.pos = float4(i.pos.x * pc_src.x - 1.0, 1.0 - i.pos.y * pc_src.y, 0.0, 1.0);
    o.uv = i.uv; o.col = i.col;
    return o;
}
