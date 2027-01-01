struct PSInput {
    float4 position : SV_POSITION; float4 col0 : COLOR0; float4 col1 : COLOR1;
    float4 fog : FOG;
    float4 tc0:TEXCOORD0; float4 tc1:TEXCOORD1; float4 tc2:TEXCOORD2; float4 tc3:TEXCOORD3;
    float4 tc4:TEXCOORD4; float4 tc5:TEXCOORD5; float4 tc6:TEXCOORD6; float4 tc7:TEXCOORD7;
};
Texture2D    rsx_tex[16] : register(t0);
SamplerState rsx_samp[16] : register(s0);
cbuffer PSConstants : register(b1) {
    float4 fp_constants[1];
    float4 fp_alpha;
};
float4 main(PSInput input) : SV_TARGET {
    float2 sz; rsx_tex[0].GetDimensions(sz.x, sz.y);
    float d = rsx_tex[0].Load(int3(int2(input.position.xy * fp_constants[0].xy * sz), 0)).r;
    uint z = min((uint)round(saturate(d) * 16777215.0), 16777215u);
    return float4((float)((z >> 8) & 255u), (float)(z & 255u), 0.0,
                  (float)((z >> 16) & 255u)) / 255.0;
}
