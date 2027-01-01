struct VSInput {
    float4 a0:ATTR0;  float4 a1:ATTR1;  float4 a2:ATTR2;  float4 a3:ATTR3;
    float4 a4:ATTR4;  float4 a5:ATTR5;  float4 a6:ATTR6;  float4 a7:ATTR7;
    float4 a8:ATTR8;  float4 a9:ATTR9;  float4 a10:ATTR10; float4 a11:ATTR11;
    float4 a12:ATTR12; float4 a13:ATTR13; float4 a14:ATTR14; float4 a15:ATTR15;
};
struct VSOutput {
    float4 pos:SV_Position; float4 col0:COLOR0; float4 col1:COLOR1;
    float4 fog:FOG;
    float4 t0:TEXCOORD0; float4 t1:TEXCOORD1; float4 t2:TEXCOORD2; float4 t3:TEXCOORD3;
    float4 t4:TEXCOORD4; float4 t5:TEXCOORD5; float4 t6:TEXCOORD6; float4 t7:TEXCOORD7;
    float4 t8:TEXCOORD8; float4 t9:TEXCOORD9;
};
cbuffer VPConst : register(b0) {
    float4 vp_c[512];
    float4 vp_posscale;
    float4 vp_posoffset;
};
VSOutput main(VSInput input) {
    float4 _p = float4(dot(vp_c[0], input.a0), dot(vp_c[1], input.a0),
                       dot(vp_c[2], input.a0), dot(vp_c[3], input.a0));
    float _m = dot(abs(vp_c[0]), 1.0) + dot(abs(vp_c[1]), 1.0)
             + dot(abs(vp_c[2]), 1.0) + dot(abs(vp_c[3]), 1.0);
    if (_m == 0.0) _p = input.a0;
    VSOutput Out;
    Out.pos = float4(_p.xyz * vp_posscale.xyz + _p.w * vp_posoffset.xyz, _p.w);
    Out.col0 = input.a3; Out.col1 = float4(0,0,0,1); Out.fog = (float4)0;
    Out.t0 = input.a8; Out.t1 = (float4)0; Out.t2 = (float4)0; Out.t3 = (float4)0;
    Out.t4 = (float4)0; Out.t5 = (float4)0; Out.t6 = (float4)0; Out.t7 = (float4)0;
    Out.t8 = (float4)0; Out.t9 = (float4)0;
    return Out;
}
