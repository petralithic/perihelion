/*
 * HLSL -> SPIR-V through glslang (crates/runtime/src/rsx/glslang.rs): each stage gives SPIR-V, the same text
 * gives other words for another stage, and a text that does not parse says so. The cache in front
 * of it is Rust, with its own tests (crates/runtime/src/rsx/shader_cache.rs).
 */
#include "../rsx_shader_spirv.h"
#include <stdio.h>
#include <string.h>

typedef struct { u32 words[4096], count; } Program;

static int g_failed;

static void check(const char* what, int ok)
{
    printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) g_failed++;
}

static int translate(const char* hlsl, int stage, Program* p)
{
    char log[512] = "";
    p->count = 0;
    const int r = rsx_hlsl_to_spirv(hlsl, stage, p->words, 4096, &p->count, log, sizeof log);
    if (r) printf("       (%s)\n", log);
    return r;
}

static int spirv(const Program* p) { return p->count > 5 && p->words[0] == 0x07230203u; }

int main(void)
{
    static Program a, b;
    static const char kVS[] =
        "struct VOut { float4 pos : SV_Position; float4 col : COLOR0; };\n"
        "VOut main(float4 p : ATTR0, float4 c : ATTR3) {\n"
        "    VOut o; o.pos = p; o.col = c; return o;\n"
        "}\n";
    static const char kBoth[] = "float4 main() : SV_Target0 { return float4(1, 0, 0, 1); }\n";
    static const char kCS[] =
        "RWStructuredBuffer<uint> o : register(u0);\n"
        "[numthreads(8, 1, 1)] void main(uint3 i : SV_DispatchThreadID) { o[i.x] = i.x; }\n";

    if (!rsx_hlsl_to_spirv_available()) {
        printf("[FAIL] built without glslang\n");
        return 1;
    }
    check("a vertex program", translate(kVS, RSX_SHADER_STAGE_VERTEX, &a) == 0 && spirv(&a));
    check("a compute program", translate(kCS, RSX_SHADER_STAGE_SPIRV_COMPUTE, &a) == 0 && spirv(&a));
    check("one text as a vertex program", translate(kBoth, RSX_SHADER_STAGE_VERTEX, &a) == 0 && spirv(&a));
    check("... and as a fragment program", translate(kBoth, RSX_SHADER_STAGE_FRAGMENT, &b) == 0 && spirv(&b));
    check("... are other words", a.count != b.count || memcmp(a.words, b.words, a.count * 4u) != 0);
    check("a broken text does not parse", translate("float4 main( {", RSX_SHADER_STAGE_FRAGMENT, &a) == -1);
    return g_failed != 0;
}
