/* The NEON and SSE floating-point helpers in ppu_vmx.h (vaddfp, vsubfp, vmaddfp, vnmsubfp, vmaxfp,
 * vminfp, vrefp, vrsqrtefp, vrfin/z/p/m, vcfux, vcfsx, vctsxs, vctuxs) must be bit-identical
 * to their scalar references for every input, VSCR[SAT] included, with VSCR[NJ] on and off:
 * random words, ordinary floats, zeros of both signs, denormals, infinities, quiet and
 * signalling NaNs, halves (rounding ties), conversion bounds, equal operands and values
 * whose fused result is an exact zero. ARM64, and x86-64 with SSE4.1 and FMA
 * (elsewhere both names are the reference). Build: cc -O2 [-arch x86_64 -mavx2 -mfma] -I..
 * test_vmx_neon.c -o t && ./t */
#include "../ppu_vmx.h"
#include <stdio.h>

static uint64_t s_rng = 0x2545F4914F6CDD1Dull;
static uint32_t rnd32(void) { s_rng ^= s_rng << 13; s_rng ^= s_rng >> 7; s_rng ^= s_rng << 17; return (uint32_t)(s_rng >> 16); }
static uint32_t rnd_word(void)
{
    static const uint32_t special[] = { 0, 0x80000000u, 0x00000001u, 0x807FFFFFu, 0x00800000u, 0x7F7FFFFFu, 0xFF7FFFFFu,
                                        0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00001u, 0x7F800001u, 0xFFA00000u,
                                        0x3F800000u, 0xBF800000u, 0x40000000u, 0x3F000000u, 0xBF000000u,
                                        0x3FC00000u, 0x40200000u, 0x4F800000u, 0x4F7FFFFFu, 0xCF000000u, 0xCF000001u,
                                        0x4F000000u, 0x4EFFFFFFu, 0xBF7FFFFFu, 0x7FFFFFFFu, 0xFFFFFFFFu };
    switch (rnd32() % 7) {
    case 0: return special[rnd32() % (sizeof special / sizeof special[0])];
    case 1: return rnd32();
    case 2: return (rnd32() & 0x807FFFFFu);                               /* denormal or zero */
    case 3: return (rnd32() & 0x80000000u) | ((100u + rnd32() % 56u) << 23) | (rnd32() & 0x7FFFFFu);   /* near 1 */
    case 4: return (rnd32() & 0x80000000u) | ((120u + rnd32() % 40u) << 23) | (rnd32() & 0x7FC000u);   /* halves: ties */
    default: return (rnd32() & 0x80000000u) | ((1u + rnd32() % 254u) << 23) | (rnd32() & 0x7FFFFFu);
    }
}
static void put(uint8_t* v, int i, uint32_t x) { vmx_sw(v, i, x); }

#if (defined(__aarch64__) && defined(__ARM_NEON) || defined(VMX_SSE)) && !defined(VMX_SCALAR)
#define CHECK3(op, ...) do { uint8_t g[16], w[16]; op(g, __VA_ARGS__); op##_ref(w, __VA_ARGS__); \
    if (memcmp(g, w, 16)) { if (bad++ < 10) printf(#op " mismatch vscr=%08x a=%08x b=%08x got=%08x want=%08x\n", \
        vscr, vmx_w(a, 0), vmx_w(b, 0), vmx_w(g, 0), vmx_w(w, 0)); } } while (0)
#define CHECK1(op, ...) do { uint8_t g[16], w[16]; op(g, __VA_ARGS__); op##_ref(w, __VA_ARGS__); \
    if (memcmp(g, w, 16)) { if (bad++ < 10) printf(#op " mismatch vscr=%08x b=%08x got=%08x want=%08x\n", \
        vscr, vmx_w(b, 0), vmx_w(g, 0), vmx_w(w, 0)); } } while (0)
#define CHECKS(op) do { uint8_t g[16], w[16]; uint32_t s1 = vscr, s2 = vscr; op(g, b, u, &s1); op##_ref(w, b, u, &s2); \
    if (memcmp(g, w, 16) || s1 != s2) { if (bad++ < 10) printf(#op " mismatch u=%u b=%08x got=%08x want=%08x sat %x/%x\n", \
        u, vmx_w(b, 0), vmx_w(g, 0), vmx_w(w, 0), s1, s2); } } while (0)
#endif

int main(void)
{
#if !((defined(__aarch64__) && defined(__ARM_NEON) || defined(VMX_SSE)) && !defined(VMX_SCALAR))
    puts("test_vmx_neon: no vector form on this target, nothing to compare");
    return 0;
#else
    long bad = 0;
    for (long it = 0; it < 4000000; it++) {
        uint8_t a[16], b[16], c[16];
        for (int i = 0; i < 4; i++) { put(a, i, rnd_word()); put(b, i, rnd_word()); put(c, i, rnd_word()); }
        if ((it & 7) == 0) {   /* a*c == b exactly: the fused results are exact zeros */
            for (int i = 0; i < 4; i++) { float x = (float)(int)(rnd32() % 2001) - 1000.f, z = (float)(int)(rnd32() % 2001) - 1000.f;
                float y = x * z; uint32_t u; memcpy(&u, &x, 4); put(a, i, u); memcpy(&u, &z, 4); put(c, i, u);
                memcpy(&u, &y, 4); put(b, i, (rnd32() & 1) ? u : u ^ 0x80000000u); }
        }
        const uint32_t vscr = (it & 1) ? VMX_NJ : 0u;
        CHECK3(vmx_vaddfp, a, b, vscr);
        CHECK3(vmx_vsubfp, a, b, vscr);
        CHECK3(vmx_vmaddfp, a, b, c, vscr);
        CHECK3(vmx_vnmsubfp, a, b, c, vscr);
        CHECK3(vmx_vmaxfp, a, b, vscr);
        CHECK3(vmx_vminfp, a, b, vscr);
        CHECK3(vmx_vmaxfp, a, a, vscr);
        CHECK3(vmx_vminfp, a, a, vscr);
        CHECK1(vmx_vrefp, b, vscr);
        CHECK1(vmx_vrsqrtefp, b, vscr);
        CHECK1(vmx_vrfin, b, vscr);
        CHECK1(vmx_vrfiz, b, vscr);
        CHECK1(vmx_vrfip, b, vscr);
        CHECK1(vmx_vrfim, b, vscr);
        const unsigned u = rnd32() % 40;   /* the lifted code passes 5 bits; the helpers mask */
        CHECK1(vmx_vcfux, b, u);
        CHECK1(vmx_vcfsx, b, u);
        CHECKS(vmx_vctsxs);
        CHECKS(vmx_vctuxs);
    }
    printf("test_vmx_neon: %ld mismatches\n", bad);
    return bad != 0;
#endif
}
