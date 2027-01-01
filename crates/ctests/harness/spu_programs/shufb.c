/* PPU side of the `shufb` program (tests/spu_programs.rs). */
#include "spu_recomp.h"
#include "spu_helpers.h"
#include <stdio.h>
#include <stdint.h>

uint8_t* vm_base = 0;
static uint32_t g_out = 0;
static int g_wrote = 0;

u128 program_rdch(spu_context* ctx, uint32_t ch) { (void)ctx; (void)ch; return spu_zero(); }
uint32_t program_rchcnt(spu_context* ctx, uint32_t ch) { (void)ctx; (void)ch; return 1; }
/* Lifted MFC parameter writes go through program_wrch, not inline into ctx. */
int g_program_chhist_wr = 1;
void program_wrch(spu_context* ctx, uint32_t channel, u128 value) {
    (void)ctx;
    if (channel == SPU_WrOutMbox) { g_out = value._u32[0]; g_wrote = 1; }
}
void program_indirect_branch(spu_context* ctx) {
    (void)ctx; fprintf(stderr, "FAIL: unexpected indirect branch\n");
}
void program_register_function(uint32_t addr, void (*fn)(spu_context*)) { (void)addr; (void)fn; }

/* stop/halt hooks required by current lifter output */
void program_stop(spu_context* ctx) { (void)ctx; }
void program_halt(spu_context* ctx) { (void)ctx; }

int main(void) {
    spu_context ctx;
    spu_context_init(&ctx, 0);
    spu_func_00000000(&ctx);

    const uint32_t kExpected = 0xFF80FF80u;
    if (!g_wrote)            { printf("FAIL: no wrch\n"); return 1; }
    if (g_out != kExpected)  { printf("FAIL: out = 0x%08X (expected 0x%08X)\n", g_out, kExpected); return 1; }
    printf("OK: shufb special-selector word = 0x%08X\n", g_out);
    return 0;
}
