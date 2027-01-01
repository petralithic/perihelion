/* Runs the `moved_call` modules (tests/spu_programs.rs) with the runtime's own code lookup: both are
 * registered as code that can be anywhere and put away from where they were lifted. */
#include "spu_context.h"
#include "spu_helpers.h"
#include "moved_code.h"
#include <stdio.h>
#include <string.h>

uint8_t* vm_base = 0;

void a_spu_recomp_register(void);
void b_spu_recomp_register(void);
void spu_begin_image(int image);
void spu_register_overlay_image(int image, uint32_t base, const uint8_t* bytes, uint32_t size);
void spu_mark_overlay_relocatable(int image);
int spu_run_with_halt(void (*entry)(spu_context*), spu_context* ctx);

enum { A = 5, B = 6, A_AT = 0x5000, B_AT = 0x8000, BACK = 0x200 };

static int g_came_back = 0;
static uint32_t g_result = 0;

void program_indirect_branch(spu_context* ctx) { spu_indirect_branch(ctx); }

/* The caller of the first module: its frame has to be there still when the module returns. */
static void start(spu_context* ctx) {
    ctx->gpr[0] = spu_link(BACK);
    ctx->pc = A_AT;
    ctx->host_depth++;
    spu_call_indirect(ctx);
    spu_drain_call(ctx, BACK);
    ctx->host_depth--;
    g_came_back++;
    g_result = ctx->gpr[3]._u32[0];
}

int main(void) {
    static spu_context ctx;
    spu_begin_image(A); a_spu_recomp_register();
    spu_register_overlay_image(A, 0x4000, a_code, sizeof a_code); spu_mark_overlay_relocatable(A);
    spu_begin_image(B); b_spu_recomp_register();
    spu_register_overlay_image(B, 0x6000, b_code, sizeof b_code); spu_mark_overlay_relocatable(B);
    spu_begin_image(0);

    spu_context_init(&ctx, 0);
    ctx.image_id = 1;
    memcpy(SPU_LS_BASE(&ctx) + A_AT, a_code, sizeof a_code);
    memcpy(SPU_LS_BASE(&ctx) + B_AT, b_code, sizeof b_code);
    ctx.gpr[1] = spu_link(0x3F000);
    ctx.gpr[3] = spu_link(1);
    ctx.gpr[5] = spu_link(B_AT);
    spu_run_with_halt(start, &ctx);

    if (g_came_back != 1) { printf("FAIL: the call never came back to its caller (pc 0x%05X)\n", ctx.pc); return 1; }
    if (g_result != 102) { printf("FAIL: result %u (expected 102)\n", g_result); return 1; }
    printf("OK: a moved module called another and came back\n");
    return 0;
}
