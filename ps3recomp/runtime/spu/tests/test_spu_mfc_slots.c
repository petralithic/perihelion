/* More contexts than a console has SPUs, each with a DMA list stalled in the same tag group:
 * acknowledging one resumes that one alone. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Guest memory. The stalled-list checks exercise actual DMA into private local stores. */
static uint8_t guest_memory[1u << 20];
uint8_t* vm_base = guest_memory;

/* The unit under test. */
#include "../spu_context.h"
#include "../spu_dma.h"
#include "../spu_helpers.h"

/* ---------------------------------------------------------------------------
 * Harness
 * -----------------------------------------------------------------------*/
static int g_pass, g_fail;

static void check(int ok, const char* what)
{
    if (ok) { g_pass++; return; }
    g_fail++;
    printf("  FAIL: %s\n", what);
}

#define CHECK(cond)  check((cond), #cond)

#define NCTX 12

int main(void)
{
    spu_context* held[NCTX];
    for (int i = 0; i < NCTX; i++) {
        held[i] = (spu_context*)calloc(1, sizeof(spu_context));
        CHECK(held[i] != NULL);
        spu_context_init(held[i], (uint32_t)i);
        uint32_t ea = 0x20000u + (uint32_t)i * 0x100u;
        memset(guest_memory + ea, i + 1, 16);
        memset(guest_memory + ea + 16, i + 0x80, 16);
        spu_ls_write32(held[i], 0x1000, 0x80000010u); /* transfer then stall */
        spu_ls_write32(held[i], 0x1004, ea);
        spu_ls_write32(held[i], 0x1008, 16);
        spu_ls_write32(held[i], 0x100C, ea + 16);
        held[i]->mfc_lsa = 0x2000;
        held[i]->mfc_eal = 0x1000;
        held[i]->mfc_size = 16;
        held[i]->mfc_tag = 3;
        spu_wrch(held[i], MFC_Cmd, spu_make_preferred_u32(MFC_GETL_CMD));
        CHECK(held[i]->ls[0x2000] == i + 1);
        CHECK(held[i]->ls[0x2010] == 0); /* tail must wait for this context's ack */
    }
    for (int i = 0; i < NCTX; i++) {
        CHECK(held[i]->mfc_busy == (1u << 3));
        CHECK(held[i]->list_stall_mask == (1u << 3));
        spu_wrch(held[i], MFC_WrListStallAck, spu_make_preferred_u32(3));
        for (unsigned n = 0; n < 16; ++n)
            CHECK(held[i]->ls[0x2010 + n] == i + 0x80);
        CHECK(!held[i]->mfc_busy);
        CHECK(held[i]->list_stall_mask == 0);
        for (int j = i + 1; j < NCTX; j++)
            CHECK(held[j]->mfc_busy == (1u << 3));
    }
    for (int i = 0; i < NCTX; i++) free(held[i]);
    printf("stalled lists: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}

/* ---------------------------------------------------------------------------
 * The runtime beyond the SPU channel layer, stubbed. These are what
 * it reaches for outside its own subsystem: the lv2 mailbox
 * delivery hook's owner, the PPU's reservation and watch helpers, and the
 * title-specific SPURS hooks. None of them is on the path this test drives.
 * -----------------------------------------------------------------------*/
void ppu_resv_break_store(uint64_t ea)                 { (void)ea; }
void ps3_ww_report_inline(uint32_t a, uint64_t v, int w)
{
    (void)a; (void)v; (void)w;
}
uint32_t g_ww_lo = 0xFFFFFFFFu, g_ww_hi = 0;
int      g_resv_store_active = 0;

void (*g_spurs_kernel_hook)(uint32_t) = 0;
uint32_t g_ydkj_spurs_ctx_ea = 0;
uint32_t g_ydkj_real_spurs_ea = 0;
uint32_t g_ydkj_real_taskset_ea = 0;
uint32_t g_ydkj_real_taskid = 0;
void ydkj_wake_all_event_flags(void)                   { }
void spurs_pm_build_context(spu_context* c, uint32_t a, uint32_t b, uint32_t d)
{
    (void)c; (void)a; (void)b; (void)d;
}

/* Loader diagnostics and worker publication are outside this fixture. */
uint32_t g_spu_image_src_ea, g_spu_image_ls_start, g_spu_image_span;
