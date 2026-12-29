/* PPU side of the `taskset` program (tests/spu_programs.rs): runs the lifted task body once per
 * work item, each time in a fresh context, and checks every result and completion event. */
#include "spu_recomp.h"
#include "spu_helpers.h"
#include "spu_dma.h"
#include <stdio.h>
#include <stdint.h>
#include <string.h>

typedef struct { uint64_t source, data1; } ev_t;
typedef struct { ev_t buf[16]; int head, tail, count, active; } ev_queue;
static int evq_push(ev_queue* q, uint64_t s, uint64_t d1) {
    if (!q->active || q->count == 16) return -1;
    q->buf[q->tail].source = s; q->buf[q->tail].data1 = d1;
    q->tail = (q->tail + 1) % 16; q->count++; return 0;
}
static int evq_receive(ev_queue* q, ev_t* o) {
    if (!q->active || q->count == 0) return -1;
    *o = q->buf[q->head]; q->head = (q->head + 1) % 16; q->count--; return 0;
}

#include "main_memory.h"
static ev_queue g_taskset_evq;     /* taskset completion event queue */

#define WORK_EA   (MAIN + 0x180)            /* SPU task input slot  */
#define RESULT_EA (MAIN + 0x1C0)            /* SPU task output slot */
#define EV_SOURCE_SPU_GROUP 0x7ULL

u128 spu_rdch(spu_context* ctx, uint32_t ch) { (void)ctx; (void)ch; return spu_zero(); }
uint32_t spu_rchcnt(spu_context* ctx, uint32_t ch) { (void)ctx; (void)ch; return 1; }
/* Lifted MFC parameter writes go through this spu_wrch, not inline into ctx. */
int g_spu_chhist_wr = 1;
void spu_wrch(spu_context* ctx, uint32_t channel, u128 value) {
    if (channel == SPU_WrOutIntrMbox) { evq_push(&g_taskset_evq, EV_SOURCE_SPU_GROUP, value._u32[0]); return; }
    mfc_channel_write(&g_mfc, ctx, channel, value._u32[0]);
}
void spu_indirect_branch(spu_context* ctx) { (void)ctx; fprintf(stderr, "FAIL: unexpected indirect branch\n"); }
void spu_register_function(uint32_t addr, void (*fn)(spu_context*)) { (void)addr; (void)fn; }

static uint32_t be32(const uint8_t* p) {
    return ((uint32_t)p[0]<<24)|((uint32_t)p[1]<<16)|((uint32_t)p[2]<<8)|(uint32_t)p[3];
}
static void wbe32(uint8_t* p, uint32_t v) { p[0]=v>>24; p[1]=v>>16; p[2]=v>>8; p[3]=v; }

/* stop/halt hooks required by current lifter output */
void spu_stop(spu_context* ctx) { (void)ctx; }
void spu_halt(spu_context* ctx) { (void)ctx; }

int main(void) {
    const uint32_t kWork[3] = { 0x1111AAAA, 0x2222BBBB, 0x3333CCCC };
    int ok = 1;
    g_taskset_evq.active = 1;
    for (int i = 0; i < 3; i++) {
        memset(&g_mem[WORK_EA], 0, 16);
        wbe32(&g_mem[WORK_EA], kWork[i]);
        spu_context ctx; spu_context_init(&ctx, 0);
        mfc_engine_init(&g_mfc);
        spu_func_00000000(&ctx);
        uint32_t result = be32(&g_mem[RESULT_EA]);
        ev_t e;
        int event = evq_receive(&g_taskset_evq, &e) == 0
                    && e.source == EV_SOURCE_SPU_GROUP && e.data1 == 0x7A5C;
        int good = result == kWork[i] && event;
        printf("  [ITEM %d] result = 0x%08X (expected 0x%08X)  event=%d  %s\n",
               i, result, kWork[i], event, good ? "OK" : "FAIL");
        ok &= good;
    }
    ok &= g_taskset_evq.count == 0;   /* one event per item */
    return ok ? 0 : 1;
}
