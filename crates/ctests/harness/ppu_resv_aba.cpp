/* lwarx/stwcx. against ABA, through the lifter's own emission and the runtime's own
 * store-conditional. A Treiber stack in guest memory: four threads pop two nodes and push
 * them back in the other order, so the head keeps returning to values it held before (the
 * ABA pattern the reservation break exists for). Every pop takes its node with an atomic
 * flag; a node owned twice means a stale stwcx. went through.
 *
 * The test fills in LWARX and STWCX from the Rust lifter (Tr::op); ppu_resv_publish is its header's
 * and the store-conditional crates/runtime's ppu/reserve.rs. TEST_WINDOW widens the race.
 * LATE_PUBLISH and LATE_PUSH are the old (load, then publish) lwarx of the negative control. */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PPU_NO_INLINE_LOADS
#include "ppu_recomp.h"

static uint8_t g_mem[1u << 18];
extern "C" {
uint8_t* vm_base = g_mem;
/* The lifted game's table: not here. */
extern const func_entry function_table[] = {{0, nullptr, nullptr}};
extern const uint64_t function_table_count = 0;
void ppu_resv_register(ppu_context*);
void ps3_indirect_call(ppu_context*);
void ppu_register_function(uint64_t addr, void (*fn)(ppu_context*));
void ppu_resv_break_line(uint32_t);
}

static volatile int g_window;
#define TEST_WINDOW() do { for (int w_ = 0; w_ < g_window; w_++) __asm__ volatile("" ::: "memory"); } while (0)

#define HEAD   0x20100u
#define NODE0  0x21000u
#define NODES  64
#define THREADS 4
#define ROUNDS 200000
static int g_owned[NODES];
static long g_double;

static int lwarx_stwcx_pop(ppu_context* ctx, uint32_t* out)
{
    for (;;) {
        ctx->gpr[4] = HEAD;
        LWARX
        if (!ctx->gpr[3]) return 0;
        ctx->gpr[5] = vm_read32(ctx->gpr[3]);          /* next */
        LATE_PUBLISH
        STWCX
        if (ctx->cr >> 29 & 1) { *out = (uint32_t)ctx->gpr[3]; return 1; }
    }
}
static void lwarx_stwcx_push(ppu_context* ctx, uint32_t node)
{
    for (;;) {
        ctx->gpr[4] = HEAD;
        LWARX
        LATE_PUSH
        vm_write32(node, (uint32_t)ctx->gpr[3]);
        ctx->gpr[5] = node;
        STWCX
        if (ctx->cr >> 29 & 1) return;
    }
}
static void own(uint32_t node)
{
    if (__atomic_exchange_n(&g_owned[(node - NODE0) / 16], 1, __ATOMIC_SEQ_CST))
        __atomic_fetch_add(&g_double, 1, __ATOMIC_RELAXED);
}
static void release(uint32_t node) { __atomic_store_n(&g_owned[(node - NODE0) / 16], 0, __ATOMIC_SEQ_CST); }

static ppu_context g_ctx[THREADS];
static void guest_main(ppu_context* ctx)
{
    for (int r = 0; r < ROUNDS; r++) {
        uint32_t a, b;
        if (!lwarx_stwcx_pop(ctx, &a)) continue;
        own(a);
        if (!lwarx_stwcx_pop(ctx, &b)) { release(a); lwarx_stwcx_push(ctx, a); continue; }
        own(b);
        release(a); lwarx_stwcx_push(ctx, a);   /* a goes back first: the head returns to a */
        release(b); lwarx_stwcx_push(ctx, b);
    }
}
#define ENTRY 0x30000u
static void* worker(void* arg)
{
    ppu_context* ctx = &g_ctx[(long)arg];
    ppu_resv_register(ctx);
    ctx->ctr = ENTRY;
    ps3_indirect_call(ctx);   /* makes ctx this thread's context, as a guest thread's start does */
    return NULL;
}
/* An SPU's write to a line breaks a reservation in it. */
static int line_break(void)
{
    static ppu_context c;
    ppu_resv_register(&c);
    ppu_resv_publish(&c, 0x22008);
    ppu_resv_break_line(0x22040);
    return c.reserve_addr != 0x22008;
}

int main(void)
{
    for (int i = 0; i < NODES; i++)
        vm_write32(NODE0 + 16u * i, i + 1 < NODES ? NODE0 + 16u * (i + 1) : 0);
    vm_write32(HEAD, NODE0);
    if (!line_break()) { printf("aba: ppu_resv_break_line did nothing\n"); return 1; }
    ppu_register_function(ENTRY, guest_main);
    g_window = 200;
    pthread_t th[THREADS];
    for (long t = 0; t < THREADS; t++) pthread_create(&th[t], NULL, worker, (void*)t);
    for (long t = 0; t < THREADS; t++) pthread_join(th[t], NULL);
    int n = 0;
    for (uint32_t p = vm_read32(HEAD); p && n <= NODES; p = vm_read32(p)) n++;
    printf("aba: %d threads x %d rounds, %ld nodes owned twice, %d of %d nodes on the stack after\n",
           THREADS, ROUNDS, g_double, n, NODES);
    return (g_double || n != NODES) ? 1 : 0;
}
