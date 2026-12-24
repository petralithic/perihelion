/* lwarx/stwcx. against ABA, through the lifter's own emission and the runtime's own
 * store-conditional. A Treiber stack in guest memory: four threads pop two nodes and push
 * them back in the other order, so the head keeps returning to values it held before (the
 * ABA pattern the reservation break exists for). Every pop takes its node with an atomic
 * flag; a node owned twice means a stale stwcx. went through.
 *
 * The test fills in LWARX and STWCX from the Rust lifter (Tr::op), PRODUCTION from
 * runtime/ppu/ppu_loader.cpp's reservation helpers and ppu_stwcx32, and PUBLISH from the
 * lifter's header preamble. TEST_WINDOW widens the race. LATE_PUBLISH and LATE_PUSH are the
 * old (load, then publish) lwarx of the negative control. */
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef long LONG;
#define _InterlockedExchange(p, v) __atomic_exchange_n((p), (v), __ATOMIC_SEQ_CST)
#define YieldProcessor() __asm__ volatile("" ::: "memory")
#define SwitchToThread() sched_yield()
#define PS3_LOG_FIRST(n, max) ((n)++ < (max))

typedef struct ppu_context {
    uint64_t gpr[32];
    uint32_t cr, xer;
    uint64_t lr, thread_id;
    uint64_t reserve_addr, reserve_value;
    int reserve_valid;
} ppu_context;

static uint8_t g_mem[1u << 16];
static uint8_t* vm_base = g_mem;
static uint32_t vm_read32(uint64_t a) { uint32_t v; memcpy(&v, g_mem + a, 4); return __builtin_bswap32(v); }
static void vm_write32(uint64_t a, uint32_t v) { v = __builtin_bswap32(v); memcpy(g_mem + a, &v, 4); }

static __thread ppu_context* g_active_ctx;
static unsigned long g_ppu_coh_stores;
static int  spu_coh_is_reserved(uint32_t a) { (void)a; return 0; }
static void spu_lockline_lock(void) {}
static void spu_lockline_unlock(void) {}
static void spu_coh_notify_write(uint32_t a) { (void)a; }
static void spu_coh_soft_enter(uint32_t a, uint32_t n) { (void)a; (void)n; }
static int g_aph_ring_on;
static void aph_ring_note(int k, uint32_t t, uint32_t lr, uint32_t a, int x) { (void)k; (void)t; (void)lr; (void)a; (void)x; }

static volatile int g_window;
#define TEST_WINDOW() do { for (int w_ = 0; w_ < g_window; w_++) __asm__ volatile("" ::: "memory"); } while (0)

/* PUBLISH */
/* PRODUCTION */

#define HEAD   0x100u
#define NODE0  0x1000u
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
static void* worker(void* arg)
{
    ppu_context* ctx = &g_ctx[(long)arg];
    g_active_ctx = ctx;
    for (int r = 0; r < ROUNDS; r++) {
        uint32_t a, b;
        if (!lwarx_stwcx_pop(ctx, &a)) continue;
        own(a);
        if (!lwarx_stwcx_pop(ctx, &b)) { release(a); lwarx_stwcx_push(ctx, a); continue; }
        own(b);
        release(a); lwarx_stwcx_push(ctx, a);   /* a goes back first: the head returns to a */
        release(b); lwarx_stwcx_push(ctx, b);
    }
    return NULL;
}

int main(void)
{
    for (int i = 0; i < NODES; i++)
        vm_write32(NODE0 + 16u * i, i + 1 < NODES ? NODE0 + 16u * (i + 1) : 0);
    vm_write32(HEAD, NODE0);
    for (long t = 0; t < THREADS; t++) { g_resv_ctxs[t] = &g_ctx[t]; }
    g_resv_ctx_n = THREADS;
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
