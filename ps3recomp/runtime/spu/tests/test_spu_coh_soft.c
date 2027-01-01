/*
 * Soft lines (runtime/spu/spu_coherency.c, "Soft lines").
 *
 * A title marks a few 16-byte quads of a line; PPU stores into those quads
 * take the lock-line lock and reach g_coh_write_hook, the line's other stores
 * are plain. The first SPU reservation hardens the line, and from then on it
 * behaves like any reserved line. Checked here through the real store path
 * (ppu_memory.h's vm_write*), including the hardening handshake against a
 * thread storing into the line the whole time.
 *
 * Exit code: 0 if all passed, 1 if any failed.
 */
/* Widen the window between a soft store's checks and its store, so the
 * handshake test below races for real (without the drain it fails). */
static volatile int g_window_spin;
#define SPU_COH_SOFT_WINDOW() do { for (int i_ = 0; i_ < g_window_spin; i_++) __asm__ volatile("" ::: "memory"); } while (0)
static volatile int g_fast_spin;
#define SPU_COH_FAST_WINDOW() do { for (int i_ = 0; i_ < g_fast_spin; i_++) __asm__ volatile("" ::: "memory"); } while (0)
#include "spu_coherency.h"
extern void (*g_coh_write_hook)(uint32_t);
extern unsigned long g_spu_coh_writes, g_spu_lr_raise, g_spu_coh_lines;
#include "../../ppu/ppu_memory.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static uint8_t g_guest_mem[1u << 22];
uint8_t* vm_base = g_guest_mem;
uint32_t g_ww_lo = 0xFFFFFFFFu, g_ww_hi = 0;
int      g_resv_store_active = 0;
void ppu_resv_break_store(uint64_t ea) { (void)ea; }
void ps3_ww_report_inline(uint32_t addr, uint64_t val, int width) { (void)addr; (void)val; (void)width; }
/* The runtime wakes each context whose reservation it ends, and counts them. */
static unsigned long g_raised;
#define g_wakes (g_spu_lr_raise - g_raised)

static int g_pass, g_fail;
static const char* g_current = "(none)";
#define TEST(name) g_current = (name)
#define CHECK(cond) do { if (cond) g_pass++; else { g_fail++; \
    fprintf(stderr, "FAIL: %s\n  at %s:%d: %s\n", g_current, __FILE__, __LINE__, #cond); } } while (0)

/* The title's write hook: every locked PPU store into a marked line. */
static unsigned long g_hooked;
static uint32_t g_hook_last;
static void count_hook(uint32_t ea) { g_hooked++; g_hook_last = ea; }

static spu_context g_spu;

static void soft_mark(uint32_t ea, uint32_t n) { spu_lockline_lock(); spu_coh_soft_mark(ea, n); spu_lockline_unlock(); }
static void soft_unmark(uint32_t ea, uint32_t n) { spu_lockline_lock(); spu_coh_soft_unmark(ea, n); spu_lockline_unlock(); }
static void getllar(spu_context* ctx, uint32_t ea)
{
    spu_lockline_lock();
    spu_coh_reserve(ctx, ea & ~127u);
    ctx->resv_ea = ea & ~127u;
    ctx->resv_valid = 1;
    spu_lockline_unlock();
}

#define LINE_S 0x00100000u   /* soft */
#define LINE_H 0x00100200u   /* hard */
#define LINE_U 0x00100400u   /* soft, then unmarked */

static void test_soft_line(void)
{
    g_coh_write_hook = count_hook;
    soft_mark(LINE_S + 0x10, 16);

    TEST("a soft-marked line is marked for the inline test, and not hard");
    CHECK(spu_coh_line_reserved(LINE_S + 0x40));
    CHECK(!spu_coh_is_hard(LINE_S));

    TEST("a store outside the marked quad is plain: stored, no lock, no hook");
    unsigned long soft0 = g_ppu_coh_soft_stores, hooked0 = g_hooked, writes0 = g_spu_coh_writes;
    vm_write32(LINE_S + 0x00, 0x01020304u);
    vm_write16(LINE_S + 0x0E, 0x0506u);
    vm_write64(LINE_S + 0x20, 0x1122334455667788ull);
    vm_write8(LINE_S + 0x7F, 0x99u);
    CHECK(vm_read32(LINE_S + 0x00) == 0x01020304u);
    CHECK(vm_read16(LINE_S + 0x0E) == 0x0506u);
    CHECK(vm_read64(LINE_S + 0x20) == 0x1122334455667788ull);
    CHECK(vm_read8(LINE_S + 0x7F) == 0x99u);
    CHECK(g_ppu_coh_soft_stores == soft0 + 4);
    CHECK(g_hooked == hooked0);
    CHECK(g_spu_coh_writes == writes0);

    TEST("every store into the marked quad takes the lock and reaches the hook");
    vm_write32(LINE_S + 0x10, 1u);
    vm_write16(LINE_S + 0x18, 2u);
    vm_write8(LINE_S + 0x1F, 3u);
    CHECK(g_hooked == hooked0 + 3);
    CHECK(g_hook_last == LINE_S + 0x1F);
    CHECK(g_ppu_coh_soft_stores == soft0 + 4);
    CHECK(vm_read32(LINE_S + 0x10) == 1u && vm_read16(LINE_S + 0x18) == 2u && vm_read8(LINE_S + 0x1F) == 3u);

    TEST("a store that overlaps the quad from outside takes the lock");
    vm_write64(LINE_S + 0x0C, 0x0A0B0C0D0E0F1011ull);
    CHECK(g_hooked == hooked0 + 4);

    TEST("a second quad marked in the same line joins the first");
    soft_mark(LINE_S + 0x50, 16);
    vm_write32(LINE_S + 0x54, 7u);
    CHECK(g_hooked == hooked0 + 5);
    vm_write32(LINE_S + 0x10, 8u);
    CHECK(g_hooked == hooked0 + 6);
    soft_unmark(LINE_S + 0x50, 16);
    vm_write32(LINE_S + 0x54, 9u);
    CHECK(g_hooked == hooked0 + 6);
    CHECK(spu_coh_line_reserved(LINE_S));

    TEST("a GETLLAR fast path refuses a soft line");
    spu_context_init(&g_spu, 0);
    getllar(&g_spu, LINE_H);   /* lists g_spu as a holder */
    CHECK(spu_coh_reserve_fast(&g_spu, LINE_H) == 1);
    CHECK(spu_coh_reserve_fast(&g_spu, LINE_S) == 0);
}

static void test_harden(void)
{
    TEST("an SPU reservation hardens a soft line: every store locked and notifying");
    spu_context_init(&g_spu, 0);
    g_raised = g_spu_lr_raise;
    getllar(&g_spu, LINE_S);
    CHECK(spu_coh_is_hard(LINE_S));
    unsigned long soft0 = g_ppu_coh_soft_stores, hooked0 = g_hooked;
    vm_write32(LINE_S + 0x40, 0x12345678u);
    CHECK(g_ppu_coh_soft_stores == soft0);
    CHECK(g_hooked == hooked0 + 1);
    CHECK((g_spu.event_status & SPU_EVENT_LR) && !g_spu.resv_valid && g_wakes == 1);

    TEST("soft marking a hard line keeps it hard, and so does unmarking");
    soft_mark(LINE_H + 0x10, 16);
    CHECK(spu_coh_is_hard(LINE_H));
    soft_unmark(LINE_H + 0x10, 16);
    CHECK(spu_coh_is_hard(LINE_H) && spu_coh_line_reserved(LINE_H));
    soft0 = g_ppu_coh_soft_stores;
    vm_write32(LINE_H + 0x40, 1u);
    CHECK(g_ppu_coh_soft_stores == soft0);

    TEST("unmarking a soft line's last quad keeps it soft, every store lock-free (the union bit stays)");
    soft_mark(LINE_U + 0x10, 16);
    CHECK(spu_coh_line_reserved(LINE_U));
    soft_unmark(LINE_U + 0x10, 16);
    CHECK(spu_coh_line_reserved(LINE_U));
    CHECK(!spu_coh_is_hard(LINE_U));
    hooked0 = g_hooked; soft0 = g_ppu_coh_soft_stores;
    vm_write32(LINE_U + 0x10, 5u);
    CHECK(g_hooked == hooked0 && g_ppu_coh_soft_stores == soft0 + 1 && vm_read32(LINE_U + 0x10) == 5u);

    TEST("...and marking it again makes it soft again, and a reservation still hardens it");
    soft_mark(LINE_U + 0x30, 16);
    CHECK(spu_coh_line_reserved(LINE_U) && !spu_coh_is_hard(LINE_U));
    vm_write32(LINE_U + 0x30, 6u);
    CHECK(g_hooked == hooked0 + 1);
    getllar(&g_spu, LINE_U);
    CHECK(spu_coh_is_hard(LINE_U));
}

/* ---------------------------------------------------------------------------
 * The handshake. A PPU thread stores an increasing count into a soft line's
 * unmarked word; another thread hardens the line under the lock and, still
 * under it, reads the word. Every store that took the soft path must be in
 * memory by then (its value <= the one read), and every store after must take
 * the locked path until one ends the reservation (the line may soften after
 * that). One line per round, many rounds.
 * -------------------------------------------------------------------------*/
#define ROUNDS 3000
#define ROUND_LINE(r) (0x00200000u + (uint32_t)(r) * 128u)
static volatile int g_round = -1, g_stop;
static uint32_t g_max_soft[ROUNDS];      /* largest value stored on the soft path */
static uint32_t g_seen[ROUNDS];          /* read under the lock right after hardening */
static unsigned long g_soft_after[ROUNDS];

static void* ppu_thread(void* arg)
{
    (void)arg;
    int r = -1, broke = 0;
    uint32_t v = 0;
    while (!__atomic_load_n(&g_stop, __ATOMIC_ACQUIRE)) {
        const int now = __atomic_load_n(&g_round, __ATOMIC_ACQUIRE);
        if (now != r) { r = now; v = 0; broke = 0; }
        if (r < 0) continue;
        const unsigned long before = g_ppu_coh_soft_stores;   /* only this thread stores soft */
        const int hardened = __atomic_load_n(&g_seen[r], __ATOMIC_ACQUIRE) != 0;
        vm_write32(ROUND_LINE(r) + 0x40, ++v);
        if (g_ppu_coh_soft_stores != before) {
            if (!hardened) g_max_soft[r] = v;
            /* Began after the hardening finished, before any locked store
             * ended the reservation (after that the line may soften again). */
            else if (!broke) g_soft_after[r]++;
        } else if (hardened) {
            broke = 1;
        }
    }
    return NULL;
}

static void test_handshake(void)
{
    TEST("hardening waits out in-flight soft stores; none land after it");
    pthread_t t;
    g_window_spin = 200;
    pthread_create(&t, NULL, ppu_thread, NULL);
    spu_context_init(&g_spu, 1);
    unsigned long bad_order = 0, bad_after = 0, locked_rounds = 0, raced = 0;
    for (int r = 0; r < ROUNDS; r++) {
        soft_mark(ROUND_LINE(r) + 0x10, 16);
        __atomic_store_n(&g_round, r, __ATOMIC_RELEASE);
        for (volatile int spin = 0; spin < 2000 + (r % 7) * 500; spin++) {}
        spu_lockline_lock();
        spu_coh_reserve(&g_spu, ROUND_LINE(r));
        g_spu.resv_ea = ROUND_LINE(r); g_spu.resv_valid = 1;   /* held, as a GETLLAR holds it: no softening */
        uint32_t raw; memcpy(&raw, vm_base + ROUND_LINE(r) + 0x40, 4);
        const uint32_t seen = __builtin_bswap32(raw);
        if (spu_coh_is_hard(ROUND_LINE(r))) locked_rounds++;
        __atomic_store_n(&g_seen[r], seen ? seen : 1u, __ATOMIC_RELEASE);
        spu_lockline_unlock();
        for (volatile int spin = 0; spin < 2000; spin++) {}
    }
    __atomic_store_n(&g_stop, 1, __ATOMIC_RELEASE);
    pthread_join(t, NULL);
    g_window_spin = 0;
    for (int r = 0; r < ROUNDS; r++) {
        if (g_max_soft[r] && g_max_soft[r] > g_seen[r]) bad_order++;
        if (g_max_soft[r]) raced++;
        bad_after += g_soft_after[r];
    }
    printf("handshake: %d rounds (%lu with soft stores before hardening), %lu with a soft store after it, "
           "%lu with one missing from the copy\n", ROUNDS, raced, bad_after, bad_order);
    CHECK(bad_after == 0);
    CHECK(bad_order == 0);
    CHECK(locked_rounds == ROUNDS);
}

/* ---------------------------------------------------------------------------
 * A locked section that enters a soft line (a title's DMA copy, a PUTLLUC) sees
 * no soft store land inside it. The PPU thread stores x = v, then y = v, both
 * outside the marked quad; the section copies x, then y. With the section
 * entered, a copy can fall between the two stores (x new, y old) but never
 * inside itself (y newer than x).
 * -------------------------------------------------------------------------*/
#define EX_LINE 0x00380000u
static volatile int g_ex_stop;
static void* ex_ppu(void* arg)
{
    (void)arg;
    for (uint32_t v = 1; !__atomic_load_n(&g_ex_stop, __ATOMIC_ACQUIRE); v++) {
        vm_write32(EX_LINE + 0x00, v);
        vm_write32(EX_LINE + 0x60, v);
    }
    return NULL;
}
static void test_exclusion(void)
{
    TEST("no soft store lands inside a section that entered its line");
    soft_mark(EX_LINE + 0x30, 16);
    g_window_spin = 50;
    pthread_t t;
    pthread_create(&t, NULL, ex_ppu, NULL);
    unsigned long torn = 0, copies = 0;
    const unsigned long soft0 = g_ppu_coh_soft_stores;
    for (int i = 0; i < 200000; i++) {
        spu_lockline_lock();
        spu_coh_soft_enter(EX_LINE, 128);
        uint32_t x, y;
        memcpy(&x, vm_base + EX_LINE + 0x00, 4);
        for (volatile int s = 0; s < 20; s++) {}
        memcpy(&y, vm_base + EX_LINE + 0x60, 4);
        spu_lockline_unlock();
        if (__builtin_bswap32(y) > __builtin_bswap32(x)) torn++;
        copies++;
        for (volatile int s = 0; s < 300; s++) {}   /* let soft stores through between sections */
    }
    __atomic_store_n(&g_ex_stop, 1, __ATOMIC_RELEASE);
    pthread_join(t, NULL);
    g_window_spin = 0;
    printf("exclusion: %lu copies, %lu soft stores meanwhile, %lu with a store inside the copy\n",
           copies, g_ppu_coh_soft_stores - soft0, torn);
    CHECK(torn == 0);
    CHECK(g_ppu_coh_soft_stores - soft0 > 1000);   /* the stores really went soft */
}

/* ---------------------------------------------------------------------------
 * Softening (spu_coherency.c, "Softening"): a reserved line no SPU holds any
 * more turns soft on the next PPU store's locked path; a reservation hardens
 * it again.
 * -------------------------------------------------------------------------*/
#define LINE_D 0x00100600u   /* reserved, then dropped */
#define LINE_Q 0x00100800u   /* reserved, with a title quad */
#define LINE_W 0x00100A00u   /* reserved and watched */
static void drop(spu_context* ctx) { spu_lockline_lock(); ctx->resv_valid = 0; spu_lockline_unlock(); }
static void no_wake(void* o) { (void)o; }

static void test_soften(void)
{
    spu_context_init(&g_spu, 0);
    TEST("a store into a held line stays locked and the line stays hard");
    getllar(&g_spu, LINE_D);
    unsigned long soft0 = g_ppu_coh_soft_stores, softened0 = g_spu_coh_softened;
    vm_write32(LINE_D + 0x40, 1u);   /* locked; LR ends the reservation */
    CHECK(g_ppu_coh_soft_stores == soft0);
    CHECK(!g_spu.resv_valid && g_spu_coh_softened == softened0 && spu_coh_is_hard(LINE_D));

    TEST("...the next store finds no holder and softens it: the ones after are lock-free");
    vm_write32(LINE_D + 0x40, 1u);
    CHECK(g_ppu_coh_soft_stores == soft0);
    CHECK(g_spu_coh_softened == softened0 + 1);
    CHECK(spu_coh_line_reserved(LINE_D) && !spu_coh_is_hard(LINE_D));
    vm_write32(LINE_D + 0x44, 2u);
    vm_write64(LINE_D + 0x10, 3u);
    CHECK(g_ppu_coh_soft_stores == soft0 + 2);
    CHECK(vm_read32(LINE_D + 0x44) == 2u && vm_read64(LINE_D + 0x10) == 3u);

    TEST("a GETLLAR fast path refuses the softened line; the locked one hardens it");
    g_spu.event_status = 0;
    CHECK(spu_coh_reserve_fast(&g_spu, LINE_D) == 0);
    getllar(&g_spu, LINE_D);
    CHECK(spu_coh_is_hard(LINE_D));
    soft0 = g_ppu_coh_soft_stores;
    vm_write32(LINE_D + 0x48, 4u);
    CHECK(g_ppu_coh_soft_stores == soft0 && (g_spu.event_status & SPU_EVENT_LR));

    TEST("a line dropped by PUTLLC (no LR) softens on its next PPU store");
    getllar(&g_spu, LINE_D);
    drop(&g_spu);
    softened0 = g_spu_coh_softened;
    vm_write32(LINE_D + 0x4C, 5u);
    CHECK(g_spu_coh_softened == softened0 + 1 && !spu_coh_is_hard(LINE_D));

    TEST("a title quad marked while the line was hard stays locked after softening");
    g_coh_write_hook = count_hook;
    getllar(&g_spu, LINE_Q);
    soft_mark(LINE_Q + 0x10, 16);
    CHECK(spu_coh_is_hard(LINE_Q));
    drop(&g_spu);
    vm_write32(LINE_Q + 0x40, 1u);
    CHECK(!spu_coh_is_hard(LINE_Q));
    unsigned long hooked0 = g_hooked; soft0 = g_ppu_coh_soft_stores;
    vm_write32(LINE_Q + 0x14, 2u);
    CHECK(g_hooked == hooked0 + 1 && g_ppu_coh_soft_stores == soft0);
    vm_write32(LINE_Q + 0x44, 3u);
    CHECK(g_hooked == hooked0 + 1 && g_ppu_coh_soft_stores == soft0 + 1);

    TEST("a watched line never softens");
    spu_coh_watch w;
    spu_lockline_lock(); spu_coh_watch_add(&w, LINE_W, no_wake, NULL); spu_lockline_unlock();
    softened0 = g_spu_coh_softened;
    vm_write32(LINE_W + 0x40, 1u);
    vm_write32(LINE_W + 0x40, 2u);
    CHECK(g_spu_coh_softened == softened0 && spu_coh_is_hard(LINE_W));
    spu_lockline_lock(); spu_coh_watch_remove(&w); spu_lockline_unlock();
}

/* ---------------------------------------------------------------------------
 * Softening against the GETLLAR fast path. An SPU thread reserves a line
 * (fast path when it can, else the locked one), copies a word, waits, and then
 * under the lock checks: still holding the reservation means no store landed
 * since the copy. It drops the reservation every other time (a PUTLLC), so the
 * PPU thread's stores keep softening the line. Without the fast path's second
 * look, a store softens the line past a reservation it never saw.
 * -------------------------------------------------------------------------*/
#define SR_LINE 0x00390000u
static volatile int g_sr_stop;
static void* sr_ppu(void* arg)
{
    (void)arg;
    for (uint32_t v = 1; !__atomic_load_n(&g_sr_stop, __ATOMIC_ACQUIRE); v++)
        vm_write32(SR_LINE + 0x40, v);
    return NULL;
}
static void test_soften_race(void)
{
    TEST("a reservation the PPU never broke still matches memory");
    static spu_context c;
    spu_context_init(&c, 7);
    getllar(&c, SR_LINE);   /* listed, so the fast path is open to it */
    drop(&c);
    g_window_spin = 20;
    pthread_t t;
    g_fast_spin = 300;   /* between the fast path's first look and its publish */
    pthread_create(&t, NULL, sr_ppu, NULL);
    unsigned long fast = 0, slow = 0, held = 0, stale = 0;
    const unsigned long softened0 = g_spu_coh_softened, soft0 = g_ppu_coh_soft_stores;
    for (int i = 0; i < 400000; i++) {
        uint32_t copy;
        if (spu_coh_reserve_fast(&c, SR_LINE)) {
            memcpy(&copy, vm_base + SR_LINE + 0x40, 4);
            fast++;
        } else {
            spu_lockline_lock();
            spu_coh_reserve(&c, SR_LINE);
            c.resv_ea = SR_LINE;
            c.resv_valid = 1;
            memcpy(&copy, vm_base + SR_LINE + 0x40, 4);
            spu_lockline_unlock();
            slow++;
        }
        for (volatile int s = 0; s < 50 + (i % 5) * 40; s++) {}
        spu_lockline_lock();
        spu_coh_soft_enter(SR_LINE, 128);
        uint32_t now; memcpy(&now, vm_base + SR_LINE + 0x40, 4);
        if (__atomic_load_n(&c.resv_valid, __ATOMIC_RELAXED)) {
            held++;
            if (now != copy) stale++;
        }
        if (i & 1) c.resv_valid = 0;   /* PUTLLC: consumed, no LR */
        spu_lockline_unlock();
    }
    __atomic_store_n(&g_sr_stop, 1, __ATOMIC_RELEASE);
    pthread_join(t, NULL);
    g_window_spin = 0; g_fast_spin = 0;
    printf("soften race: %lu fast and %lu locked reservations, %lu still held at the check, %lu softenings, "
           "%lu soft stores, %lu held with a newer word in memory\n",
           fast, slow, held, g_spu_coh_softened - softened0, g_ppu_coh_soft_stores - soft0, stale);
    CHECK(stale == 0);
    CHECK(g_spu_coh_softened - softened0 > 100);   /* the race was really run */
    CHECK(fast > 100);
}

static spu_context g_holders[12];
static void* lock_trader(void* arg)
{
    (void)arg;
    while (!__atomic_load_n(&g_ex_stop, __ATOMIC_ACQUIRE)) {
        spu_lockline_lock();
        for (volatile int s = 0; s < 20; s++) {}
        spu_lockline_unlock();
        for (volatile int s = 0; s < 100; s++) {}
    }
    return NULL;
}

static double ns_per_store(uint32_t ea, int n)
{
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int i = 0; i < n; i++) vm_write32(ea, (uint32_t)i);
    clock_gettime(CLOCK_MONOTONIC, &b);
    return ((b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec)) / n;
}

int main(void)
{
    test_soft_line();
    test_harden();
    test_handshake();
    test_exclusion();
    test_soften();
    test_soften_race();
    /* Timing, not checked: a soft line against a hard one with the title hook
     * and a dozen reservation holders registered, alone and with a thread
     * trading the lock-line lock the way the SPU lanes do. */
    soft_mark(0x00300010u, 16);
    for (int i = 0; i < 12; i++) { spu_context_init(&g_holders[i], 3 + i); getllar(&g_holders[i], 0x00310000u + 128u * (uint32_t)i); }
    spu_context_init(&g_spu, 2);
    getllar(&g_spu, 0x00300200u);
    printf("store cost, no contention: soft line %.1f ns, hard line %.1f ns, plain %.1f ns\n",
           ns_per_store(0x00300040u, 2000000), ns_per_store(0x00300240u, 2000000), ns_per_store(0x00300440u, 2000000));
    g_ex_stop = 0;
    pthread_t lane;
    pthread_create(&lane, NULL, lock_trader, NULL);
    printf("store cost, lock traded by another thread: soft line %.1f ns, hard line %.1f ns\n",
           ns_per_store(0x00300040u, 1000000), ns_per_store(0x00300240u, 1000000));
    __atomic_store_n(&g_ex_stop, 1, __ATOMIC_RELEASE);
    pthread_join(lane, NULL);
    printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
