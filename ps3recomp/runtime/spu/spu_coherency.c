/*
 * ps3recomp - PPU <-> SPU lock-line coherence
 *
 * See spu_coherency.h for what this is for. The state here is deliberately
 * plain: a bit per 128-byte line, a small table of the SPU contexts that have
 * ever reserved one, and the lock-line spinlock. Everything that WRITES it runs
 * with the lock-line lock held (the SPU's GETLLAR, the PPU's coherent store),
 * so the read-modify-write on a shared bitmap byte is serialized. Only
 * spu_coh_is_reserved reads without the lock, which is the entire point: it is
 * on every PPU store. The one other unlocked path is a GETLLAR that re-reserves
 * a marked line (spu_coh_reserve_fast); its ordering argument is there.
 */

#include <stdlib.h>
#include "aph_hooks.h"
#include <string.h>
#include "spu_coherency.h"
#include "spu_coh_bitmap.h"

#include <stdint.h>
#include <stdio.h>
#include "ps3emu/log_first.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ===========================================================================
 * The lock-line lock
 *
 * Moved here from spu_channels.c, where it was a file-static and so could
 * serialize SPU against SPU but not SPU against PPU -- which left the PPU free
 * to write a line in the middle of a PUTLLC's compare-and-commit. Same
 * exclusion semantics, now shared. MSVC uses a bounded polite spin loop;
 * POSIX spins briefly and then parks on a mutex (see below).
 * ===========================================================================*/
/* Wakes after the lock, not under it. spu_coh_notify_write runs with the lock
 * held and wakes every SPU whose reservation it took; a wake is a lock/unlock of
 * the SPU's channel lock and a condition-variable broadcast, a system call when
 * the SPU is asleep, and the woken SPU's first move (its next GETLLAR) is to take
 * this lock. So the holder queues those wakes here -- the queue is the lock's own
 * data -- and spu_lockline_unlock runs them once the lock is free. The event and
 * resv_valid stores they announce are made under the lock, so they are visible
 * before the wake as before. A notify from a thread that does not hold the lock
 * wakes at once. The owner is a thread id (no thread-local lookup), atomic because
 * other threads read it; a thread can only see its own id there while it holds
 * the lock. */
#include <stdatomic.h>
#define SPU_LL_WAKE_MAX 16
static spu_context* g_ll_wake[SPU_LL_WAKE_MAX];   /* guarded by g_lockline */
static unsigned g_ll_wake_n;                      /* guarded by g_lockline */
/* The list holds contexts that can live on a job's stack. Each one taken from it
 * counts in that context's ll_wake_refs until its wake has run, and
 * spu_coh_unregister waits for its own context's count after it leaves the
 * registry, so no wake runs on a context that is gone, and an unregister never
 * waits on other contexts' wakes. */
static _Atomic(uintptr_t) g_ll_owner;
/* Soft lines (below): the line whose lock-free PPU stores this holder has shut
 * out (line + 1, or all of them), 0 when none. Set by spu_coh_soft_enter with
 * the lock held; the unlock reopens it, with release, so a soft store that sees
 * it open starts after the critical section. */
static uint32_t s_soft_gate;
static inline void spu_coh_soft_leave(void)
{
    if (__atomic_load_n(&s_soft_gate, __ATOMIC_RELAXED))
        __atomic_store_n(&s_soft_gate, 0u, __ATOMIC_RELEASE);
}
#if defined(_WIN32)
static inline uintptr_t spu_ll_self(void);
#else
#include <pthread.h>
static inline uintptr_t spu_ll_self(void) { return (uintptr_t)pthread_self(); }
#endif
static inline void spu_ll_owned(void) { atomic_store_explicit(&g_ll_owner, spu_ll_self(), memory_order_relaxed); }
static inline unsigned spu_ll_take_wakes(spu_context** out)
{
    const unsigned n = g_ll_wake_n;
    for (unsigned i = 0; i < n; i++) {
        out[i] = g_ll_wake[i];
        __atomic_fetch_add(&out[i]->ll_wake_refs, 1u, __ATOMIC_RELAXED);   /* published by the unlock's release */
    }
    g_ll_wake_n = 0;
    atomic_store_explicit(&g_ll_owner, 0, memory_order_relaxed);
    return n;
}
static inline void spu_ll_run_wakes(spu_context* const* w, unsigned n)
{
    for (unsigned i = 0; i < n; i++) {
        spu_ch_wake(w[i]);
        __atomic_fetch_sub(&w[i]->ll_wake_refs, 1u, __ATOMIC_RELEASE);   /* the last touch of w[i] */
    }
}
static inline void spu_ll_pause(void);
/* After ctx left the registry (lock-line lock released since), only wakes
 * already taken can still name it. */
static void spu_ll_wait_ctx(const spu_context* ctx)
{
    while (__atomic_load_n(&ctx->ll_wake_refs, __ATOMIC_ACQUIRE)) spu_ll_pause();
}
static void spu_ll_wake_later(spu_context* c)
{
    if (atomic_load_explicit(&g_ll_owner, memory_order_relaxed) != spu_ll_self()) { spu_ch_wake(c); return; }
    for (unsigned i = 0; i < g_ll_wake_n; i++)
        if (g_ll_wake[i] == c) return;
    if (g_ll_wake_n < SPU_LL_WAKE_MAX) g_ll_wake[g_ll_wake_n++] = c;
    else spu_ch_wake(c);
}

#if defined(_WIN32)
#include <windows.h>   /* SwitchToThread, WaitOnAddress */
static inline uintptr_t spu_ll_self(void) { return (uintptr_t)GetCurrentThreadId(); }
static inline void spu_ll_pause(void) { YieldProcessor(); }
static volatile long g_lockline = 0;
static volatile long g_lockline_waiters = 0;
typedef BOOL (WINAPI* woa_fn)(volatile VOID*, PVOID, SIZE_T, DWORD);
typedef VOID (WINAPI* wba_fn)(PVOID);
static woa_fn s_woa; static wba_fn s_wba; static volatile int s_ll_init;
static int s_ll_spin = 4096;
/* Test-and-test-and-set: spin on a plain read (no cache-line ping-pong) with a
 * pause, yield after a while, and then really wait. The bare exchange loop let
 * GH3's four idle job-policy pollers saturate the line and delay every other SPU
 * atomic -- FMOD's mixer task among them, 25-40 ms at a time.
 *
 * This was under _MSC_VER until v99, and the Windows build is zig's clang: it got
 * the bare exchange loop after all. With more threads than CPUs a holder that loses
 * its CPU kept all the others hammering the line until it got one back (Windows'
 * time slice: 15+ ms): 48 fps on 6 threads and 1-5 on 4, game audio at 6-14 blocks a
 * second of its 187.5, with every CPU flat out. Waiting frees the CPU the holder needs. */
void spu_lockline_lock(void)
{
    if (!_InterlockedExchange(&g_lockline, 1)) { spu_ll_owned(); return; }
    if (!s_ll_init) {
        HMODULE m = LoadLibraryA("api-ms-win-core-synch-l1-2-0.dll");
        if (m) { s_woa = (woa_fn)(void*)GetProcAddress(m, "WaitOnAddress"); s_wba = (wba_fn)(void*)GetProcAddress(m, "WakeByAddressSingle"); }
        /* 1.5 us or 49 us: the old 128 / 4096 pauses on the dev PC, in this CPU's pauses. */
        s_ll_spin = (int)(aph_few_cpus() ? aph_spin_count(128, 1500) : aph_spin_count(4096, 49000));
        s_ll_init = 1;
    }
    unsigned spins = 0, rounds = 0;
    do {
        while (g_lockline) {
            YieldProcessor();
            if (++spins < (unsigned)s_ll_spin) continue;
            spins = 0;
            if (++rounds < 3 || !s_woa) { SwitchToThread(); continue; }
            long held = 1;
            _InterlockedIncrement(&g_lockline_waiters);
            if (g_lockline) s_woa(&g_lockline, &held, sizeof held, 1);
            _InterlockedDecrement(&g_lockline_waiters);
        }
    } while (_InterlockedExchange(&g_lockline, 1));
    spu_ll_owned();
}
void spu_lockline_unlock(void)
{
    spu_context* wake[SPU_LL_WAKE_MAX];
    const unsigned n = spu_ll_take_wakes(wake);
    spu_coh_soft_leave();
    _InterlockedExchange(&g_lockline, 0);
    if (g_lockline_waiters && s_wba) s_wba((PVOID)&g_lockline);
    spu_ll_run_wakes(wake, n);
}
/* The short locks' wait: on a plain read, with a pause; a holder off its CPU gets a yield. */
void spu_spin_wait(volatile long* lock)
{
    unsigned spins = 0;
    while (*lock) {
        YieldProcessor();
        if (++spins >= 1024u) { spins = 0; SwitchToThread(); }
    }
}
#else
#include <stdatomic.h>
#include <pthread.h>
#include <time.h>
/* Test-and-test-and-set, as on Windows: a waiter spins on a plain load and only
 * swaps when the lock reads free. The bare exchange loop this replaces kept every
 * waiter writing the lock's line, so the holder's release had to win that line
 * back from them (on an M1 Pro the broad-phase SPU lane and the main thread each
 * spent 1-3% of their time in that loop).
 *
 * Its owner is an ordinary host thread and can lose its CPU while holding it, so
 * after 200 us of spinning a waiter sleeps instead, 50 us at first and doubling
 * to 1 ms, until the lock reads free (a sleep keeps the uncontended unlock a
 * single store). Upstream parks on a mutex after 20 us, but on an M1 Pro that
 * cost the frame: the lanes trade the lock with the main thread hundreds of
 * times a frame, a holder preempted for a moment is common, and a waiter that
 * slept took 50 us or more to notice the release (1.20 unlocked lost ~1%).
 * 200 us is still far below the time a descheduled owner stays off its CPU.
 * test_spu_lockline_wait checks both halves. */
static atomic_int g_lockline;
static inline void spu_ll_pause(void)
{
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}
static inline uint64_t spu_ll_now_ns(void)
{
#if defined(__APPLE__)
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
#endif
}
static void spu_lockline_wait_free(void)
{
    uint64_t t0 = 0;
    unsigned n = 0;
    long sleep_ns = 0;
    while (atomic_load_explicit(&g_lockline, memory_order_relaxed)) {
        spu_ll_pause();
        if ((++n & 63u) != 0) continue;
        const uint64_t now = spu_ll_now_ns();
        if (!t0) { t0 = now; continue; }
        if (now - t0 < 200000u) continue;
        sleep_ns = sleep_ns ? (sleep_ns < 500000 ? sleep_ns * 2 : 1000000) : 50000;
        struct timespec d = { 0, sleep_ns };
        nanosleep(&d, NULL);
    }
}
void spu_lockline_lock(void)
{
    while (atomic_exchange_explicit(&g_lockline, 1, memory_order_acquire))
        spu_lockline_wait_free();
    spu_ll_owned();
}
void spu_lockline_unlock(void)
{
    spu_context* wake[SPU_LL_WAKE_MAX];
    const unsigned n = spu_ll_take_wakes(wake);
    spu_coh_soft_leave();
    atomic_store_explicit(&g_lockline, 0, memory_order_release);
    spu_ll_run_wakes(wake, n);
}
#endif

/* ===========================================================================
 * The reserved-line bitmap
 *
 * One bit per 128-byte line over the whole 32-bit guest address space: 4 MiB of
 * zero-initialized BSS, of which only the pages around addresses an SPU has
 * actually reserved are ever touched. The reference implementation scopes its
 * bitmap to the one window a single title's SPURS structures live in; this
 * runtime hands out guest memory from several disjoint regions (the ELF image,
 * the sys_memory window at 0x40000000, the raw-SPU local-store windows), and a
 * line outside a hardcoded window would be silently non-coherent, which is the
 * failure this whole file exists to remove.
 * ===========================================================================*/
#define SPU_COH_LINES       (1u << (32 - SPU_COH_LINE_SHIFT))   /* 2^25 lines */
#define SPU_COH_BITMAP_SZ   (SPU_COH_LINES / 8)                 /* 4 MiB */

unsigned char spu_coh_bitmap_g[SPU_COH_BITMAP_SZ];   /* read inline by spu_coh_is_reserved (header) */
#define s_coh_bitmap spu_coh_bitmap_g

/* g_spu_coh_bits (spu_coh_bitmap.h) stays NULL until the first GETLLAR
 * anywhere. That keeps the PPU fast path off the bitmap entirely for a title
 * that runs no SPU code, and keeps every existing test that stores through
 * vm_write* paying one compare against a hot global. Written under the lock;
 * read unlocked, where a stale NULL costs at most one missed event on the very
 * first reservation of the run. aph: spu_coh_armed_g mirrors it for the
 * Aphelion inline readers (spu_coh_is_reserved_fast, ppu_loader.cpp). */
volatile int spu_coh_armed_g;
#define s_coh_armed spu_coh_armed_g

/* Every live virtual context may retain a reservation between scheduling
 * quanta; physical SPU count is not a bound on this set. All access is under
 * the lock-line lock. Entries are removed before their context's lifetime ends.
 *
 * A contiguous array, not a linked list: every notifier walks all of it with
 * the line held, and a list's scattered nodes were a cache miss per holder on
 * top of the one on each holder's resv_valid, which the walk now prefetches a
 * few entries ahead. */
static spu_context** s_coh_ctxs;
static unsigned s_coh_n, s_coh_cap;
#define SPU_COH_PREFETCH 4
static inline void spu_coh_prefetch_holder(unsigned i)
{
    if (i < s_coh_n) __builtin_prefetch(&s_coh_ctxs[i]->resv_valid);
}
static spu_coh_watch* s_coh_watches;

unsigned long g_spu_lr_raise = 0;

/* For the [mem] log line (game/main.cpp): lines marked in the bitmap now, and
 * writes spu_coh_notify_write was told of. A line stays marked once any SPU
 * reserved it, and every PPU store into a marked line takes the locked path:
 * if this count keeps climbing through a long session, so does that cost. */
unsigned long g_spu_coh_lines = 0;
unsigned long g_spu_coh_writes = 0;
unsigned long g_ppu_coh_stores = 0;   /* of those, PPU stores (ppu_loader.cpp; the rest are SPU atomics) */
/* PPU stores into soft lines that took the lock-free path (spu_coh_soft_store).
 * Relaxed atomic adds, almost all from one thread. */
unsigned long g_ppu_coh_soft_stores = 0;

/* ===========================================================================
 * Soft lines
 *
 * A title marks a line soft (spu_coh_soft_mark) when it wants to see the PPU's
 * stores into a few 16-byte quads of it under the lock-line lock, through
 * g_coh_write_hook -- A Crack in Time's collision command record, whose +0x10
 * quad carries a generation the title's DMA hooks check. Marking the whole line
 * hard for that sent every PPU store into it (~30 a record, ~27,000 records a
 * second) through the lock, the fence and the holder walk. On a soft line only
 * the stores that overlap a marked quad do. The others are stored without the
 * lock, and still break PPU reservations in the line (ppu_resv_break_line),
 * which is all spu_coh_notify_write does for a line no SPU has reserved.
 *
 * What a lock-free soft store must still never do is land inside a lock-line
 * critical section that touches its line: a GETLLAR's copy, a DMA GET or PUT a
 * title hook makes under the lock, a PUTLLUC, a PPU stwcx.'s compare and
 * commit. Each of those calls spu_coh_soft_enter for the bytes it touches once
 * it holds the lock: on a soft line that closes the gate to soft stores (until
 * the unlock) and waits out the ones in flight. So a soft store lands before
 * the section or after it, as every store into the line did when it was hard.
 * Nothing else changes: a store into a line nobody marked is no more ordered
 * than before, and stores into the same line from two PPU threads are each
 * single accesses, as on hardware.
 *
 * No SPU holds a reservation on a soft line: the first GETLLAR of one (or a
 * watch, or any other spu_coh_reserve) hardens it, under the lock-line lock, and
 * from then on it is an ordinary reserved line.
 *
 * The handshake. Every access is SEQ_CST except the release that ends a store:
 *
 *   PPU (spu_coh_soft_store)               lock holder (spu_coh_soft_enter)
 *     CAS a free slot 0 -> line+1            s_soft_gate = line+1 (or all)
 *     load s_soft_gate: ours -> locked       load each slot: while it holds a
 *     load the soft bit: 0 -> locked           gated line, spin
 *     load the quad mask: hit -> locked      ... the critical section ...
 *     store, break PPU reservations          unlock: s_soft_gate = 0
 *     slot = 0 (release)
 *
 * Store buffering with sequentially consistent accesses on both sides: in the
 * single total order either the holder's load of our slot comes after our CAS
 * (it sees line+1 and waits; or a later value of the slot, which is our release
 * clear or an RMW that read it, so our store happened before), or our load of
 * the gate comes after its store and we take the lock, which waits for the
 * section to end. Hardening clears the soft bit inside such a section, so a
 * GETLLAR fast path that reads it clear (acquire) sees every soft store before
 * it, and a store that starts later reads it clear and is locked.
 *
 * Line states, (union bit, soft bit): (0,0) plain, (1,1) soft (stores outside
 * its marked quads, if any, are lock-free), (1,0) hard. A soft bit goes 1 -> 0 by hardening and
 * 0 -> 1 by softening (below). A union bit is never cleared: a PPU store that
 * read it clear goes on as a plain store with no slot, which a GETLLAR in the
 * meantime would not see. All of it is written under the lock-line lock.
 *
 * Softening. A union bit set by a reservation used to stay set for good, and
 * a line an SPU reserved once (a job's GETLLAR of a buffer the PPU refills
 * every frame) sent every later PPU store into it through the lock, ~36,000 a
 * second on 1.20 with no SPU holding it. So a PPU store that took the locked
 * path and found no holder, no watch and no pin softens the line (one that
 * ended a reservation does not: that SPU is likely to come back, and its
 * GETLLAR fast path needs the line hard)
 * (spu_coh_soft_try), its quad mask from the title's table if any, else none:
 *
 *   gate = line+1 (SEQ_CST); wait out slots holding line+1 (SEQ_CST loads)
 *   soft bit |= (SEQ_CST); seq_cst fence; walk the holders again:
 *   one holds the line -> soft bit &= ~ (SEQ_CST)
 *
 * The wait comes before the soft bit: a soft store whose gate load came before
 * the gate store has its slot taken, so it is waited out (and it read the soft
 * bit clear, as nothing set it yet); any later one sees the gate. So no soft
 * store into the line runs until the unlock, and a revert needs no notify.
 * The second walk pairs with spu_coh_reserve_fast, which re-reads the soft bit
 * after publishing its reservation and its fence: either the walk sees the
 * reservation and reverts, or the reader sees the line soft and takes the
 * lock, where spu_coh_reserve hardens it before the copy.
 *
 * Every lock-line critical section that touches guest memory calls
 * spu_coh_soft_enter for its bytes, or spu_coh_soft_enter_all when it does not
 * name them (the HLE SPURS and cellSync paths).
 * ===========================================================================*/
unsigned char spu_coh_soft_g[SPU_COH_BITMAP_SZ];   /* __atomic byte access */
#define SPU_COH_SOFT_TAB    4096u   /* soft lines with a quad mask, (line + 1) << 8 | mask; 0 = empty */
#define SPU_COH_SOFT_SLOTS  16u     /* lock-free soft stores in flight, line + 1; 0 = free */
#define SPU_COH_SOFT_ALL    0xFFFFFFFFu
static uint64_t s_soft_tab[SPU_COH_SOFT_TAB];
static struct { uint32_t line; char pad[124]; } s_soft_slot[SPU_COH_SOFT_SLOTS] __attribute__((aligned(128)));
static int s_soft_any;   /* a line was ever marked soft: written under the lock, read by its holders */
#ifndef SPU_COH_SOFT_WINDOW
#define SPU_COH_SOFT_WINDOW() ((void)0)   /* tests widen the store's window here */
#endif
#ifndef SPU_COH_FAST_WINDOW
#define SPU_COH_FAST_WINDOW() ((void)0)   /* ...and the GETLLAR fast path's, before it publishes */
#endif

static inline int spu_coh_soft_bit(uint32_t line, int order)
{
    return (__atomic_load_n(&spu_coh_soft_g[line >> 3], order) >> (line & 7)) & 1;
}
static inline uint32_t spu_coh_soft_hash(uint32_t line)
{
    return (line * 0x9E3779B1u) >> (32 - 12);   /* log2(SPU_COH_SOFT_TAB) */
}
/* The line's quad mask; 0 when it has no entry. Lock-free reader. */
static inline unsigned spu_coh_soft_mask(uint32_t line)
{
    const uint64_t key = (uint64_t)line + 1u;
    for (uint32_t h = spu_coh_soft_hash(line), p = 0; p < SPU_COH_SOFT_TAB; p++) {
        const uint64_t e = __atomic_load_n(&s_soft_tab[(h + p) & (SPU_COH_SOFT_TAB - 1)], __ATOMIC_SEQ_CST);
        if (!e) return 0;
        if ((e >> 8) == key) return (unsigned)(e & 0xFFu);
    }
    return 0;
}
/* The quads of a line that [off, off + n) covers, as a mask (clipped to the line). */
static inline unsigned spu_coh_quads(uint32_t off, uint32_t n)
{
    const uint32_t end = off + (n ? n : 1u) > 128u ? 128u : off + (n ? n : 1u);
    const uint32_t lo = off >> 4, hi = (end - 1u) >> 4;
    return ((2u << hi) - 1u) & ~((1u << lo) - 1u) & 0xFFu;
}

void ppu_resv_break_line(uint32_t ea);   /* ppu_loader.cpp, or the weak no-op below */

int spu_coh_soft_store_impl(uint32_t ea, void* host_dst, const void* src, uint32_t n)
{
    const uint32_t line = ea >> SPU_COH_LINE_SHIFT;
    if (!spu_coh_soft_bit(line, __ATOMIC_RELAXED)) return 0;   /* hard: the locked path */
    if ((ea & 127u) + n > 128u) return 0;                      /* spills into the next line */
    /* A slot from the stack address: distinct threads, distinct stacks. */
    unsigned k = (unsigned)(((uintptr_t)&k >> 14) * 0x9E3779B1u) >> (32 - 4);   /* log2(SLOTS) */
    uint32_t* slot = 0;
    for (unsigned p = 0; p < SPU_COH_SOFT_SLOTS; p++, k = (k + 1u) & (SPU_COH_SOFT_SLOTS - 1u)) {
        uint32_t free_ = 0;
        if (__atomic_compare_exchange_n(&s_soft_slot[k].line, &free_, line + 1u, 0,
                                        __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) {
            slot = &s_soft_slot[k].line;
            break;
        }
    }
    if (!slot) return 0;
    const uint32_t gate = __atomic_load_n(&s_soft_gate, __ATOMIC_SEQ_CST);
    if (gate == line + 1u || gate == SPU_COH_SOFT_ALL ||
        !spu_coh_soft_bit(line, __ATOMIC_SEQ_CST) ||
        (spu_coh_soft_mask(line) & spu_coh_quads(ea & 127u, n))) {
        __atomic_store_n(slot, 0u, __ATOMIC_RELEASE);
        return 0;
    }
    SPU_COH_SOFT_WINDOW();
    /* One access per guest store, as the plain path compiles to: a variable
     * memcpy could split it and let a racing store of the same bytes tear it. */
    typedef uint16_t __attribute__((aligned(1))) u16a;   /* guest stores may be unaligned */
    typedef uint32_t __attribute__((aligned(1))) u32a;
    typedef uint64_t __attribute__((aligned(1))) u64a;
    volatile uint8_t* d = (volatile uint8_t*)host_dst;
    switch (n) {
    case 1: { uint8_t v; memcpy(&v, src, 1); *d = v; break; }
    case 2: { uint16_t v; memcpy(&v, src, 2); *(volatile u16a*)d = v; break; }
    case 4: { uint32_t v; memcpy(&v, src, 4); *(volatile u32a*)d = v; break; }
    case 8: { uint64_t v; memcpy(&v, src, 8); *(volatile u64a*)d = v; break; }
    case 16: { uint64_t a, b; memcpy(&a, src, 8); memcpy(&b, (const uint8_t*)src + 8, 8);
               *(volatile u64a*)d = a; *(volatile u64a*)(d + 8) = b; break; }   /* as ppu_vst */
    default: for (uint32_t i = 0; i < n; i++) d[i] = ((const uint8_t*)src)[i]; break;
    }
    ppu_resv_break_line(ea);                        /* as spu_coh_notify_write did */
    __atomic_store_n(slot, 0u, __ATOMIC_RELEASE);   /* orders both before a holder's look */
    __atomic_fetch_add(&g_ppu_coh_soft_stores, 1ul, __ATOMIC_RELAXED);
    return 1;
}

void spu_coh_soft_enter_impl(uint32_t ea, uint32_t n)
{
    if (!s_soft_any) return;
    uint32_t gate = 0;
    if (!n) {
        gate = SPU_COH_SOFT_ALL;                    /* spu_coh_soft_enter_all */
    } else {
        const uint32_t first = ea >> SPU_COH_LINE_SHIFT;
        const uint32_t last = (uint32_t)(ea + (n - 1u)) >> SPU_COH_LINE_SHIFT;
        for (uint32_t l = first; ; l++) {
            if (spu_coh_soft_bit(l, __ATOMIC_RELAXED))
                gate = gate ? SPU_COH_SOFT_ALL : l + 1u;
            if (l == last) break;
        }
    }
    if (!gate) return;
    const uint32_t cur = __atomic_load_n(&s_soft_gate, __ATOMIC_RELAXED);
    if (cur && cur != gate) gate = SPU_COH_SOFT_ALL;   /* a second line in one section */
    __atomic_store_n(&s_soft_gate, gate, __ATOMIC_SEQ_CST);
    for (unsigned i = 0; i < SPU_COH_SOFT_SLOTS; i++)
        for (;;) {
            const uint32_t s = __atomic_load_n(&s_soft_slot[i].line, __ATOMIC_SEQ_CST);
            if (!s || (gate != SPU_COH_SOFT_ALL && s != gate)) break;
            spu_ll_pause();
        }
}

void spu_coh_soft_try_impl(uint32_t ea);

/* Soft lines start here: the store paths start asking (spu_coh_bitmap.h).
 * Under the lock, before any soft bit is set. */
static void spu_coh_soft_publish(void)
{
    if (s_soft_any) return;
    s_soft_any = 1;
    __atomic_store_n(&g_spu_coh_soft_enter_fn, spu_coh_soft_enter_impl, __ATOMIC_RELEASE);
    __atomic_store_n(&g_spu_coh_soft_store_fn, spu_coh_soft_store_impl, __ATOMIC_RELEASE);
    __atomic_store_n(&g_spu_coh_soft_try_fn, spu_coh_soft_try_impl, __ATOMIC_RELEASE);
}

/* Lines a title wanted hard but the soft table had no room for: never
 * softened. When this fills too, softening stops for the run. */
#define SPU_COH_SOFT_PINS 64u
static uint32_t s_soft_pin[SPU_COH_SOFT_PINS];
static unsigned s_soft_pin_n;
static int s_soften_off;
static int spu_coh_soft_pinned(uint32_t line)
{
    for (unsigned i = 0; i < s_soft_pin_n; i++)
        if (s_soft_pin[i] == line) return 1;
    return 0;
}

static inline void spu_coh_mark_union(uint32_t line)
{
    const unsigned char bit = (unsigned char)(1u << (line & 7));
    if (!(s_coh_bitmap[line >> 3] & bit)) {
        /* Release: a reader that sees the bit (spu_coh_is_hard, acquire) sees
         * a soft mark's soft bit set before it. Writers hold the lock. */
        __atomic_fetch_or(&s_coh_bitmap[line >> 3], bit, __ATOMIC_RELEASE);
#ifdef PPU_ST_SLOW_G
        ppu_st_slow_g[line] = 1;   /* the lifted stores' gate; never cleared, like the bit */
#endif
        g_spu_coh_lines++;
    }
    if (!g_spu_coh_bits) {
        spu_coh_soft_publish();   /* before the bitmap: no store path asks it first */
        g_spu_coh_bits = s_coh_bitmap;
    }
    if (!s_coh_armed)
        s_coh_armed = 1;
}

void spu_coh_soft_mark(uint32_t ea, uint32_t n)
{
    const uint32_t line = ea >> SPU_COH_LINE_SHIFT;
    const unsigned char bit = (unsigned char)(1u << (line & 7));
    const unsigned quads = spu_coh_quads(ea & 127u, n);
    const uint64_t key = (uint64_t)line + 1u;
    uint64_t* hit = 0; uint64_t* reuse = 0;
    for (uint32_t h = spu_coh_soft_hash(line), p = 0; p < SPU_COH_SOFT_TAB; p++) {
        uint64_t* e = &s_soft_tab[(h + p) & (SPU_COH_SOFT_TAB - 1)];
        const uint64_t v = __atomic_load_n(e, __ATOMIC_RELAXED);
        if ((v >> 8) == key) { hit = e; break; }
        if (!v) { if (!reuse) reuse = e; break; }
        if (!(v & 0xFFu) && !reuse) reuse = e;     /* mask 0: no quad of its line is marked */
    }
    if (!hit && !reuse) {                           /* table full: the old way, hard for good */
        static int s_told;
        if (!s_told++) fprintf(stderr, "[spu-coh] soft line table full: line 0x%08X marked hard\n", line << SPU_COH_LINE_SHIFT);
        if (!spu_coh_soft_pinned(line)) {
            if (s_soft_pin_n < SPU_COH_SOFT_PINS) s_soft_pin[s_soft_pin_n++] = line;
            else s_soften_off = 1;
        }
        spu_coh_reserve(NULL, ea);
        return;
    }
    if (!hit) hit = reuse;
    spu_coh_soft_publish();
    const uint64_t old = __atomic_load_n(hit, __ATOMIC_RELAXED);
    const uint64_t mask = ((old >> 8) == key ? old & 0xFFu : 0u) | quads;
    __atomic_store_n(hit, key << 8 | mask, __ATOMIC_SEQ_CST);
    /* A hard line keeps its mask for when it softens; its stores are locked. */
    if ((s_coh_bitmap[line >> 3] & bit) && !spu_coh_soft_bit(line, __ATOMIC_RELAXED))
        return;
    __atomic_fetch_or(&spu_coh_soft_g[line >> 3], bit, __ATOMIC_SEQ_CST);
    /* Union bit last (release): a GETLLAR fast path that sees it sees the soft
     * bit too (spu_coh_is_hard), and takes the lock. */
    spu_coh_mark_union(line);
    /* A store that read the old mask finishes before the caller goes on. */
    spu_coh_soft_enter_impl(line << SPU_COH_LINE_SHIFT, 128u);
}

void spu_coh_soft_unmark(uint32_t ea, uint32_t n)
{
    const uint32_t line = ea >> SPU_COH_LINE_SHIFT;
    const unsigned quads = spu_coh_quads(ea & 127u, n);
    const uint64_t key = (uint64_t)line + 1u;
    for (uint32_t h = spu_coh_soft_hash(line), p = 0; p < SPU_COH_SOFT_TAB; p++) {
        uint64_t* e = &s_soft_tab[(h + p) & (SPU_COH_SOFT_TAB - 1)];
        const uint64_t v = __atomic_load_n(e, __ATOMIC_RELAXED);
        if (!v) return;
        if ((v >> 8) != key) continue;
        const uint64_t mask = (v & 0xFFu) & ~(uint64_t)quads;
        /* The union bit stays: a PPU store that read it clear would go on as
         * a plain store, with no slot or notify, and could land inside a
         * later GETLLAR's reservation. A soft line with no marked quad costs
         * a lock-free soft store. */
        __atomic_store_n(e, key << 8 | mask, __ATOMIC_SEQ_CST);
        return;
    }
}

int spu_coh_is_hard(uint32_t ea)
{
    const uint32_t line = ea >> SPU_COH_LINE_SHIFT;
    /* Union bit first: a soft mark sets the soft bit before it, and a soft bit
     * is only ever cleared by hardening. */
    if (!((__atomic_load_n(&s_coh_bitmap[line >> 3], __ATOMIC_ACQUIRE) >> (line & 7)) & 1u)) return 0;
    return !spu_coh_soft_bit(line, __ATOMIC_ACQUIRE);
}

void spu_coh_reserve(spu_context* ctx, uint32_t ea)
{
    /* Read before writing. The kernel reserves the same few lines over and
     * over, and a store of the same value still takes the cache line away
     * from every other core: each PPU store then missed on the pointer and on
     * the bitmap byte. */
    uint32_t line = ea >> SPU_COH_LINE_SHIFT;
    spu_coh_mark_union(line);
    if (spu_coh_soft_bit(line, __ATOMIC_RELAXED)) {   /* harden a soft line (see "Soft lines") */
        /* Soft stores in flight finish first, and the gate keeps new ones
         * out until the unlock, so the caller's copy holds every one; after
         * it they read the soft bit clear and take the lock. */
        spu_coh_soft_enter_impl(line << SPU_COH_LINE_SHIFT, 128u);
        __atomic_fetch_and(&spu_coh_soft_g[line >> 3], (unsigned char)~(1u << (line & 7)), __ATOMIC_SEQ_CST);
    }

    if (!ctx) return;
    for (unsigned i = 0; i < s_coh_n; i++)
        if (s_coh_ctxs[i] == ctx) { __atomic_store_n(&ctx->coh_listed, 1, __ATOMIC_RELAXED); return; }
    if (s_coh_n == s_coh_cap) {
        unsigned cap = s_coh_cap ? s_coh_cap * 2u : 64u;
        spu_context** grown = (spu_context**)realloc(s_coh_ctxs, cap * sizeof(*grown));
        if (!grown) {
            fprintf(stderr, "[spu-coh] cannot register reservation holder %p\n", (void*)ctx);
            fflush(stderr);
            abort(); /* A missed holder loses invalidation events, including ABA. */
        }
        s_coh_ctxs = grown;
        s_coh_cap = cap;
    }
    s_coh_ctxs[s_coh_n++] = ctx;
    __atomic_store_n(&ctx->coh_listed, 1, __ATOMIC_RELAXED);
}

void spu_coh_watch_add(spu_coh_watch* watch, uint32_t ea,
                       void (*wake)(void*), void* opaque)
{
    /* Arming the existing bitmap makes PPU stores/CAS and MFC writes use
     * the same serialized commit/notify path as SPU reservations. */
    spu_coh_reserve(NULL, ea);
    watch->line = ea & ~127u;
    watch->wake = wake;
    watch->opaque = opaque;
    watch->next = s_coh_watches;
    s_coh_watches = watch;
}

void spu_coh_watch_remove(spu_coh_watch* watch)
{
    for (spu_coh_watch** link = &s_coh_watches; *link; link = &(*link)->next) {
        if (*link != watch) continue;
        *link = watch->next;
        watch->next = NULL;
        return;
    }
}

static void spu_coh_wake_watches(uint32_t line)
{
    for (spu_coh_watch* w = s_coh_watches; w; w = w->next)
        if (w->line == line) w->wake(w->opaque);
}

/* Drop a context from the reserving set.
 *
 * There was no way to do this, and the contexts that most need it are
 * TRANSIENT: spu_run_lifted_job_abi runs each job on a STACK-LOCAL
 * spu_context, which registered itself here on its first reservation and then
 * returned. The entry outlived the object, so spu_coh_notify_write walked a
 * dangling pointer -- reading resv_valid, writing event_status and calling
 * spu_ch_wake on reclaimed stack. Undefined behaviour, and observable: Guitar
 * Hero III showed THREE live-looking contexts for one dispatch, stealing each
 * other`s reservations, with every PUTLLC failing "no reservation". */
void spu_coh_unregister(spu_context* ctx)
{
    if (!ctx) return;
    /* Under the lock-line lock, which every walker of s_coh_ctxs holds: a
     * notifier that loaded this pointer just before removal would
     * otherwise go on dereferencing it after the job returned and its stack
     * (or its whole async thread) was gone. GH3 at -O2 crashed that way in
     * spu_coh_notify_write, reading a freed thread stack. */
    spu_lockline_lock();
    for (unsigned i = 0; i < s_coh_n; i++) {
        if (s_coh_ctxs[i] != ctx) continue;
        s_coh_ctxs[i] = s_coh_ctxs[--s_coh_n];   /* order does not matter */
        break;
    }
    __atomic_store_n(&ctx->coh_listed, 0, __ATOMIC_RELAXED);
    spu_lockline_unlock();
    spu_ll_wait_ctx(ctx);   /* a wake taken before the removal may still hold ctx */
}

/* Drop every registered context that lies in [lo, hi) -- a host thread's
 * stack, called as that thread exits. A stack-local context still registered
 * then has leaked past its unregister; the next walker would read an unmapped
 * stack (GH3 at the end of a Havok task: spu_coh_notify_write faulting).
 * ponytail: safety net that also names the leak; find the path that skips
 * spu_coh_unregister if it keeps firing. */
void spu_coh_forget_range(uintptr_t lo, uintptr_t hi)
{
    /* Wait on each dropped context's own wakes after the unlock. A rare path,
     * so the list is heap-allocated; with no memory, wait on each under the
     * lock instead (the wakes run without it). */
    spu_context* few[8];
    spu_context** dropped = few;
    unsigned nd = 0, cap = 8;
    spu_lockline_lock();
    for (unsigned i = 0; i < s_coh_n;) {
        spu_context* c = s_coh_ctxs[i];
        if ((uintptr_t)c >= lo && (uintptr_t)c < hi) {
            static int _n = 0;
            if (PS3_LOG_FIRST(_n, 16))
                fprintf(stderr, "[spu-coh] leaked ctx %p (img=%d) dropped at thread exit\n",
                        (void*)c, c->image_id);
            s_coh_ctxs[i] = s_coh_ctxs[--s_coh_n];   /* re-check slot i */
            if (nd == cap) {
                spu_context** grown = (spu_context**)malloc(cap * 2u * sizeof(*grown));
                if (grown) {
                    memcpy(grown, dropped, nd * sizeof(*grown));
                    if (dropped != few) free(dropped);
                    dropped = grown;
                    cap *= 2u;
                }
            }
            if (nd < cap) dropped[nd++] = c;
            else spu_ll_wait_ctx(c);
        } else {
            i++;
        }
    }
    spu_lockline_unlock();
    for (unsigned i = 0; i < nd; i++) spu_ll_wait_ctx(dropped[i]);
    if (dropped != few) free(dropped);
}

/* Hot paths use the inline spu_coh_is_reserved_fast (spu_coherency.h). */
int spu_coh_is_reserved(uint32_t addr) { return spu_coh_is_reserved_fast(addr); }

/* A DMA PUT is issued BY an SPU, and hardware does not take that SPU's own
 * reservation away for its own MFC write -- the MFC is part of the same SPE.
 * Our notify had no way to say "everyone but me", so an SPU that reserved a
 * line and then DMA'd a buffer overlapping it killed its own reservation and
 * its next PUTLLC could never succeed. Guitar Hero III's job policy module
 * livelocks exactly there: 16 million atomic ops on one line, every PUTLLC
 * failing for "no reservation", 600k of them self-inflicted.
 *
 * The PUTLLC path already guards this case by dropping its own reservation
 * before notifying; this gives the DMA path the same ability. */
/* ppu_loader.cpp, when linked. The loader is compiled per game, so the host,
 * the fixtures and any build without it have no PPU reservations to break.
 * POSIX: a weak no-op definition the loader's overrides (a weak undefined
 * reference is not enough: ld64 only lets those stay unresolved for dylib
 * symbols). link.exe/lld-link: the linker's own default (see ppu_gcm_pump in
 * ppu_loader.cpp). */
#if defined(_MSC_VER)
void ppu_resv_break_line(uint32_t ea);
void ppu_resv_break_line_absent(uint32_t ea) { (void)ea; }
#pragma comment(linker, "/alternatename:ppu_resv_break_line=ppu_resv_break_line_absent")
#else
__attribute__((weak)) void ppu_resv_break_line(uint32_t ea) { (void)ea; }
#endif

/* ===========================================================================
 * GETLLAR without the lock-line lock
 *
 * Every SPURS policy module polls its workload lines with GETLLAR, so taking
 * the one global lock for each poll serialized every SPU on a 128-byte copy.
 * A poll is almost always a context that is already in s_coh_ctxs
 * re-reading a line that is already marked, and for that case the lock buys
 * nothing the reservation itself does not:
 *
 *   reader (spu_coh_reserve_fast + caller)    writer (any notifier caller)
 *     resv_valid = 0, resv_ea = ea,             store the new line data
 *     resv_valid = 1                            spu_coh_writer_fence()
 *     seq_cst fence                             load resv_valid / resv_ea
 *     copy the line                             if they cover the line:
 *                                                 LR, resv_valid = 0
 *
 * This is the store-buffering (Dekker) shape: with a seq_cst fence between the
 * store and the load on both sides, the two fences are ordered, so at least
 * one side sees the other. Either the reader's copy already holds the write
 * (an ordinary GETLLAR after the store), or the writer sees the reservation
 * and ends it -- the reader may then hold a stale or torn copy, but its
 * PUTLLC fails and it has SPU_EVENT_LR, exactly as for a write landing just
 * after a locked GETLLAR. A writer that loads stale resv_valid/resv_ea is one
 * whose fence came first, so the copy already holds its data; at worst it
 * ends the new reservation spuriously. What the reader gives up is a copy
 * atomic against a writer's multi-store critical section, but such a copy is
 * always followed by that writer's notify, so the reservation is ended.
 *
 * Two preconditions keep every writer of the line on that right-hand side:
 *  - the line is marked hard (spu_coh_is_hard), before the fence and again
 *    after it. A hard line's stores all take the notifier; a line softens only
 *    when the softener's walk, after its own fence, finds no holder, so either
 *    it sees this reservation and keeps the line hard or the second look sees
 *    the line soft and takes the lock ("Softening").
 *  - ctx is already in s_coh_ctxs (coh_listed). The entry was added under the
 *    lock by an earlier GETLLAR of this same thread, so any writer whose
 *    critical section could overlap this read walks past it.
 * Anything else takes the lock and spu_coh_reserve as before.
 *
 * Writers still hold the lock-line lock, so they stay serialized with each
 * other and with PUTLLC's compare-and-commit; only the reader stopped
 * waiting. resv_valid and resv_ea are accessed atomically on both sides of
 * the race; everything else about a reservation is still only touched by the
 * owning thread or under the lock.
 * ===========================================================================*/
static inline void spu_coh_writer_fence(void) { __atomic_thread_fence(__ATOMIC_SEQ_CST); }

static inline int spu_coh_holds(const spu_context* c, uint32_t line)
{
    return __atomic_load_n(&c->resv_valid, __ATOMIC_RELAXED) &&
           (__atomic_load_n(&c->resv_ea, __ATOMIC_RELAXED) & ~127u) == line;
}

int spu_coh_reserve_fast(spu_context* ctx, uint32_t ea)
{
    if (!ctx || !__atomic_load_n(&ctx->coh_listed, __ATOMIC_RELAXED) ||
        !spu_coh_is_hard(ea))
        return 0;
    SPU_COH_FAST_WINDOW();
    /* Retire any older reservation before retargeting it. The fence is what
     * the argument above rests on. */
    __atomic_store_n(&ctx->resv_valid, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&ctx->resv_ea, ea, __ATOMIC_RELAXED);
    __atomic_store_n(&ctx->resv_valid, 1, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    /* Softened since the check above: the softener's walk may have missed
     * this reservation (see "Softening"), so take the lock, which hardens the
     * line before the copy. */
    if (!spu_coh_is_hard(ea)) {
        __atomic_store_n(&ctx->resv_valid, 0, __ATOMIC_RELAXED);
        return 0;
    }
    return 1;
}

unsigned long g_spu_coh_softened = 0;   /* lines softened (spu_coh_soft_try), under the lock */
/* The last spu_coh_notify_write: its line, and whether it ended a reservation
 * there. Under the lock. */
static uint32_t s_notify_line = 0xFFFFFFFFu;
static int s_notify_hit;

/* Soften a hard line no SPU holds any more ("Softening" above). Lock held, from
 * a PPU store's locked path, after its notify. */
void spu_coh_soft_try_impl(uint32_t ea)
{
    const uint32_t line = ea >> SPU_COH_LINE_SHIFT;
    const uint32_t la = line << SPU_COH_LINE_SHIFT;
    if (s_soften_off || spu_coh_soft_bit(line, __ATOMIC_RELAXED) ||
        !((s_coh_bitmap[line >> 3] >> (line & 7)) & 1u))
        return;
    /* A store that just ended a reservation leaves the line hard: its SPU is
     * likely to reserve it again, and the GETLLAR fast path needs it hard. */
    const int notified = s_notify_line == la, ended = s_notify_hit;
    s_notify_line = 0xFFFFFFFFu;
    if (notified && ended) return;
    for (spu_coh_watch* w = s_coh_watches; w; w = w->next)
        if (w->line == la) return;
    if (!notified)   /* else the notify just walked the holders */
        for (unsigned i = 0; i < s_coh_n; i++)
            if (s_coh_ctxs[i] && spu_coh_holds(s_coh_ctxs[i], la)) return;
    if (spu_coh_soft_pinned(line)) return;
    spu_coh_soft_publish();
    /* Shut the line's soft stores out and wait out any that read the gate
     * open: none can run until the unlock. */
    const uint32_t cur = __atomic_load_n(&s_soft_gate, __ATOMIC_RELAXED);
    const uint32_t gate = (!cur || cur == line + 1u) ? line + 1u : SPU_COH_SOFT_ALL;
    __atomic_store_n(&s_soft_gate, gate, __ATOMIC_SEQ_CST);
    for (unsigned i = 0; i < SPU_COH_SOFT_SLOTS; i++)
        for (;;) {
            const uint32_t s = __atomic_load_n(&s_soft_slot[i].line, __ATOMIC_SEQ_CST);
            if (!s || (gate != SPU_COH_SOFT_ALL && s != gate)) break;
            spu_ll_pause();
        }
    const unsigned char bit = (unsigned char)(1u << (line & 7));
    __atomic_fetch_or(&spu_coh_soft_g[line >> 3], bit, __ATOMIC_SEQ_CST);
    /* Pairs with spu_coh_reserve_fast's fence and second look. */
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    for (unsigned i = 0; i < s_coh_n; i++)
        if (s_coh_ctxs[i] && spu_coh_holds(s_coh_ctxs[i], la)) {
            __atomic_fetch_and(&spu_coh_soft_g[line >> 3], (unsigned char)~bit, __ATOMIC_SEQ_CST);
            return;
        }
    g_spu_coh_softened++;
}

void spu_coh_notify_write_except(uint32_t ea, const void* self)
{
    uint32_t line = ea & ~127u;
    ppu_resv_break_line(ea);
    spu_coh_writer_fence();
    spu_coh_wake_watches(line);
    for (unsigned i = 0; i < SPU_COH_PREFETCH; i++) spu_coh_prefetch_holder(i);
    for (unsigned i = 0; i < s_coh_n; i++) {
        spu_coh_prefetch_holder(i + SPU_COH_PREFETCH);
        spu_context* c = s_coh_ctxs[i];
        if (!c || (const void*)c == self) continue;
        if (spu_coh_holds(c, line)) {
            SPU_EVENT_SET(c, SPU_EVENT_LR);
            __atomic_store_n(&c->resv_valid, 0, __ATOMIC_RELAXED);
            g_spu_lr_raise++;
            spu_ll_wake_later(c);
        }
    }
}

/* aph: title hooks on SPU DMA of one guest structure (game/stubs.cpp, the
 * A Crack in Time collision command record). NULL for every other title.
 *   g_coh_write_hook     -- every write spu_coh_notify_write is told of: a PPU
 *                           store / stwcx. / vector store, or an SPU atomic, into
 *                           a reserved line (DMA PUTs use the _except variant
 *                           and are not reported). Lock-line lock held.
 *   g_spu_get_copy_hook  -- a DMA GET; returns 1 if it made the copy itself.
 *   g_spu_put_skip_hook  -- a DMA PUT into a reserved line, lock held; returns 1
 *                           to drop the copy (the transfer still completes). */
void (*g_coh_write_hook)(uint32_t ea) = 0;
int  (*g_spu_get_copy_hook)(void* spu, const uint8_t* ls, uint32_t lsa, uint32_t ea, uint32_t size,
                            uint8_t* dst, const uint8_t* src) = 0;
int  (*g_spu_put_skip_hook)(void* spu, const uint8_t* ls, uint32_t lsa, uint32_t ea, uint32_t size) = 0;

void spu_coh_notify_write(uint32_t ea)
{
    g_spu_coh_writes++;
    if (g_coh_write_hook) g_coh_write_hook(ea);
    uint32_t line = ea & ~127u;
    int hit = 0;
    ppu_resv_break_line(ea);
    spu_coh_writer_fence();
    spu_coh_wake_watches(line);
    for (unsigned i = 0; i < SPU_COH_PREFETCH; i++) spu_coh_prefetch_holder(i);
    for (unsigned i = 0; i < s_coh_n; i++) {
        spu_coh_prefetch_holder(i + SPU_COH_PREFETCH);
        spu_context* c = s_coh_ctxs[i];
        if (!c) continue;
        if (spu_coh_holds(c, line)) {
            SPU_EVENT_SET(c, SPU_EVENT_LR);
            __atomic_store_n(&c->resv_valid, 0, __ATOMIC_RELAXED);   /* reservation lost, PUTLLC must fail */
            /* SPU_PUTLLC_WHY=1: name the agent that killed it. A PUTLLC that
             * always fails for "no reservation" is useless without knowing who
             * took it away -- a peer SPU, or the PPU committing to the line. */
            { static int s_w = -1;
              if (s_w < 0) s_w = getenv("SPU_PUTLLC_WHY") ? 1 : 0;
              if (s_w) { static unsigned long long n;
                  if ((++n % 200000) == 1)
                      fprintf(stderr, "[resv-lost] %llu: line 0x%08X taken from img=%d ctx=%p\n",
                              n, line, c->image_id, (void*)c); } }
            g_spu_lr_raise++;
            hit = 1;
            /* The event_status store has to be visible before the wake. The
             * waiter re-polls its predicate on a timeout as well, so a
             * straggling store costs latency and not the wakeup itself. */
            spu_ll_wake_later(c);
        }
    }
    s_notify_line = line;   /* for spu_coh_soft_try_impl, which follows under the same lock */
    s_notify_hit = hit;
}

/* aph: wake every parked SPU now. A Crack in Time posts its SPU jobs
 * with plain stores (no lock-line notify reaches the idle SPURS kernels),
 * then the main thread waits on them -- about nine submit/wait round trips
 * per view per frame (func_004DFDF0). An idle lane only noticed the new work
 * when its spu_lr_wait bound ran out (SPU_LR_WAIT_US), so every round trip
 * paid that bound. Called at the entry of the game's job/batch waits
 * (patch_lift step "spu kick"): each parked lane gets a reservation-lost
 * event, re-reads its workload state at once and finds the job. A spurious
 * LR event is harmless -- the kernel re-polls and parks again.
 * MEASURED 2026-10-18 (Galacton, standing still, 2x2 runs, order swapped):
 * no effect -- frame-waits stayed ~135 ms/s and frame times moved only with
 * run order. The waits are the jobs' own run time (igMobyPreRender ~1.4 ms a
 * frame), not lane pickup. So it is OFF by default; SPU_KICK_ON_WAIT=1 turns
 * it on. */
unsigned long g_spu_kicks = 0;
void aph_spu_kick(void)
{
    static int s_on = -1;
    if (s_on < 0) { const char* e = getenv("SPU_KICK_ON_WAIT"); s_on = e ? atoi(e) != 0 : 0; }
    if (!s_on) return;
    spu_lockline_lock();
    for (unsigned i = 0; i < s_coh_n; i++) {
        spu_context* c = s_coh_ctxs[i];
        if (!c || !c->resv_valid) continue;
        SPU_EVENT_SET(c, SPU_EVENT_LR);
        __atomic_store_n(&c->resv_valid, 0, __ATOMIC_RELAXED);
        g_spu_lr_raise++;
        spu_ch_wake(c);
    }
    spu_lockline_unlock();
    g_spu_kicks++;
}

#ifdef __cplusplus
}
#endif
