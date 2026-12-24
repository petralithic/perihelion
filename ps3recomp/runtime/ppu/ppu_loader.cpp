/* The PPU core's C half: guest loads and stores, reservations, and lv2 dispatch. The rest is
 * crates/runtime/src/ppu (image.rs, start.rs, dispatch.rs), where this goes next. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../platform/win32_compat.h"   /* Win32 types, interlocked ops, Sleep and GetTickCount64 */
#include "ps3emu/error_codes.h"
#ifndef _WIN32
#include <sys/mman.h>   /* the fastmem view */
#include <signal.h>
#include <unistd.h>
#endif

#include "ppu_tls.h"   /* PPU_THREAD_LOCAL, without a second ppu_context */
#define PPU_NO_INLINE_LOADS   /* this file defines the out-of-line accessors */
#include "ppu_recomp.h"
#include "../spu/spu_coh_bitmap.h"   /* spu_coh_line_reserved, for the stores */
#include "ps3emu/log_first.h"
#include "ps3emu/ps3_ftrace.h"   /* PS3_FTRACE timeline */
#include "../memory/vm.h"

extern "C" uint8_t* vm_base;   /* defined by the host */
extern "C" void ppu_dump_guest_stack(ppu_context*, const char*);

/* PPU <-> SPU lock-line coherence (runtime/spu/spu_coherency.c). A store by
 * lifted guest code into a 128-byte line an SPU has reserved with GETLLAR has
 * to serialize through the SPU lock-line lock, or it can land inside a PUTLLC's
 * compare and be written straight back over; and it has to raise SPU_EVENT_LR,
 * which is how an SPURS idle service parked in `rdch SPU_RdEventStat` finds out
 * work was posted. The stores test the bitmap inline (spu_coh_line_reserved):
 * a pointer that stays NULL until an SPU reserves its first line, so an
 * ordinary store pays one branch. */
extern "C" int  spu_coh_is_reserved(uint32_t addr);
extern "C" void spu_lockline_lock(void);
extern "C" void spu_lockline_unlock(void);
extern "C" void spu_coh_notify_write(uint32_t addr);
extern "C" unsigned long g_ppu_coh_stores;   /* spu_coherency.c: PPU stores into reserved lines, for the [mem] line */
/* spu_channels.c's line ring (APH_LINE_RING): -1 until its first note, 0 off. */
extern "C" int  g_aph_ring_on;
extern "C" void aph_ring_note(char op, uint32_t id, uint32_t pc, uint32_t ea, int only_if_changed);

/* ---------------------------------------------------------------------------
 * lwarx/stwcx. cross-thread reservation invalidation.
 *
 * The recompiled lwarx sets ctx->reserve_addr = ea; stwcx checks
 * (reserve_addr == ea) && ppu_stwcx32(ea, reserved_value, new). ppu_stwcx32 is a
 * value-CAS, which is ABA-VULNERABLE: for a lock-free free-list pop
 * (`lwarx head; next=*head; stwcx next,head`), a concurrent pop+push that
 * restores head to its old value lets a stale stwcx succeed -> the popped `next`
 * points at a reused block -> heap corruption. Real PPC loses the reservation on
 * ANY store to the granule, so that stale stwcx would FAIL.
 *
 * We emulate that: on a SUCCESSFUL stwcx (a real store landed), break every
 * OTHER thread's reservation on the same address by clobbering its reserve_addr
 * to an impossible value (bit 32 set -> never equals a (uint32_t) guest ea), so
 * that thread's own `reserve_addr == ea` guard fails and it retries. This is the
 * exact mechanism the guest's lock-free allocator/free-lists rely on, and it
 * fixes the LBP loader's nondeterministic heap corruption (OOM aborts + hangs).
 * Only stwcx-mediated updates are covered (the common lock-free-stack case);
 * that's where the game's atomics live, and it keeps the hot vm_write path free.
 *
 * The break alone (v1) still had a residual window: a break could land between a
 * thread's inline `reserve_addr==ea` guard and its CAS. So we ALSO serialize
 * recheck+CAS+break under one lock and RE-VALIDATE the caller's own reservation
 * (via thread-local g_active_ctx) inside that critical section -- exact PPC
 * reservation semantics. stwcx is a sync point (rare vs vm_write), so a single
 * lock is cheap enough; shard by address later if it shows up in a profile.
 * -----------------------------------------------------------------------*/
extern "C" ppu_context* ppu_active_ctx(void);   /* crates/runtime ppu/dispatch.rs */
#define g_active_ctx ppu_active_ctx()
#define PPU_RESV_MAX 128
#define PPU_RESV_INVALID 0x100000000ull   /* out of (uint32_t) ea range */
static ppu_context* g_resv_ctxs[PPU_RESV_MAX];
static volatile LONG g_resv_ctx_n = 0;
/* A reservation and the stores that must break it, store-buffering style:
 *
 *   lwarx (ppu_resv_publish, lifted code)      a store (stwcx. CAS, SPU commit,
 *     reserve_addr = ea (relaxed)                plain store into a reserved line)
 *     seq_cst fence                              the store
 *     load the word                              seq_cst fence (ppu_resv_store_fence)
 *                                                load each reserve_addr, break it
 *
 * The two fences are ordered, so either the load sees the store, or the walk
 * sees the reservation and breaks it. lwarx used to load first and publish
 * after: a pop and push that put the old value back between the two were
 * never seen by either walk, and the stwcx. value-CAS then succeeded (ABA).
 * reserve_addr is written by its own thread and by breakers, so every access
 * outside lifted code is atomic (relaxed; the fences order them). */
static inline void ppu_resv_store_fence(void) { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
static inline uint64_t resv_addr_load(ppu_context* c) { return __atomic_load_n(&c->reserve_addr, __ATOMIC_RELAXED); }
static inline void resv_addr_break(ppu_context* c) { __atomic_store_n(&c->reserve_addr, PPU_RESV_INVALID, __ATOMIC_RELAXED); }
/* Lines a PPU thread has ever reserved (ppu_memory.h). Bit 0 is set when the
 * first context registers: a stwcx. leaves reserve_addr at 0, which the
 * walks below treat as a reservation of line 0. */
uint8_t ppu_resv_line_g[1u << 22];   /* declared extern "C" in the lifter's ppu_recomp.h */
static inline void resv_line_mark(uint32_t ea)
{
    uint8_t* b = &ppu_resv_line_g[ea >> 10];
    const uint8_t m = (uint8_t)(1u << ((ea >> 7) & 7u));
    if (!(__atomic_load_n(b, __ATOMIC_RELAXED) & m)) __atomic_fetch_or(b, m, __ATOMIC_RELAXED);
}
static inline int resv_line_marked(uint32_t ea)
{
    return (__atomic_load_n(&ppu_resv_line_g[ea >> 10], __ATOMIC_RELAXED) >> ((ea >> 7) & 7u)) & 1;
}
/* Sharded by address: a single global lock convoyed all stwcx (workers spinning
 * on a descheduled holder -> loader too slow to finish jobs). Shard by the
 * 16-byte-block of ea so unrelated structures never serialize; same-structure
 * contention (which is inherent) still serializes on one slot. */
#define PPU_RESV_LOCKS 1024
static volatile LONG g_resv_locks[PPU_RESV_LOCKS];
extern "C" void ppu_resv_register(ppu_context* c)
{
    /* Once per context. Contexts are the thread table's own slots, reused by
     * every thread that takes the slot, and A Crack in Time creates a thread
     * per autosave and per async load (50 in the owner's 9 minutes): appending
     * each time filled the 128 entries in ~25 minutes, after which a slot used
     * for the first time was never registered -- its reservations not broken
     * by other threads' stores, and missing from [WATCHDOG]. The entry is
     * written before the count that publishes it (readers stop at the count). */
    static volatile LONG s_reg_lock;
    while (InterlockedExchange(&s_reg_lock, 1)) YieldProcessor();
    long n = g_resv_ctx_n; if (n > PPU_RESV_MAX) n = PPU_RESV_MAX;
    int known = 0;
    for (long i = 0; i < n; i++) if (g_resv_ctxs[i] == c) { known = 1; break; }
    if (!known && n < PPU_RESV_MAX) { resv_line_mark(0); g_resv_ctxs[n] = c; InterlockedIncrement(&g_resv_ctx_n); }
    InterlockedExchange(&s_reg_lock, 0);
}
/* Break every PPU reservation in ea's 128-byte line, except the calling
 * thread's own. The Cell reservation granule is the LINE, not the word: an SPU
 * PUTLLC that rewrites other words of a line must fail a PPU lwarx/stwcx. on
 * it, and the per-word value-CAS cannot see that. Havok keeps its job queue in
 * lines both sides update; letting the PPU commit over an SPU update corrupted
 * the queue into a cycle that an SPU task then walked forever.
 * Called (via spu_coh_notify_write) for every write to an SPU-reserved line. */
extern "C" void ppu_resv_break_line(uint32_t ea)
{
    const uint32_t line = ea & ~127u;
    ppu_resv_store_fence();
    if (!resv_line_marked(line)) return;   /* no PPU thread ever reserved this line */
    long n = g_resv_ctx_n; if (n > PPU_RESV_MAX) n = PPU_RESV_MAX;
    for (long i = 0; i < n; i++) {
        ppu_context* c = g_resv_ctxs[i];
        /* aph: the thread-local read (a call on macOS) only when a
         * reservation matches, which almost no scan finds. */
        const uint64_t r = c ? resv_addr_load(c) : PPU_RESV_INVALID;
        if (r < PPU_RESV_INVALID && ((uint32_t)r & ~127u) == line && c != g_active_ctx)
            resv_addr_break(c);
    }
}
static inline volatile LONG* resv_slot(uint64_t ea) { return &g_resv_locks[((uint32_t)ea >> 4) & (PPU_RESV_LOCKS - 1)]; }
static inline void resv_lock(volatile LONG* L)
{
    while (_InterlockedExchange(L, 1)) {
        unsigned spins = 0;
        while (*L) { YieldProcessor(); if (++spins >= 1024u) { spins = 0; SwitchToThread(); } }
    }
}
static inline void resv_unlock(volatile LONG* L) { _InterlockedExchange(L, 0); }
static inline void ppu_resv_break(uint64_t addr)   /* MUST hold g_resv_lock */
{
    uint64_t a = (uint32_t)addr;   /* match the inline guard: reserve_addr holds (uint32_t)ea */
    ppu_resv_store_fence();
    if (!resv_line_marked((uint32_t)a)) return;
    long n = g_resv_ctx_n; if (n > PPU_RESV_MAX) n = PPU_RESV_MAX;
    for (long i = 0; i < n; i++) {
        ppu_context* c = g_resv_ctxs[i];
        if (c && resv_addr_load(c) == a) resv_addr_break(c);
    }
}

/* stwcx./stdcx. store-conditional (see ppu_recomp.h). Under the reservation lock:
 * re-validate the caller's reservation (broken by any concurrent committer),
 * CAS iff the big-endian word still equals `expected`, and on success break every
 * other thread's reservation on that word so their stwcx retries. */
template <class T> static inline int resv_store_conditional(uint64_t ea, T exp_raw, T new_raw)
{
    ppu_context* self = g_active_ctx;
    volatile LONG* L = resv_slot(ea);   /* ea and ea+4 share a 16-byte-block slot */
    resv_lock(L);
    if (self && resv_addr_load(self) != (uint32_t)ea) { resv_unlock(L); return 0; }   /* reservation lost */
    /* On a line an SPU has reserved, take the lock-line lock around the CAS and
     * notify: the same serialization the coherent stores use, so a PPU commit
     * cannot land inside an SPU PUTLLC's compare/commit window (nor the
     * reverse), and the reserving SPU gets its lost-reservation event. */
    const int coh = spu_coh_is_reserved((uint32_t)ea);
    if (coh) {
        spu_lockline_lock();
        /* Re-check under the lock-line lock: an SPU commit to this line between
         * the check above and here has broken the reservation (SPU commits call
         * ppu_resv_break_line with this lock held). */
        if (self && resv_addr_load(self) != (uint32_t)ea) { spu_lockline_unlock(); resv_unlock(L); return 0; }
        spu_coh_soft_enter((uint32_t)ea, (uint32_t)sizeof(T));
        g_ppu_coh_stores++;
    }
    const int ok = __atomic_compare_exchange_n((T*)(vm_base + (uint32_t)ea), &exp_raw, new_raw,
                                               0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST) ? 1 : 0;
    if (coh) {
        if (ok) spu_coh_notify_write((uint32_t)ea);
        spu_lockline_unlock();
    }
    if (ok) for (uint32_t i = 0; i < sizeof(T); i += 4) ppu_resv_break(ea + i);
    resv_unlock(L);
    if (__builtin_expect(g_aph_ring_on != 0, 0) && ok)
        aph_ring_note('C', self ? (uint32_t)self->thread_id : 0u, self ? (uint32_t)self->lr : 0u, (uint32_t)ea, 0);
    return ok;
}
extern "C" int ppu_stwcx32(uint64_t ea, uint32_t expected, uint32_t val)
{
    return resv_store_conditional<uint32_t>(ea, __builtin_bswap32(expected), __builtin_bswap32(val));
}
extern "C" int ppu_stdcx64(uint64_t ea, uint64_t expected, uint64_t val)
{
    return resv_store_conditional<uint64_t>(ea, __builtin_bswap64(expected), __builtin_bswap64(val));
}

/* Guest address-space size (host sets this); 0 = unchecked. Bounds-checking
 * turns a stray pointer in lifted code into a logged bad-access returning 0
 * instead of a host segfault -- so a first-boot run reveals the next wall
 * rather than dying. */
extern "C" uint32_t ppu_vm_size = 0;



/* The lifted code's inline guest-memory gate (ppu_recomp.h, ppu_inl_ok): the
 * same test as vm_fast_ok below, as one snapshot the lifted translation units
 * read as const. Filled by ppu_run before the first guest instruction, after
 * the host has settled vm_base, the VM size and the GCM window; until then
 * span 0 sends every access the slow way. */
typedef struct { uint8_t* base; uint64_t span; uint32_t lo, hole; } ppu_inl_cfg_t;
extern "C" uint32_t ppu_hle_inject_base;
extern "C" { ppu_inl_cfg_t ppu_inl_cfg = { 0, 0, 0x10000u, 0 }; }
/* A port whose lifted code is built with PPU_INL_NO_HOLE sets this before
 * ppu_run: the window then ends below the GCM control page instead of the
 * lifted code testing for it on every access (A Crack in Time keeps that page
 * above the window anyway, so its window is unchanged). */
extern "C" { int ppu_inl_clip_hole = 0; }
/* A lift built with PPU_SO_ALWAYS_ZERO (ppu_recomp.h) copies a constant 0 for XER[SO];
 * an OE=1 instruction or mtxer that would set it lands here instead of running on. */
extern "C" __attribute__((noreturn, cold)) void ppu_so_set_fatal(uint32_t addr)
{
    fprintf(stderr, "[ppu] FATAL: guest 0x%08X sets XER[SO], which this build (PPU_SO_ALWAYS_ZERO) "
                    "assumes never happens: rebuild without it\n", addr);
    abort();
}
/* The lifted code's vector / byte-reversed / dcbz store into a line an SPU
 * has reserved (ppu_recomp.h, ppu_vst): the same serialization as the scalar
 * coherent stores (VM_WRITE_COH) -- under the lock-line lock, so it cannot
 * land inside a PUTLLC's compare/commit, and with the reserving SPU told. */
extern "C" void ppu_vst_coh(uint32_t ea, const void* src, uint32_t n)
{
    if (!spu_coh_soft_store(ea, vm_base + ea, src, n)) {   /* a soft line's unmarked quads: lock-free */
        spu_lockline_lock();
        spu_coh_soft_enter(ea, n);
        g_ppu_coh_stores++;
        memcpy(vm_base + ea, src, n);
        spu_coh_notify_write(ea);
        spu_coh_soft_try(ea);   /* no SPU holds it any more: the next stores skip the lock */
        spu_lockline_unlock();
    }
    if (__builtin_expect(g_aph_ring_on != 0, 0))
        aph_ring_note('V', g_active_ctx ? (uint32_t)g_active_ctx->thread_id : 0u, g_active_ctx ? (uint32_t)g_active_ctx->lr : 0u, ea, 0);
}
#if defined(PPU_FASTMEM)
/* PPU_FASTMEM (ppu_recomp.h): the lifted code's guest loads and stores make no
 * range test. They go through a second view of the guest arena -- the same
 * pages, mapped again (vm_arena_view: mach_vm_remap on Darwin, the arena's memfd on
 * Linux) -- in which everything that is not
 * ordinary memory is PROT_NONE: the null page [0, lo), [lo + span, 4 GB), and
 * a guard on each side of it. An access there faults; this handler decodes the faulting
 * load/store, performs it with vm_read* / vm_write* (exactly what the inline
 * test's slow path called), writes the loaded value into the destination
 * register as the raw (unswapped) bytes the instruction would have loaded, and
 * resumes after it. Stores into SPU-reserved lines are still tested inline
 * (spu_coh_bitmap_g), so the coherent store path never needs a fault. With
 * diagnostics on (span 0) the whole view is PROT_NONE and every lifted access
 * takes the runtime path, as before. Only the lifted translation units ever
 * see the view's address (ppu_inl_cfg.base); the runtime keeps vm_base. */
static uint8_t* s_fm_view = 0;
static struct sigaction s_fm_prev[2];
static volatile long s_fm_faults = 0;
extern "C" long ppu_fastmem_faults(void) { return s_fm_faults; }
/* The guest accessors the Rust handler performs a faulting access with, by log2 of its size. */
typedef struct { uint64_t (*read[4])(uint32_t); void (*write[4])(uint32_t, uint64_t); } ppu_fastmem_mem;
static uint64_t fm_r8(uint32_t g) { return vm_read8(g); }
static uint64_t fm_r16(uint32_t g) { return vm_read16(g); }
static uint64_t fm_r32(uint32_t g) { return vm_read32(g); }
static uint64_t fm_r64(uint32_t g) { return vm_read64(g); }
static void fm_w8(uint32_t g, uint64_t v) { vm_write8(g, (uint8_t)v); }
static void fm_w16(uint32_t g, uint64_t v) { vm_write16(g, (uint16_t)v); }
static void fm_w32(uint32_t g, uint64_t v) { vm_write32(g, (uint32_t)v); }
static void fm_w64(uint32_t g, uint64_t v) { vm_write64(g, v); }
static const ppu_fastmem_mem s_fm_mem = { { fm_r8, fm_r16, fm_r32, fm_r64 }, { fm_w8, fm_w16, fm_w32, fm_w64 } };
/* Perihelion's crates/runtime (ppu/ffi.rs): decodes the faulting load/store from the signal
 * context (Darwin's or Linux's layout), performs it through s_fm_mem and steps past it. */
extern "C" int ppu_fastmem_emulate(void* uc, uintptr_t far, uintptr_t view, const ppu_fastmem_mem* mem);
extern "C" int vm_arena_view(uint8_t* view, const uint8_t* base, uint64_t len);
extern "C" void rsx_ww_set_view(uint8_t* view, uint32_t lo, uint64_t span);   /* rsx::writewatch */
/* Returns 1 when the fault was a lifted guest access and has been emulated. */
static int fm_emulate(void* uc, uintptr_t far)
{
    if (!ppu_fastmem_emulate(uc, far, (uintptr_t)s_fm_view, &s_fm_mem)) return 0;
    const long nf = __atomic_add_fetch(&s_fm_faults, 1, __ATOMIC_RELAXED);
    if ((nf & 0x3FFF) == 0 || nf <= 4)
        fprintf(stderr, "[ppu] fastmem: %ld faults emulated (last guest 0x%08X)\n", nf, (uint32_t)(far - (uintptr_t)s_fm_view));
    return 1;
}
static void fm_fault(int sig, siginfo_t* si, void* uc)
{
    /* A fault inside the view's ordinary memory is not a range fault: a host that
     * write-protects guest pages (and the view's copies with them, vm_arena_view_base)
     * handles it before or after us. Emulating it here would store into the protected
     * arena page from inside this handler. */
    if (s_fm_view && si) {
        const uintptr_t a = (uintptr_t)si->si_addr, o = (uintptr_t)s_fm_view + ppu_inl_cfg.lo;
        if (!(a - o < ppu_inl_cfg.span) && fm_emulate(uc, a)) return;
    }
    const struct sigaction& prev = s_fm_prev[sig == SIGBUS];
    if ((prev.sa_flags & SA_SIGINFO) && prev.sa_sigaction) { prev.sa_sigaction(sig, si, uc); return; }
    if (prev.sa_handler && prev.sa_handler != SIG_DFL && prev.sa_handler != SIG_IGN) { prev.sa_handler(sig); return; }
    struct sigaction dfl; memset(&dfl, 0, sizeof dfl); dfl.sa_handler = SIG_DFL; sigemptyset(&dfl.sa_mask);
    sigaction(sig, &dfl, NULL);                       /* re-run the access and die as before */
}
/* The view, or NULL: the lifted code makes no range test, so the caller must stop. */
/* The view sits at PPU_FASTMEM_BASE (ppu_recomp.h), which the lifted code uses as
 * an immediate. Reserved by a constructor, before the process maps much else, with a
 * guard on each side: a lifted base + displacement that wraps past either end of guest
 * space faults there and is performed at the wrapped address (crates/runtime
 * ppu/fastmem.rs, GUARD). */
static const uint64_t s_fm_guard = 0x10000ull;
static const uint64_t s_fm_size = 0x100000000ull + 2 * s_fm_guard;
static void* s_fm_resv = NULL;
__attribute__((constructor)) static void ppu_fastmem_reserve(void)
{
    void* const at = (void*)(uintptr_t)(PPU_FASTMEM_BASE - s_fm_guard);
    void* r = mmap(at, (size_t)s_fm_size, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    if (r == MAP_FAILED) return;
    if (r != at) { munmap(r, (size_t)s_fm_size); return; }
    s_fm_resv = (void*)(uintptr_t)PPU_FASTMEM_BASE;
}
static uint8_t* ppu_fastmem_view(uint32_t lo, uint64_t span)
{
    if (!s_fm_view) {
        void* r = s_fm_resv;
        if (!r) { fprintf(stderr, "[ppu] fastmem: 0x%llX is taken\n", (unsigned long long)PPU_FASTMEM_BASE); return NULL; }
        /* Only [0, 0xE0000000) of the arena is ever ordinary memory (SPU_RAW_BASE caps
         * ppu_inl_cfg_refresh's window), and a host that maps no more than that (the
         * loader fixtures) has nothing past it to remap: the rest of the view stays the
         * reservation's PROT_NONE pages. */
        /* Darwin remaps the arena's pages; Linux maps the arena's memfd again, so the
         * arena must come from vm_arena_reserve(1) there (crates/runtime ppu/arena.rs). */
        if (vm_arena_view((uint8_t*)r, vm_base, 0xE0000000ull) != 0) {
            fprintf(stderr, "[ppu] fastmem: mapping the guest view failed (a shared arena from vm_arena_reserve?)\n");
            munmap((uint8_t*)r - s_fm_guard, (size_t)s_fm_size);
            s_fm_resv = NULL;
            return NULL;
        }
        struct sigaction sa; memset(&sa, 0, sizeof sa);
        sa.sa_sigaction = fm_fault; sa.sa_flags = SA_SIGINFO; sigemptyset(&sa.sa_mask);
        sigaction(SIGSEGV, &sa, &s_fm_prev[0]);
        sigaction(SIGBUS, &sa, &s_fm_prev[1]);
        s_fm_view = (uint8_t*)r;
    }
    {   /* the draw engine's write watch protects the view's pages with the arena's
         * (perihelion-runtime rsx::writewatch): stores through it get no further */
        rsx_ww_set_view(s_fm_view, lo, span);
    }
    /* ordinary memory is [lo, lo + span); the rest of the view faults (span 0: all of it) */
    const uint64_t end = span ? (uint64_t)lo + span : 0;
    int bad = 0;
    if (span) {
        bad |= mprotect(s_fm_view, lo, PROT_NONE);
        bad |= mprotect(s_fm_view + lo, (size_t)span, PROT_READ | PROT_WRITE);
        if (end < 0x100000000ull) bad |= mprotect(s_fm_view + end, (size_t)(0x100000000ull - end), PROT_NONE);
    } else bad |= mprotect(s_fm_view, (size_t)0x100000000ull, PROT_NONE);
    if (bad) { fprintf(stderr, "[ppu] fastmem: mprotect failed\n"); return NULL; }
    fprintf(stderr, "[ppu] fastmem: guest view %p, faulting outside 0x%08X-0x%08llX\n", (void*)s_fm_view, lo,
            (unsigned long long)end);
    return s_fm_view;
}
#endif
extern "C" void ppu_inl_cfg_refresh(void)
{
    uint32_t top = (ppu_vm_size && ppu_vm_size < 0xE0000000u) ? ppu_vm_size : 0xE0000000u;   /* SPU_RAW_BASE */
    const uint32_t hole = ppu_hle_inject_base + 0x2000u;
    if (ppu_inl_clip_hole && hole + 0x1000u > 0x10000u && hole < top) top = hole > 0x10000u ? hole : 0x10000u;
    ppu_inl_cfg.base = vm_base;
    ppu_inl_cfg.lo   = 0x10000u;
    ppu_inl_cfg.hole = hole;
    ppu_inl_cfg.span = !vm_base ? 0 : (uint64_t)(top - 0x10000u);
#if defined(PPU_FASTMEM)
    {   /* the lifted code makes no range test: it needs the faulting view, or nothing works */
        uint8_t* v = vm_base ? ppu_fastmem_view(ppu_inl_cfg.lo, ppu_inl_cfg.span) : NULL;
        if (!v) { fprintf(stderr, "[ppu] fastmem build without a guest view: refusing to run\n"); abort(); }
        ppu_inl_cfg.base = v;
        /* The lifted stores' line gate (spu_coh_bitmap.h) has no range test: lines
         * from 0xE0000000 up take vm_write*, as the old inline compare sent them. */
        memset(ppu_st_slow_g + (0xE0000000u >> 7), 1, 0x20000000u >> 7);
    }
#endif
    fprintf(stderr, "[ppu] inline guest-memory window 0x%08X-0x%08X%s (GCM page 0x%08X)%c", ppu_inl_cfg.lo,
            (uint32_t)(ppu_inl_cfg.lo + ppu_inl_cfg.span), ppu_inl_cfg.span ? "" : " -- off", hole, 10);
}
/* Ordinary memory: not the null page, not the GCM control page (reading its
 * reference word paces the queued fences), inside the VM. */
static inline int vm_fast_ok(uint32_t ea, uint32_t n)
{
    if (ea < 0x10000u) return 0;
    if (ea - (VM_HLE_INJECT_BASE + 0x2000u) < 0x1000u) return 0;
    if (ppu_vm_size && (uint64_t)ea + n > ppu_vm_size) return 0;
    return 1;
}

static int vm_oob(uint32_t a, uint32_t n)
{
    if (ppu_vm_size == 0 || (uint64_t)a + n <= ppu_vm_size) return 0;
    static int logged = 0;
    if (PS3_LOG_FIRST(logged, 40)) fprintf(stderr, "[vm] OOB access 0x%08X (+%u)\n", a, n);
    return 1;
}

/* A guest store into the first page. PS3 userspace starts at 0x10000, so this
 * is a write through a null (or near-null) pointer, which on the console faults
 * before it lands. Here the whole 32-bit guest space is backed, so the store is
 * dropped, and the first few are logged with the guest's call chain. */
static int vm_null_store(uint32_t a, uint64_t v, int width)
{
    if (a >= 0x1000u) return 0;
    static int logged = 0;
    if (PS3_LOG_FIRST(logged, 8)) {
        fprintf(stderr, "[null-write] guest wrote%d 0x%llX to 0x%08X by lr=0x%08X -- DROPPED%s\n", width * 8,
                (unsigned long long)v, a, g_active_ctx ? (uint32_t)g_active_ctx->lr : 0u,
                logged == 8 ? "  [further null writes not reported]" : "");
        if (g_active_ctx) ppu_dump_guest_stack(g_active_ctx, "nw");
    }
    return 1;
}
/* A guest read through a null pointer: the console faults, here it reads what
 * is there (zero), so say so. */
static void vm_null_read(uint32_t a, int width)
{
    static int logged = 0;
    if (a < 0x10000u && PS3_LOG_FIRST(logged, 16))
        fprintf(stderr, "[null-read] guest read%d from 0x%08X by lr=0x%08X%s\n", width * 8, a,
                g_active_ctx ? (uint32_t)g_active_ctx->lr : 0u,
                logged == 16 ? "  [further null reads not reported]" : "");
}

/* Every guest store commits through this: on a line no SPU has reserved (all of
 * them, until SPU code runs) it is the plain memcpy it replaced. */
#define VM_WRITE_COH(a, src, n)                                               \
    do {                                                                      \
        if (spu_coh_line_reserved((uint32_t)(a))) {                           \
            if (spu_coh_soft_store((uint32_t)(a), vm_base + (uint32_t)(a),    \
                                   (src), (n))) break;                        \
            spu_lockline_lock();                                              \
            spu_coh_soft_enter((uint32_t)(a), (n));                           \
            g_ppu_coh_stores++;                                               \
            memcpy(vm_base + (uint32_t)(a), (src), (n));                      \
            spu_coh_notify_write((uint32_t)(a));                              \
            spu_coh_soft_try((uint32_t)(a));                                  \
            spu_lockline_unlock();                                            \
        } else {                                                              \
            memcpy(vm_base + (uint32_t)(a), (src), (n));                      \
        }                                                                     \
    } while (0)

/* The lifted header (ppu_recomp.h, ppu_mm) reads these before its inline
 * accesses. Nothing arms them any more. */
extern "C" int vm_inline_ok = 1;
extern "C" int vm_inline_st_ok = 1;
extern "C" uint32_t g_barrier_sync_watch = 0;
extern "C" uint32_t g_null_sweep_hi = 0;

/* A guest read of the GCM reference word publishes one queued fence (at most
 * one a millisecond), so a guest waiting in cellGcmFinish makes progress
 * between present ticks. */
extern "C" void cellGcm_ref_on_poll(void);

extern "C" {
static __attribute__((noinline, cold)) uint8_t vm_read8_slow(uint32_t a)
{
    if (vm_oob(a, 1)) return 0;
    vm_null_read(a, 1);
    return vm_base[a];
}
static __attribute__((noinline, cold)) uint16_t vm_read16_slow(uint32_t a)
{
    if (vm_oob(a, 2)) return 0;
    vm_null_read(a, 2);
    uint16_t v; memcpy(&v, vm_base + a, 2);
    return __builtin_bswap16(v);
}
static __attribute__((noinline, cold)) uint32_t vm_read32_slow(uint32_t a)
{
    if (vm_oob(a, 4)) return 0;
    vm_null_read(a, 4);
    if (a == VM_HLE_INJECT_BASE + 0x2008u) cellGcm_ref_on_poll();   /* before the load, so it sees the new value */
    uint32_t v; memcpy(&v, vm_base + a, 4);
    return __builtin_bswap32(v);
}
static __attribute__((noinline, cold)) uint64_t vm_read64_slow(uint32_t a)
{
    if (vm_oob(a, 8)) return 0;
    vm_null_read(a, 8);
    uint64_t v; memcpy(&v, vm_base + a, 8);
    return __builtin_bswap64(v);
}
static __attribute__((noinline, cold)) void vm_write8_slow(uint32_t a, uint8_t v)
{
    if (vm_oob(a, 1) || vm_null_store(a, v, 1)) return;
    VM_WRITE_COH(a, &v, 1);
}
static __attribute__((noinline, cold)) void vm_write16_slow(uint32_t a, uint16_t v)
{
    if (vm_oob(a, 2) || vm_null_store(a, v, 2)) return;
    v = __builtin_bswap16(v); VM_WRITE_COH(a, &v, 2);
}
static __attribute__((noinline, cold)) void vm_write32_slow(uint32_t a, uint32_t v)
{
    if (vm_oob(a, 4) || vm_null_store(a, v, 4)) return;
    v = __builtin_bswap32(v); VM_WRITE_COH(a, &v, 4);
}
static __attribute__((noinline, cold)) void vm_write64_slow(uint32_t a, uint64_t v)
{
    if (vm_oob(a, 8) || vm_null_store(a, v, 8)) return;
    v = __builtin_bswap64(v); VM_WRITE_COH(a, &v, 8);
}
}

/* The public accessors: a few instructions for ordinary memory, everything
 * else (the null page, the GCM control page, SPU-reserved lines) in the cold
 * *_slow bodies above. */
extern "C" {
uint8_t  vm_read8 (uint64_t a) { uint32_t e = (uint32_t)a; if (__builtin_expect(vm_fast_ok(e, 1), 1)) return vm_base[e]; return vm_read8_slow(a); }
uint16_t vm_read16(uint64_t a) { uint32_t e = (uint32_t)a; if (__builtin_expect(vm_fast_ok(e, 2), 1)) { uint16_t v; memcpy(&v, vm_base + e, 2); return __builtin_bswap16(v); } return vm_read16_slow(a); }
uint32_t vm_read32(uint64_t a) { uint32_t e = (uint32_t)a; if (__builtin_expect(vm_fast_ok(e, 4), 1)) { uint32_t v; memcpy(&v, vm_base + e, 4); return __builtin_bswap32(v); } return vm_read32_slow(a); }
uint64_t vm_read64(uint64_t a) { uint32_t e = (uint32_t)a; if (__builtin_expect(vm_fast_ok(e, 8), 1)) { uint64_t v; memcpy(&v, vm_base + e, 8); return __builtin_bswap64(v); } return vm_read64_slow(a); }
void vm_write8 (uint64_t a, uint8_t  v) { uint32_t e = (uint32_t)a; if (__builtin_expect(vm_fast_ok(e, 1) && !spu_coh_line_reserved(e), 1)) { vm_base[e] = v; return; } vm_write8_slow(a, v); }
void vm_write16(uint64_t a, uint16_t v) { uint32_t e = (uint32_t)a; if (__builtin_expect(vm_fast_ok(e, 2) && !spu_coh_line_reserved(e), 1)) { uint16_t s = __builtin_bswap16(v); memcpy(vm_base + e, &s, 2); return; } vm_write16_slow(a, v); }
void vm_write32(uint64_t a, uint32_t v) { uint32_t e = (uint32_t)a; if (__builtin_expect(vm_fast_ok(e, 4) && !spu_coh_line_reserved(e), 1)) { uint32_t s = __builtin_bswap32(v); memcpy(vm_base + e, &s, 4); return; } vm_write32_slow(a, v); }
void vm_write64(uint64_t a, uint64_t v) { uint32_t e = (uint32_t)a; if (__builtin_expect(vm_fast_ok(e, 8) && !spu_coh_line_reserved(e), 1)) { uint64_t s = __builtin_bswap64(v); memcpy(vm_base + e, &s, 8); return; } vm_write64_slow(a, v); }
}

/* The lifted code's slow-path thunks (ppu_recomp.h, PPU_SLOW_THUNKS): one copy
 * each for the whole program, with the preserve_all convention the lifted
 * callers' declarations name. Same host test as the header. */
#if defined(__clang__) && defined(__aarch64__) && !defined(_WIN32)
#define PPU_SLOW_CC __attribute__((preserve_all, noinline, cold, nothrow))
#undef ppu_slow_vst_coh   /* ppu_recomp.h's plain-call alias, for code built without the thunks */
extern "C" {
PPU_SLOW_CC uint8_t  ppu_slow_read8 (uint64_t a) { return vm_read8(a); }
PPU_SLOW_CC uint16_t ppu_slow_read16(uint64_t a) { return vm_read16(a); }
PPU_SLOW_CC uint32_t ppu_slow_read32(uint64_t a) { return vm_read32(a); }
PPU_SLOW_CC uint64_t ppu_slow_read64(uint64_t a) { return vm_read64(a); }
PPU_SLOW_CC void ppu_slow_write8 (uint64_t a, uint8_t  v) { vm_write8(a, v); }
PPU_SLOW_CC void ppu_slow_write16(uint64_t a, uint16_t v) { vm_write16(a, v); }
PPU_SLOW_CC void ppu_slow_write32(uint64_t a, uint32_t v) { vm_write32(a, v); }
PPU_SLOW_CC void ppu_slow_write64(uint64_t a, uint64_t v) { vm_write64(a, v); }
PPU_SLOW_CC void ppu_slow_vst_coh(uint32_t ea, const void* src, uint32_t n) { ppu_vst_coh(ea, src, n); }
}
#undef PPU_SLOW_CC
#endif

/* Host pointer to n bytes of ordinary guest memory (for writing: and no
 * SPU-reserved line in it), else NULL -- the caller then goes through
 * vm_read* / vm_write* element by element. */
extern "C" uint8_t* vm_plain_span(uint32_t ea, uint32_t n, int write)
{
    if (!n || !vm_fast_ok(ea, n) || (uint64_t)ea + n > 0x100000000ull) return NULL;
    if (write && g_spu_coh_bits)
        for (uint32_t l = ea >> 7; l <= (ea + n - 1) >> 7; l++)
            if ((g_spu_coh_bits[l >> 3] >> (l & 7)) & 1u) return NULL;
    return vm_base + ea;
}

/* Copy n bytes of guest memory when both ranges are ordinary memory and no
 * destination line is SPU-reserved: what a run of vm_read8/vm_write8 would
 * do, in one memmove. 0 = not eligible, the caller does it per element. */
extern "C" int vm_plain_copy(uint32_t dst, uint32_t src, uint32_t n)
{
    if (!n) return 1;
    if (!vm_fast_ok(dst, n) || !vm_fast_ok(src, n)) return 0;
    if ((uint64_t)dst + n > 0x100000000ull || (uint64_t)src + n > 0x100000000ull) return 0;
    if (g_spu_coh_bits)
        for (uint32_t l = dst >> 7; l <= (dst + n - 1) >> 7; l++)
            if ((g_spu_coh_bits[l >> 3] >> (l & 7)) & 1u) return 0;
    memmove(vm_base + dst, vm_base + src, n);
    return 1;
}

/* Not the context a thread runs any more (ppu_active_ctx, crates/runtime ppu/dispatch.rs):
 * always null. cellGcmSys.c, spu_raw.c and cellFiber.c still name it; it goes with them. */
#undef g_active_ctx
extern "C" PPU_THREAD_LOCAL ppu_context* g_active_ctx = nullptr;

/* Bridge the lifter-emitted function_table[] (declared in ppu_recomp.h) into the
 * registry. The host boot harness calls this once at startup. */
extern "C" void ppu_register_function(uint64_t addr, void (*fn)(ppu_context*));
extern "C" void ppu_recomp_register(void)
{
    for (uint64_t i = 0; i < function_table_count; i++)
        ppu_register_function(function_table[i].addr, function_table[i].func);
}


/* The real lv2 syscall table (runtime/syscalls/lv2_register.c). */
extern "C" int lv2_try_syscall(ppu_context* ctx);
extern "C" int64_t sys_mmapper_allocate_address(ppu_context* ctx);
extern "C" int64_t sys_mmapper_search_map_address(uint32_t start, uint32_t size, uint32_t* out);
/* cellGcmSys.c, when linked. ppu_hle.cpp already holds a weak reference, and
 * under COFF a second weak declaration emits a second fallback definition, so
 * every port failed to link. On Windows use the linker's own default instead. */
#if defined(_MSC_VER)   /* MSVC and clang-cl: link.exe/lld-link */
extern "C" void ppu_gcm_pump(void);
extern "C" void ppu_gcm_pump_absent(void) {}
#pragma comment(linker, "/alternatename:ppu_gcm_pump=ppu_gcm_pump_absent")
#define PPU_GCM_PUMP_LINKED 1
#else
extern "C" __attribute__((weak)) void ppu_gcm_pump(void);
#define PPU_GCM_PUMP_LINKED (ppu_gcm_pump != nullptr)
#endif

/* sys_tty_write(s32 ch, cptr buf, u32 len, ptr pwritelen): the guest's log, on
 * stdout. A message goes out in one call, so other threads' lines cannot land
 * inside it, and a line repeated from a retry loop is collapsed. */
static int64_t tty_write(uint32_t buf, uint32_t len, uint32_t pwl)
{
    char tty[0x4001];
    uint32_t want = len;
    if (want > sizeof tty - 1) {   /* a garbage length would dump memory */
        static int n = 0;
        if (PS3_LOG_FIRST(n, 20)) fprintf(stderr, "[tty] suspicious len=%u (buf=0x%08X) clamped\n", len, buf);
        want = sizeof tty - 1;
    }
    uint32_t n = 0;
    for (; n < want && !(ppu_vm_size && buf + n >= ppu_vm_size); n++) tty[n] = (char)vm_read8(buf + n);
    if (pwl) vm_write32(pwl, len);

    static char last[128]; static uint32_t last_n = 0; static unsigned long long run = 0;
    if (n > 0 && n < sizeof last) {
        if (run && n == last_n && memcmp(tty, last, n) == 0) {
            run++;
            if (run > 4 && run % 1000ull != 0) return CELL_OK;
            fprintf(stderr, "[tty] (x%llu) ", run);
        } else {
            if (run > 4) fprintf(stderr, "[tty] previous line repeated %llu times\n", run);
            memcpy(last, tty, n);
            last_n = n;
            run = 1;
        }
    }
    if (n) fwrite(tty, 1, n, stdout);
    fflush(stdout);
    return CELL_OK;
}

/* sys_mmapper_search_and_map(u32 start_addr, u32 mem_id, u64 flags, u32* alloc_addr):
 * a free range of the block's size (sys_mmapper_allocate_memory's bookkeeping). */
extern "C" uint32_t ps3_mmapper_block_size(uint32_t mem_id);
static int64_t mmapper_search_and_map(uint32_t start, uint32_t mem_id, uint32_t outp)
{
    uint32_t size = ps3_mmapper_block_size(mem_id), va = 0;
    const int64_t rc = sys_mmapper_search_map_address(start, size ? size : 0x100000u, &va);
    if (rc == CELL_OK && outp) vm_write32(outp, va);
    return rc;
}

/* PS3_FTRACE: how long this thread sat in the syscall, and the guest call site. */
struct ppu_sc_span {
    ppu_context* c; uint32_t num; uint64_t t0; uint32_t lr;
    ~ppu_sc_span()
    {
        if (!t0) return;
        const uint64_t t1 = ps3_ft_now();
        const unsigned t = (unsigned)c->thread_id;
        if (num == 141) ps3_ft_usleep(t, lr, t0, t1);   /* sys_timer_usleep */
        else if (t1 - t0 >= ps3_ft_min_ns()) ps3_ft_span(PS3_FT_SYSCALL, t, num, lr, t0, t1);
    }
};

/* lv2 syscall dispatch: r11 = the number, arguments in r3.., the answer in r3. A
 * few the loader answers itself; the rest go to the table. */
extern "C" void lv2_syscall(ppu_context* ctx)
{
    const uint32_t num = (uint32_t)ctx->gpr[11];
    /* Pending GCM vblank/flip/user callbacks run at the timer sleeps too, not only
     * at HLE imports: on hardware they are asynchronous, and a guest thread that
     * polls with usleep alone would never see the handler it is waiting for. */
    if ((num == 141 || num == 142) && PPU_GCM_PUMP_LINKED) ppu_gcm_pump();
    ppu_sc_span span{ ctx, num, PS3_FT_ON() ? ps3_ft_now() : 0, (uint32_t)ctx->lr };
    switch (num) {
    case 352: {   /* sys_memory_get_user_memory_size(sys_memory_info_t* {u32 total, available}) */
        const uint32_t info = (uint32_t)ctx->gpr[3];
        if (info) { vm_write32(info + 0, 0x10000000u);   /* 256 MB total */
                    vm_write32(info + 4, 0x0C000000u); } /* 192 MB available */
        ctx->gpr[3] = 0;
        return;
    }
    case 330:     /* sys_mmapper_allocate_address(u64 size, u64 flags, u64 alignment, u32* alloc_addr) */
        ctx->gpr[3] = (uint64_t)sys_mmapper_allocate_address(ctx);
        return;
    case 337:
        ctx->gpr[3] = (uint64_t)mmapper_search_and_map((uint32_t)ctx->gpr[3], (uint32_t)ctx->gpr[4], (uint32_t)ctx->gpr[6]);
        return;
    case 403:
        ctx->gpr[3] = (uint64_t)tty_write((uint32_t)ctx->gpr[4], (uint32_t)ctx->gpr[5], (uint32_t)ctx->gpr[6]);
        return;
    default:
        if (lv2_try_syscall(ctx)) return;
        static int logged = 0;
        if (PS3_LOG_FIRST(logged, 30)) fprintf(stderr, "[ppu] unsupported syscall %u\n", num);
        ctx->gpr[3] = 0;
    }
}

/* A hook of a removed profiler that Aphelion still calls (boot/frame_clock.rs); it goes when that does. */
extern "C" void ps3_samp_only_tid(unsigned long) {}
