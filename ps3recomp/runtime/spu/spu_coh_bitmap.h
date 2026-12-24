/*
 * ps3recomp - the SPU reserved-line bitmap, for inline store paths
 *
 * Every guest store asks whether an SPU has reserved its 128-byte line
 * (spu_coherency.h). The PPU store paths test the bitmap here, inline, rather
 * than through a call into spu_coherency.c.
 *
 * g_spu_coh_bits is NULL until an SPU reserves its first line, so a title that
 * runs no SPU code pays one load and branch per store. It is one merged
 * definition per program (selectany / weak): a target that links the store
 * paths without spu_coherency.c, such as the PPU loader fixtures, sees NULL
 * and never a reserved line.
 */

#ifndef SPU_COH_BITMAP_H
#define SPU_COH_BITMAP_H

#include <stdint.h>

/* selectany (a COMDAT "any": one definition kept, every object sees the same
 * variable) under MSVC and MinGW. MinGW's weak definition is a PE weak external
 * whose default is a per-object `.weak.<name>.<object>` symbol; linking C++
 * objects that reach it through the .refptr indirection ended with the symbol
 * undefined. */
#if defined(_MSC_VER) || defined(__MINGW32__)
#  define SPU_COH_SHARED __declspec(selectany)
#else
#  define SPU_COH_SHARED __attribute__((weak))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define SPU_COH_LINE_SHIFT  7   /* 128-byte lines */

/* One bit per line over the 32-bit guest address space; spu_coherency.c
 * publishes it on the first reservation and only ever sets bits (soft lines
 * keep theirs: spu_coherency.c, "Soft lines"). */
SPU_COH_SHARED const unsigned char* g_spu_coh_bits = 0;

/* Soft lines (spu_coherency.c, "Soft lines"), through pointers spu_coherency.c
 * sets (release) before the first line turns soft, so code that tests
 * the bitmap links without it, as above; while they are NULL no soft line
 * exists, a store takes the locked path and a critical section has nothing to
 * shut out.
 *   spu_coh_soft_store: a PPU store of n bytes at ea (host address dst) into a
 *     marked line; 1 after storing lock-free on a soft line outside its marked
 *     quads, 0 when the caller must take the locked path.
 *   spu_coh_soft_enter: with the lock-line lock held, before touching guest
 *     bytes [ea, ea + n): shut lock-free stores out of any soft line among
 *     them until the unlock, and wait out the ones in flight. Every critical
 *     section that reads or writes guest memory a PPU may store into calls it. */
SPU_COH_SHARED int  (*g_spu_coh_soft_store_fn)(uint32_t, void*, const void*, uint32_t) = 0;
SPU_COH_SHARED void (*g_spu_coh_soft_enter_fn)(uint32_t, uint32_t) = 0;
static inline int spu_coh_soft_store(uint32_t ea, void* dst, const void* src, uint32_t n)
{
    int (*f)(uint32_t, void*, const void*, uint32_t) = __atomic_load_n(&g_spu_coh_soft_store_fn, __ATOMIC_ACQUIRE);
    return f ? f(ea, dst, src, n) : 0;
}
static inline void spu_coh_soft_enter(uint32_t ea, uint32_t n)
{
    void (*f)(uint32_t, uint32_t) = __atomic_load_n(&g_spu_coh_soft_enter_fn, __ATOMIC_ACQUIRE);
    if (f) f(ea, n);
}
/* spu_coh_soft_enter for a critical section that does not name its bytes:
 * every soft line is shut out (n = 0 means all). */
static inline void spu_coh_soft_enter_all(void) { spu_coh_soft_enter(0u, 0u); }
/* spu_coh_soft_try: after a PPU store's locked notify, lock still held. When
 * no SPU holds a reservation on the line any more, it turns soft, so the next
 * stores into it skip the lock (spu_coherency.c, "Softening"). Set on the
 * first reservation. */
SPU_COH_SHARED void (*g_spu_coh_soft_try_fn)(uint32_t) = 0;
static inline void spu_coh_soft_try(uint32_t ea)
{
    void (*f)(uint32_t) = __atomic_load_n(&g_spu_coh_soft_try_fn, __ATOMIC_ACQUIRE);
    if (f) f(ea);
}
/* The lifted PPU stores' gate (ppu_recomp.h, PPU_FASTMEM: arm64 Apple, and Linux with PPU_FASTMEM_LINUX): the
 * union bitmap's lines a byte each, so the inline test is one load and branch. Its
 * one writer (spu_coh_mark_union) keeps it in step; ppu_inl_cfg_refresh also marks
 * every line from 0xE0000000 up, which those stores send to vm_write*. 32 MiB of
 * zero pages. On Apple a weak definition without an initializer goes to __DATA,__data,
 * which put all 32 MiB into the executable file; the __bss section keeps it weak and zero fill. */
#if defined(__aarch64__) && (defined(__APPLE__) || (defined(__linux__) && defined(PPU_FASTMEM_LINUX)))
#  ifdef __APPLE__
__attribute__((section("__DATA,__bss")))
#  endif
SPU_COH_SHARED unsigned char ppu_st_slow_g[1u << (32 - SPU_COH_LINE_SHIFT)];
#define PPU_ST_SLOW_G 1
#endif

static inline int spu_coh_line_reserved(uint32_t addr)
{
    const unsigned char* bits = g_spu_coh_bits;
    if (!bits) return 0;
    const uint32_t line = addr >> SPU_COH_LINE_SHIFT;
    return (bits[line >> 3] >> (line & 7)) & 1;
}

#ifdef __cplusplus
}
#endif

#endif /* SPU_COH_BITMAP_H */
