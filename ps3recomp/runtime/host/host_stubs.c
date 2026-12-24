/*
 * Symbols the HLE library expects from the PPU loader sources.
 *
 * runtime/ppu/ and runtime/host/ are both excluded from the library target
 * (CMakeLists.txt), so a host that runs no lifted game still has to satisfy the
 * handful of out-of-line references the HLE modules make into the PPU loader.
 * These are inert but correct: a game-less host has no reservation state to
 * track, and the guest stores still have to be big-endian.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../ppu/ppu_context.h"   /* ppu_context, PPU_THREAD_LOCAL */

extern uint8_t* vm_base;

/* ppu_loader.cpp - PPU reservation bookkeeping. The ppu_memory.h inlines call
 * these on every store so lwarx/stwcx reservations can be broken; with no PPU
 * threads there is never a live reservation. */
int  g_resv_store_active = 0;
void ppu_resv_break_store(uint64_t ea) { (void)ea; }

/* ppu_loader.cpp - each guest thread registers its context so a concurrent
 * stwcx can break its reservation. With g_resv_store_active off there is
 * nothing to register into. */
void ppu_resv_register(void* ctx) { (void)ctx; }

/* ppu_loader.cpp - the size of the guest address space the loader mapped.
 * This host calloc's its own VM and passes bounds explicitly, so the bounds
 * checks keyed off this stay out of the way (see VM_READY in vm.h, which
 * takes vm_base != 0 as the other way to be ready). */
uint32_t ppu_vm_size = 0;

/* ppu_loader.cpp - out-of-line big-endian guest stores. */
void vm_write8(uint64_t addr, uint8_t v)
{
    vm_base[(uint32_t)addr] = v;
}

void vm_write32(uint64_t addr, uint32_t v)
{
    v = __builtin_bswap32(v);
    memcpy(vm_base + (uint32_t)addr, &v, 4);
}

void vm_write16(uint64_t addr, uint16_t v)
{
    v = __builtin_bswap16(v);
    memcpy(vm_base + (uint32_t)addr, &v, 2);
}

void vm_write64(uint64_t addr, uint64_t v)
{
    v = __builtin_bswap64(v);
    memcpy(vm_base + (uint32_t)addr, &v, 8);
}

/* ppu_loader.cpp - out-of-line big-endian guest loads. The loader's version
 * bounds-checks against the mapped image; this host owns the whole arena. */
uint32_t vm_read32(uint64_t addr)
{
    uint32_t v;
    memcpy(&v, vm_base + (uint32_t)addr, 4);
    return __builtin_bswap32(v);
}

uint8_t vm_read8(uint64_t addr) { return vm_base[(uint32_t)addr]; }

uint64_t vm_read64(uint64_t addr)
{
    uint64_t v;
    memcpy(&v, vm_base + (uint32_t)addr, 8);
    return __builtin_bswap64(v);
}

/* The generated import table, which only a lifted game has (crates/runtime ppu/hle/host.rs
 * calls it): no imports, nothing to register. */
void ppu_hle_register_all(void) { }
/* ppu_loader.cpp: the lifted code's fast-path gate, read when the game thread starts (never here). */
void ppu_inl_cfg_refresh(void) { }

/* ---------------------------------------------------------------------------
 * Title-diagnostic hooks the HLE modules call into the PPU loader.
 *
 * Every one of these reports something about a lifted game: its guest call
 * chain, its host call chain, a breadcrumb table, a guard page in its address
 * space. A host with no game has nothing to report, and none of them feeds a
 * decision -- they print and return. cellAudio pulls sys_event.c in, which is
 * where most of these are reached from.
 * -----------------------------------------------------------------------*/
uint32_t g_barrier_sync_watch = 0;

PPU_THREAD_LOCAL ppu_context* g_active_ctx = 0;
uint32_t g_spu_image_src_ea = 0;
uint32_t g_spu_image_ls_start = 0;
uint32_t g_spu_image_span = 0;
uint32_t ps3_spu_image_source_ea(uint32_t img_ea) { return img_ea; }

