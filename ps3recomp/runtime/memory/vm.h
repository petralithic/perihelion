/*
 * ps3recomp - Virtual memory manager
 *
 * The PS3's 32-bit address space: its map, and the C interface of
 * perihelion-runtime `vm` (crates/runtime/src/vm.rs), which commits and
 * protects ranges of it.
 *
 * PS3 memory map (simplified):
 *   0x00010000 - 0x0FFFFFFF : User-space (main memory, 256 MB)
 *   0x10000000 - 0x1FFFFFFF : RSX mapped memory
 *   0x30000000 - 0x3FFFFFFF : SPU local store windows (raw SPU mapping)
 *   0xD0000000 - 0xDFFFFFFF : Stack area
 */

#ifndef VM_H
#define VM_H

#include "../../include/ps3emu/ps3types.h"
#include "../../include/ps3emu/error_codes.h"

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <assert.h>

#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
#else
  #include <sys/mman.h>
  #include <signal.h>
  #include <unistd.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------------------
 * Address space constants
 * -----------------------------------------------------------------------*/
#define VM_TOTAL_SIZE       0x100000000ull   /* 4 GB virtual address space */
#define VM_MAIN_MEM_BASE    0x00010000u
#define VM_MAIN_MEM_SIZE    0x10000000u      /* 256 MB main memory */
#define VM_RSX_BASE         0x10000000u
#define VM_RSX_SIZE         0x10000000u      /* 256 MB RSX */
#define VM_SPU_BASE         0x30000000u
#define VM_SPU_WINDOW_SIZE  0x00040000u      /* 256 KB per SPU LS */
#define VM_STACK_BASE       0xD0000000u
#define VM_STACK_REGION     0x10000000u      /* 256 MB stack region */

#define VM_PPU_STACK_SIZE   0x00100000u      /* 1 MB default PPU stack */

/* The top 16 MB of the stack region holds one private guest stack per host
 * thread for HLE -> guest callbacks (ppu_guest_call). vm_stack_allocate()
 * stops below it. */
#define VM_CB_STACK_REGION  0x01000000u
#define VM_CB_STACK_BASE    (VM_STACK_BASE + VM_STACK_REGION - VM_CB_STACK_REGION)
#define VM_CB_STACK_SIZE    0x00040000u      /* 256 KB per host thread, 64 slots */

/* Loader-owned main/worker TLS images. User allocations must skip this window. */
#define VM_PPU_TLS_BASE     0x10F00000u
#define VM_PPU_TLS_SIZE     0x00100000u

/* Dedicated guest windows owned by runtime allocators, not LV2 mmapper. */
#define VM_HLE_HEAP_BASE    0x50000000u
#define VM_HLE_HEAP_SIZE    0x08000000u
#define VM_AUDIO_BASE       0x58000000u
#define VM_AUDIO_PORT_SIZE  0x00200000u
#define VM_AUDIO_SIZE       0x01000000u
#define VM_SYS_VM_BASE      0x60000000u
#define VM_SYS_VM_SIZE      0x10000000u

/* Home for guest-visible structures the RUNTIME injects -- the GCM label window,
 * the control register (put/get/ref) and the IO<->EA offset tables. These must
 * NOT sit inside main memory, because that is where the title's own allocator
 * hands out blocks: flOw's heap runs 0x00C00000..0x0D000000, which swallowed the
 * old 0x03000000 home. The game memset straight over the control register, our
 * FIFO drain then read ASCII text as `put` (0x3D3D3D0F -- "===" from a log
 * banner), walked `get` into unmapped IO and resynchronised away whole frames of
 * commands. Nothing was drawn and nothing said why.
 *
 * 0x20000000 is unclaimed by the map above: past RSX (ends 0x20000000) and well
 * below the raw-SPU windows (0x30000000). The title only ever learns these
 * addresses through cellGcmGetLabelAddress / cellGcmGetControlRegister, so the
 * value is free to move as long as every user goes through this base. */
/* No fixed value works for every title. 0x03000000 was the original home until
 * flOw's heap grew over it; 0x20000000 replaced it and Gran Turismo 5 Prologue
 * maps its own 174 MB heap there (cellGcmMapMainMemory(0x20000000, 0xAE00000)),
 * so the GCM window and its 16 KB of offset tables landed on the game's own
 * allocations and quietly destroyed them. The same failure, one address along.
 *
 * So it is a variable, not a constant: a port that knows its title's memory map
 * assigns ppu_hle_inject_base before it runs any guest code, and everything
 * derived from VM_HLE_INJECT_BASE follows. The default is the historical value.
 * The window includes RSX reports, codec scratch and the 24-bit semaphore area;
 * reserve 16 MB. The title only ever learns these addresses
 * through cellGcmGetLabelAddress / cellGcmGetControlRegister /
 * cellGcmGetOffsetTable, so it is free to move. */
#ifdef __cplusplus
extern "C" {
#endif
extern uint32_t ppu_hle_inject_base;
#ifdef __cplusplus
}
#endif
#define VM_HLE_INJECT_BASE  ppu_hle_inject_base
#define VM_HLE_INJECT_SIZE  0x01000000u

#define VM_PAGE_SIZE        0x00001000u      /* 4 KB: the GUEST page size */

/* Align a value up to `align` (must be power of 2) */
#define VM_ALIGN_UP(val, align) (((val) + (align) - 1) & ~((align) - 1))

/* ---------------------------------------------------------------------------
 * Global base pointer
 *
 * All PS3 guest address translation goes through this:
 *   host_ptr = vm_base + guest_addr
 *
 * The port maps the 4 GB guest space itself, 4 GB aligned, before any guest
 * code runs (a host pointer truncated to 32 bits is then its guest address,
 * which GUEST_EA in libs/guest_struct.h relies on). In WebAssembly the guest
 * space is the linear memory and vm_base is 0.
 * -----------------------------------------------------------------------*/
extern uint8_t* vm_base;

/* Guest address-space size; set non-zero once the host has mapped guest memory
 * (crates/runtime ppu/memory.rs). Under native-VA mapping vm_base is deliberately 0 (guest
 * addr == host addr), so "is the VM ready?" must test this, not vm_base. */
extern uint32_t ppu_vm_size;
#define VM_READY (vm_base != 0 || ppu_vm_size != 0)

/* ---------------------------------------------------------------------------
 * Commit, protection, PPU stacks and SPU windows: perihelion-runtime `vm`
 * (crates/runtime/src/vm.rs).
 * -----------------------------------------------------------------------*/

/* The HOST page size, which protection changes are made in: 16 KB on Apple
 * Silicon and some Android kernels, 4 KB on Windows and in WebAssembly. The
 * guest-visible layout stays VM_PAGE_SIZE granular. Inline (one cached OS
 * query, as perihelion-runtime vm asks it too) so code that only needs the
 * size, such as the loader's own tests, links without the runtime library. */
static inline uint32_t vm_host_page_size(void)
{
#if defined(_WIN32) || defined(__wasm__)
    return VM_PAGE_SIZE;
#else
    static uint32_t s_page = 0;
    if (!s_page) {
        long v = sysconf(_SC_PAGESIZE);
        s_page = (v > 0) ? (uint32_t)v : VM_PAGE_SIZE;
    }
    return s_page;
#endif
}

/* Make [addr, addr+size) readable and writable (size rounded up to guest
 * pages). CELL_EFAULT before the VM is mapped, CELL_ENOMEM if the host refuses. */
int32_t vm_commit(uint32_t addr, uint32_t size);

/* Change the protection of [addr, addr+size). CELL_EFAULT before the VM is
 * mapped or if the host refuses. A no-op in WebAssembly, which has none.
 * vm_protect forwards inline: Mach exports a vm_protect of its own, and an
 * external C-linkage declaration of the same name would clash with it. */
int32_t vm_protect_range(uint32_t addr, uint32_t size, int read, int write, int exec);
static inline int32_t vm_protect(uint32_t addr, uint32_t size, int read, int write, int exec)
{
    return vm_protect_range(addr, size, read, write, exec);
}

/* Bump allocator for PPU thread stacks within the stack region. Each stack has
 * a no-access guard page (one host page) below it. */
typedef struct vm_stack_alloc {
    uint32_t next_addr;     /* next stack base to allocate */
    uint32_t region_end;    /* end of the stack region */
} vm_stack_alloc;

void vm_stack_alloc_init(vm_stack_alloc* sa);

/* The lowest usable address of a new stack of at least stack_size bytes (the
 * top is that plus the size rounded up to host pages), or 0 when full. */
uint32_t vm_stack_allocate(vm_stack_alloc* sa, uint32_t stack_size);

/* Commit SPU spu_index's 256 KB local-store window (max 8 SPUs). */
int32_t vm_spu_ls_map(uint32_t spu_index);

/* Whether addr is in main memory, the stacks, the SPU windows or RSX memory. */
int vm_is_valid_addr(uint32_t addr);

/* ---------------------------------------------------------------------------
 * Address translation: one add, inline for the hot paths.
 * -----------------------------------------------------------------------*/

static inline uint32_t vm_spu_ls_addr(uint32_t spu_index)
{
    return VM_SPU_BASE + spu_index * VM_SPU_WINDOW_SIZE;
}

static inline uint8_t* vm_spu_ls_host_ptr(uint32_t spu_index)
{
    return vm_base + VM_SPU_BASE + spu_index * VM_SPU_WINDOW_SIZE;
}

static inline void* vm_to_host(uint32_t addr)
{
    return (void*)(vm_base + addr);
}

static inline uint32_t vm_to_guest(const void* host_ptr)
{
    return (uint32_t)((const uint8_t*)host_ptr - vm_base);
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* VM_H */
