/* The 4 GB guest space for standalone POSIX fixtures, mapped as a port maps it before any
 * guest code runs: a 4 GB-aligned reservation with no access, main memory and the stack
 * region then committed through the runtime's vm_commit (Rust, crates/runtime/src/vm.rs).
 * Stands in for the vm_init/vm_shutdown pair vm.h no longer has. The fixture defines
 * vm_base itself. Test-only. */
#ifndef GUEST_SPACE_FIXTURE_H
#define GUEST_SPACE_FIXTURE_H
#include "../runtime/memory/vm.h"
#include <stdint.h>
#include <sys/mman.h>

/* CELL_OK once mapped, CELL_ENOMEM when the host refuses. Over-maps twice the space and
 * trims it to the aligned 4 GB inside, so it needs no retry. */
static inline int32_t guest_space_map(void)
{
    if (vm_base) return CELL_OK;
    const size_t want = (size_t)VM_TOTAL_SIZE;
    uint8_t* raw = (uint8_t*)mmap(NULL, want * 2, PROT_NONE,
                                  MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    if (raw == MAP_FAILED) return CELL_ENOMEM;
    uint8_t* aligned = (uint8_t*)(((uintptr_t)raw + want - 1u) & ~(uintptr_t)(want - 1u));
    if (aligned > raw) munmap(raw, (size_t)(aligned - raw));
    if (raw + want * 2 > aligned + want)
        munmap(aligned + want, (size_t)(raw + want * 2 - (aligned + want)));
    vm_base = aligned;
    if (vm_commit(VM_MAIN_MEM_BASE, VM_MAIN_MEM_SIZE) != CELL_OK
        || vm_commit(VM_STACK_BASE, VM_STACK_REGION) != CELL_OK) {
        munmap(vm_base, want);
        vm_base = NULL;
        return CELL_ENOMEM;
    }
    return CELL_OK;
}

static inline void guest_space_unmap(void)
{
    if (vm_base) munmap(vm_base, (size_t)VM_TOTAL_SIZE);
    vm_base = NULL;
}
#endif
