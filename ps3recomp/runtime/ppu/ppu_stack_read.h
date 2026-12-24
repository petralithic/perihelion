/* Diagnostics must not turn an unreadable guest stack into a host crash.
 * The C interface of perihelion-runtime vm's vm_stack_read: the read goes
 * through the host kernel (mach_vm_read_overwrite, process_vm_readv,
 * ReadProcessMemory; a bounds check in WebAssembly), which also handles a
 * concurrent unmapping. Deliberately outside the guest-memory fast path.
 *
 * The weak definition here only serves the loader's standalone tests, which
 * compile ppu_loader.cpp without the Rust library: there every stack word is
 * unreadable, the safe answer. A game links the Rust library, whose strong
 * vm_stack_read replaces it (vm.rs is linked in for vm_commit and the stack
 * allocator anyway, and a strong definition beats a weak one in ld64, lld
 * and wasm-ld). MSVC has no weak definitions and always gets the Rust one. */
#pragma once
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#if defined(__GNUC__) || defined(__clang__)
__attribute__((weak)) bool vm_stack_read(uint32_t ea, uint32_t* word)
{
    (void)ea;
    (void)word;
    return false;
}
#else
bool vm_stack_read(uint32_t ea, uint32_t* word);
#endif
#ifdef __cplusplus
}
#endif
static inline bool aph_stack_read(uint32_t ea, uint32_t* word)
{
    return vm_stack_read(ea, word);
}
