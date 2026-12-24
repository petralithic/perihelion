// The sys_spinlock helpers (the section from `#define SPINLOCK_BE1` to ppu_sysprx_register,
// cut out of runtime/ppu/ppu_sysprx.cpp) on four-byte guest words with the real platform
// atomics: an eight-byte exchange must not overwrite the neighbouring word, nor fault on a
// lock four- but not eight-aligned (the aligned case catches the corruption even where the
// misaligned one would die with SIGBUS).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include "win32_compat.h"
#include "ps3emu/log_first.h"

alignas(8) static uint8_t memory[512];
static uint8_t* vm_base = memory;
struct ppu_context { uint64_t gpr[32]; uint64_t lr; };

/* SPINLOCK_HELPERS */

static void check(uint32_t ea, uint8_t locked, const char* operation)
{
    const uint8_t expected[4] = {0, 0, 0, locked};
    if (memcmp(memory + ea, expected, sizeof expected) != 0) {
        fprintf(stderr, "FAIL: %s: wrong big-endian lock value\n", operation);
        exit(1);
    }
    for (uint32_t i = 0; i < sizeof memory; ++i) {
        if ((i < ea || i >= ea + 4) && memory[i] != 0xA5) {
            fprintf(stderr, "FAIL: %s: modified byte outside four-byte lock at +%d\n",
                    operation, (int)i - (int)ea);
            exit(1);
        }
    }
}

static void exercise(uint32_t ea)
{
    memset(memory, 0xA5, sizeof memory);
    ppu_context ctx = {};
    ctx.gpr[3] = ea; sys_spinlock_initialize(&ctx); check(ea, 0, "initialize");
    ctx.gpr[3] = ea; sys_spinlock_lock(&ctx); check(ea, 1, "lock");
    ctx.gpr[3] = ea; sys_spinlock_trylock(&ctx);
    if (ctx.gpr[3] != UINT64_C(0xFFFFFFFF8001000A)) {
        fprintf(stderr, "FAIL: trylock while held must return sign-extended EBUSY\n");
        exit(1);
    }
    check(ea, 1, "busy trylock");
    ctx.gpr[3] = ea; sys_spinlock_unlock(&ctx); check(ea, 0, "unlock");
    ctx.gpr[3] = ea; sys_spinlock_trylock(&ctx);
    if (ctx.gpr[3] != 0) {
        fprintf(stderr, "FAIL: trylock after unlock must return CELL_OK\n");
        exit(1);
    }
    check(ea, 1, "successful trylock");
    ctx.gpr[3] = ea; sys_spinlock_unlock(&ctx); check(ea, 0, "final unlock");
    printf("PASS: spinlock at host address modulo 8 = %u\n",
           (unsigned)((uintptr_t)(memory + ea) % 8));
}

int main()
{
    exercise(0x100);
    exercise(0x104);
    return 0;
}
