/* Manufactured ELF data only; exercises the production loader and allocators. */
#include "../runtime/syscalls/lv2_syscall_table.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include "win32_compat.h"

extern "C" {
uint8_t* vm_base;
extern uint32_t ppu_vm_size;   /* ppu_loader.cpp */
uint32_t ppu_hle_inject_base = 0x20000000u;
uint32_t ppu_load_elf(const char*);
/* These subsystems are inactive in a loader-only fixture. */
int spu_coh_is_reserved(uint32_t) { return 0; }
void spu_coh_notify_write(uint32_t) { std::abort(); }
void spu_lockline_lock(void) { std::abort(); }
void spu_lockline_unlock(void) { std::abort(); }
void sys_memory_init(lv2_syscall_table*);   /* crates/runtime lv2/memory.rs */
}
struct func_entry { uint32_t addr; void (*func)(ppu_context*); const char* name; };
extern const func_entry function_table[] = {{0, nullptr, nullptr}};
extern const uint64_t function_table_count = 0;
static lv2_syscall_table table;
static unsigned checks;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)
static uint32_t output()
{
    const uint8_t* p = vm_base + 0x10000;
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}
static int64_t allocate(uint32_t size)
{
    ppu_context c{};
    c.gpr[3] = size; c.gpr[4] = 0x400; c.gpr[5] = 0x10000;
    return table.handlers[SYS_MEMORY_ALLOCATE](&c);
}
static int64_t reserve(uint64_t size)
{
    ppu_context c{};
    c.gpr[3] = size; c.gpr[5] = 0x100000; c.gpr[6] = 0x10000;
    return table.handlers[SYS_MMAPPER_ALLOCATE_ADDRESS](&c);
}
int main(int argc, char** argv)
{
    CHECK(argc == 3);
    vm_base = (uint8_t*)mmap(nullptr, 0xE0000000ull, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANON, -1, 0);
    CHECK(vm_base != MAP_FAILED);
    ppu_vm_size = 0xE0000000u;
    CHECK(ppu_load_elf(argv[1]) == 0x10000);
    /* Syscall initialization follows ELF loading. */
    sys_memory_init(&table);
    CHECK(!std::memcmp(vm_base + 0x10000000, "QRST", 4));
    CHECK(vm_base[0x1077FFFF] == 0);
    vm_base[0x1077FFFF] = 0xA5;  /* live object in the loaded segment's BSS */
    vm_base[0x4020FFFF] = 0x5A;  /* BSS-only mapper-domain segment */
    CHECK(allocate(0xA400000) == CELL_OK);
    CHECK(reserve(0x500000) == CELL_OK);
    uint32_t mapped = output();
    CHECK(mapped >= 0x40210000u);
    std::memset(vm_base + mapped, 0xCC, 0x500000);
    CHECK(allocate(0x700000) == CELL_OK);
    CHECK(output() >= 0x10780000u);
    std::memset(vm_base + output(), 0xDD, 0x700000);
    CHECK(!std::memcmp(vm_base + 0x10000000, "QRST", 4));
    CHECK(!std::memcmp(vm_base + 0x10080000, "ABCD", 4));
    CHECK(vm_base[0x1077FFFF] == 0xA5);
    CHECK(!std::memcmp(vm_base + 0x40000000, "MAPS", 4));
    CHECK(vm_base[0x4020FFFF] == 0x5A);
    /* Reservation search must also avoid the image, including an aligned
     * candidate that lands in the second, BSS-only PT_LOAD. */
    sys_memory_init(&table);
    CHECK(reserve(0x200000) == CELL_OK);
    uint32_t reservation = output();
    CHECK(reservation == 0x40300000u);
    ppu_context c{};
    c.gpr[3] = reservation; c.gpr[6] = 0x10000;
    CHECK(table.handlers[SYS_MMAPPER_SEARCH_AND_MAP](&c) == CELL_OK);
    uint32_t block = output();
    CHECK(block == reservation);
    std::memset(vm_base + block, 0xEE, 0x100000);
    CHECK(vm_base[0x4020FFFF] == 0x5A);
    CHECK(!std::memcmp(vm_base + 0x40000000, "MAPS", 4));
    /* Replacing the executable replaces the range list, without stale holes. */
    CHECK(ppu_load_elf(argv[2]) == 0x10000);
    sys_memory_init(&table);
    CHECK(allocate(0x100000) == CELL_OK);
    CHECK(output() == 0x10000000u);
    CHECK(reserve(0x100000) == CELL_OK);
    CHECK(output() == 0x40000000u);
    munmap(vm_base, 0xE0000000ull);
    std::printf("PASS %u loaded-image allocation checks\n", checks);
}
