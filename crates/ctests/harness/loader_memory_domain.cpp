// The loader's own sys_mmapper cases (330 and 337, cut out of
// runtime/ppu/ppu_loader.cpp's syscall switch) over the real allocator in sys_memory.c and
// a 4 GB guest space (tests/guest_space_fixture.h): failure recovery, reservation bounds
// and independent cursors.
#include "sys_memory.h"
#include "guest_space_fixture.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
extern "C" {
uint8_t* vm_base; uint32_t ppu_vm_size; uint32_t ppu_hle_inject_base = 0x20000000u;
}
uint32_t vm_read32(uint64_t a) { auto p = vm_base + a; return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3]; }
void vm_write32(uint64_t a, uint32_t x) { auto p = vm_base + a; p[0] = x >> 24; p[1] = x >> 16; p[2] = x >> 8; p[3] = x; }
extern "C" uint32_t ps3_mmapper_block_size(uint32_t id) { return id == 1 ? 0x100000u : 0x200000u; }
/* LOADER_FUNCTIONS */
void actual_loader_cases(ppu_context* ctx) { switch (ctx->gpr[11]) {
/* LOADER_CASES */
default: std::abort(); } }
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL loader line %d: %s\n", __LINE__, #x); return 1; } } while (0)
int main()
{
    CHECK(guest_space_map() == CELL_OK);
    lv2_syscall_table tbl{}; sys_memory_init(&tbl); ppu_context c{};
    c.gpr[11] = 330; c.gpr[3] = 0x100000; c.gpr[5] = 0x100000; c.gpr[6] = 0x10000; actual_loader_cases(&c);
    CHECK(c.gpr[3] == 0); uint32_t base = vm_read32(0x10000); CHECK(base >= 0x40000000u);
    c = {}; c.gpr[11] = 337; c.gpr[3] = 0x10000000; c.gpr[4] = 1; c.gpr[6] = 0x10000; actual_loader_cases(&c); CHECK(c.gpr[3] != 0);
    c.gpr[3] = base; actual_loader_cases(&c); CHECK(c.gpr[3] == 0 && vm_read32(0x10000) == base);
    c.gpr[3] = base; actual_loader_cases(&c); CHECK(c.gpr[3] != 0);
    c = {}; c.gpr[11] = 330; c.gpr[3] = 0x100000; c.gpr[5] = 0x100000; c.gpr[6] = 0x10000; actual_loader_cases(&c);
    CHECK(c.gpr[3] == 0); uint32_t second = vm_read32(0x10000); CHECK(second >= base + 0x100000);
    c = {}; c.gpr[11] = 337; c.gpr[3] = second; c.gpr[4] = 1; c.gpr[6] = 0x10000; actual_loader_cases(&c);
    CHECK(c.gpr[3] == 0 && vm_read32(0x10000) == second);
    guest_space_unmap();
    std::puts("PASS loader 330/337 failure recovery, reservation bounds and independent cursors");
}
