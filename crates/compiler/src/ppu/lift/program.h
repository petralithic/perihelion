extern "C" void ppu_register_function(uint64_t addr, void (*fn)(ppu_context*));
extern "C" void ppu_recomp_register(void)
{
    for (uint64_t i = 0; i < function_table_count; i++)
        ppu_register_function(function_table[i].addr, function_table[i].func);
}
#if defined(PPU_FASTMEM)
extern "C" unsigned char ppu_st_slow_g[];
extern "C" void ppu_fastmem_reserve(uint64_t base, unsigned char* slow);
__attribute__((constructor)) static void ppu_program_fastmem(void)
{
    ppu_fastmem_reserve(PPU_FASTMEM_BASE, ppu_st_slow_g);
}
#endif
