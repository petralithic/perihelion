/* Main memory for the programs that DMA: the first 128 KB of the guest space. Their buffers
 * start at MAIN (tests/spu_programs.rs has the same constant), because the MFC engine rejects a
 * PUT into the low 64 KB, which lv2 reserves. */
#include <stdalign.h>
#include <stdint.h>
#define MAIN 0x10000u
static alignas(128) uint8_t g_mem[0x20000];
uint8_t* vm_base = g_mem;
static mfc_engine g_mfc;
