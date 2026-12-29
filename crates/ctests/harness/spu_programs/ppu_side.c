/* The PPU loader's definitions the SPU layer links against, for every program here: no PPU
 * barrier probe, a clock, and no guest stores from the runtime itself. */
#include <stdint.h>
#include <stdlib.h>
#include <time.h>

uint32_t g_barrier_sync_watch;

unsigned long long ps3_ms_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (unsigned long long)t.tv_sec * 1000 + (unsigned long long)t.tv_nsec / 1000000;
}

void vm_write16(uint64_t a, uint16_t v) { (void)a; (void)v; abort(); }
