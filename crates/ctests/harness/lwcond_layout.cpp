// sys_lwcond_t layout: sys_lwcond_create and sys_lwcond_wait, cut out of
// runtime/ppu/ppu_sysprx.cpp, over stubbed guest memory. sys_lwcond_t is 8 bytes: +0x00 the
// lwmutex EA, +0x04 the queue id (sysPrxForUser.h's sys_lwcond_t_hle). Checks both words,
// that nothing is written past them, and that the wait finds the lwcond's lwmutex.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <ctime>
#include <pthread.h>
static uint8_t mem[0x10000];
static void vm_write32(uint32_t a, uint32_t v) { for (int i = 0; i < 4; i++) mem[a + i] = (uint8_t)(v >> (24 - 8 * i)); }
static void vm_write64(uint32_t a, uint64_t v) { vm_write32(a, (uint32_t)(v >> 32)); vm_write32(a + 4, (uint32_t)v); }
static uint32_t vm_read32(uint32_t a) { return (uint32_t)mem[a] << 24 | mem[a + 1] << 16 | mem[a + 2] << 8 | mem[a + 3]; }
static uint64_t vm_read64(uint32_t a) { return (uint64_t)vm_read32(a) << 32 | vm_read32(a + 4); }
struct ppu_context { uint64_t gpr[32]; uint32_t thread_id; };
/* The lwmutex side of the wait: record which lwmutex it asked for and hand back no slot,
 * so the wait returns at once. */
#define LWM_OWNER 0x00
#define LWM_RECUR 0x04
static uint32_t s_asked = 0xFFFFFFFFu;
struct LwmSlot;
static struct LwmSlot* lwm_slot(uint32_t lwmutex) { s_asked = lwmutex; return nullptr; }
static void lwm_release(struct LwmSlot*) {}
static int lwm_acquire(struct LwmSlot*, uint64_t) { return 1; }
static void Sleep(unsigned) {}
struct PosixLwcond { pthread_mutex_t m; pthread_cond_t c; uint32_t waiters, pending; };
static PosixLwcond* lwc_get(uint32_t) { return nullptr; }
static int lwc_trace(void) { return 0; }
/* LWCOND_FUNCTIONS */
int main() {
    const uint32_t LWC = 0x1000, MTX = 0x2468;
    memset(mem, 0xAA, sizeof mem);
    ppu_context c = {};
    c.gpr[3] = LWC; c.gpr[4] = MTX; c.gpr[5] = 0x3000;
    sys_lwcond_create(&c);
    int fails = 0;
    uint32_t w0 = vm_read32(LWC), w4 = vm_read32(LWC + 4);
    int ok = w0 == MTX && w4 != 0 && w4 != 0xAAAAAAAAu && c.gpr[3] == 0;
    printf("[%s] create: +0x00 = 0x%08X (lwmutex 0x%08X), +0x04 = 0x%08X (queue id)\n",
           ok ? "PASS" : "FAIL", w0, MTX, w4);
    fails += !ok;
    int guard = 1;
    for (int i = 8; i < 16; i++) guard &= mem[LWC + i] == 0xAA;
    printf("[%s] create: nothing written past the 8-byte sys_lwcond_t\n", guard ? "PASS" : "FAIL");
    fails += !guard;
    c = ppu_context{}; c.gpr[3] = LWC;
    sys_lwcond_wait(&c);
    ok = s_asked == MTX;
    printf("[%s] wait: uses lwmutex 0x%08X\n", ok ? "PASS" : "FAIL", s_asked);
    fails += !ok;
    return fails ? 1 : 0;
}
