// sys_lwmutex_create and sys_lwmutex_trylock, cut out of runtime/ppu/ppu_sysprx.cpp (with
// its LWM_OWNER, LWM_RECUR and LWM_SELF), over stubbed guest memory and one stub host slot.
// Checks that sys_lwmutex_t.attribute (+0x08) is protocol | recursive, that a free lwmutex is
// taken and the owner's trylock nests, and that a trylock of a lwmutex another thread holds
// answers CELL_EBUSY (0x8001000A, sign-extended; 0x8001000B is CELL_ETIMEDOUT) and leaves the
// holder's owner and recursion alone. FIOS in PlayStation All-Stars Battle Royale logged
// "sys_lwmutex_trylock failed" on every contended poll when it got ETIMEDOUT.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
static uint8_t mem[0x10000];
static void vm_write32(uint32_t a, uint32_t v) { for (int i = 0; i < 4; i++) mem[a + i] = (uint8_t)(v >> (24 - 8 * i)); }
static uint32_t vm_read32(uint32_t a) { return (uint32_t)mem[a] << 24 | mem[a + 1] << 16 | mem[a + 2] << 8 | mem[a + 3]; }
struct ppu_context { uint64_t gpr[32]; uint64_t thread_id; };
/* LWM_DEFINES */
#ifndef LWM_ATTR
#define LWM_ATTR 0x08
#endif
/* One host slot standing in for the Rust lock table; hold tracking stays off. */
struct LwmSlot { int held; };
struct LwmTrace { volatile long long holder, acq_us, acq_fences; volatile unsigned long long acq_cpu_us; };
static LwmSlot s_slot;
static LwmTrace s_trace;
static struct LwmSlot* lwm_slot(uint32_t) { return &s_slot; }
static void lwm_release(struct LwmSlot* sl) { sl->held = 0; }
static int lwm_try(struct LwmSlot* sl) { if (sl->held) return 0; sl->held = 1; return 1; }
static int lwm_trace(void) { return 0; }
static struct LwmTrace* lwm_find(uint32_t) { return &s_trace; }
static long long lwm_now_us(void) { return 0; }
static volatile long long g_gcm_ref_pub_count = 0;
/* LWM_FUNCTIONS */
static int fails = 0;
static void check(bool ok, const char* what, unsigned long long got)
{
    printf("[%s] %s (0x%llX)\n", ok ? "PASS" : "FAIL", what, got);
    fails += !ok;
}
int main() {
    const uint32_t LWM = 0x1000, ATTR = 0x2000, A = 0x101, B = 0x102;
    memset(mem, 0, sizeof mem);
    vm_write32(ATTR + 0, 0x2);      /* protocol: SYS_SYNC_PRIORITY */
    vm_write32(ATTR + 4, 0x10);     /* SYS_SYNC_RECURSIVE */
    ppu_context c = {};
    c.gpr[3] = LWM; c.gpr[4] = ATTR; c.thread_id = A;
    sys_lwmutex_create(&c);
    check(c.gpr[3] == 0, "create returns CELL_OK", c.gpr[3]);
    check(vm_read32(LWM + LWM_ATTR) == 0x12, "attribute is protocol | recursive", vm_read32(LWM + LWM_ATTR));
    c = {}; c.gpr[3] = LWM; c.thread_id = A;
    sys_lwmutex_trylock(&c);
    check(c.gpr[3] == 0 && vm_read32(LWM + LWM_OWNER) == A && vm_read32(LWM + LWM_RECUR) == 1,
          "trylock on a free lwmutex takes it", c.gpr[3]);
    c = {}; c.gpr[3] = LWM; c.thread_id = A;
    sys_lwmutex_trylock(&c);
    check(c.gpr[3] == 0 && vm_read32(LWM + LWM_RECUR) == 2, "the owner's trylock nests", c.gpr[3]);
    c = {}; c.gpr[3] = LWM; c.thread_id = B;
    sys_lwmutex_trylock(&c);
    check(c.gpr[3] == 0xFFFFFFFF8001000Aull, "trylock while another thread holds it is CELL_EBUSY", c.gpr[3]);
    check(vm_read32(LWM + LWM_OWNER) == A && vm_read32(LWM + LWM_RECUR) == 2,
          "a refused trylock leaves owner and recursion", vm_read32(LWM + LWM_OWNER));
    return fails ? 1 : 0;
}
