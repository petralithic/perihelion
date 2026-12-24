// Host-to-guest calls (crates/runtime ppu/dispatch.rs) seen from C++: a never-dispatched call
// is told apart from one that completed with 0; 64-bit arguments and result; the trampoline;
// the active context restored when the callback throws.
#include "ppu_context.h"
#include <cassert>
#include <cstdio>
#include <stdexcept>
extern "C" {
uint8_t* vm_base;
uint32_t ppu_vm_size;
void ppu_register_function(uint64_t addr, void (*fn)(ppu_context*));
void ps3_indirect_call_to(ppu_context* ctx, uint32_t target);
ppu_context* ppu_active_ctx(void);
int ppu_guest_call_ct_checked(uint32_t code, uint32_t toc, uint64_t, uint64_t, uint64_t, uint64_t,
                              uint64_t, uint64_t, uint64_t, uint64_t, uint64_t* result);
}
static unsigned calls = 0;
static bool throwing = false, trampoline = false, done = false;
static void tail(void* p) { ((ppu_context*)p)->gpr[3] = 0xFEDCBA9876543210ULL; }
static void guest(ppu_context* c)
{
    ++calls;
    assert(c == ppu_active_ctx()); assert(c->gpr[2] == 0x12345678); assert(c->thread_id == 99);
    assert(c->gpr[13] == 0x10F07000u);   /* the main thread's TLS */
    for (unsigned i = 0; i < 8; ++i) assert(c->gpr[3 + i] == 0x100000000ULL + i);
    if (throwing) { c->tramp = tail; throw std::runtime_error("callback did not complete"); }
    c->gpr[3] = 0;
    if (trampoline) c->tramp = tail;
}
static int invoke(uint32_t code, uint64_t* out)
{
    return ppu_guest_call_ct_checked(code, 0x12345678, 0x100000000ULL, 0x100000001ULL, 0x100000002ULL,
                                     0x100000003ULL, 0x100000004ULL, 0x100000005ULL, 0x100000006ULL,
                                     0x100000007ULL, out);
}
// Runs as a guest function, so that the calls have a caller.
static void owner_body(ppu_context* ctx)
{
    ppu_context& owner = *ctx; uint64_t out = 0xA5;
    assert(invoke(0x200, &out) == 0); assert(!calls && out == 0 && ppu_active_ctx() == &owner);
    assert(invoke(0, &out) == 0); assert(!calls);
    assert(invoke(0x100, nullptr) == 0); assert(!calls);
    assert(invoke(0x100, &out) == 1); assert(calls == 1 && out == 0 && ppu_active_ctx() == &owner);
    trampoline = true; assert(invoke(0x100, &out) == 1);
    assert(out == 0xFEDCBA9876543210ULL && ppu_active_ctx() == &owner);
    owner.tramp = tail; trampoline = false;
    assert(invoke(0x100, &out) == 1 && out == 0 && owner.tramp == tail); owner.tramp = nullptr;
    throwing = true; out = 0xA5; bool escaped = false;
    try { invoke(0x100, &out); } catch (const std::runtime_error&) { escaped = true; }
    assert(escaped && out == 0 && ppu_active_ctx() == &owner); assert(!owner.tramp);
    throwing = false; trampoline = false; assert(invoke(0x100, &out) == 1 && out == 0);
    done = true; puts("PASS never-dispatched vs completed zero, 64-bit result/args, trampoline, exception context restore");
}
int main()
{
    ppu_register_function(0x100, guest);
    ppu_register_function(0x300, owner_body);
    ppu_context owner{};
    owner.thread_id = 99;
    ps3_indirect_call_to(&owner, 0x300);
    return done ? 0 : 1;
}
