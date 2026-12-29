/* Which lifted code runs at an address, and the driver around it (spu_channels.c): streamed and
 * relocated code, overlays, tasks, the lookup caches, the interpreter's way back into lifted code,
 * stack resets, returns through any register, and short DMA lists. */
#include "spu_context.h"
#include "spu_dma.h"
#include "spu_interp.h"
#include "spu_overlay_residency.h"
#include "../spu_helpers.h"
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define GUEST_SIZE 0x00100000u
uint8_t* vm_base;
uint32_t g_barrier_sync_watch;
unsigned long long ps3_ms_now(void) { return 0; }
void vm_write16(uint64_t a, uint16_t v) { (void)a; (void)v; abort(); }
void spu_wrch(spu_context*, uint32_t, u128);
void spu_overlay_register_region(uint32_t, uint32_t, int);
void spu_overlay_register_region_reloc(uint32_t, uint32_t, uint32_t, int);
void spu_overlay_note_get(spu_context*, uint32_t, const uint8_t*, uint32_t);
void spu_overlay_register_source(uint32_t, int);
void spu_overlay_register_sig(const uint8_t sig[16], int);

/* The lifted-code registry (spu_channels.c), which the test registers into. */
typedef void (*test_spu_fn)(spu_context*);
void spu_begin_image(int image_id);
void spu_register_function(uint32_t addr, test_spu_fn fn);
test_spu_fn spu_lookup(uint32_t addr, int image_id);
test_spu_fn spu_lifted_lookup(const spu_context* ctx, uint32_t lsa);
void spu_stop(spu_context* ctx);

/* ---------------------------------------------------------------------------
 * Harness
 * -----------------------------------------------------------------------*/
static int g_pass, g_fail;

static void check(int ok, const char* what)
{
    if (ok) { g_pass++; return; }
    g_fail++;
    printf("  FAIL: %s\n", what);
}

#define CHECK(cond)  check((cond), #cond)

/* ---------------------------------------------------------------------------
 * The SMC micro-interpreter steps past branch hints.
 *
 * Runtime-generated stub code -- the WWS/SPURS jobmanager writes it into local
 * store and calls it, so it is never lifted -- reaches spu_indirect_branch,
 * which finds no lifted function for it and micro-interprets the live bytes
 * until a branch lands back in lifted code. hbra and hbrr are RI18-form branch
 * hints, 7-bit opcodes 0x08 and 0x09 (the same op7 group as ila), and no-ops
 * for execution. A decoder that reads the wrong opcode field treats the hint
 * as UNKNOWN, bails, and drops the SPU into branch-to-0: Yakuza: Dead Souls'
 * EDGE geometry task carried an hbrr and died exactly there. The snippet puts
 * a real hbrr (0x12033296, the word from that task) and an hbra between two
 * il's and an indirect branch -- if either hint is not stepped over, the il
 * after it never runs and the branch is never reached.
 * -----------------------------------------------------------------------*/
static void ls_put_be32(uint8_t* p, uint32_t w)
{ p[0]=(uint8_t)(w>>24); p[1]=(uint8_t)(w>>16); p[2]=(uint8_t)(w>>8); p[3]=(uint8_t)w; }

static void test_smc_branch_hints(void)
{
    spu_context* ctx = (spu_context*)calloc(1, sizeof *ctx);
    if (!ctx) { check(0, "calloc spu_context for the SMC hint test"); return; }
    spu_context_init(ctx, 0);

    const uint32_t PC = 0x400, TARGET = 0x2000;
    ls_put_be32(&ctx->ls[PC + 0x00], 0x40800282u);   /* il   $2, 5            */
    ls_put_be32(&ctx->ls[PC + 0x04], 0x10000000u);   /* hbra  (op7 0x08) hint */
    ls_put_be32(&ctx->ls[PC + 0x08], 0x12033296u);   /* hbrr  (op7 0x09) hint */
    ls_put_be32(&ctx->ls[PC + 0x0C], 0x40800383u);   /* il   $3, 7            */
    ls_put_be32(&ctx->ls[PC + 0x10], 0x35000380u);   /* bi   $7               */

    ctx->gpr[7]._u32[0] = TARGET;                    /* the bi's target        */
    ctx->pc = PC;                                    /* 0x400: nothing lifted here */
    ctx->image_id = 0;
    ctx->resident_ovl = 0;
    ctx->policy_mode = 0;

    spu_indirect_branch(ctx);

    check(ctx->gpr[2]._u32[0] == 5, "the il before the hints ran");
    check(ctx->gpr[3]._u32[0] == 7,
          "the il after the hints ran (a hint left as UNKNOWN is the branch-to-0 bug)");
    check(ctx->pc == TARGET, "the indirect branch past the hints was reached");

    g_spu_trampoline_fn = 0;                          /* don't leak the pending transfer */
    free(ctx);
}

/* Yakuza's generated job stub at LS 0x4C10 toggles a word using xori.
 * Exercise the observed aliasing form and a negative immediate in every lane. */
static void test_smc_xori(void)
{
    spu_context* ctx = (spu_context*)calloc(1, sizeof *ctx);
    if (!ctx) { check(0, "allocate SMC XOR context"); return; }
    spu_context_init(ctx, 0);
    const uint32_t pc = 0x500, target = 0x2000;
    ls_put_be32(&ctx->ls[pc], 0x44012850u); /* xori $80,$80,4 */
    ls_put_be32(&ctx->ls[pc + 4], 0x44FFE851u); /* xori $81,$80,-1 */
    ls_put_be32(&ctx->ls[pc + 8], 0x35000380u); /* bi $7 */
    const uint32_t lanes[4] = {0x4400A850u, 0x32000080u, 0, 0xFFFFFFFFu};
    for (int i = 0; i < 4; ++i) ctx->gpr[80]._u32[i] = lanes[i];
    ctx->gpr[7]._u32[0] = target;
    ctx->pc = pc;
    spu_indirect_branch(ctx);
    int alias_ok = 1, signed_ok = 1;
    for (int i = 0; i < 4; ++i) {
        alias_ok &= ctx->gpr[80]._u32[i] == (lanes[i] ^ 4u);
        signed_ok &= ctx->gpr[81]._u32[i] == ((lanes[i] ^ 4u) ^ 0xFFFFFFFFu);
    }
    check(alias_ok, "SMC xori applies to all lanes with rt == ra");
    check(signed_ok, "SMC xori sign-extends its 10-bit immediate");
    check(ctx->pc == target, "SMC xori continues to the following branch");
    g_spu_trampoline_fn = 0;
    free(ctx);
}

static void code_a(spu_context* ctx) { ctx->gpr[3]._u32[0] = 81; }
static void code_b(spu_context* ctx) { ctx->gpr[3]._u32[0] = 82; }
static void code_stale(spu_context* ctx) { ctx->gpr[3]._u32[0] = 83; }
/* Relocatable resident code (spu_overlay_register_region_reloc): one canonical lift
 * served wherever the title copies the code, with ctx->reloc_delta set. */
static void rl_fn0(spu_context* c) { c->gpr[9]._u32[0] = 0x40; }
static void rl_fn1(spu_context* c) { c->gpr[9]._u32[0] = 0x41; }
static void test_reloc_regions(void)
{
    spu_context* c = calloc(1, sizeof *c);
    if (!c) { check(0, "reloc: allocate"); return; }
    spu_context_init(c, 0); c->image_id = 121;
    spu_begin_image(140); spu_register_function(0x10000, rl_fn0); spu_register_function(0x10040, rl_fn1);
    spu_begin_image(0);
    spu_overlay_register_region_reloc(0x910000, 0x100, 0, 141);          /* rejected: canon 0 */
    spu_overlay_register_region_reloc(0x920000, 0x100, 0x3FF80, 142);    /* rejected: past LS */
    spu_overlay_note_get(c, 0x910000, c->ls + 0x5000, 16);
    spu_overlay_note_get(c, 0x920000, c->ls + 0x6000, 16);
    check(!c->resident_code[0].image_id, "reloc: invalid canon registrations are refused");
    spu_overlay_register_region_reloc(0x900000, 0x100, 0x10000, 140);
    spu_overlay_note_get(c, 0x900000, c->ls + 0x23450, 16);
    check(c->resident_code[0].image_id == 140 && c->resident_code[0].canon == 0x10000, "reloc: GET at any LSA makes the copy resident");
    c->reloc_delta = 0;
    check(spu_lifted_lookup(c, 0x23450) == rl_fn0, "reloc: placed entry runs the canonical lift");
    check(c->reloc_delta == 0x13450, "reloc: lookup sets placement - canon");
    check(spu_lifted_lookup(c, 0x23490) == rl_fn1, "reloc: second function at canon + offset");
    c->reloc_delta = 0;
    check(spu_lifted_lookup(c, 0x23450) == rl_fn0, "reloc: repeated lookup (cache hit)");
    check(c->reloc_delta == 0x13450, "reloc: a cache hit restores the delta");
    check(spu_lifted_lookup(c, 0x10000) == NULL, "reloc: the canonical address itself is not served");
    spu_overlay_note_get(c, 0x900000, c->ls + 0x30000, 16);
    int n = 0; for (unsigned s = 0; s < 4; ++s) n += c->resident_code[s].image_id == 140;
    check(n == 1, "reloc: a new placement takes over the image's slot");
    check(spu_lifted_lookup(c, 0x30040) == rl_fn1 && c->reloc_delta == 0x20000, "reloc: new placement, new delta");
    check(spu_lifted_lookup(c, 0x23450) == NULL, "reloc: the old placement is no longer resident");
    c->reloc_delta = 7;
    check(spu_lifted_lookup(c, 0x30000) == rl_fn0 && c->reloc_delta == 0x20000, "reloc: delta after placement change");
    free(c);
}

static void test_resident_code_regions(void)
{
    spu_context* ctx = (spu_context*)calloc(1, sizeof *ctx);
    if (!ctx) { check(0, "allocate streamed code context"); return; }
    spu_context_init(ctx, 0);
    const uint32_t a = 0x11000, b = 0x12000;
    spu_begin_image(81); spu_register_function(a, code_a);
    spu_begin_image(82); spu_register_function(b, code_b);
    spu_begin_image(83); spu_register_function(a, code_stale);
    spu_register_function(b, code_stale);
    spu_begin_image(0);
    spu_overlay_register_region(0x500000, 0x400, 81);
    spu_overlay_register_region(0x600000, 0x400, 82);
    ctx->image_id = 83;
    spu_overlay_note_get(ctx, 0x500000, ctx->ls + a, 0x100);
    spu_overlay_note_get(ctx, 0x600000, ctx->ls + b, 0x100);
    spu_overlay_note_get(ctx, 0x500100, ctx->ls + a + 0x100, 0x100);
    /* The interpreter's rejoin probe has to agree with the dispatcher. */
    check(spu_lifted_lookup(ctx, a) == code_a, "interpreter rejoins the first streamed job's code");
    check(spu_lifted_lookup(ctx, b) == code_b, "interpreter rejoins the second streamed job's code");
    ctx->pc = a; spu_indirect_branch(ctx);
    check(ctx->gpr[3]._u32[0] == 81, "first streamed job survives second job and continuation DMA");
    ctx->pc = b; spu_indirect_branch(ctx);
    check(ctx->gpr[3]._u32[0] == 82, "second streamed job overrides stale base-image code");
    spu_overlay_note_get(ctx, 0x700000, ctx->ls + a, 0x100);
    ctx->pc = a; spu_indirect_branch(ctx);
    check(ctx->gpr[3]._u32[0] != 81, "overwriting a code buffer invalidates its old image");
    check(spu_lifted_lookup(ctx, a) == code_stale, "an overwritten buffer falls back to the base image");
    ctx->pc = b; spu_indirect_branch(ctx);
    check(ctx->gpr[3]._u32[0] == 82, "overwriting one buffer preserves the other");
    g_spu_trampoline_fn = 0;
    free(ctx);
}


/* A streamed region registered with its code bytes dispatches by residency
 * after one exact comparison per load, never on stale or unverified bytes. */
static void code_verified(spu_context* ctx) { ctx->gpr[3]._u32[0] = 84; }
static void test_verified_resident_code_regions(void)
{
    spu_context* ctx = (spu_context*)calloc(1, sizeof *ctx);
    if (!ctx) { check(0, "allocate verified streamed code context"); return; }
    spu_context_init(ctx, 0);
    const uint32_t base = 0x13000, ea = 0x800000;
    uint8_t code[0x40];
    for (unsigned i = 0; i < sizeof code; ++i) code[i] = (uint8_t)(0x40 + i);
    spu_begin_image(84); spu_register_function(base, code_verified);
    spu_begin_image(85); spu_register_function(base, code_stale);
    spu_begin_image(0);
    const spu_overlay_code_segment seg = {base, sizeof code, code};
    const spu_overlay_code_segment outside = {base + 0x3F0, sizeof code, code};
    check(!spu_overlay_register_verified_region(ea, base, 0x400, 84, &outside, 1),
          "verified region rejects code outside its span");
    check(spu_overlay_register_verified_region(ea, base, 0x400, 84, &seg, 1),
          "verified region registers");
    ctx->image_id = 85;

    memcpy(ctx->ls + base, code, sizeof code);
    spu_overlay_note_get(ctx, ea, ctx->ls + base, 0x200);
    check(ctx->resident_code[0].verify_state == 1, "a load leaves the region pending");
    check(spu_lifted_lookup(ctx, base) == code_verified, "matching load dispatches its lifted code");
    check(ctx->resident_code[0].verify_state == 2, "first dispatch verifies the load");
    ctx->ls[base] ^= 0xFF; /* an untracked store is not re-compared per transfer */
    check(spu_lifted_lookup(ctx, base) == code_verified, "verified load dispatches without recomparison");

    spu_overlay_note_get(ctx, ea + 0x200, ctx->ls + base + 0x200, 0x100);
    check(ctx->resident_code[0].verify_state == 1, "continuation GET re-arms verification");
    check(spu_lifted_lookup(ctx, base) == NULL, "mismatching bytes stay interpreted");
    check(spu_lifted_lookup(ctx, base) == NULL, "rejected load is not compared again");

    memcpy(ctx->ls + base, code, sizeof code);
    spu_overlay_note_get(ctx, ea, ctx->ls + base, 0x200);
    check(spu_lifted_lookup(ctx, base) == code_verified, "a fresh load is verified again");

    spu_overlay_note_get(ctx, 0x900000, ctx->ls + base + 0x80, 0x80);
    check(spu_lifted_lookup(ctx, base) != code_verified, "foreign DMA into the span clears residency");

    memset(ctx->resident_code, 0, sizeof ctx->resident_code);
    memcpy(ctx->ls + base + 0x1000, code, sizeof code);
    spu_overlay_note_get(ctx, ea, ctx->ls + base + 0x1000, 0x200);
    check(!ctx->resident_code[0].image_id, "a load at another LS address is not resident");
    g_spu_trampoline_fn = 0;
    free(ctx);
}

/* Dispatch memoizes registry lookups per host thread, misses included. An
 * image whose functions register after its address was first dispatched
 * (and missed) must still be found: registration invalidates the memo. */
static void test_registry_lookup_memo(void)
{
    spu_context* ctx = (spu_context*)calloc(1, sizeof *ctx);
    if (!ctx) { check(0, "allocate lookup memo context"); return; }
    spu_context_init(ctx, 0);
    const uint32_t a = 0x13000;
    spu_begin_image(92); spu_register_function(a, code_b);
    spu_begin_image(0);
    ctx->image_id = 91;
    check(spu_lifted_lookup(ctx, a) == NULL, "another image's function is not served");
    check(spu_lifted_lookup(ctx, a) == NULL, "a repeated miss stays a miss");
    spu_begin_image(91); spu_register_function(a, code_a);
    spu_begin_image(0);
    check(spu_lifted_lookup(ctx, a) == code_a, "registration invalidates a memoized miss");
    ctx->pc = a; spu_indirect_branch(ctx);
    check(ctx->gpr[3]._u32[0] == 81, "indirect dispatch reaches the newly registered function");
    ctx->image_id = 92;
    check(spu_lifted_lookup(ctx, a) == code_b, "memo entries are keyed by image");

    g_spu_trampoline_fn = 0;
    free(ctx);
}

/* Streamed code owns an LS interval; where it has no lift of its own there, only the lift of
 * the image that runs may answer (a module the task loaded into its region). */
static void rejoin_primary(spu_context* c) { c->gpr[7]._u32[0] = 11; }
static void rejoin_overlay(spu_context* c) { c->gpr[7]._u32[0] = 22; }
static void rejoin_task(spu_context* c) { c->gpr[7]._u32[0] = 33; }
static void rejoin_region(spu_context* c) { c->gpr[7]._u32[0] = 44; }
static void test_resident_interpreter_rejoin(void)
{
    const uint32_t a = 0x18000, hole = a + 4, outside = a + 0x100;
    spu_context* c = calloc(1, sizeof *c);
    if (!c) { check(0, "allocate rejoin context"); return; }
    spu_context_init(c, 0);
    spu_begin_image(91);
    spu_register_function(a, rejoin_primary);
    spu_register_function(hole, rejoin_primary);
    spu_register_function(outside, rejoin_primary);
    spu_begin_image(92); spu_register_function(a, rejoin_overlay);
    spu_register_function(hole, rejoin_overlay);
    spu_begin_image(93); spu_register_function(a, rejoin_task);
    spu_begin_image(94); spu_register_function(a, rejoin_region);
    spu_begin_image(0);
    c->image_id = 91;
    check(spu_lifted_lookup(c, a) == rejoin_primary, "no resident identity preserves primary rejoin");
    c->resident_ovl = 92;
    check(spu_lifted_lookup(c, a) == rejoin_overlay, "overlay rejoin wins over same-LSA primary");
    c->gpr[7]._u32[0] = 0; spu_dispatch(c, a);
    check(c->gpr[7]._u32[0] == 22, "dispatcher actually executes resident overlay");
    c->resident_task = 93;
    check(spu_lifted_lookup(c, a) == rejoin_task, "task rejoin wins over overlay and primary");
    check(spu_lifted_lookup(c, hole) == rejoin_overlay, "task registry hole falls through to overlay");
    spu_overlay_register_region(0x810000, 0x100, 94);
    spu_overlay_note_get(c, 0x810000, c->ls + a, 16);
    check(spu_lifted_lookup(c, a) == rejoin_region, "resident code rejoin wins all identities");
    c->gpr[7]._u32[0] = 0; spu_dispatch(c, a);
    check(c->gpr[7]._u32[0] == 44, "dispatcher actually executes authoritative resident code");
    check(spu_lifted_lookup(c, hole) == rejoin_primary, "a module inside the region runs the task's own lift");
    const uint32_t bare = a + 8;
    check(spu_lifted_lookup(c, bare) == NULL, "code nobody lifted stays unlifted");
    check(spu_lifted_lookup(c, outside) == rejoin_primary, "exclusive region end leaves primary eligible");
    check(spu_lifted_lookup(c, a-4) == NULL, "address before region is not its code");
    /* IL r8,123; only real interpreter execution can set this register. */
    const uint32_t il = 0x40800000u | (123u << 7) | 8u;
    ls_put_be32(&c->ls[bare], il);
    c->status = 0; c->gpr[8]._u32[0] = 0;
    uint32_t next = spu_interp_run_until(c, bare, bare + 4);
    check(next == bare+4 && c->gpr[8]._u32[0] == 123,
          "owner miss executes actual LS instruction instead of stale-primary rejoin");
    c->pc = a; c->status = 0;
    check(spu_interp_run_until(c, a, a+4) == a && c->pc == a,
          "interpreter rejoins correct resident entry before guest execution");
    spu_overlay_note_get(c, 0x810010, c->ls + a + 16, 16);
    check(spu_lifted_lookup(c, a) == rejoin_region, "continuation DMA preserves code owner");
    spu_overlay_note_get(c, 0x820000, c->ls + a, 16);
    check(spu_lifted_lookup(c, a) == rejoin_task, "conflicting DMA invalidation exposes task again");
    c->resident_task = 0;
    check(spu_lifted_lookup(c, a) == rejoin_overlay, "cleared task exposes overlay");
    c->resident_ovl = 0;
    check(spu_lifted_lookup(c, a) == rejoin_primary, "cleared resident identities expose primary");
    check(spu_lifted_lookup(c, 0x19000) == NULL, "all registry misses stay unlifted");
    g_spu_trampoline_fn = 0;
    free(c);
}

/* The dispatch cache (on unless SPU_DISPATCH_CACHE=0) must answer exactly as
 * the resolver would after each input it keys on changes: a registration, a
 * resident-code change through spu_overlay_note_get, the resident task and
 * overlay, and a context re-initialised at the same address. */
static void dc_primary(spu_context* c) { c->gpr[9]._u32[0] = 1; }
static void dc_overlay(spu_context* c) { c->gpr[9]._u32[0] = 2; }
static void dc_task(spu_context* c)    { c->gpr[9]._u32[0] = 3; }
static void dc_region(spu_context* c)  { c->gpr[9]._u32[0] = 4; }
static void test_dispatch_cache(void)
{
    const uint32_t a = 0x1C000;
    spu_context* c = calloc(1, sizeof *c);
    spu_context* d = calloc(1, sizeof *d);
    if (!c || !d) { check(0, "allocate dispatch cache contexts"); free(c); free(d); return; }
    spu_context_init(c, 0); spu_context_init(d, 1);
    spu_begin_image(121); spu_register_function(a, dc_primary);
    spu_begin_image(122); spu_register_function(a, dc_overlay);
    spu_begin_image(124); spu_register_function(a, dc_region);
    spu_begin_image(0);
    c->image_id = 121; d->image_id = 121;
    check(spu_lifted_lookup(c, a) == dc_primary, "dcache: first lookup resolves the primary image");
    check(spu_lifted_lookup(c, a) == dc_primary, "dcache: repeated lookup gives the same answer");

    c->resident_ovl = 122;
    check(spu_lifted_lookup(c, a) == dc_overlay, "dcache: a resident overlay changes the answer");
    c->resident_task = 123;   /* nothing registered for the task here yet */
    check(spu_lifted_lookup(c, a) == dc_overlay, "dcache: task miss falls through to the overlay");
    spu_begin_image(123); spu_register_function(a, dc_task); spu_begin_image(0);
    check(spu_lifted_lookup(c, a) == dc_task, "dcache: a later registration is seen at once");
    c->resident_task = 0; c->resident_ovl = 0;
    check(spu_lifted_lookup(c, a) == dc_primary, "dcache: clearing task and overlay restores the primary");

    spu_overlay_register_region(0x830000, 0x100, 124);
    spu_overlay_note_get(c, 0x830000, c->ls + a, 16);
    check(spu_lifted_lookup(c, a) == dc_region, "dcache: a resident region takes over");
    check(spu_lifted_lookup(d, a) == dc_primary, "dcache: another context on the thread keeps its own answer");
    spu_overlay_note_get(c, 0x840000, c->ls + a, 16);
    check(spu_lifted_lookup(c, a) == dc_primary, "dcache: a foreign GET into the region drops it");

    spu_overlay_note_get(c, 0x830000, c->ls + a, 16);
    check(spu_lifted_lookup(c, a) == dc_region, "dcache: the region is resident again");
    spu_context_init(c, 0); c->image_id = 121;   /* same address, new lifetime */
    check(spu_lifted_lookup(c, a) == dc_primary, "dcache: a re-initialised context does not inherit entries");
    /* A fresh lifetime that reaches the same residency count through another
     * region must not meet the old lifetime's entry either. */
    spu_context_init(c, 0); c->image_id = 121;
    spu_overlay_note_get(c, 0x830000, c->ls + a, 16);
    check(spu_lifted_lookup(c, a) == dc_region, "dcache: region resident in this lifetime");
    spu_context_init(c, 0); c->image_id = 121;
    spu_overlay_register_region(0x850000, 0x100, 125);
    spu_overlay_note_get(c, 0x850000, c->ls + a + 0x800, 16);
    check(spu_lifted_lookup(c, a) == dc_primary, "dcache: equal residency count in a new lifetime is a miss");

    if (!getenv("SPU_DISPATCH_CACHE")) {
        /* Only spu_overlay_note_get may change resident code; a direct write
         * that bypasses it keeps the cached answer, which shows the cache is
         * on by default. */
        spu_overlay_note_get(c, 0x830000, c->ls + a, 16);
        check(spu_lifted_lookup(c, a) == dc_region, "dcache: region resident before the bypass");
        memset(c->resident_code, 0, sizeof c->resident_code);
        check(spu_lifted_lookup(c, a) == dc_region, "dcache: on by default (a hit skips the resolver)");
    }
    free(c); free(d);
}

/* A real taskset also stores 0xA70 in its API table. That address alone
 * cannot distinguish Sony's resident scheduler from a synthetic HLE task. */
static void test_lle_taskset_syscall(void)
{
    spu_context* ctx = (spu_context*)calloc(1, sizeof *ctx);
    if (!ctx) { check(0, "allocate taskset context"); return; }
    spu_context_init(ctx, 0);
    spu_begin_image(84); spu_register_function(0xA70, code_a);
    spu_begin_image(0);
    ctx->image_id = 16;
    ctx->resident_ovl = 84;
    ctx->ls[0x27C6] = 0x0A; ctx->ls[0x27C7] = 0x70;
    ctx->gpr[3]._u32[0] = 3;
    ctx->pc = 0xA70; spu_indirect_branch(ctx);
    check(ctx->gpr[3]._u32[0] == 81, "LLE taskset syscall executes resident policy code");
    ctx->policy_mode = 1;
    ctx->gpr[3]._u32[0] = 3;
    ctx->pc = 0xA70; spu_indirect_branch(ctx);
    check(ctx->gpr[3]._u32[0] == 0, "synthetic HLE taskset retains syscall emulation");
    g_spu_trampoline_fn = 0;
    free(ctx);
}

extern void spu_taskset_register_task_elf(uint32_t, int, int);
static void test_taskset_resume_identity(void)
{
    spu_context* ctx = (spu_context*)calloc(1, sizeof *ctx);
    if (!ctx) { check(0, "allocate task resume context"); return; }
    spu_context_init(ctx, 0);
    spu_begin_image(85); spu_register_function(0x7BD4, code_a);
    spu_begin_image(86); spu_register_function(0x7BD4, code_b);
    spu_begin_image(84); spu_register_function(0xA70, code_stale);
    spu_begin_image(0);
    spu_taskset_register_task_elf(0x500000, 85, 84);
    spu_taskset_register_task_elf(0x600000, 86, 84);
    ctx->image_id = 16; ctx->resident_ovl = 84;
    ctx->ls[0x2795] = 0x50; ctx->ls[0x2797] = 3; /* ELF flag bits */
    ctx->resident_task = 85;
    ctx->pc = 0xA70; spu_indirect_branch(ctx);
    ctx->pc = 0x7BD4; spu_indirect_branch(ctx);
    check(ctx->gpr[3]._u32[0] == 81, "scheduler return resolves the original task's internal PC");
    ctx->pc = 0xA70; spu_indirect_branch(ctx);
    ctx->ls[0x2795] = 0x60;
    ctx->pc = 0x7BD4; spu_indirect_branch(ctx);
    check(ctx->gpr[3]._u32[0] == 82, "resuming another ELF switches ownership of the same PC");
    g_spu_trampoline_fn = 0;
    free(ctx);
}

extern void spu_register_stack_reset_entry(uint32_t, int);
extern void spu_halt(spu_context*);
extern int spu_run_with_halt(void (*)(spu_context*), spu_context*);
static int stack_reset_depth, stale_caller_ran;
static uint32_t stack_reset_ret = 0xFFFFFFFFu;
static void* stack_reset_irq = (void*)1;
static void reset_target(spu_context* ctx)
{
    stack_reset_depth = (int)ctx->host_depth;
    stack_reset_ret = ctx->drain_ret_pc;
    stack_reset_irq = ctx->irq_frame;
    spu_halt(ctx);
}
static void nested_reset(spu_context* ctx)
{
    static int armed_frame;   /* stands in for an enclosing drain's armed irq frame */
    ctx->host_depth += 4;
    ctx->drain_ret_pc = 0x1234;   /* an enclosing drain's return point */
    ctx->irq_frame = &armed_frame;
    ctx->pc = 0x838;
    spu_indirect_branch(ctx);
    stale_caller_ran = 1;
}
static void direct_reset(spu_context* ctx)
{
    ctx->host_depth = 3;
    ctx->pc = 0x838;
    g_spu_trampoline_fn = reset_target;
    SPU_DRAIN(ctx);
    stale_caller_ran = 1;
}
static void test_guest_stack_reset(void)
{
    spu_context* ctx = (spu_context*)calloc(1, sizeof *ctx);
    if (!ctx) { check(0, "allocate stack reset context"); return; }
    spu_context_init(ctx, 0);
    spu_begin_image(87); spu_register_function(0x838, reset_target);
    spu_begin_image(0);
    spu_register_stack_reset_entry(0x838, 87);
    ctx->image_id = 87;
    stack_reset_depth = -1; stale_caller_ran = 0;
    spu_run_with_halt(nested_reset, ctx);
    check(stack_reset_depth == 0, "one-way kernel entry discards nested host call frames");
    check(!stale_caller_ran, "exited workload cannot resume its obsolete caller");
    /* The abandoned drains' return point goes with their frames: a later
     * return to that address must not stop the interpreter fallback there. */
    check(stack_reset_ret == 0, "stack reset leaves no drain return point behind");
    /* And no drain's irq frame: it lived on an abandoned host frame, and an iret
     * would longjmp into it. */
    check(stack_reset_irq == 0, "stack reset leaves no irq frame of an abandoned drain behind");
    stack_reset_depth = -1; stale_caller_ran = 0;
    spu_run_with_halt(direct_reset, ctx);
    check(stack_reset_depth == 0 && !stale_caller_ran,
          "direct trampoline transfers honor registered stack resets");
    free(ctx);
}

static void nested_task_resume(spu_context* ctx)
{
    ctx->host_depth = 5;
    ctx->pc = 0x7BD4;
    spu_indirect_branch(ctx);
    stale_caller_ran = 1;
}
static void test_taskset_resume_stack(void)
{
    spu_context* ctx = (spu_context*)calloc(1, sizeof *ctx);
    if (!ctx) { check(0, "allocate task resume stack"); return; }
    spu_context_init(ctx, 0);
    spu_begin_image(88); spu_register_function(0x7BD4, reset_target);
    spu_begin_image(0);
    spu_taskset_register_task_elf(0x700000, 88, 84);
    ctx->image_id = 16; ctx->resident_ovl = 84;
    ctx->ls[0x2795] = 0x70;
    stack_reset_depth = -1; stale_caller_ran = 0;
    spu_run_with_halt(nested_task_resume, ctx);
    check(stack_reset_depth == 0, "restored task runs without the scheduler's host frames");
    check(!stale_caller_ran, "task resume discards the old scheduler continuation");
    free(ctx);
}

static int duplicate_continuation;
static void caller_continuation(spu_context* ctx)
{
    ++duplicate_continuation;
    ctx->gpr[1]._u32[0] += 16;
}
static void test_alternate_link_return(void)
{
    spu_context* ctx = (spu_context*)calloc(1, sizeof *ctx);
    if (!ctx) { check(0, "allocate alternate return context"); return; }
    spu_context_init(ctx, 0);
    spu_begin_image(89); spu_register_function(0x900, caller_continuation);
    spu_begin_image(0);
    ctx->image_id = 89; ctx->host_depth = 1;
    ctx->gpr[0]._u32[0] = 0x888; /* callee used r0 for a nested call */
    ctx->gpr[1]._u32[0] = 0x2c00;
    ctx->pc = 0x900; /* bi r7, with r7 holding the caller's saved link */
    g_spu_trampoline_fn = spu_indirect_branch;
    duplicate_continuation = 0;
    spu_drain_call(ctx, 0x900);
    check(!duplicate_continuation && ctx->gpr[1]._u32[0] == 0x2c00,
          "alternate-register return does not execute the caller inside the callee");
    check(!g_spu_trampoline_fn, "alternate return leaves no pending continuation");
    ctx->policy_mode = 1;
    ctx->ls[0x27C6] = 0x0a; ctx->ls[0x27C7] = 0x70;
    ctx->gpr[0]._u32[0] = 0x900; ctx->gpr[3]._u32[0] = 3;
    ctx->pc = 0xa70; spu_indirect_branch(ctx); spu_drain_call(ctx, 0x900);
    check(ctx->pc == 0x900 && ctx->gpr[3]._u32[0] == 0,
          "synthetic HLE calls publish their architectural return PC");
    free(ctx);
}

/* The registry holds one entry per lifted function across EVERY image, and a
 * whole game's SPU workload is far more than one image: Yakuza registers ~170k.
 * Images register in dependency order, so a too-small cap silently dropped the
 * LAST ones -- the SPURS job-chain policy, the job binaries and the Edge
 * geometry task -- and every indirect branch into them fell through to a
 * branch-to-0 that read as a lifter bug. Register well past the old 65536 cap
 * and confirm the entries above it survive and are found, so a too-small
 * registry can never return as that silent, mislabelled failure.
 *
 * Runs last: its filler entries use their own image id and a key range clear of the
 * others', so they cannot shadow anything the checks above relied on. */
static void test_registry_capacity(void)
{
    const uint32_t OLD_CAP = 65536u;             /* the cap this fix raised */
    const uint32_t N       = OLD_CAP + 4096u;    /* comfortably past it */
    const uint32_t BASE    = 0x00080000u;        /* unique keys, clear of LS and IMG_ENTRY */
    const int      IMG     = 77;                 /* its own image id */

    spu_begin_image(IMG);
    for (uint32_t i = 0; i < N; i++)
        spu_register_function(BASE + i * 4u, code_a);

    check(spu_lookup(BASE + 100u * 4u, IMG) == code_a,
          "an early registry entry is found");
    check(spu_lookup(BASE + OLD_CAP * 4u, IMG) == code_a,
          "an entry at the old 65536 cap is retained (it used to be dropped)");
    check(spu_lookup(BASE + (N - 1u) * 4u, IMG) == code_a,
          "the last entry, well past the old cap, is retained");
}

/* Short list elements occupy separate quadwords in LS. The effective
 * address supplies the byte offset within each quadword. Chroma rows in
 * movie decoding use eight-byte elements, making packed advancement corrupt
 * every other block even though ordinary sixteen-byte transfers work. */
static void submit_short_dma_list(spu_context* ctx, uint32_t cmd)
{
    spu_wrch(ctx, MFC_LSA, spu_pref_u32(0x207)); /* low bits ignored for lists */
    spu_wrch(ctx, MFC_EAH, spu_zero());
    spu_wrch(ctx, MFC_EAL, spu_pref_u32(0x100));
    spu_wrch(ctx, MFC_Size, spu_pref_u32(24));
    spu_wrch(ctx, MFC_TagID, spu_pref_u32(2));
    spu_wrch(ctx, MFC_Cmd, spu_pref_u32(cmd));
}

static void test_short_dma_lists(void)
{
    static spu_context ctx;
    spu_context_init(&ctx, 0);
    /* This arena was already committed with mprotect above. */
    extern uint8_t g_vm_page_bitmap[];
    g_vm_page_bitmap[1] |= 1;
    const uint32_t ea[] = {0x80000, 0x80028, 0x80040};
    const uint32_t ls[] = {0x200, 0x218, 0x220};
    memset(ctx.ls + 0x200, 0xCC, 48);
    for (unsigned i = 0; i < 3; ++i) {
        spu_ls_write32(&ctx, 0x100 + i * 8, 8);
        spu_ls_write32(&ctx, 0x104 + i * 8, ea[i]);
        memset(ctx.ls + ls[i], 0x31 + i, 8);
        memset(vm_base + ea[i], 0, 8);
    }
    submit_short_dma_list(&ctx, MFC_PUTL_CMD);
    for (unsigned i = 0; i < 3; ++i)
        check(vm_base[ea[i]] == 0x31 + i && vm_base[ea[i] + 7] == 0x31 + i,
              "short PUT list reads the correct LS quadword and byte offset");

    /* The second GET stalls; resuming must retain the rounded cursor. */
    spu_ls_write32(&ctx, 0x108, 0x80000008u);
    memset(ctx.ls + 0x200, 0xCC, 48);
    submit_short_dma_list(&ctx, MFC_GETL_CMD);
    check(ctx.list_stall_dest_lsa[2] == 0x220 && ctx.ls[0x220] == 0xCC,
          "short GET list parks after its second quadword");
    spu_wrch(&ctx, MFC_WrListStallAck, spu_pref_u32(2));
    for (unsigned i = 0; i < 3; ++i)
        check(ctx.ls[ls[i]] == 0x31 + i && ctx.ls[ls[i] + 7] == 0x31 + i,
              "short GET list preserves alignment across stall acknowledgement");
    check(ctx.ls[0x208] == 0xCC && ctx.ls[0x210] == 0xCC && ctx.ls[0x228] == 0xCC,
          "short GET list leaves quadword padding untouched");
}

/* A lifted return through a NON-r0 link register. Sony's SPU compiler links
 * leaf/helper calls through r4/r5/r6/r8/r78 and returns with `bi $rN`; the
 * lifter lowers that to SPU_RET_REG(ctx, N). SPU_RET publishes r0 instead,
 * which is not where the guest is going, and spu_drain_call -- which stops a
 * translated call at its explicit return PC -- then sees pc != return_pc and
 * restarts dispatch from r0's stale value. Observed on LittleBigPlanet's
 * wwsjob policy module: every `brsl $r4, helper` ... `bi $r4` tore the
 * module out of its host frames two DMAs into its first run. */
static void callee_returns_via_r7(spu_context* ctx) { SPU_RET_REG(ctx, 7); }
static void callee_returns_via_r0(spu_context* ctx) { SPU_RET(ctx); }
static void test_nonzero_link_return(void)
{
    spu_context* ctx = (spu_context*)calloc(1, sizeof *ctx);
    if (!ctx) { check(0, "allocate non-r0 return context"); return; }
    spu_begin_image(90); spu_begin_image(0);
    ctx->image_id = 90; ctx->host_depth = 1;
    ctx->gpr[7]._u32[0] = 0x900;  /* the link the caller planted with brsl $r7 */
    ctx->gpr[0]._u32[0] = 0x888;  /* r0 holds an unrelated nested-call link */
    ctx->pc = 0x400;
    g_spu_trampoline_fn = 0;
    callee_returns_via_r7(ctx);
    spu_drain_call(ctx, 0x900);
    check(ctx->pc == 0x900, "SPU_RET_REG publishes the link register it returns through");
    check(!g_spu_trampoline_fn, "non-r0 link return leaves no pending continuation");
    check(ctx->status != SPU_STATUS_STOPPED_BY_HALT,
          "spu_drain_call accepts the non-r0 return at its return address");

    /* Negative control: the old lowering. r0 is not the return register, so
     * the drain's return-address check cannot match and it restarts dispatch. */
    ctx->host_depth = 1; ctx->status = 0; ctx->pc = 0x400;
    g_spu_trampoline_fn = 0;
    callee_returns_via_r0(ctx);
    spu_drain_call(ctx, 0x900);
    check(ctx->pc == 0x888, "SPU_RET publishes r0 (the defect the macro fixes)");
    check(ctx->status == SPU_STATUS_STOPPED_BY_HALT,
          "spu_drain_call restarts dispatch when a return publishes the wrong register");
    free(ctx);
}

/* Small GETs (under 512 bytes) can only match an overlay source by EA, and
 * spu_overlay_note_get skips the source scan for a small GET whose EA it has
 * never seen registered. That shortcut must never hide a source: every
 * registered EA still matches at every size, including while another thread
 * is registering, and only unregistered EAs are skipped. */
#define PREFILTER_SOURCES 120
static uint32_t prefilter_ea(unsigned i)
{
    /* Dense runs, multiples of large powers of two and zero, so EAs that
     * agree in their low or high bits all appear. */
    if (i == 0) return 0;
    if (i < 40) return 0x00700000u + i * 0x80u;
    if (i < 80) return (i - 39u) << 23;
    return 0x0A000000u + (i - 80u) * 0x10000u + 0x10u;
}
static volatile int g_prefilter_published;   /* sources registered so far */
static void* prefilter_reader(void* arg)
{
    spu_context* ctx = (spu_context*)arg;
    uintptr_t misses = 0;
    for (unsigned round = 0; round < 20000; ++round) {
        int n = __atomic_load_n(&g_prefilter_published, __ATOMIC_ACQUIRE);
        if (!n) continue;
        unsigned i = (round * 2654435761u) % (unsigned)n;
        ctx->resident_ovl = 0;
        spu_overlay_note_get(ctx, prefilter_ea(i), ctx->ls + 0x20000, 16);
        if (ctx->resident_ovl != (int)(200 + i)) misses++;
        if (n == PREFILTER_SOURCES && round > 10000) break;
    }
    return (void*)misses;
}
static void test_overlay_source_prefilter(void)
{
    spu_context* ctx[3];
    for (int t = 0; t < 3; ++t) {
        ctx[t] = (spu_context*)calloc(1, sizeof *ctx[t]);
        if (!ctx[t]) { check(0, "allocate prefilter context"); return; }
        spu_context_init(ctx[t], 0);
    }
    pthread_t th[3];
    for (int t = 0; t < 3; ++t) pthread_create(&th[t], NULL, prefilter_reader, ctx[t]);
    for (unsigned i = 0; i < PREFILTER_SOURCES; ++i) {
        spu_overlay_register_source(prefilter_ea(i), (int)(200 + i));
        __atomic_store_n(&g_prefilter_published, (int)(i + 1), __ATOMIC_RELEASE);
    }
    uintptr_t misses = 0;
    for (int t = 0; t < 3; ++t) { void* r; pthread_join(th[t], &r); misses += (uintptr_t)r; }
    check(misses == 0, "a small GET of an EA registered before it never misses, even mid-registration");

    spu_context* c = ctx[0];
    int all = 1;
    static const uint32_t sizes[] = { 4, 16, 128, 511, 512, 0x400 };
    for (unsigned i = 0; i < PREFILTER_SOURCES; ++i)
        for (unsigned k = 0; k < sizeof sizes / sizeof sizes[0]; ++k) {
            c->resident_ovl = 0;
            spu_overlay_note_get(c, prefilter_ea(i), c->ls + 0x20000, sizes[k]);
            if (c->resident_ovl != (int)(200 + i)) all = 0;
        }
    check(all, "every registered EA matches at every GET size");

    c->resident_ovl = 5;
    spu_overlay_note_get(c, 0x00700040u, c->ls + 0x20000, 16);
    spu_overlay_note_get(c, 0x0BFF0000u, c->ls + 0x20000, 16);
    check(c->resident_ovl == 5, "a small GET of an unregistered EA changes nothing");

    /* Signature entries still need a sizeable GET; the EA set is not used for them. */
    uint8_t sig[16];
    for (int b = 0; b < 16; ++b) sig[b] = (uint8_t)(0xA0 + b);
    spu_overlay_register_sig(sig, 330);
    memcpy(c->ls + 0x20000, sig, 16);
    c->resident_ovl = 5;
    spu_overlay_note_get(c, 0x0C000040u, c->ls + 0x20000, 256);
    check(c->resident_ovl == 5, "a small GET carrying a signature at an unregistered EA does not match");
    spu_overlay_note_get(c, 0x0C000040u, c->ls + 0x20000, 512);
    check(c->resident_ovl == 330, "a 512-byte GET still matches by signature");
    for (int t = 0; t < 3; ++t) free(ctx[t]);
}

int main(void)
{
    /* Runtime-generated branch hints, before the registry has anything in it
     * so the micro-interpreter path is the one that runs. */
    test_smc_branch_hints();
    test_smc_xori();
    test_resident_code_regions();
    test_reloc_regions();
    test_verified_resident_code_regions();
    test_registry_lookup_memo();
    test_resident_interpreter_rejoin();
    test_dispatch_cache();
    test_lle_taskset_syscall();
    test_taskset_resume_identity();
    test_guest_stack_reset();
    test_taskset_resume_stack();
    test_alternate_link_return();
    test_nonzero_link_return();
    test_overlay_source_prefilter();

    vm_base = (uint8_t*)mmap(NULL, GUEST_SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (vm_base == MAP_FAILED) return 1;
    test_short_dma_lists();
    test_registry_capacity();

    printf("SPU code lookup: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
