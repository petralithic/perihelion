/* lv2's SPU thread groups through the system call table, on the real channels and dispatcher.
 *
 * Random calls from a seed, with programs written as the lifter emits them. The checks need no
 * reference; with a third argument every answer and output also goes to that file, so that two
 * builds of the runtime can be compared byte for byte.
 *
 *     spu_groups STEPS SEED [TRANSCRIPT] */
#include "spu_context.h"
#include "spu_dma.h"
#include "../ppu/ppu_context.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

uint8_t* vm_base;
uint32_t ppu_vm_size;             /* 0: the whole 32-bit space is there */
uint32_t ppu_hle_inject_base = 0x20000000u;
uint32_t g_barrier_sync_watch;
unsigned long long ps3_ms_now(void) { return 0; }
void sys_rsx_init(void* table) { (void)table; }
uint8_t  vm_read8(uint64_t a)  { return vm_base[(uint32_t)a]; }
uint16_t vm_read16(uint64_t a) { return (uint16_t)(vm_read8(a) << 8 | vm_read8(a + 1)); }
uint32_t vm_read32(uint64_t a) { return (uint32_t)vm_read16(a) << 16 | vm_read16(a + 2); }
uint64_t vm_read64(uint64_t a) { return (uint64_t)vm_read32(a) << 32 | vm_read32(a + 4); }
void vm_write8(uint64_t a, uint8_t v)   { vm_base[(uint32_t)a] = v; }
void vm_write16(uint64_t a, uint16_t v) { vm_write8(a, (uint8_t)(v >> 8)); vm_write8(a + 1, (uint8_t)v); }
void vm_write32(uint64_t a, uint32_t v) { vm_write16(a, (uint16_t)(v >> 16)); vm_write16(a + 2, (uint16_t)v); }
void vm_write64(uint64_t a, uint64_t v) { vm_write32(a, (uint32_t)(v >> 32)); vm_write32(a + 4, (uint32_t)v); }
void lv2_init_syscalls(void);
int lv2_try_syscall(ppu_context* ctx);
void spu_begin_image(int image_id);
void spu_register_function(uint32_t addr, void (*fn)(spu_context*));
void spu_stop(spu_context* ctx);
void spu_wrch(spu_context*, uint32_t, u128);
u128 spu_rdch(spu_context*, uint32_t);

#define QUICK 0x100u
#define ECHO  0x200u
#define LEAVE 0x300u
#define EARS  0x400u
#define NONE  0x500u /* no code */
#define DONE_LS 0x3000u

static u128 word(uint32_t v) { u128 r; memset(&r, 0, sizeof r); r._u32[0] = v; return r; }
static void ls32(spu_context* c, uint32_t at, uint32_t v)
{ c->ls[at] = (uint8_t)(v >> 24); c->ls[at+1] = (uint8_t)(v >> 16); c->ls[at+2] = (uint8_t)(v >> 8); c->ls[at+3] = (uint8_t)v; }
static uint32_t rd_ls32(spu_context* c, uint32_t at)
{ return (uint32_t)c->ls[at] << 24 | c->ls[at+1] << 16 | c->ls[at+2] << 8 | c->ls[at+3]; }
static void leave(spu_context* c, uint32_t code, uint32_t status)
{
    spu_wrch(c, SPU_WrOutMbox, word(status));
    c->stop_code = code; c->status = SPU_STATUS_STOPPED_BY_STOP;
    spu_stop(c);
}
/* One more command done, seen by the PPU in local store. */
static void done(spu_context* c, uint32_t v)
{ ls32(c, DONE_LS + 4, v); __sync_synchronize(); ls32(c, DONE_LS, rd_ls32(c, DONE_LS) + 1); }

static void quick(spu_context* c)
{
    for (int i = 0; i < 4; i++) { ls32(c, 0x40 + i * 8, c->gpr[3+i]._u32[0]); ls32(c, 0x44 + i * 8, c->gpr[3+i]._u32[1]); }
    leave(c, 0x102, c->gpr[3]._u32[1]);
}
static void group_leaves(spu_context* c) { leave(c, 0x101, c->gpr[3]._u32[1] ^ 0x55); }
/* Mailbox commands: 0 ends; else (port << 24 | n) goes out as an event and the answer is kept. */
static void echo(spu_context* c)
{
    for (;;) {
        uint32_t v = spu_rdch(c, SPU_RdInMbox)._u32[0];
        if (!v) { leave(c, 0x102, rd_ls32(c, DONE_LS)); return; }
        spu_wrch(c, SPU_WrOutMbox, word(v * 3));
        spu_wrch(c, SPU_WrOutIntrMbox, word(v));
        done(c, (v >> 24) < 64 ? spu_rdch(c, SPU_RdInMbox)._u32[0] : 0xAAAA);
    }
}
static void ears(spu_context* c)
{
    for (;;) {
        uint32_t v = spu_rdch(c, SPU_RdSigNotify1)._u32[0];
        if (v & 1u << 31) { leave(c, 0x102, v & 0xFFFF); return; }
        done(c, v);
    }
}

static uint64_t rng;
static uint32_t rnd(uint32_t n) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)((rng >> 16) % n); }

static FILE* out;
static unsigned long calls, checks;
static uint64_t sc(uint32_t num, uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e, uint64_t f)
{
    static ppu_context x;
    memset(&x, 0, sizeof x);
    x.gpr[11] = num; x.gpr[3] = a; x.gpr[4] = b; x.gpr[5] = c; x.gpr[6] = d; x.gpr[7] = e; x.gpr[8] = f;
    int known = lv2_try_syscall(&x);
    uint64_t r = known ? x.gpr[3] : 0xBADull;
    calls++;
    if (out) {
        uint64_t rec[8] = { num, r, x.gpr[4], x.gpr[5], x.gpr[6], x.gpr[7], 0, 0 };
        if (num == 188) rec[2] = 0;   /* r4 is the caller's, and the C left the value in it too */
        uint64_t h = 1469598103934665603ull;
        for (uint32_t i = 0; i < 0x400; i++) h = (h ^ vm_base[0x10000 + i]) * 1099511628211ull;
        rec[6] = h;
        fwrite(rec, sizeof rec, 1, out);
    }
    return r;
}
#define OUT 0x10000u
static uint32_t rd(uint32_t a) { const uint8_t* p = vm_base + a; return (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3]; }
static void wr(uint32_t a, uint32_t v) { uint8_t* p = vm_base + a; p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16); p[2] = (uint8_t)(v >> 8); p[3] = (uint8_t)v; }
#define CHECK(x) do { checks++; if (!(x)) { printf("FAIL line %d call %lu: %s\n", __LINE__, calls, #x); if (out) fclose(out); exit(1); } } while (0)

typedef struct { uint32_t tid, prog, done, bound[64]; } thr;
typedef struct { uint32_t id, n, events; int run, never; thr t[8]; uint32_t ports[64]; } grp;
#define GROUPS 8
/* A group's images stay as they are while it lives. */
#define IMAGES(a) (0x18000u + (uint32_t)((a) - g) * 0x800u)
static grp g[GROUPS];
static uint32_t q[3 + GROUPS];   /* three for SPU events, one for each group's own */

static uint32_t peek(uint32_t tid, uint32_t at)
{   /* outside the transcript: how often it is asked depends on time */
    FILE* o = out; out = NULL;
    uint32_t keep[2] = { rd(OUT + 0x80), rd(OUT + 0x84) };
    CHECK(sc(182, tid, at, OUT + 0x80, 4, 0, 0) == 0);
    uint32_t v = rd(OUT + 0x84);
    wr(OUT + 0x80, keep[0]); wr(OUT + 0x84, keep[1]);
    out = o; calls--;
    return v;
}
static void await_done(thr* t)
{
    struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
    t->done++;
    while (peek(t->tid, DONE_LS) < t->done) {
        clock_gettime(CLOCK_MONOTONIC, &b);
        CHECK(b.tv_sec - a.tv_sec < 10);     /* a lost wake-up */
        sched_yield();
    }
    CHECK(peek(t->tid, DONE_LS) == t->done);
}
static void drain(uint32_t queue, uint32_t want)
{
    memset(vm_base + OUT + 0x100, 0, 0x100);
    CHECK(sc(131, queue, OUT + 0x100, 8, OUT + 0x20, 0, 0) == 0);
    CHECK(rd(OUT + 0x20) == want);
}

static void make_image(uint32_t at, uint32_t entry, uint32_t kind)
{   /* sys_spu_image and its segments by hand */
    wr(at, 0); wr(at + 4, entry); wr(at + 8, at + 0x20); wr(at + 12, kind ? 2 : 0);
    wr(at + 0x20, 1); wr(at + 0x24, 0x500); wr(at + 0x28, 0x40); wr(at + 0x30, 0x20000 + rnd(64) * 4); wr(at + 0x34, 0);
    wr(at + 0x38, 2); wr(at + 0x3C, 0x540); wr(at + 0x40, 0x20); wr(at + 0x48, rnd(256)); wr(at + 0x4C, 0);
}
static void make_elf(uint32_t at)
{
    memset(vm_base + at, 0, 0x200);
    memcpy(vm_base + at, "\x7F" "ELF", 4);
    wr(at + 0x18, rnd(0x40000)); wr(at + 0x1C, 0x40);
    uint32_t n = rnd(5);
    vm_base[at + 0x2B] = 0x20; vm_base[at + 0x2D] = (uint8_t)n;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t p = at + 0x40 + i * 0x20, f = rnd(0x100);
        wr(p, rnd(4) ? 1 : 4); wr(p + 4, 0x100 + rnd(0x100)); wr(p + 8, rnd(0x3F000)); wr(p + 0x10, f); wr(p + 0x14, f + (rnd(2) ? rnd(64) : 0));
    }
}

static void start_group(grp* a)
{
    CHECK(sc(173, a->id, 0, 0, 0, 0, 0) == 0);
    a->run = 1; a->never = 0;
    for (uint32_t i = 0; i < a->n; i++) a->t[i].done = 0;
}
static void end_group(grp* a, int join)
{   /* tells its threads to quit */
    int32_t worst = 0; int leaves = 0; uint32_t status = 0;
    for (uint32_t i = 0; i < a->n; i++) {
        thr* t = &a->t[i];
        if (t->prog == ECHO) CHECK(sc(190, t->tid, 0, 0, 0, 0, 0) == 0);
        if (t->prog == EARS) CHECK(sc(184, t->tid, 0, 1u << 31 | 7, 0, 0, 0) == 0);
        if (t->prog == LEAVE) leaves = 1;
    }
    a->run = 0;
    if (!join) return;
    CHECK(sc(178, a->id, OUT, OUT + 4, 0, 0, 0) == 0);
    CHECK(rd(OUT) == (leaves ? 1u : 2u));
    status = rd(OUT + 4);
    for (uint32_t i = 0; i < a->n; i++) {
        CHECK(sc(165, a->t[i].tid, OUT + 8, 0, 0, 0, 0) == 0);
        int32_t s = (int32_t)rd(OUT + 8);
        if (s < worst) worst = s;
        if (a->t[i].prog == EARS) CHECK((s & 7) == 7);
        if (a->t[i].prog == ECHO) CHECK((uint32_t)s == a->t[i].done);
    }
    if (!leaves) CHECK((int32_t)status == worst);
    if (a->events) {
        drain(a->events, 1);
        CHECK(rd(OUT + 0x104) == a->id);
    }
}

int main(int argc, char** argv)
{
    if (argc < 3) return 2;
    const unsigned long steps = strtoul(argv[1], 0, 0);
    rng = strtoull(argv[2], 0, 0) * 0x9E3779B97F4A7C15ull | 1;
    if (argc > 3) out = fopen(argv[3], "wb");
    setenv("SPU_CH_BLOCK", "1", 1);
    unsetenv("PS3_OPEN_PSID");
    vm_base = (uint8_t*)mmap(NULL, 1ull << 32, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    CHECK(vm_base != MAP_FAILED);
    if (!freopen("/dev/null", "w", stderr)) return 2;
    lv2_init_syscalls();
    spu_begin_image(3);
    spu_register_function(QUICK, quick); spu_register_function(ECHO, echo);
    spu_register_function(LEAVE, group_leaves); spu_register_function(EARS, ears);
    spu_begin_image(0);
    for (int i = 0; i < 0x400; i++) vm_base[0x20000 + i] = (uint8_t)rnd(256);
    for (int i = 0; i < 3 + GROUPS; i++) {
        wr(OUT + 0x40, 0); wr(OUT + 0x44, 1);
        CHECK(sc(128, OUT, OUT + 0x40, 0, 64, 0, 0) == 0);
        q[i] = rd(OUT);
    }

    for (unsigned long step = 0; step < steps; step++) {
        grp* a = &g[rnd(GROUPS)];
        thr* t = a->id && a->n ? &a->t[rnd(a->n)] : NULL;
        if (!a->id) {
            wr(0x11000, rnd(3) ? 5 : 0); wr(0x11004, 0x11010); wr(0x11008, 0);
            memcpy(vm_base + 0x11010, "test", 5);
            a->n = 1 + rnd(5);
            CHECK(sc(170, OUT, a->n, 100 + rnd(100), rnd(4) ? 0x11000 : 0, 0, 0) == 0);
            uint32_t id = rd(OUT);
            uint32_t n = a->n; memset(a, 0, sizeof *a); a->id = id; a->n = n; a->never = 1;
            for (uint32_t i = 0; i < n; i++) {
                static const uint32_t progs[] = { QUICK, ECHO, ECHO, EARS, NONE };
                uint32_t p = progs[rnd(5)];
                if (n == 1 && !rnd(4)) p = LEAVE;
                make_image(IMAGES(a) + i * 0x100, p, rnd(2));
                for (int w = 0; w < 8; w++) wr(0x13000 + i * 0x20 + w * 4, rnd(8) ? rnd(1u << 20) : 0u - rnd(100));
                CHECK(sc(172, OUT, id, i, IMAGES(a) + i * 0x100, 0, rnd(8) ? 0x13000 + i * 0x20 : 0) == 0);
                a->t[i].tid = rd(OUT); a->t[i].prog = p;
            }
            continue;
        }
        switch (rnd(30)) {
        case 0: case 1: case 2:
            if (!a->run) start_group(a);
            else if (!rnd(200)) for (uint32_t i = 0; i < a->n; i++)
                if (a->t[i].prog == ECHO) { CHECK((uint32_t)sc(173, a->id, 0, 0, 0, 0, 0) == 0x8001000Fu); break; }
            break;
        case 3: if (a->run) end_group(a, 1); break;
        case 4:
            if (!a->run && !rnd(4)) { CHECK(sc(171, a->id, 0, 0, 0, 0, 0) == 0); a->id = 0; }
            else if (a->run && !rnd(4)) {     /* quit words, and no join */
                uint32_t ev = a->events;
                if (ev) break;
                end_group(a, 0); CHECK(sc(171, a->id, 0, 0, 0, 0, 0) == 0); a->id = 0;
            }
            break;
        case 5: case 6: case 7: case 8: case 9: case 10: case 11: case 12:
            if (a->run && t->prog == ECHO) {
                uint32_t port = rnd(7) * 9, to = t->bound[port] ? t->bound[port] : a->ports[port];
                if (!to) break;
                uint32_t v = (port + (rnd(4) ? 0 : 64)) << 24 | (1 + rnd(0xFFFF));
                CHECK(sc(190, t->tid, v, 0, 0, 0, 0) == 0);
                await_done(t);
                CHECK(peek(t->tid, DONE_LS + 4) == ((v >> 24) < 64 ? 0u : 0xAAAAu));
                drain(to, 1);
                CHECK(rd(OUT + 0x10C) == t->tid && rd(OUT + 0x110) == port && rd(OUT + 0x114) == (v & 0xFFFFFF) && rd(OUT + 0x11C) == v * 3);
            } else if (a->run && t->prog == EARS) {
                uint32_t v = 1 + rnd(0xFFFF);
                CHECK(sc(184, t->tid, 0, v, 0, 0, 0) == 0);
                await_done(t);
                CHECK(peek(t->tid, DONE_LS + 4) == v);
            }
            break;
        case 13: case 14: {
            uint32_t port = rnd(7) * 9, to = q[rnd(3)];
            CHECK(sc(191, t->tid, to, 1, port, 0, 0) == 0);
            t->bound[port] = to; break; }
        case 15: {
            uint64_t mask = (uint64_t)rnd(~0u) << 32 | rnd(~0u); if (rnd(2)) mask = 1ull << rnd(7) * 9; if (!rnd(8)) mask = 0;
            uint32_t to = q[rnd(3)], id = rnd(20) ? a->id : 0xDEAD, pick = 64;
            for (uint32_t p = 0; p < 64; p++) if (mask >> p & 1 && !a->ports[p]) { pick = p; break; }
            uint32_t r = (uint32_t)sc(251, id, to, mask, rnd(20) ? OUT + 0x10 : 0, 0, 0);
            if (r == 0) { CHECK(pick < 64 && vm_base[OUT + 0x10] == pick); a->ports[pick] = to; }
            break; }
        case 16: if (!a->run) { CHECK(sc(185, a->id, q[3 + (a - g)], 1, 0, 0, 0) == 0); a->events = q[3 + (a - g)]; } break;
        case 17: if (!a->run) { CHECK(sc(186, a->id, 1, 0, 0, 0, 0) == 0); a->events = 0; } break;
        case 18: case 19: case 20: {          /* local store away from what the programs use */
            static const uint32_t sizes[] = { 1, 2, 4, 8, 3, 0 };
            uint32_t s = sizes[rnd(6)], at = rnd(50) ? 0x4000 + rnd(0x3C000) : 0x3FFF8 + rnd(16);
            sc(181, rnd(20) ? t->tid : 0xDEAD, at, (uint64_t)rnd(~0u) << 32 | rnd(~0u), s, 0, 0);
            sc(182, rnd(20) ? t->tid : 0xDEAD, at, OUT + 0x30, s ? s : 1, 0, 0);
            break; }
        case 21: if (!a->run && !a->never) for (uint32_t at = 0x40; at < 0x60; at += 4)
                     sc(182, t->tid, at, OUT + 0x30, 4, 0, 0);
                 break;
        case 22: if (!a->run && !a->never && t->prog != NONE) for (uint32_t at = 0x500; at < 0x560; at += 8)
                     sc(182, t->tid, at, OUT + 0x30, 8, 0, 0);
                 break;
        case 23: sc(165, rnd(8) && !a->run ? t->tid : 0xDEAD, OUT + 0x38, 0, 0, 0, 0); break;
        case 24:
            for (int w = 0; w < 8; w++) wr(0x14000 + w * 4, rnd(1u << 24));
            if (!a->run) sc(166, t->tid, rnd(4) ? 0x14000 : 0, 0, 0, 0, 0);
            for (int w = 0; w < 8; w++) wr(0x14000 + w * 4, 0xEEEEEEEE);   /* the call took a copy */
            break;
        case 25: sc(187, rnd(8) ? t->tid : 0xDEAD, rnd(5), 0, 0, 0, 0); break;
        case 26: sc(188, rnd(8) ? t->tid : 0xDEAD, rnd(8) ? OUT + 0x50 : 0, 0, 0, 0, 0); break;
        case 27: {
            make_elf(0x15000); if (!rnd(6)) vm_base[0x15001] = 'x';
            sc(157, rnd(20) ? OUT + 0x60 : 0, rnd(20) ? 0x15000 : 0, rnd(2), 0, 0, 0);
            uint32_t segs = rd(OUT + 0x68), n = rd(OUT + 0x6C);
            memset(vm_base + OUT + 0x200, 0, 0x200);
            if (segs && n <= 16) memcpy(vm_base + OUT + 0x200, vm_base + segs, n * 0x18);
            sc(158, OUT + 0x60, 0, 0, 0, 0, 0);
            break; }
        case 28:
            sc(173, 0xDEAD, 0, 0, 0, 0, 0); sc(171, 0xDEAD, 0, 0, 0, 0, 0); sc(178, 0xDEAD, OUT, OUT + 4, 0, 0, 0);
            CHECK(sc(178, 0xDEAD, 0, 0, 0, 0, 0) == 0);
            sc(172, OUT, 0xDEAD, 0, 0, 0, 0); sc(190, 0xDEAD, 1, 0, 0, 0, 0); sc(184, 0xDEAD, rnd(3), 0, 0, 0, 0);
            sc(185, 0xDEAD, q[0], 1, 0, 0, 0); sc(191, 0xDEAD, q[0], 1, 1, 0, 0);
            sc(174 + rnd(3), a->id, 0, 0, 0, 0, 0); sc(193 + rnd(2), t->tid, 0, 0, 0, 0, 0);
            break;
        case 29:
            sc(1, 0, 0, 0, 0, 0, 0); sc(169, 6, 1, 0, 0, 0, 0); sc(402, 0, 0, 0, rnd(2) ? OUT + 0x70 : 0, 0, 0);
            sc(872, OUT + 0x74, 0, 0, 0, 0, 0); sc(600 + rnd(3), 0, 0, 0, 0, 0, 0);
            break;
        }
    }
    for (int i = 0; i < GROUPS; i++) if (g[i].id) {
        if (g[i].run) end_group(&g[i], 1);
        CHECK(sc(171, g[i].id, 0, 0, 0, 0, 0) == 0);
    }
    if (out) fclose(out);
    printf("spu_groups: %lu calls, %lu checks passed\n", calls, checks);
    return 0;
}
