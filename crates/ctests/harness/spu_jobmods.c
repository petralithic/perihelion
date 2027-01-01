/* WWS job modules lifted by ps3-tools lift-jobmods, on the real SPU runtime: which module's lifted
 * code runs after each load into the job code buffer. tests/spu.rs generates the modules, their
 * lift and jobmods_register.c, whose constructor has registered them by the time main runs. */
#include "spu_context.h"
#include "spu_interp.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint8_t* vm_base;

typedef void (*lifted)(spu_context*);
lifted spu_lookup(uint32_t addr, int image_id);
void spu_overlay_note_get(spu_context*, uint32_t ea, const uint8_t* ls, uint32_t size);

/* Each module's bytes, the two addresses holding A, B's address, and where A's code ends. */
extern const uint8_t mod_a[], mod_b[];
extern const uint32_t mod_a_len, mod_b_len, a_ea, a2_ea, b_ea, a_end;

static int failed;
static void check(int ok, const char* what)
{
    if (!ok) { printf("FAIL: %s\n", what); failed = 1; }
}

/* A GET of `size` bytes from `ea` to `lsa`, after its copy. */
static void get(spu_context* c, uint32_t ea, uint32_t lsa, const uint8_t* from, uint32_t size)
{
    memcpy(c->ls + lsa, from, size);
    spu_overlay_note_get(c, ea, c->ls + lsa, size);
}

int main(void)
{
    static const uint8_t data[0x20] = {0x5A};
    spu_context* c = calloc(1, sizeof *c);
    if (!c) return 2;
    spu_context_init(c, 0);
    c->image_id = 1; /* the job manager: image 0 would match every image */
    const lifted a = spu_lookup(0x4034, 200), b = spu_lookup(0x4034, 201);
    check(a && b && a != b, "both entries are registered");
    check(!spu_lifted_lookup(c, 0x4034), "nothing is resident before a load");

    /* A module larger than one transfer arrives in pieces. */
    get(c, a_ea, 0x4000, mod_a, 0x40);
    get(c, a_ea + 0x40, 0x4040, mod_a + 0x40, mod_a_len - 0x40);
    check(spu_lifted_lookup(c, 0x4034) == a, "A's load runs A");
    c->gpr[3]._u32[0] = 41;
    spu_lifted_lookup(c, 0x4040)(c);
    check(c->gpr[3]._u32[0] == 42, "A's function adds one");

    get(c, 0x00900000u, a_end, data, sizeof data);
    check(spu_lifted_lookup(c, 0x4034) == a, "the job's own data above the code keeps A");
    get(c, b_ea, 0x4000, mod_b, mod_b_len);
    check(spu_lifted_lookup(c, 0x4034) == b, "B's load replaces A");
    check(spu_lifted_lookup(c, 0x4050) == spu_lookup(0x4050, 201) && spu_lookup(0x4050, 201),
          "B's hand-made return is lifted");
    get(c, 0x00900000u, 0x4040, data, 0x10);
    check(!spu_lifted_lookup(c, 0x4034), "other bytes over B's code end it");
    get(c, a2_ea, 0x4000, mod_a, mod_a_len);
    check(spu_lifted_lookup(c, 0x4034) == a, "A's copy at another address runs A");
    get(c, a_ea, 0x4000, mod_b, mod_b_len);
    check(!spu_lifted_lookup(c, 0x4034), "wrong bytes at A's address stay interpreted");
    free(c);
    return failed;
}
