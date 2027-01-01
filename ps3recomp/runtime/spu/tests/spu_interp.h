/* The SPU interpreter, crates/runtime/src/spu/interp, for the tests. */
#ifndef SPU_INTERP_H
#define SPU_INTERP_H

#include "../spu_context.h"

typedef void (*spu_lifted_fn)(spu_context*);

/* What a branch to lsa runs, or NULL. */
spu_lifted_fn spu_lifted_lookup(const spu_context* ctx, uint32_t lsa);

/* Interprets from start_lsa to the first jump to lifted code or a stop. Returns the stop code, or
 * the address it handed back at. */
uint32_t spu_interp_run(spu_context* ctx, uint32_t start_lsa);
/* The same, and hands back at stop_lsa (0: nowhere). */
uint32_t spu_interp_run_until(spu_context* ctx, uint32_t start_lsa, uint32_t stop_lsa);
/* One instruction. 1 if the program stopped. */
int spu_interp_step(spu_context* ctx);

#endif
