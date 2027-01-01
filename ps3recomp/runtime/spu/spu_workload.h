/* spu_workload.h -- registration of a title's lifted SPU programs, for the code that
 * `ps3-tools build-spu-workloads` generates. The registry is crates/runtime spu/images.rs.
 */
#ifndef SPU_WORKLOAD_H
#define SPU_WORKLOAD_H

#include "spu_context.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*spu_lifted_entry_fn)(spu_context*);

/* Registers a lifted program under the fingerprint of its bytes, in place of one with the same
 * fingerprint. `image_id` is the value its functions were registered with (spu_begin_image). */
void spu_workload_register_img(uint64_t fingerprint, spu_lifted_entry_fn fn,
                               int image_id, const char* name);

#ifdef __cplusplus
}
#endif

#endif /* SPU_WORKLOAD_H */
