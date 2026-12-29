/*
 * ps3recomp - RSX guest vertex fetch, one attribute of one vertex at a time
 * (Rust: crates/runtime/src/rsx/vertex_fetch/state.rs), for the Vulkan
 * backend's vtable path, and the guest memory that path reads.
 */
#ifndef PS3RECOMP_RSX_VERTEX_FETCH_H
#define PS3RECOMP_RSX_VERTEX_FETCH_H

#include "rsx_commands.h"

#ifdef __cplusplus
extern "C" {
#endif

extern u8* vm_base;

/* The guest address of an RSX offset. `local` 0 is IO-mapped main memory, 1 is
 * VRAM: the two number spaces overlap, so a caller that knows which must say. */
u32 cellGcmResolveLocated(int local, u32 offset);

/* Attribute `idx` (0..15) of vertex `vi`: the constant register when the array
 * is disabled, (0, 0, 0, 1) for components an enabled array lacks. */
void rsx_fetch_attrib(const rsx_state* st, int idx, u32 vi, float out[4]);

#ifdef __cplusplus
}
#endif
#endif /* PS3RECOMP_RSX_VERTEX_FETCH_H */
