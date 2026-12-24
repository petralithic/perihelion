/* Shader keys: a first play's pipelines compiled before they are drawn, from a list that
 * names the game's shader programs without holding them. perihelion-runtime's
 * rsx::shader_keys (Rust) scans the memory the RSX reads for the listed programs and drives
 * the compile; the Vulkan backend supplies everything that touches the GPU (rsx_skeys_ops).
 * GPL-3.0-or-later. */
#ifndef PS3RECOMP_RSX_SHADER_KEYS_H
#define PS3RECOMP_RSX_SHADER_KEYS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RSX_SKEYS_OPS_VERSION 1u

typedef struct rsx_skeys_ops {
    uint32_t version;              /* RSX_SKEYS_OPS_VERSION */
    uint32_t inputs_bytes;         /* sizeof(rsx_prog_inputs) */
    uint32_t vdesc_bytes;          /* sizeof(vk_vdesc) */
    uint8_t* guest_base;
    /* The guest ranges the RSX reads, (ea, bytes) pairs; returns the count. */
    uint32_t (*regions)(uint32_t* pairs, uint32_t max);
    /* A pair's shader text at this run's settings, translated into the SPIR-V cache: the
     * SPIR-V hashes and word counts (vertex, fragment) and a shader module of each. 0 ok. */
    int (*translate)(const uint8_t* inputs, const uint8_t* vp, const uint8_t* fp,
                     uint64_t hash[2], uint32_t words[2], uint64_t modules[2]);
    /* A listed variant with its programs replaced, into out: its key, or 0 when it is not to
     * be built here (invalid, or the start's pre-warm keeps it). */
    uint64_t (*variant)(const uint8_t* vdesc, const uint64_t hash[2], const uint32_t words[2], uint8_t* out);
    /* The pipeline of variant's output with the modules, or 0. */
    uint64_t (*build)(const uint8_t* vdesc, const uint64_t modules[2]);
    void (*destroy_pipeline)(uint64_t pipe);
    void (*destroy_modules)(const uint64_t modules[2]);
    /* Nonzero while a draw waits for a pipeline: the workers hold off. */
    int (*busy)(void);
} rsx_skeys_ops;

/* The game's key list (as `shader-keys build` writes it), before the renderer starts. Copied. 0 ok. */
int  rsx_skeys_register(const uint8_t* data, size_t len);
void rsx_skeys_start(const rsx_skeys_ops* ops);
void rsx_skeys_stop(void);
/* A pipeline was made from programs not translated before: new programs may be in memory. */
void rsx_skeys_kick(void);
/* A draw's first need of the variant with this key: 0 not kept (build it), 1 *pipe is the
 * pipeline (now the caller's), 2 being built (ask again). */
int  rsx_skeys_take(uint64_t key, uint64_t* pipe);

/* The shader text generator's lock: the decompilers keep their modes in globals. */
void rsx_gen_lock(void);
void rsx_gen_unlock(void);

#ifdef __cplusplus
}
#endif
#endif
