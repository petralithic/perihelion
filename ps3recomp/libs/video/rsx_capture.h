/*
 * GPU frame capture and replay: the C side.
 *
 * Perihelion's crates/runtime (src/rsx/capture.rs) records a run of frames
 * from a game (RSX_CAPTURE=<dir>): every input of every FIFO drain the walker
 * runs -- the guest memory the RSX can read, as changes, and the walker's own
 * state -- and every present. crates/gpu-replay feeds such a capture through
 * the same walker, draw engine and Vulkan backend with no game. All of it is
 * Rust; this is what the Vulkan backend reads of it.
 */
#ifndef PS3RECOMP_RSX_CAPTURE_H
#define PS3RECOMP_RSX_CAPTURE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* One variable of the walker's state, recorded as bytes. */
typedef struct rsx_cap_var {
    const char* name;
    void*       ptr;
    uint32_t    bytes;
} rsx_cap_var;

#define RSX_CAP_OPS_VERSION 1u

typedef struct rsx_cap_ops {
    uint32_t version;                /* RSX_CAP_OPS_VERSION */
    uint32_t n_vars;
    const rsx_cap_var* vars;         /* the walker's state */
    uint8_t* (*guest_base)(void);    /* vm_base */
    /* The guest ranges the RSX can read now, as (ea, bytes) pairs: local
     * memory, every IO mapping, the label/control window and the context.
     * Returns how many pairs (at most max). */
    uint32_t (*regions)(uint32_t* pairs, uint32_t max);
    /* 1 when a drain would do work: put != get, or the walker is not at put. */
    int (*pending)(void);
    unsigned long long (*now_ms)(void);       /* ps3_ms_now */
    unsigned long long* replay_ms;            /* g_gcm_replay_ms */
    /* Drop everything the draw engine caches (targets, textures, geometry; the
     * pipelines stay), with the backend thread drained before and after, and
     * load the dispatcher state `dispatch` (bytes from engine_dispatch) or keep
     * the current one (NULL). */
    void (*engine_reset)(const void* dispatch, uint32_t bytes);
    const void* (*engine_dispatch)(uint32_t* bytes);
    void (*display_buffers_to_engine)(void);  /* cellGcm_replay_display_buffers_to_engine */
    void (*backend_sync)(void);               /* every queued backend command done */
} rsx_cap_ops;

/* CapVar and CapOps in rsx/capture.rs, which asserts the same. */
#ifndef __cplusplus
_Static_assert(sizeof(rsx_cap_var) == 24 && offsetof(rsx_cap_var, bytes) == 16, "CapVar");
_Static_assert(sizeof(rsx_cap_ops) == 88 && offsetof(rsx_cap_ops, vars) == 8 &&
               offsetof(rsx_cap_ops, now_ms) == 40 && offsetof(rsx_cap_ops, engine_reset) == 56 &&
               offsetof(rsx_cap_ops, backend_sync) == 80, "CapOps");
#endif

/* Rust (perihelion-runtime rsx/gcm/capture.rs). */
const rsx_cap_ops* cellGcm_capture_ops(void);

/* Rust (perihelion-runtime rsx::capture). */
int  rsx_capture_enabled(const rsx_cap_ops* ops);   /* 1 when RSX_CAPTURE is set */
void rsx_capture_drain(void);                        /* a drain is about to run */
void rsx_capture_present(void);                      /* a present just finished (walker thread) */
/* The Vulkan backend's present: 1 when this frame's output is wanted
 * (rsx_frame_output), which then reads it back. */
int  rsx_frame_output_wanted(void);
void rsx_frame_output(const uint8_t* rgba, uint32_t w, uint32_t h, uint32_t pitch);

#ifdef __cplusplus
}
#endif
#endif
