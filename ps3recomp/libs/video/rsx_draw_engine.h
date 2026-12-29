/*
 * ps3recomp - platform-neutral RSX draw engine over the register file
 *
 * The vtable backends in rsx_commands.c are driven by rsx_state, a curated
 * dirty-flag struct that models no primitive restart, no vertex textures and
 * no two-sided stencil, and whose setters fire only at SET_BEGIN_END. The
 * register-file dispatcher (crates/runtime/src/rsx/dispatch) has all of it,
 * behind the rsx_dispatch_sink interface. This engine implements
 * that sink and drives a backend through the record-oriented interface below,
 * so a title's frame reaches the host API the way the hardware issued it.
 *
 * The engine logic is carried across from libs/video/rsx_live_draw.c, the
 * NV4097 -> D3D12 engine a title has actually shipped on. That file was
 * deleted on 2026-12-21 (nothing selected it); Git history has it for the
 * comments that name it. The mathematics is already shared and already portable -- rsx_vertex_compact.c,
 * rsx_restart_cuts.h, rsx_texture_layout.c, the two decompilers.
 *
 * The split between engine and backend is semantic, at the granularity the
 * engine thinks in, not a 1:1 wrapper over one host API's calls: resources by
 * what they are for, pipelines from the two HLSL strings plus render state
 * plus the vertex layout, and per-draw binding of what a draw names. Resource
 * state tracking, descriptor lifetime and command encoding belong entirely to
 * the backend, which is why nothing here mentions a barrier.
 *
 * Handles are small integers owned by the backend; 0 always means "none".
 */
#ifndef PS3RECOMP_RSX_DRAW_ENGINE_H
#define PS3RECOMP_RSX_DRAW_ENGINE_H

#include "rsx_dispatch.h"
#include "rsx_primitives.h"
#include "rsx_texture_layout.h"
#include "rsx_tiling.h"
#include "rsx_vertex_compact.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- what the engine hands a backend ------------------------------------ */

/* Surface and texture formats the engine asks for. The texture side is
 * rsx_texfmt's classification, which rsx_texture_decode already produces host
 * rows for, so a backend maps one enum rather than two. */
typedef enum {
    RSX_BE_FMT_NONE = 0,
    RSX_BE_FMT_R8,
    RSX_BE_FMT_R8G8,
    RSX_BE_FMT_R8G8B8A8,      /* decoded colour: always R,G,B,A byte order */
    RSX_BE_FMT_BC1,
    RSX_BE_FMT_BC2,
    RSX_BE_FMT_BC3,
    RSX_BE_FMT_R16,
    RSX_BE_FMT_R16G16,
    RSX_BE_FMT_R16G16F,
    RSX_BE_FMT_R16G16B16A16F, /* SET_SURFACE_FORMAT 0xB, the HDR target    */
    RSX_BE_FMT_R32F,
    RSX_BE_FMT_R32G32B32A32F,
    /* Only replacement images (rsx_draw_engine_set_texture_replace2) use these;
     * a backend without one fails texture_create for it. */
    RSX_BE_FMT_BC5,           /* two channels (R, G)                       */
    RSX_BE_FMT_BC7,
    RSX_BE_FMT_ASTC_4X4,
    RSX_BE_FMT_BC4            /* one channel (R; G and B read 0, A 1)       */
} rsx_be_format;

/* One texture unit's sampler, decoded out of SET_TEXTURE_FILTER,
 * SET_TEXTURE_ADDRESS and SET_TEXTURE_CONTROL0 the way rsx_live_draw.c's
 * decode_sampler (1464-1487) reads them. The wrap fields stay as the guest's
 * own 1..8 codes because that is what both backends already translate. */
typedef struct rsx_be_sampler_desc {
    u8  min_linear, mag_linear, mip_linear, mip_present;
    u8  wrap_s, wrap_t, wrap_r;
    u8  pad;
    float min_lod, max_lod;
    u32 border;          /* SET_TEXTURE_BORDER_COLOR, A8R8G8B8 */
} rsx_be_sampler_desc;

/* The NV4097 render state a pipeline is built from: rsx_live_draw.c's
 * render_state_t (1312-1327) with the D3D12 enums left undecoded, since the
 * guest values are the portable form and each backend has its own table.
 * The stencil REFERENCE is deliberately absent -- it is set on the encoder,
 * not baked into the pipeline, and so is not part of the pipeline key. */
typedef struct rsx_be_render_state {
    u32 alpha_test_enable, alpha_func, alpha_ref_raw, alpha_ref_format;
    u32 blend_enable, sf_rgb, df_rgb, sf_a, df_a, eq_rgb, eq_a;
    u32 depth_test, depth_write, depth_func;
    u32 cull_enable, cull_face, front_face;
    u32 color_mask;
    /* Targets 1..3 of an MRT set: COLOR_MASK_MRT (0x0370), one nibble per
     * target at [4i..4i+3] = A,R,G,B, and BLEND_ENABLE_MRT (0x036C), bit i.
     * Target 0 keeps color_mask/blend_enable. Both reset to 0 (RPCS3). */
    u32 color_mask_mrt, blend_mrt;
    u32 rt_fp16;                    /* the target is an FP16 HDR surface */
    u32 stencil_enable, stencil_two_sided;
    u32 depth_bounds_test;          /* SET_DEPTH_BOUNDS_TEST_ENABLE */
    /* 1: clamp the depth to [0, 1] instead of clipping at the near and far
     * planes (SET_ZMIN_MAX_CONTROL 0x1D78: clamp set, or near/far clipping
     * off). A backend without depth clamping draws it clipped. */
    u32 depth_clamp;
    u32 s_func, s_func_mask, s_write_mask, s_fail, s_zfail, s_zpass;
    u32 bs_func, bs_fail, bs_zfail, bs_zpass;
    /* Polygon offset (NV4097 0x0A68 fill enable, 0x0A78 slope factor, 0x0A7C
     * units): only the enable is pipeline identity; the two values reach the
     * backend per draw through set_depth_bias. */
    u32 poly_offset_fill;
    float poly_scale, poly_bias;
} rsx_be_render_state;

/* submit_and_wait reasons, for a backend that wants to log or count them. */
#define RSX_BE_FLUSH_VERTEX_RING     0
#define RSX_BE_FLUSH_GUEST_REFERENCE 1
#define RSX_BE_FLUSH_SHUTDOWN        2

/* clear_depth_stencil flags */
#define RSX_BE_CLEAR_DEPTH   0x1u
#define RSX_BE_CLEAR_STENCIL 0x2u

#define RSX_BE_MAX_TEXTURES        RSX_DSP_NUM_TEXTURES
#define RSX_BE_MAX_VERTEX_TEXTURES RSX_DSP_NUM_VERTEX_TEXTURES
/* Colour targets a draw can name: A alone, or an MRT set of A, B, C and D. */
#define RSX_BE_MAX_COLOR_TARGETS   4

/* How many distinct guest textures the engine keeps before it evicts the
 * least recently used one. Public so the eviction test can be exact about
 * where the boundary is rather than assuming a number. Desktop doubles
 * Android's cap so levels with >14k small textures do not thrash the cache
 * well below the byte budget. */
#ifdef __ANDROID__
#define RSX_DRAW_ENGINE_TEXTURE_CACHE 16384
#else
#define RSX_DRAW_ENGINE_TEXTURE_CACHE 32768
#endif

/* ---- the backend interface ---------------------------------------------- */

typedef struct rsx_draw_backend {
    void* user;

    /* Lifecycle and submission. submit_and_wait is fully synchronous: the
     * engine recycles its staging the moment it returns, which is the same
     * contract as rsx_live_draw.c's ld_flush (1659-1736). */
    int  (*init)(void* user, u32 width, u32 height);
    void (*shutdown)(void* user);
    void (*submit_and_wait)(void* user, u32 reason);

    /* Textures. `remap` is the raw TEXTURE_CONTROL1 crossbar and `rsx_fmt`
     * the SET_TEXTURE_FORMAT byte it is decoded against, because the crossbar
     * is a property of the view rather than of the pixels. Levels arrive one
     * upload each, already decoded to host rows by rsx_texture_decode. */
    u32  (*texture_create)(void* user, rsx_be_format fmt, u32 w, u32 h,
                           u32 mips, u32 faces, u32 remap, u32 rsx_fmt);
    void (*texture_upload)(void* user, u32 texture, u32 face, u32 mip,
                           u32 w, u32 h, const void* src, u32 row_bytes,
                           u32 rows);
    void (*texture_release)(void* user, u32 texture);

    /* Colour targets. `seed` is the guest's own bytes for the surface,
     * decoded to R,G,B,A rows, or NULL when they could not be resolved: a
     * title CPU-initialises its render targets and then samples them before
     * anything draws into them, which is why the D3D12 backend's off_rt_get
     * seeds a new target the same way. */
    u32  (*color_target_create)(void* user, rsx_be_format fmt, u32 w, u32 h,
                                const void* seed, u32 seed_row_bytes);
    void (*color_target_release)(void* user, u32 surface);
    /* Optional. Write R,G,B,A rows into a rectangle of a colour target: pixels
     * the guest put there outside any draw, with a 2D transfer. NULL when the
     * backend cannot, and the engine then leaves the target as it is. */
    void (*color_target_write)(void* user, u32 surface, u32 x, u32 y, u32 w,
                               u32 h, const void* rows, u32 row_bytes);
    /* A texture handle for a colour target a texture unit names, wearing that
     * unit's TEXTURE_CONTROL1 crossbar. An uploaded texture bakes the crossbar
     * in when it is decoded, so only a surface bind needs this; 0 means the
     * backend has no view and the engine binds the target itself. */
    u32  (*surface_view)(void* user, u32 surface, u32 remap, u32 rsx_format);

    /* One depth target per guest zeta address. */
    u32  (*depth_target_create)(void* user, u32 w, u32 h);
    void (*depth_target_release)(void* user, u32 depth);
    /* Resolve a depth target into a sampleable texture and return it; 0 when
     * the backend cannot. The engine only asks after a depth-writing draw. */
    u32  (*depth_snapshot)(void* user, u32 depth, u32 w, u32 h);
    /* Copy a colour target into a sampleable texture and return it; 0 when
     * the backend cannot. For a draw that samples the target it writes. */
    u32  (*color_snapshot)(void* user, u32 color, u32 w, u32 h);
    /* Scaled point-sampled copy between two targets of the same kind (colour
     * to colour of one format, or depth to depth), recorded in stream order:
     * the RSX's NV3089 scaled-image blit when both ends live on the GPU.
     * Returns 0 when the backend cannot. */
    int  (*blit)(void* user, u32 src, u32 sx, u32 sy, u32 sw, u32 sh,
                 u32 dst, u32 dx, u32 dy, u32 dw, u32 dh);

    /* Pipelines, from the decompilers' HLSL plus the state that selects a
     * variant. This is the one call that hides D3DCompile against glslang
     * plus spirv-cross plus -newLibraryWithSource:, and the input layout with
     * it. 0 means the pair could not be built; the engine caches that.
     *
     * `rt_count` is how many colour attachments the pass will have, and every
     * one of them takes target A's blend and colour mask: a zero-initialised
     * secondary attachment writes nothing at all, which would leave a
     * deferred pass with only its first G-buffer plane. It is part of the
     * engine's pipeline key, because a host API matches a pipeline's
     * attachments against the pass it is encoded in. */
    u32  (*pipeline_create)(void* user, const char* vs_hlsl, const char* ps_hlsl,
                            const rsx_be_render_state* rs,
                            const rsx_vertex_layout_plan* layout,
                            u32 vertex_stride, rsx_be_format rt_fmt,
                            u32 rt_count);
    void (*pipeline_release)(void* user, u32 pipeline);

    /* Per-draw binding. The backend owns every ring the D3D12 engine used to
     * own itself, so the engine hands over CPU-side arrays and never mentions
     * a descriptor. */
    /* The colour targets this draw writes, and the depth attachment under
     * them. `count` is 1 for an ordinary draw and up to
     * RSX_BE_MAX_COLOR_TARGETS for an MRT set, whose members are all target
     * A's size and format -- the rule both render paths bind by, and the one
     * a host API enforces on a pass's attachments. */
    void (*bind_targets)(void* user, const u32* surfaces, u32 count, u32 depth);
    void (*bind_pipeline)(void* user, u32 pipeline);
    void (*bind_vs_constants)(void* user, const void* data, u32 bytes);
    void (*bind_ps_constants)(void* user, const void* data, u32 bytes);
    void (*bind_textures)(void* user, const u32* textures,
                          const rsx_be_sampler_desc* samplers, u32 mask);
    void (*bind_vertex_textures)(void* user, const u32* textures,
                                 const rsx_be_sampler_desc* samplers, u32 mask);
    void (*set_viewport)(void* user, float x, float y, float w, float h);
    void (*set_scissor)(void* user, u32 x, u32 y, u32 w, u32 h);
    void (*set_stencil_ref)(void* user, u32 ref);
    /* Optional: the depth bounds for the next draw, called before every
     * draw like the stencil reference. The test itself is pipeline state
     * (rsx_be_render_state.depth_bounds_test); a backend that leaves this
     * NULL draws as if the test were off. */
    void (*set_depth_bounds)(void* user, float min, float max);
    /* One draw. `indices` is NULL for a non-indexed one. Everything the
     * hardware has and the host does not -- quads, quad strips, fans,
     * polygons -- has already been expanded into a triangle list by the time
     * it gets here, so the topology is only ever one a host API has. */
    void (*draw)(void* user, rsx_topology topology, const void* vertices,
                 u32 vertex_count, u32 stride, const u32* indices,
                 u32 index_count);

    /* Clears, which are ordered against draws rather than folded into a pass:
     * a title draws the world, clears depth, and draws the weapon over it. */
    void (*clear_color)(void* user, u32 surface, const float rgba[4]);
    void (*clear_depth_stencil)(void* user, u32 depth, u32 flags,
                                float depth_value, u8 stencil);

    /* Present the named surface, and read a rectangle of one back. The rows
     * come back in the format the target was created with, so R,G,B,A for an
     * ordinary colour surface. */
    void (*present)(void* user, u32 surface);
    /* 0 = `out` holds the pixels; nonzero = nothing was written (no such
     * target, region out of range, no memory, device lost) -- callers that
     * copy `out` into guest memory must not. */
    int (*readback)(void* user, u32 surface, u32 x, u32 y, u32 w, u32 h,
                    void* out, u32 out_pitch);

    /* Optional: depth_snapshot into a tex_w x tex_h texture, the w x h
     * rendered area at its origin and the rest at the far plane -- a depth
     * buffer read back at another size than the pass drew it: a swizzled
     * 512x256 shadow map is the top half of the 512x512 texture over it. */
    u32  (*depth_snapshot_sized)(void* user, u32 depth, u32 w, u32 h, u32 tex_w, u32 tex_h);
    /* Optional: nonzero when a snapshot of a whole depth target at its own size
     * costs no copy (the backend reads the depth in place). The engine then
     * takes a snapshot of the drawn area as the whole target and scales its
     * readers' coordinates to that area. Fixed once init has returned. */
    int  (*depth_reads_whole)(void* user);

    /* Optional: geometry the engine has cached, kept on the GPU side so a
     * draw of it copies nothing. geom_upload returns a handle (0 = no room:
     * draw as before); geom_release frees it once the GPU is done with it;
     * draw_cached draws it like draw() with the bound state. */
    u32  (*geom_upload)(void* user, const void* vertices, u32 vbytes, const u32* indices, u32 ibytes);
    void (*geom_release)(void* user, u32 geom);
    void (*draw_cached)(void* user, rsx_topology topology, u32 geom, u32 vertex_count,
                        u32 stride, u32 index_count);

    /* Optional: bind_vs_constants when only bytes [lo, hi) of `data` differ
     * from the block bound last (the same block, the same size). For a
     * backend that copies the block per bind, as a command queue does. */
    void (*bind_vs_constants_delta)(void* user, const void* data, u32 bytes, u32 lo, u32 hi);

    /* Optional: draw_cached of a block that holds vertices only (geom_upload
     * without indices), with this draw's own indices into it; vertex i of the
     * block is index i - vertex_offset (a host draw's base vertex). */
    void (*draw_cached_vi)(void* user, rsx_topology topology, u32 geom, u32 vertex_count,
                           u32 stride, const u32* indices, u32 index_count, int vertex_offset);

    /* Optional: the polygon offset of the draws that follow (GL glPolygonOffset
     * units and factor), applied when the pipeline has poly_offset_fill. */
    void (*set_depth_bias)(void* user, float units, float factor);

    /* Optional: SET_BLEND_COLOR as RGBA, for the draws that follow whose blend
     * factors use a constant. */
    void (*set_blend_color)(void* user, const float* rgba);

    /* Optional: nonzero when `texture` (a handle texture_create returned) has
     * no image behind it after all -- a backend that creates them later (the
     * proxy's worker thread) hands the handle out first, and the create can
     * still fail (out of video memory). The engine then makes it again. */
    int  (*texture_failed)(void* user, u32 texture);


    /* Optional: read a rectangle of a depth target back as floats in [0, 1],
     * `out_pitch` bytes per row. Returns 0 on success. The engine uses it to
     * store a depth buffer into guest memory when a texture reads those bytes
     * in a format of its own (a D24S8 buffer as A8R8G8B8, a Z16 shadow map as
     * DEPTH16); left NULL, such a texture reads guest memory as it is. */
    int  (*depth_readback)(void* user, u32 depth, u32 x, u32 y, u32 w, u32 h,
                           float* out, u32 out_pitch);

    /* Optional. 3D textures (SET_TEXTURE_FORMAT dimension 3, CONTROL3 depth):
     * a volume of `depth` slices per level, each slice one upload of decoded
     * rows. A backend that leaves these NULL gets the first slice as a 2D
     * texture through texture_create/texture_upload, as before. */
    u32  (*texture_create_3d)(void* user, rsx_be_format fmt, u32 w, u32 h,
                              u32 depth, u32 mips, u32 remap, u32 rsx_fmt);
    void (*texture_upload_3d)(void* user, u32 texture, u32 z, u32 mip,
                              u32 w, u32 h, const void* src, u32 row_bytes);
    /* Nonzero when texture_upload is ordered after every draw already handed
     * to the backend, so rewriting a texture those draws sample is safe. The
     * engine then refreshes a changed 2D texture in place instead of creating
     * a new one and releasing the old (an allocation, a free and a wait for
     * the GPU each time). Zero keeps the create-and-swap. */
    int texture_upload_ordered;
    /* Optional. A depth target's top-left w x h read as a texture of base
     * format `rsx_fmt` reads the bytes the zeta holds: a fresh texture (a
     * colour target for surface_view) whose texel is what depth_readback,
     * stored big-endian (24 bits of depth and a zero byte, or 16) and decoded, gives.
     *  - A8R8G8B8 (0x85) of a Z24S8 zeta: R8G8B8A8, R = depth bits 15..8,
     *    G = bits 7..0, B = 0 (the stencil byte), A = bits 23..16, with
     *    round(depth * 0xFFFFFF) taken exactly;
     *  - DEPTH16 (0x92) of a Z16 zeta: R16 unorm of round(depth * 0xFFFF).
     * Any other format: 0. Made in command order, like
     * depth_snapshot, so no wait, and from the depth the draws so far left,
     * which may be the target the current pass still attaches; the engine
     * owns the handle. 0 when the backend cannot; NULL keeps the store
     * through guest memory. */
    u32  (*depth_as_color)(void* user, u32 depth, u32 w, u32 h, u32 rsx_fmt);

    /* Optional, both or neither: clear_color and clear_depth_stencil limited
     * to the rectangle (x, y, w, h) of the target, in the engine's pixels
     * (the sample grid of an antialiased surface), w and h never 0. RSX
     * clears only what the scissor and the surface clip let through: a
     * split-screen title renders the left view, then clears and renders the
     * right one in the same target with the scissor on that half. The engine
     * calls these only for a clear whose scissor leaves part of the clip
     * alone; left NULL, such a clear covers the whole target, as before. */
    void (*clear_color_rect)(void* user, u32 surface, const float rgba[4],
                             u32 x, u32 y, u32 w, u32 h);
    void (*clear_depth_stencil_rect)(void* user, u32 depth, u32 flags,
                                     float depth_value, u8 stencil,
                                     u32 x, u32 y, u32 w, u32 h);

    /* Optional: draw_cached_vi of a triangle list whose indices are the
     * guest's own 16-bit big-endian ones, `index_count` of them at
     * `be_indices` (readable for the call only: copy them), drawn as 16-bit
     * indices after a byte swap; index x draws vertex x + vertex_offset of
     * the block.
     * The engine's index pass then reads them once and writes nothing. */
    void (*draw_cached_vi16)(void* user, u32 geom, u32 vertex_count, u32 stride,
                             const u8* be_indices, u32 index_count, int vertex_offset);

    /* Optional: `texture`'s material maps (rsx_draw_engine_set_texture_maps),
     * maps[0..2] textures or 0, bound at register(t20), (t21) and (t22) of
     * every draw whose unit 0 is `texture`; a transparent black 1x1 image
     * where there is none. The engine releases the maps just before `texture`. */
    void (*texture_maps)(void* user, u32 texture, const u32 maps[3]);

    /* Optional: draw_cached of a triangle-list block (vertices and indices
     * both in the block) as `range_count` pieces of its indices: piece i is
     * ranges[2i + 1] indices from index ranges[2i] (readable for the call
     * only). Virtualized geometry draws a mesh's cluster cut with it: the
     * block holds every cluster of every level, and a frame draws some. */
    void (*draw_cached_ranges)(void* user, u32 geom, u32 vertex_count, u32 stride,
                               const u32* ranges, u32 range_count);

    /* Optional: nonzero when `geom` (a handle geom_upload returned) is no
     * longer backed on the GPU -- either an asynchronous upload was refused
     * or the backend evicted or reset its geometry heap. Safe to call from
     * the render thread while the backend thread runs. Callers drop the dead
     * handle and re-upload or draw via draw(). */
    int  (*geom_failed)(void* user, u32 geom);

    /* Optional: drop every cached geometry block and compact the geometry
     * heap (for level transitions and engine resets). Ordered after earlier
     * draws; callers discard their cached geometry handles alongside it. */
    void (*geom_reset)(void* user);

} rsx_draw_backend;

/* ---- the engine --------------------------------------------------------- */

/* Register the backend the engine drives. Passing NULL unregisters it. */
void rsx_draw_engine_set_backend(const rsx_draw_backend* backend);
/* The backend the engine draws through (the proxy when RSX_BACKEND_THREAD is on). */
const rsx_draw_backend* rsx_draw_engine_backend(void);
/* A backend wrapper, for a game's mesh replacement (Perihelion crates/mesh hook.rs):
 * at the next present, on the engine's thread, `fn` gets the table the engine draws
 * through and returns the one to draw through from then on (NULL keeps it). It runs
 * once per call of this setter; set from any thread. */
typedef const rsx_draw_backend* (*rsx_backend_wrap_fn)(const rsx_draw_backend* be);
void rsx_draw_engine_set_backend_wrap(rsx_backend_wrap_fn fn);

/* A scaled-image blit with its row pitches: a source that starts inside a
 * colour target (not at its base) is found by its pitch. */
int rsx_draw_engine_blit_pitched(u32 src_loc, u32 src_off, u32 src_pitch, u32 sx, u32 sy, u32 sw, u32 sh,
                                 u32 dst_loc, u32 dst_off, u32 dst_pitch, u32 dx, u32 dy, u32 dw, u32 dh);

/* Unless RSX_BACKEND_THREAD=0: `real` driven from a worker thread through a command
 * queue (rsx_be_proxy.c); otherwise `real` itself. */
const rsx_draw_backend* rsx_be_proxy_wrap(const rsx_draw_backend* real);

/* Is the engine the path this run takes? True when PS3RECOMP_RSX_ENGINE names
 * "dispatch" (or the backend asked for it by default) and a backend has been
 * registered. Read once and cached, so it is cheap in the FIFO walker. */
int  rsx_draw_engine_enabled(void);

/* Called by a backend that wants the engine to be the default path with no
 * environment set. PS3RECOMP_RSX_ENGINE=vtable still turns it off. */
void rsx_draw_engine_set_default(int on);

/* A runner with its own RSX IO map supplies its address resolver before init.
 * NULL restores the toolkit's cellGcm mapping. */
void rsx_draw_engine_set_guest_memory(rsx_vertex_guest_ptr_fn reader, void* user);

int  rsx_draw_engine_init(u32 width, u32 height);
void rsx_draw_engine_shutdown(void);

/* Drop all cached geometry entries and compact the backend's geometry heap
 * (for level changes). Safe to call on the engine's render thread. */
void rsx_draw_engine_reset_geometry(void);

/* One FIFO method, with its subchannel bits still on: the engine masks them
 * out itself, as rsx_live_draw_method (6902-6976) does, because a title whose
 * SPU-built command lists bind NV4097 to another subchannel would otherwise
 * write its state into the wrong register bank. */
void rsx_draw_engine_method(u32 method, u32 arg);
/* A whole subchannel-0 packet, its `count` data words big-endian at `be`:
 * rsx_draw_engine_method for each (incrementing or not). */
void rsx_draw_engine_methods(u32 method, const u8* be, u32 count, int incrementing);

/* Texture replacement, for a game's texture packs: `fn` gets each new 2D
 * texture's content hash (the cache's, over its guest bytes) with its
 * SET_TEXTURE_FORMAT byte, size and mip count, and returns tightly packed
 * R,G,B,A rows of *out_w x *out_h to draw instead (kept valid by the game for
 * the program's life), or NULL to keep the guest's. NULL `fn` (the default)
 * runs none of it. Called on the RSX thread; it can be set from any thread and
 * applies to textures created after. *out_flags (0 unless set) says what the
 * rows hold: RSX_TEX_REPLACE_MSDF, a multi-channel signed distance field (RGB,
 * 0.5 the edge, inside above) that every fragment program fetching it turns
 * into white with the shape's coverage as alpha, anti-aliased on screen. The
 * engine takes one only with the dynamic texture modes, which decode it. */
#define RSX_TEX_REPLACE_MSDF 1u
/* A layered image (dynamic texture modes, 2D fetches): width 2W, height H + 1. The
 * left W x H is a smooth base (glows, gradients), the right W x H four distance
 * fields in R, G, B, A (0.5 on the edge, inside above) for up to four flat layers,
 * and texels 0..3 of the bottom row their colours (RGBA, unpremultiplied). Each
 * layer replaces the base where it lies, in order, with edges sharp at any size.
 * The image is what the game shows: it is drawn through an identity crossbar. */
#define RSX_TEX_REPLACE_LAYERED 2u
typedef const void* (*rsx_tex_replace_fn)(u64 hash, u32 rsx_fmt, u32 w, u32 h, u32 levels,
                                          u32* out_w, u32* out_h, u32* out_flags);
void rsx_draw_engine_set_texture_replace(rsx_tex_replace_fn fn);

/* Texture replacement with the image's own format and mip chain. `formats` has
 * bit `f` set for each rsx_be_format `f` the backend can create a replacement
 * in (RGBA8 always; BC1, BC2, BC3, BC5, BC7 and ASTC 4x4 as the device allows,
 * probed once). Return values:
 *   RSX_TEX_REPLACE_NONE    (0): keep the guest texture and do not ask again.
 *   RSX_TEX_REPLACE_READY   (1): *out is filled; draw the replacement (and ask
 *                                rsx_tex_maps_fn for its material maps).
 *   RSX_TEX_REPLACE_PENDING (2): replacement is not ready yet (e.g. decoding
 *                                asynchronously). The engine uploads and draws
 *                                the guest texture for now, keeps the entry in
 *                                a fixed-size pending set, and re-asks this
 *                                hook with the same arguments once per frame at
 *                                frame end (bounded to at most N pending
 *                                entries per frame; default 16, configurable
 *                                via rsx_draw_engine_set_texture_replace_pending_limit
 *                                or RSX_TEX_REPLACE_PENDING_MAX). When a later
 *                                poll returns RSX_TEX_REPLACE_READY, the engine
 *                                creates the replacement image and its material
 *                                maps, swaps them into the cache entry in place
 *                                and releases the guest image; when it returns
 *                                RSX_TEX_REPLACE_NONE, the entry leaves the
 *                                pending set and the guest image stays. Stale
 *                                entries (evicted or overwritten by new guest
 *                                bytes) are dropped automatically.
 * `data` holds `levels` mip levels back to back, largest first, each as
 * rsx_texrep_level lays it out (rows of texels, or rows of 4x4 blocks), and
 * stays valid for the program's life. Set, it is asked instead of the RGBA8
 * hook above. Same threads as that hook. The number of replaced images is
 * RSX_TEX_REPLACE_MAX (default 16384, 0 for no limit). */
#define RSX_TEX_REPLACE_NONE    0
#define RSX_TEX_REPLACE_READY   1
#define RSX_TEX_REPLACE_PENDING 2
typedef struct rsx_tex_image {
    u32 fmt;        /* rsx_be_format */
    u32 w, h;
    u32 levels;
    const void* data;
    u64 len;        /* bytes of data, checked against the levels */
    u32 flags;      /* RSX_TEX_REPLACE_MSDF or _LAYERED (RGBA8 images), as for the hook above */
} rsx_tex_image;
typedef int (*rsx_tex_replace2_fn)(u64 hash, u32 rsx_fmt, u32 w, u32 h, u32 levels,
                                   u32 formats, rsx_tex_image* out);
void rsx_draw_engine_set_texture_replace2(rsx_tex_replace2_fn fn);
/* Maximum pending texture replacements re-asked per frame at frame end.
 * Default 16 (or RSX_TEX_REPLACE_PENDING_MAX if set); 0 pauses polling until
 * raised again. Settable from any thread. */
void rsx_draw_engine_set_texture_replace_pending_limit(u32 max_per_frame);

/* Material maps for a replacement: asked right after the replace2 hook drew
 * one, with the same texture's arguments. It fills out[0] a tangent-space
 * normal map (X, Y in R, G), out[1] roughness in R and metal in G, out[2]
 * emitted light (sRGB-encoded RGB), laid out as for replace2, and returns bit i for each out[i]
 * filled. Each becomes its own image beside the replacement; a backend binds
 * them at register(t20), (t21) and (t22) of every draw whose unit 0 is that
 * replacement (rsx_draw_backend.texture_maps), and a transparent black 1x1
 * image otherwise, so a shader takes alpha 0 as "no map". Same threads as the
 * hooks above. */
typedef u32 (*rsx_tex_maps_fn)(u64 hash, u32 rsx_fmt, u32 w, u32 h, u32 levels,
                               u32 formats, rsx_tex_image out[3]);
void rsx_draw_engine_set_texture_maps(rsx_tex_maps_fn fn);

/* Texture dumping, for making texture packs: `fn` gets each new 2D texture
 * the replace hook is asked about (the same hash, SET_TEXTURE_FORMAT byte and
 * size), its row pitch (TEXTURE_CONTROL3; 0 for swizzled), its channel
 * crossbar (TEXTURE_CONTROL1's low 16 bits, as the draw engine applies it) and
 * a pointer to its guest bytes from the top level on, `len` of them, valid
 * only for the call (swizzling is the format byte's 0x20 bit). NULL `fn` (the
 * default) runs none of it. Called on the RSX thread; settable from any. */
typedef void (*rsx_tex_dump_fn)(u64 hash, u32 rsx_fmt, u32 w, u32 h, u32 pitch, u32 control1,
                                const u8* src, size_t len);
void rsx_draw_engine_set_texture_dump(rsx_tex_dump_fn fn);

/* A draw observer, for a game's tools (finding which program carries a value):
 * `fn` gets each programmable draw's fragment program hash (RSX_FP_DEBUG's),
 * its fragment constants as this draw uploads them, the first colour target's
 * size, whether it blends, and which texture units sample a colour target or a
 * depth buffer instead of a texture, the vertex constants, and while a texture
 * dump is set (rsx_draw_engine_set_texture_dump) each unit's texture by the
 * content hash the dump gave it, 0 for none or unknown (fields appended
 * last, so an observer built against the shorter record still works). Valid during the call only. NULL (the
 * default) runs none of it. Called on the RSX thread; set from any thread. */
typedef struct rsx_draw_info {
    u64 fp_hash;
    const float* fc;   /* n_fc x float4 */
    u32 n_fc;
    u32 rt_w, rt_h;
    u32 blend;
    u32 rt_tex_mask;
    const float* vc;   /* n_vc x float4: the vertex program constants this draw sees */
    u32 n_vc;
    const u64* tex_hash;   /* RSX_BE_MAX_TEXTURES, or NULL with no texture dump */
} rsx_draw_info;
typedef void (*rsx_draw_observer_fn)(const rsx_draw_info* d);
void rsx_draw_engine_set_draw_observer(rsx_draw_observer_fn fn);
/* Pixel shader replacement, for a game's remastered shaders: `fn` gets each
 * new pipeline's fragment program hash (RSX_FP_DEBUG's) and the HLSL
 * translated from it, and returns HLSL to compile instead (same inputs,
 * resources and constant buffers; kept valid until the next call) or NULL to
 * keep the translation. A replaced pipeline is not recorded in the program
 * list. NULL `fn` (the default) runs none of it. Called on the RSX thread; set
 * from any thread; applies to pipelines created after. */
typedef const char* (*rsx_ps_replace_fn)(u64 fp_hash, const char* ps_hlsl);
void rsx_draw_engine_set_ps_replace(rsx_ps_replace_fn fn);
/* A salt mixed into every pipeline key (0, the default, leaves keys as they
 * were). A game whose replacements depend on a setting (a classic/remastered
 * look) sets one salt per setting, so a change builds or reuses that
 * setting's pipelines instead of the cached ones the hook already decided. */
void rsx_draw_engine_set_ps_salt(u64 salt);
/* Vertex shader replacement, as for pixel shaders above: `fn` gets each new
 * pipeline's vertex program hash, fragment program hash and both translated
 * programs, and returns vertex HLSL to compile instead (same inputs, outputs and
 * constant buffer; kept valid until the next call) or NULL to keep the
 * translation. It runs before the pixel shader hook for the same pipeline, on the
 * same thread, so a game can patch both as a pair. Foliage wind and shell fur use it. The text it returns is what the backend's
 * own patches (ray-tracing capture) see. Set from any thread; called on the RSX
 * thread; applies to pipelines created after (change the salt to rebuild). */
typedef const char* (*rsx_vs_replace_fn)(u64 vp_hash, u64 fp_hash, const char* vs_hlsl, const char* ps_hlsl);
void rsx_draw_engine_set_vs_replace(rsx_vs_replace_fn fn);
/* Wind for replaced vertex programs: `time` in seconds reaches every vertex program as
 * vp_posoffset.w, and a swaying draw gets its array's sway at `strength` (0 is still) as
 * vp_posscale.w (Perihelion rsx/wind_set.rs), lanes the viewport transform does not read.
 * Set from any thread; read by each draw. */
void rsx_draw_engine_set_wind(float time, float strength);
/* The draw in progress is foliage: its vertex arrays sway from their next draw on, in every
 * pass, growing to full over `height` units up from `anchor` (down when `hanging`), in the
 * arrays' own position units (Perihelion rsx/wind_set.rs). For a backend wrapper's draw
 * entry (the mesh hook's wind.txt), on the RSX thread; nothing while the wind is off. */
void rsx_draw_engine_wind_mark(float height, float anchor, int hanging);
/* For the replacement hook, during its call: the salt in the key of the pipeline it is
 * building (the salt can change between the key and the call; pick the text for this one). */
u64 rsx_draw_engine_ps_salt_building(void);
/* Set to 0 by a backend whose pixel shaders can't write buffers: replacements naming
 * rsx_fx_lights are then not used. */
extern int rsx_draw_engine_fx_lights_ok;
/* Parameters for replacement programs from the game (a light's direction, the camera's
 * motion, a screen effect's strength): RSX_FX_PARAMS float4s, set from any thread, read
 * by a replacement that declares them after fp_texp in its constant buffer,
 *   float4 fp_texp[16]; float4 rsx_fx_params[RSX_FX_PARAMS];
 * (the draw engine appends them to that program's fragment constants; others pay
 * nothing). Takes effect from the next draw; a draw sees one whole set. A program may
 * declare fewer than RSX_FX_PARAMS (the block is bound whole; it reads the first ones). */
#define RSX_FX_PARAMS 48u
void rsx_draw_engine_set_fx_params(const float* v, u32 n_float4);
/* Frame inputs for replacement programs (soft particles, refraction, screen-space
 * reflections). A replacement that declares
 *   Texture2D    rsx_scene_depth : register(t60);   the pass's depth, R32F (depth in r)
 *   Texture2D    rsx_scene_color : register(t61);   its first colour target before the draw
 * (read them with Load: no sampler comes with them, as rsx_samp already takes the 16
 * samplers a stage has on Metal and MoltenVK)
 * gets copies of its pass's depth buffer and first colour target, both at the target's
 * pixels (SV_POSITION.xy addresses them), taken before its first draw in a render pass
 * and shared by the draws after it in that pass (the depth copy also by later passes, until
 * something writes that depth buffer or the frame is presented). The names select the
 * copies: a program that does not name one costs nothing. A replacement whose text holds RSX_KEEP_UNIT_<n>
 * (a comment will do) keeps the texture on its unit n, by reference, for later programs
 * in the frame, which read it as `Texture2D rsx_kept_tex : register(t62)` (a G-buffer a
 * light pass reads, for a post pass that needs it). A second RSX_KEEP_UNIT_<m> in the same
 * program keeps unit m as well, read as `Texture2D rsx_kept_tex2 : register(t59)` (the light
 * pass's shadow map, for a pass that marches the sun's shadow through the air).
 *
 * Temporal history: `Texture2D rsx_history : register(t64)` is the program's first colour
 * target as its own draw left it last frame, at the target's pixels (Load). The backend
 * copies the target right after that draw, so a HUD drawn over it later is not in it; on the
 * first frame, or after the target changed size, it is a 1x1 placeholder (GetDimensions
 * tells). While a frame has such a draw, the next frame's depth-tested draws into other
 * targets are offset by a sub-pixel jitter (the 2, 3 Halton sequence over 8 frames), so the
 * program can resolve a supersampled image (TAA). Such a program has no depth of its own: if
 * it names rsx_scene_depth it reads a copy of the frame's scene depth instead (the largest
 * depth buffer drawn this frame, as it stood after the most draws into it: before a clear, or at
 * the history pass), to reproject each pixel by its distance.
 *
 * Flash lights: `[[vk::binding(79, 0)]] RWByteAddressBuffer rsx_fx_lights` is a small
 * buffer pixel shaders add to (bright particles) and read (a full-screen pass that lights
 * the scene from them). Bytes 0 and 4 hold the frame count and the time in ms, 8 and 12
 * the drawing target's width and height in host pixels (floats), 16 to 271 the open
 * frame's 64 words, then 8 earlier frames of 72 words (time in ms, 7 spare, 64 words).
 * Bytes 2576 to 2831 are free for a pass to hand values (its constants, say) to later
 * passes of the frame (2576 to 2643: the shockwaves). Bytes 2832 to 3343 are the emissive
 * lights (16 screen tiles of 8 words the material passes add to and a later pass reads, zeroed
 * at each turn); 3344 to 4095 are free, and 4096 to 8191 are kept across frames (never zeroed\n * after the first turn; Aphelion merges its emissive lights there). The first program that names it after a present turns the frame:
 * the open words go into the ring with the time and are zeroed. What the 64 words mean is the shaders' business.
 * Vulkan backend; other backends bind nothing yet.
 *
 * Per-object motion: while rsx_velocity_set_wanted(1) (a title's motion blur or TAA), each opaque,
 * depth-writing scene pipeline gets a velocity twin, which runs its vertex program on last
 * frame's constants for the same draw too and writes how far each pixel moved into
 * `[[vk::binding(73, 0)]] RWByteAddressBuffer rsx_velocity`. A blur pass reads it as
 * `[[vk::binding(73, 0)]] ByteAddressBuffer rsx_velocity`: bytes 0 and 4 the width and height
 * (the largest scene target, in host pixels), 8 the frame, 12 nonzero when this frame wrote it;
 * then a u32 a pixel, 0xFFFFFFFF where nothing moved on its own (use the camera's motion
 * there), else depth in the top 16 bits and x, y motion in half pixels offset by 128 in the
 * next two bytes. perihelion-runtime rsx/velocity.rs has the matching and the packing.
 * Vulkan backend only. */

/* cellGcmSetDisplayBuffer, so the flip can resolve a buffer id to a surface
 * the engine has actually rendered rather than to whatever is bound. */
void rsx_draw_engine_set_display_buffer(u32 buffer_id, u32 location, u32 offset,
                                        u32 pitch, u32 width, u32 height);

/* The guest's SET_REFERENCE sync point: submit and wait, so a title spinning
 * on its fence sees the GPU catch up. */
void rsx_draw_engine_flush(void);

/* Present whatever the frame has recorded, for a host that drives the flip
 * itself rather than through the FIFO's 0xE944. */
void rsx_draw_engine_present(void);
/* A runner retiring a queued flip names the buffer explicitly. */
void rsx_draw_engine_present_buffer(u32 buffer_id);
/* A flip the engine never sees as 0xE944 (a 0xFEAD driver word or the SetFlip
 * HLE, both handled by cellGcmSys): remember the buffer for the host's next
 * rsx_draw_engine_present() without presenting now. */
void rsx_draw_engine_note_flip(u32 buffer_id);

/* Guest memory and the surfaces the engine renders on the host GPU, kept
 * coherent around a 2D transfer (NV3089) that the FIFO walker performs on
 * guest memory. A title copies its rendered scene out to main memory for
 * post-processing, back into VRAM, and into its display buffer with such
 * transfers; on the engine those pixels exist only on the GPU.
 *
 * Before the transfer reads guest bytes, guest_read writes the pixels of any
 * engine surface in that rectangle back to guest memory. After it writes,
 * guest_wrote pushes the guest bytes into any engine surface the rectangle
 * falls in. `offset` is the rectangle's first byte, `pitch` the guest row
 * pitch, `w` and `h` in 32-bit pixels. Only 8-bit-per-channel surfaces laid
 * out with the same pitch take part; anything else is left alone. */
void rsx_draw_engine_guest_read(u32 location, u32 offset, u32 pitch, u32 w, u32 h);
void rsx_draw_engine_guest_wrote(u32 location, u32 offset, u32 pitch, u32 w, u32 h);
/* An NV3089 scaled-image blit whose ends may be GPU targets (locations are
 * RSX_LOCATION_*; rectangles in pixels). Copies depth to depth when the
 * source is a tracked depth buffer, else colour to colour when both ends are
 * colour targets. Returns 1 when it copied on the GPU. */
int rsx_draw_engine_sync_range(u32 loc, u32 off, u32 bytes);
void rsx_draw_engine_frame_mark(unsigned long long frame_us);
extern unsigned long long g_rt_drain_total_us, g_rt_present_total_us;
int rsx_draw_engine_blit(u32 src_loc, u32 src_off, u32 sx, u32 sy, u32 sw, u32 sh,
                         u32 dst_loc, u32 dst_off, u32 dx, u32 dy, u32 dw, u32 dh);

/* --- test hooks ---------------------------------------------------------- */

/* Draws that ran the guest's OWN programs in the last presented frame. A draw
 * through the built-in pair is not one of them. */
u32  rsx_draw_engine_guest_draws(void);

/* The centre pixel of the surface the last flip presented, as A8R8G8B8 --
 * the convention the RSX clear colour arrives in, so a host can compare the
 * two. Zero when nothing has been presented or the surface is not an
 * 8-bit-per-channel one. */
u32  rsx_draw_engine_readback_center(void);

/* ---- pieces the engine exposes for its own tests ------------------------ */
/*
 * These are the neutral parts the unit tests in libs/video/tests exercise
 * without a GPU: the surface set's keying, the texture cache's revalidation
 * and eviction, the pipeline key's stability, and restart-cut expansion.
 */

/* The first five are Rust: crates/runtime/src/rsx/draw. Decode the NV4097 render state out
 * of the register file. */
void rsx_draw_engine_decode_render_state(const rsx_dispatch* rsx,
                                         rsx_be_render_state* out);

/* Fold the structural render state into a pipeline key. The alpha REFERENCE
 * and everything else that lives in a constant buffer are deliberately left
 * out, so a title changing constants per draw does not multiply pipelines --
 * rsx_live_draw.c's ld_hash_structural_render_state (3148-3187). */
u64  rsx_draw_engine_hash_render_state(const rsx_be_render_state* rs, u64 hash);

/* How many indices the topology expansion produces for `source_refs`
 * references cut at `cuts`, and the indices themselves. `indices` must have
 * room for the count. Triangle strips alternate winding per segment; a quad
 * strip pairs its vertices from each segment's own start, and a polygon is a
 * fan around each segment's own first vertex. */
u32  rsx_draw_engine_topology_index_count(u32 primitive, u32 source_refs,
                                          const u32* cuts, u32 cut_count);
void rsx_draw_engine_write_topology_indices(u32 primitive, u32 source_refs,
                                            const u32* cuts, u32 cut_count,
                                            const u32* occurrence_to_unique,
                                            u32* indices);
/* How `refs` references cut at `cuts` are drawn: -1, not as triangles; 0, the first
 * *n_draw references in order are a triangle list already (`remapped`: they no longer
 * stand in order); 1, through *n_draw indices. */
int  rsx_draw_engine_topology_plan(u32 primitive, int remapped, u32 refs,
                                   const u32* cuts, u32 cut_count, u32* n_draw);

/* A draw's geometry (Rust: crates/runtime/src/rsx/draw/geometry/ffi.rs). `rsx_geom` is the
 * `user` of the sinks below, which fill its group from BEGIN to END. */
typedef struct rsx_geom rsx_geom;
/* Which of the backend's draws takes a draw. */
typedef enum {
    RSX_GEOM_MEMORY,        /* draw: vertices and indices */
    RSX_GEOM_WHOLE,         /* draw_cached: gpu has all of it */
    RSX_GEOM_BLOCK,         /* draw_cached_vi: gpu has the vertices; indices, with base added */
    RSX_GEOM_BLOCK_GUEST    /* draw_cached_vi16: the same with be16, the guest's own indices */
} rsx_geom_source;
typedef struct {
    rsx_geom_source call;
    u32 gpu;
    const u8*  vertices;
    const u32* indices;     /* RSX_GEOM_MEMORY, NULL: the vertices in order */
    const u8*  be16;
    u32 n_vertices;         /* where they are, not in the draw */
    u32 n_draw;             /* indices, or without them vertices */
    int base;
    int indexed;
    u32 first;              /* the first element the group names */
    int first_indexed;      /* it is one of the index array */
} rsx_geom_drawn;
rsx_geom* rsx_geom_new(void);
void rsx_geom_free(rsx_geom* geom);
void rsx_geom_begin(void* geom, const rsx_dispatch* rsx, u32 prim);
void rsx_geom_draw_arrays(void* geom, const rsx_dispatch* rsx, u32 first, u32 count);
void rsx_geom_draw_indices(void* geom, const rsx_dispatch* rsx, u32 first, u32 count);
void rsx_geom_inline_array(void* geom, const rsx_dispatch* rsx, const u8* data, u32 bytes);
void rsx_geom_immediate_vertex(void* geom, const rsx_dispatch* rsx);
/* At END: whether the group can be drawn. */
int  rsx_geom_ready(const rsx_geom* geom, const rsx_dispatch* rsx);
/* Its draw, as triangles or as its vertices in order: from the caches, else converted. Good until
 * the next. 0, or why it is not drawn (diag/counts.rs, OUTCOMES). */
int  rsx_geom_get(rsx_geom* geom, const rsx_dispatch* rsx, const rsx_tiled_mem* mem,
                  const rsx_draw_backend* be, const rsx_vertex_layout_plan* layout,
                  u32 prim, int triangles, u32 frame, rsx_geom_drawn* out);
/* After a present with `draws` draws: empties the caches when the game has left a level. */
void rsx_geom_present(rsx_geom* geom, const rsx_draw_backend* be, u64 now_us, u32 frame, u32 draws);
/* Empties the caches and has the backend pack its heap. */
void rsx_geom_reset(rsx_geom* geom, const rsx_draw_backend* be, u32 frame);
/* Gives back all that is held, and starts anew: before the backend shuts down or its heap is
 * reset, or when frames count from 0 again. */
void rsx_geom_clear(rsx_geom* geom, const rsx_draw_backend* be);
/* Bytes held for whole draws, and in vertex blocks. */
void rsx_geom_held(const rsx_geom* geom, u64* whole, u64* blocks);

/* A colour target's host format, by SURFACE_FORMAT's colour field. */
rsx_be_format rsx_draw_engine_surface_format(u32 color_format);
/* A unit's SET_TEXTURE_FILTER, _ADDRESS, _CONTROL0 and _BORDER_COLOR. */
void rsx_draw_engine_decode_sampler(u32 filter, u32 wrap, u32 control0, u32 border,
                                    rsx_be_sampler_desc* out);
/* A run of guest bytes. A texture's hash (seed 0x746578) is the name texture packs know it
 * by: what a host computes may not change. */
u64  rsx_draw_engine_hash_content(const void* data, size_t n, u64 seed);
/* The same for the 8 words a texture is found by. */
u64  rsx_draw_engine_hash_texture_id(const u32 id[8], u64 seed);

/* What a pipeline's shader text is generated from besides the two programs' bytes: the
 * texture-derived masks, SHADER_CONTROL, the input layout mask, branch bits and alpha test.
 * The Vulkan backend records it with the bytes (programlist.bin) while the game plays, and
 * the shader prepare regenerates the text from it with the current translator, so a
 * translator change rebuilds the cache instead of missing it. Bump the version when a
 * field changes meaning (old records are then skipped). Same layout as the Android tree. */
#define RSX_PROG_INPUTS_VERSION 2u
typedef struct rsx_prog_inputs {
    u32 version, fixed, vp_bytes, fp_bytes;
    u32 vtex_mask, layout_mask, branch_bits;
    u32 fp_ctrl, cube_mask, shadow_mask, biased_mask, dyn_tex, t3d, srgb_out;
    u64 gamma_mask;
    u32 alpha_test, alpha_func;
    u32 unnorm_mask;
    u32 unnorm_dim[16][3];       /* v2: width, height, depth (ps3recomp v0.19's 3D scale) */
    u8  shadow_func[16];
    u32 vol_mask, ucp, dbz;      /* v2: ps3recomp v0.19's volume units, user clip key, depth-bounds unit + 1 */
    u32 wpos_grid[2];            /* v2: 0 unless WPOS is scaled */
} rsx_prog_inputs;

/* Set by the engine around each backend pipeline_create call (NULL otherwise).
 * Thread-local: with the backend on its own thread (rsx_be_proxy.c) the walker
 * sets them around p_pipe_create while the backend worker sets and clears them
 * around the real call it replays. As plain globals the worker's clear could land
 * between p_pipe_create's NULL check and its memcpy: a NULL read on the walker
 * (seen on an AMD iGPU during a level load, where creates are slow), or a
 * program record copied from the wrong pipeline. */
extern _Thread_local const rsx_prog_inputs* rsx_draw_engine_cur_prog;
extern _Thread_local const u8* rsx_draw_engine_cur_vp;
extern _Thread_local const u8* rsx_draw_engine_cur_fp;

/* The vertex and pixel shader text for `in` and its programs, as the engine builds it.
 * *vi / *fi: the decompilers' results (> 0 ok); *nconst: the fragment constants it reads. */
void rsx_draw_engine_gen_hlsl(const rsx_prog_inputs* in, const u8* vp, const u8* fp,
                              char* vs, u32 vs_size, char* ps, u32 ps_size,
                              int* vi, int* fi, u32* nconst, u32* dbz_bit);
/* Generated text kept by what it was made from (crates/runtime/src/rsx/hlsl_memo.rs): the start's
* program-list rescan keeps it, the draw engine looks it up before generating. */
u64 rsx_hlsl_memo_key(const u8* inputs, u32 inputs_len, const u8* vp, u32 vp_len, const u8* fp, u32 fp_len);
void rsx_hlsl_memo_put(u64 key, const char* vs, const char* ps, int vi, int fi, u32 nconst, u32 dbz);
int rsx_hlsl_memo_get(u64 key, char* vs, u32 vs_size, char* ps, u32 ps_size, int* vi, int* fi, u32* nconst, u32* dbz);
int rsx_hlsl_memo_check(u64 key, const char* vs, const char* ps, int vi, int fi, u32 nconst, u32 dbz);

#ifdef __cplusplus
}
#endif
#endif /* PS3RECOMP_RSX_DRAW_ENGINE_H */
