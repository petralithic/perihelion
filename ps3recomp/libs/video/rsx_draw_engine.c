/*
 * ps3recomp - platform-neutral RSX draw engine (see rsx_draw_engine.h)
 *
 * The orchestration carried across from libs/video/rsx_live_draw.c, the
 * NV4097 -> D3D12 engine a title has shipped on, deleted since. Line numbers
 * in the comments below are that file's, in Git history.
 *
 * What is deliberately left out, because it is not renderer behaviour a title
 * needs: the shader disk cache, movie mode and its compositor, the a010
 * probe, and every YZ_PERF_PROFILE block.
 */
#include "rsx_draw_engine.h"
#include "rsx_capture.h"
#include "rsx_writewatch.h"

#include "rsx_fp_decompiler.h"
#include "rsx_primitives.h"
#include "rsx_restart_cuts.h"
#include "rsx_shader_keys.h"
#include "rsx_tiling.h"
#include "rsx_vertex_formats.h"
#include "rsx_vp_decompiler.h"

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "ps3emu/log_first.h"

/* Guest memory and the RSX offset resolvers, declared the way every backend
 * that reads guest data declares them (rsx_vertex_fetch.h). */
extern u8* vm_base;
u32 cellGcmResolveLocated(int local, u32 offset);
/* cellGcmSys.c: the display buffers registered before the engine came up. */
void cellGcm_replay_display_buffers_to_engine(void);
/* Non-zero only when the offset's page is in the IO table, so a caller can
 * tell IO-mapped main memory from "assume VRAM". */
u32 cellGcmResolveIO(u32 offset);
/* The guest VM's OOB guard: the size a host backed, or 0 for "the whole 32-bit
 * space is backed and no check is needed" (runtime/memory/vm.h). */
extern u32 ppu_vm_size;

/* ------------------------------------------------------------------------- */

/* A Crack in Time carves its shadow maps (depth-only passes, 32x32 up to
 * 1024x1024) out of one pool, and Zolar Forest alone used ~190 distinct
 * (address, size) targets and 60+ zeta addresses: 128 and 64 overflowed,
 * which churned targets every frame and left later shadow maps with no depth
 * buffer at all (a dark box around Ratchet). */
/* Room for what a level churns through between two uses of a target: at
 * 512/256 A Crack in Time filled the lists within minutes (per-object 16x16
 * targets, the shadow pool, haze copies) and a target retired from them that
 * the game still sampled came back as raw VRAM: neon noise over scenery and
 * Ratchet. */
#define ENG_MAX_SURFACES   1024
/* Past ENG_MAX_SURFACES a full list gives up a target whose pixels are safe
 * (eng_surface_victim). Without the write watch a main-memory target's only
 * copy is on the GPU and can't be given up, so when every target is like that
 * the list grows into this spare room instead of losing one. */
#define ENG_SURFACE_SPARE  (ENG_MAX_SURFACES / 4)
#define ENG_SURFACE_SLOTS  (ENG_MAX_SURFACES + ENG_SURFACE_SPARE)
#define ENG_MAX_ZDEPTHS    512
#define ENG_ADDR_BUCKETS   2048u     /* power of two: the address index below */
#define ENG_MAX_TEXTURES   RSX_DRAW_ENGINE_TEXTURE_CACHE
#ifdef __ANDROID__
#define ENG_TEX_INDEX      65536u    /* power of two, >= 4x ENG_MAX_TEXTURES; entries are u16 slot + 1 */
#else
#define ENG_TEX_INDEX      131072u   /* power of two, >= 4x ENG_MAX_TEXTURES; entries are u16 slot + 1 */
#endif
#define ENG_MAX_PIPELINES  8192
#define ENG_PIPE_INDEX     16384     /* power of two, > 1.5x pipelines */
#define ENG_INVALID        0xFFFFFFFFu
/* Texture size limits and the stacked-3D test: Rust, crates/runtime rsx::texmask. */
int rsx_tex3d_stackable(u32 dimension, u32 depth, u32 format, int cubemap, u32 w, u32 h, int dyn_tex);
int rsx_tex_size_ok(u32 w, u32 h, int stacked);
/* A surface declaration beyond this is a guest pointer read as clip
 * dimensions. rsx_live_draw.c's surface-guard (2625) preserves the existing
 * target rather than destroying a live one. */
#define ENG_MAX_SURFACE_DIM 8192u

/* ---- diagnostics: Rust (crates/runtime/src/rsx/draw/diag) -----------------
 * What is asked for is read from the environment once, at init, into
 * g_rsx_diag. Asked for nothing, each site below is one untaken branch. */
extern u32 g_rsx_diag;
#define RSX_DIAG_STATS        0x001u
#define RSX_DIAG_HITCH        0x002u
#define RSX_DIAG_DRAWS        0x004u   /* something sees every draw, clear and present */
#define RSX_DIAG_SHADERS      0x008u
#define RSX_DIAG_VERIFY_TEX   0x100u   /* the bits of RSX_ENG_VERIFY */
#define RSX_DIAG_VERIFY       0xF00u
#define DIAG(f) __builtin_expect((__atomic_load_n(&g_rsx_diag, __ATOMIC_RELAXED) & (f)) != 0u, 0)

/* diag::counts::Counts, field for field. */
typedef struct {
    u64 calls, outcome[11], stage_ticks[5], draw_ticks;
    u64 tex_lookups, tex_probes, tex_hashes, tex_hash_bytes, tex_hash_ticks, tex_uploads, tex_upload_ticks,
        tex_unwritten, tex_evicted, units_kept, units_resolved;
    u64 pipelines, pipeline_ticks, pipeline_backend_ticks, color_targets, depth_targets, target_ticks,
        depth_snapshots, snapshot_ticks, depth_as_color;
    u64 geom_hits, geom_misses, geom_uncached, geom_new, geom_changed, geom_promoted, geom_unreadable,
        geom_bytes, geom_swept, geom_unwritten;
    u64 block_hits, block_builds, block_grown, block_rewritten, block_fallback, block_bytes;
    u64 const_draws, const_slots;
} rsx_diag_counts;
_Static_assert(sizeof(rsx_diag_counts) == 56u * 8u, "diag::counts::Counts");
extern rsx_diag_counts g_rsx_counts;
#define COUNT(f, n) do { if (DIAG(RSX_DIAG_STATS | RSX_DIAG_HITCH)) g_rsx_counts.f += (u64)(n); } while (0)
/* A draw's end: an index into diag::counts::OUTCOMES. */
#define ENG_DROP(i) COUNT(outcome[i], 1)

/* A raw cycle counter: the TSC on x86-64, the virtual counter on ARM64 (as
 * diag::hitch::ticks reads it). */
static inline u64 eng_cycles(void)
{
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    return __builtin_ia32_rdtsc();
#elif defined(__aarch64__)
    u64 v; __asm__ __volatile__("mrs %0, cntvct_el0" : "=r"(v)); return v;
#else
    return 0;
#endif
}
/* 0 unless something counts: a dozen rdtsc a draw was measurable at 6000 draws a frame. */
static inline u64 eng_ticks(void) { return DIAG(RSX_DIAG_STATS | RSX_DIAG_HITCH) ? eng_cycles() : 0; }
#define COUNT_TICKS(f, from) do { if (DIAG(RSX_DIAG_STATS | RSX_DIAG_HITCH)) g_rsx_counts.f += eng_cycles() - (from); } while (0)

typedef struct { u32 color[RSX_BE_MAX_COLOR_TARGETS], n, depth; } rsx_diag_targets;
typedef struct {
    const rsx_draw_backend* be;
    const rsx_dispatch* rsx;
    const void* surfaces; u32 surface_stride, n_surfaces;
    const void* zdepths;  u32 zdepth_stride, n_zdepths;
    u32 frame, guest_draws;
} rsx_diag_view;
typedef struct {
    rsx_diag_targets targets;
    const rsx_be_render_state* rs;
    const u32* textures;
    u64 fp_hash;
    u32 pipeline, primitive, count, bound, sampled, from_gpu;
} rsx_diag_draw_info;
typedef struct { u64 geom_bytes, block_bytes; u32 textures, max_textures, surfaces, depths; } rsx_diag_held;
typedef struct {
    const char* vs; const char* ps;
    const u8* fp;
    u32 fp_bytes, fp_location, fp_offset, fp_control;
    u64 fp_hash;
    u32 handle;
} rsx_diag_shader;
extern void rsx_diag_init(void);
extern void rsx_diag_draw(const rsx_diag_view* v, const rsx_diag_draw_info* d);
extern void rsx_diag_clear(const rsx_diag_view* v, const rsx_diag_targets* t);
extern void rsx_diag_present(const rsx_diag_view* v, u32 shown);
extern void rsx_diag_stats(const rsx_diag_held* held);
extern void rsx_diag_frame(u32 frame, u64 us);
extern int  rsx_diag_verify_say(u32 kind);
extern void rsx_diag_shader_made(const rsx_diag_shader* s);

/* Defined with the memory budgets below. */
extern float g_rsx_res_scale, g_rsx_res_scale_x, g_rsx_res_scale_y;
float rsx_depth_target_scale(u32 w, u32 h);
int rsx_depth_target_is_map(u32 w, u32 h);
int rsx_depth_target_own_size(u32 w, u32 h);
int rsx_depth_target_sweepable(u32 w, u32 h);
#define ENG_VP_CB_BYTES    ((RSX_DSP_NUM_CONSTANTS + 2) * 16u)
/* g.vp_cb changed since it was last handed to the backend / which buffer the
 * backend holds now (the depth-as-colour pass binds its own). */
static int s_vp_cb_changed = 1;
static const void* s_vp_cb_bound;
/* The bytes of g.vp_cb written since the last bind (lo >= hi: none), for a
 * backend that takes only what changed (bind_vs_constants_delta). */
static u32 s_vp_dlo = 0, s_vp_dhi = 0xFFFFFFFFu;
static inline void eng_vp_dirty(u32 lo, u32 hi)
{
    if (s_vp_dlo >= s_vp_dhi) { s_vp_dlo = lo; s_vp_dhi = hi; return; }
    if (lo < s_vp_dlo) s_vp_dlo = lo;
    if (hi > s_vp_dhi) s_vp_dhi = hi;
}
#define ENG_FP_MAX_BYTES   0x10000u

#define M_ALPHA_TEST_ENABLE   0x0304
#define M_ALPHA_FUNC          0x0308
#define M_BLEND_COLOR         0x031C
#define M_STENCIL_FUNC_REF    0x0334
#define M_DEPTH_BOUNDS_MIN    0x0384
#define M_DEPTH_BOUNDS_MAX    0x0388
#define M_SCISSOR_HORIZONTAL  0x08C0
#define M_SCISSOR_VERTICAL    0x08C4
#define M_ZSTENCIL_CLEAR      0x1D8C
#define M_POLY_OFFSET_FILL    0x0A68
#define M_POLY_OFFSET_FACTOR  0x0A78
#define M_POLY_OFFSET_BIAS    0x0A7C

/* ---- module state -------------------------------------------------------- */

typedef struct {
    u32 location, offset;
    u32 w, h;
    u32 pitch;              /* guest bytes per row, from SET_SURFACE_PITCH */
    u32 aa_grid;            /* samples per pixel, aa_sx | aa_sy << 8          */
    rsx_be_format fmt;
    u32 handle;
    u64 color_serial;       /* g.write_serial of the last colour write, or 0 */
    int color_written;     /* a draw with colour writes has targeted it */
    u64 last_write, last_use;             /* g.surf_serial at the last draw into / bind of it */
    u64 synced_serial;                    /* last_write when guest memory last got its pixels */
    u32 rsx_fmt, raster;                  /* SURFACE_FORMAT colour field and type when last bound */
    u32 ww_epoch;                         /* rsx_ww epoch of the last draw into it */
    u32 ww_check_frame;                   /* g.frames + 1 when ww_stale was last computed */
    u8  ww_stale;                         /* the game wrote its memory after that draw */
    u32 own_snap, own_snap_of;            /* the copy a draw reading this target samples, and of which handle */
    u64 own_snap_at;                      /* last_write when that copy was current */
    u32 copy_h;                           /* a copy target (made by a blit): rows [0, copy_h) hold
                                           * what the GPU copied; 0 = a drawn target, all rows */
    u8  srgb_written;                     /* its last draw ran with the sRGB write (eng_pipeline_get) */
    u32 edge_w, edge_h;                   /* eng_copy_target_edges: the texture size its edges */
    u64 edge_serial;                      /* were last spread for, and last_write then */
} eng_surface;

typedef struct {
    u32 location, offset;
    u32 w, h;
    u32 handle;
    u32 snapshot;          /* sampleable copy, or 0                        */
    u32 snap_w, snap_h;    /* the region that copy holds                    */
    float snap_sub[2];     /* the drawn area's share of it: below 1 for a whole-target
                            * snapshot of a partly drawn one (depth_reads_whole) */
    u8  snap_whole;        /* it is that whole-target snapshot (eng_zdepth_snapshot_ex) */
    int cleared;
    int had_write;
    int snapshot_valid;
    u64 depth_serial;      /* g.write_serial of the last depth write or clear */
    u32 pitch;             /* the zeta pitch then */
    u32 dbz_copy;          /* float copy for the emulated depth-bounds test */
    u32 dbz_w, dbz_h;
    u64 dbz_serial;        /* depth_serial that copy holds                 */
    u32 as_color;          /* its D24S8 bytes as an ARGB8 target, or 0      */
    u32 used_w, used_h;    /* the area the last pass using it rendered (upstream: the clip the last write went through) */
    u32 as_color_w, as_color_h;
    int as_color_valid;
    u32 as_color_spare, spare_w, spare_h;   /* the one for the other size it is used at */
    u64 last_use;          /* g.surf_serial at the last bind: LRU eviction */
    u64 last_write;        /* g.surf_serial at the last depth-writing draw  */
    u32 ww_epoch;          /* rsx_ww epoch of the last depth write or clear */
    u32 ww_check_frame;    /* g.frames + 1 when ww_stale was last computed */
    u8  ww_stale;          /* the game wrote its memory after that */
    u32 big_frame;         /* g.frames + 1 when a pass last needed more than its shadow passes */
    u32 sh_w, sh_h;        /* the largest shadow-map pass at its address (eng_zdepth_get_alloc) */
    u32 bpp;               /* the zeta's bytes a pixel: 2 (Z16) or 4 (Z24S8); 0 = not drawn yet */
} eng_zdepth;

typedef struct {
    u32 location, offset, format, width, height, pitch, remap, cubemap;
    u32 handle;
    u32 levels;            /* the mip count it was created with */
    u32 span;              /* its byte span at `levels` (rsx_draw_engine_texture_span) */
    u32 ww_epoch;          /* rsx_ww epoch its content was last checked in (0 = never) */
    u64 content_hash;
    u64 sparse_hash;            /* eng_texture_sparse_hash, the per-frame check */
    u32 last_full_frame;        /* g.frames of the last full content hash */
    u32 last_hash_frame;
    u64 last_use_serial;
    u32 depth;                  /* slices of a 3D texture, else 1 */

    u32 last_use_frame;    /* g.frames at the last lookup: never evicted while in use */
    u32 fails;             /* creates that failed in a row: the retry waits 30 << fails frames */
} eng_texture;

typedef struct {
    u64 key;
    u32 handle;
    u8 fixed;
    u16 tex_used;           /* units the pixel program samples */
    u64 fp_hash;            /* eng_fp_debug_hash of the guest fragment program */
    u32 used;               /* Aphelion: g.frames at the last lookup */
    u8 fxp;                 /* its pixel program reads rsx_fx_params */
    u8 wind;                /* bit 0: its vertex program sways (ph_wind); bit 1: it marks foliage */
} eng_pipeline;


typedef struct {
    u32 location, offset, pitch, width, height;
    int valid;
} eng_display_buffer;

static struct {
    const rsx_draw_backend* be;
    int ready;
    int default_on;
    u32 width, height;

    rsx_dispatch rsx;

    eng_surface surfaces[ENG_SURFACE_SLOTS];
    u32 n_surfaces;
    eng_zdepth zdepths[ENG_MAX_ZDEPTHS];
    u32 n_zdepths;
    /* (location, offset) -> slots, as chains of slot + 1 (0 ends one). Every
     * draw asks "which target / depth buffer is at this address" once per
     * texture unit, and scanning both lists for it was most of the draw's
     * cost once they held a few hundred entries. Rebuilt when addr_dirty. */
    u16 surf_head[ENG_ADDR_BUCKETS], surf_next[ENG_SURFACE_SLOTS];
    u16 z_head[ENG_ADDR_BUCKETS], z_next[ENG_MAX_ZDEPTHS];
    int addr_dirty;
    /* Bumped whenever what a texture unit resolves to could change other
     * than through its own registers: a target or depth buffer appears,
     * is first drawn into, or a cached texture is replaced or evicted. */
    u32 bind_epoch;
    eng_texture textures[ENG_MAX_TEXTURES];
    u32 n_textures;
    u16 tex_index[ENG_TEX_INDEX];        /* identity -> textures[] + 1 */
    eng_pipeline pipelines[ENG_MAX_PIPELINES];
    u32 pipe_index[ENG_PIPE_INDEX];      /* key -> pipelines[] + 1 */
    u32 vp_cache_gen, vp_cache_start, vp_cache_instrs;
    u64 vp_cache_hash;
    int vp_uses_bbits;         /* the program has BRB/CLB: key on TRANSFORM_BRANCH_BITS */
    u32 n_pipelines;
    eng_display_buffer display_buffers[8];

    u32 frames;
    u64 texture_use_serial;
    u32 guest_draws;
    u32 last_guest_draws;
    u32 last_present_surface;
    u64 surf_serial;
    u32 last_flip_buffer;
    u64 write_serial;       /* orders colour and depth writes to one address */

    /* staging: decoded texture levels, the constant blocks, the index list */
    u8* tex_staging;
    u32 tex_staging_cap;
    u8* vp_cb;
    u8* fp_cb;
    u32 fp_cb_cap;

    rsx_fp_constant_block fp_constants;
} g;

/* APH_BLOOM (rsx_host_ui.c, live from the menu): 0 off, 1 low, 2 medium,
 * 3 high, the game's own glow. */
int g_aph_bloom = 1;   /* 1 on, 0 off; written by the host UI thread, read per draw: relaxed atomics, a lone value */

/* The decompilers' HLSL. The VP decompiler builds bodies up to 192 KB. */
static char s_vs_hlsl[256 * 1024];
static char s_ps_hlsl[256 * 1024];

/* The BEGIN/END group, its draw and the caches of both (crates/runtime/src/rsx/draw/geometry). */
static rsx_geom* s_geometry;

/* ---- guest memory -------------------------------------------------------- */

/* rsx_dsp_* locations are RSX_LOCATION_LOCAL = 0 / _MAIN = 1;
 * cellGcmResolveLocated's argument is the opposite sense (1 = local), and
 * getting that backwards resolves every VRAM object through the IO table. */
static rsx_vertex_guest_ptr_fn s_guest_reader;
static void* s_guest_user;

void rsx_draw_engine_set_guest_memory(rsx_vertex_guest_ptr_fn reader, void* user)
{
    s_guest_reader = reader;
    s_guest_user = user;
}

static const u8* eng_guest_ptr(void* user, u32 location, u32 offset,
                               u32 min_bytes)
{
    (void)user;
    if (!min_bytes || min_bytes > (256u << 20)) return NULL;
    if (s_guest_reader) return s_guest_reader(s_guest_user, location, offset, min_bytes);
    if (!vm_base) return NULL;
    const u32 ea = cellGcmResolveLocated(location == RSX_LOCATION_LOCAL, offset);
    if (!ea) return NULL;
    if (ppu_vm_size && (u64)ea + min_bytes > ppu_vm_size) return NULL;
    return vm_base + ea;
}

/* Guest memory as the engine reaches it, for the tiled range copies (rsx_tiling.h). */
static u8* eng_tiled_ptr(void* user, u32 location, u32 offset, u32 len)
{
    return (u8*)eng_guest_ptr(user, location, offset, len);
}

static const rsx_tiled_mem s_eng_mem = { eng_tiled_ptr, NULL, NULL };

/* Whether [offset, offset + len) touches a tile bound over main memory. */
static int eng_tiled(u32 location, u32 offset, u32 len)
{
    rsx_tile t;
    return rsx_tiling_find(location, offset, len, &t);
}

static u8* s_detiled;
static u32 s_detiled_cap;

/* Guest bytes as the RSX reads them: through the tiling where a tile bound
 * over main memory covers them, as they lie elsewhere. The result lasts
 * until the next call. */
static const u8* eng_guest_linear(u32 location, u32 offset, u32 len)
{
    const u8* raw = eng_guest_ptr(NULL, location, offset, len);
    if (!raw || !eng_tiled(location, offset, len)) return raw;
    if (s_detiled_cap < len) {
        u8* n = (u8*)realloc(s_detiled, len);
        if (!n) return NULL;
        s_detiled = n;
        s_detiled_cap = len;
    }
    rsx_tiled_read(&s_eng_mem, location, offset, s_detiled, len);
    return s_detiled;
}

/* FNV-1a over 8-byte words (then the tail bytewise): an in-process cache
 * key, so it only has to be stable within a run, and per draw it hashes a
 * vertex program of up to 544 x 16 bytes -- bytewise that was a third of
 * the engine's time per draw. */
static u64 eng_fnv1a(const void* data, u32 n, u64 hash)
{
    const u8* p = (const u8*)data;
    u32 i = 0;
    for (; i + 8 <= n; i += 8) { u64 w; memcpy(&w, p + i, 8); hash ^= w; hash *= 1099511628211ull; }
    /* A 4-byte tail (most callers hash one u32 field) as one step, not four:
     * the render-state key alone was ~120 dependent multiplies a draw. */
    for (; i + 4 <= n; i += 4) { u32 w; memcpy(&w, p + i, 4); hash ^= w; hash *= 1099511628211ull; }
    for (; i < n; i++) { hash ^= p[i]; hash *= 1099511628211ull; }
    return hash;
}

/* ---- Rust (crates/runtime/src/rsx/draw): targets.rs, texels.rs, coherence.rs ---- */

/* targets::Target: one of the colour targets SET_SURFACE_COLOR_TARGET names, A first (B for the
 * selector of B alone). Returns how many there are. */
typedef struct { u32 location, offset, pitch, rsx_fmt, raster; } rsx_draw_target;
_Static_assert(sizeof(rsx_draw_target) == 20u, "targets::Target");
extern u32  rsx_draw_engine_target(const rsx_dsp_surface* s, u32 i, rsx_draw_target* out);

/* The guest bytes of a texture and of one level (every slice, face and level). A slice goes to
 * the host's format, XOR 0x80 with signed_store. A 2D level is slice 0 of 1. */
extern u32  rsx_draw_engine_texture_span(u32 fmt, u32 w, u32 h, u32 levels, u32 pitch, int cube, u32 depth);
extern u32  rsx_draw_engine_level_bytes(const rsx_tex_level* level, u32 depth);
extern void rsx_draw_engine_texture_slice(const rsx_tex_level* level, u32 depth, u32 z, const u8* src,
                                          int signed_store, u8* dst);

/* coherence::Image: a colour target as guest memory sees it. */
typedef struct {
    u32 handle, location, offset, w, h, pitch;
    rsx_be_format fmt;
    u32 rsx_fmt, raster;
    u32 rows;               /* the rows the GPU has written: 0, all, or those copied into it */
    u32 ww_epoch;
} rsx_target_image;
_Static_assert(sizeof(rsx_target_image) == 44u, "coherence::Image");
#define RSX_STORED_ALL 2
/* The game wrote whole pages of [offset, offset + len) since `epoch`. */
extern int  rsx_draw_engine_overwritten(const rsx_tiled_mem* mem, u32 location, u32 offset, u32 len, u32 epoch);
extern int  rsx_draw_engine_target_rows_written(const rsx_tiled_mem* mem, const rsx_target_image* im, u32 y, u32 h);
/* The bytes target_store writes, 0 for a target it cannot store. */
extern u32  rsx_draw_engine_target_span(const rsx_target_image* im);
extern int  rsx_draw_engine_target_store(const rsx_draw_backend* be, const rsx_tiled_mem* mem, const rsx_target_image* im);
extern int  rsx_draw_engine_target_store_rect(const rsx_draw_backend* be, const rsx_tiled_mem* mem,
                                              const rsx_target_image* im, u32 offset, u32 w, u32 h);
extern void rsx_draw_engine_target_load_rect(const rsx_draw_backend* be, const rsx_tiled_mem* mem,
                                             const rsx_target_image* im, u32 offset, u32 w, u32 h);

static rsx_target_image eng_image(const eng_surface* s)
{
    return (rsx_target_image){ s->handle, s->location, s->offset, s->w, s->h, s->pitch, s->fmt, s->rsx_fmt, s->raster,
                               !s->last_write ? 0u : s->copy_h ? s->copy_h : s->h, s->ww_epoch };
}

/* ---- surfaces ------------------------------------------------------------ */

/* Decode the guest's own bytes behind a colour surface into host R,G,B,A rows
 * so a freshly created target starts with what the title CPU-initialised it
 * to. Returns the staging pointer, or NULL when the bytes are unreadable or
 * the format is not one the decoder handles. */
static const void* eng_surface_seed(u32 location, u32 offset, u32 w, u32 h,
                                    rsx_be_format fmt, u32* out_row_bytes)
{
    *out_row_bytes = 0;
    if (fmt != RSX_BE_FMT_R8G8B8A8) return NULL;
    /* Only a surface in IO-mapped MAIN memory is seeded. RSX local memory is
     * reserved and not backed by this tree's guest VM -- runtime/memory/vm.h
     * maps the whole space PROT_NONE and commits main memory and the stacks,
     * leaving a runner to commit what its own title needs -- so reading a VRAM
     * surface's backing would fault long before it could help. Both halves are
     * checked: the DMA context says which space the offset is in, and the IO
     * table says the page is really mapped. */
    if (location != RSX_LOCATION_MAIN ||
        (!s_guest_reader && !cellGcmResolveIO(offset))) return NULL;
    rsx_tex_layout tl;
    /* A8R8G8B8 with the LN bit: a surface is linear, never swizzled. */
    rsx_texture_layout(0x85u | 0x20u, w, h, &tl);
    if (!tl.face_bytes || !tl.dst_row_bytes) return NULL;
    const u8* src = eng_guest_linear(location, offset, tl.face_bytes);
    if (!src) return NULL;
    const u32 bytes = tl.dst_row_bytes * tl.rows;
    if (g.tex_staging_cap < bytes) {
        u8* n = (u8*)realloc(g.tex_staging, bytes);
        if (!n) return NULL;
        g.tex_staging = n;
        g.tex_staging_cap = bytes;
    }
    rsx_texture_decode(g.tex_staging, tl.dst_row_bytes, src, w, h, &tl,
                       rsx_texture_argb_is_rgba());
    *out_row_bytes = tl.dst_row_bytes;
    return g.tex_staging;
}

static inline u32 eng_addr_bucket(u32 location, u32 offset)
{
    return (u32)(((((u64)location << 32) | offset) * 0x9E3779B97F4A7C15ull) >> 53) & (ENG_ADDR_BUCKETS - 1u);
}
static void eng_addr_index(void)
{
    if (!g.addr_dirty) return;
    g.addr_dirty = 0;
    memset(g.surf_head, 0, sizeof g.surf_head);
    memset(g.z_head, 0, sizeof g.z_head);
    for (u32 i = g.n_surfaces; i-- > 0;) {
        if (!g.surfaces[i].handle) continue;
        const u32 b = eng_addr_bucket(g.surfaces[i].location, g.surfaces[i].offset);
        g.surf_next[i] = g.surf_head[b]; g.surf_head[b] = (u16)(i + 1u);
    }
    for (u32 i = g.n_zdepths; i-- > 0;) {
        const u32 b = eng_addr_bucket(g.zdepths[i].location, g.zdepths[i].offset);
        g.z_next[i] = g.z_head[b]; g.z_head[b] = (u16)(i + 1u);
    }
}
/* The colour targets (with a handle) / depth buffers at an address, in slot
 * order: for (i = eng_surf_first(l, o); i != ENG_INVALID; i = eng_surf_next(i)). */
static inline u32 eng_surf_from(u32 link, u32 location, u32 offset)
{
    for (; link; link = g.surf_next[link - 1u])
        if (g.surfaces[link - 1u].location == location && g.surfaces[link - 1u].offset == offset)
            return link - 1u;
    return ENG_INVALID;
}
static inline u32 eng_surf_first(u32 location, u32 offset)
{
    eng_addr_index();
    return eng_surf_from(g.surf_head[eng_addr_bucket(location, offset)], location, offset);
}
static inline u32 eng_surf_next(u32 i)
{
    return eng_surf_from(g.surf_next[i], g.surfaces[i].location, g.surfaces[i].offset);
}
static inline u32 eng_z_from(u32 link, u32 location, u32 offset)
{
    for (; link; link = g.z_next[link - 1u])
        if (g.zdepths[link - 1u].location == location && g.zdepths[link - 1u].offset == offset)
            return link - 1u;
    return ENG_INVALID;
}
static inline u32 eng_z_first(u32 location, u32 offset)
{
    eng_addr_index();
    return eng_z_from(g.z_head[eng_addr_bucket(location, offset)], location, offset);
}
static inline u32 eng_z_next(u32 i)
{
    return eng_z_from(g.z_next[i], g.zdepths[i].location, g.zdepths[i].offset);
}

/* The target a reader of (address, w x h) means: one of exactly that size
 * if there is one, else the most recently drawn into at that address. w = 0
 * asks for the most recent. */
static u32 eng_surface_find(u32 location, u32 offset, u32 w, u32 h)
{
    u32 best = ENG_INVALID, exact = ENG_INVALID;
    for (u32 i = eng_surf_first(location, offset); i != ENG_INVALID; i = eng_surf_next(i)) {
        const eng_surface* s = &g.surfaces[i];
        if (w && s->w == w && s->h == h &&
            (exact == ENG_INVALID || s->last_write > g.surfaces[exact].last_write)) exact = i;
        if (best == ENG_INVALID || s->last_write > g.surfaces[best].last_write) best = i;
    }
    return exact != ENG_INVALID ? exact : best;
}

/* A target leaving the list (its slot is reused) takes what was drawn into
 * it along: anything that samples its address afterwards finds no target and
 * decodes guest memory -- which never received the drawing, so a backdrop or
 * map rendered once at level load came back minutes later as noise ("neon"
 * garbage on distant scenery after long play). Its pixels are written to its
 * guest memory first, as the RSX would have left them there. Only when that
 * memory still holds what it held then: if the game has written there since,
 * its data wins. Linear 32-bit ARGB targets (the A8R8G8B8 family). */
/* Returns nonzero when the pixels are not in guest memory and could not be
 * put there (the target then stays: its only copy is on the GPU); 0 when they
 * are in guest memory now, were already, or there is nothing to keep. */
static int eng_surface_retire(u32 slot)
{
    eng_surface* s = &g.surfaces[slot];
    static unsigned long long n_wb, n_skip, n_ret;
    if (!s->handle || !s->color_written) return 0;
    /* Guest memory has its last drawing already (a CPU copy or blit read it
     * back): no second readback, each of which waits for the GPU. */
    if (s->synced_serial == s->last_write) return 0;
    const unsigned long long age = (unsigned long long)(g.surf_serial - s->last_use);
    const int swz = s->raster == 2;
    const rsx_target_image im = eng_image(s);
    const u32 span = rsx_draw_engine_target_span(&im);
    u8* dst = span ? (u8*)eng_guest_ptr(NULL, s->location, s->offset, span) : NULL;
    const int why = !g.be->readback || !dst;
    if (++n_ret <= 64 || (n_ret & 63u) == 0)
        fprintf(stderr, "[rsx engine] retiring target %u:0x%08X %ux%u%s (idle %llu binds; %llu retired)%c",
                s->location, s->offset, s->w, s->h, swz ? " swizzled" : "", age, n_ret, 10);
    /* A format or layout that can't be written back (GPU blit targets have no
     * RSX surface format): its pixels would be lost, so it stays. */
    if (why) return 1;
    if (rsx_ww_on() && rsx_ww_guest_written_since(dst, span, s->ww_epoch)) { n_skip++; return 0; }
    /* Without the write watch (macOS, or APH_NO_WRITE_WATCH) the engine
     * cannot tell whether the game has reused this memory since the target
     * was drawn. In main memory the game recycles such ranges for other data
     * (SPU job code and buffers among it), and writing stale pixels over them
     * hung Zolar Forest: an SPU job then branched into the pixels. Leave main
     * memory alone; local (video) memory only ever holds graphics. The
     * target then holds the only copy of its pixels, so it stays (nonzero). */
    if (!rsx_ww_on() && s->location == 1) { n_skip++; return 1; }
    if (!rsx_draw_engine_target_store(g.be, &s_eng_mem, &im)) return -1;
    if (++n_wb <= 16 || (n_wb & (n_wb - 1)) == 0)
        fprintf(stderr, "[rsx engine] retired target %u:0x%08X %ux%u%s written back to guest memory (%llu so far, %llu skipped: rewritten by the game)%c",
                s->location, s->offset, s->w, s->h, swz ? " (swizzled)" : "", n_wb, n_skip, 10);
    return 0;
}

static u64 s_frame_serial;              /* defined with the frame bookkeeping below */
static u32 eng_surface_span(const eng_surface* s);
static int eng_surface_writes_back(const eng_surface* s);
static int eng_superseded(u32 loc, u32 off, u32 span, u64 last_write, const void* self);
static int eng_surface_superseded(const eng_surface* s);
static int eng_surface_overwritten(u32 i);
static int eng_surface_rows_stale(u32 i, u32 y, u32 h);

/* A written depth buffer dropped while it may still be read: its contents
 * are gone (a static shadow map shown again later comes back empty). */
static void eng_note_lossy_depth(const eng_zdepth* z, const char* why)
{
    static unsigned long long lossy;
    if (++lossy <= 32 || (lossy & 63u) == 0)
        fprintf(stderr, "[rsx mem] depth %u:0x%08X %ux%u dropped (%s; idle %llu binds; %llu so far): its contents are lost%c",
                z->location, z->offset, z->w, z->h, why, (unsigned long long)(g.surf_serial - z->last_use), lossy, 10);
}

/* The 16 least recently bound entries no draw of this frame used, oldest
 * first, as indices into `cand`; how many. */
#define ENG_VICTIM_CANDS 16u
static u32 eng_oldest(const u64* last_use, u32 stride, u32 n, u32 skip, u32* cand)
{
    u32 nc = 0;
    for (u32 i = 0; i < n; i++) {
        const u64 lu = *(const u64*)((const u8*)last_use + (size_t)i * stride);
        if (i == skip || lu > s_frame_serial) continue;
        u32 p;
        if (nc < ENG_VICTIM_CANDS) p = nc++;
        else if (lu < *(const u64*)((const u8*)last_use + (size_t)cand[nc - 1] * stride)) p = nc - 1;
        else continue;
        while (p > 0 && *(const u64*)((const u8*)last_use + (size_t)cand[p - 1] * stride) > lu) { cand[p] = cand[p - 1]; p--; }
        cand[p] = i;
    }
    return nc;
}

/* The slot a full colour-target list gives up, by the budget pass's tiers:
 * among the oldest, superseded or never drawn first, then colour that writes
 * back, then the oldest of the rest -- and never one whose pixels could not
 * be read back. ENG_INVALID: none qualifies (the caller keeps the old LRU). */
typedef struct { u64 key; u32 idx; } eng_victim_ent;
static int eng_victim_cmp(const void* a, const void* b)
{
    const u64 x = ((const eng_victim_ent*)a)->key, y = ((const eng_victim_ent*)b)->key;
    return x < y ? -1 : x > y;
}
static u32 eng_surface_victim(void)
{
    u32 cand[ENG_VICTIM_CANDS];
    const u32 nc = eng_oldest(&g.surfaces[0].last_use, (u32)sizeof g.surfaces[0], g.n_surfaces,
                              g.last_present_surface, cand);
    u64 key[ENG_VICTIM_CANDS];
    for (u32 k = 0; k < nc; k++) {
        const eng_surface* s = &g.surfaces[cand[k]];
        const u64 tier = (!s->color_written || eng_surface_superseded(s) ||
                          eng_surface_overwritten(cand[k])) ? 0u : eng_surface_writes_back(s) ? 1u : 2u;
        key[k] = (tier << 60) | (s->last_use & ((1ull << 60) - 1u));
    }
    for (u32 a = 1; a < nc; a++)                    /* 16 entries: insertion sort */
        for (u32 b = a; b > 0 && key[b - 1] > key[b]; b--) {
            const u64 tk = key[b]; key[b] = key[b - 1]; key[b - 1] = tk;
            const u32 tc = cand[b]; cand[b] = cand[b - 1]; cand[b - 1] = tc;
        }
    for (u32 k = 0; k < nc; k++) {
        if (!(key[k] >> 60)) return cand[k];       /* loses nothing: no write-back either */
        if (!eng_surface_retire(cand[k])) return cand[k];
    }
    /* None of the oldest can go (without the write watch, main-memory targets
     * whose only copy is on the GPU): the whole list, in the same order. */
    static eng_victim_ent all[ENG_SURFACE_SLOTS];
    u32 n = 0;
    for (u32 i = 0; i < g.n_surfaces; i++) {
        const eng_surface* s = &g.surfaces[i];
        if (i == g.last_present_surface || s->last_use > s_frame_serial) continue;
        int tried = 0;
        for (u32 k = 0; k < nc; k++) tried |= cand[k] == i;
        if (tried) continue;
        const u64 tier = (!s->color_written || eng_surface_superseded(s) ||
                          eng_surface_overwritten(i)) ? 0u : eng_surface_writes_back(s) ? 1u : 2u;
        all[n].key = (tier << 60) | (s->last_use & ((1ull << 60) - 1u)); all[n].idx = i; n++;
    }
    qsort(all, n, sizeof all[0], eng_victim_cmp);
    for (u32 k = 0; k < n; k++)
        if (!(all[k].key >> 60) || !eng_surface_retire(all[k].idx)) return all[k].idx;
    return ENG_INVALID;
}

/* The same for a full depth list: superseded or never written first; a
 * written one only as a last resort, logged. */
static u32 eng_zdepth_victim(void)
{
    u32 cand[ENG_VICTIM_CANDS];
    const u32 nc = eng_oldest(&g.zdepths[0].last_use, (u32)sizeof g.zdepths[0], g.n_zdepths, ENG_INVALID, cand);
    for (u32 k = 0; k < nc; k++) {
        const eng_zdepth* z = &g.zdepths[cand[k]];
        if (!z->had_write || eng_superseded(z->location, z->offset, z->w * z->h * 4u, z->last_write, z)) return cand[k];
    }
    if (!nc) return ENG_INVALID;
    eng_note_lossy_depth(&g.zdepths[cand[0]], "depth list full");
    return cand[0];
}

/* The colour target for this (location, offset, size, format), created when
 * there is none yet. Returns a slot index, or ENG_INVALID.
 * rsx_live_draw.c's surface_get (2605-2690). */
static u32 eng_surface_get(u32 location, u32 offset, u32 want_w, u32 want_h,
                          rsx_be_format want_fmt, u32 pitch, u32 aa_grid)
{
    if (!want_w) want_w = g.width;
    if (!want_h) want_h = g.height;

    /* Identity is (address, size, format). A title aliases one block of VRAM
     * as differently sized targets within a frame -- A Crack in Time draws a
     * 960x704 shadow mask at 0x1904100 and later a 240x176 bloom level at the
     * same address -- and reallocating one target on every size change
     * destroyed what the next reader of the other size needed (and re-seeded
     * it from guest memory, every frame). Readers pick by size and recency
     * (eng_surface_find). */
    for (u32 i = eng_surf_first(location, offset); i != ENG_INVALID; i = eng_surf_next(i))
        if (g.surfaces[i].w == want_w &&
            g.surfaces[i].h == want_h && g.surfaces[i].fmt == want_fmt) {
            g.surfaces[i].last_use = ++g.surf_serial;
            return i;
        }

    /* Never create a target because one malformed command decoded a guest
     * pointer as clip dimensions. */
    if (want_w > ENG_MAX_SURFACE_DIM || want_h > ENG_MAX_SURFACE_DIM) {
        static u32 logs = 0;
        if (logs++ < 8)
            fprintf(stderr, "[rsx engine] rejected implausible surface 0x%X %ux%u%c",
                    offset, want_w, want_h, 10);
        return eng_surface_find(location, offset, 0, 0);
    }
    u32 slot;
    if (g.n_surfaces < ENG_MAX_SURFACES) {
        slot = g.n_surfaces;
    } else {
        slot = eng_surface_victim();
        if (slot == ENG_INVALID) {
            /* Every target holds pixels that are only on the GPU: never give
             * one up. Grow into the spare room; past that, this target isn't
             * made (its draws are skipped) rather than losing another's pixels. */
            static unsigned long long n_grow, n_refused;
            if (g.n_surfaces < ENG_SURFACE_SLOTS) {
                slot = g.n_surfaces;
                if (++n_grow <= 8 || (n_grow & (n_grow - 1)) == 0)
                    fprintf(stderr, "[rsx engine] target list full of targets whose pixels are only on the GPU: grown to %u (%llu so far)%c",
                            g.n_surfaces + 1u, n_grow, 10);
            } else {
                if (++n_refused <= 8 || (n_refused & (n_refused - 1)) == 0)
                    fprintf(stderr, "[rsx engine] target list full (%u) of targets whose pixels are only on the GPU: %u:0x%08X %ux%u not made (%llu so far)%c",
                            g.n_surfaces, location, offset, want_w, want_h, n_refused, 10);
                return ENG_INVALID;
            }
        }
    }

    u32 seed_row = 0;
    const void* seed = eng_surface_seed(location, offset, want_w, want_h,
                                        want_fmt, &seed_row);
    const u64 c0_ = eng_ticks();
    const u32 handle = g.be->color_target_create(g.be->user, want_fmt,
                                                 want_w, want_h, seed, seed_row);
    if (!handle) return ENG_INVALID;

    eng_surface* s = &g.surfaces[slot];
    if (s->handle) g.be->color_target_release(g.be->user, s->handle);
    COUNT_TICKS(target_ticks, c0_);
    s->location = location; s->offset = offset;
    s->w = want_w; s->h = want_h; s->fmt = want_fmt; s->aa_grid = aa_grid;
    s->handle = handle;
    s->color_serial = 0;
    s->color_written = 0;
    s->last_write = 0;
    s->ww_epoch = 0; s->ww_check_frame = 0; s->ww_stale = 0;   /* a new target: no verdict of the old one */
    s->copy_h = 0;
    s->synced_serial = 0;
    s->own_snap = 0; s->own_snap_of = 0; s->own_snap_at = 0;
    s->last_use = ++g.surf_serial;
    if (slot == g.n_surfaces) g.n_surfaces++;
    COUNT(color_targets, 1);
    g.addr_dirty = 1;
    g.bind_epoch++;
    { static u32 logs = 0;
      if (logs++ < 16)
        fprintf(stderr, "[rsx engine] surface %u:0x%08X %ux%u fmt %d%s\n",
                location, offset, want_w, want_h, (int)want_fmt,
                seed ? " (seeded from guest memory)" : ""); }
    return slot;
}

/* The colour targets SET_SURFACE_COLOR_TARGET names, as slots into
 * g.surfaces, with A first. One for an ordinary draw; an MRT set adds B, C
 * and D, each created at target A's size and format, which is the rule the
 * vtable path's target_for binds by. Resolution stops at the first member
 * that cannot be created, as that path stops at the first gap. Returns how
 * many were resolved, or 0. */
/* A 4x square multisampled surface (SURFACE_FORMAT antialias 4 or 5: 2x2
 * samples a pixel) is laid out in memory as a 1x surface twice as wide and
 * twice as high. A Crack in Time draws its half-resolution particles that
 * way: 480x352 at 4x straight over the 960x704 1x image (and its 960x704
 * depth), each particle pixel covering 2x2 -- the electric balls and blade
 * trails of the arena's Hydra, the Great Clock lizards' attacks... v70: such
 * a surface is the 1x one at twice the size, drawn at full resolution
 * (viewport and scissor scaled); before, it was a separate 480x352 image
 * that nothing read, and every particle drawn into it was lost (owner, v69).
 * The 2x1 mode of the scene itself follows the MSAA setting. Samples a pixel
 * as x | y << 8 (Rust: rsx::msaa). */
extern u32  rsx_msaa_grid(u32 surface_format);
extern int  rsx_msaa_new_frame(void);
extern int  rsx_msaa_resolves(u32 filter);
static u32 eng_aa_grid(void)
{
    return rsx_msaa_grid(rsx_dsp_reg(&g.rsx, 0x0208u));   /* SURFACE_FORMAT */
}
#define ENG_AA_X(grid) ((grid) & 0xFFu)
#define ENG_AA_Y(grid) ((grid) >> 8)

static u32 eng_current_target_set(const rsx_dsp_surface* sf, u32 slots[RSX_BE_MAX_COLOR_TARGETS])
{
    const u32 aa_grid = eng_aa_grid();
    const rsx_be_format fmt = rsx_draw_engine_surface_format(sf->color_format);
    u32 w = sf->clip_w * ENG_AA_X(aa_grid), h = sf->clip_h * ENG_AA_Y(aa_grid), n = 0;
    for (u32 of = 1; n < of; n++) {
        rsx_draw_target t;
        of = rsx_draw_engine_target(sf, n, &t);
        const u32 slot = eng_surface_get(t.location, t.offset, w, h, fmt, t.pitch, aa_grid);
        if (slot == ENG_INVALID) break;
        /* A set naming one buffer twice would attach the same target twice,
         * which no host API allows. */
        u32 k = 0;
        while (k < n && slots[k] != slot) k++;
        if (k < n) break;
        eng_surface* s = &g.surfaces[slot];
        s->pitch = t.pitch;
        s->rsx_fmt = t.rsx_fmt;
        s->raster = t.raster;
        s->copy_h = 0;                 /* drawn into: every row is the GPU's */
        slots[n] = slot;
        /* The others at A's size, which may be larger than the clip (see above): the
         * framebuffer takes A's extent, and every attachment must cover it. */
        w = s->w; h = s->h;
    }
    return n;
}

/* ---- coherence with guest memory around 2D transfers ------------------- */

/* Bytes per pixel of a surface a 2D transfer can touch: A8R8G8B8, and the
 * FP16 RGBA target an HDR pass renders into (Twisted Metal copies its bloom
 * out of one for the SPU post-FX). 0 for any other format. */
static u32 eng_transfer_bpp(rsx_be_format fmt)
{
    switch (fmt) {
    case RSX_BE_FMT_R8G8B8A8:      return 4u;
    case RSX_BE_FMT_R16G16B16A16F: return 8u;
    default:                       return 0u;
    }
}

/* The surface holding guest bytes [offset, offset + pitch * h). Only a surface
 * laid out with the transfer's own pitch qualifies: another pitch puts the
 * rows elsewhere. The CLOSEST base at or below the address wins: surfaces'
 * guest ranges overlap, and an FP16 target right after an RGBA8 one must not
 * resolve into the RGBA8 one's rows (rsx_live_draw.c's resolve takes the same
 * rule, and its comment records copying out of a stale surface at 0x0 before
 * it did). */
static u32 eng_surface_at(u32 location, u32 offset, u32 pitch)
{
    u32 best = ENG_INVALID;
    for (u32 i = 0; i < g.n_surfaces; i++) {
        const eng_surface* s = &g.surfaces[i];
        if (!s->handle || s->location != location || offset < s->offset) continue;
        const u32 bpp = eng_transfer_bpp(s->fmt);
        if (!bpp || s->pitch != pitch) continue;
        const u32 d = offset - s->offset;
        if (d / pitch >= s->h || d % pitch >= s->w * bpp) continue;
        if (best != ENG_INVALID && g.surfaces[best].offset > s->offset) continue;
        best = i;
    }
    return best;
}

void rsx_draw_engine_guest_read(u32 location, u32 offset, u32 pitch, u32 w, u32 h)
{
    if (!g.ready || !g.be->readback || !pitch || !w || !h) return;
    const u32 slot = eng_surface_at(location, offset, pitch);
    if (slot == ENG_INVALID) return;
    eng_surface* s = &g.surfaces[slot];
    if (s->synced_serial == s->last_write) return;    /* nothing drawn since guest memory last got it */
    const rsx_target_image im = eng_image(s);
    if (rsx_draw_engine_target_store_rect(g.be, &s_eng_mem, &im, offset, w, h) == RSX_STORED_ALL)
        s->synced_serial = s->last_write;
}

void rsx_draw_engine_guest_wrote(u32 location, u32 offset, u32 pitch, u32 w, u32 h)
{
    if (!g.ready || !g.be->color_target_write || !pitch || !w || !h) return;
    const u32 slot = eng_surface_at(location, offset, pitch);
    if (slot == ENG_INVALID) return;
    const rsx_target_image im = eng_image(&g.surfaces[slot]);
    rsx_draw_engine_target_load_rect(g.be, &s_eng_mem, &im, offset, w, h);
}

static u32 eng_current_surface(void)
{
    u32 slots[RSX_BE_MAX_COLOR_TARGETS];
    rsx_dsp_surface sf;
    rsx_dsp_get_surface(&g.rsx, &sf);
    return eng_current_target_set(&sf, slots) ? slots[0] : ENG_INVALID;
}

/* ---- per-zeta depth ------------------------------------------------------ */

/* One depth target per guest zeta address. Sharing a single resource across a
 * title's shadow, scene and post passes cross-contaminates later depth tests;
 * upstream's ef3271b records that as "the black player-character mass". */
static void eng_zdepth_extend(eng_zdepth* z, u32 rt_w, u32 rt_h)
{
    if (!rt_w) rt_w = g.width;
    if (!rt_h) rt_h = g.height;
}

static u32 eng_zdepth_get_alloc(u32 location, u32 offset, u32 rt_w, u32 rt_h);
/* The depth target for this zeta, remembering the area the pass renders:
 * the allocation is at least the canvas, and a reader samples the rendered
 * area in 0..1 -- A Crack in Time draws its scene at 960x704 into a depth
 * buffer the canvas makes 1280x720, and its 64x64 shadow maps likewise. */
static u32 eng_zdepth_get(u32 location, u32 offset, u32 rt_w, u32 rt_h)
{
    const u32 slot = eng_zdepth_get_alloc(location, offset, rt_w, rt_h);
    if (slot != ENG_INVALID) g.zdepths[slot].last_use = ++g.surf_serial;
    if (slot != ENG_INVALID && rt_w && rt_h) {
        eng_zdepth* z = &g.zdepths[slot];
        const u32 uw = rt_w < z->w ? rt_w : z->w, uh = rt_h < z->h ? rt_h : z->h;
        if (uw != z->used_w || uh != z->used_h) {   /* copies of the old area are stale */
            z->used_w = uw; z->used_h = uh;
            z->snapshot_valid = 0; z->as_color_valid = 0;
        }
    }
    return slot;
}

/* What the shadow maps drawn at their own scale (rsx_depth_target_scale) may
 * take together, each with its snapshot: a sixteenth of the card's video memory,
 * 192-512 MB (about 450 at 7 GB: Zolar's eight 512x512 maps fit); APH_SHADOW_MB
 * sets it. The small maps (under 512 a side) get half of that, so a crowd of
 * them cannot take the hero's and the sun's room.
 * A fight's shadow pool makes dozens of maps a frame. In the owner's v96 Valkyrie
 * fleet fight its 512x512 ones, 32 MB + 16 MB each at 4x, took the process to 7.9
 * GB of a 7 GB budget; every failed allocation then waited for the GPU, 100+ ms
 * frames. Past the cap, or while the card is short (g_rsx_vram_tight), a new map
 * is made one pixel wider: not a power of two, so the backend draws it at the
 * scene's scale, as before v96, and the engine's own accounting (which goes by
 * size) agrees. 1 if a w x h map fits beside the others (bar `skip`). */
static u64 eng_zdepth_bytes(const eng_zdepth* z);
volatile int g_rsx_vram_tight;
extern unsigned g_rsx_vram_budget_mb;
static int eng_shadow_room(u32 w, u32 h, u32 skip)
{
    if (g_rsx_vram_tight) return 0;
    static u64 cap;
    if (!cap) { const char* e = getenv("APH_SHADOW_MB"); const long v = e ? atol(e) : 0;
                u64 mb = v > 0 ? (u64)v : g_rsx_vram_budget_mb / 16u;
                if (v <= 0) { if (mb < 192u) mb = 192u; if (mb > 512u) mb = 512u; }
                cap = mb << 20; }
    const int small_ = w < 512u && h < 512u;
    const double sc = rsx_depth_target_scale(w, h);
    const u64 nb = (u64)((double)w * h * 12.0 * sc * sc);
    u64 all = nb, sm = small_ ? nb : 0;
    for (u32 i = 0; i < g.n_zdepths && all <= cap; i++) {
        const eng_zdepth* z = &g.zdepths[i];
        if (i == skip || !z->handle || rsx_depth_target_scale(z->w, z->h) == g_rsx_res_scale) continue;
        const u64 b = eng_zdepth_bytes(z);
        all += b;
        if (z->w < 512u && z->h < 512u) sm += b;
    }
    return all <= cap && (!small_ || sm <= cap / 2u);
}

static u32 eng_zdepth_get_alloc(u32 location, u32 offset, u32 rt_w, u32 rt_h)
{
    /* The attachment must cover the whole canvas: an early pass declaring a
     * smaller clip than the live viewport otherwise gets a target the host
     * API rejects when a later, larger pass binds it. */
    /* A small pass (a shadow map) gets its own size: a canvas-sized buffer
     * for each of a pool's dozens of maps was most of a gigabyte. */
    /* So does a shadow map the backend draws at its own scale
     * (rsx_depth_target_scale): A Crack in Time's 512x512 hero and sun maps
     * covered a quarter of the canvas and got canvas-sized (1280x720, not a
     * power of two), which kept them at the scene's scale. A later larger
     * pass at the address grows the buffer as for any other. */
    u32 want_w = rt_w, want_h = rt_h;
    /* Every shadow-map size, also where its scale happens to be the scene's. A 1024x1024
     * map from 2x up took the canvas rule below: 1280x1024 of depth, 163 MB at 4x, for each
     * of the pool's addresses. A broken crate or a crowd repacks the pool: over 7 GB within
     * seconds, on any card that had it, then failed allocations and every texture thrown out. */
    const int shadow_size = rt_w && rt_h && rsx_depth_target_is_map(rt_w, rt_h);
    /* A square map keeps its own size too, power of two or not (RACiT 0032c5f): Zolar
     * Forest's pool has 544x544 to 640x640 maps at addresses that move every frame, and the
     * canvas rule gave each address a canvas-sized buffer. RSX_ENG_Z_SQUARE=0: the canvas rule. */
    if (!rsx_depth_target_own_size(rt_w, rt_h) && (!rt_w || !rt_h || (u64)rt_w * rt_h * 4u >= (u64)g.width * g.height)) {
        want_w = rt_w > g.width ? rt_w : g.width;
        want_h = rt_h > g.height ? rt_h : g.height;
    }
    if (want_w > ENG_MAX_SURFACE_DIM || want_h > ENG_MAX_SURFACE_DIM)
        return ENG_INVALID;

    u32 slot = ENG_MAX_ZDEPTHS, shrink = 0;
    { const u32 i = eng_z_first(location, offset);
      if (i != ENG_INVALID) {
          eng_zdepth* z = &g.zdepths[i];
          /* The pool repacks: the address of the hero's 512x512 map is
           * drawn at 1024x512 once a few seconds into Zolar, and grown to
           * canvas size the buffer stayed at the scene's scale for the
           * session. A shadow pass takes it back to its own size once no pass
           * has needed more than the shadow passes there for ~2 s (a pass
           * that needs it every frame keeps it big: no churn). */
          if (shadow_size) {
              if (rt_w > z->sh_w) z->sh_w = rt_w;
              if (rt_h > z->sh_h) z->sh_h = rt_h;
          } else if (want_w > z->sh_w || want_h > z->sh_h) {
              z->big_frame = g.frames + 1u;
          }
          shrink = shadow_size && z->w >= want_w && z->h >= want_h &&
                   !rsx_depth_target_is_map(z->w, z->h) && rsx_depth_target_is_map(z->sh_w, z->sh_h) &&
                   g.frames + 1u - z->big_frame > 120u &&
                   (rsx_depth_target_scale(z->sh_w, z->sh_h) <= g_rsx_res_scale || eng_shadow_room(z->sh_w, z->sh_h, i));
          if (!shrink && z->w >= want_w && z->h >= want_h) { eng_zdepth_extend(z, rt_w, rt_h); return i; }
          slot = i;
          if (shrink) { want_w = z->sh_w; want_h = z->sh_h; }
          else {
              if (want_w < z->w) want_w = z->w;
              if (want_h < z->h) want_h = z->h;
          }
      } }
    /* Only where the scene's scale saves anything: at 4x it would cost more. */
    if (rsx_depth_target_scale(want_w, want_h) > g_rsx_res_scale && !eng_shadow_room(want_w, want_h, slot)) {
        static unsigned long long n; ++n;
        if (n <= 8 || (n & (n - 1)) == 0)
            fprintf(stderr, "[rsx engine] shadow maps past their memory cap: depth %u:0x%08X %ux%u made at the scene's scale (%llu so far)%c",
                    location, offset, want_w, want_h, n, 10);
        want_w++;
    }
    if (slot == ENG_MAX_ZDEPTHS) {
        if (g.n_zdepths < ENG_MAX_ZDEPTHS) {
            slot = g.n_zdepths;
        } else {
            slot = eng_zdepth_victim();
            if (slot == ENG_INVALID) {             /* least recently bound */
                slot = 0;
                for (u32 i = 1; i < g.n_zdepths; i++)
                    if (g.zdepths[i].last_use < g.zdepths[slot].last_use) slot = i;
            }
            { static u32 logs = 0; if (logs++ < 4)
                fprintf(stderr, "[rsx engine] depth list full: 0x%08X replaces 0x%08X%c",
                        offset, g.zdepths[slot].offset, 10); }
        }
    }

    const u64 c0_ = eng_ticks();
    const u32 handle = g.be->depth_target_create(g.be->user, want_w, want_h);
    if (!handle)
        return (slot < g.n_zdepths && g.zdepths[slot].handle) ? slot : ENG_INVALID;
    { static u32 logs;   /* which depth buffers a level makes, and at what scale */
      if (logs++ < 64)
          fprintf(stderr, "[rsx engine] depth %u:0x%08X %ux%u for a %ux%u pass, x%.2f%s%c", location, offset,
                  want_w, want_h, rt_w, rt_h, (double)rsx_depth_target_scale(want_w, want_h),
                  shrink ? " (back to its shadow maps' size)" : "", 10); }

    eng_zdepth* z = &g.zdepths[slot];
    /* A buffer remade at its own address after this frame wrote it: what was
     * drawn there is gone before anything later in the frame reads it. */
    if (z->handle && z->location == location && z->offset == offset && z->had_write && z->last_write > s_frame_serial) {
        static unsigned long long n; ++n;
        if (n <= 32 || (n & (n - 1)) == 0)
            fprintf(stderr, "[rsx engine] depth %u:0x%08X %ux%u (x%.2f) drawn this frame, remade %ux%u (x%.2f) for a %ux%u pass%s, frame %u (%llu so far)%c",
                    location, offset, z->w, z->h, (double)rsx_depth_target_scale(z->w, z->h), want_w, want_h,
                    (double)rsx_depth_target_scale(want_w, want_h), rt_w, rt_h, shrink ? " (back to its shadow maps' size)" : "",
                    g.frames, n, 10);
    }
    if (z->handle) g.be->depth_target_release(g.be->user, z->handle);
    /* Aphelion: the depth snapshot is owned by the backend (one per depth
     * object, reused), so it is not released here as upstream does. */
    if (z->dbz_copy && g.be->texture_release) g.be->texture_release(g.be->user, z->dbz_copy);
    z->dbz_copy = 0; z->dbz_w = z->dbz_h = 0; z->dbz_serial = 0;
    COUNT_TICKS(target_ticks, c0_); COUNT(depth_targets, 1);
    if (slot >= g.n_zdepths || z->location != location || z->offset != offset) {
        z->sh_w = shadow_size ? rt_w : 0; z->sh_h = shadow_size ? rt_h : 0;
        z->big_frame = shadow_size ? 0u : g.frames + 1u;
        z->bpp = 0;
    }
    z->location = location; z->offset = offset;
    z->w = want_w; z->h = want_h;
    z->handle = handle;
    z->snapshot = 0;
    z->cleared = 0;
    z->had_write = 0;
    z->last_write = 0;
    z->ww_epoch = 0; z->ww_check_frame = 0; z->ww_stale = 0;   /* a new buffer: no verdict of the old one */
    z->snapshot_valid = 0;
    z->depth_serial = 0;
    eng_zdepth_extend(z, rt_w, rt_h);
    if (z->as_color) g.be->color_target_release(g.be->user, z->as_color);
    z->as_color = 0;
    z->as_color_valid = 0;
    if (z->as_color_spare) g.be->color_target_release(g.be->user, z->as_color_spare);
    z->as_color_spare = 0;
    z->used_w = z->used_h = 0;
    z->last_use = ++g.surf_serial;
    if (slot == g.n_zdepths) g.n_zdepths++;
    g.addr_dirty = 1;
    g.bind_epoch++;
    return slot;
}

/* A depth target read back as a texture, but only once the pass has executed
 * a depth-WRITING draw: a write-enable bit alone does not prove the pass
 * produced a usable depth map, and a clear-only zeta falls through to guest
 * memory instead. */
/* tex_w x tex_h: the size the reader declares, when it is not the area the
 * pass drew (0 = that area). A swizzled shadow map drawn at 512x256 and read
 * as a 512x512 texture is its top half: stretching the drawn area over the
 * whole texture put every lookup on the wrong row. */
/* depth_reads_whole, asked once (it is fixed after the backend's init). */
static int eng_zreads_whole(void)
{
    static int on = -1;
    if (on < 0) on = g.be->depth_reads_whole && g.be->depth_reads_whole(g.be->user);
    return on;
}
/* may_whole: the caller reads only inside the drawn area and scales its reads by snap_sub,
 * so a partly drawn target may come back whole where the backend reads that in place
 * (depth_reads_whole). Samplers that clamp, wrap or filter at the drawn edge must not:
 * past it the image holds whatever an earlier, larger pass left there. */
static u32 eng_zdepth_snapshot_ex(u32 slot, u32 tex_w, u32 tex_h, int may_whole)
{
    eng_zdepth* z = &g.zdepths[slot];
    if (!z->handle || !z->had_write) return 0;
    const u32 uw = z->used_w ? z->used_w : z->w, uh = z->used_h ? z->used_h : z->h;
    if (!g.be->depth_snapshot_sized || (tex_w == uw && tex_h == uh)) tex_w = tex_h = 0;
    const int whole = may_whole && !tex_w && (uw != z->w || uh != z->h) && eng_zreads_whole();
    if (z->snapshot_valid && z->snapshot && z->snap_w == tex_w && z->snap_h == tex_h &&
        z->snap_whole == whole) return z->snapshot;
    if (!g.be->depth_snapshot) return 0;
    COUNT(depth_snapshots, 1);
    const u64 c0_ = eng_ticks();
    const u32 tex = (tex_w && tex_h)
        ? g.be->depth_snapshot_sized(g.be->user, z->handle, uw, uh, tex_w, tex_h)
        : g.be->depth_snapshot(g.be->user, z->handle, whole ? z->w : uw, whole ? z->h : uh);
    COUNT_TICKS(snapshot_ticks, c0_);
    if (!tex) return 0;
    /* RACiT: no release of the previous snapshot here (upstream ec5a7a6f):
     * the Vulkan backend owns one snapshot image per depth target and swaps
     * it with a spare, so the old handle is still its own. */
    z->snapshot = tex;
    z->snapshot_valid = 1;
    z->snap_w = tex_w; z->snap_h = tex_h;
    z->snap_whole = (u8)whole;
    z->snap_sub[0] = whole ? (float)uw / (float)z->w : 1.0f;
    z->snap_sub[1] = whole ? (float)uh / (float)z->h : 1.0f;
    return tex;
}

/* A depth buffer sampled with a COLOUR format reads its raw D24S8 words: in
 * A8R8G8B8, a = depth[23:16], r = depth[15:8], g = depth[7:0], b = stencil.
 * PS3 titles reconstruct depth that way -- A Crack in Time's blob shadows and
 * decals read the scene depth at 0x1380000 as ARGB8 to project onto the
 * ground. Its colour twin there is never written (the pass that fills the
 * depth masks colour off), so reading that gave depth 0 and every decal
 * painted its whole quad: the dark box around the player. Built on the GPU
 * from the depth snapshot by one full-screen draw, at most once per change.
 * The 24-bit value is rounded and capped, not "+ 0.5": in float, 1.0 x
 * 16777215 + 0.5 rounds up to 16777216 = 0x1000000, whose low 24 bits are 0 --
 * the far plane read as the nearest depth. A Crack in Time copies its scene
 * depth this way (pass b87682533c764a97 into 0x01380000) for every particle
 * and effect pass after it; over open sky (depth 1.0) the copy said 0, and
 * all of them failed their depth test there: the Aphelion's blaster bolts
 * were invisible until they flew in front of something. */
static const char* const kEngDepthAsColorPS =
"struct PSInput {\n"
"    float4 position : SV_POSITION; float4 col0 : COLOR0; float4 col1 : COLOR1;\n"
"    float4 fog : FOG;\n"
"    float4 tc0:TEXCOORD0; float4 tc1:TEXCOORD1; float4 tc2:TEXCOORD2; float4 tc3:TEXCOORD3;\n"
"    float4 tc4:TEXCOORD4; float4 tc5:TEXCOORD5; float4 tc6:TEXCOORD6; float4 tc7:TEXCOORD7;\n"
"};\n"
"Texture2D    rsx_tex[16] : register(t0);\n"
"SamplerState rsx_samp[16] : register(s0);\n"
"cbuffer PSConstants : register(b1) {\n"
"    float4 fp_constants[1];\n"
"    float4 fp_alpha;\n"
"};\n"
"float4 main(PSInput input) : SV_TARGET {\n"
"    float2 sz; rsx_tex[0].GetDimensions(sz.x, sz.y);\n"
"    float d = rsx_tex[0].Load(int3(int2(input.position.xy * fp_constants[0].xy * sz), 0)).r;\n"
"    uint z = min((uint)round(saturate(d) * 16777215.0), 16777215u);\n"
"    return float4((float)((z >> 8) & 255u), (float)(z & 255u), 0.0,\n"
"                  (float)((z >> 16) & 255u)) / 255.0;\n"
"}\n";

/* The fragment constant block last handed to the backend (rsx_draw_engine
 * draw path): an identical one is not sent again. Anything else that binds
 * fragment constants resets s_ps_last_n. */
static u8* s_ps_last; static u32 s_ps_last_n, s_ps_last_cap;
static u32 s_d2c_pipe;        /* 0 = not built yet, ENG_INVALID = failed */
/* Its vertex shader: kEngFixedVS's transform, but only ATTR0 declared. The
 * pass is fed one vertex slot (position), and a vertex input with no
 * attribute behind it is a Vulkan error (VUID-VkGraphicsPipelineCreateInfo-
 * Input-07904) that reads whatever the driver leaves there. */
static const char* const kEngDepthAsColorVS =
"struct VSInput { float4 a0:ATTR0; };\n"
"struct VSOutput {\n"
"    float4 pos:SV_Position; float4 col0:COLOR0; float4 col1:COLOR1;\n"
"    float4 fog:FOG;\n"
"    float4 t0:TEXCOORD0; float4 t1:TEXCOORD1; float4 t2:TEXCOORD2; float4 t3:TEXCOORD3;\n"
"    float4 t4:TEXCOORD4; float4 t5:TEXCOORD5; float4 t6:TEXCOORD6; float4 t7:TEXCOORD7;\n"
"};\n"
"cbuffer VPConst : register(b0) {\n"
"    float4 vp_c[512];\n"
"    float4 vp_posscale;\n"
"    float4 vp_posoffset;\n"
"};\n"
"VSOutput main(VSInput input) {\n"
"    float4 _p = float4(dot(vp_c[0], input.a0), dot(vp_c[1], input.a0),\n"
"                       dot(vp_c[2], input.a0), dot(vp_c[3], input.a0));\n"
"    float _m = dot(abs(vp_c[0]), 1.0) + dot(abs(vp_c[1]), 1.0)\n"
"             + dot(abs(vp_c[2]), 1.0) + dot(abs(vp_c[3]), 1.0);\n"
"    if (_m == 0.0) _p = input.a0;\n"
"    VSOutput Out;\n"
"    Out.pos = float4(_p.xyz * vp_posscale.xyz + _p.w * vp_posoffset.xyz, _p.w);\n"
"    Out.col0 = (float4)0; Out.col1 = float4(0,0,0,1); Out.fog = (float4)0;\n"
"    Out.t0 = (float4)0; Out.t1 = (float4)0; Out.t2 = (float4)0; Out.t3 = (float4)0;\n"
"    Out.t4 = (float4)0; Out.t5 = (float4)0; Out.t6 = (float4)0; Out.t7 = (float4)0;\n"
"    return Out;\n"
"}\n";
static const char* const kEngFixedVS;

static u32 eng_zdepth_as_color(u32 slot)
{
    eng_zdepth* z = &g.zdepths[slot];
    if (z->as_color_valid && z->as_color) return z->as_color;
    COUNT(depth_as_color, 1);
    /* Its Load reads exactly the texel under each pixel of the drawn area, so the
     * whole target serves (snap_sub, below). */
    const u32 snap = eng_zdepth_snapshot_ex(slot, 0, 0, 1);
    if (!snap) return 0;
    z = &g.zdepths[slot];
    const u32 cw = z->used_w ? z->used_w : z->w, ch = z->used_h ? z->used_h : z->h;
    if (z->as_color && (z->as_color_w != cw || z->as_color_h != ch)) {
        /* A depth buffer used at two sizes (a full and a half-size pass over
         * the same memory) alternates: keep the other size's target as a
         * spare instead of a release and a create each time. */
        const u32 sp = z->as_color_spare, sw = z->spare_w, sh = z->spare_h;
        z->as_color_spare = z->as_color; z->spare_w = z->as_color_w; z->spare_h = z->as_color_h;
        z->as_color = 0;
        if (sp && sw == cw && sh == ch) { z->as_color = sp; z->as_color_w = cw; z->as_color_h = ch; }
        else if (sp) g.be->color_target_release(g.be->user, sp);
    }
    if (!z->as_color) {
        z->as_color = g.be->color_target_create(g.be->user, RSX_BE_FMT_R8G8B8A8, cw, ch, NULL, 0);
        if (!z->as_color) return 0;
        z->as_color_w = cw; z->as_color_h = ch;
    }
    rsx_vertex_layout_plan lp;
    rsx_vertex_layout_plan_init(&lp, 1u);
    rsx_be_render_state rs;
    memset(&rs, 0, sizeof rs);
    rs.color_mask = 0x01010101u;
    if (!s_d2c_pipe) {
        s_d2c_pipe = g.be->pipeline_create(g.be->user, kEngDepthAsColorVS, kEngDepthAsColorPS, &rs, &lp,
                                           lp.stride, RSX_BE_FMT_R8G8B8A8, 1u);
        if (!s_d2c_pipe) {
            s_d2c_pipe = ENG_INVALID;
            fprintf(stderr, "[rsx engine] depth-as-colour pipeline FAILED; such reads stay guest memory%c", 10);
        }
    }
    if (s_d2c_pipe == ENG_INVALID) return 0;

    static u8 vcb[ENG_VP_CB_BYTES];
    { const float one[4] = { 1, 1, 1, 0 };
      memcpy(vcb + RSX_DSP_NUM_CONSTANTS * 16u, one, sizeof one); }
    /* One over the target's size in the backend's pixels: the shader reads
     * the snapshot texel under each pixel at whatever scale the snapshot is
     * (a shadow map's is not the scene's: rsx_depth_target_scale). */
    const float rx_ = g_rsx_res_scale_x, ry_ = g_rsx_res_scale_y;
    const float tw_ = rx_ == 1.0f ? (float)cw : (float)(u32)((float)cw * rx_ + 0.5f);
    const float th_ = ry_ == 1.0f ? (float)ch : (float)(u32)((float)ch * ry_ + 0.5f);
    /* A whole-target snapshot of a partly drawn depth: the drawn area is snap_sub of it. */
    const float pcb[8] = { z->snap_sub[0] / tw_, z->snap_sub[1] / th_, 0, 0, 0, 0, 0, 0 };
    u32 tex[RSX_BE_MAX_TEXTURES];
    rsx_be_sampler_desc smp[RSX_BE_MAX_TEXTURES];
    u32 vtex[RSX_BE_MAX_VERTEX_TEXTURES];
    rsx_be_sampler_desc vsmp[RSX_BE_MAX_VERTEX_TEXTURES];
    memset(tex, 0, sizeof tex); memset(smp, 0, sizeof smp);
    memset(vtex, 0, sizeof vtex); memset(vsmp, 0, sizeof vsmp);
    tex[0] = snap;
    static const float quad[6][4] = {
        { -1, -1, 0, 1 }, { 1, -1, 0, 1 }, { 1, 1, 0, 1 },
        { -1, -1, 0, 1 }, { 1, 1, 0, 1 }, { -1, 1, 0, 1 } };
    g.be->bind_targets(g.be->user, &z->as_color, 1, 0);
    g.be->bind_pipeline(g.be->user, s_d2c_pipe);
    g.be->bind_vs_constants(g.be->user, vcb, ENG_VP_CB_BYTES);
    s_vp_cb_bound = vcb;
    g.be->bind_ps_constants(g.be->user, pcb, sizeof pcb);
    s_ps_last_n = 0;
    g.be->bind_textures(g.be->user, tex, smp, 1u);
    g.be->bind_vertex_textures(g.be->user, vtex, vsmp, 0u);
    g.be->set_viewport(g.be->user, 0.0f, 0.0f, (float)cw, (float)ch);
    g.be->set_scissor(g.be->user, 0, 0, cw, ch);
    g.be->set_stencil_ref(g.be->user, 0);
    g.be->draw(g.be->user, RSX_TOPOLOGY_TRIANGLES, quad, 6, 16, NULL, 0);
    z->as_color_valid = 1;
    return z->as_color;
}

/* ---- textures ------------------------------------------------------------ */

static rsx_be_format eng_texfmt(rsx_texfmt f)
{
    switch (f) {
    case RSX_TEXFMT_R8:              return RSX_BE_FMT_R8;
    case RSX_TEXFMT_R8G8:            return RSX_BE_FMT_R8G8;
    case RSX_TEXFMT_R8G8B8A8:        return RSX_BE_FMT_R8G8B8A8;
    case RSX_TEXFMT_BC1:             return RSX_BE_FMT_BC1;
    case RSX_TEXFMT_BC2:             return RSX_BE_FMT_BC2;
    case RSX_TEXFMT_BC3:             return RSX_BE_FMT_BC3;
    case RSX_TEXFMT_R16:             return RSX_BE_FMT_R16;
    case RSX_TEXFMT_R16G16:          return RSX_BE_FMT_R16G16;
    case RSX_TEXFMT_R16G16F:         return RSX_BE_FMT_R16G16F;
    case RSX_TEXFMT_R16G16B16A16F:   return RSX_BE_FMT_R16G16B16A16F;
    case RSX_TEXFMT_R32F:            return RSX_BE_FMT_R32F;
    case RSX_TEXFMT_R32G32B32A32F:   return RSX_BE_FMT_R32G32B32A32F;
    default:                         return RSX_BE_FMT_R8;
    }
}

/* One hash per cached texture per presented frame. Word-at-a-time FNV over
 * the whole span is deliberately cheap: this is a mutation detector, not a
 * content id. */
static u64 eng_texture_content_hash(u32 location, u32 offset, u32 span,
                                    int* readable)
{
    /* in tiled main memory, every byte the texture's texels are stored in */
    if (rsx_tiling_active()) rsx_tiling_footprint(location, offset, span, &offset, &span);
    const u8* src = span ? eng_guest_ptr(NULL, location, offset, span) : NULL;
    if (!src) { *readable = 0; return 0; }
    const u64 t0 = eng_ticks();
    const u64 hash = rsx_draw_engine_hash_content(src, span, 0x746578ull);
    COUNT_TICKS(tex_hash_ticks, t0);
    COUNT(tex_hash_bytes, span); COUNT(tex_hashes, 1);
    *readable = 1;
    return hash;
}

/* The cheap per-frame change check: 64 bytes out of every 2 KB, plus the
 * last 64. A rewrite of the whole texture (a video frame, a UI redraw, a
 * streamed replacement) changes it at once; a small write between the
 * sampled blocks is left to the full hash, which every texture still gets
 * every ENG_TEXHASH_FULL_EVERY frames. */
#define ENG_TEXHASH_STRIDE      2048u
#define ENG_TEXHASH_FULL_EVERY  8u          /* a power of two */
#define ENG_TEXHASH_SMALL       16384u      /* at or below: full every frame */
/* Rust: perihelion-runtime rsx::texture::sparse_hash (rsx::ffi), stride ENG_TEXHASH_STRIDE. */
extern u64 rsx_texture_sparse_hash(const u8* src, u32 span);
static u64 eng_texture_sparse_hash(u32 location, u32 offset, u32 span,
                                   int* readable)
{
    if (rsx_tiling_active()) rsx_tiling_footprint(location, offset, span, &offset, &span);
    const u8* src = span ? eng_guest_ptr(NULL, location, offset, span) : NULL;
    if (!src) { *readable = 0; return 0; }
    *readable = 1;
    return rsx_texture_sparse_hash(src, span);
}

/* Whether a cached texture gets the full hash at this use: always when it
 * is small or under PS3RECOMP_ENG_TEXHASH_FULL=1 (the old behaviour, read
 * at engine init), otherwise once ENG_TEXHASH_FULL_EVERY frames have passed
 * since its last one. New entries start staggered by slot, so the full
 * hashes of a scene's textures spread over the frames instead of landing on
 * the same one. */
static int s_texhash_full_always;
static int eng_texture_full_rehash(u32 span, u32 last_full_frame)
{
    return s_texhash_full_always || span <= ENG_TEXHASH_SMALL ||
           (u32)(g.frames - last_full_frame) >= ENG_TEXHASH_FULL_EVERY;
}

static int eng_staging_reserve(u32 bytes)
{
    if (g.tex_staging_cap >= bytes) return 1;
    u8* n = (u8*)realloc(g.tex_staging, bytes);
    if (!n) return 0;
    g.tex_staging = n;
    g.tex_staging_cap = bytes;
    return 1;
}

/* Decode a guest texture out of guest memory and hand every face and level to
 * the backend. Returns the backend handle, or 0. */
/* Texture (re)uploads from guest memory; a movie re-uploads its planes every
 * frame, so this over the stats window is the movie's real frame rate. */
volatile unsigned long g_eng_tex_uploads, g_eng_tex_upload_bytes;
/* Texture quality (APH_TEX_QUALITY: high = as the game ships, medium,
 * low; read at start): how many of a texture's top mip levels to leave out.
 * Only textures that carry a mip chain -- scenery, characters, effects, the
 * ones the game itself shows smaller with distance -- and only while the
 * level kept is at least 128 (medium) or 64 (low) texels on its short side.
 * The HUD, fonts and menus have no mip chain and stay sharp; the art is the
 * game's own, read from its smaller levels, as the PS3 shows it from further
 * away. Medium is a quarter of the texture memory and upload work, low a
 * sixteenth. */
static u32 eng_tex_skip_levels(u32 w, u32 h, u32 nlv)
{
    static int q = -1;
    if (q < 0) {
        const char* e = getenv("APH_TEX_QUALITY");
        q = e && (!strcmp(e, "low") || !strcmp(e, "0")) ? 2 : e && (!strcmp(e, "medium") || !strcmp(e, "1")) ? 1 : 0;
        if (q) fprintf(stderr, "[rsx engine] texture quality %s: mip-mapped textures from level %d%c", q == 2 ? "low" : "medium", q, 10);
    }
    if (!q || nlv < 2) return 0;
    const u32 floor_ = q == 2 ? 64u : 128u;
    u32 k = 0;
    while (k < (u32)q && k + 1u < nlv && (w >> (k + 1u)) >= floor_ && (h >> (k + 1u)) >= floor_) k++;
    return k;
}
/* A texture whose every channel the unit reads signed (TEXTURE_FILTER
 * [28:31] = 0xF) in a plain 8-bit format is kept in the cache as offset
 * binary, each byte XOR 0x80: the sampler then filters values in their
 * signed order and the shader's decode is linear (rsx_texmode, fp_texp .w
 * bit 5). Read as raw unorm and sign-extended after filtering, two texels
 * either side of zero (0x02 and 0xFE: +0.016 and -0.016) blend to 0x80,
 * -1.0 -- A Crack in Time's water normals came out as a field of
 * full-strength spikes wherever a wave slope crossed zero. The flag rides in
 * the cache key's remap word, bit 30 (the crossbar uses the low 16). */
#define ENG_REMAP_SIGNED_STORE (1u << 30)
static int eng_dyn_tex(void);
/* Only with the dynamic texture modes (the default): RSX_FP_DYNAMIC_TEX=0
 * bakes the modes into the programs, which do not decode signed channels. */
static int eng_signed_store_ok(const rsx_dsp_texture* t)
{
    const u32 base = t->format & 0x9Fu;
    return ((t->filter >> 28) & 0xFu) == 0xFu && (base == 0x85u || base == 0x8Bu) && !t->cubemap &&
           eng_dyn_tex();
}
float rsx_fp_texp_w(u32 low, int msdf, int layered);   /* Rust: crates/runtime rsx::fp_texmode */
static u32 s_tex_sstore;   /* units bound from the cache in that form (fp_texp .w bit 5) */

/* A 3D texture (FORMAT dimension 3) laid out linearly (format bit 0x20):
 * its slices follow one another in memory, pitch * height bytes each, so it
 * decodes as one 2D image `depth` slices tall and the program's rsx_tex3d
 * picks slices out of it (rsx_fp_tex3d_mask). Swizzled 3D textures
 * interleave their slices and are still read as their first slice. */
static int eng_tex3d_ok(const rsx_dsp_texture* t)
{
    return t->enabled && rsx_tex3d_stackable(t->dimension, t->depth, t->format, t->cubemap, t->width, t->height,
                                             eng_dyn_tex());
}
static u32 eng_tex3d_mask(void)
{
    u32 mask = 0;
    for (u32 u = 0; u < RSX_DSP_NUM_TEXTURES && u < 16u; u++) {
        rsx_dsp_texture t;
        rsx_dsp_get_texture(&g.rsx, u, &t);
        if (eng_tex3d_ok(&t)) mask |= 1u << u;
        if (t.enabled && t.dimension == 3u) {   /* each distinct one, a few times */
            static u32 seen[16]; static u32 ns;
            const u32 k = t.offset ^ (t.depth << 20) ^ (t.format << 8);
            u32 i = 0; while (i < ns && seen[i] != k) i++;
            if (i == ns && ns < 16u) { seen[ns++] = k;
                fprintf(stderr, "[rsx engine] 3D texture on unit %u: %u:0x%08X %ux%ux%u pitch %u fmt 0x%02X wrap %08X filter %08X border %08X -> %s%c",
                        u, t.location, t.offset, t.width, t.height, t.depth, t.pitch, t.format, t.wrap, t.filter, t.border_color,
                        eng_tex3d_ok(&t) ? "stacked slices" : "first slice only (swizzled or dynamic modes off)", 10); }
        }
    }
    return mask;
}

/* rsx_draw_engine_set_texture_replace and _replace2: the game's hooks, and the
 * images made from them (an `into` refresh of one of them makes a fresh image
 * instead, since it has the replacement's format and size, not the guest's).
 * Which images are replacements, how many may be (RSX_TEX_REPLACE_MAX), which
 * formats the backend takes and where each mip level sits are Rust
 * (perihelion-runtime rsx::texreplace). The hooks are set from any thread
 * (release) and read by the RSX thread (acquire). */
static rsx_tex_replace_fn s_tex_replace;
static rsx_tex_replace2_fn s_tex_replace2;
/* The replaced images that are MSDFs (RSX_TEX_REPLACE_MSDF): fp_texp .w bit 24
 * for a unit bound to one; layered ones (RSX_TEX_REPLACE_LAYERED) bit 26. Both
 * stand for the texture as the game shows it (a texture pack's image is the
 * dump's, its crossbar applied), so they are bound through an identity view: a
 * one-channel font (B8) through its own view put the MSDF's red in every
 * channel and its glyphs drew as blocks. A HUD has a handful; later ones stay
 * bitmaps. */
static u32 s_tex_msdf_h[64];
static u8  s_tex_msdf_layered[64];
static u32 s_tex_n_msdf;
static u32 s_tex_msdf, s_tex_layered;   /* the units this draw bound to one */
/* 0 not an MSDF, else 1 + its index. */
static u32 eng_tex_is_msdf(u32 handle)
{
    for (u32 i = 0; i < s_tex_n_msdf; i++)
        if (s_tex_msdf_h[i] == handle) return i + 1u;
    return 0;
}
void rsx_draw_engine_set_texture_replace(rsx_tex_replace_fn fn) { __atomic_store_n(&s_tex_replace, fn, __ATOMIC_RELEASE); }
void rsx_draw_engine_set_texture_replace2(rsx_tex_replace2_fn fn) { __atomic_store_n(&s_tex_replace2, fn, __ATOMIC_RELEASE); }
static rsx_tex_maps_fn s_tex_maps;
void rsx_draw_engine_set_texture_maps(rsx_tex_maps_fn fn) { __atomic_store_n(&s_tex_maps, fn, __ATOMIC_RELEASE); }
typedef struct { u32 w, h, row_bytes, rows; u64 offset; } rsx_texrep_level_t;
int rsx_texrep_level(u32 fmt, u32 w, u32 h, u32 level, rsx_texrep_level_t* out);
int rsx_texrep_room(void);
int rsx_texrep_add(u32 handle);
int rsx_texrep_has(u32 handle);
void rsx_texrep_remove(u32 handle);
int rsx_texrep_set_maps(u32 handle, const u32* maps);
int rsx_texrep_take_maps(u32 handle, u32* out);
u32 rsx_texrep_formats(void);
/* perihelion-runtime rsx::texreplace's FMT_* are these ordinals. */
_Static_assert(RSX_BE_FMT_R8G8B8A8 == 3 && RSX_BE_FMT_BC1 == 4 && RSX_BE_FMT_BC2 == 5 &&
               RSX_BE_FMT_BC3 == 6 && RSX_BE_FMT_BC5 == 13 && RSX_BE_FMT_BC7 == 14 &&
               RSX_BE_FMT_ASTC_4X4 == 15 && RSX_BE_FMT_BC4 == 16,
               "texreplace.rs FMT_* ordinals");
void rsx_texrep_set_formats(u32 mask);
/* The formats a replacement may come in: each compressed one the backend
 * creates a 4x4 image of, probed once (RSX thread). */
static u32 eng_texrep_formats(void)
{
    const u32 have = rsx_texrep_formats();
    if (have) return have & ~(1u << 31);
    static const rsx_be_format probe[] = { RSX_BE_FMT_BC1, RSX_BE_FMT_BC2, RSX_BE_FMT_BC3,
                                           RSX_BE_FMT_BC5, RSX_BE_FMT_BC7, RSX_BE_FMT_ASTC_4X4,
                                           RSX_BE_FMT_BC4 };
    u32 mask = 0;
    for (u32 i = 0; i < sizeof probe / sizeof probe[0]; i++) {
        const u32 t = g.be->texture_create(g.be->user, probe[i], 4, 4, 1, 1, 0, 0);
        if (t) { mask |= 1u << probe[i]; g.be->texture_release(g.be->user, t); }
    }
    rsx_texrep_set_formats(mask);
    return rsx_texrep_formats() & ~(1u << 31);
}
/* A replace2 image as a backend texture, every level uploaded; 0 when its
 * format wasn't offered, its levels don't fit its bytes, or creation fails. */
static u32 eng_texrep_image(const rsx_tex_image* im, u32 remap, u32 rsx_fmt)
{
    if (!im->data || !im->levels || im->levels > 16u || im->fmt > 31u ||
        !(eng_texrep_formats() & (1u << im->fmt)))
        return 0;
    rsx_texrep_level_t last;
    if (!rsx_texrep_level(im->fmt, im->w, im->h, im->levels - 1u, &last) ||
        last.offset + (u64)last.row_bytes * last.rows > im->len)
        return 0;
    const u32 rep = g.be->texture_create(g.be->user, (rsx_be_format)im->fmt, im->w, im->h,
                                         im->levels, 1, remap, rsx_fmt);
    if (!rep) return 0;
    for (u32 l = 0; l < im->levels; l++) {
        rsx_texrep_level_t lv;
        rsx_texrep_level(im->fmt, im->w, im->h, l, &lv);
        g.be->texture_upload(g.be->user, rep, 0, l, lv.w, lv.h,
                             (const u8*)im->data + lv.offset, lv.row_bytes, lv.rows);
    }
    return rep;
}
/* The replacement itself, recorded as one; with its material maps when the
 * maps hook has any (each its own image, read through the identity crossbar:
 * the guest's swizzle is the albedo's, not theirs). `rsx_fmt` is what the image is
 * drawn as (0x85 for MSDF and layered ones); the maps hook is asked with the guest's
 * `guest_fmt`, the same arguments replace2 was, so a pack keyed on it finds them. */
static u32 eng_texrep_create(const rsx_tex_image* im, u32 remap, u32 rsx_fmt, u32 guest_fmt,
                             u64 hash, u32 w, u32 h, u32 levels)
{
    const u32 rep = eng_texrep_image(im, remap, rsx_fmt);
    if (!rep) return 0;
    rsx_texrep_add(rep);
    const rsx_tex_maps_fn maps = __atomic_load_n(&s_tex_maps, __ATOMIC_ACQUIRE);
    if (maps && g.be->texture_maps && rsx_texrep_has(rep)) {
        rsx_tex_image mi[3];
        memset(mi, 0, sizeof mi);
        const u32 have = maps(hash, guest_fmt, w, h, levels, eng_texrep_formats(), mi);
        u32 mh[3] = { 0, 0, 0 };
        for (u32 i = 0; i < 3; i++)
            if ((have >> i) & 1u) mh[i] = eng_texrep_image(&mi[i], 0xAAE4u, 0x88u);
        if (!(mh[0] | mh[1] | mh[2])) return rep;
        if (g.be->texture_maps && rsx_texrep_set_maps(rep, mh)) g.be->texture_maps(g.be->user, rep, mh);
        else for (u32 i = 0; i < 3; i++) if (mh[i]) g.be->texture_release(g.be->user, mh[i]);
    }
    return rep;
}
/* Creates a replace2 image (including MSDF/layered tracking and material maps);
 * 0 when unusable or creation fails. `remap` is already masked to the low 16 bits. */
static u32 eng_texrep_apply(const rsx_tex_image* im, u32 remap, u32 fmt, u64 hash,
                            u32 w, u32 h, u32 levels)
{
    /* An MSDF or layered image: the dynamic modes' decode, a place in
     * the list, and an identity view (as the RGBA8 hook). */
    const int layered = (im->flags & RSX_TEX_REPLACE_LAYERED) != 0u;
    const int msdf = (im->flags & (RSX_TEX_REPLACE_MSDF | RSX_TEX_REPLACE_LAYERED)) != 0u;
    const int take = !msdf || (eng_dyn_tex() && s_tex_n_msdf < 64u && im->fmt == RSX_BE_FMT_R8G8B8A8);
    const u32 rep = take ? eng_texrep_create(im, msdf ? 0xAAE4u : remap, msdf ? 0x85u : fmt, fmt,
                                             hash, w, h, levels) : 0u;
    if (rep && msdf) {
        s_tex_msdf_layered[s_tex_n_msdf] = (u8)layered;
        s_tex_msdf_h[s_tex_n_msdf++] = rep;
    }
    return rep;
}
/* Set by eng_texture_upload when replace2 answers RSX_TEX_REPLACE_PENDING so
 * eng_texture_slot_core records the cache entry for frame-end re-asking. */
static int s_tex_upload_pending;
static u64 s_tex_upload_pending_hash;
/* Releases a texture cache image, forgetting it as a replacement first (its
 * handle can come back for a guest texture), and its material maps. */
static struct { u32 handle; u64 hash; } s_tex_hash_of[4096];
static void eng_tex_release(u32 handle)
{
    u32 mh[3];
    if (rsx_texrep_take_maps(handle, mh))
        for (u32 i = 0; i < 3; i++) if (mh[i]) g.be->texture_release(g.be->user, mh[i]);
    rsx_texrep_remove(handle);
    /* Its content hash goes too: the handle can come back for another texture. */
    if (s_tex_hash_of[handle & 4095u].handle == handle) s_tex_hash_of[handle & 4095u].handle = 0;
    for (u32 i = 0; i < s_tex_n_msdf; i++)
        if (s_tex_msdf_h[i] == handle) {
            s_tex_n_msdf--;
            s_tex_msdf_h[i] = s_tex_msdf_h[s_tex_n_msdf]; s_tex_msdf_layered[i] = s_tex_msdf_layered[s_tex_n_msdf];
            break;
        }
    g.be->texture_release(g.be->user, handle);
}
/* rsx_draw_engine_set_texture_dump: same ordering as the replace hook. */
static rsx_tex_dump_fn s_tex_dump;
/* While a dump is set: each texture handle's content hash, for the draw observer
 * (s_tex_hash_of, above eng_tex_release). */
static u64 s_tex_hash_new;   /* the texture being created's, else 0 */
static u32 eng_tex_hash_note(u32 handle)
{
    /* Written even without a hash (0, unknown), so a reused handle never keeps the
     * texture before's. */
    if (handle) {
        s_tex_hash_of[handle & 4095u].handle = handle;
        s_tex_hash_of[handle & 4095u].hash = s_tex_hash_new;
    }
    return handle;
}
static u64 eng_tex_hash_find(u32 handle)
{
    return s_tex_hash_of[handle & 4095u].handle == handle ? s_tex_hash_of[handle & 4095u].hash : 0u;
}
void rsx_draw_engine_set_texture_dump(rsx_tex_dump_fn fn) { __atomic_store_n(&s_tex_dump, fn, __ATOMIC_RELEASE); }
/* rsx_draw_engine_set_draw_observer: set from any thread (release), read per
 * draw by the RSX thread (acquire). */
static rsx_draw_observer_fn s_draw_observer;
/* rsx_draw_engine_set_backend_wrap: set from any thread (release), taken by eng_present. */
static rsx_backend_wrap_fn s_be_wrap;
void rsx_draw_engine_set_backend_wrap(rsx_backend_wrap_fn fn) { __atomic_store_n(&s_be_wrap, fn, __ATOMIC_RELEASE); }
/* crates/mesh/src/hook.rs wraps these slots by index, besides the ones geometry.rs checks
 * below (a platform backend with slots of its own is not wrapped). */
#if !defined(__ANDROID__)
_Static_assert(offsetof(rsx_draw_backend, shutdown) / sizeof(void*) == 2 &&
               offsetof(rsx_draw_backend, geom_upload) / sizeof(void*) == 35 &&
               offsetof(rsx_draw_backend, geom_release) / sizeof(void*) == 36 &&
               offsetof(rsx_draw_backend, geom_failed) / sizeof(void*) == 53 &&
               offsetof(rsx_draw_backend, geom_reset) / sizeof(void*) == 54, "hook.rs slot indices");
#endif
void rsx_draw_engine_set_draw_observer(rsx_draw_observer_fn fn) { __atomic_store_n(&s_draw_observer, fn, __ATOMIC_RELEASE); }
/* rsx_draw_engine_set_ps_replace: set from any thread (release), read by the
 * RSX thread at pipeline creation (acquire). */
static rsx_ps_replace_fn s_ps_replace;
void rsx_draw_engine_set_ps_replace(rsx_ps_replace_fn fn) { __atomic_store_n(&s_ps_replace, fn, __ATOMIC_RELEASE); }
static u64 s_ps_salt;
static rsx_vs_replace_fn s_vs_replace;
void rsx_draw_engine_set_vs_replace(rsx_vs_replace_fn fn) { __atomic_store_n(&s_vs_replace, fn, __ATOMIC_RELEASE); }
/* rsx_draw_engine_set_wind: the two floats' bits, written and read whole. */
static u32 s_wind_time, s_wind_strength;
void rsx_draw_engine_set_wind(float time, float strength) {
    u32 t, s; memcpy(&t, &time, 4); memcpy(&s, &strength, 4);
    __atomic_store_n(&s_wind_time, t, __ATOMIC_RELAXED); __atomic_store_n(&s_wind_strength, s, __ATOMIC_RELAXED); }
void rsx_draw_engine_set_ps_salt(u64 salt) { __atomic_store_n(&s_ps_salt, salt, __ATOMIC_RELAXED); }
/* The salt in the key of the pipeline being built (RSX thread): a replacement hook picks the
* text that key stands for, even when the salt changed since the key was made. */
static u64 s_key_salt;
u64 rsx_draw_engine_ps_salt_building(void) { return s_key_salt; }
/* 0 when the backend can't let pixel shaders write buffers: a replacement that writes the
* flash lights is not used then (the game's program runs). */
int rsx_draw_engine_fx_lights_ok = 1;
/* rsx_draw_engine_set_fx_params and the copy the draws take: perihelion-runtime
 * (rsx/fx_params.rs). */
void rsx_fx_params_copy(float* out);
/* Whether the pipeline in use reads rsx_fx_params (eng_pipeline_get sets it). */
static u8 s_pipe_fxp;
/* The pipeline in use's wind bits (eng_pipeline_get sets them). Which vertex arrays sway
 * (marked by a marking pipeline or by rsx_draw_engine_wind_mark) is Perihelion
 * rsx/wind_set.rs: the vp_posscale.w word of a draw of array `a` (0: the wind is off) at
 * `strength` (float bits), 0 for no sway. Weak, so the engine links without the runtime
 * crate; absent, nothing sways. RSX thread only. */
static u8 s_pipe_wind;
extern u32 rsx_wind_draw(u32 a, u8 bits, u32 strength) __attribute__((weak));
static u64 eng_texture_content_hash(u32 location, u32 offset, u32 span, int* readable);
/* Perihelion rt/material.rs, weak so the engine links without the runtime crate. */
extern int  ph_rt_enabled(void) __attribute__((weak));
extern int  ph_rt_tex_wants_hash(void) __attribute__((weak));
extern void ph_rt_tex_note(u32 handle, u64 hash, u32 fmt, u32 w, u32 h, u32 bfmt, const void* data,
                           u32 lw, u32 row_bytes, u32 rows) __attribute__((weak));

/* `depth`: slices of a 3D texture (1 otherwise); a volume goes up as one
 * through texture_create_3d where the backend has it (upstream), else as
 * before. `into`, when nonzero, is an existing 2D texture of exactly this key
 * to rewrite instead of creating one. */
static u32 eng_texture_upload(u32 location, u32 offset, u32 fmt, u32 w, u32 h,
                              u32 levels, u32 pitch, int cube, u32 remap, u32 depth, u32 into)
{
    s_tex_upload_pending = 0;
    s_tex_upload_pending_hash = 0;
    const int signed_store = (remap & ENG_REMAP_SIGNED_STORE) != 0;
    remap &= 0xFFFFu;
    rsx_tex_level lv[RSX_MAX_TEXTURE_LEVELS];
    const u32 nlv = rsx_texture_mip_chain(fmt, w, h, levels, pitch, lv);
    if (!nlv || !lv[0].tl.face_bytes) return 0;
    /* A volume: every slice of every level decoded and uploaded on its own.
     * inFAMOUS 2's occlusion volumes read an 8x8x8 cone LUT; uploaded as its
     * first slice and sampled in 2D it darkened whole boxes round every prop.
     * A DXT volume too: a retail title's explosion smoke is a 256x256x16 DXT5
     * animation, and its first 64 KB read as one 2D image (four slices'
     * blocks interleaved) drew dark squares where the smoke was. */
    if (!into && depth > 1 && !cube && g.be->texture_create_3d && g.be->texture_upload_3d &&
        (lv[0].tl.compressed || lv[0].tl.bytes_per_texel)) {
        const u32 span = rsx_draw_engine_texture_span(fmt, w, h, levels, pitch, 0, depth);
        const u8* src = eng_guest_linear(location, offset, span);
        if (!src) return 0;
        const u32 handle = g.be->texture_create_3d(g.be->user, eng_texfmt(lv[0].tl.fmt),
                                                   w, h, depth, nlv, remap, fmt);
        if (!handle) return 0;
        const u8* level_src = src;
        u32 d = depth;
        for (u32 m = 0; m < nlv; m++) {
            const rsx_tex_layout* tl = &lv[m].tl;
            if (!eng_staging_reserve(tl->dst_row_bytes * tl->rows)) {
                g.be->texture_release(g.be->user, handle);
                return 0;
            }
            for (u32 z = 0; z < d; z++) {
                rsx_draw_engine_texture_slice(&lv[m], d, z, level_src, signed_store, g.tex_staging);
                g.be->texture_upload_3d(g.be->user, handle, z, m, lv[m].w, lv[m].h,
                                        g.tex_staging, tl->dst_row_bytes);
            }
            level_src += rsx_draw_engine_level_bytes(&lv[m], d);
            if (d > 1) d >>= 1;
        }
        return handle;
    }
    const u32 faces = cube ? 6u : 1u;
    const u32 face_stride = cube
        ? rsx_texture_cube_face_stride(fmt, w, h, levels, pitch) : 0u;
    const u32 span = rsx_draw_engine_texture_span(fmt, w, h, levels, pitch, cube, 1u);
    const u8* src = eng_guest_linear(location, offset, span);
    if (!src) return 0;
    g_eng_tex_uploads++; g_eng_tex_upload_bytes += span;

    if (into && rsx_texrep_has(into)) into = 0;
    /* A texture pack's image for this one (rsx_draw_engine_set_texture_replace2,
     * else rsx_draw_engine_set_texture_replace). */
    const rsx_tex_replace_fn replace = __atomic_load_n(&s_tex_replace, __ATOMIC_ACQUIRE);
    const rsx_tex_replace2_fn replace2 = __atomic_load_n(&s_tex_replace2, __ATOMIC_ACQUIRE);
    /* rsx_draw_engine_set_texture_dump: the same textures, with their bytes. */
    const rsx_tex_dump_fn dump = __atomic_load_n(&s_tex_dump, __ATOMIC_ACQUIRE);
    const int ask = (replace || replace2) && rsx_texrep_room();
    s_tex_hash_new = 0;
    if ((dump || ask) && faces == 1u) {
        int rd = 0;
        const u64 hash = eng_texture_content_hash(location, offset, span, &rd);
        if (dump && rd) { dump(hash, fmt, w, h, pitch, remap, src, (size_t)span); s_tex_hash_new = hash; }
        if (rd && ask && replace2) {
            rsx_tex_image im;
            memset(&im, 0, sizeof im);
            const int rc = replace2(hash, fmt, w, h, levels, eng_texrep_formats(), &im);
            if (rc == RSX_TEX_REPLACE_READY) {
                const u32 rep = eng_texrep_apply(&im, remap, fmt, hash, w, h, levels);
                if (rep) return eng_tex_hash_note(rep);
            } else if (rc == RSX_TEX_REPLACE_PENDING) {
                s_tex_upload_pending = 1;
                s_tex_upload_pending_hash = hash;
            }
        } else if (rd && ask) {
            u32 rw = 0, rh = 0, rflags = 0;
            const void* rgba = replace(hash, fmt, w, h, levels, &rw, &rh, &rflags);
            /* An MSDF needs the dynamic modes' decode, and a place in the list. */
            const int layered = (rflags & RSX_TEX_REPLACE_LAYERED) != 0u;
            const int msdf = (rflags & (RSX_TEX_REPLACE_MSDF | RSX_TEX_REPLACE_LAYERED)) != 0u;
            if (msdf && (!eng_dyn_tex() || s_tex_n_msdf >= 64u)) rgba = NULL;
            if (rgba && rw && rh) {
                /* An MSDF's channels go through as they are (identity view). */
                const u32 rep = g.be->texture_create(g.be->user, RSX_BE_FMT_R8G8B8A8, rw, rh, 1, 1,
                                                     msdf ? 0xAAE4u : remap, msdf ? 0x85u : fmt);
                if (rep) {
                    g.be->texture_upload(g.be->user, rep, 0, 0, rw, rh, rgba, rw * 4u, rh);
                    rsx_texrep_add(rep);
                    if (msdf) {
                        s_tex_msdf_layered[s_tex_n_msdf] = (u8)layered;
                        s_tex_msdf_h[s_tex_n_msdf++] = rep;
                    }
                    return eng_tex_hash_note(rep);
                }
            }
        }
    }

    /* `into`: the guest rewrote a cached texture -- the same image takes the
     * new bytes. A fresh image and allocation per refresh was ~8 kernel
     * round trips a frame in Zolar Forest (its animated textures). */
    const u32 skip = eng_tex_skip_levels(w, h, nlv);   /* texture quality */
    const u32 handle = into ? into
                            : g.be->texture_create(g.be->user, eng_texfmt(lv[0].tl.fmt),
                                                   lv[skip].w, lv[skip].h, nlv - skip, faces, remap, fmt);
    if (!handle) return 0;

    for (u32 f = 0; f < faces; f++) {
        const u8* face = src + (size_t)f * face_stride;
        for (u32 m = skip; m < nlv; m++) {
            const rsx_tex_layout* tl = &lv[m].tl;
            if (!eng_staging_reserve(tl->dst_row_bytes * tl->rows)) {
                if (!into) g.be->texture_release(g.be->user, handle);
                return 0;
            }
            rsx_draw_engine_texture_slice(&lv[m], 1u, 0, face + lv[m].offset, signed_store, g.tex_staging);
            g.be->texture_upload(g.be->user, handle, f, m - skip, lv[m].w, lv[m].h,
                                 g.tex_staging, tl->dst_row_bytes, tl->rows);
        }
    }
    /* Ray-traced GI's material table (Perihelion rt/material.rs): the smallest level, still
     * in the staging buffer, gives the texture's mean colour for hits on its draws. */
    if (faces == 1u && nlv > skip && ph_rt_tex_note && ph_rt_enabled && ph_rt_enabled()) {
        const rsx_tex_layout* tl = &lv[nlv - 1u].tl;
        int rd = 0;
        const u64 hash = (ph_rt_tex_wants_hash && ph_rt_tex_wants_hash()) ? eng_texture_content_hash(location, offset, span, &rd) : 0;
        ph_rt_tex_note(handle, rd ? hash : 0, fmt, w, h, eng_texfmt(tl->fmt), g.tex_staging,
                       lv[nlv - 1u].w, tl->dst_row_bytes, tl->rows);
    }
    return eng_tex_hash_note(handle);
}

/* The cache slot for a texture unit's bytes, keyed on where they are and what
 * the registers say they are. An already-cached entry is re-hashed at most
 * once per presented frame and re-decoded when the guest changed it, which is
 * what makes an animated UI or a video texture update at all. A miss with the
 * cache full evicts the least recently used entry rather than returning
 * nothing: returning white "made the recovered orphanage render as flat
 * green/black geometry". */
static u32 eng_tex_index_hash(const u32 id[8])
{
    return (u32)rsx_draw_engine_hash_texture_id(id, 0x7469ull) & (ENG_TEX_INDEX - 1u);
}
static void eng_tex_index_insert(u32 index)
{
    for (u32 hi = eng_tex_index_hash((const u32*)&g.textures[index]);; hi = (hi + 1u) & (ENG_TEX_INDEX - 1u))
        if (!g.tex_index[hi]) { g.tex_index[hi] = (u16)(index + 1u); return; }
}
/* Evicted textures' identities (a direct-mapped table of their full hashes),
 * so one decoded again after its eviction is counted in the [rsx mem] line:
 * whether the cache's caps cost re-decodes, or only drop the dead. */
static u32 s_tex_gone[8192];
static unsigned long long s_tex_remade;
static u32 eng_tex_id_hash(const u32 id[8])
{
    const u32 h = (u32)rsx_draw_engine_hash_texture_id(id, 0x676F6E65ull);
    return h ? h : 1u;
}
static void eng_tex_gone(const eng_texture* e)
{
    const u32 h = eng_tex_id_hash((const u32*)e);
    s_tex_gone[h & 8191u] = h;
}
static void eng_tex_index_rebuild(void)
{
    memset(g.tex_index, 0, sizeof g.tex_index);
    for (u32 i = 0; i < g.n_textures; i++) eng_tex_index_insert(i);
}
static eng_texture* eng_tex_find(const u32 id[8])
{
    for (u32 hi = eng_tex_index_hash(id);; hi = (hi + 1u) & (ENG_TEX_INDEX - 1u)) {
        const u32 slot = g.tex_index[hi];
        if (!slot) return NULL;
        eng_texture* e = &g.textures[slot - 1u];
        if (memcmp(e, id, sizeof(u32) * 8u) == 0) return e;
    }
}

/* Pending texture replacements (RSX_TEX_REPLACE_PENDING): a fixed-size table
 * of cache entries whose replacement was not ready on first upload. Re-asked
 * round-robin at frame end (at most N per frame, default 16), swapping the
 * entry's backend image and material maps in place once ready. No per-frame
 * heap allocations. */
#define ENG_MAX_TEX_PENDING 1024u
#define ENG_TEX_PENDING_DEFAULT_LIMIT 16u

typedef struct {
    u32 id[8];
    u64 hash;
    u32 levels;
    u32 last_poll;
} eng_tex_pending_entry;

static eng_tex_pending_entry s_tex_pending[ENG_MAX_TEX_PENDING];
static u32 s_tex_pending_n;
static u32 s_tex_pending_cursor;
static u32 s_tex_pending_poll_gen;
static u32 s_tex_pending_limit = ~0u;

void rsx_draw_engine_set_texture_replace_pending_limit(u32 max_per_frame)
{
    if (max_per_frame == ~0u) max_per_frame = ENG_MAX_TEX_PENDING;
    __atomic_store_n(&s_tex_pending_limit, max_per_frame, __ATOMIC_RELEASE);
}

static u32 eng_tex_pending_limit(void)
{
    const u32 set = __atomic_load_n(&s_tex_pending_limit, __ATOMIC_ACQUIRE);
    if (set != ~0u) return set;
    static int env_seen;
    static u32 env_lim = ENG_TEX_PENDING_DEFAULT_LIMIT;
    if (!env_seen) {
        env_seen = 1;
        const char* e = getenv("RSX_TEX_REPLACE_PENDING_MAX");
        if (e && *e) {
            char* end = NULL;
            const unsigned long v = strtoul(e, &end, 10);
            if (end && end != e) env_lim = v > ENG_MAX_TEX_PENDING ? ENG_MAX_TEX_PENDING : (u32)v;
        }
    }
    return env_lim;
}

static void eng_tex_pending_reset(void)
{
    s_tex_pending_n = 0;
    s_tex_pending_cursor = 0;
    s_tex_pending_poll_gen = 0;
}

static void eng_tex_pending_remove_at(u32 idx)
{
    if (idx >= s_tex_pending_n) return;
    s_tex_pending_n--;
    if (idx < s_tex_pending_n) s_tex_pending[idx] = s_tex_pending[s_tex_pending_n];
    if (!s_tex_pending_n || s_tex_pending_cursor >= s_tex_pending_n) s_tex_pending_cursor = 0;
}

static void eng_tex_pending_remove_id(const u32 id[8])
{
    for (u32 i = 0; i < s_tex_pending_n; i++) {
        if (memcmp(s_tex_pending[i].id, id, sizeof(u32) * 8u) == 0) {
            eng_tex_pending_remove_at(i);
            return;
        }
    }
}

static void eng_tex_pending_add(const u32 id[8], u64 hash, u32 levels)
{
    for (u32 i = 0; i < s_tex_pending_n; i++) {
        if (memcmp(s_tex_pending[i].id, id, sizeof(u32) * 8u) == 0) {
            s_tex_pending[i].hash = hash;
            s_tex_pending[i].levels = levels;
            s_tex_pending[i].last_poll = 0;
            return;
        }
    }
    if (s_tex_pending_n >= ENG_MAX_TEX_PENDING) {
        u32 keep = 0;
        for (u32 i = 0; i < s_tex_pending_n; i++) {
            const eng_texture* e = eng_tex_find(s_tex_pending[i].id);
            if (e && e->handle && e->content_hash == s_tex_pending[i].hash && !rsx_texrep_has(e->handle)) {
                if (keep != i) s_tex_pending[keep] = s_tex_pending[i];
                keep++;
            }
        }
        s_tex_pending_n = keep;
        if (!s_tex_pending_n || s_tex_pending_cursor >= s_tex_pending_n) s_tex_pending_cursor = 0;
    }
    if (s_tex_pending_n < ENG_MAX_TEX_PENDING) {
        eng_tex_pending_entry* p = &s_tex_pending[s_tex_pending_n++];
        memcpy(p->id, id, sizeof(u32) * 8u);
        p->hash = hash;
        p->levels = levels;
        p->last_poll = 0;
    }
}

static void eng_tex_pending_poll(void)
{
    if (!s_tex_pending_n) return;
    const rsx_tex_replace2_fn replace2 = __atomic_load_n(&s_tex_replace2, __ATOMIC_ACQUIRE);
    if (!replace2) { eng_tex_pending_reset(); return; }
    const u32 limit = eng_tex_pending_limit();
    if (!limit || !rsx_texrep_room()) return;

    if (++s_tex_pending_poll_gen == 0u) {
        for (u32 i = 0; i < s_tex_pending_n; i++) s_tex_pending[i].last_poll = 0;
        s_tex_pending_poll_gen = 1u;
    }
    const u32 cur_gen = s_tex_pending_poll_gen;
    u32 asked = 0;
    u32 skipped = 0;
    while (s_tex_pending_n && asked < limit && skipped < s_tex_pending_n) {
        if (s_tex_pending_cursor >= s_tex_pending_n) s_tex_pending_cursor = 0;
        eng_tex_pending_entry* p = &s_tex_pending[s_tex_pending_cursor];
        if (p->last_poll == cur_gen) {
            s_tex_pending_cursor++;
            skipped++;
            continue;
        }
        skipped = 0;
        eng_texture* e = eng_tex_find(p->id);
        if (!e || !e->handle || e->content_hash != p->hash || rsx_texrep_has(e->handle)) {
            eng_tex_pending_remove_at(s_tex_pending_cursor);
            continue;
        }
        if (!rsx_texrep_room()) break;
        p->last_poll = cur_gen;
        asked++;

        rsx_tex_image im;
        memset(&im, 0, sizeof im);
        const int rc = replace2(p->hash, e->format, e->width, e->height,
                                p->levels, eng_texrep_formats(), &im);
        if (rc == RSX_TEX_REPLACE_PENDING) {
            s_tex_pending_cursor++;
            continue;
        }
        if (rc == RSX_TEX_REPLACE_READY) {
            const u32 old_handle = e->handle;
            const u64 old_hash = eng_tex_hash_find(old_handle);
            const u32 rep = eng_texrep_apply(&im, e->remap & 0xFFFFu, e->format, p->hash,
                                             e->width, e->height, p->levels);
            if (rep) {
                s_tex_hash_new = old_hash;
                eng_tex_hash_note(rep);
                s_tex_hash_new = 0;
                e->handle = rep;
                eng_tex_release(old_handle);
                g.bind_epoch++;
            }
        }
        eng_tex_pending_remove_at(s_tex_pending_cursor);
    }
}

/* The texture cache's retry and spot-check pacing, and the budget scans' last frames:
 * file statics so a GPU capture's engine reset puts them back (rsx_draw_engine_capture_reset). */
static u32 s_retry_frame, s_retries, s_spot, s_spot_frame, s_spot_n, s_rt_scan, s_z_scan;

static u32 eng_texture_slot(u32 location, u32 offset, u32 fmt, u32 w, u32 h,
                            u32 levels, u32 pitch, int cube, u32 remap, u32 depth, int stacked)
{
    /* RACiT: a volume only where the backend takes one (upstream's
     * texture_create_3d); otherwise depth 1 and the stacked-slices path
     * (eng_tex3d_ok) as before. The cache identity does not hold `depth`. */
    if (!depth || !(g.be->texture_create_3d && g.be->texture_upload_3d)) depth = 1;
#define ENG_TEX_SPAN() rsx_draw_engine_texture_span(fmt, w, h, levels, pitch, cube, depth)
    if (!rsx_tex_size_ok(w, h, stacked)) return 0;   /* `stacked`: h is a 3D texture's slices (eng_tex3d_ok) */

    COUNT(tex_lookups, 1);
    /* Identity is the first eight fields of eng_texture, in order. A linear
     * walk of the table here was ~280 compares per lookup, six lookups a draw:
     * most of the texture stage. */
    const u32 id[8] = { location, offset, fmt, w, h, pitch, remap, (u32)(cube != 0) };
    for (u32 hi = eng_tex_index_hash(id);; hi = (hi + 1u) & (ENG_TEX_INDEX - 1u)) {
        const u32 slot = g.tex_index[hi];
        if (!slot) break;
        eng_texture* e = &g.textures[slot - 1u];
        COUNT(tex_probes, 1);
        if (memcmp(e, id, sizeof id) != 0)
            continue;
        /* No image behind it (its create failed -- out of video memory, the
         * backend's object table full; the backend thread can only say so
         * later): drop it and make it again below. Kept, every draw with it
         * sampled the magenta "nothing bound" texture until the entry was
         * evicted -- for a texture in view all the time, until a restart. */
        if (e->handle && g.be->texture_failed && g.be->texture_failed(g.be->user, e->handle)) {
            eng_tex_pending_remove_id(id);
            eng_tex_release(e->handle);
            e->handle = 0; e->content_hash = 0;
            if (e->fails < 6u) e->fails++;
            g.bind_epoch++;
            static u32 logs;
            if (logs < 32) { logs++;
                fprintf(stderr, "[rsx engine] texture %u:0x%08X %ux%u fmt 0x%02X has no image (out of video memory?): made again%c",
                        location, offset, w, h, fmt, 10); }
        }
        /* A create that failed is tried again: after 30 frames, twice as long
         * after each further failure (one the backend can never make -- a
         * format it lacks -- settles at every half a minute), at most 4 a
         * frame in all (a failed allocation waits for the GPU). It used to
         * stay failed, the unit unbound, for the entry's life. */
        if (!e->handle) {
            if (s_retry_frame != g.frames) { s_retry_frame = g.frames; s_retries = 0; }
            if (s_retries < 4u && g.frames - e->last_hash_frame >= (30u << e->fails)) {
                s_retries++;
                e->last_hash_frame = g.frames;
                const u32 span = ENG_TEX_SPAN();
                int readable = 0;
                const u32 ww_now = rsx_ww_on() ? rsx_ww_epoch() : 0u;
                const u64 hash = span ? eng_texture_content_hash(location, offset, span, &readable) : 0;
                const u32 fresh = span ? eng_texture_upload(location, offset, fmt, w, h, levels, pitch, cube, remap, depth, 0) : 0;
                if (!fresh && e->fails < 6u) e->fails++;
                if (fresh) {
                    e->handle = fresh; e->levels = levels; e->span = span;
                    e->content_hash = s_tex_upload_pending ? s_tex_upload_pending_hash : hash;
                    e->ww_epoch = readable ? ww_now : 0u;
                    g.bind_epoch++;
                    if (s_tex_upload_pending) eng_tex_pending_add(id, e->content_hash, levels);
                    else eng_tex_pending_remove_id(id);
                }
            }
        }
        if (e->handle && e->last_hash_frame != g.frames) {
            /* The span is the entry's own unless the mip count changed: the
             * whole mip-chain layout per lookup was ~8% of the RSX thread. */
            const u32 span = (e->levels == levels && e->span)
                ? e->span : ENG_TEX_SPAN();
            if (!span) return 0;
            /* Nothing in its pages written since it was last checked: the
             * same bytes, no hash (rsx_writewatch.h). */
            if (e->ww_epoch && e->levels == levels) {
                const u8* src = eng_guest_ptr(NULL, location, offset, span);
                if (src && !rsx_ww_written_since(src, span, e->ww_epoch)) {
                    int stale = 0;
                    /* Spot check (default on): about one write-watch skip in
                     * 512, at most 32 a frame, is hashed anyway -- a change
                     * the watch missed shows up as [verify] and is re-decoded
                     * here instead of staying wrong for the rest of the
                     * session. RSX_ENG_VERIFY=1 checks every skip. */
                    if (s_spot_frame != g.frames) { s_spot_frame = g.frames; s_spot_n = 0; }
                    const int spot = ((++s_spot & 511u) == 0) && s_spot_n < 32u;
                    if (spot) s_spot_n++;
                    if (DIAG(RSX_DIAG_VERIFY_TEX) || spot) {
                        int rd = 0;
                        const u64 h2 = eng_texture_content_hash(location, offset, span, &rd);
                        if (rd && h2 != e->content_hash) {
                            stale = 1;
                            if (rsx_diag_verify_say(1))
                                fprintf(stderr, "[verify] texture %u:0x%08X %ux%u fmt 0x%02X span %u changed with no write seen (frame %u, epoch %u)%c",
                                        location, offset, w, h, fmt, span, g.frames, e->ww_epoch, 10);
                        }
                    }
                    if (!stale) {
                        e->last_hash_frame = g.frames;
                        COUNT(tex_unwritten, 1);
                        e->last_use_serial = ++g.texture_use_serial; e->last_use_frame = g.frames;
                        return e->handle;
                    }
                }
            }
            int readable = 0;
            const u32 ww_now = rsx_ww_on() ? rsx_ww_epoch() : 0u;
            u64 hash = e->content_hash;
            if (rsx_ww_on()) {
                hash = eng_texture_content_hash(location, offset, span, &readable);
            } else {
                /* No write watch (macOS, Linux): the sparse check at every use, and the
                 * full hash when it differs, when this entry's turn has come, for a small
                 * texture, or when its mip count changed. A small write between the sampled blocks of
                 * a large texture shows within ENG_TEXHASH_FULL_EVERY frames. */
                const u64 sparse = eng_texture_sparse_hash(location, offset, span, &readable);
                if (readable && (sparse != e->sparse_hash || e->levels != levels ||
                                 eng_texture_full_rehash(span, e->last_full_frame))) {
                    hash = eng_texture_content_hash(location, offset, span, &readable);
                    e->last_full_frame = g.frames;
                }
                if (readable) e->sparse_hash = sparse;
            }
            e->last_hash_frame = g.frames;
            if (readable) e->ww_epoch = ww_now;
            if (readable && hash != e->content_hash) {
                const u64 t0 = eng_ticks();
                const u32 into = (depth <= 1 && e->levels == levels) ? e->handle : 0u;
                const u32 fresh = eng_texture_upload(location, offset, fmt, w, h,
                                                     levels, pitch, cube, remap, depth, into);
                COUNT_TICKS(tex_upload_ticks, t0); COUNT(tex_uploads, 1);
                if (fresh) {
                    if (fresh != e->handle) eng_tex_release(e->handle);
                    if (fresh != e->handle) g.bind_epoch++;
                    e->handle = fresh;
                    e->levels = levels;
                    e->span = span;
                    e->content_hash = s_tex_upload_pending ? s_tex_upload_pending_hash : hash;
                    if (s_tex_upload_pending) eng_tex_pending_add(id, e->content_hash, levels);
                    else eng_tex_pending_remove_id(id);
                }
            }
        }
        e->last_use_serial = ++g.texture_use_serial; e->last_use_frame = g.frames;
        return e->handle;
    }

    const u32 span = ENG_TEX_SPAN();
    if (!span) return 0;
    u32 index;
    u32 evicted = 0;
    /* RSX_ENG_TEX_CAP=<n>: a smaller texture cache (testing the eviction path). */
    static u32 s_cap = 0;
    if (!s_cap) { const char* c_ = getenv("RSX_ENG_TEX_CAP"); s_cap = c_ ? (u32)atoi(c_) : 0;
                  if (!s_cap || s_cap > ENG_MAX_TEXTURES) s_cap = ENG_MAX_TEXTURES; }
    if (g.n_textures < s_cap) {
        index = g.n_textures++;
    } else {
        /* The least recently used one that no draw of this frame has bound:
         * one this frame used may sit in a draw still being put together (a
         * unit bound before the one being resolved now). */
        index = ENG_INVALID;
        for (u32 i = 0; i < g.n_textures; i++)
            if (g.textures[i].last_use_frame != g.frames &&
                (index == ENG_INVALID || g.textures[i].last_use_serial < g.textures[index].last_use_serial))
                index = i;
        if (index == ENG_INVALID) return 0;         /* everything is in use: leave the unit unbound */
        evicted = g.textures[index].handle;
        eng_tex_gone(&g.textures[index]);
        COUNT(tex_evicted, 1);
    }
    { const u32 h = eng_tex_id_hash(id);
      if (s_tex_gone[h & 8191u] == h) { s_tex_gone[h & 8191u] = 0; s_tex_remade++; } }

    eng_texture e;
    memset(&e, 0, sizeof(e));
    e.location = location; e.offset = offset; e.format = fmt;
    e.width = w; e.height = h; e.pitch = pitch;
    e.remap = remap; e.cubemap = (u32)(cube != 0); e.depth = depth; e.levels = levels;
    e.last_hash_frame = g.frames;
    e.last_use_serial = ++g.texture_use_serial; e.last_use_frame = g.frames;
    { int readable = 0;
      const u32 ww_now = rsx_ww_on() ? rsx_ww_epoch() : 0u;
      e.content_hash = eng_texture_content_hash(location, offset, span, &readable);
      if (readable) e.ww_epoch = ww_now;
      /* the sparse check's baseline, and full hashes staggered by slot */
      if (!rsx_ww_on()) {
          e.sparse_hash = eng_texture_sparse_hash(location, offset, span, &readable);
          e.last_full_frame = g.frames - (index & (ENG_TEXHASH_FULL_EVERY - 1u));
      } }
    { const u64 t0 = eng_ticks();
      e.handle = eng_texture_upload(location, offset, fmt, w, h, levels, pitch,
                                    cube, remap, depth, 0);
      e.levels = levels;
      e.span = span;
      COUNT_TICKS(tex_upload_ticks, t0); COUNT(tex_uploads, 1); }
    if (e.handle && evicted) {
        eng_tex_pending_remove_id((const u32*)&g.textures[index]);
        eng_tex_release(evicted);
    }
    if (e.handle || !evicted) {
        if (e.handle && s_tex_upload_pending) e.content_hash = s_tex_upload_pending_hash;
        g.textures[index] = e;
        if (evicted) { eng_tex_index_rebuild(); g.bind_epoch++; }   /* an identity left: rare */
        else eng_tex_index_insert(index);
        if (e.handle && s_tex_upload_pending) eng_tex_pending_add(id, e.content_hash, levels);
    }
    return e.handle;
#undef ENG_TEX_SPAN
}

static void eng_surfaces_wrote(const u32* targets, u32 n_targets)
{
    const u64 serial = ++g.write_serial;
    for (u32 i = 0; i < n_targets; i++) {
        g.surfaces[targets[i]].color_serial = serial;
    }
}

/* ---- pipelines ----------------------------------------------------------- */

static u32 eng_vtex_mask(void)
{
    u32 mask = 0;
    for (u32 u = 0; u < RSX_DSP_NUM_VERTEX_TEXTURES; u++) {
        rsx_dsp_vertex_texture vt;
        rsx_dsp_get_vertex_texture(&g.rsx, u, &vt);
        if (vt.enabled && vt.width && vt.height) mask |= 1u << u;
    }
    return mask;
}

/* Units bound to a 3D texture (SET_TEXTURE_FORMAT dimension 3 with a
 * depth), declared Texture3D and sampled with three coordinates. Only when
 * the backend can create one: otherwise the first slice stays a 2D texture
 * and the program samples it in 2D, as before. */
static u32 eng_volume_mask(void)
{
    if (!g.be->texture_create_3d || !g.be->texture_upload_3d) return 0;
    u32 mask = 0;
    for (u32 u = 0; u < RSX_DSP_NUM_TEXTURES; u++) {
        rsx_dsp_texture t;
        rsx_dsp_get_texture(&g.rsx, u, &t);
        if (t.enabled && !t.cubemap && t.dimension == 3 && t.depth > 1 && t.width && t.height)
            mask |= 1u << u;
    }
    return mask;
}

static int eng_is_depth_fmt(u32 format)
{
    const u32 b = format & RSX_TEX_FMT_BASE_MASK & ~(u32)RSX_TEX_FMT_UNNORM;
    return b >= RSX_TEX_FMT_DEPTH24_D8 && b <= RSX_TEX_FMT_DEPTH16_F;
}

/* The pipeline's texture-derived modes, all sixteen units read once
 * (crates/runtime rsx::texmask, which says what each mask means): square
 * cube maps, stackable 3D textures, volumes, vertex-texture units, units
 * addressed in texels (Bink's YUV planes; the program divides by `dim`),
 * depth compares (A Crack in Time's character shadows; `func` is ZFUNC),
 * BIASED remaps, gamma channels, and signed channels after the crossbar
 * (the river's G8B8 wave normals). */
typedef struct rsx_tex_masks {
    u32 cube, t3d, dim3, volume, vtex, unnorm, shadow, biased;
    u64 gamma, sgn;
    u32 dim[RSX_DSP_NUM_TEXTURES][2];
    u8 func[RSX_DSP_NUM_TEXTURES];
} rsx_tex_masks;
extern void rsx_texture_masks(const u32* regs, int dyn_tex, rsx_tex_masks* out);
_Static_assert(sizeof(rsx_tex_masks) == 192, "rsx_tex_masks is texmask::Masks");

static u32 eng_cube_mask(void)
{
    u32 mask = 0;
    for (u32 u = 0; u < RSX_DSP_NUM_TEXTURES; u++) {
        rsx_dsp_texture t;
        rsx_dsp_get_texture(&g.rsx, u, &t);
        /* A cube face is square by construction, so a non-square image
         * cannot be one; the fragment program is compiled against this mask
         * and a texturecube slot filled with a 2D texture is a validation
         * failure, not a wrong pixel. */
        if (t.enabled && t.cubemap && t.width && t.width == t.height)
            mask |= 1u << u;
    }
    return mask;
}

/* Are both of the guest's own programs resident? One answer, used by the
 * layout and by the pipeline, because they must not disagree: the built-in
 * program declares all sixteen inputs, so narrowing the layout for it would
 * leave the pipeline's vertex descriptor short of what the shader reads. */
/* The fragment program eng_guest_programs last read; `serial` changes
 * whenever it had to be read again (a new number each time, never reused). */
typedef struct { int valid; u32 reg, size, epoch, serial; const u8* ptr; } eng_fpc;
static eng_fpc s_fpc;
/* With the write watch, the programs read lately, one per slot by register: a
 * frame switches among dozens of fragment programs, and each switch back to
 * one the single s_fpc had let go sized it again (a walk to its END), gave it
 * a new serial and so read its sampled units, inline constants and
 * structure again (the per-serial memos below). One unwritten since it was
 * sized is the same program, with the same serial. */
#define ENG_FPC_WAYS 64u
static eng_fpc s_fpc_ways[ENG_FPC_WAYS];
static u32 s_fpc_serials;
/* Per serial: a program's inline constants and structural hash (eng_pipeline_get)
 * and its sampled units (eng_fp_tex_mask), so a switch back to a program
 * s_fpc_ways kept reads none of them again. Serials start at 1: 0 is empty. */
#define ENG_FP_MEMO 64u
typedef struct { u32 serial, count, cap, texmask; const u8* ptr; const u8* tptr; u64 fhash; u32 (*values)[4]; u32 tserial; } eng_fp_memo;
static eng_fp_memo s_fp_memo[ENG_FP_MEMO];
/* One answer per draw: sink_end asks four times (layout, depth bounds, pipeline, sampled
 * units), and each ask compared the fragment program's bytes again. s_gp_draw is bumped
 * at the top of every sink_end; nothing between the asks writes guest memory. */
static u32 s_gp_draw;
static struct { u32 draw; int ok; const u8* vp; const u8* fp; u32 vi, fs; } s_gp_memo;

extern void rsx_fp_no_end(u32 window, u32 reg, u32 loc, u32 off, const u8* first);
extern void rsx_fp_no_end_report(void);

static int eng_guest_programs(const u8** out_vp, u32* out_vp_instrs,
                              const u8** out_fp, u32* out_fp_size)
{
    if (s_gp_memo.draw == s_gp_draw && s_gp_draw) {
        if (out_vp) *out_vp = s_gp_memo.vp;
        if (out_vp_instrs) *out_vp_instrs = s_gp_memo.vi;
        if (out_fp) *out_fp = s_gp_memo.fp;
        if (out_fp_size) *out_fp_size = s_gp_memo.fs;
        return s_gp_memo.ok;
    }
    const u8* vp_uc = NULL;
    u32 vp_instrs = 0;
    const u32 start = rsx_dsp_vp_start(&g.rsx);
    if (start < RSX_DSP_VP_INSTR) {
        vp_uc = (const u8*)(g.rsx.vp + start * 4);
        /* The program only changes with an upload: size it once per
         * (upload generation, start slot), not on every draw. */
        if (g.vp_cache_gen != g.rsx.vp_gen + 1u || g.vp_cache_start != start) {
            g.vp_cache_instrs = rsx_vp_program_size_instrs(
                vp_uc, (RSX_DSP_VP_INSTR - start) * 16u);
            g.vp_cache_hash = 0;
            g.vp_cache_gen = g.rsx.vp_gen + 1u;
            g.vp_cache_start = start;
        }
        vp_instrs = g.vp_cache_instrs;
    }

    /* A zero SET_SHADER_PROGRAM is "none", not "the program at offset 0": the
     * register carries the location in its low two bits, so a real program can
     * never read back as zero. */
    const u8* fp_uc = NULL;
    u32 fp_size = 0;
    const u32 fp_reg = rsx_dsp_reg(&g.rsx, 0x08E4);
    if (fp_reg) {
        /* The same program register, and none of the program's bytes written
         * since it was sized (rsx_writewatch.h): the same program. Titles patch
         * constants into their fragment programs between draws, and those
         * writes are exactly what makes this re-read. */
        /* Without a write watch (macOS, Linux, Android), the last program's
         * bytes are kept and compared instead: the same register, address and
         * bytes are the same program, so it isn't sized again and `serial`
         * stays put, which lets the pipeline key, the inline constants and the
         * sampled-unit mask carry over from the last draw as they do with the
         * watch. Before this every draw there re-read all three (about 0.6 ms
         * of the RSX walker's frame on the 1.20 Zolar route, frame-phases
         * 2026-12-02). A few hundred bytes compared per draw.
         * RSX_ENG_FP_CMP=0: read the program again on every draw, as before. */
        static u8 s_fpc_bytes[ENG_FP_MAX_BYTES];
        static int s_fpc_cmp = -1;
        if (s_fpc_cmp < 0) { const char* e = getenv("RSX_ENG_FP_CMP"); s_fpc_cmp = !(e && e[0] == '0'); }
        const u8* same = NULL;
        if (!rsx_ww_on() && s_fpc_cmp && s_fpc.reg == fp_reg && s_fpc.ptr && s_fpc.size) {
            u32 loc = 0;
            const u32 off = rsx_dsp_fragment_program(&g.rsx, &loc);
            const u8* p = eng_guest_ptr(NULL, loc, off, s_fpc.size);
            if (p == s_fpc.ptr && memcmp(p, s_fpc_bytes, s_fpc.size) == 0) same = p;
        }
        eng_fpc* const way = &s_fpc_ways[(fp_reg ^ (fp_reg >> 9)) & (ENG_FPC_WAYS - 1u)];
        if (same) {
            fp_uc = s_fpc.ptr; fp_size = s_fpc.size;
        } else if (s_fpc.valid && s_fpc.reg == fp_reg && s_fpc.ptr &&
            !rsx_ww_written_since(s_fpc.ptr, s_fpc.size, s_fpc.epoch)) {
            fp_uc = s_fpc.ptr; fp_size = s_fpc.size;
        } else if (way->valid && way->reg == fp_reg && rsx_ww_on() &&
                   !rsx_ww_written_since(way->ptr, way->size, way->epoch)) {
            s_fpc = *way;
            fp_uc = s_fpc.ptr; fp_size = s_fpc.size;
        } else {
            const u32 epoch = rsx_ww_on() ? rsx_ww_epoch() : 0u;
            u32 fp_loc = 0;
            const u32 fp_off = rsx_dsp_fragment_program(&g.rsx, &fp_loc);
            fp_uc = eng_guest_ptr(NULL, fp_loc, fp_off, 16);
            fp_size = fp_uc ? rsx_fp_program_size(fp_uc, ENG_FP_MAX_BYTES) : 0;
            /* RSX_ENG_STATS: a walk with no END draws with the built-in program pair (crates/runtime
             * src/rsx/fp_no_end.rs, from RACiT f46d2ef). */
            if (!fp_size && fp_uc) rsx_fp_no_end(ENG_FP_MAX_BYTES, fp_reg, fp_loc, fp_off, fp_uc);
            if (fp_size) fp_uc = eng_guest_ptr(NULL, fp_loc, fp_off, fp_size);
            if (!fp_uc) fp_size = 0;
            const int cmp = !rsx_ww_on() && s_fpc_cmp && fp_size != 0 && fp_size <= ENG_FP_MAX_BYTES;
            if (cmp) memcpy(s_fpc_bytes, fp_uc, fp_size);
            s_fpc.valid = (epoch != 0 || cmp) && fp_size != 0;
            s_fpc.reg = fp_reg; s_fpc.ptr = fp_uc; s_fpc.size = fp_size; s_fpc.epoch = epoch;
            s_fpc.serial = ++s_fpc_serials;
            if (s_fpc.valid && epoch && fp_uc) *way = s_fpc;
            else way->valid = 0;
        }
    }

    if (out_vp) *out_vp = vp_uc;
    if (out_vp_instrs) *out_vp_instrs = vp_instrs;
    if (out_fp) *out_fp = fp_uc;
    if (out_fp_size) *out_fp_size = fp_size;
    s_gp_memo.draw = s_gp_draw; s_gp_memo.ok = vp_instrs && fp_size;
    s_gp_memo.vp = vp_uc; s_gp_memo.vi = vp_instrs; s_gp_memo.fp = fp_uc; s_gp_memo.fs = fp_size;
    return vp_instrs && fp_size;
}

/* The layout the active vertex program actually reads. An uncertain analysis
 * falls back to all sixteen registers. */
static void eng_vertex_layout(rsx_vertex_layout_plan* layout)
{
    u32 mask = 0xFFFFu;
    const u8* uc = NULL;
    u32 instrs = 0;
    if (eng_guest_programs(&uc, &instrs, NULL, NULL)) {
        /* What the vertex program reads changes only with an upload. */
        static u32 c_gen, c_start, c_mask;
        if (c_gen != g.vp_cache_gen || c_start != g.vp_cache_start) {
            rsx_vp_input_analysis analysis = { 0xFFFFu, 0 };
            c_mask = 0xFFFFu;
            if (rsx_vp_analyze_inputs(uc, instrs * 16u, &analysis) == (int)instrs &&
                analysis.exact && analysis.input_mask)
                c_mask = analysis.input_mask;
            c_gen = g.vp_cache_gen; c_start = g.vp_cache_start;
        }
        mask = c_mask;
    }
    rsx_vertex_layout_plan_init(layout, mask);
}

/* What a draw runs before a title has loaded programs of its own.
 *
 * The reference engine has no fallback and drops such a draw, because a title
 * always has both programs resident by the time it draws anything. A general
 * toolkit does not get to assume that: the host harness's fixed-function modes
 * are exactly this case, and so is the first frame of a title that clears and
 * flips before its first SET_TRANSFORM_PROGRAM. It is written in the same HLSL
 * shape the decompilers emit -- ATTRn inputs, the COLOR0/TEXCOORD varyings, the
 * VPConst block and the viewport epilogue -- so it goes through the one
 * pipeline_create the backend already implements rather than needing a second
 * entry point for a built-in shader.
 *
 * Vertex constant rows 0..3 are the transform when the guest programmed them
 * and identity when it did not: an all-zero matrix would collapse every vertex
 * onto the origin. */
static const char* const kEngFixedVS =
"struct VSInput {\n"
"    float4 a0:ATTR0;  float4 a1:ATTR1;  float4 a2:ATTR2;  float4 a3:ATTR3;\n"
"    float4 a4:ATTR4;  float4 a5:ATTR5;  float4 a6:ATTR6;  float4 a7:ATTR7;\n"
"    float4 a8:ATTR8;  float4 a9:ATTR9;  float4 a10:ATTR10; float4 a11:ATTR11;\n"
"    float4 a12:ATTR12; float4 a13:ATTR13; float4 a14:ATTR14; float4 a15:ATTR15;\n"
"};\n"
"struct VSOutput {\n"
"    float4 pos:SV_Position; float4 col0:COLOR0; float4 col1:COLOR1;\n"
"    float4 fog:FOG;\n"
"    float4 t0:TEXCOORD0; float4 t1:TEXCOORD1; float4 t2:TEXCOORD2; float4 t3:TEXCOORD3;\n"
"    float4 t4:TEXCOORD4; float4 t5:TEXCOORD5; float4 t6:TEXCOORD6; float4 t7:TEXCOORD7;\n"
"    float4 t8:TEXCOORD8; float4 t9:TEXCOORD9;\n"
"};\n"
"cbuffer VPConst : register(b0) {\n"
"    float4 vp_c[512];\n"
"    float4 vp_posscale;\n"
"    float4 vp_posoffset;\n"
"};\n"
"VSOutput main(VSInput input) {\n"
"    float4 _p = float4(dot(vp_c[0], input.a0), dot(vp_c[1], input.a0),\n"
"                       dot(vp_c[2], input.a0), dot(vp_c[3], input.a0));\n"
"    float _m = dot(abs(vp_c[0]), 1.0) + dot(abs(vp_c[1]), 1.0)\n"
"             + dot(abs(vp_c[2]), 1.0) + dot(abs(vp_c[3]), 1.0);\n"
"    if (_m == 0.0) _p = input.a0;\n"
"    VSOutput Out;\n"
"    Out.pos = float4(_p.xyz * vp_posscale.xyz + _p.w * vp_posoffset.xyz, _p.w);\n"
"    Out.col0 = input.a3; Out.col1 = float4(0,0,0,1); Out.fog = (float4)0;\n"
"    Out.t0 = input.a8; Out.t1 = (float4)0; Out.t2 = (float4)0; Out.t3 = (float4)0;\n"
"    Out.t4 = (float4)0; Out.t5 = (float4)0; Out.t6 = (float4)0; Out.t7 = (float4)0;\n"
"    Out.t8 = (float4)0; Out.t9 = (float4)0;\n"
"    return Out;\n"
"}\n";

static const char* const kEngFixedPS =
"struct PSInput {\n"
"    float4 position : SV_POSITION; float4 col0 : COLOR0; float4 col1 : COLOR1;\n"
"    float4 fog : FOG;\n"
"    float4 tc0:TEXCOORD0; float4 tc1:TEXCOORD1; float4 tc2:TEXCOORD2; float4 tc3:TEXCOORD3;\n"
"    float4 tc4:TEXCOORD4; float4 tc5:TEXCOORD5; float4 tc6:TEXCOORD6; float4 tc7:TEXCOORD7;\n"
"};\n"
"float4 main(PSInput input) : SV_TARGET { return input.col0; }\n";

/* The texture units a translated pixel program samples. Every sampling call
 * the decompiler emits names its unit's sampler, rsx_samp[N], whatever the
 * texture's own spelling (rsx_tex[N] or, with a cube unit, rsx_texN); the
 * declaration's rsx_samp[16] is out of range and so not counted. */
static u32 eng_sampled_units(const char* ps)
{
    u32 mask = 0;
    for (const char* q = ps; (q = strstr(q, "rsx_samp[")) != NULL; q += 9) {
        const unsigned long u = strtoul(q + 9, NULL, 10);
        if (u < RSX_BE_MAX_TEXTURES) mask |= 1u << u;
    }
    return mask;
}

/* The table is full: retire the least recently used quarter of it -- never
 * a pipeline used in the last ~5 s -- release their backend objects and
 * rebuild the index. A long session across many levels meets far more
 * program and state combinations than the table holds; without this every
 * new one after the 8192nd failed and its draws vanished for good. Returns
 * how many were retired. */
static int eng_pipeline_cmp_u32(const void* a, const void* b)
{
    const u32 x = *(const u32*)a, y = *(const u32*)b;
    return x < y ? -1 : x > y;
}
static u32 eng_pipeline_evict(void)
{
    const u32 n = g.n_pipelines, recent = 300u;
    static u32 ages[ENG_MAX_PIPELINES];
    for (u32 i = 0; i < n; i++) ages[i] = g.pipelines[i].used;
    qsort(ages, n, sizeof ages[0], eng_pipeline_cmp_u32);
    const u32 cutoff = ages[n / 4u];                 /* the oldest quarter's newest use */
    u32 keep = 0, gone = 0;
    for (u32 i = 0; i < n; i++) {
        const eng_pipeline p = g.pipelines[i];
        if (p.used <= cutoff && g.frames - p.used > recent) {
            if (p.handle) g.be->pipeline_release(g.be->user, p.handle);
            gone++;
        } else {
            g.pipelines[keep++] = p;
        }
    }
    g.n_pipelines = keep;
    memset(g.pipe_index, 0, sizeof g.pipe_index);
    for (u32 i = 0; i < keep; i++) {
        const u64 k = g.pipelines[i].key;
        for (u32 h = (u32)(k ^ (k >> 29)) & (ENG_PIPE_INDEX - 1u);; h = (h + 1u) & (ENG_PIPE_INDEX - 1u))
            if (!g.pipe_index[h]) { g.pipe_index[h] = i + 1u; break; }
    }
    static u32 said;
    if (said++ < 16)
        fprintf(stderr, "[rsx engine] pipeline table full: retired %u not used for a while (%u kept)%c", gone, keep, 10);
    return gone;
}

/* The pipeline for this draw, built once per distinct key. A negative result
 * is cached too (handle 0), so a program pair that will not translate is not
 * retried on every draw of every frame. `out_tex_used` gets the units the
 * pixel program samples: all of them for the built-in pair, which keeps
 * every enabled unit bound as before. */
/* User clip planes. NV4097_SET_USER_CLIP_PLANE_CONTROL (0x1478) holds one
 * 4-bit op per plane (bits 0..23, planes 0..5): 0 disabled, 1 ENABLE_LT, 2
 * ENABLE_GE. The vertex program writes the six distances into o[5].yzw and
 * o[6].yzw (o[5].x is fog, o[6].x the point size). As RPCS3 does
 * (fill_user_clip_data + the VP reg_table): GE keeps d >= 0 (factor +1), LT
 * keeps d <= 0 (factor -1), a disabled plane never clips. A planar
 * reflection clips its mirrored scene at the mirror plane this way; ignored,
 * everything behind the plane was drawn into the reflection.
 * Returns the op per plane, two bits each (0 = no plane enabled), the form
 * rsx_vp_apply_user_clip takes. PS3RECOMP_ENG_USER_CLIP=0 ignores the
 * register (the old behaviour). */
static u32 eng_user_clip_key(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("PS3RECOMP_ENG_USER_CLIP"); on = e ? atoi(e) : 1; }
    if (!on) return 0;
    const u32 ctl = rsx_dsp_reg(&g.rsx, 0x1478u);
    u32 key = 0;
    for (u32 p = 0; p < 6; p++) {
        const u32 op = (ctl >> (p * 4u)) & 0xFu;
        if (op == 1u || op == 2u) key |= op << (p * 2u);
    }
    return key;
}

/* A guest fragment program's name for the debug knobs: its structural hash
 * (inline constants excluded) seeded with the FNV offset basis, the value
 * RSX_FP_DEBUG matches in the decompiler. Unlike a backend pipeline handle it
 * does not depend on the order programs are first drawn in, so a program
 * found in one run is named the same in the next. 0 for the built-in one. */
static u64 eng_fp_debug_hash(const u8* fp_uc, u32 fp_size)
{
    return fp_uc && fp_size
        ? rsx_fp_structural_hash(fp_uc, fp_size, 1469598103934665603ull) : 0;
}

/* The depth-bounds test (SET_DEPTH_BOUNDS_TEST_ENABLE 0x0380, MIN 0x0384,
 * MAX 0x0388) on a backend without one (no set_depth_bounds: Metal). A
 * fragment survives only where the depth ALREADY STORED at its pixel lies in
 * [min, max]; the fragment's own depth plays no part. Deferred renderers
 * bound their light volumes and per-cascade shadow passes with it; ignored,
 * those passes reach every pixel their geometry covers. The fragment program
 * does the test instead: a float copy of the depth buffer, taken before the
 * draw (so a bounded draw that also writes depth is tested against the
 * depth before it, as one draw on the hardware is), goes on a texture unit
 * the program does not sample, and rsx_fp_apply_depth_bounds reads it at the
 * pixel and discards. The bounds go in the float4 after fp_alpha. A bound of
 * [0, 1] is no bound. s_dbz says what eng_pipeline_get, the texture binding
 * and the constants need for the current draw.
 * PS3RECOMP_ENG_DEPTH_BOUNDS=0: the test is ignored there, as before. */
static struct { u32 unit; u32 copy; float mn, mx; } s_dbz;   /* unit + 1, or 0 */

static int eng_depth_bounds_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("PS3RECOMP_ENG_DEPTH_BOUNDS");
        on = !(e && *e && atoi(e) == 0);
    }
    return on;
}

static void eng_depth_bounds_prepare(u32 zslot, const rsx_be_render_state* rs)
{
    s_dbz.unit = 0; s_dbz.copy = 0;
    /* Aphelion: not with the dynamic texture modes, whose fp_texp block takes
     * the slots after fp_alpha that fp_dbounds would. */
    if (eng_dyn_tex()) return;
    if (g.be->set_depth_bounds || !g.be->depth_snapshot || !rs->depth_bounds_test ||
        zslot == ENG_INVALID || !eng_depth_bounds_on())
        return;
    float mn, mx;
    { const u32 a = rsx_dsp_reg(&g.rsx, M_DEPTH_BOUNDS_MIN), b = rsx_dsp_reg(&g.rsx, M_DEPTH_BOUNDS_MAX);
      memcpy(&mn, &a, 4); memcpy(&mx, &b, 4); }
    /* Saturated into the depth range, as the hardware does (RPCS3
     * clamp_depth_bounds_value); NaN reads as 0. */
    mn = mn > 0.0f ? (mn < 1.0f ? mn : 1.0f) : 0.0f;
    mx = mx > 0.0f ? (mx < 1.0f ? mx : 1.0f) : 0.0f;
    if (mn <= 0.0f && mx >= 1.0f) return;
    const u8* vp_uc = NULL; const u8* fp_uc = NULL; u32 vp_instrs = 0, fp_size = 0;
    if (!eng_guest_programs(&vp_uc, &vp_instrs, &fp_uc, &fp_size)) return;
    /* A unit the program neither samples nor has declared as a cube or a
     * volume (rsx_fp_apply_depth_bounds reads it as a Texture2D). */
    const u32 busy = rsx_fp_texture_units(fp_uc, fp_size) | eng_cube_mask() | eng_volume_mask();
    int unit = -1;
    for (int u = RSX_BE_MAX_TEXTURES - 1; u >= 0 && unit < 0; u--)
        if (!((busy >> u) & 1u)) unit = u;
    eng_zdepth* z = &g.zdepths[zslot];
    if (unit < 0 || !z->handle) {
        static u32 said;
        if (PS3_LOG_FIRST(said, 4))
            fprintf(stderr, "[rsx engine] depth bounds %.4f..%.4f not applied: %s\n",
                    mn, mx, unit < 0 ? "no free texture unit" : "no depth target");
        return;
    }
    if (!z->dbz_copy || z->dbz_serial != z->depth_serial || z->dbz_w != z->w || z->dbz_h != z->h) {
        const u32 tex = g.be->depth_snapshot(g.be->user, z->handle, z->w, z->h);
        if (!tex) return;
        if (z->dbz_copy && z->dbz_copy != tex && g.be->texture_release)
            g.be->texture_release(g.be->user, z->dbz_copy);
        z->dbz_copy = tex; z->dbz_w = z->w; z->dbz_h = z->h;
        z->dbz_serial = z->depth_serial;
    }
    s_dbz.unit = (u32)unit + 1u; s_dbz.copy = z->dbz_copy;
    s_dbz.mn = mn; s_dbz.mx = mx;
}

/* RSX_FP_DYNAMIC_TEX=0 bakes the texture modes into the programs again. */
static int eng_dyn_tex(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("RSX_FP_DYNAMIC_TEX"); on = !(e && *e == '0'); }
    return on;
}
/* The texture-derived modes of the draw eng_pipeline_get last saw: what
 * fp_texp in the fragment constants carries when they are dynamic. */
static u32 s_tm_unnorm, s_tm_biased, s_tm_cube, s_tm_t3d;
/* The units eng_pipeline_get builds for as layered and as MSDFs
 * (rsx_fp_layered_mask, rsx_fp_msdf_mask): 0 but for the second lookup of a
 * draw that bound such a replacement. */
static u32 s_pipe_layered, s_pipe_msdf;
static u64 s_tm_gamma, s_tm_signed;
static u32 s_tm_dim[RSX_DSP_NUM_TEXTURES][2];
static int s_srgb_draw;       /* the draw eng_pipeline_get last saw packs its colour as sRGB */
/* Per thread (see rsx_draw_engine.h): the walker and the backend worker each set
 * these around their own pipeline_create calls. */
_Thread_local const rsx_prog_inputs* rsx_draw_engine_cur_prog;
_Thread_local const u8* rsx_draw_engine_cur_vp;
_Thread_local const u8* rsx_draw_engine_cur_fp;

/* The shader text eng_pipeline_get builds, from its inputs alone (the shader
 * prepare calls it again for recorded programs). The same calls in the same
 * order as before it was split out: the text must not change, it is the
 * pipeline cache's key. */
static void eng_gen_hlsl(const rsx_prog_inputs* in, const u8* vp_uc, const u8* fp_uc,
                         char* vs, u32 vs_size, char* ps, u32 ps_size,
                         int* vi_out, int* fi_out, u32* nconst, u32* dbz_bit_out)
{
    int vi = 1, fi = 1;
    u32 dbz_bit = 0;
    *nconst = 0;
    if (in->fixed) {
        snprintf(vs, vs_size, "%s", kEngFixedVS);
        snprintf(ps, ps_size, "%s", kEngFixedPS);
        *vi_out = vi; *fi_out = fi;
        if (dbz_bit_out) *dbz_bit_out = 0;
        return;
    }
    const int dyn_tex = in->dyn_tex != 0;
    const u32 cube_mask = in->cube_mask, vol_mask = in->vol_mask, dbz = in->dbz;
    rsx_vp_set_branch_bits(in->branch_bits);
    vi = rsx_vp_decompile_compact_ex(vp_uc, in->vp_bytes, in->vtex_mask, in->layout_mask, vs, vs_size);
    if (vi > 0 && in->ucp && rsx_vp_apply_user_clip(vs, vs_size, in->ucp) < 0) {
        vi = -1;
        static u32 said;
        if (PS3_LOG_FIRST(said, 8))
            fprintf(stderr, "[rsx engine] user clip planes 0x%06X: vertex program text not in the"
                            " decompiler's form, draw skipped\n", in->ucp);
    }
    rsx_vp_set_branch_bits(0);
    rsx_fp_shadow_mask = in->shadow_mask;
    rsx_fp_biased_mask = dyn_tex ? 0u : in->biased_mask;
    rsx_fp_gamma_mask = dyn_tex ? 0u : in->gamma_mask;
    rsx_fp_dynamic_tex = dyn_tex;
    rsx_fp_tex3d_mask = dyn_tex ? in->t3d : 0u;
    rsx_fp_layered_mask = dyn_tex ? s_pipe_layered : 0u;
    rsx_fp_msdf_mask = dyn_tex ? s_pipe_msdf : 0u;
    rsx_fp_srgb_out = (int)in->srgb_out;
    memcpy(rsx_fp_shadow_func, in->shadow_func, sizeof in->shadow_func);
    /* RACiT's globals-driven modes; upstream's per-call shadow/gamma/expand
     * descriptors stay off (NULL), the volume mask is upstream's. */
    fi = rsx_fp_decompile_buffered_shadow_color_expand_vol_ex(fp_uc, in->fp_bytes, in->fp_ctrl, cube_mask, vol_mask,
            NULL, NULL, NULL, ps, ps_size, nconst);
    rsx_fp_shadow_mask = 0;
    rsx_fp_biased_mask = 0;
    rsx_fp_gamma_mask = 0;
    rsx_fp_dynamic_tex = 0;
    rsx_fp_tex3d_mask = 0;
    rsx_fp_layered_mask = 0;
    rsx_fp_msdf_mask = 0;
    rsx_fp_srgb_out = 0;
    if (fi > 0 && (in->wpos_grid[0] > 1u || in->wpos_grid[1] > 1u) &&
        rsx_fp_apply_wpos_grid(ps, ps_size, in->wpos_grid[0], in->wpos_grid[1]) < 0)
        fi = -1;
    if (fi > 0 && in->alpha_test &&
        rsx_fp_apply_alpha_test_buffered(ps, ps_size, in->alpha_func) < 0)
        fi = -1;
    if (fi > 0 && dbz) {
        if (rsx_fp_apply_depth_bounds(ps, ps_size, dbz - 1u) > 0) {
            dbz_bit = 1u << (dbz - 1u);   /* read with Load: no rsx_samp[] names it */
        } else {
            static u32 said;   /* drawn unbounded rather than dropped */
            if (PS3_LOG_FIRST(said, 8))
                fprintf(stderr, "[rsx engine] depth bounds not applied to a fragment program"
                                " (unexpected text)\n");
        }
    }
    if (fi > 0 && dyn_tex) {
        /* Every 2D unit scales its coordinates by fp_texp: (1,1) unless
         * it is unnormalised, whatever it is bound to this draw. */
        if (rsx_fp_apply_unnorm_scale(ps, ps_size, 0xFFFFu & ~cube_mask,
                                      NULL, cube_mask, vol_mask) < 0)
            fi = -1;
    } else if (fi > 0 && in->unnorm_mask) {
        if (rsx_fp_apply_unnorm_scale(ps, ps_size, in->unnorm_mask,
                                      (const u32 (*)[3])in->unnorm_dim, cube_mask, vol_mask) < 0)
            fi = -1;
    }
    *vi_out = vi; *fi_out = fi;
    if (dbz_bit_out) *dbz_bit_out = dbz_bit;
}

/* The decompilers keep their modes in globals (above), so callers on other threads -- the
 * shader-key workers (rsx_shader_keys.h) -- take turns with the walker. */
void rsx_draw_engine_gen_hlsl(const rsx_prog_inputs* in, const u8* vp_uc, const u8* fp_uc,
                              char* vs, u32 vs_size, char* ps, u32 ps_size,
                              int* vi_out, int* fi_out, u32* nconst, u32* dbz_bit_out)
{
    rsx_gen_lock();
    eng_gen_hlsl(in, vp_uc, fp_uc, vs, vs_size, ps, ps_size, vi_out, fi_out, nconst, dbz_bit_out);
    rsx_gen_unlock();
}

static u32 eng_pipeline_get(const rsx_vertex_layout_plan* layout,
                            const rsx_be_render_state* rs,
                            rsx_be_format rt_fmt, u32 rt_count, int* out_fixed,
                            u32* out_tex_used, u64* out_fp_hash)
{
    *out_fixed = 1;
    *out_tex_used = 0;
    *out_fp_hash = 0;
    const u8* vp_uc = NULL;
    const u8* fp_uc = NULL;
    u32 vp_instrs = 0, fp_size = 0;
    /* No resident program pair means the built-in one; see kEngFixedVS. */
    const int fixed = !eng_guest_programs(&vp_uc, &vp_instrs, &fp_uc, &fp_size);

    const u32 fp_ctrl  = rsx_dsp_shader_control(&g.rsx);
    /* The texture-derived masks change only with texture registers: kept
     * until a texture or vertex-texture register takes a new value. */
    static struct { int valid; u32 tgen, vgen, cube, vtex, unnorm, shadow, biased, t3d, vol; u64 gamma, sgn; u32 dim[RSX_DSP_NUM_TEXTURES][2]; u8 func[16]; } mc;
    if (!mc.valid || mc.tgen != g.rsx.tex_gen_all || mc.vgen != g.rsx.vtex_gen) {
        rsx_tex_masks m;
        rsx_texture_masks(g.rsx.regs, eng_dyn_tex(), &m);
        if (m.dim3) (void)eng_tex3d_mask();   /* its notice of each new 3D texture */
        mc.cube = m.cube; mc.t3d = m.t3d & ~m.cube; mc.vtex = m.vtex; mc.vol = m.volume;
        mc.unnorm = m.unnorm; memcpy(mc.dim, m.dim, sizeof mc.dim);
        mc.shadow = m.shadow; memcpy(mc.func, m.func, sizeof mc.func);
        mc.biased = m.biased; mc.gamma = m.gamma; mc.sgn = m.sgn;
        mc.tgen = g.rsx.tex_gen_all; mc.vgen = g.rsx.vtex_gen; mc.valid = 1;
    }
    const u32 cube_mask = mc.cube;
    const u32 vtex_mask = mc.vtex;
    u32 unnorm_dim[RSX_DSP_NUM_TEXTURES][2];
    memcpy(unnorm_dim, mc.dim, sizeof unnorm_dim);
    const u32 unnorm_mask = mc.unnorm;
    u8 shadow_func[16];
    memcpy(shadow_func, mc.func, sizeof shadow_func);
    const u32 shadow_mask = mc.shadow;
    const u32 biased_mask = mc.biased;
    const u64 gamma_mask = mc.gamma;
    const int dyn_tex = eng_dyn_tex();
    s_tm_unnorm = unnorm_mask; s_tm_biased = biased_mask; s_tm_gamma = gamma_mask; s_tm_cube = cube_mask; s_tm_signed = mc.sgn;
    s_tm_t3d = dyn_tex ? mc.t3d : 0u;
    memcpy(s_tm_dim, unnorm_dim, sizeof s_tm_dim);
    /* SET_SHADER_PACKER (0x1FEC) bit 0: colour outputs are written as sRGB
     * (the RSX's sRGB-write, libgcm's fragment program gamma). A Crack in
     * Time sets it for its colour passes and clears it for the G-buffer, and
     * reads the colour back through gamma-flagged texture units, so the two
     * halves only work together. RSX_FP_SRGB_OUT=0 disables it. */
    static int s_srgb_env = -1;
    if (s_srgb_env < 0) { const char* e = getenv("RSX_FP_SRGB_OUT"); s_srgb_env = !(e && *e == '0'); }
    /* As RPCS3 has it: only 8-bit targets are packed as sRGB, and never a
     * program exporting 32-bit registers (SHADER_CONTROL 0x40) -- A Crack in
     * Time's depth-to-colour copy, whose bytes are depth, not colour. */
    const int srgb_out = s_srgb_env && (rsx_dsp_reg(&g.rsx, 0x1FECu) & 1u) &&
                         rt_fmt == RSX_BE_FMT_R8G8B8A8 && !(fp_ctrl & 0x40u) ? 1 : 0;
    s_srgb_draw = srgb_out;
    /* Upstream additions kept beside RACiT's masks: volumes (a backend with
     * texture_create_3d), user clip planes, emulated depth bounds. */
    const u32 vol_mask = g.be->texture_create_3d && g.be->texture_upload_3d ? mc.vol : 0u;
    const u32 ucp = fixed ? 0 : eng_user_clip_key();
    const u32 dbz = fixed ? 0 : s_dbz.unit;   /* eng_depth_bounds_prepare: unit + 1 */

    /* The same fragment program as the last draw (s_fpc.serial): its inline
     * constants and structure are what they were. */
    static u32 c_serial; static int c_ok; static u64 c_fhash;
    int fp_same = !fixed && c_ok && c_serial == s_fpc.serial && s_fpc.valid && fp_uc == s_fpc.ptr;
    /* A program drawn a few switches ago (the same serial, s_fpc_ways): its
     * constants and structure as they were read then. */
    eng_fp_memo* const fm = &s_fp_memo[s_fpc.serial & (ENG_FP_MEMO - 1u)];
    if (!fp_same && !fixed && s_fpc.valid && fp_uc == s_fpc.ptr && fm->serial == s_fpc.serial && fm->ptr == fp_uc) {
        g.fp_constants.count = fm->count;
        if (fm->count) memcpy(g.fp_constants.values, fm->values, (size_t)fm->count * 16u);
        c_fhash = fm->fhash; c_serial = s_fpc.serial; c_ok = 1; fp_same = 1;
    }
    if (!fp_same) {
        g.fp_constants.count = 0;   /* not the 32 KB block: consumers read `count` */
        c_ok = 0;
        if (!fixed && rsx_fp_collect_constants(fp_uc, fp_size, &g.fp_constants) < 0)
            return 0;
    }

    /* Identity: the vertex program's own bytes, the fragment program's
     * STRUCTURE (its inline constants are hoisted into the buffered block, so
     * a constant change must not be a new pipeline), the export-width bit of
     * SHADER_CONTROL, the cube and vertex-texture masks, the input layout,
     * and the structural render state. */
    s_key_salt = __atomic_load_n(&s_ps_salt, __ATOMIC_RELAXED);
    u64 key = 1469598103934665603ull ^ s_key_salt;
    u32 branch_bits = 0;
    if (fixed) {
        static const u32 fixed_tag = 0x4E464958u;   /* "XIFN" */
        key = eng_fnv1a(&fixed_tag, sizeof fixed_tag, key);
    } else {
        if (!g.vp_cache_hash) {
            g.vp_cache_hash = eng_fnv1a(vp_uc, vp_instrs * 16u, 1469598103934665603ull) | 1u;
            g.vp_uses_bbits = rsx_vp_uses_branch_bits(vp_uc, vp_instrs * 16u);
        }
        key = eng_fnv1a(&g.vp_cache_hash, sizeof g.vp_cache_hash, key);
        if (g.vp_uses_bbits) {
            branch_bits = rsx_dsp_reg(&g.rsx, 0x1FF8u);     /* TRANSFORM_BRANCH_BITS */
            key = eng_fnv1a(&branch_bits, sizeof branch_bits, key ^ 0xB8B8ull);
        }
        if (!fp_same) {
            c_fhash = rsx_fp_structural_hash(fp_uc, fp_size, 1469598103934665603ull);
            if (!c_fhash) return 0;
            c_serial = s_fpc.serial; c_ok = s_fpc.valid && fp_uc == s_fpc.ptr;
            if (c_ok) {
                const u32 n = g.fp_constants.count;
                u32 (*v)[4] = n > fm->cap ? (u32 (*)[4])realloc(fm->values, (size_t)n * 16u) : fm->values;
                if (v || !n) {
                    if (n > fm->cap) { fm->values = v; fm->cap = n; }
                    if (n) memcpy(fm->values, g.fp_constants.values, (size_t)n * 16u);
                    fm->serial = s_fpc.serial; fm->ptr = fp_uc; fm->fhash = c_fhash; fm->count = n;
                }
            }
        }
        key = eng_fnv1a(&c_fhash, sizeof c_fhash, key);
        const u32 fp_ctrl_key = fp_ctrl & 0x4Eu;   /* export width + depth export */
        key = eng_fnv1a(&fp_ctrl_key, sizeof fp_ctrl_key, key);
        key = eng_fnv1a(&cube_mask, sizeof cube_mask, key);
        if (vol_mask) key = eng_fnv1a(&vol_mask, sizeof vol_mask, key);
        key = eng_fnv1a(&vtex_mask, sizeof vtex_mask, key);
        if (ucp) key = eng_fnv1a(&ucp, sizeof ucp, key);
        if (dbz) { const u32 tag = 0x5A424400u | dbz; key = eng_fnv1a(&tag, sizeof tag, key); }
        if (dyn_tex) {
            static const u32 dyn_tag = 0x44594E54u;   /* "TNYD": a different program text */
            key = eng_fnv1a(&dyn_tag, sizeof dyn_tag, key);
            if (mc.t3d) key = eng_fnv1a(&mc.t3d, sizeof mc.t3d, key ^ 0x3D3Dull);
            if (s_pipe_layered) key = eng_fnv1a(&s_pipe_layered, sizeof s_pipe_layered, key ^ 0x1A7Eull);
            if (s_pipe_msdf) key = eng_fnv1a(&s_pipe_msdf, sizeof s_pipe_msdf, key ^ 0x3D5Full);
        } else {
            if (unnorm_mask) {
                key = eng_fnv1a(&unnorm_mask, sizeof unnorm_mask, key);
                key = eng_fnv1a(unnorm_dim, sizeof unnorm_dim, key);
            }
            if (biased_mask) key = eng_fnv1a(&biased_mask, sizeof biased_mask, key ^ 0xB1A5ull);
            if (gamma_mask) key = eng_fnv1a(&gamma_mask, sizeof gamma_mask, key ^ 0x6A33ull);
        }
        if (srgb_out) key = eng_fnv1a(&srgb_out, sizeof srgb_out, key ^ 0x5267ull);
        if (shadow_mask) {
            key = eng_fnv1a(&shadow_mask, sizeof shadow_mask, key);
            key = eng_fnv1a(shadow_func, sizeof shadow_func, key);
        }
    }
    key = eng_fnv1a(&layout->mask, sizeof layout->mask, key);
    key = eng_fnv1a(&layout->stride, sizeof layout->stride, key);
    key = eng_fnv1a(&rt_fmt, sizeof rt_fmt, key);
    /* How many colour attachments the pass will have is pipeline identity:
     * a host API matches the two against each other. */
    key = eng_fnv1a(&rt_count, sizeof rt_count, key);
    key = rsx_draw_engine_hash_render_state(rs, key);

    /* Open-addressed index (Aphelion; rebuilt by eng_pipeline_evict). */
    for (u32 h = (u32)(key ^ (key >> 29)) & (ENG_PIPE_INDEX - 1u);; h = (h + 1u) & (ENG_PIPE_INDEX - 1u)) {
        const u32 slot = g.pipe_index[h];
        if (!slot) break;
        if (g.pipelines[slot - 1u].key == key) {
            g.pipelines[slot - 1u].used = g.frames;
            *out_fixed = g.pipelines[slot - 1u].fixed;
            *out_tex_used = g.pipelines[slot - 1u].tex_used;
            *out_fp_hash = g.pipelines[slot - 1u].fp_hash;
            s_pipe_fxp = g.pipelines[slot - 1u].fxp;
            s_pipe_wind = g.pipelines[slot - 1u].wind;
            return g.pipelines[slot - 1u].handle;
        }
    }
    if (g.n_pipelines >= ENG_MAX_PIPELINES && !eng_pipeline_evict()) return 0;

    u32 handle = 0;
    int vi = 1, fi = 1;
    u32 nconst = 0;
    u32 dbz_bit = 0;
    const u64 hp0_ = eng_ticks();
    static rsx_prog_inputs pin;
    memset(&pin, 0, sizeof pin);
    pin.version = RSX_PROG_INPUTS_VERSION;
    pin.fixed = fixed ? 1u : 0u;
    if (!fixed) {
        pin.vp_bytes = vp_instrs * 16u; pin.fp_bytes = fp_size;
        pin.vtex_mask = vtex_mask; pin.layout_mask = layout->mask; pin.branch_bits = branch_bits;
        pin.fp_ctrl = fp_ctrl; pin.cube_mask = cube_mask; pin.shadow_mask = shadow_mask;
        pin.biased_mask = biased_mask; pin.dyn_tex = dyn_tex ? 1u : 0u; pin.t3d = mc.t3d;
        pin.srgb_out = srgb_out ? 1u : 0u; pin.gamma_mask = gamma_mask;
        pin.alpha_test = rs->alpha_test_enable ? 1u : 0u; pin.alpha_func = rs->alpha_func;
        pin.unnorm_mask = unnorm_mask;
        for (u32 u = 0; u < RSX_DSP_NUM_TEXTURES; u++) {
            pin.unnorm_dim[u][0] = unnorm_dim[u][0]; pin.unnorm_dim[u][1] = unnorm_dim[u][1];
            pin.unnorm_dim[u][2] = 1u;
            if (!dyn_tex && (unnorm_mask & (1u << u))) {
                rsx_dsp_texture t3;
                rsx_dsp_get_texture(&g.rsx, u, &t3);
                pin.unnorm_dim[u][2] = t3.depth ? t3.depth : 1u;
            }
        }
        memcpy(pin.shadow_func, shadow_func, sizeof pin.shadow_func);
        pin.vol_mask = vol_mask; pin.ucp = ucp; pin.dbz = dbz;
    }
    /* Kept from the start's program-list rescan when this pair was recorded: about 0.2 ms
     * a pair saved, and a new area brings a hundred at once. */
    u64 memo_key = rsx_hlsl_memo_key((const u8*)&pin, (u32)sizeof pin, vp_uc, pin.vp_bytes, fp_uc, pin.fp_bytes);
    /* A replacement's variant (s_pipe_layered, s_pipe_msdf) is not in pin, which keeps
     * the recorded layout: its text is memoised under its own key. */
    if (s_pipe_layered | s_pipe_msdf) {
        const u32 vm[2] = { s_pipe_layered, s_pipe_msdf };
        memo_key = eng_fnv1a(vm, sizeof vm, memo_key ^ 0x7EC7ull);
    }
    const int memo = rsx_hlsl_memo_get(memo_key, s_vs_hlsl, (u32)sizeof s_vs_hlsl, s_ps_hlsl, (u32)sizeof s_ps_hlsl,
                                       &vi, &fi, &nconst, &dbz_bit);
    if (memo != 1) {
        rsx_draw_engine_gen_hlsl(&pin, vp_uc, fp_uc, s_vs_hlsl, sizeof s_vs_hlsl,
                                 s_ps_hlsl, sizeof s_ps_hlsl, &vi, &fi, &nconst, &dbz_bit);
        if (memo == 2) (void)rsx_hlsl_memo_check(memo_key, s_vs_hlsl, s_ps_hlsl, vi, fi, nconst, dbz_bit);
    }
    if (!fixed && fi > 0 && nconst != g.fp_constants.count) fi = -1;
    /* The vertex hook runs first, so a game can pair a pixel patch with a vertex
     * patch of the same pipeline (shell fur); it sees the pixel text as translated. */
    int vs_used = 0, ps_used = 0;
    { const rsx_vs_replace_fn rv = __atomic_load_n(&s_vs_replace, __ATOMIC_ACQUIRE);
      if (rv && !fixed && vi > 0 && fi > 0) {
          const char* r = rv(g.vp_cache_hash, eng_fp_debug_hash(fp_uc, fp_size), s_vs_hlsl, s_ps_hlsl);
          const size_t n = r ? strlen(r) : 0;
          if (n && n < sizeof s_vs_hlsl) { memcpy(s_vs_hlsl, r, n + 1); vs_used = 1; } } }
    { const rsx_ps_replace_fn rp = __atomic_load_n(&s_ps_replace, __ATOMIC_ACQUIRE);
      /* Replacements are written against the dynamic texture modes' constant layout. */
      if (rp && !fixed && fi > 0 && eng_dyn_tex()) {
          const char* r = rp(eng_fp_debug_hash(fp_uc, fp_size), s_ps_hlsl);
          if (r && !rsx_draw_engine_fx_lights_ok && strstr(r, "rsx_fx_lights")) r = NULL;
          const size_t n = r ? strlen(r) : 0;
          if (n && n < sizeof s_ps_hlsl) { memcpy(s_ps_hlsl, r, n + 1); ps_used = 1; } } }
    if (vi > 0 && fi > 0) {
        /* What the text came from, for the backend's program record -- not
         * when a replacement changed the text. */
        rsx_draw_engine_cur_prog = vs_used || ps_used ? NULL : &pin;
        rsx_draw_engine_cur_vp = fixed ? NULL : vp_uc;
        rsx_draw_engine_cur_fp = fixed ? NULL : fp_uc;
        const u64 hb0_ = eng_ticks();
        handle = g.be->pipeline_create(g.be->user, s_vs_hlsl, s_ps_hlsl, rs,
                                       layout, layout->stride, rt_fmt, rt_count);
        COUNT_TICKS(pipeline_backend_ticks, hb0_);
        rsx_draw_engine_cur_prog = NULL; rsx_draw_engine_cur_vp = rsx_draw_engine_cur_fp = NULL;
    }
    const u64 fp_hash = fixed ? 0 : eng_fp_debug_hash(fp_uc, fp_size);
    if (DIAG(RSX_DIAG_SHADERS)) {
        rsx_diag_shader s = { s_vs_hlsl, s_ps_hlsl, fixed ? NULL : fp_uc, fp_size, 0, 0, fp_ctrl, fp_hash, handle };
        s.fp_offset = rsx_dsp_fragment_program(&g.rsx, &s.fp_location);
        rsx_diag_shader_made(&s);
    }
    COUNT(pipelines, 1); COUNT_TICKS(pipeline_ticks, hp0_);
    /* The first 32 pipelines, and every failure (its own cap): a failed pair
     * drops every draw that uses it, silently, for the rest of the run -- in
     * A Crack in Time the level's resolve/composite passes, so the scene was
     * rendered and never reached the display. */
    { static u32 logs = 0, fails = 0;
      if (logs < 32 || (!handle && fails < 64)) {
        logs++; if (!handle) fails++;
        fprintf(stderr, "[rsx engine] pipeline #%u %016llx: %s vp %d (%u instrs), fp %d (%u bytes, ctrl 0x%X),"
                        " %u/%u constants, rt fmt %d x%u, vtx mask 0x%X stride %u -> %s\n",
                g.n_pipelines, (unsigned long long)key, fixed ? "built-in" : "guest",
                vi, vp_instrs, fi, fp_size, fp_ctrl, nconst, g.fp_constants.count,
                (int)rt_fmt, rt_count, (unsigned)layout->mask, (unsigned)layout->stride,
                handle ? "ok" : "FAILED (draw dropped)"); } }
    for (u32 h = (u32)(key ^ (key >> 29)) & (ENG_PIPE_INDEX - 1u);; h = (h + 1u) & (ENG_PIPE_INDEX - 1u))
        if (!g.pipe_index[h]) { g.pipe_index[h] = g.n_pipelines + 1u; break; }
    g.pipelines[g.n_pipelines].key = key;
    g.pipelines[g.n_pipelines].fp_hash = fp_hash;
    g.pipelines[g.n_pipelines].handle = handle;
    g.pipelines[g.n_pipelines].fixed = (u8)fixed;
    g.pipelines[g.n_pipelines].tex_used =
        (u16)(fixed ? 0xFFFFu : (eng_sampled_units(s_ps_hlsl) | dbz_bit));
    *out_tex_used = g.pipelines[g.n_pipelines].tex_used;
    *out_fp_hash = fp_hash;
    g.pipelines[g.n_pipelines].used = g.frames;
    g.pipelines[g.n_pipelines].fxp = s_pipe_fxp = (u8)(!fixed && strstr(s_ps_hlsl, "rsx_fx_params") != NULL);
    g.pipelines[g.n_pipelines].wind = s_pipe_wind = (u8)(fixed || !strstr(s_vs_hlsl, "ph_wind(") ? 0u
        : 1u | (strstr(s_vs_hlsl, "// ph_wind_mark") ? 2u : 0u));
    g.n_pipelines++;
    *out_fixed = fixed;
    return handle;
}

void rsx_draw_engine_reset_geometry(void)
{
    if (g.ready) rsx_geom_reset(s_geometry, g.be, g.frames);
}

/* ---- sink ---------------------------------------------------------------- */

/* Which texture units this draw binds, and from where: a unit naming a
 * registered colour surface samples that live target rather than guest
 * memory (every post-process, shadow and reflection in a PS3 title is a
 * render-to-texture read back through a texture unit), a unit naming a
 * tracked zeta in DEPTH24_D8 samples its snapshot, and everything else is a
 * guest upload. */
static u32 s_tex_from_gpu;   /* units bound to a target, a depth buffer or a copy of one, not a cached texture */
typedef struct { rsx_dsp_texture t; u32 handle; rsx_be_sampler_desc samp; u32 frame, epoch; int valid;
                 int rt; u32 slot; u32 gen; int enabled; int multi; } eng_unit_memo;
/* Units that sample a colour target whose last draw packed it as sRGB. */
static u32 s_tex_srgb_src;
/* This draw's targets that it also samples, through a copy (sink_bind_textures):
 * its own write leaves that copy current (sink_end). */
static u32 s_own_read[RSX_BE_MAX_COLOR_TARGETS], s_n_own_read;
/* RSX_ENG_SNAP_REUSE=0: a fresh copy for every draw that reads its own target. */
static int eng_snap_reuse(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("RSX_ENG_SNAP_REUSE"); on = !(e && *e == '0'); }
    return on;
}
/* A target or depth buffer a draw SAMPLES is in use as much as one it draws
 * into. Only binds counted before, so a target drawn once and read every
 * frame since (an environment map, a cached UI layer) looked idle: once the
 * game had streamed in enough new targets to fill the list -- a few minutes
 * of play in A Crack in Time -- it was the one recycled, and every read of it
 * from then on decoded raw VRAM instead (stripes, noise, neon). */
static inline void eng_surf_touch(u32 i) { if (i < g.n_surfaces) g.surfaces[i].last_use = ++g.surf_serial; }
/* The game has written this depth buffer's memory since our last depth
 * write or clear into it: on the PS3 that memory now holds the game's bytes
 * (VRAM a shadow map used, reused for streamed level textures), so neither a
 * colour read (depth as colour) nor a depth read may take the stale GPU copy.
 * Only pages wholly inside the buffer count -- a neighbour's writes to a
 * shared edge page must not hide a live shadow map. Once per frame. */
static int eng_zdepth_overwritten(u32 i)
{
    if (i >= g.n_zdepths) return 0;
    eng_zdepth* z = &g.zdepths[i];
    if (!rsx_ww_on() || !z->handle || !z->last_write || !z->ww_epoch) return 0;
    if (z->ww_check_frame == g.frames + 1u) return z->ww_stale;
    z->ww_check_frame = g.frames + 1u;
    const u8 st = (u8)rsx_draw_engine_overwritten(&s_eng_mem, z->location, z->offset, z->w * z->h * 4u, z->ww_epoch);
    if (st && !z->ww_stale) { static unsigned long long n; ++n;
        if (n <= 24 || (n & (n - 1)) == 0)
            fprintf(stderr, "[rsx engine] depth %u:0x%08X %ux%u overwritten by the game since its last write: reads decode memory (%llu so far)%c",
                    z->location, z->offset, z->w, z->h, n, 10); }
    z->ww_stale = st;
    return st;
}

/* A compressed (DXT) texture read resolved to a render target or a depth
 * buffer: no draw produces DXT, so this is a level texture shadowed by a
 * stale GPU object -- the neon/striped signature. Logged per address. */
static void eng_tex_suspect(const rsx_dsp_texture* t, const char* src, u32 w, u32 h)
{
    const u32 f = t->format & 0x9Fu;
    if (f != 0x86u && f != 0x87u && f != 0x88u) return;
    static u32 seen[64]; static u32 ns; static unsigned long long n;
    ++n;
    for (u32 i = 0; i < ns; i++) if (seen[i] == t->offset) return;
    if (ns < 64u) seen[ns++] = t->offset; else return;
    fprintf(stderr, "[tex-suspect] frame %u: DXT texture %u:0x%08X %ux%u fmt 0x%02X bound from a %s (%ux%u) -- %llu such reads%c",
            g.frames, t->location, t->offset, t->width, t->height, t->format, src, w, h, n, 10);
}

static inline void eng_z_touch(u32 i) { if (i < g.n_zdepths) g.zdepths[i].last_use = ++g.surf_serial; }
static eng_unit_memo s_unit_memo[RSX_BE_MAX_TEXTURES];
/* A colour-target answer at an address other targets or a depth buffer share
 * (mm->multi) also needs the lookup to pick the same target, that target
 * drawn, and no written depth buffer there that would be read as colour
 * instead (sink_bind_textures' depth-as-colour rule; when one is there and no
 * target at the address has been drawn, the unit is resolved again). */
static int eng_unit_multi_ok(const eng_unit_memo* mm)
{
    const rsx_dsp_texture* t = &mm->t;
    if (eng_surface_find(t->location, t->offset, t->width, t->height) != mm->slot) return 0;
    if (!g.surfaces[mm->slot].last_write) return 0;
    for (u32 i = eng_z_first(t->location, t->offset); i != ENG_INVALID; i = eng_z_next(i))
        if (g.zdepths[i].handle && g.zdepths[i].had_write && !eng_zdepth_overwritten(i)) {
            for (u32 j = eng_surf_first(t->location, t->offset); j != ENG_INVALID; j = eng_surf_next(j))
                if (g.surfaces[j].color_written) return 1;
            return 0;
        }
    return 1;
}
/* A colour target bigger than the texture a unit declares at its address:
 * the texture is its top-left width x height, which is what the RSX reads
 * (rows at the target's pitch). The fraction goes to fp_texp[u].xy. A Crack
 * in Time copies one screen patch per heat-haze particle into a copy target
 * sized for the largest patch so far; sampled whole, each particle showed a
 * stretched block of the scene with the unwritten rows below it in black. */
static float s_tex_sub[RSX_BE_MAX_TEXTURES][2];
/* A colour target read through Y16_X16 (0x95): the RSX takes each 32-bit
 * texel's bytes as two 16-bit numbers -- A:R and G:B -- where a sampled RGBA8
 * view gives four 8-bit ones. A Crack in Time copies its scene depth (read as
 * colour) into a 512x352 ARGB8 target and its water reads it back this way
 * for the depth under the surface; with four bytes in place of two halves
 * every pixel came out "deep": flat opaque teal. The unit is bound with an
 * identity view and fp_texp[u].z carries the remap for the shader to apply
 * after rebuilding the halves (rsx_texmode): 16 | sel A,R,G,B << 5,8,11,14,
 * each sel 0..3 = component of (Y, X, 0, 1), 4 = zero, 5 = one. */
static u32 s_tex_reint[RSX_BE_MAX_TEXTURES];
/* The units whose s_tex_sub / s_tex_reint may hold other than 1, 1 / 0: only
 * those are put back at the next bind (most draws bind no copy target). */
static u32 s_tex_set = 0xFFFFu;
static inline u32 eng_tex_reint_code(const rsx_dsp_texture* t, u32 slot)
{
    if ((t->format & 0x9Fu) != 0x95u || slot >= g.n_surfaces || g.surfaces[slot].fmt != RSX_BE_FMT_R8G8B8A8) return 0;
    u8 sel[4];
    rsx_texture_component_remap(t->remap & 0xFFFFu, 0x95u, sel);
    return 16u | ((u32)sel[0] << 5) | ((u32)sel[1] << 8) | ((u32)sel[2] << 11) | ((u32)sel[3] << 14);
}
/* A copy target read as a smaller texture with clamped addressing (CLAMP,
 * CLAMP_TO_EDGE, MIRROR_ONCE*): the RSX clamps at the texture's own edge, the
 * sampler here at the target's, past texels no blit filled. A Crack in Time's
 * Dynamo of Doom copies the scene into 0x0205F100 (464x352 of a 512x512
 * target) and bends it through a lens; the bent reads past the right edge came
 * out a black band. The target's texels past the texture become copies of its
 * last column and row, once per texture size and target write. Only copy
 * targets: what lies past the texture there is no image the game drew. */
static void eng_copy_target_edges(const rsx_dsp_texture* t, u32 slot)
{
    if (slot >= g.n_surfaces || !g.be->blit) return;
    eng_surface* s = &g.surfaces[slot];
    const u32 w = t->width, h = t->height;
    if (s->rsx_fmt || !s->copy_h || !s->handle || !w || !h || h > s->copy_h || w > s->w || h > s->h ||
        (w == s->w && h == s->h)) return;
    if (s->edge_w == w && s->edge_h == h && s->edge_serial == s->last_write) return;
    const u32 ws = t->wrap & 0xFu, wt = (t->wrap >> 8) & 0xFu;
    const int cs = ws == 3u || ws == 5u || ws == 6u || ws == 8u, ct = wt == 3u || wt == 5u || wt == 6u || wt == 8u;
    if (cs && w < s->w) g.be->blit(g.be->user, s->handle, w - 1u, 0, 1, h, s->handle, w, 0, s->w - w, h);
    if (ct && h < s->h) g.be->blit(g.be->user, s->handle, 0, h - 1u, w, 1, s->handle, 0, h, w, s->h - h);
    if (cs && ct && w < s->w && h < s->h)
        g.be->blit(g.be->user, s->handle, w - 1u, h - 1u, 1, 1, s->handle, w, h, s->w - w, s->h - h);
    s->edge_w = w; s->edge_h = h; s->edge_serial = s->last_write;
}

static inline void eng_tex_sub_set(u32 u, const rsx_dsp_texture* t, u32 slot)
{
    eng_copy_target_edges(t, slot);
    float x = 1.0f, y = 1.0f;
    if (slot < g.n_surfaces) {
        const eng_surface* s = &g.surfaces[slot];
        if (t->width && s->w > t->width) x = (float)t->width / (float)s->w;
        if (t->height && s->h > t->height) y = (float)t->height / (float)s->h;
    }
    s_tex_sub[u][0] = x; s_tex_sub[u][1] = y;
    s_tex_reint[u] = eng_tex_reint_code(t, slot);
    s_tex_set |= 1u << u;
}
/* The units the draw's fragment program samples; every unit for the built-in
 * program. A title leaves units of earlier passes enabled -- its display
 * buffer, a depth buffer -- and resolving each of those for every draw (a
 * colour target with a depth buffer at its address, a depth buffer read as
 * colour) was most of the texture stage: Axiom, ~3 such units a draw. A unit
 * the program never samples cannot change the picture. */
static u32 eng_fp_tex_mask(void)
{
    const u8* vp = NULL; const u8* fp = NULL; u32 vi = 0, fs = 0;
    if (!eng_guest_programs(&vp, &vi, &fp, &fs)) return 0xFFFFu;
    eng_fp_memo* const m = &s_fp_memo[s_fpc.serial & (ENG_FP_MEMO - 1u)];
    if (!s_fpc.valid || m->tserial != s_fpc.serial || m->tptr != fp) {
        const u32 mask = rsx_fp_texture_mask(fp, fs);
        if (!s_fpc.valid) return mask;
        m->texmask = mask; m->tserial = s_fpc.serial; m->tptr = fp;
    }
    return m->texmask;
}

static u32 sink_bind_textures(const u32* target_slots, u32 n_targets,
                              u32 current_zslot, u32 fp_mask,
                              u32 textures[RSX_BE_MAX_TEXTURES],
                              rsx_be_sampler_desc samplers[RSX_BE_MAX_TEXTURES])
{
    u32 mask = 0;
    s_tex_srgb_src = 0; s_tex_from_gpu = 0;
    s_n_own_read = 0;
    s_tex_sstore = 0;   /* the cache-bound units in offset-binary form (eng_signed_store_ok), as each is bound */
    for (u32 m = s_tex_set; m; m &= m - 1u) {
        const u32 u = (u32)__builtin_ctz(m);
        s_tex_sub[u][0] = s_tex_sub[u][1] = 1.0f; s_tex_reint[u] = 0;
    }
    s_tex_set = 0;
    /* The units the program samples, lowest first: most draws sample two or three of 16. */
    for (u32 left = fp_mask & ((1u << RSX_BE_MAX_TEXTURES) - 1u); left; left &= left - 1u) {
        const u32 u = (u32)__builtin_ctz(left);
        rsx_dsp_texture t;
        /* Registers unchanged since the unit was resolved (tex_gen), and
         * nothing it depended on changed: the same answer, without decoding. */
        { eng_unit_memo* mm = &s_unit_memo[u];
          int own = 0;
          if (mm->valid && mm->rt)
              for (u32 k = 0; k < n_targets; k++) if (target_slots[k] == mm->slot) own = 1;
          if (mm->valid && mm->gen == g.rsx.tex_gen[u] && !own && mm->epoch == g.bind_epoch &&
              (mm->rt || mm->frame == g.frames) && !(mm->rt && eng_surface_overwritten(mm->slot)) &&
              !(mm->multi && !eng_unit_multi_ok(mm))) {
              if (!mm->enabled) continue;
              mask |= 1u << u;
              textures[u] = mm->handle; samplers[u] = mm->samp; COUNT(units_kept, 1);
              if (mm->rt) s_tex_from_gpu |= 1u << u;
              if (!mm->rt && eng_signed_store_ok(&mm->t)) s_tex_sstore |= 1u << u;
              if (mm->rt) { eng_surf_touch(mm->slot); eng_tex_sub_set(u, &mm->t, mm->slot);
                            if (g.surfaces[mm->slot].srgb_written) s_tex_srgb_src |= 1u << u; }
              continue;
          } }
        rsx_dsp_get_texture(&g.rsx, u, &t);
        if (!t.enabled) {
            eng_unit_memo* mm = &s_unit_memo[u];
            mm->valid = 1; mm->enabled = 0; mm->rt = 1; mm->slot = ENG_INVALID; mm->multi = 0;
            mm->gen = g.rsx.tex_gen[u]; mm->epoch = g.bind_epoch;
            mm->t = t; mm->handle = 0;                  /* nothing of an earlier answer survives */
            continue;
        }
        mask |= 1u << u;
        /* The unit resolved to the texture cache last time, with the same
         * registers, this frame, and nothing that could redirect it since:
         * the same texture and sampler. Most draws rebind what the one
         * before bound; resolving every unit again was ~a third of a draw. */
        { eng_unit_memo* mm = &s_unit_memo[u];
          int own = 0;
          if (mm->valid && mm->rt)
              for (u32 k = 0; k < n_targets; k++) if (target_slots[k] == mm->slot) own = 1;
          if (mm->valid && mm->enabled && !own && (mm->rt || mm->frame == g.frames) && mm->epoch == g.bind_epoch &&
              !(mm->rt && eng_surface_overwritten(mm->slot)) && !memcmp(&mm->t, &t, sizeof t) &&
              !(mm->multi && !eng_unit_multi_ok(mm))) {
              textures[u] = mm->handle; samplers[u] = mm->samp; COUNT(units_kept, 1);
              if (mm->rt) s_tex_from_gpu |= 1u << u;
              if (!mm->rt && eng_signed_store_ok(&mm->t)) s_tex_sstore |= 1u << u;
              if (mm->rt) { eng_surf_touch(mm->slot); eng_tex_sub_set(u, &mm->t, mm->slot);
                            if (g.surfaces[mm->slot].srgb_written) s_tex_srgb_src |= 1u << u; }
              mm->gen = g.rsx.tex_gen[u];
              continue;
          }
          mm->valid = 0; }
        COUNT(units_resolved, 1);
        rsx_draw_engine_decode_sampler(t.filter, t.wrap, t.control0, t.border_color, &samplers[u]);
        if (rsx_msaa_resolves(t.filter)) samplers[u].min_linear = samplers[u].mag_linear = 1;

        /* A colour read of a depth buffer whose colour twin nothing has drawn
         * into: its raw D24S8 bytes (eng_zdepth_as_color). */
        if (!eng_is_depth_fmt(t.format)) {
            u32 zi = ENG_INVALID;
            for (u32 i = eng_z_first(t.location, t.offset); i != ENG_INVALID; i = eng_z_next(i))
                if (g.zdepths[i].handle && g.zdepths[i].had_write && !eng_zdepth_overwritten(i)) { zi = i; break; }
            if (zi != ENG_INVALID) {
                int twin_drawn = 0;
                for (u32 i = eng_surf_first(t.location, t.offset); i != ENG_INVALID; i = eng_surf_next(i))
                    if (g.surfaces[i].color_written) { twin_drawn = 1; break; }
                if (!twin_drawn) {
                    const u32 ac = eng_zdepth_as_color(zi);
                    if (ac) {
                        const u32 view = g.be->surface_view
                            ? g.be->surface_view(g.be->user, ac, t.remap & 0xFFFFu, t.format) : 0;
                        textures[u] = view ? view : ac;
                        s_tex_from_gpu |= 1u << u;
                        eng_tex_suspect(&t, "depth buffer", g.zdepths[zi].w, g.zdepths[zi].h);
                        eng_z_touch(zi);
                        continue;
                    }
                }
            }
        }

        /* A depth-format read wants whichever was written last at that
         * address: the depth buffer, unless a colour draw came after it. A
         * Crack in Time's shadow passes bind a colour target at each shadow
         * map's own address with colour writes off, and its bloom later
         * reuses the start of the shadow pool as a colour target; picking the
         * colour target there handed the shadow compare a never-written image
         * (depth 0) -- Ratchet's whole shadow volume came out shadowed. */
        if (eng_is_depth_fmt(t.format)) {
            u64 colour_last = 0;
            for (u32 i = eng_surf_first(t.location, t.offset); i != ENG_INVALID; i = eng_surf_next(i))
                if (g.surfaces[i].color_written && g.surfaces[i].last_write > colour_last)
                    colour_last = g.surfaces[i].last_write;
            for (u32 i = eng_z_first(t.location, t.offset); i != ENG_INVALID; i = eng_z_next(i))
                if (current_zslot != i && g.zdepths[i].had_write && g.zdepths[i].last_write > colour_last &&
                    !eng_zdepth_overwritten(i)) {
                    const u32 snap = eng_zdepth_snapshot_ex(i, t.width, t.height, 0);
                    if (snap) { textures[u] = snap; s_tex_from_gpu |= 1u << u; eng_z_touch(i); }
                    break;
                }
            if (textures[u]) continue;
        }

        int sampled = -1;
        /* A compressed (DXT) texture is never a render target -- no draw
         * produces DXT -- so it decodes memory even when a target sits at its
         * address, as the RSX would. The install movie's subtitle bar (Qwark,
         * gc1_nstal_fmv) is a quad textured with a 16x16 DXT1 at local 0x0,
         * which is display buffer 0: sampled as that target, the bar showed
         * the picture on every other flip (the "black flicker at the bottom";
         * owner, 0.8). Decoded, it is black, as on the PS3. */
        const u32 tfmt = t.format & 0x9Fu;
        const int dxt = tfmt == 0x86u || tfmt == 0x87u || tfmt == 0x88u;
        if (dxt && eng_surface_find(t.location, t.offset, t.width, t.height) != ENG_INVALID)
            eng_tex_suspect(&t, "colour target (decoded from memory instead)", t.width, t.height);
        for (u32 i = dxt ? ENG_INVALID : eng_surface_find(t.location, t.offset, t.width, t.height); i != ENG_INVALID; ) {
            /* Not one this draw writes: reading a target a pass is writing
             * is undefined on every API, and an MRT set writes more than
             * one of them. */
            int own = 0;
            for (u32 k = 0; k < n_targets; k++) if (target_slots[k] == i) own = 1;
            if (own) {
                /* Sample a copy taken now: what the target held before this
                 * draw, which is what an in-place pass (a multisample resolve
                 * into the buffer it reads) needs. Without a copy the texture
                 * cache read guest memory, which the GPU never wrote: black. */
                /* Taken again only when something other than a draw reading
                 * the copy has written the target since. A run of distortion
                 * draws (the Rift Inducer's vortex, the time bomb's sphere)
                 * copied the whole scaled target for every draw: a full-screen
                 * copy and a full GPU barrier each. Those draws now share one
                 * copy, as the RSX's texture cache would give them; anything
                 * else drawn, cleared or blitted into the target takes a new one. */
                eng_surface* sf = &g.surfaces[i];
                u32 snap = 0;
                if (eng_snap_reuse() && sf->own_snap && sf->own_snap_of == sf->handle && sf->own_snap_at == sf->last_write)
                    snap = sf->own_snap;
                else if (g.be->color_snapshot) {
                    snap = g.be->color_snapshot(g.be->user, sf->handle, sf->w, sf->h);
                    sf->own_snap = snap; sf->own_snap_of = sf->handle; sf->own_snap_at = sf->last_write;
                }
                if (snap) {
                    textures[u] = snap; sampled = -2; s_tex_from_gpu |= 1u << u; eng_surf_touch(i);
                    if (s_n_own_read < RSX_BE_MAX_COLOR_TARGETS) s_own_read[s_n_own_read++] = i;
                }
                break;
            }
            /* A target the GPU never wrote (created by a pass with colour
             * writes off -- the shadow passes bind one at each shadow map's
             * address -- and never cleared) holds only the guest memory it was
             * seeded with: guest memory is the truth, and once the game streams
             * level textures into that memory the target is a stale RGBA copy
             * of old bytes -- the neon/striped textures after menus, vendors
             * and long play. Use one at that address the GPU did write, or
             * decode memory. */
            if (!g.surfaces[i].last_write) {
                u32 alt = ENG_INVALID;
                for (u32 j = eng_surf_first(t.location, t.offset); j != ENG_INVALID; j = eng_surf_next(j))
                    if (g.surfaces[j].last_write && (alt == ENG_INVALID || g.surfaces[j].last_write > g.surfaces[alt].last_write))
                        alt = j;
                { static unsigned long long n_unw; ++n_unw;
                  if (n_unw <= 24 || (n_unw & (n_unw - 1)) == 0)
                      fprintf(stderr, "[rsx engine] texture %u:0x%08X %ux%u fmt 0x%02X: the target there (%ux%u) was never drawn or cleared -> %s (%llu so far)%c",
                              t.location, t.offset, t.width, t.height, t.format, g.surfaces[i].w, g.surfaces[i].h,
                              alt != ENG_INVALID ? "another target there" : "decoding memory", n_unw, 10); }
                if (alt == ENG_INVALID) { sampled = -1; break; }
                i = alt;
                own = 0;
                for (u32 k = 0; k < n_targets; k++) if (target_slots[k] == i) own = 1;
                if (own) { sampled = -1; break; }
            }
            sampled = eng_surface_overwritten(i) ? -1 : (int)i;
            if (sampled < 0) { static unsigned long long n_ow; ++n_ow;
                if (n_ow <= 24 || (n_ow & (n_ow - 1)) == 0)
                    fprintf(stderr, "[rsx engine] texture %u:0x%08X %ux%u fmt 0x%02X: target there overwritten by the game -> decoding memory (%llu so far)%c",
                            t.location, t.offset, t.width, t.height, t.format, n_ow, 10); }
            break;
        }
        if (sampled == -2) continue;           /* own target: snapshot bound */
        if (sampled >= 0) {
            /* Each pairing of a target's format with the texture format it is
             * read through, once: a format the view cannot express (two
             * 16-bit halves, a float in four bytes) is a picture bug. */
            { static u32 seen[64]; static int ns;
              const u32 k = ((u32)g.surfaces[sampled].fmt << 24) | ((t.format & 0x9Fu) << 16) | (t.remap & 0xFFFFu);
              int found = 0; for (int i = 0; i < ns; i++) if (seen[i] == k) { found = 1; break; }
              if (!found && ns < 64) { seen[ns++] = k;
                  fprintf(stderr, "[rsx engine] target 0x%08X (%ux%u, be fmt %u) read as texture fmt 0x%02X remap %04X %ux%u%c",
                          g.surfaces[sampled].offset, g.surfaces[sampled].w, g.surfaces[sampled].h, (unsigned)g.surfaces[sampled].fmt,
                          t.format & 0x9Fu, t.remap & 0xFFFFu, t.width, t.height, 10); } }
            /* A reinterpreting read (eng_tex_reint_code) wants the raw bytes. */
            eng_tex_suspect(&t, "colour target", g.surfaces[sampled].w, g.surfaces[sampled].h);
            const int reint = eng_dyn_tex() && eng_tex_reint_code(&t, (u32)sampled) != 0;
            const u32 view = g.be->surface_view
                ? g.be->surface_view(g.be->user, g.surfaces[sampled].handle,
                                     reint ? 0xAAE4u : (t.remap & 0xFFFFu), reint ? 0x85u : t.format)
                : 0;
            textures[u] = view ? view : g.surfaces[sampled].handle;
            s_tex_from_gpu |= 1u << u;
            if (g.surfaces[sampled].srgb_written) s_tex_srgb_src |= 1u << u;
            eng_surf_touch((u32)sampled);
            eng_tex_sub_set(u, &t, (u32)sampled);
            /* The same view until a target or depth buffer comes or goes
             * (bind_epoch), whatever frame it is. A title leaves spare units
             * pointing at its display buffer, so most draws resolved several
             * of these each time. Where other targets or a depth buffer share
             * the address (A Crack in Time's G-buffer and shadow targets: ~half
             * of all draws) the lookup is checked again each draw
             * (eng_unit_multi_ok). A depth-format read is not kept: which of
             * depth or colour was written last decides it. */
            if (!eng_is_depth_fmt(t.format)) {
                eng_unit_memo* mm = &s_unit_memo[u];
                mm->t = t; mm->handle = textures[u]; mm->samp = samplers[u];
                mm->frame = g.frames; mm->epoch = g.bind_epoch; mm->valid = 1;
                mm->multi = !(eng_z_first(t.location, t.offset) == ENG_INVALID &&
                              eng_surf_next((u32)sampled) == ENG_INVALID &&
                              eng_surf_first(t.location, t.offset) == (u32)sampled);
                mm->rt = 1; mm->slot = (u32)sampled;
                mm->gen = g.rsx.tex_gen[u]; mm->enabled = 1;
            }
            continue;
        }
        if (eng_is_depth_fmt(t.format)) {
            for (u32 i = eng_z_first(t.location, t.offset); i != ENG_INVALID; i = eng_z_next(i))
                if (current_zslot != i) {
                    const u32 snap = eng_zdepth_snapshot_ex(i, t.width, t.height, 0);
                    if (snap) { textures[u] = snap; s_tex_from_gpu |= 1u << u; eng_z_touch(i); }
                    break;
                }
            if (textures[u]) continue;
        }
        /* Always, rarely: a shadow compare that found no depth buffer drawn
         * reads memory the GPU never wrote -- a whole light volume dark. */
        if (eng_is_depth_fmt(t.format)) { static unsigned long long n; ++n;
            if (n <= 16 || (n & (n - 1)) == 0) {
                u32 nz = 0, wr = 0; for (u32 i = eng_z_first(t.location, t.offset); i != ENG_INVALID; i = eng_z_next(i)) { nz++; wr |= (u32)g.zdepths[i].had_write; }
                fprintf(stderr, "[rsx engine] depth read %u:0x%08X %ux%u found no depth buffer drawn there (%u there, written %u) -> memory, frame %u (%llu so far)%c",
                        t.location, t.offset, t.width, t.height, nz, wr, g.frames, n, 10); } }
        if (eng_signed_store_ok(&t)) s_tex_sstore |= 1u << u;
        {
          const u32 epoch0 = g.bind_epoch;
        textures[u] = eng_texture_slot(t.location, t.offset, t.format,
                                       t.width, eng_tex3d_ok(&t) ? t.height * t.depth : t.height,
                                       eng_tex3d_ok(&t) ? 1u : t.mipmaps, t.pitch,
                                       (int)t.cubemap, (t.remap & 0xFFFFu) |
                                       (eng_signed_store_ok(&t) ? ENG_REMAP_SIGNED_STORE : 0u),
                                       (!eng_tex3d_ok(&t) && t.dimension == 3 && !t.cubemap) ? t.depth : 1u,
                                       eng_tex3d_ok(&t));
          if (textures[u] && g.bind_epoch == epoch0) {
              eng_unit_memo* mm = &s_unit_memo[u];
              mm->t = t; mm->handle = textures[u]; mm->samp = samplers[u];
              mm->frame = g.frames; mm->epoch = g.bind_epoch; mm->valid = 1; mm->multi = 0;
              mm->rt = 0; mm->slot = ENG_INVALID;
              mm->gen = g.rsx.tex_gen[u]; mm->enabled = 1;
          } }
    }
    return mask;
}

static u32 sink_bind_vertex_textures(
    u32 vtex_mask, u32 textures[RSX_BE_MAX_VERTEX_TEXTURES],
    rsx_be_sampler_desc samplers[RSX_BE_MAX_VERTEX_TEXTURES])
{
    u32 bound = 0;
    for (u32 u = 0; u < RSX_BE_MAX_VERTEX_TEXTURES; u++) {
        if (!((vtex_mask >> u) & 1u)) continue;
        rsx_dsp_vertex_texture vt;
        rsx_dsp_get_vertex_texture(&g.rsx, u, &vt);
        rsx_draw_engine_decode_sampler(vt.filter, vt.wrap, vt.control0, vt.border_color, &samplers[u]);
        /* A vertex unit has no crossbar, so its remap is the identity. */
        textures[u] = eng_texture_slot(vt.location, vt.offset, vt.format,
                                       vt.width, vt.height, vt.mipmaps,
                                       vt.pitch, 0, 0xAAE4u, 1u, 0);
        if (textures[u]) bound |= 1u << u;
    }
    return bound;
}

/* ---- what the diagnostics see (rsx/draw/diag/view.rs) -------------------- */

_Static_assert(offsetof(eng_surface, pitch) == 16 && offsetof(eng_surface, fmt) == 24 &&
               offsetof(eng_surface, handle) == 28 && offsetof(eng_surface, color_serial) == 32, "view::Surface");
_Static_assert(offsetof(eng_zdepth, handle) == 16 && offsetof(eng_zdepth, depth_serial) == 56 &&
               offsetof(eng_zdepth, pitch) == 64 && offsetof(eng_zdepth, used_w) == 92 &&
               offsetof(eng_zdepth, used_h) == 96, "view::Depth");
_Static_assert(ENG_INVALID == 0xFFFFFFFFu && RSX_BE_MAX_TEXTURES == 16 && RSX_BE_FLUSH_GUEST_REFERENCE == 1, "view");

static rsx_diag_view eng_diag_view(void)
{
    const rsx_diag_view v = { g.be, &g.rsx, g.surfaces, (u32)sizeof g.surfaces[0], g.n_surfaces,
                              g.zdepths, (u32)sizeof g.zdepths[0], g.n_zdepths, g.frames, g.guest_draws };
    return v;
}

static rsx_diag_targets eng_diag_targets(const u32* targets, u32 n_targets, u32 zslot)
{
    rsx_diag_targets t = { { 0 }, n_targets, zslot };
    memcpy(t.color, targets, n_targets * sizeof targets[0]);
    return t;
}

/* The guest scissor intersected with a w x h target, as out[x, y, w, h] in
 * the target's sample grid: Rust (crates/runtime rsx/scissor.rs). A register
 * never written is no scissor; one the game wrote with a zero width or height
 * is an empty scissor (upstream #811), out[2] or out[3] 0, and sink_end drops
 * the draw. */
extern void ph_eng_scissor_rect(u32 hr, u32 vr, int hr_written, int vr_written,
                                u32 aa_x, u32 aa_y, u32 w, u32 h, u32 out[4]);
static void eng_scissor_rect_xy(u32 aa_x, u32 aa_y, u32 w, u32 h, u32 out[4])
{
    ph_eng_scissor_rect(rsx_dsp_reg(&g.rsx, M_SCISSOR_HORIZONTAL), rsx_dsp_reg(&g.rsx, M_SCISSOR_VERTICAL),
                        g.rsx.seen[(M_SCISSOR_HORIZONTAL & 0xFFFFCu) >> 2] != 0,
                        g.rsx.seen[(M_SCISSOR_VERTICAL & 0xFFFFCu) >> 2] != 0,
                        aa_x, aa_y, w, h, out);
}
/* A draw's scissor, in samples on both axes (eng_aa_grid). */
static void eng_scissor_rect_aa(u32 aa, u32 w, u32 h, u32 out[4])
{
    eng_scissor_rect_xy(ENG_AA_X(aa), ENG_AA_Y(aa), w, h, out);
}

/* RSX_ENG_STATS=1: where sink_end spends its time (diag::counts::STAGES). */
#define STAGE(i) do { if (DIAG(RSX_DIAG_STATS)) { const u64 n_ = eng_cycles(); g_rsx_counts.stage_ticks[i] += n_ - st_; st_ = n_; } } while (0)

static void eng_stats_report(void)
{
    u64 whole, blocks;
    rsx_geom_held(s_geometry, &whole, &blocks);
    const rsx_diag_held held = { whole, blocks, g.n_textures, ENG_MAX_TEXTURES, g.n_surfaces, g.n_zdepths };
    rsx_diag_stats(&held);
#ifdef PS3RECOMP_RSX_VULKAN
    { extern void rsx_vulkan_engine_stats_report(void); rsx_vulkan_engine_stats_report(); }
#endif
}

/* The last draw's derived state, for a draw that follows it with no register
 * but the geometry ones changed (rsx_dispatch.state_gen), the same programs,
 * texture registers, targets, depth buffer and frame: its vertex layout,
 * render state and pipeline are the same, so they are taken from here instead
 * of derived again, and so is the fragment constant block when the units
 * bound the same textures (they are still resolved each draw: a target read
 * touches the target, and a unit memo is cheap). About half of A Crack in
 * Time's draws are such a draw (the meshes of one material, one after
 * another). Not kept from a draw with vertex textures, a depth-bounds copy or
 * a read of its own target. RSX_ENG_REUSE=0 turns it off, and so does
 * RSX_ENG_VERIFY. */
static struct {
    int valid;
    u32 state_gen, vp_gen, tex_gen, vtex_gen, bind_epoch, frames, prim, rebuild, fp_serial, aa;
    float rsx, rsy;
    const u8* fp;
    u32 n_targets, targets[RSX_BE_MAX_COLOR_TARGETS], zslot;
    rsx_vertex_layout_plan layout;
    rsx_be_render_state rs;
    u32 pipeline, fixed, fp_mask, tex_mask, fp_bytes;
    u64 fp_hash;
    u32 textures[RSX_BE_MAX_TEXTURES];
    rsx_be_sampler_desc samplers[RSX_BE_MAX_TEXTURES];
    u32 srgb, sstore, reint[RSX_BE_MAX_TEXTURES];
    float sub[RSX_BE_MAX_TEXTURES][2];
} s_last;
static int eng_reuse_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("RSX_ENG_REUSE");
        on = !(e && *e == '0') && !DIAG(RSX_DIAG_VERIFY);
    }
    return on;
}

static void sink_end(void* user, const rsx_dispatch* r)
{
    u64 st_ = DIAG(RSX_DIAG_STATS) ? eng_cycles() : 0;
    const u64 hf0_ = eng_ticks();
    COUNT(calls, 1);
    s_gp_draw++;
    (void)user; (void)r;
    if (!g.ready || !rsx_geom_ready(s_geometry, r)) return;

    const u32 prim = g.rsx.current_primitive;
    /* Alpha test on with NEVER: every fragment fails it, and a failed
     * fragment writes no colour, depth or stencil -- the draw leaves no trace
     * (A Crack in Time's refraction quads: teleports, fire haze, the Dynamo
     * flash; rsx_draw_engine_decode_render_state). Not fetched, not drawn. */
    if ((rsx_dsp_reg(&g.rsx, M_ALPHA_TEST_ENABLE) & 1u) && (rsx_dsp_reg(&g.rsx, M_ALPHA_FUNC) & ~0x0200u) == 0u) {
        ENG_DROP(9); return;
    }
    /* The movies' subtitle backdrop: a band below the subtitle text, coloured
     * black at alpha 0.88-1 by its vertices, with unit 0 a 16x16 DXT1 at
     * local 0x0 (display buffer 0) remapped to constant one (0x55FF). Drawn
     * as the registers say it is a dark box behind every movie subtitle; on
     * the PS3 there is none -- the subtitles hang over the picture (owner,
     * v85; the cause was not found: remap, condition codes and vertex data
     * all read as the hardware documents them). This exact draw is skipped;
     * the subtitle text is a different draw. */
    if (rsx_dsp_reg(&g.rsx, 0x1A00u) == 0u) {   /* unit 0's offset register: most draws stop here */
      rsx_dsp_texture t0; rsx_dsp_get_texture(&g.rsx, 0, &t0);
      if (t0.enabled && t0.location == 0u && t0.offset == 0u && (t0.format & 0x9Fu) == 0x86u &&
          t0.width == 16u && t0.height == 16u && (t0.remap & 0xFFFFu) == 0x55FFu) {
          static int said;
          if (!said) { said = 1; fprintf(stderr, "[rsx engine] movie subtitle backdrop skipped (16x16 DXT1 at 0:0, remap 55FF)%c", 10); }
          ENG_DROP(9); return;
      } }
    /* Everything that becomes triangles -- lists, strips, fans, quads, quad
     * strips and polygons -- is REBUILT into one triangle list through an
     * index buffer. A host strip topology cannot express a restart cut, which
     * is the whole reason the reference engine rebuilds them, and rebuilding
     * is also what lets repeated references share an uploaded vertex. Points
     * and lines pass through as the guest issued them, and anything left that
     * would need an expansion this engine does not have is dropped rather
     * than drawn as something else. */
    rsx_topology topology = RSX_TOPOLOGY_TRIANGLES;
    const int rebuild = prim >= RSX_PRIMITIVE_TRIANGLES && prim <= RSX_PRIMITIVE_POLYGON;
    if (!rebuild) {
        if (rsx_primitive_needs_expansion(prim)) { ENG_DROP(0); return; }
        topology = rsx_primitive_topology(prim);
        if (topology == RSX_TOPOLOGY_UNSUPPORTED) { ENG_DROP(1); return; }
    }

    const int reuse_on = eng_reuse_on();
    if (reuse_on) (void)eng_guest_programs(NULL, NULL, NULL, NULL);   /* s_fpc for this draw */
    const u32 aa = eng_aa_grid();
    const int same_state = reuse_on && s_last.valid && s_last.state_gen == g.rsx.state_gen &&
        s_last.vp_gen == g.rsx.vp_gen && s_last.tex_gen == g.rsx.tex_gen_all && s_last.vtex_gen == g.rsx.vtex_gen &&
        s_last.bind_epoch == g.bind_epoch && s_last.frames == g.frames && s_last.prim == prim &&
        s_last.rebuild == (u32)rebuild && s_fpc.valid && s_last.fp_serial == s_fpc.serial && s_last.fp == s_fpc.ptr &&
        s_last.aa == aa && s_last.rsx == g_rsx_res_scale_x && s_last.rsy == g_rsx_res_scale_y;
    rsx_vertex_layout_plan layout;
    if (same_state) layout = s_last.layout;
    else eng_vertex_layout(&layout);
    rsx_geom_drawn geo;
    { const int why = rsx_geom_get(s_geometry, &g.rsx, &s_eng_mem, g.be, &layout, prim, rebuild, g.frames, &geo);
      STAGE(0);
      if (why) { ENG_DROP(why); return; } }
    const int indexed = geo.indexed;
    const u32 n_draw = geo.n_draw;

    rsx_be_render_state rs;
    if (same_state) rs = s_last.rs;
    else rsx_draw_engine_decode_render_state(&g.rsx, &rs);
    u32 targets[RSX_BE_MAX_COLOR_TARGETS];
    rsx_dsp_surface sf;
    rsx_dsp_get_surface(&g.rsx, &sf);
    const u32 n_targets = eng_current_target_set(&sf, targets);
    if (!n_targets) { ENG_DROP(6); return; }
    const u32 target = targets[0];
    /* An empty scissor (a register written with a zero width or height, or a
     * rectangle wholly outside the target) draws nothing. The backend reads a
     * zero rectangle as no scissor, so the draw is dropped here (upstream
     * #811). In samples, as the viewport (eng_aa_grid). */
    u32 sc_rect[4];
    eng_scissor_rect_aa(aa, g.surfaces[target].w, g.surfaces[target].h, sc_rect);
    if (!sc_rect[2] || !sc_rect[3]) { ENG_DROP(10); return; }
    /* Bloom off (g_aph_bloom 0, APH_BLOOM=off in the host UI). The
     * glow goes back over the scene in one full-target quad that samples a
     * single colour target a quarter of the target's width and height (A
     * Crack in Time: 240x176 into 960x704, after the blur passes, blended
     * SRC_ALPHA, ONE). Off drops that draw. There's no weaker setting: a
     * SRC_ALPHA source factor has no constant-scaled form in one blend
     * factor. On (the default) skips the check. */
    if (__builtin_expect(!__atomic_load_n(&g_aph_bloom, __ATOMIC_RELAXED), 0) && prim == 8u) {
        rsx_dsp_texture b0;
        rsx_dsp_get_texture(&g.rsx, 0, &b0);
        if (b0.enabled && b0.location == 0u && (b0.format & 0x9Fu) == 0x85u &&
            b0.width * 4u == g.surfaces[target].w && b0.height * 4u == g.surfaces[target].h) {
            /* The fragment program samples unit 0 alone (other units may
             * still read as enabled from earlier draws), and the draw adds
             * itself over the scene (SRC_ALPHA, ONE, FUNC_ADD): an ordinary
             * quad of that shape, or one that subtracts, keeps drawing. */
            if (eng_fp_tex_mask() == 1u && rs.blend_enable &&
                rs.sf_rgb == 0x0302u && rs.df_rgb == 0x0001u && rs.eq_rgb == 0x8006u) {
                static int said;
                if (!said) {
                    said = 1;
                    fprintf(stderr, "[rsx engine] bloom composite: %ux%u at 0x%08X into 0x%08X, off%c",
                            b0.width, b0.height, b0.offset, g.surfaces[target].offset, 10);
                }
                ENG_DROP(6);
                return;
            }
        }
    }

    rsx_dsp_viewport vp;
    rsx_dsp_get_viewport(&g.rsx, &vp);
    const u32 zslot = eng_zdepth_get(sf.zeta_location, sf.zeta_offset,
                                     sf.clip_w * ENG_AA_X(aa), sf.clip_h * ENG_AA_Y(aa));
    if (zslot != ENG_INVALID) g.zdepths[zslot].bpp = sf.depth_format == 1 ? 2u : 4u;

    /* A guest program pair that will not translate has no fallback: the draw
     * is dropped, as the reference engine drops it. Substituting the built-in
     * program would draw the geometry in the wrong colours, which is harder to
     * see than a missing object and hides the translation failure. */
    int pipeline_is_fixed = 1;
    u32 tex_used = 0;
    u64 fp_hash = 0;
    eng_depth_bounds_prepare(zslot, &rs);
    const int reuse = same_state && !s_dbz.unit && n_targets == s_last.n_targets && zslot == s_last.zslot &&
                      !memcmp(targets, s_last.targets, n_targets * sizeof targets[0]);
    if (!reuse) s_last.valid = 0;
    u32 pipeline;
    if (reuse) { pipeline = s_last.pipeline; pipeline_is_fixed = (int)s_last.fixed; fp_hash = s_last.fp_hash; }
    else pipeline = eng_pipeline_get(&layout, &rs, rsx_draw_engine_surface_format(sf.color_format),
                                     n_targets, &pipeline_is_fixed, &tex_used, &fp_hash);
    if (!pipeline) { ENG_DROP(7); return; }

    /* Textures before any pipeline or target binding: a cache refresh can
     * replace a resource, and the backend is free to submit while doing it. */
    u32 textures[RSX_BE_MAX_TEXTURES];
    rsx_be_sampler_desc samplers[RSX_BE_MAX_TEXTURES];
    u32 vtextures[RSX_BE_MAX_VERTEX_TEXTURES];
    rsx_be_sampler_desc vsamplers[RSX_BE_MAX_VERTEX_TEXTURES];
    memset(textures, 0, sizeof textures);
    memset(samplers, 0, sizeof samplers);
    memset(vtextures, 0, sizeof vtextures);
    memset(vsamplers, 0, sizeof vsamplers);
    STAGE(1);
    /* RACiT resolves by eng_fp_tex_mask; upstream's tex_used is the same set for the game's
     * programs. A replacement can also sample unit 0 where the game's program doesn't (a
     * material shader reads its albedo's alpha and its material maps, which are found
     * through unit 0): resolved too when the game has it enabled. */
    const u32 fp_mask_ = reuse ? s_last.fp_mask
                       : eng_fp_tex_mask() | (pipeline_is_fixed ? 0u : (tex_used & 1u));
    /* The depth-bounds copy's unit is not the guest's (upstream, a backend
     * without set_depth_bounds): its texture state is not resolved. */
    const u32 dbz_bit = s_dbz.unit ? 1u << (s_dbz.unit - 1u) : 0u;
    u32 tex_mask = sink_bind_textures(targets, n_targets, zslot, fp_mask_ & ~dbz_bit, textures, samplers);
    if (tex_mask == ENG_INVALID) return;
    s_tex_msdf = s_tex_layered = 0;
    if (s_tex_n_msdf)
        for (u32 m = tex_mask; m; m &= m - 1u) {
            const u32 u = (u32)__builtin_ctz(m);
            const u32 k = eng_tex_is_msdf(textures[u]);
            if (k && s_tex_msdf_layered[k - 1u]) s_tex_layered |= 1u << u;
            else if (k) s_tex_msdf |= 1u << u;
        }
    /* An MSDF or layered replacement needs its program built for its units
     * (the MSDF coverage in rsx_texmode, rsx_tex2d_<u>): a second lookup, a hash
     * hit after the first time. */
    if ((s_tex_layered | s_tex_msdf) && eng_dyn_tex() && !pipeline_is_fixed) {
        s_pipe_layered = s_tex_layered; s_pipe_msdf = s_tex_msdf;
        const u32 lp = eng_pipeline_get(&layout, &rs, rsx_draw_engine_surface_format(sf.color_format),
                                        n_targets, &pipeline_is_fixed, &tex_used, &fp_hash);
        s_pipe_layered = s_pipe_msdf = 0;
        if (lp) pipeline = lp;
    }
    /* The fragment constant block also follows from what the units bound
     * (coordinate scale, gamma, reinterpretation): kept only when that is
     * all the same as the last draw's. */
    const int tex_same = reuse && tex_mask == s_last.tex_mask && !s_n_own_read && !s_pipe_fxp &&
        s_tex_srgb_src == s_last.srgb && s_tex_sstore == s_last.sstore &&
        !memcmp(textures, s_last.textures, sizeof textures) && !memcmp(samplers, s_last.samplers, sizeof samplers) &&
        !memcmp(s_tex_sub, s_last.sub, sizeof s_tex_sub) && !memcmp(s_tex_reint, s_last.reint, sizeof s_tex_reint);
    if (dbz_bit) {
        textures[s_dbz.unit - 1u] = s_dbz.copy;
        memset(&samplers[s_dbz.unit - 1u], 0, sizeof samplers[0]);
        tex_mask |= dbz_bit;
    }
    static u32 vm_gen = ~0u, vm_mask;
    if (vm_gen != g.rsx.vtex_gen) { vm_mask = eng_vtex_mask(); vm_gen = g.rsx.vtex_gen; }
    const u32 vtex_mask = reuse ? 0u : sink_bind_vertex_textures(vm_mask, vtextures, vsamplers);

    /* (eng_pipeline_get ran before the textures, as upstream has it.) */
    STAGE(2);
    ENG_DROP(8);                                   /* not a drop: reached the backend */

    /* The transform constant block, then the viewport epilogue the vertex
     * program's tail multiplies by: RSX window coordinates mapped into the
     * host's clip space. */
    const float W = sf.clip_w ? (float)sf.clip_w : (float)g.width;
    const float H = sf.clip_h ? (float)sf.clip_h : (float)g.height;
    /* .w lanes: the wind (rsx_draw_engine_set_wind), unread by the transform. */
    float xf[8] = { 1, 1, 1, 0, 0, 0, 0, 0 };
    { const u32 t = __atomic_load_n(&s_wind_time, __ATOMIC_RELAXED);
      u32 s = __atomic_load_n(&s_wind_strength, __ATOMIC_RELAXED);
      memcpy(&xf[7], &t, 4);
      /* A sway only for arrays marked as foliage (by this pass, an earlier one or the mesh
       * hook), each with its own height and anchor. Attribute 0's offset and format: a scratch
       * offset reused by other geometry in another format (effects, sprites) is not the
       * plant's. With the index array's offset and the first batch's start: meshes sharing one
       * vertex buffer (a level's rocks, steps and plants) are told apart, or marking one plant
       * swayed them all by its height. Noted even for a program that doesn't sway, so the
       * hook can mark the array. */
      u32 a = 0u;
      if (s) {
          u32 ix = 0u;
          const u32 first = geo.first;
          if (geo.first_indexed) {
              rsx_dsp_index_array ia; memset(&ia, 0, sizeof ia);
              rsx_dsp_get_index_array(&g.rsx, &ia);
              ix = ia.offset ^ ia.location << 31;
          }
          a = (rsx_dsp_reg(&g.rsx, 0x1680u) ^ (rsx_dsp_reg(&g.rsx, 0x1740u) * 0x9E3779B1u)
               ^ (ix * 0x85EBCA77u) ^ (first * 0xC2B2AE3Du)) | 1u;
      }
      s = rsx_wind_draw ? rsx_wind_draw(a, s_pipe_wind, s) : 0u;
      memcpy(&xf[3], &s, 4); }
    if (vp.scale[0] != 0.0f || vp.translate[0] != 0.0f) {
        xf[0] = vp.scale[0] / (W * 0.5f);
        xf[1] = -(vp.scale[1] / (H * 0.5f));
        xf[2] = vp.scale[2];
        xf[4] = (vp.translate[0] - W * 0.5f) / (W * 0.5f);
        xf[5] = -((vp.translate[1] - H * 0.5f) / (H * 0.5f));
        xf[6] = vp.translate[2];
    }
    /* Polygon offset, constant part: units times the GUEST depth format's
     * step (2^-16 for Z16, 2^-24 for Z24S8), added to window z through the
     * epilogue (z += units*r*w/w). The host depth buffer is D32_SFLOAT, and
     * Vulkan scales a float format's constant bias by 2^(exponent(z)-23) per
     * primitive: on a Z16 shadow map at z ~0.1 that is ~2000x less bias than
     * the RSX applies, and the casters self-shadowed (acne). The slope part
     * stays a depth bias (set_depth_bias below, format independent).
     * RSX_ENG_DBIAS_HOST=1 restores the host bias for both parts. */
    static int s_dbias_host = -1;
    if (s_dbias_host < 0) s_dbias_host = getenv("RSX_ENG_DBIAS_HOST") ? 1 : 0;
    if (!s_dbias_host && rs.poly_bias != 0.0f)
        xf[6] += rs.poly_bias * (sf.depth_format == 1 ? (1.0f / 65536.0f) : (1.0f / 16777216.0f));
    /* Only the slots uploaded since the last draw: g.vp_cb keeps the rest.
     * The whole 8 KB block per draw was most of the RSX thread's memcpy. */
    if (g.rsx.const_dirty_hi > g.rsx.const_dirty_lo) {
        memcpy(g.vp_cb + g.rsx.const_dirty_lo * 16u, g.rsx.constants[g.rsx.const_dirty_lo],
               (g.rsx.const_dirty_hi - g.rsx.const_dirty_lo) * 16u);
        eng_vp_dirty(g.rsx.const_dirty_lo * 16u, g.rsx.const_dirty_hi * 16u);
        COUNT(const_draws, 1); COUNT(const_slots, g.rsx.const_dirty_hi - g.rsx.const_dirty_lo);
        g.rsx.const_dirty_lo = g.rsx.const_dirty_hi = 0;
        s_vp_cb_changed = 1;
    }
    if (memcmp(g.vp_cb + RSX_DSP_NUM_CONSTANTS * 16u, xf, sizeof xf)) {
        memcpy(g.vp_cb + RSX_DSP_NUM_CONSTANTS * 16u, xf, sizeof xf);
        eng_vp_dirty(RSX_DSP_NUM_CONSTANTS * 16u, RSX_DSP_NUM_CONSTANTS * 16u + (u32)sizeof xf);
        s_vp_cb_changed = 1;
    }
    /* The buffered fragment constants, then fp_alpha: the layout
     * rsx_fp_decompile_buffered_ex compiled the shader against. */
    const u32 nslots = g.fp_constants.count ? g.fp_constants.count : 1u;
    const int dyn_tex = eng_dyn_tex() && !pipeline_is_fixed;
    u32 fp_bytes;
    if (tex_same) { fp_bytes = s_last.fp_bytes; goto fp_block_done; }   /* g.fp_cb holds it */
    {
    /* + fp_texp[16] (Aphelion dynamic texture modes), or + fp_dbounds for an
     * upstream depth-bounded draw (never both: eng_depth_bounds_prepare). */
    const u32 fxp = dyn_tex && s_pipe_fxp ? RSX_FX_PARAMS : 0u;   /* rsx_fx_params after fp_texp */
    fp_bytes = (nslots + 1u + (dyn_tex ? 16u : (s_dbz.unit ? 1u : 0u)) + fxp) * 16u;
    if (g.fp_cb_cap < fp_bytes) {
        u8* n = (u8*)realloc(g.fp_cb, fp_bytes);
        if (!n) return;
        g.fp_cb = n;
        g.fp_cb_cap = fp_bytes;
    }
    memset(g.fp_cb, 0, fp_bytes);
    if (g.fp_constants.count)
        memcpy(g.fp_cb, g.fp_constants.values, g.fp_constants.count * 16u);
    { float* alpha = (float*)(g.fp_cb + nslots * 16u);
      alpha[0] = rsx_fp_alpha_ref(rs.alpha_ref_raw, rs.alpha_ref_format);
      /* WPOS in guest pixels (rsx_fp_decompiler input_expr): the backend's
       * pixel over the internal resolution and over the pass's sample grid. */
      alpha[1] = 1.0f / (g_rsx_res_scale_x * (float)ENG_AA_X(aa));
      alpha[2] = rsx_fp_alpha_scale(rs.alpha_ref_format);   /* the alpha test on the stored alpha */
      alpha[3] = 1.0f / (g_rsx_res_scale_y * (float)ENG_AA_Y(aa));   /* y's own (the aspect setting's targets) */
      if (s_dbz.unit) { alpha[4] = s_dbz.mn; alpha[5] = s_dbz.mx; alpha[6] = alpha[7] = 0.0f; } }
    if (fxp) rsx_fx_params_copy((float*)(g.fp_cb + (nslots + 17u) * 16u));
    if (dyn_tex) {   /* fp_texp[16]: coordinate scale, gamma channel bits, biased */
        float* tp = (float*)(g.fp_cb + (nslots + 1u) * 16u);
        /* A unit this draw neither samples nor has a mode bit for keeps the
         * neutral row (sink_bind_textures left its sub 1, its reint 0). */
        const u32 busy = fp_mask_ | s_tm_unnorm | s_tm_cube | s_tm_t3d | s_tm_biased | s_tex_sstore | s_tex_msdf | s_tex_layered;
        const u64 nib = s_tm_gamma | s_tm_signed;
        for (u32 u = 0; u < 16u; u++, tp += 4) {
            if (!((busy >> u) & 1u) && !((nib >> (u * 4u)) & 0xFu)) {
                tp[0] = tp[1] = 1.0f; tp[2] = tp[3] = 0.0f;
                continue;
            }
            const int un = ((s_tm_unnorm >> u) & 1u) && !((s_tm_cube >> u) & 1u) &&
                           s_tm_dim[u][0] && s_tm_dim[u][1];
            const int cube = (s_tm_cube >> u) & 1u;
            tp[0] = (un ? 1.0f / (float)s_tm_dim[u][0] : 1.0f) * (cube ? 1.0f : s_tex_sub[u][0]);
            tp[1] = (un ? 1.0f / (float)s_tm_dim[u][1] : 1.0f) * (cube ? 1.0f : s_tex_sub[u][1]);
            u32 gam = (u32)((s_tm_gamma >> (u * 4u)) & 0xFu);
            /* A BIASED (x2-1, signed data) read of a target the last draw
             * packed as sRGB reads it back linear. A Crack in Time leaves the
             * sRGB write on for its normals pass (its frame ends with it set),
             * yet its sun-shadow projections read those normals biased and
             * without gamma: on the console they are linear, and packed here
             * the floor's N.L came out ~0 -- a dark square under every
             * character. A signed read of gamma-packed bytes means nothing,
             * so this cannot change a pass that reads colour. */
            if (((s_tm_biased >> u) & 1u) && ((s_tex_srgb_src >> u) & 1u)) gam |= 7u;
            tp[2] = s_tex_reint[u] ? (float)s_tex_reint[u] : (float)gam;
            /* .w: bit 0 BIASED (x2-1), bits 1-4 the signed channels (R, G, B, A),
             * bit 5 those channels' bytes are stored offset binary; for a 3D
             * unit (rsx_tex3d) bits 6-17 the depth, 18 r unnormalised, 19-22
             * r's wrap mode, 23 t repeats. All under 2^24: exact in a float. Bit 24:
             * the unit's image is an MSDF (RSX_TEX_REPLACE_MSDF; never 3D, so exact); bit 26
             * a layered image (RSX_TEX_REPLACE_LAYERED). */
            u32 w3 = 0;
            if ((s_tm_t3d >> u) & 1u) {
                rsx_dsp_texture t3; rsx_dsp_get_texture(&g.rsx, u, &t3);
                if (eng_tex3d_ok(&t3))
                    w3 = (t3.depth << 6) | ((t3.format & RSX_TEX_FMT_UNNORM) ? 1u << 18 : 0u) |
                         (((t3.wrap >> 16) & 0xFu) << 19) | (((t3.wrap >> 8) & 0xFu) == 1u ? 1u << 23 : 0u);
            }
            /* A vector replacement's .w is its flag alone (rsx_fp_texp_w, Rust). */
            tp[3] = rsx_fp_texp_w(((s_tm_biased >> u) & 1u) | ((u32)((s_tm_signed >> (u * 4u)) & 0xFu) << 1) |
                                  (((s_tex_sstore >> u) & 1u) << 5) | w3,
                                  (int)((s_tex_msdf >> u) & 1u), (int)((s_tex_layered >> u) & 1u));
        }
    }

    s_last.valid = reuse_on && !s_dbz.unit && !vtex_mask && !s_n_own_read;
    if (s_last.valid) {
        s_last.state_gen = g.rsx.state_gen; s_last.vp_gen = g.rsx.vp_gen; s_last.tex_gen = g.rsx.tex_gen_all;
        s_last.vtex_gen = g.rsx.vtex_gen; s_last.bind_epoch = g.bind_epoch; s_last.frames = g.frames;
        s_last.prim = prim; s_last.rebuild = (u32)rebuild; s_last.fp_serial = s_fpc.serial; s_last.fp = s_fpc.ptr;
        s_last.aa = aa; s_last.rsx = g_rsx_res_scale_x; s_last.rsy = g_rsx_res_scale_y;
        s_last.n_targets = n_targets; memcpy(s_last.targets, targets, n_targets * sizeof targets[0]);
        s_last.zslot = zslot; s_last.layout = layout; s_last.rs = rs;
        s_last.pipeline = pipeline; s_last.fixed = (u32)pipeline_is_fixed; s_last.fp_hash = fp_hash;
        s_last.fp_mask = fp_mask_; s_last.tex_mask = tex_mask; s_last.fp_bytes = fp_bytes;
        s_last.srgb = s_tex_srgb_src; s_last.sstore = s_tex_sstore;
        memcpy(s_last.sub, s_tex_sub, sizeof s_tex_sub); memcpy(s_last.reint, s_tex_reint, sizeof s_tex_reint);
        memcpy(s_last.textures, textures, sizeof textures);
        memcpy(s_last.samplers, samplers, sizeof samplers);
    }
    }
fp_block_done:
    /* Every draw, a reused constant block or not. */
    { const rsx_draw_observer_fn obs = __atomic_load_n(&s_draw_observer, __ATOMIC_ACQUIRE);
      if (obs && !pipeline_is_fixed) {
          rsx_draw_info d = { fp_hash, (const float*)g.fp_constants.values, g.fp_constants.count, 0, 0,
                              rs.blend_enable ? 1u : 0u, 0,
                              (const float*)g.vp_cb, RSX_DSP_NUM_CONSTANTS, NULL };
          u64 th[RSX_BE_MAX_TEXTURES] = {0};
          if (__atomic_load_n(&s_tex_dump, __ATOMIC_ACQUIRE)) {
              for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++)
                  if ((tex_mask >> u) & 1u) th[u] = eng_tex_hash_find(textures[u]);
              d.tex_hash = th;
          }
          if (target < g.n_surfaces) { d.rt_w = g.surfaces[target].w; d.rt_h = g.surfaces[target].h; }
          d.rt_tex_mask = tex_mask & s_tex_from_gpu;
          obs(&d);
      } }
    if (DIAG(RSX_DIAG_DRAWS)) {
        const rsx_diag_view v = eng_diag_view();
        const rsx_diag_draw_info d = { eng_diag_targets(targets, n_targets, zslot), &rs, textures, fp_hash,
                                       pipeline, prim, n_draw, tex_mask, fp_mask_ & ~dbz_bit, s_tex_from_gpu };
        rsx_diag_draw(&v, &d);
    }
    /* The depth attachment is cleared the first time it is bound, so a title
     * that never clears its shadow zeta still tests against something. */
    const u32 depth_handle = (zslot != ENG_INVALID) ? g.zdepths[zslot].handle : 0;
    if (zslot != ENG_INVALID && !g.zdepths[zslot].cleared) {
        g.be->clear_depth_stencil(g.be->user, depth_handle,
                                  RSX_BE_CLEAR_DEPTH | RSX_BE_CLEAR_STENCIL,
                                  1.0f, 0);
        g.zdepths[zslot].cleared = 1;
        g.zdepths[zslot].had_write = 0;
    }

    /* A colour pass that tests against a depth buffer the backend draws at a
     * shadow map's scale sends it back to the scene's (vk_eng_depth_demote):
     * which. */
    if (rs.color_mask && (rs.depth_test || rs.stencil_enable) && zslot != ENG_INVALID &&
        rsx_depth_target_scale(g.zdepths[zslot].w, g.zdepths[zslot].h) != g_rsx_res_scale) {
        static u32 logs;
        if (logs++ < 8)
            fprintf(stderr, "[rsx engine] colour pass over shadow-size depth %u:0x%08X %ux%u: colour 0x%08X %ux%u mask %08X, frame %u%c",
                    g.zdepths[zslot].location, g.zdepths[zslot].offset, g.zdepths[zslot].w, g.zdepths[zslot].h,
                    g.surfaces[targets[0]].offset, g.surfaces[targets[0]].w, g.surfaces[targets[0]].h, rs.color_mask, g.frames, 10);
    }
    u32 handles[RSX_BE_MAX_COLOR_TARGETS];
    for (u32 i = 0; i < n_targets; i++) { handles[i] = g.surfaces[targets[i]].handle;
                                          if (rs.color_mask) g.surfaces[targets[i]].srgb_written = (u8)s_srgb_draw; }
    g.be->bind_targets(g.be->user, handles, n_targets, depth_handle);
    g.be->bind_pipeline(g.be->user, pipeline);
    /* The 7.5 KB block only when it changed: the backend keeps what it was
     * last given, and binding it unchanged copied it twice per draw. */
    if (s_vp_cb_changed || s_vp_cb_bound != g.vp_cb) {
        if (s_vp_cb_bound != g.vp_cb) { s_vp_dlo = 0; s_vp_dhi = ENG_VP_CB_BYTES; }
        if (g.be->bind_vs_constants_delta && s_vp_dlo < s_vp_dhi)
            g.be->bind_vs_constants_delta(g.be->user, g.vp_cb, ENG_VP_CB_BYTES, s_vp_dlo,
                                          s_vp_dhi > ENG_VP_CB_BYTES ? ENG_VP_CB_BYTES : s_vp_dhi);
        else
            g.be->bind_vs_constants(g.be->user, g.vp_cb, ENG_VP_CB_BYTES);
        s_vp_cb_changed = 0; s_vp_cb_bound = g.vp_cb;
        s_vp_dlo = 0; s_vp_dhi = 0;
    }
    /* The backend keeps the block it was last given: an identical one (the
     * common case -- the same material draw after draw) is not sent again
     * through the worker's queue. */
    if (fp_bytes != s_ps_last_n || memcmp(s_ps_last, g.fp_cb, fp_bytes) != 0) {
        g.be->bind_ps_constants(g.be->user, g.fp_cb, fp_bytes);
        if (s_ps_last_cap < fp_bytes) { u8* n = (u8*)realloc(s_ps_last, fp_bytes); if (n) { s_ps_last = n; s_ps_last_cap = fp_bytes; } }
        if (s_ps_last_cap >= fp_bytes) { memcpy(s_ps_last, g.fp_cb, fp_bytes); s_ps_last_n = fp_bytes; }
        else s_ps_last_n = 0;
    }
    g.be->bind_textures(g.be->user, textures, samplers, tex_mask);
    g.be->bind_vertex_textures(g.be->user, vtextures, vsamplers, vtex_mask);
    g.be->set_viewport(g.be->user, 0.0f, 0.0f, W * (float)ENG_AA_X(aa), H * (float)ENG_AA_Y(aa));

    g.be->set_scissor(g.be->user, sc_rect[0], sc_rect[1], sc_rect[2], sc_rect[3]);
    /* Dynamic, and deliberately outside the pipeline key. */
    g.be->set_stencil_ref(g.be->user,
                          rsx_dsp_reg(&g.rsx, M_STENCIL_FUNC_REF) & 0xFFu);
    /* The bounds too: a deferred renderer moves them between its light and
     * sky passes without changing anything else. Raw floats, as written. */
    if (g.be->set_depth_bounds) {
        const u32 lo = rsx_dsp_reg(&g.rsx, M_DEPTH_BOUNDS_MIN);
        const u32 hi = rsx_dsp_reg(&g.rsx, M_DEPTH_BOUNDS_MAX);
        float fmin, fmax;
        memcpy(&fmin, &lo, sizeof fmin);
        memcpy(&fmax, &hi, sizeof fmax);
        g.be->set_depth_bounds(g.be->user, fmin, fmax);
    }

    /* The depth bias the game puts on its shadow-map and decal passes.
     * Without it every shadow caster self-shadowed: stripes over lit ground. */
    if (g.be->set_depth_bias) g.be->set_depth_bias(g.be->user, s_dbias_host ? rs.poly_bias : 0.0f, rs.poly_scale);
    /* SET_BLEND_COLOR, for CONSTANT_COLOR / CONSTANT_ALPHA factors. A Crack in
     * Time's normal pass writes a material flag into the G-buffer's alpha this
     * way, and its shadow mask pass picks by that flag: world geometry gets
     * max(1 - 2 N.L, shadow), seamless at any angle, characters min(2 N.L,
     * shadow). With the factors read as ONE every pixel counted as a character:
     * wherever N.L < 0.5 (moons, slopes, walls, stairs) each caster's volume and
     * screen tiles showed as a dark box. */
    if (g.be->set_blend_color && rs.blend_enable &&
        (((rs.sf_rgb | rs.df_rgb | rs.sf_a | rs.df_a) & 0x8000u) != 0u)) {
        const u32 bc = rsx_dsp_reg(&g.rsx, M_BLEND_COLOR);
        const float rgba[4] = { (float)((bc >> 16) & 0xFFu) / 255.0f, (float)((bc >> 8) & 0xFFu) / 255.0f,
                                (float)(bc & 0xFFu) / 255.0f, (float)(bc >> 24) / 255.0f };
        g.be->set_blend_color(g.be->user, rgba);
        { static u32 seen[24][3]; static u32 n_seen;   /* each use once, for the logs */
          const u32 fa = (rs.sf_rgb << 16) | rs.df_rgb, fb = (rs.sf_a << 16) | rs.df_a;
          u32 k = 0;
          while (k < n_seen && (seen[k][0] != fa || seen[k][1] != fb || seen[k][2] != bc)) k++;
          if (k == n_seen && n_seen < 24u) {
              seen[n_seen][0] = fa; seen[n_seen][1] = fb; seen[n_seen][2] = bc; n_seen++;
              fprintf(stderr, "[rsx engine] blend constant %08X: colour factors %04X,%04X alpha %04X,%04X, target 0x%08X%s%c",
                      bc, rs.sf_rgb, rs.df_rgb, rs.sf_a, rs.df_a, g.surfaces[target].offset, rs.rt_fp16 ? " (FP16)" : "", 10);
          } }
    }
    STAGE(3);
    switch (geo.call) {
    case RSX_GEOM_BLOCK_GUEST:
        g.be->draw_cached_vi16(g.be->user, geo.gpu, geo.n_vertices, layout.stride, geo.be16, n_draw, geo.base);
        break;
    case RSX_GEOM_BLOCK:
        g.be->draw_cached_vi(g.be->user, topology, geo.gpu, geo.n_vertices, layout.stride, geo.indices, n_draw, geo.base);
        break;
    case RSX_GEOM_WHOLE:
        g.be->draw_cached(g.be->user, topology, geo.gpu, geo.n_vertices, layout.stride, indexed ? n_draw : 0);
        break;
    case RSX_GEOM_MEMORY:
        g.be->draw(g.be->user, topology, geo.vertices, geo.n_vertices, layout.stride,
                   geo.indices, indexed ? n_draw : 0);
        break;
    }
    STAGE(4);
    COUNT_TICKS(draw_ticks, hf0_);
    /* Counted only when the draw ran the guest's OWN programs, which is what
     * the test hook means: a draw through the built-in pair is a draw, not
     * evidence that the decompile-translate-compile path worked. */
    if (!pipeline_is_fixed) g.guest_draws++;

    if (rs.color_mask) eng_surfaces_wrote(targets, n_targets);
    if (zslot != ENG_INVALID && rs.depth_test && rs.depth_write) {
        if (!g.zdepths[zslot].had_write) g.bind_epoch++;
        g.zdepths[zslot].had_write = 1;
        g.zdepths[zslot].depth_serial = ++g.write_serial;
        g.zdepths[zslot].pitch = sf.zeta_pitch;
        g.zdepths[zslot].last_write = ++g.surf_serial;
        g.zdepths[zslot].ww_epoch = rsx_ww_epoch();
        /* Later readers must see this pass, not a copy taken before it. */
        g.zdepths[zslot].snapshot_valid = 0;
        g.zdepths[zslot].as_color_valid = 0;
    }
    if (rs.color_mask)
        for (u32 i = 0; i < n_targets; i++) {
            if (!g.surfaces[targets[i]].color_written) g.bind_epoch++;
            g.surfaces[targets[i]].color_written = 1;
            g.surfaces[targets[i]].last_write = ++g.surf_serial;
            g.surfaces[targets[i]].ww_epoch = rsx_ww_epoch();
        }
    /* Its own write does not outdate the copy it read (eng_snap_reuse). */
    for (u32 k = 0; k < s_n_own_read; k++) {
        eng_surface* sf = &g.surfaces[s_own_read[k]];
        if (sf->own_snap) sf->own_snap_at = sf->last_write;
    }
    s_n_own_read = 0;
}

static void sink_clear(void* user, const rsx_dispatch* r, u32 mask)
{
    (void)user; (void)r;
    if (!g.ready) return;
    u32 targets[RSX_BE_MAX_COLOR_TARGETS];
    rsx_dsp_surface sf;
    rsx_dsp_get_surface(&g.rsx, &sf);
    const u32 n_targets = eng_current_target_set(&sf, targets);
    if (!n_targets) return;
    if (DIAG(RSX_DIAG_DRAWS)) {
        /* The buffer the clear below asks for; one of colour alone asks for none. */
        const u32 aa = eng_aa_grid();
        const rsx_diag_targets t = eng_diag_targets(targets, n_targets, (mask & (RSX_CLEAR_DEPTH | RSX_CLEAR_STENCIL))
            ? eng_zdepth_get(sf.zeta_location, sf.zeta_offset, sf.clip_w * ENG_AA_X(aa), sf.clip_h * ENG_AA_Y(aa))
            : ENG_INVALID);
        const rsx_diag_view v = eng_diag_view();
        rsx_diag_clear(&v, &t);
    }

    if (mask & (RSX_CLEAR_COLOR_R | RSX_CLEAR_COLOR_G |
                RSX_CLEAR_COLOR_B | RSX_CLEAR_COLOR_A)) {
        const u32 c = rsx_dsp_clear_color(&g.rsx);
        const float rgba[4] = {
            (float)((c >> 16) & 0xFF) / 255.0f,
            (float)((c >>  8) & 0xFF) / 255.0f,
            (float)( c        & 0xFF) / 255.0f,
            (float)((c >> 24) & 0xFF) / 255.0f,
        };
        /* Every target the set names, not only A: a deferred pass clears its
         * whole G-buffer in one CLEAR_SURFACE, and B, C and D would otherwise
         * keep whatever the last frame left in them. */
        for (u32 i = 0; i < n_targets; i++) {
            g.be->clear_color(g.be->user, g.surfaces[targets[i]].handle, rgba);
            g.surfaces[targets[i]].last_write = ++g.surf_serial;
            g.surfaces[targets[i]].ww_epoch = rsx_ww_epoch();   /* eng_surface_overwritten */
        }
        eng_surfaces_wrote(targets, n_targets);   /* upstream guest-copy bookkeeping */
    }
    if (mask & (RSX_CLEAR_DEPTH | RSX_CLEAR_STENCIL)) {
        const u32 aa = eng_aa_grid();
        const u32 zslot = eng_zdepth_get(sf.zeta_location, sf.zeta_offset,
                                         sf.clip_w * ENG_AA_X(aa), sf.clip_h * ENG_AA_Y(aa));
        if (zslot == ENG_INVALID) return;
        g.zdepths[zslot].bpp = sf.depth_format == 1 ? 2u : 4u;
        u32 flags = 0;
        if (mask & RSX_CLEAR_DEPTH)   flags |= RSX_BE_CLEAR_DEPTH;
        if (mask & RSX_CLEAR_STENCIL) flags |= RSX_BE_CLEAR_STENCIL;
        /* ZSTENCIL_CLEAR_VALUE is Z24S8: depth24 << 8 | stencil8, with the
         * nv40 reset 0xFFFFFF00 seeded by rsx_dispatch_init, so a stream that
         * never writes it still clears to 1.0 / 0. Read so for Z16 too, not
         * as its low 16 bits (RPCS3's clear_z): A Crack in Time clears its
         * 128x128 Z16 shadow maps with 0xFFFFFF00 (logged below), which the
         * low half makes 0.9961 -- and with the shadow compare's reference
         * clamped to 1.0, the ground past each caster's far plane would then
         * compare as shadowed: the solid slab the clamp exists to prevent. */
        const u32 zs = rsx_dsp_reg(&g.rsx, M_ZSTENCIL_CLEAR);
        const float zc = zs ? (float)(zs >> 8) / 16777215.0f : 1.0f;
        { static u32 seen[16], n_seen;
          const u32 key = (zs & 0xFFFFFFF0u) ^ (sf.depth_format & 7u);
          u32 k = 0;
          while (k < n_seen && seen[k] != key) k++;
          if (k == n_seen && n_seen < 16u) { seen[n_seen++] = key;
              fprintf(stderr, "[rsx engine] depth clear: %s zeta %u:0x%08X %ux%u, value 0x%08X -> %.6f%c",
                      sf.depth_format == 1 ? "Z16" : "Z24S8", sf.zeta_location, sf.zeta_offset,
                      sf.clip_w, sf.clip_h, zs, zc, 10); } }
        g.be->clear_depth_stencil(g.be->user, g.zdepths[zslot].handle, flags, zc,
                                  (u8)(zs & 0xFFu));
        g.zdepths[zslot].cleared = 1;
        if (mask & RSX_CLEAR_DEPTH) {
            /* A clear invalidates the older published depth image; the next
             * texture consumer resolves the newly written contents exactly
             * once. And it IS a write: on the RSX it fills the buffer's memory,
             * and a depth read of that address sees the far plane. A Crack in
             * Time sets up a 128x128 shadow map it may draw nothing into --
             * colour twin at the same address, colour writes off -- and its
             * light pass still samples it; counting only depth-writing draws
             * sent that read to the never-written colour twin (zero = nearest),
             * and the light's whole volume came out shadowed: the dark square
             * under Ratchet. */
            if (!g.zdepths[zslot].had_write) g.bind_epoch++;
            g.zdepths[zslot].had_write = 1;
            g.zdepths[zslot].last_write = ++g.surf_serial;
            g.zdepths[zslot].ww_epoch = rsx_ww_epoch();
            g.zdepths[zslot].snapshot_valid = 0;
            g.zdepths[zslot].as_color_valid = 0;
            g.zdepths[zslot].depth_serial = ++g.write_serial;   /* upstream bookkeeping */
            g.zdepths[zslot].pitch = sf.zeta_pitch;
        }
    }
}

/* Resolve a flip's buffer id to a REGISTERED surface rather than whatever is
 * currently bound: the live target at that instant is often an offscreen
 * shadow or post-process surface, and copying it presents black despite the
 * scene's draws having executed. */
static u32 eng_present_surface(u32 buffer_id)
{
    if (buffer_id < 8 && !g.display_buffers[buffer_id].valid) {
        extern int cellGcm_display_buffer_info(u32, u32*, u32*, u32*, u32*);
        u32 off, pitch, w, h;
        if (cellGcm_display_buffer_info(buffer_id, &off, &pitch, &w, &h))
            rsx_draw_engine_set_display_buffer(buffer_id, 0, off, pitch, w, h);
    }
    if (buffer_id < 8 && g.display_buffers[buffer_id].valid) {
        const eng_display_buffer* d = &g.display_buffers[buffer_id];
        { const u32 i = eng_surface_find(d->location, d->offset, d->width, d->height);
          if (i != ENG_INVALID) return i; }
        /* Registered but not drawn into yet: show the last frame again rather
         * than whatever intermediate target happens to be bound. */
        if (g.last_present_surface < g.n_surfaces && g.surfaces[g.last_present_surface].handle)
            return g.last_present_surface;
    }
    return eng_current_surface();
}

/* ---------------------------------------------------------------------------
 * Memory budgets (once per frame, from eng_present).
 *
 * The texture cache and the target lists used to evict only when their slot
 * counts filled (4096 / 1024 / 512) with no regard for bytes. A level
 * streams new (address, size, format) identities all the time, so memory
 * climbed until the counts were reached -- +140 MB/min private and +160
 * MB/min GPU at the Zolar start. Each cache now has a byte budget and the
 * texture cache a count budget below its slot count; over it, the least
 * recently used entries no draw of the last second used go first.
 * Textures may go further (anything not used this frame): their bytes are
 * still in guest memory. Targets and depth buffers never do, and below
 * twice their budget only lose-nothing ones go (see the tiers below): a
 * depth buffer has no other copy of its contents. A retired colour target
 * writes its pixels back to guest memory (eng_surface_retire), so a later
 * read of it is not noise.
 *   RSX_ENG_TEX_MB (card/6, 640..2048)  RSX_ENG_TEX_MAX (3584)  RSX_ENG_RT_MB (768)
 *   RSX_ENG_Z_MB (768)    RSX_ENG_MEMLOG=1: the budget line every 120 frames
 * Targets and depth buffers count the GPU's bytes: the backend's images are
 * APH_RES_SCALE times the guest's size each way, and its depth format
 * D32_SFLOAT_S8 takes 8 bytes a pixel. v63 and older counted guest pixels at
 * 4 bytes, so at 2.0x a budget let 8x its size through for depth: an Axiom
 * fight went from 0.9 to 5.2 GB of VRAM with the depth line at "721 MB", and
 * the owner's long v60 session ran out (50 failed image allocations, targets
 * missing in the fight).
 * -------------------------------------------------------------------------*/
float    g_rsx_res_scale = 1.0f;   /* set by the backend: its internal-resolution factor */
unsigned g_rsx_vram_budget_mb = 0; /* set by the backend: the card's video memory budget, 0 = unknown */
unsigned g_rsx_depth_bpp = 4;      /* and its depth images' bytes per pixel */
float    g_rsx_shadow_scale = 0.0f;/* set by the backend: its scale for shadow maps, 0 = the scene's */
/* Each axis's, for targets the aspect setting makes wider or taller than the
 * guest's (rsx_view_target_axes); g_rsx_res_scale is the uniform one shadow
 * maps are compared with. */
float    g_rsx_res_scale_x = 1.0f, g_rsx_res_scale_y = 1.0f;
static u64 eng_scaled(u64 b) { const double s = (double)g_rsx_res_scale_x * g_rsx_res_scale_y; return s == 1.0 ? b : (u64)((double)b * s); }

/* The scale a depth target of the guest's w x h is drawn at. A Crack in
 * Time's shadow maps are small power-of-two depth buffers -- 128x128 per
 * character, 256x256 or 512x256 for the sun -- stretched over the ground, and
 * at the scene's scale their texels stay big enough to see as steps however
 * they are filtered: the "boxy shadows". The backend draws those at
 * g_rsx_shadow_scale instead (APH_SHADOW_RES), up to 2048 pixels a side;
 * the scene's depth (1280x720) and the effects pass's (512x352) are not
 * powers of two and keep the scene's scale. Shared with the backend so the
 * budgets below count the bytes it really allocates. */
/* rsx_depth_target_is_map: Rust (crates/runtime/src/rsx/depth_maps.rs), with the square
 * maps that keep their own size and what the shadow sweep may free. */
/* The 2048 a side holds at every scene scale: at 4x a 1024x1024 map was 4096x4096,
 * cleared and copied whole however little of it a caster covered. */
float rsx_depth_target_scale(u32 w, u32 h)
{
    const float rs = g_rsx_res_scale;
    if (!rsx_depth_target_is_map(w, h)) return rs;
    const u32 m = w > h ? w : h;
    float s = g_rsx_shadow_scale > rs ? g_rsx_shadow_scale : rs;
    if ((float)m * s > 2048.0f) s = 2048.0f / (float)m;
    return s;
}
static u64 s_frame_serial_hist[64];          /* s_frame_serial at each of the last 64 frames */

static u64 eng_env_mb(const char* name, u64 def)
{
    const char* e = getenv(name);
    const long v = e ? atol(e) : -1;
    return (v > 0 ? (u64)v : def) << 20;
}

static u64 eng_surface_bytes(const eng_surface* s)
{
    if (!s->last_write) return 0;   /* never drawn or cleared: the backend has no image for it */
    const u64 bpp = s->fmt == RSX_BE_FMT_R16G16B16A16F ? 8u : s->fmt == RSX_BE_FMT_R32G32B32A32F ? 16u : 4u;
    /* A target a draw has read while drawing into it also holds a same-size
     * copy (the backend's snapshot, freed with it). Uncounted, a GitHub #4
     * log at 3x had ~5 GB in the caches' books and 14 GB in use when
     * allocations started failing. */
    const u64 b = (u64)s->w * s->h * bpp;
    return eng_scaled(s->own_snap && s->own_snap_of == s->handle ? b * 2u : b);
}

static u64 eng_zdepth_bytes(const eng_zdepth* z)
{
    /* The buffer and its snapshot at the depth target's scale, the colour
     * copies at the scene's. */
    u64 b = (u64)z->w * z->h * (g_rsx_depth_bpp ? g_rsx_depth_bpp : 4u);
    if (z->snapshot) b += (u64)(z->snap_w ? z->snap_w : z->w) * (z->snap_h ? z->snap_h : z->h) * 4u;
    u64 c = 0;
    if (z->as_color) c += (u64)(z->as_color_w ? z->as_color_w : z->w) * (z->as_color_h ? z->as_color_h : z->h) * 4u;
    if (z->as_color_spare) c += (u64)z->spare_w * z->spare_h * 4u;
    const double ds = rsx_depth_target_scale(z->w, z->h);
    return (ds == g_rsx_res_scale ? eng_scaled(b) : (u64)((double)b * ds * ds)) + eng_scaled(c);
}

/* Bytes of guest memory a colour target covers. */
static u32 eng_surface_span(const eng_surface* s)
{
    const u32 bpp = s->fmt == RSX_BE_FMT_R16G16B16A16F ? 8u : s->fmt == RSX_BE_FMT_R32G32B32A32F ? 16u : 4u;
    const u32 pitch = (s->raster == 2 || !s->pitch) ? s->w * bpp : s->pitch;
    return pitch * s->h;
}

/* eng_surface_retire can put its pixels back into guest memory, where a
 * later read decodes them: dropping it loses nothing. */
static int eng_surface_writes_back(const eng_surface* s)
{
    /* Not into main memory without the write watch (eng_surface_retire): there
     * the GPU copy is the only one, and dropping it would lose the pixels. */
    if (!rsx_ww_on() && s->location == 1) return 0;
    const rsx_target_image im = eng_image(s);
    return g.be->readback && rsx_draw_engine_target_span(&im);
}

/* Another live target or depth buffer has drawn over this one's memory since
 * this one was last drawn: on the PS3 those bytes now hold that drawing (a
 * shadow pool repacked, a buffer reused at another size), so this copy can
 * never be read correctly again and dropping it loses nothing. */
static int eng_superseded(u32 loc, u32 off, u32 span, u64 last_write, const void* self)
{
    for (u32 j = 0; j < g.n_surfaces; j++) {
        const eng_surface* o = &g.surfaces[j];
        if ((const void*)o == self || !o->handle || o->location != loc || o->last_write <= last_write) continue;
        if (o->offset < off + span && off < o->offset + eng_surface_span(o)) return 1;
    }
    for (u32 j = 0; j < g.n_zdepths; j++) {
        const eng_zdepth* o = &g.zdepths[j];
        if ((const void*)o == self || !o->handle || o->location != loc || o->last_write <= last_write) continue;
        if (o->offset < off + span && off < o->offset + o->w * o->h * 4u) return 1;
    }
    return 0;
}

/* The bytes of guest memory a colour target's pixels stand for: a copy target
 * (made by a blit) holds only the rows its blits filled (copy_h, at the
 * game's pitch), not the rest of the size it was grown to. */
static u32 eng_surface_live_span(const eng_surface* s)
{
    u32 span = eng_surface_span(s);
    if (!s->rsx_fmt && s->copy_h) {
        const u32 cspan = (s->pitch ? s->pitch : s->w * 4u) * s->copy_h;
        if (cspan < span) span = cspan;
    }
    return span;
}

/* eng_superseded for a colour target, over the rows it holds. Without the
 * write watch a target that can't be written back has its only copy on the
 * GPU, so another one drawing over part of it isn't enough: only targets or
 * depth buffers drawn since that cover all of it make it worthless. */
static int eng_surface_superseded(const eng_surface* s)
{
    const u32 off = s->offset, span = eng_surface_live_span(s);
    if (rsx_ww_on() || eng_surface_writes_back(s))
        return eng_superseded(s->location, off, span, s->last_write, s);
    /* Covered from off up to `cov`: grow it with every newer range that starts
     * inside the covered part, until nothing more does. */
    u32 cov = off;
    for (int grew = 1; grew && cov < off + span;) {
        grew = 0;
        for (u32 j = 0; j < g.n_surfaces; j++) {
            const eng_surface* o = &g.surfaces[j];
            if (o == s || !o->handle || o->location != s->location || o->last_write <= s->last_write) continue;
            const u32 end = o->offset + eng_surface_live_span(o);
            if (o->offset <= cov && end > cov) { cov = end; grew = 1; }
        }
        for (u32 j = 0; j < g.n_zdepths; j++) {
            const eng_zdepth* o = &g.zdepths[j];
            if (!o->handle || o->location != s->location || o->last_write <= s->last_write) continue;
            const u32 end = o->offset + o->w * o->h * 4u;
            if (o->offset <= cov && end > cov) { cov = end; grew = 1; }
        }
    }
    return cov >= off + span;
}

/* The game has written this target's memory since our last draw into it:
 * an NV0039 copy, a CPU or SPU write over a region it drew into earlier. On
 * the PS3 that memory now holds the new bytes, so a texture read there must
 * decode them, not sample the stale GPU copy. A Crack in Time saves 7.25 MB
 * of VRAM to main memory when the pause menu opens, draws the menu in it and
 * copies the level back afterwards: every level texture whose address a
 * menu target had taken came back as that target's leftover pixels -- the
 * striped "neon" textures that stayed after a Constructo mod pickup. Once
 * per frame per target (a page scan of its span). */
static int eng_surface_overwritten(u32 i)
{
    if (i >= g.n_surfaces) return 0;
    eng_surface* s = &g.surfaces[i];
    /* Any GPU write counts -- a colour clear too (sink_clear stamps ww_epoch):
     * a target the game only cleared is as stale as a drawn one once the
     * game writes its memory. */
    if (!rsx_ww_on() || !s->handle || !s->last_write || !s->ww_epoch) return 0;
    if (s->ww_check_frame == g.frames + 1u) return s->ww_stale;
    s->ww_check_frame = g.frames + 1u;
    u32 span = eng_surface_live_span(s);
    /* A copy target holds only the rows its blits filled (copy_h, at the
     * game's pitch); the rest of the power-of-two size it was grown to is not
     * its memory. Clank's time / teleport effects copy 300-450 px patches of
     * the scene into 0x0205F100, the target grew to 512x512 = 1 MB of address
     * space, the game wrote its own data past the patch, and every read
     * decoded memory instead: a black box over the effect (owner, v54). */
    s->ww_stale = (u8)rsx_draw_engine_overwritten(&s_eng_mem, s->location, s->offset, span, s->ww_epoch);
    if (s->ww_stale) { static u32 logs; if (logs++ < 16)
        fprintf(stderr, "[rsx engine] target %u:0x%08X %ux%u overwritten by the game since its last draw: reads decode memory%c",
                s->location, s->offset, s->w, s->h, 10); }
    return s->ww_stale;
}

/* The guest bytes a depth buffer's last pass covered (its zeta's pixel size;
 * the pool packs its maps at width x bytes-a-pixel pitch). */
static u32 eng_zdepth_span(const eng_zdepth* z)
{
    const u32 w = z->used_w ? z->used_w : z->w, h = z->used_h ? z->used_h : z->h;
    return w * h * (z->bpp ? z->bpp : 4u);
}

/* Shadow maps (small power-of-two depth targets, rsx_depth_target_is_map),
 * dropped two frames after another depth buffer was drawn over their bytes.
 * The game's shadow pool repacks every frame -- each caster's map lands at a
 * new address and size -- and the dead sweep below frees the old ones after a
 * second idle: at 4x a second of them is a lot of memory. Breaking one crate
 * in the Great Clock took the depth buffers from 13 to 133 (570 MB); the
 * owner's v96 Valkyrie fleet fight reached 288 (over 1.5 GB), past the
 * budget: 69 ms budget passes and the scene's own depth buffers dropped.
 * On the PS3 a map drawn over is gone, so nothing correct can read one. Their
 * images go to the backend's recycle bin for the next map of their size.
 * This ran only with shadow maps above the scene's scale (APH_SHADOW_RES), so
 * on an integrated GPU (Apple, Adreno: maps at the scene's scale) dead maps
 * waited the dead sweep's second: at 2x on the M-series replay 15 of them,
 * 2048x2048 D32S8 each, were 300 of 410 MB of depth.
 * Maps past the memory cap (one pixel wider) and square maps that aren't powers of two
 * are swept too (rsx_depth_target_sweepable, RACiT 0032c5f): a pool that repacks every
 * frame piled them up by the hundred. */
static u32 eng_zdepth_shadow_sweep(u64 idle_since)
{
    static u8 drop[ENG_MAX_ZDEPTHS];
    u32 ev = 0;
    for (u32 i = 0; i < g.n_zdepths; i++) {
        drop[i] = 0;
        eng_zdepth* z = &g.zdepths[i];
        if (!z->handle || z->last_use > idle_since || !rsx_depth_target_sweepable(z->w, z->h)) continue;
        int dead = !z->had_write;
        const u32 a0 = z->offset, a1 = a0 + eng_zdepth_span(z);
        for (u32 j = 0; j < g.n_zdepths && !dead; j++) {
            const eng_zdepth* o = &g.zdepths[j];
            if (j != i && o->handle && o->location == z->location && o->last_write > z->last_write &&
                o->offset < a1 && a0 < o->offset + eng_zdepth_span(o)) dead = 1;
        }
        if (!dead) continue;
        g.be->depth_target_release(g.be->user, z->handle);
        if (z->as_color) g.be->color_target_release(g.be->user, z->as_color);
        if (z->as_color_spare) g.be->color_target_release(g.be->user, z->as_color_spare);
        drop[i] = 1; ev++;
    }
    if (!ev) return 0;
    u32 j = 0;
    for (u32 i = 0; i < g.n_zdepths; i++) if (!drop[i]) { if (j != i) g.zdepths[j] = g.zdepths[i]; j++; }
    memset(&g.zdepths[j], 0, (size_t)(g.n_zdepths - j) * sizeof g.zdepths[0]);
    g.n_zdepths = j;
    g.addr_dirty = 1;
    g.bind_epoch++;
    return ev;
}

typedef struct { u64 key; u32 idx; } eng_lru_ent;
static int eng_lru_cmp(const void* a, const void* b)
{
    const u64 x = ((const eng_lru_ent*)a)->key, y = ((const eng_lru_ent*)b)->key;
    return x < y ? -1 : x > y;
}

/* Set by a backend whose video memory ran out (an image allocation failed
 * even after waiting for the GPU; rsx_vulkan_backend.c). The budgets are
 * fixed sizes, not the card's memory: at a raised internal resolution the
 * targets alone may grow past what it has. The next budget pass then evicts
 * below the budgets, and only what costs nothing to bring back -- textures
 * (decoded again from guest memory) and targets that are stale or written
 * back. */
volatile int g_rsx_vram_pressure;

static void eng_budget_enforce(void)
{
    static u64 tex_budget, rt_budget, z_budget; static u32 tex_max; static int memlog = -1;
    if (memlog < 0) {
        /* Textures: keep Android's 640 MB floor/default; raise desktop to
         * 1280 MB when VRAM budget is unknown (macOS/Linux) and 1/4 of VRAM
         * clamped to [1024, 2048] MB when known so texture-rich scenes do not
         * thrash and re-decode evicted textures. RSX_ENG_TEX_MB still overrides. */
        {
#ifdef __ANDROID__
          u64 def = 640;
          if (g_rsx_vram_budget_mb) {
              def = g_rsx_vram_budget_mb / 6u;
              if (def < 640) def = 640;
              if (def > 2048) def = 2048;
          }
#else
          u64 def = 1280;
          if (g_rsx_vram_budget_mb) {
              def = g_rsx_vram_budget_mb / 4u;
              if (def < 1024) def = 1024;
              if (def > 2048) def = 2048;
          }
#endif
          tex_budget = eng_env_mb("RSX_ENG_TEX_MB", def);
          fprintf(stderr, "[rsx mem] texture budget %llu MB (card budget %u MB)%c",
                  (unsigned long long)(tex_budget >> 20), g_rsx_vram_budget_mb, 10); }
        /* Real bytes since v64 (eng_scaled): a higher internal resolution
         * gets a bigger budget, by the scale (not its square) -- 1.5 GB each
         * at 2.0x, so a fight's targets are not evicted (and written back,
         * a GPU wait each) all the time, and VRAM stays near 4 GB. */
        { const double sc = g_rsx_res_scale > 1.0f ? g_rsx_res_scale : 1.0;
          rt_budget = (u64)((double)eng_env_mb("RSX_ENG_RT_MB", 768) * sc);
          z_budget = (u64)((double)eng_env_mb("RSX_ENG_Z_MB", 768) * sc); }
        { const char* e = getenv("RSX_ENG_TEX_MAX"); const long v = e ? atol(e) : 0;
          tex_max = v > 0 && v <= ENG_MAX_TEXTURES ? (u32)v : ENG_MAX_TEXTURES / 8u * 7u; }
        memlog = getenv("RSX_ENG_MEMLOG") ? 1 : 0;
    }
    /* eng_present has already moved s_frame_serial to this frame's end; the
     * frame began at the previous entry. Comparing against s_frame_serial
     * excluded nothing: an old second pass evicted targets and depth
     * buffers the frame had just drawn with. */
    const u64 frame_start = s_frame_serial_hist[(g.frames - 1u) & 63u];
    s_frame_serial_hist[g.frames & 63u] = s_frame_serial;
    /* A draw of the last ~second used it after this serial. */
    const u64 recent = s_frame_serial_hist[(g.frames - 60u) & 63u];
    static eng_lru_ent lru[ENG_MAX_TEXTURES > ENG_SURFACE_SLOTS ? ENG_MAX_TEXTURES : ENG_SURFACE_SLOTS];
    static unsigned long long n_tex_ev, n_rt_ev, n_z_ev;

    const int pressure = g_rsx_vram_pressure;
    if (pressure) {
        g_rsx_vram_pressure = 0;
        static u32 logs;
        if (logs < 16) { logs++; fprintf(stderr, "[rsx mem] frame %u: video memory ran out: evicting below the budgets%c", g.frames, 10); }
    }

    /* Textures. */
    u64 tex_bytes = 0;
    for (u32 i = 0; i < g.n_textures; i++) if (g.textures[i].handle) tex_bytes += g.textures[i].span;
    if ((tex_bytes > tex_budget || g.n_textures > tex_max || pressure) && g.n_textures) {
        const u64 tgt_b = pressure ? (tex_bytes < tex_budget ? tex_bytes : tex_budget) / 4u * 3u
                                   : tex_budget / 10u * 9u;
        const u32 tgt_n = tex_max / 10u * 9u;
        for (int pass = 0; pass < 2 && (tex_bytes > tgt_b || g.n_textures > tgt_n); pass++) {
            u32 n = 0;
            for (u32 i = 0; i < g.n_textures; i++) {
                const eng_texture* e = &g.textures[i];
                if (e->last_use_frame == g.frames) continue;
                if (pass == 0 && e->last_use_frame + 60u > g.frames) continue;
                lru[n].key = e->last_use_serial; lru[n].idx = i; n++;
            }
            qsort(lru, n, sizeof lru[0], eng_lru_cmp);
            static u8 drop[ENG_MAX_TEXTURES];
            memset(drop, 0, sizeof drop);
            u32 left = g.n_textures, k = 0;
            for (; k < n && (tex_bytes > tgt_b || left > tgt_n); k++) {
                eng_texture* e = &g.textures[lru[k].idx];
                eng_tex_gone(e);
                if (e->handle) { eng_tex_release(e->handle); tex_bytes -= e->span; }
                drop[lru[k].idx] = 1; left--;
            }
            if (!k) continue;
            u32 j = 0;
            for (u32 i = 0; i < g.n_textures; i++) if (!drop[i]) { if (j != i) g.textures[j] = g.textures[i]; j++; }
            /* The vacated tail still holds copies of entries that moved
             * down; an append must find empty slots there. */
            memset(&g.textures[j], 0, (size_t)(g.n_textures - j) * sizeof g.textures[0]);
            g.n_textures = j;
            n_tex_ev += k;
            eng_tex_index_rebuild();
            g.bind_epoch++;
        }
    }

    /* Colour targets and depth buffers: only what no draw of the last second
     * used, and in tiers. Under the budget's hard limit (twice the budget)
     * only what loses nothing goes: superseded or never drawn, and colour
     * that eng_surface_retire writes back to guest memory. Above it, colour
     * it cannot write back and depth buffers too -- their contents are gone
     * (a static shadow map the game shows again later would come back
     * empty), so each such depth drop is logged. A scan runs at most every
     * 30 frames unless over the hard limit. */
    /* Dead sweep, once a second even under the budgets: the tier-0 ones only
     * (never drawn, or drawn over since), which cost nothing to drop. The
     * shadow-map pool's re-packing leaves hundreds of them: the owner's 9
     * minutes of Great Clock D sat at the 512-buffer cap with ~1.4 GB of
     * depth, most of it dead, until the budget forced a scan. Their images go
     * to the backend's recycle bin for the next target of their size.
     * RSX_ENG_DEAD_SWEEP=0: only over the budgets, as before. */
    static int s_dead_sweep = -1;
    if (s_dead_sweep < 0) { const char* e = getenv("RSX_ENG_DEAD_SWEEP"); s_dead_sweep = !(e && *e == '0'); }
    u64 rt_bytes = 0;
    for (u32 i = 0; i < g.n_surfaces; i++) if (g.surfaces[i].handle) rt_bytes += eng_surface_bytes(&g.surfaces[i]);
    const u64 rt_hard = rt_budget * 2u;
    const int rt_sweep = s_dead_sweep && !pressure && rt_bytes <= rt_budget && g.frames - s_rt_scan >= 60u;
    if ((rt_bytes > rt_budget && (rt_bytes > rt_hard || g.frames - s_rt_scan >= 30u)) || (pressure && rt_bytes) || rt_sweep) {
        s_rt_scan = g.frames;
        const u64 tgt = rt_sweep ? 0u
                      : pressure && rt_bytes / 4u * 3u < rt_budget / 10u * 9u ? rt_bytes / 4u * 3u : rt_budget / 10u * 9u;
        u32 n = 0;
        for (u32 i = 0; i < g.n_surfaces; i++) {
            const eng_surface* s = &g.surfaces[i];
            if (!s->handle || i == g.last_present_surface || s->last_use > recent || s->last_use > frame_start) continue;
            u64 tier;
            if (!s->color_written || eng_surface_superseded(s) ||
                eng_surface_overwritten(i)) tier = 0;
            else if (rt_sweep) continue;
            else if (eng_surface_writes_back(s)) tier = 1;
            else if (rt_bytes > rt_hard) tier = 2;
            else continue;
            lru[n].key = (tier << 60) | (s->last_use & ((1ull << 60) - 1u)); lru[n].idx = i; n++;
        }
        qsort(lru, n, sizeof lru[0], eng_lru_cmp);
        static u8 drop[ENG_SURFACE_SLOTS];
        memset(drop, 0, sizeof drop);
        u32 ev = 0;
        for (u32 k = 0; k < n && rt_bytes > tgt; k++) {
            const u32 i = lru[k].idx;
            /* Tier 0 loses nothing and is not written back (a superseded
             * target's pixels are older than what was drawn over them). */
            if ((lru[k].key >> 60) && eng_surface_retire(i)) continue;   /* pixels not saved: keep it */
            rt_bytes -= eng_surface_bytes(&g.surfaces[i]);
            g.be->color_target_release(g.be->user, g.surfaces[i].handle);
            drop[i] = 1; ev++;
        }
        if (ev) {
            u32 j = 0, lp = g.last_present_surface;
            for (u32 i = 0; i < g.n_surfaces; i++) if (!drop[i]) {
                if (i == g.last_present_surface) lp = j;
                if (j != i) g.surfaces[j] = g.surfaces[i];
                j++;
            }
            /* eng_surface_get releases the handle of the slot it appends
             * into: left in the vacated tail, a survivor's copy there was
             * released while the survivor still used it, and the freed
             * handle came straight back as a new object (stale-handle blits,
             * VK_ERROR_DEVICE_LOST). */
            memset(&g.surfaces[j], 0, (size_t)(g.n_surfaces - j) * sizeof g.surfaces[0]);
            g.n_surfaces = j; g.last_present_surface = lp;
            n_rt_ev += ev;
            g.addr_dirty = 1;
            g.bind_epoch++;
        }
    }

    if (s_dead_sweep && !(g.frames & 1u))
        n_z_ev += eng_zdepth_shadow_sweep(s_frame_serial_hist[(g.frames - 2u) & 63u]);
    u64 z_bytes = 0;
    for (u32 i = 0; i < g.n_zdepths; i++) if (g.zdepths[i].handle) z_bytes += eng_zdepth_bytes(&g.zdepths[i]);
    const u64 z_hard = z_budget * 2u;
    const int z_sweep = s_dead_sweep && !pressure && z_bytes <= z_budget && g.frames - s_z_scan >= 60u;
    if ((z_bytes > z_budget && (z_bytes > z_hard || g.frames - s_z_scan >= 30u)) || (pressure && z_bytes) || z_sweep) {
        s_z_scan = g.frames;
        const u64 tgt = z_sweep ? 0u
                      : pressure && z_bytes / 4u * 3u < z_budget / 10u * 9u ? z_bytes / 4u * 3u : z_budget / 10u * 9u;
        u32 n = 0;
        for (u32 i = 0; i < g.n_zdepths; i++) {
            const eng_zdepth* z = &g.zdepths[i];
            if (!z->handle || z->last_use > recent || z->last_use > frame_start) continue;
            u64 tier;
            if (!z->had_write || eng_superseded(z->location, z->offset, z->w * z->h * 4u, z->last_write, z)) tier = 0;
            else if (z_sweep) continue;
            else if (z_bytes > z_hard) tier = 1;
            else continue;
            lru[n].key = (tier << 60) | (z->last_use & ((1ull << 60) - 1u)); lru[n].idx = i; n++;
        }
        qsort(lru, n, sizeof lru[0], eng_lru_cmp);
        static u8 drop[ENG_MAX_ZDEPTHS];
        memset(drop, 0, sizeof drop);
        u32 ev = 0;
        for (u32 k = 0; k < n && z_bytes > tgt; k++) {
            eng_zdepth* z = &g.zdepths[lru[k].idx];
            if (lru[k].key >> 60) eng_note_lossy_depth(z, "over the hard limit");
            z_bytes -= eng_zdepth_bytes(z);
            g.be->depth_target_release(g.be->user, z->handle);
            if (z->as_color) g.be->color_target_release(g.be->user, z->as_color);
            if (z->as_color_spare) g.be->color_target_release(g.be->user, z->as_color_spare);
            drop[lru[k].idx] = 1; ev++;
        }
        if (ev) {
            u32 j = 0;
            for (u32 i = 0; i < g.n_zdepths; i++) if (!drop[i]) { if (j != i) g.zdepths[j] = g.zdepths[i]; j++; }
            /* Same for eng_zdepth_get, which also releases the slot's
             * depth-as-colour targets. */
            memset(&g.zdepths[j], 0, (size_t)(g.n_zdepths - j) * sizeof g.zdepths[0]);
            g.n_zdepths = j;
            n_z_ev += ev;
            g.addr_dirty = 1;
            g.bind_epoch++;
        }
    }

    if ((memlog && g.frames % 120u == 0) || g.frames % 3600u == 0)
        fprintf(stderr, "[rsx mem] frame %u: textures %u (%.0f MB / %.0f), targets %u (%.0f MB / %.0f), depth %u (%.0f MB / %.0f); evicted %llu / %llu / %llu; evicted textures decoded again %llu%c",
                g.frames, g.n_textures, tex_bytes / 1048576.0, tex_budget / 1048576.0,
                g.n_surfaces, rt_bytes / 1048576.0, rt_budget / 1048576.0,
                g.n_zdepths, z_bytes / 1048576.0, z_budget / 1048576.0, n_tex_ev, n_rt_ev, n_z_ev,
                s_tex_remade, 10);
}

/* The MSAA setting changed: the two-sample targets go. A reader asks for the
 * scene by its sample size and takes the target of exactly that size first, so
 * with the setting turned off it would keep getting the last frame drawn with
 * it on. The game draws the whole scene again each frame: nothing is lost. */
static void eng_drop_two_sample(void)
{
    u32 j = 0, lp = g.last_present_surface;
    for (u32 i = 0; i < g.n_surfaces; i++) {
        eng_surface* s = &g.surfaces[i];
        if (ENG_AA_X(s->aa_grid) == 2u && ENG_AA_Y(s->aa_grid) == 1u && i != g.last_present_surface) {
            if (s->handle) g.be->color_target_release(g.be->user, s->handle);
            continue;
        }
        if (i == g.last_present_surface) lp = j;
        if (j != i) g.surfaces[j] = *s;
        j++;
    }
    /* No copy of a survivor in the vacated tail (eng_surface_get releases the
     * handle of the slot it appends into). */
    memset(&g.surfaces[j], 0, (size_t)(g.n_surfaces - j) * sizeof g.surfaces[0]);
    g.n_surfaces = j; g.last_present_surface = lp;
    g.addr_dirty = 1;
    g.bind_epoch++;
}

static void eng_present(u32 buffer_id)
{
    if (!g.ready) return;
    const u32 target = eng_present_surface(buffer_id);
    if (target == ENG_INVALID) return;
    g.surfaces[target].last_use = ++g.surf_serial;   /* Aphelion: last_use is a bind serial */
    if (DIAG(RSX_DIAG_DRAWS)) { const rsx_diag_view v = eng_diag_view(); rsx_diag_present(&v, target); }
    g.last_present_surface = target;
    extern unsigned long long ps3_qpc_us(void);
    g.be->present(g.be->user, g.surfaces[target].handle);
    /* rsx_draw_engine_set_backend_wrap: a relaxed look per present, the hook taken once. */
    if (__atomic_load_n(&s_be_wrap, __ATOMIC_RELAXED)) {
        const rsx_backend_wrap_fn w = __atomic_exchange_n(&s_be_wrap, NULL, __ATOMIC_ACQUIRE);
        const rsx_draw_backend* nb = w ? w(g.be) : NULL;
        if (nb) g.be = nb;
    }
    g.frames++;
    if (rsx_msaa_new_frame()) eng_drop_two_sample();
    s_frame_serial = g.surf_serial;
    eng_tex_pending_poll();
    if (DIAG(RSX_DIAG_STATS) && g.frames % 120 == 0) eng_stats_report();
    { const unsigned long long bt0 = ps3_qpc_us();
      eng_budget_enforce();
      rsx_geom_present(s_geometry, g.be, bt0, g.frames, g.guest_draws);
      const unsigned long long bt1 = ps3_qpc_us();
      if (bt1 - bt0 >= 20000ull) { static int n; if (n++ < 100)
          fprintf(stderr, "[present-slow] frame %u: memory budget enforcement %.1f ms%c", g.frames, (bt1 - bt0) / 1e3, 10); } }
    g.last_guest_draws = g.guest_draws;
    g.guest_draws = 0;
}

static void sink_flip(void* user, const rsx_dispatch* r, u32 arg)
{
    (void)user; (void)r;
    g.last_flip_buffer = arg & 7u;
    eng_present(g.last_flip_buffer);
}

/* ---- public API ---------------------------------------------------------- */

void rsx_draw_engine_set_backend(const rsx_draw_backend* backend)
{
    g.be = backend;
}

const rsx_draw_backend* rsx_draw_engine_backend(void) { return g.be; }
/* rsx-gpu-replay --geometry (crates/gpu-replay/src/geometry.rs) wraps these slots by index. */
#define RSX_BE_SLOT(f) (offsetof(rsx_draw_backend, f) / sizeof(void*))
_Static_assert(sizeof(rsx_draw_backend) == 55 * sizeof(void*), "geometry.rs SLOTS");
_Static_assert(RSX_BE_SLOT(pipeline_create) == 16 && RSX_BE_SLOT(bind_targets) == 18 &&
               RSX_BE_SLOT(bind_pipeline) == 19 && RSX_BE_SLOT(draw) == 28 &&
               RSX_BE_SLOT(draw_cached) == 37 && RSX_BE_SLOT(draw_cached_vi) == 39 &&
               RSX_BE_SLOT(draw_cached_vi16) == 50, "geometry.rs slot indices");
#undef RSX_BE_SLOT

void rsx_draw_engine_set_default(int on)
{
    g.default_on = on;
}

int rsx_draw_engine_enabled(void)
{
    static int cached = -1;
    static int env_seen = 0;
    static int env_on = 0;
    if (!env_seen) {
        const char* e = getenv("PS3RECOMP_RSX_ENGINE");
        env_seen = 1;
        if (e && *e) env_on = (strcmp(e, "dispatch") == 0) ? 1 : -1;
    }
    /* The environment is authoritative in both directions; without it the
     * backend's own default decides. Cached after the first backend has
     * registered, so the FIFO walker pays one compare. */
    const int on = env_on > 0 ? 1 : (env_on < 0 ? 0 : g.default_on);
    if (!g.be) return 0;
    if (cached < 0) cached = on;
    return cached;
}

int rsx_draw_engine_init(u32 width, u32 height)
{
    if (!g.be) return -1;
    g.width  = width  ? width  : 1280;
    g.height = height ? height : 720;
    rsx_diag_init();
    { const char* e = getenv("PS3RECOMP_ENG_TEXHASH_FULL");
      s_texhash_full_always = e && *e && strcmp(e, "0") != 0; }
    g.vp_cb = (u8*)calloc(1, ENG_VP_CB_BYTES);
    if (!g.vp_cb) return -1;
    s_vp_cb_changed = 1; s_vp_cb_bound = NULL;   /* a new block may reuse the old address */
    s_vp_dlo = 0; s_vp_dhi = ENG_VP_CB_BYTES;
    if (g.be->init && g.be->init(g.be->user, g.width, g.height) != 0) {
        free(g.vp_cb); g.vp_cb = NULL;
        return -1;
    }
    if (!s_geometry) s_geometry = rsx_geom_new();
    rsx_dispatch_sink sink;
    memset(&sink, 0, sizeof sink);
    sink.clear            = sink_clear;
    sink.user             = s_geometry;      /* read by the rsx_geom_ sinks alone */
    sink.begin            = rsx_geom_begin;
    sink.end              = sink_end;
    sink.draw_arrays      = rsx_geom_draw_arrays;
    sink.draw_index_array = rsx_geom_draw_indices;
    sink.inline_array     = rsx_geom_inline_array;
    sink.immediate_vertex = rsx_geom_immediate_vertex;
    sink.flip             = sink_flip;
    rsx_dispatch_init(&g.rsx, &sink);
    g.ready = 1;
    /* Display buffers the title registered before the backend came up. */
    cellGcm_replay_display_buffers_to_engine();
    fprintf(stderr, "[rsx engine] register-file draw engine up (%ux%u)\n",
            g.width, g.height);
    return 0;
}

void rsx_draw_engine_shutdown(void)
{
    if (!g.be) return;
    if (g.ready && g.be->submit_and_wait)
        g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_SHUTDOWN);
    for (u32 i = 0; i < g.n_textures; i++)
        if (g.textures[i].handle) eng_tex_release(g.textures[i].handle);
    eng_tex_pending_reset();
    for (u32 i = 0; i < g.n_pipelines; i++)
        if (g.pipelines[i].handle) g.be->pipeline_release(g.be->user, g.pipelines[i].handle);
    for (u32 i = 0; i < g.n_surfaces; i++) {
        if (g.surfaces[i].handle) g.be->color_target_release(g.be->user, g.surfaces[i].handle);
    }
    for (u32 i = 0; i < g.n_zdepths; i++) {
        if (g.zdepths[i].dbz_copy) g.be->texture_release(g.be->user, g.zdepths[i].dbz_copy);
        if (g.zdepths[i].handle) g.be->depth_target_release(g.be->user, g.zdepths[i].handle);
    }
    rsx_geom_clear(s_geometry, g.be);
    if (g.ready && g.be->shutdown) g.be->shutdown(g.be->user);

    rsx_draw_engine_set_guest_memory(NULL, NULL);
    rsx_geom_free(s_geometry); s_geometry = NULL;
    free(g.tex_staging); free(g.vp_cb); free(g.fp_cb);
    const rsx_draw_backend* be = g.be;
    memset(&g, 0, sizeof g);
    g.be = be;
}

void rsx_draw_engine_method(u32 method, u32 arg)
{
    if (!g.ready) return;
    /* The subchannel is a binding slot, not an engine selector, and a title
     * whose SPU-built command lists bind NV4097 elsewhere would otherwise
     * store its state in the wrong register bank.  Standard NV4097 methods
     * (< 0x2000) strip the subchannel with & 0x1FFC.  Driver methods
     * (0xE9xx, 0xEBxx) encode the subchannel bits as part of the address;
     * preserve them with the wider mask. */
    u32 m = (method >= 0xE000u) ? (method & 0xFFFCu) : (method & 0x1FFCu);
    rsx_dispatch_method(&g.rsx, m, arg);
}

/* Decoded in Rust, which asserts the same (crates/runtime/src/rsx/draw/render_state.rs). */
_Static_assert(sizeof(rsx_be_render_state) == 152 && offsetof(rsx_be_render_state, blend_enable) == 16 &&
               offsetof(rsx_be_render_state, depth_test) == 44 && offsetof(rsx_be_render_state, color_mask) == 68 &&
               offsetof(rsx_be_render_state, depth_clamp) == 96 && offsetof(rsx_be_render_state, s_func) == 100 &&
               offsetof(rsx_be_render_state, bs_func) == 124 && offsetof(rsx_be_render_state, poly_offset_fill) == 140 &&
               offsetof(rsx_be_render_state, poly_bias) == 148, "rsx_be_render_state is draw::RenderState");
_Static_assert(sizeof(rsx_be_sampler_desc) == 20 && offsetof(rsx_be_sampler_desc, wrap_s) == 4 &&
               offsetof(rsx_be_sampler_desc, min_lod) == 8 && offsetof(rsx_be_sampler_desc, border) == 16,
               "rsx_be_sampler_desc is be_proxy::backend::SamplerDesc");
_Static_assert(RSX_BE_FMT_R8G8B8A8 == 3 && RSX_BE_FMT_R16G16B16A16F == 10 && RSX_BE_FMT_R32F == 11 &&
               RSX_BE_FMT_R32G32B32A32F == 12, "draw::render_state::surface_format");
_Static_assert(sizeof(rsx_dsp_surface) == 96, "rsx_dsp_surface is dispatch::ffi::Surface");

/* rsx_dispatch is crates/runtime/src/rsx/dispatch's Rsx, field for field. */
_Static_assert(sizeof(rsx_dispatch) == 148176u && offsetof(rsx_dispatch, const_dirty_lo) == 82436u &&
               offsetof(rsx_dispatch, tex_gen) == 82444u && offsetof(rsx_dispatch, vtex_gen) == 82512u &&
               offsetof(rsx_dispatch, state_gen) == 82516u && offsetof(rsx_dispatch, sink) == 82520u &&
               offsetof(rsx_dispatch, in_begin_end) == 82592u && offsetof(rsx_dispatch, imm_attr_mask) == 82616u &&
               offsetof(rsx_dispatch, seen) == 82620u && offsetof(rsx_dispatch, inline_data) == 148160u &&
               offsetof(rsx_dispatch, inline_cap) == 148168u,
               "rsx_dispatch's layout changed: update crates/runtime/src/rsx/dispatch/mod.rs");

/* The register file the FIFO walker's plain-packet runs write (rsx::fifo), NULL until
 * the engine is up. */
rsx_dispatch* rsx_draw_engine_dispatch(void) { return g.ready ? &g.rsx : NULL; }

void rsx_draw_engine_methods(u32 method, const u8* be, u32 count, int incrementing)
{
    if (!g.ready) return;
    rsx_dispatch_methods(&g.rsx, method, be, count, incrementing);
}

void rsx_draw_engine_set_display_buffer(u32 buffer_id, u32 location, u32 offset,
                                        u32 pitch, u32 width, u32 height)
{
    if (buffer_id >= 8) return;
    eng_display_buffer* d = &g.display_buffers[buffer_id];
    d->location = location;
    d->offset = offset;
    d->pitch = pitch;
    d->width = width;
    d->height = height;
    d->valid = width && height;
}

void rsx_draw_engine_flush(void)
{
    if (g.ready && g.be->submit_and_wait)
        g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_GUEST_REFERENCE);
}

void rsx_draw_engine_present(void)
{
    /* A host that drives the flip itself gets whichever buffer the guest's
     * own last flip named, and display buffer 0 before there has been one:
     * a runner that both consumes 0xE944 and calls here would otherwise
     * re-present a double-buffered title's OTHER scanout. Presenting twice is
     * harmless either way -- the engine never clears the surface, so a second
     * present just blits the same image again. The FIFO walker records the
     * buffer of each flip it decodes in cellGcm's current display buffer id:
     * without it this presented "buffer 0", which A Crack in Time never
     * registers (it uses 1 and 2), so every present fell back to whatever
     * target was bound last -- some frames showed an intermediate buffer. */
    extern u32 cellGcmGetCurrentDisplayBufferId(void);
    const u32 id = cellGcmGetCurrentDisplayBufferId();
    if (id < 8) g.last_flip_buffer = id;
    eng_present(g.last_flip_buffer);
    rsx_capture_present();   /* RSX_CAPTURE (rsx_capture.h) */
}

/* The colour target whose pixels hold `off` (row pitch `pitch`): a blit may
 * start anywhere inside one. A Crack in Time copies the patch of scene behind
 * each heat-haze particle -- source = scene base + y*pitch + x*4 -- into a
 * small texture. *x, *y receive the position in guest pixels. */
static u32 eng_surface_containing(u32 loc, u32 off, u32 pitch, u32* x, u32* y)
{
    if (!pitch) return ENG_INVALID;
    u32 best = ENG_INVALID;
    for (u32 i = 0; i < g.n_surfaces; i++) {
        const eng_surface* s = &g.surfaces[i];
        if (!s->handle || s->location != loc || s->fmt != RSX_BE_FMT_R8G8B8A8 || !s->color_written) continue;
        const u32 sp = s->pitch ? s->pitch : s->w * 4u;
        if (sp != pitch || off < s->offset) continue;
        const u32 d = off - s->offset, yy = d / sp, xx = (d % sp) / 4u;
        if (yy >= s->h || xx >= s->w) continue;
        if (s->copy_h && yy >= s->copy_h) continue;    /* past what was copied into it */
        if (best == ENG_INVALID || s->last_write > g.surfaces[best].last_write) { best = i; *x = xx; *y = yy; }
    }
    return best;
}

/* Every colour target overlapping [off, off+bytes) at `loc` that holds
 * drawing guest memory has not seen, read back into guest memory (A8R8G8B8,
 * linear or swizzled power-of-two): for a CPU copy out of that range
 * (NV0039). Returns how many were synced. */
int rsx_draw_engine_sync_range(u32 loc, u32 off, u32 bytes)
{
    if (!g.ready || !g.be->readback || !bytes) return 0;
    int n = 0;
    for (u32 i = 0; i < g.n_surfaces; i++) {
        eng_surface* s = &g.surfaces[i];
        if (!s->handle || !s->color_written || s->location != loc) continue;
        if (s->synced_serial == s->last_write) continue;
        const rsx_target_image im = eng_image(s);
        const u32 span = rsx_draw_engine_target_span(&im);
        if (!span || s->offset >= (u64)off + bytes || (u64)s->offset + span <= off) continue;
        if (rsx_draw_engine_target_rows_written(&s_eng_mem, &im, 0, s->h)) continue;   /* the game's bytes are newer there */
        if (!rsx_draw_engine_target_store(g.be, &s_eng_mem, &im)) continue;
        s->synced_serial = s->last_write;
        n++;
    }
    if (n) { static int logs; if (logs < 16) { logs++;
        fprintf(stderr, "[rsx engine] %d target(s) in %u:0x%08X+0x%X read back for a CPU copy out of it%c", n, loc, off, bytes, 10); } }
    return n;
}

/* A guest flip, `frame_us` after the last: RSX_HITCH's line (diag/hitch.rs). */
void rsx_draw_engine_frame_mark(unsigned long long frame_us)
{
    if (DIAG(RSX_DIAG_HITCH)) rsx_diag_frame(g.frames, frame_us);
}

/* Rows [y, y+h) of target i, as its pitch lays them out in guest memory,
 * written by the game since the GPU last wrote the target: there the guest
 * bytes are the current ones and the GPU copy is stale, so an RSX copy out of
 * those rows has to read guest memory -- as the RSX would, since it has no
 * second copy. A Crack in Time compacts its streamed level textures with
 * NV3089 moves (32-pixel rows, 128-byte pitch) through VRAM that menu and
 * vendor targets drew into earlier; without this a move out of such memory
 * could be done on the GPU from the target's leftover pixels. (Hardening:
 * the striped textures themselves were a lifted vcmpequh., see
 * scripts/fix_vmx_alias.py.) */
static int eng_surface_rows_stale(u32 i, u32 y, u32 h)
{
    if (i >= g.n_surfaces) return 0;
    if (!g.surfaces[i].handle) return 0;
    const rsx_target_image im = eng_image(&g.surfaces[i]);
    return rsx_draw_engine_target_rows_written(&s_eng_mem, &im, y, h);
}

int rsx_draw_engine_blit(u32 src_loc, u32 src_off, u32 sx, u32 sy, u32 sw, u32 sh,
                         u32 dst_loc, u32 dst_off, u32 dx, u32 dy, u32 dw, u32 dh)
{
    return rsx_draw_engine_blit_pitched(src_loc, src_off, 0, sx, sy, sw, sh, dst_loc, dst_off, 0, dx, dy, dw, dh);
}

int rsx_draw_engine_blit_pitched(u32 src_loc, u32 src_off, u32 src_pitch, u32 sx, u32 sy, u32 sw, u32 sh,
                                 u32 dst_loc, u32 dst_off, u32 dst_pitch, u32 dx, u32 dy, u32 dw, u32 dh)
{
    if (!g.ready || !g.be->blit) return 0;
    /* A depth buffer copied as 32-bit pixels is a depth copy: the bytes are
     * D24S8 either way. A Crack in Time builds its half-res effects pass's
     * depth buffer like this; without the GPU copy that pass depth-tested
     * against nothing and its result showed as a box around the player. */
    for (u32 i = 0; i < g.n_zdepths; i++) {
        if (!g.zdepths[i].handle || g.zdepths[i].location != src_loc || g.zdepths[i].offset != src_off)
            continue;
        if (eng_zdepth_overwritten(i)) return 0;      /* the game's bytes are there now */
        const u32 zd = eng_zdepth_get(dst_loc, dst_off, dx + dw, dy + dh);
        if (zd == ENG_INVALID || zd == i) return 0;
        const u32 sh_ = g.zdepths[i].handle;          /* eng_zdepth_get may move the table */
        if (!g.be->blit(g.be->user, sh_, sx, sy, sw, sh, g.zdepths[zd].handle, dx, dy, dw, dh))
            return 0;
        g.zdepths[zd].cleared = 1;
        if (!g.zdepths[zd].had_write) g.bind_epoch++;
        g.zdepths[zd].had_write = 1;
        g.zdepths[zd].last_write = ++g.surf_serial;
        { static int n = 0; if (n < 3) { n++; fprintf(stderr, "[rsx engine] GPU depth blit %08X %ux%u -> %08X %ux%u%c", src_off, sw, sh, dst_off, dw, dh, 10); } }
        if (src_pitch && src_pitch == dst_pitch && sw * 4u == src_pitch) {
            static unsigned long long n; n++;
            if (n <= 64 || (n & (n - 1)) == 0)
                fprintf(stderr, "[rsx engine] linear move %u:0x%08X -> 0x%08X (%u rows) done on the GPU from depth 0x%08X %ux%u (ww_epoch %u, now %u, last_write %llu) (%llu so far)%c",
                        src_loc, src_off, dst_off, sh, g.zdepths[i].offset, g.zdepths[i].w, g.zdepths[i].h, g.zdepths[i].ww_epoch, rsx_ww_epoch(),
                        (unsigned long long)g.zdepths[i].last_write, n, 10);
        }
        g.zdepths[zd].snapshot_valid = 0;
        g.zdepths[zd].as_color_valid = 0;
        return 1;
    }
    u32 cs = eng_surface_find(src_loc, src_off, 0, 0);
    /* The same address with another row pitch is another image: a stale
     * target there says nothing about these bytes. */
    if (cs != ENG_INVALID && src_pitch && g.surfaces[cs].pitch && g.surfaces[cs].pitch != src_pitch)
        cs = ENG_INVALID;
    if (cs == ENG_INVALID) {                       /* from inside a target */
        u32 ix = 0, iy = 0;
        cs = eng_surface_containing(src_loc, src_off, src_pitch, &ix, &iy);
        if (cs != ENG_INVALID) {
            sx += ix; sy += iy;
            if (sx + sw > g.surfaces[cs].w) sw = g.surfaces[cs].w - sx;
            if (sy + sh > g.surfaces[cs].h) sh = g.surfaces[cs].h - sy;
            src_off = g.surfaces[cs].offset;
            { static int n = 0; if (n < 4) { n++; fprintf(stderr, "[rsx engine] blit source inside target 0x%08X at %u,%u %ux%u%c",
                                                         src_off, sx, sy, sw, sh, 10); } }
        }
    }
    /* A copy target sized up to a power of two claims rows nothing was copied
     * into: those are still only in guest memory. */
    if (cs != ENG_INVALID && g.surfaces[cs].copy_h && sy + sh > g.surfaces[cs].copy_h) {
        static unsigned long long n; n++;
        if (n <= 16 || (n & (n - 1)) == 0)
            fprintf(stderr, "[rsx engine] blit out of copy target %u:0x%08X rows %u+%u, past the %u it holds -- copied from memory (%llu so far)%c",
                    src_loc, g.surfaces[cs].offset, sy, sh, g.surfaces[cs].copy_h, n, 10);
        return 0;
    }
    if (cs != ENG_INVALID && eng_surface_rows_stale(cs, sy, sh)) {
        static unsigned long long n; n++;
        if (n <= 16 || (n & (n - 1)) == 0)
            fprintf(stderr, "[rsx engine] blit out of target %u:0x%08X rows %u+%u: the game has written them since the GPU did -- copied from memory (%llu so far)%c",
                    src_loc, g.surfaces[cs].offset, sy, sh, n, 10);
        return 0;
    }
    u32 cd = eng_surface_find(dst_loc, dst_off, 0, 0);
    /* A copy OUT of a target into memory no target covers: A Crack in Time
     * shrinks the scene into a small texture (128x63 at 0x0205F100) that its
     * heat haze over fires and its water refraction sample. Only the GPU has
     * the source's pixels, so the guest-memory copy the caller also makes
     * copies nothing useful -- the haze drew black boxes and the water came
     * out a flat slab. The destination becomes a target, filled on the GPU,
     * and a texture read at that address then finds it. */
    /* A copy target too small for this copy (the haze copies one patch per
     * particle, each its own size, into one address): grown in its own slot.
     * A new identity per size (32x18, 48x24 ... 144x77 at 0x0205F100) filled
     * the target list within minutes of fire and time effects, and the
     * targets it pushed out came back as noise. */
    if (cs != ENG_INVALID && cd != ENG_INVALID && !g.surfaces[cd].rsx_fmt &&
        (dx + dw > g.surfaces[cd].w || dy + dh > g.surfaces[cd].h) &&
        dx + dw <= ENG_MAX_SURFACE_DIM && dy + dh <= ENG_MAX_SURFACE_DIM) {
        eng_surface* c = &g.surfaces[cd];
        u32 nw = c->w > dx + dw ? c->w : dx + dw, nh = c->h > dy + dh ? c->h : dy + dh;
        { u32 p2 = 16u; while (p2 < nw) p2 <<= 1; nw = p2; }
        { u32 p2 = 16u; while (p2 < nh) p2 <<= 1; nh = p2; }
        const u32 hnew = g.be->color_target_create(g.be->user, RSX_BE_FMT_R8G8B8A8, nw, nh, NULL, 0);
        if (!hnew) return 0;
        g.be->color_target_release(g.be->user, c->handle);
        c->handle = hnew; c->w = nw; c->h = nh;
        c->color_written = 0;
        c->copy_h = 0;                                /* the new image holds nothing yet */
        g.bind_epoch++;
        { static int n = 0; if (n < 8) { n++; fprintf(stderr, "[rsx engine] copy target %u:0x%08X grown to %ux%u%c",
                                                     dst_loc, dst_off, nw, nh, 10); } }
    }
    if (cs != ENG_INVALID && cd == ENG_INVALID && g.surfaces[cs].color_written &&
        g.surfaces[cs].fmt == RSX_BE_FMT_R8G8B8A8 && dw && dh &&
        dx + dw <= ENG_MAX_SURFACE_DIM && dy + dh <= ENG_MAX_SURFACE_DIM) {
        const u32 src_handle = g.surfaces[cs].handle;
        u32 tw = dx + dw, th = dy + dh;
        if (dst_pitch >= 4u && dst_pitch / 4u > tw) tw = dst_pitch / 4u;   /* the whole row, as a reader declares it */
        { u32 p2 = 16u; while (p2 < tw) p2 <<= 1; tw = p2; }              /* settles after a size or two */
        { u32 p2 = 16u; while (p2 < th) p2 <<= 1; th = p2; }
        cd = eng_surface_get(dst_loc, dst_off, tw, th, RSX_BE_FMT_R8G8B8A8, dst_pitch, 0x101u);
        if (cd != ENG_INVALID && g.surfaces[cd].handle != src_handle) {
            g.surfaces[cd].pitch = dst_pitch;
            g.surfaces[cd].rsx_fmt = 0;            /* layout unknown: never written back */
            { static int n = 0; if (n < 8) { n++; fprintf(stderr, "[rsx engine] copy target %u:0x%08X %ux%u made for a blit out of 0x%08X%c",
                                                         dst_loc, dst_off, dx + dw, dy + dh, src_off, 10); } }
        }
        if (cd != ENG_INVALID && eng_surface_find(src_loc, src_off, 0, 0) != cs) return 0;   /* the table moved */
    }
    if (cs == ENG_INVALID || cd == ENG_INVALID || cs == cd) return 0;
    /* Readers' cached bindings change only when the target first holds
     * something: one epoch bump per haze particle re-resolved every unit of
     * every later draw. */
    if (!g.surfaces[cd].color_written) g.bind_epoch++;
    g.surfaces[cd].color_written = 1;
    g.surfaces[cd].last_write = ++g.surf_serial;
    g.surfaces[cd].ww_epoch = rsx_ww_epoch();
    { static int n = 0; if (n < 8) { n++; fprintf(stderr, "[rsx engine] GPU colour blit %08X %u,%u %ux%u -> %08X %u,%u %ux%u%c",
                                                  src_off, sx, sy, sw, sh, dst_off, dx, dy, dw, dh, 10); } }
    if (src_pitch && src_pitch == dst_pitch && sw * 4u == src_pitch) {
        static unsigned long long n; n++;
        const eng_surface* c = &g.surfaces[cs];
        if (n <= 64 || (n & (n - 1)) == 0)
            fprintf(stderr, "[rsx engine] linear move %u:0x%08X -> 0x%08X (rows %u+%u) done on the GPU from target 0x%08X %ux%u pitch %u fmt %u copy_h %u (ww_epoch %u, now %u) (%llu so far)%c",
                    src_loc, c->offset + sy * (c->pitch ? c->pitch : c->w * 4u), dst_off, sy, sh, c->offset, c->w, c->h, c->pitch, c->rsx_fmt, c->copy_h,
                    c->ww_epoch, rsx_ww_epoch(), n, 10);
    }
    if (!g.be->blit(g.be->user, g.surfaces[cs].handle, sx, sy, sw, sh,
                    g.surfaces[cd].handle, dx, dy, dw, dh)) return 0;
    if (!g.surfaces[cd].rsx_fmt && dy + dh > g.surfaces[cd].copy_h)
        g.surfaces[cd].copy_h = dy + dh;              /* a copy target: rows it now holds */
    return 1;
}

void rsx_draw_engine_present_buffer(u32 buffer_id)
{
    g.last_flip_buffer = buffer_id & 7u;
    eng_present(g.last_flip_buffer);
}

void rsx_draw_engine_note_flip(u32 buffer_id)
{
    g.last_flip_buffer = buffer_id & 7u;
}

u32 rsx_draw_engine_guest_draws(void)
{
    return g.last_guest_draws;
}

u32 rsx_draw_engine_readback_center(void)
{
    if (!g.ready || !g.be->readback) return 0;
    const u32 slot = g.last_present_surface;
    if (slot >= g.n_surfaces) return 0;
    const eng_surface* s = &g.surfaces[slot];
    if (!s->handle || s->fmt != RSX_BE_FMT_R8G8B8A8 || !s->w || !s->h) return 0;
    u8 px[4] = { 0, 0, 0, 0 };
    g.be->readback(g.be->user, s->handle, s->w / 2u, s->h / 2u, 1, 1, px, 4);
    /* Decoded rows are R,G,B,A; the guest's own clear colour is A8R8G8B8, and
     * a host comparing the two wants them in the same order. */
    return ((u32)px[3] << 24) | ((u32)px[0] << 16) |
           ((u32)px[1] << 8)  |  (u32)px[2];
}

/* ---- GPU capture and replay (rsx_capture.h) ------------------------------
 *
 * A capture starts from a known engine: everything it caches is dropped, in
 * the game when the capture starts and in the replay before every pass over
 * it, so both draw from the same guest memory with the same register file.
 * The pipelines stay (they are what their key says), and so do the counters
 * other caches compare against, which only ever move forward. */
extern void rsx_be_proxy_sync(void);

const void* rsx_draw_engine_capture_dispatch(uint32_t* bytes)
{
    if (bytes) *bytes = (uint32_t)sizeof g.rsx;
    return &g.rsx;
}

void rsx_draw_engine_capture_reset(const void* dispatch, uint32_t bytes)
{
    if (!g.ready || !g.be) return;
    if (g.be->submit_and_wait) g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_SHUTDOWN);
    rsx_be_proxy_sync();
    for (u32 i = 0; i < g.n_textures; i++)
        if (g.textures[i].handle) eng_tex_release(g.textures[i].handle);
    eng_tex_pending_reset();
    for (u32 i = 0; i < g.n_surfaces; i++) {
        if (g.surfaces[i].handle) g.be->color_target_release(g.be->user, g.surfaces[i].handle);
    }
    for (u32 i = 0; i < g.n_zdepths; i++) {
        eng_zdepth* z = &g.zdepths[i];
        if (z->dbz_copy) g.be->texture_release(g.be->user, z->dbz_copy);
        if (z->as_color) g.be->color_target_release(g.be->user, z->as_color);
        if (z->as_color_spare) g.be->color_target_release(g.be->user, z->as_color_spare);
        if (z->handle) g.be->depth_target_release(g.be->user, z->handle);
    }
    rsx_geom_clear(s_geometry, g.be);
    if (g.be->geom_reset) g.be->geom_reset(g.be->user);

    /* Kept: the backend, the sizes, the dispatcher, the pipelines, the
     * display buffers and the scratch buffers (whose contents every use
     * rewrites). */
    static eng_pipeline pipes[ENG_MAX_PIPELINES];
    static u32 pipe_index[ENG_PIPE_INDEX];
    static rsx_dispatch rsx;
    static eng_display_buffer disp[8];
    memcpy(pipes, g.pipelines, sizeof pipes);
    memcpy(pipe_index, g.pipe_index, sizeof pipe_index);
    memcpy(&rsx, &g.rsx, sizeof rsx);
    memcpy(disp, g.display_buffers, sizeof disp);
    const rsx_draw_backend* be = g.be;
    const int default_on = g.default_on;
    const u32 width = g.width, height = g.height, n_pipelines = g.n_pipelines, last_flip = g.last_flip_buffer;
    u8* tex_staging = g.tex_staging; const u32 tex_staging_cap = g.tex_staging_cap;
    u8* vp_cb = g.vp_cb; u8* fp_cb = g.fp_cb; const u32 fp_cb_cap = g.fp_cb_cap;
    memset(&g, 0, sizeof g);
    g.be = be; g.ready = 1; g.default_on = default_on; g.width = width; g.height = height;
    memcpy(g.pipelines, pipes, sizeof pipes);
    memcpy(g.pipe_index, pipe_index, sizeof pipe_index);
    g.n_pipelines = n_pipelines;
    for (u32 i = 0; i < g.n_pipelines; i++) g.pipelines[i].used = 0;
    memcpy(g.display_buffers, disp, sizeof disp);
    g.last_flip_buffer = last_flip;
    g.tex_staging = tex_staging; g.tex_staging_cap = tex_staging_cap;
    g.vp_cb = vp_cb; g.fp_cb = fp_cb; g.fp_cb_cap = fp_cb_cap;
    if (g.vp_cb) memset(g.vp_cb, 0, ENG_VP_CB_BYTES);
    g.addr_dirty = 1;
    if (dispatch && bytes == (uint32_t)sizeof rsx) {
        /* Another process's dispatcher: its registers and generations, this
         * one's sink and inline buffer. */
        const rsx_dispatch_sink sink = rsx.sink;
        u8* inl = rsx.inline_data; const u32 inl_cap = rsx.inline_cap;
        memcpy(&rsx, dispatch, sizeof rsx);
        rsx.sink = sink; rsx.inline_data = inl; rsx.inline_cap = inl_cap; rsx.inline_len = 0;
    }
    memcpy(&g.rsx, &rsx, sizeof rsx);
    g.rsx.const_dirty_lo = 0; g.rsx.const_dirty_hi = RSX_DSP_NUM_CONSTANTS;

    s_vp_cb_changed = 1; s_vp_cb_bound = NULL; s_vp_dlo = 0; s_vp_dhi = ENG_VP_CB_BYTES;
    s_fpc.valid = 0; s_fpc.ptr = NULL;
    memset(s_fpc_ways, 0, sizeof s_fpc_ways);
    memset(&s_dbz, 0, sizeof s_dbz);
    s_ps_last_n = 0;
    s_last.valid = 0;   /* the last draw's derived state is from before the reset */
    memset(s_tex_gone, 0, sizeof s_tex_gone);
    memset(s_unit_memo, 0, sizeof s_unit_memo);
    memset(s_tex_sub, 0, sizeof s_tex_sub);
    memset(s_tex_reint, 0, sizeof s_tex_reint);
    s_tex_set = 0xFFFFu;
    memset(s_frame_serial_hist, 0, sizeof s_frame_serial_hist);
    s_frame_serial = 0; s_n_own_read = 0;
    s_retry_frame = s_retries = s_spot = s_spot_frame = s_spot_n = s_rt_scan = s_z_scan = 0;
    if (g.be->submit_and_wait) g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_SHUTDOWN);
    rsx_be_proxy_sync();
}
