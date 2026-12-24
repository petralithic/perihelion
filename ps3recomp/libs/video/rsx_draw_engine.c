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
#define ENG_MAX_VTEXTURES  64
#define ENG_MAX_PIPELINES  8192
#define ENG_PIPELINE_INDEX 16384u        /* open-addressed key index, 2x the table */
#define ENG_VP_MEMO        8
#define ENG_MAX_BATCHES    256
#define ENG_PIPE_INDEX     16384     /* power of two, > 1.5x pipelines */
#define ENG_VERT_STRIDE    (RSX_DSP_NUM_VERTEX_ATTR * 16u)
#define ENG_INVALID        0xFFFFFFFFu
/* Texture size limits and the stacked-3D test: Rust, crates/runtime rsx::texmask. */
int rsx_tex3d_stackable(u32 dimension, u32 depth, u32 format, int cubemap, u32 w, u32 h, int dyn_tex);
int rsx_tex_size_ok(u32 w, u32 h, int stacked);
/* A surface declaration beyond this is a guest pointer read as clip
 * dimensions. rsx_live_draw.c's surface-guard (2625) preserves the existing
 * target rather than destroying a live one. */
#define ENG_MAX_SURFACE_DIM 8192u

/* Cycle counters for the RSX_ENG_STATS breakdown. Off, they read 0: about a
 * dozen rdtsc per draw was measurable at 6000 draws a frame. */
static int s_eng_prof = -1;
/* Per guest frame: what the render thread did, for the frame-drop report
 * (rsx_draw_engine_frame_mark). */
static struct { u32 draws, tex_ups, pipes, surfs, snaps, zcreates; u64 tex_cyc, pipe_cyc, sink_cyc, create_cyc, snap_cyc, be_cyc; } s_hf;
/* A raw cycle counter: the TSC on x86-64, the virtual counter on ARM64 (its
 * rate differs; every user converts through a measured rate). */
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
static inline u64 eng_rdtsc(void)
{
    if (__builtin_expect(s_eng_prof <= 0, 1)) {
        if (s_eng_prof < 0) s_eng_prof = getenv("RSX_ENG_STATS") ? 1 : 0;
        if (!s_eng_prof) return 0;
    }
    return eng_cycles();
}
/* The frame-drop report's few (RSX_HITCH): two a draw and the rare events. It used to
 * turn on all the stage counters above too, a few dozen rdtsc a draw for numbers it never printed. */
static int s_eng_hf = -1;
static inline u64 eng_hf_tsc(void)
{
    if (__builtin_expect(s_eng_hf <= 0, 1)) {
        if (s_eng_hf < 0) s_eng_hf = (getenv("RSX_ENG_STATS") || getenv("RSX_HITCH")) ? 1 : 0;
        if (!s_eng_hf) return 0;
    }
    return eng_cycles();
}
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
#define M_ALPHA_REF           0x030C
#define M_BLEND_ENABLE        0x0310
#define M_BLEND_SFACTOR       0x0314
#define M_BLEND_DFACTOR       0x0318
#define M_BLEND_COLOR         0x031C
#define M_BLEND_EQUATION      0x0320
#define M_COLOR_MASK          0x0324
#define M_STENCIL_TEST_ENABLE 0x0328
#define M_STENCIL_MASK        0x032C
#define M_STENCIL_FUNC        0x0330
#define M_STENCIL_FUNC_REF    0x0334
#define M_STENCIL_FUNC_MASK   0x0338
#define M_STENCIL_OP_FAIL     0x033C
#define M_STENCIL_OP_ZFAIL    0x0340
#define M_STENCIL_OP_ZPASS    0x0344
#define M_TWO_SIDED_STENCIL   0x0348
#define M_BACK_STENCIL_FUNC   0x0350
#define M_BACK_STENCIL_OP_FAIL  0x035C
#define M_BACK_STENCIL_OP_ZFAIL 0x0360
#define M_BACK_STENCIL_OP_ZPASS 0x0364
#define M_DEPTH_BOUNDS_ENABLE 0x0380
#define M_DEPTH_BOUNDS_MIN    0x0384
#define M_DEPTH_BOUNDS_MAX    0x0388
#define M_SCISSOR_HORIZONTAL  0x08C0
#define M_SCISSOR_VERTICAL    0x08C4
#define M_DEPTH_FUNC          0x0A6C
#define M_DEPTH_WRITE         0x0A70
#define M_DEPTH_TEST_ENABLE   0x0A74
#define M_ZSTENCIL_CLEAR      0x1D8C
#define M_POLY_OFFSET_POINT   0x0A60
#define M_POLY_OFFSET_LINE    0x0A64
#define M_POLY_OFFSET_FILL    0x0A68
#define M_POLY_OFFSET_FACTOR  0x0A78
#define M_POLY_OFFSET_BIAS    0x0A7C
#define M_ZMIN_MAX_CONTROL    0x1D78

/* ---- module state -------------------------------------------------------- */

typedef struct {
    u32 location, offset;
    u32 w, h;
    u32 pitch;              /* guest bytes per row, from SET_SURFACE_PITCH */
    u32 aa_grid;            /* samples per pixel, aa_sx | aa_sy << 8          */
    rsx_be_format fmt;
    u32 handle;
    u32 feedback;          /* last immutable own-target copy, engine-owned */
    u64 color_serial;       /* g.write_serial of the last colour write, or 0 */
    int guest_dirty;        /* rendered since guest memory last got a copy   */
    int color_written;     /* a draw with colour writes has targeted it */
    u32 draws_since_present, last_clip;   /* RSX_ENG_PRESENT_LOG */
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
    int guest_dirty;       /* written since guest memory last got a copy     */
    u32 zfmt, pitch;       /* SURFACE_FORMAT depth field and zeta pitch then */
    u32 conv;              /* depth_as_color of the depth at conv_serial, or 0 */
    u32 conv_w, conv_h, conv_fmt;
    u64 conv_serial;
    u32 ext_w, ext_h;      /* the largest clip it was bound with: past it,
                            * nothing was drawn or cleared (eng_clear_rect) */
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
    u32 span;              /* its byte span at `levels` (eng_texture_span) */
    u32 ww_epoch;          /* rsx_ww epoch its content was last checked in (0 = never) */
    u64 content_hash;
    u64 sparse_hash;            /* eng_texture_sparse_hash, the per-frame check */
    u32 last_full_frame;        /* g.frames of the last full content hash */
    u32 last_hash_frame;
    u64 last_use_serial;
    u32 depth;                  /* slices of a 3D texture, else 1 */
    int rewritten;              /* guest bytes rewritten by the engine itself */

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

typedef struct { u32 first, count; } eng_batch;

/* A vertex program's identity hash, remembered with the exact bytes it was
 * computed from: the transform program changes only on upload, but every
 * draw re-derives the pipeline key from it. */
typedef struct {
    const u8* uc;
    u32 bytes;
    u64 seed, hash;
    u8 copy[RSX_DSP_VP_INSTR * 16u];
} eng_vp_memo;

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
    u16 pipeline_index[ENG_PIPELINE_INDEX];   /* pipelines[] slot + 1, 0 = empty */
    eng_vp_memo vp_memo[ENG_VP_MEMO];
    u32 vp_memo_next;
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
    u32* indices;
    u32 index_cap;

    rsx_fp_constant_block fp_constants;
} g;

/* APH_BLOOM (rsx_host_ui.c, live from the menu): 0 off, 1 low, 2 medium,
 * 3 high, the game's own glow. */
int g_aph_bloom = 1;   /* 1 on, 0 off; written by the host UI thread, read per draw: relaxed atomics, a lone value */

/* The decompilers' HLSL. The VP decompiler builds bodies up to 192 KB. */
static char s_vs_hlsl[256 * 1024];
static char s_ps_hlsl[256 * 1024];

/* The draw accumulator: one BEGIN_END group's batches, references and cuts. */
static struct {
    /* Grown as needed: a group may carry any number of DRAW_ARRAYS /
     * DRAW_INDEX_ARRAY ranges (each at most 256 vertices). They were capped
     * at 256 ranges, and whatever came after was dropped without a word. */
    eng_batch* arr;
    u32 n_arr, cap_arr;
    eng_batch* idx;
    u32 n_idx, cap_idx;
    u32 n_packets;

    rsx_vertex_ref* refs;
    u32 n_refs, cap_refs, n_source_refs;
    int refs_remapped;
    rsx_vertex_remap ref_remap;

    u32* cuts;
    u32 n_cuts, cap_cuts;

    u8* verts;
    u64 verts_cap;
    u32 n_verts;

    /* Canonical ATTR0..15 float4 snapshots for register-based vertices.
     * Bounded separately from compact GPU staging; never fetch stale arrays. */
    float (*immediate)[RSX_DSP_NUM_VERTEX_ATTR][4];
    u32 n_immediate, cap_immediate;

    rsx_vertex_layout_plan layout;
    rsx_vertex_fetch_plan fetch_plan;
    int fetch_ok;

    /* INLINE_ARRAY stream for this group, when the vertices came down the
     * FIFO rather than from a vertex array. */
    const u8* inl;
    u32 inl_bytes;
    u32 inline_dropped_at_begin;
} dc;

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

/* Detiled copies the vertex, index and program fetches of one draw read
 * (eng_fetch_ptr). The fetch plan keeps pointers into them for the whole
 * draw, so a chunk never moves; all are reused from the next draw on. */
#define ENG_ARENA_CHUNK (1u << 20)
typedef struct eng_arena_chunk {
    struct eng_arena_chunk* next;
    u32 cap, used;
    u8 data[];
} eng_arena_chunk;
static eng_arena_chunk* s_arena;

static u8* eng_arena_alloc(u32 bytes)
{
    bytes = (bytes + 15u) & ~15u;
    for (eng_arena_chunk* c = s_arena; c; c = c->next)
        if (c->cap - c->used >= bytes) {
            u8* p = c->data + c->used;
            c->used += bytes;
            return p;
        }
    const u32 cap = bytes > ENG_ARENA_CHUNK ? bytes : ENG_ARENA_CHUNK;
    eng_arena_chunk* c = (eng_arena_chunk*)malloc(sizeof(*c) + cap);
    if (!c) return NULL;
    c->next = s_arena;
    c->cap = cap;
    c->used = bytes;
    s_arena = c;
    return c->data;
}

static void eng_arena_reset(void)
{
    for (eng_arena_chunk* c = s_arena; c; c = c->next) c->used = 0;
}

/* [offset, offset + len) read through the tiling into the arena; what
 * guest memory does not back reads as zero. */
static const u8* eng_fetch_detiled(u32 location, u32 offset, u32 len)
{
    if ((u64)offset + len > 0x100000000ull) len = (u32)(0x100000000ull - offset);
    u8* p = len ? eng_arena_alloc(len) : NULL;
    if (p) rsx_tiled_read(&s_eng_mem, location, offset, p, len);
    return p;
}

/* eng_guest_ptr for the vertex, index and program fetches: a range that
 * touches a tiled main-memory region comes back detiled, valid until the
 * next draw. */
static const u8* eng_fetch_ptr(void* user, u32 location, u32 offset, u32 min_bytes)
{
    const u8* raw = eng_guest_ptr(user, location, offset, min_bytes);
    if (!raw || !eng_tiled(location, offset, min_bytes)) return raw;
    return eng_fetch_detiled(location, offset, min_bytes);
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

/* eng_fnv1a(uc, bytes, seed) for a vertex program, reused while the bytes
 * are unchanged. A byte compare is far cheaper than the byte-serial hash. */
static u64 eng_vp_hash(const u8* uc, u32 bytes, u64 seed)
{
    if (bytes > sizeof g.vp_memo[0].copy) return eng_fnv1a(uc, bytes, seed);
    for (u32 i = 0; i < ENG_VP_MEMO; i++) {
        eng_vp_memo* m = &g.vp_memo[i];
        if (m->uc == uc && m->bytes == bytes && m->seed == seed &&
            !memcmp(m->copy, uc, bytes))
            return m->hash;
    }
    eng_vp_memo* m = &g.vp_memo[g.vp_memo_next++ % ENG_VP_MEMO];
    m->uc = uc;
    m->bytes = bytes;
    m->seed = seed;
    memcpy(m->copy, uc, bytes);
    m->hash = eng_fnv1a(uc, bytes, seed);
    return m->hash;
}

static u32 eng_pipeline_slot(u64 key)
{
    return (u32)((key ^ (key >> 29)) * 0x9E3779B97F4A7C15ull >> 40) & (ENG_PIPELINE_INDEX - 1u);
}
/* xxh64-style 4-lane hash: validating a cached draw hashes its raw guest
 * bytes on every use, so this has to run at memory speed. */
static inline u64 eng_rotl(u64 x, int r) { return (x << r) | (x >> (64 - r)); }
static u64 eng_hash_bytes(const void* data, size_t n, u64 seed)
{
    const u64 P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full;
    const u8* p = (const u8*)data;
    u64 a = seed + P1 + P2, b = seed + P2, c = seed, d = seed - P1;
    while (n >= 32) {
        u64 w[4]; memcpy(w, p, 32);
        a = eng_rotl(a + w[0] * P2, 31) * P1;
        b = eng_rotl(b + w[1] * P2, 31) * P1;
        c = eng_rotl(c + w[2] * P2, 31) * P1;
        d = eng_rotl(d + w[3] * P2, 31) * P1;
        p += 32; n -= 32;
    }
    u64 h = eng_rotl(a, 1) + eng_rotl(b, 7) + eng_rotl(c, 12) + eng_rotl(d, 18) + n;
    while (n >= 8) { u64 w; memcpy(&w, p, 8); h = eng_rotl(h ^ (eng_rotl(w * P2, 31) * P1), 27) * P1; p += 8; n -= 8; }
    while (n) { h = eng_rotl(h ^ (*p * P1), 11) * P2; p++; n--; }
    h ^= h >> 33; h *= P2; h ^= h >> 29;
    return h;
}

#if defined(__SSE2__) || defined(_M_X64) || defined(__aarch64__)
/* Content hash for long runs (geometry and texture validation hash their raw
 * guest bytes, megabytes a frame in a city). Only ever compared with itself
 * within a run, so its forms needn't agree. The key and the closing fold are
 * the same for all of them. */
static const u64 s_eng_secret[24] = {
    0xBE4BA423396CFEB8ull, 0x1CAD21F72C81017Cull, 0xDB979083E96DD4DEull, 0x1F67B3B7A4A44072ull,
    0x78E5C0CC4EE679CBull, 0x2172FFCC7DD05A82ull, 0x8E2443F7744608B8ull, 0x4C263A81E69035E0ull,
    0xCB00C391BB52283Cull, 0xA32E531B8B65D088ull, 0x4EF90DA297486471ull, 0xD8ACDEA946EF1938ull,
    0x3F349CE33F76FAA8ull, 0x1D4F0BC7C7BBDCF9ull, 0x3159B4CD4BE0518Aull, 0x647378D9C97E9FC8ull,
    0xC3EBD33483ACC5EAull, 0xEB6313FAFFA081C5ull, 0x49DAF0B751DD0D17ull, 0x9E68D429265516D3ull,
    0xFCA1477D58BE162Bull, 0xCE31D07AD1B8F88Full, 0x280416958F3ACB45ull, 0x7E404BBBCAFBD7AFull };
/* `nl` accumulator lanes and the `n - done` bytes after the last stripe into one value. */
static u64 eng_hash_fold(const u64* lanes, int nl, const u8* p, size_t done, size_t n, u64 seed)
{
    u64 h = eng_hash_bytes(p + done, n - done, seed ^ (u64)n);
    for (int i = 0; i < nl; i++) h = eng_rotl(h ^ (lanes[i] * 0xC2B2AE3D27D4EB4Full), 27) * 0x9E3779B185EBCA87ull;
    h ^= h >> 33; h *= 0xC2B2AE3D27D4EB4Full; h ^= h >> 29;
    return h;
}
#endif

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
/* An XXH3-style accumulator -- per 64-byte stripe, (data ^ key) lo*hi
 * 32x32->64 products plus the data with its 64-bit halves swapped, eight
 * 64-bit lanes in four SSE2 registers, scrambled every 1 KB -- about three
 * times the scalar loop's speed. */
static u64 eng_hash_long(const void* data, size_t n, u64 seed)
{
    const u8* p = (const u8*)data;
    __m128i acc[4];
    acc[0] = _mm_set_epi64x((long long)0x9E3779B185EBCA87ull, (long long)(seed ^ 0xC2B2AE3D27D4EB4Full));
    acc[1] = _mm_set_epi64x((long long)0x165667B19E3779F9ull, (long long)(seed + 0x27D4EB2F165667C5ull));
    acc[2] = _mm_set_epi64x((long long)0x85EBCA77C2B2AE63ull, (long long)(seed - 0x85EBCA77C2B2AE63ull));
    acc[3] = _mm_set_epi64x((long long)0x27D4EB2F165667C5ull, (long long)(seed ^ 0x9E3779B97F4A7C15ull));
    const __m128i prime = _mm_set1_epi32((int)0x9E3779B1u);
    const size_t stripes = n / 64u;
    for (size_t st = 0; st < stripes; st++) {
        const u8* q = p + st * 64u;
        const u8* k = (const u8*)s_eng_secret + (st & 15u) * 8u;
        for (int i = 0; i < 4; i++) {
            const __m128i d = _mm_loadu_si128((const __m128i*)(q + i * 16));
            const __m128i dk = _mm_xor_si128(d, _mm_loadu_si128((const __m128i*)(k + i * 16)));
            const __m128i prod = _mm_mul_epu32(dk, _mm_shuffle_epi32(dk, _MM_SHUFFLE(0, 3, 0, 1)));
            acc[i] = _mm_add_epi64(acc[i], _mm_add_epi64(prod, _mm_shuffle_epi32(d, _MM_SHUFFLE(1, 0, 3, 2))));
        }
        if ((st & 15u) == 15u)
            for (int i = 0; i < 4; i++) {
                __m128i a = _mm_xor_si128(acc[i], _mm_srli_epi64(acc[i], 47));
                a = _mm_xor_si128(a, _mm_loadu_si128((const __m128i*)((const u8*)s_eng_secret + 128 + i * 16)));
                const __m128i lo = _mm_mul_epu32(a, prime);
                const __m128i hi = _mm_mul_epu32(_mm_shuffle_epi32(a, _MM_SHUFFLE(3, 3, 1, 1)), prime);
                acc[i] = _mm_add_epi64(lo, _mm_slli_epi64(hi, 32));
            }
    }
    u64 lanes[8];
    for (int i = 0; i < 4; i++) _mm_storeu_si128((__m128i*)(lanes + i * 2), acc[i]);
    return eng_hash_fold(lanes, 8, p, stripes * 64u, n, seed);
}
#elif defined(__aarch64__)
#include <arm_neon.h>
/* The same accumulator in NEON (Android/arm64), lane for lane the SSE2 one:
 * vmull_u32 of the narrowed low and high halves is _mm_mul_epu32's lo*hi
 * product, vextq_u64 the 64-bit half swap. Without it arm64 took the scalar
 * loop -- three times slower on megabytes a frame. */
static inline u64 eng_hash_long_mul(const void* data, size_t n, u64 seed)   /* inline: unused where AES is */
{
    const u8* p = (const u8*)data;
    uint64x2_t acc[4];
    acc[0] = vcombine_u64(vcreate_u64(seed ^ 0xC2B2AE3D27D4EB4Full), vcreate_u64(0x9E3779B185EBCA87ull));
    acc[1] = vcombine_u64(vcreate_u64(seed + 0x27D4EB2F165667C5ull), vcreate_u64(0x165667B19E3779F9ull));
    acc[2] = vcombine_u64(vcreate_u64(seed - 0x85EBCA77C2B2AE63ull), vcreate_u64(0x85EBCA77C2B2AE63ull));
    acc[3] = vcombine_u64(vcreate_u64(seed ^ 0x9E3779B97F4A7C15ull), vcreate_u64(0x27D4EB2F165667C5ull));
    const uint32x2_t prime = vdup_n_u32(0x9E3779B1u);
    const size_t stripes = n / 64u;
    for (size_t st = 0; st < stripes; st++) {
        const u8* q = p + st * 64u;
        const u8* k = (const u8*)s_eng_secret + (st & 15u) * 8u;
        for (int i = 0; i < 4; i++) {
            const uint64x2_t d = vreinterpretq_u64_u8(vld1q_u8(q + i * 16));
            const uint64x2_t dk = veorq_u64(d, vreinterpretq_u64_u8(vld1q_u8(k + i * 16)));
            const uint64x2_t prod = vmull_u32(vmovn_u64(dk), vshrn_n_u64(dk, 32));
            acc[i] = vaddq_u64(acc[i], vaddq_u64(prod, vextq_u64(d, d, 1)));
        }
        if ((st & 15u) == 15u)
            for (int i = 0; i < 4; i++) {
                uint64x2_t a = veorq_u64(acc[i], vshrq_n_u64(acc[i], 47));
                a = veorq_u64(a, vreinterpretq_u64_u8(vld1q_u8((const u8*)s_eng_secret + 128 + i * 16)));
                const uint64x2_t lo = vmull_u32(vmovn_u64(a), prime);
                const uint64x2_t hi = vmull_u32(vshrn_n_u64(a, 32), prime);
                acc[i] = vaddq_u64(lo, vshlq_n_u64(hi, 32));
            }
    }
    u64 lanes[8];
    for (int i = 0; i < 4; i++) vst1q_u64(lanes + i * 2, acc[i]);
    return eng_hash_fold(lanes, 8, p, stripes * 64u, n, seed);
}
#if defined(__ARM_FEATURE_AES)
/* The same job with the AES unit as the mixer (Apple arm64; Android cores without
 * the crypto extension keep the multiply form): each 16 bytes go through one
 * AESE+AESMC round into one of eight running states, 128 bytes a step, as gxhash and
 * ahash do on arm64. On an M1 Pro it hashes about twice as fast as the multiply
 * form (52-65 against 27-30 GB/s for 4-64 KB runs, warm or from memory), and the
 * RSX walker spent about a quarter of its time here on the Zolar route
 * (frame-phases, 2026-12-02). Eight states, not four: each state is a chain of
 * dependent rounds, so four kept the loop waiting on round latency (and clang put
 * a vector move in each chain, 17 instructions per 64 bytes); eight run 23 per
 * 128 bytes with no moves, 1.5-1.9x for cached 4 KB-1 MB runs (the same from
 * memory, which bounds it there). */
static u64 eng_hash_long_aes(const void* data, size_t n, u64 seed)
{
    const u8* p = (const u8*)data;
    uint8x16_t s[8];
    for (int i = 0; i < 8; i++) s[i] = vreinterpretq_u8_u64(vdupq_n_u64(seed ^ s_eng_secret[i]));
    size_t done = 0;
    for (; n - done >= 128u; done += 128u)
        for (int i = 0; i < 8; i++) s[i] = vaesmcq_u8(vaeseq_u8(s[i], vld1q_u8(p + done + i * 16)));
    if (n - done >= 64u) {
        for (int i = 0; i < 4; i++) s[i] = vaesmcq_u8(vaeseq_u8(s[i], vld1q_u8(p + done + i * 16)));
        done += 64u;
    }
    /* Fold the eight states pairwise, then two more rounds with a constant so every
     * input byte reaches every output byte. */
    for (int w = 1; w < 8; w *= 2)
        for (int i = 0; i < 8; i += 2 * w) s[i] = vaesmcq_u8(vaeseq_u8(s[i], s[i + w]));
    const uint8x16_t k = vreinterpretq_u8_u64(vdupq_n_u64(s_eng_secret[20]));
    s[0] = vaesmcq_u8(vaeseq_u8(vaesmcq_u8(vaeseq_u8(s[0], k)), k));
    u64 lanes[2];
    vst1q_u64(lanes, vreinterpretq_u64_u8(s[0]));
    return eng_hash_fold(lanes, 2, p, done, n, seed);
}
#define eng_hash_long eng_hash_long_aes
#else
#define eng_hash_long eng_hash_long_mul
#endif
#else
#define eng_hash_long eng_hash_bytes
#endif

/* ---- render state -------------------------------------------------------- */

/* PS3RECOMP_ENG_DEPTH_CLAMP=0: always clip at the near and far planes, as
 * before SET_ZMIN_MAX_CONTROL was honoured. */
static int eng_depth_clamp_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("PS3RECOMP_ENG_DEPTH_CLAMP");
        on = !(e && *e && atoi(e) == 0);
    }
    return on;
}

/* Aphelion: the engine draws a 4x antialiased pass at 2x2 its pixel size
 * itself (eng_aa_grid), with its scissor, viewport and WPOS scaled to match.
 * Upstream's rsx_dsp_get_surface now reports an antialiased surface's clip in
 * samples already (f752e40f); undone here so the two do not compound. */
static void eng_get_surface(const rsx_dispatch* rsx, rsx_dsp_surface* sf)
{
    rsx_dsp_get_surface(rsx, sf);
    if (sf->aa_sx > 1u) { sf->clip_x /= sf->aa_sx; sf->clip_w /= sf->aa_sx; }
    if (sf->aa_sy > 1u) { sf->clip_y /= sf->aa_sy; sf->clip_h /= sf->aa_sy; }
    sf->aa_sx = sf->aa_sy = 1u;
}

void rsx_draw_engine_decode_render_state(const rsx_dispatch* rsx,
                                         rsx_be_render_state* rs)
{
    memset(rs, 0, sizeof(*rs));
    rs->alpha_test_enable = rsx_dsp_reg(rsx, M_ALPHA_TEST_ENABLE) & 1;
    rs->alpha_func   = rsx_dsp_reg(rsx, M_ALPHA_FUNC);
    /* The RSX takes a compare in either encoding: 0..7 is 0x200..0x207
     * (RPCS3 to_comparison_function accepts both). A Crack in Time draws its
     * teleport and pad-shimmer refraction quads with the test on and func 0,
     * NEVER: the console discards every pixel. Read as "not a compare" (so
     * ALWAYS), each quad landed opaque -- blending is off -- as a hard-edged
     * block of displaced scene. */
    if (rs->alpha_func < 8u) rs->alpha_func |= 0x0200u;
    rs->alpha_ref_raw = rsx_dsp_reg(rsx, M_ALPHA_REF);
    rsx_dsp_surface sf;
    eng_get_surface(rsx, &sf);
    rs->alpha_ref_format = sf.color_format;
    rs->rt_fp16 = sf.color_format == RSX_SURFACE_FMT_F_W16Z16Y16X16;
    rs->blend_enable = rsx_dsp_reg(rsx, M_BLEND_ENABLE) & 1;
    const u32 sfac = rsx_dsp_reg(rsx, M_BLEND_SFACTOR);
    const u32 dfac = rsx_dsp_reg(rsx, M_BLEND_DFACTOR);
    const u32 eq   = rsx_dsp_reg(rsx, M_BLEND_EQUATION);
    rs->sf_rgb = sfac & 0xFFFF; rs->sf_a = sfac >> 16;
    rs->df_rgb = dfac & 0xFFFF; rs->df_a = dfac >> 16;
    rs->eq_rgb = eq & 0xFFFF;   rs->eq_a = eq >> 16;
    rs->depth_test  = rsx_dsp_reg(rsx, M_DEPTH_TEST_ENABLE) & 1;
    rs->depth_write = rsx_dsp_reg(rsx, M_DEPTH_WRITE) & 1;
    rs->depth_func  = rsx_dsp_reg(rsx, M_DEPTH_FUNC);
    rs->cull_enable = rsx_dsp_reg(rsx, 0x183C) & 1;
    rs->cull_face   = rsx_dsp_reg(rsx, 0x1830);
    rs->front_face  = rsx_dsp_reg(rsx, 0x1834);
    /* The RAW register: a game-written 0 is a real "write no colour channel"
     * (a depth-prime pass), and rsx_dispatch_init seeds the nv40 reset value
     * so never-written reads as all-on. */
    rs->color_mask  = rsx_dsp_reg(rsx, M_COLOR_MASK);
    rs->color_mask_mrt = rsx_dsp_reg(rsx, 0x0370) & 0xFFF0u;
    rs->blend_mrt      = rsx_dsp_reg(rsx, 0x036C) & 0xEu;
    rs->stencil_enable    = rsx_dsp_reg(rsx, M_STENCIL_TEST_ENABLE) & 1;
    rs->stencil_two_sided = rsx_dsp_reg(rsx, M_TWO_SIDED_STENCIL) & 1;
    rs->s_func       = rsx_dsp_reg(rsx, M_STENCIL_FUNC);
    rs->s_func_mask  = rsx_dsp_reg(rsx, M_STENCIL_FUNC_MASK) & 0xFF;
    rs->s_write_mask = rsx_dsp_reg(rsx, M_STENCIL_MASK) & 0xFF;
    rs->s_fail       = rsx_dsp_reg(rsx, M_STENCIL_OP_FAIL);
    rs->s_zfail      = rsx_dsp_reg(rsx, M_STENCIL_OP_ZFAIL);
    rs->s_zpass      = rsx_dsp_reg(rsx, M_STENCIL_OP_ZPASS);
    rs->bs_func      = rsx_dsp_reg(rsx, M_BACK_STENCIL_FUNC);
    rs->bs_fail      = rsx_dsp_reg(rsx, M_BACK_STENCIL_OP_FAIL);
    rs->bs_zfail     = rsx_dsp_reg(rsx, M_BACK_STENCIL_OP_ZFAIL);
    rs->bs_zpass     = rsx_dsp_reg(rsx, M_BACK_STENCIL_OP_ZPASS);
    rs->depth_bounds_test = rsx_dsp_reg(rsx, M_DEPTH_BOUNDS_ENABLE) & 1;
    /* SET_ZMIN_MAX_CONTROL (cellGcmSetZMinMaxControl): bits 0-3 clip at the
     * near and far planes, 4-7 clamp the depth, 8-11 clip ignoring W; reset
     * value 1 (rsx_dispatch_init). As RPCS3's Vulkan renderer: clamp when the
     * clamp is on or near/far clipping is off. Shadow-map passes draw their
     * casters this way ("pancaking"): a caster between the light and the
     * cascade's near plane lands on depth 0 instead of being cut away, so
     * clipped, the shadows of tall objects vanish from the near cascade. */
    {
        const u32 z = rsx_dsp_reg(rsx, M_ZMIN_MAX_CONTROL);
        rs->depth_clamp = eng_depth_clamp_on() && ((z & 0xF0u) != 0 || (z & 0x0Fu) == 0);
    }
    rs->poly_offset_fill = rsx_dsp_reg(rsx, 0x0A68) & 1;          /* POLY_OFFSET_FILL_ENABLE */
    { const u32 sfac = rsx_dsp_reg(rsx, 0x0A78), bias = rsx_dsp_reg(rsx, 0x0A7C);
      memcpy(&rs->poly_scale, &sfac, 4); memcpy(&rs->poly_bias, &bias, 4); }
    if (!rs->poly_offset_fill || !(rs->poly_scale == rs->poly_scale) || !(rs->poly_bias == rs->poly_bias))
        rs->poly_scale = rs->poly_bias = 0.0f;
    /* What a disabled stage would use is not state: A Crack in Time leaves
     * junk in the blend factor registers while blending is off (0x40/0xFFFF/
     * 0x4D/0x1F...), and every new junk value made a new pipeline -- 8192 in
     * five minutes of Zolar Forest, the table full and draws dropped, a
     * driver compile (a hitch) per pipeline and memory growing all along.
     * Each field reads as the reset value its disabled stage implies. */
    if (!rs->blend_enable) {
        rs->sf_rgb = rs->sf_a = 0x0001u; rs->df_rgb = rs->df_a = 0x0000u;   /* ONE, ZERO */
        rs->eq_rgb = rs->eq_a = 0x8006u;                                    /* FUNC_ADD */
    }
    if (!rs->alpha_test_enable) rs->alpha_func = 0x0207u;                  /* ALWAYS */
    if (!rs->depth_test) { rs->depth_func = 0x0207u; rs->depth_write = 0; }  /* GL: no test, no write */
    if (!rs->cull_enable) rs->cull_face = 0x0405u;                          /* BACK; front_face stays: two-sided stencil reads it */
    if (!rs->stencil_enable) {
        rs->stencil_two_sided = 0;
        rs->s_func = 0x0207u; rs->s_func_mask = rs->s_write_mask = 0xFFu;
        rs->s_fail = rs->s_zfail = rs->s_zpass = 0x1E00u;                    /* KEEP */
    }
    if (!rs->stencil_two_sided) { rs->bs_func = 0; rs->bs_fail = rs->bs_zfail = rs->bs_zpass = 0; }
}

u64 rsx_draw_engine_hash_render_state(const rsx_be_render_state* rs, u64 hash)
{
#define ENG_HASH_FIELD(name) hash = eng_fnv1a(&rs->name, sizeof(rs->name), hash)
    /* The alpha REFERENCE is deliberately absent: it lives in the fragment
     * constant block, so a title animating a fade must not compile a new
     * pipeline per frame. Enable and compare mode still select a variant.
     * Every field is listed by name so struct padding can never be identity
     *. */
    ENG_HASH_FIELD(alpha_test_enable);
    ENG_HASH_FIELD(alpha_func);
    ENG_HASH_FIELD(blend_enable);
    ENG_HASH_FIELD(sf_rgb);
    ENG_HASH_FIELD(df_rgb);
    ENG_HASH_FIELD(sf_a);
    ENG_HASH_FIELD(df_a);
    ENG_HASH_FIELD(eq_rgb);
    ENG_HASH_FIELD(eq_a);
    ENG_HASH_FIELD(depth_test);
    ENG_HASH_FIELD(depth_write);
    ENG_HASH_FIELD(depth_func);
    ENG_HASH_FIELD(cull_enable);
    ENG_HASH_FIELD(cull_face);
    ENG_HASH_FIELD(front_face);
    ENG_HASH_FIELD(color_mask);
    ENG_HASH_FIELD(color_mask_mrt);
    ENG_HASH_FIELD(blend_mrt);
    ENG_HASH_FIELD(rt_fp16);
    ENG_HASH_FIELD(stencil_enable);
    ENG_HASH_FIELD(stencil_two_sided);
    ENG_HASH_FIELD(s_func);
    ENG_HASH_FIELD(s_func_mask);
    ENG_HASH_FIELD(s_write_mask);
    ENG_HASH_FIELD(s_fail);
    ENG_HASH_FIELD(s_zfail);
    ENG_HASH_FIELD(s_zpass);
    ENG_HASH_FIELD(bs_func);
    ENG_HASH_FIELD(bs_fail);
    ENG_HASH_FIELD(bs_zfail);
    ENG_HASH_FIELD(bs_zpass);
    ENG_HASH_FIELD(depth_bounds_test);
    ENG_HASH_FIELD(depth_clamp);
    ENG_HASH_FIELD(poly_offset_fill);
#undef ENG_HASH_FIELD
    return hash;
}

/* ---- topology expansion -------------------------------------------------- */

/* Every expansion is bounded by the restart cuts, so a strip that the guest
 * broke with the sentinel index gets no connecting triangle across the break.
 * Missing that decode is what upstream's aa7fb63 records as "the exploded
 * spiky mesh that occluded the scene". */
u32 rsx_draw_engine_topology_index_count(u32 primitive, u32 source_refs,
                                         const u32* cuts, u32 cut_count)
{
    const u32 segments = cut_count + 1;
    switch (primitive) {
    case RSX_PRIMITIVE_TRIANGLES:
        return source_refs - source_refs % 3u;
    case RSX_PRIMITIVE_TRIANGLE_STRIP:
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_POLYGON: {
        u32 total = 0;
        for (u32 s = 0; s < segments; s++) {
            u32 begin, count;
            rsx_restart_segment_bounds(cuts, cut_count, source_refs, s,
                                       &begin, &count);
            (void)begin;
            if (count >= 3) total += (count - 2) * 3;
        }
        return total;
    }
    case RSX_PRIMITIVE_QUAD_STRIP: {
        /* Two vertices per quad after the first pair, so a segment of n
         * carries (n - 2) / 2 quads and an odd trailing vertex is dropped. */
        u32 total = 0;
        for (u32 s = 0; s < segments; s++) {
            u32 begin, count;
            rsx_restart_segment_bounds(cuts, cut_count, source_refs, s,
                                       &begin, &count);
            (void)begin;
            if (count >= 4) total += ((count - 2u) / 2u) * 6u;
        }
        return total;
    }
    case RSX_PRIMITIVE_QUADS:
        return (source_refs / 4u) * 6u;
    default:
        return 0;
    }
}

static u32 eng_topology_vertex(const u32* occurrence_to_unique, u32 occurrence)
{
    return occurrence_to_unique ? occurrence_to_unique[occurrence] : occurrence;
}

void rsx_draw_engine_write_topology_indices(u32 primitive, u32 source_refs,
                                            const u32* cuts, u32 cut_count,
                                            const u32* occurrence_to_unique,
                                            u32* indices)
{
    u32 write = 0;
    const u32 segments = cut_count + 1;
    switch (primitive) {
    case RSX_PRIMITIVE_TRIANGLES: {
        const u32 count = source_refs - source_refs % 3u;
        for (u32 o = 0; o < count; o++)
            indices[write++] = eng_topology_vertex(occurrence_to_unique, o);
        break;
    }
    case RSX_PRIMITIVE_TRIANGLE_STRIP:
        for (u32 s = 0; s < segments; s++) {
            u32 begin, count;
            rsx_restart_segment_bounds(cuts, cut_count, source_refs, s,
                                       &begin, &count);
            if (count < 3) continue;
            /* Odd triangles swap their first two vertices, so the whole strip
             * keeps one winding. */
            for (u32 i = 0; i + 2 < count; i++) {
                indices[write++] = eng_topology_vertex(
                    occurrence_to_unique, begin + i + (i & 1u));
                indices[write++] = eng_topology_vertex(
                    occurrence_to_unique, begin + i + 1u - (i & 1u));
                indices[write++] = eng_topology_vertex(
                    occurrence_to_unique, begin + i + 2u);
            }
        }
        break;
    /* A polygon is a convex fan around its own first vertex, which is what
     * both of this tree's other renderers make of one. */
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_POLYGON:
        for (u32 s = 0; s < segments; s++) {
            u32 begin, count;
            rsx_restart_segment_bounds(cuts, cut_count, source_refs, s,
                                       &begin, &count);
            if (count < 3) continue;
            for (u32 i = 1; i + 1 < count; i++) {
                indices[write++] = eng_topology_vertex(occurrence_to_unique, begin);
                indices[write++] = eng_topology_vertex(occurrence_to_unique, begin + i);
                indices[write++] = eng_topology_vertex(occurrence_to_unique, begin + i + 1u);
            }
        }
        break;
    case RSX_PRIMITIVE_QUAD_STRIP:
        for (u32 s = 0; s < segments; s++) {
            u32 begin, count;
            rsx_restart_segment_bounds(cuts, cut_count, source_refs, s,
                                       &begin, &count);
            if (count < 4) continue;
            /* Every quad is split along the diagonal between the two pairs,
             * so each one keeps the strip's winding without alternating the
             * way a triangle strip has to; a cut simply starts the pairing
             * again from the segment's own first vertex. This is the
             * expansion the vtable path's emit_vertices performs. */
            for (u32 q = 0; q + 3 < count; q += 2) {
                indices[write++] = eng_topology_vertex(occurrence_to_unique, begin + q);
                indices[write++] = eng_topology_vertex(occurrence_to_unique, begin + q + 1u);
                indices[write++] = eng_topology_vertex(occurrence_to_unique, begin + q + 2u);
                indices[write++] = eng_topology_vertex(occurrence_to_unique, begin + q + 1u);
                indices[write++] = eng_topology_vertex(occurrence_to_unique, begin + q + 3u);
                indices[write++] = eng_topology_vertex(occurrence_to_unique, begin + q + 2u);
            }
        }
        break;
    case RSX_PRIMITIVE_QUADS:
        for (u32 q = 0; q < source_refs / 4u; q++) {
            const u32 base = q * 4u;
            indices[write++] = eng_topology_vertex(occurrence_to_unique, base);
            indices[write++] = eng_topology_vertex(occurrence_to_unique, base + 1u);
            indices[write++] = eng_topology_vertex(occurrence_to_unique, base + 2u);
            indices[write++] = eng_topology_vertex(occurrence_to_unique, base + 2u);
            indices[write++] = eng_topology_vertex(occurrence_to_unique, base + 3u);
            indices[write++] = eng_topology_vertex(occurrence_to_unique, base);
        }
        break;
    default:
        break;
    }
}

/* Does this primitive become an indexed triangle list, and is the index buffer
 * needed at all? rsx_vertex_topology_plan answers that for the reference
 * engine, whose own expansion stops at quads. Quad strips and polygons are
 * this engine's, so their two cases are decided here rather than in the
 * shared helper, which the vendored rsx_live_draw.c also calls. */
static int eng_topology_rebuild(u32 primitive, int refs_remapped, int* indexed)
{
    if (primitive == RSX_PRIMITIVE_QUAD_STRIP ||
        primitive == RSX_PRIMITIVE_POLYGON) {
        (void)refs_remapped;
        *indexed = 1;
        return 1;
    }
    return rsx_vertex_topology_plan(primitive, refs_remapped, indexed);
}

/* ---- surfaces ------------------------------------------------------------ */

static rsx_be_format eng_surface_format(u32 color_format)
{
    switch (color_format & 0x1Fu) {
    case RSX_SURFACE_FMT_F_W16Z16Y16X16: return RSX_BE_FMT_R16G16B16A16F;
    case 0x0C: return RSX_BE_FMT_R32G32B32A32F;
    case 0x0D: return RSX_BE_FMT_R32F;
    default:   return RSX_BE_FMT_R8G8B8A8;
    }
}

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
    const char* why = NULL;
    u32 pitch = s->pitch ? s->pitch : s->w * 4u;
    if (swz) pitch = s->w * 4u;
    const u32 span = pitch * s->h;
    if (!g.be->readback || s->fmt != RSX_BE_FMT_R8G8B8A8) why = "not RGBA8";
    else if (!(s->rsx_fmt == 4 || s->rsx_fmt == 5 || s->rsx_fmt == 8)) why = "surface format";
    else if (swz && ((s->w & (s->w - 1u)) || (s->h & (s->h - 1u)))) why = "swizzled, not power of two";
    else if (pitch < s->w * 4u || (u64)span > (64u << 20)) why = "pitch";
    u8* dst = why ? NULL : (u8*)eng_guest_ptr(NULL, s->location, s->offset, span);
    if (!why && !dst) why = "unmapped";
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
    u8* px = (u8*)malloc((size_t)s->w * s->h * 4u);
    if (!px) return -1;
    /* A failed readback writes nothing: the buffer is not pixels. */
    if (g.be->readback(g.be->user, s->handle, 0, 0, s->w, s->h, px, s->w * 4u)) { free(px); return -1; }
    u32 l2w = 0, l2h = 0;
    while ((1u << l2w) < s->w) l2w++;
    while ((1u << l2h) < s->h) l2h++;
    rsx_ww_self_begin(dst, span);
    for (u32 y = 0; y < s->h; y++)
        for (u32 x = 0; x < s->w; x++) {
            const u8* q = px + ((size_t)y * s->w + x) * 4u;
            u8* d = swz ? dst + (size_t)rsx_swizzle_offset(x, y, l2w, l2h) * 4u
                        : dst + (size_t)y * pitch + x * 4u;
            d[0] = q[3]; d[1] = q[0]; d[2] = q[1]; d[3] = q[2];   /* RGBA -> A,R,G,B */
        }
    rsx_ww_self_end(dst, span);
    free(px);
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

/* Did the game write guest memory in [p, p+len) since `epoch`? Only the 4 KB
 * pages lying wholly inside count (write-watch is per page): a target that
 * does not start or end on a page shares its first and last page with other
 * data, and the game writing THAT made the target read as overwritten -- its
 * reads decoded memory for a frame (small targets: the moons' landing pads
 * flickered with dark patches, owner v81; log: 128x96 at 0x02C73280 and 16x16
 * ones at 0x02C8xxxx "overwritten by the game"). A span with no whole page
 * cannot be told apart: its GPU contents stand. eng_zdepth_overwritten
 * already did this. */
static int eng_ww_written_inner(const u8* p, u32 len, u32 epoch)
{
    if (!p || !len) return 0;
    const uintptr_t pg = rsx_ww_page_size() - 1u;   /* 4 KB on Windows, 16 KB on Apple arm64 */
    const uintptr_t a = ((uintptr_t)p + pg) & ~pg;
    const uintptr_t e = ((uintptr_t)p + len) & ~pg;
    if (e <= a) return 0;
    return rsx_ww_watched((const void*)a, (unsigned)(e - a)) &&
           rsx_ww_guest_written_since((const void*)a, (unsigned)(e - a), epoch);
}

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
    const u64 c0_ = eng_hf_tsc();
    const u32 handle = g.be->color_target_create(g.be->user, want_fmt,
                                                 want_w, want_h, seed, seed_row);
    if (!handle) return ENG_INVALID;

    eng_surface* s = &g.surfaces[slot];
    if (s->feedback) { g.be->texture_release(g.be->user, s->feedback); s->feedback = 0; }
    if (s->handle) g.be->color_target_release(g.be->user, s->handle);
    s_hf.create_cyc += eng_hf_tsc() - c0_;
    s->location = location; s->offset = offset;
    s->w = want_w; s->h = want_h; s->fmt = want_fmt; s->aa_grid = aa_grid;
    s->handle = handle;
    s->color_serial = 0;
    s->guest_dirty = 0;
    s->color_written = 0;
    s->last_write = 0;
    s->ww_epoch = 0; s->ww_check_frame = 0; s->ww_stale = 0;   /* a new target: no verdict of the old one */
    s->copy_h = 0;
    s->synced_serial = 0;
    s->own_snap = 0; s->own_snap_of = 0; s->own_snap_at = 0;
    s->last_use = ++g.surf_serial;
    s->draws_since_present = 0;
    if (slot == g.n_surfaces) g.n_surfaces++;
    s_hf.surfs++;
    g.addr_dirty = 1;
    g.bind_epoch++;
    /* RSX_ENG_SURF_LOG=<frame>: every new target from that frame on (400 at most). */
    { static u32 logs = 0; static long from = -2;
      if (from == -2) { const char* e = getenv("RSX_ENG_SURF_LOG"); from = e ? (atol(e) > 0 ? atol(e) : 4000) : -1; }
      if (logs++ < 16 || (from >= 0 && g.frames > (u32)from && logs < 400))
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

static u32 eng_current_target_set(u32 slots[RSX_BE_MAX_COLOR_TARGETS])
{
    rsx_dsp_surface sf;
    eng_get_surface(&g.rsx, &sf);
    const u32 aa_grid = eng_aa_grid();
    sf.clip_w *= ENG_AA_X(aa_grid); sf.clip_h *= ENG_AA_Y(aa_grid);
    /* SET_SURFACE_COLOR_TARGET 2 selects B alone; every other value starts at
     * A, and the MRT selectors add B, C and D on top of it. */
    const u32 sel = (sf.color_target == CELL_GCM_SURFACE_TARGET_1) ? 1u : 0u;
    const rsx_be_format fmt = eng_surface_format(sf.color_format);
    const u32 first = eng_surface_get(sf.color_location[sel], sf.color_offset[sel],
                                      sf.clip_w, sf.clip_h, fmt, sf.color_pitch[sel], aa_grid);
    if (first == ENG_INVALID) return 0;
    g.surfaces[first].pitch = sf.color_pitch[sel];
    g.surfaces[first].rsx_fmt = sf.color_format & 0x1Fu;
    g.surfaces[first].copy_h = 0;                 /* drawn into: every row is the GPU's */
    g.surfaces[first].raster = sf.raster_type;
    slots[0] = first;
    u32 n = 1;

    static const u32 mrt_from[3] = {
        CELL_GCM_SURFACE_TARGET_MRT1, CELL_GCM_SURFACE_TARGET_MRT2,
        CELL_GCM_SURFACE_TARGET_MRT3
    };
    for (u32 i = 0; i < 3; i++) {
        if (sf.color_target < mrt_from[i]) break;
        /* At A's size, which may be larger than the clip (see above): the
         * framebuffer takes A's extent, and every attachment must cover it. */
        const u32 slot = eng_surface_get(sf.color_location[i + 1],
                                         sf.color_offset[i + 1],
                                         g.surfaces[first].w, g.surfaces[first].h, fmt,
                                         sf.color_pitch[i + 1], aa_grid);
        if (slot == ENG_INVALID) break;
        g.surfaces[slot].pitch = sf.color_pitch[i + 1];
        /* A set naming one buffer twice would attach the same target twice,
         * which no host API allows. */
        int seen = 0;
        for (u32 k = 0; k < n; k++) if (slots[k] == slot) seen = 1;
        if (seen) break;
        slots[n++] = slot;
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

/* The surface holding guest bytes [offset, offset + pitch * h), with the byte
 * position of `offset` inside its row (*xb) and its row (*y). Only a surface
 * laid out with the transfer's own pitch qualifies: another pitch puts the
 * rows elsewhere. The CLOSEST base at or below the address wins: surfaces'
 * guest ranges overlap, and an FP16 target right after an RGBA8 one must not
 * resolve into the RGBA8 one's rows (rsx_live_draw.c's resolve takes the same
 * rule, and its comment records copying out of a stale surface at 0x0 before
 * it did). */
static u32 eng_surface_at(u32 location, u32 offset, u32 pitch, u32* xb, u32* y)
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
        *xb = d % pitch;
        *y = d / pitch;
    }
    return best;
}

static u8* s_coherence_rows;
static u32 s_coherence_cap;

/* RSX_ENGINE_COHERENCE_LOG=<n>: log the first n transfers the engine syncs,
 * with how many non-zero pixels moved -- the question when a composite comes
 * out black is whether the GPU surface had anything in it. */
static int eng_coherence_log(void)
{
    static int left = -1;
    if (left < 0) { const char* e = getenv("RSX_ENGINE_COHERENCE_LOG"); left = e ? atoi(e) : 0; }
    return left > 0 ? left-- : 0;
}

/* Pixels of `bpp` bytes whose colour (the first three quarters: R,G,B) is
 * not all zero. */
static u32 eng_nonzero_pixels(const u8* rows, u32 n, u32 bpp)
{
    u32 k = 0;
    for (u32 i = 0; i < n; i++, rows += bpp) {
        u8 any = 0;
        for (u32 b = 0; b < bpp * 3u / 4u; b++) any |= rows[b];
        k += any != 0;
    }
    return k;
}

static u8* eng_coherence_buffer(u32 bytes)
{
    if (s_coherence_cap < bytes) {
        u8* n = (u8*)realloc(s_coherence_rows, bytes);
        if (!n) return NULL;
        s_coherence_rows = n;
        s_coherence_cap = bytes;
    }
    return s_coherence_rows;
}

/* One row of 32-bit pixels between the backend's R,G,B,A and the guest's
 * A8R8G8B8 bytes (or straight through with TEX_RGBA). Copied a byte at a
 * time, with the TEX_RGBA test inside the loop, these two conversions were
 * about a quarter of the FIFO thread's time while Twisted Metal booted; at
 * the -O2 the runtime builds with, GCC vectorises neither form. Each pixel is
 * one 32-bit rotate instead: bytes s0..s3 load as s0 | s1<<8 | s2<<16 | s3<<24
 * on a little-endian host (ps3emu/endian.h), so rotating left by 8 gives
 * s3,s0,s1,s2 (to the guest) and right by 8 gives s1,s2,s3,s0 (from it). */
static void eng_row_convert(u8* dst, const u8* src, u32 w, int rgba, int to_guest)
{
    if (rgba) { memcpy(dst, src, (size_t)w * 4u); return; }
    for (u32 c = 0; c < w; c++) {
        u32 v;
        memcpy(&v, src + (size_t)c * 4u, 4);
        v = to_guest ? (v << 8) | (v >> 24) : (v >> 8) | (v << 24);
        memcpy(dst + (size_t)c * 4u, &v, 4);
    }
}

void rsx_draw_engine_guest_read(u32 location, u32 offset, u32 pitch, u32 w, u32 h)
{
    if (!g.ready || !g.be->readback || !pitch || !w || !h) return;
    u32 xb = 0, y = 0;
    const u32 slot = eng_surface_at(location, offset, pitch, &xb, &y);
    if (slot == ENG_INVALID) {
        if (eng_coherence_log())
            fprintf(stderr, "[rsx engine] guest_read %u:0x%08X %ux%u: no surface\n",
                    location, offset, w, h);
        return;
    }
    const eng_surface* s = &g.surfaces[slot];
    const u32 bpp = eng_transfer_bpp(s->fmt);
    /* The transfer counts 32-bit pixels, so w * 4 bytes per row; an FP16
     * surface pixel is two of them. Read back every surface pixel those bytes
     * touch, then store exactly the bytes. */
    u32 bytes = w * 4u;
    if (xb + bytes > s->w * bpp) bytes = s->w * bpp - xb;
    if (y + h > s->h) h = s->h - y;
    const u32 x = xb / bpp, skip = xb % bpp;
    const u32 n = (skip + bytes + bpp - 1u) / bpp;
    u8* rows = eng_coherence_buffer(n * bpp * h);
    if (!rows) return;
    g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_GUEST_REFERENCE);
    g.be->readback(g.be->user, s->handle, x, y, n, h, rows, n * bpp);
    if (eng_coherence_log())
        fprintf(stderr, "[rsx engine] guest_read %u:0x%08X %ux%u <- surface 0x%08X (%u bpp) at %u,%u:"
                        " %u non-zero pixels\n", location, offset, w, h, s->offset, bpp, x, y,
                eng_nonzero_pixels(rows, n * h, bpp));
    const int rgba = rsx_texture_argb_is_rgba();
    for (u32 r = 0; r < h; r++) {
        u8* dst = (u8*)eng_guest_ptr(NULL, location, offset + r * pitch, bytes);
        if (!dst) return;
        u8* src = rows + (size_t)r * n * bpp;
        if (bpp == 8u) {
            /* R,G,B,A halves, each stored big-endian: the layout
             * rsx_texture_decode reads W16_Z16_Y16_X16_FLOAT from. */
            for (u32 c = 0; c < n * 4u; c++) {
                const u8 t = src[2 * c]; src[2 * c] = src[2 * c + 1]; src[2 * c + 1] = t;
            }
        } else if (!rgba) {
            eng_row_convert(src, src, n, 0, 1);   /* in place: one pixel per load/store */
        }
        if (rsx_tiling_active()) rsx_tiled_write(&s_eng_mem, location, offset + r * pitch, src + skip, bytes);
        else                     memcpy(dst, src + skip, bytes);
    }
}

void rsx_draw_engine_guest_wrote(u32 location, u32 offset, u32 pitch, u32 w, u32 h)
{
    if (!g.ready || !g.be->color_target_write || !pitch || !w || !h) return;
    u32 x = 0, y = 0;
    const u32 slot = eng_surface_at(location, offset, pitch, &x, &y);
    /* color_target_write takes R,G,B,A bytes: an A8R8G8B8 surface only. */
    if (slot == ENG_INVALID || g.surfaces[slot].fmt != RSX_BE_FMT_R8G8B8A8) {
        if (eng_coherence_log())
            fprintf(stderr, "[rsx engine] guest_wrote %u:0x%08X %ux%u: no A8R8G8B8 surface\n",
                    location, offset, w, h);
        return;
    }
    x /= 4u;
    const eng_surface* s = &g.surfaces[slot];
    if (x + w > s->w) w = s->w - x;
    if (y + h > s->h) h = s->h - y;
    u8* rows = eng_coherence_buffer(w * 4u * h);
    if (!rows) return;
    const int rgba = rsx_texture_argb_is_rgba();
    for (u32 r = 0; r < h; r++) {
        const u8* src = eng_guest_linear(location, offset + r * pitch, w * 4u);
        if (!src) return;
        eng_row_convert(rows + (size_t)r * w * 4u, src, w, rgba, 0);
    }
    if (eng_coherence_log())
        fprintf(stderr, "[rsx engine] guest_wrote %u:0x%08X %ux%u -> surface 0x%08X at %u,%u:"
                        " %u non-zero pixels\n", location, offset, w, h, s->offset, x, y,
                eng_nonzero_pixels(rows, w * h, 4u));
    g.be->color_target_write(g.be->user, s->handle, x, y, w, h, rows, w * 4u);
}

static u32 eng_current_surface(void)
{
    u32 slots[RSX_BE_MAX_COLOR_TARGETS];
    return eng_current_target_set(slots) ? slots[0] : ENG_INVALID;
}

/* ---- per-zeta depth ------------------------------------------------------ */

/* One depth target per guest zeta address. Sharing a single resource across a
 * title's shadow, scene and post passes cross-contaminates later depth tests;
 * upstream's ef3271b records that as "the black player-character mass". */
static void eng_zdepth_extend(eng_zdepth* z, u32 rt_w, u32 rt_h)
{
    if (!rt_w) rt_w = g.width;
    if (!rt_h) rt_h = g.height;
    if (rt_w > z->ext_w) z->ext_w = rt_w < z->w ? rt_w : z->w;
    if (rt_h > z->ext_h) z->ext_h = rt_h < z->h ? rt_h : z->h;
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

    const u64 c0_ = eng_hf_tsc();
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
    if (z->conv) g.be->texture_release(g.be->user, z->conv);
    if (z->dbz_copy && g.be->texture_release) g.be->texture_release(g.be->user, z->dbz_copy);
    z->dbz_copy = 0; z->dbz_w = z->dbz_h = 0; z->dbz_serial = 0;
    z->conv = 0;
    s_hf.create_cyc += eng_hf_tsc() - c0_; s_hf.zcreates++;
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
    z->guest_dirty = 0;
    z->ext_w = z->ext_h = 0;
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
static u64 s_snap_builds, s_ascolor_builds, s_memo_hits;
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
    s_snap_builds++; s_hf.snaps++;
    const u64 c0_ = eng_hf_tsc();
    const u32 tex = (tex_w && tex_h)
        ? g.be->depth_snapshot_sized(g.be->user, z->handle, uw, uh, tex_w, tex_h)
        : g.be->depth_snapshot(g.be->user, z->handle, whole ? z->w : uw, whole ? z->h : uh);
    s_hf.snap_cyc += eng_hf_tsc() - c0_;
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
static u32 eng_zdepth_snapshot(u32 slot)
{
    return eng_zdepth_snapshot_ex(slot, 0, 0, 0);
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
    s_ascolor_builds++; s_hf.snaps++;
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
    /* RSX_ENG_D2C_CHECK=<n>: the first n of these passes read back and
     * compared with the snapshot they were made from (both at the guest's
     * size): how many pixels hold their depth's 24 bits. */
    { static long chk = -1;
      if (chk < 0) { const char* e = getenv("RSX_ENG_D2C_CHECK"); chk = e ? atol(e) : 0; }
      if (chk > 0 && g.be->readback) {
          chk--;
          u8* c = (u8*)malloc((size_t)cw * ch * 4u); float* d = (float*)malloc((size_t)cw * ch * 4u);
          if (c && d && !g.be->readback(g.be->user, z->as_color, 0, 0, cw, ch, c, cw * 4u) &&
              !g.be->readback(g.be->user, snap, 0, 0, cw, ch, d, cw * 4u)) {
              u64 ok = 0, n = (u64)cw * ch;
              for (u64 i = 0; i < n; i++) {
                  const double v = (d[i] < 0 ? 0 : d[i] > 1 ? 1 : d[i]) * 16777215.0 + 0.5;
                  const u32 want = v >= 16777215.0 ? 16777215u : (u32)v;
                  const u32 got = ((u32)c[i * 4 + 3] << 16) | ((u32)c[i * 4 + 0] << 8) | c[i * 4 + 1];
                  if ((got > want ? got - want : want - got) <= 1u) ok++;
              }
              fprintf(stderr, "[rsx engine] depth-as-colour check 0x%08X %ux%u (depth x%.2f): %llu of %llu pixels hold their depth%c",
                      z->offset, cw, ch, (double)rsx_depth_target_scale(z->w, z->h),
                      (unsigned long long)ok, (unsigned long long)n, 10);
          }
          free(c); free(d);
      } }
    return z->as_color;
}

/* PS3RECOMP_ENG_DEPTH_VIA_GUEST=1 (read at engine init): a depth target read
 * as A8R8G8B8 or DEPTH16 goes through guest memory even when the backend can
 * convert it itself (eng_zdepth_as_color). */
static int s_depth_via_guest;

/* A Z24S8 depth target read as a linear A8R8G8B8 texture of its own pitch:
 * a deferred renderer rebuilding depth from the bytes. Storing it into guest
 * memory for that (eng_zdepth_to_guest) waits for the GPU, converts on the CPU
 * and decodes and uploads the texture again, every time the depth changed:
 * at several reads a frame that is most of the FIFO thread. The backend
 * converts it on the GPU instead, in command order, into the texels the
 * decode would give, and the unit samples a view of that with its own
 * crossbar. Guest memory is left as it was (guest_dirty stays set for any
 * other reader). That holds for the zeta still bound too: a title may read
 * its depth with depth writes off and the zeta left in place, and the
 * conversion, in command order, takes the depth as the draws so far left it,
 * which is what the store reads back.
 * A Z16 depth target read as a linear DEPTH16 texture of its own pitch, a
 * shadow map, takes the same way: without it every read of a freshly
 * rendered shadow map is a wait for the GPU plus a decode and an upload of
 * up to 2 MB. Returns the view, or 0 for the store through guest memory. */
static u32 eng_zdepth_as_color_conv(u32 slot, const rsx_dsp_texture* t)   /* upstream; RACiT binds eng_zdepth_as_color */
{
    eng_zdepth* z = &g.zdepths[slot];
    const u32 base_fmt = t->format & RSX_TEX_FMT_BASE_MASK & ~(u32)RSX_TEX_FMT_UNNORM;
    const int z16 = z->zfmt == 1u;      /* SURFACE_FORMAT Z16 */
    const int bytes = base_fmt == RSX_TEX_FMT_A8R8G8B8 && !z16 && !rsx_texture_argb_is_rgba();
    const int d16 = base_fmt == RSX_TEX_FMT_DEPTH16 && z16;
    if (s_depth_via_guest || !g.be->depth_as_color || !g.be->surface_view ||
        !z->handle || !(bytes || d16) || !(t->format & RSX_TEX_FMT_LINEAR) ||
        t->cubemap || t->dimension == 3 || t->mipmaps > 1)
        return 0;
    const u32 used_w = z->used_w < z->w ? z->used_w : z->w;
    const u32 used_h = z->used_h < z->h ? z->used_h : z->h;
    if (!t->width || !t->height || t->width > used_w || t->height > used_h ||
        t->pitch != z->pitch)
        return 0;
    if (!z->conv || z->conv_serial != z->depth_serial || z->conv_fmt != base_fmt ||
        z->conv_w != t->width || z->conv_h != t->height) {
        const u32 tex = g.be->depth_as_color(g.be->user, z->handle, t->width, t->height,
                                             base_fmt);
        if (!tex) return 0;
        if (z->conv) g.be->texture_release(g.be->user, z->conv);
        z->conv = tex;
        z->conv_w = t->width; z->conv_h = t->height; z->conv_fmt = base_fmt;
        z->conv_serial = z->depth_serial;
    }
    return g.be->surface_view(g.be->user, z->conv, t->remap & 0xFFFFu, t->format);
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

/* How many guest bytes a texture occupies: the whole mip chain, times six for
 * a cube map. That is what the content hash has to cover, or a title
 * animating one face or one lower level keeps its stale upload. */
static u32 eng_texture_span(u32 fmt, u32 w, u32 h, u32 levels, u32 pitch, int cube)
{
    if (cube) return rsx_texture_cube_face_stride(fmt, w, h, levels, pitch) * 6u;
    rsx_tex_level lv[RSX_MAX_TEXTURE_LEVELS];
    const u32 n = rsx_texture_mip_chain(fmt, w, h, levels, pitch, lv);
    if (!n) return 0;
    return lv[n - 1].offset + lv[n - 1].tl.face_bytes;
}

/* A 3D texture: each level is `depth` slices (halving with the level), one
 * face_bytes each -- consecutive for a linear image, one Morton block for a
 * swizzled one. */
static u32 eng_texture_span_3d(u32 fmt, u32 w, u32 h, u32 depth, u32 levels, u32 pitch)
{
    rsx_tex_level lv[RSX_MAX_TEXTURE_LEVELS];
    const u32 n = rsx_texture_mip_chain(fmt, w, h, levels, pitch, lv);
    if (!n) return 0;
    u32 total = 0, d = depth ? depth : 1u;
    for (u32 m = 0; m < n; m++) { total += lv[m].tl.face_bytes * d; if (d > 1) d >>= 1; }
    return total;
}

/* Slice z of a swizzled 3D level, de-interleaved into row-major rows of
 * w * bpp bytes, so the 2D decode can convert it as a linear image. */
static void eng_deswizzle_3d_slice(u8* dst, const u8* src, u32 w, u32 h, u32 d, u32 z, u32 bpp)
{
    u32 lw = 0, lh = 0, ld = 0;
    while ((1u << lw) < w) lw++;
    while ((1u << lh) < h) lh++;
    while ((1u << ld) < d) ld++;
    for (u32 y = 0; y < h; y++)
        for (u32 x = 0; x < w; x++)
            memcpy(dst + ((size_t)y * w + x) * bpp,
                   src + (size_t)rsx_swizzle_offset_3d(x, y, z, lw, lh, ld) * bpp, bpp);
}

/* Slice z of a block-compressed 3D level in NVIDIA's VTC layout
 * (https://registry.khronos.org/OpenGL/extensions/NV/NV_texture_compression_vtc.txt),
 * into dst in plain S3TC order. Slices go in groups of four, and each 4x4x4
 * block is four consecutive 4x4 blocks, one per layer; the d % 4 slices left
 * over form a last group of 4x4x1, 4x4x2 or 4x4x3 blocks. So block i of slice
 * z is at (4 * floor(z / 4) * blocks + i * n + z % 4) * block_bytes, n the
 * layer count of z's group. For full groups that is the spec's blockIndex; for
 * the last group the spec's formula stores the slices one after another, which
 * contradicts its prose for d % 4 >= 2, and the prose is followed. `blocks` is
 * the blocks in one slice. Only a volume whose width and height are powers of
 * two is stored this way; any other is slice after slice. */
static void eng_unvtc_3d_slice(u8* dst, const u8* src, u32 blocks, u32 d, u32 z, u32 block_bytes)
{
    const u32 group = z & ~3u;
    const u32 n = group + 4 <= d ? 4 : d - group;
    const u8* base = src + (size_t)group * blocks * block_bytes;
    for (u32 i = 0; i < blocks; i++)
        memcpy(dst + (size_t)i * block_bytes,
               base + ((size_t)i * n + (z & 3)) * block_bytes, block_bytes);
}

/* One hash per cached texture per presented frame. Word-at-a-time FNV over
 * the whole span is deliberately cheap: this is a mutation detector, not a
 * content id. */
/* RSX_ENG_STATS: what the texture cache costs (hash vs upload). */
static u64 s_tex_slot_cyc, s_tex_ww_skips, s_geom_ww_skips;
static u64 s_tex_hash_cyc, s_tex_hash_bytes, s_tex_hashes, s_tex_up_cyc, s_tex_ups, s_tex_lookups, s_tex_probe;
static u64 eng_texture_content_hash(u32 location, u32 offset, u32 span,
                                    int* readable)
{
    /* in tiled main memory, every byte the texture's texels are stored in */
    if (rsx_tiling_active()) rsx_tiling_footprint(location, offset, span, &offset, &span);
    const u8* src = span ? eng_guest_ptr(NULL, location, offset, span) : NULL;
    if (!src) { *readable = 0; return 0; }
    const u64 t0 = eng_rdtsc();
    const u64 hash = span >= 256 ? eng_hash_long(src, span, 0x746578ull) : eng_hash_bytes(src, span, 0x746578ull);
    s_tex_hash_cyc += eng_rdtsc() - t0;
    s_tex_hash_bytes += span; s_tex_hashes++;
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
/* Rust: perihelion-runtime rsx::index::scan (rsx::ffi), eng_vb_scan's index read. */
extern u32 rsx_index_scan(const u8* src, u32 count, u32 esz, u32 base, int restart_en,
                          u32 restart_val, u32* out, u32* lo, u32* hi);
/* Rust: perihelion-runtime rsx::index::BoundsMemo (rsx::ffi), eng_vb_span16's index read. */
extern int rsx_index_bounds16_kept(const u8* src, u32 count, int restart_en, u32 restart_val, u32* lo, u32* hi);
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
        const u32 span = eng_texture_span_3d(fmt, w, h, depth, levels, pitch);
        const u8* src = eng_guest_linear(location, offset, span);
        if (!src) return 0;
        const u32 handle = g.be->texture_create_3d(g.be->user, eng_texfmt(lv[0].tl.fmt),
                                                   w, h, depth, nlv, remap, fmt);
        if (!handle) return 0;
        const u8* level_src = src;
        u32 d = depth;
        for (u32 m = 0; m < nlv; m++) {
            const rsx_tex_layout* tl = &lv[m].tl;
            const int vtc = tl->compressed && !(lv[m].w & (lv[m].w - 1u)) &&
                            !(lv[m].h & (lv[m].h - 1u));
            const u32 lin_bytes = tl->swizzled ? tl->row_bytes * tl->rows : 0u;
            if (!eng_staging_reserve(tl->dst_row_bytes * tl->rows + lin_bytes)) {
                g.be->texture_release(g.be->user, handle);
                return 0;
            }
            for (u32 z = 0; z < d; z++) {
                if (vtc) {
                    /* Block rows go up as they are (rsx_texture_decode only copies them). */
                    eng_unvtc_3d_slice(g.tex_staging, level_src, tl->face_bytes / tl->block_bytes, d, z,
                                       tl->block_bytes);
                } else if (tl->swizzled) {
                    u8* lin = g.tex_staging + tl->dst_row_bytes * tl->rows;
                    eng_deswizzle_3d_slice(lin, level_src, lv[m].w, lv[m].h, d, z, tl->bytes_per_texel);
                    rsx_tex_layout ltl = *tl; ltl.swizzled = 0;
                    rsx_texture_decode(g.tex_staging, tl->dst_row_bytes, lin, lv[m].w, lv[m].h,
                                       &ltl, rsx_texture_argb_is_rgba());
                } else {
                    rsx_texture_decode(g.tex_staging, tl->dst_row_bytes,
                                       level_src + (size_t)z * tl->face_bytes, lv[m].w, lv[m].h,
                                       tl, rsx_texture_argb_is_rgba());
                }
                g.be->texture_upload_3d(g.be->user, handle, z, m, lv[m].w, lv[m].h,
                                        g.tex_staging, tl->dst_row_bytes);
            }
            level_src += (size_t)tl->face_bytes * d;
            if (d > 1) d >>= 1;
        }
        return handle;
    }
    const u32 faces = cube ? 6u : 1u;
    const u32 face_stride = cube
        ? rsx_texture_cube_face_stride(fmt, w, h, levels, pitch) : 0u;
    const u32 span = eng_texture_span(fmt, w, h, levels, pitch, cube);
    const u8* src = eng_guest_linear(location, offset, span);
    if (!src) return 0;
    g_eng_tex_uploads++; g_eng_tex_upload_bytes += span;
    /* ENG_TEXDBG_OFF=<hex>: the first 64 bytes of every upload from that offset. */
    { static long s_off = -2; static int n = 0;
      if (s_off == -2) { const char* e = getenv("ENG_TEXDBG_OFF"); s_off = e ? (long)strtoul(e, 0, 16) : -1; }
      if (s_off >= 0 && offset == (u32)s_off && n < 24) { n++;
          fprintf(stderr, "[eng-tex] upload loc %u off 0x%08X fmt 0x%02X %ux%u:", location, offset, fmt, w, h);
          for (u32 i = 0; i < 64 && i < span; i++) fprintf(stderr, "%s%02X", (i & 3) ? "" : " ", src[i]);
          fprintf(stderr, "\n"); } }
    { static int dbg = -1; if (dbg < 0) dbg = getenv("ENG_TEXDBG") ? 1 : 0;
      static int n = 0;
      if (dbg && n < 40 && w >= 640) { n++;
          u32 p = pitch ? pitch : w;
          fprintf(stderr, "[eng-tex] loc %u off 0x%08X fmt 0x%02X %ux%u pitch %u span %u nlv %u rows:",
                  location, offset, fmt, w, h, pitch, span, nlv);
          for (u32 y = 0; y < h; y += h / 8 ? h / 8 : 1) {
              u32 sum = 0; for (u32 x = 0; x < w && x < p; x++) sum += src[(size_t)y * p + x];
              fprintf(stderr, " %u:%u", y, sum / (w < p ? w : p));
          }
          fprintf(stderr, " | tl rows %u row_bytes %u face_bytes %u\n", lv[0].tl.rows, lv[0].tl.dst_row_bytes, lv[0].tl.face_bytes);
      } }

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
            rsx_texture_decode(g.tex_staging, tl->dst_row_bytes,
                               face + lv[m].offset, lv[m].w, lv[m].h, tl,
                               rsx_texture_argb_is_rgba());
            if (signed_store) {
                u8* b = (u8*)g.tex_staging;
                const size_t n = (size_t)tl->dst_row_bytes * tl->rows;
                for (size_t i = 0; i < n; i++) b[i] ^= 0x80u;
            }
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
static u64 s_tex_evicts;
static u32 eng_tex_index_hash(const u32 id[8])
{
    return (u32)eng_hash_bytes(id, 32, 0x7469ull) & (ENG_TEX_INDEX - 1u);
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
    const u32 h = (u32)eng_hash_bytes(id, 32, 0x676F6E65ull);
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

/* RSX_ENG_VERIFY=<bits>: check the caches' shortcuts against ground truth
 * and log every disagreement. 1 textures the write watch called unchanged,
 * 2 cached geometry the write watch called unchanged, 4 vertex blocks (each
 * reuse against a fresh conversion), 8 texture units a program samples that
 * end up with nothing bound. A mismatch is also repaired (converted again). */
static int eng_verify(int bit)
{
    static int v = -1;
    if (v < 0) { const char* e = getenv("RSX_ENG_VERIFY"); v = e ? (int)strtol(e, 0, 0) : 0; }
    return (v & bit) != 0;
}
static int eng_verify_say(const char* what)   /* rate limit: first 40 of each kind, then every 500th */
{
    static unsigned long long n[4];
    const int k = what[0] == 't' ? 0 : what[0] == 'g' ? 1 : what[0] == 'v' ? 2 : 3;
    const unsigned long long c = ++n[k];
    return c <= 40 || c % 500 == 0;
}

/* The texture cache's retry and spot-check pacing, and the budget scans' last frames:
 * file statics so a GPU capture's engine reset puts them back (rsx_draw_engine_capture_reset). */
static u32 s_retry_frame, s_retries, s_spot, s_spot_frame, s_spot_n, s_rt_scan, s_z_scan;

static u32 eng_texture_slot_core(u32 location, u32 offset, u32 fmt, u32 w, u32 h,
                                 u32 levels, u32 pitch, int cube, u32 remap, u32 depth, int stacked)
{
    /* RACiT: a volume only where the backend takes one (upstream's
     * texture_create_3d); otherwise depth 1 and the stacked-slices path
     * (eng_tex3d_ok) as before. The cache identity does not hold `depth`. */
    if (!depth || !(g.be->texture_create_3d && g.be->texture_upload_3d)) depth = 1;
#define ENG_TEX_SPAN() (depth > 1 ? eng_texture_span_3d(fmt, w, h, depth, levels, pitch) \
                                  : eng_texture_span(fmt, w, h, levels, pitch, cube))
    if (!rsx_tex_size_ok(w, h, stacked)) return 0;   /* `stacked`: h is a 3D texture's slices (eng_tex3d_ok) */

    s_tex_lookups++;
    /* Identity is the first eight fields of eng_texture, in order. A linear
     * walk of the table here was ~280 compares per lookup, six lookups a draw:
     * most of the texture stage. */
    const u32 id[8] = { location, offset, fmt, w, h, pitch, remap, (u32)(cube != 0) };
    for (u32 hi = eng_tex_index_hash(id);; hi = (hi + 1u) & (ENG_TEX_INDEX - 1u)) {
        const u32 slot = g.tex_index[hi];
        if (!slot) break;
        eng_texture* e = &g.textures[slot - 1u];
        s_tex_probe++;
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
                    if (eng_verify(1) || spot) {
                        int rd = 0;
                        const u64 h2 = eng_texture_content_hash(location, offset, span, &rd);
                        if (rd && h2 != e->content_hash) {
                            stale = 1;
                            if (eng_verify_say("tex"))
                                fprintf(stderr, "[verify] texture %u:0x%08X %ux%u fmt 0x%02X span %u changed with no write seen (frame %u, epoch %u)%c",
                                        location, offset, w, h, fmt, span, g.frames, e->ww_epoch, 10);
                        }
                    }
                    if (!stale) {
                        e->last_hash_frame = g.frames;
                        s_tex_ww_skips++;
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
                 * texture, after a store the engine made into it (eng_textures_touch) or
                 * when its mip count changed. A small write between the sampled blocks of
                 * a large texture shows within ENG_TEXHASH_FULL_EVERY frames. */
                const u64 sparse = eng_texture_sparse_hash(location, offset, span, &readable);
                if (readable && (sparse != e->sparse_hash || e->rewritten || e->levels != levels ||
                                 eng_texture_full_rehash(span, e->last_full_frame))) {
                    hash = eng_texture_content_hash(location, offset, span, &readable);
                    e->last_full_frame = g.frames;
                    e->rewritten = 0;
                }
                if (readable) e->sparse_hash = sparse;
            }
            e->last_hash_frame = g.frames;
            if (readable) e->ww_epoch = ww_now;
            if (readable && hash != e->content_hash) {
                const u64 t0 = eng_hf_tsc();
                const u32 into = (depth <= 1 && e->levels == levels) ? e->handle : 0u;
                const u32 fresh = eng_texture_upload(location, offset, fmt, w, h,
                                                     levels, pitch, cube, remap, depth, into);
                { const u64 dc_ = eng_hf_tsc() - t0; s_tex_up_cyc += dc_; s_hf.tex_cyc += dc_; } s_tex_ups++; s_hf.tex_ups++;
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
        s_tex_evicts++;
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
    { const u64 t0 = eng_hf_tsc();
      e.handle = eng_texture_upload(location, offset, fmt, w, h, levels, pitch,
                                    cube, remap, depth, 0);
      e.levels = levels;
      e.span = span;
      { const u64 dc_ = eng_hf_tsc() - t0; s_tex_up_cyc += dc_; s_hf.tex_cyc += dc_; } s_tex_ups++; s_hf.tex_ups++; }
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

/* ---- surfaces read through guest memory --------------------------------- */

/* A texture may name a surface's bytes in a format the surface was not
 * rendered in: a deferred renderer reads its D24S8 depth buffer as A8R8G8B8
 * to rebuild positions, samples its Z16 shadow map as DEPTH16, and reads back
 * as X32_FLOAT a float it packed into an RGBA8 target. On RSX that is only
 * memory. Here the surface is stored into guest memory in its own layout --
 * the bytes RSX would have left there -- and the texture is then decoded from
 * guest memory like any other, so every format the decoder knows reads them
 * the way RSX would. A surface is stored at most once per write to it. */

/* Re-hash, on their next use rather than next frame, the cached textures that
 * start inside [offset, offset + bytes): their bytes changed within this one. */
static void eng_textures_touch(u32 location, u32 offset, u32 bytes)
{
    for (u32 i = 0; i < g.n_textures; i++) {
        eng_texture* e = &g.textures[i];
        if (e->location == location && e->offset >= offset && e->offset - offset < bytes) {
            e->last_hash_frame = g.frames - 1u;
            e->last_full_frame = g.frames - ENG_TEXHASH_FULL_EVERY;   /* hash it all */
            e->rewritten = 1;
        }
    }
}

/* Formats that read an RGBA8 surface's 32-bit pixels as something else: the
 * host image cannot be sampled as them, the guest bytes can. */
static int eng_format_reinterprets_rgba8(u32 base_fmt)
{
    switch (base_fmt) {
    case RSX_TEX_FMT_DEPTH24_D8:
    case 0x91u:     /* DEPTH24_D8_FLOAT */
    case 0x92u:     /* DEPTH16          */
    case 0x93u:     /* DEPTH16_FLOAT    */
    case 0x95u:     /* Y16_X16          */
    case 0x9Cu:     /* X32_FLOAT        */
    case 0x9Fu:     /* Y16_X16_FLOAT    */
        return 1;
    default:
        return 0;
    }
}

/* Store a colour surface into guest memory, A,R,G,B per pixel at its own
 * pitch. Returns 0 when it cannot, and the caller samples as before. */
static int eng_surface_to_guest(u32 slot)
{
    eng_surface* s = &g.surfaces[slot];
    if (!s->guest_dirty) return 1;
    if (s->fmt != RSX_BE_FMT_R8G8B8A8 || s->pitch < s->w * 4u || !g.be->readback)
        return 0;
    rsx_draw_engine_guest_read(s->location, s->offset, s->pitch, s->w, s->h);
    s->guest_dirty = 0;
    eng_textures_touch(s->location, s->offset, s->pitch * s->h);
    return 1;
}

static float* s_depth_rows;
static u32 s_depth_cap;

/* One row of depth values, clamped to [0, 1] (NaN to 0), quantized and stored
 * big-endian: Z16 as 16 bits, Z24S8 as 24 bits of depth and a zero stencil
 * byte. The format test is hoisted out of the pixel loops and the clamps are
 * selects, so both loops vectorize; a large depth target can be read back
 * several times a frame. */
static void eng_depth_row_to_guest(u8* dst, const float* src, u32 w, u32 bpp)
{
    if (bpp == 2u) {
        for (u32 c = 0; c < w; c++) {
            float d = src[c];
            d = d > 0.0f ? d : 0.0f;
            d = d < 1.0f ? d : 1.0f;
            /* Exactly round(d * 0xFFFF), as depth_as_color takes it: in
             * float the product rounds first and a value within 0.002 of a
             * half could go the other way. */
            const u32 v = (u32)((double)d * 65535.0 + 0.5);
            dst[2u * c] = (u8)(v >> 8); dst[2u * c + 1u] = (u8)v;
        }
        return;
    }
    for (u32 c = 0; c < w; c++) {
        float d = src[c];
        d = d > 0.0f ? d : 0.0f;
        d = d < 1.0f ? d : 1.0f;
        /* Float32 rounding at this magnitude can turn depth 1 into
         * 0x1000000. Quantize in double before storing the 24-bit value. */
        const u32 v = (u32)((double)d * 16777215.0 + 0.5);
        dst[4u * c] = (u8)(v >> 16); dst[4u * c + 1u] = (u8)(v >> 8);
        dst[4u * c + 2u] = (u8)v; dst[4u * c + 3u] = 0;
    }
}

/* Store a depth target into guest memory as its zeta format lays it out:
 * Z16 as one big-endian 16-bit value, Z24S8 as a big-endian word with the
 * depth in the top 24 bits. The stencil byte is written as 0: the host depth
 * target keeps no stencil to copy. Returns 0 when it cannot. */
static int eng_zdepth_to_guest(u32 slot)
{
    eng_zdepth* z = &g.zdepths[slot];
    if (!z->guest_dirty) return 1;
    if (!g.be->depth_readback || !z->handle) return 0;
    const u32 bpp = (z->zfmt == 1u) ? 2u : 4u;      /* SURFACE_FORMAT Z16 = 1 */
    const u32 w = z->used_w < z->w ? z->used_w : z->w;
    const u32 h = z->used_h < z->h ? z->used_h : z->h;
    if (!w || !h || z->pitch < w * bpp) return 0;
    if (s_depth_cap < w * h) {
        float* n = (float*)realloc(s_depth_rows, (size_t)w * h * sizeof(float));
        if (!n) return 0;
        s_depth_rows = n;
        s_depth_cap = w * h;
    }
    g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_GUEST_REFERENCE);
    if (g.be->depth_readback(g.be->user, z->handle, 0, 0, w, h, s_depth_rows,
                             w * (u32)sizeof(float)) != 0)
        return 0;
    /* Rows of a zeta in tiled main memory are built here and stored through the tiling. */
    const int tiled = eng_tiled(z->location, z->offset, z->pitch * h);
    static u8* tile_row;
    static u32 tile_row_cap;
    if (tiled && tile_row_cap < w * bpp) {
        u8* n = (u8*)realloc(tile_row, w * bpp);
        if (!n) return 0;
        tile_row = n;
        tile_row_cap = w * bpp;
    }
    for (u32 r = 0; r < h; r++) {
        u8* const row = tiled ? tile_row
                              : (u8*)eng_guest_ptr(NULL, z->location, z->offset + r * z->pitch, w * bpp);
        if (!row) return 0;
        eng_depth_row_to_guest(row, s_depth_rows + (size_t)r * w, w, bpp);
        if (tiled) rsx_tiled_write(&s_eng_mem, z->location, z->offset + r * z->pitch, row, w * bpp);
    }
    z->guest_dirty = 0;
    eng_textures_touch(z->location, z->offset, z->pitch * h);
    if (eng_coherence_log())
        fprintf(stderr, "[rsx engine] depth 0x%08X (%s, pitch %u) %ux%u stored to guest memory\n",
                z->offset, bpp == 2u ? "Z16" : "Z24S8", z->pitch, w, h);
    return 1;
}

/* A depth write or clear through the current zeta, recorded with what the
 * guest-memory copy needs to lay it out. */
static void eng_zdepth_wrote(u32 slot, const rsx_dsp_surface* sf)
{
    eng_zdepth* z = &g.zdepths[slot];
    z->depth_serial = ++g.write_serial;
    z->guest_dirty = 1;
    z->zfmt = sf->depth_format;
    z->pitch = sf->zeta_pitch;
    z->used_w = sf->clip_w ? sf->clip_w : g.width;
    z->used_h = sf->clip_h ? sf->clip_h : g.height;
}

static void eng_surfaces_wrote(const u32* targets, u32 n_targets)
{
    const u64 serial = ++g.write_serial;
    for (u32 i = 0; i < n_targets; i++) {
        g.surfaces[targets[i]].color_serial = serial;
        g.surfaces[targets[i]].guest_dirty = 1;
    }
}

/* ---- parked-VRAM watch ---------------------------------------------------
 * Before a vendor's preview movie, the pause menu and the like, A Crack in
 * Time copies 7.25 MB of RSX local memory (0x0E98FF80..) to main memory with
 * NV0039, and nothing copies it back through NV0039; afterwards level
 * textures can turn into striped noise and stay that way (HANDOFF, open
 * blocker). From every NV0039 copy of >= 1 MB, for RSX_PARK_FLIPS flips
 * (default 1800) this logs "[park]" lines:
 *  - at the copy: each colour target, depth buffer and cached texture
 *    overlapping the source, and whether the copy got its pixels (the copy
 *    reads back only drawn RGBA8 colour; anything else only the GPU has is
 *    copied as whatever guest memory held);
 *  - every 4th flip, when it changed: how many 64 KB chunks of the source
 *    equal the copy -- the source being overwritten, and being restored;
 *  - every texture bound from either range: new, re-decoded or cached; a
 *    cached one is re-hashed every 32 flips and logged STALE when guest
 *    memory no longer matches what was decoded (a write the watch missed);
 *  - other NV0039 copies touching either range;
 *  - (cellGcmSys) methods on subchannels 1-7 and SPU PUTs into the ranges.
 * Only runs inside a window, so it is on by default: the owner's own log
 * then carries the evidence. RSX_PARK_WATCH=0 = off. */
#define ENG_PARK_HITS 128
static struct {
    u32 flips_left;                 /* 0 = not watching */
    u32 src_loc, src_off, dst_loc, dst_off, bytes;
    u32 flip;                       /* flips since the copy */
    u32 eq_chunks;
    int compared;
    u32 n_hits;
    u32 hit_loc[ENG_PARK_HITS], hit_off[ENG_PARK_HITS], hit_check[ENG_PARK_HITS];
    u8  hit_redecodes[ENG_PARK_HITS], hit_stale[ENG_PARK_HITS];
    u32 tex_lines, cmp_lines, copy_lines, stale;
    u32 parks;
} s_park;

static int eng_park_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("RSX_PARK_WATCH"); on = !(e && *e == '0'); }
    return on;
}

/* 1 when [off, off + n) at `loc` overlaps the parked source, 2 the copy, 0 neither. */
static int eng_park_range(u32 loc, u32 off, u32 n)
{
    if (!s_park.flips_left) return 0;
    const u64 lo = off, hi = (u64)off + n;
    if (loc == s_park.src_loc && lo < (u64)s_park.src_off + s_park.bytes && hi > s_park.src_off) return 1;
    if (loc == s_park.dst_loc && lo < (u64)s_park.dst_off + s_park.bytes && hi > s_park.dst_off) return 2;
    return 0;
}

/* What a copy out of [off, off + bytes) at `loc` gets from what overlaps it. */
static void eng_park_audit(u32 loc, u32 off, u32 bytes)
{
    const u64 lo = off, hi = (u64)off + bytes;
    u32 lines = 0, nsurf = 0, nstale = 0, nz = 0, nzw = 0, ntex = 0, ntex_recent = 0;
    u64 texb = 0;
    for (u32 i = 0; i < g.n_surfaces; i++) {
        const eng_surface* s = &g.surfaces[i];
        if (!s->handle || s->location != loc) continue;
        const int swz = s->raster == 2;
        const u32 pitch = swz ? s->w * 4u : (s->pitch ? s->pitch : s->w * 4u);
        const u64 so = s->offset, se = so + (u64)pitch * s->h;
        if (so >= hi || se <= lo) continue;
        nsurf++;
        const char* st =
            !s->color_written ? "never drawn" :
            s->synced_serial == s->last_write ? "guest memory already has its pixels" :
            !g.be->readback ? "NOT read back (no readback): the copy gets stale bytes" :
            s->fmt != RSX_BE_FMT_R8G8B8A8 ? "NOT read back (not RGBA8): the copy gets stale bytes" :
            !s->rsx_fmt ? "NOT read back (surface format unknown): the copy gets stale bytes" :
            (swz && ((s->w & (s->w - 1u)) || (s->h & (s->h - 1u)))) ? "NOT read back (swizzled, not a power of two): the copy gets stale bytes" :
            pitch < s->w * 4u ? "NOT read back (pitch below width): the copy gets stale bytes" :
            "read back for the copy";
        if (st[0] == 'N') nstale++;
        if (lines++ < 40)
            fprintf(stderr, "[park]   target %u:0x%08X %ux%u fmt %u rsx_fmt 0x%X %s pitch %u (+0x%llX): %s%c",
                    s->location, s->offset, s->w, s->h, (unsigned)s->fmt, s->rsx_fmt, swz ? "swizzled" : "linear",
                    pitch, (unsigned long long)(so > lo ? so - lo : 0), st, 10);
    }
    for (u32 i = 0; i < g.n_zdepths; i++) {
        const eng_zdepth* z = &g.zdepths[i];
        if (!z->handle || z->location != loc) continue;
        const u64 zo = z->offset, ze = zo + (u64)z->w * z->h * 4u;
        if (zo >= hi || ze <= lo) continue;
        nz++; if (z->had_write) nzw++;
        if (lines++ < 40)
            fprintf(stderr, "[park]   depth %u:0x%08X %ux%u (+0x%llX)%s%s: %s%c", z->location, z->offset, z->w, z->h,
                    (unsigned long long)(zo > lo ? zo - lo : 0), z->cleared ? " cleared" : "", z->snapshot ? " snapshot" : "",
                    z->had_write ? "written on the GPU only, NOT read back: the copy gets stale bytes" : "never written", 10);
    }
    for (u32 i = 0; i < g.n_textures; i++) {
        const eng_texture* t = &g.textures[i];
        if (!t->handle || t->location != loc) continue;
        const u64 to = t->offset, te = to + (t->span ? t->span : 1u);
        if (to >= hi || te <= lo) continue;
        ntex++; texb += t->span;
        if (g.frames - t->last_use_frame < 60u) ntex_recent++;
    }
    fprintf(stderr, "[park] source %u:0x%08X+0x%X: %u colour targets (%u NOT read back), %u depth buffers (%u written on the GPU), %u cached textures (%.1f MB, %u used in the last 60 frames)%s%c",
            loc, off, bytes, nsurf, nstale, nz, nzw, ntex, texb / 1048576.0, ntex_recent,
            lines > 40 ? "; target/depth list cut at 40" : "", 10);
}

/* NV0039 is about to copy `bytes` from (src_loc, src_off) to (dst_loc,
 * dst_off); called before the read-back of the source. */
void rsx_draw_engine_park_note(u32 src_loc, u32 src_off, u32 dst_loc, u32 dst_off, u32 bytes)
{
    if (!g.ready || !eng_park_on() || !bytes) return;
    /* libgcm splits one transfer into lines of at most 0x3FFFFF bytes: the
     * next piece continues the park. */
    if (s_park.flips_left && s_park.flip <= 2u && src_loc == s_park.src_loc && dst_loc == s_park.dst_loc &&
        src_off == s_park.src_off + s_park.bytes && dst_off == s_park.dst_off + s_park.bytes) {
        eng_park_audit(src_loc, src_off, bytes);
        s_park.bytes += bytes;
        return;
    }
    if (bytes < (1u << 20)) {
        const int a = eng_park_range(src_loc, src_off, bytes), b = eng_park_range(dst_loc, dst_off, bytes);
        if ((a || b) && s_park.copy_lines < 64) { s_park.copy_lines++;
            fprintf(stderr, "[park] flip %u: NV0039 %u:0x%08X -> %u:0x%08X, %u bytes: %s%s%s%c", s_park.flip,
                    src_loc, src_off, dst_loc, dst_off, bytes,
                    a ? (a == 1 ? "reads the parked source" : "reads the copy") : "", a && b ? ", " : "",
                    b ? (b == 1 ? "writes into the parked source" : "writes into the copy") : "", 10); }
        return;
    }
    static u32 s_flips = 0;
    if (!s_flips) { const char* e = getenv("RSX_PARK_FLIPS"); s_flips = e ? (u32)atoi(e) : 0; if (!s_flips) s_flips = 1800u; }
    const u32 parks = s_park.parks + 1u;
    if (s_park.flips_left)
        fprintf(stderr, "[park] new park replaces the watch of park %u at flip %u%c", s_park.parks, s_park.flip, 10);
    memset(&s_park, 0, sizeof s_park);
    s_park.parks = parks;
    if (parks > 32u) return;                  /* enough evidence for one log */
    fprintf(stderr, "[park] park %u (frame %u): NV0039 %u:0x%08X -> %u:0x%08X, %u bytes; watching %u flips%c",
            parks, g.frames, src_loc, src_off, dst_loc, dst_off, bytes, s_flips, 10);
    eng_park_audit(src_loc, src_off, bytes);
    s_park.flips_left = s_flips;
    s_park.src_loc = src_loc; s_park.src_off = src_off;
    s_park.dst_loc = dst_loc; s_park.dst_off = dst_off;
    s_park.bytes = bytes;
}

/* The park being watched (1, 2, ...), or 0. */
u32 rsx_draw_engine_park_id(void) { return s_park.flips_left ? s_park.parks : 0u; }

/* Once per guest flip. */
static void eng_park_flip(void)
{
    if (!s_park.flips_left) return;
    s_park.flip++;
    if (--s_park.flips_left == 0) {
        fprintf(stderr, "[park] park %u watch ended after %u flips: %u textures bound from the ranges, %u stale cache hits%c",
                s_park.parks, s_park.flip, s_park.n_hits, s_park.stale, 10);
        return;
    }
    if (s_park.flip & 3u) return;
    const u8* a = eng_guest_ptr(NULL, s_park.src_loc, s_park.src_off, s_park.bytes);
    const u8* b = eng_guest_ptr(NULL, s_park.dst_loc, s_park.dst_off, s_park.bytes);
    if (!a || !b) return;
    u32 eq = 0, n = 0, d0 = 0xFFFFFFFFu, d1 = 0;
    for (u32 o = 0; o < s_park.bytes; o += 65536u, n++) {
        const u32 len = s_park.bytes - o < 65536u ? s_park.bytes - o : 65536u;
        if (!memcmp(a + o, b + o, len)) eq++;
        else { if (d0 == 0xFFFFFFFFu) d0 = o; d1 = o + len; }
    }
    if (s_park.compared && eq == s_park.eq_chunks) return;
    if (s_park.cmp_lines++ < 64) {
        if (eq == n) fprintf(stderr, "[park] flip %u: the parked source equals the copy again (all %u chunks)%c", s_park.flip, n, 10);
        else fprintf(stderr, "[park] flip %u: %u of %u 64 KB chunks of the parked source equal the copy; differing +0x%X..+0x%X%c",
                     s_park.flip, eq, n, d0, d1, 10);
    }
    s_park.compared = 1; s_park.eq_chunks = eq;
}

static u32 eng_tex_find_slot(const u32 id[8])   /* textures[] + 1, or 0 */
{
    for (u32 hi = eng_tex_index_hash(id);; hi = (hi + 1u) & (ENG_TEX_INDEX - 1u)) {
        const u32 slot = g.tex_index[hi];
        if (!slot) return 0;
        if (!memcmp(&g.textures[slot - 1u], id, 8u * sizeof(u32))) return slot;
    }
}

/* eng_texture_slot_core, plus the park watch's report for a texture in a
 * watched range. */
static u32 eng_texture_slot(u32 location, u32 offset, u32 fmt, u32 w, u32 h,
                            u32 levels, u32 pitch, int cube, u32 remap, u32 depth, int stacked)
{
    const int pr = s_park.flips_left ? eng_park_range(location, offset, w * h * 4u) : 0;
    if (!pr) return eng_texture_slot_core(location, offset, fmt, w, h, levels, pitch, cube, remap, depth, stacked);
    const u32 id[8] = { location, offset, fmt, w, h, pitch, remap, (u32)(cube != 0) };
    const u32 k0 = eng_tex_find_slot(id);
    const u64 h0 = k0 ? g.textures[k0 - 1u].content_hash : 0;
    const u32 hd0 = k0 ? g.textures[k0 - 1u].handle : 0;
    const u32 r = eng_texture_slot_core(location, offset, fmt, w, h, levels, pitch, cube, remap, depth, stacked);
    const u32 k1 = eng_tex_find_slot(id);
    const int redec = k0 && k1 && (g.textures[k1 - 1u].content_hash != h0 || g.textures[k1 - 1u].handle != hd0);
    u32 hi = 0;
    while (hi < s_park.n_hits && !(s_park.hit_loc[hi] == location && s_park.hit_off[hi] == offset)) hi++;
    const int first = hi == s_park.n_hits;
    if (first) {
        if (hi >= ENG_PARK_HITS) return r;
        s_park.n_hits++;
        s_park.hit_loc[hi] = location; s_park.hit_off[hi] = offset;
        s_park.hit_check[hi] = s_park.flip; s_park.hit_redecodes[hi] = 0; s_park.hit_stale[hi] = 0;
    }
    const u32 base = pr == 1 ? s_park.src_off : s_park.dst_off;
    const char* st = !r ? "not bound" : !k0 ? "new: decoded now" : redec ? "memory changed: re-decoded" : "cached";
    int say = first || (redec && s_park.hit_redecodes[hi] < 2u);
    if (redec && s_park.hit_redecodes[hi] < 255u) s_park.hit_redecodes[hi]++;
    /* A cached one: does guest memory still hold what was decoded? */
    if (r && k0 && !redec && k1 && s_park.flip - s_park.hit_check[hi] >= 32u) {
        s_park.hit_check[hi] = s_park.flip;
        const eng_texture* e = &g.textures[k1 - 1u];
        int rd = 0;
        const u32 span = e->span ? e->span : eng_texture_span(fmt, w, h, levels, pitch, cube);
        if (span && eng_texture_content_hash(location, offset, span, &rd) != e->content_hash && rd) {
            s_park.stale++;
            if (s_park.hit_stale[hi] < 2u) { s_park.hit_stale[hi]++; say = 1; st = "STALE: guest memory differs from what was decoded, no write seen"; }
        }
    }
    if (say && s_park.tex_lines < 200u) { s_park.tex_lines++;
        fprintf(stderr, "[park] flip %u: texture %u:0x%08X %ux%u fmt 0x%02X levels %u from the parked %s (+0x%X): %s%c",
                s_park.flip, location, offset, w, h, fmt, levels, pr == 1 ? "source" : "copy",
                offset > base ? offset - base : 0u, st, 10); }
    return r;
}

/* SET_TEXTURE_FILTER's min field is [18:16] (1 NEAREST, 2 LINEAR, then 3..6,
 * the four combinations of a nearest/linear minification with a
 * nearest/linear mip filter) and mag [26:24]; SET_TEXTURE_CONTROL0 carries
 * max LOD at [18:7] and min LOD at [30:19], both 4.8 fixed point. RSX's LOD
 * bias, SET_TEXTURE_FILTER [12:0], is not applied: the reference engine
 * leaves it at zero too. */
/* SET_TEXTURE_BORDER_COLOR as rsx_be_sampler_desc.border. The colour is
 * ARGB; a depth texture compares against its low 24 bits as depth. inFAMOUS
 * 2's sun shadow maps (DEPTH24_D8, wrap BORDER, a depth compare) set
 * 0x00FFFFFF, depth 1.0, so a lookup outside the map compares against the far
 * plane; read as transparent black it compared against 0 instead and flipped
 * the shadow term for everything the map does not cover.
 * PS3RECOMP_ENG_BORDER=0: always transparent black, the old behaviour. */
static u8 eng_border_class(u32 format, u32 border)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("PS3RECOMP_ENG_BORDER"); on = e ? atoi(e) : 1; }
    if (!on) return 0u;
    const u32 base = format & 0x9Fu;               /* without the LN/UN bits */
    if (base >= 0x90u && base <= 0x93u)            /* DEPTH24_D8(_FLOAT), DEPTH16(_FLOAT) */
        return (border & 0x00FFFFFFu) == 0x00FFFFFFu ? 2u : 0u;   /* 1.0 -> white, 0 -> black */
    if (border == 0x00000000u) return 0u;
    if (border == 0xFF000000u) return 1u;
    if (border == 0xFFFFFFFFu) return 2u;
    return 3u;                                     /* not expressible: edge clamp */
}

static void eng_decode_sampler(u32 filter, u32 wrap, u32 control0,
                               rsx_be_sampler_desc* out)
{
    const u32 minf = (filter >> 16) & 7u;
    const u32 magf = (filter >> 24) & 7u;
    out->min_linear  = (u8)(minf == 2 || minf == 4 || minf == 6);
    out->mag_linear  = (u8)(magf == 2);
    out->mip_present = (u8)(minf >= 3);
    out->mip_linear  = (u8)(minf == 5 || minf == 6);
    out->wrap_s = (u8)(wrap & 0xFu);
    out->wrap_t = (u8)((wrap >> 8) & 0xFu);
    out->wrap_r = (u8)((wrap >> 16) & 0xFu);
    out->min_lod = (float)((control0 >> 19) & 0xFFFu) / 256.0f;
    out->max_lod = out->mip_present ? (float)((control0 >> 7) & 0xFFFu) / 256.0f
                                    : 0.0f;
    if (out->max_lod < out->min_lod) out->max_lod = out->min_lod;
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

/* Units addressed in texels (RSX_TEX_FMT_UNNORM), with each one's size in
 * dim. No host sampling mode is unnormalised for these, so the fragment
 * program divides the coordinates instead, and the divisor makes the sizes
 * pipeline identity. */
static u32 eng_unnorm_units(u32 dim[RSX_DSP_NUM_TEXTURES][3])
{
    u32 mask = 0;
    for (u32 u = 0; u < RSX_DSP_NUM_TEXTURES; u++) {
        rsx_dsp_texture t;
        rsx_dsp_get_texture(&g.rsx, u, &t);
        dim[u][0] = dim[u][1] = dim[u][2] = 0;
        if (!t.enabled || !(t.format & RSX_TEX_FMT_UNNORM) || !t.width || !t.height)
            continue;
        mask |= 1u << u;
        dim[u][0] = t.width;
        dim[u][1] = t.height;
        dim[u][2] = t.depth;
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
/* Up to 16 comma-separated hex hashes from an environment variable. */
static u32 eng_parse_hash_list(const char* name, u64 out[16])
{
    const char* e = getenv(name);
    u32 n = 0;
    while (e && *e && n < 16) {
        char* end;
        const u64 v = strtoull(e, &end, 16);
        if (end == e) break;
        if (v) out[n++] = v;
        if (*end != ',') break;
        e = end + 1;
    }
    return n;
}

/* The per-draw fragment-program debug knobs; nonzero drops the draw.
 *
 * RSX_ENGINE_SKIP_FP=<hex>[,<hex>...] drops every draw through those
 * fragment programs: which pass paints a wrong smear, halo or black band is
 * found by removing passes one at a time.
 *
 * RSX_ENGINE_REGDUMP_FP=<hex>[,<hex>...] prints the non-zero words of the
 * whole RSX register file at the first draw through each of those programs,
 * so the state of a broken pass can be diffed register by register against a
 * working one -- which state it sets that the engine does not honour. */
static int eng_debug_fp(u64 fp_hash, u32 pipeline)
{
    static int init;
    static u64 skip[16], dump[16];
    static u32 n_skip, n_dump, dumped;
    if (!init) {
        init = 1;
        n_skip = eng_parse_hash_list("RSX_ENGINE_SKIP_FP", skip);
        n_dump = eng_parse_hash_list("RSX_ENGINE_REGDUMP_FP", dump);
    }
    for (u32 i = 0; i < n_dump; i++) {
        if (dump[i] != fp_hash || (dumped & (1u << i))) continue;
        dumped |= 1u << i;
        fprintf(stderr, "[rsx regdump] fp %016llx pipe %u frame %u begin\n",
                (unsigned long long)fp_hash, pipeline, g.frames);
        for (u32 r = 0; r < RSX_DSP_NUM_REGS; r++)
            if (g.rsx.regs[r])
                fprintf(stderr, "[rsx regdump] 0x%04X = 0x%08X\n", r * 4u, g.rsx.regs[r]);
        fprintf(stderr, "[rsx regdump] fp %016llx end\n", (unsigned long long)fp_hash);
    }
    for (u32 i = 0; i < n_skip; i++)
        if (skip[i] == fp_hash) return 1;
    return 0;
}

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

static u64 s_pstage[5];   /* programs, masks, constants, key, lookup */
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
#define PSTAGE(i) do { const u64 _n = eng_rdtsc(); s_pstage[i] += _n - _pt; _pt = _n; } while (0)
static u64 s_last_pipe_key;   /* the key eng_pipeline_get last resolved (RSX_ENG_PROBE) */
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
    u64 _pt = eng_rdtsc();
    *out_fixed = 1;
    *out_tex_used = 0;
    *out_fp_hash = 0;
    const u8* vp_uc = NULL;
    const u8* fp_uc = NULL;
    u32 vp_instrs = 0, fp_size = 0;
    /* No resident program pair means the built-in one; see kEngFixedVS. */
    const int fixed = !eng_guest_programs(&vp_uc, &vp_instrs, &fp_uc, &fp_size);
    PSTAGE(0);

    const u32 fp_ctrl  = rsx_dsp_shader_control(&g.rsx);
    /* The texture-derived masks change only with texture registers: kept
     * until a texture or vertex-texture register takes a new value. */
    static struct { int valid; u32 tgen, vgen, cube, vtex, unnorm, shadow, biased, t3d, vol; u64 gamma, sgn; u32 dim[RSX_DSP_NUM_TEXTURES][2]; u8 func[16]; } mc;
    if (!mc.valid || mc.tgen != g.rsx.tex_gen_all || mc.vgen != g.rsx.vtex_gen) {
        rsx_tex_masks m;
        rsx_texture_masks(g.rsx.regs, eng_dyn_tex(), &m);
        if (m.dim3) (void)eng_tex3d_mask();   /* its notice of each new 3D texture */
        /* RSX_ENG_SHADOW_FUNC=<n>: every compare uses function n instead
         * (7 = always lit/1, 8 = always 0) -- a diagnostic. */
        static long ov = -2;
        if (ov == -2) { const char* e = getenv("RSX_ENG_SHADOW_FUNC"); ov = e ? atol(e) : -1; }
        if (ov >= 0) for (u32 u = 0; u < RSX_DSP_NUM_TEXTURES; u++) if ((m.shadow >> u) & 1u) m.func[u] = (u8)ov;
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
    PSTAGE(1);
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
    PSTAGE(2);

    /* An antialiased target is held at its sample grid; WPOS must still count
     * pixels (rsx_fp_apply_wpos_grid). */
    rsx_dsp_surface sf;
    eng_get_surface(&g.rsx, &sf);
    const u32 wpos_grid[2] = { sf.aa_sx ? sf.aa_sx : 1u, sf.aa_sy ? sf.aa_sy : 1u };
    const int wpos_scaled = !fixed && (wpos_grid[0] > 1u || wpos_grid[1] > 1u);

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
        if (wpos_scaled) key = eng_fnv1a(wpos_grid, sizeof wpos_grid, key);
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

    PSTAGE(3);
    /* Open-addressed index (Aphelion; rebuilt by eng_pipeline_evict). */
    for (u32 h = (u32)(key ^ (key >> 29)) & (ENG_PIPE_INDEX - 1u);; h = (h + 1u) & (ENG_PIPE_INDEX - 1u)) {
        const u32 slot = g.pipe_index[h];
        if (!slot) break;
        if (g.pipelines[slot - 1u].key == key) {
            PSTAGE(4);
            g.pipelines[slot - 1u].used = g.frames;
            s_last_pipe_key = key;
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
    const u64 hp0_ = eng_hf_tsc();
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
        if (wpos_scaled) { pin.wpos_grid[0] = wpos_grid[0]; pin.wpos_grid[1] = wpos_grid[1]; }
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
    /* RSX_FP_DEBUG_KEY=<hex pipeline key>: that pipeline's fragment program
     * returns its inputs instead of its colour, in 24-pixel screen stripes:
     * TEXCOORD1.xy (fract), unit 0 sampled there (rgb), COLOR0.rgb, and
     * (TEXCOORD0.w, COLOR0.a, unit 0 alpha). Which input breaks a draw, in
     * one picture. */
    static u64 s_dk = 1;
    int od_used = 0;
    {
      static u64 s_dkl[32]; static int s_ndk;
      if (s_dk == 1) { const char* k = getenv("RSX_FP_DEBUG_KEY"); s_dk = 0;
                       for (const char* q = k; q && *q && s_ndk < 32; ) { char* e; const u64 v = strtoull(q, &e, 16);
                           if (e == q) break; s_dkl[s_ndk++] = v; s_dk = v; q = (*e == ',') ? e + 1 : e; } }
      int dk_hit = 0; for (int i = 0; i < s_ndk; i++) if (s_dkl[i] == key) dk_hit = 1;
      if (s_dk && dk_hit && fi > 0) {
          char* at = NULL;
          for (char* q = strstr(s_ps_hlsl, "return _rsx_out;"); q; q = strstr(q + 1, "return _rsx_out;")) at = q;
          static const char dbg[] =
              "{ uint _st = ((uint)(input.position.x / 24.0)) % 4u;\n"
              "  float4 _t = rsx_tex[0].Sample(rsx_samp[0], input.tc1.xy);\n"
              "  _rsx_out = _st == 0u ? float4(frac(input.tc1.xy), 0.0, 1.0) : _st == 1u ? float4(_t.rgb, 1.0) :\n"
              "             _st == 2u ? float4(input.col0.rgb, 1.0) : float4(input.tc0.w, input.col0.a, _t.a, 1.0); }\n";
          const size_t used = strlen(s_ps_hlsl), dl = sizeof dbg - 1;
          if (at && used + dl + 1 < sizeof s_ps_hlsl) {
              memmove(at + dl, at, used - (size_t)(at - s_ps_hlsl) + 1);
              memcpy(at, dbg, dl);
              fprintf(stderr, "[rsx engine] RSX_FP_DEBUG_KEY: pipeline %016llx shows its inputs%c", (unsigned long long)key, 10);
          }
      } }
    /* RSX_ENG_PIPE_LIMIT=<n>: pipelines created after the n-th are treated as
     * failed (their draws dropped, and logged below) -- to bisect which pass
     * breaks a picture. RSX_ENG_PIPE_ONLYSKIP=<n> drops just the n-th. */
    static long s_plimit = -2, s_pskip = -2;
    if (s_plimit == -2) { const char* e = getenv("RSX_ENG_PIPE_LIMIT"); s_plimit = e ? atol(e) : -1;
                          const char* k = getenv("RSX_ENG_PIPE_ONLYSKIP"); s_pskip = k ? atol(k) : -1; }
    /* RSX_ENG_PIPE_SKIPFILE=<file>: drop the pipelines whose keys (hex, one
     * per line, as the log prints them) are listed. Creation order changes
     * from run to run; the key does not. */
    static u64 s_skip[512]; static int s_nskip = -1;
    if (s_nskip < 0) {
        s_nskip = 0;
        const char* sf = getenv("RSX_ENG_PIPE_SKIPFILE");
        FILE* f = (sf && *sf) ? fopen(sf, "r") : NULL;
        if (f) { char ln[64];
                 while (s_nskip < 512 && fgets(ln, sizeof ln, f)) {
                     u64 k = strtoull(ln, 0, 16); if (k) s_skip[s_nskip++] = k; }
                 fclose(f); }
    }
    int key_drop = 0;
    for (int i = 0; i < s_nskip; i++) if (s_skip[i] == key) { key_drop = 1; break; }
    const int dbg_drop = (s_plimit >= 0 && (long)g.n_pipelines >= s_plimit) ||
                         (s_pskip >= 0 && (long)g.n_pipelines == s_pskip) || key_drop;
    /* RSX_ENG_PS_OVERRIDE=<dir>: <dir>/<key>_ps.hlsl, when it exists, is
     * compiled instead of the translated pixel shader of that pipeline -- an
     * edited RSX_ENG_HLSL_DUMP file, to test which term of a shader breaks a
     * picture without changing the translator. */
    { static const char* od = (const char*)-1;
      if (od == (const char*)-1) od = getenv("RSX_ENG_PS_OVERRIDE");
      if (od && *od && fi > 0) {
          char path[1024]; snprintf(path, sizeof path, "%s/%016llx_ps.hlsl", od, (unsigned long long)key);
          FILE* f = fopen(path, "rb");
          if (f) { const size_t n = fread(s_ps_hlsl, 1, sizeof s_ps_hlsl - 1, f); fclose(f); s_ps_hlsl[n] = 0; od_used = 1;
                   fprintf(stderr, "[rsx engine] RSX_ENG_PS_OVERRIDE: pipeline %016llx uses %s (%u bytes)%c",
                           (unsigned long long)key, path, (unsigned)n, 10); } } }
    /* The vertex hook runs first, so a game can pair a pixel patch with a vertex
     * patch of the same pipeline (shell fur); it sees the pixel text as translated. */
    int vs_used = 0;
    { const rsx_vs_replace_fn rv = __atomic_load_n(&s_vs_replace, __ATOMIC_ACQUIRE);
      if (rv && !fixed && vi > 0 && fi > 0) {
          const char* r = rv(g.vp_cache_hash, eng_fp_debug_hash(fp_uc, fp_size), s_vs_hlsl, s_ps_hlsl);
          const size_t n = r ? strlen(r) : 0;
          if (n && n < sizeof s_vs_hlsl) { memcpy(s_vs_hlsl, r, n + 1); vs_used = 1; } } }
    { const rsx_ps_replace_fn rp = __atomic_load_n(&s_ps_replace, __ATOMIC_ACQUIRE);
      /* Replacements are written against the dynamic texture modes' constant layout. */
      if (rp && !fixed && fi > 0 && !od_used && eng_dyn_tex()) {
          const char* r = rp(eng_fp_debug_hash(fp_uc, fp_size), s_ps_hlsl);
          if (r && !rsx_draw_engine_fx_lights_ok && strstr(r, "rsx_fx_lights")) r = NULL;
          const size_t n = r ? strlen(r) : 0;
          if (n && n < sizeof s_ps_hlsl) { memcpy(s_ps_hlsl, r, n + 1); od_used = 1; } } }
    od_used |= vs_used;
    if (vi > 0 && fi > 0 && !dbg_drop) {
        /* What the text came from, for the backend's program record -- not
         * when a debug override changed the text. */
        const int plain = !s_dk && !od_used;
        rsx_draw_engine_cur_prog = plain ? &pin : NULL;
        rsx_draw_engine_cur_vp = fixed ? NULL : vp_uc;
        rsx_draw_engine_cur_fp = fixed ? NULL : fp_uc;
        const u64 hb0_ = eng_hf_tsc();
        handle = g.be->pipeline_create(g.be->user, s_vs_hlsl, s_ps_hlsl, rs,
                                       layout, layout->stride, rt_fmt, rt_count);
        s_hf.be_cyc += eng_hf_tsc() - hb0_;
        rsx_draw_engine_cur_prog = NULL; rsx_draw_engine_cur_vp = rsx_draw_engine_cur_fp = NULL;
    }
    const u64 fp_hash = fixed ? 0 : eng_fp_debug_hash(fp_uc, fp_size);
    /* RSX_ENGINE_SHADER_DUMP=<existing dir>: each new pipeline's two programs
     * as <dir>/pipe<handle>.vs.hlsl and .ps.hlsl, the handle being the one
     * RSX_ENGINE_PASS_DUMP's index names, and a guest fragment program's own
     * ucode as .fp.bin with its address and debug hash (the value
     * RSX_FP_DEBUG, RSX_ENGINE_SKIP_FP and RSX_ENGINE_REGDUMP_FP take) in
     * .fp.txt. A failed pipeline is pipe0. */
    {
        const char* dir = getenv("RSX_ENGINE_SHADER_DUMP");
        if (dir && *dir) {
            char path[1024];
            FILE* f;
            snprintf(path, sizeof path, "%s/pipe%u.vs.hlsl", dir, handle);
            if ((f = fopen(path, "w"))) { fputs(s_vs_hlsl, f); fclose(f); }
            snprintf(path, sizeof path, "%s/pipe%u.ps.hlsl", dir, handle);
            if ((f = fopen(path, "w"))) { fputs(s_ps_hlsl, f); fclose(f); }
            if (!fixed && fp_uc && fp_size) {
                u32 fp_loc = 0;
                const u32 fp_off = rsx_dsp_fragment_program(&g.rsx, &fp_loc);
                snprintf(path, sizeof path, "%s/pipe%u.fp.bin", dir, handle);
                if ((f = fopen(path, "wb"))) { fwrite(fp_uc, 1, fp_size, f); fclose(f); }
                snprintf(path, sizeof path, "%s/pipe%u.fp.txt", dir, handle);
                if ((f = fopen(path, "w"))) {
                    fprintf(f, "location %u offset 0x%08X size %u ctrl 0x%08X\n"
                               "fp %016llx\n",
                            fp_loc, fp_off, fp_size, fp_ctrl,
                            (unsigned long long)fp_hash);
                    fclose(f);
                }
            }
        }
    }
    s_hf.pipes++; s_hf.pipe_cyc += eng_hf_tsc() - hp0_;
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
    /* RSX_ENG_PIPE_LOG=1: every pipeline built, with each part of its key, to
     * see which part keeps producing new ones. */
    { static int pl = -1; if (pl < 0) { const char* e = getenv("RSX_ENG_PIPE_LOG"); pl = e && *e && *e != '0'; }
      if (pl) {
        char dims[160]; int dn = 0; dims[0] = 0;
        for (u32 u = 0; u < RSX_DSP_NUM_TEXTURES && dn < 140; u++)
            if (unnorm_mask & (1u << u)) dn += snprintf(dims + dn, sizeof dims - dn, " %u:%ux%u", u, unnorm_dim[u][0], unnorm_dim[u][1]);
        u32 sf = 0; for (u32 u = 0; u < 16; u++) if (shadow_mask & (1u << u)) sf = sf * 8u + shadow_func[u];
        fprintf(stderr, "[pipe+] rsf at%u/%X bl%u %X/%X/%X/%X/%X/%X z%u/%u/%X cu%u/%X/%X cm%X st%u/%u %X %X/%X %X/%X/%X b%X/%X/%X/%X%c",
                rs->alpha_test_enable, rs->alpha_func, rs->blend_enable, rs->sf_rgb, rs->df_rgb, rs->sf_a, rs->df_a,
                rs->eq_rgb, rs->eq_a, rs->depth_test, rs->depth_write, rs->depth_func, rs->cull_enable, rs->cull_face,
                rs->front_face, rs->color_mask, rs->stencil_enable, rs->stencil_two_sided, rs->s_func, rs->s_func_mask,
                rs->s_write_mask, rs->s_fail, rs->s_zfail, rs->s_zpass, rs->bs_func, rs->bs_fail, rs->bs_zfail, rs->bs_zpass, 10);
        fprintf(stderr, "[pipe+] #%u %016llx vp %016llx bb %08X fp %016llx ctl %X cube %X vtex %X un %X%s sh %X/%X bi %X ga %llX srgb %d lay %X/%u rt %d x%u rs %016llx %s%c",
                g.n_pipelines, (unsigned long long)key, (unsigned long long)(fixed ? 0 : g.vp_cache_hash), branch_bits,
                (unsigned long long)(fixed ? 0 : c_fhash), fp_ctrl & 0x4Eu, cube_mask, vtex_mask, unnorm_mask, dims,
                shadow_mask, sf, biased_mask, (unsigned long long)gamma_mask, srgb_out,
                (unsigned)layout->mask, (unsigned)layout->stride, (int)rt_fmt, rt_count,
                (unsigned long long)rsx_draw_engine_hash_render_state(rs, 1469598103934665603ull),
                handle ? "ok" : "FAILED", 10);
      } }

    /* RSX_ENG_HLSL_DUMP=<dir>: the shaders of every pipeline built, as
     * p<index>_<key>_vs/_ps.hlsl, to read what a traced draw ran. */
    { static const char* hd = (const char*)-1; static u32 nd = 0;
      if (hd == (const char*)-1) hd = getenv("RSX_ENG_HLSL_DUMP");
      if (hd && *hd && nd < 4000) {
          nd++;
          char path[1024];
          snprintf(path, sizeof path, "%s/p%04u_%016llx_ps.hlsl", hd, g.n_pipelines, (unsigned long long)key);
          FILE* f = fopen(path, "wb"); if (f) { fprintf(f, "// ctrl 0x%08X%c", fp_ctrl, 10); fputs(s_ps_hlsl, f); fclose(f); }
          snprintf(path, sizeof path, "%s/p%04u_%016llx_vs.hlsl", hd, g.n_pipelines, (unsigned long long)key);
          f = fopen(path, "wb"); if (f) { fputs(s_vs_hlsl, f); fclose(f); }
      } }
    for (u32 h = (u32)(key ^ (key >> 29)) & (ENG_PIPE_INDEX - 1u);; h = (h + 1u) & (ENG_PIPE_INDEX - 1u))
        if (!g.pipe_index[h]) { g.pipe_index[h] = g.n_pipelines + 1u; break; }
    s_last_pipe_key = key;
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

/* ---- draw accumulation --------------------------------------------------- */

static void dc_reset(void)
{
    dc.n_arr = dc.n_idx = dc.n_packets = 0;
    dc.n_refs = dc.n_source_refs = dc.n_verts = dc.n_cuts = 0;
    dc.refs_remapped = 0;
    dc.fetch_ok = 1;
    dc.inl = NULL;
    dc.inl_bytes = 0;
    dc.n_immediate = 0;
}

static int dc_push_ref(u32 vertex_id, u32 base_index)
{
    if (dc.n_refs >= dc.cap_refs) {
        const u32 next = dc.cap_refs ? dc.cap_refs * 2u : 4096u;
        rsx_vertex_ref* r = (rsx_vertex_ref*)realloc(dc.refs,
                                                     (size_t)next * sizeof(*r));
        if (!r) return 0;
        dc.refs = r;
        dc.cap_refs = next;
    }
    dc.refs[dc.n_refs].vertex_id = vertex_id;
    dc.refs[dc.n_refs].base_index = base_index;
    dc.n_refs++;
    return 1;
}

/* Room for `more` references past dc.n_refs, grown as dc_push_ref grows. */
static int dc_reserve_refs(u32 more)
{
    const u64 want = (u64)dc.n_refs + more;
    if (want <= dc.cap_refs) return 1;
    if (want > 0xFFFFFFFFull) return 0;
    u64 next = dc.cap_refs ? dc.cap_refs : 4096u;
    while (next < want) next *= 2u;
    if (next > 0xFFFFFFFFull) next = want;
    rsx_vertex_ref* r = (rsx_vertex_ref*)realloc(dc.refs, (size_t)next * sizeof(*r));
    if (!r) return 0;
    dc.refs = r;
    dc.cap_refs = (u32)next;
    return 1;
}

/* A run of big-endian indices appended as references in one pass: the
 * capacity is reserved up front and the loop works on locals, which the
 * per-index dc_push_ref (reloading dc after every store) could not. A
 * restart sentinel still cuts the strip where it stands. */
static int dc_push_index_run(const u8* run, u32 count, int is_u32, u32 base_index,
                             int restart_en, u32 restart_val)
{
    if (!dc_reserve_refs(count)) return 0;
    rsx_vertex_ref* out = dc.refs;
    u32 n = dc.n_refs;
    if (is_u32) {
        for (u32 i = 0; i < count; i++) {
            const u8* p = run + (size_t)i * 4u;
            const u32 index = ((u32)p[0] << 24) | ((u32)p[1] << 16) | ((u32)p[2] << 8) | p[3];
            if (restart_en && index == restart_val) {
                dc.n_refs = n;
                if (!rsx_restart_cut_push(&dc.cuts, &dc.n_cuts, &dc.cap_cuts, n)) return 0;
                continue;
            }
            out[n].vertex_id = index; out[n].base_index = base_index; n++;
        }
    } else if (!restart_en) {
        for (u32 i = 0; i < count; i++) {
            out[n + i].vertex_id = (u32)((run[2u * i] << 8) | run[2u * i + 1u]);
            out[n + i].base_index = base_index;
        }
        n += count;
    } else {
        for (u32 i = 0; i < count; i++) {
            const u32 index = (u32)((run[2u * i] << 8) | run[2u * i + 1u]);
            if (index == restart_val) {
                dc.n_refs = n;
                if (!rsx_restart_cut_push(&dc.cuts, &dc.n_cuts, &dc.cap_cuts, n)) return 0;
                continue;
            }
            out[n].vertex_id = index; out[n].base_index = base_index; n++;
        }
    }
    dc.n_refs = n;
    return 1;
}

static int dc_reserve_verts(u64 bytes)
{
    if (bytes <= dc.verts_cap) return 1;
    u64 next = dc.verts_cap ? dc.verts_cap : (1u << 20);
    while (next < bytes) next *= 2u;
    u8* v = (u8*)realloc(dc.verts, (size_t)next);
    if (!v) return 0;
    dc.verts = v;
    dc.verts_cap = next;
    return 1;
}

static int dc_reserve_indices(u32 count)
{
    if (count <= g.index_cap) return 1;
    u32 next = g.index_cap ? g.index_cap : 4096u;
    while (next < count) next *= 2u;
    u32* p = (u32*)realloc(g.indices, (size_t)next * sizeof(u32));
    if (!p) return 0;
    g.indices = p;
    g.index_cap = next;
    return 1;
}

/* Turn this group's batches into a reference list, recording a CUT rather
 * than fetching a phantom vertex wherever the restart sentinel appears, then
 * collapse repeated references and fetch each unique vertex once.
 * rsx_live_draw.c's fetch_batches_hoisted (4165-4292). */
static void dc_fetch(const rsx_vertex_layout_plan* layout, int allow_remap)
{
    if (dc.n_immediate) {
        dc.n_source_refs = dc.n_immediate;
        if (!dc_reserve_verts((u64)dc.n_immediate * layout->stride)) {
            dc.fetch_ok = 0;
            return;
        }
        for (u32 v = 0; v < dc.n_immediate; v++)
            for (u32 slot = 0; slot < layout->count; slot++)
                memcpy(dc.verts + (u64)v * layout->stride + slot * 16u,
                       dc.immediate[v][layout->attrs[slot]], 16u);
        dc.n_verts = dc.n_immediate;
        return;
    }
    for (u32 b = 0; b < dc.n_arr && dc.fetch_ok; b++)
        for (u32 i = 0; i < dc.arr[b].count && dc.fetch_ok; i++)
            if (!dc_push_ref(dc.arr[b].first + i, 0)) dc.fetch_ok = 0;

    if (dc.n_idx && dc.fetch_ok) {
        const u32 base_index = rsx_dsp_vertex_data_base_index(&g.rsx);
        rsx_dsp_index_array ia;
        rsx_dsp_get_index_array(&g.rsx, &ia);
        const u32 esz = ia.is_u32 ? 4u : 2u;
        const int restart_en = rsx_dsp_restart_index_enabled(&g.rsx, ia.is_u32);
        const u32 restart_val = rsx_dsp_restart_index(&g.rsx);
        /* The index array's location field is a DMA selector, not the
         * rsx_dsp location enum: 0 selects local memory. */
        const u32 ia_loc = ia.location ? RSX_LOCATION_MAIN : RSX_LOCATION_LOCAL;

        for (u32 b = 0; b < dc.n_idx && dc.fetch_ok; b++) {
            const u32 first = dc.idx[b].first, count = dc.idx[b].count;
            const u64 start = (u64)ia.offset + (u64)first * esz;
            const u64 bytes = (u64)count * esz;
            const u8* run = NULL;
            if (count && start <= 0xFFFFFFFFull && bytes <= 0xFFFFFFFFull &&
                start + bytes <= 0x100000000ull)
                run = eng_fetch_ptr(NULL, ia_loc, (u32)start, (u32)bytes);
            if (run) {
                if (!dc_push_index_run(run, count, ia.is_u32, base_index, restart_en, restart_val))
                    dc.fetch_ok = 0;
                continue;
            }
            for (u32 i = 0; i < count && dc.fetch_ok; i++) {
                const u8* p = run ? run + (size_t)i * esz
                    : eng_fetch_ptr(NULL, ia_loc, ia.offset + (first + i) * esz, esz);
                if (!p) { dc.fetch_ok = 0; break; }
                const u32 index = ia.is_u32
                    ? (((u32)p[0] << 24) | ((u32)p[1] << 16) | ((u32)p[2] << 8) | p[3])
                    : (u32)((p[0] << 8) | p[1]);
                if (restart_en && index == restart_val) {
                    if (!rsx_restart_cut_push(&dc.cuts, &dc.n_cuts, &dc.cap_cuts,
                                              dc.n_refs))
                        dc.fetch_ok = 0;
                    continue;
                }
                if (!dc_push_ref(index, base_index)) dc.fetch_ok = 0;
            }
        }
    }
    if (!dc.fetch_ok) return;

    dc.n_source_refs = dc.n_refs;
    /* Only a topology this engine rebuilds through an index buffer may share
     * repeated references. A line strip or a point list is drawn in the order
     * it arrived, so collapsing duplicates would reorder it. */
    /* Draw-array runs one after another, no index array: every reference is
     * a different vertex (base 0, ids first..first+count-1 of each run), so
     * the remap would find no repeat -- skip building it. */
    int distinct = !dc.n_idx && !dc.n_immediate;
    for (u32 b = 1; b < dc.n_arr && distinct; b++)
        distinct = dc.arr[b].first >= (u64)dc.arr[b - 1].first + dc.arr[b - 1].count;
    if (dc.n_arr && (u64)dc.arr[dc.n_arr - 1].first + dc.arr[dc.n_arr - 1].count > 0xFFFFFFFFull) distinct = 0;
    if (allow_remap && dc.n_refs > 1 && !distinct) {
        u32 unique = dc.n_refs;
        if (rsx_vertex_remap_build(&dc.ref_remap, dc.refs, dc.n_refs, &unique)) {
            dc.refs_remapped = unique < dc.n_refs;
            dc.n_refs = unique;
        }
    }

    dc.layout = *layout;
    rsx_vertex_fetch_plan_init(&dc.fetch_plan, &g.rsx, layout, eng_fetch_ptr, NULL);
    rsx_vertex_fetch_plan_set_inline(&dc.fetch_plan, &g.rsx, dc.inl, dc.inl_bytes);
    rsx_vertex_fetch_plan_prepare(&dc.fetch_plan, dc.refs, dc.n_refs);
    if (!dc_reserve_verts((u64)dc.n_refs * layout->stride)) {
        dc.fetch_ok = 0;
        return;
    }
    if (layout->stride) {
        if (!rsx_vertex_fetch_many(&dc.fetch_plan, dc.refs, dc.n_refs, dc.verts)) {
            dc.fetch_ok = 0;
            return;
        }
    } else {
        for (u32 i = 0; i < dc.n_refs; i++)
            if (!rsx_vertex_fetch_one(&dc.fetch_plan, &dc.refs[i], NULL)) {
                dc.fetch_ok = 0;
                return;
            }
    }
    dc.n_verts = dc.n_refs;
}

/* ---- geometry cache ------------------------------------------------------ */

/* What a draw hands the backend: converted vertices (one float4 per input
 * slot) and, for a rebuilt topology, the triangle-list indices. */
typedef struct {
    const u8*  verts;
    const u32* indices;     /* NULL = not indexed */
    u32 n_upload;           /* vertices uploaded */
    u32 n_draw;             /* indices (or vertices) drawn */
    u32 gpu;                /* backend geometry block holding all of it (0 = none) */
    int vb;                 /* gpu holds the vertices only (a vertex block); indices are ours */
    int vofs;               /* vb: the indices are elements; block vertex = index + vofs */
    int gpu_indexed;        /* gpu holds indices too (`indices` may be NULL: no CPU copy) */
    const u8* be16;         /* vb: the guest's own 16-bit indices instead (draw_cached_vi16) */
} eng_geom;


/* A draw is converted once and reused while the guest bytes it was built
 * from are unchanged. Identity is the draw's DESCRIPTION (layout, attribute
 * formats and offsets, batches, index array); validity is a hash of the raw
 * index bytes and the vertex byte ranges the conversion actually read. An
 * entry only stores data on its second identical sighting, so geometry the
 * guest rewrites every frame (skinning, particles) costs one hash, not a
 * copy. In A Crack in Time the per-vertex conversion was half the render
 * thread's time per draw. */
#define ENG_GEOM_SETS    16384u
#define ENG_GEOM_WAYS    4u
#define ENG_GEOM_RANGES  16u
#define ENG_GEOM_BUDGET  (384ull << 20)
/* The vertex byte ranges a data entry was built from, which its validity
 * checks walk. Only data entries (state 2) have them, in a pool of their own:
 * kept in every entry they were 144 of its 232 bytes, and the table's 65,536
 * entries are spread over by the key's hash, so all 14.5 MB of it was
 * resident for a few hundred data entries (grcap2 at 2x: at most ~4,600 keys
 * held, ~740 of them with data). */
typedef struct {
    u8  rloc[ENG_GEOM_RANGES];
    u32 roff[ENG_GEOM_RANGES], rlen[ENG_GEOM_RANGES];
} eng_geom_rng;
typedef struct {
    u64 key, content;
    u64 icontent;           /* the index bytes' part of `content` (0 = unknown) */
    u8* verts;
    u32* indices;
    u32 frame;
    u32 rng;                /* its ranges in s_grng (index + 1); 0 = none, n_ranges 0 */
    u32 vbytes, n_upload, n_draw;
    u32 ww_epoch;           /* rsx_ww epoch its content was last checked in (0 = never) */
    u32 gpu;                /* its backend geometry block (rsx_draw_backend.geom_upload), 0 = none */
    u32 held;               /* bytes it counts against ENG_GEOM_BUDGET */
    u32 checked;            /* no write watch: g.frames + 1 of its last content match */
    u8  state;              /* 0 empty, 1 seen (no data), 2 data */
    u8  n_ranges;
    u8  indexed;            /* drawn with indices (held by `gpu` once that is set) */
} eng_geom_entry;
static eng_geom_rng* s_grng;            /* data entries' ranges, grown as needed */
static u32* s_grng_free;                /* released slots (index + 1) */
static u32 s_grng_n, s_grng_cap, s_grng_nfree;
static inline const eng_geom_rng* eng_geom_r(const eng_geom_entry* e) { return &s_grng[e->rng - 1u]; }
/* Store the draw's ranges with a data entry: 0 if no slot could be had (the
 * entry then keeps none and is not checked by range). */
static int eng_geom_set_ranges(eng_geom_entry* e, u32 nr, const u8* rloc, const u32* roff, const u32* rlen)
{
    if (!e->rng) {
        if (s_grng_nfree) e->rng = s_grng_free[--s_grng_nfree];
        else {
            if (s_grng_n == s_grng_cap) {
                const u32 nc = s_grng_cap ? s_grng_cap * 2u : 1024u;
                eng_geom_rng* r = (eng_geom_rng*)realloc(s_grng, (size_t)nc * sizeof *r);
                if (!r) { e->n_ranges = 0; return 0; }
                s_grng = r;
                u32* f = (u32*)realloc(s_grng_free, (size_t)nc * sizeof *f);
                if (!f) { e->n_ranges = 0; return 0; }
                s_grng_free = f; s_grng_cap = nc;
            }
            e->rng = ++s_grng_n;
        }
    }
    eng_geom_rng* r = &s_grng[e->rng - 1u];
    e->n_ranges = (u8)nr;
    memcpy(r->rloc, rloc, nr); memcpy(r->roff, roff, nr * 4u); memcpy(r->rlen, rlen, nr * 4u);
    return 1;
}
static void eng_geom_drop_ranges(eng_geom_entry* e)
{
    if (e->rng) s_grng_free[s_grng_nfree++] = e->rng;
    e->rng = 0; e->n_ranges = 0;
}
static eng_geom_entry* s_geom;          /* ENG_GEOM_SETS * ENG_GEOM_WAYS */
/* Each way's key (0: empty) and last frame, apart from the entries: a lookup
 * and a victim search read one 64-byte line per set instead of up to four
 * ~230-byte entries of a 14 MB table, nearly all of them cold. eng_geom_sync
 * keeps it in step with the entry's key, state and frame. */
typedef struct { u64 tag; u32 frame, pad; } eng_geom_head;
static eng_geom_head* s_geom_head;
static inline void eng_geom_sync(const eng_geom_entry* e)
{
    eng_geom_head* h = &s_geom_head[e - s_geom];
    h->tag = e->state ? e->key : 0;
    h->frame = e->frame;
}
/* The way a new key takes: the first empty one, else the least recently drawn. */
static inline u32 eng_geom_victim(const eng_geom_head* hs)
{
    u32 v = 0;
    for (u32 w = 0; w < ENG_GEOM_WAYS; w++) {
        if (!hs[w].tag) return w;
        if (hs[w].frame < hs[v].frame) v = w;
    }
    return v;
}
static u64 s_geom_bytes, s_geom_sweep_frame, s_geom_swept;
static u64 s_geom_hits, s_geom_misses, s_geom_uncached;
static u64 s_geom_miss_new, s_geom_miss_changed, s_geom_miss_promote, s_geom_miss_nocontent, s_geom_miss_bytes;
static int s_geom_on = -1;

static int eng_vb_type_ok(u32 type);
/* The layout's vertex attributes as the keys know them, hashed into h: per slot
 * the attribute, its format and offset registers and its four default words
 * (all zero: the hardware default), read straight from the register file and
 * hashed in one go. Each key used to decode every attribute and its default
 * (rsx_dsp_get_vertex_attr, rsx_dsp_vertex_default) and hash them one by one.
 * With `streamed_no_default` (the vertex block key), an attribute with a
 * stream the decoder reads leaves its default out: a per-object constant
 * colour in it does not make the streamed attributes another block. */
static u64 eng_attr_hash(const rsx_vertex_layout_plan* layout, int streamed_no_default, u64 h)
{
    u32 w[RSX_DSP_NUM_VERTEX_ATTR * 7];
    u32 n = 0;
    for (u32 slot = 0; slot < layout->count && slot < RSX_DSP_NUM_VERTEX_ATTR; slot++) {
        const u32 a = layout->attrs[slot] & (RSX_DSP_NUM_VERTEX_ATTR - 1u);
        const u32 fmt = rsx_dsp_reg(&g.rsx, 0x1740u + a * 4u), off = rsx_dsp_reg(&g.rsx, 0x1680u + a * 4u);
        const u32 type = fmt & 7u, size = (fmt >> 4) & 0xFu;
        const int def = !streamed_no_default || !type || !size || !eng_vb_type_ok(type);
        w[n++] = a; w[n++] = fmt; w[n++] = off;
        for (u32 k = 0; k < 4; k++) w[n++] = def ? rsx_dsp_reg(&g.rsx, 0x1C00u + a * 16u + k * 4u) : 0u;
    }
    return eng_hash_bytes(w, (size_t)n * 4u, h);
}

static u64 eng_geom_key(const rsx_vertex_layout_plan* layout, u32 prim, int rebuild)
{
    if (dc.inl) return 0;                   /* the FIFO stream is the data */
    u32 hdr[6] = { prim, (u32)rebuild, layout->mask, layout->stride,
                   rsx_dsp_vertex_data_base_offset(&g.rsx), rsx_dsp_reg(&g.rsx, 0x1FC0) };
    u64 h = eng_attr_hash(layout, 0, eng_hash_bytes(hdr, sizeof hdr, 0x6E67656F6Dull));
    h = eng_hash_bytes(dc.arr, (size_t)dc.n_arr * sizeof dc.arr[0], h ^ dc.n_arr);
    if (dc.n_idx) {
        rsx_dsp_index_array ia; memset(&ia, 0, sizeof ia);
        rsx_dsp_get_index_array(&g.rsx, &ia);
        const u32 ix[6] = { ia.offset, ia.location, ia.is_u32,
                            rsx_dsp_vertex_data_base_index(&g.rsx),
                            (u32)rsx_dsp_restart_index_enabled(&g.rsx, ia.is_u32),
                            rsx_dsp_restart_index(&g.rsx) };
        h = eng_hash_bytes(ix, sizeof ix, h);
        h = eng_hash_bytes(dc.idx, (size_t)dc.n_idx * sizeof dc.idx[0], h ^ dc.n_idx);
    }
    return h | 1u;
}

/* The raw bytes behind a draw: its index runs, then the given vertex ranges.
 * 0 = some range is not readable (never cached). */
/* The index runs' hash on its own, as eng_geom_content starts it (0 =
 * unreadable). The title rewrites its index buffers every frame, so a draw's
 * index pages are nearly always "written" while its vertices are not:
 * comparing this alone saves hashing the vertex ranges. */
static u64 s_geom_last_ih;
static u64 eng_geom_icontent(void)
{
    u64 h = 0x636F6E74656E74ull;
    rsx_dsp_index_array ia;
    rsx_dsp_get_index_array(&g.rsx, &ia);
    const u32 esz = ia.is_u32 ? 4u : 2u;
    const u32 loc = ia.location ? RSX_LOCATION_MAIN : RSX_LOCATION_LOCAL;
    for (u32 b = 0; b < dc.n_idx; b++) {
        if (!dc.idx[b].count) continue;
        const u64 start = (u64)ia.offset + (u64)dc.idx[b].first * esz;
        const u64 bytes = (u64)dc.idx[b].count * esz;
        if (start + bytes > 0x100000000ull) return 0;
        const u8* p = eng_guest_ptr(NULL, loc, (u32)start, (u32)bytes);
        if (!p) return 0;
        h = bytes >= 256 ? eng_hash_long(p, (size_t)bytes, h) : eng_hash_bytes(p, (size_t)bytes, h);
    }
    return h | 1u;
}

static u64 eng_geom_content(u32 n_ranges, const u8* rloc, const u32* roff, const u32* rlen)
{
    u64 h = 0x636F6E74656E74ull;
    s_geom_last_ih = 0;
    if (dc.n_idx) {
        rsx_dsp_index_array ia;
        rsx_dsp_get_index_array(&g.rsx, &ia);
        const u32 esz = ia.is_u32 ? 4u : 2u;
        const u32 loc = ia.location ? RSX_LOCATION_MAIN : RSX_LOCATION_LOCAL;
        for (u32 b = 0; b < dc.n_idx; b++) {
            if (!dc.idx[b].count) continue;
            const u64 start = (u64)ia.offset + (u64)dc.idx[b].first * esz;
            const u64 bytes = (u64)dc.idx[b].count * esz;
            if (start + bytes > 0x100000000ull) return 0;
            const u8* p = eng_guest_ptr(NULL, loc, (u32)start, (u32)bytes);
            if (!p) return 0;
            h = bytes >= 256 ? eng_hash_long(p, (size_t)bytes, h) : eng_hash_bytes(p, (size_t)bytes, h);
        }
        s_geom_last_ih = h | 1u;
    }
    for (u32 i = 0; i < n_ranges; i++) {
        const u8* p = eng_guest_ptr(NULL, rloc[i], roff[i], rlen[i]);
        if (!p) return 0;
        h = rlen[i] >= 256 ? eng_hash_long(p, rlen[i], h) : eng_hash_bytes(p, rlen[i], h);
    }
    return h | 1u;
}

/* The entry's vertex ranges alone unwritten since it was last checked. */
static int eng_geom_vunwritten(const eng_geom_entry* e)
{
    if (!e->ww_epoch || !rsx_ww_on()) return 0;
    if (!e->rng) return 0;
    const eng_geom_rng* r = eng_geom_r(e);
    for (u32 i = 0; i < e->n_ranges; i++) {
        const u8* p = eng_guest_ptr(NULL, r->rloc[i], r->roff[i], r->rlen[i]);
        if (!p || rsx_ww_written_since(p, r->rlen[i], e->ww_epoch)) return 0;
    }
    return 1;
}

/* The draw's index runs and the entry's vertex ranges all unwritten since
 * the entry was last checked (rsx_writewatch.h): its content is unchanged
 * without hashing a byte. 0 = cannot tell, hash it. */
static int eng_geom_unwritten(eng_geom_entry* e)
{
    if (!e->ww_epoch || !rsx_ww_on()) return 0;
    /* Writes are stamped once per poll: checked clean in this very epoch,
     * nothing can have been written since. Most hits are draws the frame
     * before already validated, and the range walk below (a pointer resolve
     * and a page scan per range, all cold memory) was ~30% of a draw. */
    const u32 now = rsx_ww_epoch();
    if (e->ww_epoch == now) return 1;
    if (dc.n_idx) {
        rsx_dsp_index_array ia;
        rsx_dsp_get_index_array(&g.rsx, &ia);
        const u32 esz = ia.is_u32 ? 4u : 2u;
        const u32 loc = ia.location ? RSX_LOCATION_MAIN : RSX_LOCATION_LOCAL;
        for (u32 b = 0; b < dc.n_idx; b++) {
            if (!dc.idx[b].count) continue;
            const u64 start = (u64)ia.offset + (u64)dc.idx[b].first * esz;
            const u64 bytes = (u64)dc.idx[b].count * esz;
            if (start + bytes > 0x100000000ull) return 0;
            const u8* p = eng_guest_ptr(NULL, loc, (u32)start, (u32)bytes);
            if (!p || rsx_ww_written_since(p, (u32)bytes, e->ww_epoch)) return 0;
        }
    }
    if (!e->rng) return 0;
    const eng_geom_rng* r = eng_geom_r(e);
    for (u32 i = 0; i < e->n_ranges; i++) {
        const u8* p = eng_guest_ptr(NULL, r->rloc[i], r->roff[i], r->rlen[i]);
        if (!p || rsx_ww_written_since(p, r->rlen[i], e->ww_epoch)) return 0;
    }
    e->ww_epoch = now;
    return 1;
}

/* The vertex byte ranges the last dc_fetch read, overlapping ranges of one
 * location merged (interleaved attributes share one). 0 = not describable. */
static u32 eng_geom_ranges(u8* rloc, u32* roff, u32* rlen)
{
    u32 n = 0;
    const rsx_vertex_fetch_plan* fp = &dc.fetch_plan;
    for (u32 slot = 0; slot < dc.layout.count; slot++) {
        const rsx_vertex_fetch_attr* f = &fp->attr[dc.layout.attrs[slot]];
        if (!f->desc.type || !f->desc.size) continue;       /* constant default */
        if (!f->stable_base) return 0;
        const u64 off = (u64)fp->base_offset + f->desc.offset + (u64)f->stable_first * f->stride;
        const u64 len = (u64)(f->stable_last - f->stable_first) * f->stride + f->elem_size;
        if (off + len > 0x100000000ull) return 0;
        u32 i = 0;
        for (; i < n; i++) {
            if (rloc[i] != (u8)f->desc.location) continue;
            const u64 lo = roff[i], hi = (u64)roff[i] + rlen[i];
            if (off > hi || off + len < lo) continue;
            const u64 nlo = off < lo ? off : lo, nhi = off + len > hi ? off + len : hi;
            roff[i] = (u32)nlo; rlen[i] = (u32)(nhi - nlo);
            break;
        }
        if (i == n) {
            if (n == ENG_GEOM_RANGES) return 0;
            rloc[n] = (u8)f->desc.location; roff[n] = (u32)off; rlen[n] = (u32)len; n++;
        }
    }
    return n ? n : 0;
}

/* Convert this draw's vertices and build its indices (the uncached path).
 * Returns 0, or the ENG_DROP code of why the draw cannot be drawn. */
static int eng_geom_build(const rsx_vertex_layout_plan* layout, u32 prim, int rebuild, eng_geom* o)
{
    dc_fetch(layout, rebuild);
    if (!dc.n_verts || !dc.fetch_ok) return dc.n_verts ? 3 : 2;
    int indexed = 0;
    u32 n_draw = dc.n_source_refs;
    if (rebuild) {
        if (!eng_topology_rebuild(prim, dc.refs_remapped, &indexed)) return 4;
        n_draw = indexed
            ? rsx_draw_engine_topology_index_count(prim, dc.n_source_refs, dc.cuts, dc.n_cuts)
            : dc.n_source_refs - dc.n_source_refs % 3u;
    }
    if (!n_draw) return 5;
    if (indexed) {
        if (!dc_reserve_indices(n_draw)) return 5;
        rsx_draw_engine_write_topology_indices(
            prim, dc.n_source_refs, dc.cuts, dc.n_cuts,
            dc.refs_remapped ? dc.ref_remap.occurrence_to_unique : NULL, g.indices);
    }
    o->gpu = 0;
    o->verts = dc.verts;
    o->indices = indexed ? g.indices : NULL;
    o->n_upload = indexed ? dc.n_verts : n_draw;
    o->n_draw = n_draw;
    return 0;
}

static void eng_geom_free(eng_geom_entry* e)
{
    s_geom_bytes -= e->held;
    e->held = 0;
    if (e->gpu && g.be && g.be->geom_release) g.be->geom_release(g.be->user, e->gpu);
    e->gpu = 0;
    free(e->verts); free(e->indices);
    e->verts = NULL; e->indices = NULL; e->vbytes = 0; e->n_draw = 0; e->indexed = 0;
    eng_geom_drop_ranges(e);
}

/* ---- vertex blocks -------------------------------------------------------
 * The route of an indexed draw whose full key missed. A Crack in Time culls
 * on the SPU and writes each mesh's surviving indices into a ring every
 * frame, so while the camera moves most draws arrive with new index bytes at
 * a new offset over the very same vertices -- and the key above, which
 * covers both, missed for over half the draws of a frame (Krell, running:
 * ~1100 of ~2000), each converted from scratch. A block is keyed by the
 * vertex streams alone and holds every vertex of the element span its draws
 * have referenced, converted once and kept on the GPU; a draw then only reads
 * its indices and rebases them onto the block. The vertex bytes a draw uses
 * are checked against the write watch; a block whose bytes were written is
 * converted again.
 *
 * Every draw a block can take goes this way first, before any full key: a
 * full-key entry is made only at a draw's third sighting, converting the
 * whole draw again, and the culled meshes' keys rarely come back, so in A
 * Crack in Time that was ~160 whole conversions a frame (the heaviest frames'
 * share) and ~110 MB more held, against a full-key hit's saving of one index
 * pass. RSX_ENG_VBLOCK=0 turns blocks off; =1 tries the full key first, as
 * before (blocks only for its misses). */
#define ENG_VB_SETS     4096u
#define ENG_VB_WAYS     4u
#define ENG_VB_MAX_SPAN (1u << 18)
#define ENG_VB_BUDGET   (96ull << 20)
/* content/checked: with no write watch (macOS), the block's vertex bytes are
 * hashed when it is built and compared again at most once a frame -- the
 * rule textures follow -- instead of the watch's "written since". */
/* ok_*: with the write watch, the elements [ok_lo, ok_hi] last found unwritten
 * since `epoch`, in poll epoch ok_epoch (eng_vb_clean). */
typedef struct { u64 key; u32 lo, hi, gpu, epoch, frame, bytes; u8* cpu; u64 content; u32 checked;
                 u32 ok_epoch, ok_lo, ok_hi; } eng_vb_entry;
static eng_vb_entry* s_vb;
static int s_vb_on = -1;
static u32* s_vb_occ; static u32 s_vb_occ_cap;
static u8* s_vb_verts; static u64 s_vb_verts_cap;
static rsx_vertex_ref* s_vb_refs; static u32 s_vb_refs_cap;
static u64 s_vb_held, s_vb_sweep_frame;
static u64 s_vbst[5];   /* RSX_ENG_STATS: eligible, scan, ranges+content, block, sightings */
static u64 s_vb_hits, s_vb_builds, s_vb_grows, s_vb_dirty, s_vb_fallback, s_vb_conv_bytes;

static int eng_vb_eligible(const rsx_vertex_layout_plan* layout, int rebuild)
{
    if (s_vb_on < 0) {
        const char* e = getenv("RSX_ENG_VBLOCK");
        /* 2: blocks first (the default), 1: full key first. */
        s_vb_on = !(e && *e == '0') && g.be->draw_cached_vi && g.be->geom_upload && g.be->geom_release;
        if (s_vb_on && !(e && *e == '1')) s_vb_on = 2;
        if (s_vb_on) s_vb = (eng_vb_entry*)calloc(ENG_VB_SETS * ENG_VB_WAYS, sizeof *s_vb);
        if (!s_vb) s_vb_on = 0;
    }
    if (!s_vb_on || dc.inl || !dc.n_idx || dc.n_arr || !rebuild || !layout->stride || !layout->count) return 0;
    for (u32 slot = 0; slot < layout->count; slot++) {
        const u32 a = layout->attrs[slot];
        if (a >= RSX_DSP_NUM_VERTEX_ATTR) continue;
        const u32 fmt = rsx_dsp_reg(&g.rsx, 0x1740u + a * 4u);   /* rsx_dsp_get_vertex_attr's fields */
        if ((fmt & 7u) && ((fmt >> 4) & 0xFu) && (fmt >> 16) > 1u) return 0;   /* instanced: elements are not indices */
    }
    return 1;
}

/* The draw's indices as vertex elements into s_vb_occ, restart cuts into
 * dc.cuts, and the span they cover. 0 = not readable here. */
static u32 eng_vb_scan(u32* out_lo, u32* out_hi)
{
    const u32 base_index = rsx_dsp_vertex_data_base_index(&g.rsx);
    rsx_dsp_index_array ia;
    rsx_dsp_get_index_array(&g.rsx, &ia);
    const u32 esz = ia.is_u32 ? 4u : 2u;
    const int restart_en = rsx_dsp_restart_index_enabled(&g.rsx, ia.is_u32);
    const u32 restart_val = rsx_dsp_restart_index(&g.rsx);
    const u32 ia_loc = ia.location ? RSX_LOCATION_MAIN : RSX_LOCATION_LOCAL;
    u64 total = 0;
    for (u32 b = 0; b < dc.n_idx; b++) total += dc.idx[b].count;
    if (!total || total > 0x4000000u) return 0;
    if (total > s_vb_occ_cap) {
        u32 next = s_vb_occ_cap ? s_vb_occ_cap : 4096u;
        while (next < total) next *= 2u;
        u32* p = (u32*)realloc(s_vb_occ, (size_t)next * 4u);
        if (!p) return 0;
        s_vb_occ = p; s_vb_occ_cap = next;
    }
    u32 n = 0, lo = 0xFFFFFFFFu, hi = 0;
    dc.n_cuts = 0;
    for (u32 b = 0; b < dc.n_idx; b++) {
        const u32 count = dc.idx[b].count;
        if (!count) continue;
        const u64 start = (u64)ia.offset + (u64)dc.idx[b].first * esz;
        const u64 bytes = (u64)count * esz;
        if (start + bytes > 0x100000000ull) return 0;
        const u8* p = eng_guest_ptr(NULL, ia_loc, (u32)start, (u32)bytes);
        if (!p) return 0;
        /* Rust: perihelion-runtime rsx::index::scan converts the run up to the next
         * restart index (or its end); the restart index itself is a cut here. */
        u32 i = 0;
        while (i < count) {
            const u32 k = rsx_index_scan(p + (size_t)i * esz, count - i, esz, base_index,
                                         restart_en, restart_val, s_vb_occ + n, &lo, &hi);
            n += k; i += k;
            if (i < count) {
                if (!rsx_restart_cut_push(&dc.cuts, &dc.n_cuts, &dc.cap_cuts, n)) return 0;
                i++;
            }
        }
    }
    *out_lo = lo; *out_hi = hi;
    return n;
}

/* A triangle list of 16-bit indices in one run (its batches back to back), with
 * no restart index and no base index that carries past the 20-bit vertex index:
 * the GPU draws its indices as the guest wrote them (draw_cached_vi16, the base
 * index in the base vertex), so this pass only finds the elements they span
 * [*a, *b] and writes nothing; eng_vb_scan converted and stored every index,
 * and the backend copied them all again. The span is kept per index buffer
 * while the write watch sees no write to it (rsx_index_bounds16_kept): the
 * same meshes are drawn every frame. Returns the index count with the
 * indices at *be, or 0: take eng_vb_scan. */
static u32 eng_vb_span16(u32 prim, u32* a, u32* b, const u8** be)
{
    if (prim != RSX_PRIMITIVE_TRIANGLES || !g.be->draw_cached_vi16 || !dc.n_idx) return 0;
    rsx_dsp_index_array ia;
    rsx_dsp_get_index_array(&g.rsx, &ia);
    if (ia.is_u32) return 0;
    u64 n = 0;
    for (u32 i = 0; i < dc.n_idx; i++) {
        if ((u64)dc.idx[i].first != dc.idx[0].first + n) return 0;
        n += dc.idx[i].count;
    }
    if (!n || n > 0x4000000u) return 0;
    const u64 start = (u64)ia.offset + (u64)dc.idx[0].first * 2u;
    if (start + n * 2u > 0x100000000ull) return 0;
    const u8* p = eng_guest_ptr(NULL, ia.location ? RSX_LOCATION_MAIN : RSX_LOCATION_LOCAL,
                                (u32)start, (u32)(n * 2u));
    u32 lo = 0, hi = 0;
    if (!p || !rsx_index_bounds16_kept(p, (u32)n, rsx_dsp_restart_index_enabled(&g.rsx, 0),
                                  rsx_dsp_restart_index(&g.rsx), &lo, &hi))
        return 0;
    /* 0xFFFF as a 16-bit index is the host's own restart value (Metal restarts on it
     * whatever the pipeline says): such a draw keeps 32-bit indices. */
    if (hi == 0xFFFFu) return 0;
    const u32 base = rsx_dsp_vertex_data_base_index(&g.rsx);
    if ((u64)hi + base > 0xFFFFFu) return 0;
    dc.n_cuts = 0;
    *a = lo + base; *b = hi + base; *be = p;
    return (u32)n;
}

static int eng_vb_type_ok(u32 type) { return type >= RSX_VTX_TYPE_SNORM16 && type <= RSX_VTX_TYPE_UINT8; }

static u64 eng_vb_key(const rsx_vertex_layout_plan* layout)
{
    const u32 hdr[4] = { layout->mask, layout->stride, rsx_dsp_vertex_data_base_offset(&g.rsx), layout->count };
    return eng_attr_hash(layout, 1, eng_hash_bytes(hdr, sizeof hdr, 0x76626C6F636Bull)) | 1u;
}

/* The vertex byte ranges elements [a, b] read, merged as eng_geom_ranges
 * merges them (the same ranges, so the same content hash). With `epoch`,
 * also: none of them written since. 0 = unreadable, or written. */
static u32 eng_vb_ranges(const rsx_vertex_layout_plan* layout, u32 a, u32 b,
                         u8* rloc, u32* roff, u32* rlen, int check, u32 epoch)
{
    u32 n = 0;
    const u32 base = rsx_dsp_vertex_data_base_offset(&g.rsx);
    for (u32 slot = 0; slot < layout->count; slot++) {
        /* rsx_dsp_get_vertex_attr's fields, straight from the registers. */
        const u32 at = layout->attrs[slot] & (RSX_DSP_NUM_VERTEX_ATTR - 1u);
        const u32 fmt = rsx_dsp_reg(&g.rsx, 0x1740u + at * 4u), ofs = rsx_dsp_reg(&g.rsx, 0x1680u + at * 4u);
        const struct { u32 type, size, stride, offset, location; } d =
            { fmt & 7u, (fmt >> 4) & 0xFu, (fmt >> 8) & 0xFFu, ofs & 0x7FFFFFFFu, ofs >> 31 };
        if (!d.type || !d.size) continue;
        const u32 esz = rsx_vertex_attrib_size(d.type, d.size);
        const u32 stride = d.stride;                 /* 0: every vertex reads the one element */
        const u64 off = (u64)base + d.offset + (u64)a * stride;
        const u64 len = (u64)(b - a) * stride + esz;
        if (!esz || off + len > 0x100000000ull) return 0;
        const u8* p = eng_guest_ptr(NULL, d.location, (u32)off, (u32)len);
        if (!p) return 0;
        if (check && rsx_ww_written_since(p, (u32)len, epoch)) return 0;
        u32 i = 0;
        for (; i < n; i++) {
            if (rloc[i] != (u8)d.location) continue;
            const u64 rlo = roff[i], rhi = (u64)roff[i] + rlen[i];
            if (off > rhi || off + len < rlo) continue;
            const u64 nlo = off < rlo ? off : rlo, nhi = off + len > rhi ? off + len : rhi;
            roff[i] = (u32)nlo; rlen[i] = (u32)(nhi - nlo);
            break;
        }
        if (i == n) {
            if (n == ENG_GEOM_RANGES) return 0;
            rloc[n] = (u8)d.location; roff[n] = (u32)off; rlen[n] = (u32)len; n++;
        }
    }
    return n;
}

/* The vertex bytes of the n ranges, as one hash (no index bytes: a block
 * outlives the draws whose indices it served). */
static u64 eng_vb_content(u32 n, const u8* rloc, const u32* roff, const u32* rlen)
{
    u64 h = 0x76626C6B636E74ull;
    for (u32 i = 0; i < n; i++) {
        const u8* p = eng_guest_ptr(NULL, rloc[i], roff[i], rlen[i]);
        if (!p) return 0;
        h = eng_hash_long(p, rlen[i], h ^ ((u64)rloc[i] << 32 | roff[i]));
    }
    return h | 1u;
}

/* No write watch: is the whole block [lo, hi] still what it was built from?
 * Hashed at most once a frame. */
static int eng_vb_unchanged(const rsx_vertex_layout_plan* layout, eng_vb_entry* e)
{
    if (e->checked == g.frames + 1u) return 1;
    u8 rloc[ENG_GEOM_RANGES]; u32 roff[ENG_GEOM_RANGES], rlen[ENG_GEOM_RANGES];
    const u32 n = eng_vb_ranges(layout, e->lo, e->hi, rloc, roff, rlen, 0, 0);
    if (!n || eng_vb_content(n, rloc, roff, rlen) != e->content) return 0;
    e->checked = g.frames + 1u;
    return 1;
}

/* With the write watch: are elements [a, b] of block e unwritten since it was
 * built? A span already found so in this very poll epoch is not walked again
 * (writes are stamped once per poll, as eng_geom_unwritten relies on): a
 * frame's many draws of one block share one walk of its attribute ranges. */
/* nr > 0: the caller already has [a, b]'s merged ranges (eng_vb_ranges), whose
 * bytes are the same as the per-attribute ones it would check. */
static int eng_vb_clean(const rsx_vertex_layout_plan* layout, eng_vb_entry* e, u32 a, u32 b,
                        u32 nr, const u8* rl, const u32* ro, const u32* rn)
{
    const u32 now = rsx_ww_epoch();
    if (e->ok_epoch == now && e->ok_lo <= a && b <= e->ok_hi) return 1;
    if (nr) {
        for (u32 i = 0; i < nr; i++) {
            const u8* p = eng_guest_ptr(NULL, rl[i], ro[i], rn[i]);
            if (!p || rsx_ww_written_since(p, rn[i], e->epoch)) return 0;
        }
    } else {
        u8 rloc[ENG_GEOM_RANGES]; u32 roff[ENG_GEOM_RANGES], rlen[ENG_GEOM_RANGES];
        if (!eng_vb_ranges(layout, a, b, rloc, roff, rlen, 1, e->epoch)) return 0;
    }
    if (e->ok_epoch == now && a <= e->ok_hi + 1u && e->ok_lo <= b + 1u) {   /* overlapping or touching: one span */
        if (a < e->ok_lo) e->ok_lo = a;
        if (b > e->ok_hi) e->ok_hi = b;
    } else {
        e->ok_epoch = now; e->ok_lo = a; e->ok_hi = b;
    }
    return 1;
}

static void eng_vb_drop(eng_vb_entry* e)
{
    if (e->gpu) g.be->geom_release(g.be->user, e->gpu);
    s_vb_held -= e->bytes;
    free(e->cpu); e->cpu = NULL;
    e->gpu = 0; e->bytes = 0; e->key = 0;
}

/* Every vertex of elements [lo, hi] into s_vb_verts. */
static int eng_vb_convert(const rsx_vertex_layout_plan* layout, u32 lo, u32 hi)
{
    const u32 nv = hi - lo + 1u;
    if (nv > s_vb_refs_cap) {
        u32 next = s_vb_refs_cap ? s_vb_refs_cap : 4096u;
        while (next < nv) next *= 2u;
        rsx_vertex_ref* r = (rsx_vertex_ref*)realloc(s_vb_refs, (size_t)next * sizeof *r);
        if (!r) return 0;
        s_vb_refs = r; s_vb_refs_cap = next;
    }
    for (u32 i = 0; i < nv; i++) { s_vb_refs[i].vertex_id = lo + i; s_vb_refs[i].base_index = 0; }
    const u64 bytes = (u64)nv * layout->stride;
    if (bytes > s_vb_verts_cap) {
        u64 next = s_vb_verts_cap ? s_vb_verts_cap : (1u << 20);
        while (next < bytes) next *= 2u;
        u8* v = (u8*)realloc(s_vb_verts, (size_t)next);
        if (!v) return 0;
        s_vb_verts = v; s_vb_verts_cap = next;
    }
    static rsx_vertex_fetch_plan plan;
    rsx_vertex_fetch_plan_init(&plan, &g.rsx, layout, eng_guest_ptr, NULL);
    rsx_vertex_fetch_plan_prepare(&plan, s_vb_refs, nv);
    return rsx_vertex_fetch_many(&plan, s_vb_refs, nv, s_vb_verts);
}

/* 0 = drawn from a block (o filled), > 0 the ENG_DROP code, -1 = not here:
 * the caller converts it the ordinary way. s_vb_occ / dc.cuts hold the
 * draw's elements and cuts (eng_vb_scan). */
static int eng_vb_get(const rsx_vertex_layout_plan* layout, u32 prim, u32 n_occ, u32 a, u32 b,
                      const u8* be16, u32 nr_ab, const u8* rl_ab, const u32* ro_ab, const u32* rn_ab,
                      eng_geom* o)
{
    const u64 key = eng_vb_key(layout);
    eng_vb_entry* set = s_vb + (size_t)(key & (ENG_VB_SETS - 1u)) * ENG_VB_WAYS;
    eng_vb_entry* e = NULL;
    for (u32 w = 0; w < ENG_VB_WAYS; w++) if (set[w].key == key) { e = &set[w]; break; }
    /* Backend refused an async upload or evicted/reset the block: drop the dead
     * handle so this draw rebuilds and re-uploads (or falls back to draw()). */
    if (e && e->gpu && g.be->geom_failed && g.be->geom_failed(g.be->user, e->gpu)) {
        eng_vb_drop(e);
        e = NULL;
    }
    u8 rloc[ENG_GEOM_RANGES]; u32 roff[ENG_GEOM_RANGES], rlen[ENG_GEOM_RANGES];
    int hit = e && e->lo <= a && b <= e->hi &&
              (rsx_ww_on() ? eng_vb_clean(layout, e, a, b, nr_ab, rl_ab, ro_ab, rn_ab) : eng_vb_unchanged(layout, e));
    if (hit && eng_verify(4) && e->cpu && eng_vb_convert(layout, a, b)) {
        const u32 st = layout->stride, nb = (b - a + 1u) * st;
        if (memcmp(e->cpu + (size_t)(a - e->lo) * st, s_vb_verts, nb) != 0) {
            u32 first = 0; while (first < nb && e->cpu[(size_t)(a - e->lo) * st + first] == s_vb_verts[first]) first++;
            if (eng_verify_say("vb"))
                fprintf(stderr, "[verify] vertex block %016llX [%u,%u] reused for [%u,%u]: vertex %u slot %u differs from a fresh conversion (frame %u, epoch %u)%c",
                        (unsigned long long)key, e->lo, e->hi, a, b, a + first / st, (first % st) / 16u, g.frames, e->epoch, 10);
            hit = 0;
        }
    }
    if (hit)
        s_vb_hits++;
    else {
        u32 lo = a, hi = b;
        if (e) {
            const u32 ulo = e->lo < a ? e->lo : a, uhi = e->hi > b ? e->hi : b;
            if (uhi - ulo < ENG_VB_MAX_SPAN) { lo = ulo; hi = uhi; }
            if (e->lo <= a && b <= e->hi) s_vb_dirty++; else s_vb_grows++;
        }
        if (hi - lo >= ENG_VB_MAX_SPAN) return -1;
        const u32 now = rsx_ww_epoch();
        const u32 nr = eng_vb_ranges(layout, lo, hi, rloc, roff, rlen, 0, 0);
        if (!nr) return -1;
        const u64 content = rsx_ww_on() ? 0 : eng_vb_content(nr, rloc, roff, rlen);
        if (!rsx_ww_on() && !content) return -1;
        if (!eng_vb_convert(layout, lo, hi)) return -1;
        const u32 vbytes = (hi - lo + 1u) * layout->stride;
        u32 cls = 256u; while (cls < vbytes && cls < 0x80000000u) cls <<= 1;   /* what the heap rounds it to */
        /* Over budget: let go of the blocks no frame has used lately. */
        if (s_vb_held + cls > ENG_VB_BUDGET && s_vb_sweep_frame != g.frames) {
            s_vb_sweep_frame = g.frames;
            for (u32 i = 0; i < ENG_VB_SETS * ENG_VB_WAYS; i++)
                if (s_vb[i].key && s_vb[i].frame + 60u < g.frames && &s_vb[i] != e) eng_vb_drop(&s_vb[i]);
        }
        if (s_vb_held + cls > ENG_VB_BUDGET) return -1;
        const u32 gpu = g.be->geom_upload(g.be->user, s_vb_verts, vbytes, NULL, 0);
        if (!gpu) return -1;
        if (!e) {
            e = &set[0];
            for (u32 w = 0; w < ENG_VB_WAYS; w++) {
                if (!set[w].key) { e = &set[w]; break; }
                if (set[w].frame < e->frame) e = &set[w];
            }
        }
        if (e->key) eng_vb_drop(e);
        e->key = key; e->lo = lo; e->hi = hi; e->gpu = gpu; e->epoch = now; e->bytes = cls;
        e->content = content; e->checked = g.frames + 1u;
        e->ok_epoch = now; e->ok_lo = lo; e->ok_hi = hi;
        if (eng_verify(4)) { e->cpu = (u8*)malloc(vbytes); if (e->cpu) memcpy(e->cpu, s_vb_verts, vbytes); }
        s_vb_held += cls;
        s_vb_builds++; s_vb_conv_bytes += vbytes;
    }
    e->frame = g.frames;

    /* The indices stay elements: the draw's base vertex takes the block's
     * first element off on the GPU. */
    const u32 n_draw = rsx_draw_engine_topology_index_count(prim, n_occ, dc.cuts, dc.n_cuts);
    if (!n_draw) return 5;
    if (be16) { o->indices = NULL; o->be16 = be16; }                 /* the guest's own (eng_vb_span16) */
    else if (prim == RSX_PRIMITIVE_TRIANGLES) o->indices = s_vb_occ;  /* already the list */
    else {
        if (!dc_reserve_indices(n_draw)) return 5;
        rsx_draw_engine_write_topology_indices(prim, n_occ, dc.cuts, dc.n_cuts, s_vb_occ, g.indices);
        o->indices = g.indices;
    }
    o->verts = NULL;
    o->n_upload = e->hi - e->lo + 1u;
    o->n_draw = n_draw;
    o->gpu = e->gpu;
    o->vb = 1;
    /* The guest's own indices are elements before the base index (no carry: eng_vb_span16). */
    o->vofs = (be16 ? (int)rsx_dsp_vertex_data_base_index(&g.rsx) : 0) - (int)e->lo;
    return 0;
}

/* Keys of draws that went the block way with no full-key entry (eng_geom_get):
 * the entry is made at a draw's second sighting, not its first. A Crack in
 * Time's culled meshes come with new index bytes at a new offset every frame,
 * so most block draws are a new key each frame, seen once (about 2,400 a
 * frame of 2,800): an entry each (its vertex ranges walked, a way of a set
 * taken from geometry that does come back) was wasted. Direct-mapped, one key
 * a slot; a key pushed out only takes one sighting more. */
#define ENG_SEEN_SLOTS 16384u
static u64* s_seen;
static int eng_seen_before(u64 key)
{
    if (!s_seen && !(s_seen = (u64*)calloc(ENG_SEEN_SLOTS, sizeof *s_seen))) return 1;
    u64* s = &s_seen[(key >> 32) & (ENG_SEEN_SLOTS - 1u)];
    if (*s == key) return 1;
    *s = key;
    return 0;
}

/* RSX_ENG_GEOM_CACHE=0 turns the cache off (every draw converted, as before). */
/* RSX_ENG_STATS: the fetch stage split -- layout plan, key, hit check, build. */
static u64 s_gstage[4];
static int eng_geom_get(const rsx_vertex_layout_plan* layout, u32 prim, int rebuild, eng_geom* o)
{
    u64 _gt = eng_rdtsc();
    o->vb = 0; o->gpu_indexed = 0; o->be16 = NULL;
    if (s_geom_on < 0) {
        const char* e = getenv("RSX_ENG_GEOM_CACHE");
        s_geom_on = !(e && *e == '0');
        if (s_geom_on) {
            s_geom = (eng_geom_entry*)calloc(ENG_GEOM_SETS * ENG_GEOM_WAYS, sizeof *s_geom);
            s_geom_head = (eng_geom_head*)calloc(ENG_GEOM_SETS * ENG_GEOM_WAYS, sizeof *s_geom_head);
        }
        if (!s_geom || !s_geom_head) { free(s_geom); free(s_geom_head); s_geom = NULL; s_geom_head = NULL; s_geom_on = 0; }
    }
    /* Blocks first (s_vb_on 2, eng_vb_*): no full key, no entry. A draw a block
     * cannot hold (too wide a span, over budget, unreadable) goes on below,
     * without trying a block again. */
    const int vb_first = s_geom_on && eng_vb_eligible(layout, rebuild) && s_vb_on == 2;
    if (vb_first) {
        u32 a = 0, b = 0;
        const u8* be16 = NULL;
        u32 n_occ = eng_vb_span16(prim, &a, &b, &be16);
        if (!n_occ) n_occ = eng_vb_scan(&a, &b);
        const int r = n_occ ? eng_vb_get(layout, prim, n_occ, a, b, be16, 0, NULL, NULL, NULL, o) : -1;
        if (r >= 0) { s_gstage[3] += eng_rdtsc() - _gt; return r; }
        if (n_occ) s_vb_fallback++;
        dc.n_cuts = 0;                      /* the build pushes its own */
    }
    const u64 key = s_geom_on ? eng_geom_key(layout, prim, rebuild) : 0;
    { const u64 n_ = eng_rdtsc(); s_gstage[1] += n_ - _gt; _gt = n_; }
    if (!key) { s_geom_uncached++; const int r_ = eng_geom_build(layout, prim, rebuild, o);
                s_gstage[3] += eng_rdtsc() - _gt; return r_; }

    const size_t si = (size_t)(key & (ENG_GEOM_SETS - 1u)) * ENG_GEOM_WAYS;
    eng_geom_entry* set = s_geom + si;
    const eng_geom_head* hs = s_geom_head + si;
    eng_geom_entry* e = NULL;
    for (u32 w = 0; w < ENG_GEOM_WAYS; w++) if (hs[w].tag == key) { e = &set[w]; break; }
    if (e && e->state == 2 && e->gpu && g.be->geom_failed && g.be->geom_failed(g.be->user, e->gpu)) {
        if (e->verts) {
            /* CPU copy still present: drop the dead GPU handle and keep drawing via draw(). */
            if (g.be->geom_release) g.be->geom_release(g.be->user, e->gpu);
            e->gpu = 0;
        } else {
            /* Direct-uploaded entry with no CPU copy: drop it and rebuild/re-upload below. */
            eng_geom_free(e);
            e->state = 1;
            eng_geom_sync(e);
            goto geom_miss;
        }
    }
    if (e && e->state == 2 && e->rng) {
        const eng_geom_rng* er = eng_geom_r(e);
        int same = eng_geom_unwritten(e);
        /* No write watch (macOS): an entry already matched by content this
         * frame is not hashed again for its next draws (a shadow pass and
         * the main pass, say) -- the once-a-frame rule textures follow. */
        if (!same && !rsx_ww_on() && e->checked == g.frames + 1u) {
            same = 1;
            /* RSX_ENG_VERIFY=2: still hash it, and say if the game rewrote it within the frame. */
            if (eng_verify(2) && eng_geom_content(e->n_ranges, er->rloc, er->roff, er->rlen) != e->content) {
                same = 0;
                if (eng_verify_say("geomframe"))
                    fprintf(stderr, "[verify] geometry key %016llX rewritten within frame %u after its check%c",
                            (unsigned long long)key, g.frames, 10);
            }
        } else if (same && eng_verify(2) &&
            eng_geom_content(e->n_ranges, er->rloc, er->roff, er->rlen) != e->content) {
            same = 0;
            if (eng_verify_say("geom"))
                fprintf(stderr, "[verify] geometry key %016llX (%u ranges, first %u:0x%08X +%u) changed with no write seen (frame %u)%c",
                        (unsigned long long)key, e->n_ranges, e->n_ranges ? er->rloc[0] : 0u,
                        e->n_ranges ? er->roff[0] : 0u, e->n_ranges ? er->rlen[0] : 0u, g.frames, 10);
        }
        if (same) s_geom_ww_skips++;
        else {
            const u32 ww_now = rsx_ww_on() ? rsx_ww_epoch() : 0u;
            if (e->icontent && dc.n_idx && !eng_verify(2) && eng_geom_vunwritten(e)) {
                same = eng_geom_icontent() == e->icontent;      /* only the indices can differ */
            } else {
                same = eng_geom_content(e->n_ranges, er->rloc, er->roff, er->rlen) == e->content;
                if (same) e->icontent = s_geom_last_ih;
            }
            if (same) { e->ww_epoch = ww_now; e->checked = g.frames + 1u; }
        }
        if (!same) goto geom_miss;
        e->frame = g.frames;
        eng_geom_sync(e);
        s_geom_hits++;
        s_gstage[2] += eng_rdtsc() - _gt;
        o->verts = e->verts; o->indices = e->indices;
        o->n_upload = e->n_upload; o->n_draw = e->n_draw;
        o->gpu = e->gpu;
        o->gpu_indexed = e->gpu && e->indexed && g.be->draw_cached;
        return 0;
    }

geom_miss:
    s_geom_misses++;
    { const u64 n_ = eng_rdtsc(); s_gstage[2] += n_ - _gt; _gt = n_; }
    u64 _vt = eng_rdtsc();
    #define VBST(i) do { const u64 n_ = eng_rdtsc(); s_vbst[i] += n_ - _vt; _vt = n_; } while (0)
    const int vb_ok = !vb_first && eng_vb_eligible(layout, rebuild);
    VBST(0);
    if (vb_ok) {
        u32 a = 0, b = 0;
        const u8* be16 = NULL;
        u32 n_occ = eng_vb_span16(prim, &a, &b, &be16);
        if (!n_occ) n_occ = eng_vb_scan(&a, &b);
        VBST(1);
        u8 rloc[ENG_GEOM_RANGES]; u32 roff[ENG_GEOM_RANGES], rlen[ENG_GEOM_RANGES];
        /* A key first seen here only goes into s_seen: its entry is made if it comes back. */
        const int once = !e && n_occ && !eng_seen_before(key);
        const u32 nr = (n_occ && !once) ? eng_vb_ranges(layout, a, b, rloc, roff, rlen, 0, 0) : 0;
        /* The full-key entry's sightings go on as on the ordinary route, and
         * a draw seen unchanged twice is still kept whole (a full-key hit
         * reads no index at all); everything before that is a block draw. */
        const u64 content = (e && nr) ? eng_geom_content(nr, rloc, roff, rlen) : 0;
        const int promote = e && e->state == 1 && content && e->content == content;
        VBST(2);
        const int r = (n_occ && !promote) ? eng_vb_get(layout, prim, n_occ, a, b, be16, nr, rloc, roff, rlen, o) : -1;
        VBST(3);
        if (r >= 0) {
            s_gstage[3] += eng_rdtsc() - _gt;
            if (r || !nr || (e && !content)) return r;
            if (!e) {
                e = &set[eng_geom_victim(hs)];
                if (e->state == 2) eng_geom_free(e);
                e->key = key; e->content = 0; e->icontent = 0; e->state = 1;
                s_geom_miss_new++;
            } else {
                if (e->state == 2) eng_geom_free(e);
                e->content = content; e->icontent = s_geom_last_ih; e->state = 1;
                s_geom_miss_changed++;
            }
            e->frame = g.frames;
            eng_geom_sync(e);
            e->ww_epoch = rsx_ww_on() ? rsx_ww_epoch() : 0u;
            VBST(4);
            return 0;
        }
        if (n_occ && !promote) s_vb_fallback++;
        dc.n_cuts = 0;                      /* the build pushes its own */
    }
    const int r = eng_geom_build(layout, prim, rebuild, o);
    s_gstage[3] += eng_rdtsc() - _gt;
    if (r) return r;
    u8 rloc[ENG_GEOM_RANGES]; u32 roff[ENG_GEOM_RANGES], rlen[ENG_GEOM_RANGES];
    const u32 nr = eng_geom_ranges(rloc, roff, rlen);
    const u32 ww_now = rsx_ww_on() ? rsx_ww_epoch() : 0u;
    s_geom_miss_bytes += (u64)o->n_upload * layout->stride;
    /* First sighting: remember the key only. Ring-buffered dynamic geometry
     * comes at a new address every frame and is never seen again, so hashing
     * it here was wasted; geometry that does come back is hashed on its
     * second sighting and stored on its third. */
    const u64 content = (e && nr) ? eng_geom_content(nr, rloc, roff, rlen) : 0;
    if (!nr || (e && !content)) { s_geom_miss_nocontent++; return 0; }
    if (!e) s_geom_miss_new++; else if (e->content != content) s_geom_miss_changed++; else s_geom_miss_promote++;

    if (!e) {                                   /* first sighting: remember it */
        e = &set[eng_geom_victim(hs)];
        if (e->state == 2) eng_geom_free(e);
        e->key = key; e->content = 0; e->icontent = 0; e->state = 1;   /* content: not hashed yet */
    } else if (e->content != content) {         /* the guest rewrote it (or: second sighting) */
        if (e->state == 2) eng_geom_free(e);
        e->content = content; e->icontent = s_geom_last_ih; e->state = 1;
    } else {                                    /* seen twice unchanged: keep it */
        e->icontent = s_geom_last_ih;
        const u32 vbytes = o->n_upload * layout->stride;
        const u64 need = (u64)vbytes + (o->indices ? (u64)o->n_draw * 4u : 0);
        /* Full: let go of what no draw has used for five seconds (at most
         * once a second). It used to stop storing anything new for the rest
         * of the session once the budget was reached. */
        if (s_geom_bytes + need > ENG_GEOM_BUDGET && s_geom_sweep_frame + 60u <= g.frames) {
            s_geom_sweep_frame = g.frames;
            for (u32 i = 0; i < ENG_GEOM_SETS * ENG_GEOM_WAYS; i++) {
                eng_geom_entry* x = &s_geom[i];
                if (x->state == 2 && x != e && x->frame + 300u < g.frames) { eng_geom_free(x); x->state = 0; eng_geom_sync(x); s_geom_swept++; }
            }
        }
        if (s_geom_bytes + need <= ENG_GEOM_BUDGET && vbytes) {
            /* Once on the GPU side too: every later draw of it copies nothing
             * (the upload copies it out -- the backend thread's record or the
             * geometry heap). When the backend draws such a block, it goes up
             * straight from this draw's conversion and no CPU copy is made;
             * kept, the copy was the steady private-memory climb of a long
             * session: +15 MB a minute toward the 384 MB budget, all duplicates. */
            const int direct = g.be->geom_upload && g.be->draw_cached;
            const u32 gpu = direct ? g.be->geom_upload(g.be->user, o->verts, vbytes, o->indices,
                                                       o->indices ? o->n_draw * 4u : 0u) : 0u;
            if (!gpu) {
                e->verts = (u8*)malloc(vbytes);
                e->indices = o->indices ? (u32*)malloc((size_t)o->n_draw * 4u) : NULL;
            }
            if (gpu || (e->verts && (!o->indices || e->indices))) {
                if (!gpu) {
                    memcpy(e->verts, o->verts, vbytes);
                    if (o->indices) memcpy(e->indices, o->indices, (size_t)o->n_draw * 4u);
                }
                e->vbytes = vbytes; e->n_upload = o->n_upload; e->n_draw = o->n_draw;
                e->indexed = o->indices != NULL;
                e->held = (u32)need;
                s_geom_bytes += need;
                e->state = 2;
                e->checked = g.frames + 1u;   /* just hashed (content) */
                /* No direct upload (no draw_cached, or it found no room): the
                 * CPU copy is what draws it, uploaded too when possible. */
                e->gpu = gpu ? gpu : (!direct && g.be->geom_upload)
                    ? g.be->geom_upload(g.be->user, e->verts, vbytes, e->indices,
                                        e->indices ? e->n_draw * 4u : 0u) : 0u;
            } else { free(e->verts); free(e->indices); e->verts = NULL; e->indices = NULL; }
        }
    }
    e->frame = g.frames;
    eng_geom_sync(e);
    e->ww_epoch = ww_now;
    /* A data entry's validity walks its ranges; a seen one's are taken again
     * from the draw that stores it. No slot for them: no data either. */
    if (e->state == 2 && !eng_geom_set_ranges(e, nr, rloc, roff, rlen)) { eng_geom_free(e); e->state = 1; }
    return 0;
}

/* Drop every cached geometry entry and compact the backend's geometry heap
 * (for level transitions and engine resets). Releasing handles before calling
 * geom_reset ensures the backend proxy recycles every virtual handle. */
static u32 s_lvl_active, s_lvl_idle, s_lvl_stall_seen, s_lvl_cold_streak, s_lvl_last_reset;
static unsigned long long s_lvl_last_present_us;

static void eng_geom_reset_all(const char* reason)
{
    u64 dropped_geom = 0, dropped_vb = 0;
    if (s_geom) {
        for (u32 i = 0; i < ENG_GEOM_SETS * ENG_GEOM_WAYS; i++) {
            if (s_geom[i].state == 2) { dropped_geom += s_geom[i].held; eng_geom_free(&s_geom[i]); }
            s_geom[i].state = 0; s_geom[i].key = 0; s_geom[i].content = 0; s_geom[i].icontent = 0;
            eng_geom_sync(&s_geom[i]);
        }
        s_geom_bytes = 0;
    }
    if (s_seen) memset(s_seen, 0, ENG_SEEN_SLOTS * sizeof *s_seen);
    if (s_vb) {
        for (u32 i = 0; i < ENG_VB_SETS * ENG_VB_WAYS; i++)
            if (s_vb[i].key || s_vb[i].gpu) { dropped_vb += s_vb[i].bytes; eng_vb_drop(&s_vb[i]); }
        s_vb_held = 0;
    }
    if (g.be && g.be->geom_reset) g.be->geom_reset(g.be->user);
    s_lvl_last_reset = g.frames;
    s_lvl_idle = 0; s_lvl_stall_seen = 0; s_lvl_cold_streak = 0;
    if (reason)
        fprintf(stderr, "[rsx engine] geometry cache reset (%s): dropped %.1f MB full + %.1f MB blocks%c",
                reason, dropped_geom / 1048576.0, dropped_vb / 1048576.0, 10);
}

void rsx_draw_engine_reset_geometry(void)
{
    if (!g.ready) return;
    eng_geom_reset_all("explicit reset");
}

/* Game-agnostic level-load detector: resets and compacts the geometry heap when
 * leaving a loading screen / multi-second load stall, or after sustained working-set
 * collapse (e.g. a 3D animated loading transition where >95% of >=32 MB cached
 * geometry goes untouched for >5 seconds while active geometry stays <4 MB). */
static void eng_geom_level_check(unsigned long long now_us)
{
    static int auto_on = -1;
    if (auto_on < 0) { const char* e = getenv("RSX_GEO_AUTO_RESET"); auto_on = !(e && *e == '0'); }
    if (!auto_on || !g.be || !g.be->geom_reset) { s_lvl_last_present_us = now_us; return; }
    const unsigned long long dt_us = s_lvl_last_present_us && now_us > s_lvl_last_present_us
                                   ? now_us - s_lvl_last_present_us : 0ull;
    s_lvl_last_present_us = now_us;

    const u64 cached = s_geom_bytes + s_vb_held;
    if (g.guest_draws >= 64u) {
        if (s_lvl_active >= 30u && (s_lvl_idle >= 60u || s_lvl_stall_seen) &&
            cached >= (8ull << 20) && g.frames >= s_lvl_last_reset + 600u) {
            eng_geom_reset_all("level load");
            s_lvl_active = 1;
            return;
        }
        if (s_lvl_active < 30u) s_lvl_active++;
        s_lvl_idle = 0;
        s_lvl_stall_seen = 0;
    } else if (g.guest_draws < 32u) {
        if (s_lvl_active >= 30u) s_lvl_idle++;
    }
    if (s_lvl_active >= 30u && dt_us >= 2000000ull)
        s_lvl_stall_seen = 1;

    /* Periodic cold-cache check every 60 frames for 3D animated loading transitions. */
    if (g.frames % 60u == 0u && cached >= (32ull << 20) && g.frames >= s_lvl_last_reset + 600u) {
        u64 total = 0, cold = 0, hot = 0;
        if (s_geom) {
            for (u32 i = 0; i < ENG_GEOM_SETS * ENG_GEOM_WAYS; i++) {
                if (s_geom[i].state != 2) continue;
                total += s_geom[i].held;
                if (s_geom[i].frame + 300u < g.frames) cold += s_geom[i].held;
                else if (s_geom[i].frame + 120u >= g.frames) hot += s_geom[i].held;
            }
        }
        if (s_vb) {
            for (u32 i = 0; i < ENG_VB_SETS * ENG_VB_WAYS; i++) {
                if (!s_vb[i].key) continue;
                total += s_vb[i].bytes;
                if (s_vb[i].frame + 300u < g.frames) cold += s_vb[i].bytes;
                else if (s_vb[i].frame + 120u >= g.frames) hot += s_vb[i].bytes;
            }
        }
        if (total >= (32ull << 20) && cold * 100u >= total * 95u && hot < (4ull << 20)) {
            if (++s_lvl_cold_streak >= 2u) eng_geom_reset_all("scene turnover");
        } else {
            s_lvl_cold_streak = 0;
        }
    }
}

/* ---- sink ---------------------------------------------------------------- */

static void sink_begin(void* user, const rsx_dispatch* r, u32 prim)
{
    (void)user; (void)prim;
    dc_reset();
    dc.inline_dropped_at_begin = r->inline_dropped;
}

/* A malformed/unbounded group must not render a truncated primitive. */
#define ENG_MAX_IMMEDIATE_VERTICES 4096u
static void sink_immediate_vertex(void* user, const rsx_dispatch* r)
{
    (void)user;
    dc.n_packets++;
    if (!dc.fetch_ok) return;
    if (dc.n_immediate == ENG_MAX_IMMEDIATE_VERTICES) {
        dc.fetch_ok = 0;
        return;
    }
    if (dc.n_immediate == dc.cap_immediate) {
        const u32 next = dc.cap_immediate ? dc.cap_immediate * 2u : 64u;
        void* p = realloc(dc.immediate, (size_t)next * sizeof(*dc.immediate));
        if (!p) { dc.fetch_ok = 0; return; }
        dc.immediate = p;
        dc.cap_immediate = next;
    }
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++) {
        float* value = dc.immediate[dc.n_immediate][attr];
        rsx_dsp_vertex_default(r, attr, value);
        /* The legacy default getter treats all-zero words as unwritten.
         * Direct and folded constants may explicitly set W/alpha to zero. */
        const u32 base = (0x1C00u + attr * 16u) >> 2;
        if (r->seen[base] || r->seen[base + 1] ||
            r->seen[base + 2] || r->seen[base + 3])
            memcpy(value, &r->regs[base], 16u);
    }
    dc.n_immediate++;
}

/* Room for one more range in *list (n used, *cap held); 0 = out of memory. */
static int eng_batch_reserve(eng_batch** list, u32 n, u32* cap)
{
    if (n < *cap) return 1;
    const u32 next = *cap ? *cap * 2u : 256u;
    eng_batch* grown = (eng_batch*)realloc(*list, (size_t)next * sizeof **list);
    if (!grown) {
        static int warned;
        if (!warned) { warned = 1; fprintf(stderr, "[rsx engine] out of memory for a draw's %u ranges: the rest are dropped%c", n, 10); }
        return 0;
    }
    *list = grown; *cap = next;
    return 1;
}

static void sink_draw_arrays(void* user, const rsx_dispatch* r, u32 first, u32 count)
{
    (void)user; (void)r;
    dc.n_packets++;
    if (!eng_batch_reserve(&dc.arr, dc.n_arr, &dc.cap_arr)) return;
    dc.arr[dc.n_arr].first = first;
    dc.arr[dc.n_arr].count = count;
    dc.n_arr++;
}

/* INLINE_ARRAY delivers one finished stream rather than a (first, count)
 * range; queue it as an ordinary consecutive batch and let the fetch plan
 * read the vertices out of it (rsx_vertex_fetch_plan_set_inline). */
static void sink_inline_array(void* user, const rsx_dispatch* r,
                              const u8* data, u32 bytes)
{
    (void)user;
    /* Record source presence even when its declaration or length is invalid,
     * so mixed immediate/inline groups cannot draw a partial prefix. */
    dc.inl = data;
    dc.inl_bytes = bytes;
    const u32 stride = rsx_vertex_inline_layout(r, NULL);
    if (!stride || bytes < stride) return;
    dc.n_packets++;
    if (!eng_batch_reserve(&dc.arr, dc.n_arr, &dc.cap_arr)) return;
    dc.arr[dc.n_arr].first = 0;
    dc.arr[dc.n_arr].count = bytes / stride;
    dc.n_arr++;
}

static void sink_draw_index(void* user, const rsx_dispatch* r, u32 first, u32 count)
{
    (void)user; (void)r;
    dc.n_packets++;
    if (!eng_batch_reserve(&dc.idx, dc.n_idx, &dc.cap_idx)) return;
    dc.idx[dc.n_idx].first = first;
    dc.idx[dc.n_idx].count = count;
    dc.n_idx++;
}

/* Which texture units this draw binds, and from where: a unit naming a
 * registered colour surface samples that live target rather than guest
 * memory (every post-process, shadow and reflection in a PS3 title is a
 * render-to-texture read back through a texture unit), a unit naming a
 * tracked zeta in DEPTH24_D8 samples its snapshot, and everything else is a
 * guest upload. */
/* RSX_ENG_TRACE_TARGETS=1: the frame's layout -- draws per colour target set,
 * in first-use order, with the depth buffer and antialias mode each used. */
static struct { u32 slot, n, zslot, aa, count; } s_tt[48];
static u32 s_tt_n = 0;
/* RSX_ENG_TRACE_PER_PIPE=<n>: at most n traced draws per pipeline key, so one
 * busy pipeline (heat-haze quads) does not use up RSX_ENG_TRACE_MAX. */
static int eng_trace_per_pipe_ok(u64 key)
{
    static long per = -2;
    if (per == -2) { const char* e = getenv("RSX_ENG_TRACE_PER_PIPE"); per = e ? atol(e) : -1; }
    if (per < 0) return 1;
    static struct { u64 k; long n; } seen[512]; static int ns;
    for (int i = 0; i < ns; i++) if (seen[i].k == key) return seen[i].n++ < per;
    if (ns < 512) { seen[ns].k = key; seen[ns].n = 1; ns++; return per > 0; }
    return 0;
}

/* RSX_ENG_STATS=1: where draws go. sink_end leaves silently on eight paths, and
 * a frame of thousands of draws that shows nothing looks the same whichever
 * one took them. Counted always (cheap), printed every 120 presents. */
/* RSX_ENG_CLEAR_LOG=1 with RSX_ENG_TRACE_FILE: the clears of the two frames
 * after each trace trigger (targets, depth buffer, values). */
static u32 s_clearlog_from = ~0u;
static u64 s_eng_drop[11];
#define ENG_DROP(i) (s_eng_drop[i]++)
static void eng_stage_report(void);
static void eng_stats_report(void)
{
    static int on = -1;
    if (on < 0) on = getenv("RSX_ENG_STATS") ? 1 : 0;
    if (!on) return;
    static const char* name[11] = { "needs-expansion", "bad-topology", "no-verts", "fetch-failed",
                                    "topology-rebuild", "zero-count", "no-target", "no-pipeline", "submitted",
                                    "alpha-never", "empty-scissor" };
    fprintf(stderr, "[rsx engine] draws:");
    for (int i = 0; i < 11; i++) { fprintf(stderr, " %s=%llu", name[i], (unsigned long long)s_eng_drop[i]); s_eng_drop[i] = 0; }
    fprintf(stderr, "\n");
    rsx_fp_no_end_report();
    eng_stage_report();
#ifdef PS3RECOMP_RSX_VULKAN
    { extern void rsx_vulkan_engine_stats_report(void); rsx_vulkan_engine_stats_report(); }
#endif
}

/* RSX_ENG_ZSTAT=<period>: one frame in <period>, the values of each depth
 * snapshot a draw samples (read back from the GPU): min / max / mean and how
 * much of it is still the far plane. A diagnostic for shadow compares. */
static u64 s_frame_serial;          /* g.surf_serial when the frame began (eng_present) */
static void eng_zstat(u32 slot, u32 snap, const char* why)
{
    static long per = -1; static u32 last_frame = ~0u, n_this = 0;
    if (per < 0) { const char* e = getenv("RSX_ENG_ZSTAT"); per = e ? atol(e) : 0; }
    if (per <= 0 || g.frames % (u32)per != 0 || !g.be->readback) return;
    static u32 done_off[32];
    if (last_frame != g.frames) { last_frame = g.frames; n_this = 0; }
    const eng_zdepth* z = &g.zdepths[slot];
    for (u32 i = 0; i < n_this; i++) if (done_off[i] == z->offset) return;   /* once per address a frame */
    if (n_this >= 32) return;
    done_off[n_this++] = z->offset;
    const u32 w = z->snap_w ? z->snap_w : (z->used_w ? z->used_w : z->w);
    const u32 h = z->snap_h ? z->snap_h : (z->used_h ? z->used_h : z->h);
    float* px = (float*)malloc((size_t)w * h * 4u);
    if (!px) return;
    memset(px, 0, (size_t)w * h * 4u);
    g.be->readback(g.be->user, snap, 0, 0, w, h, px, w * 4u);
    double mn = 1e30, mx = -1e30, sum = 0; u64 far_ = 0;
    for (u64 i = 0; i < (u64)w * h; i++) { const double v = px[i]; if (v < mn) mn = v; if (v > mx) mx = v; sum += v; if (v >= 0.999999) far_++; }
    fprintf(stderr, "[zstat] frame %u %s 0x%08X %ux%u: min %.6f max %.6f mean %.6f far %.1f%% centre %.6f | used %ux%u alloc %ux%u written %s%c",
            g.frames, why, z->offset, w, h, mn, mx, sum / ((double)w * h), 100.0 * (double)far_ / ((double)w * h),
            px[(size_t)(h / 2) * w + w / 2], z->used_w, z->used_h, z->w, z->h,
            z->last_write > s_frame_serial ? "this frame" : "earlier", 10);
    /* RSX_ENG_ZDUMP=<dir>: and as a PGM image (0 = near, 255 = far). */
    { const char* dir = getenv("RSX_ENG_ZDUMP");
      if (dir && *dir) {
          char path[512]; snprintf(path, sizeof path, "%s/z_%08X_%u_%ux%u.pgm", dir, z->offset, g.frames, w, h);
          FILE* f = fopen(path, "wb");
          if (f) { fprintf(f, "P5 %u %u 255%c", w, h, 10);
                   for (u64 i = 0; i < (u64)w * h; i++) { float v = px[i] < 0 ? 0 : px[i] > 1 ? 1 : px[i]; fputc((int)(v * 255.0f + 0.5f), f); }
                   fclose(f); }
          snprintf(path, sizeof path, "%s/z_%08X_%u_%ux%u.f32", dir, z->offset, g.frames, w, h);
          f = fopen(path, "wb");
          if (f) { fwrite(px, 4, (size_t)w * h, f); fclose(f); } } }
    free(px);
}


/* RSX_ENG_TRACE_PERIOD=<n>: the RSX_ENG_TRACE_* traces only in frames that
 * are multiples of n (lines up with RSX_ENG_PROBE's period). */
static int eng_trace_period_ok(void)
{
    static long per = -1;
    if (per < 0) { const char* e = getenv("RSX_ENG_TRACE_PERIOD"); per = e ? atol(e) : 0; }
    return per <= 0 || g.frames % (u32)per == 0;
}
/* RSX_ENG_TRACE_W=<width>: the trace also follows every target that wide. */
static int eng_trace_width_ok(u32 w)
{
    static long tw = -1;
    if (tw < 0) { const char* e = getenv("RSX_ENG_TRACE_W"); tw = e ? atol(e) : 0; }
    return tw > 0 && w == (u32)tw;
}
static const char* s_tex_src[RSX_BE_MAX_TEXTURES];   /* what each unit was bound from (RSX_ENG_TRACE_*) */
static u64 s_tsub[4], s_tsub_n;   /* texture stage: decode, memo, (rest), vertex units; non-memo units */
typedef struct { rsx_dsp_texture t; u32 handle; rsx_be_sampler_desc samp; u32 frame, epoch; int valid;
                 int rt; u32 slot; u32 gen; int enabled; int multi; } eng_unit_memo;
static u32 s_tex_src_slot[RSX_BE_MAX_TEXTURES];   /* the colour target a unit sampled (trace) */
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
    const u32 span = z->w * z->h * 4u;
    const u8* p = eng_guest_ptr(NULL, z->location, z->offset, span);
    u8 st = 0;
    if (p) {
        const uintptr_t pg = rsx_ww_page_size() - 1u;
        const uintptr_t a = ((uintptr_t)p + pg) & ~pg;
        const uintptr_t e = ((uintptr_t)p + span) & ~pg;
        if (e > a && rsx_ww_watched((const void*)a, (unsigned)(e - a)) &&
            rsx_ww_guest_written_since((const void*)a, (unsigned)(e - a), z->ww_epoch)) st = 1;
    }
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
    s_tex_srgb_src = 0;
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
        u64 _tt = eng_rdtsc();
        s_tex_src[u] = "";
        /* Registers unchanged since the unit was resolved (tex_gen), and
         * nothing it depended on changed: the same answer, without decoding. */
        { eng_unit_memo* mm = &s_unit_memo[u];
          int own = 0;
          if (mm->valid && mm->rt)
              for (u32 k = 0; k < n_targets; k++) if (target_slots[k] == mm->slot) own = 1;
          if (mm->valid && mm->gen == g.rsx.tex_gen[u] && !own && mm->epoch == g.bind_epoch &&
              (mm->rt || mm->frame == g.frames) && !(mm->rt && eng_surface_overwritten(mm->slot)) &&
              !(mm->multi && !eng_unit_multi_ok(mm))) {
              s_tsub[1] += eng_rdtsc() - _tt;
              if (!mm->enabled) continue;
              mask |= 1u << u;
              textures[u] = mm->handle; samplers[u] = mm->samp; s_memo_hits++;
              s_tex_src[u] = mm->rt ? "colour target" : "texture cache";
              if (!mm->rt && eng_signed_store_ok(&mm->t)) s_tex_sstore |= 1u << u;
              s_tex_src_slot[u] = mm->slot;
              if (mm->rt) { eng_surf_touch(mm->slot); eng_tex_sub_set(u, &mm->t, mm->slot);
                            if (g.surfaces[mm->slot].srgb_written) s_tex_srgb_src |= 1u << u; }
              continue;
          } }
        rsx_dsp_get_texture(&g.rsx, u, &t);
        { const u64 _n = eng_rdtsc(); s_tsub[0] += _n - _tt; _tt = _n; }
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
              textures[u] = mm->handle; samplers[u] = mm->samp; s_memo_hits++;
              s_tex_src[u] = mm->rt ? "colour target" : "texture cache";
              if (!mm->rt && eng_signed_store_ok(&mm->t)) s_tex_sstore |= 1u << u;
              s_tex_src_slot[u] = mm->slot;
              if (mm->rt) { eng_surf_touch(mm->slot); eng_tex_sub_set(u, &mm->t, mm->slot);
                            if (g.surfaces[mm->slot].srgb_written) s_tex_srgb_src |= 1u << u; }
              mm->gen = g.rsx.tex_gen[u];
              s_tsub[1] += eng_rdtsc() - _tt;
              continue;
          }
          mm->valid = 0; }
        s_tsub[1] += eng_rdtsc() - _tt; s_tsub_n++;
        eng_decode_sampler(t.filter, t.wrap, t.control0, &samplers[u]);
        if (rsx_msaa_resolves(t.filter)) samplers[u].min_linear = samplers[u].mag_linear = 1;
        samplers[u].border = t.border_color;
        samplers[u].border_class = eng_border_class(t.format, t.border_color);   /* upstream (Metal) */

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
                        s_tex_src[u] = "depth as colour"; if (g.zdepths[zi].snapshot) eng_zstat(zi, g.zdepths[zi].snapshot, "as-colour");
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
                    if (snap) { textures[u] = snap; s_tex_src[u] = "depth snapshot (recent)"; eng_zstat(i, snap, "compare"); eng_z_touch(i); }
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
                    textures[u] = snap; sampled = -2; s_tex_src[u] = "own target copy"; eng_surf_touch(i);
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
        if (sampled >= 0 && eng_is_depth_fmt(t.format)) {
            static long per = -1; if (per < 0) { const char* e = getenv("RSX_ENG_ZSTAT"); per = e ? atol(e) : 0; }
            if (per > 0 && g.frames % (u32)per == 0)
            { fprintf(stderr, "[zstat] frame %u depth-format read of 0x%08X %ux%u bound COLOUR target %ux%u (written %d);",
                        g.frames, t.offset, t.width, t.height, g.surfaces[sampled].w, g.surfaces[sampled].h,
                        g.surfaces[sampled].color_written);
              for (u32 i = eng_z_first(t.location, t.offset); i != ENG_INVALID; i = eng_z_next(i))
                  fprintf(stderr, " zdepth %u %ux%u used %ux%u had_write %d current %d handle %u", i, g.zdepths[i].w, g.zdepths[i].h,
                          g.zdepths[i].used_w, g.zdepths[i].used_h, g.zdepths[i].had_write, i == current_zslot, g.zdepths[i].handle);
              fprintf(stderr, "%c", 10); }
        }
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
            s_tex_src[u] = "colour target"; s_tex_src_slot[u] = (u32)sampled;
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
                    if (snap) { textures[u] = snap; s_tex_src[u] = "depth snapshot"; eng_z_touch(i); }
                    break;
                }
            if (textures[u]) continue;
        }
        /* RSX_ENG_DEPTH_TRACE=<period>: one frame in <period>, every depth-
         * format read that found no depth buffer and falls to guest memory. */
        { static long per = -1; if (per < 0) { const char* e = getenv("RSX_ENG_DEPTH_TRACE"); per = e ? atol(e) : 0; }
          if (per > 0 && eng_is_depth_fmt(t.format) && g.frames % (u32)per == 0) {
              u32 nz = 0, wr = 0; for (u32 i = eng_z_first(t.location, t.offset); i != ENG_INVALID; i = eng_z_next(i)) { nz++; wr |= (u32)g.zdepths[i].had_write; }
              fprintf(stderr, "[depth-read] frame %u unit %u %u:0x%08X %ux%u fmt 0x%X zfunc %u -> texture cache (zdepths here %u, written %u, current z %u)%c",
                      g.frames, u, t.location, t.offset, t.width, t.height, t.format, (t.wrap >> 28) & 7u, nz, wr,
                      current_zslot != ENG_INVALID ? g.zdepths[current_zslot].offset : 0u, 10); } }
        /* Always, rarely: a shadow compare that found no depth buffer drawn
         * reads memory the GPU never wrote -- a whole light volume dark. */
        if (eng_is_depth_fmt(t.format)) { static unsigned long long n; ++n;
            if (n <= 16 || (n & (n - 1)) == 0) {
                u32 nz = 0, wr = 0; for (u32 i = eng_z_first(t.location, t.offset); i != ENG_INVALID; i = eng_z_next(i)) { nz++; wr |= (u32)g.zdepths[i].had_write; }
                fprintf(stderr, "[rsx engine] depth read %u:0x%08X %ux%u found no depth buffer drawn there (%u there, written %u) -> memory, frame %u (%llu so far)%c",
                        t.location, t.offset, t.width, t.height, nz, wr, g.frames, n, 10); } }
        s_tex_src[u] = "texture cache";
        if (eng_signed_store_ok(&t)) s_tex_sstore |= 1u << u;
        { const u64 t0 = eng_rdtsc();
          const u32 epoch0 = g.bind_epoch;
        textures[u] = eng_texture_slot(t.location, t.offset, t.format,
                                       t.width, eng_tex3d_ok(&t) ? t.height * t.depth : t.height,
                                       eng_tex3d_ok(&t) ? 1u : t.mipmaps, t.pitch,
                                       (int)t.cubemap, (t.remap & 0xFFFFu) |
                                       (eng_signed_store_ok(&t) ? ENG_REMAP_SIGNED_STORE : 0u),
                                       (!eng_tex3d_ok(&t) && t.dimension == 3 && !t.cubemap) ? t.depth : 1u,
                                       eng_tex3d_ok(&t));
          s_tex_slot_cyc += eng_rdtsc() - t0;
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
        eng_decode_sampler(vt.filter, vt.wrap, vt.control0, &samplers[u]);
        samplers[u].border = eng_border_class(vt.format, vt.border_color);
        /* A vertex unit has no crossbar, so its remap is the identity. */
        textures[u] = eng_texture_slot(vt.location, vt.offset, vt.format,
                                       vt.width, vt.height, vt.mipmaps,
                                       vt.pitch, 0, 0xAAE4u, 1u, 0);
        if (textures[u]) bound |= 1u << u;
    }
    return bound;
}

/* ---- per-pass capture (diagnostic) --------------------------------------- */

/* RSX_ENGINE_PASS_DUMP=<existing dir>: capture the draws pass by pass, from
 * the first draw RSX_ENGINE_PASS_DUMP_AFTER seconds after the engine's first
 * one or, without that, from the frame after the first presented frame of at
 * least RSX_ENGINE_PASS_DUMP_MINDRAWS guest draws (default 1).
 *
 * A pass is a run of draws and clears into one target set and zeta. When the
 * set changes, each colour target of the pass that ended is read back to
 * <dir>/passNNN_tK.ppm, its zeta to <dir>/passNNN_z.pgm (stretched from its
 * smallest to its largest value), and <dir>/passes.txt gets one line: the
 * targets, the zeta and its depth range, the draw and clear counts, each
 * clear's scissor, and the first draw's state and textures. Each texture
 * names the colour surface (S) and the depth target (Z) at its address with
 * the serial of their last write -- the newer one is what was sampled -- or G
 * for guest memory. Each presented surface goes to <dir>/presentNNN.ppm,
 * named after the pass count, and the capture runs on across presents until
 * RSX_ENGINE_PASS_DUMP_MAX passes (default 64). RSX_ENGINE_PASS_DUMP_DRAWS=1
 * also writes one line per draw to <dir>/draws.txt: its pipeline, colour
 * mask, blend, depth state and the textures it samples.
 *
 * The question it answers is which pass of a multi-pass frame first comes out
 * wrong. */
static struct {
    int state;              /* 0 unread, 1 waiting, 2 capturing, 3 done/off */
    const char* dir;
    u32 min_draws;
    u32 after_s;
    u32 max_passes;
    time_t start;
    FILE* index;
    FILE* draws_log;        /* RSX_ENGINE_PASS_DUMP_DRAWS: one line a draw */
    u32 pass;
    int open;
    u32 n_targets, targets[RSX_BE_MAX_COLOR_TARGETS], zslot;
    u32 draws, clears;
    char first[2048];
} s_pd;

static int pd_open_index(void)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/passes.txt", s_pd.dir);
    s_pd.index = fopen(path, "w");
    if (!s_pd.index) { s_pd.state = 3; return 0; }
    if (getenv("RSX_ENGINE_PASS_DUMP_DRAWS")) {
        snprintf(path, sizeof path, "%s/draws.txt", s_pd.dir);
        s_pd.draws_log = fopen(path, "w");
    }
    s_pd.state = 2;
    s_pd.open = 0;
    return 1;
}

static int pd_capturing(void)
{
    if (s_pd.state == 0) {
        s_pd.dir = getenv("RSX_ENGINE_PASS_DUMP");
        const char* m = getenv("RSX_ENGINE_PASS_DUMP_MINDRAWS");
        s_pd.min_draws = m ? (u32)strtoul(m, NULL, 0) : 1u;
        const char* a = getenv("RSX_ENGINE_PASS_DUMP_AFTER");
        s_pd.after_s = a ? (u32)strtoul(a, NULL, 0) : 0u;
        const char* x = getenv("RSX_ENGINE_PASS_DUMP_MAX");
        s_pd.max_passes = x ? (u32)strtoul(x, NULL, 0) : 64u;
        s_pd.start = time(NULL);
        s_pd.state = (s_pd.dir && *s_pd.dir) ? 1 : 3;
    }
    if (s_pd.state == 1 && s_pd.after_s &&
        difftime(time(NULL), s_pd.start) >= (double)s_pd.after_s && pd_open_index())
        fprintf(s_pd.index, "from a draw of frame %u, %u s in\n", g.frames, s_pd.after_s);
    return s_pd.state == 2;
}

static float pd_half(u16 h)
{
    const u32 e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    float v;
    if (e == 0)       v = (float)m / 16777216.0f;              /* m * 2^-24 */
    else if (e == 31) v = m ? 0.0f : 65504.0f;
    else {
        v = (1.0f + (float)m / 1024.0f);
        for (u32 i = e; i > 15; i--) v *= 2.0f;
        for (u32 i = e; i < 15; i++) v *= 0.5f;
    }
    return (h & 0x8000u) ? -v : v;
}

static u8 pd_unit(float v)
{
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 255;
    return (u8)(v * 255.0f + 0.5f);
}

/* One colour surface to a binary PPM, alpha dropped, floats clamped to [0,1]. */
static void pd_write_surface(u32 slot, const char* path)
{
    const eng_surface* s = &g.surfaces[slot];
    u32 bpp;
    switch (s->fmt) {
    case RSX_BE_FMT_R8G8B8A8:      bpp = 4;  break;
    case RSX_BE_FMT_R16G16B16A16F: bpp = 8;  break;
    case RSX_BE_FMT_R32G32B32A32F: bpp = 16; break;
    case RSX_BE_FMT_R32F:          bpp = 4;  break;
    default: return;
    }
    if (!s->handle || !s->w || !s->h || !g.be->readback) return;
    u8* raw = (u8*)malloc((size_t)s->w * s->h * bpp);
    u8* rgb = (u8*)malloc((size_t)s->w * s->h * 3u);
    FILE* f = (raw && rgb) ? fopen(path, "wb") : NULL;
    if (f) {
        memset(raw, 0, (size_t)s->w * s->h * bpp);
        g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_GUEST_REFERENCE);
        g.be->readback(g.be->user, s->handle, 0, 0, s->w, s->h, raw, s->w * bpp);
        for (size_t i = 0; i < (size_t)s->w * s->h; i++) {
            const u8* p = raw + i * bpp;
            u8* o = rgb + i * 3u;
            if (s->fmt == RSX_BE_FMT_R8G8B8A8) {
                o[0] = p[0]; o[1] = p[1]; o[2] = p[2];
            } else if (s->fmt == RSX_BE_FMT_R16G16B16A16F) {
                for (u32 c = 0; c < 3; c++) {
                    u16 h; memcpy(&h, p + c * 2u, 2);
                    o[c] = pd_unit(pd_half(h));
                }
            } else if (s->fmt == RSX_BE_FMT_R32G32B32A32F) {
                for (u32 c = 0; c < 3; c++) {
                    float v; memcpy(&v, p + c * 4u, 4);
                    o[c] = pd_unit(v);
                }
            } else {
                float v; memcpy(&v, p, 4);
                o[0] = o[1] = o[2] = pd_unit(v);
            }
        }
        fprintf(f, "P6\n%u %u\n255\n", s->w, s->h);
        fwrite(rgb, 1, (size_t)s->w * s->h * 3u, f);
        fclose(f);
    }
    free(raw);
    free(rgb);
}

/* A depth target to a greyscale PPM, stretched from its smallest to its
 * largest value so a shallow range still shows; the range goes to the index. */
static void pd_write_depth(u32 zslot, const char* path, float* lo_out, float* hi_out)
{
    const eng_zdepth* z = &g.zdepths[zslot];
    *lo_out = *hi_out = -1.0f;
    if (!g.be->depth_readback || !z->handle) return;
    const u32 w = z->used_w && z->used_w < z->w ? z->used_w : z->w;
    const u32 h = z->used_h && z->used_h < z->h ? z->used_h : z->h;
    float* d = (float*)malloc((size_t)w * h * sizeof(float));
    u8* px = (u8*)malloc((size_t)w * h);
    FILE* f = (d && px) ? fopen(path, "wb") : NULL;
    if (f) {
        g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_GUEST_REFERENCE);
        if (g.be->depth_readback(g.be->user, z->handle, 0, 0, w, h, d, w * 4u) == 0) {
            float lo = 1.0f, hi = 0.0f;
            for (size_t i = 0; i < (size_t)w * h; i++) {
                if (d[i] < lo) lo = d[i];
                if (d[i] > hi) hi = d[i];
            }
            const float span = hi > lo ? hi - lo : 1.0f;
            for (size_t i = 0; i < (size_t)w * h; i++)
                px[i] = (u8)((d[i] - lo) / span * 255.0f);
            fprintf(f, "P5\n%u %u\n255\n", w, h);
            fwrite(px, 1, (size_t)w * h, f);
            *lo_out = lo; *hi_out = hi;
        }
        fclose(f);
    }
    free(d);
    free(px);
}

static void pd_close_pass(void)
{
    if (!s_pd.open) return;
    char path[1024];
    fprintf(s_pd.index, "pass %03u: draws %u clears %u |", s_pd.pass, s_pd.draws,
            s_pd.clears);
    for (u32 k = 0; k < s_pd.n_targets; k++) {
        const eng_surface* s = &g.surfaces[s_pd.targets[k]];
        fprintf(s_pd.index, " %c 0x%08X fmt %d %ux%u p%u", 'A' + (int)k, s->offset,
                (int)s->fmt, s->w, s->h, s->pitch);
        snprintf(path, sizeof path, "%s/pass%03u_t%u.ppm", s_pd.dir, s_pd.pass, k);
        pd_write_surface(s_pd.targets[k], path);
    }
    if (s_pd.zslot != ENG_INVALID) {
        float lo, hi;
        snprintf(path, sizeof path, "%s/pass%03u_z.pgm", s_pd.dir, s_pd.pass);
        pd_write_depth(s_pd.zslot, path, &lo, &hi);
        const eng_zdepth* z = &g.zdepths[s_pd.zslot];
        fprintf(s_pd.index, " | zeta 0x%08X p%u depth %.9g..%.9g (%ux%u, written %ux%u)",
                z->offset, z->pitch, lo, hi, z->w, z->h, z->used_w, z->used_h);
    }
    fprintf(s_pd.index, " |%s\n", s_pd.first);
    fflush(s_pd.index);
    s_pd.pass++;
    s_pd.open = 0;
    if (s_pd.pass >= s_pd.max_passes) {
        fprintf(s_pd.index, "stopped after %u passes\n", s_pd.pass);
        fclose(s_pd.index);
        s_pd.index = NULL;
        if (s_pd.draws_log) { fclose(s_pd.draws_log); s_pd.draws_log = NULL; }
        s_pd.state = 3;
        fprintf(stderr, "[rsx engine] pass dump: %u passes written to %s\n",
                s_pd.pass, s_pd.dir);
    }
}

/* PS3RECOMP_ENG_POLY_OFFSET=0: draw without the guest's polygon offset (the
 * behaviour before it was honoured). */
static int eng_poly_offset_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("PS3RECOMP_ENG_POLY_OFFSET");
        on = !(e && *e && atoi(e) == 0);
    }
    return on;
}

/* A draw (or, with rs NULL, a clear) into this target set: close the pass
 * when the set changed, and describe the first draw of a new one. */
static void pd_note(const u32* targets, u32 n_targets, u32 zslot,
                    const rsx_be_render_state* rs, u32 pipeline, u32 tex_mask)
{
    if (!pd_capturing()) return;
    int same = s_pd.open && s_pd.n_targets == n_targets && s_pd.zslot == zslot;
    for (u32 k = 0; same && k < n_targets; k++) same = s_pd.targets[k] == targets[k];
    if (!same) {
        pd_close_pass();
        s_pd.open = 1;
        s_pd.n_targets = n_targets;
        memcpy(s_pd.targets, targets, n_targets * sizeof(u32));
        s_pd.zslot = zslot;
        s_pd.draws = s_pd.clears = 0;
        s_pd.first[0] = 0;
    }
    if (!rs) {
        s_pd.clears++;
        const u32 h = rsx_dsp_reg(&g.rsx, M_SCISSOR_HORIZONTAL);
        const u32 v = rsx_dsp_reg(&g.rsx, M_SCISSOR_VERTICAL);
        const size_t n = strlen(s_pd.first);
        snprintf(s_pd.first + n, sizeof s_pd.first - n,
                 " [clear after %u draws, scissor %u,%u %ux%u]",
                 s_pd.draws, h & 0xFFFFu, v & 0xFFFFu, h >> 16, v >> 16);
        return;
    }
    if (s_pd.draws_log) {
        fprintf(s_pd.draws_log, "pass %03u draw %u: pipe %u cmask %08X blend %u %X/%X"
                " dt %u dw %u at %u |", s_pd.pass, s_pd.draws, pipeline, rs->color_mask,
                rs->blend_enable, rs->sf_rgb, rs->df_rgb, rs->depth_test, rs->depth_write,
                rs->alpha_test_enable);
        if (rsx_dsp_reg(&g.rsx, M_POLY_OFFSET_FILL) & 1u) {
            const u32 f = rsx_dsp_reg(&g.rsx, M_POLY_OFFSET_FACTOR);
            const u32 b = rsx_dsp_reg(&g.rsx, M_POLY_OFFSET_BIAS);
            float ff, fb;
            memcpy(&ff, &f, sizeof ff);
            memcpy(&fb, &b, sizeof fb);
            fprintf(s_pd.draws_log, " po %g/%g", ff, fb);
        }
        for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++) {
            if (!(tex_mask & (1u << u))) continue;
            rsx_dsp_texture t;
            rsx_dsp_get_texture(&g.rsx, u, &t);
            fprintf(s_pd.draws_log, " t%u %u:0x%08X f%02X %ux%u", u, t.location, t.offset,
                    t.format & 0xFFu, t.width, t.height);
        }
        fprintf(s_pd.draws_log, "\n");
    }
    if (s_pd.draws++) return;

    rsx_dsp_surface sf;
    rsx_dsp_viewport vp;
    eng_get_surface(&g.rsx, &sf);
    rsx_dsp_get_viewport(&g.rsx, &vp);
    size_t at = strlen(s_pd.first);
    at += (size_t)snprintf(s_pd.first + at, sizeof s_pd.first - at,
        " rt_sel %u cfmt %u zfmt %u clip %ux%u | pipe %u dt %u dw %u df %u cmask %08X"
        " blend %u %X/%X stencil %u vpz %g+%g |",
        sf.color_target, sf.color_format, sf.depth_format, sf.clip_w, sf.clip_h,
        pipeline, rs->depth_test, rs->depth_write, rs->depth_func, rs->color_mask,
        rs->blend_enable, rs->sf_rgb, rs->df_rgb, rs->stencil_enable,
        vp.scale[2], vp.translate[2]);
    for (u32 u = 0; u < RSX_BE_MAX_TEXTURES && at < sizeof s_pd.first; u++) {
        if (!(tex_mask & (1u << u))) continue;
        rsx_dsp_texture t;
        rsx_dsp_get_texture(&g.rsx, u, &t);
        /* S<n> a colour surface, Z<n> a depth target, each with the serial
         * of its last write: the newer one is what the binding sampled. */
        char src[48] = "G";
        size_t sl = 0;
        for (u32 i = 0; i < g.n_surfaces; i++)
            if (g.surfaces[i].handle && g.surfaces[i].location == t.location &&
                g.surfaces[i].offset == t.offset) {
                sl = (size_t)snprintf(src, sizeof src, "S%u@%llu", i,
                                      (unsigned long long)g.surfaces[i].color_serial);
                break;
            }
        for (u32 i = 0; i < g.n_zdepths; i++)
            if (g.zdepths[i].location == t.location && g.zdepths[i].offset == t.offset) {
                snprintf(src + sl, sizeof src - sl, "%sZ%u@%llu", sl ? "," : "", i,
                         (unsigned long long)g.zdepths[i].depth_serial);
                break;
            }
        at += (size_t)snprintf(s_pd.first + at, sizeof s_pd.first - at,
            " t%u %u:0x%08X f%02X %ux%u p%u%s r%04X zf%u %s", u, t.location, t.offset,
            t.format & 0xFFu, t.width, t.height, t.pitch, t.cubemap ? " cube" : "",
            t.remap & 0xFFFFu, t.wrap >> 28, src);
    }
}

/* Called on every present: arm on the first frame heavy enough when no delay
 * was asked for, and while capturing, close the pass in progress and write
 * the presented surface. */
static void pd_present(u32 presented)
{
    if (s_pd.state == 0) pd_capturing();
    if (s_pd.state == 1 && !s_pd.after_s && g.guest_draws >= s_pd.min_draws) {
        if (pd_open_index())
            fprintf(s_pd.index, "frame %u (after a frame of %u guest draws)\n",
                    g.frames + 1, g.guest_draws);
        return;
    }
    if (s_pd.state == 2) {
        char path[1024];
        pd_close_pass();
        if (s_pd.state != 2) return;               /* that pass was the last */
        snprintf(path, sizeof path, "%s/present%03u.ppm", s_pd.dir, s_pd.pass);
        pd_write_surface(presented, path);
        fprintf(s_pd.index, "present%03u: surface %u 0x%08X, %u guest draws\n",
                s_pd.pass, presented, g.surfaces[presented].offset, g.guest_draws);
        fflush(s_pd.index);
    }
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
static void eng_scissor_rect(const rsx_dsp_surface* sf, u32 w, u32 h, u32 out[4])
{
    eng_scissor_rect_xy(sf->aa_sx, sf->aa_sy, w, h, out);
}
/* A draw's scissor, in samples on both axes (eng_aa_grid). */
static void eng_scissor_rect_aa(u32 aa, u32 w, u32 h, u32 out[4])
{
    eng_scissor_rect_xy(ENG_AA_X(aa), ENG_AA_Y(aa), w, h, out);
}

/* What a CLEAR_SURFACE may write in a w x h target: the surface clip from
 * the origin, then the scissor, as for a draw. Returns 0 when nothing is
 * left, 1 for the whole target, 2 for part of it (out[] the rectangle).
 *
 * Resistance: Fall of Man's co-op split screen renders both views into one
 * 2x1 antialiased 1280x720 scene target: the scissor on the left half (0,0
 * 640x720), a colour and depth clear and player 1's view, then the scissor
 * on the right half (640,0 640x720), a clear and player 2's view. Cleared
 * whole, the second clear wiped player 1's view, and only the HUD, drawn
 * later into the display buffer, was left on that side. */
static int eng_clear_rect(const rsx_dsp_surface* sf, u32 w, u32 h, u32 out[4])
{
    const u32 cw = sf->clip_w && sf->clip_w < w ? sf->clip_w : w;
    const u32 ch = sf->clip_h && sf->clip_h < h ? sf->clip_h : h;
    eng_scissor_rect(sf, cw, ch, out);
    if (!out[2] || !out[3]) return 0;
    /* Only a scissor narrower than the clip makes a clear partial. A clip
     * smaller than the target alone (a 1280x720 composite pass clearing the
     * 2560x720 zeta of a 2x1 antialiased scene, every frame) stays a whole
     * clear as before: as a partial one it cost every frame a pass of its
     * own, and Resistance's campaign fell from ~30 fps to ~1. */
    const int whole = out[0] == 0 && out[1] == 0 && out[2] >= cw && out[3] >= ch;
    if (whole) { out[0] = out[1] = 0; out[2] = w; out[3] = h; return 1; }
    /* PS3RECOMP_ENG_RECT_CLEAR=0: every clear whole, as before. */
    static int on = -1;
    if (on < 0) { const char* e = getenv("PS3RECOMP_ENG_RECT_CLEAR"); on = !(e && *e && atoi(e) == 0); }
    if (!on) { out[0] = out[1] = 0; out[2] = w; out[3] = h; return 1; }
    return 2;
}

static void eng_log_rect_clear(const char* what, const u32 rc[4], u32 w, u32 h)
{
    static u32 logs = 0;
    if (PS3_LOG_FIRST(logs, 8))
        fprintf(stderr, "[rsx engine] %s clear limited to %u,%u %ux%u of a %ux%u target\n",
                what, rc[0], rc[1], rc[2], rc[3], w, h);
}

/* RSX_ENG_STATS=1 also prints where sink_end spends its time: cycles per
 * stage, summed over the draws of 120 presents. */
static u64 s_stage[6];   /* fetch, render-state+targets, textures, pipeline, constants+state, backend */
static u64 s_cstage[4];  /* inside "consts": VS constants, trace checks, PS block, binds */
static u64 s_bsub[5];    /* inside binds: targets+pipeline, VS block, PS block, textures, viewport..bias */
#define BSUB(i) do { const u64 _n = eng_tsc(); s_bsub[i] += _n - _bt; _bt = _n; } while (0)
#define CSTAGE(i) do { const u64 _n = eng_tsc(); s_cstage[i] += _n - _ct; _ct = _n; } while (0)
static u64 s_const_dirty_draws, s_const_dirty_slots;   /* draws that saw new constants, slots copied */
static u64 s_sink_calls;
static inline u64 eng_tsc(void) { return eng_rdtsc(); }
#define STAGE(i) do { const u64 _n = eng_tsc(); s_stage[i] += _n - _st; _st = _n; } while (0)
static void eng_stage_report(void)
{
    static const char* nm[6] = { "fetch", "state", "textures", "pipeline", "consts", "backend" };
    u64 tot = 0; for (int i = 0; i < 6; i++) tot += s_stage[i];
    if (!tot || !s_sink_calls) return;
    fprintf(stderr, "[rsx engine] sink_end %llu calls, %.0f kcycles/draw:", (unsigned long long)s_sink_calls,
            (double)tot / (double)s_sink_calls / 1000.0);
    { static u64 last_tsc; const u64 now = eng_cycles();   /* the share of the window inside sink_end */
      if (last_tsc && now > last_tsc) fprintf(stderr, " [%.0f%% of the thread]", 100.0 * (double)tot / (double)(now - last_tsc));
      last_tsc = now; }
    for (int i = 0; i < 6; i++) { fprintf(stderr, " %s %.0f%%", nm[i], 100.0 * (double)s_stage[i] / (double)tot); s_stage[i] = 0; }
    { static const char* pn[5] = { "programs", "masks", "constants", "key", "lookup" };
      fprintf(stderr, " | pipeline:");
      for (int i = 0; i < 5; i++) { fprintf(stderr, " %s %.0f%%", pn[i], 100.0 * (double)s_pstage[i] / (double)tot); s_pstage[i] = 0; } }
    { static const char* cn[4] = { "vs", "trace", "ps", "binds" };
      fprintf(stderr, " | consts:");
      for (int i = 0; i < 4; i++) { fprintf(stderr, " %s %.0f%%", cn[i], 100.0 * (double)s_cstage[i] / (double)tot); s_cstage[i] = 0; } }
    { static const char* bn[5] = { "tgt+pipe", "vsblk", "psblk", "tex", "vp..bias" };
      fprintf(stderr, " | binds:");
      for (int i = 0; i < 5; i++) { fprintf(stderr, " %s %.0f%%", bn[i], 100.0 * (double)s_bsub[i] / (double)tot); s_bsub[i] = 0; } }
    { static const char* gn[4] = { "layout", "key", "check", "build" };
      fprintf(stderr, " | fetch:");
      for (int i = 0; i < 4; i++) { fprintf(stderr, " %s %.0f%%", gn[i], 100.0 * (double)s_gstage[i] / (double)tot); s_gstage[i] = 0; } }
    fprintf(stderr, "%c", 10);
    fprintf(stderr, "[rsx engine] geometry cache: %llu hits, %llu misses, %llu uncacheable, %.1f MB held, %llu let go%c",
            (unsigned long long)s_geom_hits, (unsigned long long)s_geom_misses,
            (unsigned long long)s_geom_uncached, (double)s_geom_bytes / 1048576.0,
            (unsigned long long)s_geom_swept, 10);
    fprintf(stderr, "[rsx engine] geometry misses: new %llu, changed %llu, promoted %llu, no-content %llu; %.1f MB converted%c",
            (unsigned long long)s_geom_miss_new, (unsigned long long)s_geom_miss_changed,
            (unsigned long long)s_geom_miss_promote, (unsigned long long)s_geom_miss_nocontent,
            (double)s_geom_miss_bytes / 1048576.0, 10);
    fprintf(stderr, "[rsx engine] vertex blocks: %llu hits, %llu builds (%llu grown, %llu rewritten), %llu fell back; %.1f MB converted, %.1f MB held%c",
            (unsigned long long)s_vb_hits, (unsigned long long)s_vb_builds, (unsigned long long)s_vb_grows,
            (unsigned long long)s_vb_dirty, (unsigned long long)s_vb_fallback,
            (double)s_vb_conv_bytes / 1048576.0, (double)s_vb_held / 1048576.0, 10);
    { const double nd = s_vb_hits + s_vb_builds ? (double)(s_vb_hits + s_vb_builds) : 1.0;
      fprintf(stderr, "[rsx engine] vertex block kcycles per draw: eligible %.2f scan %.2f ranges %.2f block %.2f sightings %.2f%c",
              s_vbst[0] / nd / 1e3, s_vbst[1] / nd / 1e3, s_vbst[2] / nd / 1e3, s_vbst[3] / nd / 1e3, s_vbst[4] / nd / 1e3, 10);
      memset(s_vbst, 0, sizeof s_vbst); }
    s_vb_hits = s_vb_builds = s_vb_grows = s_vb_dirty = s_vb_fallback = s_vb_conv_bytes = 0;
    s_geom_miss_new = s_geom_miss_changed = s_geom_miss_promote = s_geom_miss_nocontent = s_geom_miss_bytes = 0;
    s_geom_hits = s_geom_misses = s_geom_uncached = 0;
    fprintf(stderr, "[rsx engine] textures: %llu lookups (%.0f probes each, %u cached), %llu hashes %.1f MB %.1f Mcyc, %llu uploads %.1f Mcyc%c",
            (unsigned long long)s_tex_lookups, s_tex_lookups ? (double)s_tex_probe / (double)s_tex_lookups : 0.0,
            g.n_textures, (unsigned long long)s_tex_hashes, (double)s_tex_hash_bytes / 1048576.0,
            (double)s_tex_hash_cyc / 1e6, (unsigned long long)s_tex_ups, (double)s_tex_up_cyc / 1e6, 10);
    fprintf(stderr, "[rsx engine] texture slots %.1f Mcyc; %u surfaces, %u depth buffers%c",
            (double)s_tex_slot_cyc / 1e6, g.n_surfaces, g.n_zdepths, 10);
    s_tex_slot_cyc = 0;
    fprintf(stderr, "[rsx engine] constants: %llu of the draws saw uploads, %.1f slots each%c",
            (unsigned long long)s_const_dirty_draws,
            s_const_dirty_draws ? (double)s_const_dirty_slots / (double)s_const_dirty_draws : 0.0, 10);
    s_const_dirty_draws = s_const_dirty_slots = 0;
    { extern unsigned long long g_rsx_ww_poll_us, g_rsx_ww_polls, g_rsx_ww_pages;
      fprintf(stderr, "[rsx engine] write watch: %llu polls %.1f ms, %llu pages written; skipped hashing %llu texture and %llu geometry checks%c",
              g_rsx_ww_polls, (double)g_rsx_ww_poll_us / 1000.0, g_rsx_ww_pages,
              (unsigned long long)s_tex_ww_skips, (unsigned long long)s_geom_ww_skips, 10);
      extern unsigned long long g_rsx_ww_heap_us, g_rsx_ww_heap_polls, g_rsx_ww_range_us[3], g_rsx_ww_demand_pulls;
      extern unsigned rsx_ww_heap_span_mb(void);
      fprintf(stderr, "[rsx engine] write watch split: %llu heap polls %.1f ms (span %u MB); full polls by range %.1f / %.1f / %.1f ms; "
              "%llu chunks read at their first check%c",
              g_rsx_ww_heap_polls, (double)g_rsx_ww_heap_us / 1000.0, rsx_ww_heap_span_mb(), (double)g_rsx_ww_range_us[0] / 1000.0,
              (double)g_rsx_ww_range_us[1] / 1000.0, (double)g_rsx_ww_range_us[2] / 1000.0, g_rsx_ww_demand_pulls, 10);
      g_rsx_ww_heap_us = g_rsx_ww_heap_polls = g_rsx_ww_range_us[0] = g_rsx_ww_range_us[1] = g_rsx_ww_range_us[2] = 0;
      g_rsx_ww_demand_pulls = 0;
      g_rsx_ww_polls = g_rsx_ww_poll_us = g_rsx_ww_pages = 0; s_tex_ww_skips = s_geom_ww_skips = 0; }
    fprintf(stderr, "[rsx engine] depth snapshots %llu, depth-as-colour builds %llu, unit memo hits %llu%c",
            (unsigned long long)s_snap_builds, (unsigned long long)s_ascolor_builds, (unsigned long long)s_memo_hits, 10);
    s_snap_builds = s_ascolor_builds = s_memo_hits = 0;
    fprintf(stderr, "[rsx engine] texture stage: decode %.0f Mcyc, memo %.0f Mcyc, vertex units %.0f Mcyc, %llu unmemoised units; cache %u/%u, %llu evictions; %u surfaces, %u depths%c",
            s_tsub[0] / 1e6, s_tsub[1] / 1e6, s_tsub[3] / 1e6, (unsigned long long)s_tsub_n,
            g.n_textures, (unsigned)ENG_MAX_TEXTURES, (unsigned long long)s_tex_evicts, g.n_surfaces, g.n_zdepths, 10);
    s_tex_evicts = 0;
    memset(s_tsub, 0, sizeof s_tsub); s_tsub_n = 0;
    /* RSX_ENG_LIST_DUMP=1: what fills the surface and depth lists (once). */
    { static int done = 0;
      if (!done && getenv("RSX_ENG_LIST_DUMP") && g.n_zdepths >= ENG_MAX_ZDEPTHS && g.n_surfaces >= ENG_MAX_SURFACES) { done = 1;
          for (u32 i = 0; i < g.n_zdepths; i++)
              fprintf(stderr, "[eng-list] z%u %u:0x%08X %ux%u used %ux%u write %u%c", i, g.zdepths[i].location,
                      g.zdepths[i].offset, g.zdepths[i].w, g.zdepths[i].h, g.zdepths[i].used_w, g.zdepths[i].used_h,
                      g.zdepths[i].had_write, 10);
          for (u32 i = 0; i < g.n_surfaces; i++)
              fprintf(stderr, "[eng-list] s%u %u:0x%08X %ux%u fmt %d age %u written %u%c", i, g.surfaces[i].location,
                      g.surfaces[i].offset, g.surfaces[i].w, g.surfaces[i].h, (int)g.surfaces[i].fmt,
                      g.surf_serial - g.surfaces[i].last_use, g.surfaces[i].color_written, 10);
      } }
    s_tex_lookups = s_tex_probe = s_tex_hashes = s_tex_hash_bytes = s_tex_hash_cyc = s_tex_ups = s_tex_up_cyc = 0;
    s_sink_calls = 0;
}

/* Whether any per-draw diagnostic is asked for (RSX_ENG_TRACE_*, _PROBE*,
 * _PPM_AT*, _FRAMELOG_*, _ZPROBE_W): read once. Off -- always, in play -- a
 * draw passes all of them with one branch; their ~40 checks and the target-set
 * count (a search of up to 48 entries) otherwise ran on every draw. */
static int eng_draw_diag(void)
{
    static int on = -1;
    if (on < 0) {
        static const char* const k[] = {
            "RSX_ENG_TRACE_TARGETS", "RSX_ENG_TRACE_OFFSET", "RSX_ENG_TRACE_TEX", "RSX_ENG_TRACE_FILE",
            "RSX_ENG_TRACE_PIPE", "RSX_ENG_TRACE_PRIM", "RSX_ENG_TRACE_W", "RSX_ENG_FRAMELOG_GATE",
            "RSX_ENG_ZPROBE_W", "RSX_ENG_PPM_AT", "RSX_ENG_PPM_AT2", "RSX_ENG_PROBE", "RSX_ENG_PROBE_FILE" };
        on = 0;
        for (unsigned i = 0; i < sizeof k / sizeof k[0]; i++) if (getenv(k[i])) on = 1;
    }
    return on;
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
 * a read of its own target. RSX_ENG_REUSE=0 turns it off; the per-draw
 * diagnostics turn it off too. */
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
        static const char* const k[] = {
            "RSX_ENG_DBG", "RSX_ENG_SKIP_TARGET", "RSX_ENG_SKIP_RANGE", "RSX_ENG_ALL_UNITS",
            "RSX_ENGINE_SKIP_FP", "RSX_ENGINE_REGDUMP_FP", "RSX_ENG_VERIFY", "RSX_ENG_ZSTAT",
            "RSX_ENG_DEPTH_TRACE" };
        const char* e = getenv("RSX_ENG_REUSE");
        on = !(e && *e == '0') && !eng_draw_diag();
        for (size_t i = 0; on && i < sizeof k / sizeof k[0]; i++) if (getenv(k[i])) on = 0;
    }
    return on;
}

static void sink_end(void* user, const rsx_dispatch* r)
{
    u64 _st = eng_tsc();
    const u64 hf0_ = eng_hf_tsc();
    s_sink_calls++;
    s_gp_draw++;
    (void)user; (void)r;
    if (!g.ready || !dc.n_packets || !dc.fetch_ok) return;
    eng_arena_reset();
    /* Mixed geometry sources have no defined concatenation here. Reject the
     * whole group instead of drawing partial/misordered geometry. */
    if (dc.n_immediate && (dc.n_arr || dc.n_idx || dc.inl_bytes ||
                          r->inline_dropped != dc.inline_dropped_at_begin)) return;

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
    int scratch = 0;
    const int rebuild = eng_topology_rebuild(prim, 0, &scratch) != 0;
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
    else { const u64 t_ = eng_rdtsc(); eng_vertex_layout(&layout); s_gstage[0] += eng_rdtsc() - t_; }
    eng_geom geo;
    { const int why = eng_geom_get(&layout, prim, rebuild, &geo);
      STAGE(0);
      if (why) { ENG_DROP(why); return; } }
    const int indexed = geo.indices != NULL || geo.gpu_indexed;
    const u32 n_draw = geo.n_draw;

    rsx_be_render_state rs;
    if (same_state) rs = s_last.rs;
    else rsx_draw_engine_decode_render_state(&g.rsx, &rs);
    /* RSX_ENG_DBG=<bits>: neutralise one piece of render state for every draw,
     * to find which one is eating a frame that draws but shows nothing.
     * 1 depth test off, 2 culling off, 8 alpha test off, 16 stencil off,
     * 32 blending off, 64 write all colour channels, 128 depth compare
     * ALWAYS (test on, so depth is still written -- bit 1 stops the writes). */
    { static long s_dbg = -1;
      if (s_dbg < 0) { const char* e = getenv("RSX_ENG_DBG"); s_dbg = e ? strtol(e, 0, 0) : 0; }
      if (s_dbg) {
          if (s_dbg & 1)  rs.depth_test = 0;
          if (s_dbg & 2)  rs.cull_enable = 0;
          if (s_dbg & 8)  rs.alpha_test_enable = 0;
          if (s_dbg & 16) rs.stencil_enable = 0;
          if (s_dbg & 32) rs.blend_enable = 0;
          if (s_dbg & 64) rs.color_mask = 0x01010101u;
          if (s_dbg & 128) rs.depth_func = 0x0207u;   /* depth test ALWAYS: writes kept, every draw's depth seen */
      } }

    u32 targets[RSX_BE_MAX_COLOR_TARGETS];
    const u32 n_targets = eng_current_target_set(targets);
    if (!n_targets) { ENG_DROP(6); return; }
    const u32 target = targets[0];
    /* An empty scissor (a register written with a zero width or height, or a
     * rectangle wholly outside the target) draws nothing. The backend reads a
     * zero rectangle as no scissor, so the draw is dropped here (upstream
     * #811). In samples, as the viewport (eng_aa_grid). */
    u32 sc_rect[4];
    eng_scissor_rect_aa(aa, g.surfaces[target].w, g.surfaces[target].h, sc_rect);
    if (!sc_rect[2] || !sc_rect[3]) { ENG_DROP(10); return; }
    /* RSX_ENG_SKIP_TARGET=<hex>[,<hex>...]: drop every draw into those colour
     * targets -- which pass puts a given artefact on screen. */
    { static int n_sk = -1; static u32 sk[8];
      if (n_sk < 0) { n_sk = 0; const char* e = getenv("RSX_ENG_SKIP_TARGET");
                      while (e && *e && n_sk < 8) { sk[n_sk++] = (u32)strtoul(e, (char**)&e, 16); if (*e == ',') e++; else break; } }
      for (int i = 0; i < n_sk; i++) if (g.surfaces[target].offset == sk[i]) { ENG_DROP(6); return; } }
    /* RSX_ENG_SKIP_RANGE=<hex target>:<first>:<last>: drop that target's
     * draws numbered first..last within each frame -- bisects one draw. */
    { static int on = -1; static u32 st, sfirst, slast, n, fr;
      if (on < 0) { const char* e = getenv("RSX_ENG_SKIP_RANGE");
                    on = e && sscanf(e, "%x:%u:%u", &st, &sfirst, &slast) == 3; }
      if (on && g.surfaces[target].offset == st) {
          if (fr != g.frames) { fr = g.frames; n = 0; }
          const u32 k = n++;
          if (k >= sfirst && k <= slast) { ENG_DROP(6); return; }
      } }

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

    rsx_dsp_surface sf;
    rsx_dsp_viewport vp;
    eng_get_surface(&g.rsx, &sf);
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
    else pipeline = eng_pipeline_get(&layout, &rs, eng_surface_format(sf.color_format),
                                     n_targets, &pipeline_is_fixed, &tex_used, &fp_hash);
    if (!pipeline) { ENG_DROP(7); return; }
    if (fp_hash && eng_debug_fp(fp_hash, pipeline)) return;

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
    static int s_all_units = -1;     /* RSX_ENG_ALL_UNITS=1: resolve every enabled unit, as before */
    if (s_all_units < 0) { const char* e = getenv("RSX_ENG_ALL_UNITS"); s_all_units = e && *e == '1'; }
    /* RACiT resolves by eng_fp_tex_mask; upstream's tex_used is the same set for the game's
     * programs. A replacement can also sample unit 0 where the game's program doesn't (a
     * material shader reads its albedo's alpha and its material maps, which are found
     * through unit 0): resolved too when the game has it enabled. */
    const u32 fp_mask_ = reuse ? s_last.fp_mask : s_all_units ? 0xFFFFu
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
        const u32 lp = eng_pipeline_get(&layout, &rs, eng_surface_format(sf.color_format),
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
    if (eng_verify(8) && !s_all_units) {
        for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++) {
            if (!((fp_mask_ >> u) & 1u) || textures[u]) continue;
            rsx_dsp_texture t; rsx_dsp_get_texture(&g.rsx, u, &t);
            static u64 seen[512]; const u64 k = ((u64)t.offset << 20) ^ ((u64)t.format << 8) ^ u ^ ((u64)t.enabled << 63);
            u32 i = (u32)(k % 509u); int known = 0;
            for (u32 j = 0; j < 8; j++) if (seen[(i + j) % 512] == k) { known = 1; break; } else if (!seen[(i + j) % 512]) { seen[(i + j) % 512] = k; break; }
            if (!known)
                fprintf(stderr, "[verify] draw samples unit %u with nothing bound: %s, %u:0x%08X %ux%u fmt 0x%02X (frame %u)%c",
                        u, t.enabled ? "enabled" : "DISABLED unit", t.location, t.offset, t.width, t.height, t.format, g.frames, 10);
        }
    }
    const u64 _tv = eng_rdtsc();
    static u32 vm_gen = ~0u, vm_mask;
    if (vm_gen != g.rsx.vtex_gen) { vm_mask = eng_vtex_mask(); vm_gen = g.rsx.vtex_gen; }
    const u32 vtex_mask = reuse ? 0u : sink_bind_vertex_textures(vm_mask, vtextures, vsamplers);
    s_tsub[3] += eng_rdtsc() - _tv;

    /* (eng_pipeline_get ran before the textures, as upstream has it.) */
    STAGE(2);
    STAGE(3);
    u64 _ct = _st;
    ENG_DROP(8);                                   /* not a drop: reached the backend */

    /* The transform constant block, then the viewport epilogue the vertex
     * program's tail multiplies by: RSX window coordinates mapped into the
     * host's clip space. */
    const float W = sf.clip_w ? (float)sf.clip_w : (float)g.width;
    const float H = sf.clip_h ? (float)sf.clip_h : (float)g.height;
    /* The guest viewport is in pixels; an antialiased surface's clip is in
     * samples (aa_sx x aa_sy per pixel), so map NDC over the pixel extent. */
    const float Wv = W / (float)sf.aa_sx;
    const float Hv = H / (float)sf.aa_sy;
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
          u32 ix = 0u, first = 0u;
          if (dc.n_idx) {
              rsx_dsp_index_array ia; memset(&ia, 0, sizeof ia);
              rsx_dsp_get_index_array(&g.rsx, &ia);
              ix = ia.offset ^ ia.location << 31; first = dc.idx[0].first;
          } else if (dc.n_arr) first = dc.arr[0].first;
          a = (rsx_dsp_reg(&g.rsx, 0x1680u) ^ (rsx_dsp_reg(&g.rsx, 0x1740u) * 0x9E3779B1u)
               ^ (ix * 0x85EBCA77u) ^ (first * 0xC2B2AE3Du)) | 1u;
      }
      s = rsx_wind_draw ? rsx_wind_draw(a, s_pipe_wind, s) : 0u;
      memcpy(&xf[3], &s, 4); }
    if (vp.scale[0] != 0.0f || vp.translate[0] != 0.0f) {
        xf[0] = vp.scale[0] / (Wv * 0.5f);
        xf[1] = -(vp.scale[1] / (Hv * 0.5f));
        xf[2] = vp.scale[2];
        xf[4] = (vp.translate[0] - Wv * 0.5f) / (Wv * 0.5f);
        xf[5] = -((vp.translate[1] - Hv * 0.5f) / (Hv * 0.5f));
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
        s_const_dirty_draws++; s_const_dirty_slots += g.rsx.const_dirty_hi - g.rsx.const_dirty_lo;
        g.rsx.const_dirty_lo = g.rsx.const_dirty_hi = 0;
        s_vp_cb_changed = 1;
    }
    if (memcmp(g.vp_cb + RSX_DSP_NUM_CONSTANTS * 16u, xf, sizeof xf)) {
        memcpy(g.vp_cb + RSX_DSP_NUM_CONSTANTS * 16u, xf, sizeof xf);
        eng_vp_dirty(RSX_DSP_NUM_CONSTANTS * 16u, RSX_DSP_NUM_CONSTANTS * 16u + (u32)sizeof xf);
        s_vp_cb_changed = 1;
    }
    CSTAGE(0);

    if (__builtin_expect(eng_draw_diag(), 0)) {   /* RSX_ENG_TRACE_*: off unless asked for */
    /* RSX_ENG_TRACE_TARGETS=1: per frame, how many draws went to each target
     * set (printed every 120 presents by eng_targets_report). */
    { int found = 0; const u32 aa_mode = (rsx_dsp_reg(&g.rsx, 0x0208u) >> 12) & 0xFu;   /* SURFACE_FORMAT antialias */
      for (u32 i = 0; i < s_tt_n; i++)
          if (s_tt[i].slot == target && s_tt[i].n == n_targets && s_tt[i].zslot == zslot && s_tt[i].aa == aa_mode) { s_tt[i].count++; found = 1; break; }
      if (!found && s_tt_n < 48) { s_tt[s_tt_n].slot = target; s_tt[s_tt_n].n = n_targets; s_tt[s_tt_n].zslot = zslot;
                                   s_tt[s_tt_n].aa = aa_mode; s_tt[s_tt_n].count = 1; s_tt_n++; } }

    /* RSX_ENG_TRACE_OFFSET=<hex>: describe the draws aimed at the colour target
     * at that offset -- what each one samples and with which state -- from
     * present RSX_ENG_TRACE_AFTER on, RSX_ENG_TRACE_MAX lines (default 48).
     * For following a picture from one render target to the next. */
    /* RSX_ENG_TRACE_TEX=<hex>: the same, for every draw (into any target)
     * that samples a texture at that offset -- who reads a buffer. */
    { static long s_to = -2, s_after = 0, s_max = 48, s_tt_off = -1; static long s_tn = 0;
      if (s_to == -2) { const char* e = getenv("RSX_ENG_TRACE_OFFSET"); s_to = e ? (long)strtoul(e, 0, 16) : -1;
                        const char* t = getenv("RSX_ENG_TRACE_TEX");    s_tt_off = t ? (long)strtoul(t, 0, 16) : -1;
                        const char* a = getenv("RSX_ENG_TRACE_AFTER"); if (a) s_after = atol(a);
                        const char* m = getenv("RSX_ENG_TRACE_MAX");   if (m) s_max = atol(m); }
      /* RSX_ENG_TRACE_FILE=<file>: anything written there while the game runs
       * restarts the trace at the next frame (budget RSX_ENG_TRACE_MAX again;
       * the file is emptied once read) -- trace the moment you want, not the
       * level start. */
      { static const char* tf = (const char*)-1; static u32 tchk = ~0u;
        if (tf == (const char*)-1) { tf = getenv("RSX_ENG_TRACE_FILE"); if (tf) s_after = 0x7FFFFFFF; }
        if (tf && g.frames != tchk && g.frames % 15u == 0u) {
            tchk = g.frames;
            FILE* f = fopen(tf, "rb");
            if (f) { const int c = fgetc(f); fclose(f);
                     if (c != EOF) { f = fopen(tf, "wb"); if (f) fclose(f);
                                     s_after = (long)g.frames + 1; s_tn = 0; s_clearlog_from = g.frames + 1u;
                                     fprintf(stderr, "[rsx trace] file: tracing from frame %ld%c", s_after, 10); } } } }
      int samples_it = 0;
      if (s_tt_off >= 0)
          for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++) {
              if (!(tex_mask & (1u << u))) continue;
              rsx_dsp_texture t; rsx_dsp_get_texture(&g.rsx, u, &t);
              if (t.offset == (u32)s_tt_off) { samples_it = 1; break; }
          }
      /* RSX_ENG_TRACE_PIPE=<hex key>: the draws with that pipeline. */
      static u64 s_tpk = 1;
      if (s_tpk == 1) { const char* k = getenv("RSX_ENG_TRACE_PIPE"); s_tpk = k ? strtoull(k, 0, 16) : 0; }
      /* RSX_ENG_TRACE_PRIM=<n>[:<blend sfactor hex>]: the draws of that
       * primitive type (8 = quads: A Crack in Time's particles), optionally
       * only those blending with that source factor. */
      static long s_tprim = -2; static long s_tsf = -1, s_ttg = -1;
      if (s_tprim == -2) { const char* p = getenv("RSX_ENG_TRACE_PRIM"); s_tprim = p ? atol(p) : -1;
                           const char* c = p ? strchr(p, ':') : NULL; if (c && c[1] && c[1] != ':') s_tsf = (long)strtoul(c + 1, 0, 16);
                           const char* c2 = c ? strchr(c + 1, ':') : NULL; if (c2) s_ttg = (long)strtoul(c2 + 1, 0, 16); }
      const int prim_hit = s_tprim >= 0 && (long)prim == s_tprim &&
                           (s_tsf < 0 || (rs.blend_enable && (long)rs.sf_rgb == s_tsf)) &&
                           (s_ttg < 0 || g.surfaces[target].offset == (u32)s_ttg);
      if (((s_to >= 0 && g.surfaces[target].offset == (u32)s_to) || samples_it || eng_trace_width_ok(g.surfaces[target].w) ||
           (s_tpk && s_last_pipe_key == s_tpk) || prim_hit) &&
          (long)g.frames >= s_after && s_tn < s_max && eng_trace_period_ok() && eng_trace_per_pipe_ok(s_last_pipe_key)) {
          s_tn++;
          { u64 pk = 0; for (u32 i = 0; i < g.n_pipelines; i++) if (g.pipelines[i].handle == pipeline) { pk = g.pipelines[i].key; break; }
            fprintf(stderr, "[rsx trace]   pipeline %016llx\n", (unsigned long long)pk); }
          fprintf(stderr, "[rsx trace] frame %u -> %08X %ux%u (x%u targets) prim %u n=%u | blend %u (%X,%X) depth t%u w%u f%X"
                          " alpha %u cull %u mask %08X | vp scale %.1f,%.1f tr %.1f,%.1f clip %ux%u\n",
                  g.frames, g.surfaces[target].offset, g.surfaces[target].w, g.surfaces[target].h, n_targets,
                  (unsigned)prim, n_draw, rs.blend_enable, rs.sf_rgb, rs.df_rgb, rs.depth_test, rs.depth_write,
                  rs.depth_func, rs.alpha_test_enable, rs.cull_enable, rs.color_mask,
                  vp.scale[0], vp.scale[1], vp.translate[0], vp.translate[1], sf.clip_w, sf.clip_h);
          { const u32 cmin = rsx_dsp_reg(&g.rsx, 0x0394), cmax = rsx_dsp_reg(&g.rsx, 0x0398);
            float fmin, fmax; memcpy(&fmin, &cmin, 4); memcpy(&fmax, &cmax, 4);
            fprintf(stderr, "[rsx trace]     vp z scale %.6f tr %.6f | clip min %g max %g | zminmax ctrl %X%c",
                    vp.scale[2], vp.translate[2], fmin, fmax, rsx_dsp_reg(&g.rsx, 0x1D78), 10); }
          /* RSX_ENG_TRACE_REGS=1: every non-zero register below the texture block, to diff two draws' state. */
          { static int tr = -1; if (tr < 0) tr = getenv("RSX_ENG_TRACE_REGS") ? 1 : 0;
            if (tr) { fprintf(stderr, "[rsx trace]     regs");
                      for (u32 m = 0x100u; m < 0x2000u; m += 4u) { if (m >= 0x1A00u && m < 0x1C00u) continue;
                          const u32 v = rsx_dsp_reg(&g.rsx, m); if (v) fprintf(stderr, " %04X=%X", m, v); }
                      fputc(10, stderr); } }
          fprintf(stderr, "[rsx trace]     shader packer %08X (sRGB write %u) | targets", rsx_dsp_reg(&g.rsx, 0x1FECu),
                  rsx_dsp_reg(&g.rsx, 0x1FECu) & 1u);
          for (u32 i = 0; i < n_targets; i++)
              fprintf(stderr, " %08X/fmt %X", g.surfaces[targets[i]].offset, g.surfaces[targets[i]].rsx_fmt);
          fputc(10, stderr);
          for (u32 ai = 0; ai < 16; ai++) {
              rsx_dsp_vertex_attr va; rsx_dsp_get_vertex_attr(&g.rsx, ai, &va);
              if (!va.type || !va.size) continue;
              fprintf(stderr, "[rsx trace]     attr%u type %u size %u stride %u freq %u off 0x%08X loc %u%c", ai, va.type, va.size,
                      va.stride, va.frequency, va.offset, va.location, 10);
          }
          { static const u32 cl[] = { 0, 8, 9, 10, 11, 18, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40 };
            for (u32 k = 0; k < sizeof cl / sizeof cl[0]; k++) {
                const float* c = (const float*)g.rsx.constants[cl[k]];
                fprintf(stderr, "[rsx trace]     vc%u %g %g %g %g%c", cl[k], c[0], c[1], c[2], c[3], 10);
            }
            /* RSX_ENG_TRACE_VC=3,4,5,20: further vertex constants by index. */
            { static const char* ex = (const char*)1;
              if (ex == (const char*)1) ex = getenv("RSX_ENG_TRACE_VC");
              /* "all": every non-zero constant, full precision (for running a
               * traced draw's vertex program on the CPU) */
              if (ex && !strcmp(ex, "all"))
                  for (u32 ci = 0; ci < 512; ci++) { const float* c = (const float*)g.rsx.constants[ci];
                      if (c[0] != 0.0f || c[1] != 0.0f || c[2] != 0.0f || c[3] != 0.0f)
                          fprintf(stderr, "[rsx trace]     vc%u %.9g %.9g %.9g %.9g%c", ci, c[0], c[1], c[2], c[3], 10); }
              for (const char* q = (ex && !strcmp(ex, "all")) ? NULL : ex; q && *q; ) {
                  char* e_; const unsigned long ci = strtoul(q, &e_, 10);
                  if (e_ == q) break;
                  if (ci < 512) { const float* c = (const float*)g.rsx.constants[ci];
                      fprintf(stderr, "[rsx trace]     vc%lu %.9g %.9g %.9g %.9g%c", ci, c[0], c[1], c[2], c[3], 10); }
                  q = *e_ ? e_ + 1 : e_;
              } } }
          /* Every input slot of vertex 0, decoded, and the first raw bytes
           * of its attribute in guest memory. */
          if (geo.verts && layout.stride >= 16)
              for (u32 sl = 0; sl < layout.count; sl++) {
                  const float* fv = (const float*)(geo.verts + sl * 16u);
                  const u32 ai = layout.attrs[sl];
                  rsx_dsp_vertex_attr va; rsx_dsp_get_vertex_attr(&g.rsx, ai, &va);
                  const u8* rb = va.type ? eng_guest_ptr(NULL, va.location,
                      rsx_dsp_vertex_data_base_offset(&g.rsx) + va.offset, 8) : NULL;
                  fprintf(stderr, "[rsx trace]     v0 attr%u = %g %g %g %g  raw %02X %02X %02X %02X %02X %02X %02X %02X%c", ai,
                          fv[0], fv[1], fv[2], fv[3], rb ? rb[0] : 0, rb ? rb[1] : 0, rb ? rb[2] : 0, rb ? rb[3] : 0,
                          rb ? rb[4] : 0, rb ? rb[5] : 0, rb ? rb[6] : 0, rb ? rb[7] : 0, 10);
              }
          if (geo.verts && layout.stride >= 16) {
              const float* fv = (const float*)geo.verts;
              fprintf(stderr, "[rsx trace]     decoded v0 a0: %g %g %g %g | v1 a0: %g %g %g %g%c", fv[0], fv[1], fv[2], fv[3],
                      geo.n_upload > 1 ? ((const float*)(geo.verts + layout.stride))[0] : 0.0f,
                      geo.n_upload > 1 ? ((const float*)(geo.verts + layout.stride))[1] : 0.0f,
                      geo.n_upload > 1 ? ((const float*)(geo.verts + layout.stride))[2] : 0.0f,
                      geo.n_upload > 1 ? ((const float*)(geo.verts + layout.stride))[3] : 0.0f, 10);
          }
          fprintf(stderr, "[rsx trace]     stencil %u func %X ref %02X mask %02X wmask %02X ops %X/%X/%X back %X %X/%X/%X two-sided %u | zeta %08X pitch %u (zslot %u)\n",
                  rs.stencil_enable, rs.s_func, rsx_dsp_reg(&g.rsx, M_STENCIL_FUNC_REF) & 0xFFu, rs.s_func_mask, rs.s_write_mask, rs.s_fail, rs.s_zfail, rs.s_zpass,
                  rs.bs_func, rs.bs_fail, rs.bs_zfail, rs.bs_zpass,
                  rs.stencil_two_sided, sf.zeta_offset, sf.zeta_pitch, zslot);
          { const u32 sh_ = rsx_dsp_reg(&g.rsx, M_SCISSOR_HORIZONTAL), sv_ = rsx_dsp_reg(&g.rsx, M_SCISSOR_VERTICAL);
            fprintf(stderr, "[rsx trace]     scissor %u,%u %ux%u  shader_window %08X  zeta_fmt %08X%c", sh_ & 0xFFFFu, sv_ & 0xFFFFu,
                    sh_ >> 16, sv_ >> 16, rsx_dsp_reg(&g.rsx, 0x1D88), rsx_dsp_reg(&g.rsx, 0x0208), 10); }
          /* RSX_ENG_TRACE_VERTS=n: the first n decoded vertices of every
           * traced draw (default: 4, and only for the first 6 draws). */
          static int s_trace_verts = -1;
          if (s_trace_verts < 0) { const char* e_ = getenv("RSX_ENG_TRACE_VERTS"); s_trace_verts = e_ ? atoi(e_) : 0; }
          if ((n_draw <= 6 || s_trace_verts > 0) && geo.verts && layout.stride >= 16) {
              const u32 nv = s_trace_verts > 0 ? (u32)s_trace_verts : 4u;
              for (u32 vi = 0; vi < geo.n_upload && vi < nv; vi++) {
                  const float* fv = (const float*)(geo.verts + (u64)vi * layout.stride);
                  fprintf(stderr, "[rsx trace]     v%u (stride %u):", vi, layout.stride);
                  for (u32 k = 0; k < 40 && k * 4 < layout.stride; k++) fprintf(stderr, k % 4 ? " %.9g" : " | %.9g", fv[k]);
                  fprintf(stderr, "\n");
              }
          }
          for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++) {
              if (!(tex_mask & (1u << u))) continue;
              rsx_dsp_texture t;
              rsx_dsp_get_texture(&g.rsx, u, &t);
              const char* src = "texture cache";
              for (u32 i = 0; i < g.n_surfaces; i++)
                  if (g.surfaces[i].handle && g.surfaces[i].location == t.location && g.surfaces[i].offset == t.offset)
                      { src = (i == target) ? "ITS OWN TARGET (not sampled)" : "render target"; break; }
              for (u32 i = 0; i < g.n_zdepths; i++)
                  if (g.zdepths[i].location == t.location && g.zdepths[i].offset == t.offset) { src = "depth buffer"; break; }
              fprintf(stderr, "[rsx trace]     tex%u loc %u offset %08X %ux%u fmt 0x%X pitch %u zfunc %u filter %08X remap %04X wrap %08X border %08X <- %s\n",
                      u, t.location, t.offset, t.width, t.height, t.format, t.pitch, (t.wrap >> 28) & 7u, t.filter,
                      t.remap & 0xFFFFu, t.wrap, t.border_color, s_tex_src[u] && *s_tex_src[u] ? s_tex_src[u] : src);
              if (s_tex_src[u] && !strcmp(s_tex_src[u], "colour target") && s_tex_src_slot[u] < g.n_surfaces)
                  fprintf(stderr, "[rsx trace]       (that target: %ux%u, written %d, surface format 0x%X)%c", g.surfaces[s_tex_src_slot[u]].w,
                          g.surfaces[s_tex_src_slot[u]].h, g.surfaces[s_tex_src_slot[u]].color_written,
                          g.surfaces[s_tex_src_slot[u]].rsx_fmt, 10);
          }
          for (u32 c = 0; c < g.fp_constants.count && c < 20; c++) {
              const float* fc = (const float*)g.fp_constants.values + c * 4u;
              fprintf(stderr, "[rsx trace]     fc%u %g %g %g %g%c", c, fc[0], fc[1], fc[2], fc[3], 10);
          }
          for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++)
              if ((tex_mask >> u) & 1u)
                  fprintf(stderr, "[rsx trace]     texp%u sub %.4f %.4f reint 0x%X%c", u, s_tex_sub[u][0], s_tex_sub[u][1], s_tex_reint[u], 10);
      } }
    }

    CSTAGE(1);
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
          for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++)
              if (((tex_mask >> u) & 1u) && s_tex_src[u] && *s_tex_src[u] && strcmp(s_tex_src[u], "texture cache"))
                  d.rt_tex_mask |= 1u << u;
          obs(&d);
      } }
    pd_note(targets, n_targets, zslot, &rs, pipeline, tex_mask);

    CSTAGE(2);
    u64 _bt = _ct;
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
    BSUB(0);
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
    BSUB(1);
    /* The backend keeps the block it was last given: an identical one (the
     * common case -- the same material draw after draw) is not sent again
     * through the worker's queue. */
    if (fp_bytes != s_ps_last_n || memcmp(s_ps_last, g.fp_cb, fp_bytes) != 0) {
        g.be->bind_ps_constants(g.be->user, g.fp_cb, fp_bytes);
        if (s_ps_last_cap < fp_bytes) { u8* n = (u8*)realloc(s_ps_last, fp_bytes); if (n) { s_ps_last = n; s_ps_last_cap = fp_bytes; } }
        if (s_ps_last_cap >= fp_bytes) { memcpy(s_ps_last, g.fp_cb, fp_bytes); s_ps_last_n = fp_bytes; }
        else s_ps_last_n = 0;
    }
    BSUB(2);
    g.be->bind_textures(g.be->user, textures, samplers, tex_mask);
    g.be->bind_vertex_textures(g.be->user, vtextures, vsamplers, vtex_mask);
    BSUB(3);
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
    BSUB(4);
    CSTAGE(3);

    STAGE(4);
    g.surfaces[target].draws_since_present++;
    g.surfaces[target].last_clip = (sf.clip_w << 16) | sf.clip_h;
    if (geo.be16)
        g.be->draw_cached_vi16(g.be->user, geo.gpu, geo.n_upload, layout.stride, geo.be16, n_draw, geo.vofs);
    else if (geo.vb)
        g.be->draw_cached_vi(g.be->user, topology, geo.gpu, geo.n_upload, layout.stride, geo.indices, n_draw, geo.vofs);
    else if (geo.gpu && g.be->draw_cached)
        g.be->draw_cached(g.be->user, topology, geo.gpu, geo.n_upload, layout.stride, indexed ? n_draw : 0);
    else
        g.be->draw(g.be->user, topology, geo.verts, geo.n_upload, layout.stride,
                   geo.indices, indexed ? n_draw : 0);
    STAGE(5);
    s_hf.draws++; s_hf.sink_cyc += eng_hf_tsc() - hf0_;
    if (__builtin_expect(eng_draw_diag(), 0)) {   /* the per-draw diagnostics below, all off unless asked for */
    /* RSX_ENG_FRAMELOG_GATE=<file>: when that file appears, the next frame's
     * draws are logged -- target, depth buffer, pipeline and every texture
     * unit with where the engine bound it from -- and the file is removed.
     * One frame of a running game, on demand (no restart into the state). */
    { static const char* gate = (const char*)-1; static u32 chk = ~0u, log_frame = ~0u, nd;
      if (gate == (const char*)-1) gate = getenv("RSX_ENG_FRAMELOG_GATE");
      if (gate && chk != g.frames) {
          chk = g.frames;
          FILE* gf = fopen(gate, "rb");
          if (gf) { fclose(gf); remove(gate); log_frame = g.frames + 1u; nd = 0;
                    fprintf(stderr, "[framelog] armed for frame %u%c", log_frame, 10); }
      }
      if (gate && log_frame != ~0u && g.frames >= log_frame && g.frames < log_frame + 2u && nd < 6000u) {
          char line[2000];
          int p = snprintf(line, sizeof line, "[framelog] f%u d%u prim %u n %u tgt %u:%08X %ux%u fmt %d cm %X z %08X pipe %016llx |",
                           g.frames, nd++, (unsigned)prim, n_draw, g.surfaces[target].location, g.surfaces[target].offset,
                           g.surfaces[target].w, g.surfaces[target].h, (int)g.surfaces[target].fmt, (unsigned)rs.color_mask,
                           zslot != ENG_INVALID ? g.zdepths[zslot].offset : 0u, (unsigned long long)s_last_pipe_key);
          for (u32 u = 0; u < RSX_BE_MAX_TEXTURES && p < (int)sizeof line - 160; u++) {
              if (!(tex_mask & (1u << u))) continue;
              rsx_dsp_texture tt; rsx_dsp_get_texture(&g.rsx, u, &tt);
              p += snprintf(line + p, sizeof line - (size_t)p, " t%u %u:%08X %ux%u f%02X L%u p%u r%04X w%08X b%08X<%s", u, tt.location, tt.offset,
                            tt.width, tt.height, tt.format, tt.mipmaps, tt.pitch, tt.remap & 0xFFFFu, tt.wrap, tt.border_color,
                            s_tex_src[u] && *s_tex_src[u] ? s_tex_src[u] : "?");
          }
          fprintf(stderr, "%s%c", line, 10);
          /* RSX_ENG_FRAMELOG_DUMP=<dir>: each distinct texture of the logged
           * frame as its raw guest bytes (the whole mip chain), for offline
           * decoding: tex_<loc>_<off>_<w>x<h>_f<fmt>_L<levels>_p<pitch>.bin */
          { static const char* dd = (const char*)-1; static u32 seen[512], ns, seen_frame = ~0u;
            if (dd == (const char*)-1) dd = getenv("RSX_ENG_FRAMELOG_DUMP");
            if (dd) {
                if (seen_frame != log_frame) { seen_frame = log_frame; ns = 0; }
                for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++) {
                    if (!(tex_mask & (1u << u))) continue;
                    rsx_dsp_texture tt; rsx_dsp_get_texture(&g.rsx, u, &tt);
                    const u32 key = tt.offset ^ (tt.location << 31) ^ (tt.format << 24);
                    int dup = 0; for (u32 k = 0; k < ns; k++) if (seen[k] == key) { dup = 1; break; }
                    if (dup || ns >= 512u) continue;
                    seen[ns++] = key;
                    const u32 span = eng_texture_span(tt.format & 0x9Fu, tt.width, tt.height, tt.mipmaps ? tt.mipmaps : 1u, tt.pitch, tt.cubemap);
                    const u8* src = span ? eng_guest_ptr(NULL, tt.location, tt.offset, span) : NULL;
                    if (!src) continue;
                    char path[700];
                    snprintf(path, sizeof path, "%s/f%u_tex_%u_%08X_%ux%u_f%02X_L%u_p%u.bin", dd, log_frame, tt.location, tt.offset,
                             tt.width, tt.height, tt.format, tt.mipmaps, tt.pitch);
                    FILE* tf = fopen(path, "wb");
                    if (tf) { fwrite(src, 1, span, tf); fclose(tf); }
                }
            } }
      } }
    /* RSX_ENG_ZPROBE_W=<width>: after each draw into a target that wide (one
     * frame in 300), the minimum of its depth buffer -- did the draw write? */
    { static long zw = -1; if (zw < 0) { const char* e = getenv("RSX_ENG_ZPROBE_W"); zw = e ? atol(e) : 0; }
      if (zw > 0 && g.surfaces[target].w == (u32)zw && g.frames % 300 == 0 && zslot != ENG_INVALID && g.be->readback) {
          eng_zdepth* z = &g.zdepths[zslot];
          const u32 snap = eng_zdepth_snapshot(zslot);
          const u32 w = z->used_w ? z->used_w : z->w, h = z->used_h ? z->used_h : z->h;
          float* px = snap ? (float*)malloc((size_t)w * h * 4u) : NULL;
          if (px) {
              g.be->readback(g.be->user, snap, 0, 0, w, h, px, w * 4u);
              double mn = 2; u64 far_ = 0; for (u64 i = 0; i < (u64)w * h; i++) { if (px[i] < mn) mn = px[i]; if (px[i] >= 0.999999f) far_++; }
              fprintf(stderr, "[zprobe] frame %u 0x%08X n=%u depth t%u w%u f%X cull %u: min %.5f far %.1f%% (had_write %d)%c", g.frames, z->offset, n_draw,
                      rs.depth_test, rs.depth_write, rs.depth_func, rs.cull_enable, mn, 100.0 * far_ / ((double)w * h), z->had_write, 10);
              free(px);
          } else fprintf(stderr, "[zprobe] frame %u 0x%08X n=%u: no snapshot (had_write %d)%c", g.frames, z->offset, n_draw, z->had_write, 10);
      } }
    /* RSX_ENG_PPM_AT=<hex trigger target>:<hex surface>[,<hex surface>...]:<dir>
     * at the first draw into the trigger target in one frame per
     * RSX_ENG_PPM_EVERY (1200), each surface at those addresses as an image --
     * what a pass sees in the buffers it reads. Trigger FFFFFFFF: any 1280-wide
     * target (the display buffers, drawn once the 3D frame is complete). */
    { static int on = -1; static u32 trig, surfs[8], nsurf, last = ~0u, every = 1200; static char dir[400];
      if (on < 0) { const char* e = getenv("RSX_ENG_PPM_AT"); char list[200] = { 0 };
                    on = e && sscanf(e, "%x:%199[0-9A-Fa-fx,]:%399s", &trig, list, dir) == 3;
                    for (char* p = list; on && *p && nsurf < 8; ) { char* q; surfs[nsurf++] = (u32)strtoul(p, &q, 16); p = *q == ',' ? q + 1 : q; if (q == p && *p) break; }
                    const char* ev = getenv("RSX_ENG_PPM_EVERY"); if (ev && atol(ev) > 0) every = (u32)atol(ev); }
      if (on && (trig == 0xFFFFFFFFu ? g.surfaces[target].w == 1280u : g.surfaces[target].offset == trig) &&
          g.frames % every == 0 && last != g.frames && g.be->readback) {
          last = g.frames;
          for (u32 i = 0; i < g.n_surfaces; i++) {
              int want = 0; for (u32 k = 0; k < nsurf; k++) if (g.surfaces[i].offset == surfs[k]) want = 1;
              const u32 surf = g.surfaces[i].offset;
              if (!want || !g.surfaces[i].handle) continue;
              const u32 w = g.surfaces[i].w, h = g.surfaces[i].h;
              u8* img = (u8*)malloc((size_t)w * h * 4u);
              if (!img) break;
              g.be->readback(g.be->user, g.surfaces[i].handle, 0, 0, w, h, img, w * 4u);
              char path[600]; snprintf(path, sizeof path, "%s/at_%u_%08X_%u.ppm", dir, g.frames, surf, i);
              FILE* f = fopen(path, "wb");
              if (f) { fprintf(f, "P6 %u %u 255%c", w, h, 10);
                       for (size_t k = 0; k < (size_t)w * h; k++) fwrite(img + k * 4u, 1, 3, f);
                       fclose(f); }
              snprintf(path, sizeof path, "%s/at_%u_%08X_%u_alpha.pgm", dir, g.frames, surf, i);
              f = fopen(path, "wb");
              if (f) { fprintf(f, "P5 %u %u 255%c", w, h, 10);
                       for (size_t k = 0; k < (size_t)w * h; k++) fputc(img[k * 4u + 3], f);
                       fclose(f); }
              free(img);
          }
      } }
    /* RSX_ENG_PPM_AT2: a second, independent RSX_ENG_PPM_AT (same syntax, files
     * b_*): two moments of one frame, e.g. a pass's output and the final scene. */
    { static int on = -1; static u32 trig, surfs[8], nsurf, last = ~0u, every = 1200; static char dir[400];
      if (on < 0) { const char* e = getenv("RSX_ENG_PPM_AT2"); char list[200] = { 0 };
                    on = e && sscanf(e, "%x:%199[0-9A-Fa-fx,]:%399s", &trig, list, dir) == 3;
                    for (char* p = list; on && *p && nsurf < 8; ) { char* q; surfs[nsurf++] = (u32)strtoul(p, &q, 16); p = *q == ',' ? q + 1 : q; if (q == p && *p) break; }
                    const char* ev = getenv("RSX_ENG_PPM_EVERY"); if (ev && atol(ev) > 0) every = (u32)atol(ev); }
      if (on && (trig == 0xFFFFFFFFu ? g.surfaces[target].w == 1280u : g.surfaces[target].offset == trig) &&
          g.frames % every == 0 && last != g.frames && g.be->readback) {
          last = g.frames;
          for (u32 i = 0; i < g.n_surfaces; i++) {
              int want = 0; for (u32 k = 0; k < nsurf; k++) if (g.surfaces[i].offset == surfs[k]) want = 1;
              const u32 surf = g.surfaces[i].offset;
              if (!want || !g.surfaces[i].handle) continue;
              const u32 w = g.surfaces[i].w, h = g.surfaces[i].h;
              u8* img = (u8*)malloc((size_t)w * h * 4u);
              if (!img) break;
              g.be->readback(g.be->user, g.surfaces[i].handle, 0, 0, w, h, img, w * 4u);
              char path[600]; snprintf(path, sizeof path, "%s/b_%u_%08X_%u.ppm", dir, g.frames, surf, i);
              FILE* f = fopen(path, "wb");
              if (f) { fprintf(f, "P6 %u %u 255%c", w, h, 10);
                       for (size_t k = 0; k < (size_t)w * h; k++) fwrite(img + k * 4u, 1, 3, f);
                       fclose(f); }
              snprintf(path, sizeof path, "%s/b_%u_%08X_%u_alpha.pgm", dir, g.frames, surf, i);
              f = fopen(path, "wb");
              if (f) { fprintf(f, "P5 %u %u 255%c", w, h, 10);
                       for (size_t k = 0; k < (size_t)w * h; k++) fputc(img[k * 4u + 3], f);
                       fclose(f); }
              free(img);
          }
      } }
    /* RSX_ENG_PROBE=<hex target>:<x>:<y>[:<frame period>]: after every draw
     * into that target in one frame per period, its pixel (x, y) read back. */
    /* Optional :<from>:<to>: only frames in that range (a cutscene that
     * always plays at the same frame after the level loads). */
    { static int on = -1; static u32 pt, px_, py_, per = 600, pfrom = 0, pto = 0xFFFFFFFFu;
      if (on < 0) { const char* e = getenv("RSX_ENG_PROBE");
                    on = e && sscanf(e, "%x:%u:%u:%u:%u:%u", &pt, &px_, &py_, &per, &pfrom, &pto) >= 3; if (!per) per = 600; }
      /* RSX_ENG_PROBE_FILE=<file>: "x y [hex target]" written there while the
       * game runs probes that pixel in the next frames (the file is emptied
       * once read) -- a pixel picked from a screenshot of the same run, when
       * the scene does not repeat between runs. "s x y": a SCREEN pixel
       * (display size), scaled into each target -- the scene renders at
       * 960x704 2x-MSAA (1920x704) and its masks at 960x704, so one x,y is a
       * different place in each. */
      static int pscreen; static u32 psx, psy;
      { static const char* pfile = (const char*)-1; static u32 last_chk = ~0u;
        if (pfile == (const char*)-1) pfile = getenv("RSX_ENG_PROBE_FILE");
        if (pfile && g.frames != last_chk && g.frames % 15u == 0u) {
            last_chk = g.frames;
            FILE* f = fopen(pfile, "rb");
            if (f) {
                u32 x = 0, y = 0, t = 0; char head[8] = { 0 };
                int n = fscanf(f, "%7s", head);
                pscreen = n == 1 && head[0] == 's';
                if (pscreen) n = fscanf(f, "%u %u %x", &x, &y, &t);
                else if (n == 1) n = sscanf(head, "%u", &x) == 1 ? 1 + fscanf(f, "%u %x", &y, &t) : 0;
                fclose(f);
                if (n >= 2) {
                    psx = x; psy = y;
                    px_ = x; py_ = y; pt = n >= 3 ? t : 0u; on = 1; per = 1; pfrom = g.frames + 1u; pto = g.frames + 4u;   /* a few presents: not all carry the scene */
                    f = fopen(pfile, "wb"); if (f) fclose(f);
                    fprintf(stderr, "[probe] file: pixel (%u,%u) target %08X in frames %u-%u%c", x, y, pt, pfrom, pto, 10);
                }
            }
        } }
      if (pscreen && g.width && g.height) {
          px_ = (u32)((u64)psx * g.surfaces[target].w / g.width);
          py_ = (u32)((u64)psy * g.surfaces[target].h / g.height);
      }
      if (on && (pt ? g.surfaces[target].offset == pt : (pscreen ? g.surfaces[target].w >= 480u : g.surfaces[target].w >= 900u)) && g.frames % per == 0 && g.frames >= pfrom && g.frames <= pto && g.be->readback &&
          px_ < g.surfaces[target].w && py_ < g.surfaces[target].h) {
          u8 pv[4] = { 0, 0, 0, 0 };
          g.be->readback(g.be->user, g.surfaces[target].handle, px_, py_, 1, 1, pv, 4);
          fprintf(stderr, "[probe] frame %u prim %u n=%u stencil %u -> (%u,%u) = %u %u %u %u pipe %016llx blend %u %X/%X tgt %08X %ux%u%c", g.frames, (unsigned)prim, n_draw,
                  rs.stencil_enable, px_, py_, pv[0], pv[1], pv[2], pv[3], (unsigned long long)s_last_pipe_key,
                  rs.blend_enable, rs.sf_rgb, rs.df_rgb, g.surfaces[target].offset, g.surfaces[target].w, g.surfaces[target].h, 10);
          /* ... and the bound depth buffer's snapshot and as-colour bytes there. */
          if (zslot != ENG_INVALID) {
              eng_zdepth* z = &g.zdepths[zslot];
              float zf = -1.0f; u8 ac[4] = { 0, 0, 0, 0 };
              /* a fresh snapshot: the kept one is the last pass's copy, not this draw's depth */
              { const u32 snap = eng_zdepth_snapshot(zslot);
                if (snap) g.be->readback(g.be->user, snap, px_, py_, 1, 1, &zf, 4);
                else if (z->snapshot) g.be->readback(g.be->user, z->snapshot, px_, py_, 1, 1, &zf, 4); }
              if (z->as_color) g.be->readback(g.be->user, z->as_color, px_, py_, 1, 1, ac, 4);
              fprintf(stderr, "[probe]   zeta 0x%08X snapshot %.7f (x2^24 %.0f) as-colour RGBA %u %u %u %u -> A,R,G %u%c",
                      z->offset, zf, zf * 16777215.0f, ac[0], ac[1], ac[2], ac[3],
                      ((u32)ac[3] << 16) | ((u32)ac[0] << 8) | ac[1], 10);
          }
          /* RSX_ENG_PROBE_UNITS=1: a 24x48 block around (x, y) too; every draw
           * that changes it prints the block's mean colour, its texture units
           * (address, format, remap, where the engine bound each from) and
           * fc0..fc11 -- what a character's colour is made of, frame by frame. */
          { static int pu = -1; static u8 prev[24 * 48 * 4]; static u32 prev_frame = ~0u;
            if (pu < 0) pu = getenv("RSX_ENG_PROBE_UNITS") ? 1 : 0;
            const u32 bw = 24u, bh = 48u, bx = px_ >= bw / 2u ? px_ - bw / 2u : 0u, by = py_ >= bh / 2u ? py_ - bh / 2u : 0u;
            if (pu && bx + bw <= g.surfaces[target].w && by + bh <= g.surfaces[target].h) {
                u8 cur[24 * 48 * 4];
                if (!g.be->readback(g.be->user, g.surfaces[target].handle, bx, by, bw, bh, cur, bw * 4u)) {
                    u32 changed = 0; u64 sr = 0, sg = 0, sb = 0;
                    for (u32 k = 0; k < bw * bh; k++) {
                        const int d = abs((int)cur[k * 4] - (int)prev[k * 4]) + abs((int)cur[k * 4 + 1] - (int)prev[k * 4 + 1]) +
                                      abs((int)cur[k * 4 + 2] - (int)prev[k * 4 + 2]);
                        changed += d > 24; sr += cur[k * 4]; sg += cur[k * 4 + 1]; sb += cur[k * 4 + 2];
                    }
                    if (prev_frame != g.frames || changed >= 8) {
                        fprintf(stderr, "[probe-units] frame %u pipe %016llx: %u px changed, block mean RGB %llu %llu %llu%c", g.frames,
                                (unsigned long long)s_last_pipe_key, changed, (unsigned long long)(sr / (bw * bh)),
                                (unsigned long long)(sg / (bw * bh)), (unsigned long long)(sb / (bw * bh)), 10);
                        for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++) {
                            if (!(tex_mask & (1u << u))) continue;
                            rsx_dsp_texture tt; rsx_dsp_get_texture(&g.rsx, u, &tt);
                            fprintf(stderr, "[probe-units]   tex%u %u:%08X %ux%ux%u dim %u pitch %u fmt 0x%X remap %04X filter %08X addr %08X <- %s%c", u, tt.location, tt.offset,
                                    tt.width, tt.height, tt.depth, tt.dimension, tt.pitch, tt.format, tt.remap & 0xFFFFu, tt.filter, tt.wrap,
                                    s_tex_src[u] && *s_tex_src[u] ? s_tex_src[u] : "?", 10);
                        }
                        for (u32 c = 0; c < g.fp_constants.count && c < 12; c++) {
                            const float* fc = (const float*)g.fp_constants.values + c * 4u;
                            fprintf(stderr, "[probe-units]   fc%u %g %g %g %g%c", c, fc[0], fc[1], fc[2], fc[3], 10);
                        }
                    }
                    memcpy(prev, cur, sizeof cur); prev_frame = g.frames;
                }
            } }
          /* RSX_ENG_PROBE_RECT=x,y,w,h: that block too, one character per 1x3
           * pixels ('#' dark, '+' mid, '.' light) -- a shape, not a point. */
          { static int rr = -1; static u32 rx, ry, rw, rh;
            if (rr < 0) { const char* e = getenv("RSX_ENG_PROBE_RECT"); rr = e && sscanf(e, "%u,%u,%u,%u", &rx, &ry, &rw, &rh) == 4; }
            if (rr && rx + rw <= g.surfaces[target].w && ry + rh <= g.surfaces[target].h) {
                u8* blk = (u8*)malloc((size_t)rw * rh * 4u);
                if (blk) {
                    g.be->readback(g.be->user, g.surfaces[target].handle, rx, ry, rw, rh, blk, rw * 4u);
                    for (u32 y = 0; y < rh; y += 3) {
                        char line[512]; u32 n = 0;
                        for (u32 x = 0; x < rw && n < sizeof line - 1; x++) {
                            const u8 v = blk[((size_t)y * rw + x) * 4u];
                            line[n++] = v < 64 ? '#' : v < 192 ? '+' : '.';
                        }
                        line[n] = 0;
                        fprintf(stderr, "[probe-rect] %s%c", line, 10);
                    }
                    free(blk);
                } } }
          /* RSX_ENG_PROBE_PPM=<dir>: the whole target as an image after each
           * probed draw (pr_<frame>_<n>.ppm, R G B), to see a buffer's content. */
          { static const char* pd = (const char*)-1; static u32 pf = ~0u, pn = 0;
            if (pd == (const char*)-1) pd = getenv("RSX_ENG_PROBE_PPM");
            static long pmin = -1;
            if (pmin < 0) { const char* e = getenv("RSX_ENG_PROBE_PPM_MIN"); pmin = e ? atol(e) : 0; }
            if (pf != g.frames) { pf = g.frames; pn = 0; }
            if (pd && *pd && (long)(pn++) >= pmin) {
                pn--;
                const u32 w = g.surfaces[target].w, h = g.surfaces[target].h;
                u8* img = (u8*)malloc((size_t)w * h * 4u);
                if (img) {
                    g.be->readback(g.be->user, g.surfaces[target].handle, 0, 0, w, h, img, w * 4u);
                    char path[600]; snprintf(path, sizeof path, "%s/pr_%u_%u.ppm", pd, g.frames, pn++);
                    FILE* f = fopen(path, "wb");
                    if (f) { fprintf(f, "P6 %u %u 255%c", w, h, 10);
                             for (size_t i = 0; i < (size_t)w * h; i++) fwrite(img + i * 4u, 1, 3, f);
                             fclose(f); }
                    free(img);
                } } }
      } }
    }
    /* Counted only when the draw ran the guest's OWN programs, which is what
     * the test hook means: a draw through the built-in pair is a draw, not
     * evidence that the decompile-translate-compile path worked. */
    if (!pipeline_is_fixed) g.guest_draws++;

    if (rs.color_mask) eng_surfaces_wrote(targets, n_targets);
    if (zslot != ENG_INVALID && rs.depth_test && rs.depth_write) {
        if (!g.zdepths[zslot].had_write) g.bind_epoch++;
        g.zdepths[zslot].had_write = 1;
        /* upstream eng_zdepth_wrote, minus its used_w/h (RACiT keeps the pass area) */
        g.zdepths[zslot].depth_serial = ++g.write_serial;
        g.zdepths[zslot].guest_dirty = 1;
        g.zdepths[zslot].zfmt = sf.depth_format;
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
    const u32 n_targets = eng_current_target_set(targets);
    { static int cl = -1; if (cl < 0) cl = getenv("RSX_ENG_CLEAR_LOG") ? 1 : 0;
      if (cl && s_clearlog_from != ~0u && g.frames >= s_clearlog_from && g.frames < s_clearlog_from + 2u) {
          rsx_dsp_surface sf_; eng_get_surface(&g.rsx, &sf_);
          fprintf(stderr, "[clear] frame %u mask %X colour %08X zs %08X tgt %08X (%u targets, %ux%u) zeta %u:%08X clip %ux%u%c",
                  g.frames, mask, rsx_dsp_clear_color(&g.rsx), rsx_dsp_reg(&g.rsx, M_ZSTENCIL_CLEAR),
                  n_targets ? g.surfaces[targets[0]].offset : 0u, n_targets,
                  n_targets ? g.surfaces[targets[0]].w : 0u, n_targets ? g.surfaces[targets[0]].h : 0u,
                  sf_.zeta_location, sf_.zeta_offset, sf_.clip_w, sf_.clip_h, 10); } }
    if (!n_targets) return;
    if (pd_capturing()) {
        rsx_dsp_surface zs;
        eng_get_surface(&g.rsx, &zs);
        pd_note(targets, n_targets,
                eng_zdepth_get(zs.zeta_location, zs.zeta_offset, zs.clip_w * ENG_AA_X(eng_aa_grid()),
                               zs.clip_h * ENG_AA_Y(eng_aa_grid())),
                NULL, 0, 0);
    }

    rsx_dsp_surface sf;
    eng_get_surface(&g.rsx, &sf);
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
            g.zdepths[zslot].guest_dirty = 1;
            g.zdepths[zslot].zfmt = sf.depth_format;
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
    /* RSX_ENG_PRESENT_OFFSET=<hex>: present (and so frame-dump) the local
     * surface at that offset instead of the display buffer -- to look at an
     * intermediate render target when the final picture is wrong. With
     * several sizes at one offset, RSX_ENG_PRESENT_W=<width> picks one. */
    { static long s_off = -2; static long s_w = 0;
      if (s_off == -2) { const char* e = getenv("RSX_ENG_PRESENT_OFFSET");
                         s_off = e ? (long)strtoul(e, 0, 16) : -1;
                         const char* w = getenv("RSX_ENG_PRESENT_W"); s_w = w ? atol(w) : 0; }
      if (s_off >= 0)
          for (u32 i = 0; i < g.n_surfaces; i++)
              if (g.surfaces[i].handle && g.surfaces[i].offset == (u32)s_off &&
                  (!s_w || g.surfaces[i].w == (u32)s_w))
                  return i; }
    /* RSX_ENG_PRESENT_CYCLE=<frames>: present each surface in turn for that
     * many frames, naming it in the log -- one run then shows which targets
     * hold a picture. Use the frame-dump interval as the period. */
    { static long s_cyc = -1;
      if (s_cyc < 0) { const char* e = getenv("RSX_ENG_PRESENT_CYCLE"); s_cyc = e ? atol(e) : 0; }
      if (s_cyc > 0 && g.n_surfaces) {
          static u32 last = ENG_INVALID;
          u32 i = (u32)((g.frames / (u32)s_cyc) % g.n_surfaces);
          if (g.surfaces[i].handle) {
              if (i != last) { last = i;
                  fprintf(stderr, "[rsx cycle] frame=%u presenting surface %u/%u loc=%u offset=%08X %ux%u\n",
                          g.frames, i, g.n_surfaces, g.surfaces[i].location, g.surfaces[i].offset,
                          g.surfaces[i].w, g.surfaces[i].h); }
              return i;
          }
      } }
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

/* RSX_ENG_WRITEBACK=<max pixels> (experiment): at each present, colour
 * targets of at most that many pixels drawn this frame are read back and
 * written to their guest memory (A8R8G8B8, the bound pitch), for a title that
 * reads a GPU result with the CPU or an SPU. */
static void eng_writeback_small(void)
{
    static long maxpx = -1;
    if (maxpx < 0) { const char* e = getenv("RSX_ENG_WRITEBACK"); maxpx = e ? atol(e) : 0; }
    if (maxpx <= 0 || !g.be->readback) return;
    for (u32 i = 0; i < g.n_surfaces; i++) {
        eng_surface* s = &g.surfaces[i];
        if (!s->handle || s->fmt != RSX_BE_FMT_R8G8B8A8 || !s->color_written) continue;
        if ((u64)s->w * s->h > (u64)maxpx || s->last_write <= s_frame_serial) continue;
        const u32 pitch = s->pitch ? s->pitch : s->w * 4u;
        if (pitch < s->w * 4u) continue;
        u8* dst = (u8*)eng_guest_ptr(NULL, s->location, s->offset, pitch * s->h);
        if (!dst) continue;
        u8* px = (u8*)malloc((size_t)s->w * s->h * 4u);
        if (!px) continue;
        if (g.be->readback(g.be->user, s->handle, 0, 0, s->w, s->h, px, s->w * 4u)) { free(px); continue; }
        rsx_ww_self_begin(dst, pitch * s->h);
        for (u32 y = 0; y < s->h; y++)
            for (u32 x = 0; x < s->w; x++) {
                const u8* q = px + ((size_t)y * s->w + x) * 4u;
                u8* d = dst + (size_t)y * pitch + x * 4u;
                d[0] = q[3]; d[1] = q[0]; d[2] = q[1]; d[3] = q[2];   /* RGBA -> A,R,G,B */
            }
        rsx_ww_self_end(dst, pitch * s->h);
        free(px);
        static int logs;
        if (logs < 12) { logs++; fprintf(stderr, "[rsx engine] writeback %u:0x%08X %ux%u pitch %u%c",
                                         s->location, s->offset, s->w, s->h, pitch, 10); }
    }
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
    if (!g.be->readback || s->fmt != RSX_BE_FMT_R8G8B8A8) return 0;
    if (!(s->rsx_fmt == 4 || s->rsx_fmt == 5 || s->rsx_fmt == 8)) return 0;
    const int swz = s->raster == 2;
    if (swz && ((s->w & (s->w - 1u)) || (s->h & (s->h - 1u)))) return 0;
    const u32 pitch = swz ? s->w * 4u : (s->pitch ? s->pitch : s->w * 4u);
    return pitch >= s->w * 4u && (u64)pitch * s->h <= (64u << 20);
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
    const u8* p = (const u8*)eng_guest_ptr(NULL, s->location, s->offset, span);
    s->ww_stale = (u8)eng_ww_written_inner(p, span, s->ww_epoch);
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
            if (s->feedback) g.be->texture_release(g.be->user, s->feedback);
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
    if (getenv("PS3RECOMP_METAL_FRAME_DUMP") && g.frames % 120 == 0) {
        u32 current = eng_current_surface();
        fprintf(stderr, "[rsx capture] frame=%u buffer=%u selected=%u current=%u draws=%u surfaces=%u\n",
                g.frames, buffer_id, target, current, g.guest_draws, g.n_surfaces);
        for (u32 i = 0; i < g.n_surfaces; ++i)
            fprintf(stderr, "[rsx capture] surface %u loc=%u offset=%08X size=%ux%u handle=%u\n",
                    i, g.surfaces[i].location, g.surfaces[i].offset,
                    g.surfaces[i].w, g.surfaces[i].h, g.surfaces[i].handle);
    }
    pd_present(target);
    /* RSX_ENG_PRESENT_LOG=<n>: the first n presents after level start-ish
     * (present 4000 on): which buffer was flipped and what was shown. */
    { static long n_log = -1; static long seen = 0;
      if (n_log < 0) { const char* e = getenv("RSX_ENG_PRESENT_LOG"); n_log = e ? atol(e) : 0; }
      if (n_log && ++seen > 4000 && seen <= 4000 + n_log)
          fprintf(stderr, "[rsx present] #%ld frame %u buffer %u -> surface %u off %08X: %u draws into it since, last clip %ux%u%c",
                  seen, g.frames, buffer_id, target, g.surfaces[target].offset,
                  g.surfaces[target].draws_since_present, g.surfaces[target].last_clip >> 16,
                  g.surfaces[target].last_clip & 0xFFFFu, 10); }
    g.surfaces[target].draws_since_present = 0;
    g.last_present_surface = target;
    extern unsigned long long ps3_qpc_us(void);
    const unsigned long long pt0 = ps3_qpc_us();
    eng_writeback_small();
    const unsigned long long pt1 = ps3_qpc_us();
    if (pt1 - pt0 >= 20000ull) { static int n; if (n++ < 100)
        fprintf(stderr, "[present-slow] frame %u: small-target writeback %.1f ms%c", g.frames, (pt1 - pt0) / 1e3, 10); }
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
    if (g.frames % 120 == 0) eng_stats_report();
    { static int tt = -1;
      if (tt < 0) tt = getenv("RSX_ENG_TRACE_TARGETS") ? 1 : 0;
      if (tt && g.frames % 120 < 2 && s_tt_n) {   /* a flip presents twice; the second has no draws */
          fprintf(stderr, "[rsx targets] frame %u, in first-use order:\n", g.frames);
          for (u32 i = 0; i < s_tt_n; i++) {
              const u32 s = s_tt[i].slot, z = s_tt[i].zslot;
              fprintf(stderr, "[rsx targets]   %5u draws -> %08X %ux%u x%u  depth %08X %ux%u  aa %u\n", s_tt[i].count,
                      g.surfaces[s].offset, g.surfaces[s].w, g.surfaces[s].h, s_tt[i].n,
                      z != ENG_INVALID && z < g.n_zdepths ? g.zdepths[z].offset : 0xFFFFFFFFu,
                      z != ENG_INVALID && z < g.n_zdepths ? g.zdepths[z].w : 0u,
                      z != ENG_INVALID && z < g.n_zdepths ? g.zdepths[z].h : 0u, s_tt[i].aa);
          }
      }
      s_tt_n = 0; }
    { const unsigned long long bt0 = ps3_qpc_us();
      eng_budget_enforce();
      eng_geom_level_check(bt0);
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
    { const char* e = getenv("PS3RECOMP_ENG_TEXHASH_FULL");
      s_texhash_full_always = e && *e && strcmp(e, "0") != 0; }
    { const char* e = getenv("PS3RECOMP_ENG_DEPTH_VIA_GUEST");
      s_depth_via_guest = e && *e && strcmp(e, "0") != 0; }
    g.vp_cb = (u8*)calloc(1, ENG_VP_CB_BYTES);
    if (!g.vp_cb) return -1;
    s_vp_cb_changed = 1; s_vp_cb_bound = NULL;   /* a new block may reuse the old address */
    s_vp_dlo = 0; s_vp_dhi = ENG_VP_CB_BYTES;
    if (g.be->init && g.be->init(g.be->user, g.width, g.height) != 0) {
        free(g.vp_cb); g.vp_cb = NULL;
        return -1;
    }
    rsx_dispatch_sink sink;
    memset(&sink, 0, sizeof sink);
    sink.clear            = sink_clear;
    sink.begin            = sink_begin;
    sink.end              = sink_end;
    sink.draw_arrays      = sink_draw_arrays;
    sink.draw_index_array = sink_draw_index;
    sink.inline_array     = sink_inline_array;
    sink.immediate_vertex = sink_immediate_vertex;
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
        if (g.surfaces[i].feedback) g.be->texture_release(g.be->user, g.surfaces[i].feedback);
        if (g.surfaces[i].handle) g.be->color_target_release(g.be->user, g.surfaces[i].handle);
    }
    for (u32 i = 0; i < g.n_zdepths; i++) {
        if (g.zdepths[i].conv) g.be->texture_release(g.be->user, g.zdepths[i].conv);
        if (g.zdepths[i].dbz_copy) g.be->texture_release(g.be->user, g.zdepths[i].dbz_copy);
        if (g.zdepths[i].handle) g.be->depth_target_release(g.be->user, g.zdepths[i].handle);
    }
    if (g.ready && g.be->shutdown) g.be->shutdown(g.be->user);

    rsx_draw_engine_set_guest_memory(NULL, NULL);
    free(dc.refs); free(dc.cuts); free(dc.verts); free(dc.immediate); free(dc.arr); free(dc.idx);
    rsx_vertex_remap_destroy(&dc.ref_remap);
    if (s_geom) {
        for (u32 i = 0; i < ENG_GEOM_SETS * ENG_GEOM_WAYS; i++) if (s_geom[i].state == 2) eng_geom_free(&s_geom[i]);
        free(s_geom); s_geom = NULL; s_geom_on = -1; s_geom_bytes = 0;
        free(s_geom_head); s_geom_head = NULL;
        free(s_grng); free(s_grng_free); s_grng = NULL; s_grng_free = NULL; s_grng_n = s_grng_cap = s_grng_nfree = 0;
        free(s_vb); s_vb = NULL; s_vb_on = -1; s_vb_held = 0;
        free(s_seen); s_seen = NULL;
    }
    s_lvl_active = s_lvl_idle = s_lvl_stall_seen = s_lvl_cold_streak = s_lvl_last_reset = 0;
    s_lvl_last_present_us = 0;
    memset(&dc, 0, sizeof dc);
    free(g.tex_staging); free(g.vp_cb); free(g.fp_cb); free(g.indices);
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

/* Rust: perihelion-runtime rsx::dispatch (rsx::ffi). It stores plain register writes and the
 * transform-constant window itself and hands every method with effects of its own to
 * rsx_dispatch_method; it relies on these offsets of rsx_dispatch. */
extern void rsx_dispatch_methods(rsx_dispatch* rsx, u32 method, const u8* be, u32 count,
                                 int incrementing, void (*slow)(rsx_dispatch*, u32, u32));
_Static_assert(offsetof(rsx_dispatch, vtex_gen) == 82512u && offsetof(rsx_dispatch, state_gen) == 82516u &&
               offsetof(rsx_dispatch, seen) == 82620u,
               "rsx_dispatch's layout changed: update crates/runtime/src/rsx/dispatch.rs");

/* The register file the FIFO walker's plain-packet runs write (rsx::fifo), NULL until
 * the engine is up. */
rsx_dispatch* rsx_draw_engine_dispatch(void) { return g.ready ? &g.rsx : NULL; }

void rsx_draw_engine_methods(u32 method, const u8* be, u32 count, int incrementing)
{
    if (!g.ready) return;
    rsx_dispatch_methods(&g.rsx, method, be, count, incrementing, rsx_dispatch_method);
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

/* Rows [y, y+h) x [x, x+w) of the GPU target that holds `off` (row pitch
 * `pitch`), read back into guest memory as A8R8G8B8 when the GPU has drawn
 * there after the guest last wrote it. For a CPU-side transfer out of a
 * target -- A Crack in Time's swizzled pyramid blits (NV3089 into NV309E) --
 * which otherwise copies whatever stale bytes the guest memory held: one
 * cyan-speckled texture shared by every material that samples the pyramid.
 * Returns 1 when it read back, 0 when guest memory is already current or no
 * target holds the address. */
int rsx_draw_engine_sync_region(u32 loc, u32 off, u32 pitch, u32 x, u32 y, u32 w, u32 h)
{
    if (!g.ready || !g.be->readback || !w || !h) return 0;
    u32 ix = 0, iy = 0;
    u32 cs = eng_surface_find(loc, off, 0, 0);
    if (cs != ENG_INVALID && !(g.surfaces[cs].pitch == pitch || (!g.surfaces[cs].pitch && g.surfaces[cs].w * 4u == pitch))) cs = ENG_INVALID;
    if (cs == ENG_INVALID) cs = eng_surface_containing(loc, off, pitch, &ix, &iy);
    if (cs == ENG_INVALID) return 0;
    eng_surface* s = &g.surfaces[cs];
    if (!s->handle || !s->color_written || s->fmt != RSX_BE_FMT_R8G8B8A8) return 0;
    x += ix; y += iy;
    if (x >= s->w || y >= s->h) return 0;
    if (x + w > s->w) w = s->w - x;
    if (y + h > s->h) h = s->h - y;
    if (s->copy_h) { if (y >= s->copy_h) return 0; if (y + h > s->copy_h) h = s->copy_h - y; }
    /* The game wrote these rows after the GPU did: guest memory is current,
     * and writing the GPU's older pixels over it would destroy its data. */
    if (eng_surface_rows_stale(cs, y, h)) return 0;
    u8* dst = (u8*)eng_guest_ptr(NULL, s->location, s->offset, pitch * s->h);
    if (!dst) return 0;
    /* Already there: nothing drawn since this region was last synced. */
    if (s->synced_serial == s->last_write) return 0;
    u8* px = (u8*)malloc((size_t)w * h * 4u);
    if (!px) return 0;
    if (g.be->readback(g.be->user, s->handle, x, y, w, h, px, w * 4u)) { free(px); return 0; }
    /* Not the game's write: no target on these pages reads as overwritten
     * by it, this one included (rsx_ww_self_begin). */
    rsx_ww_self_begin(dst + (size_t)y * pitch, pitch * h);
    for (u32 r = 0; r < h; r++)
        for (u32 c = 0; c < w; c++) {
            const u8* q = px + ((size_t)r * w + c) * 4u;
            u8* d = dst + (size_t)(y + r) * pitch + (size_t)(x + c) * 4u;
            d[0] = q[3]; d[1] = q[0]; d[2] = q[1]; d[3] = q[2];   /* RGBA -> A,R,G,B */
        }
    rsx_ww_self_end(dst + (size_t)y * pitch, pitch * h);
    free(px);
    if (x == 0 && y == 0 && w == s->w && h == s->h) s->synced_serial = s->last_write;
    { static unsigned long long n; n++;
      if (n <= 8 || (n & (n - 1)) == 0)
          fprintf(stderr, "[rsx engine] target %u:0x%08X %ux%u read back (%u,%u %ux%u) for a CPU transfer out of it (%llu so far)%c",
                  s->location, s->offset, s->w, s->h, x, y, w, h, n, 10); }
    return 1;
}

/* Every colour target overlapping [off, off+bytes) at `loc` that holds
 * drawing guest memory has not seen, read back into guest memory (A8R8G8B8,
 * linear or swizzled power-of-two): for a CPU copy out of that range
 * (NV0039). Returns how many were synced. */
int rsx_draw_engine_sync_range(u32 loc, u32 off, u32 bytes)
{
    if (!g.ready || !g.be->readback || !bytes) return 0;
    int n = 0;
    /* RSX_ENG_MOVE_LOG=1: what each CPU copy out of VRAM carries -- every
     * target and depth buffer in the range, and whether its pixels reach
     * guest memory first (a copy target, a depth buffer or another format
     * does not: the copy moves stale bytes). */
    { static int ml = -1; if (ml < 0) { const char* e = getenv("RSX_ENG_MOVE_LOG"); ml = e && *e == '1'; }
      static int lines;
      if (ml && lines < 4000) {
          for (u32 i = 0; i < g.n_surfaces; i++) {
              const eng_surface* s = &g.surfaces[i];
              if (!s->handle || s->location != loc) continue;
              const u32 span = eng_surface_span(s);
              if (s->offset >= off + bytes || s->offset + span <= off) continue;
              const char* why = !s->color_written ? "never drawn" : s->fmt != RSX_BE_FMT_R8G8B8A8 ? "NOT SYNCED: format"
                              : !s->rsx_fmt ? "NOT SYNCED: copy target" : s->synced_serial == s->last_write ? "already in memory"
                              : (s->raster == 2 && ((s->w & (s->w - 1u)) || (s->h & (s->h - 1u)))) ? "NOT SYNCED: swizzled NPOT" : "synced";
              fprintf(stderr, "[rsx move] frame %u copy %u:0x%08X+0x%X holds target 0x%08X %ux%u fmt %d rsx_fmt %u raster %u copy_h %u: %s%c",
                      g.frames, loc, off, bytes, s->offset, s->w, s->h, (int)s->fmt, s->rsx_fmt, s->raster, s->copy_h, why, 10); lines++;
          }
          for (u32 j = 0; j < g.n_zdepths; j++) {
              const eng_zdepth* z = &g.zdepths[j];
              if (!z->handle || z->location != loc || z->offset >= off + bytes || z->offset + z->w * z->h * 4u <= off) continue;
              fprintf(stderr, "[rsx move] frame %u copy %u:0x%08X+0x%X holds depth 0x%08X %ux%u%s%c", g.frames, loc, off, bytes,
                      z->offset, z->w, z->h, z->had_write ? ": NOT SYNCED (written on the GPU)" : "", 10); lines++;
          }
      } }
    for (u32 i = 0; i < g.n_surfaces; i++) {
        eng_surface* s = &g.surfaces[i];
        if (!s->handle || !s->color_written || s->location != loc || s->fmt != RSX_BE_FMT_R8G8B8A8) continue;
        if (s->synced_serial == s->last_write || !s->rsx_fmt) continue;
        if (eng_surface_rows_stale(i, 0, s->h)) continue;   /* the game's bytes are newer there */
        const int swz = s->raster == 2;
        if (swz && ((s->w & (s->w - 1u)) || (s->h & (s->h - 1u)))) continue;
        const u32 pitch = swz ? s->w * 4u : (s->pitch ? s->pitch : s->w * 4u);
        const u32 span = pitch * s->h;
        if (s->offset >= off + bytes || s->offset + span <= off || pitch < s->w * 4u) continue;
        u8* dst = (u8*)eng_guest_ptr(NULL, s->location, s->offset, span);
        if (!dst) continue;
        u8* px = (u8*)malloc((size_t)s->w * s->h * 4u);
        if (!px) continue;
        if (g.be->readback(g.be->user, s->handle, 0, 0, s->w, s->h, px, s->w * 4u)) { free(px); continue; }
        u32 l2w = 0, l2h = 0;
        while ((1u << l2w) < s->w) l2w++;
        while ((1u << l2h) < s->h) l2h++;
        rsx_ww_self_begin(dst, span);           /* our own write is not the game's */
        for (u32 y = 0; y < s->h; y++)
            for (u32 x = 0; x < s->w; x++) {
                const u8* q = px + ((size_t)y * s->w + x) * 4u;
                u8* d = swz ? dst + (size_t)rsx_swizzle_offset(x, y, l2w, l2h) * 4u : dst + (size_t)y * pitch + x * 4u;
                d[0] = q[3]; d[1] = q[0]; d[2] = q[1]; d[3] = q[2];
            }
        rsx_ww_self_end(dst, span);
        free(px);
        s->synced_serial = s->last_write;
        n++;
    }
    if (n) { static int logs; if (logs < 16) { logs++;
        fprintf(stderr, "[rsx engine] %d target(s) in %u:0x%08X+0x%X read back for a CPU copy out of it%c", n, loc, off, bytes, 10); } }
    return n;
}

/* A guest flip, `frame_us` after the last: RSX_HITCH=<ms> (default off)
 * prints what the render thread did in every frame longer than that --
 * draws and time inside the sink, texture uploads, new pipelines, new
 * targets, depth/colour snapshots, and the frame-clock thread's drain and
 * present time (the rest of the frame it waited on the game). */
unsigned long long g_rt_drain_total_us, g_rt_present_total_us;
unsigned long long g_rsx_gpu_wait_us;   /* the backend's waits on the GPU (fences), for [hitch] */
void rsx_draw_engine_frame_mark(unsigned long long frame_us)
{
    static long thr = -2;
    if (thr == -2) { const char* e = getenv("RSX_HITCH"); thr = e ? atol(e) : -1; }
    static unsigned long long drain0, pres0;
    /* TSC cycles per microsecond, from the frames themselves. */
    static double s_cyc_per_us; static u64 s_last_tsc;
    { const u64 now = eng_cycles();
      if (s_last_tsc && frame_us > 1000 && frame_us < 1000000) {
          const double est = (double)(now - s_last_tsc) / (double)frame_us;
          s_cyc_per_us = s_cyc_per_us > 0.0 ? s_cyc_per_us * 0.98 + est * 0.02 : est;
      }
      s_last_tsc = now; }
    const unsigned long long drain = g_rt_drain_total_us - drain0, pres = g_rt_present_total_us - pres0;
    static unsigned long long gw0; const unsigned long long gw0_prev = gw0; gw0 = g_rsx_gpu_wait_us;
    drain0 = g_rt_drain_total_us; pres0 = g_rt_present_total_us;
    eng_park_flip();
    if (thr >= 0 && frame_us >= (unsigned long long)thr * 1000ull) {
        if (s_cyc_per_us <= 0.0) s_cyc_per_us = 3000.0;
        static unsigned n;
        if (n++ < 2000)
            fprintf(stderr, "[hitch] frame %u %.1f ms: %u draws, sink %.1f ms, %u tex uploads %.1f ms, %u new pipelines %.1f ms (backend %.1f), %u new targets (%u depth) %.1f ms, %u snapshots %.1f ms, GPU waits %.1f ms | drain %.1f ms, present %.1f ms, idle %.1f ms%c",
                    g.frames, frame_us / 1e3, s_hf.draws, s_hf.sink_cyc / s_cyc_per_us / 1e3, s_hf.tex_ups, s_hf.tex_cyc / s_cyc_per_us / 1e3,
                    s_hf.pipes, s_hf.pipe_cyc / s_cyc_per_us / 1e3, s_hf.be_cyc / s_cyc_per_us / 1e3, s_hf.surfs, s_hf.zcreates, s_hf.create_cyc / s_cyc_per_us / 1e3,
                    s_hf.snaps, s_hf.snap_cyc / s_cyc_per_us / 1e3, (gw0 - gw0_prev) / 1e3,
                    drain / 1e3, pres / 1e3, frame_us > drain + pres ? (frame_us - drain - pres) / 1e3 : 0.0, 10);
    }
    memset(&s_hf, 0, sizeof s_hf);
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
    if (i >= g.n_surfaces || !rsx_ww_on()) return 0;
    const eng_surface* s = &g.surfaces[i];
    if (!s->handle || !s->ww_epoch || s->raster == 2) return 0;
    const u32 sp = s->pitch ? s->pitch : s->w * 4u;
    if (y >= s->h) return 0;
    if (y + h > s->h || y + h < y) h = s->h - y;
    const u64 len = (u64)sp * h;
    if (!len || len > (64u << 20)) return 0;
    const u8* p = (const u8*)eng_guest_ptr(NULL, s->location, s->offset + y * sp, (u32)len);
    return eng_ww_written_inner(p, (u32)len, s->ww_epoch);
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
        if (g.surfaces[i].feedback) g.be->texture_release(g.be->user, g.surfaces[i].feedback);
        if (g.surfaces[i].handle) g.be->color_target_release(g.be->user, g.surfaces[i].handle);
    }
    for (u32 i = 0; i < g.n_zdepths; i++) {
        eng_zdepth* z = &g.zdepths[i];
        if (z->conv) g.be->texture_release(g.be->user, z->conv);
        if (z->dbz_copy) g.be->texture_release(g.be->user, z->dbz_copy);
        if (z->as_color) g.be->color_target_release(g.be->user, z->as_color);
        if (z->as_color_spare) g.be->color_target_release(g.be->user, z->as_color_spare);
        if (z->handle) g.be->depth_target_release(g.be->user, z->handle);
    }
    if (s_geom) {
        for (u32 i = 0; i < ENG_GEOM_SETS * ENG_GEOM_WAYS; i++) if (s_geom[i].state == 2) eng_geom_free(&s_geom[i]);
        free(s_geom); s_geom = NULL; s_geom_on = -1; s_geom_bytes = 0;
        free(s_geom_head); s_geom_head = NULL;
        free(s_grng); free(s_grng_free); s_grng = NULL; s_grng_free = NULL; s_grng_n = s_grng_cap = s_grng_nfree = 0;
    }
    free(s_seen); s_seen = NULL;
    if (s_vb) {
        for (u32 i = 0; i < ENG_VB_SETS * ENG_VB_WAYS; i++) if (s_vb[i].key || s_vb[i].gpu) eng_vb_drop(&s_vb[i]);
        free(s_vb); s_vb = NULL; s_vb_on = -1; s_vb_held = 0;
    }
    if (g.be->geom_reset) g.be->geom_reset(g.be->user);
    s_lvl_active = s_lvl_idle = s_lvl_stall_seen = s_lvl_cold_streak = s_lvl_last_reset = 0;
    s_lvl_last_present_us = 0;
    free(dc.refs); free(dc.cuts); free(dc.verts); free(dc.immediate); free(dc.arr); free(dc.idx);
    rsx_vertex_remap_destroy(&dc.ref_remap);
    memset(&dc, 0, sizeof dc);

    /* Kept: the backend, the sizes, the dispatcher, the pipelines, the
     * display buffers and the scratch buffers (whose contents every use
     * rewrites). */
    static eng_pipeline pipes[ENG_MAX_PIPELINES];
    static u32 pipe_index[ENG_PIPE_INDEX];
    static u16 pipeline_index[ENG_PIPELINE_INDEX];
    static rsx_dispatch rsx;
    static eng_display_buffer disp[8];
    memcpy(pipes, g.pipelines, sizeof pipes);
    memcpy(pipe_index, g.pipe_index, sizeof pipe_index);
    memcpy(pipeline_index, g.pipeline_index, sizeof pipeline_index);
    memcpy(&rsx, &g.rsx, sizeof rsx);
    memcpy(disp, g.display_buffers, sizeof disp);
    const rsx_draw_backend* be = g.be;
    const int default_on = g.default_on;
    const u32 width = g.width, height = g.height, n_pipelines = g.n_pipelines, last_flip = g.last_flip_buffer;
    u8* tex_staging = g.tex_staging; const u32 tex_staging_cap = g.tex_staging_cap;
    u8* vp_cb = g.vp_cb; u8* fp_cb = g.fp_cb; const u32 fp_cb_cap = g.fp_cb_cap;
    u32* indices = g.indices; const u32 index_cap = g.index_cap;
    memset(&g, 0, sizeof g);
    g.be = be; g.ready = 1; g.default_on = default_on; g.width = width; g.height = height;
    memcpy(g.pipelines, pipes, sizeof pipes);
    memcpy(g.pipe_index, pipe_index, sizeof pipe_index);
    memcpy(g.pipeline_index, pipeline_index, sizeof pipeline_index);
    g.n_pipelines = n_pipelines;
    for (u32 i = 0; i < g.n_pipelines; i++) g.pipelines[i].used = 0;
    memcpy(g.display_buffers, disp, sizeof disp);
    g.last_flip_buffer = last_flip;
    g.tex_staging = tex_staging; g.tex_staging_cap = tex_staging_cap;
    g.vp_cb = vp_cb; g.fp_cb = fp_cb; g.fp_cb_cap = fp_cb_cap;
    g.indices = indices; g.index_cap = index_cap;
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
    s_frame_serial = 0; s_n_own_read = 0; s_geom_last_ih = 0; s_tt_n = 0;
    s_retry_frame = s_retries = s_spot = s_spot_frame = s_spot_n = s_rt_scan = s_z_scan = 0;
    eng_arena_reset();
    if (g.be->submit_and_wait) g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_SHUTDOWN);
    rsx_be_proxy_sync();
}
