/* Link fixture for the standalone runtime tests (crates/ctests).
 *
 * The ACIT runtime patch connects runtime files to each other and to the
 * game: the SPU channels write the timeline ring in sys_timer.c, cellGcmSys.c
 * calls the draw engine and the write watch, the file system asks the game for
 * its menu archive, cellPad reads the host UI and the desktop mouse. A test
 * that builds a few runtime files on their own then lacks those definitions.
 *
 * Every definition here is weak, so a test can link this file whatever else
 * it links: a real definition, when the test builds that file too, wins. Each
 * one does what the runtime does with the feature off (no timeline, no write
 * watch, no host UI, no DualSense player, no override paths). Test-only: never
 * built into the runtime library or the game. */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <sched.h>
#include "../libs/video/rsx_host_ui.h"
#include "../include/ps3emu/ps3_ftrace.h"   /* g_ps3_ft, the span buffer the Rust runtime shares */
#ifdef __cplusplus
/* Some fixtures are C++ and pass this file to the C++ compiler. */
#define FIX_ATOMIC(t) t
extern "C" {
#else
#include <stdatomic.h>
#define FIX_ATOMIC(t) _Atomic(t)
#endif

#define FIX __attribute__((weak))

static unsigned long long fixture_now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (unsigned long long)t.tv_sec * 1000000000ull + (unsigned long long)t.tv_nsec;
}

/* ---- runtime/syscalls/sys_timer.c: timeline ring, waits, guest clock ---- */
FIX FIX_ATOMIC(int) g_spu_lr_parked;
typedef void (*fixture_kick_fn)(void);
FIX FIX_ATOMIC(fixture_kick_fn) g_spu_lr_kick;
FIX void ps3_tl(char ev, uint32_t a, uint32_t b) { (void)ev; (void)a; (void)b; }
FIX void ps3_tl_at(unsigned long long t, char ev, uint32_t a, uint32_t b) { (void)t; (void)ev; (void)a; (void)b; }
FIX unsigned ps3_tl_tix(void) { return 1; }
FIX int aph_short_spins(void) { return 0; }
/* The game's APH_FPS_CAP parser (the Rust host UI reads it): no cap. */
FIX int aph_fps_cap_parse(const char* text) { (void)text; return 0; }
/* Settings > Graphics > CPU usage (spu_channels.c): the default spin. */
FIX volatile int g_aph_spu_spin_us = 30;
FIX unsigned aph_spin_count(unsigned legacy, unsigned ns) { (void)ns; return legacy; }
FIX uint64_t ps3_guest_clock_ns(void) { return fixture_now_ns(); }

/* ---- libs/video/cellGcmSys.c and libs/spurs/cellSpurs.c: clocks ---- */
FIX unsigned long long ps3_qpc_us(void) { return fixture_now_ns() / 1000ull; }
FIX unsigned long long ps3_us_now_dbg(void) { return fixture_now_ns() / 1000ull; }
FIX int cellGcm_display_buffer_info(uint32_t id, uint32_t* offset, uint32_t* pitch, uint32_t* width, uint32_t* height)
{ (void)id; (void)offset; (void)pitch; (void)width; (void)height; return 0; }
FIX uint32_t cellGcmGetCurrentDisplayBufferId(void) { return 0; }
FIX unsigned cellGcm_flip_request_count(void) { return 0; }

/* ---- libs/spurs/cellSpurs.c: SPURS signal-notification values, edge zlib ---- */
FIX int spurs_hle_get_snr(uint32_t spurs_ea, uint32_t spu, uint32_t num, uint32_t* out)
{ (void)spurs_ea; (void)spu; (void)num; (void)out; return 0; }
FIX void edgezlib_check_range(uint32_t ea, uint32_t len) { (void)ea; (void)len; }

/* ---- runtime/spu/spu_channels.c: SPU_MISS_DIAG, off ---- */
FIX void spu_lookup_explain(const void* ctx, uint32_t addr) { (void)ctx; (void)addr; }
/* The PPU reservation-line bitmap (ppu_loader.cpp) the coherency layer marks; no PPU here. */
FIX uint8_t ppu_resv_line_g[1u << 22];
/* The replay recorder's DMA hook (spu_dma.h calls it after each GET and PUT): none. */
FIX void (*g_spu_xfer_hook)(const void* spu, uint32_t cmd, uint32_t lsa, uint32_t ea, uint32_t size);
/* The MFC engine itself (mfc_submit and the rest of spu_dma.h) is Rust: a test that
 * builds spu_channels.c links the perihelion-ffi static library for it. */

/* ---- runtime/spu/spu_coherency.c, spu_context.h ---- */
FIX unsigned long g_ppu_coh_stores;
/* 1 only when lifted SPU code was built with SPU_LS_IN_CONTEXT. */
FIX int g_spu_ls_in_context = 0;

/* ---- libs/filesystem/cellFs.c: no file system, so no disc or hard drive files ---- */
FIX int cellfs_translate_path(const char* ps3_path, char* host_buf, size_t buf_size)
{ (void)ps3_path; if (host_buf && buf_size) host_buf[0] = 0; return -1; }

/* ---- libs/codec/cellPngDec.c (stb_image): no image decoder, so no icons ---- */
FIX unsigned char* stbi_load_from_memory(const unsigned char* buffer, int len, int* x, int* y, int* channels, int desired)
{ (void)buffer; (void)len; (void)x; (void)y; (void)channels; (void)desired; return NULL; }
FIX void stbi_image_free(void* data) { (void)data; }

/* ---- crates/runtime/src/platform ---- */
FIX void ps3_yield(void) { sched_yield(); }

/* ---- runtime/ppu/ppu_loader.cpp: 0 / NULL sends the caller element by element ---- */
FIX uint8_t* vm_plain_span(uint32_t ea, uint32_t n, int write) { (void)ea; (void)n; (void)write; return NULL; }
FIX int vm_plain_copy(uint32_t dst, uint32_t src, uint32_t n) { (void)dst; (void)src; return n == 0; }

/* ---- runtime/syscalls/sys_fs.c, game/menu_archive.cpp: no path rewrites ---- */
FIX int ps3_vfs_override_path(const char* guest, char* host, size_t capacity)
{ (void)guest; (void)host; (void)capacity; return 0; }
FIX void aph_menu_archive_path(char* path, size_t capacity, int read_only)
{ (void)path; (void)capacity; (void)read_only; }

/* ---- libs/audio: the DualSense speaker player (off) ---- */
FIX volatile unsigned long long g_aph_wav8_blocks;
FIX int ds_player_enabled(void) { return 0; }
FIX void ds_player_adpcm(const uint8_t* data, uint32_t bytes, uint32_t rate, float spk, float felt,
                         uint32_t owner, uint32_t delay_ms, const char* name)
{ (void)data; (void)bytes; (void)rate; (void)spk; (void)felt; (void)owner; (void)delay_ms; (void)name; }
FIX uint32_t ds_player_line(const uint8_t* data, uint32_t bytes, uint32_t rate, float spk,
                            uint32_t delay_ms, const char* name)
{ (void)data; (void)bytes; (void)rate; (void)spk; (void)delay_ms; (void)name; return 0; }
FIX void ds_player_line_read(uint32_t token, uint32_t bytes) { (void)token; (void)bytes; }

/* ---- libs/video/rsx_commands.c and rsx_draw_engine.c: no engine ---- */
FIX volatile unsigned long g_eng_tex_uploads, g_eng_tex_upload_bytes;
FIX void rsx_stats_add(uint32_t methods, uint32_t draws, uint32_t clears) { (void)methods; (void)draws; (void)clears; }
FIX void rsx_stats_count(uint32_t method) { (void)method; }
FIX void rsx_draw_engine_methods(uint32_t method, const uint8_t* be, uint32_t count, int incrementing)
{ (void)method; (void)be; (void)count; (void)incrementing; }
FIX int rsx_draw_engine_sync_range(uint32_t loc, uint32_t off, uint32_t bytes) { (void)loc; (void)off; (void)bytes; return 0; }
FIX void rsx_draw_engine_park_note(uint32_t src_loc, uint32_t src_off, uint32_t dst_loc, uint32_t dst_off, uint32_t bytes)
{ (void)src_loc; (void)src_off; (void)dst_loc; (void)dst_off; (void)bytes; }
FIX uint32_t rsx_draw_engine_park_id(void) { return 0; }
FIX void rsx_draw_engine_frame_mark(unsigned long long frame_us) { (void)frame_us; }
FIX int rsx_draw_engine_blit_pitched(uint32_t src_loc, uint32_t src_off, uint32_t src_pitch, uint32_t sx, uint32_t sy,
                                     uint32_t sw, uint32_t sh, uint32_t dst_loc, uint32_t dst_off, uint32_t dst_pitch,
                                     uint32_t dx, uint32_t dy, uint32_t dw, uint32_t dh)
{
    (void)src_loc; (void)src_off; (void)src_pitch; (void)sx; (void)sy; (void)sw; (void)sh;
    (void)dst_loc; (void)dst_off; (void)dst_pitch; (void)dx; (void)dy; (void)dw; (void)dh;
    return 0;
}

/* ---- libs/video/rsx_writewatch.c: the write watch off, as in its own stub build ---- */
FIX unsigned long long g_rsx_ww_poll_us, g_rsx_ww_polls, g_rsx_ww_pages;
FIX unsigned long long g_rsx_ww_heap_us, g_rsx_ww_heap_polls, g_rsx_ww_range_us[3], g_rsx_ww_demand_pulls;
FIX int rsx_ww_on(void) { return 0; }
FIX unsigned rsx_ww_page_size(void) { return 4096; }
FIX void rsx_ww_host_write(const void* host, size_t len) { (void)host; (void)len; }
FIX void rsx_ww_host_write_begin(const void* host, size_t len) { (void)host; (void)len; }
FIX void rsx_ww_host_write_end(const void* host, size_t len) { (void)host; (void)len; }
FIX size_t rsx_ww_fread(void* buf, size_t size, size_t n, FILE* f) { return fread(buf, size, n, f); }
FIX void rsx_ww_poll(void) {}
FIX void rsx_ww_poll_heap(void) {}
FIX unsigned rsx_ww_heap_span_mb(void) { return 0; }
FIX unsigned int rsx_ww_epoch(void) { return 0; }
FIX int rsx_ww_watched(const void* host, unsigned int len) { (void)host; (void)len; return 0; }
FIX int rsx_ww_written_since(const void* host, unsigned int len, unsigned int epoch) { (void)host; (void)len; (void)epoch; return 1; }
FIX int rsx_ww_guest_written_since(const void* host, unsigned int len, unsigned int epoch) { (void)host; (void)len; (void)epoch; return 1; }
FIX void rsx_ww_self_begin(const void* host, unsigned int len) { (void)host; (void)len; }
FIX void rsx_ww_self_end(const void* host, unsigned int len) { (void)host; (void)len; }

/* ---- runtime/memory/vm.h (perihelion-runtime vm): a test's guest memory is a plain host
 * buffer, already readable and writable, so commits succeed and nothing is protected; PPU
 * stacks are bumped from the allocator the test set up, with no guard page ---- */
struct fixture_vm_stack_alloc { uint32_t next_addr, region_end; };
FIX int32_t vm_commit(uint32_t addr, uint32_t size) { (void)addr; (void)size; return 0; }
FIX int32_t vm_protect_range(uint32_t addr, uint32_t size, int read, int write, int exec)
{ (void)addr; (void)size; (void)read; (void)write; (void)exec; return 0; }
FIX void vm_stack_alloc_init(struct fixture_vm_stack_alloc* sa)
{ sa->next_addr = 0xD0000000u; sa->region_end = 0xDF000000u; }
FIX uint32_t vm_stack_allocate(struct fixture_vm_stack_alloc* sa, uint32_t stack_size)
{
    uint32_t size = (stack_size + 0xFFFu) & ~0xFFFu;
    if (sa->region_end - sa->next_addr < size + 0x1000u) return 0;
    uint32_t base = sa->next_addr + 0x1000u;
    sa->next_addr += size + 0x1000u;
    return base;
}
FIX int32_t vm_spu_ls_map(uint32_t spu_index) { return spu_index < 8 ? 0 : (int32_t)0x80010002u; }

/* ---- the host UI (rsx_host_ui.h, perihelion-runtime host_ui): no window, no menu ---- */
FIX volatile int g_aph_kbm_on;
FIX int rsx_host_ui_capturing(void) { return 0; }
FIX volatile int g_rsx_present_vsync = -1;
FIX int rsx_host_ui_display_hz(void) { return 0; }
FIX int rsx_host_ui_test_key(int key) { (void)key; return 0; }
FIX int rsx_host_ui_mouse_take(int* dx, int* dy, int* wheel, unsigned* buttons)
{ (void)dx; (void)dy; (void)wheel; (void)buttons; return 0; }
FIX void rsx_host_ui_poll_script(void) {}
/* Every option off: no keyboard and mouse, no DualSense extras. */
FIX void rsx_host_ui_options(rsx_host_options* out) { memset(out, 0, sizeof *out); }
FIX int rsx_host_ui_save_pick(int is_save, rsx_save_entry* entries, int n, int allow_new, int initial, int (*del)(const char* dir))
{ (void)is_save; (void)entries; (void)n; (void)allow_new; (void)initial; (void)del; return -1; }

/* No trophy list or notices. */
FIX void rsx_host_ui_trophy_set(const char* title, const rsx_trophy* t, int n) { (void)title; (void)t; (void)n; }
FIX void rsx_host_ui_trophy_unlocked(int id, long long when, int notify) { (void)id; (void)when; (void)notify; }
FIX void rsx_host_ui_trophy_icon(int id, const unsigned char* rgba, int w, int h) { (void)id; (void)rgba; (void)w; (void)h; }

/* ---- game/desktop_mouse.cpp, game/stubs.cpp: no desktop mouse or host pad ---- */
FIX void aph_mouse_feed(uint64_t now, int dx, int dy, int capture, float sensitivity, int invert,
                          int mouse_to_stick, float* push)
{ (void)now; (void)dx; (void)dy; (void)capture; (void)sensitivity; (void)invert; (void)mouse_to_stick; if (push) push[0] = push[1] = 0.0f; }
FIX int aph_stick_byte(float keys, float mouse) { (void)keys; (void)mouse; return 128; }
FIX int aph_camera_active(uint64_t now) { (void)now; return 0; }
FIX int aph_pad_player_active(void) { return 0; }
FIX void aph_pad_host_clear(void) {}

/* ---- GPU capture (rsx_capture.h, perihelion-runtime) and its C helpers: never on ---- */
struct rsx_cap_ops;
FIX int  rsx_capture_enabled(const struct rsx_cap_ops* ops) { (void)ops; return 0; }
FIX void rsx_capture_drain(void) {}
FIX void rsx_capture_present(void) {}
FIX int  rsx_frame_output_wanted(void) { return 0; }
FIX void rsx_frame_output(const unsigned char* rgba, uint32_t w, uint32_t h, uint32_t pitch)
{ (void)rgba; (void)w; (void)h; (void)pitch; }
FIX void rsx_draw_engine_capture_reset(const void* dispatch, uint32_t bytes) { (void)dispatch; (void)bytes; }
FIX const void* rsx_draw_engine_capture_dispatch(uint32_t* bytes) { if (bytes) *bytes = 0; return NULL; }
FIX void rsx_be_proxy_sync(void) {}
/* The draw engine's switches and display buffers the capture's variable table names. */
FIX int g_aph_bloom = 1;
FIX volatile int g_rsx_vram_tight, g_rsx_vram_pressure;
FIX void rsx_draw_engine_set_display_buffer(uint32_t buffer_id, uint32_t location, uint32_t offset,
                                            uint32_t pitch, uint32_t width, uint32_t height)
{ (void)buffer_id; (void)location; (void)offset; (void)pitch; (void)width; (void)height; }
/* The up-front shader compile (crates/runtime prewarm): never holding the pad. */
FIX int phl_prewarm_input_held(void) { return 0; }
FIX void phl_prewarm_request_skip(void) {}

#ifdef __cplusplus
}
#endif
