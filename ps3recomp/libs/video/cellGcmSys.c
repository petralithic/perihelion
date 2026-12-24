/*
 * ps3recomp - cellGcmSys HLE module implementation
 *
 * Manages RSX initialization, display buffer registration, flip control,
 * command buffer control, tile/zcull configuration, IO memory mapping,
 * report/label areas, and address-to-offset translation.
 *
 * Actual rendering is handled elsewhere -- this module just tracks state.
 */

#include "rsx_draw_engine.h"
#include "rsx_tiling.h"
#include "cellGcmSys.h"
#include "../../runtime/platform/win32_compat.h"
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write32 (translate + byte-swap, OOB-safe) */
#include "../../runtime/memory/vm.h"    /* VM_HLE_INJECT_BASE */
#include "../../runtime/spu/spu_coherency.h" /* the blit row copy's reservation bookkeeping */
#include "rsx_commands.h"                    /* rsx_state, rsx_process_command_buffer */
#include "rsx_capture.h"                     /* GPU capture and replay */
#include "../../include/ps3emu/guest_call.h" /* g_ps3_guest_caller for direct handler dispatch */
#include "../../include/ps3emu/ps3_ftrace.h"  /* PS3_FTRACE timeline */

/* Guest EA of the GCM context (begin/end/current/callback) the title writes its
 * command stream into; recorded by cellGcmSetupContext, drained by the RSX. */
static u32 s_gcm_context_ea = 0;
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#include "ps3emu/log_first.h"
#include "../../runtime/ps3_log.h"   /* ps3_log_verbose: the per-call tile/zcull lines */

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#include <sched.h>   /* sched_yield (cellGcm_fifo_sync) */
#endif

/* ---------------------------------------------------------------------------
 * Timestamp helpers (same pattern as sys_timer)
 * -----------------------------------------------------------------------*/

#ifdef _WIN32
static LARGE_INTEGER s_qpc_freq;
static int           s_qpc_init = 0;

static void ensure_qpc_init(void)
{
    if (!s_qpc_init) {
        QueryPerformanceFrequency(&s_qpc_freq);
        s_qpc_init = 1;
    }
}

/* From the guest clock origin (sys_timer.c), like the timebase: the game
 * compares report timestamps against its own clock. */
extern uint64_t ps3_guest_clock_epoch_qpc(void);
static u64 get_timestamp_ns(void)
{
    LARGE_INTEGER now;
    ensure_qpc_init();
    QueryPerformanceCounter(&now);
    /* Convert to nanoseconds: (count * 1e9) / freq */
    return (u64)((double)((u64)now.QuadPart - ps3_guest_clock_epoch_qpc()) * 1000000000.0 / (double)s_qpc_freq.QuadPart);
}
#else
extern uint64_t ps3_guest_clock_ns(void);   /* sys_timer.c: host_monotonic_ns() from the guest epoch */
static u64 get_timestamp_ns(void)
{
    return ps3_guest_clock_ns();
}
#endif

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

static int  s_gcm_initialized = 0;
static u32  s_flip_mode   = CELL_GCM_DISPLAY_VSYNC;
static u32  s_flip_status = CELL_GCM_FLIP_STATUS_DONE;
/* Flip requests (each puts the status back to WAITING) and the request a
 * pending flip completion was marked for: a completion delivered late must not
 * mark DONE a flip requested after it (see ppu_gcm_pump). */
static volatile u32 s_flip_req_seq, s_flip_tick_seq;
/* The status's read-modify-write transitions (request, tick, completion) run
 * on different threads; without a lock a completion could read "no newer
 * request" just before a request stored WAITING and then overwrite it. */
#ifdef _WIN32
static volatile LONG s_flip_lock;
#define FLIP_LOCK()   do { while (InterlockedCompareExchange(&s_flip_lock, 1, 0)) YieldProcessor(); } while (0)
#define FLIP_UNLOCK() InterlockedExchange(&s_flip_lock, 0)
#else
static volatile int s_flip_lock;
#define FLIP_LOCK()   do { while (__atomic_exchange_n(&s_flip_lock, 1, __ATOMIC_ACQUIRE)) {} } while (0)
#define FLIP_UNLOCK() __atomic_store_n(&s_flip_lock, 0, __ATOMIC_RELEASE)
#endif

/* Count of guest flip requests (SetFlipCommand / SetPrepareFlip). The present
 * loop uses this as the frame boundary: presenting only when a flip arrived
 * keeps partially-drained frames off screen (the ticker otherwise presents on
 * a fixed 16ms clock, and a drain that catches the guest mid-frame -- e.g.
 * while it's blocked in the FIFO-wrap recycle callback -- would show a
 * clear+few-draws frame as a visible flicker). */
static volatile u32 s_flip_request_count = 0;

u32 cellGcm_flip_request_count(void)
{
    return s_flip_request_count;
}
static u32  s_debug_level = CELL_GCM_DEBUG_LEVEL0;

/* Display buffers */
static CellGcmDisplayInfo s_display_buffers[CELL_GCM_MAX_DISPLAY_BUFFER_NUM];
static int s_display_buffer_set[CELL_GCM_MAX_DISPLAY_BUFFER_NUM];
static u32 s_current_display_buffer_id = 0;
/* Set by the flip (guest thread, at a get==put frame boundary); consumed by
 * the ticker, which presents the accumulated batch BEFORE draining further --
 * presenting on a raw flip-count change raced the drain and showed empty or
 * mixed batches (wave: black flashes, layout flicker). */
static volatile int s_flip_pending = 0;
/* A flip _cellGcmSetFlipCommand queued in the FIFO: | bufferId, bit 8 = ours. */
#define GCM_FLIP_MARKER 0xFEAD0100u
/* Flips queued into the command stream by gcm_flip_into_fifo, and how many of
 * those markers the drain has reached. The RSX completes a flip when it
 * executes it; until the drain reaches the marker, the flip has not happened,
 * however many vblanks go by. */
static volatile u32 s_fifo_flips_queued = 0, s_fifo_flips_reached = 0;
static u32 s_fifo_flips_completed = 0;   /* reached count at the last completion */
/* A flip requested outside the command stream (cellGcmSetFlipCommand, or a
 * 0xFEAD word the drain met), not completed yet. */
static volatile int s_flip_direct_pending = 0;

/* May this beat complete a flip? Yes if the drain has executed a flip marker
 * since the last completion, or if a flip that never went through the stream
 * is waiting. A flip that is queued, or written but not yet flushed, does not
 * hold back the completion of one already executed: the RSX reports the flip
 * it did, not the ones still ahead of it. With no flip outstanding there is
 * nothing to complete: Twisted Metal resets the flip status, takes about a
 * second to build its next frame here, then queues the flip, and a beat in
 * between that reported a flip made it take the new one for done. It then
 * rebuilt the command segment the walker was still waiting in. */
static int gcm_flip_executed_take(void)
{
    const u32 r = s_fifo_flips_reached;
    if (r != s_fifo_flips_completed) { s_fifo_flips_completed = r; return 1; }
    if (s_flip_direct_pending) { s_flip_direct_pending = 0; return 1; }
    return 0;
}
/* ponytail: fixed headroom, far above one frame's commands (Simpsons ~10 KB);
 * derive it from the observed per-frame volume if a title outgrows it. */
#define GCM_FLIP_WRAP_BYTES 0x40000u

int cellGcm_take_flip_pending(void)
{
    int v = s_flip_pending;
    s_flip_pending = 0;
    return v;
}

/* The flip now names this buffer. The shared draw engine presents on the
 * host's call and only learns a buffer from 0xE944 by itself, so it would
 * keep presenting display buffer 0 for a title that flips through 0xFEAD. */
static void gcm_set_current_display_buffer(u32 bufferId)
{
    s_current_display_buffer_id = bufferId;
    if (rsx_draw_engine_enabled())
        rsx_draw_engine_note_flip(bufferId);
}


/* The two JUMP encodings of the RSX FIFO: the old 0x20000000 | offset, and the new offset | 1 (the low two bits are 01
 * and the top three are 000, so the offset is the whole word with those bits cleared). Returns 1 and the target for
 * either. A new-style word read as a method header would be a count-0 header, and the walker would run on into the
 * data after the jump. */
/* Command words decode in Rust (rsx/walker.rs: ph_gcm_decode, 1 JUMP, 2 CALL,
 * 3 RETURN, 4 method header, 0 other), in the order the walker tests them. */
struct ph_gcm_word { u32 target, method, count, subch, incrementing; };
extern u32 ph_gcm_decode(u32 w, struct ph_gcm_word* out);
enum { GCM_W_OTHER, GCM_W_JUMP, GCM_W_CALL, GCM_W_RET, GCM_W_METHODS };
static inline int gcm_fifo_jump_target(u32 w, u32* tgt)
{
    struct ph_gcm_word d;
    if (ph_gcm_decode(w, &d) != GCM_W_JUMP) return 0;
    *tgt = d.target;
    return 1;
}

/* The RSX puts its 3D state back to the reset values at a flip, and a title
 * may count on that: one sets ZSTENCIL_CLEAR_VALUE to 0 for a single clear
 * and never writes it again, so its later depth clears are to the far plane
 * only because every flip restored 0xFFFFFF00 (RPCS3's flip_command resets
 * the whole register file, rsx_state::reset). Here it reaches every consumer
 * of the method stream, at the flip's place in it.
 * TODO: the rest of the reset image; this is the one register a title has
 * been seen to depend on. */
static void gcm_fifo_flip_resets_state(rsx_state* state)
{
    const u32 m = NV4097_SET_ZSTENCIL_CLEAR_VALUE, v = RSX_DSP_ZSTENCIL_CLEAR_RESET;
    rsx_process_method(state, m, v);
    if (rsx_draw_engine_enabled()) rsx_draw_engine_method(m, v);
}

/* Configuration */
static CellGcmConfig s_config;
/* Offset pages (1MB) known to be LOCAL-memory-derived (set by
 * cellGcmAddressToOffset when the guest converts a localAddress-range EA). */
static u8 s_local_offset_page[1024];

/* Command buffer control */
static CellGcmControl s_control;

/* Offset table storage
 *
 * set_offset_table/clear_offset_table keep these two host arrays in step with
 * the IO mappings, and that part was always fine. What was not: the tables
 * cellGcmGetOffsetTable hands out are indexed BY THE GUEST --
 * ioAddress[ea >> 20] and eaAddress[io >> 20] -- and it handed over 64-bit host
 * pointers through a struct whose guest form is two 4-byte fields, so the title
 * got two truncated addresses pointing at nothing it could read.
 *
 * The guest-visible copy lives in the reserved GCM window alongside the label
 * and control blocks, published on each call. 4096 pages covers the 4 GiB
 * address space at 1 MiB granularity, 8 KiB a side, and this is not a hot path.
 * 0xFFFF means "not mapped", as it does in the host tables. */
/* Default home for the HLE-visible GCM window; a port overrides it before
 * running guest code when its title claims this address range. */
uint32_t ppu_hle_inject_base = 0x20000000u;

static u16 s_io_address_table[65536];
static u16 s_ea_address_table[65536];

#define GCM_OFFSET_TABLE_PAGES   4096u                 /* 4 GiB / 1 MiB       */
#define GCM_OFFSET_TABLE_IO_ADDR (VM_HLE_INJECT_BASE + 0x3000u)           /* ea >> 20  -> io>>20 */
#define GCM_OFFSET_TABLE_EA_ADDR (VM_HLE_INJECT_BASE + 0x5000u)           /* io >> 20  -> ea>>20 */

/* Local memory bump allocator */
static u32 s_local_mem_allocated = 0;  /* next free offset in local memory */

/* IO memory mapping table */
typedef struct IoMapping {
    u32 ea;         /* effective address in main memory */
    u32 io;         /* IO offset (RSX-visible) */
    u32 size;       /* size of mapping */
    int active;     /* 1 if this slot is in use */
} IoMapping;

static IoMapping s_io_mappings[CELL_GCM_MAX_IO_MAPPINGS];
static int s_io_mapping_count = 0;
/* One past the highest slot ever handed out since the table was last cleared:
 * every active slot is below it. Slots are taken first-free, so it stays at
 * the peak number of simultaneous mappings. Lets gcm_ea2io_range(), which runs
 * on every SPU PUT, skip the never-used tail of the table. It only grows
 * between resets, so a reader racing a map or unmap elsewhere in the table
 * still reaches every mapping that stays active. */
static int s_io_mapping_hw = 0;

/* Callback handlers — these are GUEST OPD addresses passed by the
 * recompiled game, not host function pointers. Stored as uint32_t and
 * invoked through g_ps3_guest_caller (see ps3emu/guest_call.h). */

/* Handler mask exported for the RSX event delivery path. Bit layout matches
 * the RPCS3 SYS_RSX_EVENT enum (vblank=0x02, flip=0x04, user_cmd=0x80).
 * The runner's vblank tick reads this to decide which events to send to
 * the libgcm interrupt thread. Updated by Set*Handler below.
 *
 * If g_gcm_driver_info_ea is non-zero, the mask is also written to
 * driver_info + 0x12C0 so the game's own libgcm interrupt path can read it
 * directly from guest memory. The runner sets g_gcm_driver_info_ea during
 * RSX context allocation. */
uint32_t g_gcm_handler_mask = 0;
uint32_t g_gcm_driver_info_ea = 0;

static u32 s_flip_handler_opd     = 0;

/* GCM_FLIPCB_ONTICK=1: fire the guest flip handler only when the flip
 * completes (cellGcmTickFlip), not also when it is requested. */
static int gcm_flipcb_on_tick_only(void)
{
    static int v = -1;
    if (v < 0) v = getenv("GCM_FLIPCB_ONTICK") ? 1 : 0;
    return v;
}

static u32 s_vblank_handler_opd   = 0;
static u32 s_user_handler_opd     = 0;
static u32 s_second_v_handler_opd = 0;
/* YDKJ_HANDLERFIX: the handler OPD's code word (*(opd)) gets clobbered to 0 by a
 * mislifted store, so g_ps3_guest_caller reads code=0 -> "not registered" and the
 * game's per-flip/vblank callback never fires -> render/advance loop stalls. We
 * capture the code at Set*Handler time (OPD still valid) and restore the OPD word
 * before each invocation if it's been clobbered. */
extern u32 vm_read32(unsigned int);
static u32 s_flip_handler_code    = 0;
static u32 s_vblank_handler_code  = 0;
static void ydkj_restore_handler_opd(u32 opd, u32 code) {
    static int fix = -1; if (fix < 0) fix = getenv("YDKJ_HANDLERFIX") ? 1 : 0;
    if (!fix || !opd || !code) return;
    extern u8* vm_base; if (!vm_base) return;
    if (vm_read32(opd) == 0) {
        u8* p = vm_base + opd; p[0]=(u8)(code>>24); p[1]=(u8)(code>>16); p[2]=(u8)(code>>8); p[3]=(u8)code;
        static int _n=0; if(PS3_LOG_FIRST(_n, 6)) fprintf(stderr,"[HANDLERFIX] restored clobbered OPD 0x%08X code=0x%08X\n",opd,code);
    }
}
static void gcm_update_handler_mask(void)
{
    uint32_t m = 0;
    if (s_vblank_handler_opd) m |= 0x02;
    if (s_flip_handler_opd)   m |= 0x04;
    if (s_user_handler_opd)   m |= 0x80;
    g_gcm_handler_mask = m;
    if (g_gcm_driver_info_ea)
        vm_write32(g_gcm_driver_info_ea + 0x12C0, m);
}

/* Legacy host-typed slots kept around for any caller still treating
 * these as host pointers. New code should use the _opd slots. */
static CellGcmFlipHandler    s_flip_handler    = NULL;
static CellGcmVBlankHandler  s_vblank_handler  = NULL;
static CellGcmUserHandler    s_user_handler    = NULL;
static CellGcmSecondVHandler s_second_v_handler = NULL;

/* Flip timing */
static u64 s_last_flip_time = 0;

/* VBlank counter (incremented on each flip as approximation) */
static u32 s_vblank_count = 0;

/* IO map reservation tracking */
static u32 s_io_map_reserved = 0;  /* bytes reserved for IO mapping */

/* Default FIFO mode */
static s32 s_default_fifo_mode = 0;

/* Graphics / queue handlers */
static CellGcmGraphicsHandler s_graphics_handler = NULL;
static CellGcmQueueHandler    s_queue_handler    = NULL;

/* Second V / VBlank frequency */
static u32 s_second_v_frequency = 0;
static u32 s_vblank_frequency   = 0;

/* User command */
#ifdef _WIN32
static volatile LONG s_user_command = 0;
#define GCM_USER_STORE(cmd) InterlockedExchange(&s_user_command, (LONG)(cmd))
/* Pair the pending marker with its cause so a later producer cannot
 * overwrite a cause already claimed by the callback pump. */
static volatile LONG64 s_user_pending = 0;
#define GCM_USER_PENDING_STORE(value) InterlockedExchange64(&s_user_pending, (LONG64)(value))
#define GCM_USER_PENDING_TAKE() ((u64)InterlockedExchange64(&s_user_pending, 0))
#else
#include <stdatomic.h>
static atomic_uint s_user_command = 0;
#define GCM_USER_STORE(cmd) atomic_store(&s_user_command, (cmd))
static _Atomic(u64) s_user_pending = 0;
#define GCM_USER_PENDING_STORE(value) atomic_store(&s_user_pending, (value))
#define GCM_USER_PENDING_TAKE() atomic_exchange(&s_user_pending, 0)
#endif

/* Tile configuration (up to 15 tiles, 8 commonly used) */
static CellGcmTileInfo s_tiles[CELL_GCM_MAX_TILE_COUNT];

/* Every RSX client reads and writes tiled main memory through the tiling
 * (rsx_tiling.h): publish what is bound. */
static void gcm_tile_publish(u32 index)
{
    const CellGcmTileInfo* t = &s_tiles[index];
    if (t->bound) rsx_tiling_set(index, t->tile & 1u, t->offset, t->size, t->pitch, t->bank);
    else          rsx_tiling_set(index, 0, 0, 0, 0, 0);
}

static void gcm_tiles_publish(void)
{
    for (u32 i = 0; i < CELL_GCM_MAX_TILE_COUNT; i++) gcm_tile_publish(i);
}

/* Zcull configuration (8 zcull regions) */
static CellGcmZcullInfo s_zcull[CELL_GCM_MAX_ZCULL_COUNT];

/* Report data area (256 slots, each 16 bytes) */
static CellGcmReportData s_report_data[CELL_GCM_MAX_REPORT_COUNT];

/* NV4097_SET_CONTEXT_DMA_REPORT (0x1A8): where NV4097_GET_REPORT writes.
 * Local (0xFEED0000, the default): the s_report_data slots above, read back
 * through cellGcmGetReport* / cellGcmGetReportDataAddress. Main memory
 * (0xFEED0001, or CELL_GCM_CONTEXT_DMA_REPORT_LOCATION_MAIN 0xBAD68000): the
 * report's 24-bit offset is an IO offset, and the 16-byte report goes to
 * guest memory at gcm_io2ea(offset), where the title reads it itself.
 * Killzone 3 sets 0xFEED0001 and keeps its reports in its own frame data. */
static u32 s_report_dma = 0xFEED0000u;
static u64 s_report_last_ts;

/* GET_REPORT timestamp in nanoseconds, strictly rising: two reports in one
 * walker pass must not share a time stamp or go backwards. The clock is Rust
 * (rsx/walker.rs, upstream #753): PS3RECOMP_GCM_REPORT_BUSY_SCALE=<0..1> is the
 * share of the walker's drain time the stamps count, 1 (the host time) by
 * default; 0 leaves the RSX's own work out, for a title that scales its
 * detail by GPU time measured with reports. */
extern u64 ph_gcm_report_stamp(u64 now, u64 last);
extern int ph_gcm_report_hides_drain(void);
extern void ph_gcm_report_drain(int begin, u64 now);
static u64 gcm_report_timestamp(void)
{
    s_report_last_ts = ph_gcm_report_stamp(get_timestamp_ns(), s_report_last_ts);
    return s_report_last_ts;
}

/* Label area (256 labels, each u32). Labels live in GUEST memory so the
 * recompiled game can poll them via vm_read32; cellGcmGetLabelAddress returns a
 * guest address into this window (16-byte spaced as on hardware). A host array
 * pointer would be read as a guest offset and land out of bounds. */
#define GCM_LABEL_GUEST_BASE  (VM_HLE_INJECT_BASE + 0x0000u)
#define GCM_LABEL_STRIDE      0x10u
static u32 s_labels[CELL_GCM_MAX_LABEL_COUNT];

/* GCM control register (put/get/ref). This MUST live in guest memory: the title
 * takes the pointer from cellGcmGetControlRegister, writes `put` when it kicks
 * the FIFO, and spins reading `get`/`ref` to know the RSX has caught up. A host
 * pointer would be read through vm_base as a guest address and never update, so
 * every FIFO-space / cellGcmFinish wait would hang. Placed just past the 256
 * label slots (0x03000000..0x03001000). Fields are big-endian (vm_write32). */
#define GCM_CONTROL_GUEST_ADDR (VM_HLE_INJECT_BASE + 0x2000u)

/* Synthetic guest code EA for the FIFO command-buffer-full callback. The title's
 * inline gcmReserve calls context->callback(context, count) when `current` nears
 * `end`; we point the context's callback OPD at this EA and register it in the
 * PPU function table (ppu_sysprx.cpp: hle_gcm_callback) so the indirect call
 * routes back into cellGcm_fifo_recycle(). Lives in the injected control page,
 * never real guest code. MUST match GCM_FIFO_CALLBACK_SENTINEL_EA there. */
#define GCM_FIFO_CALLBACK_SENTINEL_EA (VM_HLE_INJECT_BASE + 0x2F00u)

/* EA the ticker's RSX drain has consumed up to. Exposed so the wrap callback can
 * wait for the RSX to catch up before recycling the ring (else the frame's
 * just-written commands are lost). Updated in cellGcm_rsx_process_fifo. */
volatile u32 g_gcm_fifo_drained_ea = 0;

/* The guest variable cellGcmInit's ctx_out pointed at -- the title's own
 * gCellGcmCurrentContext. A title that switches to a command buffer of its own
 * does it by repointing this, and until something reads it back the runtime has
 * no way to notice. GCM_CTXDBG=1 reports it. */
static u32 s_gcm_ctx_out_ea = 0;

/* Set by cellGcm_syscall_bringup: this run reaches RSX through the lv2 sys_rsx_*
 * syscalls (libs/video/sys_rsx.c) rather than through the HLE cellGcm* imports. */
static int s_gcm_syscall_mode = 0;

/* ---------------------------------------------------------------------------
 * Internal helpers
 * -----------------------------------------------------------------------*/

/* The guest's copy of the tables is the real thing once cellGcmGetOffsetTable
 * has handed it out: titles keep the pointers and convert addresses inline
 * (ioAddress[ea >> 20], 0xFFFF and up meaning unmapped) instead of calling
 * cellGcmAddressToOffset. Publishing only inside cellGcmGetOffsetTable left
 * every later map and unmap out of it. God of War: Ascension maps more main
 * memory after taking the table, converts a command buffer pointer in it to
 * `put`, gets -1, and the FIFO walker then runs off the end of its commands
 * into shader microcode. From the first hand-out on, each changed entry is
 * written through. */
static int s_offset_tables_published;
static void gcm_mirror_offset_entry(u32 ea_page, u32 io_page)
{
    if (!s_offset_tables_published) return;
    if (ea_page < GCM_OFFSET_TABLE_PAGES)
        vm_write16(GCM_OFFSET_TABLE_IO_ADDR + ea_page * 2, s_io_address_table[ea_page]);
    if (io_page < GCM_OFFSET_TABLE_PAGES)
        vm_write16(GCM_OFFSET_TABLE_EA_ADDR + io_page * 2, s_ea_address_table[io_page]);
}

/* Populate the offset table entries for an IO mapping */
static void populate_offset_table(u32 ea, u32 io, u32 size)
{
    /*
     * The offset table uses 1MB pages (20-bit shift).
     * ioAddress[ea >> 20] = io >> 20   (EA -> IO offset)
     * eaAddress[io >> 20] = ea >> 20   (IO offset -> EA)
     */
    /* Round UP: a mapping is described by whole 1MB table entries, so a size
     * that is not a multiple of 1MB still needs its final partial page mapped.
     * Truncating dropped that page -- and dropped the mapping ENTIRELY for any
     * size below 1MB (pages == 0) -- after which cellGcmResolveOffset finds no
     * IO entry and falls back to VRAM, where the guest never wrote anything. */
    u32 pages = (size + 0xFFFFFu) >> 20;  /* number of 1MB pages, rounded up */
    u32 ea_page = ea >> 20;
    u32 io_page = io >> 20;

    for (u32 i = 0; i < pages && (ea_page + i) < 65536 && (io_page + i) < 65536; i++) {
        s_io_address_table[ea_page + i] = (u16)(io_page + i);
        s_ea_address_table[io_page + i] = (u16)(ea_page + i);
        gcm_mirror_offset_entry(ea_page + i, io_page + i);
    }
}

/* Clear offset table entries for an IO mapping */
static void clear_offset_table(u32 ea, u32 io, u32 size)
{
    u32 pages = size >> 20;
    u32 ea_page = ea >> 20;
    u32 io_page = io >> 20;

    for (u32 i = 0; i < pages && (ea_page + i) < 65536 && (io_page + i) < 65536; i++) {
        s_io_address_table[ea_page + i] = 0xFFFF;
        s_ea_address_table[io_page + i] = 0xFFFF;
        gcm_mirror_offset_entry(ea_page + i, io_page + i);
    }
}

/* Find an IO mapping by EA */
static IoMapping* find_mapping_by_ea(u32 ea)
{
    for (int i = 0; i < CELL_GCM_MAX_IO_MAPPINGS; i++) {
        if (s_io_mappings[i].active && s_io_mappings[i].ea == ea)
            return &s_io_mappings[i];
    }
    return NULL;
}

/* Find an IO mapping by IO offset */
static IoMapping* find_mapping_by_io(u32 io)
{
    for (int i = 0; i < CELL_GCM_MAX_IO_MAPPINGS; i++) {
        if (s_io_mappings[i].active && s_io_mappings[i].io == io)
            return &s_io_mappings[i];
    }
    return NULL;
}

/* Find a free IO mapping slot */
static IoMapping* find_free_mapping(void)
{
    for (int i = 0; i < CELL_GCM_MAX_IO_MAPPINGS; i++) {
        if (!s_io_mappings[i].active) {
            /* Raised before the caller activates the slot; a caller that then
             * fails leaves it one slot high, which only costs a visit. */
            if (i >= __atomic_load_n(&s_io_mapping_hw, __ATOMIC_RELAXED))
                __atomic_store_n(&s_io_mapping_hw, i + 1, __ATOMIC_RELAXED);
            return &s_io_mappings[i];
        }
    }
    return NULL;
}

/* Valid tiled pitch sizes (power-of-two aligned, common RSX values) */
static const u32 s_valid_pitches[] = {
    0x0200, 0x0300, 0x0400, 0x0500, 0x0600, 0x0700, 0x0800,
    0x0A00, 0x0C00, 0x0D00, 0x0E00, 0x1000, 0x1400, 0x1800,
    0x1A00, 0x1C00, 0x2000, 0x2800, 0x3000, 0x3400, 0x3800,
    0x4000, 0x5000, 0x6000, 0x6800, 0x7000, 0x8000, 0xA000,
    0xC000, 0xD000, 0xE000, 0x10000
};
static const int s_valid_pitch_count = sizeof(s_valid_pitches) / sizeof(s_valid_pitches[0]);

/* ---------------------------------------------------------------------------
 * API implementations -- Initialization
 * -----------------------------------------------------------------------*/

/* NID: 0xB2E761D4 */
s32 cellGcmInit(u32 cmdSize, u32 ioSize, u32 ioAddress)
{
    printf("[cellGcmSys] Init(cmdSize=0x%X, ioSize=0x%X, ioAddr=0x%08X)\n",
           cmdSize, ioSize, ioAddress);

    if (s_gcm_initialized) {
        printf("[cellGcmSys] WARNING: already initialized\n");
        return CELL_GCM_ERROR_FAILURE;
    }

    memset(s_display_buffers, 0, sizeof(s_display_buffers));
    memset(s_display_buffer_set, 0, sizeof(s_display_buffer_set));
    memset(&s_config, 0, sizeof(s_config));
    memset(&s_control, 0, sizeof(s_control));
    memset(s_io_mappings, 0, sizeof(s_io_mappings));
    __atomic_store_n(&s_io_mapping_hw, 0, __ATOMIC_RELAXED);
    memset(s_tiles, 0, sizeof(s_tiles));
    gcm_tiles_publish();
    memset(s_zcull, 0, sizeof(s_zcull));
    memset(s_report_data, 0, sizeof(s_report_data));
    s_report_dma = 0xFEED0000u;
    memset(s_labels, 0, sizeof(s_labels));
    memset(s_io_address_table, 0xFF, sizeof(s_io_address_table));
    memset(s_ea_address_table, 0xFF, sizeof(s_ea_address_table));

    /*
     * Populate a plausible configuration.
     * In a real implementation these would reflect actual allocated memory.
     */
    s_config.localAddress    = 0xC0000000;  /* typical RSX local mem base */
    s_config.localSize       = 0x0F900000u;  /* 249 MB: retail PS3 value; 256 MB overflows 28-bit heap size field */
    s_config.ioAddress       = ioAddress;
    s_config.ioSize          = ioSize;
    s_config.memoryFrequency = 650000000;   /* 650 MHz */
    s_config.coreFrequency   = 500000000;   /* 500 MHz */

    s_local_mem_allocated = 0;
    s_io_mapping_count = 0;
    /* Unmapped = 0xFFFF. The tables are static (zero-initialized), so without
     * this every unmapped EA page silently aliased io page 0 (and vice versa),
     * producing plausible-but-wrong offsets instead of a translation failure. */
    memset(s_io_address_table, 0xFF, sizeof(s_io_address_table));
    memset(s_ea_address_table, 0xFF, sizeof(s_ea_address_table));
    s_current_display_buffer_id = 0;
    s_flip_handler = NULL;
    s_vblank_handler = NULL;
    s_user_handler = NULL;
    s_second_v_handler = NULL;
    s_last_flip_time = get_timestamp_ns();
    s_flip_status = CELL_GCM_FLIP_STATUS_DONE;
    s_flip_mode = CELL_GCM_DISPLAY_VSYNC;
    s_debug_level = CELL_GCM_DEBUG_LEVEL0;
    s_vblank_count = 0;
    s_io_map_reserved = 0;
    s_default_fifo_mode = 0;
    s_graphics_handler = NULL;
    s_queue_handler = NULL;
    s_second_v_frequency = 0;
    s_vblank_frequency = 0;
    GCM_USER_STORE(0);
    GCM_USER_PENDING_STORE(0);

    /* Set up the initial IO mapping for the command buffer region */
    if (ioAddress != 0 && ioSize > 0) {
        populate_offset_table(ioAddress, 0, ioSize);

        s_io_mappings[0].ea     = ioAddress;
        s_io_mappings[0].io     = 0;
        s_io_mappings[0].size   = ioSize;
        __atomic_store_n(&s_io_mapping_hw, 1, __ATOMIC_RELAXED);
        s_io_mappings[0].active = 1;
        s_io_mapping_count = 1;
    }

    /* Zero the guest-visible control register (put/get/ref). */
    vm_write32(GCM_CONTROL_GUEST_ADDR + 0, 0);
    vm_write32(GCM_CONTROL_GUEST_ADDR + 4, 0);
    vm_write32(GCM_CONTROL_GUEST_ADDR + 8, 0);

    /* Watch SPU DMA for pushbuffers. A title that builds its command stream on
     * an SPU never tells libgcm where that stream is, so the write is the only
     * evidence of it -- see gcm_note_spu_put. Costs one NULL check per SPU DMA
     * for titles that do not. */
    { extern void (*g_spu_put_hook)(u32 ea, u32 size);
      void gcm_note_spu_put(u32 ea, u32 size);       /* defined with the walker */
      void gcm_forget_spu_blocks(void);
      gcm_forget_spu_blocks();
      g_spu_put_hook = gcm_note_spu_put; }

    s_gcm_initialized = 1;
    return CELL_OK;
}

/* GCM_FIFO_SEGMENT=<bytes>: hand the title its command ring a segment at a
 * time, as libgcm does (RPCS3's _cellGcmInitBody uses 32 KB). The context's
 * `end` is the end of the current segment, so the title's own reserve calls
 * the buffer-full callback at every segment; the callback publishes `put`
 * there and moves on (gcm_fifo_next_segment). The RSX then starts on a frame
 * while the title is still writing it. With the whole ring as one segment,
 * as before, `put` moves only when the title flushes: God of War HD flushes
 * twice a frame, the second time at its flip, so its ~1.2 MB of commands
 * reached the walker in one go and the title and the walker took turns.
 * Unset (the default), nothing changes. */
static u32 s_seg_size = 0, s_ring_begin = 0, s_ring_end = 0;

/* Reusable _cellGcmInitBody core (NID 0x15BAE46B). See cellGcmSys.h for why the
 * guest vm is injected as callbacks. The CellGcmContextData layout here is the
 * one proven in the shipping Simpsons port (begin@0/end@4/current@8/callback@C);
 * getting it wrong makes the game read `current` as the callback OPD and stall
 * in cellGcmFlush. The command buffer is the start of the game's IO region. */
u32 cellGcmSetupContext(u32 ctx_out_addr, u32 cmdSize, u32 ioSize, u32 ioAddress,
                        CellGcmGuestAlloc galloc, CellGcmGuestWrite32 gwrite32)
{
    if (cmdSize < 0x10000)
        cmdSize = 0x10000;

    /* PSL1GHT's gcmInitBody passes ioAddress = 0, expecting gcm to allocate the
     * IO region itself (the official SDK has the app allocate and pass it).
     * Taking the 0 literally put the FIFO command buffer at guest address 0 --
     * the guest then wrote its command stream over low memory and every offset
     * resolution failed. Allocate a guest region of ioSize instead. */
    if (ioAddress == 0 && galloc)
        ioAddress = galloc(ioSize ? ioSize : 0x100000, 0x100000);

    cellGcmInit(cmdSize, ioSize, ioAddress);

    u32 cmdbuf = ioAddress;                 /* FIFO lives at the IO region start */
    {
        const char* e = getenv("GCM_FIFO_SEGMENT");
        const u32 seg = e ? (u32)strtoul(e, NULL, 0) : 0;
        if (seg >= 0x1000 && (seg & 0xFFFu) == 0 && cmdSize >= 2 * seg) {
            s_seg_size = seg;
            s_ring_begin = cmdbuf;
            s_ring_end = cmdbuf + cmdSize - cmdSize % seg;
            printf("[cellGcmSys] command ring 0x%08X-0x%08X in %u KB segments%c",
                   s_ring_begin, s_ring_end, seg / 1024, 10);
        }
    }
    u32 cdata  = galloc ? galloc(16, 16) : 0;
    if (cdata && gwrite32) {
        gwrite32(cdata + 0x0, cmdbuf);              /* begin   */
        /* end: the wrap JUMP's slot, as in the SDK (#648); with GCM_FIFO_SEGMENT
         * (#566) the first segment less the 4 bytes its closing JUMP needs. */
        gwrite32(cdata + 0x4, s_seg_size ? cmdbuf + s_seg_size - 4 : cmdbuf + cmdSize - 4);
        gwrite32(cdata + 0x8, cmdbuf);              /* current */
        /* Command-buffer-full callback: a guest OPD {func, toc} routed to
         * hle_gcm_callback -> cellGcm_fifo_recycle. Without a real callback the
         * ring never recycles and the FIFO wedges once `current` reaches `end`. */
        u32 opd = galloc ? galloc(8, 8) : 0;
        if (opd) {
            gwrite32(opd + 0x0, GCM_FIFO_CALLBACK_SENTINEL_EA);  /* func EA */
            gwrite32(opd + 0x4, 0);                              /* toc (unused) */
            gwrite32(cdata + 0xC, opd);                          /* callback OPD */
        } else {
            gwrite32(cdata + 0xC, 0);
        }
        if (ctx_out_addr)
            gwrite32(ctx_out_addr, cdata);          /* *context = &ctxdata */
        s_gcm_ctx_out_ea = ctx_out_addr;   /* the title's gCellGcmCurrentContext */
        s_gcm_context_ea = cdata;                   /* RSX drains commands from here */
    }
    return cdata;
}

s32 cellGcmGetConfiguration(CellGcmConfig* config)
{
    /* `config` is a GUEST address; write the 6 u32 fields big-endian via
     * vm_write32 (a raw *config = s_config faults / is host-endian). The game
     * reads localAddress/localSize from here to lay out VRAM framebuffers. */
    uint32_t cfg = (uint32_t)(uintptr_t)config;
    if (!cfg)
        return CELL_GCM_ERROR_INVALID_VALUE;

    vm_write32(cfg +  0, s_config.localAddress);
    vm_write32(cfg +  4, s_config.ioAddress);
    vm_write32(cfg +  8, s_config.localSize);
    vm_write32(cfg + 12, s_config.ioSize);
    vm_write32(cfg + 16, s_config.memoryFrequency);
    vm_write32(cfg + 20, s_config.coreFrequency);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Command buffer control
 * -----------------------------------------------------------------------*/

/* NID: 0x8572A8E0 */
CellGcmControl* cellGcmGetControlRegister(void)
{
    /* Return the GUEST address of the control register (not &s_control, a host
     * pointer). The recompiled title reads/writes it through vm_base, so it must
     * be a guest EA for put/get/ref to actually flow. */
    return (CellGcmControl*)(uintptr_t)GCM_CONTROL_GUEST_ADDR;
}

/* ---------------------------------------------------------------------------
 * Display / flip
 * -----------------------------------------------------------------------*/

/* NID: 0xDB23E867 */
u32 cellGcmGetCurrentField(void)
{
    /* Returns 0 or 1 for interlaced; always 0 for progressive. */
    return 0;
}

/* NID: 0xA53D12AE */
void cellGcmSetFlipMode(u32 mode)
{
    printf("[cellGcmSys] SetFlipMode(mode=%u)\n", mode);
    s_flip_mode = mode;
}

/* NID: 0xC44D8F34 */
void cellGcmSetWaitFlip(void)
{
    /* Block until the pending flip completes (the present thread marks it done
     * via cellGcmTickFlip, ~once per display refresh). This throttles the title
     * to vsync; without it the guest loops unthrottled and many frames batch
     * into a single host present -> the console text stacks/duplicates. */
#ifdef _WIN32
    __declspec(dllimport) void __stdcall Sleep(unsigned long);
#endif  /* elsewhere: runtime/platform/win32_compat.h */
    for (int i = 0; i < 64 && s_flip_status == CELL_GCM_FLIP_STATUS_WAITING; i++)
        Sleep(1);
    /* A flip still WAITING after the bound is left to the tick. Forcing DONE
     * here skipped its completion: the tick only completes WAITING flips, so
     * the flip handler never ran for it, and inFAMOUS 2, whose handler writes
     * the FIFO put it deferred, hung with get == put whenever a frame took
     * longer than the bound. */
}

/* NID: 0xDF6476BD. The same wait without libgcm's command-buffer space check;
 * this HLE writes no command, so it is the same call. GH3 makes it ~36 times
 * a boot and got a faked CELL_OK (no wait at all) before this was registered. */
void cellGcmSetWaitFlipUnsafe(void) { cellGcmSetWaitFlip(); }

/* NID: 0x51C9D62B */
void cellGcmResetFlipStatus(void)
{
    { static int n = 0;
      static int fd = -1; if (fd < 0) fd = getenv("FLIP_DBG") ? 1 : 0;
      if (fd && PS3_LOG_FIRST(n, 12))
          fprintf(stderr, "[FLIP] ResetFlipStatus%c", 10); }
    FLIP_LOCK();
    s_flip_status = CELL_GCM_FLIP_STATUS_WAITING;
    s_flip_req_seq++;
    FLIP_UNLOCK();
}

/* NID: 0xE315A0B2 */
u32 cellGcmGetFlipStatus(void)
{
    /* Avoid host-calling the guest OPDs directly (they're not valid host
     * function pointers). Use cellGcmTickVBlank() / TickFlip() instead,
     * which dispatch via g_ps3_guest_caller — see below. */
    /* Report the CURRENT status; cellGcmTickFlip (the ticker's 60Hz vblank
     * beat) completes pending flips. The old self-completing version made
     * every wait-for-flip loop exit on its first poll, so titles ran
     * completely unpaced (wave: 95 fps with a fixed-dt simulation). */
    { static int n = 0;
      static int fd = -1; if (fd < 0) fd = getenv("FLIP_DBG") ? 1 : 0;
      if (fd && PS3_LOG_FIRST(n, 24))
          fprintf(stderr, "[FLIP] GetFlipStatus -> %u (0=DONE 1=WAITING)%c",
                  s_flip_status, 10); }
    return s_flip_status;
}

/* Host-side ticks. The game's host driver (e.g. flow main.cpp) calls
 * these periodically so registered guest handlers fire — that's what
 * drives the title-screen state machine for many games. */
#include "ps3emu/guest_call.h"

/* ---------------------------------------------------------------------------
 * Serialized vblank/flip/user handler delivery.
 *
 * Tick producers publish pending work. The runner pumps it at HLE boundaries
 * or on a dedicated callback thread. The pump serializes guest handlers with
 * one another; it does not stop unrelated guest execution on other threads.
 * -----------------------------------------------------------------------*/
#ifdef _WIN32
#include <windows.h>
static volatile LONG s_gcm_pending = 0;    /* bit0 = vblank, bit1 = flip */
/* Wakes one guest thread blocked in a semaphore wait, which then pumps (see
 * ppu_gcm_wait_pump). Auto-reset; NULL until the first such wait. */
static HANDLE s_gcm_pump_ev = NULL;
static void gcm_pump_wake(void) { if (s_gcm_pump_ev) SetEvent(s_gcm_pump_ev); }
#define GCM_PENDING_SET(bits)  (InterlockedOr(&s_gcm_pending, (bits)), gcm_pump_wake())
#define GCM_PENDING_TAKE()     InterlockedExchange(&s_gcm_pending, 0)
static volatile LONG s_gcm_pumping = 0;
#define GCM_PUMP_TRY_ENTER() (InterlockedCompareExchange(&s_gcm_pumping, 1, 0) == 0)
#define GCM_PUMP_LEAVE()     InterlockedExchange(&s_gcm_pumping, 0)
#else
#include <stdatomic.h>
static atomic_int s_gcm_pending = 0;
#define GCM_PENDING_SET(bits)  atomic_fetch_or(&s_gcm_pending, (bits))
#define GCM_PENDING_TAKE()     atomic_exchange(&s_gcm_pending, 0)
static atomic_flag s_gcm_pumping = ATOMIC_FLAG_INIT;
#define GCM_PUMP_TRY_ENTER() (!atomic_flag_test_and_set_explicit(&s_gcm_pumping, memory_order_acquire))
#define GCM_PUMP_LEAVE()     atomic_flag_clear_explicit(&s_gcm_pumping, memory_order_release)
#endif

/* Called by the vblank ticker thread. NO guest code -- advance the vblank count
 * and mark a vblank+flip tick pending for the main thread to deliver. */
/* The FIFO walker's registers live in Rust (perihelion-runtime rsx/walker/drain.rs, Regs,
 * same layout); the walker's old statics keep their names here as macros. Only the walker
 * thread writes them, under s_gcm_fifo_lock, but for the FIFO-reset syscall and the ring
 * recycle's wait on s_fifo_back_jumps, as before. */
typedef struct {
    u32 getoff, calloff, get_published, last_ring_off, sema_offset;
    int sema_wait, sema_blocked_pass, park_pass, report_hold_pass;
    u32 park_off, park_put;
    volatile u32 back_jumps;
    unsigned long long park_since;
    uint64_t ft_sema_t0;
    u32 tr_off[64], tr_w[64], tr_i;
} ph_gcm_walker_regs;
extern ph_gcm_walker_regs ph_gcm_walker;
_Static_assert(sizeof(ph_gcm_walker_regs) == 584, "ph_gcm_walker_regs matches rsx/walker/drain.rs");
#define s_fifo_getoff       (ph_gcm_walker.getoff)       /* the walker's get, an IO offset */
#define s_fifo_calloff      (ph_gcm_walker.calloff)      /* one-deep CALL return slot */
#define s_get_published     (ph_gcm_walker.get_published) /* get as the walker last wrote it */
#define s_last_ring_off     (ph_gcm_walker.last_ring_off) /* last offset below put consumed */
#define s_sema_offset       (ph_gcm_walker.sema_offset)  /* NV406E semaphore offset */
#define s_fifo_sema_wait    (ph_gcm_walker.sema_wait)    /* held on a semaphore ACQUIRE */
#define s_sema_blocked_pass (ph_gcm_walker.sema_blocked_pass)
#define s_park_pass         (ph_gcm_walker.park_pass)
#define s_report_hold_pass  (ph_gcm_walker.report_hold_pass)
#define park_off            (ph_gcm_walker.park_off)     /* the self-JUMP park waited on */
#define park_put            (ph_gcm_walker.park_put)
#define park_since          (ph_gcm_walker.park_since)
#define s_fifo_back_jumps   (ph_gcm_walker.back_jumps)   /* backward JUMPs taken */
#define s_ft_sema_t0        (ph_gcm_walker.ft_sema_t0)
#define s_tr_off            (ph_gcm_walker.tr_off)       /* last headers consumed */
#define s_tr_w              (ph_gcm_walker.tr_w)
#define s_tr_i              (ph_gcm_walker.tr_i)

void cellGcm_request_tick(void)
{
    s_vblank_count++;
    /* GCM_FLIP_NEEDS_FIFO=1: only mark a flip pending once the walker has
     * actually consumed up to `put`.
     *
     * A title's fifo-finish can use flip status as a fast path -- Twisted
     * Metal's reads it first and, if the flip is done, skips waiting for `get`
     * entirely. Completing a flip on the 60 Hz beat regardless of FIFO
     * progress therefore tells it the RSX has caught up when it has not, and
     * it recycles a FIFO block the walker is still inside, overwriting the
     * JUMP out of it. Off by default: a title whose FIFO never drains would
     * stop flipping entirely. */
    { static int need = -1;
      if (need < 0) { const char* e = getenv("GCM_FLIP_NEEDS_FIFO"); need = e ? atoi(e) : 0; }
      if (need) {
          u32 put = vm_read32(GCM_CONTROL_GUEST_ADDR + 0);
          const int flip = s_fifo_getoff == put;
          if (flip) { FLIP_LOCK(); s_flip_tick_seq = s_flip_req_seq; FLIP_UNLOCK(); }
          GCM_PENDING_SET(flip ? 3 : 1);
          return;
      } }
    /* A flip queued in the command stream completes when the drain reaches
     * its marker, as on the RSX; until then this beat is a vblank only.
     * Completing it on the beat told Twisted Metal the RSX had finished frames
     * it had not reached, and the title rebuilt command segments the walker
     * was still waiting to execute. Flips that never went through the stream
     * are unaffected. The completion is stamped with the flip requested last
     * (see ppu_gcm_pump). */
    if (gcm_flip_executed_take()) {
        FLIP_LOCK(); s_flip_tick_seq = s_flip_req_seq; FLIP_UNLOCK();
        GCM_PENDING_SET(3);
    } else {
        GCM_PENDING_SET(1);
    }
}

/* Deliver pending handlers on the calling host thread. Serialize the entire
 * claim-and-deliver sequence across threads: an HLE boundary and a host ticker
 * may both pump, and newer causes must not overtake already claimed callbacks.
 * A nonblocking guard also prevents nested callbacks from reentering. Leave
 * pending notifications untouched when another pump is active. */
#ifdef _WIN32
/* For sys_semaphore_wait. A guest thread blocked there also waits on this
 * event and, when it fires, runs *pump (ppu_gcm_pump) to deliver what is
 * pending, as a timer sleep or an HLE call does. Without it a flip handler
 * waits for some guest thread to reach one of those: about 1 ms a frame in
 * God of War HD, whose main thread sits in a semaphore wait until its flip
 * handler posts that semaphore. */
void ppu_gcm_pump(void);
void* ppu_gcm_wait_pump(void (**pump)(void))
{
    if (!s_gcm_pump_ev) {
        HANDLE e = CreateEventA(NULL, FALSE, FALSE, NULL);
        if (e && InterlockedCompareExchangePointer((PVOID volatile*)&s_gcm_pump_ev, e, NULL) != NULL)
            CloseHandle(e);
        if (s_gcm_pending || s_user_pending) gcm_pump_wake();
    }
    *pump = ppu_gcm_pump;
    return (void*)s_gcm_pump_ev;
}
#endif

/* GCM_HANDLER_THREAD=1: deliver the guest's vblank/flip/user handlers only on a
 * dedicated host thread, as the PS3 does on its GCM interrupt thread. Pumped at
 * an HLE boundary, a handler runs nested in whatever guest thread made the call
 * and inherits its thread id, so a handler taking a lock that thread already
 * holds re-enters it instead of waiting. MLB The Show 16's lock wrappers record
 * the owner id and unlock only for the recorded owner: its flip handler,
 * delivered inside its DisplayFlip thread, cleared that record, DisplayFlip's
 * own unlock was skipped and the lock leaked, freezing the game. */
void ppu_gcm_pump(void);
static unsigned long s_gcm_intr_tid = 0;
static int gcm_handler_thread_on(void)
{
    static int v = -1;
    if (v < 0) { const char* e = getenv("GCM_HANDLER_THREAD"); v = (e && *e && *e != '0') ? 1 : 0; }
    return v;
}
#ifndef _WIN32
#include <pthread.h>
#endif
static DWORD WINAPI gcm_intr_main(LPVOID unused)
{
    (void)unused;
    s_gcm_intr_tid = (unsigned long)GetCurrentThreadId();
#ifdef _WIN32
    for (;;) { ppu_gcm_pump(); Sleep(1); }
#else
    for (;;) { ppu_gcm_pump(); usleep(250); }
#endif
    return 0;
}

#ifndef _WIN32
static void* gcm_intr_posix(void* a) { gcm_intr_main(a); return NULL; }
#endif

void ppu_gcm_pump(void)
{
    /* Every HLE call and timer sleep pumps, tens of thousands of times a
     * second, and almost always nothing is pending. Look before taking the
     * pump and swapping the pending words out: three atomic operations on
     * lines the ticker thread writes. A notification posted just after this
     * read is delivered by the next pump, as one posted while another thread
     * holds the pump is. */
    if (!s_gcm_pending && !s_user_pending) return;
    if (gcm_handler_thread_on() && (unsigned long)GetCurrentThreadId() != s_gcm_intr_tid) {
        static volatile long started = 0;
        if (!started && InterlockedCompareExchange(&started, 1, 0) == 0)
#ifdef _WIN32
            CreateThread(NULL, 1u << 20, gcm_intr_main, NULL, 0, NULL);
#else
        { pthread_t t; if (pthread_create(&t, NULL, gcm_intr_posix, NULL) == 0) pthread_detach(t); }
#endif
        return;   /* only the interrupt thread delivers */
    }
    if (!GCM_PUMP_TRY_ENTER()) return;
    long p = (long)GCM_PENDING_TAKE();
    u64 user = GCM_USER_PENDING_TAKE();
    /* GCM_PUMP_DBG=1: how often each guest handler is actually delivered. */
    { static int d = -1; static unsigned nv, nf, calls;
      if (d < 0) d = getenv("GCM_PUMP_DBG") ? 1 : 0;
      if (d) { calls++; if (p & 1) nv++; if (p & 2) nf++;
               if ((calls % 20000) == 0)
                   fprintf(stderr, "[gcm-pump] calls=%u vblank=%u flip=%u vcount=%u%c",
                           calls, nv, nf, s_vblank_count, 10); } }
    if ((p & 1) && s_vblank_handler_opd && g_ps3_guest_caller) {
        ydkj_restore_handler_opd(s_vblank_handler_opd, s_vblank_handler_code);
        g_ps3_guest_caller(s_vblank_handler_opd, (uint64_t)s_vblank_count,
                           0, 0, 0, 0, 0, 0, 0);
    }
    if (p & 2) {
        /* Delivery waits for a guest thread to reach an HLE call or a timer
         * sleep, so a newer flip may have been requested (status WAITING
         * again) since this completion was marked. Marking DONE then would
         * erase that request: the ticker only completes WAITING flips, so its
         * handler would never run. inFAMOUS 2 writes its next FIFO put from
         * the flip handler, and hung with get == put on exactly that. Leave
         * the newer flip WAITING for the next tick. */
        { extern void ps3_tl(char ev, u32 a, u32 b); ps3_tl('H', 0, 0); }
        FLIP_LOCK();
        if (s_flip_tick_seq == s_flip_req_seq)
            s_flip_status = CELL_GCM_FLIP_STATUS_DONE;
        FLIP_UNLOCK();
        if (s_flip_handler_opd && g_ps3_guest_caller) {
            ydkj_restore_handler_opd(s_flip_handler_opd, s_flip_handler_code);
            g_ps3_guest_caller(s_flip_handler_opd, 1, 0, 0, 0, 0, 0, 0, 0);
        }
    }
    if (user) {
        u32 cmd = (u32)user;
        if (s_user_handler_opd && g_ps3_guest_caller)
            g_ps3_guest_caller(s_user_handler_opd, (uint64_t)cmd, 0, 0, 0, 0, 0, 0, 0);
    }
    GCM_PUMP_LEAVE();
}

/* Back-compat: the old direct entry points now just mark a tick pending (so any
 * caller other than the ticker still works) -- delivery stays on the main thread. */
void cellGcmTickVBlank(void) { s_vblank_count++; GCM_PENDING_SET(1); }
/* Only deliver a flip completion when a flip is actually outstanding.
 *
 * Ticking unconditionally at 60 Hz fires the guest's flip handler even when
 * the guest never asked for a flip. A title whose handler touches the flip
 * status then livelocks: Tokyo Jungle's main loop is
 *
 *     do { usleep(100); } while (cellGcmGetFlipStatus() != DONE);
 *     cellGcmResetFlipStatus();
 *
 * and its handler runs code that puts the status back to WAITING, so the
 * poll never saw DONE and the game never rendered another frame. On hardware
 * the callback IS the flip interrupt -- no flip, no callback. */
extern void ps3_tl(char ev, u32 a, u32 b);
void cellGcmTickFlip(void)
{
    /* Same rule as cellGcm_request_tick: a flip still ahead of the drain has
     * not happened yet. */
    FLIP_LOCK();
    const int waiting = s_flip_status == CELL_GCM_FLIP_STATUS_WAITING && gcm_flip_executed_take();
    if (waiting) s_flip_tick_seq = s_flip_req_seq;
    FLIP_UNLOCK();
    if (waiting) { GCM_PENDING_SET(2); ps3_tl('T', s_current_display_buffer_id, 0); }
}

/* Drain the game's GCM FIFO into the RSX backend. Called from the present thread
 * (boot_main vblank_ticker). Not yet active: s_control.put stays 0 because
 * cellGcmGetControlRegister returns a HOST pointer, so the title's put writes
 * don't reach this struct (the control register must live in guest memory for
 * the recompiled code to update it via vm_write). Once that's fixed (+ the title
 * runs past its early self-exit to actually draw), parse get..put here with
 * rsx_process_command_buffer so the game's clears/draws render. */
/* RSX_FLIP_HIST=1: the time between guest flips, every 5 s -- how many frames
 * missed a vblank and the longest hitch (an average fps hides both). */
static void gcm_flip_hist(void)
{
    extern unsigned long long ps3_qpc_us(void);
    { static unsigned long long prev; const unsigned long long t = ps3_qpc_us();
      if (prev && rsx_draw_engine_enabled()) rsx_draw_engine_frame_mark(t - prev);
      prev = t; }
    static int on = -1;
    if (on < 0) on = getenv("RSX_FLIP_HIST") ? 1 : 0;
    if (!on) return;
    static unsigned long long last, t0, n[6], worst, lost_us;
    const unsigned long long now = ps3_qpc_us();
    if (last) {
        const unsigned long long d = now - last;
        const int b = d < 17500 ? 0 : d < 20000 ? 1 : d < 25000 ? 2 : d < 33400 ? 3 : d < 50000 ? 4 : 5;
        n[b]++;
        if (d > worst) worst = d;
        if (d > 16667) lost_us += d - 16667;
    }
    last = now;
    if (!t0) t0 = now;
    if (now - t0 >= 5000000ull) {
        fprintf(stderr, "[flip-hist] <17.5ms %llu, 17.5-20 %llu, 20-25 %llu, 25-33 %llu, 33-50 %llu, >50 %llu; worst %.1f ms, %.0f ms over 16.7%c",
                n[0], n[1], n[2], n[3], n[4], n[5], worst / 1e3, lost_us / 1e3, 10);
        for (int i = 0; i < 6; i++) n[i] = 0;
        worst = lost_us = 0; t0 = now;
    }
}

/* Translate an RSX IO offset to a guest EA via the offset table (1MB pages,
 * populated by cellGcmInit / cellGcmMapMainMemory / MapEaIoAddress). */
static u32 gcm_io2ea(u32 io)
{
    u32 page = io >> 20;
    if (page >= 65536) return 0;
    u16 ea_page = s_ea_address_table[page];
    if (ea_page == 0xFFFF) return 0;
    return ((u32)ea_page << 20) | (io & 0xFFFFFu);
}

/* For the RSX method layer: semaphores aimed at main memory carry IO offsets. */
u32 gcm_io_offset_to_ea(u32 io) { return gcm_io2ea(io); }

/* RSX get pointer (IO offset) + one-deep CALL return slot. The FIFO-wrap
 * recycle path teleports these when it resets a ring without a JUMP command. */
/* Milliseconds on a monotonic clock, for the runtime's own timeouts and rate
 * logs. Off Windows this returned 0, so every interval measured with it was
 * 0 there: rate logs never printed and timeouts never expired. */
/* Nonzero while a GPU replay runs a drain: the live clock at that drain, so the
 * walker's timeouts decide as they did in the recorded run (gcm_capture_ops). */
unsigned long long g_gcm_replay_ms = 0;
unsigned long long ps3_ms_now(void)
{
    const unsigned long long replay = __atomic_load_n(&g_gcm_replay_ms, __ATOMIC_RELAXED);   /* the replay thread sets it */
    if (replay) return replay;
#ifdef _WIN32
    return (unsigned long long)GetTickCount64();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (unsigned long long)ts.tv_sec * 1000ull + (unsigned long long)ts.tv_nsec / 1000000ull;
#endif
}

/* The walker's rsx_state (the legacy vtable's, and the methods with effects
 * outside it). File statics rather than the drain's own, so a GPU capture can
 * record them with the rest of the walker (gcm_capture_state). */
static rsx_state s_state;
static int  s_inited = 0;
/* Backlog past which the drain stops honouring one-flip-per-tick and
 * catches up instead. Sized well above a frame's command list so a
 * title that keeps up never sees this path. */
#define GCM_FIFO_CATCHUP_BYTES 0x10000u
/* How long a self-JUMP park may stand with `put` somewhere else before the
 * drain gives up on it being patched and follows `put` instead.
 * GCM_PARK_GRACE_MS=<ms> sets it. A title that appends after the park, moves
 * `put` there and patches the park last needs it longer: God of War HD,
 * loading its menu, has taken more than 50 ms between the two stores, and
 * following `put` dropped the commands in between, a fence with them, so
 * the boot stopped. The RSX itself would just wait. */
#define GCM_PARK_GRACE_MS 50ull
static unsigned long long gcm_park_grace_ms(void)
{
    static long long ms = -1;
    if (ms < 0) { const char* e = getenv("GCM_PARK_GRACE_MS"); ms = e ? atoll(e) : (long long)GCM_PARK_GRACE_MS; }
    return (unsigned long long)ms;
}
/* How close `current` must get to `end` before the runtime will recycle a ring
 * on the title's behalf. One gcmReserve is 8 bytes; a page of slack keeps a
 * title that is merely near the end from being touched. */
#define GCM_RECYCLE_SLACK 0x1000u
/* How far past the ring's start the walker must have read before the runtime
 * will recycle on the title's behalf. The guest resumes writing at `begin`, so
 * this is the amount of already-consumed head room it gets. */
#define GCM_RECYCLE_MARGIN 0x20000u
static u32 gcm_ea2io(u32 ea);   /* defined with the wrap callback below */
/* Set while the title's buffer-full callback (cellGcm_fifo_recycle) is waiting
 * for the walker. Its context still reads current == end then, which is exactly
 * what the drain's own overrun recycle looks for; firing that under the
 * callback teleports get to begin and drops the tail the callback is waiting on. */
static volatile int s_fifo_recycle_waiting = 0;

/* Bytes the walker is behind the writer. Linear while put >= get. Once the
 * title's ring wraps, put sits BEHIND get and the backlog is the rest of the
 * ring plus everything from its start to put -- nearly the whole ring, not
 * nothing. Only computed when both pointers lie inside the title's own ring;
 * any other layout (segments linked by JUMPs) reports 0, as before. */
static u32 gcm_fifo_backlog(u32 put, u32 get)
{
    if (put >= get) return put - get;
    if (!s_gcm_context_ea) return 0;
    /* In segments the context holds only the current one; the ring is fixed. */
    u32 b = gcm_ea2io(s_seg_size ? s_ring_begin : vm_read32(s_gcm_context_ea + 0x0));
    u32 e = gcm_ea2io(s_seg_size ? s_ring_end : vm_read32(s_gcm_context_ea + 0x4));
    if (b == 0xFFFFFFFFu || e == 0xFFFFFFFFu || e <= b) return 0;
    if (get < b || get > e || put < b || put > e) return 0;
    return (e - get) + (put - b);
}
/* The value this walker last wrote to the guest-visible `get` register; any
 * other value found there was written by the title (see the drain). */

/* ---------------------------------------------------------------------------
 * 2D transfer engines (FIFO subchannels != 0).
 *
 * libgcm binds: sub 1/6 = NV0039 (m2mf buffer copy), sub 2 = NV3062 (context
 * surface 2D), sub 3 = NV309E (swizzled surface), sub 4 = NV308A (image from
 * CPU / inline transfer), sub 5 = NV3089 (scaled image).
 *
 * cellGcmSetFragmentProgramParameter patches a fragment program's inline
 * constants by emitting NV3062 (destination surface) + NV308A (COLOR data
 * words) through the FIFO -- it does NOT CPU-write the ucode copy. Without
 * this engine the patched constants stay zero in local memory (demosaic: all
 * its texture-size constants -> UVs scaled by 0 -> uniform output).
 * -----------------------------------------------------------------------*/
extern u32 cellGcmResolveLocated(int local, u32 offset);

static struct {
    u32 dst_dma;      /* NV3062 0x0188 SET_CONTEXT_DMA_IMAGE_DESTIN */
    u32 color_fmt;    /* NV3062 0x0300 SET_COLOR_FORMAT             */
    u32 pitch;        /* NV3062 0x0304 SET_PITCH (dst in bits 16-31) */
    u32 dst_offset;   /* NV3062 0x030C SET_OFFSET_DESTIN            */
    u32 point;        /* NV308A 0x0304 SET_POINT ((y<<16)|x)        */
    u32 size_out;     /* NV308A 0x0308 SET_SIZE_OUT                 */
} s_gcm2d;

static struct {
    u32 src_dma, dst_surf, fmt, op, clip_pt, clip_sz, out_pt, out_sz;
    u32 ds_dx, dt_dy, in_sz, in_fmt, in_off, in_uv;
} s_nv3089;

/* NV309E "swizzled surface" -- the destination object for a scaled-image blit
 * whose target is a swizzled (Morton-ordered) texture rather than a linear
 * surface. Rubber Ducky binds it to the same subchannel this file previously
 * assumed was always NV308A (image-from-CPU), so its SET_OFFSET was being read
 * as an NV308A "point" and the blit destination was never picked up at all.
 * The two are told apart by method 0x0300: NV308A has no such method. */
static struct {
    u32 fmt;        /* 0x0300: (log2h << 24) | (log2w << 16) | format */
    u32 offset;     /* 0x0304: destination offset                     */
    int active;
    int subch;      /* which subchannel NV309E is bound to. Per-subchannel:
                     * this title has NV309E on 4 and NV308A on 5, and a global
                     * flag made 5's NV308A POINT (also 0x0304) be swallowed as
                     * an NV309E offset, breaking every inline transfer. */
} s_nv309e;

/* Execute one NV3089 blit into the currently-bound NV3062 destination surface.
 * Point-sampled: ds/dx and dt/dy are 20.12 fixed point and are 0x100000 (1.0)
 * for the straight uploads this exists for; a scaled blit still lands, just
 * without filtering. */
/* Morton/Z-order offset for an NV309E swizzled surface: interleave the low
 * min(l2w,l2h) bits of x and y, then append the remaining bits of the larger
 * dimension above them. */
static u32 nv309e_swz(u32 x, u32 y, u32 l2w, u32 l2h)
{
    u32 n = l2w < l2h ? l2w : l2h, off = 0;
    for (u32 i = 0; i < n; i++)
        off |= (((x >> i) & 1u) << (2 * i)) | (((y >> i) & 1u) << (2 * i + 1));
    if (l2w > l2h)      off |= (x >> n) << (2 * n);
    else if (l2h > l2w) off |= (y >> n) << (2 * n);
    return off;
}

/* IMAGE_IN_POINT is 12.4 fixed point per axis; DS_DX / DT_DY step the source in 20 fractional bits (1.0 = 0x100000).
 * The origin in the steps' scale is therefore origin << 16: an origin of one texel (0x10) is 0x100000. */
static inline u64 nv3089_origin(u32 p) { return (u64)p << 16; }

/* The draw engine renders on the host GPU, so the scene a title copies out
 * with NV3089 is not in guest memory, and what it copies in never reaches the
 * engine's surfaces. Around the guest-memory copy below: write the source
 * rectangle back from any engine surface first, and push the written
 * rectangle into any engine surface after. 32-bit pixels only. */
static void nv3089_engine_read(u32 in_pitch, u32 out_w, u32 out_h)
{
    if (!rsx_draw_engine_enabled() || !out_w || !out_h) return;
    const u32 u0 = s_nv3089.in_uv & 0xFFFF, v0 = s_nv3089.in_uv >> 16;   /* 12.4 */
    const u32 sx0 = (u32)(nv3089_origin(u0) >> 20), sy0 = (u32)(nv3089_origin(v0) >> 20);
    const u32 sx1 = (u32)((nv3089_origin(u0) + (u64)(out_w - 1) * s_nv3089.ds_dx) >> 20);
    const u32 sy1 = (u32)((nv3089_origin(v0) + (u64)(out_h - 1) * s_nv3089.dt_dy) >> 20);
    if (sx1 < sx0 || sy1 < sy0) return;
    const u32 loc = (s_nv3089.src_dma != 0xFEED0001u) ? RSX_LOCATION_LOCAL : RSX_LOCATION_MAIN;
    rsx_draw_engine_guest_read(loc, s_nv3089.in_off + sy0 * in_pitch + sx0 * 4u, in_pitch,
                               sx1 - sx0 + 1u, sy1 - sy0 + 1u);
}

static void nv3089_engine_wrote(u32 dst_pitch, u32 x0, u32 y0, u32 x1, u32 y1)
{
    if (!rsx_draw_engine_enabled() || x1 <= x0 || y1 <= y0) return;
    const u32 loc = (s_gcm2d.dst_dma != 0xFEED0001u) ? RSX_LOCATION_LOCAL : RSX_LOCATION_MAIN;
    rsx_draw_engine_guest_wrote(loc, s_gcm2d.dst_offset + y0 * dst_pitch + x0 * 4u, dst_pitch,
                                x1 - x0, y1 - y0);
}

/* A guest-memory row copy with the same reservation bookkeeping a coherent
 * PPU store does (ppu_loader.cpp VM_WRITE_COH), once per row instead of per
 * pixel: an SPU holding a reservation on a 128-byte line the row overwrites
 * loses it and gets its lost-reservation event. The two byte swaps a
 * vm_read32/vm_write32 pair does cancel, so the bytes move verbatim. */
static void gcm_store(u32 d, const u8* src, u32 n)
{
    extern u8* vm_base;
    const u32 l0 = d & ~127u, l1 = (d + n - 1) & ~127u;
    int reserved = 0;
    for (u32 a = l0; a <= l1 && !reserved; a += 128) reserved = spu_coh_is_reserved(a);
    if (!reserved) { memmove(vm_base + d, src, n); return; }
    spu_lockline_lock();
    spu_coh_soft_enter(d, n);   /* soft lines (spu_coherency.c): no lock-free PPU store inside the copy */
    if (src >= vm_base && (uint64_t)(src - vm_base) < 0x100000000ull) spu_coh_soft_enter((u32)(src - vm_base), n);
    memmove(vm_base + d, src, n);
    for (u32 a = l0; a <= l1; a += 128)
        if (spu_coh_is_reserved(a)) spu_coh_notify_write(a);
    spu_lockline_unlock();
}

static void gcm_row_copy(u32 d, u32 s, u32 n)
{
    extern u8* vm_base;
    gcm_store(d, vm_base + s, n);
}

/* Guest memory as the 2D engines reach it, for the tiled range copies
 * (rsx_tiling.h): a write keeps gcm_store's reservation bookkeeping. */
static u8* gcm_tiled_ptr(void* user, u32 location, u32 offset, u32 len)
{
    extern u8* vm_base;
    (void)user;
    const u32 ea = cellGcmResolveLocated(location == RSX_LOCATION_LOCAL, offset);
    if (!ea || !len || (u64)ea + len > (ppu_vm_size ? ppu_vm_size : VM_TOTAL_SIZE)) return NULL;
    return vm_base + ea;
}

static void gcm_tiled_store(void* user, u8* dst, const u8* src, u32 len)
{
    extern u8* vm_base;
    (void)user;
    gcm_store((u32)(dst - vm_base), src, len);
}

static const rsx_tiled_mem s_gcm_mem = { gcm_tiled_ptr, gcm_tiled_store, NULL };

/* Whether `rows` rows of `pitch` bytes at `offset` touch a tile bound over
 * main memory (always 0 for local memory, whose tiles are transparent). */
static int gcm_rect_tiled(int local, u32 offset, u32 pitch, u32 rows)
{
    rsx_tile t;
    if (local || !rsx_tiling_active()) return 0;
    const u64 len = (u64)pitch * (rows ? rows : 1u);
    return rsx_tiling_find(RSX_LOCATION_MAIN, offset, len > 0xFFFFFFFFu ? 0xFFFFFFFFu : (u32)len, &t);
}

/* Scratch rows for the copies that go through the tiling; FIFO thread only. */
static u8* gcm_rows(u32 bytes)
{
    static u8* rows;
    static u32 cap;
    if (cap < bytes) {
        u8* n = (u8*)realloc(rows, bytes);
        if (!n) return NULL;
        rows = n;
        cap = bytes;
    }
    return rows;
}

static void nv3089_blit(void)
{
    u32 out_w = s_nv3089.out_sz & 0xFFFF, out_h = s_nv3089.out_sz >> 16;
    u32 out_x = s_nv3089.out_pt & 0xFFFF, out_y = s_nv3089.out_pt >> 16;
    u32 in_pitch = s_nv3089.in_fmt & 0xFFFF;
    u32 dst_pitch = s_gcm2d.pitch >> 16;
    if (!out_w || !out_h || !in_pitch || !dst_pitch) return;
    /* NV3089_GATE=<file>: log every blit's geometry while <file> exists, so a
     * capture covers the scene of interest instead of the first N since boot. */
    { static const char* gate = (const char*)-1; static unsigned poll; static int open_gate;
      if (gate == (const char*)-1) gate = getenv("NV3089_GATE");
      if (gate) {
          if ((poll++ & 63u) == 0) { FILE* g = fopen(gate, "rb"); open_gate = g != NULL; if (g) fclose(g); }
          if (open_gate) {
              int _sl = (s_nv3089.src_dma != 0xFEED0001u), _dl = (s_gcm2d.dst_dma != 0xFEED0001u);
              printf("[NV3089G] fmt=0x%X out=%ux%u at %u,%u in=%ux%u uv=0x%08X ds=0x%X dt=0x%X src=0x%08X/%u dst=0x%08X/%u swz=%d clip=%08X/%08X infmt=%08X op=%X sfmt=%X%c",
                     s_nv3089.fmt & 0xFF, out_w, out_h, out_x, out_y,
                     s_nv3089.in_sz & 0xFFFF, s_nv3089.in_sz >> 16, s_nv3089.in_uv,
                     s_nv3089.ds_dx, s_nv3089.dt_dy,
                     cellGcmResolveLocated(_sl, s_nv3089.in_off), in_pitch,
                     cellGcmResolveLocated(_dl, s_gcm2d.dst_offset), dst_pitch,
                     s_nv309e.active, s_nv3089.clip_pt, s_nv3089.clip_sz, s_nv3089.in_fmt, s_nv3089.op, s_gcm2d.color_fmt, 10);
          }
      } }
    /* The draw engine keeps its targets on the GPU: a blit between two of
     * them has to happen there (the guest-memory copy below still runs, for
     * whatever reads guest memory). Source rectangle from the 12.4 start and
     * the 12.20 steps. */
    /* Not with an NV309E (swizzled) destination: the engine is handed the
     * NV3062 offset, which is not where that blit writes. */
    if (rsx_draw_engine_enabled() && !s_nv309e.active) {
        const u32 sl = s_nv3089.src_dma != 0xFEED0001u ? 0u : 1u;
        const u32 dl = s_gcm2d.dst_dma  != 0xFEED0001u ? 0u : 1u;
        const u32 su = (s_nv3089.in_uv & 0xFFFF) >> 4, sv = (s_nv3089.in_uv >> 16) >> 4;
        const u32 sw = (u32)(((u64)out_w * s_nv3089.ds_dx) >> 20);
        const u32 sh = (u32)(((u64)out_h * s_nv3089.dt_dy) >> 20);
        const int on_gpu = rsx_draw_engine_blit_pitched(sl, s_nv3089.in_off, in_pitch, su, sv, sw ? sw : 1u, sh ? sh : 1u,
                                                        dl, s_gcm2d.dst_offset, dst_pitch, out_x, out_y, out_w, out_h);
        /* Done on the GPU from a GPU target: the guest-memory copy below would
         * move the source's stale bytes (only the GPU has its pixels) -- 5% of
         * the render thread in Axiom City for nothing. RSX_BLIT_CPU_TOO=1
         * keeps it. */
        static int cpu_too = -1;
        if (cpu_too < 0) { const char* e = getenv("RSX_BLIT_CPU_TOO"); cpu_too = e && *e == '1'; }
        if (on_gpu && !cpu_too) return;
    }
    /* Only the 32-bit colour formats are handled; anything else would need a
     * per-format converter and is better skipped loudly than written wrong. */
    u32 f = s_nv3089.fmt & 0xFF;
    /* NOTE: format 0x3 appears here as a downsample chain (1024x512 -> 1024x256
     * -> 512x128 -> 256x64 -> 128x32, all into one destination) that builds a
     * mip/blur pyramid, and skipping it leaves that texture empty. Treating it
     * as 4-byte A8R8G8B8 like 7/8/0xD is WRONG -- it floods the scene blue
     * (flat-blue coverage 17k -> 537k pixels), so its pixel layout differs.
     * Decode it properly before enabling; do not just add it to this list. */
    /* NV309E swizzled destination. Colour format 0x3 is A8R8G8B8 in the
     * scaled-image enum; this title uses it to build a mip/blur pyramid into a
     * swizzled texture (1024x512 -> 1024x256 -> ... all through NV309E).
     * Writing it LINEARLY into the NV3062 destination is what flooded the scene
     * blue -- wrong destination and wrong layout. */
    { u32 l2w = (s_nv309e.fmt >> 16) & 0xFF, l2h = (s_nv309e.fmt >> 24) & 0xFF;
      static int en = -1;
      /* On by default: this is the mip/blur pyramid. Without it textures have
       * no mip levels, which shows up as aliased blocky tiles and a noise patch
       * where a minified surface should be, and the shell that samples the
       * pyramid draws untextured. NV309E_BLIT=0 disables. */
      if (en < 0) { const char* e = getenv("NV309E_BLIT"); en = e ? atoi(e) : 1; }
      if (en && f == 3 && s_nv309e.active && s_nv309e.offset &&
          (1u << l2w) == out_w && (1u << l2h) == out_h) {
        int sl = (s_nv3089.src_dma != 0xFEED0001u);
        u32 src2 = cellGcmResolveLocated(sl, s_nv3089.in_off);
        u32 dst2 = cellGcmResolveLocated(1, s_nv309e.offset);
        u32 u0b = s_nv3089.in_uv & 0xFFFF, v0b = s_nv3089.in_uv >> 16;
        nv3089_engine_read(in_pitch, out_w, out_h);
        /* A source in tiled main memory is read a row at a time through the
         * tiling, up to the last texel the row samples. */
        const int stiled = gcm_rect_tiled(sl, s_nv3089.in_off, in_pitch, s_nv3089.in_sz >> 16);
        const u32 sw = (u32)((nv3089_origin(u0b) + (u64)(out_w - 1u) * s_nv3089.ds_dx) >> 20) + 1u;
        u8* trow = stiled ? gcm_rows(sw * 4u) : NULL;
        if (stiled && !trow) return;
        { static unsigned long long nb, t0; extern unsigned long long ps3_qpc_us(void);
          const unsigned long long now = ps3_qpc_us(); nb++;
          if (!t0) t0 = now;
          if (now - t0 >= 5000000ull) {
              static int logs; if (logs < 40) { logs++; fprintf(stderr, "[NV3089] %llu swizzled pyramid blits in %.1f s%c", nb, (now - t0) / 1e6, 10); }
              nb = 0; t0 = now; } }
        /* Copy words verbatim through raw pointers rather than vm_read32/
         * vm_write32: this moves ~500k pixels per blit and several blits run per
         * frame, and the two byte swaps would cancel anyway. */
        { extern u8* vm_base;
          const u8* sbase = vm_base + src2;
          u8* dbase = vm_base + dst2;
          for (u32 y = 0; y < out_h; y++) {
              u64 sv = nv3089_origin(v0b) + (u64)y * s_nv3089.dt_dy;
              const u8* srow = sbase + (u32)(sv >> 20) * in_pitch;
              if (stiled) {
                  rsx_tiled_read(&s_gcm_mem, RSX_LOCATION_MAIN, s_nv3089.in_off + (u32)(sv >> 20) * in_pitch,
                                 trow, sw * 4u);
                  srow = trow;
              }
              for (u32 x = 0; x < out_w; x++) {
                  u64 su = nv3089_origin(u0b) + (u64)x * s_nv3089.ds_dx;
                  memcpy(dbase + (u64)nv309e_swz(x, y, l2w, l2h) * 4,
                         srow + (u32)(su >> 20) * 4, 4);
              }
          } }
        { static int _n = 0; static int cap = -1;
          if (cap < 0) { const char* e = getenv("NV3089_DBG"); cap = e ? atoi(e) : 0; }
          if (cap && _n < cap) { _n++;
            printf("[NV3089] swizzled %ux%u fmt=0x%X src=0x%08X -> NV309E dst=0x%08X%c",
                   out_w, out_h, f, src2, dst2, 10); } }
        return;
      } }
    /* 0x3 is A8R8G8B8 in the scaled-image format enum. This title uses it for
     * two different things: the swizzled mip/blur pyramid handled above, and
     * (with a LINEAR NV3062 destination) copies of the rendered scene surface
     * into the textures its water and effects sample -- e.g.
     * src=0xCE340000 (the scene) -> dst=0xC3746200, which is the single most
     * sampled blended texture in the frame. Skipping those left every one of
     * those textures empty. Same 4-byte pixel layout as the formats already
     * handled. */
    if (f != 3 /* A8R8G8B8 (scale-format enum) */ &&
        f != 7 /* A8R8G8B8 */ && f != 8 /* X8R8G8B8 */ && f != 0xD /* A8B8G8R8 */) {
        /* Log the GEOMETRY of a skipped blit, not just the format: a full-screen
         * copy from the scene surface to a registered display buffer is the
         * composite this title needs, and is worth telling apart from some
         * incidental small transfer. */
        { int _sl = (s_nv3089.src_dma != 0xFEED0001u);
          int _dl = (s_gcm2d.dst_dma  != 0xFEED0001u);
          printf("[NV3089] SKIPPED fmt=0x%X  %ux%u  src=0x%08X(pitch %u,%s) -> dst=0x%08X(pitch %u,%s) at %u,%u%c",
                 f, out_w, out_h,
                 cellGcmResolveLocated(_sl, s_nv3089.in_off), in_pitch, _sl?"LOCAL":"MAIN",
                 cellGcmResolveLocated(_dl, s_gcm2d.dst_offset), dst_pitch, _dl?"LOCAL":"MAIN",
                 out_x, out_y, 10); }
        static int _w = 0;
        if (PS3_LOG_FIRST(_w, 4)) printf("[NV3089] unsupported colour format 0x%X, blit skipped\n", f);
        return;
    }
    int src_local = (s_nv3089.src_dma != 0xFEED0001u);
    int dst_local = (s_gcm2d.dst_dma  != 0xFEED0001u);
    u32 src = cellGcmResolveLocated(src_local, s_nv3089.in_off);
    u32 dst = cellGcmResolveLocated(dst_local, s_gcm2d.dst_offset);
    u32 u0 = s_nv3089.in_uv & 0xFFFF, v0 = s_nv3089.in_uv >> 16;   /* 12.4 start */
    /* Clip to SET_CLIP_POINT/SIZE (destination coordinates). A title tiling a
     * resolve in 512x512 blocks relies on it to stop at the surface edge:
     * Tornado Outbreak's bottom band is 512 rows tall with 208 left in the
     * display buffer, and writing all 512 ran on into the VRAM after it --
     * where its full-screen quad's vertices were staged, so the quad drew with
     * all-zero positions. A zero clip size means unclipped. */
    u32 cx0 = s_nv3089.clip_pt & 0xFFFF, cy0 = s_nv3089.clip_pt >> 16;
    u32 cx1 = (s_nv3089.clip_sz & 0xFFFF) ? cx0 + (s_nv3089.clip_sz & 0xFFFF) : 0xFFFFFFFFu;
    u32 cy1 = (s_nv3089.clip_sz >> 16)    ? cy0 + (s_nv3089.clip_sz >> 16)    : 0xFFFFFFFFu;
    /* Bytes per pixel from the SDK enums (CELL_GCM_TRANSFER_SCALE_FORMAT_*:
     * 7 = R5G6B5, 8 = Y8 -- not 32-bit as they were once labelled). When the
     * destination surface format agrees it is a plain copy of that width; a
     * real format conversion keeps the old 4-byte copy rather than guess. */
    u32 sbpp = (f == 7) ? 2u : (f == 8) ? 1u : 4u;
    u32 dbpp = (s_gcm2d.color_fmt == 4u /* R5G6B5 */) ? 2u
             : (s_gcm2d.color_fmt == 1u /* Y8 */)     ? 1u : 4u;
    u32 bpp = (sbpp == dbpp) ? sbpp : 4u;
    /* NV3089_DUMP=<hex ea>,<dir>: a blit whose destination covers <ea> --
     * its source bytes before the copy and its destination bytes after, as
     * <dir>/blitN_src_<src>.bin / blitN_dst_<dst>.bin (debug); FFFFFFFF = every
     * linear copy. */
    static u32 dump_ea = 1; static char dump_dir[260]; static int dump_n;
    if (dump_ea == 1) { const char* e = getenv("NV3089_DUMP"); dump_ea = 0;
        if (e) { const char* c = strchr(e, ','); dump_ea = (u32)strtoul(e, NULL, 16);
                 if (c) snprintf(dump_dir, sizeof dump_dir, "%s", c + 1); else dump_ea = 0; } }
    const u32 dump_span = dst_pitch * out_h;
    const int dumping = dump_ea && dump_n < 4000 && (dump_ea == 0xFFFFFFFFu || (dst <= dump_ea && dump_ea < dst + dump_span)) &&
                        in_pitch == dst_pitch && out_w * bpp <= dst_pitch;
    { static int ver = -1; if (ver < 0) ver = getenv("APH_LFQ_VERIFY") ? 1 : 0;
      if (ver && in_pitch == dst_pitch && out_w * bpp == in_pitch) {
          extern void edgezlib_check_range(u32 ea, u32 len);
          edgezlib_check_range(src, in_pitch * out_h); } }
    if (dumping) { extern u8* vm_base; char fn[400];
        snprintf(fn, sizeof fn, "%s/blit%d_src_%08X.bin", dump_dir, dump_n, src);
        FILE* df = fopen(fn, "wb"); if (df) { fwrite(vm_base + src, 1, dump_span, df); fclose(df); }
        fprintf(stderr, "[NV3089] dump %d: %ux%u src 0x%08X -> dst 0x%08X pitch %u%c", dump_n, out_w, out_h, src, dst, dst_pitch, 10); }
    /* 1:1 horizontally (the scene copies and resolves this title issues):
     * each row is one contiguous run, copied whole. */
    extern int vm_plain_copy(u32 dst, u32 src, u32 n);
    const int unit_x = s_nv3089.ds_dx == (1u << 20);
    u32 rx0 = out_x > cx0 ? out_x : cx0;
    u32 rx1 = out_x + out_w;
    if (rx1 > cx1) rx1 = cx1;
    if (bpp == 4) nv3089_engine_read(in_pitch, out_w, out_h);
    /* NV3089_ROWCOPY (default 1): an unscaled blit copies a row at a time.
     * The per-pixel loop pays a vm_read32 and a vm_write32 per pixel -- the
     * bounds and null-store checks, the store hooks, a reservation lookup and
     * two byte swaps that cancel -- and a title that copies 1280x720 surfaces
     * to main memory every frame (inFAMOUS 2 does, for its SPU lighting)
     * spent a quarter of the FIFO thread there. NV3089_ROWCOPY=0 keeps the
     * per-pixel copy, which is what the PPU store watches see. */
    static int rowcopy = -1;
    if (rowcopy < 0) { const char* e = getenv("NV3089_ROWCOPY"); rowcopy = e ? atoi(e) : 1; }
    /* A side in tiled main memory goes through the tiling (rsx_tiling.h).
     * A retail title downsamples its scene and depth into a tiled main-memory
     * region for an SPU depth-of-field job while aiming. */
    const u32 in_w = s_nv3089.in_sz & 0xFFFF;
    if (in_w && (gcm_rect_tiled(src_local, s_nv3089.in_off, in_pitch, s_nv3089.in_sz >> 16) ||
                 gcm_rect_tiled(dst_local, s_gcm2d.dst_offset, dst_pitch, out_y + out_h))) {
        /* Row at a time: the source row read as the RSX sees it, the
         * destination row built linearly and written the same way. */
        u8* srow = gcm_rows((in_w + out_w) * bpp);
        if (!srow) return;
        u8* drow = srow + in_w * bpp;
        const u32 sloc = src_local ? RSX_LOCATION_LOCAL : RSX_LOCATION_MAIN;
        const u32 dloc = dst_local ? RSX_LOCATION_LOCAL : RSX_LOCATION_MAIN;
        u32 xa = 0, xb = out_w;
        if (out_x < cx0) xa = cx0 - out_x;
        if ((u64)out_x + xb > cx1) xb = cx1 > out_x ? cx1 - out_x : 0;
        for (u32 y = 0; y < out_h && xa < xb; y++) {
            const u32 dy = out_y + y;
            if (dy < cy0 || dy >= cy1) continue;
            const u32 sy = (u32)((nv3089_origin(v0) + (u64)y * s_nv3089.dt_dy) >> 20);
            rsx_tiled_read(&s_gcm_mem, sloc, s_nv3089.in_off + sy * in_pitch, srow, in_w * bpp);
            for (u32 x = xa; x < xb; x++) {
                u32 sx = (u32)((nv3089_origin(u0) + (u64)x * s_nv3089.ds_dx) >> 20);
                if (sx >= in_w) sx = in_w - 1u;
                memcpy(drow + x * bpp, srow + sx * bpp, bpp);
            }
            rsx_tiled_write(&s_gcm_mem, dloc, s_gcm2d.dst_offset + dy * dst_pitch + (out_x + xa) * bpp,
                            drow + xa * bpp, (xb - xa) * bpp);
        }
    } else
    if (rowcopy && s_nv3089.ds_dx == 0x100000u && s_nv3089.dt_dy == 0x100000u) {
        /* the source start in whole texels: IMAGE_IN_POINT is 12.4 */
        const u32 sx0 = (u32)(nv3089_origin(u0) >> 20), sy0 = (u32)(nv3089_origin(v0) >> 20);
        u32 xa = 0, xb = out_w;                       /* destination x range inside the clip */
        if (out_x < cx0) xa = cx0 - out_x;
        if ((u64)out_x + xb > cx1) xb = cx1 > out_x ? cx1 - out_x : 0;
        if (xa < xb) {
            const u32 n = (xb - xa) * bpp;
            for (u32 y = 0; y < out_h; y++) {
                const u32 dy = out_y + y;
                if (dy < cy0 || dy >= cy1) continue;
                const u64 sa = (u64)src + (u64)(sy0 + y) * in_pitch + (u64)(sx0 + xa) * bpp;
                const u64 da = (u64)dst + (u64)dy * dst_pitch + (u64)(out_x + xa) * bpp;
                if (sa + n > 0x100000000ull || da + n > 0x100000000ull) continue;
                gcm_row_copy((u32)da, (u32)sa, n);
            }
        }
    } else
    for (u32 y = 0; y < out_h; y++) {
        u32 dy = out_y + y;
        if (dy < cy0 || dy >= cy1) continue;
        u64 sv = nv3089_origin(v0) + (u64)y * s_nv3089.dt_dy;
        u32 sy = (u32)(sv >> 20);
        if (unit_x && rx1 > rx0) {
            const u32 x = rx0 - out_x;
            const u32 sx = (u32)((((u64)u0 << 8) + (u64)x * s_nv3089.ds_dx) >> 20);
            if (vm_plain_copy(dst + dy * dst_pitch + rx0 * bpp, src + sy * in_pitch + sx * bpp,
                              (rx1 - rx0) * bpp))
                continue;
        } else if (rx1 <= rx0) continue;
        else {
            /* Any other horizontal step (the half-size copies): resolve the
             * row's two spans once and step the source in host memory, the
             * same bytes vm_read/vm_write would move. */
            extern u8* vm_plain_span(u32 ea, u32 n, int write);
            const u32 x0 = rx0 - out_x, x1 = rx1 - 1 - out_x;
            const u32 sx0 = (u32)((((u64)u0 << 8) + (u64)x0 * s_nv3089.ds_dx) >> 20);
            const u32 sx1 = (u32)((((u64)u0 << 8) + (u64)x1 * s_nv3089.ds_dx) >> 20);
            u8* dp = vm_plain_span(dst + dy * dst_pitch + rx0 * bpp, (rx1 - rx0) * bpp, 1);
            const u8* sp = sx1 >= sx0
                ? vm_plain_span(src + sy * in_pitch + sx0 * bpp, (sx1 - sx0 + 1) * bpp, 0) : NULL;
            if (dp && sp) {
                /* Constant-size copies: a run-time size was a library call per pixel. */
                const u64 su0 = ((u64)u0 << 8) + (u64)x0 * s_nv3089.ds_dx, step = s_nv3089.ds_dx;
                const u32 n = x1 - x0 + 1;
                if (bpp == 4)
                    for (u32 i = 0; i < n; i++) {
                        u32 px; memcpy(&px, sp + (((u32)((su0 + i * step) >> 20)) - sx0) * 4u, 4);
                        memcpy(dp + i * 4u, &px, 4);
                    }
                else if (bpp == 2)
                    for (u32 i = 0; i < n; i++) {
                        u16 px; memcpy(&px, sp + (((u32)((su0 + i * step) >> 20)) - sx0) * 2u, 2);
                        memcpy(dp + i * 2u, &px, 2);
                    }
                else
                    for (u32 i = 0; i < n; i++)
                        dp[i] = sp[((u32)((su0 + i * step) >> 20)) - sx0];
                continue;
            }
        }
        for (u32 x = 0; x < out_w; x++) {
            u32 dx = out_x + x;
            if (dx < cx0 || dx >= cx1) continue;
            u64 su = nv3089_origin(u0) + (u64)x * s_nv3089.ds_dx;
            u32 sx = (u32)(su >> 20);
            u32 s = src + sy * in_pitch + sx * bpp;
            u32 d = dst + dy * dst_pitch + dx * bpp;
            if (bpp == 4)      vm_write32(d, vm_read32(s));
            else if (bpp == 2) vm_write16(d, vm_read16(s));
            else               vm_write8(d, vm_read8(s));
        }
    }
    if (bpp == 4) {
        const u32 x0 = out_x > cx0 ? out_x : cx0, y0 = out_y > cy0 ? out_y : cy0;
        const u32 x1 = (out_x + out_w < cx1) ? out_x + out_w : cx1;
        const u32 y1 = (out_y + out_h < cy1) ? out_y + out_h : cy1;
        nv3089_engine_wrote(dst_pitch, x0, y0, x1, y1);
    }
    if (dumping) { extern u8* vm_base; char fn[400];
        snprintf(fn, sizeof fn, "%s/blit%d_dst_%08X.bin", dump_dir, dump_n, dst);
        FILE* df = fopen(fn, "wb"); if (df) { fwrite(vm_base + dst, 1, dump_span, df); fclose(df); }
        dump_n++; }
    { static int _n = 0; static int cap = -1;
      if (cap < 0) { const char* e = getenv("NV3089_DBG"); cap = e ? atoi(e) : 0; }
      if (cap && _n < cap) { _n++;
        printf("[NV3089] %ux%u fmt=0x%X src=0x%08X(pitch %u) -> dst=0x%08X(pitch %u) at %u,%u\n",
               out_w, out_h, f, src, in_pitch, dst, dst_pitch, out_x, out_y); } }
}

/* ---------------------------------------------------------------------------
 * NV0039: memory-to-memory copy (libgcm's cellGcmSetTransferData and friends),
 * on subchannel 1 as libgcm binds it.
 *
 * 0x0184/0x0188 source/destination DMA (0xFEED0000 RSX local, 0xFEED0001
 * main), 0x030C/0x0310 offsets, 0x0314/0x0318 pitches (signed), 0x031C line
 * length in bytes, 0x0320 line count, 0x0324 format (1-byte in/out units),
 * 0x0328 BUFFER_NOTIFY -- the trigger.
 *
 * Subchannel 1 used to be treated as the 3D object (Twisted Metal binds NV4097
 * there), so A Crack in Time's transfers never ran and their registers landed
 * on the 3D state as blend/colour-mask/stencil writes. It moves megabytes
 * between local and main memory this way at boot and level load (and when a
 * story beat streams new assets); whatever read the destination -- textures
 * in main memory -- decoded stale bytes: striped "neon" textures that stayed.
 * The object bound by SET_OBJECT decides; with none seen, these methods go
 * here. GCM_SUBCH1_3D=1 keeps the old routing.
 * -------------------------------------------------------------------------*/
static struct { u32 dma_in, dma_out, off_in, off_out; s32 pitch_in, pitch_out; u32 len, count, fmt; } s_nv0039;
static u32 s_subch1_obj;          /* SET_OBJECT handle on subchannel 1, 0 = none seen */

static int gcm_nv0039_claims(u32 method)
{
    static int force3d = -1;
    if (force3d < 0) { const char* e = getenv("GCM_SUBCH1_3D"); force3d = e && *e == '1'; }
    if (force3d) return 0;
    if (s_subch1_obj == 0x31337000u) return 0;          /* the 3D object (CELL_GCM_CONTEXT_3D) */
    return method == 0x0180u || method == 0x0184u || method == 0x0188u ||
           (method >= 0x030Cu && method <= 0x0328u);
}

/* The parked-VRAM watch's ranges as guest EAs (rsx_draw_engine_park_note
 * has the rest): SPU PUTs into them are logged while a park is watched.
 * Written by the RSX thread, read by SPU threads -- a stale read costs one
 * log line at most. */
static volatile u32 s_park_src_ea, s_park_dst_ea, s_park_ea_bytes, s_park_ea_id;
static void gcm_park_ea_note(u32 src, u32 dst, u32 bytes)
{
    const u32 id = rsx_draw_engine_park_id();
    if (!id) return;
    if (id == s_park_ea_id && src == s_park_src_ea + s_park_ea_bytes && dst == s_park_dst_ea + s_park_ea_bytes) {
        s_park_ea_bytes += bytes; return;
    }
    if (id == s_park_ea_id) return;               /* a small copy inside the watch */
    s_park_src_ea = src; s_park_dst_ea = dst; s_park_ea_bytes = bytes; s_park_ea_id = id;
}
static void gcm_park_spu_put(u32 ea, u32 size)
{
    const u32 id = s_park_ea_id, n = s_park_ea_bytes;
    if (!id || !n || rsx_draw_engine_park_id() != id) return;
    const int src = (u64)ea < (u64)s_park_src_ea + n && (u64)ea + size > s_park_src_ea;
    const int dst = (u64)ea < (u64)s_park_dst_ea + n && (u64)ea + size > s_park_dst_ea;
    if (!src && !dst) return;
    static u32 logs, logs_id;
    if (logs_id != id) { logs_id = id; logs = 0; }
    if (logs++ < 32)
        fprintf(stderr, "[park] SPU PUT 0x%08X, %u bytes, into the parked %s%c", ea, size, src ? "source" : "copy", 10);
}

/* Park watch: methods on subchannels 1-7 while a park is watched -- the
 * first time each (subchannel, method) shows up, and every SET_OBJECT. */
static void gcm_park_subch_method(u32 subch, u32 m, u32 data)
{
    const u32 id = rsx_draw_engine_park_id();
    if (!id) return;
    static u32 seen_id, n_seen, lines, seen[128];
    if (seen_id != id) { seen_id = id; n_seen = 0; lines = 0; }
    const u32 key = (subch << 16) | m;
    if (m) {
        for (u32 i = 0; i < n_seen; i++) if (seen[i] == key) return;
        if (n_seen < 128u) seen[n_seen++] = key;
    }
    if (lines++ < 96)
        fprintf(stderr, "[park] subchannel %u method 0x%04X = 0x%08X%s%c", subch, m, data, m ? "" : " (SET_OBJECT)", 10);
}

static void gcm_nv0039_copy(void)
{
    const int src_local = s_nv0039.dma_in != 0xFEED0001u, dst_local = s_nv0039.dma_out != 0xFEED0001u;
    const u32 src = cellGcmResolveLocated(src_local, s_nv0039.off_in);
    const u32 dst = cellGcmResolveLocated(dst_local, s_nv0039.off_out);
    const u32 len = s_nv0039.len, n = s_nv0039.count;
    const u32 in_fmt = s_nv0039.fmt & 0xFFu, out_fmt = (s_nv0039.fmt >> 8) & 0xFFu;
    static unsigned long long copies, bytes;
    if (!src || !dst || !len || !n || len > (64u << 20) || n > 65536u ||
        (u64)len * n > (256ull << 20)) {
        static int bad; if (bad < 8) { bad++;
            fprintf(stderr, "[NV0039] copy skipped: src 0x%08X dst 0x%08X len %u x %u%c", src, dst, len, n, 10); }
        return;
    }
    if (in_fmt > 1u || out_fmt > 1u) {
        static int odd; if (odd < 8) { odd++;
            fprintf(stderr, "[NV0039] format 0x%X (unit sizes %u/%u) copied as bytes%c", s_nv0039.fmt, in_fmt, out_fmt, 10); }
    }
    /* Pixels only the GPU has (a render target in the source range) go to
     * guest memory first. */
    if (rsx_draw_engine_enabled()) {
        const s64 span = (s64)s_nv0039.pitch_in * (s64)(n - 1u) + (s64)len;
        if (s_nv0039.pitch_in >= 0 && span > 0 && span < (256ll << 20)) {
            rsx_draw_engine_park_note(src_local ? 0u : 1u, s_nv0039.off_in, dst_local ? 0u : 1u, s_nv0039.off_out, (u32)span);
            gcm_park_ea_note(src, dst, (u32)span);
            rsx_draw_engine_sync_range(src_local ? 0u : 1u, s_nv0039.off_in, (u32)span);
        }
    }
    extern u8* vm_base;
    for (u32 i = 0; i < n; i++) {
        const s64 so = (s64)src + (s64)s_nv0039.pitch_in * i, d = (s64)dst + (s64)s_nv0039.pitch_out * i;
        if (so < 0 || d < 0 || so + len > 0x100000000ll || d + len > 0x100000000ll) break;
        memmove(vm_base + d, vm_base + so, len);
    }
    copies++; bytes += (u64)len * n;
    if (copies <= 16 || (copies & (copies - 1)) == 0)
        fprintf(stderr, "[NV0039] %s 0x%08X -> %s 0x%08X, %u x %u bytes (pitch %d/%d); %llu copies, %.1f MB so far%c",
                src_local ? "local" : "main", src, dst_local ? "local" : "main", dst, len, n,
                s_nv0039.pitch_in, s_nv0039.pitch_out, copies, bytes / 1048576.0, 10);
}

static void gcm_nv0039_method(u32 method, u32 data)
{
    switch (method) {
    case 0x0184: s_nv0039.dma_in = data; break;
    case 0x0188: s_nv0039.dma_out = data; break;
    case 0x030C: s_nv0039.off_in = data; break;
    case 0x0310: s_nv0039.off_out = data; break;
    case 0x0314: s_nv0039.pitch_in = (s32)data; break;
    case 0x0318: s_nv0039.pitch_out = (s32)data; break;
    case 0x031C: s_nv0039.len = data; break;
    case 0x0320: s_nv0039.count = data; break;
    case 0x0324: s_nv0039.fmt = data; break;
    case 0x0328: gcm_nv0039_copy(); break;
    default: break;
    }
}

static void gcm_2d_method(u32 subch, u32 method, u32 data)
{
    /* GCM2D_TRACE=1: histogram of (subchannel, method) actually seen. The
     * subchannel a title binds each 2D object to is libgcm-version-specific and
     * SET_OBJECT binds are not tracked, so state landing on an unexpected
     * subchannel is silently dropped -- which looks like a blit using stale
     * destination state rather than like missing state. */
    { static int tr = -1;
      if (tr < 0) { const char* e = getenv("GCM2D_TRACE"); tr = e ? atoi(e) : 0; }
      if (tr) {
          static u8 seen[8][1024]; static u64 n = 0;
          u32 mi = (method >> 2) & 1023;
          if (subch < 8 && !seen[subch][mi]) {
              seen[subch][mi] = 1;
              printf("[GCM2D-TRACE] subch=%u method=0x%04X (first, data=0x%08X)%c",
                     subch, method, data, 10);
          }
          if (++n == 400000ull) {
              printf("[GCM2D-TRACE] --- subchannels used: ");
              for (u32 sc = 0; sc < 8; sc++) {
                  u32 c = 0; for (u32 m = 0; m < 1024; m++) c += seen[sc][m];
                  if (c) printf("%u(%u methods) ", sc, c);
              }
              printf("---%c", 10);
          }
      } }
    /* Subchannel bindings are libgcm-version-specific (SET_OBJECT binds are
     * not tracked): demosaic's SDK emits dest-surface on sub 3 and image-from-
     * CPU on sub 5 (cellGcmSetInlineTransfer: 0x4630C / 0xCA304 / 0xA400
     * headers); other versions use the classic 2 / 4. Accept both. */
    if (subch == 2 || subch == 3) {         /* NV3062 context surface 2D */
        switch (method) {
        case 0x0184: case 0x0188: s_gcm2d.dst_dma = data; return;
        case 0x0300: s_gcm2d.color_fmt  = data; return;
        case 0x0304: s_gcm2d.pitch      = data; return;
        case 0x030C: s_gcm2d.dst_offset = data; return;
        }
        return;
    }
    if (subch == 4 || subch == 5) {         /* NV308A image-from-CPU, or NV309E */
        /* NV309E swizzled-surface state. SET_FORMAT (0x0300) does not exist on
         * NV308A, so seeing it identifies the object bound here. */
        if (method == 0x0300) { s_nv309e.fmt = data; s_nv309e.active = 1;
                                s_nv309e.subch = (int)subch;
            { static int _n = 0; if (PS3_LOG_FIRST(_n, 4))
                printf("[NV309E] format=0x%08X (log2 %ux%u fmt=0x%X)%c", data,
                       1u << ((data >> 16) & 0xFF), 1u << ((data >> 24) & 0xFF),
                       data & 0xFFFF, 10); }
            return; }
        if (method == 0x0304 && s_nv309e.active && s_nv309e.subch == (int)subch) {
            s_nv309e.offset = data; return; }
        switch (method) {
        case 0x0304: s_gcm2d.point    = data; return;
        case 0x0308: s_gcm2d.size_out = data; return;
        case 0x030C: return;                /* SIZE_IN */
        }
        if (method >= 0x0400 && method <= 0x07FC) {
            /* COLOR data word: write into the destination surface. Inline
             * transfers use format Y32 (4 bytes/px, one row per point.y).
             * DMA 0xFEED0000 = local memory, 0xFEED0001 = main memory. */
            u32 idx = (method - 0x0400) >> 2;
            u32 px  = (s_gcm2d.point & 0xFFFF) + idx;
            u32 py  = s_gcm2d.point >> 16;
            u32 dst_pitch = s_gcm2d.pitch >> 16;
            int local = (s_gcm2d.dst_dma != 0xFEED0001u);
            u32 base = cellGcmResolveLocated(local, s_gcm2d.dst_offset);
            { static int _it = 0;
              if (PS3_LOG_FIRST(_it, 6))
                  printf("[GCM2D] inline write dst=0x%08X (off=0x%X dma=0x%X pt=%u,%u pitch=%u) = 0x%08X\n",
                         base + py * dst_pitch + px * 4, s_gcm2d.dst_offset,
                         s_gcm2d.dst_dma, px, py, dst_pitch, data); }
            const u32 at = s_gcm2d.dst_offset + py * dst_pitch + px * 4;
            if (gcm_rect_tiled(local, at, 4, 1)) {
                const u8 word[4] = { (u8)(data >> 24), (u8)(data >> 16), (u8)(data >> 8), (u8)data };
                rsx_tiled_write(&s_gcm_mem, RSX_LOCATION_MAIN, at, word, 4);
                return;
            }
            vm_write32(base + py * dst_pitch + px * 4, data);
            return;
        }
        return;
    }
    /* NV3089 "scaled image from memory" -- the blit PSGL uses to move a texture
     * it has assembled elsewhere into the VRAM the sampler reads. Without it a
     * title's textures stay whatever the destination was before (zero), so
     * geometry renders flat no matter how correct the sampler is.
     *
     * Registers: 0x0184 source DMA, 0x0198 destination surface (the NV3062
     * state above), 0x0300 colour format, 0x0304 operation, 0x0308/0x030C clip
     * point/size, 0x0310/0x0314 out point/size, 0x0318/0x031C ds/dx dt/dy in
     * 20.12 fixed point, 0x0400 in size, 0x0404 (origin<<16)|pitch, 0x0408 in
     * offset, 0x040C in u/v start -- which is also the trigger. */
    if (subch == 6 || subch == 7) {
        switch (method) {
        case 0x0184: s_nv3089.src_dma   = data; return;
        case 0x0198: s_nv3089.dst_surf  = data; return;
        case 0x0300: s_nv3089.fmt       = data; return;
        case 0x0304: s_nv3089.op        = data; return;
        case 0x0308: s_nv3089.clip_pt   = data; return;
        case 0x030C: s_nv3089.clip_sz   = data; return;
        case 0x0310: s_nv3089.out_pt    = data; return;
        case 0x0314: s_nv3089.out_sz    = data; return;
        case 0x0318: s_nv3089.ds_dx     = data; return;
        case 0x031C: s_nv3089.dt_dy     = data; return;
        case 0x0400: s_nv3089.in_sz     = data; return;
        case 0x0404: s_nv3089.in_fmt    = data; return;
        case 0x0408: s_nv3089.in_off    = data; return;
        case 0x040C: s_nv3089.in_uv     = data; nv3089_blit(); return;
        }
        return;
    }
    /* NV0039 / NV309E: not implemented yet -- log first sightings. */
    /* GCM2D_DBG=<N> raises the cap and adds the data word: the fixed 8 showed
     * only that SOMETHING was unhandled, not enough to implement it. */
    static int warned = 0, wcap = -1;
    if (wcap < 0) { const char* e = getenv("GCM2D_DBG"); wcap = e ? atoi(e) : 8; }
    if (warned < wcap) { warned++;
        printf("[GCM2D-UNH] subch %u method 0x%04X data=0x%08X\n", subch, method, data); }
}

/* Present gate for the ticker: a flip is ready once the drain has consumed
 * everything up to put. The guest blocks in its own WaitFlip right after
 * flipping, so the FIFO holds EXACTLY the completed frame -- no guest-side
 * blocking needed (the old spin serialized two vsync-class waits per frame
 * and halved the frame rate). Call AFTER draining. */
int cellGcm_take_flip_pending_synced(void)
{
    if (!s_flip_pending) return 0;
    u32 put = vm_read32(GCM_CONTROL_GUEST_ADDR + 0);
    u32 get = vm_read32(GCM_CONTROL_GUEST_ADDR + 4);
    if (get != put) return 0;   /* frame not fully drained yet */
    s_flip_pending = 0;
    return 1;
}

/* ---- fence (SET_REFERENCE) observability ---------------------------------
 * cellGcmFinish waits for ctrl->ref with EQUALITY. On hardware every fence
 * value persists in the register for the RSX-time until the next fence
 * (~a frame), so an equality poll cannot miss it. Our drain consumes a whole
 * backlog in microseconds; publishing only the final value made intermediate
 * fences invisible -- LBP's boot deadlocked with a thread spinning on a fence
 * the counter had already passed (waiting 0x13 while ref climbed 0x51->0x1F4).
 * Queue every fence as it is drained and publish ONE per tick: the GPU work
 * is never throttled (draw/recycle proceed at full speed), only the ref
 * register advances at most one fence per tick, so every value is observable
 * for >= 16 ms, like hardware. (Throttling the DRAIN at fence boundaries
 * instead starved wrap recycles and wedged the backend -- don't.) */
#define GCM_REF_QLEN 4096
static u32 s_ref_q[GCM_REF_QLEN];
static volatile u32 s_ref_qhead = 0, s_ref_qtail = 0;   /* single producer+consumer: the ticker */

/* A JUMP/CALL whose target has no IO mapping must not be taken. Taking one
 * teleports the walker into unmapped space, where it can never reach `put`
 * again: the FIFO silently stops being processed, no fences are published, and
 * a title spinning on ctrl->ref waits forever with no indication why. Tokyo
 * Jungle did exactly this -- get left the 1 MB ring for IO 0x00F00000, which it
 * never mapped, while put sat at 0x604. Stop at the bad word and say so. */
/* The last control-flow words the drain took (J = JUMP, C = CALL, R = RET),
 * kept in memory and printed only when a branch goes bad. Printing each one as
 * it happens is not usable: the front end alone takes ~100k a minute, and the
 * unbuffered log then slows the title enough to change what it does. */
#define GCM_CF_N 128
static struct { char kind; u32 from, to, put; } s_cf[GCM_CF_N];
static u32 s_cf_i = 0;
static void gcm_cf_push(char kind, u32 from, u32 to, u32 put)
{
    u32 k = s_cf_i++ % GCM_CF_N;
    s_cf[k].kind = kind; s_cf[k].from = from; s_cf[k].to = to; s_cf[k].put = put;
}
static void gcm_cf_dump(void)
{
    static int d = 0;
    if (d >= 3) return;
    d++;
    u32 n = s_cf_i < GCM_CF_N ? s_cf_i : GCM_CF_N;
    for (u32 t = 0; t < n; t++) {
        u32 k = (s_cf_i - n + t) % GCM_CF_N;
        if (s_cf[k].kind == 'P')          /* put moved: old -> new, walker position */
            fprintf(stderr, "[FIFOCF] P put %08X -> %08X (get=%08X)\n",
                    s_cf[k].from, s_cf[k].to, s_cf[k].put);
        else
            fprintf(stderr, "[FIFOCF] %c %08X -> %08X (put=%08X)\n",
                    s_cf[k].kind, s_cf[k].from, s_cf[k].to, s_cf[k].put);
    }
}

/* Where the block `put` sits in starts: the target of the most recent JUMP the
 * walker took that lands at or a little before `put`, or 0xFFFFFFFF. A title
 * that links its frame blocks with JUMPs enters each one at its header, and
 * `put` stops a few words into it. */
#define GCM_RESYNC_BLOCK_BYTES 0x10000u     /* how far before put a block may start */
#define GCM_RESYNC_NEAR_BYTES  0x100000u    /* a resync from further below than this is not in the ring */
/* Rust: perihelion-runtime rsx::fifo_edge, from RACiT 7cb88e1 (MIT). The JUMP targets are
 * kept apart from the ring above: one frame's CALL/RETURN pairs fill its 128 entries many
 * times over in a draw-heavy level (Krell Canyon), and the lookup then found no block. */
extern void rsx_fifo_jump_taken(u32 to);
extern u32  rsx_fifo_block_start_for(u32 put);
extern void rsx_fifo_edge_put(u32 put);
extern void rsx_fifo_edge_caught_up(u32 put, int mapped, u32 word);
extern int  rsx_fifo_edge_pass(u32 get);
extern int  rsx_fifo_edge_check(u32 off, u32 w, u32 tgt, u32 put, const u8* word, const u8* get, u32 published,
                                int (*mapped)(u32 io), u32* out);
static u32 gcm_cf_block_start_for(u32 put) { return rsx_fifo_block_start_for(put); }
static int gcm_io_mapped(u32 io) { return gcm_io2ea(io) != 0; }
extern u8* vm_plain_span(u32 ea, u32 n, int write);

static void gcm_fifo_bad_branch(const char* kind, u32 target, u32 word)
{
    static int n = 0;
    if (n < 8) {
        n++;
        fprintf(stderr, "[cellGcmSys] FIFO %s to unmapped IO 0x%08X (word 0x%08X) "
                "-- not taken, drain stops here\n", kind, target, word);
    }
    gcm_cf_dump();
}

/* A bad branch nearly always means the walker mis-counted a method batch a few
 * dwords back and is now reading vertex data -- a float 1.0f is 0x3F800000,
 * which decodes as JUMP 0x1F800000. Dump the run-up: the command that consumed
 * the wrong count is in here. */
/* Last words the walker actually consumed, so a bad branch can show the decode
 * chain that led there rather than raw memory around it. */
#define GCM_TRACE_N 64
/* s_tr_off, s_tr_w, s_tr_i: in ph_gcm_walker (the macros at the top of the file). */

/* A branch we cannot take leaves the walker pointing at whatever it
 * mis-decoded, and it never recovers -- get freezes for the rest of the
 * run and nothing renders. Resynchronise to `put` instead, the same trade
 * the unmapped-get path already makes: the commands between here and put
 * are lost, but the next frame is written from a clean boundary and the
 * FIFO lives. */
static void gcm_ref_push_at(u32 v, u32 getoff);

/* ---- SPU-built pushbuffers ------------------------------------------------
 * Some titles do not build the RSX command stream on the PPU at all. The
 * Orange Box is one: its libgcm context points at a 64 KB buffer in the
 * binary's own .bss that is never mapped into IO space, because that buffer is
 * where the PPU records draw commands for an SPU to consume. CB.SPU reads it
 * and DMAs the real pushbuffer into mapped main memory, then `put` is set past
 * the end of what it wrote.
 *
 * So libgcm is never told where the stream is, and the walker -- which starts
 * at IO 0 and has no JUMP to follow, because the SPU side did the binding --
 * scans tens of megabytes of unrelated memory, NOPs through the zeros (a zero
 * word is a valid NOP) and dies on the first vertex float it meets.
 *
 * The DMA is the only evidence there is, so record it. Each PUT that lands in
 * a mapped IO range is a candidate pushbuffer; the one that ends just short of
 * `put` is the block the RSX is actually being pointed at. */
#define GCM_SPU_BLK_N 16
static struct { u32 io_start, io_end; } s_spu_blk[GCM_SPU_BLK_N];
static int s_spu_blk_w = 0;

/* EA -> IO through the mapping list (range lookup; the by-ea helper is exact). */
static u32 gcm_ea2io_range(u32 ea, u32* room)
{
    /* Called for every SPU PUT. The table has CELL_GCM_MAX_IO_MAPPINGS slots
     * and a title uses a handful, all below the high-water mark; the first
     * match in slot order is the one a full scan returns. */
    const int n = __atomic_load_n(&s_io_mapping_hw, __ATOMIC_RELAXED);
    for (int i = 0; i < n; i++) {
        IoMapping* m = &s_io_mappings[i];
        if (!m->active || !m->size) continue;
        if (ea >= m->ea && ea < m->ea + m->size) {
            if (room) *room = m->ea + m->size - ea;
            return m->io + (ea - m->ea);
        }
    }
    return 0xFFFFFFFFu;
}

void gcm_forget_spu_blocks(void)
{
    memset(s_spu_blk, 0, sizeof s_spu_blk);
    s_spu_blk_w = 0;
}

/* PS3RECOMP_GCM_SPU_PUT_KICK=1 (#816, rsx/walker.rs; default off): an SPU
 * transfer over the control register's put word wakes the FIFO walker, as the
 * RSX sees put whoever writes it. Off, a title whose SPU jobs advance put by
 * DMA leaves the walker asleep until its idle wait times out. This runs after
 * the transfer has landed, so the woken walker reads the new put. */
static void gcm_walker_wake(void);   /* with the kick event, below */
void gcm_note_spu_put(u32 ea, u32 size)
{
    extern int ph_gcm_spu_put_kick(u32 ea, u32 size, u32 put_ea);
    if (ph_gcm_spu_put_kick(ea, size, GCM_CONTROL_GUEST_ADDR)) gcm_walker_wake();
    if (s_park_ea_id && size) gcm_park_spu_put(ea, size);
    if (!size || size > 0x40000u) return;
    u32 room = 0;
    u32 io = gcm_ea2io_range(ea, &room);
    if (io == 0xFFFFFFFFu || size > room) return;   /* not in RSX-visible memory */

    /* Coalesce with the previous block when an SPU emits one buffer in several
     * transfers -- otherwise only the last fragment is remembered and the
     * walker still starts in the middle of the stream. */
    int prev = (s_spu_blk_w + GCM_SPU_BLK_N - 1) % GCM_SPU_BLK_N;
    if (s_spu_blk[prev].io_end == io) { s_spu_blk[prev].io_end = io + size; return; }

    s_spu_blk[s_spu_blk_w].io_start = io;
    s_spu_blk[s_spu_blk_w].io_end   = io + size;
    s_spu_blk_w = (s_spu_blk_w + 1) % GCM_SPU_BLK_N;
}

/* The recorded block the RSX is being pointed at, or 0xFFFFFFFF.
 *
 * `put` sits at or just past the end of the block the title wants executed --
 * the gap is whatever libgcm appended after the SPU's data, a fence and its
 * argument in this title's case. Require the block to END within a small window
 * before `put` and to START before it, so an older double-buffered block (the
 * SPU alternates between two) is not chosen over the current one. */
static u32 gcm_spu_block_for_put(u32 put)
{
    u32 best = 0xFFFFFFFFu, best_end = 0;
    for (int i = 0; i < GCM_SPU_BLK_N; i++) {
        u32 s = s_spu_blk[i].io_start, e = s_spu_blk[i].io_end;
        if (!e || s >= put || e > put) continue;
        if (put - e > 0x40u) continue;              /* too far back to be current */
        if (e >= best_end) { best_end = e; best = s; }
    }
    return best;
}

/* A resync jumps `get` straight to `put`, which is what keeps the FIFO alive
 * when the walker cannot make progress -- but everything in between is
 * dropped, and if a SET_REFERENCE is in there the cellGcmFinish waiting on it
 * never wakes. Tokyo Jungle lost exactly one that way: two fences in the ring
 * (arg 0 at io 0x09A0, arg 1 at io 0x19E8), the walker parked before the
 * second, and the resync to put=0x19F0 stepped straight over it -- ref stayed
 * 0 while the title spun for ref==1 forever.
 *
 * Dropping DRAWS on a resync is survivable: a frame is lost. Dropping a FENCE
 * is not, it deadlocks the title. Sweep the skipped range first. */
static void gcm_fifo_resync_why(const char* why, u32* getoff, u32 put)
{
    static int n = 0;
    if (PS3_LOG_FIRST(n, 8))
        fprintf(stderr, "[cellGcmSys] FIFO resync (%s) 0x%08X -> put 0x%08X\n",
                why, *getoff, put);
    /* If an SPU DMA'd a pushbuffer that ends just short of `put`, that is the
     * stream the RSX is being pointed at -- land at its START and walk it,
     * instead of landing on `put` and skipping it. Resyncing to `put` keeps the
     * FIFO alive but drops every command in between, and SET_BEGIN_END is one
     * of them: the draws still arrive, with no primitive type, and are dropped
     * by the backend as prim=0. */
    u32 land = gcm_spu_block_for_put(put);
    if (land == 0xFFFFFFFFu) land = put;
    else { static int b = 0; if (PS3_LOG_FIRST(b, 8))
        fprintf(stderr, "[cellGcmSys] resync landing on SPU pushbuffer "
                "0x%08X (put 0x%08X) instead of skipping to put\n", land, put); }

    /* Sweep only the range still being skipped; the walker will consume the
     * fences inside the block itself, and pushing them here too would publish
     * every one twice. */
    u32 from = (*getoff <= land) ? *getoff : s_last_ring_off;
    /* ...but only when that range is the stream the walker skipped. If the
     * walker left the ring through a JUMP into data, `from` is wherever it
     * stopped, possibly megabytes below put, and from there to `land` is
     * unrelated IO memory. Ratchet & Clank: A Crack in Time hit this when
     * reading text in the museum and the Battleplex: get left the start of
     * one frame block for a table in low IO (0x0003C780) and stopped on a
     * bad word, with put just past the other block's header (0x0161AF24).
     * The linear sweep crossed 22 to 27 MB of textures, vertex data and stale
     * frames and queued 781 to 5724 old fences, more the longer the session
     * ran. The label walk stopped on the first bad word, so the header's
     * releases were never replayed. The title spun on that release until
     * its own 40 second "GPU sit and spin" timeout, with the screen frozen.
     * The walker took a JUMP into the start of put's block a frame or two
     * earlier. When `from` lies far below that block, sweep from the block
     * instead: its header is exactly what was skipped. */
    { const u32 blk = gcm_cf_block_start_for(land);
      if (blk != 0xFFFFFFFFu && from < blk && blk - from > GCM_RESYNC_NEAR_BYTES) {
          static int x = 0;
          if ((x < 8 && (x++, 1)))
              fprintf(stderr, "[cellGcmSys] resync from 0x%08X, outside the ring: "
                      "sweeping put's block 0x%08X..0x%08X instead\n", from, blk, land);
          from = blk;
      } }
    if (from < land) {
        unsigned rescued = 0;
        for (u32 io = from; io + 8 <= land; io += 4) {
            u32 ea = gcm_io2ea(io); if (!ea) continue;
            u32 w = vm_read32(ea);
            /* A flip marker skipped here will never be reached: count it, or
             * every flip after it waits for the drain forever. */
            if ((w & 0xFFFFFF00u) == GCM_FLIP_MARKER &&
                s_fifo_flips_reached != s_fifo_flips_queued) { s_fifo_flips_reached++; continue; }
            if ((w >> 29) != 0 || (w & 0x1FFCu) != 0x0050u) continue;
            u32 dea = gcm_io2ea(io + 4); if (!dea) continue;
            gcm_ref_push_at(vm_read32(dea), io);
            rescued++;
        }
        /* Fences are not the only sync writes a title waits on. Walk the
         * skipped range as a command stream (each header and its data; NOPs,
         * flip markers and self-JUMP parks stepped over, forward JUMPs inside the range
         * followed; stopping at anything else that is not a method header) and
         * replay the label releases in it as well: NV406E SEMAPHORE_RELEASE
         * (0x6C, at the offset 0x64 set) and the NV4097 back-end and
         * texture-read releases (0x1D70/0x1D74 at the 0x1D6C offset, in the
         * 0x01A4 context), the latter through rsx_process_method so they land
         * exactly where the walker would have written them. inFAMOUS 2 waits
         * on a 0x1D74 release from an SPU-filled command block; a resync that
         * skipped it left the title waiting for the rest of the run. Draws in
         * the range are still lost. */
        static rsx_state s_resync_state;   /* the sync methods do not touch it */
        unsigned labels = 0;
        for (u32 io = from; io + 4 <= land; ) {
            const u32 ea = gcm_io2ea(io); if (!ea) break;
            const u32 w = vm_read32(ea), type = w >> 29;
            if (w == 0 || (w & 0xFFFFFF00u) == GCM_FLIP_MARKER) { io += 4; continue; }   /* NOP, flip (counted above) */
            if ((w & 0xE0000003u) == 0x20000000u || (w & 3u) == 1u) {   /* JUMP */
                const u32 tgt = ((w & 3u) == 1u) ? (w & ~3u) : (w & 0x1FFFFFFCu);
                if (tgt == io) { io += 4; continue; }   /* a park */
                if (tgt > io && tgt < land) { io = tgt; continue; }
                break;
            }
            if (type != 0 && type != 2) break;          /* CALL, RETURN, or not a header */
            const u32 count = (w >> 18) & 0x7FFu, method = w & 0x1FFCu, subch = (w >> 13) & 7u;
            if (!count || io + 4 + count * 4 > land) break;
            for (u32 i = 0; i < count; i++) {
                const u32 dea = gcm_io2ea(io + 4 + i * 4); if (!dea) break;
                const u32 m = (type == 0) ? method + i * 4 : method, v = vm_read32(dea);
                if (subch != 0) continue;
                if (m == 0x64u) s_sema_offset = v;
                else if (m == 0x6Cu) {
                    atomic_thread_fence(memory_order_release);
                    vm_write32(GCM_LABEL_GUEST_BASE + (s_sema_offset & 0xFFFFu), v);
                    labels++;
                } else if (m == 0x01A4u || m == 0x1D6Cu || m == 0x1D70u || m == 0x1D74u) {
                    rsx_process_method(&s_resync_state, m, v);
                    labels += (m == 0x1D70u || m == 0x1D74u);
                }
            }
            io += 4 + count * 4;
        }
        if (rescued || labels) { static int m = 0; if (PS3_LOG_FIRST(m, 8))
            fprintf(stderr, "[cellGcmSys] resync rescued %u fence(s) and %u label"
                    " write(s) from 0x%08X..0x%08X\n", rescued, labels, from, land); }
    }
    *getoff = land;
}

static void gcm_fifo_dump_around(u32 getoff)
{
    /* Only ever called on a recovery (bad branch, stuck get), and capped, so
     * it no longer hides behind GCM_RECDBG: the words the walker stopped on
     * are the one thing a run that wedged once in three can still tell us,
     * and GCM_RECDBG is far too loud to leave on for a 15-minute run. */
    static int d = 0;
    if (!PS3_LOG_FIRST(d, 3)) return;
    for (u32 t = 0; t < GCM_TRACE_N; t++) {
        u32 k = (s_tr_i + t) % GCM_TRACE_N;
        if (!s_tr_w[k]) continue;
        u32 w = s_tr_w[k];
        fprintf(stderr, "[FIFOSTEP] io=%08X w=%08X  type=%u method=0x%04X count=%u\n",
                s_tr_off[k], w, w >> 29, w & 0x1FFCu, (w >> 18) & 0x7FFu);
    }
    for (int k = -20; k <= 2; k++) {
        u32 io = getoff + (u32)(k * 4);
        u32 ea = gcm_io2ea(io);
        if (!ea) continue;
        fprintf(stderr, "[FIFODUMP] %+3d io=%08X w=%08X%s\n",
                k, io, vm_read32(ea), k ? "" : "   <-- bad word");
    }
}


static void gcm_ref_push_at(u32 v, u32 getoff)
{
    { static int _d = -1; if (_d < 0) _d = getenv("GCM_REFLOG") ? 1 : 0;
      if (_d) fprintf(stderr, "[refq] drained fence 0x%X at getoff=%08X\n", v, getoff); }
    u32 t = s_ref_qtail;
    if (t - s_ref_qhead >= GCM_REF_QLEN) {   /* overflow: drop oldest (keeps liveness) */
        s_ref_qhead++;
        static int _o = 0;
        if (PS3_LOG_FIRST(_o, 4)) fprintf(stderr, "[cellGcmSys] fence queue overflow -- oldest dropped\n");
    }
    s_ref_q[t % GCM_REF_QLEN] = v;
    s_ref_qtail = t + 1;
}

/* Global fence-publication counter: lets the lwmutex convoy trace correlate a
 * long lock hold with the number of paced fence publications inside it (the
 * 200us pacing x hundreds of one-ahead fences = the ~156ms holds). */
volatile long long g_gcm_ref_pub_count = 0;
/* Absolute microseconds from the QPC hardware counter -- the SAME origin in every
 * translation unit, so two probes in different files can be compared directly.
 * That is the whole point: every wrong conclusion about this stall came from
 * comparing orderings instead of times. */
unsigned long long ps3_qpc_us(void)
{
    static LARGE_INTEGER f; if (!f.QuadPart) QueryPerformanceFrequency(&f);
    LARGE_INTEGER n; QueryPerformanceCounter(&n);
    return (unsigned long long)(n.QuadPart / (f.QuadPart / 1000000));
}

static void gcm_ref_publish_one(void)
{
    u32 h = s_ref_qhead;
    if (h == s_ref_qtail) return;
    vm_write32(GCM_CONTROL_GUEST_ADDR + 8, s_ref_q[h % GCM_REF_QLEN]);
    /* stderr, deliberately: [DRAIN] uses printf and stdout is block-buffered
     * when redirected, so its interleaving with an stderr probe is not a
     * timeline. Same stream = same ordering. */
    { static int _rd = -1; if (_rd < 0) _rd = getenv("GCM_REFPUB") ? 1 : 0;
      if (_rd) { static unsigned long _n = 0; if (++_n <= 24)
        fprintf(stderr, "[refpub] t=%lluus #%lu wrote 0x%08X -> readback 0x%08X\n", ps3_qpc_us(), _n,
                s_ref_q[h % GCM_REF_QLEN], vm_read32(GCM_CONTROL_GUEST_ADDR + 8)); } }
    s_ref_qhead = h + 1;
    g_gcm_ref_pub_count++;
}

/* Read-driven fence publication. cellGcmFinish / FIFO-space waits spin-read the
 * ref register (GCM_CONTROL+8). The 60 Hz present-thread ticker publishes only
 * one queued fence per frame, so when present overruns during heavy boot load
 * the tick rate -- and thus fence publication -- collapses and an equality-
 * waiter stalls seconds per fence (the [finspin] boot crawl; the game is not
 * deadlocked, just starved). Let the spinning reader drive publication too:
 * this is called from vm_read32 on each ref read, advancing one queued fence,
 * globally paced to at most one per millisecond so every value stays visible
 * >= 1 ms to any equality-waiter (no skip-past). Decoupled from present, so a
 * wait makes progress even when the ticker is starved. Idempotent + additive:
 * it only ever publishes fences the ticker would eventually publish anyway. */
/* Serializes the FIFO walker between the 60 Hz present thread and the
 * poll-path below. TryAcquire on the poll path avoids re-entrancy (the walker
 * itself performs guest reads) and never blocks a spinning game thread. */
static SRWLOCK s_gcm_fifo_lock = SRWLOCK_INIT;
extern void ph_gcm_walk(void);   /* the drain pass, Rust (rsx/walker/drain.rs) */

/* Kick event: a game thread whose fence wait finds the queue DRY signals the
 * present thread to run the FIFO walker NOW instead of on its next 16 ms
 * tick. A movie frame issues ~46 one-ahead cellGcmFinish waits; paying a
 * 16 ms tick per fence was ~0.75 s/frame (the 2 FPS intro). The walker (and
 * the D3D12 backend it feeds) stays on the present thread -- running it from
 * the polling game thread killed the process silently. */
static HANDLE s_gcm_kick_ev = NULL;
void* cellGcm_fifo_kick_event(void)
{
    if (!s_gcm_kick_ev)
        __atomic_store_n(&s_gcm_kick_ev, CreateEventA(NULL, FALSE, FALSE, NULL), __ATOMIC_RELEASE);
    return (void*)s_gcm_kick_ev;
}
/* Wake the walker's idle wait, if anything waits on the kick event. */
static void gcm_walker_wake(void)
{
    HANDLE e = __atomic_load_n(&s_gcm_kick_ev, __ATOMIC_ACQUIRE);
    if (e) SetEvent(e);
}

/* The present thread's idle wait. It used to be a flat Sleep(4), which meant
 * the kick above was created, signalled -- and waited on by nobody, so a
 * starved guest still paid the full tick. Waiting here instead costs nothing
 * when no one kicks (the timeout is the old sleep) and drains immediately when
 * someone does. */
void cellGcm_fifo_kick_wait(unsigned ms)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("GCM_FIFO_KICK"); on = (e && *e == '0') ? 0 : 1; }
    HANDLE ev = on ? (HANDLE)cellGcm_fifo_kick_event() : NULL;
    if (ev) WaitForSingleObject(ev, ms);
    else    Sleep(ms);
}


/* Serializes fence publication between the present ticker and every guest
 * thread poll-reading the ref register (REFPOLL default-on made this path
 * multi-threaded; the SPSC queue head raced and publication order broke --
 * boot froze with all threads parked on fences that were never published in
 * order). TryAcquire: a contended poll just reads the current ref. */
static SRWLOCK s_ref_pub_lock = SRWLOCK_INIT;

void cellGcm_ref_on_poll(void)
{
    /* Pace: leave each published value observable for >= ~200us of spins
     * (equality-waiters at any poll rate see every value; still ~5000/s so
     * loading's fence storms clear in seconds, not minutes). */
    static LARGE_INTEGER s_freq;
    static volatile LONGLONG s_last_pub;
    if (!TryAcquireSRWLockExclusive(&s_ref_pub_lock))
        return;
    if (!s_freq.QuadPart) QueryPerformanceFrequency(&s_freq);
    LARGE_INTEGER now; QueryPerformanceCounter(&now);
    LONGLONG min_gap = s_freq.QuadPart / 5000;          /* ~200us */
    int dry = 0;
    if (now.QuadPart - s_last_pub >= min_gap) {
        gcm_ref_publish_one();
        s_last_pub = now.QuadPart;
        dry = (s_ref_qhead == s_ref_qtail);
    }
    ReleaseSRWLockExclusive(&s_ref_pub_lock);
    if (dry && s_gcm_kick_ev)
        SetEvent(s_gcm_kick_ev);       /* dry: ask the present thread to walk */
}


/* RSX_WALKER_PROF=<file>: an in-process sampling profile of the FIFO walker
 * thread, for hosts where an external sampler cannot attach. Once
 * RSX_WALKER_PROF_TRIGGER=<file> exists (immediately when unset), a sampler
 * thread signals the walker every millisecond for RSX_WALKER_PROF_SECONDS
 * (default 10); the handler records the interrupted pc and the frame-pointer
 * chain. The file gets one sample per line, innermost first: addresses in
 * the main image relative to it, for symbolizing offline; addresses in other
 * images as @symbol. The profiled thread is the first one to drain the FIFO.
 * Diagnostic only, off unless RSX_WALKER_PROF is set; macOS arm64. While it
 * samples, the walker takes a SIGPROF every millisecond (SA_RESTART). */
#if defined(__APPLE__) && defined(__aarch64__)
#include <signal.h>
#include <pthread.h>
#include <sys/ucontext.h>
#include <mach-o/dyld.h>
#include <dlfcn.h>
enum { WPROF_MAX = 120000, WPROF_DEPTH = 32 };
static uintptr_t (*s_wprof_buf)[WPROF_DEPTH];
static unsigned char* s_wprof_len;
static atomic_int s_wprof_n;
static pthread_t s_wprof_target;
static atomic_int s_wprof_state;     /* 0 unset, 1 armed, 2 done */
static uintptr_t s_wprof_lo, s_wprof_hi;
static void wprof_handler(int sig, siginfo_t* si, void* ctx)
{
    (void)sig; (void)si;
    const int i = atomic_load_explicit(&s_wprof_n, memory_order_relaxed);
    if (i >= WPROF_MAX || !s_wprof_buf) return;
    const ucontext_t* uc = (const ucontext_t*)ctx;
    uintptr_t* o = s_wprof_buf[i];
    unsigned d = 0;
    o[d++] = (uintptr_t)__darwin_arm_thread_state64_get_pc(uc->uc_mcontext->__ss);
    uintptr_t fp = (uintptr_t)__darwin_arm_thread_state64_get_fp(uc->uc_mcontext->__ss);
    while (d < WPROF_DEPTH && fp >= s_wprof_lo && fp + 16 <= s_wprof_hi && !(fp & 7u)) {
        const uintptr_t next = ((const uintptr_t*)fp)[0], ret = ((const uintptr_t*)fp)[1];
        if (!ret) break;
        o[d++] = ret;
        if (next <= fp) break;
        fp = next;
    }
    s_wprof_len[i] = (unsigned char)d;
    /* Release: the writer reads this sample's frames after it sees the count. */
    atomic_store_explicit(&s_wprof_n, i + 1, memory_order_release);
}
static void* wprof_thread(void* arg)
{
    (void)arg;
    const char* out = getenv("RSX_WALKER_PROF");
    const char* trig = getenv("RSX_WALKER_PROF_TRIGGER");
    const char* secs_e = getenv("RSX_WALKER_PROF_SECONDS");
    const int secs = secs_e && atoi(secs_e) > 0 ? atoi(secs_e) : 10;
    struct timespec poll = {0, 100000000}, tick = {0, 1000000};
    while (trig && *trig && access(trig, F_OK) != 0) nanosleep(&poll, NULL);
    void* top = pthread_get_stackaddr_np(s_wprof_target);
    const size_t size = pthread_get_stacksize_np(s_wprof_target);
    s_wprof_hi = (uintptr_t)top; s_wprof_lo = (uintptr_t)top - size;
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = wprof_handler; sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGPROF, &sa, NULL);
    fprintf(stderr, "[walker prof] sampling for %d s\n", secs);
    const u64 deadline = get_timestamp_ns() + (u64)secs * 1000000000ULL;
    do {
        pthread_kill(s_wprof_target, SIGPROF);
        nanosleep(&tick, NULL);
    } while (atomic_load(&s_wprof_n) < WPROF_MAX &&
             get_timestamp_ns() < deadline);
    nanosleep(&poll, NULL);
    const int n = atomic_load_explicit(&s_wprof_n, memory_order_acquire);
    FILE* f = fopen(out, "w");
    if (f) {
        const intptr_t slide = _dyld_get_image_vmaddr_slide(0);
        fprintf(f, "# walker samples %d slide 0x%llx image %s\n", n, (unsigned long long)slide,
                _dyld_get_image_name(0));
        /* Addresses outside the main image (system frameworks) are named
         * here with dladdr, since only this process knows where they are. */
        const struct mach_header* mh = _dyld_get_image_header(0);
        Dl_info self_info; uintptr_t self_lo = 0;
        if (dladdr(mh, &self_info)) self_lo = (uintptr_t)self_info.dli_fbase;
        for (int i = 0; i < n; i++) {
            for (unsigned d = 0; d < s_wprof_len[i]; d++) {
                const uintptr_t pc = s_wprof_buf[i][d];
                Dl_info info;
                if (dladdr((const void*)pc, &info) && (uintptr_t)info.dli_fbase != self_lo && info.dli_sname)
                    fprintf(f, "%s@%s", d ? " " : "", info.dli_sname);
                else
                    fprintf(f, "%s%llx", d ? " " : "", (unsigned long long)(pc - (uintptr_t)slide));
            }
            fputc('\n', f);
        }
        fclose(f);
    }
    fprintf(stderr, "[walker prof] %d samples -> %s\n", n, out ? out : "(none)");
    atomic_store(&s_wprof_state, 2);
    return NULL;
}
static void wprof_note_walker(void)
{
    if (atomic_load_explicit(&s_wprof_state, memory_order_relaxed) != 0) return;
    /* One caller arms it; that thread is the one sampled. */
    int unset = 0;
    if (!atomic_compare_exchange_strong(&s_wprof_state, &unset, 1)) return;
    const char* out = getenv("RSX_WALKER_PROF");
    if (!out || !*out) { atomic_store(&s_wprof_state, 2); return; }
    s_wprof_buf = calloc(WPROF_MAX, sizeof *s_wprof_buf);
    s_wprof_len = calloc(WPROF_MAX, 1);
    if (!s_wprof_buf || !s_wprof_len) { atomic_store(&s_wprof_state, 2); return; }
    s_wprof_target = pthread_self();
    pthread_t t;
    if (pthread_create(&t, NULL, wprof_thread, NULL) != 0) {
        fprintf(stderr, "[walker prof] sampler thread not started\n");
        atomic_store(&s_wprof_state, 2);
        return;
    }
    pthread_detach(t);
}
#else
static void wprof_note_walker(void) {}
#endif

/* Host thread that last walked the FIFO, for PS3_SAMPLE_DRAIN. */
volatile unsigned long g_gcm_drain_tid;

static void gcm_capture_drain(void);   /* RSX_CAPTURE, at the end of the file */

void cellGcm_rsx_process_fifo(void)
{
    wprof_note_walker();
    g_gcm_drain_tid = GetCurrentThreadId();
    const uint64_t ft_t0 = PS3_FT_ON() ? ps3_ft_now() : 0;
    AcquireSRWLockExclusive(&s_gcm_fifo_lock);
    gcm_capture_drain();   /* RSX_CAPTURE: this drain's inputs, before it runs */
    const int time_drain = ph_gcm_report_hides_drain();   /* #753 */
    if (time_drain) ph_gcm_report_drain(1, get_timestamp_ns());
    ph_gcm_walk();
    if (time_drain) ph_gcm_report_drain(0, get_timestamp_ns());
    ReleaseSRWLockExclusive(&s_gcm_fifo_lock);
    if (ft_t0) {
        const uint64_t t1 = ps3_ft_now();
        if (t1 - ft_t0 >= ps3_ft_min_ns())
            ps3_ft_span(PS3_FT_DRAIN, 0, s_ft_sema_t0 ? 1u : 0u, 0, ft_t0, t1);
    }
}

/* The methods rsx_process_method acts on beyond its own rsx_state: the notify
 * and semaphore DMA contexts, the notify write, the back-end label offset and
 * label writes, and SET_REFERENCE (g_rsx_last_reference). Everything else only
 * updates state for a vtable backend. */
static int gcm_legacy_method_has_effect(u32 m)
{
    switch (m) {
    case 0x0050u: case 0x0104u: case 0x0180u: case 0x01A4u:
    case 0x1D6Cu: case 0x1D70u: case 0x1D74u:
        return 1;
    default:
        return 0;
    }
}

/* GCM_GET_EQ_PUT=1: see where get is published at the end of a pass. */
static int gcm_get_eq_put(void)
{
    static int eq = -1;
    if (eq < 0) { const char* e = getenv("GCM_GET_EQ_PUT"); eq = e ? atoi(e) : 0; }
    return eq;
}

/* One data word for the 3D engine (subchannel 0, or 1 unless GCM_SUBCH1_2D),
 * plus the methods whose answer the walker writes itself. */
/* `end_off`: the IO offset just past the command the word belongs to. */
static void gcm_3d_method(rsx_state* st, u32 m, u32 v, int legacy_state_live, u32 end_off)
{
    extern u32 g_rsx_last_reference;
    /* An NV4097 back-end or texture-read semaphore release (#797, decided in
     * rsx/walker.rs): its label lands inside rsx_process_method, so publish
     * `get` past the command first, as the NV406E RELEASE does. */
    extern int ph_gcm_release_publishes_get(u32 method);
    if (ph_gcm_release_publishes_get(m) && !gcm_get_eq_put()) {
        vm_write32(GCM_CONTROL_GUEST_ADDR + 4, end_off);
        atomic_thread_fence(memory_order_release);
    }
    /* #466: rsx_state feeds only the legacy vtable backend. With the draw
     * engine up and no vtable registered, the state it builds is never read,
     * so only the methods with effects outside it are worth handing over.
     * The gate lives here rather than at the call sites because #554 funnelled
     * every 3D method through this function -- there are two callers, and a
     * gate at one of them only would be a silent half-measure. */
    if (legacy_state_live || gcm_legacy_method_has_effect(m))
        rsx_process_method(st, m, v);
    else {
        /* Aphelion: the [rsx-stats] line still counts the methods skipped here. */
        extern void rsx_stats_count(u32 method);
        rsx_stats_count(m);
    }
    /* NV406E_SET_REFERENCE: queue the fence value for PACED
     * publication (gcm_ref_publish below) instead of letting a
     * later fence in the same batch overwrite it. */
    if (m == 0x50) gcm_ref_push_at(g_rsx_last_reference, s_fifo_getoff);
    /* NV4097_GET_REPORT: (type << 24) | offset into the report
     * area. Sample counts are not measured, so a ZPASS query
     * reports "visible" -- the conservative answer; reading 0
     * tells the title every queried object is occluded. */
    if (m == 0x1A8) s_report_dma = v;
    if (m == 0x1800) {
        const u32 off = v & 0xFFFFFFu, idx = off / 16u;
        const u32 val = (v >> 24) == 1u ? 0xFFFFu : 0u;
        const u64 ts = gcm_report_timestamp();
        /* Aphelion: any report DMA other than the local report area
         * (0x66626660) is main memory -- 0xBAD68000 and 0xFEED0001 alike. */
        const int main_mem = s_report_dma != 0x66626660u && s_report_dma != 0xFEED0000u;
        { static int rn = 0; if (PS3_LOG_FIRST(rn, 6)) printf("[GET_REPORT] type=%u off=0x%X dma=0x%08X%c", v >> 24, off, s_report_dma, 10); }
        if (idx < CELL_GCM_MAX_REPORT_COUNT) {
            s_report_data[idx].timestamp = ts;
            s_report_data[idx].value = val;
        }
        if (main_mem) {
            /* CellGcmReportData, big-endian: u64 timer, u32 value, u32 padding.
             * A statically linked libgcm reads the report straight from guest
             * memory. A Crack in Time zeroes `timer`, issues the query and
             * polls for a non-zero timer with a ONE SECOND timeout
             * (func_005D7B40) -- with nothing written every level frame took
             * exactly that second. Main-memory reports sit in IO space at
             * 0x0E000000 + offset when the title mapped that range, else at
             * the offset. The timer goes last, non-zero: it is the "done"
             * word the title polls. */
            u32 rea = gcm_io2ea(0x0E000000u + off);
            if (!rea) rea = gcm_io2ea(off);
            if (rea) {
                u64 t = ts / 1000u;
                if (!t) t = 1;
                vm_write32(rea + 8u, val);
                vm_write32(rea + 12u, 0u);
                vm_write32(rea + 4u, (u32)t);
                vm_write32(rea + 0u, (u32)(t >> 32) | 0x80000000u);
            } else { static int un = 0; if (PS3_LOG_FIRST(un, 4)) printf("[GET_REPORT] main-memory offset 0x%X is not IO-mapped%c", off, 10); }
        }
    }
}


/* GCM_REPORT_SPU_HOLD_MS=<ms> (off by default): a GET_REPORT waits, up to <ms>,
 * while SPU tasks that work in signal-driven rounds are in one
 * (spu_taskset_round_busy). The real RSX spends a frame's time drawing between
 * two reports; this walker spends none, so a title that turns reports into
 * task signals can signal the next round while the last one runs, and a
 * signal sent to a task that is still busy is taken by whatever wait it
 * reaches next. God of War: Ascension's RsxSync posts post-process batch N+1
 * on the next report, and the batch's signal ended batch N's barrier waits:
 * the tasks then waited for a batch that had already been signalled, and the
 * RSX waited for their label. Like an ACQUIRE, a held report stops the drain
 * pass without consuming the method, and the next pass looks again.
 * After arnaldolima1/gow-ascension-pc (ps3kit patch 0029). */
static int gcm_report_hold(void)
{
    static int ms = -1;
    if (ms < 0) { const char* e = getenv("GCM_REPORT_SPU_HOLD_MS"); ms = e ? atoi(e) : 0; }
    if (ms <= 0) return 0;
    extern int spu_taskset_round_busy(uint32_t*, uint32_t*);
    extern unsigned long long ps3_ms_now(void);
    static u32 h_off; static unsigned long long h_t0; static unsigned h_n, h_gaveup;
    uint32_t ts = 0, tid = 0;
    const int busy = spu_taskset_round_busy(&ts, &tid);
    const unsigned long long now = ps3_ms_now();
    if (busy && (!h_t0 || h_off != s_fifo_getoff)) { h_off = s_fifo_getoff; h_t0 = now; h_n++; }
    if (busy && now - h_t0 < (unsigned long long)ms) return 1;
    if (h_t0 && h_off == s_fifo_getoff) {
        const int gave_up = busy != 0;
        h_gaveup += (unsigned)gave_up;
        static int ln = 0;
        if (gave_up || PS3_LOG_FIRST(ln, 16))
            fprintf(stderr, "[report-hold] #%u get=0x%08X held %llu ms%s (%u given up so far)\n",
                    h_n, s_fifo_getoff, now - h_t0,
                    gave_up ? ", gave up with a task still busy" : "", h_gaveup);
        if (gave_up)
            fprintf(stderr, "[report-hold]   busy: %d, first taskset 0x%08X task %u\n", busy, ts, tid);
    }
    h_t0 = 0;
    return 0;
}

/* The diagnostic switches below are tested on every drain pass, and GCM_RECDBG
 * on every semaphore method. getenv walks the whole environment and showed in
 * RSX-thread profiles, so each is read once and cached, like the other knobs. */
/* The real RSX acts on a `put` write within microseconds; this walker runs on
 * the host's frame-clock thread, milliseconds apart. A title can depend on the
 * difference. A Crack in Time ends each frame with a blit packet in scratch
 * memory: it moves put past the packet's return JUMP and at once hands the
 * scratch back, and by the time the walker read that word it held the next
 * tenant's data (a pointer 0x2xxxxxxx, which decodes as JUMP) -- the "FIFO
 * JUMP to unmapped IO ... word 0x3F800000" desync and the GPU watchdog that
 * followed in every level.
 *
 * g_gcm_wake_walker: set by the host to wake the thread that calls
 * cellGcm_rsx_process_fifo now instead of at its next tick.
 * cellGcm_fifo_wake: a put was written; do not wait.
 * cellGcm_fifo_sync: a put was written and the title is about to rely on it
 * having been consumed; wait (bounded) until the published get equals put.
 * Called from guest threads -- rendering stays on the walker's thread. */
void (*g_gcm_wake_walker)(void) = NULL;

/* Is there FIFO work the walker has not consumed (put != get)? Cheap: two
 * guest words. The frame thread spins on it briefly instead of sleeping, so
 * a kick that bypasses cellGcm_fifo_wake is still picked up at once. */
int cellGcm_fifo_pending(void)
{
    return vm_read32(GCM_CONTROL_GUEST_ADDR + 0) != vm_read32(GCM_CONTROL_GUEST_ADDR + 4);
}

void cellGcm_fifo_wake(void)
{
    if (g_gcm_wake_walker) g_gcm_wake_walker();
}

int cellGcm_fifo_sync(u32 timeout_us)
{
    u64 t0 = get_timestamp_ns();
    for (;;) {
        if (vm_read32(GCM_CONTROL_GUEST_ADDR + 4) == vm_read32(GCM_CONTROL_GUEST_ADDR + 0)) return 0;
        if (g_gcm_wake_walker) g_gcm_wake_walker();
        if ((get_timestamp_ns() - t0) / 1000u >= timeout_us) break;
#ifdef _WIN32
        SwitchToThread();
#else
        ps3_yield();
#endif
    }
    { static int n = 0;
      if (n < 8) { n++;
          fprintf(stderr, "[cellGcmSys] fifo_sync: walker did not reach put within %u us (get 0x%08X put 0x%08X)\n",
                  timeout_us, vm_read32(GCM_CONTROL_GUEST_ADDR + 4), vm_read32(GCM_CONTROL_GUEST_ADDR + 0)); } }
    return -1;
}

/* The drain pass itself is Rust: perihelion-runtime rsx/walker/drain.rs (ph_gcm_walk),
 * with the walker's registers in ph_gcm_walker (the macros near the top of this file).
 * What a pass does to this file's state goes through the ph_gcm_walk_* functions here,
 * each a call the C loop made in place. */
typedef struct {
    const u16* ea_table;
    u32 control, labels;
    int legacy_live, engine, run_ok, fast_ok, get_eq_put;
} ph_gcm_walk_env_t;

/* The pass's environment; 0 when there is no GCM context to walk yet. A statically
 * linked libgcm (PS3 firmware modules -- ps1_netemu) never calls cellGcmSetupContext and
 * gets its ring through sys_rsx_context_allocate: the walk only needs `put` and the IO
 * table, both of which the syscall layer fills. */
int ph_gcm_walk_env(ph_gcm_walk_env_t* e)
{
    if (!s_gcm_context_ea && !s_gcm_syscall_mode) return 0;
    if (!s_inited) { rsx_state_init(&s_state); s_inited = 1; }
    /* rsx_state feeds only the legacy vtable backend; RSX_TRACE still sees every method.
     * Plain-packet runs (rsx::fifo) and the draw engine's fast path need the draw engine
     * alone rendering. Read once. */
    static int trace = -1, engine = -1, run_ok = -1, fast_ok = -1;
    if (trace < 0) {
        trace = getenv("RSX_TRACE") ? 1 : 0;
        engine = rsx_draw_engine_enabled() ? 1 : 0;
        fast_ok = engine && !rsx_get_backend() && !trace;
        run_ok = fast_ok && !getenv("GCM_REPORT_SPU_HOLD_MS");
    }
    e->ea_table = s_ea_address_table;
    e->control = GCM_CONTROL_GUEST_ADDR;
    e->labels = GCM_LABEL_GUEST_BASE;
    e->legacy_live = rsx_get_backend() != NULL || !engine || trace;
    e->engine = engine;
    e->run_ok = run_ok;
    e->fast_ok = fast_ok;
    e->get_eq_put = gcm_get_eq_put();
    return 1;
}

u32 ph_gcm_walk_read32(u32 ea) { return vm_read32(ea); }
void ph_gcm_walk_write32(u32 ea, u32 v) { vm_write32(ea, v); }
const u8* ph_gcm_walk_span(u32 ea, u32 n)
{
    extern u8* vm_plain_span(u32 ea, u32 n, int write);
    return vm_plain_span(ea, n, 0);
}
void ph_gcm_walk_cf_push(char kind, u32 from, u32 to, u32 put) { gcm_cf_push(kind, from, to, put); }
void ph_gcm_walk_bad_branch(const char* kind, u32 tgt, u32 w) { gcm_fifo_bad_branch(kind, tgt, w); }
void ph_gcm_walk_dump(u32 off) { gcm_fifo_dump_around(off); }
void ph_gcm_walk_resync(const char* why, u32 put) { gcm_fifo_resync_why(why, &s_fifo_getoff, put); }
unsigned long long ph_gcm_walk_park_grace_ms(void) { return gcm_park_grace_ms(); }
int ph_gcm_walk_report_hold(void) { return gcm_report_hold(); }
uint64_t ph_gcm_walk_ft_now(void) { return PS3_FT_ON() ? ps3_ft_now() : 0; }
void ph_gcm_walk_ft_sema(u32 off, u32 v, uint64_t t0, uint64_t t1) { ps3_ft_span(PS3_FT_SEMA, 0, off, v, t0, t1); }
void ph_gcm_walk_3d(u32 m, u32 v, int legacy_live, u32 end_off) { gcm_3d_method(&s_state, m, v, legacy_live, end_off); }
int ph_gcm_walk_vp_run(u32 method, u32 ea, u32 count) { return rsx_process_vp_run(&s_state, method, vm_base + ea, count); }
void ph_gcm_walk_2d(u32 subch, u32 m, u32 v) { gcm_2d_method(subch, m, v); }
void ph_gcm_walk_park_subch(u32 subch, u32 m, u32 v) { gcm_park_subch_method(subch, m, v); }
void ph_gcm_walk_drained(u32 ea) { g_gcm_fifo_drained_ea = ea; }

/* Every flip queued in commands a resync skips is written off: none will be reached, so
 * no flip may wait on them. */
void ph_gcm_walk_flips_written_off(void) { s_fifo_flips_reached = s_fifo_flips_queued; }

/* SET_OBJECT on subchannel 1 says which engine it drives. */
void ph_gcm_walk_subch1_object(u32 h)
{
    if (h != s_subch1_obj) fprintf(stderr, "[NV0039] subchannel 1 bound to object 0x%08X%c", h, 10);
    s_subch1_obj = h;
}

/* NV0039's own methods on subchannel 1 are the copy engine's: 1 when claimed. */
int ph_gcm_walk_nv0039(u32 m, u32 v)
{
    if (gcm_nv0039_claims(m)) { gcm_nv0039_method(m, v); return 1; }
    static int nl;
    if (nl < 8) { nl++; fprintf(stderr, "[NV0039] subchannel 1 method 0x%04X not claimed (object 0x%08X)%c", m, s_subch1_obj, 10); }
    return 0;
}

/* GCM_SET_USER_COMMAND (0xEB00, subchannel 7 / 0x0B00): raise the USER_CMD interrupt
 * ps1_netemu's flip path blocks on. A handler registered with the HLE
 * cellGcmSetUserHandler has no lv2 interrupt thread; it runs from the pump. */
void ph_gcm_walk_user_command(u32 v)
{
    extern void rsx_raise_user_cmd(u32 arg);
    rsx_raise_user_cmd(v);
    if (s_user_handler_opd) cellGcmQueueUserCommand(v);
}

/* An lv1 driver flip word (a statically linked libgcm's cellGcmSetFlip writes it into the
 * FIFO instead of calling an import), `get` already past it. Fires the flip; 1 stops the
 * pass so the flip-gated present shows exactly the completed frame -- unless the FIFO is
 * badly backlogged (a wrapped ring is the most backlogged it can be), where stopping at
 * every flip would let the title's ring fill (VF5's AMGL "Command Buffer Overflow", God of
 * War HD crawling ~1 KB a tick). */
int ph_gcm_walk_flip(u32 w, u32 put)
{
    extern s32 cellGcmSetFlipCommand(u32 bufferId);
    gcm_fifo_flip_resets_state(&s_state);
    /* GCM_FLIPCOUNT: the flip WORDS the title writes, apart from the presents. */
    { static unsigned long long flips = 0; static int dbg = -1;
      if (dbg < 0) dbg = getenv("GCM_FLIPCOUNT") ? 1 : 0;
      ++flips;
      if (dbg && (flips <= 8ull || (flips % 200ull) == 0))
          fprintf(stderr, "[flipword] %llu FIFO flip words decoded%c", flips, 10); }
    if (PS3_FT_ON()) { const uint64_t t = ps3_ft_now();
                       ps3_ft_span(PS3_FT_FLIP_FIFO, 0, w & 7u, 0, t, t); }
    { extern void ps3_tl(char ev, u32 a, u32 b); ps3_tl('f', w, put - s_fifo_getoff); }
    gcm_flip_hist();
    if ((w & 0xFFFFFF00u) == GCM_FLIP_MARKER) {
        /* Queued by _cellGcmSetFlipCommand, which did the guest-visible half. */
        gcm_set_current_display_buffer(w & 7u);
        s_flip_pending = 1;
        s_flip_request_count++;
        /* Not past `queued`: a resync may already have written off this flip. */
        if (s_fifo_flips_reached != s_fifo_flips_queued) s_fifo_flips_reached++;
    } else {
        cellGcmSetFlipCommand(w & 0xFFu);
    }
    return gcm_fifo_backlog(put, s_fifo_getoff) < GCM_FIFO_CATCHUP_BYTES;
}

/* Recycle the TITLE'S OWN command buffer when its callback will not, at the end of a pass;
 * returns put (moved to the ring's start when it recycles).
 *
 * gCellGcmCurrentContext points at the title's context: Virtua Fighter 5's buffer-full
 * callback (AMGL) only prints "Command Buffer Overflow" and returns 0, which gcmReserve
 * reads as "retry", so the title writes past `end` into unmapped memory. Hardware recycles
 * the ring once the RSX has consumed it; do the same, only when it is safe: the walker is a
 * margin past `begin` (the head the guest is about to overwrite is consumed) or drained, and
 * the title has been SEEN to overrun (near `end` is also where a title whose callback does
 * recycle sits -- Tornado Outbreak steps through 64 KB segments, and recycling under it
 * rewound put/get behind its bookkeeping). Not on a segmented ring (its callback,
 * gcm_fifo_next_segment, keeps the title inside it), not while the title's own callback is
 * recycling, and not when the pass stopped at a flip with a backlog (that backlog is the next
 * frame, fence writes included: The Simpsons Arcade Game froze at its 4th recycle). */
u32 ph_gcm_walk_recycle(u32 put, int stopped_at_flip)
{
    if (!s_gcm_ctx_out_ea || (s_seg_size && vm_read32(s_gcm_ctx_out_ea) == s_gcm_context_ea)) return put;
    u32 ctx = vm_read32(s_gcm_ctx_out_ea);
    u32 begin = ctx ? vm_read32(ctx + 0x0) : 0;
    u32 end   = ctx ? vm_read32(ctx + 0x4) : 0;
    u32 cur   = ctx ? vm_read32(ctx + 0x8) : 0;
    u32 io_begin_chk = begin ? gcm_ea2io(begin) : 0xFFFFFFFFu;
    int head_consumed =
        (io_begin_chk != 0xFFFFFFFFu) &&
        (s_fifo_getoff == put ||
         (s_fifo_getoff > io_begin_chk && s_fifo_getoff - io_begin_chk >= GCM_RECYCLE_MARGIN));
    if (stopped_at_flip && s_fifo_getoff != put) head_consumed = 0;
    static int s_title_overran = 0;
    if (s_fifo_recycle_waiting) head_consumed = 0;   /* its callback is recycling */
    else if (begin && end > begin && cur > end) { head_consumed = 1; s_title_overran = 1; }   /* `end` is the last word: cur == end is full, not overrun */
    if (begin && end > begin && cur >= begin && cur + GCM_RECYCLE_SLACK >= end
            && head_consumed && s_title_overran) {
        u32 io_begin = gcm_ea2io(begin);
        if (io_begin != 0xFFFFFFFFu) {
            u32 jmp_at = (cur <= end) ? cur : end;   /* `end` is the JUMP's own slot */
            vm_write32(jmp_at, 0x20000000u | io_begin);   /* JUMP -> begin */
            vm_write32(ctx + 0x8, begin);                 /* current = begin */
            vm_write32(GCM_CONTROL_GUEST_ADDR + 0, io_begin);  /* put */
            s_fifo_getoff = io_begin;                          /* get */
            put = io_begin;
            /* Count it as the walker taking the JUMP to begin: the title's own callback
             * may be recycling at the same moment, and then waits for a backward JUMP
             * (God of War HD stopped for 2-4 s at random points this way). */
            s_fifo_back_jumps++;
            static int n = 0;
            if (PS3_LOG_FIRST(n, 8))
                fprintf(stderr, "[cellGcmSys] recycled the title's own ring "
                        "(ctx=0x%08X begin=0x%08X end=0x%08X) -- its callback "
                        "does not%c", ctx, begin, end, 10);
        }
    }
    return put;
}

/* Publish one queued fence: ref advances at most ONE per pass so every SET_REFERENCE value
 * stays observable to equality-waiters. */
void ph_gcm_walk_publish_ref(void)
{
    AcquireSRWLockExclusive(&s_ref_pub_lock);
    gcm_ref_publish_one();
    ReleaseSRWLockExclusive(&s_ref_pub_lock);
}

/* FIFO command-buffer-full callback body. The title's inline gcmReserve calls
 * context->callback(context, count) (routed here via the synthetic OPD) when the
 * ring's `current` nears `end`. Real libgcm flushes, waits for the RSX `get` to
 * pass, then recycles `current` to `begin`. We mirror that: wait (bounded) for
 * the ticker drain to consume everything up to `current`, then reset current to
 * begin. Runs on the guest thread; the ticker owns all rendering, so we only
 * pointer-shuffle here (the drain's own wrap-detect handles s_get). Without this
 * the ring never recycles and the whole pipeline wedges once the FIFO wraps
 * (~200 frames at the 256KB default), which looked like a GPU/driver hang. */
static u32 gcm_ea2io(u32 ea)
{
    u32 page = ea >> 20;
    if (page >= 65536) return 0xFFFFFFFFu;
    u16 io_page = s_io_address_table[page];
    if (io_page == 0xFFFF) return 0xFFFFFFFFu;
    return ((u32)io_page << 20) | (ea & 0xFFFFFu);
}

/* The buffer-full callback on a segmented ring (GCM_FIFO_SEGMENT), what
 * RPCS3's cellGcmCallback does: close the segment with a JUMP to the next one,
 * publish `put` up to that JUMP so the walker can start, wait while the next
 * segment still holds commands it has not read (only when the ring is a whole
 * lap behind), and point the context at the next segment. */
static void gcm_fifo_next_segment(u32 ctx)
{
    const u32 cur = vm_read32(ctx + 0x8), end = vm_read32(ctx + 0x4);
    u32 next = end + 4;
    if (next < s_ring_begin || next + s_seg_size > s_ring_end) next = s_ring_begin;
    const u32 io_cur = gcm_ea2io(cur), io_next = gcm_ea2io(next);
    if (io_cur == 0xFFFFFFFFu || io_next == 0xFFFFFFFFu || cur > end) return;
    vm_write32(cur, 0x20000000u | io_next);              /* JUMP -> next segment */
    /* The JUMP has to be in memory before `put` lets the walker reach it. */
    atomic_thread_fence(memory_order_release);
    vm_write32(GCM_CONTROL_GUEST_ADDR + 0, io_cur);      /* put: up to the JUMP */
    if (s_gcm_kick_ev) SetEvent(s_gcm_kick_ev);          /* start the walker now */
    /* The walker is a whole lap behind only if it is still inside the next
     * segment. Bounded on no progress, like the recycle wait below. */
    int idle = 0;
    u32 last_get = s_fifo_getoff;
    while (s_fifo_getoff >= io_next && s_fifo_getoff < io_next + s_seg_size && idle < 2000) {
        Sleep(1);
        if (s_fifo_getoff != last_get) { last_get = s_fifo_getoff; idle = 0; }
        else idle++;
    }
    if (idle >= 2000) {
        static int warned = 0;
        if (PS3_LOG_FIRST(warned, 4))
            printf("[cellGcmSys] fifo segment: walker stalled in the next segment (get=0x%08X)%c",
                   s_fifo_getoff, 10);
    }
    vm_write32(ctx + 0x0, next);
    vm_write32(ctx + 0x8, next);
    vm_write32(ctx + 0x4, next + s_seg_size - 4);
}

/* Room for `bytes` more at the context's write head. On the segmented ring a
 * full segment is closed and the next one opened, as the title's own reserve
 * would; elsewhere this only checks, with the recycle slack. */
static int gcm_ctx_room(u32 ctx, u32 bytes)
{
    if (s_seg_size && ctx == s_gcm_context_ea) {
        if (vm_read32(ctx + 0x8) + bytes > vm_read32(ctx + 0x4)) gcm_fifo_next_segment(ctx);
        return vm_read32(ctx + 0x8) + bytes <= vm_read32(ctx + 0x4);
    }
    return vm_read32(ctx + 0x8) + bytes + GCM_RECYCLE_SLACK <= vm_read32(ctx + 0x4);
}

void cellGcm_fifo_recycle(u32 ctx_ea)
{
    if (!ctx_ea) return;
    if (s_seg_size && ctx_ea == s_gcm_context_ea) { gcm_fifo_next_segment(ctx_ea); return; }
    u32 begin   = vm_read32(ctx_ea + 0x0);
    u32 current = vm_read32(ctx_ea + 0x8);
    if (current <= begin) return;                       /* nothing to recycle */

    if (getenv("CELLMARK_BLINKDBG"))
        printf("[RECYCLE] ring wrap: current=0x%08X -> begin=0x%08X\n", current, begin);

    static int s_recdbg = -1;
    if (s_recdbg < 0) s_recdbg = getenv("GCM_RECDBG") ? 1 : 0;
    if (s_recdbg)
        fprintf(stderr, "[REC>] tid=%lu begin=%08X cur=%08X put=%08X get=%08X drained=%08X\n",
                GetCurrentThreadId(), begin, current,
                vm_read32(GCM_CONTROL_GUEST_ADDR + 0),
                vm_read32(GCM_CONTROL_GUEST_ADDR + 4),
                g_gcm_fifo_drained_ea);

    /* Do what the SDK's default command-buffer-full callback does: append a
     * JUMP-to-begin at the write head and move `put` to begin. The FIFO walker
     * consumes the tail, follows the jump, and idles at begin; then it's safe
     * for the guest to write from begin (that region was consumed long ago). */
    u32 io_begin = gcm_ea2io(begin);
    const u32 back_jumps0 = s_fifo_back_jumps;
    if (io_begin != 0xFFFFFFFFu) {
        vm_write32(current, 0x20000000u | io_begin);            /* JUMP begin  */
        /* The jump has to be in guest memory before `put` moves behind the
         * walker's `get`. Program order is not enough on arm64: the walker
         * may observe the new `put`, find `get` != `put`, and read the old
         * word at `current` before the jump lands there. */
        atomic_thread_fence(memory_order_release);
        vm_write32(GCM_CONTROL_GUEST_ADDR + 0, io_begin);        /* put = begin */
    }

    /* Wait (bounded ~2s) for the walker to consume the tail + take the jump so
     * no commands are lost; a stalled ticker degrades to dropped commands.
     * "Took the jump" is a backward JUMP counted after the one written above.
     * Comparing the drained EA with begin let the wait through at once when
     * the walker had not moved yet (drained starts at begin), and the title
     * then overwrote megabytes of commands the RSX had never read. */
    /* The bound is on the walker making no progress, not on the total wait: a
     * title that fills a 3 MB ring with hundreds of tiny frames at boot (God of
     * War HD) leaves a backlog the draw engine needs tens of seconds to execute,
     * and giving up after 2 s handed the title megabytes of commands to write
     * over. A walker that has stopped moving still ends the wait after 2 s, and
     * 60 s caps the whole thing. */
    int spins = 0, idle = 0;
    u32 last_get = s_fifo_getoff;
    s_fifo_recycle_waiting = 1;
    while (io_begin != 0xFFFFFFFFu && s_fifo_back_jumps == back_jumps0 &&
           idle < 2000 && spins < 60000) {
        Sleep(1); spins++;
        if (s_fifo_getoff != last_get) { last_get = s_fifo_getoff; idle = 0; }
        else idle++;
        if (s_recdbg && spins % 1000 == 0)
            fprintf(stderr, "[REC~] %d ms: walker get=%08X put=%08X back_jumps=%u\n",
                    spins, s_fifo_getoff, vm_read32(GCM_CONTROL_GUEST_ADDR + 0),
                    s_fifo_back_jumps);
    }
    if (s_fifo_back_jumps == back_jumps0 && io_begin != 0xFFFFFFFFu) {
        static int warned = 0;
        if (PS3_LOG_FIRST(warned, 4))
            printf("[cellGcmSys] fifo recycle: drain stalled (drained=0x%08X begin=0x%08X, %d ms)\n",
                   g_gcm_fifo_drained_ea, begin, spins);
    }

    vm_write32(ctx_ea + 0x8, begin);                    /* recycle ring to base */
    s_fifo_recycle_waiting = 0;                          /* current no longer reads end */

    if (s_recdbg)
        fprintf(stderr, "[REC<] tid=%lu cur-now=%08X put=%08X get=%08X drained=%08X spins=%d\n",
                GetCurrentThreadId(), vm_read32(ctx_ea + 0x8),
                vm_read32(GCM_CONTROL_GUEST_ADDR + 0),
                vm_read32(GCM_CONTROL_GUEST_ADDR + 4),
                g_gcm_fifo_drained_ea, spins);
}

/* A host that brings its backend up on another thread -- a frame clock that
 * opens the window while the title boots -- can register the draw engine after
 * the title has already called cellGcmSetDisplayBuffer. The engine then knows
 * no scanout, and every flip presents whatever surface happens to be bound:
 * Twisted Metal on Linux showed an offscreen target instead of its composited
 * display buffer. rsx_draw_engine_init calls this to catch up. */
void cellGcm_replay_display_buffers_to_engine(void)
{
    for (u32 i = 0; i < CELL_GCM_MAX_DISPLAY_BUFFER_NUM; i++)
        if (s_display_buffer_set[i])
            rsx_draw_engine_set_display_buffer(i, 0, s_display_buffers[i].offset,
                                               s_display_buffers[i].pitch,
                                               s_display_buffers[i].width,
                                               s_display_buffers[i].height);
}

/* NID: 0xDC09357E */
s32 cellGcmSetDisplayBuffer(u32 bufferId, u32 offset, u32 pitch,
                            u32 width, u32 height)
{
    printf("[cellGcmSys] SetDisplayBuffer(id=%u, offset=0x%X, pitch=%u, %ux%u)\n",
           bufferId, offset, pitch, width, height);

    if (bufferId >= CELL_GCM_MAX_DISPLAY_BUFFER_NUM)
        return CELL_GCM_ERROR_INVALID_VALUE;

    s_display_buffers[bufferId].offset = offset;
    s_display_buffers[bufferId].pitch  = pitch;
    s_display_buffers[bufferId].width  = width;
    s_display_buffers[bufferId].height = height;
    s_display_buffer_set[bufferId] = 1;

    /* Tell the live engine too, or it has no registered scanout to present and
     * falls back to whatever surface happens to be current. Display buffers are
     * always in RSX local memory (location 0). */
    if (rsx_draw_engine_enabled())
        rsx_draw_engine_set_display_buffer(bufferId, 0, offset, pitch, width, height);

    return CELL_OK;
}

/* The registered display buffers, for a renderer that started after the
 * title called cellGcmSetDisplayBuffer (the draw engine initialises on the
 * frame thread, later than A Crack in Time's boot-time registration, and
 * without them presented whichever surface was bound last). */
int cellGcm_display_buffer_info(u32 id, u32* offset, u32* pitch, u32* width, u32* height)
{
    if (id >= CELL_GCM_MAX_DISPLAY_BUFFER_NUM || !s_display_buffer_set[id]) return 0;
    *offset = s_display_buffers[id].offset; *pitch = s_display_buffers[id].pitch;
    *width = s_display_buffers[id].width;   *height = s_display_buffers[id].height;
    return 1;
}

/* Backend query (not a guest API): is this raw RSX offset a registered
 * display buffer? Used to split display draws (-> backbuffer) from
 * offscreen render-to-texture passes. */
int cellGcmOffsetIsDisplay(u32 offset)
{
    for (int i = 0; i < CELL_GCM_MAX_DISPLAY_BUFFER_NUM; i++)
        if (s_display_buffer_set[i] && s_display_buffers[i].offset == offset)
            return 1;
    return 0;
}

/* Backend query (not a guest API): the display buffer the current flip names,
 * as offset/pitch/size in RSX local memory. Backs the CPU-blit scanout
 * fallback -- a software-rendered title writes its display buffer straight
 * into guest VRAM and never records RSX work, so the D3D12 backend presents
 * the guest bytes directly. Returns 1 when a buffer is registered. */
int cellGcm_current_scanout(u32* offset, u32* pitch, u32* width, u32* height)
{
    const u32 id = s_current_display_buffer_id & 7u;
    if (!s_display_buffer_set[id])
        return 0;
    if (offset) *offset = s_display_buffers[id].offset;
    if (pitch)  *pitch  = s_display_buffers[id].pitch;
    if (width)  *width  = s_display_buffers[id].width;
    if (height) *height = s_display_buffers[id].height;
    return 1;
}

/* NID: 0xEAA52F23 */
/* How many display buffers the title has actually registered. cellResc needs
 * it to know how far to rotate its flip target; nothing else about the set is
 * anyone else's business, so this stays a count rather than exposing the array. */
u32 cellGcm_display_buffer_count(void)
{
    u32 n = 0;
    for (u32 i = 0; i < CELL_GCM_MAX_DISPLAY_BUFFER_NUM; i++)
        if (s_display_buffer_set[i]) n++;
    return n;
}

static s32 gcm_flip_request(u32 bufferId, int in_fifo)
{
    /* GCM_FLIPCOUNT=1: every flip, with a timestamp. FLIP_DBG caps at 20 lines,
     * which answers "did it ever flip?" and not "is it still flipping, and how
     * fast?" -- the question that matters when a title stops appearing on
     * screen. Virtua Fighter 5 does not use the in-FIFO 0xFEADxxxx flip word at
     * all (that counter stays at zero for the whole run); it flips through
     * cellGcmSetFlip, so this is where its frame rate actually is. */
    { static int dbg = -1;
      if (dbg < 0) dbg = getenv("GCM_FLIPCOUNT") ? 1 : 0;
      if (dbg) {
          extern unsigned long long ps3_ms_now(void);
          static unsigned long long n = 0, t0 = 0;
          unsigned long long now = ps3_ms_now();
          if (!t0) t0 = now;
          ++n;
          if (n <= 400ull || (n % 10ull) == 0)
              fprintf(stderr, "[flip] %llu at %llu ms%c", n, now - t0, 10);
      } }

    { static int _n=0, _fd=-1; if (_fd < 0) _fd = getenv("FLIP_DBG") ? 1 : 0;
      if (_fd && PS3_LOG_FIRST(_n, 20))
        fprintf(stderr, "[FLIP] SetFlipCommand(buf=%u) set=%d\n",
                bufferId, bufferId < CELL_GCM_MAX_DISPLAY_BUFFER_NUM ? s_display_buffer_set[bufferId] : -1); }
    if (bufferId >= CELL_GCM_MAX_DISPLAY_BUFFER_NUM)
        return CELL_GCM_ERROR_INVALID_VALUE;

    if (!s_display_buffer_set[bufferId])
        return CELL_GCM_ERROR_INVALID_VALUE;


    /* in_fifo: the flip sits in the command stream as a GCM_FLIP_MARKER, and
     * the drain does this half when it reaches it (see the 0xFEAD case). */
    if (!in_fifo) {
        gcm_set_current_display_buffer(bufferId);
        s_flip_pending = 1;   /* ticker: present BEFORE the next drain */
        s_flip_request_count++;
        s_flip_direct_pending = 1;
    }
    /* Flip requested but not yet shown: a subsequent cellGcmSetWaitFlip blocks
     * until the present thread's cellGcmTickFlip marks it done (vsync). */
    FLIP_LOCK();
    s_flip_status = CELL_GCM_FLIP_STATUS_WAITING;
    s_flip_req_seq++;
    FLIP_UNLOCK();
    s_last_flip_time = get_timestamp_ns();
    if (PS3_FT_ON()) { const uint64_t t = ps3_ft_now();
                       ps3_ft_span(PS3_FT_FLIP_REQ, 0, bufferId, (uint32_t)in_fifo, t, t); }

    /* Invoke via OPD resolution, not a raw call into guest code.
     *
     * On hardware this callback fires when the flip COMPLETES, at vsync --
     * which is what cellGcmTickFlip does. Calling it again here, at request
     * time, is a compatibility wart: some titles need the early edge, but a
     * title that issues its first flip while still initialising then runs its
     * handler against half-built state. Tokyo Jungle faults that way, in
     * func_001F2D3C, dereferencing a singleton it has not constructed yet.
     * GCM_FLIPCB_ONTICK=1 leaves the callback to the tick alone. */
    if (s_flip_handler_opd && g_ps3_guest_caller && !gcm_flipcb_on_tick_only())
        g_ps3_guest_caller(s_flip_handler_opd, 0, 0, 0, 0, 0, 0, 0, 0);  /* head 0 = primary display */

    return CELL_OK;
}

s32 cellGcmSetFlipCommand(u32 bufferId) { return gcm_flip_request(bufferId, 0); }

/* The real _cellGcmSetFlipCommand appends the flip to the command buffer, so
 * the RSX flips once it has executed everything queued before it. Firing it
 * at call time instead presented whatever the drain had reached by then --
 * and the title has not even flushed its frame's tail yet: The Simpsons Arcade
 * Game calls it with ctx->current ~2.4 KB past put, so frames showed without
 * their last draws (a dialog, a dimming overlay) for one flip. Write a marker
 * at ctx->current instead; the drain stops at it and fires the flip there,
 * exactly as it does for the 0xFEAD words a statically-linked libgcm emits.
 * Returns 0 when there is no room or ctx is not a mapped command buffer. */
static int gcm_flip_into_fifo(u32 ctx, u32 bufferId)
{
    if (!ctx || bufferId >= CELL_GCM_MAX_DISPLAY_BUFFER_NUM ||
        !s_display_buffer_set[bufferId]) return 0;
    /* Never near the end: those bytes are the title's reserve before its
     * ring wraps, and the recycle above keys on them. On a segmented ring a
     * full segment is closed first instead. */
    if (!gcm_ctx_room(ctx, 8)) return 0;
    const u32 end = vm_read32(ctx + 4), cur = vm_read32(ctx + 8);
    if (gcm_ea2io(cur) == 0xFFFFFFFFu) return 0;
    vm_write32(cur, GCM_FLIP_MARKER | bufferId);
    s_fifo_flips_queued++;
    /* Wrap here, on the guest thread, once the ring is nearly used -- what the
     * SDK's buffer-full callback does. Otherwise the drain thread recycles it
     * (see "recycled the title's own ring"), rewriting ctx->current and put
     * while the guest may be between advancing current and flushing: put
     * then lands on begin, the guest's closing fence is never executed, and
     * it spins on `ref` for good. Safe when the walker has left the head of
     * the ring well behind, which is the region the guest writes next.
     *
     * Only for a ring the runtime owns, i.e. one whose buffer-full callback is
     * still the runtime's (cellGcmSetupContext installs it). A title with its
     * own callback manages its own buffers, and its context need not be a ring
     * at all: Killzone 3 flips on a 0x30000-byte draw context whose `end`
     * moves down as it allocates from the top, so it always looks nearly full.
     * Rewinding it to `begin` in mid-frame cut the frame short, dropping the
     * fence release in its tail, and the title then waited for it forever. */
    const u32 begin = vm_read32(ctx), io_begin = gcm_ea2io(begin);
    const u32 cb_opd = vm_read32(ctx + 0xC);
    const int runtime_ring = cb_opd && vm_read32(cb_opd) == GCM_FIFO_CALLBACK_SENTINEL_EA;
    if (runtime_ring && !s_seg_size && end - (cur + 4) < GCM_FLIP_WRAP_BYTES && io_begin != 0xFFFFFFFFu &&
        s_fifo_getoff >= io_begin + GCM_RECYCLE_MARGIN) {
        vm_write32(cur + 4, 0x20000000u | io_begin);   /* JUMP -> begin */
        vm_write32(ctx + 8, begin);
        return 1;
    }
    vm_write32(ctx + 8, cur + 4);
    return 1;
}

/* cellGcmSetFlip(context, buffer_id) — immediate flip request. PSL1GHT's
 * gcmSetFlip import (NID 0xDC09357E) lands here; without it vkcube's flip was
 * a no-op, GetFlipStatus never cleared, and init timed out into exit(-1). */
s32 cellGcmSetFlip(void* context, u32 bufferId)
{
    (void)context;   /* command context — flip is immediate in HLE */
    return cellGcmSetFlipCommand(bufferId);
}

/* NID: 0xD01B570F */
s32 cellGcmSetFlipCommandWithWaitLabel(u32 bufferId, u32 labelIndex, u32 labelValue)
{
    if (labelIndex >= CELL_GCM_MAX_LABEL_COUNT)
        return CELL_GCM_ERROR_INVALID_VALUE;

    /* Wait until the label reaches the expected value (instant in HLE). Labels
     * live in guest memory (see cellGcmGetLabelAddress) so the game can poll. */
    vm_write32(GCM_LABEL_GUEST_BASE + labelIndex * GCM_LABEL_STRIDE, labelValue);

    return cellGcmSetFlipCommand(bufferId);
}

/* NID: 0xA2478CA3 */
s32 cellGcmSetPrepareFlip(void* ctx, u32 bufferId)
{
    (void)ctx;  /* command buffer context -- not used in HLE */

    if (bufferId >= CELL_GCM_MAX_DISPLAY_BUFFER_NUM)
        return CELL_GCM_ERROR_INVALID_VALUE;

    if (!s_display_buffer_set[bufferId])
        return CELL_GCM_ERROR_INVALID_VALUE;

    printf("[cellGcmSys] SetPrepareFlip(bufferId=%u)\n", bufferId);

    gcm_set_current_display_buffer(bufferId);
    s_flip_status = CELL_GCM_FLIP_STATUS_DONE;
    s_flip_request_count++;
    s_last_flip_time = get_timestamp_ns();

    /* Invoke the guest flip handler via OPD resolution -- s_flip_handler holds
     * the raw guest OPD (e.g. 0x530D70); calling it as a host function pointer
     * jumps into guest code and crashes. See cellGcmSetFlipCommand for why
     * GCM_FLIPCB_ONTICK exists. */
    if (s_flip_handler_opd && g_ps3_guest_caller && !gcm_flipcb_on_tick_only())
        g_ps3_guest_caller(s_flip_handler_opd, 0, 0, 0, 0, 0, 0, 0, 0);

    return CELL_OK;
}

/* NID: 0x1BFAB6EE */
CellGcmDisplayInfo* cellGcmGetDisplayBufferByFlipIndex(u32 index)
{
    u32 id = index % CELL_GCM_MAX_DISPLAY_BUFFER_NUM;
    return &s_display_buffers[id];
}

/* NID: 0x8BADE8BE */
u32 cellGcmGetCurrentDisplayBufferId(void)
{
    return s_current_display_buffer_id;
}

/* NID: 0xD9B7653E */
void cellGcmSetFlipHandler(CellGcmFlipHandler handler)
{
    /* `handler` is a guest OPD address — store as such and remember
     * the legacy host-typed value too for any callers still using
     * the old API style. Real dispatch goes through
     * cellGcmDispatchVBlank()/DispatchFlip() via g_ps3_guest_caller. */
    printf("[cellGcmSys] SetFlipHandler(opd=0x%08X)\n", (unsigned)(size_t)handler);
    s_flip_handler_opd = (u32)(size_t)handler;
    s_flip_handler = handler;
    { u32 c = s_flip_handler_opd ? vm_read32(s_flip_handler_opd) : 0; if (c) s_flip_handler_code = c; }
    gcm_update_handler_mask();
}

/* NID: 0xA547ADDE */
void cellGcmSetVBlankHandler(CellGcmVBlankHandler handler)
{
    printf("[cellGcmSys] SetVBlankHandler(opd=0x%08X)\n", (unsigned)(size_t)handler);
    s_vblank_handler_opd = (u32)(size_t)handler;
    s_vblank_handler = handler;
    { u32 c = s_vblank_handler_opd ? vm_read32(s_vblank_handler_opd) : 0; if (c) s_vblank_handler_code = c; }
    gcm_update_handler_mask();
}

/* NID: 0xF9BFCDA3 */
void cellGcmSetSecondVHandler(CellGcmSecondVHandler handler)
{
    printf("[cellGcmSys] SetSecondVHandler(opd=0x%08X)\n", (unsigned)(size_t)handler);
    s_second_v_handler_opd = (u32)(size_t)handler;
    s_second_v_handler = handler;
}

/* NID: 0x0B4B62D5 */
void cellGcmSetUserHandler(CellGcmUserHandler handler)
{
    printf("[cellGcmSys] SetUserHandler(opd=0x%08X)\n", (unsigned)(size_t)handler);
    s_user_handler_opd = (u32)(size_t)handler;
    s_user_handler = handler;
    gcm_update_handler_mask();
}

/* NID: 0x21AC3697 */
u64 cellGcmGetLastFlipTime(void)
{
    return s_last_flip_time;
}

/* ---------------------------------------------------------------------------
 * Address translation / IO mapping
 * -----------------------------------------------------------------------*/

/* NID: 0x0E6B0DFF */
/* Mirror the host tables into the guest window the title will index. */
static void gcm_publish_offset_tables(void)
{
    for (u32 i = 0; i < GCM_OFFSET_TABLE_PAGES; i++) {
        vm_write16(GCM_OFFSET_TABLE_IO_ADDR + i * 2, s_io_address_table[i]);
        vm_write16(GCM_OFFSET_TABLE_EA_ADDR + i * 2, s_ea_address_table[i]);
    }
    s_offset_tables_published = 1;   /* from here on, gcm_mirror_offset_entry */
}

s32 cellGcmGetOffsetTable(CellGcmOffsetTable* table)
{
    u32 ea = (u32)(uintptr_t)table;
    if (!ea)
        return CELL_GCM_ERROR_INVALID_VALUE;

    gcm_publish_offset_tables();

    /* The guest struct is two 4-byte EAs, not two host pointers. */
    vm_write32(ea + 0, GCM_OFFSET_TABLE_IO_ADDR);
    vm_write32(ea + 4, GCM_OFFSET_TABLE_EA_ADDR);
    return CELL_OK;
}

/* NID: 0xDB769B32 */
static u32 gcm_io_alloc(u32 size);   /* defined below */

s32 cellGcmAddressToOffset(u32 address, u32* offset)
{
    /* `offset` is a GUEST address; write big-endian via vm_write32. */
    uint32_t off_ea = (uint32_t)(uintptr_t)offset;
    if (!off_ea)
        return CELL_GCM_ERROR_INVALID_VALUE;
    /* A2O_DBG=<N>: the EA->offset conversions a title asks for. A texture bound
     * at an offset nothing ever writes usually means the offset came from an EA
     * in a space we classified wrongly, and that is only visible here. */
    { static int cap = -1, k = 0;
      if (cap < 0) { const char* e = getenv("A2O_DBG"); cap = e ? atoi(e) : 0; }
      if (cap && k < cap) { k++;
        u32 nz = 0;
        for (u32 i = 0; i < 0x400u; i += 13) if (vm_base && vm_base[address + i]) nz++;
        printf("[A2O] ea=0x%08X  (first 1KB nonzero=%u/79)\n", address, nz); } }

    /* Local memory: offset = address - localBase. Record the offset page as
     * LOCAL-derived so cellGcmResolveOffset can disambiguate it from an IO
     * (main-memory) offset with the same page number -- the two offset spaces
     * overlap, and a title with a large IO region (gcm/cube: 16MB) otherwise
     * gets its VRAM vertex/texture/FP reads resolved into the empty command
     * buffer. */
    if (address >= s_config.localAddress &&
        address < s_config.localAddress + s_config.localSize) {
        u32 loff = address - s_config.localAddress;
        /* Written only when it changes: this runs for every local address a
         * title converts (God of War HD: tens of thousands a second), and a
         * store of the same byte still takes the line from the drain thread,
         * which reads it in cellGcmResolveLocated. */
        if ((loff >> 20) < sizeof(s_local_offset_page) && !s_local_offset_page[loff >> 20])
            s_local_offset_page[loff >> 20] = 1;
        vm_write32(off_ea, loff);
        return CELL_OK;
    }

    /* IO-mapped main memory: consult offset table */
    u32 page = address >> 20;
    if (page < 65536 && s_io_address_table[page] != 0xFFFF) {
        u32 io_page = s_io_address_table[page];
        vm_write32(off_ea, (io_page << 20) | (address & 0xFFFFF));
        return CELL_OK;
    }

    /* Legacy fallback for initial IO region */
    if (s_config.ioAddress != 0 && address >= s_config.ioAddress &&
        address < s_config.ioAddress + s_config.ioSize) {
        vm_write32(off_ea, address - s_config.ioAddress);
        return CELL_OK;
    }

    /* Auto-map unmapped main memory. On real hardware PSL1GHT pre-maps its
     * whole RSX heap in gcmInitBody, so its libraries never call MapMainMemory
     * before handing an EA to the RSX (Tiny3D's command ring lives in an
     * sys_mmapper region). Mirror that by mapping the 1MB page on first use.
     *
     * The bound used to be a flat `< 0x40000000`, which is not a description of
     * anything -- RSX local memory is already handled at the top of this
     * function against its real base, and the raw-SPU window at 0x30000000 sits
     * *below* the old bound, so it was not keeping that out either. What it did
     * do was exclude titles whose RSX-visible heap lives high: Virtua Fighter 5
     * maps 0x4A900000..0x4B400000 and then hands us 0x4B400040, which fell past
     * 0x40000000, skipped the auto-map, and failed -- 976 times a boot, leaving
     * the title with no offsets to draw with (20 draws in five minutes).
     *
     * So the test is now what it always meant: anything below RSX local memory
     * is main memory. Local is checked first and returns above, so reaching
     * here with an address under localAddress means an unmapped main-memory
     * page, which is exactly the case this fallback exists for. */
    /* NULL is not a buffer. Auto-mapping it costs an IO page and, worse, hands
     * the title a real-looking offset for guest address 0 -- so an EA the title
     * computed as NULL (a failed allocation, an out-param it never filled)
     * silently becomes a valid RSX offset instead of an error it could notice.
     * The Orange Box's chooser asks for exactly this, and the page it burned was
     * the one the following cellGcmMapMainMemory would otherwise have taken. */
    if (address < 0x100000u) {
        printf("[cellGcmSys] AddressToOffset REFUSED: ea 0x%08X is not a mappable "
               "address (page 0)\n", address);
        vm_write32(off_ea, 0);
        return CELL_GCM_ERROR_INVALID_VALUE;
    }

    u32 auto_map_limit = s_config.localAddress ? s_config.localAddress : 0x40000000u;
    if (address < auto_map_limit && s_gcm_initialized) {
        u32 ea_page = address & ~0xFFFFFu;
        u32 io      = gcm_io_alloc(0x100000u);
        if (io == 0xFFFFFFFFu) {
            printf("[cellGcmSys] AddressToOffset: no free IO page to auto-map ea 0x%08X\n", address);
            vm_write32(off_ea, 0);
            return CELL_GCM_ERROR_FAILURE;
        }
        populate_offset_table(ea_page, io, 0x100000u);
        /* Record it in the mapping list too, not just the offset table.
         *
         * These are two different structures answering two different questions,
         * and only the offset table was being filled in. The FIFO walker
         * resolves io -> ea through the MAPPING LIST (find_io_mapping_by_io),
         * so an auto-mapped range was invisible to it: a JUMP into one reported
         * "no IO mapping", the walker resynced straight to put, and every fence
         * in the skipped range was lost -- which strands a title spinning on
         * ctrl->ref with no way to see why. Both paths have to agree about what
         * is mapped. */
        IoMapping* m = find_free_mapping();
        if (m) {
            m->ea = ea_page; m->io = io; m->size = 0x100000u; m->active = 1;
            s_io_mapping_count++;
        } else {
            printf("[cellGcmSys] WARNING: auto-map has no free IO mapping slot; "
                   "the FIFO will not be able to walk io 0x%08X\n", io);
        }
        printf("[cellGcmSys] AddressToOffset: auto-mapped ea 0x%08X -> io 0x%08X\n",
               ea_page, io);
        vm_write32(off_ea, io | (address & 0xFFFFFu));
        return CELL_OK;
    }

    printf("[cellGcmSys] WARNING: AddressToOffset failed for 0x%08X\n", address);
    vm_write32(off_ea, 0);
    { static int _d = -1; if (_d < 0) _d = getenv("A2O_FAILDBG") ? 1 : 0;
      if (_d) { static int _n = 0; if (PS3_LOG_FIRST(_n, 12))
          fprintf(stderr, "[A2O] FAILED ea=0x%08X (not in local or IO space)%c",
                  address, 10); } }
    return CELL_GCM_ERROR_FAILURE;
}

/* IO-offset space allocator for main-memory mappings. It never hands out a
 * page that is mapped, the Init command-buffer region included: handing out io
 * 0 (the old s_local_mem_allocated bump, which begins at 0) remapped the FIFO's
 * own io page -- demosaic's cellGcmMapMainMemory(sys heap) got offset 0,
 * io2ea(0) then resolved into its heap (all zeros) and the RSX walker consumed
 * every frame's commands as no-ops (no draws, label fence never written, guest
 * waited forever). */
/* First fit over the IO -> EA table: the lowest run of 1MB IO pages that no
 * mapping holds. A bump pointer kept across cellGcmInit (Init wipes the tables
 * and claims io 0..ioSize itself) handed a later map IO pages inside the Init
 * window: a title that maps 2MB before Init left the pointer at 0x300000, and
 * its next map took io 0x300000 onwards, on top of the window. Command buffers
 * in that part of its IO heap then resolved into the other mapping, the FIFO
 * walker read zeros and resynced, and a frame's commands were lost. Searching
 * the table cannot hand out a page that is in use.
 * Returns 0xFFFFFFFF when no run is free. */
#define GCM_IO_PAGES 256u   /* the RSX's 256MB IO window (cellGcmGetMaxIoMapSize) */
static u32 gcm_io_alloc(u32 size)
{
    const u32 need = (size + 0xFFFFFu) >> 20;
    u32 run = 0;
    for (u32 p = 1; p < GCM_IO_PAGES && need; p++) {   /* io 0 is the FIFO's own page */
        run = (s_ea_address_table[p] == 0xFFFF) ? run + 1 : 0;
        if (run == need) return (p + 1 - need) << 20;
    }
    return 0xFFFFFFFFu;
}

/* NID: 0x2A6FBA9C */
s32 cellGcmMapMainMemory(u32 ea, u32 size, u32* offset)
{
    /* Log the REQUEST before validating it. Every rejection below used to
     * happen before the only printf in this function, so a title whose
     * mapping we refused looked -- in the log -- like a title that never asked.
     * Virtua Fighter 5 then fails cellGcmAddressToOffset ~976 times a boot for
     * addresses immediately past the region it did get, draws 20 times instead
     * of thousands, and never flips; the refusal that would explain it was
     * invisible. Same lesson as the savedata early returns. */
    printf("[cellGcmSys] MapMainMemory(ea=0x%08X, size=0x%X)\n", ea, size);

    if (!offset) {
        printf("[cellGcmSys] MapMainMemory REFUSED: offset out-param is NULL\n");
        return CELL_GCM_ERROR_INVALID_VALUE;
    }
    /* Size and EA must both be 1MB aligned. */
    if (size == 0 || (size & 0xFFFFF) != 0) {
        printf("[cellGcmSys] MapMainMemory REFUSED: size 0x%X is not a non-zero multiple of 1MB\n", size);
        return CELL_GCM_ERROR_INVALID_ALIGNMENT;
    }
    if ((ea & 0xFFFFF) != 0) {
        printf("[cellGcmSys] MapMainMemory REFUSED: ea 0x%08X is not 1MB aligned\n", ea);
        return CELL_GCM_ERROR_INVALID_ALIGNMENT;
    }

    /* Before cellGcmInit there is no IO page table to map into (the reference
     * emulator returns NO_IO_PAGE_TABLE here too). Accepting the map only for
     * Init to wipe it left the title holding an offset that Init then gave to
     * its own window. */
    if (!s_gcm_initialized) {
        printf("[cellGcmSys] MapMainMemory REFUSED: cellGcmInit has not run (no IO page table)\n");
        return CELL_GCM_ERROR_NO_IO_PAGE_TABLE;
    }

    /* A free slot first, then the IO region: allocating the region before
     * the slot check leaked IO space on every refused call. */
    IoMapping* mapping = find_free_mapping();
    if (!mapping) {
        printf("[cellGcmSys] WARNING: no free IO mapping slots\n");
        return CELL_GCM_ERROR_FAILURE;
    }

    u32 io_offset = gcm_io_alloc(size);
    if (io_offset == 0xFFFFFFFFu) {
        printf("[cellGcmSys] MapMainMemory REFUSED: no free run of 0x%X bytes of IO space\n", size);
        return CELL_GCM_ERROR_NO_IO_PAGE_TABLE;
    }
    printf("[cellGcmSys] MapMainMemory -> io 0x%08X\n", io_offset);

    mapping->ea     = ea;
    mapping->io     = io_offset;
    mapping->size   = size;
    mapping->active = 1;
    s_io_mapping_count++;

    populate_offset_table(ea, io_offset, size);

    vm_write32((uint32_t)(uintptr_t)offset, io_offset);   /* guest out-param */
    return CELL_OK;
}

/* NID: 0x5A41C10F */
s32 cellGcmMapEaIoAddress(u32 ea, u32 io, u32 size)
{
    /* Logged before validation, and every failure path named -- same reason as
     * cellGcmMapMainMemory above. Two of these returned silently AFTER the log
     * line as well, so even a call that got that far could vanish. */
    printf("[cellGcmSys] MapEaIoAddress(ea=0x%08X, io=0x%08X, size=0x%X)\n", ea, io, size);

    if ((ea & 0xFFFFF) != 0 || (io & 0xFFFFF) != 0) {
        printf("[cellGcmSys] MapEaIoAddress REFUSED: ea 0x%08X / io 0x%08X not 1MB aligned\n", ea, io);
        return CELL_GCM_ERROR_INVALID_ALIGNMENT;
    }
    if (size == 0 || (size & 0xFFFFF) != 0) {
        printf("[cellGcmSys] MapEaIoAddress REFUSED: size 0x%X is not a non-zero multiple of 1MB\n", size);
        return CELL_GCM_ERROR_INVALID_ALIGNMENT;
    }
    if (find_mapping_by_ea(ea) != NULL) {
        printf("[cellGcmSys] MapEaIoAddress REFUSED: ea 0x%08X is already mapped\n", ea);
        return CELL_GCM_ERROR_ADDRESS_OVERWRAP;
    }

    IoMapping* mapping = find_free_mapping();
    if (!mapping) {
        printf("[cellGcmSys] MapEaIoAddress REFUSED: no free IO mapping slots\n");
        return CELL_GCM_ERROR_FAILURE;
    }

    mapping->ea     = ea;
    mapping->io     = io;
    mapping->size   = size;
    mapping->active = 1;
    s_io_mapping_count++;

    populate_offset_table(ea, io, size);

    return CELL_OK;
}

/* NID: 0x626E8518 */
s32 cellGcmMapEaIoAddressWithFlags(u32 ea, u32 io, u32 size, u32 flags)
{
    /* RPCS3 cellGcmSys.cpp accepts exactly STRICT_ORDERING (not an arbitrary
     * bit mask). The software FIFO already reads shared guest memory in FIFO
     * order after its acquire fence; there is no relaxed DMA mapping path to
     * select here. Preserve that path rather than pretending to enable a new
     * ordering mode by storing an unused flag. */
    if (flags != CELL_GCM_IOMAP_FLAG_STRICT_ORDERING)
        return CELL_GCM_ERROR_INVALID_VALUE;
    if ((ea | io | size) & 0xFFFFFu || !size)
        return CELL_GCM_ERROR_INVALID_ALIGNMENT;
    const u64 ea_end = (u64)ea + size;
    const u64 io_end = (u64)io + size;
    /* The HLE models the standard 256 MiB RSX IO aperture. Widen sums before
     * checking bounds so wrapping inputs cannot publish aliases at page 0. */
    if (ea_end > 0x100000000ull || io_end > 0x10000000ull)
        return CELL_GCM_ERROR_INVALID_VALUE;
    /* The legacy mapper checks only an identical EA base. Preflight complete
     * intervals on both sides so a rejected flagged map changes neither the
     * mapping list nor either direction of the translation table. */
    for (int i = 0; i < CELL_GCM_MAX_IO_MAPPINGS; i++) {
        const IoMapping* m = &s_io_mappings[i];
        if (m->active &&
            (((u64)ea < (u64)m->ea + m->size && ea_end > m->ea) ||
             ((u64)io < (u64)m->io + m->size && io_end > m->io)))
            return CELL_GCM_ERROR_ADDRESS_OVERWRAP;
    }
    return cellGcmMapEaIoAddress(ea, io, size);
}

/* NID: 0xDB23E867 (disambiguation by context) */
s32 cellGcmUnmapEaIoAddress(u32 ea)
{
    IoMapping* mapping = find_mapping_by_ea(ea);
    if (!mapping)
        return CELL_GCM_ERROR_FAILURE;

    printf("[cellGcmSys] UnmapEaIoAddress(ea=0x%08X)\n", ea);

    clear_offset_table(mapping->ea, mapping->io, mapping->size);
    mapping->active = 0;
    s_io_mapping_count--;

    return CELL_OK;
}

/* NID: 0x3B9BD5BD */
s32 cellGcmUnmapIoAddress(u32 io)
{
    IoMapping* mapping = find_mapping_by_io(io);
    if (!mapping)
        return CELL_GCM_ERROR_FAILURE;

    printf("[cellGcmSys] UnmapIoAddress(io=0x%08X)\n", io);

    clear_offset_table(mapping->ea, mapping->io, mapping->size);
    mapping->active = 0;
    s_io_mapping_count--;

    return CELL_OK;
}

/* NID: 0xC47D0812 */
s32 cellGcmIoOffsetToAddress(u32 ioOffset, u32* ea)
{
    uint32_t ea_ea = (uint32_t)(uintptr_t)ea;   /* guest out-param */
    if (!ea_ea)
        return CELL_GCM_ERROR_INVALID_VALUE;

    u32 page = ioOffset >> 20;
    if (page < 65536 && s_ea_address_table[page] != 0xFFFF) {
        u32 ea_page = s_ea_address_table[page];
        vm_write32(ea_ea, (ea_page << 20) | (ioOffset & 0xFFFFF));
        return CELL_OK;
    }

    printf("[cellGcmSys] WARNING: IoOffsetToAddress failed for 0x%08X\n", ioOffset);
    vm_write32(ea_ea, 0);
    return CELL_GCM_ERROR_FAILURE;
}

/* Resolve an RSX FIFO offset (from a vertex-array / texture / surface method)
 * to a guest effective address the backend can read via vm_base + addr.
 *
 * An RSX offset refers to either IO-mapped *main* memory or *local* video
 * memory, distinguished on hardware by a per-object location bit that the
 * command stream no longer carries by the time the backend sees it. Resolve by
 * table: if the offset's 1MB page is IO-mapped, it's main memory; otherwise it
 * is local video memory (localAddress + offset). IO mappings are sparse (the
 * command/IO window is a few MB) while local objects sit high in the local
 * heap, so this disambiguates every real case — only offsets inside the small
 * IO window are treated as main. */
u32 cellGcmResolveOffset(u32 offset)
{
    u32 page = offset >> 20;
    /* A page the guest derived from a LOCAL EA resolves to VRAM even when the
     * IO table also covers that page number (overlapping offset spaces). */
    if (page < sizeof(s_local_offset_page) && s_local_offset_page[page])
        return s_config.localAddress + offset;
    if (page < 65536) {
        u16 ea_page = s_ea_address_table[page];
        if (ea_page != 0 && ea_page != 0xFFFF)
            return ((u32)ea_page << 20) | (offset & 0xFFFFF);
    }
    return s_config.localAddress + offset;
}

/* IO-table-first resolve: skip the local-page shortcut and ask the IO offset
 * table, falling back to VRAM only if the page is unmapped. cellGcmResolveOffset
 * prefers local for any page the guest ever derived from a local EA, which is
 * right for a title that really does keep the data in VRAM but wrong for one
 * that builds its textures in main memory on pages whose numbers happen to
 * collide. Returns 0 when the IO table has no mapping, so a caller can tell
 * "not IO-mapped" from "IO-mapped at 0". */
u32 cellGcmResolveIO(u32 offset)
{
    u32 page = offset >> 20;
    if (page < 65536) {
        u16 ea_page = s_ea_address_table[page];
        if (ea_page != 0 && ea_page != 0xFFFF)
            return ((u32)ea_page << 20) | (offset & 0xFFFFF);
    }
    return 0;
}

/* Location-aware resolve. RSX offsets are TWO overlapping number spaces --
 * LOCAL (VRAM, ea = localAddress + offset) and MAIN (IO-mapped, via the
 * offset table). cellGcmResolveOffset guesses table-first, which breaks when
 * a title's IO region is large enough to cover the same page numbers as its
 * local allocations (gcm/cube: ioSize 16MB, FP ucode at local 0xB90000 --
 * table hit returned the empty command-buffer EA instead of VRAM). Callers
 * that KNOW the location (texture format bits, SET_SHADER_PROGRAM bits) must
 * use this. `local` != 0 -> local memory.
 *
 * A MAIN offset asks the IO table first. cellGcmResolveOffset would send it
 * to VRAM whenever the guest once derived a local offset in the same 1 MB
 * page number, and a title with both a large IO map and a full VRAM has
 * many such pages: Twisted Metal's menu fragment programs at IO 0x08B96040
 * and 0x0F75E800 and a G-buffer texture at IO 0x02A1F380 were read out of
 * VRAM -- texture bytes that decode as a NOP program, so the menu's UI drew
 * transparent black. An offset the IO table does not map keeps the old
 * guess. */
u32 cellGcmResolveLocated(int local, u32 offset)
{
    if (local)
        return s_config.localAddress + offset;
    const u32 ea = cellGcmResolveIO(offset);
    return ea ? ea : cellGcmResolveOffset(offset);
}

/* ---------------------------------------------------------------------------
 * Label / report / timestamp
 * -----------------------------------------------------------------------*/

/* NID: 0xF80196C1 */
u32* cellGcmGetLabelAddress(u8 index)
{
    if (index >= CELL_GCM_MAX_LABEL_COUNT) {
        printf("[cellGcmSys] WARNING: GetLabelAddress index %u out of range\n", index);
        return NULL;
    }
    { static int n = 0; if (n++ < 32)   /* TEMP */
        fprintf(stderr, "[cellGcmSys] GetLabelAddress(0x%X) -> 0x%08X\n", index,
                GCM_LABEL_GUEST_BASE + (u32)index * GCM_LABEL_STRIDE); }
    return (u32*)(uintptr_t)(GCM_LABEL_GUEST_BASE + (u32)index * GCM_LABEL_STRIDE);
}

/* NID: 0x8572ADE4 */
CellGcmReportData* cellGcmGetReportDataAddress(u32 index)
{
    if (index >= CELL_GCM_MAX_REPORT_COUNT) {
        printf("[cellGcmSys] WARNING: GetReportDataAddress index %u out of range\n", index);
        return NULL;
    }
    return &s_report_data[index];
}

/* NID: 0x97FC4B73 */
/* NID: 0x99D397AC. The value NV4097_GET_REPORT stored at this index (the
 * walker fills it). Unregistered, every call returned a faked 0. */
u32 cellGcmGetReport(u32 type, u32 index)
{
    { static unsigned n = 0;   /* unsigned: the periodic line keeps counting, and wrapping is defined */
      if (n++ < 8 || (n % 2000) == 0) printf("[cellGcmSys] GetReport(type=%u, index=%u) -> %u%c", type, index,
                          index < CELL_GCM_MAX_REPORT_COUNT ? s_report_data[index].value : 0u, 10); }
    if (index >= CELL_GCM_MAX_REPORT_COUNT) return 0;
    return s_report_data[index].value;
}

u64 cellGcmGetTimeStamp(u32 index)
{
    if (index >= CELL_GCM_MAX_REPORT_COUNT)
        return 0;

    /*
     * On real hardware this reads the RSX timestamp for a given report index.
     * We return the host timestamp in nanoseconds as a reasonable approximation.
     */
    s_report_data[index].timestamp = get_timestamp_ns();
    return s_report_data[index].timestamp;
}

/* ---------------------------------------------------------------------------
 * Tile / Zcull configuration
 * -----------------------------------------------------------------------*/

/* NID: 0x0B4B62D5 */
s32 cellGcmSetTile(u8 index, u8 location, u32 offset, u32 size,
                   u32 pitch, u8 comp, u16 base, u8 bank)
{
    if (index >= CELL_GCM_MAX_TILE_COUNT)
        return CELL_GCM_ERROR_INVALID_VALUE;

    if (ps3_log_verbose())
        printf("[cellGcmSys] SetTile(index=%u, loc=%u, offset=0x%X, size=0x%X, pitch=%u)\n",
               index, location, offset, size, pitch);

    s_tiles[index].offset = offset;
    s_tiles[index].size   = size;
    s_tiles[index].pitch  = pitch;
    s_tiles[index].format = comp;
    s_tiles[index].base   = base;
    s_tiles[index].bank   = bank;
    /* SetTile binds too (as it does on RPCS3), so a
     * title that never calls BindTile still has its tiles in force. */
    s_tiles[index].bound  = pitch > 0;

    /* Build tile register value (simplified) */
    s_tiles[index].tile  = (location << 0) | (pitch << 8);
    s_tiles[index].limit = offset + size - 1;
    gcm_tile_publish(index);

    return CELL_OK;
}

/* NID: 0x06EDEA25 */
s32 cellGcmSetZcull(u8 index, u32 offset, u32 width, u32 height,
                    u32 cullStart, u32 zFormat, u32 aaFormat,
                    u32 zcullDir, u32 zcullFormat,
                    u32 sFunc, u32 sRef, u32 sMask)
{
    if (index >= CELL_GCM_MAX_ZCULL_COUNT)
        return CELL_GCM_ERROR_INVALID_VALUE;

    if (ps3_log_verbose())
        printf("[cellGcmSys] SetZcull(index=%u, offset=0x%X, %ux%u)\n",
               index, offset, width, height);

    s_zcull[index].offset      = offset;
    s_zcull[index].width       = width;
    s_zcull[index].height      = height;
    s_zcull[index].cullStart   = cullStart;
    s_zcull[index].zFormat     = zFormat;
    s_zcull[index].aaFormat    = aaFormat;
    s_zcull[index].zcullDir    = zcullDir;
    s_zcull[index].zcullFormat = zcullFormat;
    s_zcull[index].sFunc       = sFunc;
    s_zcull[index].sRef        = sRef;
    s_zcull[index].sMask       = sMask;
    s_zcull[index].bound       = 0;

    return CELL_OK;
}

/* NID: 0x2BB1F1E5 */
s32 cellGcmBindTile(u8 index)
{
    if (index >= CELL_GCM_MAX_TILE_COUNT)
        return CELL_GCM_ERROR_INVALID_VALUE;

    if (ps3_log_verbose()) printf("[cellGcmSys] BindTile(index=%u)\n", index);
    s_tiles[index].bound = 1;
    gcm_tile_publish(index);
    return CELL_OK;
}

/* NID: 0x1F61F9D3 */
s32 cellGcmBindZcull(u8 index)
{
    if (index >= CELL_GCM_MAX_ZCULL_COUNT)
        return CELL_GCM_ERROR_INVALID_VALUE;

    if (ps3_log_verbose()) printf("[cellGcmSys] BindZcull(index=%u)\n", index);
    s_zcull[index].bound = 1;
    return CELL_OK;
}

/* NID: 0x75843042 */
s32 cellGcmUnbindTile(u8 index)
{
    if (index >= CELL_GCM_MAX_TILE_COUNT)
        return CELL_GCM_ERROR_INVALID_VALUE;

    if (ps3_log_verbose()) printf("[cellGcmSys] UnbindTile(index=%u)\n", index);
    s_tiles[index].bound = 0;
    gcm_tile_publish(index);
    return CELL_OK;
}

/* NID: 0xA093BE1C */
s32 cellGcmUnbindZcull(u8 index)
{
    if (index >= CELL_GCM_MAX_ZCULL_COUNT)
        return CELL_GCM_ERROR_INVALID_VALUE;

    if (ps3_log_verbose()) printf("[cellGcmSys] UnbindZcull(index=%u)\n", index);
    s_zcull[index].bound = 0;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Misc
 * -----------------------------------------------------------------------*/

/* NID: 0x107BF789
 * SDK prototype (cell/gcm.h): uint32_t cellGcmGetTiledPitchSize(const uint32_t size)
 * -- returns the pitch BY VALUE in r3 (no out-pointer!). The old signature here
 * took (size, u32* pitch-out) and returned a status code, so every caller got 0
 * / an error code as its "pitch" -- gcm/cube's `bne` on the result then skipped
 * its entire config+framebuffer-alloc block (GetConfiguration never ran, local
 * memory base stayed 0, AddressToOffset(0) auto-mapped a bogus IO alias, and the
 * FIFO teleported into it). Returns 0 only for size > max, like hardware. */
u32 cellGcmGetTiledPitchSize(u32 size)
{
    u32 r = 0;
    /* Smallest valid tiled pitch >= size (RSX supports only specific pitches). */
    if (size) {
        for (int i = 0; i < s_valid_pitch_count; i++) {
            if (s_valid_pitches[i] >= size) { r = s_valid_pitches[i]; break; }
        }
    }
    { static int _n=0; if (PS3_LOG_FIRST(_n, 4)) fprintf(stderr, "[cellGcmSys] GetTiledPitchSize(0x%X) -> 0x%X\n", size, r); }
    return r;
}

/* NID: 0xBC982946 */
void cellGcmSetDebugOutputLevel(u32 level)
{
    printf("[cellGcmSys] SetDebugOutputLevel(level=%u)\n", level);
    s_debug_level = level;
}

/* ---------------------------------------------------------------------------
 * Additional functions needed by Tokyo Jungle
 * -----------------------------------------------------------------------*/

/* Notify data area — similar to report data, 16 bytes per slot */

/* Notify data lives in the IO page 0xF1 (IO 0x0F100000 + index * 0x40), the
 * page NV4097_NOTIFY writes {timestamp, 0} into. This returned a HOST pointer,
 * so the guest wrote its "pending" flags through a truncated address and the
 * RSX had nothing to clear: Twisted Metal's SpuPostFX thread waits for that
 * clear, so post-processing never ran and the frame label it releases never
 * moved. NULL when the title has not mapped the page, as libgcm does. */
void* cellGcmGetNotifyDataAddress(u32 index)
{
    u32 ea = gcm_io2ea(0x0F100000u);
    if (index >= 256 || !ea) return NULL;
    return (void*)(uintptr_t)(ea + index * 0x40u);
}

/* Timestamp location — returns CELL_GCM_LOCATION_LOCAL or MAIN */
/* The Location suffix names an ARGUMENT, not an out-parameter: it is the
 * caller saying which memory the report lives in, CELL_GCM_LOCATION_LOCAL or
 * _MAIN, exactly as cellGcmGetReportDataLocation and
 * cellGcmGetReportDataAddressLocation take it three hundred lines below. This
 * one alone was declared u32* and treated the value as a guest address to
 * write the location INTO, which inverts the parameter and loses the return.
 *
 * A title passing CELL_GCM_LOCATION_MAIN therefore had a 1 taken for an
 * effective address, and vm_write32 stored four bytes at guest address 1.
 * Yakuza: Dead Souls does that during display setup and dies there.
 *
 * It returns the timestamp, like cellGcmGetTimeStamp, whose body this is with
 * a location the report table does not distinguish. */
u64 cellGcmGetTimeStampLocation(u32 index, u32 location)
{
    (void)location;

    if (index >= CELL_GCM_MAX_REPORT_COUNT)
        return 0;

    s_report_data[index].timestamp = get_timestamp_ns();
    return s_report_data[index].timestamp;
}

/* SetTileInfo — alternative to SetTile with same parameters */
s32 cellGcmSetTileInfo(u8 index, u8 location, u32 offset, u32 size,
                       u32 pitch, u8 comp, u16 base, u8 bank)
{
    /* Delegates to existing SetTile */
    return cellGcmSetTile(index, location, offset, size, pitch, comp, base, bank);
}

/* Default FIFO size — configures command buffer size before init */
static u32 s_default_fifo_size = 0x40000; /* 256KB default */

s32 cellGcmSetDefaultFifoSize(u32 size)
{
    printf("[cellGcmSys] SetDefaultFifoSize(0x%X)\n", size);
    s_default_fifo_size = size;
    return CELL_OK;
}

/* Internal flip commands — called directly by some games */
/* libgcm's internal exports pass the command context FIRST -- taking
 * bufferId as arg1 made the range check eat the context pointer, so the
 * flip counter never advanced (wave: presents free-ran 4x per frame,
 * layout flashing/zooming). */
/* NID 0x21397818 is gcmSetFlipCommand (PSL1GHT libgcm_sys exports.h) -- it
 * was misassigned to cellGcmGetLabelAddress (real NID 0xF80196C1), so every
 * import-based flip (LBP: cellGcmSetFlip -> stub 0x7482FC(ctx, id)) landed
 * in the label getter and no flip was EVER issued: the intro-movie pump ran,
 * drew, "flipped" into the wrong function, and the screen stayed black. */
/* NID: 0x21397818 */
s32 _cellGcmSetFlipCommand(void* ctx, u32 bufferId)
{
    if (gcm_flip_into_fifo((u32)(uintptr_t)ctx, bufferId))
        return gcm_flip_request(bufferId, 1);
    return cellGcmSetFlipCommand(bufferId);
}

/* NID: 0xD8F88E1A */
/* libgcm writes this into the context: NV406E SEMAPHORE_OFFSET and
 * SEMAPHORE_ACQUIRE for the label, then the flip, so the RSX flips once the
 * label holds the value. The import used to write the label itself, from the
 * PPU, and flip at call time: whoever was meant to write the label was
 * overruled, and the flip did not wait for anything. Twisted Metal flips this
 * way on its main context. Queue it the same way as _cellGcmSetFlipCommand,
 * and fall back to the immediate form when the context is not a mapped command
 * buffer or has no room. */
s32 _cellGcmSetFlipCommandWithWaitLabel(void* ctx, u32 bufferId,
                                        u32 labelIndex, u32 labelValue)
{
    const u32 c = (u32)(uintptr_t)ctx;
    if (c && labelIndex < CELL_GCM_MAX_LABEL_COUNT &&
        bufferId < CELL_GCM_MAX_DISPLAY_BUFFER_NUM && s_display_buffer_set[bufferId]) {
        const int room = gcm_ctx_room(c, 16 + 8);
        const u32 cur = vm_read32(c + 8);
        if (room && gcm_ea2io(cur) != 0xFFFFFFFFu) {
            vm_write32(cur + 0,  0x00040064u);   /* SEMAPHORE_OFFSET  */
            vm_write32(cur + 4,  labelIndex * GCM_LABEL_STRIDE);
            vm_write32(cur + 8,  0x00040068u);   /* SEMAPHORE_ACQUIRE */
            vm_write32(cur + 12, labelValue);
            vm_write32(c + 8, cur + 16);
            if (gcm_flip_into_fifo(c, bufferId))
                return gcm_flip_request(bufferId, 1);
            vm_write32(c + 8, cur);              /* no room for the flip */
        }
    }
    return cellGcmSetFlipCommandWithWaitLabel(bufferId, labelIndex, labelValue);
}

/* ---------------------------------------------------------------------------
 * Additional functions (RPCS3 parity)
 * -----------------------------------------------------------------------*/

/* FIFO command buffer callback — called when put pointer wraps.
 * In recomp we don't have a real GPU consuming FIFO, so this is a no-op. */
s32 cellGcmCallback(void* context, u32 count)
{
    (void)context;
    (void)count;
    return CELL_OK;
}

/* Map RSX local memory — returns the base address and size of local VRAM */
s32 cellGcmMapLocalMemory(u32* address, u32* size)
{
    if (!address || !size)
        return CELL_GCM_ERROR_INVALID_VALUE;

    /* Guest out-params, like every other pointer parameter in this file. */
    vm_write32((uint32_t)(uintptr_t)address, s_config.localAddress);
    vm_write32((uint32_t)(uintptr_t)size,    s_config.localSize);

    printf("[cellGcmSys] MapLocalMemory(address=0x%08X, size=0x%X)\n",
           s_config.localAddress, s_config.localSize);
    return CELL_OK;
}

/* Shutdown RSX — clear all state */
void cellGcmTerminate(void)
{
    printf("[cellGcmSys] Terminate\n");

    s_gcm_initialized = 0;
    s_flip_mode   = CELL_GCM_DISPLAY_VSYNC;
    s_flip_status = CELL_GCM_FLIP_STATUS_DONE;
    s_debug_level = CELL_GCM_DEBUG_LEVEL0;
    s_vblank_count = 0;
    s_io_map_reserved = 0;
    s_default_fifo_mode = 0;
    GCM_USER_STORE(0);
    GCM_USER_PENDING_STORE(0);

    memset(s_display_buffers, 0, sizeof(s_display_buffers));
    memset(s_display_buffer_set, 0, sizeof(s_display_buffer_set));
    memset(&s_config, 0, sizeof(s_config));
    memset(&s_control, 0, sizeof(s_control));
    memset(s_io_mappings, 0, sizeof(s_io_mappings));
    __atomic_store_n(&s_io_mapping_hw, 0, __ATOMIC_RELAXED);
    memset(s_tiles, 0, sizeof(s_tiles));
    gcm_tiles_publish();
    memset(s_zcull, 0, sizeof(s_zcull));
    memset(s_report_data, 0, sizeof(s_report_data));
    s_report_dma = 0xFEED0000u;
    memset(s_labels, 0, sizeof(s_labels));
    memset(s_io_address_table, 0xFF, sizeof(s_io_address_table));
    memset(s_ea_address_table, 0xFF, sizeof(s_ea_address_table));

    s_flip_handler     = NULL;
    s_vblank_handler   = NULL;
    s_user_handler     = NULL;
    s_second_v_handler = NULL;
    s_graphics_handler = NULL;
    s_queue_handler    = NULL;
    s_local_mem_allocated = 0;
    s_io_mapping_count = 0;
    /* Unmapped = 0xFFFF. The tables are static (zero-initialized), so without
     * this every unmapped EA page silently aliased io page 0 (and vice versa),
     * producing plausible-but-wrong offsets instead of a translation failure. */
    memset(s_io_address_table, 0xFF, sizeof(s_io_address_table));
    memset(s_ea_address_table, 0xFF, sizeof(s_ea_address_table));
    s_current_display_buffer_id = 0;
    s_last_flip_time = 0;
}

/* Return remaining IO map space (256MB total IO space minus already mapped) */
u32 cellGcmGetMaxIoMapSize(void)
{
    /* RSX has a 256MB IO address window */
    u32 total_io = 256 * 1024 * 1024;
    u32 used = 0;

    for (int i = 0; i < CELL_GCM_MAX_IO_MAPPINGS; i++) {
        if (s_io_mappings[i].active)
            used += s_io_mappings[i].size;
    }

    return (used < total_io) ? (total_io - used) : 0;
}

/* Reserve IO map space (pre-allocation for future mappings) */
s32 cellGcmReserveIoMapSize(u32 size)
{
    u32 max_size = cellGcmGetMaxIoMapSize();
    if (size > max_size - s_io_map_reserved)
        return CELL_GCM_ERROR_FAILURE;

    s_io_map_reserved += size;
    return CELL_OK;
}

/* Unreserve IO map space */
s32 cellGcmUnreserveIoMapSize(u32 size)
{
    if (size > s_io_map_reserved)
        return CELL_GCM_ERROR_FAILURE;

    s_io_map_reserved -= size;
    return CELL_OK;
}

/* Return incrementing VBlank counter */
u32 cellGcmGetVBlankCount(void)
{
    /* Approximate: increment each time queried (games use this for timing) */
    return s_vblank_count++;
}

/* Return tile info for a given index */
CellGcmTileInfo* cellGcmGetTileInfo(u8 index)
{
    if (index >= CELL_GCM_MAX_TILE_COUNT) {
        printf("[cellGcmSys] WARNING: GetTileInfo index %u out of range\n", index);
        return NULL;
    }
    return &s_tiles[index];
}

/* Return zcull info for a given index */
CellGcmZcullInfo* cellGcmGetZcullInfo(u8 index)
{
    if (index >= CELL_GCM_MAX_ZCULL_COUNT) {
        printf("[cellGcmSys] WARNING: GetZcullInfo index %u out of range\n", index);
        return NULL;
    }
    return &s_zcull[index];
}

/* Return display buffer info by index */
CellGcmDisplayInfo* cellGcmGetDisplayInfo(u32 index)
{
    if (index >= CELL_GCM_MAX_DISPLAY_BUFFER_NUM) {
        printf("[cellGcmSys] WARNING: GetDisplayInfo index %u out of range\n", index);
        return NULL;
    }
    return &s_display_buffers[index];
}

/* Set default FIFO mode (before init) */
void cellGcmInitDefaultFifoMode(s32 mode)
{
    printf("[cellGcmSys] InitDefaultFifoMode(mode=%d)\n", mode);
    s_default_fifo_mode = mode;
}

/* Set command buffer to defaults (reset put/get pointers) */
void cellGcmSetDefaultCommandBuffer(void)
{
    printf("[cellGcmSys] SetDefaultCommandBuffer\n");
    s_control.put = 0;
    s_control.get = 0;
    s_control.ref = 0;

    /* On hardware this re-points gCellGcmCurrentContext at the default context
     * cellGcmInit built. Zeroing a host-side struct is not that: a title that
     * calls it to go back to the big default buffer stays on whatever smaller
     * segment it had switched to.
     *
     * GCM_DEFAULT_CTX_REPOINT=1 does the real thing -- write our context's EA
     * into the guest variable cellGcmInit's ctx_out pointed at, and rewind that
     * context. Off by default because a title managing its own segment chain
     * may hold pointers into the old one; this exists to be measured, not
     * assumed.
     *
     * Measured once now, on Virtua Fighter 5, which is the case this was
     * written for. VF5's AMGL keeps its own command buffers (it repoints
     * gCellGcmCurrentContext at a 512 KB segment of its own inside the 4 MB it
     * maps) and calls this entry to recover when one fills. Getting a host-side
     * struct zeroed instead leaves it on the exhausted segment, so it allocates
     * another, fills that, and asks again:
     *
     *     [AMGL]:[ERROR] Command Buffer Overflow!   x91, 636 calls to here
     *
     * With the repoint: **0 overflows**, and the command packets reaching the
     * draw engine go from 12,756 to 15,097 over the same five minutes. Still
     * one title's evidence, so still opt-in -- but it is no longer unmeasured,
     * and a port whose title manages its own segments should try it. */
    if (getenv("GCM_DEFAULT_CTX_REPOINT") && s_gcm_ctx_out_ea && s_gcm_context_ea) {
        vm_write32(s_gcm_context_ea + 0x8, vm_read32(s_gcm_context_ea + 0x0));
        vm_write32(s_gcm_ctx_out_ea, s_gcm_context_ea);
        printf("[cellGcmSys] SetDefaultCommandBuffer: repointed "
               "gCellGcmCurrentContext@0x%08X -> 0x%08X\n",
               s_gcm_ctx_out_ea, s_gcm_context_ea);
    }
}

/* Debug dump — no-op in recomp */
void cellGcmDumpGraphicsError(void)
{
    printf("[cellGcmSys] DumpGraphicsError (no-op)\n");
}

/* Default command word size: 0x400 (1024) words */
u32 cellGcmGetDefaultCommandWordSize(void)
{
    return 0x400;
}

/* Default segment word size: 0x100 (256) words */
u32 cellGcmGetDefaultSegmentWordSize(void)
{
    return 0x100;
}

/* Immediate flip — perform flip right now */
s32 cellGcmSetFlipImmediate(u32 bufferId)
{
    printf("[cellGcmSys] SetFlipImmediate(bufferId=%u)\n", bufferId);
    return cellGcmSetFlipCommand(bufferId);
}

/* Set flip status directly */
void cellGcmSetFlipStatus(u32 status)
{
    s_flip_status = status;
}

/* Store graphics handler callback */
void cellGcmSetGraphicsHandler(CellGcmGraphicsHandler handler)
{
    printf("[cellGcmSys] SetGraphicsHandler(%p)\n", (void*)(size_t)handler);
    s_graphics_handler = handler;
}

/* Store queue handler callback */
void cellGcmSetQueueHandler(CellGcmQueueHandler handler)
{
    printf("[cellGcmSys] SetQueueHandler(%p)\n", (void*)(size_t)handler);
    s_queue_handler = handler;
}

/* Set second V frequency */
void cellGcmSetSecondVFrequency(u32 freq)
{
    printf("[cellGcmSys] SetSecondVFrequency(%u)\n", freq);
    s_second_v_frequency = freq;
}

/* Set VBlank frequency */
void cellGcmSetVBlankFrequency(u32 freq)
{
    printf("[cellGcmSys] SetVBlankFrequency(%u)\n", freq);
    s_vblank_frequency = freq;
}

/* Store user command value */
void cellGcmSetUserCommand(u32 cmd)
{
    GCM_USER_STORE(cmd);
}

/* Called when a FIFO consumer retires a user-interrupt method. Publishing
 * the cause and pending marker is atomic; guest code runs later in the pump.
 * Like the driver cause register, multiple pending commands coalesce. */
void cellGcmQueueUserCommand(u32 cmd)
{
    GCM_USER_STORE(cmd);
    GCM_USER_PENDING_STORE((1ULL << 32) | cmd);
#ifdef _WIN32
    gcm_pump_wake();
#endif
}

/* Invalidate a tile region (unbind + clear) */
s32 cellGcmSetInvalidateTile(u8 index)
{
    if (index >= CELL_GCM_MAX_TILE_COUNT)
        return CELL_GCM_ERROR_INVALID_VALUE;

    printf("[cellGcmSys] SetInvalidateTile(index=%u)\n", index);

    s_tiles[index].bound = 0;
    memset(&s_tiles[index], 0, sizeof(CellGcmTileInfo));
    return CELL_OK;
}

/* EA IO address remap — stub, sorting not needed in recomp */
void cellGcmSortRemapEaIoAddress(void)
{
    /* No-op: IO address remapping not required for recomp */
}

/* Report data with location parameter */
CellGcmReportData* cellGcmGetReportDataAddressLocation(u32 index, u32 location)
{
    (void)location;  /* We only have one report area */

    if (index >= CELL_GCM_MAX_REPORT_COUNT) {
        printf("[cellGcmSys] WARNING: GetReportDataAddressLocation index %u out of range\n", index);
        return NULL;
    }
    return &s_report_data[index];
}

/* Get report value at index with location */
u32 cellGcmGetReportDataLocation(u32 index, u32 location)
{
    (void)location;

    if (index >= CELL_GCM_MAX_REPORT_COUNT)
        return 0;

    return s_report_data[index].value;
}

/* ---------------------------------------------------------------------------
 * VRAM upload registry
 *
 * A title whose texture uploads land at an address that does not match the
 * offset it later programs into SET_TEXTURE_OFFSET leaves the sampler reading
 * untouched memory. Recording what was uploaded lets the texture path find the
 * real bytes by size instead of trusting the offset. Diagnostic bridge: it is
 * a lookup, not a fix for the offset bookkeeping itself.
 * -----------------------------------------------------------------------*/
#define RSX_UPLOAD_LOG 256
static struct { u32 dst, size; int claimed; } s_uploads[RSX_UPLOAD_LOG];
static u32 s_upload_n;

void rsx_note_vram_upload(u32 dst_ea, u32 size)
{
    if (!size) return;
    s_uploads[s_upload_n % RSX_UPLOAD_LOG].dst     = dst_ea;
    s_uploads[s_upload_n % RSX_UPLOAD_LOG].size    = size;
    s_uploads[s_upload_n % RSX_UPLOAD_LOG].claimed = 0;
    s_upload_n++;
}

/* OLDEST unclaimed upload of exactly `want` bytes, claimed on return. Matching
 * by size alone hands every same-sized surface the same image; consuming them in
 * order pairs the Nth bind of a size with the Nth upload of that size, which is
 * the order a title loads and then draws its materials in. Returns 0 if none. */
u32 rsx_find_vram_upload(u32 want)
{
    u32 n = s_upload_n < RSX_UPLOAD_LOG ? s_upload_n : RSX_UPLOAD_LOG;
    u32 first = s_upload_n > RSX_UPLOAD_LOG ? s_upload_n - RSX_UPLOAD_LOG : 0;
    for (u32 i = 0; i < n; i++) {
        u32 idx = (first + i) % RSX_UPLOAD_LOG;
        if (s_uploads[idx].size == want && !s_uploads[idx].claimed) {
            s_uploads[idx].claimed = 1;
            return s_uploads[idx].dst;
        }
    }
    return 0;
}

/* Let the same pairing repeat next frame. */
void rsx_reset_upload_claims(void)
{
    for (u32 i = 0; i < RSX_UPLOAD_LOG; i++) s_uploads[i].claimed = 0;
}

/* ---------------------------------------------------------------------------
 * sys_rsx_* bridge (libs/video/sys_rsx.c)
 *
 * A PS3 firmware module links libgcm statically and drives RSX through the lv2
 * syscalls instead of importing cellGcmSys, so none of the HLE entry points above
 * ever run. Everything the FIFO walker needs is still here -- it just has to be
 * reachable from the syscall layer. These four accessors are that surface; the
 * walker, the method decoder and rsx_live_draw are untouched.
 * -----------------------------------------------------------------------*/

/* Bring the GCM state up the way cellGcmInit would, minus the IO window (the
 * driver maps that itself with sys_rsx_context_iomap). Returns the guest base of
 * RSX local memory, which is what sys_rsx_memory_allocate hands back. */
u32 cellGcm_syscall_bringup(u32 local_size)
{
    if (!s_gcm_initialized)
        cellGcmInit(0x10000, 0, 0);
    if (local_size)
        s_config.localSize = local_size;
    s_gcm_syscall_mode = 1;
    return s_config.localAddress;
}

/* Guest EA of the put/get/ref triple. The driver gets this as
 * sys_rsx_context_allocate's lpar_dma_control + 0x40 (verified in the image:
 * `lwz r3,0x18(r9)` / `addi r3,r3,64`), so the syscall returns this minus 0x40
 * and the driver's own flushes land exactly where the walker reads. */
u32 cellGcm_control_guest_addr(void) { return GCM_CONTROL_GUEST_ADDR; }

/* sys_rsx_context_iomap / iounmap: the same 1MB-page offset table
 * cellGcmMapEaIoAddress fills, which is what gcm_io2ea() and every offset
 * resolution read. */
void cellGcm_syscall_iomap(u32 ea, u32 io, u32 size)
{
    populate_offset_table(ea, io, size);
    /* A free slot, not s_io_mappings[count]: an unmap leaves a hole, and the
     * count then indexes a live slot. */
    IoMapping* m = find_free_mapping();
    if (m) {
        m->ea = ea; m->io = io; m->size = size; m->active = 1;
        s_io_mapping_count++;
    }
    if (!s_config.ioSize) { s_config.ioAddress = ea; s_config.ioSize = size; }
}

void cellGcm_syscall_iounmap(u32 io, u32 size)
{
    u32 page = io >> 20;
    u32 ea = (page < 65536 && s_ea_address_table[page] != 0xFFFF)
             ? ((u32)s_ea_address_table[page] << 20) : 0;
    if (ea) clear_offset_table(ea, io, size);
}

/* sys_rsx_context_attribute(0x001): the driver's explicit FIFO reset. Move the
 * walker with it -- leaving s_fifo_getoff where it was makes the next drain walk
 * from a stale offset through whatever the driver has since overwritten. */
void cellGcm_syscall_set_fifo(u32 put, u32 get)
{
    vm_write32(GCM_CONTROL_GUEST_ADDR + 0, put);
    vm_write32(GCM_CONTROL_GUEST_ADDR + 4, get);
    s_get_published = get;
    gcm_cf_push('S', s_fifo_getoff, get, put);   /* S = the driver's FIFO-reset syscall */
    s_fifo_getoff  = get;
    s_fifo_calloff = 0;
}

/* ---------------------------------------------------------------------------
 * GPU capture and replay (rsx_capture.h). The walker's state as named byte
 * ranges, the guest ranges the RSX reads, and the hooks a replay drives.
 * Diagnostics-only statics (trace rings, profilers, handler OPDs) are left
 * out: they change nothing a drain hands the engine.
 * -----------------------------------------------------------------------*/
extern volatile int g_rsx_vram_tight, g_rsx_vram_pressure;   /* rsx_draw_engine.c */
extern int g_aph_bloom;
extern u32 g_rsx_last_reference;                              /* rsx_commands.c */
#define GCM_CAP(v) { #v, (void*)&(v), (u32)sizeof(v) }
static const rsx_cap_var s_cap_vars[] = {
    GCM_CAP(s_gcm_context_ea), GCM_CAP(s_gcm_initialized), GCM_CAP(s_flip_mode), GCM_CAP(s_flip_status),
    GCM_CAP(s_flip_req_seq), GCM_CAP(s_flip_tick_seq), GCM_CAP(s_flip_request_count),
    GCM_CAP(s_display_buffers), GCM_CAP(s_display_buffer_set), GCM_CAP(s_current_display_buffer_id),
    GCM_CAP(s_flip_pending), GCM_CAP(s_fifo_flips_queued), GCM_CAP(s_fifo_flips_reached),
    GCM_CAP(s_fifo_flips_completed), GCM_CAP(s_flip_direct_pending), GCM_CAP(s_config),
    GCM_CAP(s_local_offset_page), GCM_CAP(s_control), GCM_CAP(s_io_address_table), GCM_CAP(s_ea_address_table),
    GCM_CAP(s_local_mem_allocated), GCM_CAP(s_io_mappings), GCM_CAP(s_io_mapping_count), GCM_CAP(s_io_mapping_hw),
    GCM_CAP(s_last_flip_time), GCM_CAP(s_vblank_count), GCM_CAP(s_io_map_reserved), GCM_CAP(s_tiles),
    GCM_CAP(s_zcull), GCM_CAP(s_report_data), GCM_CAP(s_report_dma), GCM_CAP(s_report_last_ts), GCM_CAP(s_labels),
    GCM_CAP(g_gcm_fifo_drained_ea), GCM_CAP(s_gcm_ctx_out_ea), GCM_CAP(s_gcm_syscall_mode),
    GCM_CAP(s_offset_tables_published), GCM_CAP(s_seg_size), GCM_CAP(s_ring_begin), GCM_CAP(s_ring_end),
    GCM_CAP(s_gcm_pending), GCM_CAP(s_sema_offset), GCM_CAP(s_state), GCM_CAP(s_inited),
    GCM_CAP(s_sema_blocked_pass), GCM_CAP(s_park_pass), GCM_CAP(s_report_hold_pass), GCM_CAP(park_off),
    GCM_CAP(park_put), GCM_CAP(park_since), GCM_CAP(s_fifo_getoff), GCM_CAP(s_fifo_back_jumps),
    GCM_CAP(s_fifo_recycle_waiting), GCM_CAP(s_get_published), GCM_CAP(s_fifo_sema_wait),
    GCM_CAP(s_last_ring_off), GCM_CAP(s_fifo_calloff), GCM_CAP(s_gcm2d), GCM_CAP(s_nv3089), GCM_CAP(s_nv309e),
    GCM_CAP(s_nv0039), GCM_CAP(s_subch1_obj), GCM_CAP(s_park_src_ea), GCM_CAP(s_park_dst_ea),
    GCM_CAP(s_park_ea_bytes), GCM_CAP(s_park_ea_id), GCM_CAP(s_ref_q), GCM_CAP(s_ref_qhead), GCM_CAP(s_ref_qtail),
    GCM_CAP(s_spu_blk), GCM_CAP(s_spu_blk_w), GCM_CAP(s_default_fifo_size), GCM_CAP(g_rsx_last_reference),
    GCM_CAP(g_rsx_vram_tight), GCM_CAP(g_rsx_vram_pressure), GCM_CAP(g_aph_bloom), GCM_CAP(ppu_hle_inject_base),
};
#undef GCM_CAP

static u8* gcm_cap_guest_base(void) { return vm_base; }

static u32 gcm_cap_regions(u32* p, u32 max)
{
    u32 n = 0;
#define GCM_CAP_REGION(ea, len) do { if ((len) && n < max) { p[2 * n] = (ea); p[2 * n + 1] = (len); n++; } } while (0)
    /* Local memory: all 256 MB the RSX addresses, not just what the config reports. */
    GCM_CAP_REGION(s_config.localAddress ? s_config.localAddress : 0xC0000000u, 0x10000000u);
    for (int i = 0; i < s_io_mapping_hw && i < CELL_GCM_MAX_IO_MAPPINGS; i++)
        if (s_io_mappings[i].active) GCM_CAP_REGION(s_io_mappings[i].ea, s_io_mappings[i].size);
    GCM_CAP_REGION(VM_HLE_INJECT_BASE, 0x7000u);   /* labels, control, offset tables */
    if (s_gcm_ctx_out_ea) {
        GCM_CAP_REGION(s_gcm_ctx_out_ea, 4u);
        const u32 ctx = vm_read32(s_gcm_ctx_out_ea);
        if (ctx) GCM_CAP_REGION(ctx, 16u);
    }
    if (s_gcm_context_ea) GCM_CAP_REGION(s_gcm_context_ea, 16u);
#undef GCM_CAP_REGION
    return n;
}

static int gcm_cap_pending(void)
{
    const u32 put = vm_read32(GCM_CONTROL_GUEST_ADDR + 0);
    return put != vm_read32(GCM_CONTROL_GUEST_ADDR + 4) || put != s_fifo_getoff;
}

extern void rsx_draw_engine_capture_reset(const void* dispatch, uint32_t bytes);
extern const void* rsx_draw_engine_capture_dispatch(uint32_t* bytes);
extern void rsx_be_proxy_sync(void);

const rsx_cap_ops* cellGcm_capture_ops(void)
{
    static const rsx_cap_ops ops = {
        RSX_CAP_OPS_VERSION, (uint32_t)(sizeof s_cap_vars / sizeof s_cap_vars[0]), s_cap_vars,
        gcm_cap_guest_base, gcm_cap_regions, gcm_cap_pending, ps3_ms_now, &g_gcm_replay_ms,
        rsx_draw_engine_capture_reset, rsx_draw_engine_capture_dispatch,
        cellGcm_replay_display_buffers_to_engine, rsx_be_proxy_sync,
    };
    return &ops;
}

static void gcm_capture_drain(void)
{
    static int on = -1;
    if (on < 0) on = rsx_capture_enabled(cellGcm_capture_ops());
    if (on) rsx_capture_drain();
}
