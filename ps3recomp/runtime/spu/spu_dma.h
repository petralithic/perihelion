/*
 * ps3recomp - SPU DMA engine (MFC)
 *
 * The Memory Flow Controller moves data between an SPU's 256 KB local store
 * and main memory: DMA get/put, DMA lists (scatter/gather), tag groups,
 * barrier and fence. The engine is Rust (perihelion-runtime, spu::mfc); this
 * header is its C interface. Every command completes as it is issued.
 *
 * Kept inline here, and nothing else: the channel interface's latch writes
 * and the tag status update and reads. A DMA wait is a WrTagUpdate and a
 * RdTagStat per command batch, each a field AND or load, which costs less
 * than the call into Rust would. Everything with logic is in Rust.
 */

#ifndef SPU_DMA_H
#define SPU_DMA_H

#include "spu_context.h"
#include "../../include/ps3emu/log_first.h"
#include "spu_coherency.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include "../platform/win32_compat.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Host mapping of guest memory, set by the VM manager before any DMA. */
extern uint8_t* vm_base;

#define MFC_QUEUE_DEPTH     16
#define MFC_MAX_DMA_SIZE    (16 * 1024)

/* Tag update types (values written to MFC_WrTagUpdate). */
#define MFC_TAG_UPDATE_IMMEDIATE  0
#define MFC_TAG_UPDATE_ANY        1
#define MFC_TAG_UPDATE_ALL        2

/* One SPU context's MFC (spu::mfc::MfcEngine). C reads the first two fields;
 * the rest is the engine's (the identical-transfer watchdog). */
typedef struct mfc_engine {
    uint32_t tag_completed;   /* bit N: tag group N has nothing outstanding */
    uint32_t queue_count;     /* always 0: commands complete as issued */
    uint64_t engine_state[5];
} mfc_engine;

#ifdef __cplusplus
#define SPU_DMA_ASSERT(c, m) static_assert(c, m)
#else
#define SPU_DMA_ASSERT(c, m) _Static_assert(c, m)
#endif
SPU_DMA_ASSERT(sizeof(mfc_engine) == 48, "mfc_engine must match spu::mfc::MfcEngine");
#if defined(__LP64__)
/* spu::mfc::ctx::SpuCtx mirrors spu_context up to the parked-list state; it
 * asserts these same offsets on its side. */
SPU_DMA_ASSERT(offsetof(spu_context, ls) == 0x40800, "SpuCtx.ls");
SPU_DMA_ASSERT(offsetof(spu_context, pc) == 0x40808, "SpuCtx.pc");
SPU_DMA_ASSERT(offsetof(spu_context, spu_id) == 0x40814, "SpuCtx.spu_id");
SPU_DMA_ASSERT(offsetof(spu_context, image_id) == 0x4081C, "SpuCtx.image_id");
SPU_DMA_ASSERT(offsetof(spu_context, event_status) == 0x40834, "SpuCtx.event_status");
SPU_DMA_ASSERT(offsetof(spu_context, mfc_lsa) == 0x40DD0, "SpuCtx.mfc_lsa");
SPU_DMA_ASSERT(offsetof(spu_context, mfc_tag_status) == 0x40DE8, "SpuCtx.mfc_tag_status");
SPU_DMA_ASSERT(offsetof(spu_context, atomic_stat) == 0x40DF4, "SpuCtx.atomic_stat");
SPU_DMA_ASSERT(offsetof(spu_context, policy_mode) == 0x40E80, "SpuCtx.policy_mode");
SPU_DMA_ASSERT(offsetof(spu_context, list_stall_mask) == 0x40F50, "SpuCtx.parked");
SPU_DMA_ASSERT(offsetof(spu_context, list_stall_ea_base) == 0x410D8, "SpuCtx.parked.ea_base");
SPU_DMA_ASSERT(offsetof(spu_context, list_stall_cmd) == 0x411D8, "SpuCtx.parked.cmd");
#endif

/* The engine (Rust). Transfers return 0, or -1 when refused. */
void     mfc_engine_init(mfc_engine* mfc);
int      mfc_submit(mfc_engine* mfc, spu_context* spu, uint32_t cmd);
int      mfc_do_transfer(spu_context* spu, uint32_t lsa, uint64_t ea, uint32_t size, uint32_t cmd);
int      mfc_run_list(spu_context* spu, uint32_t elem_lsa, uint32_t num_left, uint32_t dest_lsa,
                      uint64_t ea_base, uint32_t base_cmd, uint32_t tag);
int      mfc_list_stall_ack(mfc_engine* mfc, spu_context* spu, uint32_t tag);
int      mfc_ea_range_committed(uint64_t ea, uint32_t size);
uint32_t spu_mfc_read_list_stall_stat(spu_context* spu);

/* An MFC_Cmd write for a GET or PUT: the engine always takes it (1). */
static inline int mfc_submit_plain(mfc_engine* mfc, spu_context* spu, uint32_t cmd)
{
    mfc_submit(mfc, spu, cmd);
    return 1;
}

/* Whether the lock-line commands' Rust path may run: the line ring, the
 * watch address and the barrier watch see every PUT through the C path. */
static inline int mfc_plain_put_open(void)
{
    extern int g_aph_ring_on;
    extern volatile uint32_t g_aph_watch_ea;
    extern uint32_t g_barrier_sync_watch;
    return g_aph_ring_on == 0 && !g_aph_watch_ea && !g_barrier_sync_watch;
}

/* The completed tag groups in tag_mask. Every update type answers at once:
 * nothing is ever in flight. */
static inline uint32_t mfc_read_tag_status(const mfc_engine* mfc, uint32_t tag_mask)
{
    return mfc->tag_completed & tag_mask;
}
static inline uint32_t mfc_tag_wait(const mfc_engine* mfc, uint32_t tag_mask, uint32_t update_type)
{
    (void)update_type;
    return mfc->tag_completed & tag_mask;
}

static inline void mfc_channel_write(mfc_engine* mfc, spu_context* spu,
                                     uint32_t channel, uint32_t value)
{
    switch (channel) {
    case MFC_LSA:            spu->mfc_lsa = value; break;
    case MFC_EAH:            spu->mfc_eah = value; break;
    case MFC_EAL:            spu->mfc_eal = value; break;
    case MFC_Size:           spu->mfc_size = value; break;
    case MFC_TagID:          spu->mfc_tag = value & 0x1F; break;
    case MFC_Cmd:            mfc_submit(mfc, spu, value); break;
    case MFC_WrTagMask:      spu->mfc_tag_mask = value; break;
    case MFC_WrTagUpdate:    spu->mfc_tag_status = mfc_tag_wait(mfc, spu->mfc_tag_mask, value); break;
    case MFC_WrListStallAck: mfc_list_stall_ack(mfc, spu, value); break;
    default: break;
    }
}

/* Every MFC read is a context field; the engine is not needed (callers pass
 * NULL). RdListStallStat reads and clears. */
static inline uint32_t mfc_channel_read(mfc_engine* mfc, spu_context* spu, uint32_t channel)
{
    (void)mfc;
    switch (channel) {
    case MFC_RdTagStat:       return spu->mfc_tag_status;
    case MFC_RdTagMask:       return spu->mfc_tag_mask;
    case MFC_RdListStallStat: return spu_mfc_read_list_stall_stat(spu);
    case MFC_RdAtomicStat:    return spu->atomic_stat;
    default:                  return 0;
    }
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SPU_DMA_H */
