/*
 * ps3recomp - SPU DMA engine (MFC)
 *
 * The Memory Flow Controller moves data between an SPU's 256 KB local store
 * and main memory: DMA get/put, DMA lists (scatter/gather), tag groups,
 * barrier and fence. The engine is Rust (perihelion-runtime, spu::mfc) and
 * the SPU reaches it through its channels (spu::io). These are the few parts
 * C still calls. Every command completes as it is issued.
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

#define MFC_MAX_DMA_SIZE    (16 * 1024)

#ifdef __cplusplus
#define SPU_DMA_ASSERT(c, m) static_assert(c, m)
#else
#define SPU_DMA_ASSERT(c, m) _Static_assert(c, m)
#endif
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
SPU_DMA_ASSERT(offsetof(spu_context, list_stall_mask) == 0x40F40, "SpuCtx.parked");
SPU_DMA_ASSERT(offsetof(spu_context, list_stall_ea_base) == 0x410C8, "SpuCtx.parked.ea_base");
SPU_DMA_ASSERT(offsetof(spu_context, list_stall_cmd) == 0x411C8, "SpuCtx.parked.cmd");
SPU_DMA_ASSERT(offsetof(spu_context, mfc_busy) == 0x41A70, "SpuCtx.mfc");
SPU_DMA_ASSERT(sizeof(spu_context) == 0x41AC0, "SpuCtx");
#endif

/* The channels (Rust, spu::io). The value is in the preferred slot. */
void     spu_wrch(spu_context* spu, uint32_t channel, u128 value);
u128     spu_rdch(spu_context* spu, uint32_t channel);
uint32_t spu_rchcnt(spu_context* spu, uint32_t channel);

/* The engine (Rust). Transfers return 0, or -1 when refused. */
int      mfc_do_transfer(spu_context* spu, uint32_t lsa, uint64_t ea, uint32_t size, uint32_t cmd);
int      mfc_run_list(spu_context* spu, uint32_t elem_lsa, uint32_t num_left, uint32_t dest_lsa,
                      uint64_t ea_base, uint32_t base_cmd, uint32_t tag);
int      mfc_ea_range_committed(uint64_t ea, uint32_t size);
uint32_t spu_mfc_read_list_stall_stat(spu_context* spu);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SPU_DMA_H */
