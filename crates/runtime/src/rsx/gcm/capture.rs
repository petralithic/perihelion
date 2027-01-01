//! What a GPU capture records of this part, and what a replay drives (`rsx_capture.h`).

use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicU8, AtomicU32};

use super::{DISPLAYS, ENGINES, FLIPS, MAP, PUMP, REFS, REGIONS, REPORTS, RING, SPU_BLOCKS};
use crate::rsx::capture::CapVar;
#[cfg(not(test))]
pub use ops::{drain, ranges};

/// State the C kept that nothing reads any more. A capture made before names it, and the replay
/// asks that each name exist at its size; the bytes go here.
static UNREAD: [AtomicU8; 1024] = [const { AtomicU8::new(0) }; 1024];
static UNREAD_WORDS: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];

/// cellGcmSys's state for a capture, under the names it had in C, and the command processor's
/// registers.
pub fn vars() -> Vec<CapVar> {
    fn var<T>(name: &'static CStr, v: &'static T) -> CapVar {
        CapVar {
            name: name.as_ptr(),
            ptr: std::ptr::from_ref(v).cast_mut().cast::<c_void>(),
            #[allow(clippy::cast_possible_truncation, reason = "at most 128 KB")]
            bytes: size_of::<T>() as u32,
        }
    }
    /// A half of [`super::flips::Flips::shown`], the low one first.
    fn half(name: &'static CStr, high: usize) -> CapVar {
        let mut v = var(name, &FLIPS.shown);
        v.ptr = v.ptr.cast::<u32>().wrapping_add(high).cast();
        v.bytes = 4;
        v
    }
    const { assert!(cfg!(target_endian = "little")) };
    let [notify, semaphore, semaphore_offset] = crate::rsx::commands::ffi::channel_registers();
    let mut slots = var(c"s_io_mappings", &MAP.initialized);
    slots.ptr = MAP.slots_ptr().cast_mut();
    slots.bytes = (super::iomap::SLOTS * 16) as u32;
    let walker = &crate::rsx::walker::drain::REGS;
    let (state, ready) = crate::rsx::commands::ffi::walker_state();
    let mut legacy = var(c"s_state", ready);
    legacy.ptr = state.cast::<c_void>();
    #[allow(clippy::cast_possible_truncation, reason = "a few KB")]
    {
        legacy.bytes = size_of::<crate::rsx::state::State>() as u32;
    }
    #[cfg_attr(test, allow(unused_mut, reason = "no draw engine to add"))]
    let mut all = vec![
        // One word here, two there.
        half(c"s_flip_request_count", 0),
        half(c"s_flip_pending", 1),
        var(c"s_flip_mode", &FLIPS.mode),
        var(c"s_flip_status", &FLIPS.status),
        var(c"s_flip_req_seq", &FLIPS.asked),
        var(c"s_flip_tick_seq", &FLIPS.completing),
        var(c"s_fifo_flips_completed", &FLIPS.completed),
        var(c"s_flip_direct_pending", &FLIPS.direct),
        var(c"s_last_flip_time", &FLIPS.last_time),
        var(c"s_vblank_count", &PUMP.vblanks),
        var(c"s_gcm_pending", &PUMP.due),
        var(c"s_gcm_context_ea", &RING.context),
        var(c"s_gcm_ctx_out_ea", &RING.current),
        var(c"s_gcm_syscall_mode", &RING.driver),
        var(c"s_seg_size", &RING.segment),
        var(c"s_ring_begin", &RING.begin),
        var(c"s_ring_end", &RING.end),
        var(c"s_fifo_recycle_waiting", &RING.waiting),
        var(c"s_fifo_flips_queued", &RING.markers.queued),
        var(c"s_fifo_flips_reached", &RING.markers.reached),
        var(c"s_ref_q", &REFS.queue),
        var(c"s_ref_qhead", &REFS.head),
        var(c"s_ref_qtail", &REFS.tail),
        var(c"s_spu_blk", &SPU_BLOCKS.block),
        var(c"s_spu_blk_w", &SPU_BLOCKS.next),
        legacy,
        var(c"s_inited", ready),
        var(
            c"g_rsx_last_reference",
            &crate::rsx::commands::ffi::g_rsx_last_reference,
        ),
        var(c"g_gcm_fifo_drained_ea", &UNREAD_WORDS[3]),
        var(c"s_fifo_getoff", &walker.getoff),
        var(c"s_fifo_calloff", &walker.calloff),
        var(c"s_get_published", &walker.get_published),
        var(c"s_last_ring_off", &walker.last_ring_off),
        var(c"s_sema_offset", &walker.sema_offset),
        var(c"s_fifo_sema_wait", &walker.sema_wait),
        var(c"s_sema_blocked_pass", &walker.sema_blocked_pass),
        var(c"s_park_pass", &walker.park_pass),
        var(c"s_report_hold_pass", &walker.report_hold_pass),
        var(c"park_off", &walker.park_off),
        var(c"park_put", &walker.park_put),
        var(c"park_since", &walker.park_since),
        var(c"s_fifo_back_jumps", &walker.back_jumps),
        var(c"s_gcm_initialized", &MAP.initialized),
        var(c"s_config", &MAP.config),
        var(c"s_io_address_table", &MAP.io_of_ea),
        var(c"s_ea_address_table", &MAP.ea_of_io),
        slots,
        var(c"s_io_map_reserved", &MAP.reserved),
        var(c"s_offset_tables_published", &MAP.published),
        var(c"s_tiles", &REGIONS.tiles),
        var(c"s_zcull", &REGIONS.zcull),
        var(c"s_local_offset_page", &UNREAD),
        var(c"s_local_mem_allocated", &UNREAD_WORDS[0]),
        var(c"s_io_mapping_count", &UNREAD_WORDS[1]),
        var(c"s_io_mapping_hw", &UNREAD_WORDS[2]),
        var(c"s_display_buffers", &DISPLAYS.info),
        var(c"s_display_buffer_set", &DISPLAYS.set),
        var(c"s_current_display_buffer_id", &DISPLAYS.current),
        var(c"s_report_dma", &REPORTS.dma),
        var(c"s_report_last_ts", &REPORTS.last),
        var(c"s_gcm2d", &ENGINES.surface),
        var(c"s_nv309e", &ENGINES.swizzle),
        var(c"s_nv309e_dma", &ENGINES.swizzle_dma),
        var(c"s_nv3089", &ENGINES.scale),
        var(c"s_nv0039", &ENGINES.copy),
        var(c"s_subch1_obj", &ENGINES.subch1),
        var(c"s_park_src_ea", &UNREAD_WORDS[4]),
        var(c"s_park_dst_ea", &UNREAD_WORDS[5]),
        var(c"s_park_ea_bytes", &UNREAD_WORDS[6]),
        var(c"s_park_ea_id", &UNREAD_WORDS[7]),
        var(c"rsx_notify_context", notify),
        var(c"rsx_semaphore_context", semaphore),
        var(c"rsx_semaphore_offset", semaphore_offset),
    ];
    #[cfg(not(test))]
    all.extend(engine::vars());
    all
}

#[cfg(not(test))]
mod engine {
    use std::ffi::CStr;
    use std::sync::atomic::AtomicI32;

    use crate::rsx::capture::CapVar;
    use crate::rsx::draw::engine::scale::{g_aph_bloom, g_rsx_vram_pressure, g_rsx_vram_tight};

    pub fn vars() -> [CapVar; 4] {
        let var = |name: &'static CStr, v: &AtomicI32| CapVar {
            name: name.as_ptr(),
            ptr: v.as_ptr().cast(),
            bytes: 4,
        };
        [
            var(c"g_rsx_vram_tight", &g_rsx_vram_tight),
            var(c"g_rsx_vram_pressure", &g_rsx_vram_pressure),
            var(c"g_aph_bloom", &g_aph_bloom),
            CapVar {
                name: c"ppu_hle_inject_base".as_ptr(),
                ptr: (&raw const crate::vm::hle_window::ppu_hle_inject_base)
                    .cast_mut()
                    .cast(),
                bytes: 4,
            },
        ]
    }
}

#[cfg(not(test))]
mod ops {
    use std::ffi::c_int;
    use std::sync::OnceLock;
    use std::sync::atomic::Ordering::Relaxed;

    use super::{MAP, RING};
    use crate::hle::guest;
    use crate::rsx::be_proxy::rsx_be_proxy_sync;
    use crate::rsx::capture::{CapOps, OPS_VERSION, rsx_capture_drain, rsx_capture_enabled};
    use crate::rsx::draw::engine::ffi::{
        rsx_draw_engine_capture_dispatch, rsx_draw_engine_capture_reset,
    };

    /// Lives for good, and so do its variables.
    struct Ops(CapOps);
    // SAFETY: never written once made. What it points to is atomics and the draw engine's words,
    // which the walker's thread or the replay's reads.
    unsafe impl Send for Ops {}
    // SAFETY: as above.
    unsafe impl Sync for Ops {}

    extern "C" fn guest_base() -> *mut u8 {
        crate::vm::base()
    }

    extern "C" fn pending() -> c_int {
        c_int::from(!super::super::kick::caught_up(true))
    }

    /// `const rsx_cap_ops* cellGcm_capture_ops(void)`.
    #[unsafe(no_mangle)]
    pub extern "C" fn cellGcm_capture_ops() -> *const CapOps {
        static OPS: OnceLock<Ops> = OnceLock::new();
        &raw const OPS
            .get_or_init(|| {
                let vars = super::vars().leak();
                #[allow(clippy::cast_possible_truncation, reason = "some eighty")]
                let n_vars = vars.len() as u32;
                Ops(CapOps {
                    version: OPS_VERSION,
                    n_vars,
                    vars: vars.as_ptr(),
                    guest_base: Some(guest_base),
                    regions: Some(regions),
                    pending: Some(pending),
                    now_ms: Some(crate::clock::named::ps3_ms_now),
                    replay_ms: crate::clock::REPLAY_MS.as_ptr(),
                    engine_reset: Some(rsx_draw_engine_capture_reset),
                    engine_dispatch: Some(rsx_draw_engine_capture_dispatch),
                    display_buffers_to_engine: Some(
                        super::super::ffi::cellGcm_replay_display_buffers_to_engine,
                    ),
                    backend_sync: Some(rsx_be_proxy_sync),
                })
            })
            .0
    }

    /// `RSX_CAPTURE`: the inputs of the pass about to run, from the walker's thread.
    pub fn drain() {
        static ON: OnceLock<bool> = OnceLock::new();
        // SAFETY: the table lives for good.
        if *ON.get_or_init(|| unsafe { rsx_capture_enabled(cellGcm_capture_ops()) } != 0) {
            rsx_capture_drain();
        }
    }

    /// The guest ranges a capture records, as
    /// (EA, bytes); how many.
    ///
    /// The guest ranges the RSX reads, as (address, bytes) pairs; how many.
    pub fn ranges(pairs: &mut [u32; 64]) -> usize {
        // SAFETY: room for the 32 pairs.
        unsafe { regions(pairs.as_mut_ptr(), 32) as usize }
    }

    /// # Safety
    ///
    /// `pairs` has room for `max` pairs.
    unsafe extern "C" fn regions(pairs: *mut u32, max: u32) -> u32 {
        let local = match MAP.config.local_address.load(Relaxed) {
            0 => 0xC000_0000,
            ea => ea,
        };
        let (context, current) = (RING.context.load(Relaxed), RING.current.load(Relaxed));
        let title = if current == 0 { 0 } else { guest::r32(current) };
        // All of local memory the RSX addresses, not what the title is told of. Labels, control
        // registers and tables. Then the contexts.
        let all = std::iter::once((local, 0x1000_0000))
            .chain(MAP.mappings().map(|m| (m.ea, m.size)))
            .chain(std::iter::once((super::super::window(), 0x7000)))
            .chain(
                [(current, 4), (title, 16), (context, 16)]
                    .into_iter()
                    .filter(|r| r.0 != 0),
            );
        let mut n = 0;
        for (ea, size) in all.take(max as usize) {
            // SAFETY: the caller's contract, pair `n` below `max`.
            unsafe { pairs.add(n * 2).cast::<[u32; 2]>().write([ea, size]) };
            n += 1;
        }
        #[allow(clippy::cast_possible_truncation, reason = "at most the slots")]
        let n = n as u32;
        n
    }
}
