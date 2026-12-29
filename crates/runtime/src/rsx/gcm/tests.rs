use std::cell::RefCell;

use super::iomap::{Error, IO_WINDOW, IoMap, PAGE, SLOTS};
use super::tiles::{Placed, Regions, TileInfo, tiled_pitch};
use crate::hle::guest;

/// Guest copies of the tables: EA to IO, IO to EA.
const GUEST_IO: u32 = 0x4000;
const GUEST_EA: u32 = 0x6000;

fn map() -> Box<IoMap> {
    guest::reset();
    Box::new(IoMap::new())
}

/// As a title leaves it: an 8 MB window for the command buffer at IO 0.
fn started() -> Box<IoMap> {
    let m = map();
    assert!(m.init(0x4030_0000, 8 * PAGE));
    m
}

fn mapped(m: &IoMap) -> usize {
    m.mappings().count()
}

#[test]
fn nothing_is_mapped_before_init() {
    let m = map();
    assert_eq!(m.map_main(0x4000_0000, 2 * PAGE), Err(Error::NoPageTable));
    // The tables start as zeros, which read as "at page 0".
    assert_eq!(m.address_to_offset(0x1000_0000), Err(Error::Failure));
    assert_eq!(m.offset_to_address(0x10_0000), None);
    assert_eq!(mapped(&m), 0);
}

#[test]
fn maps_take_the_first_pages_that_hold_them_and_never_the_window() {
    let m = started();
    assert!(!m.init(0x5000_0000, PAGE), "a second init changes nothing");
    assert_eq!(m.map_main(0x40D0_0000, 6 * PAGE), Ok(0x80_0000));
    assert_eq!(m.map_main(0x4000_0000, 2 * PAGE), Ok(0xE0_0000));
    for io in (0..8 * PAGE).step_by(PAGE as usize) {
        assert_eq!(m.io_to_ea(io + 5), Some(0x4030_0005 + io));
        assert_eq!(m.address_to_offset(0x4030_0123 + io), Ok(io + 0x123));
    }
    assert_eq!(m.unmap(|x| x.ea == 0x40D0_0000), Ok(()));
    assert_eq!(m.map_main(0x5000_0000, 7 * PAGE), Ok(0x100_0000));
    assert_eq!(m.map_main(0x5100_0000, PAGE), Ok(0x80_0000));
}

#[test]
fn io_page_0_is_never_handed_out() {
    let m = map();
    assert!(m.init(0, 0));
    assert_eq!(m.map_main(0x5000_0000, PAGE), Ok(PAGE));
}

#[test]
fn a_full_window_refuses_and_leaks_nothing() {
    let m = started();
    for n in 0..248 {
        assert_eq!(m.map_main(0x6000_0000 + n * PAGE, PAGE), Ok((8 + n) * PAGE));
    }
    assert_eq!(m.free_space(), 0);
    assert_eq!(m.map_main(0x7000_0000, PAGE), Err(Error::NoPageTable));
    assert_eq!(mapped(&m), 249);
    assert_eq!(m.unmap(|x| x.ea == 0x6050_0000), Ok(()));
    assert_eq!(m.map_main(0x7000_0000, PAGE), Ok(13 * PAGE));
}

#[test]
fn a_strict_map_refuses_every_overlap_and_changes_nothing() {
    let m = started();
    assert_eq!(m.map(0x44E0_0000, 0xE00_0000, 2 * PAGE, true), Ok(()));
    for (ea, io, size, why) in [
        (0x4500_0001, 0xE20_0000, PAGE, Error::Alignment),
        (0x4500_0000, 0xE20_0001, PAGE, Error::Alignment),
        (0x4500_0000, 0xE20_0000, 0, Error::Alignment),
        (0xFFF0_0000, 0xE20_0000, 2 * PAGE, Error::InvalidValue),
        (0x4500_0000, 0xFF0_0000, 2 * PAGE, Error::InvalidValue),
        (0x4500_0000, 0xFFF0_0000, 2 * PAGE, Error::InvalidValue),
        (0x44F0_0000, 0x100_0000, PAGE, Error::Overlap),
        (0x44D0_0000, 0x100_0000, 4 * PAGE, Error::Overlap),
        (0x4500_0000, 0xE10_0000, PAGE, Error::Overlap),
        (0x4500_0000, 0xDF0_0000, 4 * PAGE, Error::Overlap),
    ] {
        assert_eq!(m.map(ea, io, size, true), Err(why));
        assert_eq!(mapped(&m), 2);
    }
    assert_eq!(m.map(0x4500_0000, 0xE20_0000, PAGE, true), Ok(()));
    assert_eq!(m.map(0x4510_0000, 0xFF0_0000, PAGE, true), Ok(()));
    assert_eq!(m.map(0x4500_0000, 0, PAGE, false), Err(Error::Overlap));
}

#[test]
fn the_slots_run_out_without_a_trace() {
    let m = map();
    for i in 0..SLOTS as u32 {
        assert_eq!(m.map(0x1000_0000 + i * PAGE, i * PAGE, PAGE, false), Ok(()));
    }
    assert_eq!(
        m.map(0x4000_0000, 0xF000_0000, PAGE, false),
        Err(Error::Failure)
    );
    assert_eq!(m.io_to_ea(0xF000_0000), None);
}

#[test]
fn an_address_maps_its_megabyte_once() {
    let m = started();
    assert_eq!(m.address_to_offset(0xC012_3456), Ok(0x12_3456));
    assert_eq!(m.address_to_offset(0x4B40_0040), Ok(0x80_0040));
    assert_eq!(m.address_to_offset(0x4B4F_0000), Ok(0x8F_0000));
    assert_eq!(mapped(&m), 2);
    assert_eq!(m.address_to_offset(0x40), Err(Error::InvalidValue));
    assert_eq!(m.address_to_offset(0xD000_0000), Err(Error::Failure));
}

/// The C went on answering with offsets of the start-up window after the title unmapped it, where
/// the RSX finds nothing.
#[test]
fn an_unmapped_window_gives_no_stale_offsets() {
    let m = started();
    assert_eq!(m.unmap(|x| x.ea == 0x4030_0000), Ok(()));
    let io = m.address_to_offset(0x4050_0010).unwrap_or(0);
    assert_eq!(m.io_to_ea(io), Some(0x4050_0010));
}

/// In C two threads that converted addresses in one new megabyte could each map it.
#[test]
fn threads_converting_one_new_megabyte_agree() {
    let m = started();
    std::thread::scope(|s| {
        for t in 0..4 {
            let m = &m;
            s.spawn(move || {
                for p in 0..200 {
                    let _ = m.address_to_offset(0x5000_0000 + p * PAGE + t);
                }
            });
        }
    });
    assert_eq!(mapped(&m), 201);
}

#[test]
fn the_titles_copy_follows_every_change() {
    let m = started();
    assert_eq!(m.publish(), (GUEST_IO, GUEST_EA));
    let io = m.map_main(0x7520_0000, 2 * PAGE).unwrap_or(0);
    assert_eq!(guest::r16(GUEST_IO + 0x753 * 2), (io >> 20) as u16 + 1);
    assert_eq!(guest::r16(GUEST_EA + (io >> 20) * 2), 0x752);
    assert_eq!(m.unmap(|x| x.io == io), Ok(()));
    assert_eq!(guest::r16(GUEST_IO + 0x753 * 2), 0xFFFF);
    assert_eq!(guest::r16(GUEST_EA + (io >> 20) * 2), 0xFFFF);
    // The C left the old window in the title's copy when it was brought up again.
    m.terminate();
    assert_eq!(guest::r16(GUEST_IO + 0x403 * 2), 0xFFFF);
    assert!(m.init(0x5000_0000, PAGE));
    assert_eq!(guest::r16(GUEST_IO + 0x500 * 2), 0);
}

/// The C cleared whole megabytes only, so the last, partial page stayed.
#[test]
fn unmapping_a_partial_page_unmaps_it() {
    let m = started();
    m.driver_map(0x5000_0000, 0x100_0000, PAGE + 0x1000);
    assert_eq!(m.io_to_ea(0x110_0000), Some(0x5010_0000));
    assert_eq!(m.unmap(|x| x.ea == 0x5000_0000), Ok(()));
    assert_eq!(m.io_to_ea(0x110_0000), None);
}

/// The C cleared the pages a later mapping had taken over.
#[test]
fn unmapping_leaves_the_pages_of_a_later_mapping() {
    let m = started();
    m.driver_map(0x5000_0000, 0x100_0000, 2 * PAGE);
    m.driver_map(0x6000_0000, 0x110_0000, PAGE);
    assert_eq!(m.unmap(|x| x.ea == 0x5000_0000), Ok(()));
    assert_eq!(m.io_to_ea(0x110_0000), Some(0x6000_0000));
    assert_eq!(m.ea_to_io(0x5010_0000), None);
}

/// In C the driver's unmap cleared the tables and kept the mapping: its slot was lost, and SPU
/// transfers into the old range were still taken for command buffers.
#[test]
fn the_drivers_unmap_gives_the_mapping_back() {
    let m = map();
    for _ in 0..2 * SLOTS {
        m.driver_map(0x5000_0000, 0x100_0000, 4 * PAGE);
        m.driver_unmap(0x100_0000, 4 * PAGE);
    }
    assert_eq!(mapped(&m), 0);
    assert_eq!(m.span_to_io(0x5000_0000, 16), None);

    m.driver_map(0x5000_0000, 0x100_0000, 4 * PAGE);
    m.driver_unmap(0x110_0000, PAGE);
    let left: Vec<_> = m.mappings().map(|x| (x.ea, x.io, x.size)).collect();
    let tail = (0x5020_0000, 0x120_0000, 2 * PAGE);
    assert_eq!(left, [(0x5000_0000, 0x100_0000, PAGE), tail]);
    let at = |io| m.io_to_ea(io);
    assert_eq!(
        [0x100_0000, 0x110_0000, 0x130_0000].map(at),
        [Some(0x5000_0000), None, Some(0x5030_0000)]
    );
    m.driver_unmap(0x110_0000, 0);
    assert_eq!(mapped(&m), 2);
}

/// Mapping more after a reservation made the C's subtraction wrap, and any size was granted.
#[test]
fn a_reservation_never_exceeds_what_is_free() {
    let m = started();
    assert_eq!(m.reserve(200 * PAGE), Ok(()));
    assert_eq!(m.map(0x5000_0000, 0x100_0000, 100 * PAGE, false), Ok(()));
    assert_eq!(m.reserve(IO_WINDOW), Err(Error::Failure));
    assert_eq!(m.unreserve(201 * PAGE), Err(Error::Failure));
    assert_eq!(m.unreserve(200 * PAGE), Ok(()));
    assert_eq!(m.reserve(148 * PAGE), Ok(()));
}

#[test]
fn a_span_is_found_when_all_of_it_is_mapped_in_one_piece() {
    let m = started();
    m.driver_map(0x5000_0000, 0x100_0000, PAGE);
    m.driver_map(0x5010_0000, 0x110_0000, PAGE);
    m.driver_map(0x5020_0000, 0x200_0000, PAGE);
    assert_eq!(m.span_to_io(0x500F_FFF0, 0x10), Some(0x10F_FFF0));
    // Two mappings the RSX sees side by side.
    assert_eq!(m.span_to_io(0x500F_FFF0, 0x20), Some(0x10F_FFF0));
    assert_eq!(m.span_to_io(0x501F_FFF0, 0x20), None);
    assert_eq!(m.span_to_io(0x502F_FFF0, 0x20), None);
}

#[test]
fn a_main_offset_asks_the_table_before_local_memory() {
    let m = started();
    let _ = m.address_to_offset(0xC000_0000);
    assert_eq!(m.resolve(false, 0x40), 0x4030_0040);
    assert_eq!(m.resolve(true, 0x40), 0xC000_0040);
    assert_eq!(m.resolve(false, 0x900_0000), 0xC900_0000);
    assert_eq!(m.resolve_io(0x900_0000), None);
}

#[test]
fn pitches_are_the_ones_the_rsx_tiles_at() {
    const VALID: [u32; 32] = [
        0x200, 0x300, 0x400, 0x500, 0x600, 0x700, 0x800, 0xA00, 0xC00, 0xD00, 0xE00, 0x1000,
        0x1400, 0x1800, 0x1A00, 0x1C00, 0x2000, 0x2800, 0x3000, 0x3400, 0x3800, 0x4000, 0x5000,
        0x6000, 0x6800, 0x7000, 0x8000, 0xA000, 0xC000, 0xD000, 0xE000, 0x1_0000,
    ];
    for size in 0..0x1_0100 {
        let want = VALID.into_iter().find(|&p| size != 0 && p >= size);
        assert_eq!(tiled_pitch(size), want.unwrap_or(0));
    }
    assert_eq!(tiled_pitch(u32::MAX), 0);
}

#[test]
fn each_change_to_a_tile_reaches_the_tiling() {
    let seen = RefCell::new(Vec::new());
    let publish = |i, p| seen.borrow_mut().push((i, p));
    let r = Regions::new();
    let t = TileInfo {
        tile: 1 | 0x400 << 8,
        pitch: 0x400,
        offset: 0x10_0000,
        size: 0x20_0000,
        bank: 2,
        bound: 1,
        ..TileInfo::default()
    };
    let placed = Placed {
        location: 1,
        offset: 0x10_0000,
        size: 0x20_0000,
        pitch: 0x400,
        bank: 2,
    };
    assert!(r.set_tile(3, t, publish));
    assert!(r.bind_tile(3, false, publish));
    assert!(r.bind_tile(3, true, publish));
    // cellGcmSetInvalidateTile: the C forgot the tile here and left it in force.
    assert!(r.set_tile(3, TileInfo::default(), publish));
    assert!(!r.bind_tile(15, true, publish));
    let on = (3, Some(placed));
    assert_eq!(seen.take(), [on, (3, None), on, (3, None)]);
}

/// The call has twelve arguments; the C read the last four from wherever the host kept them.
#[test]
fn set_zcull_takes_its_last_arguments_from_the_stack() {
    guest::reset();
    let mut c = crate::hle::Ctx::zeroed();
    c.gpr[1] = 0x800;
    for i in 0..8 {
        c.gpr[3 + i] = i as u64 + 1;
        guest::w64(0x870 + i as u32 * 8, i as u64 + 9);
    }
    (super::exports::STACK_ARG_EXPORTS[0].handler)(&mut c);
    assert_eq!(c.gpr[3], 0);
    let z = &super::REGIONS.zcull[1];
    let got: Vec<u32> = z
        .iter()
        .map(|w| w.load(std::sync::atomic::Ordering::Relaxed))
        .collect();
    assert_eq!(got, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0]);
}

/// The C handed the title a host pointer, cut to 32 bits.
#[test]
fn tile_info_is_in_guest_memory() {
    use super::exports::{cellGcmGetTileInfo, cellGcmSetTile};
    guest::reset();
    assert_eq!(cellGcmSetTile(14, 0, 0x1_0000, 0x1_0000, 0x200, 3, 0, 0), 0);
    let ea = cellGcmGetTileInfo(14);
    assert_eq!(ea, 0x2000 + 14 * 16);
    let regs = [0, 4, 8, 12].map(|n| guest::r32(ea + n));
    assert_eq!(regs, [0x200 << 8, 0x1_FFFF, 0x200, 3]);
    assert_eq!(cellGcmGetTileInfo(15), 0);
}

/// Names and sizes a capture made before still asks for.
#[test]
fn a_capture_finds_the_names_it_had() {
    let got: std::collections::HashMap<_, _> = super::capture::vars()
        .iter()
        // SAFETY: each has a literal's name.
        .map(|c| unsafe {
            let name = std::ffi::CStr::from_ptr(c.name);
            (name.to_str().unwrap_or(""), c.bytes)
        })
        .collect();
    for (name, bytes) in [
        ("s_gcm_initialized", 4),
        ("s_config", 24),
        ("s_local_offset_page", 1024),
        ("s_io_address_table", 131_072),
        ("s_ea_address_table", 131_072),
        ("s_local_mem_allocated", 4),
        ("s_io_mappings", 8192),
        ("s_io_mapping_count", 4),
        ("s_io_mapping_hw", 4),
        ("s_io_map_reserved", 4),
        ("s_offset_tables_published", 4),
        ("s_tiles", 540),
        ("s_zcull", 384),
        ("s_gcm2d", 24),
        ("s_nv3089", 56),
        ("s_nv309e", 16),
        ("s_nv0039", 36),
        ("s_subch1_obj", 4),
        ("s_park_src_ea", 4),
        ("s_park_dst_ea", 4),
        ("s_park_ea_bytes", 4),
        ("s_park_ea_id", 4),
        ("rsx_semaphore_context", 4),
        ("rsx_semaphore_offset", 4),
        ("rsx_notify_context", 4),
        ("s_gcm_context_ea", 4),
        ("s_gcm_ctx_out_ea", 4),
        ("s_gcm_syscall_mode", 4),
        ("s_seg_size", 4),
        ("s_ring_begin", 4),
        ("s_ring_end", 4),
        ("s_fifo_recycle_waiting", 4),
        ("s_fifo_flips_queued", 4),
        ("s_fifo_flips_reached", 4),
        ("s_ref_q", 16_384),
        ("s_ref_qhead", 4),
        ("s_ref_qtail", 4),
        ("s_spu_blk", 128),
        ("s_spu_blk_w", 4),
        ("s_state", size_of::<crate::rsx::state::State>() as u32),
        ("s_inited", 4),
        ("g_rsx_last_reference", 4),
        ("g_gcm_fifo_drained_ea", 4),
        ("s_fifo_getoff", 4),
        ("s_fifo_calloff", 4),
        ("s_get_published", 4),
        ("s_last_ring_off", 4),
        ("s_sema_offset", 4),
        ("s_fifo_sema_wait", 4),
        ("s_sema_blocked_pass", 4),
        ("s_park_pass", 4),
        ("s_report_hold_pass", 4),
        ("park_off", 4),
        ("park_put", 4),
        ("park_since", 8),
        ("s_fifo_back_jumps", 4),
        ("s_flip_mode", 4),
        ("s_flip_status", 4),
        ("s_flip_req_seq", 4),
        ("s_flip_tick_seq", 4),
        ("s_flip_request_count", 4),
        ("s_flip_pending", 4),
        ("s_fifo_flips_completed", 4),
        ("s_flip_direct_pending", 4),
        ("s_last_flip_time", 8),
        ("s_vblank_count", 4),
        ("s_gcm_pending", 4),
    ] {
        assert_eq!(got.get(name), Some(&bytes), "{name}");
    }
}

mod reports {
    use super::super::reports::{COUNT, Reports, address, time, value};
    use crate::hle::guest;

    const LOCAL: u32 = 0;
    const MAIN: u32 = 1;
    const LOCAL_AREA: u32 = 0x10_1000;
    const VISIBLE: u32 = 1 << 24;

    fn fresh() -> Reports {
        guest::reset();
        guest::grow(0x20_2000);
        Reports::new()
    }

    /// The first megabyte of IO space at guest page 0, nothing else.
    fn low(io: u32) -> Option<u32> {
        (io < 0x10_0000).then_some(io)
    }
    fn none(_: u32) -> Option<u32> {
        None
    }
    fn after(now: u64) -> impl Fn(u64) -> u64 {
        move |last| now.max(last + 1)
    }

    /// The C kept the local reports in the host's memory and gave the title its address cut to
    /// 32 bits.
    #[test]
    fn a_local_report_is_where_the_title_is_told_it_is() {
        let r = fresh();
        r.write(VISIBLE | 0x7F0, after(5_000), none);
        let ea = address(0x7F, LOCAL, none).unwrap();
        assert_eq!(ea, LOCAL_AREA + 0x7F0);
        assert_eq!(
            (guest::r64(ea), guest::r64(ea + 8)),
            (5_000, 0xFFFF_0000_0000)
        );
        assert_eq!(value(0x7F, LOCAL, none), 0xFFFF);
        // Of another kind than Z-pass.
        r.write(2 << 24 | 0x7F0, after(1), none);
        assert_eq!(value(0x7F, LOCAL, none), 0);
        assert_eq!(guest::r64(ea), 5_001, "times rise");
        assert_eq!(address(COUNT, LOCAL, none), None);
        assert_eq!(address(COUNT - 1, LOCAL, none), Some(LOCAL_AREA + 0xF_FFF0));
        assert_eq!(value(COUNT, LOCAL, none), 0);
    }

    /// The C wrote a main-memory report over the local one of the same number as well.
    #[test]
    fn a_main_memory_report_leaves_the_local_one_alone() {
        let r = fresh();
        r.write(VISIBLE | 0x40, after(7_000), low);
        for dma in [0xFEED_0001, 0xBAD6_8000] {
            r.dma.store(dma, std::sync::atomic::Ordering::Relaxed);
            r.write(2 << 24 | 0x40, after(9_000_000), low);
        }
        // Microseconds, never 0, for a title that polls it.
        assert_eq!(guest::r64(0x40), 1 << 63 | 9_000);
        assert_eq!(value(4, MAIN, low), 0);
        assert_eq!(value(4, LOCAL, low), 0xFFFF);
        assert_eq!(guest::r64(LOCAL_AREA + 0x40), 7_000);
        assert_eq!(address(4, MAIN, low), Some(0x40));
        r.dma
            .store(0x6662_6660, std::sync::atomic::Ordering::Relaxed);
        r.write(VISIBLE | 0x50, after(1), low);
        assert_eq!(value(5, LOCAL, low), 0xFFFF);
        assert_eq!(guest::r64(0x50), 0);
    }

    #[test]
    fn the_report_range_comes_before_the_offset_itself() {
        let r = fresh();
        r.dma
            .store(0xFEED_0001, std::sync::atomic::Ordering::Relaxed);
        let both = |io: u32| match io {
            0x0E00_0000..0x0E10_0000 => Some(io - 0x0E00_0000 + 0x8000),
            _ => low(io),
        };
        r.write(VISIBLE | 0x20, after(4_000), both);
        assert_eq!((guest::r64(0x8020), guest::r64(0x20)), (1 << 63 | 4, 0));
        assert_eq!(address(2, MAIN, both), Some(0x8020));
        // Mapped nowhere: the title finds it in the local area, by either location.
        r.write(VISIBLE | 0x20, after(6_000), none);
        assert_eq!(address(2, MAIN, none), Some(LOCAL_AREA + 0x20));
        assert_eq!(time(2, MAIN, || 1, none), 6_000);
    }

    /// The C answered with the time of the call, and stored it over the report.
    #[test]
    fn a_time_is_when_the_rsx_wrote_the_report() {
        let r = fresh();
        r.write(VISIBLE | 0x30, after(5_000), none);
        assert_eq!(time(3, LOCAL, || 99_000, none), 5_000);
        assert_eq!(time(4, LOCAL, || 99_000, none), 99_000, "never written");
        assert_eq!(guest::r64(LOCAL_AREA + 0x40), 0);
        assert_eq!(time(COUNT, LOCAL, || 99_000, none), 0);
        r.dma
            .store(0xFEED_0001, std::sync::atomic::Ordering::Relaxed);
        r.write(VISIBLE | 0x30, after(8_000), low);
        assert_eq!(time(3, MAIN, || 99_000, low), 8_000);
    }

    #[test]
    fn a_reset_clears_the_reports_and_goes_back_to_the_local_area() {
        let r = fresh();
        r.write(VISIBLE | 0x30, after(5_000), none);
        r.dma
            .store(0xFEED_0001, std::sync::atomic::Ordering::Relaxed);
        r.reset();
        assert_eq!((value(3, LOCAL, none), time(3, LOCAL, || 7, none)), (0, 7));
        r.write(VISIBLE | 0x30, after(1), low);
        assert_eq!(value(3, LOCAL, low), 0xFFFF);
    }
}

mod displays {
    use super::super::displays::{Displays, Info, guest_address};
    use crate::hle::guest;

    /// The C gave the title the address of its own array, cut to 32 bits.
    #[test]
    fn the_title_reads_its_buffers_in_guest_memory() {
        guest::reset();
        let d = Displays::new();
        let info = Info {
            offset: 0x20_0000,
            pitch: 5120,
            width: 1280,
            height: 720,
        };
        assert!(d.register(2, info));
        assert!(!d.register(8, info));
        assert_eq!((d.get(2), d.get(1), d.get(8)), (Some(info), None, None));
        assert!(d.each().eq([(2, info)]));
        let row =
            |id: u32| std::array::from_fn(|i| guest::r32(guest_address() + id * 16 + i as u32 * 4));
        assert_eq!(row(2), [0x20_0000, 5120, 1280, 720]);
        assert_eq!(row(3), [0; 4], "nothing past it");
        d.reset();
        assert_eq!((d.get(2), row(2)), (None, [0; 4]));
    }
}

mod handlers {
    use super::super::handlers::{Handler, Handlers, Pending};
    use crate::hle::guest;

    #[test]
    fn a_user_command_is_taken_once_and_the_last_one_wins() {
        let p = Pending::new();
        assert_eq!(p.take(), None);
        p.post(1);
        p.post(0xAA);
        assert_eq!(p.take(), Some(0xAA));
        assert_eq!(p.take(), None);
        p.post(0);
        assert_eq!(p.take(), Some(0), "command 0 is a command");
    }

    #[test]
    fn a_descriptor_overwritten_with_0_is_put_back_when_asked() {
        guest::reset();
        let h = Handler::default();
        guest::w32(0x100, 0x1234);
        h.set(0x100);
        guest::w32(0x100, 0);
        assert_eq!((h.get(false), guest::r32(0x100)), (0x100, 0));
        assert_eq!((h.get(true), guest::r32(0x100)), (0x100, 0x1234));
    }

    /// After `cellGcmTerminate` the C went on calling the handlers of the run before.
    #[test]
    fn a_reset_forgets_every_handler() {
        guest::reset();
        let h = Handlers::new();
        let all = [&h.flip, &h.vblank, &h.user];
        for x in all {
            x.set(0x200);
        }
        h.reset();
        assert_eq!(all.map(|x| x.get(false)), [0; 3]);
    }
}

/// What was found through the table must be found again when it moves.
#[test]
fn every_change_of_a_page_is_counted() {
    let m = started();
    let mut last = m.changes();
    let mut moved = || {
        let now = m.changes();
        std::mem::replace(&mut last, now) != now
    };
    assert!(!moved());
    m.map(0x44E0_0000, 0xE00_0000, PAGE, true).unwrap();
    assert!(moved());
    m.unmap(|x| x.ea == 0x44E0_0000).unwrap();
    assert!(moved());
    m.driver_map(0x4500_0000, 0xE00_0000, 2 * PAGE);
    assert!(moved());
    m.driver_unmap(0xE00_0000, PAGE);
    assert!(moved());
    m.address_to_offset(0x4600_0000).unwrap();
    assert!(moved());
    m.address_to_offset(0x4600_0000).unwrap();
    assert!(!moved(), "it was mapped already");
    m.terminate();
    assert!(moved());
}
