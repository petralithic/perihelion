//! The firmware functions, under their own names.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use super::displays::{self, Info};
use super::iomap::{Error, IO_WINDOW};
use super::reports;
use super::ring::CONTROL;
use super::tiles::{TileInfo, Zcull, tiled_pitch};
use super::{DISPLAYS, FLIPS, Game, HANDLERS, MAP, PUMP, REGIONS, RING, publish, pump, session};
use crate::hle::{CELL_OK, Ctx, Export, guest};
use crate::lv2::cell::{env_on, first, verbose};

/// The IO page of the notify area, where NV4097_NOTIFY writes, and its slots.
const NOTIFY_IO: u32 = 0x0F10_0000;
const NOTIFY_SLOT: u32 = 0x40;
const NOTIFY_SLOTS: u32 = 256;
/// `CELL_GCM_IOMAP_FLAG_STRICT_ORDERING`, the one flag there is.
const STRICT_ORDERING: u32 = 2;
/// The guest's copy of the tile registers, in the HLE window past the labels.
const GUEST_TILES: u32 = 0x1000;
/// `CELL_GCM_LOCATION_LOCAL`.
const LOCAL: u32 = 0;

pub static EXPORTS: &[Export] = crate::hle_exports![
    cellGcmInit,
    cellGcmTerminate,
    cellGcmGetConfiguration,
    cellGcmMapLocalMemory,
    cellGcmGetOffsetTable,
    cellGcmAddressToOffset,
    cellGcmIoOffsetToAddress,
    cellGcmMapMainMemory,
    cellGcmMapEaIoAddress,
    cellGcmMapEaIoAddressWithFlags,
    cellGcmUnmapEaIoAddress,
    cellGcmUnmapIoAddress,
    cellGcmGetMaxIoMapSize,
    cellGcmReserveIoMapSize,
    cellGcmUnreserveIoMapSize,
    cellGcmSortRemapEaIoAddress,
    cellGcmGetNotifyDataAddress,
    cellGcmSetTile,
    cellGcmSetTileInfo,
    cellGcmBindTile,
    cellGcmUnbindTile,
    cellGcmSetInvalidateTile,
    cellGcmGetTileInfo,
    cellGcmGetTiledPitchSize,
    cellGcmBindZcull,
    cellGcmUnbindZcull,
    cellGcmGetZcullInfo,
    cellGcmGetLabelAddress,
    cellGcmGetControlRegister,
    cellGcmGetReportDataAddress,
    cellGcmGetReportDataAddressLocation,
    cellGcmGetReport,
    cellGcmGetReportDataLocation,
    cellGcmGetTimeStamp,
    cellGcmGetTimeStampLocation,
    cellGcmSetDisplayBuffer,
    cellGcmGetDisplayInfo,
    cellGcmGetDisplayBufferByFlipIndex,
    cellGcmGetCurrentDisplayBufferId,
    cellGcmSetFlipMode,
    cellGcmSetWaitFlip,
    cellGcmSetWaitFlipUnsafe,
    cellGcmResetFlipStatus,
    cellGcmSetFlipStatus,
    cellGcmGetFlipStatus,
    cellGcmSetFlip,
    cellGcmSetFlipImmediate,
    cellGcmSetFlipCommand,
    cellGcmSetFlipCommandWithWaitLabel,
    _cellGcmSetFlipCommand,
    _cellGcmSetFlipCommandWithWaitLabel,
    cellGcmSetPrepareFlip,
    cellGcmGetLastFlipTime,
    cellGcmGetVBlankCount,
    cellGcmSetFlipHandler,
    cellGcmSetVBlankHandler,
    cellGcmSetSecondVHandler,
    cellGcmSetUserHandler,
    cellGcmSetGraphicsHandler,
    cellGcmSetQueueHandler,
    cellGcmSetUserCommand,
    cellGcmSetDefaultCommandBuffer,
    cellGcmSetDebugOutputLevel,
    cellGcmSetDefaultFifoSize,
    cellGcmInitDefaultFifoMode,
    cellGcmSetSecondVFrequency,
    cellGcmSetVBlankFrequency,
    cellGcmGetDefaultCommandWordSize,
    cellGcmGetDefaultSegmentWordSize,
    cellGcmGetCurrentField,
    cellGcmCallback,
    cellGcmDumpGraphicsError,
];

/// Twelve arguments: the last four are in the caller's parameter save area.
pub static STACK_ARG_EXPORTS: &[Export] = &[Export {
    name: c"cellGcmSetZcull",
    handler: set_zcull,
}];

const INVALID_VALUE: i32 = Error::InvalidValue.code();

fn status(r: Result<(), Error>) -> i32 {
    r.map_or_else(Error::code, |()| CELL_OK)
}

/// `CELL_OK` when there is such a region.
const fn found(there: bool) -> i32 {
    if there { CELL_OK } else { INVALID_VALUE }
}

pub fn cellGcmInit(cmd_size: u32, io_size: u32, io_address: u32) -> i32 {
    session::init(cmd_size, io_size, io_address)
}

pub fn cellGcmTerminate() {
    session::terminate();
}

pub fn cellGcmGetConfiguration(config: u32) -> i32 {
    if config == 0 {
        return INVALID_VALUE;
    }
    let c = &MAP.config;
    let words = [
        &c.local_address,
        &c.io_address,
        &c.local_size,
        &c.io_size,
        &c.memory_frequency,
        &c.core_frequency,
    ];
    for (ea, w) in (config..).step_by(4).zip(words) {
        guest::w32(ea, w.load(Relaxed));
    }
    CELL_OK
}

pub fn cellGcmMapLocalMemory(address: u32, size: u32) -> i32 {
    if address == 0 || size == 0 {
        return INVALID_VALUE;
    }
    guest::w32(address, MAP.config.local_address.load(Relaxed));
    guest::w32(size, MAP.config.local_size.load(Relaxed));
    CELL_OK
}

/// The struct holds two guest addresses.
pub fn cellGcmGetOffsetTable(table: u32) -> i32 {
    if table == 0 {
        return INVALID_VALUE;
    }
    let (io, ea) = MAP.publish();
    guest::w32(table, io);
    guest::w32(table + 4, ea);
    CELL_OK
}

pub fn cellGcmAddressToOffset(address: u32, offset: u32) -> i32 {
    if offset == 0 {
        return INVALID_VALUE;
    }
    let r = MAP.address_to_offset(address);
    guest::w32(offset, r.unwrap_or(0));
    status(r.map(drop))
}

pub fn cellGcmIoOffsetToAddress(io: u32, ea: u32) -> i32 {
    if ea == 0 {
        return INVALID_VALUE;
    }
    let r = MAP.offset_to_address(io);
    if r.is_none() {
        println!("[cellGcmSys] WARNING: IoOffsetToAddress failed for 0x{io:08X}");
    }
    guest::w32(ea, r.unwrap_or(0));
    status(r.map(drop).ok_or(Error::Failure))
}

/// Refusals are logged with what was asked: one that is not looks like a title that never asked.
pub fn cellGcmMapMainMemory(ea: u32, size: u32, offset: u32) -> i32 {
    let r = if offset == 0 {
        Err(Error::InvalidValue)
    } else {
        MAP.map_main(ea, size)
    };
    match r {
        Ok(io) => {
            println!("[cellGcmSys] MapMainMemory(ea=0x{ea:08X}, size=0x{size:X}) -> io 0x{io:08X}");
            guest::w32(offset, io);
        }
        Err(e) => {
            println!("[cellGcmSys] MapMainMemory(ea=0x{ea:08X}, size=0x{size:X}) REFUSED: {e:?}");
        }
    }
    status(r.map(drop))
}

fn map(ea: u32, io: u32, size: u32, strict: bool) -> i32 {
    let r = MAP.map(ea, io, size, strict);
    println!("[cellGcmSys] MapEaIoAddress(ea=0x{ea:08X}, io=0x{io:08X}, size=0x{size:X}) -> {r:?}");
    status(r)
}

pub fn cellGcmMapEaIoAddress(ea: u32, io: u32, size: u32) -> i32 {
    map(ea, io, size, false)
}

/// The FIFO reads main memory in order anyway, so the ordering asked for is the one there is.
pub fn cellGcmMapEaIoAddressWithFlags(ea: u32, io: u32, size: u32, flags: u32) -> i32 {
    if flags != STRICT_ORDERING {
        return INVALID_VALUE;
    }
    map(ea, io, size, true)
}

pub fn cellGcmUnmapEaIoAddress(ea: u32) -> i32 {
    println!("[cellGcmSys] UnmapEaIoAddress(ea=0x{ea:08X})");
    status(MAP.unmap(|m| m.ea == ea))
}

pub fn cellGcmUnmapIoAddress(io: u32) -> i32 {
    println!("[cellGcmSys] UnmapIoAddress(io=0x{io:08X})");
    status(MAP.unmap(|m| m.io == io))
}

pub fn cellGcmGetMaxIoMapSize() -> u32 {
    let n = MAP.free_space();
    debug_assert!(n <= IO_WINDOW);
    n
}

pub fn cellGcmReserveIoMapSize(size: u32) -> i32 {
    status(MAP.reserve(size))
}

pub fn cellGcmUnreserveIoMapSize(size: u32) -> i32 {
    status(MAP.unreserve(size))
}

/// Sorts libgcm's own list; there is nothing to sort here.
pub const fn cellGcmSortRemapEaIoAddress() {}

/// 0 when the title has not mapped the notify page, as in libgcm. The title marks a slot
/// pending there and waits for the RSX to clear it.
pub fn cellGcmGetNotifyDataAddress(index: u32) -> u32 {
    if index >= NOTIFY_SLOTS {
        return 0;
    }
    MAP.io_to_ea(NOTIFY_IO)
        .map_or(0, |ea| ea + index * NOTIFY_SLOT)
}

/// Binds the tile as well, so a title that never calls `cellGcmBindTile` has it in force.
#[allow(clippy::too_many_arguments, reason = "the firmware's arguments")]
pub fn cellGcmSetTile(
    index: u8,
    location: u8,
    offset: u32,
    size: u32,
    pitch: u32,
    comp: u8,
    base: u16,
    bank: u8,
) -> i32 {
    if verbose() {
        println!(
            "[cellGcmSys] SetTile(index={index}, loc={location}, offset=0x{offset:X}, size=0x{size:X}, pitch={pitch})"
        );
    }
    let t = TileInfo {
        tile: u32::from(location) | pitch << 8,
        limit: offset.wrapping_add(size).wrapping_sub(1),
        pitch,
        format: comp.into(),
        offset,
        size,
        base: base.into(),
        bank: bank.into(),
        bound: u32::from(pitch > 0),
    };
    found(REGIONS.set_tile(index, t, publish))
}

#[allow(clippy::too_many_arguments, reason = "the firmware's arguments")]
pub fn cellGcmSetTileInfo(
    index: u8,
    location: u8,
    offset: u32,
    size: u32,
    pitch: u32,
    comp: u8,
    base: u16,
    bank: u8,
) -> i32 {
    cellGcmSetTile(index, location, offset, size, pitch, comp, base, bank)
}

pub fn cellGcmBindTile(index: u8) -> i32 {
    found(REGIONS.bind_tile(index, true, publish))
}

pub fn cellGcmUnbindTile(index: u8) -> i32 {
    found(REGIONS.bind_tile(index, false, publish))
}

pub fn cellGcmSetInvalidateTile(index: u8) -> i32 {
    found(REGIONS.set_tile(index, TileInfo::default(), publish))
}

/// The guest's copy of the tile's registers, 0 for an index there is none of.
pub fn cellGcmGetTileInfo(index: u8) -> u32 {
    let Some(t) = REGIONS.tile(index) else {
        return 0;
    };
    let ea = super::window() + GUEST_TILES + u32::from(index) * 16;
    for (at, v) in (ea..).step_by(4).zip([t.tile, t.limit, t.pitch, t.format]) {
        guest::w32(at, v);
    }
    ea
}

/// The pitch itself, not a status: 0 only when `size` is past the largest.
pub fn cellGcmGetTiledPitchSize(size: u32) -> u32 {
    tiled_pitch(size)
}

fn set_zcull(c: &mut Ctx) {
    // Arguments nine to twelve, 64 bits each, from 0x70 above the stack pointer.
    #[allow(clippy::cast_possible_truncation, reason = "32-bit guest values")]
    let (index, sp) = (c.arg32(0) as u8, c.gpr[1] as u32);
    let z: Zcull = std::array::from_fn(|i| match i + 1 {
        n @ 1..8 => c.arg32(n),
        n => guest::r32(sp.wrapping_add(0x70 + (n as u32 - 8) * 8 + 4)),
    });
    if verbose() {
        println!(
            "[cellGcmSys] SetZcull(index={index}, offset=0x{:X}, {}x{})",
            z[0], z[1], z[2]
        );
    }
    c.gpr[3] = i64::from(found(REGIONS.set_zcull(index, z))).cast_unsigned();
}

pub fn cellGcmBindZcull(index: u8) -> i32 {
    found(REGIONS.bind_zcull(index, true))
}

pub fn cellGcmUnbindZcull(index: u8) -> i32 {
    found(REGIONS.bind_zcull(index, false))
}

/// Not carried out: the registers a title reads here are not modelled.
pub fn cellGcmGetZcullInfo(index: u8) -> u32 {
    static LOGS: AtomicU32 = AtomicU32::new(0);
    if first(&LOGS, 4) {
        println!("[cellGcmSys] WARNING: GetZcullInfo({index}) is not implemented");
    }
    0
}

/// Labels are 16 bytes apart at the start of the HLE window, where the RSX releases them.
pub fn cellGcmGetLabelAddress(index: u8) -> u32 {
    let ea = super::window() + u32::from(index) * 16;
    if verbose() {
        println!("[cellGcmSys] GetLabelAddress(0x{index:X}) -> 0x{ea:08X}");
    }
    ea
}

/// The put, get and ref words the title kicks the FIFO with and waits on.
pub fn cellGcmGetControlRegister() -> u32 {
    super::window() + CONTROL
}

pub fn cellGcmGetReportDataAddress(index: u32) -> u32 {
    cellGcmGetReportDataAddressLocation(index, LOCAL)
}

/// 0 for an index there is none of.
pub fn cellGcmGetReportDataAddressLocation(index: u32, location: u32) -> u32 {
    reports::address(index, location, |io| MAP.io_to_ea(io)).unwrap_or(0)
}

/// The value alone: the RSX stores every kind of report the same way.
pub fn cellGcmGetReport(_kind: u32, index: u32) -> u32 {
    cellGcmGetReportDataLocation(index, LOCAL)
}

pub fn cellGcmGetReportDataLocation(index: u32, location: u32) -> u32 {
    reports::value(index, location, |io| MAP.io_to_ea(io))
}

pub fn cellGcmGetTimeStamp(index: u32) -> u64 {
    cellGcmGetTimeStampLocation(index, LOCAL)
}

/// `location` is where the report is, not an address to store to: a title that passes main
/// memory, 1, had four bytes written at guest address 1.
pub fn cellGcmGetTimeStampLocation(index: u32, location: u32) -> u64 {
    reports::time(index, location, crate::clock::guest_ns, |io| {
        MAP.io_to_ea(io)
    })
}

pub fn cellGcmSetDisplayBuffer(id: u32, offset: u32, pitch: u32, width: u32, height: u32) -> i32 {
    let d = Info {
        offset,
        pitch,
        width,
        height,
    };
    found(super::set_display_buffer(id, d))
}

/// The array of all eight. It takes no argument.
pub fn cellGcmGetDisplayInfo() -> u32 {
    displays::guest_address()
}

/// A buffer's id, not its address. The RSX's queue of flips is not modelled, so there is none.
pub fn cellGcmGetDisplayBufferByFlipIndex(index: u32) -> i32 {
    static LOGS: AtomicU32 = AtomicU32::new(0);
    if first(&LOGS, 4) {
        println!("[cellGcmSys] WARNING: GetDisplayBufferByFlipIndex({index}) is not implemented");
    }
    -1
}

/// The id goes to `id`, a byte, as PSL1GHT's `gcm_sys.h` declares it.
pub fn cellGcmGetCurrentDisplayBufferId(id: u32) -> i32 {
    if id == 0 {
        return INVALID_VALUE;
    }
    #[allow(clippy::cast_possible_truncation, reason = "below 8")]
    guest::w8(id, DISPLAYS.current.load(Relaxed) as u8);
    CELL_OK
}

/// Kept, not acted on: a port's display clock sets the pace.
pub fn cellGcmSetFlipMode(mode: u32) {
    println!("[cellGcmSys] SetFlipMode(mode={mode})");
    FLIPS.mode.store(mode, Relaxed);
}

pub fn cellGcmSetWaitFlip() {
    FLIPS.wait(pump::pump, std::thread::sleep);
}

/// The same without libgcm's check for room in the command buffer. No command is written here.
pub fn cellGcmSetWaitFlipUnsafe() {
    cellGcmSetWaitFlip();
}

pub fn cellGcmResetFlipStatus() {
    FLIPS.expect();
}

/// To done. It takes no argument (`gcm_sys.h`).
pub fn cellGcmSetFlipStatus() {
    FLIPS.set_done();
}

/// As it is: when each poll completed the flip, no title that waits for it was paced at all.
pub fn cellGcmGetFlipStatus() -> u32 {
    FLIPS.status()
}

/// Without waiting for what is in `context`.
pub fn cellGcmSetFlip(_context: u32, id: u32) -> i32 {
    session::flip_now(id)
}

pub fn cellGcmSetFlipImmediate(id: u32) -> i32 {
    session::flip_now(id)
}

pub fn cellGcmSetFlipCommand(id: u32) -> i32 {
    session::flip_now(id)
}

pub fn cellGcmSetFlipCommandWithWaitLabel(id: u32, label: u32, value: u32) -> i32 {
    session::flip_after(id, label, value)
}

pub fn _cellGcmSetFlipCommand(context: u32, id: u32) -> i32 {
    session::flip_in(context, id, None)
}

pub fn _cellGcmSetFlipCommandWithWaitLabel(context: u32, id: u32, label: u32, value: u32) -> i32 {
    session::flip_in(context, id, Some((label, value)))
}

pub fn cellGcmSetPrepareFlip(_context: u32, id: u32) -> i32 {
    session::prepare_flip(id)
}

/// When the last flip was asked for, in ns on the guest's clock.
pub fn cellGcmGetLastFlipTime() -> u64 {
    FLIPS.last_time.load(Relaxed)
}

pub fn cellGcmGetVBlankCount() -> u64 {
    PUMP.vblanks.load(Relaxed).into()
}

pub fn cellGcmSetFlipHandler(opd: u32) {
    println!("[cellGcmSys] SetFlipHandler(opd=0x{opd:08X})");
    HANDLERS.flip.set(opd);
}

pub fn cellGcmSetVBlankHandler(opd: u32) {
    println!("[cellGcmSys] SetVBlankHandler(opd=0x{opd:08X})");
    HANDLERS.vblank.set(opd);
}

pub fn cellGcmSetUserHandler(opd: u32) {
    println!("[cellGcmSys] SetUserHandler(opd=0x{opd:08X})");
    HANDLERS.user.set(opd);
}

/// Settings nothing here acts on. The line says that the title asked.
macro_rules! accepted {
    ($($(#[$doc:meta])* $f:ident $(-> $ok:expr)?;)*) => {$(
        $(#[$doc])*
        pub fn $f(value: u32) -> accepted!(@ty $($ok)?) {
            println!("[cellGcmSys] {}(0x{value:X})", &stringify!($f)["cellGcm".len()..]);
            $($ok)?
        }
    )*};
    (@ty) => { () };
    (@ty $ok:expr) => { i32 };
}

accepted! {
    /// No second vblank is delivered.
    cellGcmSetSecondVHandler;
    cellGcmSetSecondVFrequency;
    cellGcmSetVBlankFrequency;
    /// There are no graphics errors to report.
    cellGcmSetGraphicsHandler;
    /// The flip queue's handler. The queue is not modelled.
    cellGcmSetQueueHandler;
    cellGcmSetDebugOutputLevel;
    cellGcmInitDefaultFifoMode;
    cellGcmSetDefaultFifoSize -> CELL_OK;
}

/// Puts the command into the title's command buffer. The RSX raises the interrupt when it gets
/// there, and the title's handler is called ([`super::user_command`]).
pub fn cellGcmSetUserCommand(context: u32, command: u32) {
    /// `GCM_SET_USER_COMMAND`.
    const METHOD: u32 = 0xEB00;
    static LOGS: AtomicU32 = AtomicU32::new(0);
    let full = |callback| guest::call(callback, &[context.into(), 2]);
    let walker = &crate::rsx::walker::drain::REGS;
    if !RING.write_method(&Game, walker, context, (METHOD, command), full) && first(&LOGS, 4) {
        println!("[cellGcmSys] SetUserCommand(0x{command:X}): no room in context 0x{context:08X}");
    }
}

/// `GCM_DEFAULT_CTX_REPOINT=1` does what the firmware does: `gCellGcmCurrentContext` is the context
/// `cellGcmInit` made again, from its start. It ended Virtua Fighter 5's "Command Buffer Overflow".
/// Off by default, for a title may hold pointers into the buffer it leaves.
pub fn cellGcmSetDefaultCommandBuffer() {
    static ON: OnceLock<bool> = OnceLock::new();
    println!("[cellGcmSys] SetDefaultCommandBuffer");
    if env_on(&ON, "GCM_DEFAULT_CTX_REPOINT") {
        RING.use_default(&Game);
    }
}

pub const fn cellGcmGetDefaultCommandWordSize() -> u32 {
    0x400
}

pub const fn cellGcmGetDefaultSegmentWordSize() -> u32 {
    0x100
}

/// Always 0: the picture is progressive.
pub const fn cellGcmGetCurrentField() -> u32 {
    0
}

/// libgcm's own buffer-full callback. The one a context gets here is [`super::recycle`].
pub const fn cellGcmCallback(_context: u32, _count: u32) -> i32 {
    CELL_OK
}

pub const fn cellGcmDumpGraphicsError() {}
