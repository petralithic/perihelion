//! cellGcmSys: the firmware library a title draws with, and the state the RSX side keeps for it.
//!
//! - [`iomap`]: the configuration and the IO address space, which of main memory's megabytes the
//!   RSX sees at which offset.
//! - [`tiles`]: the tile and Z-cull regions.
//! - [`reports`]: what `GET_REPORT` writes.
//! - [`displays`]: the display buffers.
//! - [`handlers`]: the callbacks, and the user command that waits for one.
//! - [`transfer`] and [`blit`]: the 2D and copy engines, on [`game`]'s memory and draw engine.
//! - [`ring`]: the title's command buffer, and flips queued in it.
//! - [`refs`]: the reference values on their way to the title.
//! - [`spu_blocks`], [`resync`] and [`trail`]: a walker that cannot go on.
//! - [`kick`]: waking the walker, and waiting for it.
//! - [`flips`]: flips, from the request to the status the title polls.
//! - [`pump`]: vblanks, flips and user commands on their way to the title's callbacks.
//! - [`session`]: `cellGcmInit`, `cellGcmTerminate`, and flips through all of the above.
//! - [`exports`]: the firmware functions over these.
//! - `ffi`: what the draw engine, the Vulkan backend and a port call. `capture`: the state a GPU
//!   capture records.
//!
//! Each piece of state has one owner.

pub mod blit;
pub(crate) mod capture;
pub mod displays;
pub mod exports;
pub(in crate::rsx) mod ffi;
pub mod flips;
mod game;
pub mod handlers;
pub mod iomap;
pub mod kick;
pub mod pump;
pub mod refs;
pub mod reports;
pub mod resync;
pub mod ring;
pub mod session;
pub mod spu_blocks;
pub mod tiles;
pub mod trail;
pub mod transfer;

use displays::Displays;
use flips::Flips;
use handlers::{Handlers, Pending};
use iomap::IoMap;
use pump::Pump;
use refs::References;
use reports::Reports;
use ring::Ring;
pub use ring::{Game, World};
use spu_blocks::SpuBlocks;
use tiles::Regions;
use transfer::Engines;

pub(in crate::rsx) static MAP: IoMap = IoMap::new();
static REGIONS: Regions = Regions::new();
pub(in crate::rsx) static DISPLAYS: Displays = Displays::new();
static REPORTS: Reports = Reports::new();
static HANDLERS: Handlers = Handlers::new();
static ENGINES: Engines = Engines::new();
pub static RING: Ring = Ring::new();
pub static REFS: References = References::new();
static SPU_BLOCKS: SpuBlocks = SpuBlocks::new();
static FLIPS: Flips = Flips::new();
static PUMP: Pump = Pump::new();
/// The user command waiting for the pump.
static USER: Pending = Pending::new();

#[cfg(not(test))]
pub use capture::drain as capture_drain;
pub use ffi::{queue_user_command, set_display_buffer, user_command};
pub use session::{flip_now, flip_reached};

/// The guest address of an IO offset, 0 when unmapped.
#[cfg(not(test))]
pub fn io_to_ea(io: u32) -> u32 {
    MAP.io_to_ea(io).unwrap_or(0)
}

/// Moves whenever the IO map changes.
#[inline]
pub fn io_map_changes() -> u32 {
    MAP.changes()
}

/// The flips the title has asked for that the RSX has come to.
#[cfg(not(test))]
pub fn flips_so_far() -> u32 {
    FLIPS.count()
}

/// The guest megabyte behind each of IO space's, for the walker.
pub fn ea_table() -> &'static [std::sync::atomic::AtomicU16; 65536] {
    &MAP.ea_of_io
}

/// `_cellGcmInitBody`: brings cellGcmSys up over the title's IO window and makes its context, with
/// the command buffer at the window's start. The context's address, 0 when `alloc` has nothing.
#[cfg(not(test))]
pub fn set_up_context(
    out: u32,
    size: u32,
    io_size: u32,
    io_address: u32,
    alloc: impl Fn(u32, u32) -> u32,
) -> u32 {
    let size = size.max(0x1_0000);
    // PSL1GHT leaves the window to us. Taken as an address, its 0 put the commands over low memory.
    let begin = if io_address == 0 {
        alloc(if io_size == 0 { 0x10_0000 } else { io_size }, 0x10_0000)
    } else {
        io_address
    };
    session::init(size, io_size, begin);
    let segment = std::env::var("GCM_FIFO_SEGMENT")
        .ok()
        .and_then(|v| ring::parse_size(&v));
    RING.set_up(&Game, out, begin, size, segment, alloc)
}

/// The buffer-full callback of that context.
#[cfg(not(test))]
pub fn recycle(context: u32) {
    RING.recycle(&Game, &super::walker::drain::REGS, context);
}

/// The lv2 driver (`sys_rsx`) brings cellGcmSys up, without the IO window. The base of local
/// memory; a `local_size` other than 0 becomes its size.
#[cfg(not(test))]
pub fn driver_up(local_size: u32) -> u32 {
    use std::sync::atomic::Ordering::Relaxed;
    if MAP.initialized.load(Relaxed) == 0 {
        session::init(0x1_0000, 0, 0);
    }
    RING.driver.store(1, Relaxed);
    if local_size != 0 {
        MAP.config.local_size.store(local_size, Relaxed);
    }
    MAP.config.local_address.load(Relaxed)
}

/// The driver maps IO space itself.
#[cfg(not(test))]
pub fn driver_map(ea: u32, io: u32, size: u32) {
    MAP.driver_map(ea, io, size);
}

#[cfg(not(test))]
pub fn driver_unmap(io: u32, size: u32) {
    MAP.driver_unmap(io, size);
}

/// Sends the walker, which cannot go on, to `put` or to an SPU's command buffer that ends there.
#[cfg(not(test))]
pub fn resync(why: &str, put: u32) {
    use crate::lv2::cell::first;
    use std::sync::atomic::AtomicU32;
    struct Out(u32);
    impl resync::Sink for Out {
        fn reference(&mut self, value: u32) {
            super::walker::host::reference(value, self.0);
        }
        fn semaphore_offset(&mut self, offset: u32) {
            super::walker::drain::REGS.sema_offset.set(offset);
        }
        fn release(&mut self, value: u32) {
            let offset = super::walker::drain::REGS.sema_offset.get() & 0xFFFF;
            Game.w32(window() + offset, value);
        }
        fn method(&mut self, method: u32, data: u32) {
            super::commands::ffi::process(method, data);
        }
    }
    static LOGS: AtomicU32 = AtomicU32::new(0);
    static LANDED: AtomicU32 = AtomicU32::new(0);
    let r = &super::walker::drain::REGS;
    let get = r.getoff.get();
    let land = SPU_BLOCKS.ending_at(put).unwrap_or(put);
    if first(&LOGS, 8) {
        eprintln!("[cellGcmSys] FIFO resync ({why}) 0x{get:08X} -> put 0x{put:08X}");
    }
    if land != put && first(&LANDED, 8) {
        eprintln!(
            "[cellGcmSys] resync landing on SPU pushbuffer 0x{land:08X} (put 0x{put:08X}) instead of skipping to put"
        );
    }
    let from = resync::From {
        get,
        last_ring: r.last_ring_off.get(),
    };
    let block = super::fifo_edge::jumps().block_start_for(land);
    resync::sweep(&Game, &mut Out(get), &RING.markers, from, land, block);
    r.getoff.set(land);
}

/// An SPU has written `size` bytes at `ea`: a command buffer, perhaps, or `put`. Every transfer
/// comes here, from many threads.
#[cfg(not(test))]
extern "C" fn spu_put(ea: u32, size: u32) {
    // After the transfer, so a walker this wakes reads the new `put`.
    if super::walker::spu_put_kick(ea, size, Game.control()) {
        Game.wake();
    }
    if SpuBlocks::takes(size)
        && let Some(io) = MAP.span_to_io(ea, size)
    {
        SPU_BLOCKS.note(io, size);
    }
}

/// A method for the 2D engines, on the walker.
pub fn method_2d(subch: u32, method: u32, data: u32) {
    ENGINES.method(&mut game::Game, subch, method, data);
}

/// `SET_OBJECT` on subchannel 1, on the walker.
pub fn bind_subch1(object: u32) {
    ENGINES.bind_subch1(object);
}

/// A method on subchannel 1, on the walker; false when it is for the engine bound there.
pub fn copy_method(method: u32, data: u32) -> bool {
    ENGINES.copy_method(&mut game::Game, method, data)
}

/// `SET_CONTEXT_DMA_REPORT` and `GET_REPORT`, on the walker.
pub fn report_method(method: u32, data: u32) {
    match method {
        0x01A8 => REPORTS
            .dma
            .store(data, std::sync::atomic::Ordering::Relaxed),
        0x1800 => {
            let dma = REPORTS.dma.load(std::sync::atomic::Ordering::Relaxed);
            if !super::draw::geometry::ahead::report(data, dma) {
                report_now(data, dma);
            }
        }
        _ => {}
    }
}

/// `GET_REPORT` where `dma` says, once everything the draws before it read has been read.
pub fn report_now(word: u32, dma: u32) {
    REPORTS.write_at(
        dma,
        word,
        |last| super::walker::report_stamp(crate::clock::guest_ns(), last),
        |io| MAP.io_to_ea(io),
    );
}

/// The HLE window: guest memory the runtime keeps for itself (labels, control registers, tables).
#[cfg(not(test))]
pub fn window() -> u32 {
    // Set before any guest code runs.
    crate::vm::hle_window::ppu_hle_inject_base.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
pub const fn window() -> u32 {
    0x1000
}

/// Puts the tile at `index` in force, or takes it out, for every RSX client.
fn publish(index: u32, tile: Option<tiles::Placed>) {
    let p = tile.unwrap_or_default();
    super::tiling::set(index, p.location, p.offset, p.size, p.pitch, p.bank);
}

#[cfg(test)]
mod fifo_tests;
#[cfg(test)]
mod flip_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod transfer_tests;
