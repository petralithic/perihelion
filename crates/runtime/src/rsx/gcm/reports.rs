//! Reports: what `NV4097_GET_REPORT` leaves behind, a time stamp and a value.
//!
//! A report is 16 bytes in guest memory, big-endian: u64 time, u32 value, u32 0. The title reads
//! it there itself or asks libgcm for it, so guest memory is the only copy. `SET_CONTEXT_DMA_REPORT`
//! picks where the next ones go: the local report area, which is in the HLE window here, or main
//! memory at an IO offset.
//!
//! Nothing is measured. A Z-pass count says "visible", since 0 would tell the title that every
//! object it asked about is hidden.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed, Ordering::Release, fence};

use crate::hle::guest;
use crate::lv2::cell::first;

/// The 1 MB report area, 16 bytes each.
pub const COUNT: u32 = 65536;
const SIZE: u32 = 16;
/// Where the local area lies in the HLE window.
const AREA: u32 = 0x10_0000;
/// The IO offset of the main-memory reports, when the title mapped that range.
const MAIN_IO: u32 = 0x0E00_0000;
/// `SET_CONTEXT_DMA_REPORT` for the local area, by its handle and by its address. Every other
/// value is main memory: `0xBAD68000` and `0xFEED0001` alike.
const DMA_LOCAL: u32 = 0xFEED_0000;
const DMA_LOCAL_AREA: u32 = 0x6662_6660;
/// `CELL_GCM_LOCATION_MAIN`.
const LOCATION_MAIN: u32 = 1;
/// A main-memory time always has it, so the time is never 0: a title clears the time and waits
/// for it to come back.
const DONE: u64 = 1 << 63;

/// Where a report is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Place {
    /// Time in nanoseconds.
    Local(u32),
    /// Time in microseconds, with [`DONE`].
    Main(u32),
}

pub struct Reports {
    /// The last `SET_CONTEXT_DMA_REPORT`. A capture keeps it.
    pub dma: AtomicU32,
    /// The last time handed out: they rise strictly, also within one pass. A capture keeps it.
    pub last: AtomicU64,
    /// One past the highest local report written, so a reset clears no more than that.
    used: AtomicU32,
}

fn local(index: u32) -> u32 {
    super::window() + AREA + index * SIZE
}

/// The main-memory report at `offset`: in the report range, else at the offset itself.
fn main(offset: u32, io_to_ea: impl Fn(u32) -> Option<u32>) -> Option<u32> {
    io_to_ea(MAIN_IO + offset).or_else(|| io_to_ea(offset))
}

/// The report libgcm calls `index` at `location`. With no main memory mapped for it, the RSX
/// leaves it in the local area.
fn place(index: u32, location: u32, io_to_ea: impl Fn(u32) -> Option<u32>) -> Option<Place> {
    (index < COUNT).then(|| {
        (location == LOCATION_MAIN)
            .then(|| main(index * SIZE, io_to_ea))
            .flatten()
            .map_or_else(|| Place::Local(local(index)), Place::Main)
    })
}

impl Reports {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            dma: AtomicU32::new(DMA_LOCAL),
            last: AtomicU64::new(0),
            used: AtomicU32::new(0),
        }
    }

    /// The area empty and in use, as after `cellGcmInit`.
    pub fn reset(&self) {
        for i in 0..self.used.swap(0, Relaxed) {
            guest::w64(local(i), 0);
            guest::w64(local(i) + 8, 0);
        }
        self.dma.store(DMA_LOCAL, Relaxed);
    }

    /// [`Self::write_at`] where the last `SET_CONTEXT_DMA_REPORT` says.
    #[cfg(test)]
    pub fn write(
        &self,
        word: u32,
        stamp: impl Fn(u64) -> u64,
        io_to_ea: impl Fn(u32) -> Option<u32>,
    ) {
        self.write_at(self.dma.load(Relaxed), word, stamp, io_to_ea);
    }

    /// `NV4097_GET_REPORT`: `word` is the kind of report above a 24-bit offset, `stamp` the time
    /// after the last one. One thread calls it: the walker's, or the geometry thread when there is
    /// one.
    pub fn write_at(
        &self,
        dma: u32,
        word: u32,
        stamp: impl Fn(u64) -> u64,
        io_to_ea: impl Fn(u32) -> Option<u32>,
    ) {
        static LOGS: AtomicU32 = AtomicU32::new(0);
        static UNMAPPED: AtomicU32 = AtomicU32::new(0);
        let (kind, offset) = (word >> 24, word & 0xFF_FFFF);
        let value: u32 = if kind == 1 { 0xFFFF } else { 0 };
        let time = stamp(self.last.load(Relaxed));
        self.last.store(time, Relaxed);
        if first(&LOGS, 6) {
            println!("[GET_REPORT] type={kind} off=0x{offset:X} dma=0x{dma:08X}");
        }
        let (ea, time) = if matches!(dma, DMA_LOCAL | DMA_LOCAL_AREA) {
            (None, time)
        } else if let Some(ea) = main(offset, io_to_ea) {
            (Some(ea), (time / 1000) | DONE)
        } else {
            if first(&UNMAPPED, 4) {
                println!("[GET_REPORT] main-memory offset 0x{offset:X} is not IO-mapped");
            }
            (None, time)
        };
        let index = offset / SIZE;
        let ea = match ea {
            Some(ea) => ea,
            None if index < COUNT => {
                self.used.fetch_max(index + 1, Relaxed);
                local(index)
            }
            None => return,
        };
        guest::w64(ea + 8, u64::from(value) << 32);
        // The time is the word a title polls: it comes last, and whole.
        fence(Release);
        guest::w64(ea, time);
    }
}

impl Default for Reports {
    fn default() -> Self {
        Self::new()
    }
}

/// The guest address of a report, `None` for an index there is none of.
pub fn address(index: u32, location: u32, io_to_ea: impl Fn(u32) -> Option<u32>) -> Option<u32> {
    place(index, location, io_to_ea).map(|p| match p {
        Place::Local(ea) | Place::Main(ea) => ea,
    })
}

pub fn value(index: u32, location: u32, io_to_ea: impl Fn(u32) -> Option<u32>) -> u32 {
    address(index, location, io_to_ea).map_or(0, |ea| guest::r32(ea + 8))
}

/// When the RSX wrote the report, in nanoseconds; `now` for one it never wrote, so a title that
/// only wants a clock gets one.
pub fn time(
    index: u32,
    location: u32,
    now: impl Fn() -> u64,
    io_to_ea: impl Fn(u32) -> Option<u32>,
) -> u64 {
    let t = match place(index, location, io_to_ea) {
        None => return 0,
        Some(Place::Local(ea)) => guest::r64(ea),
        Some(Place::Main(ea)) => (guest::r64(ea) & !DONE).wrapping_mul(1000),
    };
    if t == 0 { now() } else { t }
}
