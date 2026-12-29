//! The RSX's view of main memory: 1 MB pages of a 256 MB IO window, each backed by a megabyte of
//! guest memory, and the configuration that says where local (video) memory sits.
//!
//! Two tables answer every translation, one a direction. The walker, the draw engine and the SPU
//! transfer hook read them without a lock, one atomic entry each. Maps and unmaps, which are
//! rare, take [`IoMap::lock`] and also keep the list of mappings, which only they need: it says
//! what an unmap has to undo.
//!
//! The arrays are raw state a GPU capture records by name and a replay writes back, so their
//! sizes are the C's: 65536 entries a table, though a 32-bit address only reaches 4096.

use std::sync::atomic::{
    AtomicBool, AtomicU16, AtomicU32, Ordering::Acquire, Ordering::Relaxed, Ordering::Release,
};
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::hle::guest;

pub const PAGE: u32 = 0x10_0000;
const OFFSET: u32 = PAGE - 1;
/// Megabytes a 32-bit address can name.
const PAGES: usize = 4096;
/// The RSX's 256 MB IO window, in pages.
const IO_PAGES: usize = 256;
pub const IO_WINDOW: u32 = 256 * PAGE;
/// A table entry with nothing behind it.
const UNMAPPED: u16 = 0xFFFF;
/// Mappings at once. libgcm has no small limit: a title maps 38 separate megabytes at a level
/// load, and with 16 slots its later vertex buffers were unmapped.
pub const SLOTS: usize = 512;

/// Where the guest's copy of the tables lies in the HLE window.
const GUEST_IO: u32 = 0x3000;
const GUEST_EA: u32 = 0x5000;

const LOCAL_BASE: u32 = 0xC000_0000;
/// 249 MB, what a retail console reports; 256 MB overflows a 28-bit heap size field.
const LOCAL_SIZE: u32 = 0x0F90_0000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// Nothing to map into: `cellGcmInit` has not run, or the window has no room.
    NoPageTable,
    InvalidValue,
    Alignment,
    Overlap,
    Failure,
}

impl Error {
    #[must_use]
    pub const fn code(self) -> i32 {
        crate::hle::err(match self {
            Self::NoPageTable => 0x8021_0001,
            Self::InvalidValue => 0x8021_0003,
            Self::Alignment => 0x8021_0004,
            Self::Overlap => 0x8021_0005,
            Self::Failure => 0x8021_00FF,
        })
    }
}

/// `CellGcmConfig`.
#[repr(C)]
pub struct Config {
    pub local_address: AtomicU32,
    pub io_address: AtomicU32,
    pub local_size: AtomicU32,
    pub io_size: AtomicU32,
    pub memory_frequency: AtomicU32,
    pub core_frequency: AtomicU32,
}

/// One mapping (`IoMapping`).
#[repr(C)]
struct Slot {
    ea: AtomicU32,
    io: AtomicU32,
    size: AtomicU32,
    active: AtomicU32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Mapping {
    pub ea: u32,
    pub io: u32,
    pub size: u32,
}

impl Mapping {
    const fn new(ea: u32, io: u32, size: u32) -> Self {
        Self { ea, io, size }
    }

    /// The (EA, IO) pages it covers. A size that is no multiple of 1 MB still needs its last,
    /// partial page.
    fn pages(self) -> impl Iterator<Item = (usize, usize)> {
        let at = |base: u32| (base >> 20) as usize..PAGES;
        at(self.ea)
            .zip(at(self.io))
            .take(self.size.div_ceil(PAGE) as usize)
    }
}

/// Whether `[a, a + n)` and `[b, b + m)` meet.
fn meet(a: u32, n: u32, b: u32, m: u32) -> bool {
    u64::from(a) < u64::from(b) + u64::from(m) && u64::from(b) < u64::from(a) + u64::from(n)
}

pub struct IoMap {
    pub config: Config,
    pub initialized: AtomicU32,
    /// IO page of each EA page, and the reverse.
    pub io_of_ea: [AtomicU16; 65536],
    pub ea_of_io: [AtomicU16; 65536],
    slots: [Slot; SLOTS],
    pub reserved: AtomicU32,
    /// The title holds the guest's copy of the tables, so each change is written through to it.
    pub published: AtomicU32,
    /// The tables start as zeros, which would read as mapped to page 0.
    filled: AtomicBool,
    /// Moves after every change of `ea_of_io`.
    changes: AtomicU32,
    writer: Mutex<()>,
}

const fn words<const N: usize>() -> [AtomicU16; N] {
    [const { AtomicU16::new(0) }; N]
}

impl IoMap {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            config: Config {
                local_address: AtomicU32::new(0),
                io_address: AtomicU32::new(0),
                local_size: AtomicU32::new(0),
                io_size: AtomicU32::new(0),
                memory_frequency: AtomicU32::new(0),
                core_frequency: AtomicU32::new(0),
            },
            initialized: AtomicU32::new(0),
            io_of_ea: words(),
            ea_of_io: words(),
            slots: [const {
                Slot {
                    ea: AtomicU32::new(0),
                    io: AtomicU32::new(0),
                    size: AtomicU32::new(0),
                    active: AtomicU32::new(0),
                }
            }; SLOTS],
            reserved: AtomicU32::new(0),
            published: AtomicU32::new(0),
            filled: AtomicBool::new(false),
            changes: AtomicU32::new(0),
            writer: Mutex::new(()),
        }
    }

    pub const fn slots_ptr(&self) -> *const std::ffi::c_void {
        self.slots.as_ptr().cast()
    }

    fn lock(&self) -> MutexGuard<'_, ()> {
        let g = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
        if !self.filled.load(Relaxed) {
            self.unmap_tables();
            // After them: a reader that sees it reads the tables without the lock.
            self.filled.store(true, Release);
        }
        g
    }

    /// For the readers a title can reach before anything was mapped.
    fn fill(&self) {
        if !self.filled.load(Acquire) {
            drop(self.lock());
        }
    }

    fn unmap_tables(&self) {
        for t in self.io_of_ea[..PAGES].iter().chain(&self.ea_of_io[..PAGES]) {
            t.store(UNMAPPED, Relaxed);
        }
        self.changed();
    }

    /// Everything unmapped, the configuration zero. The caller holds the lock.
    fn clear(&self) {
        let c = &self.config;
        for w in [
            &c.local_address,
            &c.io_address,
            &c.local_size,
            &c.io_size,
            &c.memory_frequency,
            &c.core_frequency,
            &self.initialized,
            &self.reserved,
        ] {
            w.store(0, Relaxed);
        }
        for s in &self.slots {
            s.active.store(0, Relaxed);
        }
        self.unmap_tables();
        if self.published.load(Relaxed) != 0 {
            self.copy_to_guest();
        }
    }

    /// `cellGcmInit`'s part: `[io_ea, io_ea + io_size)` at IO offset 0, where the command buffer
    /// goes. False, and nothing changed, when it has run already.
    pub fn init(&self, io_ea: u32, io_size: u32) -> bool {
        let _g = self.lock();
        if self.initialized.load(Relaxed) != 0 {
            return false;
        }
        self.clear();
        let c = &self.config;
        c.local_address.store(LOCAL_BASE, Relaxed);
        c.local_size.store(LOCAL_SIZE, Relaxed);
        c.io_address.store(io_ea, Relaxed);
        c.io_size.store(io_size, Relaxed);
        c.memory_frequency.store(650_000_000, Relaxed);
        c.core_frequency.store(500_000_000, Relaxed);
        if io_ea != 0 && io_size != 0 {
            self.add(Mapping::new(io_ea, 0, io_size));
        }
        self.initialized.store(1, Relaxed);
        true
    }

    /// `cellGcmTerminate`'s part.
    pub fn terminate(&self) {
        let _g = self.lock();
        self.clear();
    }

    /// The guest address behind IO offset `io`.
    #[inline]
    pub fn io_to_ea(&self, io: u32) -> Option<u32> {
        let page = self.ea_of_io[(io >> 20) as usize].load(Relaxed);
        (page != UNMAPPED).then(|| u32::from(page) << 20 | io & OFFSET)
    }

    /// The IO offset the RSX sees guest address `ea` at.
    #[inline]
    pub fn ea_to_io(&self, ea: u32) -> Option<u32> {
        let page = self.io_of_ea[(ea >> 20) as usize].load(Relaxed);
        (page != UNMAPPED).then(|| u32::from(page) << 20 | ea & OFFSET)
    }

    /// [`Self::ea_to_io`] when all of `[ea, ea + size)` is mapped, in one piece. `size` is at
    /// most a page, so two entries decide it.
    #[inline]
    pub fn span_to_io(&self, ea: u32, size: u32) -> Option<u32> {
        debug_assert!((1..=PAGE).contains(&size));
        let io = self.ea_to_io(ea)?;
        let last = size - 1;
        if (ea & OFFSET) + last <= OFFSET {
            return Some(io);
        }
        (self.ea_to_io(ea.checked_add(last)?)? == io.wrapping_add(last)).then_some(io)
    }

    /// [`Self::io_to_ea`] for the draw engine: page 0 of guest memory backs nothing.
    #[inline]
    pub fn resolve_io(&self, offset: u32) -> Option<u32> {
        self.io_to_ea(offset).filter(|ea| ea >> 20 != 0)
    }

    /// The guest address of RSX offset `offset` in local or main memory. A main offset asks the
    /// IO table first: a title with a large IO map and a full local heap has many pages that
    /// exist in both, and its menu programs and textures were read out of video memory. One the
    /// table does not know is taken for a local offset.
    #[inline]
    pub fn resolve(&self, local: bool, offset: u32) -> u32 {
        (!local)
            .then(|| self.resolve_io(offset))
            .flatten()
            .unwrap_or_else(|| self.config.local_address.load(Relaxed).wrapping_add(offset))
    }

    /// The offset of a title's address: local memory, then the IO window, and a megabyte of main
    /// memory that is not mapped yet gets mapped here. PSL1GHT maps its whole RSX heap at start,
    /// so its libraries never ask for a mapping before they convert an address.
    pub fn address_to_offset(&self, ea: u32) -> Result<u32, Error> {
        let c = &self.config;
        let base = c.local_address.load(Relaxed);
        if let Some(off) = ea.checked_sub(base)
            && off < c.local_size.load(Relaxed)
        {
            return Ok(off);
        }
        self.fill();
        if let Some(io) = self.ea_to_io(ea) {
            return Ok(io);
        }
        // A null a title computed is not a buffer: mapped, it became an offset like any other
        // instead of an error the title could notice.
        if ea < PAGE {
            println!(
                "[cellGcmSys] AddressToOffset REFUSED: ea 0x{ea:08X} is not a mappable address (page 0)"
            );
            return Err(Error::InvalidValue);
        }
        let _g = self.lock();
        // Another thread may have mapped it meanwhile.
        if let Some(io) = self.ea_to_io(ea) {
            return Ok(io);
        }
        // Everything below local memory is main memory. A fixed bound of 0x40000000 refused
        // titles whose heap lies higher.
        if self.initialized.load(Relaxed) == 0 || ea >= base {
            println!("[cellGcmSys] WARNING: AddressToOffset failed for 0x{ea:08X}");
            return Err(Error::Failure);
        }
        let Some(io) = self.free_run(PAGE) else {
            println!("[cellGcmSys] AddressToOffset: no free IO page to auto-map ea 0x{ea:08X}");
            return Err(Error::Failure);
        };
        let page = ea & !OFFSET;
        if !self.add(Mapping::new(page, io, PAGE)) {
            println!("[cellGcmSys] AddressToOffset: no free IO mapping slot for ea 0x{ea:08X}");
            return Err(Error::Failure);
        }
        println!("[cellGcmSys] AddressToOffset: auto-mapped ea 0x{page:08X} -> io 0x{io:08X}");
        Ok(io | ea & OFFSET)
    }

    /// [`Self::io_to_ea`] for a title, which may ask before anything was mapped.
    pub fn offset_to_address(&self, io: u32) -> Option<u32> {
        self.fill();
        self.io_to_ea(io)
    }

    /// The lowest run of free IO pages that holds `size`. Page 0 is the command buffer's own and
    /// is never handed out. Searching the table, rather than bumping a pointer, cannot return a
    /// page `cellGcmInit`'s window has taken.
    fn free_run(&self, size: u32) -> Option<u32> {
        let need = size.div_ceil(PAGE) as usize;
        let mut run = 0;
        for (p, ea) in self.ea_of_io.iter().enumerate().take(IO_PAGES).skip(1) {
            run = if ea.load(Relaxed) == UNMAPPED {
                run + 1
            } else {
                0
            };
            if run == need {
                #[allow(clippy::cast_possible_truncation, reason = "below 256")]
                return Some(((p + 1 - need) as u32) << 20);
            }
        }
        None
    }

    /// Records `m`. False when every slot is taken. The caller holds the lock.
    fn record(&self, m: Mapping) -> bool {
        let Some(s) = self.slots.iter().find(|s| s.active.load(Relaxed) == 0) else {
            return false;
        };
        s.ea.store(m.ea, Relaxed);
        s.io.store(m.io, Relaxed);
        s.size.store(m.size, Relaxed);
        s.active.store(1, Relaxed);
        true
    }

    /// Records `m` and fills its table entries. False, and nothing changed, when every slot is
    /// taken. The caller holds the lock.
    fn add(&self, m: Mapping) -> bool {
        if !self.record(m) {
            return false;
        }
        #[allow(clippy::cast_possible_truncation, reason = "page numbers below 4096")]
        for (ea, io) in m.pages() {
            self.io_of_ea[ea].store(io as u16, Relaxed);
            self.ea_of_io[io].store(ea as u16, Relaxed);
            self.mirror(ea, io);
        }
        self.changed();
        true
    }

    /// Clears the table entries of `m` that are still its own: a later mapping may have taken
    /// some over.
    fn clear_pages(&self, m: Mapping) {
        for (ea, io) in m.pages() {
            let (to_io, to_ea) = (&self.io_of_ea[ea], &self.ea_of_io[io]);
            let own_io = usize::from(to_io.load(Relaxed)) == io;
            let own_ea = usize::from(to_ea.load(Relaxed)) == ea;
            if own_io {
                to_io.store(UNMAPPED, Relaxed);
            }
            if own_ea {
                to_ea.store(UNMAPPED, Relaxed);
            }
            self.mirror(ea, io);
        }
        self.changed();
    }

    /// Tells whoever kept an address from [`Self::ea_of_io`]. After the entries: a reader that
    /// sees the new count sees them too.
    fn changed(&self) {
        self.changes.fetch_add(1, Release);
    }

    /// Moves whenever an IO page got another megabyte behind it, or none.
    #[inline]
    pub fn changes(&self) -> u32 {
        self.changes.load(Acquire)
    }

    /// Writes one entry of each table through to the guest's copy.
    fn mirror(&self, ea: usize, io: usize) {
        if self.published.load(Relaxed) == 0 {
            return;
        }
        #[allow(clippy::cast_possible_truncation, reason = "page numbers below 4096")]
        let at = |table: u32, page: usize| super::window() + table + page as u32 * 2;
        guest::w16(at(GUEST_IO, ea), self.io_of_ea[ea].load(Relaxed));
        guest::w16(at(GUEST_EA, io), self.ea_of_io[io].load(Relaxed));
    }

    fn copy_to_guest(&self) {
        for i in 0..PAGES {
            self.mirror(i, i);
        }
    }

    /// Hands the title its own copy of both tables; the (EA to IO, IO to EA) addresses. Titles
    /// keep the pointers and index them without calling again, so from here on every change is
    /// written through.
    pub fn publish(&self) -> (u32, u32) {
        let _g = self.lock();
        self.published.store(1, Relaxed);
        self.copy_to_guest();
        (super::window() + GUEST_IO, super::window() + GUEST_EA)
    }

    /// Maps `[ea, ea + size)` at the first IO pages that hold it.
    pub fn map_main(&self, ea: u32, size: u32) -> Result<u32, Error> {
        if size == 0 || (size | ea) & OFFSET != 0 {
            return Err(Error::Alignment);
        }
        let _g = self.lock();
        if self.initialized.load(Relaxed) == 0 {
            return Err(Error::NoPageTable);
        }
        // The slot first: a call refused for want of one must not use up IO space.
        if self.slots.iter().all(|s| s.active.load(Relaxed) != 0) {
            return Err(Error::Failure);
        }
        let io = self.free_run(size).ok_or(Error::NoPageTable)?;
        self.add(Mapping::new(ea, io, size));
        Ok(io)
    }

    /// Maps `[ea, ea + size)` at `io`. `strict` refuses any overlap, not only the same address
    /// mapped again.
    pub fn map(&self, ea: u32, io: u32, size: u32, strict: bool) -> Result<(), Error> {
        if size == 0 || (ea | io | size) & OFFSET != 0 {
            return Err(Error::Alignment);
        }
        if strict
            && (u64::from(ea) + u64::from(size) > 1 << 32
                || u64::from(io) + u64::from(size) > u64::from(IO_WINDOW))
        {
            return Err(Error::InvalidValue);
        }
        let _g = self.lock();
        if self.mappings().any(|m| {
            m.ea == ea || strict && (meet(ea, size, m.ea, m.size) || meet(io, size, m.io, m.size))
        }) {
            return Err(Error::Overlap);
        }
        self.add(Mapping::new(ea, io, size))
            .then_some(())
            .ok_or(Error::Failure)
    }

    /// `sys_rsx_context_iomap`, which checks nothing here.
    pub fn driver_map(&self, ea: u32, io: u32, size: u32) {
        let _g = self.lock();
        self.add(Mapping::new(ea, io, size));
        let c = &self.config;
        if c.io_size.load(Relaxed) == 0 {
            c.io_address.store(ea, Relaxed);
            c.io_size.store(size, Relaxed);
        }
    }

    /// `sys_rsx_context_iounmap`: whatever is mapped at `[io, io + size)`, which may be part of
    /// a mapping or several.
    pub fn driver_unmap(&self, io: u32, size: u32) {
        let _g = self.lock();
        for s in &self.slots {
            let Some(m) = Self::mapping(s).filter(|m| size != 0 && meet(io, size, m.io, m.size))
            else {
                continue;
            };
            // The hole in it, by whole pages.
            let from = io.saturating_sub(m.io) & !OFFSET;
            let to =
                (u64::from(io) + u64::from(size) - u64::from(m.io)).next_multiple_of(PAGE.into());
            #[allow(
                clippy::cast_possible_truncation,
                reason = "at most the mapping's size"
            )]
            let to = to.min(m.size.into()) as u32;
            let part =
                |a: u32, b: u32| Mapping::new(m.ea.wrapping_add(a), m.io.wrapping_add(a), b - a);
            s.active.store(0, Relaxed);
            self.clear_pages(part(from, to));
            // What lies before and after it stays, in the tables throughout.
            for (a, b) in [(0, from), (to, m.size)] {
                if a < b {
                    self.record(part(a, b));
                }
            }
        }
    }

    /// Undoes the first mapping `which` picks.
    pub fn unmap(&self, which: impl Fn(Mapping) -> bool) -> Result<(), Error> {
        let _g = self.lock();
        for s in &self.slots {
            if let Some(m) = Self::mapping(s).filter(|&m| which(m)) {
                s.active.store(0, Relaxed);
                self.clear_pages(m);
                return Ok(());
            }
        }
        Err(Error::Failure)
    }

    fn mapping(s: &Slot) -> Option<Mapping> {
        (s.active.load(Relaxed) != 0)
            .then(|| Mapping::new(s.ea.load(Relaxed), s.io.load(Relaxed), s.size.load(Relaxed)))
    }

    pub fn mappings(&self) -> impl Iterator<Item = Mapping> {
        self.slots.iter().filter_map(Self::mapping)
    }

    /// IO space not mapped.
    pub fn free_space(&self) -> u32 {
        self.mappings()
            .fold(IO_WINDOW, |n, m| n.saturating_sub(m.size))
    }

    /// Sets `size` of the free space aside for later maps.
    pub fn reserve(&self, size: u32) -> Result<(), Error> {
        let _g = self.lock();
        let held = self.reserved.load(Relaxed);
        if size > self.free_space().saturating_sub(held) {
            return Err(Error::Failure);
        }
        self.reserved.store(held + size, Relaxed);
        Ok(())
    }

    pub fn unreserve(&self, size: u32) -> Result<(), Error> {
        let _g = self.lock();
        let held = self.reserved.load(Relaxed);
        self.reserved
            .store(held.checked_sub(size).ok_or(Error::Failure)?, Relaxed);
        Ok(())
    }
}

impl Default for IoMap {
    fn default() -> Self {
        Self::new()
    }
}

const _: () = assert!(size_of::<Config>() == 24 && size_of::<Slot>() == 16);
