//! lv2 user memory (`sys_memory`: 324, 325, 341 to 343, 348 to 352), address reservations and the
//! memory blocks mapped in them (`sys_mmapper`: 326 to 332, 334 to 337, 339, 362 and the
//! imports that wrap them), and virtual memory (`sys_vm`: 300 to 310, 313).
//!
//! The two hand out separate parts of the guest space. User memory goes first fit into
//! `0x1000_0000..0x2000_0000`, reuses what was freed and counts against the 213 MB a title gets.
//! Reservations are taken upwards from [`ffi::sys_mapper_base`]; what was given back is reused only
//! when nothing fits above. Memory blocks take no user memory unless they come from a container: a
//! port may give its title more than the console has. A block is in one place at a time, since the
//! guest space is flat, and keeps its contents from one place to the next. Both step
//! around the loaded executable and the windows the runtime keeps for itself. Virtual memory has a
//! window of its own; all of it is there all the time, so what it is said to be backed by is
//! counted and nothing is ever paged.
//!
//! A reservation can be read and written before anything is mapped in it. So no access faults, and a
//! title that asks to be told of faults in one, to map memory where it is touched, never has to.
//! For the same reason a block mapped read only can still be written.
//!
//! All state is behind one lock, containers included. [`Memory`] knows the guest space only
//! through [`Space`], so the tests run it over a pretend one.

use super::cell::{EAGAIN, EALIGN, EBUSY, EEXIST, EINVAL, ENOMEM, ESRCH};
use std::collections::BTreeMap;
use std::ops::Range;

/// What a title may allocate: the console's user memory less the kernel's.
pub const USER_TOTAL: u32 = 213 << 20;
const USER: Range<u64> = 0x1000_0000..0x2000_0000;
/// Where reservations have to end.
const MAPPER_END: u64 = 0xC000_0000;
/// The one reservation with an address of its own (`sys_mmapper_allocate_fixed_address`).
const FIXED: Range<u32> = 0xB000_0000..0xC000_0000;
/// `SYS_MEMORY_PROT_READ_WRITE` and `SYS_MEMORY_PROT_READ_ONLY`.
const ACCESS: [u64; 2] = [0x4_0000, 0x8_0000];
/// Blocks inside a reservation are whole megabytes.
const MB: u32 = 1 << 20;
const PAGE_64K: u32 = 0x1_0000;
/// `SYS_MEMORY_PAGE_SIZE_1M`, an allocation flag.
const FLAG_1M: u32 = 0x400;
/// `SYS_MEMORY_PAGE_SIZE_64K`.
const FLAG_64K: u32 = 0x200;
const FLAG_PAGE: u32 = 0xF00;
/// The first memory block's id. The rest follow, and none is used twice.
const FIRST_SHARED: u32 = 0x1000;
/// `SYS_MEMORY_CONTAINER_ID_INVALID`: the container a process starts with, all its user memory.
pub const DEFAULT_CONTAINER: u32 = u32::MAX;
const CONTAINERS: usize = 16;

/// The windows of `runtime/memory/vm.h` that the runtime's own allocators use.
const TLS: Range<u64> = 0x10F0_0000..0x1100_0000;
const HLE_HEAP: Range<u64> = 0x5000_0000..0x5800_0000;
const AUDIO: Range<u64> = 0x5800_0000..0x5900_0000;
const SYS_VM: Range<u64> = 0x6000_0000..0x7000_0000;
const INJECTED_SIZE: u64 = 16 << 20;
/// What virtual memory is mapped in, and what backs it.
const VM_UNIT: u32 = 32 << 20;
const VM_BACKING_UNIT: u32 = PAGE_64K;

/// The guest space as the allocator needs it.
pub trait Space {
    /// The end of the last segment of the loaded executable that `[addr, end)` touches, or
    /// `addr` when it touches none.
    fn past_image(&self, addr: u64, end: u64) -> u64;
    /// Where the 16 MB window of runtime structures the title can see begins
    /// (`VM_HLE_INJECT_BASE`, which a port may move).
    fn injected(&self) -> u32;
    /// The first address handed out as a reservation.
    fn mapper_base(&self) -> u32;
    /// Makes the range readable and writable.
    fn commit(&self, addr: u32, size: u32) -> bool;
    /// Makes a committed range read as zero.
    fn zero(&self, addr: u32, size: u32);
    /// A committed range's bytes.
    fn read(&self, addr: u32, size: u32) -> Vec<u8>;
    fn write(&self, addr: u32, bytes: &[u8]);
}

/// The end of the window in `kept` or part of the executable reaching furthest past
/// `[at, at + size)`'s start among those it touches; `at` when it is free of them.
fn past_kept(space: &impl Space, kept: &[Range<u64>], at: u64, size: u64) -> u64 {
    let injected = u64::from(space.injected());
    let injected = injected..injected + INJECTED_SIZE;
    kept.iter()
        .chain(std::iter::once(&injected))
        .filter(|w| at < w.end && w.start < at + size)
        .map(|w| w.end)
        .fold(space.past_image(at, at + size), u64::max)
}

/// A live user allocation, by its address.
struct Block {
    size: u32,
    page: u32,
    /// The container it is charged to besides the process.
    container: Option<usize>,
}

struct Container {
    total: u32,
    used: u32,
}

/// Where a memory block's contents are.
enum Contents {
    /// It has never been mapped: zeros.
    New,
    Mapped(u32),
    /// Unmapped, and still where it was.
    Left(u32),
    /// Unmapped, and something else is where it was.
    Saved(Vec<u8>),
}

/// A `sys_mmapper` memory block.
struct Shared {
    size: u32,
    page: u32,
    container: Option<usize>,
    contents: Contents,
}

impl Shared {
    fn mapped(&self) -> Option<Range<u32>> {
        match self.contents {
            Contents::Mapped(at) => Some(at..at + self.size),
            _ => None,
        }
    }
}

const fn meet(a: &Range<u32>, b: &Range<u32>) -> bool {
    a.start < b.end && b.start < a.end
}

/// A live `sys_vm` mapping, by its address.
struct Mapping {
    size: u32,
    /// The user memory it is said to take.
    backing: u32,
    container: Option<usize>,
}

/// Every allocation of the process.
pub struct Memory {
    blocks: BTreeMap<u32, Block>,
    used: u32,
    containers: [Option<Container>; CONTAINERS],
    /// The address ranges `sys_mmapper_allocate_address` gave out.
    reservations: Vec<Range<u32>>,
    /// The end of the highest one there has been.
    reserved_to: Option<u32>,
    /// The starts of those whose page faults an event queue was named for.
    told_of_faults: Vec<u32>,
    /// By id.
    shared: BTreeMap<u32, Shared>,
    next_shared: u32,
    mappings: BTreeMap<u32, Mapping>,
}

impl Default for Memory {
    fn default() -> Self {
        Self::new()
    }
}

impl Memory {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            blocks: BTreeMap::new(),
            used: 0,
            containers: [const { None }; CONTAINERS],
            reservations: Vec::new(),
            reserved_to: None,
            told_of_faults: Vec::new(),
            shared: BTreeMap::new(),
            next_shared: FIRST_SHARED,
            mappings: BTreeMap::new(),
        }
    }

    /// A container's place and itself.
    fn container(&mut self, id: u32) -> Result<(usize, &mut Container), i32> {
        let i = (id as usize).wrapping_sub(1);
        self.containers
            .get_mut(i)
            .and_then(Option::as_mut)
            .map(|c| (i, c))
            .ok_or(ESRCH)
    }

    /// The end of the live allocation reaching into `[at, end)`, or `at`. Allocations don't
    /// overlap, so the last to start before `end` reaches furthest.
    fn past_blocks(&self, at: u64, end: u64) -> u64 {
        let end = u32::try_from(end).unwrap_or(u32::MAX);
        self.blocks
            .range(..end)
            .next_back()
            .map_or(at, |(&a, b)| at.max(u64::from(a) + u64::from(b.size)))
    }

    /// The first gap of `size` aligned bytes.
    fn gap(&self, space: &impl Space, size: u32, align: u32) -> Option<u32> {
        let size = u64::from(size);
        let mut at = USER.start;
        loop {
            at = at.next_multiple_of(u64::from(align));
            if at + size > USER.end {
                return None;
            }
            let next = past_kept(space, &[TLS], at, size).max(self.past_blocks(at, at + size));
            if next == at {
                return u32::try_from(at).ok();
            }
            at = next;
        }
    }

    /// `size` zeroed bytes in pages of 1 MB or 64 KB, charged to `container` too unless it is
    /// the default one.
    pub fn allocate(
        &mut self,
        space: &impl Space,
        size: u64,
        flags: u32,
        container: u32,
    ) -> Result<u32, i32> {
        if container != DEFAULT_CONTAINER {
            self.container(container)?;
        }
        let page = if flags & FLAG_1M == 0 { PAGE_64K } else { MB };
        let size = u32::try_from(size)
            .ok()
            .filter(|&s| s != 0)
            .and_then(|s| s.checked_next_multiple_of(page))
            .ok_or(EINVAL)?;
        let container = self.charge(container, size)?;
        let at = self
            .gap(space, size, page)
            .filter(|&at| space.commit(at, size));
        let Some(at) = at else {
            self.give_back(container, size);
            return Err(ENOMEM);
        };
        space.zero(at, size);
        self.blocks.insert(
            at,
            Block {
                size,
                page,
                container,
            },
        );
        Ok(at)
    }

    /// Frees the allocation that starts at `at`.
    pub fn free(&mut self, at: u32) -> Result<(), i32> {
        let b = self.blocks.remove(&at).ok_or(EINVAL)?;
        self.give_back(b.container, b.size);
        Ok(())
    }

    /// The page size of the allocation `at` lies in, 64 KB outside of any.
    #[must_use]
    pub fn page_size(&self, at: u32) -> u32 {
        self.blocks
            .range(..=at)
            .next_back()
            .filter(|(a, b)| at - **a < b.size)
            .map_or(PAGE_64K, |(_, b)| b.page)
    }

    /// The id of a new container of `total` bytes.
    pub fn create_container(&mut self, total: u32) -> Result<u32, i32> {
        let free = (1..).zip(&mut self.containers).find(|(_, c)| c.is_none());
        let (id, slot) = free.ok_or(EAGAIN)?;
        *slot = Some(Container { total, used: 0 });
        Ok(id)
    }

    /// `EBUSY` while anything allocated from it lives, as lv2 answers.
    pub fn destroy_container(&mut self, id: u32) -> Result<(), i32> {
        let (i, c) = self.container(id)?;
        if c.used != 0 {
            return Err(EBUSY);
        }
        self.containers[i] = None;
        Ok(())
    }

    /// A container's size and what is left of it.
    pub fn container_size(&mut self, id: u32) -> Result<(u32, u32), i32> {
        if id == DEFAULT_CONTAINER {
            return Ok((USER_TOTAL, USER_TOTAL - self.used));
        }
        self.container(id).map(|(_, c)| (c.total, c.total - c.used))
    }

    /// Takes `size` of the process's user memory, and of `container` when it is not the default
    /// one; its place.
    fn charge(&mut self, container: u32, size: u32) -> Result<Option<usize>, i32> {
        let left = USER_TOTAL - self.used;
        let place = match container {
            DEFAULT_CONTAINER => None,
            id => Some(self.container(id)?),
        };
        if size > left || place.as_ref().is_some_and(|(_, c)| size > c.total - c.used) {
            return Err(ENOMEM);
        }
        let place = place.map(|(i, c)| {
            c.used += size;
            i
        });
        self.used += size;
        Ok(place)
    }

    fn give_back(&mut self, container: Option<usize>, size: u32) {
        self.used -= size;
        if let Some(c) = container.and_then(|i| self.containers[i].as_mut()) {
            c.used -= size;
        }
    }

    /// Maps `size` zeroed bytes of virtual memory, said to be backed by `backing`.
    pub fn vm_map(
        &mut self,
        space: &impl Space,
        size: u64,
        backing: u64,
        container: u32,
    ) -> Result<u32, i32> {
        let whole = |v: u64, unit: u32| {
            u32::try_from(v)
                .ok()
                .filter(|v| *v != 0 && v.is_multiple_of(unit))
                .ok_or(EINVAL)
        };
        let (size, backing) = (whole(size, VM_UNIT)?, whole(backing, VM_BACKING_UNIT)?);
        if u64::from(size) > SYS_VM.end - SYS_VM.start {
            return Err(EINVAL);
        }
        let mut at = SYS_VM.start as u32;
        for (&start, m) in &self.mappings {
            if start - at >= size {
                break;
            }
            at = start + m.size;
        }
        if u64::from(at) + u64::from(size) > SYS_VM.end {
            return Err(ENOMEM);
        }
        let container = self.charge(container, backing)?;
        if !space.commit(at, size) {
            self.give_back(container, backing);
            return Err(ENOMEM);
        }
        space.zero(at, size);
        self.mappings.insert(
            at,
            Mapping {
                size,
                backing,
                container,
            },
        );
        Ok(at)
    }

    /// Ends the mapping that starts at `at`.
    pub fn vm_unmap(&mut self, at: u32) -> Result<(), i32> {
        let m = self.mappings.remove(&at).ok_or(EINVAL)?;
        self.give_back(m.container, m.backing);
        Ok(())
    }

    /// Changes what the mapping at `at` is backed by: `size` more, or less for `less`.
    pub fn vm_back(&mut self, at: u32, size: u64, less: bool) -> Result<(), i32> {
        let size = u32::try_from(size)
            .ok()
            .filter(|s| *s != 0 && s.is_multiple_of(VM_BACKING_UNIT))
            .ok_or(EINVAL)?;
        let m = self.mappings.get(&at).ok_or(EINVAL)?;
        let (container, backing) = (m.container, m.backing);
        let backing = if less {
            let left = backing.checked_sub(size).ok_or(EINVAL)?;
            self.give_back(container, size);
            left
        } else {
            let id = container.map_or(DEFAULT_CONTAINER, |i| i as u32 + 1);
            self.charge(id, size)?;
            backing + size
        };
        if let Some(m) = self.mappings.get_mut(&at) {
            m.backing = backing;
        }
        Ok(())
    }

    /// Whether `[at, at + size)` is in one mapping.
    fn vm_holds(&self, at: u32, size: u32) -> bool {
        self.mappings
            .range(..=at)
            .next_back()
            .is_some_and(|(a, m)| at - a <= m.size && size <= m.size - (at - a))
    }

    /// Reserves `size` bytes of address space aligned to `align` (64 KB for 0).
    pub fn reserve(&mut self, space: &impl Space, size: u64, align: u64) -> Result<u32, i32> {
        let align = if align == 0 {
            u64::from(PAGE_64K)
        } else {
            align
        };
        let fits = |v: u64| u32::try_from(v).is_ok();
        if size == 0 || !fits(size) || !fits(align) || !align.is_power_of_two() {
            return Err(EINVAL);
        }
        let size = size.next_multiple_of(align);
        let base = space.mapper_base();
        let at = self
            .room(space, self.reserved_to.unwrap_or(base), size, align)
            .or_else(|| self.room(space, base, size, align))
            .ok_or(ENOMEM)?;
        let narrow = |v: u64| u32::try_from(v).map_err(|_| ENOMEM);
        let (start, end) = (narrow(at)?, narrow(at + size)?);
        if !space.commit(start, end - start) {
            return Err(ENOMEM);
        }
        self.reservations.push(start..end);
        self.reserved_to = self.reserved_to.max(Some(end));
        Ok(start)
    }

    /// The first place from `first` on for a reservation.
    fn room(&self, space: &impl Space, first: u32, size: u64, align: u64) -> Option<u64> {
        let mut at = u64::from(first);
        // A reservation owns its whole aligned span, and aligning can move it into the next
        // window, so look again after every step.
        loop {
            at = at.next_multiple_of(align);
            if at + size > MAPPER_END {
                return None;
            }
            let next = self
                .reservations
                .iter()
                .map(|r| u64::from(r.start)..u64::from(r.end))
                .filter(|r| at < r.end && r.start < at + size)
                .map(|r| r.end)
                .fold(
                    past_kept(space, &[HLE_HEAP, AUDIO, SYS_VM], at, size),
                    u64::max,
                );
            if next == at {
                return Some(at);
            }
            at = next;
        }
    }

    /// Reserves [`FIXED`]; `EEXIST` when any of it is taken.
    pub fn reserve_fixed(&mut self, space: &impl Space) -> Result<(), i32> {
        let size = FIXED.end - FIXED.start;
        let at = u64::from(FIXED.start);
        if self.reservations.iter().any(|r| meet(r, &FIXED))
            || past_kept(space, &[], at, u64::from(size)) != at
        {
            return Err(EEXIST);
        }
        if !space.commit(FIXED.start, size) {
            return Err(ENOMEM);
        }
        // `reserved_to` stays: the others go on from where they were.
        self.reservations.push(FIXED);
        Ok(())
    }

    /// Names a queue for the page faults of the reservation that starts at `at`, once.
    pub fn tell_of_faults(&mut self, at: u32) -> Result<(), i32> {
        if !self.reservations.iter().any(|r| r.start == at) {
            return Err(EINVAL);
        }
        if self.told_of_faults.contains(&at) {
            return Err(EBUSY);
        }
        self.told_of_faults.push(at);
        Ok(())
    }

    /// Whether the block mapped at `at` can be given the access rights `flags`.
    pub fn change_access(&self, at: u32, flags: u64) -> Result<(), i32> {
        let mut mapped = self.shared.values().filter_map(Shared::mapped);
        if ACCESS.contains(&flags) && mapped.any(|m| m.start == at) {
            Ok(())
        } else {
            Err(EINVAL)
        }
    }

    /// Gives back the reservation that starts at `at`.
    pub fn unreserve(&mut self, at: u32) -> Result<(), i32> {
        let i = self.reservations.iter().position(|r| r.start == at);
        let i = i.ok_or(EINVAL)?;
        let range = self.reservations[i].clone();
        if self.taken(&range).is_some() {
            return Err(EBUSY);
        }
        self.reservations.remove(i);
        self.told_of_faults.retain(|&r| r != at);
        Ok(())
    }

    /// The end of a memory block mapped somewhere in `range`.
    fn taken(&self, range: &Range<u32>) -> Option<u32> {
        let mut mapped = self.shared.values().filter_map(Shared::mapped);
        mapped.find(|m| meet(m, range)).map(|m| m.end)
    }

    /// The id of a new memory block, in `container` unless that is the default one.
    pub fn create_shared(&mut self, size: u64, flags: u32, container: u32) -> Result<u32, i32> {
        let page = match flags & FLAG_PAGE {
            0 | FLAG_1M => MB,
            FLAG_64K => PAGE_64K,
            _ => return Err(EINVAL),
        };
        let size = u32::try_from(size).map_err(|_| ENOMEM)?;
        if size == 0 || !size.is_multiple_of(page) {
            return Err(EALIGN);
        }
        let container = match container {
            DEFAULT_CONTAINER => None,
            id => self.charge(id, size)?,
        };
        let id = self.next_shared;
        self.next_shared += 1;
        self.shared.insert(
            id,
            Shared {
                size,
                page,
                container,
                contents: Contents::New,
            },
        );
        Ok(id)
    }

    pub fn destroy_shared(&mut self, id: u32) -> Result<(), i32> {
        let b = self.shared.get(&id).ok_or(ESRCH)?;
        if b.mapped().is_some() {
            return Err(EBUSY);
        }
        let (container, size) = (b.container, b.size);
        self.shared.remove(&id);
        if container.is_some() {
            self.give_back(container, size);
        }
        Ok(())
    }

    /// Maps memory block `id` at `at`, inside one reservation.
    pub fn map(&mut self, space: &impl Space, id: u32, at: u32) -> Result<(), i32> {
        let b = self.shared.get(&id).ok_or(ESRCH)?;
        let (size, page) = (b.size, b.page);
        if !at.is_multiple_of(page) {
            return Err(EALIGN);
        }
        let to = at..at.checked_add(size).ok_or(EINVAL)?;
        let holds = |r: &Range<u32>| r.start <= to.start && to.end <= r.end;
        if !self.reservations.iter().any(holds) {
            return Err(EINVAL);
        }
        // On the console a block can be in two places at once.
        if b.mapped().is_some() || self.taken(&to).is_some() {
            return Err(EBUSY);
        }
        if !space.commit(at, size) {
            return Err(ENOMEM);
        }
        // Read before anything is written, since the two places may overlap.
        let mut kept = None;
        for (&other, b) in &mut self.shared {
            match b.contents {
                Contents::Left(from) if other == id && from != at => {
                    kept = Some(space.read(from, size));
                }
                Contents::Left(from) if other != id && meet(&(from..from + b.size), &to) => {
                    b.contents = Contents::Saved(space.read(from, b.size));
                }
                _ => {}
            }
        }
        let b = self.shared.get_mut(&id).ok_or(ESRCH)?;
        match std::mem::replace(&mut b.contents, Contents::Mapped(at)) {
            Contents::New => space.zero(at, size),
            Contents::Saved(bytes) => space.write(at, &bytes),
            Contents::Left(_) | Contents::Mapped(_) => {
                if let Some(bytes) = kept {
                    space.write(at, &bytes);
                }
            }
        }
        Ok(())
    }

    /// Maps memory block `id` in the first free place at or after `start` in the reservation
    /// `start` lies in, or in any reservation when it is 0; where that is.
    pub fn search_and_map(&mut self, space: &impl Space, start: u32, id: u32) -> Result<u32, i32> {
        let size = self.shared.get(&id).ok_or(ESRCH)?.size;
        let mut failed = EINVAL;
        let mut found = None;
        for r in &self.reservations {
            if start != 0 && !r.contains(&start) {
                continue;
            }
            failed = ENOMEM;
            let mut from = r.start.max(start);
            while let Some(at) = from.checked_next_multiple_of(MB)
                && let Some(end) = at.checked_add(size)
                && end <= r.end
            {
                let Some(next) = self.taken(&(at..end)) else {
                    found = Some(at);
                    break;
                };
                from = next;
            }
            if found.is_some() {
                break;
            }
        }
        let at = found.ok_or(failed)?;
        self.map(space, id, at).map(|()| at)
    }

    /// Unmaps the memory block mapped at `at`; its id.
    pub fn unmap(&mut self, at: u32) -> Result<u32, i32> {
        let mut blocks = self.shared.iter_mut();
        let (&id, b) = blocks
            .find(|(_, b)| matches!(b.contents, Contents::Mapped(a) if a == at))
            .ok_or(EINVAL)?;
        b.contents = Contents::Left(at);
        Ok(id)
    }
}

pub mod ffi {
    //! The syscall handlers as the dispatch table takes them.
    #[cfg(not(test))]
    pub use calls::{imports, sys_memory_init};
    use std::sync::atomic::AtomicU32;

    /// `uint32_t sys_mapper_base`: where reservations start. A port that knows its title's
    /// memory map may move it before guest code runs (A Crack in Time's 256 MB heap lies at
    /// `0x2000_0000`).
    #[unsafe(no_mangle)]
    #[allow(non_upper_case_globals, reason = "its C name")]
    pub static sys_mapper_base: AtomicU32 = AtomicU32::new(0x4000_0000);

    #[cfg(not(test))]
    mod calls {
        use super::super::super::cell::{EINVAL, ESRCH, OK, Syscall, Table, env_on, first, ret};
        use super::super::super::event_queue;
        use super::super::{DEFAULT_CONTAINER, Memory, Space};
        use crate::hle::guest;
        use crate::ppu::context::PpuContext;
        use crate::ppu::hle::CtxFn;
        use crate::ppu::{image, touched};
        use std::ffi::CStr;
        use std::sync::atomic::{AtomicU32, Ordering};
        use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

        static MEMORY: Mutex<Memory> = Mutex::new(Memory::new());

        fn memory() -> MutexGuard<'static, Memory> {
            MEMORY.lock().unwrap_or_else(PoisonError::into_inner)
        }

        struct Guest;

        impl Space for Guest {
            fn past_image(&self, addr: u64, end: u64) -> u64 {
                image::loaded().as_ref().map_or(addr, |i| i.past(addr, end))
            }
            fn injected(&self) -> u32 {
                unsafe extern "C" {
                    static ppu_hle_inject_base: u32;
                }
                // SAFETY: the port sets it before guest code runs.
                unsafe { std::ptr::read_volatile(&raw const ppu_hle_inject_base) }
            }
            fn mapper_base(&self) -> u32 {
                super::sys_mapper_base.load(Ordering::Relaxed)
            }
            fn commit(&self, addr: u32, size: u32) -> bool {
                crate::vm::vm_commit(addr, size) == OK
            }
            fn zero(&self, addr: u32, size: u32) {
                let host = crate::vm::base().wrapping_add(addr as usize);
                // SAFETY: committed guest memory that nothing uses yet.
                unsafe { touched::zero_block(host, size as usize) };
            }
            fn read(&self, addr: u32, size: u32) -> Vec<u8> {
                let mut bytes = Vec::with_capacity(size as usize);
                let host = crate::vm::base().wrapping_add(addr as usize);
                // SAFETY: committed guest memory, of an unmapped block that the title leaves
                // alone, and the room for it.
                unsafe {
                    std::ptr::copy_nonoverlapping(host, bytes.as_mut_ptr(), size as usize);
                    bytes.set_len(size as usize);
                }
                bytes
            }
            fn write(&self, addr: u32, bytes: &[u8]) {
                let host = crate::vm::base().wrapping_add(addr as usize);
                // SAFETY: as `zero`.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), host, bytes.len()) };
            }
        }

        /// Writes `v` where the guest asked for it, if anywhere.
        fn answer(out: u32, v: Result<u32, i32>) -> i64 {
            match v {
                Ok(v) => {
                    if out != 0 {
                        guest::w32(out, v);
                    }
                    ret(OK)
                }
                Err(e) => ret(e),
            }
        }

        fn code(v: Result<(), i32>) -> i64 {
            ret(v.err().unwrap_or(OK))
        }

        fn allocate_from(c: &PpuContext, container: u32, flags: u32, out: u32) -> i64 {
            let v = memory().allocate(&Guest, c.arg64(0), flags, container);
            // A title that retries allocations would flood the log.
            static TRACE: OnceLock<bool> = OnceLock::new();
            if env_on(&TRACE, "SYS_MEMORY_TRACE") {
                let size = c.arg64(0);
                eprintln!(
                    "[sys_memory] allocate(size={size:#X}, flags={flags:#X}, container={container:#X}) -> {v:#X?}"
                );
            }
            answer(out, v)
        }

        /// 348: r3 = size, r4 = flags, r5 = address out.
        fn allocate(c: &PpuContext) -> i64 {
            allocate_from(c, DEFAULT_CONTAINER, c.arg32(1), c.arg32(2))
        }

        /// 350: r3 = size, r4 = container, r5 = flags, r6 = address out.
        fn allocate_from_container(c: &PpuContext) -> i64 {
            allocate_from(c, c.arg32(1), c.arg32(2), c.arg32(3))
        }

        /// 349: r3 = address.
        fn free(c: &PpuContext) -> i64 {
            static SAID: AtomicU32 = AtomicU32::new(0);
            let at = c.arg32(0);
            if first(&SAID, 5) {
                eprintln!("[sys_memory] free({at:#010X}) lr={:#010X}", c.lr);
            }
            code(memory().free(at))
        }

        /// 351: r3 = address, r4 = `sys_page_attribute_t` out: attribute u64, access right u64,
        /// page size u32 (what titles look at), pad.
        fn page_attribute(c: &PpuContext) -> i64 {
            let (at, out) = (c.arg32(0), c.arg32(1));
            let page = memory().page_size(at);
            if out != 0 {
                guest::w64(out, 0x4_0000);
                guest::w64(out + 8, 8);
                guest::w32(out + 0x10, page);
                guest::w32(out + 0x14, 0);
            }
            ret(OK)
        }

        /// 352: r3 = `sys_memory_info_t` out: total and available. Always 256 MB and 192 MB:
        /// what the loader has told every title.
        fn user_memory_size(c: &PpuContext) -> i64 {
            let out = c.arg32(0);
            if out != 0 {
                guest::w32(out, 0x1000_0000);
                guest::w32(out + 4, 0x0C00_0000);
            }
            ret(OK)
        }

        /// 324 and 341: r3 = id out, r4 = size.
        fn container_create(c: &PpuContext) -> i64 {
            answer(c.arg32(0), memory().create_container(c.arg32(1)))
        }

        /// 325 and 342: r3 = id.
        fn container_destroy(c: &PpuContext) -> i64 {
            code(memory().destroy_container(c.arg32(0)))
        }

        /// 343: r3 = `sys_memory_info_t` out, r4 = id.
        fn container_size(c: &PpuContext) -> i64 {
            let out = c.arg32(0);
            let size = memory().container_size(c.arg32(1));
            code(size.map(|(total, free)| {
                if out != 0 {
                    guest::w32(out, total);
                    guest::w32(out + 4, free);
                }
            }))
        }

        /// 330: r3 = size, r4 = flags, r5 = alignment, r6 = address out.
        fn mapper_allocate_address(c: &PpuContext) -> i64 {
            answer(c.arg32(3), memory().reserve(&Guest, c.arg64(0), c.arg64(2)))
        }

        /// Says why a mapper call failed, a few times: titles tend to stop there.
        fn told<T: std::fmt::Debug>(
            call: &str,
            c: &PpuContext,
            v: Result<T, i32>,
        ) -> Result<T, i32> {
            static SAID: AtomicU32 = AtomicU32::new(0);
            if let Err(e) = v
                && first(&SAID, 16)
            {
                let args = [0, 1, 2, 3].map(|n| c.arg64(n));
                eprintln!("[sys_mmapper] {call}{args:X?} -> {e:08X} lr={:#010X}", c.lr);
            }
            v
        }

        /// 331: r3 = address.
        fn mapper_free_address(c: &PpuContext) -> i64 {
            code(told("free_address", c, memory().unreserve(c.arg32(0))))
        }

        /// 332: r3 = a key for other processes, which there are none of, r4 = size, r5 = flags,
        /// r6 = id out.
        fn mapper_allocate_shared(c: &PpuContext) -> i64 {
            let v = memory().create_shared(c.arg64(1), c.arg32(2), DEFAULT_CONTAINER);
            answer(c.arg32(3), told("allocate_shared_memory", c, v))
        }

        /// 362: r3 = key, r4 = size, r5 = container, r6 = flags, r7 = id out.
        fn mapper_allocate_shared_from(c: &PpuContext) -> i64 {
            let v = memory().create_shared(c.arg64(1), c.arg32(3), c.arg32(2));
            answer(
                c.arg32(4),
                told("allocate_shared_memory_from_container", c, v),
            )
        }

        /// 329, `sys_mmapper_free_memory`: r3 = id.
        fn mapper_free_shared(c: &PpuContext) -> i64 {
            code(told("free_memory", c, memory().destroy_shared(c.arg32(0))))
        }

        /// 326: no arguments. The title knows the address.
        fn mapper_allocate_fixed_address(c: &PpuContext) -> i64 {
            code(told(
                "allocate_fixed_address",
                c,
                memory().reserve_fixed(&Guest),
            ))
        }

        /// 327: r3 = a reservation, r4 = event queue.
        fn mapper_enable_page_fault_notification(c: &PpuContext) -> i64 {
            static SAID: AtomicU32 = AtomicU32::new(0);
            let v = event_queue::generation(c.arg32(1))
                .ok_or(ESRCH)
                .and_then(|_| memory().tell_of_faults(c.arg32(0)));
            if v.is_ok() && first(&SAID, 1) {
                eprintln!(
                    "[sys_mmapper] page faults at {:#010X} go to queue {}: there are none, all of it \
                     is memory",
                    c.arg32(0),
                    c.arg32(1)
                );
            }
            code(told("enable_page_fault_notification", c, v))
        }

        /// 339: r3 = key, r4 = size, r5 = flags, r6 = entries, r7 = how many, r8 = id out. The
        /// entries are extra attributes, which mean nothing here.
        fn mapper_allocate_shared_ext(c: &PpuContext) -> i64 {
            let v = memory().create_shared(c.arg64(1), c.arg32(2), DEFAULT_CONTAINER);
            answer(c.arg32(5), told("allocate_shared_memory_ext", c, v))
        }

        /// 328: r3 = key, r4 = size, r5 = flags, r6 = container, r7 = entries, r8 = how many,
        /// r9 = id out.
        fn mapper_allocate_shared_from_ext(c: &PpuContext) -> i64 {
            let v = memory().create_shared(c.arg64(1), c.arg32(2), c.arg32(3));
            answer(
                c.arg32(6),
                told("allocate_shared_memory_from_container_ext", c, v),
            )
        }

        /// 336: r3 = where a block is mapped, r4 = flags.
        fn mapper_change_access(c: &PpuContext) -> i64 {
            let v = memory().change_access(c.arg32(0), c.arg64(1));
            code(told("change_address_access_right", c, v))
        }

        /// 334, `sys_mmapper_map_memory`: r3 = address, r4 = id, r5 = flags.
        fn mapper_map(c: &PpuContext) -> i64 {
            let v = memory().map(&Guest, c.arg32(1), c.arg32(0));
            code(told("map_memory", c, v))
        }

        /// 335, `sys_mmapper_unmap_memory`: r3 = address, r4 = id out.
        fn mapper_unmap(c: &PpuContext) -> i64 {
            let v = memory().unmap(c.arg32(0));
            answer(c.arg32(1), told("unmap_memory", c, v))
        }

        /// 337: r3 = where to start, r4 = memory block, r5 = flags, r6 = address out.
        fn mapper_search_and_map(c: &PpuContext) -> i64 {
            let v = memory().search_and_map(&Guest, c.arg32(0), c.arg32(1));
            answer(c.arg32(3), told("search_and_map", c, v))
        }

        /// `sys_mmapper_allocate_memory`: r3 = size, r4 = flags, r5 = id out.
        fn allocate_memory(c: &PpuContext) -> i64 {
            let v = memory().create_shared(c.arg64(0), c.arg32(1), DEFAULT_CONTAINER);
            answer(c.arg32(2), told("allocate_memory", c, v))
        }

        /// `sys_mmapper_allocate_memory_from_container`: r3 = size, r4 = container, r5 = flags,
        /// r6 = id out.
        fn allocate_memory_from(c: &PpuContext) -> i64 {
            let v = memory().create_shared(c.arg64(0), c.arg32(2), c.arg32(1));
            answer(c.arg32(3), told("allocate_memory_from_container", c, v))
        }

        /// The mapper's calls that a title imports by name.
        pub fn imports() -> [(&'static CStr, CtxFn); 5] {
            macro_rules! imports {
                ($($name:literal => $f:ident),* $(,)?) => {
                    [$(($name, {
                        unsafe extern "C" fn call(c: *mut PpuContext) {
                            // SAFETY: the dispatcher passes the calling thread's own context.
                            let c = unsafe { &mut *c };
                            c.gpr[3] = $f(c).cast_unsigned();
                        }
                        call as CtxFn
                    })),*]
                };
            }
            imports! {
                c"sys_mmapper_allocate_memory" => allocate_memory,
                c"sys_mmapper_allocate_memory_from_container" => allocate_memory_from,
                c"sys_mmapper_map_memory" => mapper_map,
                c"sys_mmapper_unmap_memory" => mapper_unmap,
                c"sys_mmapper_free_memory" => mapper_free_shared,
            }
        }

        /// 300 and 313: r3 = size, r4 = what backs it, r5 = container, r6 = flags, r7 = policy,
        /// r8 = address out.
        fn vm_map(c: &PpuContext) -> i64 {
            let v = memory().vm_map(&Guest, c.arg64(0), c.arg64(1), c.arg32(2));
            answer(c.arg32(5), v)
        }

        /// 301: r3 = address.
        fn vm_unmap(c: &PpuContext) -> i64 {
            code(memory().vm_unmap(c.arg32(0)))
        }

        /// 302: r3 = address, r4 = size.
        fn vm_append(c: &PpuContext) -> i64 {
            code(memory().vm_back(c.arg32(0), c.arg64(1), false))
        }

        /// 303: r3 = address, r4 = size.
        fn vm_return(c: &PpuContext) -> i64 {
            code(memory().vm_back(c.arg32(0), c.arg64(1), true))
        }

        /// 304 to 310, which say what to keep in memory, bring in or write out: r3 = address,
        /// r4 = size.
        fn vm_hint(c: &PpuContext) -> i64 {
            let held = memory().vm_holds(c.arg32(0), c.arg32(1));
            ret(if held { OK } else { EINVAL })
        }

        macro_rules! handlers {
            ($($num:literal => $f:ident),* $(,)?) => {
                [$(($num, {
                    unsafe extern "C" fn call(ctx: *mut PpuContext) -> i64 {
                        // SAFETY: the dispatcher passes the calling thread's own context.
                        $f(unsafe { &*ctx })
                    }
                    call
                })),*]
            };
        }

        /// `void sys_memory_init(lv2_syscall_table*)`: forgets every allocation and registers
        /// the calls. The executable is already loaded.
        ///
        /// # Safety
        /// `tbl` is the dispatch table.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn sys_memory_init(tbl: *mut Table) {
            *memory() = Memory::new();
            let calls: [(usize, Syscall); 35] = handlers! {
                300 => vm_map, 301 => vm_unmap, 302 => vm_append, 303 => vm_return,
                304 => vm_hint, 305 => vm_hint, 306 => vm_hint, 307 => vm_hint,
                308 => vm_hint, 309 => vm_hint, 310 => vm_hint, 313 => vm_map,
                324 => container_create, 325 => container_destroy, 343 => container_size,
                348 => allocate, 349 => free, 350 => allocate_from_container,
                351 => page_attribute, 352 => user_memory_size,
                341 => container_create, 342 => container_destroy,
                326 => mapper_allocate_fixed_address,
                327 => mapper_enable_page_fault_notification,
                328 => mapper_allocate_shared_from_ext, 336 => mapper_change_access,
                339 => mapper_allocate_shared_ext,
                329 => mapper_free_shared, 330 => mapper_allocate_address,
                331 => mapper_free_address, 332 => mapper_allocate_shared, 334 => mapper_map,
                335 => mapper_unmap, 337 => mapper_search_and_map,
                362 => mapper_allocate_shared_from,
            };
            // SAFETY: the caller's contract.
            let tbl = unsafe { &mut *tbl };
            for (num, f) in calls {
                tbl.set(num, f);
            }
        }
    }
}

#[cfg(test)]
mod tests;
