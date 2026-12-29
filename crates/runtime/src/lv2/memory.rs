//! lv2 user memory (`sys_memory`: 324, 325, 343, 348 to 352) and address reservations
//! (`sys_mmapper`: 330, 337).
//!
//! The two hand out separate parts of the guest space. User memory goes first fit into
//! `0x1000_0000..0x2000_0000`, reuses what was freed and counts against the 213 MB a title gets.
//! Reservations are taken upwards from [`ffi::sys_mapper_base`] and never given back. Both step
//! around the loaded executable and the windows the runtime keeps for itself.
//!
//! All state is behind one lock, containers included. [`Memory`] knows the guest space only
//! through [`Space`], so the tests run it over a pretend one.

use super::cell::{EAGAIN, EBUSY, EINVAL, ENOMEM, ESRCH};
use std::collections::BTreeMap;
use std::ops::Range;

/// What a title may allocate: the console's user memory less the kernel's.
pub const USER_TOTAL: u32 = 213 << 20;
const USER: Range<u64> = 0x1000_0000..0x2000_0000;
/// Where reservations have to end.
const MAPPER_END: u64 = 0xC000_0000;
/// Blocks inside a reservation are whole megabytes.
const MB: u32 = 1 << 20;
const PAGE_64K: u32 = 0x1_0000;
/// `SYS_MEMORY_PAGE_SIZE_1M`, an allocation flag.
const FLAG_1M: u32 = 0x400;
/// `SYS_MEMORY_CONTAINER_ID_INVALID`: the container a process starts with, all its user memory.
pub const DEFAULT_CONTAINER: u32 = u32::MAX;
const CONTAINERS: usize = 16;

/// The windows of `runtime/memory/vm.h` that the runtime's own allocators use.
const TLS: Range<u64> = 0x10F0_0000..0x1100_0000;
const HLE_HEAP: Range<u64> = 0x5000_0000..0x5800_0000;
const AUDIO: Range<u64> = 0x5800_0000..0x5900_0000;
const SYS_VM: Range<u64> = 0x6000_0000..0x7000_0000;
const INJECTED_SIZE: u64 = 16 << 20;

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

/// An address range `sys_mmapper_allocate_address` gave out, filled from `next` on.
struct Reservation {
    range: Range<u32>,
    next: u32,
}

/// Every allocation of the process.
pub struct Memory {
    blocks: BTreeMap<u32, Block>,
    used: u32,
    containers: [Option<Container>; CONTAINERS],
    reservations: Vec<Reservation>,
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
        let charged = match container {
            DEFAULT_CONTAINER => None,
            id => Some(self.container(id).map(|(i, c)| (i, c.total - c.used))?),
        };
        let page = if flags & FLAG_1M == 0 { PAGE_64K } else { MB };
        let size = u32::try_from(size)
            .ok()
            .filter(|&s| s != 0)
            .and_then(|s| s.checked_next_multiple_of(page))
            .ok_or(EINVAL)?;
        if size > USER_TOTAL - self.used || charged.is_some_and(|(_, free)| size > free) {
            return Err(ENOMEM);
        }
        let at = self
            .gap(space, size, page)
            .filter(|&at| space.commit(at, size))
            .ok_or(ENOMEM)?;
        space.zero(at, size);
        let container = charged.map(|(i, _)| i);
        self.blocks.insert(
            at,
            Block {
                size,
                page,
                container,
            },
        );
        self.used += size;
        if let Some(c) = container.and_then(|i| self.containers[i].as_mut()) {
            c.used += size;
        }
        Ok(at)
    }

    /// Frees the allocation that starts at `at`.
    pub fn free(&mut self, at: u32) -> Result<(), i32> {
        let b = self.blocks.remove(&at).ok_or(EINVAL)?;
        self.used -= b.size;
        if let Some(c) = b.container.and_then(|i| self.containers[i].as_mut()) {
            c.used -= b.size;
        }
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
        let first = self
            .reservations
            .last()
            .map_or_else(|| space.mapper_base(), |r| r.range.end);
        let mut at = u64::from(first);
        // A reservation owns its whole aligned span, and aligning can move it into the next
        // window, so look again after every step.
        loop {
            at = at.next_multiple_of(align);
            let next = past_kept(space, &[HLE_HEAP, AUDIO, SYS_VM], at, size);
            if next == at {
                break;
            }
            at = next;
        }
        if at + size > MAPPER_END {
            return Err(ENOMEM);
        }
        let narrow = |v: u64| u32::try_from(v).map_err(|_| ENOMEM);
        let (start, size) = (narrow(at)?, narrow(size)?);
        if !space.commit(start, size) {
            return Err(ENOMEM);
        }
        self.reservations.push(Reservation {
            range: start..start + size,
            next: start,
        });
        Ok(start)
    }

    /// Takes `size` bytes at or after `start` in the reservation `start` lies in, or anywhere
    /// in the first reservation with room when it is 0.
    pub fn map(&mut self, space: &impl Space, start: u32, size: u32) -> Result<u32, i32> {
        let mb = u64::from(MB);
        let mut failed = EINVAL;
        for r in &mut self.reservations {
            if start != 0 && !r.range.contains(&start) {
                continue;
            }
            failed = ENOMEM;
            let at = u64::from(r.next.max(start)).next_multiple_of(mb);
            let end = (at + u64::from(size)).next_multiple_of(mb);
            let (Ok(at), Ok(end)) = (u32::try_from(at), u32::try_from(end)) else {
                continue;
            };
            if end <= r.range.end && space.commit(at, size) {
                r.next = end;
                return Ok(at);
            }
        }
        Err(failed)
    }
}

pub mod ffi {
    //! The syscall handlers as the dispatch table takes them.
    #[cfg(not(test))]
    pub use calls::sys_memory_init;
    use std::sync::atomic::AtomicU32;

    /// `uint32_t sys_mapper_base`: where reservations start. A port that knows its title's
    /// memory map may move it before guest code runs (A Crack in Time's 256 MB heap lies at
    /// `0x2000_0000`).
    #[unsafe(no_mangle)]
    #[allow(non_upper_case_globals, reason = "its C name")]
    pub static sys_mapper_base: AtomicU32 = AtomicU32::new(0x4000_0000);

    #[cfg(not(test))]
    mod calls {
        use super::super::super::cell::{OK, Syscall, Table, env_on, first, ret};
        use super::super::{DEFAULT_CONTAINER, MB, Memory, Space};
        use crate::hle::guest;
        use crate::ppu::context::PpuContext;
        use crate::ppu::{image, sysprx, touched};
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

        /// 324: r3 = id out, r4 = size.
        fn container_create(c: &PpuContext) -> i64 {
            answer(c.arg32(0), memory().create_container(c.arg32(1)))
        }

        /// 325: r3 = id.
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

        /// 337: r3 = where to start, r4 = memory block, r5 = flags, r6 = address out.
        fn mapper_search_and_map(c: &PpuContext) -> i64 {
            let size = match sysprx::block_size(c.arg32(1)) {
                0 => MB,
                n => n,
            };
            answer(c.arg32(3), memory().map(&Guest, c.arg32(0), size))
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
            let calls: [(usize, Syscall); 10] = handlers! {
                324 => container_create, 325 => container_destroy, 343 => container_size,
                348 => allocate, 349 => free, 350 => allocate_from_container,
                351 => page_attribute, 352 => user_memory_size,
                330 => mapper_allocate_address, 337 => mapper_search_and_map,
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
