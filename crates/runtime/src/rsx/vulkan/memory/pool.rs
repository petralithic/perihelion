//! The image memory pool. An allocation per image costs the driver far more than a piece of a
//! block, and Windows drivers allow 4096 of them in all, which the texture cache alone would use
//! up. Images of up to `RSX_VK_POOL_KB` (4096) take a piece of a 16 MB block instead: best fit in
//! 4 KB units at the alignment the image asks for ([`BlockHeap`]). Only optimally tiled images live
//! in the blocks, so `bufferImageGranularity` never applies. `RSX_VK_POOL=0`: an allocation each.
//!
//! The driver is only called with the pool unlocked: a block can take it milliseconds, and every
//! other thread that wants a piece would wait for as long.

use crate::rsx::block_heap::BlockHeap;
use ash::vk;
use std::sync::{Mutex, MutexGuard, PoisonError};

const UNIT: u64 = 4096;
/// The bytes of a block.
pub const BLOCK: u64 = 16 << 20;
/// The most blocks. A piece's number has room for more.
const BLOCKS: usize = 255;

/// The empty blocks of a memory type kept for what comes next. A level's working set swings by more
/// than one block, and every swing would be an allocation (pages zeroed and mapped for the GPU).
const SPARE: usize = 2;
/// While a block was made this recently, up to [`Pool::spares`] stay: the ones given back were made
/// again seconds later, several times a minute.
const HOLD_US: u64 = 60_000_000;
/// After that, one goes back this often.
const TRIM_US: u64 = 2_000_000;

/// The driver's side of the blocks.
pub trait Driver {
    /// A block of memory type `kind`.
    fn make(&self, kind: u32) -> Option<vk::DeviceMemory>;
    fn free(&self, block: vk::DeviceMemory);
}

struct Block {
    memory: vk::DeviceMemory,
    kind: u32,
    /// The bytes of pieces in use.
    used: u64,
}

#[derive(Default)]
struct State {
    blocks: Vec<Option<Block>>,
    /// One space of offsets for each memory type, block `j` at `j * BLOCK`.
    heaps: [Option<BlockHeap>; vk::MAX_MEMORY_TYPES],
    pieces: usize,
    /// When a block was last made.
    grew: Option<u64>,
    trimmed: u64,
    said: u32,
}

/// A piece of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    /// What [`Pool::free`] takes; never 0.
    pub number: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// The bytes of pieces in use.
    pub live: u64,
    pub blocks: usize,
    pub pieces: usize,
}

pub struct Pool {
    state: Mutex<State>,
    /// The largest image that goes in a block; 0 for none.
    largest: u64,
    /// The most empty blocks of a type kept while the pool grows.
    spares: usize,
}

impl State {
    fn blocks(&self) -> impl Iterator<Item = (usize, &Block)> {
        let all = self.blocks.iter().enumerate();
        all.filter_map(|(i, b)| Some((i, b.as_ref()?)))
    }

    fn heap(&mut self, kind: u32) -> &mut BlockHeap {
        self.heaps[kind as usize].get_or_insert_with(|| BlockHeap::new(BLOCK, UNIT))
    }

    /// Adds a block, or gives it back when the table is full.
    fn add(
        &mut self,
        memory: vk::DeviceMemory,
        kind: u32,
        now: u64,
    ) -> Result<(), vk::DeviceMemory> {
        let at = self.blocks.iter().position(Option::is_none);
        let at = at.unwrap_or(self.blocks.len());
        if at == BLOCKS {
            return Err(memory);
        }
        if at == self.blocks.len() {
            self.blocks.push(None);
        }
        self.blocks[at] = Some(Block {
            memory,
            kind,
            used: 0,
        });
        self.heap(kind).add_chunk(at as u64);
        self.grew = Some(now);
        if self.said < 64 {
            self.said += 1;
            eprintln!(
                "[RSX vulkan] image pool: {} blocks of {} MB (memory type {kind}), {} images in them",
                self.blocks().count(),
                BLOCK >> 20,
                self.pieces
            );
        }
        Ok(())
    }

    fn piece(&mut self, kind: u32, bytes: u64, align: u64) -> Option<Piece> {
        let heap = self.heap(kind);
        let at = heap.alloc(bytes, align)?;
        let taken = heap.block_bytes(bytes);
        let block = self.blocks[(at / BLOCK) as usize].as_mut()?;
        block.used += taken;
        self.pieces += 1;
        Some(Piece {
            memory: block.memory,
            offset: at % BLOCK,
            number: (at / UNIT) as u32 + 1,
        })
    }

    /// Takes the empty block `at` out: nothing else can reach it.
    fn remove(&mut self, at: usize) -> Option<vk::DeviceMemory> {
        let block = self.blocks[at].take()?;
        self.heap(block.kind).remove_chunk(at as u64);
        Some(block.memory)
    }
}

impl Pool {
    pub fn new(largest: u64, spares: usize) -> Self {
        Self {
            state: Mutex::default(),
            largest: largest.min(BLOCK),
            spares: spares.max(SPARE),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether an image of `bytes` goes in a block.
    pub const fn takes(&self, bytes: u64) -> bool {
        bytes <= self.largest && self.largest != 0
    }

    /// A piece of `bytes` aligned to `align`, a power of two, of memory type `kind`. `None` when the
    /// pool can't serve it.
    pub fn alloc(
        &self,
        driver: &impl Driver,
        (kind, bytes, align): (u32, u64, u64),
        now: u64,
    ) -> Option<Piece> {
        if kind as usize >= vk::MAX_MEMORY_TYPES || bytes > BLOCK || align > BLOCK {
            return None;
        }
        if let Some(piece) = self.lock().piece(kind, bytes, align) {
            return Some(piece);
        }
        let fresh = driver.make(kind)?;
        let mut state = self.lock();
        let left = state.add(fresh, kind, now).err();
        // Another thread may have made room meanwhile: then the new block is a spare.
        let piece = state.piece(kind, bytes, align);
        drop(state);
        if let Some(memory) = left {
            driver.free(memory);
        }
        piece
    }

    /// Frees the piece `number`, and a block when enough others are empty.
    pub fn free(&self, driver: &impl Driver, number: u32, now: u64) {
        let gone = self.give_back(number, now);
        if let Some(memory) = gone {
            driver.free(memory);
        }
    }

    fn give_back(&self, number: u32, now: u64) -> Option<vk::DeviceMemory> {
        let offset = u64::from(number.checked_sub(1)?) * UNIT;
        let at = (offset / BLOCK) as usize;
        let mut state = self.lock();
        let kind = state.blocks.get(at)?.as_ref()?.kind;
        let bytes = state.heap(kind).free(offset);
        if bytes == 0 {
            return None;
        }
        state.pieces -= 1;
        let block = state.blocks[at].as_mut()?;
        block.used -= bytes;
        let emptied = block.used == 0;
        let growing = state.grew.is_some_and(|t| now.saturating_sub(t) < HOLD_US);
        let (mut empty, mut last) = (0, at);
        for (i, _) in state
            .blocks()
            .filter(|(_, b)| b.kind == kind && b.used == 0)
        {
            (empty, last) = (empty + 1, i);
        }
        let kept = if growing { self.spares } else { SPARE };
        if emptied && empty > kept {
            return state.remove(at);
        }
        // What the growing left behind.
        if !growing && empty > SPARE && now.saturating_sub(state.trimmed) >= TRIM_US {
            state.trimmed = now;
            return state.remove(last);
        }
        None
    }

    pub fn stats(&self) -> Stats {
        let state = self.lock();
        let (blocks, live) = state
            .blocks()
            .fold((0, 0), |(n, live), (_, b)| (n + 1, live + b.used));
        Stats {
            live,
            blocks,
            pieces: state.pieces,
        }
    }

    /// Frees every block. No image is left in one.
    pub fn close(&self, driver: &impl Driver) {
        let state = std::mem::take(&mut *self.lock());
        for block in state.blocks.into_iter().flatten() {
            driver.free(block.memory);
        }
    }
}
