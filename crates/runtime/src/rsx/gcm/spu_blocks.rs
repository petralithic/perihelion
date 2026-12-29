//! Command buffers built on an SPU.
//!
//! Some titles (The Orange Box) write their commands on an SPU, which stores them in mapped main
//! memory by DMA; libgcm is never told where. The transfers are the only evidence, so the last
//! few into IO space are kept, and a resync starts at the one that ends at `put`.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::AcqRel, Ordering::Acquire};
use std::sync::atomic::{Ordering::Relaxed, Ordering::Release};

const COUNT: usize = 16;
/// The largest transfer (or DMA list) taken for commands.
const LARGEST: u32 = 0x4_0000;
/// How far below `put` a block may end: libgcm appends a reference and the like.
const TAIL: u32 = 0x40;

/// Several SPUs store here at once and the walker reads. A block is one word, so no reader sees
/// the start of one and the end of another.
pub struct SpuBlocks {
    /// Start and end as IO offsets: `{ u32 start, end; }` in memory, as a capture records it.
    pub block: [AtomicU64; COUNT],
    /// The one to replace next, modulo [`COUNT`].
    pub next: AtomicU32,
}

const fn pack(start: u32, end: u32) -> u64 {
    start as u64 | (end as u64) << 32
}

#[allow(clippy::cast_possible_truncation, reason = "the two halves")]
const fn unpack(b: u64) -> (u32, u32) {
    (b as u32, (b >> 32) as u32)
}

impl SpuBlocks {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            block: [const { AtomicU64::new(0) }; COUNT],
            next: AtomicU32::new(0),
        }
    }

    pub fn reset(&self) {
        for b in &self.block {
            b.store(0, Relaxed);
        }
        self.next.store(0, Relaxed);
    }

    /// Whether a transfer of `size` bytes can be one.
    #[must_use]
    pub const fn takes(size: u32) -> bool {
        size != 0 && size <= LARGEST
    }

    /// An SPU has written `size` bytes at IO offset `io`. A transfer that goes on where the last
    /// block ends is part of it.
    pub fn note(&self, io: u32, size: u32) {
        let next = self.next.load(Relaxed) as usize;
        let last = &self.block[(next + COUNT - 1) % COUNT];
        let had = last.load(Relaxed);
        let (start, end) = unpack(had);
        let to = io.wrapping_add(size);
        if end == io
            && last
                .compare_exchange(had, pack(start, to), AcqRel, Relaxed)
                .is_ok()
        {
            return;
        }
        let at = self.next.fetch_add(1, Relaxed) as usize % COUNT;
        self.block[at].store(pack(io, to), Release);
    }

    /// Where the block the RSX is being sent to starts: the one that ends last, at `put` or just
    /// below it, and of several the newest. An SPU alternates between buffers, so one further
    /// back is an older frame's.
    #[must_use]
    pub fn ending_at(&self, put: u32) -> Option<u32> {
        let next = self.next.load(Relaxed) as usize;
        (0..COUNT)
            .map(|k| unpack(self.block[(next + k) % COUNT].load(Acquire)))
            .filter(|&(s, e)| e != 0 && s < put && e <= put && put - e <= TAIL)
            .max_by_key(|&(_, e)| e)
            .map(|(s, _)| s)
    }
}

impl Default for SpuBlocks {
    fn default() -> Self {
        Self::new()
    }
}
