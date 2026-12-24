//! Offsets for the Vulkan backend's suballocated memory (`rsx_vulkan_backend.c`): the
//! persistent geometry heap (`vk_geo_*`) and the image memory pool (`vk_pool_*`).
//!
//! Both carve blocks out of chunks of one size each (a buffer or a `VkDeviceMemory` per
//! chunk), added as the data grows; a block lives in one chunk. This hands out the blocks:
//! best fit among the free ranges, in whole units, at the alignment asked for, a freed
//! block merging with the free ranges beside it in its chunk.
//!
//! It replaced two buddy allocators, which rounded every block up to a power of two. In a
//! replay of A Crack in Time at 2x: 78 MB of geometry took 116 MB of blocks and three 64 MB
//! chunks, and 93 MB of images (mipmapped textures are a third over a power of two) took
//! 138 MB of pieces and three 64 MB blocks.

use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The free ranges of a space of `chunk`-sized chunks, by offset and by size, and the
/// blocks in use.
#[derive(Default)]
pub struct BlockHeap {
    chunk: u64,
    unit: u64,
    by_off: BTreeMap<u64, u64>,
    by_size: BTreeSet<(u64, u64)>,
    used: HashMap<u64, u64>,
}

/// Free ranges tried for an aligned block before taking one sure to fit.
const ALIGN_TRIES: usize = 16;

impl BlockHeap {
    /// A space with no chunks yet; `chunk` is a multiple of `unit`, a power of two.
    pub fn new(chunk: u64, unit: u64) -> Self {
        debug_assert!(unit.is_power_of_two() && chunk.is_multiple_of(unit));
        Self {
            chunk,
            unit,
            ..Self::default()
        }
    }

    fn insert(&mut self, off: u64, len: u64) {
        self.by_off.insert(off, len);
        self.by_size.insert((len, off));
    }

    fn remove(&mut self, off: u64, len: u64) {
        self.by_off.remove(&off);
        self.by_size.remove(&(len, off));
    }

    /// Chunk `index` is backed now: all of it is free.
    pub fn add_chunk(&mut self, index: u64) {
        self.insert(index * self.chunk, self.chunk);
    }

    /// Chunk `index` has no live blocks in it.
    pub fn is_chunk_empty(&self, index: u64) -> bool {
        self.by_off.get(&(index * self.chunk)) == Some(&self.chunk)
    }

    /// Chunk `index`, if nothing in it is in use, is no longer backed: true; else false and
    /// nothing changes.
    pub fn remove_chunk(&mut self, index: u64) -> bool {
        let empty = self.is_chunk_empty(index);
        if empty {
            self.remove(index * self.chunk, self.chunk);
        }
        empty
    }

    /// The bytes a block of `bytes` takes.
    pub fn block_bytes(&self, bytes: u64) -> u64 {
        bytes.max(1).next_multiple_of(self.unit)
    }

    fn find_fit(&self, bytes: u64, align: u64) -> Option<(u64, u64, u64, u64)> {
        if bytes > self.chunk || align > self.chunk {
            return None;
        }
        let (need, align) = (self.block_bytes(bytes), align.max(self.unit));
        let fits = |&&(len, off): &&(u64, u64)| off.next_multiple_of(align) + need <= off + len;
        let sizes = |from| self.by_size.range((from, 0)..);
        let first = sizes(need).take(ALIGN_TRIES).find(fits);
        // Past those, any range this long holds it at any alignment.
        let &(len, off) = first.or_else(|| sizes(need + align - self.unit).find(fits))?;
        Some((len, off, need, align))
    }

    /// Whether [`Self::alloc`] would succeed right now for `bytes` aligned to `align`.
    pub fn can_alloc(&self, bytes: u64, align: u64) -> bool {
        self.find_fit(bytes, align).is_some()
    }

    /// The offset of a free block of `bytes` aligned to `align` (a power of two; units are
    /// always aligned): the smallest free range that holds it and the lowest such. `None`
    /// when no range does, or none found: past the first [`ALIGN_TRIES`] ranges long enough,
    /// an aligned block only looks at ranges that hold it at any offset, so it may miss a
    /// shorter one that fits where it lies and the caller adds a chunk instead.
    pub fn alloc(&mut self, bytes: u64, align: u64) -> Option<u64> {
        let (len, off, need, align) = self.find_fit(bytes, align)?;
        self.remove(off, len);
        let at = off.next_multiple_of(align);
        if at > off {
            self.insert(off, at - off);
        }
        if off + len > at + need {
            self.insert(at + need, off + len - at - need);
        }
        self.used.insert(at, need);
        Some(at)
    }

    /// Frees the block at `off`; its size, or 0 when no block starts there.
    pub fn free(&mut self, off: u64) -> u64 {
        let Some(need) = self.used.remove(&off) else {
            return 0;
        };
        let (mut start, mut len, chunk) = (off, need, off / self.chunk);
        let next = self.by_off.range(off + need..).next();
        if let Some((&o, &l)) = next.filter(|&(&o, _)| o == off + need && o / self.chunk == chunk) {
            self.remove(o, l);
            len += l;
        }
        let prev = self.by_off.range(..off).next_back();
        if let Some((&o, &l)) = prev.filter(|&(&o, &l)| o + l == off && o / self.chunk == chunk) {
            self.remove(o, l);
            (start, len) = (o, len + l);
        }
        self.insert(start, len);
        need
    }

    /// Free bytes, and the largest free range.
    pub fn free_bytes(&self) -> (u64, u64) {
        let largest = self.by_size.last().map_or(0, |&(len, _)| len);
        (self.by_off.values().sum(), largest)
    }
}

/// `f` on `heap`, or `none` when it is null.
///
/// # Safety
/// `heap` is null or comes from [`rsx_block_heap_new`] and is not dropped.
unsafe fn with<R>(heap: *mut BlockHeap, none: R, f: impl FnOnce(&mut BlockHeap) -> R) -> R {
    // SAFETY: the caller's contract.
    unsafe { heap.as_mut() }.map_or(none, f)
}

/// A heap of `chunk_bytes` chunks in units of `unit` bytes (a power of two dividing
/// `chunk_bytes`), none backed yet.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_block_heap_new(chunk_bytes: u64, unit: u64) -> *mut BlockHeap {
    if chunk_bytes == 0 || !unit.is_power_of_two() || !chunk_bytes.is_multiple_of(unit) {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(BlockHeap::new(chunk_bytes, unit)))
}

/// Frees `heap` (null: nothing).
///
/// # Safety
/// `heap` comes from [`rsx_block_heap_new`] and is not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_block_heap_drop(heap: *mut BlockHeap) {
    if !heap.is_null() {
        // SAFETY: the caller's contract: made by Box::into_raw, dropped once.
        drop(unsafe { Box::from_raw(heap) });
    }
}

/// Chunk `index` of `heap` is backed now.
///
/// # Safety
/// `heap` comes from [`rsx_block_heap_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_block_heap_add_chunk(heap: *mut BlockHeap, index: u64) {
    unsafe { with(heap, (), |h| h.add_chunk(index)) }
}

/// Chunk `index` of `heap`, if nothing in it is in use, is taken out: 1, else 0.
///
/// # Safety
/// `heap` comes from [`rsx_block_heap_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_block_heap_remove_chunk(heap: *mut BlockHeap, index: u64) -> i32 {
    unsafe { with(heap, 0, |h| h.remove_chunk(index).into()) }
}

/// The offset of a block of `bytes` aligned to `align` (a power of two, or 0), or -1 when
/// no free range holds it.
///
/// # Safety
/// `heap` comes from [`rsx_block_heap_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_block_heap_alloc(heap: *mut BlockHeap, bytes: u64, align: u64) -> i64 {
    if align != 0 && !align.is_power_of_two() {
        return -1;
    }
    unsafe { with(heap, None, |h| h.alloc(bytes, align)) }.map_or(-1, |o| o as i64)
}

/// Frees the block at `off`; returns the bytes it took, 0 if no block starts there.
///
/// # Safety
/// `heap` comes from [`rsx_block_heap_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_block_heap_free(heap: *mut BlockHeap, off: u64) -> u64 {
    unsafe { with(heap, 0, |h| h.free(off)) }
}

/// The bytes a block of `bytes` takes in `heap`.
///
/// # Safety
/// `heap` comes from [`rsx_block_heap_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_block_heap_block_bytes(heap: *const BlockHeap, bytes: u64) -> u64 {
    unsafe { with(heap.cast_mut(), 0, |h| h.block_bytes(bytes)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    /// A heap with `chunks` chunks backed.
    fn heap(chunk: u64, unit: u64, chunks: u64) -> BlockHeap {
        let mut h = BlockHeap::new(chunk, unit);
        (0..chunks).for_each(|i| h.add_chunk(i));
        h
    }

    #[test]
    fn best_fit_and_merge() {
        let mut h = heap(16 * MB, 256, 0);
        assert_eq!(h.alloc(1, 1), None);
        h.add_chunk(0);
        let [a, b, c] = [1000, 300, 5000].map(|n| h.alloc(n, 1).unwrap());
        assert_eq!((a, b, c, h.free(b)), (0, 1024, 1536, 512));
        // The 512-byte hole is the best fit for a small block.
        assert_eq!(h.alloc(200, 1), Some(1024));
        assert_eq!([1024, 1024, a, c].map(|o| h.free(o)), [256, 0, 1024, 5120]);
        assert_eq!(h.free_bytes(), (16 * MB, 16 * MB));
    }

    #[test]
    fn blocks_stay_in_their_chunk() {
        let mut h = heap(MB, 256, 2);
        let [a, b] = [MB, MB].map(|n| h.alloc(n, 1).unwrap());
        assert_eq!(h.alloc(1, 1), None);
        assert_eq!([a, b].map(|o| h.free(o)), [MB, MB]);
        // Two free chunks side by side do not merge into one range.
        assert_eq!((h.free_bytes(), h.alloc(MB + 1, 1)), ((2 * MB, MB), None));
        assert!(h.remove_chunk(1));
        assert_eq!(h.free_bytes(), (MB, MB));
    }

    #[test]
    fn aligned_blocks() {
        let mut h = heap(MB, 4096, 2);
        assert_eq!(h.alloc(4096, 1), Some(0));
        // 64 KB aligned: the head of the range before it stays free.
        assert_eq!(h.alloc(10_000, 65_536), Some(65_536));
        assert!(!h.remove_chunk(0));
        assert_eq!(h.alloc(4096, 1), Some(4096));
        assert_eq!([0, 4096, 65_536].map(|o| h.free(o)), [4096, 4096, 12_288]);
        assert!(h.remove_chunk(0));
        h.add_chunk(0);
        // Bigger than any range at that alignment but one: the second chunk.
        h.alloc(MB / 2, 1).unwrap();
        assert_eq!(h.alloc(MB / 2 + 4096, MB), Some(MB));
    }

    #[test]
    fn random_churn_keeps_ranges_consistent() {
        let mut h = heap(4 * MB, 256, 4);
        let mut live: Vec<(u64, u64)> = Vec::new();
        let mut x: u64 = 0x2545_f491_4f6c_dd1d;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            if live.len() > 200 || (x & 3 == 0 && !live.is_empty()) {
                let (o, n) = live.swap_remove((x >> 8) as usize % live.len());
                assert_eq!(h.free(o), h.block_bytes(n));
                continue;
            }
            let (n, align) = (1 + (x >> 20) % 65_536, 256u64 << ((x >> 40) % 6));
            if let Some(o) = h.alloc(n, align) {
                assert_eq!(o % align, 0);
                assert_eq!(o / (4 * MB), (o + h.block_bytes(n) - 1) / (4 * MB));
                live.push((o, n));
            }
        }
        let used: u64 = live.iter().map(|&(_, n)| h.block_bytes(n)).sum();
        assert_eq!(h.free_bytes().0 + used, 16 * MB);
        live.iter().for_each(|&(o, _)| _ = h.free(o));
        assert_eq!(h.free_bytes(), (16 * MB, 4 * MB));
    }
}
