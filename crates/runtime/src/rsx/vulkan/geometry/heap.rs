//! Which mesh is where in the geometry chunks:
//! generation-tagged handles, per-handle last-drawn frame and batch-epoch tracking,
//! least-recently-drawn eviction (never evicting entries drawn in the current frame or
//! still referenced by an in-flight GPU batch), and level-change reset/compaction.
//!
//! Built on [`BlockHeap`]: this owns the handle table, LRU set, and eviction policy; the
//! chunks' buffers and their bytes are [`super::Geometry`]'s.

use std::collections::BTreeSet;

use crate::rsx::block_heap::BlockHeap;

/// Low 17 bits carry the 1-based slot index (up to 131,071 simultaneous live blocks).
pub const SLOT_BITS: u32 = 17;
pub const SLOT_MASK: u32 = (1u32 << SLOT_BITS) - 1;
/// Upper 15 bits carry the per-slot generation so an evicted or reset handle never aliases
/// a later allocation that reuses the same slot.
pub const GEN_BITS: u32 = 32 - SLOT_BITS;
pub const GEN_MASK: u32 = (1u32 << GEN_BITS) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    Free,
    Live,
    PendingFree,
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    state: SlotState,
    generation: u16,
    off: u64,
    ioff: u64,
    ibytes: u32,
    block_bytes: u64,
    last_frame: u64,
    /// The frame it stands under in the eviction order: `last_frame`, or an earlier one.
    filed: u64,
    last_epoch: u64,
}

impl Default for Slot {
    fn default() -> Self {
        Self {
            state: SlotState::Free,
            generation: 0,
            off: 0,
            ioff: 0,
            ibytes: 0,
            block_bytes: 0,
            last_frame: 0,
            filed: 0,
            last_epoch: 0,
        }
    }
}

/// Where a mesh is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GeoBlock {
    pub off: u64,
    pub ioff: u64,
    pub ibytes: u32,
    pub slot: u32,
}

/// Outcome of an eviction pass ([`GeoHeap::evict_for`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GeoEvictResult {
    /// The requested allocation can now succeed.
    pub ready: bool,
    /// Cumulative evictions over the lifetime of the heap.
    pub total_evictions: u64,
    /// Largest power-of-two eviction count crossed during this pass (1, 2, 4, ...), or 0.
    pub log_milestone: u64,
}

/// Outcome of [`GeoHeap::begin_release`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReleaseAction {
    /// Handle was invalid, already released, or already evicted.
    Invalid,
    /// Block was not in flight and its space has already been freed (in the given chunk).
    FreedNow { slot: u32, chunk: u64 },
    /// Block is still in flight; caller must defer [`GeoHeap::finish_release`] until GPU done.
    Defer { slot: u32 },
}

/// Largest power of two `p` with `prev < p <= now`, or `0` if none was crossed.
#[must_use]
pub const fn crossed_power_of_two(prev: u64, now: u64) -> u64 {
    if now <= prev {
        return 0;
    }
    let msb = 1u64 << (63 - now.leading_zeros());
    if msb > prev { msb } else { 0 }
}

/// Persistent geometry heap: [`BlockHeap`] + generation-tagged handles + LRU eviction.
pub struct GeoHeap {
    heap: BlockHeap,
    chunk_bytes: u64,
    unit: u64,
    limit_bytes: u64,
    max_handles: u32,
    slots: Vec<Slot>,
    next_slot: u32,
    free_slots: Vec<u32>,
    /// Live entries by `(filed, slot)`. A draw only notes its frame; an eviction files what it
    /// meets under the frame it was last drawn in, so the first one it finds in its place is the
    /// oldest.
    lru: BTreeSet<(u64, u32)>,
    used_bytes: u64,
    live_count: u32,
    total_evictions: u64,
}

impl GeoHeap {
    /// Creates a heap with `chunk_bytes`-sized chunks, `unit`-byte granularity, at most
    /// `limit_bytes` in use, and slot indices `1..max_handles` (`max_handles <= SLOT_MASK + 1`).
    pub fn new(chunk_bytes: u64, unit: u64, limit_bytes: u64, max_handles: u32) -> Self {
        let cap = max_handles.clamp(2, SLOT_MASK + 1);
        Self {
            heap: BlockHeap::new(chunk_bytes, unit),
            chunk_bytes,
            unit,
            limit_bytes,
            max_handles: cap,
            slots: vec![Slot::default(); cap as usize],
            next_slot: 1,
            free_slots: Vec::new(),
            lru: BTreeSet::new(),
            used_bytes: 0,
            live_count: 0,
            total_evictions: 0,
        }
    }

    pub fn add_chunk(&mut self, index: u64) {
        self.heap.add_chunk(index);
    }

    pub fn is_chunk_empty(&self, index: u64) -> bool {
        self.heap.is_chunk_empty(index)
    }

    pub fn remove_chunk(&mut self, index: u64) -> bool {
        self.heap.remove_chunk(index)
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn live_count(&self) -> u32 {
        self.live_count
    }

    fn has_free_handle(&self) -> bool {
        !self.free_slots.is_empty() || self.next_slot < self.max_handles
    }

    /// Whether growing a new chunk could satisfy an allocation of `need` bytes (i.e. both
    /// a handle and the byte limit allow it, and the request fits in one chunk).
    pub fn can_grow_for(&self, need: u64) -> bool {
        if need == 0 || need > self.chunk_bytes {
            return false;
        }
        let bb = self.heap.block_bytes(need);
        self.has_free_handle() && self.used_bytes.saturating_add(bb) <= self.limit_bytes
    }

    fn encode_handle(slot: u32, generation: u16) -> u32 {
        (u32::from(generation) << SLOT_BITS) | (slot & SLOT_MASK)
    }

    fn decode_handle(&self, handle: u32) -> Option<(u32, u16)> {
        if handle == 0 {
            return None;
        }
        let slot = handle & SLOT_MASK;
        let generation = ((handle >> SLOT_BITS) & GEN_MASK) as u16;
        if slot == 0 || slot >= self.max_handles {
            return None;
        }
        Some((slot, generation))
    }

    /// Tries to allocate `need` bytes (aligned to `align`) without growing or evicting.
    /// The block starts with `last_frame = cur_frame` (pinned for the current frame) and
    /// `last_epoch = 0` (not yet referenced by a GPU draw).
    pub fn try_alloc(
        &mut self,
        need: u64,
        ioff_rel: u64,
        ibytes: u32,
        align: u64,
        cur_frame: u64,
    ) -> Option<(u32, GeoBlock)> {
        if need == 0 || need > self.chunk_bytes {
            return None;
        }
        let bb = self.heap.block_bytes(need);
        if !self.has_free_handle() || self.used_bytes.saturating_add(bb) > self.limit_bytes {
            return None;
        }
        let off = self.heap.alloc(need, align)?;
        let slot = if let Some(s) = self.free_slots.pop() {
            s
        } else {
            let s = self.next_slot;
            self.next_slot += 1;
            s
        };
        let entry = &mut self.slots[slot as usize];
        let generation = entry.generation;
        *entry = Slot {
            state: SlotState::Live,
            generation,
            off,
            ioff: off + ioff_rel,
            ibytes,
            block_bytes: bb,
            last_frame: cur_frame,
            filed: cur_frame,
            last_epoch: 0,
        };
        self.used_bytes += bb;
        self.live_count += 1;
        self.lru.insert((cur_frame, slot));
        let handle = Self::encode_handle(slot, generation);
        Some((
            handle,
            GeoBlock {
                off,
                ioff: off + ioff_rel,
                ibytes,
                slot,
            },
        ))
    }

    /// Validates `handle` without modifying LRU state.
    pub fn lookup(&self, handle: u32) -> Option<GeoBlock> {
        let (slot, generation) = self.decode_handle(handle)?;
        let entry = &self.slots[slot as usize];
        if entry.state != SlotState::Live || entry.generation != generation {
            return None;
        }
        Some(GeoBlock {
            off: entry.off,
            ioff: entry.ioff,
            ibytes: entry.ibytes,
            slot,
        })
    }

    /// Validates `handle`, marks it drawn in `cur_frame` and batch `epoch`, and returns its
    /// placement.
    pub fn touch(&mut self, handle: u32, cur_frame: u64, epoch: u64) -> Option<GeoBlock> {
        let (slot, generation) = self.decode_handle(handle)?;
        let entry = &mut self.slots[slot as usize];
        if entry.state != SlotState::Live || entry.generation != generation {
            return None;
        }
        entry.last_frame = cur_frame;
        if epoch > entry.last_epoch {
            entry.last_epoch = epoch;
        }
        Some(GeoBlock {
            off: entry.off,
            ioff: entry.ioff,
            ibytes: entry.ibytes,
            slot,
        })
    }

    fn free_slot_storage(&mut self, slot: u32) -> u64 {
        let entry = &mut self.slots[slot as usize];
        let off = entry.off;
        let freed = self.heap.free(off);
        self.used_bytes = self.used_bytes.saturating_sub(freed);
        entry.state = SlotState::Free;
        entry.generation = ((u32::from(entry.generation) + 1) & GEN_MASK) as u16;
        entry.off = 0;
        entry.ioff = 0;
        entry.ibytes = 0;
        entry.block_bytes = 0;
        entry.last_frame = 0;
        entry.last_epoch = 0;
        self.free_slots.push(slot);
        off / self.chunk_bytes
    }

    /// The live entry drawn longest ago, before `cur_frame` and in no batch still running.
    fn oldest(&mut self, cur_frame: u64, min_active_epoch: u64) -> Option<u32> {
        let mut from = (0, 0);
        loop {
            let &(filed, slot) = self.lru.range(from..).next()?;
            if filed >= cur_frame {
                return None;
            }
            from = (filed, slot + 1);
            let entry = &mut self.slots[slot as usize];
            if entry.last_frame != filed {
                entry.filed = entry.last_frame;
                self.lru.remove(&(filed, slot));
                self.lru.insert((entry.filed, slot));
            } else if entry.last_epoch < min_active_epoch {
                return Some(slot);
            }
        }
    }

    /// Evicts least-recently-drawn live entries with `last_frame < cur_frame` and
    /// `last_epoch < min_active_epoch` until an allocation of `need` bytes (aligned to `align`)
    /// can succeed, or no eligible victims remain.
    ///
    /// Calls `on_evict(slot, chunk)` for each evicted entry so the backend can clear its
    /// lock-free liveness table and optionally return empty chunks to the driver.
    pub fn evict_for(
        &mut self,
        need: u64,
        align: u64,
        cur_frame: u64,
        min_active_epoch: u64,
        mut on_evict: impl FnMut(u32, u64),
    ) -> GeoEvictResult {
        if need == 0 || need > self.chunk_bytes {
            return GeoEvictResult {
                total_evictions: self.total_evictions,
                ..GeoEvictResult::default()
            };
        }
        let bb = self.heap.block_bytes(need);
        if bb > self.limit_bytes {
            return GeoEvictResult {
                total_evictions: self.total_evictions,
                ..GeoEvictResult::default()
            };
        }
        let prev_total = self.total_evictions;

        loop {
            if self.has_free_handle()
                && self.used_bytes.saturating_add(bb) <= self.limit_bytes
                && self.heap.can_alloc(need, align)
            {
                return GeoEvictResult {
                    ready: true,
                    total_evictions: self.total_evictions,
                    log_milestone: crossed_power_of_two(prev_total, self.total_evictions),
                };
            }

            let Some(slot) = self.oldest(cur_frame, min_active_epoch) else {
                break;
            };
            self.lru.remove(&(self.slots[slot as usize].filed, slot));
            self.live_count -= 1;
            let chunk = self.free_slot_storage(slot);
            self.total_evictions += 1;
            on_evict(slot, chunk);
        }

        GeoEvictResult {
            ready: false,
            total_evictions: self.total_evictions,
            log_milestone: crossed_power_of_two(prev_total, self.total_evictions),
        }
    }

    /// Begins releasing `handle`. If the block is not referenced by any active batch
    /// (`last_epoch < min_active_epoch`), its storage is freed immediately; otherwise it is
    /// marked pending-free and its caller must invoke [`Self::finish_release`] once the batch
    /// completes.
    pub fn begin_release(&mut self, handle: u32, min_active_epoch: u64) -> ReleaseAction {
        let Some((slot, generation)) = self.decode_handle(handle) else {
            return ReleaseAction::Invalid;
        };
        let entry = &mut self.slots[slot as usize];
        if entry.state != SlotState::Live || entry.generation != generation {
            return ReleaseAction::Invalid;
        }
        let filed = entry.filed;
        let in_flight = entry.last_epoch >= min_active_epoch;
        self.lru.remove(&(filed, slot));
        self.live_count -= 1;
        if in_flight {
            entry.state = SlotState::PendingFree;
            ReleaseAction::Defer { slot }
        } else {
            let chunk = self.free_slot_storage(slot);
            ReleaseAction::FreedNow { slot, chunk }
        }
    }

    /// Completes a deferred release once its GPU batch has retired. Returns the chunk index
    /// freed from, or `None` if the handle was already invalidated (e.g. by a level reset).
    pub fn finish_release(&mut self, handle: u32) -> Option<u64> {
        let (slot, generation) = self.decode_handle(handle)?;
        let entry = &self.slots[slot as usize];
        if entry.state != SlotState::PendingFree || entry.generation != generation {
            return None;
        }
        Some(self.free_slot_storage(slot))
    }

    /// Resets the whole heap (for level loads / compaction): drops every live and pending-free
    /// block, bumps every previously-used slot's generation so no pre-reset handle can ever
    /// alias a post-reset allocation, and leaves chunk 0 backed (if `keep_chunk0`) as a single
    /// unfragmented free range.
    pub fn reset(&mut self, keep_chunk0: bool) {
        self.heap = BlockHeap::new(self.chunk_bytes, self.unit);
        if keep_chunk0 {
            self.heap.add_chunk(0);
        }
        for slot in 1..self.next_slot {
            let e = &mut self.slots[slot as usize];
            if e.state != SlotState::Free {
                e.generation = ((u32::from(e.generation) + 1) & GEN_MASK) as u16;
                e.state = SlotState::Free;
                e.off = 0;
                e.ioff = 0;
                e.ibytes = 0;
                e.block_bytes = 0;
                e.last_frame = 0;
                e.last_epoch = 0;
            }
        }
        self.free_slots.clear();
        for slot in (1..self.next_slot).rev() {
            self.free_slots.push(slot);
        }
        self.lru.clear();
        self.used_bytes = 0;
        self.live_count = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KB: u64 = 1024;
    const MB: u64 = 1 << 20;

    fn make_heap(chunk: u64, limit: u64, max_handles: u32, chunks: u64) -> GeoHeap {
        let mut h = GeoHeap::new(chunk, 256, limit, max_handles);
        for c in 0..chunks {
            h.add_chunk(c);
        }
        h
    }

    #[test]
    fn lru_eviction_order() {
        // 4 KB chunk holds four 1 KB blocks.
        let mut h = make_heap(4 * KB, 4 * KB, 16, 1);
        let (a, _) = h.try_alloc(KB, KB, 0, 256, 1).unwrap();
        let (b, _) = h.try_alloc(KB, KB, 0, 256, 2).unwrap();
        let (c, _) = h.try_alloc(KB, KB, 0, 256, 3).unwrap();
        let (d, _) = h.try_alloc(KB, KB, 0, 256, 4).unwrap();
        // Touch `a` on frame 5 so `b` (frame 2) is now the oldest.
        assert!(h.touch(a, 5, 1).is_some());
        assert!(h.try_alloc(KB, KB, 0, 256, 6).is_none());

        let mut evicted_slots = Vec::new();
        let res = h.evict_for(KB, 256, 6, 10, |slot, _| evicted_slots.push(slot));
        assert!(res.ready);
        assert_eq!(res.total_evictions, 1);
        assert_eq!(res.log_milestone, 1);
        assert_eq!(evicted_slots, vec![b & SLOT_MASK]);
        assert!(h.lookup(b).is_none());
        assert!(h.lookup(a).is_some());
        assert!(h.lookup(c).is_some());
        assert!(h.lookup(d).is_some());

        // Allocate a new 1 KB block on frame 6; next eviction on frame 6 must take `c` (frame 3).
        let (e, _) = h.try_alloc(KB, KB, 0, 256, 6).unwrap();
        evicted_slots.clear();
        let res2 = h.evict_for(KB, 256, 6, 10, |slot, _| evicted_slots.push(slot));
        assert!(res2.ready);
        assert_eq!(res2.log_milestone, 2);
        assert_eq!(evicted_slots, vec![c & SLOT_MASK]);
        assert!(h.lookup(c).is_none());
        assert!(h.lookup(e).is_some());
    }

    /// Against a plain search for the oldest, through draws, releases and evictions.
    #[test]
    fn the_oldest_goes_first_whatever_was_drawn_since() {
        let mut h = make_heap(64 * KB, 64 * KB, 128, 1);
        let mut live: Vec<(u32, u64)> = Vec::new();
        let mut seed = 7_u32;
        for frame in 1..400_u64 {
            for _ in 0..6 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let pick = (seed >> 8) as usize;
                if live.is_empty() || seed >> 30 == 0 {
                    let mut gone = Vec::new();
                    let ready = h
                        .evict_for(KB, 256, frame, 1, |slot, _| gone.push(slot))
                        .ready;
                    for slot in gone {
                        let at = live.iter().position(|e| e.0 & SLOT_MASK == slot).unwrap();
                        let (_, drawn) = live.swap_remove(at);
                        assert!(drawn < frame && live.iter().all(|e| e.1 >= drawn));
                    }
                    if ready {
                        let (mesh, _) = h.try_alloc(KB, KB, 0, 256, frame).unwrap();
                        live.push((mesh, frame));
                    }
                } else if seed >> 28 == 4 {
                    let (mesh, _) = live.swap_remove(pick % live.len());
                    assert!(matches!(
                        h.begin_release(mesh, 1),
                        ReleaseAction::FreedNow { .. }
                    ));
                } else {
                    let at = pick % live.len();
                    assert!(h.touch(live[at].0, frame, 0).is_some());
                    live[at].1 = frame;
                }
            }
        }
        assert!(h.total_evictions > 50);
        assert_eq!(h.live_count() as usize, h.lru.len());
    }

    #[test]
    fn current_frame_blocks_never_evicted() {
        let mut h = make_heap(4 * KB, 4 * KB, 16, 1);
        let (a, _) = h.try_alloc(2 * KB, 2 * KB, 0, 256, 10).unwrap();
        let (b, _) = h.try_alloc(2 * KB, 2 * KB, 0, 256, 10).unwrap();
        // Both blocks belong to frame 10; evicting during frame 10 must refuse.
        let res = h.evict_for(KB, 256, 10, 100, |_, _| {
            panic!("must not evict current frame")
        });
        assert!(!res.ready);
        assert_eq!(res.total_evictions, 0);
        assert!(h.lookup(a).is_some());
        assert!(h.lookup(b).is_some());

        // On frame 11, they become evictable.
        let res2 = h.evict_for(KB, 256, 11, 100, |_, _| {});
        assert!(res2.ready);
        assert_eq!(res2.total_evictions, 1);
    }

    #[test]
    fn inflight_blocks_skipped_until_epoch_advances() {
        let mut h = make_heap(4 * KB, 4 * KB, 16, 1);
        let (a, _) = h.try_alloc(2 * KB, 2 * KB, 0, 256, 1).unwrap();
        let (b, _) = h.try_alloc(2 * KB, 2 * KB, 0, 256, 1).unwrap();
        // Both drawn in batch epoch 5, which is still in flight (min_active_epoch == 5).
        assert!(h.touch(a, 1, 5).is_some());
        assert!(h.touch(b, 1, 5).is_some());

        let res = h.evict_for(2 * KB, 256, 2, 5, |_, _| panic!("must not evict in-flight"));
        assert!(!res.ready);
        assert_eq!(res.total_evictions, 0);

        // Once batch 5 finishes (min_active_epoch advances to 6), eviction succeeds.
        let res2 = h.evict_for(2 * KB, 256, 2, 6, |_, _| {});
        assert!(res2.ready);
        assert_eq!(res2.total_evictions, 1);
        assert!(h.try_alloc(2 * KB, 2 * KB, 0, 256, 2).is_some());
    }

    #[test]
    fn stale_handle_rejected_after_eviction_and_reuse() {
        let mut h = make_heap(2 * KB, 2 * KB, 4, 1);
        let (old, _) = h.try_alloc(2 * KB, 2 * KB, 0, 256, 1).unwrap();
        let old_slot = old & SLOT_MASK;

        let res = h.evict_for(2 * KB, 256, 2, 10, |_, _| {});
        assert!(res.ready);
        assert!(h.lookup(old).is_none());

        // Reusing the exact same slot produces a distinct handle with a bumped generation.
        let (fresh, _) = h.try_alloc(2 * KB, 2 * KB, 0, 256, 2).unwrap();
        assert_eq!(fresh & SLOT_MASK, old_slot);
        assert_ne!(fresh, old);
        assert!(h.lookup(old).is_none());
        assert!(h.touch(old, 2, 1).is_none());
        assert_eq!(h.begin_release(old, 10), ReleaseAction::Invalid);
        assert!(h.lookup(fresh).is_some());
    }

    #[test]
    fn handle_exhaustion_triggers_eviction() {
        // max_handles == 4 means 3 live slots (1, 2, 3), even though 1 MB is plenty of space.
        let mut h = make_heap(MB, MB, 4, 1);
        let (h1, _) = h.try_alloc(256, 256, 0, 256, 1).unwrap();
        let (h2, _) = h.try_alloc(256, 256, 0, 256, 2).unwrap();
        let (h3, _) = h.try_alloc(256, 256, 0, 256, 3).unwrap();
        assert_eq!(h.live_count(), 3);
        assert!(!h.can_grow_for(256));
        assert!(h.try_alloc(256, 256, 0, 256, 4).is_none());

        let res = h.evict_for(256, 256, 4, 10, |_, _| {});
        assert!(res.ready);
        assert_eq!(res.total_evictions, 1);
        assert!(h.lookup(h1).is_none());
        assert!(h.lookup(h2).is_some());
        assert!(h.lookup(h3).is_some());
        let (h4, _) = h.try_alloc(256, 256, 0, 256, 4).unwrap();
        assert_ne!(h4, h1);
        assert_eq!(h.live_count(), 3);
    }

    #[test]
    fn fragmentation_coalescing_on_eviction() {
        // Fill 4 KB with sixteen 256 B blocks across frames 1..=16, then ask for 2 KB.
        let mut h = make_heap(4 * KB, 4 * KB, 32, 1);
        for f in 1..=16u64 {
            h.try_alloc(256, 256, 0, 256, f).unwrap();
        }
        assert!(h.try_alloc(2 * KB, 2 * KB, 0, 256, 20).is_none());

        let res = h.evict_for(2 * KB, 256, 20, 10, |_, _| {});
        assert!(res.ready);
        assert_eq!(res.total_evictions, 8);
        assert_eq!(res.log_milestone, 8);
        let (_, blk) = h.try_alloc(2 * KB, 2 * KB, 0, 256, 20).unwrap();
        assert_eq!(blk.off, 0);
    }

    #[test]
    fn reset_clears_fragmentation_and_invalidates_handles() {
        let mut h = make_heap(4 * KB, 16 * KB, 32, 3);
        let mut handles = Vec::new();
        for i in 0..12u64 {
            let (id, _) = h.try_alloc(KB, KB, 0, 256, i + 1).unwrap();
            handles.push(id);
        }
        assert_eq!(h.used_bytes(), 12 * KB);
        assert_eq!(h.live_count(), 12);

        // Level load reset keeping only chunk 0.
        h.reset(true);
        assert_eq!(h.used_bytes(), 0);
        assert_eq!(h.live_count(), 0);
        assert!(h.is_chunk_empty(0));
        for &old in &handles {
            assert!(h.lookup(old).is_none());
        }
        // A full contiguous 4 KB allocation now fits in chunk 0, and its handle does not alias.
        let (big, blk) = h.try_alloc(4 * KB, 4 * KB, 0, 256, 100).unwrap();
        assert_eq!(blk.off, 0);
        assert!(!handles.contains(&big));
    }

    #[test]
    fn deferred_release_lifecycle() {
        let mut h = make_heap(4 * KB, 4 * KB, 16, 1);
        let (a, _) = h.try_alloc(2 * KB, 2 * KB, 0, 256, 1).unwrap();
        let (b, _) = h.try_alloc(2 * KB, 2 * KB, 0, 256, 1).unwrap();
        assert!(h.touch(a, 1, 7).is_some());
        assert!(h.touch(b, 1, 3).is_some());

        // `b` is not in flight (epoch 3 < 5): freed immediately.
        assert!(matches!(
            h.begin_release(b, 5),
            ReleaseAction::FreedNow { chunk: 0, .. }
        ));
        assert_eq!(h.used_bytes(), 2 * KB);

        // `a` is still in flight (epoch 7 >= 5): deferred until batch retires, but not drawable.
        assert!(matches!(h.begin_release(a, 5), ReleaseAction::Defer { .. }));
        assert!(h.lookup(a).is_none());
        assert_eq!(h.used_bytes(), 2 * KB);
        assert_eq!(h.finish_release(a), Some(0));
        assert_eq!(h.used_bytes(), 0);
        assert!(h.is_chunk_empty(0));
        // Duplicate finish is a no-op.
        assert_eq!(h.finish_release(a), None);
    }

    #[test]
    fn power_of_two_eviction_milestones() {
        assert_eq!(crossed_power_of_two(0, 0), 0);
        assert_eq!(crossed_power_of_two(0, 1), 1);
        assert_eq!(crossed_power_of_two(1, 2), 2);
        assert_eq!(crossed_power_of_two(2, 3), 0);
        assert_eq!(crossed_power_of_two(3, 4), 4);
        assert_eq!(crossed_power_of_two(5, 10), 8);
        assert_eq!(crossed_power_of_two(1, 5), 4);
        assert_eq!(crossed_power_of_two(7, 16), 16);
        assert_eq!(crossed_power_of_two(16, 31), 0);
        assert_eq!(crossed_power_of_two(16, 32), 32);
    }
}
