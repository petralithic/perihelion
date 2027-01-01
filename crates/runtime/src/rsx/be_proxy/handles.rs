//! Virtual handles: what the render thread hands the engine at once, and which real handle
//! each became on the worker.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{
    AtomicBool, AtomicU16, AtomicU32,
    Ordering::{Acquire, Relaxed, Release},
};

/// Virtual handles are below this.
pub const MAX_V: u32 = 1 << 20;
/// Views and snapshots cached at most.
pub const MAX_KEYS: usize = 65536;

/// Virtual to real, shared. The worker writes an entry when it replays the create, and reads
/// it for the commands after (its own writes). The render thread writes one only for a
/// pipeline, which it creates itself while the worker sleeps, and reads one only for a
/// readback, after a sync: the ring's positions order both, so relaxed is enough.
pub struct Table {
    v2r: Box<[AtomicU32]>,
    /// The create gave no real texture (out of video memory, say); cleared by its release.
    /// Read by the render thread at any time (`texture_failed`).
    failed: Box<[AtomicBool]>,
    /// The upload sequence the worker last replayed for each geometry handle: the render
    /// thread numbers each `geom_upload` of a handle, so `geom_failed` never answers from an
    /// earlier object's upload while a recycled handle's own is still queued.
    done: Box<[AtomicU16]>,
}

impl Table {
    pub fn new() -> Self {
        // SAFETY: all-zero bytes are valid atomics (0 = no handle, not failed).
        unsafe {
            Self {
                v2r: Box::new_zeroed_slice(MAX_V as usize).assume_init(),
                failed: Box::new_zeroed_slice(MAX_V as usize).assume_init(),
                done: Box::new_zeroed_slice(MAX_V as usize).assume_init(),
            }
        }
    }

    /// The real handle of `v`; 0 for none.
    #[inline]
    pub fn tr(&self, v: u32) -> u32 {
        self.v2r.get(v as usize).map_or(0, |e| e.load(Relaxed))
    }

    pub fn set(&self, v: u32, real: u32) {
        if let Some(e) = self.v2r.get(v as usize) {
            e.store(real, Relaxed);
        }
    }

    /// Read with acquire: a true here comes after the worker's matching [`Self::set_done`].
    pub fn failed(&self, v: u32) -> bool {
        v != 0 && self.failed.get(v as usize).is_some_and(|e| e.load(Acquire))
    }

    /// The worker replayed upload `seq` of `v` (after setting its real handle and failure).
    pub fn set_done(&self, v: u32, seq: u16) {
        if let Some(e) = self.done.get(v as usize) {
            e.store(seq, Release);
        }
    }

    /// The upload sequence last replayed for `v`; acquire, so the handle and failure flag
    /// written before it are visible.
    pub fn done(&self, v: u32) -> u16 {
        self.done.get(v as usize).map_or(0, |e| e.load(Acquire))
    }

    pub fn set_failed(&self, v: u32, on: bool) {
        if let Some(e) = self.failed.get(v as usize) {
            e.store(on, Release);
        }
    }
}

/// The render thread's handle allocator: freed numbers come back last in, first out.
pub struct VirtualHandles {
    next: u32,
    /// One past the last it may give.
    end: u32,
    free: Vec<u32>,
    /// Bumped at every free: the bind filters forget what they sent, since a freed number may
    /// come back naming another object.
    pub generation: u32,
}

impl Default for VirtualHandles {
    fn default() -> Self {
        Self::between(1, MAX_V)
    }
}

impl VirtualHandles {
    /// The handles `from..end`, for a thread that shares [`Table`] with another.
    pub const fn between(from: u32, end: u32) -> Self {
        assert!(from != 0 && end <= MAX_V);
        Self {
            next: from,
            end,
            free: Vec::new(),
            generation: 1,
        }
    }

    /// A handle, or `None` when all are taken.
    pub fn alloc(&mut self) -> Option<u32> {
        if let Some(v) = self.free.pop() {
            return Some(v);
        }
        if self.next >= self.end {
            Self::exhausted();
            return None;
        }
        self.next += 1;
        Some(self.next - 1)
    }

    #[cold]
    fn exhausted() {
        eprintln!("[be-proxy] out of virtual handles");
    }

    pub fn free(&mut self, v: u32) {
        if v != 0 && v < MAX_V {
            self.free.push(v);
        }
        self.generation = self.generation.wrapping_add(1).max(1);
    }
}

/// FxHash: one multiply a word.
#[derive(Default)]
pub struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

/// What a cached handle names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Kind {
    /// A colour target's view, by (remap, format).
    View = 1,
    /// A depth snapshot, by (w, h).
    DepthSnap = 2,
    /// A sized depth snapshot, by (texture w, h).
    DepthSnapSized = 3,
    /// A colour snapshot, by (w, h).
    ColorSnap = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    kind: Kind,
    owner: u32,
    a: u32,
    b: u32,
}

/// Views and snapshots, which the real backend reuses per (target, size), by key, so the
/// same virtual handle keeps naming them; dropped with their owner.
#[derive(Default)]
pub struct KeyCache {
    map: FxMap<Key, u32>,
    by_owner: FxMap<u32, Vec<Key>>,
}

impl KeyCache {
    /// The handle for the key, and whether it is new; `None` when full or out of handles.
    pub fn get(
        &mut self,
        h: &mut VirtualHandles,
        kind: Kind,
        owner: u32,
        a: u32,
        b: u32,
    ) -> Option<(u32, bool)> {
        let key = Key { kind, owner, a, b };
        if let Some(&v) = self.map.get(&key) {
            return Some((v, false));
        }
        self.insert(h, key)
    }

    #[cold]
    fn insert(&mut self, h: &mut VirtualHandles, key: Key) -> Option<(u32, bool)> {
        if self.map.len() >= MAX_KEYS {
            return None;
        }
        let v = h.alloc()?;
        self.map.insert(key, v);
        self.by_owner.entry(key.owner).or_default().push(key);
        Some((v, true))
    }

    /// `owner` was released: its views and snapshots went with it.
    pub fn drop_owner(&mut self, h: &mut VirtualHandles, owner: u32) {
        for key in self.by_owner.remove(&owner).unwrap_or_default() {
            if let Some(v) = self.map.remove(&key) {
                h.free(v);
            }
        }
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.map.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_reuse_last_freed_first_and_bump_generation() {
        let mut h = VirtualHandles::default();
        let (a, b, c) = (h.alloc().unwrap(), h.alloc().unwrap(), h.alloc().unwrap());
        assert_eq!((a, b, c), (1, 2, 3));
        let g = h.generation;
        h.free(b);
        h.free(a);
        assert_eq!(h.generation, g + 2);
        assert_eq!(h.alloc(), Some(1));
        assert_eq!(h.alloc(), Some(2));
        assert_eq!(h.alloc(), Some(4));
    }

    #[test]
    fn handles_run_out() {
        let mut h = VirtualHandles {
            next: MAX_V - 1,
            ..VirtualHandles::default()
        };
        assert_eq!(h.alloc(), Some(MAX_V - 1));
        assert_eq!(h.alloc(), None);
    }

    #[test]
    fn table_maps_and_flags() {
        let t = Table::new();
        t.set(5, 77);
        assert_eq!(t.tr(5), 77);
        assert_eq!(t.tr(0), 0);
        assert_eq!(t.tr(MAX_V), 0);
        t.set_failed(5, true);
        assert!(t.failed(5) && !t.failed(0) && !t.failed(MAX_V));
    }

    #[test]
    fn keys_cache_and_drop_with_owner() {
        let mut h = VirtualHandles::default();
        let mut k = KeyCache::default();
        let (v1, fresh) = k.get(&mut h, Kind::View, 10, 1, 2).unwrap();
        assert!(fresh);
        assert_eq!(k.get(&mut h, Kind::View, 10, 1, 2), Some((v1, false)));
        let (v2, _) = k.get(&mut h, Kind::ColorSnap, 10, 1, 2).unwrap();
        let (v3, _) = k.get(&mut h, Kind::View, 11, 1, 2).unwrap();
        assert!(v1 != v2 && v2 != v3);
        k.drop_owner(&mut h, 10);
        assert_eq!(k.len(), 1);
        let (v4, fresh) = k.get(&mut h, Kind::View, 10, 1, 2).unwrap();
        assert!(fresh && (v4 == v1 || v4 == v2), "a freed handle comes back");
    }
}
