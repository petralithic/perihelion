//! Meshes that stay on the GPU between draws (`rsx_draw_backend.geom_*`): their vertices, and the
//! indices after them, in host-coherent chunks made as they are needed. A mesh never crosses a
//! chunk's end, so it is in one buffer; one larger than a chunk is refused, and its draws copy it.
//!
//! [`heap`] places them and picks what goes when there is no more room: the ones drawn longest ago,
//! never one of this frame or one a batch still reads.
//!
//! All but [`is_live`] runs on the backend's thread.

pub mod ffi;
mod heap;

#[cfg(test)]
pub(super) mod tests;

use super::batches::{self, Garbage};
use super::memory::{self, Buffer};
use ash::vk;
use heap::{GeoBlock, GeoHeap, ReleaseAction, SLOT_MASK};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

/// A chunk's bytes, and their base-2 logarithm.
const CHUNK: u64 = 1 << CHUNK_BITS;
const CHUNK_BITS: u32 = 24;
/// The most bytes in use, and handles.
const MOST: u64 = if cfg!(target_os = "android") {
    1 << 30
} else {
    2 << 30
};
const HANDLES: usize = if cfg!(target_os = "android") {
    1 << 16
} else {
    1 << 17
};
const CHUNKS: usize = (MOST >> CHUNK_BITS) as usize;
const ALIGN: u64 = 256;

/// By slot, the handle of the mesh there, 0 for none. The thread that reads the game's commands
/// looks here while the backend's draws.
static LIVE: [AtomicU32; HANDLES] = [const { AtomicU32::new(0) }; HANDLES];

/// A new frame: older meshes may give way.
pub fn next_frame() {
    FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub fn is_live(handle: u32) -> bool {
    let slot = (handle & SLOT_MASK) as usize;
    slot != 0
        && LIVE
            .get(slot)
            .is_some_and(|h| h.load(Ordering::Acquire) == handle)
}

fn set_live(slot: u32, handle: u32) {
    if let Some(h) = LIVE.get(slot as usize) {
        h.store(handle, Ordering::Release);
    }
}

/// The driver and the batches.
pub(super) trait Host {
    /// So many bytes for vertices and indices, mapped and coherent.
    fn chunk(&self, bytes: u64) -> Option<Buffer>;
    /// No batch uses it.
    fn free(&self, chunk: Buffer);
    /// The number of the oldest batch the GPU isn't done with.
    fn oldest(&self) -> u64;
    /// Waits for the batches submitted, whose released meshes come back through [`freed`].
    fn reclaim(&self);
    /// Gives the driver what it can spare back.
    fn spare(&self);
}

pub(super) struct Gpu;

impl Host for Gpu {
    fn chunk(&self, bytes: u64) -> Option<Buffer> {
        let usage = vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER;
        let m = memory::memory()?;
        let made = m.buffer(bytes, usage, true).ok()?;
        if made.coherent == 0 {
            m.free_buffer(made);
            return None;
        }
        Some(made)
    }

    fn free(&self, chunk: Buffer) {
        if let Some(m) = memory::memory() {
            m.free_buffer(chunk);
        }
    }

    fn oldest(&self) -> u64 {
        batches::oldest()
    }

    fn reclaim(&self) {
        batches::reclaim();
    }

    fn spare(&self) {
        if let Some(m) = memory::memory() {
            m.empty_parked();
        }
    }
}

/// A mesh to place.
#[derive(Clone, Copy)]
struct Ask {
    bytes: u64,
    /// Where its indices start, and their bytes.
    indices: u64,
    index_bytes: u32,
    frame: u64,
}

/// Why there is no chunk more.
#[derive(Debug, PartialEq, Eq)]
enum Full {
    /// The driver has no memory for one.
    Driver,
    Limit,
}

struct Geometry {
    heap: GeoHeap,
    chunks: Vec<Option<Buffer>>,
    /// The most chunks: the limit's, or as many as there were when the driver had no more.
    most: usize,
    limit: usize,
}

// SAFETY: a chunk's address is written through on the backend's thread alone.
unsafe impl Send for Geometry {}

impl Geometry {
    /// `limit` is on the bytes in use, not the chunks: one under a chunk's size still holds.
    fn new(limit: u64) -> Self {
        let chunks = limit.div_ceil(CHUNK) as usize;
        Self {
            heap: GeoHeap::new(CHUNK, ALIGN, limit, HANDLES as u32),
            chunks: vec![None; chunks],
            most: chunks,
            limit: chunks,
        }
    }

    fn backed(&self) -> usize {
        self.chunks.iter().flatten().count()
    }

    fn mb(&self) -> u64 {
        self.heap.used_bytes() >> 20
    }

    /// The chunk an offset is in, and where.
    fn at(&self, offset: u64) -> Option<(&Buffer, u64)> {
        let chunk = self.chunks.get((offset / CHUNK) as usize)?.as_ref()?;
        Some((chunk, offset % CHUNK))
    }

    fn fit(&mut self, a: Ask) -> Option<(u32, GeoBlock)> {
        self.heap
            .try_alloc(a.bytes, a.indices, a.index_bytes, ALIGN, a.frame)
    }

    /// Backs another chunk.
    fn grow(&mut self, host: &dyn Host) -> Result<(), Full> {
        let free = self.chunks.iter().position(Option::is_none);
        let free = free
            .filter(|_| self.backed() < self.most)
            .ok_or(Full::Limit)?;
        self.chunks[free] = Some(host.chunk(CHUNK).ok_or(Full::Driver)?);
        self.heap.add_chunk(free as u64);
        Ok(())
    }

    /// In a new chunk, when the limits allow one.
    fn fit_in_new(&mut self, host: &dyn Host, a: Ask) -> Result<(u32, GeoBlock), Full> {
        if !self.heap.can_grow_for(a.bytes) {
            return Err(Full::Limit);
        }
        self.grow(host)?;
        let (chunks, used) = (self.backed() as u64, self.mb());
        eprintln!(
            "[RSX vulkan] engine: geometry heap now {} MB ({used} MB in use)",
            chunks * (CHUNK >> 20)
        );
        self.fit(a).ok_or(Full::Limit)
    }

    /// In the place of meshes drawn longest ago.
    fn fit_for_old(&mut self, host: &dyn Host, a: Ask, oldest: u64) -> Option<(u32, GeoBlock)> {
        let mut emptied = 0_u128;
        let r = self
            .heap
            .evict_for(a.bytes, ALIGN, a.frame, oldest, |slot, chunk| {
                set_live(slot, 0);
                emptied |= 1 << chunk;
            });
        if r.log_milestone != 0 {
            eprintln!(
                "[RSX vulkan] engine: geometry heap evicted {} blocks so far ({} MB in use, {} \
                 chunks of {} MB)",
                r.total_evictions,
                self.mb(),
                self.backed(),
                CHUNK >> 20
            );
        }
        let made = r.ready.then(|| self.fit(a)).flatten();
        for chunk in (0..CHUNKS as u64).filter(|c| emptied >> c & 1 != 0) {
            self.trim(host, chunk);
        }
        made
    }

    /// Gives an empty chunk back when there is another: one is kept for what comes next.
    fn trim(&mut self, host: &dyn Host, chunk: u64) {
        let is_empty = |i: usize| self.chunks[i].is_some() && self.heap.is_chunk_empty(i as u64);
        let at = chunk as usize;
        if is_empty(at)
            && (0..self.chunks.len()).any(|i| i != at && is_empty(i))
            && self.heap.remove_chunk(chunk)
            && let Some(b) = self.chunks[at].take()
        {
            host.free(b);
        }
    }

    /// Forgets every mesh, and keeps one chunk. The GPU uses none.
    fn reset(&mut self, host: &dyn Host) {
        let (used, before) = (self.mb(), self.backed());
        for h in &LIVE {
            h.store(0, Ordering::Release);
        }
        let kept = self.chunks.iter_mut().find_map(Option::take);
        for b in self.chunks.iter_mut().filter_map(Option::take) {
            host.free(b);
        }
        self.heap.reset(kept.is_some());
        self.chunks[0] = kept;
        self.most = self.limit;
        eprintln!(
            "[RSX vulkan] engine: geometry heap reset and compacted ({used} MB across {before} \
             chunks -> {} chunk)",
            self.backed()
        );
    }

    /// Puts a mesh where it was placed. `indices` may be empty.
    fn write(&self, block: &GeoBlock, vertices: &[u8], indices: &[u8]) {
        for (offset, bytes) in [(block.off, vertices), (block.ioff, indices)] {
            if let Some((chunk, at)) = self.at(offset).filter(|_| !bytes.is_empty()) {
                assert!(at + bytes.len() as u64 <= CHUNK, "a mesh past its chunk");
                // SAFETY: in the chunk's mapping, in room no draw reads yet.
                unsafe {
                    let to = chunk.at.cast::<u8>().add(at as usize);
                    to.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
                }
            }
        }
    }
}

enum State {
    /// Before the first mesh.
    New,
    On(Box<Geometry>),
    /// There was no memory for the first chunk.
    Off,
}

static STATE: Mutex<State> = Mutex::new(State::New);
/// The frame being drawn.
static FRAME: AtomicU64 = AtomicU64::new(1);
/// Refused for want of room.
static REFUSED: AtomicU64 = AtomicU64::new(0);

/// `f` must not wait for the batches: what they free comes back here.
fn with<R>(f: impl FnOnce(&mut Geometry) -> R) -> Option<R> {
    match &mut *STATE.lock().unwrap_or_else(PoisonError::into_inner) {
        State::On(g) => Some(f(g)),
        State::New | State::Off => None,
    }
}

/// `RSX_VK_GEO_MB`: at most so many MB in use, to test the heap running full.
fn limit() -> u64 {
    let set = std::env::var("RSX_VK_GEO_MB").ok();
    let mb = set.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
    mb.checked_mul(1 << 20)
        .filter(|b| (1..=MOST).contains(b))
        .unwrap_or(MOST)
}

fn start(host: &dyn Host, limit: impl FnOnce() -> u64) {
    let mut s = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    if !matches!(*s, State::New) {
        return;
    }
    let mut g = Geometry::new(limit());
    *s = if g.grow(host).is_ok() {
        State::On(Box::new(g))
    } else {
        eprintln!("[RSX vulkan] engine: no geometry heap; cached geometry is copied per draw");
        State::Off
    };
}

/// A mesh's handle, 0 when there is no room.
fn upload(host: &dyn Host, vertices: &[u8], indices: &[u8]) -> u32 {
    start(host, limit);
    let at = (vertices.len() as u64).next_multiple_of(16);
    let ask = Ask {
        bytes: at + indices.len() as u64,
        indices: at,
        index_bytes: indices.len() as u32,
        frame: FRAME.load(Ordering::Relaxed),
    };
    if vertices.is_empty() || ask.bytes > CHUNK {
        return 0;
    }
    let Some((handle, block)) = place(host, ask) else {
        let refused = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
        if refused.is_power_of_two()
            && let Some((used, live)) = with(|g| (g.mb(), g.heap.live_count()))
        {
            eprintln!(
                "[RSX vulkan] engine: geometry heap full ({used} MB in use, {live} live, {} KB \
                 asked) -- {refused} uploads refused so far",
                ask.bytes >> 10
            );
        }
        return 0;
    };
    with(|g| g.write(&block, vertices, indices));
    set_live(block.slot, handle);
    handle
}

fn place(host: &dyn Host, ask: Ask) -> Option<(u32, GeoBlock)> {
    let made = with(|g| match g.fit(ask) {
        Some(m) => Ok(m),
        None => g.fit_in_new(host, ask),
    })?;
    let made = if made == Err(Full::Driver) {
        host.spare();
        host.reclaim();
        with(|g| {
            g.fit_in_new(host, ask).inspect_err(|e| {
                if *e == Full::Driver {
                    g.most = g.backed(); // until the next reset, not a failing call for each mesh
                    eprintln!(
                        "[RSX vulkan] engine: geometry heap stays at {} MB (no buffer for more)",
                        g.most as u64 * (CHUNK >> 20)
                    );
                }
            })
        })?
    } else {
        made
    };
    if let Ok(m) = made {
        return Some(m);
    }
    let oldest = host.oldest();
    with(|g| g.fit_for_old(host, ask, oldest))?.or_else(|| {
        // What the batches still read is free once they are done.
        host.reclaim();
        let oldest = host.oldest();
        with(|g| g.fit(ask).or_else(|| g.fit_for_old(host, ask, oldest)))?
    })
}

/// Its handle is no longer one. Its room is free once no batch reads it.
fn release(host: &dyn Host, handle: u32, defer: impl FnOnce(u32) -> bool) {
    let oldest = host.oldest();
    let deferred = with(|g| match g.heap.begin_release(handle, oldest) {
        ReleaseAction::Invalid => false,
        ReleaseAction::FreedNow { slot, chunk } => {
            set_live(slot, 0);
            g.trim(host, chunk);
            false
        }
        ReleaseAction::Defer { slot } => {
            set_live(slot, 0);
            true
        }
    });
    if deferred == Some(true) && !defer(handle) {
        finish(host, handle);
    }
}

fn finish(host: &dyn Host, handle: u32) {
    with(|g| {
        if let Some(chunk) = g.heap.finish_release(handle) {
            g.trim(host, chunk);
        }
    });
}

/// The batches are done with a mesh released before.
pub(super) fn freed(handle: u32) {
    finish(&Gpu, handle);
}

/// Whether a batch keeps it until the GPU is done with it.
fn kept(handle: u32) -> bool {
    batches::defer(Garbage::Geometry(handle)).is_ok()
}

fn close(host: &dyn Host) {
    let mut s = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    let was = std::mem::replace(&mut *s, State::New);
    drop(s);
    if let State::On(g) = was {
        for b in g.chunks.into_iter().flatten() {
            host.free(b);
        }
    }
    for h in &LIVE {
        h.store(0, Ordering::Release);
    }
}

/// Where a mesh is: a buffer, and offsets in it.
#[derive(Clone, Copy)]
pub(super) struct At {
    pub buffer: vk::Buffer,
    pub vertices: u64,
    pub indices: u64,
}

/// Where `mesh` is, for a draw in the open batch. None when it is gone.
pub(super) fn whereabouts(mesh: u32) -> Option<At> {
    with(|g| {
        let b = g
            .heap
            .touch(mesh, FRAME.load(Ordering::Relaxed), batches::number())?;
        let (chunk, vertices) = g.at(b.off)?;
        Some(At {
            buffer: chunk.buffer,
            vertices,
            indices: vertices + (b.ioff - b.off),
        })
    })
    .flatten()
}
