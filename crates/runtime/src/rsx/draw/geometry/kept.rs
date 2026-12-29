//! Whole draws converted once and kept: those no vertex block serves, such as points and lines,
//! runs of the vertex arrays, and arrays that step once every so many vertices.
//!
//! A draw is known by all that names its vertices, and good while the bytes it was made from are.
//! It is only noted when first seen, its bytes hashed when it comes back, and kept when they are
//! still the same the time after: what the game writes anew every frame, at the same place or
//! another, costs no copy.

use super::build::{Builder, Dropped, Indices};
use super::group::Group;
use super::guest::{Host, content, place, unwritten};
use super::heap::{Heap, Use, rounded};
use super::streams::{Range, Ranges, Streams, mix};
use super::table::{Entry, Table};
use super::{Ask, Drawn, Source, fresh};
use crate::rsx::be_proxy::backend::Backend;
use crate::rsx::draw::diag::{self, counts::count};

/// Most draws noted never come back, and one that loses its place is converted anew.
const SETS: usize = 16384;
const M_FREQUENCY_DIVIDER: u32 = 0x1FC0;
/// Bytes held.
const BUDGET: u64 = 384 << 20;
/// What no draw has used for this many frames goes when room is needed, and before what was only
/// seen when a place is.
const IDLE_FRAMES: u32 = 300;
/// Frames between two looks for it.
const SWEEP_EVERY: u32 = 60;

/// A draw seen before.
#[derive(Default)]
struct Seen {
    /// Its bytes when last hashed; 0, which no hash is, when not yet.
    hashes: Hashes,
    /// The last frame that drew it.
    frame: u32,
    data: Option<Box<Data>>,
}

// SAFETY: integers, and `Option<Box>` is None when zero.
unsafe impl Entry for Seen {}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Hashes {
    indices: u64,
    vertices: u64,
}

/// A conversion that is kept.
struct Data {
    bytes: Bytes,
    vertices: u32,
    draw: u32,
    indexed: bool,
    /// What it counts against the budget.
    held: u32,
    /// The guest memory of its vertices.
    ranges: Ranges,
    /// Where that and its indices lay ([`place`]), and the arrangement of guest memory that is
    /// known for.
    place: u64,
    arranged: u32,
    clean: Clean,
}

enum Bytes {
    Gpu(u32),
    /// The backend has no heap, or no room in it.
    Copy(Box<[u8]>, Box<[u32]>),
}

/// When a draw's bytes were last known to be those it was made from: an epoch of the write watch,
/// since writes are only seen when it moves, or without the watch a frame.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Clean {
    Epoch(u32),
    Frame(u32),
}

impl Clean {
    #[inline]
    fn now<H: Host>(host: &H, frame: u32) -> Self {
        host.epoch().map_or(Self::Frame(frame), Self::Epoch)
    }
}

/// The table's key for a draw, never 0; None when some of its indices lie past 4 GB.
fn key<H>(ask: &Ask<'_, H>, streams: &Streams, ix: Option<Indices>) -> Option<u64> {
    let divider = if streams.divided {
        ask.rsx.reg(M_FREQUENCY_DIVIDER)
    } else {
        0
    };
    let how = u64::from(ask.primitive) << 1 | u64::from(ask.triangles);
    let mut h = mix(streams.key, how, u64::from(divider));
    let batch = |h, first, count, of| mix(h, u64::from(first) << 32 | u64::from(count), of);
    for b in ask.group.arrays.iter().filter(|b| b.count != 0) {
        h = batch(h, b.first, b.count, 1);
    }
    if let Some(ix) = ix {
        let Range {
            location, offset, ..
        } = ix.array;
        let form = u64::from(location) << 1 | u64::from(ix.wide);
        let restart = ix.restart.map_or(0, |r| 1 << 32 | u64::from(r));
        h = mix(h, u64::from(offset) << 32 | u64::from(ix.base), form);
        h = mix(h, restart, 2);
        for &b in ask.group.indexed.iter().filter(|b| b.count != 0) {
            ix.run(b)?;
            h = batch(h, b.first, b.count, 3);
        }
    }
    Some(h.max(1))
}

/// The bytes of the group's indices.
fn runs(ix: Option<Indices>, group: &Group) -> impl Iterator<Item = Range> {
    ix.into_iter().flat_map(|ix| ix.runs(group))
}

impl Data {
    fn drawn(&self) -> Drawn {
        let source = match &self.bytes {
            &Bytes::Gpu(gpu) => Source::Whole {
                gpu,
                indexed: self.indexed,
            },
            Bytes::Copy(vertices, indices) => Source::Memory {
                vertices: vertices.as_ptr(),
                indices: if self.indexed {
                    indices.as_ptr()
                } else {
                    std::ptr::null()
                },
            },
        };
        Drawn {
            source,
            vertices: self.vertices,
            draw: self.draw,
        }
    }

    /// Whether the draw's bytes are still those it was made from.
    fn unchanged<H: Host>(
        &mut self,
        ask: &Ask<'_, H>,
        ix: Option<Indices>,
        hashes: Hashes,
        key: u64,
    ) -> bool {
        let host = ask.host;
        // Before the bytes are looked at: a change from here on is seen by the next check.
        let (arranged, now) = (host.arrangement(), Clean::now(host, ask.frame));
        let indices = || runs(ix, ask.group);
        let mut there = self.place;
        if arranged != self.arranged {
            let Some(p) = place(host, indices().chain(self.ranges.iter())) else {
                return false;
            };
            there = p;
        }
        // Elsewhere, what the watch says of writes since is of other memory.
        let stayed = there == self.place;
        let known = stayed && self.clean == now;
        let since = match (now, self.clean) {
            (Clean::Epoch(_), Clean::Epoch(e)) if stayed => Some(e),
            _ => None,
        };
        // A game that writes its indices anew leaves the vertices, so each is told apart.
        let seen_i = known || since.is_some_and(|e| unwritten(host, indices(), e));
        let seen_v = known || since.is_some_and(|e| unwritten(host, self.ranges.iter(), e));
        let mut same = (seen_i || content(host, indices()) == Some(hashes.indices))
            && (seen_v || content(host, self.ranges.iter()) == Some(hashes.vertices));
        if seen_i && seen_v {
            count!(geom_unwritten);
            if diag::on(diag::flag::VERIFY_GEOM) {
                same = content(host, indices()) == Some(hashes.indices)
                    && content(host, self.ranges.iter()) == Some(hashes.vertices);
                if !same && diag::verify_say(2) {
                    eprintln!(
                        "[verify] geometry key {key:016X} ({:?}) changed with no write seen \
                         (frame {})",
                        self.ranges.as_slice(),
                        ask.frame
                    );
                }
            }
        }
        if same {
            (self.place, self.arranged, self.clean) = (there, arranged, now);
        }
        same
    }
}

/// The draws. They hold handles of the backend, so [`Self::clear`] comes before the end of
/// either.
pub struct Kept {
    table: Table<Seen, SETS>,
    held: u64,
    pub(super) budget: u64,
    /// The frame of the last look for idle ones.
    swept: u32,
}

impl Default for Kept {
    fn default() -> Self {
        Self {
            table: Table::default(),
            held: 0,
            budget: BUDGET,
            swept: 0,
        }
    }
}

impl Kept {
    /// The group's draw, kept or converted, or why nothing is drawn.
    ///
    /// # Safety
    ///
    /// The pointers the host gives are readable; the backend is live and the one the draws were
    /// kept with.
    pub unsafe fn draw<H: Host>(
        &mut self,
        builder: &mut Builder,
        ask: &Ask<'_, H>,
        streams: &Streams,
    ) -> Result<Drawn, Dropped> {
        let Ask {
            rsx, group, host, ..
        } = *ask;
        let ix = (!group.indexed.is_empty()).then(|| Indices::new(rsx));
        let heap = Heap::new(ask.be).filter(|_| ask.be.draw_cached.is_some());
        let key = key(ask, streams, ix);
        let found = key.and_then(|k| Some((k, self.table.find(k)?)));
        if let Some((key, at)) = found
            && let seen = &mut self.table[at]
            && let Some(data) = &mut seen.data
        {
            if let Bytes::Gpu(gpu) = data.bytes
                && heap.as_ref().is_none_or(|h| h.failed(gpu))
            {
                // Its hashes stay, so it is kept again at once.
                self.let_go(at, heap.as_ref());
            } else if data.unchanged(ask, ix, seen.hashes, key) {
                seen.frame = ask.frame;
                count!(geom_hits);
                return Ok(data.drawn());
            }
        }

        count!(geom_misses);
        // Before any of the bytes is read, and hashed before it is converted: a change from here
        // on is seen by the next check.
        let (arranged, clean) = (host.arrangement(), Clean::now(host, ask.frame));
        let indices = found.and_then(|_| content(host, runs(ix, group)));
        let mut vertices = None;
        // SAFETY: the caller's contract.
        let built = unsafe {
            let (layout, primitive) = (ask.layout, ask.primitive);
            builder.build(rsx, group, layout, primitive, ask.triangles, host, |r| {
                vertices = found.and_then(|_| content(host, r.iter()));
            })
        }?;
        count!(geom_bytes, builder.vertices().len() as u64);
        let drawn = fresh(builder, &built);
        let (Some(key), Some(ranges)) = (key, built.ranges) else {
            count!(geom_unreadable);
            return Ok(drawn);
        };
        let Some((_, at)) = found else {
            count!(geom_new);
            let at = self.table.place(key, |s| {
                let in_use = s.data.is_some() && s.frame + IDLE_FRAMES >= ask.frame;
                (in_use, s.frame)
            });
            self.let_go(at, heap.as_ref());
            self.table.take(at);
            let seen = Seen {
                frame: ask.frame,
                ..Seen::default()
            };
            self.table.put(at, key, seen);
            return Ok(drawn);
        };
        let (Some(indices), Some(vertices)) = (indices, vertices) else {
            count!(geom_unreadable);
            return Ok(drawn);
        };
        self.let_go(at, heap.as_ref());
        let hashes = Hashes { indices, vertices };
        let seen = &mut self.table[at];
        seen.frame = ask.frame;
        if seen.hashes != hashes {
            count!(geom_changed);
            seen.hashes = hashes;
            return Ok(drawn);
        }
        count!(geom_promoted);
        let Some(place) = place(host, runs(ix, group).chain(ranges.iter())) else {
            return Ok(drawn);
        };
        let list = if built.indexed {
            builder.indices()
        } else {
            &[]
        };
        // Of triangles in order, one or two at the end may make none.
        let used = built.vertices as usize * ask.layout.stride as usize;
        let bytes = &builder.vertices()[..used];
        let Some(held) = self.room(used + size_of_val(list), ask, heap.as_ref()) else {
            return Ok(drawn);
        };
        let gpu = heap.and_then(|h| h.upload(bytes, list));
        self.held += u64::from(held);
        self.table[at].data = Some(Box::new(Data {
            bytes: gpu.map_or_else(|| Bytes::Copy(bytes.into(), list.into()), Bytes::Gpu),
            vertices: built.vertices,
            draw: built.draw,
            indexed: built.indexed,
            held,
            ranges,
            place,
            arranged,
            clean,
        }));
        Ok(drawn)
    }

    /// What `bytes` more would count, if there is room or can be made.
    fn room<H>(&mut self, bytes: usize, ask: &Ask<'_, H>, heap: Option<&Heap<'_>>) -> Option<u32> {
        let need = rounded(bytes as u64)?;
        let most = self.budget;
        let full = |held: u64| held + u64::from(need) > most;
        if full(self.held) && ask.frame >= self.swept + SWEEP_EVERY {
            self.swept = ask.frame;
            let idle: Vec<usize> = (self.table.iter())
                .filter(|(_, s)| s.data.is_some() && s.frame + IDLE_FRAMES < ask.frame)
                .map(|(at, _)| at)
                .collect();
            count!(geom_swept, idle.len() as u64);
            for at in idle {
                self.let_go(at, heap);
                self.table.take(at);
            }
        }
        (!full(self.held)).then_some(need)
    }

    /// Lets go of what is kept for the draw at `at`, which stays seen.
    fn let_go(&mut self, at: usize, heap: Option<&Heap<'_>>) {
        if let Some(data) = self.table[at].data.take() {
            self.held -= u64::from(data.held);
            if let (Bytes::Gpu(gpu), Some(heap)) = (data.bytes, heap) {
                heap.release(gpu);
            }
        }
    }

    /// Forgets every draw, and gives what is kept back to the backend. Frames may count from 0
    /// again after it.
    pub fn clear(&mut self, be: &Backend) {
        let heap = Heap::new(be);
        let all: Vec<usize> = self.table.iter().map(|(at, _)| at).collect();
        for at in all {
            self.let_go(at, heap.as_ref());
            self.table.take(at);
        }
        self.swept = 0;
    }

    #[must_use]
    pub const fn held(&self) -> u64 {
        self.held
    }

    /// Adds what is held to `u`.
    #[must_use]
    pub fn in_use(&self, u: Use, frame: u32) -> Use {
        let kept = self
            .table
            .iter()
            .filter_map(|(_, s)| Some((s.data.as_ref()?, s.frame)));
        kept.fold(u, |u, (data, last)| u.with(data.held, last, frame))
    }
}
