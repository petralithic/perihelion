//! Vertex blocks: arrays converted once and kept on the GPU, for every draw that reads them.
//!
//! A game that culls on its SPUs writes the indices of what is left of each mesh anew every
//! frame, over vertices that do not change. So a block is known by its arrays alone and holds
//! every element its draws have named so far; a draw brings its indices, and the block's first
//! element comes off in the base vertex.
//!
//! A block is good while its bytes are. The write watch says so for the elements a draw names;
//! without one the whole block's bytes are hashed, once a frame.
//!
//! The watch knows pages, and games write beside vertices that stay as they are. So a block seen
//! written has its bytes hashed, and when they are those of the last time it is still good.

use std::collections::HashMap;
use std::ffi::c_int;

use super::build::{Builder, Dropped, Indices};
use super::elements::Reader;
use super::guest::{Host, Memory, content, place, unwritten};
use super::heap::{Heap, Use, rounded};
use super::lists::Lists;
use super::streams::Streams;
use super::table::{Entry, Table};
use super::{Ask, Drawn, List, Source};
use crate::rsx::be_proxy::backend::Backend;
use crate::rsx::draw::diag::{self, counts::count};
use crate::rsx::draw::topology::{self, Plan};

const SETS: usize = 4096;
/// A draw whose elements lie further apart is converted on its own.
const MAX_SPAN: u32 = 1 << 18;
/// GPU bytes held.
const BUDGET: u64 = 96 << 20;
/// Over the budget, blocks go that no draw used for this many frames.
const IDLE_FRAMES: u32 = 60;

const TRIANGLES: u32 = 5;

#[derive(Clone, Copy, Debug, Default)]
struct Block {
    /// The bytes' hash when built, 0 if the write watch ran then.
    content: u64,
    /// The elements held, `lo..=hi`.
    lo: u32,
    hi: u32,
    gpu: u32,
    /// The write epoch before its bytes were read.
    epoch: u32,
    /// The last frame that drew it.
    frame: u32,
    /// What it counts against the budget.
    bytes: u32,
    /// Where its bytes lay ([`place`]), and the arrangement of guest memory that is known for.
    place: u64,
    arranged: u32,
    /// The elements last found unchanged, and when: a write epoch, since writes are only seen
    /// when it moves, or without the watch a frame.
    clean_at: u32,
    clean_lo: u32,
    clean_hi: u32,
    /// The bytes' hash when made again after a write, 0 before the first.
    source: u64,
}

// SAFETY: nothing but integers.
unsafe impl Entry for Block {}

/// The blocks. They hold handles of the backend, so [`Self::clear`] comes before the end of
/// either.
#[derive(Default)]
pub struct Blocks {
    table: Table<Block, SETS>,
    held: u64,
    swept: u32,
    reader: Reader,
    /// `RSX_ENG_VBLOCK_SAME=0`: a block seen written is always made again.
    pub(super) always: bool,
    /// `RSX_ENG_VERIFY=4`: what each block was built with.
    copies: HashMap<usize, Box<[u8]>>,
}

impl Block {
    /// Whether elements `a..=b` are what the block was built from.
    #[inline]
    fn unchanged<H: Host>(&mut self, s: &Streams, host: &H, frame: u32, a: u32, b: u32) -> bool {
        let arranged = host.arrangement();
        if self.arranged != arranged {
            let now = (s.elements(self.lo, self.hi)).and_then(|r| place(host, r.iter()));
            if now != Some(self.place) {
                return false;
            }
            self.arranged = arranged;
        }
        match (host.epoch(), self.content) {
            (Some(now), 0) => {
                if self.clean_at == now && self.clean_lo <= a && b <= self.clean_hi {
                    return true;
                }
                let unwritten =
                    (s.elements(a, b)).is_some_and(|r| unwritten(host, r.iter(), self.epoch));
                if unwritten {
                    let touch = a <= self.clean_hi + 1 && self.clean_lo <= b + 1;
                    if self.clean_at == now && touch {
                        self.clean_lo = self.clean_lo.min(a);
                        self.clean_hi = self.clean_hi.max(b);
                    } else {
                        (self.clean_at, self.clean_lo, self.clean_hi) = (now, a, b);
                    }
                }
                unwritten
            }
            // Built and checked by its bytes.
            (None, built) if built != 0 => {
                if self.clean_at == frame.wrapping_add(1) {
                    return true;
                }
                let same = s
                    .elements(self.lo, self.hi)
                    .and_then(|r| content(host, r.iter()))
                    == Some(built);
                if same {
                    self.clean_at = frame.wrapping_add(1);
                }
                same
            }
            // The watch started or stopped since.
            _ => false,
        }
    }
}

impl Blocks {
    /// `always`: a block seen written is made again whatever its bytes are.
    #[must_use]
    pub fn new(always: bool) -> Self {
        Self {
            always,
            ..Self::default()
        }
    }

    /// The group's draw from a block, or why nothing is drawn. None when a block cannot serve
    /// it: the caller converts it on its own.
    ///
    /// # Safety
    ///
    /// The pointers the host gives are readable; the backend is live and the one the blocks were
    /// made with.
    pub unsafe fn draw<H: Host>(
        &mut self,
        builder: &mut Builder,
        ask: &Ask<'_, H>,
        streams: &Streams,
    ) -> Option<Result<Drawn, Dropped>> {
        let Ask {
            group,
            primitive,
            be,
            ..
        } = *ask;
        if !ask.triangles || !group.only_indexed() || ask.layout.stride == 0 || streams.divided {
            return None;
        }
        be.draw_cached_vi?;
        let heap = Heap::new(be)?;
        // Moved out so that the rest of `builder` stays free; they go back below.
        let mut copies = std::mem::take(&mut builder.copies);
        let mem = Memory::new(ask.host, &mut copies);
        let ix = Indices::new(ask.rsx);
        let as_is = primitive == TRIANGLES && be.draw_cached_vi16.is_some();
        if be.draw_cached_kept16.is_some() {
            self.reader.lists.turn(ask.frame);
        }
        // SAFETY: the caller's contract.
        let found = unsafe { self.reader.read(&ix, group, as_is, &mem) }.and_then(|e| {
            // SAFETY: the caller's contract.
            let at = unsafe { self.find(builder, ask, streams, &mem, &heap, e.lo, e.hi) };
            if at.is_none() {
                count!(block_fallback);
            }
            Some((e, at?))
        });
        builder.copies = copies;
        let (e, at) = found?;
        let block = &self.table[at];

        let cuts = self.reader.cuts();
        let (draw, indices) = if e.be16.is_null() {
            let list = self.reader.list(e.n);
            match topology::plan(primitive, false, e.n, cuts)? {
                Plan::InOrder(n) => (n, List::Elements(list.as_ptr())),
                Plan::Indexed(n) => {
                    let out = &mut builder.indices;
                    // Never shorter again, as the reader's list.
                    if out.len() < n as usize {
                        out.resize(n as usize, 0);
                    }
                    let to = &mut out[..n as usize];
                    topology::write(primitive, e.n, cuts, |i| list[i as usize], to);
                    (n, List::Elements(out.as_ptr()))
                }
            }
        } else {
            (e.n - e.n % 3, List::Guest(e.be16, e.name))
        };
        if draw == 0 {
            return Some(Err(Dropped::Nothing));
        }
        // Elements have the base index in them, the guest's own indices do not.
        let base = if e.be16.is_null() { 0 } else { ix.base };
        Some(Ok(Drawn {
            source: Source::Block {
                gpu: block.gpu,
                // Both below 2^20.
                base: base as c_int - block.lo as c_int,
                indices,
            },
            vertices: block.hi - block.lo + 1,
            draw,
        }))
    }

    /// Where the block with elements `a..=b` of the arrays is, made or made again if need be.
    ///
    /// # Safety
    ///
    /// As [`Self::draw`].
    #[allow(clippy::too_many_arguments, reason = "the hot half of `draw`")]
    #[inline]
    unsafe fn find<H: Host>(
        &mut self,
        builder: &mut Builder,
        ask: &Ask<'_, H>,
        streams: &Streams,
        mem: &Memory<'_, H>,
        heap: &Heap<'_>,
        a: u32,
        b: u32,
    ) -> Option<usize> {
        // 0 is an empty place.
        let key = streams.key.max(1);
        let mut old = self.table.find(key);
        if let Some(at) = old {
            let block = &mut self.table[at];
            if heap.failed(block.gpu) {
                self.release(at, heap);
                old = None;
            } else if block.lo <= a
                && b <= block.hi
                && block.unchanged(streams, ask.host, ask.frame, a, b)
            {
                block.frame = ask.frame;
                // SAFETY: the caller's contract.
                if self.copies.is_empty()
                    || unsafe { self.verify(at, builder, ask, mem, key, a, b) }
                {
                    count!(block_hits);
                    return Some(at);
                }
            }
        }
        // SAFETY: the caller's contract.
        unsafe { self.build(old, builder, ask, streams, mem, heap, key, a, b) }
    }

    /// Converts and uploads the block for `key`, over the one at `old` if it has one: with that
    /// one's elements, too, while they are not too many.
    ///
    /// # Safety
    ///
    /// As [`Self::draw`].
    #[allow(clippy::too_many_arguments, reason = "the cold half of `find`")]
    #[cold]
    unsafe fn build<H: Host>(
        &mut self,
        old: Option<usize>,
        builder: &mut Builder,
        ask: &Ask<'_, H>,
        streams: &Streams,
        mem: &Memory<'_, H>,
        heap: &Heap<'_>,
        key: u64,
        a: u32,
        b: u32,
    ) -> Option<usize> {
        let Ask {
            rsx,
            layout,
            frame,
            host,
            ..
        } = *ask;
        let (mut lo, mut hi, mut replaced) = (a, b, 0);
        if let Some(at) = old {
            let block = &self.table[at];
            let (all_lo, all_hi) = (block.lo.min(a), block.hi.max(b));
            if all_hi - all_lo < MAX_SPAN {
                (lo, hi) = (all_lo, all_hi);
            }
            if block.lo <= a && b <= block.hi {
                count!(block_rewritten);
            } else {
                count!(block_grown);
            }
            replaced = u64::from(block.bytes);
        }
        if hi - lo >= MAX_SPAN {
            return None;
        }
        let ranges = streams.elements(lo, hi)?;
        // Before the bytes are found and read: a change from here on is seen by the next check.
        let (arranged, epoch) = (host.arrangement(), host.epoch());
        let place = place(host, ranges.iter())?;
        let content = match epoch {
            Some(_) => 0,
            None => content(host, ranges.iter())?,
        };
        let bytes = rounded(u64::from(hi - lo + 1) * u64::from(layout.stride))?;
        // Most blocks are never written, so their bytes are hashed from the first write on.
        let mut source = 0;
        if let Some(at) = old
            && let Some(epoch) = epoch
            && !self.always
            && let block = &mut self.table[at]
            && (block.lo, block.hi) == (lo, hi)
        {
            source = self::content(host, ranges.iter())?;
            if block.source == source {
                (block.epoch, block.frame) = (epoch, frame);
                (block.place, block.arranged) = (place, arranged);
                (block.clean_at, block.clean_lo, block.clean_hi) = (epoch, lo, hi);
                // SAFETY: the caller's contract.
                if self.copies.is_empty()
                    || unsafe { self.verify(at, builder, ask, mem, key, lo, hi) }
                {
                    count!(block_alike);
                    return Some(at);
                }
            }
        }
        // The block it replaces goes, so that one does not count.
        let need = u64::from(bytes).saturating_sub(replaced);
        if self.held + need > BUDGET && self.swept != frame {
            self.swept = frame;
            self.sweep(frame, old, heap);
        }
        if self.held + need > BUDGET {
            return None;
        }
        // SAFETY: the caller's contract.
        let vertices = unsafe { builder.elements(rsx, layout, mem, lo, hi) }?;
        let gpu = heap.upload(vertices, &[])?;
        count!(block_builds);
        count!(block_bytes, vertices.len() as u64);

        let at = old.unwrap_or_else(|| self.table.place(key, |b| b.frame));
        self.release(at, heap);
        if diag::on(diag::flag::VERIFY_BLOCK) {
            self.copies.insert(at, vertices.into());
        }
        let block = Block {
            content,
            lo,
            hi,
            gpu,
            epoch: epoch.unwrap_or(0),
            frame,
            bytes,
            place,
            arranged,
            clean_at: epoch.unwrap_or_else(|| frame.wrapping_add(1)),
            clean_lo: lo,
            clean_hi: hi,
            source,
        };
        self.table.put(at, key, block);
        self.held += u64::from(bytes);
        Some(at)
    }

    /// Empties a place.
    fn release(&mut self, at: usize, heap: &Heap<'_>) {
        if let Some(block) = self.table.take(at) {
            heap.release(block.gpu);
            self.held -= u64::from(block.bytes);
            self.copies.remove(&at);
        }
    }

    /// Gives up the blocks not drawn lately, except `keep`.
    fn sweep(&mut self, frame: u32, keep: Option<usize>, heap: &Heap<'_>) {
        let idle: Vec<usize> = (self.table.iter())
            .filter(|&(at, b)| Some(at) != keep && b.frame + IDLE_FRAMES < frame)
            .map(|(at, _)| at)
            .collect();
        for at in idle {
            self.release(at, heap);
        }
    }

    /// Gives every block back to the backend.
    pub fn clear(&mut self, be: &Backend) {
        if let Some(heap) = Heap::new(be) {
            let all: Vec<usize> = self.table.iter().map(|(at, _)| at).collect();
            for at in all {
                self.release(at, &heap);
            }
        }
        self.swept = 0;
        self.reader.lists.forget();
    }

    /// The lists the backend keeps.
    pub const fn lists(&mut self) -> &mut Lists {
        &mut self.reader.lists
    }

    /// Adds what is held to `u`.
    #[must_use]
    pub fn in_use(&self, u: Use, frame: u32) -> Use {
        let blocks = self.table.iter();
        blocks.fold(u, |u, (_, b)| u.with(b.bytes, b.frame, frame))
    }

    #[must_use]
    pub const fn held(&self) -> u64 {
        self.held
    }

    /// `RSX_ENG_VERIFY=4`: whether elements `a..=b` of a block about to be drawn are what a new
    /// conversion gives. Says so when they are not.
    ///
    /// # Safety
    ///
    /// As [`Self::draw`].
    #[allow(clippy::too_many_arguments, reason = "a diagnostic")]
    #[cold]
    unsafe fn verify<H: Host>(
        &self,
        at: usize,
        builder: &mut Builder,
        ask: &Ask<'_, H>,
        mem: &Memory<'_, H>,
        key: u64,
        a: u32,
        b: u32,
    ) -> bool {
        let (block, stride) = (&self.table[at], ask.layout.stride as usize);
        let Some(kept) = self.copies.get(&at) else {
            return true;
        };
        // SAFETY: the caller's contract.
        let Some(now) = (unsafe { builder.elements(ask.rsx, ask.layout, mem, a, b) }) else {
            return true;
        };
        let from = (a - block.lo) as usize * stride;
        let differs = kept[from..].iter().zip(now).position(|(x, y)| x != y);
        if let Some(i) = differs
            && diag::verify_say(4)
        {
            eprintln!(
                "[verify] vertex block {key:016X} [{},{}] reused for [{a},{b}]: vertex {} slot {} \
                 differs from a fresh conversion (epoch {})",
                block.lo,
                block.hi,
                a as usize + i / stride,
                i % stride / 16,
                block.epoch
            );
        }
        differs.is_none()
    }
}
