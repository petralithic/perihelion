//! What a BEGIN/END group asks to draw: ranges of the vertex or index arrays, a stream of
//! vertices in the FIFO, or vertices given one attribute at a time.

use crate::rsx::dispatch::Rsx;
use crate::rsx::vertex_fetch::{NUM_ATTR, Regs};

/// Elements `first..first + count` of the vertex arrays, or of the index array.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Batch {
    pub first: u32,
    pub count: u32,
}

/// A vertex given an attribute at a time: every attribute's value when its position completed.
pub type Immediate = [[f32; 4]; NUM_ATTR];

/// More immediate vertices than this in a group is a broken stream, not a draw.
const MAX_IMMEDIATE: usize = 4096;

/// An `INLINE_ARRAY` stream: the dispatcher's buffer, good until the next group begins.
#[derive(Clone, Copy, Debug)]
pub struct Inline {
    pub data: *const u8,
    pub bytes: u32,
}

/// One group, filled between BEGIN and END. Its lists keep their room from draw to draw.
#[derive(Default)]
pub struct Group {
    pub arrays: Vec<Batch>,
    pub indexed: Vec<Batch>,
    pub immediate: Vec<Immediate>,
    /// Set even for a stream that cannot be read, so that a group that mixes one with immediate
    /// vertices is known.
    pub inline: Option<Inline>,
    any: bool,
    /// Too many immediate vertices.
    broken: bool,
    dropped_at_begin: u32,
}

/// `batch` after the others. One that goes on where the last stopped is part of it: the RSX takes
/// at most 256 elements a word, so a draw comes in pieces.
#[inline]
fn push(list: &mut Vec<Batch>, batch: Batch) {
    if let Some(last) = list.last_mut()
        && last.first.checked_add(last.count) == Some(batch.first)
        && let Some(count) = last.count.checked_add(batch.count)
    {
        last.count = count;
        return;
    }
    list.push(batch);
}

impl Group {
    pub fn begin(&mut self, rsx: &Rsx) {
        self.arrays.clear();
        self.indexed.clear();
        self.immediate.clear();
        self.inline = None;
        self.any = false;
        self.broken = false;
        self.dropped_at_begin = rsx.inline_dropped;
    }

    #[inline]
    pub fn draw_arrays(&mut self, first: u32, count: u32) {
        self.any = true;
        push(&mut self.arrays, Batch { first, count });
    }

    #[inline]
    pub fn draw_indices(&mut self, first: u32, count: u32) {
        self.any = true;
        push(&mut self.indexed, Batch { first, count });
    }

    pub fn inline_array(&mut self, rsx: &Rsx, data: *const u8, bytes: u32) {
        self.inline = (!data.is_null()).then_some(Inline { data, bytes });
        let (_, stride) = Regs::new(rsx).inline_layout();
        if let Some(count) = bytes.checked_div(stride).filter(|&n| n > 0) {
            self.draw_arrays(0, count);
        }
    }

    pub fn immediate_vertex(&mut self, rsx: &Rsx) {
        self.any = true;
        if self.immediate.len() == MAX_IMMEDIATE {
            self.broken = true;
            return;
        }
        self.immediate.push(std::array::from_fn(|attr| {
            let words = 0x1C00 / 4 + attr * 4;
            let written = rsx.seen[words..words + 4].iter().any(|&n| n != 0);
            if written {
                // All zeros is a value once written, not the reset state.
                std::array::from_fn(|i| f32::from_bits(rsx.regs[words + i]))
            } else {
                rsx.vertex_default(attr as u32)
            }
        }));
    }

    /// Whether the group can be drawn. Immediate vertices beside another source have no order
    /// between them that is known, so such a group is dropped whole, as is a broken one.
    #[must_use]
    pub fn drawable(&self, rsx: &Rsx) -> bool {
        let mixed = !self.immediate.is_empty()
            && (!self.arrays.is_empty()
                || !self.indexed.is_empty()
                || self.inline.is_some_and(|i| i.bytes != 0)
                || rsx.inline_dropped != self.dropped_at_begin);
        self.any && !self.broken && !mixed
    }

    /// Another's draw instead of its own.
    pub fn set(
        &mut self,
        arrays: &[Batch],
        indexed: &[Batch],
        immediate: &[Immediate],
        inline: Option<Inline>,
    ) {
        self.arrays.clear();
        self.arrays.extend_from_slice(arrays);
        self.indexed.clear();
        self.indexed.extend_from_slice(indexed);
        self.immediate.clear();
        self.immediate.extend_from_slice(immediate);
        self.inline = inline;
    }

    /// How many vertices the group names.
    #[must_use]
    pub fn vertices(&self) -> u64 {
        let named = self.arrays.iter().chain(&self.indexed);
        named.map(|b| u64::from(b.count)).sum::<u64>() + self.immediate.len() as u64
    }

    /// The first element the group names.
    #[must_use]
    pub fn first(&self) -> u32 {
        self.indexed
            .first()
            .or_else(|| self.arrays.first())
            .map_or(0, |b| b.first)
    }

    /// Drawn through the index array alone.
    #[must_use]
    pub const fn only_indexed(&self) -> bool {
        !self.indexed.is_empty()
            && self.arrays.is_empty()
            && self.immediate.is_empty()
            && self.inline.is_none()
    }
}
