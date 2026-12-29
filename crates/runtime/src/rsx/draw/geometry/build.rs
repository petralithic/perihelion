//! A draw converted from guest memory: its vertices, one float4 an input slot, and for a
//! primitive drawn as triangles the indices of its triangle list.

use super::group::{Batch, Group};
use super::guest::{Copies, Host, Memory};
use super::streams::{Range, Ranges};
use crate::rsx::dispatch::{Rsx, ffi::IndexArray};
use crate::rsx::draw::topology::{self, Plan as Triangles};
use crate::rsx::vertex_fetch::{self, Layout, Plan, Ref, Regs, remap::Remap};

const M_VB_ELEMENT_BASE: u32 = 0x173C;
const M_RESTART_INDEX: u32 = 0x1DB0;

/// Why a draw is not drawn: its place in `diag::counts::OUTCOMES`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Dropped {
    /// It names no vertices, or they cannot be read.
    NoVertices = 2,
    /// Its primitive is no triangles.
    Topology = 4,
    /// Its vertices make no whole primitive.
    Nothing = 5,
}

/// What [`Builder::build`] made; the bytes are in [`Builder::vertices`] and
/// [`Builder::indices`].
#[derive(Clone, Copy, Debug)]
pub struct Built {
    /// Vertices to upload.
    pub vertices: u32,
    /// Indices, or without them vertices, to draw.
    pub draw: u32,
    pub indexed: bool,
    /// The guest memory the vertices came from; None when they cannot be told by it.
    pub ranges: Option<Ranges>,
}

/// What [`Builder::read`] found.
struct Read {
    /// How many references to vertices there were.
    source: u32,
    /// Those to one vertex share it.
    remapped: bool,
    /// As [`Built::ranges`].
    ranges: Option<Ranges>,
}

/// How a draw's indices are read.
#[derive(Clone, Copy, Debug)]
pub struct Indices {
    pub array: Range,
    pub wide: bool,
    pub base: u32,
    pub restart: Option<u32>,
}

impl Indices {
    #[must_use]
    pub fn new(rsx: &Rsx) -> Self {
        let IndexArray {
            offset,
            location,
            is_u32,
        } = rsx.index_array();
        let wide = is_u32 != 0;
        Self {
            array: Range {
                // A DMA selector: 0 is local memory.
                location: u32::from(location != 0),
                offset,
                len: 0,
            },
            wide,
            base: rsx.reg(M_VB_ELEMENT_BASE),
            restart: rsx
                .restart_index_enabled(wide)
                .then(|| rsx.reg(M_RESTART_INDEX)),
        }
    }

    #[must_use]
    pub const fn size(&self) -> u32 {
        if self.wide { 4 } else { 2 }
    }

    /// The bytes of the group's batches, without those that are empty or past 4 GB.
    pub fn runs(self, group: &Group) -> impl Iterator<Item = Range> {
        let batches = group.indexed.iter().filter(|b| b.count != 0);
        batches.filter_map(move |&b| self.run(b))
    }

    /// The bytes of a batch that is not empty; None past 4 GB.
    #[must_use]
    pub fn run(&self, b: Batch) -> Option<Range> {
        let size = u64::from(self.size());
        let start = u64::from(self.array.offset) + u64::from(b.first) * size;
        let r = Range {
            offset: u32::try_from(start).ok()?,
            len: u32::try_from(u64::from(b.count) * size).ok()?,
            ..self.array
        };
        r.sound().then_some(r)
    }
}

/// Converts draws. Its lists keep their room from draw to draw.
#[derive(Default)]
pub struct Builder {
    refs: Vec<Ref>,
    /// Where a restart index cut the references.
    cuts: Vec<u32>,
    remap: Remap,
    verts: Vec<u8>,
    pub(super) indices: Vec<u32>,
    pub(super) copies: Copies,
}

/// Appends the references of `run`; a restart index is a cut where it stands, not a vertex.
fn push_indices<const N: usize>(
    run: &[[u8; N]],
    ix: &Indices,
    read: impl Fn([u8; N]) -> u32,
    refs: &mut Vec<Ref>,
    cuts: &mut Vec<u32>,
) {
    let vertex = |id| Ref {
        vertex_id: id,
        base_index: ix.base,
    };
    let mut rest = run;
    if let Some(restart) = ix.restart {
        while let Some(at) = rest.iter().position(|&i| read(i) == restart) {
            refs.extend(rest[..at].iter().map(|&i| vertex(read(i))));
            cuts.push(refs.len() as u32);
            rest = &rest[at + 1..];
        }
    }
    refs.extend(rest.iter().map(|&i| vertex(read(i))));
}

impl Builder {
    #[must_use]
    pub fn vertices(&self) -> &[u8] {
        &self.verts
    }

    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// The group's draw, as triangles if `triangles`, else as its vertices in order. `before` is
    /// told the guest memory the vertices come from, if one can tell, before it is read.
    ///
    /// # Safety
    ///
    /// The pointers `host` and the group's inline stream give are readable.
    #[allow(
        clippy::too_many_arguments,
        reason = "one call a draw, from the engine's state"
    )]
    pub unsafe fn build<H: Host>(
        &mut self,
        rsx: &Rsx,
        group: &Group,
        layout: &Layout,
        primitive: u32,
        triangles: bool,
        host: &H,
        before: impl FnOnce(&Ranges),
    ) -> Result<Built, Dropped> {
        self.refs.clear();
        self.cuts.clear();
        self.verts.clear();
        self.indices.clear();
        let mut ranges = None;
        let (source, remapped) = if group.immediate.is_empty() {
            // Moved out so that `self`'s other lists stay free; it goes back below.
            let mut copies = std::mem::take(&mut self.copies);
            let mem = Memory::new(host, &mut copies);
            // SAFETY: the caller's contract.
            let read = unsafe { self.read(rsx, group, layout, triangles, &mem, before) };
            self.copies = copies;
            let read = read.ok_or(Dropped::NoVertices)?;
            ranges = read.ranges;
            (read.source, read.remapped)
        } else {
            for v in &group.immediate {
                for &attr in &layout.attrs[..usize::from(layout.count)] {
                    let value = v[usize::from(attr)].map(f32::to_ne_bytes);
                    self.verts.extend_from_slice(value.as_flattened());
                }
            }
            (group.immediate.len() as u32, false)
        };
        let uploaded = if remapped {
            self.refs.len() as u32
        } else {
            source
        };
        let how = if triangles {
            topology::plan(primitive, remapped, source, &self.cuts).ok_or(Dropped::Topology)?
        } else {
            Triangles::InOrder(source)
        };
        let (draw, indexed) = match how {
            Triangles::InOrder(n) => (n, false),
            Triangles::Indexed(n) => (n, true),
        };
        if draw == 0 {
            return Err(Dropped::Nothing);
        }
        if indexed {
            self.indices.resize(draw as usize, 0);
            let (cuts, out) = (&self.cuts[..], &mut self.indices[..]);
            if remapped {
                let unique = self.remap.occurrences();
                topology::write(primitive, source, cuts, |i| unique[i as usize], out);
            } else {
                topology::write(primitive, source, cuts, |i| i, out);
            }
        }
        Ok(Built {
            vertices: if indexed { uploaded } else { draw },
            draw,
            indexed,
            ranges,
        })
    }

    /// The vertices the vertex and index arrays, or the inline stream, name; None when there are
    /// none or they cannot be read.
    ///
    /// # Safety
    ///
    /// As [`Self::build`].
    unsafe fn read<H: Host>(
        &mut self,
        rsx: &Rsx,
        group: &Group,
        layout: &Layout,
        share: bool,
        mem: &Memory<'_, H>,
        before: impl FnOnce(&Ranges),
    ) -> Option<Read> {
        for b in &group.arrays {
            let ids = (0..b.count).map(|i| b.first.wrapping_add(i));
            self.refs.extend(ids.map(|vertex_id| Ref {
                vertex_id,
                base_index: 0,
            }));
        }
        if !group.indexed.is_empty() {
            let ix = Indices::new(rsx);
            for &b in group.indexed.iter().filter(|b| b.count != 0) {
                // SAFETY: the caller's contract.
                unsafe { self.read_indices(&ix, b, mem)? };
            }
        }
        let source = u32::try_from(self.refs.len()).ok().filter(|&n| n != 0)?;

        let mut remapped = false;
        if share
            && source > 1
            && !distinct(group)
            && let Some(unique) = self.remap.build(&mut self.refs)
        {
            remapped = unique < source;
            self.refs.truncate(unique as usize);
        }

        let regs = Regs::new(rsx);
        let mut plan = Plan::new(&regs, layout, None, std::ptr::null_mut());
        mem.attach(&mut plan);
        if let Some(inline) = group.inline {
            plan.set_inline(Some(&regs), inline.data, inline.bytes);
        }
        plan.prepare(&self.refs);
        let in_place = !mem.copied() && group.inline.is_none();
        let ranges = in_place.then(|| Ranges::of_plan(&plan)).flatten();
        if let Some(r) = &ranges {
            before(r);
        }
        // SAFETY: the caller's contract.
        unsafe { self.convert(&plan)? };
        Some(Read {
            source,
            remapped,
            ranges,
        })
    }

    /// The vertices of `self.refs` through `plan`, which is prepared for them, over what the last
    /// draw left; None when attribute 0 has no data.
    ///
    /// # Safety
    ///
    /// The pointers `plan` reads through are readable.
    unsafe fn convert(&mut self, plan: &Plan) -> Option<()> {
        let stride = plan.layout.stride as usize;
        let bytes = self.refs.len() * stride;
        self.verts.clear();
        self.verts.reserve(bytes);
        let whole = if stride == 0 {
            // No attribute is read, but a draw whose attribute 0 has no data is not drawn.
            // SAFETY: the caller's contract.
            (self.refs.iter()).all(|&r| unsafe { plan.fetch_one(r, &mut []) })
        } else {
            // SAFETY: the caller's contract, and there is room for every reference.
            unsafe { vertex_fetch::fetch_many(plan, &self.refs, self.verts.as_mut_ptr()) }
        };
        // SAFETY: `fetch_many` wrote every slot of every vertex.
        whole.then(|| unsafe { self.verts.set_len(bytes) })
    }

    /// Elements `lo..=hi` of the vertex arrays, in order; None when attribute 0 has no data.
    ///
    /// # Safety
    ///
    /// The pointers `mem`'s host gives are readable.
    pub unsafe fn elements<H: Host>(
        &mut self,
        rsx: &Rsx,
        layout: &Layout,
        mem: &Memory<'_, H>,
        lo: u32,
        hi: u32,
    ) -> Option<&[u8]> {
        self.refs.clear();
        self.refs.extend((lo..=hi).map(|vertex_id| Ref {
            vertex_id,
            base_index: 0,
        }));
        let mut plan = Plan::new(&Regs::new(rsx), layout, None, std::ptr::null_mut());
        mem.attach(&mut plan);
        plan.prepare(&self.refs);
        // SAFETY: the caller's contract.
        unsafe { self.convert(&plan)? };
        Some(&self.verts)
    }

    /// # Safety
    ///
    /// As [`Self::build`].
    unsafe fn read_indices<H: Host>(
        &mut self,
        ix: &Indices,
        b: Batch,
        mem: &Memory<'_, H>,
    ) -> Option<()> {
        let mut push = |p: *const u8, len: u32| {
            // SAFETY: `fetch` gave `len` readable bytes.
            let run = unsafe { std::slice::from_raw_parts(p, len as usize) };
            let (refs, cuts) = (&mut self.refs, &mut self.cuts);
            if ix.wide {
                push_indices(run.as_chunks().0, ix, u32::from_be_bytes, refs, cuts);
            } else {
                let read = |i| u32::from(u16::from_be_bytes(i));
                push_indices(run.as_chunks().0, ix, read, refs, cuts);
            }
        };
        if let Some((r, p)) = ix.run(b).and_then(|r| Some((r, mem.fetch(r)?))) {
            push(p, r.len);
            return Some(());
        }
        // Not readable as one: an index at a time, up to one that is not there.
        let size = ix.size();
        for i in 0..b.count {
            let at = b.first.wrapping_add(i).wrapping_mul(size);
            let r = Range {
                offset: ix.array.offset.wrapping_add(at),
                len: size,
                ..ix.array
            };
            push(r.sound().then(|| mem.fetch(r)).flatten()?, size);
        }
        Some(())
    }
}

/// Runs of the vertex arrays one after another: no vertex comes twice, so there is none to share.
fn distinct(group: &Group) -> bool {
    let end = |b: &Batch| u64::from(b.first) + u64::from(b.count);
    group.indexed.is_empty()
        && (group.arrays.windows(2)).all(|w| u64::from(w[1].first) >= end(&w[0]))
        && group.arrays.last().is_none_or(|b| end(b) <= 1 << 32)
}
