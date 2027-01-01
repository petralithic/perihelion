mod kept;
mod levels;

use super::blocks::Blocks;
use super::build::{Builder, Built, Dropped};
use super::group::{Batch, Group};
use super::guest::Host;
use super::heap::Use;
use super::streams::{Range, Streams};
use super::{Ask, List, Source};
use crate::rsx::be_proxy::backend::Backend;
use crate::rsx::dispatch::Rsx;
use crate::rsx::vertex_fetch::Layout;
use std::cell::{Cell, RefCell};
use std::ffi::{c_int, c_void};

const PAGE: usize = 1 << 20;
const M_VTXBUF_OFFSET: u32 = 0x1680;
const M_VERTEX_DATA_BASE: u32 = 0x1738;
const M_VTXFMT: u32 = 0x1740;
const M_IDXBUF_OFFSET: u32 = 0x181C;
const M_IDXBUF_FORMAT: u32 = 0x1820;
const M_RESTART_INDEX_ENABLE: u32 = 0x1DAC;
const M_RESTART_INDEX: u32 = 0x1DB0;
const MAIN: u32 = 1;
const TRIANGLES: u32 = 5;
const STRIP: u32 = 6;

/// Main memory whose IO pages lie apart in the host's, in reverse order. Local memory is not
/// mapped.
struct Memory {
    bytes: Vec<Cell<u8>>,
    pages: usize,
    /// Where every byte lies 64 away from where the RSX sees it.
    tiles: Option<(usize, usize)>,
    /// The write watch: its epoch, and the last one anything was written in.
    watch: Option<(u32, u32)>,
    /// The only bytes the write was to, if it was not to all: where in `bytes`.
    written: std::ops::Range<usize>,
    arrangement: u32,
    /// Bytes to write in the middle of a draw, at an offset, after so many more pointers were asked
    /// for.
    soon: RefCell<Option<(u32, usize, Vec<u8>)>>,
}

impl Memory {
    fn new(pages: usize) -> Self {
        Self {
            bytes: vec![Cell::new(0); pages * PAGE],
            pages,
            tiles: None,
            watch: Some((1, 0)),
            written: 0..usize::MAX,
            arrangement: 0,
            soon: RefCell::default(),
        }
    }

    const fn at(&self, offset: usize) -> usize {
        (self.pages - 1 - offset / PAGE) * PAGE + offset % PAGE
    }

    fn put(&self, offset: usize, bytes: &[u8]) {
        for (i, b) in bytes.iter().enumerate() {
            self.bytes[self.at(offset + i)].set(*b);
        }
    }

    /// One float a vertex, 4 bytes apart.
    fn floats(&self, offset: usize, values: &[f32]) {
        for (i, v) in values.iter().enumerate() {
            self.put(offset + i * 4, &v.to_be_bytes());
        }
    }
}

impl Host for Memory {
    fn ptr(&self, r: Range) -> Option<*const u8> {
        let now = self.soon.borrow_mut().take_if(|(left, ..)| {
            *left = left.saturating_sub(1);
            *left == 0
        });
        if let Some((_, offset, bytes)) = now {
            self.put(offset, &bytes);
        }
        let end = r.offset as usize + r.len as usize;
        (r.location == MAIN && end <= self.pages * PAGE)
            .then(|| self.bytes[self.at(r.offset as usize)..].as_ptr().cast())
    }

    fn tiled(&self, r: Range) -> bool {
        let (first, end) = (r.offset as usize, r.offset as usize + r.len as usize);
        self.tiles.is_some_and(|(a, b)| first < b && a < end)
    }

    fn detile(&self, r: Range, out: &mut [u8]) {
        for (at, b) in (r.offset as usize..).zip(out) {
            *b = self.bytes[self.at(at ^ 64)].get();
        }
    }

    fn arrangement(&self) -> u32 {
        self.arrangement
    }

    fn epoch(&self) -> Option<u32> {
        self.watch.map(|(now, _)| now)
    }

    fn written_since(&self, p: *const u8, len: u32, epoch: u32) -> bool {
        let first = p.addr() - self.bytes.as_ptr().addr();
        let there = first < self.written.end && self.written.start < first + len as usize;
        self.watch.is_none_or(|(_, at)| at > epoch && there)
    }
}

fn set(rsx: &mut Rsx, method: u32, value: u32) {
    let i = (method >> 2) as usize;
    rsx.regs[i] = value;
    rsx.seen[i] += 1;
}

/// Attribute 0 is one float a vertex, from `vertices` in main memory; 16-bit indices from
/// `indices`.
fn rsx(vertices: u32, indices: u32) -> Box<Rsx> {
    let mut rsx = Box::<Rsx>::new_uninit();
    // SAFETY: `init` fills all of it.
    let mut rsx = unsafe {
        Rsx::init(rsx.as_mut_ptr(), None);
        rsx.assume_init()
    };
    set(&mut rsx, M_VTXFMT, 2 | 1 << 4 | 4 << 8);
    set(&mut rsx, M_VTXBUF_OFFSET, 1 << 31 | vertices);
    set(&mut rsx, M_IDXBUF_OFFSET, indices);
    set(&mut rsx, M_IDXBUF_FORMAT, 1 << 4 | MAIN);
    rsx
}

struct Drawn {
    built: Built,
    /// Attribute 0's x of each uploaded vertex.
    x: Vec<f32>,
    indices: Vec<u32>,
}

fn build(rsx: &Rsx, group: &Group, primitive: u32, mem: &Memory) -> Result<Drawn, Dropped> {
    let mut b = Builder::default();
    // SAFETY: `mem` gives pointers into its bytes.
    let built = unsafe { b.build(rsx, group, &Layout::new(1), primitive, true, mem, |_| ()) }?;
    let x = |v: &[u8; 16]| f32::from_ne_bytes([v[0], v[1], v[2], v[3]]);
    Ok(Drawn {
        built,
        x: b.vertices().as_chunks().0.iter().map(x).collect(),
        indices: b.indices().to_vec(),
    })
}

fn indexed(rsx: &Rsx, batches: &[(u32, u32)]) -> Group {
    let mut g = Group::default();
    g.begin(rsx);
    for &(first, count) in batches {
        g.draw_indices(first, count);
    }
    g
}

fn arrays(rsx: &Rsx, first: u32, count: u32) -> Group {
    let mut g = Group::default();
    g.begin(rsx);
    g.draw_arrays(first, count);
    g
}

#[test]
fn batches_that_go_on_are_one() {
    let rsx = rsx(0, 0);
    let g = indexed(&rsx, &[(0, 256), (256, 256), (512, 9), (600, 3), (603, 0)]);
    let batch = |first, count| Batch { first, count };
    assert_eq!(g.indexed, [batch(0, 521), batch(600, 3)]);
    assert!(g.drawable(&rsx));
    let g = indexed(&rsx, &[(u32::MAX - 3, 4), (0, 4)]);
    assert_eq!(g.indexed.len(), 2, "the numbers do not go round");
}

/// Two pages the RSX sees side by side may lie anywhere in memory; the C read straight on past
/// the first.
#[test]
fn vertices_and_indices_across_io_pages() {
    let mem = Memory::new(4);
    let (vertices, indices) = (PAGE - 8, 2 * PAGE - 4);
    mem.floats(vertices, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    for i in 0..6u16 {
        mem.put(indices + usize::from(i) * 2, &(5 - i).to_be_bytes());
    }
    let mut rsx = rsx(vertices as u32, indices as u32);
    let d = build(&rsx, &indexed(&rsx, &[(0, 6)]), TRIANGLES, &mem).unwrap();
    assert_eq!(d.x, [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]);
    assert!(d.built.ranges.is_none(), "a copy is not kept");
    // Within a page there is nothing to copy.
    set(&mut rsx, M_VTXBUF_OFFSET, 1 << 31 | 64);
    let d = build(&rsx, &arrays(&rsx, 0, 3), TRIANGLES, &mem).unwrap();
    assert_eq!(d.built.ranges.unwrap().as_slice().len(), 1);
}

#[test]
fn a_tiled_array_is_read_in_order_and_not_kept() {
    let mut mem = Memory::new(1);
    mem.tiles = Some((0, 2 * PAGE));
    mem.floats(64, &[1.0, 2.0, 3.0]);
    let rsx = rsx(0, 0);
    let d = build(&rsx, &arrays(&rsx, 0, 3), TRIANGLES, &mem).unwrap();
    assert_eq!(d.x, [1.0, 2.0, 3.0]);
    assert!(d.built.ranges.is_none());
}

#[test]
fn a_restart_index_cuts_and_repeats_share_a_vertex() {
    let mem = Memory::new(1);
    mem.floats(0, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    for (i, x) in [1u16, 2, 3, 0xFFFF, 3, 2, 4, 5].into_iter().enumerate() {
        mem.put(4096 + i * 2, &x.to_be_bytes());
    }
    let mut rsx = rsx(0, 4096);
    set(&mut rsx, M_RESTART_INDEX_ENABLE, 1);
    set(&mut rsx, M_RESTART_INDEX, 0xFFFF);
    let d = build(&rsx, &indexed(&rsx, &[(0, 5), (5, 3)]), STRIP, &mem).unwrap();
    assert_eq!(d.x, [1.0, 2.0, 3.0, 4.0, 5.0]);
    let corners: Vec<f32> = d.indices.iter().map(|&i| d.x[i as usize]).collect();
    assert_eq!(corners[..3], [1.0, 2.0, 3.0]);
    assert_eq!(corners.len(), 9, "no triangle across the cut");
    assert!(corners[3..].iter().all(|&x| x >= 2.0));
}

/// Base and array offset wrap at a location's 2^28 bytes, for the fetch and for the range the
/// cache watches; the C watched other memory than was read.
#[test]
fn the_range_wraps_as_the_fetch_does() {
    let mem = Memory::new(1);
    mem.floats(256, &[1.0, 2.0, 3.0]);
    let mut rsx = rsx(0x0FFF_FF00, 0);
    set(&mut rsx, M_VERTEX_DATA_BASE, 512);
    let d = build(&rsx, &arrays(&rsx, 0, 3), TRIANGLES, &mem).unwrap();
    assert_eq!(d.x, [1.0, 2.0, 3.0]);
    let read = Range {
        location: MAIN,
        offset: 256,
        len: 12,
    };
    assert_eq!(d.built.ranges.unwrap().as_slice(), [read]);
}

#[test]
fn what_cannot_be_read_is_not_drawn() {
    let mem = Memory::new(1);
    let mut rsx = rsx(0, 0);
    let draw = |rsx: &Rsx, first, count| {
        build(rsx, &indexed(rsx, &[(first, count)]), TRIANGLES, &mem).map(|d| d.built.draw)
    };
    assert_eq!(draw(&rsx, 0, 3).ok(), Some(3));
    assert_eq!(draw(&rsx, 0, 2).err(), Some(Dropped::Nothing));
    assert_eq!(draw(&rsx, 0, 0).err(), Some(Dropped::NoVertices));
    let end = PAGE as u32 / 2;
    let past = draw(&rsx, end - 3, 6).err();
    assert_eq!(past, Some(Dropped::NoVertices));
    // Attribute 0 has no data.
    set(&mut rsx, M_VTXBUF_OFFSET, 0);
    assert_eq!(draw(&rsx, 0, 3).err(), Some(Dropped::NoVertices));
}

/// A backend that keeps what is uploaded, by handle from 1.
#[derive(Default)]
struct Heap {
    uploads: Vec<Vec<f32>>,
    lists: Vec<Vec<u32>>,
    resets: u32,
    released: Vec<u32>,
    dead: u32,
}

unsafe extern "C" fn upload(
    user: *mut c_void,
    p: *const c_void,
    n: u32,
    list: *const u32,
    list_bytes: u32,
) -> u32 {
    // SAFETY: `user` is the test's heap and `p` holds `n` bytes.
    let (heap, v) = unsafe {
        let v = std::slice::from_raw_parts(p.cast::<u8>(), n as usize);
        (&mut *user.cast::<Heap>(), v)
    };
    let xs = v.as_chunks::<4>().0.iter().map(|&b| f32::from_ne_bytes(b));
    heap.uploads.push(xs.collect());
    heap.lists.push(if list.is_null() {
        Vec::new()
    } else {
        // SAFETY: `list` holds `list_bytes` bytes.
        unsafe { std::slice::from_raw_parts(list, list_bytes as usize / 4) }.to_vec()
    });
    heap.uploads.len() as u32
}

unsafe extern "C" fn release(user: *mut c_void, gpu: u32) {
    // SAFETY: `user` is the test's heap.
    unsafe { &mut *user.cast::<Heap>() }.released.push(gpu);
}

unsafe extern "C" fn failed(user: *mut c_void, gpu: u32) -> c_int {
    // SAFETY: `user` is the test's heap.
    c_int::from(unsafe { &*user.cast::<Heap>() }.dead == gpu)
}

unsafe extern "C" fn vi(
    _: *mut c_void,
    _: c_int,
    _: u32,
    _: u32,
    _: u32,
    _: *const u32,
    _: u32,
    _: c_int,
) {
}
unsafe extern "C" fn vi16(_: *mut c_void, _: u32, _: u32, _: u32, _: *const u8, _: u32, _: c_int) {}

/// Blocks over a [`Heap`].
struct Fixture {
    heap: Box<Heap>,
    blocks: Blocks,
    builder: Builder,
    layout: Layout,
    frame: u32,
}

impl Fixture {
    fn new(attributes: u32) -> Self {
        Self {
            heap: Box::default(),
            blocks: Blocks::default(),
            builder: Builder::default(),
            layout: Layout::new(attributes),
            frame: 0,
        }
    }

    fn backend(&mut self) -> Backend {
        Backend {
            user: (&raw mut *self.heap).cast(),
            geom_upload: Some(upload),
            geom_release: Some(release),
            geom_failed: Some(failed),
            draw_cached_vi: Some(vi),
            draw_cached_vi16: Some(vi16),
            ..Backend::EMPTY
        }
    }

    /// The first `count` indices as triangles, from the block. None when no block serves it.
    fn drawn(&mut self, be: &Backend, rsx: &Rsx, mem: &Memory, count: u32) -> Option<super::Drawn> {
        let ask = Ask {
            rsx,
            group: &indexed(rsx, &[(0, count)]),
            layout: &self.layout,
            primitive: TRIANGLES,
            triangles: true,
            frame: self.frame,
            host: mem,
            be,
        };
        let streams = Streams::new(rsx, &self.layout);
        let (blocks, b) = (&mut self.blocks, &mut self.builder);
        // SAFETY: `mem` gives pointers into its bytes; `be` is the test's.
        Some(unsafe { blocks.draw(b, &ask, &streams) }?.unwrap())
    }

    /// [`Self::drawn`]: each corner's first attribute's x.
    fn draw(&mut self, rsx: &Rsx, mem: &Memory, count: u32) -> Option<Vec<f32>> {
        let be = self.backend();
        let d = self.drawn(&be, rsx, mem, count)?;
        let Source::Block { gpu, base, indices } = d.source else {
            panic!("{d:?}");
        };
        let vertices = &self.heap.uploads[gpu as usize - 1];
        let slots = self.layout.stride as usize / 4;
        let index = |i: usize| match indices {
            // SAFETY: `draw` indices are there.
            List::Elements(p) => unsafe { *p.add(i) },
            // SAFETY: the same.
            List::Guest(p, _) => {
                u32::from(u16::from_be_bytes(unsafe { *p.cast::<[u8; 2]>().add(i) }))
            }
        };
        let corner = |i| vertices[index(i).wrapping_add_signed(base) as usize * slots];
        Some((0..d.draw as usize).map(corner).collect())
    }
}

/// Six floats at 256, and indices 0 to 5 at 4096.
fn six() -> (Memory, Box<Rsx>) {
    let mem = Memory::new(2);
    mem.floats(256, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    for i in 0..6u16 {
        mem.put(4096 + usize::from(i) * 2, &i.to_be_bytes());
    }
    (mem, rsx(256, 4096))
}

#[test]
fn a_block_is_kept_until_written_or_lost() {
    let (mut mem, rsx) = six();
    let mut k = Fixture::new(1);
    assert_eq!(k.draw(&rsx, &mem, 3).unwrap(), [0.0, 1.0, 2.0]);
    assert_eq!(k.draw(&rsx, &mem, 3).unwrap(), [0.0, 1.0, 2.0]);
    assert_eq!(k.heap.uploads.len(), 1);
    k.draw(&rsx, &mem, 6).unwrap();
    assert_eq!(k.heap.uploads.len(), 2, "grown");
    mem.floats(256, &[9.0]);
    mem.watch = Some((2, 2));
    assert_eq!(k.draw(&rsx, &mem, 3).unwrap(), [9.0, 1.0, 2.0]);
    k.heap.dead = 3;
    assert_eq!(k.draw(&rsx, &mem, 3).unwrap(), [9.0, 1.0, 2.0]);
    assert_eq!(k.heap.uploads.len(), 4, "a dead block is made again");
}

/// The watch sees pages: from the second write on, a block whose own bytes stayed is kept.
#[test]
fn a_write_beside_a_block_leaves_it() {
    let (mut mem, rsx) = six();
    let mut k = Fixture::new(1);
    let mut draw = |mem: &Memory| (k.draw(&rsx, mem, 6).unwrap()[0], k.heap.uploads.len());
    assert_eq!(draw(&mem), (0.0, 1));
    mem.watch = Some((2, 2));
    assert_eq!(draw(&mem), (0.0, 2), "its bytes were not known yet");
    mem.watch = Some((3, 3));
    assert_eq!(draw(&mem), (0.0, 2));
    mem.floats(256, &[9.0]);
    mem.watch = Some((4, 4));
    assert_eq!(draw(&mem), (9.0, 3), "written after it was kept");
    mem.floats(256, &[0.0]);
    mem.watch = Some((5, 5));
    assert_eq!(draw(&mem), (0.0, 4), "only the last bytes count");
    k.blocks.always = true;
    mem.watch = Some((6, 6));
    k.draw(&rsx, &mem, 6).unwrap();
    assert_eq!(k.heap.uploads.len(), 5, "switched off");
}

#[test]
fn without_a_watch_the_bytes_are_compared_once_a_frame() {
    let (mut mem, rsx) = six();
    mem.watch = None;
    let mut k = Fixture::new(1);
    k.draw(&rsx, &mem, 6).unwrap();
    k.frame = 1;
    k.draw(&rsx, &mem, 6).unwrap();
    assert_eq!(k.heap.uploads.len(), 1);
    mem.floats(256, &[9.0]);
    k.frame = 2;
    assert_eq!(k.draw(&rsx, &mem, 3).unwrap(), [9.0, 1.0, 2.0]);
}

/// With its modulo bit, frequency 1 reads element 0 for every vertex.
#[test]
fn a_divided_array_has_no_block() {
    let (mem, mut rsx) = six();
    set(&mut rsx, M_VTXFMT, 2 | 1 << 4 | 4 << 8 | 1 << 16);
    assert!(Fixture::new(1).draw(&rsx, &mem, 3).is_some());
    set(&mut rsx, 0x1FC0, 1);
    assert!(Fixture::new(1).draw(&rsx, &mem, 3).is_none());
}

/// A colour never written is white; one written as zeros is not.
#[test]
fn a_colour_written_as_zeros_is_another_block() {
    let (mem, mut rsx) = six();
    let mut k = Fixture::new(1 | 1 << 3);
    k.draw(&rsx, &mem, 3).unwrap();
    for i in 0..4 {
        set(&mut rsx, 0x1C30 + i * 4, 0);
    }
    k.draw(&rsx, &mem, 3).unwrap();
    let colour = |i: usize| k.heap.uploads[i][4..8].to_vec();
    assert_eq!(k.heap.uploads.len(), 2);
    assert_eq!(colour(0), [1.0; 4]);
    assert_eq!(colour(1), [0.0, 0.0, 0.0, 1.0]);
}

#[test]
fn blocks_are_counted_once_and_all_given_back() {
    let (mut mem, rsx) = six();
    let mut k = Fixture::new(1);
    k.draw(&rsx, &mem, 6).unwrap();
    let held = k.blocks.held();
    mem.watch = Some((2, 2));
    k.draw(&rsx, &mem, 6).unwrap();
    assert_eq!(k.blocks.held(), held);
    let held = Use {
        held,
        cold: 0,
        hot: held,
    };
    assert_eq!(k.blocks.in_use(Use::default(), k.frame), held);
    let be = k.backend();
    k.blocks.clear(&be);
    assert_eq!(k.heap.released, [1, 2]);
    assert_eq!(k.blocks.held(), 0);
}

#[test]
fn blocks_read_only_what_lies_in_order() {
    let (mut mem, mut rsx) = six();
    // Base and offset wrap at 2^28, as in the fetch.
    set(&mut rsx, M_VERTEX_DATA_BASE, 512);
    set(&mut rsx, M_VTXBUF_OFFSET, 1 << 31 | 0x0FFF_FF00);
    assert_eq!(
        Fixture::new(1).draw(&rsx, &mem, 3).unwrap(),
        [0.0, 1.0, 2.0]
    );
    // Across IO pages that lie apart, and under a tile: not from a block.
    set(&mut rsx, M_VERTEX_DATA_BASE, 0);
    set(&mut rsx, M_VTXBUF_OFFSET, 1 << 31 | (PAGE as u32 - 8));
    assert!(Fixture::new(1).draw(&rsx, &mem, 6).is_none());
    set(&mut rsx, M_VTXBUF_OFFSET, 1 << 31 | 256);
    mem.tiles = Some((0, 2 * PAGE));
    assert!(Fixture::new(1).draw(&rsx, &mem, 6).is_none());
}

/// Another megabyte behind an IO page is another array, though nothing was written since.
#[test]
fn a_remapped_page_makes_the_block_again() {
    let (mut mem, rsx) = six();
    let mut k = Fixture::new(1);
    assert_eq!(k.draw(&rsx, &mem, 3).unwrap(), [0.0, 1.0, 2.0]);
    mem.arrangement = 1;
    k.draw(&rsx, &mem, 3).unwrap();
    assert_eq!(k.heap.uploads.len(), 1, "another page was mapped");
    let mut other = Memory::new(2);
    other.bytes.clone_from(&mem.bytes);
    other.floats(256, &[7.0]);
    other.arrangement = 2;
    assert_eq!(k.draw(&rsx, &other, 3).unwrap(), [7.0, 1.0, 2.0]);
}

/// Indices in tiled memory are read through the tiling, and their bounds are not kept.
#[test]
fn tiled_indices_are_read_in_order() {
    let mut mem = Memory::new(2);
    mem.floats(256, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    // Where the tiling finds them, and others where they would lie without it.
    for i in 0..3u16 {
        let at = 4096 + usize::from(i) * 2;
        mem.put(at ^ 64, &(i + 3).to_be_bytes());
        mem.put(at, &i.to_be_bytes());
    }
    mem.tiles = Some((4096, 8192));
    let mut k = Fixture::new(1);
    let rsx = rsx(256, 4096);
    assert_eq!(k.draw(&rsx, &mem, 3).unwrap(), [3.0, 4.0, 5.0]);
    for i in 0..3u16 {
        mem.put((4096 + usize::from(i) * 2) ^ 64, &(2 - i).to_be_bytes());
    }
    assert_eq!(k.draw(&rsx, &mem, 3).unwrap(), [2.0, 1.0, 0.0]);
}

/// What was found unwritten in an epoch says nothing of the elements beside or between.
#[test]
fn only_the_elements_looked_at_are_clean() {
    let mut mem = Memory::new(2);
    mem.floats(256, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    // Triangles at 4096, 16 bytes apart.
    for (n, list) in [[0, 3, 6], [0, 1, 1], [5, 6, 6], [3, 3, 3], [1, 2, 2]]
        .into_iter()
        .enumerate()
    {
        for (i, x) in list.into_iter().enumerate() {
            mem.put(4096 + n * 16 + i * 2, &u16::to_be_bytes(x));
        }
    }
    let mut rsx = rsx(256, 4096);
    let mut k = Fixture::new(1);
    let mut draw = |mem: &Memory, triangle: u32| {
        set(&mut rsx, M_IDXBUF_OFFSET, 4096 + triangle * 16);
        let x = k.draw(&rsx, mem, 3).unwrap();
        (x, k.heap.uploads.len())
    };
    let write = |mem: &mut Memory, epoch: u32, element: usize, x: f32| {
        mem.floats(256 + element * 4, &[x]);
        let at = mem.at(256 + element * 4);
        (mem.watch, mem.written) = (Some((epoch, epoch)), at..at + 4);
    };
    assert_eq!(draw(&mem, 0), (vec![0.0, 3.0, 6.0], 1));
    write(&mut mem, 2, 3, 30.0);
    assert_eq!(draw(&mem, 1), (vec![0.0, 1.0, 1.0], 1));
    assert_eq!(draw(&mem, 2), (vec![5.0, 6.0, 6.0], 1));
    assert_eq!(draw(&mem, 3), (vec![30.0; 3], 2), "between the two");
    write(&mut mem, 3, 2, 20.0);
    assert_eq!(draw(&mem, 1), (vec![0.0, 1.0, 1.0], 2));
    assert_eq!(draw(&mem, 4), (vec![1.0, 20.0, 20.0], 3), "beside it");
}

/// An element is 20 bits: a base index that carries past them comes round to the first ones.
#[test]
fn a_base_index_carries_round() {
    let (mem, mut rsx) = six();
    for (i, x) in [2u16, 3, 4].into_iter().enumerate() {
        mem.put(4096 + i * 2, &x.to_be_bytes());
    }
    set(&mut rsx, 0x173C, 0xF_FFFE);
    let x = Fixture::new(1).draw(&rsx, &mem, 3).unwrap();
    assert_eq!(x, [0.0, 1.0, 2.0]);
}

/// What [`sent16`] was given: a list's name, and its bytes unless it had them.
type Sent = (u32, Option<Vec<u8>>);

unsafe extern "C" fn sent16(
    user: *mut c_void,
    _: u32,
    _: u32,
    _: u32,
    from: *const u8,
    n: u32,
    _: c_int,
    list: u32,
) -> *const u8 {
    // SAFETY: `user` is the test's list, and `from` null or `n` indices.
    unsafe {
        let bytes = (!from.is_null()).then(|| std::slice::from_raw_parts(from, n as usize * 2));
        (*user.cast::<Vec<Sent>>()).push((list, bytes.map(Into::into)));
    }
    std::ptr::null()
}

/// Draws `count` indices; the draw is dropped before it is issued unless `issued`.
fn list_of(k: &mut Fixture, rsx: &Rsx, mem: &Memory, count: u32, issued: bool) -> Option<Sent> {
    let mut be = k.backend();
    be.draw_cached_kept16 = Some(sent16);
    let d = k.drawn(&be, rsx, mem, count)?;
    let mut sent: Vec<Sent> = Vec::new();
    be.user = (&raw mut sent).cast();
    if issued {
        // SAFETY: the last answer, for `sent16` alone.
        unsafe { d.issue(&be, 4, k.layout.stride, Some(k.blocks.lists())) };
    }
    sent.pop()
}

/// A list goes to the backend once a frame, and again as soon as anything about it may differ.
#[test]
fn a_list_drawn_again_is_only_named() {
    let (mut mem, rsx) = six();
    let mut k = Fixture::new(1);
    let bytes = |first: u8| Some(vec![0, first, 0, 1, 0, 2]);
    assert_eq!(
        list_of(&mut k, &rsx, &mem, 3, false),
        None,
        "a dropped draw"
    );
    let (a, sent) = list_of(&mut k, &rsx, &mem, 3, true).unwrap();
    assert_eq!(sent, bytes(0), "nothing was sent for the dropped one");
    assert_eq!(list_of(&mut k, &rsx, &mem, 3, true), Some((a, None)));
    // Another length is another list.
    let (b, sent) = list_of(&mut k, &rsx, &mem, 6, true).unwrap();
    assert!(b != a && sent.is_some());
    // The game writes it in place, in the same frame.
    mem.put(4096, &5u16.to_be_bytes());
    mem.watch = Some((2, 2));
    let (c, sent) = list_of(&mut k, &rsx, &mem, 3, true).unwrap();
    assert!(c != a && sent == bytes(5));
    assert_eq!(list_of(&mut k, &rsx, &mem, 3, true), Some((c, None)));
    // The next frame, with nothing written.
    k.frame = 1;
    let (d, sent) = list_of(&mut k, &rsx, &mem, 3, true).unwrap();
    assert!(d >> 16 != c >> 16 && sent == bytes(5));
    // The backend begins anew.
    let be = k.backend();
    k.blocks.clear(&be);
    let (e, sent) = list_of(&mut k, &rsx, &mem, 3, true).unwrap();
    assert!(e >> 16 != d >> 16 && sent == bytes(5));
    // Without the watch nothing says a list stayed: it goes with each draw.
    mem.watch = None;
    assert_eq!(list_of(&mut k, &rsx, &mem, 3, true), None);
}
