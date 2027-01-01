//! Whole draws kept, through [`Geometry`] without blocks.

use super::super::table::{Entry, Table};
use super::super::{Config, Drawn, Geometry};
use super::*;

const POINTS: u32 = 1;

struct Game {
    geometry: Geometry,
    heap: Box<Heap>,
    layout: Layout,
    frame: u32,
    /// The backend draws from its heap.
    cached: bool,
}

/// A draw's corners and whether they came from the GPU.
type Corners = (Vec<f32>, bool);

impl Game {
    fn new(attributes: u32) -> Self {
        Self {
            geometry: Geometry::new(Config {
                caches: true,
                blocks: false,
                same: true,
                resets: true,
            }),
            heap: Box::default(),
            layout: Layout::new(attributes),
            frame: 0,
            cached: true,
        }
    }

    fn backend(&mut self) -> Backend {
        Backend {
            user: (&raw mut *self.heap).cast(),
            geom_upload: Some(upload),
            geom_release: Some(release),
            geom_failed: Some(failed),
            geom_reset: Some(reset),
            draw_cached: self.cached.then_some(cached as _),
            ..Backend::EMPTY
        }
    }

    fn get(&mut self, rsx: &Rsx, mem: &Memory, group: Group, primitive: u32) -> Drawn {
        let be = self.backend();
        self.geometry.group = group;
        let (g, l) = (&mut self.geometry, &self.layout);
        let triangles = primitive != POINTS;
        // SAFETY: `mem` gives pointers into its bytes; `be` is the test's.
        unsafe { g.get(rsx, l, primitive, triangles, self.frame, mem, &be) }.unwrap()
    }

    /// Slot `slot` of each corner, and whether it came from the GPU.
    fn corners(&self, d: &Drawn, slot: usize) -> (Vec<[f32; 4]>, bool) {
        let floats = self.layout.stride as usize / 4;
        let at = |v: &[f32], i: usize| v[i * floats + slot * 4..][..4].try_into().unwrap();
        let n = d.draw as usize;
        match d.source {
            Source::Memory { vertices, indices } => {
                let len = d.vertices as usize * floats;
                // SAFETY: the draw has so many vertices.
                let v = unsafe { std::slice::from_raw_parts(vertices.cast::<f32>(), len) };
                let index = |i| {
                    if indices.is_null() {
                        i
                    } else {
                        // SAFETY: and so many indices.
                        unsafe { *indices.add(i) as usize }
                    }
                };
                ((0..n).map(|i| at(v, index(i))).collect(), false)
            }
            Source::Whole { gpu, indexed } => {
                let (v, list) = (
                    &self.heap.uploads[gpu as usize - 1],
                    &self.heap.lists[gpu as usize - 1],
                );
                let index = |i| if indexed { list[i] as usize } else { i };
                ((0..n).map(|i| at(v, index(i))).collect(), true)
            }
            Source::Block { .. } => panic!("{d:?}"),
        }
    }

    fn drawn(&mut self, rsx: &Rsx, mem: &Memory, group: Group, primitive: u32) -> Corners {
        let d = self.get(rsx, mem, group, primitive);
        let (all, gpu) = self.corners(&d, 0);
        (all.into_iter().map(|c| c[0]).collect(), gpu)
    }

    /// Three indices, as a triangle.
    fn three(&mut self, rsx: &Rsx, mem: &Memory) -> Corners {
        self.drawn(rsx, mem, indexed(rsx, &[(0, 3)]), TRIANGLES)
    }

    /// `three` until it is kept.
    fn keep(&mut self, rsx: &Rsx, mem: &Memory) {
        let uploads = self.heap.uploads.len();
        for _ in 0..3 {
            assert!(!self.three(rsx, mem).1);
        }
        assert_eq!(self.heap.uploads.len(), uploads + 1);
    }
}

unsafe extern "C" fn cached(_: *mut c_void, _: c_int, _: u32, _: u32, _: u32, _: u32) {}

unsafe extern "C" fn reset(user: *mut c_void) {
    // SAFETY: `user` is the test's heap.
    let heap = unsafe { &mut *user.cast::<Heap>() };
    assert_eq!(heap.released.len(), heap.uploads.len(), "all given back");
    heap.resets += 1;
}

const FIRST: [f32; 3] = [0.0, 1.0, 2.0];

#[test]
fn a_draw_is_kept_the_third_time_until_it_is_written() {
    let (mut mem, rsx) = six();
    let mut g = Game::new(1);
    g.keep(&rsx, &mem);
    assert_eq!(g.three(&rsx, &mem), (FIRST.into(), true));
    // Its indices written with what they were.
    let at = mem.at(4096);
    (mem.watch, mem.written) = (Some((2, 2)), at..at + 6);
    assert_eq!(g.three(&rsx, &mem), (FIRST.into(), true));
    // With others.
    mem.put(4096, &5u16.to_be_bytes());
    mem.watch = Some((3, 3));
    assert_eq!(g.three(&rsx, &mem), (vec![5.0, 1.0, 2.0], false));
    // The vertices, too.
    mem.floats(256, &[0.0, 9.0]);
    (mem.watch, mem.written) = (Some((4, 4)), 0..usize::MAX);
    assert_eq!(g.three(&rsx, &mem), (vec![5.0, 9.0, 2.0], false));
    assert_eq!(g.heap.released, [1]);
    assert_eq!(g.geometry.held(), (0, 0));
    g.three(&rsx, &mem);
    assert_eq!(g.three(&rsx, &mem), (vec![5.0, 9.0, 2.0], true));
}

#[test]
fn points_and_runs_of_the_arrays_are_kept() {
    let (mem, rsx) = six();
    let mut g = Game::new(1);
    let runs = || {
        let mut group = arrays(&rsx, 1, 2);
        group.draw_arrays(5, 1);
        group
    };
    let all = vec![1.0, 2.0, 5.0];
    for kept in [false, false, false, true] {
        assert_eq!(g.drawn(&rsx, &mem, runs(), POINTS), (all.clone(), kept));
    }
    // The same vertices as a triangle are another draw, as are others of them.
    assert_eq!(g.drawn(&rsx, &mem, runs(), TRIANGLES), (all, false));
    let others = arrays(&rsx, 1, 3);
    assert_eq!(
        g.drawn(&rsx, &mem, others, POINTS),
        (vec![1.0, 2.0, 3.0], false)
    );
}

/// Five vertices in order are one triangle.
#[test]
fn vertices_that_make_no_triangle_are_not_uploaded() {
    let (mem, rsx) = six();
    let mut g = Game::new(1);
    for kept in [false, false, false, true] {
        let drawn = g.drawn(&rsx, &mem, arrays(&rsx, 0, 5), TRIANGLES);
        assert_eq!(drawn, (FIRST.into(), kept));
    }
    assert_eq!(g.heap.uploads[0].len(), 3 * 4, "a float4 each");
}

/// The C knew a draw by its registers and batches. Immediate vertices are in neither, so a group
/// was drawn with the vertices of an earlier one that ended with the same registers.
#[test]
fn immediate_vertices_are_not_known_by_registers() {
    let (mem, mut rsx) = six();
    let mut g = Game::new(1);
    for first in [1.0f32, 1.0, 1.0, 7.0] {
        let mut group = Group::default();
        group.begin(&rsx);
        for x in [first, 2.0, 3.0] {
            set(&mut rsx, 0x1C00, x.to_bits());
            group.immediate_vertex(&rsx);
        }
        let drawn = g.drawn(&rsx, &mem, group, TRIANGLES);
        assert_eq!(drawn, (vec![first, 2.0, 3.0], false));
    }
}

/// Another megabyte behind an IO page is another array, though nothing was written since.
#[test]
fn a_remapped_page_makes_the_draw_again() {
    let (mut mem, rsx) = six();
    let mut g = Game::new(1);
    g.keep(&rsx, &mem);
    mem.arrangement = 1;
    assert!(g.three(&rsx, &mem).1, "another page was mapped");
    let mut other = Memory::new(2);
    other.bytes.clone_from(&mem.bytes);
    other.floats(256, &[7.0]);
    other.arrangement = 2;
    assert_eq!(g.three(&rsx, &other), (vec![7.0, 1.0, 2.0], false));
}

/// A colour never written is white; one written as zeros is not.
#[test]
fn a_colour_written_as_zeros_is_another_draw() {
    let (mem, mut rsx) = six();
    let mut g = Game::new(1 | 1 << 3);
    g.keep(&rsx, &mem);
    let mut colour = |rsx: &Rsx| {
        let d = g.get(rsx, &mem, indexed(rsx, &[(0, 3)]), TRIANGLES);
        let (all, gpu) = g.corners(&d, 1);
        (all[0], gpu)
    };
    assert_eq!(colour(&rsx), ([1.0; 4], true));
    for i in 0..4 {
        set(&mut rsx, 0x1C30 + i * 4, 0);
    }
    assert_eq!(colour(&rsx), ([0.0, 0.0, 0.0, 1.0], false));
}

/// A tile bound over a kept draw's indices, and one that was there from the start.
#[test]
fn tiled_indices_are_read_in_order_and_not_kept() {
    let (mut mem, rsx) = six();
    let mut g = Game::new(1);
    g.keep(&rsx, &mem);
    let tiled = |mem: &Memory, first: u16| {
        for i in 0..3 {
            mem.put((4096 + usize::from(i) * 2) ^ 64, &(first + i).to_be_bytes());
        }
    };
    tiled(&mem, 3);
    mem.tiles = Some((4096, 8192));
    mem.arrangement = 1;
    assert_eq!(g.three(&rsx, &mem), (vec![3.0, 4.0, 5.0], false));
    for g in [&mut g, &mut Game::new(1)] {
        for first in [3, 3, 3, 3, 2] {
            tiled(&mem, first);
            let first = f32::from(first);
            let corners = vec![first, first + 1.0, first + 2.0];
            assert_eq!(g.three(&rsx, &mem), (corners, false));
        }
    }
}

/// The C hashed a draw's bytes after it had converted them: bytes that went back to what they were
/// in between kept the other picture for good.
#[test]
fn bytes_that_change_while_a_draw_is_made_are_not_kept() {
    // A vertex, and two indices the other way round, which name the same vertices.
    let writes = [
        (256, 0f32.to_be_bytes(), 9f32.to_be_bytes()),
        (4098, [0, 1, 0, 2], [0, 2, 0, 1]),
    ];
    for (offset, was, other) in writes {
        for calls in 1..=24 {
            let (mut mem, rsx) = six();
            let mut g = Game::new(1);
            g.three(&rsx, &mem);
            g.three(&rsx, &mem);
            mem.put(offset, &other);
            mem.watch = Some((2, 2));
            mem.soon.replace(Some((calls, offset, was.to_vec())));
            g.three(&rsx, &mem);
            mem.soon.take();
            mem.put(offset, &was);
            mem.watch = Some((3, 3));
            for _ in 0..4 {
                let drawn = g.three(&rsx, &mem).0;
                assert_eq!(drawn, FIRST, "offset {offset}, call {calls}");
            }
        }
    }
}

/// The C kept such a draw twice, and gave back one.
#[test]
fn a_kept_draw_whose_bytes_change_back_while_it_is_made_is_kept_once() {
    for calls in 1..=24 {
        let (mut mem, rsx) = six();
        let mut g = Game::new(1);
        g.keep(&rsx, &mem);
        mem.floats(256, &[9.0]);
        mem.watch = Some((2, 2));
        let was = 0f32.to_be_bytes().to_vec();
        mem.soon.replace(Some((calls, 256, was)));
        g.three(&rsx, &mem);
        mem.soon.take();
        mem.floats(256, &[0.0]);
        mem.watch = Some((3, 3));
        for _ in 0..4 {
            assert_eq!(g.three(&rsx, &mem).0, FIRST, "call {calls}");
        }
        assert_eq!(g.geometry.held().0, 256, "call {calls}");
        let be = g.backend();
        g.geometry.clear(&be);
        let all: Vec<u32> = (1..=g.heap.uploads.len() as u32).collect();
        assert_eq!(g.heap.released, all, "call {calls}");
    }
}

/// Indices that go on in an IO page which lies elsewhere. The C read straight on.
#[test]
fn indices_across_io_pages_are_not_kept() {
    let (mut mem, mut rsx) = six();
    set(&mut rsx, M_IDXBUF_OFFSET, PAGE as u32 - 2);
    let mut g = Game::new(1);
    for (epoch, last) in [(1, 2u16), (2, 2), (3, 2), (4, 2), (5, 4)] {
        for i in 0..3u16 {
            let index = if i == 2 { last } else { i };
            mem.put(PAGE - 2 + usize::from(i) * 2, &index.to_be_bytes());
        }
        mem.watch = Some((epoch, epoch));
        let corners = vec![0.0, 1.0, f32::from(last)];
        assert_eq!(g.three(&rsx, &mem), (corners, false));
    }
    assert!(g.heap.uploads.is_empty());
}

/// The C uploaded these and then never drew them from the GPU.
#[test]
fn a_backend_that_draws_nothing_from_its_heap_gets_nothing_in_it() {
    let (mut mem, rsx) = six();
    let mut g = Game::new(1);
    g.cached = false;
    for _ in 0..5 {
        assert_eq!(g.three(&rsx, &mem), (FIRST.into(), false));
    }
    assert!(g.heap.uploads.is_empty());
    assert_eq!(g.geometry.held().0, 256, "kept in memory");
    mem.floats(256, &[9.0]);
    mem.watch = Some((2, 2));
    assert_eq!(g.three(&rsx, &mem), (vec![9.0, 1.0, 2.0], false));
    assert_eq!(g.geometry.held().0, 0);
}

#[test]
fn a_dead_draw_is_kept_again_at_once() {
    let (mem, rsx) = six();
    let mut g = Game::new(1);
    g.keep(&rsx, &mem);
    g.heap.dead = 1;
    assert_eq!(g.three(&rsx, &mem), (FIRST.into(), false));
    assert_eq!(g.three(&rsx, &mem), (FIRST.into(), true));
    assert_eq!((g.heap.uploads.len(), &g.heap.released[..]), (2, &[1][..]));
}

#[test]
fn without_a_watch_a_draw_is_compared_once_a_frame() {
    let (mut mem, rsx) = six();
    mem.watch = None;
    let mut g = Game::new(1);
    g.keep(&rsx, &mem);
    g.frame = 1;
    assert_eq!(g.three(&rsx, &mem), (FIRST.into(), true));
    mem.floats(256, &[9.0]);
    g.frame = 2;
    assert_eq!(g.three(&rsx, &mem), (vec![9.0, 1.0, 2.0], false));
}

/// Full, the cache lets go of what no draw used for 300 frames. The frame of the last look for it
/// outlived a reset in the C: until frames, which count from 0 again, had passed it, nothing went
/// and nothing new was kept.
#[test]
fn a_full_cache_makes_room_also_after_frames_start_again() {
    let (mem, mut rsx) = six();
    let mut g = Game::new(1);
    g.geometry.kept.as_mut().unwrap().budget = 256;
    let mut keeps = |g: &mut Game, frame: u32, vertices: u32| {
        set(&mut rsx, M_VTXBUF_OFFSET, 1 << 31 | vertices);
        g.frame = frame;
        for _ in 0..3 {
            g.three(&rsx, &mem);
        }
        g.three(&rsx, &mem).1
    };
    assert!(keeps(&mut g, 2000, 256));
    assert!(!keeps(&mut g, 2300, 260), "the first is not idle yet");
    assert!(keeps(&mut g, 2400, 260));
    assert_eq!(g.heap.released, [1]);
    let be = g.backend();
    g.geometry.clear(&be);
    assert!(keeps(&mut g, 10, 256));
    assert!(keeps(&mut g, 400, 260));
    assert_eq!(g.heap.released, [1, 2, 3]);
}

#[test]
fn all_is_given_back_once() {
    let (mem, rsx) = six();
    let mut g = Game::new(1);
    g.keep(&rsx, &mem);
    let be = g.backend();
    g.geometry.reset(0, "test", &be);
    assert_eq!((&g.heap.released[..], g.heap.resets), (&[1][..], 1));
    assert_eq!(g.geometry.held(), (0, 0));
    g.keep(&rsx, &mem);
    g.geometry.clear(&be);
    g.geometry.clear(&be);
    assert_eq!((&g.heap.released[..], g.heap.resets), (&[1, 2][..], 1));
}

#[derive(Debug, Default, PartialEq)]
struct Rank(u32);
// SAFETY: an integer.
unsafe impl Entry for Rank {}

#[test]
fn a_full_set_gives_up_its_lowest() {
    let mut t = Table::<Rank, 8>::default();
    let key = |i: u64| 3 << 32 | i;
    for (i, rank) in [(1, 40), (2, 20), (3, 30), (4, 50)] {
        let at = t.place(key(i), |r| r.0);
        assert_eq!(t.take(at), None, "an empty place while there is one");
        t.put(at, key(i), Rank(rank));
    }
    let at = t.place(key(5), |r| r.0);
    assert_eq!(t.take(at), Some(Rank(20)));
    assert_eq!((t.find(key(2)), t.iter().count()), (None, 3));
    assert_eq!(t.find(key(4)).map(|at| &t[at]), Some(&Rank(50)));
}
