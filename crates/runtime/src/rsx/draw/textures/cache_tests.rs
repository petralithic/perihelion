use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap};
use std::ffi::{c_int, c_void};

use super::ask::Ask;
use super::cache::{Bound, Textures};
use super::config::{Config, Device, Limits, MAX_ENTRIES};
use super::pack::{Answer, NoPack, Pack, Wanted};
use super::upload::Quality;
use crate::rsx::be_proxy::backend::{Backend, Enum};
use crate::rsx::dispatch::ffi::Texture;
use crate::rsx::draw::geometry::guest::Host;
use crate::rsx::draw::geometry::streams::Range;
use crate::rsx::draw::hash;

const PAGE: usize = 1 << 20;
const MAIN: u32 = 1;
/// The side of a texture of a byte a texel too large to be hashed whole in every frame.
const LARGE: u32 = 256;

/// Main memory whose IO pages lie in the host's in any order.
pub(super) struct Memory {
    pub bytes: Vec<u8>,
    pages: Vec<Option<usize>>,
    /// The name of a tile over all of it that moves no byte.
    pub tile: u64,
    /// A texture is stored in a multiple of this many bytes.
    unit: u32,
    arrangement: u32,
    /// None without a write watch.
    epoch: Option<u32>,
    /// Where in `bytes` something was written, and the epoch then.
    writes: Vec<(usize, u32)>,
    /// The first page's bytes give way to the last's when a texture is decoded: false until then.
    pub gives_way: Cell<Option<bool>>,
}

impl Memory {
    pub fn new(pages: &[Option<usize>], watch: bool) -> Self {
        Self {
            bytes: vec![0; pages.len() * PAGE],
            pages: pages.to_vec(),
            tile: 0,
            unit: 1,
            arrangement: 0,
            epoch: watch.then_some(1),
            writes: Vec::new(),
            gives_way: Cell::new(None),
        }
    }

    pub fn write(&mut self, at: usize, b: u8) {
        self.bytes[at] = b;
        if let Some(epoch) = &mut self.epoch {
            *epoch += 1;
            self.writes.push((at, *epoch));
        }
    }

    fn map(&mut self, page: usize, to: Option<usize>) {
        self.pages[page] = to;
        self.arrangement += 1;
    }
}

impl Host for Memory {
    fn ptr(&self, r: Range) -> Option<*const u8> {
        let mut page = (*self.pages.get(r.offset as usize / PAGE)?)?;
        if page == 0 && self.gives_way.get() == Some(true) {
            page = self.pages.len() - 1;
        }
        let at = page * PAGE + r.offset as usize % PAGE;
        (at + r.len as usize <= self.bytes.len()).then(|| self.bytes[at..].as_ptr())
    }
    fn tiled(&self, _: Range) -> bool {
        // Asked between the hash and the decode.
        self.gives_way.set(self.gives_way.get().map(|_| true));
        false
    }
    fn detile(&self, _: Range, _: &mut [u8]) {
        unreachable!("no tile")
    }
    fn stored(&self, r: Range) -> (Range, u64) {
        let len = r.len.next_multiple_of(self.unit);
        (Range { len, ..r }, self.tile)
    }
    fn arrangement(&self) -> u32 {
        self.arrangement
    }
    fn epoch(&self) -> Option<u32> {
        self.epoch
    }
    fn written_since(&self, p: *const u8, len: u32, epoch: u32) -> bool {
        let first = p.addr() - self.bytes.as_ptr().addr();
        let range = first..first + len as usize;
        self.writes
            .iter()
            .any(|(at, e)| *e > epoch && range.contains(at))
    }
}

#[derive(Default)]
struct State {
    made: u32,
    live: BTreeSet<u32>,
    failed: BTreeSet<u32>,
    /// The first byte of each upload, and where it went.
    uploads: Vec<(u32, u8)>,
    /// Creates give no handle.
    none: bool,
}

/// A backend that remembers what it was told.
#[derive(Default)]
struct Gpu(Box<RefCell<State>>);

fn state<'a>(user: *mut c_void) -> &'a RefCell<State> {
    // SAFETY: `Gpu::backend` set it, and the test keeps the `Gpu`.
    unsafe { &*user.cast::<RefCell<State>>() }
}

fn made(user: *mut c_void) -> u32 {
    let mut s = state(user).borrow_mut();
    if s.none {
        return 0;
    }
    s.made += 1;
    let handle = s.made;
    s.live.insert(handle);
    handle
}

unsafe extern "C" fn create(
    user: *mut c_void,
    _: Enum,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
) -> u32 {
    made(user)
}

unsafe extern "C" fn create_3d(
    user: *mut c_void,
    _: Enum,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
) -> u32 {
    made(user)
}

unsafe extern "C" fn upload(
    user: *mut c_void,
    handle: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    src: *const c_void,
    _: u32,
    _: u32,
) {
    // SAFETY: a level has at least one byte.
    let first = unsafe { *src.cast::<u8>() };
    state(user).borrow_mut().uploads.push((handle, first));
}

unsafe extern "C" fn upload_3d(
    user: *mut c_void,
    handle: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    src: *const c_void,
    _: u32,
) {
    // SAFETY: as above.
    unsafe { upload(user, handle, 0, 0, 0, 0, src, 0, 0) };
}

unsafe extern "C" fn release(user: *mut c_void, handle: u32) {
    let mut s = state(user).borrow_mut();
    assert!(s.live.remove(&handle), "{handle} released twice");
}

unsafe extern "C" fn has_failed(user: *mut c_void, handle: u32) -> c_int {
    state(user).borrow().failed.contains(&handle).into()
}

impl Gpu {
    fn backend(&self) -> Backend {
        Backend {
            user: (&raw const *self.0).cast_mut().cast(),
            texture_create: Some(create),
            texture_upload: Some(upload),
            texture_create_3d: Some(create_3d),
            texture_upload_3d: Some(upload_3d),
            texture_release: Some(release),
            texture_failed: Some(has_failed),
            ..Backend::EMPTY
        }
    }
    fn uploads(&self) -> Vec<(u32, u8)> {
        std::mem::take(&mut self.0.borrow_mut().uploads)
    }
    fn live(&self) -> Vec<u32> {
        self.0.borrow().live.iter().copied().collect()
    }
    /// The proxy hands out a handle first and learns of the failure later.
    fn fail(&self, handle: u32) {
        self.0.borrow_mut().failed.insert(handle);
    }
    fn refuse(&self, none: bool) {
        self.0.borrow_mut().none = none;
    }
}

/// A cache, its world and the frame.
struct World<P = NoPack> {
    all: Textures<P>,
    gpu: Gpu,
    mem: Memory,
    frame: u32,
}

pub(super) fn config(entries: usize, most: usize, bytes: u64) -> Config {
    Config {
        limits: Limits {
            entries,
            most,
            bytes,
            ceiling: 2 * bytes,
        },
        quality: Quality::High,
        hash_all: false,
    }
}

impl World {
    fn new(watch: bool) -> Self {
        Self::with(config(64, 64, 1 << 30), watch, NoPack)
    }
}

impl<P: Pack> World<P> {
    fn with(config: Config, watch: bool, pack: P) -> Self {
        Self {
            all: Textures::new(config, pack),
            gpu: Gpu::default(),
            mem: Memory::new(&[Some(0), Some(1), Some(2), Some(3)], watch),
            // Frames wrap.
            frame: u32::MAX - 20,
        }
    }
    fn get(&mut self, t: &Texture) -> Bound {
        let ask = Ask::fragment(t, true, true).unwrap();
        self.all
            .get(&ask, self.frame, &self.mem, &self.gpu.backend())
    }
    /// In the next frame.
    fn next(&mut self, t: &Texture) -> Bound {
        self.pass(1);
        self.get(t)
    }
    fn pass(&mut self, frames: u32) {
        self.frame = self.frame.wrapping_add(frames);
    }
    fn trim(&mut self, out_of_memory: bool) -> bool {
        self.all
            .trim(self.frame, out_of_memory, &self.gpu.backend())
    }
    fn poll(&mut self, most: usize) -> bool {
        self.all.poll(self.frame, most, &self.gpu.backend())
    }
    /// Frames until the texture is tried again, looked up in each.
    fn frames_to_a_try(&mut self, t: &Texture) -> u32 {
        let made = self.gpu.0.borrow().made;
        (1..5000)
            .find(|_| {
                self.next(t);
                self.gpu.0.borrow().made != made
            })
            .unwrap()
    }
}

/// Linear, of a byte a texel, at `offset`.
pub(super) fn square(offset: usize, side: u32) -> Texture {
    Texture {
        enabled: 1,
        location: MAIN,
        offset: offset as u32,
        format: 0xA1,
        dimension: 2,
        mipmaps: 1,
        width: side,
        height: side,
        depth: 1,
        remap: 0xAAE4,
        ..Texture::default()
    }
}

/// Swizzled, so not stacked.
fn volume(offset: usize) -> Texture {
    Texture {
        format: 0x81,
        dimension: 3,
        depth: 2,
        ..square(offset, 2)
    }
}

const fn bound(handle: u32, rebind: bool) -> Bound {
    Bound { handle, rebind }
}

#[test]
fn a_change_goes_into_the_image_there_is() {
    for watch in [true, false] {
        let mut w = World::new(watch);
        let t = square(0, 8);
        assert_eq!(w.get(&t), bound(1, false), "a new one changes no other");
        assert_eq!(w.next(&t), bound(1, false));
        assert_eq!(w.gpu.uploads(), [(1, 0)]);
        w.mem.write(0, 5);
        assert_eq!(w.get(&t), bound(1, false));
        assert_eq!(w.gpu.uploads(), [], "looked at once a frame");
        assert_eq!(w.next(&t), bound(1, false));
        assert_eq!(w.gpu.uploads(), [(1, 5)]);
        assert_eq!(w.all.totals().uploads, 2);
        assert_eq!(w.all.held(), (1, 64));
    }
}

/// Two draws of a frame with a copy over their texture between them: each samples what was there.
#[test]
fn a_copy_between_two_draws_is_seen_by_the_second() {
    for watch in [true, false] {
        let mut w = World::new(watch);
        let (t, other) = (square(0, 8), square(4096, 8));
        w.get(&t);
        w.get(&other);
        w.next(&t);
        w.gpu.uploads();
        w.mem.write(0, 5);
        let copy = |offset, len| Range {
            location: MAIN,
            offset,
            len,
        };
        assert!(!w.all.copied(copy(3 * 4096, 64)), "no texture is there");
        assert!(w.all.copied(copy(0, 4)));
        assert!(w.all.copied(copy(4, 4)));
        // Not over the image the first draw still waits to sample.
        assert_eq!(w.get(&t), bound(3, true));
        assert_eq!(w.gpu.uploads(), [(3, 5)]);
        assert_eq!(w.get(&t), bound(3, false), "once");
        assert_eq!(w.get(&other), bound(2, false));
        assert_eq!(w.gpu.uploads(), []);
        // The same bytes again.
        assert!(w.all.copied(copy(0, 64)));
        assert_eq!(w.get(&t), bound(3, false));
        assert_eq!(w.gpu.uploads(), []);
    }
}

/// The game writes over a texture while it is made, and later puts back what was there: the hash is
/// that of the image's again, the image isn't.
#[test]
fn a_texture_written_over_while_it_was_decoded_is_made_again() {
    for watch in [true, false] {
        let mut w = World::new(watch);
        let t = square(0, 8);
        w.mem.bytes[0] = 5;
        w.mem.bytes[3 * PAGE] = 9;
        w.mem.gives_way.set(Some(false));
        w.get(&t);
        assert_eq!(w.gpu.uploads(), [(1, 9)]);
        w.mem.gives_way.set(None);
        w.mem.write(0, 5);
        w.next(&t);
        assert_eq!(w.gpu.uploads(), [(1, 5)]);
        w.next(&t);
        assert_eq!(w.gpu.uploads(), [], "once");
    }
}

/// In the C the first of two units that name the same bytes with other levels or slices gave the
/// other its image, and with other levels the two made it again in turn.
#[test]
fn other_levels_or_slices_have_an_image_of_their_own() {
    let mut w = World::new(true);
    let one = Texture {
        format: 0x81,
        ..square(0, 2)
    };
    let two = Texture { mipmaps: 2, ..one };
    for _ in 0..3 {
        assert_eq!(w.next(&one).handle, 1);
        assert_eq!(w.get(&two).handle, 2);
        assert_eq!(w.get(&volume(0)).handle, 3);
    }
    assert_eq!(w.gpu.0.borrow().made, 3);
}

/// Without a watch a write a sample sees shows at once, any other within eight frames.
#[test]
fn small_writes_to_a_large_texture_show_in_time() {
    let mut w = World::new(false);
    let t = square(0, LARGE);
    w.get(&t);
    w.gpu.uploads();
    w.mem.write(2048, 1);
    w.next(&t);
    assert_eq!(w.gpu.uploads().len(), 1);
    w.mem.write(1000, 1);
    let mut shown = 0;
    for _ in 0..8 {
        w.next(&t);
        shown += w.gpu.uploads().len();
    }
    assert_eq!(shown, 1);

    w.all.config.hash_all = true;
    w.mem.write(1000, 2);
    w.next(&t);
    assert_eq!(w.gpu.uploads().len(), 1, "all bytes in every frame");
}

/// A tile rounds up the bytes a texture is stored in, which does not make it a large one.
#[test]
fn a_small_texture_under_a_tile_is_hashed_whole_in_every_frame() {
    let mut w = World::new(false);
    (w.mem.tile, w.mem.unit) = (1, 0x10000);
    let t = square(0, 128);
    w.get(&t);
    w.next(&t);
    w.gpu.uploads();
    for _ in 0..10 {
        // Between the bytes that are sampled.
        w.mem.write(100, w.mem.bytes[100] + 1);
        w.next(&t);
        assert_eq!(w.gpu.uploads().len(), 1);
    }
}

/// The hash of a texture that reaches past what is mapped is that of the bytes that follow in the
/// host's memory. When just those are mapped there it stays the same, but under a tile the picture
/// does not: what is not mapped read as zero.
#[test]
fn a_page_mapped_under_a_tile_shows_though_the_hash_is_the_same() {
    for (tile, uploads) in [(0, 0), (1, 1)] {
        for watch in [false, true] {
            let mut w = World::new(watch);
            w.mem.tile = tile;
            w.mem.map(1, None);
            let t = square(PAGE - 64, LARGE);
            assert_ne!(w.get(&t).handle, 0);
            w.gpu.uploads();
            w.mem.map(1, Some(1));
            w.next(&t);
            assert_eq!(w.gpu.uploads().len(), uploads);
            w.next(&t);
            assert_eq!(w.gpu.uploads().len(), 0);
        }
    }
}

#[test]
fn a_write_the_watch_missed_is_found() {
    let mut w = World::new(true);
    let t = square(0, 8);
    w.get(&t);
    w.gpu.uploads();
    w.mem.bytes[0] = 9;
    for _ in 0..511 {
        w.next(&t);
    }
    assert_eq!(w.gpu.uploads(), []);
    w.next(&t);
    assert_eq!(w.gpu.uploads(), [(1, 9)]);
}

/// The C saw no write, so the old picture stayed.
#[test]
fn another_page_or_tile_is_another_picture() {
    for watch in [true, false] {
        let mut w = World::new(watch);
        // A write no sample would see, so a hash of all bytes has to.
        let t = square(PAGE, LARGE);
        w.mem.bytes[2 * PAGE + 1000] = 1;
        w.get(&t);
        w.next(&t);
        w.gpu.uploads();
        w.mem.map(1, Some(2));
        w.next(&t);
        assert_eq!(w.gpu.uploads().len(), 1, "a page");
        w.mem.map(3, None);
        w.next(&t);
        assert_eq!(w.gpu.uploads().len(), 0, "a page of another texture");
        // The same bytes, whose order is another.
        w.mem.tile = 1;
        w.mem.arrangement += 1;
        w.next(&t);
        assert_eq!(w.gpu.uploads().len(), 1, "a tile");
        w.next(&t);
        assert_eq!(w.gpu.uploads().len(), 0);
    }
}

#[test]
fn a_texture_not_mapped_keeps_its_image_until_it_is() {
    let mut w = World::new(true);
    let t = square(PAGE, 8);
    w.get(&t);
    w.mem.map(1, None);
    assert_eq!(w.next(&t), bound(1, false));
    w.mem.bytes[2 * PAGE] = 3;
    w.mem.map(1, Some(2));
    w.gpu.uploads();
    assert_eq!(w.next(&t), bound(1, false));
    assert_eq!(w.gpu.uploads(), [(1, 3)]);

    // One that never had an image has it as soon as it is mapped. The C waited half a second.
    w.mem.map(3, None);
    let t = square(3 * PAGE, 8);
    assert_eq!(w.get(&t), bound(0, false));
    assert_eq!(w.next(&t), bound(0, false));
    w.mem.map(3, Some(3));
    assert_eq!(w.next(&t), bound(2, true));
}

#[test]
fn a_failed_image_is_tried_again_after_longer_and_longer() {
    let mut w = World::new(true);
    let t = square(0, 8);
    let first = w.get(&t).handle;
    w.gpu.fail(first);
    assert_eq!(w.next(&t), bound(0, true));
    assert_eq!(w.gpu.live(), [], "let go");
    assert_eq!(w.all.held(), (1, 0));
    for wait in [30, 60, 120, 240, 480, 960, 1920, 1920] {
        assert_eq!(w.frames_to_a_try(&t), wait);
        let handle = w.get(&t).handle;
        w.gpu.fail(handle);
        w.next(&t);
    }
}

/// `fails` never went back to 0 in the C.
#[test]
fn an_image_that_lived_ends_the_failures() {
    let mut w = World::new(true);
    let t = square(0, 8);
    for _ in 0..3 {
        let handle = w.get(&t).handle;
        w.gpu.fail(handle);
        w.next(&t);
        w.frames_to_a_try(&t);
    }
    for _ in 0..60 {
        w.next(&t);
    }
    let handle = w.get(&t).handle;
    assert_ne!(handle, 0);
    w.gpu.fail(handle);
    w.next(&t);
    assert_eq!(w.frames_to_a_try(&t), 30);
}

#[test]
fn four_retries_a_frame() {
    let mut w = World::new(true);
    w.gpu.refuse(true);
    let all: Vec<_> = (0..6).map(|i| square(i * 64, 8)).collect();
    for t in &all {
        assert_eq!(w.get(t), bound(0, false));
    }
    w.gpu.refuse(false);
    w.pass(30);
    let mut now = || all.iter().filter(|t| w.get(t).handle != 0).count();
    assert_eq!(now(), 4);
    assert_eq!(now(), 4);
    w.pass(1);
    assert_eq!(all.iter().filter(|t| w.get(t).handle != 0).count(), 6);
}

/// The C took the watch's epoch though the image could not be made anew, so the old picture stayed
/// until the next write. Only a volume's is made anew.
#[test]
fn a_volume_whose_new_image_failed_is_tried_again() {
    for watch in [true, false] {
        let mut w = World::new(watch);
        let t = volume(0);
        assert_eq!(w.get(&t).handle, 1);
        w.mem.write(0, 7);
        w.gpu.refuse(true);
        assert_eq!(w.next(&t), bound(1, false), "the old one stays");
        w.gpu.refuse(false);
        w.gpu.uploads();
        assert_eq!(w.frames_to_a_try(&t), 30);
        assert_eq!(w.gpu.uploads()[0], (2, 7));
        assert_eq!(w.gpu.live(), [2]);
    }
}

#[test]
fn another_quality_makes_another_image() {
    let mut w = World::new(true);
    let t = square(0, 8);
    w.get(&t);
    w.all.config.quality = Quality::Low;
    assert_eq!(w.next(&t), bound(1, false), "not before it changes");
    w.mem.write(0, 1);
    assert_eq!(w.next(&t), bound(2, true));
    assert_eq!(w.gpu.live(), [2]);
}

#[test]
fn a_full_cache_lets_the_oldest_go() {
    let mut w = World::with(config(2, 2, 1 << 30), true, NoPack);
    let [a, b, c] = [0, 64, 128].map(|at| square(at, 8));
    w.get(&a);
    w.get(&b);
    assert_eq!(w.get(&c), bound(0, false), "this frame uses both");
    w.next(&a);
    assert_eq!(w.get(&c), bound(3, true));
    assert_eq!(w.gpu.live(), [1, 3]);
    assert_eq!(w.get(&a), bound(1, false));
    assert_eq!(w.next(&b), bound(4, true));
    assert_eq!((w.all.totals().evicted, w.all.totals().remade), (2, 1));
}

/// In the C a new texture without an image was not kept when the cache was full, so every draw
/// hashed it and tried again; and the entry of a victim without an image stayed in the index.
#[test]
fn a_full_cache_with_failures() {
    let mut w = World::with(config(1, 1, 1 << 30), true, NoPack);
    let [a, b] = [0, 64].map(|at| square(at, 8));
    w.get(&a);
    w.gpu.refuse(true);
    assert_eq!(w.next(&b), bound(0, true));
    w.gpu.refuse(false);
    assert_eq!(w.get(&b), bound(0, false), "tried once");
    assert_eq!(w.gpu.live(), []);
    // The victim has no image now.
    assert_eq!(w.next(&a), bound(2, true));
    assert_eq!(w.all.held(), (1, 64));
    assert_eq!(w.next(&b), bound(3, true));
    assert_eq!(w.gpu.live(), [3]);
}

/// The C counted the frame up before it trimmed, so what the frame had just drawn could go.
#[test]
fn a_frames_end_trims_what_was_not_used_longest() {
    let mut w = World::with(config(64, 64, 640), true, NoPack);
    let all: Vec<_> = (0..11).map(|i| square(i * 64, 8)).collect();
    for t in &all[..10] {
        w.get(t);
    }
    assert!(!w.trim(false), "within the budget");
    w.pass(1);
    // The first two are used last.
    for t in [&all[10], &all[1], &all[0]] {
        w.get(t);
    }
    assert!(w.trim(false));
    // Nine tenths of the budget: nine textures.
    assert_eq!(w.gpu.live(), [1, 2, 5, 6, 7, 8, 9, 10, 11]);
    assert_eq!(w.all.held(), (9, 9 * 64));
    assert!(!w.trim(false));
    assert!(w.trim(true), "out of memory");
    assert_eq!(w.gpu.live(), [1, 2, 8, 9, 10, 11]);
    // What the frame used stays whatever the budget.
    w.all.config.limits.bytes = 1;
    assert!(w.trim(false));
    assert_eq!(w.gpu.live(), [1, 2, 11]);
    assert!(!w.trim(false));
    // Nine tenths of two is one. The C divided first, so all went.
    w.all.config.limits.bytes = 1 << 30;
    w.all.config.limits.most = 2;
    w.pass(1);
    assert!(w.trim(false));
    assert_eq!(w.gpu.live(), [1]);
}

/// Over its budget the C let go at a frame's end of what the frame drew with; now that stays, but
/// not without end.
#[test]
fn above_the_ceiling_what_the_frame_used_goes_too() {
    let mut w = World::with(config(64, 64, 640), true, NoPack);
    let all: Vec<_> = (0..24).map(|i| square(i * 64, 8)).collect();
    let room = |w: &mut World| w.all.make_room(w.frame, &w.gpu.backend());
    for t in &all[..20] {
        w.get(t);
        assert!(!room(&mut w), "up to twice the budget");
    }
    w.get(&all[0]);
    // A draw of four textures: all are bound together, above the ceiling.
    let draw: Vec<_> = all[20..].iter().map(|t| w.get(t)).collect();
    assert_eq!(draw, [21, 22, 23, 24].map(|h| bound(h, false)));
    assert_eq!(w.gpu.live().len(), 24);
    // Before the next one, down to nine tenths of the ceiling: 18. The first was used again.
    assert!(room(&mut w));
    let left: Vec<_> = [1].into_iter().chain(8..=24).collect();
    assert_eq!(w.gpu.live(), left);
    assert_eq!(w.all.held(), (18, 18 * 64));
    assert!(!room(&mut w));
    assert_eq!(
        w.get(&all[1]),
        bound(25, false),
        "made again in the same frame"
    );
}

#[test]
fn above_the_ceiling_what_the_frame_did_not_use_goes_first() {
    let mut w = World::with(config(64, 64, 640), true, NoPack);
    let all: Vec<_> = (0..21).map(|i| square(i * 64, 8)).collect();
    for t in &all[..20] {
        w.get(t);
    }
    w.pass(1);
    for t in [&all[0], &all[1], &all[20]] {
        w.get(t);
    }
    assert!(w.all.make_room(w.frame, &w.gpu.backend()));
    // Nine tenths of the budget, as at a frame's end.
    assert_eq!(w.gpu.live(), [1, 2, 15, 16, 17, 18, 19, 20, 21]);
}

#[test]
fn clear_lets_everything_go() {
    let mut w = World::new(true);
    for i in 0..3 {
        w.get(&square(i * 64, 8));
    }
    let gpu = w.gpu.backend();
    w.all.clear(&gpu);
    assert_eq!((w.gpu.live(), w.all.held()), (vec![], (0, 0)));
    assert_eq!(w.get(&square(0, 8)), bound(4, false), "in the same frame");
}

/// The C remembered 4,096 by their handle, so others had none, and never told the ray tracing's
/// table: a texture that got the handle of an old one bounced the old one's colour.
#[test]
fn a_handle_is_forgotten_with_its_image() {
    use crate::rsx::rt::material::{ph_rt_tex_material, ph_rt_tex_note};
    const HANDLE: u32 = 70_000;
    let mut w = World::new(true);
    w.gpu.0.borrow_mut().made = HANDLE - 1;
    let t = square(0, 8);
    assert_eq!(w.get(&t).handle, HANDLE);
    assert_eq!(
        w.all.name(HANDLE),
        hash::content(&[0; 64], hash::TEXTURE_SEED)
    );
    let red = [255u8, 0, 0, 255];
    // SAFETY: `red` is one row of four bytes.
    unsafe { ph_rt_tex_note(HANDLE, 1, 0x85, 1, 1, 3, red.as_ptr(), 1, 4, 1) };
    assert_ne!(ph_rt_tex_material(HANDLE), 0);
    let gpu = w.gpu.backend();
    w.all.clear(&gpu);
    assert_eq!((ph_rt_tex_material(HANDLE), w.all.name(HANDLE)), (0, 0));
}

/// A pack of images by key. An image is a handle of the test's backend.
#[derive(Default)]
struct Images {
    images: HashMap<u64, Answer>,
    asked: Vec<(u64, u32)>,
    released: Vec<u32>,
}

impl Pack for Images {
    fn asks(&self) -> bool {
        true
    }
    fn find(&mut self, be: &Backend, wanted: &Wanted<'_>) -> Answer {
        self.asked.push((wanted.key, wanted.levels));
        match self.images.get(&wanted.key) {
            Some(Answer::Image(_)) => Answer::Image(made(be.user)),
            Some(answer) => *answer,
            None => Answer::Nothing,
        }
    }
    fn released(&mut self, _: &Backend, handle: u32) {
        self.released.push(handle);
    }
}

const IMAGE: Answer = Answer::Image(0);

fn packed(images: &[(u64, Answer)]) -> World<Images> {
    let pack = Images {
        images: images.iter().copied().collect(),
        ..Images::default()
    };
    World::with(config(4096, 4096, 1 << 30), true, pack)
}

pub(super) fn key(bytes: &[u8]) -> u64 {
    hash::content(bytes, hash::TEXTURE_SEED)
}

#[test]
fn a_packs_image_is_drawn_until_the_bytes_change() {
    let mut w = packed(&[(key(&[0; 64]), IMAGE)]);
    let t = Texture {
        mipmaps: 3,
        ..square(0, 8)
    };
    let one = square(0, 8);
    w.get(&t);
    assert_eq!(w.all.pack().asked.pop().unwrap().1, 3);
    w.gpu.uploads();
    let theirs = w.get(&one).handle;
    assert_eq!(w.gpu.uploads(), [], "not the guest's");
    assert_eq!(w.all.pack().asked, [(key(&[0; 64]), 1)], "one key");
    assert_eq!(w.all.name(theirs), key(&[0; 64]));
    w.mem.write(0, 1);
    let ours = w.next(&one);
    assert!(ours.rebind && ours.handle != theirs, "not into the pack's");
    assert_eq!(w.all.pack().released, [theirs]);
    // Cubes and volumes are not asked for.
    w.all.pack().asked.clear();
    w.get(&volume(0));
    w.get(&Texture { cubemap: 1, ..one });
    assert_eq!(w.all.pack().asked, []);
}

/// A texture across IO pages that lie apart, whose key is another than the C's.
fn split() -> (World<Images>, Texture, [u64; 2]) {
    let mut w = packed(&[]);
    w.mem.map(1, Some(2));
    w.mem.map(2, Some(1));
    for (at, b) in w.mem.bytes.iter_mut().enumerate() {
        *b = (at / PAGE) as u8 + 1;
    }
    let mut b = [1; 64];
    b[32..].fill(3);
    let right = key(&b);
    b[32..].fill(2);
    (w, square(PAGE - 32, 8), [right, key(&b)])
}

#[test]
fn a_split_texture_is_found_by_the_key_the_c_had() {
    let (mut w, t, [right, old]) = split();
    assert_eq!(w.get(&t).handle, 1);
    assert_eq!(w.all.pack().asked, [(right, 1), (old, 1)]);
    assert_eq!(w.gpu.uploads(), [(1, 1)], "neither is in the pack");

    let (mut w, t, _) = split();
    w.all.pack().images.insert(old, IMAGE);
    w.get(&t);
    assert_eq!(w.gpu.uploads(), [], "the pack's");
}

#[test]
fn a_split_texture_is_first_asked_for_by_its_own_key() {
    let (mut w, t, [right, old]) = split();
    w.all.pack().images.insert(right, IMAGE);
    w.all.pack().images.insert(old, IMAGE);
    w.get(&t);
    assert_eq!(w.all.pack().asked, [(right, 1)]);
    assert_eq!(w.gpu.uploads(), []);

    // The old one can still be loading.
    let (mut w, t, [_, old]) = split();
    w.all.pack().images.insert(old, Answer::Later);
    assert_eq!(w.get(&t).handle, 1);
    w.all.pack().images.insert(old, IMAGE);
    assert!(w.poll(1));
    assert_eq!(w.next(&t), bound(2, false));
}

/// The C asked for the same image again, which failed again, without end.
#[test]
fn a_packs_image_that_failed_gives_way_to_the_guests() {
    let mut w = packed(&[(key(&[0; 64]), IMAGE)]);
    let t = square(0, 8);
    let theirs = w.get(&t).handle;
    w.gpu.fail(theirs);
    assert_eq!(w.next(&t), bound(2, true), "at once");
    assert_eq!(w.gpu.uploads(), [(2, 0)]);
    assert_eq!(w.all.pack().asked.len(), 1);
    w.mem.write(0, 1);
    w.next(&t);
    assert_eq!(w.all.pack().asked.len(), 2, "other bytes, asked again");
}

/// The C forgot those after the first 1,024.
#[test]
fn every_image_that_comes_late_is_drawn() {
    const N: usize = 1500;
    let mut w = packed(&[(key(&[0; 64]), Answer::Later)]);
    let all: Vec<_> = (0..N).map(|i| square(i * 64, 8)).collect();
    for t in &all {
        w.get(t);
    }
    assert!(!w.poll(16));
    assert_eq!(w.all.pack().asked.len(), N + 16);
    w.all.pack().images.insert(key(&[0; 64]), IMAGE);
    let frames = (0..).take_while(|_| w.poll(16)).count();
    assert_eq!(frames, N.div_ceil(16));
    assert_eq!(w.all.pack().asked.len(), N + 16 + N, "each once");
    assert_eq!(w.gpu.live().len(), N);
    assert_eq!(w.gpu.live()[0] as usize, N + 1, "the guest's are gone");
}

#[test]
fn a_late_image_is_only_for_the_texture_that_waits() {
    let zero = key(&[0; 64]);
    let mut w = packed(&[(zero, Answer::Later)]);
    let [a, b] = [0, 64].map(|at| square(at, 8));
    w.get(&a);
    w.get(&b);
    // One has other bytes now, one was let go.
    w.mem.write(0, 1);
    w.next(&a);
    w.all.config.limits.most = 1;
    w.trim(false);
    w.all.config.limits.most = 64;
    w.all.pack().images.insert(zero, IMAGE);
    w.all.pack().asked.clear();
    assert!(!w.poll(16));
    assert_eq!(w.all.pack().asked, []);
}

#[test]
fn limits() {
    let none = |_: &str| None;
    let mb = |device| Limits::new(none, device).bytes >> 20;
    assert_eq!(
        [0, 2000, 6144, 24576].map(|card| mb(Device::Desktop(card))),
        [1280, 1024, 1536, 2048]
    );
    let phone = |memory, expand| mb(Device::Phone { memory, expand });
    assert_eq!(
        [0, 9001, 9000, 7000, 5000, 3500].map(|m| phone(m, 1)),
        [640, 640, 512, 384, 256, 160]
    );
    assert_eq!((phone(9001, 5), phone(9001, 0)), (128, 640));
    let ceiling = |device| Limits::new(none, device).ceiling >> 20;
    assert_eq!(ceiling(Device::Desktop(4096)), 2048);
    let (memory, expand) = (3500, 1);
    assert_eq!(ceiling(Device::Phone { memory, expand }), 240);
    let l = Limits::new(none, Device::Desktop(0));
    assert_eq!(l.entries, MAX_ENTRIES as usize);
    assert_eq!(l.most, MAX_ENTRIES as usize / 8 * 7);

    let set = |tex: &'static str, count: &'static str| {
        let var = move |name: &str| match name {
            "RSX_ENG_TEX_MB" => Some(tex.to_owned()),
            "RSX_ENG_TEX_CAP" | "RSX_ENG_TEX_MAX" => Some(count.to_owned()),
            _ => None,
        };
        Limits::new(var, Device::Desktop(0))
    };
    let small = set("12 MB", "5");
    assert_eq!((small.bytes, small.entries, small.most), (12 << 20, 5, 5));
    assert_eq!(set("-1", "99999"), l);
    assert_eq!(set("x", "0"), l);
}
