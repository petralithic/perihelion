//! Over a GPU that knows every image it gave out: one used or given back after it went, or never
//! given back, fails the test.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::ffi::{c_int, c_void};

use super::*;
use crate::rsx::dispatch::ffi::Surface;
use crate::rsx::draw::coherence::BE_FP16;
use crate::rsx::draw::coherence::BE_RGBA8;
use crate::rsx::draw::textures::config::Device;
use crate::rsx::tiling::Guest;

const LOCAL: u32 = 0;
const PAGE: usize = 4096;
const IO: usize = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Colour,
    Depth,
    Copy,
}

#[derive(Default)]
struct Gpu {
    next: u32,
    live: BTreeMap<u32, (Kind, u32, u32)>,
    blits: Vec<(u32, u32)>,
    writes: Vec<(u32, [u32; 4], Vec<u8>)>,
    readbacks: u32,
    draws: u32,
    fails: bool,
}

impl Gpu {
    fn make(&mut self, kind: Kind, w: u32, h: u32) -> u32 {
        if self.fails {
            return 0;
        }
        self.next += 1;
        self.live.insert(self.next, (kind, w, h));
        self.next
    }

    fn release(&mut self, kind: Kind, handle: u32) {
        let was = self.live.remove(&handle);
        assert_eq!(was.map(|i| i.0), Some(kind), "release of {handle}");
    }

    fn count(&self, kind: Kind) -> usize {
        self.live.values().filter(|i| i.0 == kind).count()
    }
}

fn gpu<'a>(user: *mut c_void) -> std::cell::RefMut<'a, Gpu> {
    // SAFETY: `table` made it of a `Gpu` that outlives the test's calls.
    unsafe { &*user.cast::<RefCell<Gpu>>() }.borrow_mut()
}

unsafe extern "C" fn colour(
    u: *mut c_void,
    _: Enum,
    w: u32,
    h: u32,
    _: *const c_void,
    _: u32,
) -> u32 {
    gpu(u).make(Kind::Colour, w, h)
}
unsafe extern "C" fn colour_release(u: *mut c_void, i: u32) {
    gpu(u).release(Kind::Colour, i);
}
unsafe extern "C" fn depth(u: *mut c_void, w: u32, h: u32) -> u32 {
    gpu(u).make(Kind::Depth, w, h)
}
unsafe extern "C" fn depth_release(u: *mut c_void, i: u32) {
    gpu(u).release(Kind::Depth, i);
}
unsafe extern "C" fn texture_release(u: *mut c_void, i: u32) {
    gpu(u).release(Kind::Copy, i);
}
unsafe extern "C" fn snapshot(u: *mut c_void, i: u32, w: u32, h: u32) -> u32 {
    let mut gpu = gpu(u);
    assert!(gpu.live.contains_key(&i));
    gpu.make(Kind::Copy, w, h)
}
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn blit(
    u: *mut c_void,
    from: u32,
    sx: u32,
    sy: u32,
    sw: u32,
    sh: u32,
    to: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
) -> c_int {
    let mut gpu = gpu(u);
    let (a, b) = (gpu.live[&from], gpu.live[&to]);
    assert_eq!(a.0, b.0);
    assert!(x + w <= b.1 && y + h <= b.2, "{x},{y} {w}x{h} of {b:?}");
    // Past the source's edges the backends refuse it.
    if gpu.fails || sx + sw > a.1 || sy + sh > a.2 {
        return 0;
    }
    gpu.blits.push((from, to));
    1
}
/// Every byte of an image is its handle.
unsafe extern "C" fn readback(
    u: *mut c_void,
    i: u32,
    _: u32,
    _: u32,
    _: u32,
    h: u32,
    out: *mut c_void,
    row: u32,
) -> c_int {
    let mut gpu = gpu(u);
    assert!(gpu.live.contains_key(&i));
    gpu.readbacks += 1;
    // SAFETY: the engine's `h` rows of `row` bytes.
    unsafe { out.write_bytes(u8::try_from(i).unwrap(), (row * h) as usize) };
    0
}
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn write(
    u: *mut c_void,
    i: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    px: *const c_void,
    row: u32,
) {
    // SAFETY: the engine's `h` rows of `row` bytes.
    let px = unsafe { std::slice::from_raw_parts(px.cast::<u8>(), (row * h) as usize) };
    gpu(u).writes.push((i, [x, y, w, h], px.to_vec()));
}

macro_rules! nothing {
    ($($name:ident($($t:ty),*);)*) => { $(unsafe extern "C" fn $name(_: *mut c_void, $(_: $t),*) {})* };
}
nothing! {
    bind_targets(*const u32, u32, u32);
    bind_one(u32);
    bind_block(*const c_void, u32);
    bind_textures(*const u32, *const crate::rsx::be_proxy::backend::SamplerDesc, u32);
    viewport(f32, f32, f32, f32);
    scissor(u32, u32, u32, u32);
}
unsafe extern "C" fn draw(
    u: *mut c_void,
    _: Enum,
    _: *const c_void,
    _: u32,
    _: u32,
    _: *const u32,
    _: u32,
) {
    gpu(u).draws += 1;
}

fn table(gpu: &RefCell<Gpu>) -> Backend {
    Backend {
        user: std::ptr::from_ref(gpu).cast_mut().cast(),
        color_target_create: Some(colour),
        color_target_release: Some(colour_release),
        color_target_write: Some(write),
        depth_target_create: Some(depth),
        depth_target_release: Some(depth_release),
        depth_snapshot: Some(snapshot),
        color_snapshot: Some(snapshot),
        texture_release: Some(texture_release),
        blit: Some(blit),
        readback: Some(readback),
        bind_targets: Some(bind_targets),
        bind_pipeline: Some(bind_one),
        bind_vs_constants: Some(bind_block),
        bind_ps_constants: Some(bind_block),
        bind_textures: Some(bind_textures),
        bind_vertex_textures: Some(bind_textures),
        set_viewport: Some(viewport),
        set_scissor: Some(scissor),
        set_stencil_ref: Some(bind_one),
        draw: Some(draw),
        ..Backend::EMPTY
    }
}

/// Guest memory of 4 MB whose main IO pages lie in the reverse order.
struct Mem {
    bytes: Vec<u8>,
    epoch: Cell<Option<u32>>,
    /// What was written, and in which epoch, by the game or not.
    wrote: RefCell<Vec<(std::ops::Range<usize>, u32, bool)>>,
    /// What the game wrote and no check has met yet: the first to ask about it stamps it.
    pending: RefCell<Vec<std::ops::Range<usize>>>,
    asks: bool,
    armed: Cell<u32>,
}

impl Mem {
    fn new() -> Self {
        Self {
            bytes: vec![0; 4 * IO + PAGE],
            epoch: Cell::new(Some(1)),
            wrote: RefCell::default(),
            pending: RefCell::default(),
            asks: false,
            armed: Cell::new(0),
        }
    }

    fn base(&self) -> usize {
        self.bytes.as_ptr().align_offset(PAGE)
    }

    const fn place(location: u32, offset: u32) -> usize {
        let offset = offset as usize;
        if location == MAIN {
            ((3 - offset / IO) * IO) + offset % IO
        } else {
            offset
        }
    }

    fn game_writes(&mut self, location: u32, offset: u32, len: usize) {
        let at = Self::place(location, offset);
        self.stamp(at..at + len);
        self.fill(at, len);
    }

    /// As [`Self::game_writes`], to memory nothing has asked about yet.
    fn game_writes_unseen(&mut self, location: u32, offset: u32, len: usize) {
        let at = Self::place(location, offset);
        self.pending.get_mut().push(at..at + len);
        self.fill(at, len);
    }

    fn stamp(&self, bytes: std::ops::Range<usize>) {
        self.epoch.set(self.epoch.get().map(|e| e + 1));
        let epoch = self.epoch.get().unwrap_or(0);
        self.wrote.borrow_mut().push((bytes, epoch, true));
    }

    fn fill(&mut self, at: usize, len: usize) {
        let base = self.base();
        self.bytes[base + at..][..len].fill(0xAB);
    }

    fn at(&self, location: u32, offset: u32, n: usize) -> &[u8] {
        &self.bytes[self.base() + Self::place(location, offset)..][..n]
    }

    fn since(&self, p: *const u8, len: u32, epoch: u32, all: bool) -> bool {
        let at = p.addr() - self.bytes.as_ptr().addr() - self.base();
        let pages = at / PAGE * PAGE..(at + len as usize).next_multiple_of(PAGE);
        let met = |r: &std::ops::Range<usize>| r.start < pages.end && pages.start < r.end;
        let old: Vec<_> = self
            .pending
            .borrow_mut()
            .extract_if(.., |r| met(r))
            .collect();
        old.into_iter().for_each(|r| self.stamp(r));
        self.wrote
            .borrow()
            .iter()
            .any(|(r, e, game)| *e > epoch && (*game || all) && met(r))
    }
}

impl Guest for Mem {
    fn ptr(&mut self, location: u32, offset: u32, len: u32) -> Option<*mut u8> {
        let at = Self::place(location, offset);
        let base = self.base();
        (at + len as usize <= 4 * IO).then(|| self.bytes[base + at..].as_mut_ptr())
    }
}

impl Memory for Mem {
    fn page_size(&self) -> usize {
        PAGE
    }
    fn written_since(&self, p: *const u8, len: u32, epoch: u32) -> bool {
        self.epoch.get().is_some() && !self.asks && self.since(p, len, epoch, false)
    }
    fn own_write(&mut self, _: *mut u8, _: u32, _: bool) {}
}

impl Watch for Mem {
    fn epoch(&self) -> Option<u32> {
        self.epoch.get()
    }
    fn watches_when_asked(&self) -> bool {
        self.asks
    }
    fn touched_since(&self, p: *const u8, len: u32, epoch: u32) -> bool {
        self.armed.set(self.armed.get() + 1);
        self.since(p, len, epoch, true)
    }
    fn game_touched_since(&self, p: *const u8, len: u32, epoch: u32) -> bool {
        self.since(p, len, epoch, false)
    }
}

struct Rig {
    held: Held,
    gpu: Box<RefCell<Gpu>>,
    mem: Mem,
    frame: u32,
    scales: Scales,
}

impl Rig {
    fn new() -> Self {
        Self::with(|_| {})
    }

    fn with(change: impl FnOnce(&mut Config)) -> Self {
        let mut config = Config::new(|_| None, Device::Desktop(8192), [1280, 720], 1.0);
        change(&mut config);
        Self {
            held: Held::new(config),
            gpu: Box::default(),
            mem: Mem::new(),
            frame: 1,
            scales: Scales {
                scene: 1.0,
                x: 1.0,
                y: 1.0,
                shown: 1.0,
                picture: [1280, 720],
                shadow: 0.0,
                depth_bytes: 4,
            },
        }
    }

    fn run<T>(&mut self, f: impl FnOnce(&mut Held, &mut World<'_, Mem>) -> T) -> T {
        let be = table(&self.gpu);
        let mut world = World {
            be: &be,
            mem: &mut self.mem,
            frame: self.frame,
            scales: self.scales,
            tight: false,
            argb_as_rgba: true,
        };
        f(&mut self.held, &mut world)
    }

    /// A target of `w` x `h` as a draw binds it, linear A8R8G8B8.
    fn bind(&mut self, location: u32, offset: u32, w: u32, h: u32) -> usize {
        self.bind_as(location, offset, w, h, 1)
    }

    fn bind_as(&mut self, location: u32, offset: u32, w: u32, h: u32, raster: u32) -> usize {
        let s = Surface {
            color_format: 8,
            raster_type: raster,
            clip_w: w,
            clip_h: h,
            color_offset: [offset; 4],
            color_pitch: [w * 4; 4],
            color_location: [location; 4],
            color_target: 1,
            ..Surface::default()
        };
        let (slots, n) = self.run(|h, w| h.targets(w, &s, s.extent(), 0x101));
        assert_eq!(n, 1);
        slots[0]
    }

    fn wrote(&mut self, slot: usize) {
        self.run(|h, w| h.wrote_colour(w, &[slot], true));
    }

    fn drawn(&mut self, location: u32, offset: u32, w: u32, h: u32) -> usize {
        let slot = self.bind(location, offset, w, h);
        self.wrote(slot);
        slot
    }

    fn depth(&mut self, offset: u32, w: u32, h: u32) -> usize {
        let slot = self
            .run(|held, world| held.depth_for(world, [LOCAL, offset], [w, h], [w, h], 4))
            .unwrap();
        self.run(|held, world| held.wrote_depth(world, slot, w * 4));
        slot
    }

    fn end(&mut self, pressure: bool) -> Usage {
        self.frame += 1;
        self.run(|h, w| h.end_frame(w, pressure))
    }

    fn frames(&mut self, n: u32) {
        for _ in 0..n {
            self.end(false);
        }
    }

    fn colour_slot(&self, offset: u32) -> Option<usize> {
        self.held.find(LOCAL, offset, None)
    }

    fn blit(&mut self, from: [u32; 5], to: [u32; 5]) -> bool {
        let side = |[offset, x, y, w, h]: [u32; 5]| Side {
            location: LOCAL,
            offset,
            pitch: 0,
            x,
            y,
            w,
            h,
        };
        let copy = Copy {
            from: side(from),
            to: side(to),
        };
        self.run(|h, w| h.blit(w, copy))
    }

    /// At the end nothing is left on the GPU but the snapshots, which are the backend's.
    fn done(mut self) {
        self.run(|h, w| h.clear(w.be));
        let gpu = self.gpu.borrow();
        assert_eq!((gpu.count(Kind::Colour), gpu.count(Kind::Depth)), (0, 0));
    }
}

#[test]
fn a_target_is_its_address_size_and_format() {
    let mut r = Rig::new();
    let mask = r.drawn(LOCAL, 0x10_0000, 960, 704);
    let bloom = r.drawn(LOCAL, 0x10_0000, 240, 176);
    assert_ne!(mask, bloom);
    assert_eq!(r.bind(LOCAL, 0x10_0000, 960, 704), mask);
    let find = |r: &Rig, size: Option<[u32; 2]>| {
        let sought = size.map(|size| Sought { size, pitch: 0 });
        r.held.find(LOCAL, 0x10_0000, sought)
    };
    assert_eq!(find(&r, Some([960, 704])), Some(mask), "by size");
    assert_eq!(find(&r, Some([5, 5])), Some(bloom), "else the newest");
    assert_eq!(find(&r, None), Some(bloom));
    r.wrote(mask);
    assert_eq!(find(&r, None), Some(mask));
    assert!(!r.held.alone(mask));
    r.done();
}

/// Into the Nexus: the bloom drawn over an old copy of the scene, and read at the copy's size.
#[test]
fn a_reader_gets_the_image_whose_rows_lie_as_it_says() {
    let mut r = Rig::new();
    let at = |r: &Rig, size, pitch| r.held.find(LOCAL, 0, Some(Sought { size, pitch }));
    let copy = r.drawn(LOCAL, 0, 320, 180);
    r.held.colour[copy].pitch = 640;
    let size = [320, 180];
    assert_eq!(at(&r, size, 1280), Some(copy), "with no other");
    let bloom = r.drawn(LOCAL, 0, 320, 192);
    assert_eq!(at(&r, size, 1280), Some(bloom));
    assert_eq!(at(&r, size, 640), Some(copy));
    assert_eq!(at(&r, size, 0), Some(copy), "swizzled: no pitch to go by");
    // Neither is laid out so: its size decides.
    assert_eq!(at(&r, size, 2560), Some(copy));
    // The copy is made again: it is what the memory holds.
    r.wrote(copy);
    assert_eq!(at(&r, size, 1280), Some(copy));
    // A later pass of another size over an image of the right pitch and size, as before.
    let own = r.drawn(LOCAL, 0, 320, 192);
    r.drawn(LOCAL, 0, 80, 48);
    assert_eq!((own, at(&r, [320, 192], 1280)), (bloom, Some(own)));
    r.done();
}

#[test]
fn a_display_shows_what_was_written_last() {
    const FRONT: u32 = 0x10_0000;
    let mut r = Rig::new();
    let front = |r: &Rig| r.held.front(LOCAL, FRONT, [1280, 720]);
    assert_eq!(front(&r), None);
    let black = r.drawn(LOCAL, FRONT, 1280, 720);
    let frame = r.drawn(LOCAL, FRONT, 1280, 704);
    assert_eq!(front(&r), Some(frame), "16 rows short, and newer");
    r.drawn(LOCAL, FRONT, 320, 176);
    r.drawn(LOCAL, FRONT, 1280, 176);
    assert_eq!(front(&r), Some(frame), "not a step of a post process");
    r.wrote(black);
    assert_eq!(front(&r), Some(black));
    r.done();
    // With nothing else a small one is better than none.
    let mut r = Rig::new();
    let small = r.drawn(LOCAL, FRONT, 640, 352);
    assert_eq!(r.held.front(LOCAL, FRONT, [1280, 720]), Some(small));
    r.done();
}

#[test]
fn a_target_never_written_is_not_one_to_sample() {
    let mut r = Rig::new();
    let slot = r.bind(LOCAL, 0, 64, 64);
    assert_eq!(r.held.last_written(LOCAL, 0), None);
    assert_eq!(r.held.last_drawn(LOCAL, 0), 0);
    // A clear writes it, but is not a draw.
    r.run(|h, w| h.wrote_colour(w, &[slot], false));
    assert_eq!(r.held.last_written(LOCAL, 0), Some(slot));
    assert_eq!(r.held.last_drawn(LOCAL, 0), 0);
    assert!(r.held.alone(slot));
    r.done();
}

#[test]
fn a_target_the_game_wrote_over_is_stale_from_the_next_look_on() {
    let mut r = Rig::new();
    let slot = r.drawn(LOCAL, 0x1_0000, 64, 64);
    assert!(!r.run(|h, w| h.colour_stale(w, slot)));
    r.mem.game_writes(LOCAL, 0x1_1000, 8);
    assert!(!r.run(|h, w| h.colour_stale(w, slot)), "once a frame");
    r.end(false);
    assert!(r.run(|h, w| h.colour_stale(w, slot)));
    r.done();
}

/// Into the Nexus blacks its light buffer at boot and next reads it minutes later. What it had put
/// into that memory before was stamped at that read, and shown as static.
#[test]
fn what_the_game_wrote_before_a_draw_is_never_newer_than_it() {
    let mut r = Rig::new();
    r.mem.game_writes_unseen(MAIN, 0x1_0000, 0x4000);
    r.mem.game_writes_unseen(LOCAL, 0x2_0000, 0x4000);
    let c = r.drawn(MAIN, 0x1_0000, 64, 64);
    let z = r.depth(0x2_0000, 64, 64);
    r.end(false);
    assert!(!r.run(|h, w| h.colour_stale(w, c)));
    assert!(!r.run(|h, w| h.depth_stale(w, z)));
    // The watch forgets what it was asked about: the next frame's draws have it look again.
    r.mem.game_writes_unseen(MAIN, 0x1_0000, 0x4000);
    r.mem.game_writes_unseen(LOCAL, 0x2_0000, 0x4000);
    r.wrote(c);
    r.run(|h, w| h.wrote_depth(w, z, 256));
    r.end(false);
    assert!(!r.run(|h, w| h.colour_stale(w, c)));
    assert!(!r.run(|h, w| h.depth_stale(w, z)));
    // One after the draws still counts.
    r.mem.game_writes_unseen(MAIN, 0x1_0000, 0x4000);
    r.mem.game_writes_unseen(LOCAL, 0x2_0000, 0x4000);
    assert!(!r.run(|h, w| h.colour_stale(w, c)), "once a frame");
    r.end(false);
    assert!(r.run(|h, w| h.colour_stale(w, c)));
    assert!(r.run(|h, w| h.depth_stale(w, z)));
    // Until the GPU draws there again, in the same frame too.
    r.wrote(c);
    r.run(|h, w| h.wrote_depth(w, z, 256));
    assert!(!r.run(|h, w| h.colour_stale(w, c)));
    assert!(!r.run(|h, w| h.depth_stale(w, z)));
    r.done();
}

/// A half-float target's memory is looked at too, though its pixels never go there.
#[test]
fn a_half_float_target_is_settled_as_any_other() {
    let mut r = Rig::new();
    r.mem.game_writes_unseen(MAIN, 0x1_0000, 0x8000);
    let c = r
        .run(|h, w| h.colour_for(w, [MAIN, 0x1_0000], [64, 64], BE_FP16, 0x101))
        .unwrap();
    r.wrote(c);
    r.end(false);
    assert!(!r.run(|h, w| h.colour_stale(w, c)));
    r.done();
}

/// The C gave a new target in a used slot the sRGB flag, surface format and layout of the old one.
#[test]
fn a_used_slot_keeps_nothing_of_the_old_target() {
    let mut r = Rig::with(|c| c.targets = 1);
    let slot = r.drawn(LOCAL, 0, 64, 64);
    r.held.packs_srgb(slot, true);
    r.frames(1);
    let next = r
        .run(|h, w| h.colour_for(w, [LOCAL, 0x10_0000], [32, 32], BE_RGBA8, 0x101))
        .unwrap();
    assert_eq!(next, slot);
    let c = r.held.colour()[next];
    assert_eq!((c.srgb, c.rsx_format, c.raster, c.pitch), (false, 0, 0, 0));
    r.done();
}

#[test]
fn a_full_list_gives_up_only_what_guest_memory_has() {
    let mut r = Rig::with(|c| (c.targets, c.spare) = (2, 1));
    r.drawn(LOCAL, 0, 64, 64);
    r.drawn(LOCAL, 0x10_0000, 64, 64);
    // Both were used in this frame.
    let third = r.drawn(LOCAL, 0x20_0000, 64, 64);
    assert_eq!(third, 2);
    assert!(
        r.run(|h, w| h.colour_for(w, [LOCAL, 0x30_0000], [64, 64], BE_RGBA8, 0x101))
            .is_none(),
        "not made rather than lose another's pixels"
    );
    r.frames(1);
    r.drawn(LOCAL, 0x30_0000, 64, 64);
    assert_eq!(r.colour_slot(0), None);
    // Its pixels: every byte the handle of the first.
    assert_eq!(r.mem.at(LOCAL, 0, 8), [1; 8]);
    r.done();
}

#[test]
fn nothing_goes_to_main_memory_without_a_watch() {
    let mut r = Rig::with(|c| (c.targets, c.spare) = (1, 1));
    r.mem.epoch.set(None);
    r.drawn(MAIN, 0, 64, 64);
    r.frames(1);
    r.drawn(MAIN, 0x10_0000, 64, 64);
    assert_eq!(r.held.colour().len(), 2);
    assert_eq!(r.gpu.borrow().readbacks, 0);
    r.done();
}

/// The C asked the watch about as many host bytes from the first one on. Main memory's pages lie as
/// the game mapped them, so it missed the second here, and wrote pixels over the game's data.
#[test]
fn the_watch_is_asked_about_every_page_a_target_is_in() {
    let mut r = Rig::with(|c| c.targets = 1);
    r.drawn(MAIN, 0xF_F000, 64, 64);
    r.mem.game_writes(MAIN, 0x10_1000, 0x1000);
    r.frames(1);
    r.drawn(LOCAL, 0, 64, 64);
    assert_eq!(r.gpu.borrow().readbacks, 0);
    assert_eq!(r.mem.at(MAIN, 0x10_1000, 4), [0xAB; 4]);
    r.done();
}

/// On a phone the pages are watched from the first write into the target.
#[test]
fn a_phone_arms_a_target_at_its_first_write() {
    for game_writes in [false, true] {
        let mut r = Rig::with(|c| c.targets = 1);
        r.mem.asks = true;
        let slot = r.bind(MAIN, 0, 64, 64);
        assert_eq!(r.mem.armed.get(), 0);
        r.wrote(slot);
        assert_eq!(r.mem.armed.get(), 1);
        r.wrote(slot);
        assert_eq!(r.mem.armed.get(), 1, "once");
        if game_writes {
            r.mem.game_writes(MAIN, 0x2000, 16);
        }
        // The last draw is after the game's write, and must not hide it.
        r.wrote(slot);
        r.frames(1);
        r.drawn(LOCAL, 0, 64, 64);
        assert_eq!(r.gpu.borrow().readbacks, u32::from(!game_writes));
        r.done();
    }
}

#[test]
fn a_transfer_out_of_a_target_gets_its_pixels_once() {
    let mut r = Rig::new();
    let slot = r.drawn(LOCAL, 0, 64, 64);
    let read = |r: &mut Rig| r.run(|h, w| h.guest_read(w, [LOCAL, 0], 256, [64, 64]));
    read(&mut r);
    read(&mut r);
    assert_eq!(r.gpu.borrow().readbacks, 1);
    assert_eq!(r.mem.at(LOCAL, 0, 4), [1; 4]);
    r.wrote(slot);
    assert_eq!(r.run(|h, w| h.sync_range(w, [LOCAL, 0x3FFF], 1)), 1);
    assert_eq!(r.run(|h, w| h.sync_range(w, [LOCAL, 0x3FFF], 1)), 0);
    assert_eq!(r.run(|h, w| h.sync_range(w, [LOCAL, 0x4000], 64)), 0);
    r.done();
}

/// The C left out swizzled targets: the GPU kept drawing with what was there before.
#[test]
fn a_transfer_into_a_swizzled_target_reaches_the_gpu() {
    let mut r = Rig::new();
    let slot = r.bind_as(LOCAL, 0, 8, 8, 2);
    r.wrote(slot);
    // The second eight words in Morton order: x from 0 to 3, y from 2 to 3.
    r.mem.game_writes(LOCAL, 32, 32);
    r.run(|h, w| h.guest_wrote(w, [LOCAL, 32], 32, [8, 1]));
    let gpu = r.gpu.borrow();
    let (_, rect, px) = gpu.writes.last().expect("written");
    assert_eq!(*rect, [0, 0, 8, 8]);
    for (i, p) in px.as_chunks::<4>().0.iter().enumerate() {
        let new = i % 8 < 4 && (2..4).contains(&(i / 8));
        assert_eq!(*p, if new { [0xAB; 4] } else { [1; 4] }, "{i}");
    }
    drop(gpu);
    r.done();
}

#[test]
fn a_copy_makes_and_grows_a_target_that_knows_its_rows() {
    let mut r = Rig::new();
    r.drawn(LOCAL, 0, 256, 256);
    assert!(r.blit([0, 0, 0, 100, 40], [0x10_0000, 0, 0, 100, 40]));
    let c = r.held.colour()[r.colour_slot(0x10_0000).unwrap()];
    assert_eq!((c.w, c.h, c.copied, c.rsx_format), (128, 64, 40, 0));
    // Rows past those are only in guest memory.
    assert!(!r.blit([0x10_0000, 0, 30, 10, 20], [0x20_0000, 0, 0, 10, 20]));
    let before = r.held.colour().len();
    assert!(r.blit([0, 0, 0, 200, 20], [0x10_0000, 0, 0, 200, 20]));
    assert_eq!(r.held.colour().len(), before, "in its own slot");
    let c = r.held.colour()[r.colour_slot(0x10_0000).unwrap()];
    assert_eq!((c.w, c.h, c.copied), (256, 64, 40), "with what it held");
    r.done();
}

/// Quest for Booty's scene has two samples a pixel, which its copy counts, and is drawn at one. Where
/// the copy goes, a smaller target was drawn before.
#[test]
fn a_copy_of_a_two_sample_scene_takes_its_pixels() {
    let mut r = Rig::new();
    let scene = r.drawn(LOCAL, 0, 960, 704);
    let old = r.drawn(LOCAL, 0x100_0000, 96, 96);
    for _ in 0..2 {
        assert!(r.blit([0, 0, 0, 1920, 704], [0x100_0000, 0, 0, 480, 352]));
        let to = r.colour_slot(0x100_0000).unwrap();
        assert_ne!(to, old);
        let c = r.held.colour()[to];
        assert_eq!((c.w, c.h, c.copied, c.rsx_format), (512, 512, 352, 0));
        let handles = (r.held.colour()[scene].handle, c.handle);
        assert_eq!(r.gpu.borrow().blits.last(), Some(&handles));
        // Drawn again, it is the newest there and the copy must still not go to it.
        r.wrote(old);
    }
    assert_eq!(r.held.colour().len(), 3, "one image for the copies");
    r.done();
}

#[test]
fn only_a_copy_past_the_right_edge_counts_samples() {
    let taken = |x, w, pitch| {
        let s = Side {
            x,
            w,
            pitch,
            ..Side::default()
        };
        let s = s.in_pixels(960);
        (s.x, s.w)
    };
    assert_eq!(taken(0, 1920, 7680), (0, 960));
    assert_eq!(taken(960, 960, 0), (480, 480));
    assert_eq!(taken(101, 900, 7680), (50, 451), "the pixels it touches");
    assert_eq!(taken(0, 960, 7680), (0, 960), "fits as it is");
    assert_eq!(taken(0, 1921, 7688), (0, 1921), "more than two a pixel");
    assert_eq!(taken(0, 1920, 3840), (0, 1920), "rows of one sample");
}

/// The C marked the destination as written first: after a failed copy its readers took an image
/// with nothing in it.
#[test]
fn a_copy_that_failed_wrote_nothing() {
    let mut r = Rig::new();
    r.drawn(LOCAL, 0, 64, 64);
    let to = r.bind(LOCAL, 0x10_0000, 64, 64);
    r.gpu.borrow_mut().fails = true;
    assert!(!r.blit([0, 0, 0, 64, 64], [0x10_0000, 0, 0, 64, 64]));
    r.gpu.borrow_mut().fails = false;
    let c = r.held.colour()[to];
    assert!(!c.drawn && c.last_write == 0);
    r.done();
}

#[test]
fn a_copy_may_start_inside_a_target() {
    let mut r = Rig::new();
    let from = r.drawn(LOCAL, 0, 64, 64);
    let side = |offset, pitch, w| Side {
        location: LOCAL,
        offset,
        pitch,
        w,
        h: 4,
        ..Side::default()
    };
    let copy = |pitch| Copy {
        from: side(256 * 3 + 16, pitch, 8),
        to: side(0x10_0000, 32, 8),
    };
    assert!(!r.run(|h, w| h.blit(w, copy(128))), "another pitch");
    assert!(r.run(|h, w| h.blit(w, copy(256))));
    let source = r.held.colour()[from].handle;
    assert_eq!(r.gpu.borrow().blits[0].0, source);
    r.done();
}

/// The later write wins: a copy took a depth buffer's words though a colour draw came after.
#[test]
fn a_copy_takes_the_newer_of_depth_and_colour() {
    let mut r = Rig::new();
    let z = r.depth(0, 128, 128);
    let handle = r.held.depth()[z].handle;
    assert!(r.blit([0, 0, 0, 128, 128], [0x10_0000, 0, 0, 128, 128]));
    assert_eq!(r.gpu.borrow().blits.last().unwrap().0, handle);
    let c = r.drawn(LOCAL, 0, 128, 128);
    let handle = r.held.colour()[c].handle;
    assert!(r.blit([0, 0, 0, 128, 128], [0x20_0000, 0, 0, 128, 128]));
    assert_eq!(r.gpu.borrow().blits.last().unwrap().0, handle);
    r.done();
}

#[test]
fn edges_are_spread_once_for_each_write_and_size() {
    let mut r = Rig::new();
    r.drawn(LOCAL, 0, 64, 64);
    assert!(r.blit([0, 0, 0, 40, 40], [0x10_0000, 0, 0, 40, 40]));
    let slot = r.colour_slot(0x10_0000).unwrap();
    let count = |r: &Rig| r.gpu.borrow().blits.len();
    let n = count(&r);
    for _ in 0..2 {
        r.run(|h, w| h.spread_edges(w, slot, [40, 40], 0x303));
        assert_eq!(count(&r), n + 3);
    }
    r.run(|h, w| h.spread_edges(w, slot, [40, 40], 0x101));
    r.wrote(slot);
    r.run(|h, w| h.spread_edges(w, slot, [40, 40], 0x101));
    assert_eq!(count(&r), n + 3, "no clamp");
    r.done();
}

#[test]
fn draws_that_read_what_they_write_share_a_copy() {
    let mut r = Rig::new();
    let slot = r.drawn(LOCAL, 0, 64, 64);
    let copy = |r: &mut Rig, reuse| r.run(|h, w| h.own_copy(w, slot, reuse)).unwrap();
    let first = copy(&mut r, true);
    r.wrote(slot);
    r.held.own_copy_kept(slot);
    assert_eq!(copy(&mut r, true), first);
    r.wrote(slot);
    assert_ne!(copy(&mut r, true), first, "something else drew");
    let last = copy(&mut r, true);
    assert_ne!(copy(&mut r, false), last);
    r.done();
}

#[test]
fn a_small_pass_has_its_own_size_and_a_large_one_the_canvas() {
    let mut r = Rig::new();
    let size = |r: &Rig, i: usize| [r.held.depth()[i].w, r.held.depth()[i].h];
    for (offset, pass, want) in [
        (0, [960, 704], [1280, 720]),
        (0x10_0000, [64, 64], [64, 64]),
        (0x20_0000, [512, 512], [512, 512]),
        (0x30_0000, [544, 544], [544, 544]),
        (0x38_0000, [2000, 100], [2000, 100]),
        // A quarter of the canvas and more.
        (0x40_0000, [2000, 200], [2000, 720]),
    ] {
        let i = r.depth(offset, pass[0], pass[1]);
        assert_eq!(size(&r, i), want, "{pass:?}");
        assert_eq!([r.held.depth()[i].used_w, r.held.depth()[i].used_h], pass);
    }
    r.done();
}

#[test]
fn a_shadow_map_takes_its_buffer_back_after_a_larger_pass() {
    let mut r = Rig::with(|c| c.sweep = false);
    r.depth(0, 512, 512);
    let i = r.depth(0, 1280, 720);
    assert_eq!(r.held.depth()[i].w, 1280);
    for frame in 0..200 {
        r.depth(0, 512, 512);
        let own = r.held.depth()[i].w == 512;
        assert_eq!(own, frame > SHRINK, "frame {frame}");
        r.end(false);
    }
    r.done();
}
const SHRINK: i32 = 120;

#[test]
fn shadow_maps_past_their_memory_are_drawn_at_the_scenes_scale() {
    let mut r = Rig::with(|c| c.shadow_bytes = 64 << 20);
    r.scales.shadow = 2.0;
    r.scales.depth_bytes = 8;
    // At twice the scale a new one counts 12 bytes a pixel, 12 MB, for the copy it may get, and
    // those there 8, their own: 6 x 8 + 12 is under 64, 7 x 8 + 12 is not.
    let wide: Vec<_> = (0..8)
        .map(|i| {
            let slot = r.depth(i * 0x1_0000, 512, 512);
            r.held.depth()[slot].w
        })
        .collect();
    assert_eq!(wide, [512, 512, 512, 512, 512, 512, 512, 513]);
    r.done();
}

#[test]
fn a_snapshot_is_of_the_last_write_and_the_readers_size() {
    let mut r = Rig::new();
    let z = r.depth(0, 512, 256);
    let snap = |r: &mut Rig, size| r.run(|h, w| h.snapshot(w, z, size, false)).unwrap().handle;
    let first = snap(&mut r, None);
    assert_eq!(snap(&mut r, Some([512, 256])), first);
    r.run(|h, w| h.wrote_depth(w, z, 2048));
    assert_ne!(snap(&mut r, None), first);
    let empty = r
        .run(|h, w| h.depth_for(w, [LOCAL, 0x10_0000], [64, 64], [64, 64], 4))
        .unwrap();
    assert_eq!(r.run(|h, w| h.snapshot(w, empty, None, false)), None);
    r.done();
}

/// Two samples a pixel each way: 1424 rows of a display buffer's 1440.
#[test]
fn a_depth_buffer_covers_the_colour_beside_it() {
    let mut r = Rig::new();
    let slot = r
        .run(|h, w| h.depth_for(w, [LOCAL, 0x10_0000], [2560, 1424], [2560, 1440], 4))
        .unwrap();
    let z = r.held.depth()[slot];
    assert_eq!((z.w, z.h, z.used_h), (2560, 1440, 1424));
    r.done();
}

#[test]
fn a_depth_read_finds_the_newest_that_is_not_the_draws_own() {
    let mut r = Rig::new();
    let z = r.depth(0, 64, 64);
    let find = |r: &mut Rig, than, but| r.run(|h, w| h.depth_newer(w, [LOCAL, 0], than, but));
    assert_eq!(find(&mut r, 0, None), Some(z));
    assert_eq!(find(&mut r, 0, Some(z)), None);
    r.drawn(LOCAL, 0, 64, 64);
    let drawn = r.held.last_drawn(LOCAL, 0);
    assert_eq!(find(&mut r, drawn, None), None, "colour came after");
    r.mem.game_writes(LOCAL, 0, 0x4000);
    r.end(false);
    assert_eq!(find(&mut r, 0, None), None, "the game did");
    r.done();
}

/// Words as colour are drawn once a write, and one used at two sizes keeps both images. The C lost
/// both at shutdown.
#[test]
fn depth_as_colour_keeps_an_image_for_each_of_two_sizes() {
    let mut r = Rig::new();
    let z = r.depth(0, 1280, 720);
    let words = |r: &mut Rig| r.run(|h, w| h.depth_as_colour(w, z, |_| Some(9))).unwrap();
    let (large, drew) = words(&mut r);
    assert!(drew);
    assert_eq!(words(&mut r), (large, false));
    r.depth(0, 640, 360);
    let (small, _) = words(&mut r);
    r.depth(0, 1280, 720);
    assert_eq!(words(&mut r), (large, true));
    r.depth(0, 640, 360);
    assert_eq!(words(&mut r), (small, true));
    assert_eq!(r.gpu.borrow().draws, 4);
    assert_eq!(r.gpu.borrow().count(Kind::Colour), 2);
    r.done();
}

/// The C forgot the depth-bounds copy of a buffer that the budget let go.
#[test]
fn a_depth_buffer_that_goes_takes_all_its_images() {
    let mut r = Rig::new();
    let z = r.depth(0, 64, 64);
    let copy = r.run(|h, w| h.bounds_copy(w, z)).unwrap();
    assert_eq!(r.run(|h, w| h.bounds_copy(w, z)), Some(copy));
    r.run(|h, w| h.depth_as_colour(w, z, |_| Some(9)));
    r.end(false);
    // Drawn over: the shadow sweep takes it.
    r.depth(0x1000, 64, 64);
    r.frames(4);
    assert_eq!(r.held.depth().len(), 1);
    let gpu = r.gpu.borrow();
    assert!(!gpu.live.contains_key(&copy));
    assert_eq!((gpu.count(Kind::Colour), gpu.count(Kind::Depth)), (0, 1));
    drop(gpu);
    r.done();
}

#[test]
fn the_sweep_takes_what_holds_nothing_and_moves_the_rest() {
    let mut r = Rig::new();
    r.drawn(LOCAL, 0, 64, 64);
    r.bind(LOCAL, 0x10_0000, 64, 64);
    let shown = r.drawn(LOCAL, 0x20_0000, 64, 64);
    r.run(|h, _| h.show(shown));
    let epoch = r.held.bind_epoch();
    r.frames(121);
    assert_eq!(r.colour_slot(0x10_0000), None, "never drawn into");
    assert_eq!(r.colour_slot(0), Some(0));
    assert_eq!(r.held.shown(), r.colour_slot(0x20_0000));
    assert_eq!(r.held.shown(), Some(1));
    assert_ne!(r.held.bind_epoch(), epoch);
    r.done();
}

#[test]
fn over_the_budget_the_oldest_written_back_go_first() {
    // Room for three of 256 KB.
    let mut r = Rig::with(|c| (c.colour_bytes, c.sweep) = (800 << 10, false));
    for i in 0..4 {
        r.drawn(LOCAL, i * 0x8_0000, 256, 256);
        r.end(false);
    }
    r.frames(120);
    let left: Vec<_> = (0..4)
        .map(|i| r.colour_slot(i * 0x8_0000).is_some())
        .collect();
    assert_eq!(left, [false, false, true, true]);
    assert_eq!(r.gpu.borrow().readbacks, 2);
    let usage = r.end(false);
    assert_eq!((usage.colour_bytes, usage.evicted.colour), (512 << 10, 2));
    r.done();
}

/// Its only copy is on the GPU: a depth buffer goes over twice the budget, not before.
#[test]
fn a_written_depth_buffer_goes_only_over_twice_the_budget() {
    // 256 KB each. Once it is over twice, it goes down to nine tenths of the budget.
    for (n, left) in [(3, 3), (5, 2)] {
        let mut r = Rig::with(|c| c.depth_bytes = 600 << 10);
        for i in 0..n {
            r.depth(i * 0x8_0000, 256, 256);
        }
        r.frames(130);
        assert_eq!(r.held.depth().len(), left);
        r.done();
    }
}

#[test]
fn two_sample_targets_go_with_the_setting() {
    let mut r = Rig::new();
    let two = |r: &mut Rig, offset| {
        r.run(|h, w| h.colour_for(w, [LOCAL, offset], [128, 64], BE_RGBA8, 0x102))
            .unwrap()
    };
    two(&mut r, 0);
    let shown = two(&mut r, 0x10_0000);
    r.held.show(shown);
    r.drawn(LOCAL, 0x20_0000, 64, 64);
    r.run(|h, w| h.drop_two_sample(w));
    assert_eq!(r.held.colour().len(), 2);
    assert_eq!(r.held.shown(), r.colour_slot(0x10_0000));
    r.done();
}

/// Anything in any order, for the GPU's own checks and those of the lists.
#[test]
fn random_use_loses_no_image() {
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = |n: u32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 33) as u32 % n
    };
    for round in 0..40 {
        let mut r = Rig::with(|c| {
            (c.targets, c.spare, c.depths) = (12, 4, 6);
            (c.colour_bytes, c.depth_bytes) = (300 << 10, 300 << 10);
        });
        r.mem.asks = round % 3 == 1;
        if round % 3 == 2 {
            r.mem.epoch.set(None);
        }
        for _ in 0..1500 {
            let offset = next(24) * 0x4000;
            let to = next(24) * 0x4000;
            let (w, h) = (32 << next(3), 32 << next(3));
            r.gpu.borrow_mut().fails = next(20) == 0;
            let world = |r: &mut Rig, f: &mut dyn FnMut(&mut Held, &mut World<'_, Mem>)| {
                r.run(|h, w| f(h, w));
            };
            match next(12) {
                0..=3 => {
                    let at = [next(2), offset];
                    let slot = r.run(|held, world| {
                        held.colour_for(world, at, [w, h], BE_RGBA8, 0x101 + next(2))
                    });
                    if let Some(slot) = slot
                        && next(4) != 0
                    {
                        r.wrote(slot);
                    }
                }
                4 | 5 => {
                    let slot = r.run(|held, world| {
                        held.depth_for(world, [LOCAL, offset], [w, h], [w, h], 4)
                    });
                    if let Some(slot) = slot {
                        r.run(|h, w| h.wrote_depth(w, slot, 0));
                        world(&mut r, &mut |h, w| {
                            h.depth_as_colour(w, slot, |_| Some(9));
                            h.bounds_copy(w, slot);
                        });
                    }
                }
                6 | 7 => {
                    r.blit([offset, 0, 0, w, h], [to, next(9), 0, w, h]);
                }
                8 => r.mem.game_writes(LOCAL, offset, 0x3000),
                9 => world(&mut r, &mut |h, w| {
                    h.guest_wrote(w, [LOCAL, offset], 256, [9, 9])
                }),
                10 => {
                    if let Some(slot) = r.colour_slot(offset) {
                        r.held.show(slot);
                    }
                }
                _ => {
                    r.end(next(30) == 0);
                }
            }
            let live = |k| r.gpu.borrow().count(k);
            assert_eq!(live(Kind::Depth), r.held.depth().len());
            assert!(live(Kind::Colour) >= r.held.colour().len());
            assert!(r.held.shown().is_none_or(|s| s < r.held.colour().len()));
            for (i, c) in r.held.colour().iter().enumerate() {
                assert!(r.held.colour_at(c.location, c.offset).any(|j| i == j));
            }
        }
        r.gpu.borrow_mut().fails = false;
        r.done();
    }
}

#[test]
fn a_texture_that_starts_inside_a_target() {
    const AT: u32 = 0x10_0000;
    const PITCH: u32 = 1280 * 4;
    let mut r = Rig::new();
    let rows = |y: u32, h: u32| Within {
        location: LOCAL,
        offset: AT + y * PITCH,
        pitch: PITCH,
        size: [1280, h],
        pixel: 4,
    };
    let part = |r: &mut Rig, t| r.run(|h, w| h.part(w, t));
    let slot = r.bind(LOCAL, AT, 1280, 712);
    assert_eq!(part(&mut r, rows(8, 704)), None, "not drawn into");
    r.wrote(slot);
    let (image, of) = part(&mut r, rows(8, 704)).unwrap();
    assert_eq!(of, slot);
    assert_eq!(r.gpu.borrow().live[&image], (Kind::Colour, 1280, 704));
    assert_eq!(part(&mut r, rows(8, 704)), Some((image, slot)));
    assert_eq!(r.gpu.borrow().blits.len(), 1, "one copy serves");
    r.wrote(slot);
    assert_eq!(part(&mut r, rows(8, 704)), Some((image, slot)));
    assert_eq!(r.gpu.borrow().blits.len(), 2, "until the target is newer");
    // No other reader finds it.
    assert_eq!(r.colour_slot(AT + 8 * PITCH), None);

    assert_eq!(part(&mut r, rows(8, 705)), None, "past its end");
    let other = Within {
        pitch: PITCH + 64,
        ..rows(8, 704)
    };
    assert_eq!(part(&mut r, other), None, "of another pitch");
    r.drawn(LOCAL, AT + 8 * PITCH, 64, 64);
    assert_eq!(part(&mut r, rows(8, 704)), None, "a target starts there");
    r.frames(130);
    assert!(!r.gpu.borrow().live.contains_key(&image), "unread");
    r.done();
}
