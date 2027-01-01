//! Whole draws, clears and flips, by the engine's names in C, against a backend that writes down
//! what it is told. There is one engine, so one test at a time.

use std::collections::BTreeMap;
use std::ffi::{c_char, c_void};
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::ffi::*;
use crate::rsx::be_proxy::backend::{Backend, Enum, SamplerDesc};
use crate::rsx::own_scene;

mod geometry_thread;

static ONE: Mutex<()> = Mutex::new(());
static GPU: Mutex<Gpu> = Mutex::new(Gpu::new());

struct Gpu {
    next: u32,
    live: BTreeMap<u32, &'static str>,
    /// The copy each target has.
    copies: BTreeMap<u32, u32>,
    said: Vec<Call>,
}

#[derive(Clone, Debug, PartialEq)]
enum Call {
    Targets([u32; 4], u32, u32),
    Pipeline,
    Textures(u32, [u32; 16]),
    /// The last two rows of the vertex block: the scale and the offset of the position.
    Epilogue([f32; 4], [f32; 4]),
    Fragment,
    Scissor([u32; 4]),
    Draw(u32),
    /// The first attribute's x of each corner.
    Corners(Vec<f32>),
    Clear(u32, [f32; 4]),
    ClearRect(u32, [u32; 4]),
    ClearDepth(u32, u32, f32, u8),
    ClearDepthRect(u32, u32, [u32; 4]),
    Present(u32),
    /// The game's own scene, into these.
    Scene(u32, u32),
}

impl Gpu {
    const fn new() -> Self {
        Self {
            next: 0,
            live: BTreeMap::new(),
            copies: BTreeMap::new(),
            said: vec![],
        }
    }

    fn make(&mut self, what: &'static str) -> u32 {
        self.next += 1;
        self.live.insert(self.next, what);
        self.next
    }

    fn release(&mut self, what: &'static str, handle: u32) {
        assert_eq!(self.live.remove(&handle), Some(what), "release of {handle}");
        self.drop_copy(handle);
    }

    fn drop_copy(&mut self, of: u32) {
        if let Some(copy) = self.copies.remove(&of) {
            self.live.remove(&copy);
        }
    }
}

fn gpu() -> MutexGuard<'static, Gpu> {
    GPU.lock().unwrap_or_else(PoisonError::into_inner)
}

fn say(call: Call) {
    gpu().said.push(call);
}

/// What was said since the last time.
fn said() -> Vec<Call> {
    std::mem::take(&mut gpu().said)
}

type User = *mut c_void;

unsafe extern "C" fn colour(_: User, _: Enum, _: u32, _: u32, _: *const c_void, _: u32) -> u32 {
    gpu().make("colour")
}
unsafe extern "C" fn colour_release(_: User, i: u32) {
    gpu().release("colour", i);
}
unsafe extern "C" fn depth(_: User, _: u32, _: u32) -> u32 {
    gpu().make("depth")
}
unsafe extern "C" fn depth_release(_: User, i: u32) {
    gpu().release("depth", i);
}
unsafe extern "C" fn pipeline(
    _: User,
    vs: *const c_char,
    ps: *const c_char,
    rs: *const c_void,
    layout: *const c_void,
    _: u32,
    _: Enum,
    _: u32,
) -> u32 {
    assert!(!vs.is_null() && !ps.is_null() && !rs.is_null() && !layout.is_null());
    gpu().make("pipeline")
}
unsafe extern "C" fn pipeline_release(_: User, i: u32) {
    gpu().release("pipeline", i);
}
/// As the backends do, one a target, which goes with it.
unsafe extern "C" fn snapshot(_: User, of: u32, _: u32, _: u32) -> u32 {
    let mut gpu = gpu();
    gpu.drop_copy(of);
    let copy = gpu.make("copy");
    gpu.copies.insert(of, copy);
    copy
}
unsafe extern "C" fn texture_release(_: User, i: u32) {
    gpu().release("copy", i);
}
unsafe extern "C" fn targets(_: User, handles: *const u32, n: u32, depth: u32) {
    // SAFETY: the engine passes four.
    say(Call::Targets(unsafe { *handles.cast() }, n, depth));
}
unsafe extern "C" fn bind_pipeline(_: User, i: u32) {
    assert_eq!(gpu().live.get(&i), Some(&"pipeline"));
    say(Call::Pipeline);
}
unsafe extern "C" fn vertex(_: User, data: *const c_void, bytes: u32) {
    let rows = bytes as usize / 16;
    // SAFETY: the engine's block of `bytes`.
    let block = unsafe { std::slice::from_raw_parts(data.cast::<[f32; 4]>(), rows) };
    say(Call::Epilogue(block[rows - 2], block[rows - 1]));
}
unsafe extern "C" fn fragment(_: User, _: *const c_void, _: u32) {
    say(Call::Fragment);
}
unsafe extern "C" fn textures(_: User, handles: *const u32, _: *const SamplerDesc, mask: u32) {
    // SAFETY: the engine passes sixteen.
    say(Call::Textures(mask, unsafe { *handles.cast() }));
}
unsafe extern "C" fn set_scissor(_: User, x: u32, y: u32, w: u32, h: u32) {
    say(Call::Scissor([x, y, w, h]));
}
unsafe extern "C" fn draw(
    _: User,
    topology: Enum,
    vertices: *const c_void,
    n: u32,
    _: u32,
    _: *const u32,
    indices: u32,
) {
    assert_eq!(topology, 4);
    assert!(!vertices.is_null());
    say(Call::Draw(if indices == 0 { n } else { indices }));
}
unsafe extern "C" fn clear(_: User, i: u32, rgba: *const f32) {
    // SAFETY: the engine passes four.
    say(Call::Clear(i, unsafe { *rgba.cast() }));
}
unsafe extern "C" fn clear_rect(_: User, i: u32, _: *const f32, x: u32, y: u32, w: u32, h: u32) {
    say(Call::ClearRect(i, [x, y, w, h]));
}
unsafe extern "C" fn clear_depth(_: User, i: u32, planes: u32, depth: f32, stencil: u8) {
    say(Call::ClearDepth(i, planes, depth, stencil));
}
unsafe extern "C" fn clear_depth_rect(
    _: User,
    i: u32,
    planes: u32,
    _: f32,
    _: u8,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
) {
    say(Call::ClearDepthRect(i, planes, [x, y, w, h]));
}
unsafe extern "C" fn put_scene(_: User, colour: u32, depth: u32, w: u32, h: u32) {
    assert_eq!([w, h], [128, 256], "what the viewport covers");
    say(Call::Scene(colour, depth));
}
unsafe extern "C" fn present(_: User, i: u32) {
    say(Call::Present(i));
}

static mut MEMORY: [u8; 1 << 20] = [0; 1 << 20];

/// A megabyte, the same in either location.
unsafe extern "C" fn reader(_: User, _: u32, offset: u32, bytes: u32) -> *const u8 {
    let end = u64::from(offset) + u64::from(bytes);
    if end > 1 << 20 {
        return std::ptr::null();
    }
    (&raw const MEMORY)
        .cast::<u8>()
        .wrapping_add(offset as usize)
}

fn recorder() -> Backend {
    Backend {
        color_target_create: Some(colour),
        color_target_release: Some(colour_release),
        depth_target_create: Some(depth),
        depth_target_release: Some(depth_release),
        depth_snapshot: Some(snapshot),
        color_snapshot: Some(snapshot),
        texture_release: Some(texture_release),
        pipeline_create: Some(pipeline),
        pipeline_release: Some(pipeline_release),
        bind_targets: Some(targets),
        bind_pipeline: Some(bind_pipeline),
        bind_vs_constants: Some(vertex),
        bind_ps_constants: Some(fragment),
        bind_textures: Some(textures),
        set_scissor: Some(set_scissor),
        draw: Some(draw),
        clear_color: Some(clear),
        clear_depth_stencil: Some(clear_depth),
        present: Some(present),
        put_scene: Some(put_scene),
        ..Backend::EMPTY
    }
}

/// The engine, up, with a 256x256 colour target and a depth buffer of that size.
struct Engine {
    _one: MutexGuard<'static, ()>,
}

const LOCAL: u32 = 0xFEED_0000;
const COLOUR: u32 = 0x4_0000;
const ZETA: u32 = 0x8_0000;
const VERTICES: u32 = 0x1_0000;

const DEPTH_WRITE: u32 = 0x0A70;
const DEPTH_TEST: u32 = 0x0A74;
const CLEAR: u32 = 0x1D94;
const SCISSOR: u32 = 0x08C0;
const UNIT: u32 = 0x1A00;

impl Engine {
    fn new(with: impl FnOnce(&mut Backend)) -> Self {
        let one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
        *gpu() = Gpu::new();
        let mut be = recorder();
        with(&mut be);
        Self::start(one, Box::leak(Box::new(be)))
    }

    fn start(one: MutexGuard<'static, ()>, be: *const Backend) -> Self {
        // SAFETY: the table stays, and this thread is the only one with an engine.
        unsafe {
            rsx_draw_engine_set_backend(be);
            rsx_draw_engine_set_guest_memory(Some(reader), std::ptr::null_mut());
            assert_eq!(rsx_draw_engine_init(1280, 720), 0);
        }
        let e = Self { _one: one };
        e.set(&[
            (0x0194, LOCAL),
            (0x0198, LOCAL),
            // A8R8G8B8 with Z24S8.
            (0x0208, 8 | 2 << 5),
            (0x0200, 256 << 16),
            (0x0204, 256 << 16),
            (0x0210, COLOUR),
            (0x0214, ZETA),
            (0x0220, 1),
            (0x0324, 0x0101_0101),
            // Attribute 0: four floats.
            (0x1740, 2 | 4 << 4 | 16 << 8),
            (0x1680, VERTICES),
        ]);
        e
    }

    fn method(&self, method: u32, value: u32) {
        // SAFETY: as in `new`.
        unsafe { rsx_draw_engine_method(method, value) };
    }

    fn set(&self, registers: &[(u32, u32)]) {
        for &(m, v) in registers {
            self.method(m, v);
        }
    }

    /// A triangle, and what it said.
    fn triangle(&self) -> Vec<Call> {
        said();
        self.set(&[(0x1808, 5), (0x1814, 2 << 24), (0x1808, 0)]);
        said()
    }

    fn clear(&self, mask: u32) -> Vec<Call> {
        said();
        self.method(CLEAR, mask);
        said()
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: as in `new`.
        unsafe {
            rsx_draw_engine_shutdown();
            rsx_draw_engine_set_backend(std::ptr::null());
        }
        if !std::thread::panicking() {
            assert!(gpu().live.is_empty(), "left: {:?}", gpu().live);
        }
    }
}

fn drew(calls: &[Call]) -> bool {
    calls.iter().any(|c| matches!(c, Call::Draw(_)))
}

fn cleared_colour(calls: &[Call]) -> bool {
    let colour = |c: &Call| matches!(c, Call::Clear(..) | Call::ClearRect(..));
    calls.iter().any(colour)
}

fn colour_of(calls: &[Call]) -> u32 {
    let handle = calls.iter().find_map(|c| match c {
        Call::Targets(t, ..) => Some(t[0]),
        _ => None,
    });
    handle.expect("targets")
}

#[test]
fn a_triangle() {
    let e = Engine::new(|_| {});
    let calls = e.triangle();
    let [
        // What nothing cleared is cleared first.
        Call::ClearDepth(z, 3, 1.0, 0),
        Call::Targets([c, 0, 0, 0], 1, bound),
        Call::Pipeline,
        Call::Epilogue(..),
        Call::Fragment,
        Call::Textures(..),
        Call::Scissor([0, 0, 256, 256]),
        Call::Draw(3),
    ] = calls[..]
    else {
        panic!("{calls:?}");
    };
    assert_eq!(z, bound);
    assert_ne!(c, 0);
    // The second makes nothing, and sends no constants again.
    let made = gpu().next;
    let again = e.triangle();
    assert!(drew(&again));
    assert_eq!(gpu().next, made);
    let sent = |c: &Call| {
        matches!(
            c,
            Call::Epilogue(..) | Call::Fragment | Call::ClearDepth(..)
        )
    };
    assert!(!again.iter().any(sent), "{again:?}");
}

/// Programs of one move each: attribute 0 to the position, the first colour to the target.
fn programs(e: &Engine) {
    const FRAGMENT: u32 = 0xF_F000;
    let words = [0x0100_0000 | 0x1E00 | 1 << 13 | 1, 0x1C9D_C801, 0, 0u32];
    for (i, w) in (0..).zip(words) {
        // SAFETY: inside, and `Engine` has the lock.
        unsafe {
            (&raw mut MEMORY)
                .cast::<u8>()
                .add(FRAGMENT as usize + i * 4)
                .cast::<[u8; 4]>()
                .write(w.rotate_left(16).to_be_bytes());
        }
    }
    e.set(&[(0x08E4, FRAGMENT | 1), (0x1E9C, 0), (0x1EA0, 0)]);
    // MOV o[0], v[0], every lane, and the end.
    let swizzle = 3 << 8 | 2 << 10 | 1 << 12;
    let vertex = [
        0x3F << 15 | 1 << 30,
        (2 | swizzle) >> 9 | 1 << 22,
        (1 | swizzle) >> 11 | (1 | swizzle) << 6 | ((2 | swizzle) & 0x1FF) << 23,
        1 | 0x3F << 7 | 0xF << 13 | ((1 | swizzle) & 0x7FF) << 21,
    ];
    for (i, w) in (0..).zip(vertex) {
        e.method(0x0B80 + i * 4, w);
    }
}

#[test]
fn a_run_of_draws() {
    let e = Engine::new(|_| {});
    programs(&e);
    let bound = |calls: &[Call]| calls.iter().any(|c| matches!(c, Call::Targets(..)));
    assert!(bound(&e.triangle()));
    // The first one's target became one that was drawn, which ends the run once.
    e.triangle();
    // From there nothing is bound but the geometry, and a report between two changes nothing.
    e.method(0x1800, 0x0100_0010);
    let next = e.triangle();
    assert!(matches!(next[..], [Call::Draw(3)]), "{next:?}");
    // A clear in between, or a register the draws read, has all of it bound again.
    e.clear(0xF0);
    assert!(bound(&e.triangle()));
    let next = e.triangle();
    assert!(matches!(next[..], [Call::Draw(3)]), "{next:?}");
    e.set(&[(SCISSOR, 64 << 16), (SCISSOR + 4, 256 << 16)]);
    let next = e.triangle();
    assert!(next.contains(&Call::Scissor([0, 0, 64, 256])), "{next:?}");
}

#[test]
fn draws_that_leave_nothing() {
    let e = Engine::new(|_| {});
    // The alpha test never passes, by either name.
    for never in [0, 0x200] {
        e.set(&[(0x0304, 1), (0x0308, never)]);
        assert!(!drew(&e.triangle()));
    }
    e.set(&[(0x0304, 1), (0x0308, 0x207)]);
    assert!(drew(&e.triangle()));
    // A scissor beside the target.
    e.set(&[(SCISSOR, 64 << 16 | 300), (SCISSOR + 4, 64 << 16)]);
    assert!(!drew(&e.triangle()));
}

/// Stands in for draws that test depth, and wants its scene under those that blend.
fn stands_in(d: &own_scene::Draw) -> own_scene::Take {
    assert_eq!((d.colour, d.depth), (COLOUR, ZETA));
    assert_eq!((d.size, d.vertices, d.primitive), ([256; 2], 3, 5));
    match (d.blends, d.tests_depth) {
        (true, _) if d.writes_depth => own_scene::Take::Put,
        (true, _) => own_scene::Take::Over,
        (_, true) => own_scene::Take::Leave,
        _ => own_scene::Take::Draw,
    }
}

#[test]
fn the_games_own_renderer_stands_in_for_the_draws_it_chooses() {
    // Once this test has the engine to itself.
    let e = Engine::new(|_| own_scene::choose(Some(stands_in)));
    own_scene::choose(None);
    let plain = e.triangle();
    assert!(drew(&plain));
    e.method(DEPTH_TEST, 1);
    assert_eq!(e.triangle(), [], "left out before anything is bound");
    e.method(0x0310, 1);
    e.method(DEPTH_WRITE, 0);
    e.set(&[(0x0A30, 64f32.to_bits()), (0x0A34, (-128f32).to_bits())]);
    let over = e.triangle();
    let put = over.iter().position(|c| matches!(c, Call::Scene(..)));
    let drawn = over.iter().position(|c| matches!(c, Call::Draw(_)));
    assert!(put < drawn && put.is_some(), "{over:?}");
    let into = colour_of(&plain);
    assert!(matches!(over[put.unwrap()], Call::Scene(c, z) if c == into && z != 0));
    e.method(DEPTH_WRITE, 1);
    let instead = e.triangle();
    assert!(instead.iter().any(|c| matches!(c, Call::Scene(..))));
    assert!(!drew(&instead), "in place of it");
}

#[test]
fn window_coordinates_into_clip_space() {
    let e = Engine::new(|_| {});
    let bits = |v: f32| v.to_bits();
    // 256x256 pixels, y down, depths of 0 to 1.
    e.set(&[
        (0x0A20, bits(128.0)),
        (0x0A24, bits(128.0)),
        (0x0A28, bits(0.5)),
        (0x0A30, bits(128.0)),
        (0x0A34, bits(-128.0)),
        (0x0A38, bits(0.5)),
    ]);
    let calls = e.triangle();
    let row = |calls: &[Call]| {
        let row = calls.iter().find_map(|c| match c {
            Call::Epilogue(a, b) => Some((*a, *b)),
            _ => None,
        });
        row.expect("constants")
    };
    let (scale, offset) = row(&calls);
    assert_eq!(scale[..3], [1.0, 1.0, 0.5]);
    assert_eq!(offset[..3], [0.0, 0.0, 0.5]);
    // A polygon offset of 8 steps of the guest's own depth format.
    e.set(&[(0x0A68, 1), (0x0A7C, bits(8.0))]);
    let (_, offset) = row(&e.triangle());
    assert_eq!(offset[2], 0.5 + 8.0 / 16_777_216.0);
}

#[test]
fn clears() {
    let e = Engine::new(|_| {});
    e.method(0x1D90, 0xFF00_8000);
    let calls = e.clear(0xF0);
    let [Call::Clear(c, [0.0, g, 0.0, 1.0])] = calls[..] else {
        panic!("{calls:?}");
    };
    assert_eq!(g, 128.0 / 255.0);
    // Without a function for a part of it, a clear is whole.
    e.set(&[(SCISSOR, 128 << 16 | 128), (SCISSOR + 4, 256 << 16)]);
    assert!(matches!(e.clear(0xF0)[..], [Call::Clear(i, _)] if i == c));
    e.set(&[(SCISSOR, 256 << 16)]);
    // The 24 bits of depth, whatever is below them.
    e.method(0x1D8C, 0xFFFF_FF07);
    let calls = e.clear(3);
    assert!(
        matches!(calls[..], [Call::ClearDepth(_, 3, 1.0, 7)]),
        "{calls:?}"
    );
    // It counts as the buffer's first.
    assert!(
        !e.triangle()
            .iter()
            .any(|c| matches!(c, Call::ClearDepth(..)))
    );
}

#[test]
fn a_clear_within_the_scissor() {
    let e = Engine::new(|be| {
        be.clear_color_rect = Some(clear_rect);
        be.clear_depth_stencil_rect = Some(clear_depth_rect);
    });
    // The right half: a view of a split screen.
    e.set(&[(SCISSOR, 128 << 16 | 128), (SCISSOR + 4, 256 << 16)]);
    let half = [128, 0, 128, 256];
    let calls = e.clear(0xF3);
    let [
        Call::ClearRect(_, colour),
        // The left half of a new buffer is not left undefined.
        Call::ClearDepth(whole, 3, 1.0, 0),
        Call::ClearDepthRect(part, 3, depth),
    ] = calls[..]
    else {
        panic!("{calls:?}");
    };
    assert_eq!((colour, depth, whole), (half, half, part));
    // Only once.
    assert_eq!(e.clear(0xF3).len(), 2);
    // One beside the target clears nothing, one around it everything.
    e.set(&[(SCISSOR, 64 << 16 | 300)]);
    assert_eq!(e.clear(0xF3), []);
    e.set(&[(SCISSOR, 4096 << 16), (SCISSOR + 4, 4096 << 16)]);
    let calls = e.clear(0xF3);
    assert!(
        matches!(calls[..], [Call::Clear(..), Call::ClearDepth(_, 3, ..)]),
        "{calls:?}"
    );
}

#[test]
fn only_the_stencil() {
    let e = Engine::new(|_| {});
    e.method(0x1D8C, 5);
    let calls = e.clear(2);
    // The depth beside it is made the far plane, not left undefined.
    assert!(
        matches!(
            calls[..],
            [Call::ClearDepth(_, 3, 1.0, 0), Call::ClearDepth(_, 2, _, 5)]
        ),
        "{calls:?}"
    );
}

#[test]
fn a_flip_shows_the_buffer_it_names() {
    let e = Engine::new(|_| {});
    rsx_draw_engine_set_display_buffer(3, 0, COLOUR, 1024, 256, 256);
    let front = colour_of(&e.triangle());
    // Something else is bound at the flip.
    e.method(0x0210, COLOUR + 0x10_0000);
    assert_ne!(colour_of(&e.triangle()), front);
    e.method(0xE944, 3);
    assert_eq!(said(), [Call::Present(front)]);
    // The built-in pair is no program of the guest's.
    assert_eq!(rsx_draw_engine_guest_draws(), 0);
}

/// Quest for Booty's frame: a fill of all the display buffer, then a pass over all but its first and
/// last rows.
#[test]
fn a_pass_over_most_of_a_display_buffer() {
    let e = Engine::new(|be| be.clear_color_rect = Some(clear_rect));
    rsx_draw_engine_set_display_buffer(1, 0, COLOUR, 1024, 256, 256);
    e.method(0x020C, 1024);
    let [Call::Clear(front, ..)] = e.clear(0xF0)[..] else {
        panic!("a whole clear");
    };
    e.method(0x0204, 240 << 16 | 8);
    let calls = e.triangle();
    assert_eq!(colour_of(&calls), front);
    assert!(
        calls.contains(&Call::Scissor([0, 8, 256, 240])),
        "{calls:?}"
    );
    let calls = e.clear(0xF0);
    assert!(
        matches!(calls[..], [Call::ClearRect(_, [0, 8, 256, 240])]),
        "{calls:?}"
    );
    e.method(0xE944, 1);
    assert_eq!(said(), [Call::Present(front)]);
    // A step of a post process there, and rows of another length, are images of their own.
    e.method(0x0204, 128 << 16);
    assert_ne!(colour_of(&e.triangle()), front);
    e.set(&[(0x0204, 240 << 16 | 8), (0x020C, 2048)]);
    assert_ne!(colour_of(&e.triangle()), front);
}

#[test]
fn a_target_read_as_a_texture() {
    let e = Engine::new(|_| {});
    let first = colour_of(&e.triangle());
    e.set(&[
        (0x0210, COLOUR + 0x10_0000),
        (DEPTH_TEST, 0),
        // The first target, as a linear A8R8G8B8 of its size.
        (UNIT, COLOUR),
        (UNIT + 0x04, 1 | 2 << 4 | (0x85 | 0x20) << 8 | 1 << 16),
        (UNIT + 0x10, 0xAAE4),
        (UNIT + 0x18, 256 << 16 | 256),
        (UNIT + 0x0C, 1 << 31),
    ]);
    let bound = |calls: &[Call]| {
        let unit = calls.iter().find_map(|c| match c {
            Call::Textures(mask, handles) if mask & 1 != 0 => Some(handles[0]),
            _ => None,
        });
        unit.expect("a texture")
    };
    assert_eq!(bound(&e.triangle()), first);
    // While it is drawn to, a copy.
    e.method(0x0210, COLOUR);
    let copy = bound(&e.triangle());
    assert_eq!(gpu().live.get(&copy), Some(&"copy"));
}

#[test]
fn a_capture_begins_as_a_start() {
    let e = Engine::new(|_| {});
    e.triangle();
    // SAFETY: as in `Engine::new`.
    unsafe {
        let mut bytes = 0;
        let now = rsx_draw_engine_capture_dispatch(&raw mut bytes);
        let copy = std::slice::from_raw_parts(now.cast::<u8>(), bytes as usize).to_vec();
        e.method(0x0220, 0);
        assert!(!cleared_colour(&e.clear(0xF3)), "no colour target");
        rsx_draw_engine_capture_reset(copy.as_ptr().cast(), bytes);
    }
    // The registers are back, and the images are made anew.
    let calls = e.triangle();
    assert!(drew(&calls));
    assert!(matches!(calls[0], Call::ClearDepth(..)), "{calls:?}");
    assert!(cleared_colour(&e.clear(0xF3)));
}

/// 248 rows from row 8 on: the target reaches to row 256, and nothing touches the first 8.
#[test]
fn a_clip_that_starts_below_the_first_row() {
    let e = Engine::new(|be| be.clear_color_rect = Some(clear_rect));
    let bits = |v: f32| v.to_bits();
    e.set(&[
        (0x0A20, bits(128.0)),
        (0x0A24, bits(128.0)),
        (0x0A30, bits(128.0)),
        (0x0A34, bits(-128.0)),
    ]);
    let place = |calls: &[Call]| {
        let row = calls.iter().find_map(|c| match c {
            Call::Epilogue(a, b) => Some((a[1], b[1])),
            _ => None,
        });
        row.expect("constants")
    };
    let whole = e.triangle();
    e.method(0x0204, 248 << 16 | 8);
    let calls = e.triangle();
    assert_eq!(colour_of(&calls), colour_of(&whole), "the same extent");
    assert!(
        calls.contains(&Call::Scissor([0, 8, 256, 248])),
        "{calls:?}"
    );
    assert_eq!(place(&whole), (1.0, 0.0));
    let cleared = e.clear(0xF0);
    assert!(
        matches!(cleared[..], [Call::ClearRect(_, [0, 8, 256, 248])]),
        "{cleared:?}"
    );
    // A scissor counts from the surface's corner too, not the clip's.
    e.set(&[(SCISSOR, 256 << 16), (SCISSOR + 4, 4 << 16)]);
    assert!(!drew(&e.triangle()));
}

#[test]
fn a_window_that_starts_inside_the_surface() {
    let e = Engine::new(|_| {});
    let bits = |v: f32| v.to_bits();
    // 256x248 pixels from the window's corner, which is at 0,8: rows 8 to 255.
    e.set(&[
        (0x0204, 248 << 16 | 8),
        (0x0A20, bits(128.0)),
        (0x0A24, bits(124.0)),
        (0x0A30, bits(128.0)),
        (0x0A34, bits(-124.0)),
        (0x02B8, 8 << 16),
    ]);
    let place = |calls: &[Call]| {
        let row = calls.iter().find_map(|c| match c {
            Call::Epilogue(a, b) => Some(([a[0], a[1]], [b[0], b[1]])),
            _ => None,
        });
        row.expect("constants")
    };
    let (scale, offset) = place(&e.triangle());
    // The rows of clip coordinates 1 and -1, down from the target's top.
    let row = |y: f32| (1.0 - (y * scale[1] + offset[1])) * 128.0;
    assert_eq!([row(1.0), row(-1.0)], [8.0, 256.0]);
    assert_eq!((scale[0], offset[0]), (1.0, 0.0));
    // A scissor of the picture's rows does not cut its last.
    e.set(&[(SCISSOR, 256 << 16), (SCISSOR + 4, 248 << 16)]);
    let calls = e.triangle();
    assert!(
        calls.contains(&Call::Scissor([0, 8, 256, 248])),
        "{calls:?}"
    );
    // Back at the corner, at the next draw.
    e.method(0x02B8, 0);
    let (_, back) = place(&e.triangle());
    assert_eq!(back[1], offset[1] + 8.0 / 128.0);
}
