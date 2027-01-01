use std::alloc::{GlobalAlloc, Layout as Room, System};
use std::cell::{Cell, RefCell};
use std::ffi::{CStr, c_char, c_void};
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::super::current::Programs;
use super::super::ffi::{
    Shaders, rsx_draw_engine_ps_salt_building, rsx_draw_engine_set_ps_replace,
    rsx_draw_engine_set_ps_salt, rsx_draw_engine_set_vs_replace,
};
use super::super::pipelines::{Ask, Config, Found, MOST, Pipelines};
use super::super::text::{Inputs, Variant, generate};
use super::current::{Memory, paint, rsx, set};
use crate::rsx::be_proxy::backend::{Backend, Enum};
use crate::rsx::dispatch::Rsx;
use crate::rsx::draw::render_state::RenderState;

struct Counting;

thread_local! {
    static ALLOCATED: Cell<u32> = const { Cell::new(0) };
}

// SAFETY: the system's allocator, counted.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, room: Room) -> *mut u8 {
        // Fails only while a thread ends.
        let _ = ALLOCATED.try_with(|n| n.set(n.get() + 1));
        // SAFETY: the caller's contract.
        unsafe { System.alloc(room) }
    }
    unsafe fn dealloc(&self, p: *mut u8, room: Room) {
        // SAFETY: the caller's contract.
        unsafe { System.dealloc(p, room) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// The salt and the hooks are the whole process's: one test at a time.
static ALONE: Mutex<()> = Mutex::new(());

/// What the backend was asked for.
#[derive(Default)]
struct Made {
    texts: Vec<(String, String)>,
    released: Vec<u32>,
    /// Creates that fail from now on.
    failing: bool,
}

thread_local! {
    static RECORDS: RefCell<Vec<Option<Inputs>>> = const { RefCell::new(Vec::new()) };
}

unsafe extern "C" fn record(inputs: *const Inputs, _: *const u8, _: *const u8) {
    // SAFETY: null or the inputs of the pipeline being made.
    RECORDS.with_borrow_mut(|r| r.push(unsafe { inputs.as_ref() }.copied()));
}

unsafe extern "C" fn create(
    user: *mut c_void,
    vs: *const c_char,
    ps: *const c_char,
    _: *const c_void,
    _: *const c_void,
    _: u32,
    _: Enum,
    _: u32,
) -> u32 {
    // SAFETY: `World::backend` set it, and the texts are C strings.
    let (made, [vs, ps]) = unsafe {
        (
            &*user.cast::<RefCell<Made>>(),
            [vs, ps].map(|p| CStr::from_ptr(p).to_str().unwrap().to_owned()),
        )
    };
    let mut made = made.borrow_mut();
    made.texts.push((vs, ps));
    if made.failing {
        0
    } else {
        made.texts.len() as u32
    }
}

unsafe extern "C" fn release(user: *mut c_void, handle: u32) {
    // SAFETY: as above.
    let made = unsafe { &*user.cast::<RefCell<Made>>() };
    made.borrow_mut().released.push(handle);
}

unsafe extern "C" fn create_3d(
    _: *mut c_void,
    _: Enum,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
) -> u32 {
    0
}

unsafe extern "C" fn upload_3d(
    _: *mut c_void,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: *const c_void,
    _: u32,
) {
}

const PLAIN: Config = Config {
    dynamic: true,
    srgb: true,
    clip: true,
};

struct World {
    rsx: Box<Rsx>,
    memory: Memory,
    shaders: Shaders,
    made: Box<RefCell<Made>>,
    be: Backend,
    state: RenderState,
    frame: u32,
    targets: u32,
    variant: Variant,
    out: Found,
    _alone: MutexGuard<'static, ()>,
}

/// Samples `unit` at the first texture coordinate into the colour, and ends.
const fn sample(unit: u32) -> [u32; 4] {
    [
        0x1700_0000 | unit << 17 | 4 << 13 | 0x1E00 | 1,
        0x1C9D_C801,
        1,
        1,
    ]
}

impl World {
    /// A draw with `program` as its fragment program; the built-in pair without one.
    fn new(config: Config, program: &[u32]) -> Self {
        let alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
        rsx_draw_engine_set_ps_salt(0);
        rsx_draw_engine_set_ps_replace(None);
        rsx_draw_engine_set_vs_replace(None);
        RECORDS.with_borrow_mut(Vec::clear);
        let mut memory = Memory::new();
        memory.put(0x1000, program);
        let mut rsx = rsx(0x1000);
        if program.is_empty() {
            set(&mut rsx, 0x08E4, 0);
        }
        let made = Box::<RefCell<Made>>::default();
        let be = Backend {
            user: (&raw const *made).cast_mut().cast(),
            pipeline_create: Some(create),
            pipeline_release: Some(release),
            texture_create_3d: Some(create_3d),
            texture_upload_3d: Some(upload_3d),
            ..Backend::EMPTY
        };
        Self {
            rsx,
            memory,
            shaders: Shaders {
                programs: Programs::default(),
                pipelines: Pipelines::new(config, Some(record)),
            },
            made,
            be,
            state: RenderState::default(),
            frame: 1,
            targets: 1,
            variant: Variant::default(),
            out: Found::default(),
            _alone: alone,
        }
    }

    fn draw(&mut self) -> bool {
        let ask = Ask {
            state: &self.state,
            format: 3,
            targets: self.targets,
            bounds: 0,
            variant: self.variant,
            frame: self.frame,
        };
        let s = &mut self.shaders;
        s.programs.read(&self.rsx, &self.memory);
        s.pipelines
            .get(&s.programs, &self.rsx, &self.be, &ask, &mut self.out)
    }

    fn handle(&mut self) -> u32 {
        if self.draw() { self.out.handle } else { 0 }
    }

    /// Unit 0: enabled, with a format word, an address word and 8 by 8 texels of `depth`.
    fn texture(&mut self, format: u32, address: u32, depth: u32) {
        set(&mut self.rsx, 0x1A04, format);
        set(&mut self.rsx, 0x1A08, address);
        set(&mut self.rsx, 0x1A0C, 1 << 31);
        set(&mut self.rsx, 0x1A18, 8 << 16 | 8);
        set(&mut self.rsx, 0x1840, depth << 20);
        self.rsx.tex_gen_all += 1;
    }

    fn made(&self) -> usize {
        self.made.borrow().texts.len()
    }
}

/// A draw like the last one: the commonest there is.
#[test]
fn a_repeated_draw_hashes_and_allocates_nothing() {
    for watch in [None, Some((1, 0))] {
        let mut w = World::new(PLAIN, &paint(7));
        w.memory.watch = watch;
        let first = w.handle();
        assert_ne!(first, 0);
        let hashed = w.shaders.pipelines.hashed;
        let before = ALLOCATED.get();
        for _ in 0..100 {
            w.frame += 1;
            assert_eq!(w.handle(), first);
        }
        assert_eq!(ALLOCATED.get() - before, 0);
        assert_eq!(w.shaders.pipelines.hashed, hashed);
        // The two lookups of draws with a replaced texture do not drive each other out.
        w.variant.msdf = 1;
        assert!(w.draw());
        w.variant.msdf = 0;
        assert!(w.draw());
        assert_eq!(w.shaders.pipelines.hashed, hashed + 1);
        // The counter does count.
        drop(std::hint::black_box(Box::new(w.frame)));
        assert_ne!(ALLOCATED.get(), before);
    }
}

#[test]
fn what_a_draw_found_is_told() {
    let mut w = World::new(PLAIN, &paint(7));
    w.texture(0x8500 | 2 << 4, 1 << 12, 1);
    assert!(w.draw());
    assert_eq!((w.out.fixed, w.out.n_constants), (0, 1));
    // SAFETY: the programs were not read again.
    assert_eq!(unsafe { *w.out.constants }[0], 7);
    assert_eq!(w.out.masks.biased, 1);
    assert_ne!(w.out.hash, 0);
    set(&mut w.rsx, 0x08E4, 0);
    assert!(w.draw());
    assert_eq!((w.out.fixed, w.out.n_constants), (1, 0));
    assert_eq!((w.out.sampled, w.out.hash), (0xFFFF, 0));
}

#[test]
fn a_new_inline_constant_is_no_new_pipeline() {
    let mut w = World::new(PLAIN, &paint(7));
    let first = w.handle();
    w.memory.put(0x1000, &paint(8));
    assert_eq!(w.handle(), first);
    // SAFETY: the programs were not read again.
    assert_eq!(unsafe { *w.out.constants }[0], 8);
    assert_eq!(w.made(), 1);
}

#[test]
fn a_failure_is_kept() {
    let mut w = World::new(PLAIN, &paint(7));
    w.made.borrow_mut().failing = true;
    assert!(!w.draw());
    w.made.borrow_mut().failing = false;
    assert!(!w.draw());
    assert_eq!(w.made(), 1);
}

/// As many pipelines as fit, each last used in the frame after the one before it.
fn full() -> World {
    let mut w = World::new(PLAIN, &[]);
    for targets in 1..=MOST as u32 {
        (w.targets, w.frame) = (targets, targets);
        assert_eq!(w.handle(), targets);
    }
    w
}

#[test]
fn a_full_table_retires_its_oldest_quarter() {
    let mut w = full();
    w.targets = MOST as u32 + 1;
    assert_ne!(w.handle(), 0);
    let quarter = MOST as u32 / 4 + 1;
    assert!(w.made.borrow().released.iter().copied().eq(1..=quarter));
    // The others are found where they are now, without another create.
    let made = w.made();
    for targets in [quarter + 1, 5000, MOST as u32] {
        w.targets = targets;
        assert_eq!(w.handle(), targets);
    }
    assert_eq!(w.made(), made);
    w.targets = 1;
    assert_eq!(w.handle(), made as u32 + 1);
}

#[test]
fn what_was_used_lately_is_not_retired() {
    let mut w = full();
    for targets in 1..=MOST as u32 {
        w.targets = targets;
        assert!(w.draw());
    }
    w.frame += 300;
    w.targets = MOST as u32 + 1;
    assert!(!w.draw());
    assert!(w.made.borrow().released.is_empty());
    w.frame += 1;
    assert!(w.draw());
}

/// The C put every last use at frame 0, where the frames start again: nothing was old enough to
/// go for 300 frames.
#[test]
fn a_full_table_still_retires_after_a_reset() {
    let mut w = full();
    w.shaders.reset(w.frame);
    w.frame = 0;
    w.targets = MOST as u32 + 1;
    assert!(w.draw());
    assert_eq!(w.made.borrow().released.first(), Some(&1));
    assert!(!w.made.borrow().released.contains(&(MOST as u32)));
}

/// Another process's registers can carry the generation numbers of the last ones.
#[test]
fn a_reset_forgets_what_generation_numbers_named() {
    let mut w = World::new(PLAIN, &sample(0));
    w.texture(0x8500 | 2 << 4, 0, 1);
    let first = w.handle();
    assert_eq!(w.shaders.programs.layout().mask, 1);
    // Reads attribute 3, and unit 0 is a cube.
    w.rsx.vp[1] = 0x0040_030D;
    set(&mut w.rsx, 0x1A04, 0x8500 | 2 << 4 | 1 << 2);
    set(&mut w.rsx, 0x0918, 8 << 16 | 8);
    set(&mut w.rsx, 0x090C, 1 << 31);
    w.shaders.reset(w.frame);
    let second = w.handle();
    assert_ne!(second, first);
    assert_eq!(w.shaders.programs.layout().mask, 8);
    assert_eq!((w.out.masks.cube, w.out.masks.vtex), (1, 1));
}

/// The C went on with the first pipeline and the failed one's flags.
#[test]
fn a_failed_second_lookup_leaves_the_first_answer() {
    let mut w = World::new(PLAIN, &sample(0));
    w.texture(0x8500 | 2 << 4, 1 << 12, 1);
    let first = w.handle();
    let before = format!("{:?}", w.out);
    w.made.borrow_mut().failing = true;
    w.variant.layered = 1;
    assert!(!w.draw());
    assert_eq!(w.out.handle, first);
    assert_eq!(format!("{:?}", w.out), before);
}

/// The recorded inputs do not say that a texture was replaced, so its text would be made anew as
/// the plain one.
#[test]
fn only_what_can_be_made_again_is_recorded() {
    let mut w = World::new(PLAIN, &sample(0));
    assert!(w.draw());
    let records = RECORDS.take();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].map(|i| (i.fixed, i.fp_bytes)), Some((0, 16)));
    assert_eq!(records[1], None);
    w.variant.msdf = 1;
    assert!(w.draw());
    assert_eq!(w.made(), 2);
    let texts = w.made.borrow().texts.clone();
    assert_ne!(texts[0].1, texts[1].1);
    assert!(RECORDS.take().iter().all(Option::is_none));
    rsx_draw_engine_set_ps_replace(Some(own_ps));
    rsx_draw_engine_set_ps_salt(1);
    w.variant.msdf = 0;
    assert!(w.draw());
    assert!(RECORDS.take().iter().all(Option::is_none));
}

thread_local! {
    /// What a hook made of a recorded program, and the salt it was told.
    static SEEN: RefCell<(String, u64)> = const { RefCell::new((String::new(), 0)) };
}

unsafe extern "C" fn own_ps(_: u64, _: *const c_char) -> *const c_char {
    rsx_draw_engine_set_ps_salt(99);
    SEEN.with_borrow_mut(|s| s.1 = rsx_draw_engine_ps_salt_building());
    c"// own rsx_fx_params rsx_samp[3]".as_ptr()
}

unsafe extern "C" fn own_vs(_: u64, _: u64, _: *const c_char, ps: *const c_char) -> *const c_char {
    // SAFETY: a C string.
    let ps = unsafe { CStr::from_ptr(ps) };
    assert!(!ps.to_bytes().starts_with(b"// own"));
    c"// ph_wind_mark\nph_wind(".as_ptr()
}

#[test]
fn a_games_own_shaders_are_used_and_their_salt_is_the_keys() {
    let mut w = World::new(PLAIN, &paint(7));
    let plain = w.handle();
    rsx_draw_engine_set_ps_replace(Some(own_ps));
    rsx_draw_engine_set_vs_replace(Some(own_vs));
    rsx_draw_engine_set_ps_salt(5);
    let own = w.handle();
    assert_ne!(own, plain);
    // The hook changed the salt, and is still told the one in the key.
    assert_eq!(SEEN.with_borrow(|s| s.1), 5);
    assert_eq!((w.out.fx, w.out.wind, w.out.sampled), (1, 3, 8));
    assert_ne!(w.handle(), own);
    rsx_draw_engine_set_ps_salt(5);
    assert_eq!(w.handle(), own);
    rsx_draw_engine_set_ps_salt(0);
    assert_eq!(w.handle(), plain);
}

fn recorded(code: &[u32; 4]) -> String {
    let words = code.map(|w| w.rotate_left(16).to_be_bytes());
    let inputs = Inputs {
        version: 2,
        fp_bytes: 16,
        dyn_tex: 1,
        ..Inputs::default()
    };
    generate(&inputs, &[], words.as_flattened(), Variant::default()).ps
}

unsafe extern "C" fn meanwhile(_: u64, _: *const c_char) -> *const c_char {
    SEEN.with_borrow_mut(|s| s.0 = recorded(&sample(0)));
    std::ptr::null()
}

/// A recorded program is made anew on another thread while the walker makes a replaced texture's
/// pipeline: here, from its hook. In C it got the replaced texture's text.
#[test]
fn a_replaced_texture_is_in_no_other_text() {
    let mut w = World::new(PLAIN, &sample(0));
    let plain = recorded(&sample(0));
    assert!(!plain.is_empty());
    rsx_draw_engine_set_ps_replace(Some(meanwhile));
    w.variant.layered = 1;
    assert!(w.draw());
    assert_eq!(SEEN.with_borrow(|s| s.0.clone()), plain);
}

/// With the modes baked in, the text holds the volume's depth.
#[test]
fn volumes_that_differ_in_depth_have_their_own_pipelines() {
    let baked = Config {
        dynamic: false,
        ..PLAIN
    };
    let mut w = World::new(baked, &sample(0));
    w.texture(0xE500 | 3 << 4, 0, 4);
    let shallow = w.handle();
    w.texture(0xE500 | 3 << 4, 0, 8);
    let deep = w.handle();
    assert!(shallow != 0 && deep != 0 && shallow != deep);
    let texts = w.made.borrow().texts.clone();
    assert_ne!(texts[0].1, texts[1].1);
}

#[test]
fn srgb_is_for_colour_of_eight_bits() {
    let mut w = World::new(PLAIN, &paint(7));
    set(&mut w.rsx, 0x1FEC, 1);
    assert!(w.draw());
    assert_eq!(w.out.srgb, 1);
    set(&mut w.rsx, 0x1D60, 0x40);
    assert!(w.draw());
    assert_eq!(w.out.srgb, 0);
}

#[test]
fn the_free_unit_is_neither_read_nor_declared() {
    let mut w = World::new(PLAIN, &sample(15));
    set(&mut w.rsx, 0x1BC4, 0x8500 | 2 << 4 | 1 << 2);
    set(&mut w.rsx, 0x1BCC, 1 << 31);
    set(&mut w.rsx, 0x1BD8, 8 << 16 | 8);
    let s = &mut w.shaders;
    s.programs.read(&w.rsx, &w.memory);
    let program = s.programs.fragment().unwrap();
    assert_eq!(s.pipelines.free_unit(program, &w.rsx, &w.be), Some(13));
}

#[test]
fn depth_as_color_is_tried_once_and_ends_with_the_backend() {
    let mut w = World::new(PLAIN, &paint(7));
    let p = &mut w.shaders.pipelines;
    let first = p.depth_as_color(&w.be);
    assert_eq!((first, p.depth_as_color(&w.be)), (Some(1), Some(1)));
    p.clear(&w.be);
    assert_eq!(w.made.borrow().released, [1]);
    w.made.borrow_mut().failing = true;
    assert_eq!(p.depth_as_color(&w.be), None);
    w.made.borrow_mut().failing = false;
    assert_eq!(p.depth_as_color(&w.be), None);
    p.clear(&w.be);
    assert_eq!(p.depth_as_color(&w.be), Some(3));
}
