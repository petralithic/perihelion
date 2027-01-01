use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_int, c_void};
use std::ptr::null;
use std::sync::RwLock;

use super::ask::{Ask, IDENTITY};
use super::cache::Textures;
use super::cache_tests::{Memory, config, key, square};
use super::pack::Pack;
use super::replace::{Given, Hooks, LAYERED, MSDF, Marks, Replacements, Rules};
use crate::rsx::be_proxy::backend::{Backend, Enum};
use crate::rsx::dispatch::ffi::Texture;
use crate::rsx::texreplace::{FMT_ASTC_4X4, FMT_BC1, FMT_BC5, FMT_BC7, FMT_R8G8B8A8};

/// What the backend is told and the hooks are asked and answer. A test runs on its own thread.
#[derive(Default)]
struct World {
    made: u32,
    /// Format, width, height, levels, crossbar and RSX format by handle.
    live: BTreeMap<u32, [u32; 6]>,
    /// Handle, level, bytes a row, rows, the first byte.
    uploads: Vec<(u32, u32, u32, u32, u8)>,
    /// Formats it has none of, and the images of them it knows of.
    lacks: Vec<u32>,
    unknown: BTreeSet<u32>,
    failed: BTreeSet<u32>,
    bound: Vec<(u32, [u32; 3])>,

    answer: c_int,
    given: Option<Given>,
    maps: Vec<Option<Given>>,
    asked: Vec<(u64, [u32; 5])>,
    dumped: Vec<(u64, [u32; 5], Vec<u8>)>,
}

thread_local!(static WORLD: RefCell<World> = RefCell::default());

fn world<T>(f: impl FnOnce(&mut World) -> T) -> T {
    WORLD.with_borrow_mut(f)
}

/// As the proxy does: a handle at once, the failure later.
unsafe extern "C" fn create(
    _: *mut c_void,
    fmt: Enum,
    w: u32,
    h: u32,
    levels: u32,
    faces: u32,
    remap: u32,
    rsx: u32,
) -> u32 {
    assert!(faces == 1 || w == 8, "only the guest has cubes");
    world(|s| {
        s.made += 1;
        let fmt = fmt as u32;
        s.live.insert(s.made, [fmt, w, h, levels, remap, rsx]);
        if s.lacks.contains(&fmt) {
            s.unknown.insert(s.made);
        }
        s.made
    })
}

unsafe extern "C" fn upload(
    _: *mut c_void,
    handle: u32,
    _: u32,
    level: u32,
    _: u32,
    _: u32,
    src: *const c_void,
    row: u32,
    rows: u32,
) {
    // SAFETY: a level has at least one byte.
    let first = unsafe { *src.cast::<u8>() };
    world(|s| s.uploads.push((handle, level, row, rows, first)));
}

unsafe extern "C" fn release(_: *mut c_void, handle: u32) {
    let was = world(|s| s.live.remove(&handle));
    assert!(was.is_some(), "{handle} released twice");
}

unsafe extern "C" fn failed(_: *mut c_void, handle: u32) -> c_int {
    world(|s| s.failed.contains(&handle)).into()
}

unsafe extern "C" fn bind_maps(_: *mut c_void, handle: u32, maps: *const u32) {
    // SAFETY: three handles.
    let maps = unsafe { *maps.cast::<[u32; 3]>() };
    world(|s| s.bound.push((handle, maps)));
}

fn sync() {
    world(|s| {
        let known = std::mem::take(&mut s.unknown);
        s.failed.extend(known);
    });
}

const GPU: Backend = Backend {
    texture_create: Some(create),
    texture_upload: Some(upload),
    texture_release: Some(release),
    texture_failed: Some(failed),
    texture_maps: Some(bind_maps),
    ..Backend::EMPTY
};

unsafe extern "C" fn whole(
    key: u64,
    fmt: u32,
    w: u32,
    h: u32,
    levels: u32,
    formats: u32,
    out: *mut Given,
) -> c_int {
    world(|s| {
        s.asked.push((key, [fmt, w, h, levels, formats]));
        if let Some(given) = s.given {
            // SAFETY: room for one.
            unsafe { out.write(given) };
        }
        s.answer
    })
}

unsafe extern "C" fn single(
    key: u64,
    fmt: u32,
    w: u32,
    h: u32,
    levels: u32,
    out_w: *mut u32,
    out_h: *mut u32,
    flags: *mut u32,
) -> *const c_void {
    world(|s| {
        s.asked.push((key, [fmt, w, h, levels, 0]));
        s.given.map_or(null(), |g| {
            // SAFETY: room for one each.
            unsafe {
                out_w.write(g.w);
                out_h.write(g.h);
                flags.write(g.flags);
            }
            g.data
        })
    })
}

unsafe extern "C" fn maps(
    key: u64,
    fmt: u32,
    w: u32,
    h: u32,
    levels: u32,
    formats: u32,
    out: *mut Given,
) -> u32 {
    world(|s| {
        s.asked.push((key, [fmt, w, h, levels, formats]));
        let mut have = 0;
        for (i, map) in s.maps.iter().enumerate() {
            if let Some(map) = map {
                // SAFETY: room for three.
                unsafe { out.add(i).write(*map) };
                have |= 1 << i;
            }
        }
        have
    })
}

unsafe extern "C" fn dump(
    key: u64,
    fmt: u32,
    w: u32,
    h: u32,
    pitch: u32,
    remap: u32,
    src: *const u8,
    len: usize,
) {
    // SAFETY: `len` bytes for the call.
    let bytes = unsafe { std::slice::from_raw_parts(src, len) }.to_vec();
    world(|s| s.dumped.push((key, [fmt, w, h, pitch, remap], bytes)));
}

static TEXELS: [u8; 4096] = {
    let mut t = [0; 4096];
    let mut i = 0;
    while i < t.len() {
        t[i] = (i / 16) as u8;
        i += 1;
    }
    t
};

fn image(fmt: u32, side: u32, levels: u32) -> Given {
    Given {
        fmt,
        w: side,
        h: side,
        levels,
        data: TEXELS.as_ptr().cast(),
        len: TEXELS.len() as u64,
        flags: 0,
    }
}

const RULES: Rules = Rules {
    dynamic: true,
    most: usize::MAX,
    late: 16,
};

const WHOLE: Hooks = Hooks {
    whole: Some(whole),
    ..Hooks::NONE
};

/// A cache with the hooks, and the game's memory.
struct Game {
    all: Textures<Replacements>,
    hooks: &'static RwLock<Hooks>,
    mem: Memory,
    frame: u32,
}

impl Game {
    fn new(hooks: Hooks, rules: Rules) -> Self {
        let hooks = Box::leak(Box::new(RwLock::new(hooks)));
        let pack = Replacements::new(hooks, rules, sync);
        Self {
            all: Textures::new(config(4096, 4096, 1 << 30), pack),
            hooks,
            mem: Memory::new(&[Some(0), Some(1)], true),
            frame: 0,
        }
    }
    /// Its image in the next frame.
    fn next(&mut self, t: &Texture) -> u32 {
        self.frame += 1;
        let ask = Ask::fragment(t, true, true).unwrap();
        self.all.get(&ask, self.frame, &self.mem, &GPU).handle
    }
}

/// The key of 64 zero bytes.
fn zero() -> u64 {
    key(&[0; 64])
}

fn live(handle: u32) -> [u32; 6] {
    world(|s| s.live[&handle])
}

const ALL: u32 = 1 << 3 | 1 << 4 | 1 << 5 | 1 << 6 | 1 << 13 | 1 << 14 | 1 << 15 | 1 << 16;

/// Players' packs are found by these.
#[test]
fn a_hook_is_told_what_the_c_told_it() {
    let t = Texture {
        mipmaps: 9,
        remap: 0x5_AA1B,
        ..square(0, 8)
    };
    let mut g = Game::new(WHOLE, RULES);
    g.next(&t);
    // All nine levels, though there are four.
    assert_eq!(world(|s| s.asked[0].1), [0xA1, 8, 8, 9, ALL]);
    let one = square(0, 8);
    g.next(&one);
    assert_eq!(world(|s| s.asked[1]), (zero(), [0xA1, 8, 8, 1, ALL]));
    // A stacked volume is told as the one image it is.
    let stacked = Texture {
        dimension: 3,
        depth: 2,
        height: 2,
        mipmaps: 3,
        ..one
    };
    g.next(&stacked);
    assert_eq!(world(|s| s.asked[2]), (key(&[0; 32]), [0xA1, 8, 4, 1, ALL]));

    let mut g = Game::new(
        Hooks {
            single: Some(single),
            ..Hooks::NONE
        },
        RULES,
    );
    g.next(&one);
    assert_eq!(world(|s| s.asked[3]), (zero(), [0xA1, 8, 8, 1, 0]));
}

#[test]
fn an_image_goes_up_with_its_levels() {
    world(|s| (s.answer, s.given) = (1, Some(image(FMT_BC1, 16, 3))));
    let mut g = Game::new(WHOLE, RULES);
    let t = Texture {
        remap: 0xAA1B,
        ..square(0, 8)
    };
    let handle = g.next(&t);
    assert_eq!(live(handle), [FMT_BC1, 16, 16, 3, 0xAA1B, 0xA1]);
    // Blocks of 8 bytes: 128 bytes, then 32.
    let levels = [
        (handle, 0, 32, 4, 0),
        (handle, 1, 16, 2, 8),
        (handle, 2, 8, 1, 10),
    ];
    assert_eq!(world(|s| s.uploads.clone()), levels);
    g.mem.write(0, 1);
    world(|s| s.answer = 0);
    let ours = g.next(&t);
    assert_eq!(
        world(|s| s.live.keys().copied().collect::<Vec<_>>()),
        [ours]
    );
}

#[test]
fn an_image_that_cannot_be_is_the_guests() {
    let short = Given {
        len: 1023,
        ..image(FMT_R8G8B8A8, 16, 1)
    };
    let none = Given {
        data: null(),
        ..image(FMT_R8G8B8A8, 16, 1)
    };
    let layers = Given {
        flags: LAYERED,
        ..image(FMT_BC7, 16, 1)
    };
    let bad = [
        short,
        none,
        layers,
        image(FMT_R8G8B8A8, 16, 0),
        image(FMT_R8G8B8A8, 16, 6),
        image(FMT_R8G8B8A8, 0, 1),
        image(2, 16, 1),
        image(35, 16, 1),
        image(u32::MAX, 16, 1),
    ];
    for given in bad {
        world(|s| (s.answer, s.given) = (1, Some(given)));
        let handle = Game::new(WHOLE, RULES).next(&square(0, 8));
        assert_eq!(live(handle)[5], 0xA1, "{given:?}");
        assert_eq!(live(handle)[1], 8, "{given:?}");
    }
}

#[test]
fn the_single_hook_gives_a_level_of_rgba() {
    world(|s| s.given = Some(image(0, 16, 0)));
    let hooks = Hooks {
        single: Some(single),
        maps: Some(maps),
        ..Hooks::NONE
    };
    let mut g = Game::new(hooks, RULES);
    let handle = g.next(&square(0, 8));
    assert_eq!(live(handle), [FMT_R8G8B8A8, 16, 16, 1, 0xAAE4, 0xA1]);
    assert_eq!(world(|s| s.uploads.clone()), [(handle, 0, 64, 16, 0)]);
    assert_eq!(
        world(|s| (s.asked.len(), s.made)),
        (1, 1),
        "no maps, no probe"
    );
    // With the other set it is not asked.
    world(|s| s.answer = 0);
    g.hooks.write().unwrap().whole = Some(whole);
    g.next(&square(64, 8));
    assert_eq!(
        world(|s| s.asked[1..].to_vec()),
        [(zero(), [0xA1, 8, 8, 1, ALL])]
    );
}

/// The C took a handle for an image. The proxy gives one for everything, so BC7 was offered to
/// devices without it, and its images failed and were made again without end.
#[test]
fn only_formats_the_device_has_are_offered() {
    world(|s| {
        s.lacks = vec![FMT_BC7, FMT_BC5];
        (s.answer, s.given) = (1, Some(image(FMT_BC7, 16, 1)));
    });
    let mut g = Game::new(WHOLE, RULES);
    let t = square(0, 8);
    let handle = g.next(&t);
    let has = ALL & !(1 << FMT_BC7 | 1 << FMT_BC5);
    assert_eq!(world(|s| s.asked[0].1[4]), has);
    assert_eq!(live(handle)[1], 8, "given all the same: the guest's");
    assert_eq!(world(|s| s.live.len()), 1, "what was probed is released");
    let made = world(|s| s.made);
    for _ in 0..100 {
        assert_eq!(g.next(&t), handle);
    }
    g.next(&square(64, 8));
    assert_eq!(
        world(|s| (s.made, s.asked.len())),
        (made + 1, 2),
        "probed once"
    );
}

/// The C kept them for the program's life, whatever the next backend was.
#[test]
fn formats_go_with_a_shutdown_but_not_with_a_clear() {
    world(|s| s.lacks = vec![FMT_ASTC_4X4]);
    let mut g = Game::new(WHOLE, RULES);
    g.next(&square(0, 8));
    world(|s| s.lacks = vec![FMT_BC1]);
    g.all.clear(&GPU);
    g.next(&square(0, 8));
    g.all.clear(&GPU);
    let mut g = Game::new(WHOLE, RULES);
    g.next(&square(0, 8));
    let formats = world(|s| s.asked.iter().map(|a| a.1[4]).collect::<Vec<_>>());
    let [no_astc, no_bc1] = [FMT_ASTC_4X4, FMT_BC1].map(|f| ALL & !(1 << f));
    assert_eq!(formats, [no_astc, no_astc, no_bc1]);
}

/// The C had 64 places for them; the rest stayed the game's bitmaps.
#[test]
fn any_number_of_them_can_be_msdfs() {
    let field = Given {
        flags: MSDF,
        ..image(FMT_R8G8B8A8, 16, 1)
    };
    world(|s| (s.answer, s.given) = (1, Some(field)));
    let mut g = Game::new(WHOLE, RULES);
    let all: Vec<_> = (0..100).map(|i| g.next(&square(i * 64, 8))).collect();
    // Read as they are, not through the texture's crossbar.
    let identity = u32::from(IDENTITY);
    assert_eq!(live(all[99]), [FMT_R8G8B8A8, 16, 16, 1, identity, 0x85]);
    let layers = Given {
        flags: LAYERED | MSDF,
        ..field
    };
    world(|s| s.given = Some(layers));
    let layered = g.next(&square(100 * 64, 8));
    world(|s| s.given = Some(image(FMT_R8G8B8A8, 16, 1)));
    let plain = g.next(&square(101 * 64, 8));
    let units = [0, all[99], plain, layered, 9999, all[0]];
    let marks = |g: &mut Game| g.all.pack().marks(&units);
    let want = Marks {
        layered: 0b1000,
        msdf: 0b10_0010,
    };
    assert_eq!(marks(&mut g), want);
    g.all.clear(&GPU);
    assert_eq!(marks(&mut g), Marks::default(), "a handle can come back");
}

/// Without the dynamic texture modes no program decodes them.
#[test]
fn an_msdf_needs_the_dynamic_modes() {
    let field = Given {
        flags: MSDF,
        ..image(FMT_R8G8B8A8, 16, 1)
    };
    world(|s| (s.answer, s.given) = (1, Some(field)));
    let rules = Rules {
        dynamic: false,
        ..RULES
    };
    for hooks in [
        WHOLE,
        Hooks {
            single: Some(single),
            ..Hooks::NONE
        },
    ] {
        let handle = Game::new(hooks, rules).next(&square(0, 8));
        assert_eq!(live(handle)[1], 8);
    }
}

#[test]
fn material_maps_come_and_go_with_their_image() {
    let field = Given {
        flags: MSDF,
        ..image(FMT_R8G8B8A8, 16, 1)
    };
    world(|s| {
        (s.answer, s.given) = (1, Some(field));
        // The second is not one the backend has.
        s.maps = vec![Some(image(FMT_BC5, 16, 2)), Some(image(2, 4, 1)), None];
    });
    let hooks = Hooks {
        maps: Some(maps),
        ..WHOLE
    };
    let mut g = Game::new(hooks, RULES);
    let handle = g.next(&square(0, 8));
    let (asked, bound) = world(|s| (s.asked.clone(), s.bound.clone()));
    assert_eq!(
        asked[1], asked[0],
        "with the guest's format, not the field's"
    );
    assert_eq!(bound, [(handle, [handle + 1, 0, 0])]);
    let identity = u32::from(IDENTITY);
    assert_eq!(live(handle + 1), [FMT_BC5, 16, 16, 2, identity, 0x88]);
    g.all.clear(&GPU);
    assert_eq!(world(|s| s.live.len()), 0);
}

#[test]
fn a_late_image_is_asked_for_with_the_same_words() {
    world(|s| s.answer = 2);
    let mut g = Game::new(WHOLE, RULES);
    let t = square(0, 8);
    let ours = g.next(&t);
    assert_eq!(live(ours)[1], 8);
    world(|s| (s.answer, s.given) = (1, Some(image(FMT_BC7, 16, 1))));
    assert!(g.all.poll(g.frame, 1, &GPU));
    let asked = world(|s| s.asked.clone());
    assert_eq!((asked.len(), asked[0]), (2, asked[1]));
    let theirs = g.next(&t);
    assert_eq!((live(theirs)[0], world(|s| s.live.len())), (FMT_BC7, 1));
}

#[test]
fn no_more_images_than_there_may_be() {
    world(|s| (s.answer, s.given) = (1, Some(image(FMT_BC1, 16, 1))));
    let rules = Rules { most: 1, ..RULES };
    let mut g = Game::new(WHOLE, rules);
    let theirs = g.next(&square(0, 8));
    let ours = g.next(&square(64, 8));
    assert_eq!([live(theirs)[1], live(ours)[1]], [16, 8]);
    assert!(!g.all.pack().asks());
    g.all.clear(&GPU);
    assert!(g.all.pack().asks());
}

#[test]
fn a_dump_gets_each_texture_and_its_bytes() {
    world(|s| (s.answer, s.given) = (1, Some(image(FMT_BC1, 16, 1))));
    let hooks = Hooks {
        dump: Some(dump),
        ..WHOLE
    };
    let mut g = Game::new(hooks, RULES);
    let t = Texture {
        pitch: 16,
        remap: 0x5_AA1B,
        ..square(0, 8)
    };
    g.next(&t);
    g.next(&t);
    let len = Ask::fragment(&t, true, true).unwrap().id.range().len as usize;
    let args = [0xA1, 8, 8, 16, 0xAA1B];
    let first = (key(&vec![0; len]), args, vec![0; len]);
    assert_eq!(
        world(|s| s.dumped.clone()),
        [first],
        "once, replaced or not"
    );
    assert!(g.all.pack().dumping());
    g.mem.write(3, 7);
    g.next(&t);
    let second = world(|s| s.dumped[1].clone());
    assert_eq!((second.0, second.2[3]), (key(&second.2), 7));
    // Not a cube, and nothing once the hook is gone.
    g.next(&Texture {
        cubemap: 1,
        ..square(0, 8)
    });
    g.hooks.write().unwrap().dump = None;
    g.next(&square(64, 8));
    assert_eq!(world(|s| s.dumped.len()), 2);
    assert!(!g.all.pack().dumping());
}

#[test]
fn rules() {
    let with = |value: Option<&'static str>| Rules::new(move |_| value.map(str::to_owned), true);
    let none = with(None);
    assert_eq!((none.most, none.late), (16_384, 16));
    let zero = with(Some("0"));
    assert_eq!((zero.most, zero.late), (usize::MAX, 0));
    assert_eq!(with(Some("x")), none);
    assert_eq!(with(Some("40")).late, 40);
    let g = Game::new(Hooks::NONE, none);
    let mut all = g.all;
    assert_eq!(all.pack().late(), 16);
    g.hooks.write().unwrap().late = Some(0);
    assert_eq!(all.pack().late(), 0, "the game's word");
}
