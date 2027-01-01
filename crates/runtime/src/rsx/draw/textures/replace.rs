//! The game's images in place of its textures: the [`Pack`] made of the hooks a game or a mod sets
//! (`rsx_draw_engine.h`, from `rsx_draw_engine_set_texture_replace` on).
//!
//! Players' packs name their images by what the hooks are told: the key, the format byte, the width,
//! the height and the level count of [`Wanted`]. None of it may change.

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::ptr::null;
use std::sync::{PoisonError, RwLock};

use super::ask::IDENTITY;
use super::config::digits;
use super::pack::{Answer, Pack, Wanted};
use crate::rsx::be_proxy::backend::Backend;
use crate::rsx::texreplace::{
    FMT_ASTC_4X4, FMT_BC1, FMT_BC2, FMT_BC3, FMT_BC4, FMT_BC5, FMT_BC7, FMT_R8G8B8A8, Maps,
    cap_from, level,
};

/// `rsx_tex_image`: an image as a hook gives it, its levels back to back, the largest first.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Given {
    pub fmt: u32,
    pub w: u32,
    pub h: u32,
    pub levels: u32,
    pub data: *const c_void,
    /// Bytes at `data`.
    pub len: u64,
    /// [`MSDF`] or [`LAYERED`].
    pub flags: u32,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<Given>() == 40);

impl Given {
    pub const NONE: Self = Self {
        fmt: 0,
        w: 0,
        h: 0,
        levels: 0,
        data: null(),
        len: 0,
        flags: 0,
    };
}

/// `RSX_TEX_REPLACE_MSDF` and `RSX_TEX_REPLACE_LAYERED`.
pub const MSDF: u32 = 1;
pub const LAYERED: u32 = 2;

/// `RSX_TEX_REPLACE_READY` and `RSX_TEX_REPLACE_PENDING`.
const READY: c_int = 1;
const PENDING: c_int = 2;

/// `rsx_tex_replace_fn`: key, format byte, width, height, levels; the image's width, height, flags.
pub type Single =
    unsafe extern "C" fn(u64, u32, u32, u32, u32, *mut u32, *mut u32, *mut u32) -> *const c_void;
/// `rsx_tex_replace2_fn`: the same five and the formats there are.
pub type Whole = unsafe extern "C" fn(u64, u32, u32, u32, u32, u32, *mut Given) -> c_int;
/// `rsx_tex_maps_fn`: as [`Whole`], for three images.
pub type Material = unsafe extern "C" fn(u64, u32, u32, u32, u32, u32, *mut Given) -> u32;
/// `rsx_tex_dump_fn`: key, format byte, width, height, pitch, crossbar, the bytes and their count.
pub type Dump = unsafe extern "C" fn(u64, u32, u32, u32, u32, u32, *const u8, usize);

/// What the game set, from any thread. It holds for textures made after that.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hooks {
    /// One level of RGBA8. Asked only without `whole`.
    pub single: Option<Single>,
    /// Any format and its levels, now or later.
    pub whole: Option<Whole>,
    /// The material maps beside an image of `whole`'s.
    pub maps: Option<Material>,
    pub dump: Option<Dump>,
    /// How many images that come late are asked for in a frame, before the environment's say.
    pub late: Option<u32>,
}

impl Hooks {
    pub const NONE: Self = Self {
        single: None,
        whole: None,
        maps: None,
        dump: None,
        late: None,
    };
}

pub static HOOKS: RwLock<Hooks> = RwLock::new(Hooks::NONE);

/// Read once, when the pack is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rules {
    /// Texture modes are constants of the draw: only then can a program decode an MSDF or layers.
    pub dynamic: bool,
    /// `RSX_TEX_REPLACE_MAX`: images there may be.
    pub most: usize,
    /// `RSX_TEX_REPLACE_PENDING_MAX`: [`Hooks::late`] when the game set none.
    pub late: usize,
}

impl Rules {
    #[must_use]
    pub fn new(var: impl Fn(&str) -> Option<String>, dynamic: bool) -> Self {
        let late = var("RSX_TEX_REPLACE_PENDING_MAX");
        Self {
            dynamic,
            most: cap_from(var("RSX_TEX_REPLACE_MAX").as_deref()),
            late: late.as_deref().and_then(digits).map_or(16, |n| n as usize),
        }
    }
}

/// What an image holds, and so how a program reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Colour,
    Msdf,
    Layered,
}

impl Kind {
    const fn of(flags: u32) -> Self {
        if flags & LAYERED != 0 {
            Self::Layered
        } else if flags & MSDF != 0 {
            Self::Msdf
        } else {
            Self::Colour
        }
    }
}

struct Image {
    kind: Kind,
    /// Its material maps' handles, 0 for none.
    maps: Maps,
}

/// Units, a bit each, that are bound to an image a program must decode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Marks {
    pub layered: u32,
    pub msdf: u32,
}

pub struct Replacements {
    hooks: &'static RwLock<Hooks>,
    rules: Rules,
    /// Waits until the backend has done all it was told: only then does it know what failed.
    sync: fn(),
    /// A bit for each format the backend makes images of, once it was asked.
    formats: Option<u32>,
    images: HashMap<u32, Image>,
    /// Those of them that are not [`Kind::Colour`].
    marked: usize,
}

/// The formats an image may come in besides RGBA8, which every backend has.
const COMPRESSED: [u32; 7] = [
    FMT_BC1,
    FMT_BC2,
    FMT_BC3,
    FMT_BC5,
    FMT_BC7,
    FMT_ASTC_4X4,
    FMT_BC4,
];

/// `SET_TEXTURE_FORMAT`'s A8R8G8B8, for images that are not what the guest's format says.
const A8R8G8B8: u32 = 0x85;
/// Its G8B8, which a material map is made as.
const G8B8: u32 = 0x88;

fn release(be: &Backend, handle: u32) {
    if let Some(release) = be.texture_release {
        // SAFETY: the live backend's function with its own `user`, and a handle it gave.
        unsafe { release(be.user, handle) };
    }
}

impl Replacements {
    #[must_use]
    pub fn new(hooks: &'static RwLock<Hooks>, rules: Rules, sync: fn()) -> Self {
        Self {
            hooks,
            rules,
            sync,
            formats: None,
            images: HashMap::new(),
            marked: 0,
        }
    }

    /// A copy: a hook may set another while it runs.
    fn hooks(&self) -> Hooks {
        *self.hooks.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether texture modes are constants of the draw.
    #[must_use]
    pub const fn dynamic(&self) -> bool {
        self.rules.dynamic
    }

    /// How many images that come late to ask for in a frame, 0 for none now.
    #[must_use]
    pub fn late(&self) -> usize {
        self.hooks()
            .late
            .map_or(self.rules.late, |late| late as usize)
    }

    /// Whether the textures are being dumped.
    #[must_use]
    pub fn dumping(&self) -> bool {
        self.hooks().dump.is_some()
    }

    /// Which of `units`, the handles bound to them, hold an MSDF or layers.
    #[must_use]
    pub fn marks(&self, units: &[u32]) -> Marks {
        let mut marks = Marks::default();
        if self.marked == 0 {
            return marks;
        }
        for (u, handle) in units.iter().enumerate() {
            match self.images.get(handle).map(|i| i.kind) {
                Some(Kind::Layered) => marks.layered |= 1 << u,
                Some(Kind::Msdf) => marks.msdf |= 1 << u,
                Some(Kind::Colour) | None => {}
            }
        }
        marks
    }

    /// The formats the backend has, a bit each: a small image is made of every one, once.
    ///
    /// A handle does not mean there is an image. A backend on a thread of its own gives the handle
    /// first and finds out later.
    fn formats(&mut self, be: &Backend) -> u32 {
        if let Some(formats) = self.formats {
            return formats;
        }
        let mut formats = 1 << FMT_R8G8B8A8;
        if let Some(create) = be.texture_create {
            // SAFETY: the live backend's function with its own `user`.
            let make = |fmt| unsafe { create(be.user, fmt as _, 4, 4, 1, 1, 0, 0) };
            let made = COMPRESSED.map(|fmt| (fmt, make(fmt)));
            (self.sync)();
            for (fmt, handle) in made.into_iter().filter(|&(_, handle)| handle != 0) {
                let failed = be
                    .texture_failed
                    // SAFETY: as above, and a handle it gave.
                    .is_some_and(|failed| unsafe { failed(be.user, handle) } != 0);
                if !failed {
                    formats |= 1 << fmt;
                }
                release(be, handle);
            }
        }
        self.formats = Some(formats);
        formats
    }

    /// `g` as an image of the backend's. None when the backend does not have its format, its levels
    /// are more than its bytes, or none could be made.
    ///
    /// # Safety
    ///
    /// `g.data` is null or points to `g.len` readable bytes.
    unsafe fn upload(be: &Backend, formats: u32, g: &Given, remap: u16, fmt: u32) -> Option<u32> {
        let offered = g.fmt < 32 && formats >> g.fmt & 1 != 0;
        if g.data.is_null() || !(1..=16).contains(&g.levels) || !offered {
            return None;
        }
        let last = level(g.fmt, g.w, g.h, g.levels - 1)?;
        let size = u64::from(last.row_bytes) * u64::from(last.rows);
        if last.offset.checked_add(size)? > g.len {
            return None;
        }
        let (create, upload) = (be.texture_create?, be.texture_upload?);
        // SAFETY: the live backend's function with its own `user`.
        let handle = unsafe {
            let remap = u32::from(remap);
            create(be.user, g.fmt as _, g.w, g.h, g.levels, 1, remap, fmt)
        };
        if handle == 0 {
            return None;
        }
        for (i, l) in (0..g.levels).filter_map(|i| Some((i, level(g.fmt, g.w, g.h, i)?))) {
            // SAFETY: as above; the level ends within `g.len` bytes, as the last one does.
            unsafe {
                let src = g.data.byte_add(l.offset as usize);
                upload(be.user, handle, 0, i, l.w, l.h, src, l.row_bytes, l.rows);
            }
        }
        Some(handle)
    }

    /// `g` in place of the texture `wanted`, if a program can read it.
    ///
    /// An MSDF or layers are the picture as the game shows it, so the texture's crossbar and format
    /// do not apply to them.
    ///
    /// # Safety
    ///
    /// As [`Self::upload`].
    unsafe fn add(
        &mut self,
        be: &Backend,
        formats: u32,
        g: &Given,
        wanted: &Wanted<'_>,
    ) -> Option<u32> {
        let kind = Kind::of(g.flags);
        let (remap, fmt) = match kind {
            Kind::Colour => (wanted.id.remap, wanted.id.format),
            _ if self.rules.dynamic && g.fmt == FMT_R8G8B8A8 => (IDENTITY, A8R8G8B8),
            _ => return None,
        };
        // SAFETY: the caller's contract.
        let handle = unsafe { Self::upload(be, formats, g, remap, fmt) }?;
        let maps = Maps::default();
        self.images.insert(handle, Image { kind, maps });
        self.marked += usize::from(kind != Kind::Colour);
        Some(handle)
    }

    /// Asks for the material maps of the image `handle` just made for `wanted`.
    fn add_maps(
        &mut self,
        be: &Backend,
        formats: u32,
        hook: Material,
        handle: u32,
        w: &Wanted<'_>,
    ) {
        let Some(bind) = be.texture_maps else {
            return;
        };
        let mut given = [Given::NONE; 3];
        let (id, out) = (w.id, given.as_mut_ptr());
        // SAFETY: the game's hook, with room for the three images it may fill.
        let have = unsafe { hook(w.key, id.format, id.w, id.h, w.levels, formats, out) };
        let mut maps = Maps::default();
        for (i, (map, g)) in maps.iter_mut().zip(&given).enumerate() {
            if have >> i & 1 != 0 {
                // SAFETY: the hook says it filled this one, whose bytes stay.
                let made = unsafe { Self::upload(be, formats, g, IDENTITY, G8B8) };
                *map = made.unwrap_or(0);
            }
        }
        if maps == Maps::default() {
            return;
        }
        // SAFETY: the live backend's function with its own `user`, and handles it gave.
        unsafe { bind(be.user, handle, maps.as_ptr()) };
        if let Some(image) = self.images.get_mut(&handle) {
            image.maps = maps;
        }
    }

    fn whole(&mut self, be: &Backend, hooks: &Hooks, hook: Whole, w: &Wanted<'_>) -> Answer {
        let formats = self.formats(be);
        let (id, mut given) = (w.id, Given::NONE);
        // SAFETY: the game's hook, with room for the image it may fill.
        let answer = unsafe {
            let out = &raw mut given;
            hook(w.key, id.format, id.w, id.h, w.levels, formats, out)
        };
        match answer {
            READY => {
                // SAFETY: the hook says it filled it; its bytes stay for good.
                let Some(handle) = (unsafe { self.add(be, formats, &given, w) }) else {
                    return Answer::Nothing;
                };
                if let Some(maps) = hooks.maps {
                    self.add_maps(be, formats, maps, handle, w);
                }
                Answer::Image(handle)
            }
            PENDING => Answer::Later,
            _ => Answer::Nothing,
        }
    }

    fn single(&mut self, be: &Backend, hook: Single, w: &Wanted<'_>) -> Answer {
        let id = w.id;
        let mut g = Given {
            fmt: FMT_R8G8B8A8,
            levels: 1,
            ..Given::NONE
        };
        // SAFETY: the game's hook, with room for the three numbers it may fill.
        g.data = unsafe {
            let (iw, ih, flags) = (&raw mut g.w, &raw mut g.h, &raw mut g.flags);
            hook(w.key, id.format, id.w, id.h, w.levels, iw, ih, flags)
        };
        // As many as there must be: this hook does not say.
        g.len = u64::from(g.w).saturating_mul(g.h.into()).saturating_mul(4);
        // SAFETY: the hook gives rows of that size, which stay for good.
        unsafe { self.add(be, 1 << FMT_R8G8B8A8, &g, w) }.map_or(Answer::Nothing, Answer::Image)
    }
}

impl Pack for Replacements {
    fn asks(&self) -> bool {
        let hooks = self.hooks();
        (hooks.whole.is_some() || hooks.single.is_some()) && self.images.len() < self.rules.most
    }

    fn find(&mut self, be: &Backend, wanted: &Wanted<'_>) -> Answer {
        let hooks = self.hooks();
        match (hooks.whole, hooks.single) {
            (Some(hook), _) => self.whole(be, &hooks, hook, wanted),
            (None, Some(hook)) => self.single(be, hook, wanted),
            (None, None) => Answer::Nothing,
        }
    }

    fn released(&mut self, be: &Backend, handle: u32) {
        let Some(image) = self.images.remove(&handle) else {
            return;
        };
        self.marked -= usize::from(image.kind != Kind::Colour);
        for map in image.maps.into_iter().filter(|&map| map != 0) {
            release(be, map);
        }
    }

    fn dumps(&self) -> bool {
        self.dumping()
    }

    fn dump(&mut self, w: &Wanted<'_>, bytes: &[u8]) {
        let (id, Some(hook)) = (w.id, self.hooks().dump) else {
            return;
        };
        let (remap, src) = (id.remap.into(), bytes.as_ptr());
        // SAFETY: the game's hook, with the bytes it may read during the call.
        unsafe {
            hook(
                w.key,
                id.format,
                id.w,
                id.h,
                id.pitch,
                remap,
                src,
                bytes.len(),
            );
        }
    }
}
