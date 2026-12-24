//! Photo mode in the running game: the panel over the picture, the free camera, and saving.
//!
//! What it does to a picture (looks, lens, frame) is the `perihelion-photo` crate's. This module
//! keeps its state and joins the threads that share it:
//!
//! - the window thread gives it input ([`input`]) and opens or closes it (F2, Select + R3, the
//!   menu row a game adds with [`open`]);
//! - the game's main thread says each frame whether photo mode may be open ([`allow`]) and reads
//!   what to do to the world ([`scene`]), and its camera hook takes the free camera ([`view`]);
//! - the render thread asks for the post pass's constants ([`rsx_photo_frame`]), draws the panel
//!   ([`draw`]) and hands back a picture's pixels ([`rsx_photo_picture`]), which a thread of
//!   their own compresses and writes ([`save`]).
//!
//! A game that never calls [`allow`] has no photo mode. Closed, each per-frame call is one
//! atomic load.

pub mod draw;
pub mod input;
pub mod save;

use std::ffi::{CString, c_char, c_int};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

pub use perihelion_photo::Basis;
use perihelion_photo::camera::roll;
use perihelion_photo::frame::{CONSTANTS, constants};
use perihelion_photo::{FreeCamera, Output, Photo};

use crate::host_present::Notice;

/// How far the camera may go from where it started, in world units (about metres).
const LEASH: f32 = 40.0;
/// The game says once a frame that photo mode may be open; past this it has stopped.
const FRESH: Duration = Duration::from_millis(1000);

static OPEN: AtomicBool = AtomicBool::new(false);
static PANEL: AtomicBool = AtomicBool::new(false);
/// The renderer has asked for the photo pass, so it can draw looks and take pictures.
static RENDERER: AtomicBool = AtomicBool::new(false);

struct State {
    photo: Photo,
    camera: Option<FreeCamera>,
    /// The field of view the camera started with.
    game_fov: f32,
    last_view: Option<Instant>,
    input: input::Held,
    /// A picture was asked for; the next frame drawn is it.
    shutter: bool,
    /// Run the paused world for one game frame.
    step: bool,
    frame: u32,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// When the game last spoke, and why photo mode may not be open now (`None`: it may).
static GAME: Mutex<Option<(Instant, Option<&'static str>)>> = Mutex::new(None);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn with<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
    lock(&STATE).as_mut().map(f)
}

/// Photo mode is open: it has the input and the picture.
#[must_use]
pub fn is_open() -> bool {
    OPEN.load(Ordering::Acquire)
}

/// Its panel is on screen (not hidden to look at the picture).
#[must_use]
pub fn panel_shown() -> bool {
    is_open() && PANEL.load(Ordering::Relaxed)
}

/// What photo mode asks of the window and the options; the unit tests link without either.
mod host {
    /// The pointer is photo mode's (`open`), or the game's again.
    #[cfg(not(test))]
    pub fn pointer(open: bool) {
        use crate::host_ui::{event, update_cursor};
        if open {
            event::mouse_capture(false);
        } else {
            event::mouse_auto(event::Why::Closed);
        }
        update_cursor();
    }

    #[cfg(not(test))]
    pub fn brightness() -> i32 {
        crate::host_ui::options().brightness
    }

    #[cfg(test)]
    pub const fn pointer(_open: bool) {}

    #[cfg(test)]
    pub const fn brightness() -> i32 {
        0
    }
}

fn note(head: String) {
    crate::host_overlays::show(Notice {
        head,
        l1: String::new(),
        l2: String::new(),
    });
}

/// Why photo mode can't open now, or `None` when it can.
#[must_use]
pub fn refusal() -> Option<&'static str> {
    if !RENDERER.load(Ordering::Relaxed) {
        return Some("this renderer can't take pictures");
    }
    match *lock(&GAME) {
        Some((at, why)) if at.elapsed() < FRESH => why,
        _ => Some("not in a level"),
    }
}

/// The game has photo mode: it has spoken ([`allow`]) at least once.
fn offered() -> bool {
    lock(&GAME).is_some()
}

/// Opens photo mode, or says why not. True when it is open. In a game without it, or with it
/// turned off, its keys do nothing and say nothing.
pub fn open() -> bool {
    if is_open() {
        return true;
    }
    if !offered() {
        return false;
    }
    if let Some(why) = refusal() {
        note(format!("Photo mode isn't available: {why}"));
        return false;
    }
    *lock(&STATE) = Some(State {
        photo: Photo::default(),
        camera: None,
        game_fov: 0.0,
        last_view: None,
        input: input::Held::default(),
        shutter: false,
        step: false,
        frame: 0,
    });
    PANEL.store(true, Ordering::Relaxed);
    OPEN.store(true, Ordering::Release);
    host::pointer(true);
    eprintln!("[photo] opened");
    true
}

/// Closes photo mode; the game goes on where it was.
pub fn close() {
    if !OPEN.swap(false, Ordering::AcqRel) {
        return;
    }
    *lock(&STATE) = None;
    host::pointer(false);
    eprintln!("[photo] closed");
}

// ---------------------------------------------------------------------------------------------
// The game's side

/// What the world does while photo mode is open.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scene {
    /// Times the game's own time scale: 0 paused.
    pub time: f32,
    pub hero: bool,
    pub hud: bool,
}

/// The game, once a frame: photo mode may be open (`None`) or why not (a movie, no level).
/// Photo mode closes itself when it no longer may.
pub fn allow(refused: Option<&'static str>) {
    *lock(&GAME) = Some((Instant::now(), refused));
    if refused.is_some() && is_open() {
        // Closed here, on the game's thread: the window thread updates the pointer on its own
        // next event.
        OPEN.store(false, Ordering::Release);
        *lock(&STATE) = None;
        eprintln!("[photo] closed: {}", refused.unwrap_or_default());
    }
}

/// The game, once a frame: what to do to the world, or `None` while closed. A step asked for
/// runs the paused world for this one frame.
#[must_use]
pub fn scene() -> Option<Scene> {
    if !is_open() {
        return None;
    }
    with(|s| {
        let paused = s.photo.time.scale();
        let step = std::mem::take(&mut s.step) && paused == 0.0;
        Scene {
            time: if step { 1.0 } else { paused },
            hero: s.photo.hero,
            hud: s.photo.hud,
        }
    })
}

/// The game's camera hook, each frame it builds its view: the free camera's frame and field of
/// view (degrees) in place of the game's, or `None` to leave them.
#[must_use]
pub fn view(game: &Basis, fov: f32) -> Option<(Basis, f32)> {
    if !is_open() || !game.is_sane() || !(1.0..179.0).contains(&fov) {
        return None;
    }
    with(|s| {
        let now = Instant::now();
        let dt = s
            .last_view
            .replace(now)
            .map_or(0.0, |t| now.duration_since(t).as_secs_f32());
        let m = s.input.take_move();
        if s.camera.is_none() {
            s.game_fov = fov;
            s.photo.fov = fov.clamp(20.0, 120.0);
        }
        let cam = s.camera.get_or_insert_with(|| FreeCamera::new(game, LEASH));
        cam.update(&m, s.photo.speed, dt);
        (roll(&cam.basis(), s.photo.roll), s.photo.fov)
    })
}

// ---------------------------------------------------------------------------------------------
// The renderer's side

/// What the post pass draws with (`rsx_photo_post`): [`constants`], and the picture to read
/// back when `capture` is 1, relative to the picture's rectangle.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Post {
    pub k: [f32; CONSTANTS],
    pub capture: i32,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

/// The post pass's constants for a `w` x `h` picture, or `None` while closed.
fn frame(w: u32, h: u32) -> Option<Post> {
    if !is_open() || w == 0 || h == 0 {
        return None;
    }
    let brightness = host::brightness();
    let date = save::today_yymmdd();
    with(|s| {
        s.frame = s.frame.wrapping_add(1);
        s.input.repeat(&mut s.photo, Instant::now());
        let capture = std::mem::take(&mut s.shutter);
        let k = constants(
            &s.photo,
            &Output {
                w,
                h,
                capture,
                frame: s.frame,
                brightness,
                date,
            },
        );
        let (x, y, cw, ch) = s.photo.crop.pixels(w, h);
        let i = |v: u32| i32::try_from(v).unwrap_or(0);
        Post {
            k,
            capture: i32::from(capture),
            x: i(x),
            y: i(y),
            w: i(cw),
            h: i(ch),
        }
    })
}

/// `int rsx_photo_frame(uint32_t w, uint32_t h, rsx_photo_post* out)`: once per composed frame;
/// 1 when the photo pass draws it, with `out` filled.
///
/// # Safety
/// `out` is null or a writable [`Post`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_photo_frame(w: u32, h: u32, out: *mut Post) -> c_int {
    if !RENDERER.load(Ordering::Relaxed) {
        RENDERER.store(true, Ordering::Relaxed); // read first: the line stays shared
    }
    let Some(p) = frame(w, h) else { return 0 };
    if out.is_null() {
        return 0;
    }
    // SAFETY: as the caller promises.
    unsafe { out.write(p) };
    1
}

/// `const char* rsx_photo_hlsl(void)`: the post pass's fragment shader.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_photo_hlsl() -> *const c_char {
    static S: OnceLock<CString> = OnceLock::new();
    S.get_or_init(|| CString::new(perihelion_photo::POST_HLSL).unwrap_or_default())
        .as_ptr()
}

/// `void rsx_photo_picture(const uint8_t* rgba, uint32_t w, uint32_t h, uint32_t pitch)`: the
/// pixels a frame with `capture` read back, top row first. Copied before it returns.
///
/// # Safety
/// `rgba` is null or `h` rows of `w` RGBA8 pixels, `pitch` bytes apart.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_photo_picture(rgba: *const u8, w: u32, h: u32, pitch: u32) {
    let row = w as usize * 4;
    let pitch = pitch as usize;
    if rgba.is_null() || w == 0 || h == 0 || pitch < row {
        note("The picture couldn't be read back".into());
        return;
    }
    // SAFETY: as the caller promises; the last row needs only its own pixels.
    let all = unsafe { std::slice::from_raw_parts(rgba, pitch * (h as usize - 1) + row) };
    let rgb: Vec<u8> = all
        .chunks(pitch)
        .flat_map(|r| r[..row].as_chunks::<4>().0)
        .flat_map(|&[r, g, b, _]| [r, g, b])
        .collect();
    let spawned = std::thread::Builder::new()
        .name("photo-save".into())
        .spawn(move || match save::picture(&rgb, w, h) {
            Ok(p) => {
                eprintln!("[photo] saved {}", p.display());
                let name = p.file_name().unwrap_or_default().to_string_lossy();
                note(format!("Picture saved: {name}"));
            }
            Err(e) => {
                eprintln!("[photo] not saved: {e}");
                note(format!("The picture wasn't saved: {e}"));
            }
        });
    if let Err(e) = spawned {
        note(format!("The picture wasn't saved: {e}"));
    }
}

#[cfg(test)]
mod tests;
