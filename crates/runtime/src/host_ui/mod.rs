//! The in-game Settings menu and the host's on-screen display (`libs/video/rsx_host_ui.h`):
//! the options and their settings file, the game window's mode, the menu's pages and rows and
//! what a press does, its input ([`event`]), its layout and vertices ([`layout`]) and the
//! `APH_UI_FILE` test hook ([`script`]). Ported from `libs/video/rsx_host_ui.c`, which is gone.
//!
//! The renderer's window thread calls [`event`] with each SDL event and builds the overlay on
//! its render thread; game threads read the options. Each piece of state sits behind its own
//! lock, held only while it is copied, so a call out (the window, the game) never runs under
//! one.
//!
//! Without SDL (a build with no window) the options come from the environment and nothing is
//! drawn.

pub mod cutscene;
mod draw;
pub mod event;
pub mod game_menu;
pub mod items;
pub mod layout;
pub mod menu;
#[cfg(test)]
mod picture;
pub mod script;
pub mod sdl;
#[cfg(test)]
mod stand_in;
pub mod swf_font;
pub mod text;
pub mod words;

use std::ffi::{CString, c_char, c_int, c_uint};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::host_options::{DISPLAY_EXCLUSIVE, DISPLAY_WINDOWED, HostOptions};
use sdl::Win;

/// Phones and tablets: rows sized for a finger, the list scrolls and a tap acts on lifting.
pub const TOUCH_UI: bool = cfg!(any(target_os = "android", target_os = "ios"));

/// The default windows, largest last.
const WINDOWS: [(i32, i32); 6] = [
    (1280, 720),
    (1600, 900),
    (1920, 1080),
    (2560, 1440),
    (3200, 1800),
    (3840, 2160),
];

// ---------------------------------------------------------------------------------------------
// What the game and the rest of the toolkit provide

unsafe extern "C" {
    fn aph_fps_cap_parse(text: *const c_char) -> c_int;
    fn aph_fps_cap_setting(cap: c_int, out: *mut c_char, n: usize);
    /// The game's look, 0 Classic or 1 Remastered; flipping it (F4 and the Look row).
    fn aph_remaster_look() -> c_int;
    fn aph_look_key();
    /// Read live by the SPU lanes, the present pacing and the draw engine.
    static g_aph_spu_spin_us: AtomicI32;
    static g_aph_present_pace: AtomicI32;
    static g_aph_bloom: AtomicI32;
}

/// Hands the touch controls their setting.
#[cfg(target_os = "android")]
fn set_touch_mode(mode: i32) {
    if let Some(t) = crate::touch::controls() {
        t.set_mode(mode);
    }
}

/// `volatile int g_aph_kbm_on`: keyboard and mouse play is on (cellPad sets it).
#[unsafe(no_mangle)]
pub static g_aph_kbm_on: AtomicI32 = AtomicI32::new(0);
/// `volatile int g_rsx_present_vsync`: the renderer's present limit, for the frame-rate cap's
/// text (-1 unknown).
#[unsafe(no_mangle)]
pub static g_rsx_present_vsync: AtomicI32 = AtomicI32::new(-1);
/// `int g_rsx_tex_quality_floor`: the lowest texture quality the renderer allows (1 medium):
/// a phone without the memory for High sets it at device creation.
#[unsafe(no_mangle)]
pub static g_rsx_tex_quality_floor: AtomicI32 = AtomicI32::new(0);

fn kbm_on() -> bool {
    g_aph_kbm_on.load(Ordering::Relaxed) != 0
}

// ---------------------------------------------------------------------------------------------
// State

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The options, the stored values (the DualSense Plus mask applies on reading).
struct Opts {
    o: HostOptions,
    loaded: bool,
    /// The options as the game started with them (it reads them once).
    start: Option<HostOptions>,
    /// `APH_REFRESH_HINT_HZ`: the rate the refresh notice was last shown for (-1 never).
    hint_hz: i32,
    /// What F11 returns to.
    last_full: i32,
    /// The texture quality the engine started with (-1 not yet).
    texq_active: i32,
    max_aniso: f32,
    rs_active: f32,
}

static OPTS: LazyLock<Mutex<Opts>> = LazyLock::new(|| {
    Mutex::new(Opts {
        o: HostOptions::default(),
        loaded: false,
        start: None,
        hint_hz: 0,
        last_full: crate::host_options::DISPLAY_BORDERLESS,
        texq_active: -1,
        max_aniso: 16.0,
        rs_active: 1.0,
    })
});

static WIN: AtomicPtr<std::ffi::c_void> = AtomicPtr::new(std::ptr::null_mut());

fn win() -> Win {
    WIN.load(Ordering::Acquire)
}

/// The menu is open.
static OPEN: AtomicBool = AtomicBool::new(false);
/// Quit (1) or restart (2) confirmed.
static QUIT_REQ: AtomicI32 = AtomicI32::new(0);
/// What opened or closed the menu, for the log.
static MENU_SRC: Mutex<&str> = Mutex::new("?");
/// Unsaved changes since.
static DIRTY: Mutex<Option<Instant>> = Mutex::new(None);
/// Esc while a shader compile runs and the menu is closed.
static PW_SKIP: AtomicBool = AtomicBool::new(false);

fn is_open() -> bool {
    OPEN.load(Ordering::Acquire)
}
fn set_src(s: &'static str) {
    *lock(&MENU_SRC) = s;
}
fn mark_dirty() {
    *lock(&DIRTY) = Some(Instant::now());
}
/// Saves now if anything is unsaved.
fn save_if_dirty() {
    if lock(&DIRTY).take().is_some() {
        settings_save();
    }
}

/// The window's points to pixels.
static SCALE: Mutex<(f32, f32)> = Mutex::new((1.0, 1.0));

/// A window point in target pixels.
#[allow(clippy::cast_precision_loss, reason = "window points")]
pub(crate) fn to_px((x, y): (i32, i32)) -> (f32, f32) {
    let (sx, sy) = *lock(&SCALE);
    (x as f32 * sx, y as f32 * sy)
}

/// The window's points to pixels, for the pointer (window points arrive with mouse events).
pub(crate) fn note_scale() {
    let w = win();
    if w.is_null() {
        return;
    }
    let ((ww, wh), (dw, dh)) = (sdl::window_size(w), sdl::pixel_size(w));
    #[allow(clippy::cast_precision_loss, reason = "window sizes")]
    let k = |px: i32, pt: i32| if pt > 0 { px as f32 / pt as f32 } else { 1.0 };
    *lock(&SCALE) = (k(dw, ww), k(dh, wh));
}

// ---------------------------------------------------------------------------------------------
// Options: environment in, settings file out

/// Loads the options from the environment, once.
pub fn load_options() {
    let o = {
        let mut s = lock(&OPTS);
        if s.loaded {
            return;
        }
        s.loaded = true;
        let cap = std::env::var("APH_FPS_CAP")
            .ok()
            .and_then(|v| CString::new(v).ok());
        // SAFETY: null or a NUL-terminated string.
        let fps_cap =
            unsafe { aph_fps_cap_parse(cap.as_ref().map_or(std::ptr::null(), |c| c.as_ptr())) };
        let mut o = HostOptions::default();
        // SAFETY: a writable options struct.
        unsafe { crate::host_options::ph_host_options_env(&raw mut o, fps_cap) };
        o.tex_quality = o
            .tex_quality
            .max(g_rsx_tex_quality_floor.load(Ordering::Acquire));
        s.hint_hz = std::env::var("APH_REFRESH_HINT_HZ")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0);
        if s.texq_active < 0 {
            s.texq_active = o.tex_quality;
        }
        if s.start.is_none() {
            s.start = Some(o);
        }
        o.gen_ = 1;
        if o.display_mode != DISPLAY_WINDOWED {
            s.last_full = o.display_mode;
        }
        s.o = o;
        o
    };
    eprintln!(
        "[settings] DualSense Plus: {}",
        if o.ds_plus != 0 {
            "on (DualSense extras)"
        } else {
            "off (every controller a plain pad)"
        }
    );
    apply_live(&o);
    #[cfg(target_os = "android")]
    {
        set_touch_mode(o.touch);
        // Back opens and closes this menu (SDL would close the game): with the touch controls
        // hidden and no controller, it is the way back to the menu that shows them again.
        sdl::set_hint(c"SDL_ANDROID_TRAP_BACK_BUTTON", c"1");
    }
    // Real pixels on high-DPI screens: without this Windows renders the game at 100% and
    // stretches the window, blurring everything.
    #[cfg(windows)]
    sdl::set_hint(c"SDL_WINDOWS_DPI_AWARENESS", c"permonitorv2");
    // Fullscreen as a borderless window over the display's whole bounds, not a Space of its
    // own: macOS puts a fullscreen Space below the camera housing on a notched panel, and the
    // Space's animation finishes after the window is made, so the size the renderer starts
    // with varied from run to run. An SDL_VIDEO_MAC_FULLSCREEN_SPACES in the environment still
    // wins. Read at video init, so it is set here.
    #[cfg(target_os = "macos")]
    if std::env::var_os("SDL_VIDEO_MAC_FULLSCREEN_SPACES").is_none() {
        sdl::set_hint(c"SDL_VIDEO_MAC_FULLSCREEN_SPACES", c"0");
    }
}

/// The options some readers take from plain numbers: the bloom, the scene's samples, the present
/// pacing and the SPU lanes' spin.
fn apply_live(o: &HostOptions) {
    crate::rsx::msaa::set(o.msaa != 0);
    // SAFETY: plain ints the toolkit reads.
    unsafe {
        g_aph_bloom.store(o.bloom, Ordering::Relaxed);
        g_aph_present_pace.store(o.present_pace, Ordering::Relaxed);
        g_aph_spu_spin_us.store(
            crate::host_defaults::spu_spin_us(o.cpu_mode != 0),
            Ordering::Relaxed,
        );
    }
}

/// Without the DualSense Plus mod the DualSense extras read as off for everyone (pad, audio,
/// prompts); the menu keeps editing the stored values, so turning the mod back on brings the
/// player's choices back.
const fn ds_plus_mask(mut o: HostOptions) -> HostOptions {
    if o.ds_plus == 0 {
        (
            o.ds_speaker,
            o.ds_haptics,
            o.ds_triggers,
            o.ds_lightbar,
            o.ds_motion,
        ) = (0, 0, 0, 0, 0);
    }
    o
}

/// The options as the game and the menu's text read them.
#[must_use]
pub fn options() -> HostOptions {
    load_options();
    ds_plus_mask(lock(&OPTS).o)
}

/// Changes the stored options under the lock.
fn with_opts<R>(f: impl FnOnce(&mut Opts) -> R) -> R {
    load_options();
    f(&mut lock(&OPTS))
}

/// The armor look picked in the game's own Extras > Skins menu: kept in the settings file like
/// the menu's options and written at once (the game may close right after the pick).
pub fn set_armor_look(look: i32) {
    let look = if (0..=4).contains(&look) { look } else { 0 };
    let changed = with_opts(|s| {
        let c = s.o.armor_look != look;
        if c {
            s.o.armor_look = look;
            s.o.gen_ += 1;
        }
        c
    });
    if changed {
        settings_save();
    }
}

/// The options as settings.txt has them, one `KEY=value` line each.
fn lines(o: &HostOptions, hint_hz: i32) -> Vec<String> {
    let mut cap = [0 as c_char; 24];
    // SAFETY: a buffer of its length.
    unsafe { aph_fps_cap_setting(o.fps_cap, cap.as_mut_ptr(), cap.len() - 1) };
    // SAFETY: NUL-terminated: the last byte is never written.
    let fps_cap = unsafe { std::ffi::CStr::from_ptr(cap.as_ptr()) }.to_string_lossy();
    let x = crate::host_options::Extra {
        ds_plus_set: true,
        // SAFETY: the game's look query.
        remastered: unsafe { aph_remaster_look() } != 0,
        fps_cap: &fps_cap,
        hint_hz,
    };
    crate::host_options::lines(o, x)
}

/// `key`'s value among `KEY=value` lines.
fn value_in<'a>(lines: &'a [String], key: &str) -> Option<&'a str> {
    lines
        .iter()
        .find_map(|l| l.strip_prefix(key)?.strip_prefix('='))
}

/// The lines saved so far: a value put back to what the game started with is written over them.
static SAVED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Writes what changed since the start to the settings file (`APH_SETTINGS_FILE`): each key
/// replaces its own line, so the file's comments and other settings stay (`host_rows`), and a
/// setting nobody touched is left to the game's default. One writer at a time: the menu saves
/// from the event thread, the armor look from the game's.
pub fn settings_save() {
    // An OS path as it is (a home folder that isn't UTF-8 still saves).
    let Some(path) = std::env::var_os("APH_SETTINGS_FILE").filter(|p| !p.is_empty()) else {
        return;
    };
    let (o, start, hint_hz) = with_opts(|s| (s.o, s.start.unwrap_or(s.o), s.hint_hz));
    let was = lines(&start, 0);
    let mut saved = lock(&SAVED);
    let key = |l: &str| {
        l.split_once('=')
            .map_or(String::new(), |(k, _)| k.to_owned())
    };
    let mut kv: Vec<String> = lines(&o, hint_hz)
        .into_iter()
        .filter(|l| !was.contains(l) || value_in(&saved, &key(l)).is_some())
        .filter(|l| !items::has(&key(l)))
        .collect();
    kv.extend(items::changed_lines());
    // F3, F11 and a dragged window change a menu's setting without its row.
    let outside = lines(&o, 0).into_iter().filter(|l| {
        let k = key(l);
        items::has(&k)
            && value_in(&kv, &k).is_none()
            && items::held(&Own, &k).is_none()
            && !was.contains(l)
    });
    let outside: Vec<String> = outside.collect();
    kv.extend(outside);
    // The release's hidden settings keep whatever line the file has (crate::release).
    kv.retain(|l| !crate::release::hidden(&key(l)));
    if kv.is_empty() {
        return;
    }
    match crate::host_rows::save_file(std::path::Path::new(&path), &kv) {
        Ok(()) => *saved = kv,
        Err(e) => eprintln!("[settings] not saved: {e}"),
    }
}

/// The settings the runtime keeps ([`HostOptions`]), for the menu.
pub(crate) struct Own;

impl Own {
    /// `o` with `key` set to `v`, read as at the start.
    fn with(o: &HostOptions, key: &str, v: &str) -> HostOptions {
        let was = lines(o, 0);
        let get = |k: &str| {
            if k == key {
                Some(v.to_owned())
            } else {
                value_in(&was, k).map(str::to_owned)
            }
        };
        let cap = get("APH_FPS_CAP").and_then(|c| CString::new(c).ok());
        let start = crate::host_options::Startup {
            present_pace: crate::host_defaults::present_pace(),
            // SAFETY: null or a NUL-terminated string.
            fps_cap: unsafe {
                aph_fps_cap_parse(cap.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()))
            },
        };
        let mut n = crate::host_options::from_env(get, start);
        (n.gen_, n.swap_gen, n.sampler_gen) = (o.gen_, o.swap_gen, o.sampler_gen);
        n
    }

    fn has(key: &str) -> bool {
        // Not a line until a window has a size of its own.
        key == "APH_WINDOW_SIZE" || value_in(&lines(&HostOptions::default(), 0), key).is_some()
    }
}

impl items::Host for Own {
    fn get(&self, key: &str) -> Option<String> {
        let o = with_opts(|s| s.o);
        value_in(&lines(&o, 0), key)
            .map(str::to_owned)
            .or_else(|| Self::has(key).then(String::new))
    }

    fn normal(&self, key: &str, v: &str) -> Option<String> {
        let o = Self::with(&with_opts(|s| s.o), key, v);
        value_in(&lines(&o, 0), key)
            .map(str::to_owned)
            .or_else(|| Self::has(key).then(String::new))
    }

    fn set(&self, key: &str, v: &str) {
        if !Self::has(key) {
            return;
        }
        let (was, now) = with_opts(|s| {
            let was = s.o;
            let mut n = Self::with(&was, key, v);
            n.gen_ += 1;
            if (n.vsync, n.hdr) != (was.vsync, was.hdr) {
                n.swap_gen += 1;
            }
            if (n.aniso, n.trilinear) != (was.aniso, was.trilinear) {
                n.sampler_gen += 1;
            }
            if n.display_mode != DISPLAY_WINDOWED {
                s.last_full = n.display_mode;
            }
            s.o = n;
            (was, n)
        });
        apply_live(&now);
        // SAFETY: the game's look (F4 flips it too).
        if key == "APH_LOOK" && (unsafe { aph_remaster_look() } != 0) != (v == "remastered") {
            // SAFETY: as above.
            unsafe { aph_look_key() };
        }
        #[cfg(target_os = "android")]
        if now.touch != was.touch {
            set_touch_mode(now.touch);
        }
        let window = |o: &HostOptions| (o.display_mode, o.win_w, o.win_h);
        if window(&was) != window(&now) {
            apply_window();
            update_cursor();
        }
    }

    fn choices(&self, key: &str) -> Option<Vec<(String, String)>> {
        let list = |v: &[(String, String)]| v.to_vec();
        match key {
            // The window sizes that fit on the desktop.
            "APH_WINDOW_SIZE" if !win().is_null() => {
                let (dw, dh) = desktop_size();
                let mut v = vec![(String::new(), "Automatic".to_owned())];
                v.extend(
                    WINDOWS
                        .iter()
                        .filter(|&&(w, h)| w <= dw && h <= dh)
                        .map(|(w, h)| (format!("{w}x{h}"), format!("{w} x {h}"))),
                );
                Some(list(&v))
            }
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Window

fn desktop_size() -> (i32, i32) {
    let (mut w, mut h) = (0, 0);
    // SAFETY: a window or null, and two ints.
    unsafe { crate::window::ffi::aph_win_desktop_size(win(), &raw mut w, &raw mut h) };
    (w, h)
}

/// The default window: the largest preset that leaves room around it.
fn default_window() -> (i32, i32) {
    let (dw, dh) = desktop_size();
    WINDOWS
        .iter()
        .rev()
        .copied()
        .find(|&(w, h)| w <= dw * 3 / 4 && h <= dh * 3 / 4)
        .unwrap_or(WINDOWS[0])
}

/// The window to open: its size and SDL2 flags.
#[must_use]
pub fn initial_window() -> (i32, i32, u32) {
    /// `SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI`, `SDL_WINDOW_FULLSCREEN_DESKTOP`.
    const RESIZABLE_HIGHDPI: u32 = 0x20 | 0x2000;
    const FULLSCREEN_DESKTOP: u32 = 0x1 | 0x1000;
    let o = options();
    if !sdl::present() {
        return (1280, 720, 0);
    }
    let (w, h) = if o.win_w != 0 && o.win_h != 0 {
        (o.win_w, o.win_h)
    } else {
        default_window()
    };
    // Exclusive opens as borderless too, and attach then sets the mode it picks: opened
    // exclusive, the window took the display mode closest to its windowed size and attach
    // changed the mode again straight after.
    let full = if o.display_mode == DISPLAY_WINDOWED {
        0
    } else {
        FULLSCREEN_DESKTOP
    };
    (w, h, RESIZABLE_HIGHDPI | full)
}

fn apply_window() {
    let w = win();
    if w.is_null() {
        return;
    }
    let o = options();
    let (mut ww, mut wh) = (o.win_w, o.win_h);
    if o.display_mode == DISPLAY_WINDOWED && (ww == 0 || wh == 0) {
        (ww, wh) = default_window();
    }
    // SAFETY: the game's window.
    unsafe { crate::window::ffi::aph_win_apply(w, o.display_mode, ww, wh) };
    with_opts(|s| s.o.swap_gen += 1);
}

pub(crate) fn update_cursor() {
    let o = options();
    let shown = crate::screen::cursor_shown(
        is_open() || crate::photo::is_open() || game_menu::up(),
        o.display_mode == DISPLAY_WINDOWED,
        sdl::relative(win()),
    );
    crate::window::ffi::aph_win_cursor(c_int::from(shown));
}

/// The renderer made its window (or lost it: null): the anisotropy limit and the internal
/// resolution it runs at.
pub(crate) fn attach(w: Win, max_aniso: f32, res_scale_active: f32) {
    load_options();
    with_opts(|s| {
        // Set at device creation, after the options loaded: the menu shows what renders.
        s.o.tex_quality =
            s.o.tex_quality
                .max(g_rsx_tex_quality_floor.load(Ordering::Acquire));
        if s.texq_active >= 0 {
            s.texq_active = s
                .texq_active
                .max(g_rsx_tex_quality_floor.load(Ordering::Acquire));
        }
        s.max_aniso = max_aniso;
        s.rs_active = res_scale_active;
    });
    WIN.store(w, Ordering::Release);
    crate::rsx::ffi::rsx_host_ui_set_pumps(c_int::from(!w.is_null()));
    if !w.is_null() {
        if options().display_mode == DISPLAY_EXCLUSIVE {
            apply_window();
        } else {
            // SAFETY: the game's window.
            unsafe { crate::window::ffi::aph_win_note_refresh(w) };
        }
        update_cursor();
    }
}

fn toggle_fullscreen() {
    with_opts(|s| {
        s.o.display_mode = if s.o.display_mode == DISPLAY_WINDOWED {
            s.last_full
        } else {
            DISPLAY_WINDOWED
        };
        s.o.gen_ += 1;
    });
    apply_window();
    update_cursor();
    settings_save();
}

// ---------------------------------------------------------------------------------------------
// The menu

fn open_menu(open: bool) {
    if open == is_open() {
        return;
    }
    if open {
        crate::photo::close();
        menu::open_at(None);
    }
    OPEN.store(open, Ordering::Release); // read by rsx_host_ui_capturing on game threads
    crate::world::want(crate::world::Who::Menu, open);
    let src = std::mem::replace(&mut *lock(&MENU_SRC), "?");
    eprintln!(
        "[settings] menu {} ({src})",
        if open { "opened" } else { "closed" }
    );
    if open {
        // A person opened Settings: anything Continue at start still had pending (a Cross to
        // deliver, a save to pick) is dropped now.
        crate::libs::input::pad::host_cancel();
        crate::libs::system::savedata::ffi::aph_save_autopick_cancel();
        event::mouse_capture(false);
    } else {
        menu::stop_asking();
        event::mouse_auto(event::Why::Closed);
        save_if_dirty();
    }
    update_cursor();
}

/// Does what a press on the menu asked for. True when the game is to end.
fn then(t: menu::Then) -> bool {
    match t {
        menu::Then::Nothing => {}
        menu::Then::Changed => mark_dirty(),
        menu::Then::Close => open_menu(false),
        menu::Then::Restart | menu::Then::Quit => {
            save_if_dirty();
            let quit = t == menu::Then::Quit;
            eprintln!(
                "[settings] {}",
                if quit { "Quit game" } else { "Restart game" }
            );
            QUIT_REQ.store(if quit { 1 } else { 2 }, Ordering::Release);
            return true;
        }
    }
    false
}

fn press(p: menu::Press) -> bool {
    then(menu::press(&Own, p))
}

/// "Prepare graphics now" was pressed: its row says how far it is until it ends.
static PREPARING: AtomicBool = AtomicBool::new(false);
const PREPARE: &str = "prepare";

/// Gets the shaders and pipelines ready now, over the game. The row says how it goes: in the
/// game's own menu, which stays open, nothing else would.
#[must_use]
pub fn prepare_graphics() -> items::Done {
    let running =
        crate::prewarm::ffi::phl_prewarm_begin(0) == crate::prewarm::Phase::Running as c_int;
    PREPARING.store(running, Ordering::Relaxed);
    items::Done {
        say: crate::prewarm::ffi::short(),
        close: true,
    }
}

/// F3: the FPS counter off, compact, full.
fn step_fps() {
    with_opts(|s| {
        s.o.fps = crate::fps_hud::Mode::from_setting(s.o.fps)
            .next(1)
            .setting();
        s.o.gen_ += 1;
    });
    mark_dirty();
}

// ---------------------------------------------------------------------------------------------
// The present hook

/// The display's refresh rate: logged, and the notice about a rate 60 fps cannot divide shown
/// once (its rate saved).
fn display_check() {
    let w = win();
    if w.is_null() {
        return;
    }
    let (mut id, mut ww, mut wh, mut hz) = (0u32, 0, 0, 0);
    // SAFETY: the game's window and four outputs.
    if unsafe {
        crate::window::ffi::aph_win_current(w, &raw mut id, &raw mut ww, &raw mut wh, &raw mut hz)
    } == 0
    {
        return;
    }
    let o = options();
    let hint = with_opts(|s| s.hint_hz);
    if crate::host_present::ph_display_seen(id, ww, wh, hz, o.display_mode, o.vsync, hint) == 0 {
        return;
    }
    with_opts(|s| s.hint_hz = crate::host_present::display_hz());
    settings_save(); // once per rate, not every start
}

type PerfExtra = unsafe extern "C" fn() -> *const c_char;
static PERF_EXTRA: Mutex<Option<PerfExtra>> = Mutex::new(None);

/// Each present: the up-front shader compile, the display check every 2 s, the `[perf]` line
/// and the pacing hint.
pub fn on_present() {
    static BOOT: std::sync::Once = std::sync::Once::new();
    static NEXT_DISPLAY: Mutex<Option<Instant>> = Mutex::new(None);
    // Compiling shaders before playing (the default): from the first frame.
    BOOT.call_once(|| {
        if crate::prewarm::ffi::phl_prewarm_setting() != 0 {
            crate::prewarm::ffi::phl_prewarm_begin_at_startup(0);
        }
    });
    // SAFETY: null outputs.
    if unsafe {
        crate::prewarm::ffi::phl_prewarm_progress(std::ptr::null_mut(), std::ptr::null_mut(), 0)
    } == 1
    {
        let phase = crate::prewarm::ffi::phl_prewarm_poll(c_int::from(
            PW_SKIP.swap(false, Ordering::Relaxed),
        ));
        if PREPARING.load(Ordering::Relaxed) {
            items::say(PREPARE, crate::prewarm::ffi::short());
            PREPARING.store(
                phase == crate::prewarm::Phase::Running as c_int,
                Ordering::Relaxed,
            );
        }
    }
    let now = Instant::now();
    let due = {
        let mut n = lock(&NEXT_DISPLAY);
        let due = n.is_none_or(|t| now >= t);
        if due {
            *n = Some(now + Duration::from_secs(2));
        }
        due
    };
    if due {
        display_check();
    }
    let pace =
        // SAFETY: an int the toolkit reads.
        unsafe { g_aph_present_pace.load(Ordering::Relaxed) };
    let extra = *lock(&PERF_EXTRA);
    // SAFETY: the host's function returns null or a C string.
    unsafe { crate::host_present::ph_present_frame(c_int::from(!is_open() && pace == 0), extra) };
}

// ---------------------------------------------------------------------------------------------
// Who is showing what

/// The menu, the save screen or a dialog waiting for an answer has the input.
#[must_use]
pub fn capturing() -> bool {
    is_open()
        || crate::photo::is_open()
        || crate::host_saves::active()
        || crate::msg_dialog::asking()
        || menu::taking()
}

/// The save screen, or a message dialog waiting for an answer, is up.
#[must_use]
pub fn modal() -> bool {
    crate::host_saves::active() || crate::msg_dialog::asking()
}

/// Anything of the host UI is on screen.
#[must_use]
pub fn visible() -> bool {
    if !sdl::present() {
        return false;
    }
    is_open()
        || crate::photo::panel_shown()
        || crate::host_saves::active()
        || crate::host_trophies::notice_pending()
        || crate::host_overlays::note_on()
        || crate::host_overlays::prewarm_on()
        || crate::msg_dialog::shown()
        || crate::host_overlays::touch_icons_shown()
        || options().fps != 0
}

// ---------------------------------------------------------------------------------------------
// The C interface (rsx_host_ui.h)

/// `void rsx_host_ui_load_options(void)`: [`load_options`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_load_options() {
    load_options();
}

/// `void rsx_host_ui_options(rsx_host_options* out)`: [`options`].
///
/// # Safety
/// `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_host_ui_options(out: *mut HostOptions) {
    // SAFETY: as the caller promises.
    if let Some(o) = unsafe { out.as_mut() } {
        *o = options();
    }
}

/// `void rsx_host_ui_set_armor_look(int look)`: [`set_armor_look`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_set_armor_look(look: c_int) {
    set_armor_look(look);
}

/// `void rsx_host_ui_initial_window(int* w, int* h, unsigned* flags)`: [`initial_window`].
///
/// # Safety
/// Each pointer is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_host_ui_initial_window(
    w: *mut c_int,
    h: *mut c_int,
    flags: *mut c_uint,
) {
    let (ww, wh, f) = initial_window();
    // SAFETY: as the caller promises.
    unsafe {
        if let Some(p) = w.as_mut() {
            *p = ww;
        }
        if let Some(p) = h.as_mut() {
            *p = wh;
        }
        if let Some(p) = flags.as_mut() {
            *p = f;
        }
    }
}

/// `void rsx_host_ui_attach(SDL_Window* win, float max_aniso, float res_scale_active)`:
/// [`attach`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_attach(w: Win, max_aniso: f32, res_scale_active: f32) {
    attach(w, max_aniso, res_scale_active);
}

/// `int rsx_host_ui_quit_requested(void)`: 1 Quit Game, 2 Restart Game, else 0.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_quit_requested() -> c_int {
    QUIT_REQ.load(Ordering::Acquire)
}

/// `int rsx_host_ui_capturing(void)`: [`capturing`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_capturing() -> c_int {
    c_int::from(capturing())
}

/// `int rsx_host_ui_modal(void)`: [`modal`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_modal() -> c_int {
    c_int::from(modal())
}

/// `int rsx_host_ui_visible(void)`: [`visible`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_visible() -> c_int {
    c_int::from(visible())
}

/// `void rsx_host_ui_on_present(void)`: [`on_present`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_on_present() {
    if sdl::present() {
        on_present();
    }
}

/// `void rsx_host_ui_set_perf_extra(const char* (*f)(void))`: the host's extra `[perf]`
/// fields (its heat state); null for none.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_set_perf_extra(f: Option<PerfExtra>) {
    *lock(&PERF_EXTRA) = f;
}

/// Shows a title's message dialog, when there is a window to show it in; its id, else 0.
#[must_use]
pub fn open_message(kind: u32, text: &str, ask: bool) -> i32 {
    if win().is_null() {
        return 0;
    }
    crate::msg_dialog::open(kind, text, ask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_setting_reads_back_what_it_was_set_to() {
        use super::items::Host as _;
        let o = HostOptions::default();
        let set = |k: &str, v: &str| Own::with(&o, k, v);
        assert_eq!(set("APH_RES_SCALE", "2").res_scale, 2.0);
        assert_eq!(set("APH_WINDOW_SIZE", "1280x720").win_w, 1280);
        assert_eq!(set("APH_DISPLAY_MODE", "borderless").display_mode, 1);
        assert_eq!(Own.normal("APH_MOUSE_SENS", "1").as_deref(), Some("1.00"));
        assert_eq!(Own.normal("APH_LANGUAGE", "en").as_deref(), Some(""));
        assert_eq!(Own.normal("APH_NOT_MINE", "1"), None);
        assert_eq!(Own.get("APH_WINDOW_SIZE").as_deref(), Some(""));
    }

    #[test]
    fn ds_plus_off_masks_the_extras() {
        let o = HostOptions {
            ds_speaker: 1,
            ds_motion: 1,
            ..HostOptions::default()
        };
        assert_eq!(ds_plus_mask(o).ds_speaker, 0);
        let p = HostOptions { ds_plus: 1, ..o };
        assert_eq!(ds_plus_mask(p).ds_motion, 1);
    }
}
