//! The game's window (`PS3RECOMP_VK_WINDOW=1`): SDL2's, which `sdl2-compat` carries to SDL3. Frames are drawn apart
//! from it either way, so a run gives the same pictures with and without one, and one that can't be opened leaves the
//! game without a window instead of ending it.
//!
//! It is opened on the thread that owns the events (on a Mac the process's main one). The thread that presents asks
//! for its size and for surfaces, and closes it.

use crate::env;
use crate::host_ui::{self, sdl::Win};
use ash::vk;
use std::ffi::{CStr, CString, c_char, c_int, c_uint};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering::Relaxed};

unsafe extern "C" {
    fn SDL_InitSubSystem(flags: u32) -> c_int;
    fn SDL_QuitSubSystem(flags: u32);
    fn SDL_GetError() -> *const c_char;
    fn SDL_SetHint(name: *const c_char, value: *const c_char) -> c_int;
    fn SDL_CreateWindow(
        title: *const c_char,
        x: c_int,
        y: c_int,
        w: c_int,
        h: c_int,
        flags: u32,
    ) -> Win;
    fn SDL_DestroyWindow(w: Win);
    fn SDL_StopTextInput();
    fn SDL_GetCurrentVideoDriver() -> *const c_char;
    #[cfg(target_vendor = "apple")]
    fn SDL_Vulkan_LoadLibrary(path: *const c_char) -> c_int;
    #[cfg(target_vendor = "apple")]
    fn SDL_Vulkan_UnloadLibrary();
    fn SDL_Vulkan_GetInstanceExtensions(
        w: Win,
        count: *mut c_uint,
        names: *mut *const c_char,
    ) -> c_int;
    fn SDL_Vulkan_CreateSurface(
        w: Win,
        instance: vk::Instance,
        surface: *mut vk::SurfaceKHR,
    ) -> c_int;
    fn SDL_Vulkan_GetDrawableSize(w: Win, x: *mut c_int, y: *mut c_int);
}

/// `SDL_INIT_VIDEO`, `SDL_INIT_GAMECONTROLLER`.
const VIDEO: u32 = 0x20;
const CONTROLLERS: u32 = 0x2000;
/// `SDL_WINDOW_VULKAN | SDL_WINDOW_SHOWN`, and on Android `SDL_WINDOW_FULLSCREEN_DESKTOP`.
const VULKAN_SHOWN: u32 = 0x1000_0000 | 0x4;
#[cfg(target_os = "android")]
const FULL_SCREEN: u32 = 0x1001;
/// `SDL_WINDOWPOS_CENTERED`.
const CENTRED: c_int = 0x2FFF_0000;

static WINDOW: AtomicPtr<std::ffi::c_void> = AtomicPtr::new(null_mut());
/// SDL's video is on for it.
static ON: AtomicBool = AtomicBool::new(false);

/// Whether the variable is set, and not to 0.
pub fn env_on(name: &[u8]) -> bool {
    env::value(name).is_some_and(|v| v.first().is_some_and(|c| *c != b'0'))
}

pub fn is_wanted() -> bool {
    env_on(b"PS3RECOMP_VK_WINDOW")
}

/// Null without one.
pub fn handle() -> Win {
    WINDOW.load(Relaxed)
}

pub fn is_open() -> bool {
    !handle().is_null()
}

/// SDL's own words, or nothing.
fn text(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: SDL's strings are NUL-terminated, and stay until its next call on this thread.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

fn error() -> String {
    // SAFETY: no requirements.
    text(unsafe { SDL_GetError() })
}

/// The run goes on without a window.
pub fn give_up(why: &str) {
    eprintln!("[RSX vulkan] window disabled, continuing headless: {why}");
    close();
}

/// With SDL's video. What was made on it already has gone.
pub fn close() {
    let w = WINDOW.swap(null_mut(), Relaxed);
    // SAFETY: the window is SDL's and is used no more, and its video was started for it.
    unsafe {
        if !w.is_null() {
            SDL_DestroyWindow(w);
        }
        if ON.swap(false, Relaxed) {
            #[cfg(target_vendor = "apple")]
            SDL_Vulkan_UnloadLibrary();
            SDL_QuitSubSystem(VIDEO);
        }
    }
}

/// The controllers, if the game has not started them already (it usually has: `cellPadInit` comes before the window).
/// The hints are its (`libs/input/pad`), which must come before the first controller is opened; without Raw Input
/// Xbox pads can be read on any thread. The pads and sensors are polled by the pad's own reads, not by the events.
fn controllers() {
    for (name, value) in [
        (c"SDL_GAMECONTROLLER_USE_BUTTON_LABELS", c"0"),
        (c"SDL_JOYSTICK_RAWINPUT", c"0"),
        (c"SDL_AUTO_UPDATE_JOYSTICKS", c"0"),
        (c"SDL_AUTO_UPDATE_SENSORS", c"0"),
    ] {
        // SAFETY: C strings.
        unsafe { SDL_SetHint(name.as_ptr(), value.as_ptr()) };
    }
    // SAFETY: no requirements.
    if unsafe { SDL_InitSubSystem(CONTROLLERS) } != 0 {
        eprintln!(
            "[RSX vulkan] controller init failed here (cellPadInit retries): {}",
            error()
        );
    }
}

/// Its size and flags, by the player's settings.
fn wanted(guest: [u32; 2]) -> (c_int, c_int, u32) {
    #[cfg(target_os = "android")]
    {
        let full = if env_on(b"PS3RECOMP_VK_FULLSCREEN") {
            FULL_SCREEN
        } else {
            0
        };
        (guest[0].cast_signed(), guest[1].cast_signed(), full)
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = guest;
        host_ui::initial_window()
    }
}

/// The instance extensions its surface needs.
fn extensions(w: Win) -> Vec<CString> {
    let mut n = 0;
    // SAFETY: a live window, asked how many there are.
    if unsafe { SDL_Vulkan_GetInstanceExtensions(w, &raw mut n, null_mut()) } == 0 {
        return Vec::new();
    }
    let mut names = vec![std::ptr::null(); n as usize];
    // SAFETY: there is room for that many.
    if unsafe { SDL_Vulkan_GetInstanceExtensions(w, &raw mut n, names.as_mut_ptr()) } == 0 {
        return Vec::new();
    }
    let given = names.into_iter().filter(|p| !p.is_null());
    // SAFETY: SDL's strings are NUL-terminated.
    given
        .map(|p| unsafe { CStr::from_ptr(p) }.to_owned())
        .collect()
}

/// Opens it when it is wanted: the instance extensions its surface needs, none without a window. `library`: the
/// loader's name where SDL has to be told, so that it and the renderer use the same one.
pub fn open(title: &CStr, guest: [u32; 2], library: Option<&CStr>) -> Vec<CString> {
    if !is_wanted() {
        return Vec::new();
    }
    // Also the hint about the display's scale, before the video starts.
    host_ui::load_options();
    // SAFETY: no requirements.
    if unsafe { SDL_InitSubSystem(VIDEO) } != 0 {
        let why = error();
        eprintln!(
            "[RSX vulkan] window disabled, continuing headless: SDL video init failed: {why}"
        );
        return Vec::new();
    }
    #[cfg(target_vendor = "apple")]
    if let Some(library) = library {
        // SAFETY: a C string.
        if unsafe { SDL_Vulkan_LoadLibrary(library.as_ptr()) } != 0 {
            eprintln!("[RSX vulkan] Vulkan loader failed: {}", error());
            // SAFETY: it was started above.
            unsafe { SDL_QuitSubSystem(VIDEO) };
            return Vec::new();
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    let _ = library;
    ON.store(true, Relaxed);
    controllers();
    let (w, h, flags) = wanted(guest);
    let title = if title.is_empty() {
        c"ps3recomp"
    } else {
        title
    };
    // SAFETY: a C string; the video is on.
    let window =
        unsafe { SDL_CreateWindow(title.as_ptr(), CENTRED, CENTRED, w, h, VULKAN_SHOWN | flags) };
    if window.is_null() {
        give_up(&format!("SDL_CreateWindow failed: {}", error()));
        return Vec::new();
    }
    WINDOW.store(window, Relaxed);
    // A game composes no text, and SDL starts text input (an input method on Windows) for every window.
    // SAFETY: the video is on.
    unsafe { SDL_StopTextInput() };
    let names = extensions(window);
    if names.is_empty() {
        give_up(&format!("no Vulkan surface extensions ({})", error()));
        return names;
    }
    eprintln!(
        "[RSX vulkan] window: SDL video driver '{}', {} surface extension(s)",
        // SAFETY: the video is on.
        text(unsafe { SDL_GetCurrentVideoDriver() }),
        names.len()
    );
    names
}

/// A surface of it, null, having said why, when it can't be. `instance` is live and has its extensions.
pub fn surface(instance: vk::Instance) -> vk::SurfaceKHR {
    let mut surface = vk::SurfaceKHR::null();
    let w = handle();
    // SAFETY: the caller's contract, and the window is live.
    if w.is_null() || unsafe { SDL_Vulkan_CreateSurface(w, instance, &raw mut surface) } == 0 {
        eprintln!("[RSX vulkan] SDL_Vulkan_CreateSurface failed: {}", error());
        return vk::SurfaceKHR::null();
    }
    surface
}

/// Its pixels, 0 without one.
pub fn size() -> [u32; 2] {
    let mut size: [c_int; 2] = [0; 2];
    let w = handle();
    if !w.is_null() {
        let [x, y] = &mut size;
        // SAFETY: the window is live.
        unsafe { SDL_Vulkan_GetDrawableSize(w, x, y) };
    }
    size.map(|v| u32::try_from(v).unwrap_or(0))
}
