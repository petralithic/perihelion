//! The game window's display side on SDL3: its display's desktop and current mode, windowed /
//! borderless / exclusive fullscreen (exclusive at a refresh 60 divides), the cursor and the
//! relative mouse. `libs/video/rsx_host_ui.c` calls these with the window its Vulkan backend made
//! through sdl2-compat, which hands SDL3's own `SDL_Window*` through, so the pointer works here.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

/// `SDL_DisplayMode` (SDL 3.2).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Mode {
    display: u32,
    format: u32,
    w: c_int,
    h: c_int,
    pixel_density: f32,
    refresh_rate: f32,
    refresh_num: c_int,
    refresh_den: c_int,
    internal: *mut c_void,
}

impl Mode {
    /// The refresh in whole Hz, as SDL2 gave it (59.94 counts as 60).
    #[allow(clippy::cast_possible_truncation)]
    fn hz(&self) -> c_int {
        self.refresh_rate.round() as c_int
    }
}

type Win = *mut c_void;

crate::sdl3::sdl3_fns!(
    /// The SDL3 calls the window makes.
    Sdl {
        free: unsafe extern "C" fn(*mut c_void) = "SDL_free",
        display_for_window: unsafe extern "C" fn(Win) -> u32 = "SDL_GetDisplayForWindow",
        primary_display: unsafe extern "C" fn() -> u32 = "SDL_GetPrimaryDisplay",
        desktop_mode: unsafe extern "C" fn(u32) -> *const Mode = "SDL_GetDesktopDisplayMode",
        current_mode: unsafe extern "C" fn(u32) -> *const Mode = "SDL_GetCurrentDisplayMode",
        fullscreen_modes: unsafe extern "C" fn(u32, *mut c_int) -> *mut *mut Mode = "SDL_GetFullscreenDisplayModes",
        set_fullscreen: unsafe extern "C" fn(Win, bool) -> bool = "SDL_SetWindowFullscreen",
        set_fullscreen_mode: unsafe extern "C" fn(Win, *const Mode) -> bool = "SDL_SetWindowFullscreenMode",
        set_size: unsafe extern "C" fn(Win, c_int, c_int) -> bool = "SDL_SetWindowSize",
        set_position: unsafe extern "C" fn(Win, c_int, c_int) -> bool = "SDL_SetWindowPosition",
        show_cursor: unsafe extern "C" fn() -> bool = "SDL_ShowCursor",
        hide_cursor: unsafe extern "C" fn() -> bool = "SDL_HideCursor",
        keyboard_focus: unsafe extern "C" fn() -> Win = "SDL_GetKeyboardFocus",
        relative: unsafe extern "C" fn(Win) -> bool = "SDL_GetWindowRelativeMouseMode",
        set_relative: unsafe extern "C" fn(Win, bool) -> bool = "SDL_SetWindowRelativeMouseMode",
    }
);

fn sdl() -> Option<&'static Sdl> {
    static SDL: OnceLock<Option<Sdl>> = OnceLock::new();
    SDL.get_or_init(Sdl::load).as_ref()
}

/// `SDL_WINDOWPOS_CENTERED_DISPLAY(id)`.
#[allow(clippy::cast_possible_wrap)]
const fn centered_on(display: u32) -> c_int {
    (0x2FFF_0000 | display) as c_int
}

/// A refresh 60 divides evenly (59.94 and 119.88 too, which come as 59/60 and 119/120).
#[must_use]
pub const fn hz_even60(hz: c_int) -> bool {
    hz > 0 && (hz % 60 <= 1 || hz % 60 >= 59)
}

/// The window's display, or the primary one.
fn display(s: &Sdl, win: Win) -> u32 {
    // SAFETY: SDL3 calls on a window SDL made (or null, which SDL refuses with 0).
    let d = if win.is_null() {
        0
    } else {
        unsafe { (s.display_for_window)(win) }
    };
    // SAFETY: as above.
    if d == 0 {
        unsafe { (s.primary_display)() }
    } else {
        d
    }
}

fn desktop(s: &Sdl, d: u32) -> Option<Mode> {
    // SAFETY: SDL3 owns the mode; it is copied out at once.
    let p = unsafe { (s.desktop_mode)(d) };
    // SAFETY: non-null points at a valid SDL_DisplayMode.
    (!p.is_null()).then(|| unsafe { *p })
}

/// The mode exclusive fullscreen takes on a desktop running `desk`: its resolution at the
/// highest refresh 60 divides when its own refresh is not one, or at `want` Hz when set (0 keeps
/// the desktop's). None keeps the desktop's mode.
///
/// The game makes 60 frames a second. A display whose refresh 60 does not divide shows them
/// unevenly however evenly they arrive: at 165 Hz each frame stays for 3, 3, 3, then 2 refreshes
/// (18, 18, 18, 12 ms), judder on every fast camera turn at a steady "60 fps" (tester report,
/// Into the Nexus 2026-11-24, 165 Hz panel). Windowed and borderless cannot change it: G-Sync /
/// FreeSync or a 60/120 Hz desktop does that there (the log says so).
#[must_use]
pub fn pick_exclusive(desk: &Mode, modes: &[Mode], want: Option<c_int>) -> Option<Mode> {
    if want == Some(0) || (want.is_none() && hz_even60(desk.hz())) {
        return None;
    }
    let mut best: Option<Mode> = None;
    for m in modes.iter().filter(|m| m.w == desk.w && m.h == desk.h) {
        let fits = want.map_or_else(|| hz_even60(m.hz()), |n| (m.hz() - n).abs() <= 1);
        if !fits {
            continue;
        }
        let better = best.is_none_or(|b| {
            m.hz() > b.hz()
                || (m.hz() == b.hz() && m.format == desk.format && b.format != desk.format)
        });
        if better {
            best = Some(*m);
        }
    }
    best
}

fn want_hz() -> Option<c_int> {
    std::env::var("APH_FULLSCREEN_HZ")
        .ok()
        .filter(|v| !v.is_empty())
        .map(|v| v.trim().parse().unwrap_or(0))
}

fn modes(s: &Sdl, d: u32) -> Vec<Mode> {
    let mut n: c_int = 0;
    // SAFETY: SDL3 returns a NULL-terminated array of n modes, freed with SDL_free.
    let p = unsafe { (s.fullscreen_modes)(d, &raw mut n) };
    if p.is_null() {
        return Vec::new();
    }
    let n = usize::try_from(n).unwrap_or(0);
    // SAFETY: n valid pointers to modes inside the one allocation.
    let out = (0..n).map(|i| unsafe { **p.add(i) }).collect();
    // SAFETY: the array SDL allocated above.
    unsafe { (s.free)(p.cast()) };
    out
}

/// The display modes `rsx_host_ui.c` passes as `RSX_UI_DISPLAY_*`.
const WINDOWED: c_int = 0;
const BORDERLESS: c_int = 1;

fn apply(s: &Sdl, win: Win, mode: c_int, w: c_int, h: c_int) {
    let d = display(s, win);
    // SAFETY: SDL3 calls on the game's window.
    unsafe {
        match mode {
            WINDOWED => {
                (s.set_fullscreen)(win, false);
                (s.set_size)(win, w, h);
                (s.set_position)(win, centered_on(d), centered_on(d));
            }
            BORDERLESS => {
                (s.set_fullscreen_mode)(win, std::ptr::null());
                (s.set_fullscreen)(win, true);
            }
            _ => {
                if let Some(desk) = desktop(s, d) {
                    let list = modes(s, d);
                    let pick = pick_exclusive(&desk, &list, want_hz());
                    let want = want_hz();
                    if want != Some(0) && (want.is_some() || !hz_even60(desk.hz())) {
                        eprintln!(
                            "[ui] exclusive fullscreen: desktop {}x{} at {} Hz -> {} Hz{}",
                            desk.w,
                            desk.h,
                            desk.hz(),
                            pick.as_ref().map_or(desk.hz(), Mode::hz),
                            if pick.is_some() {
                                ""
                            } else {
                                " (no mode 60 divides at this resolution)"
                            }
                        );
                    }
                    // The desktop's own mode, or the one picked; one of the display's list either
                    // way when the list has it, since SDL3 wants a mode it returned.
                    let target = pick.unwrap_or(desk);
                    let exact = list.iter().find(|m| {
                        m.w == target.w
                            && m.h == target.h
                            && m.hz() == target.hz()
                            && m.format == target.format
                    });
                    let chosen = exact.copied().unwrap_or(target);
                    (s.set_fullscreen_mode)(win, &raw const chosen);
                }
                (s.set_fullscreen)(win, true);
            }
        }
    }
}

pub mod ffi {
    //! The C side (`libs/video/rsx_host_ui.c`). `win` is the game's `SDL_Window*` (or null).
    use super::{Win, apply, desktop, display, hz_even60, sdl};
    use std::ffi::c_int;

    /// `void aph_win_desktop_size(SDL_Window*, int* w, int* h)`: the window's display's desktop
    /// size (the primary display's without a window), 1920x1080 when SDL cannot say.
    ///
    /// # Safety
    /// `w` and `h` point at writable ints.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn aph_win_desktop_size(win: Win, w: *mut c_int, h: *mut c_int) {
        let m = sdl()
            .and_then(|s| desktop(s, display(s, win)))
            .filter(|m| m.w > 0);
        let (a, b) = m.map_or((1920, 1080), |m| (m.w, m.h));
        // SAFETY: the caller's pointers.
        unsafe {
            *w = a;
            *h = b;
        }
    }

    /// `void aph_win_apply(SDL_Window*, int mode, int w, int h)`: windowed at w x h centered on
    /// its display, borderless, or exclusive (`RSX_UI_DISPLAY_*`).
    ///
    /// # Safety
    /// `win` is the game's SDL3 window or null.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn aph_win_apply(win: Win, mode: c_int, w: c_int, h: c_int) {
        if let Some(s) = sdl().filter(|_| !win.is_null()) {
            apply(s, win, mode, w, h);
        }
    }

    /// `int aph_win_note_refresh(SDL_Window*)`: the desktop refresh in Hz, 0 when unknown, and a
    /// log line when 60 does not divide it (windowed and borderless keep it).
    ///
    /// # Safety
    /// `win` is the game's SDL3 window or null.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn aph_win_note_refresh(win: Win) -> c_int {
        let hz = sdl()
            .and_then(|s| desktop(s, display(s, win)))
            .map_or(0, |m| m.hz());
        if hz > 0 && !hz_even60(hz) {
            eprintln!(
                "[ui] the display runs at {hz} Hz, which 60 does not divide: 60 fps cannot be shown evenly in a \
                 window (judder when the camera turns). Fullscreen (exclusive) switches to a refresh 60 divides; \
                 or use G-Sync / FreeSync, or set the desktop to 120 or 60 Hz."
            );
        }
        hz
    }

    /// `int aph_win_current(SDL_Window*, unsigned* display, int* w, int* h, int* hz)`: the
    /// window's display and its current mode; 0 when SDL cannot say.
    ///
    /// # Safety
    /// The out pointers point at writable values.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn aph_win_current(
        win: Win,
        id: *mut u32,
        w: *mut c_int,
        h: *mut c_int,
        hz: *mut c_int,
    ) -> c_int {
        let Some(s) = sdl().filter(|_| !win.is_null()) else {
            return 0;
        };
        let d = display(s, win);
        // SAFETY: SDL3 owns the mode; it is copied out at once.
        let p = unsafe { (s.current_mode)(d) };
        if p.is_null() {
            return 0;
        }
        // SAFETY: a valid SDL_DisplayMode, and the caller's pointers.
        unsafe {
            let m = *p;
            *id = d;
            *w = m.w;
            *h = m.h;
            *hz = m.hz();
        }
        1
    }

    /// `void aph_win_cursor(int shown)`.
    #[unsafe(no_mangle)]
    pub extern "C" fn aph_win_cursor(shown: c_int) {
        if let Some(s) = sdl() {
            // SAFETY: SDL3 cursor calls.
            unsafe {
                if shown != 0 {
                    (s.show_cursor)()
                } else {
                    (s.hide_cursor)()
                };
            }
        }
    }

    /// `int aph_win_focused(SDL_Window*)`: 1 when the window has the keyboard.
    ///
    /// # Safety
    /// `win` is the game's SDL3 window or null.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn aph_win_focused(win: Win) -> c_int {
        // SAFETY: an SDL3 query.
        c_int::from(!win.is_null() && sdl().is_some_and(|s| unsafe { (s.keyboard_focus)() } == win))
    }

    /// `int aph_win_relative(SDL_Window*, int on)`: turns relative mouse mode on or off for the
    /// window and answers whether it is on now (it stays off when SDL refuses).
    ///
    /// # Safety
    /// `win` is the game's SDL3 window or null.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn aph_win_relative(win: Win, on: c_int) -> c_int {
        let Some(s) = sdl().filter(|_| !win.is_null()) else {
            return 0;
        };
        // SAFETY: SDL3 calls on the game's window.
        unsafe {
            if (s.relative)(win) != (on != 0) {
                (s.set_relative)(win, on != 0);
            }
            c_int::from((s.relative)(win))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Mode, hz_even60, pick_exclusive};

    fn m(w: i32, h: i32, hz: f32, format: u32) -> Mode {
        Mode {
            display: 1,
            format,
            w,
            h,
            pixel_density: 1.0,
            refresh_rate: hz,
            refresh_num: 0,
            refresh_den: 0,
            internal: std::ptr::null_mut(),
        }
    }

    #[test]
    fn rates_60_divides() {
        assert!(
            hz_even60(60) && hz_even60(59) && hz_even60(120) && hz_even60(119) && hz_even60(240)
        );
        assert!(!hz_even60(144) && !hz_even60(165) && !hz_even60(75) && !hz_even60(0));
    }

    #[test]
    fn exclusive_takes_the_fastest_rate_60_divides_at_the_desktop_size() {
        let desk = m(2560, 1440, 165.0, 1);
        let list = [
            m(2560, 1440, 165.0, 1),
            m(2560, 1440, 144.0, 1),
            m(2560, 1440, 119.88, 2),
            m(2560, 1440, 120.0, 1),
            m(2560, 1440, 60.0, 1),
            m(1920, 1080, 240.0, 1),
        ];
        let p = pick_exclusive(&desk, &list, None).unwrap();
        assert_eq!((p.w, p.hz(), p.format), (2560, 120, 1));
        // A desktop already at an even rate, or APH_FULLSCREEN_HZ=0, keeps it.
        assert!(pick_exclusive(&m(2560, 1440, 120.0, 1), &list, None).is_none());
        assert!(pick_exclusive(&desk, &list, Some(0)).is_none());
        // APH_FULLSCREEN_HZ=144 asks for 144.
        assert_eq!(pick_exclusive(&desk, &list, Some(144)).unwrap().hz(), 144);
        // Nothing at the desktop size that 60 divides.
        assert!(pick_exclusive(&desk, &list[..2], None).is_none());
    }
}
