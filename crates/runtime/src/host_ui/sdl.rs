//! What the host UI reads of SDL: the SDL2 events the renderer's window loop hands it (through
//! sdl2-compat, so SDL2's layout), and the SDL3 calls it makes, looked up at run time
//! ([`crate::sdl3`]): without SDL3 loaded they do nothing.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::OnceLock;

/// `SDL_Window*` (SDL3's own: sdl2-compat hands it through).
pub type Win = *mut c_void;

/// SDL2's event types.
pub mod ev {
    pub const WINDOW: u32 = 0x200;
    pub const KEYDOWN: u32 = 0x300;
    pub const KEYUP: u32 = 0x301;
    pub const TEXTINPUT: u32 = 0x303;
    pub const MOUSEMOTION: u32 = 0x400;
    pub const MOUSEBUTTONDOWN: u32 = 0x401;
    pub const MOUSEBUTTONUP: u32 = 0x402;
    pub const MOUSEWHEEL: u32 = 0x403;
    pub const PADAXIS: u32 = 0x650;
    pub const PADBUTTONDOWN: u32 = 0x651;
    pub const PADBUTTONUP: u32 = 0x652;
    pub const FINGERDOWN: u32 = 0x700;
    pub const FINGERUP: u32 = 0x701;
    pub const FINGERMOTION: u32 = 0x702;
    pub const USER: u32 = 0x8000;
}

/// `SDL_WINDOWEVENT_*`.
pub mod win_ev {
    pub const SIZE_CHANGED: u8 = 6;
    pub const FOCUS_GAINED: u8 = 12;
    pub const FOCUS_LOST: u8 = 13;
}

/// SDL2 keycodes (`SDLK_*`).
pub mod key {
    const fn sc(s: i32) -> i32 {
        s | 1 << 30
    }
    pub const BACKSPACE: i32 = 8;
    pub const TAB: i32 = 9;
    pub const RETURN: i32 = 13;
    pub const ESCAPE: i32 = 27;
    pub const SPACE: i32 = 32;
    pub const DELETE: i32 = 127;
    pub const A: i32 = b'a' as i32;
    pub const D: i32 = b'd' as i32;
    pub const E: i32 = b'e' as i32;
    pub const H: i32 = b'h' as i32;
    pub const N: i32 = b'n' as i32;
    pub const P: i32 = b'p' as i32;
    pub const Q: i32 = b'q' as i32;
    pub const R: i32 = b'r' as i32;
    pub const S: i32 = b's' as i32;
    pub const W: i32 = b'w' as i32;
    pub const X: i32 = b'x' as i32;
    pub const F1: i32 = sc(58);
    pub const F2: i32 = sc(59);
    pub const F3: i32 = sc(60);
    pub const F4: i32 = sc(61);
    pub const F11: i32 = sc(68);
    pub const F12: i32 = sc(69);
    pub const HOME: i32 = sc(74);
    pub const PAGEUP: i32 = sc(75);
    pub const END: i32 = sc(77);
    pub const PAGEDOWN: i32 = sc(78);
    pub const RIGHT: i32 = sc(79);
    pub const LEFT: i32 = sc(80);
    pub const DOWN: i32 = sc(81);
    pub const UP: i32 = sc(82);
    pub const KP_ENTER: i32 = sc(88);
    /// Android's Back.
    pub const AC_BACK: i32 = sc(270);
    /// `KMOD_SHIFT`, `KMOD_ALT`.
    pub const MOD_SHIFT: u16 = 0x0003;
    pub const MOD_CTRL: u16 = 0x00C0;
    pub const MOD_ALT: u16 = 0x0300;
}

/// `SDL_CONTROLLER_BUTTON_*` (SDL3's gamepad buttons have the same numbers).
pub mod pad {
    pub const A: u8 = 0;
    pub const B: u8 = 1;
    pub const X: u8 = 2;
    pub const Y: u8 = 3;
    pub const BACK: u8 = 4;
    pub const GUIDE: u8 = 5;
    pub const START: u8 = 6;
    pub const LEFTSTICK: u8 = 7;
    pub const RIGHTSTICK: u8 = 8;
    pub const LEFTSHOULDER: u8 = 9;
    pub const RIGHTSHOULDER: u8 = 10;
    pub const UP: u8 = 11;
    pub const DOWN: u8 = 12;
    pub const LEFT: u8 = 13;
    pub const RIGHT: u8 = 14;
    pub const TOUCHPAD: u8 = 20;
    /// `SDL_CONTROLLER_AXIS_LEFTX`, `_LEFTY`.
    pub const AXIS_LEFTX: u8 = 0;
    pub const AXIS_LEFTY: u8 = 1;
    pub const AXIS_RIGHTX: u8 = 2;
    pub const AXIS_RIGHTY: u8 = 3;
    pub const AXIS_LT: u8 = 4;
    pub const AXIS_RT: u8 = 5;
}

/// `SDL_TOUCH_MOUSEID`: SDL's mouse events copied from touches.
pub const TOUCH_MOUSE: u32 = u32::MAX;
/// `SDL_BUTTON_RIGHT`.
pub const BUTTON_RIGHT: u8 = 3;
/// The Android SDL's mouse capture report (`SDL_APH_ANDROID_MOUSE_CAPTURE`, a user event).
pub const ANDROID_MOUSE_CAPTURE: i32 = 0x5241_434D;

/// `SDL_Event` (SDL2, 56 bytes), read through the accessors below by its type.
#[repr(C, align(8))]
pub struct Event {
    pub bytes: [u8; 56],
}
const _: () = assert!(size_of::<Event>() == 56);

impl Event {
    /// An event of type `kind`, otherwise zero.
    #[must_use]
    pub fn new(kind: u32) -> Self {
        let mut e = Self { bytes: [0; 56] };
        e.bytes[..4].copy_from_slice(&kind.to_ne_bytes());
        e
    }
    fn u32_at(&self, o: usize) -> u32 {
        u32::from_ne_bytes([
            self.bytes[o],
            self.bytes[o + 1],
            self.bytes[o + 2],
            self.bytes[o + 3],
        ])
    }
    fn i32_at(&self, o: usize) -> i32 {
        self.u32_at(o).cast_signed()
    }
    fn f32_at(&self, o: usize) -> f32 {
        f32::from_bits(self.u32_at(o))
    }
    fn put_u32(&mut self, o: usize, v: u32) {
        self.bytes[o..o + 4].copy_from_slice(&v.to_ne_bytes());
    }
    #[must_use]
    pub fn kind(&self) -> u32 {
        self.u32_at(0)
    }
    /// `window.windowID`, `key.windowID`, `user.windowID`.
    #[must_use]
    pub fn window_id(&self) -> u32 {
        self.u32_at(8)
    }
    /// `window.event`.
    #[must_use]
    pub fn window_event(&self) -> u8 {
        self.bytes[12]
    }
    /// `window.data1`, `window.data2`.
    #[must_use]
    pub fn window_data(&self) -> (i32, i32) {
        (self.i32_at(16), self.i32_at(20))
    }
    /// `key.repeat`.
    #[must_use]
    pub fn key_repeat(&self) -> bool {
        self.bytes[13] != 0
    }
    /// `key.keysym.scancode`.
    #[must_use]
    pub fn scancode(&self) -> i32 {
        self.i32_at(16)
    }
    /// `key.keysym.sym`.
    #[must_use]
    pub fn key(&self) -> i32 {
        self.i32_at(20)
    }
    /// `key.keysym.mod`.
    #[must_use]
    pub fn key_mod(&self) -> u16 {
        u16::from_ne_bytes([self.bytes[24], self.bytes[25]])
    }
    pub fn set_key(&mut self, k: i32) {
        self.put_u32(20, k.cast_unsigned());
        // A letter's scancode: they are in order from A, 4.
        if let Some(n) = k.checked_sub(97).filter(|n| (0..26).contains(n)) {
            self.put_u32(16, 4 + n.cast_unsigned());
        }
    }
    /// `text.text`.
    #[must_use]
    pub fn text(&self) -> String {
        let t = &self.bytes[12..44];
        let n = t.iter().position(|&b| b == 0).unwrap_or(t.len());
        String::from_utf8_lossy(&t[..n]).into_owned()
    }
    pub fn set_text(&mut self, s: &str) {
        let n = s.len().min(31);
        self.bytes[12..12 + n].copy_from_slice(&s.as_bytes()[..n]);
        self.bytes[12 + n] = 0;
    }
    /// `motion.which` / `button.which` / `wheel.which`.
    #[must_use]
    pub fn mouse_which(&self) -> u32 {
        self.u32_at(12)
    }
    /// `motion.x, y`, `button.x, y`.
    #[must_use]
    pub fn mouse_xy(&self) -> (i32, i32) {
        (self.i32_at(20), self.i32_at(24))
    }
    /// `motion.xrel, yrel`.
    #[must_use]
    pub fn mouse_rel(&self) -> (i32, i32) {
        (self.i32_at(28), self.i32_at(32))
    }
    /// `button.button`.
    #[must_use]
    pub fn mouse_button(&self) -> u8 {
        self.bytes[16]
    }
    /// A mouse at `x`, `y` with `button`: `button`, and a motion's place.
    pub fn set_mouse(&mut self, x: i32, y: i32, button: u8) {
        self.put_u32(20, x.cast_unsigned());
        self.put_u32(24, y.cast_unsigned());
        self.bytes[16] = button;
    }
    /// A finger at `x`, `y`.
    pub fn set_finger(&mut self, x: f32, y: f32) {
        self.put_u32(24, x.to_bits());
        self.put_u32(28, y.to_bits());
    }
    /// `wheel.y`.
    #[must_use]
    pub fn wheel_y(&self) -> i32 {
        self.i32_at(20)
    }
    /// `cbutton.which` / `caxis.which`.
    #[must_use]
    pub fn pad_which(&self) -> i32 {
        self.i32_at(8)
    }
    /// `cbutton.button` / `caxis.axis`.
    #[must_use]
    pub fn pad_button(&self) -> u8 {
        self.bytes[12]
    }
    pub fn set_pad_button(&mut self, which: i32, b: u8) {
        self.put_u32(8, which.cast_unsigned());
        self.bytes[12] = b;
    }
    /// `caxis.value`.
    #[must_use]
    pub fn axis_value(&self) -> i16 {
        i16::from_ne_bytes([self.bytes[16], self.bytes[17]])
    }
    /// `tfinger.x, y, dx, dy` (0 to 1 of the window).
    #[must_use]
    pub fn finger(&self) -> (f32, f32, f32, f32) {
        (
            self.f32_at(24),
            self.f32_at(28),
            self.f32_at(32),
            self.f32_at(36),
        )
    }
    /// `tfinger.fingerId`.
    #[must_use]
    pub fn finger_id(&self) -> i64 {
        (i64::from(self.i32_at(20)) << 32) | i64::from(self.u32_at(16))
    }
    /// `common.timestamp`, in milliseconds: when it happened, not when it was read.
    #[must_use]
    pub fn time_ms(&self) -> u32 {
        self.u32_at(4)
    }
    /// `tfinger.windowID`.
    #[must_use]
    pub fn finger_window(&self) -> u32 {
        self.u32_at(44)
    }
    /// `user.code`, and whether `user.data1` is set.
    #[must_use]
    pub fn user(&self) -> (i32, bool) {
        (self.i32_at(12), self.bytes[16..24].iter().any(|&b| b != 0))
    }
}

/// SDL3's `SDL_WINDOW_*` flags.
pub mod flag {
    pub const FULLSCREEN: u64 = 0x1;
    pub const MAXIMIZED: u64 = 0x80;
    pub const INPUT_FOCUS: u64 = 0x200;
}

crate::sdl3::sdl3_fns!(
    /// The SDL3 calls the host UI makes.
    #[cfg_attr(not(target_os = "android"), allow(dead_code, reason = "SDL_GetWindowID: the Android capture event"))]
    Sdl {
        window_size: unsafe extern "C" fn(Win, *mut c_int, *mut c_int) -> bool = "SDL_GetWindowSize",
        pixel_size: unsafe extern "C" fn(Win, *mut c_int, *mut c_int) -> bool = "SDL_GetWindowSizeInPixels",
        set_hint: unsafe extern "C" fn(*const c_char, *const c_char) -> bool = "SDL_SetHint",
        relative: unsafe extern "C" fn(Win) -> bool = "SDL_GetWindowRelativeMouseMode",
        perf_counter: unsafe extern "C" fn() -> u64 = "SDL_GetPerformanceCounter",
        perf_freq: unsafe extern "C" fn() -> u64 = "SDL_GetPerformanceFrequency",
        clipboard: unsafe extern "C" fn() -> *mut c_char = "SDL_GetClipboardText",
        set_clipboard: unsafe extern "C" fn(*const c_char) -> bool = "SDL_SetClipboardText",
        free: unsafe extern "C" fn(*mut c_void) = "SDL_free",
        screen_keyboard: unsafe extern "C" fn() -> bool = "SDL_HasScreenKeyboardSupport",
        start_text: unsafe extern "C" fn(Win) -> bool = "SDL_StartTextInput",
        stop_text: unsafe extern "C" fn(Win) -> bool = "SDL_StopTextInput",
        window_from_id: unsafe extern "C" fn(u32) -> Win = "SDL_GetWindowFromID",
        window_id: unsafe extern "C" fn(Win) -> u32 = "SDL_GetWindowID",
        window_flags: unsafe extern "C" fn(Win) -> u64 = "SDL_GetWindowFlags",
        gamepad_from_id: unsafe extern "C" fn(u32) -> *mut c_void = "SDL_GetGamepadFromID",
        gamepad_button: unsafe extern "C" fn(*mut c_void, c_int) -> bool = "SDL_GetGamepadButton",
        scancode_name: unsafe extern "C" fn(c_int) -> *const c_char = "SDL_GetScancodeName",
        scancode_from_name: unsafe extern "C" fn(*const c_char) -> c_int = "SDL_GetScancodeFromName",
    }
);

fn sdl() -> Option<&'static Sdl> {
    static SDL: OnceLock<Option<Sdl>> = OnceLock::new();
    SDL.get_or_init(Sdl::load).as_ref()
}

/// SDL3 is there (an SDL build); without it the host UI has no window and shows nothing.
#[must_use]
pub fn present() -> bool {
    sdl().is_some()
}

/// `win`'s size in points, or (0, 0).
#[must_use]
pub(crate) fn window_size(win: Win) -> (i32, i32) {
    let (mut w, mut h) = (0, 0);
    if let Some(s) = sdl().filter(|_| !win.is_null()) {
        // SAFETY: a live window and two ints.
        unsafe { (s.window_size)(win, &raw mut w, &raw mut h) };
    }
    (w, h)
}

/// `win`'s size in pixels (the drawable), or (0, 0).
#[must_use]
pub(crate) fn pixel_size(win: Win) -> (i32, i32) {
    let (mut w, mut h) = (0, 0);
    if let Some(s) = sdl().filter(|_| !win.is_null()) {
        // SAFETY: a live window and two ints.
        unsafe { (s.pixel_size)(win, &raw mut w, &raw mut h) };
    }
    (w, h)
}

/// Sets hint `name` (read when SDL uses it: some only at video init).
pub fn set_hint(name: &CStr, value: &CStr) {
    if let Some(s) = sdl() {
        // SAFETY: two NUL-terminated strings.
        unsafe { (s.set_hint)(name.as_ptr(), value.as_ptr()) };
    }
}

/// `win` is in relative mouse mode.
#[must_use]
pub(crate) fn relative(win: Win) -> bool {
    // SAFETY: a live window.
    sdl().is_some_and(|s| !win.is_null() && unsafe { (s.relative)(win) })
}

/// SDL's performance counter, in nanoseconds (the clock the game's camera times its mouse by).
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a clock"
)]
pub fn now_ns() -> u64 {
    sdl().map_or(0, |s| {
        // SAFETY: no preconditions.
        let (c, f) = unsafe { ((s.perf_counter)(), (s.perf_freq)()) };
        if f == 0 {
            0
        } else {
            (c as f64 * 1e9 / f as f64) as u64
        }
    })
}

/// The clipboard's text, if any.
#[must_use]
pub fn clipboard() -> Option<String> {
    let s = sdl()?;
    // SAFETY: no preconditions; the result is SDL's to free.
    let p = unsafe { (s.clipboard)() };
    if p.is_null() {
        return None;
    }
    // SAFETY: a NUL-terminated string SDL allocated.
    let t = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
    // SAFETY: as above.
    unsafe { (s.free)(p.cast()) };
    Some(t)
}

/// Puts `t` on the clipboard.
pub fn set_clipboard(t: &str) {
    if let (Some(s), Ok(c)) = (sdl(), CString::new(t)) {
        // SAFETY: a NUL-terminated string.
        unsafe { (s.set_clipboard)(c.as_ptr()) };
    }
}

/// Shows (`on`) or hides a touch screen's keyboard for `win`, when the device has one.
pub(crate) fn screen_keyboard(win: Win, on: bool) {
    let Some(s) = sdl().filter(|_| !win.is_null()) else {
        return;
    };
    // SAFETY: no preconditions; then a live window.
    unsafe {
        if (s.screen_keyboard)() {
            if on {
                (s.start_text)(win)
            } else {
                (s.stop_text)(win)
            };
        }
    }
}

/// The window with SDL id `id`, or null.
#[must_use]
pub fn window_from_id(id: u32) -> Win {
    // SAFETY: no preconditions.
    sdl().map_or(std::ptr::null_mut(), |s| unsafe { (s.window_from_id)(id) })
}

/// `win`'s SDL id, or 0.
#[must_use]
#[cfg_attr(
    not(target_os = "android"),
    allow(dead_code, reason = "the Android capture event")
)]
pub(crate) fn window_id(win: Win) -> u32 {
    // SAFETY: a live window.
    sdl()
        .filter(|_| !win.is_null())
        .map_or(0, |s| unsafe { (s.window_id)(win) })
}

/// `win`'s `SDL_WINDOW_*` flags, or 0.
#[must_use]
pub(crate) fn window_flags(win: Win) -> u64 {
    // SAFETY: a live window.
    sdl()
        .filter(|_| !win.is_null())
        .map_or(0, |s| unsafe { (s.window_flags)(win) })
}

/// Controller `which` holds button `b` down.
#[must_use]
pub fn pad_held(which: i32, b: u8) -> bool {
    let Some(s) = sdl() else { return false };
    // SAFETY: no preconditions.
    let gp = unsafe { (s.gamepad_from_id)(which.cast_unsigned()) };
    // SAFETY: an open gamepad.
    !gp.is_null() && unsafe { (s.gamepad_button)(gp, c_int::from(b)) }
}

/// SDL's name for a scancode, "" for none.
#[must_use]
pub fn scancode_name(sc: i32) -> String {
    let Some(s) = sdl() else { return String::new() };
    // SAFETY: no preconditions; a static string, or null.
    let p = unsafe { (s.scancode_name)(sc) };
    if p.is_null() {
        return String::new();
    }
    // SAFETY: NUL-terminated.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// The scancode SDL names `name`, if any.
#[must_use]
pub fn scancode(name: &str) -> Option<i32> {
    let (s, c) = (sdl()?, CString::new(name).ok()?);
    // SAFETY: a NUL-terminated name.
    let sc = unsafe { (s.scancode_from_name)(c.as_ptr()) };
    (sc != 0).then_some(sc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_fields_sit_where_sdl2_puts_them() {
        let mut e = Event::new(ev::KEYDOWN);
        e.set_key(key::F1);
        e.bytes[13] = 1;
        e.bytes[24..26].copy_from_slice(&key::MOD_ALT.to_ne_bytes());
        assert_eq!(
            (e.kind(), e.key(), e.key_repeat(), e.key_mod()),
            (0x300, 0x4000_003A, true, 0x300)
        );
        let mut t = Event::new(ev::TEXTINPUT);
        t.set_text("abc");
        assert_eq!(t.text(), "abc");
        let mut p = Event::new(ev::PADBUTTONDOWN);
        p.set_pad_button(-1, pad::GUIDE);
        assert_eq!((p.pad_which(), p.pad_button()), (-1, 5));
    }
}
