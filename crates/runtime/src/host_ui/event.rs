//! The host UI's input: each SDL event from the renderer's window thread goes to the save
//! screen, a message dialog waiting for an answer, the Saves page or the Settings menu, and
//! otherwise to the game's mouse; the window takes and gives back the mouse for the camera.

use std::ffi::c_int;
use std::sync::Mutex;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use super::draw::{self, Target};
use super::items::{Device, Sub};
use super::menu::{self, Press};
use super::sdl::{self, Event, TOUCH_MOUSE, ev, flag, key, pad, win_ev};
use super::{
    Own, is_open, kbm_on, lock, open_menu, press, save_if_dirty, set_src, step_fps, then, to_px,
    toggle_fullscreen, update_cursor, win, with_opts,
};
use crate::host_options::DISPLAY_WINDOWED;
use crate::host_saves::Input as Sv;
#[cfg(target_os = "android")]
use crate::mouse_capture::Report;

unsafe extern "C" {
    /// The game's mouse camera (Aphelion crates/engine, game/desktop_mouse.cpp).
    fn aph_mouse_captured();
    fn aph_camera_active(now_ns: u64) -> c_int;
    fn aph_mouse_focus(
        why: c_int,
        focused: c_int,
        kbm: c_int,
        host_menu: c_int,
        in_play: c_int,
        captured: c_int,
    ) -> c_int;
    fn aph_mouse_keep_motion() -> c_int;
}

/// Why the window may take the mouse back without a click (the game decides).
#[derive(Clone, Copy)]
pub enum Why {
    FocusLost = 0,
    /// Cmd-Tab, Alt-Tab.
    FocusBack = 1,
    Closed = 2,
    /// Any other event (a capture owed while the game's own menu was up).
    Other = 3,
}

fn mcap_any() -> bool {
    let c = crate::host_input::capture();
    c.granted != 0 || c.requested != 0
}

/// Captures (`on`) or lets go of the mouse for the camera.
pub fn mouse_capture(on: bool) {
    let w = win();
    if w.is_null()
        || crate::mouse_capture::ffi::rsx_mcap_redundant(
            crate::host_input::capture(),
            c_int::from(on),
        ) != 0
    {
        return;
    }
    // SAFETY: the game's window.
    if on && unsafe { crate::window::ffi::aph_win_focused(w) } == 0 {
        return;
    }
    // SAFETY: as above.
    let captured = unsafe { crate::window::ffi::aph_win_relative(w, c_int::from(on)) } != 0;
    let newly = crate::host_input::request(on, captured);
    if on && !captured {
        eprintln!(
            "[input] mouse capture unavailable: {}",
            crate::sdl3::error()
        );
    }
    if newly {
        // SAFETY: the game's hook: the jump into relative mode is dropped.
        unsafe { aph_mouse_captured() };
    }
    if !captured {
        update_cursor();
    }
}

/// The window takes the mouse back, or lets it go, as the game decides for `why`.
pub fn mouse_auto(why: Why) {
    // Keyboard and mouse allowed is not the mouse in use: a controller player's window must
    // not take the mouse on focus or when the menu closes.
    // SAFETY: the game's hooks, no preconditions; the game's window.
    let r = unsafe {
        let mouse_play = kbm_on() && crate::libs::input::pad::keyboard_prompts();
        aph_mouse_focus(
            why as c_int,
            crate::window::ffi::aph_win_focused(win()),
            c_int::from(mouse_play),
            c_int::from(
                is_open()
                    || crate::photo::is_open()
                    || crate::host_saves::active()
                    || super::game_menu::up(),
            ),
            aph_camera_active(sdl::now_ns()),
            c_int::from(mcap_any()),
        )
    };
    if r > 0 {
        mouse_capture(true);
        if crate::host_input::capture().requested != 0 {
            let how = match why {
                Why::FocusBack => "window focused again",
                Why::Closed => "menu closed",
                _ => "back in play",
            };
            eprintln!("[settings] mouse captured for the camera ({how})");
        }
    } else if r < 0 {
        mouse_capture(false);
    }
}

/// The trophies are up, and take what moves the list.
fn tr_shown() -> bool {
    menu::sub() == Some(Sub::Trophies)
}
/// The page for backing up and syncing saves is up.
fn sy_shown() -> bool {
    menu::sub() == Some(Sub::Sync)
}

/// The event as the message dialog and the Saves page read it (positions in target pixels),
/// or None for one they don't take.
fn msg_event(e: &Event) -> Option<crate::msg_dialog::Event> {
    let mut m = crate::msg_dialog::Event {
        kind: e.kind(),
        ..Default::default()
    };
    match e.kind() {
        ev::KEYDOWN => {
            (m.key, m.keymod, m.repeat) = (e.key(), e.key_mod(), u8::from(e.key_repeat()))
        }
        ev::PADBUTTONDOWN => m.button = e.pad_button(),
        ev::PADAXIS => (m.axis, m.value) = (e.pad_button(), e.axis_value()),
        ev::MOUSEMOTION | ev::MOUSEBUTTONDOWN => {
            (m.x, m.y) = to_px(e.mouse_xy());
            if e.kind() == ev::MOUSEBUTTONDOWN {
                m.button = e.mouse_button();
            }
        }
        _ => return None,
    }
    Some(m)
}

/// Input while a message dialog waits for the player: true when it was the dialog's.
fn md_event(e: &Event) -> bool {
    if !crate::msg_dialog::asking() {
        return false;
    }
    if mcap_any() {
        mouse_capture(false); // the pointer answers the dialog, not the camera
    }
    msg_event(e).is_some_and(|m| crate::msg_dialog::event(&m))
}

/// Input while the Saves page is up: typed text, and the clipboard when the page asks to
/// paste. True when it was the page's.
fn sy_event(e: &Event) -> bool {
    let page = crate::saves_page::page();
    if e.kind() == ev::TEXTINPUT {
        if !page.typing() {
            return false;
        }
        page.text(&e.text());
        return true;
    }
    let Some(m) = msg_event(e) else { return false };
    let r = page.event(&m);
    if r & crate::saves_page::PASTE != 0
        && let Some(t) = sdl::clipboard()
    {
        page.text(&t);
    }
    r & crate::saves_page::USED != 0
}

/// Each pump: the Saves page's code onto the clipboard, and a touch screen's keyboard up while
/// a code is being entered.
pub fn sy_tick() {
    static TYPING: Mutex<bool> = Mutex::new(false);
    let page = crate::saves_page::page();
    if let Some(code) = page.take_copy() {
        sdl::set_clipboard(&code);
    }
    let want = is_open() && sy_shown() && page.typing();
    let mut t = lock(&TYPING);
    if want != *t {
        sdl::screen_keyboard(win(), want);
    }
    *t = want;
}

/// The save screen's input (its own while it is up). SDL's mouse copies of touches are
/// ignored, so a drag never opens the row it started on.
fn sv_event(e: &Event) {
    let k = e.kind();
    if matches!(k, ev::MOUSEMOTION | ev::MOUSEBUTTONDOWN | ev::MOUSEBUTTONUP)
        && e.mouse_which() == TOUCH_MOUSE
    {
        return;
    }
    let finger = |e: &Event| {
        let (ww, wh) = sdl::window_size(sdl::window_from_id(e.finger_window()));
        let (fx, fy, _, dy) = e.finger();
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "window points"
        )]
        let p = to_px(((fx * ww as f32) as i32, (fy * wh as f32) as i32));
        let (_, wh) = to_px((0, wh));
        let (y, dy) = (fy * wh, dy * wh);
        (p, y, dy)
    };
    let input = match k {
        ev::FINGERDOWN => {
            let (p, y, _) = finger(e);
            Sv::FingerDown(p.0, y)
        }
        ev::FINGERMOTION => {
            let (_, y, dy) = finger(e);
            Sv::FingerMotion { y, dy }
        }
        ev::FINGERUP => {
            let ((x, y), _, _) = finger(e);
            Sv::FingerUp(x, y)
        }
        ev::KEYDOWN => match e.key() {
            key::UP | key::W => Sv::Up,
            key::DOWN | key::S => Sv::Down,
            key::LEFT | key::RIGHT | key::A | key::D => Sv::Toggle,
            key::RETURN | key::KP_ENTER | key::SPACE if !e.key_repeat() => Sv::Activate,
            key::ESCAPE | key::BACKSPACE if !e.key_repeat() => Sv::Back,
            key::DELETE | key::X if !e.key_repeat() => Sv::Delete,
            _ => return,
        },
        ev::PADBUTTONDOWN => match e.pad_button() {
            pad::UP => Sv::Up,
            pad::DOWN => Sv::Down,
            pad::LEFT | pad::RIGHT => Sv::Toggle,
            pad::A => Sv::Activate,
            pad::B => Sv::Back,
            pad::Y => Sv::Delete,
            _ => return,
        },
        ev::PADAXIS if matches!(e.pad_button(), pad::AXIS_LEFTX | pad::AXIS_LEFTY) => Sv::Stick {
            y: e.pad_button() == pad::AXIS_LEFTY,
            value: i32::from(e.axis_value()),
        },
        ev::MOUSEMOTION => {
            let (x, y) = to_px(e.mouse_xy());
            Sv::MouseMove(x, y)
        }
        ev::MOUSEBUTTONDOWN => {
            let (x, y) = to_px(e.mouse_xy());
            Sv::MouseDown {
                x,
                y,
                right: e.mouse_button() == sdl::BUTTON_RIGHT,
            }
        }
        ev::MOUSEWHEEL => Sv::Wheel(e.wheel_y()),
        _ => return,
    };
    crate::host_saves::input(input);
}

/// The finger or the mouse held on the open menu, in pixels.
struct Held {
    down: bool,
    /// Past a small move: a drag, not a tap.
    moved: bool,
    /// It was a swipe across.
    across: bool,
    from: (f32, f32),
    last_y: f32,
    /// The bar it went down on, and the rows of trophies moved so far.
    bar: Option<Target>,
    trophies: f32,
}
static HELD: Mutex<Held> = Mutex::new(Held {
    across: false,
    down: false,
    moved: false,
    from: (0.0, 0.0),
    last_y: 0.0,
    bar: None,
    trophies: 0.0,
});

/// How far a finger moves before it is a drag, and a row of trophies, in the menu's units.
const SLOP: f32 = 16.0;
const SWIPE: f32 = 90.0;
const TROPHY_ROW: f32 = 60.0;

fn down((x, y): (f32, f32)) -> bool {
    let bar = draw::at(x, y).filter(|t| matches!(t, Target::Bar(..)));
    *lock(&HELD) = Held {
        down: true,
        moved: false,
        across: false,
        from: (x, y),
        last_y: y,
        bar,
        trophies: 0.0,
    };
    bar.is_some_and(|t| slide(t, x))
}

fn slide(t: Target, x: f32) -> bool {
    match t {
        Target::Bar(i, a, b) => then(menu::slide(&Own, i, (x - a) / (b - a).max(1.0))),
        _ => false,
    }
}

/// Moved while held: a bar follows, and a finger drags the rows.
#[allow(clippy::cast_possible_truncation, reason = "a few rows")]
fn drag((x, y): (f32, f32), finger: bool) {
    let mut h = lock(&HELD);
    if !h.down {
        return;
    }
    if let Some(t) = h.bar {
        drop(h);
        slide(t, x);
        return;
    }
    let u = draw::unit_now();
    if !finger {
        return;
    }
    let (dx, far) = (x - h.from.0, (y - h.from.1).abs());
    // A swipe across turns the page, once.
    if !h.moved && dx.abs() > SWIPE * u && far < dx.abs() * 0.5 {
        (h.moved, h.across) = (true, true);
        drop(h);
        press(if dx < 0.0 {
            Press::NextPage
        } else {
            Press::PrevPage
        });
        return;
    }
    if h.across || (!h.moved && far < SLOP * u) {
        return;
    }
    let dy = h.last_y - y;
    (h.moved, h.last_y) = (true, y);
    if tr_shown() {
        h.trophies += dy / (TROPHY_ROW * u);
        let rows = h.trophies.trunc();
        h.trophies -= rows;
        crate::host_trophies::move_sel(rows as i32);
    } else {
        draw::scroll(dy);
    }
}

/// Let go: a tap does what is there. True for quit.
fn lift((x, y): (f32, f32)) -> bool {
    {
        let mut h = lock(&HELD);
        if !std::mem::replace(&mut h.down, false) || h.moved || h.bar.is_some() {
            return false;
        }
    }
    tap(x, y, 1)
}

/// A click or a tap at a point, stepping a choice `dir`. True for quit.
fn tap(x: f32, y: f32, dir: i32) -> bool {
    match draw::at(x, y) {
        Some(Target::Page(p)) => menu::go(p),
        Some(Target::Row(i)) => return then(menu::pick(&Own, i, dir)),
        Some(Target::Prev(i)) => return then(menu::pick(&Own, i, -1)),
        Some(Target::Turn(next)) => {
            return press(if next {
                Press::NextPage
            } else {
                Press::PrevPage
            });
        }
        Some(Target::Help) => draw::turn_help(),
        Some(Target::Apply) => return then(menu::apply(&Own)),
        Some(Target::ResetRow) => return press(Press::ResetRow),
        Some(Target::ResetPage) => return press(Press::ResetPage),
        Some(Target::Back) => return press(Press::Back),
        Some(Target::Close) => {
            set_src("close button");
            open_menu(false);
        }
        Some(Target::Bar(..)) => {}
        None if tr_shown() => {
            crate::host_trophies::toggle_hidden();
        }
        None => {}
    }
    false
}

/// One SDL event from the window thread. True when the player confirmed Quit or Restart.
#[allow(clippy::too_many_lines, reason = "one dispatch over SDL's event types")]
pub fn event(e: &Event) -> bool {
    let k = e.kind();
    let sv_up = crate::host_saves::active();
    // Android lets go once keyboard and mouse play is off too (a pad took over).
    let release =
        sv_up || is_open() || crate::photo::is_open() || (cfg!(target_os = "android") && !kbm_on());
    if mcap_any() && release {
        mouse_capture(false);
    }
    #[cfg(target_os = "android")]
    if k == ev::USER && e.user().0 == sdl::ANDROID_MOUSE_CAPTURE {
        let w = win();
        if w.is_null() || e.window_id() != sdl::window_id(w) {
            return false;
        }
        let wanted =
            !is_open() && !sv_up && kbm_on() && sdl::window_flags(w) & flag::INPUT_FOCUS != 0;
        let had = mcap_any();
        match crate::host_input::report(e.user().1, wanted) {
            Report::Began => eprintln!("[input] Android mouse capture active"),
            Report::Held => {}
            Report::Release => {
                if had {
                    eprintln!("[input] Android mouse capture released or unavailable");
                }
                mouse_capture(false);
            }
        }
        return false;
    }
    // Not for a click: one owed a capture takes the click-to-capture path below, so the click
    // itself doesn't reach the game as a button press.
    if !mcap_any()
        && !is_open()
        && !crate::photo::is_open()
        && k != ev::WINDOW
        && k != ev::MOUSEBUTTONDOWN
    {
        mouse_auto(Why::Other);
    }
    if k == ev::PADBUTTONDOWN
        && crate::host_input::pad_repeat(i32::from(e.pad_button()), e.pad_which())
    {
        return false; // one press, one step
    }
    let fullscreen_key = |e: &Event| {
        e.key() == key::F11 || (e.key() == key::RETURN && e.key_mod() & key::MOD_ALT != 0)
    };
    // The save screen owns the input while it is up (F11 still works).
    if sv_up {
        if k == ev::KEYDOWN && !e.key_repeat() && fullscreen_key(e) {
            toggle_fullscreen();
            return false;
        }
        if k != ev::WINDOW {
            sv_event(e);
            return false;
        }
    }
    // A message dialog waiting for an answer takes the keys, buttons and taps it answers with
    // (the Settings menu, when open, has them first).
    if !is_open() && md_event(e) {
        return false;
    }
    // Photo mode has everything but fullscreen, F1 and the window's own events.
    if crate::photo::is_open()
        && !(k == ev::KEYDOWN && fullscreen_key(e))
        && crate::photo::input::event(e)
    {
        return false;
    }
    // The Saves page has its keys, buttons, clicks and typed text first; the rest (F1, Tab, the
    // PS button, a tab clicked, Esc on its main rows) goes on to the menu.
    if is_open() && sy_shown() && sy_event(e) {
        return false;
    }
    // A stick let go counts whoever has the event: missed, its direction would go on repeating.
    if k == ev::PADAXIS {
        stick_centred(e.pad_button(), i32::from(e.axis_value()));
    }
    // A row waits for a key or a button: the next one is its.
    if let Some(d) = menu::asking()
        && let Some(used) = ask_event(e, d)
    {
        return used;
    }
    // A menu of the game's own takes a click itself: it is told where.
    if k == ev::MOUSEBUTTONDOWN
        && !is_open()
        && super::game_menu::up()
        && matches!(e.mouse_button(), 1 | 3)
        && crate::host_input::capture().granted == 0
    {
        let (back, finger) = (e.mouse_button() == 3, e.mouse_which() == TOUCH_MOUSE);
        super::game_menu::click(e.mouse_xy(), back, finger);
        return false;
    }
    // Unsaved changes made outside the menu (a dragged window size).
    if !is_open() && lock(&super::DIRTY).is_some_and(|t| t.elapsed() > Duration::from_secs(1)) {
        save_if_dirty();
    }
    match k {
        ev::KEYDOWN => key_down(e, fullscreen_key(e)),
        ev::PADBUTTONDOWN => pad_down(e),
        ev::PADBUTTONUP => {
            let_go(e.pad_button());
            false
        }
        ev::PADAXIS => {
            stick(e);
            false
        }
        ev::MOUSEMOTION => {
            // SDL mirrors touches as mouse motion: the touch controls already turn the camera
            // from them, so a captured mouse takes only a real mouse.
            if crate::host_input::capture().granted != 0 {
                // SAFETY: the game's hook.
                if e.mouse_which() != TOUCH_MOUSE && unsafe { aph_mouse_keep_motion() } != 0 {
                    let (dx, dy) = e.mouse_rel();
                    crate::host_input::motion(dx, dy, false);
                }
                return false;
            }
            if !is_open() {
                return false;
            }
            let p = to_px(e.mouse_xy());
            drag(p, e.mouse_which() == TOUCH_MOUSE);
            if e.mouse_which() != TOUCH_MOUSE
                && !lock(&HELD).down
                && let Some(Target::Row(i) | Target::Prev(i) | Target::Bar(i, ..)) =
                    draw::at(p.0, p.1)
            {
                menu::hover(i);
            }
            false
        }
        ev::MOUSEBUTTONUP => {
            if is_open() && e.mouse_which() == TOUCH_MOUSE {
                return lift(to_px(e.mouse_xy()));
            }
            lock(&HELD).down = false;
            if (1..=5).contains(&e.mouse_button()) {
                crate::host_input::button(i32::from(e.mouse_button()), false);
            }
            false
        }
        ev::MOUSEBUTTONDOWN => mouse_down(e),
        ev::MOUSEWHEEL => {
            let y = e.wheel_y();
            if crate::host_input::capture().granted != 0 {
                crate::host_input::wheel(y);
            } else if is_open() && tr_shown() {
                if y != 0 {
                    crate::host_trophies::move_sel(if y > 0 { -3 } else { 3 });
                }
            } else if is_open() && y != 0 {
                draw::wheel(y);
            }
            false
        }
        ev::WINDOW => {
            window_event(e);
            false
        }
        _ => false,
    }
}

/// SDL's names for a controller's buttons, by number, as settings.txt has them.
const PAD_NAMES: [&str; 21] = [
    "a",
    "b",
    "x",
    "y",
    "back",
    "guide",
    "start",
    "leftstick",
    "rightstick",
    "leftshoulder",
    "rightshoulder",
    "dpup",
    "dpdown",
    "dpleft",
    "dpright",
    "misc1",
    "paddle1",
    "paddle2",
    "paddle3",
    "paddle4",
    "touchpad",
];

/// An event while a row waits for a key or a button: `None` for one that isn't about it, else
/// whether the game is to end (never).
fn ask_event(e: &Event, d: Device) -> Option<bool> {
    let name = match (e.kind(), d) {
        // F1 opens the menu whatever else it did: it can't be taken.
        (ev::KEYDOWN, _) if e.key() == key::F1 => String::new(),
        (ev::KEYDOWN, Device::Keys) if !e.key_repeat() => match sdl::scancode_name(e.scancode()) {
            n if n == "," => "Comma".into(),
            n => n,
        },
        // Escape and a tap give up on a controller that isn't there.
        (ev::KEYDOWN, Device::Pad) if e.key() == key::ESCAPE => String::new(),
        (ev::MOUSEBUTTONDOWN, Device::Keys)
            if e.mouse_which() != TOUCH_MOUSE && (1..=5).contains(&e.mouse_button()) =>
        {
            format!("Mouse{}", e.mouse_button())
        }
        (ev::MOUSEBUTTONDOWN, _) => String::new(),
        (ev::MOUSEWHEEL, Device::Keys) if e.wheel_y() != 0 => if e.wheel_y() > 0 {
            "WheelUp"
        } else {
            "WheelDown"
        }
        .into(),
        (ev::PADBUTTONDOWN, Device::Pad) => PAD_NAMES
            .get(usize::from(e.pad_button()))
            // The PS / Guide button opens the menu.
            .filter(|n| **n != "guide")
            .copied()
            .unwrap_or("")
            .into(),
        (ev::PADAXIS, Device::Pad) if i32::from(e.axis_value()) > 16000 => match e.pad_button() {
            pad::AXIS_LT => "lefttrigger".into(),
            pad::AXIS_RT => "righttrigger".into(),
            _ => return Some(false),
        },
        // Letting go, the pointer moving, the other device: nothing to it.
        (ev::KEYDOWN | ev::PADBUTTONDOWN | ev::PADAXIS | ev::MOUSEMOTION | ev::MOUSEWHEEL, _) => {
            return Some(false);
        }
        _ => return None,
    };
    if name.is_empty() {
        menu::stop_asking();
        return Some(false);
    }
    Some(then(menu::answer(&Own, &name)))
}

fn key_down(e: &Event, fullscreen: bool) -> bool {
    let k = e.key();
    let fresh = !e.key_repeat();
    if fullscreen {
        if fresh {
            toggle_fullscreen();
        }
        return false;
    }
    // Esc skips a running shader compile (the rest compile while playing).
    // SAFETY: null outputs.
    if k == key::ESCAPE
        && !is_open()
        && unsafe {
            crate::prewarm::ffi::phl_prewarm_progress(std::ptr::null_mut(), std::ptr::null_mut(), 0)
        } == 1
    {
        if fresh {
            super::PW_SKIP.store(true, Ordering::Relaxed);
        }
        return false;
    }
    // Esc is the game's START (its pause menu) while the keyboard plays; F1 is this menu.
    if k == key::F1 || (k == key::ESCAPE && !is_open() && !kbm_on()) {
        if fresh {
            set_src(if k == key::F1 { "F1" } else { "Esc" });
            open_menu(!is_open());
        }
        return false;
    }
    if k == key::F2 && !is_open() {
        if fresh {
            crate::photo::open();
        }
        return false;
    }
    if k == key::F3 {
        if fresh {
            step_fps();
        }
        return false;
    }
    if k == key::F4 {
        if fresh {
            // SAFETY: the game's look key.
            unsafe { super::aph_look_key() };
        }
        return false;
    }
    // Android's Back: this menu, open or closed.
    if cfg!(target_os = "android") && k == key::AC_BACK {
        if fresh {
            set_src("Back");
            open_menu(!is_open());
        }
        return false;
    }
    if !is_open() {
        return false;
    }
    if tr_shown() {
        match k {
            key::UP | key::W => return tr_move(-1),
            key::DOWN | key::S => return tr_move(1),
            key::HOME => return tr_move(-1000),
            key::END => return tr_move(1000),
            key::RETURN | key::KP_ENTER | key::SPACE | key::H => {
                if fresh {
                    crate::host_trophies::toggle_hidden();
                }
                return false;
            }
            _ => {}
        }
    }
    let what = match k {
        key::ESCAPE if super::cutscene::just_opened() => return false,
        key::ESCAPE | key::BACKSPACE if fresh => Press::Back,
        key::TAB if e.key_mod() & key::MOD_SHIFT != 0 => Press::PrevPage,
        key::Q | key::PAGEUP => Press::PrevPage,
        key::TAB | key::E | key::PAGEDOWN => Press::NextPage,
        key::UP | key::W => Press::Up,
        key::DOWN | key::S => Press::Down,
        key::LEFT | key::A => Press::Left,
        key::RIGHT | key::D => Press::Right,
        key::RETURN | key::KP_ENTER | key::SPACE if fresh => Press::Ok,
        key::R if fresh => Press::ResetRow,
        key::P if fresh => Press::ResetPage,
        _ => return false,
    };
    press(what)
}

fn tr_move(d: i32) -> bool {
    crate::host_trophies::move_sel(d);
    false
}

fn pad_down(e: &Event) -> bool {
    let b = e.pad_button();
    // One press, one toggle: a second down event within 0.4 s is the same press (a DualSense
    // sent two touchpad downs per click, so the menu opened and closed at once).
    if b == pad::GUIDE || b == pad::TOUCHPAD {
        static LAST: Mutex<Option<Instant>> = Mutex::new(None);
        let now = Instant::now();
        let mut last = lock(&LAST);
        if last.is_some_and(|t| now.duration_since(t) < Duration::from_millis(400)) {
            return false;
        }
        *last = Some(now);
        drop(last);
        set_src(if b == pad::GUIDE {
            "PS / Guide button"
        } else {
            "touchpad"
        });
        open_menu(!is_open());
        return false;
    }
    if b == pad::LEFTSTICK || b == pad::RIGHTSTICK {
        let other = if b == pad::LEFTSTICK {
            pad::RIGHTSTICK
        } else {
            pad::LEFTSTICK
        };
        if sdl::pad_held(e.pad_which(), other) {
            set_src("L3+R3");
            open_menu(!is_open());
            return false;
        }
    }
    if b == pad::RIGHTSTICK && !is_open() && sdl::pad_held(e.pad_which(), pad::BACK) {
        crate::photo::open();
        return false;
    }
    if !is_open() {
        return false;
    }
    if tr_shown() {
        match b {
            pad::UP => return tr_move(-1),
            pad::DOWN => return tr_move(1),
            pad::A | pad::Y => {
                crate::host_trophies::toggle_hidden();
                return false;
            }
            _ => {}
        }
    }
    if let Some(d) = direction(b) {
        hold(d, Some(b));
        return press(d);
    }
    let what = match b {
        pad::A => Press::Ok,
        pad::B => Press::Back,
        pad::X => Press::ResetRow,
        pad::Y => Press::ResetPage,
        pad::LEFTSHOULDER => Press::PrevPage,
        pad::RIGHTSHOULDER => Press::NextPage,
        pad::START => {
            if !super::cutscene::just_opened() {
                open_menu(false);
            }
            return false;
        }
        _ => return false,
    };
    press(what)
}

const fn direction(b: u8) -> Option<Press> {
    Some(match b {
        pad::UP => Press::Up,
        pad::DOWN => Press::Down,
        pad::LEFT => Press::Left,
        pad::RIGHT => Press::Right,
        _ => return None,
    })
}

/// A direction held on a controller, by this button (none: the stick), and when it steps next.
static REPEAT: Mutex<Option<(Press, Option<u8>, Instant)>> = Mutex::new(None);
/// Before a held direction repeats, and between its steps: a keyboard's usual pace.
const REPEAT_AFTER: Duration = Duration::from_millis(400);
const REPEAT_EVERY: Duration = Duration::from_millis(90);

fn hold(d: Press, by: Option<u8>) {
    *lock(&REPEAT) = Some((d, by, Instant::now() + REPEAT_AFTER));
}

/// Button `b` came up.
fn let_go(b: u8) {
    let mut r = lock(&REPEAT);
    if r.is_some_and(|r| r.1 == Some(b)) {
        *r = None;
    }
}

/// The direction to step again now, if one is held long enough.
fn repeat_due(now: Instant) -> Option<Press> {
    let mut r = lock(&REPEAT);
    let (d, _, at) = r.as_mut()?;
    if now < *at {
        return None;
    }
    *at = now + REPEAT_EVERY;
    Some(*d)
}

/// Each pump: a held direction steps again.
pub fn repeat_tick() {
    if !is_open() || tr_shown() || sy_shown() {
        *lock(&REPEAT) = None;
    } else if let Some(d) = repeat_due(Instant::now()) {
        press(d);
    }
}

/// Whether the left stick is held over, across and down.
static STICK_HELD: Mutex<[bool; 2]> = Mutex::new([false; 2]);

/// The left stick back in the middle steps no further.
fn stick_centred(axis: u8, v: i32) {
    if !matches!(axis, pad::AXIS_LEFTX | pad::AXIS_LEFTY) || v.abs() >= 12000 {
        return;
    }
    let a = usize::from(axis == pad::AXIS_LEFTY);
    if std::mem::take(&mut lock(&STICK_HELD)[a]) {
        let mut r = lock(&REPEAT);
        if r.is_some_and(|r| r.1.is_none()) {
            *r = None;
        }
    }
}

/// The left stick steps like the d-pad, and again while it is held.
fn stick(e: &Event) {
    let axis = e.pad_button();
    if axis != pad::AXIS_LEFTX && axis != pad::AXIS_LEFTY {
        return;
    }
    let a = usize::from(axis == pad::AXIS_LEFTY);
    let v = i32::from(e.axis_value());
    let dir = if v > 20000 {
        1
    } else if v < -20000 {
        -1
    } else {
        0
    };
    {
        let mut held = lock(&STICK_HELD);
        if !is_open() || dir == 0 || held[a] {
            return;
        }
        held[a] = true;
    }
    if tr_shown() {
        if a == 1 {
            crate::host_trophies::move_sel(dir);
        }
    } else {
        let d = match (a, dir > 0) {
            (1, false) => Press::Up,
            (1, true) => Press::Down,
            (_, false) => Press::Left,
            (_, true) => Press::Right,
        };
        hold(d, None);
        press(d);
    }
}

fn mouse_down(e: &Event) -> bool {
    let b = e.mouse_button();
    let p = e.mouse_xy();
    if !is_open() {
        // A click in the game window captures the mouse for the camera (the click itself does
        // nothing else); Alt+Tab, F1 or the save screen let it go.
        if e.mouse_which() == TOUCH_MOUSE || !(1..=5).contains(&b) {
            return false;
        }
        if crate::host_input::capture().granted == 0 {
            if kbm_on() {
                mouse_capture(true);
            }
            return false;
        }
        crate::host_input::button(i32::from(b), true);
        return false;
    }
    let (x, y) = to_px(p);
    let finger = e.mouse_which() == TOUCH_MOUSE;
    // A finger acts on lifting: it may be a drag.
    if down((x, y)) || finger {
        return false;
    }
    tap(x, y, if b == sdl::BUTTON_RIGHT { -1 } else { 1 })
}

fn window_event(e: &Event) {
    match e.window_event() {
        win_ev::FOCUS_LOST => {
            mouse_auto(Why::FocusLost);
            mouse_capture(false);
        }
        win_ev::FOCUS_GAINED => mouse_auto(Why::FocusBack),
        win_ev::SIZE_CHANGED => {
            let w = win();
            if w.is_null() || sdl::window_flags(w) & (flag::FULLSCREEN | flag::MAXIMIZED) != 0 {
                return;
            }
            // A window dragged to a new size keeps it next time.
            let (ww, wh) = e.window_data();
            let changed = with_opts(|s| {
                let c =
                    s.o.display_mode == DISPLAY_WINDOWED && (s.o.win_w != ww || s.o.win_h != wh);
                if c {
                    (s.o.win_w, s.o.win_h) = (ww, wh);
                    s.o.gen_ += 1;
                }
                c
            });
            if changed {
                super::mark_dirty();
            }
        }
        _ => {}
    }
}

/// `int rsx_host_ui_event(const SDL_Event* e)`: [`event`]; 1 for quit.
///
/// # Safety
/// `e` is null or an SDL2 event.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_host_ui_event(e: *const Event) -> c_int {
    // SAFETY: as the caller promises.
    unsafe { e.as_ref() }.map_or(0, |e| c_int::from(event(e)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Also while a row waits for a button, which takes the event itself.
    #[test]
    fn a_stick_let_go_stops_stepping() {
        let _t = crate::host_ui::items::tests::turn();
        lock(&STICK_HELD)[0] = true;
        hold(Press::Right, None);
        stick_centred(pad::AXIS_LEFTX, 20000);
        assert!(lock(&REPEAT).is_some(), "still held");
        stick_centred(pad::AXIS_LEFTX, 300);
        assert!(lock(&REPEAT).is_none() && !lock(&STICK_HELD)[0]);
    }

    #[test]
    fn a_held_direction_steps_again_after_a_moment() {
        let _t = crate::host_ui::items::tests::turn();
        let t0 = Instant::now();
        hold(Press::Down, Some(pad::DOWN));
        assert_eq!(repeat_due(t0 + Duration::from_millis(300)), None);
        let t1 = t0 + Duration::from_millis(500);
        assert_eq!(repeat_due(t1), Some(Press::Down));
        assert_eq!(repeat_due(t1 + Duration::from_millis(50)), None);
        assert_eq!(
            repeat_due(t1 + Duration::from_millis(95)),
            Some(Press::Down)
        );
        let_go(pad::UP);
        assert!(lock(&REPEAT).is_some(), "another button");
        let_go(pad::DOWN);
        assert_eq!(repeat_due(t1 + Duration::from_secs(1)), None);
    }
}
