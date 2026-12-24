//! What the window thread does each pump outside the events: the menu asked for by the game
//! (Select held, Quit or Restart picked in the game's own menus), the Saves page's clipboard and
//! keyboard, and the `APH_UI_FILE` test script's keys, buttons, text and screenshots.

use std::ffi::{c_char, c_int, c_uint};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use super::sdl::{self, Event, ev, key, pad};
use super::{is_open, lock, open_menu, set_src};
use crate::host_input::Script;
use crate::host_saves;

unsafe extern "C" {
    fn ps3_qpc_us() -> u64;
    fn cellGcm_flip_request_count() -> c_uint;
}

/// Screenshots the script asked for: one at a path, or a burst of the next frames into a
/// directory.
struct Shots {
    one: Option<String>,
    burst_dir: String,
    burst_n: u32,
    burst_k: u32,
}
static SHOTS: Mutex<Shots> = Mutex::new(Shots {
    one: None,
    burst_dir: String::new(),
    burst_n: 0,
    burst_k: 0,
});

/// The next screenshot's path, if one is asked for: "burst" names each
/// `<dir>/b<k>_<host us>_<flip>.ppm` (host microseconds at the present, the game's flip count),
/// how far a moving object travels from one frame to the next.
#[must_use]
pub fn take_shot() -> Option<String> {
    let mut s = lock(&SHOTS);
    if let Some(p) = s.one.take() {
        return Some(p);
    }
    if s.burst_n == 0 {
        return None;
    }
    s.burst_n -= 1;
    let k = s.burst_k;
    s.burst_k += 1;
    // SAFETY: the toolkit's clock and the game's flip count.
    let (us, flip) = unsafe { (ps3_qpc_us(), cellGcm_flip_request_count()) };
    Some(format!("{}/b{k:04}_{us}_{flip}.ppm", s.burst_dir))
}

static MENU_REQ: AtomicBool = AtomicBool::new(false);
/// Quit Game or Restart Game picked in the game's own menus.
const QUIT: i32 = 1;
const RESTART: i32 = 2;
static QUIT_CONFIRM: AtomicI32 = AtomicI32::new(0);

/// The menu opens where Quit or Restart asks to be pressed again; Back closes it and leaves the
/// game as it was.
fn quit_confirm_open() {
    let what = QUIT_CONFIRM.swap(0, Ordering::AcqRel);
    if what == 0 {
        return;
    }
    let quit = what == QUIT;
    set_src(if quit {
        "Quit Game in the game's menu"
    } else {
        "Restart Game in the game's menu"
    });
    open_menu(true);
    super::menu::confirm(quit);
}

/// A key or button by its script name, as SDL would send it.
fn press(s: &Script) -> Option<Event> {
    const KEYS: [(&str, i32); 24] = [
        ("F1", key::F1),
        ("F2", key::F2),
        ("F3", key::F3),
        ("F11", key::F11),
        ("ESC", key::ESCAPE),
        ("UP", key::UP),
        ("DOWN", key::DOWN),
        ("LEFT", key::LEFT),
        ("RIGHT", key::RIGHT),
        ("ENTER", key::RETURN),
        ("TAB", key::TAB),
        ("PGUP", key::PAGEUP),
        ("PGDN", key::PAGEDOWN),
        ("W", key::W),
        ("A", key::A),
        ("S", key::S),
        ("D", key::D),
        ("Q", key::Q),
        ("E", key::E),
        ("H", key::H),
        ("N", key::N),
        ("P", key::P),
        ("R", key::R),
        ("BACKSPACE", key::BACKSPACE),
    ];
    const PADS: [(&str, u8); 13] = [
        ("GUIDE", pad::GUIDE),
        ("A", pad::A),
        ("B", pad::B),
        ("X", pad::X),
        ("Y", pad::Y),
        ("R3", pad::RIGHTSTICK),
        ("START", pad::START),
        ("UP", pad::UP),
        ("DOWN", pad::DOWN),
        ("LEFT", pad::LEFT),
        ("RIGHT", pad::RIGHT),
        ("LB", pad::LEFTSHOULDER),
        ("RB", pad::RIGHTSHOULDER),
    ];
    match s {
        // `W` presses, `-W` lets go.
        Script::Key(n) => {
            let (kind, n) = n
                .strip_prefix('-')
                .map_or((ev::KEYDOWN, n.as_str()), |n| (ev::KEYUP, n));
            KEYS.iter().find(|k| k.0 == n).map(|&(_, k)| {
                let mut e = Event::new(kind);
                e.set_key(k);
                e
            })
        }
        Script::Pad(n) => PADS.iter().find(|p| p.0 == n).map(|&(_, b)| {
            let mut e = Event::new(ev::PADBUTTONDOWN);
            e.set_pad_button(-1, b);
            e
        }),
        Script::Text(t) => {
            let mut e = Event::new(ev::TEXTINPUT);
            e.set_text(t);
            Some(e)
        }
        _ => None,
    }
}

/// Each pump of the window thread.
pub fn poll() {
    if MENU_REQ.swap(false, Ordering::Relaxed) && !is_open() {
        set_src("Select held");
        open_menu(true);
    }
    quit_confirm_open();
    super::cutscene::poll();
    super::game_menu::poll();
    super::event::sy_tick();
    super::event::repeat_tick();
    let Some(s) = crate::host_input::script_next() else {
        return;
    };
    if let Some(e) = press(&s) {
        super::event::event(&e);
        return;
    }
    match s {
        Script::Paste(t) => {
            let page = crate::saves_page::page();
            if page.typing() {
                page.text(&t);
            }
        }
        Script::Shot(p) => lock(&SHOTS).one = Some(p),
        Script::Burst(n, dir) => {
            let mut s = lock(&SHOTS);
            (s.burst_dir, s.burst_n, s.burst_k) = (dir, n.max(0).cast_unsigned(), 0);
        }
        Script::Dialog(kind, text) => {
            crate::libs::system::msg_dialog::test_open(kind, &text);
        }
        Script::Click(x, y) => {
            for kind in [ev::MOUSEMOTION, ev::MOUSEBUTTONDOWN, ev::MOUSEBUTTONUP] {
                let mut e = Event::new(kind);
                e.set_mouse(x, y, 1);
                super::event::event(&e);
            }
        }
        #[allow(clippy::cast_precision_loss, reason = "thousandths")]
        Script::Touch(x, y) => {
            for kind in [ev::FINGERDOWN, ev::FINGERUP] {
                let mut e = Event::new(kind);
                e.set_finger(x as f32 / 1000.0, y as f32 / 1000.0);
                super::event::event(&e);
            }
        }
        // A key, by its SDL name, held for the game.
        Script::Hold(ms, name) => match sdl::scancode(&name) {
            Some(sc) => crate::host_input::hold(sc, ms),
            None => eprintln!("[ui script] hold: unknown key \"{name}\""),
        },
        Script::Key(_) | Script::Pad(_) | Script::Text(_) => {}
    }
}

/// `void rsx_host_ui_poll_script(void)`: [`poll`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_poll_script() {
    if sdl::present() {
        poll();
    }
}

/// `int rsx_host_ui_take_shot(char* out, int n)`: [`take_shot`] into `out`; 1 when there is one.
///
/// # Safety
/// `out` is null or `n` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_host_ui_take_shot(out: *mut c_char, n: c_int) -> c_int {
    let Some(p) = take_shot() else { return 0 };
    // SAFETY: as the caller promises.
    unsafe { crate::host_rows::put(&p, out, usize::try_from(n).unwrap_or(0)) };
    1
}

/// `void rsx_host_ui_request_menu(void)`: open the menu at the next pump (Select held).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_request_menu() {
    MENU_REQ.store(true, Ordering::Relaxed);
}

/// `void rsx_host_ui_confirm_quit(void)`: Quit Game picked in the game's own menu.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_confirm_quit() {
    QUIT_CONFIRM.store(QUIT, Ordering::Release);
}

/// `void rsx_host_ui_confirm_restart(void)`: Restart Game picked in the game's own menu.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_confirm_restart() {
    QUIT_CONFIRM.store(RESTART, Ordering::Release);
}

/// What the save list is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveScreen {
    Load,
    /// `new`: with a "New save" row.
    Save {
        new: bool,
    },
    Delete,
}

/// What the player chose on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice {
    /// The entry at this index.
    Row(usize),
    New,
    Closed,
}

/// Shows the save list, the guest thread waiting (and reading the pad, or the screen gets no
/// buttons) until the player chooses. `start` is the row it starts on, none for "New save".
/// None: there is no window, or `APH_SAVE_UI=0`.
pub fn pick_save(
    screen: SaveScreen,
    entries: Vec<host_saves::Entry>,
    start: Option<usize>,
    delete: host_saves::Delete,
) -> Option<Choice> {
    if super::options().save_ui == 0 || super::win().is_null() {
        return None;
    }
    let new = screen == SaveScreen::Save { new: true };
    eprintln!("[save ui] {screen:?}: {} saves", entries.len());
    let mode = match screen {
        SaveScreen::Load => 0,
        SaveScreen::Save { .. } => 1,
        SaveScreen::Delete => host_saves::MODE_DELETE,
    };
    let start = start
        .and_then(|i| i32::try_from(i).ok())
        .unwrap_or(host_saves::PICK_NEW);
    host_saves::begin(mode, entries, new, start, Some(delete));
    let r = loop {
        if let Some(r) = host_saves::result() {
            break r;
        }
        crate::libs::input::pad::poll();
        std::thread::sleep(std::time::Duration::from_millis(10));
    };
    host_saves::end();
    let choice = match r {
        host_saves::PICK_NEW => Choice::New,
        r => usize::try_from(r).map_or(Choice::Closed, Choice::Row),
    };
    eprintln!("[save ui] chose {choice:?}");
    Some(choice)
}
