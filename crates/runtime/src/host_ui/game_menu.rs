//! The settings in the game's own menu. A game whose Options screen can take pages of rows shows
//! these there, in its own lists and bars: it asks for the pages ([`tabs`], [`rows`]) and hands
//! back what was pressed ([`press`]). What a row says and does is the Settings menu's
//! ([`super::menu`]). The game's own options are among them ([`Line::own`]), so its screen needs
//! no pages of its own for those; one it has no value for now isn't shown.
//!
//! The game's thread asks; a press waits for the window's thread ([`poll`]), as a click there does.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::items::{self, Act, Page, Sub};
use super::menu::{self, Kind, Press, Row};
use super::words::tr;
use super::{Own, then};

/// One page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tab {
    page: Page,
    sub: Option<Sub>,
}

impl Tab {
    #[must_use]
    pub fn name(self) -> &'static str {
        tr(self.sub.map_or(self.page.name(), Sub::name))
    }

    /// The page with the saves.
    #[must_use]
    pub fn saves(self) -> bool {
        self.page == Page::Saves && self.sub.is_none()
    }
}

/// One row of a page.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub at: At,
    pub row: Row,
    /// For one of the game's own options, its key and its value now.
    pub own: Option<(&'static str, String)>,
}

/// What a row does, by its place on the page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum At {
    Row(usize),
    /// Every setting on the page as the game comes.
    Reset,
    /// Starts the game again, for the changes that wait for it.
    Restart,
}

/// What was done to a row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Did {
    Press(Press),
    /// Its bar set there, from 0 to 1.
    Slide(f32),
}

/// The pages with something on them, each followed by the ones behind it.
#[must_use]
pub fn tabs() -> Vec<Tab> {
    let mut all = Vec::new();
    for page in Page::ALL {
        if page == Page::Quit {
            continue;
        }
        let behind = menu::rows_at(&Own, page, None);
        if behind.iter().any(|r| {
            !matches!(
                r.2.map(|i| i.act),
                Some(Act::Open(Sub::Rows(_) | Sub::Cheats))
            )
        }) {
            all.push(Tab { page, sub: None });
        }
        all.extend(behind.iter().filter_map(|r| match r.2.map(|i| i.act) {
            Some(Act::Open(s @ (Sub::Rows(_) | Sub::Cheats))) => Some(Tab { page, sub: Some(s) }),
            _ => None,
        }));
    }
    all
}

/// The page's rows, and at its foot the ones every page has.
#[must_use]
pub fn rows(tab: Tab) -> Vec<Line> {
    let mut out: Vec<Line> = menu::rows_at(&Own, tab.page, tab.sub)
        .into_iter()
        // A page of its own has its tab.
        .filter(|r| {
            !matches!(
                r.2.map(|i| i.act),
                Some(Act::Open(Sub::Rows(_) | Sub::Cheats))
            )
        })
        .map(|(i, row, item)| Line {
            at: At::Row(i),
            row,
            own: item
                .filter(|i| matches!(i.act, Act::Game { .. }))
                .and_then(|i| Some((i.key, items::row_value(&Own, &i)?))),
        })
        .collect();
    let (reset, restart) = menu::sure_at(tab.page, tab.sub);
    let foot = |at: At, label: &'static str, sure: bool, help: String| Line {
        at,
        row: Row {
            kind: Kind::Do,
            label: tr(label).into(),
            value: if sure { tr("Press again") } else { "" }.into(),
            help,
            changed: false,
            live: true,
            warn: false,
        },
        own: None,
    };
    if tab.sub != Some(Sub::Cheats) {
        let help = tr("Every setting on this page goes back to how the game comes.");
        out.push(foot(At::Reset, "Reset this page", reset, help.into()));
    }
    if items::waiting_count(&Own) > 0 {
        let help = menu::view(&Own).note;
        out.push(foot(At::Restart, "Apply and restart", restart, help));
    }
    out
}

static QUEUE: Mutex<Vec<(Tab, At, Did)>> = Mutex::new(Vec::new());

/// A row of the game's menu was pressed.
pub fn press(tab: Tab, at: At, did: Did) {
    QUEUE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push((tab, at, did));
}

/// The window's thread, each pump: does what was pressed.
pub(super) fn poll() {
    let all = std::mem::take(&mut *QUEUE.lock().unwrap_or_else(PoisonError::into_inner));
    for (tab, at, did) in all {
        let Tab { page, sub } = tab;
        let done = match (at, did) {
            (At::Row(i), _) => {
                menu::aim(page, sub, i);
                match did {
                    Did::Slide(x) => menu::slide(&Own, i, x),
                    // Trophies and saves have a screen of their own, and a question its box: over
                    // the game's menu, and Back leaves it.
                    Did::Press(p) => {
                        let done = menu::press(&Own, p);
                        if let Some(Sub::Trophies | Sub::Sync | Sub::Ask) = menu::sub() {
                            let here = menu::here();
                            super::set_src("the game's menu");
                            super::open_menu(true);
                            menu::alone(here);
                        }
                        done
                    }
                }
            }
            (At::Reset, _) => {
                menu::aim(page, sub, 0);
                menu::press(&Own, Press::ResetPage)
            }
            (At::Restart, _) => {
                // Asked for once, it stays picked for the second press.
                if !menu::sure_at(page, sub).1 {
                    menu::aim(page, sub, 0);
                }
                menu::apply(&Own)
            }
        };
        let _ = then(done);
        CHANGED.fetch_add(1, Ordering::Release);
    }
    let up = up();
    if WAS_UP.swap(up, Ordering::AcqRel) != up {
        if up {
            super::event::mouse_capture(false);
        } else {
            super::event::mouse_auto(super::event::Why::Closed);
        }
        super::update_cursor();
    }
}

static CHANGED: AtomicU64 = AtomicU64::new(0);
static WAS_UP: AtomicBool = AtomicBool::new(false);
static SEEN: Mutex<Option<Instant>> = Mutex::new(None);
static CLICK: Mutex<Click> = Mutex::new(Click {
    number: 0,
    x: 0.0,
    y: 0.0,
    back: false,
    finger: false,
});

/// A click or a tap, as a fraction of the window.
#[derive(Clone, Copy, Debug)]
pub struct Click {
    /// Grows with each.
    pub number: u32,
    pub x: f32,
    pub y: f32,
    /// The right button: back.
    pub back: bool,
    pub finger: bool,
}

/// A setting changed without a press.
pub(super) fn touch() {
    CHANGED.fetch_add(1, Ordering::Release);
}

/// Grows with every press done: the rows may read differently.
#[must_use]
pub fn changed() -> u64 {
    CHANGED.load(Ordering::Acquire)
}

/// A menu of the game's that takes clicks is up now (said each frame it is).
pub fn showing() {
    *SEEN.lock().unwrap_or_else(PoisonError::into_inner) = Some(Instant::now());
}

/// It was up a moment ago.
#[must_use]
pub fn up() -> bool {
    SEEN.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .is_some_and(|t| t.elapsed() < Duration::from_millis(250))
}

/// A click or a tap while it is up, in window points.
#[allow(clippy::cast_precision_loss, reason = "window points")]
pub(super) fn click((x, y): (i32, i32), back: bool, finger: bool) {
    let (w, h) = window();
    let mut c = CLICK.lock().unwrap_or_else(PoisonError::into_inner);
    *c = Click {
        number: c.number.wrapping_add(1),
        x: x as f32 / w as f32,
        y: y as f32 / h as f32,
        back,
        finger,
    };
}

/// The last click.
#[must_use]
pub fn clicked() -> Click {
    *CLICK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The window's size in points; as the menus are drawn while there is none.
fn window() -> (i32, i32) {
    match super::sdl::window_size(super::win()) {
        (w, h) if w > 0 && h > 0 => (w, h),
        _ => (1280, 720),
    }
}

/// The window's width over its height.
#[must_use]
#[allow(clippy::cast_precision_loss, reason = "window sizes")]
pub fn window_shape() -> f32 {
    let (w, h) = window();
    w as f32 / h as f32
}
