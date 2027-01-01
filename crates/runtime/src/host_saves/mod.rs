//! The save data screen (`rsx_host_ui_save_pick`): the PS3 shows its own save list when a
//! title asks for one, and this is the native stand-in. The game's saves with their ICON0 art,
//! location and play time, a "New save" row when offered, overwrite and delete with
//! confirmation, styled after the game's own pause menu (dark navy, cyan).
//!
//! `host_ui/event.rs` decodes SDL events into [`Input`]; `host_ui/script.rs` (`pick_save`)
//! blocks the guest thread until the player chooses. Under a finger the list scrolls as a
//! phone's does (`scroll.rs`), a tap on a row only selects it, and the buttons at the foot do
//! the rest: a load can't be taken back, so no stray tap starts one. `view.rs` draws it all.

mod scroll;
#[cfg(test)]
mod tests;
mod view;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use crate::host_sheet::{self, Fill, TROPHY_Y};
use scroll::Scroll;
pub use view::draw;

/// `RSX_SAVE_PICK_*` and `RSX_SAVE_MODE_DELETE`.
pub const PICK_NEW: i32 = -2;
pub const PICK_CANCEL: i32 = -1;
pub const MODE_DELETE: i32 = 2;
const MAX: usize = 64;
const ICON_W: usize = 240;
const ICON_H: usize = 132;
/// Icon cells above the trophy cells.
const ICONS: usize = (host_sheet::W / ICON_W) * (TROPHY_Y / ICON_H);

/// A save's picture: RGBA, `w` by `h`.
#[derive(Clone, Debug)]
pub struct Icon {
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<u8>,
}

/// A save as the screen shows it.
#[derive(Clone, Debug, Default)]
pub struct Entry {
    pub dir: String,
    pub title: String,
    pub subtitle: String,
    pub detail: String,
    pub when: String,
    pub mtime: i64,
    pub icon: Option<Icon>,
}

/// Deletes the save in a folder; whether it did.
pub type Delete = fn(&str) -> bool;

/// The question over the list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Confirm {
    #[default]
    None,
    Overwrite,
    Delete,
}

/// What can be pressed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hit {
    Row(usize),
    /// The buttons at the foot: back, delete the selected save, and load it (or save over it).
    Back,
    Delete,
    Go,
    /// The question's.
    Yes,
    No,
}

/// What the player has in hand, for the words at the foot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hands {
    Keys,
    Pad,
    Finger,
}

/// How the selected row comes on screen at the next frame, which knows the rows' height.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Reveal {
    #[default]
    No,
    AtOnce,
    Glide,
}

/// The finger on the screen: the first one down.
#[derive(Clone, Copy, Debug)]
struct Press {
    id: i64,
    from: (f32, f32),
    on: Option<Hit>,
    /// Still on what it went down on.
    held: bool,
}

#[derive(Default)]
struct Screen {
    is_save: i32,
    allow_new: bool,
    e: Vec<Entry>,
    gone: Vec<bool>,
    icon: Vec<Option<usize>>,
    sel: usize,
    confirm: Confirm,
    yes: bool,
    result: Option<i32>,
    del: Option<Delete>,
    msg: Option<(&'static str, Instant)>,
    scroll: Scroll,
    reveal: Reveal,
    /// A row's height and the list's, as last drawn, in pixels; and the pixels in a dp.
    row_h: f32,
    view_h: f32,
    dp: f32,
    /// Where everything is that can be pressed (left, top, right, bottom), in target pixels.
    hits: Vec<([f32; 4], Hit)>,
    press: Option<Press>,
    /// None until the player presses something here.
    hands: Option<Hands>,
    /// A finger was here: the buttons at the foot stay.
    touched: bool,
    axis_held: [bool; 2],
}

static SCREEN: Mutex<Option<Screen>> = Mutex::new(None);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static MOVING: AtomicBool = AtomicBool::new(false);

fn screen() -> MutexGuard<'static, Option<Screen>> {
    SCREEN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What sent a press that more than one can. `Touch`: the phone's own Back, button or gesture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum By {
    Keys,
    Pad,
    Touch,
}

/// What the player did on the screen. Positions are in target pixels; `ms` is the event's own
/// time and `id` the finger.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Input {
    Up(By),
    Down(By),
    /// Left or right: Yes / No in the confirm box.
    Toggle(By),
    Activate(By),
    Back(By),
    Delete(By),
    /// The left stick (`y`: the vertical axis).
    Stick {
        y: bool,
        value: i32,
    },
    Wheel(i32),
    MouseMove(f32, f32),
    MouseDown {
        x: f32,
        y: f32,
        right: bool,
    },
    FingerDown {
        id: i64,
        x: f32,
        y: f32,
        ms: u32,
    },
    FingerMotion {
        id: i64,
        x: f32,
        y: f32,
        ms: u32,
    },
    FingerUp {
        id: i64,
        ms: u32,
    },
}

impl Input {
    /// What it was done with. None for a stick at rest, which is never quite still.
    const fn hands(self) -> Option<Hands> {
        match self {
            Self::Stick { value, .. } if value.abs() <= 20000 => None,
            Self::Up(By::Pad)
            | Self::Down(By::Pad)
            | Self::Toggle(By::Pad)
            | Self::Activate(By::Pad)
            | Self::Back(By::Pad)
            | Self::Delete(By::Pad)
            | Self::Stick { .. } => Some(Hands::Pad),
            Self::Back(By::Touch)
            | Self::FingerDown { .. }
            | Self::FingerMotion { .. }
            | Self::FingerUp { .. } => Some(Hands::Finger),
            _ => Some(Hands::Keys),
        }
    }
}

impl Screen {
    /// Rows: "New save" first when offered, then the saves still there, latest first (the
    /// rows keep their entry index, so what is returned is unchanged; a stable sort).
    fn rows(&self) -> Vec<i32> {
        let mut saves: Vec<usize> = (0..self.e.len()).filter(|&i| !self.gone[i]).collect();
        saves.sort_by(|&a, &b| self.e[b].mtime.cmp(&self.e[a].mtime));
        let new = self.allow_new.then_some(PICK_NEW);
        new.into_iter()
            .chain(saves.into_iter().map(|i| i32::try_from(i).unwrap_or(0)))
            .collect()
    }

    fn asking(&self) -> bool {
        self.confirm != Confirm::None
    }

    fn finish(&mut self, r: i32) {
        self.result = Some(r);
    }

    fn ask(&mut self, what: Confirm) {
        (self.confirm, self.yes) = (what, false); // No first
    }

    /// Enter / Cross on the selected row, or in the confirm box.
    fn activate(&mut self, now: Instant) {
        let rows = self.rows();
        let what = std::mem::take(&mut self.confirm);
        if what != Confirm::None {
            let Some(&i) = rows.get(self.sel).filter(|_| self.yes) else {
                return;
            };
            if what == Confirm::Overwrite {
                self.finish(i);
            } else if let Ok(iu) = usize::try_from(i) {
                let ok = self.del.is_some_and(|d| d(&self.e[iu].dir));
                if ok {
                    self.gone[iu] = true;
                }
                let said = if ok {
                    "Save deleted"
                } else {
                    "Could not delete that save"
                };
                self.msg = Some((said, now));
                self.sel = self.sel.min(self.rows().len().saturating_sub(1));
                self.reveal = Reveal::Glide;
            }
            return;
        }
        let Some(&i) = rows.get(self.sel) else { return };
        if self.is_save == MODE_DELETE {
            self.delete();
        } else if i == PICK_NEW || self.is_save == 0 {
            self.finish(i);
        } else {
            self.ask(Confirm::Overwrite);
        }
    }

    /// The selected row is a save, and saves can be deleted.
    fn can_delete(&self) -> bool {
        self.del.is_some() && self.rows().get(self.sel).is_some_and(|&i| i >= 0)
    }

    fn delete(&mut self) {
        if !self.asking() && self.can_delete() {
            self.ask(Confirm::Delete);
        }
    }

    fn back(&mut self) {
        if std::mem::take(&mut self.confirm) == Confirm::None {
            self.finish(PICK_CANCEL);
        }
    }

    fn toggle(&mut self) {
        if self.asking() {
            self.yes = !self.yes;
        }
    }

    fn move_by(&mut self, dir: i32) {
        if self.asking() {
            self.yes = !self.yes;
            return;
        }
        let n = i32::try_from(self.rows().len()).unwrap_or(0);
        if n == 0 {
            return;
        }
        self.sel = usize::try_from((i32::try_from(self.sel).unwrap_or(0) + dir).rem_euclid(n))
            .unwrap_or(0);
        self.reveal = Reveal::Glide;
    }

    /// What is at (x, y) in target pixels: with the confirm box up, only its buttons.
    fn hit(&self, x: f32, y: f32) -> Option<Hit> {
        self.hits
            .iter()
            .find(|(b, h)| {
                matches!(h, Hit::Yes | Hit::No) == self.asking()
                    && (b[0]..b[2]).contains(&x)
                    && (b[1]..b[3]).contains(&y)
            })
            .map(|h| h.1)
    }

    /// The selected row's top and bottom in the list, in pixels.
    #[allow(clippy::cast_precision_loss, reason = "at most 65 rows")]
    fn sel_at(&self) -> (f32, f32) {
        let top = self.sel as f32 * self.row_h;
        (top, top + self.row_h)
    }

    /// At least half of the selected row is on screen.
    fn sel_shown(&self, now: Instant) -> bool {
        let (top, bottom) = self.sel_at();
        let o = self.scroll.at(now);
        bottom.min(o + self.view_h) - top.max(o) >= self.row_h * 0.5
    }

    /// A press on a button. One that would act on a save scrolled out of sight shows that save
    /// instead.
    fn push(&mut self, h: Hit, now: Instant) {
        if matches!(h, Hit::Yes | Hit::No) != self.asking() {
            return; // the question came or went under the finger
        }
        match h {
            Hit::Row(_) => {}
            Hit::Back => self.back(),
            Hit::Yes | Hit::No => {
                self.yes = h == Hit::Yes;
                self.activate(now);
            }
            Hit::Delete | Hit::Go if !self.sel_shown(now) => self.reveal = Reveal::Glide,
            Hit::Delete => self.delete(),
            Hit::Go => self.activate(now),
        }
    }

    fn input(&mut self, i: Input, now: Instant) {
        if let Some(h) = i.hands() {
            self.hands = Some(h);
            self.touched |= h == Hands::Finger;
        }
        match i {
            Input::Up(_) => self.move_by(-1),
            Input::Down(_) => self.move_by(1),
            Input::Toggle(_) => self.toggle(),
            Input::Activate(_) => self.activate(now),
            Input::Back(_) => self.back(),
            Input::Delete(_) => self.delete(),
            Input::Stick { y, value } => {
                let a = usize::from(y);
                if value.abs() < 12000 {
                    self.axis_held[a] = false;
                }
                if value.abs() > 20000 && !self.axis_held[a] {
                    self.axis_held[a] = true;
                    if y {
                        self.move_by(value.signum());
                    } else {
                        self.toggle();
                    }
                }
            }
            Input::Wheel(dy) => {
                if dy != 0 {
                    self.move_by(-dy.signum());
                }
            }
            Input::MouseMove(x, y) => match self.hit(x, y) {
                Some(Hit::Row(r)) => self.sel = r,
                Some(h @ (Hit::Yes | Hit::No)) => self.yes = h == Hit::Yes,
                _ => {}
            },
            Input::MouseDown { x, y, right } => match self.hit(x, y) {
                Some(Hit::Row(r)) => {
                    self.sel = r;
                    if right {
                        self.delete();
                    } else {
                        self.activate(now);
                    }
                }
                Some(h) => self.push(h, now),
                None => {}
            },
            Input::FingerDown { id, x, y, ms } => {
                if self.press.is_some() {
                    return;
                }
                let on = self.hit(x, y);
                self.press = Some(Press {
                    id,
                    from: (x, y),
                    on,
                    held: true,
                });
                // Anywhere but on a button, a finger has the list.
                if !self.asking() && matches!(on, None | Some(Hit::Row(_))) {
                    self.scroll.down(y, ms, now);
                }
            }
            Input::FingerMotion { id, x, y, ms } => {
                let on = self.hit(x, y);
                let slop = scroll::SLOP * self.dp;
                let Some(p) = self.press.as_mut().filter(|p| p.id == id) else {
                    return;
                };
                let near = (x - p.from.0).hypot(y - p.from.1) <= slop;
                p.held = near || (on == p.on && !matches!(on, Some(Hit::Row(_))));
                self.scroll.drag(y, ms);
            }
            Input::FingerUp { id, ms } => {
                let Some(p) = self.press.take_if(|p| p.id == id) else {
                    return;
                };
                let tap = self.scroll.up(ms, now);
                match p.on {
                    Some(Hit::Row(r)) => {
                        if tap && p.held && !self.asking() {
                            self.sel = r.min(self.rows().len().saturating_sub(1));
                            self.reveal = Reveal::Glide;
                        }
                    }
                    Some(h) if p.held => self.push(h, now),
                    _ => {}
                }
            }
        }
    }

    fn note_moving(&self, now: Instant) {
        let moving = self.reveal != Reveal::No || self.scroll.moving(now);
        MOVING.store(moving, Ordering::Relaxed);
    }
}

/// One input to the screen (none up: ignored).
pub fn input(i: Input) {
    if let Some(s) = screen().as_mut() {
        let now = Instant::now();
        s.input(i, now);
        s.note_moving(now);
    }
}

/// The list is moving, or a finger is on it: the next frame looks different, so a host that
/// presents by itself while the game is stopped should do it as often as the display can show.
#[must_use]
pub fn moving() -> bool {
    MOVING.load(Ordering::Relaxed)
}

/// The screen goes up with `entries` (their icons into the sheet); `initial` is the row to
/// start on (an entry index or [`PICK_NEW`]).
pub fn begin(
    is_save: i32,
    mut entries: Vec<Entry>,
    allow_new: bool,
    initial: i32,
    del: Option<Delete>,
) {
    entries.truncate(MAX);
    let cols = host_sheet::W / ICON_W;
    let icon = entries
        .iter_mut()
        .enumerate()
        .map(|(i, e)| {
            // The sheet has the pixels from here on.
            let Icon { w, h, rgba } = e.icon.take()?;
            if i >= ICONS || w == 0 || h == 0 || rgba.len() < w * h * 4 {
                return None;
            }
            let (cx, cy) = ((i % cols) * ICON_W, (i / cols) * ICON_H);
            host_sheet::put(
                cx,
                cy,
                ICON_W,
                ICON_H,
                &rgba,
                w,
                h,
                Fill::Over([20, 40, 70]),
            );
            Some(i)
        })
        .collect();
    let mut s = Screen {
        is_save,
        allow_new,
        gone: vec![false; entries.len()],
        e: entries,
        icon,
        del,
        ..Screen::default()
    };
    let rows = s.rows();
    s.sel = rows.iter().position(|&r| r == initial).unwrap_or(0);
    s.reveal = Reveal::AtOnce;
    *screen() = Some(s);
    ACTIVE.store(true, Ordering::Release);
}

/// The player's choice once made.
#[must_use]
pub fn result() -> Option<i32> {
    screen().as_ref().and_then(|s| s.result)
}

/// The screen goes down.
pub fn end() {
    ACTIVE.store(false, Ordering::Release);
    MOVING.store(false, Ordering::Relaxed);
    *screen() = None;
}

/// The screen is up.
#[must_use]
pub fn active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}
