//! The save data screen (`rsx_host_ui_save_pick`): the PS3 shows its own save list when a
//! title asks for one, and this is the native stand-in. The game's saves with their ICON0 art,
//! location and play time, a "New save" row when offered, overwrite and delete with
//! confirmation, styled after the game's own pause menu (dark navy, cyan). Ported from
//! `libs/video/rsx_host_ui.c` (`s_sv`, `sv_*`); the C still decodes SDL events into the calls
//! below and blocks the guest thread until the player chooses.

use std::ffi::c_int;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::host_draw::{COut, Draw, rgba, with_out};
use crate::host_sheet::{self, Fill, TROPHY_Y};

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

#[derive(Default)]
struct Screen {
    is_save: i32,
    allow_new: bool,
    e: Vec<Entry>,
    gone: Vec<bool>,
    icon: Vec<Option<usize>>,
    sel: usize,
    top: usize,
    vis: usize,
    /// 1 overwrite, 2 delete; Yes selected.
    confirm: u8,
    yes: bool,
    result: Option<i32>,
    del: Option<Delete>,
    msg: Option<(&'static str, Instant)>,
    /// Rows on screen and the confirm buttons, in target pixels, for the pointer.
    hx: (f32, f32),
    hrows: Vec<(f32, f32, usize)>,
    buttons: [(f32, f32); 2],
    by: (f32, f32),
    /// A finger on the list: down, dragged, where it went down, the travel not yet a row.
    finger: (bool, bool, f32, f32),
    axis_held: [bool; 2],
}

static SCREEN: Mutex<Option<Screen>> = Mutex::new(None);
static ACTIVE: AtomicBool = AtomicBool::new(false);

fn screen() -> MutexGuard<'static, Option<Screen>> {
    SCREEN.lock().unwrap_or_else(PoisonError::into_inner)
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

    fn keep_visible(&mut self, nrows: usize) {
        self.sel = self.sel.min(nrows.saturating_sub(1));
        let vis = if self.vis > 0 { self.vis } else { 4 };
        self.top = self.top.min(self.sel);
        if self.sel >= self.top + vis {
            self.top = self.sel + 1 - vis;
        }
        self.top = self.top.min(nrows.saturating_sub(vis));
    }

    fn finish(&mut self, r: i32) {
        self.result = Some(r);
    }

    /// Enter / Cross on the selected row, or in the confirm box.
    fn activate(&mut self) {
        let rows = self.rows();
        if self.confirm != 0 {
            let (what, yes) = (self.confirm, self.yes);
            self.confirm = 0;
            let Some(&i) = rows.get(self.sel).filter(|_| yes) else {
                return;
            };
            if what == 1 {
                self.finish(i);
            } else if let Ok(iu) = usize::try_from(i) {
                let ok = self.del.is_some_and(|d| d(&self.e[iu].dir));
                if ok {
                    self.gone[iu] = true;
                }
                self.msg = Some((
                    if ok {
                        "Save deleted"
                    } else {
                        "Could not delete that save"
                    },
                    Instant::now(),
                ));
                let n = self.rows().len();
                self.keep_visible(n);
            }
            return;
        }
        let Some(&i) = rows.get(self.sel) else { return };
        if self.is_save == MODE_DELETE {
            if i >= 0 && self.del.is_some() {
                (self.confirm, self.yes) = (2, false);
            }
        } else if i == PICK_NEW || self.is_save == 0 {
            self.finish(i);
        } else {
            (self.confirm, self.yes) = (1, false); // overwrite: ask, No first
        }
    }

    fn delete(&mut self) {
        let rows = self.rows();
        if self.confirm == 0 && self.del.is_some() && rows.get(self.sel).is_some_and(|&i| i >= 0) {
            (self.confirm, self.yes) = (2, false);
        }
    }

    fn back(&mut self) {
        if self.confirm != 0 {
            self.confirm = 0;
        } else {
            self.finish(PICK_CANCEL);
        }
    }

    fn move_by(&mut self, dir: i32) {
        if self.confirm != 0 {
            self.yes = !self.yes;
            return;
        }
        let n = self.rows().len();
        if n == 0 {
            return;
        }
        let n_i = i32::try_from(n).unwrap_or(1);
        self.sel = usize::try_from((i32::try_from(self.sel).unwrap_or(0) + dir).rem_euclid(n_i))
            .unwrap_or(0);
        self.keep_visible(n);
    }

    /// The row (or, with the confirm box up, the button) at (x, y) in target pixels.
    fn hit(&self, x: f32, y: f32) -> (Option<usize>, Option<usize>) {
        if self.confirm != 0 {
            let b = (0..2).find(|&b| {
                x >= self.buttons[b].0 && x < self.buttons[b].1 && y >= self.by.0 && y < self.by.1
            });
            return (None, b);
        }
        if x < self.hx.0 || x >= self.hx.1 {
            return (None, None);
        }
        (
            self.hrows.iter().find(|r| y >= r.0 && y < r.1).map(|r| r.2),
            None,
        )
    }

    fn row_px(&self) -> f32 {
        self.hrows.first().map_or(64.0, |r| r.1 - r.0).max(4.0)
    }
}

/// What the player did on the screen (the C decodes SDL events into these; positions are in
/// target pixels).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Input {
    Up,
    Down,
    /// Left or right: Yes / No in the confirm box.
    Toggle,
    Activate,
    Back,
    Delete,
    /// The left stick past the threshold (`y`: the vertical axis).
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
    FingerDown(f32, f32),
    /// A finger moving: where it is and how far it moved, vertically.
    FingerMotion {
        y: f32,
        dy: f32,
    },
    FingerUp(f32, f32),
}

/// One input to the screen (none up: ignored).
pub fn input(i: Input) {
    let mut g = screen();
    let Some(s) = g.as_mut() else { return };
    match i {
        Input::Up => s.move_by(-1),
        Input::Down => s.move_by(1),
        Input::Toggle => {
            if s.confirm != 0 {
                s.yes = !s.yes;
            }
        }
        Input::Activate => s.activate(),
        Input::Back => s.back(),
        Input::Delete => s.delete(),
        Input::Stick { y, value } => {
            let a = usize::from(y);
            let dir = if value > 20000 {
                1
            } else if value < -20000 {
                -1
            } else {
                0
            };
            if value.abs() < 12000 {
                s.axis_held[a] = false;
            }
            if dir != 0 && !s.axis_held[a] {
                s.axis_held[a] = true;
                if y {
                    s.move_by(dir);
                } else if s.confirm != 0 {
                    s.yes = !s.yes;
                }
            }
        }
        Input::Wheel(dy) => {
            if dy != 0 {
                s.move_by(if dy > 0 { -1 } else { 1 });
            }
        }
        Input::MouseMove(x, y) => match s.hit(x, y) {
            (_, Some(b)) if s.confirm != 0 => s.yes = b == 0,
            (Some(r), _) if s.confirm == 0 => s.sel = r,
            _ => {}
        },
        Input::MouseDown { x, y, right } => match s.hit(x, y) {
            (_, Some(b)) if s.confirm != 0 => {
                s.yes = b == 0;
                s.activate();
            }
            (Some(r), _) if s.confirm == 0 => {
                s.sel = r;
                if right { s.delete() } else { s.activate() }
            }
            _ => {}
        },
        Input::FingerDown(x, y) => {
            s.finger = (true, false, y, 0.0);
            if let (Some(r), _) = s.hit(x, y)
                && s.confirm == 0
            {
                s.sel = r;
            }
        }
        // Dragging scrolls a row per row height moved (the list follows the finger); a drag
        // stops at the ends instead of wrapping as the keys do.
        Input::FingerMotion { y, dy } => {
            if !s.finger.0 || s.confirm != 0 {
                return;
            }
            let rh = s.row_px();
            s.finger.3 += dy;
            if (y - s.finger.2).abs() > rh * 0.4 {
                s.finger.1 = true;
            }
            let n = s.rows().len();
            while s.finger.3 <= -rh {
                s.finger.3 += rh;
                if s.sel + 1 < n {
                    s.move_by(1);
                }
            }
            while s.finger.3 >= rh {
                s.finger.3 -= rh;
                if s.sel > 0 {
                    s.move_by(-1);
                }
            }
        }
        // A touch that didn't drag opens the row on lift.
        Input::FingerUp(x, y) => {
            let tap = s.finger.0 && !s.finger.1;
            s.finger.0 = false;
            if tap {
                match s.hit(x, y) {
                    (_, Some(b)) if s.confirm != 0 => {
                        s.yes = b == 0;
                        s.activate();
                    }
                    (Some(r), _) if s.confirm == 0 => {
                        s.sel = r;
                        s.activate();
                    }
                    _ => {}
                }
            }
        }
    }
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
        vis: 4,
        ..Screen::default()
    };
    let rows = s.rows();
    s.sel = rows.iter().position(|&r| r == initial).unwrap_or(0);
    s.keep_visible(rows.len());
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
    *screen() = None;
}

/// The screen is up.
#[must_use]
pub fn active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

/// The screen, over the game, for a `sw` x `sh` target.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "pixel layout"
)]
pub fn draw(d: &mut Draw<'_>, sw: i32, sh: i32, now: Instant) {
    let mut g = screen();
    let Some(s) = g.as_mut() else { return };
    let (swf, shf) = (sw as f32, sh as f32);
    let (px, lh) = (d.px(), d.line_h());
    let (cyan, white, grey) = (
        rgba(90, 205, 255, 255),
        rgba(240, 244, 250, 255),
        rgba(150, 160, 178, 255),
    );
    let rows = s.rows();
    let nrows = rows.len();
    d.rect(0.0, 0.0, swf, shf, rgba(0, 4, 14, 170));
    let pad = px * 1.1;
    let pw = (px * 36.0).min(swf * 0.94);
    let (title_h, foot_h, row_h) = (lh * 2.4, lh * 2.2, lh * 2.9);
    // As many rows as fit in 82% of the screen, at most five.
    let vis = (((shf * 0.82 - pad * 2.0 - title_h - foot_h) / row_h) as i32).clamp(1, 5) as usize;
    s.vis = vis;
    s.keep_visible(nrows);
    let shown = if nrows < vis { nrows.max(1) } else { vis };
    let ph = pad + title_h + shown as f32 * row_h + foot_h + pad * 0.5;
    let (x0, y0) = ((swf - pw) * 0.5, (shf - ph) * 0.5);
    let x1 = x0 + pw;
    d.rect(x0, y0, x1, y0 + ph, rgba(8, 16, 34, 238));
    d.rect(x0, y0, x1, y0 + px * 0.16, cyan);
    d.rect(
        x0,
        y0 + ph - px * 0.08,
        x1,
        y0 + ph,
        rgba(90, 205, 255, 120),
    );
    let title = match s.is_save {
        MODE_DELETE => "DELETE SAVE DATA",
        0 => "LOAD GAME",
        _ => "SAVE GAME",
    };
    d.text(x0 + pad, y0 + pad * 0.7, title, cyan);
    let cnt = nrows - usize::from(s.allow_new);
    let b = format!("{cnt} save{}", if cnt == 1 { "" } else { "s" });
    d.text(x1 - pad - d.text_w(&b), y0 + pad * 0.7, &b, grey);
    let ly = y0 + pad * 0.7 + lh * 1.35;
    d.rect(
        x0 + pad,
        ly,
        x1 - pad,
        ly + px * 0.06,
        rgba(90, 205, 255, 70),
    );

    let mut y = y0 + pad + title_h;
    let ih = row_h - px * 0.7;
    let iw = ih * ICON_W as f32 / ICON_H as f32;
    s.hx = (x0.trunc(), x1.trunc());
    s.hrows.clear();
    if nrows == 0 {
        d.text(x0 + pad, y + (row_h - lh) * 0.5, "No save data", grey);
    }
    let cols = host_sheet::W / ICON_W;
    for (r, &i) in rows.iter().enumerate().skip(s.top).take(vis) {
        let sel = r == s.sel;
        if s.hrows.len() < 16 {
            s.hrows.push((y.trunc(), (y + row_h).trunc(), r));
        }
        if sel {
            d.rect(
                x0 + pad * 0.5,
                y + px * 0.1,
                x1 - pad * 0.5,
                y + row_h - px * 0.1,
                rgba(30, 120, 200, 200),
            );
            d.rect(
                x0 + pad * 0.5,
                y + px * 0.1,
                x0 + pad * 0.5 + px * 0.22,
                y + row_h - px * 0.1,
                cyan,
            );
        }
        let (ix, iy) = (x0 + pad * 1.1, y + (row_h - ih) * 0.5);
        let tx = ix + iw + pad * 0.8;
        let tw = x1 - pad - tx;
        if i == PICK_NEW {
            d.rect(ix, iy, ix + iw, iy + ih, rgba(20, 40, 70, 255));
            d.rect(
                ix + iw * 0.5 - px * 0.12,
                iy + ih * 0.25,
                ix + iw * 0.5 + px * 0.12,
                iy + ih * 0.75,
                cyan,
            );
            d.rect(
                ix + iw * 0.5 - ih * 0.25,
                iy + ih * 0.5 - px * 0.12,
                ix + iw * 0.5 + ih * 0.25,
                iy + ih * 0.5 + px * 0.12,
                cyan,
            );
            d.text(tx, y + (row_h - lh) * 0.5, "New Save Data", white);
        } else {
            let iu = usize::try_from(i).unwrap_or(0);
            if let Some(slot) = s.icon[iu] {
                let ax = ((slot % cols) * ICON_W) as f32;
                let ay = d.font.atlas_h as f32 + ((slot / cols) * ICON_H) as f32;
                let uv = [
                    (ax + 0.5) / d.aw,
                    (ay + 0.5) / d.ah,
                    (ax + ICON_W as f32 - 0.5) / d.aw,
                    (ay + ICON_H as f32 - 0.5) / d.ah,
                ];
                d.quad(ix, iy, ix + iw, iy + ih, uv, rgba(255, 255, 255, 255));
            } else {
                d.rect(ix, iy, ix + iw, iy + ih, rgba(20, 40, 70, 255));
            }
            let e = &s.e[iu];
            let ty = y + (row_h - lh * 2.1) * 0.5;
            let dw = d.text_w(&e.when);
            let line1 = d.fit(
                if e.subtitle.is_empty() {
                    &e.dir
                } else {
                    &e.subtitle
                },
                tw - dw - pad,
            );
            d.text(tx, ty, &line1, white);
            d.text(x1 - pad - dw, ty, &e.when, if sel { white } else { grey });
            let line2 = d.fit(
                if e.detail.is_empty() {
                    &e.title
                } else {
                    &e.detail
                },
                tw,
            );
            d.text(
                tx,
                ty + lh * 1.1,
                &line2,
                if sel { rgba(200, 235, 255, 255) } else { cyan },
            );
        }
        y += row_h;
    }
    if s.top > 0 {
        d.text(
            x1 - pad * 0.9 - d.text_w("^"),
            y0 + pad + title_h - lh * 0.6,
            "^",
            cyan,
        );
    }
    if s.top + vis < nrows {
        d.text(x1 - pad * 0.9 - d.text_w("v"), y - lh * 0.9, "v", cyan);
    }
    let foot = if s.is_save == MODE_DELETE {
        "Enter / Cross  delete      Esc / Circle  back"
    } else if s.del.is_some() {
        "Enter / Cross  select      Del / Triangle  delete      Esc / Circle  back"
    } else {
        "Enter / Cross  select      Esc / Circle  back"
    };
    d.text(
        x0 + (pw - d.text_w(foot)) * 0.5,
        y0 + ph - foot_h * 0.5 - lh * 0.5 - pad * 0.2,
        foot,
        grey,
    );
    if let Some((m, at)) = s.msg
        && now.saturating_duration_since(at) < Duration::from_millis(2500)
    {
        let (mw, my) = (d.text_w(m) + pad * 2.0, y0 - lh * 2.0);
        d.rect(
            (swf - mw) * 0.5,
            my,
            (swf + mw) * 0.5,
            my + lh * 1.5,
            rgba(8, 16, 34, 238),
        );
        d.text((swf - mw) * 0.5 + pad, my + lh * 0.25, m, cyan);
    }
    if s.confirm != 0
        && let Some(iu) = rows.get(s.sel).and_then(|&i| usize::try_from(i).ok())
    {
        let e = &s.e[iu];
        let q = if s.confirm == 1 {
            "Overwrite this save?"
        } else {
            "Delete this save?"
        };
        let b = d.fit(
            if e.subtitle.is_empty() {
                &e.dir
            } else {
                &e.subtitle
            },
            pw * 0.6,
        );
        let cw = (d.text_w(q).max(d.text_w(&b)) + pad * 3.0).max(px * 16.0);
        let chh = lh * 5.6;
        let (cx0, cy0) = ((swf - cw) * 0.5, (shf - chh) * 0.5);
        d.rect(x0, y0, x1, y0 + ph, rgba(0, 0, 0, 120));
        d.rect(cx0, cy0, cx0 + cw, cy0 + chh, rgba(10, 22, 44, 250));
        d.rect(
            cx0,
            cy0,
            cx0 + cw,
            cy0 + px * 0.14,
            if s.confirm == 2 {
                rgba(240, 90, 70, 255)
            } else {
                cyan
            },
        );
        d.text(cx0 + (cw - d.text_w(q)) * 0.5, cy0 + lh * 0.7, q, white);
        d.text(cx0 + (cw - d.text_w(&b)) * 0.5, cy0 + lh * 1.8, &b, cyan);
        let (bw, gap, by) = (px * 5.5, px * 1.2, cy0 + lh * 3.4);
        s.by = (by.trunc(), (by + lh * 1.4).trunc());
        for (k, lab) in ["Yes", "No"].into_iter().enumerate() {
            let bx = swf * 0.5 + if k == 0 { -(bw + gap * 0.5) } else { gap * 0.5 };
            let on = (k == 0) == s.yes;
            d.rect(
                bx,
                by,
                bx + bw,
                by + lh * 1.4,
                if on {
                    rgba(30, 120, 200, 230)
                } else {
                    rgba(30, 40, 60, 230)
                },
            );
            d.text(
                bx + (bw - d.text_w(lab)) * 0.5,
                by + lh * 0.2,
                lab,
                if on { white } else { grey },
            );
            s.buttons[k] = (bx.trunc(), (bx + bw).trunc());
        }
    }
}

/// `int ph_sv_active(void)`: [`active`].
#[unsafe(no_mangle)]
pub extern "C" fn ph_sv_active() -> c_int {
    c_int::from(active())
}

/// `void ph_sv_input(int kind, float x, float y, int v)`: [`input`]. Kinds: 0 up, 1 down,
/// 2 toggle, 3 activate, 4 back, 5 delete, 6 stick (`v` its value, `x` 1 for the vertical
/// axis), 7 wheel (`v`), 8 mouse move, 9 mouse down (`v` 1 right button), 10 finger down,
/// 11 finger motion (`x` the vertical travel), 12 finger up. Positions in target pixels.
#[unsafe(no_mangle)]
pub extern "C" fn ph_sv_input(kind: c_int, x: f32, y: f32, v: c_int) {
    let i = match kind {
        0 => Input::Up,
        1 => Input::Down,
        2 => Input::Toggle,
        3 => Input::Activate,
        4 => Input::Back,
        5 => Input::Delete,
        6 => Input::Stick {
            y: x != 0.0,
            value: v,
        },
        7 => Input::Wheel(v),
        8 => Input::MouseMove(x, y),
        9 => Input::MouseDown {
            x,
            y,
            right: v != 0,
        },
        10 => Input::FingerDown(x, y),
        11 => Input::FingerMotion { y, dy: x },
        12 => Input::FingerUp(x, y),
        _ => return,
    };
    input(i);
}

/// `void ph_draw_saves(ui_out* o, int sw, int sh)`: [`draw`].
///
/// # Safety
/// As `host_draw::with_out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ph_draw_saves(o: *mut COut, sw: c_int, sh: c_int) {
    // SAFETY: as the caller promises.
    unsafe { with_out(o, |d| draw(d, sw, sh, Instant::now())) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_draw::Vtx;
    use crate::host_font::{Font, Glyph};
    use std::sync::atomic::AtomicI32;

    static DELETED: AtomicI32 = AtomicI32::new(0);
    fn del(dir: &str) -> bool {
        DELETED.fetch_add(1, Ordering::SeqCst);
        dir == "SAVE1"
    }

    fn entry(dir: &str, mtime: i64) -> Entry {
        Entry {
            dir: dir.into(),
            mtime,
            ..Entry::default()
        }
    }

    #[test]
    fn pick_overwrite_delete_and_draw() {
        let es = vec![entry("SAVE0", 10), entry("SAVE1", 30), entry("SAVE2", 20)];
        begin(1, es, true, 2, Some(del));
        assert!(active());
        let rows = screen().as_ref().unwrap().rows();
        assert_eq!(
            rows,
            vec![PICK_NEW, 1, 2, 0],
            "new first, then latest first"
        );
        assert_eq!(screen().as_ref().unwrap().sel, 2, "starts on entry 2");
        input(Input::Delete);
        input(Input::Activate);
        assert_eq!(DELETED.load(Ordering::SeqCst), 0, "No is the default");
        input(Input::Up);
        input(Input::Delete);
        input(Input::Toggle);
        input(Input::Activate);
        assert_eq!(DELETED.load(Ordering::SeqCst), 1);
        assert_eq!(
            screen().as_ref().unwrap().rows(),
            vec![PICK_NEW, 2, 0],
            "SAVE1 gone"
        );
        let f = Font {
            px: 18,
            line_h: 20,
            ascent: 15,
            atlas_w: 1024,
            atlas_h: 64,
            pixels: std::ptr::null_mut(),
            g: [Glyph {
                x: 8,
                y: 0,
                w: 10,
                h: 20,
                xoff: 0,
                adv: 9,
            }; 96],
            gen_: 1,
        };
        let mut v = vec![Vtx::default(); 20_000];
        let mut d = Draw {
            v: &mut v,
            n: 0,
            font: &f,
            aw: 1024.0,
            ah: 2000.0,
        };
        draw(&mut d, 1280, 720, Instant::now());
        assert!(d.n > 100);
        let (x, y) = {
            let g = screen();
            let s = g.as_ref().unwrap();
            ((s.hx.0 + s.hx.1) * 0.5, (s.hrows[1].0 + s.hrows[1].1) * 0.5)
        };
        input(Input::MouseDown { x, y, right: false });
        assert_eq!(screen().as_ref().unwrap().confirm, 1, "overwrite asks");
        input(Input::Back);
        input(Input::Up);
        input(Input::Activate);
        assert_eq!(result(), Some(PICK_NEW));
        end();
        assert!(!active() && result().is_none());
    }
}
