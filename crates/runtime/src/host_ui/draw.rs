//! The Settings menu's picture, laid out as the game's own Options screen is: the pages in a list
//! on the left, a line, the page's rows beside it, what the row does under them, and the menu's
//! name with the way back at the foot. On a screen too narrow for that (a phone held upright, a
//! small window) the pages are a block of names at the top.
//!
//! Everything is measured in units of 1/1080 of the screen's shorter side, times the player's
//! text size, times more on a touch screen, so the letters keep their size and the page has more
//! or fewer rows. Rows that don't fit scroll.

use std::f32::consts::TAU;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, PoisonError};

use super::items::{self, Page, Sub};
use super::menu::{self, Kind, Row, View};
use super::text::{Face, Faces, Style, faces};
use super::words::{fill, tr, tr_text};
use crate::host_draw::{Draw, rgba};
use crate::pad::{self, Names};

/// The setting for the menu's text size, in percent.
pub const TEXT_SIZE: &str = "APH_MENU_TEXT";

/// The night sky behind it all.
const NIGHT: u32 = rgba(7, 6, 22, 255);
/// The band behind the row picked, and the box behind the rows.
const BAND: u32 = rgba(0, 0, 0, 255);
/// The row picked, the menu's name and what the row does.
const CYAN: u32 = rgba(94, 243, 255, 255);
const WHITE: u32 = rgba(236, 240, 246, 255);
const GREY: u32 = rgba(158, 166, 180, 255);
/// The pages not picked.
const DUSK: u32 = rgba(144, 148, 168, 255);
const AMBER: u32 = rgba(255, 196, 84, 255);

const fn alpha(c: u32, a: f32) -> u32 {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "0 to 255"
    )]
    let a = (a.clamp(0.0, 1.0) * ((c >> 24) as f32)) as u32;
    (c & 0x00FF_FFFF) | (a << 24)
}

/// What a point on the screen does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Target {
    Page(Page),
    Row(usize),
    /// Steps the row back.
    Prev(usize),
    /// The row's bar, from here to there.
    Bar(usize, f32, f32),
    Apply,
    /// The next page, or the one before.
    Turn(bool),
    /// The help's first line, for the rest of it.
    Help,
    ResetRow,
    ResetPage,
    Back,
    Close,
}

/// A box in pixels: left, top, right, bottom.
pub type Area = [f32; 4];

/// Where the last picture put things, the first to hold a point first.
static AREAS: Mutex<Vec<(Area, Target)>> = Mutex::new(Vec::new());

/// What is at a point, in pixels.
#[must_use]
pub fn at(x: f32, y: f32) -> Option<Target> {
    areas()
        .into_iter()
        .find(|([x0, y0, x1, y1], _)| x >= *x0 && x < *x1 && y >= *y0 && y < *y1)
        .map(|(_, t)| t)
}

#[must_use]
pub fn areas() -> Vec<(Area, Target)> {
    AREAS.lock().unwrap_or_else(PoisonError::into_inner).clone()
}

/// On a small screen: the whole help shows, for this page and row.
static WHOLE_HELP: Mutex<Option<(Page, usize)>> = Mutex::new(None);

/// Shows the whole help, or its first line again.
pub fn turn_help() {
    let seen = SCROLL.lock().unwrap_or_else(PoisonError::into_inner).seen;
    let mut w = WHOLE_HELP.lock().unwrap_or_else(PoisonError::into_inner);
    let here = seen.map(|s| (s.0, s.2));
    *w = if *w == here { None } else { here };
}

/// How far the rows are scrolled, in pixels.
struct Scroll {
    y: f32,
    max: f32,
    /// The page and row last brought into view.
    seen: Option<(Page, Option<Sub>, usize)>,
}
static SCROLL: Mutex<Scroll> = Mutex::new(Scroll {
    y: 0.0,
    max: 0.0,
    seen: None,
});

/// Scrolls the rows by `dy` pixels.
pub fn scroll(dy: f32) {
    let mut s = SCROLL.lock().unwrap_or_else(PoisonError::into_inner);
    s.y = (s.y + dy).clamp(0.0, s.max);
}

/// The mouse wheel, `n` steps up.
#[allow(clippy::cast_precision_loss, reason = "a few steps")]
pub fn wheel(n: i32) {
    scroll(-96.0 * unit_now() * n as f32);
}

/// The pixels in a unit, as last drawn.
#[must_use]
pub fn unit_now() -> f32 {
    f32::from_bits(UNIT.load(Ordering::Relaxed))
}
static UNIT: AtomicU32 = AtomicU32::new(0x3F80_0000);

/// The player's text size.
fn text_size() -> f32 {
    let v: f32 = items::value(&super::Own, TEXT_SIZE)
        .parse()
        .unwrap_or(100.0);
    (v / 100.0).clamp(1.0, 2.0)
}

/// The pixels in a unit, on a `sw` x `sh` screen.
fn unit((sw, sh): (f32, f32), touch: bool) -> f32 {
    /// A finger's screen is held closer but is far smaller: 16 points for a row's letters.
    const TOUCH: f32 = 1.45;
    /// The least a page needs, either way.
    const LEAST: f32 = 480.0;
    let k = if touch { TOUCH } else { 1.0 };
    (sw.min(sh) / 1080.0 * k * text_size())
        .min(sw.min(sh) / LEAST)
        .max(0.3)
}

/// The pixels 1080 units take: what [`super::text::install`] makes the letters for.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a screen's size"
)]
#[must_use]
pub fn letter_size(screen: (f32, f32), touch: bool) -> u32 {
    (unit(screen, touch) * 1080.0).round() as u32
}

/// Draws in units.
struct Pen<'a, 'd> {
    d: &'a mut Draw<'d>,
    f: &'a Faces,
    u: f32,
    areas: Vec<(Area, Target)>,
}

impl Pen<'_, '_> {
    const fn face(&self, s: Style) -> &Face {
        self.f.get(s)
    }
    fn width(&self, s: Style, t: &str) -> f32 {
        self.face(s).width(t) / self.u
    }
    fn text(&mut self, s: Style, x: f32, base: f32, t: &str, c: u32) {
        self.d
            .line_of(self.f.get(s), x * self.u, base * self.u, t, c);
    }
    fn text_to(&mut self, s: Style, x: f32, base: f32, t: &str, c: u32) {
        self.d
            .line_to(self.f.get(s), x * self.u, base * self.u, t, c);
    }
    fn text_mid(&mut self, s: Style, x: f32, base: f32, t: &str, c: u32) {
        self.d
            .line_mid(self.f.get(s), x * self.u, base * self.u, t, c);
    }
    fn wrap(&self, s: Style, t: &str, w: f32) -> Vec<String> {
        self.face(s).wrap(t, w * self.u)
    }
    fn round(&mut self, b: Area, r: f32, c: u32) {
        self.d.round_box(b.map(|v| v * self.u), r * self.u, c);
    }
    fn disc(&mut self, x: f32, y: f32, r: f32, c: u32) {
        self.d.disc(x * self.u, y * self.u, r * self.u, c);
    }
    /// A line through `p`, its ends round.
    fn stroke(&mut self, p: &[(f32, f32)], w: f32, c: u32) {
        let u = self.u;
        let q: Vec<(f32, f32)> = p.iter().map(|&(x, y)| (x * u, y * u)).collect();
        self.d.line(&q, w * u, c, 0.0, 0);
    }
    /// A box from one colour on the left to another on the right.
    fn fade(&mut self, [x0, y0, x1, y1]: Area, a: u32, b: u32) {
        let u = self.u;
        let v = |x: f32, y: f32, c: u32| (x * u, y * u, c);
        self.d.tri([v(x0, y0, a), v(x1, y0, b), v(x1, y1, b)]);
        self.d.tri([v(x0, y0, a), v(x1, y1, b), v(x0, y1, a)]);
    }
    fn area(&mut self, b: Area, t: Target) {
        self.areas.push((b.map(|v| v * self.u), t));
    }
    /// The game's arrow beside a choice, its tip at `x`.
    fn arrow(&mut self, x: f32, y: f32, right: bool, c: u32) {
        let (u, d) = (self.u, if right { -16.0 } else { 16.0 });
        let q = [(x + d, y - 12.0), (x, y), (x + d, y + 12.0)].map(|(x, y)| (x * u, y * u));
        self.d.shape(&q, c);
    }
    /// "<" or ">" with its tip at `x`.
    fn chevron(&mut self, x: f32, y: f32, right: bool, c: u32) {
        let d = if right { -10.0 } else { 10.0 };
        self.stroke(&[(x + d, y - 11.0), (x, y), (x + d, y + 11.0)], 4.5, c);
    }
}

/// Where things go, in units.
#[derive(Clone, Debug)]
struct Plan {
    w: f32,
    h: f32,
    /// The names are a block at the top.
    narrow: bool,
    /// A small screen with big letters: the page's name turns the pages, the help is a line and
    /// the button a slim bar, so there is room for rows.
    tight: bool,
    /// The pages' right side, the line past them, their middle and how far apart they are.
    names: (f32, f32, f32, f32),
    /// Where the menu's name starts, and the right end of the foot.
    foot: (f32, f32),
    /// The rows' left and right.
    x0: f32,
    x1: f32,
    title: f32,
    list: (f32, f32),
    /// The top of the help, its width and its lines.
    help: (f32, f32),
    /// The button's note is under it: there is no room beside it.
    note_under: bool,
    /// The middle of the button's line and of the hints'.
    button: f32,
    hints: f32,
    row_h: f32,
    touch: bool,
    /// What a row does goes across the screen, under everything.
    across: bool,
}

impl Plan {
    /// The top of what is under the help.
    fn button_top(&self, v: &View) -> f32 {
        let half = if self.tight { 24.0 } else { 33.0 };
        if v.waiting > 0 {
            self.button - half - 4.0
        } else {
            self.button + half
        }
    }
}

/// A row that can't be changed now.
const DIM: f32 = 0.75;
const HELP_LINE: f32 = 37.0;
const NOTE_LINE: f32 = 33.0;
const APPLY: &str = "Apply and restart";

fn plan(p: &Pen<'_, '_>, (sw, sh): (f32, f32), v: &View, touch: bool) -> Plan {
    let (w, h) = (sw / p.u, sh / p.u);
    // Clear of a phone's cutout and corners, and in the middle of a very wide screen.
    let inset = crate::screen::safe_inset();
    let side = (inset.0 * w).max(0.0);
    let ox = ((w - 1920.0) * 0.5).max(side);
    let s = (h / 1080.0).clamp(0.85, 1.0);
    let widest = Page::ALL
        .iter()
        .map(|q| p.width(Style::Page, &capitals(tr(q.name()))))
        .fold(0.0, f32::max);
    let edge = side.max(48.0);
    // Where the game has them on a 16:9 screen, and closer to the side when there is less room.
    let right = (ox + 708.0).min(w * 0.369).max(edge + widest + 8.0);
    let most = if touch { 800.0 } else { 748.0 };
    let gap = if w < 1800.0 { 26.0 } else { 52.0 };
    let line = right + gap;
    let mut x0 = line + gap + 7.0;
    let mut x1 = (x0 + most).min(w - edge - 24.0);
    let narrow = x1 - x0 < 430.0;
    if narrow {
        let half = ((w - 2.0 * edge) * 0.5).min(420.0);
        (x0, x1) = (w * 0.5 - half + 16.0, w * 0.5 + half - 16.0);
    }
    let tight = if narrow { h < 1300.0 } else { h < 620.0 };
    // A finger needs the same room however big the letters are.
    let row_h = if touch {
        (84.0 / text_size()).max(64.0)
    } else {
        48.0
    };
    let compact = narrow || h < 860.0;
    let top = (inset.1 * h).max(0.0)
        + if narrow && !tight {
            block(p, w - 2.0 * edge, touch).2 + 24.0
        } else {
            0.0
        };
    let title = if narrow {
        top + 76.0
    } else {
        155.0f32.mul_add(-s, h)
    };
    // Under everything, across the screen, where the game says what a row does.
    let across = !narrow && !touch && h >= 860.0;
    let help_w = if across {
        (w - 2.0 * edge).min(1240.0)
    } else {
        (x1 - x0 + 90.0).min(w - x0 - edge)
    };
    let lines = v
        .rows
        .iter()
        .map(|r| p.wrap(Style::Help, &r.help, help_w).len())
        .max()
        .unwrap_or(0)
        .clamp(if compact { 1 } else { 2 }, if across { 2 } else { 4 });
    let whole = *WHOLE_HELP.lock().unwrap_or_else(PoisonError::into_inner) == Some((v.page, v.sel));
    let lines = if tight && !whole { 1 } else { lines };
    // From the bottom up: the hints, the button's line, the help, the rows.
    let hints = if touch && !narrow {
        h + 10.0
    } else {
        h - if narrow { 32.0 } else { 118.0 * s }
    };
    let with_button = !compact || v.waiting > 0;
    let above = if touch && !narrow {
        h - 8.0
    } else {
        hints - if narrow { 24.0 } else { 38.0 }
    };
    // The note goes beside the button, or under it on a narrow page.
    let beside = help_w - p.width(Style::Row, tr(APPLY)) - 84.0;
    let note_under = beside < 260.0 && !tight;
    #[allow(clippy::cast_precision_loss, reason = "a few lines")]
    let note_h = if note_under && v.waiting > 0 {
        p.wrap(Style::Help, &v.note, help_w).len() as f32 * NOTE_LINE + 6.0
    } else {
        0.0
    };
    // Half the button's height.
    let half = if tight { 24.0 } else { 33.0 };
    let button = above
        - note_h
        - if tight {
            26.0
        } else if compact {
            38.0
        } else {
            50.0
        };
    // Across from the menu's name, clear of the pages above it.
    let button = if across && !tight {
        190.0f32.mul_add(-s, h)
    } else {
        button
    };
    #[allow(clippy::cast_precision_loss, reason = "a few lines")]
    let help_h = lines as f32 * HELP_LINE;
    let help_y = if with_button { button - half } else { above }
        - if tight || across { 6.0 } else { 20.0 }
        - help_h;
    let list_y0 = if narrow {
        title + 24.0
    } else if touch {
        top + 96.0
    } else {
        150.0f32.mul_add(s, top)
    };
    let bare = matches!(v.sub, Some(Sub::Trophies | Sub::Sync));
    let list_y1 = if bare {
        above - 20.0
    } else if tight {
        help_y - 6.0
    } else {
        help_y - if compact { 14.0 } else { 24.0 }
    };
    Plan {
        w,
        h,
        narrow,
        tight,
        names: (
            right,
            line,
            if across {
                h * 0.442
            } else {
                (top + title - 40.0) * 0.5
            },
            ((title - top - if across { 190.0 } else { 80.0 }) / 9.0).min(if touch {
                62.0
            } else {
                53.0
            }),
        ),
        foot: (
            if touch {
                edge + 8.0
            } else {
                (ox + 245.0).min(w * 0.128).max(edge + 82.0)
            },
            (ox + 1765.0).min(w - edge),
        ),
        x0,
        x1,
        title,
        list: (list_y0, list_y1),
        help: (help_y, help_w),
        note_under,
        button,
        hints,
        row_h,
        touch,
        across,
    }
}

/// The block of names on a narrow screen: how many across, a cell's height and the whole one's.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "a handful of names"
)]
fn block(p: &Pen<'_, '_>, w: f32, touch: bool) -> (usize, f32, f32) {
    let widest = Page::ALL
        .iter()
        .map(|q| p.width(Style::Row, &capitals(tr(q.name()))))
        .fold(0.0, f32::max);
    let across = ((w / (widest + 24.0)) as usize).clamp(2, 5);
    let cell = if touch && across > 2 { 68.0 } else { 54.0 };
    let rows = Page::ALL.len().div_ceil(across);
    // The way out has the line above them on a touch screen.
    let above = if touch { 84.0 } else { 28.0 };
    (across, cell, cell.mul_add(rows as f32, above))
}

/// The menu over the game, on an `sw` x `sh` target.
pub fn menu(d: &mut Draw<'_>, screen: (f32, f32), touch: bool) {
    // Not in this atlas yet: the menu opened after the frame's letters were asked for.
    let Some(f) = faces().filter(|f| f.are_in(d.font)) else {
        return;
    };
    let v = menu::view(&super::Own);
    let asks = v.sub == Some(Sub::Ask);
    let below = menu::below(&super::Own);
    let u = unit(screen, touch);
    UNIT.store(u.to_bits(), Ordering::Relaxed);
    let mut p = Pen {
        d,
        f: &f,
        u,
        areas: Vec::with_capacity(64),
    };
    if !asks || below.is_some() {
        page(&mut p, screen, below.as_ref().unwrap_or(&v), touch);
    }
    if asks {
        // Nothing under it can be pressed.
        p.areas.clear();
        question(&mut p, screen, &v, touch);
    }
    let areas = p.areas;
    *AREAS.lock().unwrap_or_else(PoisonError::into_inner) = areas;
}

/// A question over what is there: its name, its text and its buttons.
fn question(p: &mut Pen<'_, '_>, screen: (f32, f32), v: &View, touch: bool) {
    let mut q = plan(p, screen, v, touch);
    p.fade([0.0, 0.0, q.w, q.h], alpha(BAND, 0.72), alpha(BAND, 0.72));
    let half = ((q.w - 80.0) * 0.5).min(470.0);
    (q.x0, q.x1) = (q.w * 0.5 - half + 40.0, q.w * 0.5 + half - 40.0);
    let text = p.wrap(Style::Help, &v.help, q.x1 - q.x0);
    let sizes: Vec<(f32, bool)> = v.rows.iter().map(|r| height(p, &q, r)).collect();
    #[allow(clippy::cast_precision_loss, reason = "a few lines")]
    let head = 96.0 + text.len() as f32 * HELP_LINE + 20.0;
    let tall = sizes.iter().map(|s| s.0).sum::<f32>() + head + 26.0;
    let top = ((q.h - tall) * 0.5).max(8.0);
    let edge = [q.x0 - 42.0, top - 2.0, q.x1 + 42.0, top + tall + 2.0];
    p.round(edge, 6.0, alpha(GREY, 0.55));
    let inside = [edge[0] + 2.0, top, edge[2] - 2.0, top + tall];
    p.round(inside, 5.0, NIGHT);
    p.text(Style::Title, q.x0, top + 66.0, &capitals(&v.title), CYAN);
    let mut y = top + 96.0;
    for l in &text {
        p.text(Style::Help, q.x0, y + 26.0, l, WHITE);
        y += HELP_LINE;
    }
    y = top + head;
    for (i, (r, &(h, two))) in v.rows.iter().zip(&sizes).enumerate() {
        row(p, &q, r, i, (y, h, two), (i == v.sel, 1.0));
        y += h;
    }
}

/// The page and what is around it.
fn page(p: &mut Pen<'_, '_>, screen: (f32, f32), v: &View, touch: bool) {
    let q = plan(p, screen, v, touch);
    backdrop(p, &q);
    if q.narrow {
        if !q.tight {
            names_block(p, &q, v);
        }
    } else {
        names_list(p, &q, v);
    }
    heading(p, &q, v);
    match v.sub {
        Some(Sub::Trophies) => older(p, &q, |d, x0, x1, y0, y1, pad| {
            crate::host_trophies::draw_page(d, x0, x1, y0, y1, pad);
        }),
        Some(Sub::Sync) => older(p, &q, |d, x0, x1, y0, y1, _| {
            crate::host_overlays::draw_sync_page(d, x0, x1, y0, y1);
        }),
        _ => {
            rows(p, &q, v);
            foot(p, &q, v);
        }
    }
    hints(p, &q, v);
}

/// A page the host UI draws in its own way, with the menu's letters.
fn older(p: &mut Pen<'_, '_>, q: &Plan, draw: impl FnOnce(&mut Draw<'_>, f32, f32, f32, f32, f32)) {
    let u = p.u;
    let font = p.f.get(Style::Help).as_font(p.d.font);
    let mut d = Draw {
        v: &mut *p.d.v,
        n: p.d.n,
        font: &font,
        aw: p.d.aw,
        ah: p.d.ah,
    };
    let pad = d.px() * 1.1;
    let x1 = (q.x1 + 90.0).min(q.w - 48.0);
    draw(
        &mut d,
        q.x0.mul_add(u, -pad),
        x1.mul_add(u, pad),
        q.list.0 * u,
        q.list.1 * u,
        pad,
    );
    p.d.n = d.n;
}

/// The sky the game's own menus have: dark blue, soft lights far off, and two thin curves.
#[allow(clippy::cast_precision_loss, reason = "a handful of points")]
fn backdrop(p: &mut Pen<'_, '_>, q: &Plan) {
    let (w, h, u) = (q.w, q.h, p.u);
    let sky = |c, a| alpha(c, a);
    p.fade([0.0, 0.0, w, h], sky(NIGHT, 1.0), sky(NIGHT, 1.0));
    if q.narrow {
        return;
    }
    // A light: strongest in its middle, gone at `r`.
    let mut glow = |x: f32, y: f32, r: f32, c: u32, a: f32| {
        let at = |i: u8| {
            let t = f32::from(i) / 48.0 * TAU;
            let (px, py) = (r.mul_add(t.cos(), x), r.mul_add(t.sin(), y));
            (px * u, py * u, alpha(c, 0.0))
        };
        for i in 0..48 {
            p.d.tri([(x * u, y * u, alpha(c, a)), at(i), at(i + 1)]);
        }
    };
    let (blue, violet, red) = (
        rgba(46, 58, 170, 255),
        rgba(92, 60, 168, 255),
        rgba(150, 52, 60, 255),
    );
    let at = |x: f32, y: f32| (x / 1920.0 * w, y / 1080.0 * h);
    for ((x, y), r, c, a) in [
        (at(60.0, 330.0), 620.0, blue, 0.50),
        (at(560.0, 470.0), 520.0, blue, 0.26),
        (at(980.0, 160.0), 600.0, violet, 0.34),
        (at(1880.0, 60.0), 520.0, red, 0.42),
        (at(500.0, 720.0), 230.0, red, 0.26),
        (at(1700.0, 900.0), 520.0, blue, 0.20),
        (at(250.0, 232.0), 112.0, WHITE, 0.26),
        (at(948.0, 200.0), 84.0, WHITE, 0.16),
        (at(1810.0, 390.0), 96.0, WHITE, 0.14),
        (at(68.0, 366.0), 90.0, violet, 0.50),
        (at(790.0, 960.0), 80.0, violet, 0.34),
    ] {
        glow(x, y, r, c, a);
    }
    // The planet behind the pages.
    let (_, _, mid, _) = q.names;
    let (cx, cy, r) = (at(548.0, 0.0).0, mid, 350.0 * (h / 1080.0).min(1.0));
    p.d.arc(
        (cx * u, cy * u, r * u),
        (0.0, TAU),
        34.0 * u,
        alpha(BAND, 0.30),
    );
    for (y, bend) in [(57.0f32, 39.0f32), (897.0, -38.0)] {
        let line: Vec<(f32, f32)> = (0..=40)
            .map(|i| {
                let t = i as f32 / 40.0;
                let k = 4.0 * t * (1.0 - t);
                (t * w, bend.mul_add(k, y) / 1080.0 * h)
            })
            .collect();
        p.stroke(&line, 4.0, alpha(GREY, 0.30));
    }
}

/// `s` as the game's menus write it.
fn capitals(s: &str) -> String {
    s.to_uppercase()
}

#[allow(clippy::cast_precision_loss, reason = "a handful of pages")]
fn names_list(p: &mut Pen<'_, '_>, q: &Plan, v: &View) {
    // A cutscene's card has no pages to turn to.
    if matches!(v.sub, Some(Sub::Paused(_))) {
        return;
    }
    let (right, line, mid, step) = q.names;
    let half = step * Page::ALL.len() as f32 * 0.5;
    for (i, page) in Page::ALL.into_iter().enumerate() {
        let y = step.mul_add(i as f32 + 0.5, mid - half);
        let c = if page == v.page { WHITE } else { DUSK };
        let name = capitals(tr(page.name()));
        p.text_to(Style::Page, right, y + 12.0, &name, c);
        let w = p.width(Style::Page, &name);
        p.area(
            [right - w - 24.0, y - step * 0.5, line, y + step * 0.5],
            Target::Page(page),
        );
    }
    let top = if q.across { 44.0 } else { 0.0 };
    p.fade(
        [line - 3.0, mid - half - top, line + 3.0, mid + half + top],
        alpha(GREY, 0.9),
        alpha(GREY, 0.9),
    );
    if !q.across {
        return;
    }
    // What turns the pages, at the list's ends.
    let keys = match hands() {
        None => ["Q", "E"],
        Some(Names::PlayStation) => ["L1", "R1"],
        Some(Names::Xbox) => ["LB", "RB"],
        Some(Names::Switch) => ["L", "R"],
    };
    for (k, y) in keys.into_iter().zip([mid - half - 26.0, mid + half + 26.0]) {
        let w = keycap_w(p, k);
        keycap(p, right - w, y, k);
    }
}

/// Whose names the hints have: none for the keyboard's keys.
pub(crate) fn hands() -> Option<Names> {
    #[cfg(test)]
    if let Some(h) = *HANDS.lock().unwrap_or_else(PoisonError::into_inner) {
        return Some(h);
    }
    (!crate::libs::input::pad::keyboard_prompts()).then(pad::names)
}
/// The controller a picture is for.
#[cfg(test)]
pub static HANDS: Mutex<Option<Names>> = Mutex::new(None);

fn keycap_w(p: &Pen<'_, '_>, k: &str) -> f32 {
    (p.width(Style::Small, &tr_text(k)) + 16.0).max(36.0)
}

/// A key's picture with its left at `x`; its width.
fn keycap(p: &mut Pen<'_, '_>, x: f32, y: f32, k: &str) -> f32 {
    let w = keycap_w(p, k);
    let b = [x, y - 19.0, x + w, y + 19.0];
    p.round(b, 4.0, WHITE);
    p.round([b[0] + 2.5, b[1] + 2.5, b[2] - 2.5, b[3] - 2.5], 2.0, NIGHT);
    p.text_mid(Style::Small, w.mul_add(0.5, x), y + 9.0, &tr_text(k), WHITE);
    w
}

#[allow(clippy::cast_precision_loss, reason = "a handful of names")]
fn names_block(p: &mut Pen<'_, '_>, q: &Plan, v: &View) {
    let (across, cell, tall) = block(p, q.x1 - q.x0 + 32.0, q.touch);
    let rows = Page::ALL.len().div_ceil(across);
    let bottom = q.title - 24.0 - 76.0;
    let top = cell.mul_add(-(rows as f32), bottom.max(tall));
    let w = (q.x1 - q.x0 + 32.0) / across as f32;
    for (i, page) in Page::ALL.into_iter().enumerate() {
        let x = w.mul_add((i % across) as f32, q.x0 - 16.0);
        let y = cell.mul_add((i / across) as f32, top);
        let b = [x, y, x + w, y + cell];
        let on = page == v.page;
        if on {
            p.round(
                [x + 4.0, y + 4.0, x + w - 4.0, y + cell - 4.0],
                4.0,
                alpha(BAND, 0.6),
            );
        }
        let c = if on { CYAN } else { GREY };
        p.text_mid(
            Style::Row,
            w.mul_add(0.5, x),
            cell.mul_add(0.5, y) + 11.0,
            &capitals(tr(page.name())),
            c,
        );
        p.area(b, Target::Page(page));
    }
}

fn heading(p: &mut Pen<'_, '_>, q: &Plan, v: &View) {
    let name = match v.sub {
        Some(s) => s.name(),
        None if q.narrow => v.page.name(),
        // The page is picked out in the list.
        None => "Settings",
    };
    let name = &capitals(tr(name));
    let mut x = if q.narrow { q.x0 } else { q.foot.0 };
    if v.sub.is_some() {
        p.chevron(x, q.title - 21.0, false, GREY);
        p.area(
            [x - 24.0, q.title - 66.0, x + 60.0, q.title + 14.0],
            Target::Back,
        );
        x += 34.0;
    }
    // Pages turned by their name: an arrow either side of it.
    let turns = q.narrow && q.tight && v.sub.is_none();
    if turns {
        p.chevron(x, q.title - 21.0, false, GREY);
        p.area(
            [0.0, q.title - 70.0, x + 24.0, q.title + 18.0],
            Target::Turn(false),
        );
        x += 28.0;
    }
    let close = q.touch && (!q.narrow || q.tight);
    let end = if q.narrow { q.x1 } else { q.foot.1 };
    let room =
        end - x - if close && q.narrow { 90.0 } else { 0.0 } - if turns { 30.0 } else { 0.0 };
    // A long name on a narrow page: the smaller letters.
    let st = if p.width(Style::Title, name) <= room {
        Style::Title
    } else {
        Style::Page
    };
    p.text(st, x, q.title, name, CYAN);
    let name_end = x + p.width(st, name);
    if turns {
        p.chevron(name_end + 28.0, q.title - 21.0, true, GREY);
        p.area(
            [x + 24.0, q.title - 70.0, name_end + 56.0, q.title + 18.0],
            Target::Turn(true),
        );
    }
    if q.touch {
        // The way out, for a finger.
        let (x, y) = if q.narrow && !q.tight {
            (q.x1 - 14.0, 44.0)
        } else {
            (q.x1 - 14.0, if q.narrow { q.title - 24.0 } else { 52.0 })
        };
        p.disc(x, y, 32.0, alpha(BAND, 0.6));
        for d in [-10.0, 10.0] {
            p.stroke(&[(x - 10.0, y - d), (x + 10.0, y + d)], 4.5, WHITE);
        }
        p.area([x - 44.0, y - 44.0, x + 44.0, y + 44.0], Target::Close);
        // Resetting has no line of its own on a wide touch screen.
        let t = &capitals(tr("Reset page"));
        let w = p.width(Style::Small, t);
        let left = x - 60.0 - w;
        let plain = !matches!(
            v.sub,
            Some(Sub::Trophies | Sub::Sync | Sub::Cheats | Sub::Paused(_))
        );
        if !q.narrow
            && plain
            && v.page != Page::Quit
            && (left > name_end + 24.0 || y < q.title - 80.0)
        {
            p.text(Style::Small, left, y + 9.0, t, GREY);
            p.area(
                [left - 16.0, y - 40.0, x - 46.0, y + 40.0],
                Target::ResetPage,
            );
        }
    }
}

/// A row's height: two lines when its label and value don't fit on one.
fn height(p: &Pen<'_, '_>, q: &Plan, r: &Row) -> (f32, bool) {
    if r.kind == Kind::Head {
        return (56.0, false);
    }
    let value = match r.kind {
        Kind::Bar(_) => bar_w(q) + 112.0,
        Kind::Buttons => {
            let all = r.value.split(',').map(|b| button_w(p, b) + 10.0);
            all.sum::<f32>() + 30.0
        }
        _ if r.value.is_empty() => 30.0,
        _ => p.width(Style::Row, &capitals(&r.value)) + 56.0,
    };
    let two = p.width(Style::Row, &capitals(&r.label)) + 32.0 + value > q.x1 - q.x0;
    (if two { q.row_h + 42.0 } else { q.row_h }, two)
}

fn bar_w(q: &Plan) -> f32 {
    ((q.x1 - q.x0) * 0.32).min(220.0)
}

fn rows(p: &mut Pen<'_, '_>, q: &Plan, v: &View) {
    let sizes: Vec<(f32, bool)> = v.rows.iter().map(|r| height(p, q, r)).collect();
    let total: f32 = sizes.iter().map(|s| s.0).sum();
    let (y0, y1) = q.list;
    let room = y1 - y0;
    let scrolled = {
        let mut s = SCROLL.lock().unwrap_or_else(PoisonError::into_inner);
        s.max = ((total - room).max(0.0) * p.u).ceil();
        let here = Some((v.page, v.sub, v.sel));
        if s.seen != here {
            if s.seen.is_none_or(|b| (b.0, b.1) != (v.page, v.sub)) {
                s.y = 0.0;
            }
            s.seen = here;
            if let Some(size) = sizes.get(v.sel) {
                let top: f32 = sizes[..v.sel].iter().map(|s| s.0).sum();
                // With the next one in sight, or a heading above it.
                let near = (room - size.0).clamp(0.0, 40.0);
                s.y =
                    s.y.min((top - near).max(0.0) * p.u)
                        .max((top + size.0 + near - room).min(total - room) * p.u);
            }
        }
        s.y = s.y.clamp(0.0, s.max);
        s.y / p.u
    };
    // Few rows stand in the middle, as the game's do.
    let y0 = if q.narrow || q.touch {
        y0
    } else {
        (total.mul_add(-0.5, q.names.2)).clamp(y0, (y1 - total).max(y0))
    };
    p.round(
        [
            q.x0 - 18.0,
            y0 - 10.0,
            q.x1 + 18.0,
            (y0 + total).min(y1) + 10.0,
        ],
        3.0,
        alpha(BAND, 0.38),
    );
    let mut y = y0 - scrolled;
    for (i, (r, &(h, two))) in v.rows.iter().zip(&sizes).enumerate() {
        // A row on the list's edge fades with what is left of it.
        let out = (y0 - y).max(y + h - y1).max(0.0);
        let seen = (1.0 - out / (h * 0.22)).clamp(0.0, 1.0);
        if seen > 0.0 {
            row(p, q, r, i, (y, h, two), (i == v.sel, seen));
        }
        y += h;
    }
    if total > room + 1.0 {
        let (x, k) = ((q.x1 + 34.0).min(q.w - 16.0), room / total);
        let bar = |a: f32, b: f32| [x, a, x + 6.0, b];
        p.fade(bar(y0, y1), alpha(GREY, 0.25), alpha(GREY, 0.25));
        let t = scrolled.mul_add(k, y0);
        p.fade(bar(t, room.mul_add(k, t)), GREY, GREY);
    }
}

#[allow(clippy::too_many_lines, reason = "one row, left to right")]
fn row(
    p: &mut Pen<'_, '_>,
    q: &Plan,
    r: &Row,
    i: usize,
    (y, h, two): (f32, f32, bool),
    (on, seen): (bool, f32),
) {
    let (x0, x1) = (q.x0, q.x1);
    if r.kind == Kind::Head {
        let t = capitals(&r.label);
        p.text(Style::Small, x0, y + 40.0, &t, alpha(DUSK, seen));
        return;
    }
    if on {
        p.fade(
            [x0 - 18.0, y, x1 + 18.0, y + h],
            alpha(BAND, 0.62 * seen),
            alpha(BAND, 0.62 * seen),
        );
    }
    let dim = if r.live { seen } else { seen * DIM };
    // One line, or the label over the value.
    let (label, value) = if two {
        (y + h * 0.5 - 21.0 + 11.0, y + h * 0.5 + 21.0 + 11.0)
    } else {
        (y + h * 0.5 + 11.0, y + h * 0.5 + 11.0)
    };
    let mid = value - 11.0;
    let c = if on && r.live { CYAN } else { GREY };
    p.text(Style::Row, x0, label, &capitals(&r.label), alpha(c, dim));
    // A value the player changed stands out from the ones it came with.
    let vc = if r.warn {
        AMBER
    } else if on && r.live {
        CYAN
    } else if r.changed {
        WHITE
    } else {
        GREY
    };
    let vc = alpha(vc, dim);
    let shown = capitals(&r.value);
    let whole = [x0 - 24.0, y, x1 + 24.0, y + h];
    match r.kind {
        Kind::Bar(k) => {
            let w = if two { x1 - x0 - 124.0 } else { bar_w(q) };
            let (a, b) = (x1 - w - 108.0, x1 - 108.0);
            p.fade(
                [a - 3.0, mid - 13.0, b + 3.0, mid + 13.0],
                alpha(BAND, 0.75 * dim),
                alpha(BAND, 0.75 * dim),
            );
            p.fade([a, mid - 10.0, w.mul_add(k, a), mid + 10.0], vc, vc);
            p.text_to(Style::Row, x1, value, &shown, vc);
            if r.live {
                p.area(
                    [a - 20.0, y, b + 20.0, y + h],
                    Target::Bar(i, a * p.u, b * p.u),
                );
            }
        }
        Kind::Choice => {
            // The arrows: on the row picked, and on every one for a finger.
            let arrows = r.live && (on || q.touch);
            let right = if arrows { x1 - 34.0 } else { x1 };
            let room = x1 - x0 - if two { 90.0 } else { 0.0 };
            let t = p.face(Style::Row).fit(&shown, room * p.u);
            p.text_to(Style::Row, right, value, &t, vc);
            if arrows {
                let left = right - p.width(Style::Row, &t) - 16.0;
                p.arrow(x1, mid, true, vc);
                p.arrow(left - 12.0, mid, false, vc);
                p.area(
                    [left - 44.0, y, (left + right) * 0.5, y + h],
                    Target::Prev(i),
                );
            }
        }
        Kind::Buttons => {
            let mut x = x1;
            for b in r.value.rsplit(',') {
                x -= button_w(p, b);
                button(p, x, mid, b);
                x -= 10.0;
            }
        }
        Kind::Open => {
            p.arrow(x1, mid, true, vc);
            p.text_to(Style::Row, x1 - 34.0, value, &shown, vc);
        }
        _ => p.text_to(Style::Row, x1, value, &shown, vc),
    }
    p.area(whole, Target::Row(i));
}

/// What the row picked does, and the button.
#[allow(clippy::cast_precision_loss, reason = "a few lines")]
fn foot(p: &mut Pen<'_, '_>, q: &Plan, v: &View) {
    let (y, w) = q.help;
    let on = v.waiting > 0 && v.sel >= v.rows.len();
    let whole = p.wrap(Style::Help, &v.help, w);
    let room = ((q.button_top(v) - y) / HELP_LINE).max(1.0);
    let short = q.tight && whole.len() as f32 > room;
    let lines = if short {
        // One line; a tap shows the rest.
        vec![p.face(Style::Help).fit(&v.help, w * p.u)]
    } else {
        whole
    };
    if q.tight {
        p.area([q.x0, y - 6.0, q.x0 + w, q.button_top(v)], Target::Help);
    }
    for (i, l) in lines.iter().enumerate() {
        let base = HELP_LINE.mul_add(i as f32, y + 26.0);
        if !q.across {
            p.text(Style::Help, q.x0, base, l, CYAN);
        } else {
            p.text_mid(Style::Help, q.w * 0.5, base, l, CYAN);
        }
    }
    if v.waiting == 0 {
        return;
    }
    let t = tr(APPLY);
    if q.tight {
        // The whole width, with how old the save is in it.
        let b = [q.x0 - 24.0, q.button - 24.0, q.x1 + 24.0, q.button + 24.0];
        if on {
            p.round(
                [b[0] - 4.0, b[1] - 4.0, b[2] + 4.0, b[3] + 4.0],
                28.0,
                WHITE,
            );
        }
        p.round(b, 24.0, AMBER);
        let (st, room) = (Style::Small, b[2] - b[0] - 48.0);
        let both = p.width(Style::Row, t) + 20.0 + p.width(st, &v.saved);
        if both <= room {
            p.text(Style::Row, b[0] + 24.0, q.button + 11.0, t, NIGHT);
            p.text_to(st, b[2] - 24.0, q.button + 9.0, &v.saved, NIGHT);
        } else {
            let t = fill("Restart. {}", &[&v.saved]);
            let mid = (b[0] + b[2]) * 0.5;
            p.text_mid(st, mid, q.button + 9.0, &t, NIGHT);
        }
        p.area(b, Target::Apply);
        return;
    }
    let t = &capitals(t);
    let bw = p.width(Style::Row, t) + 44.0;
    let b = [
        q.x0 - 18.0,
        q.button - 27.0,
        q.x0 - 18.0 + bw,
        q.button + 27.0,
    ];
    p.round(b, 3.0, if on { CYAN } else { AMBER });
    p.round([b[0] + 3.0, b[1] + 3.0, b[2] - 3.0, b[3] - 3.0], 2.0, NIGHT);
    let c = if on { CYAN } else { AMBER };
    p.text_mid(Style::Row, (b[0] + b[2]) * 0.5, q.button + 11.0, t, c);
    p.area(b, Target::Apply);
    let (x, room) = if q.note_under {
        (q.x0, w)
    } else {
        (b[2] + 22.0, q.w - 48.0 - b[2] - 22.0)
    };
    let mut lines = p.wrap(Style::Help, &v.note, room);
    if lines.len() > 2 && !q.note_under {
        // Little room: only how old the save is.
        lines = p.wrap(Style::Help, &v.saved, room);
    }
    let first = if q.note_under {
        q.button + 33.0 + 28.0
    } else {
        (NOTE_LINE * 0.5).mul_add(-(lines.len() as f32 - 1.0), q.button + 10.0)
    };
    for (i, l) in lines.iter().enumerate() {
        p.text(Style::Help, x, NOTE_LINE.mul_add(i as f32, first), l, GREY);
    }
}

/// What a hint's button looks like.
#[derive(Clone, Copy)]
enum Mark {
    Key(&'static str),
    Letter(&'static str),
    Sides,
    Square,
    Triangle,
    Circle,
    Cross,
    None,
}

fn mark_w(p: &Pen<'_, '_>, m: Mark) -> f32 {
    match m {
        Mark::Key(k) => keycap_w(p, k),
        Mark::None => -10.0,
        _ => 34.0,
    }
}

fn mark(p: &mut Pen<'_, '_>, x: f32, y: f32, m: Mark) -> f32 {
    if let Mark::Key(k) = m {
        return keycap(p, x, y, k);
    }
    if matches!(m, Mark::None) {
        return 0.0;
    }
    let c = x + 17.0;
    p.disc(c, y, 18.0, GREY);
    p.disc(c, y, 16.0, NIGHT);
    match m {
        Mark::Square => {
            let (a, b) = (c - 7.5, c + 7.5);
            let (t, l) = (y - 7.5, y + 7.5);
            p.stroke(
                &[(a, t), (b, t), (b, l), (a, l), (a, t), (b, t)],
                3.0,
                WHITE,
            );
        }
        Mark::Triangle => p.stroke(
            &[
                (c, y - 9.0),
                (c + 9.0, y + 6.0),
                (c - 9.0, y + 6.0),
                (c, y - 9.0),
                (c + 9.0, y + 6.0),
            ],
            3.0,
            WHITE,
        ),
        Mark::Cross => {
            for d in [-6.5, 6.5] {
                p.stroke(&[(c - 6.5, y - d), (c + 6.5, y + d)], 3.0, WHITE);
            }
        }
        Mark::Letter(l) => p.text_mid(Style::Small, c, y + 8.5, l, WHITE),
        Mark::Circle => {
            let u = p.u;
            p.d.arc((c * u, y * u, 8.0 * u), (0.0, TAU), 3.0 * u, WHITE);
        }
        _ => {
            for s in [-1.0f32, 1.0] {
                let tip = 9.0f32.mul_add(s, c);
                p.stroke(
                    &[
                        (5.0f32.mul_add(-s, tip), y - 5.0),
                        (tip, y),
                        (5.0f32.mul_add(-s, tip), y + 5.0),
                    ],
                    3.0,
                    WHITE,
                );
            }
        }
    }
    34.0
}

/// The picture for a controller's button, by SDL's name for it, on the player's own controller.
fn button_mark(b: &str) -> Mark {
    let n = hands().unwrap_or(Names::PlayStation);
    // PlayStation, Xbox, Switch: the four on the right by where they are.
    let by = |ps: Mark, xbox, switch| match n {
        Names::PlayStation => ps,
        Names::Xbox => xbox,
        Names::Switch => switch,
    };
    let (l, k) = (Mark::Letter, Mark::Key);
    match b {
        "a" => by(Mark::Cross, l("A"), l("B")),
        "b" => by(Mark::Circle, l("B"), l("A")),
        "x" => by(Mark::Square, l("X"), l("Y")),
        "y" => by(Mark::Triangle, l("Y"), l("X")),
        "back" => by(k("Select"), k("View"), k("-")),
        "start" => by(k("Start"), k("Menu"), k("+")),
        "leftstick" => by(k("L3"), k("Left stick"), k("Left stick")),
        "rightstick" => by(k("R3"), k("Right stick"), k("Right stick")),
        "leftshoulder" => by(k("L1"), k("LB"), k("L")),
        "rightshoulder" => by(k("R1"), k("RB"), k("R")),
        "lefttrigger" => by(k("L2"), k("LT"), k("ZL")),
        "righttrigger" => by(k("R2"), k("RT"), k("ZR")),
        "dpup" => k("D-pad up"),
        "dpdown" => k("D-pad down"),
        "dpleft" => k("D-pad left"),
        "dpright" => k("D-pad right"),
        "touchpad" => k("Touchpad"),
        "paddle1" => k("Paddle 1"),
        "paddle2" => k("Paddle 2"),
        "paddle3" => k("Paddle 3"),
        "paddle4" => k("Paddle 4"),
        _ => k("Extra"),
    }
}

fn button_w(p: &Pen<'_, '_>, b: &str) -> f32 {
    match button_mark(b) {
        Mark::Key(k) => keycap_w(p, k),
        _ => 34.0,
    }
}

fn button(p: &mut Pen<'_, '_>, x: f32, y: f32, b: &str) {
    mark(p, x, y, button_mark(b));
}

/// The line at the foot: what the buttons do. It can be clicked, and on a touch screen it is
/// only what a finger needs.
fn hints(p: &mut Pen<'_, '_>, q: &Plan, v: &View) {
    if q.touch && !q.narrow {
        return;
    }
    let rows =
        !matches!(v.sub, Some(Sub::Trophies | Sub::Sync | Sub::Paused(_))) && v.page != Page::Quit;
    let marks = if q.touch {
        [Mark::None; 4]
    } else {
        // By where they are: left, top and right of the four.
        match hands() {
            None => [
                Mark::Sides,
                Mark::Key("R"),
                Mark::Key("P"),
                Mark::Key("Esc"),
            ],
            Some(Names::PlayStation) => [Mark::Sides, Mark::Square, Mark::Triangle, Mark::Circle],
            Some(Names::Xbox) => [
                Mark::Sides,
                Mark::Letter("X"),
                Mark::Letter("Y"),
                Mark::Letter("B"),
            ],
            Some(Names::Switch) => [
                Mark::Sides,
                Mark::Letter("Y"),
                Mark::Letter("X"),
                Mark::Letter("A"),
            ],
        }
    };
    let mut all = Vec::with_capacity(4);
    let binds = v
        .rows
        .get(v.sel)
        .is_some_and(|r| matches!(r.kind, Kind::Keys | Kind::Buttons));
    if rows && !q.touch {
        if binds {
            let ok = hands().map_or(Mark::Key("Enter"), |_| button_mark("a"));
            all.push((ok, tr("Change"), None));
            all.push((marks[0], tr("Remove, add"), None));
        } else {
            all.push((marks[0], tr("Change"), None));
        }
    }
    if rows && !matches!(v.sub, Some(Sub::Cheats)) {
        all.push((marks[1], tr("Reset this row"), Some(Target::ResetRow)));
        all.push((marks[2], tr("Reset this page"), Some(Target::ResetPage)));
    }
    if !q.touch {
        all.push((marks[3], tr("Back"), Some(Target::Back)));
    }
    let back = &capitals(tr("Back"));
    if !q.narrow {
        // Back under the menu's name, its key before it; the rest at the right.
        all.pop();
        let x = q.foot.0;
        let w = mark_w(p, marks[3]);
        mark(p, x - 14.0 - w, q.hints, marks[3]);
        p.text(Style::Small, x, q.hints + 9.0, back, GREY);
        let b = [
            x - 24.0 - w,
            q.hints - 28.0,
            x + p.width(Style::Small, back) + 10.0,
            q.hints + 28.0,
        ];
        p.area(b, Target::Back);
    }
    let left = if q.narrow {
        q.x0
    } else {
        q.foot.0 + p.width(Style::Small, back) + 60.0
    };
    let right = if q.narrow { q.w - 24.0 } else { q.foot.1 };
    let room = right - left;
    let size = |p: &Pen<'_, '_>, m: Mark, t: &str| {
        mark_w(p, m) + 10.0 + p.width(Style::Small, &capitals(t))
    };
    // Too narrow for them all: the arrows on the row say how to change it.
    #[allow(clippy::cast_precision_loss, reason = "four of them")]
    let need = |p: &Pen<'_, '_>, all: &[(Mark, &str, Option<Target>)], gap: f32| {
        all.iter().map(|&(m, t, _)| size(p, m, t)).sum::<f32>() + gap * (all.len() as f32 - 1.0)
    };
    let mut gap = 47.0;
    while need(p, &all, gap) > room && gap > 20.0 {
        gap -= 3.0;
    }
    if need(p, &all, gap) > room && all.len() > 1 {
        all.remove(0);
    }
    let mut x = if q.narrow {
        q.x0
    } else {
        right - need(p, &all, gap)
    };
    for (m, t, what) in all {
        let w = size(p, m, t);
        let mw = mark(p, x, q.hints, m);
        let tx = x + if mw > 0.0 { mw + 10.0 } else { 0.0 };
        p.text(Style::Small, tx, q.hints + 9.0, &capitals(t), GREY);
        if let Some(what) = what {
            let b = [x - 10.0, q.hints - 28.0, x + w + 10.0, q.hints + 28.0];
            p.area(b, what);
        }
        x += w + gap;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How much two colours stand apart (WCAG), 1 to 21.
    fn contrast(a: [f64; 3], b: [f64; 3]) -> f64 {
        let light = |c: [f64; 3]| {
            let l = c.map(|v| {
                let v = v / 255.0;
                if v <= 0.04045 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            });
            0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2]
        };
        let (a, b) = (light(a), light(b));
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    fn over(c: u32, a: f64, under: [f64; 3]) -> [f64; 3] {
        let c = [0, 8, 16].map(|s| f64::from((c >> s) & 255));
        [0, 1, 2].map(|i| c[i] * a + under[i] * (1.0 - a))
    }

    /// The letters stand out over the brightest game there is: a white screen.
    #[test]
    fn letters_read_over_a_white_sky() {
        let dark = over(NIGHT, 1.0, [255.0; 3]);
        // The strongest light in the sky, at its middle.
        let glow = over(rgba(46, 58, 170, 255), 0.62, dark);
        let picked = over(BAND, 0.62, glow);
        for (what, c, under) in [
            ("a default value", GREY, dark),
            (
                "a page's name",
                DUSK,
                over(rgba(46, 58, 170, 255), 0.35, dark),
            ),
            ("a label", WHITE, dark),
            ("the row picked", CYAN, picked),
            ("the button", NIGHT, over(AMBER, 1.0, dark)),
        ] {
            let k = contrast(over(c, 1.0, under), under);
            assert!(k >= 4.5, "{what}: {k:.1}");
        }
        // A row that can't be changed now.
        let k = contrast(over(GREY, DIM.into(), dark), dark);
        assert!(k >= 4.5, "greyed: {k:.1}");
    }
}
