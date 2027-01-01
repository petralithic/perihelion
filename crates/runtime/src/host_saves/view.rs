//! The save screen's picture, and where everything on it is for the pointer and the finger.

use std::time::{Duration, Instant};

use super::{Confirm, Hands, Hit, ICON_H, ICON_W, MODE_DELETE, PICK_NEW, Reveal, Screen, screen};
use crate::host_draw::{Draw, rgba};
use crate::host_sheet;
use crate::pad::Names;

const CYAN: u32 = rgba(90, 205, 255, 255);
const WHITE: u32 = rgba(240, 244, 250, 255);
const GREY: u32 = rgba(150, 160, 178, 255);
const PANEL: u32 = rgba(8, 16, 34, 238);
const BLUE: u32 = rgba(30, 120, 200, 230);
const DARK: u32 = rgba(30, 40, 60, 230);

/// What a thumb hits without looking, and the space between two of them, in dp.
const THUMB: f32 = 48.0;
const GAP: f32 = 8.0;

/// Pixels in a dp: a phone held sideways is about 400 dp tall. The window doesn't tell, and a
/// bigger screen, held further away, gets bigger buttons.
fn dp(sw: f32, sh: f32) -> f32 {
    sw.min(sh) / 400.0
}

/// The names of what picks a save, deletes it and goes back, on what the player has in hand.
/// None: fingers need no names.
fn names(hands: Option<Hands>, touch: bool) -> Option<[&'static str; 3]> {
    let pad = match hands {
        Some(Hands::Finger) => return None,
        None if touch => return None,
        Some(Hands::Keys) => None,
        Some(Hands::Pad) => Some(crate::pad::names()),
        None => crate::host_ui::draw::hands(),
    };
    Some(match pad {
        None => ["Enter", "Del", "Esc"],
        Some(Names::PlayStation) => ["Cross", "Triangle", "Circle"],
        Some(Names::Xbox) => ["A", "Y", "B"],
        Some(Names::Switch) => ["B", "X", "A"],
    })
}

/// Where the panel and its parts are.
struct Place {
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    pad: f32,
    /// The list's top and height, and a row's height.
    list: f32,
    view: f32,
    row: f32,
    foot: f32,
}

impl Place {
    /// `nrows` rows on an `sw` x `sh` target. `fingers`: a taller foot, for buttons, and as
    /// much of the list as fits inside the safe area; else whole rows, at most five.
    #[allow(clippy::cast_precision_loss, reason = "a few rows")]
    fn new(d: &Draw<'_>, (sw, sh): (f32, f32), nrows: usize, fingers: bool) -> Self {
        let (px, lh, dp) = (d.px(), d.line_h(), dp(sw, sh));
        let pad = px * 1.1;
        let title = lh * 2.4;
        let rows = nrows.max(1) as f32;
        // Whole pixels, so that a list at rest never shows a sliver of the next row.
        let (pw, row, foot, view) = if fingers {
            // The panel is in the middle: clear of a camera on either side.
            let (ix, iy) = crate::screen::safe_inset();
            let w = sw * 2.0f32.mul_add(-ix.max(0.02), 1.0);
            let h = sh * 2.0f32.mul_add(-iy.max(0.02), 1.0);
            let row = (lh * 2.9).max(52.0 * dp).round();
            let foot = 2.0f32.mul_add(GAP, THUMB) * dp;
            let view = (rows * row).min(pad.mul_add(-1.5, h - title - foot).floor().max(row));
            ((px * 36.0).min(w), row, foot, view)
        } else {
            let (row, foot) = ((lh * 2.9).round(), lh * 2.2);
            let room = pad.mul_add(-2.0, sh * 0.82) - title - foot;
            let view = rows.min((room / row).trunc().clamp(1.0, 5.0)) * row;
            ((px * 36.0).min(sw * 0.94), row, foot, view)
        };
        let ph = pad.mul_add(1.5, title + view + foot);
        let (x0, y0) = ((sw - pw) * 0.5, (sh - ph) * 0.5);
        Self {
            x0,
            x1: x0 + pw,
            y0,
            y1: y0 + ph,
            pad,
            list: y0 + pad + title,
            view,
            row,
            foot,
        }
    }
}

/// The screen, over the game, for a `sw` x `sh` target. `touch`: a touch screen, which has the
/// buttons from the start; any other gets them with its first touch.
#[allow(clippy::cast_precision_loss, reason = "pixel layout")]
pub fn draw(d: &mut Draw<'_>, sw: i32, sh: i32, now: Instant, touch: bool) {
    let mut g = screen();
    let Some(s) = g.as_mut() else { return };
    let size = (sw as f32, sh as f32);
    let rows = s.rows();
    s.sel = s.sel.min(rows.len().saturating_sub(1));
    let fingers = touch || s.touched;
    let p = Place::new(d, size, rows.len(), fingers);
    settle(s, &p, rows.len(), dp(size.0, size.1), now);
    s.hits.clear();

    d.rect(0.0, 0.0, size.0, size.1, rgba(0, 4, 14, 170));
    let edge = d.px() * 0.08;
    d.rect(p.x0, p.y0, p.x1, p.y1, PANEL);
    d.rect(p.x0, p.y0, p.x1, edge.mul_add(2.0, p.y0), CYAN);
    d.rect(p.x0, p.y1 - edge, p.x1, p.y1, rgba(90, 205, 255, 120));
    title(d, s, &p, rows.len());
    list(d, s, &p, &rows, now);
    let names = names(s.hands, touch);
    if fingers {
        buttons(d, s, &p, names);
    } else {
        foot(d, s, &p, names);
    }
    said(d, s, &p, size.0, fingers, now);
    if s.asking() {
        s.hits.clear();
        question(d, s, &p, &rows, size, fingers);
    }
    s.note_moving(now);
}

/// Gives the list its size, and brings the selected row on screen when it was asked to.
#[allow(clippy::cast_precision_loss, reason = "a few rows")]
fn settle(s: &mut Screen, p: &Place, nrows: usize, dp: f32, now: Instant) {
    if s.row_h > 0.0 && (s.row_h - p.row).abs() > 0.01 {
        s.scroll.scale(p.row / s.row_h, now);
    }
    (s.row_h, s.view_h, s.dp) = (p.row, p.view, dp);
    s.scroll.fit(p.view, nrows as f32 * p.row, dp, now);
    let how = std::mem::take(&mut s.reveal);
    if how != Reveal::No {
        let (top, bottom) = s.sel_at();
        s.scroll.reveal(top, bottom, how == Reveal::AtOnce, now);
    }
}

fn title(d: &mut Draw<'_>, s: &Screen, p: &Place, nrows: usize) {
    let y = p.pad.mul_add(0.7, p.y0);
    let title = match s.is_save {
        MODE_DELETE => "DELETE SAVE DATA",
        0 => "LOAD GAME",
        _ => "SAVE GAME",
    };
    d.text(p.x0 + p.pad, y, title, CYAN);
    let n = nrows - usize::from(s.allow_new);
    let n = format!("{n} save{}", if n == 1 { "" } else { "s" });
    d.text(p.x1 - p.pad - d.text_w(&n), y, &n, GREY);
    let y = d.line_h().mul_add(1.35, y);
    let line = d.px() * 0.06;
    d.rect(
        p.x0 + p.pad,
        y,
        p.x1 - p.pad,
        y + line,
        rgba(90, 205, 255, 70),
    );
}

/// The rows on screen, cut at the list's edges, and how far down the list they are.
#[allow(clippy::cast_precision_loss, reason = "a few rows")]
fn list(d: &mut Draw<'_>, s: &mut Screen, p: &Place, rows: &[i32], now: Instant) {
    let (px, lh) = (d.px(), d.line_h());
    let bottom = p.list + p.view;
    if rows.is_empty() {
        let y = (p.row - lh).mul_add(0.5, p.list);
        d.text(p.x0 + p.pad, y, "No save data", GREY);
        return;
    }
    let from = d.n;
    let offset = s.scroll.at(now).round();
    for (r, &i) in rows.iter().enumerate() {
        let y = p.list + r as f32 * p.row - offset;
        if y >= bottom || y + p.row <= p.list {
            continue;
        }
        let seen = [p.x0, y.max(p.list), p.x1, (y + p.row).min(bottom)];
        s.hits.push((seen, Hit::Row(r)));
        row(d, s, p, y, i, r == s.sel);
    }
    d.clip_rows(from, p.list, bottom);
    let max = s.scroll.max();
    if max > 0.0 {
        let long = (p.view * p.view / (p.view + max)).max(px * 1.2);
        let y = (offset / max)
            .clamp(0.0, 1.0)
            .mul_add(p.view - long, p.list);
        let (x, w) = (p.pad.mul_add(-0.35, p.x1), (px * 0.14).max(2.0));
        let a = if s.scroll.moving(now) { 230 } else { 110 };
        d.rect(x, y, x + w, y + long, rgba(90, 205, 255, a));
    }
}

/// A row with its top at `y`: `i` is its save, or [`PICK_NEW`].
#[allow(clippy::cast_precision_loss, reason = "a sheet cell")]
fn row(d: &mut Draw<'_>, s: &Screen, p: &Place, y: f32, i: i32, sel: bool) {
    let (px, lh, pad) = (d.px(), d.line_h(), p.pad);
    if sel {
        let (x, top, end) = (p.x0 + pad * 0.5, y + px * 0.1, y + p.row - px * 0.1);
        d.rect(x, top, p.x1 - pad * 0.5, end, rgba(30, 120, 200, 200));
        d.rect(x, top, x + px * 0.22, end, CYAN);
    }
    let ih = p.row - px * 0.7;
    let iw = ih * ICON_W as f32 / ICON_H as f32;
    let (ix, iy) = (p.x0 + pad * 1.1, y + (p.row - ih) * 0.5);
    let tx = ix + iw + pad * 0.8;
    let tw = p.x1 - pad - tx;
    let Ok(iu) = usize::try_from(i) else {
        debug_assert_eq!(i, PICK_NEW);
        d.rect(ix, iy, ix + iw, iy + ih, rgba(20, 40, 70, 255));
        let (mx, my, w, l) = (ix + iw * 0.5, iy + ih * 0.5, px * 0.12, ih * 0.25);
        d.rect(mx - w, my - l, mx + w, my + l, CYAN);
        d.rect(mx - l, my - w, mx + l, my + w, CYAN);
        d.text(tx, y + (p.row - lh) * 0.5, "New Save Data", WHITE);
        return;
    };
    if let Some(slot) = s.icon[iu] {
        let cols = host_sheet::W / ICON_W;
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
    let or = |a: &str, b: &str| if a.is_empty() { b } else { a }.to_owned();
    let ty = y + (p.row - lh * 2.1) * 0.5;
    let dw = d.text_w(&e.when);
    let name = d.fit(&or(&e.subtitle, &e.dir), tw - dw - pad);
    d.text(tx, ty, &name, WHITE);
    let when = if sel { WHITE } else { GREY };
    d.text(p.x1 - pad - dw, ty, &e.when, when);
    let detail = d.fit(&or(&e.detail, &e.title), tw);
    let c = if sel { rgba(200, 235, 255, 255) } else { CYAN };
    d.text(tx, lh.mul_add(1.1, ty), &detail, c);
}

/// The keys or the controller's buttons, by name.
fn foot(d: &mut Draw<'_>, s: &Screen, p: &Place, names: Option<[&str; 3]>) {
    let Some([go, del, back]) = names else { return };
    let line = if s.is_save == MODE_DELETE {
        format!("{go}  delete      {back}  back")
    } else if s.del.is_some() {
        format!("{go}  select      {del}  delete      {back}  back")
    } else {
        format!("{go}  select      {back}  back")
    };
    let x = (p.x0 + p.x1 - d.text_w(&line)) * 0.5;
    let y = p.y1 - (p.foot + d.line_h()) * 0.5 - p.pad * 0.2;
    d.text(x, y, &line, GREY);
}

/// A button: its place, its words, and how it looks.
#[derive(Clone, Copy)]
struct Button<'a> {
    at: [f32; 4],
    label: &'a str,
    fill: u32,
    ink: u32,
    down: bool,
}

fn button(d: &mut Draw<'_>, b: Button<'_>) {
    let [x0, y0, x1, y1] = b.at;
    d.rect(x0, y0, x1, y1, b.fill);
    if b.down {
        d.rect(x0, y0, x1, y1, rgba(255, 255, 255, 60));
    }
    let label = d.fit(b.label, x1 - x0);
    let (x, y) = (x0 + x1 - d.text_w(&label), y0 + y1 - d.line_h());
    d.text(x * 0.5, y * 0.5, &label, b.ink);
}

fn is_down(s: &Screen, h: Hit) -> bool {
    s.press.is_some_and(|p| p.held && p.on == Some(h))
}

/// The buttons at the foot: Back and Delete on the left, and what the screen is for on the
/// right, under the thumb. With a controller or keys in hand they say which button each is.
fn buttons(d: &mut Draw<'_>, s: &mut Screen, p: &Place, names: Option<[&str; 3]>) {
    let dp = s.dp;
    let some = !s.rows().is_empty();
    let deletes = s.is_save == MODE_DELETE;
    let go = match s.is_save {
        MODE_DELETE => "Delete",
        0 => "Load",
        _ => "Save",
    };
    let [k_go, k_del, k_back] = names.unwrap_or_default();
    let mut all = vec![(Hit::Back, "Back", k_back, true)];
    if s.del.is_some() && !deletes {
        all.push((Hit::Delete, "Delete", k_del, s.can_delete()));
    }
    let can = if deletes { s.can_delete() } else { some };
    all.push((Hit::Go, go, k_go, can));

    let (left, right) = (p.x0 + p.pad * 0.5, p.x1 - p.pad * 0.5);
    let gap = GAP * dp;
    let w = ((right - left - gap * 2.0) / 3.0).min(120.0 * dp);
    let y1 = p.y1 - gap;
    let y0 = y1 - THUMB * dp;
    let mut x = left;
    for (h, label, key, can) in all {
        let main = h == Hit::Go;
        let at = if main {
            [right - w, y0, right, y1]
        } else {
            [x, y0, x + w, y1]
        };
        x += w + gap;
        let label = if key.is_empty() {
            label.to_owned()
        } else {
            format!("{label} ({key})")
        };
        let look = Button {
            at,
            label: &label,
            fill: if main && can { BLUE } else { DARK },
            ink: if can { WHITE } else { rgba(150, 160, 178, 110) },
            down: can && is_down(s, h),
        };
        button(d, look);
        if can {
            s.hits.push((at, h));
        }
    }
}

/// What came of a delete, for a moment: over the panel, or in its title where the panel
/// leaves no room.
fn said(d: &mut Draw<'_>, s: &Screen, p: &Place, sw: f32, fingers: bool, now: Instant) {
    let Some((m, at)) = s.msg else { return };
    if now.saturating_duration_since(at) >= Duration::from_millis(2500) {
        return;
    }
    let lh = d.line_h();
    let w = p.pad.mul_add(2.0, d.text_w(m));
    let y = if fingers {
        p.pad.mul_add(0.7, p.y0) - lh * 0.25
    } else {
        lh.mul_add(-2.0, p.y0)
    };
    let x = (sw - w) * 0.5;
    d.rect(x, y, x + w, lh.mul_add(1.5, y), PANEL);
    d.text(x + p.pad, lh.mul_add(0.25, y), m, CYAN);
}

/// "Overwrite this save?" or "Delete this save?", over the dimmed list.
fn question(
    d: &mut Draw<'_>,
    s: &mut Screen,
    p: &Place,
    rows: &[i32],
    (sw, sh): (f32, f32),
    fingers: bool,
) {
    let Some(e) = rows
        .get(s.sel)
        .and_then(|&i| usize::try_from(i).ok())
        .and_then(|i| s.e.get(i))
    else {
        return;
    };
    let (px, lh) = (d.px(), d.line_h());
    let (q, edge) = if s.confirm == Confirm::Overwrite {
        ("Overwrite this save?", CYAN)
    } else {
        ("Delete this save?", rgba(240, 90, 70, 255))
    };
    let name = if e.subtitle.is_empty() {
        &e.dir
    } else {
        &e.subtitle
    };
    let name = d.fit(name, (p.x1 - p.x0) * 0.6);
    let (bw, bh, gap) = if fingers {
        (120.0 * s.dp, THUMB * s.dp, 16.0 * s.dp)
    } else {
        (px * 5.5, lh * 1.4, px * 1.2)
    };
    let w = p
        .pad
        .mul_add(3.0, d.text_w(q).max(d.text_w(&name)))
        .max(px * 16.0)
        .max(bw.mul_add(2.0, gap * 3.0));
    let h = lh.mul_add(4.2, bh);
    let (x, y) = ((sw - w) * 0.5, (sh - h) * 0.5);
    d.rect(p.x0, p.y0, p.x1, p.y1, rgba(0, 0, 0, 120));
    d.rect(x, y, x + w, y + h, rgba(10, 22, 44, 250));
    d.rect(x, y, x + w, px.mul_add(0.14, y), edge);
    d.text((sw - d.text_w(q)) * 0.5, lh.mul_add(0.7, y), q, WHITE);
    d.text(
        (sw - d.text_w(&name)) * 0.5,
        lh.mul_add(1.8, y),
        &name,
        CYAN,
    );
    let y = lh.mul_add(3.4, y);
    for (h, label, x) in [
        (Hit::Yes, "Yes", (sw - gap) * 0.5 - bw),
        (Hit::No, "No", (sw + gap) * 0.5),
    ] {
        let on = (h == Hit::Yes) == s.yes;
        let at = [x, y, x + bw, y + bh];
        let look = Button {
            at,
            label,
            fill: if on { BLUE } else { DARK },
            ink: if on || fingers { WHITE } else { GREY },
            down: is_down(s, h),
        };
        button(d, look);
        s.hits.push((at, h));
    }
}
