//! The photo panel: tabs, the page's rows and a row of buttons at the lower left, small enough
//! to see the picture beside it.

use std::sync::Mutex;

use perihelion_photo::{Page, Photo, Row};

use super::input::Act;
use super::{lock, panel_shown, with};
use crate::host_draw::{Draw, rgba};
use crate::host_ui::{TOUCH_UI, to_px};

/// What is under the pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    Act(Act),
    Page(Page),
    /// A row, and which way a press there changes it.
    Row(usize, i32),
    /// The panel itself: a press there does nothing.
    Panel,
}

/// A rectangle on the target, in pixels, and what it does.
type Area = ([f32; 4], Hit);

/// The last panel drawn: its areas (first match wins), and the target's width.
static AREAS: Mutex<(Vec<Area>, f32)> = Mutex::new((Vec::new(), 0.0));

/// What is at a window point.
pub fn hit(p: (i32, i32)) -> Option<Hit> {
    if !panel_shown() {
        return None;
    }
    find(&lock(&AREAS).0, to_px(p))
}

fn find(areas: &[Area], (x, y): (f32, f32)) -> Option<Hit> {
    areas
        .iter()
        .find(|(r, _)| x >= r[0] && x < r[2] && y >= r[1] && y < r[3])
        .map(|a| a.1)
}

/// Whether a window point is on the picture's left half.
pub fn left_half(p: (i32, i32)) -> bool {
    to_px(p).0 < lock(&AREAS).1 * 0.5
}

const BUTTONS: [(&str, &str, Act); 5] = [
    ("Picture", "P", Act::Picture),
    ("Step", "N", Act::Advance),
    ("Camera back", "R", Act::HomeCamera),
    ("Hide", "H", Act::Panel),
    ("Close", "Esc", Act::Close),
];

/// The hint under the rows for the pad in hand, or the keyboard.
const fn hints(pad: bool) -> [&'static str; 2] {
    if TOUCH_UI {
        [
            "Drag on the left to fly, on the right to look",
            "Tap a row's left or right half to change it",
        ]
    } else if pad {
        [
            "Left stick  fly   L2 R2  down, up   Right stick  look   L3  faster",
            "L1 R1  page   Square  picture   Cross  step   Triangle  hide   Circle  close",
        ]
    } else {
        [
            "WASD  fly   Q E  down, up   Right mouse button  look   Wheel  zoom",
            "Tab  page   Arrows  change   Shift  faster   Ctrl  slower",
        ]
    }
}

const ORANGE: u32 = rgba(242, 140, 40, 230);
const INK: u32 = rgba(20, 16, 10, 255);
const LIGHT: u32 = rgba(235, 235, 240, 255);

/// Whether changing `row` does anything with the other values as they are.
fn live(p: &Photo, row: Row) -> bool {
    use perihelion_photo::{Focus, Look};
    match row {
        Row::FocusAt | Row::FocusWidth | Row::Blur => p.focus != Focus::Off,
        Row::Strength => p.look != Look::Natural,
        _ => true,
    }
}

/// The panel into `d` for an `sw` x `sh` target, while it shows.
#[allow(clippy::cast_precision_loss, reason = "pixel layout")]
pub fn panel(d: &mut Draw<'_>, sw: i32, sh: i32) {
    if !panel_shown() {
        return;
    }
    crate::host_ui::note_scale();
    let Some(p) = with(|s| s.photo.clone()) else {
        return;
    };
    let pad = !TOUCH_UI && !crate::libs::input::pad::keyboard_prompts();
    let areas = layout(d, &p, pad, (sw as f32, sh as f32));
    *lock(&AREAS) = (areas, sw as f32);
}

fn layout(d: &mut Draw<'_>, p: &Photo, pad: bool, (sw, sh): (f32, f32)) -> Vec<Area> {
    let (px, lh) = (d.px(), d.line_h());
    let gap = px * 0.8;
    let row_h = lh * if TOUCH_UI { 1.7 } else { 1.25 };
    let most = Page::ALL.iter().map(|q| q.rows().len()).max().unwrap_or(0);
    let hint = hints(pad);
    let tabs: f32 = Page::ALL.iter().map(|q| d.text_w(q.label()) + gap).sum();
    let button_text = |b: &(&str, &str, Act)| {
        if pad || TOUCH_UI {
            b.0.to_owned()
        } else {
            format!("{} ({})", b.0, b.1)
        }
    };
    let buttons: f32 = BUTTONS
        .iter()
        .map(|b| d.text_w(&button_text(b)) + gap * 1.5)
        .sum();
    let w = hint
        .iter()
        .map(|h| d.text_w(h))
        .fold(tabs.max(buttons), f32::max)
        + gap * 2.0;
    let w = w.min(sw - gap * 2.0);
    // As tall as the longest page, so turning the page doesn't move it.
    let rows_h = row_h * u16::try_from(most).map_or(0.0, f32::from);
    let h = row_h * 2.0 + rows_h + lh * 2.4 + gap * 1.5;
    let (ix, iy) = crate::screen::safe_inset();
    let (x0, y0) = (gap + ix * sw, (sh - h - gap - iy * sh).max(0.0));
    let (x1, y1) = (x0 + w, y0 + h);
    let mut areas = Vec::with_capacity(32);
    d.rect(x0, y0, x1, y1, rgba(16, 18, 26, 215));

    let mut x = x0 + gap * 0.5;
    let mid = |y: f32| y + (row_h - lh) * 0.5;
    let mut y = y0 + gap * 0.5;
    for q in Page::ALL {
        let tw = d.text_w(q.label()) + gap;
        let on = q == p.page;
        if on {
            d.rect(x, y, x + tw, y + row_h, ORANGE);
        }
        d.text(
            x + gap * 0.5,
            mid(y),
            q.label(),
            if on { INK } else { LIGHT },
        );
        areas.push(([x, y, x + tw, y + row_h], Hit::Page(q)));
        x += tw;
    }
    y += row_h;
    for (i, &row) in p.page.rows().iter().enumerate() {
        let on = i == p.row;
        if on {
            d.rect(x0 + gap * 0.5, y, x1 - gap * 0.5, y + row_h, ORANGE);
        }
        let c = if on {
            INK
        } else if live(p, row) {
            LIGHT
        } else {
            rgba(120, 120, 130, 255)
        };
        d.text(x0 + gap, mid(y), row.label(), c);
        let v = if on || TOUCH_UI {
            format!("<  {}  >", p.value(row))
        } else {
            p.value(row)
        };
        d.text(x1 - gap - d.text_w(&v), mid(y), &v, c);
        let half = f32::midpoint(x0, x1);
        areas.push(([x0, y, half, y + row_h], Hit::Row(i, -1)));
        areas.push(([half, y, x1, y + row_h], Hit::Row(i, 1)));
        y += row_h;
    }
    y = y1 - gap * 0.5 - lh * 2.2 - row_h;
    x = x0 + gap * 0.5;
    for b in &BUTTONS {
        let text = button_text(b);
        let tw = d.text_w(&text) + gap;
        d.rect(x, y, x + tw, y + row_h, rgba(255, 255, 255, 26));
        d.text(x + gap * 0.5, mid(y), &text, LIGHT);
        areas.push(([x, y, x + tw, y + row_h], Hit::Act(b.2)));
        x += tw + gap * 0.5;
    }
    y += row_h + lh * 0.1;
    for t in hint {
        d.text(x0 + gap, y, t, rgba(170, 172, 182, 255));
        y += lh;
    }
    areas.push(([x0, y0, x1, y1], Hit::Panel));
    areas
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_area_wins_and_the_panel_catches_the_rest() {
        let areas = [
            ([10.0, 10.0, 20.0, 20.0], Hit::Row(0, 1)),
            ([0.0, 0.0, 100.0, 100.0], Hit::Panel),
        ];
        assert_eq!(find(&areas, (12.0, 12.0)), Some(Hit::Row(0, 1)));
        assert_eq!(find(&areas, (50.0, 50.0)), Some(Hit::Panel));
        assert_eq!(find(&areas, (100.0, 50.0)), None);
    }

    #[test]
    fn hints_are_plain_ascii() {
        // The overlay's font has only these.
        for t in hints(true).iter().chain(&hints(false)) {
            assert!(t.is_ascii());
        }
    }
}
