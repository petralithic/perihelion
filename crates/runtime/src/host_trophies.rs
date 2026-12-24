//! Trophies in the host UI: the game's set, the Settings menu's Trophies page and the notice
//! when one unlocks. Ported from `libs/video/rsx_host_ui.c` (`rsx_host_ui_trophy_*`, `tr_*`); sceNpTrophy
//! (`libs/network/trophy.rs`) feeds it.

use std::collections::VecDeque;
use std::ffi::c_int;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use crate::host_draw::{COut, Draw, rgba, with_out};
use crate::host_sheet::{self, Fill, TROPHY_CELL, TROPHY_Y};

/// `RSX_UI_TROPHY_MAX`.
pub const MAX: usize = 60;

/// A trophy as the page shows it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Trophy {
    pub id: i32,
    /// 1 platinum, 2 gold, 3 silver, 4 bronze.
    pub grade: i32,
    pub hidden: bool,
    /// Unlocked at (unix seconds; 1 when unknown), 0 locked.
    pub when: i64,
    pub name: String,
    pub detail: String,
}

#[derive(Default)]
struct State {
    title: String,
    t: Vec<Trophy>,
    has_icon: Vec<bool>,
    sel: usize,
    top: usize,
    vis: usize,
    show_hidden: bool,
    /// Notices waiting, oldest first, and when the first went up.
    pop: VecDeque<usize>,
    pop_t0: Option<Instant>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut g: MutexGuard<'_, Option<State>> = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    f(g.get_or_insert_with(|| State {
        has_icon: vec![false; MAX],
        ..State::default()
    }))
}

/// The game's trophy set.
pub fn set(title: &str, t: Vec<Trophy>) {
    with(|s| {
        s.title = title.to_owned();
        s.t = t.into_iter().take(MAX).collect();
        s.sel = s.sel.min(s.t.len().saturating_sub(1));
        // Queued notices hold indices into the old set.
        s.pop.clear();
        s.pop_t0 = None;
    });
}

/// Trophy `id` unlocked at `when`; `notify` queues the notice (at most 16 wait).
pub fn unlocked(id: i32, when: i64, notify: bool) {
    with(|s| {
        if let Some(i) = s.t.iter().position(|t| t.id == id) {
            s.t[i].when = if when == 0 { 1 } else { when };
            if notify && s.pop.len() < 16 {
                s.pop.push_back(i);
            }
        }
    });
}

/// A notice is up or waiting.
#[must_use]
pub fn notice_pending() -> bool {
    with(|s| !s.pop.is_empty())
}

/// The page's selection moves by `d`, scrolling with it.
pub fn move_sel(d: i32) {
    with(|s| {
        if s.t.is_empty() {
            return;
        }
        let last = i64::try_from(s.t.len() - 1).unwrap_or(0);
        s.sel = usize::try_from((i64::try_from(s.sel).unwrap_or(0) + i64::from(d)).clamp(0, last))
            .unwrap_or(0);
        let vis = s.vis.max(1);
        if s.sel < s.top {
            s.top = s.sel;
        }
        if s.sel >= s.top + vis {
            s.top = s.sel + 1 - vis;
        }
    });
}

/// Shows or hides the hidden trophies' details; whether they show now.
pub fn toggle_hidden() -> bool {
    let on = with(|s| {
        s.show_hidden = !s.show_hidden;
        s.show_hidden
    });
    eprintln!(
        "[settings] Trophies: hidden trophies' details {}",
        if on { "shown" } else { "hidden" }
    );
    on
}

/// Whether the hidden trophies' details show.
#[must_use]
pub fn hidden_shown() -> bool {
    with(|s| s.show_hidden)
}

const fn grade_color(g: i32) -> u32 {
    match g {
        1 => rgba(186, 214, 240, 255),
        2 => rgba(240, 192, 64, 255),
        3 => rgba(200, 204, 214, 255),
        _ => rgba(212, 132, 62, 255),
    }
}

const fn grade_name(g: i32) -> &'static str {
    match g {
        1 => "Platinum",
        2 => "Gold",
        3 => "Silver",
        4 => "Bronze",
        _ => "",
    }
}

const fn faded(c: u32, a: u32) -> u32 {
    (c & 0x00FF_FFFF) | (a << 24)
}

/// The date `secs` (unix) falls on here, `YYYY-MM-DD`.
fn local_date(secs: i64) -> String {
    #[cfg(unix)]
    {
        let t: libc::time_t = secs;
        // SAFETY: localtime_r fills `tm` from `t`.
        unsafe {
            let mut tm: libc::tm = std::mem::zeroed();
            if !libc::localtime_r(&raw const t, &raw mut tm).is_null() {
                return format!(
                    "{:04}-{:02}-{:02}",
                    tm.tm_year + 1900,
                    tm.tm_mon + 1,
                    tm.tm_mday
                );
            }
        }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct Tm {
            sec: c_int,
            min: c_int,
            hour: c_int,
            mday: c_int,
            mon: c_int,
            year: c_int,
            wday: c_int,
            yday: c_int,
            isdst: c_int,
        }
        unsafe extern "C" {
            fn _localtime64_s(tm: *mut Tm, t: *const i64) -> c_int;
        }
        let mut tm = Tm::default();
        // SAFETY: the CRT fills `tm` from `secs`.
        if unsafe { _localtime64_s(&raw mut tm, &raw const secs) } == 0 {
            return format!("{:04}-{:02}-{:02}", tm.year + 1900, tm.mon + 1, tm.mday);
        }
    }
    let _ = secs;
    String::new()
}

impl Draw<'_> {
    /// `s` cut to `maxw` pixels, ending in "..." when it was cut.
    #[must_use]
    pub fn fit(&self, s: &str, maxw: f32) -> String {
        if self.text_w(s) <= maxw {
            return s.to_owned();
        }
        let mut t = s.to_owned();
        while !t.is_empty() {
            t.pop();
            let c = format!("{t}...");
            if self.text_w(&c) <= maxw {
                return c;
            }
        }
        String::new()
    }

    /// Trophy `id`'s icon cell in the sheet (below the font atlas), as UVs.
    #[allow(clippy::cast_precision_loss, reason = "atlas coordinates")]
    fn trophy_uv(&self, id: i32) -> [f32; 4] {
        let id = usize::try_from(id).unwrap_or(0);
        let (c, cols) = (TROPHY_CELL as f32, host_sheet::W / TROPHY_CELL);
        let ax = ((id % cols) * TROPHY_CELL) as f32;
        let ay = self.font.atlas_h as f32 + (TROPHY_Y + (id / cols) * TROPHY_CELL) as f32;
        [
            (ax + 0.5) / self.aw,
            (ay + 0.5) / self.ah,
            (ax + c - 0.5) / self.aw,
            (ay + c - 0.5) / self.ah,
        ]
    }
}

fn has_icon(s: &State, id: i32) -> bool {
    usize::try_from(id)
        .ok()
        .is_some_and(|i| s.has_icon.get(i).copied().unwrap_or(false))
}

/// A trophy's icon at (x, y), side `size`; dimmed while locked, a "?" when it has none or is
/// secret, and its grade as a stripe along the bottom.
#[allow(clippy::too_many_arguments, reason = "a cell")]
fn icon(
    d: &mut Draw<'_>,
    s: &State,
    t: &Trophy,
    x: f32,
    y: f32,
    size: f32,
    locked: bool,
    show: bool,
) {
    if show && has_icon(s, t.id) {
        let c = if locked {
            rgba(95, 95, 105, 255)
        } else {
            rgba(255, 255, 255, 255)
        };
        let uv = d.trophy_uv(t.id);
        d.quad(x, y, x + size, y + size, uv, c);
    } else {
        d.rect(x, y, x + size, y + size, rgba(34, 38, 52, 255));
        let q = "?";
        let (qx, qy) = (
            x + (size - d.text_w(q)) * 0.5,
            y + (size - d.line_h()) * 0.5,
        );
        d.text(qx, qy, q, rgba(150, 150, 165, 255));
    }
    let px = d.px();
    d.rect(
        x,
        y + size - px * 0.14,
        x + size,
        y + size,
        grade_color(t.grade),
    );
}

/// The notice: top right, slides in, stays about 5 s, fades.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "pixel layout"
)]
pub fn draw_popup(d: &mut Draw<'_>, sw: i32, now: Instant) {
    const LIFE: f32 = 5600.0;
    with(|s| {
        let Some(&i) = s.pop.front() else { return };
        let t0 = *s.pop_t0.get_or_insert(now);
        let age = now.saturating_duration_since(t0).as_secs_f32() * 1000.0;
        if age >= LIFE {
            s.pop.pop_front();
            s.pop_t0 = (!s.pop.is_empty()).then_some(now);
            return;
        }
        let Some(tr) = s.t.get(i).cloned() else {
            s.pop.pop_front();
            s.pop_t0 = None;
            return;
        };
        let (px, lh) = (d.px(), d.line_h());
        let head = format!("{} trophy unlocked", grade_name(tr.grade));
        let (isz, pad) = (lh * 2.3, px * 0.6);
        let name = d.fit(&tr.name, sw as f32 * 0.42);
        let tw = d.text_w(&head).max(d.text_w(&name));
        let (pw, ph) = (pad + isz + pad + tw + pad * 1.4, isz + pad * 2.0);
        let slide = if age < 280.0 {
            let k = 1.0 - age / 280.0;
            k * k * (pw + px)
        } else {
            0.0
        };
        let alpha = if age > LIFE - 450.0 {
            (LIFE - age) / 450.0
        } else {
            1.0
        };
        let x1 = sw as f32 - px * 0.8 + slide;
        let (x0, y0) = (x1 - pw, px * 0.8);
        let a = (alpha * 255.0) as u32;
        d.rect(
            x0,
            y0,
            x1,
            y0 + ph,
            rgba(16, 18, 26, (alpha * 236.0) as u32),
        );
        d.rect(
            x0,
            y0,
            x0 + px * 0.16,
            y0 + ph,
            faded(grade_color(tr.grade), a),
        );
        if has_icon(s, tr.id) {
            let uv = d.trophy_uv(tr.id);
            d.quad(
                x0 + pad,
                y0 + pad,
                x0 + pad + isz,
                y0 + pad + isz,
                uv,
                rgba(255, 255, 255, a),
            );
        } else {
            d.rect(
                x0 + pad,
                y0 + pad,
                x0 + pad + isz,
                y0 + pad + isz,
                faded(grade_color(tr.grade), a),
            );
        }
        let tx = x0 + pad + isz + pad;
        let ty = y0 + pad + (isz - lh * 2.0) * 0.5;
        d.text(tx, ty, &head, faded(grade_color(tr.grade), a));
        d.text(tx, ty + lh, &name, rgba(240, 240, 245, a));
    });
}

/// The Trophies page, in the menu's content area [x0, x1) x [y, y1).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "pixel layout"
)]
pub fn draw_page(d: &mut Draw<'_>, x0: f32, x1: f32, mut y: f32, y1: f32, pad: f32) {
    let (px, lh) = (d.px(), d.line_h());
    // The menu's colours (host_ui/draw.rs).
    let (white, grey, accent) = (
        rgba(243, 234, 215, 255),
        rgba(169, 189, 187, 255),
        rgba(242, 163, 60, 255),
    );
    with(|s| {
        let n = s.t.len();
        if n == 0 {
            d.text(
                x0 + pad,
                y + lh * 0.5,
                "No trophy set: the disc's PS3_GAME\\TROPDIR is missing from the game folder.",
                grey,
            );
            return;
        }
        // The console's weights for the progress (platinum counts for none).
        const PTS: [usize; 5] = [0, 180, 90, 30, 15];
        let (mut got, mut all, mut gotg, mut pts, mut pts_all) =
            (0, [0usize; 5], [0usize; 5], 0, 0);
        for t in &s.t {
            let g = if (1..=4).contains(&t.grade) {
                t.grade as usize
            } else {
                0
            };
            let w = if g == 1 { 0 } else { PTS[g] };
            all[g] += 1;
            pts_all += w;
            if t.when != 0 {
                got += 1;
                gotg[g] += 1;
                pts += w;
            }
        }
        let pct = (pts * 100).checked_div(pts_all).unwrap_or(got * 100 / n);
        let b = format!("{got} of {n} unlocked   {pct}%");
        let bw = d.text_w(&b);
        let title = d.fit(&s.title, x1 - x0 - pad * 3.0 - bw);
        d.text(x0 + pad, y, &title, white);
        d.text(x1 - pad - bw, y, &b, accent);
        y += lh * 1.15;
        d.rect(x0 + pad, y, x1 - pad, y + px * 0.32, rgba(15, 46, 54, 255));
        d.rect(
            x0 + pad,
            y,
            x0 + pad + (x1 - x0 - pad * 2.0) * pct as f32 / 100.0,
            y + px * 0.32,
            accent,
        );
        y += px * 0.6;
        let mut gx = x0 + pad;
        for g in 1..=4 {
            let b = format!("{} {}/{}", grade_name(g as i32), gotg[g], all[g]);
            d.rect(
                gx,
                y + lh * 0.3,
                gx + px * 0.5,
                y + lh * 0.3 + px * 0.5,
                grade_color(g as i32),
            );
            d.text(gx + px * 0.8, y, &b, grey);
            gx += px * 0.8 + d.text_w(&b) + px * 1.6;
        }
        y += lh * 1.35;
        // The list.
        let (row_h, isz) = (lh * 2.25, lh * 2.25 - px * 0.45);
        let vis = (((y1 - y) / row_h) as usize).max(1);
        s.vis = vis;
        s.sel = s.sel.min(n - 1);
        s.top = s.top.min(s.sel);
        if s.sel >= s.top + vis {
            s.top = s.sel + 1 - vis;
        }
        s.top = s.top.min(n.saturating_sub(vis));
        for r in 0..vis.min(n - s.top) {
            let i = s.top + r;
            let t = s.t[i].clone();
            let ry = y + r as f32 * row_h;
            let locked = t.when == 0;
            let secret = locked && t.hidden && !s.show_hidden;
            if i == s.sel {
                d.rect(
                    x0 + pad * 0.5,
                    ry,
                    x1 - pad * 0.5 - px * 0.6,
                    ry + row_h - px * 0.1,
                    rgba(23, 69, 79, 255),
                );
            }
            icon(d, s, &t, x0 + pad, ry + px * 0.18, isz, locked, !secret);
            let (tx, right) = (x0 + pad + isz + px * 0.8, x1 - pad - px * 0.6);
            let gname = grade_name(t.grade);
            let gw = d.text_w(gname);
            let nm = d.fit(
                if secret { "Hidden trophy" } else { &t.name },
                right - tx - gw - px,
            );
            d.text(
                tx,
                ry + px * 0.12,
                &nm,
                if locked {
                    rgba(169, 189, 187, 255)
                } else {
                    white
                },
            );
            d.text(right - gw, ry + px * 0.12, gname, grade_color(t.grade));
            let when = if t.when > 1 {
                local_date(t.when)
            } else if locked {
                "Locked".into()
            } else {
                "Unlocked".into()
            };
            let ww = d.text_w(&when);
            let detail = if secret {
                "Its details show once it is unlocked."
            } else {
                &t.detail
            };
            let dt = d.fit(detail, right - tx - ww - px);
            d.text(tx, ry + px * 0.12 + lh, &dt, grey);
            d.text(
                right - ww,
                ry + px * 0.12 + lh,
                &when,
                if locked {
                    rgba(110, 110, 120, 255)
                } else {
                    accent
                },
            );
        }
        if n > vis {
            let (sx, h) = (x1 - pad * 0.5 - px * 0.35, y1 - y);
            d.rect(sx, y, sx + px * 0.25, y1, rgba(15, 46, 54, 255));
            d.rect(
                sx,
                y + h * s.top as f32 / n as f32,
                sx + px * 0.25,
                y + h * (s.top + vis) as f32 / n as f32,
                accent,
            );
        }
    });
}

/// Trophy `id`'s icon (RGBA8, `w` by `h`), scaled into the sheet's trophy cell and flattened
/// over the panel's colour.
pub fn set_icon(id: usize, px: &[u8], w: usize, h: usize) {
    let cols = host_sheet::W / TROPHY_CELL;
    let (cx, cy) = (
        (id % cols) * TROPHY_CELL,
        TROPHY_Y + (id / cols) * TROPHY_CELL,
    );
    if id >= MAX || w == 0 || h == 0 || px.len() < w * h * 4 || cy + TROPHY_CELL > host_sheet::H {
        return;
    }
    host_sheet::put(
        cx,
        cy,
        TROPHY_CELL,
        TROPHY_CELL,
        &px[..w * h * 4],
        w,
        h,
        Fill::Over([8, 26, 32]),
    );
    with(|s| s.has_icon[id] = true);
}

/// `int ph_tr_pending(void)`: [`notice_pending`].
#[unsafe(no_mangle)]
pub extern "C" fn ph_tr_pending() -> c_int {
    c_int::from(notice_pending())
}

/// `void ph_tr_move(int d)`: [`move_sel`].
#[unsafe(no_mangle)]
pub extern "C" fn ph_tr_move(d: c_int) {
    move_sel(d);
}

/// `void ph_tr_toggle_hidden(void)`: [`toggle_hidden`].
#[unsafe(no_mangle)]
pub extern "C" fn ph_tr_toggle_hidden() {
    toggle_hidden();
}

/// `int ph_tr_hidden_shown(void)`: [`hidden_shown`].
#[unsafe(no_mangle)]
pub extern "C" fn ph_tr_hidden_shown() -> c_int {
    c_int::from(hidden_shown())
}

/// `void ph_draw_trophy_popup(ui_out* o, int sw)`: [`draw_popup`].
///
/// # Safety
/// As `host_draw::with_out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ph_draw_trophy_popup(o: *mut COut, sw: c_int) {
    // SAFETY: as the caller promises.
    unsafe { with_out(o, |d| draw_popup(d, sw, Instant::now())) };
}

/// `void ph_draw_trophy_page(ui_out* o, float x0, float x1, float y, float y1, float pad)`:
/// [`draw_page`].
///
/// # Safety
/// As `host_draw::with_out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ph_draw_trophy_page(
    o: *mut COut,
    x0: f32,
    x1: f32,
    y: f32,
    y1: f32,
    pad: f32,
) {
    // SAFETY: as the caller promises.
    unsafe { with_out(o, |d| draw_page(d, x0, x1, y, y1, pad)) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_draw::Vtx;
    use crate::host_font::{Font, Glyph};
    use std::time::Duration;

    fn font() -> Font {
        Font {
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
        }
    }

    #[test]
    fn set_unlock_notice_and_page() {
        let list = (0..30)
            .map(|i| Trophy {
                id: i,
                grade: 1 + i % 4,
                name: format!("T{i}"),
                ..Trophy::default()
            })
            .collect();
        set("A game", list);
        unlocked(3, 0, true);
        unlocked(99, 5, true);
        assert!(notice_pending());
        assert_eq!(with(|s| s.t[3].when), 1, "unknown time reads as 1");
        let f = font();
        let mut v = vec![Vtx::default(); 20_000];
        let mut d = Draw {
            v: &mut v,
            n: 0,
            font: &f,
            aw: 1024.0,
            ah: 2000.0,
        };
        let t0 = Instant::now();
        draw_popup(&mut d, 1280, t0);
        assert!(d.n > 0);
        let n = d.n;
        draw_popup(&mut d, 1280, t0 + Duration::from_secs(6));
        assert_eq!(d.n, n, "gone after its time");
        assert!(!notice_pending());
        d.n = 0;
        draw_page(&mut d, 0.0, 1000.0, 0.0, 500.0, 10.0);
        let vis = with(|s| s.vis);
        assert!(vis > 1 && vis < 30, "{vis}");
        move_sel(1000);
        assert_eq!(with(|s| (s.sel, s.top)), (29, 30 - vis));
        assert_eq!(local_date(0).len(), 10);
        // A smaller set drops the notices queued for the old one (no stale index to draw).
        unlocked(25, 7, true);
        set(
            "A game",
            (0..10)
                .map(|id| Trophy {
                    id,
                    ..Trophy::default()
                })
                .collect(),
        );
        assert!(!notice_pending());
        draw_popup(&mut d, 1280, t0);
    }
}
