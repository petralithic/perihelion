//! The host UI's smaller overlays, drawn over the game outside the Settings menu: the notice
//! at the top (`rsx_host_ui_note`, the display and pacing hints), the shader compile's
//! progress bar, the message dialog and the Saves page's drawing, and the touch buttons'
//! pictures. Ported from `libs/video/rsx_host_ui.c` (`s_note`, `note_popup`, `prewarm_bar`,
//! `md_build`, `sy_page`, `touch_icons`).

use std::ffi::{CStr, c_char, c_int};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use crate::host_draw::{COut, Draw, rgba, with_out};
use crate::host_present::Notice;
use crate::host_sheet::{self, Fill, TOUCH_CELL, TOUCH_Y};
use crate::prewarm::Phase;
use crate::touch;

// ---------------------------------------------------------------------------------------------
// The notice

struct Shown {
    n: Notice,
    /// When it was first drawn (its time runs from there).
    t0: Option<Instant>,
}

static NOTE: Mutex<Option<Shown>> = Mutex::new(None);

/// Shows `n` at the top of the screen, replacing one showing.
pub fn show(n: Notice) {
    *NOTE.lock().unwrap_or_else(PoisonError::into_inner) = Some(Shown { n, t0: None });
}

/// A notice is showing.
#[must_use]
pub fn note_on() -> bool {
    NOTE.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .is_some()
}

/// How long a notice takes to fade out.
const FADE_MS: u64 = 300;

/// The opacity of the notice's box and its words, `left` ms before it goes. The box goes ahead of
/// the words: fading together, both reach the same grey over a bright sky and the box looks empty.
#[allow(clippy::cast_precision_loss, reason = "at most FADE_MS")]
fn fade(left: u64) -> (f32, f32) {
    let words = left.min(FADE_MS) as f32 / FADE_MS as f32;
    (words * words * words, words)
}

/// The notice: top centre (the FPS counter takes the left, trophies the right); 12 s, or 4 s
/// for a one-line note, fading over its last [`FADE_MS`].
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "pixel layout"
)]
pub fn draw_note(d: &mut Draw<'_>, sw: i32, now: Instant) {
    let mut g = NOTE.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(s) = g.as_mut() else { return };
    let t0 = *s.t0.get_or_insert(now);
    let one = s.n.l1.is_empty() && s.n.l2.is_empty();
    let age = now.saturating_duration_since(t0).as_millis() as u64;
    let life = if one { 4000 } else { 12000 };
    if age >= life {
        *g = None;
        return;
    }
    let (px, lh) = (d.px(), d.line_h());
    let (pad, maxw) = (px * 0.6, sw as f32 * 0.6);
    let (l1, l2) = (d.fit(&s.n.l1, maxw), d.fit(&s.n.l2, maxw));
    let tw = d.text_w(&s.n.head).max(d.text_w(&l1)).max(d.text_w(&l2));
    let pw = pad * 2.4 + tw;
    let ph = lh * if one { 1.0 } else { 3.0 } + pad * 2.0;
    let (back, words) = fade(life - age);
    let a = (words * 255.0) as u32;
    let (x0, y0) = ((sw as f32 - pw) * 0.5, px * 0.8);
    d.rect(
        x0,
        y0,
        x0 + pw,
        y0 + ph,
        rgba(16, 18, 26, (back * 236.0) as u32),
    );
    d.rect(x0, y0, x0 + px * 0.16, y0 + ph, rgba(242, 140, 40, a));
    d.text(x0 + pad * 1.4, y0 + pad, &s.n.head, rgba(242, 140, 40, a));
    d.text(x0 + pad * 1.4, y0 + pad + lh, &l1, rgba(240, 240, 245, a));
    d.text(
        x0 + pad * 1.4,
        y0 + pad + lh * 2.0,
        &l2,
        rgba(200, 200, 210, a),
    );
}

/// `void rsx_host_ui_note(const char* line)`: a one-line notice for a few seconds; it
/// replaces one showing. Any thread; the text is copied.
///
/// # Safety
/// `line` is null or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_host_ui_note(line: *const c_char) {
    if line.is_null() {
        return;
    }
    // SAFETY: as the caller promises.
    let head = unsafe { CStr::from_ptr(line) }
        .to_string_lossy()
        .into_owned();
    show(Notice {
        head,
        l1: String::new(),
        l2: String::new(),
    });
}

/// `int ph_note_on(void)`: [`note_on`].
#[unsafe(no_mangle)]
pub extern "C" fn ph_note_on() -> c_int {
    c_int::from(note_on())
}

// ---------------------------------------------------------------------------------------------
// The shader compile's progress bar

static PREWARM_END: Mutex<Option<Instant>> = Mutex::new(None);
static PREWARM_SHOWN: OnceLock<Instant> = OnceLock::new();

/// Whether the compile's bar shows, by its [`Phase`]: while it runs and for 4 s after it ends
/// (`end`: when it was first seen ended), never when there was nothing to compile.
fn bar_shows(phase: c_int, end: &mut Option<Instant>, now: Instant) -> bool {
    if phase == Phase::Running as c_int {
        *end = None;
        return true;
    }
    (phase == Phase::Done as c_int || phase == Phase::Skipped as c_int)
        && now.saturating_duration_since(*end.get_or_insert(now)) <= Duration::from_secs(4)
}

/// The compile's bar is on screen: the host UI must be drawn even with nothing else to show.
#[must_use]
pub fn prewarm_on() -> bool {
    // SAFETY: null outputs.
    let ph = unsafe {
        crate::prewarm::ffi::phl_prewarm_progress(std::ptr::null_mut(), std::ptr::null_mut(), 0)
    };
    let mut end = PREWARM_END.lock().unwrap_or_else(PoisonError::into_inner);
    bar_shows(ph, &mut end, Instant::now())
}

/// The light that runs along the bar while it works, its ends as shares of the bar. One slow
/// shader can hold the count still for many seconds; this keeps saying that work goes on.
fn sweep(shown: Duration) -> (f32, f32) {
    const WIDE: f32 = 0.12;
    let at = (shown.as_secs_f32() / 1.6).fract() * (1.0 + WIDE);
    ((at - WIDE).max(0.0), at.min(1.0))
}

/// The up-front shader compile's progress bar, along the bottom while it runs and for 4 s
/// after it ends.
#[allow(clippy::cast_precision_loss, reason = "pixel layout")]
pub fn draw_prewarm(d: &mut Draw<'_>, sw: i32, sh: i32, now: Instant, touch: bool) {
    let mut fr = 0.0f32;
    let mut t = [0 as c_char; 160];
    // SAFETY: a float and a buffer of its length.
    let ph =
        unsafe { crate::prewarm::ffi::phl_prewarm_progress(&raw mut fr, t.as_mut_ptr(), t.len()) };
    {
        let mut end = PREWARM_END.lock().unwrap_or_else(PoisonError::into_inner);
        if !bar_shows(ph, &mut end, now) {
            return;
        }
    }
    // SAFETY: NUL-terminated by phl_prewarm_progress.
    let t = unsafe { CStr::from_ptr(t.as_ptr()) }.to_string_lossy();
    let (px, lh) = (d.px(), d.line_h());
    // While it runs, why the player waits and how to skip go under the first line.
    let why: &[&str] = if ph == 1 {
        &crate::prewarm::why(touch)
    } else {
        &[]
    };
    let widest = why.iter().map(|l| d.text_w(l)).fold(d.text_w(&t), f32::max);
    let w = (sw as f32 * 0.5)
        .max(widest)
        .min((sw as f32 - px * 2.0).max(1.0));
    let y1 = sh as f32 - lh * 1.2;
    let (x0, y0) = ((sw as f32 - w) * 0.5, y1 - px * 0.6);
    let top = y0 - lh * (1.3 + why.len() as f32);
    d.rect(
        x0 - px,
        top - lh * 0.3,
        x0 + w + px,
        y1 + px * 0.6,
        rgba(0, 0, 0, 170),
    );
    d.rect(x0, y0, x0 + w, y1, rgba(255, 255, 255, 50));
    d.rect(x0, y0, x0 + w * fr, y1, rgba(255, 200, 60, 230));
    if ph == 1 {
        let (a, b) = sweep(now.saturating_duration_since(*PREWARM_SHOWN.get_or_init(|| now)));
        d.rect(x0 + w * a, y0, x0 + w * b, y1, rgba(255, 255, 255, 110));
    }
    d.text(x0, top, &t, rgba(255, 255, 255, 235));
    for (i, l) in why.iter().enumerate() {
        d.text(x0, top + lh * (i as f32 + 1.0), l, rgba(255, 255, 255, 190));
    }
}

// ---------------------------------------------------------------------------------------------
// The message dialog and the Saves page

/// The message dialog (`rsx_host_ui_msg_open`), laid out by `msg_dialog` in the band below
/// the notices and, when on, the FPS counter (`fps_mode` 1: the full one); drawn before them,
/// so nothing it adds covers either. `touch`: a touch screen, whose footer says to tap.
#[allow(clippy::cast_precision_loss, reason = "pixel layout")]
pub fn draw_dialog(d: &mut Draw<'_>, sw: i32, sh: i32, fps_mode: i32, touch: bool) {
    if !crate::msg_dialog::shown() {
        return;
    }
    let adv = d.advances();
    let f = crate::msg_dialog::Font {
        adv: &adv,
        px: d.px(),
        line_h: d.line_h(),
    };
    let ops = crate::msg_dialog::layout(&f, sw as f32, sh as f32, fps_mode == 1, touch);
    d.ops(&ops);
}

/// The Saves page in the menu's content area `[x0, x1) x [y, y1)` (`saves_page` lays it out).
pub fn draw_sync_page(d: &mut Draw<'_>, x0: f32, x1: f32, y: f32, y1: f32) {
    let adv = d.advances();
    let f = crate::msg_dialog::Font {
        adv: &adv,
        px: d.px(),
        line_h: d.line_h(),
    };
    let ops = crate::saves_page::page().layout(&f, x0, x1, y, y1);
    d.ops(&ops);
}

// ---------------------------------------------------------------------------------------------
// The touch buttons' pictures

/// `TC_ICON_COUNT` (touch_controls.h).
const ICONS: usize = 12;
static ICON_SET: [AtomicBool; ICONS] = [const { AtomicBool::new(false) }; ICONS];

/// Touch button picture `icon` (`TC_ICON_*`): kept with its alpha in its sheet cell.
pub fn set_touch_icon(icon: usize, px: &[u8], w: usize, h: usize) {
    let cols = host_sheet::W / TOUCH_CELL;
    let (cx, cy) = (
        (icon % cols) * TOUCH_CELL,
        TOUCH_Y + (icon / cols) * TOUCH_CELL,
    );
    if icon >= ICONS || cy + TOUCH_CELL > host_sheet::H {
        return;
    }
    host_sheet::put(cx, cy, TOUCH_CELL, TOUCH_CELL, px, w, h, Fill::Alpha);
    ICON_SET[icon].store(true, Ordering::Release);
}

/// The touch controls are up and every picture is in: the host UI draws them.
#[must_use]
pub fn touch_icons_shown() -> bool {
    touch_icons_ready() && touch::active().is_some()
}

/// Every touch button picture is in.
#[must_use]
pub fn touch_icons_ready() -> bool {
    ICON_SET.iter().all(|s| s.load(Ordering::Acquire))
}

/// A touch button with a picture: the picture, its centre, half size and whether pressed.
type OnScreen = (usize, f32, f32, f32, bool);

/// The touch buttons on screen now: each picture, centre, half size and whether it is
/// pressed, and the overlay's opacity. None when the controls are off or pictures missing.
#[allow(clippy::cast_precision_loss, reason = "pixel layout")]
fn touch_buttons(sw: i32, sh: i32) -> Option<(Vec<OnScreen>, f32)> {
    let controls = touch::active().filter(|_| touch_icons_ready())?;
    let held = controls.held().buttons;
    let fr = controls.frame();
    let (fx, fy) = (fr[0] * sw as f32, fr[1] * sh as f32);
    let (fw, fh) = ((fr[2] - fr[0]) * sw as f32, (fr[3] - fr[1]) * sh as f32);
    let out = controls
        .layout()
        .iter()
        .enumerate()
        .filter_map(|(i, k)| {
            let icon = controls.icon(i)?;
            if k.r.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                return None;
            }
            let on = i < 32 && (held >> i) & 1 != 0;
            // The pictures fill the middle 3/4 of their cell. At 1.15 of the button's radius
            // the corners of the square ones (L2, R2) stay inside the circle a tap counts in
            // (1.25 radii), and the round ones are about the button's size. A pressed button
            // shrinks a little, as if pushed in.
            let half = k.r * fh * 1.15 * if on { 0.9 } else { 1.0 };
            Some((icon, fx + k.x * fw, fy + k.y * fh, half, on))
        })
        .collect();
    Some((out, controls.opacity()))
}

/// The touch buttons that have pictures, under everything else of the host UI (the overlay
/// draws the rest of the controls into the frame before this).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "pixel layout"
)]
pub fn draw_touch_icons(d: &mut Draw<'_>, sw: i32, sh: i32) {
    let Some((keys, op)) = touch_buttons(sw, sh) else {
        return;
    };
    let cols = host_sheet::W / TOUCH_CELL;
    let c = TOUCH_CELL as f32;
    for (icon, cx, cy, half, on) in keys {
        let ax = ((icon % cols) * TOUCH_CELL) as f32;
        let ay = d.font.atlas_h as f32 + (TOUCH_Y + (icon / cols) * TOUCH_CELL) as f32;
        let a = ((if on { 1.0 } else { 0.8 }) * op * 255.0 + 0.5) as u32;
        let uv = [
            (ax + 0.5) / d.aw,
            (ay + 0.5) / d.ah,
            (ax + c - 0.5) / d.aw,
            (ay + c - 0.5) / d.ah,
        ];
        d.quad(
            cx - half,
            cy - half,
            cx + half,
            cy + half,
            uv,
            rgba(255, 255, 255, a.min(255)),
        );
    }
}

/// `void rsx_host_ui_touch_icon(int icon, const unsigned char* px, int w, int h)`:
/// [`set_touch_icon`].
///
/// # Safety
/// `px` is null or `w * h * 4` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_host_ui_touch_icon(icon: c_int, px: *const u8, w: c_int, h: c_int) {
    let (Ok(icon), Ok(w), Ok(h)) = (
        usize::try_from(icon),
        usize::try_from(w),
        usize::try_from(h),
    ) else {
        return;
    };
    if px.is_null() || w == 0 || h == 0 {
        return;
    }
    // SAFETY: as the caller promises.
    set_touch_icon(
        icon,
        unsafe { std::slice::from_raw_parts(px, w * h * 4) },
        w,
        h,
    );
}

/// `int rsx_host_ui_touch_icons_ready(void)`: [`touch_icons_ready`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_touch_icons_ready() -> c_int {
    c_int::from(touch_icons_ready())
}

// ---------------------------------------------------------------------------------------------
// The C build's calls

/// `void ph_draw_touch_icons(ui_out* o, int sw, int sh)`: [`draw_touch_icons`].
///
/// # Safety
/// As `host_draw::with_out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ph_draw_touch_icons(o: *mut COut, sw: c_int, sh: c_int) {
    // SAFETY: as the caller promises.
    unsafe { with_out(o, |d| draw_touch_icons(d, sw, sh)) };
}

/// `void ph_draw_dialog(ui_out* o, int sw, int sh, int fps_mode, int touch)`: [`draw_dialog`].
///
/// # Safety
/// As `host_draw::with_out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ph_draw_dialog(
    o: *mut COut,
    sw: c_int,
    sh: c_int,
    fps_mode: c_int,
    touch: c_int,
) {
    // SAFETY: as the caller promises.
    unsafe { with_out(o, |d| draw_dialog(d, sw, sh, fps_mode, touch != 0)) };
}

/// `void ph_draw_note(ui_out* o, int sw)`: [`draw_note`].
///
/// # Safety
/// As `host_draw::with_out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ph_draw_note(o: *mut COut, sw: c_int) {
    // SAFETY: as the caller promises.
    unsafe { with_out(o, |d| draw_note(d, sw, Instant::now())) };
}

/// `void ph_draw_sync_page(ui_out* o, float x0, float x1, float y, float y1)`:
/// [`draw_sync_page`].
///
/// # Safety
/// As `host_draw::with_out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ph_draw_sync_page(o: *mut COut, x0: f32, x1: f32, y: f32, y1: f32) {
    // SAFETY: as the caller promises.
    unsafe { with_out(o, |d| draw_sync_page(d, x0, x1, y, y1)) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_draw::Vtx;
    use crate::host_font::{Font, Glyph};

    /// The bar shows by itself while shaders compile, with no counter or notice up, then for 4 s.
    #[test]
    fn the_compile_bar_shows_while_it_runs() {
        let (t, mut end) = (Instant::now(), None);
        let at = |s| t + Duration::from_secs(s);
        assert!(!bar_shows(Phase::Idle as c_int, &mut end, t));
        assert!(!bar_shows(Phase::Nothing as c_int, &mut end, t));
        assert!(bar_shows(Phase::Running as c_int, &mut end, t));
        assert!(bar_shows(Phase::Running as c_int, &mut end, at(60)));
        for ended in [Phase::Done, Phase::Skipped] {
            let mut end = None;
            assert!(bar_shows(ended as c_int, &mut end, at(61)));
            assert!(bar_shows(ended as c_int, &mut end, at(64)));
            assert!(!bar_shows(ended as c_int, &mut end, at(66)));
        }
    }

    /// The bar never looks stuck: its light moves between any two pictures a quarter second
    /// apart, and stays on the bar.
    #[test]
    fn the_compile_bar_keeps_moving() {
        for ms in (0..10_000).step_by(16) {
            let (a, b) = sweep(Duration::from_millis(ms));
            assert!(
                (0.0..=1.0).contains(&a) && a <= b && b <= 1.0,
                "{ms} ms: {a} {b}"
            );
            assert_ne!((a, b), sweep(Duration::from_millis(ms + 250)), "{ms} ms");
        }
    }

    #[test]
    fn a_fading_note_never_looks_empty() {
        assert_eq!(fade(4000), (1.0, 1.0));
        assert_eq!(fade(0), (0.0, 0.0));
        // Orange words against the box behind them, over a bright sky: as the eye weighs them,
        // the words stay the more visible of the two in the last half of the fade.
        for left in 1..FADE_MS / 2 {
            let (back, words) = fade(left);
            assert!(
                back * 236.0 / 255.0 <= words * 0.25 + 1e-6,
                "{left} ms left"
            );
        }
    }

    #[test]
    fn note_lives_and_fades() {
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
        let mut v = vec![Vtx::default(); 4000];
        let mut d = Draw {
            v: &mut v,
            n: 0,
            font: &f,
            aw: 1024.0,
            ah: 2000.0,
        };
        show(Notice {
            head: "Cooling: 45 fps".into(),
            l1: String::new(),
            l2: String::new(),
        });
        assert!(note_on());
        let t0 = Instant::now();
        draw_note(&mut d, 1280, t0);
        assert!(d.n > 0, "drawn");
        let n = d.n;
        draw_note(&mut d, 1280, t0 + Duration::from_millis(3900));
        assert!(d.n > n, "a one-line note still shows at 3.9 s");
        draw_note(&mut d, 1280, t0 + Duration::from_secs(4));
        assert!(!note_on(), "and is gone at 4 s");
    }

    #[test]
    fn touch_icons_need_all_twelve() {
        let px = vec![255u8; 8 * 8 * 4];
        for i in 0..ICONS - 1 {
            set_touch_icon(i, &px, 8, 8);
        }
        assert!(!touch_icons_ready());
        set_touch_icon(ICONS, &px, 8, 8);
        assert!(!touch_icons_ready(), "out of range is ignored");
        set_touch_icon(ICONS - 1, &px, 8, 8);
        assert!(touch_icons_ready());
    }
}
