//! The overlay's vertices for a frame: the shader compile bar, the touch pictures, then the save
//! screen alone, or the message dialog, the FPS counter, the trophy notice and the notice at the
//! top over the game, or the Settings menu ([`super::draw`]).

use std::time::Instant;

use super::{TOUCH_UI, draw, is_open, note_scale, options, sdl, text};
use crate::host_draw::{Draw, Vtx};
use crate::host_font::Font;
use crate::host_sheet;

/// The host UI text's size for a screen height: 1/44 of it, on a touch screen 1/30.
pub(super) fn ui_px(sh: i32) -> i32 {
    if TOUCH_UI {
        ((sh + 15) / 30).clamp(14, 72)
    } else {
        ((sh + 22) / 44).clamp(12, 72)
    }
}

/// The atlas the overlay samples: the font's, with the image sheet below it.
#[must_use]
pub fn atlas_size(f: &Font) -> (i32, i32) {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "sheet constants"
    )]
    let (w, h) = (host_sheet::W as i32, host_sheet::H as i32);
    (f.atlas_w.max(w), f.atlas_h + h)
}

/// The overlay for an `sw` x `sh` target into `d`.
#[allow(clippy::cast_precision_loss, reason = "pixel layout")]
pub fn build(d: &mut Draw<'_>, sw: i32, sh: i32) {
    let opt = options();
    let (swf, shf) = (sw as f32, sh as f32);
    let now = Instant::now();
    // A touch screen: its prompts name buttons, never keys.
    let touch = cfg!(any(target_os = "android", target_os = "ios"));
    crate::host_overlays::draw_prewarm(d, sw, sh, now, touch);
    crate::host_overlays::draw_touch_icons(d, sw, sh);
    if crate::host_saves::active() {
        crate::host_saves::draw(d, sw, sh, now, touch);
        note_scale();
        return;
    }
    if !is_open() {
        crate::photo::draw::panel(d, sw, sh);
        // First: the FPS counter and the notices stay on top.
        crate::host_overlays::draw_dialog(d, sw, sh, opt.fps, touch);
        if crate::msg_dialog::asking() {
            note_scale();
        }
        if opt.fps != 0 {
            let n0 = d.n;
            d.fps_hud(opt.fps);
            // Clear of the screen's cutout and corners.
            let (ix, iy) = crate::screen::safe_inset();
            if ix != 0.0 || iy != 0.0 {
                for v in &mut d.v[n0..d.n] {
                    v.x += ix * swf;
                    v.y += iy * shf;
                }
            }
        }
        crate::host_trophies::draw_popup(d, sw, now);
        crate::host_overlays::draw_note(d, sw, now);
        return;
    }

    draw::menu(d, (swf, shf), TOUCH_UI);
    note_scale();
    crate::host_trophies::draw_popup(d, sw, now);
    crate::host_overlays::draw_note(d, sw, now);
}

/// Makes `f` the font for an `sw` x `sh` target. Whether it changed.
#[allow(clippy::cast_precision_loss, reason = "a screen's size")]
pub fn fit(f: &mut Font, sw: i32, sh: i32) -> bool {
    if !sdl::present() {
        return false;
    }
    let new = f.fit(ui_px(sh));
    if !is_open() && !text::wanted() {
        return new;
    }
    text::install(f, draw::letter_size((sw as f32, sh as f32), TOUCH_UI)) || new
}

/// [`build`] with `font`, from [`fit`] for the same target; how many vertices of `v` it wrote.
#[allow(clippy::cast_precision_loss, reason = "atlas sizes")]
pub fn vertices(font: &Font, sw: i32, sh: i32, v: &mut [Vtx]) -> usize {
    if font.pixels.is_empty() || sw <= 0 || sh <= 0 || !sdl::present() {
        return 0;
    }
    let (aw, ah) = atlas_size(font);
    let mut d = Draw {
        v,
        n: 0,
        font,
        aw: aw as f32,
        ah: ah as f32,
    };
    build(&mut d, sw, sh);
    d.n
}
