//! The overlay's vertices for a frame: the shader compile bar, the touch pictures, then the save
//! screen alone, or the message dialog, the FPS counter, the trophy notice and the notice at the
//! top over the game, or the Settings menu ([`super::draw`]).

use std::ffi::c_int;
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
        crate::host_saves::draw(d, sw, sh, now);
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

/// `int rsx_host_ui_font_for(rsx_ui_font* f, int sw, int sh)`: the font for an `sw` x `sh`
/// target.
///
/// # Safety
/// As `host_font::ph_font_build`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_host_ui_font_for(f: *mut Font, sw: c_int, sh: c_int) -> c_int {
    if !sdl::present() {
        return 0;
    }
    // SAFETY: as the caller promises.
    let new = unsafe { crate::host_font::ph_font_build(f, ui_px(sh)) };
    // SAFETY: as the caller promises.
    let Some(f) = (unsafe { f.as_mut() }).filter(|_| is_open() || text::wanted()) else {
        return new;
    };
    #[allow(clippy::cast_precision_loss, reason = "a screen's size")]
    let size = draw::letter_size((sw as f32, sh as f32), TOUCH_UI);
    new | c_int::from(text::install(f, size))
}

/// `void rsx_host_ui_atlas_size(const rsx_ui_font* f, int* w, int* h)`: [`atlas_size`].
///
/// # Safety
/// `f` points at a font; `w` and `h` are null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_host_ui_atlas_size(f: *const Font, w: *mut c_int, h: *mut c_int) {
    // SAFETY: as the caller promises.
    let Some(f) = (unsafe { f.as_ref() }) else {
        return;
    };
    let (aw, ah) = if sdl::present() {
        atlas_size(f)
    } else {
        (f.atlas_w, f.atlas_h)
    };
    // SAFETY: as the caller promises.
    unsafe {
        if let Some(p) = w.as_mut() {
            *p = aw;
        }
        if let Some(p) = h.as_mut() {
            *p = ah;
        }
    }
}

/// `int rsx_host_ui_build(const rsx_ui_font* f, int sw, int sh, rsx_ui_vtx* out, int cap)`:
/// [`build`]; how many vertices it wrote.
///
/// # Safety
/// `f` is null or a built font; `out` is null or `cap` writable vertices.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_host_ui_build(
    f: *const Font,
    sw: c_int,
    sh: c_int,
    out: *mut Vtx,
    cap: c_int,
) -> c_int {
    // SAFETY: as the caller promises.
    let Some(font) = (unsafe { f.as_ref() }) else {
        return 0;
    };
    if font.pixels.is_null() || sw <= 0 || sh <= 0 || out.is_null() || cap <= 0 || !sdl::present() {
        return 0;
    }
    let (aw, ah) = atlas_size(font);
    // SAFETY: `out` holds `cap` vertices.
    let v = unsafe { std::slice::from_raw_parts_mut(out, usize::try_from(cap).unwrap_or(0)) };
    #[allow(clippy::cast_precision_loss, reason = "atlas sizes")]
    let mut d = Draw {
        v,
        n: 0,
        font,
        aw: aw as f32,
        ah: ah as f32,
    };
    build(&mut d, sw, sh);
    c_int::try_from(d.n).unwrap_or(cap)
}
