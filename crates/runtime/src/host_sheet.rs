//! The overlay's image sheet (`rsx_host_ui_sheet`): RGBA8, uploaded below the font atlas.
//! Save icons at the top (240 x 132 cells), trophy icons from y 800 (96 px cells), the touch
//! buttons' pictures from y 1376 (128 px cells). Ported from `libs/video/rsx_host_ui.c`.

use std::ffi::{c_int, c_uint};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// `RSX_UI_SHEET_W` x `RSX_UI_SHEET_H`.
pub const W: usize = 1024;
pub const H: usize = 800 + 6 * 96 + 2 * 128;
/// `RSX_UI_TROPHY_SHEET_Y`, `RSX_UI_TROPHY_CELL`.
pub const TROPHY_Y: usize = 800;
pub const TROPHY_CELL: usize = 96;
/// `RSX_UI_TOUCH_SHEET_Y`, `RSX_UI_TOUCH_CELL`.
pub const TOUCH_Y: usize = 800 + 6 * 96;
pub const TOUCH_CELL: usize = 128;

/// How a picture goes into its cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    /// Flattened over a panel colour: opaque.
    Over([u8; 3]),
    /// Kept with its alpha: each pixel the alpha-weighted average of the picture over it.
    Alpha,
}

struct Sheet {
    px: Vec<u8>,
    gen_: u32,
}

static SHEET: Mutex<Sheet> = Mutex::new(Sheet {
    px: Vec::new(),
    gen_: 1,
});

fn sheet() -> MutexGuard<'static, Sheet> {
    let mut s = SHEET.lock().unwrap_or_else(PoisonError::into_inner);
    if s.px.is_empty() {
        s.px = vec![0; W * H * 4];
    }
    s
}

/// `src` (RGBA8, `w` x `h`) box-filtered into the `cw` x `ch` cell at (`cx`, `cy`).
#[allow(clippy::too_many_arguments, reason = "a cell and a picture")]
pub fn put(cx: usize, cy: usize, cw: usize, ch: usize, src: &[u8], w: usize, h: usize, fill: Fill) {
    if w == 0 || h == 0 || src.len() < w * h * 4 || cx + cw > W || cy + ch > H {
        return;
    }
    let mut s = sheet();
    for y in 0..ch {
        let sy0 = y * h / ch;
        let sy1 = ((y + 1) * h / ch).max(sy0 + 1).min(h);
        for x in 0..cw {
            let sx0 = x * w / cw;
            let sx1 = ((x + 1) * w / cw).max(sx0 + 1).min(w);
            let (mut acc, mut wacc, mut alpha, mut cnt) = ([0u32; 4], [0u32; 3], 0u32, 0u32);
            for yy in sy0..sy1 {
                for p in src[(yy * w + sx0) * 4..(yy * w + sx1) * 4]
                    .as_chunks::<4>()
                    .0
                {
                    let a = u32::from(p[3]);
                    for c in 0..4 {
                        acc[c] += u32::from(p[c]);
                    }
                    for c in 0..3 {
                        wacc[c] += u32::from(p[c]) * a;
                    }
                    alpha += a;
                    cnt += 1;
                }
            }
            let at = ((cy + y) * W + cx + x) * 4;
            let d = &mut s.px[at..at + 4];
            let byte = |v: u32| u8::try_from(v.min(255)).unwrap_or(255);
            match fill {
                Fill::Over(bg) => {
                    let cnt = cnt.max(1);
                    let a = acc[3] / cnt;
                    for c in 0..3 {
                        d[c] = byte((acc[c] / cnt) * a / 255 + u32::from(bg[c]) * (255 - a) / 255);
                    }
                    d[3] = 255;
                }
                Fill::Alpha => {
                    for c in 0..3 {
                        d[c] = byte(wacc[c].checked_div(alpha).unwrap_or(0));
                    }
                    d[3] = byte(alpha.checked_div(cnt).unwrap_or(0));
                }
            }
        }
    }
    s.gen_ = s.gen_.wrapping_add(1);
}

/// `unsigned rsx_host_ui_sheet(unsigned char* out)`: copies the sheet into `out` (null: only
/// the generation); its generation, which changes whenever a picture goes in.
///
/// # Safety
/// `out` is null or `RSX_UI_SHEET_W * RSX_UI_SHEET_H * 4` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_host_ui_sheet(out: *mut u8) -> c_uint {
    let s = sheet();
    if !out.is_null() {
        // SAFETY: as the caller promises.
        unsafe { std::ptr::copy_nonoverlapping(s.px.as_ptr(), out, s.px.len()) };
    }
    s.gen_
}

/// `void ph_sheet_put(int cx, int cy, int cw, int ch, const unsigned char* px, int w, int h,
/// int alpha, int r, int g, int b)`: [`put`]; `alpha` 0 flattens over (r, g, b).
///
/// # Safety
/// `px` is null or `w * h * 4` readable bytes.
#[unsafe(no_mangle)]
#[allow(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "the C call"
)]
pub unsafe extern "C" fn ph_sheet_put(
    cx: c_int,
    cy: c_int,
    cw: c_int,
    ch: c_int,
    px: *const u8,
    w: c_int,
    h: c_int,
    alpha: c_int,
    r: c_int,
    g: c_int,
    b: c_int,
) {
    let us = |v: c_int| usize::try_from(v).ok();
    let (Some(cx), Some(cy), Some(cw), Some(ch), Some(w), Some(h)) =
        (us(cx), us(cy), us(cw), us(ch), us(w), us(h))
    else {
        return;
    };
    if px.is_null() {
        return;
    }
    let byte = |v: c_int| u8::try_from(v.clamp(0, 255)).unwrap_or(0);
    let fill = if alpha != 0 {
        Fill::Alpha
    } else {
        Fill::Over([byte(r), byte(g), byte(b)])
    };
    // SAFETY: as the caller promises.
    let src = unsafe { std::slice::from_raw_parts(px, w * h * 4) };
    put(cx, cy, cw, ch, src, w, h, fill);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_filter_and_blends() {
        // 2x2: red opaque, transparent, blue half, green opaque -> one 1x1 cell.
        let src = [255, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 128, 0, 255, 0, 255];
        let g0 = unsafe { rsx_host_ui_sheet(std::ptr::null_mut()) };
        put(0, TOUCH_Y, 1, 1, &src, 2, 2, Fill::Alpha);
        put(1, TOUCH_Y, 1, 1, &src, 2, 2, Fill::Over([16, 18, 26]));
        let s = sheet();
        assert_ne!(s.gen_, g0);
        let at = TOUCH_Y * W * 4;
        // alpha 638: red 255*255/638, green 255*255/638, blue 255*128/638; alpha 638/4.
        assert_eq!(&s.px[at..at + 4], &[101, 101, 51, 159]);
        // average (63, 63, 63, a 159): 63*159/255 + bg*(96)/255.
        assert_eq!(&s.px[at + 4..at + 8], &[45, 45, 48, 255]);
    }
}
