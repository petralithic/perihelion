//! cellFontFT (`cellFontFT.c`): the FreeType-flavoured font interface.
//!
//! There is no rasterizer behind it. Fonts open without reading their data, metrics are proportions of the font size,
//! and glyphs are blank bitmaps of the size those proportions give.

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{CELL_OK, err, guest};
use std::sync::{Mutex, MutexGuard, PoisonError};

const NOT_INIT: i32 = err(0x8054_0001);
const ALREADY: i32 = err(0x8054_0002);
const INVALID: i32 = err(0x8054_0003);
const NO_MEMORY: i32 = err(0x8054_0006);

const FONTS: usize = 16;
/// The guest `CellFontFT`: handle, type, scale and four reserved words.
const FONT_BYTES: u32 = 28;

struct State {
    on: bool,
    /// The point size of each open font.
    fonts: [Option<f32>; FONTS],
}

static STATE: Mutex<State> = Mutex::new(State {
    on: false,
    fonts: [None; FONTS],
});

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

impl State {
    /// The slot of the font whose `CellFontFT` is at `ea`.
    fn slot(&self, ea: u32) -> Option<usize> {
        let h = usize::try_from(guest::r32(ea)).ok()?;
        self.fonts.get(h)?.map(|_| h)
    }

    fn open(&mut self, font: u32, kind: u32) -> i32 {
        let Some(h) = self.fonts.iter().position(Option::is_none) else {
            return NO_MEMORY;
        };
        self.fonts[h] = Some(16.0);
        guest::zero(font, FONT_BYTES);
        #[allow(clippy::cast_possible_truncation, reason = "one of sixteen slots")]
        guest::w32(font, h as u32);
        guest::w32(font + 4, kind);
        guest::wf32(font + 8, 1.0);
        CELL_OK
    }

    /// The size of the open font at `font`, after the checks every query makes.
    fn size(&self, font: u32, out: u32) -> Result<f32, i32> {
        if font == 0 || out == 0 {
            return Err(INVALID);
        }
        if !self.on {
            return Err(NOT_INIT);
        }
        self.slot(font).and_then(|h| self.fonts[h]).ok_or(INVALID)
    }
}

pub fn cellFontFTInit(_config: u32, lib: u32) -> i32 {
    println!("[cellFontFT] Init()");
    let mut s = state();
    if s.on {
        return ALREADY;
    }
    s.fonts = [None; FONTS];
    s.on = true;
    if lib != 0 {
        guest::w32(lib, 1);
    }
    CELL_OK
}

pub fn cellFontFTEnd(_lib: u32) -> i32 {
    println!("[cellFontFT] End()");
    let mut s = state();
    s.fonts = [None; FONTS];
    s.on = false;
    CELL_OK
}

pub fn cellFontFTOpenFontFile(_lib: u32, path: u32, _index: u32, font: u32) -> i32 {
    let name = (path != 0).then(|| String::from_utf8_lossy(&guest::cstr(path, 1024)).into_owned());
    println!(
        "[cellFontFT] OpenFontFile({})",
        name.as_deref().unwrap_or("(null)")
    );
    let mut s = state();
    if !s.on {
        return NOT_INIT;
    }
    if path == 0 || font == 0 {
        return INVALID;
    }
    s.open(font, 1)
}

pub fn cellFontFTOpenFontMemory(_lib: u32, data: u32, size: u32, _index: u32, font: u32) -> i32 {
    println!("[cellFontFT] OpenFontMemory(size={size})");
    let mut s = state();
    if !s.on {
        return NOT_INIT;
    }
    if data == 0 || font == 0 {
        return INVALID;
    }
    s.open(font, 2)
}

pub fn cellFontFTCloseFont(font: u32) -> i32 {
    let mut s = state();
    match s.size(font, 1) {
        Ok(_) => {
            if let Some(h) = s.slot(font) {
                s.fonts[h] = None;
            }
            guest::zero(font, FONT_BYTES);
            CELL_OK
        }
        Err(e) => e,
    }
}

pub fn cellFontFTSetFontSize(font: u32, size: f32) -> i32 {
    let mut s = state();
    match s.size(font, 1) {
        Ok(_) => {
            if let Some(h) = s.slot(font) {
                s.fonts[h] = Some(size);
            }
            guest::wf32(font + 8, size / 16.0);
            CELL_OK
        }
        Err(e) => e,
    }
}

/// Ascender, descender, line height and maximum advance as proportions of the size.
pub fn cellFontFTGetFontMetrics(font: u32, metrics: u32) -> i32 {
    let size = state().size(font, metrics);
    match size {
        Ok(size) => {
            for (o, k) in (0..).step_by(4).zip([0.8, -0.2, 1.2, 0.6]) {
                guest::wf32(metrics + o, size * k);
            }
            CELL_OK
        }
        Err(e) => e,
    }
}

/// The same proportions for every character.
pub fn cellFontFTGetGlyphMetrics(font: u32, _code: u32, metrics: u32) -> i32 {
    let size = state().size(font, metrics);
    match size {
        Ok(size) => {
            let k = [0.5, 0.8, 0.0, 0.8, 0.6, -0.25, 0.1, 1.2];
            for (o, k) in (0..).step_by(4).zip(k) {
                guest::wf32(metrics + o, size * k);
            }
            CELL_OK
        }
        Err(e) => e,
    }
}

/// A blank 8-bit glyph of half the size by four fifths; clears the title's buffer if it gave
/// one.
pub fn cellFontFTRenderGlyph(font: u32, _code: u32, image: u32) -> i32 {
    let size = state().size(font, image);
    match size {
        Ok(size) => {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "the C's float-to-int"
            )]
            let (w, h) = (((size * 0.5) as u32).max(1), ((size * 0.8) as u32).max(1));
            guest::w32(image + 4, w);
            guest::w32(image + 8, h);
            guest::w32(image + 12, w);
            guest::w32(image + 16, 0);
            let buffer = guest::r32(image);
            if buffer != 0 {
                guest::zero(buffer, w.wrapping_mul(h));
            }
            CELL_OK
        }
        Err(e) => e,
    }
}

/// The character code itself: no `cmap` behind this interface.
pub fn cellFontFTGetCharGlyphCode(_font: u32, code: u32, glyph: u32) -> i32 {
    if glyph == 0 {
        return INVALID;
    }
    guest::w32(glyph, code);
    CELL_OK
}

/// No kerning.
pub fn cellFontFTGetKerning(_font: u32, _left: u32, _right: u32, x: u32, y: u32) -> i32 {
    for p in [x, y] {
        if p != 0 {
            guest::wf32(p, 0.0);
        }
    }
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fonts_answer_in_proportion_to_their_size() {
        crate::hle::guest::reset();
        let _ = cellFontFTEnd(0);
        assert_eq!(cellFontFTOpenFontMemory(0, 1, 1, 0, 0x100), NOT_INIT);
        assert_eq!(cellFontFTInit(0, 0x10), CELL_OK);
        assert_eq!(guest::r32(0x10), 1);
        assert_eq!(cellFontFTOpenFontMemory(0, 1, 1, 0, 0x100), CELL_OK);
        assert_eq!(guest::r32(0x104), 2);
        assert_eq!(cellFontFTSetFontSize(0x100, 32.0), CELL_OK);
        assert_eq!(guest::r32(0x108), 2.0f32.to_bits());
        assert_eq!(cellFontFTGetFontMetrics(0x100, 0x200), CELL_OK);
        assert_eq!(guest::r32(0x208), (32.0f32 * 1.2).to_bits());
        guest::w32(0x300, 0x400);
        guest::write(0x400, &[0xAA; 16 * 25 + 1]);
        assert_eq!(cellFontFTRenderGlyph(0x100, 65, 0x300), CELL_OK);
        assert_eq!((guest::r32(0x304), guest::r32(0x308)), (16, 25));
        assert_eq!(guest::read(0x400, 16 * 25 + 1)[16 * 25 - 1..], [0, 0xAA]);
        assert_eq!(cellFontFTCloseFont(0x100), CELL_OK);
        assert_eq!(cellFontFTCloseFont(0x100), INVALID, "closed");
        assert_eq!(cellFontFTEnd(0), CELL_OK);
    }
}
