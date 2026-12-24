//! cellFont (`cellFont.c`): fonts the title opens from a file, from its own memory or from the
//! system font sets, the per-font pixel scale, and glyph metrics and rendering into a surface
//! the title owns.
//!
//! The system font sets aren't available, so a font opened from one has no face and answers
//! with metrics scaled from its pixel size and empty glyphs, as the C did.
//!
//! Changes from the C:
//! - Float arguments (`SetScalePixel`, the effect setters, `RenderCharGlyphImage`'s pen
//!   position) are read from f1 onward. The C was called through the integer adapter, so it
//!   read whatever the host's float registers held.
//! - `OpenFontFile` opens the guest path through the file layer's mounts. The C passed the
//!   guest path straight to the host's `fopen`.
//! - `OpenFontMemory` copies the font. The C kept a host pointer into the title's buffer.

#![allow(non_snake_case, reason = "the firmware's names")]

use super::face::Face;
use crate::hle::{CELL_OK, err, guest};
use std::sync::{Mutex, MutexGuard, PoisonError};

const INVALID: i32 = err(0x8054_0002);
const UNINIT: i32 = err(0x8054_0003);
const ALREADY: i32 = err(0x8054_0004);
const NO_MEMORY: i32 = err(0x8054_0005);
const OPEN_FAILED: i32 = err(0x8054_0007);
const ALREADY_BOUND: i32 = err(0x8054_0011);

const FONTS: usize = 8;
const RENDERERS: usize = 4;

/// Guest layouts, big-endian.
mod at {
    /// `CellFont`: handle, type, x and y scale.
    pub const HANDLE: u32 = 0;
    pub const TYPE: u32 = 4;
    pub const SCALE_X: u32 = 8;
    pub const SCALE_Y: u32 = 12;
    /// `CellFontRenderSurface` and `CellFontGlyphImage` share their first five words: buffer,
    /// bytes per row, bytes per pixel, width, height.
    pub const BUFFER: u32 = 0;
    pub const ROW_BYTES: u32 = 4;
    pub const PIXEL_BYTES: u32 = 8;
    pub const WIDTH: u32 = 12;
    pub const HEIGHT: u32 = 16;
}

struct Font {
    kind: u32,
    scale_x: f32,
    scale_y: f32,
    renderer: Option<u32>,
    face: Option<Face>,
}

impl Font {
    const fn new(kind: u32, face: Option<Face>) -> Self {
        Self {
            kind,
            scale_x: 1.0,
            scale_y: 1.0,
            renderer: None,
            face,
        }
    }
}

struct State {
    on: bool,
    fonts: [Option<Font>; FONTS],
    renderers: [bool; RENDERERS],
}

static STATE: Mutex<State> = Mutex::new(State {
    on: false,
    fonts: [const { None }; FONTS],
    renderers: [false; RENDERERS],
});

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

impl State {
    /// The slot of the font whose `CellFont` is at `ea`.
    fn slot(&self, ea: u32) -> Option<usize> {
        if ea == 0 {
            return None;
        }
        let h = usize::try_from(guest::r32(ea + at::HANDLE)).ok()?;
        self.fonts.get(h)?.as_ref().map(|_| h)
    }

    fn font(&mut self, ea: u32) -> Option<&mut Font> {
        let h = self.slot(ea)?;
        self.fonts[h].as_mut()
    }

    /// Opens `font` in the first free slot and writes its `CellFont` at `ea`.
    fn open(&mut self, ea: u32, font: Font) -> i32 {
        let Some(h) = self.fonts.iter().position(Option::is_none) else {
            return NO_MEMORY;
        };
        let kind = font.kind;
        self.fonts[h] = Some(font);
        store_font(ea, h, kind);
        CELL_OK
    }
}

fn store_font(ea: u32, handle: usize, kind: u32) {
    #[allow(clippy::cast_possible_truncation, reason = "one of eight slots")]
    guest::w32(ea + at::HANDLE, handle as u32);
    guest::w32(ea + at::TYPE, kind);
    guest::wf32(ea + at::SCALE_X, 1.0);
    guest::wf32(ea + at::SCALE_Y, 1.0);
}

/// `CellFontGlyphMetrics`: eight floats.
#[derive(Clone, Copy, Default)]
struct Metrics {
    width: f32,
    height: f32,
    h_bearing_x: f32,
    h_bearing_y: f32,
    h_advance: f32,
    v_bearing_x: f32,
    v_bearing_y: f32,
    v_advance: f32,
}

impl Metrics {
    fn store(&self, ea: u32) {
        let v = [
            self.width,
            self.height,
            self.h_bearing_x,
            self.h_bearing_y,
            self.h_advance,
            self.v_bearing_x,
            self.v_bearing_y,
            self.v_advance,
        ];
        for (o, f) in (0..).step_by(4).zip(v) {
            guest::wf32(ea + o, f);
        }
    }

    /// The metrics of `code` in `font`.
    fn of(font: &Font, code: u32) -> Self {
        let Some(face) = &font.face else {
            // No face: monospace-like numbers from the pixel size.
            return Self {
                width: font.scale_x * 0.6,
                height: font.scale_y * 0.8,
                h_bearing_y: font.scale_y * 0.7,
                h_advance: font.scale_x * 0.6,
                v_advance: font.scale_y,
                ..Self::default()
            };
        };
        let scale = face.scale_for_pixel_height(font.scale_y);
        let glyph = face.glyph(code);
        if glyph == 0 {
            return Self {
                h_advance: font.scale_x * 0.5,
                ..Self::default()
            };
        }
        let (advance, lsb) = face.h_metrics(glyph);
        let b = face.pixel_box(glyph, scale);
        #[allow(clippy::cast_precision_loss, reason = "font units and pixels")]
        let m = Self {
            width: (b.x1 - b.x0) as f32,
            height: (b.y1 - b.y0) as f32,
            h_bearing_x: lsb as f32 * scale,
            h_bearing_y: (-b.y0) as f32,
            h_advance: advance as f32 * scale,
            v_advance: (b.y1 - b.y0) as f32,
            ..Self::default()
        };
        m
    }
}

/// Writes a `CellFontGlyphImage` at `ea` (the buffer word is zeroed: the glyph went into the
/// title's surface).
fn store_image(ea: u32, row_bytes: i32, width: i32, height: i32) {
    if ea == 0 {
        return;
    }
    guest::w32(ea + at::BUFFER, 0);
    guest::wi32(ea + at::ROW_BYTES, row_bytes);
    guest::wi32(ea + at::PIXEL_BYTES, 1);
    guest::wi32(ea + at::WIDTH, width);
    guest::wi32(ea + at::HEIGHT, height);
}

pub fn cellFontInit(_config: u32) -> i32 {
    println!("[cellFont] Init()");
    let mut s = state();
    if s.on {
        return ALREADY;
    }
    s.fonts = [const { None }; FONTS];
    s.renderers = [false; RENDERERS];
    s.on = true;
    CELL_OK
}

/// The entry point titles built with a newer SDK call instead of `cellFontInit`.
pub fn cellFontInitializeWithRevision(_revision: u64, config: u32) -> i32 {
    cellFontInit(config)
}

pub fn cellFontEnd() -> i32 {
    println!("[cellFont] End()");
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    s.fonts = [const { None }; FONTS];
    s.on = false;
    CELL_OK
}

pub fn cellFontOpenFontFile(font: u32, path: u32, _sub: u32, _unique: i32) -> i32 {
    let path = (path != 0).then(|| String::from_utf8_lossy(&guest::cstr(path, 1024)).into_owned());
    println!(
        "[cellFont] OpenFontFile({})",
        path.as_deref().unwrap_or("(null)")
    );
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    let Some(path) = path.filter(|_| font != 0) else {
        return INVALID;
    };
    if s.fonts.iter().all(Option::is_some) {
        return NO_MEMORY;
    }
    let Ok(data) = std::fs::read(crate::ppu::fs::host_path(&path)) else {
        println!("[cellFont] Cannot open font file: {path}");
        return OPEN_FAILED;
    };
    let face = Face::parse(data);
    if face.is_none() {
        println!("[cellFont] stbtt_InitFont failed for: {path}");
    }
    s.open(font, Font::new(0, face))
}

pub fn cellFontOpenFontMemory(font: u32, data: u32, size: u32, _sub: u32, _unique: i32) -> i32 {
    println!("[cellFont] OpenFontMemory(size={size})");
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    if font == 0 || data == 0 || size == 0 {
        return INVALID;
    }
    if s.fonts.iter().all(Option::is_some) {
        return NO_MEMORY;
    }
    s.open(font, Font::new(0, Face::parse(guest::read(data, size))))
}

pub fn cellFontOpenFontset(_lib: u32, font_type: u32, font: u32) -> i32 {
    let kind = if font_type == 0 {
        0
    } else {
        guest::r32(font_type)
    };
    println!("[cellFont] OpenFontset(type=0x{kind:X})");
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    if font == 0 {
        return INVALID;
    }
    s.open(font, Font::new(kind, None))
}

pub fn cellFontCloseFont(font: u32) -> i32 {
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    s.slot(font).map_or(INVALID, |h| {
        s.fonts[h] = None;
        CELL_OK
    })
}

/// Accepted; fonts are always read whole.
pub const fn cellFontSetFontOpenMode(_mode: u32) -> i32 {
    CELL_OK
}

pub fn cellFontCreateRenderer(_lib: u32, renderer: u32) -> i32 {
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    if renderer == 0 {
        return INVALID;
    }
    let Some(i) = s.renderers.iter().position(|&r| !r) else {
        return NO_MEMORY;
    };
    s.renderers[i] = true;
    #[allow(clippy::cast_possible_truncation, reason = "one of four")]
    guest::w32(renderer, i as u32);
    CELL_OK
}

pub fn cellFontDestroyRenderer(renderer: u32) -> i32 {
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    s.renderers.get_mut(renderer as usize).map_or(INVALID, |r| {
        *r = false;
        CELL_OK
    })
}

pub fn cellFontBindRenderer(font: u32, renderer: u32) -> i32 {
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    let live = s.renderers.get(renderer as usize).copied().unwrap_or(false);
    let Some(f) = s.font(font) else {
        return INVALID;
    };
    if !live {
        return INVALID;
    }
    if f.renderer.is_some() {
        return ALREADY_BOUND;
    }
    f.renderer = Some(renderer);
    CELL_OK
}

pub fn cellFontUnbindRenderer(font: u32) -> i32 {
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    s.font(font).map_or(INVALID, |f| {
        f.renderer = None;
        CELL_OK
    })
}

pub fn cellFontSetScalePixel(font: u32, w: f32, h: f32) -> i32 {
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    s.font(font).map_or(INVALID, |f| {
        f.scale_x = w;
        f.scale_y = h;
        guest::wf32(font + at::SCALE_X, w);
        guest::wf32(font + at::SCALE_Y, h);
        CELL_OK
    })
}

pub fn cellFontSetupRenderScalePixel(font: u32, w: f32, h: f32) -> i32 {
    cellFontSetScalePixel(font, w, h)
}

/// Accepted for an open font; glyphs are drawn without weight or slant.
pub fn cellFontSetEffectWeight(font: u32, _weight: f32) -> i32 {
    state().slot(font).map_or(INVALID, |_| CELL_OK)
}

/// As `SetEffectWeight`.
pub fn cellFontSetEffectSlant(font: u32, _slant: f32) -> i32 {
    state().slot(font).map_or(INVALID, |_| CELL_OK)
}

pub fn cellFontGetHorizontalLayout(font: u32, layout: u32) -> i32 {
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    if layout == 0 {
        return INVALID;
    }
    let Some(f) = s.font(font) else {
        return INVALID;
    };
    let (baseline, line, effect) = match &f.face {
        Some(face) => {
            let scale = face.scale_for_pixel_height(f.scale_y);
            let m = face.v_metrics();
            #[allow(clippy::cast_precision_loss, reason = "16-bit font units")]
            let v = (
                m.ascent as f32 * scale,
                (m.ascent - m.descent + m.line_gap) as f32 * scale,
                (m.ascent - m.descent) as f32 * scale,
            );
            v
        }
        None => (f.scale_y * 0.8, f.scale_y * 1.2, f.scale_y),
    };
    guest::wf32(layout, baseline);
    guest::wf32(layout + 4, line);
    guest::wf32(layout + 8, effect);
    CELL_OK
}

fn glyph_metrics(font: u32, code: u32, metrics: u32, vertical: bool) -> i32 {
    if metrics == 0 {
        return INVALID;
    }
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    let Some(f) = s.font(font) else {
        return INVALID;
    };
    let mut m = Metrics::of(f, code);
    if vertical {
        std::mem::swap(&mut m.h_bearing_x, &mut m.v_bearing_x);
        std::mem::swap(&mut m.h_bearing_y, &mut m.v_bearing_y);
        std::mem::swap(&mut m.h_advance, &mut m.v_advance);
    }
    m.store(metrics);
    CELL_OK
}

pub fn cellFontGetRenderCharGlyphMetrics(font: u32, code: u32, metrics: u32) -> i32 {
    glyph_metrics(font, code, metrics, false)
}

/// The horizontal metrics with the bearings and advances swapped.
pub fn cellFontGetRenderCharGlyphMetricsVertical(font: u32, code: u32, metrics: u32) -> i32 {
    glyph_metrics(font, code, metrics, true)
}

/// Draws `code` with its origin at (`x`, `y`) into the title's 8-bit surface, overwriting the
/// pixels it covers, and describes the glyph in `image`.
#[allow(clippy::many_single_char_names, reason = "coordinates")]
pub fn cellFontRenderCharGlyphImage(
    font: u32,
    code: u32,
    surface: u32,
    x: f32,
    y: f32,
    metrics: u32,
    image: u32,
) -> i32 {
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    let Some(f) = s.font(font) else {
        return INVALID;
    };
    let m = Metrics::of(f, code);
    if metrics != 0 {
        m.store(metrics);
    }
    let word = |o| {
        if surface == 0 {
            0
        } else {
            guest::r32(surface + o)
        }
    };
    let buffer = word(at::BUFFER);
    let glyph = f.face.as_ref().filter(|_| buffer != 0).and_then(|face| {
        let g = face.glyph(code);
        if g == 0 {
            return None;
        }
        face.bitmap(g, face.scale_for_pixel_height(f.scale_y))
    });
    let Some((w, h, pixels)) = glyph else {
        #[allow(clippy::cast_possible_truncation, reason = "the C's float-to-int")]
        store_image(image, m.width as i32, m.width as i32, m.height as i32);
        return CELL_OK;
    };
    let (row_bytes, pixel_bytes) = (
        word(at::ROW_BYTES).cast_signed(),
        word(at::PIXEL_BYTES).cast_signed(),
    );
    let (sw, sh) = (
        word(at::WIDTH).cast_signed(),
        word(at::HEIGHT).cast_signed(),
    );
    #[allow(clippy::cast_possible_truncation, reason = "the C's float-to-int")]
    let (dx, dy) = ((x + m.h_bearing_x) as i32, (y - m.h_bearing_y) as i32);
    for (row, line) in (0..).zip(pixels.chunks_exact(w)) {
        let sy = dy + row;
        if !(0..sh).contains(&sy) {
            continue;
        }
        for (col, &a) in (0..).zip(line) {
            let sx = dx + col;
            if a != 0 && (0..sw).contains(&sx) {
                let off = sy
                    .wrapping_mul(row_bytes)
                    .wrapping_add(sx.wrapping_mul(pixel_bytes));
                guest::w8(buffer.wrapping_add_signed(off), a);
            }
        }
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "glyph sizes"
    )]
    store_image(image, w as i32, w as i32, h as i32);
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard, PoisonError};

    /// The library is process-wide; its tests take turns.
    static TURN: Mutex<()> = Mutex::new(());

    /// Takes the turn and starts from a finished library and clear guest memory.
    fn fresh() -> MutexGuard<'static, ()> {
        let t = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        crate::hle::guest::reset();
        let _ = cellFontEnd();
        t
    }

    fn end() {
        let _ = cellFontEnd();
    }

    #[test]
    fn initialize_with_revision_turns_the_library_on() {
        // The C test `test_font_initialize_with_revision.c`.
        let _turn = fresh();
        assert_eq!(cellFontCreateRenderer(0, 0x100), UNINIT);
        assert_eq!(cellFontInitializeWithRevision(0x1234, 0), CELL_OK);
        assert_eq!(cellFontInitializeWithRevision(0, 0), ALREADY);
        assert_eq!(cellFontCreateRenderer(0, 0x100), CELL_OK);
        assert_eq!(guest::r32(0x100), 0);
        end();
    }

    #[test]
    fn a_fontset_font_has_scaled_metrics_and_an_empty_glyph() {
        let _turn = fresh();
        assert_eq!(cellFontInit(0), CELL_OK);
        guest::w32(0x200, 0x18);
        assert_eq!(cellFontOpenFontset(0, 0x200, 0x300), CELL_OK);
        assert_eq!((guest::r32(0x300), guest::r32(0x304)), (0, 0x18));
        assert_eq!(cellFontSetScalePixel(0x300, 20.0, 10.0), CELL_OK);
        assert_eq!(guest::r32(0x308), 20.0f32.to_bits());
        assert_eq!(
            cellFontGetRenderCharGlyphMetrics(0x300, u32::from('A'), 0x400),
            CELL_OK
        );
        assert_eq!(guest::r32(0x400), 12.0f32.to_bits(), "width = 0.6 x");
        assert_eq!(guest::r32(0x410), 12.0f32.to_bits(), "advance = 0.6 x");
        assert_eq!(
            cellFontGetRenderCharGlyphMetricsVertical(0x300, 65, 0x400),
            CELL_OK
        );
        assert_eq!(guest::r32(0x410), 10.0f32.to_bits(), "advances swapped");
        assert_eq!(
            cellFontRenderCharGlyphImage(0x300, 65, 0, 0.0, 0.0, 0, 0x500),
            CELL_OK
        );
        assert_eq!((guest::r32(0x50C), guest::r32(0x510)), (12, 8));
        assert_eq!(cellFontCloseFont(0x300), CELL_OK);
        assert_eq!(cellFontCloseFont(0x300), INVALID);
        end();
    }

    #[test]
    fn renderers_bind_once() {
        let _turn = fresh();
        assert_eq!(cellFontInit(0), CELL_OK);
        assert_eq!(cellFontOpenFontset(0, 0, 0x300), CELL_OK);
        assert_eq!(cellFontCreateRenderer(0, 0x100), CELL_OK);
        assert_eq!(cellFontBindRenderer(0x300, 1), INVALID, "not created");
        assert_eq!(cellFontBindRenderer(0x300, 0), CELL_OK);
        assert_eq!(cellFontBindRenderer(0x300, 0), ALREADY_BOUND);
        assert_eq!(cellFontUnbindRenderer(0x300), CELL_OK);
        assert_eq!(cellFontBindRenderer(0x300, 0), CELL_OK);
        end();
    }

    /// A real face when the host has one of these common fonts.
    #[test]
    fn a_host_font_renders_into_the_surface() {
        let Some(data) = [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:\\Windows\\Fonts\\arial.ttf",
        ]
        .iter()
        .find_map(|p| std::fs::read(p).ok())
        .filter(|d| d.len() < 0xC_0000) else {
            return;
        };
        let _turn = fresh();
        assert_eq!(cellFontInit(0), CELL_OK);
        guest::write(0x4_0000, &data);
        #[allow(clippy::cast_possible_truncation, reason = "checked above")]
        let len = data.len() as u32;
        assert_eq!(cellFontOpenFontMemory(0x300, 0x4_0000, len, 0, 0), CELL_OK);
        assert_eq!(cellFontSetScalePixel(0x300, 32.0, 32.0), CELL_OK);
        // A 64 x 64 surface at 0x1000.
        for (o, v) in [(0, 0x1000), (4, 64), (8, 1), (12, 64), (16, 64)] {
            guest::w32(0x800 + o, v);
        }
        assert_eq!(
            cellFontRenderCharGlyphImage(0x300, 65, 0x800, 4.0, 40.0, 0x400, 0x500),
            CELL_OK
        );
        let (w, h) = (guest::r32(0x50C), guest::r32(0x510));
        assert!(w > 10 && h > 10, "{w} x {h}");
        let inked = guest::read(0x1000, 64 * 64)
            .iter()
            .filter(|&&a| a > 128)
            .count();
        assert!(inked > 50, "{inked} pixels inked");
        end();
    }
}
