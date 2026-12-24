//! A TrueType or OpenType face, with the measurements and coverage bitmaps cellFont reports.
//!
//! The C used `stb_truetype`. This uses `ttf-parser` for the tables and `ab_glyph_rasterizer`
//! for coverage, and keeps `stb_truetype`'s conventions so titles see the same numbers: the
//! scale for a pixel height is `height / (hhea ascender - hhea descender)`, a glyph's pixel box
//! is its outline box scaled with y down and rounded outward, and coverage is
//! `|area| * 255 + 0.5` clamped to 255. Metrics match `stb_truetype` exactly; coverage can
//! differ by a little at the edges, where the two flatten curves differently.

#![allow(
    clippy::suboptimal_flops,
    clippy::manual_midpoint,
    reason = "plain float arithmetic, rounding as stb_truetype does"
)]
#![allow(clippy::many_single_char_names, reason = "curve points")]

use ab_glyph_rasterizer::{Point, Rasterizer, point};
use owned_ttf_parser::{AsFaceRef, GlyphId, OutlineBuilder, OwnedFace};

/// A parsed font that owns its bytes.
pub struct Face(OwnedFace);

/// A glyph's pixel box at some scale: x right, y down from the baseline, rounded outward.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct PixelBox {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
}

/// The `hhea` line metrics, in font units.
pub struct VMetrics {
    pub ascent: i32,
    pub descent: i32,
    pub line_gap: i32,
}

impl Face {
    /// The first face in `data` (a font file or collection), or `None` if it doesn't parse.
    pub fn parse(data: Vec<u8>) -> Option<Self> {
        OwnedFace::from_vec(data, 0).ok().map(Self)
    }

    fn face(&self) -> &owned_ttf_parser::Face<'_> {
        self.0.as_face_ref()
    }

    /// The `hhea` line metrics.
    pub fn v_metrics(&self) -> VMetrics {
        let h = self.face().tables().hhea;
        VMetrics {
            ascent: i32::from(h.ascender),
            descent: i32::from(h.descender),
            line_gap: i32::from(h.line_gap),
        }
    }

    /// The scale that makes ascent to descent `height` pixels.
    pub fn scale_for_pixel_height(&self, height: f32) -> f32 {
        let m = self.v_metrics();
        #[allow(clippy::cast_precision_loss, reason = "16-bit font units")]
        let units = (m.ascent - m.descent) as f32;
        height / units
    }

    /// The glyph for Unicode code point `code` from the first Unicode `cmap` subtable that maps
    /// it, or 0 (the missing glyph). Takes any 32-bit value, as `stbtt_FindGlyphIndex` does.
    pub fn glyph(&self, code: u32) -> u16 {
        let Some(cmap) = self.face().tables().cmap else {
            return 0;
        };
        cmap.subtables
            .into_iter()
            .filter(owned_ttf_parser::cmap::Subtable::is_unicode)
            .find_map(|s| s.glyph_index(code))
            .map_or(0, |g| g.0)
    }

    /// Advance width and left side bearing, in font units.
    pub fn h_metrics(&self, glyph: u16) -> (i32, i32) {
        let f = self.face();
        let id = GlyphId(glyph);
        (
            f.glyph_hor_advance(id).map_or(0, i32::from),
            f.glyph_hor_side_bearing(id).map_or(0, i32::from),
        )
    }

    /// The glyph's pixel box at `scale`, all zero for a glyph with no outline.
    pub fn pixel_box(&self, glyph: u16, scale: f32) -> PixelBox {
        self.face()
            .glyph_bounding_box(GlyphId(glyph))
            .map_or_else(PixelBox::default, |r| {
                #[allow(clippy::cast_possible_truncation, reason = "pixel coordinates")]
                let round = |v: f32| v as i32;
                PixelBox {
                    x0: round((f32::from(r.x_min) * scale).floor()),
                    y0: round((-f32::from(r.y_max) * scale).floor()),
                    x1: round((f32::from(r.x_max) * scale).ceil()),
                    y1: round((-f32::from(r.y_min) * scale).ceil()),
                }
            })
    }

    /// The glyph's coverage at `scale`: width, height and one byte per pixel, rows top down.
    /// `None` when the box is empty.
    pub fn bitmap(&self, glyph: u16, scale: f32) -> Option<(usize, usize, Vec<u8>)> {
        let b = self.pixel_box(glyph, scale);
        let w = usize::try_from(b.x1 - b.x0).ok().filter(|&w| w > 0)?;
        let h = usize::try_from(b.y1 - b.y0).ok().filter(|&h| h > 0)?;
        #[allow(clippy::cast_precision_loss, reason = "pixel coordinates")]
        let mut pen = Pen::new(Rasterizer::new(w, h), scale, b.x0 as f32, b.y0 as f32);
        self.face().outline_glyph(GlyphId(glyph), &mut pen)?;
        let mut pixels = vec![0u8; w * h];
        pen.raster.for_each_pixel(|i, a| {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "clamped to 0..=255 first"
            )]
            let v = (a.abs() * 255.0 + 0.5).min(255.0) as u8;
            pixels[i] = v;
        });
        Some((w, h, pixels))
    }
}

/// Draws an outline into the rasterizer in pixel space: scaled, y flipped, moved to the box.
/// Curves are flattened in font units the way `stb_truetype` does (midpoint subdivision until
/// within 0.35 px, at most 16 levels), so the edges, and so the coverage, are the same.
struct Pen {
    raster: Rasterizer,
    scale: f32,
    dx: f32,
    dy: f32,
    /// The squared flatness tolerance in font units.
    flat: f32,
    /// Contour start and current point, in font units.
    start: (f32, f32),
    at: (f32, f32),
}

impl Pen {
    fn new(raster: Rasterizer, scale: f32, dx: f32, dy: f32) -> Self {
        let flat = 0.35 / scale;
        Self {
            raster,
            scale,
            dx,
            dy,
            flat: flat * flat,
            start: (0.0, 0.0),
            at: (0.0, 0.0),
        }
    }

    fn px(&self, (x, y): (f32, f32)) -> Point {
        point(x * self.scale - self.dx, -y * self.scale - self.dy)
    }

    /// A straight edge from the current point.
    fn edge(&mut self, to: (f32, f32)) {
        let (a, b) = (self.px(self.at), self.px(to));
        self.raster.draw_line(a, b);
        self.at = to;
    }

    fn quad(&mut self, p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), depth: u32) {
        let m = (
            (p0.0 + 2.0 * p1.0 + p2.0) / 4.0,
            (p0.1 + 2.0 * p1.1 + p2.1) / 4.0,
        );
        let d = ((p0.0 + p2.0) / 2.0 - m.0, (p0.1 + p2.1) / 2.0 - m.1);
        if depth > 16 {
            return;
        }
        if d.0 * d.0 + d.1 * d.1 > self.flat {
            let a = ((p0.0 + p1.0) / 2.0, (p0.1 + p1.1) / 2.0);
            let b = ((p1.0 + p2.0) / 2.0, (p1.1 + p2.1) / 2.0);
            self.quad(p0, a, m, depth + 1);
            self.quad(m, b, p2, depth + 1);
        } else {
            self.edge(p2);
        }
    }

    fn cubic(&mut self, p: [(f32, f32); 4], depth: u32) {
        #[allow(clippy::imprecise_flops, reason = "as stb_truetype measures it")]
        let len = |a: (f32, f32), b: (f32, f32)| {
            ((b.0 - a.0) * (b.0 - a.0) + (b.1 - a.1) * (b.1 - a.1)).sqrt()
        };
        let long = len(p[0], p[1]) + len(p[1], p[2]) + len(p[2], p[3]);
        let short = len(p[0], p[3]);
        if depth > 16 {
            return;
        }
        if long * long - short * short > self.flat {
            let mid = |a: (f32, f32), b: (f32, f32)| ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
            let (a, b, c) = (mid(p[0], p[1]), mid(p[1], p[2]), mid(p[2], p[3]));
            let (d, e) = (mid(a, b), mid(b, c));
            let m = mid(d, e);
            self.cubic([p[0], a, d, m], depth + 1);
            self.cubic([m, e, c, p[3]], depth + 1);
        } else {
            self.edge(p[3]);
        }
    }
}

impl OutlineBuilder for Pen {
    fn move_to(&mut self, x: f32, y: f32) {
        self.start = (x, y);
        self.at = self.start;
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.edge((x, y));
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.quad(self.at, (x1, y1), (x, y), 0);
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.cubic([self.at, (x1, y1), (x2, y2), (x, y)], 0);
    }

    fn close(&mut self) {
        if self.at != self.start {
            self.edge(self.start);
        }
    }
}
