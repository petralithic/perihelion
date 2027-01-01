//! Drawing the host UI: triangles into the overlay's vertex list ([`Vtx`]), textured from
//! the font atlas (`host_font.rs`), whose glyph 127 is a solid block every rectangle samples.
//! Ported from `libs/video/rsx_host_ui.c` (`quad`, `rect`, `text`) and
//! `libs/video/rsx_perf_graph.h` (the FPS counter's summary and graphs).

use std::ffi::c_int;

use crate::fps_hud;
use crate::host_font::{Font, Glyph};
use crate::host_present::{self, FpsSnap};
use crate::host_ui::text::{self, Style};
use crate::msg_dialog::{self, Op};

/// A position in target pixels, an atlas UV and a colour (`rgba`, R lowest).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vtx {
    pub x: f32,
    pub y: f32,
    pub u: f32,
    pub v: f32,
    pub rgba: u32,
}
const _: () = assert!(size_of::<Vtx>() == 20);

/// A colour: red in the low byte.
#[must_use]
pub const fn rgba(r: u32, g: u32, b: u32, a: u32) -> u32 {
    r | (g << 8) | (b << 16) | (a << 24)
}

const fn with_alpha(c: u32, a: u32) -> u32 {
    (c & 0x00FF_FFFF) | (a << 24)
}

/// The triangle list being filled: drawing past its end is dropped.
pub struct Draw<'a> {
    pub v: &'a mut [Vtx],
    pub n: usize,
    pub font: &'a Font,
    pub aw: f32,
    pub ah: f32,
}

impl Draw<'_> {
    /// The font's size, in pixels.
    #[allow(clippy::cast_precision_loss, reason = "a text size")]
    #[must_use]
    pub const fn px(&self) -> f32 {
        self.font.px as f32
    }

    /// The font's line height.
    #[allow(clippy::cast_precision_loss, reason = "a line height")]
    #[must_use]
    pub const fn line_h(&self) -> f32 {
        self.font.line_h as f32
    }

    /// One triangle, a colour per vertex (interpolated), sampling the solid block.
    pub fn tri(&mut self, p: [(f32, f32, u32); 3]) {
        if self.n + 3 > self.v.len() {
            return;
        }
        let (u, v) = (2.0 / self.aw, 2.0 / self.ah);
        for (k, (x, y, c)) in p.into_iter().enumerate() {
            self.v[self.n + k] = Vtx {
                x,
                y,
                u,
                v,
                rgba: c,
            };
        }
        self.n += 3;
    }

    /// A textured rectangle, one colour.
    #[allow(clippy::too_many_arguments, reason = "corners and UVs")]
    pub fn quad(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, uv: [f32; 4], c: u32) {
        if self.n + 6 > self.v.len() {
            return;
        }
        let [u0, v0, u1, v1] = uv;
        let a = Vtx {
            x: x0,
            y: y0,
            u: u0,
            v: v0,
            rgba: c,
        };
        let b = Vtx {
            x: x1,
            y: y0,
            u: u1,
            v: v0,
            rgba: c,
        };
        let d = Vtx {
            x: x1,
            y: y1,
            u: u1,
            v: v1,
            rgba: c,
        };
        let e = Vtx {
            x: x0,
            y: y1,
            u: u0,
            v: v1,
            rgba: c,
        };
        self.v[self.n..self.n + 6].copy_from_slice(&[a, b, d, a, d, e]);
        self.n += 6;
    }

    /// A filled rectangle.
    pub fn rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, c: u32) {
        let (u, v) = (2.0 / self.aw, 2.0 / self.ah);
        self.quad(x0, y0, x1, y1, [u, v, u, v], c);
    }

    /// Cuts what was drawn since vertex `from` to the rows of pixels from `top` to `bottom`.
    /// Rectangles, pictures and text only: each is six vertices, upright.
    pub fn clip_rows(&mut self, from: usize, top: f32, bottom: f32) {
        let mut to = from;
        for at in (from..self.n).step_by(6) {
            let mut q: [Vtx; 6] = std::array::from_fn(|k| self.v[at + k]);
            let (a, b) = (q[0], q[2]);
            if b.y <= top || a.y >= bottom {
                continue;
            }
            let per = (b.v - a.v) / (b.y - a.y);
            for p in &mut q {
                let y = p.y.clamp(top, bottom);
                p.v += (y - p.y) * per;
                p.y = y;
            }
            self.v[to..to + 6].copy_from_slice(&q);
            to += 6;
        }
        self.n = to;
    }

    /// `s`'s width: in this font, which has printable ASCII only, or a line with other letters
    /// in the menu's.
    #[must_use]
    pub fn text_w(&self, s: &str) -> f32 {
        if let Some(f) = text::faces_for(s, self.font) {
            return f.get(Style::Help).width(s);
        }
        s.bytes()
            .filter(|c| (32..127).contains(c))
            .map(|c| f32::from(self.font.g[usize::from(c - 32)].adv))
            .sum()
    }

    /// A line of text, `y` its top, in the letters [`Self::text_w`] measures.
    pub fn text(&mut self, mut x: f32, y: f32, s: &str, c: u32) {
        if let Some(f) = text::faces_for(s, self.font) {
            let f = f.get(Style::Help);
            // On the line this font's letters would stand on.
            #[allow(clippy::cast_precision_loss, reason = "a text size")]
            let y = y + self.font.ascent as f32 - f.ascent;
            for ch in s.chars().filter(|c| !c.is_control()) {
                let (g, adv) = f.letter(ch);
                if ch != ' ' {
                    self.glyph(x, y, g, c);
                }
                x += adv;
            }
            return;
        }
        for ch in s.bytes().filter(|c| (32..127).contains(c)) {
            let g = self.font.g[usize::from(ch - 32)];
            if ch != b' ' {
                self.glyph(x, y, g, c);
            }
            x += f32::from(g.adv);
        }
    }

    /// One letter's cell, the pen at `x`.
    fn glyph(&mut self, x: f32, y: f32, g: Glyph, c: u32) {
        let (iw, ih) = (1.0 / self.aw, 1.0 / self.ah);
        let (gx, gy, gw, gh) = (
            f32::from(g.x),
            f32::from(g.y),
            f32::from(g.w),
            f32::from(g.h),
        );
        let x0 = x + f32::from(g.xoff);
        self.quad(
            x0,
            y,
            x0 + gw,
            y + gh,
            [gx * iw, gy * ih, (gx + gw) * iw, (gy + gh) * ih],
            c,
        );
    }

    /// The glyph advances, for the layouts that measure text without the atlas.
    #[must_use]
    pub fn advances(&self) -> [f32; 95] {
        std::array::from_fn(|i| f32::from(self.font.g[i].adv))
    }

    /// Rectangles and text laid out elsewhere (`msg_dialog::Op`).
    pub fn ops(&mut self, ops: &[Op]) {
        for op in ops {
            match op {
                Op::Rect {
                    x0,
                    y0,
                    x1,
                    y1,
                    rgba,
                } => self.rect(*x0, *y0, *x1, *y1, *rgba),
                Op::Text { x, y, text, rgba } => self.text(*x, *y, text, *rgba),
            }
        }
    }

    /// A segment `w` pixels wide with a 1 px feather each side whose alpha falls to 0, so the
    /// GPU's colour interpolation antialiases it.
    pub fn seg(&mut self, (x0, y0): (f32, f32), (x1, y1): (f32, f32), w: f32, c: u32) {
        let (dx, dy) = (x1 - x0, y1 - y0);
        let len = dx.hypot(dy);
        if len < 1e-4 {
            return;
        }
        let (nx, ny, h) = (-dy / len, dx / len, w * 0.5);
        let f = h + 1.0;
        let z = with_alpha(c, 0);
        let p = |x: f32, y: f32, k: f32| (x + nx * k, y + ny * k);
        let (a0, a1, b0, b1) = (p(x0, y0, h), p(x1, y1, h), p(x0, y0, -h), p(x1, y1, -h));
        let (fa0, fa1, fb0, fb1) = (p(x0, y0, f), p(x1, y1, f), p(x0, y0, -f), p(x1, y1, -f));
        self.tri([(a0.0, a0.1, c), (a1.0, a1.1, c), (b1.0, b1.1, c)]);
        self.tri([(a0.0, a0.1, c), (b1.0, b1.1, c), (b0.0, b0.1, c)]);
        self.tri([(fa0.0, fa0.1, z), (fa1.0, fa1.1, z), (a1.0, a1.1, c)]);
        self.tri([(fa0.0, fa0.1, z), (a1.0, a1.1, c), (a0.0, a0.1, c)]);
        self.tri([(b0.0, b0.1, c), (b1.0, b1.1, c), (fb1.0, fb1.1, z)]);
        self.tri([(b0.0, b0.1, c), (fb1.0, fb1.1, z), (fb0.0, fb0.1, z)]);
    }

    /// A polyline through `pts`, joined (each point offset along its two segments' averaged
    /// normal, a miter at most 2x long), and with `fill` > 0 the area under it down to
    /// `bottom`, `fill` alpha at the line fading to 0.
    pub fn line(&mut self, pts: &[(f32, f32)], w: f32, c: u32, bottom: f32, fill: u32) {
        let pts = &pts[..pts.len().min(256)];
        let n = pts.len();
        if fill > 0 {
            let (a, z) = (with_alpha(c, fill), with_alpha(c, 0));
            for s in pts.windows(2) {
                let ((x0, y0), (x1, y1)) = (s[0], s[1]);
                self.tri([(x0, y0, a), (x1, y1, a), (x1, bottom, z)]);
                self.tri([(x0, y0, a), (x1, bottom, z), (x0, bottom, z)]);
            }
        }
        if n < 2 {
            return;
        }
        let normal = |a: usize, b: usize| {
            let (dx, dy) = (pts[b].0 - pts[a].0, pts[b].1 - pts[a].1);
            let len = dx.hypot(dy);
            (len > 1e-4).then_some((-dy / len, dx / len))
        };
        let miter: Vec<(f32, f32)> = (0..n)
            .map(|i| {
                let (mut sx, mut sy) = (0.0, 0.0);
                for (a, b) in [(i.wrapping_sub(1), i), (i, i + 1)] {
                    if a < n
                        && b < n
                        && let Some((nx, ny)) = normal(a, b)
                    {
                        sx += nx;
                        sy += ny;
                    }
                }
                let sl = f32::hypot(sx, sy);
                if sl < 1e-4 {
                    return (0.0, -1.0);
                }
                let (ux, uy) = (sx / sl, sy / sl);
                let a = if i + 1 < n { i } else { i - 1 };
                let k = normal(a, a + 1).map_or(1.0, |(nx, ny)| {
                    let d = ux * nx + uy * ny;
                    if d > 0.5 { 1.0 / d } else { 2.0 }
                });
                (ux * k, uy * k)
            })
            .collect();
        let (h, f) = (w * 0.5, w * 0.5 + 1.0);
        let z = with_alpha(c, 0);
        let off = |i: usize, k: f32| (pts[i].0 + miter[i].0 * k, pts[i].1 + miter[i].1 * k);
        for i in 1..n {
            let p = i - 1;
            let (pa, pb, qa, qb) = (off(p, h), off(p, -h), off(i, h), off(i, -h));
            let (pf, pg, qf, qg) = (off(p, f), off(p, -f), off(i, f), off(i, -f));
            self.tri([(pa.0, pa.1, c), (qa.0, qa.1, c), (qb.0, qb.1, c)]);
            self.tri([(pa.0, pa.1, c), (qb.0, qb.1, c), (pb.0, pb.1, c)]);
            self.tri([(pf.0, pf.1, z), (qf.0, qf.1, z), (qa.0, qa.1, c)]);
            self.tri([(pf.0, pf.1, z), (qa.0, qa.1, c), (pa.0, pa.1, c)]);
            self.tri([(pb.0, pb.1, c), (qb.0, qb.1, c), (qg.0, qg.1, z)]);
            self.tri([(pb.0, pb.1, c), (qg.0, qg.1, z), (pg.0, pg.1, z)]);
        }
    }

    /// The full FPS counter: the summary line, FPS and frame time per frame (the last 128), and
    /// the average, 1% and 0.1% lows over the last 60 s; `APH_BUILD_LABEL` under the graphs, so
    /// a screenshot says which build it came from.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "pixel layout"
    )]
    pub fn perf_overlay(&mut self, s: &FpsSnap, build: Option<&str>) {
        let frames = &s.bars[..(s.nbars as usize).min(s.bars.len())];
        let lows = &s.lows[..(s.nlows as usize).min(s.lows.len())];
        let summary = cstr(&s.full);
        let summary = if summary.is_empty() {
            "-- FPS / -- ms"
        } else {
            summary
        };
        let (px, line) = (self.px(), self.line_h());
        let (x, y) = (px * 0.6, px * 0.5);
        let (width, height) = (px * 27.0, px * 2.4);
        let lw = (px * 0.14).max(1.5);
        let lines = if build.is_some() { 5.0 } else { 4.0 };
        self.rect(
            0.0,
            0.0,
            x + width + px,
            y + line * lines + height * 3.0 + px,
            rgba(0, 0, 0, 180),
        );
        if let Some(b) = build {
            self.text(
                x,
                y + line * 4.0 + height * 3.0 + px * 0.5,
                b,
                rgba(170, 180, 195, 255),
            );
        }
        self.text(x, y, summary, rgba(255, 230, 120, 255));
        let count = frames.len();
        for graph in 0..2 {
            let top = y + line * if graph == 1 { 3.0 } else { 2.0 } + height * graph as f32;
            let value = |d: f64| {
                if graph == 1 {
                    d
                } else if d > 0.0 {
                    1000.0 / d
                } else {
                    0.0
                }
            };
            let maximum = frames
                .iter()
                .map(|&d| value(d))
                .fold(if graph == 1 { 33.333 } else { 120.0 }, f64::max);
            let label = if graph == 1 {
                format!("Frametime: 0 - {maximum:.1} ms")
            } else {
                format!("FPS: 0 - {maximum:.0}")
            };
            self.text(x, top - line, &label, rgba(210, 220, 235, 255));
            self.rect(x, top, x + width, top + height, rgba(35, 42, 52, 210));
            let guide = top
                + height * (1.0 - ((if graph == 1 { 16.666_667 } else { 60.0 }) / maximum) as f32);
            self.seg(
                (x, guide),
                (x + width, guide),
                1.0,
                rgba(125, 130, 140, 170),
            );
            let pts: Vec<(f32, f32)> = frames
                .iter()
                .enumerate()
                .map(|(i, &d)| {
                    (
                        x + width * ((128 - count + i) as f32 + 0.5) / 128.0,
                        top + height * (1.0 - (value(d) / maximum) as f32),
                    )
                })
                .collect();
            let c = if graph == 1 {
                rgba(100, 190, 255, 255)
            } else {
                rgba(120, 230, 160, 255)
            };
            self.line(&pts, lw, c, top + height, 90);
        }
        // The lows: average (green), 1% low (yellow), 0.1% low (red).
        let colour = [
            rgba(120, 230, 160, 255),
            rgba(255, 210, 90, 255),
            rgba(255, 110, 100, 255),
        ];
        let top = y + line * 4.0 + height * 2.0;
        let maximum = lows
            .iter()
            .flatten()
            .map(|&v| f64::from(v))
            .fold(120.0, f64::max);
        self.text(
            x,
            top - line,
            &format!("Avg / 1% / 0.1% low, 60 s: 0 - {maximum:.0}"),
            rgba(210, 220, 235, 255),
        );
        self.rect(x, top, x + width, top + height, rgba(35, 42, 52, 210));
        let guide = top + height * (1.0 - (60.0 / maximum) as f32);
        self.seg(
            (x, guide),
            (x + width, guide),
            1.0,
            rgba(125, 130, 140, 170),
        );
        let all = s.lows.len();
        let step = width / all as f32;
        for k in (0..3).rev() {
            let pts: Vec<(f32, f32)> = lows
                .iter()
                .enumerate()
                .map(|(i, l)| {
                    (
                        x + step * ((all - lows.len() + i) as f32 + 0.5),
                        top + height * (1.0 - (f64::from(l[k]) / maximum) as f32),
                    )
                })
                .collect();
            self.line(&pts, lw, colour[k], top + height, 0);
        }
    }

    /// The FPS counter in its mode (`APH_FPS`): 1 the summary and the graphs, 2 the compact line.
    pub fn fps_hud(&mut self, mode: c_int) {
        // SAFETY: zeroed is a valid FpsSnap (plain arrays and ints).
        let mut s: Box<FpsSnap> = Box::new(unsafe { std::mem::zeroed() });
        // SAFETY: a valid FpsSnap.
        unsafe { host_present::ph_fps_snap(&raw mut *s) };
        if mode == 2 {
            let adv = self.advances();
            let f = msg_dialog::Font {
                adv: &adv,
                px: self.px(),
                line_h: self.line_h(),
            };
            let ops = fps_hud::compact_layout(&f, cstr(&s.compact));
            self.ops(&ops);
        } else {
            let build = std::env::var("APH_BUILD_LABEL")
                .ok()
                .filter(|b| !b.is_empty());
            self.perf_overlay(&s, build.as_deref());
        }
    }
}

/// A NUL-terminated buffer's text (ASCII from Rust's own writes).
fn cstr(b: &[std::ffi::c_char]) -> &str {
    let n = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    // SAFETY: c_char and u8 have the same layout.
    let bytes = unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<u8>(), n) };
    std::str::from_utf8(bytes).unwrap_or("")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn font() -> Font {
        let mut g = [Glyph::default(); 96];
        for (i, x) in g.iter_mut().enumerate() {
            *x = Glyph {
                x: 8 + 10 * i16::try_from(i).unwrap(),
                y: 0,
                w: 10,
                h: 20,
                xoff: -1,
                adv: 9,
            };
        }
        Font {
            px: 18,
            line_h: 20,
            ascent: 15,
            atlas_w: 1024,
            atlas_h: 64,
            pixels: Vec::new(),
            g,
            gen_: 1,
        }
    }

    #[test]
    fn quads_text_and_overflow() {
        let f = font();
        let mut v = vec![Vtx::default(); 16];
        let mut d = Draw {
            v: &mut v,
            n: 0,
            font: &f,
            aw: 1024.0,
            ah: 64.0,
        };
        d.text(10.0, 5.0, "A B", 7);
        assert_eq!(d.n, 12, "a space draws nothing");
        assert_eq!(d.text_w("A B"), 27.0);
        assert_eq!(
            d.v[0],
            Vtx {
                x: 9.0,
                y: 5.0,
                u: 338.0 / 1024.0,
                v: 0.0,
                rgba: 7
            },
            "'A' cell at x 8 + 10 * 33"
        );
        assert_eq!(d.v[6].x, 27.0, "B two advances on");
        d.rect(0.0, 0.0, 1.0, 1.0, 1);
        assert_eq!(d.n, 12, "no room: dropped");
        d.tri([(0.0, 0.0, 0); 3]);
        assert_eq!(d.n, 15);
    }

    #[test]
    fn a_clip_cuts_pictures_and_drops_what_is_outside() {
        let f = font();
        let mut v = vec![Vtx::default(); 64];
        let mut d = Draw {
            v: &mut v,
            n: 0,
            font: &f,
            aw: 1024.0,
            ah: 64.0,
        };
        d.rect(0.0, 0.0, 5.0, 100.0, 9);
        d.quad(0.0, 0.0, 10.0, 8.0, [0.0; 4], 1); // above
        d.quad(0.0, 0.0, 10.0, 40.0, [0.0, 0.0, 1.0, 1.0], 2); // across the top
        d.quad(0.0, 30.0, 10.0, 40.0, [0.0, 0.0, 1.0, 1.0], 3); // inside
        d.quad(0.0, 50.0, 10.0, 60.0, [0.0; 4], 4); // below
        d.clip_rows(6, 10.0, 50.0);
        assert_eq!(d.n, 18);
        assert_eq!(d.v[2].y, 100.0, "drawn before");
        assert_eq!((d.v[6].y, d.v[6].v), (10.0, 0.25));
        assert_eq!((d.v[8].y, d.v[8].v), (40.0, 1.0));
        assert_eq!((d.v[12].y, d.v[12].rgba), (30.0, 3));
    }

    #[test]
    fn graphs_fit_and_draw() {
        let f = font();
        let mut v = vec![Vtx::default(); 60_000];
        let mut d = Draw {
            v: &mut v,
            n: 0,
            font: &f,
            aw: 1024.0,
            ah: 64.0,
        };
        // SAFETY: zeroed is valid.
        let mut s: FpsSnap = unsafe { std::mem::zeroed() };
        s.nbars = 128;
        s.bars = [16.7; 128];
        s.nlows = 40;
        d.perf_overlay(&s, Some("build 1"));
        let used = d.n;
        assert!(used > 128 * 6 * 2 && used < 20_000, "{used}");
        assert!(
            d.v[..used]
                .iter()
                .all(|p| p.x.is_finite() && p.y.is_finite())
        );
    }
}
