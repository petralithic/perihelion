//! A game's own menu letters, read from its Scaleform movies: the outlines of an embedded font
//! (`DefineFont3`), drawn at the size a screen needs. Read from the player's copy of the game at
//! run time, so nothing of it is in this program.

use std::collections::HashMap;

use ab_glyph_rasterizer::{Point, Rasterizer, point};

/// `DefineFont3`'s em square: 1024 units, in twentieths.
const EM: f32 = 20_480.0;

/// One stroke of an outline, from where the last one ended.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    Move(f32, f32),
    Line(f32, f32),
    Curve([f32; 4]),
}

#[derive(Clone, Debug, Default)]
struct Outline {
    steps: Vec<Step>,
    advance: f32,
}

/// An embedded font. Lengths are in ems, down is positive.
#[derive(Clone, Debug)]
pub struct SwfFont {
    pub ascent: f32,
    pub descent: f32,
    glyphs: HashMap<char, Outline>,
}

/// A letter's pixels: where its box starts from the pen, its size, how much of each is covered.
pub struct Drawn {
    pub x: i32,
    pub y: i32,
    pub w: usize,
    pub h: usize,
    pub cover: Vec<f32>,
}

/// Bits, the highest first, as a movie packs its shapes.
struct Bits<'a> {
    b: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn u(&mut self, n: u32) -> Option<u32> {
        let mut v = 0;
        for _ in 0..n {
            let byte = *self.b.get(self.at / 8)?;
            v = v << 1 | u32::from(byte >> (7 - self.at % 8) & 1);
            self.at += 1;
        }
        Some(v)
    }
    #[allow(clippy::cast_precision_loss, reason = "a font's coordinates")]
    fn s(&mut self, n: u32) -> Option<f32> {
        let v = self.u(n)?;
        let v = if n > 0 && n < 32 && v >> (n - 1) & 1 == 1 {
            v.cast_signed() - (1 << n)
        } else {
            v.cast_signed()
        };
        Some(v as f32)
    }
}

fn u16_at(b: &[u8], at: usize) -> Option<usize> {
    Some(usize::from(u16::from_le_bytes([
        *b.get(at)?,
        *b.get(at + 1)?,
    ])))
}

fn i16_at(b: &[u8], at: usize) -> Option<f32> {
    Some(f32::from(i16::from_le_bytes([
        *b.get(at)?,
        *b.get(at + 1)?,
    ])))
}

fn u32_at(b: &[u8], at: usize) -> Option<usize> {
    let v = u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?);
    usize::try_from(v).ok()
}

/// One letter's outline, in ems.
fn outline(b: &[u8]) -> Option<Vec<Step>> {
    let mut r = Bits { b, at: 0 };
    let (fill, line) = (r.u(4)?, r.u(4)?);
    let (mut x, mut y) = (0.0f32, 0.0f32);
    let mut steps = Vec::new();
    loop {
        if r.u(1)? == 0 {
            let flags = r.u(5)?;
            if flags == 0 {
                return Some(steps);
            }
            // New styles are not for letters.
            if flags & 16 != 0 {
                return None;
            }
            if flags & 1 != 0 {
                let n = r.u(5)?;
                (x, y) = (r.s(n)?, r.s(n)?);
                steps.push(Step::Move(x / EM, y / EM));
            }
            for (bit, n) in [(2, fill), (4, fill), (8, line)] {
                if flags & bit != 0 {
                    r.u(n)?;
                }
            }
        } else if r.u(1)? == 1 {
            let n = r.u(4)? + 2;
            if r.u(1)? == 1 {
                (x, y) = (x + r.s(n)?, y + r.s(n)?);
            } else if r.u(1)? == 1 {
                y += r.s(n)?;
            } else {
                x += r.s(n)?;
            }
            steps.push(Step::Line(x / EM, y / EM));
        } else {
            let n = r.u(4)? + 2;
            let (cx, cy) = (x + r.s(n)?, y + r.s(n)?);
            (x, y) = (cx + r.s(n)?, cy + r.s(n)?);
            steps.push(Step::Curve([cx / EM, cy / EM, x / EM, y / EM]));
        }
    }
}

/// The body of a `DefineFont3` tag, when its font is called `name`.
fn font(b: &[u8], name: &str) -> Option<SwfFont> {
    let flags = *b.get(2)?;
    let len = usize::from(*b.get(4)?);
    let called = b.get(5..5 + len)?;
    if called.split(|&c| c == 0).next()? != name.as_bytes() {
        return None;
    }
    let mut at = 5 + len;
    let n = u16_at(b, at)?;
    at += 2;
    // Without a layout a letter has no width.
    if n == 0 || flags & 0x80 == 0 {
        return None;
    }
    let table = at;
    let wide = flags & 8 != 0;
    let offset = |i: usize| {
        let v = if wide {
            u32_at(b, table + i * 4)?
        } else {
            u16_at(b, table + i * 2)?
        };
        Some(table + v)
    };
    let codes = offset(n)?;
    let layout = codes + n * 2;
    let mut glyphs = HashMap::with_capacity(n);
    for i in 0..n {
        let code = u16_at(b, codes + i * 2)?;
        let (from, to) = (offset(i)?, offset(i + 1)?);
        let Some(c) = u32::try_from(code).ok().and_then(char::from_u32) else {
            continue;
        };
        glyphs.insert(
            c,
            Outline {
                steps: outline(b.get(from..to)?)?,
                advance: i16_at(b, layout + 6 + i * 2)? / EM,
            },
        );
    }
    Some(SwfFont {
        ascent: i16_at(b, layout)? / EM,
        descent: i16_at(b, layout + 2)? / EM,
        glyphs,
    })
}

impl SwfFont {
    /// The font called `name` in an uncompressed movie (`FWS`, `GFX`).
    #[must_use]
    pub fn read(movie: &[u8], name: &str) -> Option<Self> {
        if !matches!(movie.get(..3)?, b"FWS" | b"GFX") {
            return None;
        }
        // Past the header: a box, five bits for how many each side takes, the rate, the count.
        let bits = usize::from(*movie.get(8)? >> 3);
        let mut at = 8 + (5 + 4 * bits).div_ceil(8) + 4;
        loop {
            let head = u16_at(movie, at)?;
            at += 2;
            let mut len = head & 63;
            if len == 63 {
                len = u32_at(movie, at)?;
                at += 4;
            }
            let body = movie.get(at..at.checked_add(len)?)?;
            match head >> 6 {
                0 => return None,
                75 => {
                    if let Some(f) = font(body, name) {
                        return Some(f);
                    }
                }
                _ => {}
            }
            at += len;
        }
    }

    #[must_use]
    pub fn has(&self, c: char) -> bool {
        self.glyphs.contains_key(&c)
    }

    /// How far a letter moves the pen, in ems.
    #[must_use]
    pub fn advance(&self, c: char) -> f32 {
        self.glyphs.get(&c).map_or(0.0, |g| g.advance)
    }

    /// A letter `em` pixels to the em, its pen at 0 on the line; none for a blank.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        reason = "a letter's pixels"
    )]
    #[must_use]
    pub fn draw(&self, c: char, em: f32) -> Option<Drawn> {
        let steps = &self.glyphs.get(&c)?.steps;
        let (mut lo, mut hi) = ((f32::MAX, f32::MAX), (f32::MIN, f32::MIN));
        let mut seen = |x: f32, y: f32| {
            lo = (lo.0.min(x), lo.1.min(y));
            hi = (hi.0.max(x), hi.1.max(y));
        };
        for s in steps {
            match *s {
                Step::Move(x, y) | Step::Line(x, y) => seen(x, y),
                Step::Curve([a, b, x, y]) => {
                    seen(a, b);
                    seen(x, y);
                }
            }
        }
        if hi.0 <= lo.0 || hi.1 <= lo.1 {
            return None;
        }
        let (x0, y0) = ((lo.0 * em).floor(), (lo.1 * em).floor());
        let w = ((hi.0 * em).ceil() - x0) as usize + 1;
        let h = ((hi.1 * em).ceil() - y0) as usize + 1;
        if w > 4096 || h > 4096 {
            return None;
        }
        let at = |x: f32, y: f32| point(x.mul_add(em, -x0), y.mul_add(em, -y0));
        let mut r = Rasterizer::new(w, h);
        let mut pen: Point = point(0.0, 0.0);
        for s in steps {
            match *s {
                Step::Move(x, y) => pen = at(x, y),
                Step::Line(x, y) => {
                    r.draw_line(pen, at(x, y));
                    pen = at(x, y);
                }
                Step::Curve([a, b, x, y]) => {
                    r.draw_quad(pen, at(a, b), at(x, y));
                    pen = at(x, y);
                }
            }
        }
        let mut cover = vec![0.0; w * h];
        r.for_each_pixel(|i, v| cover[i] = v.abs().min(1.0));
        Some(Drawn {
            x: x0 as i32,
            y: y0 as i32,
            w,
            h,
            cover,
        })
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Bits as a movie writes them.
    #[derive(Default)]
    struct Out(Vec<bool>);
    impl Out {
        fn u(&mut self, v: i32, n: u32) -> &mut Self {
            for i in (0..n).rev() {
                self.0.push(v >> i & 1 == 1);
            }
            self
        }
        fn bytes(&self) -> Vec<u8> {
            self.0
                .chunks(8)
                .map(|c| {
                    c.iter()
                        .enumerate()
                        .fold(0, |b, (i, &on)| b | u8::from(on) << (7 - i))
                })
                .collect()
        }
    }

    /// A movie with one font, "Blocks": 'A' a block half an em wide standing on the line, one em
    /// high, and a blank.
    pub fn movie() -> Vec<u8> {
        let mut a = Out::default();
        a.u(1, 4).u(0, 4);
        a.u(0, 1).u(0b00011, 5).u(16, 5).u(0, 16).u(0, 16).u(1, 1);
        for (vertical, d) in [(1, -20_480), (0, 10_240), (1, 20_480), (0, -10_240)] {
            a.u(0b11, 2).u(14, 4).u(0, 1).u(vertical, 1).u(d, 16);
        }
        a.u(0, 6);
        let a = a.bytes();
        let mut blank = Out::default();
        blank.u(1, 4).u(0, 4).u(0, 6);
        let blank = blank.bytes();
        let mut b = vec![1, 0, 0x84, 0, 7];
        b.extend(b"Blocks\0");
        b.extend(2u16.to_le_bytes());
        let mut at = 6u16;
        for l in [a.len(), blank.len(), 0] {
            b.extend(at.to_le_bytes());
            at += u16::try_from(l).unwrap();
        }
        b.extend(a);
        b.extend(blank);
        for v in [65i16, 32, 16_384, 4096, 0, 12_288, 6144] {
            b.extend(v.to_le_bytes());
        }
        let mut m = b"GFX\x08\0\0\0\0\0\0\0\0\0".to_vec();
        m.extend((75u16 << 6 | 63).to_le_bytes());
        m.extend(u32::try_from(b.len()).unwrap().to_le_bytes());
        m.extend(b);
        m.extend([0, 0]);
        m
    }

    #[test]
    fn a_letter_is_drawn_from_the_movies_outline() {
        let m = movie();
        assert!(SwfFont::read(&m, "Other").is_none());
        let f = SwfFont::read(&m, "Blocks").expect("the font");
        assert!((f.ascent - 0.8).abs() < 1e-6 && (f.descent - 0.2).abs() < 1e-6);
        assert!((f.advance('A') - 0.6).abs() < 1e-6 && (f.advance(' ') - 0.3).abs() < 1e-6);
        assert!(f.has('A') && !f.has('B') && f.draw(' ', 20.0).is_none());
        let d = f.draw('A', 20.0).expect("a block");
        assert_eq!((d.x, d.y), (0, -20));
        for y in 0..20 {
            for x in 0..10 {
                assert!((d.cover[y * d.w + x] - 1.0).abs() < 1e-3, "{x} {y}");
            }
        }
        assert!(d.cover[10].abs() < 1e-3, "nothing past it");
    }

    #[test]
    fn a_cut_movie_has_no_font() {
        let m = movie();
        for n in 0..m.len() - 2 {
            let _ = SwfFont::read(&m[..n], "Blocks");
        }
        assert!(SwfFont::read(&m[..60], "Blocks").is_none());
    }
}
