//! The Settings menu's lettering: the game's own menu letters when it has given them ([`use_game`]),
//! else Barlow (SIL Open Font License, `assets/fonts`), at the sizes a screen needs, in the overlay's atlas under the host UI's own font, and the text and shapes
//! drawn with it. The same letters on every platform, where `host_font` takes each one's own.
//!
//! The letters go in when the menu first opens and again when their size changes
//! ([`install`]); a game whose menu never opens never pays for them.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use ab_glyph::{Font as _, FontRef, ScaleFont as _};

use crate::host_draw::Draw;
use crate::host_font::{Font, Glyph};

use super::swf_font::{Drawn, SwfFont};

/// How a line of text looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    Title,
    /// The page picked, on the arc.
    Page,
    Row,
    Help,
    Small,
}

const REGULAR: &[u8] = include_bytes!("../../assets/fonts/Barlow-Regular.ttf");
const SEMIBOLD: &[u8] = include_bytes!("../../assets/fonts/BarlowCondensed-SemiBold.ttf");
const BOLD: &[u8] = include_bytes!("../../assets/fonts/BarlowCondensed-Bold.ttf");

/// Each [`Style`]'s font and size, in the menu's units (1080 to a screen's height).
const STYLES: [(&[u8], f32); 5] = [
    (BOLD, 54.0),
    (BOLD, 42.0),
    (SEMIBOLD, 34.0),
    (REGULAR, 28.0),
    (REGULAR, 24.0),
];
/// The same in the game's letters, `true` the wide ones its titles have.
const GAME_STYLES: [(bool, f32); 5] = [
    (true, 45.0),
    (true, 34.0),
    (false, 34.0),
    (false, 33.0),
    (true, 27.0),
];

/// The game's menu letters: the wide ones for titles, and the plain ones.
struct GameFonts {
    title: SwfFont,
    body: SwfFont,
}
static GAME: Mutex<Option<Arc<GameFonts>>> = Mutex::new(None);

/// Draws the menu in the game's own letters from now on. For the game, before the menu opens.
pub fn use_game(title: SwfFont, body: SwfFont) {
    *GAME.lock().unwrap_or_else(PoisonError::into_inner) =
        Some(Arc::new(GameFonts { title, body }));
}

fn game_fonts() -> Option<Arc<GameFonts>> {
    GAME.lock().unwrap_or_else(PoisonError::into_inner).clone()
}

/// A font at one size.
enum Source<'a> {
    Ttf(ab_glyph::PxScaleFont<&'a FontRef<'a>>),
    Game(&'a SwfFont, f32),
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "whole pixels"
)]
impl Source<'_> {
    /// How far the letters go above the line and below it.
    fn reach(&self) -> (f32, f32) {
        match self {
            Self::Ttf(f) => (f.ascent(), -f.descent()),
            Self::Game(f, em) => (f.ascent * em, f.descent * em),
        }
    }
    fn advance(&self, c: char) -> f32 {
        match self {
            Self::Ttf(f) => f.h_advance(f.glyph_id(c)),
            Self::Game(f, em) => f.advance(if f.has(c) { c } else { '?' }) * em,
        }
    }
    fn draw(&self, c: char) -> Option<Drawn> {
        match self {
            Self::Ttf(f) => {
                let g = f.outline_glyph(f.scaled_glyph(c))?;
                let b = g.px_bounds();
                let (w, h) = (b.width() as usize, b.height() as usize);
                let mut cover = vec![0.0; w * h];
                g.draw(|x, y, v| {
                    if let Some(p) = cover.get_mut(y as usize * w + x as usize) {
                        *p = v;
                    }
                });
                Some(Drawn {
                    x: b.min.x as i32,
                    y: b.min.y as i32,
                    w,
                    h,
                    cover,
                })
            }
            Self::Game(f, em) => f.draw(if f.has(c) { c } else { '?' }, *em),
        }
    }
}

/// What isn't in ASCII or Latin-1.
const MORE: [char; 8] = ['–', '—', '‘', '’', '“', '”', '…', '•'];
const SLOTS: usize = 95 + 96 + MORE.len();

fn slot(c: char) -> usize {
    match c {
        ' '..='~' => c as usize - 32,
        '\u{a0}'..='\u{ff}' => 95 + c as usize - 0xa0,
        _ => MORE
            .iter()
            .position(|&m| m == c)
            .map_or('?' as usize - 32, |i| 95 + 96 + i),
    }
}

fn char_at(slot: usize) -> char {
    let c = |n: usize| u32::try_from(n).ok().and_then(char::from_u32);
    match slot {
        0..95 => c(slot + 32),
        95..191 => c(slot - 95 + 0xa0),
        _ => MORE.get(slot - 191).copied(),
    }
    .unwrap_or('?')
}

/// One style's letters in the atlas.
pub struct Face {
    glyphs: Vec<Glyph>,
    adv: Vec<f32>,
    /// From a line's top to its letters' feet, and the line's height.
    pub ascent: f32,
    pub line_h: f32,
    px: i32,
}

impl Face {
    /// `s`'s width.
    #[must_use]
    pub fn width(&self, s: &str) -> f32 {
        s.chars().map(|c| self.adv[slot(c)]).sum()
    }

    /// `c`'s cell in the atlas, and how far it goes.
    #[must_use]
    pub fn letter(&self, c: char) -> (Glyph, f32) {
        (self.glyphs[slot(c)], self.adv[slot(c)])
    }

    /// `s` in lines at most `w` wide, broken at spaces (a longer word stays whole).
    #[must_use]
    pub fn wrap(&self, s: &str, w: f32) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for word in s.split_whitespace() {
            match out.last_mut() {
                Some(l) if self.width(l) + self.width(" ") + self.width(word) <= w => {
                    l.push(' ');
                    l.push_str(word);
                }
                _ => out.push(word.to_owned()),
            }
        }
        out
    }

    /// `s`, or as much of it as fits in `w` with "…".
    #[must_use]
    pub fn fit(&self, s: &str, w: f32) -> String {
        if self.width(s) <= w {
            return s.to_owned();
        }
        let mut t = s.to_owned();
        while t.pop().is_some() {
            let c = format!("{}…", t.trim_end());
            if self.width(&c) <= w {
                return c;
            }
        }
        String::new()
    }

    /// The letters as the host UI's own font has them (its older screens draw with that), without the
    /// atlas.
    #[must_use]
    pub fn as_font(&self, f: &Font) -> Font {
        let mut g = f.g;
        g[..95].copy_from_slice(&self.glyphs[..95]);
        #[allow(clippy::cast_possible_truncation, reason = "whole pixels")]
        Font {
            px: self.px,
            line_h: self.line_h as i32,
            ascent: self.ascent as i32,
            g,
            atlas_w: f.atlas_w,
            atlas_h: f.atlas_h,
            pixels: Vec::new(),
            gen_: f.gen_,
        }
    }
}

/// Every style at one size.
pub struct Faces {
    faces: [Face; 5],
    /// The size: the pixels 1080 units take, and the atlas it was made for.
    size: u32,
    /// The atlas without them.
    base_h: i32,
    gen_: u32,
}

impl Faces {
    #[must_use]
    pub const fn get(&self, s: Style) -> &Face {
        &self.faces[s as usize]
    }

    /// Whether `f`'s atlas has them.
    #[must_use]
    pub const fn are_in(&self, f: &Font) -> bool {
        self.gen_ == f.gen_
    }
}

static FACES: Mutex<Option<Arc<Faces>>> = Mutex::new(None);
/// Whether something outside the menu has had letters to draw that only these have.
static WANTED: AtomicBool = AtomicBool::new(false);

/// Whether the atlas needs the letters with the menu closed.
#[must_use]
pub fn wanted() -> bool {
    WANTED.load(Ordering::Relaxed)
}

/// The letters for a line the host UI's own font can't write, which has ASCII alone: an accented
/// one. None for the others, and for the frame that first asks: they are in the next one's atlas.
#[must_use]
pub fn faces_for(s: &str, f: &Font) -> Option<Arc<Faces>> {
    if s.is_ascii() {
        return None;
    }
    WANTED.store(true, Ordering::Relaxed);
    faces().filter(|n| n.are_in(f))
}

/// The letters in the atlas now.
#[must_use]
pub fn faces() -> Option<Arc<Faces>> {
    FACES.lock().unwrap_or_else(PoisonError::into_inner).clone()
}

/// Puts the letters for a screen 1080 units of `size` pixels high into `f`'s atlas, unless they
/// are there. True when the atlas changed.
pub fn install(f: &mut Font, size: u32) -> bool {
    let mut now = FACES.lock().unwrap_or_else(PoisonError::into_inner);
    let base_h = match &*now {
        // `gen_` moves on when the font under them is made again, and they are gone with it.
        Some(n) if n.gen_ == f.gen_ => {
            if n.size == size {
                return false;
            }
            n.base_h
        }
        _ => f.atlas_h,
    };
    let Some((faces, pixels)) = usize::try_from(f.atlas_w)
        .ok()
        .and_then(|w| bake(size, w, i32::from(short(base_h))))
    else {
        return false;
    };
    if !f.set_below(base_h, &pixels) {
        return false;
    }
    *now = Some(Arc::new(Faces {
        faces,
        size,
        base_h,
        gen_: f.gen_,
    }));
    true
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "atlas coordinates fit an i16"
)]
const fn short(v: i32) -> i16 {
    v as i16
}

/// Every style's letters in rows of an atlas `w` wide, starting at its row `y0`; the rows.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "whole pixels"
)]
fn bake(size: u32, w: usize, y0: i32) -> Option<([Face; 5], Vec<u8>)> {
    /// Kept clear round a letter: the atlas is read between pixels.
    const PAD: i32 = 1;
    let mut px: Vec<u8> = Vec::new();
    let (mut x, mut y) = (0i32, 0i32);
    let mut faces = Vec::with_capacity(5);
    let game = game_fonts();
    for i in 0..5 {
        let ttf = FontRef::try_from_slice(STYLES[i].0).ok()?;
        let (source, em) = if let Some(g) = &game {
            let (wide, units) = GAME_STYLES[i];
            let em = (units * size as f32 / 1080.0).round().max(6.0);
            (Source::Game(if wide { &g.title } else { &g.body }, em), em)
        } else {
            let em = (STYLES[i].1 * size as f32 / 1080.0).round().max(6.0);
            // The em square `em` pixels high.
            let k = em * ttf.height_unscaled() / ttf.units_per_em()?;
            let scale = ab_glyph::PxScale::from(k);
            (Source::Ttf(ab_glyph::Font::into_scaled(&ttf, scale)), em)
        };
        let (asc, desc) = source.reach();
        let (asc, desc) = (asc.ceil() as i32, desc.ceil() as i32);
        let row_h = asc + desc + 2 * PAD;
        // The big ones are for page names: plain letters.
        let n = if i < 2 { 95 } else { SLOTS };
        let (mut glyphs, mut adv) = (vec![Glyph::default(); SLOTS], vec![0.0; SLOTS]);
        if x > 0 {
            (x, y) = (0, px.len() as i32 / w as i32);
        }
        px.resize((y + row_h) as usize * w, 0);
        for s in (0..n).chain(191..SLOTS) {
            let c = char_at(s);
            adv[s] = source.advance(c);
            glyphs[s].adv = short(adv[s].round() as i32);
            let Some(g) = source.draw(c) else {
                continue;
            };
            let gw = g.w as i32 + 2 * PAD;
            if x + gw > w as i32 {
                (x, y) = (0, y + row_h);
                px.resize((y + row_h) as usize * w, 0);
            }
            let top = y + PAD + asc + g.y;
            for (gy, line) in (0..).zip(g.cover.chunks_exact(g.w.max(1))) {
                let row = top + gy;
                if !(y..y + row_h).contains(&row) {
                    continue;
                }
                let at = row as usize * w + (x + PAD) as usize;
                for (p, v) in px[at..].iter_mut().zip(line) {
                    *p = v.clamp(0.0, 1.0).mul_add(255.0, 0.5) as u8;
                }
            }
            glyphs[s] = Glyph {
                x: short(x),
                y: short(y0 + y),
                w: short(gw),
                h: short(row_h),
                xoff: short(g.x - PAD),
                adv: short(adv[s].round() as i32),
            };
            x += gw;
        }
        if n < SLOTS {
            for s in 95..191 {
                (glyphs[s], adv[s]) = (glyphs[slot('?')], adv[slot('?')]);
            }
        }
        faces.push(Face {
            glyphs,
            adv,
            ascent: (asc + PAD) as f32,
            line_h: row_h as f32,
            px: em as i32,
        });
    }
    // A clear row, so the pictures below don't show at the feet of the last ones.
    px.resize(px.len() + w, 0);
    Some((faces.try_into().ok()?, px))
}

/// A corner's points: enough that it looks round at `r` pixels.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a handful of points"
)]
fn corner_points(r: f32) -> usize {
    (r.sqrt() as usize + 3).clamp(4, 16)
}

impl Draw<'_> {
    /// `s` from `x`, its feet on `base`.
    pub fn line_of(&mut self, f: &Face, x: f32, base: f32, s: &str, c: u32) {
        let (iw, ih) = (1.0 / self.aw, 1.0 / self.ah);
        let y = (base - f.ascent).round();
        let mut x = x;
        for ch in s.chars() {
            let i = slot(ch);
            let g = f.glyphs[i];
            if g.w > 0 {
                let [gx, gy, gw, gh] = [g.x, g.y, g.w, g.h].map(f32::from);
                let x0 = x.round() + f32::from(g.xoff);
                let uv = [gx * iw, gy * ih, (gx + gw) * iw, (gy + gh) * ih];
                self.quad(x0, y, x0 + gw, y + gh, uv, c);
            }
            x += f.adv[i];
        }
    }

    /// `s` ending at `x`.
    pub fn line_to(&mut self, f: &Face, x: f32, base: f32, s: &str, c: u32) {
        self.line_of(f, x - f.width(s), base, s, c);
    }

    /// `s` with its middle at `x`.
    pub fn line_mid(&mut self, f: &Face, x: f32, base: f32, s: &str, c: u32) {
        self.line_of(f, f.width(s).mul_add(-0.5, x), base, s, c);
    }

    /// A filled shape with no dents, its points in order either way round, with a soft edge a
    /// pixel wide.
    pub fn shape(&mut self, p: &[(f32, f32)], c: u32) {
        let n = p.len();
        if n < 3 {
            return;
        }
        let area: f32 = (0..n)
            .map(|i| {
                let (a, b) = (p[i], p[(i + 1) % n]);
                a.0.mul_add(b.1, -(b.0 * a.1))
            })
            .sum();
        let side = if area > 0.0 { 1.0 } else { -1.0 };
        // Each corner's way out: between its two sides' normals.
        let normal = |a: (f32, f32), b: (f32, f32)| {
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let l = dx.hypot(dy).max(1e-4);
            (dy / l * side, -dx / l * side)
        };
        let out: Vec<(f32, f32)> = (0..n)
            .map(|i| {
                let (a, b) = (
                    normal(p[(i + n - 1) % n], p[i]),
                    normal(p[i], p[(i + 1) % n]),
                );
                let (x, y) = (a.0 + b.0, a.1 + b.1);
                let k = 1.0 / x.mul_add(x, y * y).mul_add(0.5, 0.0).max(0.25);
                (x * k, y * k)
            })
            .collect();
        let at = |i: usize, k: f32| (out[i].0.mul_add(k, p[i].0), out[i].1.mul_add(k, p[i].1));
        let clear = c & 0x00FF_FFFF;
        let v = |q: (f32, f32), c: u32| (q.0, q.1, c);
        for i in 1..n - 1 {
            self.tri([v(at(0, -0.5), c), v(at(i, -0.5), c), v(at(i + 1, -0.5), c)]);
        }
        for i in 0..n {
            let j = (i + 1) % n;
            let (a, b, x, y) = (at(i, -0.5), at(j, -0.5), at(i, 0.5), at(j, 0.5));
            self.tri([v(a, c), v(x, clear), v(y, clear)]);
            self.tri([v(a, c), v(y, clear), v(b, c)]);
        }
    }

    /// A filled box with round corners.
    #[allow(clippy::many_single_char_names, reason = "a box")]
    #[allow(clippy::cast_precision_loss, reason = "a handful of points")]
    pub fn round_box(&mut self, [x0, y0, x1, y1]: [f32; 4], r: f32, c: u32) {
        let r = r.min((x1 - x0) * 0.5).min((y1 - y0) * 0.5).max(0.0);
        let n = corner_points(r);
        let quarter = std::f32::consts::FRAC_PI_2;
        let mut p = Vec::with_capacity(n * 4);
        for (k, (cx, cy)) in [
            (x1 - r, y1 - r),
            (x0 + r, y1 - r),
            (x0 + r, y0 + r),
            (x1 - r, y0 + r),
        ]
        .into_iter()
        .enumerate()
        {
            for i in 0..n {
                let a = quarter * (k as f32 + i as f32 / (n - 1) as f32);
                p.push((r.mul_add(a.cos(), cx), r.mul_add(a.sin(), cy)));
            }
        }
        self.shape(&p, c);
    }

    pub fn disc(&mut self, x: f32, y: f32, r: f32, c: u32) {
        self.round_box([x - r, y - r, x + r, y + r], r, c);
    }

    /// Part of a circle's line, `w` wide, from angle `a` to `b`.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        reason = "a handful of points"
    )]
    pub fn arc(&mut self, (cx, cy, r): (f32, f32, f32), (a, b): (f32, f32), w: f32, c: u32) {
        let n = ((r * (b - a).abs() / 14.0) as usize).clamp(12, 250);
        let p: Vec<(f32, f32)> = (0..=n)
            .map(|i| {
                let t = (b - a).mul_add(i as f32 / n as f32, a);
                (r.mul_add(t.cos(), cx), r.mul_add(t.sin(), cy))
            })
            .collect();
        self.line(&p, w, c, 0.0, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letters_go_in_below_the_font_once_a_size() {
        let mut f = crate::host_ui::picture::font(24);
        let (h, g) = (f.atlas_h, f.gen_);
        assert!(install(&mut f, 1080));
        assert!(f.atlas_h > h && f.gen_ != g);
        let (tall, gen_) = (f.atlas_h, f.gen_);
        assert!(!install(&mut f, 1080), "they are there");
        assert_eq!(f.gen_, gen_);
        assert!(install(&mut f, 720));
        assert!(
            f.atlas_h < tall && f.atlas_h > h,
            "in place of the old ones"
        );
        let faces = faces().unwrap();
        let row = faces.get(Style::Row);
        assert!(row.width("MM") > row.width("ii"));
        assert!(row.adv[slot('é')] > 0.0 && row.adv[slot('…')] > 0.0);
        let lines = row.wrap("one two three four", row.width("one two ") + 1.0);
        assert!(lines.len() > 1 && lines.join(" ") == "one two three four");
        assert!(row.fit("a long name", row.width("a long")).ends_with('…'));

        // A line outside the menu: accented, it is all there, in these letters.
        let mut v = vec![crate::host_draw::Vtx::default(); 600];
        let mut d = Draw {
            v: &mut v,
            n: 0,
            font: &f,
            aw: 1024.0,
            ah: 4096.0,
        };
        let help = faces.get(Style::Help);
        d.text(0.0, 0.0, "irrégulières ?", 7);
        assert_eq!(d.n, 13 * 6, "every letter but the space");
        assert_eq!(d.text_w("irrégulières"), help.width("irrégulières"));
        assert!(wanted(), "kept with the menu closed");
        let e = help.letter('é').0;
        assert_eq!(d.v[3 * 6].u, f32::from(e.x) / 1024.0);
        d.n = 0;
        d.text(0.0, 0.0, "plain", 7);
        assert_eq!(d.v[0].u, f32::from(f.g['p' as usize - 32].x) / 1024.0);
    }

    #[test]
    fn every_letter_has_its_slot() {
        for i in 0..SLOTS {
            assert_eq!(slot(char_at(i)), i);
        }
        assert_eq!(slot('漢'), slot('?'));
    }
}
