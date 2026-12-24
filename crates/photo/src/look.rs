//! Looks: each one a colour matrix, plus how the panel's sliders fold into it.
//!
//! A look is a 3x4 matrix in display space (each output channel a weighted sum of red, green
//! and blue plus an offset). Strength blends it with the identity; saturation, temperature
//! and tint are matrices too, so [`grade`] multiplies the lot into one matrix on the CPU and
//! the post pass does one multiply-add per pixel for any combination.

/// A 3x4 colour matrix: `out[i] = m[i][0] * r + m[i][1] * g + m[i][2] * b + m[i][3]`.
pub type Matrix = [[f32; 4]; 3];

/// Rec. 709 luma weights.
const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// The identity matrix.
pub const IDENTITY: Matrix = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

/// The looks in panel order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Look {
    /// The game's own colours.
    #[default]
    Natural,
    /// More colour and a little more contrast.
    Vivid,
    /// Golden-hour warmth.
    Warm,
    /// Blue, wintry light.
    Cool,
    /// Warm skin and highlights against teal shadows.
    Cinematic,
    /// Lifted blacks and softened colour, like an old print.
    Faded,
    /// Brown monochrome.
    Sepia,
    /// Neutral black and white.
    Mono,
    /// Hard black and white.
    Noir,
    /// Silver-retained film: low colour, strong contrast.
    Bleach,
    /// Cross-processed: yellow highlights, cyan-green shadows.
    Cross,
    /// False colour: foliage glows pale, skies go dark.
    Infrared,
    /// Saturated magenta and cyan.
    Neon,
    /// A soft glow over everything.
    Dreamy,
    /// Ink lines and flat colour.
    Comic,
    /// Chunky pixels in few colours.
    Retro,
}

impl Look {
    /// Every look, in panel order.
    pub const ALL: [Self; 16] = [
        Self::Natural,
        Self::Vivid,
        Self::Warm,
        Self::Cool,
        Self::Cinematic,
        Self::Faded,
        Self::Sepia,
        Self::Mono,
        Self::Noir,
        Self::Bleach,
        Self::Cross,
        Self::Infrared,
        Self::Neon,
        Self::Dreamy,
        Self::Comic,
        Self::Retro,
    ];

    /// The panel's name for it.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Natural => "Natural",
            Self::Vivid => "Vivid",
            Self::Warm => "Warm",
            Self::Cool => "Cool",
            Self::Cinematic => "Cinematic",
            Self::Faded => "Faded",
            Self::Sepia => "Sepia",
            Self::Mono => "Black and white",
            Self::Noir => "Noir",
            Self::Bleach => "Bleach bypass",
            Self::Cross => "Cross process",
            Self::Infrared => "Infrared",
            Self::Neon => "Neon",
            Self::Dreamy => "Dreamy",
            Self::Comic => "Comic",
            Self::Retro => "Retro",
        }
    }

    /// What the look does beyond its matrix (`post.hlsl`): 0 nothing, 1 glow, 2 ink, 3 pixels.
    #[must_use]
    pub const fn effect(self) -> f32 {
        match self {
            Self::Dreamy => 1.0,
            Self::Comic => 2.0,
            Self::Retro => 3.0,
            _ => 0.0,
        }
    }

    /// The look's matrix and the contrast it adds (1.0 for none).
    #[must_use]
    pub fn matrix(self) -> (Matrix, f32) {
        match self {
            Self::Natural => (IDENTITY, 1.0),
            Self::Vivid => (saturation(1.35), 1.08),
            Self::Warm => (mul(&balance(0.55, 0.05), &saturation(1.05)), 1.0),
            Self::Cool => (mul(&balance(-0.55, -0.05), &saturation(0.95)), 1.0),
            Self::Cinematic => (
                [
                    [1.08, 0.02, -0.06, 0.01],
                    [-0.02, 1.0, 0.04, 0.0],
                    [-0.04, 0.06, 0.94, 0.04],
                ],
                1.12,
            ),
            Self::Faded => (offset(&saturation(0.7), 0.06), 0.88),
            Self::Sepia => (tinted_mono([1.07, 0.84, 0.62]), 1.04),
            Self::Mono => (tinted_mono([1.0, 1.0, 1.0]), 1.0),
            Self::Noir => (tinted_mono([1.0, 1.0, 1.0]), 1.45),
            Self::Bleach => (saturation(0.45), 1.3),
            Self::Cross => (
                [
                    [1.1, 0.05, -0.1, 0.02],
                    [0.0, 1.05, 0.0, 0.0],
                    [-0.08, 0.1, 0.78, 0.08],
                ],
                1.15,
            ),
            Self::Infrared => (
                [
                    [0.1, 1.3, -0.35, 0.0],
                    [0.45, 0.35, 0.15, 0.0],
                    [0.15, 0.35, 0.5, 0.0],
                ],
                1.1,
            ),
            Self::Neon => (mul(&saturation(1.6), &balance(-0.2, 0.45)), 1.15),
            Self::Dreamy => (mul(&balance(0.2, 0.1), &saturation(1.05)), 0.95),
            Self::Comic => (saturation(1.4), 1.15),
            Self::Retro => (saturation(1.15), 1.05),
        }
    }
}

/// The panel's colour sliders, each in -1 to 1 except strength (0 to 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sliders {
    /// How much of the look: 0 is the game's colours, 1 the full look.
    pub strength: f32,
    /// -1 grey to 1 double colour.
    pub saturation: f32,
    /// -1 cool to 1 warm.
    pub temperature: f32,
    /// -1 green to 1 magenta.
    pub tint: f32,
    /// -1 flat to 1 punchy, added to the look's own contrast.
    pub contrast: f32,
}

impl Default for Sliders {
    fn default() -> Self {
        Self {
            strength: 1.0,
            saturation: 0.0,
            temperature: 0.0,
            tint: 0.0,
            contrast: 0.0,
        }
    }
}

/// One matrix and one contrast for the post pass: the look blended by strength, then white
/// balance, then saturation.
#[must_use]
pub fn grade(look: Look, s: &Sliders) -> (Matrix, f32) {
    let (m, look_contrast) = look.matrix();
    let k = s.strength.clamp(0.0, 1.0);
    let blended = lerp(&IDENTITY, &m, k);
    let wb = balance(s.temperature.clamp(-1.0, 1.0), s.tint.clamp(-1.0, 1.0));
    let sat = saturation(1.0 + s.saturation.clamp(-1.0, 1.0));
    let contrast =
        k.mul_add(look_contrast - 1.0, 1.0) * 0.5f32.mul_add(s.contrast.clamp(-1.0, 1.0), 1.0);
    (mul(&sat, &mul(&wb, &blended)), contrast)
}

/// Saturation `s` around Rec. 709 luma: 0 is grey, 1 unchanged.
#[must_use]
pub fn saturation(s: f32) -> Matrix {
    let mut m = [[0.0; 4]; 3];
    for (i, row) in m.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().take(3).enumerate() {
            *v = (1.0 - s).mul_add(LUMA[j], if i == j { s } else { 0.0 });
        }
    }
    m
}

/// White balance: `temp` -1 cool to 1 warm, `tint` -1 green to 1 magenta, at most 12% a
/// channel.
#[must_use]
pub const fn balance(temp: f32, tint: f32) -> Matrix {
    let r = 0.12f32.mul_add(temp, 1.0);
    let b = (-0.12f32).mul_add(temp, 1.0);
    let g = (-0.08f32).mul_add(tint, 1.0);
    [[r, 0.0, 0.0, 0.0], [0.0, g, 0.0, 0.0], [0.0, 0.0, b, 0.0]]
}

/// Luma times a tone per channel.
fn tinted_mono(tone: [f32; 3]) -> Matrix {
    let mut m = [[0.0; 4]; 3];
    for (row, t) in m.iter_mut().zip(tone) {
        for (v, l) in row.iter_mut().zip(LUMA) {
            *v = t * l;
        }
    }
    m
}

/// `m` with `o` added to every channel (lifted blacks).
fn offset(m: &Matrix, o: f32) -> Matrix {
    let mut r = *m;
    for row in &mut r {
        row[3] += o;
    }
    r
}

fn lerp(a: &Matrix, b: &Matrix, t: f32) -> Matrix {
    let mut r = [[0.0; 4]; 3];
    for i in 0..3 {
        for j in 0..4 {
            r[i][j] = (b[i][j] - a[i][j]).mul_add(t, a[i][j]);
        }
    }
    r
}

/// `a * b` as affine maps: `b` first, then `a`.
#[must_use]
pub fn mul(a: &Matrix, b: &Matrix) -> Matrix {
    let mut r = [[0.0; 4]; 3];
    for i in 0..3 {
        for j in 0..4 {
            let mut v = if j == 3 { a[i][3] } else { 0.0 };
            for (k, bk) in b.iter().enumerate() {
                v = a[i][k].mul_add(bk[j], v);
            }
            r[i][j] = v;
        }
    }
    r
}

/// `m` applied to one colour, as the post pass does it.
#[must_use]
pub fn apply(m: &Matrix, c: [f32; 3]) -> [f32; 3] {
    let mut o = [0.0; 3];
    for (out, row) in o.iter_mut().zip(m) {
        *out = row[2].mul_add(c[2], row[1].mul_add(c[1], row[0].mul_add(c[0], row[3])));
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
    }

    #[test]
    fn natural_at_rest_is_identity() {
        let (m, c) = grade(Look::Natural, &Sliders::default());
        assert_eq!(m, IDENTITY);
        assert!((c - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn zero_strength_is_the_game_whatever_the_look() {
        let s = Sliders {
            strength: 0.0,
            ..Sliders::default()
        };
        for look in Look::ALL {
            let (m, c) = grade(look, &s);
            assert!(
                close(apply(&m, [0.3, 0.6, 0.9]), [0.3, 0.6, 0.9]),
                "{look:?}"
            );
            assert!((c - 1.0).abs() < 1e-6, "{look:?}");
        }
    }

    #[test]
    fn monochrome_looks_have_no_colour() {
        for look in [Look::Mono, Look::Noir] {
            let o = apply(&look.matrix().0, [0.9, 0.2, 0.4]);
            assert!((o[0] - o[1]).abs() < 1e-6 && (o[1] - o[2]).abs() < 1e-6);
        }
    }

    #[test]
    fn white_stays_white_in_grey_looks_and_saturation() {
        assert!(close(apply(&saturation(0.0), [1.0; 3]), [1.0; 3]));
        assert!(close(apply(&saturation(2.0), [1.0; 3]), [1.0; 3]));
        assert!(close(apply(&Look::Mono.matrix().0, [1.0; 3]), [1.0; 3]));
    }

    #[test]
    fn warm_raises_red_and_lowers_blue() {
        let o = apply(&balance(1.0, 0.0), [0.5; 3]);
        assert!(o[0] > 0.5 && o[2] < 0.5 && (o[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn mul_applies_right_first() {
        let lift = offset(&IDENTITY, 0.1);
        let half = saturation(1.0).map(|r| [r[0] * 0.5, r[1] * 0.5, r[2] * 0.5, r[3]]);
        // (half after lift)(0.2) = (0.2 + 0.1) * 0.5
        assert!(close(apply(&mul(&half, &lift), [0.2; 3]), [0.15; 3]));
    }

    #[test]
    fn every_look_has_a_label_and_keeps_mid_grey_in_range() {
        for look in Look::ALL {
            assert_ne!(look.label(), "");
            let o = apply(&look.matrix().0, [0.5; 3]);
            assert!(o.iter().all(|v| (0.2..0.8).contains(v)), "{look:?} {o:?}");
        }
    }
}
