//! The picture's frame (crop and border) and everything the post pass reads, packed.

use crate::look::{self, Matrix, Sliders};
use crate::panel::Photo;

/// The crop: the largest rectangle of this shape centred in the window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Crop {
    /// The whole window.
    #[default]
    Full,
    /// 2.39:1, anamorphic widescreen.
    Scope,
    /// 1.85:1.
    Flat,
    /// 16:9.
    Wide,
    /// 3:2, a 35 mm frame.
    Film,
    /// 4:3.
    Classic,
    /// 1:1.
    Square,
    /// 4:5, portrait.
    Portrait,
    /// 9:16, a phone held upright.
    Tall,
}

impl Crop {
    /// Every crop, in panel order.
    pub const ALL: [Self; 9] = [
        Self::Full,
        Self::Scope,
        Self::Flat,
        Self::Wide,
        Self::Film,
        Self::Classic,
        Self::Square,
        Self::Portrait,
        Self::Tall,
    ];

    /// The panel's name for it.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Full => "Full window",
            Self::Scope => "2.39:1",
            Self::Flat => "1.85:1",
            Self::Wide => "16:9",
            Self::Film => "3:2",
            Self::Classic => "4:3",
            Self::Square => "1:1",
            Self::Portrait => "4:5",
            Self::Tall => "9:16",
        }
    }

    /// Width over height, or `None` for the whole window.
    #[must_use]
    pub const fn ratio(self) -> Option<f32> {
        match self {
            Self::Full => None,
            Self::Scope => Some(2.39),
            Self::Flat => Some(1.85),
            Self::Wide => Some(16.0 / 9.0),
            Self::Film => Some(1.5),
            Self::Classic => Some(4.0 / 3.0),
            Self::Square => Some(1.0),
            Self::Portrait => Some(0.8),
            Self::Tall => Some(9.0 / 16.0),
        }
    }

    /// The crop in a `w` x `h` window as (x, y, width, height) in whole pixels: what the
    /// picture's read-back keeps.
    #[must_use]
    pub fn pixels(self, w: u32, h: u32) -> (u32, u32, u32, u32) {
        let Some(r) = self.ratio() else {
            return (0, 0, w, h);
        };
        if w == 0 || h == 0 {
            return (0, 0, w, h); // a minimised window
        }
        let (wf, hf) = (w as f32, h as f32);
        let (cw, ch) = if wf / hf > r {
            ((hf * r).round() as u32, h)
        } else {
            (w, (wf / r).round() as u32)
        };
        let (cw, ch) = (cw.clamp(1, w.max(1)), ch.clamp(1, h.max(1)));
        ((w - cw) / 2, (h - ch) / 2, cw, ch)
    }

    /// The crop in 0..1 window coordinates: (x0, y0, x1, y1).
    #[must_use]
    pub fn uv(self, w: u32, h: u32) -> [f32; 4] {
        let (x, y, cw, ch) = self.pixels(w, h);
        let (wf, hf) = (w.max(1) as f32, h.max(1) as f32);
        [
            x as f32 / wf,
            y as f32 / hf,
            (x + cw) as f32 / wf,
            (y + ch) as f32 / hf,
        ]
    }
}

/// A border drawn inside the crop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Border {
    /// None.
    #[default]
    None,
    /// A thin white line.
    Thin,
    /// A white instant-print mount, deeper at the bottom.
    Instant,
    /// A black mount.
    Black,
    /// A film strip's edge with sprocket holes, top and bottom.
    FilmStrip,
    /// A wide off-white gallery mat.
    Mat,
}

impl Border {
    /// Every border, in panel order.
    pub const ALL: [Self; 6] = [
        Self::None,
        Self::Thin,
        Self::Instant,
        Self::Black,
        Self::FilmStrip,
        Self::Mat,
    ];

    /// The panel's name for it.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Thin => "Thin white",
            Self::Instant => "Instant print",
            Self::Black => "Black",
            Self::FilmStrip => "Film strip",
            Self::Mat => "Gallery mat",
        }
    }

    /// The shader's style number (`post.hlsl`).
    #[must_use]
    pub const fn code(self) -> f32 {
        match self {
            Self::None => 0.0,
            Self::Thin => 1.0,
            Self::Instant => 2.0,
            Self::Black => 3.0,
            Self::FilmStrip => 4.0,
            Self::Mat => 5.0,
        }
    }
}

/// Focus blur.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Focus {
    /// Everything sharp.
    #[default]
    Off,
    /// A sharp horizontal band, blurred above and below (a miniature look).
    TiltShift,
    /// A sharp circle, blurred around it.
    Round,
}

impl Focus {
    /// Every mode, in panel order.
    pub const ALL: [Self; 3] = [Self::Off, Self::TiltShift, Self::Round];

    /// The panel's name for it.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::TiltShift => "Tilt-shift",
            Self::Round => "Round",
        }
    }

    const fn code(self) -> f32 {
        match self {
            Self::Off => 0.0,
            Self::TiltShift => 1.0,
            Self::Round => 2.0,
        }
    }
}

/// A small name and date in a corner of the picture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stamp {
    /// None.
    #[default]
    Off,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

impl Stamp {
    /// Every choice, in panel order.
    pub const ALL: [Self; 5] = [
        Self::Off,
        Self::TopLeft,
        Self::TopRight,
        Self::BottomLeft,
        Self::BottomRight,
    ];

    /// The panel's name for it.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::TopLeft => "Top left",
            Self::TopRight => "Top right",
            Self::BottomLeft => "Bottom left",
            Self::BottomRight => "Bottom right",
        }
    }

    /// The corner and the date (`YYMMDD`) in one float, exact below 2^24.
    fn code(self, date: u32) -> f32 {
        let corner = Self::ALL.iter().position(|s| *s == self).unwrap_or(0) as u32;
        if corner == 0 {
            0.0
        } else {
            (corner * 1_000_000 + date.min(991_231)) as f32
        }
    }
}

/// The picture the pass draws into.
#[derive(Clone, Copy, Debug, Default)]
pub struct Output {
    /// Its size in pixels.
    pub w: u32,
    pub h: u32,
    /// The frame a picture is taken from: the framing grid is left out of it.
    pub capture: bool,
    /// Counts frames, to move the grain.
    pub frame: u32,
    /// The brightness setting, -5 to 5, as the ordinary post pass applies it.
    pub brightness: i32,
    /// Today, `YYMMDD`, for the stamp.
    pub date: u32,
}

/// How many floats [`constants`] fills: eight `vec4`s, 128 bytes.
pub const CONSTANTS: usize = 32;

/// Everything `post.hlsl` reads, for `out`.
#[must_use]
pub fn constants(p: &Photo, out: &Output) -> [f32; CONSTANTS] {
    let sliders = Sliders {
        strength: p.strength,
        saturation: p.saturation,
        temperature: p.temperature,
        tint: p.tint,
        contrast: p.contrast,
    };
    let (m, contrast): (Matrix, f32) = look::grade(p.look, &sliders);
    let mut c = [0.0; CONSTANTS];
    for (i, row) in m.iter().enumerate() {
        c[i * 4..i * 4 + 4].copy_from_slice(row);
    }
    let crop = p.crop.uv(out.w, out.h);
    c[12] = p.exposure.exp2();
    c[13] = contrast;
    c[14] = p.vignette;
    c[15] = p.grain;
    c[16] = p.aberration;
    c[17] = p.sharpen;
    c[18] = 4.0f32.mul_add(p.look.effect(), p.focus.code());
    c[19] = p.focus_at;
    c[20] = p.focus_width;
    c[21] = if p.grid && !out.capture { 1.0 } else { 0.0 };
    c[22..26].copy_from_slice(&crop);
    c[26] = p.border.code();
    c[27] = (out.frame % 4096) as f32;
    c[28] = out.w.max(1) as f32 / out.h.max(1) as f32;
    c[29] = (-0.1 * out.brightness as f32).exp2();
    c[30] = p.stamp.code(out.date);
    c[31] = p.blur;
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn out(w: u32, h: u32, capture: bool) -> Output {
        Output {
            w,
            h,
            capture,
            date: 261_221,
            ..Output::default()
        }
    }

    #[test]
    fn a_window_of_no_size_crops_to_nothing() {
        for (w, h) in [(0, 0), (0, 1080), (1920, 0)] {
            for crop in Crop::ALL {
                assert_eq!(crop.pixels(w, h), (0, 0, w, h));
                assert!(crop.uv(w, h).iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn the_stamp_packs_corner_and_date_exactly() {
        for (i, s) in Stamp::ALL.into_iter().enumerate().skip(1) {
            assert_eq!(s.code(261_221) as u32, i as u32 * 1_000_000 + 261_221);
        }
        assert_eq!(Stamp::Off.code(261_221).to_bits(), 0);
    }

    #[test]
    fn crops_fit_inside_and_keep_their_shape() {
        for (w, h) in [
            (1920, 1080),
            (1280, 800),
            (2560, 1080),
            (1080, 2400),
            (7, 3),
        ] {
            for crop in Crop::ALL {
                let (x, y, cw, ch) = crop.pixels(w, h);
                assert!(x + cw <= w && y + ch <= h, "{crop:?} {w}x{h}");
                assert!(cw == w || ch == h, "{crop:?} {w}x{h} touches neither side");
                if let Some(r) = crop.ratio()
                    && cw > 100
                    && ch > 100
                {
                    assert!(
                        ((cw as f32 / ch as f32) - r).abs() < 0.01,
                        "{crop:?} {w}x{h}"
                    );
                }
            }
        }
    }

    #[test]
    fn full_is_the_window() {
        assert_eq!(Crop::Full.pixels(1920, 1080), (0, 0, 1920, 1080));
        assert_eq!(Crop::Full.uv(1920, 1080), [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn scope_on_16_9_letterboxes() {
        let (x, y, cw, ch) = Crop::Scope.pixels(1920, 1080);
        assert_eq!((x, cw), (0, 1920));
        assert_eq!(ch, 803);
        assert_eq!(y, (1080 - 803) / 2);
    }

    #[test]
    fn constants_at_rest_change_nothing() {
        let c = constants(&Photo::default(), &out(1920, 1080, false));
        assert_eq!(&c[0..12], &look::IDENTITY.concat()[..]);
        assert!((c[12] - 1.0).abs() < f32::EPSILON, "exposure");
        assert!((c[13] - 1.0).abs() < f32::EPSILON, "contrast");
        assert!(c[14..=18].iter().all(|v| *v == 0.0));
        assert_eq!(&c[22..26], &[0.0, 0.0, 1.0, 1.0]);
        assert!(c[26] == 0.0 && c[31] == 0.0);
    }

    #[test]
    fn the_grid_never_reaches_a_picture() {
        let p = Photo {
            grid: true,
            ..Photo::default()
        };
        assert!((constants(&p, &out(64, 64, false))[21] - 1.0).abs() < f32::EPSILON);
        assert_eq!(constants(&p, &out(64, 64, true))[21].to_bits(), 0);
    }

    #[test]
    fn shader_block_matches_the_packing() {
        let src = crate::POST_HLSL;
        assert!(src.contains(&format!("float4 k[{}]", CONSTANTS / 4)));
        assert!(src.contains("[[vk::push_constant]]"));
        assert!(src.contains("Texture2D src : register(t0)"));
    }
}
