//! The photo panel's values and rows.
//!
//! The menu draws [`Page::rows`] and calls [`Photo::step`] for left and right; each row knows
//! its own range or choices ([`Row::value`]), so the host UI needs no photo-specific code to
//! draw or change one.

use crate::frame::{Border, Crop, Focus, Stamp};
use crate::look::Look;

/// How the world runs while the panel is open.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Time {
    /// Stopped.
    #[default]
    Paused,
    /// A quarter of normal speed.
    Slow,
    /// Normal speed.
    Running,
}

impl Time {
    /// Every choice, in panel order.
    pub const ALL: [Self; 3] = [Self::Paused, Self::Slow, Self::Running];

    /// The game's time scale for it.
    #[must_use]
    pub const fn scale(self) -> f32 {
        match self {
            Self::Paused => 0.0,
            Self::Slow => 0.25,
            Self::Running => 1.0,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Paused => "Paused",
            Self::Slow => "Slow",
            Self::Running => "Running",
        }
    }
}

/// The panel's pages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Page {
    /// Field of view, roll, speed, grid.
    #[default]
    Camera,
    /// Exposure, focus, vignette, aberration, grain, sharpening.
    Lens,
    /// Look and colour.
    Look,
    /// Crop and border.
    Frame,
    /// Time, hero and HUD.
    Scene,
}

impl Page {
    /// Every page, in order.
    pub const ALL: [Self; 5] = [
        Self::Camera,
        Self::Lens,
        Self::Look,
        Self::Frame,
        Self::Scene,
    ];

    /// The tab's name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Camera => "Camera",
            Self::Lens => "Lens",
            Self::Look => "Look",
            Self::Frame => "Frame",
            Self::Scene => "Scene",
        }
    }

    /// The page's rows, top to bottom.
    #[must_use]
    pub const fn rows(self) -> &'static [Row] {
        match self {
            Self::Camera => &[Row::Fov, Row::Roll, Row::Speed, Row::Grid],
            Self::Lens => &[
                Row::Exposure,
                Row::Focus,
                Row::FocusAt,
                Row::FocusWidth,
                Row::Blur,
                Row::Vignette,
                Row::Aberration,
                Row::Grain,
                Row::Sharpen,
            ],
            Self::Look => &[
                Row::Look,
                Row::Strength,
                Row::Contrast,
                Row::Saturation,
                Row::Temperature,
                Row::Tint,
            ],
            Self::Frame => &[Row::Crop, Row::Border, Row::Stamp],
            Self::Scene => &[Row::Time, Row::Hero, Row::Hud],
        }
    }

    /// The page after this one, wrapping.
    #[must_use]
    pub fn next(self, dir: i32) -> Self {
        let i = Self::ALL.iter().position(|p| *p == self).unwrap_or(0);
        Self::ALL[wrap(i, dir, Self::ALL.len())]
    }
}

/// One row of the panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Row {
    Fov,
    Roll,
    Speed,
    Grid,
    Exposure,
    Focus,
    FocusAt,
    FocusWidth,
    Blur,
    Vignette,
    Aberration,
    Grain,
    Sharpen,
    Look,
    Strength,
    Contrast,
    Saturation,
    Temperature,
    Tint,
    Crop,
    Border,
    Stamp,
    Time,
    Hero,
    Hud,
}

/// A slider's range and step.
struct Range {
    min: f32,
    max: f32,
    step: f32,
}

const fn range(min: f32, max: f32, step: f32) -> Range {
    Range { min, max, step }
}

impl Row {
    /// The row's name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fov => "Field of view",
            Self::Roll => "Roll",
            Self::Speed => "Camera speed",
            Self::Grid => "Framing grid",
            Self::Exposure => "Exposure",
            Self::Focus => "Focus blur",
            Self::FocusAt => "Focus position",
            Self::FocusWidth => "Focus width",
            Self::Blur => "Blur strength",
            Self::Vignette => "Vignette",
            Self::Aberration => "Chromatic aberration",
            Self::Grain => "Film grain",
            Self::Sharpen => "Sharpening",
            Self::Look => "Look",
            Self::Strength => "Strength",
            Self::Contrast => "Contrast",
            Self::Saturation => "Saturation",
            Self::Temperature => "Temperature",
            Self::Tint => "Tint",
            Self::Crop => "Crop",
            Self::Border => "Border",
            Self::Stamp => "Name and date",
            Self::Time => "World",
            Self::Hero => "Hero",
            Self::Hud => "HUD",
        }
    }

    const fn range(self) -> Option<Range> {
        Some(match self {
            Self::Fov => range(20.0, 120.0, 1.0),
            Self::Roll => range(-45.0, 45.0, 1.0),
            Self::Speed => range(0.25, 4.0, 0.25),
            Self::Exposure => range(-3.0, 3.0, 0.1),
            Self::FocusAt | Self::FocusWidth | Self::Strength => range(0.0, 1.0, 0.05),
            Self::Blur | Self::Vignette | Self::Aberration | Self::Grain | Self::Sharpen => {
                range(0.0, 1.0, 0.05)
            }
            Self::Contrast | Self::Saturation | Self::Temperature | Self::Tint => {
                range(-1.0, 1.0, 0.05)
            }
            _ => return None,
        })
    }

    /// Where the row reads `true` as "Shown".
    const fn is_visibility(self) -> bool {
        matches!(self, Self::Hero | Self::Hud)
    }
}

/// Photo mode's values: what the panel shows and the post pass and game hooks read.
#[derive(Clone, Debug, PartialEq)]
pub struct Photo {
    pub page: Page,
    pub row: usize,
    /// Field of view in degrees; the camera starts at the game's.
    pub fov: f32,
    /// Degrees.
    pub roll: f32,
    /// Times the base flying speed.
    pub speed: f32,
    pub grid: bool,
    /// Stops: the picture is multiplied by 2^exposure.
    pub exposure: f32,
    pub focus: Focus,
    /// Tilt-shift: the band's height on screen, 0 top to 1 bottom; round: the circle's
    /// radius.
    pub focus_at: f32,
    /// How wide the sharp band or circle is, 0 to 1.
    pub focus_width: f32,
    /// How strong the blur is outside it, 0 to 1.
    pub blur: f32,
    pub vignette: f32,
    pub aberration: f32,
    pub grain: f32,
    pub sharpen: f32,
    pub look: Look,
    pub strength: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub temperature: f32,
    pub tint: f32,
    pub crop: Crop,
    pub border: Border,
    pub stamp: Stamp,
    pub time: Time,
    /// The hero (and what they hold) drawn.
    pub hero: bool,
    /// The game's HUD drawn.
    pub hud: bool,
}

impl Default for Photo {
    fn default() -> Self {
        Self {
            page: Page::Camera,
            row: 0,
            fov: 60.0,
            roll: 0.0,
            speed: 1.0,
            grid: false,
            exposure: 0.0,
            focus: Focus::Off,
            focus_at: 0.5,
            focus_width: 0.3,
            blur: 0.0,
            vignette: 0.0,
            aberration: 0.0,
            grain: 0.0,
            sharpen: 0.0,
            look: Look::Natural,
            strength: 1.0,
            contrast: 0.0,
            saturation: 0.0,
            temperature: 0.0,
            tint: 0.0,
            crop: Crop::Full,
            border: Border::None,
            stamp: Stamp::Off,
            time: Time::Paused,
            hero: true,
            hud: false,
        }
    }
}

fn wrap(i: usize, dir: i32, n: usize) -> usize {
    let n = i64::try_from(n).unwrap_or(1).max(1);
    let i = i64::try_from(i).unwrap_or(0) + i64::from(dir);
    usize::try_from(i.rem_euclid(n)).unwrap_or(0)
}

fn pick<T: Copy + PartialEq>(all: &[T], cur: T, dir: i32) -> T {
    let i = all.iter().position(|v| *v == cur).unwrap_or(0);
    all[wrap(i, dir, all.len())]
}

impl Photo {
    /// Opens photo mode with the camera at the game's field of view.
    #[must_use]
    pub fn open(game_fov: f32) -> Self {
        Self {
            fov: game_fov.clamp(20.0, 120.0),
            ..Self::default()
        }
    }

    /// The row the cursor is on.
    #[must_use]
    pub fn current(&self) -> Row {
        let rows = self.page.rows();
        rows[self.row.min(rows.len() - 1)]
    }

    /// Moves to the next or previous page (`dir` 1 or -1), cursor at the top.
    pub fn turn_page(&mut self, dir: i32) {
        self.page = self.page.next(dir);
        self.row = 0;
    }

    /// Moves the cursor up or down, wrapping.
    pub fn move_cursor(&mut self, dir: i32) {
        self.row = wrap(self.row, dir, self.page.rows().len());
    }

    /// Changes `row` by `dir` steps (left -1, right 1); sliders stop at their ends, choices
    /// wrap.
    pub fn step(&mut self, row: Row, dir: i32) {
        if let Some(r) = row.range() {
            let v = self.slider(row);
            let n = ((v - r.min) / r.step).round() + dir as f32;
            *self.slider_mut(row) = n.mul_add(r.step, r.min).clamp(r.min, r.max);
            return;
        }
        match row {
            Row::Grid => self.grid = !self.grid,
            Row::Focus => self.focus = pick(&Focus::ALL, self.focus, dir),
            Row::Look => self.look = pick(&Look::ALL, self.look, dir),
            Row::Crop => self.crop = pick(&Crop::ALL, self.crop, dir),
            Row::Border => self.border = pick(&Border::ALL, self.border, dir),
            Row::Stamp => self.stamp = pick(&Stamp::ALL, self.stamp, dir),
            Row::Time => self.time = pick(&Time::ALL, self.time, dir),
            Row::Hero => self.hero = !self.hero,
            Row::Hud => self.hud = !self.hud,
            _ => {}
        }
    }

    /// The row's value as the panel shows it.
    #[must_use]
    pub fn value(&self, row: Row) -> String {
        if row.range().is_some() {
            let v = self.slider(row);
            return match row {
                Row::Fov | Row::Roll => format!("{v:.0} deg"),
                Row::Speed => format!("{v:.2}x"),
                Row::Exposure => format!("{v:+.1} EV"),
                _ => format!("{:.0}%", v * 100.0),
            };
        }
        let on = |b: bool| {
            if row.is_visibility() {
                if b { "Shown" } else { "Hidden" }
            } else if b {
                "On"
            } else {
                "Off"
            }
        };
        match row {
            Row::Grid => on(self.grid).into(),
            Row::Focus => self.focus.label().into(),
            Row::Look => self.look.label().into(),
            Row::Crop => self.crop.label().into(),
            Row::Border => self.border.label().into(),
            Row::Stamp => self.stamp.label().into(),
            Row::Time => self.time.label().into(),
            Row::Hero => on(self.hero).into(),
            Row::Hud => on(self.hud).into(),
            _ => String::new(),
        }
    }

    /// Puts every row on the current page back to its default.
    pub fn reset_page(&mut self) {
        let d = Self::default();
        for &row in self.page.rows() {
            match row {
                Row::Grid => self.grid = d.grid,
                Row::Focus => self.focus = d.focus,
                Row::Look => self.look = d.look,
                Row::Crop => self.crop = d.crop,
                Row::Border => self.border = d.border,
                Row::Stamp => self.stamp = d.stamp,
                Row::Time => self.time = d.time,
                Row::Hero => self.hero = d.hero,
                Row::Hud => self.hud = d.hud,
                Row::Fov => {} // the game's, set at open
                _ => *self.slider_mut(row) = d.slider(row),
            }
        }
    }

    const fn slider(&self, row: Row) -> f32 {
        match row {
            Row::Fov => self.fov,
            Row::Roll => self.roll,
            Row::Speed => self.speed,
            Row::Exposure => self.exposure,
            Row::FocusAt => self.focus_at,
            Row::FocusWidth => self.focus_width,
            Row::Blur => self.blur,
            Row::Vignette => self.vignette,
            Row::Aberration => self.aberration,
            Row::Grain => self.grain,
            Row::Sharpen => self.sharpen,
            Row::Strength => self.strength,
            Row::Contrast => self.contrast,
            Row::Saturation => self.saturation,
            Row::Temperature => self.temperature,
            Row::Tint => self.tint,
            _ => 0.0,
        }
    }

    const fn slider_mut(&mut self, row: Row) -> &mut f32 {
        match row {
            Row::Fov => &mut self.fov,
            Row::Roll => &mut self.roll,
            Row::Speed => &mut self.speed,
            Row::Exposure => &mut self.exposure,
            Row::FocusAt => &mut self.focus_at,
            Row::FocusWidth => &mut self.focus_width,
            Row::Blur => &mut self.blur,
            Row::Vignette => &mut self.vignette,
            Row::Aberration => &mut self.aberration,
            Row::Grain => &mut self.grain,
            Row::Sharpen => &mut self.sharpen,
            Row::Strength => &mut self.strength,
            Row::Contrast => &mut self.contrast,
            Row::Saturation => &mut self.saturation,
            Row::Temperature => &mut self.temperature,
            _ => &mut self.tint,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_reads_and_steps_both_ways() {
        let mut p = Photo::default();
        for page in Page::ALL {
            for &row in page.rows() {
                assert_ne!(row.label(), "");
                let before = p.value(row);
                // A slider at its top end comes back the other way round.
                p.step(row, 1);
                let up = p.value(row);
                p.step(row, -1);
                if up == before {
                    p.step(row, 1);
                }
                assert_eq!(p.value(row), before, "{row:?} didn't come back");
            }
        }
    }

    #[test]
    fn sliders_stop_at_their_ends() {
        let mut p = Photo::default();
        for _ in 0..1000 {
            p.step(Row::Exposure, 1);
        }
        assert!((p.exposure - 3.0).abs() < 1e-5);
        assert_eq!(p.value(Row::Exposure), "+3.0 EV");
        for _ in 0..1000 {
            p.step(Row::Vignette, -1);
        }
        assert!(p.vignette.abs() < 1e-6);
    }

    #[test]
    fn choices_wrap() {
        let mut p = Photo::default();
        p.step(Row::Look, -1);
        assert_eq!(p.look, *Look::ALL.last().unwrap());
        p.step(Row::Look, 1);
        assert_eq!(p.look, Look::Natural);
    }

    #[test]
    fn pages_and_cursor_wrap() {
        let mut p = Photo::default();
        p.turn_page(-1);
        assert_eq!(p.page, Page::Scene);
        p.move_cursor(-1);
        assert_eq!(p.current(), Row::Hud);
        p.turn_page(1);
        assert_eq!((p.page, p.row), (Page::Camera, 0));
    }

    #[test]
    fn reset_page_leaves_other_pages() {
        let mut p = Photo::open(70.0);
        p.page = Page::Lens;
        p.step(Row::Grain, 3);
        p.step(Row::Look, 2);
        p.reset_page();
        assert!(p.grain.abs() < 1e-6);
        assert_ne!(p.look, Look::Natural);
        assert!((p.fov - 70.0).abs() < 1e-6);
    }

    #[test]
    fn opens_paused_with_the_hud_hidden_and_the_hero_shown() {
        let p = Photo::open(500.0);
        assert_eq!(p.time, Time::Paused);
        assert!(!p.hud && p.hero);
        assert!((p.fov - 120.0).abs() < 1e-6);
        assert!(Time::Paused.scale() == 0.0 && (Time::Running.scale() - 1.0).abs() < 1e-6);
    }
}
