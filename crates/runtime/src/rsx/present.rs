//! The picture's shape: where the guest's frame goes in the window, and how wide a view a game
//! that can widen its own (a Hor+ hook in the game's project) should draw.
//!
//! The setting is one of [`CHOICES`]: Native (the window's own shape), a fixed ratio, or Stretch.
//! A game that doesn't widen its view keeps its frame's own shape with black bars, whatever the
//! setting, except Stretch. A game that does (it calls [`set_widens`]) gets its frame drawn in
//! the chosen shape, and reads that shape from [`view_aspect`] each frame to build a matching
//! view, so nothing is stretched. While the game says a pre-rendered movie fills the frame
//! ([`set_movie`]), the picture goes back to the frame's own shape, so the movie isn't stretched.

use std::ffi::CStr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The settings' choices: (settings-file token, menu text, ratio). Ratio 0 is Native, -1 Stretch.
pub const CHOICES: [(&CStr, &CStr, f64); 6] = [
    (c"native", c"Native (the window's shape)", 0.0),
    (c"16:9", c"16:9", 16.0 / 9.0),
    (c"16:10", c"16:10", 16.0 / 10.0),
    (c"21:9", c"21:9", 21.0 / 9.0),
    (c"32:9", c"32:9", 32.0 / 9.0),
    (c"stretch", c"Stretch to window", -1.0),
];

/// Index of 16:9 in [`CHOICES`].
pub const WIDE: usize = 1;
/// Index of Stretch in [`CHOICES`].
pub const STRETCH: usize = 5;

/// The choice a settings value names: empty or unknown is Native, and `keep` (the old 16:9 with
/// bars) is 16:9. Case doesn't matter.
pub fn parse(v: Option<&str>) -> usize {
    let Some(v) = v.map(str::trim).filter(|v| !v.is_empty()) else {
        return 0;
    };
    if v.eq_ignore_ascii_case("keep") {
        return WIDE;
    }
    CHOICES
        .iter()
        .position(|c| c.0.to_bytes().eq_ignore_ascii_case(v.as_bytes()))
        .unwrap_or(0)
}

/// The shape (width / height) the picture takes in a `win` window for `choice`, or `None` for
/// Stretch (the window, whatever the frame's shape). A game that doesn't widen its view
/// (`widens` false) keeps its frame's shape `guest`.
pub fn shape(choice: usize, win: (u32, u32), guest: (u32, u32), widens: bool) -> Option<f64> {
    let ratio = CHOICES.get(choice).map_or(0.0, |c| c.2);
    if ratio < 0.0 {
        return None;
    }
    if !widens {
        return (guest.0 != 0 && guest.1 != 0).then(|| f64::from(guest.0) / f64::from(guest.1));
    }
    if ratio > 0.0 {
        Some(ratio)
    } else {
        (win.0 != 0 && win.1 != 0).then(|| f64::from(win.0) / f64::from(win.1))
    }
}

/// The picture's rectangle (x, y, w, h) in a `win` window: the largest of shape `shape` centred
/// in it, with black bars on the two sides it doesn't fill, or the whole window for `None`.
pub fn rect(win: (u32, u32), shape: Option<f64>) -> [i32; 4] {
    let (w, h) = (win.0 as i32, win.1 as i32);
    let full = [0, 0, w, h];
    let Some(s) = shape.filter(|s| s.is_finite() && *s > 0.0) else {
        return full;
    };
    if w <= 0 || h <= 0 {
        return full;
    }
    let wa = f64::from(w) / f64::from(h);
    if wa > s + 1e-3 {
        let dw = (f64::from(h) * s + 0.5) as i32;
        [(w - dw) / 2, 0, dw, h]
    } else if wa < s - 1e-3 {
        let dh = (f64::from(w) / s + 0.5) as i32;
        [0, (h - dh) / 2, w, dh]
    } else {
        full
    }
}

/// The last present's choice and window, in one word so a reader never pairs one present's
/// choice with another's window: bit 63 set once something has presented, the choice in bits
/// 56 to 62, the window's width in bits 28 to 55 and its height in bits 0 to 27. Relaxed is
/// enough: nothing else is published through it.
static LAST: AtomicU64 = AtomicU64::new(0);
const PRESENTED: u64 = 1 << 63;
const SIDE: u64 = (1 << 28) - 1;

fn pack(choice: usize, win: (u32, u32)) -> u64 {
    PRESENTED
        | (choice as u64 & 0x7F) << 56
        | (u64::from(win.0) & SIDE) << 28
        | (u64::from(win.1) & SIDE)
}

fn unpack(v: u64) -> (usize, (u32, u32)) {
    (
        ((v >> 56) & 0x7F) as usize,
        (((v >> 28) & SIDE) as u32, (v & SIDE) as u32),
    )
}

/// Whether the game said it widens its view ([`set_widens`]), for the menu to say when a
/// choice changes nothing.
pub fn widens() -> bool {
    WIDENS.load(Ordering::Relaxed)
}
static WIDENS: AtomicBool = AtomicBool::new(false);

/// Says whether the game widens its view to [`view_aspect`] (its Hor+ hook is on).
pub fn set_widens(on: bool) {
    WIDENS.store(on, Ordering::Relaxed);
}

/// Whether the frame is a full-screen picture in the guest's own shape (a pre-rendered movie)
/// while the game widens its view ([`set_movie`]).
pub fn movie() -> bool {
    MOVIE.load(Ordering::Relaxed)
}
static MOVIE: AtomicBool = AtomicBool::new(false);

/// Says whether a pre-rendered movie fills the frame. A widening game's render targets stay
/// wide (no reshape mid-movie), but the movie was drawn over the guest's whole frame, so it is
/// as wide as the targets: presented in the guest frame's own shape it comes back to its own
/// proportions, with bars beside it, instead of stretched to the picture's.
pub fn set_movie(on: bool) {
    MOVIE.store(on, Ordering::Relaxed);
}

/// The picture's rectangle for this present, remembering the window and the choice for
/// [`view_aspect`]. Called by the renderer on its present thread.
pub fn present(choice: usize, win: (u32, u32), guest: (u32, u32)) -> [i32; 4] {
    // A 0 x 0 window (minimised, on some platforms) keeps the last real one, so the view
    // doesn't fall back to the startup settings while hidden.
    LAST.update(Ordering::Relaxed, Ordering::Relaxed, |old| {
        let keep = if win.0 == 0 || win.1 == 0 {
            unpack(old).1
        } else {
            win
        };
        pack(choice, keep)
    });
    let widens = WIDENS.load(Ordering::Relaxed) && !MOVIE.load(Ordering::Relaxed);
    rect(win, shape(choice, win, guest, widens))
}

/// How much wider or taller than the guest's frame a widening game's render targets are drawn,
/// as (x, y) multiples of the internal resolution: the picture's `shape` over the frame's, on
/// the axis the picture gains (a 21:9 picture of a 16:9 frame is 1.3125 wide, 16:10 is 1.111
/// tall). (1, 1) for Stretch, the frame's own shape, or no frame.
pub fn axes(shape: Option<f64>, guest: (u32, u32)) -> (f64, f64) {
    let (Some(s), true) = (
        shape.filter(|s| s.is_finite() && *s > 0.0),
        guest.0 != 0 && guest.1 != 0,
    ) else {
        return (1.0, 1.0);
    };
    let k = s / (f64::from(guest.0) / f64::from(guest.1));
    if k > 1.0 + 1e-3 {
        (k, 1.0)
    } else if k < 1.0 - 1e-3 {
        (1.0, 1.0 / k)
    } else {
        (1.0, 1.0)
    }
}

/// [`axes`] for `choice` in a `win` window, or the environment's window (`APH_WINDOW_SIZE`)
/// for (0, 0), if the game said it widens its view ([`set_widens`]) before asking.
pub fn target_axes(choice: usize, win: (u32, u32), guest: (u32, u32)) -> (f64, f64) {
    if !WIDENS.load(Ordering::Relaxed) {
        return (1.0, 1.0);
    }
    let win = if win == (0, 0) { env_window() } else { win };
    axes(shape(choice, win, guest, true), guest)
}

fn env_window() -> (u32, u32) {
    std::env::var("APH_WINDOW_SIZE")
        .ok()
        .and_then(|v| {
            let (w, h) = v.split_once('x')?;
            Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
        })
        .unwrap_or((0, 0))
}

/// The shape a widening game should draw its view in, from the last present: the chosen ratio,
/// or the window's for Native. 0 means keep the game's own shape (Stretch, or Native with no
/// window). Before the first present, and in a headless run that never presents, the choice
/// and window come from the environment (`APH_ASPECT`, `APH_WINDOW_SIZE=WxH`).
pub fn view_aspect() -> f64 {
    let last = LAST.load(Ordering::Relaxed);
    if last & PRESENTED == 0 {
        return *FROM_ENV.get_or_init(|| {
            let choice = parse(std::env::var("APH_ASPECT").ok().as_deref());
            shape(choice, env_window(), (0, 0), true).unwrap_or(0.0)
        });
    }
    let (choice, win) = unpack(last);
    shape(choice, win, (0, 0), true).unwrap_or(0.0)
}

static FROM_ENV: OnceLock<f64> = OnceLock::new();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_settings() {
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some("")), 0);
        assert_eq!(parse(Some("keep")), WIDE);
        assert_eq!(parse(Some("Stretch")), STRETCH);
        assert_eq!(parse(Some("21:9")), 3);
        assert_eq!(parse(Some("what")), 0);
        for (i, c) in CHOICES.iter().enumerate() {
            assert_eq!(parse(c.0.to_str().ok()), i);
        }
    }

    #[test]
    fn a_game_that_does_not_widen_keeps_its_shape() {
        let g = (1280, 720);
        assert_eq!(
            rect((1680, 720), shape(0, (1680, 720), g, false)),
            [200, 0, 1280, 720]
        );
        assert_eq!(
            rect((1680, 720), shape(3, (1680, 720), g, false)),
            [200, 0, 1280, 720]
        );
        assert_eq!(
            rect((1680, 720), shape(STRETCH, (1680, 720), g, false)),
            [0, 0, 1680, 720]
        );
    }

    #[test]
    fn a_widening_game_fills_the_chosen_shape() {
        let g = (1280, 720);
        // Native fills a 16:10 window; 16:9 in it has bars above and below.
        assert_eq!(
            rect((1728, 1080), shape(0, (1728, 1080), g, true)),
            [0, 0, 1728, 1080]
        );
        assert_eq!(
            rect((1728, 1080), shape(WIDE, (1728, 1080), g, true)),
            [0, 54, 1728, 972]
        );
        // 21:9 in a 16:9 window: bars above and below.
        assert_eq!(
            rect((2100, 1181), shape(3, (2100, 1181), g, true)),
            [0, 140, 2100, 900]
        );
        // 16:10 in a 21:9 window: bars at the sides.
        assert_eq!(
            rect((2520, 1080), shape(2, (2520, 1080), g, true)),
            [396, 0, 1728, 1080]
        );
    }

    #[test]
    fn view_follows_the_last_present() {
        set_widens(true);
        present(0, (1728, 1080), (1280, 720));
        assert!((view_aspect() - 1.6).abs() < 1e-12);
        present(3, (1728, 1080), (1280, 720));
        assert!((view_aspect() - 21.0 / 9.0).abs() < 1e-12);
        // A movie: the picture goes back to the frame's own 16:9 with bars at the sides, and
        // the view (and so the targets) keeps the chosen shape.
        set_movie(true);
        assert_eq!(present(3, (2520, 1080), (1280, 720)), [300, 0, 1920, 1080]);
        assert!((view_aspect() - 21.0 / 9.0).abs() < 1e-12);
        set_movie(false);
        assert_eq!(present(3, (2520, 1080), (1280, 720)), [0, 0, 2520, 1080]);
        present(0, (1728, 1080), (1280, 720));
        // Minimised: the window reads 0 x 0, and Native keeps the last real one.
        present(0, (0, 0), (1280, 720));
        assert!((view_aspect() - 1.6).abs() < 1e-12);
        present(STRETCH, (1728, 1080), (1280, 720));
        assert_eq!(view_aspect(), 0.0);
        set_widens(false);
    }

    #[test]
    fn targets_gain_on_the_wider_axis() {
        let g = (1280, 720);
        let (x, y) = axes(Some(21.0 / 9.0), g);
        assert!((x - 1.3125).abs() < 1e-12 && y == 1.0);
        let (x, y) = axes(Some(1.6), g);
        assert!(x == 1.0 && (y - 10.0 / 9.0).abs() < 1e-12);
        assert_eq!(axes(Some(16.0 / 9.0), g), (1.0, 1.0));
        assert_eq!(axes(None, g), (1.0, 1.0));
        assert_eq!(axes(Some(2.0), (0, 0)), (1.0, 1.0));
    }
}
