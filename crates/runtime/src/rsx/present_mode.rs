//! How a finished frame reaches the display: the `APH_PRESENT_MODE` setting (the host menu's
//! Presentation row), the Vulkan present mode and swapchain size it picks, and the frame cap
//! variable refresh needs.
//!
//! - Low latency (`immediate`): each frame is shown as soon as the display can take it. Vulkan's
//!   IMMEDIATE (MAILBOX, then FIFO, where a driver lacks it) with the fewest swapchain images; on
//!   Metal, `displaySyncEnabled` off. Where the driver can show a frame at once (fullscreen on
//!   most PC drivers) nothing waits for the refresh, and a display without variable refresh can
//!   tear. In a macOS window MoltenVK still waits for a free drawable at the refresh, so there
//!   the gain is the shorter queue.
//! - Variable refresh (`vrr`): FIFO with the fewest images, the frame rate capped a few frames
//!   under the display's refresh ([`vrr_cap`]) so a FreeSync, G-Sync, Adaptive-Sync or ProMotion
//!   display follows the game's frames and FIFO never has to wait for a refresh. No tearing.
//! - VSync (`fifo`): every frame waits for a refresh. No tearing, at most the refresh rate.
//! - Newest frame (`mailbox`): MAILBOX where the driver has it, FIFO where it doesn't. On
//!   MoltenVK it is FIFO in all but name: `displaySyncEnabled` stays on and the present waits for
//!   a free drawable, so the refresh still caps the game and three images queue frames.

use std::ffi::CStr;
use std::sync::atomic::{AtomicI32, Ordering};

/// The settings, as `rsx_host_ui.h`'s `RSX_UI_VSYNC_*` numbers them.
pub const MAILBOX: i32 = 0;
/// See [`MAILBOX`].
pub const FIFO: i32 = 1;
/// See [`MAILBOX`].
pub const IMMEDIATE: i32 = 2;
/// See [`MAILBOX`].
pub const VRR: i32 = 3;

/// The setting when settings.txt has none. On Apple (MoltenVK) Low latency: MAILBOX there waited
/// like FIFO with three images, and Low latency's two showed frames 8 ms sooner at the same frame
/// rate (start-to-display p50 at 120 Hz 21.2 ms against 29.5). Elsewhere MAILBOX, a real mailbox on those drivers: it never waits for the
/// refresh and never tears, whatever the display (one with variable refresh does better with
/// Variable refresh, which the player picks: nothing here can tell whether a PC display has it).
pub const DEFAULT: i32 = if cfg!(target_vendor = "apple") {
    IMMEDIATE
} else {
    MAILBOX
};

/// The menu's choices in the order it cycles them: (setting, settings-file token, menu text).
pub const CHOICES: [(i32, &CStr, &CStr); 4] = [
    (
        IMMEDIATE,
        c"immediate",
        c"Low latency (each frame when ready)",
    ),
    (VRR, c"vrr", c"Variable refresh (capped under the display)"),
    (FIFO, c"fifo", c"VSync (waits for the display)"),
    (MAILBOX, c"mailbox", c"Newest frame (no tearing)"),
];

/// The setting a settings.txt value names; empty or unknown is [`DEFAULT`]. Case doesn't
/// matter; `vsync` and `on` also mean FIFO, `low-latency` and `off` IMMEDIATE.
#[must_use]
pub fn parse(text: Option<&str>) -> i32 {
    let t = text.unwrap_or("").trim();
    let is = |s: &str| t.eq_ignore_ascii_case(s);
    if is("immediate") || is("low-latency") || is("off") {
        IMMEDIATE
    } else if is("vrr") || is("variable") {
        VRR
    } else if is("fifo") || is("vsync") || is("on") {
        FIFO
    } else if is("mailbox") {
        MAILBOX
    } else {
        DEFAULT
    }
}

/// A setting's settings-file token and menu text (unknown settings read as [`DEFAULT`]).
#[must_use]
pub fn choice(setting: i32) -> (&'static CStr, &'static CStr) {
    let s = CHOICES
        .iter()
        .find(|c| c.0 == setting)
        .or_else(|| CHOICES.iter().find(|c| c.0 == DEFAULT))
        .expect("DEFAULT is a choice");
    (s.1, s.2)
}

/// The setting one step from `setting` in `dir` (-1 or +1) through [`CHOICES`], wrapping round.
#[must_use]
pub fn next(setting: i32, dir: i32) -> i32 {
    let n = CHOICES.len() as i32;
    let at = CHOICES.iter().position(|c| c.0 == setting).unwrap_or(0) as i32;
    CHOICES[(at + dir.signum()).rem_euclid(n) as usize].0
}

/// `VkPresentModeKHR` values.
pub const VK_IMMEDIATE: i32 = 0;
/// See [`VK_IMMEDIATE`].
pub const VK_MAILBOX: i32 = 1;
/// See [`VK_IMMEDIATE`].
pub const VK_FIFO: i32 = 2;

/// The Vulkan present mode for `setting` among the surface's `available` ones: the wanted mode,
/// then the next closest, then FIFO (the one every driver has).
#[must_use]
pub fn pick(setting: i32, available: &[i32]) -> i32 {
    let order: &[i32] = match setting {
        IMMEDIATE => &[VK_IMMEDIATE, VK_MAILBOX],
        MAILBOX => &[VK_MAILBOX],
        _ => &[],
    };
    order
        .iter()
        .copied()
        .find(|m| available.contains(m))
        .unwrap_or(VK_FIFO)
}

/// How presents limit the frame rate, for the frame-rate cap's text and the game's pacing.
pub const LIMIT_NONE: i32 = 0;
/// Presents wait for each refresh: the display's rate is the most the game can show.
pub const LIMIT_REFRESH: i32 = 1;
/// FIFO under a variable-refresh cap ([`vrr_cap`]).
pub const LIMIT_VRR: i32 = 2;

/// The limit a picked Vulkan present mode sets. On MoltenVK every mode waits for the refresh in
/// a window: MAILBOX keeps `displaySyncEnabled` on, and IMMEDIATE, with it off, still waits for a
/// free drawable, which the compositor hands back at the refresh (held to 118.9 fps at 120 Hz with
/// frames ready at 250).
#[must_use]
pub const fn limit(setting: i32, picked: i32, moltenvk: bool) -> i32 {
    match picked {
        VK_FIFO if setting == VRR => LIMIT_VRR,
        VK_FIFO => LIMIT_REFRESH,
        VK_MAILBOX | VK_IMMEDIATE if moltenvk => LIMIT_REFRESH,
        _ => LIMIT_NONE,
    }
}

/// Swapchain images for `setting` once `picked` (with the surface's `min` and `max`, 0 for no
/// maximum). Low latency and Variable refresh take the minimum, two at least: on MoltenVK the
/// image over it only queued frames one more refresh before the display (start-to-display at
/// 120 Hz 29.4 ms with three, 21.2 ms with two, at the same frame rate). VSync keeps one over the minimum. A picked MAILBOX takes
/// three at least whatever the setting (Low latency falls back to it where a driver lacks
/// IMMEDIATE, as on Wayland): with two, acquire waits for the shown image like FIFO.
#[must_use]
pub fn image_count(setting: i32, picked: i32, min: u32, max: u32) -> u32 {
    let mut n = if matches!(setting, IMMEDIATE | VRR) {
        min.max(2)
    } else {
        min + 1
    };
    if picked == VK_MAILBOX {
        n = n.max(3);
    }
    if max > 0 { n.min(max) } else { n }
}

/// The frame cap that keeps a variable-refresh display in its range: 3% under its refresh and
/// at least 3 fps under (120 Hz: 116, 144: 139, 165: 160, 240: 232), so frame-time jitter doesn't
/// reach the refresh, where FIFO would start waiting. 0 (no cap) when that would be 60 or less
/// (displays up to 63 Hz): the game makes 60 frames a second, and a cap at or under it would
/// change its pacing (its 60 Hz counter switches source at 60 fps).
#[must_use]
pub fn vrr_cap(hz: i32) -> i32 {
    let cap = (hz * 97 / 100).min(hz - 3);
    if cap > 60 { cap } else { 0 }
}

/// The limit the backend last picked ([`limit`]), -1 before it picked one. One value, set by the
/// backend and read by the game's pacing and the menu: relaxed ordering is enough.
static LIMIT: AtomicI32 = AtomicI32::new(-1);

/// Records the limit the backend's present mode sets.
pub fn set_limit(l: i32) {
    LIMIT.store(l, Ordering::Relaxed);
}

/// The limit the backend's present mode sets, -1 before it picked one.
#[must_use]
pub fn current_limit() -> i32 {
    LIMIT.load(Ordering::Relaxed)
}

/// The most frames a second the present mode wants the game to make on a `display_hz` display:
/// [`vrr_cap`] under Variable refresh, else 0 (no limit of its own).
#[must_use]
pub fn fps_limit(display_hz: i32) -> i32 {
    if current_limit() == LIMIT_VRR {
        vrr_cap(display_hz)
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_settings() {
        assert_eq!(parse(Some("fifo")), FIFO);
        assert_eq!(parse(Some("VSync")), FIFO);
        assert_eq!(parse(Some("mailbox")), MAILBOX);
        assert_eq!(parse(Some("immediate")), IMMEDIATE);
        assert_eq!(parse(Some(" vrr ")), VRR);
        assert_eq!(parse(Some("")), DEFAULT);
        assert_eq!(parse(None), DEFAULT);
        assert_eq!(parse(Some("bogus")), DEFAULT);
        for (s, tok, _) in CHOICES {
            assert_eq!(parse(Some(tok.to_str().unwrap())), s);
            assert_eq!(choice(s).0, tok);
        }
    }

    #[test]
    fn cycles_every_choice() {
        let mut s = CHOICES[0].0;
        for c in CHOICES.iter().skip(1) {
            s = next(s, 1);
            assert_eq!(s, c.0);
        }
        assert_eq!(next(s, 1), CHOICES[0].0);
        assert_eq!(next(CHOICES[0].0, -1), s);
    }

    #[test]
    fn picks_the_closest_mode_the_driver_has() {
        let all = [VK_IMMEDIATE, VK_MAILBOX, VK_FIFO];
        assert_eq!(pick(IMMEDIATE, &all), VK_IMMEDIATE);
        assert_eq!(pick(IMMEDIATE, &[VK_MAILBOX, VK_FIFO]), VK_MAILBOX);
        assert_eq!(pick(IMMEDIATE, &[VK_FIFO]), VK_FIFO);
        assert_eq!(pick(MAILBOX, &all), VK_MAILBOX);
        assert_eq!(pick(MAILBOX, &[VK_IMMEDIATE, VK_FIFO]), VK_FIFO);
        assert_eq!(pick(FIFO, &all), VK_FIFO);
        assert_eq!(pick(VRR, &all), VK_FIFO);
        assert_eq!(pick(IMMEDIATE, &[]), VK_FIFO);
    }

    #[test]
    fn limits() {
        assert_eq!(limit(VRR, VK_FIFO, false), LIMIT_VRR);
        assert_eq!(limit(FIFO, VK_FIFO, true), LIMIT_REFRESH);
        assert_eq!(limit(MAILBOX, VK_MAILBOX, true), LIMIT_REFRESH);
        assert_eq!(limit(MAILBOX, VK_MAILBOX, false), LIMIT_NONE);
        assert_eq!(limit(IMMEDIATE, VK_IMMEDIATE, true), LIMIT_REFRESH);
        assert_eq!(limit(IMMEDIATE, VK_IMMEDIATE, false), LIMIT_NONE);
        assert_eq!(limit(IMMEDIATE, VK_FIFO, false), LIMIT_REFRESH);
    }

    #[test]
    fn image_counts() {
        // MoltenVK: minimum 2, maximum 3.
        assert_eq!(image_count(IMMEDIATE, VK_IMMEDIATE, 2, 3), 2);
        assert_eq!(image_count(VRR, VK_FIFO, 2, 3), 2);
        assert_eq!(image_count(FIFO, VK_FIFO, 2, 3), 3);
        assert_eq!(image_count(MAILBOX, VK_MAILBOX, 2, 3), 3);
        assert_eq!(image_count(MAILBOX, VK_MAILBOX, 2, 0), 3);
        assert_eq!(image_count(IMMEDIATE, VK_IMMEDIATE, 1, 0), 2);
        assert_eq!(image_count(FIFO, VK_FIFO, 3, 3), 3);
        assert_eq!(image_count(IMMEDIATE, VK_MAILBOX, 3, 8), 3);
        // Low latency on a driver without IMMEDIATE (Wayland): MAILBOX needs three.
        assert_eq!(image_count(IMMEDIATE, VK_MAILBOX, 2, 8), 3);
        assert_eq!(
            image_count(IMMEDIATE, VK_MAILBOX, 2, 2),
            2,
            "the surface's maximum wins"
        );
    }

    #[test]
    fn vrr_cap_stays_under_the_refresh() {
        assert_eq!(vrr_cap(120), 116);
        assert_eq!(vrr_cap(144), 139);
        assert_eq!(vrr_cap(165), 160);
        assert_eq!(vrr_cap(240), 232);
        assert_eq!(vrr_cap(360), 349);
        assert_eq!(vrr_cap(100), 97);
        assert_eq!(vrr_cap(60), 0);
        assert_eq!(vrr_cap(63), 0, "would be 60: no cap");
        assert_eq!(vrr_cap(64), 61);
        assert_eq!(vrr_cap(0), 0);
    }
}
