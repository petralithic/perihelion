//! What the host overlay needs to know about the screen: the safe area that the FPS counter
//! keeps inside, and when the mouse cursor shows.
//!
//! On a phone the safe area excludes the camera cutout, curved edges and rounded corners. The
//! app's UI thread reports it (`rsx_host_ui_set_safe_inset`, on every insets change) and the
//! render thread reads it as it builds the overlay. Elsewhere nothing sets it, so it stays zero
//! and moves nothing.

use std::sync::atomic::{AtomicU32, Ordering};

/// The safe area's left and top edges as fractions of the screen, as `f32` bits. Each is read
/// on its own, relaxed: a frame drawn with one old and one new value is a few pixels off, once.
static INSET_X: AtomicU32 = AtomicU32::new(0);
static INSET_Y: AtomicU32 = AtomicU32::new(0);

/// A reported inset edge, kept when it is a fraction of the screen below a half, else zero
/// (NaN, negative, or a report that would push the counter off the screen).
fn edge(v: f32) -> f32 {
    if v > 0.0 && v < 0.5 { v } else { 0.0 }
}

/// Store the safe area's left and top edges (fractions of the screen).
pub fn set_safe_inset(x: f32, y: f32) {
    INSET_X.store(edge(x).to_bits(), Ordering::Relaxed);
    INSET_Y.store(edge(y).to_bits(), Ordering::Relaxed);
}

/// The safe area's left and top edges (fractions of the screen), zero until set.
pub fn safe_inset() -> (f32, f32) {
    (
        f32::from_bits(INSET_X.load(Ordering::Relaxed)),
        f32::from_bits(INSET_Y.load(Ordering::Relaxed)),
    )
}

/// Whether the cursor shows: always with the menu open. Otherwise, on desktops, in a window
/// (fullscreen hides it). On Android, until the mouse is captured, because the OS only draws
/// it for a mouse, never for fingers.
#[must_use]
pub const fn cursor_shown(menu_open: bool, windowed: bool, relative: bool) -> bool {
    menu_open
        || if cfg!(target_os = "android") {
            !relative
        } else {
            windowed
        }
}

/// The C interface (`libs/video/rsx_host_ui.c`, `rsx_host_ui.h`).
pub mod ffi {
    use std::ffi::c_int;

    /// `void rsx_host_ui_set_safe_inset(float x, float y)`: [`super::set_safe_inset`]. Any
    /// thread.
    #[unsafe(no_mangle)]
    pub extern "C" fn rsx_host_ui_set_safe_inset(x: f32, y: f32) {
        super::set_safe_inset(x, y);
    }

    /// `int rsx_host_ui_safe_inset(float* x, float* y)`: [`super::safe_inset`] into `x` and
    /// `y` (either may be null). 1 when either edge is set.
    #[unsafe(no_mangle)]
    pub extern "C" fn rsx_host_ui_safe_inset(x: Option<&mut f32>, y: Option<&mut f32>) -> c_int {
        let (ix, iy) = super::safe_inset();
        if let Some(x) = x {
            *x = ix;
        }
        if let Some(y) = y {
            *y = iy;
        }
        c_int::from(ix != 0.0 || iy != 0.0)
    }

    /// `int ps3_cursor_shown(int menu_open, int windowed, int relative)`:
    /// [`super::cursor_shown`].
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_cursor_shown(
        menu_open: c_int,
        windowed: c_int,
        relative: c_int,
    ) -> c_int {
        c_int::from(super::cursor_shown(
            menu_open != 0,
            windowed != 0,
            relative != 0,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{cursor_shown, edge, ffi, safe_inset, set_safe_inset};

    #[test]
    fn inset_keeps_only_sane_edges() {
        assert_eq!(edge(0.04).to_bits(), 0.04f32.to_bits());
        for bad in [0.0, -0.1, 0.5, 0.9, f32::NAN, f32::INFINITY] {
            assert_eq!(edge(bad).to_bits(), 0, "{bad}");
        }
    }

    #[test]
    fn inset_round_trips_through_c() {
        set_safe_inset(0.03, 0.9);
        assert_eq!(safe_inset(), (0.03, 0.0));
        let (mut x, mut y) = (1.0, 1.0);
        assert_eq!(ffi::rsx_host_ui_safe_inset(Some(&mut x), Some(&mut y)), 1);
        assert_eq!((x, y), (0.03, 0.0));
        set_safe_inset(0.0, 0.0);
        assert_eq!(ffi::rsx_host_ui_safe_inset(None, None), 0);
    }

    #[test]
    fn cursor_rule() {
        assert!(cursor_shown(true, false, true));
        let android = cfg!(target_os = "android");
        assert_eq!(cursor_shown(false, true, true), !android);
        assert_eq!(cursor_shown(false, false, false), android);
    }
}
