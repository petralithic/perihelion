//! The game window's mouse capture for the camera: what was asked and what the OS gave.
//!
//! On desktops a capture (relative mouse mode) is in force as soon as SDL says yes, so asked and
//! given are the same. On Android, SDL's relative mode asks for pointer capture
//! (`requestPointerCapture`), which the OS grants later or never; a patched SDL reports the
//! outcome as an `SDL_APH_ANDROID_MOUSE_CAPTURE` user event. Until then the capture is only
//! requested: the camera takes no motion, but the window must not ask again on every event.
//!
//! `host_input.rs` keeps the [`Capture`] and `libs/video/rsx_host_ui.c` makes the SDL calls;
//! the decisions are here.

use std::ffi::c_int;

/// Whether a capture waits for the OS to grant it (Android) or holds once SDL says yes.
const ASYNC_GRANT: bool = cfg!(target_os = "android");

/// `rsx_mcap_t`: the capture asked for and the capture in force.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capture {
    /// The OS gives the mouse to the window: motion turns the camera.
    pub granted: c_int,
    /// The window asked for it and SDL accepted (a grant may still be owed).
    pub requested: c_int,
}

/// What an OS capture report does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Report {
    /// The capture holds from now on (it did not before).
    Began,
    /// It already held.
    Held,
    /// Lost, refused or no longer wanted: let it go.
    Release,
}

impl Capture {
    /// Asked for or in force.
    #[must_use]
    pub const fn any(self) -> bool {
        self.granted != 0 || self.requested != 0
    }

    /// A request that would change nothing: asking again while a grant is owed or held, or
    /// letting go of nothing. Only when grants come late, where asking again would restart the
    /// OS request; a desktop call is cheap and resets the motion as before.
    #[must_use]
    pub const fn redundant(self, on: bool, async_grant: bool) -> bool {
        async_grant && on == (self.requested != 0) && (on || self.granted == 0)
    }

    /// After asking SDL for capture `on`, which `captured` says SDL accepted. The flag is true
    /// when the capture is newly asked for (the window drops the jump into relative mode).
    #[must_use]
    pub const fn after_request(self, on: bool, captured: bool, async_grant: bool) -> (Self, bool) {
        let requested = on && captured;
        let next = Self {
            granted: (requested && !async_grant) as c_int,
            requested: requested as c_int,
        };
        let newly = requested
            && if async_grant {
                self.requested == 0
            } else {
                self.granted == 0
            };
        (next, newly)
    }

    /// After the OS reports capture `os_granted`. `wanted` is whether play still wants it
    /// (asked for, no menu or save screen up, keyboard and mouse on, the window focused).
    #[must_use]
    pub const fn after_report(self, os_granted: bool, wanted: bool) -> (Self, Report) {
        if os_granted && wanted && self.requested != 0 {
            let report = if self.granted != 0 {
                Report::Held
            } else {
                Report::Began
            };
            (
                Self {
                    granted: 1,
                    requested: 1,
                },
                report,
            )
        } else {
            (self, Report::Release)
        }
    }
}

/// The C interface (`libs/video/rsx_host_ui.c`).
pub mod ffi {
    use super::{ASYNC_GRANT, Capture};
    use std::ffi::c_int;

    /// `int rsx_mcap_redundant(rsx_mcap_t c, int on)`: [`Capture::redundant`] for this
    /// platform.
    #[unsafe(no_mangle)]
    pub extern "C" fn rsx_mcap_redundant(c: Capture, on: c_int) -> c_int {
        c_int::from(c.redundant(on != 0, ASYNC_GRANT))
    }
}

#[cfg(test)]
mod tests {
    use super::{Capture, Report};

    const NONE: Capture = Capture {
        granted: 0,
        requested: 0,
    };
    const OWED: Capture = Capture {
        granted: 0,
        requested: 1,
    };
    const HELD: Capture = Capture {
        granted: 1,
        requested: 1,
    };

    #[test]
    fn desktop_holds_at_once_and_never_skips() {
        assert_eq!(NONE.after_request(true, true, false), (HELD, true));
        assert_eq!(HELD.after_request(true, true, false), (HELD, false));
        assert_eq!(HELD.after_request(false, true, false), (NONE, false));
        assert_eq!(NONE.after_request(true, false, false), (NONE, false));
        for c in [NONE, HELD] {
            for on in [false, true] {
                assert!(!c.redundant(on, false));
            }
        }
    }

    #[test]
    fn android_waits_for_the_grant() {
        let (c, newly) = NONE.after_request(true, true, true);
        assert_eq!((c, newly), (OWED, true));
        assert!(c.any());
        assert!(c.redundant(true, true));
        assert!(!c.redundant(false, true));
        assert_eq!(c.after_report(true, true), (HELD, Report::Began));
        assert_eq!(HELD.after_report(true, true), (HELD, Report::Held));
        assert!(HELD.redundant(true, true));
        assert!(NONE.redundant(false, true));
        assert!(!NONE.any());
    }

    #[test]
    fn android_releases_when_refused_or_unwanted() {
        assert_eq!(OWED.after_report(false, true).1, Report::Release);
        assert_eq!(HELD.after_report(true, false).1, Report::Release);
        assert_eq!(NONE.after_report(true, true).1, Report::Release);
        assert_eq!(HELD.after_request(false, true, true), (NONE, false));
    }

    #[test]
    fn c_layout() {
        assert_eq!(std::mem::size_of::<Capture>(), 8);
    }
}
