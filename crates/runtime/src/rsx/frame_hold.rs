//! Which frames the window may show while pipelines are still being built.
//!
//! In async pipeline mode a draw whose pipeline is not ready is skipped, so its frame lacks a
//! pass (after a cold level load, the materials over the light pre-pass's normals). Such a frame
//! is not shown: the last complete one stays up. When that has gone on for `limit` presents, the
//! renderer waits for its pipelines instead of skipping, so the next frame is complete.

/// The state between presents, owned by the backend.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameHold {
    /// Incomplete frames in a row, held or (with nothing to hold yet) shown.
    pub held: u32,
    /// Not 0 once a complete frame has been shown.
    pub shown: u32,
    /// Not 0 while draws must wait for their pipelines rather than be skipped.
    pub wait: u32,
}

impl FrameHold {
    /// [`present`](Self::present), but every frame is shown while the title screen is held for
    /// the up-front compile (`compiling`): each carries the progress bar, over whatever part of
    /// the title is ready.
    pub const fn present_during(&mut self, compiling: bool, skipped: u32, limit: u32) -> bool {
        if compiling {
            self.held = 0;
            self.wait = 0;
            return false;
        }
        self.present(skipped, limit)
    }

    /// At a present: whether to keep the last complete frame up, given the draws this frame
    /// skipped. A `limit` of 0 turns holding off. Before the first complete frame there is
    /// nothing to keep up, so frames are shown, but the wait still starts after `limit` of them.
    /// A frame still incomplete after the renderer waited for a further `limit` presents is
    /// shown, so the picture can never freeze for good.
    pub const fn present(&mut self, skipped: u32, limit: u32) -> bool {
        if skipped == 0 {
            *self = Self {
                held: 0,
                shown: 1,
                wait: 0,
            };
            return false;
        }
        if limit == 0 || self.held >= limit.saturating_mul(2) {
            return false;
        }
        self.held += 1;
        if self.held >= limit {
            self.wait = 1;
        }
        self.shown != 0
    }
}

/// `int rsx_frame_hold(rsx_frame_hold_state* s, u32 skipped, u32 limit)`: [`FrameHold::present`].
///
/// # Safety
///
/// `s` points to a state only this thread uses during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_frame_hold(s: *mut FrameHold, skipped: u32, limit: u32) -> i32 {
    let held = crate::prewarm::ffi::held();
    // SAFETY: the caller's contract.
    unsafe { s.as_mut() }.map_or(0, |s| i32::from(s.present_during(held, skipped, limit)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_frames_are_shown() {
        let mut h = FrameHold::default();
        for _ in 0..3 {
            assert!(!h.present(0, 30));
        }
        assert_eq!((h.held, h.wait), (0, 0));
    }

    /// The up-front compile's progress bar moves: no frame is held, and none makes draws wait.
    #[test]
    fn the_title_screen_is_shown_while_it_compiles() {
        let mut h = FrameHold::default();
        assert!(!h.present_during(false, 0, 30));
        for _ in 0..100 {
            assert!(!h.present_during(true, 5, 30));
            assert_eq!((h.held, h.wait), (0, 0));
        }
        // Afterwards incomplete frames are held again, from the start.
        assert!(h.present_during(false, 5, 30));
        assert_eq!(h.held, 1);
    }

    /// The cold load: a build longer than the limit never puts an incomplete frame up, because
    /// the renderer starts waiting, and a complete frame ends the wait.
    #[test]
    fn a_long_build_never_shows_an_incomplete_frame() {
        let mut h = FrameHold::default();
        assert!(!h.present(0, 30));
        for i in 1..=30 {
            assert_eq!(h.wait, 0, "present {i}");
            assert!(h.present(5, 30), "present {i}");
        }
        assert_eq!(h.wait, 1);
        assert!(!h.present(0, 30));
        assert_eq!((h.held, h.wait), (0, 0));
    }

    /// Nothing complete to keep up yet: shown, but not for longer than the limit.
    #[test]
    fn the_first_frames_wait_after_the_limit_too() {
        let mut h = FrameHold::default();
        for _ in 0..30 {
            assert_eq!(h.wait, 0);
            assert!(!h.present(5, 30));
        }
        assert_eq!(h.wait, 1);
    }

    /// Holding turned off: every frame is shown and no draw waits.
    #[test]
    fn holding_turned_off() {
        let mut off = FrameHold {
            shown: 1,
            ..FrameHold::default()
        };
        assert!(!off.present(5, 0));
        assert_eq!(off.wait, 0);
    }

    #[test]
    fn the_picture_never_freezes_for_good() {
        let mut h = FrameHold {
            shown: 1,
            ..FrameHold::default()
        };
        assert_eq!((0..100).take_while(|_| h.present(1, 4)).count(), 8);
    }
}
