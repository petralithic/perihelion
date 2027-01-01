//! The draws a frame left out because their pipelines are still being built, and whether the window
//! shows it.

use crate::clock;
use crate::rsx::frame_hold::FrameHold;

#[derive(Default)]
pub struct Hold {
    state: FrameHold,
    /// How many presents in a row keep the last complete frame up before draws wait for their
    /// pipelines; 0 is off.
    limit: u32,
    /// Left out of the frame so far.
    skipped: u32,
    /// Frames held, and shown incomplete.
    counts: [u32; 2],
    waited: u32,
    /// Presents since the picture last changed, and when it did.
    still: u32,
    shown_us: u64,
}

impl Hold {
    pub fn new(limit: u32) -> Self {
        Self {
            limit,
            ..Self::default()
        }
    }

    pub const fn skip(&mut self) {
        self.skipped += 1;
    }

    #[cfg(test)]
    pub const fn skipped(&self) -> u32 {
        self.skipped
    }

    /// Frames were held for as long as they may be: draws wait.
    pub const fn waits(&self) -> bool {
        self.state.wait != 0
    }

    /// At each present: whether to keep the last complete frame up. `compiling`: the title screen is
    /// held for the compile before play. `never`: draws wait, so none should be left out.
    pub fn present(&mut self, compiling: bool, never: bool) -> bool {
        let n = std::mem::take(&mut self.skipped);
        let hold = self.state.present_during(compiling, n, self.limit);
        if hold {
            self.still += 1;
        } else {
            let now = clock::us();
            if self.still != 0 {
                eprintln!(
                    "[RSX vulkan] picture held for {} frames, {:.1} ms since the last one",
                    self.still,
                    now.saturating_sub(self.shown_us) as f64 / 1e3
                );
            }
            self.still = 0;
            self.shown_us = now;
        }
        if n == 0 {
            return hold;
        }
        if never && self.waited < 20 {
            self.waited += 1;
            eprintln!("[RSX vulkan] wait mode: {n} draws skipped this frame");
        }
        let count = &mut self.counts[usize::from(!hold)];
        *count += 1;
        if *count <= 20 || count.is_multiple_of(64) {
            let what = if hold { "held" } else { "shown incomplete" };
            eprintln!(
                "[RSX vulkan] frame {what}: {n} draws skipped for pipelines still building ({count} so far)"
            );
        }
        hold
    }
}
