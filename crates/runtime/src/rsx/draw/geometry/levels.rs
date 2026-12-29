//! When the game has left a level: the caches then hold a world that is gone, and the backend's
//! heap can be packed anew. Told from presents alone, for any game.

use super::heap::Use;

/// A frame with this many draws shows the world; one with fewer than [`IDLE_DRAWS`] is a loading
/// screen.
const WORLD_DRAWS: u32 = 64;
const IDLE_DRAWS: u32 = 32;
/// Frames of world before it can have been left.
const PLAYED: u32 = 30;
/// This many frames of loading screen, or a present this late, are a load.
const IDLE: u32 = 60;
const STALL_US: u64 = 2_000_000;
/// Frames between two resets.
const APART: u32 = 600;
/// Less than this held is not worth one.
const LOAD_LEAST: u64 = 8 << 20;
const TURNOVER_LEAST: u64 = 32 << 20;
/// Drawn lately, it is no turnover.
const TURNOVER_HOT: u64 = 4 << 20;
/// Frames between two looks at what is still drawn.
const LOOK: u32 = 60;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Left {
    /// The world is back after a loading screen or a long stall.
    Load,
    /// Two looks running found nearly nothing held still drawn: a load that shows a world of its
    /// own.
    Turnover,
}

impl Left {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Load => "level load",
            Self::Turnover => "scene turnover",
        }
    }
}

#[derive(Debug, Default)]
pub struct Levels {
    last_present: Option<u64>,
    /// Frames of world, counted up to [`PLAYED`].
    played: u32,
    /// Frames of loading screen since.
    idle: u32,
    stalled: bool,
    /// The last look found nearly nothing drawn.
    cold: bool,
    last_reset: u32,
}

impl Levels {
    /// After a present, with the draws of its frame and the bytes the caches hold. `in_use` is
    /// asked only when it matters. Some: the caches must go, and are taken to have gone.
    pub fn present(
        &mut self,
        now_us: u64,
        frame: u32,
        draws: u32,
        held: u64,
        in_use: impl FnOnce() -> Use,
    ) -> Option<Left> {
        let last = self.last_present.replace(now_us);
        let late = last.is_some_and(|t| now_us.saturating_sub(t) >= STALL_US);
        let due = frame >= self.last_reset + APART;
        if draws >= WORLD_DRAWS {
            let loaded = self.idle >= IDLE || self.stalled;
            if self.played == PLAYED && loaded && held >= LOAD_LEAST && due {
                self.reset(frame);
                self.played = 1;
                return Some(Left::Load);
            }
            self.played = (self.played + 1).min(PLAYED);
            self.idle = 0;
            self.stalled = false;
        } else if draws < IDLE_DRAWS && self.played == PLAYED {
            self.idle += 1;
        }
        self.stalled |= self.played == PLAYED && late;

        if frame.is_multiple_of(LOOK) && due {
            let was = std::mem::take(&mut self.cold);
            if held >= TURNOVER_LEAST {
                let u = in_use();
                self.cold = u.cold * 100 >= u.held * 95 && u.hot < TURNOVER_HOT;
            }
            if was && self.cold {
                self.reset(frame);
                return Some(Left::Turnover);
            }
        }
        None
    }

    /// The caches were emptied in `frame`.
    pub const fn reset(&mut self, frame: u32) {
        self.last_reset = frame;
        self.idle = 0;
        self.stalled = false;
        self.cold = false;
    }
}
