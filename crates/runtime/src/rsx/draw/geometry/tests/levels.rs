//! When the caches are emptied, by presents alone.

use super::super::heap::Use;
use super::super::levels::{Left, Levels};
use std::ops::RangeInclusive;

const MB: u64 = 1 << 20;
const WORLD: u32 = 100;
const LOADING: u32 = 5;
/// All of it cold.
const GONE: Use = Use {
    held: 40 * MB,
    cold: 40 * MB,
    hot: 0,
};

#[derive(Default)]
struct Game {
    levels: Levels,
    now_us: u64,
}

impl Game {
    /// Presents these frames, 60 a second: the first that empties the caches, and why.
    fn frames(&mut self, all: RangeInclusive<u32>, draws: u32, u: Use) -> Option<(u32, Left)> {
        for frame in all {
            self.now_us += 16_667;
            let left = (self.levels).present(self.now_us, frame, draws, u.held, || u);
            if let Some(left) = left {
                return Some((frame, left));
            }
        }
        None
    }
}

/// Still drawn.
fn hot(held: u64) -> Use {
    Use {
        held,
        cold: 0,
        hot: held,
    }
}

#[test]
fn a_loading_screen_and_then_the_world_is_a_load() {
    let mut g = Game::default();
    let u = hot(10 * MB);
    assert_eq!(g.frames(1..=700, WORLD, u), None);
    assert_eq!(g.frames(701..=759, LOADING, u), None);
    assert_eq!(g.frames(760..=800, WORLD, u), None, "59 frames are none");
    assert_eq!(g.frames(801..=860, LOADING, u), None);
    assert_eq!(g.frames(861..=861, WORLD, u), Some((861, Left::Load)));
    // 600 frames apart.
    assert_eq!(g.frames(862..=1300, WORLD, u), None);
    assert_eq!(g.frames(1301..=1400, LOADING, u), None);
    assert_eq!(g.frames(1401..=1500, WORLD, u), None);
    assert_eq!(g.frames(1501..=1600, LOADING, u), None);
    assert_eq!(g.frames(1601..=1700, WORLD, u), Some((1601, Left::Load)));
}

#[test]
fn a_loading_screen_before_any_world_or_with_little_held_is_none() {
    let mut g = Game::default();
    assert_eq!(g.frames(1..=700, LOADING, hot(10 * MB)), None);
    assert_eq!(g.frames(701..=900, WORLD, hot(10 * MB)), None);
    assert_eq!(g.frames(901..=1000, LOADING, hot(8 * MB - 1)), None);
    assert_eq!(g.frames(1001..=1100, WORLD, hot(8 * MB - 1)), None);
}

#[test]
fn a_long_stall_is_a_load() {
    let mut g = Game::default();
    let u = hot(8 * MB);
    assert_eq!(g.frames(1..=700, WORLD, u), None);
    g.now_us += 1_900_000;
    assert_eq!(g.frames(701..=710, WORLD, u), None);
    g.now_us += 2_000_000;
    assert_eq!(g.frames(711..=720, WORLD, u), Some((712, Left::Load)));
}

#[test]
fn two_looks_that_find_all_cold_are_a_turnover() {
    let mut g = Game::default();
    let turnover = |frame| Some((frame, Left::Turnover));
    assert_eq!(g.frames(1..=2000, WORLD, GONE), turnover(660));
    assert_eq!(g.frames(661..=2000, WORLD, GONE), turnover(1320));
    let some_hot = Use {
        hot: 4 * MB,
        cold: 96 * MB,
        held: 100 * MB,
    };
    assert_eq!(g.frames(1321..=3000, WORLD, some_hot), None);
    let some_warm = Use {
        cold: 37 * MB,
        ..GONE
    };
    assert_eq!(g.frames(3001..=4000, WORLD, some_warm), None);
}

/// The C left its count of cold looks as it was when a look found less than 32 MB held.
#[test]
fn a_look_that_finds_little_held_ends_the_streak() {
    let mut g = Game::default();
    let little = Use {
        held: 20 * MB,
        cold: 20 * MB,
        hot: 0,
    };
    assert_eq!(g.frames(1..=600, WORLD, GONE), None);
    assert_eq!(g.frames(601..=660, WORLD, little), None);
    assert_eq!(g.frames(661..=720, WORLD, GONE), None, "one look");
    assert_eq!(
        g.frames(721..=780, WORLD, GONE),
        Some((780, Left::Turnover))
    );
}

#[test]
fn a_reset_starts_the_wait_and_the_streak_anew() {
    let mut g = Game::default();
    assert_eq!(g.frames(1..=600, WORLD, GONE), None);
    g.levels.reset(601);
    assert_eq!(g.frames(601..=1260, WORLD, GONE), None);
    assert_eq!(
        g.frames(1261..=1320, WORLD, GONE),
        Some((1320, Left::Turnover))
    );
}
