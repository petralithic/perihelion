//! Compiling shaders up front: building every pipeline the profile has needed before (the
//! saved pipeline list, at this run's internal resolution) and the shipped shader keys found
//! so far, while the player waits behind a progress bar, instead of in the background while
//! they play (a new pipeline mid-play was a stall of up to several seconds on MoltenVK).
//!
//! The renderer pre-warms the list at boot and keeps the newest variants for the draws
//! (`RSX_PIPELINE_PREWARM_KEEP_MAX`, 4096). This module drives that same pre-warm in the
//! foreground: [`Foreground`] starts it through a [`Backend`] (the renderer, through the C
//! shim in [`ffi`]), reports progress for the progress bar, honours the skip key and logs how
//! long the compile took and how many pipelines it kept.
//!
//! The setting lives in settings.txt as `APH_COMPILE_SHADERS` ([`Setting`]): `startup` (the
//! default) compiles before play, with the game held at its title screen, and `background`
//! compiles while playing, as before. "Compile shaders now" in the settings menu is an
//! action, not a stored value.

pub mod ffi;

use std::time::{Duration, Instant};

/// The settings.txt key.
pub const ENV: &str = "APH_COMPILE_SHADERS";

/// When shaders compile.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Setting {
    /// Only in the background while playing.
    Background,
    /// Before playing, behind a progress bar (the default).
    #[default]
    AtStartup,
}

impl Setting {
    /// Reads a settings.txt value; anything unknown is the default, [`Setting::AtStartup`].
    pub fn parse(v: &str) -> Self {
        match v.trim().to_ascii_lowercase().as_str() {
            "background" | "off" | "0" => Self::Background,
            _ => Self::AtStartup,
        }
    }

    /// The setting from the environment settings.txt is loaded into.
    pub fn from_env() -> Self {
        std::env::var(ENV).map_or_else(|_| Self::default(), |v| Self::parse(&v))
    }

    /// The settings.txt value.
    pub const fn value(self) -> &'static str {
        match self {
            Self::Background => "background",
            Self::AtStartup => "startup",
        }
    }

    /// What the settings menu shows.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Background => "While playing",
            Self::AtStartup => "Before playing",
        }
    }

    /// The other value (the menu's left and right: there are two).
    #[must_use]
    pub const fn cycle(self) -> Self {
        match self {
            Self::Background => Self::AtStartup,
            Self::AtStartup => Self::Background,
        }
    }
}

/// The pre-warm's counters, as the renderer reports them, and the shader keys' work.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Counts {
    /// Variants built so far (kept or, past the keep limit, built and destroyed).
    pub built: u32,
    /// Variants whose pipeline creation failed.
    pub failed: u32,
    /// Variants whose programs aren't in the shader cache (nothing to build from).
    pub absent: u32,
    /// Whether the pre-warm's workers are still running.
    pub running: bool,
    /// Pipelines kept alive for the draws, and the limit on them.
    pub kept: u32,
    pub keep_cap: u32,
    /// Shipped shader-key pairs finished, and those found and waiting or compiling.
    pub keys_done: u32,
    pub keys_pending: u32,
    /// The keys' first look through the game's memory has not finished, so none are found yet.
    pub keys_scanning: bool,
}

impl Counts {
    /// Pre-warm variants dealt with, one way or another.
    pub const fn done(&self) -> u32 {
        self.built + self.failed + self.absent
    }
}

/// The renderer side of the pre-warm.
pub trait Backend {
    /// Joins the pre-warm of every listed variant at this run's resolution with workers up
    /// to `threads` in all, and returns how many variants are listed; 0 when there is nothing
    /// to build (no list yet, no caches). Called again on every poll: workers join as the
    /// pre-warm gets going and as slots free up.
    fn start(&mut self, threads: u32) -> u32;
    /// The pre-warm's counters now.
    fn counts(&self) -> Counts;
    /// Asks the workers to stop after the pipeline each is building; the rest stays to the
    /// background compiles while playing.
    fn stop(&mut self);
}

/// Where a foreground compile is.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum Phase {
    Idle = 0,
    Running = 1,
    Done = 2,
    Skipped = 3,
    /// Nothing listed to build.
    Nothing = 4,
}

/// One foreground compile: started, polled each frame, finished or skipped.
#[derive(Debug)]
pub struct Foreground {
    phase: Phase,
    /// Pre-warm variants listed.
    listed: u32,
    /// Shader-key pairs already done when the compile began (not counted as its work).
    keys_base: u32,
    last: Counts,
    started: Option<Instant>,
    took: Duration,
    threads: u32,
}

impl Default for Foreground {
    fn default() -> Self {
        Self {
            phase: Phase::Idle,
            listed: 0,
            keys_base: 0,
            last: Counts::default(),
            started: None,
            took: Duration::ZERO,
            threads: 1,
        }
    }
}

impl Foreground {
    pub const fn phase(&self) -> Phase {
        self.phase
    }

    /// Work items in this compile: the listed variants and the shader-key pairs found.
    const fn total(&self) -> u32 {
        self.listed + self.last.keys_done.saturating_sub(self.keys_base) + self.last.keys_pending
    }

    /// Work items finished.
    fn done(&self) -> u32 {
        self.last.done().min(self.listed) + self.last.keys_done.saturating_sub(self.keys_base)
    }

    /// Starts a compile unless one is running. `threads` 0 means all cores but one.
    pub fn begin(&mut self, b: &mut dyn Backend, threads: u32) -> Phase {
        if self.phase == Phase::Running {
            return self.phase;
        }
        let threads = if threads == 0 {
            worker_threads()
        } else {
            threads
        };
        self.threads = threads;
        self.listed = b.start(threads);
        self.last = b.counts();
        self.keys_base = self.last.keys_done;
        self.took = Duration::ZERO;
        // A new profile lists nothing, and the first frame comes before the shader keys have
        // looked through memory: wait for that look, or a first play compiles in the level.
        if self.listed == 0 && self.last.keys_pending == 0 && !self.last.keys_scanning {
            self.phase = Phase::Nothing;
            self.started = None;
            eprintln!(
                "[shaders] compile up front: nothing listed yet (they are recorded as you play)"
            );
        } else {
            self.phase = Phase::Running;
            self.started = Some(Instant::now());
            eprintln!(
                "[shaders] compile up front: {} listed pipelines and {} shader-key pairs on {threads} threads",
                self.listed, self.last.keys_pending
            );
        }
        self.phase
    }

    /// Called each frame while running: reads the counters and ends the compile when the
    /// workers are done or `skip` was pressed.
    pub fn poll(&mut self, b: &mut dyn Backend, skip: bool) -> Phase {
        if self.phase != Phase::Running {
            return self.phase;
        }
        self.listed = self.listed.max(b.start(self.threads));
        self.last = b.counts();
        let prewarm_done = !self.last.running || self.last.done() >= self.listed;
        let finished = prewarm_done && self.last.keys_pending == 0 && !self.last.keys_scanning;
        if skip && !finished {
            b.stop();
            self.last = b.counts();
            self.end(Phase::Skipped);
        } else if finished {
            self.end(Phase::Done);
        }
        self.phase
    }

    fn end(&mut self, phase: Phase) {
        self.phase = phase;
        self.took = self.started.map_or(Duration::ZERO, |t| t.elapsed());
        let c = self.last;
        eprintln!(
            "[shaders] compile up front: {} after {:.1} s, {} of {} built ({} failed, {} without their programs), \
             {} shader-key pairs, {} kept for the draws (limit {})",
            if phase == Phase::Skipped {
                "skipped"
            } else {
                "done"
            },
            self.took.as_secs_f64(),
            c.built,
            self.listed,
            c.failed,
            c.absent,
            c.keys_done.saturating_sub(self.keys_base),
            c.kept,
            c.keep_cap
        );
    }

    /// The share done, 0 to 1, for the progress bar.
    #[allow(clippy::cast_precision_loss, reason = "a progress bar's share")]
    pub fn fraction(&self) -> f32 {
        let total = self.total();
        if total == 0 {
            // Running with nothing counted yet: still looking for the game's shaders.
            return if matches!(self.phase, Phase::Idle | Phase::Running) {
                0.0
            } else {
                1.0
            };
        }
        (self.done().min(total) as f32 / total as f32).clamp(0.0, 1.0)
    }

    /// The same in a few letters, for a menu's row.
    pub fn short(&self) -> String {
        let (done, total) = (self.done().min(self.total()), self.total());
        match self.phase {
            Phase::Idle => String::new(),
            Phase::Running if total == 0 => "Looking".into(),
            Phase::Running => {
                crate::host_ui::words::fill("{} of {}", &[&done.to_string(), &total.to_string()])
            }
            Phase::Done => "Ready".into(),
            Phase::Skipped => "Skipped".into(),
            Phase::Nothing => "Play a while first".into(),
        }
    }

    /// What the compile is doing and about how long it has left.
    pub fn label(&self) -> String {
        let (done, total) = (self.done().min(self.total()), self.total());
        match self.phase {
            Phase::Idle => String::new(),
            Phase::Running if total == 0 => "Getting shaders ready".into(),
            Phase::Running => {
                let elapsed = self.started.map_or(Duration::ZERO, |t| t.elapsed());
                let left = match time_left(elapsed, done, total) {
                    Some(s) if s > 60 => ", over a minute left".into(),
                    Some(s) => format!(", about {s} seconds left"),
                    None => String::new(),
                };
                format!("Getting shaders ready: {done} of {total}{left}")
            }
            Phase::Done => "Shaders ready".into(),
            Phase::Skipped => "Skipped: the rest get ready while you play".into(),
            Phase::Nothing => "No shaders listed yet: they are recorded as you play".into(),
        }
    }
}

/// Why the player is waiting and how to skip it, under [`Foreground::label`] while it runs.
/// `touch`: a touch screen, which has a Circle button and no Esc key.
pub const fn why(touch: bool) -> [&'static str; 2] {
    [
        "Usually only on the first start. It keeps the picture from freezing when a level loads.",
        if touch {
            "Press Circle to skip."
        } else {
            "Press Esc or Circle to skip."
        },
    ]
}

/// About how many seconds are left, in steps of five, from the pace so far; `None` until there
/// is a pace to go by (three seconds and a twentieth of the work).
fn time_left(elapsed: Duration, done: u32, total: u32) -> Option<u32> {
    if elapsed < Duration::from_secs(3) || done == 0 || done.saturating_mul(20) < total {
        return None;
    }
    let left = elapsed.as_millis() * u128::from(total.saturating_sub(done)) / u128::from(done);
    let steps = u32::try_from(left.div_ceil(5000)).unwrap_or(u32::MAX);
    Some(steps.max(1).saturating_mul(5))
}

/// Compile workers in all while the game is being played: the background builders' and
/// pre-warm's default too, so gameplay, audio and the render thread keep the other cores.
pub const GAMEPLAY_WORKERS: u32 = 2;

/// All cores but one (the render thread keeps presenting the progress bar), at least one:
/// for a compile while the game is held at its title screen.
pub fn worker_threads() -> u32 {
    std::thread::available_parallelism()
        .map_or(1, |n| u32::try_from(n.get()).unwrap_or(u32::MAX))
        .saturating_sub(1)
        .max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Fake {
        listed: u32,
        c: Counts,
        stopped: bool,
        threads: u32,
        starts: u32,
    }

    impl Backend for Fake {
        fn start(&mut self, threads: u32) -> u32 {
            self.threads = threads;
            if self.starts == 0 {
                self.c.running = self.listed > 0;
            }
            self.starts += 1;
            self.listed
        }
        fn counts(&self) -> Counts {
            self.c
        }
        fn stop(&mut self) {
            self.stopped = true;
            self.c.running = false;
        }
    }

    #[test]
    fn setting_round_trips_and_unknown_is_before_playing() {
        for s in [Setting::Background, Setting::AtStartup] {
            assert_eq!(Setting::parse(s.value()), s);
            assert_eq!(s.cycle().cycle(), s);
        }
        assert_eq!(Setting::parse(" Background "), Setting::Background);
        assert_eq!(Setting::parse("off"), Setting::Background);
        assert_eq!(Setting::parse("sometimes"), Setting::AtStartup);
        assert_eq!(Setting::default(), Setting::AtStartup);
    }

    #[test]
    fn runs_to_done_with_progress() {
        let mut b = Fake {
            listed: 4,
            ..Fake::default()
        };
        let mut f = Foreground::default();
        assert_eq!(f.begin(&mut b, 2), Phase::Running);
        assert_eq!(b.threads, 2);
        b.c.built = 1;
        b.c.absent = 1;
        assert_eq!(f.poll(&mut b, false), Phase::Running);
        assert!((f.fraction() - 0.5).abs() < f32::EPSILON);
        assert!(f.label().contains("2 of 4"));
        b.c.built = 3;
        b.c.running = false;
        assert_eq!(f.poll(&mut b, false), Phase::Done);
        assert!((f.fraction() - 1.0).abs() < f32::EPSILON);
        assert!(!b.stopped);
        // A finished compile stays finished; a new one can start.
        assert_eq!(f.poll(&mut b, true), Phase::Done);
        b.starts = 0;
        b.c = Counts::default();
        assert_eq!(f.begin(&mut b, 2), Phase::Running);
        assert!(b.starts >= 1 && b.c.running);
    }

    #[test]
    fn waits_for_the_shader_keys_found() {
        let mut b = Fake {
            listed: 2,
            ..Fake::default()
        };
        b.c.keys_done = 5; // before the compile: not its work
        b.c.keys_pending = 2;
        let mut f = Foreground::default();
        assert_eq!(f.begin(&mut b, 2), Phase::Running);
        b.c.built = 2;
        b.c.running = false;
        assert_eq!(f.poll(&mut b, false), Phase::Running);
        assert!(f.label().contains("2 of 4"));
        b.c.keys_done = 7;
        b.c.keys_pending = 0;
        assert_eq!(f.poll(&mut b, false), Phase::Done);
        assert_eq!(f.label(), "Shaders ready");
    }

    #[test]
    fn keys_alone_are_something_to_wait_for() {
        let mut b = Fake::default();
        b.c.keys_pending = 3;
        let mut f = Foreground::default();
        assert_eq!(f.begin(&mut b, 1), Phase::Running);
        b.c.keys_pending = 0;
        b.c.keys_done = 3;
        assert_eq!(f.poll(&mut b, false), Phase::Done);
    }

    /// A new profile: nothing listed, and the first frame comes before the shader keys have
    /// looked through memory. The compile must wait for them, not end as having nothing to do.
    #[test]
    fn a_new_profile_waits_for_the_first_scan() {
        let mut b = Fake::default();
        b.c.keys_scanning = true;
        let mut f = Foreground::default();
        assert_eq!(f.begin(&mut b, 1), Phase::Running);
        assert!(f.fraction().abs() < f32::EPSILON);
        assert_eq!(f.label(), "Getting shaders ready");
        assert_eq!(f.poll(&mut b, false), Phase::Running);
        b.c.keys_scanning = false;
        b.c.keys_pending = 4;
        assert_eq!(f.poll(&mut b, false), Phase::Running);
        assert!(f.label().contains("0 of 4"));
        b.c.keys_pending = 0;
        b.c.keys_done = 4;
        assert_eq!(f.poll(&mut b, false), Phase::Done);
    }

    #[test]
    fn the_time_left_follows_the_pace() {
        let s = Duration::from_secs;
        assert_eq!(time_left(s(2), 50, 100), None, "too early to tell");
        assert_eq!(time_left(s(4), 2, 100), None, "too little done");
        assert_eq!(time_left(s(4), 0, 0), None);
        assert_eq!(time_left(s(10), 100, 300), Some(20));
        assert_eq!(time_left(s(10), 100, 310), Some(25), "rounded up to five");
        assert_eq!(
            time_left(s(30), 299, 300),
            Some(5),
            "never zero while it runs"
        );
    }

    #[test]
    fn the_skip_line_names_what_the_player_has() {
        assert!(why(false)[1].contains("Esc") && why(false)[1].contains("Circle"));
        assert!(!why(true)[1].contains("Esc") && why(true)[1].contains("Circle"));
    }

    #[test]
    fn a_scan_that_finds_nothing_ends_the_wait() {
        let mut b = Fake::default();
        b.c.keys_scanning = true;
        let mut f = Foreground::default();
        assert_eq!(f.begin(&mut b, 1), Phase::Running);
        b.c.keys_scanning = false;
        assert_eq!(f.poll(&mut b, false), Phase::Done);
    }

    #[test]
    fn skip_stops_the_workers() {
        let mut b = Fake {
            listed: 10,
            ..Fake::default()
        };
        let mut f = Foreground::default();
        f.begin(&mut b, 1);
        b.c.built = 3;
        assert_eq!(f.poll(&mut b, true), Phase::Skipped);
        assert!(b.stopped);
        assert!(f.label().starts_with("Skipped"));
    }

    #[test]
    fn nothing_listed() {
        let mut b = Fake::default();
        let mut f = Foreground::default();
        assert_eq!(f.begin(&mut b, 0), Phase::Nothing);
        assert!(b.threads >= 1);
        assert!((f.fraction() - 1.0).abs() < f32::EPSILON);
    }
}
