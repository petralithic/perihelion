//! The mixing thread: the game's ports into the host's output.
//!
//! ```text
//! ring in guest memory --align, mix--> stretch --ratio--> device queue --> SDL's own callback
//!          ^ read index: tick (real time, leaning 1% to keep the queue near its target)
//! ```
//!
//! A host that can't make 187.5 blocks a second has less sound than time. Filling the
//! difference with silence was a crackle, a dozen 5 ms holes a second at 15 fps. Here the sound
//! plays longer at the same pitch, as far as it must; at full supply it is untouched, sample for
//! sample.
//!
//! No code of the runtime runs in the device's callback: it takes blocks from SDL's stream (or
//! WASAPI's buffer), which this thread keeps 21 to 107 ms full. The thread never waits for a
//! game thread but for the short locks of [`Ports`] and the DualSense player, neither held over
//! I/O or a wait.
//!
//! All state belongs to one run of the thread, so a game that quits cellAudio and starts it again
//! begins afresh.

use super::cadence::{self, Cadence};
use super::lean::{Lean, Level, count_unread};
use super::ports::{Filled, Memory, PORTS, Ports};
use super::ratio::RatioCtl;
use super::stretch::{FRAME, Stretch};
use super::tap::Taps;
use super::{BLOCK, RATE, finish, var, var_num};
use std::sync::{Mutex, MutexGuard, PoisonError};

const BLOCK_US: f64 = BLOCK as f64 * 1e6 / RATE as f64;
/// What every device holds at least: 21 ms.
const DEVICE_BLOCKS: u32 = 4;
/// The most blocks kept in hand after dropouts: 128 ms.
const MAX_TARGET: u32 = 24;
/// Between reports.
const REPORT_US: u64 = 30_000_000;

/// The world around the engine: guest memory, the clock and the output.
pub trait Host: Memory {
    /// The guest's clock, in microseconds.
    fn now_us(&self) -> u64;
    /// Frames the output can take now; `None` with no output. A stretched output
    /// ([`Host::stretched`]) says a block while under `dev_min` blocks are queued, else 0.
    fn room(&mut self, dev_min: u32) -> Option<usize>;
    /// Frames queued and not played.
    fn queued(&mut self) -> u32;
    fn write(&mut self, stereo: &[f32]);
    /// Until the output may have taken some: a millisecond or so.
    fn wait(&mut self);
    /// Whether this output goes through the stretcher and the game's read index runs on the
    /// clock. Otherwise the output itself paces the mix, a block at a time.
    fn stretched(&self) -> bool;
    /// An audio period passed: tells the queue with IPC key `key`. False when it is full or gone.
    fn notify(&self, key: u64) -> bool;
    /// A block is about to be mixed: the controller's own player, on its own output.
    fn speaker(&mut self);
    /// Frames the output dropped for want of room, and the size of its buffer (`AUDIO_RATE`).
    fn dropped(&self) -> (u64, usize) {
        (0, 0)
    }
}

/// How deep the output's queues are.
#[derive(Clone, Copy, Debug)]
pub struct Depth {
    /// Blocks the device is kept topped up to.
    pub min: u32,
    /// Blocks it may hold.
    pub max: u32,
    /// Blocks wanted in the stretcher beyond that, at the least.
    pub base: u32,
    /// Treat a burst as buffer and stretch at most 1.25 from dry ([`super::ratio`]).
    pub gentle: bool,
}

impl Depth {
    /// This platform's. On Apple platforms and Android the whole process stops for 20 to 60 ms
    /// at a hitch (a shader compile, a load), the mixing thread with it. With 21 ms in the device
    /// that was a hole, and the blocks that piled up meanwhile then played 3% fast. There the
    /// device is kept at 43 ms and takes up to 107 ms of what the stretcher has beyond its next
    /// hop: a stall plays on from the device.
    #[must_use]
    pub const fn platform() -> Self {
        let deep = cfg!(any(target_vendor = "apple", target_os = "android"));
        Self {
            min: if deep { 8 } else { DEVICE_BLOCKS },
            max: if deep { 20 } else { DEVICE_BLOCKS },
            base: 6,
            gentle: deep,
        }
    }

    /// The output before the deeper queue (`APH_AUDIO_LEGACY=1`, for A/B).
    const LEGACY: Self = Self {
        min: DEVICE_BLOCKS,
        max: DEVICE_BLOCKS,
        base: 6,
        gentle: false,
    };

    /// The least the stretcher's target settles to under the frame rate limit `cap` (0: none).
    /// 6 blocks do at 60 fps, where the game finishes about 3 a frame. A steady 30 finishes 6.25
    /// at once every 33 ms and ran dry just before each frame: 12 cover the gap.
    fn floor(&self, cap: i32) -> u32 {
        if (1..60).contains(&cap) {
            self.base.max(12)
        } else {
            self.base
        }
    }
}

/// The switches read when the thread starts.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub depth: Depth,
    /// `APH_FPS_CAP`.
    pub fps_cap: i32,
    /// `APH_AUDIO_NOWAIT`: read on and publish without waiting for finished blocks (for A/B).
    pub nowait: bool,
    /// The reserve follows the game's frame times ([`cadence`]).
    pub cadence: bool,
}

impl Options {
    #[must_use]
    pub fn from_env() -> Self {
        let legacy = var("APH_AUDIO_LEGACY").is_some_and(|v| v.starts_with('1'));
        Self {
            depth: if legacy {
                Depth::LEGACY
            } else {
                Depth::platform()
            },
            fps_cap: var_num("APH_FPS_CAP").unwrap_or(0),
            nowait: var("APH_AUDIO_NOWAIT").is_some(),
            cadence: cadence::enabled(),
        }
    }
}

/// What the game's calls and the mixing thread share.
pub struct Shared {
    pub filled: Filled,
    state: Mutex<State>,
}

/// The part of [`Shared`] under the lock.
pub struct State {
    pub ports: Ports,
    pub queues: Queues,
}

/// The game's event queues told of each audio period, by IPC key.
#[derive(Clone, Copy, Debug, Default)]
pub struct Queues([Option<u64>; 8]);

impl Queues {
    /// Adds `key`; false when it is there already or none is free. A key added twice would hear
    /// each period twice.
    pub fn add(&mut self, key: u64) -> bool {
        if self.0.contains(&Some(key)) {
            return false;
        }
        self.0
            .iter_mut()
            .find(|q| q.is_none())
            .map(|q| *q = Some(key))
            .is_some()
    }

    pub fn remove(&mut self, key: u64) -> bool {
        self.0
            .iter_mut()
            .find(|q| **q == Some(key))
            .map(|q| *q = None)
            .is_some()
    }

    #[must_use]
    pub fn is_full(&self) -> bool {
        self.0.iter().all(Option::is_some)
    }
}

impl Default for Shared {
    fn default() -> Self {
        Self::new()
    }
}

impl Shared {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            filled: Filled::new(),
            state: Mutex::new(State {
                ports: Ports::new(),
                queues: Queues([None; 8]),
            }),
        }
    }

    pub fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Closes every port and forgets the queues.
    pub fn reset(&self) {
        let mut s = self.lock();
        s.ports.close_all(&self.filled);
        s.queues = Queues::default();
    }
}

/// The counters at the last report.
#[derive(Default)]
struct Report {
    since: Option<u64>,
    finished: u32,
    stretch: super::stretch::Stats,
    index_steps: u32,
    dropouts: u32,
    jumps: u32,
    /// Reports in a row without a dropout.
    quiet: u32,
}

/// The pace of an output that isn't stretched.
#[derive(Default)]
struct Pace {
    blocks: u64,
    /// When block 0 was due, by the clock.
    from: Option<u64>,
}

/// One run of the mixing thread.
pub struct Engine<'a, H> {
    shared: &'a Shared,
    pub host: H,
    opts: Options,
    /// Blocks wanted in the stretcher beyond its frame: +2 per dropout with sound.
    target: u32,
    stretch: Stretch,
    ratio: RatioCtl,
    /// The last output was at exactly ratio 1: only then may the device take extra blocks.
    exact: bool,
    lean: Lean,
    cadence: Cadence,
    /// When the read index moves next, in microseconds.
    next_tick: Option<f64>,
    mix: [f32; 2 * BLOCK],
    /// The last frame mixed, and whether the next block follows it.
    last: [f32; 2],
    splice: bool,
    fades: u64,
    report: Report,
    pace: Pace,
    taps: Taps,
}

impl<'a, H: Host> Engine<'a, H> {
    pub fn new(shared: &'a Shared, host: H, opts: Options) -> Self {
        Self {
            shared,
            host,
            opts,
            target: opts.depth.floor(opts.fps_cap),
            stretch: Stretch::new(),
            ratio: RatioCtl::default(),
            exact: true,
            lean: Lean::default(),
            cadence: Cadence::default(),
            next_tick: None,
            mix: [0.0; 2 * BLOCK],
            last: [0.0; 2],
            splice: false,
            fades: 0,
            report: Report::default(),
            pace: Pace::default(),
            taps: Taps::from_env(),
        }
    }

    /// The blocks wanted in the stretcher now.
    #[must_use]
    pub const fn target(&self) -> u32 {
        self.target
    }

    /// The stretcher's counters.
    #[must_use]
    pub const fn stats(&self) -> super::stretch::Stats {
        self.stretch.stats
    }

    /// One turn: everything that is due now, then a wait.
    pub fn turn(&mut self) {
        let room = self.host.room(self.opts.depth.min);
        if self.host.stretched() && !self.opts.nowait && room.is_some() {
            self.clock();
            self.feed();
            self.account();
            self.play();
            self.host.wait();
        } else {
            self.direct(room);
        }
    }

    /// The clock of what the game sees: one step per block of real time, with the period event
    /// its frame waits on. The device's clock is not this one, so a step leans 1% to keep what is
    /// buffered near the target; a bigger target then fills without silence.
    fn clock(&mut self) {
        #[allow(clippy::cast_precision_loss, reason = "microseconds since the start")]
        let now = self.host.now_us() as f64;
        // After a stall of this thread: go on from now, no burst.
        let mut due = self
            .next_tick
            .filter(|t| now - t <= 40_000.0)
            .unwrap_or(now);
        while now >= due {
            let tick = {
                let mut s = self.shared.lock();
                s.ports.tick(&self.shared.filled, &self.host)
            };
            self.report.index_steps += tick.steps;
            let mut lean = 1.0;
            if let Some((unread, max_lag)) = tick.waiting {
                let level = Level {
                    device: self.device_blocks(),
                    stretcher: self.stretcher_blocks(),
                    unread: f64::from(unread),
                    want: self
                        .cadence
                        .effective_want(f64::from(self.target + self.opts.depth.min)),
                    max_lag,
                };
                lean = self
                    .lean
                    .step(level, count_unread(), self.cadence.reserve());
                self.cadence.level(self.lean.ema, level.want);
            }
            due += BLOCK_US * lean;
            self.notify();
        }
        self.next_tick = Some(due);
    }

    fn notify(&mut self) {
        // Copied, so that no queue's lock is taken inside the ports'.
        let queues = self.shared.lock().queues;
        for key in queues.0.into_iter().flatten() {
            let ok = self.host.notify(key);
            self.taps.event(ok);
        }
        self.taps.stats();
    }

    /// Everything the game has finished goes to the stretcher at once.
    fn feed(&mut self) {
        for _ in 0..16 {
            #[allow(clippy::cast_precision_loss, reason = "milliseconds since the start")]
            let now_ms = self.host.now_us() as f64 / 1000.0;
            let supply = {
                let mut unused = Cadence::default();
                let c = if self.opts.cadence {
                    &mut self.cadence
                } else {
                    &mut unused
                };
                let mut s = self.shared.lock();
                s.ports.align(&self.shared.filled, c, now_ms)
            };
            if supply.jumped {
                self.report.jumps += 1;
                self.splice = true;
            }
            if supply.late || (supply.unpaced && self.buffered() >= f64::from(self.target)) {
                return;
            }
            self.mix_block(true);
            self.host.speaker();
            self.stretch.push(&self.mix);
        }
    }

    /// One block of every running port into `mix`, clipped. After a jump in the game's ring it
    /// glides from the last frame over 2 ms, where a step would click.
    fn mix_block(&mut self, wait: bool) {
        self.mix.fill(0.0);
        self.taps.ring(&self.host, self.shared);
        {
            let taps = &mut self.taps;
            let mut s = self.shared.lock();
            s.ports
                .mix(&self.shared.filled, &self.host, wait, &mut self.mix, |b| {
                    taps.port(&b);
                });
        }
        finish(
            &mut self.mix,
            std::mem::take(&mut self.splice),
            &mut self.last,
        );
    }

    /// Fills the device: always to its minimum, and beyond it with what the stretcher holds past
    /// a hop and a block. Those extra blocks only at ratio 1, where a step is exact: no stretched
    /// block waits in the deeper queue.
    fn play(&mut self) {
        let Depth { min, max, .. } = self.opts.depth;
        while self.host.room(min).is_some_and(|r| r > 0) && self.play_block() {}
        if max > DEVICE_BLOCKS {
            while self.exact
                && self.stretcher_blocks() >= 3.0
                && self.host.queued() < BLOCK as u32 * max
                && self.play_block()
            {}
        }
    }

    /// One block from the stretcher to the device, at the ratio the level asks for. False before
    /// the stretcher's first frame.
    fn play_block(&mut self) -> bool {
        let target = f64::from(self.target);
        let have = self.buffered();
        let keep = self.cadence.effective_target(target);
        let r = self.ratio.next(have, target, keep, self.opts.depth.gentle);
        self.exact = r == 1.0;
        self.stretch.set_ratio(r);
        let mut out = [0.0; 2 * BLOCK];
        if !self.stretch.pull(&mut out) {
            return false;
        }
        self.taps.mix(&out);
        self.host.write(&out);
        true
    }

    /// Blocks in the stretcher beyond the frame it needs in hand.
    fn stretcher_blocks(&self) -> f64 {
        (self.stretch.level() - FRAME as f64).max(0.0) / BLOCK as f64
    }

    fn device_blocks(&mut self) -> f64 {
        f64::from(self.host.queued()) / BLOCK as f64
    }

    /// Those, and what the device holds beyond its minimum.
    fn buffered(&mut self) -> f64 {
        let Depth { min, max, .. } = self.opts.depth;
        let mut have = self.stretcher_blocks();
        if max > DEVICE_BLOCKS {
            have += (self.device_blocks() - f64::from(min)).max(0.0);
        }
        have
    }

    /// Raises the target after a dropout, and every 30 s, if the sound was ever short, says how
    /// much was stretched, how often it stopped and what the game made of its 187.5 blocks a
    /// second. A quiet minute brings the target back down: a level load must not leave its
    /// latency for good.
    fn account(&mut self) {
        let now = self.host.now_us();
        let stats = self.stretch.stats;
        if stats.fades != self.fades {
            self.report.dropouts += u32::try_from(stats.fades - self.fades).unwrap_or(u32::MAX);
            self.fades = stats.fades;
            let sound = self.shared.lock().ports.take_sound();
            if sound && self.target < MAX_TARGET {
                self.target += 2;
                eprintln!(
                    "[cellAudio] the game fell behind the audio: keeping {} blocks ({} ms) in hand from now on",
                    self.target,
                    self.target * BLOCK as u32 * 1000 / RATE
                );
            }
        }
        let finished = self.shared.filled.finished(0);
        let r = &mut self.report;
        let Some(since) = r.since else {
            r.since = Some(now);
            r.finished = finished;
            r.index_steps = 0;
            return;
        };
        let took = now.saturating_sub(since);
        if took < REPORT_US {
            return;
        }
        #[allow(clippy::cast_precision_loss, reason = "counts of half a minute")]
        {
            let sec = took as f64 / 1e6;
            let was = r.stretch;
            let steps = stats.steps - was.steps;
            let stretched = stats.stretched_steps - was.stretched_steps;
            let share = |n: u64| (n * 100).checked_div(steps).unwrap_or(0);
            if r.dropouts != 0 || r.jumps != 0 || stretched != 0 {
                eprintln!(
                    "[cellAudio] in the last 30 s: stretched {}% of the time, {} dropouts, {} jumps, game finished {:.1} blocks/s, read index {:.1}/s (in hand {} blocks); output {:.1} blocks/s, read {:.1}/s, stretcher holds {:.1} blocks, out of the ring's past {}%",
                    share(stretched),
                    r.dropouts,
                    r.jumps,
                    f64::from(finished.wrapping_sub(r.finished)) / sec,
                    f64::from(r.index_steps) / sec,
                    self.target,
                    steps as f64 * 2.0 / sec,
                    (stats.advanced - was.advanced) as f64 / BLOCK as f64 / sec,
                    (self.stretch.level() - FRAME as f64).max(0.0) / BLOCK as f64,
                    share(stats.lagged - was.lagged),
                );
            }
        }
        let quiet = if r.dropouts != 0 { 0 } else { r.quiet + 1 };
        *r = Report {
            since: Some(now),
            finished,
            stretch: stats,
            quiet,
            ..Report::default()
        };
        if quiet >= 2 && self.target > self.opts.depth.floor(self.opts.fps_cap) {
            self.target -= 2;
            r.quiet = 0;
        }
        self.lean_report();
    }

    fn lean_report(&mut self) {
        let Some(line) = self.lean.report() else {
            return;
        };
        let (gap, depth) = self.cadence.report();
        if depth > 0.0 {
            eprintln!(
                "{line}; long frames: the game's audio arrives every {gap:.1} ms, {depth:.1} blocks kept for it"
            );
        } else {
            eprintln!("{line}");
        }
        if let Some(l) = crate::spu::spurs_sched::sound_share() {
            eprintln!("{l}");
        }
    }

    /// Without the stretcher: a block whenever the device has room for one, so the game is paced
    /// by the device's clock, or by the guest's with no device.
    fn direct(&mut self, room: Option<usize>) {
        if let Some(r) = room {
            if r < BLOCK {
                self.host.wait();
                return;
            }
            self.pace.from = None;
            let (_, buffer) = self.host.dropped();
            // Under half a block queued: about to play silence. Not while it first fills.
            if self.pace.blocks > 64 && buffer > 0 && r + BLOCK / 2 >= buffer {
                self.taps.underruns += 1;
            }
        } else {
            let now = self.host.now_us();
            let due = *self.pace.from.get_or_insert(now);
            if now < due {
                self.host.wait();
                return;
            }
            // More than 50 ms behind (the device just went away, a debugger stop): drop the
            // backlog instead of mixing it in a burst.
            let from = if now - due > 50_000 { now } else { due };
            // 5333.3 us: a third of a microsecond is carried by the block's number.
            let us = |b: u64| b * BLOCK as u64 * 1_000_000 / u64::from(RATE);
            let b = self.pace.blocks;
            self.pace.from = Some(from + us(b + 1) - us(b));
        }
        self.pace.blocks += 1;
        self.mix_block(false);
        self.taps.mix(&self.mix);
        self.host.speaker();
        self.host.write(&self.mix);
        let (dropped, buffer) = self.host.dropped();
        let now = self.host.now_us();
        self.taps.rate(now, &self.mix, dropped, buffer, self.shared);
        self.notify();
    }
}

const _: () = assert!(PORTS == 8);

#[cfg(test)]
mod tests;
