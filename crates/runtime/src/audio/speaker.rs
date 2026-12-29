//! The DualSense's own output: its player's two signals ([`super::ds_player`]) for the
//! controller's small speaker and its actuators.
//!
//! A DualSense on USB is also a 4-channel audio device: channels 1 and 2 feed the headset jack or
//! the speaker (the pad code switches the path), 3 and 4 the actuators. It has a clock of its own,
//! a few percent off the main output's.
//!
//! The settings (Settings > Controller, `settings.txt`) apply live: `APH_DS_SPEAKER`,
//! `APH_DS_SPK_VOL`, `APH_DS_HAPTICS`, `APH_DS_HAPTIC_VOL`, `APH_DS_RUMBLE`. For tests and tuning:
//! `APH_DS_RAW=<file>` runs the player with or without a controller and writes its speaker signal
//! there (raw f32 mono 48 kHz, one block per mixed block, beside `AUDIO_WAV8`'s channels);
//! `APH_DS_DEVICE=0` never opens the device; `APH_DS_SPEAKER_GAIN`, `APH_DS_SPEAKER_HZ`,
//! `APH_DS_HAPTIC_GAIN`.

use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use super::tap::{create, write_f32};
use super::{BLOCK, RATE, device, ds_player, var, var_f32};
use crate::host_options::HostOptions;

const HZ: f32 = RATE as f32;
/// The limiter's ceiling.
const CEILING: f32 = 0.9;
/// The actuators' most.
const FELT_MAX: f32 = 0.95;
/// The most frames a block becomes on the controller's clock (7% more), and channels.
const MAX_OUT: usize = BLOCK * 107 / 100 + 2;
const MAX_CHANNELS: usize = 8;

/// The game's motors (`cellPadSetActDirect`), and whether they are played here as tones: then
/// the pad code sends no rumble, whose emulation turns the audio haptics off while it runs.
pub struct Rumble {
    here: AtomicBool,
    /// The large motor's strength, and the small one's switch above it.
    motors: AtomicU32,
    /// When last set, in SDL's milliseconds.
    at: AtomicU64,
}

pub static RUMBLE: Rumble = Rumble::new();

impl Rumble {
    /// The game sends its rumble again and again while it lasts: older than this is off.
    const FRESH_MS: u64 = 150;

    const fn new() -> Self {
        Self {
            here: AtomicBool::new(false),
            motors: AtomicU32::new(0),
            at: AtomicU64::new(0),
        }
    }

    /// Whether the actuators play the rumble.
    #[must_use]
    pub fn here(&self) -> bool {
        self.here.load(Ordering::Relaxed)
    }

    pub fn set(&self, large: u8, small: bool, now_ms: u64) {
        self.at.store(now_ms, Ordering::Relaxed);
        let v = u32::from(large) | u32::from(small) << 8;
        self.motors.store(v, Ordering::Release);
    }

    /// The motors at `now_ms`.
    fn get(&self, now_ms: u64) -> (u8, bool) {
        let v = self.motors.load(Ordering::Acquire);
        // Set a moment after `now_ms` was read, it is as fresh as can be.
        if now_ms.saturating_sub(self.at.load(Ordering::Relaxed)) >= Self::FRESH_MS {
            return (0, false);
        }
        (v as u8, v >> 8 != 0)
    }
}

/// One biquad (RBJ cookbook), direct form 1.
#[derive(Clone, Copy, Debug)]
struct Biquad {
    b: [f32; 3],
    a: [f32; 2],
    x: [f32; 2],
    y: [f32; 2],
}

impl Biquad {
    #[allow(clippy::approx_constant, reason = "the filter as it was tuned")]
    fn new(highpass: bool, hz: f32) -> Self {
        let w = 2.0 * std::f32::consts::PI * hz / HZ;
        let (c, alpha) = (w.cos(), w.sin() / (2.0 * 0.7071));
        let a0 = 1.0 + alpha;
        let k = if highpass { 1.0 + c } else { 1.0 - c };
        let b0 = k / 2.0 / a0;
        Self {
            b: [b0, if highpass { -k } else { k } / a0, b0],
            a: [-2.0 * c / a0, (1.0 - alpha) / a0],
            x: [0.0; 2],
            y: [0.0; 2],
        }
    }

    fn run(&mut self, x: f32) -> f32 {
        let y = self.b[0] * x + self.b[1] * self.x[0] + self.b[2] * self.x[1]
            - self.a[0] * self.y[0]
            - self.a[1] * self.y[1];
        self.x = [x, self.x[0]];
        self.y = [y, self.y[0]];
        y
    }
}

/// About linear when quiet, never past 1.
fn soft(v: f32) -> f32 {
    v / (1.0 + v.abs())
}

/// What the settings make of the two signals now.
#[derive(Clone, Copy, Debug)]
pub struct Mix {
    volume: f32,
    /// The felt sounds' and the rumble's strengths; `None` with haptics off.
    haptics: Option<(f32, f32)>,
}

impl Mix {
    /// `actuators`: the device has their channels. The strengths scale what the limiters let
    /// through, on a loudness curve for the speaker: before them, most sounds sat in the limiter
    /// at any setting above a fifth, and the sliders did nothing.
    #[must_use]
    pub fn new(o: &HostOptions, actuators: bool) -> Self {
        let part = |percent: i32| percent as f32 / 100.0;
        Self {
            volume: if o.ds_speaker == 0 {
                0.0
            } else {
                part(o.ds_volume).powf(1.66)
            },
            haptics: (actuators && o.ds_haptics != 0)
                .then(|| (part(o.ds_haptic_vol), part(o.ds_rumble))),
        }
    }
}

/// The signals' shaping: the speaker is tiny, so bass (most of a gunshot's energy) only distorts
/// it. It is high-passed, then peak-limited: the gain drops at once to hold a peak and recovers
/// over 80 ms, so a shot keeps its shape. The actuators get their band, about 20 to 300 Hz.
struct Shape {
    gain: f32,
    felt_gain: f32,
    high: Biquad,
    felt: [Biquad; 3],
    /// The limiter's peak, and its decay per sample.
    peak: f32,
    decay: f32,
    /// The rumble's tones: a 40 Hz thump and a 150 Hz buzz.
    tones: [f64; 2],
}

/// The loudest samples of a block.
#[derive(Clone, Copy, Debug, Default)]
struct Peaks {
    input: f32,
    out: f32,
    felt: f32,
    limited: bool,
}

impl Shape {
    fn new(gain: f32, hz: f32, felt_gain: f32) -> Self {
        Self {
            gain,
            felt_gain,
            high: Biquad::new(true, if hz > 20.0 { hz } else { 200.0 }),
            felt: [
                Biquad::new(true, 20.0),
                Biquad::new(false, 300.0),
                Biquad::new(false, 300.0),
            ],
            peak: 0.0,
            decay: (-1.0 / (0.080 * HZ)).exp(),
            tones: [0.0; 2],
        }
    }

    /// Shapes a block of the player's signals in place.
    fn run(
        &mut self,
        mix: Mix,
        motors: (u8, bool),
        speaker: &mut [f32; BLOCK],
        felt: &mut [f32; BLOCK],
    ) -> Peaks {
        let mut p = Peaks::default();
        for v in speaker.iter_mut() {
            let x = *v * self.gain * 0.5;
            let y = self.high.run(x);
            self.peak = if y.abs() > self.peak {
                y.abs()
            } else {
                self.peak * self.decay
            };
            let g = if self.peak > CEILING {
                CEILING / self.peak
            } else {
                1.0
            };
            *v = y * g * mix.volume;
            p.input = p.input.max(x.abs());
            p.out = p.out.max(v.abs());
            p.limited |= g < 0.708;
        }
        let Some((strength, rumble)) = mix.haptics else {
            felt.fill(0.0);
            return p;
        };
        let large = 0.8 * f32::from(motors.0) / 255.0;
        let small = if motors.1 { 0.35 } else { 0.0 };
        for v in felt.iter_mut() {
            let x = self.felt.iter_mut().fold(*v, |x, q| q.run(x)) * self.felt_gain;
            #[allow(clippy::cast_possible_truncation, reason = "a phase")]
            let [a, b] = [(0, 40.0), (1, 150.0)].map(|(i, hz)| {
                let t = &mut self.tones[i];
                *t += hz / f64::from(RATE);
                if *t >= 1.0 {
                    *t -= 1.0;
                }
                (std::f32::consts::TAU * *t as f32).sin()
            });
            let tone = large * a + small * b;
            let h = FELT_MAX * (strength * soft(1.5 * x) + rumble * soft(1.5 * tone));
            *v = h.clamp(-FELT_MAX, FELT_MAX);
            p.felt = p.felt.max(v.abs());
        }
        p
    }
}

/// Follows the controller's clock. The two drift apart, and dropping a block whenever too many
/// were queued was a gap every 150 ms. Each block is resampled (linear) at a rate nudged by the
/// queue's depth instead, keeping about 3.5 blocks queued.
struct Follow {
    /// The last sample of each signal in the block before.
    before: [f32; 2],
    /// The read position: 0 is `before`, 1 the block's first sample.
    phase: f64,
    /// The learned ratio of the clocks, less 1.
    drift: f64,
}

impl Follow {
    const fn new() -> Self {
        Self {
            before: [0.0; 2],
            phase: 1.0,
            drift: 0.0,
        }
    }

    /// Writes frames of `channels` to `out` with `queued` frames waiting; how many frames.
    fn run(
        &mut self,
        speaker: &[f32; BLOCK],
        felt: &[f32; BLOCK],
        queued: u32,
        channels: usize,
        out: &mut [f32],
    ) -> usize {
        let off = f64::from(queued) / BLOCK as f64 - 3.5;
        self.drift = (self.drift + 2e-5 * off).clamp(-0.05, 0.05);
        let step = (1.0 + self.drift + 0.008 * off).clamp(0.94, 1.06);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a position inside the block"
        )]
        let at = |before: f32, s: &[f32; BLOCK], phase: f64| {
            let i = phase as usize;
            let a = if i == 0 { before } else { s[i - 1] };
            s.get(i)
                .map_or(a, |b| a + (b - a) * (phase - i as f64) as f32)
        };
        let mut n = 0;
        for frame in out.chunks_exact_mut(channels).take(MAX_OUT) {
            if self.phase > BLOCK as f64 {
                break;
            }
            frame.fill(0.0);
            // Both of the jack's channels: the speaker takes the right one.
            let sound = at(self.before[0], speaker, self.phase);
            frame.iter_mut().take(2).for_each(|c| *c = sound);
            if channels >= 4 {
                frame[2..4].fill(at(self.before[1], felt, self.phase));
            }
            n += 1;
            self.phase += step;
        }
        self.phase -= BLOCK as f64;
        self.before = [speaker[BLOCK - 1], felt[BLOCK - 1]];
        n
    }
}

/// What reached the speaker since the last line about it.
#[derive(Clone, Copy, Debug, Default)]
struct Report {
    blocks: u32,
    loud: u32,
    limited: u32,
    felt: u32,
    dropped: u32,
    dropped_loud: u32,
    dry: u32,
    peaks: Peaks,
    queue: Option<(u32, u32)>,
}

impl Report {
    fn add(&mut self, p: Peaks, queued: u32, dropped: bool) {
        let loud = p.out > 0.003;
        self.blocks += 1;
        self.loud += u32::from(loud);
        self.limited += u32::from(p.limited);
        self.felt += u32::from(p.felt > 0.02);
        self.dropped += u32::from(dropped);
        self.dropped_loud += u32::from(dropped && loud);
        self.dry += u32::from(queued == 0);
        self.peaks.out = self.peaks.out.max(p.out);
        self.peaks.input = self.peaks.input.max(p.input);
        self.peaks.felt = self.peaks.felt.max(p.felt);
        let (low, high) = self.queue.unwrap_or((queued, queued));
        self.queue = Some((low.min(queued), high.max(queued)));
    }

    fn say(&self, drift: f64) {
        let depth = |q: u32| f64::from(q) / BLOCK as f64;
        let (low, high) = self.queue.unwrap_or_default();
        eprintln!(
            "[cellAudio] DualSense speaker: sound in {}% of the last 30 s, peak {:.2} (in {:.2}, limited in {} blocks); dropped {} blocks ({} with sound), ran dry {}, queue {:.1}-{:.1} blocks, clock {:+.2}%; haptics in {}%, peak {:.2}",
            self.loud * 100 / self.blocks,
            self.peaks.out,
            self.peaks.input,
            self.limited,
            self.dropped,
            self.dropped_loud,
            self.dry,
            depth(low),
            depth(high),
            drift * 100.0,
            self.felt * 100 / self.blocks,
            self.peaks.felt,
        );
    }
}

/// The signal path behind the player, without the device.
pub struct Chain {
    shape: Shape,
    follow: Follow,
    channels: usize,
    report: Report,
    lines: u32,
    debug: bool,
    out: [f32; MAX_OUT * MAX_CHANNELS],
}

impl Chain {
    #[must_use]
    pub fn new(channels: u32) -> Self {
        Self {
            shape: Shape::new(
                var_f32("APH_DS_SPEAKER_GAIN").unwrap_or(2.0),
                var_f32("APH_DS_SPEAKER_HZ").unwrap_or(200.0),
                var_f32("APH_DS_HAPTIC_GAIN").unwrap_or(3.0),
            ),
            follow: Follow::new(),
            channels: (channels as usize).clamp(1, MAX_CHANNELS),
            report: Report::default(),
            lines: 0,
            debug: var("APH_DS_DEBUG").is_some_and(|v| v.starts_with('1')),
            out: [0.0; MAX_OUT * MAX_CHANNELS],
        }
    }

    /// Whether the device has the actuators' channels.
    #[must_use]
    pub const fn actuators(&self) -> bool {
        self.channels >= 4
    }

    /// A block of the player's signals as the device's interleaved frames, with `queued` frames
    /// waiting there; `None` when it is so far ahead (85 ms) that the block is dropped.
    pub fn run(
        &mut self,
        mix: Mix,
        motors: (u8, bool),
        speaker: &mut [f32; BLOCK],
        felt: &mut [f32; BLOCK],
        queued: u32,
    ) -> Option<&[f32]> {
        let peaks = self.shape.run(mix, motors, speaker, felt);
        let n = self
            .follow
            .run(speaker, felt, queued, self.channels, &mut self.out);
        let drop = queued > BLOCK as u32 * 16;
        self.report.add(peaks, queued, drop);
        if self.report.blocks >= 30 * RATE / BLOCK as u32 {
            let r = std::mem::take(&mut self.report);
            if (r.loud + r.felt + r.dropped > 0 || self.debug) && self.lines < 200 {
                self.lines += 1;
                r.say(self.follow.drift);
            }
        }
        (!drop).then(|| &self.out[..n * self.channels])
    }
}

/// The controller's output while cellAudio runs. Dropping it closes the device and gives the
/// rumble back to the motors.
pub struct Speaker {
    chain: Option<Chain>,
    raw: Option<File>,
}

impl Speaker {
    /// Opens the controller's audio device, if one is there and DualSense Plus is on.
    #[must_use]
    pub fn open() -> Option<Self> {
        let raw = create("APH_DS_RAW");
        if raw.is_some() {
            eprintln!("[cellAudio] DualSense player capture (APH_DS_RAW)");
        }
        let chain = Self::device();
        if raw.is_none() && chain.is_none() {
            return None;
        }
        ds_player::enable(true);
        Some(Self { chain, raw })
    }

    fn device() -> Option<Chain> {
        if var("APH_DS_DEVICE").is_some_and(|v| v.starts_with('0')) {
            return None;
        }
        let o = crate::host_ui::options();
        if o.ds_plus == 0 {
            eprintln!(
                "[cellAudio] DualSense speaker and haptics: off (the DualSense Plus mod is not on)"
            );
            return None;
        }
        let (name, channels, hz) = match device::ds_open("Wireless Controller", RATE, BLOCK as u32)
        {
            Ok(Some(d)) => d,
            Ok(None) => {
                eprintln!("[cellAudio] DualSense speaker: no controller audio device (USB only)");
                return None;
            }
            Err(e) => {
                eprintln!("[cellAudio] DualSense speaker: {e}");
                return None;
            }
        };
        let chain = Chain::new(channels);
        let haptics = chain.actuators() && o.ds_haptics != 0;
        RUMBLE.here.store(haptics, Ordering::Relaxed);
        eprintln!(
            "[cellAudio] DualSense speaker: \"{name}\" open, {channels} channels, {hz} Hz, {BLOCK}-sample buffer; speaker {}, volume {}%",
            if o.ds_speaker == 0 { "off" } else { "on" },
            o.ds_volume
        );
        eprintln!(
            "[cellAudio] DualSense haptics: {}",
            if haptics {
                "on (weapons, impacts, explosions and the game's rumble on the actuators; Settings > Controller)"
            } else {
                "off (rumble)"
            }
        );
        Some(chain)
    }

    /// The next block of the player's sounds to the controller.
    pub fn block(&mut self) {
        let (mut speaker, mut felt) = ([0.0; BLOCK], [0.0; BLOCK]);
        ds_player::lock().render(&ds_player::Live, &mut speaker, &mut felt);
        if let Some(f) = &mut self.raw {
            write_f32(f, speaker.iter().copied());
        }
        let Some(chain) = &mut self.chain else { return };
        let mix = Mix::new(&crate::host_ui::options(), chain.actuators());
        RUMBLE.here.store(mix.haptics.is_some(), Ordering::Relaxed);
        let motors = RUMBLE.get(crate::pad::ticks_ms());
        let queued = device::ds_queued();
        if let Some(frames) = chain.run(mix, motors, &mut speaker, &mut felt, queued) {
            device::ds_write(frames);
        }
    }
}

impl Drop for Speaker {
    fn drop(&mut self) {
        ds_player::enable(false);
        RUMBLE.here.store(false, Ordering::Relaxed);
        device::ds_close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(volume: i32, felt: i32, rumble: i32) -> HostOptions {
        HostOptions {
            ds_speaker: 1,
            ds_volume: volume,
            ds_haptics: 1,
            ds_haptic_vol: felt,
            ds_rumble: rumble,
            ..HostOptions::default()
        }
    }

    fn tone(from: usize, hz: f32, level: f32) -> [f32; BLOCK] {
        std::array::from_fn(|i| level * (std::f32::consts::TAU * hz * (from + i) as f32 / HZ).sin())
    }

    /// Runs `blocks` of a tone; the peak of channel `c` in the last one.
    fn peak(chain: &mut Chain, mix: Mix, level: f32, c: usize) -> f32 {
        let mut peak = 0.0f32;
        for b in 0..40 {
            let mut s = tone(b * BLOCK, 1000.0, level);
            let mut f = tone(b * BLOCK, 100.0, level);
            let out = chain.run(mix, (0, false), &mut s, &mut f, 896).unwrap();
            peak = out.chunks(4).fold(0.0, |p, f| p.max(f[c].abs()));
        }
        peak
    }

    #[test]
    fn the_volume_counts_behind_the_limiter() {
        let full = peak(
            &mut Chain::new(4),
            Mix::new(&options(100, 0, 0), true),
            4.0,
            1,
        );
        assert!((0.85..=CEILING + 1e-3).contains(&full), "limited: {full}");
        let half = peak(
            &mut Chain::new(4),
            Mix::new(&options(50, 0, 0), true),
            4.0,
            1,
        );
        assert!((half / full - 0.5f32.powf(1.66)).abs() < 0.01, "{half}");
    }

    #[test]
    fn haptics_follow_their_setting_and_channels() {
        let felt = peak(
            &mut Chain::new(4),
            Mix::new(&options(100, 100, 0), true),
            0.3,
            2,
        );
        assert!(felt > 0.1);
        let mut o = options(100, 100, 100);
        o.ds_haptics = 0;
        assert_eq!(peak(&mut Chain::new(4), Mix::new(&o, true), 0.3, 2), 0.0);
        assert!(Mix::new(&options(1, 1, 1), false).haptics.is_none());
    }

    #[test]
    fn the_queue_settles_on_a_clock_that_runs_slow() {
        // The device plays 2% slower than the mix: the queue stays near 3.5 blocks.
        let mut chain = Chain::new(2);
        let mix = Mix::new(&options(100, 0, 0), false);
        let mut queued = 0.0f64;
        for b in 0..40_000 {
            let out = chain.run(
                mix,
                (0, false),
                &mut [0.1; BLOCK],
                &mut [0.0; BLOCK],
                queued as u32,
            );
            let n = out.expect("never far enough ahead to drop").len() / 2;
            queued = (queued + n as f64 - 0.98 * BLOCK as f64).max(0.0);
            assert!(b < 100 || queued > 0.0, "ran dry");
        }
        assert!((3.0..4.5).contains(&(queued / BLOCK as f64)), "{queued}");
    }

    #[test]
    fn a_runaway_queue_drops_the_block() {
        let mut c = Chain::new(4);
        let mix = Mix::new(&options(100, 100, 100), true);
        let (s, f) = (&mut [0.1; BLOCK], &mut [0.0; BLOCK]);
        assert!(c.run(mix, (0, false), s, f, 16 * 256).is_some());
        assert!(c.run(mix, (0, false), s, f, 16 * 256 + 1).is_none());
    }

    /// The C subtracted the two times unsigned: a request between the mixer's look at the clock
    /// and at the motors made the rumble miss a block.
    #[test]
    fn rumble_set_just_now_plays_and_an_old_one_is_off() {
        let r = Rumble::new();
        r.set(255, true, 1001);
        assert_eq!(r.get(1000), (255, true));
        assert_eq!(r.get(1150), (255, true));
        assert_eq!(r.get(1151), (0, false));
    }
    /// The C left the flag set at `cellAudioQuit`: from then on the pad sent no rumble, and
    /// nothing played it.
    #[test]
    fn closing_gives_the_rumble_back_to_the_motors() {
        RUMBLE.here.store(true, Ordering::Relaxed);
        drop(Speaker {
            chain: None,
            raw: None,
        });
        assert!(!RUMBLE.here());
    }
}
