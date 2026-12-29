//! cellAudio's switches for finding out where sound goes missing, all off by default:
//!
//! - `AUDIO_WAV=<file>`: the final mix, raw f32le stereo 48 kHz (`ffmpeg -f f32le -ar 48000 -ac 2`);
//! - `AUDIO_WAV8=<file>`: port 0 as the game wrote it, raw f32le with all its channels
//!   (7.1: L R C LFE RL RR SL SR), so which sounds sit where;
//! - `AUDIO_PEAK=1`: the mix's loudest sample every 200 blocks and each port's ring every 400;
//!   `AUDIO_PEAK=<n>`: the rings of every block from mix `n` on, `AUDIO_PEAK_N` (96) of them;
//! - `AUDIO_RATE=1`: every 5 s, blocks mixed, silent ones, holes, underruns and drops of an
//!   output that isn't stretched;
//! - `AUDIO_STATS=1`: every 940 blocks of port 0, how many held sound and how many period events
//!   reached the game.

use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

use super::engine::{Host, Shared};
use super::ports::{PORTS, Played};
use super::{BLOCK, var, var_num};

/// Blocks written to `AUDIO_WAV8`, the capture's time for the DualSense line log (`[ds-line]`).
static WAV8_BLOCKS: AtomicU64 = AtomicU64::new(0);

#[must_use]
pub fn wav8_blocks() -> u64 {
    WAV8_BLOCKS.load(Ordering::Relaxed)
}

/// The file named by `name`, made new.
pub fn create(name: &str) -> Option<File> {
    let path = var(name).filter(|p| !p.is_empty())?;
    File::create(&path)
        .inspect_err(|e| eprintln!("[cellAudio] {name}={path}: {e}"))
        .ok()
}

/// Appends host-endian floats as f32le.
pub fn write_f32(f: &mut File, samples: impl Iterator<Item = f32>) {
    let mut bytes = [0u8; BLOCK * 8 * 4];
    let mut n = 0;
    for (d, s) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(samples) {
        *d = s.to_le_bytes();
        n += 4;
    }
    let _ = f.write_all(&bytes[..n]);
}

#[derive(Default)]
struct Rate {
    from: Option<u64>,
    blocks: u32,
    silent: u32,
    dropped: u64,
    underruns: u64,
}

/// The open taps.
pub struct Taps {
    wav: Option<File>,
    wav8: Option<File>,
    peak: Option<u64>,
    peak_len: u64,
    rate: Option<Rate>,
    stats: bool,
    /// Mixes so far.
    mixes: u64,
    pub underruns: u64,
    blocks: u32,
    with_sound: u32,
    events: u32,
    lost: u32,
}

impl Taps {
    #[must_use]
    pub fn from_env() -> Self {
        Self {
            wav: create("AUDIO_WAV"),
            wav8: create("AUDIO_WAV8"),
            peak: var_num("AUDIO_PEAK").filter(|&n| n > 0),
            peak_len: var_num("AUDIO_PEAK_N").unwrap_or(96),
            rate: var("AUDIO_RATE").map(|_| Rate::default()),
            stats: var("AUDIO_STATS").is_some(),
            mixes: 0,
            underruns: 0,
            blocks: 0,
            with_sound: 0,
            events: 0,
            lost: 0,
        }
    }

    /// Before a mix: the rings, when `AUDIO_PEAK` asks for them now.
    pub fn ring(&mut self, host: &impl Host, shared: &Shared) {
        let Some(from) = self.peak else { return };
        self.mixes += 1;
        let now = if from > 1 {
            (from..from.saturating_add(self.peak_len)).contains(&self.mixes)
        } else {
            self.mixes.is_multiple_of(400)
        };
        if !now {
            return;
        }
        let t = host.now_us();
        let s = shared.lock();
        for line in (0..PORTS).filter_map(|i| s.ports.ring_map(host, i)) {
            eprintln!("[audio-ring] t={t} {line}");
        }
    }

    /// A port's block as it is mixed.
    pub fn port(&mut self, b: &Played<'_>) {
        if b.port != 0 {
            return;
        }
        if self.stats {
            self.blocks += 1;
            self.with_sound += u32::from(b.samples.iter().any(|&x| x != 0));
        }
        if let Some(f) = &mut self.wav8 {
            let samples = b.samples.as_chunks::<4>().0;
            write_f32(f, samples.iter().map(|s| f32::from_be_bytes(*s)));
            WAV8_BLOCKS.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// A finished stereo block.
    pub fn mix(&mut self, stereo: &[f32]) {
        if let Some(f) = &mut self.wav {
            write_f32(f, stereo.iter().copied());
        }
        if self.peak.is_some() && self.mixes.is_multiple_of(200) {
            let peak = stereo.iter().fold(0.0f32, |p, x| p.max(x.abs()));
            eprintln!("[audio-peak] block#{} peak={peak:.4}", self.mixes);
        }
    }

    /// A period event that reached its queue, or didn't.
    pub const fn event(&mut self, ok: bool) {
        if ok {
            self.events += 1;
        } else {
            self.lost += 1;
        }
    }

    pub fn stats(&mut self) {
        if !self.stats || self.blocks < 940 {
            return;
        }
        eprintln!(
            "[audio-stats] blocks={} with-pcm={} ({}%) events ok={} fail={}",
            self.blocks,
            self.with_sound,
            self.with_sound * 100 / self.blocks,
            self.events,
            self.lost
        );
        (self.blocks, self.with_sound, self.events, self.lost) = (0, 0, 0, 0);
    }

    /// After each block of an output that isn't stretched.
    pub fn rate(&mut self, now: u64, mix: &[f32], dropped: u64, buffer: usize, shared: &Shared) {
        let Some(r) = &mut self.rate else { return };
        let from = *r.from.get_or_insert(now);
        r.blocks += 1;
        r.silent += u32::from(mix.iter().all(|&x| x == 0.0));
        if now.saturating_sub(from) < 5_000_000 {
            return;
        }
        #[allow(clippy::cast_precision_loss, reason = "a few seconds")]
        let sec = (now - from) as f64 / 1e6;
        let [a, b] = shared.lock().ports.take_holes();
        #[allow(clippy::cast_precision_loss, reason = "a few seconds of frames")]
        let lost = (dropped - r.dropped) as f64 / sec;
        eprintln!(
            "[audio-rate] {:.1} blocks/s (real time 187.5), silent {:.1}%, dropped {lost:.0} frames/s, underruns {}, device buf {buffer}, holes {a}+{b}",
            f64::from(r.blocks) / sec,
            100.0 * f64::from(r.silent) / f64::from(r.blocks),
            self.underruns - r.underruns,
        );
        *r = Rate {
            from: Some(now),
            dropped,
            underruns: self.underruns,
            ..Rate::default()
        };
    }
}
