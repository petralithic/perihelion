//! The DualSense speaker's own sound player.
//!
//! The game side decides what the controller plays (a sound instance by its name, a dialogue line
//! by its speaker) and hands the whole sound over: a SCREAM bank sound, which runs here from its
//! grain script on the player's own clock, or a line's PS-ADPCM data. This decodes, resamples and
//! mixes them (48 kHz mono) into the controller's speaker and actuator signals;
//! [`super::speaker`] pulls a block at a time. Nothing is taken from the game's own mix: copying
//! the synth voices whose samples had been marked let other sounds through.
//!
//! SCREAM banks ("klBS", 989snd's SFX block, version 3). In memory every offset below is already
//! an address:
//! - `[bank+0x1C]` sounds, 12 bytes: volume, volume group, pan s16, grain count, instance limit,
//!   flags s16, first grain;
//! - grains, 8 bytes: opcode (type in the top byte, 24-bit argument), then the delay in ticks
//!   (240 Hz) before the next grain;
//! - `[bank+0x34]` + argument of a tone grain, 24 bytes: priority, volume (s8; negative =
//!   register -v-1), center note (s8; negative = a 48 kHz note), center fine (1/128 semitone),
//!   pan s16, map low/high, bend down/up (semitones), ADSR1, ADSR2, flags, sample address, size.
//!
//! A tone plays at base * 2^((60 - |note| + fine/128 + bend) / 12) Hz, base 48000 for a negative
//! note, 44100 for a positive one. The sign of the fine part is measured: 14 shots in a capture
//! matched the TV's copy at 1.04 to 1.135x with it added. Samples are PS-ADPCM ([`voice`]).

mod script;
mod voice;

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError};

use super::{var, var_f32};
use script::{GRAINS, Grain, Pick, Script, State, TICK_HZ, kind};
use voice::{Decoder, END, FRAME, Line, REPEAT, SAMPLES, Start, Voice};

/// Output samples a second.
pub const RATE: u32 = super::RATE;
const VOICES: usize = 64;
const SCRIPTS: usize = 32;
/// The most of one sample that plays.
const MAX_DATA: usize = 4 << 20;
/// How deep a sound may start others: a bank can name a sound as its own child.
const MAX_DEPTH: u8 = 3;
/// The game's guest memory, where banks are.
const GUEST: std::ops::Range<u32> = 0x1_0000..0x4000_0000;

/// A dialogue line, as the game's reads name it. Never 0.
pub type Token = u32;

/// Guest memory as the player reads it.
pub trait Guest {
    /// Copies the bytes at `ea`, all inside the range [`in_guest`] allows.
    fn copy(&self, ea: u32, out: &mut [u8]);
}

fn in_guest(ea: u32, len: u32) -> bool {
    GUEST.contains(&ea) && len <= GUEST.end - ea
}

fn bytes<const N: usize>(mem: &dyn Guest, ea: u32) -> Option<[u8; N]> {
    let mut b = [0; N];
    in_guest(ea, N as u32).then(|| mem.copy(ea, &mut b))?;
    Some(b)
}

fn r32(mem: &dyn Guest, ea: u32) -> Option<u32> {
    bytes(mem, ea).map(u32::from_be_bytes)
}

/// `APH_DS_DEBUG=1`: voice starts and stops in the log (tests).
fn dbg() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| var("APH_DS_DEBUG").is_some_and(|v| v.starts_with('1')))
}

macro_rules! debug {
    ($($t:tt)*) => { if dbg() { eprintln!("[ds-dbg] {}", format_args!($($t)*)); } };
}

/// Each sound name once in the log, with what it played.
fn say_once(what: &str, name: &str, detail: impl std::fmt::Display) {
    static SEEN: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let name = if name.is_empty() { "?" } else { name };
    let fresh = {
        let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
        let seen = seen.get_or_insert_default();
        seen.len() < 512 && !seen.contains(name) && seen.insert(name.to_owned())
    };
    if fresh {
        eprintln!("[ds] {what} {name}{detail}");
    }
}

/// How loud sounds from the banks may be, and are made.
#[derive(Clone, Debug)]
pub struct Levels {
    /// The ceilings for a sample's loudest 40 ms (`APH_DS_VOICE_RMS`) and 400 ms
    /// (`APH_DS_VOICE_RMS400`); 0 or less: none.
    short: f32,
    long: f32,
    /// The names of quiet sounds brought up (`APH_DS_LIFT`), and by how much at the most
    /// (`APH_DS_LIFT_MAX`).
    lift: Vec<String>,
    lift_max: f32,
}

impl Default for Levels {
    fn default() -> Self {
        Self::new("ui_upgrade_,zoni,fire,firing,shot,throw,launch,zap,explo,blast,shockwave,_hit")
    }
}

impl Levels {
    fn new(lift: &str) -> Self {
        Self {
            short: 0.20,
            long: 0.10,
            lift: lift.split(',').map(str::to_owned).collect(),
            lift_max: 6.0,
        }
    }

    fn from_env() -> Self {
        let d = var("APH_DS_LIFT").map_or_else(Self::default, |l| Self::new(&l));
        Self {
            short: var_f32("APH_DS_VOICE_RMS").unwrap_or(d.short),
            long: var_f32("APH_DS_VOICE_RMS400").unwrap_or(d.long),
            lift_max: var_f32("APH_DS_LIFT_MAX").unwrap_or(d.lift_max),
            lift: d.lift,
        }
    }

    /// The gain that brings a sample down to its ceilings, never up. Banks mix samples cut at
    /// very different levels, and 40 ms alone let a long roar stand at the level of a short pop
    /// and sound far louder.
    fn ceiling(&self, l: Loudness) -> f32 {
        if self.short <= 0.0 {
            return 1.0;
        }
        let g = if l.short > self.short {
            self.short / l.short
        } else {
            1.0
        };
        if self.long > 0.0 && l.long * g > self.long {
            self.long / l.long
        } else {
            g
        }
    }
}

/// A sample's loudest 40 ms and 400 ms, RMS.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Loudness {
    short: f32,
    long: f32,
}

impl Loudness {
    /// From the first 4096 frames (2.4 s at 48 kHz), once through a loop.
    fn of(data: &[u8]) -> Self {
        const SHORT: usize = 64;
        const LONG: usize = 640;
        let data = &data[..data.len().min(4096 * FRAME)];
        let mut dec = Decoder::default();
        let mut recent = [0.0f64; LONG];
        let (mut now, mut best) = ([0.0f64; 2], [0.0f64; 2]);
        for f in 0..data.len() / FRAME {
            let Some(pcm) = dec.next(data) else { break };
            let energy = pcm.iter().fold(0.0, |e, &x| {
                let x = f64::from(x) / 32768.0;
                e + x * x
            });
            now[0] += energy - recent[(f + LONG - SHORT) % LONG];
            now[1] += energy - recent[f % LONG];
            recent[f % LONG] = energy;
            best = [best[0].max(now[0]), best[1].max(now[1])];
            if dec.frame <= f {
                break;
            }
        }
        #[allow(clippy::cast_possible_truncation, reason = "levels")]
        let rms = |e: f64, frames: usize| (e / (frames * SAMPLES) as f64).sqrt() as f32;
        Self {
            short: rms(best[0], SHORT),
            long: rms(best[1], LONG),
        }
    }
}

/// A sample in guest memory: whole frames up to and including the first end frame.
#[derive(Clone, Copy, Debug)]
struct Sample {
    ea: u32,
    frames: u32,
    /// The last frame's flags.
    flags: u8,
}

impl Sample {
    /// The sample a tone names, `size` bytes of it at the most (0: as long as it goes).
    fn find(mem: &dyn Guest, ea: u32, size: u32) -> Option<Self> {
        let max = if (1..MAX_DATA as u32).contains(&size) {
            size
        } else {
            MAX_DATA as u32
        };
        if !in_guest(ea, max) {
            return None;
        }
        let total = max / FRAME as u32;
        let mut s = Self {
            ea,
            frames: 0,
            flags: 0,
        };
        let mut chunk = [0u8; 256 * FRAME];
        while s.frames < total {
            let n = (total - s.frames).min(256) as usize;
            let c = &mut chunk[..n * FRAME];
            mem.copy(ea + s.frames * FRAME as u32, c);
            for f in c.as_chunks::<FRAME>().0 {
                s.frames += 1;
                s.flags = f[1];
                if f[1] & END != 0 {
                    return Some(s);
                }
            }
        }
        (s.frames > 0).then_some(s)
    }

    fn load(self, mem: &dyn Guest) -> Vec<u8> {
        let mut d = vec![0; self.frames as usize * FRAME];
        mem.copy(self.ea, &mut d);
        d
    }
}

/// The frames of `data` that play: whole ones up to and including the first end frame.
fn whole(data: &[u8]) -> &[u8] {
    let frames = data.as_chunks::<FRAME>().0;
    let n = frames
        .iter()
        .take(MAX_DATA / FRAME)
        .position(|f| f[1] & END != 0)
        .map_or(frames.len().min(MAX_DATA / FRAME), |i| i + 1);
    &data[..n * FRAME]
}

/// Loudness by sample, measured once: where it is, how long, and its first bytes, since a level
/// loads other banks to the same place.
#[derive(Clone, Copy, Default)]
struct Measured {
    key: (u32, u32, u32),
    loudness: Loudness,
}

/// A tone of a bank.
struct Tone([u8; 24]);

impl Tone {
    fn word(&self, at: usize) -> u32 {
        u32::from_be_bytes([self.0[at], self.0[at + 1], self.0[at + 2], self.0[at + 3]])
    }
    /// Its volume, from a register for a negative one.
    fn volume(&self, reg: Option<&[i32; 4]>) -> i32 {
        let v = i32::from(self.0[1].cast_signed());
        if v >= 0 {
            return v;
        }
        reg.and_then(|r| r.get(usize::try_from(-v - 1).ok()?))
            .copied()
            .filter(|&r| r > 0)
            .unwrap_or(127)
            .min(127)
    }
    fn rate(&self) -> u32 {
        let note = self.0[2].cast_signed();
        let semitones = 60.0 - f64::from(note.unsigned_abs()) + f64::from(self.0[3] & 0x7F) / 128.0;
        let base = if note < 0 { 48000.0 } else { 44100.0 };
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "at most 48000 * 2^6"
        )]
        {
            (2f64.powf(semitones / 12.0) * base + 0.5) as u32
        }
    }
    fn sample(&self, mem: &dyn Guest) -> Option<Sample> {
        Sample::find(mem, self.word(16), self.word(20))
    }
    /// Semitones up and down.
    const fn bend(&self) -> (u8, u8) {
        (self.0[9], self.0[8])
    }
}

/// A sound to start from a bank.
struct Request {
    bank: u32,
    sound: u32,
    volume: f32,
    speaker: f32,
    felt: f32,
    owner: u32,
    handle: Option<u32>,
    name: Arc<str>,
    depth: u8,
}

/// The streams the game has paused. It pauses every stream for a moment at each start, so only
/// one still paused after 150 ms counts: then the game has paused its sound (a pause menu), and
/// lines hold until it goes on.
#[derive(Default)]
struct Pause {
    /// Stream and when it was paused.
    streams: Vec<(u32, u64)>,
    /// Since when lines hold.
    since: Option<u64>,
}

impl Pause {
    const STREAMS: usize = 16;
    const DEBOUNCE: u64 = RATE as u64 * 3 / 20;

    fn set(&mut self, stream: u32, on: bool, now: u64) {
        let known = self.streams.iter().position(|s| s.0 == stream);
        match (on, known) {
            (true, None) if self.streams.len() < Self::STREAMS => self.streams.push((stream, now)),
            (false, Some(i)) => {
                self.streams.swap_remove(i);
            }
            _ => {}
        }
    }

    fn update(&mut self, now: u64) {
        let on = self.streams.iter().any(|s| now - s.1 >= Self::DEBOUNCE);
        if on != self.since.is_some() {
            self.since = on.then_some(now);
            debug!(
                "lines {} at {:.2} s",
                if on { "hold" } else { "go on" },
                secs(now)
            );
        }
    }

    fn clear(&mut self) {
        *self = Self::default();
    }
}

#[allow(clippy::cast_precision_loss, reason = "for the log")]
fn secs(samples: u64) -> f64 {
    samples as f64 / f64::from(RATE)
}

/// The player. The game's threads and the mixing thread share one behind a lock ([`lock`]).
pub struct Player {
    voices: [Option<Voice>; VOICES],
    scripts: [Option<Script>; SCRIPTS],
    levels: Levels,
    measured: Box<[Measured]>,
    rng: u32,
    /// Fractions of a tick.
    tick: f64,
    /// Samples since the last look at the game's handles, and in all.
    check: u32,
    clock: u64,
    /// SCREAM's globals in guest memory.
    globals: u32,
    /// The next group of each `PLAY_CYCLE`, by sound.
    cycles: Vec<(u32, u32)>,
    /// The last picks of each `RAND_PLAY_RECORD`.
    picks: Vec<(u32, [Option<u32>; 4])>,
    /// Grain types met that aren't played, each said once.
    unknown: [bool; 256],
    pause: Pause,
    lines: u32,
    told: u64,
}

impl Player {
    #[must_use]
    pub fn new(levels: Levels) -> Self {
        Self {
            voices: [const { None }; VOICES],
            scripts: [const { None }; SCRIPTS],
            levels,
            measured: vec![Measured::default(); 1024].into_boxed_slice(),
            rng: 0x9E37_79B9,
            tick: 0.0,
            check: 0,
            clock: 0,
            globals: 0,
            cycles: Vec::new(),
            picks: Vec::new(),
            unknown: [false; 256],
            pause: Pause::default(),
            lines: 0,
            told: 0,
        }
    }

    const fn random(&mut self) -> u32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        self.rng
    }

    fn loudness(&mut self, mem: &dyn Guest, s: Sample, data: Option<&[u8]>) -> Loudness {
        let head = bytes::<4>(mem, s.ea + 2).map_or(0, u32::from_ne_bytes);
        let key = (s.ea, s.frames, head);
        let slot = ((s.ea >> 4) ^ s.frames) as usize % self.measured.len();
        if self.measured[slot].key != key {
            let loudness = data.map_or_else(|| Loudness::of(&s.load(mem)), Loudness::of);
            self.measured[slot] = Measured { key, loudness };
        }
        self.measured[slot].loudness
    }

    // ---- voices ----

    /// Puts `v` in a free slot. With none free an effect makes room: one already fading, else the
    /// oldest. A line's voice is never taken; a sound finds no room when all are lines.
    fn add(&mut self, v: Voice) -> Option<&mut Voice> {
        let i = self.voices.iter().position(Option::is_none).or_else(|| {
            let rank = |v: &Voice| (v.fading(), v.age);
            (0..VOICES)
                .rev()
                .filter(|&i| self.voices[i].as_ref().is_some_and(|v| v.line.is_none()))
                .max_by_key(|&i| self.voices[i].as_ref().map(rank))
        })?;
        Some(self.voices[i].insert(v))
    }

    /// Keys off the voices `which` picks.
    fn release(&mut self, which: impl Fn(&Voice) -> bool) {
        for slot in &mut self.voices {
            if let Some(v) = slot.as_mut().filter(|v| which(v))
                && !v.release()
            {
                *slot = None;
            }
        }
    }

    fn script_plays(&self, s: usize) -> bool {
        self.voices.iter().flatten().any(|v| v.script == Some(s))
    }

    /// Ends script `s`. Its voices play on, no longer tied to the slot, which another sound may
    /// take at once; with `kill` they fade now too.
    fn end(&mut self, s: usize, kill: bool) {
        if kill {
            self.release(|v| v.script == Some(s));
        }
        for v in self.voices.iter_mut().flatten() {
            if v.script == Some(s) {
                v.script = None;
            }
        }
        self.scripts[s] = None;
    }

    // ---- scripts ----

    fn tone(&mut self, mem: &dyn Guest, s: usize, arg: u32) {
        let Some(sc) = &self.scripts[s] else { return };
        let Some(tone) = bytes(mem, sc.tones.wrapping_add(arg)).map(Tone) else {
            return;
        };
        let Some(sample) = tone.sample(mem) else {
            return;
        };
        // 0.707: a centred voice's share of the TV's L/R, so a stereo pair (two tones panned
        // +-15 degrees) sums like the TV's channels do.
        let volume = sc.volume * sc.lift * tone.volume(Some(&sc.reg)) as f32 / 127.0 * 0.707;
        let (name, bend, handle) = (sc.name.clone(), sc.bend, sc.handle);
        let mut start = Start {
            rate: tone.rate(),
            speaker: volume * sc.speaker,
            felt: volume * sc.felt,
            owner: sc.owner,
            script: Some(s),
            delay: 0,
            bend: tone.bend(),
        };
        let data = sample.load(mem);
        let loudness = self.loudness(mem, sample, Some(&data));
        let g = self.levels.ceiling(loudness);
        start.speaker *= g;
        start.felt *= g;
        let v = Voice::new(data, start, name.clone()).and_then(|v| self.add(v));
        debug!(
            "{name} tone +{arg:X}: {:08X} {} Hz vol {volume:.2} x{g:.2} ({} frames){}",
            sample.ea,
            start.rate,
            sample.frames,
            if v.is_none() { " NOT STARTED" } else { "" }
        );
        if let Some(v) = v {
            v.handle = handle;
            if bend != 0.0 {
                v.set_bend(bend);
            }
        }
    }

    /// `START_CHILD`: 32 bytes at the tone table + argument: volume s32, pan s32, register
    /// settings, sound s32, name.
    fn child(&mut self, mem: &dyn Guest, s: usize, arg: u32) {
        let Some(sc) = &self.scripts[s] else { return };
        let Some(rec) =
            bytes::<32>(mem, sc.tones.wrapping_add(arg)).filter(|_| sc.depth < MAX_DEPTH)
        else {
            return;
        };
        let word = |at: usize| i32::from_be_bytes([rec[at], rec[at + 1], rec[at + 2], rec[at + 3]]);
        let Ok(sound) = u32::try_from(word(12)) else {
            return;
        };
        let volume = match word(0) {
            v @ 1..=127 => v as f32 / 127.0,
            _ => 1.0,
        };
        let r = Request {
            bank: sc.bank,
            sound,
            volume: sc.volume * volume,
            speaker: sc.speaker,
            felt: sc.felt,
            owner: sc.owner,
            handle: sc.handle,
            name: sc.name.clone(),
            depth: sc.depth + 1,
        };
        self.start(mem, r);
    }

    /// A pitch bend moves the script's playing voices too: a charging whine rises by `ADD_BEND`
    /// in a loop.
    fn bend(&mut self, s: usize, bend: f32) {
        let Some(sc) = &mut self.scripts[s] else {
            return;
        };
        sc.bend = bend.clamp(-1.0, 1.0);
        let bend = sc.bend;
        for v in self.voices.iter_mut().flatten() {
            if v.script == Some(s) {
                v.set_bend(bend);
            }
        }
    }

    /// The group of `PLAY_CYCLE` that plays now: the next one each time the sound does.
    fn cycle(&mut self, key: u32, groups: u32) -> u32 {
        let i = self
            .cycles
            .iter()
            .position(|c| c.0 == key)
            .unwrap_or_else(|| {
                if self.cycles.len() < 64 {
                    self.cycles.push((key, 0));
                    self.cycles.len() - 1
                } else {
                    let i = self.random() as usize % 64;
                    self.cycles[i] = (key, 0);
                    i
                }
            });
        let n = self.cycles[i].1;
        self.cycles[i].1 = n.wrapping_add(1);
        n % groups
    }

    /// A random group, not one of the last `depth` picks.
    fn pick(&mut self, key: u32, groups: u32, depth: usize) -> u32 {
        let i = self
            .picks
            .iter()
            .position(|p| p.0 == key)
            .unwrap_or_else(|| {
                if self.picks.len() < 64 {
                    self.picks.push((key, [None; 4]));
                    self.picks.len() - 1
                } else {
                    let i = self.random() as usize % 64;
                    self.picks[i] = (key, [None; 4]);
                    i
                }
            });
        let last = self.picks[i].1;
        let mut k = 0;
        for _ in 0..16 {
            k = self.random() % groups;
            if !last[..depth].contains(&Some(k)) {
                break;
            }
        }
        let last = &mut self.picks[i].1;
        last.rotate_right(1);
        last[0] = Some(k);
        k
    }

    /// Runs script `s`'s grain at its `pc`. The extra ticks before the next one, or `None` when
    /// the script ends here.
    fn grain(&mut self, mem: &dyn Guest, s: usize) -> Option<u32> {
        let sc = self.scripts[s].as_mut()?;
        let grain = sc.grains[sc.pc];
        let arg = grain.arg();
        let [_, a, b, c] = grain.op.to_be_bytes();
        let choose = |sc: &mut Script, group: u32, groups: u8, each: u8| {
            let each = usize::from(each);
            sc.pc += group as usize * each;
            sc.pick = Some(Pick {
                left: each,
                skip: (usize::from(groups) - 1 - group as usize) * each,
            });
        };
        match grain.kind() {
            kind::TONE => self.tone(mem, s, arg),
            kind::START_CHILD => self.child(mem, s, arg),
            kind::NULL | kind::LOOP_CONTINUE | kind::MARKER => {}
            kind::LOOP_START => sc.loop_pc = Some(sc.pc),
            kind::LOOP_END => {
                if let (false, Some(at)) = (sc.stopping, sc.loop_pc) {
                    sc.pc = at;
                }
            }
            kind::STOP => return None,
            // One of `a` groups of `b` grains.
            t @ (kind::RAND_PLAY | kind::PLAY_CYCLE) if a > 0 && b > 0 => {
                let group = if t == kind::RAND_PLAY {
                    self.random() % u32::from(a)
                } else {
                    let key = sc.grains[0].op ^ sc.bank.wrapping_mul(0x9E37_79B1) ^ sc.pc as u32;
                    self.cycle(key, u32::from(a))
                };
                choose(self.scripts[s].as_mut()?, group, a, b);
            }
            kind::RAND_PLAY | kind::PLAY_CYCLE => {}
            kind::RAND_PLAY_RECORD => {
                let at = sc.tones.wrapping_add(arg);
                let key = at ^ sc.bank.wrapping_mul(0x9E37_79B1);
                let Some([groups @ 1..=255, each @ 1..=255, _, depth]) = bytes(mem, at) else {
                    return Some(0);
                };
                let depth = depth.min(3).min(groups - 1);
                let group = self.pick(key, u32::from(groups), usize::from(depth));
                choose(self.scripts[s].as_mut()?, group, groups, each);
            }
            kind::RAND_DELAY if arg > 0 => return Some(self.random() % (arg + 1)),
            kind::RAND_DELAY => {}
            // For the tones that follow.
            kind::RAND_BEND => {
                let r = (self.random() & 0xFF_FFFF) as f32 / 8_388_608.0 - 1.0;
                self.scripts[s].as_mut()?.bend = r * f32::from(a) / 127.0;
            }
            kind::BEND => self.bend(s, f32::from(a.cast_signed()) / 127.0),
            kind::ADD_BEND => {
                let bend = sc.bend + f32::from(a.cast_signed()) / 127.0;
                self.bend(s, bend);
            }
            kind::SET_REGISTER => {
                if let Some(r) = sc.register(a) {
                    *r = i32::from(b.cast_signed());
                }
            }
            kind::SET_REGISTER_RAND if a < 4 => {
                let v = if b <= c {
                    u32::from(b) + self.random() % u32::from(c - b).wrapping_add(1)
                } else {
                    u32::from(b)
                };
                *self.scripts[s].as_mut()?.register(a)? = v.cast_signed();
            }
            kind::SET_REGISTER_RAND => {}
            t @ (kind::INC_REGISTER | kind::DEC_REGISTER) => {
                if let Some(r) = sc.register(a) {
                    *r = r.wrapping_add(if t == kind::INC_REGISTER { 1 } else { -1 });
                }
            }
            kind::WAIT_VOICES => sc.state = State::Waiting,
            kind::KEY_OFF | kind::KILL => self.release(|v| v.script == Some(s)),
            kind::ON_STOP => {
                if !sc.stopping {
                    sc.state = State::Parked;
                }
            }
            t => {
                if !std::mem::replace(&mut self.unknown[usize::from(t)], true) {
                    eprintln!("[ds] grain type 0x{t:02X} not played (first seen)");
                }
            }
        }
        Some(0)
    }

    /// 1/240 s of script `s`.
    fn script_tick(&mut self, mem: &dyn Guest, s: usize) {
        let plays = self.script_plays(s);
        let Some(sc) = self.scripts[s].as_mut() else {
            return;
        };
        sc.ticks += 1;
        // Loops run as long as the game lets the sound play: a minute is a missed stop, 20 s for
        // a sound the game gave no handle for (only its stop hook can end that one, and some
        // stops take paths no hook sees).
        let most = if sc.handle.is_some() { 60 } else { 20 };
        if sc.ticks > most * TICK_HZ {
            self.end(s, true);
            return;
        }
        match sc.state {
            State::Parked if plays => return,
            State::Parked => {
                self.scripts[s] = None;
                return;
            }
            State::Waiting if plays => return,
            State::Counting(n @ 2..) => {
                sc.state = State::Counting(n - 1);
                return;
            }
            State::Waiting | State::Counting(_) => sc.state = State::Counting(0),
        }
        for _ in 0..64 {
            let Some(sc) = self.scripts[s].as_ref() else {
                return;
            };
            if sc.pc >= sc.len {
                self.end(s, false);
                return;
            }
            let grain = sc.grains[sc.pc];
            let Some(extra) = self.grain(mem, s) else {
                self.end(s, false);
                return;
            };
            let Some(sc) = self.scripts[s].as_mut() else {
                return;
            };
            if sc.state == State::Parked {
                return;
            }
            // The grain that picked is not one of its group.
            let picks = matches!(
                grain.kind(),
                kind::RAND_PLAY | kind::PLAY_CYCLE | kind::RAND_PLAY_RECORD
            );
            if let Some(p) = sc.pick.as_mut().filter(|_| !picks) {
                p.left -= 1;
                if p.left == 0 {
                    sc.pc += p.skip;
                    sc.pick = None;
                }
            }
            sc.pc += 1;
            if sc.state == State::Waiting {
                return;
            }
            let wait = grain.delay.min(100_000) + extra;
            if wait > 0 {
                sc.state = State::Counting(wait);
                return;
            }
        }
        // A loop with no delay: one pass a tick.
        if let Some(sc) = self.scripts[s].as_mut() {
            sc.state = State::Counting(1);
        }
    }

    /// A quiet sound brought up, as one sound: the gain that takes its loudest tone, after the
    /// ceiling, up to the ceiling itself. Only for the names in `APH_DS_LIFT`: what the player
    /// does, not the hums and tails that are meant to sit low. A tone at a time would raise a
    /// shot's quiet layers as far as its main one. Never a looping sound, which is meant to sit
    /// under everything.
    fn lift(&mut self, mem: &dyn Guest, sc: &Script) -> f32 {
        let l = &self.levels;
        let named = !l
            .lift
            .iter()
            .all(|w| w.is_empty() || !sc.name.contains(w.as_str()));
        if !named || l.short <= 0.0 || sc.grains().iter().any(|g| g.kind() == kind::LOOP_START) {
            return 1.0;
        }
        let mut best = Loudness::default();
        for g in sc.grains().iter().filter(|g| g.kind() == kind::TONE) {
            let Some(tone) = bytes(mem, sc.tones.wrapping_add(g.arg())).map(Tone) else {
                continue;
            };
            let Some(sample) = tone.sample(mem) else {
                continue;
            };
            if sample.flags & REPEAT != 0 {
                return 1.0;
            }
            let loud = self.loudness(mem, sample, None);
            let k = self.levels.ceiling(loud) * tone.volume(None) as f32 / 127.0;
            best.short = best.short.max(loud.short * k);
            best.long = best.long.max(loud.long * k);
        }
        let l = &self.levels;
        if best.short <= 0.0 {
            return 1.0;
        }
        let mut g = l.short / best.short;
        if l.long > 0.0 && best.long > 0.0 {
            g = g.min(l.long / best.long);
        }
        g.min(l.lift_max).max(1.0)
    }

    /// Starts a bank sound; its first grains run now, with the game's. False when the bank can't
    /// be read or every script is taken.
    fn start(&mut self, mem: &dyn Guest, r: Request) -> bool {
        self.try_start(mem, r).is_some()
    }

    fn try_start(&mut self, mem: &dyn Guest, r: Request) -> Option<()> {
        let head: [u8; 0x40] = bytes(mem, r.bank)?;
        let word =
            |at: usize| u32::from_be_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
        if &head[..4] != b"klBS" || r.sound >= word(0x14) & 0x7FFF {
            return None;
        }
        let rec: [u8; 12] = bytes(mem, word(0x1C).checked_add(r.sound * 12)?)?;
        let (volume, count) = (rec[0], usize::from(rec[4]));
        let first = u32::from_be_bytes([rec[8], rec[9], rec[10], rec[11]]);
        if count == 0 || !in_guest(first, count as u32 * 8) {
            return None;
        }
        let slot = self.scripts.iter().position(Option::is_none)?;
        let len = count.min(GRAINS);
        let mut grains = [Grain::default(); GRAINS];
        for (g, at) in grains[..len].iter_mut().zip((first..).step_by(8)) {
            *g = Grain {
                op: r32(mem, at)?,
                delay: r32(mem, at + 4)?,
            };
        }
        let mut sc = Script {
            name: r.name,
            bank: r.bank,
            tones: word(0x34),
            grains,
            len,
            pc: 0,
            state: State::Counting(0),
            pick: None,
            loop_pc: None,
            stopping: false,
            ticks: 0,
            bend: 0.0,
            reg: [0; 4],
            volume: r.volume * f32::from(volume.min(127)) / 127.0,
            speaker: r.speaker,
            felt: r.felt,
            lift: 1.0,
            owner: r.owner,
            handle: r.handle,
            missing: false,
            depth: r.depth,
        };
        sc.lift = self.lift(mem, &sc);
        self.scripts[slot] = Some(sc);
        self.script_tick(mem, slot);
        Some(())
    }

    // ---- what the game says ----

    /// A game sound instance starting again (the game reuses them) ends what it played before:
    /// that sound is over in the game even when no stop reached us. Not the sounds of this same
    /// start: one start can begin several.
    fn restart(&mut self, owner: u32) {
        if owner == 0 {
            return;
        }
        for s in 0..SCRIPTS {
            if self.scripts[s]
                .as_ref()
                .is_some_and(|s| s.owner == owner && s.ticks > TICK_HZ / 10)
            {
                self.end(s, true);
            }
        }
        self.release(|v| v.owner == owner && v.script.is_none() && v.age > RATE / 10);
    }

    fn scream(&mut self, mem: &dyn Guest, r: Request) -> bool {
        self.restart(r.owner);
        self.start(mem, r)
    }

    fn sample(&mut self, v: Voice) -> bool {
        self.restart(v.owner);
        self.add(v).is_some()
    }

    fn line(&mut self, mut v: Voice, rate: u32) -> Option<Token> {
        // The game is starting speech: nothing of its is held.
        self.pause.clear();
        self.lines = self.lines.wrapping_add(1);
        let token = 0x8000_0000 | self.lines;
        v.line = Some(Line::new(token, rate));
        self.add(v).map(|_| token)
    }

    fn line_read(&mut self, token: Token, bytes: u32) {
        let frames = bytes as usize / FRAME;
        let mut moved = false;
        for v in self.voices.iter_mut().flatten() {
            let (at, of) = v.position();
            if let Some(l) = v
                .line
                .as_mut()
                .filter(|l| l.token == token && frames > l.read)
            {
                l.read = frames;
                moved = true;
                debug!(
                    "{} read {frames} of {of} frames, playing frame {at}",
                    v.name
                );
            }
        }
        // A line the game goes on reading, 2 s into a pause, is not paused: that pause was some
        // other stream's.
        if moved
            && self
                .pause
                .since
                .is_some_and(|t| self.clock - t > 2 * u64::from(RATE))
        {
            self.pause.clear();
            eprintln!("[ds-pause] the game is still reading a paused line: playing on");
        }
    }

    fn stop_lines(&mut self, all: bool) {
        // Weapons' lines are not speech.
        const KEEP: [&str; 3] = ["_zurk_", "_zoni_", "mus_ryno_"];
        self.release(|v| v.line.is_some() && (all || !KEEP.iter().any(|k| v.name.contains(k))));
        if all {
            self.pause.clear();
        }
    }

    fn stop(&mut self, owner: u32) {
        if owner == 0 {
            return;
        }
        for s in 0..SCRIPTS {
            let Some(sc) = self.scripts[s]
                .as_ref()
                .filter(|s| s.owner == owner && !s.stopping)
            else {
                continue;
            };
            let part = sc.release_part();
            debug!(
                "stop {} (instance {owner:08X}), release part {part:?}",
                sc.name
            );
            // Voices playing now fade; a release part plays on.
            self.release(|v| v.script == Some(s));
            if let (Some(at), Some(sc)) = (part, self.scripts[s].as_mut()) {
                sc.stopping = true;
                sc.pick = None;
                sc.pc = at;
                sc.state = State::Counting(0);
            } else {
                self.end(s, true);
            }
        }
        self.release(|v| v.owner == owner && v.script.is_none());
    }

    fn bind(&mut self, owner: u32, handle: u32, globals: u32) {
        if owner == 0 || handle == 0 {
            return;
        }
        self.globals = globals;
        for s in self.scripts.iter_mut().flatten() {
            if s.owner == owner {
                s.handle.get_or_insert(handle);
            }
        }
        for v in self.voices.iter_mut().flatten() {
            if v.owner == owner {
                v.handle.get_or_insert(handle);
            }
        }
    }

    /// SCREAM's own handle check, without its lock: a handle is type << 24 | slot << 16 | serial,
    /// and the slot's handler holds it while the sound lives. Type 5 has its own table of
    /// 0x1DC-byte handlers, the others a {.., count +8, stride +0xC, first +0x10} per type.
    /// Anything unreadable counts as alive.
    fn alive(&self, mem: &dyn Guest, handle: u32) -> bool {
        let g = self.globals;
        let (kind, slot) = (handle >> 24 & 0x1F, handle >> 16 & 0xFF);
        if g == 0 || !in_guest(g.wrapping_sub(0x8000), 0x8000) {
            return true;
        }
        let at = if kind == 5 {
            r32(mem, g - 0x7FE4).map(|t| t.wrapping_add(slot * 0x1DC))
        } else {
            let Some(table) = r32(mem, g - 0x7FFC).and_then(|t| r32(mem, t.wrapping_add(kind * 4)))
            else {
                return true;
            };
            if table == 0 {
                return false;
            }
            let Some(t) = bytes::<0x14>(mem, table) else {
                return true;
            };
            let word = |at: usize| u32::from_be_bytes([t[at], t[at + 1], t[at + 2], t[at + 3]]);
            if word(8).cast_signed() <= slot.cast_signed() {
                return false;
            }
            Some(slot.wrapping_mul(word(0xC)).wrapping_add(word(0x10)))
        };
        match at {
            Some(0) => false,
            Some(at) => r32(mem, at).is_none_or(|h| h == handle),
            None => true,
        }
    }

    /// Every 20 ms: ends the sounds whose game copy is gone (twice in a row, since the read is
    /// not under SCREAM's lock). The game stops some sounds by paths no hook sees.
    fn check_handles(&mut self, mem: &dyn Guest) {
        for s in 0..SCRIPTS {
            let Some(handle) = self.scripts[s].as_ref().and_then(|s| s.handle) else {
                continue;
            };
            let gone = !self.alive(mem, handle);
            let Some(sc) = self.scripts[s].as_mut() else {
                continue;
            };
            if std::mem::replace(&mut sc.missing, gone) && gone {
                debug!("game's sound gone: {} (handle {handle:08X})", sc.name);
                self.end(s, true);
            }
        }
        for i in 0..VOICES {
            let Some(v) = self.voices[i].as_ref().filter(|v| !v.fading()) else {
                continue;
            };
            let gone = v.handle.is_some_and(|h| !self.alive(mem, h));
            let Some(v) = self.voices[i].as_mut() else {
                continue;
            };
            // A looping voice its script let go of, with no game handle to check, ends after 8 s
            // (nothing routed to the controller loops longer on its own); any voice after two
            // minutes (a missed stop).
            let stray = v.handle.is_none() && v.script.is_none() && v.loops();
            let lost = (stray && v.age > 8 * RATE) || v.age > 120 * RATE;
            let was = std::mem::replace(&mut v.missing, gone);
            if lost || (was && gone) {
                debug!(
                    "{} voice ended at {:.1} s ({})",
                    v.name,
                    secs(u64::from(v.age)),
                    if lost {
                        "a missed stop"
                    } else {
                        "the game's sound is gone"
                    }
                );
                if !v.release() {
                    self.voices[i] = None;
                }
            }
        }
    }

    fn stop_all(&mut self) {
        for s in 0..SCRIPTS {
            self.end(s, true);
        }
        self.release(|_| true);
    }

    /// The next samples (48 kHz mono) for the speaker and the actuators, equally many of each.
    pub fn render(&mut self, mem: &dyn Guest, speaker: &mut [f32], felt: &mut [f32]) {
        speaker.fill(0.0);
        felt.fill(0.0);
        let n = speaker.len().min(felt.len());
        self.check += n as u32;
        if self.check >= RATE / 50 {
            self.check = 0;
            self.check_handles(mem);
        }
        self.pause.update(self.clock);
        let paused = self.pause.since.is_some();
        let mut from = 0;
        for at in 0..n {
            self.tick += f64::from(TICK_HZ) / f64::from(RATE);
            if self.tick >= 1.0 {
                self.tick -= 1.0;
                // The voices up to here, then the scripts change them.
                self.voices_render(paused, &mut speaker[from..at], &mut felt[from..at]);
                from = at;
                for s in 0..SCRIPTS {
                    self.script_tick(mem, s);
                }
            }
        }
        self.voices_render(paused, &mut speaker[from..n], &mut felt[from..n]);
        for v in self.voices.iter_mut().flatten() {
            if !v.holding() {
                v.age += n as u32;
            }
        }
        self.clock += n as u64;
        if dbg() && self.clock - self.told >= 10 * u64::from(RATE) {
            self.told = self.clock;
            self.say_playing();
        }
    }

    fn voices_render(&mut self, paused: bool, speaker: &mut [f32], felt: &mut [f32]) {
        for slot in &mut self.voices {
            if slot
                .as_mut()
                .is_some_and(|v| !v.render(paused, speaker, felt))
            {
                *slot = None;
            }
        }
    }

    /// What still plays: a stuck voice shows up here.
    fn say_playing(&self) {
        let voices = self.voices.iter().flatten().map(|v| {
            format!(
                " {}({:.1}s{}{})",
                v.name,
                secs(u64::from(v.age)),
                if v.loops() { " loop" } else { "" },
                if v.felt_only { " felt" } else { "" }
            )
        });
        let scripts = self
            .scripts
            .iter()
            .flatten()
            .map(|s| format!(" [script {} pc {}/{} {:?}]", s.name, s.pc, s.len, s.state));
        debug!("playing:{}", voices.chain(scripts).collect::<String>());
    }
}

// ---- the one player ----

static ON: AtomicBool = AtomicBool::new(false);

/// Sounds are taken only while the player is on: a controller's audio device is open, or
/// `APH_DS_RAW` captures for a test.
pub fn enable(on: bool) {
    let mut p = lock();
    ON.store(on, Ordering::Release);
    if !on {
        // Nothing renders any more: what is left would play when the controller is next opened.
        p.stop_all();
        // With no fade: nothing would play it.
        p.voices.fill_with(|| None);
        p.pause.clear();
    }
}

/// The player, if it is on: under its lock, so that it takes nothing after it was closed.
fn open_player() -> Option<MutexGuard<'static, Player>> {
    let p = lock();
    enabled().then_some(p)
}

#[must_use]
pub fn enabled() -> bool {
    ON.load(Ordering::Acquire)
}

/// The player the game's threads and the mixing thread share.
pub fn lock() -> MutexGuard<'static, Player> {
    static PLAYER: LazyLock<Mutex<Player>> =
        LazyLock::new(|| Mutex::new(Player::new(Levels::from_env())));
    PLAYER.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The live guest memory.
pub struct Live;

impl Guest for Live {
    fn copy(&self, ea: u32, out: &mut [u8]) {
        super::live::read(ea, out);
    }
}

/// Mono PS-ADPCM at `rate` Hz: a streamed sound on the speaker, `delay_ms` from now.
pub fn adpcm(data: &[u8], rate: u32, speaker: f32, owner: u32, delay_ms: u32, name: &str) -> bool {
    if !enabled() || data.len() < FRAME {
        return false;
    }
    let ok = sampled(data, rate, speaker, owner, delay_ms, name)
        .is_some_and(|v| open_player().is_some_and(|mut p| p.sample(v)));
    say_sample(data, rate, ok, name);
    ok
}

/// A dialogue line the controller plays instead of the TV. The game keeps streaming it, so
/// [`line_read`] says how far it has got, and the copy never runs more than 2 s past that: if the
/// game pauses the line or drops it by a path no hook sees, the copy holds, and ends after 30 s.
/// `None` when it isn't played: the TV must.
#[must_use]
pub fn line(data: &[u8], rate: u32, speaker: f32, delay_ms: u32, name: &str) -> Option<Token> {
    if !enabled() || data.len() < FRAME {
        return None;
    }
    let token =
        sampled(data, rate, speaker, 0, delay_ms, name).and_then(|v| open_player()?.line(v, rate));
    say_sample(data, rate, token.is_some(), name);
    token
}

/// A voice of `data`, copied before the player's lock is taken.
fn sampled(
    data: &[u8],
    rate: u32,
    speaker: f32,
    owner: u32,
    delay_ms: u32,
    name: &str,
) -> Option<Voice> {
    let delay = u64::from(delay_ms) * u64::from(RATE) / 1000;
    let start = Start {
        rate,
        speaker,
        owner,
        delay: u32::try_from(delay).unwrap_or(u32::MAX),
        ..Start::default()
    };
    Voice::new(whole(data).to_vec(), start, name.into())
}

fn say_sample(data: &[u8], rate: u32, ok: bool, name: &str) {
    let failed = if ok {
        ""
    } else {
        " -- NOT played: player full"
    };
    let detail = format_args!(" ({} bytes at {rate} Hz){failed}", data.len()).to_string();
    say_once("plays line", name, detail);
}

/// The game has read `bytes` of line `token`.
pub fn line_read(token: Token, bytes: u32) {
    if token != 0 {
        lock().line_read(token, bytes);
    }
}

pub mod ffi {
    //! What a game's own code calls (Aphelion: `crates/engine/src/acit`).
    use super::{Live, Request, enabled, lock, say_once};
    use std::ffi::{CStr, c_char, c_int};

    /// `int ds_player_enabled(void)`.
    #[unsafe(no_mangle)]
    pub extern "C" fn ds_player_enabled() -> c_int {
        c_int::from(enabled())
    }

    /// `void ds_player_scream(uint32_t bank_ea, uint32_t sound, float spk, float felt,
    /// uint32_t owner, const char* name)`: a bank sound, run from its grain script. `owner` is
    /// the game's sound instance; `spk` and `felt` its levels on the speaker and the actuators.
    ///
    /// # Safety
    /// `name` is null or NUL-terminated.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ds_player_scream(
        bank: u32,
        sound: u32,
        speaker: f32,
        felt: f32,
        owner: u32,
        name: *const c_char,
    ) {
        if !enabled() || (speaker <= 0.0 && felt <= 0.0) {
            return;
        }
        let name = if name.is_null() {
            "".into()
        } else {
            // SAFETY: the caller's contract.
            unsafe { CStr::from_ptr(name) }.to_string_lossy()
        };
        let ok = lock().scream(
            &Live,
            Request {
                bank,
                sound,
                volume: 1.0,
                speaker,
                felt,
                owner,
                handle: None,
                name: (&*name).into(),
                depth: 0,
            },
        );
        let detail = format!(
            " (bank {bank:08X} sound {sound}){}{}",
            if speaker > 0.0 {
                ""
            } else {
                " -- actuators only"
            },
            if ok {
                ""
            } else {
                " -- NOT played: bank unreadable or player full"
            }
        );
        say_once("plays", &name, detail);
    }

    /// `void ds_player_stop(uint32_t owner)`: the game stopped that sound: fade it out.
    #[unsafe(no_mangle)]
    pub extern "C" fn ds_player_stop(owner: u32) {
        lock().stop(owner);
    }

    /// `void ds_player_stop_lines(int all)`: the game ended speech; `all` 0: not the weapons'.
    #[unsafe(no_mangle)]
    pub extern "C" fn ds_player_stop_lines(all: c_int) {
        lock().stop_lines(all != 0);
    }

    /// `void ds_player_stream_pause(uint32_t stream, int on)`: SCREAM's stream pause callback.
    #[unsafe(no_mangle)]
    pub extern "C" fn ds_player_stream_pause(stream: u32, on: c_int) {
        let mut p = lock();
        let now = p.clock;
        p.pause.set(stream, on != 0, now);
    }

    /// `void ds_player_bind(uint32_t owner, uint32_t handle, uint32_t snd_globals)`: `owner`'s
    /// sound is the game's SCREAM sound `handle` (known once the game's start returned). When
    /// that one is gone, stopped by a path no hook sees or over, the controller's copy ends.
    #[unsafe(no_mangle)]
    pub extern "C" fn ds_player_bind(owner: u32, handle: u32, globals: u32) {
        lock().bind(owner, handle, globals);
    }

    /// `void ds_player_stop_all(void)`.
    #[unsafe(no_mangle)]
    pub extern "C" fn ds_player_stop_all() {
        lock().stop_all();
    }
}

#[cfg(test)]
mod tests;
