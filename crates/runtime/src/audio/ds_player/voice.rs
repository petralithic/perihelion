//! One playing sample of the controller's player: PS-ADPCM decoded, resampled to 48 kHz (linear)
//! and faded.

use std::sync::Arc;

use super::{RATE, Token};

/// Bytes of a PS-ADPCM frame: predictor << 4 | shift, flags, then 28 samples of 4 bits.
pub const FRAME: usize = 16;
/// Samples in a frame.
pub const SAMPLES: usize = 28;
/// The flags of a frame.
pub const END: u8 = 1;
pub const REPEAT: u8 = 2;
const LOOP_START: u8 = 4;
/// A sample as a level.
const SCALE: f32 = 1.0 / 32768.0;
/// A key-off's fade: 30 ms (the synth's release is not modelled).
const RELEASE: f32 = 1.0 / (0.030 * RATE as f32);
/// A held line's fade, each way: 20 ms.
const GATE: f32 = 1.0 / (0.020 * RATE as f32);
/// A line the game stopped reading ends after this long.
const HELD_MAX: u32 = 30 * RATE;

/// Decodes the frames of a sample in playing order, following its loop.
#[derive(Clone, Debug, Default)]
pub struct Decoder {
    /// The next frame.
    pub frame: usize,
    /// The last loop start seen.
    pub loop_at: Option<usize>,
    /// The end frame has been decoded, and nothing repeats.
    pub ended: bool,
    h1: i32,
    h2: i32,
}

impl Decoder {
    /// The next frame's samples; `None` past the end.
    pub fn next(&mut self, data: &[u8]) -> Option<[i16; SAMPLES]> {
        const COEF: [(i32, i32); 5] = [(0, 0), (60, 0), (115, -52), (98, -55), (122, -60)];
        if self.ended {
            return None;
        }
        let f = data.as_chunks::<FRAME>().0.get(self.frame)?;
        let (shift, flags) = (f[0] & 15, f[1]);
        let (c1, c2) = COEF.get(usize::from(f[0] >> 4)).copied().unwrap_or((0, 0));
        if flags & LOOP_START != 0 {
            self.loop_at = Some(self.frame);
        }
        let mut out = [0i16; SAMPLES];
        for (i, o) in out.iter_mut().enumerate() {
            // The low nibble first, sign-extended.
            let nibble = f[2 + i / 2] >> (i % 2 * 4) & 15;
            let s = i32::from((nibble << 4).cast_signed() >> 4);
            let step = if shift <= 12 { (s << 12) >> shift } else { 0 };
            let x = (step + ((self.h1 * c1 + self.h2 * c2) >> 6)).clamp(-32768, 32767);
            (self.h2, self.h1) = (self.h1, x);
            *o = x as i16;
        }
        if flags & END == 0 {
            self.frame += 1;
        } else if let (true, Some(at)) = (flags & REPEAT != 0, self.loop_at) {
            self.frame = at;
        } else {
            self.ended = true;
        }
        Some(out)
    }
}

/// What a voice starts with.
#[derive(Clone, Copy, Debug, Default)]
pub struct Start {
    /// The sample's rate, Hz.
    pub rate: u32,
    /// Levels on the speaker and the actuators.
    pub speaker: f32,
    pub felt: f32,
    /// The game's sound instance.
    pub owner: u32,
    /// The script that starts it.
    pub script: Option<usize>,
    /// Output samples before it starts.
    pub delay: u32,
    /// The tone's bend range, semitones up and down.
    pub bend: (u8, u8),
}

/// How a dialogue line follows the game, which goes on streaming it with its data silenced.
#[derive(Clone, Copy, Debug)]
pub struct Line {
    pub token: Token,
    /// Frames of it the game has read, 0 before the first.
    pub read: usize,
    /// How far past those it may run: 2 s.
    margin: usize,
    /// Output samples spent holding.
    held: u32,
    /// 1 playing, 0 holding.
    gate: f32,
}

impl Line {
    #[must_use]
    pub const fn new(token: Token, rate: u32) -> Self {
        Self {
            token,
            read: 0,
            margin: rate as usize * 2 / SAMPLES,
            held: 0,
            gate: 1.0,
        }
    }
}

pub struct Voice {
    pub name: Arc<str>,
    data: Vec<u8>,
    dec: Decoder,
    frame: [i16; SAMPLES],
    /// The next sample of `frame`; `SAMPLES`: decode one.
    at: usize,
    /// The samples the output lies between, and where.
    s0: f32,
    s1: f32,
    phase: f64,
    /// Input samples per output sample, now and before the script's pitch bend.
    pub step: f64,
    base: f64,
    bend: (u8, u8),
    /// `s1` was the last sample.
    ended: bool,
    speaker: f32,
    pub felt_only: bool,
    felt: f32,
    env: f32,
    /// Per-sample decrement once released.
    fade: f32,
    delay: u32,
    pub owner: u32,
    /// The game's SCREAM sound it belongs to.
    pub handle: Option<u32>,
    /// The last check found that sound gone.
    pub missing: bool,
    pub script: Option<usize>,
    /// Output samples played.
    pub age: u32,
    pub line: Option<Line>,
}

impl Voice {
    /// A voice for `data` (whole frames); `None` for no data or a rate no sample has.
    #[must_use]
    pub fn new(data: Vec<u8>, start: Start, name: Arc<str>) -> Option<Self> {
        if data.len() < FRAME || !(1000..=192_000).contains(&start.rate) {
            return None;
        }
        let step = f64::from(start.rate) / f64::from(RATE);
        let mut v = Self {
            name,
            data,
            dec: Decoder::default(),
            frame: [0; SAMPLES],
            at: SAMPLES,
            s0: 0.0,
            s1: 0.0,
            phase: 0.0,
            step,
            base: step,
            bend: start.bend,
            ended: false,
            speaker: start.speaker,
            felt_only: start.speaker <= 0.0,
            felt: start.felt,
            env: 1.0,
            fade: 0.0,
            delay: start.delay,
            owner: start.owner,
            handle: None,
            missing: false,
            script: start.script,
            age: 0,
            line: None,
        };
        v.s0 = v.next_sample().unwrap_or(0.0);
        v.s1 = v.next_sample().unwrap_or_else(|| {
            v.ended = true;
            0.0
        });
        Some(v)
    }

    fn next_sample(&mut self) -> Option<f32> {
        if self.at >= SAMPLES {
            self.frame = self.dec.next(&self.data)?;
            self.at = 0;
        }
        let s = f32::from(self.frame[self.at]) * SCALE;
        self.at += 1;
        Some(s)
    }

    /// The script's pitch bend, -1 to 1 of the tone's own range.
    pub fn set_bend(&mut self, bend: f32) {
        let (up, down) = self.bend;
        let semitones = bend * f32::from(if bend >= 0.0 { up } else { down });
        self.step = self.base * 2f64.powf(f64::from(semitones) / 12.0);
    }

    /// Key off: a short fade. False when it had not started yet, so there is nothing to fade.
    #[must_use]
    pub fn release(&mut self) -> bool {
        if self.fade == 0.0 {
            self.fade = RELEASE;
        }
        self.delay == 0
    }

    #[must_use]
    pub const fn fading(&self) -> bool {
        self.fade > 0.0
    }

    #[must_use]
    pub const fn loops(&self) -> bool {
        self.dec.loop_at.is_some()
    }

    /// Frame playing, frames in all.
    #[must_use]
    pub const fn position(&self) -> (usize, usize) {
        (self.dec.frame, self.data.len() / FRAME)
    }

    /// Whether the line holds still now, so that its age does too.
    pub fn holding(&self) -> bool {
        self.line.is_some_and(|l| l.gate <= 0.0)
    }

    /// Adds the next samples to `speaker` and `felt` (equally long). `paused`: the game has
    /// paused its speech, and lines hold. False when the voice is over.
    pub fn render(&mut self, paused: bool, speaker: &mut [f32], felt: &mut [f32]) -> bool {
        let wait = (self.delay as usize).min(speaker.len());
        self.delay -= wait as u32;
        let (speaker, felt) = (&mut speaker[wait..], &mut felt[wait..]);
        if self.line.is_none() {
            return self.play(speaker, felt, 1.0);
        }
        // A line's level changes from sample to sample.
        speaker
            .as_chunks_mut::<1>()
            .0
            .iter_mut()
            .zip(felt.as_chunks_mut::<1>().0)
            .all(|(s, f)| match self.follow(paused) {
                Follow::At(gate) => self.play(s, f, gate),
                Follow::Hold => true,
                Follow::Over => false,
            })
    }

    /// One sample of a line's gate. Paused with the game, or past what it has read (it read some,
    /// then stopped), the line fades out and stays where it is.
    fn follow(&mut self, paused: bool) -> Follow {
        let (at, frames) = self.position();
        let Some(l) = &mut self.line else {
            return Follow::At(1.0);
        };
        let past = l.read != 0 && at > l.read + l.margin && at < frames;
        if paused || past {
            l.gate -= GATE;
            if l.gate <= 0.0 {
                l.gate = 0.0;
                l.held += 1;
                // Only a line the game stopped reading ends: a pause can last.
                return if l.held > HELD_MAX && !paused {
                    Follow::Over
                } else {
                    Follow::Hold
                };
            }
        } else if l.gate < 1.0 {
            l.gate = (l.gate + GATE).min(1.0);
            l.held = 0;
        }
        Follow::At(l.gate)
    }

    fn play(&mut self, speaker: &mut [f32], felt: &mut [f32], gate: f32) -> bool {
        let (step, fade) = (self.step, self.fade);
        let (to_speaker, to_felt) = (self.speaker, self.felt);
        let (mut s0, mut s1, mut phase, mut env) = (self.s0, self.s1, self.phase, self.env);
        for (sp, fe) in speaker.iter_mut().zip(felt) {
            #[allow(clippy::cast_possible_truncation, reason = "a fraction")]
            let x = (s0 + (s1 - s0) * phase as f32) * env * gate;
            *sp += x * to_speaker;
            *fe += x * to_felt;
            phase += step;
            while phase >= 1.0 {
                phase -= 1.0;
                s0 = s1;
                if self.at < SAMPLES {
                    s1 = f32::from(self.frame[self.at]) * SCALE;
                    self.at += 1;
                } else if self.ended {
                    return false;
                } else {
                    s1 = self.next_sample().unwrap_or_else(|| {
                        self.ended = true;
                        0.0
                    });
                }
            }
            if fade > 0.0 {
                env -= fade;
                if env <= 0.0 {
                    return false;
                }
            }
        }
        (self.s0, self.s1, self.phase, self.env) = (s0, s1, phase, env);
        true
    }
}

/// What a line does for one sample.
enum Follow {
    /// Plays at this level.
    At(f32),
    Hold,
    /// The game stopped reading it long ago.
    Over,
}
