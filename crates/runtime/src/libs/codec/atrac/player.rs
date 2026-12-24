//! An all-data-on-memory ATRAC3plus track: the RIFF header, and the play position with its
//! loop over a frame decoder. No guest memory here, so a parity harness can drive it.
//!
//! Sample positions: the decoder's output is a linear stream of 2048-sample frames. The file's
//! first audible sample sits at `fact[1] + 0x170` (0x170 is ATRAC3plus's own decoder delay)
//! and `fact[0]` audible samples follow. `smpl` loop points count from `fact[2]` (`fact[1]`
//! when the chunk has no third word). Checked on The Simpsons Arcade Game's three tracks:
//! first + fact[0] lands exactly on the last frame boundary of the data chunk, and each loop
//! spans the whole track.

/// Samples per channel in one frame.
pub const SAMPLES: usize = 2048;
const DELAY: i32 = 0x170;

pub const UNKNOWN_FORMAT: u32 = 0x8061_0312;
pub const ILLEGAL_DATA: u32 = 0x8061_0315;

/// The ATRAC3plus subformat GUID of a `WAVE_FORMAT_EXTENSIBLE` fmt chunk.
const AT3P_GUID: [u8; 16] = [
    0xBF, 0xAA, 0x23, 0xE9, 0x58, 0xCB, 0x71, 0x44, 0xA1, 0x19, 0xFF, 0xFA, 0x01, 0xE4, 0xCE, 0x62,
];

/// A track's header, positions in the decoder's stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Track {
    pub channels: u32,
    pub block_align: u32,
    /// The data chunk, from the file's start.
    pub data_off: u32,
    pub data_bytes: u32,
    /// The first audible sample, and one past the last.
    pub first: i32,
    pub end: i32,
    /// The loop, `end` exclusive; `None` without one.
    pub r#loop: Option<(i32, i32)>,
}

fn le32(f: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([f[o], f[o + 1], f[o + 2], f[o + 3]])
}

fn le16(f: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([f[o], f[o + 1]])
}

/// Parses a RIFF `.at3` header (ATRAC3plus only), or the firmware's error code.
pub fn parse_riff(f: &[u8]) -> Result<Track, u32> {
    if f.len() < 12 || &f[..4] != b"RIFF" || &f[8..12] != b"WAVE" {
        return Err(UNKNOWN_FORMAT);
    }
    let mut t = Track::default();
    let (mut total, mut off1, mut off2, mut fact) = (0u32, 0u32, 0u32, false);
    let mut lp = None;
    let mut o = 12usize;
    while o + 8 <= f.len() && t.data_off == 0 {
        let id = &f[o..o + 4];
        let cs = le32(f, o + 4);
        match id {
            b"fmt " => {
                if o + 48 > f.len()
                    || cs < 40
                    || le16(f, o + 8) != 0xFFFE
                    || f[o + 32..o + 48] != AT3P_GUID
                {
                    return Err(UNKNOWN_FORMAT);
                }
                t.channels = u32::from(le16(f, o + 10));
                t.block_align = u32::from(le16(f, o + 20));
            }
            b"fact" if cs >= 8 && o + 16 <= f.len() => {
                fact = true;
                total = le32(f, o + 8);
                off1 = le32(f, o + 12);
                off2 = if cs >= 12 && o + 20 <= f.len() {
                    le32(f, o + 16)
                } else {
                    off1
                };
            }
            b"smpl" if cs >= 60 && o + 68 <= f.len() && le32(f, o + 36) != 0 => {
                lp = Some((le32(f, o + 52), le32(f, o + 56)));
            }
            b"data" => {
                t.data_off = (o + 8) as u32;
                t.data_bytes = cs;
            }
            _ => {}
        }
        let Some(next) = o.checked_add(8 + cs as usize) else {
            break;
        };
        o = next;
    }
    if t.data_off == 0 || t.block_align == 0 || !(1..=2).contains(&t.channels) {
        return Err(ILLEGAL_DATA);
    }
    // The file's words may say anything: worked out wide, then held to the stream.
    let stream = i64::from(t.data_bytes / t.block_align) * SAMPLES as i64;
    let held = |at: i64| at.clamp(0, stream.min(i64::from(i32::MAX))) as i32;
    let first = i64::from(off1) + i64::from(DELAY);
    let end = if fact {
        first + i64::from(total)
    } else {
        stream
    };
    (t.first, t.end) = (held(first), held(end));
    if let Some((ls, le)) = lp
        && ls >= off2
    {
        let at = |s: u32| first + i64::from(s) - i64::from(off2);
        let (start, stop) = (held(at(ls)), held(at(le) + 1).min(t.end));
        // An empty one would be played for good without a sample.
        if start < stop {
            t.r#loop = Some((start, stop));
        }
    }
    Ok(t)
}

/// One ATRAC3plus decoder.
pub trait Frames {
    /// Forgets the overlap from the previous frame.
    fn flush(&mut self);
    /// Decodes one frame into planar floats (`right` unused for mono); false on a bad frame.
    fn decode(
        &mut self,
        frame: &[u8],
        left: &mut [f32; SAMPLES],
        right: &mut [f32; SAMPLES],
    ) -> bool;
}

/// A track being played.
pub struct Player {
    pub t: Track,
    /// The data chunk (what was on memory of it).
    data: Vec<u8>,
    /// The next decoder-stream sample to output.
    pub pos: i32,
    /// -1 forever, 0 none, n more laps.
    pub loop_num: i32,
    /// The frame the decoder expects next, and the one held in `pcm`.
    next_frame: i32,
    pcm_frame: Option<i32>,
    pcm: Box<[[f32; SAMPLES]; 2]>,
}

/// What one decode call gave.
#[derive(Debug, PartialEq, Eq)]
pub struct Out {
    /// Samples per channel written.
    pub samples: u32,
    /// The track (with no loop left) is done.
    pub finished: bool,
}

impl Player {
    /// The track in `file` (as much of it as was read).
    pub fn new(t: Track, file: &[u8]) -> Self {
        let a = (t.data_off as usize).min(file.len());
        let b = (t.data_off as usize)
            .saturating_add(t.data_bytes as usize)
            .min(file.len());
        Self {
            t,
            data: file[a..b].to_vec(),
            pos: t.first,
            loop_num: 0,
            next_frame: 0,
            pcm_frame: None,
            pcm: Box::new([[0.0; SAMPLES]; 2]),
        }
    }

    pub const fn looping(&self) -> bool {
        self.t.r#loop.is_some() && self.loop_num != 0
    }

    /// Where output stops: the loop's end while looping, else the track's.
    const fn limit(&self) -> i32 {
        match self.t.r#loop {
            Some((_, e)) if self.loop_num != 0 => e,
            _ => self.t.end,
        }
    }

    /// Puts frame `k` in `pcm`, decoding forward from wherever the decoder is. The decoder
    /// overlaps adjacent frames, so a jump back restarts one frame early and drops its output.
    fn decode_frame(&mut self, d: &mut dyn Frames, k: i32) {
        if self.pcm_frame == Some(k) {
            return;
        }
        if self.next_frame > k {
            d.flush();
            self.next_frame = (k - 1).max(0);
        }
        let ba = self.t.block_align as usize;
        while self.next_frame <= k {
            let at = self.next_frame as usize * ba;
            let [l, r] = &mut *self.pcm;
            // A bad or missing frame is silence rather than the end of the track.
            if !self
                .data
                .get(at..at + ba)
                .is_some_and(|f| d.decode(f, l, r))
            {
                *self.pcm = [[0.0; SAMPLES]; 2];
            }
            self.next_frame += 1;
        }
        self.pcm_frame = Some(k);
    }

    /// At most one frame's worth of samples per channel into `out` (interleaved), or `None`
    /// when everything was decoded.
    pub fn decode(&mut self, d: &mut dyn Frames, out: &mut Vec<f32>) -> Option<Out> {
        out.clear();
        if self.pos >= self.limit() {
            let (start, _) = self.t.r#loop.filter(|_| self.loop_num != 0)?;
            self.pos = start;
            if self.loop_num > 0 {
                self.loop_num -= 1;
            }
        }
        let limit = self.limit();
        let k = self.pos / SAMPLES as i32;
        let at = (self.pos - k * SAMPLES as i32) as usize;
        let n = (SAMPLES - at).min((limit - self.pos) as usize);
        self.decode_frame(d, k);
        let ch = self.t.channels as usize;
        out.reserve(n * ch);
        for i in at..at + n {
            out.extend(self.pcm[..ch].iter().map(|c| c[i]));
        }
        self.pos += n as i32;
        Some(Out {
            samples: n as u32,
            finished: !self.looping() && self.pos >= self.t.end,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Each frame's samples are its index, so the output shows which frame it came from.
    struct Count {
        n: f32,
        flushes: u32,
    }

    impl Frames for Count {
        fn flush(&mut self) {
            self.flushes += 1;
        }
        fn decode(&mut self, f: &[u8], l: &mut [f32; SAMPLES], r: &mut [f32; SAMPLES]) -> bool {
            self.n = f32::from(f[0]);
            l.fill(self.n);
            r.fill(-self.n);
            true
        }
    }

    /// A stereo RIFF of `frames` frames of 16 bytes (each frame's first byte its index), fact
    /// (total, off1, off2) and an optional smpl loop.
    pub fn riff(frames: u8, fact: [u32; 3], lp: Option<(u32, u32)>) -> Vec<u8> {
        let mut f = b"RIFF\0\0\0\0WAVE".to_vec();
        let mut fmt = vec![0u8; 40];
        fmt[..2].copy_from_slice(&0xFFFEu16.to_le_bytes());
        fmt[2..4].copy_from_slice(&2u16.to_le_bytes());
        fmt[12..14].copy_from_slice(&16u16.to_le_bytes());
        fmt[24..40].copy_from_slice(&AT3P_GUID);
        let chunk = |f: &mut Vec<u8>, id: &[u8], body: &[u8]| {
            f.extend_from_slice(id);
            f.extend_from_slice(&(body.len() as u32).to_le_bytes());
            f.extend_from_slice(body);
        };
        chunk(&mut f, b"fmt ", &fmt);
        chunk(
            &mut f,
            b"fact",
            &fact
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        if let Some((s, e)) = lp {
            let mut smpl = vec![0u8; 60];
            smpl[28..32].copy_from_slice(&1u32.to_le_bytes());
            smpl[44..48].copy_from_slice(&s.to_le_bytes());
            smpl[48..52].copy_from_slice(&e.to_le_bytes());
            chunk(&mut f, b"smpl", &smpl);
        }
        let data: Vec<u8> = (0..frames).flat_map(|i| [i; 16]).collect();
        chunk(&mut f, b"data", &data);
        f
    }

    #[test]
    fn header_positions() {
        let t = parse_riff(&riff(4, [5000, 100, 50], Some((50, 1049)))).unwrap();
        assert_eq!((t.channels, t.block_align, t.data_bytes), (2, 16, 64));
        assert_eq!((t.first, t.end), (100 + 0x170, 100 + 0x170 + 5000));
        assert_eq!(t.r#loop, Some((t.first, t.first + 1000)));
        // Past the data: the stream's end.
        let t = parse_riff(&riff(2, [100_000, 0, 0], None)).unwrap();
        assert_eq!(t.end, 2 * SAMPLES as i32);
        assert_eq!(parse_riff(b"RIFF\0\0\0\0WAVX"), Err(UNKNOWN_FORMAT));
    }

    /// A title that hands over part of a track: the frames past it are silence, not whatever
    /// followed the title's buffer.
    #[test]
    fn a_damaged_header_makes_no_endless_or_misplaced_track() {
        for (fact, lp) in [
            ([5000, 0, 0], Some((0, u32::MAX))),
            ([5000, 0, 0], Some((0, 0x7FFF_FFFF))),
            ([5000, 0, 0], Some((9000, 9001))),
            ([5000, 0, 0], Some((100, 50))),
            ([u32::MAX, 0xFFFF_F000, 0], Some((0, 10))),
            ([5000, 0x7FFF_FFFF, 0], None),
        ] {
            let f = riff(4, fact, lp);
            let t = parse_riff(&f).unwrap();
            let stream = 4 * SAMPLES as i32;
            assert!((0..=stream).contains(&t.first) && t.end <= stream, "{t:?}");
            if let Some((a, b)) = t.r#loop {
                assert!(t.first <= a && a < b && b <= t.end, "{t:?}");
            }
            let mut p = Player::new(t, &f);
            p.loop_num = 2;
            let mut d = Count { n: 0.0, flushes: 0 };
            let mut out = Vec::new();
            let calls = std::iter::from_fn(|| p.decode(&mut d, &mut out))
                .take(100)
                .inspect(|o| assert_ne!(o.samples, 0))
                .count();
            assert!(calls < 100, "it never ends");
        }
    }

    #[test]
    fn a_loop_that_ends_far_before_its_start_is_ignored() {
        let f = riff(4, [5000, 0, 0xFFFF_F000], Some((0xFFFF_F000, 0)));
        assert_eq!(parse_riff(&f).unwrap().r#loop, None);
    }

    #[test]
    fn frames_past_what_was_read_are_silence() {
        let f = riff(4, [8000, 0, 0], None);
        let t = parse_riff(&f).unwrap();
        let cut = t.data_off as usize + 2 * 16;
        let mut p = Player::new(t, &f[..cut]);
        p.pos = 3 * SAMPLES as i32;
        let mut out = Vec::new();
        p.decode(&mut Count { n: 0.0, flushes: 0 }, &mut out)
            .unwrap();
        assert!(!out.is_empty() && out.iter().all(|&v| v == 0.0));
        p.pos = SAMPLES as i32;
        p.decode(&mut Count { n: 0.0, flushes: 0 }, &mut out)
            .unwrap();
        assert_eq!(out[0], 1.0, "frame 1 was read");
    }

    #[test]
    fn a_pass_then_a_lap_from_the_loop_start() {
        let f = riff(4, [6000, 0, 0], Some((0, 5999)));
        let t = parse_riff(&f).unwrap();
        let mut p = Player::new(t, &f);
        let mut d = Count { n: 0.0, flushes: 0 };
        let mut out = Vec::new();
        let mut pass = |p: &mut Player, d: &mut Count| {
            let mut got = Vec::new();
            loop {
                let o = p.decode(d, &mut out)?;
                got.extend_from_slice(&out);
                if o.finished || p.pos >= p.limit() {
                    return Some(got);
                }
            }
        };
        p.loop_num = 1;
        let a = pass(&mut p, &mut d).unwrap();
        assert_eq!(a.len(), 2 * 6000);
        assert_eq!(a[0], 0.0, "starts inside frame 0 (0x170 in)");
        assert_eq!(a[2 * (SAMPLES - 0x170)], 1.0, "then frame 1");
        let b = pass(&mut p, &mut d).unwrap();
        assert_eq!(a, b, "the lap repeats the pass");
        assert_eq!(d.flushes, 1, "the jump back flushed once");
        assert!(p.decode(&mut d, &mut out).is_none(), "no laps left");
    }
}
