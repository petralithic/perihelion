//! Reading a GPU capture ([`super::capture`] writes it): `meta.txt`, `base.bin`,
//! `events.bin` and `frames.txt`. The binary records borrow from the file's bytes.

use super::capture::{
    BASE_DISPATCH, BASE_MEM, BASE_REGION, BASE_VAR, EV_DRAIN, EV_FX_PARAMS, EV_PRESENT, FORMAT,
    MAGIC_BASE, MAGIC_EVENTS,
};
use std::io::{Error, ErrorKind, Result};
use std::path::Path;

fn bad(what: &str) -> Error {
    Error::new(ErrorKind::InvalidData, format!("capture: {what}"))
}

/// `meta.txt`.
#[derive(Debug, Default)]
pub struct Meta {
    pub frames: u32,
    /// The walker's variables as the capture had them: (name, bytes).
    pub vars: Vec<(String, usize)>,
    pub env: Vec<(String, String)>,
    /// The game's last `[gpu-time]` line before the capture started.
    pub live_gpu: String,
    /// Every other `key=value`.
    pub other: Vec<(String, String)>,
}

pub fn read_meta(dir: &Path) -> Result<Meta> {
    let text = std::fs::read_to_string(dir.join("meta.txt")).map_err(|e| {
        Error::new(
            e.kind(),
            format!(
                "{}: {e} (an incomplete capture?)",
                dir.join("meta.txt").display()
            ),
        )
    })?;
    let mut m = Meta::default();
    let mut format = 0;
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        if let Some(e) = k.strip_prefix("env.") {
            m.env.push((e.to_string(), v.to_string()));
            continue;
        }
        match k {
            "format" => format = v.parse().unwrap_or(0),
            "frames" => m.frames = v.parse().unwrap_or(0),
            "live_gpu" => m.live_gpu = v.to_string(),
            "var" => {
                if let Some((n, b)) = v.rsplit_once(':') {
                    m.vars.push((n.to_string(), b.parse().unwrap_or(0)));
                }
            }
            _ => m.other.push((k.to_string(), v.to_string())),
        }
    }
    // Format 1 is 3 without the fx params records (there was never a 2).
    if format != FORMAT && format != 1 {
        return Err(bad(&format!("format {format}, this reads {FORMAT}")));
    }
    Ok(m)
}

/// `frames.txt`: each frame's (width, height, hash), in present order.
pub fn read_frames(dir: &Path) -> Result<Vec<(u32, u32, u64)>> {
    read_frames_file(&dir.join("frames.txt"))
}

/// The lines of a `frames.txt`-style file: `index width height hash` (hex), one a frame.
pub fn frames_text(hashes: &[(u32, u32, u64)]) -> String {
    hashes
        .iter()
        .enumerate()
        .map(|(i, (w, h, x))| format!("{i} {w} {h} {x:016x}\n"))
        .collect()
}

/// A `frames.txt`-style file (a capture's, or a replay's `--hashes-out`).
pub fn read_frames_file(path: &Path) -> Result<Vec<(u32, u32, u64)>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    parse_frames(&text).map_err(|e| Error::new(e.kind(), format!("{}: {e}", path.display())))
}

/// The lines of a `frames.txt`-style file, each in its place: a line that doesn't parse, or
/// whose index isn't the next one, is an error rather than skipped (a skipped line would pair
/// every later frame with its neighbour's hash). Blank lines are ignored.
pub fn parse_frames(text: &str) -> Result<Vec<(u32, u32, u64)>> {
    let mut out = Vec::new();
    for (n, l) in text.lines().enumerate() {
        if l.trim().is_empty() {
            continue;
        }
        let mut f = l.split_whitespace();
        let mut field = || f.next();
        let row = (|| {
            let i: usize = field()?.parse().ok()?;
            let w = field()?.parse().ok()?;
            let h = field()?.parse().ok()?;
            let x = u64::from_str_radix(field()?, 16).ok()?;
            field().is_none().then_some((i, (w, h, x)))
        })();
        match row {
            Some((i, r)) if i == out.len() => out.push(r),
            Some((i, _)) => {
                return Err(bad(&format!(
                    "line {}: frame {i} where frame {} belongs",
                    n + 1,
                    out.len()
                )));
            }
            None => {
                return Err(bad(&format!(
                    "line {}: not `index width height hash`",
                    n + 1
                )));
            }
        }
    }
    Ok(out)
}

/// What one replay loop's checks found, for its gate.
#[derive(Clone, Copy, Debug, Default)]
pub struct LoopChecks {
    /// `--ref` was given: the pixel comparison is the gate.
    pub ref_mode: bool,
    /// Frames over `--ref-pixels` or without a reference frame, when this loop compared.
    pub ref_over: Option<usize>,
    /// Frames this loop presented, and the capture's.
    pub frames: usize,
    pub capture_frames: usize,
    /// Frames whose hash differs from the capture's (missing ones included).
    pub capture_bad: usize,
    /// The same against `--hashes-against`, when given.
    pub against_bad: Option<usize>,
    /// `--check-hashes`: the capture's own hashes gate the loop. Off by default, since a
    /// replay with replacement shaders (or any renderer change) differs from the game's frames
    /// by design.
    pub check_hashes: bool,
}

/// How many frames fail a replay loop. With `--ref` the pixel comparison gates, together with
/// frames missing against the capture's count (a replay that presents fewer frames must not
/// pass because the ones it has match) and `--hashes-against` when that names a baseline too;
/// a loop that didn't compare pixels (a timed loop) gates on the count and the baseline only,
/// never on exact hashes the tolerance exists to forgive. Without `--ref`: the baseline's
/// hashes when given, else the capture's with `--check-hashes`, else only frames missing
/// against the capture's count (the match count is printed either way).
pub fn loop_failures(c: &LoopChecks) -> usize {
    if c.ref_mode {
        c.ref_over.unwrap_or(0) + c.frames.abs_diff(c.capture_frames) + c.against_bad.unwrap_or(0)
    } else if let Some(bad) = c.against_bad {
        bad
    } else if c.check_hashes {
        c.capture_bad
    } else {
        c.frames.abs_diff(c.capture_frames)
    }
}

/// A guest range from a file: `ea` and `n` bytes must lie inside the 4 GiB guest space, which
/// the replay maps once and writes without further checks.
fn in_guest(ea: u32, n: usize, what: &str) -> Result<()> {
    if u64::from(ea) + n as u64 > 1 << 32 {
        return Err(bad(&format!(
            "{what} at {ea:#x} of {n} bytes runs past the 4 GiB guest space"
        )));
    }
    Ok(())
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let s = self
            .b
            .get(self.p..self.p + n)
            .ok_or_else(|| bad("truncated"))?;
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(
            self.take(2)?.try_into().map_err(|_| bad("u16"))?,
        ))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().map_err(|_| bad("u32"))?,
        ))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().map_err(|_| bad("u64"))?,
        ))
    }
    fn done(&self) -> bool {
        self.p >= self.b.len()
    }
}

/// `base.bin`: what the guest and the walker held when the capture started.
#[derive(Debug, Default)]
pub struct Base<'a> {
    /// Every readable range then, whole: (ea, bytes). Zero except where `mem` says.
    pub regions: Vec<(u32, u32)>,
    pub mem: Vec<(u32, &'a [u8])>,
    /// (variable index, bytes).
    pub vars: Vec<(u32, &'a [u8])>,
    /// The draw engine's register file.
    pub dispatch: Option<&'a [u8]>,
}

pub fn parse_base(b: &[u8]) -> Result<Base<'_>> {
    let mut c = Cur { b, p: 0 };
    if c.take(8)? != MAGIC_BASE {
        return Err(bad("base.bin magic"));
    }
    let mut out = Base::default();
    while !c.done() {
        match c.u8()? {
            BASE_REGION => {
                let ea = c.u32()?;
                let n = c.u32()?;
                in_guest(ea, n as usize, "base.bin region")?;
                out.regions.push((ea, n));
            }
            BASE_MEM => {
                let ea = c.u32()?;
                let n = c.u32()? as usize;
                in_guest(ea, n, "base.bin memory")?;
                out.mem.push((ea, c.take(n)?));
            }
            BASE_VAR => {
                let i = c.u32()?;
                let n = c.u32()? as usize;
                out.vars.push((i, c.take(n)?));
            }
            BASE_DISPATCH => {
                let n = c.u32()? as usize;
                out.dispatch = Some(c.take(n)?);
            }
            t => return Err(bad(&format!("base.bin record {t}"))),
        }
    }
    Ok(out)
}

/// One `events.bin` record.
#[derive(Debug)]
pub enum Event<'a> {
    /// A drain: the live clock, then what changed before it ran.
    Drain {
        ms: u64,
        mem: Vec<(u32, &'a [u8])>,
        /// (variable index, offset, bytes).
        vars: Vec<(u16, u32, &'a [u8])>,
    },
    /// A present, with the display buffer it named.
    Present { display: u32 },
    /// The frame's fx params (just before its present).
    /// Boxed: with a game's 48 params the record is 768 bytes, the other variants a few words.
    FxParams(Box<[[f32; 4]; super::fx_params::N]>),
}

pub fn parse_events(b: &[u8]) -> Result<Vec<Event<'_>>> {
    let mut c = Cur { b, p: 0 };
    if c.take(8)? != MAGIC_EVENTS {
        return Err(bad("events.bin magic"));
    }
    let mut out = Vec::new();
    while !c.done() {
        match c.u8()? {
            EV_DRAIN => {
                let ms = c.u64()?;
                let nm = c.u32()? as usize;
                let nv = c.u32()? as usize;
                let mut mem = Vec::with_capacity(nm.min(b.len() / 8));
                for _ in 0..nm {
                    let ea = c.u32()?;
                    let n = c.u32()? as usize;
                    in_guest(ea, n, "events.bin drain memory")?;
                    mem.push((ea, c.take(n)?));
                }
                let mut vars = Vec::with_capacity(nv.min(b.len() / 10));
                for _ in 0..nv {
                    let i = c.u16()?;
                    let o = c.u32()?;
                    let n = c.u32()? as usize;
                    vars.push((i, o, c.take(n)?));
                }
                out.push(Event::Drain { ms, mem, vars });
            }
            EV_PRESENT => out.push(Event::Present { display: c.u32()? }),
            EV_FX_PARAMS => {
                // A capture from a build with more params keeps the first N; fewer leave 0.
                let n = c.u32()? as usize;
                let raw = c.take(
                    n.checked_mul(16)
                        .ok_or_else(|| bad("events.bin fx params"))?,
                )?;
                let mut p = [[0.0f32; 4]; super::fx_params::N];
                for (v, b) in p.iter_mut().flatten().zip(raw.as_chunks::<4>().0) {
                    *v = f32::from_le_bytes(*b);
                }
                out.push(Event::FxParams(Box::new(p)));
            }
            t => return Err(bad(&format!("events.bin record {t}"))),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fx_params_records_read_back_in_order() {
        let mut e = MAGIC_EVENTS.to_vec();
        e.push(EV_FX_PARAMS);
        e.extend_from_slice(&8u32.to_le_bytes());
        for i in 0..8 * 4 {
            e.extend_from_slice(&(i as f32 * 0.5).to_le_bytes());
        }
        // A record from a build with more params than this one: the first N are kept.
        let more = super::super::fx_params::N + 3;
        e.push(EV_FX_PARAMS);
        e.extend_from_slice(&u32::try_from(more).unwrap().to_le_bytes());
        for i in 0..more * 4 {
            e.extend_from_slice(&(i as f32).to_le_bytes());
        }
        e.push(EV_PRESENT);
        e.extend_from_slice(&7u32.to_le_bytes());
        let ev = parse_events(&e).unwrap();
        assert_eq!(ev.len(), 3);
        let Event::FxParams(q) = &ev[1] else {
            panic!("not fx params")
        };
        assert_eq!(q[1], [4.0, 5.0, 6.0, 7.0]);
        let Event::FxParams(p) = &ev[0] else {
            panic!("not fx params")
        };
        assert_eq!(p[0], [0.0, 0.5, 1.0, 1.5]);
        assert_eq!(p[7][3], 15.5);
        assert!(matches!(ev[2], Event::Present { .. }));
    }

    #[test]
    fn frame_hashes_round_trip() {
        let h = vec![(2560, 1440, 0x0123_4567_89AB_CDEF), (2560, 1440, 7)];
        let p = std::env::temp_dir().join(format!("phrsx-frames-{}.txt", std::process::id()));
        std::fs::write(&p, frames_text(&h)).expect("write");
        assert_eq!(read_frames_file(&p).expect("read"), h);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn a_bad_or_missing_frames_line_is_an_error_not_a_shift() {
        let good = frames_text(&[(4, 2, 0xA), (4, 2, 0xB), (4, 2, 0xC)]);
        assert_eq!(parse_frames(&good).expect("good").len(), 3);
        // A line cut short: before, it was dropped and frame 2 was compared with frame 1's hash.
        let cut = good.replace("1 4 2 000000000000000b\n", "1 4 2\n");
        assert!(parse_frames(&cut).is_err());
        let gone = good.replace("1 4 2 000000000000000b\n", "");
        assert!(parse_frames(&gone).is_err());
        assert_eq!(parse_frames(&format!("{good}\n")).expect("blank").len(), 3);
    }

    #[test]
    fn the_pixel_gate_counts_missing_frames_and_a_baseline() {
        let refd = LoopChecks {
            ref_mode: true,
            ref_over: Some(0),
            frames: 600,
            capture_frames: 600,
            capture_bad: 120,
            against_bad: None,
            check_hashes: false,
        };
        // Exact-hash differences are what the tolerance forgives.
        assert_eq!(loop_failures(&refd), 0);
        // A replay that stops after 40 frames no longer passes because those 40 match.
        assert_eq!(loop_failures(&LoopChecks { frames: 40, ..refd }), 560);
        // --hashes-against with --ref is still a gate.
        let against = LoopChecks {
            against_bad: Some(3),
            ..refd
        };
        assert_eq!(loop_failures(&against), 3);
        // A timed loop compared no pixels: only the count and the baseline gate it.
        assert_eq!(
            loop_failures(&LoopChecks {
                ref_over: None,
                ..refd
            }),
            0
        );
        let hashes = LoopChecks {
            ref_mode: false,
            ref_over: None,
            check_hashes: true,
            ..refd
        };
        assert_eq!(loop_failures(&hashes), 120);
        assert_eq!(
            loop_failures(&LoopChecks {
                against_bad: Some(0),
                ..hashes
            }),
            0
        );
    }

    #[test]
    fn hashes_that_differ_from_the_capture_pass_unless_asked_to_gate() {
        // A remaster replay: every frame differs from the game's on purpose.
        let plain = LoopChecks {
            frames: 100,
            capture_frames: 100,
            capture_bad: 100,
            ..LoopChecks::default()
        };
        assert_eq!(loop_failures(&plain), 0);
        // A replay that stops early still fails.
        assert_eq!(
            loop_failures(&LoopChecks {
                frames: 60,
                ..plain
            }),
            40
        );
        // --check-hashes and --hashes-against gate on hashes.
        assert_eq!(
            loop_failures(&LoopChecks {
                check_hashes: true,
                ..plain
            }),
            100
        );
        assert_eq!(
            loop_failures(&LoopChecks {
                against_bad: Some(2),
                ..plain
            }),
            2
        );
    }

    #[test]
    fn ranges_past_the_guest_space_are_refused() {
        let mut b = MAGIC_BASE.to_vec();
        b.push(BASE_MEM);
        b.extend_from_slice(&0xFFFF_F000u32.to_le_bytes());
        b.extend_from_slice(&0x2000u32.to_le_bytes());
        b.extend_from_slice(&vec![0u8; 0x2000]);
        assert!(parse_base(&b).is_err());
        let mut b = MAGIC_BASE.to_vec();
        b.push(BASE_REGION);
        b.extend_from_slice(&0xFFFF_0000u32.to_le_bytes());
        b.extend_from_slice(&0x1_0000u32.to_le_bytes());
        assert!(parse_base(&b).is_ok(), "a region that ends at 4 GiB fits");

        let mut e = MAGIC_EVENTS.to_vec();
        e.push(EV_DRAIN);
        e.extend_from_slice(&0u64.to_le_bytes());
        e.extend_from_slice(&1u32.to_le_bytes());
        e.extend_from_slice(&0u32.to_le_bytes());
        e.extend_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
        e.extend_from_slice(&0x20u32.to_le_bytes());
        e.extend_from_slice(&[0u8; 0x20]);
        assert!(parse_events(&e).is_err());
        // A huge element count in a short file is an error, not a huge allocation.
        let mut e = MAGIC_EVENTS.to_vec();
        e.push(EV_DRAIN);
        e.extend_from_slice(&0u64.to_le_bytes());
        e.extend_from_slice(&u32::MAX.to_le_bytes());
        e.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse_events(&e).is_err());
    }

    #[test]
    fn parses_what_the_capture_writes() {
        let mut b = MAGIC_BASE.to_vec();
        b.push(BASE_REGION);
        b.extend_from_slice(&0xC000_0000u32.to_le_bytes());
        b.extend_from_slice(&0x1000u32.to_le_bytes());
        b.push(BASE_MEM);
        b.extend_from_slice(&0xC000_0010u32.to_le_bytes());
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&[1, 2, 3]);
        b.push(BASE_VAR);
        b.extend_from_slice(&7u32.to_le_bytes());
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&[9, 9]);
        b.push(BASE_DISPATCH);
        b.extend_from_slice(&1u32.to_le_bytes());
        b.push(4);
        let base = parse_base(&b).expect("base");
        assert_eq!(base.regions, vec![(0xC000_0000, 0x1000)]);
        assert_eq!(base.mem, vec![(0xC000_0010, &[1u8, 2, 3][..])]);
        assert_eq!(base.vars, vec![(7, &[9u8, 9][..])]);
        assert_eq!(base.dispatch, Some(&[4u8][..]));
        assert!(parse_base(&b[..b.len() - 1]).is_err());

        let mut e = MAGIC_EVENTS.to_vec();
        e.push(EV_DRAIN);
        e.extend_from_slice(&1234u64.to_le_bytes());
        e.extend_from_slice(&1u32.to_le_bytes());
        e.extend_from_slice(&1u32.to_le_bytes());
        e.extend_from_slice(&0x2000_0000u32.to_le_bytes());
        e.extend_from_slice(&2u32.to_le_bytes());
        e.extend_from_slice(&[5, 6]);
        e.extend_from_slice(&3u16.to_le_bytes());
        e.extend_from_slice(&4u32.to_le_bytes());
        e.extend_from_slice(&1u32.to_le_bytes());
        e.push(8);
        e.push(EV_PRESENT);
        e.extend_from_slice(&2u32.to_le_bytes());
        let ev = parse_events(&e).expect("events");
        assert_eq!(ev.len(), 2);
        match &ev[0] {
            Event::Drain { ms, mem, vars } => {
                assert_eq!(*ms, 1234);
                assert_eq!(mem, &vec![(0x2000_0000, &[5u8, 6][..])]);
                assert_eq!(vars, &vec![(3, 4, &[8u8][..])]);
            }
            Event::Present { .. } | Event::FxParams(_) => panic!("a drain first"),
        }
        assert!(matches!(ev[1], Event::Present { display: 2 }));
    }
}
