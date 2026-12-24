//! The run's settings (read once) and scripted input for test runs, all on port 0:
//!
//! - `PAD_FILE=<path>`: closed-loop input. A line `MASK [REPORTS [LX LY RX RY]]` holds the
//!   buttons (`CELL_PAD_CTRL_*`, as `(DIGITAL2 << 8) | DIGITAL1`) for REPORTS positive reports
//!   (40 by default), with the sticks when given; "a ; b ; c" runs up to 8 steps back to back.
//!   The file is emptied when its line is taken, so a driver outside the process can watch the
//!   log or frames and write the next press.
//! - `PAD_SCRIPT=<sec>:<mask>,...`: a press at a wall-clock second, held for 40 reads.
//! - `PAD_STICK=lx,ly,rx,ry[,from,until]`: the sticks held, between two seconds when given.
//! - The host's own press (Continue at start, Aphelion): [`super::host_press`].
//!
//! A person at the controls stands all of them down for 20 s (`PAD_HUMAN_HOLD_MS`).

use std::path::PathBuf;

/// The settings cellPad reads from the environment, once.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub pad_file: Option<PathBuf>,
    pub script: Vec<(f64, u16)>,
    /// lx, ly, rx, ry, and the seconds it holds from and until.
    pub stick: Option<([u8; 4], f64, f64)>,
    /// `PAD_ALWAYS_CHANGE=1`: a packet on every read, not one per host report.
    pub always_change: bool,
    /// `PAD_IGNORE_REAL=1`: the real controllers read idle (agent test runs).
    pub ignore_real: bool,
    /// Keyboard and mouse allowed (`PAD_NO_KEYBOARD` unset or 0).
    pub kbm: bool,
    /// `APH_TEST_LAYOUT`, `APH_TEST_PAD_FAMILY`: forced answers for prompt checks.
    pub test_layout: Option<i32>,
    pub test_family: Option<i32>,
    /// `APH_FIRE_ON_R2`: Fire on R2 forced on or off for every controller.
    pub fire_on_r2: Option<bool>,
    /// `APH_DS_LIGHTBAR=r,g,b`.
    pub lightbar: [u8; 3],
    /// The DualSense speaker route (`APH_DS_SPEAKER`, `APH_DS_DEVICE` not 0), its volume byte
    /// (`APH_DS_SPK_HW`) and preamp gain (`APH_DS_SPK_GAIN`).
    pub ds_speaker: bool,
    pub ds_spk_hw: u8,
    pub ds_spk_gain: u8,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            pad_file: None,
            script: Vec::new(),
            stick: None,
            always_change: false,
            ignore_real: false,
            kbm: true,
            test_layout: None,
            test_family: None,
            fire_on_r2: None,
            lightbar: [255, 96, 0],
            ds_speaker: true,
            ds_spk_hw: 0x64,
            ds_spk_gain: 2,
        }
    }
}

/// C's `%i`: optional sign, then hex after `0x`, octal after `0`, else decimal. The value and
/// what follows, or `None` when no digits start the text (after spaces).
fn scan_int(s: &str) -> Option<(i64, &str)> {
    let t = s.trim_start();
    let (neg, t) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    let (radix, digits) = if t.len() > 1
        && (t.starts_with("0x") || t.starts_with("0X"))
        && t.as_bytes()[2..].first().is_some_and(u8::is_ascii_hexdigit)
    {
        (16, &t[2..])
    } else if t.starts_with('0') {
        (8, t)
    } else {
        (10, t)
    };
    let end = digits
        .find(|c: char| !c.is_digit(radix))
        .unwrap_or(digits.len());
    if end == 0 {
        return None;
    }
    let v = i64::from_str_radix(&digits[..end], radix).ok()?;
    Some((if neg { -v } else { v }, &digits[end..]))
}

/// Up to `max` `%i` values, stopping at the first that does not parse.
fn scan_ints(s: &str, max: usize) -> Vec<i64> {
    let mut out = Vec::new();
    let mut rest = s;
    while out.len() < max {
        let Some((v, r)) = scan_int(rest) else { break };
        out.push(v);
        rest = r;
    }
    out
}

/// C's `strtod` on a plain decimal: the value and the rest (`None`: no number there).
fn scan_float(s: &str) -> (Option<f64>, &str) {
    let t = s.trim_start();
    let end = t
        .char_indices()
        .take_while(|&(i, c)| c.is_ascii_digit() || c == '.' || ((c == '-' || c == '+') && i == 0))
        .count();
    t[..end].parse().map_or((None, s), |v| (Some(v), &t[end..]))
}

/// `PAD_SCRIPT`: `<sec>:<mask>` pairs (256 at most).
pub fn parse_script(s: &str) -> (Vec<(f64, u16)>, bool) {
    let mut ev = Vec::new();
    let mut p = s;
    while !p.is_empty() && ev.len() < 256 {
        let before = p.len();
        let (t, r) = scan_float(p);
        let r = r.strip_prefix(':').unwrap_or(r);
        let (m, r) = scan_int(r).map_or((0, r), |(v, r)| (v, r));
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a 16-bit mask, as strtoul's low bits"
        )]
        ev.push((t.unwrap_or(0.0), m as u16));
        p = r.trim_start_matches([',', ' ']);
        if p.len() == before {
            break;
        }
    }
    let truncated = !p.is_empty();
    (ev, truncated)
}

impl Config {
    /// From `var(name)`.
    pub fn from_vars(var: impl Fn(&str) -> Option<String>) -> Self {
        let mut c = Self::default();
        let on = |n: &str| var(n).is_some_and(|v| v.starts_with('1'));
        c.pad_file = var("PAD_FILE").filter(|v| !v.is_empty()).map(PathBuf::from);
        if let Some(s) = var("PAD_SCRIPT").filter(|v| !v.is_empty()) {
            let (ev, truncated) = parse_script(&s);
            println!(
                "[cellPad] PAD_SCRIPT: {} event(s){}",
                ev.len(),
                if truncated {
                    " -- TRUNCATED at 256, the rest are ignored"
                } else {
                    ""
                }
            );
            c.script = ev;
        }
        if let Some(s) = var("PAD_STICK") {
            // "%d,%d,%d,%d,%lf,%lf": as many as parse.
            let mut v = [128i64; 4];
            let mut window = (0.0, 1e30);
            for (i, f) in s.split(',').enumerate() {
                // As `sscanf`: a value that doesn't parse, or has more after it, is the last.
                let rest = match i {
                    0..4 => {
                        let (x, rest) = scan_decimal(f);
                        let Some(x) = x else { break };
                        v[i] = x;
                        rest
                    }
                    4 | 5 => {
                        let (x, rest) = scan_float(f);
                        let Some(x) = x else { break };
                        *(if i == 4 { &mut window.0 } else { &mut window.1 }) = x;
                        rest
                    }
                    _ => break,
                };
                // Spaces before the comma are no reason to drop the rest.
                if !rest.trim().is_empty() {
                    break;
                }
            }
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "C's (unsigned char) cast"
            )]
            let b = v.map(|x| x as u8);
            c.stick = Some((b, window.0, window.1));
        }
        c.always_change = var("PAD_ALWAYS_CHANGE").is_some();
        c.ignore_real = on("PAD_IGNORE_REAL");
        c.kbm = !var("PAD_NO_KEYBOARD").is_some_and(|v| !v.is_empty() && !v.starts_with('0'));
        let int = |n: &str| {
            var(n)
                .filter(|v| !v.is_empty())
                .map(|v| i32::try_from(atoi(&v)).unwrap_or(0))
        };
        c.test_layout = int("APH_TEST_LAYOUT").filter(|&x| x >= 0);
        c.test_family = int("APH_TEST_PAD_FAMILY").filter(|&x| x >= 0);
        c.fire_on_r2 = var("APH_FIRE_ON_R2").map(|v| v.starts_with('1'));
        if let Some(s) = var("APH_DS_LIGHTBAR") {
            let v = scan_csv_ints(&s);
            for (i, x) in v.into_iter().enumerate().take(3) {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "C's (Uint8) cast"
                )]
                {
                    c.lightbar[i] = x as u8;
                }
            }
        }
        let off = |n: &str| var(n).is_some_and(|v| v.starts_with('0'));
        c.ds_speaker = !off("APH_DS_SPEAKER") && !off("APH_DS_DEVICE");
        if let Some(v) = var("APH_DS_SPK_HW") {
            c.ds_spk_hw = u8::try_from(atoi(&v).clamp(0, 255)).unwrap_or(0);
        }
        if let Some(v) = var("APH_DS_SPK_GAIN") {
            c.ds_spk_gain = u8::try_from(atoi(&v).clamp(0, 7)).unwrap_or(0);
        }
        c
    }
}

/// C's `%d`: a leading decimal and the rest.
fn scan_decimal(s: &str) -> (Option<i64>, &str) {
    let t = s.trim_start();
    let end = t
        .char_indices()
        .take_while(|&(i, c)| c.is_ascii_digit() || ((c == '-' || c == '+') && i == 0))
        .count();
    (t[..end].parse().ok(), &t[end..])
}

/// C's `atoi`: a leading decimal, else 0.
fn atoi(s: &str) -> i64 {
    scan_decimal(s).0.unwrap_or(0)
}

/// `%d,%d,%d`: as many as parse.
fn scan_csv_ints(s: &str) -> Vec<i64> {
    let mut out = Vec::new();
    let mut rest = s;
    while let (Some(v), after) = scan_decimal(rest) {
        out.push(v);
        let Some(r) = after.strip_prefix(',') else {
            break;
        };
        rest = r;
    }
    out
}

/// `PAD_FILE`'s state between reads.
#[derive(Debug, Default)]
pub struct PadFile {
    mask: u16,
    /// Positive reports the hold has left.
    left: i64,
    /// The sticks held with the buttons (lx, ly, rx, ry).
    stick: Option<[u8; 4]>,
    /// The rest of a "a ; b ; c" sequence.
    queue: std::collections::VecDeque<String>,
}

/// One line's command: the buttons, how many reports, the sticks.
fn command(line: &str) -> Option<(u16, i64, Option<[u8; 4]>)> {
    let v = scan_ints(line, 6);
    let get = |i: usize, d: i64| v.get(i).copied().unwrap_or(d);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "C's casts"
    )]
    let mask = get(0, 0) as u16;
    if v.is_empty() || (mask == 0 && v.len() < 3) {
        return None;
    }
    let n = get(1, 0);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "C's (unsigned char) casts"
    )]
    let stick = (v.len() >= 3).then(|| {
        [
            get(2, -1) as u8,
            get(3, 128) as u8,
            get(4, 128) as u8,
            get(5, 128) as u8,
        ]
    });
    Some((mask, if n > 0 { n } else { 40 }, stick))
}

/// The packet's sticks are `analog` (rx, ry, lx, ly).
const fn to_analog(s: [u8; 4]) -> [u8; 4] {
    [s[2], s[3], s[0], s[1]]
}

impl PadFile {
    /// A person has the pad: the hold drops and the driver's command is taken, so it does not
    /// wait on the file.
    pub fn stand_down(&mut self, path: &std::path::Path, analog: &mut [u8; 4]) {
        if self.stick.take().is_some() {
            *analog = [128; 4];
        }
        self.left = 0;
        // The rest of a sequence was for the game as it was before the person played on.
        self.queue.clear();
        if std::fs::metadata(path).is_ok_and(|m| m.len() > 0) {
            let _ = std::fs::File::create(path);
        }
    }

    /// One read on port 0: the buttons it adds, taking a new command when the last ran out
    /// and `take` allows.
    /// `positive`: this read hands out a report (a hold counts those).
    pub fn step(
        &mut self,
        path: &std::path::Path,
        take: bool,
        positive: bool,
        analog: &mut [u8; 4],
        connected: &mut bool,
    ) -> u16 {
        if take && self.left <= 0 {
            if self.stick.take().is_some() {
                *analog = [128; 4];
            }
            let mut from_file = false;
            let line = if let Some(s) = self.queue.pop_front() {
                Some(s)
            } else {
                // Whatever it holds is taken: a line that isn't text would block the file for good.
                let text = std::fs::read(path)
                    .ok()
                    .map(|b| String::from_utf8_lossy(&b).into_owned());
                let first = text
                    .as_deref()
                    .and_then(|t| t.split_inclusive('\n').next().map(str::to_owned));
                from_file = first.is_some();
                first.map(|l| {
                    if l.contains(';') {
                        // A sequence: queue the rest (8 steps, 39 characters each, at most).
                        let mut steps = l
                            .split(';')
                            .filter(|s| !s.is_empty())
                            .take(8)
                            .map(|s| s.chars().take(39).collect::<String>());
                        let first = steps.next().unwrap_or_default();
                        self.queue = steps.collect();
                        first
                    } else {
                        l
                    }
                })
            };
            if let Some(line) = line {
                if let Some((mask, n, stick)) = command(&line) {
                    self.mask = mask;
                    self.left = n;
                    self.stick = stick;
                    println!(
                        "[cellPad] PAD_FILE press 0x{mask:04X}{}",
                        if stick.is_some() { " +stick" } else { "" }
                    );
                } else if from_file {
                    println!("[cellPad] PAD_FILE: ignored {:?}", line.trim_end());
                }
            }
            // Taken: emptied, whether it held a command or not (a bad line would block the file).
            if from_file {
                let _ = std::fs::File::create(path);
            }
        }
        if self.left <= 0 {
            return 0;
        }
        if positive {
            self.left -= 1;
        }
        if let Some(s) = self.stick {
            *analog = to_analog(s);
            *connected = true;
        }
        self.mask
    }
}

/// `PAD_SCRIPT`'s state: per event, fired and the reads it has left.
#[derive(Debug, Default)]
pub struct Script {
    fired: Vec<bool>,
    held: Vec<u32>,
}

impl Script {
    /// The buttons the script holds at `secs` into the run.
    pub fn step(&mut self, ev: &[(f64, u16)], secs: f64) -> u16 {
        if self.fired.len() != ev.len() {
            self.fired = vec![false; ev.len()];
            self.held = vec![0; ev.len()];
        }
        let mut m = 0;
        for (i, &(t, mask)) in ev.iter().enumerate() {
            // Latched, not windowed: a title that stops polling over a load still gets it.
            if !self.fired[i] && secs >= t {
                self.fired[i] = true;
                self.held[i] = 40;
                println!("[cellPad] PAD_SCRIPT t={t:.1}s press 0x{mask:04X}");
            }
            if self.held[i] > 0 {
                self.held[i] -= 1;
                m |= mask;
            }
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ints_read_as_c_percent_i() {
        assert_eq!(scan_ints("0x4000 4", 6), [0x4000, 4]);
        assert_eq!(scan_ints("  010 -3 x", 6), [8, -3]);
        assert_eq!(
            scan_ints("0x0040 4 128 0 128 128\n", 6),
            [0x40, 4, 128, 0, 128, 128]
        );
        assert_eq!(scan_ints("", 6), Vec::<i64>::new());
    }

    #[test]
    fn script_pairs() {
        let (ev, t) = parse_script("0:0x0020, 2.5:16384");
        assert_eq!(ev, [(0.0, 0x20), (2.5, 0x4000)]);
        assert!(!t);
    }

    #[test]
    fn commands_need_a_mask_or_sticks() {
        assert_eq!(command("0x4000\n"), Some((0x4000, 40, None)));
        assert_eq!(command("0x4000 4"), Some((0x4000, 4, None)));
        assert_eq!(command("0 0 1 2 3 4"), Some((0, 40, Some([1, 2, 3, 4]))));
        assert_eq!(command("0 4"), None);
        assert_eq!(command("junk"), None);
    }

    #[test]
    fn settings_from_vars() {
        let c = Config::from_vars(|n| match n {
            "PAD_STICK" => Some("140,150,160,170".into()),
            "PAD_NO_KEYBOARD" => Some("0".into()),
            "APH_DS_LIGHTBAR" => Some("1,2,3".into()),
            "APH_DS_SPK_GAIN" => Some("9".into()),
            _ => None,
        });
        assert_eq!(c.stick, Some(([140, 150, 160, 170], 0.0, 1e30)));
        assert!(c.kbm);
        let stick = |s: &str| {
            Config::from_vars(|n| (n == "PAD_STICK").then(|| s.into()))
                .stick
                .unwrap()
        };
        let forever = 1e30;
        assert_eq!(
            stick("0,128,128,128,5,"),
            ([0, 128, 128, 128], 5.0, forever)
        );
        assert_eq!(
            stick("0,128,128,128,5,x"),
            ([0, 128, 128, 128], 5.0, forever)
        );
        assert_eq!(stick("0 ,1, 2,255 \r"), ([0, 1, 2, 255], 0.0, forever));
        assert_eq!(stick("1,2x,3,4"), ([1, 2, 128, 128], 0.0, forever));
        assert_eq!(c.lightbar, [1, 2, 3]);
        assert_eq!(c.ds_spk_gain, 7);
    }
}
