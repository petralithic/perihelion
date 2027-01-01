//! The game's keyboard and mouse as the window hands them on (`cellPad.c` reads them), and
//! the `APH_UI_FILE` test script. Ported from `libs/video/rsx_host_ui.c`: the mouse capture
//! state, the motion, wheel and buttons since the pad's last read, the test hook's held keys,
//! one-press-one-step for controller buttons, and reading the script's next line.
//!
//! The window's event handler (still C) makes the SDL calls and tells this module what
//! happened; [`take`] and [`test_key`] answer the pad from here.

use std::ffi::c_int;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::mouse_capture::{Capture, Report};

const ASYNC_GRANT: bool = cfg!(target_os = "android");
/// Held keys the test hook can have at once.
const TEST_KEYS: usize = 8;
/// The test hook's key codes for mouse buttons 1-5 (`hold <ms> Mouse1`).
const MOUSE_KEY: i32 = 512;

#[derive(Default)]
struct Mouse {
    capture: Capture,
    dx: i32,
    dy: i32,
    wheel: i32,
    held: u32,
    tapped: u32,
    /// The test hook moved the mouse: captured from then on, as a real capture stays on
    /// between moves.
    test: bool,
}

static MOUSE: Mutex<Mouse> = Mutex::new(Mouse {
    capture: Capture {
        granted: 0,
        requested: 0,
    },
    dx: 0,
    dy: 0,
    wheel: 0,
    held: 0,
    tapped: 0,
    test: false,
});

fn mouse() -> std::sync::MutexGuard<'static, Mouse> {
    MOUSE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The capture asked for and in force.
#[must_use]
pub fn capture() -> Capture {
    mouse().capture
}

/// After asking SDL for capture `on` (`captured`: SDL accepted): the motion and buttons so far
/// are dropped. True when newly asked for.
pub fn request(on: bool, captured: bool) -> bool {
    let mut m = mouse();
    let (next, newly) = m.capture.after_request(on, captured, ASYNC_GRANT);
    *m = Mouse {
        capture: next,
        test: m.test,
        ..Mouse::default()
    };
    newly
}

/// The OS reported capture `granted`; `wanted`: play still wants it.
pub fn report(granted: bool, wanted: bool) -> Report {
    let mut m = mouse();
    let (next, r) = m.capture.after_report(granted, wanted);
    m.capture = next;
    r
}

/// Captured mouse motion.
pub fn motion(dx: i32, dy: i32, from_test: bool) {
    let mut m = mouse();
    m.dx = m.dx.saturating_add(dx);
    m.dy = m.dy.saturating_add(dy);
    m.test |= from_test;
}

/// Captured wheel motion.
pub fn wheel(y: i32) {
    let mut m = mouse();
    m.wheel = m.wheel.saturating_add(y);
}

/// Mouse button `b` (1-5) down or up. A press counts until the next read even if released
/// before it.
pub fn button(b: i32, down: bool) {
    if !(1..=5).contains(&b) {
        return;
    }
    let bit = 1u32 << (b - 1);
    let mut m = mouse();
    if down {
        m.held |= bit;
        m.tapped |= bit;
    } else {
        m.held &= !bit;
    }
}

/// The pad's read: motion, wheel and buttons since the last one, and whether the mouse is
/// the camera's.
pub fn take() -> (i32, i32, i32, u32, bool) {
    let mut m = mouse();
    let r = (
        m.dx,
        m.dy,
        m.wheel,
        m.held | m.tapped,
        m.capture.granted != 0 || m.test,
    );
    m.dx = 0;
    m.dy = 0;
    m.wheel = 0;
    m.tapped = 0;
    r
}

static KEYS: Mutex<[(i32, Option<Instant>); TEST_KEYS]> = Mutex::new([(0, None); TEST_KEYS]);

/// The test hook holds `key` (an SDL scancode, or 512 + a mouse button) for `ms`.
pub fn hold(key: i32, ms: i32) {
    let until = Instant::now() + Duration::from_millis(u64::try_from(ms.max(1)).unwrap_or(1));
    let mut k = KEYS.lock().unwrap_or_else(PoisonError::into_inner);
    let slot = k
        .iter()
        .position(|&(kk, u)| u.is_none() || kk == key)
        .unwrap_or(0);
    k[slot] = (key, Some(until));
}

/// Whether the test hook holds `key` now (`key` < 0: any key).
#[must_use]
pub fn test_key(key: i32) -> bool {
    let now = Instant::now();
    let mut k = KEYS.lock().unwrap_or_else(PoisonError::into_inner);
    let mut hit = false;
    for (kk, until) in k.iter_mut() {
        match *until {
            Some(u) if now >= u => *until = None,
            Some(_) => hit |= key < 0 || *kk == key,
            None => {}
        }
    }
    hit
}

/// One press, one step: the same controller button down again within 120 ms is the same
/// press. Some controllers deliver 2-4 down events per press (the touchpad opened and closed
/// the menu at once, d-pad moves skipped rows); the game reads the pad's state, only the
/// host's screens read events. The first repeats are logged with their spacing and device.
pub fn pad_repeat(button: i32, which: i32) -> bool {
    struct Last {
        at: [Option<Instant>; 32],
        id: [i32; 32],
        logged: u32,
    }
    static LAST: Mutex<Last> = Mutex::new(Last {
        at: [None; 32],
        id: [0; 32],
        logged: 0,
    });
    let Ok(b) = usize::try_from(button) else {
        return false;
    };
    if b >= 32 {
        return false;
    }
    let now = Instant::now();
    let mut l = LAST.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(at) = l.at[b] {
        let gap = now - at;
        if gap < Duration::from_millis(120) {
            if l.logged < 12 {
                l.logged += 1;
                eprintln!(
                    "[settings] controller button {button} down again after {} ms (device {which}, before {}): same press, ignored",
                    gap.as_millis(),
                    l.id[b]
                );
            }
            return true;
        }
    }
    l.at[b] = Some(now);
    l.id[b] = which;
    false
}

/// A line of the `APH_UI_FILE` test script for the window to carry out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Script {
    /// A line that was not understood, to be reported.
    Unknown(String),
    /// `key <name>`: a key press (F1, ESC, UP, W, ...); `key -<name>` lets it go.
    Key(String),
    /// `pad <name>`: a controller button press (A, START, UP, ...).
    Pad(String),
    /// `paste <s>`: as if `s` were pasted into the Saves page's code.
    Paste(String),
    /// `text <s>`: typed into the Saves page's code.
    Text(String),
    /// `shot <path>`: a screenshot of the next frame.
    Shot(String),
    /// `burst <n> <dir>`: the next `n` frames.
    Burst(i32, String),
    /// `dialog <type, hex> <text>`: a message dialog as a title opens one.
    Dialog(u32, String),
    /// `hold <ms> <key>` for a key (SDL scancode name): the window looks the name up.
    Hold(i32, String),
    /// `click <x> <y>`: the mouse there, its left button pressed and let go.
    Click(i32, i32),
    /// `touch <x> <y>`: a finger there and gone, in thousandths of the window.
    Touch(i32, i32),
}

/// C `atoi`: leading spaces, a sign and digits; 0 for none.
fn atoi(s: &str) -> i32 {
    let s = s.trim_start();
    let (neg, rest) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let digits = rest.bytes().take_while(u8::is_ascii_digit);
    let v = digits.fold(0i64, |v, d| {
        (v * 10 + i64::from(d - b'0')).min(i64::from(i32::MAX) + 1)
    });
    i32::try_from(if neg { -v } else { v }).unwrap_or(i32::MAX)
}

/// The `APH_UI_FILE` script's next line for the window to carry out, if one is due now.
#[must_use]
pub fn script_next() -> Option<Script> {
    static PATH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let path = PATH
        .get_or_init(|| std::env::var("APH_UI_FILE").ok().filter(|p| !p.is_empty()))
        .as_deref()?;
    parse(&next_line(path, std::time::Instant::now())?).0
}

/// What one script line does: a [`Script`] for the window, or `None` when this module did
/// it (`mouse`, `hold` of a mouse button), it was `wait` (`Some(ms)` in the second field) or
/// blank. A line it does not understand is [`Script::Unknown`].
#[must_use]
pub fn parse(line: &str) -> (Option<Script>, Option<u64>) {
    let line = line.trim_end_matches(['\r', '\n']).trim_start();
    let (cmd, arg) = line.split_once([' ', '\t']).unwrap_or((line, ""));
    let arg = arg.trim_start();
    let not = || (Some(Script::Unknown(line.into())), None);
    let s = match cmd {
        "key" => Script::Key(arg.into()),
        "pad" => Script::Pad(arg.into()),
        "paste" => Script::Paste(arg.into()),
        "text" => Script::Text(arg.into()),
        // The rest of the line: a path may hold spaces (`C:\Users\A B\shot.png`).
        "shot" => Script::Shot(arg.trim_end().into()),
        "burst" => {
            let mut w = arg.split_whitespace();
            match (w.next().map(atoi), w.next()) {
                (Some(n), Some(dir)) => Script::Burst(n, dir.into()),
                _ => return not(),
            }
        }
        "dialog" => {
            let (ty, text) = arg.split_once(char::is_whitespace).unwrap_or((arg, ""));
            let ty = ty.trim_start_matches("0x").trim_start_matches("0X");
            let Ok(ty) = u32::from_str_radix(ty, 16) else {
                return not();
            };
            Script::Dialog(ty, text.trim_start().into())
        }
        "click" | "touch" => {
            let mut at = arg.split_whitespace().map(atoi);
            let (x, y) = (at.next().unwrap_or(0), at.next().unwrap_or(0));
            if cmd == "click" {
                Script::Click(x, y)
            } else {
                Script::Touch(x, y)
            }
        }
        "hold" => {
            let Some((ms, name)) = arg.split_once(char::is_whitespace) else {
                return not();
            };
            let (ms, name) = (atoi(ms), name.trim());
            let b = name.as_bytes();
            if b.len() == 6
                && b[..5].eq_ignore_ascii_case(b"mouse")
                && (b'1'..=b'5').contains(&b[5])
            {
                hold(MOUSE_KEY + i32::from(b[5] - b'0'), ms);
                return (None, None);
            }
            Script::Hold(ms, name.into())
        }
        "mouse" => {
            let mut w = arg.split_whitespace();
            if let (Some(x), Some(y)) = (w.next(), w.next()) {
                motion(atoi(x), atoi(y), true);
                return (None, None);
            }
            return not();
        }
        "wait" => return (None, Some(u64::try_from(atoi(arg)).unwrap_or(0))),
        "" => return (None, None),
        _ => return not(),
    };
    (Some(s), None)
}

/// The script file's next line, taken out of the file (the rest is written back), at most
/// every 50 ms and not before a `wait` ends. `None` with no script or nothing to do now.
fn next_line(path: &str, now: Instant) -> Option<String> {
    static NEXT: Mutex<Option<Instant>> = Mutex::new(None);
    let mut next = NEXT.lock().unwrap_or_else(PoisonError::into_inner);
    if next.is_some_and(|n| now < n) {
        return None;
    }
    *next = Some(now + Duration::from_millis(50));
    let text = std::fs::read(path).ok()?;
    let end = text
        .iter()
        .position(|&c| c == b'\n')
        .map_or(text.len(), |i| i + 1);
    let first = String::from_utf8_lossy(&text[..end]).into_owned();
    if first.is_empty() {
        return None;
    }
    let _ = std::fs::write(path, &text[end..]);
    let (_, wait) = parse_peek(&first);
    if let Some(ms) = wait {
        *next = Some(now + Duration::from_millis(ms));
    }
    Some(first)
}

fn parse_peek(line: &str) -> (Option<()>, Option<u64>) {
    let l = line.trim_start();
    l.strip_prefix("wait")
        .filter(|r| r.is_empty() || r.starts_with(char::is_whitespace))
        .map_or((None, None), |r| {
            (None, Some(u64::try_from(atoi(r.trim())).unwrap_or(0)))
        })
}

/// The C interface (`libs/video/rsx_host_ui.c`, `libs/input/cellPad.c`).
pub mod ffi {
    use super::{Capture, Report, c_int};

    /// `rsx_mcap_t ph_mcap(void)`: the capture asked for and in force.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_mcap() -> Capture {
        super::capture()
    }

    /// `int ph_mcap_request(int on, int captured)`: [`super::request`]; 1 when newly asked for.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_mcap_request(on: c_int, captured: c_int) -> c_int {
        c_int::from(super::request(on != 0, captured != 0))
    }

    /// `int ph_mcap_report(int granted, int wanted)`: [`super::report`]: 1 began, 0 held, -1
    /// release.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_mcap_report(granted: c_int, wanted: c_int) -> c_int {
        match super::report(granted != 0, wanted != 0) {
            Report::Began => 1,
            Report::Held => 0,
            Report::Release => -1,
        }
    }

    /// `void ph_input_motion(int dx, int dy)`: captured mouse motion.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_input_motion(dx: c_int, dy: c_int) {
        super::motion(dx, dy, false);
    }

    /// `void ph_input_wheel(int y)`: captured wheel motion.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_input_wheel(y: c_int) {
        super::wheel(y);
    }

    /// `void ph_input_button(int button, int down)`: a captured mouse button (1-5).
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_input_button(button: c_int, down: c_int) {
        super::button(button, down != 0);
    }

    /// `void ph_input_hold(int key, int ms)`: the test hook holds `key`.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_input_hold(key: c_int, ms: c_int) {
        super::hold(key, ms);
    }

    /// `int ph_input_pad_repeat(int button, int which)`: [`super::pad_repeat`].
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_input_pad_repeat(button: c_int, which: c_int) -> c_int {
        c_int::from(super::pad_repeat(button, which))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn script_lines_as_the_c_read_them() {
        assert_eq!(parse("key F1\n").0, Some(Script::Key("F1".into())));
        assert_eq!(parse("pad START\r\n").0, Some(Script::Pad("START".into())));
        assert_eq!(
            parse("text ab cd").0,
            Some(Script::Text("ab cd".into())),
            "the rest of the line"
        );
        assert_eq!(
            parse("burst 5 /tmp/b x").0,
            Some(Script::Burst(5, "/tmp/b".into()))
        );
        assert_eq!(
            parse("dialog 1a2 Save failed").0,
            Some(Script::Dialog(0x1a2, "Save failed".into()))
        );
        assert_eq!(parse("hold 300 W").0, Some(Script::Hold(300, "W".into())));
        assert_eq!(parse("click 40 7").0, Some(Script::Click(40, 7)));
        assert_eq!(parse("touch 500 250").0, Some(Script::Touch(500, 250)));
        assert_eq!(parse("wait 250"), (None, Some(250)));
        for bad in ["bogus 1", "burst 5", "dialog zz x", "hold 300", "mouse 4"] {
            assert_eq!(parse(bad).0, Some(Script::Unknown(bad.into())));
        }
        assert_eq!(parse(" \r\n"), (None, None), "a blank line is no mistake");
        assert_eq!(
            parse("shot C:\\Users\\A B\\out.png\r\n").0,
            Some(Script::Shot("C:\\Users\\A B\\out.png".into()))
        );
        // Six bytes, not "mouse" plus a digit: no slice through the UTF-8.
        assert_eq!(
            parse("hold 100 ééé").0,
            Some(Script::Hold(100, "ééé".into()))
        );
        assert_eq!(parse_peek("wait 40\n").1, Some(40));
        assert_eq!(parse_peek("waits").1, None);
    }

    #[test]
    fn a_long_script_keeps_its_end() {
        let path = std::env::temp_dir().join(format!("ui-script-{}", std::process::id()));
        let rest = "key DOWN\n".repeat(2000) + "key ESC\n";
        std::fs::write(&path, format!("key F1\n{rest}")).unwrap();
        let first = next_line(path.to_str().unwrap(), Instant::now());
        let left = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(first.as_deref(), Some("key F1\n"));
        assert!(left == rest, "{} of {} bytes left", left.len(), rest.len());
    }

    #[test]
    fn mouse_and_test_keys() {
        assert!(request(true, true), "desktop: newly captured");
        motion(3, -2, false);
        wheel(1);
        button(1, true);
        button(1, false);
        button(9, true);
        assert_eq!(
            take(),
            (3, -2, 1, 1, !ASYNC_GRANT),
            "a press counts once if released"
        );
        assert_eq!(take(), (0, 0, 0, 0, !ASYNC_GRANT));
        let _ = request(false, false);
        assert_eq!(parse("hold 500 mouse2").0, None, "mouse buttons held here");
        assert!(test_key(MOUSE_KEY + 2) && test_key(-1) && !test_key(4));
        hold(4, 1);
        std::thread::sleep(Duration::from_millis(5));
        assert!(!test_key(4), "expired");
        assert!(!pad_repeat(0, 1));
        assert!(pad_repeat(0, 1), "within 120 ms");
        assert!(!pad_repeat(40, 1), "out of range is never a repeat");
    }
}
