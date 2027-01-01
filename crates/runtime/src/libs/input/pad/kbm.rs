//! Keyboard and mouse on port 0, alongside a controller: whichever moves wins per stick, and
//! buttons add up.
//!
//! Bindings are the game's buttons by name, `APH_BIND_<BUTTON>=<keys>` in settings.txt: SDL key
//! names ("W", "Space", "Left Shift"), Mouse1-Mouse5, WheelUp / WheelDown, several separated by
//! commas, "none" for nothing. Besides the pad's buttons there are the stick directions
//! (`LS_*`, and `RS_*` for camera keys), `WALK` (the left stick at half) and the quick select
//! keys `QS_1`-`QS_8`, `QS_PREV`, `QS_NEXT`, `QS_PREV_RING`, `QS_NEXT_RING`, which act only
//! while the ring is open. The mouse turns the cameras once captured (a click in the window).
//! On / off, mouse speed and invert are in Settings > Controls; `PAD_NO_KEYBOARD=1` turns it
//! off for the run.

use super::host::Host;
use super::{Port, ctrl};
use crate::host_options::HostOptions;
use std::f32::consts::PI;
use std::sync::atomic::Ordering;

/// [`TABLE`]'s slots; the ones the poll names, the rest for the order.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
#[allow(dead_code, reason = "slots reached by index through TABLE")]
enum K {
    Cross,
    Circle,
    Square,
    Triangle,
    L1,
    R1,
    L2,
    R2,
    L3,
    R3,
    Start,
    Select,
    Up,
    Down,
    Left,
    Right,
    LsUp,
    LsDown,
    LsLeft,
    LsRight,
    RsUp,
    RsDown,
    RsLeft,
    RsRight,
    Walk,
    Qs1,
    QsPrev = 33,
    QsNext = 34,
    QsPrevRing = 35,
    QsNextRing = 36,
}
const N: usize = 37;

/// Name, pad button (0: none), default keys.
const TABLE: [(&str, u16, &str); N] = [
    ("CROSS", ctrl::CROSS, "Space,Return"),
    ("CIRCLE", ctrl::CIRCLE, "E,Backspace"),
    ("SQUARE", ctrl::SQUARE, "F"),
    ("TRIANGLE", ctrl::TRIANGLE, "Q"),
    ("L1", ctrl::L1, "Left Ctrl"),
    ("R1", ctrl::R1, "Mouse1"),
    ("L2", ctrl::L2, "Mouse3"),
    ("R2", ctrl::R2, "Right Shift"),
    ("L3", ctrl::L3, "Left Shift,V"),
    ("R3", ctrl::R3, "Mouse2,B"),
    ("START", ctrl::START, "Escape,P"),
    ("SELECT", ctrl::SELECT, "Tab,M"),
    ("UP", ctrl::UP, "Up,1"),
    ("DOWN", ctrl::DOWN, "Down,3"),
    ("LEFT", ctrl::LEFT, "Left,4"),
    ("RIGHT", ctrl::RIGHT, "Right,2"),
    ("LS_UP", 0, "W"),
    ("LS_DOWN", 0, "S"),
    ("LS_LEFT", 0, "A"),
    ("LS_RIGHT", 0, "D"),
    ("RS_UP", 0, "I"),
    ("RS_DOWN", 0, "K"),
    ("RS_LEFT", 0, "J"),
    ("RS_RIGHT", 0, "L"),
    ("WALK", 0, "Left Alt"),
    ("QS_1", 0, "1"),
    ("QS_2", 0, "2"),
    ("QS_3", 0, "3"),
    ("QS_4", 0, "4"),
    ("QS_5", 0, "5"),
    ("QS_6", 0, "6"),
    ("QS_7", 0, "7"),
    ("QS_8", 0, "8"),
    ("QS_PREV", 0, "Z"),
    ("QS_NEXT", 0, "X"),
    ("QS_PREV_RING", 0, "R"),
    ("QS_NEXT_RING", 0, "T"),
];
const MAX_KEYS: usize = 4;
/// Inputs: a scancode (< 512), 512 + mouse button 1-5, 520 wheel up, 521 wheel down.
const INPUTS: usize = 522;
const MOUSE: usize = 512;
const WHEEL_UP: usize = 520;
const WHEEL_DOWN: usize = 521;
const SCANCODE_COMMA: usize = 54;
/// The ring opens once TRIANGLE has been held this long.
pub const RING_MS: u64 = 150;

/// The keys the game's button `name` has until the player picks others.
pub fn default_keys(name: &str) -> Option<&'static str> {
    TABLE.iter().find(|t| t.0 == name).map(|t| t.2)
}

/// The bindings, read at the first poll and when the menu changes one.
pub struct Binds {
    keys: [[Option<u16>; MAX_KEYS]; N],
    /// The input is a quick select key: it presses nothing else while the ring is open.
    is_qs: Box<[bool; INPUTS]>,
}

/// A list's entries. Settings from before "Comma" wrote the comma key as itself: an entry
/// that starts with "," followed by another "," or the end is that key.
pub fn entries(list: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = list;
    while !rest.is_empty() && out.len() < MAX_KEYS * 4 {
        let b = rest.as_bytes();
        let skip = usize::from(b[0] == b',' && (b.len() == 1 || b[1] == b','));
        let cut = rest[skip..].find(',').map(|i| i + skip);
        let (tok, next) = cut.map_or((rest, ""), |c| (&rest[..c], &rest[c + 1..]));
        out.push(tok.trim_matches(' '));
        rest = next;
    }
    out
}

impl Binds {
    /// From `var(name)` (`APH_BIND_<NAME>`), naming keys with `scancode` (SDL's, 0 unknown).
    pub fn parse(
        var: impl Fn(&str) -> Option<String>,
        scancode: impl Fn(&str) -> i32,
        mut log: impl FnMut(String),
    ) -> Self {
        let mut b = Self {
            keys: [[None; MAX_KEYS]; N],
            is_qs: Box::new([false; INPUTS]),
        };
        let parse = |t: &str| -> Option<usize> {
            let lower = t.to_ascii_lowercase();
            if lower == "none" || t.is_empty() {
                return None;
            }
            if lower.len() == 6
                && lower.starts_with("mouse")
                && (b'1'..=b'5').contains(&lower.as_bytes()[5])
            {
                return Some(MOUSE + usize::from(lower.as_bytes()[5] - b'0'));
            }
            match lower.as_str() {
                "wheelup" => return Some(WHEEL_UP),
                "wheeldown" => return Some(WHEEL_DOWN),
                "comma" | "," => return Some(SCANCODE_COMMA),
                _ => {}
            }
            usize::try_from(scancode(t))
                .ok()
                .filter(|&s| s != 0 && s < MOUSE)
        };
        for (k, &(name, _, def)) in TABLE.iter().enumerate() {
            let env = format!("APH_BIND_{name}");
            let list = var(&env).filter(|v| !v.is_empty());
            let mut n = 0;
            for t in entries(list.as_deref().unwrap_or(def)) {
                if n == MAX_KEYS {
                    break;
                }
                if t.is_empty() {
                    continue;
                }
                if let Some(key) = parse(t) {
                    b.keys[k][n] = u16::try_from(key).ok();
                    n += 1;
                    if k >= K::Qs1 as usize {
                        b.is_qs[key] = true;
                    }
                } else if !t.eq_ignore_ascii_case("none") {
                    log(format!("[cellPad] {env}: unknown key \"{t}\""));
                }
            }
        }
        b
    }
}

/// The keyboard and mouse poll's state between polls.
pub struct Kbm {
    pub binds: Binds,
    /// The menu's changes to the bindings that `binds` has.
    pub changes: u32,
    /// Allowed this run (`PAD_NO_KEYBOARD`).
    pub on: bool,
    /// When TRIANGLE went down (0: up).
    qs_t0: u64,
    /// The quick select pointer, -1..1 each way (+y down).
    q: [f32; 2],
    qs_was: [bool; N],
    wheel_until: u64,
    wheel_dir: i32,
}

impl Kbm {
    pub fn new(binds: Binds, on: bool) -> Self {
        Self {
            binds,
            changes: 0,
            on,
            qs_t0: 0,
            q: [0.0; 2],
            qs_was: [false; N],
            wheel_until: 0,
            wheel_dir: 0,
        }
    }

    /// Touch camera motion with keyboard and mouse off: the same feed, touch as the mouse.
    fn touch_look(h: &dyn Host, p: &mut Port, dx: i32, dy: i32, o: &HostOptions) {
        #[allow(clippy::cast_precision_loss, reason = "a percentage")]
        let push = h.mouse_feed(
            h.perf_ns(),
            dx,
            dy,
            true,
            o.mouse_sens as f32,
            o.mouse_invert != 0,
            true,
        );
        if push[0] != 0.0 || push[1] != 0.0 {
            p.analog[0] = h.stick_byte(0.0, push[0]);
            p.analog[1] = h.stick_byte(0.0, push[1]);
        }
    }

    /// Port 0 from the keyboard and mouse, after the controllers. `ignore_real`: only the test
    /// hook's keys count. Returns true when keys or the mouse were used (the prompts then show
    /// keycaps).
    #[allow(clippy::too_many_lines, reason = "one pass over port 0, in order")]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "stick bytes from floats, as the C did"
    )]
    pub fn poll(&mut self, h: &dyn Host, p: &mut Port, o: &HostOptions, ignore_real: bool) -> bool {
        let kbm = self.on && o.kbm != 0;
        crate::host_ui::g_aph_kbm_on.store(i32::from(kbm && !ignore_real), Ordering::Relaxed);
        // Offscreen test runs read the test hook's script here, as the window's loop would.
        let video = h.video();
        if !video && ignore_real {
            h.poll_script();
        }
        // Camera swipes on the touch controls are mouse motion, and touch is a captured mouse.
        let touch = if ignore_real { None } else { h.touch_look() };
        let (tdx, tdy) = touch.unwrap_or((0, 0));
        if !kbm || (!video && !ignore_real) {
            if touch.is_some() {
                Self::touch_look(h, p, tdx, tdy, o);
            }
            return false;
        }
        let (mut dx, mut dy, wheel, mb, mut captured) = h.mouse_take();
        if touch.is_some() {
            dx += tdx;
            dy += tdy;
            captured = true;
        }
        // A wheel step comes in one poll and the game reads the pad more than once a frame:
        // the step holds for 60 ms, for a bound WheelUp / WheelDown as for the ring's L1 / R1.
        let now = h.now_ms();
        if wheel != 0 {
            self.wheel_dir = if wheel > 0 { 1 } else { -1 };
            self.wheel_until = now + 60;
        }
        let wh = if now < self.wheel_until {
            self.wheel_dir
        } else {
            0
        };
        // Keys only while the game's window has the keyboard.
        let keys = !ignore_real && h.keyboard_focus();
        let test = h.test_key(-1);
        let mut held = [false; N];
        let mut held_open = [false; N];
        if keys || test {
            for k in 0..N {
                for key in self.binds.keys[k].iter().map_while(|&k| k) {
                    let key = usize::from(key);
                    let mut by_key = false;
                    if test && h.test_key(i32::try_from(key).unwrap_or(-1)) {
                        held[k] = true;
                        by_key = true;
                    } else if key < MOUSE {
                        if keys && h.key(key) {
                            held[k] = true;
                            by_key = true;
                        }
                    } else if key < WHEEL_UP {
                        if mb & (1 << (key - MOUSE - 1)) != 0 {
                            held[k] = true;
                        }
                    } else if (key == WHEEL_UP && wh > 0) || (key == WHEEL_DOWN && wh < 0) {
                        held[k] = true;
                    }
                    if by_key && !self.binds.is_qs[key] {
                        held_open[k] = true;
                    }
                }
            }
        }
        // With no controller the keyboard is the pad.
        p.connected = true;
        // Quick select by mouse or trackpad: the ring is open while TRIANGLE is held (150 ms);
        // the game picks a slot with the left stick, eight around the ring from the top, and
        // pages rings with its L1 / R1. While it is open the mouse points from the ring's centre
        // (the movement keys still win), left click or wheel up is the ring before, right click
        // or wheel down the one after, and the camera stays still. Keys: QS_1-QS_8 point at a
        // slot, QS_PREV / QS_NEXT step from the slot pointed at, QS_PREV_RING / QS_NEXT_RING are
        // L1 / R1, and a key on these presses nothing else while the ring is open.
        let mut qs_open = false;
        if held[K::Triangle as usize] {
            let now = h.now_ms();
            if self.qs_t0 == 0 {
                self.qs_t0 = now;
            }
            qs_open = now - self.qs_t0 >= RING_MS;
        } else {
            self.qs_t0 = 0;
            self.q = [0.0; 2];
            self.qs_was = [false; N];
        }
        let mut btns = 0u16;
        for (k, &(_, b, _)) in TABLE.iter().enumerate() {
            let on = if qs_open && k != K::Triangle as usize {
                held_open[k]
            } else {
                held[k]
            };
            if b != 0 && on {
                btns |= b;
            }
        }
        if qs_open {
            // A slot key moves the pointer onto that slot; a key held as the ring opens counts.
            let [qx, qy] = self.q;
            let cur = if (qx * qx + qy * qy).sqrt() >= 0.33 {
                ((qx.atan2(-qy) * (4.0 / PI) + 0.5).floor() as i32 + 8) % 8
            } else {
                -1
            };
            let mut slot = -1;
            for k in K::Qs1 as usize..K::Qs1 as usize + 8 {
                if held[k] && !self.qs_was[k] {
                    slot = i32::try_from(k - K::Qs1 as usize).unwrap_or(0);
                }
            }
            if held[K::QsNext as usize] && !self.qs_was[K::QsNext as usize] {
                slot = if cur < 0 { 0 } else { (cur + 1) % 8 };
            }
            if held[K::QsPrev as usize] && !self.qs_was[K::QsPrev as usize] {
                slot = if cur < 0 { 7 } else { (cur + 7) % 8 };
            }
            self.qs_was[K::Qs1 as usize..].copy_from_slice(&held[K::Qs1 as usize..]);
            if slot >= 0 {
                let a = slot as f32 * (PI / 4.0);
                self.q = [a.sin(), -a.cos()];
            }
            if held[K::QsPrevRing as usize] {
                btns |= ctrl::L1;
            }
            if held[K::QsNextRing as usize] {
                btns |= ctrl::R1;
            }
            if mb & 1 != 0 || wh > 0 {
                btns |= ctrl::L1;
            }
            if mb & 4 != 0 || wh < 0 {
                btns |= ctrl::R1;
            }
        } else if o.r1_toggle == 0 {
            // Not with fire as a toggle, where each of these presses would turn it over.
            // A click of fire is one aimed shot from an automatic weapon and a hold is full auto;
            // a Force Touch trackpad's click fires and its force click is the full pull.
            let now = h.now_ms();
            let fire = held[K::R1 as usize];
            let tp = h.trackpad_fire(fire, now);
            let f = if tp >= 0 { tp } else { h.kbm_fire(fire, now) };
            if f == 0 {
                btns &= !ctrl::R1;
            } else if f == 2 {
                btns |= ctrl::R1;
            }
        }
        let sticks = [
            K::LsUp,
            K::LsDown,
            K::LsLeft,
            K::LsRight,
            K::RsUp,
            K::RsDown,
            K::RsLeft,
            K::RsRight,
        ];
        // A touch swipe is not the mouse: playing by touch keeps the pad prompts.
        let used = btns != 0
            || dx != tdx
            || dy != tdy
            || wheel != 0
            || mb != 0
            || sticks.iter().any(|&k| held[k as usize]);
        p.buttons |= btns;
        for (i, &bit) in super::PRESS_BITS.iter().enumerate() {
            if btns & bit != 0 {
                p.press[i] = 255;
            }
        }
        let f = |k: K| f32::from(u8::from(held[k as usize]));
        // Left stick: the movement keys, diagonals as long, WALK at half.
        let (x, y) = (f(K::LsRight) - f(K::LsLeft), f(K::LsDown) - f(K::LsUp));
        if x != 0.0 || y != 0.0 {
            let len = (x * x + y * y).sqrt();
            let m = if held[K::Walk as usize] { 0.5 } else { 1.0 };
            p.analog[2] = (128.0 + 127.0 * m * x / len) as u8;
            p.analog[3] = (128.0 + 127.0 * m * y / len) as u8;
        }
        // The quick select pointer: ~150 px of mouse travel (at the default speed) reaches the
        // ring's edge, and past a third of that the left stick points there.
        let moving = [K::LsUp, K::LsDown, K::LsLeft, K::LsRight]
            .iter()
            .any(|&k| held[k as usize]);
        if qs_open && !moving {
            if captured && (dx != 0 || dy != 0) {
                let k = o.mouse_sens as f32 / 100.0 / 150.0;
                self.q[0] += dx as f32 * k;
                self.q[1] += dy as f32 * k;
                let l = (self.q[0] * self.q[0] + self.q[1] * self.q[1]).sqrt();
                if l > 1.0 {
                    self.q = [self.q[0] / l, self.q[1] / l];
                }
            }
            let l = (self.q[0] * self.q[0] + self.q[1] * self.q[1]).sqrt();
            if l >= 0.33 {
                p.analog[2] = (128.0 + 127.0 * self.q[0] / l) as u8;
                p.analog[3] = (128.0 + 127.0 * self.q[1] / l) as u8;
            }
        }
        // The mouse turns the cameras directly, each move used once; where no hooked camera
        // is active it pushes the right stick instead. Camera keys push the right stick; keys
        // and mouse add up. With the ring open the pointer has the mouse.
        let push = h.mouse_feed(
            h.perf_ns(),
            if qs_open { 0 } else { dx },
            if qs_open { 0 } else { dy },
            captured,
            o.mouse_sens as f32,
            o.mouse_invert != 0,
            !qs_open,
        );
        let (kx, ky) = (f(K::RsRight) - f(K::RsLeft), f(K::RsDown) - f(K::RsUp));
        if kx != 0.0 || ky != 0.0 || push[0] != 0.0 || push[1] != 0.0 {
            p.analog[0] = h.stick_byte(kx, push[0]);
            p.analog[1] = h.stick_byte(ky, push[1]);
        }
        used
    }
}

#[cfg(test)]
mod wheel_tests {
    use super::*;
    use std::sync::atomic::{AtomicI32, AtomicU64};

    /// A window with the keyboard, the mouse scrolled once at `t = 1000`, a clock.
    struct Scroll {
        now: AtomicU64,
        wheel: AtomicI32,
    }

    impl Host for Scroll {
        fn now_ms(&self) -> u64 {
            self.now.load(Ordering::Relaxed)
        }
        fn keyboard_focus(&self) -> bool {
            true
        }
        fn video(&self) -> bool {
            true
        }
        fn mouse_take(&self) -> (i32, i32, i32, u32, bool) {
            (0, 0, self.wheel.swap(0, Ordering::Relaxed), 0, true)
        }
    }

    #[test]
    fn a_bound_wheel_step_holds_for_60_ms() {
        let binds = Binds::parse(
            |n| (n == "APH_BIND_CROSS").then(|| "WheelUp".to_owned()),
            |_| 0,
            |_| {},
        );
        let mut k = Kbm::new(binds, true);
        let h = Scroll {
            now: AtomicU64::new(1000),
            wheel: AtomicI32::new(1),
        };
        let o = HostOptions {
            kbm: 1,
            ..HostOptions::default()
        };
        let cross = |k: &mut Kbm| {
            let mut p = Port::RELEASED;
            k.poll(&h, &mut p, &o, false);
            p.buttons & ctrl::CROSS != 0
        };
        assert!(cross(&mut k), "the poll with the step");
        h.now.store(1040, Ordering::Relaxed);
        assert!(
            cross(&mut k),
            "a later poll inside 60 ms (held one poll before)"
        );
        h.now.store(1061, Ordering::Relaxed);
        assert!(!cross(&mut k));
    }

    /// The left mouse button held on an automatic weapon: one shot, then full auto from 200 ms.
    struct Auto(AtomicU64);

    impl Host for Auto {
        fn now_ms(&self) -> u64 {
            self.0.load(Ordering::Relaxed)
        }
        fn keyboard_focus(&self) -> bool {
            true
        }
        fn video(&self) -> bool {
            true
        }
        fn mouse_take(&self) -> (i32, i32, i32, u32, bool) {
            (0, 0, 0, 1, true)
        }
        fn kbm_fire(&self, _held: bool, now_ms: u64) -> i32 {
            if (1080..1200).contains(&now_ms) { 0 } else { 2 }
        }
    }

    #[test]
    fn fire_as_a_toggle_stays_on_through_a_held_click() {
        let mut k = Kbm::new(Binds::parse(|_| None, |_| 0, |_| {}), true);
        let mut toggles = crate::hold::Toggles::default();
        let h = Auto(AtomicU64::new(1000));
        let o = HostOptions {
            kbm: 1,
            r1_toggle: 1,
            ..HostOptions::default()
        };
        for t in (1000..1600).step_by(20) {
            h.0.store(t, Ordering::Relaxed);
            let mut p = Port::RELEASED;
            k.poll(&h, &mut p, &o, false);
            let mut s = crate::hold::Shoulders {
                buttons: p.buttons,
                held: 0,
                pressure: [0; 4],
            };
            toggles.apply(0b1000, true, &mut s);
            assert_ne!(s.buttons & ctrl::R1, 0, "still firing at {t} ms");
        }
    }
}
