//! Photo mode's input: keys, mouse, a finger and the pad.
//!
//! WASD or the left stick flies, E and Q or the triggers go up and down, the right stick or the
//! mouse with its right button held looks, the wheel zooms. The arrows or the d-pad choose and
//! change a row and repeat while held; Tab or L1 and R1 turn the page. On a touch screen a drag
//! on the picture's left half flies and one on its right half looks.

use std::time::{Duration, Instant};

use perihelion_photo::{Move, Photo, Row};

use super::{PANEL, State, close, draw::Hit, with};
use crate::host_ui::TOUCH_UI;
use crate::host_ui::sdl::{BUTTON_RIGHT, Event, TOUCH_MOUSE, ev, key, pad, win_ev};
use std::sync::atomic::Ordering;

/// Radians a window point of mouse or finger travel turns.
const MOUSE_TURN: f32 = 0.0025;
const FINGER_TURN: f32 = 0.006;
/// A held direction repeats after this, then this often.
const REPEAT_AFTER: Duration = Duration::from_millis(350);
const REPEAT_EVERY: Duration = Duration::from_millis(60);
const DEADZONE: f32 = 0.15;

/// The flying keys, a bit each.
mod fly {
    pub const FORWARD: u8 = 1;
    pub const BACK: u8 = 2;
    pub const LEFT: u8 = 4;
    pub const RIGHT: u8 = 8;
    pub const UP: u8 = 16;
    pub const DOWN: u8 = 32;
}

/// A finger dragging on the picture.
#[derive(Clone, Copy, Debug)]
struct Drag {
    from: (i32, i32),
    at: (i32, i32),
    flies: bool,
}

/// What is held down now.
#[derive(Debug, Default)]
pub struct Held {
    keys: u8,
    /// Left x, left y, right x, right y, left trigger, right trigger.
    axes: [f32; 6],
    fast: bool,
    slow: bool,
    mouse_look: bool,
    drag: Option<Drag>,
    look: [f32; 2],
    /// A row held to repeat: which way, since when, and when it last stepped.
    row: Option<(i32, Instant, Instant)>,
}

fn stick(v: f32) -> f32 {
    let m = v.abs();
    if m < DEADZONE {
        0.0
    } else {
        ((m - DEADZONE) / (1.0 - DEADZONE)).min(1.0).copysign(v)
    }
}

impl Held {
    /// This frame's camera movement; mouse and finger travel is used up.
    pub fn take_move(&mut self) -> Move {
        let key = |plus: u8, minus: u8| {
            f32::from(i8::from(self.keys & plus != 0) - i8::from(self.keys & minus != 0))
        };
        let a = self.axes;
        let mut m = Move {
            forward: key(fly::FORWARD, fly::BACK) - stick(a[1]),
            right: key(fly::RIGHT, fly::LEFT) + stick(a[0]),
            up: key(fly::UP, fly::DOWN) + a[5].max(0.0) - a[4].max(0.0),
            yaw: stick(a[2]),
            pitch: -stick(a[3]),
            look: std::mem::take(&mut self.look),
            fast: self.fast,
            slow: self.slow,
        };
        if let Some(d) = self.drag.filter(|d| d.flies) {
            #[allow(clippy::cast_precision_loss, reason = "window points")]
            let (dx, dy) = ((d.at.0 - d.from.0) as f32, (d.at.1 - d.from.1) as f32);
            m.right += (dx / 80.0).clamp(-1.0, 1.0);
            m.forward -= (dy / 80.0).clamp(-1.0, 1.0);
        }
        m
    }

    /// Each drawn frame: a held left or right steps its row again.
    pub fn repeat(&mut self, p: &mut Photo, now: Instant) {
        if let Some((dir, since, last)) = &mut self.row
            && now.duration_since(*since) >= REPEAT_AFTER
            && now.duration_since(*last) >= REPEAT_EVERY
        {
            *last = now;
            p.step(p.current(), *dir);
        }
    }

    fn fly_key(&mut self, k: i32, down: bool) -> bool {
        let bit = match k {
            key::W => fly::FORWARD,
            key::S => fly::BACK,
            key::A => fly::LEFT,
            key::D => fly::RIGHT,
            key::E => fly::UP,
            key::Q => fly::DOWN,
            _ => return false,
        };
        if down {
            self.keys |= bit;
        } else {
            self.keys &= !bit;
        }
        true
    }
}

/// What a key, a button or a tap does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Row(i32),
    /// Left or right, and whether it repeats while held.
    Step(i32, bool),
    Page(i32),
    Picture,
    /// One frame of the paused world.
    Advance,
    HomeCamera,
    ResetPage,
    Panel,
    Close,
}

fn key_act(k: i32, shift: bool) -> Option<Act> {
    Some(match k {
        key::UP => Act::Row(-1),
        key::DOWN => Act::Row(1),
        key::LEFT => Act::Step(-1, false), // the keyboard repeats by itself
        key::RIGHT => Act::Step(1, false),
        key::TAB => Act::Page(if shift { -1 } else { 1 }),
        key::PAGEUP => Act::Page(-1),
        key::PAGEDOWN => Act::Page(1),
        key::P | key::F12 | key::RETURN | key::KP_ENTER => Act::Picture,
        key::N => Act::Advance,
        key::R => Act::HomeCamera,
        key::BACKSPACE | key::DELETE => Act::ResetPage,
        key::H => Act::Panel,
        key::ESCAPE | key::F2 | key::AC_BACK => Act::Close,
        _ => return None,
    })
}

const fn pad_act(b: u8) -> Option<Act> {
    Some(match b {
        pad::UP => Act::Row(-1),
        pad::DOWN => Act::Row(1),
        pad::LEFT => Act::Step(-1, true),
        pad::RIGHT => Act::Step(1, true),
        pad::LEFTSHOULDER => Act::Page(-1),
        pad::RIGHTSHOULDER => Act::Page(1),
        pad::X => Act::Picture,
        pad::A => Act::Advance,
        pad::RIGHTSTICK => Act::HomeCamera,
        pad::START => Act::ResetPage,
        pad::Y => Act::Panel,
        pad::B => Act::Close,
        _ => return None,
    })
}

/// Does `a`; everything but the panel's rows works with the panel hidden.
pub fn act(a: Act) {
    match a {
        Act::Close => return close(),
        Act::Panel => {
            PANEL.fetch_xor(true, Ordering::Relaxed);
            return;
        }
        _ => {}
    }
    with(|s| apply(s, a, PANEL.load(Ordering::Relaxed)));
}

fn apply(s: &mut State, a: Act, panel: bool) {
    let p = &mut s.photo;
    match a {
        Act::Row(d) if panel => p.move_cursor(d),
        Act::Step(d, held) if panel => {
            let row = p.current();
            p.step(row, d);
            if held {
                let now = Instant::now();
                s.input.row = Some((d, now, now));
            }
        }
        Act::Page(d) if panel => p.turn_page(d),
        Act::ResetPage if panel => {
            p.reset_page();
            if p.page.rows().contains(&Row::Fov) && s.camera.is_some() {
                p.fov = s.game_fov.clamp(20.0, 120.0);
            }
        }
        Act::Picture => s.shutter = true,
        Act::Advance => s.step = true,
        Act::HomeCamera => {
            if let Some(c) = &mut s.camera {
                c.reset();
                p.fov = s.game_fov.clamp(20.0, 120.0);
                p.roll = 0.0;
            }
        }
        _ => {}
    }
}

/// An event while photo mode is open: true when it was used.
pub fn event(e: &Event) -> bool {
    match e.kind() {
        ev::KEYDOWN => key_down(e),
        ev::WINDOW => {
            if e.window_event() == win_ev::FOCUS_LOST {
                with(|s| s.input = Held::default()); // their releases go elsewhere
            }
            false
        }
        ev::KEYUP => {
            with(|s| {
                s.input.fly_key(e.key(), false);
                modifiers(s, e);
            });
            true
        }
        ev::PADBUTTONDOWN => {
            let b = e.pad_button();
            if b == pad::LEFTSTICK {
                with(|s| s.input.fast = true);
                return true;
            }
            pad_act(b).is_some_and(|a| {
                act(a);
                true
            })
        }
        ev::PADBUTTONUP => {
            with(|s| match e.pad_button() {
                pad::LEFTSTICK => s.input.fast = false,
                pad::LEFT | pad::RIGHT => s.input.row = None,
                _ => {}
            });
            true
        }
        ev::PADAXIS => {
            if let i @ pad::AXIS_LEFTX..=pad::AXIS_RT = e.pad_button() {
                with(|s| s.input.axes[usize::from(i)] = f32::from(e.axis_value()) / 32767.0);
            }
            true
        }
        ev::MOUSEMOTION | ev::MOUSEBUTTONDOWN | ev::MOUSEBUTTONUP => {
            pointer(e);
            true
        }
        ev::MOUSEWHEEL => {
            // Up zooms in.
            let y = e.wheel_y();
            with(|s| {
                (0..y.unsigned_abs().min(8)).for_each(|_| s.photo.step(Row::Fov, -2 * y.signum()));
            });
            true
        }
        _ => false,
    }
}

fn modifiers(s: &mut State, e: &Event) {
    s.input.fast = e.key_mod() & key::MOD_SHIFT != 0;
    s.input.slow = e.key_mod() & key::MOD_CTRL != 0;
}

fn key_down(e: &Event) -> bool {
    let k = e.key();
    if k == key::F1 {
        return false; // the Settings menu, which closes photo mode
    }
    let flew = with(|s| {
        modifiers(s, e);
        s.input.fly_key(k, true)
    });
    if flew == Some(true) {
        return true;
    }
    if let Some(a) = key_act(k, e.key_mod() & key::MOD_SHIFT != 0) {
        let repeats = matches!(a, Act::Row(_) | Act::Step(..) | Act::Advance);
        if repeats || !e.key_repeat() {
            act(a);
        }
    }
    true
}

/// The mouse, or a finger SDL mirrors as one.
fn pointer(e: &Event) {
    let finger = e.mouse_which() == TOUCH_MOUSE;
    match e.kind() {
        ev::MOUSEMOTION => {
            #[allow(clippy::cast_precision_loss, reason = "window points")]
            let (dx, dy) = (e.mouse_rel().0 as f32, e.mouse_rel().1 as f32);
            with(|s| {
                let turn = if s.input.mouse_look {
                    MOUSE_TURN
                } else if let Some(d) = &mut s.input.drag {
                    d.at = e.mouse_xy();
                    if d.flies {
                        return;
                    }
                    FINGER_TURN
                } else {
                    return;
                };
                s.input.look[0] += dx * turn;
                s.input.look[1] -= dy * turn;
            });
        }
        ev::MOUSEBUTTONUP => {
            with(|s| {
                if finger {
                    // A tap brings a hidden panel back.
                    if let Some(d) = s.input.drag.take()
                        && (d.at.0 - d.from.0).abs().max((d.at.1 - d.from.1).abs()) < 12
                    {
                        PANEL.store(true, Ordering::Relaxed);
                    }
                } else if e.mouse_button() == BUTTON_RIGHT {
                    s.input.mouse_look = false;
                }
            });
        }
        _ => {
            if !finger && e.mouse_button() == BUTTON_RIGHT {
                with(|s| s.input.mouse_look = true);
                return;
            }
            let at = e.mouse_xy();
            match super::draw::hit(at) {
                Some(Hit::Act(a)) => act(a),
                Some(Hit::Page(p)) => {
                    with(|s| {
                        s.photo.page = p;
                        s.photo.row = 0;
                    });
                }
                Some(Hit::Row(i, dir)) => {
                    with(|s| {
                        s.photo.row = i;
                        let row = s.photo.current();
                        s.photo.step(row, dir);
                    });
                }
                Some(Hit::Panel) => {}
                None if finger && TOUCH_UI => {
                    let flies = super::draw::left_half(at);
                    with(|s| {
                        s.input.drag = Some(Drag {
                            from: at,
                            at,
                            flies,
                        });
                    });
                }
                // With the panel hidden there is no Show button: a click brings it back.
                None if !PANEL.load(Ordering::Relaxed) => PANEL.store(true, Ordering::Relaxed),
                None => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_and_sticks_mix_into_one_move() {
        let mut h = Held::default();
        assert!(h.fly_key(key::W, true) && h.fly_key(key::D, true));
        h.axes[4] = 1.0; // the left trigger: down
        h.axes[3] = -1.0; // the right stick up: look up
        h.look = [0.5, 0.0];
        let m = h.take_move();
        assert!(m.forward > 0.9 && m.right > 0.9 && m.up < -0.9 && m.pitch > 0.9);
        assert!((m.look[0] - 0.5).abs() < 1e-6);
        assert!(
            h.take_move().look[0].abs() < 1e-6,
            "mouse travel is used once"
        );
        h.fly_key(key::W, false);
        assert!(h.take_move().forward.abs() < 1e-6);
        assert!(!h.fly_key(key::P, true));
    }

    #[test]
    fn a_resting_stick_is_still() {
        assert!(stick(0.1).abs() < 1e-6 && stick(-0.1).abs() < 1e-6);
        assert!((stick(1.0) - 1.0).abs() < 1e-6 && (stick(-1.0) + 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_held_row_waits_then_repeats() {
        let (mut h, mut p) = (Held::default(), Photo::default());
        let t = Instant::now();
        h.row = Some((1, t, t));
        let ms = Duration::from_millis;
        let fov = p.fov;
        h.repeat(&mut p, t + ms(200));
        assert!((p.fov - fov).abs() < 1e-6, "not yet");
        h.repeat(&mut p, t + ms(360));
        h.repeat(&mut p, t + ms(380));
        assert!((p.fov - fov - 1.0).abs() < 1e-6, "once, then again later");
        h.repeat(&mut p, t + ms(430));
        assert!((p.fov - fov - 2.0).abs() < 1e-6);
    }

    #[test]
    fn every_action_has_a_key_and_a_button() {
        let keys = [
            key::UP,
            key::RIGHT,
            key::TAB,
            key::P,
            key::N,
            key::R,
            key::BACKSPACE,
            key::H,
            key::ESCAPE,
        ];
        let buttons = [
            pad::UP,
            pad::RIGHT,
            pad::RIGHTSHOULDER,
            pad::X,
            pad::A,
            pad::RIGHTSTICK,
            pad::START,
            pad::Y,
            pad::B,
        ];
        for (k, b) in keys.into_iter().zip(buttons) {
            let (k, b) = (key_act(k, false).unwrap(), pad_act(b).unwrap());
            assert_eq!(std::mem::discriminant(&k), std::mem::discriminant(&b));
        }
    }
}
