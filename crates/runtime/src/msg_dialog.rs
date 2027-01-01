//! The game's message dialogs on screen (cellMsgDialog).
//!
//! The PS3 draws a message box when a title opens one with `cellMsgDialogOpen2`: an error, a
//! yes/no question, a progress bar. This is the stand-in the host UI draws: the text in a
//! centred panel in the save screen's style, below the notices and the FPS counter at the top,
//! with Yes and No or OK for the player to answer, and the progress bars. It does not block:
//! `libs/system/msg_dialog.rs` opens it from a guest thread, the window's event thread takes the player's
//! answer (pad, keyboard, mouse or a finger), and its `poll` collects it on the
//! title's next sysutil poll, the way the system delivers it.
//!
//! The C side (`libs/video/rsx_host_ui.c`) hands SDL events over as [`Event`] and draws the
//! [`Op`]s [`layout`] returns with its overlay font; everything else is here.
//!
//! Ported from RACiT (HighDrexler/RACiT c8a5ecc, MIT, Copyright (c) 2026 HighDrexler).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

/// The answers, as `CELL_MSGDIALOG_BUTTON_*`.
pub const YES: i32 = 1;
pub const OK: i32 = 1;
pub const NO: i32 = 2;
pub const ESCAPE: i32 = 3;

/// The `CellMsgDialogType` bits the panel reads.
const SE_NORMAL: u32 = 0x0000_0001; // clear: an error message
const BUTTONS: u32 = 0x0000_0030;
const YESNO: u32 = 0x0000_0010;
const NO_CANCEL: u32 = 0x0000_0080; // Circle does not close an OK dialog
const CURSOR_NO: u32 = 0x0000_0100; // the highlight starts on No
const BARS: u32 = 0x0000_F000;
const BAR_DOUBLE: u32 = 0x0000_2000;

const TEXT_MAX: usize = 1024;
const BAR_MSG_MAX: usize = 160;
const LINES_MAX: usize = 24;
/// Bytes in one [`Op`]'s text, its NUL included.
pub const OP_TEXT: usize = 200;

#[derive(Default)]
struct State {
    id: i32,
    next_id: i32,
    kind: u32,
    shown: bool,
    ask: bool,
    yes: bool,
    answer: i32,
    text: String,
    bar: [i32; 2],
    bar_msg: [String; 2],
    /// Its buttons on screen in target pixels (the mouse): x0, x1 each, and the row.
    bx: [(f32, f32); 2],
    by: (f32, f32),
    nb: usize,
    /// The left stick is pushed (x, y): one step per push.
    held: [bool; 2],
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static SHOWN: AtomicBool = AtomicBool::new(false);
static ASKING: AtomicBool = AtomicBool::new(false);

fn state() -> MutexGuard<'static, Option<State>> {
    STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// After every change: the flags the threads that only ask whether a dialog is up read.
fn publish(s: &State) {
    SHOWN.store(s.shown, Ordering::Release);
    ASKING.store(s.shown && s.ask, Ordering::Release);
}

/// A dialog is on screen.
pub fn shown() -> bool {
    SHOWN.load(Ordering::Acquire)
}

/// A dialog on screen waits for the player's answer: it has the input.
pub fn asking() -> bool {
    ASKING.load(Ordering::Acquire)
}

/// Whether the player answers a dialog's buttons on screen, when there is a window to show it
/// in. `MSGDIALOG_ASK=1`: always; `=0`: never (cellMsgDialog's automatic answer). Unset: yes,
/// except in runs nobody is there to answer -- test runs that ignore the controller
/// (`PAD_IGNORE_REAL=1`) and runs that pick the automatic answer with `MSGDIALOG_ANSWER`.
pub fn ask_player_from(ask: Option<&str>, ignore_real: Option<&str>, answer_set: bool) -> bool {
    match ask {
        Some(a) if !a.is_empty() => !a.starts_with('0'),
        _ => !ignore_real.is_some_and(|v| v.starts_with('1')) && !answer_set,
    }
}

pub fn ask_player() -> bool {
    static ASK: OnceLock<bool> = OnceLock::new();
    *ASK.get_or_init(|| {
        let ask = std::env::var("MSGDIALOG_ASK").ok();
        let ign = std::env::var("PAD_IGNORE_REAL").ok();
        ask_player_from(
            ask.as_deref(),
            ign.as_deref(),
            std::env::var_os("MSGDIALOG_ANSWER").is_some(),
        )
    })
}

/// `s` as the overlay's ASCII font can draw it: accents folded, typographic marks to plain
/// ones. `keep_newlines`: line breaks stay, otherwise every control character becomes a space.
pub fn fold_ascii(s: &str, keep_newlines: bool) -> String {
    const LATIN1: [&str; 64] = [
        "A", "A", "A", "A", "A", "A", "AE", "C", "E", "E", "E", "E", "I", "I", "I", "I", "D", "N",
        "O", "O", "O", "O", "O", "x", "O", "U", "U", "U", "U", "Y", "Th", "ss", "a", "a", "a", "a",
        "a", "a", "ae", "c", "e", "e", "e", "e", "i", "i", "i", "i", "d", "n", "o", "o", "o", "o",
        "o", "/", "o", "u", "u", "u", "u", "y", "th", "y",
    ];
    let mut out = String::with_capacity(s.len());
    let mut one = [0u8; 4];
    for c in s.chars() {
        let cp = c as u32;
        let r: &str = match cp {
            32..=126 => c.encode_utf8(&mut one),
            0x0A if keep_newlines => "\n",
            0x0D if keep_newlines => "",
            0..=31 | 0xA0 => " ",
            0xC0..=0xFF => LATIN1[(cp - 0xC0) as usize],
            0x2018 | 0x2019 | 0x201A | 0x2032 | 0xB4 => "'",
            0x201C | 0x201D | 0x201E | 0xAB | 0xBB => "\"",
            0x2013 | 0x2014 | 0x2212 => "-",
            0x2026 => "...",
            0x152 => "OE",
            0x153 => "oe",
            0xA1 | 0xBF | 0xAD => "",
            0x2122 => "(TM)",
            0xAE => "(R)",
            0xA9 => "(C)",
            0xBA | 0xB0 => "o",
            0xAA => "a",
            _ => "?",
        };
        out.push_str(r);
    }
    out
}

/// Text cut to at most `max` bytes, on a character boundary (the text is ASCII after
/// [`fold_ascii`], so every byte is one).
fn cut(mut s: String, max: usize) -> String {
    s.truncate(max);
    s
}

/// Puts a dialog on screen, replacing the one up; `ask`: the player answers its buttons.
/// Returns its id (> 0).
pub fn open(kind: u32, text: &str, ask: bool) -> i32 {
    let id = {
        let mut g = state();
        let s = g.get_or_insert_with(State::default);
        s.next_id = if s.next_id >= i32::MAX - 1 {
            1
        } else {
            s.next_id + 1
        };
        *s = State {
            id: s.next_id,
            next_id: s.next_id,
            kind,
            shown: true,
            ask,
            yes: kind & CURSOR_NO == 0,
            text: cut(fold_ascii(text, true), TEXT_MAX),
            ..State::default()
        };
        publish(s);
        s.id
    };
    let wait = if ask { ", waiting for the player" } else { "" };
    eprintln!("[msg dialog] {id} on screen{wait}");
    id
}

/// The player's answer to dialog `id`, once; `None` while there is none.
pub fn answer(id: i32) -> Option<i32> {
    let mut g = state();
    let s = g.as_mut()?;
    if id == 0 || id != s.id || s.answer == 0 {
        return None;
    }
    Some(std::mem::take(&mut s.answer))
}

/// Takes dialog `id` off the screen; nothing when another one has replaced it.
pub fn close(id: i32) {
    let mine = {
        let mut g = state();
        match g.as_mut() {
            Some(s) if id != 0 && id == s.id => {
                s.id = 0;
                s.shown = false;
                s.ask = false;
                s.answer = 0;
                publish(s);
                true
            }
            _ => false,
        }
    };
    if mine {
        eprintln!("[msg dialog] {id} off screen");
    }
}

/// Progress bar `bar` (0 or 1) of dialog `id`: its percentage, and its message when given.
pub fn progress(id: i32, bar: i32, percent: i32, msg: Option<&str>) {
    let Ok(b) = usize::try_from(bar) else { return };
    if b > 1 {
        return;
    }
    let mut g = state();
    if let Some(s) = g.as_mut().filter(|s| id != 0 && id == s.id) {
        s.bar[b] = percent.clamp(0, 100);
        if let Some(m) = msg {
            s.bar_msg[b] = cut(fold_ascii(m, false), BAR_MSG_MAX - 1);
        }
    }
}

/// An SDL event, as much of it as the dialog reads (`rsx_msg_ev` in `rsx_host_ui.c`).
/// Mouse and finger positions are in target pixels.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Event {
    pub kind: u32,
    pub key: i32,
    pub keymod: u16,
    pub repeat: u8,
    /// A controller button, or a mouse button.
    pub button: u8,
    pub axis: u8,
    pub value: i16,
    pub x: f32,
    pub y: f32,
}

/// SDL2's event types and codes the dialog reads.
mod sdl {
    pub const KEYDOWN: u32 = 0x300;
    pub const MOUSEMOTION: u32 = 0x400;
    pub const MOUSEBUTTONDOWN: u32 = 0x401;
    pub const CONTROLLERAXISMOTION: u32 = 0x650;
    pub const CONTROLLERBUTTONDOWN: u32 = 0x651;
    const SCANCODE: i32 = 1 << 30;
    pub const K_RIGHT: i32 = SCANCODE | 79;
    pub const K_LEFT: i32 = SCANCODE | 80;
    pub const K_DOWN: i32 = SCANCODE | 81;
    pub const K_UP: i32 = SCANCODE | 82;
    pub const K_KP_ENTER: i32 = SCANCODE | 88;
    /// Android's Back, the button and the gesture.
    pub const K_AC_BACK: i32 = SCANCODE | 270;
    pub const K_TAB: i32 = 9;
    pub const K_RETURN: i32 = 13;
    pub const K_ESCAPE: i32 = 27;
    pub const K_BACKSPACE: i32 = 8;
    pub const K_SPACE: i32 = 32;
    pub const KMOD_ALT: u16 = 0x0300;
    pub const B_A: u8 = 0;
    pub const B_B: u8 = 1;
    pub const B_DPAD_UP: u8 = 11;
    pub const B_DPAD_RIGHT: u8 = 14;
    pub const BUTTON_LEFT: u8 = 1;
}

/// Input while a dialog waits for the player. Returns whether the event was the dialog's; the
/// rest (F1, F11, the PS button, the touchpad) goes on as usual, so the Settings menu still
/// opens over it. Cross / Enter: the highlighted button. Circle / Esc: No, and on an OK dialog
/// ESCAPE, as the system reports Circle, unless the title turned that off. A click or a tap on
/// a button answers it; one off the buttons does nothing.
pub fn event(e: &Event) -> bool {
    let (used, answered) = {
        let mut g = state();
        let Some(s) = g.as_mut().filter(|s| s.shown && s.ask) else {
            return false;
        };
        let yesno = s.kind & BUTTONS == YESNO;
        let enter = match (yesno, s.yes) {
            (true, true) => YES,
            (true, false) => NO,
            (false, _) => OK,
        };
        let back = if yesno {
            NO
        } else if s.kind & NO_CANCEL != 0 {
            0
        } else {
            ESCAPE
        };
        let mut used = true;
        let mut b = 0;
        match e.kind {
            sdl::KEYDOWN => match e.key {
                sdl::K_LEFT | sdl::K_RIGHT | sdl::K_UP | sdl::K_DOWN | sdl::K_TAB => {
                    s.yes ^= yesno;
                }
                k if b"adws".iter().any(|&c| i32::from(c) == k) => s.yes ^= yesno,
                sdl::K_RETURN | sdl::K_KP_ENTER | sdl::K_SPACE => {
                    if e.keymod & sdl::KMOD_ALT != 0 {
                        used = false; // Alt+Enter: fullscreen
                    } else if e.repeat == 0 {
                        b = enter;
                    }
                }
                sdl::K_ESCAPE | sdl::K_BACKSPACE | sdl::K_AC_BACK => {
                    if e.repeat == 0 {
                        b = back;
                    }
                }
                _ => used = false,
            },
            sdl::CONTROLLERBUTTONDOWN => match e.button {
                sdl::B_DPAD_UP..=sdl::B_DPAD_RIGHT => s.yes ^= yesno,
                sdl::B_A => b = enter,
                sdl::B_B => b = back,
                _ => used = false,
            },
            sdl::CONTROLLERAXISMOTION if e.axis <= 1 => {
                let a = usize::from(e.axis);
                let v = e.value.unsigned_abs();
                if v < 12000 {
                    s.held[a] = false;
                } else if v > 20000 && !s.held[a] {
                    s.held[a] = true;
                    s.yes ^= yesno;
                }
            }
            sdl::MOUSEMOTION | sdl::MOUSEBUTTONDOWN => {
                let down = e.kind == sdl::MOUSEBUTTONDOWN;
                let on_row = e.y >= s.by.0 && e.y < s.by.1;
                let k = (0..s.nb).rfind(|&i| on_row && e.x >= s.bx[i].0 && e.x < s.bx[i].1);
                if let Some(k) = k {
                    if yesno {
                        s.yes = k == 0;
                    }
                    if down && e.button == sdl::BUTTON_LEFT {
                        b = match (yesno, k) {
                            (true, 0) => YES,
                            (true, _) => NO,
                            (false, _) => OK,
                        };
                    }
                }
            }
            _ => used = false,
        }
        let answered = (b > 0).then(|| {
            // The panel goes; cellMsgDialog collects the answer on the title's next sysutil poll.
            s.answer = b;
            s.shown = false;
            s.ask = false;
            publish(s);
            let what = match b {
                ESCAPE => "ESCAPE",
                NO => "No",
                _ if yesno => "Yes",
                _ => "OK",
            };
            (s.id, what)
        });
        (used, answered)
    };
    if let Some((id, what)) = answered {
        eprintln!("[msg dialog] {id} answered {what}");
    }
    used
}

/// The overlay font's metrics: each printable ASCII character's advance, its size and its line.
pub struct Font<'a> {
    pub adv: &'a [f32; 95],
    pub px: f32,
    pub line_h: f32,
}

impl Font<'_> {
    pub(crate) fn width(&self, s: &str) -> f32 {
        s.bytes()
            .filter(|c| (32..127).contains(c))
            .map(|c| self.adv[usize::from(c - 32)])
            .sum()
    }

    /// `s` cut to `maxw` pixels, ending in "..." when it was cut.
    fn fit(&self, s: &str, maxw: f32) -> String {
        if self.width(s) <= maxw {
            return s.to_owned();
        }
        let mut t = s.to_owned();
        while !t.is_empty() {
            t.pop();
            let c = format!("{t}...");
            if self.width(&c) <= maxw {
                return c;
            }
        }
        String::new()
    }

    /// `s` wrapped to `maxw` pixels: at most `max` lines, a break in `s` starts a new one, a
    /// word too long for a line is cut. A text with more lines ends the last one in "...".
    pub(crate) fn wrap(&self, s: &str, maxw: f32, max: usize) -> Vec<String> {
        let b = s.as_bytes();
        let mut lines: Vec<String> = Vec::new();
        let mut i = 0;
        while i < b.len() {
            if lines.len() == max {
                let last = lines.pop().unwrap_or_default();
                lines.push(self.fit(&format!("{last}..."), maxw));
                break;
            }
            let (mut k, mut brk, mut w) = (i, None, 0.0f32);
            while k < b.len() && b[k] != b'\n' && k - i < OP_TEXT - 1 {
                let c = b[k];
                let cw = if (32..127).contains(&c) {
                    self.adv[usize::from(c - 32)]
                } else {
                    0.0
                };
                if w + cw > maxw && k > i {
                    break;
                }
                if c == b' ' {
                    brk = Some(k);
                }
                w += cw;
                k += 1;
            }
            let (take, skip) = match (b.get(k), brk) {
                (Some(b'\n' | b' '), _) => (k, k + 1),
                (Some(_), Some(p)) if p > i => (p, p + 1),
                _ => (k, k),
            };
            lines.push(String::from_utf8_lossy(&b[i..take]).into_owned());
            i = skip;
        }
        lines
    }
}

/// One thing to draw: a filled rectangle, or a line of text with its top-left at `x0, y0`.
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Rect {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        rgba: u32,
    },
    Text {
        x: f32,
        y: f32,
        text: String,
        rgba: u32,
    },
}

const fn rgba(r: u32, g: u32, b: u32, a: u32) -> u32 {
    r | (g << 8) | (b << 16) | (a << 24)
}

/// The dialog up, laid out for a `sw` x `sh` target: what to draw, in order (empty when none
/// is up). `fps_on`: the FPS counter's box is at the top left, so the panel stays below it.
/// `touch`: a touch screen, whose footer says to tap. Remembers where its buttons are for
/// [`event`].
pub fn layout(f: &Font, sw: f32, sh: f32, fps_on: bool, touch: bool) -> Vec<Op> {
    let cyan = rgba(90, 205, 255, 255);
    let white = rgba(240, 244, 250, 255);
    let grey = rgba(150, 160, 178, 255);
    let mut g = state();
    let Some(s) = g.as_mut().filter(|s| s.shown) else {
        return Vec::new();
    };
    let (px, lh) = (f.px, f.line_h);
    let ask = s.ask;
    let yesno = s.kind & BUTTONS == YESNO;
    let nbars = match (s.kind & BARS != 0, s.kind & BAR_DOUBLE != 0) {
        (false, _) => 0,
        (true, false) => 1,
        (true, true) => 2,
    };
    let foot = match (touch, yesno, s.kind & NO_CANCEL != 0) {
        (true, true, _) => "Tap Yes or No     Cross  select     Circle  No",
        (true, false, true) => "Tap OK     Cross  OK",
        (true, false, false) => "Tap OK     Cross  OK     Circle  close",
        (false, true, _) => "Left/Right  choose     Enter / Cross  select     Esc / Circle  No",
        (false, false, true) => "Enter / Cross  OK",
        (false, false, false) => "Enter / Cross  OK     Esc / Circle  close",
    };
    let pad = px * 1.1;
    let mut pw = px * 34.0;
    if ask {
        pw = pw.max(f.width(foot) + pad * 2.0);
    }
    pw = pw.min(sw * 0.92);
    // The band below the trophy and notice popups at the top (at most three lines and their
    // padding) and, when on, the FPS counter's box.
    let mut top = px.mul_add(2.6, lh * 3.0);
    if fps_on {
        top = top.max(px.mul_add(9.3, lh * 4.0));
    }
    let bottom = px.mul_add(-0.8, sh);
    let line_h = lh * 1.05;
    let bar_h = lh * 2.6;
    // On a touch screen the buttons are a thumb's size: 48 of the 400 dp a phone held
    // sideways is tall.
    let (btn_h, bw) = if touch {
        ((lh * 2.2).max(sw.min(sh) * 0.12), px * 7.5)
    } else {
        (lh * 1.4, px * 5.5)
    };
    let fixed = pad * 2.0
        + nbars as f32 * bar_h
        + if ask {
            lh * 0.9 + btn_h + lh * 1.5
        } else {
            0.0
        };
    let maxl = (((bottom - top - fixed) / line_h) as usize).clamp(1, LINES_MAX);
    let lines = f.wrap(&s.text, pad.mul_add(-2.0, pw), maxl);
    let ph = (lines.len() as f32).mul_add(line_h, fixed);
    let y0 = ((sh - ph) * 0.5).min(bottom - ph).max(top);
    let x0 = (sw - pw) * 0.5;
    let x1 = x0 + pw;

    let mut ops = Vec::with_capacity(lines.len() + 16);
    if ask {
        // The game waits for the answer.
        ops.push(Op::Rect {
            x0: 0.0,
            y0: 0.0,
            x1: sw,
            y1: sh,
            rgba: rgba(0, 4, 14, 120),
        });
    }
    let edge = if s.kind & SE_NORMAL != 0 {
        cyan
    } else {
        rgba(240, 90, 70, 255)
    };
    ops.push(Op::Rect {
        x0,
        y0,
        x1,
        y1: y0 + ph,
        rgba: rgba(8, 16, 34, 238),
    });
    ops.push(Op::Rect {
        x0,
        y0,
        x1,
        y1: px.mul_add(0.16, y0),
        rgba: edge,
    });
    ops.push(Op::Rect {
        x0,
        y0: px.mul_add(-0.08, y0 + ph),
        x1,
        y1: y0 + ph,
        rgba: rgba(90, 205, 255, 120),
    });
    let mut y = y0 + pad;
    for l in lines {
        ops.push(Op::Text {
            x: x0 + (pw - f.width(&l)) * 0.5,
            y,
            text: l,
            rgba: white,
        });
        y += line_h;
    }
    for b in 0..nbars {
        let v = s.bar[b].clamp(0, 100);
        let pct = format!("{v}%");
        let m = f.fit(&s.bar_msg[b], pad.mul_add(-3.0, pw) - f.width(&pct));
        y += lh * 0.4;
        ops.push(Op::Text {
            x: x0 + pad,
            y,
            text: m,
            rgba: grey,
        });
        ops.push(Op::Text {
            x: x1 - pad - f.width(&pct),
            y,
            text: pct,
            rgba: cyan,
        });
        y += lh * 1.15;
        let (l, r) = (x0 + pad, x1 - pad);
        ops.push(Op::Rect {
            x0: l,
            y0: y,
            x1: r,
            y1: lh.mul_add(0.55, y),
            rgba: rgba(30, 40, 60, 230),
        });
        ops.push(Op::Rect {
            x0: l,
            y0: y,
            x1: (r - l).mul_add(v as f32 / 100.0, l),
            y1: lh.mul_add(0.55, y),
            rgba: cyan,
        });
        y += lh * 1.05;
    }
    s.nb = 0;
    if ask {
        y += lh * 0.9;
        let gap = px * 1.2;
        let labels = [if yesno { "Yes" } else { "OK" }, "No"];
        s.nb = if yesno { 2 } else { 1 };
        s.by = (y, y + btn_h);
        for (k, label) in labels.iter().enumerate().take(s.nb) {
            let bx = if !yesno {
                (sw - bw) * 0.5
            } else if k == 0 {
                sw.mul_add(0.5, -gap.mul_add(0.5, bw))
            } else {
                gap.mul_add(0.5, sw * 0.5)
            };
            let on = !yesno || (k == 0) == s.yes;
            let fill = if on {
                rgba(30, 120, 200, 230)
            } else {
                rgba(30, 40, 60, 230)
            };
            ops.push(Op::Rect {
                x0: bx,
                y0: y,
                x1: bx + bw,
                y1: y + btn_h,
                rgba: fill,
            });
            let ty = y + (btn_h - lh) * 0.5;
            ops.push(Op::Text {
                x: bx + (bw - f.width(label)) * 0.5,
                y: ty,
                text: (*label).to_owned(),
                rgba: if on { white } else { grey },
            });
            s.bx[k] = (bx, bx + bw);
        }
        y += btn_h;
        let b = f.fit(foot, pad.mul_add(-2.0, pw));
        ops.push(Op::Text {
            x: x0 + (pw - f.width(&b)) * 0.5,
            y: lh.mul_add(0.3, y),
            text: b,
            rgba: grey,
        });
    }
    ops
}

/// The C side: the renderer, under the names `rsx_host_ui.h` declares. Nothing here panics across the boundary.
pub mod ffi {
    use super::Event;
    use std::ffi::c_int;

    /// `int rsx_msg_shown(void)`, `int rsx_msg_asking(void)`: [`super::shown`], [`super::asking`].
    #[unsafe(no_mangle)]
    pub extern "C" fn rsx_msg_shown() -> c_int {
        c_int::from(super::shown())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn rsx_msg_asking() -> c_int {
        c_int::from(super::asking())
    }

    /// `int rsx_msg_event(const rsx_msg_ev* e)`: [`super::event`]; 1 when the event was the
    /// dialog's.
    ///
    /// # Safety
    /// `e` points to a readable `rsx_msg_ev`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn rsx_msg_event(e: *const Event) -> c_int {
        if e.is_null() {
            return 0;
        }
        // SAFETY: the caller's contract.
        c_int::from(super::event(unsafe { &*e }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests share the one dialog: one test drives it from start to end.
    #[test]
    fn a_yes_no_dialog_from_open_to_answer() {
        let adv = [8.0f32; 95];
        let f = Font {
            adv: &adv,
            px: 16.0,
            line_h: 22.0,
        };
        let id = open(0x11, "Do you want to use game data?", true);
        assert!(shown() && asking());
        let ops = layout(&f, 1280.0, 720.0, false, false);
        assert!(ops.iter().any(
            |o| matches!(o, Op::Text { text, .. } if text == "Do you want to use game data?")
        ));
        // Right moves the highlight to No; Enter answers it.
        let key = |k| Event {
            kind: sdl::KEYDOWN,
            key: k,
            ..Event::default()
        };
        assert!(event(&key(sdl::K_RIGHT)));
        assert!(event(&key(sdl::K_RETURN)));
        assert!(!shown() && !asking());
        assert_eq!(answer(id), Some(NO));
        assert_eq!(answer(id), None);
        close(id);

        // Android's Back says No.
        let id = open(0x11, "Again?", true);
        assert!(event(&key(sdl::K_AC_BACK)));
        assert_eq!(answer(id), Some(NO));
        close(id);

        // A click on OK, after a layout told the dialog where it is.
        let id = open(0x21, "Saved.", true);
        let ops = layout(&f, 1280.0, 720.0, false, true);
        let (x, y) = ops
            .iter()
            .find_map(|o| match o {
                Op::Text { x, y, text, .. } if text == "OK" => Some((*x + 4.0, *y + 4.0)),
                _ => None,
            })
            .unwrap();
        let miss = Event {
            kind: sdl::MOUSEBUTTONDOWN,
            button: 1,
            x: 2.0,
            y: 2.0,
            ..Event::default()
        };
        assert!(event(&miss));
        assert!(asking());
        assert!(event(&Event { x, y, ..miss }));
        assert_eq!(answer(id), Some(OK));

        // A no-button notice: shown, not asking, takes no input; progress for another id is
        // ignored.
        let id = open(0x1000, "Installing", false);
        assert!(shown() && !asking());
        assert!(!event(&key(sdl::K_RETURN)));
        progress(id + 1, 0, 50, Some("x"));
        progress(id, 0, 140, Some("Copying\u{2026}"));
        let ops = layout(&f, 1280.0, 720.0, true, false);
        assert!(
            ops.iter()
                .any(|o| matches!(o, Op::Text { text, .. } if text == "100%"))
        );
        assert!(
            ops.iter()
                .any(|o| matches!(o, Op::Text { text, .. } if text == "Copying..."))
        );
        close(id + 1);
        assert!(shown());
        close(id);
        assert!(!shown());
    }

    #[test]
    fn folds_to_ascii() {
        assert_eq!(
            fold_ascii("Caf\u{e9} \u{201c}x\u{201d}\r\n\u{2122}", true),
            "Cafe \"x\"\n(TM)"
        );
        assert_eq!(fold_ascii("a\nb", false), "a b");
    }

    #[test]
    fn wraps_on_spaces_and_breaks() {
        let adv = [10.0f32; 95];
        let f = Font {
            adv: &adv,
            px: 10.0,
            line_h: 12.0,
        };
        assert_eq!(f.wrap("aaa bbb ccc\nd", 75.0, 8), ["aaa bbb", "ccc", "d"]);
        assert_eq!(f.wrap("aaaaaaaaaa", 50.0, 8), ["aaaaa", "aaaaa"]);
        assert_eq!(f.wrap("a\nb\nc", 100.0, 2), ["a", "b..."]);
    }

    #[test]
    fn asks_unless_nobody_is_there() {
        assert!(ask_player_from(None, None, false));
        assert!(!ask_player_from(None, Some("1"), false));
        assert!(!ask_player_from(None, None, true));
        assert!(ask_player_from(Some("1"), Some("1"), true));
        assert!(!ask_player_from(Some("0"), None, false));
    }
}
