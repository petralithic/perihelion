//! Controller remapping and the shoulder layouts: which of the game's buttons each controller
//! input presses.
//!
//! Each of the game's buttons takes up to four controller inputs, `APH_PAD_<BUTTON>=<inputs>` in
//! settings.txt (the launcher's Controller buttons screen writes them). Inputs are SDL's names
//! by position (a = the bottom face button, b, x, y, back, start, guide, leftshoulder,
//! rightshoulder, lefttrigger, righttrigger, leftstick, rightstick, dpup, dpdown, dpleft,
//! dpright, misc1, paddle1-paddle4, touchpad), separated by commas, "none" for nothing. Unset:
//! the PS3 layout. Read at the first poll, and again when the Settings menu changes one.
//! "Bumpers and triggers" (shoulders swapped) and "Fire button = R2" (swap) apply on top.

use super::ctrl;
use super::host::Host;

/// SDL's button count (SDL2's numbering, 0-20); the triggers follow as inputs 21 and 22.
pub const BUTTONS: i32 = 21;
/// The left trigger as an input.
pub const LT: i32 = BUTTONS;
/// The right trigger as an input.
pub const RT: i32 = BUTTONS + 1;
/// A trigger presses past this much travel, as the PS3's L2 and R2 did.
const TRIGGER_PRESS: i32 = 3000;
const FULL: i32 = 32767;
const MAX_INPUTS: usize = 4;

/// SDL2's buttons, by number.
mod sdl {
    pub const A: i32 = 0;
    pub const B: i32 = 1;
    pub const X: i32 = 2;
    pub const Y: i32 = 3;
    pub const BACK: i32 = 4;
    pub const GUIDE: i32 = 5;
    pub const START: i32 = 6;
    pub const LEFTSTICK: i32 = 7;
    pub const RIGHTSTICK: i32 = 8;
    pub const LEFTSHOULDER: i32 = 9;
    pub const RIGHTSHOULDER: i32 = 10;
    pub const DPUP: i32 = 11;
    pub const DPDOWN: i32 = 12;
    pub const DPLEFT: i32 = 13;
    pub const DPRIGHT: i32 = 14;
    pub const MISC1: i32 = 15;
    pub const PADDLE1: i32 = 16;
    pub const TOUCHPAD: i32 = 20;
}
pub use sdl::{BACK, LEFTSHOULDER};

/// The game's buttons in table order, their settings names and PS3-layout inputs.
const GAME: [(&str, u16, &str); 16] = [
    ("CROSS", ctrl::CROSS, "a"),
    ("CIRCLE", ctrl::CIRCLE, "b"),
    ("SQUARE", ctrl::SQUARE, "x"),
    ("TRIANGLE", ctrl::TRIANGLE, "y"),
    ("L1", ctrl::L1, "leftshoulder"),
    ("R1", ctrl::R1, "rightshoulder"),
    ("L2", ctrl::L2, "lefttrigger"),
    ("R2", ctrl::R2, "righttrigger"),
    ("L3", ctrl::L3, "leftstick"),
    ("R3", ctrl::R3, "rightstick"),
    ("START", ctrl::START, "start"),
    ("SELECT", ctrl::SELECT, "back"),
    ("UP", ctrl::UP, "dpup"),
    ("DOWN", ctrl::DOWN, "dpdown"),
    ("LEFT", ctrl::LEFT, "dpleft"),
    ("RIGHT", ctrl::RIGHT, "dpright"),
];
const G_L2: usize = 6;
const G_R2: usize = 7;

/// A controller's inputs at one poll.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Inputs {
    /// Bit `n`: SDL button `n` is down.
    pub buttons: u32,
    /// Trigger travel, 0..32767.
    pub lt: i32,
    pub rt: i32,
}

impl Inputs {
    /// Input `p` alone, fully pressed.
    pub const fn one(p: i32) -> Self {
        match p {
            LT => Self {
                buttons: 0,
                lt: FULL,
                rt: 0,
            },
            RT => Self {
                buttons: 0,
                lt: 0,
                rt: FULL,
            },
            _ => Self {
                buttons: 1 << p,
                lt: 0,
                rt: 0,
            },
        }
    }
}

/// What the layouts apply on top of the remap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    /// Fire on R2: R1 and R2 trade places.
    pub swap: bool,
    /// Bumpers and triggers trade places.
    pub shoulders: bool,
    /// The quick select ring is open.
    pub quickselect: bool,
    /// Ratchet is on hoverboots.
    pub hoverboots: bool,
}

/// The remap: for each of the game's buttons, the inputs that press it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Remap {
    /// Per game button: bit `n` for SDL button `n`, bit 21 LT, bit 22 RT.
    masks: [u32; 16],
    /// Any `APH_PAD_<BUTTON>` was set.
    pub custom: bool,
}

impl Default for Remap {
    fn default() -> Self {
        Self::parse(|_| None, default_input, |_| {})
    }
}

/// The PS3 layout's inputs, without SDL to name them.
pub(super) fn default_input(name: &str) -> i32 {
    match name {
        "a" => sdl::A,
        "b" => sdl::B,
        "x" => sdl::X,
        "y" => sdl::Y,
        "back" => sdl::BACK,
        "start" => sdl::START,
        "leftstick" => sdl::LEFTSTICK,
        "rightstick" => sdl::RIGHTSTICK,
        "leftshoulder" => sdl::LEFTSHOULDER,
        "rightshoulder" => sdl::RIGHTSHOULDER,
        "dpup" => sdl::DPUP,
        "dpdown" => sdl::DPDOWN,
        "dpleft" => sdl::DPLEFT,
        "dpright" => sdl::DPRIGHT,
        _ => -1,
    }
}

/// The inputs the game's button `name` has until the player picks others.
pub fn default_inputs(name: &str) -> Option<&'static str> {
    GAME.iter().find(|g| g.0 == name).map(|g| g.2)
}

/// A list's entries: comma separated, spaces trimmed, empty ones dropped.
fn entries(list: &str) -> impl Iterator<Item = &str> {
    list.split(',')
        .map(|t| t.trim_matches(' '))
        .filter(|t| !t.is_empty())
}

impl Remap {
    /// From `var(name)` (`APH_PAD_<BUTTON>`), naming inputs with `button` (SDL's, or -1);
    /// `log` gets the warnings and the remap when there is one.
    pub fn parse(
        var: impl Fn(&str) -> Option<String>,
        button: impl Fn(&str) -> i32,
        mut log: impl FnMut(String),
    ) -> Self {
        let mut r = Self {
            masks: [0; 16],
            custom: false,
        };
        let mut lists: Vec<Vec<i32>> = Vec::with_capacity(16);
        for (g, &(name, _, def)) in GAME.iter().enumerate() {
            let env = format!("APH_PAD_{name}");
            let set = var(&env).filter(|v| !v.is_empty());
            r.custom |= set.is_some();
            let list = set.as_deref().unwrap_or(def);
            let mut inputs = Vec::new();
            for t in entries(list) {
                if inputs.len() == MAX_INPUTS {
                    break;
                }
                if t.eq_ignore_ascii_case("none") {
                    continue;
                }
                let p = if t.eq_ignore_ascii_case("lefttrigger") {
                    LT
                } else if t.eq_ignore_ascii_case("righttrigger") {
                    RT
                } else {
                    let b = button(t);
                    if (0..BUTTONS).contains(&b) { b } else { -1 }
                };
                if p < 0 {
                    log(format!("[cellPad] {env}: unknown controller input \"{t}\""));
                } else {
                    inputs.push(p);
                    r.masks[g] |= 1 << p;
                }
            }
            lists.push(inputs);
        }
        if r.custom {
            let mut s = String::from("[cellPad] controller buttons remapped:");
            for (g, inputs) in lists.iter().enumerate() {
                s.push_str(&format!(" {}=", GAME[g].0));
                if inputs.is_empty() {
                    s.push_str("none");
                }
                for (i, &p) in inputs.iter().enumerate() {
                    if i > 0 {
                        s.push(',');
                    }
                    s.push_str(&match p {
                        LT => "lefttrigger".to_owned(),
                        RT => "righttrigger".to_owned(),
                        _ => button_name(p),
                    });
                }
            }
            log(s);
        }
        r
    }

    /// From the settings, with SDL's button names.
    pub fn load(h: &dyn Host) -> Self {
        Self::parse(
            super::var,
            |t| h.button_from_string(t),
            |l| eprintln!("{l}"),
        )
    }

    /// The game's buttons from a controller's inputs, and the L2 and R2 trigger values.
    pub fn map(&self, i: Inputs, l: Layout) -> (u16, i32, i32) {
        let value = |p: u32| -> i32 {
            match p as i32 {
                LT => i.lt,
                RT => i.rt,
                b => {
                    if i.buttons >> b & 1 != 0 {
                        FULL
                    } else {
                        0
                    }
                }
            }
        };
        let mut btns = 0u16;
        let (mut lt, mut rt) = (0, 0);
        for (g, &m) in self.masks.iter().enumerate() {
            let pressed = i.buttons & m != 0
                || (m >> LT & 1 != 0 && i.lt > TRIGGER_PRESS)
                || (m >> RT & 1 != 0 && i.rt > TRIGGER_PRESS);
            if pressed {
                btns |= GAME[g].1;
            }
            if g == G_L2 || g == G_R2 {
                let mut bits = m;
                let mut best = 0;
                while bits != 0 {
                    best = best.max(value(bits.trailing_zeros()));
                    bits &= bits - 1;
                }
                if g == G_L2 { lt = best } else { rt = best }
            }
        }
        if l.shoulders {
            // A bumper reads as a fully pulled trigger.
            let (bl, br) = (btns & ctrl::L1 != 0, btns & ctrl::R1 != 0);
            let (tl, tr) = (btns & ctrl::L2 != 0, btns & ctrl::R2 != 0);
            btns &= !(ctrl::L1 | ctrl::L2 | ctrl::R1 | ctrl::R2);
            btns |= sel(tl, ctrl::L1) | sel(tr, ctrl::R1) | sel(bl, ctrl::L2) | sel(br, ctrl::R2);
            lt = if bl { FULL } else { 0 };
            rt = if br { FULL } else { 0 };
        }
        // Fire on R2: R2 fires (the game's R1) and R1 throws the wrench, boosts and drops (the
        // game's R2). L2 strafes and L1 looks, as on the PS3, except that L2 pages back with the
        // quick select open (the game's L1) and accelerates on hoverboots (the game's R2).
        if l.swap {
            let (l1, l2) = (btns & ctrl::L1 != 0, btns & ctrl::L2 != 0);
            let (r1, r2) = (btns & ctrl::R1 != 0, btns & ctrl::R2 != 0);
            btns &= !(ctrl::L1 | ctrl::L2 | ctrl::R1 | ctrl::R2);
            let (mut gl1, mut gl2, mut gr2) = (l1, l2, r1);
            if l.quickselect {
                gl1 = l1 || l2;
                gl2 = false;
            } else if l.hoverboots && l2 {
                gr2 = true;
                gl2 = false;
            }
            btns |=
                sel(gl1, ctrl::L1) | sel(gl2, ctrl::L2) | sel(r2, ctrl::R1) | sel(gr2, ctrl::R2);
            if !gl2 {
                lt = 0;
            }
            rt = if gr2 { FULL } else { 0 };
        }
        (btns, lt, rt)
    }

    /// The controller input that presses the game's button `btn` (a `CELL_PAD_CTRL_*` bit)
    /// now: an SDL button, [`LT`] or [`RT`], or -1 for none. For the button prompts.
    pub fn input_for(&self, btn: u16, l: Layout) -> i32 {
        const ORDER: [i32; 23] = [
            sdl::A,
            sdl::B,
            sdl::X,
            sdl::Y,
            sdl::LEFTSHOULDER,
            sdl::RIGHTSHOULDER,
            LT,
            RT,
            sdl::LEFTSTICK,
            sdl::RIGHTSTICK,
            sdl::START,
            sdl::BACK,
            sdl::DPUP,
            sdl::DPDOWN,
            sdl::DPLEFT,
            sdl::DPRIGHT,
            sdl::MISC1,
            sdl::PADDLE1,
            sdl::PADDLE1 + 1,
            sdl::PADDLE1 + 2,
            sdl::PADDLE1 + 3,
            sdl::TOUCHPAD,
            sdl::GUIDE,
        ];
        let presses = |p: i32, l: Layout| self.map(Inputs::one(p), l).0 & btn != 0;
        // Quick select with Fire on R2 lets L1 and L2 both page left: the trigger-aligned input,
        // so the left prompt matches the right one (LT/RT or LB/RB).
        if l.quickselect && l.swap && btn == ctrl::L1 {
            let pref = if l.shoulders { sdl::LEFTSHOULDER } else { LT };
            if presses(pref, l) {
                return pref;
            }
        }
        if let Some(&p) = ORDER.iter().find(|&&p| presses(p, l)) {
            return p;
        }
        // Quick select and hoverboots take the game's L2 away with Fire on R2: the normal
        // layout's button, so the L2 prompts still name the aim / strafe button.
        if (l.quickselect || l.hoverboots) && btn == ctrl::L2 {
            let plain = Layout {
                quickselect: false,
                hoverboots: false,
                ..l
            };
            if let Some(&p) = ORDER.iter().find(|&&p| presses(p, plain)) {
                return p;
            }
        }
        -1
    }
}

const fn sel(on: bool, bit: u16) -> u16 {
    if on { bit } else { 0 }
}

/// SDL's name for button `p` (the remap log only).
fn button_name(p: i32) -> String {
    super::host::get().string_for_button(p)
}
