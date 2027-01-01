//! Held buttons as toggles (Settings > Controls > Held buttons: `APH_AIM_MODE` for L2,
//! `APH_R2_MODE`, `APH_L1_MODE` and `APH_R1_MODE`, each hold or toggle, live). In toggle mode
//! one press of the button turns it on and the next turns it off. cellPad runs
//! it on port 0's finished state, after the controller, its remapping, the shoulder swap,
//! keyboard and mouse and the touch controls, so the press counts however the button is bound:
//! right click, a key, a remapped controller button or a touch button.
//!
//! It only latches in play: out of play (no hooked camera for 250 ms, START, SELECT or TRIANGLE
//! down, Settings open, the window not focused; cellPad decides) the button reads as held
//! as usual and its toggle drops, so aim never stays on across a pause, a quick select or a
//! level load. The next press in play starts it again.

use std::sync::Mutex;

/// The four shoulder buttons, in `CELL_PAD_CTRL_*` bit order from bit 8: L2, R2, L1, R1. A
/// toggle mode bit `i` (in `modes`) goes with button bit `8 + i`.
const NAMES: [&str; 4] = ["aim (L2)", "R2", "L1", "R1"];

/// The pad state the toggles rewrite: the digital buttons and the pressure values that go
/// with each shoulder button.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shoulders {
    pub buttons: u16,
    /// Buttons another control holds for as long as it is used ([`crate::touch::Input::held`]).
    /// They are down whatever their toggle says, and up with that control: their toggle drops,
    /// and a press meanwhile doesn't turn it on.
    pub held: u16,
    /// L2, R2, L1, R1 pressure (0-255).
    pub pressure: [u8; 4],
}

#[derive(Default)]
pub struct Toggles {
    on: [bool; 4],
    was: [bool; 4],
}

impl Toggles {
    /// Applies `modes` (bit i: button i toggles) to `s`; returns log lines for toggles that
    /// dropped.
    pub fn apply(&mut self, modes: u32, in_play: bool, s: &mut Shoulders) -> Vec<String> {
        let mut log = Vec::new();
        for i in 0..4 {
            let bit = 1u16 << (8 + i);
            let down = s.buttons & bit != 0;
            let toggle = modes & (1 << i) != 0;
            let held = s.held & bit != 0;
            if !toggle || !in_play || held {
                if self.on[i] {
                    log.push(format!(
                        "[cellPad] {} toggle off ({})",
                        NAMES[i],
                        if !toggle {
                            "it holds now"
                        } else if in_play {
                            "another control holds it"
                        } else {
                            "out of play"
                        }
                    ));
                }
                self.on[i] = false;
                self.was[i] = down;
                if held {
                    s.buttons |= bit;
                    s.pressure[i] = 255;
                }
                continue;
            }
            if down && !self.was[i] {
                self.on[i] = !self.on[i];
                log.push(format!(
                    "[cellPad] {} toggle {}",
                    NAMES[i],
                    if self.on[i] { "on" } else { "off" }
                ));
            }
            self.was[i] = down;
            if self.on[i] {
                s.buttons |= bit;
            } else {
                s.buttons &= !bit;
            }
            s.pressure[i] = if self.on[i] { 255 } else { 0 };
        }
        log
    }
}

static STATE: Mutex<Toggles> = Mutex::new(Toggles {
    on: [false; 4],
    was: [false; 4],
});

/// Applies the toggles to port 0's finished state (cellPad's poll, under its lock) and logs
/// each toggle that changed.
pub fn apply(modes: u32, in_play: bool, s: &mut Shoulders) {
    let log = STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .apply(modes, in_play, s);
    for l in log {
        eprintln!("{l}");
    }
}

#[cfg(test)]
mod tests {
    use super::{Shoulders, Toggles};

    const L2: u16 = 1 << 8;
    const R2: u16 = 1 << 9;
    const L1: u16 = 1 << 10;
    const R1: u16 = 1 << 11;

    fn step(t: &mut Toggles, modes: u32, in_play: bool, buttons: u16) -> Shoulders {
        step_held(t, modes, in_play, buttons, 0)
    }

    fn step_held(t: &mut Toggles, modes: u32, in_play: bool, buttons: u16, held: u16) -> Shoulders {
        let mut s = Shoulders {
            buttons,
            held,
            pressure: [0; 4],
        };
        for (i, b) in [L2, R2, L1, R1].into_iter().enumerate() {
            if buttons & b != 0 {
                s.pressure[i] = 200;
            }
        }
        t.apply(modes, in_play, &mut s);
        s
    }

    #[test]
    fn each_shoulder_button_toggles_on_its_own_setting() {
        for (i, b) in [L2, R2, L1, R1].into_iter().enumerate() {
            let mut t = Toggles::default();
            let m = 1 << i;
            assert_eq!(step(&mut t, m, true, b).buttons, b, "press turns it on");
            let s = step(&mut t, m, true, 0);
            assert_eq!((s.buttons, s.pressure[i]), (b, 255), "stays on released");
            assert_eq!(
                step(&mut t, m, true, b).buttons,
                0,
                "second press turns it off"
            );
            assert_eq!(step(&mut t, m, true, 0).buttons, 0);
            // The others still hold.
            let others = [L2, R2, L1, R1]
                .into_iter()
                .filter(|&o| o != b)
                .fold(0, |a, o| a | o);
            assert_eq!(step(&mut t, m, true, others).buttons, others);
            assert_eq!(step(&mut t, m, true, 0).buttons, 0);
        }
    }

    #[test]
    fn hold_mode_and_out_of_play_pass_the_button_through_and_drop_the_toggle() {
        let mut t = Toggles::default();
        step(&mut t, 0b1000, true, R1);
        assert_eq!(step(&mut t, 0b1000, true, 0).buttons, R1);
        // Out of play: as held, and the toggle drops.
        let mut s = Shoulders {
            buttons: 0,
            held: 0,
            pressure: [0; 4],
        };
        assert_eq!(
            t.apply(0b1000, false, &mut s),
            ["[cellPad] R1 toggle off (out of play)"]
        );
        assert_eq!(s.buttons, 0);
        assert_eq!(step(&mut t, 0b1000, true, 0).buttons, 0);
        // Hold mode: the raw state.
        assert_eq!(step(&mut t, 0, true, R1 | L2).buttons, R1 | L2);
        assert_eq!(step(&mut t, 0, true, 0).buttons, 0);
    }

    /// A stick that holds R2 (the hoverboots' boost on touch) with R2 set to press on, press off:
    /// every push holds it and letting go lets go, where every second push used to turn it off.
    #[test]
    fn a_button_another_control_holds_is_down_exactly_as_long() {
        for modes in [0, 0b0010] {
            let mut t = Toggles::default();
            for push in 0..6 {
                for _ in 0..3 {
                    let s = step_held(&mut t, modes, true, 0, R2);
                    assert_eq!((s.buttons, s.pressure[1]), (R2, 255), "push {push}");
                }
                let s = step(&mut t, modes, true, 0);
                assert_eq!(
                    (s.buttons, s.pressure[1]),
                    (0, 0),
                    "let go after push {push}"
                );
            }
            // Out of play too.
            assert_eq!(step_held(&mut t, modes, false, 0, R2).buttons, R2);
            assert_eq!(step(&mut t, modes, true, 0).buttons, 0);
        }
    }

    #[test]
    fn the_buttons_own_toggle_is_not_left_on_or_flipped_by_a_control_that_held_it() {
        let m = 0b0010;
        let mut t = Toggles::default();
        // Pressed and let go during the push, or still down as it ends: nothing stays on.
        step_held(&mut t, m, true, 0, R2);
        assert_eq!(step_held(&mut t, m, true, R2, R2).buttons, R2);
        assert_eq!(step_held(&mut t, m, true, 0, R2).buttons, R2);
        assert_eq!(step(&mut t, m, true, 0).buttons, 0);
        step_held(&mut t, m, true, R2, R2);
        assert_eq!(step(&mut t, m, true, R2).buttons, 0);
        assert_eq!(step(&mut t, m, true, 0).buttons, 0);
        // Turned on by its button before the push: letting go of the stick still stops it.
        assert_eq!(step(&mut t, m, true, R2).buttons, R2);
        assert_eq!(step(&mut t, m, true, 0).buttons, R2);
        step_held(&mut t, m, true, 0, R2);
        assert_eq!(step(&mut t, m, true, 0).buttons, 0);
        // And the button toggles as ever afterwards: the first press on, the second off.
        assert_eq!(step(&mut t, m, true, R2).buttons, R2);
        assert_eq!(step(&mut t, m, true, 0).buttons, R2);
        assert_eq!(step(&mut t, m, true, R2).buttons, 0);
        // The others' toggles go on beside it.
        let mut t = Toggles::default();
        step(&mut t, 0b1010, true, R1);
        assert_eq!(step_held(&mut t, 0b1010, true, 0, R2).buttons, R1 | R2);
        assert_eq!(step(&mut t, 0b1010, true, 0).buttons, R1);
    }
}
