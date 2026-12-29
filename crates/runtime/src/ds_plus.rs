//! DualSense Plus (`APH_DUALSENSE_PLUS`) switched on or off while the game runs.
//!
//! The switch was a launcher-only setting (the Windows launcher's Mods page, the Android
//! launcher), so on macOS and Linux nothing could turn it on but an edit to settings.txt. The
//! in-game menu's Controls page now has it on every platform (`libs/video/rsx_host_ui.c`,
//! `R_DSPLUS`), and cellPad (`libs/input/pad`) follows it live on each DualSense:
//!
//! - on: the trigger resistance, the light bar and the speaker route go out as at connect;
//! - off: the triggers go slack, the audio path goes back to the headset jack and the light
//!   bar back to SDL's player colour, so the pad is a plain pad again without a reconnect.
//!
//! The controller's audio device (speaker and audio haptics) opens at start only
//! ([`crate::audio::speaker`]), so turned on in game those two wait for a restart; the menu
//! says so.

use std::ffi::{CStr, c_int};
use std::sync::atomic::{AtomicI8, Ordering};

/// What a poll's DualSense Plus value means for a port's pad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    Same,
    On,
    Off,
}

impl Change {
    /// The C side's number: 0 same, 1 on, 2 off.
    pub const fn code(self) -> c_int {
        match self {
            Self::Same => 0,
            Self::On => 1,
            Self::Off => 2,
        }
    }
}

const PORTS: usize = 7;
/// The value each port's pad was last set up or polled with; -1 none yet.
static SEEN: [AtomicI8; PORTS] = [const { AtomicI8::new(-1) }; PORTS];

fn slot(port: c_int) -> Option<&'static AtomicI8> {
    usize::try_from(port).ok().and_then(|p| SEEN.get(p))
}

/// Records `plus` as what port `port`'s pad is set up with (at connect, or when pads move up).
pub fn seen(port: c_int, plus: bool) {
    if let Some(s) = slot(port) {
        s.store(i8::from(plus), Ordering::Relaxed);
    }
}

/// Compares this poll's value with the last one for `port`. A port never set up records the
/// value and reports no change: its setup sends what the value asks for.
pub fn change(port: c_int, plus: bool) -> Change {
    let Some(s) = slot(port) else {
        return Change::Same;
    };
    match s.swap(i8::from(plus), Ordering::Relaxed) {
        0 if plus => Change::On,
        1 if !plus => Change::Off,
        _ => Change::Same,
    }
}

/// SDL's light bar colour for player `index` on a DualSense (`SetLightsForPlayerIndex` in SDL's
/// `SDL_hidapi_ps5.c`, the same as Linux's hid-sony): what a plain pad shows, and what DualSense Plus off goes back to.
pub const fn plain_led(index: c_int) -> [u8; 3] {
    const COLORS: [[u8; 3]; 7] = [
        [0x00, 0x00, 0x40], // blue
        [0x40, 0x00, 0x00], // red
        [0x00, 0x40, 0x00], // green
        [0x20, 0x00, 0x20], // pink
        [0x20, 0x10, 0x00], // orange
        [0x00, 0x10, 0x10], // teal
        [0x10, 0x10, 0x10], // white
    ];
    COLORS[if index < 0 {
        0
    } else {
        index as usize % COLORS.len()
    }]
}

/// The in-game menu's value for the row: `plus` now, `at_start` what the game started with.
/// Turned on in game, the speaker and audio haptics wait for a restart (their audio device
/// opens at start); everything else follows at once, on or off.
pub fn value(plus: bool, at_start: bool) -> &'static CStr {
    match (plus, at_start) {
        (true, true) => c"On",
        (true, false) => c"On  - speaker and haptics after restart",
        (false, _) => c"Off (every controller plays as a plain pad)",
    }
}

/// The one effect report (SDL's 47-byte `DS5EffectsState_t`) that makes a DualSense a plain pad
/// again: both triggers off, and with `speaker` the audio path back to the headset jack (the
/// speaker route at connect sent it to the speaker), as at exit (`pad_ds_clear_all`).
pub fn plain_effect(speaker: bool) -> [u8; 47] {
    let mut st = [0u8; 47];
    st[0] = 0x04 | 0x08; // right and left trigger effect
    st[10] = 0x05; // off
    st[21] = 0x05;
    if speaker {
        st[0] |= 0x80; // audio control: output path 0, the headset jack
    }
    st
}

/// Whether the speaker route was ever sent: not with `APH_DS_SPEAKER=0` or `APH_DS_DEVICE=0`
/// (`ds5_speaker_route`).
fn speaker_routed() -> bool {
    [b"APH_DS_SPEAKER".as_slice(), b"APH_DS_DEVICE"]
        .iter()
        .all(|k| {
            let v = crate::env::get(k);
            // SAFETY: null or a NUL-terminated value the env table keeps for good.
            v.is_null() || unsafe { *v.cast::<u8>() } != b'0'
        })
}

/// Makes player `port`'s DualSense, SDL pad `gc`, a plain pad: the effect and the LED go to
/// the pad `gc`, the colour is the player's (`port`). They differ once pads move up or are
/// swapped. The pad calls come in as closures so the tests can stand in for SDL.
fn plain(
    port: c_int,
    gc: c_int,
    speaker: bool,
    send: impl FnOnce(c_int, &[u8; 47]) -> bool,
    has_led: impl FnOnce(c_int) -> bool,
    set_led: impl FnOnce(c_int, [u8; 3]),
) {
    if !send(gc, &plain_effect(speaker)) {
        eprintln!("[ds-plus] port {port}: plain-pad effect not sent");
    }
    if has_led(gc) {
        set_led(gc, plain_led(port));
    }
    eprintln!(
        "[ds-plus] port {port}: DualSense Plus off, a plain pad (triggers off, light bar SDL's)"
    );
}

/// DualSense Plus turned off for player `port`, whose DualSense is SDL pad `gc`: the pad gets
/// its triggers slack, its audio path back to the jack and player `port`'s SDL colour on the
/// light bar ([`plain`]).
pub fn make_plain(port: c_int, gc: usize) {
    use crate::pad::dev;
    plain(
        port,
        c_int::try_from(gc).unwrap_or(c_int::MAX),
        speaker_routed(),
        |d, st| usize::try_from(d).is_ok_and(|d| dev::send_effect(d, st)),
        |d| usize::try_from(d).is_ok_and(dev::has_led),
        |d, c| {
            if let Ok(d) = usize::try_from(d) {
                dev::set_led(d, c);
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    // Each test takes its own port: the table is shared across the test threads.

    #[test]
    fn plain_sends_to_the_pad_and_colours_by_the_player() {
        use std::cell::RefCell;
        let calls = RefCell::new(Vec::new());
        // Player 0 on SDL pad 1 (pads moved up or swapped).
        plain(
            0,
            1,
            false,
            |d, st| {
                calls.borrow_mut().push(("send", d, [st[0], 0, 0]));
                true
            },
            |d| {
                calls.borrow_mut().push(("has", d, [0; 3]));
                true
            },
            |d, c| calls.borrow_mut().push(("led", d, c)),
        );
        assert_eq!(
            calls.into_inner(),
            [
                ("send", 1, [0x0C, 0, 0]),
                ("has", 1, [0; 3]),
                ("led", 1, plain_led(0)),
            ]
        );
    }

    #[test]
    fn a_new_port_reports_no_change_then_follows_the_switch() {
        let p = 0;
        assert_eq!(change(p, false), Change::Same);
        assert_eq!(change(p, false), Change::Same);
        assert_eq!(change(p, true), Change::On);
        assert_eq!(change(p, true), Change::Same);
        assert_eq!(change(p, false), Change::Off);
        assert_eq!(change(p, false), Change::Same);
    }

    #[test]
    fn setup_records_the_value_so_the_next_poll_is_quiet() {
        let p = 1;
        seen(p, true);
        assert_eq!(change(p, true), Change::Same);
        assert_eq!(change(p, false), Change::Off);
        seen(p, true); // a pad moved up onto the port, set up with the switch on
        assert_eq!(change(p, true), Change::Same);
    }

    #[test]
    fn ports_outside_the_table_never_change() {
        assert_eq!(change(-1, true), Change::Same);
        assert_eq!(change(99, true), Change::Same);
        seen(99, true);
        assert_eq!(change(99, false).code(), 0);
    }

    #[test]
    fn the_c_codes() {
        let p = 2;
        assert_eq!(change(p, true).code(), 0);
        assert_eq!(change(p, false).code(), 2);
        assert_eq!(change(p, true).code(), 1);
    }

    #[test]
    fn plain_colours_are_sdls_player_colours() {
        assert_eq!(plain_led(0), [0x00, 0x00, 0x40]);
        assert_eq!(plain_led(1), [0x40, 0x00, 0x00]);
        assert_eq!(plain_led(3), [0x20, 0x00, 0x20]);
        assert_eq!(plain_led(7), plain_led(0));
        assert_eq!(plain_led(-1), plain_led(0)); // SDL: no player is player 1
        assert_eq!(plain_led(2), [0x00, 0x40, 0x00]);
    }

    #[test]
    fn the_plain_effect_frees_both_triggers_and_the_jack_only_if_routed() {
        let e = plain_effect(true);
        assert_eq!((e[0], e[10], e[21], e[7]), (0x8C, 0x05, 0x05, 0));
        let e = plain_effect(false);
        assert_eq!(e[0], 0x0C);
        assert!(
            e.iter()
                .enumerate()
                .all(|(i, &b)| matches!(i, 0 | 10 | 21) || b == 0)
        );
    }

    #[test]
    fn the_row_says_when_the_speaker_waits_for_a_restart() {
        assert_eq!(value(true, true), c"On");
        assert!(value(true, false).to_bytes().ends_with(b"after restart"));
        assert!(value(false, true).to_bytes().starts_with(b"Off"));
        assert_eq!(value(false, false), value(false, true));
    }
}
