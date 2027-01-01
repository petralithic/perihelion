//! On-screen touch controls. The game brings them, with its own layout and gestures, and hands
//! them over once with [`install`]; without any, touch is off.
//!
//! The runtime reads them in three places: the pad poll takes buttons, sticks and camera motion,
//! the host UI draws the buttons that have pictures, and the renderer's overlay draws the rest.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

/// A button of the layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Button {
    /// The centre, 0 to 1 across the frame.
    pub x: f32,
    pub y: f32,
    /// The radius, as a fraction of the frame's height; 0 when the player hid it.
    pub r: f32,
    /// What it shows: the four symbols (cross, circle, square, triangle), the four arrows (up,
    /// down, left, right), a pill with a name or sign, the left stick, fire, the right stick; 0
    /// to 11.
    pub shape: i32,
    /// Its `CELL_PAD_CTRL_*` bit; 0 for the sticks.
    pub mask: u16,
}

/// What the touches do to the pad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Input {
    /// `CELL_PAD_CTRL_*`.
    pub buttons: u16,
    /// The same bits, held by another control for as long as it is used, such as a stick pushed
    /// all the way: never a press for a button set to press on, press off ([`crate::hold`]).
    pub held: u16,
    /// Left x, left y, right x, right y; 128 is the centre.
    pub sticks: [u8; 4],
    /// A finger is down.
    pub finger: bool,
}

impl Default for Input {
    fn default() -> Self {
        Self {
            buttons: 0,
            held: 0,
            sticks: [128; 4],
            finger: false,
        }
    }
}

/// What the overlay shows as held.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Held {
    /// A bit for each button of the layout.
    pub buttons: u32,
    /// The left stick, while a finger is on it.
    pub stick: Option<Stick>,
    /// The same for the right one.
    pub right_stick: Option<Stick>,
}

/// Where a finger put a stick down, and where it is now; 0 to 1 across the frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stick {
    pub anchor: [f32; 2],
    pub thumb: [f32; 2],
}

/// A game's touch controls. Every call may come from any thread.
pub trait Controls: Sync {
    /// Whether they are drawn and polled this frame.
    fn active(&self) -> bool;
    /// The in-game setting: 0 off, 1 hidden while a gamepad is connected, 2 always.
    fn set_mode(&self, mode: i32);
    fn set_gamepad(&self, connected: bool);
    /// Where the frame is on the screen (left, top, right, bottom, 0 to 1) and its shape there,
    /// width over height in pixels.
    fn set_frame(&self, frame: [f32; 4], aspect: f32);
    /// The frame as last set.
    fn frame(&self) -> [f32; 4];
    /// The same buttons every call.
    fn layout(&self) -> &[Button];
    /// The picture (`TC_ICON_*`) button `i` of the layout is drawn with, if it has one.
    fn icon(&self, i: usize) -> Option<usize>;
    /// 0.05 to 1.
    fn opacity(&self) -> f32;
    fn held(&self) -> Held;
    /// The pad poll. `aspect` is the frame's width over its height.
    fn poll(&self, aspect: f32) -> Input;
    /// Camera motion since the last call, in mouse counts. `None` while touch is not the pointer.
    fn look(&self) -> Option<(i32, i32)>;
    /// Forgets every finger and the camera motion not taken yet.
    fn reset(&self);
    /// An event of the window's loop. It ignores all but touches.
    ///
    /// # Safety
    ///
    /// `event` points at a whole `SDL_Event`.
    unsafe fn event(&self, event: *const c_void);
}

static CONTROLS: OnceLock<&'static dyn Controls> = OnceLock::new();

/// Gives the runtime the game's touch controls. False if it has some already.
pub fn install(controls: &'static dyn Controls) -> bool {
    CONTROLS.set(controls).is_ok()
}

/// The game's touch controls.
#[must_use]
pub fn controls() -> Option<&'static dyn Controls> {
    CONTROLS.get().copied()
}

/// The game's touch controls while they are up.
#[must_use]
pub fn active() -> Option<&'static dyn Controls> {
    controls().filter(|c| c.active())
}

pub mod ffi {
    //! `touch_controls.h`, for the window's event loop (`vulkan::start::events`).
    use super::{c_int, c_void, controls};

    /// `int touch_controls_active(void)`
    #[unsafe(no_mangle)]
    pub extern "C" fn touch_controls_active() -> c_int {
        super::active().is_some().into()
    }

    /// `void touch_controls_event(const union SDL_Event* e)`
    ///
    /// # Safety
    ///
    /// `event` is null or points at a whole `SDL_Event`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn touch_controls_event(event: *const c_void) {
        if let Some(c) = controls().filter(|_| !event.is_null()) {
            // SAFETY: the caller's contract.
            unsafe { c.event(event) };
        }
    }
}
