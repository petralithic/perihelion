//! On-screen touch controls. The game brings them, with its own layout and gestures, and hands
//! them over once with [`install`]; without any, touch is off.
//!
//! The runtime reads them in three places: the pad poll takes buttons, sticks and camera motion,
//! the host UI draws the buttons that have pictures, and the renderer's overlay draws the rest.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

/// `tc_button` (`touch_controls.h`): a button of the layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Button {
    /// The centre, 0 to 1 across the frame.
    pub x: f32,
    pub y: f32,
    /// The radius, as a fraction of the frame's height.
    pub r: f32,
    /// `TC_SHAPE_*`.
    pub shape: c_int,
    /// Its `CELL_PAD_CTRL_*` bit; 0 for the sticks.
    pub mask: u16,
}

/// What the touches do to the pad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Input {
    /// `CELL_PAD_CTRL_*`.
    pub buttons: u16,
    /// Left x, left y, right x, right y; 128 is the centre.
    pub sticks: [u8; 4],
    /// A finger is down.
    pub finger: bool,
}

impl Default for Input {
    fn default() -> Self {
        Self {
            buttons: 0,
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
    //! `touch_controls.h`, for `rsx_vulkan_backend.c`'s overlay and event loop.
    use super::{Button, Controls, Held, Stick, c_int, c_void, controls};

    /// `int touch_controls_active(void)`
    #[unsafe(no_mangle)]
    pub extern "C" fn touch_controls_active() -> c_int {
        super::active().is_some().into()
    }

    /// `int touch_controls_layout(const tc_button** out)`: the count.
    ///
    /// # Safety
    ///
    /// `out` is writable.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn touch_controls_layout(out: *mut *const Button) -> c_int {
        let layout = controls().map_or(&[][..], |c| c.layout());
        // SAFETY: the caller's contract.
        unsafe { out.write(layout.as_ptr()) };
        layout.len() as c_int
    }

    /// `void touch_controls_shown(uint32_t* pressed, int* active, float* ax, float* ay, float* tx,
    /// float* ty)`
    ///
    /// # Safety
    ///
    /// Every pointer is writable.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn touch_controls_shown(
        pressed: *mut u32,
        active: *mut c_int,
        ax: *mut f32,
        ay: *mut f32,
        tx: *mut f32,
        ty: *mut f32,
    ) {
        let held = controls().map_or_else(Held::default, Controls::held);
        let Stick { anchor, thumb } = held.stick.unwrap_or_default();
        // SAFETY: the caller's contract.
        unsafe {
            pressed.write(held.buttons);
            active.write(held.stick.is_some().into());
            ax.write(anchor[0]);
            ay.write(anchor[1]);
            tx.write(thumb[0]);
            ty.write(thumb[1]);
        }
    }

    /// `void touch_controls_set_frame(float x0, float y0, float x1, float y1, float aspect)`
    #[unsafe(no_mangle)]
    pub extern "C" fn touch_controls_set_frame(x0: f32, y0: f32, x1: f32, y1: f32, aspect: f32) {
        if let Some(c) = controls() {
            c.set_frame([x0, y0, x1, y1], aspect);
        }
    }

    /// `float touch_controls_opacity(void)`
    #[unsafe(no_mangle)]
    pub extern "C" fn touch_controls_opacity() -> f32 {
        controls().map_or(1.0, Controls::opacity)
    }

    /// `int touch_controls_icon(const tc_button* k)`: -1 for none.
    ///
    /// # Safety
    ///
    /// `button` points into the layout.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn touch_controls_icon(button: *const Button) -> c_int {
        let icon = |c: &dyn Controls| {
            // SAFETY: the caller's contract.
            let i = unsafe { button.offset_from(c.layout().as_ptr()) };
            c.icon(usize::try_from(i).ok()?)
        };
        controls().and_then(icon).map_or(-1, |i| i as c_int)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::null;
    use std::sync::Mutex;

    const LAYOUT: [Button; 2] = [
        Button {
            x: 0.25,
            y: 0.75,
            r: 0.1,
            shape: 9,
            mask: 0,
        },
        Button {
            x: 0.9,
            y: 0.8,
            r: 0.05,
            shape: 0,
            mask: 0x4000,
        },
    ];

    /// Controls that are never up, so installing them changes nothing for other tests.
    struct Hidden(Mutex<[f32; 4]>);

    impl Controls for Hidden {
        fn active(&self) -> bool {
            false
        }
        fn set_mode(&self, _: i32) {}
        fn set_gamepad(&self, _: bool) {}
        fn set_frame(&self, frame: [f32; 4], aspect: f32) {
            assert!(aspect > 1.0);
            *self.0.lock().expect("lock") = frame;
        }
        fn frame(&self) -> [f32; 4] {
            *self.0.lock().expect("lock")
        }
        fn layout(&self) -> &[Button] {
            &LAYOUT
        }
        fn icon(&self, i: usize) -> Option<usize> {
            (i == 1).then_some(3)
        }
        fn opacity(&self) -> f32 {
            0.35
        }
        fn held(&self) -> Held {
            Held {
                buttons: 0b10,
                stick: Some(Stick {
                    anchor: [0.1, 0.2],
                    thumb: [0.3, 0.4],
                }),
            }
        }
        fn poll(&self, _: f32) -> Input {
            Input::default()
        }
        fn look(&self) -> Option<(i32, i32)> {
            None
        }
        fn reset(&self) {}
        unsafe fn event(&self, _: *const c_void) {}
    }

    /// The renderer's C sees nothing without controls, and the game's once they are in.
    #[test]
    fn the_overlay_reads_the_games_controls() {
        static HIDDEN: Hidden = Hidden(Mutex::new([0.0; 4]));
        let shown = || {
            let (mut pressed, mut active, mut v) = (9u32, 9, [9.0f32; 4]);
            let [ax, ay, tx, ty] = &mut v;
            // SAFETY: writable locals.
            unsafe { ffi::touch_controls_shown(&raw mut pressed, &raw mut active, ax, ay, tx, ty) };
            (pressed, active, v)
        };
        let mut layout = null();
        // SAFETY: a writable local.
        assert_eq!(unsafe { ffi::touch_controls_layout(&raw mut layout) }, 0);
        assert_eq!(shown(), (0, 0, [0.0; 4]));

        assert!(install(&HIDDEN) && !install(&HIDDEN));
        // SAFETY: a writable local.
        assert_eq!(unsafe { ffi::touch_controls_layout(&raw mut layout) }, 2);
        // SAFETY: the two buttons of the layout just given.
        unsafe {
            assert_eq!(*layout.add(1), LAYOUT[1]);
            assert_eq!(ffi::touch_controls_icon(layout), -1);
            assert_eq!(ffi::touch_controls_icon(layout.add(1)), 3);
        }
        assert_eq!(shown(), (0b10, 1, [0.1, 0.2, 0.3, 0.4]));
        ffi::touch_controls_set_frame(0.0, 0.1, 1.0, 0.9, 1.5);
        assert_eq!(HIDDEN.frame(), [0.0, 0.1, 1.0, 0.9]);
        assert_eq!(ffi::touch_controls_active(), 0);
        assert!(active().is_none());
    }
}
