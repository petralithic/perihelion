//! What cellPad reads from and sends to the host: the controllers (SDL, [`crate::pad`]), the
//! keyboard and mouse, the settings, the game's camera and weapon hooks and the touch controls.
//!
//! Everything goes through one [`Host`], so the pad logic runs the same against the real
//! machine ([`Live`]) and against a scripted one (the tests, the parity and replay benches;
//! [`set`]). A method's default answers as a machine with nothing plugged in.

use crate::host_options::HostOptions;
use crate::pad::Event;
use std::sync::OnceLock;

/// SDL2's controller types (`SDL_GameControllerType`), as [`crate::pad::sdl2_type`] gives them.
pub mod kind {
    pub const PS3: i32 = 3;
    pub const PS4: i32 = 4;
    pub const SWITCH_PRO: i32 = 5;
    pub const PS5: i32 = 7;
    pub const JOYCON_LEFT: i32 = 11;
    pub const JOYCON_PAIR: i32 = 13;
}

/// One controller as a poll reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    /// Bit `n`: SDL button `n` (SDL2's numbering, 0-20) is down.
    pub buttons: u32,
    /// Left x, left y, right x, right y (-32768..32767), left and right trigger (0..32767).
    pub axes: [i32; 6],
    /// [`kind`].
    pub kind: i32,
    /// The device reads as attached (false for a moment through a USB or Bluetooth hiccup).
    pub attached: bool,
}

pub use crate::touch::Input as Touch;

/// The host side of cellPad. Ports are 0-3 ([`crate::pad::PORTS`]).
#[allow(unused_variables, reason = "the defaults ignore what they are told")]
pub trait Host: Sync {
    // ---- the controllers ----
    /// Starts the gamepad subsystem; false without one.
    fn init(&self) -> bool {
        false
    }
    /// One poll's housekeeping: the controllers read, hot-plugs applied. What changed, in order.
    fn update(&self) -> Vec<(Event, usize)> {
        Vec::new()
    }
    /// Every controller closed, its rumble stopped.
    fn shutdown(&self) {}
    /// The controller on `port`, or `None` for an empty port.
    fn snapshot(&self, port: usize) -> Option<Snapshot> {
        None
    }
    fn name(&self, port: usize) -> String {
        String::new()
    }
    /// SDL's GUID driver byte (`b'x'` XInput, `b'h'` HIDAPI, ...).
    fn driver(&self, port: usize) -> u8 {
        0
    }
    fn rumble(&self, port: usize, lo: u16, hi: u16, ms: u32) {}
    fn rumble_triggers(&self, port: usize, left: u16, right: u16, ms: u32) {}
    fn has_rumble_triggers(&self, port: usize) -> bool {
        false
    }
    fn has_led(&self, port: usize) -> bool {
        false
    }
    fn set_led(&self, port: usize, rgb: [u8; 3]) {}
    fn set_player(&self, port: usize, index: usize) {}
    /// A DualSense effect report (SDL's 47-byte `DS5EffectsState_t`); false when it failed.
    fn send_effect(&self, port: usize, effect: &[u8; 47]) -> bool {
        false
    }
    /// The last error SDL gave.
    fn error(&self) -> String {
        String::new()
    }
    /// Turns on the accelerometer and gyro; false when the controller lacks either.
    fn enable_motion(&self, port: usize) -> bool {
        false
    }
    /// Accelerometer (m/s²) and gyro (rad/s), when they read.
    fn motion(&self, port: usize) -> Option<([f32; 3], [f32; 3])> {
        None
    }
    /// The newest DualSense input report from a second HID handle: `Ok(n)` bytes (0: none
    /// new), `Err(true)` no DualSense, `Err(false)` it went away.
    fn hid_read(&self, buf: &mut [u8]) -> Result<usize, bool> {
        Err(true)
    }
    /// SDL's button number for `name`, or -1.
    fn button_from_string(&self, name: &str) -> i32 {
        -1
    }
    fn string_for_button(&self, button: i32) -> String {
        String::new()
    }

    // ---- keyboard, mouse, window ----
    fn keyboard_focus(&self) -> bool {
        false
    }
    /// Whether scancode `key` is down (only asked while the keyboard is focused).
    fn key(&self, key: usize) -> bool {
        false
    }
    /// The scancode for a key name, or 0.
    fn scancode(&self, name: &str) -> i32 {
        0
    }
    /// SDL's video is up (there is a window).
    fn video(&self) -> bool {
        false
    }
    fn display_size(&self) -> Option<(i32, i32)> {
        None
    }
    /// Mouse motion, wheel and buttons since the last take, and whether the camera has the
    /// mouse.
    fn mouse_take(&self) -> (i32, i32, i32, u32, bool) {
        (0, 0, 0, 0, false)
    }
    /// The test hook holds `key` (any key for -1).
    fn test_key(&self, key: i32) -> bool {
        false
    }
    /// Offscreen runs: the test hook's script, read where the window's loop would.
    fn poll_script(&self) {}

    // ---- clocks ----
    /// Milliseconds on a monotonic clock.
    fn now_ms(&self) -> u64 {
        0
    }
    /// SDL's performance clock in nanoseconds, as the game's camera hooks read it.
    fn perf_ns(&self) -> u64 {
        self.now_ms() * 1_000_000
    }
    /// The guest's clock in milliseconds (`ps3_qpc_us / 1000`).
    fn guest_ms(&self) -> u64 {
        self.now_ms()
    }

    // ---- settings and the host menu ----
    fn options(&self) -> HostOptions {
        HostOptions::default()
    }
    /// The host's settings menu has the input.
    fn capturing(&self) -> bool {
        false
    }
    fn request_menu(&self) {}
    /// START went down: true when the host shows its cutscene card for it instead.
    fn cutscene_start(&self) -> bool {
        false
    }
    /// Startup shader compile: the game sees the pad at rest.
    fn prewarm_held(&self) -> bool {
        false
    }
    fn prewarm_skip(&self) {}

    // ---- the game's hooks ----
    /// A hooked camera updated recently (the game is in play).
    fn camera_active(&self, now_ns: u64) -> bool {
        false
    }
    /// Mouse motion into the cameras; returns the right-stick push.
    #[allow(clippy::too_many_arguments, reason = "the game's hook")]
    fn mouse_feed(
        &self,
        now_ns: u64,
        dx: i32,
        dy: i32,
        captured: bool,
        sens: f32,
        invert: bool,
        to_stick: bool,
    ) -> [f32; 2] {
        [0.0; 2]
    }
    /// A right-stick byte from key and mouse pushes.
    fn stick_byte(&self, keys: f32, mouse: f32) -> u8 {
        128
    }
    /// Held buttons as toggles ([`crate::hold`]).
    fn hold_toggles(&self, modes: u32, in_play: bool, s: &mut crate::hold::Shoulders) {}
    /// Weapon events have arrived ([`crate::ds_trigger`]).
    fn weapon_events(&self) -> bool {
        false
    }
    fn weapon_reapply(&self) {}
    /// The weapon trigger effect to send now, if any.
    fn weapon_poll(&self, now_ms: u64, strength_pct: i32) -> Option<[u8; 47]> {
        None
    }
    /// Fire gates: 0 release, 1 keep the mapping's answer, 2 press.
    fn weapon_fire(&self, pull: i32, now_ms: u64) -> i32 {
        1
    }
    fn kbm_fire(&self, held: bool, now_ms: u64) -> i32 {
        1
    }
    /// -1 without a Force Touch trackpad.
    fn trackpad_fire(&self, held: bool, now_ms: u64) -> i32 {
        -1
    }
    /// The DualSense's rumble goes to the audio haptics (cellAudio) instead of the motors.
    fn ds_haptics(&self) -> bool {
        false
    }
    /// The game's motors, for the audio haptics.
    fn haptics_motors(&self, large: u8, small: u8, now_ms: u64) {}
    fn haptics_strength(&self, percent: i32) {}
    fn ds_plus_seen(&self, port: usize, plus: bool) {}
    /// 0 same as last poll, 1 turned on, 2 off.
    fn ds_plus_change(&self, port: usize, plus: bool) -> i32 {
        0
    }
    fn ds_plus_plain(&self, port: usize) {}

    // ---- touch controls ----
    fn touch_set_gamepad(&self, connected: bool) {}
    fn touch_active(&self) -> bool {
        false
    }
    fn touch_poll(&self, aspect: f32) -> Touch {
        Touch {
            sticks: [128; 4],
            ..Touch::default()
        }
    }
    /// Camera swipe since the last call, while the controls are up.
    fn touch_look(&self) -> Option<(i32, i32)> {
        None
    }
    fn touch_reset(&self) {}

    /// The Android companion's step: buttons and maybe a left stick to merge into port 0.
    fn companion(
        &self,
        physical: u16,
        sticks: [u8; 4],
        modal: bool,
    ) -> Option<(u16, Option<[u8; 2]>)> {
        None
    }
}

static HOST: OnceLock<&'static dyn Host> = OnceLock::new();

/// The host cellPad runs against: [`Live`] unless [`set`] chose another first.
pub fn get() -> &'static dyn Host {
    *HOST.get_or_init(default)
}

/// Runs cellPad against `host` (a bench or harness), before its first use. False when it
/// already runs against another.
pub fn set(host: &'static dyn Host) -> bool {
    HOST.set(host).is_ok()
}

#[cfg(not(test))]
fn default() -> &'static dyn Host {
    &Live
}

#[cfg(test)]
fn default() -> &'static dyn Host {
    &*super::tests::FAKE
}

/// The machine: SDL3 through [`crate::pad`], the runtime's settings and input, and the game's
/// hooks.
#[cfg(not(test))]
pub struct Live;

#[cfg(not(test))]
mod live {
    use super::{Event, Host, HostOptions, Live, Snapshot, Touch};
    use crate::pad::dev;
    use crate::touch;
    use std::ffi::c_int;
    use std::sync::OnceLock;
    use std::time::Instant;

    unsafe extern "C" {
        // The game (Aphelion: game/desktop_mouse.cpp, crates/engine).
        fn aph_mouse_feed(
            now: u64,
            dx: c_int,
            dy: c_int,
            capture: c_int,
            sensitivity: f32,
            invert: c_int,
            mouse_to_stick: c_int,
            push: *mut f32,
        );
        fn aph_stick_byte(keys: f32, mouse: f32) -> c_int;
        fn aph_camera_active(now_ns: u64) -> c_int;
        // cellAudio.c: audio haptics carry a DualSense's rumble.
        static g_aph_ds_haptics: std::sync::atomic::AtomicI32;
        static g_aph_rumble_lg: std::sync::atomic::AtomicI32;
        static g_aph_rumble_sm: std::sync::atomic::AtomicI32;
        static g_aph_rumble_ms: std::sync::atomic::AtomicU64;
        // cellGcmSys.c.
        fn ps3_qpc_us() -> u64;
    }
    #[cfg(target_os = "android")]
    unsafe extern "C" {
        fn aph_companion_step(
            mask: *mut u32,
            sticks: *mut c_int,
            ax: *mut u8,
            physical: u32,
            physical_ax: *const u8,
            modal: c_int,
        ) -> c_int;
    }

    fn port(p: usize) -> c_int {
        c_int::try_from(p).unwrap_or(c_int::MAX)
    }

    impl Host for Live {
        fn init(&self) -> bool {
            crate::pad::init_ports()
        }
        fn update(&self) -> Vec<(Event, usize)> {
            let r = crate::rsx::host_events::drain_ranges(crate::rsx::host_events::pumps());
            let flat: Vec<u32> = r.iter().flat_map(|&(lo, hi)| [lo, hi]).collect();
            crate::pad::update(&flat)
        }
        fn shutdown(&self) {
            crate::pad::shutdown();
        }
        fn snapshot(&self, p: usize) -> Option<Snapshot> {
            crate::pad::snapshot(p)
        }
        fn name(&self, p: usize) -> String {
            dev::name(p)
        }
        fn driver(&self, p: usize) -> u8 {
            dev::driver(p)
        }
        fn rumble(&self, p: usize, lo: u16, hi: u16, ms: u32) {
            dev::rumble(p, lo, hi, ms);
        }
        fn rumble_triggers(&self, p: usize, l: u16, r: u16, ms: u32) {
            dev::rumble_triggers(p, l, r, ms);
        }
        fn has_rumble_triggers(&self, p: usize) -> bool {
            dev::has_rumble_triggers(p)
        }
        fn has_led(&self, p: usize) -> bool {
            dev::has_led(p)
        }
        fn set_led(&self, p: usize, rgb: [u8; 3]) {
            dev::set_led(p, rgb);
        }
        fn set_player(&self, p: usize, index: usize) {
            dev::set_player(p, index);
        }
        fn send_effect(&self, p: usize, e: &[u8; 47]) -> bool {
            dev::send_effect(p, e)
        }
        fn error(&self) -> String {
            dev::error()
        }
        fn enable_motion(&self, p: usize) -> bool {
            dev::enable_motion(p)
        }
        fn motion(&self, p: usize) -> Option<([f32; 3], [f32; 3])> {
            dev::motion(p)
        }
        fn hid_read(&self, buf: &mut [u8]) -> Result<usize, bool> {
            crate::pad::hid_latest(buf).map(Option::unwrap_or_default)
        }
        fn button_from_string(&self, name: &str) -> i32 {
            dev::button_from_string(name)
        }
        fn string_for_button(&self, b: i32) -> String {
            dev::string_for_button(b)
        }
        fn keyboard_focus(&self) -> bool {
            dev::keyboard_focus()
        }
        fn key(&self, key: usize) -> bool {
            dev::key(key)
        }
        fn scancode(&self, name: &str) -> i32 {
            dev::scancode(name)
        }
        fn video(&self) -> bool {
            dev::video()
        }
        fn display_size(&self) -> Option<(i32, i32)> {
            dev::display_size()
        }
        fn mouse_take(&self) -> (i32, i32, i32, u32, bool) {
            crate::host_input::take()
        }
        fn test_key(&self, key: i32) -> bool {
            crate::host_input::test_key(key)
        }
        fn poll_script(&self) {
            crate::host_ui::script::poll();
        }
        fn now_ms(&self) -> u64 {
            static T0: OnceLock<Instant> = OnceLock::new();
            // One past the start, so 0 can mean "never".
            u64::try_from(T0.get_or_init(Instant::now).elapsed().as_millis()).unwrap_or(u64::MAX)
                + 1
        }
        fn perf_ns(&self) -> u64 {
            dev::perf_ns()
        }
        fn guest_ms(&self) -> u64 {
            // SAFETY: plain C call.
            (unsafe { ps3_qpc_us() }) / 1000
        }
        fn options(&self) -> HostOptions {
            crate::host_ui::options()
        }
        fn capturing(&self) -> bool {
            crate::host_ui::capturing()
        }
        fn cutscene_start(&self) -> bool {
            crate::host_ui::cutscene::start_pressed()
        }
        fn request_menu(&self) {
            crate::host_ui::script::rsx_host_ui_request_menu();
        }
        fn prewarm_held(&self) -> bool {
            crate::prewarm::ffi::held()
        }
        fn prewarm_skip(&self) {
            crate::prewarm::ffi::phl_prewarm_request_skip();
        }
        fn camera_active(&self, now_ns: u64) -> bool {
            // SAFETY: the game's hook, a plain call.
            unsafe { aph_camera_active(now_ns) != 0 }
        }
        fn mouse_feed(
            &self,
            now_ns: u64,
            dx: i32,
            dy: i32,
            captured: bool,
            sens: f32,
            invert: bool,
            to_stick: bool,
        ) -> [f32; 2] {
            let mut push = [0.0f32; 2];
            // SAFETY: the game's hook; `push` has room for two floats.
            unsafe {
                aph_mouse_feed(
                    now_ns,
                    dx,
                    dy,
                    c_int::from(captured),
                    sens,
                    c_int::from(invert),
                    c_int::from(to_stick),
                    push.as_mut_ptr(),
                );
            }
            push
        }
        fn stick_byte(&self, keys: f32, mouse: f32) -> u8 {
            // SAFETY: the game's hook, a plain call.
            u8::try_from(unsafe { aph_stick_byte(keys, mouse) }.clamp(0, 255)).unwrap_or(128)
        }
        fn hold_toggles(&self, modes: u32, in_play: bool, s: &mut crate::hold::Shoulders) {
            crate::hold::apply(modes, in_play, s);
        }
        fn weapon_events(&self) -> bool {
            crate::ds_trigger::weapon_events()
        }
        fn weapon_reapply(&self) {
            crate::ds_trigger::weapon_reapply();
        }
        fn weapon_poll(&self, now_ms: u64, pct: i32) -> Option<[u8; 47]> {
            crate::ds_trigger::weapon_poll(now_ms, pct)
        }
        fn weapon_fire(&self, pull: i32, now_ms: u64) -> i32 {
            crate::ds_trigger::weapon_fire(pull, now_ms)
        }
        fn kbm_fire(&self, held: bool, now_ms: u64) -> i32 {
            crate::ds_trigger::kbm_fire_gate(held, now_ms)
        }
        fn trackpad_fire(&self, held: bool, now_ms: u64) -> i32 {
            crate::trackpad::trackpad_fire(held, now_ms)
        }
        fn ds_haptics(&self) -> bool {
            // SAFETY: cellAudio.c's flag, an int read atomically.
            unsafe { g_aph_ds_haptics.load(std::sync::atomic::Ordering::Relaxed) != 0 }
        }
        fn haptics_motors(&self, large: u8, small: u8, now_ms: u64) {
            use std::sync::atomic::Ordering::Relaxed;
            // SAFETY: cellAudio.c's motor words, written atomically.
            unsafe {
                g_aph_rumble_lg.store(i32::from(large), Relaxed);
                g_aph_rumble_sm.store(i32::from(small), Relaxed);
                g_aph_rumble_ms.store(now_ms, Relaxed);
            }
        }
        fn haptics_strength(&self, percent: i32) {
            crate::haptics::set_strength(percent);
        }
        fn ds_plus_seen(&self, p: usize, plus: bool) {
            crate::ds_plus::seen(port(p), plus);
        }
        fn ds_plus_change(&self, p: usize, plus: bool) -> i32 {
            crate::ds_plus::change(port(p), plus).code()
        }
        fn ds_plus_plain(&self, p: usize) {
            crate::ds_plus::make_plain(port(p), p);
        }
        fn touch_set_gamepad(&self, connected: bool) {
            if let Some(t) = touch::controls() {
                t.set_gamepad(connected);
            }
        }
        fn touch_active(&self) -> bool {
            touch::active().is_some()
        }
        fn touch_poll(&self, aspect: f32) -> Touch {
            touch::controls()
                .map(|t| t.poll(aspect))
                .unwrap_or_default()
        }
        fn touch_look(&self) -> Option<(i32, i32)> {
            touch::controls()?.look()
        }
        fn touch_reset(&self) {
            if let Some(t) = touch::controls() {
                t.reset();
            }
        }
        #[cfg(target_os = "android")]
        fn companion(
            &self,
            physical: u16,
            s: [u8; 4],
            modal: bool,
        ) -> Option<(u16, Option<[u8; 2]>)> {
            let (mut mask, mut sticks, mut ax) = (0u32, 0 as c_int, [128u8; 4]);
            // The companion takes lx, ly, rx, ry.
            let phys = [s[2], s[3], s[0], s[1]];
            // SAFETY: writable outputs and four readable bytes.
            let on = unsafe {
                aph_companion_step(
                    &raw mut mask,
                    &raw mut sticks,
                    ax.as_mut_ptr(),
                    u32::from(physical),
                    phys.as_ptr(),
                    c_int::from(modal),
                )
            } != 0;
            // The stick counts whether or not the step pressed anything (the C dropped it with
            // no buttons only by accident of its merge).
            let left = (sticks & 1 != 0).then_some([ax[0], ax[1]]);
            let buttons = if on {
                u16::try_from(mask & 0xFFFF).unwrap_or(0)
            } else {
                0
            };
            (on || left.is_some()).then_some((buttons, left))
        }
    }
}
