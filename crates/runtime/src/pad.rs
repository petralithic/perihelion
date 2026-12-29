//! The pads on SDL3 (ps3recomp `libs/input/cellPad.c`, its SDL2 GameController layer): which
//! controller sits on which PS3 port, hotplug, and every SDL call the pad code makes (buttons,
//! sticks, rumble, DualSense effects and light bar, motion sensors, the HID readback, controller
//! mappings, the keyboard). cellPad.c keeps the PS3 side (what the game reads, the DualSense
//! trigger profiles, the remaps) and asks here by port number.
//!
//! Ports: controllers take the first free port in the order they arrive, whatever SDL's device
//! order, and the ones after a controller that goes away move up, so the player always has port
//! 0. [`update`] returns each change for cellPad ([`Event`]).
//!
//! Numbering: buttons, axes, sensors, scancodes and event types are SDL2's and SDL3's alike;
//! controller types are returned in SDL2's numbering (`SDL_GameControllerType`), which cellPad.c
//! compares against.
//!
//! Only the pad thread calls in (cellPad's poll), as before with SDL2.

use std::ffi::{CStr, CString, c_char, c_float, c_int, c_void};
use std::sync::{Mutex, OnceLock};

/// Ports served.
pub const PORTS: usize = 4;

const INIT_GAMEPAD: u32 = 0x2000;
const INIT_VIDEO: u32 = 0x20;
const GETEVENT: c_int = 2;
/// Joystick and gamepad device added and removed (SDL2 and SDL3 alike).
const DEVICE_EVENTS: [u32; 4] = [0x605, 0x606, 0x653, 0x654];

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Guid {
    data: [u8; 16],
}

#[repr(C)]
#[derive(Default)]
struct Rect {
    x: c_int,
    y: c_int,
    w: c_int,
    h: c_int,
}

/// `SDL_hid_device_info`, as far as it is read.
#[repr(C)]
struct HidInfo {
    path: *const c_char,
    vendor_id: u16,
    product_id: u16,
    serial_number: *const c_void,
    release_number: u16,
    manufacturer_string: *const c_void,
    product_string: *const c_void,
    usage_page: u16,
    usage: u16,
    interface_number: c_int,
    interface_class: c_int,
    interface_subclass: c_int,
    interface_protocol: c_int,
    bus_type: c_int,
    next: *mut HidInfo,
}

type Gp = *mut c_void;

crate::sdl3::sdl3_fns!(
    /// The SDL3 calls the pads make.
    Sdl {
        was_init: unsafe extern "C" fn(u32) -> u32 = "SDL_WasInit",
        init_sub_system: unsafe extern "C" fn(u32) -> bool = "SDL_InitSubSystem",
        set_hint: unsafe extern "C" fn(*const c_char, *const c_char) -> bool = "SDL_SetHint",
        free: unsafe extern "C" fn(*mut c_void) = "SDL_free",
        get_ticks: unsafe extern "C" fn() -> u64 = "SDL_GetTicks",
        perf_counter: unsafe extern "C" fn() -> u64 = "SDL_GetPerformanceCounter",
        perf_frequency: unsafe extern "C" fn() -> u64 = "SDL_GetPerformanceFrequency",
        peep_events: unsafe extern "C" fn(*mut c_void, c_int, c_int, u32, u32) -> c_int = "SDL_PeepEvents",
        update_gamepads: unsafe extern "C" fn() = "SDL_UpdateGamepads",
        get_joysticks: unsafe extern "C" fn(*mut c_int) -> *mut u32 = "SDL_GetJoysticks",
        is_gamepad: unsafe extern "C" fn(u32) -> bool = "SDL_IsGamepad",
        joystick_type_for_id: unsafe extern "C" fn(u32) -> c_int = "SDL_GetJoystickTypeForID",
        open_joystick: unsafe extern "C" fn(u32) -> *mut c_void = "SDL_OpenJoystick",
        close_joystick: unsafe extern "C" fn(*mut c_void) = "SDL_CloseJoystick",
        joystick_axes: unsafe extern "C" fn(*mut c_void) -> c_int = "SDL_GetNumJoystickAxes",
        joystick_buttons: unsafe extern "C" fn(*mut c_void) -> c_int = "SDL_GetNumJoystickButtons",
        joystick_hats: unsafe extern "C" fn(*mut c_void) -> c_int = "SDL_GetNumJoystickHats",
        joystick_guid: unsafe extern "C" fn(*mut c_void) -> Guid = "SDL_GetJoystickGUID",
        joystick_name: unsafe extern "C" fn(*mut c_void) -> *const c_char = "SDL_GetJoystickName",
        guid_to_string: unsafe extern "C" fn(Guid, *mut c_char, c_int) = "SDL_GUIDToString",
        add_mapping: unsafe extern "C" fn(*const c_char) -> c_int = "SDL_AddGamepadMapping",
        add_mappings_file: unsafe extern "C" fn(*const c_char) -> c_int = "SDL_AddGamepadMappingsFromFile",
        base_path: unsafe extern "C" fn() -> *const c_char = "SDL_GetBasePath",
        open_gamepad: unsafe extern "C" fn(u32) -> Gp = "SDL_OpenGamepad",
        close_gamepad: unsafe extern "C" fn(Gp) = "SDL_CloseGamepad",
        connected: unsafe extern "C" fn(Gp) -> bool = "SDL_GamepadConnected",
        gamepad_type: unsafe extern "C" fn(Gp) -> c_int = "SDL_GetGamepadType",
        gamepad_name: unsafe extern "C" fn(Gp) -> *const c_char = "SDL_GetGamepadName",
        gamepad_joystick: unsafe extern "C" fn(Gp) -> *mut c_void = "SDL_GetGamepadJoystick",
        gamepad_mapping: unsafe extern "C" fn(Gp) -> *mut c_char = "SDL_GetGamepadMapping",
        gamepad_vendor: unsafe extern "C" fn(Gp) -> u16 = "SDL_GetGamepadVendor",
        gamepad_product: unsafe extern "C" fn(Gp) -> u16 = "SDL_GetGamepadProduct",
        gamepad_props: unsafe extern "C" fn(Gp) -> u32 = "SDL_GetGamepadProperties",
        bool_prop: unsafe extern "C" fn(u32, *const c_char, bool) -> bool = "SDL_GetBooleanProperty",
        button: unsafe extern "C" fn(Gp, c_int) -> bool = "SDL_GetGamepadButton",
        axis: unsafe extern "C" fn(Gp, c_int) -> i16 = "SDL_GetGamepadAxis",
        rumble: unsafe extern "C" fn(Gp, u16, u16, u32) -> bool = "SDL_RumbleGamepad",
        rumble_triggers: unsafe extern "C" fn(Gp, u16, u16, u32) -> bool = "SDL_RumbleGamepadTriggers",
        send_effect: unsafe extern "C" fn(Gp, *const c_void, c_int) -> bool = "SDL_SendGamepadEffect",
        set_led: unsafe extern "C" fn(Gp, u8, u8, u8) -> bool = "SDL_SetGamepadLED",
        set_player_index: unsafe extern "C" fn(Gp, c_int) -> bool = "SDL_SetGamepadPlayerIndex",
        has_sensor: unsafe extern "C" fn(Gp, c_int) -> bool = "SDL_GamepadHasSensor",
        set_sensor: unsafe extern "C" fn(Gp, c_int, bool) -> bool = "SDL_SetGamepadSensorEnabled",
        sensor_data: unsafe extern "C" fn(Gp, c_int, *mut c_float, c_int) -> bool = "SDL_GetGamepadSensorData",
        button_from_string: unsafe extern "C" fn(*const c_char) -> c_int = "SDL_GetGamepadButtonFromString",
        string_for_button: unsafe extern "C" fn(c_int) -> *const c_char = "SDL_GetGamepadStringForButton",
        keyboard_focus: unsafe extern "C" fn() -> *mut c_void = "SDL_GetKeyboardFocus",
        keyboard_state: unsafe extern "C" fn(*mut c_int) -> *const u8 = "SDL_GetKeyboardState",
        scancode_from_name: unsafe extern "C" fn(*const c_char) -> c_int = "SDL_GetScancodeFromName",
        primary_display: unsafe extern "C" fn() -> u32 = "SDL_GetPrimaryDisplay",
        display_bounds: unsafe extern "C" fn(u32, *mut Rect) -> bool = "SDL_GetDisplayBounds",
        hid_enumerate: unsafe extern "C" fn(u16, u16) -> *mut HidInfo = "SDL_hid_enumerate",
        hid_free: unsafe extern "C" fn(*mut HidInfo) = "SDL_hid_free_enumeration",
        hid_open_path: unsafe extern "C" fn(*const c_char) -> *mut c_void = "SDL_hid_open_path",
        hid_read_timeout: unsafe extern "C" fn(*mut c_void, *mut u8, usize, c_int) -> c_int = "SDL_hid_read_timeout",
        hid_close: unsafe extern "C" fn(*mut c_void) -> c_int = "SDL_hid_close",
    }
);

fn sdl() -> Option<&'static Sdl> {
    static SDL: OnceLock<Option<Sdl>> = OnceLock::new();
    SDL.get_or_init(Sdl::load).as_ref()
}

/// What changed on a port, for cellPad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A controller now sits on the port: clear its rumble and set it up.
    Attached = 0,
    /// The port's controller went away and the ones after it moved up a port: release the
    /// port's state and move the ports after it up too, then set up whatever now sits on them.
    Removed = 1,
}

struct Ports {
    pads: [Gp; PORTS],
    ids: [u32; PORTS],
    last_n: c_int,
    next_ms: u64,
    changed: bool,
    /// Joysticks already looked at for a generic mapping.
    tried: Vec<u32>,
    hid: *mut c_void,
}

// SAFETY: the SDL handles are only used under this lock, from the pad thread.
unsafe impl Send for Ports {}

static PORTS_STATE: Mutex<Ports> = Mutex::new(Ports {
    pads: [std::ptr::null_mut(); PORTS],
    ids: [0; PORTS],
    last_n: -1,
    next_ms: 0,
    changed: false,
    tried: Vec::new(),
    hid: std::ptr::null_mut(),
});

fn ports() -> std::sync::MutexGuard<'static, Ports> {
    PORTS_STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn pad(p: c_int) -> Option<(&'static Sdl, Gp)> {
    let s = sdl()?;
    let g = *ports().pads.get(usize::try_from(p).ok()?)?;
    (!g.is_null()).then_some((s, g))
}

/// SDL3's controller type in SDL2's numbering (`SDL_GameControllerType`).
#[must_use]
pub const fn sdl2_type(t: c_int) -> c_int {
    match t {
        2 => 1,   // Xbox 360
        3 => 2,   // Xbox One
        4 => 3,   // PS3
        5 => 4,   // PS4
        6 => 7,   // PS5
        7 => 5,   // Switch Pro
        8 => 11,  // Joy-Con left
        9 => 12,  // Joy-Con right
        10 => 13, // Joy-Con pair
        _ => 0,
    }
}

fn hint(s: &Sdl, name: &CStr, value: &CStr) {
    // SAFETY: two NUL-terminated strings.
    unsafe { (s.set_hint)(name.as_ptr(), value.as_ptr()) };
}

/// Starts SDL's gamepad subsystem with the pad thread's hints, then loads extra mappings.
/// `false` without SDL3.
pub fn init_ports() -> bool {
    let Some(s) = sdl() else {
        eprintln!("[cellPad] SDL3 not found in the process: no controllers");
        return false;
    };
    // Xbox pads through XInput, not Raw Input: Raw Input delivers buttons to a helper window
    // of the thread that started the subsystem, this one, which never pumps messages.
    hint(s, c"SDL_JOYSTICK_RAWINPUT", c"0");
    // Controllers are read by this poll only (SDL_UpdateGamepads), not in every event pump
    // of the window's thread, which then waited on SDL's joystick lock against this one.
    hint(s, c"SDL_AUTO_UPDATE_JOYSTICKS", c"0");
    hint(s, c"SDL_AUTO_UPDATE_SENSORS", c"0");
    // SAFETY: plain SDL3 calls.
    unsafe {
        if (s.was_init)(INIT_GAMEPAD) == 0 {
            // Input must not depend on focus: the game's window can belong to another process
            // (a launcher). The environment still wins over this.
            hint(s, c"SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", c"1");
            if !(s.init_sub_system)(INIT_GAMEPAD) {
                eprintln!(
                    "[cellPad] SDL gamepad init failed: {}",
                    crate::sdl3::error()
                );
            }
        }
    }
    load_mappings(s);
    true
}

/// Extra controller mappings: APH_CONTROLLER_DB=<file>, gamecontrollerdb.txt next to the
/// executable, and in the working folder.
fn load_mappings(s: &Sdl) {
    let add = |path: &str| -> c_int {
        let Ok(c) = CString::new(path) else { return 0 };
        // SAFETY: a NUL-terminated path.
        unsafe { (s.add_mappings_file)(c.as_ptr()) }
    };
    if let Ok(e) = std::env::var("APH_CONTROLLER_DB")
        && !e.is_empty()
    {
        add(&e);
    }
    // SAFETY: SDL's own string, kept by SDL.
    let base = unsafe { (s.base_path)() };
    if !base.is_null() {
        // SAFETY: as above.
        let path = format!(
            "{}gamecontrollerdb.txt",
            unsafe { CStr::from_ptr(base) }.to_string_lossy()
        );
        let k = add(&path);
        if k > 0 {
            eprintln!("[cellPad] {k} controller mappings from {path}");
        }
    }
    let k = add("gamecontrollerdb.txt");
    if k > 0 {
        eprintln!("[cellPad] {k} controller mappings from gamecontrollerdb.txt");
    }
}

/// Drains the joystick, gamepad and touch events the window's pump leaves (`ranges`, pairs of
/// first and last event type); a device event means a rescan now.
fn drain(s: &Sdl, st: &mut Ports, ranges: &[u32]) {
    let mut ev = [[0u8; 128]; 32];
    for &[lo, hi] in ranges.as_chunks::<2>().0 {
        loop {
            // SAFETY: room for 32 SDL_Events of 128 bytes.
            let got = unsafe { (s.peep_events)(ev.as_mut_ptr().cast(), 32, GETEVENT, lo, hi) };
            if got <= 0 {
                break;
            }
            for e in &ev[..usize::try_from(got).unwrap_or(0)] {
                let t = u32::from_ne_bytes([e[0], e[1], e[2], e[3]]);
                if DEVICE_EVENTS.contains(&t) {
                    st.changed = true;
                }
            }
        }
    }
}

/// A joystick SDL has no mapping for, that looks like a gamepad: the common DirectInput
/// layout (four face buttons, two shoulders, back and start, sticks on axes 0-3, a hat for the
/// d-pad). Each device is looked at once. A line in gamecontrollerdb.txt replaces the guess.
fn generic_mapping(s: &Sdl, tried: &mut Vec<u32>, id: u32) -> bool {
    // SAFETY: plain SDL3 calls; the joystick is closed before returning.
    unsafe {
        if tried.contains(&id) {
            return (s.is_gamepad)(id);
        }
        if tried.len() >= 16 {
            tried.remove(0);
        }
        tried.push(id);
        // Wheels, flight sticks, dance pads, guitars, drums, throttles: never a pad.
        if matches!((s.joystick_type_for_id)(id), 2 | 4 | 5 | 6 | 7 | 9) {
            return false;
        }
        let j = (s.open_joystick)(id);
        if j.is_null() {
            return false;
        }
        let (na, nb, nh) = (
            (s.joystick_axes)(j),
            (s.joystick_buttons)(j),
            (s.joystick_hats)(j),
        );
        let mut ok = false;
        if na >= 2 && nb >= 4 {
            let mut guid = [0 as c_char; 64];
            (s.guid_to_string)((s.joystick_guid)(j), guid.as_mut_ptr(), 64);
            let guid = CStr::from_ptr(guid.as_ptr()).to_string_lossy().into_owned();
            let name = (s.joystick_name)(j);
            let name = if name.is_null() {
                "?".into()
            } else {
                CStr::from_ptr(name).to_string_lossy()
            };
            let map = generic_layout(&guid, na, nb, nh);
            ok = CString::new(map).is_ok_and(|m| (s.add_mapping)(m.as_ptr()) >= 0);
            eprintln!(
                "[cellPad] \"{name}\" has no controller mapping: a generic layout ({na} axes, {nb} buttons, {nh} hats){}; a line for it in gamecontrollerdb.txt next to the game sets the real one",
                if ok { "" } else { " could not be applied" }
            );
        }
        (s.close_joystick)(j);
        ok && (s.is_gamepad)(id)
    }
}

/// The generic mapping line for a joystick with `na` axes, `nb` buttons and `nh` hats.
#[must_use]
pub fn generic_layout(guid: &str, na: c_int, nb: c_int, nh: c_int) -> String {
    let mut m = format!("{guid},Generic gamepad,a:b0,b:b1,x:b2,y:b3,leftx:a0,lefty:a1");
    if nb >= 6 {
        m.push_str(",leftshoulder:b4,rightshoulder:b5");
    }
    if nb >= 8 {
        m.push_str(",back:b6,start:b7");
    }
    if nb >= 10 {
        m.push_str(",leftstick:b8,rightstick:b9");
    }
    if na >= 4 {
        m.push_str(",rightx:a2,righty:a3");
    }
    if na >= 6 {
        m.push_str(",lefttrigger:a4,righttrigger:a5");
    }
    if nh >= 1 {
        m.push_str(",dpup:h0.1,dpright:h0.2,dpdown:h0.4,dpleft:h0.8");
    }
    m
}

/// New controllers onto free ports, mapped ones first and then a generic guess for port 0.
/// Scanned when the device count changes, on a device event, and once a second.
fn attach(s: &Sdl, st: &mut Ports, now: u64) -> Vec<usize> {
    let mut n: c_int = 0;
    // SAFETY: SDL's list of joystick ids, freed with SDL_free.
    let list = unsafe { (s.get_joysticks)(&raw mut n) };
    let ids: Vec<u32> = if list.is_null() {
        Vec::new()
    } else {
        // SAFETY: `n` ids at `list`.
        let v =
            unsafe { std::slice::from_raw_parts(list, usize::try_from(n).unwrap_or(0)) }.to_vec();
        // SAFETY: SDL's allocation.
        unsafe { (s.free)(list.cast()) };
        v
    };
    if n == st.last_n && now < st.next_ms && !st.changed {
        return Vec::new();
    }
    st.last_n = n;
    st.next_ms = now + 1000;
    st.changed = false;
    let Ports {
        pads,
        ids: open,
        tried,
        ..
    } = st;
    assign(pads, open, std::ptr::null_mut(), &ids, |id, generic| {
        // SAFETY: an id from SDL's list.
        if !unsafe { (s.is_gamepad)(id) } && !(generic && generic_mapping(s, tried, id)) {
            return None;
        }
        // SAFETY: as above.
        let g = unsafe { (s.open_gamepad)(id) };
        if g.is_null() {
            return None;
        }
        // SAFETY: the gamepad just opened.
        unsafe { (s.rumble)(g, 0, 0, 0) };
        describe(s, g);
        Some(g)
    })
}

/// Puts each controller in `list` that no port holds yet into the lowest free port, in list
/// order: first the ones `open` takes as they are, then, while port 0 is still free, the ones
/// it takes with a generic mapping (`open(id, true)`), so an unmapped joystick never pushes a
/// real pad off port 0. A port is empty while it holds `empty`. Returns each filled port.
fn assign<P: Copy + PartialEq>(
    pads: &mut [P; PORTS],
    ids: &mut [u32; PORTS],
    empty: P,
    list: &[u32],
    mut open: impl FnMut(u32, bool) -> Option<P>,
) -> Vec<usize> {
    let mut added = Vec::new();
    for generic in [false, true] {
        for &id in list {
            if (0..PORTS).any(|i| pads[i] != empty && ids[i] == id) {
                continue;
            }
            let Some(port) = (0..PORTS).find(|&i| pads[i] == empty) else {
                continue;
            };
            let Some(g) = open(id, generic && pads[0] == empty) else {
                continue;
            };
            pads[port] = g;
            ids[port] = id;
            added.push(port);
        }
    }
    added
}

/// One line on each controller as it is opened: what it is and how SDL maps it, so a pad that
/// misbehaves can be matched to its mapping (and a gamecontrollerdb.txt line written for it).
fn describe(s: &Sdl, g: Gp) {
    // SAFETY: an open gamepad; SDL's strings, the mapping freed with SDL_free.
    unsafe {
        let name = (s.gamepad_name)(g);
        let name = if name.is_null() {
            "?".into()
        } else {
            CStr::from_ptr(name).to_string_lossy()
        };
        let mut guid = [0 as c_char; 64];
        (s.guid_to_string)(
            (s.joystick_guid)((s.gamepad_joystick)(g)),
            guid.as_mut_ptr(),
            64,
        );
        let guid = CStr::from_ptr(guid.as_ptr()).to_string_lossy();
        let m = (s.gamepad_mapping)(g);
        let mapping = if m.is_null() {
            String::from("none")
        } else {
            let t = CStr::from_ptr(m).to_string_lossy().into_owned();
            (s.free)(m.cast());
            t
        };
        eprintln!(
            "[cellPad] SDL controller \"{name}\" {:04x}:{:04x}, type {}, GUID {guid}, mapping {mapping}",
            (s.gamepad_vendor)(g),
            (s.gamepad_product)(g),
            (s.gamepad_type)(g),
        );
    }
}

fn trace_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("APH_PAD_TRACE").is_some_and(|v| v == "1"))
}

/// A controller's buttons and axes as SDL reports them, for `APH_PAD_TRACE=1`.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Snap {
    /// Bit n: SDL gamepad button n held.
    buttons: u32,
    /// Left x and y, right x and y, left and right trigger, in eighths of full scale.
    axes: [i8; 6],
}

/// SDL3's gamepad button names, by number.
const BUTTONS: [&str; 15] = [
    "south",
    "east",
    "west",
    "north",
    "back",
    "guide",
    "start",
    "leftstick",
    "rightstick",
    "leftshoulder",
    "rightshoulder",
    "dpup",
    "dpdown",
    "dpleft",
    "dpright",
];
const AXES: [&str; 6] = [
    "leftx",
    "lefty",
    "rightx",
    "righty",
    "lefttrigger",
    "righttrigger",
];

/// Eighths of full scale, so a held stick doesn't log every poll.
fn eighths(v: i16) -> i8 {
    i8::try_from(i32::from(v) * 8 / 32767).unwrap_or(i8::MAX)
}

/// What changed between two snapshots, as `+south -east lefttrigger=8`; empty when nothing did.
fn changes(old: Snap, new: Snap) -> String {
    let mut out = Vec::new();
    for (i, name) in BUTTONS.iter().enumerate() {
        let (a, b) = (old.buttons >> i & 1, new.buttons >> i & 1);
        if a != b {
            out.push(format!("{}{name}", if b == 1 { '+' } else { '-' }));
        }
    }
    for (i, name) in AXES.iter().enumerate() {
        if old.axes[i] != new.axes[i] {
            out.push(format!("{name}={}", new.axes[i]));
        }
    }
    out.join(" ")
}

/// Logs each port's button and axis changes since the last poll.
fn trace(s: &Sdl, pads: &[Gp; PORTS]) {
    static LAST: Mutex<[Snap; PORTS]> = Mutex::new(
        [Snap {
            buttons: 0,
            axes: [0; 6],
        }; PORTS],
    );
    let mut last = LAST
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (i, &g) in pads.iter().enumerate() {
        let mut now = Snap::default();
        if !g.is_null() {
            for b in 0..BUTTONS.len() {
                // SAFETY: an open gamepad; b is a valid SDL button number.
                if unsafe { (s.button)(g, c_int::try_from(b).unwrap_or(0)) } {
                    now.buttons |= 1 << b;
                }
            }
            for (a, v) in now.axes.iter_mut().enumerate() {
                // SAFETY: as above, with an axis number.
                *v = eighths(unsafe { (s.axis)(g, c_int::try_from(a).unwrap_or(0)) });
            }
        }
        let c = changes(last[i], now);
        if !c.is_empty() {
            eprintln!("[cellPad] port {i}: {c}");
        }
        last[i] = now;
    }
}

/// SDL's milliseconds, the clock of the game's rumble requests; 0 without SDL.
#[must_use]
pub fn ticks_ms() -> u64 {
    // SAFETY: a plain SDL3 call.
    sdl().map_or(0, |s| unsafe { (s.get_ticks)() })
}

/// One poll's housekeeping: SDL reads the controllers, the leftover joystick events are
/// drained, new controllers are attached and gone ones closed, the ports after them moving up.
/// Returns each change, in order, after the port table is updated.
pub fn update(ranges: &[u32]) -> Vec<(Event, usize)> {
    let Some(s) = sdl() else {
        return Vec::new();
    };
    let mut events = Vec::new();
    {
        let mut st = ports();
        // SAFETY: plain SDL3 calls.
        let now = unsafe {
            (s.update_gamepads)();
            (s.get_ticks)()
        };
        drain(s, &mut st, ranges);
        for p in attach(s, &mut st, now) {
            events.push((Event::Attached, p));
        }
        let Ports { pads, ids, .. } = &mut *st;
        for i in remove_gone(pads, ids, std::ptr::null_mut(), |i, g, id| {
            // SAFETY: an open gamepad.
            if g.is_null() || unsafe { (s.connected)(g) } {
                return false;
            }
            eprintln!("[cellPad] SDL controller on port {i} disconnected (instance {id})");
            // SAFETY: closed once; remove_gone forgets it at once.
            unsafe { (s.close_gamepad)(g) };
            true
        }) {
            events.push((Event::Removed, i));
        }
        if trace_on() {
            trace(s, &st.pads);
        }
    }
    haptics(s);
    events
}

/// Port 0's controller type ([`sdl2_type`]) at its last poll.
static KIND: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Whose names a controller's buttons have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Names {
    PlayStation,
    Xbox,
    Switch,
}

impl Names {
    /// For a controller type; one of no known make has Xbox letters, as most do.
    #[must_use]
    pub const fn of(kind: i32) -> Self {
        use crate::libs::input::pad::host::kind as k;
        match kind {
            k::PS3 | k::PS4 | k::PS5 => Self::PlayStation,
            k::SWITCH_PRO | k::JOYCON_LEFT..=k::JOYCON_PAIR => Self::Switch,
            _ => Self::Xbox,
        }
    }
}

/// The names on the player's controller.
#[must_use]
pub fn names() -> Names {
    Names::of(KIND.load(std::sync::atomic::Ordering::Relaxed))
}

/// The controller on `port` as cellPad's poll reads it: every button and axis in one go.
pub fn snapshot(port: usize) -> Option<crate::libs::input::pad::Snapshot> {
    let s = sdl()?;
    let g = *ports().pads.get(port)?;
    if g.is_null() {
        return None;
    }
    let mut out = crate::libs::input::pad::Snapshot::default();
    // SAFETY: an open gamepad, read on the pad thread as every call here is.
    unsafe {
        for b in 0..21 {
            out.buttons |= u32::from((s.button)(g, b)) << b;
        }
        for (a, v) in (0..).zip(out.axes.iter_mut()) {
            *v = i32::from((s.axis)(g, a));
        }
        out.kind = sdl2_type((s.gamepad_type)(g));
        out.attached = (s.connected)(g);
    }
    if port == 0 {
        KIND.store(out.kind, std::sync::atomic::Ordering::Relaxed);
    }
    Some(out)
}

/// Port 0's weapon rumble patterns for this poll (`haptics.rs`). A DualSense keeps its own
/// trigger feel and audio haptics, which SDL rumble would stop.
fn haptics(s: &'static Sdl) {
    let Some((_, g)) = pad(0) else {
        crate::haptics::clear_overlay();
        return;
    };
    // SAFETY: an open gamepad; SDL's tick count.
    let (ty, now) = unsafe { (sdl2_type((s.gamepad_type)(g)), (s.get_ticks)()) };
    if ty == 7 {
        crate::haptics::clear_overlay();
        return;
    }
    if let Some((m, ms)) = crate::haptics::poll(now) {
        let (lo, hi) = (dev::rumble_boost(m.lo), dev::rumble_boost(m.hi));
        // SAFETY: an open gamepad.
        unsafe { (s.rumble)(g, lo, hi, ms) };
    }
}

/// Drops each port whose controller `gone` says went away (it is called once per occupied or
/// empty port, in order, and closes what it drops), moving the ports after it up so the player
/// keeps port 0. Returns the port of each removal, in the order cellPad must replay them.
fn remove_gone<P: Copy>(
    pads: &mut [P; PORTS],
    ids: &mut [u32; PORTS],
    empty: P,
    mut gone: impl FnMut(usize, P, u32) -> bool,
) -> Vec<usize> {
    let mut removed = Vec::new();
    let mut i = 0;
    while i < PORTS {
        if !gone(i, pads[i], ids[i]) {
            i += 1;
            continue;
        }
        pads.copy_within(i + 1.., i);
        ids.copy_within(i + 1.., i);
        pads[PORTS - 1] = empty;
        ids[PORTS - 1] = 0;
        removed.push(i);
    }
    removed
}

/// Closes every controller, its rumble stopped.
pub fn shutdown() {
    let Some(s) = sdl() else { return };
    for g in forget_all(&mut ports()) {
        // SAFETY: an open gamepad, closed once.
        unsafe {
            (s.rumble)(g, 0, 0, 0);
            (s.close_gamepad)(g);
        }
    }
}

/// Empties every port, returning the open pads to close, and has the next update rescan at
/// once: SDL sends no new attach events for pads that stayed plugged in, so a cellPadInit
/// after cellPadEnd reopens them in its own update instead of up to a second later.
fn forget_all(st: &mut Ports) -> Vec<Gp> {
    st.changed = true;
    st.pads
        .iter_mut()
        .map(|p| std::mem::replace(p, std::ptr::null_mut()))
        .filter(|g| !g.is_null())
        .collect()
}

/// The second HID handle on a DualSense for the trigger readback: open one if none is, and
/// read the latest input report into `buf`. `Ok(Some(n))` read `n` bytes, `Ok(None)` nothing
/// new, `Err(true)` no DualSense to open, `Err(false)` the device went (closed; open later).
pub fn hid_latest(buf: &mut [u8]) -> Result<Option<usize>, bool> {
    let s = sdl().ok_or(true)?;
    let mut st = ports();
    // SAFETY: SDL's HID calls; the enumeration is freed, the handle closed on error.
    unsafe {
        if st.hid.is_null() {
            let all = (s.hid_enumerate)(0x054C, 0);
            let mut d = all;
            while !d.is_null() && st.hid.is_null() {
                if matches!((*d).product_id, 0x0CE6 | 0x0DF2) && !(*d).path.is_null() {
                    st.hid = (s.hid_open_path)((*d).path);
                }
                d = (*d).next;
            }
            (s.hid_free)(all);
            if st.hid.is_null() {
                return Err(true);
            }
        }
        let mut got = None;
        let mut tmp = vec![0u8; buf.len()];
        loop {
            let n = (s.hid_read_timeout)(st.hid, tmp.as_mut_ptr(), tmp.len(), 0);
            if n < 0 {
                (s.hid_close)(st.hid);
                st.hid = std::ptr::null_mut();
                return Err(false);
            }
            if n == 0 {
                break;
            }
            let n = usize::try_from(n).unwrap_or(0).min(buf.len());
            buf[..n].copy_from_slice(&tmp[..n]);
            got = Some(n);
        }
        Ok(got)
    }
}

pub mod dev {
    //! One controller's other calls, by port (0-3). A port with no controller answers false /
    //! empty and ignores what it is sent.
    use super::{pad, sdl};
    use std::ffi::{CStr, CString, c_int};

    type Dev = (&'static super::Sdl, super::Gp);

    fn at(port: usize) -> Option<Dev> {
        pad(c_int::try_from(port).ok()?)
    }

    fn owned(p: *const std::ffi::c_char) -> String {
        if p.is_null() {
            String::new()
        } else {
            // SAFETY: SDL's NUL-terminated string.
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    }

    /// SDL's name for the controller, empty without one.
    pub fn name(port: usize) -> String {
        // SAFETY: an open gamepad.
        at(port).map_or_else(String::new, |(s, g)| owned(unsafe { (s.gamepad_name)(g) }))
    }

    /// The GUID's driver byte (`b'x'` XInput, `b'h'` HIDAPI, ...), 0 without one.
    pub fn driver(port: usize) -> u8 {
        // SAFETY: an open gamepad and its joystick.
        at(port).map_or(
            0,
            |(s, g)| unsafe { (s.joystick_guid)((s.gamepad_joystick)(g)) }.data[14],
        )
    }

    /// The motors for `ms`. Port 0's weapon patterns ride on the game's own rumble
    /// (`haptics.rs`).
    pub fn rumble(port: usize, lo: u16, hi: u16, ms: u32) -> bool {
        let (lo, hi) = if port == 0 {
            let m = crate::haptics::game_request(lo, hi);
            (m.lo, m.hi)
        } else {
            (lo, hi)
        };
        let (lo, hi) = (rumble_boost(lo), rumble_boost(hi));
        // SAFETY: an open gamepad.
        at(port).is_some_and(|(s, g)| unsafe { (s.rumble)(g, lo, hi, ms) })
    }

    /// PS3 games drive their motors gently, and many pads (Android ones
    /// especially) barely move below half power: a square-root curve keeps 0
    /// and full power where they are and makes light rumble felt (a quarter
    /// becomes a half). The player's Rumble setting is already applied.
    pub(crate) fn rumble_boost(v: u16) -> u16 {
        if v == 0 {
            return 0;
        }
        let f = (f32::from(v) / 65535.0).sqrt();
        // f is in (0, 1], so the product fits a u16.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let out = (f * 65535.0).round() as u16;
        out.max(1)
    }

    #[cfg(test)]
    #[test]
    fn rumble_boost_keeps_ends_and_lifts_light() {
        assert_eq!(rumble_boost(0), 0);
        assert_eq!(rumble_boost(u16::MAX), u16::MAX);
        assert_eq!(rumble_boost(16384), 32768);
        assert!(rumble_boost(1) >= 1);
    }

    /// The trigger motors (Xbox One and Series pads).
    pub fn rumble_triggers(port: usize, l: u16, r: u16, ms: u32) -> bool {
        // SAFETY: an open gamepad.
        at(port).is_some_and(|(s, g)| unsafe { (s.rumble_triggers)(g, l, r, ms) })
    }

    fn cap(port: usize, name: &CStr) -> bool {
        // SAFETY: an open gamepad's properties.
        at(port).is_some_and(|(s, g)| unsafe {
            (s.bool_prop)((s.gamepad_props)(g), name.as_ptr(), false)
        })
    }

    pub fn has_rumble_triggers(port: usize) -> bool {
        cap(port, c"SDL.joystick.cap.trigger_rumble")
    }

    pub fn has_led(port: usize) -> bool {
        cap(port, c"SDL.joystick.cap.rgb_led")
    }

    pub fn set_led(port: usize, [r, gr, b]: [u8; 3]) {
        if let Some((s, g)) = at(port) {
            // SAFETY: an open gamepad.
            unsafe { (s.set_led)(g, r, gr, b) };
        }
    }

    pub fn set_player(port: usize, index: usize) {
        if let (Some((s, g)), Ok(i)) = (at(port), c_int::try_from(index)) {
            // SAFETY: an open gamepad.
            unsafe { (s.set_player_index)(g, i) };
        }
    }

    /// A raw effect report (a DualSense's `DS5EffectsState_t`); false when it failed (see
    /// [`error`]).
    pub fn send_effect(port: usize, data: &[u8]) -> bool {
        let Ok(len) = c_int::try_from(data.len()) else {
            return false;
        };
        // SAFETY: an open gamepad and `len` readable bytes.
        at(port).is_some_and(|(s, g)| unsafe { (s.send_effect)(g, data.as_ptr().cast(), len) })
    }

    /// SDL's last error.
    pub fn error() -> String {
        crate::sdl3::error()
    }

    /// Turns on the accelerometer (SDL sensor 1) and gyro (2); false when either is missing.
    pub fn enable_motion(port: usize) -> bool {
        let Some((s, g)) = at(port) else { return false };
        // SAFETY: an open gamepad.
        unsafe {
            if !(s.has_sensor)(g, 1) || !(s.has_sensor)(g, 2) {
                return false;
            }
            (s.set_sensor)(g, 1, true);
            (s.set_sensor)(g, 2, true);
        }
        true
    }

    /// Accelerometer (m/s²) and gyro (rad/s), when they read.
    pub fn motion(port: usize) -> Option<([f32; 3], [f32; 3])> {
        let (s, g) = at(port)?;
        let (mut a, mut w) = ([0.0f32; 3], [0.0f32; 3]);
        // SAFETY: an open gamepad; room for three floats each.
        unsafe {
            if !(s.sensor_data)(g, 1, a.as_mut_ptr(), 3) {
                return None;
            }
            (s.sensor_data)(g, 2, w.as_mut_ptr(), 3);
        }
        Some((a, w))
    }

    /// SDL's button number for `name`, or -1.
    pub fn button_from_string(name: &str) -> i32 {
        let (Some(s), Ok(c)) = (sdl(), CString::new(name)) else {
            return -1;
        };
        // SAFETY: a NUL-terminated string.
        unsafe { (s.button_from_string)(c.as_ptr()) }
    }

    /// SDL's name for button `button`, empty for none.
    pub fn string_for_button(button: i32) -> String {
        // SAFETY: SDL's static string.
        sdl().map_or_else(String::new, |s| {
            owned(unsafe { (s.string_for_button)(button) })
        })
    }

    /// A window of this process has the keyboard.
    pub fn keyboard_focus() -> bool {
        // SAFETY: plain SDL3 call.
        sdl().is_some_and(|s| !unsafe { (s.keyboard_focus)() }.is_null())
    }

    /// Scancode `key` is down.
    pub fn key(key: usize) -> bool {
        let Some(s) = sdl() else { return false };
        // SAFETY: SDL's own array, valid for the program's life, covering every scancode (512).
        let k = unsafe { (s.keyboard_state)(std::ptr::null_mut()) };
        // SAFETY: as above.
        !k.is_null() && key < 512 && unsafe { *k.add(key) } != 0
    }

    /// The scancode for a key name, 0 for none.
    pub fn scancode(name: &str) -> i32 {
        let (Some(s), Ok(c)) = (sdl(), CString::new(name)) else {
            return 0;
        };
        // SAFETY: a NUL-terminated string.
        unsafe { (s.scancode_from_name)(c.as_ptr()) }
    }

    /// SDL's video is up.
    pub fn video() -> bool {
        // SAFETY: plain SDL3 call.
        sdl().is_some_and(|s| unsafe { (s.was_init)(super::INIT_VIDEO) } != 0)
    }

    /// The main display's size.
    pub fn display_size() -> Option<(i32, i32)> {
        let s = sdl()?;
        let mut r = super::Rect::default();
        // SAFETY: plain SDL3 calls.
        unsafe { (s.display_bounds)((s.primary_display)(), &raw mut r) }.then_some((r.w, r.h))
    }

    /// SDL's performance counter in nanoseconds, worked out as the game's camera hooks do
    /// (`counter * 1e9 / frequency` in doubles), so the times cellPad feeds the mouse code
    /// compare with theirs.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the hooks' arithmetic"
    )]
    pub fn perf_ns() -> u64 {
        sdl().map_or(0, |s| {
            // SAFETY: plain SDL3 calls.
            let (c, f) = unsafe { ((s.perf_counter)(), (s.perf_frequency)()) };
            (c as f64 * 1_000_000_000.0 / f as f64) as u64
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn types_keep_sdl2_numbers() {
        assert_eq!(sdl2_type(6), 7); // PS5
        assert_eq!(sdl2_type(5), 4); // PS4
        assert_eq!(sdl2_type(4), 3); // PS3
        assert_eq!(sdl2_type(7), 5); // Switch Pro
        assert_eq!(sdl2_type(10), 13); // Joy-Con pair
        assert_eq!(sdl2_type(1), 0); // standard: none of SDL2's
        assert_eq!(sdl2_type(12), 0); // Steam
    }

    #[test]
    fn generic_layout_matches_the_old_mapping() {
        assert_eq!(
            generic_layout("030000001234", 6, 12, 1),
            "030000001234,Generic gamepad,a:b0,b:b1,x:b2,y:b3,leftx:a0,lefty:a1,leftshoulder:b4,rightshoulder:b5,back:b6,start:b7,leftstick:b8,rightstick:b9,rightx:a2,righty:a3,lefttrigger:a4,righttrigger:a5,dpup:h0.1,dpright:h0.2,dpdown:h0.4,dpleft:h0.8"
        );
        assert_eq!(
            generic_layout("g", 2, 4, 0),
            "g,Generic gamepad,a:b0,b:b1,x:b2,y:b3,leftx:a0,lefty:a1"
        );
    }

    #[test]
    fn removal_moves_later_ports_up() {
        // 0 = empty; ports 1 and 2 hold controllers that went away (7 and 8).
        let mut pads = [5, 7, 8, 9];
        let mut ids = [50, 70, 80, 90];
        let gone_ones = [7, 8];
        let removed = super::remove_gone(&mut pads, &mut ids, 0, |_, p, _| gone_ones.contains(&p));
        assert_eq!(removed, [1, 1]);
        assert_eq!(pads, [5, 9, 0, 0]);
        assert_eq!(ids, [50, 90, 0, 0]);
        let mut calls = 0;
        assert!(
            super::remove_gone(&mut pads, &mut ids, 0, |_, _, _| {
                calls += 1;
                false
            })
            .is_empty()
        );
        assert_eq!(calls, super::PORTS);
    }

    // From libs/input/tests/test_pad_hotplug.c: a pad switched off and on again comes back
    // with a new instance id and is opened again, an open one is never opened twice, a new
    // one takes the lowest free port, and a full set of ports leaves the rest waiting.
    #[test]
    fn controllers_take_the_lowest_free_port_once() {
        let mut pads = [0; super::PORTS];
        let mut ids = [0; super::PORTS];
        let opened = std::cell::RefCell::new(Vec::new());
        let mut open = |id, _| {
            opened.borrow_mut().push(id);
            Some(id * 10)
        };
        assert_eq!(super::assign(&mut pads, &mut ids, 0, &[1], &mut open), [0]);
        assert_eq!(
            super::assign(&mut pads, &mut ids, 0, &[1, 9], &mut open),
            [1]
        );
        assert_eq!(*opened.borrow(), [1, 9]);
        assert_eq!((pads, ids), ([10, 90, 0, 0], [1, 9, 0, 0]));
        // The first one went away (remove_gone moved port 1 up) and came back as id 7.
        let removed = super::remove_gone(&mut pads, &mut ids, 0, |_, p, _| p == 10);
        assert_eq!(removed, [0]);
        assert_eq!(
            super::assign(&mut pads, &mut ids, 0, &[9, 7], &mut open),
            [1]
        );
        assert_eq!((pads, ids), ([90, 70, 0, 0], [9, 7, 0, 0]));
        assert_eq!(
            super::assign(&mut pads, &mut ids, 0, &[9, 7, 11, 12, 13], &mut open),
            [2, 3]
        );
        assert_eq!(*opened.borrow(), [1, 9, 7, 11, 12]);
    }

    #[test]
    fn a_generic_mapping_is_tried_only_while_port_0_is_free() {
        // Id 1 is a mapped pad, 2 an unmapped joystick, 3 a pad that fails to open.
        let open = |id, generic| match (id, generic) {
            (1, _) | (2, true) => Some(id),
            _ => None,
        };
        let mut pads = [0; super::PORTS];
        let mut ids = [0; super::PORTS];
        assert_eq!(super::assign(&mut pads, &mut ids, 0, &[2, 3, 1], open), [0]);
        assert_eq!(pads, [1, 0, 0, 0]);
        let mut pads = [0; super::PORTS];
        let mut ids = [0; super::PORTS];
        let mut asked = Vec::new();
        let added = super::assign(&mut pads, &mut ids, 0, &[2, 3], |id, generic| {
            asked.push((id, generic));
            open(id, generic)
        });
        assert_eq!((added, pads[0]), (vec![0], 2));
        assert_eq!(asked, [(2, false), (3, false), (2, true), (3, false)]);
    }

    #[test]
    fn trace_lines_name_what_changed() {
        use super::{Snap, changes, eighths};
        assert_eq!(eighths(32767), 8);
        assert_eq!(eighths(-32768), -8);
        assert_eq!(eighths(3000), 0);
        let a = Snap::default();
        assert_eq!(changes(a, a), "");
        let b = Snap {
            buttons: 1 | 1 << 14,
            axes: [0, -8, 0, 0, 8, 0],
        };
        assert_eq!(changes(a, b), "+south +dpright lefty=-8 lefttrigger=8");
        assert_eq!(changes(b, a), "-south -dpright lefty=0 lefttrigger=0");
    }

    #[test]
    fn shutting_down_rescans_at_the_next_update() {
        let mut st = Ports {
            pads: [std::ptr::null_mut(); PORTS],
            ids: [0; PORTS],
            last_n: 1,
            next_ms: u64::MAX,
            changed: false,
            tried: Vec::new(),
            hid: std::ptr::null_mut(),
        };
        let g = std::ptr::dangling_mut::<u8>().cast();
        st.pads[0] = g;
        assert_eq!(forget_all(&mut st), [g]);
        assert!(st.pads.iter().all(|p| p.is_null()));
        assert!(st.changed, "attach() would wait for its once-a-second scan");
    }

    #[test]
    fn empty_ports_answer_nothing() {
        assert!(snapshot(0).is_none());
        assert!(snapshot(9).is_none());
        assert!(dev::name(0).is_empty());
        assert!(!dev::rumble(1, 1, 1, 1));
    }
}
