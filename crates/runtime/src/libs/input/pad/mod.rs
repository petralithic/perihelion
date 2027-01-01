//! cellPad (`cellPad.c`): the PS3's game pads, from the host's controllers, keyboard and mouse,
//! touch controls and scripted test input.
//!
//! The host is polled at most every [`POLL_INTERVAL_MS`] (a fresh report for every port, as a
//! real pad streams them) and each report goes to the game once: `cellPadGetData` hands out one
//! packet per report and `len == 0` for reads in between, which titles drain on. Port 0 is
//! always connected, a neutral pad with nothing plugged in. Everything that touches the
//! machine goes through [`Host`].
//!
//! Every handler and poll runs under one lock, so a read never sees a poll half done.

#![allow(non_snake_case, reason = "the firmware's names")]

mod ds;
pub mod host;
pub mod kbm;
pub mod remap;
mod script;

pub use host::{Host, Snapshot, Touch};
pub use script::Config;

use crate::hle::{CELL_OK, err, guest};
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicPtr, AtomicU16, AtomicU32, AtomicU64, Ordering,
};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

/// `CELL_PAD_CTRL_*`: the game's buttons, DIGITAL1 in the low byte and DIGITAL2 in the high.
pub mod ctrl {
    pub const SELECT: u16 = 1 << 0;
    pub const L3: u16 = 1 << 1;
    pub const R3: u16 = 1 << 2;
    pub const START: u16 = 1 << 3;
    pub const UP: u16 = 1 << 4;
    pub const RIGHT: u16 = 1 << 5;
    pub const DOWN: u16 = 1 << 6;
    pub const LEFT: u16 = 1 << 7;
    pub const L2: u16 = 1 << 8;
    pub const R2: u16 = 1 << 9;
    pub const L1: u16 = 1 << 10;
    pub const R1: u16 = 1 << 11;
    pub const TRIANGLE: u16 = 1 << 12;
    pub const CIRCLE: u16 = 1 << 13;
    pub const CROSS: u16 = 1 << 14;
    pub const SQUARE: u16 = 1 << 15;
}

mod ports {
    /// Host ports with a controller behind them ([`crate::pad::PORTS`]).
    pub const HOST: usize = crate::pad::PORTS;
    /// `CELL_PAD_MAX_PORT_NUM`.
    pub const MAX: usize = 7;
}

const INVALID: i32 = err(0x8012_1102);
const ALREADY: i32 = err(0x8012_1103);
const NOT_OPENED: i32 = err(0x8012_1104);

/// One host report per this many milliseconds (250 Hz: above anything a title can observe,
/// and above a DualShock 3's own rate). A guest polling from a spin loop then costs no
/// controller reads.
pub const POLL_INTERVAL_MS: u64 = 4;
/// One rumble request lasts this long on the controller and is renewed this often: a title
/// sets the motors once, SDL's rumble runs for a time.
const RUMBLE_HOLD_MS: u32 = 1000;
const RUMBLE_RENEW_MS: u64 = 400;
/// After a person touches a control, scripted input stands down this long.
const HUMAN_HOLD_MS: u64 = 20_000;
/// Select held this long opens the settings menu; a shorter press reaches the game, on
/// release, for this long.
const SELECT_HOLD_MS: u64 = 600;
const SELECT_TAP_MS: u64 = 80;
/// The layout and shoulder swap ride out a controller reading detached this long.
const BLIP_MS: u64 = 3000;

const SETTING_PRESS: u32 = 1 << 1;
const SETTING_SENSOR: u32 = 1 << 2;
const STATUS_CONNECTED: u32 = 1;
const STATUS_ASSIGN_CHANGES: u32 = 2;
/// PS3 conformity, press mode, sensor mode, high-precision sticks, actuators.
const CAPABILITY: u32 = 0x1F;
const LEN_DEFAULT: i32 = 8;
const LEN_PRESS: i32 = 24;
const LEN_SENSOR: i32 = 28;

/// The pressure words of a packet (`CELL_PAD_BTN_OFFSET_PRESS_RIGHT` on) and their buttons.
const PRESS_BITS: [u16; 12] = [
    ctrl::RIGHT,
    ctrl::LEFT,
    ctrl::UP,
    ctrl::DOWN,
    ctrl::TRIANGLE,
    ctrl::CIRCLE,
    ctrl::CROSS,
    ctrl::SQUARE,
    ctrl::L1,
    ctrl::R1,
    ctrl::L2,
    ctrl::R2,
];
const PRESS_L1: usize = 8;
const PRESS_R1: usize = 9;
const PRESS_L2: usize = 10;
const PRESS_R2: usize = 11;

/// One host port as the game will read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Port {
    pub connected: bool,
    pub buttons: u16,
    /// Right x, right y, left x, left y (0-255, 128 centred), as in the packet.
    pub analog: [u8; 4],
    /// Pressure, [`PRESS_BITS`] order: the ten pressure buttons, then L2 and R2.
    pub press: [u8; 12],
    pub has_motion: bool,
    /// Sixaxis X, Y, Z, gyro (10 bits).
    pub sensor: [u16; 4],
}

impl Port {
    /// Nothing behind it: nothing pressed and both sticks centred (0 is full deflection).
    pub const RELEASED: Self = Self {
        connected: false,
        buttons: 0,
        analog: [128; 4],
        press: [0; 12],
        has_motion: false,
        sensor: [0; 4],
    };

    fn active(&self) -> bool {
        self.buttons != 0 || self.press[PRESS_L2] > 30 || self.press[PRESS_R2] > 30
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Rumble {
    /// What the host motors were last asked for.
    lo: u16,
    hi: u16,
    /// When ([`Host::now_ms`]); 0: nothing to renew.
    sent_ms: u64,
}

/// Select's tap-or-hold state per port.
#[derive(Clone, Copy, Debug, Default)]
struct Select {
    /// 0 up, 1 down (undecided), 2 down (the menu's).
    state: u8,
    since: u64,
    tap_until: u64,
}

/// Everything behind the lock.
pub struct Pad {
    on: bool,
    max_connect: u32,
    settings: [u32; ports::MAX],
    ports: [Port; ports::HOST],
    /// A report has come since the port's last read.
    fresh: [bool; ports::HOST],
    reported: [bool; ports::HOST],
    changed: [bool; ports::HOST],
    rumble: [Rumble; ports::HOST],
    last_poll: u64,
    backend: bool,
    ds: ds::Ds,
    kbm: Option<kbm::Kbm>,
    select: [Select; ports::HOST],
    tri_ms: u64,
    layout: (i32, u32, u64),
    shoulder_gone: u64,
    ui_hold: bool,
    aspect: f32,
    /// Buttons the touch controls hold for as long as a stick is pushed: past the toggles.
    touch_held: u16,
    file: script::PadFile,
    script: script::Script,
    script_t0: u64,
    prev_start: bool,
    /// START is down and the cutscene card's: the title doesn't see it.
    start_kept: bool,
    prev_fire: bool,
    said_get: bool,
    periph_said: u32,
}

impl Pad {
    fn new() -> Self {
        Self {
            on: false,
            max_connect: 0,
            settings: [0; ports::MAX],
            ports: [Port::RELEASED; ports::HOST],
            fresh: [false; ports::HOST],
            reported: [false; ports::HOST],
            changed: [false; ports::HOST],
            rumble: [Rumble {
                lo: 0,
                hi: 0,
                sent_ms: 0,
            }; ports::HOST],
            last_poll: 0,
            backend: false,
            ds: ds::Ds::default(),
            kbm: None,
            select: [Select {
                state: 0,
                since: 0,
                tap_until: 0,
            }; ports::HOST],
            tri_ms: 0,
            layout: (-1, 0, 0),
            shoulder_gone: 0,
            ui_hold: false,
            aspect: 0.0,
            touch_held: 0,
            file: script::PadFile::default(),
            script: script::Script::default(),
            script_t0: 0,
            prev_start: false,
            start_kept: false,
            prev_fire: false,
            said_get: false,
            periph_said: 0,
        }
    }
}

static PAD: LazyLock<Mutex<Pad>> = LazyLock::new(|| Mutex::new(Pad::new()));

fn lock() -> MutexGuard<'static, Pad> {
    PAD.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A variable as the runtime reads it ([`crate::env`]).
/// A button or key list the player changed in the menu comes first.
fn var(name: &str) -> Option<String> {
    if let Some(v) = crate::host_ui::items::picked(name) {
        return Some(v);
    }
    let p = crate::env::get(name.as_bytes());
    // SAFETY: null or a NUL-terminated value that lives for the whole run.
    (!p.is_null()).then(|| {
        unsafe { std::ffi::CStr::from_ptr(p) }
            .to_string_lossy()
            .into_owned()
    })
}

static CONFIG: AtomicPtr<Config> = AtomicPtr::new(std::ptr::null_mut());

/// The run's settings: from the environment at the first use, unless [`set_config`] came
/// first.
pub fn config() -> &'static Config {
    let p = CONFIG.load(Ordering::Acquire);
    if !p.is_null() {
        // SAFETY: a leaked box, never freed.
        return unsafe { &*p };
    }
    let fresh = Box::into_raw(Box::new(Config::from_vars(var)));
    match CONFIG.compare_exchange(
        std::ptr::null_mut(),
        fresh,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        // SAFETY: just leaked.
        Ok(_) => unsafe { &*fresh },
        Err(other) => {
            // SAFETY: ours, never shared.
            drop(unsafe { Box::from_raw(fresh) });
            // SAFETY: a leaked box, never freed.
            unsafe { &*other }
        }
    }
}

/// Sets the run's settings (benches, harnesses, tests). The old ones stay allocated.
pub fn set_config(c: Config) {
    CONFIG.store(Box::into_raw(Box::new(c)), Ordering::Release);
}

static REMAP: AtomicPtr<remap::Remap> = AtomicPtr::new(std::ptr::null_mut());
/// The menu's changes to the bindings that [`REMAP`] has.
static REMAP_GEN: AtomicU32 = AtomicU32::new(0);

/// The controller remap, read at the first poll and when the menu changes a button (the old one
/// stays allocated: another thread may be reading it, and a player changes a handful).
fn remap(h: &dyn Host) -> &'static remap::Remap {
    let p = REMAP.load(Ordering::Acquire);
    let now = crate::host_ui::items::bindings();
    if p.is_null() || REMAP_GEN.swap(now, Ordering::Relaxed) != now {
        let r: &'static remap::Remap = Box::leak(Box::new(remap::Remap::load(h)));
        REMAP.store(std::ptr::from_ref(r).cast_mut(), Ordering::Release);
        r
    } else {
        // SAFETY: a leaked box, never freed.
        unsafe { &*p }
    }
}

// ---- what other threads read: the game's prompts and hooks, the host's front end ----

/// The quick select ring is open (TRIANGLE held 150 ms).
static QUICKSELECT: AtomicBool = AtomicBool::new(false);
/// Ratchet is on hoverboots ([`set_hoverboots`], from the game).
static HOVERBOOTS: AtomicBool = AtomicBool::new(false);
/// [`right_stick`].
static RIGHT_STICK: AtomicU16 = AtomicU16::new(u16::from_le_bytes([128, 128]));
/// Port 0 has bumpers and triggers swapped (Settings > Controls).
static SHOULDER_SWAP: AtomicBool = AtomicBool::new(false);
/// [`layout`].
static LAYOUT: AtomicI32 = AtomicI32::new(0);
/// [`family`].
static FAMILY: AtomicI32 = AtomicI32::new(0);

static DS_PAD: AtomicI32 = AtomicI32::new(0);
static SWAP_NOW: AtomicBool = AtomicBool::new(false);
static SHOULDERS_NOW: AtomicBool = AtomicBool::new(false);
static KEYBOARD_PROMPTS: AtomicBool = AtomicBool::new(true);
static START_PRESSES: AtomicU32 = AtomicU32::new(0);
static START_TAKEN: AtomicU32 = AtomicU32::new(0);
static FIRE_MS: AtomicU64 = AtomicU64::new(0);
static FIRE_HELD: AtomicBool = AtomicBool::new(false);
static HUMAN_MS: AtomicU64 = AtomicU64::new(0);
static HOSTPRESS_MASK: AtomicU32 = AtomicU32::new(0);
static HOSTPRESS_N: AtomicI32 = AtomicI32::new(0);
/// Reports left of [`skip_press`].
static SKIP_N: AtomicU32 = AtomicU32::new(0);
const SKIP_REPORTS: u32 = 4;

/// The in-game text prompts show keycaps: set by keyboard and mouse input, cleared by
/// controller and touch input; at start only with neither a controller nor touch controls.
pub fn keyboard_prompts() -> bool {
    KEYBOARD_PROMPTS.load(Ordering::Relaxed)
}

/// The quick select ring is open.
pub fn quickselect() -> bool {
    QUICKSELECT.load(Ordering::Relaxed)
}

/// Ratchet is on hoverboots.
pub fn hoverboots() -> bool {
    HOVERBOOTS.load(Ordering::Relaxed)
}

/// Port 0's right stick at the last poll, as the game gets it: x and y, 128 at rest.
pub fn right_stick() -> (u8, u8) {
    let [x, y] = RIGHT_STICK.load(Ordering::Relaxed).to_le_bytes();
    (x, y)
}

/// The game: Ratchet got on or off the hoverboots (their layout moves Fire).
pub fn set_hoverboots(on: bool) {
    HOVERBOOTS.store(on, Ordering::Relaxed);
}

/// The button layout at the last poll: 0 PS3, 1 a PlayStation pad with Fire on R2, 2 another
/// pad with Fire on R2.
pub fn layout() -> i32 {
    LAYOUT.load(Ordering::Relaxed)
}

/// Port 0's controller family for the prompts: 0 PlayStation (or none), 1 Xbox-style, 2
/// Nintendo Switch, 3 PlayStation remapped.
pub fn family() -> i32 {
    FAMILY.load(Ordering::Relaxed)
}

/// Port 0 has bumpers and triggers swapped.
pub fn shoulder_swap() -> bool {
    SHOULDER_SWAP.load(Ordering::Relaxed)
}

/// A DualSense with weapon triggers is port 0's.
pub fn ds_pad() -> bool {
    DS_PAD.load(Ordering::Relaxed) != 0
}

/// When port 0's fire (R1 as the game sees it) last went down, in guest milliseconds (0
/// never), and whether it is down now.
pub fn fire() -> (u64, bool) {
    (
        FIRE_MS.load(Ordering::Relaxed),
        FIRE_HELD.load(Ordering::Relaxed),
    )
}

/// Whether START went down on port 0 (as the game saw it) since the last take.
pub fn take_start_press() -> bool {
    let n = START_PRESSES.load(Ordering::Acquire);
    START_TAKEN.swap(n, Ordering::AcqRel) != n
}

/// Forgets START presses so far (a feature arming itself ignores older ones).
pub fn clear_start_press() {
    START_TAKEN.store(START_PRESSES.load(Ordering::Acquire), Ordering::Release);
}

/// The controller input that presses the game's button `btn` now (an SDL button, or 21 / 22
/// for the left / right trigger), -1 for none, -2 before the first poll. For the prompts.
pub fn input_for(btn: u16) -> i32 {
    let p = REMAP.load(Ordering::Acquire);
    if p.is_null() {
        return -2;
    }
    // SAFETY: a leaked box, never freed.
    let r = unsafe { &*p };
    r.input_for(
        btn,
        remap::Layout {
            swap: SWAP_NOW.load(Ordering::Relaxed),
            shoulders: SHOULDERS_NOW.load(Ordering::Relaxed),
            quickselect: quickselect(),
            hoverboots: hoverboots(),
        },
    )
}

/// A press the host asks for (Continue at start): `mask` held on port 0 for `reports` positive
/// reports, over whatever the player presses, unless a person is at the controls.
pub fn host_press(mask: u16, reports: i32) {
    HOSTPRESS_MASK.store(u32::from(mask), Ordering::Relaxed);
    HOSTPRESS_N.store(reports, Ordering::Release);
}

/// The player chose Skip cutscene: START for the title for a few reports, past the card that
/// keeps it and whoever is at the controls.
pub fn skip_press() {
    SKIP_N.store(SKIP_REPORTS, Ordering::Release);
}

/// Settings opened: a person is at the controls from now on, and a held host press stops.
pub fn host_cancel() {
    HUMAN_MS.store(host::get().now_ms(), Ordering::Release);
    HOSTPRESS_N.store(0, Ordering::Release);
}

/// The host gave up on its press: drops what is left.
pub fn host_clear() {
    HOSTPRESS_N.store(0, Ordering::Release);
}

/// The host's press is still being held.
pub fn host_busy() -> bool {
    HOSTPRESS_N.load(Ordering::Acquire) > 0
}

fn scripted_ok(h: &dyn Host) -> bool {
    let t = HUMAN_MS.load(Ordering::Acquire);
    t == 0 || h.now_ms().wrapping_sub(t) > HUMAN_HOLD_MS
}

/// A person touched a control in the last 20 s, or Settings is open.
pub fn player_active() -> bool {
    let h = host::get();
    !scripted_ok(h) || h.capturing()
}

/// The host's poll (the window or test-script thread): the controllers read while the title
/// is not reading the pad.
pub fn poll() {
    let h = host::get();
    let mut pad = lock();
    if pad.on {
        pad.poll(h);
    }
}

// ---- the poll ----

const fn axis_u8(raw: i32) -> u8 {
    let v = (raw + 32768) * 255 / 65535;
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u8
    }
}

const fn trigger_u8(raw: i32) -> u8 {
    let v = raw * 255 / 32767;
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u8
    }
}

impl Pad {
    /// The host, at most every [`POLL_INTERVAL_MS`].
    fn poll(&mut self, h: &dyn Host) {
        let now = h.now_ms();
        if self.last_poll != 0 && now.wrapping_sub(self.last_poll) < POLL_INTERVAL_MS {
            return;
        }
        self.last_poll = now;
        self.fresh = [true; ports::HOST];
        let o = h.options();
        let cfg = config();
        self.poll_controllers(h, &o, now);
        let ign = cfg.ignore_real;
        if ign {
            // Test runs: the real controllers read idle and scripted input drives alone.
            for p in &mut self.ports {
                *p = Port {
                    connected: p.connected,
                    sensor: [512; 4],
                    ..Port::RELEASED
                };
            }
        } else {
            let p = &self.ports[0];
            if p.connected
                && (p.buttons != 0 || p.analog.iter().any(|&a| !(100..=156).contains(&a)))
            {
                KEYBOARD_PROMPTS.store(false, Ordering::Relaxed);
            }
        }
        let kbm = self.kbm.get_or_insert_with(|| {
            let on = cfg.kbm;
            if on && !ign {
                eprintln!("[cellPad] keyboard and mouse ready (click in the window for the mouse camera; Settings > Controls)");
            }
            kbm::Kbm::new(kbm::Binds::parse(var, |n| h.scancode(n), |l| eprintln!("{l}")), on)
        });
        let changes = crate::host_ui::items::bindings();
        if std::mem::replace(&mut kbm.changes, changes) != changes {
            kbm.binds = kbm::Binds::parse(var, |n| h.scancode(n), |l| eprintln!("{l}"));
        }
        if kbm.poll(h, &mut self.ports[0], &o, ign) {
            KEYBOARD_PROMPTS.store(true, Ordering::Relaxed);
        }
        self.hold_toggles(h, &o, ign);
        self.note_human(h, now);
        self.ui_capture(h, now);
        let [rx, ry, ..] = self.ports[0].analog;
        RIGHT_STICK.store(u16::from_le_bytes([rx, ry]), Ordering::Relaxed);
        for i in 0..ports::HOST {
            let on = self.ports[i].connected || i == 0;
            if on != self.reported[i] {
                self.reported[i] = on;
                self.changed[i] = true;
            }
        }
    }

    /// The controllers onto their ports, through the remap and the layouts.
    fn poll_controllers(&mut self, h: &dyn Host, o: &crate::host_options::HostOptions, now: u64) {
        for (e, p) in h.update() {
            self.hotplug(h, o, e == crate::pad::Event::Attached, p);
        }
        let remap = remap(h);
        let snaps: [Option<Snapshot>; ports::HOST] = std::array::from_fn(|i| h.snapshot(i));
        let layout = self.layout(h, o, snaps[0], now);
        LAYOUT.store(layout, Ordering::Relaxed);
        // The shoulder swap rides out the same blips as the layout.
        let present = snaps[0].is_some_and(|s| s.attached);
        let want = o.shoulder_swap != 0;
        let sh = if present || layout > 0 {
            self.shoulder_gone = 0;
            want
        } else if shoulder_swap() && want {
            if self.shoulder_gone == 0 {
                self.shoulder_gone = now;
            }
            now - self.shoulder_gone < BLIP_MS
        } else {
            self.shoulder_gone = 0;
            false
        };
        SHOULDER_SWAP.store(sh, Ordering::Relaxed);
        if snaps[0].is_none() {
            SWAP_NOW.store(layout != 0, Ordering::Relaxed);
            SHOULDERS_NOW.store(sh, Ordering::Relaxed);
        }
        let fam = config().test_family.unwrap_or_else(|| match snaps[0] {
            Some(s) if s.attached => match s.kind {
                host::kind::PS3 | host::kind::PS4 | host::kind::PS5 => {
                    if remap.custom {
                        3
                    } else {
                        0
                    }
                }
                host::kind::SWITCH_PRO | host::kind::JOYCON_LEFT..=host::kind::JOYCON_PAIR => 2,
                _ => 1,
            },
            _ => 0,
        });
        if fam != family() {
            eprintln!(
                "[cellPad] controller family for the prompts: {}",
                match fam {
                    3 => "PlayStation (remapped)",
                    2 => "Nintendo Switch",
                    1 => "Xbox",
                    _ => "PlayStation (or none)",
                }
            );
        }
        FAMILY.store(fam, Ordering::Relaxed);

        for (i, snap) in snaps.into_iter().enumerate() {
            let Some(s) = snap else {
                // No controller: a neutral pad; touch and keys add to it.
                self.ports[i] = Port {
                    sensor: ds::AT_REST,
                    ..Port::RELEASED
                };
                self.rumble[i] = Rumble::default();
                continue;
            };
            self.ports[i].connected = true;
            if self.rumble[i].sent_ms != 0 && now - self.rumble[i].sent_ms >= RUMBLE_RENEW_MS {
                self.rumble_send(h, i, now);
            }
            // Back goes through Select's tap-or-hold.
            let back = 1u32 << remap::BACK;
            let mut buttons = s.buttons & !back;
            if self.select(h, i, s.buttons & back != 0, now) {
                buttons |= back;
            }
            let inputs = remap::Inputs {
                buttons,
                lt: s.axes[4],
                rt: s.axes[5],
            };
            let swap = ds::swap(h, o, i);
            let shoulders = o.shoulder_swap != 0;
            if i == 0 {
                SWAP_NOW.store(swap, Ordering::Relaxed);
                SHOULDERS_NOW.store(shoulders, Ordering::Relaxed);
                // The ring is open while TRIANGLE is held 150 ms (a tap does not open it).
                let (plain, _, _) = remap.map(inputs, remap::Layout::default());
                let open = if plain & ctrl::TRIANGLE == 0 {
                    self.tri_ms = 0;
                    false
                } else {
                    if self.tri_ms == 0 {
                        self.tri_ms = now;
                    }
                    now - self.tri_ms >= kbm::RING_MS
                };
                QUICKSELECT.store(open, Ordering::Relaxed);
            }
            let l = remap::Layout {
                swap,
                shoulders,
                quickselect: quickselect(),
                hoverboots: hoverboots(),
            };
            let (mut btns, lt, rt) = remap.map(inputs, l);
            // Half-pull actions on a DualSense with weapon triggers: the shot at the click of
            // the trigger effect, a half pull the weapon's own thing.
            if i == 0
                && swap != shoulders
                && !l.quickselect
                && !l.hoverboots
                && s.kind == host::kind::PS5
                && o.ds_plus != 0
                && o.ds_triggers != 0
                // Its rhythm of presses would turn a toggled fire on and off.
                && o.r1_toggle == 0
                && h.weapon_events()
            {
                match h.weapon_fire(s.axes[5], now) {
                    0 => btns &= !ctrl::R1,
                    2 => btns |= ctrl::R1,
                    _ => {}
                }
            }
            let p = &mut self.ports[i];
            p.buttons = btns;
            p.analog = [
                axis_u8(s.axes[2]),
                axis_u8(s.axes[3]),
                axis_u8(s.axes[0]),
                axis_u8(s.axes[1]),
            ];
            for (k, &bit) in PRESS_BITS[..PRESS_L2].iter().enumerate() {
                p.press[k] = if btns & bit != 0 { 255 } else { 0 };
            }
            p.press[PRESS_L2] = trigger_u8(lt);
            p.press[PRESS_R2] = trigger_u8(rt);
            ds::motion(h, o, p, i);
            self.ds.poll(h, o, &mut self.ports[i], i, s.kind);
        }
        self.touch(h, snaps[0].is_some());
    }

    /// Which button layout the player is on, for UI that names buttons. Port 0 empty or
    /// reading detached for a moment keeps the layout it had for 3 s, so the prompts do not
    /// flip on a blip.
    fn layout(
        &mut self,
        h: &dyn Host,
        o: &crate::host_options::HostOptions,
        s: Option<Snapshot>,
        now: u64,
    ) -> i32 {
        if let Some(f) = config().test_layout {
            return f;
        }
        let (r, why) = match s {
            None => (0, 0),
            Some(s) if !s.attached => (0, 1),
            Some(_) if !ds::swap(h, o, 0) => (0, 2),
            Some(s) => (
                if matches!(s.kind, host::kind::PS3 | host::kind::PS4 | host::kind::PS5) {
                    1
                } else {
                    2
                },
                3,
            ),
        };
        let (last, n, gone) = &mut self.layout;
        if why < 2 && *last > 0 {
            if *gone == 0 {
                *gone = now;
            }
            if now - *gone < BLIP_MS {
                return *last;
            }
        } else {
            *gone = 0;
        }
        if r != *last {
            if *n < 100 {
                const WHY: [&str; 4] = [
                    "no controller on port 0",
                    "port 0's controller reads as detached",
                    "Fire button is R1 (PS3 layout)",
                    "Fire button is R2",
                ];
                eprintln!("[cellPad] layout {r}: {}", WHY[why]);
                *n += 1;
            }
            *last = r;
        }
        r
    }

    /// Select on every controller: held 0.6 s it opens the settings menu, so the game sees
    /// Select only once it is known to be a tap (on release, briefly). A press that starts
    /// with the menu open is the menu's.
    fn select(&mut self, h: &dyn Host, port: usize, down: bool, now: u64) -> bool {
        let s = &mut self.select[port];
        if down {
            if s.state == 0 {
                s.state = if h.capturing() { 2 } else { 1 };
                s.since = now;
            } else if s.state == 1 && h.capturing() {
                // Select and another button opened something (photo mode): neither a tap nor a
                // hold any more.
                s.state = 2;
            } else if s.state == 1 && now - s.since >= SELECT_HOLD_MS {
                s.state = 2;
                h.request_menu();
            }
        } else {
            if s.state == 1 {
                s.tap_until = now + SELECT_TAP_MS;
            }
            s.state = 0;
        }
        now < s.tap_until
    }

    /// On-screen touch controls drive port 0 while no gamepad is attached.
    fn touch(&mut self, h: &dyn Host, gamepad: bool) {
        h.touch_set_gamepad(gamepad);
        self.touch_held = 0;
        if config().ignore_real || !h.touch_active() {
            // Hidden: a finger held through it starts over afterwards.
            h.touch_reset();
            return;
        }
        if self.aspect <= 0.0 {
            #[allow(clippy::cast_precision_loss, reason = "screen sizes")]
            let a = h
                .display_size()
                .filter(|&(_, hh)| hh > 0)
                .map_or(16.0 / 9.0, |(w, hh)| w as f32 / hh as f32);
            self.aspect = if a < 1.0 { 1.0 / a } else { a };
        }
        let t = h.touch_poll(self.aspect);
        if t.finger {
            // A finger down shows the game's own controller prompts.
            KEYBOARD_PROMPTS.store(false, Ordering::Relaxed);
        }
        let p = &mut self.ports[0];
        p.buttons = t.buttons;
        self.touch_held = t.held;
        let [lx, ly, rx, ry] = t.sticks;
        p.analog = [rx, ry, lx, ly];
        for (k, &bit) in PRESS_BITS.iter().enumerate() {
            p.press[k] = if t.buttons & bit != 0 { 255 } else { 0 };
        }
    }

    /// Held buttons as toggles, on port 0's finished state. They latch only in play: a hooked
    /// camera active, the window focused, Settings closed, START, SELECT and TRIANGLE up. On the
    /// hoverboots L2, R2 and L1 accelerate and brake, so they hold whatever their setting says.
    fn hold_toggles(&mut self, h: &dyn Host, o: &crate::host_options::HostOptions, ign: bool) {
        let modes = u32::from(o.aim_toggle != 0)
            | u32::from(o.r2_toggle != 0) << 1
            | u32::from(o.l1_toggle != 0) << 2
            | u32::from(o.r1_toggle != 0) << 3;
        let modes = if hoverboots() { modes & 0b1000 } else { modes };
        let p = &mut self.ports[0];
        let in_play = modes != 0 && {
            let focused = ign || !h.video() || h.keyboard_focus();
            h.camera_active(h.perf_ns())
                && focused
                && !h.capturing()
                && p.buttons & (ctrl::START | ctrl::SELECT | ctrl::TRIANGLE) == 0
        };
        let mut s = crate::hold::Shoulders {
            buttons: p.buttons,
            held: self.touch_held,
            pressure: [
                p.press[PRESS_L2],
                p.press[PRESS_R2],
                p.press[PRESS_L1],
                p.press[PRESS_R1],
            ],
        };
        h.hold_toggles(modes, in_play, &mut s);
        p.buttons = s.buttons;
        [
            p.press[PRESS_L2],
            p.press[PRESS_R2],
            p.press[PRESS_L1],
            p.press[PRESS_R1],
        ] = s.pressure;
    }

    /// A person picked up a controller: scripted input stands down for 20 s. Only real
    /// devices count, not injected stick values.
    fn note_human(&self, _h: &dyn Host, now: u64) {
        let Some(p) = self.ports.iter().find(|p| {
            p.connected && (p.active() || p.analog.iter().any(|&a| a.abs_diff(128) > 40))
        }) else {
            return;
        };
        let t = HUMAN_MS.load(Ordering::Acquire);
        if t == 0 || now.wrapping_sub(t) > HUMAN_HOLD_MS {
            println!(
                "[cellPad] controller in use -- scripted input paused (buttons {:04X}, L2 {} R2 {}, sticks {},{} {},{})",
                p.buttons,
                p.press[PRESS_L2],
                p.press[PRESS_R2],
                p.analog[2],
                p.analog[3],
                p.analog[0],
                p.analog[1]
            );
        }
        HUMAN_MS.store(now, Ordering::Release);
    }

    /// While the settings menu is open the game sees an idle pad, and goes on seeing one after
    /// it closes until every button is up: the Cross that chose Resume must not also jump.
    fn ui_capture(&mut self, h: &dyn Host, now: u64) {
        let cap = h.capturing();
        if cap {
            self.ui_hold = true;
            HUMAN_MS.store(now, Ordering::Release);
            HOSTPRESS_N.store(0, Ordering::Release);
        }
        if !self.ui_hold {
            return;
        }
        let mut any = false;
        for p in &mut self.ports {
            any |= p.active();
            p.buttons = 0;
            p.analog = [128; 4];
            p.press = [0; 12];
        }
        if !cap && !any {
            self.ui_hold = false;
        }
    }

    /// Port `port`'s rumble to its controller, with a fresh duration.
    fn rumble_send(&mut self, h: &dyn Host, port: usize, now: u64) {
        if h.snapshot(port).is_none() {
            return;
        }
        let r = &mut self.rumble[port];
        let on = r.lo != 0 || r.hi != 0;
        h.rumble(port, r.lo, r.hi, if on { RUMBLE_HOLD_MS } else { 0 });
        r.sent_ms = if on { now } else { 0 };
    }

    /// `CELL_PAD_STATUS_ASSIGN_CHANGES` once for a port whose connection changed.
    fn status_take(&mut self, port: usize) -> u32 {
        if port < ports::HOST && std::mem::take(&mut self.changed[port]) {
            STATUS_ASSIGN_CHANGES
        } else {
            0
        }
    }

    /// Whether port `i` reads as connected (port 0 always does).
    fn connected(&self, i: usize) -> bool {
        i == 0 || (i < ports::HOST && self.ports[i].connected)
    }
}

// ---- the firmware's functions ----

pub fn cellPadInit(max_connect: u32) -> i32 {
    println!("[cellPad] Init(max_connect={max_connect})");
    let h = host::get();
    let mut pad = lock();
    if pad.on {
        return ALREADY;
    }
    // The bound is the 127-slot pad table, not the 7 ports: larger requests are clamped
    // (Resistance: Fall of Man asks for 8).
    if max_connect == 0 || max_connect > 127 {
        return INVALID;
    }
    pad.on = true;
    pad.max_connect = max_connect.min(7);
    pad.settings = [0; ports::MAX];
    pad.ports = [Port::RELEASED; ports::HOST];
    pad.last_poll = 0;
    if !pad.backend {
        h.init();
        pad.backend = true;
    }
    let o = h.options();
    for (e, p) in h.update() {
        pad.hotplug(h, &o, e == crate::pad::Event::Attached, p);
    }
    // Keycaps to start with only with neither a controller nor touch controls.
    KEYBOARD_PROMPTS.store(
        h.snapshot(0).is_none() && !h.touch_active(),
        Ordering::Relaxed,
    );
    pad.poll(h);
    // What is there at start is the baseline; only later changes are flagged.
    for i in 0..ports::HOST {
        pad.reported[i] = pad.ports[i].connected || i == 0;
        pad.changed[i] = false;
    }
    CELL_OK
}

pub fn cellPadEnd() -> i32 {
    println!("[cellPad] End()");
    let h = host::get();
    let mut pad = lock();
    if !pad.on {
        return NOT_OPENED;
    }
    for (i, p) in pad.ports.iter_mut().enumerate() {
        if h.snapshot(i).is_some() {
            *p = Port::RELEASED;
        }
    }
    h.shutdown();
    pad.rumble = [Rumble::default(); ports::HOST];
    pad.on = false;
    pad.max_connect = 0;
    CELL_OK
}

/// `CellPadData`: `len`, then 64 big-endian words.
fn store_packet(ea: u32, len: i32, b: &[u16; 64]) {
    guest::wi32(ea, len);
    for (k, [hi, lo]) in (0u32..).zip(b.as_chunks::<2>().0) {
        guest::w32(ea + 4 + k * 4, u32::from(*hi) << 16 | u32::from(*lo));
    }
}

pub fn cellPadGetData(port: u32, data: u32) -> i32 {
    let h = host::get();
    let mut pad = lock();
    if !pad.said_get {
        pad.said_get = true;
        println!("[cellPad] GetData polling begins (port {port})");
    }
    if !pad.on {
        return NOT_OPENED;
    }
    if port >= pad.max_connect || data == 0 {
        return INVALID;
    }
    pad.poll(h);
    let i = port as usize;
    let mut b = [0u16; 64];
    let mut len = 0;
    if pad.connected(i) {
        len = pad.packet(h, i, &mut b);
    }
    if i == 0 {
        // START presses and fire as the title sees them, for the host's features.
        pad.start(h, &mut b, len > 0);
        let fire = b[3] & (ctrl::R1 >> 8) != 0;
        if fire && !pad.prev_fire {
            FIRE_MS.store(h.guest_ms(), Ordering::Relaxed);
        }
        pad.prev_fire = fire;
        FIRE_HELD.store(fire, Ordering::Relaxed);
    }
    // Compiling shaders at start: the game sees the pad at rest (Circle skips the compile).
    if h.prewarm_held() {
        if b[3] & (ctrl::CIRCLE >> 8) != 0 {
            h.prewarm_skip();
        }
        b = [0; 64];
        b[4..8].fill(0x80);
    }
    drop(pad);
    store_packet(data, len, &b);
    CELL_OK
}

impl Pad {
    /// START in port 0's packet: the player's opens the card while a cutscene plays, and is
    /// kept from the title until it is up again; Skip cutscene's goes through.
    fn start(&mut self, h: &dyn Host, b: &mut [u16; 64], report: bool) {
        let down = b[2] & ctrl::START != 0;
        let skip = SKIP_N.load(Ordering::Acquire);
        if skip != 0 {
            if skip == SKIP_REPORTS {
                START_PRESSES.fetch_add(1, Ordering::AcqRel);
            }
            if report || skip == SKIP_REPORTS {
                SKIP_N.store(skip - 1, Ordering::Release);
            }
            b[2] |= ctrl::START;
        } else {
            if down && !self.prev_start {
                self.start_kept = h.cutscene_start();
                if !self.start_kept {
                    START_PRESSES.fetch_add(1, Ordering::AcqRel);
                }
            }
            self.start_kept &= down;
            if self.start_kept {
                b[2] &= !ctrl::START;
            }
        }
        self.prev_start = down;
    }

    /// Port `i`'s packet into `b`; returns its `len`.
    #[allow(clippy::too_many_lines, reason = "the packet's sources, in order")]
    fn packet(&mut self, h: &dyn Host, i: usize, b: &mut [u16; 64]) -> i32 {
        let cfg = config();
        let setting = self.settings[i];
        let full = if setting & SETTING_SENSOR != 0 {
            LEN_SENSOR
        } else if setting & SETTING_PRESS != 0 {
            LEN_PRESS
        } else {
            LEN_DEFAULT
        };
        // One packet per host report: a read with nothing new ends the title's drain. Only
        // the hold counts of scripted input below spend on a positive report.
        let mut len = full;
        if !cfg.always_change {
            if self.fresh[i] {
                self.fresh[i] = false;
            } else {
                len = 0;
            }
        }
        // Word 0 is reserved and 0 on hardware (Guitar Hero 3 drops a packet with anything
        // there); word 1 carries the pad mode in its high nibble and len / 2.
        b[1] = 0x70 | u16::try_from((full / 2) & 0xF).unwrap_or(0);
        let mut btns = self.ports[i].buttons;
        if i == 0 {
            let now = h.now_ms();
            if self.script_t0 == 0 {
                self.script_t0 = now;
            }
            #[allow(clippy::cast_precision_loss, reason = "seconds into the run")]
            let secs = (now - self.script_t0) as f64 / 1000.0;
            let ok = scripted_ok(h);
            if ok && !cfg.script.is_empty() {
                btns |= self.script.step(&cfg.script, secs);
            }
            if let Some(path) = &cfg.pad_file {
                let p = &mut self.ports[0];
                if !ok {
                    self.file.stand_down(path, &mut p.analog);
                } else {
                    // Compiling shaders: no new command, a held one runs on.
                    let take = !h.prewarm_held();
                    btns |= self
                        .file
                        .step(path, take, len > 0, &mut p.analog, &mut p.connected);
                }
            }
            // The host's press: claimed in one step that also checks for a person at the
            // controls, who drops it.
            let mut n = HOSTPRESS_N.load(Ordering::Acquire);
            let mut give = false;
            while n > 0 {
                give = !player_active();
                let next = if !give {
                    0
                } else if len > 0 {
                    n - 1
                } else {
                    n
                };
                match HOSTPRESS_N.compare_exchange(n, next, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => break,
                    Err(cur) => n = cur,
                }
            }
            if n > 0 && give {
                #[allow(clippy::cast_possible_truncation, reason = "a 16-bit mask")]
                {
                    btns |= HOSTPRESS_MASK.load(Ordering::Relaxed) as u16;
                }
            }
        }
        let mut analog = self.ports[i].analog;
        if i == 0 {
            if let Some((ax, left)) = h.companion(btns, analog, h.capturing()) {
                btns |= ax;
                if let Some([x, y]) = left {
                    // The companion's stick goes in this packet only.
                    analog[2] = x;
                    analog[3] = y;
                }
            }
            if let Some((v, from, until)) = cfg.stick {
                #[allow(clippy::cast_precision_loss, reason = "seconds into the run")]
                let secs = (h.now_ms() - self.script_t0) as f64 / 1000.0;
                if scripted_ok(h) && secs >= from && secs < until {
                    let p = &mut self.ports[0];
                    p.analog = [v[2], v[3], v[0], v[1]];
                    p.connected = true;
                    analog = p.analog;
                }
            }
        }
        b[2] = btns & 0xFF;
        b[3] = btns >> 8;
        for (w, &a) in b[4..8].iter_mut().zip(&analog) {
            *w = u16::from(a);
        }
        let p = &self.ports[i];
        if setting & SETTING_PRESS != 0 {
            for (k, (&v, &bit)) in p.press.iter().zip(&PRESS_BITS).enumerate() {
                // A button whose bit is set reads full: injected input sets only the bits.
                b[8 + k] = if btns & bit != 0 { 255 } else { u16::from(v) };
            }
        }
        if setting & SETTING_SENSOR != 0 {
            let s = if p.has_motion { p.sensor } else { ds::AT_REST };
            b[20..24].copy_from_slice(&s);
        }
        len
    }
}

/// `cellPadGetInfo` (v1, `CellPadInfo`): its arrays are sized for 127 pads, not 7, so status
/// sits at +0x208 (Guitar Hero 3 reads it there).
pub fn cellPadGetInfo(info: u32) -> i32 {
    let h = host::get();
    let mut pad = lock();
    if !pad.on {
        return NOT_OPENED;
    }
    if info == 0 {
        return INVALID;
    }
    pad.poll(h);
    let max = pad.max_connect as usize;
    let on = |pad: &Pad, i: usize| i < max && i < ports::HOST && pad.connected(i);
    let now = (0..max).filter(|&i| on(&pad, i)).count();
    guest::w32(info, pad.max_connect);
    guest::w32(info + 4, u32::try_from(now).unwrap_or(0));
    guest::w32(info + 8, 0);
    for k in 0..ports::MAX {
        let c = on(&pad, k);
        let i = u32::try_from(k).unwrap_or(0);
        guest::w16(info + 0x0C + i * 2, if c { 0x054C } else { 0 });
        guest::w16(info + 0x10A + i * 2, if c { 0x0268 } else { 0 });
        let status = if c { STATUS_CONNECTED } else { 0 } | pad.status_take(k);
        guest::w8(info + 0x208 + i, u8::try_from(status).unwrap_or(0));
    }
    CELL_OK
}

/// The port words `CellPadInfo2` and `CellPadPeriphInfo` share: status, setting, capability
/// and type (and with `periph` class and profile, both 0) per port. Returns how many connect.
fn port_words(pad: &mut Pad, periph: bool) -> (u32, Vec<[u32; ports::MAX]>) {
    let mut cols = vec![[0u32; ports::MAX]; if periph { 6 } else { 4 }];
    let mut now = 0;
    let limit = if periph { ports::MAX } else { ports::HOST };
    for i in 0..(pad.max_connect as usize).min(limit) {
        if pad.connected(i) {
            cols[0][i] = STATUS_CONNECTED | pad.status_take(i);
            cols[1][i] = pad.settings[i];
            cols[2][i] = CAPABILITY;
            now += 1;
        } else {
            cols[0][i] = pad.status_take(i);
        }
    }
    (now, cols)
}

fn store_info(ea: u32, max: u32, now: u32, cols: &[[u32; ports::MAX]]) {
    guest::w32(ea, max);
    guest::w32(ea + 4, now);
    guest::w32(ea + 8, 0);
    for (w, v) in (0u32..).zip(cols.iter().flatten()) {
        guest::w32(ea + 12 + w * 4, *v);
    }
}

pub fn cellPadGetInfo2(info: u32) -> i32 {
    let h = host::get();
    let mut pad = lock();
    if !pad.on {
        return NOT_OPENED;
    }
    if info == 0 {
        return INVALID;
    }
    pad.poll(h);
    let (now, cols) = port_words(&mut pad, false);
    let max = pad.max_connect;
    drop(pad);
    store_info(info, max, now, &cols);
    CELL_OK
}

/// `cellPadPeriphGetInfo`: the peripheral-class view (Little Big Planet polls it at boot),
/// standard pads on the ports `cellPadGetInfo2` reports.
pub fn cellPadPeriphGetInfo(info: u32) -> i32 {
    let h = host::get();
    let mut pad = lock();
    if !pad.on {
        return NOT_OPENED;
    }
    if info == 0 {
        return INVALID;
    }
    pad.poll(h);
    let (now, cols) = port_words(&mut pad, true);
    let max = pad.max_connect;
    if pad.periph_said < 2 {
        pad.periph_said += 1;
        println!("[cellPad] PeriphGetInfo(max={max} now={now}) -> STANDARD class");
    }
    drop(pad);
    store_info(info, max, now, &cols);
    CELL_OK
}

/// The open-and-valid-port check the setting calls share.
fn port_ok(pad: &Pad, port: u32) -> Result<usize, i32> {
    if !pad.on {
        return Err(NOT_OPENED);
    }
    usize::try_from(port)
        .ok()
        .filter(|&p| p < ports::MAX)
        .ok_or(INVALID)
}

pub fn cellPadSetPortSetting(port: u32, setting: u32) -> i32 {
    println!("[cellPad] SetPortSetting(port={port}, setting=0x{setting:X})");
    let mut pad = lock();
    match port_ok(&pad, port) {
        Ok(p) => {
            pad.settings[p] = setting;
            CELL_OK
        }
        Err(e) => e,
    }
}

/// Press mode: the pad advertises it, so it is supported.
pub fn cellPadInfoPressMode(port: u32) -> i32 {
    port_ok(&lock(), port).map_or_else(|e| e, |_| 1)
}

pub fn cellPadSetPressMode(port: u32, mode: u32) -> i32 {
    set_mode(port, mode, SETTING_PRESS)
}

/// Sensor mode: the pad advertises it too; on, packets carry the at-rest readings (or a
/// DualSense's motion).
pub fn cellPadInfoSensorMode(port: u32) -> i32 {
    port_ok(&lock(), port).map_or_else(|e| e, |_| 1)
}

pub fn cellPadSetSensorMode(port: u32, mode: u32) -> i32 {
    set_mode(port, mode, SETTING_SENSOR)
}

fn set_mode(port: u32, mode: u32, bit: u32) -> i32 {
    let mut pad = lock();
    let p = match port_ok(&pad, port) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let was = pad.settings[p] & bit;
    if mode != 0 {
        pad.settings[p] |= bit;
    } else {
        pad.settings[p] &= !bit;
    }
    if bit == SETTING_SENSOR && was != pad.settings[p] & bit {
        println!(
            "[cellPad] SetSensorMode(port {port}) -> {}",
            if mode != 0 { "on" } else { "off" }
        );
    }
    CELL_OK
}

/// A DualShock 3's capabilities.
pub fn cellPadGetCapabilityInfo(port: u32, info: u32) -> i32 {
    if let Err(e) = port_ok(&lock(), port) {
        return e;
    }
    if info == 0 {
        return INVALID;
    }
    guest::w32(info, CAPABILITY);
    for k in 1..64 {
        guest::w32(info + k * 4, 0);
    }
    CELL_OK
}

/// Rumble: the small motor (motor 0) is on or off, the large one (motor 1) 0-255; they stay
/// as set until set again. Large goes to the host's low-frequency motor, small to the high.
pub fn cellPadSetActDirect(port: u32, param: u32) -> i32 {
    let h = host::get();
    let mut pad = lock();
    let p = match port_ok(&pad, port) {
        Ok(p) => p,
        Err(e) => return e,
    };
    if param == 0 {
        return INVALID;
    }
    if p >= ports::HOST {
        return CELL_OK;
    }
    let [small, large] = guest::r16(param).to_be_bytes();
    let (lo, hi) = (u16::from(large) * 257, if small != 0 { 0xFFFF } else { 0 });
    pad.rumble[p].lo = lo;
    pad.rumble[p].hi = hi;
    let Some(s) = h.snapshot(p) else {
        return CELL_OK;
    };
    let o = h.options();
    let firing = pad.ports[p].buttons & ctrl::R1 != 0;
    if s.kind == host::kind::PS5 && o.ds_plus != 0 && ds::fire_r2(h, &o, p) {
        pad.ds.kick(h, &o, p, firing, large, small != 0);
    }
    let now = h.now_ms();
    // A DualSense's audio haptics carry the rumble as tones: SDL's rumble would stop them.
    if p == 0 && h.ds_haptics() && s.kind == host::kind::PS5 {
        h.haptics_motors(large, small, now);
        pad.rumble[0].sent_ms = 0;
        return CELL_OK;
    }
    // The Rumble setting (0 off); agent test runs leave the owner's pad still.
    let k = if config().ignore_real {
        0
    } else {
        u32::try_from(o.ds_rumble.clamp(0, 100)).unwrap_or(0) * 257 / 100
    };
    h.haptics_strength(i32::try_from(k * 100 / 257).unwrap_or(0));
    pad.rumble[p].lo = u16::try_from(u32::from(lo) * k / 257).unwrap_or(u16::MAX);
    pad.rumble[p].hi = u16::try_from(u32::from(hi) * k / 257).unwrap_or(u16::MAX);
    pad.rumble_send(h, p, now);
    // Impulse triggers (Xbox One / Series): the fire trigger rumbles while held.
    if o.ds_triggers != 0 && ds::fire_r2(h, &o, p) && h.has_rumble_triggers(p) {
        let m = u32::from(large.max(if small != 0 { 255 } else { 0 }));
        let r = if firing {
            u16::try_from(m * k / 2).unwrap_or(u16::MAX)
        } else {
            0
        };
        h.rumble_triggers(p, 0, r, 100);
    }
    CELL_OK
}

/// Nothing is buffered beyond the next report.
pub fn cellPadClearBuf(port: u32) -> i32 {
    port_ok(&lock(), port).map_or_else(|e| e, |_| CELL_OK)
}

#[cfg(test)]
mod tests;
