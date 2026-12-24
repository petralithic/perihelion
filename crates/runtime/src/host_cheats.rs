//! The Settings menu's cheats (the game's `APH_CHEATS=1` cheat menu, behind Advanced): the rows, their values and what Left, Right and Cross do. What each
//! cheat does is the game's (`rsx_cheat_api`); the rows only ask and queue. Ported from
//! `libs/video/rsx_host_ui.c` (`ch_*`, `k_rows_cheats`, `rsx_host_ui_set_cheats`).

use std::ffi::{CStr, c_char, c_int};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::host_ui::menu::Kind;

/// The cheat rows' ids .
#[allow(missing_docs)]
pub mod cid {
    pub const BOLTAMT: i32 = 41;
    pub const ADDBOLTS: i32 = 42;
    pub const WPN: i32 = 43;
    pub const WPNUP: i32 = 44;
    pub const WPNMAX: i32 = 45;
    pub const WPNRESET: i32 = 46;
    pub const GOD: i32 = 47;
    pub const DEST: i32 = 48;
    pub const GO: i32 = 49;
}

/// `RSX_CHEAT_*`: the commands a row queues with the game.
#[allow(missing_docs)]
pub mod cmd {
    pub const BOLTS: i32 = 1;
    pub const WEAPON_UP: i32 = 2;
    pub const WEAPONS_MAX: i32 = 3;
    pub const WEAPONS_RESET: i32 = 4;
    pub const GOD: i32 = 5;
    pub const GO: i32 = 6;
}

/// `rsx_cheat_api` (rsx_host_ui.h): the game's side, every function optional.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CheatApi {
    pub weapons: Option<unsafe extern "C" fn(*mut c_int, c_int) -> c_int>,
    pub weapon:
        Option<unsafe extern "C" fn(c_int, *mut c_char, c_int, *mut c_int, *mut c_int) -> c_int>,
    pub n_dests: Option<unsafe extern "C" fn() -> c_int>,
    pub dest: Option<unsafe extern "C" fn(c_int) -> *const c_char>,
    pub command: Option<unsafe extern "C" fn(c_int, c_int)>,
    pub god: Option<unsafe extern "C" fn() -> c_int>,
}

const BOLTS: [i32; 4] = [1000, 10_000, 100_000, 1_000_000];
/// How long a row says what its press did.
const SAY_FOR: Duration = Duration::from_secs(4);

struct State {
    api: Option<CheatApi>,
    bolt: usize,
    weapon: usize,
    dest: i32,
    said: Option<(i32, &'static str, Instant)>,
}

static STATE: Mutex<State> = Mutex::new(State {
    api: None,
    bolt: 1,
    weapon: 0,
    dest: 0,
    said: None,
});

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

impl CheatApi {
    fn weapons(&self) -> Vec<c_int> {
        let mut ids = [0; 32];
        let n = self.weapons.map_or(0, |f| {
            // SAFETY: the game's function writes at most `max` ids.
            unsafe { f(ids.as_mut_ptr(), 32) }
        });
        ids[..usize::try_from(n).unwrap_or(0).min(32)].to_vec()
    }
    fn n_dests(&self) -> c_int {
        // SAFETY: the game's function.
        self.n_dests.map_or(0, |f| unsafe { f() })
    }
    fn god_on(&self) -> bool {
        // SAFETY: the game's function.
        self.god.is_some_and(|f| unsafe { f() } != 0)
    }
    fn command(&self, c: c_int, arg: c_int) {
        if let Some(f) = self.command {
            // SAFETY: the game's function; it only queues.
            unsafe { f(c, arg) };
        }
    }
}

impl State {
    /// The selected weapon's id (the selection kept within what the game has), or `None`.
    fn weapon_sel(&mut self, api: &CheatApi) -> Option<c_int> {
        let ids = api.weapons();
        if ids.is_empty() {
            return None;
        }
        self.weapon = self.weapon.min(ids.len() - 1);
        Some(ids[self.weapon])
    }
    fn say(&mut self, row: i32, msg: &'static str) {
        self.said = Some((row, msg, Instant::now()));
    }
}

const fn is_cheat(row: i32) -> bool {
    row >= cid::BOLTAMT && row <= cid::GO
}

/// Whether the game gave the menu its cheats (`rsx_host_ui_set_cheats`).
#[must_use]
pub fn present() -> bool {
    state().api.is_some()
}

/// Row `row`'s value text, or `None` for a row that isn't a cheat row.
#[must_use]
pub fn value(row: i32) -> Option<String> {
    if !is_cheat(row) {
        return None;
    }
    let mut s = state();
    if let Some((r, msg, at)) = s.said
        && r == row
        && at.elapsed() < SAY_FOR
    {
        return Some(msg.into());
    }
    let api = s.api.unwrap_or_default();
    Some(match row {
        cid::BOLTAMT => {
            let v = BOLTS[s.bolt];
            if v >= 1_000_000 {
                format!("{},{:03},{:03}", v / 1_000_000, v / 1000 % 1000, v % 1000)
            } else {
                format!("{},{:03}", v / 1000, v % 1000)
            }
        }
        cid::WPN => {
            let none = "No weapons with levels yet".to_owned();
            let (Some(w), Some(f)) = (s.weapon_sel(&api), api.weapon) else {
                return Some(none);
            };
            let mut name = [0 as c_char; 64];
            let (mut lv, mut top) = (0, 0);
            // SAFETY: the game writes a NUL-terminated name of at most 64 bytes.
            if unsafe { f(w, name.as_mut_ptr(), 64, &raw mut lv, &raw mut top) } == 0 {
                return Some(none);
            }
            name[63] = 0;
            // SAFETY: NUL-terminated just above.
            let name = unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy();
            format!("{name}  {} / {}", lv + 1, top + 1)
        }
        cid::GOD => if api.god_on() { "On" } else { "Off" }.into(),
        cid::DEST => {
            let nd = api.n_dests();
            if nd <= 0 {
                return Some(String::new());
            }
            s.dest = s.dest.rem_euclid(nd);
            api.dest.map_or_else(String::new, |f| {
                // SAFETY: the game's destination name, NUL-terminated (or null).
                let p = unsafe { f(s.dest) };
                if p.is_null() {
                    String::new()
                } else {
                    // SAFETY: as above.
                    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
                }
            })
        }
        _ => String::new(),
    })
}

/// What a press on a cheat row did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Press {
    /// Not a cheat row (or no cheats): the caller handles it.
    NotMine,
    Done,
    /// Done, and the menu closes (a teleport).
    Close,
}

/// Left or Right (`dir`), or Cross (`enter`) on row `row`.
pub fn adjust(row: i32, dir: i32, enter: bool) -> Press {
    let mut s = state();
    let Some(api) = s.api.filter(|_| is_cheat(row)) else {
        return Press::NotMine;
    };
    match row {
        cid::BOLTAMT => {
            s.bolt = usize::try_from((i32::try_from(s.bolt).unwrap_or(0) + dir).rem_euclid(4))
                .unwrap_or(0);
        }
        cid::WPN => {
            let n = api.weapons().len();
            if n > 0 {
                let n_i = i32::try_from(n).unwrap_or(1);
                let at = i32::try_from(s.weapon).unwrap_or(0);
                s.weapon = usize::try_from((at + dir).rem_euclid(n_i)).unwrap_or(0);
            }
        }
        cid::GOD => api.command(cmd::GOD, c_int::from(!api.god_on())),
        cid::DEST => {
            let nd = api.n_dests();
            if nd > 0 {
                s.dest = (s.dest + dir).rem_euclid(nd);
            }
        }
        cid::ADDBOLTS if enter => {
            api.command(cmd::BOLTS, BOLTS[s.bolt]);
            s.say(row, "Added");
        }
        cid::WPNUP if enter => match s.weapon_sel(&api) {
            Some(w) => {
                api.command(cmd::WEAPON_UP, w);
                s.say(row, "One level up");
            }
            None => s.say(row, "No weapon picked"),
        },
        cid::WPNMAX if enter => {
            api.command(cmd::WEAPONS_MAX, 0);
            s.say(row, "Done");
        }
        cid::WPNRESET if enter => {
            api.command(cmd::WEAPONS_RESET, 0);
            s.say(row, "Done");
        }
        cid::GO if enter => {
            api.command(cmd::GO, s.dest);
            s.say(row, "On the way");
            return Press::Close;
        }
        _ => {}
    }
    Press::Done
}

/// The rows: their ids (0 for a heading), how each works and its label.
pub const ROWS: &[(i32, Kind, &str)] = &[
    (
        0,
        Kind::Head,
        "No skill points or trophies while cheats are on",
    ),
    (cid::BOLTAMT, Kind::Choice, "Bolts to add"),
    (cid::ADDBOLTS, Kind::Do, "Add bolts"),
    (0, Kind::Head, "Weapons"),
    (cid::WPN, Kind::Choice, "Weapon"),
    (cid::WPNUP, Kind::Do, "Add a level to it"),
    (cid::WPNMAX, Kind::Do, "Max out every weapon"),
    (cid::WPNRESET, Kind::Do, "Reset every weapon to level 1"),
    (cid::GOD, Kind::Choice, "God mode"),
    (0, Kind::Head, "Teleport"),
    (cid::DEST, Kind::Choice, "Destination"),
    (cid::GO, Kind::Do, "Go there"),
];

/// `void rsx_host_ui_set_cheats(const rsx_cheat_api* api)`: the game's cheats (copied; null
/// removes them).
///
/// # Safety
/// `api` is null or points at an `rsx_cheat_api` whose functions stay valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_host_ui_set_cheats(api: *const CheatApi) {
    // SAFETY: as the caller promises.
    state().api = unsafe { api.as_ref() }.copied();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicI32, Ordering};

    static LAST: AtomicI32 = AtomicI32::new(0);
    static GOD: AtomicI32 = AtomicI32::new(0);

    unsafe extern "C" fn weapons(ids: *mut c_int, max: c_int) -> c_int {
        assert!(max >= 2);
        // SAFETY: room for `max`.
        unsafe {
            *ids = 7;
            *ids.add(1) = 9;
        }
        2
    }
    unsafe extern "C" fn weapon(
        id: c_int,
        name: *mut c_char,
        n: c_int,
        lv: *mut c_int,
        top: *mut c_int,
    ) -> c_int {
        let s = if id == 7 { c"Lancer" } else { c"Combuster" };
        assert!(n >= 16);
        // SAFETY: room for `n` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(s.as_ptr(), name, s.count_bytes() + 1);
            *lv = 1;
            *top = 4;
        }
        1
    }
    unsafe extern "C" fn n_dests() -> c_int {
        3
    }
    unsafe extern "C" fn dest(i: c_int) -> *const c_char {
        [c"Zolar Forest", c"Axon", c"Great Clock"][usize::try_from(i).unwrap()].as_ptr()
    }
    unsafe extern "C" fn command(c: c_int, arg: c_int) {
        LAST.store(c * 10_000_000 + arg, Ordering::SeqCst);
        if c == cmd::GOD {
            GOD.store(arg, Ordering::SeqCst);
        }
    }
    unsafe extern "C" fn god() -> c_int {
        GOD.load(Ordering::SeqCst)
    }

    #[test]
    fn cheat_rows_as_the_c_had_them() {
        assert_eq!(
            adjust(cid::BOLTAMT, 1, false),
            Press::NotMine,
            "no cheats yet"
        );
        let api = CheatApi {
            weapons: Some(weapons),
            weapon: Some(weapon),
            n_dests: Some(n_dests),
            dest: Some(dest),
            command: Some(command),
            god: Some(god),
        };
        // SAFETY: a static API.
        unsafe { rsx_host_ui_set_cheats(&raw const api) };
        assert!(present());
        assert_eq!(value(cid::BOLTAMT).unwrap(), "10,000");
        adjust(cid::BOLTAMT, 1, false);
        adjust(cid::BOLTAMT, 1, false);
        assert_eq!(value(cid::BOLTAMT).unwrap(), "1,000,000");
        adjust(cid::BOLTAMT, 1, false);
        assert_eq!(value(cid::BOLTAMT).unwrap(), "1,000");
        assert_eq!(value(cid::WPN).unwrap(), "Lancer  2 / 5");
        adjust(cid::WPN, -1, false);
        assert_eq!(value(cid::WPN).unwrap(), "Combuster  2 / 5");
        assert_eq!(adjust(cid::WPNUP, 1, true), Press::Done);
        assert_eq!(LAST.load(Ordering::SeqCst), cmd::WEAPON_UP * 10_000_000 + 9);
        assert_eq!(value(cid::WPNUP).unwrap(), "One level up");
        assert_eq!(value(cid::GOD).unwrap(), "Off");
        adjust(cid::GOD, 1, false);
        assert_eq!(value(cid::GOD).unwrap(), "On");
        adjust(cid::DEST, -1, false);
        assert_eq!(value(cid::DEST).unwrap(), "Great Clock");
        assert_eq!(adjust(cid::GO, 1, true), Press::Close);
        assert_eq!(LAST.load(Ordering::SeqCst), cmd::GO * 10_000_000 + 2);
        assert_eq!(
            adjust(cid::GO, 1, false),
            Press::Done,
            "Left/Right on Go does nothing"
        );
        assert_eq!(adjust(0, 1, false), Press::NotMine, "a heading");
        // SAFETY: null removes them.
        unsafe { rsx_host_ui_set_cheats(std::ptr::null()) };
        assert!(!present());
    }
}
