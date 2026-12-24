//! cellSysutil: the title's system callbacks, what waits for its next poll, the system cache
//! and the boot disc. The system parameters are in [`super::param`].
//!
//! The firmware never calls a title back from inside the call that caused it. A completion (a
//! dialog's answer, a finished sign-in) and an event (the system menu, a request to quit) both
//! wait until the title polls `cellSysutilCheckCallback`, and run on the thread that polls.

#![allow(non_snake_case, reason = "the firmware's names")]

use super::{game, msg_dialog};
use crate::hle::{CELL_EINVAL, CELL_OK, err, guest};
use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::{Mutex, MutexGuard, PoisonError};

const ERROR_NUM: i32 = err(0x8002_B004);

/// Callbacks a title may have registered at once.
pub const SLOTS: usize = 4;
/// Events held for a title that has stopped polling.
const EVENTS_MAX: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Callback {
    opd: u32,
    userdata: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Event {
    slot: usize,
    status: u32,
    param: u32,
}

/// A guest function and the eight arguments it gets.
type Call = (u32, [u64; 8]);

struct Sysutil {
    callbacks: [Option<Callback>; SLOTS],
    events: VecDeque<Event>,
    completions: Vec<Call>,
}

impl Sysutil {
    const fn new() -> Self {
        Self {
            callbacks: [None; SLOTS],
            events: VecDeque::new(),
            completions: Vec::new(),
        }
    }

    fn queue_event(&mut self, e: Event) -> bool {
        let room = self.events.len() < EVENTS_MAX;
        if room {
            self.events.push_back(e);
        }
        room
    }

    /// The next event's call, passing over those for a slot with no callback.
    fn next_event(&mut self) -> Option<Call> {
        while let Some(e) = self.events.pop_front() {
            if let Some(cb) = self.callbacks[e.slot] {
                let args = [e.status, e.param, cb.userdata, 0, 0, 0, 0, 0];
                return Some((cb.opd, args.map(u64::from)));
            }
        }
        None
    }
}

static STATE: Mutex<Sysutil> = Mutex::new(Sysutil::new());

fn state() -> MutexGuard<'static, Sysutil> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Queues a call of the guest function at `opd` for the title's next poll. A null `opd` is a
/// title that wants no answer.
pub fn queue_completion(opd: u32, args: [u64; 8]) {
    if opd != 0 {
        state().completions.push((opd, args));
    }
}

/// Queues event `status` for every callback the title has registered by its next poll.
pub fn broadcast(status: u32, param: u32) {
    let mut s = state();
    for slot in 0..SLOTS {
        let e = Event {
            slot,
            status,
            param,
        };
        if !s.queue_event(e) {
            println!("[cellSysutil] event queue full, dropping status=0x{status:X}");
            return;
        }
    }
}

/// Runs what is waiting, through `call`. No lock is held while the guest runs, so a callback
/// may queue, register or poll; what it queues as a completion waits for the next poll.
fn poll(state: &Mutex<Sysutil>, call: impl Fn(u32, [u64; 8])) {
    thread_local! {
        static IN_COMPLETIONS: Cell<bool> = const { Cell::new(false) };
    }
    let lock = || state.lock().unwrap_or_else(PoisonError::into_inner);
    if !IN_COMPLETIONS.replace(true) {
        let batch = std::mem::take(&mut lock().completions);
        for (opd, args) in batch {
            call(opd, args);
        }
        IN_COMPLETIONS.set(false);
    }
    loop {
        let next = lock().next_event();
        let Some((opd, args)) = next else { break };
        call(opd, args);
    }
}

fn slot(n: i32) -> Option<usize> {
    usize::try_from(n).ok().filter(|&n| n < SLOTS)
}

/// A null `func` clears the slot: some titles unregister that way.
pub fn cellSysutilRegisterCallback(n: i32, func: u32, userdata: u32) -> i32 {
    println!("[cellSysutil] RegisterCallback(slot={n}, func=0x{func:08X})");
    let Some(n) = slot(n) else { return ERROR_NUM };
    state().callbacks[n] = (func != 0).then_some(Callback {
        opd: func,
        userdata,
    });
    CELL_OK
}

pub fn cellSysutilUnregisterCallback(n: i32) -> i32 {
    println!("[cellSysutil] UnregisterCallback(slot={n})");
    let Some(n) = slot(n) else { return ERROR_NUM };
    state().callbacks[n] = None;
    CELL_OK
}

/// First the player's answer to a dialog, so that its callback runs on this same poll.
pub fn cellSysutilCheckCallback() -> i32 {
    msg_dialog::poll();
    poll(&STATE, |opd, args| guest::call(opd, &args));
    CELL_OK
}

// ---- System cache ----

/// `CellSysCacheParam`: `char cacheId[32]; char getCachePath[136]; void* reserved;`.
const CACHE_ID_SIZE: u32 = 32;
const CACHE_PATH_SIZE: usize = 136;

/// The cache's guest path for `id`, cut to fit the parameter with its NUL.
fn cache_path(id: &[u8]) -> Vec<u8> {
    let mut path = [b"/dev_hdd1/cache/", id].concat();
    path.truncate(CACHE_PATH_SIZE - 1);
    path
}

/// Answers the cache's path, and makes its host folder when /dev_hdd1 has one of its own
/// (`PS3_HDD1_ROOT`): a title whose first cache open fails never starts its media threads.
pub fn cellSysCacheMount(param: u32) -> i32 {
    if param == 0 {
        return CELL_EINVAL;
    }
    let id = guest::cstr(param, CACHE_ID_SIZE);
    let shown = String::from_utf8_lossy(&id);
    println!("[cellSysutil] SysCacheMount(id='{shown}')");
    let mut path = cache_path(&id);
    path.push(0);
    guest::write(param + CACHE_ID_SIZE, &path);
    if let Some(root) = std::env::var_os("PS3_HDD1_ROOT").filter(|r| !r.is_empty()) {
        let dir = std::path::Path::new(&root).join("cache").join(&*shown);
        match std::fs::create_dir_all(&dir) {
            Ok(()) => println!("[cellSysutil] cache folder {} ready", dir.display()),
            Err(e) => println!("[cellSysutil] no cache folder {}: {e}", dir.display()),
        }
    }
    CELL_OK // CELL_SYSCACHE_RET_OK_CLEARED
}

/// Leaves the folder's files alone: a title clears its cache to write it again.
pub fn cellSysCacheClear() -> i32 {
    println!("[cellSysutil] SysCacheClear()");
    CELL_OK
}

// ---- Boot disc ----

/// `CellDiscGameSystemFileParam` starts with `char titleId[10]`.
const TITLE_ID_SIZE: usize = 10;

/// Always a disc boot: the disc's tree is what cellFs serves. (The firmware answers 0x8002BD02
/// for a title that runs from the hard disk.)
pub fn cellDiscGameGetBootDiscInfo(param: u32) -> i32 {
    write_boot_disc(param, game::title_id())
}

fn write_boot_disc(param: u32, mut id: Vec<u8>) -> i32 {
    if id.is_empty() {
        id = b"GAME00000".to_vec();
    }
    id.truncate(TITLE_ID_SIZE - 1);
    println!(
        "[cellSysutil] DiscGameGetBootDiscInfo() -> disc boot, title {}",
        String::from_utf8_lossy(&id)
    );
    if param != 0 {
        id.push(0);
        guest::write(param, &id);
    }
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    const OPD: u32 = 0x40_0000;

    fn with_callback(n: usize) -> Mutex<Sysutil> {
        let mut s = Sysutil::new();
        s.callbacks[n] = Some(Callback {
            opd: OPD,
            userdata: 0xFFFF_0010,
        });
        Mutex::new(s)
    }

    const fn event(slot: usize, status: u32) -> Event {
        Event {
            slot,
            status,
            param: 7,
        }
    }

    #[test]
    fn events_reach_registered_slots_in_order_after_completions() {
        let s = with_callback(1);
        {
            let mut g = s.lock().unwrap();
            for e in [event(0, 0x101), event(1, 0x131), event(1, 0x132)] {
                assert!(g.queue_event(e));
            }
            g.completions.push((0x50_0000, [1, 2, 0, 0, 0, 0, 0, 0]));
        }
        let got = RefCell::new(Vec::new());
        poll(&s, |opd, a| got.borrow_mut().push((opd, a[0], a[1], a[2])));
        assert_eq!(
            got.into_inner(),
            [
                (0x50_0000, 1, 2, 0),
                (OPD, 0x131, 7, 0xFFFF_0010),
                (OPD, 0x132, 7, 0xFFFF_0010)
            ]
        );
    }

    /// A dialog's callback that opens the next dialog and polls from inside itself.
    #[test]
    fn a_completion_queued_by_a_callback_waits_for_the_next_poll() {
        let s = Mutex::new(Sysutil::new());
        s.lock().unwrap().completions.push((1, [0; 8]));
        let calls = RefCell::new(Vec::new());
        let run = |opd: u32, _: [u64; 8]| {
            calls.borrow_mut().push(opd);
            if opd == 1 {
                s.lock().unwrap().completions.push((2, [0; 8]));
                poll(&s, |opd, _| calls.borrow_mut().push(opd + 100));
            }
        };
        poll(&s, run);
        assert_eq!(*calls.borrow(), [1]);
        poll(&s, run);
        assert_eq!(*calls.borrow(), [1, 2]);
    }

    #[test]
    fn a_title_that_stops_polling_keeps_the_oldest_events() {
        let mut s = Sysutil::new();
        for i in 0..EVENTS_MAX as u32 {
            assert!(s.queue_event(event(0, i)));
        }
        assert!(!s.queue_event(event(0, 99)));
        assert_eq!(s.events.front(), Some(&event(0, 0)));
    }

    /// The C kept its queue without a lock, though the menu queues from the window's thread
    /// while the game polls from its own.
    #[test]
    fn events_from_other_threads_all_arrive() {
        let s = with_callback(0);
        let got = Mutex::new(Vec::new());
        std::thread::scope(|t| {
            for id in 0..2u32 {
                let s = &s;
                t.spawn(move || {
                    for i in 0..500 {
                        while !s.lock().unwrap().queue_event(event(0, id << 16 | i)) {
                            std::thread::yield_now();
                        }
                    }
                });
            }
            while got.lock().unwrap().len() < 1000 {
                poll(&s, |_, a| got.lock().unwrap().push(a[0]));
                std::thread::yield_now();
            }
        });
        let got = got.into_inner().unwrap();
        for id in 0..2u64 {
            let mine: Vec<u64> = got
                .iter()
                .filter(|v| *v >> 16 == id)
                .map(|v| v & 0xFFFF)
                .collect();
            assert_eq!(mine, (0..500).collect::<Vec<u64>>());
        }
    }

    #[test]
    fn callback_slots_are_checked() {
        for n in [-1, 4, i32::MAX] {
            assert_eq!(cellSysutilRegisterCallback(n, OPD, 0), ERROR_NUM);
            assert_eq!(cellSysutilUnregisterCallback(n), ERROR_NUM);
        }
        assert_eq!(cellSysutilRegisterCallback(3, OPD, 5), CELL_OK);
        assert_eq!(cellSysutilRegisterCallback(3, 0, 5), CELL_OK);
        assert_eq!(state().callbacks[3], None);
    }

    #[test]
    fn the_cache_path_stays_inside_the_parameter() {
        guest::reset();
        guest::write(0x100, b"BCUS98124\0");
        assert_eq!(cellSysCacheMount(0x100), CELL_OK);
        assert_eq!(guest::cstr(0x120, 200), b"/dev_hdd1/cache/BCUS98124");
        guest::write(0x100, &[b'x'; 32]); // an id with no NUL
        assert_eq!(cellSysCacheMount(0x100), CELL_OK);
        assert_eq!(guest::cstr(0x120, 200).len(), 16 + 32);
        assert_eq!(cache_path(&[b'x'; 200]).len(), CACHE_PATH_SIZE - 1);
        assert_eq!(cellSysCacheMount(0), CELL_EINVAL);
    }

    #[test]
    fn the_boot_disc_names_the_title() {
        guest::reset();
        guest::write(0x100, &[0xAA; 12]);
        assert_eq!(write_boot_disc(0x100, b"BCUS98124XX".to_vec()), CELL_OK);
        assert_eq!(guest::read(0x100, 12), b"BCUS98124\0\xAA\xAA");
        assert_eq!(write_boot_disc(0, Vec::new()), CELL_OK);
    }
}
