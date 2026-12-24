//! cellNetCtl: the console's network connection as a title asks about it, and the net-start
//! ("connect to PSN") dialog.
//!
//! Offline by default. Titles gate their whole online start on this state and wait forever on
//! PSN jobs that never finish if they are told there is a connection; a console with no link
//! reports none and the title takes its offline path. `PS3_NET_ONLINE=1` reports a wired
//! connection for online play.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::sync::{Mutex, PoisonError};

use crate::hle::{CELL_OK, err, guest};
use crate::libs::Lifecycle;

const NOT_INITIALIZED: i32 = err(0x8013_0101);
const NOT_TERMINATED: i32 = err(0x8013_0102);
const HANDLER_MAX: i32 = err(0x8013_0103);
const ID_NOT_FOUND: i32 = err(0x8013_0104);
const INVALID_ID: i32 = err(0x8013_0105);
const INVALID_CODE: i32 = err(0x8013_0106);
const INVALID_ADDR: i32 = err(0x8013_0107);
const DIALOG_CANCELED: u32 = 0x8013_0190;

/// `CELL_NET_CTL_STATE_*`.
const DISCONNECTED: u32 = 0;
const IP_OBTAINED: u32 = 3;

/// `CELL_NET_CTL_INFO_*` codes, by the union member each fills.
mod info {
    pub const DEVICE: i32 = 1;
    pub const ETHER_ADDR: i32 = 2;
    pub const MTU: i32 = 3;
    pub const LINK: i32 = 4;
    pub const LINK_TYPE: i32 = 5;
    pub const IP_CONFIG: i32 = 13;
    pub const IP_ADDRESS: i32 = 16;
    pub const NETMASK: i32 = 17;
    pub const DEFAULT_ROUTE: i32 = 18;
    pub const PRIMARY_DNS: i32 = 19;
    pub const SECONDARY_DNS: i32 = 20;
    pub const HTTP_PROXY_CONFIG: i32 = 21;
    pub const UPNP_CONFIG: i32 = 24;
}

/// `sizeof(CellNetCtlInfo)`: the union's largest member, `http_proxy_server[256]`.
const INFO_SIZE: u32 = 256;
/// `sizeof(CellNetCtlNatInfo)`: size, UPnP and STUN status, NAT type, mapped address.
const NAT_INFO_SIZE: u32 = 20;
/// `CELL_NET_CTL_HANDLER_MAX`.
const HANDLERS: usize = 3;

/// `CELL_SYSUTIL_NET_CTL_NETSTART_*`.
mod netstart {
    pub const LOADED: u32 = 0x0801;
    pub const FINISHED: u32 = 0x0802;
    pub const UNLOADED: u32 = 0x0803;
}

static LIFE: Lifecycle = Lifecycle::new();
/// The handlers a title added, by id: (function descriptor, argument). Nothing calls them,
/// since the state never changes while the title runs.
static HANDLER: Mutex<[Option<(u32, u32)>; HANDLERS]> = Mutex::new([None; HANDLERS]);

/// `PS3_NET_ONLINE` is set: report a connection. Read once.
pub fn online() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PS3_NET_ONLINE").is_some())
}

/// The host's own IPv4 address on its default route, or a typical home one without a
/// network. A UDP "connect" sends nothing; it only picks the route.
fn host_ip() -> [u8; 4] {
    std::net::UdpSocket::bind(("0.0.0.0", 0))
        .and_then(|s| {
            s.connect(("8.8.8.8", 53))?;
            s.local_addr()
        })
        .ok()
        .and_then(|a| match a.ip() {
            std::net::IpAddr::V4(v) if !v.is_unspecified() => Some(v.octets()),
            _ => None,
        })
        .unwrap_or([192, 168, 1, 100])
}

/// A PS3-like MAC, 00:04:1F (Sony) and three bytes from the player name, so two players are
/// two consoles; without a name the historical AB:CD:EF.
fn ether_addr(name: &[u8]) -> [u8; 6] {
    let h = if name.is_empty() {
        0x00AB_CDEF
    } else {
        // FNV-1a.
        name.iter().fold(2_166_136_261u32, |h, &b| {
            (h ^ u32::from(b)).wrapping_mul(16_777_619)
        })
    };
    let [_, a, b, c] = h.to_be_bytes();
    [0x00, 0x04, 0x1F, a, b, c]
}

/// The player name chosen with `PS3_NP_ONLINE_ID`, empty without one.
#[cfg(not(test))]
fn player_name() -> Vec<u8> {
    super::np::chosen_id().unwrap_or_default()
}

#[cfg(test)]
fn player_name() -> Vec<u8> {
    tests::NAME.with_borrow(Clone::clone)
}

fn write_text(ea: u32, s: &str) {
    guest::write(ea, s.as_bytes());
}

pub fn cellNetCtlInit() -> i32 {
    if LIFE.init(NOT_TERMINATED) != CELL_OK {
        return NOT_TERMINATED;
    }
    *HANDLER.lock().unwrap_or_else(PoisonError::into_inner) = [None; HANDLERS];
    CELL_OK
}

pub fn cellNetCtlTerm() {
    *HANDLER.lock().unwrap_or_else(PoisonError::into_inner) = [None; HANDLERS];
    LIFE.end();
}

pub fn cellNetCtlGetState(state: u32) -> i32 {
    if !LIFE.on() {
        return NOT_INITIALIZED;
    }
    if state == 0 {
        return INVALID_ADDR;
    }
    if online() {
        guest::w32(state, IP_OBTAINED);
        return CELL_OK;
    }
    // Offline the query fails rather than answering "disconnected": a title's connect job
    // can poll the state until it changes and leave only on an error, which is what a
    // console without a link gives. The state is still written for callers that ignore
    // the result.
    guest::w32(state, DISCONNECTED);
    NOT_INITIALIZED
}

pub fn cellNetCtlGetInfo(code: i32, out: u32) -> i32 {
    if !LIFE.on() {
        return NOT_INITIALIZED;
    }
    if out == 0 {
        return INVALID_ADDR;
    }
    // The whole union is cleared first, as the firmware does, even for a code it rejects.
    guest::zero(out, INFO_SIZE);
    let word = |v: u32| guest::w32(out, v);
    match code {
        info::DEVICE => {
            word(0); // wired
        }
        info::ETHER_ADDR => {
            guest::write(out, &ether_addr(&player_name()));
        }
        info::MTU => {
            word(1500);
        }
        info::LINK => {
            word(u32::from(online()));
        }
        info::LINK_TYPE => {
            word(5); // 1000BASE full duplex
        }
        info::IP_ADDRESS => {
            let [a, b, c, d] = host_ip();
            write_text(out, &format!("{a}.{b}.{c}.{d}"));
        }
        info::NETMASK => {
            write_text(out, "255.255.255.0");
        }
        info::DEFAULT_ROUTE => {
            write_text(out, "192.168.1.1");
        }
        info::PRIMARY_DNS => {
            write_text(out, "8.8.8.8");
        }
        info::SECONDARY_DNS => {
            write_text(out, "8.8.4.4");
        }
        info::IP_CONFIG | info::HTTP_PROXY_CONFIG => {} // DHCP; no proxy
        info::UPNP_CONFIG => {
            word(1);
        }
        _ => return INVALID_CODE,
    }
    CELL_OK
}

pub fn cellNetCtlGetNatInfo(out: u32) -> i32 {
    if !LIFE.on() {
        return NOT_INITIALIZED;
    }
    if out == 0 {
        return INVALID_ADDR;
    }
    // A moderate NAT (type 2), nothing mapped.
    for (i, v) in [NAT_INFO_SIZE, 0, 0, 2, 0].into_iter().enumerate() {
        guest::w32(out + 4 * i as u32, v);
    }
    CELL_OK
}

pub fn cellNetCtlAddHandler(handler: u32, arg: u32, hid: u32) -> i32 {
    if !LIFE.on() {
        return NOT_INITIALIZED;
    }
    if handler == 0 || hid == 0 {
        return INVALID_ADDR;
    }
    let mut h = HANDLER.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(i) = h.iter().position(Option::is_none) else {
        return HANDLER_MAX;
    };
    h[i] = Some((handler, arg));
    guest::w32(hid, i as u32);
    CELL_OK
}

pub fn cellNetCtlDelHandler(hid: i32) -> i32 {
    if !LIFE.on() {
        return NOT_INITIALIZED;
    }
    let Ok(i) = usize::try_from(hid) else {
        return INVALID_ID;
    };
    let mut h = HANDLER.lock().unwrap_or_else(PoisonError::into_inner);
    match h.get_mut(i) {
        None => INVALID_ID,
        Some(s) => s.take().map_or(ID_NOT_FOUND, |_| CELL_OK),
    }
}

/// With nothing to show, the dialog loads and finishes at once (to every sysutil slot; the
/// title filters by status), which clears the common "connecting" gate at boot.
pub fn cellNetCtlNetStartDialogLoadAsync(_param: u32) -> i32 {
    guest::sysutil_broadcast(netstart::LOADED, 0);
    guest::sysutil_broadcast(netstart::FINISHED, 0);
    CELL_OK
}

pub fn cellNetCtlNetStartDialogAbortAsync() -> i32 {
    CELL_OK
}

/// Offline the dialog ends as if the player cancelled it: "connected" while the state says
/// there is no network sends titles on to a PSN check that never answers, and a cancelled
/// connection is a path every title handles. Online it connected.
pub fn cellNetCtlNetStartDialogUnloadAsync(result: u32) -> i32 {
    if result != 0 {
        // `{ u32 size; s32 result; }`, the size the title's.
        guest::w32(result + 4, if online() { 0 } else { DIALOG_CANCELED });
    }
    guest::sysutil_broadcast(netstart::UNLOADED, 0);
    CELL_OK
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::cell::RefCell;

    thread_local! {
        pub static NAME: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }

    const OUT: u32 = 0x1000;

    /// The library state is process-wide; the tests that use it take turns.
    pub static SERIAL: Mutex<()> = Mutex::new(());

    fn fresh() -> std::sync::MutexGuard<'static, ()> {
        let g = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        guest::reset();
        cellNetCtlTerm();
        g
    }

    #[test]
    fn needs_init_and_refuses_a_second() {
        let _g = fresh();
        assert_eq!(cellNetCtlGetState(OUT), NOT_INITIALIZED);
        assert_eq!(cellNetCtlInit(), CELL_OK);
        assert_eq!(cellNetCtlInit(), NOT_TERMINATED);
        cellNetCtlTerm();
        assert_eq!(cellNetCtlGetInfo(info::MTU, OUT), NOT_INITIALIZED);
    }

    #[test]
    fn offline_state_fails_but_writes_disconnected() {
        let _g = fresh();
        cellNetCtlInit();
        guest::w32(OUT, 0xFFFF_FFFF);
        assert_eq!(cellNetCtlGetState(OUT), NOT_INITIALIZED);
        assert_eq!(guest::r32(OUT), DISCONNECTED);
        assert_eq!(cellNetCtlGetState(0), INVALID_ADDR);
    }

    #[test]
    fn info_fills_the_union_big_endian() {
        let _g = fresh();
        cellNetCtlInit();
        guest::write(OUT, &[0xEE; 256]);
        assert_eq!(cellNetCtlGetInfo(info::MTU, OUT), CELL_OK);
        assert_eq!(guest::r32(OUT), 1500);
        assert_eq!(guest::read(OUT + 4, 252), vec![0; 252]);
        assert_eq!(cellNetCtlGetInfo(info::LINK_TYPE, OUT), CELL_OK);
        assert_eq!(guest::r32(OUT), 5);
        assert_eq!(cellNetCtlGetInfo(info::LINK, OUT), CELL_OK);
        assert_eq!(guest::r32(OUT), 0);
        assert_eq!(cellNetCtlGetInfo(info::NETMASK, OUT), CELL_OK);
        assert_eq!(guest::cstr(OUT, 16), b"255.255.255.0");
        assert_eq!(cellNetCtlGetInfo(info::UPNP_CONFIG, OUT), CELL_OK);
        assert_eq!(guest::r32(OUT), 1);
        assert_eq!(cellNetCtlGetInfo(info::IP_ADDRESS, OUT), CELL_OK);
        let ip = String::from_utf8(guest::cstr(OUT, 16)).unwrap();
        assert!(ip.parse::<std::net::Ipv4Addr>().is_ok(), "{ip}");
        assert_eq!(cellNetCtlGetInfo(99, OUT), INVALID_CODE);
        assert_eq!(cellNetCtlGetInfo(info::MTU, 0), INVALID_ADDR);
    }

    #[test]
    fn the_mac_follows_the_player_name() {
        let _g = fresh();
        cellNetCtlInit();
        assert_eq!(cellNetCtlGetInfo(info::ETHER_ADDR, OUT), CELL_OK);
        assert_eq!(guest::read(OUT, 8), [0, 4, 0x1F, 0xAB, 0xCD, 0xEF, 0, 0]);
        NAME.with_borrow_mut(|n| *n = b"a".to_vec());
        assert_eq!(cellNetCtlGetInfo(info::ETHER_ADDR, OUT), CELL_OK);
        // FNV-1a of "a" is 0xE40C292C.
        assert_eq!(guest::read(OUT, 6), [0, 4, 0x1F, 0x0C, 0x29, 0x2C]);
        NAME.with_borrow_mut(Vec::clear);
    }

    #[test]
    fn nat_is_moderate() {
        let _g = fresh();
        cellNetCtlInit();
        assert_eq!(cellNetCtlGetNatInfo(OUT), CELL_OK);
        let w: Vec<u32> = (0..5).map(|i| guest::r32(OUT + 4 * i)).collect();
        assert_eq!(w, [20, 0, 0, 2, 0]);
    }

    #[test]
    fn handlers_take_free_ids_up_to_three() {
        let _g = fresh();
        cellNetCtlInit();
        for i in 0..3 {
            assert_eq!(cellNetCtlAddHandler(0x100, 7, OUT), CELL_OK);
            assert_eq!(guest::r32(OUT), i);
        }
        assert_eq!(cellNetCtlAddHandler(0x100, 7, OUT), HANDLER_MAX);
        assert_eq!(cellNetCtlDelHandler(1), CELL_OK);
        assert_eq!(cellNetCtlDelHandler(1), ID_NOT_FOUND);
        assert_eq!(cellNetCtlDelHandler(3), INVALID_ID);
        assert_eq!(cellNetCtlDelHandler(-1), INVALID_ID);
        assert_eq!(cellNetCtlAddHandler(0x100, 7, OUT), CELL_OK);
        assert_eq!(guest::r32(OUT), 1);
        assert_eq!(cellNetCtlAddHandler(0, 7, OUT), INVALID_ADDR);
    }

    #[test]
    fn the_dialog_loads_finishes_and_ends_cancelled_offline() {
        let _g = fresh();
        assert_eq!(cellNetCtlNetStartDialogLoadAsync(0), CELL_OK);
        guest::w32(OUT, 8);
        assert_eq!(cellNetCtlNetStartDialogUnloadAsync(OUT), CELL_OK);
        assert_eq!((guest::r32(OUT), guest::r32(OUT + 4)), (8, DIALOG_CANCELED));
        let ev = guest::EVENTS.with_borrow(Clone::clone);
        let want: Vec<(i32, u32, u32)> = [netstart::LOADED, netstart::FINISHED, netstart::UNLOADED]
            .into_iter()
            .flat_map(|s| (0..4).map(move |slot| (slot, s, 0)))
            .collect();
        assert_eq!(ev, want);
    }
}
