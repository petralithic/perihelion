//! cellRudp, reliable UDP between consoles: contexts exist, and none ever connects.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::sync::{Mutex, PoisonError};

use crate::hle::{CELL_OK, err, guest};
use crate::libs::Lifecycle;

pub mod setup;

const NOT_INITIALIZED: i32 = err(0x8077_0001);
const ALREADY_INITIALIZED: i32 = err(0x8077_0002);
const INVALID_ARGUMENT: i32 = err(0x8077_0003);
const OUT_OF_MEMORY: i32 = err(0x8077_0004);
const NOT_CONNECTED: i32 = err(0x8077_0005);
const CTX_NOT_FOUND: i32 = err(0x8077_0006);

const CONTEXTS: usize = 8;
/// `CELL_RUDP_STATE_IDLE`: every context's state, since none connects.
const IDLE: u32 = 0;

static LIFE: Lifecycle = Lifecycle::new();
static USED: Mutex<[bool; CONTEXTS]> = Mutex::new([false; CONTEXTS]);

fn used() -> std::sync::MutexGuard<'static, [bool; CONTEXTS]> {
    USED.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `CELL_OK` if context `id` exists, else `CTX_NOT_FOUND`.
fn ctx(id: u32) -> i32 {
    if used().get(id as usize).copied().unwrap_or(false) {
        CELL_OK
    } else {
        CTX_NOT_FOUND
    }
}

/// `CELL_OK` writes `v` to `out` (if any) when context `id` exists; its error otherwise.
fn ctx_then(id: u32, out: u32, v: u32, ok: i32) -> i32 {
    match ctx(id) {
        CELL_OK => {
            if out != 0 {
                guest::w32(out, v);
            }
            ok
        }
        e => e,
    }
}

pub fn cellRudpInit(_max_contexts: u32) -> i32 {
    if LIFE.init(ALREADY_INITIALIZED) != CELL_OK {
        return ALREADY_INITIALIZED;
    }
    *used() = [false; CONTEXTS];
    CELL_OK
}

pub fn cellRudpEnd() -> i32 {
    LIFE.end();
    CELL_OK
}

pub fn cellRudpCreateContext(_option: u32, _handler: u32, _arg: u32, id: u32) -> i32 {
    if !LIFE.on() {
        return NOT_INITIALIZED;
    }
    if id == 0 {
        return INVALID_ARGUMENT;
    }
    let mut u = used();
    let Some(i) = u.iter().position(|&b| !b) else {
        return OUT_OF_MEMORY;
    };
    u[i] = true;
    guest::w32(id, i as u32);
    CELL_OK
}

pub fn cellRudpDestroyContext(id: u32) -> i32 {
    match used().get_mut(id as usize) {
        Some(u @ true) => {
            *u = false;
            CELL_OK
        }
        _ => CTX_NOT_FOUND,
    }
}

pub fn cellRudpBind(id: u32, _port: u16) -> i32 {
    ctx(id)
}

pub fn cellRudpConnect(id: u32, _addr: u32, _port: u16) -> i32 {
    match ctx(id) {
        CELL_OK => NOT_CONNECTED,
        e => e,
    }
}

pub fn cellRudpClose(id: u32) -> i32 {
    ctx(id)
}

pub fn cellRudpSend(id: u32, _data: u32, _size: u32) -> i32 {
    match ctx(id) {
        CELL_OK => NOT_CONNECTED,
        e => e,
    }
}

pub fn cellRudpRecv(id: u32, _data: u32, _size: u32, received: u32) -> i32 {
    ctx_then(id, received, 0, NOT_CONNECTED)
}

pub fn cellRudpGetState(id: u32, state: u32) -> i32 {
    match ctx(id) {
        CELL_OK if state == 0 => INVALID_ARGUMENT,
        CELL_OK => {
            guest::w32(state, IDLE);
            CELL_OK
        }
        e => e,
    }
}

pub fn cellRudpFlush(id: u32) -> i32 {
    ctx(id)
}

pub fn cellRudpPoll(id: u32, _events: i32, revents: u32, _timeout_ms: u32) -> i32 {
    ctx_then(id, revents, 0, CELL_OK)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contexts_exist_and_never_connect() {
        guest::reset();
        LIFE.end();
        assert_eq!(cellRudpCreateContext(0, 0, 0, 0x10), NOT_INITIALIZED);
        assert_eq!(cellRudpInit(8), CELL_OK);
        assert_eq!(cellRudpInit(8), ALREADY_INITIALIZED);
        assert_eq!(cellRudpCreateContext(0, 0, 0, 0x10), CELL_OK);
        let id = guest::r32(0x10);
        assert_eq!(cellRudpConnect(id, 0, 0), NOT_CONNECTED);
        assert_eq!(cellRudpSend(id, 0, 0), NOT_CONNECTED);
        guest::w32(0x14, 9);
        assert_eq!(cellRudpRecv(id, 0, 0, 0x14), NOT_CONNECTED);
        assert_eq!(guest::r32(0x14), 0);
        guest::w32(0x14, 9);
        assert_eq!(cellRudpGetState(id, 0x14), CELL_OK);
        assert_eq!(guest::r32(0x14), IDLE);
        assert_eq!(cellRudpGetState(id, 0), INVALID_ARGUMENT);
        assert_eq!(cellRudpPoll(id, 1, 0x14, 0), CELL_OK);
        assert_eq!(setup::cellRudpSetEventHandler(0x100, 0), CELL_OK);
        assert_eq!(setup::cellRudpEnableInternalIOThread(0x4000, 1001), CELL_OK);
        assert_eq!(setup::cellRudpSetOption(id, 1, 0x14, 4), CELL_OK);
        assert_eq!(setup::cellRudpInitiate(id), NOT_CONNECTED);
        assert_eq!(setup::cellRudpWrite(id), NOT_CONNECTED);
        assert_eq!(setup::cellRudpTerminate(id), CELL_OK);
        assert_eq!(cellRudpDestroyContext(id), CELL_OK);
        assert_eq!(setup::cellRudpInitiate(id), CTX_NOT_FOUND);
        assert_eq!(cellRudpBind(id, 0), CTX_NOT_FOUND);
        assert_eq!(cellRudpDestroyContext(id), CTX_NOT_FOUND);
        assert_eq!(cellRudpEnd(), CELL_OK);
        assert_eq!(setup::cellRudpSetEventHandler(0x100, 0), NOT_INITIALIZED);
    }
}
