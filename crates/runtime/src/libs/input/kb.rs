//! cellKb (`cellKb.c`): USB keyboards. Port 0 is connected from `Init`; key events come
//! from [`key_event`], which no host calls yet, so a title sees a keyboard with nothing
//! pressed.

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{CELL_OK, err, guest};
use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

const INVALID: i32 = err(0x8012_1202);
const ALREADY: i32 = err(0x8012_1203);
const UNINIT: i32 = err(0x8012_1204);
const NO_DEVICE: i32 = err(0x8012_1205);

const KEYBOARDS: usize = 2;
const MAX_CODES: usize = 62;
const PACKET: u32 = 1;
const ASCII: u32 = 1;

/// Called at the start of every `cellKbInit` when set: `void hook(void)`. Aphelion's
/// benchmark sets it (`crates/engine/src/benchmark.rs`), stored with release ordering.
#[unsafe(no_mangle)]
pub static g_kb_init_hook: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

#[derive(Clone, Copy)]
struct Port {
    connected: bool,
    packet: bool,
    ascii: bool,
    mkey: u32,
    led: u32,
    down: [bool; 256],
    events: [u16; MAX_CODES],
    n_events: usize,
}

const IDLE: Port = Port {
    connected: false,
    packet: false,
    ascii: false,
    mkey: 0,
    led: 0,
    down: [false; 256],
    events: [0; MAX_CODES],
    n_events: 0,
};

struct State {
    on: bool,
    max: u32,
    ports: [Port; KEYBOARDS],
}

static STATE: Mutex<State> = Mutex::new(State {
    on: false,
    max: 0,
    ports: [IDLE; KEYBOARDS],
});

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A key going down or up on `port` (a USB HID usage code).
pub fn key_event(port: u32, code: u16, pressed: bool) {
    let mut s = state();
    if !s.on {
        return;
    }
    let Some(kb) = s.ports.get_mut(port as usize) else {
        return;
    };
    kb.connected = true;
    if let Some(d) = kb.down.get_mut(usize::from(code)) {
        *d = pressed;
    }
    if (0xE0..=0xE7).contains(&code) {
        // Left Ctrl, Shift, Alt, Win, then the right ones: one modifier bit each.
        let bit = 1 << (code - 0xE0);
        if pressed {
            kb.mkey |= bit;
        } else {
            kb.mkey &= !bit;
        }
    }
    if kb.packet && pressed && kb.n_events < MAX_CODES {
        kb.events[kb.n_events] = code;
        kb.n_events += 1;
    }
}

/// A raw code as ASCII with the shift state, for the codes the C mapped; others as they are.
fn ascii(raw: u16, mkey: u32) -> u16 {
    let shifted = mkey & 0x22 != 0;
    match raw {
        0x04..=0x1D => {
            let c = u16::from(b'a') + raw - 0x04;
            if shifted { c - 32 } else { c }
        }
        0x1E..=0x26 if shifted => u16::from(b"!@#$%^&*("[usize::from(raw - 0x1E)]),
        0x1E..=0x26 => u16::from(b'1') + raw - 0x1E,
        0x27 => u16::from(if shifted { b')' } else { b'0' }),
        0x28 => u16::from(b'\n'),
        0x29 => 0x1B,
        0x2A => 0x08,
        0x2B => u16::from(b'\t'),
        0x2C => u16::from(b' '),
        _ => raw,
    }
}

pub fn cellKbInit(max: u32) -> i32 {
    println!("[cellKb] Init(max_connect={max})");
    let hook = g_kb_init_hook.load(Ordering::Acquire);
    if !hook.is_null() {
        // SAFETY: the hook's contract: a `void (*)(void)` its setter keeps alive.
        let f: extern "C" fn() = unsafe { std::mem::transmute(hook) };
        f();
    }
    let mut s = state();
    if s.on {
        return ALREADY;
    }
    if max == 0 || max as usize > KEYBOARDS {
        return INVALID;
    }
    s.on = true;
    s.max = max;
    s.ports = [IDLE; KEYBOARDS];
    s.ports[0].connected = true;
    s.ports[0].ascii = true;
    CELL_OK
}

pub fn cellKbEnd() -> i32 {
    println!("[cellKb] End()");
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    s.on = false;
    CELL_OK
}

/// `CellKbData`: LEDs, modifiers, then a count and that many 16-bit codes from +0x0C.
pub fn cellKbGetData(port: u32, data: u32) -> i32 {
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    if port >= s.max || data == 0 {
        return INVALID;
    }
    let kb = &mut s.ports[port as usize];
    if !kb.connected {
        guest::zero(data, 12);
        return NO_DEVICE;
    }
    guest::w32(data, kb.led);
    guest::w32(data + 4, kb.mkey);
    let (ascii_on, mkey) = (kb.ascii, kb.mkey);
    let code = |c| if ascii_on { ascii(c, mkey) } else { c };
    let mut n = 0u32;
    let mut put = |c| {
        guest::w16(data + 0x0C + n * 2, code(c));
        n += 1;
    };
    if kb.packet {
        kb.events[..kb.n_events].iter().for_each(|&c| put(c));
        kb.n_events = 0;
    } else {
        (0u16..)
            .zip(kb.down)
            .filter(|&(_, d)| d)
            .take(MAX_CODES)
            .for_each(|(c, _)| put(c));
    }
    guest::w32(data + 8, n);
    CELL_OK
}

/// `CellKbInfo`: most ports, connected count, system flags, then a status byte per port.
pub fn cellKbGetInfo(info: u32) -> i32 {
    let s = state();
    if !s.on {
        return UNINIT;
    }
    if info == 0 {
        return INVALID;
    }
    guest::w32(info, s.max);
    guest::w32(info + 8, 0);
    let mut n = 0;
    for (i, p) in (0..s.max).zip(&s.ports) {
        guest::w8(info + 0x0C + i, u8::from(p.connected));
        n += u32::from(p.connected);
    }
    guest::w32(info + 4, n);
    CELL_OK
}

fn with_port(port: u32, f: impl FnOnce(&mut Port)) -> i32 {
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    s.ports.get_mut(port as usize).map_or(INVALID, |p| {
        f(p);
        CELL_OK
    })
}

/// Input characters (0) or a packet per key press (1).
pub fn cellKbSetReadMode(port: u32, mode: u32) -> i32 {
    println!("[cellKb] SetReadMode(port={port}, rmode={mode})");
    if !state().on {
        return UNINIT;
    }
    if mode > PACKET {
        return INVALID;
    }
    with_port(port, |p| p.packet = mode == PACKET)
}

/// Raw USB codes (0) or ASCII (1).
pub fn cellKbSetCodeType(port: u32, kind: u32) -> i32 {
    println!("[cellKb] SetCodeType(port={port}, codetype={kind})");
    if !state().on {
        return UNINIT;
    }
    if kind > ASCII {
        return INVALID;
    }
    with_port(port, |p| p.ascii = kind == ASCII)
}

pub fn cellKbClearBuf(port: u32) -> i32 {
    with_port(port, |p| {
        p.down = [false; 256];
        p.n_events = 0;
    })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// The keyboard and mouse are process-wide; their tests take turns.
    pub static TURN: Mutex<()> = Mutex::new(());

    #[test]
    fn packets_carry_shifted_ascii() {
        let _t = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        guest::reset();
        let _ = cellKbEnd();
        assert_eq!(cellKbInit(3), INVALID);
        assert_eq!(cellKbInit(1), CELL_OK);
        assert_eq!(cellKbInit(1), ALREADY);
        assert_eq!(cellKbSetReadMode(0, 1), CELL_OK);
        assert_eq!(cellKbSetReadMode(2, 1), INVALID);
        key_event(0, 0xE1, true);
        key_event(0, 0x04, true);
        key_event(0, 0x1F, true);
        assert_eq!(cellKbGetData(1, 0x100), INVALID, "past max_connect");
        assert_eq!(cellKbGetData(0, 0x100), CELL_OK);
        assert_eq!((guest::r32(0x104), guest::r32(0x108)), (2, 3));
        assert_eq!(guest::read(0x10C, 6), [0, 0xE1, 0, b'A', 0, b'@']);
        assert_eq!(cellKbGetData(0, 0x100), CELL_OK);
        assert_eq!(guest::r32(0x108), 0, "packets are taken once");
        assert_eq!(cellKbSetReadMode(0, 0), CELL_OK);
        assert_eq!(cellKbSetCodeType(0, 0), CELL_OK);
        assert_eq!(cellKbGetData(0, 0x100), CELL_OK);
        assert_eq!(guest::r32(0x108), 3, "keys held");
        assert_eq!(guest::read(0x10C, 2), [0, 0x04]);
        assert_eq!(cellKbGetInfo(0x200), CELL_OK);
        assert_eq!(
            guest::read(0x200, 13),
            [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        );
        assert_eq!(cellKbEnd(), CELL_OK);
    }
}
