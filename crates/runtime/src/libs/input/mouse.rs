//! cellMouse (`cellMouse.c`): USB mice. A port connects on its first event from
//! [`move_event`], [`button_event`] or [`wheel_event`], which no host calls yet, so a title
//! sees no mouse.

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{CELL_OK, err, guest};
use std::sync::{Mutex, MutexGuard, PoisonError};

const INVALID: i32 = err(0x8012_1302);
const ALREADY: i32 = err(0x8012_1303);
const UNINIT: i32 = err(0x8012_1304);
const NO_DEVICE: i32 = err(0x8012_1305);

const MICE: usize = 2;
const LIST: usize = 8;

/// One `CellMouseData`: update flag, buttons, x, y, wheel (and three zero bytes of tilt).
#[derive(Clone, Copy, Default)]
struct Sample {
    update: bool,
    buttons: u8,
    x: i8,
    y: i8,
    wheel: i8,
}

impl Sample {
    fn store(self, ea: u32) {
        guest::write(
            ea,
            &[
                u8::from(self.update),
                self.buttons,
                self.x.to_be_bytes()[0],
                self.y.to_be_bytes()[0],
                self.wheel.to_be_bytes()[0],
                0,
                0,
                0,
            ],
        );
    }
}

#[derive(Clone, Copy)]
struct Port {
    connected: bool,
    buttons: u8,
    dx: i32,
    dy: i32,
    wheel: i32,
    updated: bool,
    /// The samples since the last `GetDataList`, oldest first, at most `LIST` (older ones
    /// drop off).
    list: [Sample; LIST],
    written: usize,
}

const IDLE: Port = Port {
    connected: false,
    buttons: 0,
    dx: 0,
    dy: 0,
    wheel: 0,
    updated: false,
    list: [Sample {
        update: false,
        buttons: 0,
        x: 0,
        y: 0,
        wheel: 0,
    }; LIST],
    written: 0,
};

impl Port {
    /// The motion since the last read, clamped to a byte, and the motion cleared.
    fn take(&mut self) -> Sample {
        let clamp = |v: i32| i8::try_from(v.clamp(-128, 127)).unwrap_or_default();
        let s = Sample {
            update: self.updated,
            buttons: self.buttons,
            x: clamp(self.dx),
            y: clamp(self.dy),
            wheel: clamp(self.wheel),
        };
        (self.dx, self.dy, self.wheel, self.updated) = (0, 0, 0, false);
        s
    }

    const fn clear(&mut self) {
        (self.dx, self.dy, self.wheel, self.updated) = (0, 0, 0, false);
        self.written = 0;
    }
}

struct State {
    on: bool,
    max: u32,
    ports: [Port; MICE],
}

static STATE: Mutex<State> = Mutex::new(State {
    on: false,
    max: 0,
    ports: [IDLE; MICE],
});

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

fn event(port: u32, f: impl FnOnce(&mut Port)) {
    let mut s = state();
    if !s.on {
        return;
    }
    if let Some(p) = s.ports.get_mut(port as usize) {
        p.connected = true;
        p.updated = true;
        f(p);
    }
}

/// Relative motion on `port`.
pub fn move_event(port: u32, dx: i8, dy: i8) {
    event(port, |p| {
        p.dx += i32::from(dx);
        p.dy += i32::from(dy);
    });
}

/// Buttons in `mask` going down or up on `port`.
pub fn button_event(port: u32, mask: u8, pressed: bool) {
    event(port, |p| {
        if pressed {
            p.buttons |= mask;
        } else {
            p.buttons &= !mask;
        }
    });
}

/// Wheel motion on `port`.
pub fn wheel_event(port: u32, wheel: i8) {
    event(port, |p| p.wheel += i32::from(wheel));
}

pub fn cellMouseInit(max: u32) -> i32 {
    println!("[cellMouse] Init(max_connect={max})");
    let mut s = state();
    if s.on {
        return ALREADY;
    }
    if max == 0 || max as usize > MICE {
        return INVALID;
    }
    s.on = true;
    s.max = max;
    s.ports = [IDLE; MICE];
    CELL_OK
}

pub fn cellMouseEnd() -> i32 {
    println!("[cellMouse] End()");
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    s.on = false;
    CELL_OK
}

/// The connected port `port` below `max_connect`, or the error for it.
const fn port(s: &mut State, port: u32, data: u32) -> Result<&mut Port, i32> {
    if !s.on {
        return Err(UNINIT);
    }
    if port >= s.max || data == 0 {
        return Err(INVALID);
    }
    Ok(&mut s.ports[port as usize])
}

pub fn cellMouseGetData(port_no: u32, data: u32) -> i32 {
    let mut s = state();
    match port(&mut s, port_no, data) {
        Err(e) => e,
        Ok(p) if !p.connected => {
            Sample::default().store(data);
            NO_DEVICE
        }
        Ok(p) => {
            p.take().store(data);
            CELL_OK
        }
    }
}

/// `CellMouseDataList`: a count, then that many samples from +4.
pub fn cellMouseGetDataList(port_no: u32, data: u32) -> i32 {
    let mut s = state();
    match port(&mut s, port_no, data) {
        Err(e) => e,
        Ok(p) if !p.connected => {
            guest::w32(data, 0);
            NO_DEVICE
        }
        Ok(p) => {
            if p.updated {
                let sample = p.take();
                p.list[p.written % LIST] = sample;
                p.written += 1;
            }
            let n = p.written.min(LIST);
            let first = p.written - n;
            #[allow(clippy::cast_possible_truncation, reason = "at most eight")]
            guest::w32(data, n as u32);
            for (o, i) in (4..).step_by(8).zip(first..p.written) {
                p.list[i % LIST].store(data + o);
            }
            p.written = 0;
            CELL_OK
        }
    }
}

/// `CellMouseInfo`, 0x287 bytes: most ports, connected count, then per port a vendor id at
/// 0x0C, a product id at 0x10A and a status byte at 0x208.
pub fn cellMouseGetInfo(info: u32) -> i32 {
    let s = state();
    if !s.on {
        return UNINIT;
    }
    if info == 0 {
        return INVALID;
    }
    guest::zero(info, 0x287);
    guest::w32(info, s.max);
    let mut n = 0;
    for (i, _) in (0..s.max).zip(&s.ports).filter(|(_, p)| p.connected) {
        guest::w8(info + 0x208 + i, 1);
        guest::w16(info + 0x0C + i * 2, 0x054C);
        guest::w16(info + 0x10A + i * 2, 0x0001);
        n += 1;
    }
    guest::w32(info + 4, n);
    CELL_OK
}

/// Accepted; mice are always relative.
pub fn cellMouseSetTabletMode(port: u32, mode: u32) -> i32 {
    println!("[cellMouse] SetTabletMode(port={port}, mode={mode})");
    let s = state();
    if !s.on {
        return UNINIT;
    }
    if port as usize >= MICE {
        return INVALID;
    }
    CELL_OK
}

pub fn cellMouseClearBuf(port: u32) -> i32 {
    let mut s = state();
    if !s.on {
        return UNINIT;
    }
    s.ports.get_mut(port as usize).map_or(INVALID, |p| {
        p.clear();
        CELL_OK
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn motion_accumulates_and_lists_keep_the_last_eight() {
        let _t = super::super::kb::tests::TURN
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guest::reset();
        let _ = cellMouseEnd();
        assert_eq!(cellMouseInit(1), CELL_OK);
        assert_eq!(cellMouseGetData(0, 0x100), NO_DEVICE);
        move_event(0, 100, -5);
        move_event(0, 100, -5);
        button_event(0, 1, true);
        assert_eq!(cellMouseGetData(0, 0x100), CELL_OK);
        assert_eq!(guest::read(0x100, 8), [1, 1, 127, 0xF6, 0, 0, 0, 0]);
        for i in 0..10 {
            wheel_event(0, i);
            assert_eq!(cellMouseGetDataList(0, 0x200), CELL_OK);
        }
        assert_eq!(guest::r32(0x200), 1, "one sample per call here");
        assert_eq!(guest::read(0x204, 5), [1, 1, 0, 0, 9]);
        assert_eq!(cellMouseGetInfo(0x400), CELL_OK);
        assert_eq!((guest::r32(0x404), guest::read(0x608, 1)[0]), (1, 1));
        assert_eq!(cellMouseEnd(), CELL_OK);
    }
}
