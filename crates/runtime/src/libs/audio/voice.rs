//! cellVoice: ports can be created, connected and started, and no voice is captured or played.
//!
//! ResetPort, UpdatePort and GetSignalState answer TOPOLOGY for an unknown port (SDK libvoice
//! reference, pp. 33, 41, 53); the older calls keep PORT_NOT_FOUND.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::hle::{CELL_OK, err, guest};
use crate::libs::rc;

const NOT_INITIALIZED: i32 = err(0x8031_0801);
const ALREADY_INITIALIZED: i32 = err(0x8031_0802);
const INVALID_ARGUMENT: i32 = err(0x8031_0803);
const PORT_NOT_FOUND: i32 = err(0x8031_0804);
/// Both CreatePort's "no port left" and UpdatePort's null parameter.
const ARGUMENT_INVALID: i32 = err(0x8031_0805);
const TOPOLOGY: i32 = err(0x8031_0807);
const DEVICE_NOT_PRESENT: i32 = err(0x8031_0812);

const PORTS: usize = 16;
const PARAM: usize = 36;
/// The port types that carry a bitrate at +12.
const IN_VOICE: u32 = 2;
const OUT_VOICE: u32 = 4;

/// `CellVoicePortParam` as the title wrote it, big-endian.
type Param = [u8; PARAM];

struct State {
    on: bool,
    ports: [Option<Param>; PORTS],
}

static STATE: Mutex<State> = Mutex::new(State {
    on: false,
    ports: [None; PORTS],
});

fn lock() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

impl State {
    fn ready(&mut self) -> Result<&mut Self, i32> {
        if self.on {
            Ok(self)
        } else {
            Err(NOT_INITIALIZED)
        }
    }

    /// The port's parameters, or `missing`.
    fn port(&mut self, id: u32, missing: i32) -> Result<&mut Param, i32> {
        self.ready()?
            .ports
            .get_mut(id as usize)
            .and_then(Option::as_mut)
            .ok_or(missing)
    }
}

fn on() -> i32 {
    rc(lock().ready().map(drop))
}

fn known(id: u32) -> i32 {
    rc(lock().port(id, PORT_NOT_FOUND).map(drop))
}

pub fn cellVoiceInit(_param: u32) -> i32 {
    let mut s = lock();
    if s.on {
        return ALREADY_INITIALIZED;
    }
    *s = State {
        on: true,
        ports: [None; PORTS],
    };
    CELL_OK
}

pub fn cellVoiceEnd() -> i32 {
    lock().on = false;
    CELL_OK
}

pub fn cellVoiceCreatePort(param: u32, id: u32) -> i32 {
    let mut s = lock();
    if let Err(e) = s.ready() {
        return e;
    }
    if param == 0 || id == 0 {
        return INVALID_ARGUMENT;
    }
    let Some(i) = s.ports.iter().position(Option::is_none) else {
        return ARGUMENT_INVALID;
    };
    let mut p = [0; PARAM];
    p.copy_from_slice(&guest::read(param, PARAM as u32));
    s.ports[i] = Some(p);
    guest::w32(id, i as u32);
    CELL_OK
}

pub fn cellVoiceDeletePort(id: u32) -> i32 {
    let mut s = lock();
    if let Err(e) = s.port(id, PORT_NOT_FOUND) {
        return e;
    }
    s.ports[id as usize] = None;
    CELL_OK
}

pub fn cellVoiceConnectIPortToOPort(_input: u32, _output: u32) -> i32 {
    on()
}

pub fn cellVoiceDisconnectIPortFromOPort(_input: u32, _output: u32) -> i32 {
    on()
}

pub fn cellVoiceStart() -> i32 {
    on()
}

pub fn cellVoiceStop() -> i32 {
    on()
}

pub fn cellVoiceSetNotifyEventType(_event: u32, _enable: u32) -> i32 {
    on()
}

pub fn cellVoiceSetMuteFlag(id: u32, _mute: u32) -> i32 {
    known(id)
}

pub fn cellVoiceSetVolume(id: u32, _volume: f32) -> i32 {
    known(id)
}

pub fn cellVoiceGetPortInfo(id: u32, param: u32) -> i32 {
    rc(lock().port(id, PORT_NOT_FOUND).and_then(|p| {
        if param == 0 {
            return Err(INVALID_ARGUMENT);
        }
        guest::write(param, p);
        Ok(())
    }))
}

/// No data moves: the byte count is 0.
fn no_data(id: u32, size: u32) -> i32 {
    rc(lock().port(id, PORT_NOT_FOUND).map(|_| {
        if size != 0 {
            guest::w32(size, 0);
        }
    }))
}

pub fn cellVoiceWriteToIPort(id: u32, _data: u32, size: u32) -> i32 {
    no_data(id, size)
}

pub fn cellVoiceReadFromOPort(id: u32, _data: u32, size: u32) -> i32 {
    no_data(id, size)
}

pub fn cellVoiceSetCallback(_callback: u32, _arg: u32) -> i32 {
    on()
}

/// No voice buffers to flush.
pub fn cellVoiceResetPort(id: u32) -> i32 {
    rc(lock().port(id, TOPOLOGY).map(drop))
}

/// Replaces the threshold, mute and volume (bytes 4 to 11) and a voice port's bitrate (12 to
/// 15); the port type, device and PCM fields stay.
pub fn cellVoiceUpdatePort(id: u32, param: u32) -> i32 {
    let mut s = lock();
    if let Err(e) = s.ready() {
        return e;
    }
    if param == 0 {
        return ARGUMENT_INVALID;
    }
    rc(s.port(id, TOPOLOGY).map(|p| {
        let kind = u32::from_be_bytes([p[0], p[1], p[2], p[3]]);
        let end = if matches!(kind, IN_VOICE | OUT_VOICE) {
            16
        } else {
            12
        };
        p[4..end].copy_from_slice(&guest::read(param + 4, end as u32 - 4));
    }))
}

/// There is no microphone to measure; the value is left alone.
pub fn cellVoiceGetSignalState(id: u32, _attr: u32, _value: u32) -> i32 {
    rc(lock().port(id, TOPOLOGY).and(Err(DEVICE_NOT_PRESENT)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test, since the library has one state. The port-control part is the C library's
    /// `test_voice_port_control.c`.
    #[test]
    fn ports() {
        guest::reset();
        let _ = cellVoiceEnd();
        assert_eq!(cellVoiceResetPort(0), NOT_INITIALIZED);
        assert_eq!(cellVoiceUpdatePort(0, 0), NOT_INITIALIZED);
        assert_eq!(
            (cellVoiceInit(0), cellVoiceInit(0)),
            (CELL_OK, ALREADY_INITIALIZED)
        );
        assert_eq!(cellVoiceCreatePort(0, 0x200), INVALID_ARGUMENT);
        // Port 0 carries PCM (type 1), port 1 voice.
        for (i, kind) in [1, IN_VOICE].into_iter().enumerate() {
            guest::write(0x100, &[0x11; PARAM]);
            guest::w32(0x100, kind);
            assert_eq!(cellVoiceCreatePort(0x100, 0x200), CELL_OK);
            assert_eq!(guest::r32(0x200), i as u32);
        }
        guest::write(0x100, &[0x22; PARAM]);
        for (id, kind, updated) in [(0, 1, 12), (1, IN_VOICE, 16)] {
            assert_eq!(cellVoiceUpdatePort(id, 0x100), CELL_OK);
            assert_eq!(cellVoiceGetPortInfo(id, 0x300), CELL_OK);
            let got = guest::read(0x300, PARAM as u32);
            assert_eq!(guest::r32(0x300), kind, "the type stays");
            assert!(got[4..updated].iter().all(|&b| b == 0x22));
            assert!(got[updated..].iter().all(|&b| b == 0x11), "the rest stays");
        }
        assert_eq!(cellVoiceUpdatePort(0, 0), ARGUMENT_INVALID);
        assert_eq!(cellVoiceUpdatePort(5, 0x100), TOPOLOGY);
        assert_eq!(cellVoiceGetSignalState(0, 0, 0x400), DEVICE_NOT_PRESENT);
        assert_eq!(cellVoiceGetSignalState(16, 0, 0x400), TOPOLOGY);
        assert_eq!(cellVoiceSetVolume(16, 1.0), PORT_NOT_FOUND);
        guest::w32(0x400, 99);
        assert_eq!(cellVoiceReadFromOPort(0, 0, 0x400), CELL_OK);
        assert_eq!(guest::r32(0x400), 0);
        for _ in 2..PORTS {
            assert_eq!(cellVoiceCreatePort(0x100, 0x200), CELL_OK);
        }
        assert_eq!(
            cellVoiceCreatePort(0x100, 0x200),
            ARGUMENT_INVALID,
            "no port left"
        );
        assert_eq!(
            (cellVoiceDeletePort(3), cellVoiceDeletePort(3)),
            (CELL_OK, PORT_NOT_FOUND)
        );
        assert_eq!(cellVoiceEnd(), CELL_OK);
    }
}
