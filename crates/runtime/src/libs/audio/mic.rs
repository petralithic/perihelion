//! cellMic with no microphone attached: Init and End work, a device is never found.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::sync::atomic::{AtomicBool, Ordering};

use crate::hle::{CELL_OK, err, guest};

const NOT_INITIALIZED: i32 = err(0x8014_0101);
const ALREADY_INITIALIZED: i32 = err(0x8014_0102);
const INVALID_ARGUMENT: i32 = err(0x8014_0103);
const DEVICE_NOT_FOUND: i32 = err(0x8014_0104);

static ON: AtomicBool = AtomicBool::new(false);

pub fn cellMicInit() -> i32 {
    if ON.swap(true, Ordering::AcqRel) {
        ALREADY_INITIALIZED
    } else {
        CELL_OK
    }
}

pub fn cellMicEnd() -> i32 {
    ON.store(false, Ordering::Release);
    CELL_OK
}

pub fn cellMicOpen(_dev: i32, _rate: u32) -> i32 {
    DEVICE_NOT_FOUND
}

pub fn cellMicClose(_dev: i32) -> i32 {
    CELL_OK
}

pub fn cellMicStart(_dev: i32) -> i32 {
    DEVICE_NOT_FOUND
}

pub fn cellMicStop(_dev: i32) -> i32 {
    CELL_OK
}

pub fn cellMicRead(_dev: i32, _data: u32, _max: u32, read: u32) -> i32 {
    if read != 0 {
        guest::w32(read, 0);
    }
    DEVICE_NOT_FOUND
}

pub fn cellMicGetDeviceAttr(_dev: i32, attr: u32) -> i32 {
    if attr == 0 {
        INVALID_ARGUMENT
    } else {
        DEVICE_NOT_FOUND
    }
}

/// 0: not attached.
pub fn cellMicIsAttached(_dev: i32) -> i32 {
    0
}

/// 0: not open.
pub fn cellMicIsOpen(_dev: i32) -> i32 {
    0
}

/// `len` zero bytes to `out`: type 0 is unknown, state 0 no signal, GUID 0 no device.
fn nothing(out: u32, len: u32) -> i32 {
    if out == 0 {
        return INVALID_ARGUMENT;
    }
    guest::zero(out, len);
    CELL_OK
}

pub fn cellMicGetType(_dev: i32, out: u32) -> i32 {
    nothing(out, 4)
}

pub fn cellMicSetNotifyCallback(_callback: u32, _arg: u32) -> i32 {
    if ON.load(Ordering::Acquire) {
        CELL_OK
    } else {
        NOT_INITIALIZED
    }
}

pub fn cellMicGetSignalState(_dev: i32, out: u32) -> i32 {
    nothing(out, 4)
}

pub fn cellMicSetSignalAttr(_dev: i32, _attr: u32, _value: u32) -> i32 {
    CELL_OK
}

pub fn cellMicGetDeviceGUID(_dev: i32, out: u32) -> i32 {
    nothing(out, 8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_microphone() {
        guest::reset();
        assert_eq!(cellMicSetNotifyCallback(1, 0), NOT_INITIALIZED);
        assert_eq!(
            (cellMicInit(), cellMicInit()),
            (CELL_OK, ALREADY_INITIALIZED)
        );
        assert_eq!(cellMicSetNotifyCallback(1, 0), CELL_OK);
        assert_eq!(cellMicOpen(0, 48000), DEVICE_NOT_FOUND);
        guest::write(0x100, &[0xFF; 12]);
        assert_eq!(cellMicRead(0, 0, 0, 0x100), DEVICE_NOT_FOUND);
        assert_eq!(guest::r32(0x100), 0);
        assert_eq!(cellMicGetDeviceGUID(0, 0x104), CELL_OK);
        assert_eq!(guest::read(0x100, 12), [0; 12]);
        assert_eq!(cellMicGetType(0, 0), INVALID_ARGUMENT);
        assert_eq!(cellMicEnd(), CELL_OK);
    }
}
