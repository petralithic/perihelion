//! cellCamera with no camera attached.

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{CELL_OK, err, guest};
use crate::libs::{Lifecycle, rc};

const ALREADY_INIT: i32 = err(0x8014_0801);
const NOT_INIT: i32 = err(0x8014_0803);
const PARAM: i32 = err(0x8014_0804);
const NOT_OPEN: i32 = err(0x8014_0806);
const DEVICE_NOT_FOUND: i32 = err(0x8014_0807);

static ON: Lifecycle = Lifecycle::new();

pub fn cellCameraInit() -> i32 {
    ON.init(ALREADY_INIT)
}

pub fn cellCameraEnd() -> i32 {
    if ON.end() { CELL_OK } else { NOT_INIT }
}

/// `then` once initialised.
fn on(then: i32) -> i32 {
    ON.check(NOT_INIT).err().unwrap_or(then)
}

pub fn cellCameraOpen(_dev: i32, info: u32) -> i32 {
    on(if info == 0 { PARAM } else { DEVICE_NOT_FOUND })
}

pub fn cellCameraOpenEx(dev: i32, info: u32) -> i32 {
    cellCameraOpen(dev, info)
}

pub fn cellCameraClose(_dev: i32) -> i32 {
    on(NOT_OPEN)
}

pub fn cellCameraStart(_dev: i32) -> i32 {
    on(NOT_OPEN)
}

pub fn cellCameraStop(_dev: i32) -> i32 {
    on(NOT_OPEN)
}

pub fn cellCameraReset(_dev: i32) -> i32 {
    on(NOT_OPEN)
}

/// Neither output is touched: there is no frame.
pub fn cellCameraRead(_dev: i32, _frame: u32, _bytes: u32) -> i32 {
    on(NOT_OPEN)
}

pub fn cellCameraReadEx(_dev: i32, info: u32) -> i32 {
    on(if info == 0 { PARAM } else { NOT_OPEN })
}

pub fn cellCameraReadComplete(_dev: i32, _frame: u32, _arg: u32) -> i32 {
    on(NOT_OPEN)
}

/// 0: no. So are the next three.
pub fn cellCameraIsAttached(_dev: i32) -> i32 {
    0
}

pub fn cellCameraIsAvailable(_dev: i32) -> i32 {
    0
}

pub fn cellCameraIsOpen(_dev: i32) -> i32 {
    0
}

pub fn cellCameraIsStarted(_dev: i32) -> i32 {
    0
}

/// Type 0 is unknown. A title may read it without looking at the answer.
pub fn cellCameraGetType(_dev: i32, out: u32) -> i32 {
    rc(ON.check(NOT_INIT).and_then(|()| {
        if out == 0 {
            return Err(PARAM);
        }
        guest::w32(out, 0);
        Err(DEVICE_NOT_FOUND)
    }))
}

pub fn cellCameraGetDeviceGUID(_dev: i32, out: u32) -> i32 {
    on(if out == 0 { PARAM } else { NOT_OPEN })
}

pub fn cellCameraGetBufferSize(_dev: i32, info: u32) -> i32 {
    on(if info == 0 { PARAM } else { DEVICE_NOT_FOUND })
}

pub fn cellCameraGetBufferInfoEx(_dev: i32, info: u32) -> i32 {
    on(if info == 0 { PARAM } else { NOT_OPEN })
}

pub fn cellCameraGetAttribute(_dev: i32, _attribute: i32, _arg1: u32, _arg2: u32) -> i32 {
    on(NOT_OPEN)
}

pub fn cellCameraSetAttribute(_dev: i32, _attribute: i32, _arg1: u32, _arg2: u32) -> i32 {
    on(NOT_OPEN)
}

/// A maker's own controls, by their GUID. So for the next three.
pub fn cellCameraPrepExtensionUnit(_dev: i32, guid: u32) -> i32 {
    on(if guid == 0 { PARAM } else { NOT_OPEN })
}

pub fn cellCameraCtrlExtensionUnit(
    _dev: i32,
    _request: u8,
    _value: u16,
    _length: u16,
    _data: u32,
) -> i32 {
    on(NOT_OPEN)
}

pub fn cellCameraGetExtensionUnit(_dev: i32, _value: u16, _length: u16, _data: u32) -> i32 {
    on(NOT_OPEN)
}

pub fn cellCameraSetExtensionUnit(_dev: i32, _value: u16, _length: u16, _data: u32) -> i32 {
    on(NOT_OPEN)
}

/// The queue would hear of a camera plugged in, which never happens. So for the next three.
pub fn cellCameraSetNotifyEventQueue(_key: u64) -> i32 {
    on(CELL_OK)
}

pub fn cellCameraSetNotifyEventQueue2(_key: u64, _source: u64, _flag: u64) -> i32 {
    on(CELL_OK)
}

pub fn cellCameraRemoveNotifyEventQueue(_key: u64) -> i32 {
    on(CELL_OK)
}

pub fn cellCameraRemoveNotifyEventQueue2(_key: u64) -> i32 {
    on(CELL_OK)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn there_is_no_camera() {
        guest::reset();
        assert_eq!(cellCameraOpen(0, 0x100), NOT_INIT);
        assert_eq!(
            [cellCameraInit(), cellCameraInit()],
            [CELL_OK, ALREADY_INIT]
        );
        assert_eq!(cellCameraIsAttached(0), 0);
        assert_eq!(cellCameraSetNotifyEventQueue(1), CELL_OK);
        assert_eq!(cellCameraOpenEx(0, 0), PARAM);
        assert_eq!(cellCameraOpenEx(0, 0x100), DEVICE_NOT_FOUND);
        assert_eq!(cellCameraStart(0), NOT_OPEN);
        guest::w32(0x100, 7);
        assert_eq!(cellCameraGetType(0, 0x100), DEVICE_NOT_FOUND);
        assert_eq!(guest::r32(0x100), 0);
        assert_eq!([cellCameraEnd(), cellCameraEnd()], [CELL_OK, NOT_INIT]);
    }
}
