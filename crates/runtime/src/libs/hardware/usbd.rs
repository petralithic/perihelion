//! cellUsbd, a title's own USB drivers, with no device they could be for: a driver is taken and its
//! `probe` is never called.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::hle::{CELL_OK, err};

const NOT_INITIALIZED: i32 = err(0x8011_0001);
const ALREADY_INITIALIZED: i32 = err(0x8011_0002);
const NO_MEMORY: i32 = err(0x8011_0003);
const INVALID_PARAM: i32 = err(0x8011_0004);
const LDD_ALREADY_REGISTERED: i32 = err(0x8011_0006);
const LDD_NOT_FOUND: i32 = err(0x8011_0009);
const DEVICE_NOT_FOUND: i32 = err(0x8011_000A);
const PIPE_NOT_FOUND: i32 = err(0x8011_000D);

/// The title's drivers, by the address of their operations; `None` until initialised.
static DRIVERS: Mutex<Option<Vec<u32>>> = Mutex::new(None);

fn drivers() -> MutexGuard<'static, Option<Vec<u32>>> {
    DRIVERS.lock().unwrap_or_else(PoisonError::into_inner)
}

pub fn cellUsbdInit() -> i32 {
    let mut d = drivers();
    if d.is_some() {
        return ALREADY_INITIALIZED;
    }
    *d = Some(Vec::new());
    CELL_OK
}

pub fn cellUsbdEnd() -> i32 {
    if drivers().take().is_some() {
        CELL_OK
    } else {
        NOT_INITIALIZED
    }
}

pub fn cellUsbdRegisterLdd(ops: u32) -> i32 {
    match &mut *drivers() {
        None => NOT_INITIALIZED,
        Some(_) if ops == 0 => INVALID_PARAM,
        Some(d) if d.contains(&ops) => LDD_ALREADY_REGISTERED,
        Some(d) => {
            d.push(ops);
            CELL_OK
        }
    }
}

pub fn cellUsbdUnregisterLdd(ops: u32) -> i32 {
    match &mut *drivers() {
        None => NOT_INITIALIZED,
        Some(d) => d.iter().position(|&o| o == ops).map_or(LDD_NOT_FOUND, |i| {
            d.remove(i);
            CELL_OK
        }),
    }
}

/// For one product of one vendor.
pub fn cellUsbdRegisterExtraLdd(ops: u32, _vendor: u16, _product: u16) -> i32 {
    cellUsbdRegisterLdd(ops)
}

pub fn cellUsbdRegisterExtraLdd2(ops: u32, _vendor: u16, _first: u16, _last: u16) -> i32 {
    cellUsbdRegisterLdd(ops)
}

pub fn cellUsbdUnregisterExtraLdd(ops: u32) -> i32 {
    cellUsbdUnregisterLdd(ops)
}

/// `then` once initialised.
fn on(then: i32) -> i32 {
    if drivers().is_some() {
        then
    } else {
        NOT_INITIALIZED
    }
}

pub fn cellUsbdOpenPipe(_device: i32, _endpoint: u32) -> i32 {
    on(DEVICE_NOT_FOUND)
}

pub fn cellUsbdClosePipe(_pipe: i32) -> i32 {
    on(PIPE_NOT_FOUND)
}

/// No transfer starts, so no callback is owed.
pub fn cellUsbdControlTransfer(_pipe: i32) -> i32 {
    on(PIPE_NOT_FOUND)
}

pub fn cellUsbdBulkTransfer(_pipe: i32) -> i32 {
    on(PIPE_NOT_FOUND)
}

pub fn cellUsbdInterruptTransfer(_pipe: i32) -> i32 {
    on(PIPE_NOT_FOUND)
}

pub fn cellUsbdIsochronousTransfer(_pipe: i32) -> i32 {
    on(PIPE_NOT_FOUND)
}

pub fn cellUsbdHSIsochronousTransfer(_pipe: i32) -> i32 {
    on(PIPE_NOT_FOUND)
}

/// A pointer: 0, there is none. So for the next.
pub fn cellUsbdScanStaticDescriptor(_device: i32, _from: u32, _type: u32) -> u32 {
    0
}

pub fn cellUsbdGetPrivateData(_device: i32) -> u32 {
    0
}

pub fn cellUsbdSetPrivateData(_device: i32, _data: u32) -> i32 {
    on(DEVICE_NOT_FOUND)
}

pub fn cellUsbdGetDeviceLocation(_device: i32, _out: u32) -> i32 {
    on(DEVICE_NOT_FOUND)
}

pub fn cellUsbdGetDeviceSpeed(_device: i32, _out: u32) -> i32 {
    on(DEVICE_NOT_FOUND)
}

/// Buffers for transfers: there is nothing to transfer to, and none are had.
pub fn cellUsbdAllocateMemory(_out: u32, _size: u32) -> i32 {
    on(NO_MEMORY)
}

pub fn cellUsbdFreeMemory(_at: u32) -> i32 {
    on(INVALID_PARAM)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_driver_is_taken_once_and_finds_nothing() {
        assert_eq!(cellUsbdRegisterLdd(0x100), NOT_INITIALIZED);
        assert_eq!(
            [cellUsbdInit(), cellUsbdInit()],
            [CELL_OK, ALREADY_INITIALIZED]
        );
        assert_eq!(cellUsbdRegisterLdd(0), INVALID_PARAM);
        assert_eq!(cellUsbdRegisterLdd(0x100), CELL_OK);
        assert_eq!(
            cellUsbdRegisterExtraLdd(0x100, 1, 2),
            LDD_ALREADY_REGISTERED
        );
        assert_eq!(cellUsbdUnregisterLdd(0x200), LDD_NOT_FOUND);
        assert_eq!(cellUsbdUnregisterLdd(0x100), CELL_OK);
        assert_eq!(cellUsbdUnregisterLdd(0x100), LDD_NOT_FOUND);
        assert_eq!(cellUsbdOpenPipe(1, 0x100), DEVICE_NOT_FOUND);
        assert_eq!([cellUsbdEnd(), cellUsbdEnd()], [CELL_OK, NOT_INITIALIZED]);
    }
}
