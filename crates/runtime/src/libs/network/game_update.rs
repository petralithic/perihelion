//! cellGameUpdate, which the firmware exports from the cellNetCtl module: the check for a
//! newer version of the title on the network.
//!
//! ps3recomp never implemented it, so a title's imports answered `CELL_OK` without state. A
//! recompiled title runs offline with its update already installed, so the check always
//! finds nothing: the start calls report "no update" to the title's callback straight away,
//! with no dialog, and finishing reports that the check is over.

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{CELL_OK, err, guest};
use crate::libs::Lifecycle;

const NOT_INITIALIZED: i32 = err(0x8002_CC01);
const ALREADY_INITIALIZED: i32 = err(0x8002_CC02);
const INVALID_ADDR: i32 = err(0x8002_CC03);

/// `CELL_GAMEUPDATE_RESULT_STATUS_NO_UPDATE`.
const NO_UPDATE: i32 = 0;
/// `CELL_GAMEUPDATE_RESULT_STATUS_FINISHED`.
const FINISHED: i32 = 5;

static LIFE: Lifecycle = Lifecycle::new();

/// Calls the title's `void cb(s32 result, s32 error, void* userdata)`.
fn report(cb: u32, result: i32, userdata: u32) {
    guest::call(
        cb,
        &[i64::from(result).cast_unsigned(), 0, u64::from(userdata)],
    );
}

fn start(cb: u32, userdata: u32) -> i32 {
    if !LIFE.on() {
        return NOT_INITIALIZED;
    }
    if cb == 0 {
        return INVALID_ADDR;
    }
    report(cb, NO_UPDATE, userdata);
    CELL_OK
}

pub fn cellGameUpdateInit() -> i32 {
    LIFE.init(ALREADY_INITIALIZED)
}

pub fn cellGameUpdateTerm() -> i32 {
    if LIFE.end() { CELL_OK } else { NOT_INITIALIZED }
}

/// Checks with the firmware's dialog; there is never an update.
pub fn cellGameUpdateCheckStartAsync(param: u32, cb: u32, userdata: u32) -> i32 {
    if param == 0 {
        return INVALID_ADDR;
    }
    start(cb, userdata)
}

/// Checks without a dialog; there is never an update.
pub fn cellGameUpdateCheckStartWithoutDialogAsync(cb: u32, userdata: u32) -> i32 {
    start(cb, userdata)
}

/// Ends a check, which is always already over.
pub fn cellGameUpdateCheckFinishAsync(cb: u32, userdata: u32) -> i32 {
    if !LIFE.on() {
        return NOT_INITIALIZED;
    }
    if cb == 0 {
        return INVALID_ADDR;
    }
    report(cb, FINISHED, userdata);
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::guest::{CALLS, reset};

    #[test]
    fn checks_find_no_update() {
        reset();
        let _ = cellGameUpdateTerm();
        assert_eq!(
            cellGameUpdateCheckStartWithoutDialogAsync(0x100, 7),
            NOT_INITIALIZED
        );
        assert_eq!(cellGameUpdateInit(), CELL_OK);
        assert_eq!(cellGameUpdateInit(), ALREADY_INITIALIZED);
        assert_eq!(cellGameUpdateCheckStartAsync(0, 0x100, 7), INVALID_ADDR);
        assert_eq!(cellGameUpdateCheckStartAsync(0x200, 0x100, 7), CELL_OK);
        assert_eq!(cellGameUpdateCheckFinishAsync(0x100, 7), CELL_OK);
        assert_eq!(
            cellGameUpdateCheckStartWithoutDialogAsync(0, 7),
            INVALID_ADDR
        );
        CALLS.with_borrow(|c| {
            assert_eq!(c.len(), 2);
            assert_eq!((c[0].0, c[0].1[0], c[0].1[2]), (0x100, 0, 7));
            assert_eq!(c[1].1[0], 5);
        });
        assert_eq!(cellGameUpdateTerm(), CELL_OK);
        assert_eq!(cellGameUpdateTerm(), NOT_INITIALIZED);
    }
}
