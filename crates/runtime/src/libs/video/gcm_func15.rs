//! `_cellGcmFunc15` of cellGcmSys: logged, not implemented.
//!
//! The firmware's number for it matches this name and nothing public says what it does. Tools
//! of Destruction and Quest for Booty import it through one small library function that passes
//! the pointer they also give `_cellGcmInitBody` for the context, and nothing in either program
//! branches to that function directly. So a call is unexpected, and the log says it happened.

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::CELL_OK;
use crate::lv2::cell::first;
use std::sync::atomic::AtomicU32;

/// Does nothing but say so, and answers `CELL_OK`, as an import with no handler would.
pub fn _cellGcmFunc15(context: u32) -> i32 {
    static CALLS: AtomicU32 = AtomicU32::new(0);
    if first(&CALLS, 8) {
        eprintln!(
            "[cellGcmSys] _cellGcmFunc15(0x{context:08X}): not implemented, its effect is unknown"
        );
    }
    CELL_OK
}
