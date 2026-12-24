//! cellFreeType (`cellFreeType.c`): the library handle and the version the firmware's `FreeType`
//! reports (2.4.12, as in firmware 4.x).

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{CELL_OK, err, guest};
use crate::libs::Lifecycle;

const NOT_INIT: i32 = err(0x8054_0101);
const ALREADY: i32 = err(0x8054_0102);
const INVALID: i32 = err(0x8054_0103);

/// The one library handle.
const LIBRARY: u32 = 1;

static LIFE: Lifecycle = Lifecycle::new();

pub fn cellFreeTypeInit(_config: u32, lib: u32) -> i32 {
    println!("[cellFreeType] Init()");
    let rc = LIFE.init(ALREADY);
    if rc == CELL_OK && lib != 0 {
        guest::w32(lib, LIBRARY);
    }
    rc
}

pub fn cellFreeTypeEnd(_lib: u32) -> i32 {
    println!("[cellFreeType] End()");
    LIFE.end();
    CELL_OK
}

pub fn cellFreeTypeGetVersion(version: u32) -> i32 {
    if version == 0 {
        return INVALID;
    }
    for (o, v) in [(0, 2), (4, 4), (8, 12)] {
        guest::w32(version + o, v);
    }
    CELL_OK
}

pub fn cellFreeTypeGetLibrary(lib: u32) -> i32 {
    if lib == 0 {
        return INVALID;
    }
    if !LIFE.on() {
        return NOT_INIT;
    }
    guest::w32(lib, LIBRARY);
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_hands_out_the_library() {
        crate::hle::guest::reset();
        let _ = cellFreeTypeEnd(0);
        assert_eq!(cellFreeTypeGetLibrary(0x10), NOT_INIT);
        assert_eq!(cellFreeTypeInit(0, 0x10), CELL_OK);
        assert_eq!(cellFreeTypeInit(0, 0x10), ALREADY);
        assert_eq!(cellFreeTypeGetLibrary(0x14), CELL_OK);
        assert_eq!((guest::r32(0x10), guest::r32(0x14)), (1, 1));
        assert_eq!(cellFreeTypeGetVersion(0x20), CELL_OK);
        assert_eq!(guest::read(0x20, 12), [0, 0, 0, 2, 0, 0, 0, 4, 0, 0, 0, 12]);
        assert_eq!(cellFreeTypeEnd(0), CELL_OK);
    }
}
