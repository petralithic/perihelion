//! cellSysmodule: which firmware modules the title has asked for. Every library is built in, so
//! loading one only records it.

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{CELL_OK, err};
use std::sync::atomic::{AtomicU64, Ordering};

const ERROR_UNKNOWN: i32 = err(0x8001_2002);
const ERROR_UNLOADED: i32 = err(0x8001_2003);

/// A bit per module. Ids are 0x0000..=0x00FF and, for the extended ones (`NP_TROPHY` is
/// 0xF035), 0xF000..=0xF0FF.
struct Loaded([AtomicU64; 8]);

impl Loaded {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; 8])
    }

    /// The word and bit of `id`; none for an id outside both ranges.
    fn bit(&self, id: u16) -> Option<(&AtomicU64, u64)> {
        let slot = match id >> 8 {
            0x00 => usize::from(id),
            0xF0 => 0x100 + usize::from(id & 0xFF),
            _ => return None,
        };
        Some((&self.0[slot / 64], 1 << (slot % 64)))
    }

    /// Loading a loaded module succeeds too: some titles treat the firmware's DUPLICATED as
    /// fatal.
    fn load(&self, id: u16) -> i32 {
        self.bit(id).map_or(ERROR_UNKNOWN, |(word, bit)| {
            word.fetch_or(bit, Ordering::Relaxed);
            CELL_OK
        })
    }

    fn unload(&self, id: u16) -> i32 {
        match self.bit(id) {
            None => ERROR_UNKNOWN,
            Some((word, bit)) if word.fetch_and(!bit, Ordering::Relaxed) & bit == 0 => {
                ERROR_UNLOADED
            }
            Some(_) => CELL_OK,
        }
    }
}

static LOADED: Loaded = Loaded::new();

pub const fn cellSysmoduleInitialize() -> i32 {
    CELL_OK
}

pub const fn cellSysmoduleFinalize() -> i32 {
    CELL_OK
}

pub fn cellSysmoduleLoadModule(id: u16) -> i32 {
    let r = LOADED.load(id);
    println!("[cellSysmodule] LoadModule(id=0x{id:04X}) -> 0x{r:X}");
    r
}

pub fn cellSysmoduleUnloadModule(id: u16) -> i32 {
    let r = LOADED.unload(id);
    println!("[cellSysmodule] UnloadModule(id=0x{id:04X}) -> 0x{r:X}");
    r
}

/// PSL1GHT's `sysmodule.h` has this take ids from the firmware's own list; which are on it isn't
/// known here, so it takes what `LoadModule` takes.
pub fn cellSysmoduleLoadModuleEx(id: u16) -> i32 {
    cellSysmoduleLoadModule(id)
}

pub fn cellSysmoduleUnloadModuleEx(id: u16) -> i32 {
    cellSysmoduleUnloadModule(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_module_unloads_once_however_often_it_loaded() {
        let m = Loaded::new();
        assert_eq!(m.unload(0x32), ERROR_UNLOADED);
        assert_eq!((m.load(0x32), m.load(0x32)), (CELL_OK, CELL_OK));
        assert_eq!(m.unload(0x32), CELL_OK);
        assert_eq!(m.unload(0x32), ERROR_UNLOADED);
    }

    #[test]
    fn the_two_ranges_are_apart_and_the_rest_unknown() {
        let m = Loaded::new();
        assert_eq!(m.load(0xF035), CELL_OK);
        assert_eq!(m.unload(0x0035), ERROR_UNLOADED);
        assert_eq!(m.unload(0xF035), CELL_OK);
        for id in [0x00FF, 0xF000, 0xF0FF] {
            assert_eq!(m.load(id), CELL_OK, "{id:#X}");
        }
        for id in [0x0100, 0xEFFF, 0xF100, 0xFFFF] {
            assert_eq!((m.load(id), m.unload(id)), (ERROR_UNKNOWN, ERROR_UNKNOWN));
        }
    }
}
