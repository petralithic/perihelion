//! sys_net (libnet) with no network behind it: the library starts and stops, and every name
//! lookup fails, which a title takes as being offline.
//!
//! These are the calls A Crack in Time imports; it opens no socket itself (cellHttp does its
//! own networking on the host).

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::CELL_OK;

/// A null `hostent` or string.
const NONE: u32 = 0;

pub fn sys_net_initialize_network_ex(_param: u32) -> i32 {
    CELL_OK
}

pub fn sys_net_finalize_network() -> i32 {
    CELL_OK
}

pub fn sys_net_free_thread_context(_thread: u64, _flags: i32) -> i32 {
    CELL_OK
}

pub fn gethostbyname(_name: u32) -> u32 {
    NONE
}

/// Titles format the addresses of a lookup, and none succeeds.
pub fn inet_ntoa(_address: u32) -> u32 {
    NONE
}

/// The packet dump calls: nothing is captured.
pub fn sys_net_open_dump(_len: i32, _flags: i32) -> i32 {
    CELL_OK
}

/// 0 bytes.
pub fn sys_net_read_dump(_id: i32, _buf: u32, _len: i32, _flags: u32) -> i32 {
    0
}

pub fn sys_net_close_dump(_id: i32, _flags: u32) -> i32 {
    CELL_OK
}

#[cfg(test)]
mod tests {
    /// The NIDs in the game's import table (update 1.20 and the 1.00 disc), so a misspelt name
    /// can't drop out of the registry unnoticed.
    #[test]
    fn the_names_are_the_ones_the_game_imports() {
        for (name, nid) in [
            (&b"sys_net_initialize_network_ex"[..], 0x139A_9E9B),
            (b"sys_net_finalize_network", 0xB68D_5625),
            (b"sys_net_free_thread_context", 0xFDB8_F926),
            (b"gethostbyname", 0x71F4_C717),
            (b"inet_ntoa", 0x858A_930B),
            (b"sys_net_open_dump", 0xAB44_7704),
            (b"sys_net_read_dump", 0x89C9_917C),
            (b"sys_net_close_dump", 0x4432_8AA2),
        ] {
            assert_eq!(crate::hle::nid(name), nid);
        }
    }
}
