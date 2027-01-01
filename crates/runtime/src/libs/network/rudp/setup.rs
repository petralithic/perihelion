//! The rest of cellRudp: contexts still never connect. Handlers and options are accepted, for
//! a title sets them before it looks for anybody, and nothing ever comes of them.

use super::{CELL_OK, INVALID_ARGUMENT, LIFE, NOT_CONNECTED, NOT_INITIALIZED, ctx};
use crate::lv2::cell::first;
use std::sync::atomic::AtomicU32;

/// NOT_CONNECTED for a context that is there.
fn unconnected(id: u32, name: &str, calls: &AtomicU32) -> i32 {
    if first(calls, 1) {
        println!("[cellRudp] {name}: not connected");
    }
    match ctx(id) {
        CELL_OK => NOT_CONNECTED,
        e => e,
    }
}

macro_rules! unconnected {
    ($($name:ident),*) => {$(
        pub fn $name(id: u32) -> i32 {
            static CALLS: AtomicU32 = AtomicU32::new(0);
            unconnected(id, stringify!($name), &CALLS)
        }
    )*};
}

unconnected!(
    cellRudpInitiate,
    cellRudpRead,
    cellRudpWrite,
    cellRudpGetContextStatus,
    cellRudpGetRemoteInfo,
    cellRudpGetSizeReadable,
    cellRudpGetSizeWritable
);

fn started() -> i32 {
    LIFE.check(NOT_INITIALIZED).err().unwrap_or(CELL_OK)
}

/// The handler would be called for packets to send and for errors: there are none.
pub fn cellRudpSetEventHandler(_handler: u32, _arg: u32) -> i32 {
    started()
}

/// The thread would move packets.
pub fn cellRudpEnableInternalIOThread(_stack: u32, _priority: u64) -> i32 {
    started()
}

pub fn cellRudpSetOption(id: u32, _option: i32, value: u32, _size: u32) -> i32 {
    match ctx(id) {
        CELL_OK if value == 0 => INVALID_ARGUMENT,
        r => r,
    }
}

/// Ends the connection of a context that never had one.
pub fn cellRudpTerminate(id: u32) -> i32 {
    ctx(id)
}
