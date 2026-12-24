//! sceNpBasic offline: empty friend, block and history lists, presence accepted, messages and
//! invitations "not connected", no events.
//!
//! Basic is usable once sceNpInit has run: titles call sceNpInit and then sceNpBasic*, and many
//! never call sceNpBasicInit. The list counts answer even before that (titles on libsceNp2
//! never init Basic, and Simpsons Arcade asks whether a joining player is blocked: an error
//! reads as "unknown").
//!
//! The error codes are the header's generic NP ones except where a title is known to test the
//! firmware's own (`NO_EVENT`, and SetPresenceDetails' two).

#![allow(non_snake_case, reason = "the firmware's names")]

use std::sync::atomic::{AtomicBool, Ordering};

use crate::hle::{CELL_OK, err, guest};

const NOT_INITIALIZED: i32 = err(0x8002_AA01);
const ALREADY_INITIALIZED: i32 = err(0x8002_AA02);
const INVALID_ARGUMENT: i32 = err(0x8002_AA03);
const NOT_CONNECTED: i32 = err(0x8002_AA07);
const DATA_NOT_FOUND: i32 = err(0x8002_AA08);
/// The firmware's: a title's event drain loop leaves on exactly this code (any other error
/// had it read a stale event forever).
const NO_EVENT: i32 = err(0x8002_A66A);
const BASIC_INVALID_ARGUMENT: i32 = err(0x8002_A665);
const BASIC_NOT_SUPPORTED: i32 = err(0x8002_A663);

static ON: AtomicBool = AtomicBool::new(false);

#[cfg(not(test))]
fn np_on() -> bool {
    super::np::initialized()
}

#[cfg(test)]
fn np_on() -> bool {
    tests::NP.with(std::cell::Cell::get)
}

fn ready() -> Result<(), i32> {
    if ON.load(Ordering::Relaxed) || np_on() {
        Ok(())
    } else {
        Err(NOT_INITIALIZED)
    }
}

/// `r` when Basic is ready.
fn when_ready(r: i32) -> i32 {
    ready().map_or_else(|e| e, |()| r)
}

fn zero_count(count: u32) -> i32 {
    if count == 0 {
        return INVALID_ARGUMENT;
    }
    guest::w32(count, 0);
    CELL_OK
}

pub fn sceNpBasicInit(_pool: u32, _size: u32) -> i32 {
    if ON.swap(true, Ordering::Relaxed) {
        ALREADY_INITIALIZED
    } else {
        CELL_OK
    }
}

pub fn sceNpBasicTerm() -> i32 {
    if ON.swap(false, Ordering::Relaxed) {
        CELL_OK
    } else {
        NOT_INITIALIZED
    }
}

/// No event; the out-parameters are left alone.
pub fn sceNpBasicGetEvent(_event: u32, _from: u32, _data: u32, _size: u32) -> i32 {
    NO_EVENT
}

/// Accepted; nothing ever fires.
pub fn sceNpBasicRegisterHandler(_handler: u32, _presence_handler: u32, _arg: u32) -> i32 {
    when_ready(CELL_OK)
}

pub fn sceNpBasicUnregisterHandler() -> i32 {
    when_ready(CELL_OK)
}

pub fn sceNpBasicGetFriendListEntryCount(count: u32) -> i32 {
    zero_count(count)
}

pub fn sceNpBasicGetFriendListEntry(_index: u32, _entry: u32) -> i32 {
    when_ready(DATA_NOT_FOUND)
}

/// By list position; the list is empty.
pub fn sceNpBasicGetFriendPresenceByIndex(
    _index: u32,
    _user: u32,
    _presence: u32,
    _options: u32,
) -> i32 {
    when_ready(DATA_NOT_FOUND)
}

pub fn sceNpBasicGetFriendPresence(_online_id: u32, _presence: u32) -> i32 {
    when_ready(DATA_NOT_FOUND)
}

/// Accepted and dropped: nobody can see it offline.
pub fn sceNpBasicSetPresence(presence: u32) -> i32 {
    if let Err(e) = ready() {
        return e;
    }
    if presence == 0 {
        INVALID_ARGUMENT
    } else {
        CELL_OK
    }
}

pub fn sceNpBasicSetPresenceDetails(presence: u32, options: u32) -> i32 {
    if presence == 0 || !(1..=3).contains(&options) {
        return BASIC_INVALID_ARGUMENT;
    }
    BASIC_NOT_SUPPORTED
}

pub fn sceNpBasicSendMessage(_to: u32, _body: u32, _size: u32) -> i32 {
    when_ready(NOT_CONNECTED)
}

pub fn sceNpBasicSendMessageAttachment(_to: u32, _subject: u32, _data: u32, _size: u32) -> i32 {
    when_ready(NOT_CONNECTED)
}

pub fn sceNpBasicSendInGameInvitation(_to: u32, _data: u32, _size: u32) -> i32 {
    when_ready(NOT_CONNECTED)
}

pub fn sceNpBasicRecvInGameInvitation(_data: u32, _max: u32, size: u32) -> i32 {
    if let Err(e) = ready() {
        return e;
    }
    if size != 0 {
        guest::w32(size, 0);
    }
    DATA_NOT_FOUND
}

pub fn sceNpBasicGetBlockListEntryCount(count: u32) -> i32 {
    zero_count(count)
}

pub fn sceNpBasicAddBlockListEntry(_online_id: u32) -> i32 {
    when_ready(CELL_OK)
}

pub fn sceNpBasicGetPlayersHistoryEntryCount(_options: u32, count: u32) -> i32 {
    zero_count(count)
}

pub fn sceNpBasicAddPlayersHistoryAsync(
    _np_ids: u32,
    _count: u32,
    _description: u32,
    req_id: u32,
) -> i32 {
    if req_id != 0 {
        guest::w32(req_id, 1);
    }
    CELL_OK
}

pub fn sceNpBasicRegisterContextSensitiveHandler(_context: u32, _handler: u32, _arg: u32) -> i32 {
    CELL_OK
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        pub static NP: Cell<bool> = const { Cell::new(false) };
    }

    /// From test_np_basic_after_np_init.c: Basic follows sceNpInit, and its own init still works.
    #[test]
    fn basic_follows_np_init() {
        guest::reset();
        ON.store(false, Ordering::Relaxed);
        NP.set(false);
        assert_eq!(sceNpBasicSetPresence(0x1000), NOT_INITIALIZED);
        assert_eq!(sceNpBasicRegisterHandler(0x2000, 0, 0), NOT_INITIALIZED);
        assert_eq!(
            sceNpBasicGetFriendListEntryCount(0x10),
            CELL_OK,
            "counts answer regardless"
        );
        NP.set(true);
        assert_eq!(sceNpBasicSetPresence(0x1000), CELL_OK);
        assert_eq!(sceNpBasicSendMessage(0, 0, 0), NOT_CONNECTED);
        NP.set(false);
        assert_eq!(sceNpBasicGetFriendListEntry(0, 0), NOT_INITIALIZED);
        assert_eq!(sceNpBasicInit(0, 0), CELL_OK);
        assert_eq!(sceNpBasicInit(0, 0), ALREADY_INITIALIZED);
        assert_eq!(sceNpBasicGetFriendListEntry(0, 0), DATA_NOT_FOUND);
        assert_eq!(
            sceNpBasicGetFriendPresenceByIndex(0, 0, 0, 0),
            DATA_NOT_FOUND
        );
        assert_eq!(sceNpBasicTerm(), CELL_OK);
        assert_eq!(sceNpBasicTerm(), NOT_INITIALIZED);
        assert_eq!(sceNpBasicGetEvent(0, 0, 0, 0), NO_EVENT);
        assert_eq!(
            sceNpBasicSetPresenceDetails(0x10, 4),
            BASIC_INVALID_ARGUMENT
        );
        assert_eq!(sceNpBasicSetPresenceDetails(0x10, 1), BASIC_NOT_SUPPORTED);
    }
}
