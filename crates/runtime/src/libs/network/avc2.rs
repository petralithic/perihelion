//! cellSysutilAvc2, in-game voice chat: accepted and silent.
//!
//! No audio moves. Loading, joining and leaving succeed and say so through the title's Avc2
//! callback, and no microphone is ever attached. That is enough for a title whose online
//! session waits on voice chat coming up. Voice itself would mean capturing the host
//! microphone and sending it over the room's P2P link.
//!
//! The callback, `void cb(u32 event_id, u32 event_param, void* userdata)`, runs on the
//! title's next `cellSysutilCheckCallback`.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::sync::atomic::{AtomicU64, Ordering};

use crate::hle::{CELL_OK, guest};

/// `CELL_AVC2_EVENT_*_SUCCEEDED`.
mod event {
    pub const LOAD: u32 = 1;
    pub const UNLOAD: u32 = 3;
    pub const JOIN: u32 = 5;
    pub const LEAVE: u32 = 7;
}

/// The title's callback descriptor (high word) and userdata (low word), set by a load.
static CALLBACK: AtomicU64 = AtomicU64::new(0);

fn report(event: u32) {
    let v = CALLBACK.load(Ordering::Acquire);
    let (cb, userdata) = ((v >> 32) as u32, v as u32);
    if cb != 0 {
        guest::queue(cb, &[u64::from(event), 0, u64::from(userdata)]);
    }
}

fn load(callback: u32, userdata: u32) -> i32 {
    CALLBACK.store(
        (u64::from(callback) << 32) | u64::from(userdata),
        Ordering::Release,
    );
    report(event::LOAD);
    CELL_OK
}

/// The title's defaults stand.
pub fn cellSysutilAvc2InitParam(_version: u16, _option: u32) -> i32 {
    CELL_OK
}

pub fn cellSysutilAvc2LoadAsync(
    _ctx: u16,
    _container: u32,
    callback: u32,
    userdata: u32,
    _param: u32,
) -> i32 {
    load(callback, userdata)
}

/// The synchronous load. Some titles call only this one; it reports through the callback as
/// the asynchronous one does.
pub fn cellSysutilAvc2Load(
    _ctx: u16,
    _container: u32,
    callback: u32,
    userdata: u32,
    _param: u32,
) -> i32 {
    load(callback, userdata)
}

pub fn cellSysutilAvc2Unload() -> i32 {
    report(event::UNLOAD);
    CELL_OK
}

pub fn cellSysutilAvc2UnloadAsync() -> i32 {
    report(event::UNLOAD);
    CELL_OK
}

pub fn cellSysutilAvc2JoinChatRequest(_room: u32) -> i32 {
    report(event::JOIN);
    CELL_OK
}

pub fn cellSysutilAvc2LeaveChatRequest() -> i32 {
    report(event::LEAVE);
    CELL_OK
}

// Settings of a chat that carries no audio: accepted.

pub fn cellSysutilAvc2SetAttribute(_attr: u32) -> i32 {
    CELL_OK
}

pub fn cellSysutilAvc2SetSpeakerVolumeLevel(_level: u32) -> i32 {
    CELL_OK
}

pub fn cellSysutilAvc2SetSpeakerMuting(_muting: u8) -> i32 {
    CELL_OK
}

pub fn cellSysutilAvc2SetVoiceMuting(_muting: u8) -> i32 {
    CELL_OK
}

pub fn cellSysutilAvc2StartVoiceDetection() -> i32 {
    CELL_OK
}

pub fn cellSysutilAvc2StopVoiceDetection() -> i32 {
    CELL_OK
}

pub fn cellSysutilAvc2EnableVoiceDetection(_enable: u8, _level: u8) -> i32 {
    CELL_OK
}

pub fn cellSysutilAvc2StartStreaming() -> i32 {
    CELL_OK
}

pub fn cellSysutilAvc2StopStreaming() -> i32 {
    CELL_OK
}

/// No microphone.
pub fn cellSysutilAvc2IsMicAttached(_device: u8, status: u32) -> i32 {
    if status != 0 {
        guest::w8(status, 0);
    }
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_go_to_the_loaded_callback_on_the_next_poll() {
        guest::reset();
        assert_eq!(cellSysutilAvc2LoadAsync(0, 0, 0x500, 0x77, 0), CELL_OK);
        cellSysutilAvc2JoinChatRequest(0);
        cellSysutilAvc2LeaveChatRequest();
        cellSysutilAvc2UnloadAsync();
        let q = guest::QUEUED.with_borrow(Clone::clone);
        let ev: Vec<(u32, u64, u64)> = q.iter().map(|&(cb, a)| (cb, a[0], a[2])).collect();
        assert_eq!(
            ev,
            [
                (0x500, 1, 0x77),
                (0x500, 5, 0x77),
                (0x500, 7, 0x77),
                (0x500, 3, 0x77)
            ]
        );
        assert!(guest::CALLS.with_borrow(Vec::is_empty));
        guest::w8(0x10, 9);
        assert_eq!(cellSysutilAvc2IsMicAttached(0, 0x10), CELL_OK);
        assert_eq!(guest::r32(0x10) >> 24, 0);
    }
}
