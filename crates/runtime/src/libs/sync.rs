//! cellSync: what PPU and SPU code share through guest memory. The mutex, barrier and
//! reader-writer memory are in [`words`], the bounded queue in [`queue`].
//!
//! Of the lock-free queue there is only `cellSyncLFQueueGetDirection`, which Tools of
//! Destruction and Quest for Booty import alone. A title that uses the rest needs libsre lifted.
//!
//! A game that runs the lifted libsre gets that module's own cellSync instead: a loaded
//! module's exports come first.
//!
//! From ps3recomp's `libs/sync/cellSync.c`, MIT, see CREDITS.md. Its barrier and reader-writer
//! memory had layouts of their own that no SPU code knows, `cellSyncQueueSize` wrote its result
//! through an argument titles don't pass, and it read the direction from a host struct laid over the queue, where nothing had put it, and answered in
//! the host's byte order.

#![allow(non_snake_case, reason = "the firmware's names")]

pub mod queue;
pub mod words;

use crate::hle::{CELL_OK, err, guest};
use queue::{
    cellSyncQueueClear, cellSyncQueueInitialize, cellSyncQueuePeek, cellSyncQueuePop,
    cellSyncQueuePush, cellSyncQueueSize, cellSyncQueueTryPeek, cellSyncQueueTryPop,
    cellSyncQueueTryPush,
};
use words::{
    cellSyncBarrierInitialize, cellSyncBarrierNotify, cellSyncBarrierTryNotify,
    cellSyncBarrierTryWait, cellSyncBarrierWait, cellSyncMutexInitialize, cellSyncMutexLock,
    cellSyncMutexTryLock, cellSyncMutexUnlock, cellSyncRwmInitialize, cellSyncRwmRead,
    cellSyncRwmTryRead, cellSyncRwmTryWrite, cellSyncRwmWrite,
};

/// The firmware names this library serves.
pub static EXPORTS: &[crate::hle::Export] = crate::hle_exports![
    cellSyncBarrierInitialize,
    cellSyncBarrierNotify,
    cellSyncBarrierTryNotify,
    cellSyncBarrierTryWait,
    cellSyncBarrierWait,
    cellSyncLFQueueGetDirection,
    cellSyncMutexInitialize,
    cellSyncMutexLock,
    cellSyncMutexTryLock,
    cellSyncMutexUnlock,
    cellSyncQueueClear,
    cellSyncQueueInitialize,
    cellSyncQueuePeek,
    cellSyncQueuePop,
    cellSyncQueuePush,
    cellSyncQueueSize,
    cellSyncQueueTryPeek,
    cellSyncQueueTryPop,
    cellSyncQueueTryPush,
    cellSyncRwmInitialize,
    cellSyncRwmRead,
    cellSyncRwmTryRead,
    cellSyncRwmTryWrite,
    cellSyncRwmWrite,
];

const ERROR_INVAL: i32 = err(0x8041_0102);
const ERROR_BUSY: i32 = err(0x8041_010A);
const ERROR_ABORT: i32 = err(0x8041_010C);
const ERROR_ALIGN: i32 = err(0x8041_0110);
const ERROR_NULL_POINTER: i32 = err(0x8041_0111);

/// Asks `f` until it has an answer. The other side is usually an SPU about to be done.
fn wait<R>(f: impl Fn() -> Option<R>) -> R {
    loop {
        for _ in 0..100 {
            if let Some(r) = f() {
                return r;
            }
            std::hint::spin_loop();
        }
        crate::platform::yield_now();
    }
}

/// `cellSyncLFQueueGetDirection(const CellSyncLFQueue* queue, CellSyncQueueDirection* direction)`:
/// the direction the queue was made with.
///
/// Both games ask this of a SPURS queue, and detach its event queue when the answer isn't 0.
/// A queue cellSpurs did not make here is an error, with the output left alone.
pub fn cellSyncLFQueueGetDirection(queue: u32, direction: u32) -> i32 {
    if queue == 0 || direction == 0 {
        return ERROR_NULL_POINTER;
    }
    let Some(made_with) = crate::spurs::queue::lf_direction(queue) else {
        eprintln!("[cellSync] LFQueueGetDirection(q=0x{queue:08X}): not a queue made here");
        return ERROR_INVAL;
    };
    guest::w32(direction, made_with);
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spurs::queue::_cellSpursLFQueueInitialize;

    #[test]
    fn the_direction_is_the_one_the_queue_was_made_with() {
        guest::reset();
        crate::spurs::guest::reset();
        const OUT: u32 = 0x100;
        // Addresses no other test makes a queue at.
        const Q: u32 = 0x7A00;
        for dir in [3, 1, 0] {
            assert_eq!(_cellSpursLFQueueInitialize(0, Q, 0x7B00, 32, 4, dir), 0);
            guest::w32(OUT, 0xAAAA_AAAA);
            assert_eq!(cellSyncLFQueueGetDirection(Q, OUT), CELL_OK);
            assert_eq!(guest::r32(OUT), dir);
        }
        guest::w32(OUT, 0xAAAA_AAAA);
        assert_eq!(cellSyncLFQueueGetDirection(Q + 0x80, OUT), ERROR_INVAL);
        assert_eq!(cellSyncLFQueueGetDirection(0, OUT), ERROR_NULL_POINTER);
        assert_eq!(cellSyncLFQueueGetDirection(Q, 0), ERROR_NULL_POINTER);
        assert_eq!(guest::r32(OUT), 0xAAAA_AAAA);
    }
}
