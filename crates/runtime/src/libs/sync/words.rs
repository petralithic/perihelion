//! cellSync's mutex, barrier and reader-writer memory: a word each that SPU code changes too.
//!
//! Every word is two big-endian halves. The layouts and answers are those of the console's own
//! library.

#![allow(non_snake_case, reason = "the firmware's names")]

use super::{ERROR_ABORT, ERROR_ALIGN, ERROR_BUSY, ERROR_INVAL, ERROR_NULL_POINTER, wait};
use crate::hle::CELL_OK;
use crate::spurs::guest;

/// Changes the word at `ea` to what `f` makes of its halves, as one step for SPUs as well; the
/// halves before. `None`, and no change, when `f` says so.
fn change(ea: u32, f: impl Fn(u16, u16) -> Option<(u16, u16)>) -> Option<(u16, u16)> {
    let halves = || {
        let w = guest::r32(ea);
        ((w >> 16) as u16, w as u16)
    };
    // Looked at first without the lock, which all SPUs share: a waiter asks many times.
    let (a, b) = halves();
    f(a, b)?;
    guest::line_locked(ea, || {
        let (a, b) = halves();
        let (x, y) = f(a, b)?;
        guest::raw_w32(ea, u32::from(x) << 16 | u32::from(y));
        Some((a, b))
    })
}

const fn check(ea: u32, align: u32) -> Result<(), i32> {
    if ea == 0 {
        Err(ERROR_NULL_POINTER)
    } else if !ea.is_multiple_of(align) {
        Err(ERROR_ALIGN)
    } else {
        Ok(())
    }
}

fn code(r: Result<(), i32>) -> i32 {
    r.err().unwrap_or(CELL_OK)
}

fn busy(done: Option<(u16, u16)>) -> Result<(), i32> {
    done.map(drop).ok_or(ERROR_BUSY)
}

// ---- Mutex: {tickets served, tickets given}; free when they are equal ----

pub fn cellSyncMutexInitialize(mutex: u32) -> i32 {
    code(check(mutex, 4).map(|()| guest::st32(mutex, 0)))
}

pub fn cellSyncMutexLock(mutex: u32) -> i32 {
    code(check(mutex, 4).map(|()| {
        let ticket = change(mutex, |served, given| Some((served, given.wrapping_add(1))));
        if let Some((_, ticket)) = ticket {
            wait(|| (guest::r16(mutex) == ticket).then_some(()));
        }
    }))
}

pub fn cellSyncMutexTryLock(mutex: u32) -> i32 {
    code(check(mutex, 4).and_then(|()| {
        busy(change(mutex, |served, given| {
            (served == given).then_some((served, given.wrapping_add(1)))
        }))
    }))
}

pub fn cellSyncMutexUnlock(mutex: u32) -> i32 {
    code(check(mutex, 4).map(|()| {
        change(mutex, |served, given| Some((served.wrapping_add(1), given)));
    }))
}

// ---- Barrier: {how many are there, how many it takes} ----

/// Set in the first half once all are there, until the last has left.
const LEAVING: u16 = 0x8000;

pub fn cellSyncBarrierInitialize(barrier: u32, count: u16) -> i32 {
    code(check(barrier, 4).and_then(|()| {
        if count == 0 || count >= LEAVING {
            return Err(ERROR_INVAL);
        }
        guest::st32(barrier, count.into());
        Ok(())
    }))
}

fn arrive(barrier: u32) -> Option<(u16, u16)> {
    change(barrier, |there, count| {
        let there = (there & LEAVING == 0).then(|| there + 1)?;
        let all = there == count;
        Some((if all { there | LEAVING } else { there }, count))
    })
}

fn depart(barrier: u32) -> Option<(u16, u16)> {
    change(barrier, |there, count| {
        let there = (there & LEAVING != 0).then(|| there.wrapping_sub(1))?;
        Some((if there == LEAVING { 0 } else { there }, count))
    })
}

pub fn cellSyncBarrierNotify(barrier: u32) -> i32 {
    code(check(barrier, 4).map(|()| {
        wait(|| arrive(barrier));
    }))
}

pub fn cellSyncBarrierTryNotify(barrier: u32) -> i32 {
    code(check(barrier, 4).and_then(|()| busy(arrive(barrier))))
}

pub fn cellSyncBarrierWait(barrier: u32) -> i32 {
    code(check(barrier, 4).map(|()| {
        wait(|| depart(barrier));
    }))
}

pub fn cellSyncBarrierTryWait(barrier: u32) -> i32 {
    code(check(barrier, 4).and_then(|()| busy(depart(barrier))))
}

// ---- Reader-writer memory: {readers, writers}, u32 size @4, u64 buffer @8 ----

/// The most it holds; an SPU reads it in one DMA.
const RWM_MOST: u32 = 0x4000;

pub fn cellSyncRwmInitialize(rwm: u32, buffer: u32, size: u32) -> i32 {
    if rwm == 0 || buffer == 0 {
        return ERROR_NULL_POINTER;
    }
    if !rwm.is_multiple_of(16) || !buffer.is_multiple_of(128) {
        return ERROR_ALIGN;
    }
    if !size.is_multiple_of(128) || size > RWM_MOST {
        return ERROR_INVAL;
    }
    guest::st32(rwm + 4, size);
    guest::st64(rwm + 8, buffer.into());
    guest::st32(rwm, 0);
    CELL_OK
}

fn rwm_check(rwm: u32, data: u32) -> Result<(), i32> {
    if data == 0 {
        return Err(ERROR_NULL_POINTER);
    }
    check(rwm, 16)
}

fn start_reading(rwm: u32) -> Option<(u16, u16)> {
    change(rwm, |readers, writers| {
        (writers == 0).then_some((readers.wrapping_add(1), 0))
    })
}

/// Copies the memory out and stops reading.
fn finish_reading(rwm: u32, to: u32) -> Result<(), i32> {
    let (size, buffer) = (guest::r32(rwm + 4), guest::r32(rwm + 12));
    guest::store(to, &guest::bytes(buffer, size));
    let left = change(rwm, |readers, writers| {
        Some((readers.checked_sub(1)?, writers))
    });
    left.map(drop).ok_or(ERROR_ABORT)
}

fn finish_writing(rwm: u32, from: u32) {
    let (size, buffer) = (guest::r32(rwm + 4), guest::r32(rwm + 12));
    guest::store(buffer, &guest::bytes(from, size));
    guest::st32(rwm, 0);
}

pub fn cellSyncRwmRead(rwm: u32, to: u32) -> i32 {
    code(rwm_check(rwm, to).and_then(|()| {
        wait(|| start_reading(rwm));
        finish_reading(rwm, to)
    }))
}

pub fn cellSyncRwmTryRead(rwm: u32, to: u32) -> i32 {
    code(rwm_check(rwm, to).and_then(|()| {
        busy(start_reading(rwm))?;
        finish_reading(rwm, to)
    }))
}

/// Keeps new readers out first, then waits for those there are.
pub fn cellSyncRwmWrite(rwm: u32, from: u32) -> i32 {
    code(rwm_check(rwm, from).map(|()| {
        wait(|| {
            change(rwm, |readers, writers| {
                (writers == 0).then_some((readers, 1))
            })
        });
        wait(|| (guest::r16(rwm) == 0).then_some(()));
        finish_writing(rwm, from);
    }))
}

pub fn cellSyncRwmTryWrite(rwm: u32, from: u32) -> i32 {
    code(rwm_check(rwm, from).and_then(|()| {
        busy(change(rwm, |readers, writers| {
            (readers == 0 && writers == 0).then_some((0, 1))
        }))?;
        finish_writing(rwm, from);
        Ok(())
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mutex_serves_its_tickets_in_order() {
        guest::reset();
        const M: u32 = 0x100;
        assert_eq!(cellSyncMutexInitialize(M), CELL_OK);
        assert_eq!(cellSyncMutexTryLock(M), CELL_OK);
        assert_eq!(guest::r32(M), 0x0000_0001);
        assert_eq!(cellSyncMutexTryLock(M), ERROR_BUSY);
        assert_eq!(cellSyncMutexUnlock(M), CELL_OK);
        assert_eq!(guest::r32(M), 0x0001_0001);
        // The halves wrap on their own.
        guest::raw_w32(M, 0xFFFF_FFFF);
        assert_eq!(cellSyncMutexLock(M), CELL_OK);
        assert_eq!(guest::r32(M), 0xFFFF_0000);
        assert_eq!(cellSyncMutexUnlock(M), CELL_OK);
        assert_eq!(guest::r32(M), 0);
        assert_eq!(cellSyncMutexLock(M + 2), ERROR_ALIGN);
        assert_eq!(cellSyncMutexLock(0), ERROR_NULL_POINTER);
    }

    #[test]
    fn a_barrier_lets_nobody_in_until_all_have_left() {
        guest::reset();
        const B: u32 = 0x100;
        assert_eq!(cellSyncBarrierInitialize(B, 0), ERROR_INVAL);
        assert_eq!(cellSyncBarrierInitialize(B, 0x8000), ERROR_INVAL);
        assert_eq!(cellSyncBarrierInitialize(B, 2), CELL_OK);
        for _ in 0..2 {
            assert_eq!(cellSyncBarrierTryNotify(B), CELL_OK);
            assert_eq!(cellSyncBarrierTryWait(B), ERROR_BUSY);
            assert_eq!(cellSyncBarrierNotify(B), CELL_OK);
            assert_eq!(guest::r32(B), 0x8002_0002);
            assert_eq!(cellSyncBarrierTryNotify(B), ERROR_BUSY);
            assert_eq!(cellSyncBarrierWait(B), CELL_OK);
            assert_eq!(cellSyncBarrierTryNotify(B), ERROR_BUSY);
            assert_eq!(cellSyncBarrierTryWait(B), CELL_OK);
            assert_eq!(guest::r32(B), 2);
        }
    }

    #[test]
    fn reader_writer_memory_is_read_whole_and_written_alone() {
        guest::reset();
        const R: u32 = 0x100;
        const BUFFER: u32 = 0x400;
        assert_eq!(cellSyncRwmInitialize(R, BUFFER + 16, 128), ERROR_ALIGN);
        assert_eq!(cellSyncRwmInitialize(R, BUFFER, 100), ERROR_INVAL);
        assert_eq!(cellSyncRwmInitialize(R, BUFFER, 0x4080), ERROR_INVAL);
        assert_eq!(cellSyncRwmInitialize(R, BUFFER, 128), CELL_OK);
        guest::write(0x800, &[7; 128]);
        assert_eq!(cellSyncRwmWrite(R, 0x800), CELL_OK);
        assert_eq!(cellSyncRwmTryRead(R, 0xC00), CELL_OK);
        assert_eq!(
            guest::bytes(0xC00, 129),
            [[7; 128].as_slice(), &[0]].concat()
        );
        assert_eq!(guest::r32(R), 0);

        guest::raw_w32(R, 0x0001_0000);
        assert_eq!(cellSyncRwmTryWrite(R, 0x800), ERROR_BUSY);
        assert_eq!(cellSyncRwmRead(R, 0xC00), CELL_OK);
        assert_eq!(guest::r32(R), 0x0001_0000);
        guest::raw_w32(R, 1);
        assert_eq!(cellSyncRwmTryRead(R, 0xC00), ERROR_BUSY);
        assert_eq!(cellSyncRwmTryRead(R, 0), ERROR_NULL_POINTER);
    }
}
