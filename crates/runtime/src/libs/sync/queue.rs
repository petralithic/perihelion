//! cellSync's bounded queue, which PPU and SPU code push to and pop from alike.
//!
//! In guest memory, big-endian, 32 bytes: {u8 a pop is under way, u24 the slot the next push
//! fills}, {u8 a push is under way, u24 elements}, u32 element size, u32 depth, u64 buffer.

#![allow(non_snake_case, reason = "the firmware's names")]

use super::{ERROR_ALIGN, ERROR_BUSY, ERROR_INVAL, ERROR_NULL_POINTER, wait};
use crate::hle::CELL_OK;
use crate::spurs::guest;

/// The queue's first eight bytes.
#[derive(Clone, Copy)]
struct Control {
    popping: u8,
    next: u32,
    pushing: u8,
    count: u32,
}

impl Control {
    fn read(queue: u32) -> Self {
        let (a, b) = (guest::r32(queue), guest::r32(queue + 4));
        Self {
            popping: (a >> 24) as u8,
            next: a & 0xFF_FFFF,
            pushing: (b >> 24) as u8,
            count: b & 0xFF_FFFF,
        }
    }

    fn write(self, queue: u32) {
        let half = |flag: u8, n: u32| u32::from(flag) << 24 | n & 0xFF_FFFF;
        guest::raw_w32(queue, half(self.popping, self.next));
        guest::raw_w32(queue + 4, half(self.pushing, self.count));
    }

    /// Takes the next free slot. An element being popped still holds its own.
    fn push(&mut self, depth: u32) -> Option<u32> {
        if self.pushing != 0 || self.count + u32::from(self.popping) >= depth {
            return None;
        }
        let slot = self.next;
        self.pushing = 1;
        self.next = (slot + 1) % depth;
        self.count += 1;
        Some(slot)
    }

    /// The slot of the oldest element, unless it is still being pushed; takes it if `take`.
    fn pop(&mut self, depth: u32, take: bool) -> Option<u32> {
        if self.popping != 0 || self.count <= u32::from(self.pushing) {
            return None;
        }
        let slot = self.next.wrapping_add(depth).checked_sub(self.count)? % depth;
        self.popping = 1;
        self.count -= u32::from(take);
        Some(slot)
    }
}

/// Changes the control words as one step, for SPUs too. `f` leaves them alone with `None`.
fn change<R>(queue: u32, f: impl Fn(&mut Control) -> Option<R>) -> Option<R> {
    // Looked at first without the lock, which all SPUs share: a waiter asks many times.
    f(&mut Control::read(queue))?;
    guest::line_locked(queue, || {
        let mut c = Control::read(queue);
        let r = f(&mut c)?;
        c.write(queue);
        Some(r)
    })
}

fn check(queue: u32, data: u32) -> Result<(), i32> {
    if queue == 0 || data == 0 {
        Err(ERROR_NULL_POINTER)
    } else if !queue.is_multiple_of(32) {
        Err(ERROR_ALIGN)
    } else {
        Ok(())
    }
}

/// The address of `slot` and the size of an element.
fn element(queue: u32, slot: u32) -> (u32, u32) {
    let size = guest::r32(queue + 8);
    let at = guest::r32(queue + 0x14).wrapping_add(slot.wrapping_mul(size));
    (at, size)
}

fn try_push(queue: u32, from: u32) -> Option<()> {
    let slot = change(queue, |c| c.push(guest::r32(queue + 0xC)))?;
    let (at, size) = element(queue, slot);
    guest::store(at, &guest::bytes(from, size));
    change(queue, |c| {
        c.pushing = 0;
        Some(())
    })
}

fn try_pop(queue: u32, to: u32, take: bool) -> Option<()> {
    let slot = change(queue, |c| c.pop(guest::r32(queue + 0xC), take))?;
    let (at, size) = element(queue, slot);
    guest::store(to, &guest::bytes(at, size));
    change(queue, |c| {
        c.popping = 0;
        Some(())
    })
}

/// Checks the arguments, then does `f`: once, or until it can be done.
fn run(queue: u32, data: u32, once: bool, f: impl Fn() -> Option<()>) -> i32 {
    if let Err(e) = check(queue, data) {
        return e;
    }
    if once {
        return f().map_or(ERROR_BUSY, |()| CELL_OK);
    }
    wait(f);
    CELL_OK
}

pub fn cellSyncQueueInitialize(queue: u32, buffer: u32, size: u32, depth: u32) -> i32 {
    if queue == 0 || size != 0 && buffer == 0 {
        return ERROR_NULL_POINTER;
    }
    if !queue.is_multiple_of(32) || !buffer.is_multiple_of(16) {
        return ERROR_ALIGN;
    }
    if depth == 0 || !size.is_multiple_of(16) {
        return ERROR_INVAL;
    }
    guest::st32(queue + 8, size);
    guest::st32(queue + 0xC, depth);
    guest::st64(queue + 0x10, buffer.into());
    guest::st64(queue, 0);
    CELL_OK
}

pub fn cellSyncQueuePush(queue: u32, from: u32) -> i32 {
    run(queue, from, false, || try_push(queue, from))
}

pub fn cellSyncQueueTryPush(queue: u32, from: u32) -> i32 {
    run(queue, from, true, || try_push(queue, from))
}

pub fn cellSyncQueuePop(queue: u32, to: u32) -> i32 {
    run(queue, to, false, || try_pop(queue, to, true))
}

pub fn cellSyncQueueTryPop(queue: u32, to: u32) -> i32 {
    run(queue, to, true, || try_pop(queue, to, true))
}

pub fn cellSyncQueuePeek(queue: u32, to: u32) -> i32 {
    run(queue, to, false, || try_pop(queue, to, false))
}

pub fn cellSyncQueueTryPeek(queue: u32, to: u32) -> i32 {
    run(queue, to, true, || try_pop(queue, to, false))
}

/// How many elements there are, as the result itself.
pub fn cellSyncQueueSize(queue: u32) -> i32 {
    match check(queue, queue) {
        Ok(()) => Control::read(queue).count.cast_signed(),
        Err(e) => e,
    }
}

/// Empties the queue once no pop and no push is under way.
pub fn cellSyncQueueClear(queue: u32) -> i32 {
    if let Err(e) = check(queue, queue) {
        return e;
    }
    wait(|| change(queue, |c| (c.popping == 0).then(|| c.popping = 1)));
    wait(|| change(queue, |c| (c.pushing == 0).then(|| c.pushing = 1)));
    guest::st64(queue, 0);
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    const Q: u32 = 0x100;
    const BUFFER: u32 = 0x400;
    const DATA: u32 = 0x800;

    fn push(v: u8) -> i32 {
        guest::write(DATA, &[v; 16]);
        cellSyncQueueTryPush(Q, DATA)
    }

    fn got(f: fn(u32, u32) -> i32) -> Result<u8, i32> {
        match f(Q, DATA) {
            CELL_OK => Ok(guest::r8(DATA + 15)),
            e => Err(e),
        }
    }

    #[test]
    fn elements_come_out_in_order_around_the_end() {
        guest::reset();
        assert_eq!(cellSyncQueueInitialize(Q, BUFFER, 16, 3), CELL_OK);
        assert_eq!(got(cellSyncQueueTryPop), Err(ERROR_BUSY));
        for v in 1..=3 {
            assert_eq!(push(v), CELL_OK);
        }
        assert_eq!(push(4), ERROR_BUSY);
        assert_eq!(cellSyncQueueSize(Q), 3);
        assert_eq!(got(cellSyncQueueTryPeek), Ok(1));
        assert_eq!(got(cellSyncQueuePop), Ok(1));
        assert_eq!(push(4), CELL_OK);
        assert_eq!(guest::r8(BUFFER), 4);
        for v in 2..=4 {
            assert_eq!(got(cellSyncQueueTryPop), Ok(v));
        }
        assert_eq!(guest::r64(Q), 1 << 32, "nothing under way, next slot 1");
        assert_eq!(push(5), CELL_OK);
        assert_eq!(cellSyncQueueClear(Q), CELL_OK);
        assert_eq!((guest::r64(Q), cellSyncQueueSize(Q)), (0, 0));
    }

    #[test]
    fn work_under_way_holds_its_slot() {
        guest::reset();
        assert_eq!(cellSyncQueueInitialize(Q, BUFFER, 16, 2), CELL_OK);
        assert_eq!(push(1), CELL_OK);
        // An SPU is popping it: one slot is free, not two.
        guest::raw_w32(Q, 0x0100_0001);
        guest::raw_w32(Q + 4, 0);
        assert_eq!(push(2), CELL_OK);
        assert_eq!(push(3), ERROR_BUSY);
        assert_eq!(got(cellSyncQueueTryPop), Err(ERROR_BUSY));
        // An SPU is pushing the only element.
        guest::raw_w32(Q, 1);
        guest::raw_w32(Q + 4, 0x0100_0001);
        assert_eq!(got(cellSyncQueueTryPop), Err(ERROR_BUSY));
    }

    #[test]
    fn arguments_are_checked() {
        guest::reset();
        assert_eq!(cellSyncQueueInitialize(Q, 0, 16, 2), ERROR_NULL_POINTER);
        assert_eq!(cellSyncQueueInitialize(Q + 16, BUFFER, 16, 2), ERROR_ALIGN);
        assert_eq!(cellSyncQueueInitialize(Q, BUFFER, 8, 2), ERROR_INVAL);
        assert_eq!(cellSyncQueueInitialize(Q, BUFFER, 16, 0), ERROR_INVAL);
        assert_eq!(cellSyncQueueTryPush(Q, 0), ERROR_NULL_POINTER);
        assert_eq!(cellSyncQueueTryPop(Q + 16, DATA), ERROR_ALIGN);
        assert_eq!(cellSyncQueueSize(0), ERROR_NULL_POINTER);
    }
}
