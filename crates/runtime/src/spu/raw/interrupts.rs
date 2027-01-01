//! A raw SPU's interrupts and the PPU threads that serve them.
//!
//! The PPU binds a thread to an SPU's interrupts of one class with a tag. The thread runs from its
//! entry once for each interrupt, and ends that run with `sys_interrupt_thread_eoi`
//! (`lv2/ppu_thread.rs`, which asks [`wait`] when to run it).
//!
//! An interrupt is a level, not an edge: it is there while a status bit is set that the mask lets
//! through, until the PPU clears the bit. One from before the thread was bound is not lost.

use std::sync::{Condvar, Mutex, PoisonError};

use super::{CLASSES, COUNT, created};

struct Bound {
    tag: u32,
    thread: u64,
    argument: u64,
    /// It runs for an interrupt now.
    serving: bool,
}

static BOUND: Mutex<Vec<Bound>> = Mutex::new(Vec::new());
static CHANGED: Condvar = Condvar::new();

/// The tag of raw SPU `n`'s interrupts of `class`; `None` for no such class.
#[must_use]
pub fn tag(n: u32, class: u32) -> Option<u32> {
    (n < COUNT && (class as usize) < CLASSES).then_some(0x5200_0000 | n << 8 | class)
}

/// Whether the interrupt of `tag` is asserted now.
fn asserted(tag: u32) -> bool {
    let (n, class) = (tag >> 8 & 0xFF, (tag & 0xFF) as usize);
    created(n).is_some_and(|spu| {
        let s = spu.state();
        class < CLASSES && s.int_status[class] & s.int_mask[class] != 0
    })
}

/// A status or mask changed. The caller holds no SPU's state.
pub(super) fn changed() {
    // Through the waiters' lock, so that none is between its look and its sleep.
    drop(BOUND.lock().unwrap_or_else(PoisonError::into_inner));
    CHANGED.notify_all();
}

/// Binds PPU thread `thread` to `tag`, in place of the one bound before.
pub fn bind(tag: u32, thread: u64, argument: u64) {
    let mut all = BOUND.lock().unwrap_or_else(PoisonError::into_inner);
    all.retain(|b| b.tag != tag);
    all.push(Bound {
        tag,
        thread,
        argument,
        serving: false,
    });
    drop(all);
    CHANGED.notify_all();
}

/// Ends a binding, once the thread is done with the interrupt it serves, unless the thread itself
/// asks (`caller`). The thread's wait ends too. False when there was none.
pub fn unbind(tag: u32, caller: u64) -> bool {
    let mut all = BOUND.lock().unwrap_or_else(PoisonError::into_inner);
    while (all.iter()).any(|b| b.tag == tag && b.serving && b.thread != caller) {
        all = CHANGED.wait(all).unwrap_or_else(PoisonError::into_inner);
    }
    let before = all.len();
    all.retain(|b| b.tag != tag);
    let found = all.len() < before;
    drop(all);
    CHANGED.notify_all();
    found
}

/// Waits for the next interrupt that `thread` serves and answers its argument. The one it served
/// before is over. `None` once the thread is no longer bound; `bound` keeps whether it ever was, as
/// it is created before it is bound.
pub fn wait(thread: u64, bound: &mut bool) -> Option<u64> {
    let mut all = BOUND.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(b) = all.iter_mut().find(|b| b.thread == thread && b.serving) {
        b.serving = false;
        CHANGED.notify_all();
    }
    loop {
        match all.iter_mut().find(|b| b.thread == thread) {
            Some(b) => {
                *bound = true;
                if asserted(b.tag) {
                    b.serving = true;
                    return Some(b.argument);
                }
            }
            None if *bound => return None,
            None => {}
        }
        all = CHANGED.wait(all).unwrap_or_else(PoisonError::into_inner);
    }
}

/// `thread` ends by itself: nothing serves its interrupt any more.
pub fn thread_ended(thread: u64) {
    BOUND
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .retain(|b| b.thread != thread);
    CHANGED.notify_all();
}
