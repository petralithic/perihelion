//! An SPU channel's queue (`spu_channel`): one 32-bit word deep to the guest's eye, or a mailbox
//! of several, written by one host thread and read by another.
//!
//! `count` is read without the lock everywhere (a channel count, a wait's condition), so it is
//! published last.

use std::ffi::c_long;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

const CAP: u32 = 64;

/// C's `spu_channel`.
#[repr(C)]
pub struct Channel {
    /// The oldest word, or the last one read when empty.
    pub(crate) value: u32,
    pub(crate) count: u32,
    q: [u32; CAP as usize],
    head: u32,
    lock: c_long,
}

/// Holds a channel's lock.
struct Held(*mut Channel);

impl Held {
    /// # Safety
    /// `ch` outlives the guard.
    unsafe fn new(ch: *mut Channel) -> Self {
        // SAFETY: the C side's `volatile long` lock, only ever 0 or 1: its low byte.
        let l = unsafe { AtomicBool::from_ptr((&raw mut (*ch).lock).cast()) };
        while l.swap(true, Ordering::Acquire) {
            // Held for a few instructions, unless its holder lost the CPU.
            let mut n = 0u32;
            while l.load(Ordering::Relaxed) {
                n += 1;
                if n < 200 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
        Self(ch)
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        // SAFETY: as `new`.
        unsafe { AtomicBool::from_ptr((&raw mut (*self.0).lock).cast()) }
            .store(false, Ordering::Release);
    }
}

impl Channel {
    /// What the queue holds, for a writer with no smaller limit of its own.
    pub(crate) const ROOM: usize = CAP as usize;

    /// Queues `v` if fewer than `depth` words wait. A full channel drops it, never an older word:
    /// the sender should have polled for room, and losing a word is better than splicing two
    /// messages.
    ///
    /// # Safety
    /// `this` points to a live channel.
    pub(crate) unsafe fn push(this: *mut Self, v: u32, depth: usize) -> bool {
        // SAFETY: the caller's; the lock is held for the plain accesses.
        unsafe {
            let _held = Held::new(this);
            let n = Self::count(this);
            let room = n < CAP && (n as usize) < depth;
            if room {
                (*this).q[(((*this).head + n) % CAP) as usize] = v;
                (*this).value = (*this).q[(*this).head as usize];
                Self::counter(this).store(n + 1, Ordering::Release);
            }
            room
        }
    }

    /// Takes the oldest word.
    ///
    /// # Safety
    /// As [`Channel::push`].
    pub(crate) unsafe fn pop(this: *mut Self) -> Option<u32> {
        // SAFETY: the caller's; the lock is held for the plain accesses.
        unsafe {
            let _held = Held::new(this);
            let (v, n) = ((*this).value, Self::count(this));
            if n == 0 {
                return None;
            }
            (*this).head = ((*this).head + 1) % CAP;
            if n > 1 {
                (*this).value = (*this).q[(*this).head as usize];
            }
            Self::counter(this).store(n - 1, Ordering::Release);
            Some(v)
        }
    }

    /// Takes every word that waits, oldest first.
    ///
    /// # Safety
    /// As [`Channel::push`].
    pub(crate) unsafe fn take_all(this: *mut Self) -> Vec<u32> {
        // SAFETY: the caller's.
        std::iter::from_fn(|| unsafe { Self::pop(this) }).collect()
    }

    /// Makes `merge(what waits)` the one word that waits: a signal notification register.
    ///
    /// # Safety
    /// As [`Channel::push`].
    pub(crate) unsafe fn set(this: *mut Self, merge: impl FnOnce(Option<u32>) -> u32) {
        // SAFETY: the caller's; the lock is held for the plain accesses.
        unsafe {
            let _held = Held::new(this);
            let v = merge((Self::count(this) > 0).then_some((*this).value));
            (*this).value = v;
            (*this).q[(*this).head as usize] = v;
            Self::counter(this).store(1, Ordering::Release);
        }
    }

    /// The words that wait.
    ///
    /// # Safety
    /// As [`Channel::push`].
    pub(crate) unsafe fn len(this: *const Self) -> usize {
        // SAFETY: the caller's.
        unsafe { Self::counter(this.cast_mut()) }.load(Ordering::Acquire) as usize
    }

    /// The count, under the lock.
    unsafe fn count(this: *mut Self) -> u32 {
        // SAFETY: the caller's.
        unsafe { Self::counter(this) }.load(Ordering::Relaxed)
    }

    unsafe fn counter<'a>(this: *mut Self) -> &'a AtomicU32 {
        // SAFETY: a live channel's aligned word.
        unsafe { AtomicU32::from_ptr(&raw mut (*this).count) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty() -> Box<Channel> {
        Box::new(Channel {
            value: 0,
            count: 0,
            q: [0; CAP as usize],
            head: 0,
            lock: 0,
        })
    }

    #[test]
    fn a_full_channel_drops_the_new_word() {
        let mut c = empty();
        let c = &raw mut *c;
        unsafe {
            assert!((0..CAP).all(|v| Channel::push(c, v, usize::MAX)));
            assert!(!Channel::push(c, CAP, usize::MAX));
            assert_eq!(Channel::len(c), CAP as usize);
            assert!((0..CAP).all(|v| Channel::pop(c) == Some(v)));
            assert_eq!((Channel::len(c), Channel::pop(c)), (0, None));
        }
    }

    /// A shallower mailbox, and a signal register written over a queue that has wrapped.
    #[test]
    fn depth_set_and_take_all() {
        let mut c = empty();
        let c = &raw mut *c;
        unsafe {
            for v in 0..100 {
                assert!(Channel::push(c, v, 1));
                assert!(!Channel::push(c, 7, 1));
                assert_eq!(Channel::pop(c), Some(v));
            }
            Channel::set(c, |w| w.unwrap_or(1));
            Channel::set(c, |w| w.unwrap_or(0) | 4);
            assert!(Channel::push(c, 9, usize::MAX));
            assert_eq!(Channel::take_all(c), [5, 9]);
            assert_eq!(Channel::len(c), 0);
        }
    }

    #[test]
    fn two_threads_lose_and_reorder_nothing() {
        const N: u32 = 200_000;
        let mut c = empty();
        let at = (&raw mut *c) as usize;
        let t = std::thread::spawn(move || {
            let c = at as *mut Channel;
            for v in 0..N {
                while unsafe { Channel::len(c) } == CAP as usize {
                    std::thread::yield_now();
                }
                assert!(unsafe { Channel::push(c, v, usize::MAX) });
            }
        });
        let c = at as *mut Channel;
        for want in 0..N {
            while unsafe { Channel::len(c) } == 0 {
                std::thread::yield_now();
            }
            assert_eq!(unsafe { Channel::pop(c) }, Some(want));
        }
        t.join().unwrap();
    }
}
