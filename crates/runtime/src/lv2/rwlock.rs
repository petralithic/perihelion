//! lv2 reader-writer locks (syscalls 120-125, 127 and 148), ported from
//! `runtime/syscalls/sys_rwlock.c`.
//!
//! One atomic state word holds the read count and the write bit, so an uncontended lock or unlock
//! is a single compare-and-swap. A thread that has to wait parks on the lock's host mutex and
//! condition variable; a release that sees parked threads wakes them. Readers are counted, not
//! tied to threads (a host rwlock ties them, and unlocking from another thread is undefined
//! there), and a parked writer holds new readers back so a stream of readers can't starve it.
//! Timed waits sleep on the condition variable to their deadline instead of polling.
//!
//! Every call pins the slot ([`super::pins`]) until it returns, so a destroy never retires a lock
//! a call is still inside.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex as HostMutex, PoisonError};
use std::time::Duration;

use super::cell::{EAGAIN, EBUSY, EDEADLK, EPERM, ESRCH, ETIMEDOUT, OK, deadline};
use super::pins::{self, Kind};
use crate::clock::Deadline;

/// Locks alive at once (one pin slot each).
pub const MAX: usize = pins::SLOTS;

/// The write bit of the state word; the low bits count readers.
const WRITER: u32 = 1 << 31;

struct Rwlock {
    active: AtomicBool,
    /// [`WRITER`] | read count.
    state: AtomicU32,
    /// The write holder's thread id, or 0.
    writer: AtomicU64,
    /// Threads parked (or about to park) on `wake`.
    parked: AtomicU32,
    /// Writers among them: new readers wait while there are any.
    writers_waiting: AtomicU32,
    protocol: AtomicU32,
    name: AtomicU64,
    park: HostMutex<()>,
    wake: Condvar,
}

impl Rwlock {
    const fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            state: AtomicU32::new(0),
            writer: AtomicU64::new(0),
            parked: AtomicU32::new(0),
            writers_waiting: AtomicU32::new(0),
            protocol: AtomicU32::new(0),
            name: AtomicU64::new(0),
            park: HostMutex::new(()),
            wake: Condvar::new(),
        }
    }

    /// Adds a reader, unless a writer holds the lock or waits for it. The count only ever holds
    /// real readers: one added on trial and taken back could be dropped in between by a guest
    /// that unlocks twice, or be wiped by a destroy, and it woke parked threads for nothing.
    fn try_read(&self) -> bool {
        self.writers_waiting.load(Ordering::SeqCst) == 0
            && self
                .state
                .try_update(Ordering::SeqCst, Ordering::Relaxed, |s| {
                    (s & WRITER == 0).then_some(s + 1)
                })
                .is_ok()
    }

    /// Drops a reader: false (and nothing changed) when none holds it.
    fn drop_reader(&self) -> bool {
        let was = self
            .state
            .try_update(Ordering::SeqCst, Ordering::Relaxed, |s| {
                (s & WRITER == 0 && s != 0).then(|| s - 1)
            });
        if was == Ok(1) {
            self.wake_parked();
        }
        was.is_ok()
    }

    fn try_write(&self, tid: u64) -> bool {
        let ok = self
            .state
            .compare_exchange(0, WRITER, Ordering::SeqCst, Ordering::Relaxed)
            .is_ok();
        if ok {
            self.writer.store(tid, Ordering::Relaxed);
        }
        ok
    }

    /// Wakes parked threads, if any, after a release.
    fn wake_parked(&self) {
        if self.parked.load(Ordering::SeqCst) != 0 {
            drop(self.park.lock().unwrap_or_else(PoisonError::into_inner));
            self.wake.notify_all();
        }
    }

    /// Parks until `take` succeeds or the deadline passes (`false`).
    fn wait(&self, write: bool, deadline: Option<Deadline>, take: impl Fn() -> bool) -> bool {
        let mut g = self.park.lock().unwrap_or_else(PoisonError::into_inner);
        self.parked.fetch_add(1, Ordering::SeqCst);
        if write {
            self.writers_waiting.fetch_add(1, Ordering::SeqCst);
        }
        let got = loop {
            if take() {
                break true;
            }
            g = match deadline {
                None => self.wake.wait(g).unwrap_or_else(PoisonError::into_inner),
                Some(d) => match d.left() {
                    Some(left) => {
                        self.wake
                            .wait_timeout(g, left)
                            .unwrap_or_else(PoisonError::into_inner)
                            .0
                    }
                    None => break false,
                },
            };
        };
        self.parked.fetch_sub(1, Ordering::SeqCst);
        if write && self.writers_waiting.fetch_sub(1, Ordering::SeqCst) == 1 && !got {
            // The last waiting writer gave up: readers it held back may go.
            drop(g);
            self.wake.notify_all();
        }
        got
    }
}

static TABLE: [Rwlock; MAX] = [const { Rwlock::new() }; MAX];
/// Serialises creates and destroys.
static ADMIN: HostMutex<()> = HostMutex::new(());

fn slot(id: u32) -> Option<&'static Rwlock> {
    TABLE.get(usize::try_from(id).ok()?.checked_sub(1)?)
}

/// Runs `f` on lock `id` with its slot pinned; `ESRCH` when it is not live.
fn pinned(id: u32, f: impl FnOnce(&'static Rwlock) -> i32) -> i32 {
    let Some(r) = slot(id) else { return ESRCH };
    if !pins::pin(Kind::Rwlock, id) {
        return ESRCH;
    }
    let ret = f(r);
    pins::unpin(Kind::Rwlock, id);
    ret
}

/// `sys_rwlock_create`.
///
/// # Errors
/// `EAGAIN` when all [`MAX`] are in use.
pub fn create(protocol: u32, name: [u8; 8]) -> Result<u32, i32> {
    let _g = ADMIN.lock().unwrap_or_else(PoisonError::into_inner);
    let (i, r) = TABLE
        .iter()
        .enumerate()
        .find(|&(i, r)| {
            // Idle too: no call of a destroyed lock still pinned in the slot.
            #[allow(clippy::cast_possible_truncation, reason = "i < MAX")]
            let id = i as u32 + 1;
            !r.active.load(Ordering::Relaxed) && pins::idle(Kind::Rwlock, id)
        })
        .ok_or(EAGAIN)?;
    #[allow(clippy::cast_possible_truncation, reason = "i < MAX")]
    let id = i as u32 + 1;
    r.state.store(0, Ordering::Relaxed);
    r.writer.store(0, Ordering::Relaxed);
    r.protocol.store(protocol, Ordering::Relaxed);
    r.name.store(u64::from_ne_bytes(name), Ordering::Relaxed);
    r.active.store(true, Ordering::Release);
    pins::publish(Kind::Rwlock, id);
    Ok(id)
}

/// The 8-byte attribute name of lock `id`.
#[must_use]
pub fn name(id: u32) -> Option<[u8; 8]> {
    slot(id)
        .filter(|r| r.active.load(Ordering::Acquire))
        .map(|r| r.name.load(Ordering::Relaxed).to_ne_bytes())
}

/// `sys_rwlock_destroy`: `EBUSY` while a reader or the writer holds it, a thread waits on it, or
/// a call is inside.
#[must_use]
pub fn destroy(id: u32) -> i32 {
    let _g = ADMIN.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(r) = slot(id).filter(|r| r.active.load(Ordering::Acquire)) else {
        return ESRCH;
    };
    // Holding the write bit through the close keeps a racing acquire out.
    if !r.try_write(u64::MAX) {
        return EBUSY;
    }
    let busy =
        r.parked.load(Ordering::SeqCst) != 0 || pins::close(Kind::Rwlock, id, Duration::ZERO) != 0;
    r.writer.store(0, Ordering::Relaxed);
    r.state.fetch_and(!WRITER, Ordering::SeqCst);
    if busy {
        r.wake_parked();
        return EBUSY;
    }
    r.active.store(false, Ordering::Release);
    OK
}

/// `sys_rwlock_rlock`: `EDEADLK` for the thread holding the write lock (it would wait on itself).
#[must_use]
pub fn rlock(id: u32, tid: u64, timeout_us: u64) -> i32 {
    pinned(id, |r| {
        if r.try_read() {
            return OK;
        }
        if r.state.load(Ordering::Relaxed) & WRITER != 0 && r.writer.load(Ordering::Relaxed) == tid
        {
            return EDEADLK;
        }
        if r.wait(false, deadline(timeout_us), || r.try_read()) {
            OK
        } else {
            ETIMEDOUT
        }
    })
}

/// `sys_rwlock_tryrlock`.
#[must_use]
pub fn tryrlock(id: u32) -> i32 {
    pinned(id, |r| if r.try_read() { OK } else { EBUSY })
}

/// `sys_rwlock_runlock`: `EPERM` with no read lock held.
#[must_use]
pub fn runlock(id: u32) -> i32 {
    pinned(id, |r| if r.drop_reader() { OK } else { EPERM })
}

/// `sys_rwlock_wlock`: `EDEADLK` for the thread already holding it.
#[must_use]
pub fn wlock(id: u32, tid: u64, timeout_us: u64) -> i32 {
    pinned(id, |r| {
        if r.try_write(tid) {
            return OK;
        }
        if r.writer.load(Ordering::Relaxed) == tid {
            return EDEADLK;
        }
        if r.wait(true, deadline(timeout_us), || r.try_write(tid)) {
            OK
        } else {
            ETIMEDOUT
        }
    })
}

/// `sys_rwlock_trywlock`.
#[must_use]
pub fn trywlock(id: u32, tid: u64) -> i32 {
    pinned(id, |r| {
        if r.try_write(tid) {
            OK
        } else if r.writer.load(Ordering::Relaxed) == tid {
            EDEADLK
        } else {
            EBUSY
        }
    })
}

/// `sys_rwlock_wunlock`: `EPERM` unless the caller holds the write lock.
#[must_use]
pub fn wunlock(id: u32, tid: u64) -> i32 {
    pinned(id, |r| {
        if r.state.load(Ordering::Relaxed) & WRITER == 0 || r.writer.load(Ordering::Relaxed) != tid
        {
            return EPERM;
        }
        r.writer.store(0, Ordering::Relaxed);
        r.state.fetch_and(!WRITER, Ordering::SeqCst);
        r.wake_parked();
        OK
    })
}

/// Parked threads (tests).
#[cfg(test)]
pub fn parked(id: u32) -> u32 {
    slot(id).map_or(0, |r| r.parked.load(Ordering::SeqCst))
}

pub mod ffi {
    //! The syscall handlers as `lv2_syscall_register` takes them.
    use super::super::cell::{Table, ret};
    use crate::hle::guest;
    use crate::ppu::context::PpuContext;

    /// `int64_t sys_rwlock_create(ppu_context*)`: r3 = id out (u32*), r4 = attribute
    /// (protocol @0, name\[8\] @0x18).
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_rwlock_create(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let (out, attr) = (c.arg32(0), c.arg32(1));
        let mut name = [0u8; 8];
        let protocol = if attr == 0 {
            0
        } else {
            name.copy_from_slice(&guest::read(attr + 0x18, 8));
            guest::r32(attr)
        };
        match super::create(protocol, name) {
            Ok(id) => {
                if out != 0 {
                    guest::w32(out, id);
                }
                0
            }
            Err(e) => ret(e),
        }
    }

    macro_rules! handler {
        ($(#[$doc:meta])* $name:ident, |$c:ident| $body:expr) => {
            $(#[$doc])*
            ///
            /// # Safety
            /// `ctx` is the calling thread's context.
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $name(ctx: *mut PpuContext) -> i64 {
                // SAFETY: the caller's contract.
                let $c = unsafe { &*ctx };
                ret($body)
            }
        };
    }

    handler!(
        /// `sys_rwlock_destroy`: r3 = id.
        sys_rwlock_destroy,
        |c| super::destroy(c.arg32(0))
    );
    handler!(
        /// `sys_rwlock_rlock`: r3 = id, r4 = timeout in us (0 forever).
        sys_rwlock_rlock,
        |c| super::rlock(c.arg32(0), c.thread_id, c.arg64(1))
    );
    handler!(
        /// `sys_rwlock_tryrlock`: r3 = id.
        sys_rwlock_tryrlock,
        |c| super::tryrlock(c.arg32(0))
    );
    handler!(
        /// `sys_rwlock_runlock`: r3 = id.
        sys_rwlock_runlock,
        |c| super::runlock(c.arg32(0))
    );
    handler!(
        /// `sys_rwlock_wlock`: r3 = id, r4 = timeout in us (0 forever).
        sys_rwlock_wlock,
        |c| super::wlock(c.arg32(0), c.thread_id, c.arg64(1))
    );
    handler!(
        /// `sys_rwlock_trywlock`: r3 = id.
        sys_rwlock_trywlock,
        |c| super::trywlock(c.arg32(0), c.thread_id)
    );
    handler!(
        /// `sys_rwlock_wunlock`: r3 = id.
        sys_rwlock_wunlock,
        |c| super::wunlock(c.arg32(0), c.thread_id)
    );

    /// `void sys_rwlock_init(lv2_syscall_table*)`: registers 120-125, 127 and 148.
    ///
    /// # Safety
    /// `tbl` is the dispatch table.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_rwlock_init(tbl: *mut Table) {
        // SAFETY: the caller's contract.
        let t = unsafe { &mut *tbl };
        t.set(120, sys_rwlock_create);
        t.set(121, sys_rwlock_destroy);
        t.set(122, sys_rwlock_rlock);
        t.set(123, sys_rwlock_tryrlock);
        t.set(124, sys_rwlock_runlock);
        t.set(125, sys_rwlock_wlock);
        t.set(148, sys_rwlock_trywlock);
        t.set(127, sys_rwlock_wunlock);
    }
}
