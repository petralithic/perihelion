//! lv2 kernel condition variables (syscalls 105-110), ported from `runtime/syscalls/sys_cond.c`.
//!
//! A waiter commits a record before it releases the guest mutex, and a signal marks the oldest
//! unmarked record: a signal sent between the wait's entry and its parking is kept, a later
//! waiter cannot take an earlier one's wakeup, and a host wakeup that marked nothing (spurious,
//! or for another waiter) sends the thread back to sleep. Signals never need the guest mutex, but
//! they pass it on: the picked thread owns it from the signal on if it is free, else it is the
//! next owner ([`mutex::Mutex::bequeath`]).
//!
//! Lock order is condition, then the mutex's parking lock (inside [`super::mutex`]); nothing
//! takes a condition while parked on a mutex.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex as HostMutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use super::cell::{EAGAIN, EBUSY, EPERM, ESRCH, ETIMEDOUT, OK};
use super::mutex;
use crate::clock::Deadline;

/// Condition variables alive at once.
pub const MAX: usize = 8192;

/// A thread in `sys_cond_wait`.
struct Waiter {
    ticket: u64,
    tid: u64,
    mutex: &'static mutex::Mutex,
    /// A signal picked it, and gave it the mutex.
    picked: bool,
}

impl Waiter {
    fn pick(&mut self) {
        self.picked = true;
        self.mutex.bequeath(self.tid);
    }
}

struct State {
    active: bool,
    mutex_id: u32,
    name: [u8; 8],
    /// In arrival order.
    waiters: VecDeque<Waiter>,
    next: u64,
}

struct Cond {
    state: HostMutex<State>,
    wake: Condvar,
}

impl State {
    const fn new() -> Self {
        Self {
            active: false,
            mutex_id: 0,
            name: [0; 8],
            waiters: VecDeque::new(),
            next: 0,
        }
    }
}

static TABLE: [Cond; MAX] = [const {
    Cond {
        state: HostMutex::new(State::new()),
        wake: Condvar::new(),
    }
}; MAX];

fn slot(id: u32) -> Option<&'static Cond> {
    TABLE.get(usize::try_from(id).ok()?.checked_sub(1)?)
}

fn locked(c: &Cond) -> MutexGuard<'_, State> {
    c.state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The live condition `id`, locked.
fn live(id: u32) -> Option<(&'static Cond, MutexGuard<'static, State>)> {
    let c = slot(id)?;
    let s = locked(c);
    s.active.then_some((c, s))
}

/// `sys_cond_create`: a condition on mutex `mutex_id`, by id.
///
/// # Errors
/// `ESRCH` for a mutex that does not exist, `EAGAIN` when all [`MAX`] are in use.
pub fn create(mutex_id: u32, name: [u8; 8]) -> Result<u32, i32> {
    if mutex::get(mutex_id).is_none() {
        return Err(ESRCH);
    }
    for (i, c) in TABLE.iter().enumerate() {
        let mut s = locked(c);
        if s.active {
            continue;
        }
        s.active = true;
        s.mutex_id = mutex_id;
        s.name = name;
        s.waiters.clear();
        drop(s);
        #[allow(clippy::cast_possible_truncation, reason = "i < MAX")]
        return Ok(i as u32 + 1);
    }
    Err(EAGAIN)
}

/// The 8-byte attribute name of live condition `id`.
#[must_use]
pub fn name(id: u32) -> Option<[u8; 8]> {
    live(id).map(|(_, s)| s.name)
}

/// `sys_cond_destroy`: `EBUSY` while anything waits on it.
#[must_use]
pub fn destroy(id: u32) -> i32 {
    let Some((_, mut s)) = live(id) else {
        return ESRCH;
    };
    if !s.waiters.is_empty() {
        return EBUSY;
    }
    s.active = false;
    OK
}

/// `sys_cond_wait`: releases the caller's mutex (at any depth), waits for a signal or
/// `timeout_us` (0 forever), and takes the mutex back at the same depth.
#[must_use]
pub fn wait(id: u32, tid: u64, timeout_us: u64) -> i32 {
    let Some((c, mut s)) = live(id) else {
        return ESRCH;
    };
    let Some(m) = mutex::get(s.mutex_id) else {
        return ESRCH;
    };
    if m.owner() != tid || tid == 0 {
        return EPERM;
    }
    let ticket = s.next;
    s.next += 1;
    s.waiters.push_back(Waiter {
        ticket,
        tid,
        mutex: m,
        picked: false,
    });
    let depth = m.release_all();
    let deadline = (timeout_us != 0)
        .then(|| Deadline::after(Duration::from_micros(timeout_us.min((1 << 48) - 1))))
        .flatten();
    let picked = |s: &State| s.waiters.iter().any(|w| w.ticket == ticket && w.picked);
    let mut result = OK;
    while !picked(&s) {
        match deadline {
            None => s = c.wake.wait(s).unwrap_or_else(PoisonError::into_inner),
            Some(d) => {
                let Some(left) = d.left() else {
                    result = ETIMEDOUT;
                    break;
                };
                s = c
                    .wake
                    .wait_timeout(s, left)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
        }
    }
    s.waiters.retain(|w| w.ticket != ticket);
    drop(s);
    if result == OK {
        m.inherit(tid, depth);
    } else {
        m.reacquire(tid, depth);
    }
    result
}

/// `sys_cond_signal` (one waiter) and `sys_cond_signal_all`.
#[must_use]
pub fn signal(id: u32, all: bool) -> i32 {
    let Some((c, mut s)) = live(id) else {
        return ESRCH;
    };
    let mut any = false;
    for w in s.waiters.iter_mut().filter(|w| !w.picked) {
        w.pick();
        any = true;
        if !all {
            break;
        }
    }
    // Wake every parked waiter: only the picked ones return, and waking one arbitrary host
    // thread could leave the picked one asleep. After unlocking, so they don't wake into it.
    drop(s);
    if any {
        c.wake.notify_all();
    }
    OK
}

/// `sys_cond_signal_to`: `EPERM` unless thread `tid` waits there.
#[must_use]
pub fn signal_to(id: u32, tid: u64) -> i32 {
    let Some((c, mut s)) = live(id) else {
        return ESRCH;
    };
    let waiter = s.waiters.iter_mut().find(|w| w.tid == tid && !w.picked);
    let Some(w) = waiter else { return EPERM };
    w.pick();
    drop(s);
    c.wake.notify_all();
    OK
}

/// Wakes every host waiter without picking any (tests: a spurious wakeup).
#[cfg(test)]
pub fn wake_spuriously(id: u32) {
    if let Some(c) = slot(id) {
        let _s = locked(c);
        c.wake.notify_all();
    }
}

/// `PS3_COND_PEEK=<hex ea>`: log the big-endian word there at every wait.
fn peek() -> Option<u32> {
    static AT: OnceLock<Option<u32>> = OnceLock::new();
    *AT.get_or_init(|| {
        std::env::var("PS3_COND_PEEK")
            .ok()
            .and_then(|v| u32::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok())
            .filter(|&a| a != 0)
    })
}

/// `PS3_SYNCLOG` (or `YDKJ_SYNCLOG`): log every create.
fn synclog() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("PS3_SYNCLOG")
            .or_else(|| std::env::var_os("YDKJ_SYNCLOG"))
            .is_some()
    })
}

pub mod ffi {
    //! The syscall handlers as `lv2_syscall_register` takes them.
    use super::super::cell::{Table, ret};
    use crate::hle::guest;
    use crate::ppu::context::PpuContext;

    /// `int64_t sys_cond_create(ppu_context*)`: r3 = id out (u32*), r4 = mutex id, r5 = attribute.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_cond_create(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let (out, mid, attr) = (c.arg32(0), c.arg32(1), c.arg32(2));
        let mut name = [0u8; 8];
        if attr != 0 {
            // sys_cond_attribute_t: pshared, flags, ipc_key u64 @0x08, name[8] @0x10.
            name.copy_from_slice(&guest::read(attr + 0x10, 8));
        }
        match super::create(mid, name) {
            Ok(id) => {
                if out != 0 {
                    guest::w32(out, id);
                }
                if super::synclog() {
                    let n = String::from_utf8_lossy(name.split(|&b| b == 0).next().unwrap_or(&[]))
                        .into_owned();
                    #[allow(clippy::cast_possible_truncation, reason = "a 32-bit guest address")]
                    let lr = c.lr as u32;
                    eprintln!(
                        "[SYNC] cond_create id={id} name='{n}' mutex={mid} id_at=0x{out:08X} lr=0x{lr:08X}"
                    );
                }
                0
            }
            Err(e) => ret(e),
        }
    }

    /// `int64_t sys_cond_destroy(ppu_context*)`: r3 = id.
    ///
    /// # Safety
    /// As [`sys_cond_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_cond_destroy(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        ret(super::destroy(unsafe { &*ctx }.arg32(0)))
    }

    /// `int64_t sys_cond_wait(ppu_context*)`: r3 = id, r4 = timeout in us (0 forever).
    ///
    /// # Safety
    /// As [`sys_cond_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_cond_wait(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        if let Some(ea) = super::peek() {
            let v = guest::r32(ea);
            eprintln!(
                "[PEEK] [0x{ea:08X}]={v} (0x{v:08X}) at cond_wait(cond={})",
                c.arg32(0)
            );
        }
        ret(super::wait(c.arg32(0), c.thread_id, c.arg64(1)))
    }

    /// `int64_t sys_cond_signal(ppu_context*)`: r3 = id.
    ///
    /// # Safety
    /// As [`sys_cond_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_cond_signal(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        ret(super::signal(unsafe { &*ctx }.arg32(0), false))
    }

    /// `int64_t sys_cond_signal_all(ppu_context*)`: r3 = id.
    ///
    /// # Safety
    /// As [`sys_cond_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_cond_signal_all(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        ret(super::signal(unsafe { &*ctx }.arg32(0), true))
    }

    /// `int64_t sys_cond_signal_to(ppu_context*)`: r3 = id, r4 = thread.
    ///
    /// # Safety
    /// As [`sys_cond_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_cond_signal_to(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        ret(super::signal_to(c.arg32(0), c.arg64(1)))
    }

    /// `void sys_cond_init(lv2_syscall_table*)`: registers 105-110.
    ///
    /// # Safety
    /// `tbl` is the dispatch table.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_cond_init(tbl: *mut Table) {
        // SAFETY: the caller's contract.
        let t = unsafe { &mut *tbl };
        t.set(105, sys_cond_create);
        t.set(106, sys_cond_destroy);
        t.set(107, sys_cond_wait);
        t.set(108, sys_cond_signal);
        t.set(109, sys_cond_signal_all);
        t.set(110, sys_cond_signal_to);
    }
}
