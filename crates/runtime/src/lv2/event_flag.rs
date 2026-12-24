//! lv2 event flags (syscalls 82-87, 118, 132 and 139), ported from
//! `runtime/syscalls/sys_event.c`.
//!
//! A flag is a 64-bit pattern under its own lock. As in lv2, a set decides the waits it meets
//! there and then, and clears the bits they take, before anyone else sees the pattern: a clear,
//! a cancel or another set right behind it can't take back a wake that was already due, and two
//! waiters never take the same bits.

use std::sync::{Condvar, Mutex as HostMutex, MutexGuard, PoisonError};

use super::cell::{EAGAIN, EBUSY, ECANCELED, ESRCH, ETIMEDOUT, OK, deadline};
use super::event_queue::park;

/// Flags alive at once.
pub const MAX: usize = 256;

const WAIT_AND: u32 = 0x01;
const WAIT_CLEAR: u32 = 0x10;
const WAIT_CLEAR_ALL: u32 = 0x20;

/// A thread in [`wait`], in the order they came.
struct Waiter {
    ticket: u64,
    bits: u64,
    mode: u32,
    /// The wait's result, once a set or a cancel has decided it.
    done: Option<(i32, u64)>,
}

struct State {
    live: bool,
    pattern: u64,
    tickets: u64,
    waiting: Vec<Waiter>,
}

struct Flag {
    state: HostMutex<State>,
    changed: Condvar,
}

static TABLE: [Flag; MAX] = [const {
    Flag {
        state: HostMutex::new(State {
            live: false,
            pattern: 0,
            tickets: 0,
            waiting: Vec::new(),
        }),
        changed: Condvar::new(),
    }
}; MAX];

fn lock(f: &'static Flag) -> MutexGuard<'static, State> {
    f.state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The live flag `id`, locked.
fn live(id: u32) -> Option<(&'static Flag, MutexGuard<'static, State>)> {
    let f = TABLE.get(usize::try_from(id).ok()?.checked_sub(1)?)?;
    let s = lock(f);
    s.live.then_some((f, s))
}

/// If `pattern` has the `bits` that `mode` asks for: what it was, after clearing what `mode`
/// says. No bits at all are always there.
const fn take(pattern: &mut u64, bits: u64, mode: u32) -> Option<u64> {
    let hit = *pattern & bits;
    let met = if mode & WAIT_AND != 0 {
        hit == bits
    } else {
        hit != 0 || bits == 0
    };
    if !met {
        return None;
    }
    let was = *pattern;
    if mode & WAIT_CLEAR != 0 {
        *pattern &= !bits;
    } else if mode & WAIT_CLEAR_ALL != 0 {
        *pattern = 0;
    }
    Some(was)
}

impl State {
    /// The waits nothing has decided yet.
    fn blocked(&mut self) -> impl Iterator<Item = &mut Waiter> {
        self.waiting.iter_mut().filter(|w| w.done.is_none())
    }

    /// Decides every wait that the pattern now meets; true if there was one.
    fn settle(&mut self) -> bool {
        let mut pattern = self.pattern;
        let mut any = false;
        for w in self.blocked() {
            if let Some(was) = take(&mut pattern, w.bits, w.mode) {
                w.done = Some((OK, was));
                any = true;
            }
        }
        self.pattern = pattern;
        any
    }
}

/// `sys_event_flag_create`.
///
/// # Errors
/// `EAGAIN` when all [`MAX`] are in use.
pub fn create(pattern: u64) -> Result<u32, i32> {
    for (id, f) in (1..).zip(&TABLE) {
        let mut s = lock(f);
        if !s.live {
            s.live = true;
            s.pattern = pattern;
            return Ok(id);
        }
    }
    Err(EAGAIN)
}

/// `sys_event_flag_destroy`: `EBUSY` while threads wait on it.
#[must_use]
pub fn destroy(id: u32) -> i32 {
    let Some((_, mut s)) = live(id) else {
        return ESRCH;
    };
    if s.blocked().next().is_some() {
        return EBUSY;
    }
    s.live = false;
    OK
}

/// `sys_event_flag_wait`: waits up to `timeout_us` (0 forever) for `bits`. The result and the
/// pattern it leaves for the caller (`None` when there is no such flag).
#[must_use]
pub fn wait(id: u32, bits: u64, mode: u32, timeout_us: u64) -> (i32, Option<u64>) {
    let Some((f, mut s)) = live(id) else {
        return (ESRCH, None);
    };
    if let Some(p) = take(&mut s.pattern, bits, mode) {
        return (OK, Some(p));
    }
    let end = deadline(timeout_us);
    // A host wait on Windows is good to a scheduler tick, so a shorter timeout is polled.
    let poll = cfg!(windows) && (1..1000).contains(&timeout_us);
    let ticket = s.tickets;
    s.tickets += 1;
    s.waiting.push(Waiter {
        ticket,
        bits,
        mode,
        done: None,
    });
    loop {
        let expired;
        if poll {
            drop(s);
            crate::platform::yield_now();
            s = lock(f);
            expired = end.is_some_and(|e| e.left().is_none());
        } else {
            (s, expired) = park(&f.changed, s, end);
        }
        // Always there: only this thread takes it out.
        let Some(i) = s.waiting.iter().position(|w| w.ticket == ticket) else {
            return (ESRCH, None);
        };
        let done = s.waiting[i].done;
        if done.is_some() || expired {
            s.waiting.remove(i);
            let (r, pattern) = done.unwrap_or((ETIMEDOUT, s.pattern));
            return (r, Some(pattern));
        }
    }
}

/// `sys_event_flag_trywait`: as [`wait`], but `EBUSY` where that would wait.
#[must_use]
pub fn trywait(id: u32, bits: u64, mode: u32) -> (i32, Option<u64>) {
    let Some((_, mut s)) = live(id) else {
        return (ESRCH, None);
    };
    take(&mut s.pattern, bits, mode).map_or_else(|| (EBUSY, Some(s.pattern)), |p| (OK, Some(p)))
}

/// `sys_event_flag_set`: adds `bits`.
#[must_use]
pub fn set(id: u32, bits: u64) -> i32 {
    let Some((f, mut s)) = live(id) else {
        return ESRCH;
    };
    s.pattern |= bits;
    let settled = s.settle();
    drop(s);
    if settled {
        f.changed.notify_all();
    }
    OK
}

/// `sys_event_flag_clear`: keeps only `mask`.
#[must_use]
pub fn clear(id: u32, mask: u64) -> i32 {
    live(id).map_or(ESRCH, |(_, mut s)| {
        s.pattern &= mask;
        OK
    })
}

/// `sys_event_flag_cancel`: returns every thread still waiting `ECANCELED`, and how many there
/// were.
///
/// # Errors
/// `ESRCH` for no such flag.
pub fn cancel(id: u32) -> Result<u32, i32> {
    let (f, mut s) = live(id).ok_or(ESRCH)?;
    let pattern = s.pattern;
    let mut n = 0;
    for w in s.blocked() {
        w.done = Some((ECANCELED, pattern));
        n += 1;
    }
    drop(s);
    f.changed.notify_all();
    Ok(n)
}

/// `sys_event_flag_get`.
///
/// # Errors
/// `ESRCH` for no such flag.
pub fn get(id: u32) -> Result<u64, i32> {
    live(id).map(|(_, s)| s.pattern).ok_or(ESRCH)
}

/// Parked waiters (tests).
#[cfg(test)]
pub fn waiters(id: u32) -> usize {
    live(id).map_or(0, |(_, mut s)| s.blocked().count())
}

pub mod ffi {
    //! The syscall handlers as `lv2_syscall_register` takes them.
    use std::sync::atomic::AtomicU32;

    use super::super::cell::{ESRCH, first, ret};
    use crate::hle::guest;
    use crate::ppu::context::PpuContext;

    /// Writes a big-endian `u64`.
    pub(crate) fn w64(ea: u32, v: u64) {
        #[allow(clippy::cast_possible_truncation, reason = "the two halves")]
        let (hi, lo) = ((v >> 32) as u32, v as u32);
        guest::w32(ea, hi);
        guest::w32(ea.wrapping_add(4), lo);
    }

    /// `sys_event_flag_attribute_t`: protocol, pshared, ipc_key u64 @0x08, flags s32 @0x10, type
    /// s32 @0x14, name[8] @0x18.
    fn attribute(ea: u32) -> (u32, String) {
        if ea == 0 {
            return (0, String::new());
        }
        let name = guest::read(ea.wrapping_add(0x18), 8);
        let name = name.iter().take_while(|&&b| b != 0).map(|&b| {
            if b.is_ascii_graphic() || b == b' ' {
                char::from(b)
            } else {
                '.'
            }
        });
        (guest::r32(ea.wrapping_add(0x14)), name.collect())
    }

    fn create(out: u32, attr: u32, pattern: u64) -> i64 {
        match super::create(pattern) {
            Ok(id) => {
                if out != 0 {
                    guest::w32(out, id);
                }
                let (kind, name) = attribute(attr);
                eprintln!(
                    "[evt] flag_create id={id} name=\"{name}\" init=0x{pattern:X} type=0x{kind:X}"
                );
                0
            }
            Err(e) => ret(e),
        }
    }

    /// `int64_t sys_event_flag_create(ppu_context*)`: r3 = id out (u32*), r4 = attribute, r5 =
    /// initial pattern.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_flag_create(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        create(c.arg32(0), c.arg32(1), c.arg64(2))
    }

    /// `int64_t sys_event_flag_create_host(uint32_t id_out, uint64_t init)`: a flag the runtime
    /// makes for a guest object, its id stored at guest address `id_out`.
    #[unsafe(no_mangle)]
    pub extern "C" fn sys_event_flag_create_host(id_out: u32, init: u64) -> i64 {
        create(id_out, 0, init)
    }

    /// `int64_t sys_event_flag_destroy(ppu_context*)`: r3 = id.
    ///
    /// # Safety
    /// As [`sys_event_flag_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_flag_destroy(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        ret(super::destroy(unsafe { &*ctx }.arg32(0)))
    }

    fn finish(out: u32, (r, pattern): (i32, Option<u64>)) -> i64 {
        if let Some(p) = pattern.filter(|_| out != 0) {
            w64(out, p);
        }
        ret(r)
    }

    /// `int64_t sys_event_flag_wait(ppu_context*)`: r3 = id, r4 = bits, r5 = mode, r6 = pattern
    /// out (u64*), r7 = timeout in us (0 forever).
    ///
    /// # Safety
    /// As [`sys_event_flag_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_flag_wait(ctx: *mut PpuContext) -> i64 {
        static N: AtomicU32 = AtomicU32::new(0);
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let (id, bits, mode, timeout_us) = (c.arg32(0), c.arg64(1), c.arg32(2), c.arg64(4));
        if first(&N, 40) {
            eprintln!(
                "[WAIT] event_flag_wait(flag={id} bits=0x{bits:X} mode=0x{mode:X} timeout={timeout_us})"
            );
        }
        let r = super::wait(id, bits, mode, timeout_us);
        if r.0 == ESRCH {
            // Titles spin on a flag another thread has yet to create: let it run.
            crate::platform::yield_now();
        }
        finish(c.arg32(3), r)
    }

    /// `int64_t sys_event_flag_trywait(ppu_context*)`: r3 = id, r4 = bits, r5 = mode, r6 =
    /// pattern out (u64*).
    ///
    /// # Safety
    /// As [`sys_event_flag_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_flag_trywait(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        finish(
            c.arg32(3),
            super::trywait(c.arg32(0), c.arg64(1), c.arg32(2)),
        )
    }

    /// `int64_t sys_event_flag_set(ppu_context*)`: r3 = id, r4 = bits.
    ///
    /// # Safety
    /// As [`sys_event_flag_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_flag_set(ctx: *mut PpuContext) -> i64 {
        static N: AtomicU32 = AtomicU32::new(0);
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let (id, bits) = (c.arg32(0), c.arg64(1));
        if first(&N, 200) {
            eprintln!("[evt] flag_set(flag={id} bits=0x{bits:X})");
        }
        ret(super::set(id, bits))
    }

    /// `int64_t sys_event_flag_clear(ppu_context*)`: r3 = id, r4 = the bits to keep.
    ///
    /// # Safety
    /// As [`sys_event_flag_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_flag_clear(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        ret(super::clear(c.arg32(0), c.arg64(1)))
    }

    /// `int64_t sys_event_flag_cancel(ppu_context*)`: r3 = id, r4 = waiter count out (u32*).
    ///
    /// # Safety
    /// As [`sys_event_flag_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_flag_cancel(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        match super::cancel(c.arg32(0)) {
            Ok(n) => {
                if c.arg32(1) != 0 {
                    guest::w32(c.arg32(1), n);
                }
                0
            }
            Err(e) => ret(e),
        }
    }

    /// `int64_t sys_event_flag_get(ppu_context*)`: r3 = id, r4 = pattern out (u64*).
    ///
    /// # Safety
    /// As [`sys_event_flag_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_flag_get(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        match super::get(c.arg32(0)) {
            Ok(p) => finish(c.arg32(1), (0, Some(p))),
            Err(e) => ret(e),
        }
    }

    /// `YDKJ_CRI_WAKE`'s probe, for `spu_workload.c` until that is Rust: sets every bit of every
    /// flag.
    #[unsafe(no_mangle)]
    pub extern "C" fn ydkj_wake_all_event_flags() {
        for (id, _) in (1..).zip(&super::TABLE) {
            let _ = super::set(id, u64::MAX);
        }
    }
}
