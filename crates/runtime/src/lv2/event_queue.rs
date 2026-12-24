//! lv2 event queues (syscalls 128-131 and 133), ported from `runtime/syscalls/sys_event.c`.
//!
//! A queue is a ring of events under its own lock, with a condition variable for its receivers.
//! Nothing outlives that lock: every destroy moves the slot to its next *generation*, so a
//! receiver that wakes up in a destroyed queue (or in the queue that took its slot) sees that its
//! own is gone and returns `ECANCELED`, and a port or timer that remembers the generation it was
//! connected to can never deliver into a later queue. So calls need no pin, and a destroy waits
//! for nobody.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex as HostMutex, MutexGuard, PoisonError};

use super::cell::{EAGAIN, EBUSY, ECANCELED, ESRCH, ETIMEDOUT, OK, deadline};
use crate::clock::Deadline;

/// Queues alive at once.
pub const MAX: usize = 128;
/// The most events a queue holds.
pub const DEPTH: usize = 127;

/// `sys_event_t`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Event {
    pub source: u64,
    pub data: [u64; 3],
}

/// Why an event was not queued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// The queue holds as many events as it can.
    Full,
    /// No such queue.
    Gone,
}

struct State {
    live: bool,
    /// Counts the slot's destroys.
    generation: u32,
    /// Its producer is gone (SPURS finalize): receives that find it empty fail rather than wait.
    cancelled: bool,
    capacity: usize,
    /// Receivers parked in this generation.
    waiters: u32,
    events: VecDeque<Event>,
}

struct Queue {
    state: HostMutex<State>,
    not_empty: Condvar,
}

impl Queue {
    const fn new() -> Self {
        Self {
            state: HostMutex::new(State {
                live: false,
                generation: 0,
                cancelled: false,
                capacity: 0,
                waiters: 0,
                events: VecDeque::new(),
            }),
            not_empty: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

static TABLE: [Queue; MAX] = [const { Queue::new() }; MAX];
/// Each live queue's IPC key (0: none), apart from the queues so that a lookup, which the audio
/// thread makes every block, reads one small array and takes no lock.
static KEYS: [AtomicU64; MAX] = [const { AtomicU64::new(0) }; MAX];

fn index(id: u32) -> Option<usize> {
    usize::try_from(id)
        .ok()?
        .checked_sub(1)
        .filter(|&i| i < MAX)
}

/// The live queue `id`, locked.
fn live(id: u32) -> Option<(&'static Queue, MutexGuard<'static, State>)> {
    let q = &TABLE[index(id)?];
    let s = q.lock();
    s.live.then_some((q, s))
}

/// `sys_event_queue_create`: a queue of `size` events ([`DEPTH`] for a size out of range).
///
/// # Errors
/// `EAGAIN` when all [`MAX`] are in use.
pub fn create(key: u64, size: i32) -> Result<u32, i32> {
    let capacity = usize::try_from(size)
        .ok()
        .filter(|s| (1..=DEPTH).contains(s))
        .unwrap_or(DEPTH);
    for (id, (q, k)) in (1..).zip(TABLE.iter().zip(&KEYS)) {
        let mut s = q.lock();
        if s.live {
            continue;
        }
        s.live = true;
        s.cancelled = false;
        s.capacity = capacity;
        s.waiters = 0;
        s.events = VecDeque::with_capacity(capacity);
        k.store(key, Ordering::Relaxed);
        return Ok(id);
    }
    Err(EAGAIN)
}

/// `sys_event_queue_destroy`: `EBUSY` while receivers wait, unless `force`, which returns every
/// one of them `ECANCELED`.
#[must_use]
pub fn destroy(id: u32, force: bool) -> i32 {
    let Some((q, mut s)) = live(id) else {
        return ESRCH;
    };
    if s.waiters > 0 && !force {
        return EBUSY;
    }
    KEYS[id as usize - 1].store(0, Ordering::Relaxed);
    s.live = false;
    s.generation = s.generation.wrapping_add(1);
    s.events = VecDeque::new();
    drop(s);
    q.not_empty.notify_all();
    OK
}

/// `sys_event_queue_receive`: the oldest event, waiting up to `timeout_us` (0 forever).
///
/// # Errors
/// `ESRCH` for no such queue, `ETIMEDOUT`, and `ECANCELED` when the queue is force-destroyed
/// under the wait or has no producer left.
pub fn receive(id: u32, timeout_us: u64) -> Result<Event, i32> {
    let (q, mut s) = live(id).ok_or(ESRCH)?;
    if let Some(e) = s.events.pop_front() {
        return Ok(e);
    }
    if s.cancelled {
        return Err(ECANCELED);
    }
    // A host wait on Windows is good to a scheduler tick, up to 15 ms, and a timeout below 1 ms
    // is a per-frame poll: answer it at once.
    if cfg!(windows) && (1..1000).contains(&timeout_us) {
        return Err(ETIMEDOUT);
    }
    let end = deadline(timeout_us);
    let generation = s.generation;
    s.waiters += 1;
    let r = loop {
        let expired;
        (s, expired) = park(&q.not_empty, s, end);
        if s.generation != generation {
            // Not our queue any more, nor its waiter count.
            return Err(ECANCELED);
        }
        if let Some(e) = s.events.pop_front() {
            break Ok(e);
        }
        if s.cancelled {
            break Err(ECANCELED);
        }
        if expired {
            break Err(ETIMEDOUT);
        }
    };
    s.waiters -= 1;
    r
}

/// Parks on `cv` until a wake or `end`; true once `end` has passed.
pub(super) fn park<'a, T>(
    cv: &Condvar,
    g: MutexGuard<'a, T>,
    end: Option<Deadline>,
) -> (MutexGuard<'a, T>, bool) {
    let Some(end) = end else {
        return (cv.wait(g).unwrap_or_else(PoisonError::into_inner), false);
    };
    let Some(left) = end.left() else {
        return (g, true);
    };
    let g = cv
        .wait_timeout(g, left)
        .unwrap_or_else(PoisonError::into_inner)
        .0;
    (g, end.left().is_none())
}

/// `sys_event_queue_tryreceive`: up to `max` events, without waiting.
///
/// # Errors
/// `ESRCH` for no such queue.
pub fn try_receive(id: u32, max: usize) -> Result<Vec<Event>, i32> {
    let (_, mut s) = live(id).ok_or(ESRCH)?;
    let n = max.min(s.events.len());
    Ok(s.events.drain(..n).collect())
}

/// `sys_event_queue_drain`: drops every queued event.
#[must_use]
pub fn drain(id: u32) -> i32 {
    live(id).map_or(ESRCH, |(_, mut s)| {
        s.events.clear();
        OK
    })
}

/// The generation of live queue `id`, for [`push_to`].
#[must_use]
pub fn generation(id: u32) -> Option<u32> {
    live(id).map(|(_, s)| s.generation)
}

fn deliver(q: &Queue, mut s: MutexGuard<'_, State>, e: Event) -> Result<(), Refused> {
    if s.events.len() >= s.capacity {
        return Err(Refused::Full);
    }
    s.events.push_back(e);
    let waiting = s.waiters > 0;
    // Notified after unlocking, so that the receiver does not wake into the held lock.
    drop(s);
    if waiting {
        q.not_empty.notify_one();
    }
    Ok(())
}

/// Queues `e` on queue `id`.
///
/// # Errors
/// [`Refused`].
pub fn push(id: u32, e: Event) -> Result<(), Refused> {
    let (q, s) = live(id).ok_or(Refused::Gone)?;
    deliver(q, s, e)
}

/// Queues `e` on queue `id` if it is still the one of `generation`.
///
/// # Errors
/// [`Refused`]; `Gone` too when another queue has the id now.
pub fn push_to(id: u32, generation: u32, e: Event) -> Result<(), Refused> {
    let (q, s) = live(id)
        .filter(|(_, s)| s.generation == generation)
        .ok_or(Refused::Gone)?;
    deliver(q, s, e)
}

/// The live queue with IPC key `key` (never 0).
#[must_use]
pub fn find(key: u64) -> Option<u32> {
    if key == 0 {
        return None;
    }
    // Relaxed: whoever uses the id takes the queue's lock, which checks that it is live.
    let i = KEYS.iter().position(|k| k.load(Ordering::Relaxed) == key)?;
    u32::try_from(i + 1).ok()
}

/// Marks queue `id` as having no producer left and releases its receivers, or (`false`) as having
/// one again. True if that changed anything.
pub fn set_cancelled(id: u32, cancelled: bool) -> bool {
    let Some((q, mut s)) = live(id) else {
        return false;
    };
    let changed = std::mem::replace(&mut s.cancelled, cancelled) != cancelled;
    drop(s);
    if cancelled {
        q.not_empty.notify_all();
    }
    changed
}

/// Each live queue's id and unread events (`PS3_EVQSTAT`).
fn pending() -> impl Iterator<Item = (u32, usize)> {
    (1..).zip(&TABLE).filter_map(|(id, q)| {
        let s = q.lock();
        s.live.then(|| (id, s.events.len()))
    })
}

/// Parked receivers (tests).
#[cfg(test)]
pub fn waiters(id: u32) -> u32 {
    live(id).map_or(0, |(_, s)| s.waiters)
}

/// Wakes every receiver with nothing queued (tests: a spurious wakeup).
#[cfg(test)]
pub fn wake_spuriously(id: u32) {
    if let Some((q, _s)) = live(id) {
        q.not_empty.notify_all();
    }
}

/// `EVT_PUSHLOG=<queue>`: the first 200 events pushed to that queue. `PS3_EVQSTAT=<n>`: every n
/// pushes, each queue's push count and unread events. In a deadlock, unread events mean a
/// receiver that does not wake, none that nothing produced the event.
fn note_push(id: u32, e: &Event) {
    use super::cell::{env_num, first};
    use std::sync::OnceLock;
    use std::sync::atomic::AtomicU32;
    static LOG: OnceLock<u32> = OnceLock::new();
    static LOGGED: AtomicU32 = AtomicU32::new(0);
    static STAT: OnceLock<u32> = OnceLock::new();
    static TOTAL: AtomicU64 = AtomicU64::new(0);
    static PUSHED: [AtomicU64; MAX] = [const { AtomicU64::new(0) }; MAX];

    let log = env_num(&LOG, "EVT_PUSHLOG");
    if log != 0 && log == id && first(&LOGGED, 200) {
        let [a, b, c] = e.data;
        eprintln!(
            "[evt-push] q={id} src=0x{:X} d=0x{a:X}/0x{b:X}/0x{c:X}",
            e.source
        );
    }
    let every = u64::from(env_num(&STAT, "PS3_EVQSTAT"));
    if every == 0 {
        return;
    }
    if let Some(i) = index(id) {
        PUSHED[i].fetch_add(1, Ordering::Relaxed);
    }
    let n = TOTAL.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_multiple_of(every) {
        let queues: String = pending()
            .map(|(id, left)| {
                let pushed = PUSHED[id as usize - 1].load(Ordering::Relaxed);
                format!(" q{id}[pushed={pushed} pending={left}]")
            })
            .collect();
        eprintln!("[evqstat] {n} pushes;{queues}");
    }
}

pub mod ffi {
    //! The syscall handlers, and the calls the C libraries make on queues.
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::super::cell::{
        ECANCELED, EINVAL, ESRCH, Table, env_num, env_on, first, ret, verbose,
    };
    use super::{Event, Refused};
    use crate::hle::guest;
    use crate::ppu::context::PpuContext;

    /// `SYS_EVENT_QUEUE_DESTROY_FORCE`.
    const FORCE: i32 = 1;

    /// `int64_t sys_event_queue_create(ppu_context*)`: r3 = id out (u32*), r4 = attribute
    /// (protocol, type and name, none of which changes anything here), r5 = IPC key, r6 = size.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_queue_create(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        #[allow(clippy::cast_possible_truncation, reason = "an s32 argument")]
        let (key, size) = (c.arg64(2), c.gpr[6] as i32);
        match super::create(key, size) {
            Ok(id) => {
                if c.arg32(0) != 0 {
                    guest::w32(c.arg32(0), id);
                }
                eprintln!("[evt] queue_create -> id={id} key=0x{key:X} size={size}");
                0
            }
            Err(e) => ret(e),
        }
    }

    /// `uint32_t sys_event_queue_create_direct(uint64_t key, int32_t size)`: a queue a library
    /// makes for the game (cellAudio's notify queue, the RSX interrupt's); 0 when none is free.
    #[unsafe(no_mangle)]
    pub extern "C" fn sys_event_queue_create_direct(key: u64, size: i32) -> u32 {
        let id = super::create(key, size).unwrap_or(0);
        eprintln!("[evt] queue_create_direct -> id={id} key=0x{key:X} size={size}");
        id
    }

    /// `int64_t sys_event_queue_destroy(ppu_context*)`: r3 = id, r4 = mode (0 or [`FORCE`]).
    ///
    /// # Safety
    /// As [`sys_event_queue_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_queue_destroy(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        #[allow(clippy::cast_possible_truncation, reason = "an s32 argument")]
        let mode = c.gpr[4] as i32;
        if super::index(c.arg32(0)).is_none() {
            return ret(ESRCH);
        }
        if mode != 0 && mode != FORCE {
            return ret(EINVAL);
        }
        ret(super::destroy(c.arg32(0), mode == FORCE))
    }

    /// `PS3_WAITBT`: the guest stack of each thread's first wait on each queue, and
    /// `WAITBT_EVERY=<n>` of every nth, whose last dump says where a stopped title is parked.
    fn wait_stack(ctx: *mut PpuContext, tid: u64, id: u32) {
        static ONCE: OnceLock<bool> = OnceLock::new();
        static EVERY: OnceLock<u32> = OnceLock::new();
        static WAITS: [AtomicU32; 64] = [const { AtomicU32::new(0) }; 64];
        let (once, every) = (env_on(&ONCE, "PS3_WAITBT"), env_num(&EVERY, "WAITBT_EVERY"));
        if !once && every == 0 {
            return;
        }
        let n =
            WAITS[((tid & 7) << 3) as usize | (id & 7) as usize].fetch_add(1, Ordering::Relaxed);
        if (once && n == 0) || (every != 0 && n.is_multiple_of(every)) {
            super::super::event_port::ffi::dump_stack(ctx, &format!("wait#{n} tid={tid} q={id}"));
        }
    }

    /// `PS3_EVT_RECV=<queue>|all`: the first 64 events received from that queue (1 without it).
    fn note_receive(tid: u64, id: u32, e: &Event) {
        static WHICH: OnceLock<Option<u32>> = OnceLock::new();
        static N: AtomicU32 = AtomicU32::new(0);
        let which = *WHICH.get_or_init(|| match std::env::var("PS3_EVT_RECV").as_deref() {
            Ok("all") => None,
            Ok(v) => Some(v.trim().parse().unwrap_or(0)),
            Err(_) => Some(1),
        });
        if which.is_none_or(|q| q == id) && first(&N, 64) {
            let [a, b, c] = e.data;
            eprintln!(
                "[evt] q={id} receive RETURNED to tid={tid}: src=0x{:X} d1=0x{a:X} d2=0x{b:X} d3=0x{c:X}",
                e.source
            );
        }
    }

    fn write_event(ea: u32, e: &Event) {
        for (i, v) in (0u32..).zip([e.source, e.data[0], e.data[1], e.data[2]]) {
            super::super::event_flag::ffi::w64(ea.wrapping_add(i * 8), v);
        }
    }

    /// `int64_t sys_event_queue_receive(ppu_context*)`: r3 = id, r4 = event out, r5 = timeout in
    /// us (0 forever). The event comes back in r4..r7, as lv2 returns it, and at r4's address.
    ///
    /// # Safety
    /// As [`sys_event_queue_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_queue_receive(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let (id, out, timeout_us, tid) = (c.arg32(0), c.arg32(1), c.arg64(2), c.thread_id);
        if verbose() {
            #[allow(clippy::cast_possible_truncation, reason = "32-bit guest addresses")]
            let (cia, lr) = (c.cia as u32, c.lr as u32);
            eprintln!(
                "[WAIT] event_queue_receive(q={id} timeout={timeout_us}) tid={tid} cia=0x{cia:08X} lr=0x{lr:08X}"
            );
        }
        wait_stack(ctx, tid, id);
        if timeout_us == 0 && super::super::event_port::ffi::interpreted_workers() {
            // The interpreted worker that feeds this queue runs when its reader is about to
            // block: one run per event waited for.
            if super::live(id).is_some_and(|(_, s)| s.events.is_empty()) {
                super::super::event_port::ffi::run_worker(id, 0);
            }
        }
        match super::receive(id, timeout_us) {
            Ok(e) => {
                // SAFETY: the caller's contract; the shared borrow above has ended.
                let c = unsafe { &mut *ctx };
                c.gpr[4] = e.source;
                c.gpr[5..8].copy_from_slice(&e.data);
                note_receive(tid, id, &e);
                if out != 0 {
                    write_event(out, &e);
                }
                0
            }
            Err(e) => {
                if e == ESRCH {
                    // A guest that never made the queue and does not check spins on this answer:
                    // give the other threads the core.
                    crate::platform::yield_now();
                }
                ret(e)
            }
        }
    }

    /// `int64_t sys_event_queue_tryreceive(ppu_context*)`: r3 = id, r4 = events out, r5 = how
    /// many fit, r6 = count out (s32*).
    ///
    /// # Safety
    /// As [`sys_event_queue_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_queue_tryreceive(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        #[allow(clippy::cast_possible_truncation, reason = "an s32 argument")]
        let Ok(max) = usize::try_from(c.gpr[5] as i32) else {
            return ret(EINVAL);
        };
        match super::try_receive(c.arg32(0), max) {
            Ok(events) => {
                if c.arg32(1) != 0 {
                    for (i, e) in (0u32..).zip(&events) {
                        write_event(c.arg32(1).wrapping_add(i * 32), e);
                    }
                }
                if c.arg32(3) != 0 {
                    #[allow(clippy::cast_possible_truncation, reason = "at most DEPTH")]
                    guest::w32(c.arg32(3), events.len() as u32);
                }
                0
            }
            Err(e) => ret(e),
        }
    }

    /// `int64_t sys_event_queue_drain(ppu_context*)`: r3 = id.
    ///
    /// # Safety
    /// As [`sys_event_queue_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_queue_drain(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        ret(super::drain(unsafe { &*ctx }.arg32(0)))
    }

    /// `int sys_event_queue_push_by_id(uint32_t, uint64_t, uint64_t, uint64_t, uint64_t)`: 0
    /// queued, -1 full, -2 no such queue.
    #[unsafe(no_mangle)]
    pub extern "C" fn sys_event_queue_push_by_id(
        id: u32,
        source: u64,
        d1: u64,
        d2: u64,
        d3: u64,
    ) -> i32 {
        let e = Event {
            source,
            data: [d1, d2, d3],
        };
        super::note_push(id, &e);
        match super::push(id, e) {
            Ok(()) => 0,
            Err(Refused::Full) => -1,
            Err(Refused::Gone) => -2,
        }
    }

    /// `uint32_t sys_event_find_queue_by_key(uint64_t)`: the queue with that IPC key, or 0.
    #[unsafe(no_mangle)]
    pub extern "C" fn sys_event_find_queue_by_key(key: u64) -> u32 {
        super::find(key).unwrap_or(0)
    }

    /// `void sys_event_queue_cancel_by_id(uint32_t)`: no event can come any more (SPURS
    /// finalize); receivers return [`ECANCELED`].
    #[unsafe(no_mangle)]
    pub extern "C" fn sys_event_queue_cancel_by_id(id: u32) {
        if super::set_cancelled(id, true) {
            eprintln!(
                "[evt] queue {id} cancelled (producer gone): receivers return 0x{ECANCELED:08X}"
            );
        }
    }

    /// `void sys_event_queue_uncancel_by_id(uint32_t)`: the queue has a producer again.
    #[unsafe(no_mangle)]
    pub extern "C" fn sys_event_queue_uncancel_by_id(id: u32) {
        if super::set_cancelled(id, false) {
            eprintln!("[evt] queue {id} un-cancelled (producer attached again)");
        }
    }

    /// `void sys_event_init(lv2_syscall_table*)`: registers the event queue, port and flag calls.
    ///
    /// # Safety
    /// `tbl` is the dispatch table.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_init(tbl: *mut Table) {
        use super::super::event_flag::ffi as flag;
        use super::super::event_port::ffi as port;
        // SAFETY: the caller's contract.
        let t = unsafe { &mut *tbl };
        t.set(82, flag::sys_event_flag_create);
        t.set(83, flag::sys_event_flag_destroy);
        t.set(85, flag::sys_event_flag_wait);
        t.set(86, flag::sys_event_flag_trywait);
        t.set(87, flag::sys_event_flag_set);
        t.set(118, flag::sys_event_flag_clear);
        t.set(132, flag::sys_event_flag_cancel);
        t.set(139, flag::sys_event_flag_get);
        t.set(128, sys_event_queue_create);
        t.set(129, sys_event_queue_destroy);
        t.set(130, sys_event_queue_receive);
        t.set(131, sys_event_queue_tryreceive);
        t.set(133, sys_event_queue_drain);
        t.set(134, port::sys_event_port_create);
        t.set(135, port::sys_event_port_destroy);
        t.set(136, port::sys_event_port_connect_local);
        t.set(137, port::sys_event_port_disconnect);
        t.set(138, port::sys_event_port_send);
    }

    /// As [`super::push_to`], seen by the push diagnostics.
    pub(crate) fn push_to(id: u32, generation: u32, e: Event) -> Result<(), Refused> {
        super::note_push(id, &e);
        super::push_to(id, generation, e)
    }
}
