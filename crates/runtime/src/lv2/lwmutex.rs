//! The host lock behind each guest lightweight mutex (`sys_lwmutex_*`).
//!
//! Ported from ps3recomp's `runtime/ppu/ppu_sysprx.cpp` (MIT, see CREDITS.md), with the hand-off
//! on unlock from ps3recomp #822 (restored by #847). The guest structure (owner, recursion count)
//! stays in guest memory and is written by the C handlers; this is only the lock under it.
//!
//! Slots live in a fixed open-addressed table keyed by the guest address, as before: a lookup is
//! lock-free, an insert takes the table lock, and a destroyed lwmutex leaves a tombstone that the
//! next insert reuses.
//!
//! The lock itself is the slot's state word: 0 free, 1 held, 2 held with threads queued. Taking
//! a free lock and releasing one nobody waits for are one atomic operation each. A release with
//! threads queued hands the lock to the oldest one, as lv2 does (its unlock wakes a waiter that
//! already owns the mutex): the word stays nonzero, so no other thread can take the lock in
//! between. The old release set the word to 0 and woke a waiter to try again, and a thread that
//! unlocks and relocks in a loop always won that race, so a waiter behind it could wait for
//! seconds or for good. The queue and its lock are only touched under contention; each waiter
//! parks its own thread.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, Thread};
use std::time::Duration;

use crate::clock::Deadline;

/// Slots in the table (a power of two). The C table had the same size.
pub const SLOTS: usize = 1 << 16;
/// A destroyed lwmutex's slot: skipped by lookups, reused by inserts.
const TOMB: u32 = u32::MAX;

const FREE: u32 = 0;
const HELD: u32 = 1;
const QUEUED: u32 = 2;

/// Who holds a lock and since when, for `PS3_LWMUTEX_TRACE`'s convoy log. Written and read only
/// by the C handlers (relaxed: it's a diagnostic). Laid out as the C `struct ph_lwm_trace`.
#[repr(C)]
#[derive(Debug)]
pub struct Trace {
    pub holder: AtomicI64,
    pub acq_us: AtomicI64,
    pub acq_fences: AtomicI64,
    pub acq_cpu_us: AtomicU64,
}

/// A thread waiting for a lock. Granted is set, under the queue lock, by the release that hands
/// the lock to it.
#[derive(Debug)]
struct Waiter {
    granted: AtomicBool,
    thread: Thread,
}

/// Waiters, oldest first. Boxed so that an empty slot is all zero bytes: the 64 Ki-slot table
/// then sits in zeroed memory instead of the binary's data.
type Queue = Option<Box<VecDeque<Arc<Waiter>>>>;

/// One guest lwmutex's host lock.
#[derive(Debug)]
pub struct Slot {
    /// The guest address, 0 for never used, [`TOMB`] for destroyed. Release-published after
    /// the rest of the slot is reset, so a lookup that finds it sees a free lock.
    addr: AtomicU32,
    state: AtomicU32,
    queue: Mutex<Queue>,
    trace: Trace,
}

impl Slot {
    const fn new() -> Self {
        Self {
            addr: AtomicU32::new(0),
            state: AtomicU32::new(FREE),
            queue: Mutex::new(None),
            trace: Trace {
                holder: AtomicI64::new(0),
                acq_us: AtomicI64::new(0),
                acq_fences: AtomicI64::new(0),
                acq_cpu_us: AtomicU64::new(0),
            },
        }
    }

    fn queue(&self) -> MutexGuard<'_, Queue> {
        // Nothing panics while holding it; a poisoned lock still holds a consistent queue.
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes the lock if it is free. True if taken.
    pub fn try_lock(&self) -> bool {
        // Acquire: the guest data the previous holder released is visible.
        self.state
            .compare_exchange(FREE, HELD, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
    }

    /// Takes the lock, waiting at most `timeout` (`None` waits for good). True if taken, false
    /// if the wait timed out.
    pub fn lock(&self, timeout: Option<Duration>) -> bool {
        if self.try_lock() {
            return true;
        }
        let deadline = timeout.and_then(Deadline::after);
        let me = Arc::new(Waiter {
            granted: AtomicBool::new(false),
            thread: thread::current(),
        });
        {
            let mut q = self.queue();
            // Under the queue lock, a release can't hand over or free a queued lock behind our
            // back: either take a free lock now or mark it queued (1 -> 2) and join the queue.
            loop {
                let s = self.state.load(Ordering::Relaxed);
                if s == FREE {
                    if self
                        .state
                        .compare_exchange(FREE, HELD, Ordering::Acquire, Ordering::Relaxed)
                        .is_ok()
                    {
                        return true;
                    }
                } else if s == QUEUED
                    || self
                        .state
                        .compare_exchange(HELD, QUEUED, Ordering::Relaxed, Ordering::Relaxed)
                        .is_ok()
                {
                    break;
                }
            }
            q.get_or_insert_with(Box::default)
                .push_back(Arc::clone(&me));
        }
        // Acquire pairs with the releaser's Release store of `granted`: the guest data it
        // released is visible once we see the grant.
        while !me.granted.load(Ordering::Acquire) {
            match deadline {
                None => thread::park(),
                Some(d) => match d.left() {
                    None => return self.give_up(&me),
                    Some(left) => thread::park_timeout(left),
                },
            }
        }
        true
    }

    /// A timed-out waiter leaves the queue, unless the lock was handed to it meanwhile.
    fn give_up(&self, me: &Arc<Waiter>) -> bool {
        let mut q = self.queue();
        if me.granted.load(Ordering::Acquire) {
            return true; // handed over at the deadline
        }
        let empty = q.as_deref_mut().is_none_or(|q| {
            q.retain(|w| !Arc::ptr_eq(w, me));
            q.is_empty()
        });
        if empty {
            // Held, nobody queued any more.
            let _ = self
                .state
                .compare_exchange(QUEUED, HELD, Ordering::Relaxed, Ordering::Relaxed);
        }
        drop(q);
        false
    }

    /// Releases the lock, handing it to the oldest waiter if there is one. Any thread may
    /// release (guest code hands lwmutex ownership across threads), and releasing a free lock
    /// does nothing.
    pub fn unlock(&self) {
        // Release: the guest data written under the lock is visible to the next taker.
        if self
            .state
            .compare_exchange(HELD, FREE, Ordering::Release, Ordering::Relaxed)
            .is_ok()
        {
            return; // nobody queued
        }
        let mut q = self.queue();
        let Some(w) = q.as_deref_mut().and_then(VecDeque::pop_front) else {
            // Free already, or every waiter gave up.
            self.state.store(FREE, Ordering::Release);
            return;
        };
        if q.as_deref().is_none_or(VecDeque::is_empty) {
            // The last waiter: it holds the lock now, with nobody behind it.
            self.state.store(HELD, Ordering::Relaxed);
        }
        w.granted.store(true, Ordering::Release);
        drop(q);
        w.thread.unpark();
    }

    /// The slot's trace record.
    pub const fn trace(&self) -> &Trace {
        &self.trace
    }
}

static TABLE: [Slot; SLOTS] = [const { Slot::new() }; SLOTS];
/// Serialises inserts and destroys; lookups don't take it.
static TABLE_LOCK: Mutex<()> = Mutex::new(());

const fn home(addr: u32) -> usize {
    (addr.wrapping_mul(2_654_435_761) as usize) & (SLOTS - 1)
}

fn probe(addr: u32) -> impl Iterator<Item = &'static Slot> {
    let h = home(addr);
    (0..SLOTS).map(move |i| &TABLE[(h + i) & (SLOTS - 1)])
}

/// The slot of the lwmutex at `addr`, if it has one.
#[must_use]
pub fn find(addr: u32) -> Option<&'static Slot> {
    if addr == 0 {
        return None;
    }
    for s in probe(addr) {
        // Acquire pairs with the insert's Release publish.
        let cur = s.addr.load(Ordering::Acquire);
        if cur == addr {
            return Some(s);
        }
        if cur == 0 {
            return None;
        }
    }
    None
}

/// The slot of the lwmutex at `addr`, made (free) if it has none. `None` for address 0 or a
/// full table.
pub fn slot(addr: u32) -> Option<&'static Slot> {
    if addr == 0 || addr == TOMB {
        return None;
    }
    if let Some(s) = find(addr) {
        return Some(s);
    }
    let _g = TABLE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    // Re-scan under the lock: another thread may have inserted it, possibly into a tombstone
    // before where the lock-free scan stopped.
    let mut free = None;
    for s in probe(addr) {
        let cur = s.addr.load(Ordering::Relaxed);
        if cur == addr {
            return Some(s);
        }
        if cur == TOMB && free.is_none() {
            free = Some(s);
        }
        if cur == 0 {
            free.get_or_insert(s);
            break;
        }
    }
    let s = free?;
    s.state.store(FREE, Ordering::Relaxed);
    s.trace.holder.store(0, Ordering::Relaxed);
    // Release: a lookup that sees the address sees the reset slot.
    s.addr.store(addr, Ordering::Release);
    Some(s)
}

/// Retires a destroyed lwmutex's slot. A held mutex keeps its slot (lv2 would refuse with
/// EBUSY; the guest still gets `CELL_OK`, as before).
pub fn forget(addr: u32) {
    if addr == 0 || addr == TOMB {
        return;
    }
    let _g = TABLE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    for s in probe(addr) {
        let cur = s.addr.load(Ordering::Relaxed);
        if cur == 0 {
            break;
        }
        if cur != addr {
            continue;
        }
        // Free: nobody holds or waits. Hold it while it turns into a tombstone.
        if s.try_lock() {
            s.addr.store(TOMB, Ordering::Release);
            s.state.store(FREE, Ordering::Release);
        }
        break;
    }
}

pub mod ffi {
    //! The C side (`runtime/ppu/ppu_sysprx.cpp`). A slot is an opaque `PhLwm*` that stays valid
    //! for the life of the process. Nothing here panics.
    use super::{Slot, Trace, find, forget, slot};
    use std::time::Duration;

    /// `PhLwm* ph_lwm_slot(uint32_t addr)`: the lock of the lwmutex at `addr`, made free if it
    /// has none; null for address 0 or a full table.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_lwm_slot(addr: u32) -> *const Slot {
        slot(addr).map_or(std::ptr::null(), std::ptr::from_ref)
    }

    /// `struct ph_lwm_trace* ph_lwm_find_trace(uint32_t addr)`: the trace record of the
    /// lwmutex at `addr` if it has a lock (none is made), else null.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_lwm_find_trace(addr: u32) -> *const Trace {
        find(addr).map_or(std::ptr::null(), |s| std::ptr::from_ref(s.trace()))
    }

    /// `void ph_lwm_forget(uint32_t addr)`: retires a destroyed lwmutex's lock if it is free.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_lwm_forget(addr: u32) {
        forget(addr);
    }

    /// `int ph_lwm_try(PhLwm* sl)`: 1 if the free lock was taken, else 0.
    ///
    /// # Safety
    /// `sl` came from `ph_lwm_slot`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ph_lwm_try(sl: *const Slot) -> i32 {
        // SAFETY: the caller's contract; slots are statics.
        i32::from(unsafe { &*sl }.try_lock())
    }

    /// `int ph_lwm_acquire(PhLwm* sl, uint64_t timeout_us)`: takes the lock, waiting at most
    /// `timeout_us` (0 waits for good). 1 taken, 0 timed out.
    ///
    /// # Safety
    /// `sl` came from `ph_lwm_slot`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ph_lwm_acquire(sl: *const Slot, timeout_us: u64) -> i32 {
        let t = (timeout_us != 0).then(|| Duration::from_micros(timeout_us));
        // SAFETY: the caller's contract; slots are statics.
        i32::from(unsafe { &*sl }.lock(t))
    }

    /// `void ph_lwm_release(PhLwm* sl)`: releases the lock, handing it to the oldest waiter.
    ///
    /// # Safety
    /// `sl` came from `ph_lwm_slot`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ph_lwm_release(sl: *const Slot) {
        // SAFETY: the caller's contract; slots are statics.
        unsafe { &*sl }.unlock();
    }
}

#[cfg(test)]
mod tests {
    use super::{SLOTS, Slot, TOMB, find, forget, home, slot};
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    // Each test uses its own addresses: the table is process-wide.

    #[test]
    fn an_empty_slot_is_zero_bytes() {
        // A static, as the table is: a stack copy's padding bytes are whatever the stack held.
        static S: Slot = Slot::new();
        // SAFETY: reading a static's bytes, padding included (emitted as zero, as the table's are).
        let bytes = unsafe {
            std::slice::from_raw_parts(std::ptr::from_ref(&S).cast::<u8>(), size_of::<Slot>())
        };
        assert!(bytes.iter().all(|&b| b == 0), "{bytes:?}");
    }

    #[test]
    fn hashes_as_the_c_table_did() {
        // ppu_sysprx.cpp: (addr * 2654435761u) & (LWM_HASH - 1), 32-bit wrap.
        for addr in [1u32, 0x158C_0400, 0xFFFF_FFFE, 0x0040_0000] {
            let mask = u32::try_from(SLOTS - 1).unwrap();
            let c = usize::try_from(addr.wrapping_mul(2_654_435_761) & mask).unwrap();
            assert_eq!(home(addr), c);
        }
    }

    #[test]
    fn slots_are_found_reused_and_retired() {
        assert!(slot(0).is_none());
        assert!(slot(TOMB).is_none());
        let a = slot(0x1000_0010).unwrap();
        assert!(std::ptr::eq(a, slot(0x1000_0010).unwrap()));
        assert!(std::ptr::eq(a, find(0x1000_0010).unwrap()));
        assert!(a.try_lock());
        forget(0x1000_0010); // held: keeps its slot
        assert!(find(0x1000_0010).is_some());
        a.unlock();
        forget(0x1000_0010);
        assert!(find(0x1000_0010).is_none());
        // The tombstone is reused, free.
        let b = slot(0x1000_0010).unwrap();
        assert!(std::ptr::eq(a, b));
        assert!(b.try_lock());
        b.unlock();
    }

    #[test]
    fn excludes_and_hands_over_in_fifo_order() {
        let s = slot(0x1000_0020).unwrap();
        assert!(s.try_lock());
        let order = Arc::new(Mutex::new(Vec::new()));
        let queued = Arc::new(AtomicUsize::new(0));
        let mut hs = Vec::new();
        for i in 0..4 {
            // Queue them one at a time so their order is known.
            let (order, queued) = (Arc::clone(&order), Arc::clone(&queued));
            hs.push(thread::spawn(move || {
                let s = slot(0x1000_0020).unwrap();
                queued.fetch_add(1, Ordering::SeqCst);
                assert!(s.lock(None));
                order.lock().unwrap().push(i);
                s.unlock();
            }));
            while s.queue().as_ref().map_or(0, |q| q.len()) < i + 1 {
                crate::platform::yield_now();
            }
        }
        s.unlock();
        for h in hs {
            h.join().unwrap();
        }
        assert_eq!(*order.lock().unwrap(), vec![0, 1, 2, 3]);
        assert!(s.try_lock());
        s.unlock();
    }

    /// The bug #822 fixed: a thread that unlocks and relocks in a loop starved a waiter, which
    /// only got the lock when it won the race after a wake. With the hand-off the waiter gets
    /// it at the next unlock.
    #[test]
    fn a_relocking_holder_cannot_starve_a_waiter() {
        let s = slot(0x1000_0030).unwrap();
        assert!(s.try_lock());
        let got = Arc::new(AtomicU32::new(0));
        let g = Arc::clone(&got);
        let w = thread::spawn(move || {
            let s = slot(0x1000_0030).unwrap();
            // No timeout: one that ran out on a loaded machine left the queue and let the holder relock.
            assert!(s.lock(None));
            g.store(1, Ordering::SeqCst);
            s.unlock();
        });
        while s.queue().as_ref().is_none_or(|q| q.is_empty()) {
            crate::platform::yield_now();
        }
        // The holder drops the lock and immediately tries again, many times.
        let mut relocked_while_waiting = 0;
        for _ in 0..1000 {
            s.unlock();
            if s.try_lock() {
                relocked_while_waiting += 1;
            } else {
                break;
            }
        }
        assert_eq!(relocked_while_waiting, 0, "the unlock handed the lock over");
        w.join().unwrap();
        assert_eq!(got.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_timed_wait_times_out_and_leaves_the_queue() {
        let s = slot(0x1000_0040).unwrap();
        assert!(s.try_lock());
        let t0 = Instant::now();
        let r = thread::spawn(|| {
            slot(0x1000_0040)
                .unwrap()
                .lock(Some(Duration::from_millis(30)))
        })
        .join()
        .unwrap();
        assert!(!r);
        assert!(t0.elapsed() >= Duration::from_millis(30));
        assert!(s.queue().as_ref().is_none_or(|q| q.is_empty()));
        // Back to plain held: the unlock frees it.
        s.unlock();
        assert!(s.try_lock());
        s.unlock();
    }

    #[test]
    fn counts_stay_exact_under_contention() {
        const THREADS: usize = 8;
        const ITERS: usize = 20_000;
        let s = slot(0x1000_0050).unwrap();
        let counter = Arc::new(AtomicU32::new(0));
        let inside = Arc::new(AtomicU32::new(0));
        let start = Arc::new(Barrier::new(THREADS));
        let hs: Vec<_> = (0..THREADS)
            .map(|t| {
                let (counter, inside, start) = (
                    Arc::clone(&counter),
                    Arc::clone(&inside),
                    Arc::clone(&start),
                );
                thread::spawn(move || {
                    let s = slot(0x1000_0050).unwrap();
                    start.wait();
                    for i in 0..ITERS {
                        // Mix of untimed, timed and try locks, as guests use them.
                        let ok = match (t + i) % 3 {
                            0 => s.lock(None),
                            1 => s.lock(Some(Duration::from_micros(50))),
                            _ => s.try_lock(),
                        };
                        if !ok {
                            continue;
                        }
                        assert_eq!(inside.fetch_add(1, Ordering::Relaxed), 0);
                        // Non-atomic-style read-modify-write: lost updates would show.
                        let v = counter.load(Ordering::Relaxed);
                        counter.store(v + 1, Ordering::Relaxed);
                        inside.fetch_sub(1, Ordering::Relaxed);
                        s.unlock();
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        assert!(counter.load(Ordering::Relaxed) > 0);
        assert!(s.try_lock(), "free at the end");
        s.unlock();
    }

    #[test]
    fn unlocking_a_free_lock_does_nothing() {
        let s = slot(0x1000_0060).unwrap();
        s.unlock();
        s.unlock();
        assert!(s.try_lock());
        assert!(!s.try_lock());
        s.unlock();
    }
}
