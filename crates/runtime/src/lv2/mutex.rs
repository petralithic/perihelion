//! lv2 kernel mutexes (syscalls 100-104), ported from `runtime/syscalls/sys_mutex.c`.
//!
//! A mutex is an owner word: 0 when free, else the guest thread id holding it. Taking a free
//! mutex is one compare-and-swap and releasing an uncontended one is one store, with no host
//! lock; a thread that finds it held parks on the mutex's own host lock and condition
//! variable until a release hands it the chance to swap again. The C kept a host mutex per
//! guest mutex and had to pair every guest lock and unlock with a host one (recursion and
//! condition waits made that pairing the source of several hangs); here the guest state is the
//! lock, so there is nothing to pair.
//!
//! Ids are 1-based slots in a table of [`MAX`]. Slots are never freed, only reused, so a call
//! racing a destroy reads a retired slot rather than freed memory. Each slot counts its creates
//! and destroys ([`Mutex::life`]): a lock that gets the owner word checks that the slot is still
//! the mutex it was asked for, and else gives the word back and answers `ESRCH`.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex as HostMutex, OnceLock, PoisonError};
use std::time::Duration;

use super::cell::{EAGAIN, EBUSY, EDEADLK, EPERM, ESRCH, ETIMEDOUT, OK, deadline};
use crate::clock::Deadline;

/// Mutexes alive at once. lv2's pool is far larger than 256: Resistance: Fall of Man has 256
/// alive by its first intro movie (456 created, 200 destroyed).
pub const MAX: usize = 8192;

/// `SYS_SYNC_RECURSIVE` in the attribute's `recursive` word.
pub const RECURSIVE: u32 = 0x10;

/// Times a contended lock yields its core to the holder before it parks. Measured on four
/// threads contending: busy-spinning 64 times cost 60 ns a lock against the C's 55 (the
/// spinners fight the holder for the line); yielding 4 times costs 19.
const YIELDS: u32 = 4;

/// One guest mutex.
pub struct Mutex {
    /// Creates and destroys so far: odd while it is alive.
    life: AtomicU32,
    recursive: AtomicBool,
    protocol: AtomicU32,
    name: AtomicU64,
    /// The guest thread id holding it, 0 when free.
    owner: AtomicU64,
    /// Lock depth; written only by the owner.
    count: AtomicU32,
    /// Threads parked acquiring it (a lock, or a condition wait's re-lock).
    waiters: AtomicU32,
    /// A wake is on its way to a parked thread: further releases need not send another until
    /// it has run (each one is a syscall the owner pays for).
    woken: AtomicBool,
    park: HostMutex<()>,
    wake: Condvar,
}

impl Mutex {
    const fn new() -> Self {
        Self {
            life: AtomicU32::new(0),
            recursive: AtomicBool::new(false),
            protocol: AtomicU32::new(0),
            name: AtomicU64::new(0),
            owner: AtomicU64::new(0),
            count: AtomicU32::new(0),
            waiters: AtomicU32::new(0),
            woken: AtomicBool::new(false),
            park: HostMutex::new(()),
            wake: Condvar::new(),
        }
    }

    /// The guest thread holding it, 0 when free.
    #[must_use]
    pub fn owner(&self) -> u64 {
        self.owner.load(Ordering::Acquire)
    }

    /// Its lock depth (meaningful to the owner).
    #[must_use]
    pub fn count(&self) -> u32 {
        self.count.load(Ordering::Relaxed)
    }

    /// Threads parked acquiring it.
    #[must_use]
    pub fn waiters(&self) -> u32 {
        self.waiters.load(Ordering::SeqCst)
    }

    /// Its 8-byte attribute name.
    #[must_use]
    pub fn name(&self) -> [u8; 8] {
        self.name.load(Ordering::Relaxed).to_ne_bytes()
    }

    /// Takes the owner word for `tid`, parking until `deadline` (forever when `None`).
    /// `watch` names the mutex for `MUTEX_WATCH`'s reports of long waits.
    fn acquire(&self, tid: u64, deadline: Option<Deadline>, watch: Option<(u32, u32)>) -> bool {
        // A holder usually lets go soon: give it the core a few times before parking.
        if self.try_take(tid) {
            return true;
        }
        for _ in 0..YIELDS {
            crate::platform::yield_now();
            // Read before swapping, so waiters share the line until it is free.
            if self.owner.load(Ordering::Relaxed) == 0 && self.try_take(tid) {
                return true;
            }
        }
        // SeqCst on both sides: a releaser that reads no waiters stored 0 before this
        // increment, so the swap below sees the mutex free.
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let mut g = self.park.lock().unwrap_or_else(PoisonError::into_inner);
        let mut waited = 0u32;
        let got = loop {
            // Under the parking lock: a wake sent before this thread held it found nobody, and
            // one sent after waits for this thread to park.
            self.woken.store(false, Ordering::SeqCst);
            if self
                .owner
                .compare_exchange(0, tid, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
            {
                break true;
            }
            match (deadline, watch) {
                (Some(d), _) => {
                    let Some(left) = d.left() else {
                        break false;
                    };
                    g = self
                        .wake
                        .wait_timeout(g, left)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                }
                (None, Some((id, lr))) => {
                    let (ng, t) = self
                        .wake
                        .wait_timeout(g, Duration::from_secs(5))
                        .unwrap_or_else(PoisonError::into_inner);
                    g = ng;
                    if t.timed_out() {
                        waited += 5;
                        self.report(tid, id, lr, waited);
                    }
                }
                (None, None) => g = self.wake.wait(g).unwrap_or_else(PoisonError::into_inner),
            }
        };
        drop(g);
        self.waiters.fetch_sub(1, Ordering::SeqCst);
        got
    }

    /// After taking the owner word: true if this is still the mutex of `life`. Else it gives the
    /// word back, to whoever has the slot now.
    fn still(&self, life: u32) -> bool {
        // SeqCst, with destroy: it holds the owner word while it ends a life, so either it saw
        // this thread as the owner or this thread sees the new life.
        let same = self.life.load(Ordering::SeqCst) == life;
        if !same {
            self.release();
        }
        same
    }

    fn try_take(&self, tid: u64) -> bool {
        self.owner
            .compare_exchange(0, tid, Ordering::SeqCst, Ordering::Relaxed)
            .is_ok()
    }

    /// Frees the owner word and wakes one parked thread, if any and none is already waking.
    fn release(&self) {
        self.owner.store(0, Ordering::SeqCst);
        if self.waiters.load(Ordering::SeqCst) > 0 && !self.woken.swap(true, Ordering::SeqCst) {
            // Pass through the parking lock so a waiter between its failed swap and its park
            // has parked, then wake one after dropping it (a waiter woken under the lock
            // would only block on it again).
            drop(self.park.lock().unwrap_or_else(PoisonError::into_inner));
            self.wake.notify_one();
        }
    }

    /// Gives the mutex up entirely for a condition wait: its depth.
    pub(crate) fn release_all(&self) -> u32 {
        let depth = self.count.swap(0, Ordering::Relaxed);
        self.release();
        depth
    }

    /// Takes it back after a condition wait, at `depth`. Counts as a waiter while parked (the
    /// slow path of [`Self::acquire`]).
    pub(crate) fn reacquire(&self, tid: u64, depth: u32) {
        self.acquire(tid, None, None);
        self.count.store(depth, Ordering::Relaxed);
    }

    #[cold]
    fn report(&self, tid: u64, id: u32, lr: u32, waited: u32) {
        let name = self.name();
        eprintln!(
            "[mutex] tid={tid} waiting {waited}s on mutex {id} '{}' owner tid={} count={} lr=0x{lr:08X}",
            String::from_utf8_lossy(name.split(|&b| b == 0).next().unwrap_or(&[])),
            self.owner(),
            self.count()
        );
    }
}

static TABLE: [Mutex; MAX] = [const { Mutex::new() }; MAX];
/// Serialises creates and destroys (finding a free slot, retiring one), and holds where the next
/// create looks first: after the last one. A slot is used again only once every other has had its
/// turn, so a late lock of a destroyed mutex, which holds the slot for a moment before it notices,
/// doesn't make a new mutex look busy.
static ADMIN: HostMutex<usize> = HostMutex::new(0);

/// The live mutex with guest id `id`.
#[must_use]
pub fn get(id: u32) -> Option<&'static Mutex> {
    alive(id).map(|(m, _)| m)
}

/// The live mutex with guest id `id`, and which of its slot's lives this is.
fn alive(id: u32) -> Option<(&'static Mutex, u32)> {
    let m = TABLE.get(usize::try_from(id).ok()?.checked_sub(1)?)?;
    let life = m.life.load(Ordering::Acquire);
    (life & 1 == 1).then_some((m, life))
}

/// `sys_mutex_create`: a new mutex, by id.
///
/// # Errors
/// `EAGAIN` when all [`MAX`] are in use.
pub fn create(protocol: u32, recursive: bool, name: [u8; 8]) -> Result<u32, i32> {
    let mut next = ADMIN.lock().unwrap_or_else(PoisonError::into_inner);
    let i = (*next..MAX)
        .chain(0..*next)
        .find(|&i| TABLE[i].life.load(Ordering::Relaxed) & 1 == 0)
        .ok_or(EAGAIN)?;
    let m = &TABLE[i];
    *next = (i + 1) % MAX;
    m.protocol.store(protocol, Ordering::Relaxed);
    m.recursive.store(recursive, Ordering::Relaxed);
    m.name.store(u64::from_ne_bytes(name), Ordering::Relaxed);
    // The owner word is free already, or a late lock of the old mutex is about to give it back.
    m.count.store(0, Ordering::Relaxed);
    m.life.fetch_add(1, Ordering::Release);
    #[allow(clippy::cast_possible_truncation, reason = "i < MAX")]
    Ok(i as u32 + 1)
}

/// `sys_mutex_destroy`. lv2 refuses one that is held or has threads parked on it (`EBUSY`):
/// retiring it under a parked thread left that thread waiting on a dead mutex for good.
#[must_use]
pub fn destroy(id: u32) -> i32 {
    let _g = ADMIN.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(m) = get(id) else { return ESRCH };
    // No guest thread has this id. Held through the end of this life, it keeps a racing lock out.
    let taken = m.waiters() == 0 && m.try_take(u64::MAX);
    if !taken || m.waiters() > 0 {
        if taken {
            m.release();
        }
        static SAID: AtomicU32 = AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
            eprintln!(
                "[mutex] destroy of mutex {id} '{}' refused: owner tid={} count={} waiters={} (EBUSY)",
                String::from_utf8_lossy(&m.name()),
                m.owner(),
                m.count(),
                m.waiters()
            );
        }
        return EBUSY;
    }
    m.life.fetch_add(1, Ordering::SeqCst);
    m.release();
    OK
}

/// `MUTEX_WATCH`: an infinite lock waits in 5 s slices and names its mutex and owner after each.
fn watching() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("MUTEX_WATCH").is_ok_and(|v| v.trim().parse::<i32>().is_ok_and(|n| n != 0))
    })
}

/// `sys_mutex_lock`: `timeout_us` 0 waits forever; past 2^40 us (12.7 days) also counts as
/// forever.
#[must_use]
pub fn lock(id: u32, tid: u64, timeout_us: u64, lr: u32) -> i32 {
    let Some((m, life)) = alive(id) else {
        return ESRCH;
    };
    if m.owner.load(Ordering::Relaxed) == tid {
        if !m.recursive.load(Ordering::Relaxed) {
            return EDEADLK;
        }
        m.count.fetch_add(1, Ordering::Relaxed);
        return OK;
    }
    let deadline = deadline(timeout_us);
    let watch = (deadline.is_none() && watching()).then_some((id, lr));
    if !m.acquire(tid, deadline, watch) {
        return ETIMEDOUT;
    }
    if !m.still(life) {
        return ESRCH;
    }
    m.count.store(1, Ordering::Relaxed);
    OK
}

/// `sys_mutex_trylock`.
#[must_use]
pub fn trylock(id: u32, tid: u64) -> i32 {
    let Some((m, life)) = alive(id) else {
        return ESRCH;
    };
    if m.owner.load(Ordering::Relaxed) == tid {
        if !m.recursive.load(Ordering::Relaxed) {
            return EDEADLK;
        }
        m.count.fetch_add(1, Ordering::Relaxed);
        return OK;
    }
    if !m.try_take(tid) {
        return EBUSY;
    }
    if !m.still(life) {
        return ESRCH;
    }
    m.count.store(1, Ordering::Relaxed);
    OK
}

/// `sys_mutex_unlock`: `EPERM` from anyone but the owner, as lv2 answers.
#[must_use]
pub fn unlock(id: u32, tid: u64) -> i32 {
    let Some(m) = get(id) else { return ESRCH };
    if m.owner.load(Ordering::Relaxed) != tid || tid == 0 {
        return EPERM;
    }
    if m.count.fetch_sub(1, Ordering::Relaxed) <= 1 {
        m.count.store(0, Ordering::Relaxed);
        m.release();
    }
    OK
}

pub mod ffi {
    //! The syscall handlers as `lv2_syscall_register` takes them.
    use super::super::cell::ret;
    use crate::hle::guest;
    use crate::ppu::context::PpuContext;

    /// `int64_t sys_mutex_create(ppu_context*)`: r3 = id out (u32*), r4 = attribute.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_mutex_create(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let (out, attr) = (c.arg32(0), c.arg32(1));
        let (mut protocol, mut recursive, mut name) = (0, false, [0u8; 8]);
        if attr != 0 {
            // sys_mutex_attribute_t: protocol, recursive, pshared, adaptive, ipc_key u64 @0x10,
            // flags @0x18, pad, name[8] @0x20.
            protocol = guest::r32(attr);
            recursive = guest::r32(attr + 4) == super::RECURSIVE;
            name.copy_from_slice(&guest::read(attr + 0x20, 8));
        }
        match super::create(protocol, recursive, name) {
            Ok(id) => {
                if out != 0 {
                    guest::w32(out, id);
                }
                0
            }
            Err(e) => ret(e),
        }
    }

    /// `int64_t sys_mutex_destroy(ppu_context*)`: r3 = id.
    ///
    /// # Safety
    /// As [`sys_mutex_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_mutex_destroy(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        ret(super::destroy(unsafe { &*ctx }.arg32(0)))
    }

    /// `int64_t sys_mutex_lock(ppu_context*)`: r3 = id, r4 = timeout in us (0 forever).
    ///
    /// # Safety
    /// As [`sys_mutex_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_mutex_lock(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        #[allow(clippy::cast_possible_truncation, reason = "a 32-bit guest address")]
        ret(super::lock(
            c.arg32(0),
            c.thread_id,
            c.arg64(1),
            c.lr as u32,
        ))
    }

    /// `int64_t sys_mutex_trylock(ppu_context*)`: r3 = id.
    ///
    /// # Safety
    /// As [`sys_mutex_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_mutex_trylock(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        ret(super::trylock(c.arg32(0), c.thread_id))
    }

    /// `int64_t sys_mutex_unlock(ppu_context*)`: r3 = id.
    ///
    /// # Safety
    /// As [`sys_mutex_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_mutex_unlock(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        ret(super::unlock(c.arg32(0), c.thread_id))
    }

    /// `void sys_mutex_init(lv2_syscall_table*)`: registers 100-104.
    ///
    /// # Safety
    /// `tbl` is the dispatch table.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_mutex_init(tbl: *mut super::super::cell::Table) {
        // SAFETY: the caller's contract.
        let t = unsafe { &mut *tbl };
        t.set(100, sys_mutex_create);
        t.set(101, sys_mutex_destroy);
        t.set(102, sys_mutex_lock);
        t.set(103, sys_mutex_trylock);
        t.set(104, sys_mutex_unlock);
    }
}
