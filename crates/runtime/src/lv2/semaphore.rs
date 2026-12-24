//! lv2 kernel semaphores (syscalls 90-94 and 114), ported from `runtime/syscalls/sys_semaphore.c`.
//!
//! The count is an atomic, taken and given by compare-and-swap, so an uncontended wait or post
//! takes no lock. A waiter that finds it at zero parks; a post wakes as many parked waiters as it
//! can satisfy, and every woken waiter re-checks the count. Every call
//! pins the slot ([`super::pins`]) from its admission to its return, so a destroy never frees a
//! semaphore a call is still inside; a destroy with threads blocked on it is `EBUSY`, as lv2
//! answers.
//!
//! On Windows a waiter also waits on the GCM pump event and, when it fires, runs the pump, so a
//! flip handler that posts the semaphore runs as soon as its flip completes (God of War HD's main
//! thread waits on one every frame). The wake channel there is a Win32 semaphore that the wait
//! can join to that event; elsewhere it is a condition variable.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex as HostMutex, OnceLock, PoisonError};
use std::time::Duration;

use super::cell::{EAGAIN, EBUSY, EINVAL, ESRCH, ETIMEDOUT, OK, deadline};
use super::pins::{self, Kind};

/// Semaphores alive at once (one pin slot each).
pub const MAX: usize = pins::SLOTS;

struct Sem {
    active: AtomicBool,
    /// The count. Taken and given with compare-and-swap, so an uncontended wait or post
    /// touches no lock.
    value: AtomicI32,
    max: AtomicI32,
    /// Threads parked (or about to park) in a wait. SeqCst against `value`: a post that reads
    /// none made its count visible before the waiter's increment, so the waiter's next take
    /// sees it.
    waiters: AtomicI32,
    name: AtomicU64,
    park: HostMutex<()>,
    wake: wake::Channel,
}

impl Sem {
    const fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            value: AtomicI32::new(0),
            max: AtomicI32::new(0),
            waiters: AtomicI32::new(0),
            name: AtomicU64::new(0),
            park: HostMutex::new(()),
            wake: wake::Channel::new(),
        }
    }

    /// Takes one count if there is one.
    fn take(&self) -> bool {
        let mut v = self.value.load(Ordering::Relaxed);
        while v > 0 {
            match self
                .value
                .compare_exchange_weak(v, v - 1, Ordering::SeqCst, Ordering::Relaxed)
            {
                Ok(_) => return true,
                Err(now) => v = now,
            }
        }
        false
    }
}

static TABLE: [Sem; MAX] = [const { Sem::new() }; MAX];
/// Serialises creates and destroys.
static ADMIN: HostMutex<()> = HostMutex::new(());

fn slot(id: u32) -> Option<&'static Sem> {
    TABLE.get(usize::try_from(id).ok()?.checked_sub(1)?)
}

/// Runs `f` on semaphore `id` with its slot pinned; `ESRCH` when it is not live.
fn pinned(id: u32, f: impl FnOnce(&'static Sem) -> i32) -> i32 {
    let Some(s) = slot(id) else { return ESRCH };
    if !pins::pin(Kind::Semaphore, id) {
        return ESRCH;
    }
    let r = f(s);
    pins::unpin(Kind::Semaphore, id);
    r
}

/// `sys_semaphore_create`.
///
/// # Errors
/// `EINVAL` for a maximum below 1 or an initial count outside `0..=max`, `EAGAIN` when all
/// [`MAX`] are in use.
pub fn create(name: [u8; 8], initial: i32, max: i32) -> Result<u32, i32> {
    if max <= 0 || initial < 0 || initial > max {
        return Err(EINVAL);
    }
    let _g = ADMIN.lock().unwrap_or_else(PoisonError::into_inner);
    let (i, s) = TABLE
        .iter()
        .enumerate()
        .find(|&(i, s)| {
            // Idle too: no call of a destroyed semaphore still pinned in the slot.
            #[allow(clippy::cast_possible_truncation, reason = "i < MAX")]
            let id = i as u32 + 1;
            !s.active.load(Ordering::Relaxed) && pins::idle(Kind::Semaphore, id)
        })
        .ok_or(EAGAIN)?;
    #[allow(clippy::cast_possible_truncation, reason = "i < MAX")]
    let id = i as u32 + 1;
    s.value.store(initial, Ordering::Relaxed);
    s.max.store(max, Ordering::Relaxed);
    s.waiters.store(0, Ordering::Relaxed);
    s.name.store(u64::from_ne_bytes(name), Ordering::Relaxed);
    if !s.wake.open() {
        return Err(EAGAIN);
    }
    s.active.store(true, Ordering::Release);
    pins::publish(Kind::Semaphore, id);
    Ok(id)
}

/// `sys_semaphore_destroy`: `EBUSY` while threads are blocked on it (a waiter a pending post
/// already covers is on its way out), or while a call stays inside past 20 ms.
#[must_use]
pub fn destroy(id: u32) -> i32 {
    let _g = ADMIN.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(s) = slot(id).filter(|s| s.active.load(Ordering::Acquire)) else {
        return ESRCH;
    };
    let blocked = s.waiters.load(Ordering::SeqCst) > s.value.load(Ordering::SeqCst);
    if blocked || pins::close(Kind::Semaphore, id, Duration::from_millis(20)) != 0 {
        return EBUSY;
    }
    s.wake.close();
    s.active.store(false, Ordering::Release);
    OK
}

/// `sys_semaphore_wait`: takes one count, waiting up to `timeout_us` (0, or past 2^40 us,
/// forever).
#[must_use]
pub fn wait(id: u32, timeout_us: u64) -> i32 {
    job_hook();
    pinned(id, |s| {
        if s.take() {
            return OK;
        }
        let deadline = deadline(timeout_us);
        let mut g = s.park.lock().unwrap_or_else(PoisonError::into_inner);
        s.waiters.fetch_add(1, Ordering::SeqCst);
        let r = loop {
            if s.take() {
                break OK;
            }
            let left = match deadline {
                None => None,
                Some(d) => match d.left() {
                    Some(l) => Some(l),
                    None => break ETIMEDOUT,
                },
            };
            g = s.wake.wait(&s.park, g, left);
        };
        s.waiters.fetch_sub(1, Ordering::SeqCst);
        drop(g);
        r
    })
}

/// `sys_semaphore_trywait`: `EBUSY` at zero.
#[must_use]
pub fn trywait(id: u32) -> i32 {
    job_hook();
    pinned(id, |s| if s.take() { OK } else { EBUSY })
}

/// `sys_semaphore_post`: adds `count` (above 0), `EBUSY` past the maximum.
#[must_use]
pub fn post(id: u32, count: i32) -> i32 {
    if slot(id).is_none() {
        return ESRCH;
    }
    if count <= 0 {
        return EINVAL;
    }
    pinned(id, |s| {
        let max = s.max.load(Ordering::Relaxed);
        let mut v = s.value.load(Ordering::Relaxed);
        loop {
            if i64::from(v) + i64::from(count) > i64::from(max) {
                return EBUSY;
            }
            match s
                .value
                .compare_exchange_weak(v, v + count, Ordering::SeqCst, Ordering::Relaxed)
            {
                Ok(_) => break,
                Err(now) => v = now,
            }
        }
        let waiting = s.waiters.load(Ordering::SeqCst);
        if waiting > 0 {
            // Through the parking lock, so a waiter between its failed take and its park has
            // parked; then wake as many as the post can satisfy.
            drop(s.park.lock().unwrap_or_else(PoisonError::into_inner));
            s.wake.notify(count.min(waiting));
        }
        OK
    })
}

/// `sys_semaphore_get_value`.
///
/// # Errors
/// `ESRCH` for a semaphore that is not live.
pub fn value(id: u32) -> Result<i32, i32> {
    let mut v = 0;
    match pinned(id, |s| {
        v = s.value.load(Ordering::SeqCst);
        OK
    }) {
        OK => Ok(v),
        e => Err(e),
    }
}

/// Parked waiters (tests).
#[cfg(test)]
pub fn waiters(id: u32) -> i32 {
    slot(id).map_or(0, |s| s.waiters.load(Ordering::SeqCst))
}

/// The 8-byte attribute name of semaphore `id`.
#[must_use]
pub fn name(id: u32) -> Option<[u8; 8]> {
    slot(id)
        .filter(|s| s.active.load(Ordering::Acquire))
        .map(|s| s.name.load(Ordering::Relaxed).to_ne_bytes())
}

/// The per-port SPU-job-completion hook (`job_complete_weak.c`): an engine job manager may spin
/// on semaphores waiting for completions a lifted policy module never writes.
fn job_hook() {
    #[cfg(not(test))]
    {
        unsafe extern "C" {
            fn ps3_spu_job_complete_pending();
        }
        // SAFETY: a plain C call with no arguments.
        unsafe { ps3_spu_job_complete_pending() }
    }
}

#[cfg(not(windows))]
mod wake {
    use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
    use std::time::Duration;

    pub struct Channel(Condvar);

    impl Channel {
        pub const fn new() -> Self {
            Self(Condvar::new())
        }
        #[allow(
            clippy::unused_self,
            clippy::missing_const_for_fn,
            reason = "the Windows channel has state"
        )]
        pub fn open(&self) -> bool {
            true
        }
        #[allow(
            clippy::unused_self,
            clippy::missing_const_for_fn,
            reason = "the Windows channel has state"
        )]
        pub fn close(&self) {}
        /// Parks until a notify or `left` passes, releasing `g` meanwhile.
        pub fn wait<'a, T>(
            &self,
            _m: &'a Mutex<T>,
            g: MutexGuard<'a, T>,
            left: Option<Duration>,
        ) -> MutexGuard<'a, T> {
            match left {
                None => self.0.wait(g).unwrap_or_else(PoisonError::into_inner),
                Some(l) => {
                    self.0
                        .wait_timeout(g, l)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0
                }
            }
        }
        pub fn notify(&self, n: i32) {
            for _ in 0..n {
                self.0.notify_one();
            }
        }
    }
}

#[cfg(windows)]
mod wake {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicPtr, Ordering};
    use std::sync::{Mutex, MutexGuard, PoisonError};
    use std::time::Duration;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{
        CreateSemaphoreW, INFINITE, ReleaseSemaphore, WaitForMultipleObjects, WaitForSingleObject,
    };

    /// A Win32 semaphore used only as a wake channel; the count is under the lock.
    pub struct Channel(AtomicPtr<c_void>);

    impl Channel {
        pub const fn new() -> Self {
            Self(AtomicPtr::new(std::ptr::null_mut()))
        }
        pub fn open(&self) -> bool {
            // SAFETY: plain object creation.
            let h = unsafe { CreateSemaphoreW(std::ptr::null(), 0, i32::MAX, std::ptr::null()) };
            self.0.store(h, Ordering::Release);
            !h.is_null()
        }
        pub fn close(&self) {
            let h = self.0.swap(std::ptr::null_mut(), Ordering::AcqRel);
            if !h.is_null() {
                // SAFETY: a handle this channel created.
                unsafe { CloseHandle(h) };
            }
        }
        /// Parks until a notify or `left` passes (in 1 ms slices for a timed wait, so the
        /// deadline is kept), running the GCM pump when its event fires.
        pub fn wait<'a, T>(
            &self,
            m: &'a Mutex<T>,
            g: MutexGuard<'a, T>,
            left: Option<Duration>,
        ) -> MutexGuard<'a, T> {
            drop(g);
            let ms = if left.is_some() { 1 } else { INFINITE };
            let h: HANDLE = self.0.load(Ordering::Acquire);
            let (ev, pump) = gcm_pump();
            if let (false, Some(pump)) = (ev.is_null(), pump) {
                let hs = [h, ev];
                // SAFETY: two live handles.
                if unsafe { WaitForMultipleObjects(2, hs.as_ptr(), 0, ms) } == WAIT_OBJECT_0 + 1 {
                    // SAFETY: the GCM layer's pump, called on a guest thread as an HLE call is.
                    unsafe { pump() };
                }
            } else {
                // SAFETY: a live handle.
                unsafe { WaitForSingleObject(h, ms) };
            }
            m.lock().unwrap_or_else(PoisonError::into_inner)
        }
        pub fn notify(&self, n: i32) {
            if n > 0 {
                // SAFETY: a live handle; an orphaned token only costs a waiter one re-check.
                unsafe {
                    ReleaseSemaphore(self.0.load(Ordering::Acquire), n, std::ptr::null_mut())
                };
            }
        }
    }

    /// `ph_sem_wait_pump` (`runtime/syscalls/sem_wait_pump.c`): the GCM pump event and pump,
    /// or null when the build has no GCM.
    fn gcm_pump() -> (HANDLE, Option<unsafe extern "C" fn()>) {
        #[cfg(not(test))]
        {
            unsafe extern "C" {
                fn ph_sem_wait_pump(pump: *mut Option<unsafe extern "C" fn()>) -> *mut c_void;
            }
            let mut pump = None;
            // SAFETY: an out-parameter of our own.
            let ev = unsafe { ph_sem_wait_pump(&raw mut pump) };
            (ev, pump)
        }
        #[cfg(test)]
        (std::ptr::null_mut(), None)
    }
}

/// `SEM_BADID=1`: an operation on an id never created means some earlier init did not run, and
/// the evidence is which object the caller read the id from: report the caller and its
/// pointer-shaped registers, once per (id, caller).
fn report_bad_id(c: &crate::ppu::context::PpuContext, id: u32, op: &str) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("SEM_BADID").is_some()) {
        return;
    }
    static SEEN: HostMutex<Vec<u64>> = HostMutex::new(Vec::new());
    #[allow(clippy::cast_possible_truncation, reason = "a 32-bit guest address")]
    let lr = c.lr as u32;
    let key = (u64::from(id) << 32) | u64::from(lr);
    {
        let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
        if seen.contains(&key) || seen.len() >= 32 {
            return;
        }
        seen.push(key);
    }
    let regs: String = (3..32)
        .filter_map(|r| {
            #[allow(clippy::cast_possible_truncation, reason = "the low word")]
            let v = c.gpr[r] as u32;
            (0x1_0000..0x2000_0000)
                .contains(&v)
                .then(|| format!(" r{r}=0x{v:08X}"))
        })
        .collect();
    eprintln!(
        "[sem-badid] {op} id={id} lr=0x{lr:08X} tid={} regs:{regs}",
        c.thread_id
    );
}

pub mod ffi {
    //! The syscall handlers as `lv2_syscall_register` takes them.
    use super::super::cell::{ESRCH, OK, Table, ret};
    use super::{AtomicU32, OnceLock, Ordering};
    use crate::hle::guest;
    use crate::ppu::context::PpuContext;

    fn bad(c: &PpuContext, op: &str) -> bool {
        let id = c.arg32(0);
        let bad = id == 0 || usize::try_from(id).is_ok_and(|i| i > super::MAX);
        if bad {
            super::report_bad_id(c, id, op);
        }
        bad
    }

    /// `int64_t sys_semaphore_create(ppu_context*)`: r3 = id out (u32*), r4 = attribute,
    /// r5 = initial count, r6 = maximum.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_semaphore_create(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let (out, attr) = (c.arg32(0), c.arg32(1));
        #[allow(clippy::cast_possible_truncation, reason = "s32 arguments")]
        let (initial, max) = (c.gpr[5] as i32, c.gpr[6] as i32);
        let mut name = [0u8; 8];
        if attr != 0 {
            // sys_semaphore_attribute_t: protocol, pshared, ipc_key u64 @0x08, flags @0x10,
            // pad, name[8] @0x18.
            name.copy_from_slice(&guest::read(attr + 0x18, 8));
        }
        match super::create(name, initial, max) {
            Ok(id) => {
                if out != 0 {
                    guest::w32(out, id);
                }
                static N: AtomicU32 = AtomicU32::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 48 {
                    let n = String::from_utf8_lossy(name.split(|&b| b == 0).next().unwrap_or(&[]))
                        .into_owned();
                    #[allow(clippy::cast_possible_truncation, reason = "a 32-bit guest address")]
                    let lr = c.lr as u32;
                    eprintln!(
                        "[sem] create id={id} name='{n}' init={initial} max={max} id_out=0x{out:08X} lr=0x{lr:08X}"
                    );
                }
                0
            }
            Err(e) => ret(e),
        }
    }

    /// `int64_t sys_semaphore_destroy(ppu_context*)`: r3 = id.
    ///
    /// # Safety
    /// As [`sys_semaphore_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_semaphore_destroy(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        ret(super::destroy(unsafe { &*ctx }.arg32(0)))
    }

    /// `SEM_ERRDBG=1`: report a wait's non-OK returns (first 12).
    fn errdbg(id: u32, r: i32) {
        static ON: OnceLock<bool> = OnceLock::new();
        static N: AtomicU32 = AtomicU32::new(0);
        if r != OK
            && *ON.get_or_init(|| std::env::var_os("SEM_ERRDBG").is_some())
            && N.fetch_add(1, Ordering::Relaxed) < 12
        {
            eprintln!("[sem] wait(sem={id}) -> {r}");
        }
    }

    /// `int64_t sys_semaphore_wait(ppu_context*)`: r3 = id, r4 = timeout in us (0 forever).
    ///
    /// # Safety
    /// As [`sys_semaphore_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_semaphore_wait(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let r = if bad(c, "wait") {
            ESRCH
        } else {
            super::wait(c.arg32(0), c.arg64(1))
        };
        errdbg(c.arg32(0), r);
        ret(r)
    }

    /// `int64_t sys_semaphore_trywait(ppu_context*)`: r3 = id.
    ///
    /// # Safety
    /// As [`sys_semaphore_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_semaphore_trywait(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        ret(if bad(c, "trywait") {
            ESRCH
        } else {
            super::trywait(c.arg32(0))
        })
    }

    /// `int64_t sys_semaphore_post(ppu_context*)`: r3 = id, r4 = count.
    ///
    /// # Safety
    /// As [`sys_semaphore_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_semaphore_post(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        #[allow(clippy::cast_possible_truncation, reason = "an s32 argument")]
        let count = c.gpr[4] as i32;
        ret(if bad(c, "post") {
            ESRCH
        } else {
            super::post(c.arg32(0), count)
        })
    }

    /// `int64_t sys_semaphore_get_value(ppu_context*)`: r3 = id, r4 = value out (s32*).
    ///
    /// # Safety
    /// As [`sys_semaphore_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_semaphore_get_value(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        match super::value(c.arg32(0)) {
            Ok(v) => {
                if c.arg32(1) != 0 {
                    guest::w32(c.arg32(1), v.cast_unsigned());
                }
                0
            }
            Err(e) => ret(e),
        }
    }

    /// `void sys_semaphore_init(lv2_syscall_table*)`: registers 90-94 and 114.
    ///
    /// # Safety
    /// `tbl` is the dispatch table.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_semaphore_init(tbl: *mut Table) {
        // SAFETY: the caller's contract.
        let t = unsafe { &mut *tbl };
        t.set(90, sys_semaphore_create);
        t.set(91, sys_semaphore_destroy);
        t.set(92, sys_semaphore_wait);
        t.set(93, sys_semaphore_trywait);
        t.set(94, sys_semaphore_post);
        t.set(114, sys_semaphore_get_value);
    }
}
