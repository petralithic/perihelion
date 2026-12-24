//! The SPURS kernel: instances, their coordinator and their policy-module workers.
//!
//! Each instance has a lock, a lifecycle and admission state, a coordinator thread that offers
//! free policy-module slots to workloads, and a worker thread per slot that runs what it was
//! given.
//!
//! Ported from ps3recomp's `libs/spurs/cellSpurs.c` (`struct SpursInst`, `spurs_api_lock`,
//! `spurs_kernel_thread`, `spurs_pm_worker`, `spurs_scheduler_start`/`_stop`,
//! `spurs_line_committed`), MIT, see CREDITS.md, with upstream #711 (a workload shutdown that
//! waits for its policy modules to return), and three wakes as settings whose fallback is the
//! old behaviour:
//!
//! - `PS3RECOMP_SPURS_WORKER_WAKE` (#819, on; `=0` turns it off): each worker sleeps on its own
//!   condition variable, a dispatch wakes only the worker it filled, as the lock is released, and
//!   nothing is signalled that nobody sleeps on. Off, every dispatch, module return and
//!   request-line commit wakes every worker, which then queue for the instance lock in front of
//!   the one that was given work, and every release of a lock signals (a system call on Linux and
//!   Android, waiter or not).
//! - `PS3RECOMP_SPURS_STORE_WAKE=1` (#820): a coherence watch on the request line wakes the
//!   coordinator on any real write to it, a PPU store included. Off, a PPU store raising a ready
//!   count waits for the next timed pass (about 1 ms).
//! - `PS3RECOMP_RSX_RELEASE_LINE_WAKE=1` (#729): an RSX semaphore release into main memory
//!   wakes the coordinator of an instance whose request line it landed in.
//!
//! A worker whose module returns runs the pass its return calls for itself, its own slot first
//! ([`offer`]), and goes straight on to what that finds. `SPURS_DIRECT_NEXT=0` leaves it to the
//! coordinator, two thread wakes away. The coordinator serves requests and the timed passes.
//!
//! An instance with one virtual SPU gets a second worker for the audio workload
//! ([`State::audio_slot`], `SPURS_AUDIO_LANE=0` turns it off). A module can't be preempted, so on
//! one worker the sound waits for whatever other job is running, and between two modules for a
//! coordinator pass and two thread wakes, about 2,200 times a second. The sound's own worker takes
//! its next module itself ([`again`]). A block the game misses is never made up.
//!
//! What touches guest memory is behind [`Host`] (the SPURS HLE, `crate::spurs::instance`): reading a workload's state and
//! consuming its request (the claim), running the policy module, and writing the current
//! contention back.
//!
//! # Locking
//!
//! Each instance has one lock, held across C calls (`ph_spurs_api_lock` ...
//! `ph_spurs_api_unlock`), so it is a logical lock: a flag under a `Mutex`, with the instance's
//! condition variables on that same mutex. The workload registry lock is a second logical lock,
//! always taken after an instance's. Admission state ([`State`]) is touched only by the holder
//! of its instance's lock.

use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::spurs_admit::{Admit, idle_max};

/// Instances, slots (virtual SPUs) per instance, and workload ids.
pub const MAX_INST: usize = 4;
pub const MAX_SLOTS: usize = 6;
pub const MAX_WID: usize = 32;
/// The coordinator's timed pass.
const PASS: Duration = Duration::from_millis(1);

/// [`PASS`], which the hand-off tests stretch to see only the passes something asked for.
#[cfg(not(test))]
const fn pass_time() -> Duration {
    PASS
}
#[cfg(test)]
fn pass_time() -> Duration {
    if tests::NO_TIMED_PASS.load(Ordering::Relaxed) {
        Duration::from_secs(60)
    } else {
        PASS
    }
}

/// What the kernel needs from the emulation, per instance index.
pub trait Host: Sync {
    /// The workload-enabled mask of the instance (`wklEnabled`).
    fn enabled(&self, inst: usize) -> u32;
    /// The audio workload's id, if it belongs to this instance.
    fn audio_wid(&self, inst: usize) -> Option<u32>;
    /// Offers slot `sn` to workload `wid`: checks the workload, applies the admission rule,
    /// consumes its request and fills the slot's payload when admitted.
    fn claim(&self, inst: usize, sn: usize, wid: u32, ctx: ClaimCtx) -> Admit;
    /// The workload's current contention changed to `active`: write it to the instance.
    fn contention(&self, inst: usize, wid: u32, active: u32);
    /// Runs slot `sn`'s policy module on the calling worker thread; how many times it polled
    /// for work (0: it found none).
    fn run(&self, inst: usize, sn: usize) -> u32;
    /// A worker thread starts or ends (thread names, profilers, thread-locals).
    fn worker_enter(&self, inst: usize, sn: usize);
    fn worker_exit(&self, inst: usize, sn: usize);
    /// The coordinator thread starts.
    fn kernel_enter(&self, inst: usize);
    /// Adds or removes the request-line coherence watch (`PS3RECOMP_SPURS_STORE_WAKE`).
    fn request_watch(&self, inst: usize, on: bool);
}

/// The kernel pass state a claim decides on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClaimCtx {
    pub kick_pass: bool,
    pub pass_no: u32,
    pub idle: u32,
    pub active: u32,
    pub enabled: u32,
}

/// The settings, read once at an instance's start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools, reason = "independent switches")]
pub struct Options {
    /// `PS3_NO_SPURS_PM`: the coordinator admits nothing.
    pub disabled: bool,
    /// `SPURS_AUDIO_FIRST` (default on): the audio workload is offered each free slot first.
    pub audio_first: bool,
    /// `SPURS_AUDIO_LANE` (default on): the audio workload gets a worker of its own on an
    /// instance with one virtual SPU.
    pub audio_lane: bool,
    /// `SPURS_DIRECT_NEXT` (default on): a worker runs the pass after its module's return.
    pub direct_next: bool,
    /// `PS3RECOMP_SPURS_WORKER_WAKE` (default on, #819).
    pub worker_wake: bool,
    /// `PS3RECOMP_SPURS_STORE_WAKE=1` (#820).
    pub store_wake: bool,
}

fn flag(name: &str) -> Option<Vec<u8>> {
    std::env::var_os(name).map(|v| v.as_encoded_bytes().to_vec())
}

impl Options {
    #[must_use]
    pub fn from_env() -> Self {
        static O: OnceLock<Options> = OnceLock::new();
        *O.get_or_init(|| Self {
            disabled: flag("PS3_NO_SPURS_PM").is_some(),
            audio_first: flag("SPURS_AUDIO_FIRST").is_none_or(|v| v.first() != Some(&b'0')),
            audio_lane: flag("SPURS_AUDIO_LANE").is_none_or(|v| v.first() != Some(&b'0')),
            direct_next: flag("SPURS_DIRECT_NEXT").is_none_or(|v| v.first() != Some(&b'0')),
            worker_wake: flag("PS3RECOMP_SPURS_WORKER_WAKE")
                .is_none_or(|v| v.first() != Some(&b'0')),
            store_wake: flag("PS3RECOMP_SPURS_STORE_WAKE").as_deref() == Some(b"1"),
        })
    }
}

/// `PS3RECOMP_RSX_RELEASE_LINE_WAKE=1` (#729). Read once.
#[must_use]
pub fn rsx_release_wake() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("PS3RECOMP_RSX_RELEASE_LINE_WAKE").as_deref() == Some(b"1"))
}

/// `SPURS_SHUTDOWN_MS` (default 2000): how long a workload shutdown waits for its running
/// policy modules. Read once.
#[must_use]
pub fn shutdown_limit() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("SPURS_SHUTDOWN_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(2000)
    }))
}

/// Who holds a [`Lock`], and how many threads sleep until it is free.
struct Held {
    on: bool,
    waiting: u32,
}

/// A condition variable that knows whether anyone sleeps on it. `sleepers` changes and is read
/// only under the mutex of the [`Lock`] it is used with, so Relaxed is enough.
struct Bell {
    cv: Condvar,
    sleepers: AtomicU32,
}

impl Bell {
    const fn new() -> Self {
        Self {
            cv: Condvar::new(),
            sleepers: AtomicU32::new(0),
        }
    }
}

/// A lock that may be held across FFI calls: a flag under a mutex. The instance's condition
/// variables use the same mutex, so a wait releases the lock and sleeps in one step.
struct Lock {
    held: Mutex<Held>,
    free: Condvar,
    /// Signal only where someone sleeps (`Options::worker_wake`). Either value is correct at any
    /// time, so Relaxed is enough.
    targeted: AtomicBool,
    #[cfg(test)]
    n: Counts,
}

/// What a lock's users did, for the hand-off tests.
#[cfg(test)]
#[derive(Default)]
struct Counts {
    /// Times the lock was taken.
    taken: AtomicU32,
    /// Condition variable signals (a system call each on Linux and Android).
    signals: AtomicU32,
    /// Threads a signal of a [`Bell`] woke.
    woken: AtomicU32,
    /// Threads that slept until the lock was free.
    blocked: AtomicU32,
}

#[cfg(test)]
impl Counts {
    const fn new() -> Self {
        Self {
            taken: AtomicU32::new(0),
            signals: AtomicU32::new(0),
            woken: AtomicU32::new(0),
            blocked: AtomicU32::new(0),
        }
    }
}

impl Lock {
    const fn new() -> Self {
        Self {
            held: Mutex::new(Held {
                on: false,
                waiting: 0,
            }),
            free: Condvar::new(),
            targeted: AtomicBool::new(false),
            #[cfg(test)]
            n: Counts::new(),
        }
    }

    fn inner(&self) -> MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn take(&self, mut g: MutexGuard<'_, Held>) {
        if g.on {
            // Counted until it has the lock: a thread that gets in between signals again.
            g.waiting += 1;
            while g.on {
                #[cfg(test)]
                self.n.blocked.fetch_add(1, Ordering::Relaxed);
                g = self.free.wait(g).unwrap_or_else(PoisonError::into_inner);
            }
            g.waiting -= 1;
        }
        g.on = true;
        #[cfg(test)]
        self.n.taken.fetch_add(1, Ordering::Relaxed);
    }

    /// Marks the lock free, rings `bells`, and says whether `free` needs a signal.
    fn give<'a>(&self, g: &mut Held, bells: impl Iterator<Item = &'a Bell>) -> bool {
        g.on = false;
        for b in bells {
            self.ring(b);
        }
        let signal = g.waiting != 0 || !self.targeted.load(Ordering::Relaxed);
        #[cfg(test)]
        self.n
            .signals
            .fetch_add(u32::from(signal), Ordering::Relaxed);
        signal
    }

    /// Wakes `b`'s sleepers. Called with the mutex held.
    fn ring(&self, b: &Bell) {
        let n = b.sleepers.load(Ordering::Relaxed);
        if n != 0 || !self.targeted.load(Ordering::Relaxed) {
            #[cfg(test)]
            {
                self.n.signals.fetch_add(1, Ordering::Relaxed);
                self.n.woken.fetch_add(n, Ordering::Relaxed);
            }
            b.cv.notify_all();
        }
    }

    fn acquire(&self) {
        self.take(self.inner());
    }

    fn release(&self) {
        self.release_ringing(std::iter::empty());
    }

    /// Releases the lock and wakes the sleepers of `bells`, who find it free: rung while it is
    /// held, they would wake only to sleep again until the release.
    fn release_ringing<'a>(&self, bells: impl Iterator<Item = &'a Bell>) {
        let mut g = self.inner();
        let signal = self.give(&mut g, bells);
        drop(g);
        if signal {
            self.free.notify_one();
        }
    }

    /// Releases the lock, wakes the sleepers of `bells`, sleeps on `b` (at most `limit`), and
    /// takes the lock again. `stay` is asked under the mutex, after which no [`Lock::notify`] can
    /// be missed: true skips the sleep.
    fn wait<'a>(
        &self,
        b: &Bell,
        limit: Option<Duration>,
        bells: impl Iterator<Item = &'a Bell>,
        stay: impl FnOnce() -> bool,
    ) {
        let mut g = self.inner();
        if self.give(&mut g, bells) {
            self.free.notify_one();
        }
        if !stay() {
            b.sleepers.fetch_add(1, Ordering::Relaxed);
            g = match limit {
                Some(t) => {
                    b.cv.wait_timeout(g, t)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0
                }
                None => b.cv.wait(g).unwrap_or_else(PoisonError::into_inner),
            };
            b.sleepers.fetch_sub(1, Ordering::Relaxed);
        }
        self.take(g);
    }

    /// Wakes `b`'s sleepers. Taking the mutex orders this after a sleeper's check of its
    /// predicate (made under the lock, which it gives up only inside the mutex).
    fn notify(&self, b: &Bell) {
        let _g = self.inner();
        self.ring(b);
    }
}

/// Admission and lifecycle state. Touched only under its instance's lock.
#[derive(Debug, Default)]
pub struct State {
    pub nspus: usize,
    pub is2: bool,
    pub stopping: bool,
    pub starting: bool,
    pub active: [u8; MAX_WID],
    pub idle: [u8; MAX_WID],
    pub cursor: u32,
    pub pass_no: u32,
    pub busy: [bool; MAX_SLOTS],
    pub slot_wid: [u32; MAX_SLOTS],
    pub opts: Options,
}

impl State {
    const fn new() -> Self {
        Self {
            nspus: 0,
            is2: false,
            stopping: false,
            starting: false,
            active: [0; MAX_WID],
            idle: [0; MAX_WID],
            cursor: 0,
            pass_no: 0,
            busy: [false; MAX_SLOTS],
            slot_wid: [0; MAX_SLOTS],
            opts: Options {
                audio_lane: false,
                disabled: false,
                audio_first: true,
                direct_next: false,
                worker_wake: false,
                store_wake: false,
            },
        }
    }
}

/// Wakes owed at the next release of an instance's lock: a bit per worker, and [`COORDINATOR`].
pub type Rings = u8;
const COORDINATOR: Rings = 1 << 7;
const _: () = assert!(MAX_SLOTS < 7);

struct Inst {
    lock: Lock,
    /// The coordinator's wake, and the workers' too unless `worker_wake`.
    wake: Bell,
    slot_wake: [Bell; MAX_SLOTS],
    /// A shutdown's wait for its workload's last module ([`wait_idle`]).
    done: Bell,
    /// The instance's guest address (0: free). Published with Release once reserved.
    ea: AtomicU32,
    /// A scheduler is running (read by the commit hooks without the lock).
    live: AtomicBool,
    /// A request-line commit since the coordinator last looked.
    kick: AtomicBool,
    st: UnsafeCell<State>,
    threads: Mutex<Vec<JoinHandle<()>>>,
    host: AtomicPtr<&'static dyn Host>,
}

// SAFETY: `st` is touched only by the holder of `lock`; everything else is a sync type.
unsafe impl Sync for Inst {}

impl Inst {
    const fn new() -> Self {
        Self {
            lock: Lock::new(),
            wake: Bell::new(),
            slot_wake: [const { Bell::new() }; MAX_SLOTS],
            done: Bell::new(),
            ea: AtomicU32::new(0),
            live: AtomicBool::new(false),
            kick: AtomicBool::new(false),
            st: UnsafeCell::new(State::new()),
            threads: Mutex::new(Vec::new()),
            host: AtomicPtr::new(std::ptr::null_mut()),
        }
    }

    /// The admission state.
    ///
    /// # Safety
    /// The caller holds `self.lock`, and drops the reference before giving it up (a wait
    /// included).
    #[allow(
        clippy::mut_from_ref,
        reason = "the instance lock is the exclusive borrow"
    )]
    unsafe fn st(&self) -> &mut State {
        // SAFETY: the caller's contract.
        unsafe { &mut *self.st.get() }
    }

    fn host(&self) -> Option<&'static dyn Host> {
        let p = self.host.load(Ordering::Acquire);
        // SAFETY: only `start` stores it, from a `&'static &'static dyn Host` it leaked.
        unsafe { p.as_ref() }.copied()
    }

    /// The bells of a [`Rings`].
    fn bells(&self, r: Rings) -> impl Iterator<Item = &Bell> {
        self.slot_wake
            .iter()
            .enumerate()
            .filter(move |(sn, _)| r & (1 << sn) != 0)
            .map(|(_, b)| b)
            .chain((r & COORDINATOR != 0).then_some(&self.wake))
    }
}

static INSTS: [Inst; MAX_INST] = [const { Inst::new() }; MAX_INST];
/// Serialises reserving an instance against another reserve.
static DIRECTORY: Mutex<()> = Mutex::new(());
/// The workload registry lock (the C table of workloads), after an instance's lock.
static REGISTRY: Lock = Lock::new();

thread_local! {
    /// Set while this thread makes the scheduler's own writes to a request line, so the
    /// store-wake watch doesn't take them for requests (#820).
    #[allow(clippy::missing_const_for_thread_local, reason = "already const: the lint misfires on emulated-TLS targets (Android)")]
    static SCHED_WRITE: Cell<bool> = const { Cell::new(false) };
}

fn inst(i: usize) -> Option<&'static Inst> {
    INSTS.get(i)
}

/// The index of the instance at `ea`.
#[must_use]
pub fn find(ea: u32) -> Option<usize> {
    if ea == 0 {
        return None;
    }
    INSTS
        .iter()
        .position(|s| s.ea.load(Ordering::Acquire) == ea)
}

/// Why a reserve, a stop or an API lock was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// No such instance (`CELL_SPURS_CORE_ERROR_STAT`).
    Stat,
    /// Starting, stopping or with work running (`CELL_SPURS_CORE_ERROR_BUSY`).
    Busy,
    /// Every instance is in use (`CELL_SPURS_CORE_ERROR_NOMEM`).
    NoMem,
}

/// Reserves an instance for `ea` (its own, or a free one) and marks it starting, before the
/// caller initialises the guest instance.
///
/// # Errors
/// [`Refused::Busy`] while the instance runs or changes state, [`Refused::NoMem`] when every
/// instance is in use.
pub fn reserve(ea: u32) -> Result<usize, Refused> {
    let _d = DIRECTORY.lock().unwrap_or_else(PoisonError::into_inner);
    let i = find(ea)
        .or_else(|| INSTS.iter().position(|s| s.ea.load(Ordering::Acquire) == 0))
        .ok_or(Refused::NoMem)?;
    let s = &INSTS[i];
    s.lock.acquire();
    // SAFETY: the lock is held.
    let st = unsafe { s.st() };
    if s.live.load(Ordering::Relaxed) || st.stopping || st.starting {
        s.lock.release();
        return Err(Refused::Busy);
    }
    st.starting = true;
    s.live.store(true, Ordering::Release);
    s.ea.store(ea, Ordering::Release);
    s.lock.release();
    Ok(i)
}

/// Starts the coordinator and `nspus` workers of a reserved instance, then ends its start. On
/// failure the instance is released.
pub fn start(i: usize, nspus: usize, is2: bool, host: &'static dyn Host, opts: Options) -> bool {
    let Some(s) = inst(i) else { return false };
    let leaked: &'static &'static dyn Host = Box::leak(Box::new(host));
    s.host
        .store(std::ptr::from_ref(leaked).cast_mut(), Ordering::Release);
    s.lock.acquire();
    {
        // SAFETY: the lock is held.
        let st = unsafe { s.st() };
        let starting = st.starting;
        *st = State::new();
        st.starting = starting;
        st.nspus = nspus.clamp(1, MAX_SLOTS);
        st.is2 = is2;
        st.opts = opts;
    }
    s.kick.store(false, Ordering::Relaxed);
    s.lock.targeted.store(opts.worker_wake, Ordering::Relaxed);
    REGISTRY.targeted.store(opts.worker_wake, Ordering::Relaxed);
    s.lock.release();
    if opts.store_wake {
        host.request_watch(i, true);
    }
    let mut ok = true;
    {
        let mut threads = s.threads.lock().unwrap_or_else(PoisonError::into_inner);
        let nspus = nspus.clamp(1, MAX_SLOTS);
        let workers = if opts.audio_lane && nspus == 1 {
            2
        } else {
            nspus
        };
        for sn in 0..workers {
            if let Ok(h) = std::thread::Builder::new()
                .stack_size(1 << 20)
                .spawn(move || worker(i, sn))
            {
                threads.push(h);
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            match std::thread::Builder::new()
                .stack_size(1 << 20)
                .spawn(move || coordinator(i))
            {
                Ok(h) => threads.push(h),
                Err(_) => ok = false,
            }
        }
    }
    if !ok {
        halt(s);
        if opts.store_wake {
            host.request_watch(i, false);
        }
    }
    s.lock.acquire();
    // SAFETY: the lock is held.
    let st = unsafe { s.st() };
    st.starting = false;
    st.stopping = false;
    if !ok {
        s.live.store(false, Ordering::Release);
        s.ea.store(0, Ordering::Release);
    }
    s.lock.release();
    ok
}

/// Stops every thread of an instance whose `stopping` the caller set, and joins them.
fn halt(s: &Inst) {
    s.lock.acquire();
    // SAFETY: the lock is held.
    unsafe { s.st() }.stopping = true;
    s.lock.release_ringing(s.bells(Rings::MAX));
    let threads = std::mem::take(&mut *s.threads.lock().unwrap_or_else(PoisonError::into_inner));
    for h in threads {
        let _ = h.join();
    }
}

/// Stops an instance's scheduler (`cellSpursFinalize`): refused while a policy module runs.
/// The instance stays reserved, stopping, until [`release`].
///
/// # Errors
/// [`Refused::Stat`] for an instance not running at `ea`, [`Refused::Busy`] while it starts,
/// stops or runs a policy module.
pub fn stop(i: usize, ea: u32) -> Result<(), Refused> {
    let Some(s) = inst(i) else {
        return Err(Refused::Stat);
    };
    s.lock.acquire();
    {
        // SAFETY: the lock is held.
        let st = unsafe { s.st() };
        if s.ea.load(Ordering::Relaxed) != ea || !s.live.load(Ordering::Relaxed) {
            s.lock.release();
            return Err(Refused::Stat);
        }
        if st.stopping || st.starting || st.active.iter().any(|&a| a != 0) {
            s.lock.release();
            return Err(Refused::Busy);
        }
    }
    s.lock.release();
    halt(s);
    let store_wake = {
        s.lock.acquire();
        // SAFETY: the lock is held.
        let w = unsafe { s.st() }.opts.store_wake;
        s.live.store(false, Ordering::Release);
        s.lock.release();
        w
    };
    if store_wake && let Some(h) = s.host() {
        h.request_watch(i, false);
    }
    Ok(())
}

/// Frees a stopped instance for reuse.
pub fn release(i: usize) {
    if let Some(s) = inst(i) {
        s.lock.acquire();
        s.ea.store(0, Ordering::Release);
        // SAFETY: the lock is held.
        unsafe { s.st() }.stopping = false;
        s.lock.release();
    }
}

/// Locks a live instance and then the registry, for a change to admission
/// (`spurs_api_lock`).
///
/// # Errors
/// [`Refused::Stat`] for no instance at `ea`, [`Refused::Busy`] while it starts or stops.
pub fn api_lock(ea: u32) -> Result<usize, Refused> {
    let i = find(ea).ok_or(Refused::Stat)?;
    let s = &INSTS[i];
    s.lock.acquire();
    // SAFETY: the lock is held.
    let st = unsafe { s.st() };
    if s.ea.load(Ordering::Relaxed) != ea
        || !s.live.load(Ordering::Relaxed)
        || st.stopping
        || st.starting
    {
        s.lock.release();
        return Err(Refused::Busy);
    }
    REGISTRY.acquire();
    Ok(i)
}

/// Undoes [`api_lock`], waking the coordinator to look at the change.
pub fn api_unlock(i: usize) {
    if let Some(s) = inst(i) {
        REGISTRY.release();
        s.lock.release_ringing(s.bells(COORDINATOR));
    }
}

/// Waits, with [`api_lock`] held, until no policy module of `wid` runs, at most `limit`.
///
/// This is `cellSpursWaitForWorkloadShutdown` (#711). It gives up the registry lock while it waits (a
/// module on its way out takes the instance lock and then the registry's), and returns with
/// both locks released. False at the limit.
pub fn wait_idle(i: usize, wid: usize, limit: Duration) -> bool {
    let Some(s) = inst(i) else { return false };
    REGISTRY.release();
    let deadline = Instant::now() + limit;
    let ok = loop {
        // SAFETY: the instance lock is held (api_lock), and the borrow ends before the wait.
        if unsafe { s.st() }.active.get(wid).is_none_or(|&a| a == 0) {
            break true;
        }
        let now = Instant::now();
        if now >= deadline {
            break false;
        }
        s.lock
            .wait(&s.done, Some(deadline - now), std::iter::empty(), || false);
    };
    s.lock.release();
    ok
}

/// Runs `f` on the admission state of instance `i`.
///
/// # Safety
/// The caller holds the instance's lock ([`api_lock`]).
pub unsafe fn with_state<R>(i: usize, f: impl FnOnce(&mut State) -> R) -> Option<R> {
    // SAFETY: the caller's contract.
    inst(i).map(|s| f(unsafe { s.st() }))
}

/// A write committed to `line` (an SPU atomic, or with #729 an RSX release): wakes the
/// coordinator of an instance whose request line it is.
pub fn line_committed(line: u32) {
    for s in &INSTS {
        let ea = s.ea.load(Ordering::Acquire);
        if ea == 0 || ea & !127 != line || !s.live.load(Ordering::Acquire) {
            continue;
        }
        // A pending kick has its wake already: the coordinator doesn't sleep on one.
        // AcqRel: the coordinator's swap reads this write, so it sees the line's bytes too.
        if !s.kick.swap(true, Ordering::AcqRel) || !s.lock.targeted.load(Ordering::Relaxed) {
            s.lock.notify(&s.wake);
        }
    }
}

/// The request-line watch fired (#820): a wake hint unless the scheduler made the write.
pub fn request_written(i: usize) {
    if SCHED_WRITE.with(Cell::get) {
        return;
    }
    if let Some(s) = inst(i) {
        // A pending kick has its wake already.
        if !s.kick.swap(true, Ordering::AcqRel) {
            s.lock.notify(&s.wake);
        }
    }
}

/// One pass over the free slots, `first` before the others.
///
/// The audio workload goes first, then every workload from the round-robin cursor, each slot
/// taking the first workload admitted. Called with the instance and registry locks held, by the
/// coordinator, and by a worker for its own slot first. Returns the slots filled, a bit each.
pub fn offer(
    i: usize,
    st: &mut State,
    kick_pass: bool,
    first: Option<usize>,
    host: &dyn Host,
) -> Rings {
    let mut claims: Rings = 0;
    if !kick_pass {
        st.pass_no = st.pass_no.wrapping_add(1);
    }
    let enabled = host.enabled(i);
    let nwid: u32 = if st.is2 { 32 } else { 16 };
    // With a slot of its own the audio workload leaves the others alone.
    let own = st.audio_slot().zip(host.audio_wid(i));
    if let Some((sn, aw)) = own
        && !st.busy[sn]
        && try_claim(i, st, sn, aw, kick_pass, enabled, host)
    {
        claims |= 1 << sn;
    }
    let shared = 0..st.nspus;
    let first = first.filter(|sn| shared.contains(sn));
    for sn in first.into_iter().chain(shared) {
        if st.busy[sn] {
            continue;
        }
        if st.opts.audio_first
            && own.is_none()
            && let Some(aw) = host.audio_wid(i)
            && try_claim(i, st, sn, aw, kick_pass, enabled, host)
        {
            claims |= 1 << sn;
            continue;
        }
        for _ in 0..nwid {
            let wid = st.cursor % nwid;
            st.cursor = (wid + 1) % nwid;
            if own.is_some_and(|(_, aw)| aw == wid) {
                continue;
            }
            // Beside the sound's own slot, only what is requested: probes never got the one slot
            // while the sound had it first, and in A Crack in Time each finds nothing in 3 ms.
            if try_claim(i, st, sn, wid, kick_pass || own.is_some(), enabled, host) {
                claims |= 1 << sn;
                break;
            }
        }
    }
    claims
}

impl State {
    /// The slot only the audio workload takes, once it is known: one past the instance's own.
    /// Only where the instance has a single virtual SPU for everything.
    #[must_use]
    pub const fn audio_slot(&self) -> Option<usize> {
        if self.opts.audio_lane && self.nspus == 1 {
            Some(self.nspus)
        } else {
            None
        }
    }
}

fn try_claim(
    i: usize,
    st: &mut State,
    sn: usize,
    wid: u32,
    kick_pass: bool,
    enabled: u32,
    host: &dyn Host,
) -> bool {
    let Some(w) = usize::try_from(wid).ok().filter(|&w| w < MAX_WID) else {
        return false;
    };
    let ctx = ClaimCtx {
        kick_pass,
        pass_no: st.pass_no,
        idle: u32::from(st.idle[w]),
        active: u32::from(st.active[w]),
        enabled,
    };
    match host.claim(i, sn, wid, ctx) {
        Admit::No => false,
        a => {
            if a == Admit::Kicked {
                st.idle[w] = 0;
            }
            st.active[w] = st.active[w].saturating_add(1);
            host.contention(i, wid, u32::from(st.active[w]));
            st.busy[sn] = true;
            st.slot_wid[sn] = wid;
            true
        }
    }
}

/// A policy module returned on slot `sn`: its contention drops, and its idle back-off resets
/// if it polled for work or doubles (to the cap) if it found none.
pub fn returned(i: usize, st: &mut State, sn: usize, polls: u32, host: &dyn Host) {
    let wid = st.slot_wid[sn];
    let w = usize::try_from(wid).unwrap_or(0).min(MAX_WID - 1);
    st.active[w] = st.active[w].saturating_sub(1);
    host.contention(i, wid, u32::from(st.active[w]));
    if polls != 0 {
        st.idle[w] = 0;
    } else if u32::from(st.idle[w]) < idle_max() {
        st.idle[w] += 1;
    }
    st.busy[sn] = false;
}

fn coordinator(i: usize) {
    let s = &INSTS[i];
    let Some(host) = s.host() else { return };
    host.kernel_enter(i);
    SCHED_WRITE.with(|w| w.set(true));
    let mut kick_run = 0u32;
    let mut owed: Rings = 0;
    s.lock.acquire();
    loop {
        // SAFETY: the lock is held; each borrow ends before a wait.
        if unsafe { s.st() }.stopping {
            break;
        }
        // A request line committed during the last pass: look again now. Such a pass
        // serves only requested workloads and leaves pass_no alone, so idle probes keep
        // their cadence; every 16th kick pass in a row is a full one.
        let kick_pass = if s.kick.swap(false, Ordering::AcqRel) {
            for b in s.bells(std::mem::take(&mut owed)) {
                s.lock.notify(b);
            }
            kick_run += 1;
            kick_run < 16
        } else {
            // Relaxed: a commit since the swap above either is seen here or, taking the mutex
            // after this, finds the coordinator asleep and wakes it.
            let rings = s.bells(std::mem::take(&mut owed));
            s.lock.wait(&s.wake, Some(pass_time()), rings, || {
                s.kick.load(Ordering::Relaxed)
            });
            // This full pass reads the line after any commit that woke it. A swap, not a store:
            // a commit that found the kick pending sent no wake, and its bytes are seen through
            // the value read here.
            s.kick.swap(false, Ordering::AcqRel);
            false
        };
        if !kick_pass {
            kick_run = 0;
        }
        // SAFETY: the lock is held.
        let st = unsafe { s.st() };
        if st.stopping {
            break;
        }
        if st.opts.disabled {
            continue;
        }
        REGISTRY.acquire();
        let claims = offer(i, st, kick_pass, None, host);
        REGISTRY.release();
        if st.opts.worker_wake {
            owed |= claims;
        } else {
            for _ in 0..claims.count_ones() {
                s.lock.notify(&s.wake);
            }
        }
    }
    s.lock.release_ringing(s.bells(owed));
}

/// The sound's own worker takes its workload again at once, on the terms the coordinator's next
/// pass would give it: the mixer is a chain of a dozen or more modules per block, and going
/// through the coordinator put two thread wakes between each two. Called with the instance's lock
/// held.
fn again(i: usize, st: &mut State, sn: usize, host: &dyn Host) -> bool {
    if st.stopping || st.opts.disabled {
        return false;
    }
    let Some(aw) = host.audio_wid(i) else {
        return false;
    };
    // A module that found nothing waits for a request or the coordinator's next probe.
    let requests_only = st.idle.get(aw as usize).is_none_or(|&n| n != 0);
    REGISTRY.acquire();
    let enabled = host.enabled(i);
    let claimed = try_claim(i, st, sn, aw, requests_only, enabled, host);
    REGISTRY.release();
    claimed
}

fn worker(i: usize, sn: usize) {
    let s = &INSTS[i];
    let Some(host) = s.host() else { return };
    host.worker_enter(i, sn);
    // Raised only while it runs the audio workload (super::lane_prio).
    let mut lane = super::lane_prio::Lane::current();
    s.lock.acquire();
    // SAFETY: the lock is held.
    let own_lane = unsafe { s.st() }.audio_slot() == Some(sn);
    let mut raised = false;
    let mut owed: Rings = 0;
    loop {
        // SAFETY: the lock is held; each borrow ends before a wait.
        let (busy, stopping, own, wid) = {
            let st = unsafe { s.st() };
            (
                st.busy[sn],
                st.stopping,
                st.opts.worker_wake,
                st.slot_wid[sn],
            )
        };
        if !busy && stopping {
            break;
        }
        if !busy {
            let rings = s.bells(std::mem::take(&mut owed));
            let bell = if own { &s.slot_wake[sn] } else { &s.wake };
            s.lock.wait(bell, None, rings, || false);
            continue;
        }
        let aw = host.audio_wid(i);
        let audio = aw == Some(wid);
        s.lock.release_ringing(s.bells(std::mem::take(&mut owed)));
        // The audio workload's own worker stays raised, so it also wakes ahead of the others.
        if !(own_lane && raised) {
            lane.before_run(audio);
        }
        raised = audio;
        let began = Instant::now();
        SCHED_WRITE.with(|w| w.set(false)); // the module's own writes are requests
        let polls = host.run(i, sn);
        if !own_lane {
            lane.after_run(audio);
        }
        if aw.is_some() {
            SHARE.ran(audio, began.elapsed());
        }
        s.lock.acquire();
        SCHED_WRITE.with(|w| w.set(true)); // the bookkeeping below
        // SAFETY: the lock is held; the borrow ends here.
        let last = {
            let st = unsafe { s.st() };
            returned(i, st, sn, polls, host);
            st.active.get(wid as usize).is_none_or(|&a| a == 0)
        };
        // A shutdown waiting on this workload. It counted itself before giving up the lock this
        // thread took since, so Relaxed sees it.
        if last && s.done.sleepers.load(Ordering::Relaxed) != 0 {
            s.lock.notify(&s.done);
        }
        // SAFETY: the lock is held.
        if own_lane && again(i, unsafe { s.st() }, sn, host) {
            continue;
        }
        // Contention changed and a slot is free: a pass is due. Run here it leaves nothing for
        // the coordinator, whose own requests (`Inst::kick`) stay pending and wake it as ever.
        // SAFETY: the lock is held.
        let st = unsafe { s.st() };
        let rings = if st.opts.direct_next && !st.stopping && !st.opts.disabled {
            REGISTRY.acquire();
            let claims = offer(i, st, false, Some(sn), host);
            REGISTRY.release();
            claims & !(1 << sn)
        } else {
            COORDINATOR
        };
        if own {
            owed |= rings;
        } else if rings != 0 {
            s.lock.notify(&s.wake);
        }
    }
    s.lock.release_ringing(s.bells(owed));
    host.worker_exit(i, sn);
}

/// What the sound's instance ran since the last report, sound and everything else: runs, time in
/// all and the longest, in microseconds.
struct Share([[AtomicU64; 3]; 2]);

static SHARE: Share = Share([const { [const { AtomicU64::new(0) }; 3] }; 2]);

impl Share {
    fn ran(&self, audio: bool, t: Duration) {
        let us = u64::try_from(t.as_micros()).unwrap_or(u64::MAX);
        let [runs, sum, longest] = &self.0[usize::from(audio)];
        runs.fetch_add(1, Ordering::Relaxed);
        sum.fetch_add(us, Ordering::Relaxed);
        longest.fetch_max(us, Ordering::Relaxed);
    }

    fn take(&self) -> Option<String> {
        let [other, sound] = [0, 1].map(|k| {
            let [runs, sum, longest] = [0, 1, 2].map(|n| self.0[k][n].swap(0, Ordering::Relaxed));
            (runs, sum / 1000, longest as f64 / 1000.0)
        });
        (sound.0 != 0).then(|| {
            format!(
                "[cellSpurs] sound's SPU: sound {} runs, {} ms, longest {:.1} ms; other jobs {} runs, {} ms, longest {:.1} ms",
                sound.0, sound.1, sound.2, other.0, other.1, other.2
            )
        })
    }
}

/// The log line on who used the sound's virtual SPU since the last call; none without sound.
pub fn sound_share() -> Option<String> {
    SHARE.take()
}

/// Policy modules of `wid` running on instance `i`.
///
/// # Safety
/// The caller holds the instance's lock ([`api_lock`]).
#[must_use]
pub unsafe fn active(i: usize, wid: usize) -> u32 {
    // SAFETY: the caller's contract.
    unsafe { with_state(i, |st| st.active.get(wid).copied().map_or(0, u32::from)) }.unwrap_or(0)
}

/// Probes `wid` (`None`: every workload) again from the next pass.
///
/// # Safety
/// The caller holds the instance's lock ([`api_lock`]).
pub unsafe fn idle_reset(i: usize, wid: Option<usize>) {
    // SAFETY: the caller's contract.
    unsafe {
        with_state(i, |st| match wid {
            Some(w) if w < MAX_WID => st.idle[w] = 0,
            Some(_) => {}
            None => st.idle = [0; MAX_WID],
        });
    }
}

/// Runs `f` under the workload registry lock alone (a finalize dropping the instance's
/// workloads). Never called while holding it from [`api_lock`].
pub fn with_registry<R>(f: impl FnOnce() -> R) -> R {
    struct Held;
    impl Drop for Held {
        fn drop(&mut self) {
            REGISTRY.release();
        }
    }
    REGISTRY.acquire();
    let _held = Held; // released on a panic too
    f()
}

/// The request-line watch's callback (#820): `inst` is the instance index cast to a pointer.
pub extern "C" fn request_watch_fired(inst: *mut std::ffi::c_void) {
    let i = inst.addr();
    if i < MAX_INST {
        request_written(i);
    }
}

pub mod ffi {
    //! The C side. Nothing here panics.

    /// `void ph_spurs_rsx_release(uint32_t ea)`: an RSX semaphore release into main memory
    /// at `ea` (#729; does nothing unless `PS3RECOMP_RSX_RELEASE_LINE_WAKE=1`).
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_spurs_rsx_release(ea: u32) {
        if super::rsx_release_wake() {
            super::line_committed(ea & !127);
        }
    }
}

#[cfg(test)]
mod tests;
