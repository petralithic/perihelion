//! PPU threads: `sys_ppu_thread_*`.
//!
//! A guest thread is a host thread that runs lifted code on a [`PpuContext`]. The table has 64
//! slots, and a thread's id is its slot plus one; the main thread has slot 0.
//!
//! **Who may free a slot.** A thread touches its slot for the last time in [`Table::ended`],
//! under the table's lock, after its guest code is done. That one step either frees the slot
//! (nobody will join) or marks the thread ended for whoever joins, detaches or, when the table
//! is full, reclaims it. So a slot is never freed under a thread that still runs, whichever
//! way the thread left: returning from its first function, or `sys_ppu_thread_exit` from deep
//! inside, which goes back to the thread's start first ([`crate::jump`]).

use std::cell::{Cell, UnsafeCell};
use std::ffi::{CString, c_void};
use std::ptr::null_mut;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use super::cell::{EAGAIN, EDEADLK, EINVAL, ESRCH, OK};
use crate::hle::err;
use crate::jump;
use crate::ppu::context::PpuContext;
use crate::ppu::dispatch::Lifted;

const ENOMEM: i32 = err(0x8001_0004);

/// Thread slots.
pub const MAX: usize = 64;
/// The main thread's id.
pub const MAIN: u64 = 1;
/// The host stack of a guest thread: lifted calls are host calls, and guest call chains run
/// deep. Reserved, not committed.
const HOST_STACK: usize = 256 << 20;
/// What a thread outside the table is said to run at.
const DEFAULT_PRIORITY: i32 = 1000;
/// `SYS_PPU_THREAD_CREATE_JOINABLE`.
const JOINABLE: u64 = 1;
/// `SYS_PPU_THREAD_CREATE_INTERRUPT`: the thread waits until an interrupt it is bound to runs it.
const INTERRUPT: u64 = 2;
/// The guest stack a creator that asks for 0 gets, and the least anyone gets.
const DEFAULT_STACK: u32 = 0x10_0000;
const MIN_STACK: u32 = 0x4000;

/// A guest stack: its lowest address and size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Stack {
    at: u32,
    size: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Free,
    /// `joining`: a join waits for it, and nobody else may.
    Running {
        joinable: bool,
        joining: bool,
    },
    /// Its code is done and nobody has joined it yet; the exit status.
    Ended {
        status: u64,
        joining: bool,
    },
}

#[derive(Debug, Clone)]
struct Slot {
    state: State,
    /// Some thread has had this slot, so its id means a thread that is gone, not one the
    /// table never knew.
    used: bool,
    priority: i32,
    stack: Stack,
    name: String,
}

impl Slot {
    const EMPTY: Self = Self {
        state: State::Free,
        used: false,
        priority: 0,
        stack: Stack { at: 0, size: 0 },
        name: String::new(),
    };
}

struct Table {
    slots: [Slot; MAX],
    /// Where the search for a free slot starts: after the last one given, so an id comes back
    /// only after the other 63 have been used. A Crack in Time asks after a finished save
    /// thread by its id until the answer is `ESRCH`; an id reused at once would keep that wait
    /// going for as long as the new thread lives.
    next: usize,
    /// Stacks of threads that are gone. The stack region itself is never given back.
    stacks: Vec<Stack>,
    /// The main thread's stack.
    main_stack: Stack,
}

/// What a thread that starts needs.
#[derive(Debug, PartialEq, Eq)]
struct Started {
    slot: usize,
    stack: Stack,
}

/// The answer to a join: the status, or a wait for the thread to end.
#[derive(Debug, PartialEq, Eq)]
enum Join {
    Done(u64),
    Wait,
}

impl Table {
    const fn new() -> Self {
        Self {
            slots: [const { Slot::EMPTY }; MAX],
            next: 0,
            stacks: Vec::new(),
            main_stack: Stack {
                at: crate::vm::STACK_BASE,
                size: DEFAULT_STACK,
            },
        }
    }

    fn index(tid: u64) -> Option<usize> {
        usize::try_from(tid.checked_sub(1)?)
            .ok()
            .filter(|&i| i < MAX)
    }

    /// The slot of a thread that is in the table, ended ones included.
    fn slot(&mut self, tid: u64) -> Option<&mut Slot> {
        let s = &mut self.slots[Self::index(tid)?];
        (s.state != State::Free).then_some(s)
    }

    fn free(&mut self, i: usize) {
        let s = &mut self.slots[i];
        s.state = State::Free;
        let stack = std::mem::take(&mut s.stack);
        if stack.size != 0 {
            self.stacks.push(stack);
        }
    }

    /// A slot for a new thread, never the main thread's: a free one, or, with none left, that of an ended thread nobody
    /// has joined. lv2 would refuse the thread there; games that never join theirs would then
    /// stop after a while.
    fn take_slot(&mut self) -> Option<usize> {
        let order = || (0..MAX).map(|n| (self.next + n) % MAX).filter(|&i| i != 0);
        let free = order().find(|&i| self.slots[i].state == State::Free);
        let slot = free.or_else(|| {
            order().find(|&i| matches!(self.slots[i].state, State::Ended { joining: false, .. }))
        })?;
        if free.is_none() {
            eprintln!(
                "[SYS] thread table full: taking tid {} \"{}\" (ended, never joined)",
                slot + 1,
                self.slots[slot].name
            );
            self.free(slot);
        }
        self.next = (slot + 1) % MAX;
        Some(slot)
    }

    /// A stack of at least `size` bytes: the smallest that fits of the ones given back, or a
    /// new one from `fresh`.
    fn take_stack(&mut self, size: u32, fresh: impl FnOnce(u32) -> Option<Stack>) -> Option<Stack> {
        let best = (0..self.stacks.len())
            .filter(|&i| self.stacks[i].size >= size)
            .min_by_key(|&i| self.stacks[i].size);
        match best {
            Some(i) => Some(self.stacks.swap_remove(i)),
            None => fresh(size),
        }
    }

    fn create(
        &mut self,
        priority: i32,
        stack_size: u32,
        joinable: bool,
        name: String,
        fresh: impl FnOnce(u32) -> Option<Stack>,
    ) -> Result<Started, i32> {
        let slot = self.take_slot().ok_or(EAGAIN)?;
        let size = if stack_size == 0 {
            DEFAULT_STACK
        } else {
            stack_size.max(MIN_STACK)
        };
        let stack = self.take_stack(size, fresh).ok_or(ENOMEM)?;
        self.slots[slot] = Slot {
            state: State::Running {
                joinable,
                joining: false,
            },
            used: true,
            priority,
            stack,
            name,
        };
        Ok(Started { slot, stack })
    }

    /// The thread's last use of its slot. True when a join waits for it.
    fn ended(&mut self, slot: usize, status: u64) -> bool {
        match self.slots[slot].state {
            State::Running {
                joinable: true,
                joining,
            } => {
                self.slots[slot].state = State::Ended { status, joining };
                joining
            }
            _ => {
                self.free(slot);
                false
            }
        }
    }

    /// Starts a join of `tid` by `caller`, or answers it if the thread has ended.
    fn join(&mut self, caller: u64, tid: u64) -> Result<Join, i32> {
        if tid == caller {
            return Err(EDEADLK);
        }
        let i = Self::index(tid).ok_or(ESRCH)?;
        match &mut self.slots[i].state {
            State::Free => Err(ESRCH),
            State::Running {
                joinable: true,
                joining: joining @ false,
            } => {
                *joining = true;
                Ok(Join::Wait)
            }
            &mut State::Ended {
                status,
                joining: false,
            } => {
                self.free(i);
                Ok(Join::Done(status))
            }
            State::Running { .. } | State::Ended { .. } => Err(EINVAL),
        }
    }

    /// The status of the thread a [`Join::Wait`] is for, once it has ended.
    fn joined(&mut self, tid: u64) -> Option<u64> {
        let i = Self::index(tid)?;
        let State::Ended { status, .. } = self.slots[i].state else {
            return None;
        };
        self.free(i);
        Some(status)
    }

    /// Nobody will join `tid`: an ended thread's slot is free at once, a running one's when it
    /// ends. A thread someone waits for stays theirs.
    fn detach(&mut self, tid: u64) -> i32 {
        let Some(i) = Self::index(tid) else {
            return ESRCH;
        };
        match &mut self.slots[i].state {
            State::Free => ESRCH,
            State::Running { joining: true, .. } | State::Ended { joining: true, .. } => EINVAL,
            State::Running { joinable, .. } => {
                *joinable = false;
                OK
            }
            State::Ended { .. } => {
                self.free(i);
                OK
            }
        }
    }

    /// A thread's priority. One the table never knew is said to run at the default, since
    /// engines ask for their own at startup and give up on an error; one that has ended is
    /// gone.
    fn priority(&self, tid: u64) -> Result<i32, i32> {
        let Some(s) = Self::index(tid).map(|i| &self.slots[i]) else {
            return Ok(DEFAULT_PRIORITY);
        };
        match s.state {
            State::Running { .. } => Ok(s.priority),
            State::Free if !s.used => Ok(DEFAULT_PRIORITY),
            State::Free | State::Ended { .. } => Err(ESRCH),
        }
    }

    fn set_priority(&mut self, tid: u64, priority: i32) -> i32 {
        self.slot(tid).map_or(ESRCH, |s| {
            s.priority = priority;
            OK
        })
    }

    /// Whether `tid` runs and can be joined.
    fn joinable(&self, tid: u64) -> bool {
        Self::index(tid)
            .is_some_and(|i| matches!(self.slots[i].state, State::Running { joinable: true, .. }))
    }

    fn rename(&mut self, tid: u64, name: String) -> i32 {
        self.slot(tid).map_or(ESRCH, |s| {
            s.name = name;
            OK
        })
    }

    fn stack(&self, tid: u64) -> Stack {
        Self::index(tid)
            .map(|i| self.slots[i].stack)
            .filter(|s| s.size != 0)
            .unwrap_or(self.main_stack)
    }
}

static TABLE: Mutex<Table> = Mutex::new(Table::new());
/// Signalled, with the table locked, when a thread with that slot's join waiting ends.
static ENDED: [Condvar; MAX] = [const { Condvar::new() }; MAX];

fn table() -> MutexGuard<'static, Table> {
    TABLE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The register files. They never move and are never freed: the reservation code keeps their
/// addresses for good (`ppu_resv_register`).
struct Contexts([UnsafeCell<PpuContext>; MAX]);

// SAFETY: a context belongs to the thread in its slot, and to `create` before that thread
// starts. Other threads read a reservation address (atomically) and, for a stack dump,
// registers that may be out of date.
unsafe impl Sync for Contexts {}

static CONTEXTS: Contexts = Contexts([const { UnsafeCell::new(PpuContext::zeroed()) }; MAX]);

thread_local! {
    /// Where `sys_ppu_thread_exit` leaves this thread's guest code to: null on a thread that
    /// is not a created guest thread.
    static WAY_OUT: Cell<*mut c_void> = const { Cell::new(null_mut()) };
    /// The status it left with.
    static LEFT_WITH: Cell<u64> = const { Cell::new(0) };
    /// This thread runs for an interrupt it has not ended yet.
    static SERVING: Cell<bool> = const { Cell::new(false) };
}

/// The guest's top priorities (0 is the highest, 3071 the lowest) are its audio and I/O
/// threads: they sleep between short jobs, and on a busy machine they wake too late at the
/// host's normal level. A Crack in Time's streaming threads run at 401.
const URGENT: i32 = 512;
/// The nice value those get on Linux and Android (Windows raises them one level; on Apple
/// systems a thread's class goes by its name, see [`crate::thread`]).
const URGENT_NICE: i32 = -5;

/// Nice values the game chose for threads by the start of their name.
static NAMED: Mutex<Vec<(&'static str, i32)>> = Mutex::new(Vec::new());

/// For the game, before its program starts: threads whose name starts with `prefix` run at
/// `nice` on Linux and Android, whatever their guest priority. The first match counts. The
/// system may refuse a value below 0, and the thread then stays as it is.
pub fn nice_by_name(prefix: &'static str, nice: i32) {
    NAMED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push((prefix, nice));
}

/// The nice value for a new thread, 0 for the usual.
fn nice(name: &str, priority: i32, named: &[(&str, i32)]) -> i32 {
    named
        .iter()
        .find(|(prefix, _)| name.starts_with(prefix))
        .map_or(if priority < URGENT { URGENT_NICE } else { 0 }, |&(_, n)| n)
}

/// What a new thread runs with.
struct Start {
    nice: i32,
    slot: usize,
    interrupt: bool,
    entry: Lifted,
    name: String,
    host_name: CString,
}

fn thread_main(start: Start) {
    let Start {
        nice,
        slot,
        interrupt,
        entry,
        name,
        host_name,
    } = start;
    let ctx = CONTEXTS.0[slot].get();
    let tid = slot as u64 + 1;
    crate::thread::thread_started(&host_name);
    host::started(ctx, nice);
    // Aphelion's Android scheduler and its route tool read this line and the one in `create`:
    // together they say which host thread runs which guest thread.
    // SAFETY: this thread's context.
    let descriptor = unsafe { (*ctx).cia };
    eprintln!(
        "[THREAD {tid}] host thread started, entry={descriptor:#010X} hosttid={}",
        crate::thread::host_id()
    );
    crate::tprof::ps3_tprof_thread(b'P' as std::ffi::c_char, tid as u32);
    let status = if interrupt {
        serve(ctx, entry, tid)
    } else {
        run(ctx, entry).1
    };
    crate::tprof::ps3_tprof_thread_exit();
    eprintln!("[SYS] thread {tid} \"{name}\" ended, status {status:#X}");
    let mut t = table();
    if t.ended(slot, status) {
        ENDED[slot].notify_all();
    }
}

/// Runs `entry` once for each interrupt the thread is bound to, until it is bound no longer or
/// exits; the exit status.
fn serve(ctx: *mut PpuContext, entry: Lifted, tid: u64) -> u64 {
    use crate::spu::raw::interrupts;
    // SAFETY: this thread's context.
    let (descriptor, stack, toc) = unsafe { ((*ctx).cia, (*ctx).gpr[1], (*ctx).gpr[2]) };
    let mut bound = false;
    while let Some(argument) = interrupts::wait(tid, &mut bound) {
        // SAFETY: as above.
        unsafe {
            let c = &mut *ctx;
            c.cia = descriptor;
            c.gpr[1..4].copy_from_slice(&[stack, toc, argument]);
        }
        SERVING.set(true);
        let (left, status) = run(ctx, entry);
        // Whoever left the run without ending the interrupt left the thread.
        if SERVING.replace(false) && left {
            interrupts::thread_ended(tid);
            return status;
        }
    }
    0
}

/// `sys_interrupt_thread_eoi`: ends the calling thread's run for an interrupt. Returns only on a
/// thread that serves none.
///
/// # Safety
/// As [`exit`].
pub(crate) unsafe fn end_of_interrupt() {
    if SERVING.replace(false) {
        // SAFETY: `run` is under way on this thread, as `serve` says; the rest is the caller's
        // contract.
        unsafe { jump::leave(WAY_OUT.get()) }
    }
}

/// Runs `entry` until it returns or the thread leaves it; whether it left, and the status.
fn run(ctx: *mut PpuContext, entry: Lifted) -> (bool, u64) {
    struct Call(*mut PpuContext, Lifted);
    unsafe extern "C-unwind" fn body(call: *mut c_void) {
        // SAFETY: `run` passes its own `Call`, and the context is this thread's.
        unsafe {
            let call = &*call.cast::<Call>();
            (call.1)(call.0);
        }
    }
    let mut call = Call(ctx, entry);
    let way_out = WAY_OUT.with(Cell::as_ptr);
    // SAFETY: the thread-local outlives the call, and nothing below owns anything that has to be
    // dropped when `exit` cuts it short.
    let left = unsafe { jump::catch(body, (&raw mut call).cast(), way_out) };
    WAY_OUT.set(null_mut());
    let status = if left {
        LEFT_WITH.get()
    } else {
        // SAFETY: this thread's context.
        unsafe { (*ctx).gpr[3] }
    };
    (left, status)
}

#[allow(
    clippy::too_many_arguments,
    reason = "what the guest passes, one for one"
)]
/// Creates a thread at descriptor `entry` with `arg` in r3 and the creator's table of contents,
/// and starts it. `flags` are [`JOINABLE`] and [`INTERRUPT`]. `created` hears the id before the
/// thread runs.
fn create(
    entry: u64,
    arg: u64,
    toc: u64,
    priority: i32,
    stack_size: u32,
    flags: u64,
    name: &str,
    created: impl FnOnce(u64),
) -> i32 {
    let (joinable, interrupt) = (flags & JOINABLE != 0, flags & INTERRUPT != 0);
    let new = table().create(
        priority,
        stack_size,
        joinable,
        name.to_owned(),
        host::new_stack,
    );
    let Started { slot, stack } = match new {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[SYS] sys_ppu_thread_create \"{name}\": refused ({e:#010X})");
            return e;
        }
    };
    let tid = slot as u64 + 1;
    let mut ctx = PpuContext::zeroed();
    ctx.cia = entry;
    // The least frame the ABI allows below the stack's top.
    ctx.gpr[1] = u64::from((stack.at + stack.size - 48) & !0xF);
    ctx.gpr[2] = toc;
    ctx.gpr[3] = arg;
    ctx.thread_id = tid;
    // SAFETY: the slot is this call's until the thread starts.
    unsafe { CONTEXTS.0[slot].get().write(ctx) };
    created(tid);
    crate::ftrace::name(tid as u32, name);
    eprintln!(
        "[SYS] sys_ppu_thread_create tid={tid} name=\"{name}\" entry={entry:#010X} arg={arg:#X} \
         stack={:#X} prio={priority} joinable={joinable} interrupt={interrupt}",
        stack.size
    );
    // "ppu main" is the main thread's own (its class goes by the name).
    let suffix = if name == "main" { " (guest)" } else { "" };
    let host_name: String = format!("ppu {name}{suffix}").replace('\0', "");
    let nice = nice(
        name,
        priority,
        &NAMED.lock().unwrap_or_else(PoisonError::into_inner),
    );
    let spawn = |stack: Option<usize>| {
        let start = Start {
            nice,
            slot,
            interrupt,
            entry: host::ENTRY,
            name: name.to_owned(),
            host_name: CString::new(host_name.as_str()).unwrap_or_default(),
        };
        let mut b = std::thread::Builder::new().name(host_name.clone());
        if let Some(size) = stack {
            b = b.stack_size(size);
        }
        b.spawn(move || thread_main(start))
    };
    // A host that will not reserve that much gets the thread on a default stack: a shallow
    // one runs fine there.
    let host_thread = spawn(Some(HOST_STACK)).or_else(|e| {
        eprintln!(
            "[SYS] tid={tid}: no {} MB host stack ({e}), using the default",
            HOST_STACK >> 20
        );
        spawn(None)
    });
    match host_thread {
        Ok(h) => {
            host::raise(&h, priority);
            OK
        }
        Err(e) => {
            eprintln!("[SYS] tid={tid}: no host thread: {e}");
            table().free(slot);
            EAGAIN
        }
    }
}

/// Ends the calling guest thread. Returns only on the main thread, which has no start to go
/// back to: its program runs on, as before.
///
/// # Safety
/// Called from guest code, with nothing on this thread's stack below its start that has to be
/// dropped.
unsafe fn exit(tid: u64, status: u64) {
    let way_out = WAY_OUT.get();
    if way_out.is_null() {
        if tid == MAIN {
            // Gone for whoever asks after it, and its slot is never given to another thread.
            let mut t = table();
            if let Some(s) = t.slot(MAIN) {
                s.state = State::Ended {
                    status,
                    joining: true,
                };
            }
        }
        return;
    }
    LEFT_WITH.set(status);
    // SAFETY: `run` on this thread set the way out and has not returned; the rest is the
    // caller's contract.
    unsafe { jump::leave(way_out) }
}

/// Waits for `tid` to end; its exit status.
fn join(caller: u64, tid: u64) -> Result<u64, i32> {
    let mut t = table();
    if let Join::Done(status) = t.join(caller, tid)? {
        return Ok(status);
    }
    // The thread is found, so its id is a slot's.
    let ended = &ENDED[tid as usize - 1];
    loop {
        t = ended.wait(t).unwrap_or_else(PoisonError::into_inner);
        if let Some(status) = t.joined(tid) {
            return Ok(status);
        }
    }
}

/// Takes slot 0 for the main thread, with its priority and stack; its id.
pub fn register_main(priority: i32, stack_at: u32, stack_size: u32) -> u64 {
    let mut t = table();
    t.main_stack = Stack {
        at: stack_at,
        size: stack_size,
    };
    t.slots[0] = Slot {
        state: State::Running {
            joinable: false,
            joining: false,
        },
        used: true,
        priority,
        stack: Stack::default(),
        name: "main".to_owned(),
    };
    drop(t);
    crate::ftrace::name(MAIN as u32, "main");
    crate::tprof::ps3_tprof_thread(b'P' as std::ffi::c_char, MAIN as u32);
    if let Ok(name) = CString::new("ppu main") {
        crate::thread::thread_started(&name);
    }
    MAIN
}

/// Prints where every running guest thread is, for a game that has stopped: the created ones,
/// after `main`, the main thread's context, if there is one.
pub fn dump_stacks(main: Option<&PpuContext>) {
    if let Some(c) = main {
        crate::ppu::dump::guest_stack(c, "stall main");
    }
    let running: Vec<(usize, String)> = {
        let t = table();
        (1..MAX)
            .filter(|&i| matches!(t.slots[i].state, State::Running { .. }))
            .map(|i| (i, t.slots[i].name.clone()))
            .collect()
    };
    for (i, name) in running {
        // SAFETY: contexts are never freed; a value read while its thread writes it is only
        // printed.
        let ctx = unsafe { &*CONTEXTS.0[i].get() };
        crate::ppu::dump::guest_stack(ctx, &format!("stall tid {} {name}", i + 1));
    }
}

#[cfg(not(test))]
mod host {
    //! What a thread needs from the host and the rest of the runtime.
    use super::{Lifted, Mutex, PoisonError, PpuContext, Stack};
    use crate::vm::StackAlloc;
    use std::thread::JoinHandle;

    pub const ENTRY: Lifted = crate::ppu::start::thread_entry;

    pub fn new_stack(size: u32) -> Option<Stack> {
        static REGION: Mutex<StackAlloc> = Mutex::new(StackAlloc::new());
        let size = size.checked_next_multiple_of(crate::vm::host_page_size())?;
        let at = REGION
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .allocate(size)?;
        Some(Stack { at, size })
    }

    /// On the new thread, before its guest code.
    pub fn started(ctx: *mut PpuContext, nice: i32) {
        unsafe extern "C" {
            fn ppu_resv_register(ctx: *mut PpuContext);
        }
        // Room for the crash handler when a guest call chain overflows the stack.
        #[cfg(windows)]
        // SAFETY: a plain call about this thread.
        unsafe {
            let mut bytes = 256 * 1024;
            windows_sys::Win32::System::Threading::SetThreadStackGuarantee(&raw mut bytes);
        }
        // The usual level too: a new thread starts at its creator's, and one made by a raised
        // thread would keep that.
        #[cfg(any(target_os = "linux", target_os = "android"))]
        // SAFETY: 0 is the calling thread: Linux keeps a nice value per thread. A refusal leaves
        // it as it was.
        unsafe {
            libc::setpriority(libc::PRIO_PROCESS, 0, nice)
        };
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let _ = nice;
        // SAFETY: contexts are never freed.
        unsafe { ppu_resv_register(ctx) }
    }

    /// One level up for an [`super::URGENT`] thread on Windows.
    #[allow(clippy::missing_const_for_fn, reason = "const only off Windows")]
    pub fn raise(thread: &JoinHandle<()>, priority: i32) {
        #[cfg(windows)]
        if priority < super::URGENT {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::System::Threading::{
                SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
            };
            // SAFETY: the handle is open for as long as `thread` is.
            unsafe { SetThreadPriority(thread.as_raw_handle(), THREAD_PRIORITY_ABOVE_NORMAL) };
        }
        #[cfg(not(windows))]
        let _ = (thread, priority);
    }
}

#[cfg(test)]
mod host {
    use super::{Lifted, PpuContext, Stack};
    use std::sync::atomic::{AtomicU32, Ordering};

    pub const ENTRY: Lifted = super::tests::guest_thread;

    pub fn new_stack(size: u32) -> Option<Stack> {
        static NEXT: AtomicU32 = AtomicU32::new(0xD000_0000);
        let at = NEXT.fetch_add(size, Ordering::Relaxed);
        Some(Stack { at, size })
    }
    pub const fn started(_: *mut PpuContext, _: i32) {}
    pub const fn raise(_: &std::thread::JoinHandle<()>, _: i32) {}
}

pub mod ffi {
    //! The syscalls, and the two that games reach as imports.
    use super::super::cell::{EFAULT, Table as Syscalls, ret};
    use super::{OK, PpuContext, table};
    use crate::hle::guest;

    /// `int64_t sys_ppu_thread_create(ppu_context*)`: r3 = id out (u64*), r4 = descriptor of
    /// the first function, r5 = its argument, r6 = priority, r7 = stack size, r8 = flags,
    /// r9 = name.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    #[unsafe(no_mangle)]
    pub unsafe extern "C-unwind" fn sys_ppu_thread_create(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let name = match c.arg32(6) {
            0 => String::new(),
            ea => String::from_utf8_lossy(&guest::cstr(ea, 63)).into_owned(),
        };
        let out = c.arg32(0);
        ret(super::create(
            c.arg64(1),
            c.arg64(2),
            c.gpr[2],
            c.arg32(3).cast_signed(),
            c.arg32(4),
            c.arg64(5),
            &name,
            |tid| {
                if out != 0 {
                    guest::w64(out, tid);
                }
            },
        ))
    }

    /// `int64_t sys_ppu_thread_exit(ppu_context*)`: r3 = status. Returns only on the main
    /// thread.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context, and the call comes from guest code.
    #[unsafe(no_mangle)]
    pub unsafe extern "C-unwind" fn sys_ppu_thread_exit(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract. The frames in between are lifted code, the dispatcher
        // and the import handler, whose guard only restores registers of this same context.
        unsafe { super::exit((*ctx).thread_id, (*ctx).gpr[3]) };
        ret(OK)
    }

    macro_rules! handler {
        ($(#[$doc:meta])* $name:ident, |$c:ident| $body:expr) => {
            $(#[$doc])*
            ///
            /// # Safety
            /// `ctx` is the calling thread's context.
            unsafe extern "C" fn $name(ctx: *mut PpuContext) -> i64 {
                // SAFETY: the caller's contract.
                let $c = unsafe { &*ctx };
                ret($body)
            }
        };
    }

    handler!(
        /// 43 `sys_ppu_thread_yield`.
        yield_now,
        |_c| {
            crate::platform::yield_now();
            OK
        }
    );
    handler!(
        /// 44 `sys_ppu_thread_join`: r3 = id, r4 = status out (u64*).
        join,
        |c| match super::join(c.thread_id, c.arg64(0)) {
            Ok(status) => {
                if c.arg32(1) != 0 {
                    guest::w64(c.arg32(1), status);
                }
                OK
            }
            Err(e) => e,
        }
    );
    handler!(
        /// 45 `sys_ppu_thread_detach`: r3 = id.
        detach,
        |c| table().detach(c.arg64(0))
    );
    handler!(
        /// 46 `sys_ppu_thread_get_join_state`: r3 = 1 or 0 out (s32*), whether the calling
        /// thread can be joined.
        get_join_state,
        |c| {
            let joinable = table().joinable(c.thread_id);
            if c.arg32(0) != 0 {
                guest::w32(c.arg32(0), joinable.into());
            }
            OK
        }
    );
    handler!(
        /// 47 `sys_ppu_thread_set_priority`: r3 = id, r4 = priority.
        set_priority,
        |c| table().set_priority(c.arg64(0), c.arg32(1).cast_signed())
    );
    handler!(
        /// 48 `sys_ppu_thread_get_priority`: r3 = id, r4 = priority out (s32*).
        get_priority,
        |c| {
            let priority = table().priority(c.arg64(0));
            match priority {
                Ok(p) => {
                    if c.arg32(1) != 0 {
                        guest::wi32(c.arg32(1), p);
                    }
                    OK
                }
                Err(e) => e,
            }
        }
    );
    handler!(
        /// 49 `sys_ppu_thread_get_stack_information`: r3 = {u32 address, u32 size} out, the
        /// calling thread's.
        get_stack_information,
        |c| {
            let s = table().stack(c.thread_id);
            if c.arg32(0) != 0 {
                guest::w32(c.arg32(0), s.at);
                guest::w32(c.arg32(0).wrapping_add(4), s.size);
            }
            OK
        }
    );

    handler!(
        /// 56 `sys_ppu_thread_rename`: r3 = id, r4 = name.
        rename,
        |c| match c.arg32(1) {
            0 => EFAULT,
            ea => {
                let name = String::from_utf8_lossy(&guest::cstr(ea, 63)).into_owned();
                table().rename(c.arg64(0), name)
            }
        }
    );

    /// 41 `_sys_ppu_thread_exit`: r3 = status.
    ///
    /// # Safety
    /// As [`sys_ppu_thread_exit`].
    unsafe extern "C" fn exit(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        unsafe { sys_ppu_thread_exit(ctx) }
    }

    /// `void sys_ppu_thread_init(lv2_syscall_table*)`: registers 41, 43-49 and 56.
    ///
    /// # Safety
    /// `tbl` is the dispatch table.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_ppu_thread_init(tbl: *mut Syscalls) {
        // SAFETY: the caller's contract.
        let t = unsafe { &mut *tbl };
        t.set(41, exit);
        t.set(43, yield_now);
        t.set(44, join);
        t.set(45, detach);
        t.set(46, get_join_state);
        t.set(47, set_priority);
        t.set(48, get_priority);
        t.set(49, get_stack_information);
        t.set(56, rename);
    }

    /// `void ppu_threads_dump_stacks(ppu_context* main)`: every running guest thread's stack,
    /// after the main thread's from `main` (null for none).
    ///
    /// # Safety
    /// `main` is null or a live context.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ppu_threads_dump_stacks(main: *mut PpuContext) {
        // SAFETY: the caller's contract.
        super::dump_stacks(unsafe { main.as_ref() });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::time::Duration;

    /// Tests of the real threads share the one table.
    static ALONE: Mutex<()> = Mutex::new(());
    static GATE: AtomicBool = AtomicBool::new(false);
    static RAN: AtomicU32 = AtomicU32::new(0);

    const RETURNS: u64 = 0;
    const EXITS: u64 = 1;
    const WAITS: u64 = 2;

    /// The guest code of every thread here, by its argument.
    pub unsafe extern "C-unwind" fn guest_thread(ctx: *mut PpuContext) {
        #[inline(never)]
        fn deep(c: &PpuContext, n: u32) {
            if n == 0 {
                // SAFETY: test guest code owns nothing.
                unsafe { exit(c.thread_id, 9) };
                unreachable!("exit returned on a created thread");
            }
            deep(c, std::hint::black_box(n - 1));
        }
        // SAFETY: the thread's own context.
        let c = unsafe { &mut *ctx };
        RAN.fetch_add(1, Ordering::Relaxed);
        match c.gpr[3] {
            EXITS => deep(c, 20),
            WAITS => {
                while !GATE.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                c.gpr[3] = 3;
            }
            _ => c.gpr[3] = 5,
        }
    }

    fn start(arg: u64, joinable: bool) -> u64 {
        let mut id = 0;
        let rc = create(
            0x1_0000,
            arg,
            0x77,
            1000,
            0x1_0000,
            u64::from(joinable),
            "t",
            |t| id = t,
        );
        assert_eq!(rc, OK);
        id
    }

    fn in_use() -> usize {
        (table().slots.iter())
            .skip(1)
            .filter(|s| s.state != State::Free)
            .count()
    }

    fn until(what: &str, mut f: impl FnMut() -> bool) {
        for _ in 0..5000 {
            if f() {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("never happened: {what}");
    }

    /// The race the C had on macOS and Linux: `sys_ppu_thread_exit` marked the slot ended while
    /// the thread still ran, a detach freed it, and the thread then marked it ended again, for
    /// good. Here nothing is ended before the thread is done with its slot.
    #[test]
    fn detaching_a_thread_as_it_ends_never_loses_its_slot() {
        let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
        for i in 0..2000u64 {
            let tid = start(if i % 2 == 0 { EXITS } else { RETURNS }, true);
            if i % 3 == 0 {
                until("the thread ends", || table().priority(tid) == Err(ESRCH));
            }
            assert_eq!(table().detach(tid), OK);
        }
        until("every slot is free", || in_use() == 0);
    }

    #[test]
    fn a_join_gets_the_status_and_frees_the_slot() {
        let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
        for i in 0..200 {
            let (arg, want) = if i % 2 == 0 { (RETURNS, 5) } else { (EXITS, 9) };
            let tid = start(arg, true);
            assert_eq!(join(MAIN, tid), Ok(want));
            assert_eq!(join(MAIN, tid), Err(ESRCH));
        }
        assert_eq!(in_use(), 0);
    }

    #[test]
    fn one_joiner_at_a_time_and_never_yourself() {
        let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
        GATE.store(false, Ordering::Release);
        let tid = start(WAITS, true);
        assert_eq!(join(tid, tid), Err(EDEADLK));
        let joiner = std::thread::spawn(move || join(MAIN, tid));
        until("the join waits", || {
            matches!(
                table().slots[tid as usize - 1].state,
                State::Running { joining: true, .. }
            )
        });
        assert_eq!(join(MAIN, tid), Err(EINVAL));
        assert_eq!(table().detach(tid), EINVAL, "someone waits for it");
        GATE.store(true, Ordering::Release);
        assert_eq!(joiner.join().unwrap(), Ok(3));
        assert_eq!(join(MAIN, tid), Err(ESRCH));
        assert_eq!(in_use(), 0);
    }

    #[test]
    fn a_thread_nobody_can_join_frees_its_own_slot() {
        let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
        let before = RAN.load(Ordering::Relaxed);
        GATE.store(false, Ordering::Release);
        let tid = start(WAITS, false);
        assert_eq!(join(MAIN, tid), Err(EINVAL));
        assert_eq!(table().priority(tid), Ok(1000));
        GATE.store(true, Ordering::Release);
        until("it is gone", || table().priority(tid) == Err(ESRCH));
        assert_eq!(RAN.load(Ordering::Relaxed), before + 1);
        assert_eq!(in_use(), 0);
    }

    fn fresh(size: u32) -> Option<Stack> {
        Some(Stack { at: 0x1000, size })
    }
    fn add(t: &mut Table, joinable: bool) -> usize {
        t.create(1000, 0, joinable, String::new(), fresh)
            .unwrap()
            .slot
    }

    #[test]
    fn an_id_comes_back_only_after_all_the_others() {
        let mut t = Table::new();
        let first = add(&mut t, false);
        t.ended(first, 0);
        assert_eq!(first, 1, "slot 0 is the main thread's");
        for n in 2..MAX {
            let i = add(&mut t, false);
            assert_eq!(i, n);
            t.ended(i, 0);
        }
        assert_eq!(add(&mut t, false), first);
    }

    #[test]
    fn a_full_table_takes_an_ended_thread_nobody_joined() {
        let mut t = Table::new();
        for _ in 1..MAX {
            add(&mut t, true);
        }
        assert_eq!(
            t.create(0, 0, true, String::new(), fresh),
            Err(EAGAIN),
            "all of them run"
        );
        assert_eq!(t.join(99, 11), Ok(Join::Wait));
        assert!(t.ended(10, 1), "a join waits for this one");
        assert!(!t.ended(20, 2));
        assert_eq!(add(&mut t, true), 20, "not the one being joined");
        assert_eq!(t.joined(11), Some(1));
        assert_eq!(add(&mut t, true), 10);
    }

    #[test]
    fn stacks_are_given_back_and_fitted() {
        let mut t = Table::new();
        let mut at = 0;
        let mut fresh = |size| {
            at += 0x100_0000;
            Some(Stack { at, size })
        };
        let big = t
            .create(0, 0x8_0000, false, String::new(), &mut fresh)
            .unwrap();
        let small = t
            .create(0, 0x2_0000, false, String::new(), &mut fresh)
            .unwrap();
        assert_eq!(
            t.create(0, 1, false, String::new(), &mut fresh)
                .unwrap()
                .stack
                .size,
            MIN_STACK
        );
        t.ended(big.slot, 0);
        t.ended(small.slot, 0);
        let none = |_| None;
        let again = t.create(0, 0x1_0000, false, String::new(), none).unwrap();
        assert_eq!(again.stack, small.stack, "the smallest that fits");
        assert_eq!(
            t.create(0, 0x10_0000, false, String::new(), none),
            Err(ENOMEM)
        );
        assert_eq!(
            t.create(0, 0x8_0000, false, String::new(), none)
                .unwrap()
                .stack,
            big.stack
        );
    }

    #[test]
    fn host_priority_goes_by_name_then_by_guest_priority() {
        let named = [("snd_stream", -12), ("snd", -3), ("fios", 0)];
        assert_eq!(nice("snd_stream_thread", 401, &named), -12);
        assert_eq!(nice("snd_other", 1000, &named), -3);
        assert_eq!(
            nice("fios mediathread", 10, &named),
            0,
            "the game's word goes first"
        );
        assert_eq!(nice("my snd_stream", 511, &named), URGENT_NICE);
        assert_eq!(nice("worker", 512, &named), 0);
    }

    #[test]
    fn priorities_and_stack_information() {
        let mut t = Table::new();
        t.main_stack = Stack {
            at: 0xD000_0000,
            size: 0x10_0000,
        };
        assert_eq!(t.priority(5), Ok(DEFAULT_PRIORITY), "never in the table");
        assert_eq!(t.priority(0), Ok(DEFAULT_PRIORITY));
        assert_eq!(t.set_priority(5, 1), ESRCH);
        assert_eq!(t.stack(5), t.main_stack);
        let new = t.create(700, 0x2_0000, true, String::new(), fresh).unwrap();
        let tid = new.slot as u64 + 1;
        assert_eq!(t.priority(tid), Ok(700));
        assert_eq!(t.set_priority(tid, 0), OK);
        assert_eq!(t.priority(tid), Ok(0));
        assert_eq!(t.stack(tid), new.stack);
        t.ended(new.slot, 0);
        assert_eq!(t.priority(tid), Err(ESRCH), "ended, though not joined");
    }
}
