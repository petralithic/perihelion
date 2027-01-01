//! cellFiber: small threads a title switches between by itself, inside one PPU thread. A scheduler
//! runs its fibers one at a time in `cellFiberPpuRunFibers`, until every one has ended.
//!
//! Each fiber has a host thread of its own, for the frames of the lifted code, and only the one
//! whose turn it is goes on; the thread in `RunFibers` waits meanwhile. All of them run on the
//! guest context of that thread, whose registers are saved and put back at each switch, as the
//! console's library does it. So a fiber is that PPU thread for every lock that knows its owner,
//! and there are no contexts to run out of. A switch costs a wake-up of a host thread, some
//! microseconds.
//!
//! The rules, codes and sizes are those of ps3recomp's `libs/spurs/cellFiber.c`, MIT, see
//! CREDITS.md. It ignores what the attributes say, as this does. Not here: ending the whole PPU
//! thread from inside a fiber, which carries on instead.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::cell::Cell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use crate::hle::{CELL_OK, err, guest};
use crate::jump;
use crate::ppu::context::PpuContext;
use crate::ppu::dispatch;

/// The firmware names this library serves.
pub static EXPORTS: &[crate::hle::Export] = crate::hle_exports![
    _cellFiberPpuInitialize,
    _cellFiberPpuSchedulerAttributeInitialize,
    _cellFiberPpuAttributeInitialize,
    cellFiberPpuInitializeScheduler,
    cellFiberPpuFinalizeScheduler,
    cellFiberPpuCreateFiber,
    cellFiberPpuRunFibers,
    cellFiberPpuWaitSignal,
    cellFiberPpuSendSignal,
    cellFiberPpuYield,
    cellFiberPpuExit,
    cellFiberPpuSelf,
    cellFiberPpuJoinFiber,
];

const AGAIN: i32 = err(0x8076_0001);
const INVAL: i32 = err(0x8076_0002);
const PERM: i32 = err(0x8076_0009);
const STAT: i32 = err(0x8076_000F);
const ALIGN: i32 = err(0x8076_0010);
const NULL_POINTER: i32 = err(0x8076_0011);

const ATTRIBUTE_SIZE: u32 = 256;
/// Schedulers and fibers start on a cache line.
const LINE: u32 = 128;
const LEAST_STACK: u32 = 0x400;
/// Kept free above the first frame.
const STACK_TOP: u32 = 0x100;
const HOST_STACK: usize = 4 << 20;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    /// Waits for its turn.
    Ready,
    Running,
    /// Until `SendSignal`.
    Signal,
    /// Until this fiber has ended.
    Join(u32),
    /// With this status.
    Ended(i32),
}

struct Fiber {
    scheduler: u32,
    /// Its function's descriptor.
    entry: u32,
    argument: u64,
    /// Lower goes first.
    priority: u32,
    /// The first frame's address.
    frame: u32,
    state: State,
    /// A signal came before the wait for it.
    signalled: bool,
    /// Among equals the lowest goes first: when it was made, or last gave way.
    since: u64,
    /// Its host thread waits here for its turn; none before the first.
    turn: Option<Arc<Condvar>>,
}

struct Scheduler {
    /// A thread is in `RunFibers`.
    running: bool,
    /// Whose turn it is, 0 for that thread's own.
    current: u32,
    /// That thread waits here, for its turn and for a fiber to become ready.
    back: Arc<Condvar>,
}

#[derive(Default)]
struct Table {
    schedulers: BTreeMap<u32, Scheduler>,
    fibers: BTreeMap<u32, Fiber>,
    clock: u64,
}

static TABLE: Mutex<Table> = Mutex::new(Table {
    schedulers: BTreeMap::new(),
    fibers: BTreeMap::new(),
    clock: 0,
});
/// Threads that are no fiber wait here for one to end.
static ENDED: Condvar = Condvar::new();

fn table() -> MutexGuard<'static, Table> {
    TABLE.lock().unwrap_or_else(PoisonError::into_inner)
}

fn wait<'a>(on: &Condvar, t: MutexGuard<'a, Table>) -> MutexGuard<'a, Table> {
    on.wait(t).unwrap_or_else(PoisonError::into_inner)
}

thread_local! {
    /// The fiber this host thread is, 0 for none.
    static SELF: Cell<u32> = const { Cell::new(0) };
    /// Where [`cellFiberPpuExit`] leaves to.
    static WAY_OUT: Cell<*mut c_void> = const { Cell::new(null_mut()) };
    static LEFT_WITH: Cell<i32> = const { Cell::new(0) };
}

impl Table {
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// The fiber to run next.
    fn next(&self, scheduler: u32) -> Option<u32> {
        self.fibers
            .iter()
            .filter(|(_, f)| f.scheduler == scheduler && f.state == State::Ready)
            .min_by_key(|(_, f)| (f.priority, f.since))
            .map(|(&ea, _)| ea)
    }

    fn all_ended(&self, scheduler: u32) -> bool {
        self.fibers
            .values()
            .all(|f| f.scheduler != scheduler || matches!(f.state, State::Ended(_)))
    }

    /// Wakes whoever runs `scheduler`, to look again.
    fn look_again(&self, scheduler: u32) {
        if let Some(s) = self.schedulers.get(&scheduler) {
            s.back.notify_one();
        }
    }

    /// Fiber `ea` has ended: whoever joined it goes on.
    fn ended(&mut self, ea: u32, status: i32) {
        let mut joined = Vec::new();
        for (&other, f) in &mut self.fibers {
            if other == ea {
                f.state = State::Ended(status);
            } else if f.state == State::Join(ea) {
                f.state = State::Ready;
                joined.push(f.scheduler);
            }
        }
        for s in joined {
            self.look_again(s);
        }
        ENDED.notify_all();
    }

    /// The turn goes from the running fiber of `scheduler` back to `RunFibers`.
    fn give_back(&mut self, scheduler: u32) {
        if let Some(s) = self.schedulers.get_mut(&scheduler) {
            s.current = 0;
            s.back.notify_one();
        }
    }
}

/// A context's registers. The reservation is not among them: a switch loses it.
struct Registers(PpuContext);

impl Registers {
    /// # Safety
    /// `ctx` is live, and the calling host thread has the turn on it.
    unsafe fn save(ctx: *mut PpuContext) -> Self {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let mut r = PpuContext::zeroed();
        r.gpr = c.gpr;
        r.fpr = c.fpr;
        r.vr = c.vr;
        (r.cr, r.lr, r.ctr, r.xer) = (c.cr, c.lr, c.ctr, c.xer);
        (r.fpscr, r.vscr, r.vrsave) = (c.fpscr, c.vscr, c.vrsave);
        (r.cia, r.tramp) = (c.cia, c.tramp);
        Self(r)
    }

    /// # Safety
    /// As [`Self::save`].
    unsafe fn restore(&self, ctx: *mut PpuContext) {
        let r = &self.0;
        // SAFETY: the caller's contract. Field by field, as other threads may be breaking the
        // reservation.
        unsafe {
            (*ctx).gpr = r.gpr;
            (*ctx).fpr = r.fpr;
            (*ctx).vr = r.vr;
            (*ctx).cr = r.cr;
            (*ctx).lr = r.lr;
            (*ctx).ctr = r.ctr;
            (*ctx).xer = r.xer;
            (*ctx).fpscr = r.fpscr;
            (*ctx).vscr = r.vscr;
            (*ctx).vrsave = r.vrsave;
            (*ctx).cia = r.cia;
            (*ctx).tramp = r.tramp;
            (*ctx).reserve_valid = 0;
        }
    }
}

// ---- Setting up ----

pub fn _cellFiberPpuInitialize() -> i32 {
    CELL_OK
}

pub fn _cellFiberPpuSchedulerAttributeInitialize(attribute: u32, _sdk: u32) -> i32 {
    if attribute == 0 {
        return NULL_POINTER;
    }
    guest::zero(attribute, ATTRIBUTE_SIZE);
    CELL_OK
}

pub fn _cellFiberPpuAttributeInitialize(attribute: u32, sdk: u32) -> i32 {
    _cellFiberPpuSchedulerAttributeInitialize(attribute, sdk)
}

pub fn cellFiberPpuInitializeScheduler(scheduler: u32, _attribute: u32) -> i32 {
    if scheduler == 0 {
        return NULL_POINTER;
    }
    if !scheduler.is_multiple_of(LINE) {
        return ALIGN;
    }
    let mut t = table();
    if t.schedulers.contains_key(&scheduler) {
        return STAT;
    }
    t.schedulers.insert(
        scheduler,
        Scheduler {
            running: false,
            current: 0,
            back: Arc::new(Condvar::new()),
        },
    );
    CELL_OK
}

/// Its fibers go with it. None of them has begun and not ended: `RunFibers` returns only once all
/// that were there have.
pub fn cellFiberPpuFinalizeScheduler(scheduler: u32) -> i32 {
    if scheduler == 0 {
        return NULL_POINTER;
    }
    let mut t = table();
    match t.schedulers.get(&scheduler) {
        None => return INVAL,
        Some(s) if s.running => return STAT,
        Some(_) => {}
    }
    t.schedulers.remove(&scheduler);
    t.fibers.retain(|_, f| f.scheduler != scheduler);
    ENDED.notify_all();
    CELL_OK
}

#[allow(
    clippy::too_many_arguments,
    reason = "what the guest passes, one for one"
)]
pub fn cellFiberPpuCreateFiber(
    scheduler: u32,
    fiber: u32,
    entry: u32,
    argument: u64,
    priority: u32,
    stack: u32,
    stack_size: u32,
    _attribute: u32,
) -> i32 {
    if [scheduler, fiber, entry, stack].contains(&0) {
        return NULL_POINTER;
    }
    if !fiber.is_multiple_of(LINE) {
        return ALIGN;
    }
    let Some(top) = stack.checked_add(stack_size) else {
        return INVAL;
    };
    if stack_size < LEAST_STACK {
        return INVAL;
    }
    let mut t = table();
    if !t.schedulers.contains_key(&scheduler) {
        return INVAL;
    }
    // One that has ended may be made anew where it was.
    if t.fibers
        .get(&fiber)
        .is_some_and(|f| !matches!(f.state, State::Ended(_)))
    {
        return STAT;
    }
    let since = t.tick();
    t.fibers.insert(
        fiber,
        Fiber {
            scheduler,
            entry,
            argument,
            priority,
            frame: (top - STACK_TOP) & !0xF,
            state: State::Ready,
            signalled: false,
            since,
            turn: None,
        },
    );
    t.look_again(scheduler);
    CELL_OK
}

// ---- Running ----

/// The context pointer on its way to a fiber's host thread.
struct Turn(*mut PpuContext);

// SAFETY: the context belongs to a thread that waits in `RunFibers` for as long as the fiber has
// the turn, and the table's lock passes the turn.
unsafe impl Send for Turn {}

/// Starts fiber `ea`, whose turn it is, on a host thread of its own.
fn start(t: &mut Table, ea: u32, ctx: *mut PpuContext) -> std::io::Result<()> {
    let turn = Turn(ctx);
    std::thread::Builder::new()
        .name("ppu fiber".to_owned())
        .stack_size(HOST_STACK)
        .spawn(move || {
            let turn = turn;
            fiber_main(ea, turn.0);
        })?;
    if let Some(f) = t.fibers.get_mut(&ea) {
        f.turn = Some(Arc::new(Condvar::new()));
    }
    Ok(())
}

fn fiber_main(ea: u32, ctx: *mut PpuContext) {
    unsafe extern "C-unwind" fn body(ctx: *mut c_void) {
        // SAFETY: `fiber_main` passes the context this fiber has the turn on.
        unsafe { host::ENTRY(ctx.cast()) }
    }
    // Not before `RunFibers` has let go of the table, waiting.
    let found = table()
        .fibers
        .get(&ea)
        .map(|f| (f.scheduler, f.entry, f.argument, f.frame));
    let Some((scheduler, entry, argument, frame)) = found else {
        return;
    };
    let mut r = PpuContext::zeroed();
    r.gpr[1] = u64::from(frame);
    r.gpr[3] = argument;
    // SAFETY: the turn is this fiber's, here and until it gives it back.
    unsafe {
        // The thread's own block, as every fiber of it shares.
        r.gpr[13] = (*ctx).gpr[13];
        (r.fpscr, r.vscr, r.vrsave) = ((*ctx).fpscr, (*ctx).vscr, (*ctx).vrsave);
        r.cia = u64::from(entry);
        Registers(r).restore(ctx);
    }
    SELF.set(ea);
    dispatch::set_active(ctx);
    let way_out = WAY_OUT.with(Cell::as_ptr);
    // SAFETY: the thread-local outlives the call, and nothing below owns anything that has to be
    // dropped when `cellFiberPpuExit` cuts it short.
    let left = unsafe { jump::catch(body, ctx.cast(), way_out) };
    WAY_OUT.set(null_mut());
    let status = if left {
        LEFT_WITH.get()
    } else {
        // SAFETY: as above.
        unsafe { (*ctx).gpr[3] as i32 }
    };
    let mut t = table();
    t.ended(ea, status);
    t.give_back(scheduler);
}

pub fn cellFiberPpuRunFibers(scheduler: u32) -> i32 {
    if scheduler == 0 {
        return NULL_POINTER;
    }
    let ctx = dispatch::active();
    if ctx.is_null() || SELF.get() != 0 {
        return STAT;
    }
    let mut t = table();
    let back = match t.schedulers.get_mut(&scheduler) {
        None => return INVAL,
        Some(s) if s.running => return STAT,
        Some(s) => {
            s.running = true;
            Arc::clone(&s.back)
        }
    };
    // SAFETY: this thread's own context, and no fiber has the turn yet.
    let own = unsafe { Registers::save(ctx) };
    let mut answer = CELL_OK;
    loop {
        let Some(ea) = t.next(scheduler) else {
            if t.all_ended(scheduler) {
                break;
            }
            // They wait for what another thread has to do.
            t = wait(&back, t);
            continue;
        };
        if let Some(s) = t.schedulers.get_mut(&scheduler) {
            s.current = ea;
        }
        let turn = t.fibers.get_mut(&ea).and_then(|f| {
            f.state = State::Running;
            f.turn.clone()
        });
        if let Some(turn) = turn {
            turn.notify_one();
        } else if let Err(e) = start(&mut t, ea, ctx) {
            eprintln!("[cellFiber] fiber {ea:#010X}: no host thread: {e}");
            t.ended(ea, AGAIN);
            t.give_back(scheduler);
            answer = AGAIN;
        }
        while t.schedulers.get(&scheduler).is_some_and(|s| s.current != 0) {
            t = wait(&back, t);
        }
    }
    if let Some(s) = t.schedulers.get_mut(&scheduler) {
        s.running = false;
    }
    drop(t);
    // SAFETY: the turn is back for good.
    unsafe { own.restore(ctx) };
    answer
}

/// Fiber `me` gives its turn back in `state`, and returns when it is its turn again.
fn give_way(mut t: MutexGuard<'static, Table>, me: u32, state: State) {
    let since = t.tick();
    let Some(f) = t.fibers.get_mut(&me) else {
        return;
    };
    f.state = state;
    f.since = since;
    let (scheduler, Some(turn)) = (f.scheduler, f.turn.clone()) else {
        return;
    };
    let ctx = dispatch::active();
    // SAFETY: the turn is this fiber's until `give_back`, and again once `current` says so.
    let own = unsafe { Registers::save(ctx) };
    t.give_back(scheduler);
    while t
        .schedulers
        .get(&scheduler)
        .is_some_and(|s| s.current != me)
    {
        t = wait(&turn, t);
    }
    drop(t);
    // SAFETY: as above.
    unsafe { own.restore(ctx) };
}

pub fn cellFiberPpuWaitSignal() -> i32 {
    let me = SELF.get();
    if me == 0 {
        return PERM;
    }
    let mut t = table();
    let had = t
        .fibers
        .get_mut(&me)
        .is_some_and(|f| std::mem::take(&mut f.signalled));
    if !had {
        give_way(t, me, State::Signal);
    }
    CELL_OK
}

/// From any thread. `workers` gets 0.
pub fn cellFiberPpuSendSignal(fiber: u32, workers: u32) -> i32 {
    if fiber == 0 {
        return NULL_POINTER;
    }
    let mut t = table();
    let Some(f) = t.fibers.get_mut(&fiber) else {
        return INVAL;
    };
    match f.state {
        State::Signal => f.state = State::Ready,
        State::Ended(_) => {}
        _ => f.signalled = true,
    }
    let scheduler = f.scheduler;
    t.look_again(scheduler);
    drop(t);
    if workers != 0 {
        guest::w32(workers, 0);
    }
    CELL_OK
}

/// Behind the others of its priority.
pub fn cellFiberPpuYield() -> i32 {
    let me = SELF.get();
    if me == 0 {
        return PERM;
    }
    give_way(table(), me, State::Ready);
    CELL_OK
}

/// Returns only outside a fiber.
pub fn cellFiberPpuExit(status: i32) -> i32 {
    let way_out = WAY_OUT.get();
    if way_out.is_null() {
        return PERM;
    }
    LEFT_WITH.set(status);
    // SAFETY: `fiber_main` on this thread set the way out and has not returned; between it and here
    // are lifted code and its call of this, which own nothing to drop.
    unsafe { jump::leave(way_out) }
}

/// The calling fiber, 0 outside one.
pub fn cellFiberPpuSelf() -> u32 {
    SELF.get()
}

/// Waits for `fiber` to end. A fiber gives way meanwhile: its own scheduler may have to run the
/// other.
pub fn cellFiberPpuJoinFiber(fiber: u32, status: u32) -> i32 {
    if fiber == 0 {
        return NULL_POINTER;
    }
    let me = SELF.get();
    let mut t = table();
    if fiber == me {
        return INVAL;
    }
    loop {
        match t.fibers.get(&fiber).map(|f| f.state) {
            // Also when its scheduler was finalised meanwhile.
            None => return INVAL,
            Some(State::Ended(with)) => {
                drop(t);
                if status != 0 {
                    guest::wi32(status, with);
                }
                return CELL_OK;
            }
            Some(_) if me != 0 => {
                give_way(t, me, State::Join(fiber));
                t = table();
            }
            Some(_) => t = wait(&ENDED, t),
        }
    }
}

#[cfg(not(test))]
mod host {
    pub const ENTRY: crate::ppu::dispatch::Lifted = crate::ppu::start::thread_entry;
}

#[cfg(test)]
mod host {
    use super::PpuContext;

    /// Runs the test's own function number `cia`.
    pub unsafe extern "C-unwind" fn entry(ctx: *mut PpuContext) {
        // SAFETY: as `fiber_main`.
        let which = unsafe { (*ctx).cia } as usize;
        super::tests::BODIES[which](ctx);
    }
    pub const ENTRY: crate::ppu::dispatch::Lifted = entry;
}

#[cfg(test)]
mod tests {
    use super::*;

    type Body = fn(*mut PpuContext);
    /// By descriptor, which is never 0.
    pub static BODIES: [Body; 7] = [
        |_| unreachable!(),
        takes_turns,
        waits,
        leaves,
        joins,
        makes_another,
        quick,
    ];
    static LOG: Mutex<Vec<(u32, u64)>> = Mutex::new(Vec::new());

    fn log(what: u64) {
        LOG.lock().unwrap().push((SELF.get(), what));
    }

    /// What the fibers between `from` and `to` logged.
    fn logged(from: u32, to: u32) -> Vec<(u32, u64)> {
        let l = LOG.lock().unwrap();
        l.iter()
            .filter(|(f, _)| (from..to).contains(f))
            .copied()
            .collect()
    }

    fn set(ctx: *mut PpuContext, r: usize, v: u64) {
        // SAFETY: the fiber has the turn.
        unsafe { (*ctx).gpr[r] = v }
    }

    fn get(ctx: *mut PpuContext, r: usize) -> u64 {
        // SAFETY: as `set`.
        unsafe { (*ctx).gpr[r] }
    }

    fn takes_turns(ctx: *mut PpuContext) {
        let argument = get(ctx, 3);
        set(ctx, 20, argument);
        for i in 0..3 {
            log(argument + i);
            assert_eq!(cellFiberPpuYield(), CELL_OK);
            assert_eq!(get(ctx, 20), argument, "its registers are its own");
        }
        set(ctx, 3, argument * 2);
    }

    fn waits(_: *mut PpuContext) {
        log(1);
        cellFiberPpuWaitSignal();
        log(2);
        cellFiberPpuWaitSignal();
        log(3);
    }

    fn leaves(_: *mut PpuContext) {
        cellFiberPpuExit(-7);
        unreachable!();
    }

    /// Joins the fiber its argument names.
    fn joins(ctx: *mut PpuContext) {
        let other = get(ctx, 3) as u32;
        assert_eq!(cellFiberPpuJoinFiber(SELF.get(), 0), INVAL);
        assert_eq!(cellFiberPpuJoinFiber(other, 0), CELL_OK);
        log(9);
    }

    fn makes_another(_: *mut PpuContext) {
        let me = SELF.get();
        assert_eq!(make(me & !0xFFFF, me + LINE, 6, 5, 0), CELL_OK);
        assert_eq!(cellFiberPpuRunFibers(me & !0xFFFF), STAT);
        log(1);
    }

    fn quick(ctx: *mut PpuContext) {
        log(get(ctx, 3));
    }

    fn make(scheduler: u32, fiber: u32, body: u32, argument: u64, priority: u32) -> i32 {
        cellFiberPpuCreateFiber(
            scheduler, fiber, body, argument, priority, 0x9000, 0x1000, 0,
        )
    }

    /// A guest thread's context for this host thread, and a scheduler at `at`.
    fn begin(at: u32) -> *mut PpuContext {
        let ctx = Box::into_raw(Box::new(PpuContext::zeroed()));
        dispatch::set_active(ctx);
        set(ctx, 13, 0x1234);
        set(ctx, 31, 0x5678);
        assert_eq!(cellFiberPpuInitializeScheduler(at, 0), CELL_OK);
        ctx
    }

    #[test]
    fn fibers_take_turns_by_priority_then_in_order() {
        guest::reset();
        const S: u32 = 0x10_0000;
        let ctx = begin(S);
        assert_eq!(make(S, S + 0x80, 1, 10, 5), CELL_OK);
        assert_eq!(make(S, S + 0x100, 1, 20, 5), CELL_OK);
        assert_eq!(make(S, S + 0x180, 6, 99, 1), CELL_OK);
        assert_eq!(make(S, S + 0x100, 1, 0, 5), STAT);
        assert_eq!(cellFiberPpuRunFibers(S), CELL_OK);
        let (a, b, c) = (S + 0x80, S + 0x100, S + 0x180);
        assert_eq!(
            logged(S, S + 0x1000),
            [
                (c, 99),
                (a, 10),
                (b, 20),
                (a, 11),
                (b, 21),
                (a, 12),
                (b, 22)
            ]
        );
        assert_eq!((get(ctx, 13), get(ctx, 31)), (0x1234, 0x5678));
        assert_eq!(cellFiberPpuJoinFiber(b, 0x40), CELL_OK);
        assert_eq!(guest::r32(0x40), 40);
        // An ended one is made anew.
        assert_eq!(make(S, c, 3, 0, 0), CELL_OK);
        assert_eq!(cellFiberPpuRunFibers(S), CELL_OK);
        assert_eq!(cellFiberPpuJoinFiber(c, 0x40), CELL_OK);
        assert_eq!(guest::r32(0x40) as i32, -7);
        assert_eq!(cellFiberPpuFinalizeScheduler(S), CELL_OK);
        assert_eq!(cellFiberPpuJoinFiber(c, 0x40), INVAL);
        assert_eq!(cellFiberPpuRunFibers(S), INVAL);
    }

    #[test]
    fn signals_come_from_any_thread_and_before_the_wait() {
        const S: u32 = 0x20_0000;
        begin(S);
        let f = S + 0x80;
        assert_eq!(make(S, f, 2, 0, 0), CELL_OK);
        assert_eq!(cellFiberPpuSendSignal(f, 0), CELL_OK, "kept for the wait");
        let other = std::thread::spawn(move || {
            while logged(f, f + 1).len() < 2 {
                std::thread::yield_now();
            }
            assert_eq!(cellFiberPpuFinalizeScheduler(S), STAT);
            assert_eq!(cellFiberPpuSendSignal(f, 0), CELL_OK);
            assert_eq!(cellFiberPpuJoinFiber(f, 0), CELL_OK);
        });
        assert_eq!(cellFiberPpuRunFibers(S), CELL_OK);
        assert_eq!(logged(f, f + 1), [(f, 1), (f, 2), (f, 3)]);
        other.join().unwrap();
    }

    #[test]
    fn a_fiber_joins_and_makes_others() {
        const S: u32 = 0x30_0000;
        begin(S);
        // The joined one goes last by priority.
        assert_eq!(make(S, S + 0x80, 4, u64::from(S + 0x100), 0), CELL_OK);
        assert_eq!(make(S, S + 0x100, 5, 0, 9), CELL_OK);
        assert_eq!(cellFiberPpuRunFibers(S), CELL_OK);
        assert_eq!(
            logged(S, S + 0x1000),
            [(S + 0x100, 1), (S + 0x80, 9), (S + 0x180, 5)]
        );
    }

    #[test]
    fn outside_a_fiber_the_calls_refuse() {
        assert_eq!(cellFiberPpuSelf(), 0);
        assert_eq!(
            [
                cellFiberPpuYield(),
                cellFiberPpuWaitSignal(),
                cellFiberPpuExit(0)
            ],
            [PERM; 3]
        );
        assert_eq!(cellFiberPpuInitializeScheduler(0x40_0001, 0), ALIGN);
        assert_eq!(make(0x40_0000, 0x40_0080, 1, 0, 0), INVAL);
    }
}
