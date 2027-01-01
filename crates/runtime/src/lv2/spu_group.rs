//! lv2's SPU thread groups: up to eight SPU threads that start together, end together and report
//! once.
//!
//! A [`Group`] has one lock over everything that can change: what its threads are doing, how the
//! last run ended, and which event queues its SPUs reach. Every wait is on one of its two
//! condition variables, and the state a waiter looks at changes under that lock, so no wake-up can
//! fall between a look and a sleep. A group and its threads' contexts are reference counted: a
//! host thread or a waiter that still holds one keeps it, whatever the PPU destroys meanwhile.
//!
//! Lock order: a group, then the id tables, then an event queue. No lock is held while a program
//! runs.
//!
//! Each thread runs on a host thread of its own, in one of four ways ([`Program`]), the first that
//! fits: the lifted code of its image, a function the port registered in its place
//! (`spu::ppu_fallback`), the lifted image's registered entry, found by the image's bytes, or,
//! with `RD_SPU_INTERP`, the interpreter. A thread none fits ends at once with 0.

use std::collections::BTreeMap;
use std::ffi::{CString, c_int};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, RwLock};
use std::time::{Duration, Instant};

use super::cell::{EAGAIN, EBUSY, EINVAL, EISCONN, ENOTCONN, ESRCH, ESTAT, OK, env_on};
use super::event_queue::{self as queue, Event, Refused};
use super::spu_image::Image;
use crate::spu::lifted_thread::{self, Context, Engine, Outcome, SpuFn, Start};
use crate::spu::ppu_fallback::{FALLBACKS, Fallback};

/// The most threads in a group.
pub const MOST: usize = 8;
const MAX_GROUPS: usize = 32;
/// How long destroy waits for running threads to end, and terminate for a stand-in.
const STOP_WAIT: Duration = Duration::from_millis(250);
/// How long a join waits for the threads of a terminated group: a stand-in can't be stopped.
const TERMINATED_WAIT: Duration = Duration::from_secs(1);
/// How long all of them wait for threads that were told to stop and will. Such a thread only waits for a
/// processor, and on a busy machine that took longer than [`STOP_WAIT`]: the title went on, and reused
/// memory the thread was still running in.
const STOPPING_WAIT: Duration = Duration::from_secs(3);
/// How long a mailbox write waits for room.
const MAIL_WAIT: Duration = Duration::from_millis(250);
/// How long when the thread is a worker that has read its mailbox: it will again, and on a busy machine
/// only waits for a processor. The word was refused, and nothing answered it.
const ROOM_WAIT: Duration = Duration::from_secs(3);
/// Words kept for a thread that has not run yet.
const EARLY: usize = 1024;
/// How long an SPU's event waits for its port to be bound. The SPU starts at group start, while
/// the PPU is still on its way to the connect call after it; on the console the SPU takes longer.
const BIND_WAIT: Duration = Duration::from_millis(200);
/// How long after the group's start it waits at least, once for a group: on a busy machine the PPU needed
/// longer than [`BIND_WAIT`] from the one call to the other, and its event was lost.
const START_WAIT: Duration = Duration::from_secs(2);
/// After so many of those in vain, in any group, the title is one that binds no ports, and none waits
/// so long again.
const MOST_IN_VAIN: u32 = 3;
/// The host stack of an SPU thread: lifted code turns a guest loop into a chain of host calls.
const HOST_STACK: usize = 16 << 20;

pub const GROUP_EXIT: u32 = 1;
pub const ALL_THREADS_EXIT: u32 = 2;
pub const TERMINATED: u32 = 4;

/// How a run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exit {
    pub cause: u32,
    pub status: i32,
}

/// An event queue as it was when it was connected: a queue made later with the same id is another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Queue {
    id: u32,
    generation: u32,
}

impl Queue {
    fn live(id: u32) -> Option<Self> {
        queue::generation(id).map(|generation| Self { id, generation })
    }

    fn is_live(self) -> bool {
        queue::generation(self.id) == Some(self.generation)
    }

    fn push(self, source: u64, data: [u64; 3]) -> i32 {
        match queue::ffi::push_to(self.id, self.generation, Event { source, data }) {
            Ok(()) => OK,
            Err(Refused::Full) => EBUSY,
            Err(Refused::Gone) => ENOTCONN,
        }
    }
}

/// What a thread runs.
#[derive(Clone, Copy)]
enum Program {
    /// Its image's lifted code. It lives until it exits.
    Lifted,
    /// A host function in its place.
    StandIn(Fallback),
    /// Its image's registered entry: a worker that answers mailbox words, run again from its
    /// entry for a word that comes after it ended.
    Worker(SpuFn, c_int),
    /// Its image in the interpreter, otherwise as [`Self::Worker`].
    Interpreted,
}

/// One SPU thread of a group.
struct Member {
    tid: u32,
    image: Image,
    args: [u64; 4],
    args_ea: u32,
    /// Bit n: signal register n collects bits instead of being overwritten.
    or_signals: u64,
    exit_status: i32,
    running: bool,
    /// What it runs, once its group has started.
    program: Option<Program>,
    /// Words the PPU sent before the thread's first run.
    early: Vec<u32>,
    /// The PPU wrote the mailbox during this run.
    mailed: bool,
    /// How many words this run began with.
    given: usize,
    /// How many the PPU has added since.
    added: usize,
    /// It has read its mailbox, and not kept a writer waiting for [`ROOM_WAIT`] since.
    reads: bool,
    ctx: Option<Arc<Context>>,
    /// Queues by SPU port, in the order they were bound: the first also gets what names no port.
    ports: Vec<(u32, Queue)>,
}

impl Member {
    fn context(&mut self) -> Arc<Context> {
        Arc::clone(self.ctx.get_or_insert_with(|| Arc::new(Context::new())))
    }

    fn bound(&self, port: u32) -> Option<Queue> {
        self.ports.iter().find(|p| p.0 == port).map(|p| p.1)
    }

    /// Picks what the thread runs.
    fn choose(&self) -> Option<Program> {
        let entry = self.image.entry;
        if lifted_thread::available(entry) {
            return Some(Program::Lifted);
        }
        if let Some(f) = FALLBACKS.find(entry) {
            return Some(Program::StandIn(f));
        }
        if let Some((f, id)) = host::registered(self.image.elf) {
            return Some(Program::Worker(f, id));
        }
        (host::interpret() && !self.image.segments.is_empty()).then_some(Program::Interpreted)
    }

    /// Makes the context ready for a run of `program`. A first run gets the image; a worker's
    /// later ones keep the local store, as it built things up there.
    fn set_up(&mut self, group: u32, program: Program, first: bool) {
        let ctx = self.context();
        let start = Start {
            tid: self.tid,
            group,
            entry: self.image.entry,
            image_id: match program {
                Program::Lifted => host::registered(self.image.elf).map_or(0, |r| r.1),
                Program::Worker(_, id) => id,
                Program::StandIn(_) => return,
                Program::Interpreted => -1,
            },
            args: self.args,
            segments: if first { &self.image.segments } else { &[] },
        };
        let words: Vec<u32> = match program {
            Program::Lifted => std::mem::take(&mut self.early),
            _ => ctx
                .unread()
                .into_iter()
                .chain(self.early.drain(..))
                .collect(),
        };
        // SAFETY: the caller holds the group's lock and has seen that the thread does not run.
        unsafe {
            if matches!(program, Program::Lifted) {
                ctx.set_up(&start);
            } else {
                lifted_thread::block_on_empty_channels();
                ctx.set_up_worker(&start);
            }
        }
        // What has no room goes to the next run.
        self.early = words.into_iter().filter(|&w| !ctx.mail(w)).collect();
        self.given = ctx.waiting();
        self.added = 0;
        self.mailed = false;
    }

    /// Notes whether this run has read its mailbox.
    fn see_reading(&mut self) {
        self.reads |= self.context().waiting() < self.given + self.added;
    }
}

struct State {
    members: [Option<Member>; MOST],
    /// The group has started and not every thread has ended.
    started: bool,
    /// Counts the starts.
    run: u32,
    /// When the last one was.
    since: Option<Instant>,
    /// An event has waited [`START_WAIT`] for its port in vain.
    portless: bool,
    terminated: bool,
    /// Why this run ends, from the first that said so.
    pending: Option<Exit>,
    /// How the last run ended.
    exit: Exit,
    destroyed: bool,
    /// Queues for the group's own events, by event type, oldest first.
    events: Vec<(u32, Queue)>,
    /// Queues by SPU port, for every thread of the group.
    ports: [Option<Queue>; 64],
}

impl State {
    fn running(&self) -> bool {
        self.members.iter().flatten().any(|m| m.running)
    }

    /// How long to wait for the threads that run: `else_wait`, unless each was told to stop and will.
    fn patience(&self, else_wait: Duration) -> Duration {
        let stops = |m: &Member| {
            !matches!(m.program, Some(Program::StandIn(_)))
                && m.ctx.as_ref().is_some_and(|c| c.stopping())
        };
        if self
            .members
            .iter()
            .flatten()
            .filter(|m| m.running)
            .all(stops)
        {
            STOPPING_WAIT
        } else {
            else_wait
        }
    }

    fn stop_all(&self) {
        for m in self.members.iter().flatten().filter(|m| m.running) {
            if let Some(ctx) = &m.ctx {
                ctx.stop();
            }
        }
    }
}

pub struct Group {
    id: u32,
    name: String,
    count: usize,
    state: Mutex<State>,
    /// A thread or the whole group ended.
    ended: Condvar,
    /// A port was bound, or an SPU that waits for one should stop.
    bound: Condvar,
}

/// The groups and threads by id.
struct Table {
    groups: BTreeMap<u32, Arc<Group>>,
    threads: BTreeMap<u32, (Arc<Group>, usize)>,
    next_group: u32,
    next_thread: u32,
}

static TABLE: RwLock<Table> = RwLock::new(Table {
    groups: BTreeMap::new(),
    threads: BTreeMap::new(),
    next_group: 0x1000,
    next_thread: 0x2000,
});

fn group(id: u32) -> Option<Arc<Group>> {
    let t = TABLE.read().unwrap_or_else(PoisonError::into_inner);
    t.groups.get(&id).cloned()
}

/// Whether there is a group `id`.
#[must_use]
pub fn exists(id: u32) -> bool {
    group(id).is_some()
}

fn thread(tid: u32) -> Option<(Arc<Group>, usize)> {
    let t = TABLE.read().unwrap_or_else(PoisonError::into_inner);
    t.threads.get(&tid).cloned()
}

/// Runs `f` on thread `tid` with its group locked; `None` when there is no such thread.
fn with_thread<R>(tid: u32, f: impl FnOnce(&Group, &mut Member) -> R) -> Option<R> {
    let (g, slot) = thread(tid)?;
    let mut s = g.lock();
    let m = s.members[slot].as_mut().filter(|m| m.tid == tid)?;
    Some(f(&g, m))
}

impl Group {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits on `cv` until `end`; true once that has passed.
    fn wait<'a>(
        cv: &Condvar,
        s: MutexGuard<'a, State>,
        end: Instant,
    ) -> (MutexGuard<'a, State>, bool) {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return (s, true);
        }
        let (s, _) = cv
            .wait_timeout(s, left)
            .unwrap_or_else(PoisonError::into_inner);
        (s, false)
    }

    /// Waits for every thread to end, up to [`STOP_WAIT`] or, once told to, [`STOPPING_WAIT`]; false when
    /// one still runs.
    fn quiet<'a>(&'a self, mut s: MutexGuard<'a, State>) -> (MutexGuard<'a, State>, bool) {
        let start = Instant::now();
        while s.running() {
            let end = start + s.patience(STOP_WAIT);
            let late;
            (s, late) = Self::wait(&self.ended, s, end);
            if late {
                return (s, false);
            }
        }
        (s, true)
    }

    /// The last thread of a run has ended.
    fn finish(&self, s: &mut State) {
        let worst = s.members.iter().flatten().map(|m| m.exit_status).min();
        s.exit = s.pending.take().unwrap_or(Exit {
            cause: ALL_THREADS_EXIT,
            status: worst.unwrap_or(0).min(0),
        });
        s.started = false;
        // Before a joiner can wake: it may look for the event at once.
        if let Some((_, q)) = s.events.iter().rev().find(|(_, q)| q.is_live()) {
            let status = i64::from(s.exit.status).cast_unsigned();
            q.push(u64::from(self.id), [status, u64::from(s.exit.cause), 0]);
        }
    }

    /// Runs `program` on this thread as thread `slot`, which is marked running and set up, until
    /// it has ended and no word the PPU sent it is left.
    fn run(&self, slot: usize, program: Program) {
        host::pause();
        loop {
            let job = {
                let mut s = self.lock();
                let Some(m) = s.members[slot].as_mut() else {
                    return;
                };
                let ctx = m.context();
                (m.tid, m.args_ea, ctx)
            };
            let outcome = self.execute(program, &job);
            host::pause();

            let mut s = self.lock();
            let stopped = s.terminated || s.pending.is_some();
            let Some(m) = s.members[slot].as_mut() else {
                return;
            };
            if matches!(program, Program::StandIn(_)) && std::mem::take(&mut m.mailed) && !stopped {
                continue;
            }
            // A word can come in as a worker ends, and its writer has been told it arrived. One
            // that a run leaves unread is no reason for another, or a worker that never reads
            // would run for ever.
            m.see_reading();
            let left = job.2.waiting() + m.early.len();
            if matches!(program, Program::Worker(..) | Program::Interpreted)
                && left > 0
                && (m.mailed || left < m.given)
                && !stopped
            {
                m.set_up(self.id, program, false);
                continue;
            }
            m.running = false;
            m.exit_status = match outcome {
                Outcome::Exit(v) => v,
                Outcome::GroupExit(_) | Outcome::Fault => 0,
            };
            if let Outcome::GroupExit(status) = outcome {
                // The whole group stops with it.
                let cause = GROUP_EXIT;
                s.pending.get_or_insert(Exit { cause, status });
                s.stop_all();
            }
            if s.started && !s.running() {
                self.finish(&mut s);
            }
            drop(s);
            self.ended.notify_all();
            self.bound.notify_all();
            return;
        }
    }

    fn execute(&self, program: Program, (tid, args_ea, ctx): &(u32, u32, Arc<Context>)) -> Outcome {
        let engine = match program {
            // SAFETY: the function's own contract, as the port registered it.
            Program::StandIn(f) => {
                return Outcome::Exit(unsafe { (f.run)(*tid, *args_ea, 0, f.user) });
            }
            Program::Lifted => Engine::Dispatch,
            Program::Worker(f, _) => Engine::Entry(f),
            Program::Interpreted => Engine::Interpret,
        };
        // SAFETY: the thread is marked running, so nothing else sets its context up or runs it.
        let ran = unsafe { ctx.run(engine) };
        match program {
            Program::Lifted => return ran.outcome,
            // Only the interrupting mailbox raises an event, but a worker that reports on the
            // plain one alone would leave the PPU waiting: one event a run.
            _ => {
                if let Some(word) = ran.word {
                    out_word(self.id, *tid, word, true);
                }
            }
        }
        Outcome::Exit(if matches!(program, Program::Interpreted) {
            ran.code.cast_signed()
        } else {
            0
        })
    }
}

/// `sys_spu_thread_group_create`: a group for `count` threads.
///
/// # Errors
/// `EAGAIN` when there are [`MAX_GROUPS`] already.
pub fn create(count: u32, name: String) -> Result<u32, i32> {
    let mut t = TABLE.write().unwrap_or_else(PoisonError::into_inner);
    if t.groups.len() >= MAX_GROUPS {
        return Err(EAGAIN);
    }
    let id = t.next_group;
    t.next_group += 1;
    let g = Group {
        id,
        name,
        count: (count as usize).min(MOST),
        state: Mutex::new(State {
            members: [const { None }; MOST],
            started: false,
            run: 0,
            since: None,
            portless: false,
            terminated: false,
            pending: None,
            exit: Exit {
                cause: ALL_THREADS_EXIT,
                status: 0,
            },
            destroyed: false,
            events: Vec::new(),
            ports: [None; 64],
        }),
        ended: Condvar::new(),
        bound: Condvar::new(),
    };
    t.groups.insert(id, Arc::new(g));
    drop(t);
    Ok(id)
}

/// `sys_spu_thread_initialize`: makes thread `slot` of group `id`. The image and the arguments are
/// the thread's from now on: titles use one block for several threads.
///
/// # Errors
/// `ESRCH` for no such group, `EINVAL` past its threads, `EBUSY` for a thread that is there.
pub fn initialize(
    id: u32,
    slot: u32,
    image: Image,
    args_ea: u32,
    args: [u64; 4],
) -> Result<u32, i32> {
    let g = group(id).ok_or(ESRCH)?;
    let slot = slot as usize;
    if slot >= g.count {
        return Err(EINVAL);
    }
    let mut s = g.lock();
    if s.destroyed {
        return Err(ESRCH);
    }
    if s.members[slot].is_some() {
        return Err(EBUSY);
    }
    let tid = {
        let mut t = TABLE.write().unwrap_or_else(PoisonError::into_inner);
        let tid = t.next_thread;
        t.next_thread += 1;
        t.threads.insert(tid, (Arc::clone(&g), slot));
        tid
    };
    s.members[slot] = Some(Member {
        tid,
        image,
        args,
        args_ea,
        or_signals: 0,
        exit_status: 0,
        running: false,
        program: None,
        early: Vec::new(),
        mailed: false,
        given: 0,
        added: 0,
        reads: false,
        ctx: None,
        ports: Vec::new(),
    });
    Ok(tid)
}

/// `sys_spu_thread_group_start`: starts every thread. `ESTAT` while one runs.
#[must_use]
pub fn start(id: u32) -> i32 {
    let Some(g) = group(id) else {
        return ESRCH;
    };
    let mut s = g.lock();
    if s.destroyed {
        return ESRCH;
    }
    if s.running() {
        eprintln!("[SPU] group_start id=0x{id:X}: a thread is still running -> CELL_ESTAT");
        return ESTAT;
    }
    s.started = true;
    s.run = s.run.wrapping_add(1);
    s.since = Some(Instant::now());
    s.terminated = false;
    s.pending = None;
    // All of them count as running before the first can end, or it would end the run.
    let (mut spawn, mut here) = (Vec::new(), Vec::new());
    for (slot, m) in (0..).zip(&mut s.members) {
        let Some(m) = m else { continue };
        m.exit_status = 0;
        m.program = m.choose();
        let Some(program) = m.program else {
            eprintln!(
                "[SPU] group_start id=0x{id:X} tid=0x{:X} entry=0x{:08X}: no code for its program, it ends at once",
                m.tid, m.image.entry
            );
            continue;
        };
        m.set_up(id, program, true);
        m.running = true;
        let how = match program {
            Program::Lifted => "its lifted image",
            Program::StandIn(_) => "a host function",
            Program::Worker(..) => "its registered image",
            Program::Interpreted => "the interpreter",
        };
        eprintln!(
            "[SPU] group_start id=0x{id:X} tid=0x{:X} entry=0x{:08X} args=0x{:08X} -> {how}",
            m.tid, m.image.entry, m.args_ea
        );
        // An interpreted program computes and stops, and the PPU reads its results right after:
        // it runs before the start returns, unless RD_SPU_INTERP_ASYNC.
        if matches!(program, Program::Interpreted) && !host::interpret_async() {
            here.push((slot, program));
        } else {
            spawn.push((slot, program));
        }
    }
    for (slot, program) in spawn {
        if let Err(e) = host::spawn(&g, slot, program) {
            eprintln!("[SPU] group_start id=0x{id:X}: no host thread for SPU {slot}: {e}");
            if let Some(m) = &mut s.members[slot] {
                m.running = false;
            }
        }
    }
    if !s.running() {
        g.finish(&mut s);
        g.ended.notify_all();
    }
    drop(s);
    for (slot, program) in here {
        g.run(slot, program);
    }
    OK
}

/// `sys_spu_thread_group_join`: waits for the group's threads to end; how its last run ended.
/// `None` for no such group.
#[must_use]
pub fn join(id: u32) -> Option<Exit> {
    let g = group(id)?;
    let mut s = g.lock();
    let run = s.run;
    let mut told = None;
    while s.started && s.run == run {
        if s.terminated {
            let end = *told.get_or_insert_with(Instant::now) + s.patience(TERMINATED_WAIT);
            let late;
            (s, late) = Group::wait(&g.ended, s, end);
            if late {
                eprintln!("[SPU] group_join id=0x{id:X}: terminated, but a thread still runs");
                return s.pending.or(Some(s.exit));
            }
        } else {
            s = g.ended.wait(s).unwrap_or_else(PoisonError::into_inner);
        }
    }
    Some(s.exit)
}

/// `sys_spu_thread_group_terminate`: stops the group's threads. Without a run there is nothing to
/// stop, and how the last one ended stands.
pub fn terminate(id: u32, status: i32) {
    let Some(g) = group(id) else {
        return;
    };
    let mut s = g.lock();
    if !s.started {
        return;
    }
    let cause = TERMINATED;
    s.pending.get_or_insert(Exit { cause, status });
    s.terminated = true;
    s.stop_all();
    // An SPU may be waiting for a port, and a joiner now waits only so long.
    g.bound.notify_all();
    g.ended.notify_all();
    if !g.quiet(s).1 {
        eprintln!("[SPU] group_terminate id=0x{id:X}: a thread has not stopped yet");
    }
}

/// `sys_spu_thread_group_destroy`. A shutdown often tells its threads to quit and destroys the
/// group without a join, so running ones get a moment; then it is `EBUSY`.
#[must_use]
pub fn destroy(id: u32) -> i32 {
    let Some(g) = group(id) else {
        return OK;
    };
    let (mut s, quiet) = g.quiet(g.lock());
    if !quiet {
        eprintln!("[SPU] group_destroy id=0x{id:X}: a thread is still running -> CELL_EBUSY");
        return EBUSY;
    }
    s.destroyed = true;
    let members = std::mem::take(&mut s.members);
    let mut t = TABLE.write().unwrap_or_else(PoisonError::into_inner);
    t.groups.remove(&id);
    for m in members.iter().flatten() {
        t.threads.remove(&m.tid);
    }
    OK
}

/// `sys_spu_thread_get_exit_status`.
///
/// # Errors
/// `ESRCH`, and `ESTAT` while the thread runs.
pub fn exit_status(tid: u32) -> Result<i32, i32> {
    with_thread(tid, |_, m| {
        if m.running {
            Err(ESTAT)
        } else {
            Ok(m.exit_status)
        }
    })
    .unwrap_or(Err(ESRCH))
}

/// `sys_spu_thread_set_argument`: for the thread's next run.
pub fn set_argument(tid: u32, ea: u32, args: [u64; 4]) {
    with_thread(tid, |_, m| (m.args_ea, m.args) = (ea, args));
}

/// `sys_spu_thread_write_spu_mb`: a word for the thread's inbound mailbox.
///
/// With four words waiting it waits for room, for some titles take an error for success and then
/// wait for the answer; `EBUSY` after [`MAIL_WAIT`] or [`ROOM_WAIT`]. For a thread there is none of,
/// the word is dropped and it is no error: that would end the title's printf thread over an SPU of
/// ours that is gone early.
#[must_use]
pub fn mail(tid: u32, word: u32) -> i32 {
    let asked = Instant::now();
    loop {
        let Some((g, slot)) = thread(tid) else {
            host::note_lost_word(tid);
            return OK;
        };
        let mut s = g.lock();
        let Some(m) = s.members[slot].as_mut() else {
            continue;
        };
        match m.program {
            // It has no mailbox to read: a word is one more call.
            Some(Program::StandIn(_)) if m.running => {
                m.mailed = true;
                return OK;
            }
            _ if m.running => {
                m.mailed = true;
                if m.context().mail(word) {
                    m.added += 1;
                    return OK;
                }
                m.see_reading();
                let worker = matches!(m.program, Some(Program::Worker(..) | Program::Interpreted));
                let patient = worker && m.reads;
                if asked.elapsed() >= if patient { ROOM_WAIT } else { MAIL_WAIT } {
                    if patient {
                        // Until it reads another.
                        m.reads = false;
                        (m.given, m.added) = (m.context().waiting(), 0);
                    }
                    return EBUSY;
                }
            }
            None => {
                // A thread there is no code for never takes them.
                if m.early.len() < EARLY {
                    m.early.push(word);
                }
                return OK;
            }
            // It has exited, and nothing will read the word.
            Some(Program::Lifted) => return OK,
            Some(program) => {
                // For a stand-in the word is the call, not something to read.
                if !matches!(program, Program::StandIn(_)) {
                    m.early.push(word);
                }
                m.set_up(g.id, program, false);
                m.running = true;
                drop(s);
                // Here, not on a host thread: the PPU's next step is to wait for the answer.
                g.run(slot, program);
                return OK;
            }
        }
        drop(s);
        // The SPU's side of the mailbox is C and announces nothing.
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Words waiting for thread `tid` to run (tests).
#[cfg(test)]
pub fn kept(tid: u32) -> usize {
    with_thread(tid, |_, m| m.early.len()).unwrap_or(0)
}

/// `sys_spu_thread_write_snr`: signal register `n`, 0 or 1. False when there is no such thread.
#[must_use]
pub fn signal(tid: u32, n: usize, v: u32) -> bool {
    with_thread(tid, |_, m| {
        if let Some(ctx) = &m.ctx {
            ctx.signal(n, v, m.or_signals >> n & 1 != 0);
        }
    })
    .is_some()
}

/// `sys_spu_thread_set_spu_cfg`: bits 0 and 1 make a signal register collect bits.
#[must_use]
pub fn set_config(tid: u32, v: u64) -> i32 {
    if v > 3 {
        return EINVAL;
    }
    with_thread(tid, |_, m| m.or_signals = v).map_or(ESRCH, |()| OK)
}

/// `sys_spu_thread_get_spu_cfg`.
#[must_use]
pub fn config(tid: u32) -> Option<u64> {
    with_thread(tid, |_, m| m.or_signals)
}

/// The thread's context, with its local store, made if it has none yet.
#[must_use]
pub fn context(tid: u32) -> Option<Arc<Context>> {
    with_thread(tid, |_, m| m.context())
}

/// `sys_spu_thread_connect_event`: SPU port `port` of the thread sends to queue `id`. A port that
/// is bound already is bound anew.
#[must_use]
pub fn connect(tid: u32, id: u32, port: u32) -> i32 {
    let Some(q) = Queue::live(id) else {
        return ESRCH;
    };
    with_thread(tid, |g, m| {
        match m.ports.iter_mut().find(|p| p.0 == port) {
            Some(p) => p.1 = q,
            None => m.ports.push((port, q)),
        }
        g.bound.notify_all();
    })
    .map_or(ESRCH, |()| OK)
}

/// `sys_spu_thread_disconnect_event`: once it returns, nothing more comes from that port.
#[must_use]
pub fn disconnect(tid: u32, port: u32) -> i32 {
    with_thread(tid, |_, m| {
        let before = m.ports.len();
        m.ports.retain(|p| p.0 != port);
        m.ports.len() != before
    })
    .map_or(ESRCH, |was| if was { OK } else { ENOTCONN })
}

/// `sys_spu_thread_group_connect_event`: the group's own events of type `kind` go to queue `id`.
#[must_use]
pub fn group_connect(id: u32, to: u32, kind: u32) -> i32 {
    let (Some(g), Some(q)) = (group(id), Queue::live(to)) else {
        return ESRCH;
    };
    let mut s = g.lock();
    s.events.retain(|e| e.0 != kind);
    s.events.push((kind, q));
    OK
}

/// `sys_spu_thread_group_disconnect_event`.
pub fn group_disconnect(id: u32, kind: u32) {
    if let Some(g) = group(id) {
        g.lock().events.retain(|e| e.0 != kind);
    }
}

/// `sys_spu_thread_group_connect_event_all_threads`: binds the first port of `mask` that is free
/// in the group to queue `to`.
///
/// # Errors
/// `ESRCH`, `EINVAL` for no ports, `EISCONN` when none is free.
pub fn group_connect_ports(id: u32, to: u32, mask: u64) -> Result<u8, i32> {
    let g = group(id).ok_or(ESRCH)?;
    if mask == 0 {
        return Err(EINVAL);
    }
    let q = Queue::live(to).ok_or(ESRCH)?;
    let mut s = g.lock();
    // A port whose queue is gone is free.
    let (port, slot) = (0u8..)
        .zip(&mut s.ports)
        .find(|(p, q)| mask >> p & 1 != 0 && q.is_none_or(|q| !q.is_live()))
        .ok_or(EISCONN)?;
    *slot = Some(q);
    drop(s);
    g.bound.notify_all();
    Ok(port)
}

/// `sys_spu_thread_group_disconnect_event_all_threads`.
#[must_use]
pub fn group_disconnect_port(id: u32, port: u32) -> i32 {
    let Some(g) = group(id) else {
        return ESRCH;
    };
    let mut s = g.lock();
    match s.ports.get_mut(port as usize) {
        None => EINVAL,
        Some(p) => p.take().map_or(ENOTCONN, |_| OK),
    }
}

/// An SPU thread's `send_event` or `throw_event` on `port` (0 to 63), with its two data words.
/// `answer` gets what the SPU is told: `EBUSY` for a full queue, `ENOTCONN` for a port nobody has bound
/// within [`BIND_WAIT`], or [`START_WAIT`] of the group's start.
///
/// The answer goes to the SPU's mailbox before the group's lock is let go: the event wakes a PPU
/// thread whose next step may be to write that mailbox, and the SPU would take that word for the
/// answer.
pub fn user_event(
    group_id: u32,
    tid: u32,
    port: u32,
    value: u32,
    data: u32,
    answer: impl FnOnce(i32),
) {
    /// `SYS_SPU_THREAD_EVENT_USER_KEY`.
    const SOURCE: u64 = 0xFFFF_FFFF_5350_5501;
    let Some(g) = group(group_id) else {
        return answer(ENOTCONN);
    };
    let slot = thread(tid)
        .filter(|(of, _)| Arc::ptr_eq(of, &g))
        .map(|t| t.1);
    static IN_VAIN: AtomicU32 = AtomicU32::new(0);
    let asked = Instant::now();
    let mut s = g.lock();
    // An interpreted program runs inside the start: whoever would bind the port waits for it.
    let after_start = slot
        .and_then(|i| s.members[i].as_ref())
        .is_some_and(|m| !matches!(m.program, Some(Program::Interpreted)))
        && !s.portless
        && IN_VAIN.load(Ordering::Relaxed) < MOST_IN_VAIN;
    let until = (s.since.filter(|_| after_start)).map_or(asked, |t| t + START_WAIT);
    let end = until.max(asked + BIND_WAIT);
    let mut late = false;
    loop {
        let m = slot.and_then(|i| s.members[i].as_ref());
        let bound = m
            .and_then(|m| m.bound(port))
            .or_else(|| s.ports.get(port as usize).copied().flatten());
        if let Some(q) = bound {
            let word = u64::from(port) << 32 | u64::from(value & 0xFF_FFFF);
            // Under the lock, so that nothing arrives after a disconnect has returned.
            return answer(q.push(SOURCE, [u64::from(tid), word, u64::from(data)]));
        }
        // Nothing binds a port for a thread that is not there, or should stop.
        if m.is_none_or(|m| m.ctx.as_ref().is_some_and(|c| c.stopping())) {
            return answer(ENOTCONN);
        }
        // Bound at the last moment is bound: this comes after a look at the ports.
        if late {
            if after_start && end == until {
                s.portless = true;
                IN_VAIN.fetch_add(1, Ordering::Relaxed);
            }
            host::note_no_port(tid, port, asked.elapsed());
            return answer(ENOTCONN);
        }
        (s, late) = Group::wait(&g.bound, s, end);
    }
}

/// Runs `f`, which wakes PPU threads and answers an SPU of the group, with the group locked: as
/// for [`user_event`], no word of theirs gets in between.
pub fn undivided(id: u32, f: impl FnOnce()) {
    let g = group(id);
    let _s = g.as_ref().map(|g| g.lock());
    f();
}

/// An SPU's word that names no user event, for whoever listens: the queue of the port in its top
/// byte, else the first the thread bound, else the group's.
pub fn out_word(group_id: u32, tid: u32, value: u32, interrupt: bool) {
    let from = u64::from(tid) << 32 | if interrupt { 2 } else { 1 };
    let word = [u64::from(value), 0, 0];
    let own = with_thread(tid, |_, m| {
        let q = m
            .bound(value >> 24)
            .or_else(|| m.ports.first().map(|p| p.1))?;
        q.push(from, word);
        Some(())
    });
    if own.flatten().is_none()
        && let Some(g) = group(group_id)
        && let Some((_, q)) = g.lock().events.last()
    {
        q.push(from, word);
    }
}

/// `RD_SPU_INTERP`: runs the interpreted worker whose first queue is `id` once more, with its
/// image loaded anew; false when there is none, or it runs. `work` is the event that asks for it:
/// the worker gets it from `sys_spu_thread_receive_event`, and in its mailbox too with
/// `RD_SPU_FRAME_MBOX`.
#[must_use]
pub fn run_worker_of(id: u32, work: u32) -> bool {
    static MAILED: OnceLock<bool> = OnceLock::new();
    let threads: Vec<_> = {
        let t = TABLE.read().unwrap_or_else(PoisonError::into_inner);
        t.threads.values().cloned().collect()
    };
    for (g, slot) in threads {
        let mut s = g.lock();
        let Some(m) = s.members[slot].as_mut() else {
            continue;
        };
        if m.ports.first().is_none_or(|p| p.1.id != id) || m.image.segments.is_empty() {
            continue;
        }
        if m.running {
            return false;
        }
        if work != 0 && env_on(&MAILED, "RD_SPU_FRAME_MBOX") {
            m.early.push(work);
        }
        m.set_up(g.id, Program::Interpreted, true);
        m.running = true;
        drop(s);
        g.run(slot, Program::Interpreted);
        return true;
    }
    false
}

mod host {
    //! What the groups need from the host and the rest of the runtime.
    use super::{
        Arc, CString, Duration, Group, HOST_STACK, OnceLock, Program, SpuFn, c_int, env_on,
    };
    use crate::lv2::cell::first;
    use std::sync::atomic::AtomicU32;

    pub fn interpret() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        env_on(&ON, "RD_SPU_INTERP")
    }

    pub fn interpret_async() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        env_on(&ON, "RD_SPU_INTERP_ASYNC")
    }

    pub fn note_lost_word(tid: u32) {
        static SEEN: AtomicU32 = AtomicU32::new(0);
        if first(&SEEN, 8) {
            eprintln!("[SPU] write_spu_mb: no thread 0x{tid:X}; the word is dropped");
        }
    }

    pub fn note_no_port(tid: u32, port: u32, waited: Duration) {
        static SEEN: AtomicU32 = AtomicU32::new(0);
        if first(&SEEN, 8) {
            eprintln!(
                "[SPU] event of thread 0x{tid:X} on port {port}: nobody bound it in {} ms",
                waited.as_millis()
            );
        }
    }

    /// The lifted image registered for the ELF at `elf`: its entry and number.
    #[cfg(not(test))]
    pub fn registered(elf: u32) -> Option<(SpuFn, c_int)> {
        use crate::spu::images::{self, Elf};
        /// An SPU program is at most 256 KB and its headers.
        const LARGEST: usize = 1 << 20;
        let base = crate::vm::base();
        if elf == 0 || base.is_null() {
            return None;
        }
        let most = LARGEST.min((u32::MAX - elf) as usize);
        // SAFETY: the guest space spans every 32-bit address, and a game leaves a program alone
        // while it starts threads of it.
        let bytes = unsafe { std::slice::from_raw_parts(base.add(elf as usize), most) };
        let image = images::find(&bytes[..Elf::new(bytes)?.size()]).1?;
        Some((image.entry, image.id))
    }

    /// In a test, the program registered for a number in the place of an ELF.
    #[cfg(test)]
    pub fn registered(elf: u32) -> Option<(SpuFn, c_int)> {
        crate::spu::lifted_thread::engine::find(elf).map(|(id, f)| (f, id))
    }

    /// Starts thread `slot` of `g` on a host thread.
    pub fn spawn(g: &Arc<Group>, slot: usize, program: Program) -> std::io::Result<()> {
        static BIG: OnceLock<bool> = OnceLock::new();
        let kind = if matches!(program, Program::StandIn(_)) {
            "spu-hle"
        } else {
            "spu"
        };
        let name = if g.name.is_empty() { "group" } else { &g.name };
        let name = format!("{kind} {name}:{slot}").replace('\0', "");
        let stack = if env_on(&BIG, "SPU_HOST_STACK_BIG") {
            512 << 20
        } else {
            HOST_STACK
        };
        let start = |stack: Option<usize>| {
            let g = Arc::clone(g);
            let label = CString::new(name.as_str()).unwrap_or_default();
            let b = std::thread::Builder::new().name(name.clone());
            let b = match stack {
                Some(size) => b.stack_size(size),
                None => b,
            };
            b.spawn(move || {
                crate::thread::thread_started(&label);
                // Room for the crash handler when a guest call chain overflows the stack.
                #[cfg(windows)]
                // SAFETY: a plain call about this thread.
                unsafe {
                    let mut bytes = 256 * 1024;
                    windows_sys::Win32::System::Threading::SetThreadStackGuarantee(&raw mut bytes);
                }
                let who = g.lock().members[slot].as_ref().map_or(0, |m| m.tid);
                crate::tprof::ps3_tprof_thread(b'S' as std::ffi::c_char, who);
                g.run(slot, program);
                crate::tprof::ps3_tprof_thread_exit();
            })
            .map(drop)
        };
        // A host that will not reserve that much gets the thread on a default stack: a shallow
        // one runs fine there.
        start(Some(stack)).or_else(|_| start(None))
    }

    /// A test makes threads stumble here, to try other orders.
    #[cfg(not(test))]
    pub const fn pause() {}
    #[cfg(test)]
    pub fn pause() {
        super::super::spu_group_tests::stumble();
    }
}
