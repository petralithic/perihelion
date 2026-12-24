use super::{
    ClaimCtx, Host, MAX_SLOTS, MAX_WID, Options, Refused, State, again, api_lock, api_unlock, find,
    line_committed, offer, release, request_written, reserve, returned, start, stop, wait_idle,
};
use crate::spu::spurs_admit::{Admit, Kick, Pass, Rule};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

/// The coordinator's pass, with its claims as (slot, wid): the audio's own slot goes first.
fn pass(i: usize, st: &mut State, kick_pass: bool, host: &dyn Host) -> Vec<(usize, u32)> {
    let filled = offer(i, st, kick_pass, None, host);
    let own = st.audio_slot();
    own.into_iter()
        .chain(0..st.nspus)
        .filter(|&sn| filled & (1 << sn) != 0)
        .map(|sn| (sn, st.slot_wid[sn]))
        .collect()
}

/// One workload's guest state, as `spurs_try_claim` reads it.
#[derive(Clone, Copy, Debug, Default)]
struct Wkl {
    runnable: bool, // enabled bit, state 2, in use, policy module resolved
    prio: [bool; MAX_SLOTS],
    maxcont: u32,
    ready: u32,
    signal: bool,
    flagged: bool,
}

/// The guest side both versions run against.
#[derive(Clone, Debug)]
struct Guest {
    w: [Wkl; MAX_WID],
    audio: Option<u32>,
    curcont: [u32; MAX_WID],
}

impl Guest {
    fn enabled(&self) -> u32 {
        (0..MAX_WID)
            .filter(|&w| self.w[w].runnable)
            .fold(0, |m, w| m | 0x8000_0000 >> w)
    }

    /// The old C `spurs_try_claim` up to the admission test: may the workload take slot `sn`?
    fn eligible(&self, sn: usize, wid: u32, active: u32, enabled: u32) -> bool {
        let w = &self.w[wid as usize];
        enabled & (0x8000_0000 >> wid) != 0
            && w.runnable
            && w.prio[sn]
            && w.maxcont != 0
            && active < w.maxcont
    }

    /// The old C's consume step (the default rule spends one ready unit).
    fn consume(&mut self, wid: u32) {
        let w = &mut self.w[wid as usize];
        w.ready = w.ready.saturating_sub(1);
        w.signal = false;
        w.flagged = false;
    }

    fn admit(&self, wid: u32, ctx: ClaimCtx) -> Admit {
        let w = &self.w[wid as usize];
        Rule::Probing.admit(
            Kick {
                ready: w.ready,
                active: ctx.active,
                signalled: w.signal,
                flagged: w.flagged,
            },
            Pass {
                kick_pass: ctx.kick_pass,
                pass_no: ctx.pass_no,
                idle: ctx.idle,
            },
        )
    }
}

/// The Rust kernel's host over a [`Guest`].
struct Fake(Mutex<Guest>);

impl Host for Fake {
    fn enabled(&self, _: usize) -> u32 {
        self.0.lock().unwrap().enabled()
    }
    fn audio_wid(&self, _: usize) -> Option<u32> {
        self.0.lock().unwrap().audio
    }
    fn claim(&self, _: usize, sn: usize, wid: u32, ctx: ClaimCtx) -> Admit {
        let mut g = self.0.lock().unwrap();
        if !g.eligible(sn, wid, ctx.active, ctx.enabled) {
            return Admit::No;
        }
        let a = g.admit(wid, ctx);
        if a != Admit::No {
            g.consume(wid);
        }
        a
    }
    fn contention(&self, _: usize, wid: u32, active: u32) {
        self.0.lock().unwrap().curcont[wid as usize] = active;
    }
    fn run(&self, _: usize, _: usize) -> u32 {
        0
    }
    fn worker_enter(&self, _: usize, _: usize) {}
    fn worker_exit(&self, _: usize, _: usize) {}
    fn kernel_enter(&self, _: usize) {}
    fn request_watch(&self, _: usize, _: bool) {}
}

/// The old C kernel pass (`spurs_kernel_thread`'s body with `spurs_try_claim` inlined), as it
/// was, over its own copy of the state.
fn old_pass(st: &mut State, g: &mut Guest, kick_pass: bool) -> Vec<(usize, u32)> {
    let mut claims = Vec::new();
    if !kick_pass {
        st.pass_no = st.pass_no.wrapping_add(1);
    }
    let enabled = g.enabled();
    let try_claim = |st: &mut State, g: &mut Guest, sn: usize, wid: u32| -> bool {
        let w = wid as usize;
        if !g.eligible(sn, wid, u32::from(st.active[w]), enabled) {
            return false;
        }
        let wk = g.w[w];
        let kicked = wk.ready != 0 || wk.signal || wk.flagged;
        if kicked {
            st.idle[w] = 0;
        }
        if !kicked && (kick_pass || st.pass_no & ((1u32 << st.idle[w]) - 1) != 0) {
            return false;
        }
        g.consume(wid);
        st.active[w] += 1;
        g.curcont[w] = u32::from(st.active[w]);
        st.busy[sn] = true;
        st.slot_wid[sn] = wid;
        true
    };
    let nwid = if st.is2 { 32 } else { 16 };
    for sn in 0..st.nspus {
        if st.busy[sn] {
            continue;
        }
        if let Some(aw) = g.audio
            && try_claim(st, g, sn, aw)
        {
            claims.push((sn, aw));
            continue;
        }
        for _ in 0..nwid {
            let wid = st.cursor % nwid;
            st.cursor = (wid + 1) % nwid;
            if try_claim(st, g, sn, wid) {
                claims.push((sn, wid));
                break;
            }
        }
    }
    claims
}

/// The old C worker's bookkeeping after a module returns.
fn old_returned(st: &mut State, g: &mut Guest, sn: usize, polls: u32, idle_max: u32) {
    let w = st.slot_wid[sn] as usize;
    if st.active[w] != 0 {
        st.active[w] -= 1;
    }
    g.curcont[w] = u32::from(st.active[w]);
    if polls != 0 {
        st.idle[w] = 0;
    } else if u32::from(st.idle[w]) < idle_max {
        st.idle[w] += 1;
    }
    st.busy[sn] = false;
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
    fn chance(&mut self, n: u32) -> bool {
        self.next().is_multiple_of(n)
    }
}

fn random_guest(r: &mut Rng, nwid: usize) -> Guest {
    let mut g = Guest {
        w: [Wkl::default(); MAX_WID],
        audio: None,
        curcont: [0; MAX_WID],
    };
    for w in g.w.iter_mut().take(nwid) {
        *w = Wkl {
            runnable: !r.chance(4),
            prio: std::array::from_fn(|_| !r.chance(5)),
            maxcont: r.next() % 4,
            ready: if r.chance(3) { r.next() % 3 } else { 0 },
            signal: r.chance(6),
            flagged: r.chance(10),
        };
    }
    if r.chance(3) {
        g.audio = Some(r.next() % u32::try_from(nwid).unwrap());
    }
    g
}

fn same(a: &State, b: &State) -> bool {
    a.active == b.active
        && a.idle == b.idle
        && a.cursor == b.cursor
        && a.pass_no == b.pass_no
        && a.busy == b.busy
        && a.slot_wid == b.slot_wid
}

/// Synthetic workload sequences: random guest states and kicks, modules returning at random
/// with or without having polled, over many passes. The Rust pass (claims through the host,
/// bookkeeping in Rust) must claim the same slots for the same workloads, in the same order,
/// and leave the same admission state and guest contention as the old C loop.
#[test]
fn passes_match_the_old_c_on_synthetic_sequences() {
    let idle_max = super::idle_max();
    for seed in 1..=200u64 {
        let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let is2 = r.chance(3);
        let nwid = if is2 { 32 } else { 16 };
        let g0 = random_guest(&mut r, nwid);
        let mut st_new = State::new();
        st_new.nspus = 1 + (r.next() % 6) as usize;
        st_new.is2 = is2;
        st_new.opts = Options {
            audio_first: true,
            ..Options::default()
        };
        let mut st_old = State::new();
        st_old.nspus = st_new.nspus;
        st_old.is2 = is2;
        let fake = Fake(Mutex::new(g0.clone()));
        let mut g_old = g0;
        for step in 0..300 {
            // Requests arrive, as the PPU or an SPU would raise them.
            if r.chance(3) {
                let w = (r.next() as usize) % nwid;
                let ready = r.next() % 3;
                let signal = r.chance(2);
                g_old.w[w].ready = ready;
                g_old.w[w].signal = signal;
                let mut g = fake.0.lock().unwrap();
                g.w[w].ready = ready;
                g.w[w].signal = signal;
            }
            // Some running modules return.
            for sn in 0..st_old.nspus {
                if st_old.busy[sn] && r.chance(2) {
                    let polls = u32::from(r.chance(2));
                    old_returned(&mut st_old, &mut g_old, sn, polls, idle_max);
                    returned(0, &mut st_new, sn, polls, &fake);
                }
            }
            let kick_pass = r.chance(4);
            let a = old_pass(&mut st_old, &mut g_old, kick_pass);
            let b = pass(0, &mut st_new, kick_pass, &fake);
            let g_new = fake.0.lock().unwrap().clone();
            assert_eq!(a, b, "seed {seed} step {step}: claims");
            assert!(same(&st_old, &st_new), "seed {seed} step {step}: state");
            assert_eq!(
                g_old.curcont, g_new.curcont,
                "seed {seed} step {step}: contention"
            );
            for w in 0..nwid {
                assert_eq!(
                    g_old.w[w].ready, g_new.w[w].ready,
                    "seed {seed} step {step}"
                );
                assert_eq!(
                    g_old.w[w].signal, g_new.w[w].signal,
                    "seed {seed} step {step}"
                );
            }
        }
    }
}

#[test]
fn audio_first_off_skips_the_audio_offer() {
    let mut g = Guest {
        w: [Wkl::default(); MAX_WID],
        audio: Some(5),
        curcont: [0; MAX_WID],
    };
    for w in [0, 5] {
        g.w[w] = Wkl {
            runnable: true,
            prio: [true; MAX_SLOTS],
            maxcont: 1,
            ready: 1,
            ..Wkl::default()
        };
    }
    let mut st = State::new();
    st.nspus = 1;
    st.opts.audio_first = false;
    assert_eq!(
        pass(0, &mut st, false, &Fake(Mutex::new(g.clone()))),
        [(0, 0)]
    );
    let mut st = State::new();
    st.nspus = 1;
    st.opts.audio_first = true;
    assert_eq!(pass(0, &mut st, false, &Fake(Mutex::new(g))), [(0, 5)]);
}

/// On an instance with one virtual SPU the sound has a slot of its own: it starts while another
/// workload's module holds the SPU, and nothing else ever takes its slot.
#[test]
fn the_sound_does_not_wait_for_another_module() {
    let mut g = Guest {
        w: [Wkl::default(); MAX_WID],
        audio: Some(3),
        curcont: [0; MAX_WID],
    };
    for w in [0, 1, 3] {
        g.w[w] = Wkl {
            runnable: true,
            prio: [true; MAX_SLOTS],
            maxcont: 1,
            ready: 5,
            ..Wkl::default()
        };
    }
    for (lane, first) in [(false, vec![(0, 3)]), (true, vec![(1, 3), (0, 0)])] {
        let fake = Fake(Mutex::new(g.clone()));
        let mut st = State::new();
        st.nspus = 1;
        st.opts.audio_first = true;
        st.opts.audio_lane = lane;
        assert_eq!(pass(0, &mut st, false, &fake), first, "lane {lane}");
        if !lane {
            continue;
        }
        // Workload 0 still runs: the sound returns and starts again at once.
        for _ in 0..3 {
            returned(0, &mut st, 1, 1, &fake);
            assert_eq!(pass(0, &mut st, true, &fake), [(1, 3)]);
        }
        // The SPU is free again and the sound still runs: the next workload, never the sound.
        returned(0, &mut st, 0, 1, &fake);
        assert_eq!(pass(0, &mut st, false, &fake), [(0, 1)]);
        // Nothing requested: no probe on the shared slot.
        returned(0, &mut st, 0, 1, &fake);
        for w in [0, 1] {
            fake.0.lock().unwrap().w[w].ready = 0;
        }
        assert_eq!(pass(0, &mut st, false, &fake), []);
    }
    // Several virtual SPUs: as before.
    let mut st = State::new();
    st.nspus = 2;
    st.opts.audio_first = true;
    st.opts.audio_lane = true;
    assert_eq!(st.audio_slot(), None);
    assert_eq!(
        pass(0, &mut st, false, &Fake(Mutex::new(g))),
        [(0, 3), (1, 0)]
    );
}

/// The sound's worker goes on by itself while there is sound to do, and stops asking when a
/// module found nothing and nothing is requested, or the instance stops.
#[test]
fn the_sound_s_worker_goes_on_by_itself() {
    let mut g = Guest {
        w: [Wkl::default(); MAX_WID],
        audio: Some(3),
        curcont: [0; MAX_WID],
    };
    g.w[3] = Wkl {
        runnable: true,
        prio: [true; MAX_SLOTS],
        maxcont: 1,
        ready: 1,
        ..Wkl::default()
    };
    let fake = Fake(Mutex::new(g));
    let mut st = State::new();
    st.nspus = 1;
    st.opts.audio_lane = true;
    assert_eq!(pass(0, &mut st, false, &fake), [(1, 3)]);
    returned(0, &mut st, 1, 1, &fake); // it polled for work: look again
    assert!(again(0, &mut st, 1, &fake));
    returned(0, &mut st, 1, 0, &fake); // nothing found, nothing requested
    assert!(!again(0, &mut st, 1, &fake));
    assert!(!st.busy[1]);
    fake.0.lock().unwrap().w[3].ready = 1;
    assert!(again(0, &mut st, 1, &fake));
    returned(0, &mut st, 1, 1, &fake);
    st.stopping = true;
    assert!(!again(0, &mut st, 1, &fake));
}

/// A host whose policy modules block until released, for the threaded tests.
struct Live {
    guest: Mutex<Guest>,
    runs: AtomicU32,
    hold: AtomicBool,
    watching: AtomicBool,
}

impl Live {
    fn new() -> &'static Self {
        let mut g = Guest {
            w: [Wkl::default(); MAX_WID],
            audio: None,
            curcont: [0; MAX_WID],
        };
        g.w[3] = Wkl {
            runnable: true,
            prio: [true; MAX_SLOTS],
            maxcont: 2,
            ..Wkl::default()
        };
        Box::leak(Box::new(Self {
            guest: Mutex::new(g),
            runs: AtomicU32::new(0),
            hold: AtomicBool::new(false),
            watching: AtomicBool::new(false),
        }))
    }
    fn request(&self, ready: u32) {
        self.guest.lock().unwrap().w[3].ready = ready;
    }
}

impl Host for Live {
    fn enabled(&self, _: usize) -> u32 {
        self.guest.lock().unwrap().enabled()
    }
    fn audio_wid(&self, _: usize) -> Option<u32> {
        None
    }
    fn claim(&self, _: usize, sn: usize, wid: u32, ctx: ClaimCtx) -> Admit {
        let mut g = self.guest.lock().unwrap();
        if !g.eligible(sn, wid, ctx.active, ctx.enabled) {
            return Admit::No;
        }
        // Kicked only: no probes, so a test sees exactly the requests it made.
        if g.w[wid as usize].ready == 0 {
            return Admit::No;
        }
        g.consume(wid);
        Admit::Kicked
    }
    fn contention(&self, _: usize, wid: u32, active: u32) {
        self.guest.lock().unwrap().curcont[wid as usize] = active;
    }
    fn run(&self, _: usize, _: usize) -> u32 {
        self.runs.fetch_add(1, Ordering::SeqCst);
        while self.hold.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        1
    }
    fn worker_enter(&self, _: usize, _: usize) {}
    fn worker_exit(&self, _: usize, _: usize) {}
    fn kernel_enter(&self, _: usize) {}
    fn request_watch(&self, _: usize, on: bool) {
        self.watching.store(on, Ordering::SeqCst);
    }
}

fn until(what: &str, f: impl Fn() -> bool) {
    let t = Instant::now();
    while !f() {
        assert!(t.elapsed() < Duration::from_secs(5), "timed out: {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Instances are a global table of four; the threaded tests take turns.
static SERIAL: Mutex<()> = Mutex::new(());

fn run_lifecycle(ea: u32, opts: Options) {
    let host = Live::new();
    let i = reserve(ea).expect("reserve");
    assert!(start(i, 3, false, host, opts));
    assert_eq!(find(ea), Some(i));
    assert_eq!(host.watching.load(Ordering::SeqCst), opts.store_wake);
    // A request, then the commit hook's wake: one module runs and returns.
    host.request(1);
    line_committed(ea & !127);
    until("a module ran", || host.runs.load(Ordering::SeqCst) == 1);
    until("contention back to 0", || {
        host.guest.lock().unwrap().curcont[3] == 0
    });
    // Two requests at once take two slots (maxcont 2).
    host.hold.store(true, Ordering::SeqCst);
    host.request(2);
    line_committed(ea & !127);
    until("two modules run", || host.runs.load(Ordering::SeqCst) == 3);
    assert_eq!(host.guest.lock().unwrap().curcont[3], 2);
    // Stop is refused while they run.
    assert_eq!(stop(i, ea), Err(Refused::Busy));
    host.hold.store(false, Ordering::SeqCst);
    until("contention back to 0", || {
        host.guest.lock().unwrap().curcont[3] == 0
    });
    assert_eq!(stop(i, ea), Ok(()));
    assert!(!host.watching.load(Ordering::SeqCst));
    release(i);
    assert_eq!(find(ea), None);
}

#[test]
fn an_instance_runs_requests_and_stops_with_the_shared_wake() {
    let _s = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    run_lifecycle(0x0100_0000, Options::default());
}

#[test]
fn an_instance_runs_requests_and_stops_with_per_worker_and_store_wakes() {
    let _s = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    run_lifecycle(
        0x0100_1000,
        Options {
            worker_wake: true,
            store_wake: true,
            ..Options::default()
        },
    );
}

/// #711: a shutdown waits for the workload's running modules, bounded.
#[test]
fn wait_idle_waits_for_running_modules_up_to_its_limit() {
    let _s = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ea = 0x0100_2000;
    let host = Live::new();
    let i = reserve(ea).unwrap();
    assert!(start(i, 2, false, host, Options::default()));
    host.hold.store(true, Ordering::SeqCst);
    host.request(1);
    line_committed(ea);
    until("a module runs", || host.runs.load(Ordering::SeqCst) == 1);
    assert_eq!(api_lock(ea), Ok(i));
    assert!(
        !wait_idle(i, 3, Duration::from_millis(20)),
        "still running at the limit"
    );
    // A module that returns during the wait ends it.
    assert_eq!(api_lock(ea), Ok(i));
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        host.hold.store(false, Ordering::SeqCst);
    });
    assert!(wait_idle(i, 3, Duration::from_secs(5)));
    releaser.join().unwrap();
    // Locks were given up: another API call goes through.
    assert_eq!(api_lock(ea), Ok(i));
    api_unlock(i);
    assert_eq!(stop(i, ea), Ok(()));
    release(i);
}

#[test]
fn a_store_wake_from_the_scheduler_itself_is_ignored() {
    let _s = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ea = 0x0100_3000;
    let i = reserve(ea).unwrap();
    super::SCHED_WRITE.with(|w| w.set(true));
    request_written(i);
    assert!(!super::INSTS[i].kick.load(Ordering::SeqCst));
    super::SCHED_WRITE.with(|w| w.set(false));
    request_written(i);
    assert!(super::INSTS[i].kick.swap(false, Ordering::SeqCst));
    // Never started: end the reservation as a failed start would.
    assert!(start(i, 1, false, Live::new(), Options::default()));
    assert_eq!(stop(i, ea), Ok(()));
    release(i);
}

#[test]
fn api_lock_refuses_unknown_and_stopping_instances() {
    let _s = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(api_lock(0x0F00_0000), Err(Refused::Stat));
    let ea = 0x0100_4000;
    let i = reserve(ea).unwrap();
    // Reserved but still starting.
    assert_eq!(api_lock(ea), Err(Refused::Busy));
    assert_eq!(reserve(ea), Err(Refused::Busy));
    assert!(start(i, 1, false, Live::new(), Options::default()));
    assert_eq!(api_lock(ea), Ok(i));
    api_unlock(i);
    assert_eq!(stop(i, ea), Ok(()));
    assert_eq!(api_lock(ea), Err(Refused::Busy));
    release(i);
}

/// A panic under the registry lock gives the lock back.
#[test]
fn a_panic_releases_the_registry() {
    let r = std::panic::catch_unwind(|| super::with_registry(|| panic!("expected by the test")));
    assert!(r.is_err());
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(super::with_registry(|| 7)));
    assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(7));
}

/// Stretches the coordinator's timed pass (`pass_time`), so only what asks for a pass gets one.
pub static NO_TIMED_PASS: AtomicBool = AtomicBool::new(false);

/// A host whose modules each run until the test ends them, one step at a time.
struct Steps {
    guest: Mutex<Guest>,
    running: [AtomicBool; MAX_SLOTS],
    runs: AtomicU32,
    passes: AtomicU32,
    /// The highest contention each workload reached.
    most: Mutex<[u32; MAX_WID]>,
}

impl Host for Steps {
    fn enabled(&self, _: usize) -> u32 {
        self.passes.fetch_add(1, Ordering::SeqCst);
        self.guest.lock().unwrap().enabled()
    }
    fn audio_wid(&self, _: usize) -> Option<u32> {
        self.guest.lock().unwrap().audio
    }
    fn claim(&self, _: usize, sn: usize, wid: u32, ctx: ClaimCtx) -> Admit {
        let mut g = self.guest.lock().unwrap();
        // Kicked only, as in `Live`.
        if !g.eligible(sn, wid, ctx.active, ctx.enabled) || g.w[wid as usize].ready == 0 {
            return Admit::No;
        }
        g.consume(wid);
        Admit::Kicked
    }
    fn contention(&self, _: usize, wid: u32, active: u32) {
        self.guest.lock().unwrap().curcont[wid as usize] = active;
        let mut m = self.most.lock().unwrap();
        m[wid as usize] = m[wid as usize].max(active);
    }
    fn run(&self, _: usize, sn: usize) -> u32 {
        assert!(!self.running[sn].swap(true, Ordering::SeqCst));
        self.runs.fetch_add(1, Ordering::SeqCst);
        while self.running[sn].load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_micros(50));
        }
        1
    }
    fn worker_enter(&self, _: usize, _: usize) {}
    fn worker_exit(&self, _: usize, _: usize) {}
    fn kernel_enter(&self, _: usize) {}
    fn request_watch(&self, _: usize, _: bool) {}
}

/// An instance of five workers with two workloads of at most two modules each, no timed passes.
struct Rig {
    i: usize,
    ea: u32,
    host: &'static Steps,
    _serial: std::sync::MutexGuard<'static, ()>,
}

const RIG_SPUS: usize = 5;

impl Rig {
    fn new(ea: u32, opts: Options) -> Self {
        let serial = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        NO_TIMED_PASS.store(true, Ordering::Relaxed);
        let mut g = Guest {
            w: [Wkl::default(); MAX_WID],
            audio: None,
            curcont: [0; MAX_WID],
        };
        for w in [1, 2] {
            g.w[w] = Wkl {
                runnable: true,
                prio: [true; MAX_SLOTS],
                maxcont: 2,
                ..Wkl::default()
            };
        }
        let host: &'static Steps = Box::leak(Box::new(Steps {
            guest: Mutex::new(g),
            running: [const { AtomicBool::new(false) }; MAX_SLOTS],
            runs: AtomicU32::new(0),
            passes: AtomicU32::new(0),
            most: Mutex::new([0; MAX_WID]),
        }));
        let i = reserve(ea).expect("reserve");
        assert!(start(i, RIG_SPUS, false, host, opts));
        let rig = Self {
            i,
            ea,
            host,
            _serial: serial,
        };
        rig.settle(0);
        rig
    }

    fn request(&self, ready: [u32; 2]) {
        {
            let mut g = self.host.guest.lock().unwrap();
            for (w, n) in [1, 2].into_iter().zip(ready) {
                g.w[w].ready += n;
            }
        }
        line_committed(self.ea & !127);
    }

    fn busy(&self) -> Vec<usize> {
        (0..RIG_SPUS)
            .filter(|&sn| self.host.running[sn].load(Ordering::SeqCst))
            .collect()
    }

    /// Waits until `runs` modules have started and every other thread sleeps.
    fn settle(&self, runs: u32) {
        self.settled(Some(runs));
    }

    fn settled(&self, runs: Option<u32>) {
        let s = &super::INSTS[self.i];
        until("the threads settle", || {
            let g = s.lock.inner();
            let asleep: u32 = s
                .slot_wake
                .iter()
                .chain([&s.wake])
                .map(|b| b.sleepers.load(Ordering::Relaxed))
                .sum();
            // SAFETY: nobody holds the lock (`!g.on`), nor can take it while `g` lives.
            let given = if g.on {
                0
            } else {
                unsafe { s.st() }.busy.iter().filter(|&&b| b).count()
            };
            !g.on
                && g.waiting == 0
                && !s.kick.load(Ordering::SeqCst)
                && self.host.runs.load(Ordering::SeqCst)
                    == runs.unwrap_or_else(|| self.host.runs.load(Ordering::SeqCst))
                && given == self.busy().len()
                && asleep as usize == RIG_SPUS + 1 - self.busy().len()
        });
    }

    fn finish(&self, sn: usize) {
        self.host.running[sn].store(false, Ordering::SeqCst);
    }

    /// Lock takes, signals, threads woken, sleeps on a held lock and passes, so far.
    fn counts(&self) -> [u32; 5] {
        let n = &super::INSTS[self.i].lock.n;
        let [a, b, c, d] =
            [&n.taken, &n.signals, &n.woken, &n.blocked].map(|c| c.load(Ordering::Relaxed));
        [a, b, c, d, self.host.passes.load(Ordering::SeqCst)]
    }

    fn stop(self) {
        assert_eq!(stop(self.i, self.ea), Ok(()));
        release(self.i);
        NO_TIMED_PASS.store(false, Ordering::Relaxed);
    }
}

const JOBS: u32 = 200;

/// Two job lists with work waiting: every module that returns is followed by one more.
fn busy_mix(ea: u32, opts: Options) -> [u32; 5] {
    let r = Rig::new(ea, opts);
    r.request([JOBS, JOBS]);
    r.settle(4);
    let from = r.counts();
    for k in 0..JOBS {
        let busy = r.busy();
        r.finish(busy[k as usize % busy.len()]);
        r.settle(5 + k);
    }
    let to = r.counts();
    // Drain, then stop. By the count of runs: threads that were signalled and haven't woken yet
    // look settled, and a lost wake has to time out here.
    until("every job has run", || {
        for sn in r.busy() {
            r.finish(sn);
        }
        r.host.runs.load(Ordering::SeqCst) == 2 * JOBS && r.busy().is_empty()
    });
    r.settle(2 * JOBS);
    assert_eq!(
        r.host.most.lock().unwrap()[1..3],
        [2, 2],
        "contention limits"
    );
    r.stop();
    std::array::from_fn(|c| to[c] - from[c])
}

/// Single jobs with nothing behind them: a request, a run, idle again.
fn lone_jobs(ea: u32, opts: Options) -> [u32; 5] {
    let r = Rig::new(ea, opts);
    let from = r.counts();
    for k in 0..JOBS {
        r.request([1, 0]);
        r.settle(k + 1);
        r.finish(r.busy()[0]);
        r.settle(k + 1);
    }
    let to = r.counts();
    r.stop();
    std::array::from_fn(|c| to[c] - from[c])
}

fn show(what: &str, n: [u32; 5]) {
    let [taken, signals, woken, blocked, passes] = n.map(|n| f64::from(n) / f64::from(JOBS));
    println!(
        "{what}, a job: lock takes {taken:.2}, signals {signals:.2}, threads woken {woken:.2}, slept on the held lock {blocked:.2}, passes {passes:.2}"
    );
}

const TARGETED: Options = Options {
    disabled: false,
    audio_first: true,
    audio_lane: true,
    direct_next: false,
    worker_wake: true,
    store_wake: false,
};
const DIRECT: Options = Options {
    direct_next: true,
    ..TARGETED
};

/// Every job is run, within its contention limit, with a wake only for the thread that has
/// something to do; with no timed pass, a lost wake would hang the test.
#[test]
fn a_hand_off_wakes_only_the_thread_it_is_for() {
    let shared = Options {
        worker_wake: false,
        ..TARGETED
    };
    let old = [
        busy_mix(0x0100_5000, shared),
        lone_jobs(0x0100_5000, shared),
    ];
    let new = [
        busy_mix(0x0100_5000, TARGETED),
        lone_jobs(0x0100_5000, TARGETED),
    ];
    let direct = [
        busy_mix(0x0100_5000, DIRECT),
        lone_jobs(0x0100_5000, DIRECT),
    ];
    for (what, k) in [("work waiting", 0), ("lone jobs", 1)] {
        show(&format!("{what}, shared wake"), old[k]);
        show(&format!("{what}, targeted"), new[k]);
        show(&format!("{what}, direct"), direct[k]);
    }
    // The coordinator, then the worker it filled.
    assert_eq!(new[0][2], 2 * JOBS);
    // The coordinator for the request, the worker, the coordinator for the return, unless it was
    // still up from the last one.
    assert!((2 * JOBS + 1..=3 * JOBS).contains(&new[1][2]), "{new:?}");
    assert!(old[0][2] > new[0][2] && old[1][2] > new[1][2]);
    // The worker goes on by itself: one lock take, no signal, no wake, the same one pass.
    assert_eq!(direct[0], [JOBS, 0, 0, 0, JOBS]);
    // The coordinator for the request, then the worker.
    assert_eq!(direct[1][2], 2 * JOBS);
    // A pass for the request and one for the return, which the coordinator may still owe when
    // the next request comes and then serves with it.
    assert_eq!(direct[1][4], 2 * JOBS);
    assert!(new[1][4] <= 2 * JOBS);
}

/// Requests from several threads while modules return: none is lost, none runs twice.
#[test]
fn no_request_is_lost_with_commits_racing_returns() {
    let shared = Options {
        worker_wake: false,
        ..DIRECT
    };
    for opts in [TARGETED, DIRECT, shared] {
        race(opts);
    }
}

fn race(opts: Options) {
    let r = Rig::new(0x0100_6000, opts);
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        // Modules return as soon as they start.
        s.spawn(|| {
            while !done.load(Ordering::SeqCst) {
                for sn in r.busy() {
                    r.finish(sn);
                }
                std::hint::spin_loop();
            }
        });
        let posts: Vec<_> = [[1, 0], [0, 1], [1, 1]]
            .into_iter()
            .map(|n| {
                let r = &r;
                s.spawn(move || {
                    for _ in 0..500 {
                        r.request(n);
                    }
                })
            })
            .collect();
        for p in posts {
            p.join().unwrap();
        }
        let t = Instant::now();
        while r.host.runs.load(Ordering::SeqCst) != 2000 && t.elapsed() < Duration::from_secs(20) {
            std::thread::sleep(Duration::from_millis(1));
        }
        done.store(true, Ordering::SeqCst);
    });
    assert_eq!(r.host.runs.load(Ordering::SeqCst), 2000);
    for sn in r.busy() {
        r.finish(sn);
    }
    r.settle(2000);
    assert!(r.host.most.lock().unwrap().iter().all(|&n| n <= 2));
    r.stop();
}

/// A return that opens contention for a workload fills the other free slots too, as the
/// coordinator's pass did, and the coordinator isn't woken for it.
#[test]
fn a_return_fills_the_other_free_slots_too() {
    let r = Rig::new(0x0100_7000, DIRECT);
    r.request([2, 0]);
    r.settle(2);
    // Work arrives with no commit to announce it: nobody looks until a module returns.
    {
        let mut g = r.host.guest.lock().unwrap();
        g.w[1].ready = 2;
        g.w[2].ready = 2;
    }
    let from = r.counts();
    let first = r.busy()[0];
    r.finish(first);
    // One more of workload 1 (its limit is 2) and both of workload 2.
    r.settle(5);
    let to = r.counts();
    assert_eq!(r.busy().len(), 4);
    assert!(r.busy().contains(&first), "its own slot first");
    assert_eq!(to[2] - from[2], 2, "only the two workers filled");
    assert_eq!(to[4] - from[4], 1, "one pass");
    r.host.guest.lock().unwrap().w[1].ready = 0;
    while let Some(&sn) = r.busy().first() {
        r.finish(sn);
        r.settled(None);
    }
    r.stop();
}

/// With every other slot busy, a worker's own pass gives its slot what the old C coordinator's
/// next pass would have, and leaves the same state: audio first, priorities, contention, the
/// round robin and the idle probes' cadence.
#[test]
fn a_worker_s_own_pass_matches_the_old_coordinator_s() {
    let idle_max = super::idle_max();
    let mut taken = 0;
    for seed in 1..=100u64 {
        let mut r = Rng(seed.wrapping_mul(0xD134_2543_DE82_EF95) | 1);
        let g0 = random_guest(&mut r, 16);
        let nspus = 1 + (r.next() % 6) as usize;
        let mut st = State::new();
        st.nspus = nspus;
        let mut old = State::new();
        old.nspus = nspus;
        // The other slots run a workload outside the mix for good.
        for s in [&mut st, &mut old] {
            s.busy = std::array::from_fn(|sn| sn < nspus);
            s.slot_wid = [31; MAX_SLOTS];
        }
        let fake = Fake(Mutex::new(g0.clone()));
        let mut g_old = g0;
        let sn = r.next() as usize % nspus;
        for step in 0..200 {
            if r.chance(3) {
                let (w, ready) = (r.next() as usize % 16, r.next() % 3);
                g_old.w[w].ready = ready;
                fake.0.lock().unwrap().w[w].ready = ready;
            }
            if st.busy[sn] {
                let polls = u32::from(r.chance(2));
                old_returned(&mut old, &mut g_old, sn, polls, idle_max);
                returned(0, &mut st, sn, polls, &fake);
            }
            let a = old_pass(&mut old, &mut g_old, false);
            let b = offer(0, &mut st, false, Some(sn), &fake);
            assert_eq!(a.iter().fold(0, |m, &(k, _)| m | 1 << k), b);
            assert!(same(&old, &st), "seed {seed} step {step}: state");
            taken += b.count_ones();
        }
    }
    assert!(taken > 1000);
}

/// Two job lists that never run dry don't keep the slot from work that came without a request.
/// The coordinator's timed passes go on beside the workers' own and matter here: on returns
/// alone, two lists taking turns can stay in step with the probe cadence (as they could with the
/// old C's passes, which each return put off by another millisecond).
#[test]
fn a_worker_s_own_pass_starves_nobody() {
    let mut g = Guest {
        w: [Wkl::default(); MAX_WID],
        audio: None,
        curcont: [0; MAX_WID],
    };
    for w in [1, 2, 7] {
        g.w[w] = Wkl {
            runnable: true,
            prio: [true; MAX_SLOTS],
            maxcont: 1,
            ready: if w == 7 { 0 } else { 10_000 },
            ..Wkl::default()
        };
    }
    let fake = Fake(Mutex::new(g));
    let mut st = State::new();
    st.nspus = 1;
    let mut ran = [0u32; MAX_WID];
    assert_ne!(offer(0, &mut st, false, None, &fake), 0);
    for k in 0..320 {
        if k % 5 == 0 {
            assert_eq!(offer(0, &mut st, false, None, &fake), 0); // timed, the slot busy
        }
        let w = st.slot_wid[0] as usize;
        ran[w] += 1;
        returned(0, &mut st, 0, u32::from(w != 7), &fake);
        assert_ne!(offer(0, &mut st, false, Some(0), &fake), 0);
    }
    // Backed off to every 16th pass, but looked at.
    assert!(ran[7] >= 8, "{ran:?}");
    assert!(ran[1].abs_diff(ran[2]) <= ran[7] + 1, "{ran:?}");
}
