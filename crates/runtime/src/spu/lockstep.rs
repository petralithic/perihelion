//! The SPU lockstep gate (ported from ps3recomp's `spu_lockstep.c`, after canersaka's fork):
//! one run token passed round robin among the registered lifted-SPU host threads, so only one
//! SPU runs lifted code at a time, in registration order, a quantum at a time.
//!
//! Off unless `SPU_LOCKSTEP` is set (`SPU_LOCKSTEP_QUANTUM` sets the quantum, default 65,536 tick
//! sites). Off, every entry point is one load of [`g_yz_lockstep_on`] and a return, and C's
//! `SPU_DRAIN` tests that flag itself before calling [`yz_lockstep_tick`].
//!
//! The tick site is the trampoline re-entry (`spu_drain.c`); a blocking channel wait brackets its
//! OS wait with [`yz_lockstep_block_begin`] and [`yz_lockstep_block_end`], so a waiter gives the
//! token up and a peer that must post the awaited data is never blocked behind it. Each context
//! stays on one host thread for its life: the gate blocks the threads that don't hold the token.
//!
//! One [`Gate`] holds the ring and the holder under a mutex, with a condition variable for the
//! hand-offs. Members keep their ring slot until they leave, and a slot is reused only by a
//! later registration, so the rotation order is registration order, as in C.

use std::ffi::c_int;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::mfc::ctx::SpuCtx;

/// `g_yz_lockstep_on`: -1 not read yet, 0 off, 1 on. C's `SPU_DRAIN` reads it as a
/// `volatile int` before calling [`yz_lockstep_tick`].
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static g_yz_lockstep_on: AtomicI32 = AtomicI32::new(-1);

/// At most this many members; a context past it runs ungated (fail-open).
const MAX_SPUS: usize = 32;
const DEFAULT_QUANTUM: u64 = 65_536;
/// A holder that keeps the token longer than this while others wait is reported, at most
/// [`STARVE_PRINTS`] times.
const STARVE: Duration = Duration::from_secs(5);
const STARVE_PRINTS: u32 = 10;

#[derive(Clone, Copy)]
struct Slot {
    /// The member's context address, its identity here.
    ctx: usize,
    /// False once the member left; the slot keeps its place in the rotation.
    active: bool,
    /// False while the member is in a channel wait: it can't take the token.
    runnable: bool,
}

struct Ring {
    slots: Vec<Slot>,
    /// The token's holder (a context address), 0 for none.
    holder: usize,
    holder_since: u64,
    passes: u64,
    starve_prints: u32,
    full_warnings: u32,
}

impl Ring {
    fn find(&self, ctx: usize) -> Option<usize> {
        self.slots.iter().position(|s| s.active && s.ctx == ctx)
    }

    /// The first runnable member after slot `after` in rotation order, `after` itself excluded.
    fn next_runnable_after(&self, after: usize) -> usize {
        let n = self.slots.len();
        (1..n)
            .map(|step| self.slots[(after + step) % n])
            .find(|s| s.active && s.runnable)
            .map_or(0, |s| s.ctx)
    }

    fn any_other_active(&self, idx: usize) -> bool {
        self.slots
            .iter()
            .enumerate()
            .any(|(i, s)| i != idx && s.active)
    }
}

/// The ring, the hand-off signal and the quantum.
pub struct Gate {
    ring: Mutex<Ring>,
    turn: Condvar,
    quantum: AtomicU64,
}

static GATE: Gate = Gate {
    ring: Mutex::new(Ring {
        slots: Vec::new(),
        holder: 0,
        holder_since: 0,
        passes: 0,
        starve_prints: 0,
        full_warnings: 0,
    }),
    turn: Condvar::new(),
    quantum: AtomicU64::new(DEFAULT_QUANTUM),
};

/// Nanoseconds on a monotonic clock; only differences are used.
fn now_ns() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// Reads `SPU_LOCKSTEP` and `SPU_LOCKSTEP_QUANTUM` once and publishes the switch.
fn arm() -> bool {
    static ARMED: OnceLock<bool> = OnceLock::new();
    *ARMED.get_or_init(|| {
        let on = std::env::var_os("SPU_LOCKSTEP")
            .is_some_and(|v| !v.is_empty() && !v.as_encoded_bytes().starts_with(b"0"));
        if on {
            let q = std::env::var("SPU_LOCKSTEP_QUANTUM")
                .ok()
                .filter(|s| !s.is_empty())
                .map_or(DEFAULT_QUANTUM, |s| parse_u64(&s))
                .max(1);
            GATE.quantum.store(q, Ordering::Relaxed);
            eprintln!("[lockstep] ARMED quantum={q} (SPU_LOCKSTEP=1; unset to disable)");
        }
        g_yz_lockstep_on.store(i32::from(on), Ordering::Release);
        on
    })
}

/// `strtoull(s, NULL, 10)`: the leading decimal digits, 0 for none, saturating.
fn parse_u64(s: &str) -> u64 {
    s.trim_start()
        .bytes()
        .take_while(u8::is_ascii_digit)
        .fold(0u64, |n, d| {
            n.saturating_mul(10).saturating_add(u64::from(d - b'0'))
        })
}

/// Whether the gate is on, arming it on first use; as C's `ls_hot`, a flag another part set
/// to 1 counts as on.
fn hot() -> bool {
    match g_yz_lockstep_on.load(Ordering::Acquire) {
        0 => false,
        v if v < 0 => arm(),
        _ => true,
    }
}

impl Gate {
    fn lock(&self) -> MutexGuard<'_, Ring> {
        self.ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Blocks until `ctx` holds the token.
    fn wait_turn<'a>(&self, ring: MutexGuard<'a, Ring>, ctx: usize) -> MutexGuard<'a, Ring> {
        self.turn
            .wait_while(ring, |r| r.holder != ctx)
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Takes the token for `c` and moves its decrementer anchor past the time it waited.
    fn acquire(ring: &mut Ring, c: &mut Member) {
        let now = now_ns();
        let waited = now.wrapping_sub(c.release_tb());
        c.add_dec_start(waited);
        ring.holder = c.addr;
        ring.holder_since = now;
    }

    /// Gives the token up (if `c` holds it) to the next runnable member; true when one took
    /// it. `keep_runnable` false leaves `c` out of the rotation until its wait ends.
    fn release(&self, ring: &mut Ring, c: &mut Member, keep_runnable: bool) -> bool {
        let idx = ring.find(c.addr);
        let now = now_ns();
        if ring.holder == c.addr
            && let Some(i) = idx
            && ring.any_other_active(i)
            && now.wrapping_sub(ring.holder_since) > STARVE.as_nanos() as u64
            && ring.starve_prints < STARVE_PRINTS
        {
            ring.starve_prints += 1;
            eprintln!(
                "[lockstep] STARVATION token held >5s by spu={:X} pc=0x{:05X} (pass #{})",
                c.spu_id(),
                c.pc(),
                ring.passes
            );
        }
        if let Some(i) = idx {
            ring.slots[i].runnable = keep_runnable;
        }
        c.set_release_tb(now);
        if ring.holder != c.addr {
            return false;
        }
        let next = idx.map_or(0, |i| ring.next_runnable_after(i));
        ring.holder = next;
        if next == 0 {
            return false;
        }
        ring.passes += 1;
        self.turn.notify_all();
        true
    }

    fn register(&self, c: &mut Member) {
        let mut ring = self.lock();
        c.reset_counters(now_ns());
        let idx = match ring.slots.iter().position(|s| !s.active) {
            Some(i) => i,
            None if ring.slots.len() >= MAX_SPUS => {
                if ring.full_warnings < 4 {
                    ring.full_warnings += 1;
                    eprintln!(
                        "[lockstep] WARNING ring full -- spu={:X} runs UNGATED",
                        c.spu_id()
                    );
                }
                return;
            }
            None => {
                ring.slots.push(Slot {
                    ctx: 0,
                    active: false,
                    runnable: false,
                });
                ring.slots.len() - 1
            }
        };
        ring.slots[idx] = Slot {
            ctx: c.addr,
            active: true,
            runnable: true,
        };
        if ring.holder != 0 && ring.holder != c.addr {
            ring = self.wait_turn(ring, c.addr);
        }
        Self::acquire(&mut ring, c);
    }

    fn unregister(&self, ctx: usize) {
        let mut ring = self.lock();
        let Some(idx) = ring.find(ctx) else { return };
        if ring.holder == ctx {
            let next = ring.next_runnable_after(idx);
            ring.slots[idx].active = false;
            ring.holder = next;
            if next != 0 {
                ring.holder_since = now_ns();
                self.turn.notify_all();
            }
        } else {
            ring.slots[idx].active = false;
        }
    }

    fn tick(&self, c: &mut Member) {
        if !c.count_tick(self.quantum.load(Ordering::Relaxed)) {
            return;
        }
        let mut ring = self.lock();
        if self.release(&mut ring, c, true) {
            ring = self.wait_turn(ring, c.addr);
        }
        Self::acquire(&mut ring, c);
    }

    fn block_begin(&self, c: &mut Member) {
        let mut ring = self.lock();
        self.release(&mut ring, c, false);
    }

    fn block_end(&self, c: &mut Member) {
        let mut ring = self.lock();
        if let Some(i) = ring.find(c.addr) {
            ring.slots[i].runnable = true;
        }
        if ring.holder != 0 && ring.holder != c.addr {
            ring = self.wait_turn(ring, c.addr);
        }
        Self::acquire(&mut ring, c);
    }
}

/// A member's context, reached field by field from its own host thread.
struct Member {
    ctx: *mut SpuCtx,
    addr: usize,
}

impl Member {
    /// # Safety
    ///
    /// `ctx` is a live `spu_context` whose lockstep fields only the calling thread touches.
    unsafe fn new(ctx: *mut SpuCtx) -> Option<Self> {
        (!ctx.is_null()).then_some(Self {
            ctx,
            addr: ctx as usize,
        })
    }

    fn reset_counters(&mut self, now: u64) {
        // SAFETY: `new`'s contract.
        unsafe {
            (*self.ctx).lockstep_quantum_ctr = 0;
            (*self.ctx).lockstep_release_tb = now;
        }
    }

    /// Counts one tick site; true (and the counter reset) when the quantum is spent.
    fn count_tick(&mut self, quantum: u64) -> bool {
        // SAFETY: `new`'s contract.
        let n = unsafe { &mut (*self.ctx).lockstep_quantum_ctr };
        *n = n.wrapping_add(1);
        if *n < quantum {
            return false;
        }
        *n = 0;
        true
    }

    fn release_tb(&self) -> u64 {
        // SAFETY: `new`'s contract.
        unsafe { (*self.ctx).lockstep_release_tb }
    }

    fn set_release_tb(&mut self, t: u64) {
        // SAFETY: `new`'s contract.
        unsafe { (*self.ctx).lockstep_release_tb = t }
    }

    fn add_dec_start(&mut self, d: u64) {
        // SAFETY: `new`'s contract.
        unsafe { (*self.ctx).dec_start_tb = (*self.ctx).dec_start_tb.wrapping_add(d) }
    }

    fn spu_id(&self) -> u32 {
        // SAFETY: `new`'s contract.
        unsafe { (*self.ctx).spu_id }
    }

    fn pc(&self) -> u32 {
        // SAFETY: `new`'s contract.
        unsafe { (*self.ctx).pc & 0x3_FFFF }
    }
}

/// `yz_lockstep_enabled`: arms the gate from the environment once (thread-safe) and says
/// whether it is on.
#[unsafe(no_mangle)]
pub extern "C" fn yz_lockstep_enabled() -> c_int {
    c_int::from(arm())
}

/// `yz_lockstep_register`: joins the rotation and blocks until this context holds the token.
///
/// # Safety
///
/// `ctx` is null or a live `spu_context` run by the calling thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yz_lockstep_register(ctx: *mut SpuCtx) {
    if !arm() {
        return;
    }
    // SAFETY: the caller's contract.
    if let Some(mut c) = unsafe { Member::new(ctx) } {
        GATE.register(&mut c);
    }
}

/// `yz_lockstep_unregister`: leaves the rotation, handing the token on if this context held it.
#[unsafe(no_mangle)]
pub extern "C" fn yz_lockstep_unregister(ctx: *mut SpuCtx) {
    if g_yz_lockstep_on.load(Ordering::Acquire) != 1 || ctx.is_null() {
        return;
    }
    GATE.unregister(ctx as usize);
}

/// `yz_lockstep_tick`: counts one tick site; at the end of a quantum hands the token to the next
/// runnable member and blocks until it comes back.
///
/// # Safety
///
/// As [`yz_lockstep_register`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yz_lockstep_tick(ctx: *mut SpuCtx) {
    if !hot() {
        return;
    }
    // SAFETY: the caller's contract.
    if let Some(mut c) = unsafe { Member::new(ctx) } {
        GATE.tick(&mut c);
    }
}

/// `yz_lockstep_block_begin`: gives the token up before a blocking channel wait.
///
/// # Safety
///
/// As [`yz_lockstep_register`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yz_lockstep_block_begin(ctx: *mut SpuCtx) {
    if !hot() {
        return;
    }
    // SAFETY: the caller's contract.
    if let Some(mut c) = unsafe { Member::new(ctx) } {
        GATE.block_begin(&mut c);
    }
}

/// `yz_lockstep_block_end`: rejoins the rotation after the wait and takes the token back.
///
/// # Safety
///
/// As [`yz_lockstep_register`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn yz_lockstep_block_end(ctx: *mut SpuCtx) {
    if !hot() {
        return;
    }
    // SAFETY: the caller's contract.
    if let Some(mut c) = unsafe { Member::new(ctx) } {
        GATE.block_end(&mut c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spu::mfc::ctx::test_ctx::Owned;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    fn gate(quantum: u64) -> Gate {
        Gate {
            ring: Mutex::new(Ring {
                slots: Vec::new(),
                holder: 0,
                holder_since: 0,
                passes: 0,
                starve_prints: 0,
                full_warnings: 0,
            }),
            turn: Condvar::new(),
            quantum: AtomicU64::new(quantum),
        }
    }

    fn member(o: &mut Owned) -> Member {
        // SAFETY: owned by the test thread.
        unsafe { Member::new(o.ctx()) }.unwrap()
    }

    #[test]
    fn first_member_holds_and_counts_quantum() {
        let g = gate(3);
        let mut a = Owned::new(1);
        let mut m = member(&mut a);
        g.register(&mut m);
        assert_eq!(g.lock().holder, m.addr);
        // Alone in the ring: each spent quantum keeps the token.
        for i in 1..=7u64 {
            g.tick(&mut m);
            assert_eq!(a.ctx().lockstep_quantum_ctr, i % 3);
            assert_eq!(g.lock().holder, m.addr);
        }
        g.unregister(m.addr);
        assert_eq!(g.lock().holder, 0);
    }

    #[test]
    fn ring_reuses_left_slots_and_skips_blocked() {
        let g = gate(1);
        let addrs = [0x1000usize, 0x2000, 0x3000];
        let mut ring = g.lock();
        for a in addrs {
            ring.slots.push(Slot {
                ctx: a,
                active: true,
                runnable: true,
            });
        }
        assert_eq!(ring.next_runnable_after(0), 0x2000);
        ring.slots[1].runnable = false;
        assert_eq!(ring.next_runnable_after(0), 0x3000);
        assert_eq!(ring.next_runnable_after(2), 0x1000);
        ring.slots[0].active = false;
        assert_eq!(ring.next_runnable_after(2), 0);
        assert_eq!(ring.find(0x1000), None);
    }

    /// Two threads, quantum 1: every tick hands the token over, so the threads strictly
    /// alternate, and a member in a channel wait is skipped until it comes back.
    #[test]
    fn two_threads_alternate() {
        let g = Arc::new(gate(1));
        let log = Arc::new(Mutex::new(Vec::new()));
        let started = Arc::new(AtomicUsize::new(0));
        let mut a = Owned::new(1);
        let mut ma = member(&mut a);
        g.register(&mut ma);
        let h = {
            let (g, log, started) = (g.clone(), log.clone(), started.clone());
            std::thread::spawn(move || {
                let mut b = Owned::new(2);
                let mut mb = member(&mut b);
                started.store(1, Ordering::SeqCst);
                g.register(&mut mb);
                for _ in 0..5 {
                    log.lock().unwrap().push('b');
                    g.tick(&mut mb);
                }
                g.unregister(mb.addr);
            })
        };
        while started.load(Ordering::SeqCst) == 0 || g.lock().slots.len() < 2 {
            std::thread::yield_now();
        }
        for _ in 0..5 {
            log.lock().unwrap().push('a');
            g.tick(&mut ma);
        }
        g.block_begin(&mut ma);
        h.join().unwrap();
        g.block_end(&mut ma);
        assert_eq!(g.lock().holder, ma.addr);
        let s: String = log.lock().unwrap().iter().collect();
        assert_eq!(s, "ababababab");
        g.unregister(ma.addr);
    }

    #[test]
    fn quantum_parse_is_strtoull() {
        assert_eq!(parse_u64("123"), 123);
        assert_eq!(parse_u64("  42x"), 42);
        assert_eq!(parse_u64("x"), 0);
        assert_eq!(parse_u64("99999999999999999999999"), u64::MAX);
    }
}
