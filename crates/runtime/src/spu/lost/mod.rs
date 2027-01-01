//! Waiting for a reservation to be lost: the SPU's "sleep until someone writes this line".
//!
//! The SPU reads a line with GETLLAR, enables `SPU_EVENT_LR` and reads its event status. On a
//! console the read blocks until another processor writes the line. Here three things end the
//! wait, whichever comes first:
//!
//! - A writer that goes through the runtime (another SPU, a coherent PPU store) finds the
//!   reservation, raises the event and calls [`wait::wake`] (`coherency`).
//! - The SPU's own look at the line, [`poll`], finds other bytes than GETLLAR read. A title's
//!   plain stores never tell the runtime, so this is what sees them.
//! - The bound (`SPU_LR_WAIT_US`, 200 us). The read then returns without the event, which the
//!   guest's loop handles: it reads the line again.
//!
//! The wait spins on the line first, since most hand-offs end within microseconds, then sleeps.
//! While it sleeps, a PPU thread that is itself waiting looks at the lines for it ([`kick`], from
//! the PPU's clock read), so work posted with plain stores isn't found a sleep too late.

mod slots;
mod sync {
    pub use std::hint::spin_loop as pause;
    pub use std::sync::atomic::{AtomicUsize, Ordering};
}

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{Duration, Instant};

use super::coherency::EVENT_LR;
use super::lockline;
use super::lockstep::{yz_lockstep_block_begin, yz_lockstep_block_end};
use super::mfc::SpuCtx;
use super::wait;
use crate::clock::{g_spu_lr_kick, g_spu_lr_parked};
use crate::spu::ls::LS_SIZE;
use crate::timeline;

/// How long one sleep lasts at most.
const NAP: Duration = Duration::from_millis(1);

static PARKED: slots::Slots<16> = slots::Slots([const { sync::AtomicUsize::new(0) }; 16]);

/// How long a waiting lane spins before it sleeps, in microseconds: Settings > Graphics > CPU
/// usage (30 efficient, 200 maximum).
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals, reason = "the C name")]
pub static g_aph_spu_spin_us: AtomicI32 = AtomicI32::new(30);

struct Config {
    /// `SPU_LR_WAIT_US`: the bound; zero switches the wait off.
    limit: Duration,
    /// `SPU_LR_SPIN_US`: overrides the setting.
    spin: Option<Duration>,
    /// `SPU_LR_KICK=0` switches [`kick`] off.
    kick: bool,
    /// `SPU_LR_WAITLOG`.
    log: bool,
}

impl Config {
    fn get() -> &'static Self {
        static C: OnceLock<Config> = OnceLock::new();
        C.get_or_init(|| {
            let us = |name| {
                std::env::var(name)
                    .ok()
                    .and_then(|v| v.trim().parse::<i64>().ok())
            };
            let kick = std::env::var("SPU_LR_KICK").map_or(true, |v| !v.starts_with('0'));
            if kick {
                // Before any lane counts itself parked.
                g_spu_lr_kick.store(kick_c as *mut (), Ordering::Release);
            }
            Self {
                limit: Duration::from_micros(us("SPU_LR_WAIT_US").unwrap_or(200).max(0) as u64),
                spin: us("SPU_LR_SPIN_US")
                    .and_then(|v| u64::try_from(v).ok())
                    .map(Duration::from_micros),
                kick,
                log: std::env::var_os("SPU_LR_WAITLOG").is_some(),
            }
        })
    }
}

/// Whether the wait is over: an enabled event is pending, or the reservation is gone.
unsafe fn over(ctx: *const SpuCtx) -> bool {
    // SAFETY: the caller's own live context.
    unsafe {
        (*ctx).event_status.load(Ordering::Acquire) & (*ctx).event_mask != 0
            || (*ctx).resv_valid.load(Ordering::Acquire) == 0
    }
}

/// Raises `SPU_EVENT_LR` and ends the reservation if the reserved line changed, when the SPU has
/// asked for that event. This is the only thing that notices a store the runtime isn't told of.
/// A store that puts the old bytes back between two looks goes unseen.
///
/// # Safety
///
/// `ctx` is the calling thread's live context.
pub unsafe fn poll(ctx: *mut SpuCtx) {
    // SAFETY: the caller's.
    unsafe {
        if (*ctx).event_mask & EVENT_LR == 0 || (*ctx).resv_valid.load(Ordering::Acquire) == 0 {
            return;
        }
        if lockline::changed(ctx) {
            // The kick reads it from a PPU thread.
            (*ctx).resv_valid.store(0, Ordering::Release);
            (*ctx).event_status.fetch_or(EVENT_LR, Ordering::SeqCst);
        }
    }
}

/// How a wait ended, for `SPU_LR_WAITLOG`.
#[derive(Clone, Copy)]
enum End {
    /// While spinning.
    Spin,
    /// A writer woke the lane.
    Notified,
    /// The lane woke by itself or by a kick and found the line changed.
    Polled,
    Bound,
}

/// Blocks a read of the event status until an enabled event is pending or the bound passes.
/// Returns at once unless the SPU holds a reservation and has asked to hear of its loss.
///
/// # Safety
///
/// `ctx` is the calling thread's live context, and stays where it is.
pub unsafe fn wait(ctx: *mut SpuCtx) {
    let c = Config::get();
    // SAFETY (every block here): the caller's own context; other threads touch only its atomics.
    if c.limit.is_zero() || unsafe { (*ctx).event_mask } & EVENT_LR == 0 || unsafe { over(ctx) } {
        return;
    }
    let spin = c.spin.unwrap_or_else(|| {
        Duration::from_micros(g_aph_spu_spin_us.load(Ordering::Relaxed).max(0) as u64)
    });
    let start = Instant::now();
    let mut slept = false;
    let end = loop {
        if unsafe { over(ctx) } {
            break if slept { End::Notified } else { End::Spin };
        }
        unsafe { poll(ctx) };
        if unsafe { over(ctx) } {
            break if slept { End::Polled } else { End::Spin };
        }
        let waited = start.elapsed();
        if waited >= c.limit {
            break End::Bound;
        }
        if waited < spin {
            std::hint::spin_loop();
            continue;
        }
        // SAFETY: as above.
        unsafe {
            yz_lockstep_block_begin(ctx);
            // A store from before the lane took its slot was seen by no kick.
            nap(ctx, c.kick, NAP, || {
                poll(ctx);
                over(ctx)
            });
            yz_lockstep_block_end(ctx);
        }
        slept = true;
    };
    // SAFETY: as above.
    unsafe { ended(ctx, start.elapsed(), end, c.log) };
}

/// Sleeps until the line the SPU has reserved is written, at most `limit`. The reservation and the
/// events are left as they are.
///
/// # Safety
///
/// `ctx` is the calling thread's live context, and stays where it is.
pub unsafe fn sleep_reserved(ctx: *mut SpuCtx, limit: Duration) {
    // SAFETY: the caller's.
    unsafe {
        nap(ctx, Config::get().kick, limit, || {
            (*ctx).resv_valid.load(Ordering::Acquire) == 0 || lockline::changed(ctx)
        });
    }
}

/// One sleep, with the lane's line up for [`kick`] to look at.
unsafe fn nap(ctx: *mut SpuCtx, kick: bool, limit: Duration, ready: impl FnOnce() -> bool) {
    let slot = if kick { PARKED.enter(ctx.addr()) } else { None };
    if slot.is_some() {
        g_spu_lr_parked.fetch_add(1, Ordering::SeqCst);
    }
    wait::sleep(ctx.addr(), limit, ready);
    if let Some(slot) = slot {
        PARKED.leave(ctx.addr(), slot);
        g_spu_lr_parked.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Wakes every sleeping lane whose line has changed. Called by a PPU thread reading its clock
/// while it spins on the lanes' work, so it never waits: a lane that holds its lock is about to
/// look for itself.
pub fn kick() {
    PARKED.visit(|ctx| {
        // SAFETY: a parked context stays alive while it is visited, and its thread is asleep or
        // on its way there, so the snapshot is still.
        unsafe {
            let ctx = std::ptr::with_exposed_provenance_mut::<SpuCtx>(ctx);
            if (*ctx).resv_valid.load(Ordering::Acquire) != 0 && lockline::changed(ctx) {
                wait::try_wake(ctx.addr());
            }
        }
    });
}

extern "C" fn kick_c() {
    kick();
}

thread_local! {
    static WAITED_US: Cell<u64> = const { Cell::new(0) };
}

/// `unsigned long long spu_lr_waited_us(void)`: what this thread has spent in [`wait`] so far.
#[unsafe(no_mangle)]
pub extern "C" fn spu_lr_waited_us() -> u64 {
    WAITED_US.get()
}

/// Accounts for a wait: the job statistics, the stall timeline and the wait log.
unsafe fn ended(ctx: *const SpuCtx, d: Duration, end: End, log: bool) {
    let us = d.as_micros() as u64;
    WAITED_US.set(WAITED_US.get() + us);
    // SAFETY: the caller's own context.
    let (line, pc, image) = unsafe {
        (
            (*ctx).resv_ea.load(Ordering::Relaxed) & !127,
            (*ctx).pc & (LS_SIZE as u32 - 1),
            (*ctx).image_id,
        )
    };
    if us >= 20 && timeline::on() {
        let from = timeline::now_us().saturating_sub(us);
        timeline::at(
            from,
            b'w',
            line | (timeline::thread_index() & 127),
            us as u32,
        );
        timeline::at(from, b'x', pc, us as u32);
    }
    if log {
        log_wait((line, pc, image), us, end);
    }
}

/// `SPU_LR_WAITLOG=1`: every 5 s, the ten places that waited longest and how their waits ended.
#[cold]
fn log_wait(at: (u32, u32, i32), us: u64, end: End) {
    use std::collections::HashMap;
    use std::sync::Mutex;
    type Log = (Instant, HashMap<(u32, u32, i32), (u64, [u32; 4])>);
    static LOG: Mutex<Option<Log>> = Mutex::new(None);
    let mut log = LOG
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (since, places) = log.get_or_insert_with(|| (Instant::now(), HashMap::new()));
    let e = places.entry(at).or_default();
    e.0 += us;
    e.1[end as usize] += 1;
    if since.elapsed() < Duration::from_secs(5) {
        return;
    }
    let mut all: Vec<_> = places.drain().collect();
    *since = Instant::now();
    drop(log);
    all.sort_unstable_by_key(|(_, (us, _))| std::cmp::Reverse(*us));
    eprintln!("[lr-waitlog] 5 s:");
    for ((line, pc, image), (us, [spin, notified, polled, bound])) in all.into_iter().take(10) {
        eprintln!(
            "   line {line:08X} img {image} pc 0x{pc:05X}: {} ms; ended spinning {spin}, notified \
             {notified}, polled {polled}, at the bound {bound}",
            us / 1000
        );
    }
}

#[cfg(test)]
mod tests;
