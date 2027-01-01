//! lv2's event timers: a timer that sends an event to a queue at a time, or at every period.
//!
//! One host thread serves them all. Expirations are times on the guest's clock, counted from the
//! first one, so a timer that is served late does not run slow.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use super::cell::{EAGAIN, EBUSY, EINVAL, EISCONN, ENOTCONN, ESRCH, OK, Table, ret};
use super::event_queue::{self, Event, Refused};
use crate::clock::{guest_us, stopped};
use crate::hle::guest;
use crate::ppu::context::PpuContext;

/// Timers alive at once.
const MAX: usize = 64;
/// The shortest period lv2 takes, in microseconds.
const SHORTEST: u64 = 100;
/// How long to wait at a time while the guest's clock stands still.
const LOOK: Duration = Duration::from_millis(5);
/// What `getpid` answers; the source of a timer that was given none has it in its high word.
const PROCESS: u64 = 1001;

/// The queue a timer sends to and what it says there.
#[derive(Clone, Copy, Debug)]
struct Connection {
    queue: u32,
    generation: u32,
    source: u64,
    data: [u64; 2],
}

#[derive(Clone, Copy, Debug, Default)]
struct Timer {
    connection: Option<Connection>,
    /// When it expires next, while it runs.
    next: Option<u64>,
    /// 0 for a timer that expires once.
    period: u64,
}

impl Timer {
    /// Starts at `now`, to expire first at `base` or, for 0, a period from now. Of a base that has
    /// passed, only the periods still to come count.
    const fn start(&mut self, now: u64, base: u64, period: u64) {
        self.period = period;
        self.next = Some(match (base, period) {
            (0, _) => now.saturating_add(period),
            (base, 0) => base,
            (base, _) if base > now => base,
            (base, _) => following(base, period, now),
        });
    }

    /// What to send at `now`, if it has expired, and sets it for its next time. Periods that went
    /// by unserved are left out: a title that was held up is not sent all of them at once.
    fn expire(&mut self, now: u64) -> Option<(Connection, Event)> {
        let at = self.next.filter(|&at| at <= now)?;
        self.next = (self.period != 0).then(|| following(at, self.period, now));
        self.connection.map(|c| {
            let data = [c.data[0], c.data[1], at];
            let source = c.source;
            (c, Event { source, data })
        })
    }
}

/// The first of `at`, `at + period`, ... after `now`, for an `at` that is not.
const fn following(at: u64, period: u64, now: u64) -> u64 {
    at.saturating_add(((now - at) / period + 1).saturating_mul(period))
}

struct Timers {
    all: [Option<Timer>; MAX],
    served: bool,
}

static TIMERS: Mutex<Timers> = Mutex::new(Timers {
    all: [None; MAX],
    served: false,
});
static CHANGED: Condvar = Condvar::new();

fn timers() -> MutexGuard<'static, Timers> {
    TIMERS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Runs `f` on timer `id`; `ESRCH` when there is none.
fn with(id: u32, f: impl FnOnce(&mut Timer) -> i32) -> i32 {
    (id as usize)
        .checked_sub(1)
        .and_then(|i| timers().all.get_mut(i)?.as_mut().map(f))
        .unwrap_or(ESRCH)
}

/// The thread that serves the timers.
fn serve() {
    crate::thread::thread_started(c"lv2 timers");
    let mut t = timers();
    loop {
        let now = guest_us();
        for slot in &mut t.all {
            let Some((c, e)) = slot.as_mut().and_then(|t| t.expire(now)) else {
                continue;
            };
            // A full queue drops the event, and a timer whose queue is gone has nobody to tell.
            if event_queue::push_to(c.queue, c.generation, e) == Err(Refused::Gone)
                && let Some(t) = slot
            {
                (t.connection, t.next) = (None, None);
            }
        }
        let next = t.all.iter().flatten().filter_map(|t| t.next).min();
        t = match next {
            None => CHANGED.wait(t).unwrap_or_else(PoisonError::into_inner),
            Some(at) => {
                let mut wait = Duration::from_micros(at.saturating_sub(guest_us()));
                if stopped() {
                    wait = wait.max(LOOK);
                }
                CHANGED
                    .wait_timeout(t, wait)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0
            }
        };
    }
}

/// 70: r3 = id out.
fn create(c: &mut PpuContext) -> i32 {
    let mut t = timers();
    let Some(i) = t.all.iter().position(Option::is_none) else {
        return EAGAIN;
    };
    t.all[i] = Some(Timer::default());
    drop(t);
    if c.arg32(0) != 0 {
        guest::w32(c.arg32(0), i as u32 + 1);
    }
    OK
}

/// 71: r3 = id. A timer that is connected stays.
fn destroy(c: &mut PpuContext) -> i32 {
    let i = (c.arg32(0) as usize).wrapping_sub(1);
    let mut t = timers();
    match t.all.get(i) {
        Some(Some(Timer {
            connection: Some(_),
            ..
        })) => EISCONN,
        Some(Some(_)) => {
            t.all[i] = None;
            OK
        }
        _ => ESRCH,
    }
}

/// 72: r3 = id, r4 = out: next expiration @0, period @8, 1 while it runs @16.
fn information(c: &mut PpuContext) -> i32 {
    let mut found = Timer::default();
    let r = with(c.arg32(0), |t| {
        found = *t;
        OK
    });
    let out = c.arg32(1);
    if r == OK && out != 0 {
        guest::w64(out, found.next.unwrap_or(0));
        guest::w64(out + 8, found.period);
        guest::w32(out + 16, found.next.is_some().into());
        guest::w32(out + 20, 0);
    }
    r
}

/// 73: r3 = id, r4 = the first expiration, 0 for a period from now, r5 = period, 0 for once.
fn start(c: &mut PpuContext) -> i32 {
    let (base, period) = (c.arg64(1), c.arg64(2));
    if period != 0 && period < SHORTEST {
        return EINVAL;
    }
    let r = with(c.arg32(0), |t| {
        if t.next.is_some() {
            return EBUSY;
        }
        if t.connection.is_none() {
            return ENOTCONN;
        }
        t.start(guest_us(), base, period);
        OK
    });
    if r != OK {
        return r;
    }
    let served = std::mem::replace(&mut timers().served, true);
    if served {
        CHANGED.notify_one();
    } else if let Err(e) = std::thread::Builder::new()
        .name("lv2 timers".into())
        .spawn(serve)
    {
        eprintln!("[lv2] no host thread for the timers: {e}");
        timers().served = false;
        with(c.arg32(0), |t| {
            t.next = None;
            OK
        });
        return EAGAIN;
    }
    OK
}

/// 74: r3 = id.
fn stop(c: &mut PpuContext) -> i32 {
    with(c.arg32(0), |t| {
        t.next = None;
        OK
    })
}

/// 75: r3 = id, r4 = queue, r5 = the events' source, 0 for one of the timer's own, r6 and r7 =
/// their first two words. The third is the time of the expiration.
fn connect(c: &mut PpuContext) -> i32 {
    let (id, queue) = (c.arg32(0), c.arg32(1));
    let Some(generation) = event_queue::generation(queue) else {
        return ESRCH;
    };
    let source = match c.arg64(2) {
        0 => PROCESS << 32 | u64::from(id),
        s => s,
    };
    let data = [c.arg64(3), c.arg64(4)];
    with(id, |t| {
        if t.connection.is_some() {
            return EISCONN;
        }
        t.connection = Some(Connection {
            queue,
            generation,
            source,
            data,
        });
        OK
    })
}

/// 76: r3 = id. The timer stops too.
fn disconnect(c: &mut PpuContext) -> i32 {
    with(c.arg32(0), |t| {
        t.next = None;
        t.connection.take().map_or(ENOTCONN, |_| OK)
    })
}

macro_rules! calls {
    ($($num:literal $f:ident)*) => {
        /// Registers the calls.
        pub fn register(t: &mut Table) {
            $(t.set($num, {
                unsafe extern "C" fn call(ctx: *mut PpuContext) -> i64 {
                    // SAFETY: the dispatcher passes the calling thread's context.
                    ret($f(unsafe { &mut *ctx }))
                }
                call
            });)*
        }
    };
}

calls! {
    70 create
    71 destroy
    72 information
    73 start
    74 stop
    75 connect
    76 disconnect
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(f: fn(&mut PpuContext) -> i32, args: &[u64]) -> i32 {
        let mut c = PpuContext::zeroed();
        c.gpr[3..3 + args.len()].copy_from_slice(args);
        f(&mut c)
    }

    const TO: Connection = Connection {
        queue: 1,
        generation: 0,
        source: 5,
        data: [6, 7],
    };

    #[test]
    fn expirations_are_counted_from_the_first() {
        let mut t = Timer {
            connection: Some(TO),
            ..Timer::default()
        };
        t.start(1000, 0, 100);
        assert!(t.expire(1099).is_none());
        // Served late, but the next is still on the grid; what went by is sent once.
        let e = t.expire(1130).unwrap().1;
        assert_eq!((e.source, e.data), (5, [6, 7, 1100]));
        assert_eq!(t.next, Some(1200));
        assert_eq!(t.expire(1450).unwrap().1.data[2], 1200);
        assert_eq!(t.next, Some(1500));

        t.start(1000, 5000, 100);
        assert_eq!(t.next, Some(5000));
        t.start(1000, 450, 100);
        assert_eq!(t.next, Some(1050));
        t.start(1000, 2000, 0);
        assert!(t.expire(2000).is_some());
        assert_eq!(t.next, None, "once");
    }

    #[test]
    fn a_timer_sends_events_until_it_is_stopped() {
        guest::reset();
        let queue = event_queue::create(0, 8).unwrap();
        assert_eq!(call(create, &[0x100]), OK);
        let id = u64::from(guest::r32(0x100));
        assert_eq!(call(start, &[id, 0, 1000]), ENOTCONN);
        assert_eq!(call(connect, &[id, u64::from(queue), 0, 8, 9]), OK);
        assert_eq!(call(connect, &[id, u64::from(queue), 0, 8, 9]), EISCONN);
        assert_eq!(call(start, &[id, 0, 99]), EINVAL);
        assert_eq!(call(start, &[id, 0, 1000]), OK);
        assert_eq!(call(start, &[id, 0, 1000]), EBUSY);
        let a = event_queue::receive(queue, 5_000_000).unwrap();
        let b = event_queue::receive(queue, 5_000_000).unwrap();
        assert_eq!((a.source, a.data[0], a.data[1]), (PROCESS << 32 | id, 8, 9));
        let apart = b.data[2] - a.data[2];
        assert!(apart >= 1000 && apart.is_multiple_of(1000), "{apart}");
        assert_eq!(call(information, &[id, 0x200]), OK);
        assert_eq!((guest::r64(0x208), guest::r32(0x210)), (1000, 1));
        assert_eq!(call(destroy, &[id]), EISCONN);
        assert_eq!(call(disconnect, &[id]), OK);
        assert_eq!(call(disconnect, &[id]), ENOTCONN);
        assert_eq!(call(destroy, &[id]), OK);
        assert_eq!(call(stop, &[id]), ESRCH);
        assert_eq!(event_queue::destroy(queue, true), OK);
    }
}
