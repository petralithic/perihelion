//! `PS3_TIMELINE=<presents>`: cross-thread events on one clock.
//!
//! Profiles say which thread is busy; they can't say who waits on whom. From the given present
//! on, events (FIFO kicks, label writes, flips, presents, drains, guest usleep waits per call
//! site) are recorded until the buffer fills, then printed in time order as `[tl] +us ev a b`.
//! `P` (a present) both counts toward arming and is recorded.
//!
//! `PS3_TIMELINE_RING=<lr hex>[:<min us>[:<dumps>]]`, with `PS3_TIMELINE=1`, records all the time
//! into a ring instead, and when a main-thread wait at `<lr>` (event `Q`) took at least `min us`
//! (3000) prints it and the 30 ms before it, up to `<dumps>` times (4), 2 s apart.

use std::cell::Cell;
use std::collections::VecDeque;
use std::fmt::Write;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

const WINDOW: usize = 8192;
const RING: usize = 32768;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Event {
    us: u64,
    kind: u8,
    a: u32,
    b: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// Record from this present on.
    Window(u32),
    Ring {
        lr: u32,
        min_us: u32,
        dumps: u32,
    },
}

struct Recorder {
    mode: Mode,
    presents: u32,
    events: VecDeque<Event>,
    last_dump: Option<u64>,
}

fn parse_ring(v: &str) -> Mode {
    let mut parts = v.split(':');
    let lr = parts
        .next()
        .map(|p| p.trim_start_matches("0x"))
        .and_then(|p| u32::from_str_radix(p, 16).ok());
    let mut number = |or| parts.next().and_then(|p| p.parse().ok()).unwrap_or(or);
    Mode::Ring {
        lr: lr.unwrap_or(0),
        min_us: number(3000),
        dumps: number(4),
    }
}

impl Recorder {
    const fn new(mode: Mode) -> Self {
        Self {
            mode,
            presents: 0,
            events: VecDeque::new(),
            last_dump: None,
        }
    }

    /// Records `e`; the text to print when it completes a window or a dump.
    fn record(&mut self, e: Event) -> Option<String> {
        match &mut self.mode {
            Mode::Window(from) => {
                self.presents += u32::from(e.kind == b'P');
                if self.presents < *from || self.events.len() >= WINDOW {
                    return None;
                }
                self.events.push_back(e);
                (self.events.len() == WINDOW).then(|| {
                    let from = self.events.iter().map(|e| e.us).min().unwrap_or(0);
                    self.print(from, u64::MAX)
                })
            }
            Mode::Ring { lr, min_us, dumps } => {
                if self.events.len() == RING {
                    self.events.pop_front();
                }
                self.events.push_back(e);
                let due = e.kind == b'Q' && e.a == *lr && e.b >= *min_us && *dumps > 0;
                if !due || self.last_dump.is_some_and(|t| e.us < t + 2_000_000) {
                    return None;
                }
                *dumps -= 1;
                self.last_dump = Some(e.us);
                let events = self.print(e.us.saturating_sub(30_000), e.us + u64::from(e.b) + 2000);
                Some(format!(
                    "[tl-ring] wait lr {:08X} {} us; events from 30 ms before it (+us from there)\n{events}[tl-ring] end\n",
                    e.a, e.b
                ))
            }
        }
    }

    fn print(&self, from: u64, to: u64) -> String {
        let mut events: Vec<_> = self
            .events
            .iter()
            .filter(|e| (from..=to).contains(&e.us))
            .collect();
        events.sort_unstable();
        events.iter().fold(String::new(), |mut s, e| {
            let _ = writeln!(
                s,
                "[tl] +{:<8} {} {:08X} {:08X}",
                e.us - from,
                char::from(e.kind),
                e.a,
                e.b
            );
            s
        })
    }
}

fn recorder() -> Option<&'static Mutex<Recorder>> {
    static R: OnceLock<Option<Mutex<Recorder>>> = OnceLock::new();
    R.get_or_init(|| {
        let from: u32 = std::env::var("PS3_TIMELINE").ok()?.trim().parse().ok()?;
        let mode = match std::env::var("PS3_TIMELINE_RING") {
            Ok(v) if !v.is_empty() => parse_ring(&v),
            _ => Mode::Window(from),
        };
        (from != 0).then(|| Mutex::new(Recorder::new(mode)))
    })
    .as_ref()
}

/// Whether events are recorded at all.
#[must_use]
pub fn on() -> bool {
    recorder().is_some()
}

/// Records an event at `us` on the profiling clock.
pub fn at(us: u64, kind: u8, a: u32, b: u32) {
    let Some(r) = recorder() else { return };
    let out = r
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .record(Event { us, kind, a, b });
    if let Some(out) = out {
        eprint!("{out}");
    }
}

/// Microseconds on the profiling clock.
#[must_use]
pub fn now_us() -> u64 {
    #[cfg(not(test))]
    {
        unsafe extern "C" {
            fn ps3_qpc_us() -> u64;
        }
        // SAFETY: a plain read of the clock (`cellGcmSys.c`).
        unsafe { ps3_qpc_us() }
    }
    #[cfg(test)]
    crate::clock::guest_us()
}

/// Records an event now.
pub fn event(kind: u8, a: u32, b: u32) {
    if on() {
        at(now_us(), kind, a, b);
    }
}

/// A small number for the calling thread: 1, 2, ... in order of first use.
#[must_use]
pub fn thread_index() -> u32 {
    static NEXT: AtomicU32 = AtomicU32::new(1);
    thread_local!(static INDEX: Cell<u32> = const { Cell::new(0) });
    INDEX.with(|i| {
        if i.get() == 0 {
            i.set(NEXT.fetch_add(1, Ordering::Relaxed));
        }
        i.get()
    })
}

pub mod ffi {
    //! The names the C runtime, the engine and the game glue record events under.
    use std::ffi::c_char;

    /// `void ps3_tl(char ev, uint32_t a, uint32_t b)`.
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_tl(ev: c_char, a: u32, b: u32) {
        super::event(ev.to_ne_bytes()[0], a, b);
    }

    /// `void ps3_tl_at(unsigned long long us, char ev, uint32_t a, uint32_t b)`.
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_tl_at(us: u64, ev: c_char, a: u32, b: u32) {
        super::at(us, ev.to_ne_bytes()[0], a, b);
    }

    /// `unsigned ps3_tl_tix(void)`.
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_tl_tix() -> u32 {
        super::thread_index()
    }
}

#[cfg(test)]
mod tests {
    use super::{Event, Mode, RING, Recorder, WINDOW, parse_ring};

    const fn ev(us: u64, kind: u8, a: u32, b: u32) -> Event {
        Event { us, kind, a, b }
    }

    #[test]
    fn a_window_starts_at_its_present_and_prints_once_in_time_order() {
        let mut r = Recorder::new(Mode::Window(2));
        assert_eq!(r.record(ev(1, b'P', 0, 0)), None);
        assert_eq!(r.record(ev(2, b'K', 0, 0)), None);
        assert!(r.events.is_empty(), "not armed yet");
        assert_eq!(r.record(ev(10, b'P', 0, 0)), None);
        for i in 1..WINDOW as u64 - 1 {
            assert_eq!(r.record(ev(10 + i, b'K', 1, 2)), None);
        }
        // Recorded last, happened first.
        let out = r.record(ev(5, b'f', 0xAB, 3)).unwrap();
        assert!(out.starts_with("[tl] +0        f 000000AB 00000003\n[tl] +5        P "));
        assert_eq!(out.lines().count(), WINDOW);
        assert_eq!(r.record(ev(99_999, b'P', 0, 0)), None, "one window");
    }

    #[test]
    fn a_ring_prints_around_long_waits_only() {
        let mode = parse_ring("0x69640C:500:2");
        assert_eq!(
            mode,
            Mode::Ring {
                lr: 0x69_640C,
                min_us: 500,
                dumps: 2
            }
        );
        let mut r = Recorder::new(mode);
        for i in 0..RING as u64 + 10 {
            r.record(ev(i, b'K', 0, 0));
        }
        assert_eq!(r.events.len(), RING);
        assert_eq!(r.record(ev(100_000, b'Q', 0x69_640C, 499)), None);
        assert_eq!(r.record(ev(100_000, b'Q', 1, 900)), None);
        let out = r.record(ev(100_001, b'Q', 0x69_640C, 900)).unwrap();
        assert!(out.starts_with("[tl-ring] wait lr 0069640C 900 us;"));
        assert_eq!(out.lines().count(), 5, "{out}");
        assert_eq!(
            r.record(ev(200_000, b'Q', 0x69_640C, 900)),
            None,
            "too soon"
        );
        assert!(r.record(ev(3_000_000, b'Q', 0x69_640C, 900)).is_some());
        assert_eq!(
            r.record(ev(9_000_000, b'Q', 0x69_640C, 900)),
            None,
            "two dumps"
        );
    }

    #[test]
    fn ring_defaults() {
        assert_eq!(
            parse_ring("1234"),
            Mode::Ring {
                lr: 0x1234,
                min_us: 3000,
                dumps: 4
            }
        );
    }
}
