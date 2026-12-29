//! Rust's side of `PS3_FTRACE` (`include/ps3emu/ps3_ftrace.h`): records spans into the one
//! `g_ps3_ft` buffer the C hooks share, in the same record format.
//!
//! The C hooks parse `PS3_FTRACE` on their first use (every lv2 syscall checks it), and the
//! dump at exit is theirs; Rust only adds spans once the state says it is recording. Spans
//! before the first C hook are outside any useful window, as the header notes for a hook that
//! races its set-up.

/// `ps3_ft_rec`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Rec {
    t0: u64,
    t1: u64,
    a: u32,
    b: u32,
    who: u32,
    kind: u32,
}

/// Threads the timeline keeps names for (`PS3_FT_TIDS`), and the room for each.
const TIDS: usize = 256;
const NAME: usize = 28;

/// A usleep run the C hooks are merging.
#[repr(C)]
#[derive(Clone, Copy)]
struct Sleeps {
    t0: u64,
    t1: u64,
    lr: u32,
    n: u32,
}

/// `ps3_ft_state`.
#[repr(C)]
struct State {
    on: i32,
    dumped: i32,
    n: u32,
    cap: u32,
    dropped: u32,
    base: u64,
    start: u64,
    end: u64,
    min: u64,
    merge: u64,
    buf: *mut Rec,
    path: [u8; 1024],
    sleeps: [Sleeps; TIDS],
    names: [[u8; NAME]; TIDS],
}

const _: () = {
    // The C struct on a 64-bit host.
    #[cfg(target_pointer_width = "64")]
    assert!(std::mem::offset_of!(State, names) == 72 + 1024 + TIDS * 24);
};

/// Span kinds (`PS3_FT_*`).
pub const SEMA: u32 = 5;
pub const DRAIN: u32 = 7;
pub const FLIP_FIFO: u32 = 8;
pub const FLIP_REQ: u32 = 9;
pub const HLE: u32 = 15;

/// Recording.
const ON: i32 = 2;

fn on_cell() -> &'static std::sync::atomic::AtomicI32 {
    // SAFETY: `on` is an aligned int the C side only touches atomically.
    unsafe { std::sync::atomic::AtomicI32::from_ptr(&raw mut (*state::get()).on) }
}

/// True while spans are being recorded: one relaxed load.
#[inline]
#[must_use]
pub fn on() -> bool {
    on_cell().load(std::sync::atomic::Ordering::Relaxed) == ON
}

/// Monotonic nanoseconds, the clock the C hooks use.
#[must_use]
pub fn now() -> u64 {
    #[cfg(unix)]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: a valid out-pointer.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut ts) };
        #[allow(clippy::useless_conversion, reason = "tv_nsec is 32-bit on wasm32")]
        let nsec = u64::from(ts.tv_nsec.cast_unsigned());
        ts.tv_sec.cast_unsigned() * 1_000_000_000 + nsec
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Performance::{
            QueryPerformanceCounter, QueryPerformanceFrequency,
        };
        let (mut c, mut f) = (0i64, 0i64);
        // SAFETY: valid out-pointers.
        unsafe {
            QueryPerformanceCounter(&raw mut c);
            QueryPerformanceFrequency(&raw mut f);
        }
        // The header's formula, so Rust and C spans share one time base.
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "the C header's conversion, kept so both sides agree"
        )]
        let ns = (c as f64 * 1e9 / f as f64) as u64;
        ns
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::sync::OnceLock;
        use std::time::Instant;
        static T0: OnceLock<Instant> = OnceLock::new();
        T0.get_or_init(Instant::now).elapsed().as_nanos() as u64
    }
}

/// `ps3_ft_span` for spans at least `PS3_FTRACE_MIN_US` long. Past the window's end it
/// leaves the dump to the next C hook.
pub fn span(kind: u32, who: u32, a: u32, b: u32, t0: u64, t1: u64) {
    use std::sync::atomic::{AtomicU32, Ordering};
    if !on() {
        return;
    }
    let s = state::get();
    // SAFETY: the window fields are written once before `on` became 2 (Release on the C side,
    // and this thread saw 2); `n` and `dropped` are only touched atomically.
    unsafe {
        if t1 - t0 < (*s).min || t1 < (*s).start || t0 > (*s).end {
            return;
        }
        let i = AtomicU32::from_ptr(&raw mut (*s).n).fetch_add(1, Ordering::Relaxed);
        if i >= (*s).cap {
            AtomicU32::from_ptr(&raw mut (*s).dropped).fetch_add(1, Ordering::Relaxed);
            return;
        }
        (*s).buf.add(i as usize).write(Rec {
            t0,
            t1,
            a,
            b,
            who,
            kind,
        });
    }
}

/// `ps3_ft_name`: guest thread `tid` is called `name` in the timeline.
pub fn name(tid: u32, name: &str) {
    if cfg!(test) || tid as usize >= TIDS {
        return;
    }
    let len = name.len().min(NAME - 1);
    let mut text = [0; NAME];
    text[..len].copy_from_slice(&name.as_bytes()[..len]);
    // SAFETY: in bounds. Only this thread's creator or renamer writes its name; the dump at
    // exit may read a half-written one.
    unsafe { (&raw mut (*state::get()).names[tid as usize]).write(text) };
}

#[cfg(not(test))]
mod state {
    use super::State;
    unsafe extern "C" {
        /// Weak (selectany on Windows) in every C translation unit that includes the header.
        static mut g_ps3_ft: State;
    }
    pub fn get() -> *mut State {
        &raw mut g_ps3_ft
    }
}

#[cfg(test)]
mod state {
    use super::State;
    struct S(std::cell::UnsafeCell<State>);
    // SAFETY: tests never turn recording on, so the state is only read.
    unsafe impl Sync for S {}
    static G: S = S(std::cell::UnsafeCell::new(State {
        on: 3,
        dumped: 0,
        n: 0,
        cap: 0,
        dropped: 0,
        base: 0,
        start: 0,
        end: 0,
        min: 0,
        merge: 0,
        buf: std::ptr::null_mut(),
        path: [0; 1024],
        sleeps: [super::Sleeps {
            t0: 0,
            t1: 0,
            lr: 0,
            n: 0,
        }; super::TIDS],
        names: [[0; super::NAME]; super::TIDS],
    }));
    pub fn get() -> *mut State {
        G.0.get()
    }
}
