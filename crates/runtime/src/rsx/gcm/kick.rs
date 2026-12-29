//! Waking the walker, and waiting for it.
//!
//! The thread that walks the FIFO sleeps between its ticks. A port gives a function that wakes it
//! (`g_gcm_wake_walker`) or sleeps in [`cellGcm_fifo_kick_wait`]. Rendering stays on that thread:
//! guest threads only ask.

use std::ffi::c_int;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering::Acquire, Ordering::Relaxed};
use std::sync::atomic::{Ordering::Release, fence};
use std::time::Duration;

use super::REFS;
use super::ring::{Game, World};
use crate::clock;
use crate::lv2::cell::first;
use crate::platform::event::{Event, Reset};

/// `void (*g_gcm_wake_walker)(void)`: the port's function, null until it sets one.
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static g_gcm_wake_walker: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

static KICK: Event = Event::new(Reset::Auto, false);
/// A thread waits on [`KICK`], at some time.
static WAITED: AtomicBool = AtomicBool::new(false);

/// Ends [`cellGcm_fifo_kick_wait`].
pub fn kick() {
    if WAITED.load(Relaxed) {
        KICK.set();
    }
}

/// `void cellGcm_fifo_wake(void)`: a guest thread moved `put`; walk now, not at the next tick.
#[unsafe(no_mangle)]
pub extern "C" fn cellGcm_fifo_wake() {
    let f = g_gcm_wake_walker.load(Acquire);
    if !f.is_null() {
        // SAFETY: the port stores a function of this type, or null.
        unsafe { std::mem::transmute::<*mut (), unsafe extern "C" fn()>(f)() };
    }
}

/// `void cellGcm_fifo_kick_wait(unsigned ms)`: the walker's sleep between ticks, ended early by a
/// kick. `GCM_FIFO_KICK=0` sleeps it out.
#[unsafe(no_mangle)]
pub extern "C" fn cellGcm_fifo_kick_wait(ms: u32) {
    static ON: OnceLock<bool> = OnceLock::new();
    let limit = Duration::from_millis(ms.into());
    if *ON.get_or_init(|| std::env::var("GCM_FIFO_KICK").map_or(true, |v| !v.starts_with('0'))) {
        WAITED.store(true, Relaxed);
        KICK.wait(Some(limit));
    } else {
        std::thread::sleep(limit);
    }
}

/// `int cellGcm_fifo_pending(void)`: there are commands the walker has not read.
#[unsafe(no_mangle)]
pub extern "C" fn cellGcm_fifo_pending() -> c_int {
    c_int::from(pending(&Game))
}

/// The walker has read up to `put`. `told`: and the title can see it.
pub fn caught_up(told: bool) -> bool {
    let [put, get] = [0, 4].map(|n| Game.r32(Game.control() + n));
    crate::rsx::walker::drain::REGS.getoff.get() == put && (!told || get == put)
}

fn pending(w: &impl World) -> bool {
    w.r32(w.control()) != w.r32(w.control() + 4)
}

/// `int cellGcm_fifo_sync(u32 timeout_us)`: waits until the walker has read up to `put`, for a
/// title about to give the memory it wrote the commands in to someone else. -1 when it does not in
/// that time.
#[unsafe(no_mangle)]
pub extern "C" fn cellGcm_fifo_sync(timeout_us: u32) -> c_int {
    if sync(&Game, timeout_us, cellGcm_fifo_wake) {
        return 0;
    }
    static LOGS: AtomicU32 = AtomicU32::new(0);
    if first(&LOGS, 8) {
        let [put, get] = [0, 4].map(|n| Game.r32(Game.control() + n));
        eprintln!(
            "[cellGcmSys] fifo_sync: walker did not reach put within {timeout_us} us (get 0x{get:08X} put 0x{put:08X})"
        );
    }
    -1
}

pub fn sync(w: &impl World, timeout_us: u32, wake: impl Fn()) -> bool {
    let t0 = clock::host_ns();
    while pending(w) {
        wake();
        if (clock::host_ns() - t0) / 1000 >= timeout_us.into() {
            return false;
        }
        crate::platform::yield_now();
    }
    // The caller writes over the commands next. The walker's reads of them came before its get.
    fence(Acquire);
    true
}

/// `void cellGcm_ref_on_poll(void)`: a guest thread is about to read `ref` (`vm_read32`).
#[unsafe(no_mangle)]
pub extern "C" fn cellGcm_ref_on_poll() {
    if REFS.poll(clock::host_ns, |v| Game.w32(Game.control() + 8, v)) {
        kick();
    }
}

/// Everything before this is seen by who sees the next store to `put` or `get`.
#[inline]
pub fn before_put() {
    fence(Release);
}
