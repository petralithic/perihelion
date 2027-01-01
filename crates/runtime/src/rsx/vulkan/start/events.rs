//! The window's events: once a frame, and now and then through something long.

use super::window;
use crate::host_ui::{event, script, sdl::Event};
use crate::rsx::vulkan::screen;
use crate::{touch, trackpad};
use std::ffi::c_int;

unsafe extern "C" {
    fn SDL_PollEvent(e: *mut Event) -> c_int;
}

/// `SDL_QUIT`, and on Android `SDL_APP_WILLENTERBACKGROUND`, `_DIDENTERBACKGROUND` and `_DIDENTERFOREGROUND`.
const QUIT: u32 = 0x100;
#[cfg(target_os = "android")]
const BACKGROUND: std::ops::RangeInclusive<u32> = 0x103..=0x104;
#[cfg(target_os = "android")]
const FOREGROUND: u32 = 0x106;

/// `int rsx_vulkan_backend_pump_messages(void)`: hands on what the window got. -1 when the game is to end: the window
/// was closed, or the player quit in the menu, or the driver is stuck. On the thread that opened the window.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_vulkan_backend_pump_messages() -> c_int {
    if screen::is_stuck() {
        return -1;
    }
    #[cfg(target_vendor = "apple")]
    owner::pumped();
    trackpad::aph_trackpad_poll();
    if !window::is_open() {
        return 0;
    }
    script::rsx_host_ui_poll_script();
    let mut quit = false;
    let mut e = Event::new(0);
    // SAFETY: `e` has room for any of them.
    while unsafe { SDL_PollEvent(&raw mut e) } != 0 {
        // The touch controls' own copy of the fingers.
        // SAFETY: a whole event.
        unsafe { touch::ffi::touch_controls_event((&raw const e).cast()) };
        #[cfg(target_os = "android")]
        if BACKGROUND.contains(&e.kind()) {
            screen::background(true);
        } else if e.kind() == FOREGROUND {
            screen::background(false);
        }
        quit |= e.kind() == QUIT || event::event(&e);
    }
    -c_int::from(quit)
}

/// Called now and then through the start and a pipeline's build. On Apple's systems the thread that owns the window
/// has its events read then too, for the frame loop to find, so that the window server never sees it stop answering.
/// On any other thread it does nothing.
pub fn keep_responsive() {
    #[cfg(target_vendor = "apple")]
    owner::keep_responsive();
}

#[cfg(target_vendor = "apple")]
pub mod owner {
    //! The thread the window's events belong to.
    use super::window;
    use crate::{clock, env};
    use std::sync::LazyLock;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

    unsafe extern "C" {
        fn SDL_PumpEvents();
    }

    /// `pthread_self` of it, 0 before there is one.
    static THREAD: AtomicUsize = AtomicUsize::new(0);
    /// When it last read them, on [`clock::us`].
    static LAST: AtomicU64 = AtomicU64::new(0);

    fn me() -> usize {
        // SAFETY: no requirements.
        unsafe { libc::pthread_self() as usize }
    }

    /// It is this one.
    pub fn is_here() {
        THREAD.store(me(), Relaxed);
        LAST.store(clock::us(), Relaxed);
    }

    /// They are being read. `APH_LOAD_STATS=1` says when that took 100 ms or more, and the longest so far.
    pub fn pumped() {
        static SAYS: LazyLock<bool> =
            LazyLock::new(|| env::value(b"APH_LOAD_STATS").is_some_and(|v| v.starts_with(b"1")));
        static WORST: AtomicU64 = AtomicU64::new(0);
        if THREAD.load(Relaxed) != me() {
            return;
        }
        let now = clock::us();
        let gap = now.saturating_sub(LAST.swap(now, Relaxed));
        if *SAYS && gap >= 100_000 {
            let worst = WORST.fetch_max(gap, Relaxed).max(gap);
            eprintln!(
                "[RSX vulkan] [pump-gap] {:.0} ms without pumping events (longest {:.0})",
                gap as f64 / 1e3,
                worst as f64 / 1e3
            );
        }
    }

    pub fn keep_responsive() {
        if THREAD.load(Relaxed) != me() || clock::us().saturating_sub(LAST.load(Relaxed)) < 50_000 {
            return;
        }
        pumped();
        if window::is_open() {
            // SAFETY: the video is on, and this is its thread.
            unsafe { SDL_PumpEvents() };
        }
    }
}
