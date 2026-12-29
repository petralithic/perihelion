//! Calling the title back: vblanks, flips and user commands.
//!
//! The display clock and the walker only post what is due. The handlers are guest code and run
//! where a guest thread comes by: at an HLE call, a timer sleep, a semaphore wait (Windows) or
//! `cellGcmSetWaitFlip`; or all on one thread of their own (`GCM_HANDLER_THREAD=1`). One pump runs
//! at a time, so handlers come in order and never nest.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed, Ordering::SeqCst};

use super::flips::Flips;
use super::handlers::{Handlers, Pending, restores};
use crate::parking::Turn;

/// Bits of [`Pump::due`].
pub const VBLANK: u32 = 1;
pub const FLIP: u32 = 2;

pub struct Pump {
    /// What to deliver. Several vblanks before a pump are one call, as one interrupt would be.
    pub due: AtomicU32,
    busy: Turn,
    pub vblanks: AtomicU32,
}

impl Pump {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            due: AtomicU32::new(0),
            busy: Turn::new(),
            vblanks: AtomicU32::new(0),
        }
    }

    /// The caller wakes whoever waits to pump ([`wake`]).
    pub fn post(&self, what: u32) {
        self.due.fetch_or(what, SeqCst);
    }

    /// Nothing is due. Every HLE call asks this, tens of thousands of times a second.
    #[inline]
    pub fn idle(&self, user: &Pending) -> bool {
        self.due.load(Relaxed) == 0 && !user.waits()
    }

    /// Whether anything came while this thread ran the pump and found it busy. Unlike
    /// [`Self::idle`], which may answer from before the pump was given up, this misses nothing: whoever
    /// posted it has left it to this thread.
    fn left(&self, user: &Pending) -> bool {
        self.due.load(SeqCst) != 0 || user.left()
    }

    /// Forgets what is due, and the vblanks so far.
    pub fn reset(&self) {
        self.due.store(0, SeqCst);
        self.vblanks.store(0, Relaxed);
    }

    /// Delivers what is due, unless another thread is at it: then what came since stays for later,
    /// and this returns false.
    pub fn run(
        &self,
        flips: &Flips,
        handlers: &Handlers,
        user: &Pending,
        call: impl Fn(u32, u64),
    ) -> bool {
        if !self.busy.take() {
            return false;
        }
        let due = self.due.swap(0, SeqCst);
        let command = user.take();
        let call = |opd: u32, arg: u64| {
            if opd != 0 {
                call(opd, arg);
            }
        };
        if due & VBLANK != 0 {
            let n = self.vblanks.load(Relaxed);
            call(handlers.vblank.get(restores()), n.into());
        }
        if due & FLIP != 0 {
            crate::timeline::event(b'H', 0, 0);
            flips.deliver();
            call(handlers.flip.get(restores()), 1);
        }
        if let Some(command) = command {
            call(handlers.user.get(false), command.into());
        }
        self.busy.give();
        true
    }
}

impl Default for Pump {
    fn default() -> Self {
        Self::new()
    }
}

/// `GCM_HANDLER_THREAD=1`: every handler on one thread, as on the PS3. Pumped at an HLE call, a
/// handler has the id of the guest thread that made the call, and a lock that thread holds lets it
/// in. MLB The Show 16's flip handler broke its title's lock that way, and the game froze.
pub mod thread {
    use std::cell::Cell;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

    use crate::platform::event::{Event, Reset};

    /// As a guest thread's: a handler's calls nest on the host's stack as deep as any.
    const STACK: usize = 256 << 20;

    pub struct Worker {
        up: OnceLock<bool>,
        started: AtomicBool,
        kick: Event,
    }

    thread_local!(static DELIVERS: Cell<bool> = const { Cell::new(false) });

    impl Worker {
        #[must_use]
        pub const fn new() -> Self {
            Self {
                up: OnceLock::new(),
                started: AtomicBool::new(false),
                kick: Event::new(Reset::Auto, false),
            }
        }

        /// Whether the caller leaves the handlers to the worker. The first call starts it, on
        /// `run`, which delivers what is due and says whether there is more. Without a thread the
        /// callers deliver, or the title would wait for its first handler for good.
        pub fn takes_over(&'static self, run: impl Fn() -> bool + Clone + Send + 'static) -> bool {
            !DELIVERS.get()
                && *self.up.get_or_init(|| {
                    let spawn = |stack: Option<usize>| {
                        let run = run.clone();
                        let mut b = std::thread::Builder::new().name("gcm handlers".into());
                        if let Some(n) = stack {
                            b = b.stack_size(n);
                        }
                        b.spawn(move || self.work(run))
                    };
                    let r = spawn(Some(STACK)).or_else(|_| spawn(None));
                    if let Err(e) = &r {
                        eprintln!("[cellGcmSys] no handler thread ({e}): guest threads deliver");
                    }
                    r.is_ok()
                })
        }

        fn work(&self, run: impl Fn() -> bool) -> ! {
            #[cfg(windows)]
            // SAFETY: a plain call about this thread.
            unsafe {
                let mut bytes = 256 * 1024;
                windows_sys::Win32::System::Threading::SetThreadStackGuarantee(&raw mut bytes);
            }
            DELIVERS.set(true);
            // Before the first look at what is due: a post after that look sees it and kicks.
            self.started.store(true, SeqCst);
            loop {
                if !run() {
                    self.kick.wait(None);
                }
            }
        }

        /// After a post.
        pub fn kick(&self) {
            if self.started.load(SeqCst) {
                self.kick.set();
            }
        }
    }

    impl Default for Worker {
        fn default() -> Self {
            Self::new()
        }
    }
}

static WORKER: thread::Worker = thread::Worker::new();

/// Something is due: wakes the handlers' thread, or a guest thread in a semaphore wait.
pub fn wake() {
    WORKER.kick();
    #[cfg(windows)]
    waiting::wake();
}

/// Delivers what is due, on this thread or by the handlers' own.
pub fn pump() {
    use super::{FLIPS, HANDLERS, PUMP, USER};
    fn own_thread() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("GCM_HANDLER_THREAD").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
        })
    }
    fn run() -> bool {
        let ran = PUMP.run(&FLIPS, &HANDLERS, &USER, |opd, arg| {
            crate::hle::guest::call(opd, &[arg]);
        });
        ran && PUMP.left(&USER)
    }
    if PUMP.idle(&USER) || own_thread() && WORKER.takes_over(run) {
        return;
    }
    // What came while this thread was in a handler: a waiter that woke for it found the pump busy,
    // and would sleep on until the next vblank.
    if run() {
        wake();
    }
}

/// `void ppu_gcm_pump(void)`: at every HLE call and timer sleep (`ppu_loader.cpp`).
#[cfg(not(test))]
#[unsafe(no_mangle)]
pub extern "C" fn ppu_gcm_pump() {
    pump();
}

/// A guest thread in `sys_semaphore_wait` also waits on this event and pumps when it fires. God of
/// War HD's main thread waits there for a semaphore its flip handler posts, and the handler came
/// 0.76 ms late, whenever some other thread came by.
#[cfg(windows)]
pub mod waiting {
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

    /// The handle as a number, 0 if there is none. Made by the first wait.
    static EVENT: OnceLock<usize> = OnceLock::new();

    pub fn event() -> HANDLE {
        let made = std::cell::Cell::new(false);
        let h = *EVENT.get_or_init(|| {
            made.set(true);
            // SAFETY: an unnamed auto-reset event.
            unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) }.addr()
        });
        // Posts before it existed did not set it.
        if made.get() && !super::super::PUMP.idle(&super::super::USER) {
            wake();
        }
        std::ptr::with_exposed_provenance_mut(h)
    }

    pub fn wake() {
        if let Some(&h) = EVENT.get()
            && h != 0
        {
            // SAFETY: the event lives for good.
            unsafe { SetEvent(std::ptr::with_exposed_provenance_mut(h)) };
        }
    }
}
