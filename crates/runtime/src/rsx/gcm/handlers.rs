//! The functions a title asks to be called back at a flip, a vblank or a user command.
//!
//! They are guest addresses of function descriptors. [`super::pump`] makes the calls,
//! outside the walker. A user command waits for it in [`Handlers::pending`].

use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicU32, AtomicU64, Ordering::Relaxed, Ordering::Release, Ordering::SeqCst,
};

use crate::hle::guest;
use crate::lv2::cell::{env_on, first};

/// One callback, 0 when there is none.
#[derive(Default)]
pub struct Handler {
    opd: AtomicU32,
    /// The code address the descriptor held when it was set.
    code: AtomicU32,
}

impl Handler {
    const fn new() -> Self {
        Self {
            opd: AtomicU32::new(0),
            code: AtomicU32::new(0),
        }
    }

    pub fn set(&self, opd: u32) {
        let code = if opd == 0 { 0 } else { guest::r32(opd) };
        if code != 0 {
            self.code.store(code, Relaxed);
        }
        self.opd.store(opd, Release);
    }

    /// The descriptor to call. `restore` puts a code address that was overwritten with 0 back
    /// (`YDKJ_HANDLERFIX`, for a title with a wrongly lifted store).
    pub fn get(&self, restore: bool) -> u32 {
        let opd = self.opd.load(Relaxed);
        let code = self.code.load(Relaxed);
        if restore && opd != 0 && code != 0 && guest::r32(opd) == 0 {
            static LOGS: AtomicU32 = AtomicU32::new(0);
            guest::w32(opd, code);
            if first(&LOGS, 6) {
                eprintln!("[HANDLERFIX] restored clobbered OPD 0x{opd:08X} code=0x{code:08X}");
            }
        }
        opd
    }
}

pub fn restores() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_on(&ON, "YDKJ_HANDLERFIX")
}

#[derive(Default)]
pub struct Handlers {
    pub flip: Handler,
    pub vblank: Handler,
    pub user: Handler,
}

/// Set beside the command, so that command 0 is one too.
const POSTED: u64 = 1 << 32;

/// The user command to deliver, if there is one. Command and mark are one word, so a later command
/// cannot replace one the pump has taken. Several at once become the last, as in the driver's
/// cause register.
#[derive(Default)]
pub struct Pending(AtomicU64);

impl Pending {
    #[must_use]
    pub const fn new() -> Self {
        Self(AtomicU64::new(0))
    }

    pub fn post(&self, command: u32) {
        self.0.store(POSTED | u64::from(command), SeqCst);
    }

    pub fn take(&self) -> Option<u32> {
        let v = self.0.swap(0, SeqCst);
        #[allow(clippy::cast_possible_truncation, reason = "the mark is the high half")]
        (v != 0).then_some(v as u32)
    }

    #[inline]
    pub fn waits(&self) -> bool {
        self.0.load(Relaxed) != 0
    }

    /// As [`Self::waits`], for the thread that has just given the pump up.
    pub fn left(&self) -> bool {
        self.0.load(SeqCst) != 0
    }
}

impl Handlers {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            flip: Handler::new(),
            vblank: Handler::new(),
            user: Handler::new(),
        }
    }

    /// No callbacks, as after `cellGcmTerminate`.
    pub fn reset(&self) {
        for h in [&self.flip, &self.vblank, &self.user] {
            h.set(0);
        }
    }
}
