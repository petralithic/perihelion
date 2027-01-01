//! HLE libraries ported from `ps3recomp/libs`, one module per directory there, each behind the
//! same C names (see [`crate::hle`] for how they reach the NID table).

#![allow(
    clippy::must_use_candidate,
    reason = "handlers: the dispatcher takes the result, tests check it"
)]
#![allow(
    clippy::cast_possible_truncation,
    reason = "slot indexes and guest sizes, written to the guest as u32"
)]
#![allow(
    clippy::significant_drop_tightening,
    reason = "each handler holds its library lock for its whole, short body"
)]

pub mod audio;
pub mod codec;
pub mod fiber;
pub mod font;
pub mod hardware;
pub mod input;
pub mod misc;
pub mod network;
pub mod sync;
pub mod system;
pub mod video;

use std::sync::atomic::{AtomicBool, Ordering};

/// The init/end flag nearly every library keeps. Acquire/release so a library's other state,
/// set up under `init`, is seen by a thread that sees the flag.
pub struct Lifecycle(AtomicBool);

impl Lifecycle {
    #[must_use]
    pub const fn new() -> Self {
        Self(AtomicBool::new(false))
    }

    /// Marks the library initialised; `already` if it was.
    pub fn init(&self, already: i32) -> i32 {
        if self.0.swap(true, Ordering::AcqRel) {
            already
        } else {
            crate::hle::CELL_OK
        }
    }

    /// Marks it finished; whether it was initialised.
    pub fn end(&self) -> bool {
        self.0.swap(false, Ordering::AcqRel)
    }

    #[must_use]
    pub fn on(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    /// `Err(not_init)` unless initialised.
    ///
    /// # Errors
    /// `not_init` when the library is not initialised.
    pub fn check(&self, not_init: i32) -> Result<(), i32> {
        if self.on() { Ok(()) } else { Err(not_init) }
    }
}

impl Default for Lifecycle {
    fn default() -> Self {
        Self::new()
    }
}

/// The value of a handler's `Result`: the error code, or `CELL_OK`.
#[must_use]
pub fn rc(r: Result<(), i32>) -> i32 {
    r.err().unwrap_or(crate::hle::CELL_OK)
}

/// Same as [`rc`] for a handler that answers a value on success.
#[must_use]
pub fn rv(r: Result<i32, i32>) -> i32 {
    r.unwrap_or_else(|e| e)
}
