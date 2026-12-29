//! The words threads hand each other wake-ups through: a semaphore's count, a mutex's owner, a
//! reader-writer lock's state, and whose turn it is.
//!
//! Each is one side storing, then looking whether the other sleeps, while the other says that it
//! sleeps, then looks at what was stored. Unless every one of those four accesses is `SeqCst`,
//! both may miss the other's store: the first wakes nobody and the second sleeps for good. An
//! arm64 CPU without the single-instruction atomics (v8.0) does that to a `Relaxed` look behind a
//! `SeqCst` add. A swap that fails is a look too, in its failure ordering.
//!
//! [`words`] is compiled twice: on `std` here, and on loom in the tests, which go through the
//! interleavings and the stale values each load may return.

mod sync {
    pub use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
    pub use std::sync::{Condvar, Mutex, MutexGuard};

    /// `new`, const here; loom has no const constructors.
    macro_rules! new_fn {
        ($($body:tt)*) => {
            pub const fn new() -> Self {
                $($body)*
            }
        };
    }
    pub(super) use new_fn;
}
mod words;
pub use words::{Count, Owner, Shared, Turn};

#[cfg(test)]
mod loom_tests;
