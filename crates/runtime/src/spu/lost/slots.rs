//! The contexts asleep on a reserved line, for a thread that looks at their lines for them.
//!
//! A slot holds a context's address, with bit 0 set while a visitor uses it. A context can live
//! on a job's stack, so its owner doesn't leave [`Slots::leave`] until it has cleared its own
//! slot, which it can only do while no visitor holds it.
//!
//! The primitives come from the parent module, for loom (`wait/loom_tests.rs`).

use super::sync::{AtomicUsize, Ordering, pause};

const VISITED: usize = 1;

pub struct Slots<const N: usize>(pub(super) [AtomicUsize; N]);

impl<const N: usize> Slots<N> {
    /// Takes a slot for `ctx` (even, nonzero); `None` when all are taken.
    pub fn enter(&self, ctx: usize) -> Option<usize> {
        debug_assert!(ctx != 0 && ctx & VISITED == 0);
        self.0.iter().position(|s| {
            s.compare_exchange(0, ctx, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
        })
    }

    /// Gives `slot` back, once no visitor holds `ctx`.
    pub fn leave(&self, ctx: usize, slot: usize) {
        while self.0[slot]
            .compare_exchange_weak(ctx, 0, Ordering::SeqCst, Ordering::Relaxed)
            .is_err()
        {
            pause(); // a visit is a few hundred nanoseconds
        }
    }

    /// Calls `f` with each context entered. None of them leaves while `f` has it. A slot another
    /// visitor holds is skipped.
    pub fn visit(&self, mut f: impl FnMut(usize)) {
        for s in &self.0 {
            let ctx = s.load(Ordering::Relaxed);
            if ctx == 0
                || ctx & VISITED != 0
                || s.compare_exchange(ctx, ctx | VISITED, Ordering::SeqCst, Ordering::Relaxed)
                    .is_err()
            {
                continue;
            }
            f(ctx);
            s.store(ctx, Ordering::Release);
        }
    }
}
