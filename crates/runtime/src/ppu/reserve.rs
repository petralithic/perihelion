//! `lwarx` / `stwcx.` between threads.
//!
//! A real reservation is lost to any store to its line. Comparing the word alone is not enough: a
//! lock-free pop (`lwarx head; next = *head; stwcx. next`) would go through after another thread
//! popped the same node and pushed it back, and `next` would be a block in use. So a store that
//! goes through breaks every other thread's reservation of the word, and a write to a line an SPU
//! has reserved breaks all of that line. Plain stores elsewhere break nothing; the games' atomics
//! are all `stwcx.`, and it keeps those stores free.
//!
//! A reservation and a store that must break it take turns so:
//!
//! ```text
//!   lwarx (ppu_resv_publish, lifted code)    a store
//!     reserve_addr = ea (relaxed)              the store
//!     seq_cst fence                            seq_cst fence
//!     load the word                            load each reserve_addr, break it
//! ```
//!
//! The fences have an order, so either the load sees the store or the walk sees the reservation.
//! `reserve_addr` is written by its own thread and by breakers, so every access here is atomic.

use std::ptr::null_mut;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence,
};

use super::context::PpuContext;

/// Contexts kept. The thread table has fewer slots.
const CONTEXTS: usize = 128;

/// No reservation: above every guest address, so `reserve_addr == ea` fails.
const NONE: u64 = 1 << 32;

/// The locks, by 16-byte block: one for all made every `stwcx.` wait for a holder that was not
/// running. `ea` and `ea + 4` of a doubleword share one.
const LOCKS: usize = 1024;

/// `ppu_resv_line_g`: a bit for each 128-byte line a PPU thread has ever reserved. Lifted code
/// sets them, before the reservation; a store to another line has nothing to look for.
type Lines = [AtomicU8; 1 << 22];

#[unsafe(no_mangle)]
static ppu_resv_line_g: Lines = [const { AtomicU8::new(0) }; 1 << 22];

struct Reservations {
    /// The guest threads' contexts, `count` of them. They are the thread table's own slots and
    /// stay for good.
    contexts: [AtomicPtr<PpuContext>; CONTEXTS],
    count: AtomicUsize,
    registering: Mutex<()>,
    lines: &'static Lines,
    locks: [AtomicBool; LOCKS],
}

/// `reserve_addr` of `c`.
///
/// # Safety
/// `c` is a live context.
const unsafe fn reservation<'a>(c: *mut PpuContext) -> &'a AtomicU64 {
    // SAFETY: the caller's contract; the field is aligned.
    unsafe { AtomicU64::from_ptr(&raw mut (*c).reserve_addr) }
}

/// A word `stwcx.` or a doubleword `stdcx.` stores, both in guest byte order.
trait Word: Copy {
    const SIZE: u32;
    /// Stores `new` at `at` if `old` is there.
    ///
    /// # Safety
    /// `at` is mapped, writable and aligned.
    unsafe fn swap(at: *mut u8, old: Self, new: Self) -> bool;
}

macro_rules! word {
    ($t:ty, $atomic:ty) => {
        impl Word for $t {
            const SIZE: u32 = size_of::<$t>() as u32;
            unsafe fn swap(at: *mut u8, old: Self, new: Self) -> bool {
                // SAFETY: the caller's contract.
                unsafe { <$atomic>::from_ptr(at.cast()) }
                    .compare_exchange(old, new, Ordering::SeqCst, Ordering::SeqCst)
                    .is_ok()
            }
        }
    };
}
word!(u32, AtomicU32);
word!(u64, AtomicU64);

/// One of the locks, held.
struct Held<'a>(&'a AtomicBool);

impl<'a> Held<'a> {
    fn take(lock: &'a AtomicBool) -> Self {
        while lock.swap(true, Ordering::SeqCst) {
            let mut spins = 0u32;
            while lock.load(Ordering::Relaxed) {
                std::hint::spin_loop();
                spins += 1;
                if spins.is_multiple_of(1024) {
                    crate::platform::yield_now();
                }
            }
        }
        Self(lock)
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

impl Reservations {
    const fn new(lines: &'static Lines) -> Self {
        Self {
            contexts: [const { AtomicPtr::new(null_mut()) }; CONTEXTS],
            count: AtomicUsize::new(0),
            registering: Mutex::new(()),
            lines,
            locks: [const { AtomicBool::new(false) }; LOCKS],
        }
    }

    fn contexts(&self) -> impl Iterator<Item = *mut PpuContext> {
        self.contexts[..self.count.load(Ordering::Acquire)]
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
    }

    /// Adds `c` once. Every thread that takes a slot of the thread table registers it, and a game
    /// may start a thread for each save: appending each time filled the table in 25 minutes.
    fn register(&self, c: *mut PpuContext) {
        let _one = self
            .registering
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let n = self.count.load(Ordering::Relaxed);
        if n == CONTEXTS || self.contexts().any(|known| known == c) {
            return;
        }
        // A stwcx. leaves reserve_addr 0, which the walks take for a reservation of line 0.
        self.lines[0].fetch_or(1, Ordering::Relaxed);
        self.contexts[n].store(c, Ordering::Relaxed);
        self.count.store(n + 1, Ordering::Release);
    }

    /// Whether a thread ever reserved the line of `ea`.
    fn marked(&self, ea: u32) -> bool {
        self.lines[(ea >> 10) as usize].load(Ordering::Relaxed) >> (ea >> 7 & 7) & 1 != 0
    }

    /// Breaks the reservations of the word at `ea`, whose lock is held: the storing thread's own
    /// too, which its `stwcx.` has used up.
    fn break_word(&self, ea: u32) {
        fence(Ordering::SeqCst);
        if !self.marked(ea) {
            return;
        }
        for c in self.contexts() {
            // SAFETY: registered contexts stay for good.
            let r = unsafe { reservation(c) };
            if r.load(Ordering::Relaxed) == u64::from(ea) {
                r.store(NONE, Ordering::Relaxed);
            }
        }
    }

    /// Breaks every reservation in the 128-byte line of `ea` but the calling thread's own. The
    /// line is what the console reserves: an SPU that changes other words of it must fail a
    /// `stwcx.` there, which the word's own compare cannot see. Havok keeps its job queue in lines
    /// both sides write.
    fn break_line(&self, ea: u32, own: impl Fn() -> *mut PpuContext) {
        let line = ea & !127;
        fence(Ordering::SeqCst);
        if !self.marked(line) {
            return;
        }
        for c in self.contexts() {
            // SAFETY: as in `break_word`.
            let r = unsafe { reservation(c) };
            let at = r.load(Ordering::Relaxed);
            // Whose thread this is, only once something matches: almost no walk finds anything.
            if at < NONE && at as u32 & !127 == line && c != own() {
                r.store(NONE, Ordering::Relaxed);
            }
        }
    }

    /// Stores `new` at `ea` if `own` still holds its reservation there and `old` is there, both
    /// as they are in memory. A thread with no context (`own` null) has only the compare.
    ///
    /// # Safety
    /// `at` is the host address of `ea`, mapped, writable and aligned. `own` is null or live.
    unsafe fn store<T: Word>(
        &self,
        own: *mut PpuContext,
        ea: u32,
        at: *mut u8,
        old: T,
        new: T,
    ) -> bool {
        // SAFETY: the caller's contract.
        let lost = || {
            !own.is_null() && unsafe { reservation(own) }.load(Ordering::Relaxed) != u64::from(ea)
        };
        let _held = Held::take(&self.locks[(ea >> 4) as usize & (LOCKS - 1)]);
        if lost() {
            return false;
        }
        // On a line an SPU has reserved, under the lock its own commits take: neither side can
        // store between the other's compare and store, and the SPU is told it lost the line.
        let done = if spu::reserved(ea) {
            let line = spu::Line::lock();
            // An SPU may have committed since the check above.
            if lost() {
                return false;
            }
            line.enter(ea, T::SIZE);
            // SAFETY: the caller's contract.
            let done = unsafe { T::swap(at, old, new) };
            if done {
                line.written(ea);
            }
            done
        } else {
            // SAFETY: the caller's contract.
            unsafe { T::swap(at, old, new) }
        };
        if done {
            for word in (0..T::SIZE).step_by(4) {
                self.break_word(ea.wrapping_add(word));
            }
        }
        done
    }
}

#[cfg(not(test))]
pub(super) mod spu {
    //! The SPUs' side, `spu::coherency`.
    use crate::spu::coherency;
    use crate::spu::watch;
    use std::sync::atomic::Ordering;

    pub fn reserved(ea: u32) -> bool {
        coherency::is_reserved(ea)
    }

    /// The lock-line lock, held.
    pub struct Line(());

    impl Line {
        pub fn lock() -> Self {
            coherency::lock();
            Self(())
        }

        /// Before `n` bytes at `ea` are touched: shuts lock-free stores out of a soft line.
        pub fn enter(&self, ea: u32, n: u32) {
            let _ = self;
            coherency::spu_coh_soft_enter_impl(ea, n);
            coherency::g_ppu_coh_stores.fetch_add(1, Ordering::Relaxed);
        }

        /// The line of `ea` was written.
        pub fn written(&self, ea: u32) {
            let _ = self;
            coherency::spu_coh_notify_write(ea);
        }

        /// Turns the line of `ea` soft if no SPU holds it any more: the next stores skip the lock.
        pub fn soften(&self, ea: u32) {
            let _ = self;
            coherency::spu_coh_soft_try_impl(ea);
        }
    }

    impl Drop for Line {
        fn drop(&mut self) {
            coherency::unlock();
        }
    }

    /// Notes a store in the ring: a conditional one (`C`) that went through, or a lifted one
    /// (`V`).
    #[inline]
    pub fn note(op: u8, own: *const crate::ppu::context::PpuContext, ea: u32) {
        // SAFETY: the counter is only read. `own` is null or this thread's context.
        unsafe {
            if watch::g_aph_ring_on.load(Ordering::Relaxed) != 0 {
                let (id, lr) = own
                    .as_ref()
                    .map_or((0, 0), |c| (c.thread_id as u32, c.lr as u32));
                watch::ring_note(op, id, lr, ea, false);
            }
        }
    }
}

#[cfg(test)]
mod spu {
    //! Line 0x4000 is an SPU's, and what happened to it is kept.
    use std::cell::RefCell;

    thread_local!(pub static LOG: RefCell<Vec<(&'static str, u32)>> = const { RefCell::new(Vec::new()) });

    fn log(what: &'static str, ea: u32) {
        LOG.with_borrow_mut(|l| l.push((what, ea)));
    }
    pub fn reserved(ea: u32) -> bool {
        ea & !127 == 0x4000
    }
    pub struct Line(());
    impl Line {
        pub fn lock() -> Self {
            log("lock", 0);
            Self(())
        }
        pub fn enter(&self, ea: u32, n: u32) {
            let _ = self;
            log("enter", ea + n);
        }
        pub fn written(&self, ea: u32) {
            let _ = self;
            log("written", ea);
        }
    }
    impl Drop for Line {
        fn drop(&mut self) {
            log("unlock", 0);
        }
    }
}

#[cfg(not(test))]
pub mod ffi {
    //! What lifted code, the thread table and the SPUs' coherence layer call.
    use super::{PpuContext, Reservations, Word, ppu_resv_line_g, spu};
    use crate::ppu::dispatch::active;
    use std::ffi::c_int;

    static TABLE: Reservations = Reservations::new(&ppu_resv_line_g);

    /// `void ppu_resv_register(ppu_context*)`: at each guest thread's start.
    #[unsafe(no_mangle)]
    pub extern "C" fn ppu_resv_register(c: *mut PpuContext) {
        TABLE.register(c);
    }

    /// `void ppu_resv_break_line(uint32_t)`: a line an SPU has reserved was written.
    #[unsafe(no_mangle)]
    pub extern "C" fn ppu_resv_break_line(ea: u32) {
        TABLE.break_line(ea, active);
    }

    #[inline]
    fn store<T: Word>(ea: u64, old: T, new: T) -> c_int {
        let (own, ea) = (active(), ea as u32);
        let at = crate::vm::base().wrapping_add(ea as usize);
        // SAFETY: the guest loaded from this address with lwarx, and the console wants it
        // aligned; the thread's own context is live.
        let done = unsafe { TABLE.store(own, ea, at, old, new) };
        if done {
            spu::note(b'C', own, ea);
        }
        c_int::from(done)
    }

    /// `stwcx.`: 1 when it stored.
    #[unsafe(no_mangle)]
    pub extern "C" fn ppu_stwcx32(ea: u64, expected: u32, val: u32) -> c_int {
        store(ea, expected.to_be(), val.to_be())
    }

    /// `stdcx.`: 1 when it stored.
    #[unsafe(no_mangle)]
    pub extern "C" fn ppu_stdcx64(ea: u64, expected: u64, val: u64) -> c_int {
        store(ea, expected.to_be(), val.to_be())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table of its own, with lines of its own.
    fn table() -> &'static Reservations {
        let lines = vec![0u8; 1 << 22].leak();
        // SAFETY: the same bytes, kept for good.
        let lines: &'static Lines = unsafe { &*lines.as_ptr().cast() };
        Box::leak(Box::new(Reservations::new(lines)))
    }

    fn context(t: &Reservations) -> *mut PpuContext {
        let c = Box::into_raw(Box::new(PpuContext::zeroed()));
        t.register(c);
        c
    }

    /// `ppu_resv_publish` of the lifter's header.
    fn lwarx(t: &Reservations, c: *mut PpuContext, ea: u32) {
        t.lines[(ea >> 10) as usize].fetch_or(1 << (ea >> 7 & 7), Ordering::Relaxed);
        // SAFETY: a context the test keeps.
        unsafe { reservation(c) }.store(u64::from(ea), Ordering::Relaxed);
        fence(Ordering::SeqCst);
    }

    fn held(c: *mut PpuContext) -> u64 {
        // SAFETY: as in `lwarx`.
        unsafe { reservation(c) }.load(Ordering::Relaxed)
    }

    fn store<T: Word>(
        t: &Reservations,
        c: *mut PpuContext,
        ea: u32,
        m: &mut T,
        a: T,
        b: T,
    ) -> bool {
        // SAFETY: an aligned word of the test's.
        unsafe { t.store(c, ea, std::ptr::from_mut(m).cast(), a, b) }
    }

    #[test]
    fn a_store_breaks_the_other_reservations_of_the_word() {
        let t = table();
        let (a, b, other) = (context(t), context(t), context(t));
        let mut m = 7u32;
        lwarx(t, a, 0x2000);
        lwarx(t, b, 0x2000);
        lwarx(t, other, 0x2004);
        assert!(store(t, a, 0x2000, &mut m, 7, 8));
        assert_eq!((held(a), held(b), held(other)), (NONE, NONE, 0x2004));
        // The old value is back, and b must fail all the same.
        m = 7;
        assert!(!store(t, b, 0x2000, &mut m, 7, 9));
        assert_eq!(m, 7);
        // A changed word fails on its own.
        lwarx(t, b, 0x2000);
        assert!(!store(t, b, 0x2000, &mut m, 6, 9));
        assert_eq!(held(b), 0x2000);
        // Host code with no context has only the compare.
        assert!(store(t, null_mut(), 0x2000, &mut m, 7, 9));
        assert_eq!((m, held(b)), (9, NONE));
    }

    #[test]
    fn a_doubleword_breaks_both_its_words() {
        let t = table();
        let (a, low) = (context(t), context(t));
        let mut m = 1u64;
        lwarx(t, a, 0x3000);
        lwarx(t, low, 0x3004);
        assert!(store(t, a, 0x3000, &mut m, 1, 2));
        assert_eq!((m, held(low)), (2, NONE));
    }

    #[test]
    fn a_line_breaks_but_for_the_writer() {
        let t = table();
        let (a, b, far) = (context(t), context(t), context(t));
        lwarx(t, a, 0x5008);
        lwarx(t, b, 0x507C);
        lwarx(t, far, 0x5080);
        t.break_line(0x5010, || a);
        assert_eq!((held(a), held(b), held(far)), (0x5008, NONE, 0x5080));
        // Nobody reserved this one, so nothing is walked.
        t.break_line(0x9000, || unreachable!());
        // Line 0 is what a thread without a reservation has.
        let idle = context(t);
        t.break_line(4, null_mut);
        assert_eq!(held(idle), NONE);
    }

    #[test]
    fn a_line_of_an_spu_is_stored_under_its_lock() {
        let t = table();
        let a = context(t);
        let mut m = 1u32;
        lwarx(t, a, 0x4010);
        assert!(store(t, a, 0x4010, &mut m, 1, 2));
        lwarx(t, a, 0x4010);
        assert!(!store(t, a, 0x4010, &mut m, 1, 3));
        assert_eq!(
            spu::LOG.take(),
            [
                ("lock", 0),
                ("enter", 0x4014),
                ("written", 0x4010),
                ("unlock", 0),
                ("lock", 0),
                ("enter", 0x4014),
                ("unlock", 0),
            ]
        );
    }

    #[test]
    fn a_context_is_kept_once() {
        let t = table();
        let c = context(t);
        for _ in 0..300 {
            t.register(c);
        }
        assert_eq!(t.contexts().count(), 1);
        for _ in 0..200 {
            context(t);
        }
        assert_eq!(t.contexts().count(), CONTEXTS);
    }

    /// Four threads add with `lwarx` / `stwcx.`: none is lost.
    #[test]
    fn sums_from_four_threads() {
        const EACH: u32 = 20_000;
        let t = table();
        let sum = AtomicU32::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let c = context(t);
                    for _ in 0..EACH {
                        loop {
                            lwarx(t, c, 0x6000);
                            let v = sum.load(Ordering::Relaxed);
                            // SAFETY: the word outlives the threads.
                            if unsafe { t.store(c, 0x6000, sum.as_ptr().cast(), v, v + 1) } {
                                break;
                            }
                        }
                    }
                });
            }
        });
        assert_eq!(sum.into_inner(), 4 * EACH);
    }
}
