//! The NID -> handler registry: one open-addressed table, written under a lock at
//! registration and read lock-free by every import call.
//!
//! The C kept two arrays searched linearly (about a hundred context handlers, over a thousand
//! generic ones) behind a per-thread cache of the last 1,024 answers. One probe here costs what
//! a cache hit did, and there is no cache to invalidate when a module registers late.

use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use crate::ppu::context::PpuContext;

/// A Rust handler: reads its arguments from the context and writes its result there.
pub type Handler = fn(&mut PpuContext);
/// `void (*)(ppu_context*)`: a C handler that reads and writes the registers itself.
pub type CtxFn = unsafe extern "C" fn(*mut PpuContext);
/// The generic PPC adapter: r3..r10 in, r3 out.
pub type GenericFn = unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, u64, u64) -> u64;

/// Slots, a power of two. The firmware surface is about 1,300 NIDs, so probes stay short.
const CAP: usize = 8192;
/// The C table's cap on generic registrations (`HLE_NID_CAP`), kept for `ps3_hle_count`.
const GENERIC_CAP: u32 = 4096;

pub struct Slot {
    /// `1 << 32 | nid` once claimed, 0 while empty. Never cleared.
    key: AtomicU64,
    rust: AtomicPtr<c_void>,
    rust_name: AtomicPtr<c_char>,
    ctx: AtomicPtr<c_void>,
    ctx_name: AtomicPtr<c_char>,
    generic: AtomicPtr<c_void>,
    generic_name: AtomicPtr<c_char>,
    /// Holds a game override ([`Table::pin`]): later registrations leave the slot alone.
    pinned: AtomicBool,
}

/// What a NID resolves to. A Rust handler wins, then a C context handler, then a generic one
/// (the C searched its context table before the generic one).
pub enum Resolved {
    Rust(Handler, *const c_char),
    Ctx(CtxFn, *const c_char),
    Generic(GenericFn, *const c_char),
}

impl Slot {
    pub fn resolve(&self) -> Option<Resolved> {
        // Acquire pairs with the Release in `set`, so the name stored before is visible.
        let f = self.rust.load(Ordering::Acquire);
        if !f.is_null() {
            // SAFETY: only `set` stores here, and only `Handler`s.
            let f = unsafe { std::mem::transmute::<*mut c_void, Handler>(f) };
            return Some(Resolved::Rust(f, self.rust_name.load(Ordering::Relaxed)));
        }
        let f = self.ctx.load(Ordering::Acquire);
        if !f.is_null() {
            // SAFETY: only `set` stores here, and only `CtxFn`s.
            let f = unsafe { std::mem::transmute::<*mut c_void, CtxFn>(f) };
            return Some(Resolved::Ctx(f, self.ctx_name.load(Ordering::Relaxed)));
        }
        let f = self.generic.load(Ordering::Acquire);
        if f.is_null() {
            return None;
        }
        // SAFETY: only `set` stores here, and only `GenericFn`s.
        let f = unsafe { std::mem::transmute::<*mut c_void, GenericFn>(f) };
        Some(Resolved::Generic(
            f,
            self.generic_name.load(Ordering::Relaxed),
        ))
    }
}

pub struct Table {
    slots: [Slot; CAP],
    generic_count: AtomicU32,
    lock: Mutex<()>,
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY: Slot = Slot {
    key: AtomicU64::new(0),
    rust: AtomicPtr::new(std::ptr::null_mut()),
    rust_name: AtomicPtr::new(std::ptr::null_mut()),
    ctx: AtomicPtr::new(std::ptr::null_mut()),
    ctx_name: AtomicPtr::new(std::ptr::null_mut()),
    generic: AtomicPtr::new(std::ptr::null_mut()),
    generic_name: AtomicPtr::new(std::ptr::null_mut()),
    pinned: AtomicBool::new(false),
};

pub static TABLE: Table = Table::new();

const fn key(nid: u32) -> u64 {
    1 << 32 | nid as u64
}

const fn home(nid: u32) -> usize {
    (nid.wrapping_mul(2_654_435_761) >> 19) as usize & (CAP - 1)
}

/// Which handler of a slot a registration sets.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Rust,
    Ctx,
    Generic,
}

impl Table {
    #[allow(
        clippy::large_stack_frames,
        clippy::large_stack_arrays,
        reason = "only evaluated at compile time, for the static"
    )]
    pub const fn new() -> Self {
        Self {
            slots: [EMPTY; CAP],
            generic_count: AtomicU32::new(0),
            lock: Mutex::new(()),
        }
    }

    /// The slot of `nid`, if it was ever registered.
    #[inline]
    pub fn find(&self, nid: u32) -> Option<&Slot> {
        let k = key(nid);
        let h = home(nid);
        for i in 0..CAP {
            let s = &self.slots[(h + i) & (CAP - 1)];
            match s.key.load(Ordering::Acquire) {
                0 => return None,
                x if x == k => return Some(s),
                _ => {}
            }
        }
        None
    }

    /// Registers `f` for `nid`. The first handler of a kind stays (the C searched its arrays
    /// in registration order); a full table or a null `f` registers nothing.
    pub fn set(&self, kind: Kind, nid: u32, name: *const c_char, f: *mut c_void) -> bool {
        if f.is_null() {
            return false;
        }
        let _g = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        if kind == Kind::Generic {
            // Counted as the C counted its appends, duplicates included, up to its cap.
            if self.generic_count.load(Ordering::Relaxed) >= GENERIC_CAP {
                return false;
            }
            self.generic_count.fetch_add(1, Ordering::Relaxed);
        }
        let k = key(nid);
        let h = home(nid);
        for i in 0..CAP {
            let s = &self.slots[(h + i) & (CAP - 1)];
            let cur = s.key.load(Ordering::Relaxed);
            if cur != 0 && cur != k {
                continue;
            }
            if s.pinned.load(Ordering::Relaxed) {
                if cur == 0 {
                    s.key.store(k, Ordering::Release);
                }
                return true;
            }
            let (fp, np) = match kind {
                Kind::Rust => (&s.rust, &s.rust_name),
                Kind::Ctx => (&s.ctx, &s.ctx_name),
                Kind::Generic => (&s.generic, &s.generic_name),
            };
            if fp.load(Ordering::Relaxed).is_null() {
                np.store(name.cast_mut(), Ordering::Relaxed);
                fp.store(f, Ordering::Release);
            }
            if cur == 0 {
                s.key.store(k, Ordering::Release);
            }
            return true;
        }
        false
    }

    /// Makes `f` the handler of `nid` for good: it replaces a Rust or C handler already there,
    /// and registrations after this one leave the slot alone. Game overrides only
    /// ([`super::overrides`]), applied once at load, so the dispatch path reads the slot as
    /// before.
    pub fn pin(&self, nid: u32, name: *const c_char, f: CtxFn) -> bool {
        let _g = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        let k = key(nid);
        let h = home(nid);
        for i in 0..CAP {
            let s = &self.slots[(h + i) & (CAP - 1)];
            let cur = s.key.load(Ordering::Relaxed);
            if cur != 0 && cur != k {
                continue;
            }
            s.ctx_name.store(name.cast_mut(), Ordering::Relaxed);
            s.ctx.store(f as *mut c_void, Ordering::Release);
            s.rust.store(std::ptr::null_mut(), Ordering::Release);
            s.pinned.store(true, Ordering::Relaxed);
            if cur == 0 {
                s.key.store(k, Ordering::Release);
            }
            return true;
        }
        false
    }

    pub fn generic_count(&self) -> u32 {
        self.generic_count.load(Ordering::Relaxed)
    }
}
