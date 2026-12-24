//! Fast forms of leaf imports, tried before `ps3_hle_call`'s full dispatch.
//!
//! An import that runs no guest code, leaves r2 alone and does not block (an uncontended
//! `sys_lwmutex_lock`, any `sys_lwmutex_unlock`) can register a fast form beside its full
//! handler. `ps3_hle_call` tries it first and skips its guard and bookkeeping (the TOC save,
//! the GCM pump, the profiler breadcrumb, the in-flight table) when it finishes; a fast form
//! returns 0 to take the full call instead (a lock that has to wait, say). From upstream
//! ps3recomp 9a3fbffd, with #805's fix that the fast path still writes the caller's TOC slot
//! (MIT, see CREDITS.md). The table was ported from `runtime/ppu/ppu_hle.cpp`, whose dispatch
//! had stopped calling it.
//!
//! `PS3_HLE_FAST=0` turns the fast forms off: every import then takes the full dispatch, as
//! before this port.

use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU32, Ordering};
use std::sync::{Mutex, PoisonError};

/// A fast form: `int fn(ppu_context*)`, 1 if it finished the call, 0 to take the full one.
pub type FastFn = unsafe extern "C" fn(*mut c_void) -> c_int;

/// Table size (a power of two); the C table had the same.
const N: usize = 64;

struct Entry {
    nid: AtomicU32,
    /// The function, null while the entry is unused. Release-published after `nid`.
    f: AtomicPtr<c_void>,
}

static TABLE: [Entry; N] = [const {
    Entry {
        nid: AtomicU32::new(0),
        f: AtomicPtr::new(std::ptr::null_mut()),
    }
}; N];
/// Serialises registrations; lookups don't take it.
static REGISTER: Mutex<()> = Mutex::new(());

const fn home(nid: u32) -> usize {
    (nid.wrapping_mul(2_654_435_761) >> 26) as usize
}

fn probe(nid: u32) -> impl Iterator<Item = &'static Entry> {
    let h = home(nid);
    (0..N).map(move |i| &TABLE[(h + i) & (N - 1)])
}

/// Registers (or replaces) the fast form of `nid`. False if the table is full.
pub fn register(nid: u32, f: FastFn) -> bool {
    let _g = REGISTER.lock().unwrap_or_else(PoisonError::into_inner);
    for e in probe(nid) {
        let cur = e.f.load(Ordering::Relaxed);
        if cur.is_null() || e.nid.load(Ordering::Relaxed) == nid {
            e.nid.store(nid, Ordering::Relaxed);
            // Release: a lookup that sees the function sees its nid.
            e.f.store(f as *mut c_void, Ordering::Release);
            return true;
        }
    }
    false
}

/// The fast form of `nid`, if one is registered and fast forms are on.
#[must_use]
pub fn lookup(nid: u32) -> Option<FastFn> {
    if !enabled() {
        return None;
    }
    for e in probe(nid) {
        // Acquire pairs with register's Release.
        let f = e.f.load(Ordering::Acquire);
        if f.is_null() {
            return None;
        }
        if e.nid.load(Ordering::Relaxed) == nid {
            // SAFETY: only `register` stores here, and only `FastFn`s.
            return Some(unsafe { std::mem::transmute::<*mut c_void, FastFn>(f) });
        }
    }
    None
}

/// `PS3_HLE_FAST` read once: anything starting with `0` turns the fast forms off.
fn enabled() -> bool {
    // 0 unread, 1 on, 2 off. Relaxed: every thread computes the same answer.
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var_os("PS3_HLE_FAST")
                .is_none_or(|v| v.as_encoded_bytes().first() != Some(&b'0'));
            ON.store(if on { 1 } else { 2 }, Ordering::Relaxed);
            on
        }
    }
}

pub mod ffi {
    //! The C side (`runtime/ppu/ppu_hle.cpp`, `runtime/ppu/ppu_sysprx.cpp`). Nothing here
    //! panics.
    use super::{FastFn, lookup, register};

    /// `void ps3_hle_register_fast(uint32_t nid, int (*fn)(ppu_context*))`: registers a fast
    /// form beside `nid`'s full handler, at init, before guest threads run. A null `fn` or a
    /// full table registers nothing.
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_hle_register_fast(nid: u32, f: Option<FastFn>) {
        if let Some(f) = f {
            let _ = register(nid, f);
        }
    }

    /// `int (*ph_hle_fast(uint32_t nid))(ppu_context*)`: `nid`'s fast form, or null.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_hle_fast(nid: u32) -> Option<FastFn> {
        lookup(nid)
    }
}

#[cfg(test)]
mod tests {
    use super::{N, home, lookup, register};
    use std::ffi::{c_int, c_void};

    unsafe extern "C" fn one(_: *mut c_void) -> c_int {
        1
    }
    unsafe extern "C" fn two(_: *mut c_void) -> c_int {
        2
    }

    #[test]
    fn hashes_as_the_c_table_did() {
        // ppu_hle.cpp: (nid * 2654435761u) >> 26, 32-bit wrap.
        for nid in [0x1573_DC3F_u32, 0xC347_6D0C, 1, u32::MAX] {
            assert_eq!(home(nid), (nid.wrapping_mul(2_654_435_761) >> 26) as usize);
            assert!(home(nid) < N);
        }
    }

    #[test]
    fn registers_finds_and_replaces() {
        assert!(lookup(0xA000_0001).is_none());
        assert!(register(0xA000_0001, one));
        let f = lookup(0xA000_0001).unwrap();
        // SAFETY: the test's own function.
        assert_eq!(unsafe { f(std::ptr::null_mut()) }, 1);
        assert!(register(0xA000_0001, two));
        let f = lookup(0xA000_0001).unwrap();
        // SAFETY: as above.
        assert_eq!(unsafe { f(std::ptr::null_mut()) }, 2);
        assert!(lookup(0xA000_0002).is_none());
    }

    #[test]
    fn colliding_nids_probe_past_each_other() {
        // Two nids with the same home slot.
        let a = 0xB000_0000_u32;
        let b = (a + 1..=u32::MAX).find(|&n| home(n) == home(a)).unwrap();
        assert!(register(a, one));
        assert!(register(b, two));
        // SAFETY: the test's own functions.
        unsafe {
            assert_eq!(lookup(a).unwrap()(std::ptr::null_mut()), 1);
            assert_eq!(lookup(b).unwrap()(std::ptr::null_mut()), 2);
        }
    }
}
