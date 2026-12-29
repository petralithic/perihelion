//! Host functions that stand in for SPU programs, by the program's entry point.
//!
//! A port registers one at start-up for an SPU image it has written by hand;
//! `sys_spu_thread_group_start` (`lv2/spu_group.rs`) then runs it on a host thread in place of the
//! image. The C interface is `include/ps3emu/spu_fallback.h`.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{PoisonError, RwLock};

/// `spu_ppu_fallback_fn`: thread id, address and size of its arguments, and the pointer it was
/// registered with; the result is the SPU thread's exit status.
pub type Handler = unsafe extern "C" fn(tid: u32, args: u32, size: u32, user: *mut c_void) -> i32;

/// A handler and the pointer it gets.
#[derive(Clone, Copy)]
pub struct Fallback {
    pub run: Handler,
    pub user: *mut c_void,
}

// SAFETY: `user` is the port's, only ever handed back to its handler. Registering it for a handler
// that runs on another thread is the port saying it may go there.
unsafe impl Send for Fallback {}
// SAFETY: as above.
unsafe impl Sync for Fallback {}

/// The registered handlers. Starting a group looks one up while a loading thread may add
/// others, so a handler and its pointer are always read together.
pub struct Registry(RwLock<BTreeMap<u32, Fallback>>);

impl Registry {
    const fn new() -> Self {
        Self(RwLock::new(BTreeMap::new()))
    }

    /// Adds `f` for `entry`, in place of any other.
    pub fn register(&self, entry: u32, f: Fallback) {
        self.0
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(entry, f);
    }

    /// True if there was one to remove.
    pub fn unregister(&self, entry: u32) -> bool {
        self.0
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&entry)
            .is_some()
    }

    #[must_use]
    pub fn find(&self, entry: u32) -> Option<Fallback> {
        self.0
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&entry)
            .copied()
    }
}

pub static FALLBACKS: Registry = Registry::new();

pub mod ffi {
    use super::{FALLBACKS, Fallback, Handler};
    use std::ffi::{c_int, c_void};

    /// `int spu_register_ppu_fallback(uint32_t, spu_ppu_fallback_fn, void*)`: 0. A null handler
    /// unregisters, with that call's result.
    #[unsafe(no_mangle)]
    pub extern "C" fn spu_register_ppu_fallback(
        entry: u32,
        run: Option<Handler>,
        user: *mut c_void,
    ) -> c_int {
        let Some(run) = run else {
            return spu_unregister_ppu_fallback(entry);
        };
        FALLBACKS.register(entry, Fallback { run, user });
        0
    }

    /// `int spu_unregister_ppu_fallback(uint32_t)`: 1 if there was one, else 0.
    #[unsafe(no_mangle)]
    pub extern "C" fn spu_unregister_ppu_fallback(entry: u32) -> c_int {
        c_int::from(FALLBACKS.unregister(entry))
    }

    /// `spu_ppu_fallback_fn spu_lookup_ppu_fallback(uint32_t, void** user)`: null for none.
    ///
    /// # Safety
    /// `user` is null or writable.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn spu_lookup_ppu_fallback(
        entry: u32,
        user: *mut *mut c_void,
    ) -> Option<Handler> {
        let f = FALLBACKS.find(entry);
        // SAFETY: the caller's contract.
        if let Some(out) = unsafe { user.as_mut() } {
            *out = f.map_or(std::ptr::null_mut(), |f| f.user);
        }
        f.map(|f| f.run)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    unsafe extern "C" fn one(_: u32, _: u32, _: u32, _: *mut c_void) -> i32 {
        1
    }
    unsafe extern "C" fn two(_: u32, _: u32, _: u32, _: *mut c_void) -> i32 {
        2
    }

    fn with(run: Handler, user: usize) -> Fallback {
        let user = std::ptr::without_provenance_mut(user);
        Fallback { run, user }
    }

    fn call(r: &Registry, entry: u32) -> Option<(i32, usize)> {
        // SAFETY: the handlers above touch nothing.
        r.find(entry)
            .map(|f| (unsafe { (f.run)(0, 0, 0, f.user) }, f.user.addr()))
    }

    #[test]
    fn the_last_handler_registered_for_an_entry_wins() {
        let r = Registry::new();
        assert_eq!(call(&r, 0x28F0), None);
        r.register(0x28F0, with(one, 10));
        r.register(0x28F0, with(two, 20));
        assert_eq!(call(&r, 0x28F0), Some((2, 20)));
        assert!(r.unregister(0x28F0));
        assert!(!r.unregister(0x28F0));
        assert_eq!(call(&r, 0x28F0), None);
    }

    /// The table had 64 places, and a port with more programs lost the rest.
    #[test]
    fn there_is_room_for_every_program() {
        let r = Registry::new();
        for i in 0..200u32 {
            r.register(i * 0x80, with(one, i as usize));
        }
        for i in 0..200u32 {
            assert_eq!(call(&r, i * 0x80), Some((1, i as usize)));
        }
    }

    /// The table had no lock: a lookup during a replacement could pair one handler with the
    /// other's pointer.
    #[test]
    fn a_handler_is_never_paired_with_anothers_pointer() {
        let r = Registry::new();
        let done = AtomicBool::new(false);
        r.register(0x80, with(one, 1));
        std::thread::scope(|s| {
            s.spawn(|| {
                for _ in 0..50_000 {
                    r.register(0x80, with(two, 2));
                    r.register(0x80, with(one, 1));
                }
                done.store(true, Ordering::Release);
            });
            while !done.load(Ordering::Acquire) {
                let (rc, user) = call(&r, 0x80).expect("registered throughout");
                assert_eq!(usize::try_from(rc), Ok(user));
            }
        });
    }
}
