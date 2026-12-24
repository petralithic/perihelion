//! Lifted system modules (PRX): the module's relocated image goes into guest memory, its lifted
//! functions into the dispatcher, and its exports into a table the firmware-import dispatcher
//! asks before its own handlers (`runtime/prx/prx_loader.c`).
//!
//! The dispatcher asks on every import call, and most answers are no, so the table is hashed:
//! the C walked all its exports each time.

use std::sync::atomic::{AtomicU64, Ordering};

/// Slots; a power of two. libsre, the largest module, has 490 exports.
const SLOTS: usize = 4096;

/// NID to guest address, open-addressed. A slot is `nid << 32 | address`, 0 when empty.
struct Exports([AtomicU64; SLOTS]);

impl Exports {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; SLOTS])
    }

    /// The slots `nid` may be in, in order. NIDs are SHA-1 bits, so the low ones will do.
    fn probe(&self, nid: u32) -> impl Iterator<Item = &AtomicU64> {
        let first = nid as usize;
        (0..SLOTS).map(move |i| &self.0[(first + i) % SLOTS])
    }

    /// Publishes an export; the last module to export a NID wins, as in the PS3's link order.
    /// False when the table is full.
    fn publish(&self, nid: u32, address: u32) -> bool {
        let entry = u64::from(nid) << 32 | u64::from(address);
        for slot in self.probe(nid) {
            // Relaxed: modules load on the main thread before any guest thread starts, and an
            // entry is one word.
            let held = slot.load(Ordering::Relaxed);
            if held == 0 || (held >> 32) as u32 == nid {
                slot.store(entry, Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    /// The address exported as `nid`, 0 when none is.
    fn find(&self, nid: u32) -> u32 {
        for slot in self.probe(nid) {
            let held = slot.load(Ordering::Relaxed);
            if held == 0 {
                return 0;
            }
            if (held >> 32) as u32 == nid {
                return held as u32;
            }
        }
        0
    }

    fn count(&self) -> usize {
        self.0
            .iter()
            .filter(|s| s.load(Ordering::Relaxed) != 0)
            .count()
    }
}

static EXPORTS: Exports = Exports::new();

/// The guest address (a function descriptor, or data) a loaded module exports as `nid`; 0 when
/// none does.
#[must_use]
pub fn export(nid: u32) -> u32 {
    EXPORTS.find(nid)
}

pub mod ffi {
    //! The C side: the generated module file fills these in, and the game's start-up code loads
    //! it. Nothing here panics.

    use super::{EXPORTS, SLOTS};
    use std::ffi::{CStr, c_char, c_int, c_void};

    type Lifted = unsafe extern "C" fn(*mut c_void);

    /// `prx_func_entry`: a lifted function and its guest address, load base included.
    #[repr(C)]
    pub struct Func {
        addr: u64,
        func: Option<Lifted>,
        name: *const c_char,
    }

    /// `prx_export`: a NID and the address it names, from the module's start.
    #[repr(C)]
    pub struct Export {
        nid: u32,
        vaddr: u32,
    }

    /// `prx_module` (`runtime/prx/prx_loader.h`).
    #[repr(C)]
    pub struct Module {
        name: *const c_char,
        base: u32,
        image: *const u8,
        image_size: u32,
        funcs: *const Func,
        func_count: u64,
        exports: *const Export,
        export_count: u32,
    }

    /// `prx_load_result`.
    #[repr(C)]
    #[derive(Default)]
    pub struct Loaded {
        ok: c_int,
        funcs_registered: u32,
        base: u32,
        image_size: u32,
    }

    /// `n` entries at `p`, none when `p` is null.
    ///
    /// # Safety
    /// A `p` that isn't null points at `n` entries that live and stay unwritten for `'a`.
    unsafe fn entries<'a, T>(p: *const T, n: usize) -> &'a [T] {
        if p.is_null() {
            return &[];
        }
        // SAFETY: the caller's contract.
        unsafe { std::slice::from_raw_parts(p, n) }
    }

    /// `prx_load_result prx_load_module(const prx_module* m, prx_register_fn reg)`: places the
    /// image, registers its functions through `reg` and publishes its exports. Call it once
    /// guest memory exists and before any guest thread runs.
    ///
    /// # Safety
    /// `m` is null or a module whose tables hold what their counts say, and guest memory is
    /// mapped and writable from its base for the image's size.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn prx_load_module(
        m: *const Module,
        reg: Option<unsafe extern "C" fn(u32, Lifted)>,
    ) -> Loaded {
        // SAFETY: the caller's contract, here and below.
        let Some(m) = (unsafe { m.as_ref() }) else {
            eprintln!("[prx] load failed: no module");
            return Loaded::default();
        };
        let memory = crate::vm::base();
        if m.image.is_null() || m.image_size == 0 || memory.is_null() {
            eprintln!("[prx] load failed: empty module, or no guest memory yet");
            return Loaded::default();
        }
        // SAFETY: the image is `image_size` bytes and guest memory is mapped there for as many;
        // one is the program's own data and the other the guest's, so they don't overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                m.image,
                memory.add(m.base as usize),
                m.image_size as usize,
            );
        }
        let mut funcs_registered = 0;
        if let Some(reg) = reg {
            // SAFETY: as above.
            for f in unsafe { entries(m.funcs, m.func_count as usize) } {
                if let Some(func) = f.func {
                    // SAFETY: the registrar takes any guest address and lifted function.
                    unsafe { reg(f.addr as u32, func) };
                    funcs_registered += 1;
                }
            }
        }
        // SAFETY: as above.
        let exports = unsafe { entries(m.exports, m.export_count as usize) };
        for e in exports.iter().filter(|e| e.nid != 0) {
            if !EXPORTS.publish(e.nid, m.base.wrapping_add(e.vaddr)) {
                eprintln!(
                    "[prx] more than {SLOTS} exports, dropping NID 0x{:08X}",
                    e.nid
                );
            }
        }
        let name = if m.name.is_null() {
            c"?"
        } else {
            // SAFETY: a NUL-terminated name.
            unsafe { CStr::from_ptr(m.name) }
        };
        eprintln!(
            "[prx] loaded {} base=0x{:08X} size=0x{:X} funcs={funcs_registered}/{} exports={}",
            name.to_string_lossy(),
            m.base,
            m.image_size,
            m.func_count,
            exports.len()
        );
        Loaded {
            ok: 1,
            funcs_registered,
            base: m.base,
            image_size: m.image_size,
        }
    }

    /// `uint32_t prx_export_registry_count(void)`.
    #[unsafe(no_mangle)]
    pub extern "C" fn prx_export_registry_count() -> u32 {
        EXPORTS.count() as u32
    }

    const _: () = {
        assert!(size_of::<Loaded>() == 16);
        #[cfg(target_pointer_width = "64")]
        assert!(size_of::<Module>() == 64 && size_of::<Func>() == 24 && size_of::<Export>() == 8);
    };
}

#[cfg(test)]
mod tests {
    use super::{Exports, SLOTS};

    #[test]
    fn colliding_nids_are_found_apart_and_the_last_export_wins() {
        let t = Box::new(Exports::new());
        let n = SLOTS as u32;
        // All three start at slot 5; the first and the last slot wrap round.
        for (nid, at) in [
            (5, 0x10),
            (5 + n, 0x20),
            (5 + 2 * n, 0x30),
            (n - 1, 0x40),
            (2 * n - 1, 0x50),
        ] {
            assert!(t.publish(nid, at));
        }
        assert_eq!(
            [5, 5 + n, 5 + 2 * n, n - 1, 2 * n - 1].map(|k| t.find(k)),
            [0x10, 0x20, 0x30, 0x40, 0x50]
        );
        assert_eq!([6, 5 + 3 * n, 0].map(|k| t.find(k)), [0; 3]);
        assert!(t.publish(5 + n, 0x99));
        assert_eq!(
            (t.find(5 + n), t.find(5 + 2 * n), t.count()),
            (0x99, 0x30, 5)
        );
    }

    #[test]
    fn a_full_table_refuses_more_and_still_answers() {
        let t = Box::new(Exports::new());
        for nid in 1..=SLOTS as u32 {
            assert!(t.publish(nid, nid));
        }
        assert!(!t.publish(0x8000_0000, 1));
        assert!(t.publish(7, 8));
        assert_eq!((t.find(7), t.find(0x8000_0000)), (8, 0));
    }
}
