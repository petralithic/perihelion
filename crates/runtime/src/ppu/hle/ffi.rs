//! The C names of the dispatcher (`runtime/ppu/ppu_hle.cpp` before the port).
//!
//! Lifted code calls `ps3_hle_call`; the boot code calls `ppu_hle_init`; C libraries register with
//! `ps3_hle_register` and `ps3_hle_register_ctx`. Nothing here panics (a panic in a Rust
//! handler aborts at the `extern "C"` boundary).

use std::ffi::{c_char, c_int, c_void};

use super::table::{CtxFn, Kind, TABLE};
use crate::ppu::context::PpuContext;

/// `void ps3_hle_register(uint32_t nid, const char* name, void* handler)`: a generic handler
/// (`uint64_t fn(uint64_t r3, ..., uint64_t r10)`). The first one registered for a NID stays.
#[unsafe(no_mangle)]
pub extern "C" fn ps3_hle_register(nid: u32, name: *const c_char, handler: *mut c_void) {
    let name = if name.is_null() { c"?".as_ptr() } else { name };
    TABLE.set(Kind::Generic, nid, name, handler);
}

/// `void ps3_hle_register_ctx(uint32_t nid, const char* name, void (*fn)(ppu_context*))`: a
/// handler that reads and writes the registers itself; it wins over a generic one.
#[unsafe(no_mangle)]
pub extern "C" fn ps3_hle_register_ctx(nid: u32, name: *const c_char, f: Option<CtxFn>) {
    if let Some(f) = f {
        let name = if name.is_null() { c"?".as_ptr() } else { name };
        TABLE.set(Kind::Ctx, nid, name, f as *mut c_void);
    }
}

/// `void ps3_hle_override(uint32_t nid, const char* name, void (*fn)(ppu_context*))`: a game's
/// own handler for one of its imports, which wins over the library's, Rust or C. Resolved at
/// the start of guest execution; an override of a NID the game does not import, or a second
/// one of a NID, stops the start-up (see [`super::overrides`]). `name` must live for good.
#[unsafe(no_mangle)]
pub extern "C" fn ps3_hle_override(nid: u32, name: *const c_char, f: Option<CtxFn>) {
    if let Some(f) = f {
        let name = if name.is_null() { c"?".as_ptr() } else { name };
        super::overrides::add(nid, name, f);
    }
}

/// `uint32_t ps3_hle_count(void)`: generic registrations so far.
#[unsafe(no_mangle)]
pub extern "C" fn ps3_hle_count() -> u32 {
    TABLE.generic_count()
}

/// `int ps3_hle_has(uint32_t nid)`: 1 if a handler serves `nid`.
#[unsafe(no_mangle)]
pub extern "C" fn ps3_hle_has(nid: u32) -> c_int {
    c_int::from(super::has(nid))
}

/// `void ppu_hle_init(void)`: registers every handler; boot calls it once.
#[unsafe(no_mangle)]
pub extern "C" fn ppu_hle_init() {
    super::init();
}

/// `void ps3_hle_call(uint32_t nid, ppu_context* ctx)`: dispatches one import.
///
/// # Safety
///
/// `ctx` is the calling thread's live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ps3_hle_call(nid: u32, ctx: *mut PpuContext) {
    // SAFETY: the caller's contract.
    unsafe { super::call(nid, ctx) }
}
