//! The C side of [`super::arena`], for a game's guest arena. Nothing here panics.

use std::ffi::c_int;

use super::arena;

/// `uint8_t* vm_arena_reserve(int shared)`: the 4 GiB guest arena, aligned to 4 GiB, readable,
/// writable and backed lazily, or null. `shared` makes it one the fastmem view can map again on
/// Linux (a memfd); Darwin ignores it.
#[unsafe(no_mangle)]
pub extern "C" fn vm_arena_reserve(shared: c_int) -> *mut u8 {
    arena::reserve(shared != 0)
}

/// `uint8_t* vm_arena_view_base(void)`: the fastmem view (`super::view`), or null. A
/// host that write-protects guest pages protects the same offsets here too.
#[unsafe(no_mangle)]
pub extern "C" fn vm_arena_view_base() -> *mut u8 {
    arena::view_base()
}
