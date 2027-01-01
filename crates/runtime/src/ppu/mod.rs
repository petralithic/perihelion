//! The Cell PPU's side of the runtime: guest memory as lifted PPU code sees it.

// Not in WebAssembly: there the guest space is the linear memory, with no arena to reserve
// and no second view.
#[cfg(all(unix, not(target_family = "wasm")))]
pub mod arena;
pub mod context;
pub mod dispatch;
pub mod dump;
pub mod fastmem;
#[cfg(all(unix, not(target_family = "wasm")))]
pub mod ffi;
pub mod fs;
pub mod hle;
pub mod hle_fast;
pub mod image;
pub mod memory;
pub mod prx;
pub(crate) mod reserve;
pub mod start;
pub mod sysprx;
pub mod touched;
#[cfg(all(
    target_arch = "aarch64",
    any(target_vendor = "apple", target_os = "linux", target_os = "android")
))]
pub mod view;
