//! The console stand-in that lifted code runs on, one module per system service.

// On Android, std's thread_local! expands a `const { .. }` initializer in a form clippy reads as
// non-const, so the lint fires on every thread-local that already is const.
#![cfg_attr(
    target_os = "android",
    allow(
        clippy::missing_const_for_thread_local,
        reason = "false positive on the Android thread_local! expansion"
    )
)]

// Native hosts are 64-bit: guest memory is a 4 GiB arena inside a 64-bit address space, and
// the C structs it shares (menu context, rows, SDL events, trophies) are size-checked for that
// layout. The one 32-bit host is WebAssembly (wasm32), where the guest space is the linear
// memory itself and the shared structs take the same `repr(C)` layout as the C compiler gives
// them; their size checks are for 64-bit hosts.
#[cfg(not(any(target_pointer_width = "64", target_family = "wasm")))]
compile_error!("perihelion-runtime builds for 64-bit hosts (arm64-v8a, x86_64) and wasm32 only");

// Linked for the C library functions it exports; nothing here calls it.
#[cfg(windows)]
use perihelion_fast_libc as _;

pub mod audio;
pub mod clock;
pub mod cpu;
pub mod ds_plus;
pub mod ds_trigger;
pub mod durable;
pub mod env;
pub mod fps_hud;
pub mod ftrace;
pub mod haptics;
pub mod hle;
pub mod hold;
pub mod host_cheats;
pub mod host_defaults;
pub mod host_draw;
pub mod host_font;
pub mod host_input;
pub mod host_options;
pub mod host_overlays;
pub mod host_present;
pub mod host_rows;
pub mod host_saves;
pub mod host_sheet;
pub mod host_trophies;
pub mod host_ui;
pub mod jump;
pub mod libs;
pub mod local_time;
pub mod lv2;
pub mod mouse_capture;
pub mod msg_dialog;
pub mod pad;
mod parking;
pub mod photo;
pub mod platform;
pub mod pool;
pub mod ppu;
pub mod prewarm;
pub mod pump;
pub mod release;
pub mod rsx;
pub mod saves_page;
pub mod screen;
pub mod sdl3;
pub mod spu;
pub mod spurs;
pub mod thread;
pub mod timeline;
pub mod touch;
pub mod tprof;
pub mod trackpad;
pub mod vm;
pub mod window;
pub mod world;
