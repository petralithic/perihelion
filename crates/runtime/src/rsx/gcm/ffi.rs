//! What the draw engine, the Vulkan backend and a port's display clock call. Nothing here panics.

use std::ffi::c_int;
use std::sync::OnceLock;
use std::sync::atomic::Ordering::Relaxed;

use super::displays::Info;
use super::pump::{FLIP, VBLANK, wake};
use super::{DISPLAYS, FLIPS, HANDLERS, MAP, PUMP, RING, USER};
use crate::lv2::cell::env_num;
use c::{rsx_draw_engine_enabled, rsx_draw_engine_note_flip, rsx_draw_engine_set_display_buffer};

#[cfg(not(test))]
mod c {
    use std::ffi::{c_int, c_void};
    use std::sync::atomic::{AtomicPtr, Ordering};

    unsafe extern "C" {
        // The draw engine.
        pub safe fn rsx_draw_engine_enabled() -> c_int;
        pub safe fn rsx_draw_engine_set_display_buffer(
            id: u32,
            location: u32,
            offset: u32,
            pitch: u32,
            width: u32,
            height: u32,
        );
        pub safe fn rsx_draw_engine_note_flip(id: u32);
        /// Called after every SPU transfer (`spu_channels.c`), null for none.
        static g_spu_put_hook: AtomicPtr<c_void>;
    }

    /// A title that builds its commands on an SPU tells libgcm nothing of them, so the transfers
    /// are all there is to go by.
    pub fn watch_spu_puts() {
        let hook: extern "C" fn(u32, u32) = super::super::spu_put;
        // SAFETY: the static lives for good, and its readers take a function of this type.
        unsafe { g_spu_put_hook.store(hook as *mut c_void, Ordering::Release) };
    }
}
#[cfg(not(test))]
pub use c::watch_spu_puts;

/// `u32 cellGcmResolveLocated(int local, u32 offset)`: the guest address of an RSX offset.
#[unsafe(no_mangle)]
pub extern "C" fn cellGcmResolveLocated(local: c_int, offset: u32) -> u32 {
    MAP.resolve(local != 0, offset)
}

/// `u32 cellGcmResolveIO(u32 offset)`: 0 when main memory has nothing there.
#[unsafe(no_mangle)]
pub extern "C" fn cellGcmResolveIO(offset: u32) -> u32 {
    MAP.resolve_io(offset).unwrap_or(0)
}

/// A driver user command: the pump calls the user handler with it.
pub fn queue_user_command(command: u32) {
    USER.post(command);
    super::pump::wake();
}

/// `GCM_SET_USER_COMMAND`: the lv2 driver's interrupt, and the title's handler if it set one.
pub fn user_command(command: u32) {
    crate::rsx::sys_rsx::rsx_raise_user_cmd(command);
    if HANDLERS.user.get(false) != 0 {
        queue_user_command(command);
    }
}

/// The flip now names this buffer. The draw engine only learns one by itself from method 0xE944, so
/// it is told.
pub fn show_display(id: u32) {
    DISPLAYS.current.store(id, Relaxed);
    if rsx_draw_engine_enabled() != 0 {
        rsx_draw_engine_note_flip(id);
    }
}

/// Registers display buffer `id` here and with the draw engine, which has no scanout to present
/// otherwise. False for one there is none of.
pub fn set_display_buffer(id: u32, d: Info) -> bool {
    println!(
        "[cellGcmSys] SetDisplayBuffer(id={id}, offset=0x{:X}, pitch={}, {}x{})",
        d.offset, d.pitch, d.width, d.height
    );
    let ok = DISPLAYS.register(id, d);
    if ok && rsx_draw_engine_enabled() != 0 {
        rsx_draw_engine_set_display_buffer(id, 0, d.offset, d.pitch, d.width, d.height);
    }
    ok
}

/// `void cellGcm_replay_display_buffers_to_engine(void)`: the buffers registered so far, for a
/// draw engine that starts after the title. Without them it presents whatever is bound.
#[unsafe(no_mangle)]
pub extern "C" fn cellGcm_replay_display_buffers_to_engine() {
    for (id, d) in DISPLAYS.each() {
        rsx_draw_engine_set_display_buffer(id, 0, d.offset, d.pitch, d.width, d.height);
    }
}

/// `int cellGcm_display_buffer_info(u32 id, u32* offset, u32* pitch, u32* width, u32* height)`:
/// 0, and nothing written, for a buffer the title has not registered.
///
/// # Safety
///
/// The four pointers are valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cellGcm_display_buffer_info(
    id: u32,
    offset: *mut u32,
    pitch: *mut u32,
    width: *mut u32,
    height: *mut u32,
) -> c_int {
    let Some(d) = DISPLAYS.get(id) else { return 0 };
    // SAFETY: the caller's contract.
    unsafe {
        offset.write(d.offset);
        pitch.write(d.pitch);
        width.write(d.width);
        height.write(d.height);
    }
    1
}

/// `u32 cellGcmGetCurrentDisplayBufferId(void)`: the draw engine's, not the firmware's of that name.
#[unsafe(no_mangle)]
pub extern "C" fn cellGcmGetCurrentDisplayBufferId() -> u32 {
    DISPLAYS.current.load(Relaxed)
}

/// `void cellGcmTickVBlank(void)`: a beat of the display. Posts only; no guest code runs here.
#[unsafe(no_mangle)]
pub extern "C" fn cellGcmTickVBlank() {
    PUMP.vblanks.fetch_add(1, Relaxed);
    PUMP.post(VBLANK);
    wake();
}

/// `void cellGcmTickFlip(void)`: a beat that may complete a flip, for a port that keeps its vblanks
/// apart ([`super::flips::Flips::beat`]).
#[unsafe(no_mangle)]
pub extern "C" fn cellGcmTickFlip() {
    if FLIPS.beat(RING.markers.executed()) {
        PUMP.post(FLIP);
        wake();
        crate::timeline::event(b'T', DISPLAYS.current.load(Relaxed), 0);
    }
}

/// `void cellGcm_request_tick(void)`: both beats in one.
///
/// `GCM_FLIP_NEEDS_FIFO=1` completes the last flip whenever the walker has read up to `put`, and
/// none before.
#[unsafe(no_mangle)]
pub extern "C" fn cellGcm_request_tick() {
    static NEEDS_FIFO: OnceLock<u32> = OnceLock::new();
    PUMP.vblanks.fetch_add(1, Relaxed);
    let flip = if env_num(&NEEDS_FIFO, "GCM_FLIP_NEEDS_FIFO") == 0 {
        FLIPS.beat(RING.markers.executed())
    } else {
        let caught_up = super::kick::caught_up(false);
        if caught_up {
            FLIPS.complete_last();
        }
        caught_up
    };
    PUMP.post(if flip { VBLANK | FLIP } else { VBLANK });
    wake();
}

/// `u32 cellGcm_flip_request_count(void)`: a frame boundary for the present loop. Presenting only
/// when it moves keeps half-drained frames off the screen.
#[unsafe(no_mangle)]
pub extern "C" fn cellGcm_flip_request_count() -> u32 {
    FLIPS.count()
}

/// `int cellGcm_take_flip_pending(void)`: 1 once for each flip, to be presented before the walker
/// goes on.
#[unsafe(no_mangle)]
pub extern "C" fn cellGcm_take_flip_pending() -> c_int {
    c_int::from(FLIPS.take_unpresented())
}

/// No draw engine.
#[cfg(test)]
mod c {
    pub const fn rsx_draw_engine_enabled() -> i32 {
        0
    }
    pub const fn rsx_draw_engine_set_display_buffer(
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
    ) {
    }
    pub const fn rsx_draw_engine_note_flip(_: u32) {}
}
