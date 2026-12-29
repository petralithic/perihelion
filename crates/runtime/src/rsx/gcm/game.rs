//! The [`World`] the 2D and copy engines work on in a game: guest memory and the draw engine.

use std::ffi::c_int;

use super::MAP;
use super::transfer::{Area, Rect, World};
use crate::rsx::tiling::LOCATION_MAIN;

unsafe extern "C" {
    // The draw engine, `rsx_draw_engine.h`.
    safe fn rsx_draw_engine_enabled() -> c_int;
    safe fn rsx_draw_engine_blit_pitched(
        src_loc: u32,
        src_off: u32,
        src_pitch: u32,
        sx: u32,
        sy: u32,
        sw: u32,
        sh: u32,
        dst_loc: u32,
        dst_off: u32,
        dst_pitch: u32,
        dx: u32,
        dy: u32,
        dw: u32,
        dh: u32,
    ) -> c_int;
    safe fn rsx_draw_engine_guest_read(location: u32, offset: u32, pitch: u32, w: u32, h: u32);
    safe fn rsx_draw_engine_guest_wrote(location: u32, offset: u32, pitch: u32, w: u32, h: u32);
    safe fn rsx_draw_engine_sync_range(location: u32, offset: u32, bytes: u32) -> c_int;
}

pub struct Game;

impl World for Game {
    fn ea(&self, location: u32, offset: u32) -> u32 {
        MAP.resolve(location != LOCATION_MAIN, offset)
    }

    fn host(&self, ea: u32, len: u32) -> Option<*mut u8> {
        let size = match crate::vm::size() {
            0 => 1 << 32,
            n => u64::from(n),
        };
        if len == 0 || u64::from(ea) + u64::from(len) > size {
            return None;
        }
        Some(crate::vm::base().wrapping_add(ea as usize))
    }

    #[cfg(not(test))]
    fn reserved(&self, dst: *const u8, len: u32) -> bool {
        crate::spurs::guest::marked(guest(dst), len)
    }

    #[cfg(not(test))]
    unsafe fn store(&mut self, dst: *mut u8, src: *const u8, len: u32) {
        // SAFETY: the trait's contract.
        unsafe { crate::spurs::guest::copy(guest(dst), dst, src, len) };
    }

    #[cfg(test)]
    fn reserved(&self, _: *const u8, _: u32) -> bool {
        false
    }

    #[cfg(test)]
    unsafe fn store(&mut self, dst: *mut u8, src: *const u8, len: u32) {
        // SAFETY: the trait's contract.
        unsafe { std::ptr::copy(src, dst, len as usize) };
    }

    fn draws(&self) -> bool {
        rsx_draw_engine_enabled() != 0
    }

    fn gpu_blit(&mut self, from: &Area, to: &Area) -> bool {
        rsx_draw_engine_blit_pitched(
            from.location,
            from.offset,
            from.pitch,
            from.x,
            from.y,
            from.w,
            from.h,
            to.location,
            to.offset,
            to.pitch,
            to.x,
            to.y,
            to.w,
            to.h,
        ) != 0
    }

    fn reads(&mut self, r: &Rect) {
        rsx_draw_engine_guest_read(r.location, r.offset, r.pitch, r.w, r.h);
    }

    fn wrote(&mut self, r: &Rect) {
        rsx_draw_engine_guest_wrote(r.location, r.offset, r.pitch, r.w, r.h);
    }

    fn copies(&mut self, location: u32, offset: u32, len: u32) {
        rsx_draw_engine_sync_range(location, offset, len);
    }
}

#[cfg(not(test))]
fn guest(p: *const u8) -> u32 {
    #[allow(clippy::cast_possible_truncation, reason = "`p` is from `Game::host`")]
    let ea = p.addr().wrapping_sub(crate::vm::base().addr()) as u32;
    ea
}
