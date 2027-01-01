//! The [`World`] the 2D and copy engines work on in a game: guest memory and the draw engine.

use super::MAP;
use super::transfer::{Area, Rect, World};
use crate::rsx::draw::engine::ffi::copied;
use crate::rsx::draw::engine::ffi::{
    rsx_draw_engine_blit_pitched, rsx_draw_engine_enabled, rsx_draw_engine_guest_read,
    rsx_draw_engine_guest_wrote, rsx_draw_engine_sync_range,
};
use crate::rsx::draw::geometry::{ahead, guest::pieces, streams::Range};
use crate::rsx::tiling::LOCATION_MAIN;
use crate::rsx::writewatch;

/// On the walker's thread, whose the engine is.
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
        settle(len);
        // SAFETY: the trait's contract.
        unsafe { crate::spurs::guest::copy(guest(dst), dst, src, len) };
    }

    #[cfg(test)]
    fn reserved(&self, _: *const u8, _: u32) -> bool {
        false
    }

    #[cfg(test)]
    unsafe fn store(&mut self, dst: *mut u8, src: *const u8, len: u32) {
        settle(len);
        // SAFETY: the trait's contract.
        unsafe { std::ptr::copy(src, dst, len as usize) };
    }

    fn draws(&self) -> bool {
        rsx_draw_engine_enabled() != 0
    }

    fn gpu_blit(&mut self, from: &Area, to: &Area) -> bool {
        // SAFETY: the 2D engine runs on the walker's thread.
        let copied = unsafe {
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
            )
        };
        copied != 0
    }

    fn reads(&mut self, r: &Rect) {
        // SAFETY: as in `gpu_blit`.
        unsafe { rsx_draw_engine_guest_read(r.location, r.offset, r.pitch, r.w, r.h) };
    }

    fn wrote(&mut self, r: &Rect) {
        // SAFETY: as in `gpu_blit`.
        unsafe { rsx_draw_engine_guest_wrote(r.location, r.offset, r.pitch, r.w, r.h) };
    }

    fn copies(&mut self, location: u32, offset: u32, len: u32) {
        // SAFETY: as in `gpu_blit`.
        unsafe { rsx_draw_engine_sync_range(location, offset, len) };
    }

    fn changed(&mut self, location: u32, offset: u32, len: u32) {
        let r = Range {
            location,
            offset,
            len,
        };
        // SAFETY: as in `gpu_blit`.
        unsafe { copied(r) };
        // Geometry goes by the write watch, whose next look is after the draws that follow. Not for
        // a shader's constants, which come as words by the thousand.
        if len > 4 && r.sound() {
            for x in pieces(r) {
                if let Some(p) = self.host(self.ea(location, x.offset), x.len) {
                    writewatch::written_now(p, x.len);
                }
            }
        }
    }
}

/// Before a copy over what draws still to be read may name. Not for a shader's constants, as in
/// [`World::changed`]: they come a word at a time between draws, where no vertices are.
fn settle(len: u32) {
    if len > 4 {
        ahead::settle();
    }
}

#[cfg(not(test))]
fn guest(p: *const u8) -> u32 {
    #[allow(clippy::cast_possible_truncation, reason = "`p` is from `Game::host`")]
    let ea = p.addr().wrapping_sub(crate::vm::base().addr()) as u32;
    ea
}
