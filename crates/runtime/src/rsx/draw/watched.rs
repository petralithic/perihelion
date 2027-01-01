//! Guest memory for [`super`].

use super::coherence::Memory;
use super::geometry::ahead;
use super::held::Watch;
use crate::rsx::tiling::Guest;
use crate::rsx::tiling::ffi::TiledMem;
use crate::rsx::writewatch as ww;

/// Guest memory as the engine reaches it, under the process's write watch.
pub(super) struct Watched<'a>(pub(super) &'a TiledMem);

impl Guest for Watched<'_> {
    fn ptr(&mut self, location: u32, offset: u32, len: u32) -> Option<*mut u8> {
        self.0.ptr(location, offset, len)
    }

    unsafe fn store(&mut self, dst: *mut u8, src: *const u8, len: usize) {
        // SAFETY: the caller's contract.
        unsafe { self.0.store(dst, src, len) };
    }
}

impl Memory for Watched<'_> {
    fn page_size(&self) -> usize {
        ww::rsx_ww_page_size() as usize
    }

    fn written_since(&self, p: *const u8, len: u32, epoch: u32) -> bool {
        ww::rsx_ww_watched(p.cast(), len) != 0
            && ww::rsx_ww_guest_written_since(p.cast(), len, epoch) != 0
    }

    fn own_write(&mut self, p: *mut u8, len: u32, begin: bool) {
        if begin {
            // Before the pages are ours: draws still to be read may lie there.
            ahead::settle();
            ww::rsx_ww_self_begin(p.cast(), len);
        } else {
            ww::rsx_ww_self_end(p.cast(), len);
        }
    }
}

impl Watch for Watched<'_> {
    fn epoch(&self) -> Option<u32> {
        (ww::rsx_ww_on() != 0).then(ww::rsx_ww_epoch)
    }

    fn watches_when_asked(&self) -> bool {
        cfg!(target_os = "android")
    }

    fn touched_since(&self, p: *const u8, len: u32, epoch: u32) -> bool {
        ww::rsx_ww_written_since(p.cast(), len, epoch) != 0
    }

    fn game_touched_since(&self, p: *const u8, len: u32, epoch: u32) -> bool {
        ww::rsx_ww_guest_written_since(p.cast(), len, epoch) != 0
    }
}
