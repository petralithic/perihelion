//! The engine's world in a running game: guest memory, the guest's clock and the output, SDL3 or,
//! on a Windows build without SDL, WASAPI.

use std::time::Duration;

use super::engine::Host;
use super::ports::Memory;
use super::speaker::Speaker;
use super::{BLOCK, RATE, device};

/// Copies guest bytes out. Other threads may be writing them.
pub(super) fn read(ea: u32, out: &mut [u8]) {
    let base = crate::vm::base();
    if u64::from(ea) + out.len() as u64 > 1 << 32 {
        out.fill(0);
        return;
    }
    // SAFETY: inside the 4 GB guest space the port reserved at `base`, in a range its caller
    // committed or the game gave.
    unsafe {
        std::ptr::copy_nonoverlapping(base.wrapping_add(ea as usize), out.as_mut_ptr(), out.len());
    }
}

pub struct Guest;

impl Memory for Guest {
    fn commit(&self, ea: u32, len: u32) -> bool {
        crate::vm::vm_commit(ea, len) == crate::hle::CELL_OK
    }
    fn read(&self, ea: u32, out: &mut [u8]) {
        read(ea, out);
    }
    fn clear(&self, ea: u32, len: u32) {
        // SAFETY: a port's ring, in the runtime's own window, committed when it opened.
        unsafe {
            crate::vm::base()
                .wrapping_add(ea as usize)
                .write_bytes(0, len as usize)
        };
    }
    fn write64(&self, ea: u32, v: u64) {
        crate::hle::guest::w64(ea, v);
    }
}

enum Output {
    Sdl,
    #[cfg(windows)]
    Wasapi(super::wasapi::Output),
}

pub struct Live {
    out: Output,
    speaker: Option<Box<Speaker>>,
}

/// An output on its way to the mixing thread.
pub enum Opened {
    Sdl(Option<Box<Speaker>>),
    /// Opened on the mixing thread, the only one that uses COM.
    #[cfg(windows)]
    Wasapi,
}

impl Opened {
    /// Opens the output. A game runs on without one.
    #[must_use]
    pub fn open() -> Self {
        #[cfg(windows)]
        if !device::null_on() && crate::sdl3::sym(c"SDL_OpenAudioDeviceStream").is_none() {
            return Self::Wasapi;
        }
        if let Err(e) = device::open(RATE, BLOCK as u32) {
            eprintln!("[cellAudio] {e}; continuing silently");
        }
        Self::Sdl(Speaker::open().map(Box::new))
    }

    /// The engine's world, on the calling thread.
    #[must_use]
    pub fn live(self) -> Live {
        match self {
            Self::Sdl(speaker) => Live {
                out: Output::Sdl,
                speaker,
            },
            #[cfg(windows)]
            Self::Wasapi => Live {
                out: Output::Wasapi(super::wasapi::Output::default()),
                speaker: None,
            },
        }
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        if matches!(self.out, Output::Sdl) {
            device::close();
        }
    }
}

impl Memory for Live {
    fn commit(&self, ea: u32, len: u32) -> bool {
        Guest.commit(ea, len)
    }
    fn read(&self, ea: u32, out: &mut [u8]) {
        read(ea, out);
    }
    fn clear(&self, ea: u32, len: u32) {
        Guest.clear(ea, len);
    }
    fn write64(&self, ea: u32, v: u64) {
        Guest.write64(ea, v);
    }
}

impl Host for Live {
    fn now_us(&self) -> u64 {
        crate::clock::guest_us()
    }
    fn room(&mut self, dev_min: u32) -> Option<usize> {
        match &mut self.out {
            Output::Sdl => usize::try_from(device::room(dev_min, BLOCK as u32)).ok(),
            #[cfg(windows)]
            Output::Wasapi(w) => w.room(),
        }
    }
    fn queued(&mut self) -> u32 {
        device::queued().unwrap_or(0)
    }
    fn write(&mut self, stereo: &[f32]) {
        match &mut self.out {
            Output::Sdl => device::write(stereo),
            #[cfg(windows)]
            Output::Wasapi(w) => w.write(stereo),
        }
    }
    fn wait(&mut self) {
        // The game's menu may stop the world: the sound stands still with it.
        crate::world::audio_wait();
        match &mut self.out {
            Output::Sdl => std::thread::sleep(Duration::from_millis(1)),
            #[cfg(windows)]
            Output::Wasapi(w) => w.wait(),
        }
    }
    fn stretched(&self) -> bool {
        matches!(self.out, Output::Sdl)
    }
    fn notify(&self, key: u64) -> bool {
        use crate::lv2::event_queue;
        // `CELL_AUDIO_EVENT_MIX` is 0.
        event_queue::ffi::sys_event_queue_push_by_id(
            event_queue::find(key).unwrap_or(0),
            key,
            0,
            0,
            0,
        ) == 0
    }
    fn speaker(&mut self) {
        if let Some(s) = &mut self.speaker {
            s.block();
        }
    }
    #[cfg(windows)]
    fn dropped(&self) -> (u64, usize) {
        match &self.out {
            Output::Sdl => (0, 0),
            Output::Wasapi(w) => w.dropped(),
        }
    }
}
