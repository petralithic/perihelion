//! The display buffers a title registers, and the one the last flip named.
//!
//! The draw engine keeps its own copy. It may start after the title registered them, so it asks
//! for them again ([`Displays::each`]).

use std::sync::atomic::{AtomicU32, Ordering::Acquire, Ordering::Relaxed, Ordering::Release};

use crate::hle::guest;

/// `CELL_GCM_MAX_DISPLAY_BUFFER_NUM`.
pub const COUNT: usize = 8;
/// The guest's copy, in the HLE window past the tiles.
const GUEST: u32 = 0x1100;

/// `CellGcmDisplayInfo`, in local memory.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Info {
    pub offset: u32,
    pub pitch: u32,
    pub width: u32,
    pub height: u32,
}

/// Words, by the layout a capture records.
pub struct Displays {
    pub info: [[AtomicU32; 4]; COUNT],
    pub set: [AtomicU32; COUNT],
    pub current: AtomicU32,
}

const _: () = assert!(size_of::<Displays>() == 128 + 32 + 4);

impl Displays {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            info: [const { [const { AtomicU32::new(0) }; 4] }; COUNT],
            set: [const { AtomicU32::new(0) }; COUNT],
            current: AtomicU32::new(0),
        }
    }

    fn store(&self, id: usize, d: Info) {
        let ea = guest_address() + id as u32 * 16;
        for ((w, v), at) in self.info[id]
            .iter()
            .zip([d.offset, d.pitch, d.width, d.height])
            .zip((ea..).step_by(4))
        {
            w.store(v, Relaxed);
            guest::w32(at, v);
        }
    }

    pub fn reset(&self) {
        self.current.store(0, Relaxed);
        for id in 0..COUNT {
            self.set[id].store(0, Relaxed);
            self.store(id, Info::default());
        }
    }

    /// Registers buffer `id`. False for one there is none of.
    pub fn register(&self, id: u32, d: Info) -> bool {
        let id = id as usize;
        if id >= COUNT {
            return false;
        }
        self.store(id, d);
        self.set[id].store(1, Release);
        true
    }

    /// Buffer `id`, when the title has registered it.
    pub fn get(&self, id: u32) -> Option<Info> {
        let id = id as usize;
        if self.set.get(id)?.load(Acquire) == 0 {
            return None;
        }
        let [offset, pitch, width, height] =
            std::array::from_fn(|i| self.info[id][i].load(Relaxed));
        Some(Info {
            offset,
            pitch,
            width,
            height,
        })
    }

    pub fn each(&self) -> impl Iterator<Item = (u32, Info)> {
        (0..COUNT as u32).filter_map(|id| Some((id, self.get(id)?)))
    }
}

impl Default for Displays {
    fn default() -> Self {
        Self::new()
    }
}

/// Where the title reads all eight of them.
pub fn guest_address() -> u32 {
    super::window() + GUEST
}
