//! The engine as a diagnostic sees it: read only, for one call.

use std::ffi::c_int;
use std::fmt;
use std::marker::PhantomData;

use crate::rsx::be_proxy::backend::{Backend, Enum, MAX_COLOR_TARGETS, MAX_TEXTURES};
use crate::rsx::dispatch::Rsx;
use crate::rsx::draw::render_state::RenderState;

/// `ENG_INVALID`: no slot.
pub const NONE: u32 = u32::MAX;
/// `RSX_BE_FLUSH_GUEST_REFERENCE`.
const FLUSH_GUEST_REFERENCE: u32 = 1;

/// What `eng_surface` starts with. The offsets are asserted in C too.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Surface {
    pub location: u32,
    pub offset: u32,
    pub w: u32,
    pub h: u32,
    pub pitch: u32,
    pub aa_grid: u32,
    pub format: Enum,
    pub handle: u32,
    /// The order of its last colour write.
    pub serial: u64,
}
const _: () = assert!(std::mem::offset_of!(Surface, serial) == 32);

/// What `eng_zdepth` starts with.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Depth {
    pub location: u32,
    pub offset: u32,
    pub w: u32,
    pub h: u32,
    pub handle: u32,
    pub(super) snapshot: [u32; 9],
    /// The order of its last depth write or clear.
    pub serial: u64,
    pub pitch: u32,
    pub(super) bounds: [u32; 6],
    /// The area the last pass drew.
    pub used_w: u32,
    pub used_h: u32,
}
const _: () = assert!(
    std::mem::offset_of!(Depth, handle) == 16
        && std::mem::offset_of!(Depth, serial) == 56
        && std::mem::offset_of!(Depth, used_w) == 92
);

/// A table in C whose rows start with a `T`.
#[repr(C)]
pub struct Rows<'a, T> {
    base: *const u8,
    stride: u32,
    len: u32,
    of: PhantomData<&'a T>,
}

impl<'a, T> Rows<'a, T> {
    #[cfg(test)]
    #[allow(clippy::cast_possible_truncation, reason = "a few rows")]
    pub const fn new(rows: &'a [T]) -> Self {
        Self {
            base: rows.as_ptr().cast(),
            stride: size_of::<T>() as u32,
            len: rows.len() as u32,
            of: PhantomData,
        }
    }

    #[must_use]
    pub fn get(&self, i: u32) -> Option<&'a T> {
        // SAFETY: `View`'s contract: `len` rows of `stride` bytes, each starting with a `T`.
        (i < self.len)
            .then(|| unsafe { &*self.base.add(i as usize * self.stride as usize).cast::<T>() })
    }

    pub fn iter(&self) -> impl Iterator<Item = (u32, &'a T)> {
        (0..self.len).filter_map(|i| Some((i, self.get(i)?)))
    }
}

/// `rsx_diag_view`. The engine makes one for a call: the tables and the registers are live and
/// still while it lasts.
#[repr(C)]
pub struct View<'a> {
    pub be: &'a Backend,
    pub rsx: &'a Rsx,
    pub surfaces: Rows<'a, Surface>,
    pub depths: Rows<'a, Depth>,
    pub frame: u32,
    /// Draws through the guest's own programs so far this frame.
    pub guest_draws: u32,
}

/// `rsx_diag_draw`: a draw about to go to the backend.
#[repr(C)]
pub struct Draw<'a> {
    pub targets: Targets,
    pub rs: &'a RenderState,
    pub textures: &'a [u32; MAX_TEXTURES],
    pub fp_hash: u64,
    pub pipeline: u32,
    pub primitive: u32,
    /// Indices, or vertices of a draw without any.
    pub count: u32,
    /// The units with something bound, and those the program samples.
    pub bound: u32,
    pub sampled: u32,
    /// The units bound to something the GPU made: a target, a depth buffer or a copy of one.
    pub from_gpu: u32,
}

/// `rsx_diag_targets`: a draw's or a clear's targets, as slots.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Targets {
    color: [u32; MAX_COLOR_TARGETS],
    n: u32,
    depth: u32,
}

impl Targets {
    #[cfg(test)]
    pub fn new(color: &[u32], depth: Option<u32>) -> Self {
        let mut slots = [NONE; MAX_COLOR_TARGETS];
        slots[..color.len()].copy_from_slice(color);
        Self {
            color: slots,
            #[allow(clippy::cast_possible_truncation, reason = "at most four")]
            n: color.len() as u32,
            depth: depth.unwrap_or(NONE),
        }
    }

    #[must_use]
    pub fn color(&self) -> &[u32] {
        &self.color[..(self.n as usize).min(MAX_COLOR_TARGETS)]
    }

    #[must_use]
    pub fn depth(&self) -> Option<u32> {
        (self.depth != NONE).then_some(self.depth)
    }
}

/// The set bits of `mask`, lowest first, that are texture units.
pub fn units(mask: u32) -> impl Iterator<Item = u32> {
    (0..16).filter(move |u| mask >> u & 1 != 0)
}

impl View<'_> {
    /// Waits for what was drawn so far.
    fn finish(&self) {
        if let Some(f) = self.be.submit_and_wait {
            // SAFETY: the engine's own backend.
            unsafe { f(self.be.user, FLUSH_GUEST_REFERENCE) };
        }
    }

    /// A colour target's pixels, `bpp` bytes each, if the backend could read them.
    pub fn read_color(&self, s: &Surface, bpp: u32) -> Option<Vec<u8>> {
        let read = self.be.readback?;
        if s.handle == 0 || s.w == 0 || s.h == 0 {
            return None;
        }
        self.finish();
        let mut px = vec![0u8; s.w as usize * s.h as usize * bpp as usize];
        let to = px.as_mut_ptr().cast();
        // SAFETY: `px` holds `h` rows of `w * bpp` bytes.
        let failed: c_int = unsafe { read(self.be.user, s.handle, 0, 0, s.w, s.h, to, s.w * bpp) };
        (failed == 0).then_some(px)
    }

    /// The first `w` x `h` of a depth buffer.
    pub fn read_depth(&self, z: &Depth, w: u32, h: u32) -> Option<Vec<f32>> {
        let read = self.be.depth_readback?;
        if z.handle == 0 || w == 0 || h == 0 {
            return None;
        }
        self.finish();
        let mut px = vec![0f32; w as usize * h as usize];
        // SAFETY: `px` holds `h` rows of `w` floats.
        let failed: c_int =
            unsafe { read(self.be.user, z.handle, 0, 0, w, h, px.as_mut_ptr(), w * 4) };
        (failed == 0).then_some(px)
    }

    /// What the engine has at an address: `S<slot>@<serial>` a colour target, `Z<slot>@<serial>`
    /// a depth buffer, `G` only guest memory. The later serial is what a unit there reads.
    pub fn holders(&self, location: u32, offset: u32) -> Holders {
        Holders {
            color: self
                .surfaces
                .iter()
                .find(|(_, s)| s.handle != 0 && s.location == location && s.offset == offset)
                .map(|(i, s)| (i, s.serial)),
            depth: self
                .depths
                .iter()
                .find(|(_, z)| z.location == location && z.offset == offset)
                .map(|(i, z)| (i, z.serial)),
        }
    }
}

/// See [`View::holders`].
pub struct Holders {
    color: Option<(u32, u64)>,
    depth: Option<(u32, u64)>,
}

impl fmt::Display for Holders {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.color, self.depth) {
            (None, None) => f.write_str("G"),
            (Some((i, at)), None) => write!(f, "S{i}@{at}"),
            (None, Some((i, at))) => write!(f, "Z{i}@{at}"),
            (Some((s, a)), Some((z, b))) => write!(f, "S{s}@{a},Z{z}@{b}"),
        }
    }
}
