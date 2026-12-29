//! The backend's heap for geometry that stays from draw to draw.

use std::ffi::c_void;

use crate::rsx::be_proxy::backend::Backend;

type Upload = unsafe extern "C" fn(*mut c_void, *const c_void, u32, *const u32, u32) -> u32;
type Release = unsafe extern "C" fn(*mut c_void, u32);

pub struct Heap<'a> {
    be: &'a Backend,
    upload: Upload,
    release: Release,
}

impl<'a> Heap<'a> {
    /// None when the backend has no such heap.
    #[inline]
    #[must_use]
    pub fn new(be: &'a Backend) -> Option<Self> {
        Some(Self {
            be,
            upload: be.geom_upload?,
            release: be.geom_release?,
        })
    }

    /// The handle, or None when there is no room.
    #[must_use]
    pub fn upload(&self, vertices: &[u8], indices: &[u32]) -> Option<u32> {
        let v = u32::try_from(vertices.len()).ok()?;
        let i = u32::try_from(size_of_val(indices)).ok()?;
        let list = if indices.is_empty() {
            std::ptr::null()
        } else {
            indices.as_ptr()
        };
        // SAFETY: the backend copies the bytes before it returns.
        let gpu = unsafe { (self.upload)(self.be.user, vertices.as_ptr().cast(), v, list, i) };
        (gpu != 0).then_some(gpu)
    }

    pub fn release(&self, gpu: u32) {
        // SAFETY: a handle `upload` gave, given back once.
        unsafe { (self.release)(self.be.user, gpu) }
    }

    /// Whether the backend refused the upload later, or let the geometry go.
    #[inline]
    #[must_use]
    pub fn failed(&self, gpu: u32) -> bool {
        // SAFETY: a handle `upload` gave.
        (self.be.geom_failed).is_some_and(|f| unsafe { f(self.be.user, gpu) != 0 })
    }
}

/// What the heap rounds an allocation to; None past 2 GB.
#[must_use]
pub fn rounded(bytes: u64) -> Option<u32> {
    let bytes = u32::try_from(bytes).ok()?;
    bytes.max(256).checked_next_power_of_two()
}

/// GPU bytes a cache holds, for the check that notices a new level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Use {
    pub held: u64,
    /// Of it, not drawn in the last 300 frames.
    pub cold: u64,
    /// Drawn in the last 120.
    pub hot: u64,
}

impl Use {
    /// With an entry last drawn in frame `last`.
    #[must_use]
    pub fn with(mut self, bytes: u32, last: u32, frame: u32) -> Self {
        let bytes = u64::from(bytes);
        self.held += bytes;
        if last + 300 < frame {
            self.cold += bytes;
        } else if last + 120 >= frame {
            self.hot += bytes;
        }
        self
    }
}
