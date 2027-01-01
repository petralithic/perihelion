//! The interface of AMD's FidelityFX SDK 1.1.4 (`ffx_api.h`, `ffx_upscale.h`, `vk/ffx_api_vk.h`), as far as it is used.

use std::ffi::c_void;
use std::sync::OnceLock;
use upscale_link::Image;

/// What a call gives: 0 is done.
pub type Said = u32;
pub type Context = *mut c_void;

pub const BACKEND: u64 = 3;
pub const CREATE: u64 = 0x1_0000;
pub const DISPATCH: u64 = 0x1_0001;

pub mod flags {
    /// Depth 1 is endlessly far.
    pub const ENDLESS: u32 = 1 << 4;
}

pub mod state {
    /// The layout `GENERAL`.
    pub const WRITE: u32 = 1 << 1;
    /// `SHADER_READ_ONLY_OPTIMAL`.
    pub const READ: u32 = 1 << 2;
}

/// What every structure begins with.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Header {
    pub kind: u64,
    pub next: *const Self,
}

impl Header {
    pub const fn of(kind: u64) -> Self {
        Self {
            kind,
            next: std::ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Size {
    pub x: u32,
    pub y: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Pair {
    pub x: f32,
    pub y: f32,
}

/// `ffxCreateBackendVKDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Backend {
    pub header: Header,
    pub device: *const c_void,
    pub gpu: *const c_void,
    pub calls: *const c_void,
}

/// `ffxCreateContextDescUpscale`.
#[repr(C)]
pub struct Create {
    pub header: Header,
    pub flags: u32,
    pub most: Size,
    pub picture: Size,
    pub said: Option<unsafe extern "C" fn(kind: u32, text: *const Wide)>,
}

/// C's `wchar_t`.
#[cfg(windows)]
pub type Wide = u16;
#[cfg(not(windows))]
pub type Wide = u32;

/// `FfxApiResource`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Resource {
    pub image: *const c_void,
    /// 2 is a picture of two dimensions.
    pub kind: u32,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub levels: u32,
    pub flags: u32,
    pub usage: u32,
    pub state: u32,
}

impl Resource {
    pub const NONE: Self = Self {
        image: std::ptr::null(),
        kind: 0,
        format: 0,
        width: 0,
        height: 0,
        layers: 0,
        levels: 0,
        flags: 0,
        usage: 0,
        state: 0,
    };

    pub const fn of(i: &Image, state: u32) -> Self {
        Self {
            image: std::ptr::with_exposed_provenance(i.image as usize),
            kind: 2,
            format: format(i.format),
            width: i.width,
            height: i.height,
            layers: 1,
            levels: 1,
            flags: 0,
            // A storage image.
            usage: if state == self::state::WRITE { 2 } else { 0 },
            state,
        }
    }
}

/// AMD's number for a `VkFormat` a frame has, 0 for others.
const fn format(vulkan: i32) -> u32 {
    use ash::vk::Format as F;
    match F::from_raw(vulkan) {
        F::R16G16B16A16_SFLOAT => 4,
        F::R16G16_SFLOAT => 18,
        F::R32_SFLOAT => 28,
        _ => 0,
    }
}

/// `ffxDispatchDescUpscale`.
#[repr(C)]
pub struct Dispatch {
    pub header: Header,
    pub cmd: *const c_void,
    pub colour: Resource,
    pub depth: Resource,
    pub motion: Resource,
    pub exposure: Resource,
    pub reactive: Resource,
    pub blended: Resource,
    pub output: Resource,
    pub jitter: Pair,
    pub motion_scale: Pair,
    pub scene: Size,
    pub picture: Size,
    pub sharpen: bool,
    pub sharpness: f32,
    pub time: f32,
    pub exposed: f32,
    pub reset: bool,
    pub near: f32,
    pub far: f32,
    pub angle: f32,
    pub metres: f32,
    pub flags: u32,
}

/// The functions used of it. Memory is its own affair: null for whose to use.
pub struct Ffx {
    pub create: unsafe extern "C" fn(*mut Context, *const Header, *const c_void) -> Said,
    pub destroy: unsafe extern "C" fn(*mut Context, *const c_void) -> Said,
    pub dispatch: unsafe extern "C" fn(*mut Context, *const Header) -> Said,
}

/// Its own words, for the log.
///
/// # Safety
/// `text` ends with a 0.
pub unsafe extern "C" fn said(_: u32, text: *const Wide) {
    if text.is_null() {
        return;
    }
    // SAFETY: the caller's contract.
    let all = (0..1000)
        .map(|i| unsafe { *text.add(i) })
        .take_while(|&c| c != 0);
    #[cfg(windows)]
    let line: String = char::decode_utf16(all).map(|c| c.unwrap_or('?')).collect();
    #[cfg(not(windows))]
    let line: String = all.map(|c| char::from_u32(c).unwrap_or('?')).collect();
    eprintln!("[fsr] {}", line.trim_end());
}

/// Loaded once, and it stays. None is said once.
pub fn ffx() -> Option<&'static Ffx> {
    static IT: OnceLock<Option<Ffx>> = OnceLock::new();
    IT.get_or_init(|| {
        let path = upscale_common::place("PH_FSR", "amd_fidelityfx_vk.dll");
        // SAFETY: a library with the functions of AMD's headers.
        unsafe { load(&path) }
            .map_err(|e| eprintln!("[fsr] {}: {e}", path.display()))
            .ok()
    })
    .as_ref()
}

/// # Safety
/// `path` is a library with AMD's interface.
unsafe fn load(path: &std::path::Path) -> Result<Ffx, libloading::Error> {
    // SAFETY: the caller's contract; the types are those of the headers.
    unsafe {
        let lib = Box::leak(Box::new(libloading::Library::new(path)?));
        Ok(Ffx {
            create: *lib.get(b"ffxCreateContext\0")?,
            destroy: *lib.get(b"ffxDestroyContext\0")?,
            dispatch: *lib.get(b"ffxDispatch\0")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    /// As a C compiler lays AMD's headers out for a 64-bit system.
    #[test]
    fn structures_are_laid_out_as_amds() {
        assert_eq!(size_of::<Resource>(), 48);
        assert_eq!(offset_of!(Resource, state), 40);
        assert_eq!(size_of::<Create>(), 48);
        assert_eq!(offset_of!(Create, picture), 28);
        assert_eq!(offset_of!(Create, said), 40);
        assert_eq!(size_of::<Dispatch>(), 432);
        assert_eq!(offset_of!(Dispatch, colour), 24);
        assert_eq!(offset_of!(Dispatch, output), 312);
        assert_eq!(offset_of!(Dispatch, jitter), 360);
        assert_eq!(offset_of!(Dispatch, motion_scale), 368);
        assert_eq!(offset_of!(Dispatch, scene), 376);
        assert_eq!(offset_of!(Dispatch, sharpen), 392);
        assert_eq!(offset_of!(Dispatch, time), 400);
        assert_eq!(offset_of!(Dispatch, reset), 408);
        assert_eq!(offset_of!(Dispatch, near), 412);
        assert_eq!(offset_of!(Dispatch, angle), 420);
        assert_eq!(offset_of!(Dispatch, flags), 428);
        assert_eq!([format(97), format(83), format(100)], [4, 18, 28]);
        assert_eq!((state::WRITE, state::READ, flags::ENDLESS), (2, 4, 16));
    }
}
