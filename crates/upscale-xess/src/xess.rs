//! Intel's library, by the interface of its `xess.h` and `xess_vk.h` (3.0.2). It is loaded, not linked: the player
//! installs it.

use ash::vk;
use std::ffi::{c_char, c_void};
use std::sync::OnceLock;

/// What a call gives: 0 is done, more a warning, less an error.
pub type Said = i32;

/// Smaller depth is nearer, motion is as large as the scene, colour is linear and at most 1.
pub const LOW_RANGE: u32 = 1 << 6;
/// [`Execute::mask`] says how much of a pixel's past to leave out.
pub const MASK: u32 = 1 << 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pair {
    pub x: u32,
    pub y: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct View {
    pub seen: vk::ImageView,
    pub image: vk::Image,
    pub range: vk::ImageSubresourceRange,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
}

/// `xess_vk_init_params_t`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Init {
    pub output: Pair,
    pub quality: i32,
    pub flags: u32,
    pub nodes: [u32; 2],
    pub buffers: vk::DeviceMemory,
    pub buffers_at: u64,
    pub textures: vk::DeviceMemory,
    pub textures_at: u64,
    pub cache: vk::PipelineCache,
}

/// `xess_vk_execute_params_t`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Execute {
    pub colour: View,
    pub motion: View,
    pub depth: View,
    pub exposure_image: View,
    pub mask: View,
    pub output: View,
    pub jitter: [f32; 2],
    pub exposure: f32,
    pub reset: u32,
    pub input: Pair,
    /// Where each picture begins in its image: colour, motion, depth, mask, nothing, output.
    pub begins: [Pair; 6],
}

pub type Context = *mut c_void;
type Handle = *const c_void;
type Names = *const *const c_char;

/// The functions used of it.
pub struct Xess {
    pub instance: unsafe extern "C" fn(*mut u32, *mut Names, *mut u32) -> Said,
    pub extensions: unsafe extern "C" fn(Handle, Handle, *mut u32, *mut Names) -> Said,
    pub features: unsafe extern "C" fn(Handle, Handle, *mut *mut c_void) -> Said,
    pub create: unsafe extern "C" fn(Handle, Handle, Handle, *mut Context) -> Said,
    pub init: unsafe extern "C" fn(Context, *const Init) -> Said,
    pub execute: unsafe extern "C" fn(Context, Handle, *const Execute) -> Said,
    pub motion_scale: unsafe extern "C" fn(Context, f32, f32) -> Said,
    pub destroy: unsafe extern "C" fn(Context) -> Said,
}

/// Loaded once, and it stays. None is said once.
pub fn xess() -> Option<&'static Xess> {
    static IT: OnceLock<Option<Xess>> = OnceLock::new();
    IT.get_or_init(|| {
        let path = upscale_common::place("PH_XESS", "libxess.dll");
        // SAFETY: Intel's library, with the functions of its headers.
        unsafe { load(&path) }
            .map_err(|e| eprintln!("[xess] {}: {e}", path.display()))
            .ok()
    })
    .as_ref()
}

/// # Safety
/// `path` is Intel's library.
unsafe fn load(path: &std::path::Path) -> Result<Xess, libloading::Error> {
    // SAFETY: the caller's contract; the types are those of the headers.
    unsafe {
        let lib = Box::leak(Box::new(libloading::Library::new(path)?));
        Ok(Xess {
            instance: *lib.get(b"xessVKGetRequiredInstanceExtensions\0")?,
            extensions: *lib.get(b"xessVKGetRequiredDeviceExtensions\0")?,
            features: *lib.get(b"xessVKGetRequiredDeviceFeatures\0")?,
            create: *lib.get(b"xessVKCreateContext\0")?,
            init: *lib.get(b"xessVKInit\0")?,
            execute: *lib.get(b"xessVKExecute\0")?,
            motion_scale: *lib.get(b"xessSetVelocityScale\0")?,
            destroy: *lib.get(b"xessDestroyContext\0")?,
        })
    }
}

/// The quality setting whose range has a scene of `from` for a picture of `to`. None when the scene is larger than
/// the picture or less than a third of it.
pub fn quality(from: [u32; 2], to: [u32; 2]) -> Option<i32> {
    if from == to {
        return Some(106);
    }
    // The most each allows, in tenths.
    let settings = [(15, 104), (17, 103), (20, 102), (23, 101), (30, 100)];
    let within = |tenths| (0..2).all(|i| from[i] <= to[i] && to[i] * 10 <= from[i] * tenths);
    settings.into_iter().find(|s| within(s.0)).map(|s| s.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    /// As a C compiler lays `xess_vk.h` out for x86-64.
    #[test]
    fn structures_are_laid_out_as_intels() {
        assert_eq!(size_of::<View>(), 48);
        assert_eq!(offset_of!(View, format), 36);
        assert_eq!((size_of::<Init>(), offset_of!(Init, buffers)), (64, 24));
        assert_eq!(size_of::<Execute>(), 360);
        assert_eq!(offset_of!(Execute, jitter), 288);
        assert_eq!(offset_of!(Execute, input), 304);
        assert_eq!(offset_of!(Execute, begins), 312);
    }

    #[test]
    fn a_setting_is_picked_by_both_sides() {
        assert_eq!(quality([1280, 720], [1280, 720]), Some(106));
        assert_eq!(quality([960, 704], [1280, 720]), Some(104));
        assert_eq!(quality([1280, 720], [2560, 1440]), Some(102));
        assert_eq!(quality([1280, 720], [3840, 2160]), Some(100));
        assert_eq!(
            quality([960, 704], [3840, 2160]),
            None,
            "four times as wide"
        );
        assert_eq!(quality([1920, 720], [1280, 720]), None);
    }
}
