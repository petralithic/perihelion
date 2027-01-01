//! How a game and an upscaler's library talk. The game loads the library, which exports one function, [`NAME`]
//! (an [`Entry`]). It gives an [`Upscaler`]: what the library does, on the game's own Vulkan device and in its own
//! command buffers, so a frame costs what the upscaler's work does and no more.
//!
//! All images are in the layout `GENERAL`, before and after. The game puts a barrier before [`Upscaler::run`] and
//! after it, and binds all its own again. Every call comes with the device to itself; not always from one thread.

use std::ffi::{CStr, c_char, c_void};

/// The version of what is below. A library of another one isn't used.
pub const VERSION: u32 = 3;

/// The function the library exports.
pub const NAME: &CStr = c"ph_upscaler";

/// [`NAME`]'s type. It gives null when it doesn't know the game's `version`; what it gives is never freed.
pub type Entry = unsafe extern "C" fn(version: u32) -> *const Upscaler;

/// The game's Vulkan: handles and functions as Vulkan has them.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Host {
    /// `PFN_vkGetInstanceProcAddr`.
    pub instance_calls: *const c_void,
    /// `PFN_vkGetDeviceProcAddr`.
    pub device_calls: *const c_void,
    pub instance: *const c_void,
    pub gpu: *const c_void,
    /// Null in [`Upscaler::extensions`] and [`Upscaler::features`], which come before it is made.
    pub device: *const c_void,
}

// SAFETY: names of things that are used from any thread, one at a time.
unsafe impl Send for Host {}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Image {
    /// `VkImage`, one level and one layer.
    pub image: u64,
    /// `VkImageView`. The scene's may put its channels in another order than the image has them.
    pub view: u64,
    /// `VkFormat`.
    pub format: i32,
    pub width: u32,
    pub height: u32,
}

/// What the scene was seen with. 0 is not known.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Camera {
    /// How far away depth 0 is, in the scene's own units.
    pub near: f32,
    /// From the picture's top to its bottom, in radians.
    pub angle: f32,
}

/// One frame.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Frame {
    pub number: u64,
    /// The scene, sampled: colour as the display takes it.
    pub colour: Image,
    /// `R32_SFLOAT`, as large: the depth buffer's own values, 0 near.
    pub depth: Image,
    /// `R16G16_SFLOAT`, as large: how far a pixel came since the last frame, this place minus that one, in
    /// the scene's pixels.
    pub motion: Image,
    /// `R16G16B16A16_SFLOAT`, a storage image: the picture to make, all of it.
    pub output: Image,
    /// This frame's shift of the scene, in its pixels.
    pub jitter: [f32; 2],
    pub exposure: f32,
    /// Since the last frame, 0 for the first.
    pub seconds: f32,
    /// Not 0: nothing of the frames before belongs here.
    pub reset: u32,
    pub camera: Camera,
}

/// What a library does.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Upscaler {
    /// Its name, for the log.
    pub name: *const c_char,
    /// What it needs of the instance: writes up to `room` names of extensions to `out`, gives how many there are, and
    /// writes the least Vulkan version to `api`, 0 for any. The names stay.
    pub instance: unsafe extern "C" fn(out: *mut *const c_char, room: u32, api: *mut u32) -> u32,
    /// Writes up to `room` names of device extensions it needs to `out`, and gives how many there are. The names stay.
    pub extensions:
        unsafe extern "C" fn(host: *const Host, out: *mut *const c_char, room: u32) -> u32,
    /// Puts the device features it needs into `chain`, the `pNext` chain the game makes the device with, which begins
    /// with a `VkPhysicalDeviceFeatures2`: sets fields there and adds structures of its own, which stay until the
    /// device is made. Gives the chain's start, or null when the GPU hasn't what it needs.
    pub features: unsafe extern "C" fn(host: *const Host, chain: *mut c_void) -> *mut c_void,
    /// Starts it on the device. Null when it can't work there, which it says on the error output.
    pub open: unsafe extern "C" fn(host: *const Host) -> *mut c_void,
    /// Records a frame's work into `cmd` (a `VkCommandBuffer`, outside a pass). Not 0 when it recorded nothing.
    pub run: unsafe extern "C" fn(it: *mut c_void, cmd: *const c_void, frame: *const Frame) -> i32,
    /// Stops it. The device is idle.
    pub close: unsafe extern "C" fn(it: *mut c_void),
}

// SAFETY: functions, and a name that stays and never changes.
unsafe impl Sync for Upscaler {}
// SAFETY: as above.
unsafe impl Send for Upscaler {}
