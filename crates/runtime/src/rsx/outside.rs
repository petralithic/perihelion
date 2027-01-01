//! The picture from an upscaler's library, for a draw whose program reads `Texture2D rsx_upscaled : register(t61)` in
//! its temporal pass's place.
//!
//! `PH_UPSCALER` names the library, which speaks `upscale-link` and works on the renderer's own device; on a Mac it
//! can also be `metalfx`, Apple's upscaler, which is part of the system. Before the
//! frame's first draw that reads the image, the scene (that draw's texture 0), its depth and its motion
//! ([`motion`](super::motion)) go to it, and it makes a picture as large as the draw's target. The draw has to read
//! `rsx_scene_depth` and `rsx_history` as well, as a temporal pass does: the scene is moved a little each frame for
//! those alone, and its depth kept for them.
//!
//! A project can also give one that is built into it ([`provide`]), say a renderer of its own that draws the scene
//! anew from what the game knows. It goes before the player's library.
//!
//! Without a library, or where it can't work, the draw reads a stand-in of 1x1, and has to do without.
//! (`t61` is also `rsx_motion`'s: a program reads one of the two.)

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{LazyLock, OnceLock};
use upscale_link::{Camera, Upscaler};

static BUILT_IN: OnceLock<&'static Upscaler> = OnceLock::new();
/// The queue family of the device, which the library's queue is of as well.
static FAMILY: AtomicU32 = AtomicU32::new(0);

/// Has `it` make the picture. Before the renderer starts; whether it was the first.
pub fn provide(it: &'static Upscaler) -> bool {
    BUILT_IN.set(it).is_ok()
}

/// What [`provide`] was given.
#[must_use]
pub fn built_in() -> Option<&'static Upscaler> {
    BUILT_IN.get().copied()
}

/// The family of the renderer's queue, its first. For [`Upscaler::open`] and after.
#[must_use]
pub fn family() -> u32 {
    FAMILY.load(Relaxed)
}

pub(super) fn set_family(family: u32) {
    FAMILY.store(family, Relaxed);
}

static CUT: AtomicBool = AtomicBool::new(false);

/// What `PH_UPSCALER` is for Apple's.
const METAL_FX: &str = "metalfx";

/// Whether the player asked for Apple's.
#[must_use]
pub fn metal_fx() -> bool {
    cfg!(target_os = "macos")
        && built_in().is_none()
        && std::env::var_os("PH_UPSCALER").is_some_and(|v| v == METAL_FX)
}

/// The bits of [`Camera`]'s near distance and angle.
static CAMERA: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

/// The library the player asked for.
#[must_use]
pub fn library() -> Option<PathBuf> {
    let name = std::env::var_os("PH_UPSCALER").filter(|v| !v.is_empty() && v != METAL_FX)?;
    Some(name.into())
}

/// Whether a program reads the image.
#[must_use]
pub fn reads(hlsl: &str) -> bool {
    hlsl.contains("rsx_upscaled")
}

/// The game says that the frame being drawn has nothing to do with the last: a cut.
pub fn cut() {
    CUT.store(true, Relaxed);
}

/// What the game sees its scene with: how far away depth 0 is, in its own units, and the angle from the picture's
/// top to its bottom, in radians. An upscaler may want it. Until it is said, it is not known.
pub fn set_camera(near: f32, angle: f32) {
    CAMERA[0].store(near.to_bits(), Relaxed);
    CAMERA[1].store(angle.to_bits(), Relaxed);
}

pub(super) fn camera() -> Camera {
    let [near, angle] = CAMERA.each_ref().map(|v| f32::from_bits(v.load(Relaxed)));
    Camera { near, angle }
}

/// Whether the player wants a made picture between every two frames (`PH_FRAME_GEN=metalfx`). [`shows_made`] as well.
#[must_use]
pub fn makes_frames() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        cfg!(target_os = "macos")
            && (std::env::var_os("PH_FRAME_GEN").is_some_and(|v| v == METAL_FX) || shows_made())
    });
    *ON
}

/// For a look at them: the made pictures in the frames' place (`PH_FRAME_GEN=show`).
#[must_use]
pub fn shows_made() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("PH_FRAME_GEN").is_some_and(|v| v == "show"));
    *ON
}

/// Takes the game's word of a cut.
pub(super) fn take_cut() -> bool {
    CUT.swap(false, Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_that_reads_the_picture_is_known_by_its_name() {
        assert!(reads("Texture2D rsx_upscaled : register(t61);"));
        assert!(!reads("Texture2D<float2> rsx_motion : register(t61);"));
    }

    #[test]
    fn the_first_built_in_one_stays_and_knows_the_queue() {
        use std::ffi::{c_char, c_void};
        use upscale_link::{Frame, Host};
        unsafe extern "C" fn none(_: *mut *const c_char, _: u32, _: *mut u32) -> u32 {
            0
        }
        unsafe extern "C" fn no_more(_: *const Host, _: *mut *const c_char, _: u32) -> u32 {
            0
        }
        unsafe extern "C" fn same(_: *const Host, chain: *mut c_void) -> *mut c_void {
            chain
        }
        unsafe extern "C" fn open(_: *const Host) -> *mut c_void {
            std::ptr::null_mut()
        }
        unsafe extern "C" fn run(_: *mut c_void, _: *const c_void, _: *const Frame) -> i32 {
            1
        }
        unsafe extern "C" fn close(_: *mut c_void) {}
        static IT: Upscaler = Upscaler {
            name: c"ours".as_ptr(),
            instance: none,
            extensions: no_more,
            features: same,
            open,
            run,
            close,
        };
        assert!(built_in().is_none());
        assert!(provide(&IT));
        assert!(!provide(&IT), "the first one stays");
        assert!(built_in().is_some_and(|it| std::ptr::eq(it, &raw const IT)));
        assert!(!metal_fx(), "it goes before the system's");
        set_family(3);
        assert_eq!(family(), 3);
    }

    #[test]
    fn a_cut_counts_once() {
        cut();
        assert!(take_cut());
        assert!(!take_cut());
    }
}
