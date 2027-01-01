//! Every pixel's motion since the last frame in one image, for what looks a pixel up in earlier frames: a temporal
//! pass, or an upscaler, which takes no other form of it.
//!
//! A pixel moves with its object, which the scene's draws record ([`velocity`](super::velocity)), or only with the
//! camera, which its depth gives. How the camera moved is the game's to know, so the game gives the program: a
//! fragment program over a full-screen triangle, as [`fx_half`](super::fx_half)'s are, that binds as the draw's own
//! does and writes RG16F. It is run before the frame's first draw whose program reads
//! `Texture2D<float2> rsx_motion : register(t61)`, at the size of that draw's texture 0, which is the scene. (`t61`
//! is also `rsx_fx_half`'s and `rsx_scene_color`'s: a program reads one of the three.)
//!
//! The image holds how far the pixel came, this frame's place minus the last one's, in the scene's pixels. Without a
//! program, or where the image can't be made, the draw reads a stand-in of 1x1.

use std::ffi::{CStr, CString};
use std::sync::OnceLock;

static PROGRAM: OnceLock<CString> = OnceLock::new();

/// The program. The first call wins: the backend makes its pipeline from it once.
pub fn set_program(hlsl: &str) {
    if let Ok(p) = CString::new(hlsl) {
        let _ = PROGRAM.set(p);
    }
}

#[must_use]
pub fn program() -> Option<&'static CStr> {
    PROGRAM.get().map(CString::as_c_str)
}

/// Whether a program reads the image.
#[must_use]
pub fn reads(hlsl: &str) -> bool {
    hlsl.contains("rsx_motion")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_that_reads_the_image_is_known_by_its_name() {
        assert!(reads("Texture2D<float2> rsx_motion : register(t61);"));
        assert!(!reads("ByteAddressBuffer rsx_velocity;"));
    }
}
