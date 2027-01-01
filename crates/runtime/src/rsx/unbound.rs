//! What a draw-engine texture unit with nothing bound samples.
//!
//! Ported from upstream ps3recomp #754 (`libs/video/rsx_vulkan_backend.c`), MIT, see
//! CREDITS.md. The Vulkan engine filled an unbound unit with its magenta "not bound" texture,
//! so a material that reads a unit the title never binds showed a pink cast. It now reads
//! transparent black, as the Metal backend's placeholder does, and adds nothing.
//! `RSX_ENG_UNBOUND_MAGENTA=1` brings the magenta back to find such units. The fixed-function
//! path keeps its magenta dummy either way.

use std::sync::OnceLock;

/// Transparent black, R G B A.
pub const BLACK: [u8; 4] = [0, 0, 0, 0];
/// The "not bound" debug colour, R G B A.
pub const MAGENTA: [u8; 4] = [0xFF, 0, 0xFF, 0xFF];

/// The unbound texel for the setting's value.
#[must_use]
pub fn texel_for(magenta: Option<&[u8]>) -> [u8; 4] {
    if magenta == Some(b"1") {
        MAGENTA
    } else {
        BLACK
    }
}

/// The unbound texel, `RSX_ENG_UNBOUND_MAGENTA` read once.
#[must_use]
pub fn texel() -> [u8; 4] {
    static T: OnceLock<[u8; 4]> = OnceLock::new();
    *T.get_or_init(|| {
        let v = std::env::var_os("RSX_ENG_UNBOUND_MAGENTA");
        texel_for(v.as_ref().map(|v| v.as_encoded_bytes()))
    })
}

#[cfg(test)]
mod tests {
    use super::{BLACK, MAGENTA, texel_for};

    #[test]
    fn black_unless_magenta_is_asked_for() {
        assert_eq!(texel_for(None), BLACK);
        assert_eq!(texel_for(Some(b"0")), BLACK);
        assert_eq!(texel_for(Some(b"")), BLACK);
        assert_eq!(texel_for(Some(b"1")), MAGENTA);
    }
}
