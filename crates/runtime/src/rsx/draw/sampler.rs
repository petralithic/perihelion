//! A texture unit's sampler registers, decoded for the backend.

use crate::rsx::be_proxy::backend::SamplerDesc;

impl SamplerDesc {
    /// `SET_TEXTURE_FILTER` has the minification at bits 16 to 18 (1 nearest, 2 linear, 3 to 6
    /// the pairs of a nearest or linear one with a nearest or linear mip filter) and the
    /// magnification at 24 to 26. `SET_TEXTURE_CONTROL0` has the largest level at 7 to 18 and
    /// the smallest at 19 to 30, in 4.8 fixed point. The level bias (filter bits 0 to 12) is
    /// not applied. `border` is `SET_TEXTURE_BORDER_COLOR`, ARGB, for fragment and vertex
    /// units alike.
    #[must_use]
    pub fn decode(filter: u32, wrap: u32, control0: u32, border: u32) -> Self {
        let min = filter >> 16 & 7;
        let level = |shift: u32| (control0 >> shift & 0xFFF) as f32 / 256.0;
        let mips = min >= 3;
        let min_lod = level(19);
        Self {
            min_linear: u8::from(matches!(min, 2 | 4 | 6)),
            mag_linear: u8::from(filter >> 24 & 7 == 2),
            mip_linear: u8::from(matches!(min, 5 | 6)),
            mip_present: u8::from(mips),
            wrap_s: (wrap & 0xF) as u8,
            wrap_t: (wrap >> 8 & 0xF) as u8,
            wrap_r: (wrap >> 16 & 0xF) as u8,
            pad: 0,
            min_lod,
            max_lod: if mips { level(7).max(min_lod) } else { min_lod },
            border,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_and_levels() {
        let d = |min: u32, mag: u32, lo: u32, hi: u32| {
            SamplerDesc::decode(min << 16 | mag << 24, 0x0003_0201, lo << 19 | hi << 7, 0)
        };
        let s = d(6, 2, 0x080, 0x280);
        assert_eq!(
            [s.min_linear, s.mag_linear, s.mip_linear, s.mip_present],
            [1; 4]
        );
        assert_eq!((s.min_lod, s.max_lod), (0.5, 2.5));
        assert_eq!([s.wrap_s, s.wrap_t, s.wrap_r], [1, 2, 3]);
        let s = d(3, 1, 0x100, 0x080);
        assert_eq!(
            [s.min_linear, s.mag_linear, s.mip_linear, s.mip_present],
            [0, 0, 0, 1]
        );
        assert_eq!(
            (s.min_lod, s.max_lod),
            (1.0, 1.0),
            "never below the smallest"
        );
        assert_eq!(
            d(2, 2, 0x100, 0xFFF).max_lod,
            1.0,
            "no mip filter, one level"
        );
    }

    /// The old engine put a class from 0 to 3 here for a vertex unit, which read back as a
    /// transparent near-black.
    #[test]
    fn the_border_is_the_colour_itself() {
        for border in [0, 0xFF00_0000, 0xFFFF_FFFF, 0x00FF_FFFF, 0x8080_8080] {
            assert_eq!(SamplerDesc::decode(0, 0, 0, border).border, border);
        }
    }
}
