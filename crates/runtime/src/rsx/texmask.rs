//! The draw engine's texture-derived modes, from the sixteen fragment texture units' registers
//! in one pass.
//!
//! ps3recomp's `eng_pipeline_get` (`libs/video/rsx_draw_engine.c`) keys its pipeline on eight
//! per-unit masks (cube, volume, 3D, unnormalised, shadow compare, biased, gamma, signed) and
//! the vertex-texture units. It recomputed them whenever a texture register took a new value,
//! which in A Crack in Time is most draws, and each mask decoded all sixteen units again
//! (`rsx_dsp_get_texture`): 128 decodes for what [`compute`] reads once a unit.

/// `RSX_DSP_NUM_TEXTURES`.
pub const UNITS: usize = 16;
/// `RSX_DSP_NUM_VERTEX_TEXTURES`.
pub const VERTEX_UNITS: usize = 4;

/// The largest side the texture cache takes. Anything larger is a misread register, not an
/// image.
pub const MAX_DIM: u32 = 4096;
/// The largest height of a linear 3D texture's slices stacked into one 2D image ([`stackable`]):
/// a 24x18x512 volume is 24x9216, and refused at [`MAX_DIM`] its unit had no image and every
/// texel read zero.
pub const MAX_STACKED_H: u32 = 16384;

/// A 3D texture the dynamic texture modes read as its slices stacked into one 2D image `depth`
/// slices tall (the draw engine's `eng_tex3d_ok`): linear (format bit 0x20, so the slices follow
/// one another in memory), not a cube map, 2 to 4095 slices. Swizzled ones interleave their
/// slices and are read as the first slice. `format` is the format byte.
#[must_use]
pub const fn stackable(
    dimension: u32,
    depth: u32,
    format: u32,
    cubemap: bool,
    w: u32,
    h: u32,
    dyn_tex: bool,
) -> bool {
    dimension == 3
        && depth > 1
        && depth <= 4095
        && format & 0x20 != 0
        && !cubemap
        && w != 0
        && h != 0
        && dyn_tex
}

/// Whether the texture cache takes a `w` x `h` image: up to [`MAX_DIM`] a side, or
/// [`MAX_STACKED_H`] tall for stacked 3D slices.
#[must_use]
pub const fn size_ok(w: u32, h: u32, stacked: bool) -> bool {
    let max_h = if stacked { MAX_STACKED_H } else { MAX_DIM };
    w != 0 && h != 0 && w <= MAX_DIM && h <= max_h
}

/// A backend's tallest texture from its device limit (Vulkan's `maxImageDimension2D`), at least
/// [`MAX_DIM`] (every device meets that, and an unread limit of 0 means it).
#[must_use]
pub const fn height_limit(device_max: u32) -> u32 {
    if device_max > MAX_DIM {
        device_max
    } else {
        MAX_DIM
    }
}

/// What [`compute`] finds, bit `u` (four bits `4u..4u+4` for `gamma` and `signed`) for unit `u`.
#[repr(C)]
#[derive(Default, Debug, PartialEq, Eq)]
pub struct Masks {
    /// A square cube map (`eng_cube_mask`).
    pub cube: u32,
    /// A 3D texture the dynamic modes can stack (`eng_tex3d_ok`; the caller clears `cube`).
    pub t3d: u32,
    /// Enabled with dimension 3 at all (the C side's 3D-texture notice).
    pub dim3: u32,
    /// A volume for a backend with 3D textures (`eng_volume_mask`, before the backend check).
    pub volume: u32,
    /// Vertex-texture units with an image (`eng_vtex_mask`).
    pub vtex: u32,
    /// Addressed in texels (`RSX_TEX_FMT_UNNORM`), with each one's size in `dim`.
    pub unnorm: u32,
    /// A depth format with a compare function, the function in `func`.
    pub shadow: u32,
    /// TEXTURE_ADDRESS unsigned remap BIASED.
    pub biased: u32,
    /// TEXTURE_ADDRESS gamma, R G B A.
    pub gamma: u64,
    /// The signed channels after the crossbar, R G B A (`eng_signed_mask`).
    pub signed: u64,
    pub dim: [[u32; 2]; UNITS],
    pub func: [u8; UNITS],
}

/// `regs` is the register file (`rsx_dispatch.regs`, one word per method address / 4).
/// `dyn_tex` is the draw engine's `eng_dyn_tex()` (3D textures stack only with it).
pub fn compute(regs: &[u32], dyn_tex: bool) -> Masks {
    let reg = |m: usize| regs[m >> 2];
    let mut m = Masks::default();
    for u in 0..UNITS {
        let base = 0x1A00 + u * 0x20;
        let control0 = reg(base + 0x0C);
        if control0 >> 31 == 0 {
            continue;
        }
        let fmt = reg(base + 0x04);
        let cubemap = (fmt >> 2) & 1 != 0;
        let dimension = (fmt >> 4) & 0xF;
        let format = (fmt >> 8) & 0xFF;
        let wrap = reg(base + 0x08);
        let rect = reg(base + 0x18);
        let (w, h) = (rect >> 16, rect & 0xFFFF);
        let depth = reg(0x1840 + u * 4) >> 20;
        let bit = 1u32 << u;
        let image = w != 0 && h != 0;

        if cubemap && w != 0 && w == h {
            m.cube |= bit;
        }
        if dimension == 3 {
            m.dim3 |= bit;
            if depth > 1 && !cubemap && image {
                m.volume |= bit;
            }
            if stackable(dimension, depth, format, cubemap, w, h, dyn_tex) {
                m.t3d |= bit;
            }
        }
        if format & 0x40 != 0 && image {
            m.unnorm |= bit;
            m.dim[u] = [w, h];
        }
        // A depth format (RSX_TEX_FMT_DEPTH24_D8 ..= DEPTH16_F) with a compare function.
        let zf = (wrap >> 28) & 7;
        if (0x90..=0x93).contains(&(format & 0x9F)) && zf != 0 {
            m.shadow |= bit;
            m.func[u] = zf as u8;
        }
        if (wrap >> 12) & 0xF == 1 {
            m.biased |= bit;
        }
        m.gamma |= u64::from((wrap >> 20) & 0xF) << (u * 4);
        m.signed |=
            u64::from(signed_channels(format, reg(base + 0x14), reg(base + 0x10))) << (u * 4);
    }
    for u in 0..VERTEX_UNITS {
        let base = 0x900 + u * 0x20;
        let rect = reg(base + 0x18);
        if reg(base + 0x0C) >> 31 != 0 && rect >> 16 != 0 && rect & 0xFFFF != 0 {
            m.vtex |= 1 << u;
        }
    }
    m
}

/// TEXTURE_FILTER bits 28 to 31 (A, R, G, B signed) through the remap crossbar to the output
/// channels R0 G1 B2 A3, for the 8-bit colour formats only.
fn signed_channels(format: u32, filter: u32, remap: u32) -> u32 {
    let argb = (filter >> 28) & 0xF;
    if argb == 0
        || !matches!(
            format & 0x9F,
            0x81..=0x88 | 0x8B | 0x8D | 0x8E | 0x8F | 0x97 | 0x9D | 0x9E
        )
    {
        return 0;
    }
    // Remap: source select at bit 2i, op at 8 + 2i for i = A, R, G, B; op 2 is "from the texel".
    const OUT_BIT: [u32; 4] = [3, 0, 1, 2];
    let mut out = 0;
    for (i, ob) in OUT_BIT.iter().enumerate() {
        let sel = (remap >> (2 * i)) & 3;
        let op = (remap >> (8 + 2 * i)) & 3;
        if op == 2 && (argb >> sel) & 1 != 0 {
            out |= 1 << ob;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Enables unit `u` with `[format, address, remap, filter, width, height, depth]`; a format
    /// word is `format << 8 | dimension << 4 | cubemap << 2`.
    fn unit(regs: &mut [u32], u: usize, [fmt, wrap, remap, filter, w, h, depth]: [u32; 7]) {
        let b = (0x1A00 + u * 0x20) >> 2;
        regs[b..b + 7].copy_from_slice(&[0x1000, fmt, wrap, 1 << 31, remap, filter, (w << 16) | h]);
        regs[(0x1840 >> 2) + u] = depth << 20;
    }

    #[test]
    fn each_mode_from_its_unit() {
        let mut regs = vec![0u32; 16384];
        let mut set = |u, a| unit(&mut regs, u, a);
        // 0: a square cube map. 1: a linear 3D texture, 8 slices. 2: unnormalised 64x32.
        set(0, [0x8524, 0, 0, 0, 64, 64, 1]);
        set(1, [0xA530, 0, 0, 0, 16, 16, 8]);
        set(2, [0xC520, 0, 0, 0, 64, 32, 1]);
        // 3: DEPTH16 with compare function 3, biased, gamma R and A.
        set(3, [0x9220, 0x3090_1000, 0, 0, 8, 8, 1]);
        // 4: A8R8G8B8 with R signed, the R output reading R from the texel (sel 1, op 2).
        set(4, [0x8520, 0, 0x804, 0x2000_0000, 8, 8, 1]);
        // 5: everything set but not enabled.
        set(5, [0x9234, 0x3000_0000, 0, 0, 8, 8, 4]);
        regs[(0x1A00 + 5 * 0x20 + 0x0C) >> 2] = 0;
        // Vertex texture unit 2.
        regs[(0x900 + 2 * 0x20 + 0x0C) >> 2] = 1 << 31;
        regs[(0x900 + 2 * 0x20 + 0x18) >> 2] = (4 << 16) | 4;

        let m = compute(&regs, true);
        assert_eq!((m.cube, m.t3d, m.dim3, m.volume, m.vtex), (1, 2, 2, 2, 4));
        assert_eq!((m.unnorm, m.dim[2]), (4, [64, 32]));
        assert_eq!((m.shadow, m.func[3], m.biased), (8, 3, 8));
        assert_eq!(m.gamma, 0x9 << 12);
        assert_eq!(m.signed, 1 << 16);
        assert_eq!(compute(&regs, false).t3d, 0);
    }

    #[test]
    fn stacked_volumes_may_be_tall() {
        // The water ripple volume: 24x18x512, linear, stacked to 24x9216.
        assert!(stackable(3, 512, 0xEB, false, 24, 18, true));
        assert!(!stackable(3, 512, 0xCB, false, 24, 18, true), "swizzled");
        assert!(!stackable(3, 1, 0xEB, false, 24, 18, true), "one slice");
        assert!(!stackable(3, 4096, 0xEB, false, 24, 18, true), "too deep");
        assert!(!stackable(3, 512, 0xEB, true, 24, 18, true), "cube map");
        assert!(!stackable(2, 512, 0xEB, false, 24, 18, true), "2D");
        assert!(
            !stackable(3, 512, 0xEB, false, 24, 18, false),
            "dynamic modes off"
        );
        assert!(size_ok(24, 18 * 512, true));
        assert!(!size_ok(24, 18 * 512, false));
        assert!(!size_ok(24, MAX_STACKED_H + 1, true));
        assert!(!size_ok(MAX_DIM + 1, 16, true));
        assert!(!size_ok(0, 16, false) && !size_ok(16, 0, true));
        assert!(size_ok(MAX_DIM, MAX_DIM, false));
        assert_eq!(
            (height_limit(0), height_limit(2048), height_limit(16384)),
            (4096, 4096, 16384)
        );
    }
}
