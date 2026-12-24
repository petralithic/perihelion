//! The GI kernel's constants and the DDGI section's size, shared by the Metal kernel
//! ([`super::metal`]) and the native ray query one ([`super::rq`], `ph_rt_gi_trace.hlsl`).

/// DDGI probes (32 x 16 x 32, as the GI kernel's `PD`) and the bytes of their section: a
/// 80-byte header, then 80 bytes a probe (light, then depth).
pub const DDGI_PROBES: usize = 32 * 16 * 32;
pub const DDGI_BYTES: u64 = 80 + DDGI_PROBES as u64 * 80;

/// The GI kernel's constants (`GiP`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GiParams {
    pub size: [u32; 2],
    pub frame: u32,
    pub rays_x4: u32,
    pub f: f32,
    pub cx: f32,
    pub cy: f32,
    pub tmax: f32,
    pub sun: [f32; 3],
    pub pad: f32,
    /// World mode: the frame transform's offset in the capture buffer, in floats (its model
    /// matrices follow it).
    pub xoff: u32,
    /// Radiance for rays that miss (`PH_RT_GI_SKY`, default 0: the game keeps its sky light).
    pub sky: f32,
    /// Where the game's per-grid-pixel albedo and depth start, in bytes from the sun binding's
    /// offset (0: none, grey).
    pub coff: u32,
    /// Where the visibility section starts (per grid pixel: the running visibility, the
    /// running sun term N.L times shadow, the depth they were taken at and the samples behind
    /// them, to 16), in bytes from the sun binding's offset (0: none).
    pub voff: u32,
    /// The occlusion radius in view units (`PH_RT_GI_AO`).
    pub ao_r: f32,
    /// Where the DDGI probe section starts, in bytes from the sun binding's offset (0: no
    /// probes; world mode only), and the probes' spacing in world units (`PH_RT_DDGI_SPACING`).
    pub poff: u32,
    pub pspace: f32,
    /// Where the reflection section starts (per grid pixel 16 bytes: the game's gloss, the
    /// depth the running mean was taken at, then its light and hit weight as half4), in bytes
    /// from the sun binding's offset (0: no reflections, `PH_RT_REFLECT=0`).
    pub roff: u32,
}
