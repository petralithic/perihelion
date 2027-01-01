//! One sampler for each distinct state of the game's texture units.

use crate::rsx::be_proxy::Fx;
use crate::rsx::be_proxy::backend::{MAX_TEXTURES, SamplerDesc};
use crate::rsx::vulkan::batches::{Garbage, let_go};
use ash::vk;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What stands in for the unit's border colour. A shadow map read past its edge must see the colour the
/// game set (A Crack in Time's is white, the far plane): in transparent black everything outside
/// Ratchet's shadow map was in shadow. Core Vulkan has three colours. For any other the texture's own
/// edge stands in: white tinted the edges of every movie magenta, as the border of their colour planes
/// is a neutral grey.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Border {
    Clear,
    Black,
    White,
    Edge,
}

impl Border {
    /// Of a colour in ARGB.
    fn of(argb: u32) -> Self {
        let [b, g, r, a] = argb.to_le_bytes();
        if [r, g, b].iter().all(|&c| c >= 0xF0) {
            Self::White
        } else if [r, g, b].iter().any(|&c| c > 0x0F) {
            Self::Edge
        } else if a >= 0x80 {
            Self::Black
        } else {
            Self::Clear
        }
    }

    const fn colour(self) -> vk::BorderColor {
        match self {
            Self::White => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            Self::Black => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            Self::Clear | Self::Edge => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        }
    }

    /// A wrap field of `NV4097_SET_TEXTURE_ADDRESS`: 1 wrap, 2 mirror, 3 clamp to the edge, 4 border,
    /// 5 clamp, 6 to 8 mirror once. Vulkan 1.0 has the last only in an extension. Clamped instead, they
    /// are exact from 0 to 1 and lack the mirrored half.
    const fn wrap(self, field: u8) -> vk::SamplerAddressMode {
        match (field & 0xF, self) {
            (1, _) => vk::SamplerAddressMode::REPEAT,
            (2, _) => vk::SamplerAddressMode::MIRRORED_REPEAT,
            (4, Self::White | Self::Black | Self::Clear) => vk::SamplerAddressMode::CLAMP_TO_BORDER,
            _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        }
    }
}

/// The player's filtering options.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Quality {
    /// 0 for none.
    pub anisotropy: f32,
    pub trilinear: bool,
}

/// Everything a sampler is made from but the player's options.
pub(super) fn key(d: &SamplerDesc) -> u64 {
    let [min, max] = [d.min_lod, d.max_lod].map(|l| u64::from(l.to_bits() >> 16));
    let [s, t, r] = [d.wrap_s, d.wrap_t, d.wrap_r].map(|w| u64::from(w & 0xF));
    let bit = |b: u8| u64::from(b != 0);
    bit(d.min_linear)
        | bit(d.mag_linear) << 1
        | bit(d.mip_linear) << 2
        | bit(d.mip_present) << 3
        | s << 4
        | t << 8
        | r << 12
        | min << 16
        | max << 32
        | (Border::of(d.border) as u64) << 48
}

pub(super) fn info(d: &SamplerDesc, q: Quality) -> vk::SamplerCreateInfo<'static> {
    let filter = |linear: u8| {
        if linear != 0 {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        }
    };
    let max_lod = if d.mip_present != 0 {
        d.max_lod.max(d.min_lod)
    } else {
        d.min_lod
    };
    // The options are for filtered textures with mips, the world's surfaces. Render targets, look-up
    // tables and data read by the point are read exactly as the game asks.
    let mipped = d.min_linear != 0 && d.mip_present != 0 && max_lod > d.min_lod;
    let anisotropic = mipped && q.anisotropy > 1.0;
    let border = Border::of(d.border);
    vk::SamplerCreateInfo::default()
        .mag_filter(filter(d.mag_linear))
        .min_filter(filter(d.min_linear))
        .mipmap_mode(if d.mip_linear != 0 || (mipped && q.trilinear) {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        })
        .address_mode_u(border.wrap(d.wrap_s))
        .address_mode_v(border.wrap(d.wrap_t))
        .address_mode_w(border.wrap(d.wrap_r))
        .anisotropy_enable(anisotropic)
        .max_anisotropy(if anisotropic { q.anisotropy } else { 1.0 })
        .min_lod(d.min_lod)
        .max_lod(max_lod)
        .border_color(border.colour())
}

/// Drivers allow 4,000. A game that filled a smaller cache got point sampling for the rest, so the longer
/// one played, the more textures were hard-edged squares. Nothing seen comes near this.
const MOST: usize = 1024;

/// How many were made, for the stats.
pub static MADE: AtomicU64 = AtomicU64::new(0);

pub struct Samplers {
    made_of: HashMap<u64, vk::Sampler, BuildHasherDefault<Fx>>,
    quality: Quality,
    /// How often they all went.
    pub times: u32,
    /// The next count worth a line in the log.
    say_at: usize,
}

impl Default for Samplers {
    fn default() -> Self {
        Self {
            made_of: HashMap::default(),
            quality: Quality::default(),
            times: 0,
            say_at: 64,
        }
    }
}

impl Samplers {
    /// The samplers of the units in `mask`, into `out`, null for one that can't be made. Which of them
    /// are the first of their state.
    pub fn of_units(
        &mut self,
        units: &[SamplerDesc; MAX_TEXTURES],
        mask: u32,
        out: &mut [vk::Sampler; MAX_TEXTURES],
        make: impl Fn(&vk::SamplerCreateInfo<'_>) -> Option<vk::Sampler>,
    ) -> u32 {
        if self.made_of.len() + MAX_TEXTURES > MOST {
            eprintln!(
                "[RSX vulkan] sampler cache full ({} states): rebuilt",
                self.made_of.len()
            );
            self.clear();
        }
        let mut new = 0;
        for (i, (d, out)) in units.iter().zip(out).enumerate() {
            if mask & (1 << i) == 0 {
                continue;
            }
            let key = key(d);
            if let Some(s) = self.made_of.get(&key) {
                *out = *s;
                continue;
            }
            MADE.fetch_add(1, Relaxed);
            *out = make(&info(d, self.quality)).unwrap_or_default();
            if *out != vk::Sampler::null() {
                self.made_of.insert(key, *out);
                new |= 1 << i;
            }
        }
        if self.made_of.len() >= self.say_at {
            self.say_at *= 2;
            eprintln!(
                "[RSX vulkan] sampler states: {} distinct",
                self.made_of.len()
            );
        }
        new
    }

    /// The samplers made from now on follow `quality`, and those there are go once the GPU is done with
    /// them.
    pub fn set(&mut self, quality: Quality) {
        self.quality = quality;
        self.clear();
        eprintln!(
            "[RSX vulkan] texture filtering: anisotropic {:.0}x, trilinear {}",
            quality.anisotropy,
            if quality.trilinear { "on" } else { "off" }
        );
    }

    pub fn clear(&mut self) {
        self.times += 1;
        for (_, s) in self.made_of.drain() {
            let_go(Garbage::Sampler(s));
        }
    }
}
