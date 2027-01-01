//! What makes two draws' pipelines the same, and the 64-bit key of it.

use super::text::Variant;
use crate::rsx::be_proxy::backend::Enum;
use crate::rsx::draw::render_state::RenderState;

/// FNV-1a a word at a time, not a byte: the order and width of what goes in are part of the key.
#[derive(Clone, Copy)]
pub struct Fnv(pub u64);

impl Fnv {
    pub const SEED: u64 = 1_469_598_103_934_665_603;

    #[must_use]
    pub const fn u64(self, word: u64) -> Self {
        Self((self.0 ^ word).wrapping_mul(0x0100_0000_01B3))
    }

    #[must_use]
    pub const fn u32(self, word: u32) -> Self {
        self.u64(word as u64)
    }

    /// Marks an optional part, so that it cannot be taken for another one of the same value.
    #[must_use]
    const fn tag(self, tag: u64) -> Self {
        Self(self.0 ^ tag)
    }

    /// Bytes as 8-byte words; whole instructions are 16 of them.
    #[must_use]
    pub fn words(self, bytes: &[u8]) -> Self {
        let (words, rest) = bytes.as_chunks::<8>();
        debug_assert!(rest.is_empty());
        words
            .iter()
            .fold(self, |h, w| h.u64(u64::from_le_bytes(*w)))
    }
}

/// Texture modes baked into the text (`RSX_FP_DYNAMIC_TEX=0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Baked {
    pub unnorm: u32,
    pub dim: [[u32; 2]; 16],
    pub depth: [u32; 16],
    pub biased: u32,
    pub gamma: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modes {
    /// Constants of the draw: only what changes the text's shape is part of the pipeline.
    Dynamic {
        stacked_3d: u32,
        variant: Variant,
    },
    Baked(Baked),
}

/// The part of a pipeline that comes from the game's programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Guest {
    pub vertex: u64,
    /// `TRANSFORM_BRANCH_BITS`, for a program that has such a branch.
    pub branch_bits: Option<u32>,
    /// The structure alone: a new inline constant is no new pipeline.
    pub fragment: u64,
    /// The bits of `SHADER_CONTROL` that say what is exported.
    pub exports: u32,
    pub cube: u32,
    pub volume: u32,
    pub vtex: u32,
    pub clip_planes: u32,
    /// The unit of the depth bounds test, plus 1.
    pub bounds: u32,
    pub modes: Modes,
    pub srgb_out: bool,
    pub shadow: u32,
    pub shadow_func: [u8; 16],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Identity {
    pub salt: u64,
    /// None for the built-in pair.
    pub guest: Option<Guest>,
    pub layout_mask: u32,
    pub stride: u32,
    pub format: Enum,
    pub targets: u32,
    /// Without what is set per draw ([`RenderState::hash`] leaves the same out).
    pub state: RenderState,
}

/// An entry's name in the table: the key, and beside it what the key does not cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub key: u64,
    /// The depths of volumes addressed in texels, which are baked into the text. The key has
    /// never had them, so two such volumes shared a pipeline and its scale.
    pub beside: u64,
}

impl Identity {
    /// `state` as part of an identity.
    #[must_use]
    pub const fn state(state: &RenderState) -> RenderState {
        RenderState {
            alpha_ref_raw: 0,
            alpha_ref_format: 0,
            poly_scale: 0.0,
            poly_bias: 0.0,
            ..*state
        }
    }

    #[must_use]
    pub fn key(&self) -> Key {
        Key {
            key: self.state.hash(self.before_state()),
            beside: match self.guest {
                Some(Guest {
                    modes: Modes::Baked(b),
                    ..
                }) if b.depth.iter().any(|&d| d > 1) => {
                    b.depth.iter().fold(Fnv(Fnv::SEED), |h, &d| h.u32(d)).0
                }
                _ => 0,
            },
        }
    }

    /// The key of everything but the render state. The steps, their order, their width and the
    /// tags are those of the C before it.
    #[must_use]
    pub fn before_state(&self) -> u64 {
        let seed = Fnv(Fnv::SEED ^ self.salt);
        let programs = self
            .guest
            .as_ref()
            .map_or_else(|| seed.u32(0x4E46_4958), |g| g.add_to(seed));
        programs
            .u32(self.layout_mask)
            .u32(self.stride)
            .u32(self.format as u32)
            .u32(self.targets)
            .0
    }
}

impl Guest {
    fn add_to(&self, seed: Fnv) -> Fnv {
        let mut h = seed.u64(self.vertex);
        if let Some(bits) = self.branch_bits {
            h = h.tag(0xB8B8).u32(bits);
        }
        h = h.u64(self.fragment).u32(self.exports).u32(self.cube);
        if self.volume != 0 {
            h = h.u32(self.volume);
        }
        h = h.u32(self.vtex);
        if self.clip_planes != 0 {
            h = h.u32(self.clip_planes);
        }
        if self.bounds != 0 {
            h = h.u32(0x5A42_4400 | self.bounds);
        }
        match &self.modes {
            Modes::Dynamic {
                stacked_3d,
                variant,
            } => {
                h = h.u32(0x4459_4E54);
                let parts = [
                    (*stacked_3d, 0x3D3D),
                    (variant.layered, 0x1A7E),
                    (variant.msdf, 0x3D5F),
                ];
                for (units, tag) in parts {
                    if units != 0 {
                        h = h.tag(tag).u32(units);
                    }
                }
            }
            Modes::Baked(b) => {
                if b.unnorm != 0 {
                    h = h.u32(b.unnorm);
                    for [w, height] in b.dim {
                        h = h.u64(u64::from(w) | u64::from(height) << 32);
                    }
                }
                if b.biased != 0 {
                    h = h.tag(0xB1A5).u32(b.biased);
                }
                if b.gamma != 0 {
                    h = h.tag(0x6A33).u64(b.gamma);
                }
            }
        }
        if self.srgb_out {
            h = h.tag(0x5267).u32(1);
        }
        if self.shadow != 0 {
            h = h.u32(self.shadow).words(&self.shadow_func);
        }
        h
    }
}
