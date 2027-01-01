//! What the worker already holds, on the render thread: a bind that repeats it is not queued.

use super::backend::{MAX_COLOR_TARGETS, MAX_TEXTURES, SamplerDesc};
use crate::rsx::draw::diag::view;

/// One texture unit of a bind, as it goes into the ring: only the units in the mask.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Unit {
    pub t: u32,
    pub s: SamplerDesc,
}

/// `bind_targets`' arguments, zero past `count`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Targets {
    pub count: u32,
    pub depth: u32,
    pub s: [u32; MAX_COLOR_TARGETS],
}

#[derive(Clone, Copy)]
struct TexSet {
    generation: u32,
    mask: u32,
    t: [u32; MAX_TEXTURES],
    s: [SamplerDesc; MAX_TEXTURES],
}

impl Default for TexSet {
    fn default() -> Self {
        Self {
            generation: 0,
            mask: 0,
            t: [0; MAX_TEXTURES],
            s: [SamplerDesc::default(); MAX_TEXTURES],
        }
    }
}

/// The last state sent of each kind. Handle-naming state is tied to the handle generation
/// (any free forgets it); plain values are kept until they change.
#[derive(Default)]
pub struct ShadowState {
    targets: Option<(u32, Targets)>,
    pipeline: Option<(u32, u32)>,
    /// Fragment, then vertex textures.
    tex: [TexSet; 2],
    viewport: Option<[f32; 4]>,
    scissor: Option<[u32; 4]>,
    stencil_ref: Option<u32>,
    half_rate: Option<u32>,
    bias: Option<[f32; 2]>,
    /// By bits, as the old code compared it.
    blend: Option<[u32; 4]>,
    /// The size of the last full vertex constant block, 0 for none: deltas apply only to it.
    pub vs_full_bytes: u32,
}

/// True when `slot` holds something other than `v`, which it then holds.
fn changed<T: PartialEq + Copy>(slot: &mut Option<T>, v: T) -> bool {
    if *slot == Some(v) {
        return false;
    }
    *slot = Some(v);
    true
}

/// The set bits of `mask`, lowest first.
pub fn bits(mask: u32) -> impl Iterator<Item = usize> {
    view::units(mask).map(|i| i as usize)
}

impl ShadowState {
    pub fn targets(&mut self, generation: u32, t: Targets) -> bool {
        changed(&mut self.targets, (generation, t))
    }

    pub fn pipeline(&mut self, generation: u32, p: u32) -> bool {
        changed(&mut self.pipeline, (generation, p))
    }

    /// `unit` gives each of the units of `mask`. Without samplers (`has_s` false) only the textures
    /// are compared, and the units carry the empty sampler.
    #[inline]
    pub fn textures(
        &mut self,
        vertex: bool,
        generation: u32,
        mask: u32,
        has_s: bool,
        unit: impl Fn(usize) -> Unit,
    ) -> bool {
        let set = &mut self.tex[usize::from(vertex)];
        let same = |i| {
            let u = unit(i);
            set.t[i] == u.t && (!has_s || set.s[i] == u.s)
        };
        if set.generation == generation && set.mask == mask && bits(mask).all(same) {
            return false;
        }
        set.generation = generation;
        set.mask = mask;
        for i in bits(mask) {
            Unit {
                t: set.t[i],
                s: set.s[i],
            } = unit(i);
        }
        true
    }

    pub fn viewport(&mut self, v: [f32; 4]) -> bool {
        changed(&mut self.viewport, v)
    }

    pub fn scissor(&mut self, v: [u32; 4]) -> bool {
        changed(&mut self.scissor, v)
    }

    pub fn stencil_ref(&mut self, v: u32) -> bool {
        changed(&mut self.stencil_ref, v)
    }

    pub fn half_rate(&mut self, on: u32) -> bool {
        changed(&mut self.half_rate, on)
    }

    pub fn depth_bias(&mut self, units: f32, factor: f32) -> bool {
        changed(&mut self.bias, [units, factor])
    }

    pub fn blend_color(&mut self, rgba: [f32; 4]) -> bool {
        changed(&mut self.blend, rgba.map(f32::to_bits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeats_are_dropped_until_a_free() {
        let mut s = ShadowState::default();
        let t = Targets {
            count: 1,
            depth: 3,
            s: [2, 0, 0, 0],
        };
        assert!(s.targets(1, t));
        assert!(!s.targets(1, t));
        assert!(s.targets(2, t), "a free forgets the targets");
        assert!(s.pipeline(2, 7));
        assert!(!s.pipeline(2, 7));
        assert!(s.pipeline(2, 8));
    }

    #[test]
    fn values_compare_like_the_old_code() {
        let mut s = ShadowState::default();
        assert!(s.viewport([0.0, 0.0, 1.0, 1.0]));
        assert!(!s.viewport([-0.0, 0.0, 1.0, 1.0]), "float compare: -0 is 0");
        assert!(s.viewport([f32::NAN; 4]));
        assert!(s.viewport([f32::NAN; 4]), "NaN never matches");
        assert!(s.blend_color([0.0; 4]));
        assert!(s.blend_color([-0.0, 0.0, 0.0, 0.0]), "blend compares bits");
        assert!(s.stencil_ref(0) && !s.stencil_ref(0));
        assert!(s.depth_bias(0.0, 0.0) && !s.depth_bias(0.0, 0.0));
        assert!(s.scissor([0, 0, 4, 4]) && !s.scissor([0, 0, 4, 4]));
    }

    #[test]
    fn textures_compare_only_the_mask() {
        let mut s = ShadowState::default();
        let a = Unit {
            t: 5,
            s: SamplerDesc {
                wrap_s: 1,
                ..SamplerDesc::default()
            },
        };
        let b = Unit { t: 6, ..a };
        // Unit 1 is not in the mask.
        let of = |low, high| move |i| [low, Unit { t: 9, ..a }, high][i];
        assert!(s.textures(false, 1, 0b101, true, of(a, b)));
        assert!(!s.textures(false, 1, 0b101, true, of(a, b)));
        let own = "vertex units are their own set";
        assert!(s.textures(true, 1, 0b101, true, of(a, b)), "{own}");
        let border = SamplerDesc { border: 2, ..a.s };
        let a2 = Unit { s: border, ..a };
        let every = "every sampler field counts";
        assert!(s.textures(false, 1, 0b101, true, of(a2, b)), "{every}");
        let bare = Unit {
            s: SamplerDesc::default(),
            ..a2
        };
        assert!(!s.textures(false, 1, 0b101, false, of(bare, b)));
        assert!(s.textures(false, 1, 0b001, true, of(a2, b)), "another mask");
        let generation = "another generation";
        assert!(s.textures(false, 2, 0b001, true, of(a2, b)), "{generation}");
    }
}
