mod current;
mod pipelines;

use super::key::{Baked, Fnv, Guest, Identity, Modes};
use super::text::{Inputs, Variant, generate, sampled_units};
use crate::rsx::be_proxy::backend::Enum;
use crate::rsx::draw::render_state::RenderState;

fn baked(depth: u32) -> Identity {
    let mut modes = Baked {
        unnorm: 1,
        ..Baked::default()
    };
    modes.dim[0] = [8, 8];
    modes.depth[0] = depth;
    Identity {
        salt: 0,
        guest: Some(Guest {
            vertex: 1,
            branch_bits: None,
            fragment: 2,
            exports: 0,
            cube: 0,
            volume: 1,
            vtex: 0,
            clip_planes: 0,
            bounds: 0,
            modes: Modes::Baked(modes),
            srgb_out: false,
            shadow: 0,
            shadow_func: [0; 16],
        }),
        layout_mask: 1,
        stride: 16,
        format: 3,
        targets: 1,
        state: RenderState::default(),
    }
}

/// Two baked volumes of other depths have other text. The old key is the same for both.
#[test]
fn volumes_of_other_depths_are_other_pipelines() {
    let (a, b) = (baked(4).key(), baked(8).key());
    assert_eq!(a.key, b.key);
    assert_ne!(a, b);
    assert_eq!(baked(1).key().beside, 0);
}

#[test]
fn units_are_those_a_sampler_is_named_for() {
    let ps = "SamplerState rsx_samp[16]; a(rsx_samp[0]) b(rsx_samp[15]) c(rsx_samp[2])";
    assert_eq!(sampled_units(ps), 0x8005);
}

#[test]
fn the_built_in_pair_needs_no_programs() {
    let fixed = Inputs {
        fixed: 1,
        ..Inputs::default()
    };
    let text = generate(&fixed, &[], &[], Variant::default());
    assert!(text.ok());
    assert_eq!((text.constants, text.bounds), (0, 0));
}

/// Keys name shaders in caches that outlive a build, so their values may not change. The digest is
/// of the keys that agreed with the C's.
#[test]
fn keys_keep_their_values() {
    let mut state = Fnv(Fnv::SEED);
    let mut digest = Fnv(Fnv::SEED);
    for i in 0..4096 {
        let mut word = || {
            state = Fnv(state.0.rotate_left(23)).u64(i);
            state.0 >> 7
        };
        // Every optional part is there in some and missing in others.
        let mut maybe = || if word() & 1 == 0 { 0 } else { word() as u32 };
        let modes = if maybe() == 0 {
            Modes::Baked(Baked {
                unnorm: maybe(),
                dim: std::array::from_fn(|_| [maybe(), maybe()]),
                depth: std::array::from_fn(|_| maybe()),
                biased: maybe(),
                gamma: u64::from(maybe()) << 32 | u64::from(maybe()),
            })
        } else {
            Modes::Dynamic {
                stacked_3d: maybe(),
                variant: Variant {
                    layered: maybe(),
                    msdf: maybe(),
                },
            }
        };
        let guest = Guest {
            vertex: u64::from(maybe()) << 32 | 1,
            branch_bits: (maybe() != 0).then(&mut maybe),
            fragment: u64::from(maybe()) << 32 | 2,
            exports: maybe() & 0x4E,
            cube: maybe(),
            volume: maybe(),
            vtex: maybe(),
            clip_planes: maybe(),
            bounds: maybe() % 17,
            modes,
            srgb_out: maybe() != 0,
            shadow: maybe(),
            shadow_func: std::array::from_fn(|_| maybe() as u8),
        };
        let key = Identity {
            salt: u64::from(maybe()),
            guest: (i % 16 != 0).then_some(guest),
            layout_mask: maybe(),
            stride: maybe(),
            format: (maybe() % 12) as Enum,
            targets: maybe() % 5,
            state: RenderState {
                color_mask: maybe(),
                ..RenderState::default()
            },
        }
        .key();
        digest = digest.u64(key.key).u64(key.beside);
    }
    assert_eq!(digest.0, 15_169_636_543_461_538_987);
}
