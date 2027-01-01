use super::begin::{Next, Splits};
use super::bound::{BLOCK, Bindings, CONSTANTS, Draw, Dynamic, Indices, Views};
use super::clears::{Clears, Target, Value};
use super::copies::Rect;
use super::draw::vertex_block;
use super::framebuffers::{Framebuffers, Key};
use super::inputs::{Inputs, Scene, alike};
use super::objects::{Axes, Kind, LIMIT, Object, Objects, scaled};
use super::passes::{Pass, Passes};
use super::samplers::{Quality, Samplers, info};
use super::sets::{self, Sets};
use super::snapshots::Dumps;
use super::state::motion_key;
use super::stores::Stores;
use super::table::end_of;
use super::textures::{R16, R16G16, colour_format, decoded, format};
use crate::rsx::be_proxy::backend::SamplerDesc;
use crate::rsx::vulkan::stamps;
use ash::vk::{self, Handle, ImageAspectFlags as Aspects};
use std::cell::Cell;

/// A mipmapped, linear world texture.
const WORLD: SamplerDesc = SamplerDesc {
    min_linear: 1,
    mag_linear: 1,
    mip_linear: 0,
    mip_present: 1,
    wrap_s: 1,
    wrap_t: 2,
    wrap_r: 6,
    pad: 0,
    min_lod: 0.0,
    max_lod: 8.0,
    border: 0,
};

const FINE: Quality = Quality {
    anisotropy: 16.0,
    trilinear: true,
};

#[test]
fn the_options_are_for_mipmapped_textures_alone() {
    let i = info(&WORLD, FINE);
    assert_eq!(i.mipmap_mode, vk::SamplerMipmapMode::LINEAR);
    assert_eq!((i.anisotropy_enable, i.max_anisotropy), (vk::TRUE, 16.0));
    let one_level = SamplerDesc {
        mip_present: 0,
        ..WORLD
    };
    let by_the_point = SamplerDesc {
        min_linear: 0,
        ..WORLD
    };
    for d in [one_level, by_the_point] {
        let i = info(&d, FINE);
        assert_eq!(i.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
        assert_eq!((i.anisotropy_enable, i.max_anisotropy), (vk::FALSE, 1.0));
    }
    assert_eq!(info(&one_level, FINE).max_lod.to_bits(), 0);
}

#[test]
fn wraps_and_borders() {
    let i = info(&WORLD, Quality::default());
    assert_eq!(i.address_mode_u, vk::SamplerAddressMode::REPEAT);
    assert_eq!(i.address_mode_v, vk::SamplerAddressMode::MIRRORED_REPEAT);
    assert_eq!(i.address_mode_w, vk::SamplerAddressMode::CLAMP_TO_EDGE);
    let border = |argb| {
        let i = info(
            &SamplerDesc {
                wrap_s: 4,
                border: argb,
                ..WORLD
            },
            Quality::default(),
        );
        (i.address_mode_u, i.border_color)
    };
    let to_border = vk::SamplerAddressMode::CLAMP_TO_BORDER;
    let white = (to_border, vk::BorderColor::FLOAT_OPAQUE_WHITE);
    assert_eq!(border(0xFFFF_FFFF), white);
    assert_eq!(border(0x00FF_FFFF), white);
    let black = vk::BorderColor::FLOAT_OPAQUE_BLACK;
    assert_eq!(border(0xFF00_0000), (to_border, black));
    let clear = vk::BorderColor::FLOAT_TRANSPARENT_BLACK;
    assert_eq!(border(0), (to_border, clear));
    let grey = border(0xFF80_8080);
    assert_eq!(grey.0, vk::SamplerAddressMode::CLAMP_TO_EDGE);
}

#[test]
fn a_state_is_made_once() {
    let next = Cell::new(1);
    let make = |_: &vk::SamplerCreateInfo<'_>| {
        next.set(next.get() + 1);
        Some(vk::Sampler::from_raw(next.get()))
    };
    let mut s = Samplers::default();
    let mut units = [WORLD; 16];
    units[2].wrap_s = 3;
    units[3].wrap_s = 5;
    let mut out = [vk::Sampler::null(); 16];
    assert_eq!(s.of_units(&units, 0b111, &mut out, make), 0b101);
    assert_eq!(out[0], out[1]);
    assert_ne!(out[0], out[2]);
    assert_eq!(out[3], vk::Sampler::null());
    let before = out;
    assert_eq!(s.of_units(&units, 0b111, &mut out, make), 0);
    assert_eq!((out, next.get()), (before, 3));
    s.set(FINE);
    assert_eq!(s.of_units(&units, 0b111, &mut out, make), 0b101);
    assert_ne!(out[0], before[0]);
    // One the driver refuses is asked for again.
    assert_eq!(s.of_units(&units, 0b1000, &mut out, |_| None), 0);
    assert_eq!(s.of_units(&units, 0b1000, &mut out, make), 0b1000);
}

fn pass(targets: u32, floats: u32, depth_only: u32, clear: u32) -> Pass {
    Pass {
        targets,
        floats,
        depth_only,
        clear,
    }
}

#[test]
fn every_pass_has_its_own_place() {
    let mut all = Passes::default();
    let mut next = 0;
    for (targets, floats) in [(1, 0), (4, 0), (1, 1), (4, 1)] {
        for (depth_only, clear) in [(0, 0), (1, 0), (0, 255), (1, 255)] {
            next += 1;
            let p = pass(targets, floats, depth_only, clear);
            let made = all.get(p, |_| Some(vk::RenderPass::from_raw(next)));
            assert_eq!(made.as_raw(), next);
            assert_eq!(all.get(p, |_| unreachable!()), made);
        }
    }
    assert_eq!(all.made().count() as u64, next);
    for p in [
        pass(0, 0, 0, 0),
        pass(5, 0, 0, 0),
        pass(1, 2, 0, 0),
        pass(1, 0, 0, 256),
    ] {
        assert_eq!(all.get(p, |_| unreachable!()), vk::RenderPass::null());
    }
}

fn key(colour: u32, depth: u32) -> Key {
    Key {
        objects: [colour, 0, 0, 0, depth],
        targets: 1,
        ..Key::default()
    }
}

#[test]
fn framebuffers_go_with_their_targets() {
    let next = Cell::new(0);
    let make = |_: &Key| {
        next.set(next.get() + 1);
        Some(vk::Framebuffer::from_raw(next.get()))
    };
    let mut all = Framebuffers::default();
    let a = all.get(&key(1, 9), make);
    let b = all.get(&key(2, 9), make);
    let c = all.get(&key(2, 8), make);
    assert_eq!(all.get(&key(1, 9), make), a);
    assert!(!all.drop_using(8, a));
    assert_eq!(all.get(&key(2, 9), make), b);
    assert_ne!(all.get(&key(2, 8), make), c);
    assert!(all.drop_using(9, b));
    assert_eq!(all.len(), 1);
    // Another view of the same target is another framebuffer.
    let mut other = key(2, 8);
    other.views[0] = vk::ImageView::from_raw(5);
    all.get(&other, make);
    assert_eq!(all.len(), 2);
    for i in 10..100 {
        all.get(&key(i, 0), make);
        assert!(all.len() <= 64);
    }
}

fn target(object: u32, size: [u32; 2]) -> Target {
    Target {
        image: vk::Image::from_raw(u64::from(object)),
        object,
        size,
    }
}

const ALL: Aspects = Aspects::from_raw(Aspects::DEPTH.as_raw() | Aspects::STENCIL.as_raw());
const BIG: [u32; 2] = [1280, 720];
const SCENE: [u32; 2] = [960, 704];

fn far(stencil: u8) -> Value {
    Value {
        depth: 1.0,
        stencil,
        ..Value::default()
    }
}

/// Into colour 1 and depth 9.
const SCENE_PASS: Next = Next {
    targets: 1,
    floats: 0,
    depth_only: 0,
    depth_free: 0,
    objects: [1, 9, 0, 0, 0],
};

#[test]
fn a_pass_over_the_whole_target_makes_its_clear() {
    let mut c = Clears::new(true);
    c.add(target(1, SCENE), Aspects::COLOR, &Value::default());
    c.add(target(9, SCENE), ALL, &far(3));
    let (taken, alone) = c.for_pass(&SCENE_PASS, SCENE);
    assert_eq!((taken.mask, alone.len()), (1 | 16 | 32, 0));
    // SAFETY: the depth's value was written as one.
    let depth = unsafe { taken.values[1].depth_stencil };
    assert_eq!(
        (depth.depth.to_bits(), depth.stencil),
        (1.0f32.to_bits(), 3)
    );
    assert_eq!(c.took(&SCENE_PASS, SCENE), 2);
    assert!(!c.any(None));
    // A shadow map's pass leaves its colours alone.
    c.add(target(1, SCENE), Aspects::COLOR, &Value::default());
    let shadow = Next {
        depth_only: 1,
        ..SCENE_PASS
    };
    assert_eq!(c.for_pass(&shadow, SCENE).0.mask, 0);
    assert!(c.any(Some(1)) && !c.any(Some(9)));
}

#[test]
fn a_smaller_pass_makes_a_clear_the_rest_has_already() {
    let mut c = Clears::new(true);
    let depth = target(9, BIG);
    c.add(depth, ALL, &far(0));
    // The rest of the image isn't known to be clear yet: on its own.
    let (taken, alone) = c.for_pass(&SCENE_PASS, SCENE);
    assert_eq!((taken.mask, alone.len()), (0, 1));
    assert_eq!((alone[0].target, alone[0].aspects), (depth, ALL));
    c.drawn(9, SCENE);
    c.add(depth, Aspects::DEPTH, &far(0));
    assert_eq!(c.for_pass(&SCENE_PASS, SCENE).0.mask, 16);
    assert_eq!(c.took(&SCENE_PASS, SCENE), 1);
    c.drawn(9, SCENE);
    // Another value isn't there already.
    c.add(depth, Aspects::DEPTH, &Value::default());
    assert_eq!(c.for_pass(&SCENE_PASS, SCENE).1.len(), 1);
    // Nor any, once a larger pass or a copy wrote past the area.
    for past in [true, false] {
        c.add(depth, Aspects::DEPTH, &far(0));
        assert_eq!(c.alone(None).len(), 1);
        if past {
            c.drawn(9, [961, 1]);
        } else {
            c.written(9);
        }
        c.add(depth, Aspects::DEPTH, &far(0));
        assert_eq!(c.for_pass(&SCENE_PASS, SCENE).1.len(), 1);
    }
    // A pass larger than the image doesn't make it either.
    c.add(depth, Aspects::DEPTH, &far(0));
    assert!(c.in_pass(&SCENE_PASS, [2000, 2000]).is_none());
    assert!(c.any(Some(9)));
}

#[test]
fn an_open_pass_makes_all_its_clears_or_none() {
    let mut c = Clears::new(true);
    c.add(target(1, SCENE), Aspects::COLOR, &Value::default());
    c.add(target(9, BIG), Aspects::DEPTH, &far(0));
    assert!(c.in_pass(&SCENE_PASS, SCENE).is_none());
    assert!(c.any(Some(1)) && c.any(Some(9)));
    assert_eq!(c.alone(Some(9)).len(), 1);
    let clears = c.in_pass(&SCENE_PASS, SCENE).unwrap();
    assert_eq!((clears.len(), clears[0].0), (1, 0));
    assert_eq!(clears[0].1.target.object, 1);
    assert!(!c.any(None));
}

#[test]
fn a_stencil_comes_back_for_the_draw_that_uses_it() {
    let mut c = Clears::new(true);
    let depth = target(9, SCENE);
    c.add(depth, ALL, &far(0));
    // A clear of the stencil alone takes its part of the waiting one with it.
    assert!(c.stencil_is(depth, 7));
    assert_eq!(c.for_pass(&SCENE_PASS, SCENE).0.mask, 16);
    c.took(&SCENE_PASS, SCENE);
    assert!(!c.stencil_used(9));
    c.use_stencil(depth);
    assert!(c.stencil_used(9));
    let clears = c.alone(None);
    assert_eq!(
        (clears[0].aspects, clears[0].value.stencil),
        (Aspects::STENCIL, 7)
    );
    c.use_stencil(depth);
    assert!(!c.any(None));
    // Superseded whole: nothing waits any more.
    assert!(c.stencil_is(depth, 1));
    c.use_stencil(depth);
    assert!(c.any(None) && c.stencil_is(depth, 2) && !c.any(None));
    // Without the short cut every pass keeps it, and a clear of it is a clear.
    let mut c = Clears::new(false);
    assert!(!c.stencil_is(depth, 7) && c.stencil_used(9));
}

#[test]
fn a_target_takes_its_clear_with_it() {
    let mut c = Clears::new(true);
    c.add(target(1, SCENE), Aspects::COLOR, &Value::default());
    c.add(target(2, SCENE), Aspects::COLOR, &Value::default());
    c.forget(1);
    c.forget(5);
    let left: Vec<_> = c.alone(None).iter().map(|c| c.target.object).collect();
    assert_eq!(left, [2]);
}

#[test]
fn a_set_whose_passes_split_is_learnt() {
    let mut s = Splits::default();
    let sky = Next {
        depth_free: 1,
        objects: [1, 0, 0, 0, 0],
        ..SCENE_PASS
    };
    let other = Next {
        objects: [2, 9, 0, 0, 0],
        ..SCENE_PASS
    };
    s.learn(&sky);
    s.learn(&other);
    s.learn(&SCENE_PASS);
    assert!(!s.has(&[1]) && !s.has(&[2]));
    s.learn(&sky);
    s.learn(&SCENE_PASS);
    assert!(s.has(&[1]) && !s.has(&[2]) && !s.has(&[1, 2]));
}

#[test]
fn a_vertex_block_goes_in_the_order_its_program_reads() {
    let given: Vec<u8> = (0..BLOCK).map(|i| (i / 16 % 251) as u8 + 1).collect();
    let mut to = vec![0xEE; BLOCK];
    vertex_block(&mut to, Some(&given), 0, None);
    assert_eq!(to, given);
    // The transform, then as many constants as it reads.
    vertex_block(&mut to[..96], Some(&given), 96, None);
    assert_eq!(to[..32], given[CONSTANTS..]);
    assert_eq!(to[32..96], given[..64]);
    // One that isn't whole can't be put in that order.
    vertex_block(&mut to, Some(&given[..64]), BLOCK, None);
    assert!(to.iter().all(|&b| b == 0));
    let mut to = [0xEE; 16];
    vertex_block(&mut to, None, 0, None);
    assert_eq!(to, [0; 16]);
}

#[test]
fn last_frames_constants_follow_the_block() {
    let given = vec![7; BLOCK];
    let before = vec![9; 48];
    for reordered in [0, 64] {
        let mut to = vec![0xEE; BLOCK + CONSTANTS];
        vertex_block(&mut to, Some(&given), reordered, Some(&before));
        let read = if reordered == 0 { BLOCK } else { reordered };
        assert!(to[..read].iter().all(|&b| b == 7));
        assert_eq!(to[BLOCK..BLOCK + 48], before[..]);
        assert!(to[BLOCK + 48..].iter().all(|&b| b == 0));
    }
}

#[test]
fn what_is_drawn_from() {
    let own = [0u32; 6];
    let mut d = Draw {
        index_count: 6,
        ..Draw::default()
    };
    assert_eq!(d.indices(), Indices::None);
    d.indices = own.as_ptr().cast();
    assert_eq!(d.indices(), Indices::Own(24));
    d.guest_indices = 1;
    assert_eq!(d.indices(), Indices::Own(12));
    // A mesh has its indices with it, unless the draw brings its own.
    d.mesh = 3;
    assert_eq!(d.indices(), Indices::Mesh);
    d.own_indices = 1;
    assert_eq!(d.indices(), Indices::Own(12));
    d.index_count = 0;
    assert_eq!(d.indices(), Indices::None);
}

#[test]
fn the_state_is_in_the_targets_pixels() {
    let mut b = Bindings {
        jitter: [0.25, -0.25],
        bias: [2.0, 3.0],
        stencil: 0x1FF,
        ..Bindings::default()
    };
    let s = Dynamic::of(&b, [1920, 1408], [2.0, 2.0]);
    assert_eq!(
        s.viewport.map(f32::to_bits),
        [0.25, -0.25, 1920.0, 1408.0f32].map(f32::to_bits)
    );
    assert_eq!((s.scissor, s.stencil), ([0, 0, 1920, 1408], 0xFF));
    assert_eq!(s.bias.map(f32::to_bits), [2.0, 6.0f32].map(f32::to_bits));
    b.jitter = [0.0; 2];
    b.viewport = [10.0, 20.0, 300.0, 200.0];
    b.scissor = [5, 700, 4096, 4096];
    // Not until they are set.
    assert_eq!(
        Dynamic::of(&b, [960, 704], [1.0; 2]).scissor,
        [0, 0, 960, 704]
    );
    (b.has_viewport, b.has_scissor) = (1, 1);
    let s = Dynamic::of(&b, [1440, 1408], [1.5, 2.0]);
    assert_eq!(
        s.viewport.map(f32::to_bits),
        [15.0, 40.0, 450.0, 400.0f32].map(f32::to_bits)
    );
    // 7.5 rounds up, and the rest ends with the target.
    assert_eq!(s.scissor, [8, 1400, 1432, 8]);
    b.scissor = [2000, 0, 10, 10];
    assert_eq!(
        Dynamic::of(&b, [1440, 1408], [1.0; 2]).scissor,
        [1440, 0, 0, 10]
    );
}

#[test]
fn a_draw_covers_its_target_to_half_a_pixel() {
    let size = [1440, 1408];
    let scale = [1.5, 2.0];
    let mut b = Bindings::default();
    assert!(b.covers(size, scale));
    b.viewport = [0.0, 0.0, 960.0, 704.0];
    b.scissor = [0, 0, 960, 704];
    (b.has_viewport, b.has_scissor) = (1, 1);
    assert!(b.covers(size, scale));
    b.scissor[3] = 703;
    assert!(!b.covers(size, scale));
    // One that goes past the target ends with it.
    b.scissor = [0, 0, 4096, 4096];
    assert!(b.covers(size, scale));
    b.viewport[2] = 959.8;
    assert!(b.covers(size, scale));
    b.viewport[2] = 959.0;
    assert!(!b.covers(size, scale));
    b.viewport = [1.0, 0.0, 960.0, 704.0];
    assert!(!b.covers(size, scale));
    // One without an area is the whole target.
    b.viewport = [0.0; 4];
    assert!(b.covers(size, scale));
}

#[test]
fn the_scene_is_the_largest_depth_at_its_fullest() {
    let mut s = Scene::default();
    s.drawn(1, 5, || 0, None);
    assert!(!s.is_better(1), "a shadow map isn't the scene");
    s.drawn(1, 6, || 100, Some([40, 30]));
    s.drawn(1, 6, || unreachable!(), Some([50, 20]));
    s.drawn(1, 7, || 100, Some([90, 90]));
    assert!(s.is_better(1));
    assert!(!s.is_better(2));
    let mut same = Scene::default();
    same.drawn(1, 6, || 100, Some([50, 30]));
    same.drawn(1, 6, || 100, Some([0, 0]));
    assert_eq!(s, same);
    // A larger one takes its place, and starts over.
    s.drawn(1, 8, || 200, None);
    let mut same = Scene::default();
    same.drawn(1, 8, || 200, None);
    assert_eq!(s, same);
    s.cleared();
    assert!(!s.is_better(1));
    s.drawn(1, 8, || unreachable!(), Some([10, 10]));
    assert!(s.is_better(1));
    // Another frame finds its own.
    s.drawn(2, 8, || 0, None);
    assert!(!s.is_better(2));
}

#[test]
fn a_history_is_of_the_scenes_shape() {
    assert!(alike([960, 704], [1920, 1408]));
    assert!(alike([960, 704], [1280, 940]));
    assert!(!alike([1024, 1024], [960, 704]));
    assert!(!alike([960, 704], [0, 0]));
}

#[test]
fn an_input_that_goes_is_bound_no_more() {
    let mut i = Inputs::default();
    i.bound = [4, 5, 4, 0, 6, 7, 8];
    i.released(0);
    i.released(4);
    assert_eq!(i.bound, [0, 5, 0, 0, 6, 7, 8]);
}

/// What a set with these is found by.
fn contents(v: &Views, stores: &Stores, unit: SamplerDesc, made: u32) -> u64 {
    sets::contents([16, 16], v, stores, (&[unit; _], made))
}

#[test]
fn a_set_is_for_its_views_and_its_samplers() {
    let mut v = Views::default();
    let of = |v: &Views, unit, made| contents(v, &Stores::default(), unit, made);
    let (plain, other) = (SamplerDesc::default(), WORLD);
    let was = of(&v, plain, 0);
    assert_eq!(of(&v, other, 0), was, "no unit has a texture");
    let mut others = vec![was, of(&v, plain, 1)];
    (v.textures[2], v.used) = (vk::ImageView::from_raw(0xC_4560), 1 << 2);
    others.extend([of(&v, plain, 0), of(&v, other, 0)]);
    v.stored[1] = vk::ImageView::from_raw(0xC_4570);
    others.push(of(&v, plain, 0));
    others.sort_unstable();
    others.dedup();
    assert_eq!(others.len(), 5);

    let set = vk::DescriptorSet::from_raw;
    let mut s = Sets::default();
    // Nine that want the same place: the last two share one, and the one looked up is never lost.
    let key = |i: u64| 1 + i * sets::KEPT as u64;
    for i in 0..9 {
        let place = s.find(key(i), 0, 1).unwrap_err();
        s.keep(0, place, key(i), set(i + 1));
        assert_eq!(s.find(key(i), 0, 1), Ok(set(i + 1)));
    }
    assert_eq!(s.find(key(0), 0, 1), Ok(set(1)));
    assert!(s.find(key(7), 0, 1).is_err());
}

#[test]
fn a_slot_keeps_its_sets_until_its_pool_starts_again() {
    let set = vk::DescriptorSet::from_raw;
    let mut s = Sets::default();
    let place = s.find(5, 1, 7).unwrap_err();
    s.keep(1, place, 5, set(3));
    assert_eq!(s.find(5, 1, 7), Ok(set(3)));
    assert!(s.find(5, 0, 6).is_err(), "another slot's");
    assert_eq!(s.find(5, 1, 7), Ok(set(3)));
    assert!(s.find(5, 1, 8).is_err(), "the pool was emptied");
}

#[test]
fn a_handle_that_comes_back_for_another_view_is_not_the_same() {
    let view = vk::ImageView::from_raw(0xA_BCD0);
    let mut v = Views::default();
    (v.textures[3], v.used) = (view, 1 << 3);
    let of = |v: &Views, rooms| {
        let states = (&[SamplerDesc::default(); _], 0);
        sets::contents(rooms, v, &Stores::default(), states)
    };
    let was = of(&v, [16, 16]);
    assert_eq!(of(&v, [16, 16]), was);
    assert_ne!(of(&v, [16, 32]), was);
    v.cubes = 8;
    assert_ne!(of(&v, [16, 16]), was);
    v.cubes = 0;
    stamps::gone(view);
    assert_ne!(of(&v, [16, 16]), was);
}

#[test]
fn a_handle_that_comes_back_for_another_buffer_is_not_the_same() {
    for i in 0..2 {
        let buffer = vk::Buffer::from_raw(0xB_1230 + i);
        let mut stores = Stores::default();
        [&mut stores.lights, &mut stores.motion][i as usize].buffer = buffer;
        let of = || contents(&Views::default(), &stores, SamplerDesc::default(), 0);
        let was = of();
        assert_eq!(of(), was);
        stamps::gone(buffer);
        assert_ne!(of(), was);
    }
}

#[test]
fn a_number_is_free_again_once_its_object_goes() {
    let mut all = Objects::default();
    let first = all.free().unwrap();
    assert_eq!(first, 1, "0 is none");
    all.at_mut(first).kind = Kind::Texture;
    let second = all.free().unwrap();
    assert_eq!(second, 2);
    all.at_mut(second).kind = Kind::Colour;
    let was = all.generation;
    *all.at_mut(first) = Object::default();
    assert_eq!(all.free(), Some(3), "the search goes on from the last one");
    assert_ne!(
        all.generation, was,
        "what was bound under a number may be another's"
    );
    for n in 3..LIMIT {
        all.at_mut(n).kind = Kind::Texture;
    }
    assert_eq!(all.free(), Some(first), "and comes round");
    all.at_mut(first).kind = Kind::View;
    assert_eq!(all.free(), None);
    assert_eq!(all.at(LIMIT).kind, Kind::Free, "past the end is none");
}

#[test]
fn a_shadow_map_has_a_scale_of_its_own() {
    assert_eq!(scaled([960, 704], [1.0, 1.0]), [960, 704]);
    assert_eq!(scaled([961, 703], [1.5, 0.5]), [1442, 352]);
    let map = Object {
        scale: 4.0,
        ..Object::default()
    };
    let axes = Axes {
        scene: [2.0; 2],
        shown: [3.0, 2.5],
        picture: [1280, 720],
    };
    assert_eq!(map.pixels([256, 10], &axes), [1024, 40]);
    assert_eq!(Object::default().pixels([256, 10], &axes), [512, 20]);
    let shown = Object {
        guest: [1280, 720],
        ..Object::default()
    };
    assert_eq!(shown.pixels([256, 10], &axes), [768, 25]);
    // A depth of the picture's size is still the scene's, unless it is the one for what is drawn over it.
    let mut depth = Object {
        kind: Kind::Depth,
        ..shown
    };
    assert_eq!(depth.pixels([256, 10], &axes), [512, 20]);
    depth.sharp = 1;
    assert_eq!(depth.pixels([256, 10], &axes), [768, 25]);
    let own = Object {
        size: [64, 32],
        ..Object::default()
    };
    assert_eq!(own.guest_size(), [64, 32], "the image's unless it differs");
}

#[test]
fn a_part_keeps_its_edges_at_another_scale() {
    let part = Rect {
        at: [1, 2],
        size: [3, 5],
    };
    assert_eq!(part.end_in([4, 7]), Some([4, 7]));
    assert_eq!(part.end_in([3, 7]), None);
    assert_eq!(Rect::whole([0, 5]).end_in([9, 9]), None, "no pixels");
    let far = Rect {
        at: [u32::MAX, 0],
        size: [2, 1],
    };
    assert_eq!(far.end_in([u32::MAX; 2]), None, "no wrapping round");
    // Two that touch still do: each is from corner to corner, not a rounded size.
    let to = |p| scaled(p, [1.5, 1.5]);
    let next = Rect {
        at: [4, 2],
        size: [1, 5],
    };
    let (a, b) = (part.mapped(to), next.mapped(to));
    assert_eq!(a.at[0] + a.size[0], b.at[0]);
}

#[test]
fn a_format_the_gpu_lacks_is_decoded() {
    use vk::Format as F;
    let all = |_| true;
    for f in 1..=16 {
        assert_eq!(decoded(f, true, all), format(f).map(|f| (0, f)), "{f}");
    }
    assert_eq!(decoded(0, true, all), None);
    let kinds = [4, 5, 6].map(|f| decoded(f, false, all).map(|(soft, to)| (soft, to.vulkan)));
    assert_eq!(kinds, [1, 2, 3].map(|k| Some((k, F::R8G8B8A8_UNORM))));
    let none = |_| false;
    let wide = [R16, R16G16].map(|f| decoded(f, true, none).map(|(soft, to)| (soft, to.vulkan)));
    assert_eq!(
        wide,
        [Some((4, F::R16_SFLOAT)), Some((4, F::R16G16_SFLOAT))]
    );
    assert_eq!(colour_format(3), Some((F::R8G8B8A8_UNORM, 4)));
    assert_eq!(colour_format(10), Some((F::R16G16B16A16_SFLOAT, 8)));
    assert_eq!(colour_format(11), None, "no pass draws into it");
}

#[test]
fn a_dump_is_of_each_size_once() {
    let mut off = Dumps::new(None);
    assert_eq!(off.wants([8, 8], [8, 8]), None);
    let mut two = Dumps::new(Some("/tmp/z,1"));
    assert_eq!(two.wants([8, 8], [8, 8]), None, "skipped");
    let name = two.wants([8, 8], [16, 16]);
    assert_eq!(name.as_deref(), Some("/tmp/z/z_8x8_16x16.pgm"));
    assert_eq!(two.wants([8, 8], [32, 32]), None, "had");
    assert!(two.wants([4, 8], [4, 8]).is_some());
}

#[test]
fn pieces_of_a_mesh_stay_in_its_indices() {
    assert_eq!(end_of(&[[0, 30], [90, 30], [30, 6]], 120), Some(120));
    assert_eq!(end_of(&[[0, 30], [90, 31]], 120), None);
    assert_eq!(end_of(&[[u32::MAX, 2]], u32::MAX), None, "it wraps");
}

#[test]
fn a_draws_motion_is_its_own() {
    // FNV-1a over whole words, as the draws of a recording were keyed.
    let key = motion_key([1, 0, 3, 6]);
    assert_eq!(key, motion_key([1, 0, 3, 6]));
    for other in [
        [2, 0, 3, 6],
        [1, 1, 3, 6],
        [1, 0, 4, 6],
        [1, 0, 3, 7],
        [0, 1, 3, 6],
    ] {
        assert_ne!(key, motion_key(other));
    }
}
