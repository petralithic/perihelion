//! One descriptor set for each combination of textures and samplers. Where the constant blocks are is said
//! as a set is bound, so draws with the same textures share one: a set written for every draw was about 6%
//! of the drawing thread.
//!
//! A batch's slot keeps its sets for its later batches. A set is found by the views written to it, each with
//! its [stamp](crate::rsx::vulkan::stamps), and by its samplers' states: a number can come to stand for
//! another image. A frame has some 2,800 combinations in 11,000 draws, and all but a few hundred are there.

use super::bound::{Views, units};
use super::samplers as states;
use super::stores::Stores;
use crate::rsx::be_proxy::backend::{MAX_TEXTURES, SamplerDesc};
use crate::rsx::vulkan::batches::{SETS, SLOTS};
use crate::rsx::vulkan::stamps;
use ash::vk::{self, DescriptorType as T, Handle};

/// Where the guest programs look (`rsx_shader_spirv.h`'s registers and the frame inputs'; [`layout`](crate::rsx::vulkan::layout)
/// is made of them).
pub mod at {
    pub const BLOCKS: [u32; 2] = [0, 1];
    /// `register(tN)` is this and N.
    pub const TEXTURES: u32 = 16;
    pub const SAMPLERS: u32 = 48;
    /// `rsx_texcube[16] : register(t48)`: a program's cube units, from a second array.
    pub const CUBES: u32 = 64;
    /// The material maps of a replacement that is unit 0 of the draw (`texture_maps`), sampled with its sampler:
    /// `t20` its normal map, `t21` roughness and metal, `t22` emitted light.
    pub const MAPS: [u32; 3] = [36, 37, 38];
    /// Frame inputs for replacement pixel shaders. `t60` the pass's depth as an R32F copy. `t61` the first colour
    /// target as it was before the draw, read with Load: a 17th sampler is past Metal's 16 a stage. `t62` and `t59`
    /// the first and second texture a replacement kept earlier in the frame (`RSX_KEEP_UNIT_<n>`). `t64`
    /// `rsx_history`, the program's first colour target as its own draw left it last frame, before a HUD draws over it;
    /// while a frame has such a draw, the next frame's depth-tested colour draws are offset by a sub-pixel jitter.
    ///
    /// As `Views::inputs` and `inputs::at`.
    pub const INPUTS: [u32; 5] = [76, 77, 78, 75, 80];
    /// `RWTexture2D<float4>`, rgba8. `rsx_history_out`: a temporal pass stores the colour it returns there, so next
    /// frame's history needs no copy of its target. `rsx_hdr_gain`: with HDR output, the final pass stores its
    /// picture from before the HUD, and in alpha how far each pixel's highlight goes past paper white, 0 to 1 of the
    /// display's headroom; the presentation pass brightens a pixel by it where the frame still shows that picture.
    ///
    /// As `Views::stored`.
    pub const STORED: [u32; 2] = [74, 81];
    /// `RWByteAddressBuffer rsx_fx_lights`, which bright particles add to and a later full-screen pass reads
    /// ([`frame_fx`](crate::rsx::frame_fx)). In bytes: 0 the frame count, 4 the time in ms; 16 the open frame's 8
    /// tiles of 8 words; then 8 earlier frames of 72 words each (its time in ms, 7 spare, its 8 tiles); then 256
    /// bytes that shaders use to hand values to later passes of the same frame.
    pub const LIGHTS: u32 = 79;
    /// `RWByteAddressBuffer rsx_velocity`: a scene pipeline's velocity twin writes how far each pixel moved since
    /// last frame, and a blur pass reads it ([`velocity`](crate::rsx::velocity)).
    pub const MOTION: u32 = 73;
}

/// Of a slot's sets: twice what its pool holds.
pub(super) const KEPT: usize = 2 * SETS as usize;
/// How far from its own place a set may be.
const NEAR: usize = 8;

/// A set by its [`contents`], 0 for none.
type Kept = (u64, vk::DescriptorSet);
const NONE: Kept = (0, vk::DescriptorSet::null());

/// Each slot's, and the filling of its pool they are from.
pub struct Sets([(u32, Box<[Kept]>); SLOTS]);

impl Default for Sets {
    fn default() -> Self {
        Self(std::array::from_fn(|_| (0, vec![NONE; KEPT].into())))
    }
}

impl Sets {
    /// The set a batch of the slot wrote with these `contents`, or the place for one.
    pub fn find(
        &mut self,
        contents: u64,
        slot: usize,
        filling: u32,
    ) -> Result<vk::DescriptorSet, usize> {
        let (of, sets) = &mut self.0[slot];
        if *of != filling {
            *of = filling;
            sets.fill(NONE);
        }
        let first = (contents ^ (contents >> 32)) as usize;
        for place in (first..first + NEAR).map(|p| p % KEPT) {
            match sets[place] {
                (k, set) if k == contents => return Ok(set),
                (0, _) => return Err(place),
                _ => {}
            }
        }
        // With others in every place near, the last gives way. Its set stays in the pool.
        Err((first + NEAR - 1) % KEPT)
    }

    pub fn keep(&mut self, slot: usize, place: usize, contents: u64, set: vk::DescriptorSet) {
        self.0[slot].1[place] = (contents, set);
    }
}

/// Of all that [`write`] is given but what stays as long as the pool does: for the samplers their states,
/// and `made`, which is another whenever those that exist are ([`Samplers::times`]). Never 0.
///
/// [`Samplers::times`]: super::samplers::Samplers::times
pub(super) fn contents(
    rooms: [u32; 2],
    v: &Views,
    stores: &Stores,
    (samplers, made): (&[SamplerDesc; MAX_TEXTURES], u32),
) -> u64 {
    let mut key = u64::from(rooms[0]) << 32 | u64::from(rooms[1]);
    let mut mix = |v: u64| {
        key = (key ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        key ^= key >> 32;
    };
    // A handle and its stamp at once: no driver's handles go by their top bits alone.
    let of = |raw: u64, stamp: u32| raw ^ u64::from(stamp).rotate_right(20);
    mix(u64::from(v.cubes) << 32 | u64::from(v.used));
    mix(made.into());
    for b in [stores.lights.buffer, stores.motion.buffer] {
        mix(of(b.as_raw(), stamps::of(b)));
    }
    for &view in v.inputs.iter().chain(&v.stored).chain(&v.maps) {
        mix(of(view.as_raw(), stamps::of(view)));
    }
    for i in units(v.used) {
        let view = v.textures[i];
        mix(of(view.as_raw(), stamps::of(view)));
        mix(states::key(&samplers[i]));
    }
    key | 1
}

/// Writes `set`: blocks of `rooms` bytes in `arena`, and `v` read through `samplers`, null for the
/// stand-in.
///
/// # Safety
/// `set` is the guest layout's, with `cubes` or without, and in no use; what is written to it is live.
pub(super) unsafe fn write(
    device: &ash::Device,
    set: vk::DescriptorSet,
    (arena, rooms): (vk::Buffer, [u32; 2]),
    v: &Views,
    stores: &Stores,
    samplers: &[vk::Sampler; MAX_TEXTURES],
    cubes: bool,
) {
    let image = |view| {
        vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)
    };
    let buffer = |buffer, range| {
        [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .range(range)]
    };
    let is_cube = |i: usize| v.cubes & (1 << i) != 0;
    let unit = |i: usize, cube: bool| {
        let none = if cube { v.nothing_cube } else { v.nothing };
        let bound = v.textures[i] != vk::ImageView::null() && is_cube(i) == cube;
        image(if bound { v.textures[i] } else { none })
    };
    let flat: [_; MAX_TEXTURES] = std::array::from_fn(|i| unit(i, false));
    let cube: [_; MAX_TEXTURES] = std::array::from_fn(|i| unit(i, true));
    let samplers = samplers.map(|s| {
        let sampler = if s == vk::Sampler::null() {
            v.sampler
        } else {
            s
        };
        vk::DescriptorImageInfo::default().sampler(sampler)
    });
    let blocks = rooms.map(|r| buffer(arena, u64::from(r)));
    let inputs = v.inputs.map(|i| [image(i)]);
    let stored = v.stored.map(|i| [image(i)]);
    let maps = v.maps.map(|i| [image(i)]);
    let [lights, motion] =
        [&stores.lights, &stores.motion].map(|b| buffer(b.buffer, vk::WHOLE_SIZE));

    let to = |binding, ty| {
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(binding)
            .descriptor_type(ty)
    };
    let writes = [
        to(at::BLOCKS[0], T::UNIFORM_BUFFER_DYNAMIC).buffer_info(&blocks[0]),
        to(at::BLOCKS[1], T::UNIFORM_BUFFER_DYNAMIC).buffer_info(&blocks[1]),
        to(at::TEXTURES, T::SAMPLED_IMAGE).image_info(&flat),
        to(at::SAMPLERS, T::SAMPLER).image_info(&samplers),
        to(at::INPUTS[0], T::SAMPLED_IMAGE).image_info(&inputs[0]),
        to(at::INPUTS[1], T::SAMPLED_IMAGE).image_info(&inputs[1]),
        to(at::INPUTS[2], T::SAMPLED_IMAGE).image_info(&inputs[2]),
        to(at::INPUTS[3], T::SAMPLED_IMAGE).image_info(&inputs[3]),
        to(at::INPUTS[4], T::SAMPLED_IMAGE).image_info(&inputs[4]),
        to(at::LIGHTS, T::STORAGE_BUFFER).buffer_info(&lights),
        to(at::MOTION, T::STORAGE_BUFFER).buffer_info(&motion),
        to(at::STORED[0], T::STORAGE_IMAGE).image_info(&stored[0]),
        to(at::STORED[1], T::STORAGE_IMAGE).image_info(&stored[1]),
        to(at::MAPS[0], T::SAMPLED_IMAGE).image_info(&maps[0]),
        to(at::MAPS[1], T::SAMPLED_IMAGE).image_info(&maps[1]),
        to(at::MAPS[2], T::SAMPLED_IMAGE).image_info(&maps[2]),
        // Last, as the layout goes without it on a GPU with too few images.
        to(at::CUBES, T::SAMPLED_IMAGE).image_info(&cube),
    ];
    let n = writes.len() - usize::from(!cubes);
    // SAFETY: the caller's contract.
    unsafe { device.update_descriptor_sets(&writes[..n], &[]) };
}
