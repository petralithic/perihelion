//! Where the guest's programs find their constants, textures and frame inputs: the layout every one of the game's
//! pipelines uses, what they find where nothing is bound, and the format of the depth they are tested against.

use super::engine::rays::{self, How};
use super::engine::sets::at;
use super::engine::table::alone;
use super::engine::targets::filled;
use super::memory::{Image, memory};
use super::pipelines::ffi::{self as pipelines, Builds};
use super::{device, features, metal};
use crate::rsx::be_proxy::backend::MAX_TEXTURES;
use crate::rsx::draw::engine::scale::g_rsx_depth_bpp;
use crate::rsx::fp_decompile::{MAX_CONSTANTS, rsx_fp_cube_array_style};
use crate::rsx::{pipeline_key, shader_cache, unbound};
use ash::vk::{
    self, DescriptorType as T, Format as F, FormatFeatureFlags as Features,
    ImageAspectFlags as Aspects, ShaderStageFlags as Stages,
};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// What a program finds where nothing is bound.
#[derive(Clone, Copy, Debug, Default)]
pub struct Nothing {
    pub texture: vk::ImageView,
    pub cube: vk::ImageView,
    pub sampler: vk::Sampler,
    /// A frame input.
    pub input: vk::ImageView,
    /// To store to.
    pub stored: vk::ImageView,
    /// A material's: transparent black.
    pub map: vk::ImageView,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Layout {
    pub pipeline: vk::PipelineLayout,
    pub set: vk::DescriptorSetLayout,
    /// It has the cube textures.
    pub cubes: bool,
    /// The most bytes of vertex and of pixel constants.
    pub most: [u32; 2],
    /// One uniform range fits both blocks of constants.
    pub velocity: bool,
    /// The depth targets', and what is in it.
    pub depth: F,
    pub depth_aspects: Aspects,
    pub nothing: Nothing,
}

/// And the images behind [`Nothing`].
#[derive(Default)]
struct Made {
    layout: Layout,
    images: Vec<Image>,
}

static OPEN: Mutex<Option<Made>> = Mutex::new(None);

fn opened() -> MutexGuard<'static, Option<Made>> {
    OPEN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The open one.
pub fn current() -> Option<Layout> {
    opened().as_ref().map(|m| m.layout)
}

/// A vertex program's constants and its viewport transform, and the constants alone, which a velocity twin reads
/// a second time: last frame's.
const BLOCK: u32 = (512 + 2) * 16;
const CONSTANTS: u32 = 512 * 16;

/// The most bytes of vertex constants, a multiple of how a block has to be aligned, and of pixel constants.
fn most(align: u64) -> [u32; 2] {
    let align = if align == 0 { 256 } else { align as u32 };
    [
        BLOCK.next_multiple_of(align),
        (MAX_CONSTANTS as u32 + 1) * 16,
    ]
}

/// Every binding. The cube textures are last: a GPU with too few images a stage does without them.
///
/// Where the constant blocks sit is said as a set is bound, so that a set depends on its textures and samplers
/// alone.
fn bindings(cubes: bool) -> Vec<vk::DescriptorSetLayoutBinding<'static>> {
    let units = MAX_TEXTURES as u32;
    let [depth, colour, kept, second_kept, history] = at::INPUTS;
    let [next_history, highlights] = at::STORED;
    let image = |at| (at, T::SAMPLED_IMAGE, 1);
    let mut all = vec![
        (at::BLOCKS[0], T::UNIFORM_BUFFER_DYNAMIC, 1),
        (at::BLOCKS[1], T::UNIFORM_BUFFER_DYNAMIC, 1),
        (at::TEXTURES, T::SAMPLED_IMAGE, units),
        (at::SAMPLERS, T::SAMPLER, units),
        image(depth),
        image(colour),
        image(kept),
        image(second_kept),
        (at::LIGHTS, T::STORAGE_BUFFER, 1),
        (at::MOTION, T::STORAGE_BUFFER, 1),
        image(history),
        (next_history, T::STORAGE_IMAGE, 1),
        (highlights, T::STORAGE_IMAGE, 1),
        image(at::MAPS[0]),
        image(at::MAPS[1]),
        image(at::MAPS[2]),
    ];
    if cubes {
        all.push((at::CUBES, T::SAMPLED_IMAGE, units));
    }
    let binding = |(at, kind, count): (u32, T, u32)| {
        let stages = if at::BLOCKS.contains(&at) {
            BOTH
        } else {
            Stages::FRAGMENT
        };
        vk::DescriptorSetLayoutBinding::default()
            .binding(at)
            .descriptor_type(kind)
            .descriptor_count(count)
            .stage_flags(stages)
    };
    all.into_iter().map(binding).collect()
}

const BOTH: Stages = Stages::from_raw(Stages::VERTEX.as_raw() | Stages::FRAGMENT.as_raw());

/// What the pipeline cache's key is made of: the bindings, how many sets, and the bytes pushed. A player's cache is
/// built anew when these words change.
fn words(bindings: &[vk::DescriptorSetLayoutBinding], sets: u32, push: u32) -> Vec<u32> {
    let mut w = vec![bindings.len() as u32];
    for b in bindings {
        w.extend([
            b.binding,
            b.descriptor_type.as_raw().cast_unsigned(),
            b.descriptor_count,
            b.stage_flags.as_raw(),
        ]);
    }
    w.extend([sets, u32::from(push != 0), push]);
    w
}

/// The depth targets' format, and what is in it. The game masks light volumes with the stencil, so one with it
/// first; and a float, whose copies need no converting ([`super::d24`]).
fn depth(features: impl Fn(F) -> Features) -> (F, Aspects) {
    let takes = |f: &F| features(*f).contains(Features::DEPTH_STENCIL_ATTACHMENT);
    let with_stencil = [F::D32_SFLOAT_S8_UINT, F::D24_UNORM_S8_UINT];
    if let Some(f) = with_stencil.into_iter().find(takes) {
        return (f, Aspects::DEPTH | Aspects::STENCIL);
    }
    eprintln!("[RSX vulkan] engine: no depth+stencil format; stencil tests will always pass");
    let without = [F::D32_SFLOAT, F::X8_D24_UNORM_PACK32];
    // Every device has the last.
    let f = without.into_iter().find(takes).unwrap_or(F::D16_UNORM);
    (f, Aspects::DEPTH)
}

/// Whether the layout has the cube textures. Phones' GPUs can have fewer images a stage than both kinds, the frame
/// inputs and the material maps are; programs with cube maps are not drawn there (`APH_NO_CUBE=1` to test).
fn has_cubes(limits: &vk::PhysicalDeviceLimits) -> bool {
    if !cfg!(target_os = "android") {
        return true;
    }
    let need = MAX_TEXTURES as u32 * 2 + 6;
    let off = std::env::var("APH_NO_CUBE").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'));
    let has = !off
        && limits.max_per_stage_descriptor_sampled_images >= need
        && limits.max_descriptor_set_sampled_images >= need;
    if !has {
        eprintln!(
            "[RSX vulkan] under {need} sampled images on this GPU: programs with cube maps are not drawn"
        );
    }
    has
}

/// Why there is none.
type Failed = String;

impl Made {
    /// A one-texel image of `kind` (as [`filled`]'s).
    fn image(&mut self, kind: u32, texel: [u8; 4]) -> Result<vk::ImageView, Failed> {
        let (image, ok) = filled(alone, kind, texel);
        self.images.push(image);
        ok.then_some(image.view)
            .ok_or_else(|| format!("cannot create the image for unbound units (kind {kind})"))
    }

    fn nothing(&mut self, device: &ash::Device) -> Result<(), Failed> {
        let repeat = vk::SamplerAddressMode::REPEAT;
        let info = vk::SamplerCreateInfo::default()
            .address_mode_u(repeat)
            .address_mode_v(repeat)
            .address_mode_w(repeat);
        // SAFETY: the device is live.
        let sampler = unsafe { device.create_sampler(&info, None) };
        self.layout.nothing.sampler = sampler.map_err(|e| format!("vkCreateSampler: {e}"))?;
        let unbound = unbound::texel();
        self.layout.nothing.input = self.image(0, [255, 0, 255, 255])?;
        self.layout.nothing.map = self.image(0, [0; 4])?;
        self.layout.nothing.texture = self.image(0, unbound)?;
        self.layout.nothing.stored = self.image(2, [0; 4])?;
        self.layout.nothing.cube = self.image(1, unbound)?;
        Ok(())
    }

    /// The set's layout and the pipelines', and the pipeline cache's key.
    fn layouts(
        &mut self,
        device: &ash::Device,
        (second, push): (vk::DescriptorSetLayout, u32),
    ) -> Result<u64, Failed> {
        let bindings = bindings(self.layout.cubes);
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: the device is live.
        let set = unsafe { device.create_descriptor_set_layout(&info, None) };
        self.layout.set = set.map_err(|e| format!("vkCreateDescriptorSetLayout: {e}"))?;

        let sets = [self.layout.set, second];
        let sets = &sets[..1 + usize::from(second != vk::DescriptorSetLayout::null())];
        let range = [vk::PushConstantRange {
            stage_flags: BOTH,
            offset: 0,
            size: push,
        }];
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(sets)
            .push_constant_ranges(&range[..usize::from(push != 0)]);
        // SAFETY: the device and the sets' layouts are live.
        let pipeline = unsafe { device.create_pipeline_layout(&info, None) };
        self.layout.pipeline = pipeline.map_err(|e| format!("vkCreatePipelineLayout: {e}"))?;
        Ok(pipeline_key::of(&words(&bindings, sets.len() as u32, push)))
    }

    /// # Safety
    /// As [`open`]'s.
    unsafe fn open(&mut self, i: &On) -> Result<(), Failed> {
        if !shader_cache::AVAILABLE {
            return Err("built without the HLSL -> SPIR-V translator (glslang)".into());
        }
        let (device, properties) = device().ok_or("no device")?;
        let limits = &properties.limits;
        let range = limits.max_uniform_buffer_range;
        if range < BLOCK {
            return Err(format!("maxUniformBufferRange {range} < {BLOCK}"));
        }
        let (depth, depth_aspects) = depth(features);
        if depth == F::D32_SFLOAT_S8_UINT {
            g_rsx_depth_bpp.store(8, Relaxed);
        }
        self.layout = Layout {
            cubes: has_cubes(limits),
            most: most(limits.min_uniform_buffer_offset_alignment),
            velocity: range >= BLOCK + CONSTANTS,
            depth,
            depth_aspects,
            ..Default::default()
        };
        self.nothing(&device)?;
        #[cfg(target_os = "macos")]
        if let Some(How::Metal { timeline }) = i.rays {
            metal::open(timeline);
        }
        let rays = i.rays.and_then(rays::open);
        let key = self.layouts(&device, rays.unwrap_or_default())?;
        rsx_fp_cube_array_style.store(1, Relaxed);
        let builds = Builds {
            key,
            depth_clamp: i.depth_clamp,
            asks_cache: i.asks_cache,
            half_rate: i.half_rate,
        };
        // SAFETY: the layout was just made on the attached device, and goes after the pipelines.
        unsafe { pipelines::open(&self.layout, &builds) };
        eprintln!(
            "[RSX vulkan] guest programs: on (HLSL -> SPIR-V through glslang), depth format {}",
            depth.as_raw()
        );
        Ok(())
    }

    /// # Safety
    /// Nothing on the GPU uses any of it, now or later.
    unsafe fn close(self) {
        if let Some(m) = memory() {
            self.images.into_iter().for_each(|i| m.destroy_image(i));
        }
        let Some((device, _)) = device() else { return };
        let l = &self.layout;
        // SAFETY: the caller's contract. Vulkan takes a null one.
        unsafe {
            device.destroy_pipeline_layout(l.pipeline, None);
            device.destroy_descriptor_set_layout(l.set, None);
            device.destroy_sampler(l.nothing.sampler, None);
        }
    }
}

/// What the attached device was made with.
pub struct On {
    /// The ray tracer orders its work with it.
    pub queue: vk::Queue,
    /// How rays can be traced on it.
    pub rays: Option<How>,
    pub depth_clamp: bool,
    /// The driver can say whether its cache has a pipeline (`VK_EXT_pipeline_creation_cache_control`).
    pub asks_cache: bool,
    /// The shading rate is dynamic.
    pub half_rate: bool,
}

/// The layout, and the game's pipelines on it: whether they are there. After the batches, whose open one is to run
/// before the first draw; until [`close`], which is needed when it failed too.
///
/// # Safety
/// `on` is true of the attached device.
pub unsafe fn open(on: &On) -> bool {
    let mut made = Made::default();
    // SAFETY: the caller's contract.
    let failed = unsafe { made.open(on) }.err();
    *opened() = Some(made);
    if let Some(why) = &failed {
        eprintln!("[RSX vulkan] the guest's programs cannot run: {why}");
    }
    failed.is_none()
}

/// With the pipelines. After the engine, with the GPU idle.
pub fn close() {
    // Their threads use the layout.
    pipelines::close();
    let made = opened().take();
    if let Some(made) = made {
        // SAFETY: the engine is closed, and the GPU has nothing left.
        unsafe { made.close() };
    }
    rays::close();
    metal::close();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As the backend has had them since the caches players have were written.
    #[test]
    fn the_caches_key_stays() {
        let (both, pixel) = (0x11, 0x10);
        let mut want = vec![17];
        for (at, kind, count) in [
            (0, 8, 1),
            (1, 8, 1),
            (16, 2, 16),
            (48, 0, 16),
            (76, 2, 1),
            (77, 2, 1),
            (78, 2, 1),
            (75, 2, 1),
            (79, 7, 1),
            (73, 7, 1),
            (80, 2, 1),
            (74, 3, 1),
            (81, 3, 1),
            (36, 2, 1),
            (37, 2, 1),
            (38, 2, 1),
            (64, 2, 16),
        ] {
            want.extend([at, kind, count, if at < 2 { both } else { pixel }]);
        }
        want.extend([1, 0, 0]);
        assert_eq!(words(&bindings(true), 1, 0), want);
        let without = words(&bindings(false), 2, 64);
        assert_eq!(without[0], 16);
        assert_eq!(without[1..65], want[1..65]);
        assert_eq!(without[65..], [2, 1, 64]);
    }

    #[test]
    fn blocks_are_aligned() {
        assert_eq!(most(256), [8448, 32784]);
        assert_eq!(most(0), most(256));
        assert_eq!(most(16)[0], 8224);
    }

    #[test]
    fn depth_wants_a_stencil_first() {
        let has = |list: &'static [F]| {
            depth(move |f| {
                if list.contains(&f) {
                    Features::DEPTH_STENCIL_ATTACHMENT
                } else {
                    Features::empty()
                }
            })
        };
        let stencil = Aspects::DEPTH | Aspects::STENCIL;
        let all: &[F] = &[F::D32_SFLOAT, F::D24_UNORM_S8_UINT, F::D32_SFLOAT_S8_UINT];
        assert_eq!(has(all), (F::D32_SFLOAT_S8_UINT, stencil));
        assert_eq!(has(&all[..2]), (F::D24_UNORM_S8_UINT, stencil));
        assert_eq!(has(&all[..1]), (F::D32_SFLOAT, Aspects::DEPTH));
        assert_eq!(has(&[]), (F::D16_UNORM, Aspects::DEPTH));
    }
}
