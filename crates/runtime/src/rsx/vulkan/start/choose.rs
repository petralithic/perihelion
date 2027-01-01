//! Which GPU: `PS3RECOMP_VK_DEVICE`'s, by its place in Vulkan's list, or else the first dedicated one, an integrated
//! one, anything that isn't a CPU, and last whatever is there (a software rasteriser on a machine without a GPU).

use crate::env;
use crate::rsx::be_proxy::backend::MAX_TEXTURES;
use ash::{khr, vk};
use std::ffi::CStr;
use vk::{Format as F, FormatFeatureFlags as Features};

pub struct Gpu {
    pub physical: vk::PhysicalDevice,
    pub properties: vk::PhysicalDeviceProperties,
    /// Of the queue everything goes to.
    pub family: u32,
}

/// The window's surface, which the queue must be able to show on.
pub type Shows<'a> = (&'a khr::surface::Instance, vk::SurfaceKHR);

pub fn has_extension(i: &ash::Instance, gpu: vk::PhysicalDevice, name: &CStr) -> bool {
    // SAFETY: a GPU of the live instance.
    let there = unsafe { i.enumerate_device_extension_properties(gpu) }.unwrap_or_default();
    there
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(name))
}

const fn rank(kind: vk::PhysicalDeviceType) -> u32 {
    match kind {
        vk::PhysicalDeviceType::DISCRETE_GPU => 4,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::CPU => 0,
        _ => 1,
    }
}

/// What images of a format can do.
fn features(i: &ash::Instance, gpu: vk::PhysicalDevice, format: F) -> Features {
    // SAFETY: a GPU of the live instance.
    unsafe { i.get_physical_device_format_properties(gpu, format) }.optimal_tiling_features
}

/// The family of a queue that draws, computes where 24-bit depths need it, and shows on the surface.
fn queue(i: &ash::Instance, gpu: vk::PhysicalDevice, shows: Option<Shows>) -> Option<u32> {
    let mut needs = vk::QueueFlags::GRAPHICS;
    let depth = features(i, gpu, F::D32_SFLOAT_S8_UINT);
    if !depth.contains(Features::DEPTH_STENCIL_ATTACHMENT) {
        // Copies of a 24-bit depth are converted on the same queue.
        needs |= vk::QueueFlags::COMPUTE;
    }
    // SAFETY: a GPU of the live instance.
    let families = unsafe { i.get_physical_device_queue_family_properties(gpu) };
    (0u32..)
        .zip(&families)
        .find(|(n, f)| {
            // SAFETY: as above, and the surface is live.
            let shown = shows.is_none_or(|(calls, s)| unsafe {
                calls
                    .get_physical_device_surface_support(gpu, *n, s)
                    .unwrap_or(false)
            });
            f.queue_flags.contains(needs) && f.queue_count != 0 && shown
        })
        .map(|(n, _)| n)
}

/// A frame is copied into the window's images.
fn can_show(i: &ash::Instance, gpu: vk::PhysicalDevice, (calls, surface): Shows) -> bool {
    // SAFETY: a GPU of the live instance, and a live surface.
    let caps = unsafe { calls.get_physical_device_surface_capabilities(gpu, surface) };
    has_extension(i, gpu, khr::swapchain::NAME)
        && caps.is_ok_and(|c| {
            c.supported_usage_flags
                .contains(vk::ImageUsageFlags::TRANSFER_DST)
        })
}

/// Why the renderer can't draw a frame of `size` pixels with it. Vulkan promises 16 sampled images a stage, and that
/// is all a GPU has to have: one without room for the cube textures too leaves them out (`vulkan::layout`).
fn lacks(l: &vk::PhysicalDeviceLimits, can: impl Fn(F) -> Features) -> Option<String> {
    let units = MAX_TEXTURES as u32;
    let images = [
        l.max_per_stage_descriptor_sampled_images,
        l.max_descriptor_set_sampled_images,
    ];
    let samplers = [
        l.max_per_stage_descriptor_samplers,
        l.max_descriptor_set_samplers,
    ];
    let blocks = [
        l.max_per_stage_descriptor_uniform_buffers,
        l.max_descriptor_set_uniform_buffers_dynamic,
    ];
    let short = |have: [u32; 2], need| have.iter().any(|n| *n < need);
    if short(images, units) || short(samplers, units) || short(blocks, 2) {
        return Some(format!(
            "the renderer needs {units} sampled images, {units} samplers and 2 dynamic uniform buffers; it has images \
             {images:?}, samplers {samplers:?}, uniform buffers {blocks:?} (a stage, a set)"
        ));
    }
    let depth = Features::DEPTH_STENCIL_ATTACHMENT;
    if can(F::D32_SFLOAT_S8_UINT).contains(depth) {
        return None;
    }
    let converts = can(F::D24_UNORM_S8_UINT).contains(depth)
        && can(F::R32_UINT).contains(Features::BLIT_SRC | Features::BLIT_DST)
        && l.max_per_stage_descriptor_storage_buffers >= 1
        && l.max_descriptor_set_storage_buffers >= 1
        && l.max_compute_work_group_invocations >= 64
        && l.max_compute_work_group_size[0] >= 64;
    (!converts).then(|| {
        "it needs D32S8, or D24S8 with compute conversion and R32_UINT blits, to keep shadows and stencil tests".into()
    })
}

/// The number a text starts with, 0 for none.
fn number(text: &[u8]) -> usize {
    let digits = text.trim_ascii_start().iter();
    digits
        .take_while(|c| c.is_ascii_digit())
        .fold(0usize, |n, c| {
            n.saturating_mul(10).saturating_add(usize::from(c - b'0'))
        })
}

/// The GPU, none when there isn't one for it, which is said.
pub fn pick(i: &ash::Instance, shows: Option<Shows>) -> Option<Gpu> {
    // SAFETY: the instance is live.
    let all = unsafe { i.enumerate_physical_devices() }
        .inspect_err(|e| eprintln!("[RSX vulkan] vkEnumeratePhysicalDevices failed ({e})"))
        .ok()?;
    if all.is_empty() {
        eprintln!("[RSX vulkan] no Vulkan physical devices");
        return None;
    }
    let forced = env::value(b"PS3RECOMP_VK_DEVICE");
    let mut best: Option<(u32, usize, Gpu)> = None;
    for (n, &physical) in all.iter().enumerate() {
        // SAFETY: a GPU of the live instance.
        let properties = unsafe { i.get_physical_device_properties(physical) };
        let family =
            queue(i, physical, shows).filter(|_| shows.is_none_or(|s| can_show(i, physical, s)));
        let api = properties.api_version;
        eprintln!(
            "[RSX vulkan] device {n}: {} (type {}, api {}.{}.{}){}",
            name(&properties),
            properties.device_type.as_raw(),
            vk::api_version_major(api),
            vk::api_version_minor(api),
            vk::api_version_patch(api),
            match (family, shows) {
                (Some(_), _) => "",
                (None, Some(_)) => " -- cannot present to the window",
                (None, None) => " -- no graphics queue",
            }
        );
        let Some(family) = family else { continue };
        if let Some(why) = lacks(&properties.limits, |f| features(i, physical, f)) {
            eprintln!("[RSX vulkan] unsupported GPU {}: {why}", name(&properties));
            continue;
        }
        let rank = match forced {
            Some(v) if number(v) != n => continue,
            Some(_) => 0,
            None => rank(properties.device_type),
        };
        if best.as_ref().is_none_or(|(b, ..)| rank > *b) {
            let gpu = Gpu {
                physical,
                properties,
                family,
            };
            best = Some((rank, n, gpu));
        }
    }
    let Some((_, n, gpu)) = best else {
        match (forced, shows) {
            (Some(v), _) => eprintln!(
                "[RSX vulkan] PS3RECOMP_VK_DEVICE={} is not a usable device",
                String::from_utf8_lossy(v)
            ),
            (None, Some(_)) => {
                eprintln!("[RSX vulkan] no Vulkan device can copy frames to the window");
            }
            (None, None) => eprintln!("[RSX vulkan] no usable Vulkan device with a graphics queue"),
        }
        return None;
    };
    eprintln!("[RSX vulkan] using device {n}: {}", name(&gpu.properties));
    Some(gpu)
}

fn name(p: &vk::PhysicalDeviceProperties) -> String {
    let name = p.device_name_as_c_str().unwrap_or(c"?");
    name.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The least Vulkan promises, where this asks.
    fn least() -> vk::PhysicalDeviceLimits {
        vk::PhysicalDeviceLimits {
            max_per_stage_descriptor_sampled_images: 16,
            max_descriptor_set_sampled_images: 96,
            max_per_stage_descriptor_samplers: 16,
            max_descriptor_set_samplers: 96,
            max_per_stage_descriptor_uniform_buffers: 12,
            max_descriptor_set_uniform_buffers_dynamic: 8,
            max_per_stage_descriptor_storage_buffers: 4,
            max_descriptor_set_storage_buffers: 24,
            max_compute_work_group_invocations: 128,
            max_compute_work_group_size: [128, 128, 64],
            max_image_dimension2_d: 4096,
            max_framebuffer_width: 4096,
            max_framebuffer_height: 4096,
            ..Default::default()
        }
    }

    fn deep(f: F) -> Features {
        match f {
            F::D32_SFLOAT_S8_UINT => Features::DEPTH_STENCIL_ATTACHMENT,
            _ => Features::empty(),
        }
    }

    /// A phone's GPU without 32-bit depth and stencil.
    fn shallow(f: F) -> Features {
        match f {
            F::D24_UNORM_S8_UINT => Features::DEPTH_STENCIL_ATTACHMENT,
            F::R32_UINT => Features::BLIT_SRC | Features::BLIT_DST,
            _ => Features::empty(),
        }
    }

    #[test]
    fn vulkans_least_is_enough() {
        assert_eq!(lacks(&least(), deep), None);
        assert_eq!(lacks(&least(), shallow), None);
    }

    #[test]
    fn what_is_missing_is_said() {
        let few = vk::PhysicalDeviceLimits {
            max_descriptor_set_samplers: 15,
            ..least()
        };
        assert!(lacks(&few, deep).unwrap().contains("samplers [16, 15]"));
        assert!(lacks(&least(), |_| Features::empty()).is_some());
        let small = vk::PhysicalDeviceLimits {
            max_compute_work_group_size: [32, 32, 32],
            ..least()
        };
        // Only a 24-bit depth is converted.
        assert!(lacks(&small, shallow).is_some());
        assert_eq!(lacks(&small, deep), None);
    }

    #[test]
    fn a_dedicated_gpu_comes_first() {
        use vk::PhysicalDeviceType as T;
        let order = [
            T::DISCRETE_GPU,
            T::INTEGRATED_GPU,
            T::VIRTUAL_GPU,
            T::OTHER,
            T::CPU,
        ];
        assert!(order.is_sorted_by(|a, b| rank(*a) > rank(*b)));
    }

    #[test]
    fn a_number_is_read_as_c_reads_it() {
        for (text, n) in [("1", 1), (" 12x", 12), ("", 0), ("nvidia", 0)] {
            assert_eq!(number(text.as_bytes()), n);
        }
    }
}
