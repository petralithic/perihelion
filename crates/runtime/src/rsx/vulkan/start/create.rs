//! The instance and the device, with what this system and GPU have of what the renderer can use.

use super::choose::{Gpu, has_extension};
use super::window::{self, env_on};
use crate::env;
use crate::rsx::rt::rq;
use crate::rsx::vulkan::engine::rays::How;
use crate::rsx::vulkan::outside;
use ash::vk::Handle;
use ash::{Entry, ext, khr, vk};
use std::ffi::{CStr, CString};

const ANDROID: bool = cfg!(target_os = "android");
const APPLE: bool = cfg!(target_vendor = "apple");
const PORTABILITY: &CStr = c"VK_KHR_portability_subset";

/// Whether rays are to be traced through Vulkan alone. On a Mac `PH_RT_NATIVE=1` asks for that instead of Metal; no
/// other system has another way, and it is on there unless 0.
fn native_wanted() -> bool {
    let first = env::value(b"PH_RT_NATIVE").and_then(<[u8]>::first);
    if APPLE {
        first == Some(&b'1')
    } else {
        first != Some(&b'0')
    }
}

/// The Vulkan version to ask for. Variable shading rates need 1.1 (Android), and ray queries 1.2: then it is the
/// loader's, at most 1.3.
fn version(rays: bool, loaders: impl FnOnce() -> Option<u32>) -> u32 {
    let least = if ANDROID {
        vk::API_VERSION_1_1
    } else {
        vk::API_VERSION_1_0
    };
    let newer = rays.then(loaders).flatten();
    newer
        .filter(|v| *v >= vk::API_VERSION_1_2)
        .map_or(least, |v| v.min(vk::API_VERSION_1_3))
}

pub struct Instance {
    pub calls: ash::Instance,
    /// The version it was made for.
    pub api: u32,
    /// `VK_KHR_get_physical_device_properties2`, which the optional device features need.
    pub asks_more: bool,
    /// What it was made with.
    pub load: vk::PFN_vkGetInstanceProcAddr,
}

/// `names` once each.
fn once<'a>(names: impl Iterator<Item = &'a CStr>) -> Vec<&'a CStr> {
    let mut out: Vec<&CStr> = Vec::new();
    for n in names {
        if !out.contains(&n) {
            out.push(n);
        }
    }
    out
}

/// With `extensions` for the window's surface. When a system refuses those, the window is given up.
pub fn instance(entry: &Entry, extensions: &[CString]) -> Option<Instance> {
    // SAFETY: a loaded entry.
    let there = unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
    let has = |name: &CStr| {
        there
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(name))
    };
    let more = khr::get_physical_device_properties2::NAME;
    // SAFETY: a loaded entry.
    let loaders = || unsafe { entry.try_enumerate_instance_version() }.ok()?;
    let mut api = version(native_wanted(), loaders);
    // What an upscaler's library wants. Without it the library says that it can't work.
    let (upscaler, least) = outside::instance();
    if least > api {
        api = loaders().map_or(api, |v| v.min(least).max(api));
    }
    let upscaler: Vec<_> = upscaler.iter().filter(|n| has(n)).collect();

    let mut make = |more: Option<&'static CStr>, windowed: bool| {
        let own = APPLE.then_some(khr::portability_enumeration::NAME);
        let surface = windowed.then(|| {
            // An HDR swapchain's colour spaces are listed only with it (`rsx::hdr` picks among them).
            let colours = ext::swapchain_colorspace::NAME;
            let of_window = extensions.iter().map(CString::as_c_str);
            of_window.chain(has(colours).then_some(colours))
        });
        let names = once(
            own.into_iter()
                .chain(more)
                .chain(upscaler.iter().map(|n| n.as_c_str()))
                .chain(surface.into_iter().flatten()),
        );
        let names: Vec<_> = names.iter().map(|n| n.as_ptr()).collect();
        let flags = if APPLE {
            vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR
        } else {
            vk::InstanceCreateFlags::empty()
        };
        loop {
            let app = vk::ApplicationInfo::default()
                .application_name(c"ps3recomp")
                .engine_name(c"ps3recomp RSX")
                .api_version(api);
            let info = vk::InstanceCreateInfo::default()
                .flags(flags)
                .application_info(&app)
                .enabled_extension_names(&names);
            // SAFETY: a valid create info.
            match unsafe { entry.create_instance(&info, None) } {
                // A loader older than the version asked for: then Vulkan 1.0's.
                Err(vk::Result::ERROR_INCOMPATIBLE_DRIVER) if api > vk::API_VERSION_1_0 => {
                    api = vk::API_VERSION_1_0;
                }
                made => return made,
            }
        }
    };

    let windowed = window::is_open();
    let mut asks_more = APPLE || has(more);
    let mut made = make(asks_more.then_some(more), windowed);
    if !APPLE && asks_more && matches!(made, Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT)) {
        asks_more = false;
        made = make(None, windowed);
    }
    if made.is_err() && windowed {
        window::give_up("vkCreateInstance with the surface extensions failed");
        made = make(asks_more.then_some(more), false);
    }
    match made {
        Ok(calls) => Some(Instance {
            load: entry.static_fn().get_instance_proc_addr,
            calls,
            api,
            asks_more,
        }),
        Err(e) => {
            eprintln!("[RSX vulkan] vkCreateInstance failed ({e})");
            None
        }
    }
}

/// When a frame is to be shown: a made picture goes before it.
const TIMING: &CStr = ash::google::display_timing::NAME;

/// What a device can do without, and is asked for again without when it is refused.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Extras {
    /// `VK_EXT_device_fault` ([`super::fault`]).
    fault: bool,
    /// `VK_EXT_pipeline_creation_cache_control`: a pipeline can be asked for from the cache alone, and a real compile
    /// goes to a background thread.
    cache: bool,
    /// `VK_KHR_fragment_shading_rate`, for particles at half resolution.
    half_rate: bool,
    /// `VK_KHR_timeline_semaphore`, which orders the Metal traces.
    timeline: bool,
}

impl Extras {
    /// What to ask for, one after another. The timeline goes alone: without it a trace waits for the GPU, no more.
    fn tries(self) -> Vec<Self> {
        let none = Self::default();
        let timeline = Self {
            timeline: self.timeline,
            ..none
        };
        let rest = Self {
            timeline: false,
            ..self
        };
        let mut out = Vec::new();
        for t in [self, rest, timeline, none] {
            if !out.contains(&t) {
                out.push(t);
            }
        }
        out
    }

    fn names(self) -> impl Iterator<Item = &'static CStr> {
        [
            (self.half_rate, khr::fragment_shading_rate::NAME),
            (self.half_rate, khr::create_renderpass2::NAME),
            (self.cache, ext::pipeline_creation_cache_control::NAME),
            (self.fault, ext::device_fault::NAME),
            (self.timeline, khr::timeline_semaphore::NAME),
        ]
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
    }
}

/// The features the renderer uses where the GPU has them.
fn wanted(have: &vk::PhysicalDeviceFeatures, rays: bool) -> vk::PhysicalDeviceFeatures {
    // For testing a GPU without it, as Mali and PowerVR are: such textures are decoded on upload.
    let no_bc = env_on(b"APH_NO_BC");
    let stores = vk::Bool32::from(rays);
    vk::PhysicalDeviceFeatures {
        // Most of the games' textures are DXT, which is BC1 to 3.
        texture_compression_bc: if no_bc {
            0
        } else {
            have.texture_compression_bc
        },
        // Texture packs for GPUs without BC, most phones'.
        texture_compression_astc_ldr: have.texture_compression_astc_ldr,
        // The sizes of vertices and indices come from the game and can't all be checked, and a driver that faults on
        // a fetch out of range takes the process with it (llvmpipe does).
        robust_buffer_access: have.robust_buffer_access,
        depth_clamp: have.depth_clamp,
        // Flash lights: bright particles add to a buffer from the pixel shader (`engine::sets::at::LIGHTS`). Rays
        // are asked for from vertex programs too.
        fragment_stores_and_atomics: have.fragment_stores_and_atomics | stores,
        vertex_pipeline_stores_and_atomics: stores,
        // The game's own clip planes write SV_ClipDistance.
        // Without it the pixel programs cut there (`APH_NO_CLIP_DISTANCE`, for testing that).
        shader_clip_distance: if env_on(b"APH_NO_CLIP_DISTANCE") {
            0
        } else {
            have.shader_clip_distance
        },
        // The player's choice, which the PS3 did not have: ground and walls at a glancing angle stay sharp instead of
        // blurring into their smallest levels.
        sampler_anisotropy: have.sampler_anisotropy,
        ..Default::default()
    }
}

/// Whether the shading rate can be set for each pipeline. Android's alone: on other systems the effects draw their
/// particles into smaller targets.
fn has_half_rate(i: &Instance, gpu: &Gpu) -> bool {
    if !ANDROID {
        return false;
    }
    let has = |name| has_extension(&i.calls, gpu.physical, name);
    eprintln!(
        "[RSX vulkan] dynamic state extensions: extended {}, extended2 {}, extended3 {}, vertex input {}",
        u8::from(has(ext::extended_dynamic_state::NAME)),
        u8::from(has(ext::extended_dynamic_state2::NAME)),
        u8::from(has(ext::extended_dynamic_state3::NAME)),
        u8::from(has(ext::vertex_input_dynamic_state::NAME))
    );
    let off = env::value(b"APH_HALF_RATE").is_some_and(|v| v.starts_with(b"0"));
    let core = i.api.min(gpu.properties.api_version) >= vk::API_VERSION_1_1;
    if off || !core || !has(khr::fragment_shading_rate::NAME) || !has(khr::create_renderpass2::NAME)
    {
        return false;
    }
    let mut rate = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default();
    let mut all = vk::PhysicalDeviceFeatures2::default().push_next(&mut rate);
    // SAFETY: a GPU of the live instance, and both have Vulkan 1.1, whose call this is.
    unsafe {
        i.calls
            .get_physical_device_features2(gpu.physical, &mut all);
    }
    rate.pipeline_fragment_shading_rate == vk::TRUE
}

pub struct Device {
    pub calls: ash::Device,
    pub features: vk::PhysicalDeviceFeatures,
    /// How rays can be traced on it.
    pub rays: Option<How>,
    /// The driver can say whether its cache has a pipeline.
    pub asks_cache: bool,
    /// Sets the shading rate, where it can be set.
    pub shading_rate: Option<vk::PFN_vkCmdSetFragmentShadingRateKHR>,
    pub fault: Option<ext::device_fault::Device>,
}

/// Which `vkCreateDevice`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum By {
    Vulkan,
    /// With what ray queries need, where the GPU has it.
    RayQuery,
}

/// One go at it, with `base` and `extras`.
fn attempt(
    (i, gpu): (&Instance, &Gpu),
    (base, extras): (&[&CStr], Extras),
    features: &vk::PhysicalDeviceFeatures,
    by: By,
) -> Result<ash::Device, vk::Result> {
    let first = [1.0];
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(gpu.family)
        .queue_priorities(&first)];
    let names = base.iter().map(|n| n.as_ptr());
    let names: Vec<_> = names.chain(extras.names().map(CStr::as_ptr)).collect();
    let mut fault = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
    let mut cache = vk::PhysicalDevicePipelineCreationCacheControlFeaturesEXT::default()
        .pipeline_creation_cache_control(true);
    let mut rate = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default()
        .pipeline_fragment_shading_rate(true);
    let mut timeline =
        vk::PhysicalDeviceTimelineSemaphoreFeaturesKHR::default().timeline_semaphore(true);
    let mut info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .enabled_extension_names(&names)
        .enabled_features(features);
    if extras.half_rate {
        info = info.push_next(&mut rate);
    }
    if extras.cache {
        info = info.push_next(&mut cache);
    }
    if extras.fault {
        info = info.push_next(&mut fault);
    }
    if extras.timeline {
        info = info.push_next(&mut timeline);
    }
    // SAFETY: a valid create info for a GPU of the live instance, with extensions and features it has.
    unsafe {
        match by {
            By::Vulkan => outside::create_device(&i.calls, gpu.physical, &info),
            By::RayQuery => rq::create_device(&i.calls, gpu.physical, &info),
        }
    }
}

/// `device` for an upscaler's library, null for none yet.
fn host(i: &Instance, gpu: &Gpu, device: vk::Device) -> upscale_link::Host {
    let named = |raw: u64| std::ptr::with_exposed_provenance(usize::try_from(raw).unwrap_or(0));
    upscale_link::Host {
        instance_calls: i.load as *const _,
        device_calls: i.calls.fp_v1_0().get_device_proc_addr as *const _,
        instance: named(i.calls.handle().as_raw()),
        gpu: named(gpu.physical.as_raw()),
        device: named(device.as_raw()),
    }
}

/// The device, `windowed` to show on the window. None when there is none, which is said.
pub fn device(i: &Instance, gpu: &Gpu, windowed: bool) -> Option<Device> {
    let has = |name| has_extension(&i.calls, gpu.physical, name);
    // SAFETY: a GPU of the live instance.
    let have = unsafe { i.calls.get_physical_device_features(gpu.physical) };
    // Lights ask for their rays, and read the shadows, from their own draws.
    let stores =
        have.vertex_pipeline_stores_and_atomics != 0 && have.fragment_stores_and_atomics != 0;
    let native = stores && native_wanted();
    let metal = cfg!(target_os = "macos") && stores && !native && has(ext::metal_objects::NAME);
    let features = wanted(&have, native || metal);

    // What an upscaler's library wants. It isn't used unless all of it is there.
    let more = outside::extensions(&host(i, gpu, vk::Device::null()));
    let missing = more.iter().find(|n| !has(n));
    let upscales = missing.is_none();
    if let Some(n) = missing {
        let n = n.to_string_lossy();
        eprintln!("[RSX vulkan] upscaler: this driver has no {n}");
    }

    let base = [
        (APPLE && has(PORTABILITY), PORTABILITY),
        (windowed, khr::swapchain::NAME),
        (metal, ext::metal_objects::NAME),
        (
            windowed && crate::rsx::outside::makes_frames() && has(TIMING),
            TIMING,
        ),
    ];
    let base: Vec<_> = base
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
        .chain(more.iter().filter(|_| upscales).map(CString::as_c_str))
        .collect();
    outside::ask(
        (upscales && outside::library().is_some()).then(|| host(i, gpu, vk::Device::null())),
    );
    let extras = Extras {
        fault: i.asks_more && has(ext::device_fault::NAME),
        cache: i.asks_more && has(ext::pipeline_creation_cache_control::NAME),
        half_rate: has_half_rate(i, gpu),
        timeline: metal && has(khr::timeline_semaphore::NAME),
    };
    let by = if native && i.api >= vk::API_VERSION_1_2 {
        By::RayQuery
    } else {
        By::Vulkan
    };
    let mut refused = vk::Result::ERROR_INITIALIZATION_FAILED;
    let mut make = || {
        extras.tries().into_iter().find_map(|x| {
            attempt((i, gpu), (&base, x), &features, by)
                .map_err(|e| refused = e)
                .ok()
                .map(|d| (d, x))
        })
    };
    let asks = outside::asked();
    // A library that was refused may have changed the features of that try.
    let made = make().or_else(|| asks.then(&mut make).flatten());
    let Some((calls, got)) = made else {
        super::fault::report(refused);
        eprintln!("[RSX vulkan] vkCreateDevice failed ({refused})");
        return None;
    };
    if outside::asked() {
        outside::ask(None);
        crate::rsx::outside::set_family(gpu.family);
        outside::attach(host(i, gpu, calls.handle()));
    }
    let has_call = |name: &CStr| {
        // SAFETY: the live device, and a C string.
        unsafe { i.calls.get_device_proc_addr(calls.handle(), name.as_ptr()) }
    };
    let shading_rate = got.half_rate.then(|| {
        let f = has_call(c"vkCmdSetFragmentShadingRateKHR");
        let to = if f.is_some() {
            "2x2 shading rate"
        } else {
            "full rate"
        };
        eprintln!("[RSX vulkan] half-resolution particles: {to}");
        // SAFETY: it is that function.
        f.map(|f| unsafe {
            std::mem::transmute::<
                unsafe extern "system" fn(),
                vk::PFN_vkCmdSetFragmentShadingRateKHR,
            >(f)
        })
    });
    let fault = (got.fault && has_call(c"vkGetDeviceFaultInfoEXT").is_some()).then(|| {
        eprintln!("[RSX vulkan] device fault reporting on (VK_EXT_device_fault)");
        ext::device_fault::Device::new(&i.calls, &calls)
    });
    if got.cache {
        eprintln!(
            "[RSX vulkan] new pipelines compile in the background (VK_EXT_pipeline_creation_cache_control)"
        );
    }
    let rays = if native {
        Some(How::Native)
    } else {
        metal.then_some(How::Metal {
            timeline: got.timeline,
        })
    };
    Some(Device {
        calls,
        features,
        rays,
        asks_cache: got.cache,
        shading_rate: shading_rate.flatten(),
        fault,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_rays_ask_for_a_newer_vulkan() {
        let least = version(false, || Some(vk::API_VERSION_1_3));
        assert_eq!(least, version(true, || None));
        assert_eq!(least, version(true, || Some(vk::API_VERSION_1_1)));
        let v1_2 = vk::make_api_version(0, 1, 2, 198);
        assert_eq!(version(true, || Some(v1_2)), v1_2);
        let v1_4 = vk::make_api_version(0, 1, 4, 0);
        assert_eq!(version(true, || Some(v1_4)), vk::API_VERSION_1_3);
    }

    #[test]
    fn a_refused_device_is_asked_for_with_less() {
        let none = Extras::default();
        assert_eq!(none.tries(), [none]);
        let timeline = Extras {
            timeline: true,
            ..none
        };
        assert_eq!(timeline.tries(), [timeline, none]);
        let cache = Extras {
            cache: true,
            ..none
        };
        let both = Extras {
            cache: true,
            ..timeline
        };
        assert_eq!(both.tries(), [both, cache, timeline, none]);
    }

    #[test]
    fn features_are_only_those_the_gpu_has() {
        let none = wanted(&vk::PhysicalDeviceFeatures::default(), false);
        assert_eq!(none.fragment_stores_and_atomics, 0);
        assert_eq!(none.robust_buffer_access, 0);
        let all = vk::PhysicalDeviceFeatures {
            fragment_stores_and_atomics: 1,
            vertex_pipeline_stores_and_atomics: 1,
            sampler_anisotropy: 1,
            ..Default::default()
        };
        assert_eq!(wanted(&all, false).vertex_pipeline_stores_and_atomics, 0);
        assert_eq!(wanted(&all, true).vertex_pipeline_stores_and_atomics, 1);
        assert_eq!(wanted(&all, false).sampler_anisotropy, 1);
    }

    #[test]
    fn a_name_is_asked_for_once() {
        assert_eq!(once([c"a", c"b", c"a"].into_iter()), [c"a", c"b"]);
    }
}
