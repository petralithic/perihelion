//! The Vulkan backend. [`start`] makes the device, hands it over once ([`attach`]) and opens the parts; each then
//! keeps its own objects and records into the open batch's command buffer ([`batches`]).
//!
//! After editing a shader in `spv`: `glslangValidator -V --target-env vulkan1.0 NAME -o NAME.spv`.

pub mod batches;
pub mod d24;
pub mod engine;
pub mod geometry;
pub mod layout;
pub mod lists;
pub mod memory;
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub mod metal;
pub(in crate::rsx) mod outside;
pub mod overlay;
pub mod pipelines;
pub mod present;
pub mod programs;
pub mod screen;
mod stamps;
pub mod start;
mod threads;

use ash::vk;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// The device and what the parts made on it.
struct Gpu {
    device: ash::Device,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    properties: vk::PhysicalDeviceProperties,
    overlay: overlay::Overlay,
    presenter: present::Presenter,
}

/// Only the thread that presents takes it, so it is never waited for.
static GPU: Mutex<Option<Gpu>> = Mutex::new(None);

fn gpu() -> MutexGuard<'static, Option<Gpu>> {
    GPU.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The attached device, and what it says of itself.
fn device() -> Option<(ash::Device, vk::PhysicalDeviceProperties)> {
    gpu().as_ref().map(|g| (g.device.clone(), g.properties))
}

/// The attached device's instance, and which of its GPUs it is.
fn instance() -> Option<(ash::Instance, vk::PhysicalDevice)> {
    gpu().as_ref().map(|g| (g.instance.clone(), g.physical))
}

/// What the attached device can do with images of `format`.
fn features(format: vk::Format) -> vk::FormatFeatureFlags {
    gpu().as_ref().map_or_else(Default::default, |g| {
        // SAFETY: they are live while the device is attached.
        unsafe {
            g.instance
                .get_physical_device_format_properties(g.physical, format)
        }
        .optimal_tiling_features
    })
}

/// SPIR-V as the words Vulkan takes.
fn words(bytes: &[u8]) -> Vec<u32> {
    let (words, rest) = bytes.as_chunks::<4>();
    debug_assert!(rest.is_empty());
    words.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

/// A shader module.
///
/// # Safety
/// `device` is live.
unsafe fn module(device: &ash::Device, spirv: &[u8]) -> Result<vk::ShaderModule, vk::Result> {
    let code = words(spirv);
    // SAFETY: the caller's contract; the words live through the call.
    unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }
}

/// The device the parts work on, one of `physical`, until [`detach`].
fn attach(instance: ash::Instance, physical: vk::PhysicalDevice, device: ash::Device) {
    // SAFETY: a GPU of the live instance.
    let (properties, types) = unsafe {
        (
            instance.get_physical_device_properties(physical),
            instance.get_physical_device_memory_properties(physical),
        )
    };
    memory::open(
        device.clone(),
        types,
        properties.limits.max_image_dimension2_d,
    );
    *gpu() = Some(Gpu {
        device,
        instance,
        physical,
        properties,
        overlay: overlay::Overlay::default(),
        presenter: present::Presenter::default(),
    });
}

/// Destroys what the parts made. Before the device goes, and with nothing of theirs still running on it.
fn detach() {
    let taken = gpu().take();
    if let Some(mut g) = taken {
        // SAFETY: the device is live and idle.
        unsafe { g.overlay.destroy(&g.device) };
        g.presenter.destroy(&g.device);
        d24::close(&g.device);
    }
    memory::close();
}
