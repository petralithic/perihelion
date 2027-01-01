//! A swapchain: the format, size and present mode it gets for the surface and the settings.

use crate::host_options::HostOptions;
use crate::host_ui::g_rsx_present_vsync;
use crate::rsx::vulkan::present;
use crate::rsx::{hdr, outside, present_mode};
use ash::{khr, vk};
use std::sync::atomic::Ordering::Relaxed;

/// "The window decides": a surface without a size of its own.
pub(super) const ANY: u32 = u32::MAX;

/// The surface, and what a swapchain on it needs.
pub struct Surface {
    pub instance: ash::Instance,
    pub calls: khr::surface::Instance,
    pub physical: vk::PhysicalDevice,
    pub family: u32,
    /// Null on Android while the app has no native window.
    pub surface: vk::SurfaceKHR,
}

impl Surface {
    pub fn capabilities(&self) -> Result<vk::SurfaceCapabilitiesKHR, vk::Result> {
        // SAFETY: the device and the surface are live.
        unsafe {
            self.calls
                .get_physical_device_surface_capabilities(self.physical, self.surface)
        }
    }

    /// Whether the queue that draws can present to it.
    pub fn takes_us(&self) -> bool {
        // SAFETY: as above.
        unsafe {
            self.calls
                .get_physical_device_surface_support(self.physical, self.family, self.surface)
        }
        .unwrap_or(false)
    }

    fn can_blit_to(&self, format: vk::Format) -> bool {
        // SAFETY: the instance and the device are live.
        let p = unsafe {
            self.instance
                .get_physical_device_format_properties(self.physical, format)
        };
        p.optimal_tiling_features
            .contains(vk::FormatFeatureFlags::BLIT_DST)
    }

    /// The format and what it carries. Not an sRGB one: the frame's values are shown as they are.
    fn format(&self, setting: i32) -> Option<(vk::SurfaceFormatKHR, i32)> {
        // SAFETY: the device and the surface are live.
        let all = unsafe {
            self.calls
                .get_physical_device_surface_formats(self.physical, self.surface)
        };
        let all = all
            .inspect_err(|e| {
                eprintln!("[RSX vulkan] vkGetPhysicalDeviceSurfaceFormatsKHR failed ({e})");
            })
            .ok()?;
        let Some(&first) = all.first() else {
            eprintln!("[RSX vulkan] surface reports no formats");
            return None;
        };
        if all.len() == 1 && first.format == vk::Format::UNDEFINED {
            let format = vk::Format::B8G8R8A8_UNORM;
            return Some((vk::SurfaceFormatKHR { format, ..first }, hdr::OUT_SDR));
        }
        let pairs: Vec<_> = all
            .iter()
            .map(|f| (f.format.as_raw(), f.color_space.as_raw()))
            .collect();
        for setting in [setting, hdr::OFF] {
            let Some((i, out)) = hdr::pick(setting, &pairs, cfg!(target_vendor = "apple")) else {
                break;
            };
            let f = all[i];
            if self.can_blit_to(f.format) {
                return Some((f, out));
            }
            eprintln!(
                "[RSX vulkan] swapchain format {} cannot be a blit destination",
                f.format.as_raw()
            );
        }
        None
    }

    fn mode(&self, setting: i32) -> vk::PresentModeKHR {
        // SAFETY: the device and the surface are live.
        let have = unsafe {
            self.calls
                .get_physical_device_surface_present_modes(self.physical, self.surface)
        };
        let have: Vec<_> = have
            .unwrap_or_default()
            .iter()
            .map(|m| m.as_raw())
            .collect();
        let picked = present_mode::pick(setting, &have);
        let limit = present_mode::limit(setting, picked, cfg!(target_vendor = "apple"));
        present_mode::set_limit(limit);
        g_rsx_present_vsync.store(limit, Relaxed);
        eprintln!(
            "[RSX vulkan] present mode {} for {}",
            match picked {
                present_mode::VK_MAILBOX => "mailbox",
                present_mode::VK_IMMEDIATE => "immediate",
                _ => "fifo",
            },
            present_mode::choice(setting).0.to_string_lossy()
        );
        vk::PresentModeKHR::from_raw(picked)
    }
}

/// The swapchain's size and transform on a surface like that. `pixels`: the window's, for a surface that
/// leaves the size to us. `landscape`: the game shows nothing else.
///
/// Android gives the panel's own way round: a landscape app on a portrait panel gets a portrait size and
/// a rotation. We draw upright, so the compositor is to rotate, and the size is turned to match. Where a
/// surface still says portrait (the AYN Thor's top screen, 1080x1920), the frame was squeezed.
pub(super) fn geometry(
    caps: &vk::SurfaceCapabilitiesKHR,
    pixels: impl FnOnce() -> [u32; 2],
    landscape: bool,
) -> (vk::Extent2D, vk::SurfaceTransformFlagsKHR) {
    type T = vk::SurfaceTransformFlagsKHR;
    let mut size = caps.current_extent;
    let turned = |e: vk::Extent2D| vk::Extent2D {
        width: e.height,
        height: e.width,
    };
    let mut transform = caps.current_transform;
    if caps.supported_transforms.contains(T::IDENTITY) && transform != T::IDENTITY {
        let quarter = T::ROTATE_90
            | T::ROTATE_270
            | T::HORIZONTAL_MIRROR_ROTATE_90
            | T::HORIZONTAL_MIRROR_ROTATE_270;
        if size.width != ANY && transform.intersects(quarter) {
            size = turned(size);
        }
        transform = T::IDENTITY;
    }
    if size.width == ANY {
        let [w, h] = pixels();
        let (min, max) = (caps.min_image_extent, caps.max_image_extent);
        size = vk::Extent2D {
            width: w.max(min.width).min(max.width),
            height: h.max(min.height).min(max.height),
        };
    }
    if landscape && size.height > size.width {
        size = turned(size);
    }
    (size, transform)
}

#[derive(Default)]
pub(super) struct Chain {
    pub handle: vk::SwapchainKHR,
    pub images: Vec<vk::Image>,
    /// By image: what the present waits for.
    pub drawn: Vec<vk::Semaphore>,
    pub size: vk::Extent2D,
    pub transform: vk::SurfaceTransformFlagsKHR,
    /// What it can be drawn into as, or undefined when it can only be copied to.
    pub draws_as: vk::Format,
    pub out: i32,
}

pub(super) enum Made {
    New(Chain),
    /// A minimised window has no pixels. The old one stays.
    NoArea,
    Failed,
}

/// What a swapchain needs, in the C's words when it lacks it.
fn refused(what: &str) -> Made {
    eprintln!("[RSX vulkan] {what}");
    Made::Failed
}

impl Chain {
    /// A new one, in place of `old`, which can only be destroyed afterwards.
    pub fn make(
        (d, calls): (&ash::Device, &khr::swapchain::Device),
        s: &Surface,
        o: &HostOptions,
        pixels: impl FnOnce() -> [u32; 2],
        old: vk::SwapchainKHR,
    ) -> Made {
        let caps = match s.capabilities() {
            Ok(c) => c,
            Err(e) => {
                return refused(&format!(
                    "vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed ({e})"
                ));
            }
        };
        let (copied, drawn) = (
            vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
        );
        if !caps.supported_usage_flags.contains(copied) {
            return refused("swapchain images cannot be blit destinations");
        }
        let Some((format, out)) = s.format(o.hdr) else {
            return Made::Failed;
        };
        let (size, transform) = geometry(&caps, pixels, cfg!(target_os = "android"));
        if size.width == 0 || size.height == 0 {
            return Made::NoArea;
        }
        type A = vk::CompositeAlphaFlagsKHR;
        let alpha = [A::OPAQUE, A::INHERIT, A::PRE_MULTIPLIED, A::POST_MULTIPLIED];
        let alpha = alpha
            .into_iter()
            .find(|&a| caps.supported_composite_alpha.contains(a));
        let mode = s.mode(o.vsync);
        // A made picture and its frame wait while another is shown.
        let least = if outside::makes_frames() { 3 } else { 1 };
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(s.surface)
            .min_image_count(present_mode::image_count(
                o.vsync,
                mode.as_raw(),
                caps.min_image_count.max(least),
                caps.max_image_count,
            ))
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(size)
            .image_array_layers(1)
            .image_usage(copied | (caps.supported_usage_flags & drawn))
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(transform)
            .composite_alpha(alpha.unwrap_or(A::OPAQUE))
            .present_mode(mode)
            .clipped(true)
            .old_swapchain(old);
        // SAFETY: the surface and the old swapchain are live, and no image of that is out.
        let handle = match unsafe { calls.create_swapchain(&info, None) } {
            Ok(h) => h,
            Err(e) => return refused(&format!("vkCreateSwapchainKHR failed ({e})")),
        };
        let mut c = Self {
            handle,
            size,
            transform,
            draws_as: if caps.supported_usage_flags.contains(drawn) {
                format.format
            } else {
                vk::Format::UNDEFINED
            },
            out,
            ..Self::default()
        };
        if let Err(e) = c.fill(d, calls) {
            c.destroy(d, calls);
            return refused(&format!("the swapchain's images could not be used ({e})"));
        }
        eprintln!(
            "[RSX vulkan] window swapchain {}x{}, {} images, format {}, colour space {} ({})",
            size.width,
            size.height,
            c.images.len(),
            format.format.as_raw(),
            format.color_space.as_raw(),
            match out {
                hdr::OUT_LINEAR => "HDR, extended linear",
                hdr::OUT_PQ => "HDR10",
                _ => "SDR",
            }
        );
        Made::New(c)
    }

    /// The driver may give more images than were asked for.
    fn fill(&mut self, d: &ash::Device, calls: &khr::swapchain::Device) -> Result<(), vk::Result> {
        // SAFETY: both are live.
        unsafe {
            self.images = calls.get_swapchain_images(self.handle)?;
            if self.images.is_empty() {
                return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
            }
            for _ in &self.images {
                let made = d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
                self.drawn.push(made);
            }
        }
        Ok(())
    }

    /// The device is idle, and no image out. Leaves an empty one.
    pub fn destroy(&mut self, d: &ash::Device, calls: &khr::swapchain::Device) {
        let was = std::mem::take(self);
        if was.handle == vk::SwapchainKHR::null() {
            return;
        }
        present::forget();
        // SAFETY: the caller's word.
        unsafe {
            for s in was.drawn {
                d.destroy_semaphore(s, None);
            }
            calls.destroy_swapchain(was.handle, None);
        }
    }
}
