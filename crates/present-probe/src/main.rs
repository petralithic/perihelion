//! present-probe: what each Vulkan present mode costs a frame loop shaped like the RSX backend's
//! window present, measured on the machine's own display and driver.
//!
//! A small window (no focus taken, kept above other windows so the compositor shows it) gets a
//! frame loop that spends `--cpu-ms` of CPU per frame, clears a 2560x1440 image and blits it into
//! the swapchain image as the backend does, then presents. Per mode it prints the frames made
//! and shown a second, how long the loop was blocked in acquire, submit and present, and, where
//! the driver has `VK_GOOGLE_display_timing` (`MoltenVK` does), when each frame reached the display:
//! the latency from the frame's start (when a game would read input) to that moment, and the
//! spacing of shown frames.
//!
//! Modes: `fifo`, `mailbox`, `immediate`, `vrr` (FIFO with the frame cap a variable-refresh
//! display needs: [`vrr_cap`] of its refresh), `vrr-timed` (the same with each present given a
//! display time, `presentAtTime` on Metal), and `fifo@N`, `immediate@N` and the like for a mode with
//! a cap of N fps.
//!
//! ```text
//! present-probe [--seconds S] [--cpu-ms MS] [--modes fifo,mailbox,immediate,vrr,vrr-timed]
//! ```
//!
//! A mode can add `+iN` (a swapchain of N images instead of one over the minimum) and `+rN`
//! (skip the present of a frame that comes less than N% of a refresh after the last present,
//! an app-side mailbox), as in `immediate+i2`.
//!
//! On a Mac, point the loader at the game's `MoltenVK` (`VK_DRIVER_FILES=.../MoltenVK_icd.json`)
//! and, with Homebrew's loader, `DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib`.

use std::ffi::{CStr, c_char};
use std::fmt::Write as _;
use std::time::Duration;

use ash::vk;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalPosition, LogicalSize};
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId, WindowLevel};

const OFF_W: u32 = 2560;
const OFF_H: u32 = 1440;
const IN_FLIGHT: usize = 3;

/// The cap that keeps a variable-refresh display in its range.
///
/// 3% under its refresh, and at least 3 fps under (120 Hz: 116, 144: 139, 240: 232), so
/// frame-time jitter never reaches the refresh limit where FIFO would start waiting for it.
#[must_use]
pub fn vrr_cap(hz: u32) -> u32 {
    (hz * 97 / 100).min(hz.saturating_sub(3)).max(1)
}

/// Monotonic nanoseconds in the clock the display timing uses (`CLOCK_UPTIME_RAW`, the
/// `mach_absolute_time` that `CACurrentMediaTime` reads, on Apple; `CLOCK_MONOTONIC` on other
/// Unix systems). Elsewhere (Windows) an `Instant` from the first call: no Windows driver
/// reports display timing, so only the loop's own times use it there.
#[cfg(unix)]
fn now_ns() -> u64 {
    #[cfg(target_vendor = "apple")]
    const CLOCK: libc::clockid_t = libc::CLOCK_UPTIME_RAW;
    #[cfg(not(target_vendor = "apple"))]
    const CLOCK: libc::clockid_t = libc::CLOCK_MONOTONIC;
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid out pointer.
    unsafe { libc::clock_gettime(CLOCK, &raw mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// See the Unix `now_ns`.
#[cfg(not(unix))]
fn now_ns() -> u64 {
    static BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    BASE.get_or_init(std::time::Instant::now)
        .elapsed()
        .as_nanos() as u64
}

fn spin_until(t: u64) {
    loop {
        let n = now_ns();
        if n >= t {
            return;
        }
        if t - n > 1_500_000 {
            std::thread::sleep(Duration::from_nanos(t - n - 1_000_000));
        } else {
            std::hint::spin_loop();
        }
    }
}

#[derive(Clone, Debug)]
struct Mode {
    name: String,
    present: vk::PresentModeKHR,
    /// 0: no cap; [`u32::MAX`]: [`vrr_cap`] of the display's refresh.
    cap: u32,
    timed: bool,
    /// Swapchain images (0: one over the surface's minimum, as the backend asks).
    images: u32,
    /// Skip a frame's present when it comes less than this percentage of a refresh after
    /// the last one; 0 never skips.
    gap_pct: u64,
}

/// Ends the run with `msg`: a malformed argument shouldn't give numbers for a mode not asked for.
fn die(msg: &str) -> ! {
    eprintln!("present-probe: {msg}");
    std::process::exit(2)
}

fn parse_mode(s: &str) -> Mode {
    let mut parts = s.split('+');
    let head = parts.next().unwrap_or_default();
    let (mut images, mut gap_pct) = (0, 0);
    for p in parts {
        let mut chars = p.chars();
        let (k, v) = (chars.next(), chars.as_str());
        match (k, v.parse()) {
            (Some('i'), Ok(n)) => images = n,
            (Some('r'), Ok(n)) => gap_pct = u64::from(n),
            _ => die(&format!("mode {s}: option +{p} is not +iN or +rN")),
        }
    }
    let (base, cap) = head.split_once('@').map_or((head, 0), |(b, c)| {
        (
            b,
            c.parse()
                .unwrap_or_else(|_| die(&format!("mode {s}: cap @{c} is not a number"))),
        )
    });
    let (present, cap, timed) = match base {
        "fifo" => (vk::PresentModeKHR::FIFO, cap, false),
        "mailbox" => (vk::PresentModeKHR::MAILBOX, cap, false),
        "immediate" => (vk::PresentModeKHR::IMMEDIATE, cap, false),
        "vrr" => (vk::PresentModeKHR::FIFO, u32::MAX, false),
        "vrr-timed" => (vk::PresentModeKHR::FIFO, u32::MAX, true),
        other => die(&format!("unknown mode {other}")),
    };
    Mode {
        name: s.to_string(),
        present,
        cap,
        timed,
        images,
        gap_pct,
    }
}

struct Config {
    seconds: f64,
    cpu_ms: f64,
    modes: Vec<Mode>,
}

fn parse_args() -> Config {
    let mut c = Config {
        seconds: 8.0,
        cpu_ms: 4.0,
        modes: ["fifo", "mailbox", "immediate", "vrr", "vrr-timed"]
            .iter()
            .map(|m| parse_mode(m))
            .collect(),
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--seconds" => c.seconds = v.parse().expect("--seconds"),
            "--cpu-ms" => c.cpu_ms = v.parse().expect("--cpu-ms"),
            "--modes" => c.modes = v.split(',').map(parse_mode).collect(),
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    c
}

#[derive(Default)]
struct Samples {
    frames: u64,
    skipped: u64,
    /// Presents the display timing has reported, shown or not.
    reported: u64,
    acquire: Vec<u64>,
    submit: Vec<u64>,
    present: Vec<u64>,
    gpu_wait: Vec<u64>,
    /// present id -> frame start.
    starts: Vec<u64>,
    /// (present id, actual present time) for frames the display showed.
    shown: Vec<(u32, u64)>,
}

fn pct(v: &mut [u64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_unstable();
    let i = ((v.len() as f64 * p).ceil() as usize).clamp(1, v.len()) - 1;
    v[i] as f64 / 1e6
}

fn avg(v: &[u64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<u64>() as f64 / v.len() as f64 / 1e6
    }
}

struct Vk {
    _entry: ash::Entry,
    instance: ash::Instance,
    surface_fn: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    phys: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    swap_fn: ash::khr::swapchain::Device,
    timing_fn: Option<ash::google::display_timing::Device>,
    wait_fn: Option<ash::khr::present_wait::Device>,
    off: vk::Image,
    off_mem: vk::DeviceMemory,
    pool: vk::CommandPool,
    cmds: Vec<vk::CommandBuffer>,
    fences: Vec<vk::Fence>,
    acquired: Vec<vk::Semaphore>,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    done: Vec<vk::Semaphore>,
    extent: vk::Extent2D,
    /// The window's size in pixels, for surfaces that leave the extent to the app (Wayland).
    win_extent: vk::Extent2D,
}

impl Vk {
    #[allow(clippy::too_many_lines)] // one straight Vulkan setup
    fn new(window: &Window) -> Self {
        // SAFETY: loads the system's Vulkan loader (or MoltenVK) once for the process.
        let entry = unsafe { ash::Entry::load() }.expect("no Vulkan loader");
        let display = window.display_handle().unwrap().as_raw();
        let mut exts: Vec<*const c_char> = ash_window::enumerate_required_extensions(display)
            .unwrap()
            .to_vec();
        // SAFETY: plain enumeration.
        let have: Vec<_> = unsafe { entry.enumerate_instance_extension_properties(None) }
            .unwrap()
            .iter()
            .map(|e| e.extension_name_as_c_str().unwrap().to_owned())
            .collect();
        let mut flags = vk::InstanceCreateFlags::empty();
        if have
            .iter()
            .any(|e| e.as_c_str() == ash::khr::portability_enumeration::NAME)
        {
            exts.push(ash::khr::portability_enumeration::NAME.as_ptr());
            flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let ici = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&exts)
            .flags(flags);
        // SAFETY: valid create info.
        let instance = unsafe { entry.create_instance(&ici, None) }.unwrap();
        // SAFETY: handles from a live window.
        let surface = unsafe {
            ash_window::create_surface(
                &entry,
                &instance,
                display,
                window.window_handle().unwrap().as_raw(),
                None,
            )
        }
        .unwrap();
        let surface_fn = ash::khr::surface::Instance::new(&entry, &instance);
        // SAFETY: plain queries on live handles.
        let (phys, family) = unsafe {
            instance
                .enumerate_physical_devices()
                .unwrap()
                .into_iter()
                .find_map(|pd| {
                    instance
                        .get_physical_device_queue_family_properties(pd)
                        .iter()
                        .enumerate()
                        .find(|(i, q)| {
                            q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                                && surface_fn
                                    .get_physical_device_surface_support(pd, *i as u32, surface)
                                    .unwrap_or(false)
                        })
                        .map(|(i, _)| (pd, i as u32))
                })
                .expect("no device can present to the window")
        };
        // SAFETY: plain enumeration.
        let dev_have: Vec<_> = unsafe { instance.enumerate_device_extension_properties(phys) }
            .unwrap()
            .iter()
            .map(|e| e.extension_name_as_c_str().unwrap().to_owned())
            .collect();
        let has = |n: &CStr| dev_have.iter().any(|e| e.as_c_str() == n);
        let mut dexts = vec![ash::khr::swapchain::NAME.as_ptr()];
        if has(ash::khr::portability_subset::NAME) {
            dexts.push(ash::khr::portability_subset::NAME.as_ptr());
        }
        let timing = has(ash::google::display_timing::NAME);
        if timing {
            dexts.push(ash::google::display_timing::NAME.as_ptr());
        }
        let wait = has(ash::khr::present_id::NAME) && has(ash::khr::present_wait::NAME);
        if wait {
            dexts.push(ash::khr::present_id::NAME.as_ptr());
            dexts.push(ash::khr::present_wait::NAME.as_ptr());
        }
        let prio = [1.0];
        let qci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&prio)];
        let mut id_feat = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
        let mut wait_feat = vk::PhysicalDevicePresentWaitFeaturesKHR::default().present_wait(true);
        let mut dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_extension_names(&dexts);
        if wait {
            dci = dci.push_next(&mut id_feat).push_next(&mut wait_feat);
        }
        // SAFETY: valid create info.
        let device = unsafe { instance.create_device(phys, &dci, None) }.unwrap();
        // SAFETY: the queue the device was made with.
        let queue = unsafe { device.get_device_queue(family, 0) };
        let swap_fn = ash::khr::swapchain::Device::new(&instance, &device);
        let timing_fn =
            timing.then(|| ash::google::display_timing::Device::new(&instance, &device));
        let wait_fn = wait.then(|| ash::khr::present_wait::Device::new(&instance, &device));

        // The frame the game renders: an offscreen 2560x1440 colour target.
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::B8G8R8A8_UNORM)
            .extent(vk::Extent3D {
                width: OFF_W,
                height: OFF_H,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
        // SAFETY: valid create info; memory bound right after.
        let (off, off_mem) = unsafe {
            let img = device.create_image(&ici, None).unwrap();
            let req = device.get_image_memory_requirements(img);
            let props = instance.get_physical_device_memory_properties(phys);
            let ty = (0..props.memory_type_count)
                .find(|&i| {
                    req.memory_type_bits & (1 << i) != 0
                        && props.memory_types[i as usize]
                            .property_flags
                            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                })
                .unwrap();
            let mem = device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty),
                    None,
                )
                .unwrap();
            device.bind_image_memory(img, mem, 0).unwrap();
            (img, mem)
        };
        // SAFETY: valid create infos on a live device.
        let (pool, cmds, fences, acquired) = unsafe {
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap();
            let cmds = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(IN_FLIGHT as u32),
                )
                .unwrap();
            let fences = (0..IN_FLIGHT)
                .map(|_| {
                    device
                        .create_fence(
                            &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                            None,
                        )
                        .unwrap()
                })
                .collect();
            let acquired = (0..IN_FLIGHT)
                .map(|_| {
                    device
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                        .unwrap()
                })
                .collect();
            (pool, cmds, fences, acquired)
        };
        Self {
            _entry: entry,
            instance,
            surface_fn,
            surface,
            phys,
            device,
            queue,
            swap_fn,
            timing_fn,
            wait_fn,
            off,
            off_mem,
            pool,
            cmds,
            fences,
            acquired,
            swapchain: vk::SwapchainKHR::null(),
            images: vec![],
            done: vec![],
            extent: vk::Extent2D::default(),
            win_extent: vk::Extent2D {
                width: window.inner_size().width,
                height: window.inner_size().height,
            },
        }
    }

    /// A swapchain in `mode` (FIFO when the surface lacks it), as the backend makes it:
    /// one image over the minimum, three at least for mailbox. `images` over 0 sets the count
    /// instead (at least the surface's minimum), mailbox included: `mailbox+i2` measures a
    /// two-image mailbox on purpose. Returns the mode it got, or `None` when the window has no
    /// area to present to (minimised).
    fn swapchain(&mut self, mode: vk::PresentModeKHR, images: u32) -> Option<vk::PresentModeKHR> {
        // SAFETY: live handles; the old swapchain is idle (device_wait_idle) before it goes.
        unsafe {
            self.device.device_wait_idle().unwrap();
            let caps = self
                .surface_fn
                .get_physical_device_surface_capabilities(self.phys, self.surface)
                .unwrap();
            let modes = self
                .surface_fn
                .get_physical_device_surface_present_modes(self.phys, self.surface)
                .unwrap();
            let mode = if modes.contains(&mode) {
                mode
            } else {
                vk::PresentModeKHR::FIFO
            };
            let fmt = self
                .surface_fn
                .get_physical_device_surface_formats(self.phys, self.surface)
                .unwrap()
                .into_iter()
                .find(|f| {
                    // The blit converts from the offscreen B8G8R8A8 image to either.
                    matches!(
                        f.format,
                        vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
                    )
                })
                .expect("no B8G8R8A8_UNORM or R8G8B8A8_UNORM surface format");
            let alpha = [
                vk::CompositeAlphaFlagsKHR::OPAQUE,
                vk::CompositeAlphaFlagsKHR::INHERIT,
                vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
                vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
            ]
            .into_iter()
            .find(|a| caps.supported_composite_alpha.contains(*a))
            .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);
            let mut count = if images > 0 {
                images.max(caps.min_image_count)
            } else {
                caps.min_image_count + 1
            };
            if mode == vk::PresentModeKHR::MAILBOX && images == 0 {
                count = count.max(3);
            }
            if caps.max_image_count > 0 {
                count = count.min(caps.max_image_count);
            }
            self.extent = if caps.current_extent.width == u32::MAX {
                vk::Extent2D {
                    width: self
                        .win_extent
                        .width
                        .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                    height: self
                        .win_extent
                        .height
                        .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
                }
            } else {
                caps.current_extent
            };
            if self.extent.width == 0 || self.extent.height == 0 {
                return None;
            }
            let old = self.swapchain;
            let sci = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface)
                .min_image_count(count)
                .image_format(fmt.format)
                .image_color_space(fmt.color_space)
                .image_extent(self.extent)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::TRANSFER_DST)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(alpha)
                .present_mode(mode)
                .clipped(true)
                .old_swapchain(old);
            self.swapchain = self.swap_fn.create_swapchain(&sci, None).unwrap();
            if old != vk::SwapchainKHR::null() {
                self.swap_fn.destroy_swapchain(old, None);
            }
            for s in self.done.drain(..) {
                self.device.destroy_semaphore(s, None);
            }
            self.images = self.swap_fn.get_swapchain_images(self.swapchain).unwrap();
            self.done = self
                .images
                .iter()
                .map(|_| {
                    self.device
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                        .unwrap()
                })
                .collect();
            Some(mode)
        }
    }

    /// The frame: clear the offscreen target, then (with a swapchain image) blit it there.
    fn record(&self, cmd: vk::CommandBuffer, dst: Option<vk::Image>, frame: u64) {
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let barrier = |img, old, new, src, dstm| {
            vk::ImageMemoryBarrier::default()
                .image(img)
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(src)
                .dst_access_mask(dstm)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .subresource_range(range)
        };
        let shade = (frame % 64) as f32 / 64.0;
        // SAFETY: `cmd` is reset and idle (its fence was waited on).
        unsafe {
            let d = &self.device;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &std::iter::once(self.off)
                    .chain(dst)
                    .map(|img| {
                        barrier(
                            img,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::AccessFlags::empty(),
                            vk::AccessFlags::TRANSFER_WRITE,
                        )
                    })
                    .collect::<Vec<_>>(),
            );
            d.cmd_clear_color_image(
                cmd,
                self.off,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearColorValue {
                    float32: [shade, 0.2, 1.0 - shade, 1.0],
                },
                &[range],
            );
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    self.off,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                )],
            );
            let Some(dst) = dst else {
                d.end_command_buffer(cmd).unwrap();
                return;
            };
            let sub = vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            };
            let blit = vk::ImageBlit {
                src_subresource: sub,
                src_offsets: [
                    vk::Offset3D::default(),
                    vk::Offset3D {
                        x: OFF_W as i32,
                        y: OFF_H as i32,
                        z: 1,
                    },
                ],
                dst_subresource: sub,
                dst_offsets: [
                    vk::Offset3D::default(),
                    vk::Offset3D {
                        x: self.extent.width as i32,
                        y: self.extent.height as i32,
                        z: 1,
                    },
                ],
            };
            d.cmd_blit_image(
                cmd,
                self.off,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[blit],
                vk::Filter::LINEAR,
            );
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    dst,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::empty(),
                )],
            );
            d.end_command_buffer(cmd).unwrap();
        }
    }

    fn collect_timing(&self, s: &mut Samples) {
        if let Some(t) = &self.timing_fn {
            // SAFETY: a live swapchain.
            if let Ok(past) = unsafe { t.get_past_presentation_timing(self.swapchain) } {
                s.reported += past.len() as u64;
                s.shown.extend(
                    past.iter()
                        .filter(|p| p.actual_present_time > 0)
                        .map(|p| (p.present_id, p.actual_present_time)),
                );
            }
        }
    }

    /// One mode for `seconds`; prints its line. `monitor_hz` is the window system's refresh
    /// rate for the window's display, when it knows one; otherwise the driver's refresh cycle
    /// (`VK_GOOGLE_display_timing`), else 60.
    fn run(&mut self, mode: &Mode, cfg: &Config, monitor_hz: Option<u32>) {
        let Some(mut got) = self.swapchain(mode.present, mode.images) else {
            println!(
                "{:<12} skipped: the window has no area (minimised?)",
                mode.name
            );
            return;
        };
        let refresh_hz = monitor_hz
            .or_else(|| {
                let t = self.timing_fn.as_ref()?;
                // SAFETY: a live swapchain.
                let r = unsafe { t.get_refresh_cycle_duration(self.swapchain) }.ok()?;
                (r.refresh_duration > 0).then(|| (1e9 / r.refresh_duration as f64).round() as u32)
            })
            .unwrap_or(60);
        let mut recreated = 0u32;
        let mut skipped = 0u64;
        let mut presented = 0u64;
        let mut last_present = 0u64;
        let refresh_ns = 1_000_000_000 / u64::from(refresh_hz.max(1));
        let cap = if mode.cap == u32::MAX {
            vrr_cap(refresh_hz)
        } else {
            mode.cap
        };
        let period = if cap > 0 {
            1_000_000_000 / u64::from(cap)
        } else {
            0
        };
        let mut s = Samples::default();
        let begin = now_ns();
        let end = begin + (cfg.seconds * 1e9) as u64;
        let mut deadline = begin;
        let mut desired = 0u64;
        let cpu = (cfg.cpu_ms * 1e6) as u64;
        while now_ns() < end {
            if period > 0 {
                deadline += period;
                let n = now_ns();
                if deadline < n {
                    deadline = n;
                }
                spin_until(deadline);
            }
            let start = now_ns();
            spin_until(start + cpu); // the game's CPU side of a frame
            let slot = (s.frames % IN_FLIGHT as u64) as usize;
            let d = &self.device;
            let t0 = now_ns();
            // SAFETY: live handles; each slot's command buffer is reused only after its fence.
            unsafe {
                d.wait_for_fences(&[self.fences[slot]], true, u64::MAX)
                    .unwrap();
            }
            let t1 = now_ns();
            // Mailbox kept by the app: a frame that comes less than `gap_pct`% of a refresh
            // after the last present is drawn but not presented, so the loop doesn't wait for a
            // drawable and the next present carries a newer frame. (Counting presents not yet
            // shown doesn't work on MoltenVK: `VK_KHR_present_wait` signals when the GPU
            // finishes, and Metal holds back the presented callback of the last one or two
            // presents until more come, so a count from `VK_GOOGLE_display_timing` stalls.)
            let busy = mode.gap_pct > 0
                && presented > 0
                && (t1 - last_present) * 100 < refresh_ns * mode.gap_pct;
            if busy {
                // SAFETY: as above.
                unsafe { d.reset_fences(&[self.fences[slot]]) }.unwrap();
                let cmd = self.cmds[slot];
                self.record(cmd, None, s.frames);
                let cmds = [cmd];
                let si = vk::SubmitInfo::default().command_buffers(&cmds);
                // SAFETY: as above.
                unsafe { d.queue_submit(self.queue, &[si], self.fences[slot]) }.unwrap();
                s.gpu_wait.push(t1 - t0);
                s.submit.push(now_ns() - t1);
                s.acquire.push(0);
                s.present.push(0);
                skipped += 1;
                s.frames += 1;
                continue;
            }
            // SAFETY: as above.
            let acquired = unsafe {
                self.swap_fn.acquire_next_image(
                    self.swapchain,
                    u64::MAX,
                    self.acquired[slot],
                    vk::Fence::null(),
                )
            };
            let idx = match acquired {
                Ok((idx, _)) => idx,
                // The window moved to another display or changed size: a new swapchain, and
                // the slot's fence is still signalled (reset only after an acquire).
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    recreated += 1;
                    match self.swapchain(got, mode.images) {
                        Some(m) => got = m,
                        None => break,
                    }
                    continue;
                }
                Err(e) => panic!("acquire: {e}"),
            };
            // SAFETY: as above.
            unsafe { self.device.reset_fences(&[self.fences[slot]]) }.unwrap();
            let t2 = now_ns();
            let cmd = self.cmds[slot];
            self.record(cmd, Some(self.images[idx as usize]), s.frames);
            let wait = [self.acquired[slot]];
            let stages = [vk::PipelineStageFlags::TRANSFER];
            let signal = [self.done[idx as usize]];
            let cmds = [cmd];
            let si = vk::SubmitInfo::default()
                .wait_semaphores(&wait)
                .wait_dst_stage_mask(&stages)
                .command_buffers(&cmds)
                .signal_semaphores(&signal);
            let t3 = now_ns();
            // SAFETY: as above.
            unsafe { d.queue_submit(self.queue, &[si], self.fences[slot]) }.unwrap();
            let t4 = now_ns();
            let id = s.starts.len() as u32;
            s.starts.push(start);
            if mode.timed {
                // Ask for the frame one period after the last one asked for, or now if that's past.
                desired = (desired + period).max(now_ns());
            }
            let times = [vk::PresentTimeGOOGLE {
                present_id: id,
                desired_present_time: if mode.timed { desired } else { 0 },
            }];
            let mut times_info = vk::PresentTimesInfoGOOGLE::default().times(&times);
            let scs = [self.swapchain];
            let idxs = [idx];
            let mut pi = vk::PresentInfoKHR::default()
                .wait_semaphores(&signal)
                .swapchains(&scs)
                .image_indices(&idxs);
            if self.timing_fn.is_some() {
                pi = pi.push_next(&mut times_info);
            }
            presented += 1;
            let present_ids = [presented];
            let mut id_info = vk::PresentIdKHR::default().present_ids(&present_ids);
            if self.wait_fn.is_some() {
                pi = pi.push_next(&mut id_info);
            }
            // SAFETY: as above.
            let shown = unsafe { self.swap_fn.queue_present(self.queue, &pi) };
            let t5 = now_ns();
            if shown == Err(vk::Result::ERROR_OUT_OF_DATE_KHR) {
                recreated += 1;
                match self.swapchain(got, mode.images) {
                    Some(m) => got = m,
                    None => break,
                }
            }
            last_present = t5;
            s.gpu_wait.push(t1 - t0);
            s.acquire.push(t2 - t1);
            s.submit.push(t4 - t3);
            s.present.push(t5 - t4);
            s.frames += 1;
            if s.frames % 32 == 0 {
                self.collect_timing(&mut s);
            }
        }
        let elapsed = (now_ns() - begin) as f64 / 1e9;
        // SAFETY: live device.
        unsafe { self.device.device_wait_idle().unwrap() };
        std::thread::sleep(Duration::from_millis(100));
        self.collect_timing(&mut s);
        s.skipped = skipped;
        self.report(mode, got, cap, elapsed, &mut s);
        if recreated > 0 {
            println!(
                "{:<12} swapchain out of date {recreated} times during the run (window moved or resized): treat it with care",
                mode.name
            );
        }
    }

    fn report(
        &self,
        mode: &Mode,
        got: vk::PresentModeKHR,
        cap: u32,
        elapsed: f64,
        s: &mut Samples,
    ) {
        let mut blocked: Vec<u64> = (0..s.acquire.len())
            .map(|i| s.gpu_wait[i] + s.acquire[i] + s.submit[i] + s.present[i])
            .collect();
        let mut line = format!(
            "{:<12} ({:?}, cap {}): made {:.1} fps, presented {:.1}, loop blocked avg {:.2} p99 {:.2} ms \
             (fence {:.2}, acquire {:.2}, submit {:.2}, present {:.2})",
            mode.name,
            got,
            if cap > 0 {
                cap.to_string()
            } else {
                "none".into()
            },
            s.frames as f64 / elapsed,
            (s.frames - s.skipped) as f64 / elapsed,
            avg(&blocked),
            pct(&mut blocked, 0.99),
            avg(&s.gpu_wait),
            avg(&s.acquire),
            avg(&s.submit),
            avg(&s.present),
        );
        if self.timing_fn.is_some() {
            s.shown.sort_unstable();
            s.shown.dedup_by_key(|p| p.0);
            let mut lat: Vec<u64> = s
                .shown
                .iter()
                .filter_map(|&(id, t)| t.checked_sub(*s.starts.get(id as usize)?))
                .collect();
            let dropped = s.shown.len() - lat.len();
            let mut times: Vec<u64> = s.shown.iter().map(|p| p.1).collect();
            times.sort_unstable();
            let mut gaps: Vec<u64> = times.windows(2).map(|w| w[1] - w[0]).collect();
            let shown = s.shown.len() as f64;
            let _ = write!(
                line,
                "; shown {:.1} fps ({:.0}% of presented), start-to-display avg {:.2} p50 {:.2} p99 {:.2} ms, \
                 shown-frame spacing p50 {:.2} p99 {:.2} ms",
                shown / elapsed,
                100.0 * shown / (s.frames - s.skipped).max(1) as f64,
                avg(&lat),
                pct(&mut lat, 0.5),
                pct(&mut lat, 0.99),
                pct(&mut gaps, 0.5),
                pct(&mut gaps, 0.99),
            );
            if dropped > 0 {
                // A display time before the frame's start: the driver's clock isn't this one.
                let _ = write!(
                    line,
                    "; {dropped} shown frames left out (display time before the frame's start: another clock?)"
                );
            }
        }
        println!("{line}");
    }
}

impl Drop for Vk {
    fn drop(&mut self) {
        // SAFETY: everything below was made by this device/instance and is idle after the wait.
        unsafe {
            let d = &self.device;
            let _ = d.device_wait_idle();
            for s in self.done.drain(..).chain(self.acquired.drain(..)) {
                d.destroy_semaphore(s, None);
            }
            for f in self.fences.drain(..) {
                d.destroy_fence(f, None);
            }
            d.destroy_command_pool(self.pool, None);
            d.destroy_image(self.off, None);
            d.free_memory(self.off_mem, None);
            self.swap_fn.destroy_swapchain(self.swapchain, None);
            d.destroy_device(None);
            self.surface_fn.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}

struct App {
    cfg: Config,
    /// Declared before `window`: the surface goes before the window it was made on.
    vk: Option<Vk>,
    window: Option<Window>,
    next: usize,
    warm: u32,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let mut attrs = Window::default_attributes()
            .with_title("present-probe")
            .with_inner_size(LogicalSize::new(480.0, 270.0))
            .with_resizable(false)
            .with_active(false)
            .with_window_level(WindowLevel::AlwaysOnTop);
        if let Some(m) = el.primary_monitor() {
            let size = m.size().to_logical::<f64>(m.scale_factor());
            attrs = attrs.with_position(LogicalPosition::new(size.width - 500.0, 40.0));
        }
        let window = el.create_window(attrs).expect("window");
        self.vk = Some(Vk::new(&window));
        self.window = Some(window);
        el.set_control_flow(ControlFlow::Poll);
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, ev: WindowEvent) {
        if matches!(ev, WindowEvent::CloseRequested) {
            self.vk = None; // the surface before its window
            el.exit();
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        // Let the window reach the screen before measuring.
        if self.warm < 30 {
            self.warm += 1;
            std::thread::sleep(Duration::from_millis(10));
            return;
        }
        let (Some(window), Some(vk)) = (&self.window, &mut self.vk) else {
            return;
        };
        let Some(mode) = self.cfg.modes.get(self.next).cloned() else {
            self.vk = None;
            el.exit();
            return;
        };
        let hz = window
            .current_monitor()
            .and_then(|m| m.refresh_rate_millihertz())
            .map(|mhz| (mhz + 500) / 1000);
        let size = window.inner_size();
        vk.win_extent = vk::Extent2D {
            width: size.width,
            height: size.height,
        };
        if self.next == 0 {
            println!(
                "present-probe: display {} Hz, CPU {:.1} ms a frame, {} s a mode, display timing {}",
                hz.map_or_else(|| "unknown (driver's or 60)".into(), |h| h.to_string()),
                self.cfg.cpu_ms,
                self.cfg.seconds,
                if vk.timing_fn.is_some() { "yes" } else { "no" }
            );
        }
        vk.run(&mode, &self.cfg, hz);
        self.next += 1;
    }
}

fn main() {
    let cfg = parse_args();
    let mut builder = EventLoop::builder();
    #[cfg(target_os = "macos")]
    {
        use winit::platform::macos::{ActivationPolicy, EventLoopBuilderExtMacOS};
        builder
            .with_activation_policy(ActivationPolicy::Accessory)
            .with_activate_ignoring_other_apps(false);
    }
    let el = builder.build().expect("event loop");
    let mut app = App {
        cfg,
        vk: None,
        window: None,
        next: 0,
        warm: 0,
    };
    el.run_app(&mut app).expect("run");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vrr_cap_stays_under_the_refresh() {
        assert_eq!(vrr_cap(120), 116);
        assert_eq!(vrr_cap(144), 139);
        assert_eq!(vrr_cap(165), 160);
        assert_eq!(vrr_cap(240), 232);
        assert_eq!(vrr_cap(60), 57);
    }
}
