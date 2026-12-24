//! hdr-probe: which HDR swapchains the Vulkan driver offers, and what `MoltenVK` does with the
//! Metal layer for each, with no window (nothing on screen, no focus taken).
//!
//! It makes a `CAMetalLayer` that belongs to no window, a Vulkan surface on it
//! (`VK_EXT_metal_surface`) with `VK_EXT_swapchain_colorspace`, lists the surface's
//! (format, colour space) pairs, asks `rsx::hdr::pick` what the backend would choose with HDR
//! off and on (Apple order, then the other platforms' order), and for each HDR choice creates
//! the swapchain, clears an image to 2.0 (twice SDR white), presents it, and reads back the
//! layer's `wantsExtendedDynamicRangeContent` and colour space. It also prints the main
//! screen's EDR headroom (`maximumPotentialExtendedDynamicRangeColorComponentValue`: what the
//! display can show; `maximumExtendedDynamicRangeColorComponentValue`: what it allows now).
//!
//! ```text
//! VK_DRIVER_FILES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json \
//!   DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib hdr-probe
//! ```

#[cfg(not(target_vendor = "apple"))]
fn main() {
    eprintln!("hdr-probe: macOS only (it probes MoltenVK on a window-less CAMetalLayer)");
    std::process::exit(2);
}

#[cfg(target_vendor = "apple")]
fn main() {
    if let Err(e) = apple::run() {
        eprintln!("hdr-probe: {e}");
        std::process::exit(1);
    }
}

#[cfg(target_vendor = "apple")]
mod apple {
    use ash::{ext, khr, vk};
    use objc2::MainThreadMarker;
    use objc2_app_kit::NSScreen;
    use objc2_core_foundation::{CGPoint, CGRect, CGSize};
    use objc2_core_graphics::CGColorSpace;
    use objc2_quartz_core::CAMetalLayer;
    use perihelion_runtime::rsx::hdr;
    use std::ffi::{CStr, c_char};

    type Res<T> = Result<T, String>;

    fn ck<T>(r: Result<T, vk::Result>, what: &str) -> Res<T> {
        r.map_err(|e| format!("{what}: {e:?}"))
    }

    const fn space_name(cs: i32) -> &'static str {
        match cs {
            0 => "SRGB_NONLINEAR",
            1_000_104_001 => "DISPLAY_P3_NONLINEAR",
            1_000_104_002 => "EXTENDED_SRGB_LINEAR",
            1_000_104_003 => "DISPLAY_P3_LINEAR",
            1_000_104_004 => "DCI_P3_NONLINEAR",
            1_000_104_005 => "BT709_LINEAR",
            1_000_104_006 => "BT709_NONLINEAR",
            1_000_104_007 => "BT2020_LINEAR",
            1_000_104_008 => "HDR10_ST2084",
            1_000_104_009 => "DOLBYVISION",
            1_000_104_010 => "HDR10_HLG",
            1_000_104_011 => "ADOBERGB_LINEAR",
            1_000_104_012 => "ADOBERGB_NONLINEAR",
            1_000_104_013 => "PASS_THROUGH",
            1_000_104_014 => "EXTENDED_SRGB_NONLINEAR",
            _ => "?",
        }
    }

    fn layer_state(layer: &CAMetalLayer) -> String {
        let name = layer
            .colorspace()
            .and_then(|c| CGColorSpace::name(Some(&c)))
            .map_or_else(|| "none".to_owned(), |n| n.to_string());
        format!(
            "wantsExtendedDynamicRangeContent {}, colorspace {name}",
            layer.wantsExtendedDynamicRangeContent()
        )
    }

    pub fn run() -> Res<()> {
        let mtm = MainThreadMarker::new().ok_or("not on the main thread")?;
        if let Some(s) = NSScreen::mainScreen(mtm) {
            println!(
                "main screen EDR headroom: potential {:.2}, now {:.2}",
                s.maximumPotentialExtendedDynamicRangeColorComponentValue(),
                s.maximumExtendedDynamicRangeColorComponentValue()
            );
        }

        // SAFETY: loading the system's Vulkan loader.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("Vulkan loader: {e}"))?;
        let exts: [*const c_char; 4] = [
            khr::surface::NAME.as_ptr(),
            ext::metal_surface::NAME.as_ptr(),
            ext::swapchain_colorspace::NAME.as_ptr(),
            khr::portability_enumeration::NAME.as_ptr(),
        ];
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
        let ici = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&exts)
            .flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        // SAFETY: valid create info whose pointers outlive the call.
        let instance = ck(
            unsafe { entry.create_instance(&ici, None) },
            "vkCreateInstance",
        )?;

        let layer = CAMetalLayer::new();
        let frame = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(256.0, 256.0));
        layer.setFrame(frame);
        layer.setDrawableSize(CGSize::new(256.0, 256.0));
        println!("layer before: {}", layer_state(&layer));

        let ms = ext::metal_surface::Instance::new(&entry, &instance);
        let sci = vk::MetalSurfaceCreateInfoEXT::default()
            .layer(objc2::rc::Retained::as_ptr(&layer).cast());
        // SAFETY: the layer outlives the surface (both live to the end of this function).
        let surface = ck(
            unsafe { ms.create_metal_surface(&sci, None) },
            "vkCreateMetalSurfaceEXT",
        )?;
        let si = khr::surface::Instance::new(&entry, &instance);

        // SAFETY: a valid instance.
        let phys = ck(
            unsafe { instance.enumerate_physical_devices() },
            "enumerate",
        )?;
        let pd = *phys.first().ok_or("no Vulkan device")?;
        // SAFETY: a valid device.
        let props = unsafe { instance.get_physical_device_properties(pd) };
        // SAFETY: a NUL-terminated name from the driver.
        let dev_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) };
        println!("device: {}", dev_name.to_string_lossy());
        // SAFETY: a valid device.
        let qf = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let family = (0..u32::try_from(qf.len()).unwrap_or(0))
            .find(|&i| {
                qf[i as usize].queue_flags.contains(vk::QueueFlags::GRAPHICS)
                    // SAFETY: valid handles.
                    && unsafe { si.get_physical_device_surface_support(pd, i, surface) }
                        .unwrap_or(false)
            })
            .ok_or("no queue family presents to the layer")?;

        // SAFETY: valid handles.
        let fmts = ck(
            unsafe { si.get_physical_device_surface_formats(pd, surface) },
            "formats",
        )?;
        let pairs: Vec<(i32, i32)> = fmts
            .iter()
            .map(|f| (f.format.as_raw(), f.color_space.as_raw()))
            .collect();
        println!("surface formats ({}):", pairs.len());
        for (f, cs) in &pairs {
            println!("  format {f:4}  {} ({cs})", space_name(*cs));
        }
        let choices = [
            ("off", hdr::pick(hdr::OFF, &pairs, true)),
            ("on, Apple order", hdr::pick(hdr::ON, &pairs, true)),
            (
                "on, other platforms' order",
                hdr::pick(hdr::ON, &pairs, false),
            ),
        ];
        for (what, c) in &choices {
            match c {
                Some((i, out)) => println!(
                    "pick {what}: format {} {} -> out {out}",
                    pairs[*i].0,
                    space_name(pairs[*i].1)
                ),
                None => println!("pick {what}: none"),
            }
        }

        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&prio)];
        let dexts: [*const c_char; 2] = [
            khr::swapchain::NAME.as_ptr(),
            khr::portability_subset::NAME.as_ptr(),
        ];
        let dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_extension_names(&dexts);
        // SAFETY: valid create info.
        let device = ck(
            unsafe { instance.create_device(pd, &dci, None) },
            "vkCreateDevice",
        )?;
        // SAFETY: the queue family made above.
        let queue = unsafe { device.get_device_queue(family, 0) };
        let sw = khr::swapchain::Device::new(&instance, &device);
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: valid device.
        let pool = ck(
            unsafe { device.create_command_pool(&pool_ci, None) },
            "pool",
        )?;

        let mut seen = Vec::new();
        for (what, c) in &choices[1..] {
            let Some((i, out)) = *c else { continue };
            if out == hdr::OUT_SDR || seen.contains(&i) {
                continue;
            }
            seen.push(i);
            let f = fmts[i];
            // SAFETY: valid handles.
            let caps = ck(
                unsafe { si.get_physical_device_surface_capabilities(pd, surface) },
                "caps",
            )?;
            let ext = if caps.current_extent.width == u32::MAX {
                vk::Extent2D {
                    width: 256,
                    height: 256,
                }
            } else {
                caps.current_extent
            };
            let ci = vk::SwapchainCreateInfoKHR::default()
                .surface(surface)
                .min_image_count(caps.min_image_count.max(2))
                .image_format(f.format)
                .image_color_space(f.color_space)
                .image_extent(ext)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::TRANSFER_DST)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                .present_mode(vk::PresentModeKHR::FIFO)
                .clipped(true);
            // SAFETY: valid create info.
            let chain = ck(
                unsafe { sw.create_swapchain(&ci, None) },
                "vkCreateSwapchainKHR",
            )?;
            println!(
                "swapchain {what} ({} {}): layer {}",
                f.format.as_raw(),
                space_name(f.color_space.as_raw()),
                layer_state(&layer)
            );
            // SAFETY: valid swapchain.
            let imgs = ck(unsafe { sw.get_swapchain_images(chain) }, "images")?;
            let fence = ck(
                // SAFETY: valid device.
                unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) },
                "fence",
            )?;
            // SAFETY: valid handles; a one-second timeout so a layer that never vends a
            // drawable can't hang the probe.
            let acq = unsafe {
                sw.acquire_next_image(chain, 1_000_000_000, vk::Semaphore::null(), fence)
            };
            match acq {
                Ok((idx, _)) => {
                    // SAFETY: valid fence.
                    ck(
                        unsafe { device.wait_for_fences(&[fence], true, u64::MAX) },
                        "wait",
                    )?;
                    let ai = vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1);
                    // SAFETY: valid pool.
                    let cb = ck(unsafe { device.allocate_command_buffers(&ai) }, "cb")?[0];
                    let rr = vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1);
                    let img = imgs[idx as usize];
                    let to = |old, new| {
                        vk::ImageMemoryBarrier::default()
                            .old_layout(old)
                            .new_layout(new)
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .image(img)
                            .subresource_range(rr)
                    };
                    // SAFETY: recording into a fresh command buffer.
                    unsafe {
                        ck(
                            device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()),
                            "begin",
                        )?;
                        device.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::TOP_OF_PIPE,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[to(
                                vk::ImageLayout::UNDEFINED,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            )],
                        );
                        let v = if out == hdr::OUT_PQ { 0.75 } else { 2.0 };
                        device.cmd_clear_color_image(
                            cb,
                            img,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &vk::ClearColorValue {
                                float32: [v, v, v, 1.0],
                            },
                            &[rr],
                        );
                        device.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[to(
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                vk::ImageLayout::PRESENT_SRC_KHR,
                            )],
                        );
                        ck(device.end_command_buffer(cb), "end")?;
                        let cbs = [cb];
                        let submit = vk::SubmitInfo::default().command_buffers(&cbs);
                        ck(
                            device.queue_submit(queue, &[submit], vk::Fence::null()),
                            "submit",
                        )?;
                        ck(device.queue_wait_idle(queue), "idle")?;
                        let chains = [chain];
                        let idxs = [idx];
                        let pi = vk::PresentInfoKHR::default()
                            .swapchains(&chains)
                            .image_indices(&idxs);
                        let pr = sw.queue_present(queue, &pi);
                        println!("  cleared to {v} and presented: {pr:?}");
                        ck(device.queue_wait_idle(queue), "idle")?;
                    }
                }
                Err(e) => println!("  acquire on the window-less layer: {e:?} (not presented)"),
            }
            // SAFETY: idle device; these objects are ours.
            unsafe {
                device.destroy_fence(fence, None);
                sw.destroy_swapchain(chain, None);
            }
            println!("  layer after: {}", layer_state(&layer));
        }
        // SAFETY: idle device; tear down in reverse order.
        unsafe {
            device.destroy_command_pool(pool, None);
            device.destroy_device(None);
            si.destroy_surface(surface, None);
            instance.destroy_instance(None);
        }
        Ok(())
    }
}
