//! The GPU tracer on a real Vulkan device, headless: the device made through
//! [`super::ph_rt_vk_rq_create_device`], frames of one triangle traced by the shadow pass and
//! the visibility bits checked, in ray-space mode and in world mode (kept bottom levels, the
//! instance level, GI with DDGI probes and materials). With
//! `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` (and synchronization validation on through
//! `VK_LAYER_ENABLES`) every validation message fails the test. Ignored by default: run them
//! with `cargo test -p perihelion-runtime --lib rq::smoke -- --ignored --test-threads=1` where a
//! driver has ray query (Mesa lavapipe does, as do NVIDIA, AMD and recent Adreno). Without one
//! they print why and pass.

use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicU32, Ordering};

use ash::vk;
use ash::vk::Handle;

/// Validation messages at warning level or above.
static REPORTED: AtomicU32 = AtomicU32::new(0);

unsafe extern "system" fn report(
    sev: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: the layer's callback data, valid for the call.
    let msg = unsafe { data.as_ref() }
        .and_then(|d| unsafe { d.message_as_c_str() })
        .map_or_else(|| "?".into(), CStr::to_string_lossy);
    eprintln!("[validation {sev:?}] {msg}");
    REPORTED.fetch_add(1, Ordering::Relaxed);
    vk::FALSE
}

/// A host-visible buffer for the test's side of the backend (capture, requests, visibility,
/// GI's buffers).
struct HostBuf {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
}

/// One shadow request: segment `o` to `e`, visibility word 0, bit `bit`.
fn ray(o: [f32; 3], e: [f32; 3], bit: u32) -> [u32; 8] {
    [
        o[0].to_bits(),
        o[1].to_bits(),
        o[2].to_bits(),
        0,
        e[0].to_bits(),
        e[1].to_bits(),
        e[2].to_bits(),
        bit,
    ]
}

/// The instance, device, queue and tracer, and what the test made on them.
struct Rig {
    _entry: ash::Entry,
    inst: ash::Instance,
    du: ash::ext::debug_utils::Instance,
    messenger: Option<vk::DebugUtilsMessengerEXT>,
    phys: vk::PhysicalDevice,
    dev: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    t: Option<super::Tracer>,
    bufs: Vec<HostBuf>,
}

impl Rig {
    /// The device as the backend makes it, with the GPU tracer started; `None` (after saying
    /// why) where there is no loader, device or ray query.
    fn new() -> Option<Self> {
        // SAFETY: loading the system's Vulkan loader.
        let Ok(entry) = (unsafe { ash::Entry::load() }) else {
            eprintln!("smoke: no Vulkan loader; skipped");
            return None;
        };
        let validating =
            std::env::var("VK_INSTANCE_LAYERS").is_ok_and(|l| l.contains("validation"));
        if validating {
            // SAFETY: a loaded entry.
            let layers = unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
            assert!(
                layers.iter().any(|l| l
                    .layer_name_as_c_str()
                    .is_ok_and(|n| n == c"VK_LAYER_KHRONOS_validation")),
                "validation asked for but the layer isn't installed"
            );
            eprintln!("smoke: validation layer on");
        }
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let exts = [ash::ext::debug_utils::NAME.as_ptr()];
        let ici = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(if validating { &exts } else { &[] });
        // SAFETY: a valid create info.
        let Ok(inst) = (unsafe { entry.create_instance(&ici, None) }) else {
            eprintln!("smoke: no Vulkan 1.2 instance; skipped");
            return None;
        };
        let du = ash::ext::debug_utils::Instance::new(&entry, &inst);
        let messenger = validating.then(|| {
            let ci = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                        | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                )
                .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION)
                .pfn_user_callback(Some(report));
            // SAFETY: a valid create info.
            unsafe { du.create_debug_utils_messenger(&ci, None) }.expect("messenger")
        });
        // SAFETY: a live instance.
        let phys = unsafe { inst.enumerate_physical_devices() }.expect("devices");
        let Some(&phys) = phys.first() else {
            eprintln!("smoke: no physical device; skipped");
            return None;
        };
        // SAFETY: as above.
        let fam = unsafe { inst.get_physical_device_queue_family_properties(phys) }
            .iter()
            .position(|f| {
                f.queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .expect("a graphics and compute queue (as the backend's)") as u32;
        let prio = [1.0];
        let qci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(fam)
            .queue_priorities(&prio)];
        let dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci);
        let gipa = entry.static_fn().get_instance_proc_addr as *mut c_void;
        let instance = inst.handle().as_raw() as *mut c_void;
        let mut raw = vk::Device::null();
        // SAFETY: the loader's own vkGetInstanceProcAddr and vkCreateDevice, a live instance.
        let r = unsafe {
            super::ph_rt_vk_rq_create_device(
                gipa,
                instance,
                phys,
                &raw const dci,
                std::ptr::null(),
                &raw mut raw,
                inst.fp_v1_0().create_device,
            )
        };
        assert_eq!(r, vk::Result::SUCCESS);
        // SAFETY: the device just made.
        let dev = unsafe { ash::Device::load(inst.fp_v1_0(), raw) };
        // SAFETY: live handles of this instance.
        let t = unsafe {
            super::start(
                gipa,
                instance,
                phys.as_raw() as *mut c_void,
                raw.as_raw() as *mut c_void,
            )
        };
        // SAFETY: a live device.
        let pool = unsafe {
            dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(fam)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .expect("pool");
        // SAFETY: as above.
        let queue = unsafe { dev.get_device_queue(fam, 0) };
        let rig = Self {
            _entry: entry,
            inst,
            du,
            messenger,
            phys,
            dev,
            queue,
            pool,
            t,
            bufs: Vec::new(),
        };
        if rig.t.is_none() {
            eprintln!("smoke: the device has no ray query; skipped");
            return None;
        }
        Some(rig)
    }

    /// A mapped, zeroed buffer of `size` bytes for storage and copies, owned by the rig.
    fn host(&mut self, size: u64) -> (vk::Buffer, *mut u8) {
        let (inst, dev) = (&self.inst, &self.dev);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        // SAFETY: valid create infos on a live device; freed in Drop.
        let b = unsafe {
            let buf = dev
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(usage),
                    None,
                )
                .expect("buffer");
            let req = dev.get_buffer_memory_requirements(buf);
            let mp = inst.get_physical_device_memory_properties(self.phys);
            let want =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let ty = (0..mp.memory_type_count)
                .find(|&i| {
                    req.memory_type_bits & (1 << i) != 0
                        && mp.memory_types[i as usize].property_flags.contains(want)
                })
                .expect("host memory");
            let mem = dev
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty),
                    None,
                )
                .expect("memory");
            dev.bind_buffer_memory(buf, mem, 0).expect("bind");
            let ptr: *mut u8 = dev
                .map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .expect("map")
                .cast();
            std::ptr::write_bytes(ptr, 0, size as usize);
            HostBuf { buf, mem, ptr }
        };
        let out = (b.buf, b.ptr);
        self.bufs.push(b);
        out
    }

    fn tracer(&mut self) -> &mut super::Tracer {
        self.t.as_mut().expect("started")
    }

    /// Runs `frames` frames, at most `in_flight` of them on the GPU at once (each its own
    /// command buffer and fence, as the backend's frames), `record` recording each; waits for
    /// all at the end.
    fn frames(
        &mut self,
        frames: u32,
        in_flight: usize,
        mut record: impl FnMut(&mut super::Tracer, vk::CommandBuffer, u32),
    ) {
        let dev = self.dev.clone();
        // SAFETY: our pool.
        let cmds = unsafe {
            dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .command_buffer_count(in_flight as u32),
            )
        }
        .expect("command buffers");
        let fences: Vec<vk::Fence> = (0..in_flight)
            .map(|_| {
                // SAFETY: a live device.
                unsafe {
                    dev.create_fence(
                        &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                        None,
                    )
                }
                .expect("fence")
            })
            .collect();
        for f in 0..frames {
            let k = f as usize % in_flight;
            let (cmd, fence) = (cmds[k], fences[k]);
            // SAFETY: the fence is ours; the command buffer is free once it signals; recording
            // outside a render pass for the device's only queue.
            unsafe {
                dev.wait_for_fences(&[fence], true, u64::MAX)
                    .expect("fence wait");
                dev.reset_fences(&[fence]).expect("fence reset");
                dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                    .expect("begin");
            }
            record(self.tracer(), cmd, f);
            // SAFETY: as above.
            unsafe {
                dev.end_command_buffer(cmd).expect("end");
                dev.queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))],
                    fence,
                )
                .expect("submit");
            }
        }
        // SAFETY: ours.
        unsafe {
            dev.queue_wait_idle(self.queue).expect("wait");
            for f in fences {
                dev.destroy_fence(f, None);
            }
            dev.free_command_buffers(self.pool, &cmds);
        }
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        // SAFETY: ours; the tracer goes first (it waits for the device), then our objects.
        unsafe {
            let _ = self.dev.device_wait_idle();
            drop(self.t.take());
            for b in self.bufs.drain(..) {
                self.dev.unmap_memory(b.mem);
                self.dev.destroy_buffer(b.buf, None);
                self.dev.free_memory(b.mem, None);
            }
            self.dev.destroy_command_pool(self.pool, None);
            self.dev.destroy_device(None);
            if let Some(m) = self.messenger.take() {
                self.du.destroy_debug_utils_messenger(m, None);
            }
            self.inst.destroy_instance(None);
        }
    }
}

/// Writes `words` at the start of the mapped `p`.
fn put(p: *mut u8, words: &[u32]) {
    put_at(p, 0, words);
}

/// Writes `words` at byte `off` of the mapped `p`.
fn put_at(p: *mut u8, off: usize, words: &[u32]) {
    // SAFETY: every mapped buffer here is larger than the writes the tests make into it.
    unsafe {
        std::ptr::copy_nonoverlapping(words.as_ptr(), p.add(off).cast::<u32>(), words.len());
    }
}

/// Reads word `i` of the mapped `p`.
fn word(p: *mut u8, i: usize) -> u32 {
    // SAFETY: as [`put_at`]; the GPU is idle when the tests read.
    unsafe { p.cast::<u32>().add(i).read() }
}

/// A triangle across the plane z = 0 around the origin, as positions.
fn triangle() -> Vec<u32> {
    [-10.0f32, -10.0, 0.0, 10.0, -10.0, 0.0, 0.0, 10.0, 0.0]
        .iter()
        .map(|f| f.to_bits())
        .collect()
}

/// Two requests: ray 0 crosses the triangle (blocked), ray 1 passes beside it (lit).
fn requests() -> Vec<u32> {
    let mut rq = vec![2, 0, 0, 0];
    rq.extend(ray([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], 0));
    rq.extend(ray([50.0, 50.0, -1.0], [50.0, 50.0, 1.0], 1));
    rq
}

/// Ray-space mode: two frames in one submit with no wait between (the second rebuilds over
/// the first's scratch and structures with only the frame-start barrier ordering them).
#[test]
#[ignore = "needs a Vulkan driver with ray query; run with --ignored"]
fn shadow_rays_on_a_ray_query_device() {
    let Some(mut rig) = Rig::new() else { return };
    eprintln!("{}", rig.tracer().desc().line(false));
    let (cap, capp) = rig.host(4096);
    let (req, reqp) = rig.host(4096);
    let (vis, visp) = rig.host(256);
    put(capp, &triangle());
    put(reqp, &requests());
    put(visp, &[0b11]);
    rig.tracer().set_buffers(cap, req, 64, vis, 256);
    // Two frames on the GPU at once: the first zeroes the request count, so the second traces
    // none and the first's bits stay.
    rig.frames(2, 2, |t, cmd, f| {
        t.set_clear(4, 252);
        // SAFETY: recording outside a render pass; the buffers are set.
        assert!(unsafe { t.record(cmd, 3, &[0, 1, 2]) }, "frame {f} traced");
    });
    assert_eq!(word(visp, 0), 0b10, "ray 0 blocked, ray 1 lit");
    assert_eq!(word(reqp, 0), 0, "the request count zeroed");
    assert_eq!(rig.tracer().traces(), 2);
    drop(rig);
    assert_eq!(
        REPORTED.load(Ordering::Relaxed),
        0,
        "validation messages (above)"
    );
}

/// World mode as the game runs it by default: object-space capture with its transform region,
/// the planner keeping the triangle's bottom level across frames, the instance level, GI rays
/// with DDGI probes, and the draw's material. Frames run three in flight, each refiling the
/// same two shadow rays.
#[test]
#[ignore = "needs a Vulkan driver with ray query; run with --ignored"]
#[allow(
    clippy::too_many_lines,
    reason = "one world-mode setup and its frames in order"
)]
fn world_mode_with_ddgi_on_a_ray_query_device() {
    use super::super::gip::{DDGI_BYTES, GiParams};
    use super::world::XFORM_BYTES;

    let Some(mut rig) = Rig::new() else { return };
    rig.tracer().start_world().expect("world mode");
    // The capture: positions, then the frame transform and the model matrices (identity).
    let xoff = 4096u64;
    let (cap, capp) = rig.host(xoff + XFORM_BYTES);
    put(capp, &triangle());
    // The frame transform is three float4 rows; a model matrix is four float3 columns.
    let bits = |m: [f32; 12]| m.map(f32::to_bits);
    let rows = bits([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let cols = bits([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    put_at(capp, xoff as usize, &rows);
    put_at(capp, xoff as usize + 48, &cols);
    let (req, reqp) = rig.host(4096);
    let (vis, visp) = rig.host(256);
    rig.tracer().set_buffers(cap, req, 64, vis, 256);

    // GI on an 8x8 grid, every pixel a ray, DDGI probes after the sun word in the exchange.
    let (w, h) = (8u32, 8u32);
    let px = u64::from(w * h);
    let (gpos, gposp) = rig.host(px * 16);
    let (g0, _) = rig.host(px * 16);
    let (g1, _) = rig.host(px * 16);
    let (radiance, _) = rig.host(px * 8);
    let (depth, _) = rig.host(px * 4);
    let poff = 64u32;
    let (exchange, exp) = rig.host(16 + u64::from(poff) + DDGI_BYTES + 4096);
    // Grid positions on the triangle's plane, facing up the z axis.
    let mut gp = Vec::new();
    for i in 0..px {
        let (x, y) = ((i % 8) as f32 - 4.0, (i / 8) as f32 - 4.0);
        gp.extend([
            x.to_bits(),
            y.to_bits(),
            0.001f32.to_bits(),
            1.0f32.to_bits(),
        ]);
    }
    put(gposp, &gp);
    let params = GiParams {
        size: [w, h],
        rays_x4: 4,
        f: 1.0,
        cx: 4.0,
        cy: 4.0,
        tmax: 100.0,
        sun: [0.0, 0.0, 1.0],
        ao_r: 1.0,
        poff,
        pspace: 2.0,
        ..GiParams::default()
    };
    rig.tracer()
        .set_gi(
            super::GiBufs {
                gpos,
                guide: [g0, g1],
                radiance,
                depth: (depth, px * 4),
                exchange,
            },
            params,
        )
        .expect("GI");
    eprintln!("{}", rig.tracer().desc().line(true));

    let draws = [perihelion_rt::world::PlanDraw {
        key: 1,
        group: 1,
        vertex_first: 0,
        vertex_count: 3,
        index_first: 0,
        triangles: 1,
        slot: 0,
        volatile: false,
        material: 0xff80_c0e0,
    }];
    let rq = requests();
    let mut traced = 0;
    // Enough frames for the planner to keep the level and its measurements to come back
    // (they are read `STAGING` frames later).
    // Three frames in flight, with the rays filed once up front (the host only writes the
    // request and visibility buffers while the GPU is idle, as the light shaders would file
    // them inside each frame): the first frame traces them, the rest trace none.
    put(reqp, &rq);
    put(visp, &[0b11]);
    let mut frame = |rig: &mut Rig, n: u32, first: u32| {
        rig.frames(n, 3, |t, cmd, f| {
            let f = first + f;
            t.set_clear(4, 252);
            t.gi_frame(f, f & 1);
            // SAFETY: recording outside a render pass; the capture holds the transform at xoff.
            if unsafe { t.record_world(cmd, 3, &[0, 1, 2], &draws, xoff) } {
                traced += 1;
            }
        });
    };
    frame(&mut rig, 12, 0);
    assert_eq!(
        word(visp, 0),
        0b10,
        "ray 0 blocked, ray 1 lit (first frame)"
    );
    // Once the level is kept: the rays again, traced against the kept level.
    put(reqp, &rq);
    put(visp, &[0b11]);
    frame(&mut rig, 1, 12);
    let stats = rig.tracer().world_stats().expect("world mode on");
    eprintln!("smoke: world mode traced {traced} of 13 frames; {stats:?}");
    assert!(traced >= 9, "world mode traced only {traced} of 13 frames");
    assert_eq!(word(visp, 0), 0b10, "ray 0 blocked, ray 1 lit (kept level)");
    assert_eq!(word(reqp, 0), 0, "the request count zeroed");
    // The DDGI frame header is written by the frame kernel.
    let header = (0..4).map(|i| word(exp, (16 + poff as usize) / 4 + i));
    eprintln!("smoke: DDGI header words {:?}", header.collect::<Vec<_>>());
    drop(rig);
    assert_eq!(
        REPORTED.load(Ordering::Relaxed),
        0,
        "validation messages (above)"
    );
}
