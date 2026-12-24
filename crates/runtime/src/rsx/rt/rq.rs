//! Native Vulkan step (c): shadow rays traced on the GPU with `VK_KHR_ray_query`.
//!
//! Where the driver has ray query (NVIDIA RTX, AMD RDNA2 and later, Adreno 7xx/8xx and other
//! Vulkan 1.2+ devices with the extensions), the device is created with it
//! ([`ph_rt_vk_rq_create_device`]) and each frame's late trace runs on the GPU instead of the
//! CPU: the frame's captured positions are copied into a buffer the acceleration structure
//! builds read, its index list (the capture's, bounds-checked) goes into a mapped index buffer,
//! a bottom-level structure is built from them (fast build, every frame, as the CPU tracer
//! rebuilds its mesh), a one-instance top-level structure over it, and `ph_rt_shadow.hlsl` (the
//! core's shared shadow pass, compiled for ray query) traces the filed requests and clears the
//! bits of blocked rays, as the Metal kernel and the CPU tracer do. Without ray query the CPU
//! tracer ([`super::native`]) stays.
//!
//! The kernel is SPIR-V built ahead of time (glslang's HLSL front end has no `RayQuery`): Slang
//! compiles it (`rt-spirv`), and [`SHADOW_SPV_SOURCE`] pins the source it was built from.

use std::ffi::{CStr, c_char, c_void};

use ash::vk;
use ash::vk::Handle;

#[cfg(test)]
mod smoke;
mod timing;
mod world;
pub use world::{WORLD_SOURCE, WORLD_SPV, WORLD_SPV_SOURCE};

/// The shadow pass for ray query (`ph_rt_shadow.hlsl` with `PH_RT_RQ`), from
/// `rt-spirv OUT && cp OUT/ph_rt_shadow.main.rq.spv crates/runtime/src/rsx/rt/spv/ph_rt_shadow.rq.spv`.
pub const SHADOW_SPV: &[u8] = include_bytes!("spv/ph_rt_shadow.rq.spv");
/// FNV-1a of the composed source [`SHADOW_SPV`] was built from (a test fails when the source
/// changes without the SPIR-V being rebuilt).
pub const SHADOW_SPV_SOURCE: u64 = 0xe435_6e44_990c_9dc8;

/// The shader's push constants (`PhShadowPush`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowPush {
    pub cap: u32,
    pub mask: u32,
    pub words: u32,
    pub pad: u32,
}

/// Bindings of the shader's set 0: the top-level structure, the requests, the visibility.
pub const BIND_ACCEL: u32 = 0;
pub const BIND_REQ: u32 = 5;
pub const BIND_VIS: u32 = 6;
/// Threads in a workgroup (`numthreads(64, 1, 1)`).
pub const GROUP: u32 = 64;

/// The device extensions ray query needs, when the device has every one of them and Vulkan 1.2
/// or later (which brings buffer device addresses, descriptor indexing and SPIR-V 1.4): the
/// acceleration structures, ray query and deferred host operations (which the structures'
/// extension requires). `None` when any is missing.
#[must_use]
pub fn wanted_extensions(available: &[&CStr], api: u32) -> Option<[&'static CStr; 3]> {
    let need = [
        ash::khr::acceleration_structure::NAME,
        ash::khr::ray_query::NAME,
        ash::khr::deferred_host_operations::NAME,
    ];
    (api >= vk::API_VERSION_1_2 && need.iter().all(|n| available.contains(n))).then_some(need)
}

/// What the device reports for the three features ray query needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Features {
    pub acceleration_structure: bool,
    pub ray_query: bool,
    pub buffer_device_address: bool,
}

impl Features {
    #[must_use]
    pub const fn all(self) -> bool {
        self.acceleration_structure && self.ray_query && self.buffer_device_address
    }

    /// The names of the features the device lacks, for the startup log.
    #[must_use]
    pub fn missing(self) -> Vec<&'static str> {
        [
            (self.acceleration_structure, "accelerationStructure"),
            (self.ray_query, "rayQuery"),
            (self.buffer_device_address, "bufferDeviceAddress"),
        ]
        .into_iter()
        .filter_map(|(on, n)| (!on).then_some(n))
        .collect()
    }
}

/// What keeps the device from ray query, for the startup log: a Vulkan version under 1.2 and
/// each missing extension. Empty when [`wanted_extensions`] would take it.
#[must_use]
pub fn missing_extensions(available: &[&CStr], api: u32) -> Vec<String> {
    let mut out = Vec::new();
    if api < vk::API_VERSION_1_2 {
        out.push(format!(
            "Vulkan {}.{} (1.2 needed)",
            vk::api_version_major(api),
            vk::api_version_minor(api)
        ));
    }
    for n in [
        ash::khr::acceleration_structure::NAME,
        ash::khr::ray_query::NAME,
        ash::khr::deferred_host_operations::NAME,
    ] {
        if !available.contains(&n) {
            out.push(n.to_string_lossy().into_owned());
        }
    }
    out
}

/// The feature structures [`ph_rt_vk_rq_create_device`] chains itself. A create info that
/// already holds one of them (or `VkPhysicalDeviceVulkan12Features`, which may not sit beside
/// the buffer-address one) is created as asked: chaining a second copy is invalid usage
/// (VUID-VkDeviceCreateInfo-pNext-02830 and VUID-VkDeviceCreateInfo-sType-unique).
const OWN_FEATURES: [vk::StructureType; 4] = [
    vk::StructureType::PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
    vk::StructureType::PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
    vk::StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
    vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
];

/// The first of `types` that the `pNext` chain at `p` holds.
///
/// # Safety
/// `p` is null or a valid Vulkan `pNext` chain.
unsafe fn chain_holds(
    mut p: *const c_void,
    types: &[vk::StructureType],
) -> Option<vk::StructureType> {
    while !p.is_null() {
        // SAFETY: every structure in a pNext chain starts with sType and pNext.
        let b = unsafe { &*p.cast::<vk::BaseInStructure<'_>>() };
        if types.contains(&b.s_type) {
            return Some(b.s_type);
        }
        p = b.p_next.cast();
    }
    None
}

/// `PH_RT_NATIVE_CPU=1`: keep the CPU tracer even where ray query exists (a check).
fn cpu_forced() -> bool {
    std::env::var("PH_RT_NATIVE_CPU").is_ok_and(|v| v == "1")
}

/// Whether the device was created with ray query (by [`ph_rt_vk_rq_create_device`]).
static RQ_DEVICE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The ash instance and entry from the backend's `vkGetInstanceProcAddr` and instance.
///
/// # Safety
/// `gipa` is `vkGetInstanceProcAddr` and `instance` a live instance.
unsafe fn load_instance(gipa: *mut c_void, instance: *mut c_void) -> ash::Instance {
    // SAFETY: the caller's contract.
    let gipa: vk::PFN_vkGetInstanceProcAddr = unsafe { std::mem::transmute(gipa) };
    // SAFETY: a valid vkGetInstanceProcAddr.
    let entry = unsafe {
        ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr: gipa,
        })
    };
    // SAFETY: a live instance from the same loader.
    unsafe { ash::Instance::load(entry.static_fn(), vk::Instance::from_raw(instance as u64)) }
}

/// Stands in for the backend's `vkCreateDevice` on the native path: creates the device with
/// ray query (its three extensions and features added to the backend's request) where the
/// physical device has them all, else exactly as asked. `create` is the backend's own
/// `vkCreateDevice`.
///
/// # Safety
/// `gipa`/`instance` as [`load_instance`]; the rest as `vkCreateDevice`'s arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ph_rt_vk_rq_create_device(
    gipa: *mut c_void,
    instance: *mut c_void,
    phys: vk::PhysicalDevice,
    ci: *const vk::DeviceCreateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Device,
    create: vk::PFN_vkCreateDevice,
) -> vk::Result {
    RQ_DEVICE.store(false, std::sync::atomic::Ordering::Release);
    let plain = || {
        // SAFETY: the backend's own call, unchanged.
        unsafe { create(phys, ci, alloc, out) }
    };
    if gipa.is_null() || instance.is_null() || ci.is_null() || cpu_forced() {
        return plain();
    }
    let tried = std::panic::catch_unwind(|| {
        // SAFETY: the caller's contract.
        let inst = unsafe { load_instance(gipa, instance) };
        // SAFETY: a live physical device of `inst`.
        let props = unsafe { inst.get_physical_device_properties(phys) };
        // SAFETY: as above.
        let exts = unsafe { inst.enumerate_device_extension_properties(phys) }.ok()?;
        let names: Vec<&CStr> = exts
            .iter()
            .filter_map(|e| e.extension_name_as_c_str().ok())
            .collect();
        let Some(need) = wanted_extensions(&names, props.api_version) else {
            eprintln!(
                "[rt] backend: Vulkan, CPU tracer (no ray query: {})",
                missing_extensions(&names, props.api_version).join(", ")
            );
            return None;
        };
        let mut asf = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut rqf = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        let mut bda = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut asf)
            .push_next(&mut rqf)
            .push_next(&mut bda);
        // SAFETY: as above; Vulkan 1.2 has the call.
        unsafe { inst.get_physical_device_features2(phys, &mut f2) };
        let have = Features {
            acceleration_structure: asf.acceleration_structure == vk::TRUE,
            ray_query: rqf.ray_query == vk::TRUE,
            buffer_device_address: bda.buffer_device_address == vk::TRUE,
        };
        if !have.all() {
            eprintln!(
                "[rt] backend: Vulkan, CPU tracer (no ray query: feature {} off)",
                have.missing().join(", ")
            );
            return None;
        }
        // SAFETY: `ci` is the backend's valid create info.
        let base = unsafe { &*ci };
        // SAFETY: the create info's own chain.
        if let Some(ty) = unsafe { chain_holds(base.p_next, &OWN_FEATURES) } {
            eprintln!(
                "[rt] backend: Vulkan, CPU tracer (the device's create info already holds {ty:?})"
            );
            return None;
        }
        let mut list: Vec<*const c_char> = if base.enabled_extension_count == 0 {
            Vec::new()
        } else {
            // SAFETY: the create info's own array of that length.
            unsafe {
                std::slice::from_raw_parts(
                    base.pp_enabled_extension_names,
                    base.enabled_extension_count as usize,
                )
            }
            .to_vec()
        };
        for n in need {
            // SAFETY: each listed name is a NUL-terminated string (the create info's contract).
            if !list.iter().any(|&p| unsafe { CStr::from_ptr(p) } == n) {
                list.push(n.as_ptr());
            }
        }
        let mut asf = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
            .acceleration_structure(true);
        let mut rqf = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        let mut bda =
            vk::PhysicalDeviceBufferDeviceAddressFeatures::default().buffer_device_address(true);
        // Ours ahead of the backend's own chain (checked above not to hold them).
        bda.p_next = base.p_next.cast_mut();
        rqf.p_next = (&raw mut bda).cast();
        asf.p_next = (&raw mut rqf).cast();
        let mut c2 = *base;
        c2.p_next = (&raw const asf).cast();
        c2.enabled_extension_count = u32::try_from(list.len()).ok()?;
        c2.pp_enabled_extension_names = list.as_ptr();
        // SAFETY: a valid create info: the backend's, with extensions the device has and
        // features it reports.
        let r = unsafe { create(phys, &raw const c2, alloc, out) };
        Some(r)
    })
    .ok()
    .flatten();
    match tried {
        Some(vk::Result::SUCCESS) => {
            RQ_DEVICE.store(true, std::sync::atomic::Ordering::Release);
            eprintln!("[rt] native: device created with ray query");
            vk::Result::SUCCESS
        }
        _ => plain(),
    }
}

/// A buffer and its memory.
#[derive(Clone, Copy, Debug, Default)]
struct Buf {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    size: u64,
    ptr: Option<std::ptr::NonNull<u8>>,
}

/// The top-level structure's one instance: identity, every mask bit, both faces.
fn identity_instance(blas: vk::DeviceAddress) -> vk::AccelerationStructureInstanceKHR {
    vk::AccelerationStructureInstanceKHR {
        transform: vk::TransformMatrixKHR {
            matrix: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        },
        instance_custom_index_and_mask: vk::Packed24_8::new(0, 0xff),
        instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
            0,
            u8::try_from(vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw())
                .unwrap_or(0),
        ),
        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
            device_handle: blas,
        },
    }
}

/// Room for `need` after growing from `have`: half again over the need, so a slowly growing
/// scene doesn't rebuild its buffers every frame.
#[must_use]
pub const fn grown(have: u64, need: u64) -> u64 {
    if need <= have { have } else { need + need / 2 }
}

/// The capture's indices for the GPU: whole triangles whose corners are all below `verts`
/// (an index out of range would read past the positions; NaN corners the build itself drops,
/// as Vulkan makes such triangles inactive).
pub fn indices_in_range(idx: &[u32], verts: u32, out: &mut Vec<u32>) {
    out.clear();
    out.extend(
        idx[..idx.len() - idx.len() % 3]
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|t| t.iter().all(|&i| i < verts))
            .flatten(),
    );
}

/// The GPU tracer: the device, its structures and the shadow pass.
pub struct Tracer {
    dev: ash::Device,
    asx: ash::khr::acceleration_structure::Device,
    mem: vk::PhysicalDeviceMemoryProperties,
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    /// The backend's buffers: capture (positions), requests, visibility.
    cap: vk::Buffer,
    req: vk::Buffer,
    req_cap: u32,
    vis: vk::Buffer,
    vis_words: u32,
    /// Ours: positions (copied from the capture), indices (mapped), the instance (mapped),
    /// scratch, and the two structures' storage.
    pos: Buf,
    idx: Buf,
    inst: Buf,
    scratch: Buf,
    blas_buf: Buf,
    tlas_buf: Buf,
    blas: vk::AccelerationStructureKHR,
    tlas: vk::AccelerationStructureKHR,
    scratch_align: u64,
    /// The bounds-checked index list (kept for its allocation).
    list: Vec<u32>,
    clear: Option<(u64, u64)>,
    traces: u32,
    /// The device-local index buffer's staging copies, one a frame in flight (and one more).
    staging: [Buf; STAGING],
    slot: usize,
    /// This record has waited for the device (before freeing what an earlier frame used).
    waited: bool,
    /// GI's rays ([`GiVk`]), and whether their sets need the structure and buffers again.
    gi: Option<GiVk>,
    gi_dirty: bool,
    /// World-space structures ([`world`]; off with `PH_RT_NATIVE_WORLD=0`).
    world: Option<Box<world::WorldVk>>,
    /// GPU times of each frame's work, for `PH_RT_LOG` (none without timestamps).
    timer: Option<timing::GpuTimer>,
    /// The device, for the startup line.
    desc: Desc,
}

/// Index staging buffers: the capture's frames in flight and one more.
const STAGING: usize = super::capture::SLOTS + 1;

/// The GI kernel for ray query (`ph_rt_gi_trace.hlsl` with `PH_RT_RQ`), from
/// `rt-spirv OUT && cp OUT/ph_rt_gi_trace.main.rq.spv crates/runtime/src/rsx/rt/spv/ph_rt_gi_trace.rq.spv`.
pub const GI_SPV: &[u8] = include_bytes!("spv/ph_rt_gi_trace.rq.spv");
/// FNV-1a of the composed source [`GI_SPV`] was built from.
pub const GI_SPV_SOURCE: u64 = 0x74e1_64df_1910_ae84;
/// World mode's DDGI kernels (`ph_rt_gi_trace.hlsl`'s `ddgi_frame` and `ddgi_update` with
/// `PH_RT_RQ`, from `rt-spirv`: `OUT/ph_rt_gi_trace.ddgi_*.rq.spv`), on the GI kernel's set
/// and constants, and the FNV-1a of each one's composed source.
pub const DDGI_SPV: [(&str, &[u8], u64); 2] = [
    (
        "ddgi_frame",
        include_bytes!("spv/ph_rt_ddgi_frame.rq.spv"),
        0x6dfc_d3c0_2991_dbe5,
    ),
    (
        "ddgi_update",
        include_bytes!("spv/ph_rt_ddgi_update.rq.spv"),
        0x176a_0ed4_a6dc_3ff1,
    ),
];
/// Probes one DDGI update workgroup a frame covers one in (`PH_DDGI_STRIDE`).
const DDGI_STRIDE: u32 = 8;
/// The GI kernel's bindings past the structure: the passes' positions, guide and radiance,
/// the exchange, the traced mesh's indices and positions, and world mode's hit table and
/// transform region (the positions again outside world mode, never read there), and the
/// arena's indices and vertices (the traced mesh's again until there is an arena).
pub const GI_BIND: [u32; 10] = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14];
/// The GI kernel's workgroup (`numthreads(8, 8, 1)`).
pub const GI_GROUP: u32 = 8;

/// GI's buffers on native Vulkan: rt-vk's passes' positions (binding 9), guides by parity
/// (10, 11), radiance (12) and depth input (6, zeroed after each frame's rays, with its size),
/// and the light shaders' exchange.
#[derive(Clone, Copy, Debug)]
pub struct GiBufs {
    pub gpos: vk::Buffer,
    pub guide: [vk::Buffer; 2],
    pub radiance: vk::Buffer,
    pub depth: (vk::Buffer, u64),
    pub exchange: vk::Buffer,
}

/// The GI kernel's pipeline, one set a parity, its buffers and constants.
struct GiVk {
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
    /// The DDGI frame and update kernels (world mode with probes).
    ddgi: [vk::Pipeline; 2],
    pool: vk::DescriptorPool,
    sets: [vk::DescriptorSet; 2],
    bufs: GiBufs,
    params: super::gip::GiParams,
    /// The parity the prepare pass recorded for the next trace; `None` once traced.
    pending: Option<u32>,
}

/// The grid of GI rays for `rays_x4` (as the Metal kernel's dispatch): every pixel, every
/// other one in x, or one in each 2x2 block.
#[must_use]
pub const fn gi_grid(w: u32, h: u32, rays_x4: u32) -> [u32; 2] {
    match rays_x4 {
        4.. => [w, h],
        2 | 3 => [w.div_ceil(2), h],
        _ => [w.div_ceil(2), h.div_ceil(2)],
    }
}

/// Starts the GPU tracer on the backend's device (created by [`ph_rt_vk_rq_create_device`]).
/// `None` when the device has no ray query or a step fails.
///
/// # Safety
/// `gipa`/`instance` as [`load_instance`]; `phys` and `device` live handles of that instance.
pub unsafe fn start(
    gipa: *mut c_void,
    instance: *mut c_void,
    phys: *mut c_void,
    device: *mut c_void,
) -> Option<Tracer> {
    if !RQ_DEVICE.load(std::sync::atomic::Ordering::Acquire) || gipa.is_null() || device.is_null() {
        return None;
    }
    // SAFETY: the caller's contract.
    let inst = unsafe { load_instance(gipa, instance) };
    let phys = vk::PhysicalDevice::from_raw(phys as u64);
    // SAFETY: as above.
    let dev = unsafe { ash::Device::load(inst.fp_v1_0(), vk::Device::from_raw(device as u64)) };
    let asx = ash::khr::acceleration_structure::Device::new(&inst, &dev);
    // SAFETY: a live physical device.
    let mem = unsafe { inst.get_physical_device_memory_properties(phys) };
    let mut asp = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut asp);
    // SAFETY: as above.
    unsafe { inst.get_physical_device_properties2(phys, &mut p2) };
    let props = p2.properties;
    let limits = props.limits;
    let scratch_align = u64::from(asp.min_acceleration_structure_scratch_offset_alignment).max(1);
    // SAFETY: as above.
    let families = unsafe { inst.get_physical_device_queue_family_properties(phys) };
    let stamp_bits = timestamp_bits(&families, limits.timestamp_compute_and_graphics != 0);
    // SAFETY: the device's own objects, made and kept here.
    let mut t = unsafe { Tracer::new(dev, asx, mem, scratch_align) }
        .inspect_err(|e| eprintln!("[rt] native: ray query unavailable ({e}); CPU tracer"))
        .ok()?;
    t.timer = timing::GpuTimer::new(&t.dev, limits.timestamp_period, stamp_bits);
    t.desc = Desc {
        device: props
            .device_name_as_c_str()
            .map_or_else(|_| "?".into(), |n| n.to_string_lossy().into_owned()),
        vendor: props.vendor_id,
        api: props.api_version,
        scratch_align,
        max_instances: asp.max_instance_count,
        timestamps: t.timer.is_some(),
    };
    Some(t)
}

/// The device the GPU tracer runs on, for its startup log line ([`Desc::line`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Desc {
    pub device: String,
    pub vendor: u32,
    pub api: u32,
    pub scratch_align: u64,
    pub max_instances: u64,
    pub timestamps: bool,
}

impl Desc {
    /// The one startup line naming the backend, the device and what it runs with: the three
    /// extensions and buffer device addresses, the build limits that matter here, GPU timing,
    /// and whether world mode (kept bottom levels, instances, DDGI) is on.
    #[must_use]
    pub fn line(&self, world: bool) -> String {
        let vendor = match self.vendor {
            0x10de => "NVIDIA",
            0x1002 => "AMD",
            0x8086 => "Intel",
            0x5143 => "Qualcomm",
            0x13b5 => "ARM",
            0x106b => "Apple",
            0x10005 => "Mesa",
            _ => "other",
        };
        format!(
            "[rt] backend: Vulkan ray query on {} ({vendor} {:#x}, Vulkan {}.{}.{}): \
             VK_KHR_acceleration_structure, VK_KHR_ray_query, VK_KHR_deferred_host_operations, \
             bufferDeviceAddress; scratch align {}, max instances {}, GPU timing {}, world mode {}",
            self.device,
            self.vendor,
            vk::api_version_major(self.api),
            vk::api_version_minor(self.api),
            vk::api_version_patch(self.api),
            self.scratch_align,
            self.max_instances,
            if self.timestamps { "on" } else { "off" },
            if world { "on" } else { "off" },
        )
    }
}

impl Tracer {
    /// # Safety
    /// `dev` was created with ray query.
    unsafe fn new(
        dev: ash::Device,
        asx: ash::khr::acceleration_structure::Device,
        mem: vk::PhysicalDeviceMemoryProperties,
        scratch_align: u64,
    ) -> Result<Self, String> {
        let words = spv_words(SHADOW_SPV);
        let e = |r: vk::Result| r.to_string();
        let st = vk::ShaderStageFlags::COMPUTE;
        let b = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_ACCEL)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .descriptor_count(1)
                .stage_flags(st),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_REQ)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(st),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_VIS)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(st),
        ];
        // SAFETY: valid create infos on a live device; each object is destroyed in Drop.
        unsafe {
            let dsl = dev
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&b),
                    None,
                )
                .map_err(e)?;
            let pr = [vk::PushConstantRange::default()
                .stage_flags(st)
                .size(size_of::<ShadowPush>() as u32)];
            let layout = dev
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(std::slice::from_ref(&dsl))
                        .push_constant_ranges(&pr),
                    None,
                )
                .map_err(e)?;
            let module = dev
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(e)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(st)
                .module(module)
                .name(c"main");
            let pipe = dev
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(layout)],
                    None,
                )
                .map_err(|(_, r)| e(r))?[0];
            dev.destroy_shader_module(module, None);
            let sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(1),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(2),
            ];
            let pool = dev
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(e)?;
            let set = dev
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(std::slice::from_ref(&dsl)),
                )
                .map_err(e)?[0];
            let mut t = Self {
                dev,
                asx,
                mem,
                dsl,
                layout,
                pipe,
                pool,
                set,
                cap: vk::Buffer::null(),
                req: vk::Buffer::null(),
                req_cap: 0,
                vis: vk::Buffer::null(),
                vis_words: 0,
                pos: Buf::default(),
                idx: Buf::default(),
                inst: Buf::default(),
                scratch: Buf::default(),
                blas_buf: Buf::default(),
                tlas_buf: Buf::default(),
                blas: vk::AccelerationStructureKHR::null(),
                tlas: vk::AccelerationStructureKHR::null(),
                scratch_align,
                list: Vec::new(),
                clear: None,
                traces: 0,
                staging: Default::default(),
                slot: 0,
                waited: false,
                gi: None,
                gi_dirty: false,
                world: None,
                timer: None,
                desc: Desc::default(),
            };
            t.inst = t.buffer(
                size_of::<vk::AccelerationStructureInstanceKHR>() as u64,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
                true,
            )?;
            Ok(t)
        }
    }

    /// The backend's buffers (its own `VkBuffer`s, with transfer use): capture, requests
    /// (`req_cap` rays after the header), visibility (`vis_bytes`).
    pub fn set_buffers(
        &mut self,
        cap: vk::Buffer,
        req: vk::Buffer,
        req_cap: u32,
        vis: vk::Buffer,
        vis_bytes: u64,
    ) {
        self.cap = cap;
        self.req = req;
        self.req_cap = req_cap;
        self.vis = vis;
        self.vis_words = u32::try_from(vis_bytes / 4).unwrap_or(u32::MAX);
        let bi = [
            vk::DescriptorBufferInfo::default()
                .buffer(req)
                .range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(vis)
                .range(vk::WHOLE_SIZE),
        ];
        let w = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(BIND_REQ)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&bi[..1]),
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(BIND_VIS)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&bi[1..]),
        ];
        // SAFETY: the set is ours and not in use (the backend changes buffers after the GPU
        // has finished with the old ones).
        unsafe { self.dev.update_descriptor_sets(&w, &[]) };
    }

    /// Waits for the device once per record, before freeing or rewriting what an earlier
    /// frame's commands may still use (a buffer or structure growing: rare).
    fn idle(&mut self) {
        if !self.waited {
            // SAFETY: a live device; the backend's queue is only used from this thread.
            let _ = unsafe { self.dev.device_wait_idle() };
            self.waited = true;
        }
    }

    /// Takes GI's rays on ([`GiBufs`], the kernel's constants): makes their pipeline and sets.
    ///
    /// # Errors
    /// When a Vulkan object can't be made.
    pub fn set_gi(&mut self, bufs: GiBufs, params: super::gip::GiParams) -> Result<(), String> {
        // GI starting again at a larger target's size, at the frame boundary (the backend's
        // vk_rt_gi_start, no recording open, on the one submitting thread): the old pipeline goes.
        if let Some(old) = self.gi.take() {
            // SAFETY: ours; the device is idle after the wait.
            unsafe {
                let _ = self.dev.device_wait_idle();
                self.dev.destroy_pipeline(old.pipe, None);
                for p in old.ddgi {
                    self.dev.destroy_pipeline(p, None);
                }
                self.dev.destroy_pipeline_layout(old.layout, None);
                self.dev.destroy_descriptor_pool(old.pool, None);
                self.dev.destroy_descriptor_set_layout(old.dsl, None);
            }
        }
        let e = |r: vk::Result| r.to_string();
        let st = vk::ShaderStageFlags::COMPUTE;
        let mut b = vec![
            vk::DescriptorSetLayoutBinding::default()
                .binding(BIND_ACCEL)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .descriptor_count(1)
                .stage_flags(st),
        ];
        b.extend(GI_BIND.iter().map(|&n| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(n)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(st)
        }));
        let words = spv_words(GI_SPV);
        // SAFETY: valid create infos on a live device; destroyed in Drop.
        unsafe {
            let dsl = self
                .dev
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&b),
                    None,
                )
                .map_err(e)?;
            let pr = [vk::PushConstantRange::default()
                .stage_flags(st)
                .size(size_of::<super::gip::GiParams>() as u32)];
            let layout = self
                .dev
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(std::slice::from_ref(&dsl))
                        .push_constant_ranges(&pr),
                    None,
                )
                .map_err(e)?;
            let make = |words: &[u32]| -> Result<vk::Pipeline, String> {
                let module = self
                    .dev
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
                    .map_err(e)?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(st)
                    .module(module)
                    .name(c"main");
                let pipe = self
                    .dev
                    .create_compute_pipelines(
                        vk::PipelineCache::null(),
                        &[vk::ComputePipelineCreateInfo::default()
                            .stage(stage)
                            .layout(layout)],
                        None,
                    )
                    .map_err(|(_, r)| e(r));
                self.dev.destroy_shader_module(module, None);
                Ok(pipe?[0])
            };
            let pipe = make(&words)?;
            // The probes only in world mode (their header comes from its transform).
            let ddgi = if self.world.is_some() && params.poff != 0 {
                [
                    make(&spv_words(DDGI_SPV[0].1))?,
                    make(&spv_words(DDGI_SPV[1].1))?,
                ]
            } else {
                [vk::Pipeline::null(); 2]
            };
            let sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(2),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(2 * GI_BIND.len() as u32),
            ];
            let pool = self
                .dev
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(2)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(e)?;
            let l = [dsl, dsl];
            let s = self
                .dev
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&l),
                )
                .map_err(e)?;
            self.gi = Some(GiVk {
                dsl,
                layout,
                pipe,
                ddgi,
                pool,
                sets: [s[0], s[1]],
                bufs,
                params,
                pending: None,
            });
        }
        self.gi_dirty = true;
        Ok(())
    }

    /// GI's prepare pass for `frame` (parity `parity`) is in the submit before the next record,
    /// which then traces its rays.
    pub const fn gi_frame(&mut self, frame: u32, parity: u32) {
        if let Some(g) = &mut self.gi {
            g.params.frame = frame;
            g.pending = Some(parity);
        }
    }

    /// Points both GI sets at the structure and every buffer (after the device went idle when
    /// the structure or our buffers grew, or before the first use).
    fn gi_bind(&mut self) {
        let Some(g) = &self.gi else { return };
        if self.tlas.is_null() || self.pos.buf.is_null() || self.idx.buf.is_null() {
            return;
        }
        let tl = [self.tlas];
        for (k, &set) in g.sets.iter().enumerate() {
            let (hits, mats, arena) = self
                .world
                .as_ref()
                .map_or((self.pos.buf, self.pos.buf, None), |w| w.gi_buffers());
            if hits.is_null() {
                return;
            }
            let (aidx, averts) = arena.unwrap_or((self.idx.buf, self.pos.buf));
            let bufs = [
                g.bufs.gpos,
                g.bufs.guide[k],
                g.bufs.radiance,
                g.bufs.exchange,
                self.idx.buf,
                self.pos.buf,
                hits,
                mats,
                aidx,
                averts,
            ];
            let bi: Vec<vk::DescriptorBufferInfo> = bufs
                .iter()
                .map(|&b| {
                    vk::DescriptorBufferInfo::default()
                        .buffer(b)
                        .range(vk::WHOLE_SIZE)
                })
                .collect();
            let mut aw = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                .acceleration_structures(&tl);
            let mut a = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(BIND_ACCEL)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .push_next(&mut aw);
            a.descriptor_count = 1;
            let mut w = vec![a];
            w.extend(GI_BIND.iter().zip(&bi).map(|(&n, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(n)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            }));
            // SAFETY: our sets, not in use (see above).
            unsafe { self.dev.update_descriptor_sets(&w, &[]) };
        }
        self.gi_dirty = false;
    }

    /// GI's rays for the pending frame over this frame's structure, then the passes' depth
    /// input zeroed for the light shaders' next stores (as the Metal kernel's frame).
    unsafe fn dispatch_gi(&mut self, cmd: vk::CommandBuffer, parity: u32) {
        if self.gi_dirty {
            self.gi_bind();
        }
        let Some(g) = &self.gi else { return };
        if self.gi_dirty {
            return;
        }
        let mut p = g.params;
        // The kernel's world-mode word (its hit table and transforms).
        p.pad = f32::from_bits(u32::from(self.world.is_some()));
        p.xoff = 0;
        let [w, h] = p.size;
        let grid = gi_grid(w, h, p.rays_x4);
        // SAFETY: GiParams is plain repr(C) words.
        let push = unsafe {
            std::slice::from_raw_parts(
                (&raw const p).cast::<u8>(),
                size_of::<super::gip::GiParams>(),
            )
        };
        let d = &self.dev;
        // SAFETY: recording into the caller's command buffer with our pipeline and sets.
        unsafe {
            // The prepare pass's positions and guide, and the structure, before the rays.
            barrier(
                d,
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            );
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                g.layout,
                0,
                &[g.sets[(parity & 1) as usize]],
                &[],
            );
            d.cmd_push_constants(cmd, g.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            // World mode's probes: the frame's header, then one probe in DDGI_STRIDE updated,
            // ahead of the screen rays (as the Metal frame).
            if !g.ddgi[0].is_null() {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, g.ddgi[0]);
                d.cmd_dispatch(cmd, 1, 1, 1);
                barrier(
                    d,
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                );
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, g.ddgi[1]);
                d.cmd_dispatch(
                    cmd,
                    (super::gip::DDGI_PROBES as u32).div_ceil(DDGI_STRIDE),
                    1,
                    1,
                );
                barrier(
                    d,
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                );
            }
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, g.pipe);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                g.layout,
                0,
                &[g.sets[(parity & 1) as usize]],
                &[],
            );
            d.cmd_push_constants(cmd, g.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            d.cmd_dispatch(
                cmd,
                grid[0].div_ceil(GI_GROUP),
                grid[1].div_ceil(GI_GROUP),
                1,
            );
            barrier(
                d,
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            );
            let (depth, n) = g.bufs.depth;
            d.cmd_fill_buffer(cmd, depth, 0, n & !3, 0);
            barrier(
                d,
                cmd,
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            );
        }
    }

    /// As [`super::native::State::set_clear`].
    pub const fn set_clear(&mut self, off: u64, len: u64) {
        self.clear = Some((off, len));
    }

    /// The device it runs on, for the startup line.
    #[must_use]
    pub const fn desc(&self) -> &Desc {
        &self.desc
    }

    #[must_use]
    pub const fn traces(&self) -> u32 {
        self.traces
    }

    fn mem_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem.memory_type_count).find(|&i| {
            bits & (1 << i) != 0
                && self.mem.memory_types[i as usize]
                    .property_flags
                    .contains(want)
        })
    }

    /// A buffer of `size` bytes with device addresses, mapped (host-visible and coherent) when
    /// `host`, else device-local where the device has it.
    fn buffer(&self, size: u64, usage: vk::BufferUsageFlags, host: bool) -> Result<Buf, String> {
        let e = |r: vk::Result| r.to_string();
        let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        // SAFETY: valid create infos on our device; freed by `free`.
        unsafe {
            let buf = self
                .dev
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size.max(16))
                        .usage(usage),
                    None,
                )
                .map_err(e)?;
            let req = self.dev.get_buffer_memory_requirements(buf);
            let want = if host {
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
            } else {
                vk::MemoryPropertyFlags::DEVICE_LOCAL
            };
            let ty = self
                .mem_type(req.memory_type_bits, want)
                .or_else(|| self.mem_type(req.memory_type_bits, vk::MemoryPropertyFlags::empty()))
                .ok_or("no memory type")?;
            let mut fl = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mem = self
                .dev
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty)
                        .push_next(&mut fl),
                    None,
                )
                .map_err(e)?;
            self.dev.bind_buffer_memory(buf, mem, 0).map_err(e)?;
            let ptr = if host {
                std::ptr::NonNull::new(
                    self.dev
                        .map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                        .map_err(e)?
                        .cast::<u8>(),
                )
            } else {
                None
            };
            Ok(Buf {
                buf,
                mem,
                size: size.max(16),
                ptr,
            })
        }
    }

    fn free(&self, b: &mut Buf) {
        // SAFETY: ours, and the GPU has finished with it (callers grow only after the
        // backend's wait, or in Drop).
        unsafe {
            if b.ptr.is_some() {
                self.dev.unmap_memory(b.mem);
            }
            self.dev.destroy_buffer(b.buf, None);
            self.dev.free_memory(b.mem, None);
        }
        *b = Buf::default();
    }

    fn addr(&self, b: vk::Buffer) -> vk::DeviceAddress {
        // SAFETY: a live buffer with device-address use.
        unsafe {
            self.dev
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b))
        }
    }

    /// Records the frame's trace into `cmd` (outside a render pass, after the frame's draws):
    /// the capture's `verts` positions and `idx` triangles into a fresh bottom-level structure,
    /// the top level over it, the shadow pass over the filed requests, then the request count
    /// and the cleared range zeroed. Returns false (nothing recorded but the count and clear)
    /// when the frame has no triangles or a buffer can't grow.
    ///
    /// # Safety
    /// `cmd` is recording on the device's queue; the backend's buffers are set.
    pub unsafe fn record(&mut self, cmd: vk::CommandBuffer, verts: u32, idx: &[u32]) -> bool {
        let mut list = std::mem::take(&mut self.list);
        indices_in_range(idx, verts, &mut list);
        let tris = u32::try_from(list.len() / 3).unwrap_or(0);
        self.waited = false;
        // SAFETY: the caller's contract.
        unsafe { self.time_begin(cmd) };
        let traced = tris > 0
            && !self.cap.is_null()
            // SAFETY: the caller's contract.
            && unsafe { self.build(cmd, verts, &list, tris) };
        self.list = list;
        // SAFETY: the caller's contract.
        unsafe { self.finish_record(cmd, traced) }
    }

    /// Records the frame's trace in world mode ([`Self::start_world`]): the capture's `verts`
    /// object-space positions, the draws' local indices `idx` (an index past its draw's
    /// vertices drops its triangle) and the transform region at `xoff` bytes into the
    /// capture, then the world structures ([`world`]) and the passes as [`Self::record`].
    ///
    /// # Safety
    /// As [`Self::record`]; `draws` are this frame's, inside `verts` and `idx`, and the capture
    /// buffer holds the transform region at `xoff`.
    pub unsafe fn record_world(
        &mut self,
        cmd: vk::CommandBuffer,
        verts: u32,
        idx: &[u32],
        draws: &[perihelion_rt::world::PlanDraw],
        xoff: u64,
    ) -> bool {
        self.waited = false;
        // SAFETY: the caller's contract.
        unsafe { self.time_begin(cmd) };
        let mut list = std::mem::take(&mut self.list);
        list.clear();
        list.extend_from_slice(idx);
        for d in draws {
            let (a, n) = (d.index_first as usize, d.triangles as usize * 3);
            if let Some(r) = list.get_mut(a..a + n) {
                for t in r.as_chunks_mut::<3>().0 {
                    if t.iter().any(|&i| i >= d.vertex_count) {
                        *t = [0; 3];
                    }
                }
            }
        }
        let mut traced = false;
        if let Some(mut w) = self.world.take() {
            let mats = w.mats_buffer();
            traced = !draws.is_empty()
                && !self.cap.is_null()
                // SAFETY: the caller's contract.
                && unsafe { self.upload(cmd, verts, &list, Some((mats, xoff, world::XFORM_BYTES))) }
                // SAFETY: as above, after the upload.
                && unsafe { w.record(self, cmd, draws) };
            self.world = Some(w);
        }
        self.list = list;
        // SAFETY: the caller's contract.
        unsafe { self.finish_record(cmd, traced) }
    }

    /// Starts world mode: the world kernels' pipelines and buffers.
    ///
    /// # Errors
    /// When a Vulkan object can't be made.
    pub fn start_world(&mut self) -> Result<(), String> {
        let w = world::WorldVk::new(self)?;
        self.world = Some(Box::new(w));
        Ok(())
    }

    /// World mode: whether capture key `key`'s mesh is kept in the arena (its draws may skip
    /// their capture).
    #[must_use]
    pub fn arena_of(&self, key: u64) -> bool {
        self.world.as_ref().is_some_and(|w| w.arena_of(key))
    }

    /// World mode: this frame's draws of arena meshes that skipped their capture (key,
    /// material), for the next record.
    pub fn add_uncaptured(&mut self, draws: &[(u64, u32)]) {
        if let Some(w) = &mut self.world {
            for &(k, m) in draws {
                w.add_uncaptured(k, m);
            }
        }
    }

    /// Milliseconds of GPU time spent building, tracing shadow rays and tracing GI rays, read
    /// back since the last call (zeros without timestamps).
    pub fn take_gpu_ms(&mut self) -> [f32; 3] {
        self.timer.as_mut().map_or([0.0; 3], timing::GpuTimer::take)
    }

    /// This frame's first timestamp (and the read-back of the frame that last used its slot).
    unsafe fn time_begin(&mut self, cmd: vk::CommandBuffer) {
        if let Some(t) = &mut self.timer {
            // SAFETY: the caller's contract: `cmd` records outside a render pass.
            unsafe { t.begin(&self.dev, cmd) };
        }
    }

    /// This frame's timestamp `k` (1 to 3), after the work recorded so far.
    unsafe fn time_mark(&mut self, cmd: vk::CommandBuffer, k: u32) {
        if let Some(t) = &mut self.timer {
            // SAFETY: as [`Self::time_begin`], after it.
            unsafe { t.mark(&self.dev, cmd, k) };
        }
    }

    /// Whether world mode is on, and its last frame's counts.
    #[must_use]
    pub fn world_stats(&self) -> Option<perihelion_rt::world::WorldStats> {
        self.world.as_ref().map(|w| w.stats())
    }

    /// The passes after the structures (when `traced`), then the request count and clear.
    unsafe fn finish_record(&mut self, cmd: vk::CommandBuffer, traced: bool) -> bool {
        let gi = self.gi.as_mut().and_then(|g| g.pending.take());
        // SAFETY: as above.
        unsafe {
            self.time_mark(cmd, 1);
            if traced {
                self.dispatch(cmd);
            }
            self.time_mark(cmd, 2);
            if traced && let Some(parity) = gi {
                self.dispatch_gi(cmd, parity);
            }
            self.time_mark(cmd, 3);
            self.zero(cmd);
        }
        if traced {
            self.traces += 1;
        }
        traced
    }

    /// Grows the positions and indices for `verts` and `list`, stages the indices, and records
    /// the copies (the capture's positions, the indices, and `extra`: a range of the capture
    /// into another buffer) with the barriers around them. False when a buffer can't be made.
    unsafe fn upload(
        &mut self,
        cmd: vk::CommandBuffer,
        verts: u32,
        list: &[u32],
        extra: Option<(vk::Buffer, u64, u64)>,
    ) -> bool {
        let pos_bytes = u64::from(verts) * 12;
        let idx_bytes = list.len() as u64 * 4;
        // Positions and indices: build inputs, and storage the GI rays read hit normals from.
        let input = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST;
        if self.pos.size < pos_bytes {
            self.idle();
            let mut old = std::mem::take(&mut self.pos);
            self.free(&mut old);
            match self.buffer(grown(0, pos_bytes), input, false) {
                Ok(b) => self.pos = b,
                Err(_) => return false,
            }
            self.gi_dirty = true;
        }
        if self.idx.size < idx_bytes {
            self.idle();
            let mut old = std::mem::take(&mut self.idx);
            self.free(&mut old);
            match self.buffer(grown(0, idx_bytes), input, false) {
                Ok(b) => self.idx = b,
                Err(_) => return false,
            }
            self.gi_dirty = true;
        }
        // The indices go through this frame's staging buffer (the GPU may still be reading an
        // earlier frame's), copied in on the GPU below.
        let k = self.slot;
        self.slot = (self.slot + 1) % STAGING;
        if self.staging[k].size < idx_bytes {
            self.idle();
            let mut old = std::mem::take(&mut self.staging[k]);
            self.free(&mut old);
            match self.buffer(
                grown(0, idx_bytes),
                vk::BufferUsageFlags::TRANSFER_SRC,
                true,
            ) {
                Ok(b) => self.staging[k] = b,
                Err(_) => return false,
            }
        }
        let Some(sp) = self.staging[k].ptr else {
            return false;
        };
        // SAFETY: the mapped staging buffer holds at least `idx_bytes`; the GPU last read it
        // `STAGING` frames ago, which the backend's frames in flight have finished.
        unsafe {
            std::ptr::copy_nonoverlapping(
                list.as_ptr().cast::<u8>(),
                sp.as_ptr(),
                idx_bytes as usize,
            );
        }
        let staged = self.staging[k].buf;
        let d = &self.dev;
        // SAFETY: recording into the caller's command buffer; the regions are ours or the
        // backend's, sized above.
        unsafe {
            // The frame's draws (the capture's vertex stores) before the copy, and everything
            // earlier frames did before this frame overwrites it ([`FRAME_START`]).
            barrier(
                d,
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_WRITE,
                FRAME_START.0,
                FRAME_START.1,
            );
            d.cmd_copy_buffer(
                cmd,
                self.cap,
                self.pos.buf,
                &[vk::BufferCopy::default().size(pos_bytes)],
            );
            d.cmd_copy_buffer(
                cmd,
                staged,
                self.idx.buf,
                &[vk::BufferCopy::default().size(idx_bytes)],
            );
            if let Some((dst, off, len)) = extra {
                d.cmd_copy_buffer(
                    cmd,
                    self.cap,
                    dst,
                    &[vk::BufferCopy::default().src_offset(off).size(len)],
                );
            }
            barrier(
                d,
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR
                    | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR,
            );
        }
        true
    }

    /// Uploads the frame ([`Self::upload`]) and records both builds. False when a buffer can't
    /// be made.
    unsafe fn build(
        &mut self,
        cmd: vk::CommandBuffer,
        verts: u32,
        list: &[u32],
        tris: u32,
    ) -> bool {
        // SAFETY: the caller's contract.
        if !unsafe { self.upload(cmd, verts, list, None) } {
            return false;
        }
        let tri = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR {
                device_address: self.addr(self.pos.buf),
            })
            .vertex_stride(12)
            .max_vertex(verts.saturating_sub(1))
            .index_type(vk::IndexType::UINT32)
            .index_data(vk::DeviceOrHostAddressConstKHR {
                device_address: self.addr(self.idx.buf),
            });
        let geom = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: tri })
            .flags(vk::GeometryFlagsKHR::OPAQUE)];
        let mut bl = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geom);
        let mut bs = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: a valid build description.
        unsafe {
            self.asx.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &bl,
                &[tris],
                &mut bs,
            );
        }
        let ig = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: vk::AccelerationStructureGeometryInstancesDataKHR::default().data(
                    vk::DeviceOrHostAddressConstKHR {
                        device_address: self.addr(self.inst.buf),
                    },
                ),
            })];
        let mut tl = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&ig);
        let mut ts = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: as above.
        unsafe {
            self.asx.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &tl,
                &[1],
                &mut ts,
            );
        }
        let a = self.scratch_align;
        let tl_scratch_off = bs.build_scratch_size.div_ceil(a) * a;
        let scratch = tl_scratch_off + ts.build_scratch_size + a;
        if self.scratch.size < scratch {
            self.idle();
            let mut old = std::mem::take(&mut self.scratch);
            self.free(&mut old);
            match self.buffer(
                grown(0, scratch),
                vk::BufferUsageFlags::STORAGE_BUFFER,
                false,
            ) {
                Ok(b) => self.scratch = b,
                Err(_) => return false,
            }
        }
        // SAFETY: the structures are ours.
        if unsafe {
            !self.ensure_structures(
                bs.acceleration_structure_size,
                ts.acceleration_structure_size,
            )
        } {
            return false;
        }
        let sa = self.addr(self.scratch.buf).div_ceil(a) * a;
        bl = bl
            .dst_acceleration_structure(self.blas)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: sa });
        tl = tl
            .dst_acceleration_structure(self.tlas)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: sa + tl_scratch_off,
            });
        let br = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(tris)];
        let tr = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(1)];
        let d = &self.dev;
        // SAFETY: recording into the caller's command buffer; the regions and structures are
        // ours or the backend's, sized above.
        unsafe {
            self.asx
                .cmd_build_acceleration_structures(cmd, &[bl], &[&br]);
            barrier(
                d,
                cmd,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR,
            );
            self.asx
                .cmd_build_acceleration_structures(cmd, &[tl], &[&tr]);
            barrier(
                d,
                cmd,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR,
            );
        }
        true
    }

    /// The shared scratch with room for `bytes` (made again, after the device is idle, when
    /// smaller: call before recording anything that uses it this frame).
    fn ensure_scratch(&mut self, bytes: u64) -> bool {
        if self.scratch.size < bytes {
            self.idle();
            let mut old = std::mem::take(&mut self.scratch);
            self.free(&mut old);
            match self.buffer(grown(0, bytes), vk::BufferUsageFlags::STORAGE_BUFFER, false) {
                Ok(b) => self.scratch = b,
                Err(_) => return false,
            }
        }
        true
    }

    /// Records world mode's top level over `count` instances in `inst` (built after the
    /// kernels that write their transforms), its build scratch in `scratch`.
    unsafe fn build_top(
        &mut self,
        cmd: vk::CommandBuffer,
        inst: vk::Buffer,
        count: u32,
        scratch: &mut Buf,
    ) -> bool {
        let ig = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: vk::AccelerationStructureGeometryInstancesDataKHR::default().data(
                    vk::DeviceOrHostAddressConstKHR {
                        device_address: self.addr(inst),
                    },
                ),
            })];
        let mut tl = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&ig);
        let mut ts = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: a valid build description.
        unsafe {
            self.asx.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &tl,
                &[count],
                &mut ts,
            );
        }
        let a = self.scratch_align;
        if scratch.size < ts.build_scratch_size + a {
            self.idle();
            let mut old = std::mem::take(scratch);
            if old.buf != vk::Buffer::null() {
                self.free(&mut old);
            }
            match self.buffer(
                grown(0, ts.build_scratch_size + a),
                vk::BufferUsageFlags::STORAGE_BUFFER,
                false,
            ) {
                Ok(b) => *scratch = b,
                Err(_) => return false,
            }
        }
        // SAFETY: the structures are ours.
        if unsafe { !self.ensure_structures(0, ts.acceleration_structure_size) } {
            return false;
        }
        tl = tl
            .dst_acceleration_structure(self.tlas)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: self.addr(scratch.buf).div_ceil(a) * a,
            });
        let tr = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)];
        let d = &self.dev;
        // SAFETY: recording into the caller's command buffer; the instances' transforms are
        // written by the kernels before it.
        unsafe {
            barrier(
                d,
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR,
            );
            self.asx
                .cmd_build_acceleration_structures(cmd, &[tl], &[&tr]);
            barrier(
                d,
                cmd,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR,
            );
        }
        true
    }

    /// (Re)makes the two structures when they need more room than they have, and points the
    /// instance and the set at the new bottom and top levels.
    unsafe fn ensure_structures(&mut self, blas_bytes: u64, tlas_bytes: u64) -> bool {
        let usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR;
        let mut changed = false;
        // World mode ([`world`]) has bottom levels of its own: `blas_bytes` 0 makes none here.
        if blas_bytes > 0 && (self.blas_buf.size < blas_bytes || self.blas.is_null()) {
            self.idle();
            // SAFETY: ours; the GPU is done with it (see `free`).
            unsafe { self.asx.destroy_acceleration_structure(self.blas, None) };
            let mut old = std::mem::take(&mut self.blas_buf);
            self.free(&mut old);
            let Ok(b) = self.buffer(grown(0, blas_bytes), usage, false) else {
                return false;
            };
            self.blas_buf = b;
            // SAFETY: a valid create info over our buffer.
            let Ok(s) = (unsafe {
                self.asx.create_acceleration_structure(
                    &vk::AccelerationStructureCreateInfoKHR::default()
                        .buffer(b.buf)
                        .size(b.size)
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                    None,
                )
            }) else {
                return false;
            };
            self.blas = s;
            changed = true;
        }
        if self.tlas_buf.size < tlas_bytes || self.tlas.is_null() {
            self.idle();
            // SAFETY: as above.
            unsafe { self.asx.destroy_acceleration_structure(self.tlas, None) };
            let mut old = std::mem::take(&mut self.tlas_buf);
            self.free(&mut old);
            let Ok(b) = self.buffer(grown(0, tlas_bytes), usage, false) else {
                return false;
            };
            self.tlas_buf = b;
            // SAFETY: as above.
            let Ok(s) = (unsafe {
                self.asx.create_acceleration_structure(
                    &vk::AccelerationStructureCreateInfoKHR::default()
                        .buffer(b.buf)
                        .size(b.size)
                        .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL),
                    None,
                )
            }) else {
                return false;
            };
            self.tlas = s;
            changed = true;
        }
        if changed && !self.blas.is_null() {
            // SAFETY: a live structure.
            let ba = unsafe {
                self.asx.get_acceleration_structure_device_address(
                    &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                        .acceleration_structure(self.blas),
                )
            };
            let i = identity_instance(ba);
            let Some(p) = self.inst.ptr else { return false };
            // SAFETY: the mapped instance buffer holds one instance; the GPU is done with it.
            unsafe {
                p.as_ptr()
                    .cast::<vk::AccelerationStructureInstanceKHR>()
                    .write_unaligned(i)
            };
        }
        if changed {
            self.gi_dirty = true;
            let tl = [self.tlas];
            let mut aw = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                .acceleration_structures(&tl);
            let mut w = vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(BIND_ACCEL)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .push_next(&mut aw);
            w.descriptor_count = 1;
            // SAFETY: our set, not in use.
            unsafe { self.dev.update_descriptor_sets(&[w], &[]) };
        }
        true
    }

    /// The shadow pass over the filed requests.
    unsafe fn dispatch(&self, cmd: vk::CommandBuffer) {
        let push = ShadowPush {
            cap: self.req_cap,
            mask: 0xff,
            words: self.vis_words,
            pad: 0,
        };
        let bytes: [u8; 16] = {
            let mut b = [0u8; 16];
            for (k, v) in [push.cap, push.mask, push.words, push.pad]
                .iter()
                .enumerate()
            {
                b[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            b
        };
        let d = &self.dev;
        // SAFETY: recording into the caller's command buffer with our pipeline and set.
        unsafe {
            // The light shaders' request and visibility stores before the pass reads them.
            barrier(
                d,
                cmd,
                vk::PipelineStageFlags::ALL_GRAPHICS,
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            d.cmd_dispatch(cmd, self.req_cap.div_ceil(GROUP).max(1), 1, 1);
        }
    }

    /// The request count and the cleared range of the visibility buffer zeroed, after the
    /// pass, before the next frame's light shaders.
    unsafe fn zero(&mut self, cmd: vk::CommandBuffer) {
        if self.req.is_null() || self.vis.is_null() {
            return;
        }
        let d = &self.dev;
        // SAFETY: recording into the caller's command buffer; the regions lie in the
        // backend's buffers (the clear is cut to the visibility buffer).
        unsafe {
            barrier(
                d,
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::ALL_GRAPHICS,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            );
            d.cmd_fill_buffer(cmd, self.req, 0, 4, 0);
            let words = u64::from(self.vis_words) * 4;
            if let Some((off, len)) = self.clear.take() {
                let (a, b) = (off.min(words) & !3, (off + len).min(words) & !3);
                if b > a {
                    d.cmd_fill_buffer(cmd, self.vis, a, b - a, 0);
                }
            }
            barrier(
                d,
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::ALL_GRAPHICS | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            );
        }
    }
}

/// The valid bits of the backend's queue's timestamps: those of the first graphics family (the
/// backend's), or 0 (no timing) when the device doesn't time every graphics and compute queue.
fn timestamp_bits(families: &[vk::QueueFamilyProperties], all_queues: bool) -> u32 {
    if !all_queues {
        return 0;
    }
    families
        .iter()
        .find(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .map_or(0, |f| f.timestamp_valid_bits)
}

/// The second scope of the barrier that opens each frame's trace: every stage and write the
/// frame's own work uses on buffers an earlier frame used (the positions and indices copied in,
/// the build scratch, the structures rebuilt, the kernels' outputs). Without the build stage and
/// its writes here, a rebuild over the last frame's scratch and structures is a write-after-write
/// hazard that MoltenVK forgives but the desktop drivers' synchronization validation reports.
const FRAME_START: (vk::PipelineStageFlags, vk::AccessFlags) = (
    vk::PipelineStageFlags::from_raw(
        vk::PipelineStageFlags::TRANSFER.as_raw()
            | vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw()
            | vk::PipelineStageFlags::COMPUTE_SHADER.as_raw(),
    ),
    vk::AccessFlags::from_raw(
        vk::AccessFlags::TRANSFER_READ.as_raw()
            | vk::AccessFlags::TRANSFER_WRITE.as_raw()
            | vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR.as_raw()
            | vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw()
            | vk::AccessFlags::SHADER_READ.as_raw()
            | vk::AccessFlags::SHADER_WRITE.as_raw(),
    ),
);

/// One global memory barrier.
unsafe fn barrier(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    src: vk::PipelineStageFlags,
    sa: vk::AccessFlags,
    dst: vk::PipelineStageFlags,
    da: vk::AccessFlags,
) {
    // SAFETY: the caller records into `cmd`.
    unsafe {
        d.cmd_pipeline_barrier(
            cmd,
            src,
            dst,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(sa)
                .dst_access_mask(da)],
            &[],
            &[],
        );
    }
}

impl Drop for Tracer {
    fn drop(&mut self) {
        // SAFETY: ours; the backend has the device idle before dropping ray tracing.
        unsafe {
            let _ = self.dev.device_wait_idle();
            if let Some(mut w) = self.world.take() {
                w.destroy(self);
            }
            if let Some(mut t) = self.timer.take() {
                t.destroy(&self.dev);
            }
            self.asx.destroy_acceleration_structure(self.blas, None);
            self.asx.destroy_acceleration_structure(self.tlas, None);
            for mut b in [
                std::mem::take(&mut self.pos),
                std::mem::take(&mut self.idx),
                std::mem::take(&mut self.inst),
                std::mem::take(&mut self.scratch),
                std::mem::take(&mut self.blas_buf),
                std::mem::take(&mut self.tlas_buf),
            ]
            .into_iter()
            .chain(std::mem::take(&mut self.staging))
            {
                if b.buf != vk::Buffer::null() {
                    self.free(&mut b);
                }
            }
            if let Some(g) = self.gi.take() {
                self.dev.destroy_pipeline(g.pipe, None);
                for p in g.ddgi {
                    self.dev.destroy_pipeline(p, None);
                }
                self.dev.destroy_pipeline_layout(g.layout, None);
                self.dev.destroy_descriptor_pool(g.pool, None);
                self.dev.destroy_descriptor_set_layout(g.dsl, None);
            }
            self.dev.destroy_pipeline(self.pipe, None);
            self.dev.destroy_pipeline_layout(self.layout, None);
            self.dev.destroy_descriptor_pool(self.pool, None);
            self.dev.destroy_descriptor_set_layout(self.dsl, None);
        }
    }
}

// SAFETY: the tracer's handles are plain Vulkan handles used only under the backend's lock,
// and its mapped pointers point into memory it owns.
unsafe impl Send for Tracer {}

/// SPIR-V bytes as the words a shader module takes.
#[must_use]
pub fn spv_words(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
}

/// FNV-1a over `s`, for [`SHADOW_SPV_SOURCE`] and [`GI_SPV_SOURCE`].
#[must_use]
pub const fn fnv1a(s: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < s.len() {
        h ^= s[i] as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
        i += 1;
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The startup log names what keeps ray query off: the version and each missing extension
    /// or feature, and nothing when the device has them all.
    #[test]
    fn the_log_names_what_ray_query_lacks() {
        let all = [
            ash::khr::acceleration_structure::NAME,
            ash::khr::ray_query::NAME,
            ash::khr::deferred_host_operations::NAME,
        ];
        assert!(missing_extensions(&all, vk::API_VERSION_1_3).is_empty());
        assert_eq!(
            missing_extensions(&all[..1], vk::API_VERSION_1_1),
            [
                "Vulkan 1.1 (1.2 needed)",
                "VK_KHR_ray_query",
                "VK_KHR_deferred_host_operations"
            ]
        );
        let f = Features {
            acceleration_structure: true,
            ray_query: false,
            buffer_device_address: false,
        };
        assert_eq!(f.missing(), ["rayQuery", "bufferDeviceAddress"]);
        assert!(
            Features {
                acceleration_structure: true,
                ray_query: true,
                buffer_device_address: true
            }
            .missing()
            .is_empty()
        );
    }

    /// A create info that already chains one of the feature structures the device create adds
    /// (or Vulkan 1.2's, which may not sit beside the buffer-address one) is found anywhere in
    /// its chain; any other chain passes.
    #[test]
    fn existing_feature_structures_are_found_in_the_chain() {
        let mut fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        // SAFETY: an empty chain.
        assert_eq!(
            unsafe { chain_holds(std::ptr::null(), &OWN_FEATURES) },
            None
        );
        // SAFETY: a one-structure chain.
        assert_eq!(
            unsafe { chain_holds((&raw const fault).cast(), &OWN_FEATURES) },
            None
        );
        fault.p_next = (&raw mut v12).cast();
        // SAFETY: a two-structure chain.
        assert_eq!(
            unsafe { chain_holds((&raw const fault).cast(), &OWN_FEATURES) },
            Some(vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
        );
        let mut rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        fault.p_next = (&raw mut rq).cast();
        // SAFETY: as above.
        assert_eq!(
            unsafe { chain_holds((&raw const fault).cast(), &OWN_FEATURES) },
            Some(vk::StructureType::PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR)
        );
    }

    /// The barrier opening each frame orders every write the frame's work makes over what
    /// earlier frames used: the copies, the builds (scratch and structures) and the kernels.
    #[test]
    fn the_frame_start_barrier_covers_every_write_a_frame_makes() {
        let (stages, access) = FRAME_START;
        for s in [
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::PipelineStageFlags::COMPUTE_SHADER,
        ] {
            assert!(stages.contains(s), "{s:?}");
        }
        for a in [
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::TRANSFER_READ,
        ] {
            assert!(access.contains(a), "{a:?}");
        }
    }

    /// The startup line names the backend, the device and its vendor, the version, the
    /// extensions and the world mode.
    #[test]
    fn the_startup_line_names_backend_and_features() {
        let d = Desc {
            device: "GeForce RTX 3080".into(),
            vendor: 0x10de,
            api: vk::make_api_version(0, 1, 3, 280),
            scratch_align: 128,
            max_instances: 1 << 24,
            timestamps: true,
        };
        let l = d.line(true);
        for want in [
            "Vulkan ray query on GeForce RTX 3080",
            "NVIDIA 0x10de",
            "Vulkan 1.3.280",
            "VK_KHR_ray_query",
            "bufferDeviceAddress",
            "scratch align 128",
            "GPU timing on",
            "world mode on",
        ] {
            assert!(l.contains(want), "{want} in {l}");
        }
        assert!(d.line(false).ends_with("world mode off"));
    }

    /// Ray query needs Vulkan 1.2 and all three extensions; any one missing keeps the CPU
    /// tracer.
    #[test]
    fn ray_query_needs_all_three_extensions_and_vulkan_1_2() {
        let all = [
            ash::khr::acceleration_structure::NAME,
            ash::khr::ray_query::NAME,
            ash::khr::deferred_host_operations::NAME,
            ash::khr::swapchain::NAME,
        ];
        assert!(wanted_extensions(&all, vk::API_VERSION_1_3).is_some());
        assert!(wanted_extensions(&all, vk::API_VERSION_1_2).is_some());
        assert!(wanted_extensions(&all, vk::API_VERSION_1_1).is_none());
        for skip in 0..3 {
            let some: Vec<&CStr> = all
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != skip)
                .map(|(_, n)| *n)
                .collect();
            assert!(
                wanted_extensions(&some, vk::API_VERSION_1_3).is_none(),
                "{skip}"
            );
        }
        assert!(
            !Features {
                acceleration_structure: true,
                ray_query: true,
                buffer_device_address: false
            }
            .all()
        );
    }

    /// The embedded shader is SPIR-V, declares ray query, and is built from today's source
    /// (rebuild it with rt-spirv when this fails: see [`SHADOW_SPV`]).
    #[test]
    fn the_shadow_pass_spirv_is_current_and_uses_ray_query() {
        let w: Vec<u32> = SHADOW_SPV
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        assert_eq!(w[0], 0x0723_0203, "SPIR-V magic");
        // OpCapability (17, two words) RayQueryKHR (4472).
        assert!(w.windows(2).any(|p| p[0] == (2 << 16) | 17 && p[1] == 4472));
        let src =
            perihelion_rt::effects::compute_source("ph_rt_shadow.hlsl", "main", &["PH_RT_RQ"])
                .expect("the shadow pass is a core shader");
        assert_eq!(
            fnv1a(src.as_bytes()),
            SHADOW_SPV_SOURCE,
            "rebuild ph_rt_shadow.rq.spv"
        );
    }

    /// The push constants are the shader's four words, and the bindings its set's.
    #[test]
    fn push_and_bindings_match_the_shader() {
        assert_eq!(size_of::<ShadowPush>(), 16);
        let src = include_str!("../../../../rt-core/shaders/ph_rt_shadow.hlsl");
        assert!(src.contains(&format!(
            "[[vk::binding({BIND_REQ}, PH_RT_SET)]] ByteAddressBuffer"
        )));
        assert!(src.contains(&format!(
            "[[vk::binding({BIND_VIS}, PH_RT_SET)]] RWByteAddressBuffer"
        )));
        let rq = include_str!("../../../../rt-core/shaders/ph_rt_rq.hlsli");
        assert!(rq.contains(&format!(
            "[[vk::binding({BIND_ACCEL}, PH_RT_SET)]] RaytracingAccelerationStructure"
        )));
        assert!(src.contains(&format!("numthreads({GROUP}, 1, 1)")));
    }

    /// The GI kernel is SPIR-V with ray query and nothing that needs a device feature beyond
    /// it (no 16-bit types), built from today's source.
    #[test]
    fn the_gi_kernel_spirv_is_current_and_needs_only_ray_query() {
        let w = spv_words(GI_SPV);
        assert_eq!(w[0], 0x0723_0203, "SPIR-V magic");
        let caps: Vec<u32> = w
            .windows(2)
            .filter(|p| p[0] == (2 << 16) | 17)
            .map(|p| p[1])
            .collect();
        // Shader (1) and RayQueryKHR (4472) only: Float16 (9) or Int16 (22) would need
        // features the device isn't created with.
        assert!(caps.contains(&4472) && caps.contains(&1), "{caps:?}");
        assert!(caps.iter().all(|c| [1, 4472].contains(c)), "{caps:?}");
        let src =
            perihelion_rt::effects::compute_source("ph_rt_gi_trace.hlsl", "main", &["PH_RT_RQ"])
                .expect("the GI kernel is a core shader");
        assert_eq!(
            fnv1a(src.as_bytes()),
            GI_SPV_SOURCE,
            "rebuild ph_rt_gi_trace.rq.spv"
        );
    }

    /// GI hits take the probes' light in world mode as the Metal kernel's do: the HLSL twin
    /// samples them round the hit (by their visibility) and adds them to the bounce's ambient.
    #[test]
    fn gi_hits_take_the_probes_light_as_on_metal() {
        let src =
            perihelion_rt::effects::compute_source("ph_rt_gi_trace.hlsl", "main", &["PH_RT_RQ"])
                .expect("the GI kernel is a core shader");
        assert!(src.contains("float4 gi_ddgi_light(PhGiP p, int3 c0, float3 wp, float3 wn)"));
        assert!(src.contains("ph_ddgi_visibility(m1, m2, -pd, length(tp) / s)"));
        assert!(src.contains("if (p.poff != 0u && p.pspace > 0.0)"));
        assert!(src.contains("vis, fill + probe)"));
    }

    /// The DDGI kernels are SPIR-V with ray query only, built from today's source, and their
    /// workgroup is the header's probe rays.
    #[test]
    fn the_ddgi_kernels_are_current() {
        for (entry, spv, pin) in DDGI_SPV {
            let w = spv_words(spv);
            assert_eq!(w[0], 0x0723_0203, "{entry}: SPIR-V magic");
            let caps: Vec<u32> = w
                .windows(2)
                .filter(|p| p[0] == (2 << 16) | 17)
                .map(|p| p[1])
                .collect();
            assert!(
                caps.iter().all(|c| [1, 4472].contains(c)),
                "{entry}: {caps:?}"
            );
            let src =
                perihelion_rt::effects::compute_source("ph_rt_gi_trace.hlsl", entry, &["PH_RT_RQ"])
                    .expect("a core shader");
            assert_eq!(fnv1a(src.as_bytes()), pin, "rebuild ph_rt_{entry}.rq.spv");
        }
        let h = perihelion_rt::abi::DDGI_H;
        assert!(
            h.contains("PH_DDGI_RAYS = 32u"),
            "ddgi_update's numthreads(32)"
        );
        assert!(h.contains(&format!("PH_DDGI_STRIDE = {DDGI_STRIDE}u")));
    }

    /// The GI kernel's constants are GiParams' 20 words, its bindings the set's, its group the
    /// dispatch's, and its grid the Metal kernel's.
    #[test]
    fn the_gi_kernel_matches_its_dispatch() {
        assert_eq!(size_of::<crate::rsx::rt::gip::GiParams>(), 20 * 4);
        let src = include_str!("../../../../rt-core/shaders/ph_rt_gi_trace.hlsl");
        for n in GI_BIND {
            assert!(
                src.contains(&format!("[[vk::binding({n}, PH_RT_SET)]]")),
                "{n}"
            );
        }
        assert!(src.contains(&format!("numthreads({GI_GROUP}, {GI_GROUP}, 1)")));
        assert_eq!(gi_grid(9, 7, 1), [5, 4]);
        assert_eq!(gi_grid(9, 7, 2), [5, 7]);
        assert_eq!(gi_grid(9, 7, 4), [9, 7]);
    }

    /// Triangles with a corner past the positions are dropped whole; a trailing partial
    /// triangle too.
    #[test]
    fn indices_past_the_positions_drop_their_triangle() {
        let mut out = Vec::new();
        indices_in_range(&[0, 1, 2, 3, 4, 9, 2, 3, 4, 7], 5, &mut out);
        assert_eq!(out, [0, 1, 2, 2, 3, 4]);
        assert_eq!(grown(100, 50), 100);
        assert_eq!(grown(100, 200), 300);
    }

    /// Timestamps come from the graphics family, and only from a device that times every
    /// graphics and compute queue.
    #[test]
    fn timestamps_follow_the_graphics_family() {
        let fam = |flags, bits| vk::QueueFamilyProperties {
            queue_flags: flags,
            timestamp_valid_bits: bits,
            ..Default::default()
        };
        let fs = [
            fam(vk::QueueFlags::TRANSFER, 32),
            fam(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE, 64),
        ];
        assert_eq!(timestamp_bits(&fs, true), 64);
        assert_eq!(timestamp_bits(&fs, false), 0);
        assert_eq!(timestamp_bits(&fs[..1], true), 0);
    }

    /// The instance is the identity with every mask bit and culling off.
    #[test]
    fn the_one_instance_is_the_identity() {
        let i = identity_instance(0x1234);
        assert_eq!(i.transform.matrix[0], 1.0);
        assert_eq!(i.transform.matrix[5], 1.0);
        assert_eq!(i.transform.matrix[10], 1.0);
        assert_eq!(i.instance_custom_index_and_mask.high_8(), 0xff);
        assert_eq!(
            u32::from(
                i.instance_shader_binding_table_record_offset_and_flags
                    .high_8()
            ),
            vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw()
        );
        // SAFETY: the field written.
        assert_eq!(
            unsafe { i.acceleration_structure_reference.device_handle },
            0x1234
        );
    }
}
