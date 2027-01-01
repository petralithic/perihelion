//! An upscaler that only scales the scene to the picture's size, to try `upscale-link` without a real one.

use ash::vk::{self, Handle};
use std::ffi::{c_char, c_void};
use upscale_link::{Frame, Host, Upscaler, VERSION};

/// As many frames as can be on the way at once.
const SETS: usize = 8;

struct Probe {
    device: ash::Device,
    layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    sampler: vk::Sampler,
    frames: usize,
    resets: usize,
}

impl Probe {
    /// # Safety
    /// The device is live.
    unsafe fn new(device: ash::Device) -> Result<Self, vk::Result> {
        let d = &device;
        let kinds = [
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::STORAGE_IMAGE,
        ];
        let bindings = [0, 1].map(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(kinds[i as usize])
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        });
        let sizes = kinds.map(|ty| vk::DescriptorPoolSize {
            ty,
            descriptor_count: SETS as u32,
        });
        let code = include_bytes!("scale.comp.spv");
        let code = ash::util::read_spv(&mut std::io::Cursor::new(code))
            .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
        // SAFETY: the live device, and what was made on it just before.
        unsafe {
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let layout = d.create_descriptor_set_layout(&info, None)?;
            let layouts = [layout; SETS];
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts[..1]);
            let pipe_layout = d.create_pipeline_layout(&info, None)?;
            let info = vk::ShaderModuleCreateInfo::default().code(&code);
            let module = d.create_shader_module(&info, None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(pipe_layout);
            let made = d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
            d.destroy_shader_module(module, None);
            let pipeline = made.map_err(|(_, e)| e)?[0];
            let info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(SETS as u32)
                .pool_sizes(&sizes);
            let pool = d.create_descriptor_pool(&info, None)?;
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            let sets = d.allocate_descriptor_sets(&info)?;
            let edge = vk::SamplerAddressMode::CLAMP_TO_EDGE;
            let info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .address_mode_u(edge)
                .address_mode_v(edge);
            let sampler = d.create_sampler(&info, None)?;
            Ok(Self {
                device,
                layout,
                pipe_layout,
                pipeline,
                pool,
                sets,
                sampler,
                frames: 0,
                resets: 0,
            })
        }
    }
}

const unsafe extern "C" fn instance(_: *mut *const c_char, _: u32, _: *mut u32) -> u32 {
    0
}

const unsafe extern "C" fn features(_: *const Host, chain: *mut c_void) -> *mut c_void {
    chain
}

const unsafe extern "C" fn extensions(_: *const Host, _: *mut *const c_char, _: u32) -> u32 {
    0
}

unsafe extern "C" fn open(host: *const Host) -> *mut c_void {
    // SAFETY: the game's Vulkan, as `Host` says: a function of this type, and live handles.
    let device = unsafe {
        let h = &*host;
        if h.instance_calls.is_null() || h.device.is_null() {
            return std::ptr::null_mut();
        }
        let of =
            std::mem::transmute::<*const c_void, vk::PFN_vkGetInstanceProcAddr>(h.instance_calls);
        let load = ash::StaticFn {
            get_instance_proc_addr: of,
        };
        let instance = vk::Instance::from_raw(h.instance.expose_provenance() as u64);
        let instance = ash::Instance::load(&load, instance);
        let device = vk::Device::from_raw(h.device.expose_provenance() as u64);
        ash::Device::load(instance.fp_v1_0(), device)
    };
    // SAFETY: the game's live device.
    match unsafe { Probe::new(device) } {
        Ok(new) => Box::into_raw(Box::new(new)).cast(),
        Err(e) => {
            eprintln!("[probe] {e}");
            std::ptr::null_mut()
        }
    }
}

unsafe extern "C" fn run(it: *mut c_void, cmd: *const c_void, frame: *const Frame) -> i32 {
    // SAFETY: what `open` gave, one call at a time, and the game's frame.
    let (p, f) = unsafe { (&mut *it.cast::<Probe>(), &*frame) };
    let set = p.sets[p.frames % SETS];
    let of = |view: u64, sampler| {
        [vk::DescriptorImageInfo {
            sampler,
            image_view: vk::ImageView::from_raw(view),
            image_layout: vk::ImageLayout::GENERAL,
        }]
    };
    let from = of(f.colour.view, p.sampler);
    let to = of(f.output.view, vk::Sampler::null());
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&from),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&to),
    ];
    let cmd = vk::CommandBuffer::from_raw(cmd.expose_provenance() as u64);
    let by = vk::PipelineBindPoint::COMPUTE;
    let d = &p.device;
    // SAFETY: live views in that layout, a set no frame on the way uses, and a command buffer outside a pass.
    unsafe {
        d.update_descriptor_sets(&writes, &[]);
        d.cmd_bind_pipeline(cmd, by, p.pipeline);
        d.cmd_bind_descriptor_sets(cmd, by, p.pipe_layout, 0, &[set], &[]);
        let groups = [f.output.width, f.output.height].map(|n| n.div_ceil(8));
        d.cmd_dispatch(cmd, groups[0], groups[1], 1);
    }
    p.frames += 1;
    p.resets += usize::from(f.reset != 0);
    0
}

unsafe extern "C" fn close(it: *mut c_void) {
    // SAFETY: what `open` gave, for the last time, and an idle device.
    unsafe {
        let p = Box::from_raw(it.cast::<Probe>());
        let d = &p.device;
        d.destroy_sampler(p.sampler, None);
        d.destroy_descriptor_pool(p.pool, None);
        d.destroy_pipeline(p.pipeline, None);
        d.destroy_pipeline_layout(p.pipe_layout, None);
        d.destroy_descriptor_set_layout(p.layout, None);
        eprintln!(
            "[probe] {} frames, {} of them after a reset",
            p.frames, p.resets
        );
    }
}

static PROBE: Upscaler = Upscaler {
    name: c"a scaled copy".as_ptr(),
    instance,
    extensions,
    features,
    open,
    run,
    close,
};

/// `upscale-link`'s entry.
#[unsafe(no_mangle)]
pub extern "C" fn ph_upscaler(version: u32) -> *const Upscaler {
    if version == VERSION {
        &raw const PROBE
    } else {
        std::ptr::null()
    }
}
