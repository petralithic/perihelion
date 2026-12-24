//! A minimal headless Vulkan compute context: one device, one queue, host-visible buffers,
//! compute pipelines from HLSL (compiled in process by the vendored glslang) and timestamp queries.

use std::ffi::{CStr, CString, c_char};

use ash::vk;

pub struct Gpu {
    _entry: ash::Entry,
    _instance: ash::Instance,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub pool: vk::CommandPool,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub timestamp_ns: f64,
    pub name: String,
    pub vendor: u32,
}

pub struct Buffer {
    pub buf: vk::Buffer,
    _mem: vk::DeviceMemory,
    pub size: u64,
    pub ptr: *mut u8,
}

pub struct Pipeline {
    pub layout: vk::PipelineLayout,
    pub set_layout: vk::DescriptorSetLayout,
    pub handle: vk::Pipeline,
    _module: vk::ShaderModule,
}

/// A descriptor kind per binding.
#[derive(Clone, Copy)]
pub enum Bind {
    Storage,
    Uniform,
}

impl Gpu {
    /// # Safety
    /// Loads the Vulkan loader; the returned context owns every object it creates.
    pub unsafe fn new() -> Result<Self, String> {
        // SAFETY: loading the system Vulkan loader (Homebrew's on macOS when not on the path).
        let entry = unsafe { ash::Entry::load() }
            .or_else(|_| unsafe { ash::Entry::load_from("/opt/homebrew/lib/libvulkan.dylib") })
            .or_else(|_| unsafe { ash::Entry::load_from("/usr/local/lib/libvulkan.dylib") })
            .map_err(|e| format!("no Vulkan loader: {e}"))?;
        let app = CString::new("rt-trace").unwrap_or_default();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app)
            .api_version(vk::make_api_version(0, 1, 2, 0));
        // SAFETY: plain enumeration.
        let exts = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(|e| e.to_string())?;
        let has = |n: &CStr| exts.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
        let mut ext_names: Vec<*const c_char> = Vec::new();
        let mut flags = vk::InstanceCreateFlags::empty();
        if has(ash::khr::portability_enumeration::NAME) {
            ext_names.push(ash::khr::portability_enumeration::NAME.as_ptr());
            flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }
        if has(ash::khr::get_physical_device_properties2::NAME) {
            ext_names.push(ash::khr::get_physical_device_properties2::NAME.as_ptr());
        }
        let ci = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&ext_names)
            .flags(flags);
        // SAFETY: valid create info.
        let instance = unsafe { entry.create_instance(&ci, None) }.map_err(|e| e.to_string())?;
        // SAFETY: valid instance.
        let phys = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| e.to_string())?
            .into_iter()
            .next()
            .ok_or("no Vulkan device")?;
        // SAFETY: valid handles.
        let props = unsafe { instance.get_physical_device_properties(phys) };
        let qfs = unsafe { instance.get_physical_device_queue_family_properties(phys) };
        let qf = qfs
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or("no compute queue")? as u32;
        let dexts = unsafe { instance.enumerate_device_extension_properties(phys) }
            .map_err(|e| e.to_string())?;
        // The effects trace in software (PH_RT_SW) everywhere; say whether the device could
        // take the ray-query backend too (Android emulators and older GPUs can't).
        let rq = dexts
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ash::khr::ray_query::NAME));
        eprintln!("vulkan: VK_KHR_ray_query {}", if rq { "yes" } else { "no" });
        let mut dnames: Vec<*const c_char> = Vec::new();
        let portability = c"VK_KHR_portability_subset";
        if dexts
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(portability))
        {
            dnames.push(portability.as_ptr());
        }
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qf)
            .queue_priorities(&prio)];
        let dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_extension_names(&dnames);
        // SAFETY: valid create info.
        let device =
            unsafe { instance.create_device(phys, &dci, None) }.map_err(|e| e.to_string())?;
        let queue = unsafe { device.get_device_queue(qf, 0) };
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qf)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(phys) };
        let name = props
            .device_name_as_c_str()
            .map_or_default(|s| s.to_string_lossy().into_owned());
        Ok(Self {
            _entry: entry,
            _instance: instance,
            device,
            queue,
            pool,
            mem_props,
            timestamp_ns: f64::from(props.limits.timestamp_period),
            name,
            vendor: props.vendor_id,
        })
    }

    /// A host-visible, coherent buffer usable as storage and uniform.
    pub fn buffer(&self, size: u64) -> Buffer {
        let size = size.max(256).next_multiple_of(256);
        let d = &self.device;
        // SAFETY: valid device; the buffer and memory are owned by the returned value.
        unsafe {
            let buf = d
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER,
                    ),
                    None,
                )
                .expect("buffer");
            let req = d.get_buffer_memory_requirements(buf);
            let want =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let ty = (0..self.mem_props.memory_type_count)
                .find(|&i| {
                    req.memory_type_bits & (1 << i) != 0
                        && self.mem_props.memory_types[i as usize]
                            .property_flags
                            .contains(want)
                })
                .expect("host-visible memory");
            let mem = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty),
                    None,
                )
                .expect("memory");
            d.bind_buffer_memory(buf, mem, 0).expect("bind");
            let ptr = d
                .map_memory(mem, 0, size, vk::MemoryMapFlags::empty())
                .expect("map")
                .cast::<u8>();
            Buffer {
                buf,
                _mem: mem,
                size,
                ptr,
            }
        }
    }

    /// A buffer holding `data`.
    pub fn upload<T: Copy>(&self, data: &[T]) -> Buffer {
        let bytes = std::mem::size_of_val(data) as u64;
        let b = self.buffer(bytes);
        // SAFETY: the mapping holds at least `bytes`; T is plain data.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), b.ptr, bytes as usize) };
        b
    }

    /// Compiles `src` (HLSL compute, named `name`, its quoted includes the core's shaders) at
    /// `entry` in process, through the vendored glslang (no tool or shader files needed, so it
    /// runs on a device too), and builds a pipeline with the given bindings in set 0 and `push`
    /// bytes of push constants.
    pub fn pipeline(
        &self,
        name: &str,
        src: &str,
        entry: &str,
        defines: &[&str],
        binds: &[Bind],
        push: u32,
    ) -> Result<Pipeline, String> {
        let text = perihelion_rt::effects::compute_source_text(name, src, entry, defines)
            .ok_or_else(|| format!("{name}: an unknown include"))?;
        let words = perihelion_rt_vk::compile::hlsl_compute(&text)?;
        let d = &self.device;
        // SAFETY: valid device and create infos; objects owned by the returned pipeline.
        unsafe {
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(|e| e.to_string())?;
            let lb: Vec<vk::DescriptorSetLayoutBinding> = binds
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i as u32)
                        .descriptor_type(match b {
                            Bind::Storage => vk::DescriptorType::STORAGE_BUFFER,
                            Bind::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
                        })
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&lb),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let sl = [set_layout];
            let pr = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(push)];
            let mut lci = vk::PipelineLayoutCreateInfo::default().set_layouts(&sl);
            if push > 0 {
                lci = lci.push_constant_ranges(&pr);
            }
            let layout = d
                .create_pipeline_layout(&lci, None)
                .map_err(|e| e.to_string())?;
            let entry = c"main";
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(entry);
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)];
            let pipeline = d
                .create_compute_pipelines(vk::PipelineCache::null(), &ci, None)
                .map_err(|(_, e)| e.to_string())?[0];
            Ok(Pipeline {
                layout,
                set_layout,
                handle: pipeline,
                _module: module,
            })
        }
    }

    /// A descriptor set for `p` with `bufs[i]` at binding i.
    pub fn set(
        &self,
        pool: vk::DescriptorPool,
        p: &Pipeline,
        binds: &[Bind],
        bufs: &[&Buffer],
    ) -> vk::DescriptorSet {
        let raw: Vec<(vk::Buffer, u64)> = bufs.iter().map(|b| (b.buf, b.size)).collect();
        self.set_raw(pool, p, binds, &raw)
    }

    /// A descriptor set for `p` with buffer `bufs[i]` (handle, bytes) at binding i.
    pub fn set_raw(
        &self,
        pool: vk::DescriptorPool,
        p: &Pipeline,
        binds: &[Bind],
        bufs: &[(vk::Buffer, u64)],
    ) -> vk::DescriptorSet {
        let d = &self.device;
        let sl = [p.set_layout];
        // SAFETY: valid pool and layout; the infos outlive the update call.
        unsafe {
            let set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&sl),
                )
                .expect("descriptor set")[0];
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs
                .iter()
                .map(|&(b, size)| {
                    [vk::DescriptorBufferInfo::default()
                        .buffer(b)
                        .offset(0)
                        .range(size)]
                })
                .collect();
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(i as u32)
                        .descriptor_type(match binds[i] {
                            Bind::Storage => vk::DescriptorType::STORAGE_BUFFER,
                            Bind::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
                        })
                        .buffer_info(info)
                })
                .collect();
            d.update_descriptor_sets(&writes, &[]);
            set
        }
    }

    pub fn descriptor_pool(&self, sets: u32) -> vk::DescriptorPool {
        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: sets * 24,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: sets * 4,
            },
        ];
        // SAFETY: valid device.
        unsafe {
            self.device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(sets)
                        .pool_sizes(&sizes),
                    None,
                )
                .expect("descriptor pool")
        }
    }

    /// Records with `f` into a fresh command buffer, submits, waits, and returns the
    /// timestamps written (`stamps` queries), in milliseconds from the first.
    pub fn run(&self, stamps: u32, f: impl FnOnce(vk::CommandBuffer, vk::QueryPool)) -> Vec<f64> {
        let d = &self.device;
        // SAFETY: valid device; everything created here is destroyed before returning.
        unsafe {
            let qp = d
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(stamps.max(1)),
                    None,
                )
                .expect("query pool");
            let cb = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.pool)
                        .command_buffer_count(1),
                )
                .expect("command buffer")[0];
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                .expect("begin");
            d.cmd_reset_query_pool(cb, qp, 0, stamps.max(1));
            f(cb, qp);
            d.end_command_buffer(cb).expect("end");
            let cbs = [cb];
            let fence = d
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .expect("fence");
            d.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&cbs)],
                fence,
            )
            .expect("submit");
            d.wait_for_fences(&[fence], true, u64::MAX).expect("wait");
            let mut ts = vec![0u64; stamps as usize];
            if stamps > 0 {
                d.get_query_pool_results(
                    qp,
                    0,
                    &mut ts,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
                .expect("timestamps");
            }
            d.destroy_fence(fence, None);
            d.free_command_buffers(self.pool, &cbs);
            d.destroy_query_pool(qp, None);
            ts.iter()
                .map(|&t| (t.wrapping_sub(ts[0])) as f64 * self.timestamp_ns * 1e-6)
                .collect()
        }
    }

    /// A compute-to-compute barrier on all memory.
    pub fn barrier(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        // SAFETY: recording into a valid command buffer.
        unsafe {
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        }
    }

    pub fn dispatch(
        &self,
        cb: vk::CommandBuffer,
        p: &Pipeline,
        set: vk::DescriptorSet,
        push: &[u8],
        groups: [u32; 3],
    ) {
        let d = &self.device;
        // SAFETY: recording into a valid command buffer with a matching layout.
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.handle);
            d.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                p.layout,
                0,
                &[set],
                &[],
            );
            if !push.is_empty() {
                d.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            d.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
        }
    }

    pub fn stamp(&self, cb: vk::CommandBuffer, qp: vk::QueryPool, i: u32) {
        // SAFETY: recording into a valid command buffer.
        unsafe {
            self.device
                .cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, i);
        }
    }
}

impl Buffer {
    /// Reads `n` elements back.
    pub fn read<T: Copy + Default>(&self, n: usize) -> Vec<T> {
        let mut v = vec![T::default(); n];
        let bytes = (n * size_of::<T>()).min(self.size as usize);
        // SAFETY: the mapping holds `size` bytes; T is plain data.
        unsafe { std::ptr::copy_nonoverlapping(self.ptr, v.as_mut_ptr().cast::<u8>(), bytes) };
        v
    }
}
