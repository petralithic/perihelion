//! Copied depth as floats, on a GPU whose depth targets are D24S8 (Mali has no D32S8).
//!
//! A depth target is read as an R32F texture: its depth goes to a buffer and from there to the image.
//! D32's copies out as floats. D24's comes as the low 24 bits of a word, whose upper eight are undefined:
//! a compute pass (`spv/d24.comp`) turns the words into floats in place, between the two copies.

use super::batches::{Garbage, let_go};
use super::memory::Buffer;
use super::{memory, module};
use ash::vk::{self, Handle};
use std::slice::from_ref;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Texels a group converts, along a row.
const GROUP: u32 = 64;

#[derive(Default)]
struct Converter {
    shader: vk::ShaderModule,
    sets: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    limits: vk::PhysicalDeviceLimits,
    /// The buffer's set, never written again: an earlier snapshot of the open batch may use it.
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    buffer: vk::Buffer,
}

static CONVERTER: Mutex<Option<Converter>> = Mutex::new(None);

fn converter() -> MutexGuard<'static, Option<Converter>> {
    CONVERTER.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Destroys it. The device is idle.
pub(super) fn close(device: &ash::Device) {
    if let Some(c) = converter().take() {
        c.destroy(device);
    }
}

impl Converter {
    /// # Safety
    /// The device is live.
    unsafe fn new(
        device: &ash::Device,
        limits: vk::PhysicalDeviceLimits,
    ) -> Result<Self, vk::Result> {
        let mut c = Self {
            limits,
            ..Self::default()
        };
        // SAFETY: the caller's contract.
        match unsafe { c.make(device) } {
            Ok(()) => Ok(c),
            Err(why) => {
                c.destroy(device);
                Err(why)
            }
        }
    }

    /// # Safety
    /// The device is live.
    unsafe fn make(&mut self, device: &ash::Device) -> Result<(), vk::Result> {
        let stage = vk::ShaderStageFlags::COMPUTE;
        let words = vk::DescriptorSetLayoutBinding::default()
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(stage);
        let sets = vk::DescriptorSetLayoutCreateInfo::default().bindings(from_ref(&words));
        let extent = vk::PushConstantRange::default().stage_flags(stage).size(8);
        // SAFETY: the caller's contract; the infos borrow live locals.
        unsafe {
            self.shader = module(device, include_bytes!("spv/d24.comp.spv"))?;
            self.sets = device.create_descriptor_set_layout(&sets, None)?;
            let layout = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(from_ref(&self.sets))
                .push_constant_ranges(from_ref(&extent));
            self.layout = device.create_pipeline_layout(&layout, None)?;
            let pipeline = vk::ComputePipelineCreateInfo::default()
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(stage)
                        .module(self.shader)
                        .name(c"main"),
                )
                .layout(self.layout);
            let made =
                device.create_compute_pipelines(vk::PipelineCache::null(), &[pipeline], None);
            self.pipeline = made.map_err(|(_, why)| why)?[0];
        }
        Ok(())
    }

    fn destroy(self, device: &ash::Device) {
        // SAFETY: made on this live device, which is idle; null ones are ignored.
        unsafe {
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.sets, None);
            device.destroy_shader_module(self.shader, None);
        }
    }

    /// The set of `buffer`, whole.
    ///
    /// # Safety
    /// The device and the buffer are live, and its use as a storage buffer allowed.
    unsafe fn describe(
        &mut self,
        device: &ash::Device,
        buffer: vk::Buffer,
    ) -> Result<(), vk::Result> {
        let size = vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1);
        let pool = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(from_ref(&size));
        // SAFETY: the caller's contract; the infos borrow live locals.
        unsafe {
            if self.pool.is_null() {
                self.pool = device.create_descriptor_pool(&pool, None)?;
            }
            let ask = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.pool)
                .set_layouts(from_ref(&self.sets));
            let set = device.allocate_descriptor_sets(&ask)?[0];
            let whole = vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .range(vk::WHOLE_SIZE);
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(from_ref(&whole));
            device.update_descriptor_sets(&[write], &[]);
            self.set = set;
        }
        self.buffer = buffer;
        Ok(())
    }
}

/// Whether `w` x `h` texels copied to `b`, a storage buffer, can be converted there.
pub(super) fn ready(b: &Buffer, [w, h]: [u32; 2]) -> bool {
    // Before this module's own lock, which nothing takes while it holds another.
    let Some((device, properties)) = super::device() else {
        return false;
    };
    let mut held = converter();
    if held.is_none() {
        // SAFETY: the attached device is live.
        match unsafe { Converter::new(&device, properties.limits) } {
            Ok(c) => {
                eprintln!(
                    "[RSX vulkan] engine: D24S8 depth; its copies are made floats on the GPU"
                );
                *held = Some(c);
            }
            Err(why) => {
                eprintln!("[RSX vulkan] engine: cannot convert D24 depth ({why})");
                return false;
            }
        }
    }
    let Some(c) = held.as_mut() else {
        return false;
    };
    let most = c.limits.max_compute_work_group_count;
    let fits = b.size <= u64::from(c.limits.max_storage_buffer_range)
        && w.div_ceil(GROUP) <= most[0]
        && h <= most[1];
    // SAFETY: a live buffer, on the attached device.
    fits && ((c.buffer == b.buffer && !c.set.is_null())
        || unsafe { c.describe(&device, b.buffer) }.is_ok())
}

/// Converts what was just copied to the buffer of the last [`ready`], for a copy from it to follow.
///
/// # Safety
/// `cmd` is being recorded, outside a pass, and that call said the texels can be.
pub(super) unsafe fn convert(cmd: vk::CommandBuffer, [w, h]: [u32; 2]) {
    let (Some(memory), Some(c)) = (memory::memory(), &*converter()) else {
        return;
    };
    let device = memory.device();
    let (copy, shader) = (
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::COMPUTE_SHADER,
    );
    let words = vk::BufferMemoryBarrier::default()
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(c.buffer)
        .size(vk::WHOLE_SIZE);
    let before = words
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
    let after = words
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
    let (none, at) = (vk::DependencyFlags::empty(), vk::PipelineBindPoint::COMPUTE);
    let extent: Vec<u8> = [w, h].into_iter().flat_map(u32::to_ne_bytes).collect();
    // SAFETY: the caller's contract; the handles are this device's.
    unsafe {
        device.cmd_pipeline_barrier(cmd, copy, shader, none, &[], &[before], &[]);
        device.cmd_bind_pipeline(cmd, at, c.pipeline);
        device.cmd_bind_descriptor_sets(cmd, at, c.layout, 0, &[c.set], &[]);
        device.cmd_push_constants(cmd, c.layout, vk::ShaderStageFlags::COMPUTE, 0, &extent);
        device.cmd_dispatch(cmd, w.div_ceil(GROUP), h, 1);
        device.cmd_pipeline_barrier(cmd, shader, copy, none, &[], &[after], &[]);
    }
}

/// The buffer is about to go.
pub(super) fn forget() {
    let pool = converter().as_mut().map(|c| {
        (c.set, c.buffer) = Default::default();
        std::mem::take(&mut c.pool)
    });
    if let Some(pool) = pool.filter(|p| !p.is_null()) {
        let_go(Garbage::Sets(pool));
    }
}
