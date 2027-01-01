//! Intel's upscaler takes linear light and gives it, in one format; the game's scene and picture are as the display takes them.
//! So the scene is turned into an image of our own, and the upscaler's picture, another one, into the game's.

use ash::prelude::VkResult;
use ash::vk::{self, ImageLayout as Layout};

/// Frames that can be on the way at once, with two passes each.
const SETS: usize = 8 * 2;

pub const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// An image's one level and layer.
pub const WHOLE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

#[derive(Clone, Copy, Debug, Default)]
pub struct Own {
    pub image: vk::Image,
    pub view: vk::ImageView,
    memory: vk::DeviceMemory,
}

pub struct Passes {
    pub device: ash::Device,
    memory: vk::PhysicalDeviceMemoryProperties,
    layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    sampler: vk::Sampler,
    next: usize,
}

impl Passes {
    /// # Safety
    /// The device is live, and `memory` its GPU's.
    pub unsafe fn new(
        device: ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
    ) -> VkResult<Self> {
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
        let code = include_bytes!("light.comp.spv");
        let code = ash::util::read_spv(&mut std::io::Cursor::new(code))
            .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
        // SAFETY: the live device, and what was made on it just before.
        unsafe {
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let layout = d.create_descriptor_set_layout(&info, None)?;
            let layouts = [layout; SETS];
            let way = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: 4,
            }];
            let info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&layouts[..1])
                .push_constant_ranges(&way);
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
                memory: *memory,
                layout,
                pipe_layout,
                pipeline,
                pool,
                sets,
                sampler,
                next: 0,
            })
        }
    }

    /// An image of ours, still in no layout.
    pub fn image(&self, [width, height]: [u32; 2]) -> VkResult<Own> {
        let d = &self.device;
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(FORMAT)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE);
        let mut own = Own::default();
        // SAFETY: the live device, and what was made on it just before.
        let made = unsafe {
            (|| {
                own.image = d.create_image(&info, None)?;
                let need = d.get_image_memory_requirements(own.image);
                let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
                let kind = (0..self.memory.memory_type_count)
                    .find(|&i| {
                        need.memory_type_bits >> i & 1 == 1
                            && self.memory.memory_types[i as usize]
                                .property_flags
                                .contains(local)
                    })
                    .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
                let info = vk::MemoryAllocateInfo::default()
                    .allocation_size(need.size)
                    .memory_type_index(kind);
                own.memory = d.allocate_memory(&info, None)?;
                d.bind_image_memory(own.image, own.memory, 0)?;
                let info = vk::ImageViewCreateInfo::default()
                    .image(own.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(FORMAT)
                    .subresource_range(WHOLE);
                own.view = d.create_image_view(&info, None)?;
                Ok(())
            })()
        };
        if made.is_err() {
            // SAFETY: nothing uses it.
            unsafe { self.drop_image(own) };
        }
        made.map(|()| own)
    }

    /// # Safety
    /// No work on the way uses it.
    pub unsafe fn drop_image(&self, own: Own) {
        // SAFETY: the caller's contract; null is nothing.
        unsafe {
            self.device.destroy_image_view(own.view, None);
            self.device.destroy_image(own.image, None);
            self.device.free_memory(own.memory, None);
        }
    }

    /// Images from one layout to another, all between compute shaders. What was in one from `UNDEFINED` is lost.
    ///
    /// # Safety
    /// `cmd` is being recorded, outside a pass.
    pub unsafe fn turn(&self, cmd: vk::CommandBuffer, images: &[(vk::Image, Layout, Layout)]) {
        let (read, write) = (vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_WRITE);
        let barriers: Vec<_> = images
            .iter()
            .map(|&(image, from, to)| {
                vk::ImageMemoryBarrier::default()
                    .image(image)
                    .old_layout(from)
                    .new_layout(to)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .src_access_mask(write)
                    .dst_access_mask(read | write)
                    .subresource_range(WHOLE)
            })
            .collect();
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        let none = vk::DependencyFlags::empty();
        // SAFETY: the caller's contract.
        unsafe {
            self.device
                .cmd_pipeline_barrier(cmd, compute, compute, none, &[], &[], &barriers);
        }
    }

    /// `from`, in `layout`, into the storage image `to` of `size`: into the display's values when `shown`, else
    /// into linear light.
    ///
    /// # Safety
    /// As [`Self::turn`], and the views are live.
    pub unsafe fn light(
        &mut self,
        cmd: vk::CommandBuffer,
        (from, layout): (vk::ImageView, Layout),
        (to, size): (vk::ImageView, [u32; 2]),
        shown: bool,
    ) {
        let set = self.sets[self.next % SETS];
        self.next = self.next.wrapping_add(1);
        let of = |image_view, image_layout, sampler| {
            [vk::DescriptorImageInfo {
                sampler,
                image_view,
                image_layout,
            }]
        };
        let from = of(from, layout, self.sampler);
        let to = of(to, Layout::GENERAL, vk::Sampler::null());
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
        let by = vk::PipelineBindPoint::COMPUTE;
        let stage = vk::ShaderStageFlags::COMPUTE;
        let way = u32::from(shown).to_ne_bytes();
        let d = &self.device;
        // SAFETY: the caller's contract, and a set no frame on the way uses.
        unsafe {
            d.update_descriptor_sets(&writes, &[]);
            d.cmd_bind_pipeline(cmd, by, self.pipeline);
            d.cmd_bind_descriptor_sets(cmd, by, self.pipe_layout, 0, &[set], &[]);
            d.cmd_push_constants(cmd, self.pipe_layout, stage, 0, &way);
            d.cmd_dispatch(cmd, size[0].div_ceil(8), size[1].div_ceil(8), 1);
        }
    }

    /// # Safety
    /// The device is idle.
    pub unsafe fn close(self) {
        let d = &self.device;
        // SAFETY: the caller's contract.
        unsafe {
            d.destroy_sampler(self.sampler, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.pipe_layout, None);
            d.destroy_descriptor_set_layout(self.layout, None);
        }
    }
}
