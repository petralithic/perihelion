//! The ray tracing core's effects, recorded into a host renderer's Vulkan command buffer.
//!
//! A renderer hands over its `VkDevice` (as an [`ash::Device`]) and memory properties once,
//! a compiler for HLSL compute shaders (its own translator, or glslang), and then per frame:
//! the scene ([`SceneBuffers::sync`]), the depth buffer (copied into [`Fx::depth`] or written
//! from the host), and a [`FrameParams`]. [`Fx::record`] records `prepare`, the effect's
//! trace pass, `temporal` and three `atrous` iterations; [`Fx::output`] is the result (four
//! halves a pixel at the effect size) for the renderer's composite.
//!
//! Everything lives in host-visible, coherent buffers: the scene changes from the CPU every
//! frame, and on unified memory (Apple, mobile) that is also device memory. The frame block
//! has one slot per frame parity, so at most two frames may be in flight.

#[cfg(feature = "compile")]
pub mod compile;

use ash::vk;
use perihelion_rt::effects::{FrameParams, compute_source};
use perihelion_rt::scene::{Dirty, GpuView};

/// Which effect the trace pass computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    /// One-bounce diffuse GI (`trace`).
    Gi,
    /// Ambient occlusion (`ao`); `FrameParams::sky_color[3]` is the radius.
    Ao,
    /// Reflections (`reflect_pass`); needs the gloss buffer filled.
    Reflections,
}

impl Effect {
    const fn entry(self) -> &'static str {
        match self {
            Self::Gi => "trace",
            Self::Ao => "ao",
            Self::Reflections => "reflect_pass",
        }
    }
}

/// Setup for [`Fx::new`].
pub struct Config<'a> {
    /// Full size (the depth buffer's).
    pub width: u32,
    pub height: u32,
    /// The effect runs at the full size over this (2 half, 4 quarter).
    pub scale: u32,
    pub effect: Effect,
    /// Extra shader defines (`NAME` or `NAME=VALUE`); `PH_RT_SW` is always set.
    pub defines: &'a [&'a str],
}

/// Turns one flattened HLSL compute shader (entry `main`) into SPIR-V. Strip debug names
/// (glslang `-g0`): otherwise `MoltenVK`'s `SPIRV-Cross` clashes block names in argument buffers.
pub type Compile<'a> = dyn FnMut(&str) -> Result<Vec<u32>, String> + 'a;

/// A host-visible, mapped buffer.
pub struct Buf {
    pub buf: vk::Buffer,
    mem: vk::DeviceMemory,
    pub size: u64,
    ptr: *mut u8,
}

impl Buf {
    /// The device memory behind it (to export to another API).
    #[must_use]
    pub const fn memory(&self) -> vk::DeviceMemory {
        self.mem
    }

    /// The mapped bytes.
    #[must_use]
    pub const fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the mapping covers `size` bytes for the buffer's life.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size as usize) }
    }
}

/// The device and its memory types.
pub struct Ctx {
    pub device: ash::Device,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
}

impl Ctx {
    /// A buffer of at least `size` bytes, usable as storage, uniform and transfer target.
    ///
    /// # Errors
    /// A failed Vulkan call or no host-visible coherent memory type.
    pub fn buffer(&self, size: u64) -> Result<Buf, String> {
        let size = size.max(256).next_multiple_of(256);
        let d = &self.device;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC;
        // SAFETY: valid device; the buffer and memory belong to the returned value.
        unsafe {
            let buf = d
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(usage),
                    None,
                )
                .map_err(|e| e.to_string())?;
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
                .ok_or("no host-visible coherent memory")?;
            let mem = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty),
                    None,
                )
                .map_err(|e| e.to_string())?;
            d.bind_buffer_memory(buf, mem, 0)
                .map_err(|e| e.to_string())?;
            let ptr = d
                .map_memory(mem, 0, size, vk::MemoryMapFlags::empty())
                .map_err(|e| e.to_string())?
                .cast::<u8>();
            Ok(Buf {
                buf,
                mem,
                size,
                ptr,
            })
        }
    }

    /// Frees `b` (the GPU must be done with it).
    #[allow(
        clippy::needless_pass_by_value,
        reason = "taking the buffer ends its use"
    )]
    pub fn free(&self, b: Buf) {
        // SAFETY: the caller's contract; the handles are ours.
        unsafe {
            self.device.unmap_memory(b.mem);
            self.device.destroy_buffer(b.buf, None);
            self.device.free_memory(b.mem, None);
        }
    }
}

/// The five software-backend scene buffers (bindings 0 to 4), grown as the scene grows.
#[derive(Default)]
pub struct SceneBuffers {
    pub bufs: Vec<Buf>,
    /// Bumped when a buffer was replaced (descriptor sets must be rewritten).
    pub generation: u32,
}

impl SceneBuffers {
    /// Uploads what changed this frame. Growing replaces a buffer (after `retire` takes the
    /// old one: free it once the GPU is past the frames that used it) and copies everything.
    ///
    /// # Errors
    /// A failed allocation.
    pub fn sync(
        &mut self,
        ctx: &Ctx,
        view: &GpuView,
        dirty: &Dirty,
        retire: &mut dyn FnMut(Buf),
    ) -> Result<(), String> {
        let sizes = view.sizes();
        let mut full = self.bufs.len() != 5;
        if full {
            for b in self.bufs.drain(..) {
                retire(b);
            }
            for s in sizes {
                self.bufs.push(ctx.buffer((s as u64).max(256) * 5 / 4)?);
            }
            self.generation += 1;
        }
        for (i, s) in sizes.into_iter().enumerate() {
            if s as u64 > self.bufs[i].size {
                let nb = ctx.buffer(s as u64 * 3 / 2)?;
                retire(std::mem::replace(&mut self.bufs[i], nb));
                self.generation += 1;
                full = true;
            }
        }
        let [b0, b1, b2, b3, b4] = self.bufs.as_mut_slice() else {
            return Err("scene buffers".into());
        };
        let mut dst = [b0.bytes(), b1.bytes(), b2.bytes(), b3.bytes(), b4.bytes()];
        view.copy_into(dirty, full, &mut dst);
        Ok(())
    }
}

const BINDINGS: [u32; 19] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 21, 22,
];
/// The DDGI probe section (`ph_ddgi.h`): the 80-byte header, then 80 bytes a probe (light, then depth).
pub const DDGI_PROBES: u32 = 32 * 16 * 32;
/// Its bytes (binding 22).
pub const DDGI_BYTES: u64 = 80 + DDGI_PROBES as u64 * 80;
/// Probes updated a frame are one in this many (`PH_DDGI_STRIDE`).
const DDGI_STRIDE: u32 = 8;
/// The module without `OpName` and `OpMemberName` (what glslang's `-g0` drops).
#[must_use]
pub fn strip_names(words: &[u32]) -> Vec<u32> {
    const OP_NAME: u32 = 5;
    const OP_MEMBER_NAME: u32 = 6;
    let mut out = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..words.len().min(5)]);
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16).max(1) as usize;
        let op = words[i] & 0xffff;
        let end = (i + n).min(words.len());
        if op != OP_NAME && op != OP_MEMBER_NAME {
            out.extend_from_slice(&words[i..end]);
        }
        i = end;
    }
    out
}

const FRAME: u32 = 5;

struct Pass {
    pipeline: vk::Pipeline,
    module: vk::ShaderModule,
}

/// The effect's passes and working buffers.
pub struct Fx {
    ctx: Ctx,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    sets: [vk::DescriptorSet; 2],
    /// prepare, trace (or ao, reflect), temporal, atrous, then for GI the probe update.
    passes: Vec<Pass>,
    frame: [Buf; 2],
    /// Full-res device depth (`f32` a pixel), binding 6: copy the depth aspect in.
    pub depth: Buf,
    /// Full-res world normals (`float4`), binding 7, read when `FrameParams::flags & 1`.
    pub normal: Buf,
    /// Material word and gloss by instance user value (`uint2`), binding 8.
    pub albedo: Buf,
    /// Full-res gloss (`f32`), binding 21, for reflections.
    pub gloss: Buf,
    /// The DDGI probes (binding 22, [`DDGI_BYTES`]), updated by GI's probe pass and read by
    /// its trace (the hits' further bounces) and by a composite that wants them.
    pub ddgi: Buf,
    work: Vec<Buf>,
    scene_generation: u32,
    size: [u32; 2],
    full: [u32; 2],
}

impl Fx {
    /// Compiles the passes and allocates the buffers.
    ///
    /// # Errors
    /// A compile or Vulkan failure (nothing is leaked into the device on the error paths that
    /// matter for a renderer: it turns the effect off).
    pub fn new(ctx: Ctx, compile: &mut Compile, cfg: &Config) -> Result<Self, String> {
        let s = cfg.scale.max(1);
        let size = [cfg.width / s, cfg.height / s];
        let full = [cfg.width, cfg.height];
        let mut defines = vec!["PH_RT_SW"];
        defines.extend_from_slice(cfg.defines);
        let d = ctx.device.clone();
        // SAFETY: valid device; every object created here is owned by the returned value.
        unsafe {
            let lb: Vec<_> = BINDINGS
                .iter()
                .map(|&b| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b)
                        .descriptor_type(if b == FRAME {
                            vk::DescriptorType::UNIFORM_BUFFER
                        } else {
                            vk::DescriptorType::STORAGE_BUFFER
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
                .size(16)];
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&sl)
                        .push_constant_ranges(&pr),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let mut pass = |entry: &str| -> Result<Pass, String> {
                let src = compute_source("ph_rtgi.hlsl", entry, &defines).ok_or("ph_rtgi.hlsl")?;
                let words = compile(&src).map_err(|e| format!("{entry}: {e}"))?;
                let module = d
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                    .map_err(|e| e.to_string())?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                let ci = [vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(layout)];
                let pipeline = d
                    .create_compute_pipelines(vk::PipelineCache::null(), &ci, None)
                    .map_err(|(_, e)| format!("{entry}: {e}"))?[0];
                Ok(Pass { pipeline, module })
            };
            let mut passes = vec![
                pass("prepare")?,
                pass(cfg.effect.entry())?,
                pass("temporal")?,
                pass("atrous")?,
            ];
            if cfg.effect == Effect::Gi {
                passes.push(pass("ddgi_update")?);
            }
            let sizes = [
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 2 * BINDINGS.len() as u32,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::UNIFORM_BUFFER,
                    descriptor_count: 2,
                },
            ];
            let pool = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(2)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let sl2 = [set_layout, set_layout];
            let v = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&sl2),
                )
                .map_err(|e| e.to_string())?;
            let fullpx = u64::from(full[0]) * u64::from(full[1]);
            let px = u64::from(size[0]) * u64::from(size[1]);
            let fb = size_of::<FrameParams>() as u64;
            let frame = [ctx.buffer(fb)?, ctx.buffer(fb)?];
            let depth = ctx.buffer(fullpx * 4)?;
            let normal = ctx.buffer(fullpx * 16)?;
            let albedo = ctx.buffer(16)?;
            let gloss = ctx.buffer(fullpx * 4)?;
            let mut ddgi = ctx.buffer(if cfg.effect == Effect::Gi {
                DDGI_BYTES
            } else {
                16
            })?;
            // Empty probes (tag 0) until the update fills them.
            ddgi.bytes().fill(0);
            // 9 position, 10 and 11 guides (16 bytes), 12 radiance, 13 and 14 history, 15
            // and 16 the a-trous ping-pong (8 bytes).
            let mut work = Vec::new();
            for b in 9..=16u64 {
                work.push(ctx.buffer(px * if b <= 11 { 16 } else { 8 })?);
            }
            let mut fx = Self {
                ctx,
                layout,
                set_layout,
                pool,
                sets: [v[0], v[1]],
                passes,
                frame,
                depth,
                normal,
                albedo,
                gloss,
                ddgi,
                work,
                scene_generation: u32::MAX,
                size,
                full,
            };
            fx.write_sets(None);
            Ok(fx)
        }
    }

    /// The effect size.
    #[must_use]
    pub const fn size(&self) -> [u32; 2] {
        self.size
    }

    /// The device context (for the renderer's own buffers).
    #[must_use]
    pub const fn ctx(&self) -> &Ctx {
        &self.ctx
    }

    /// Every buffer at its binding (`(binding, buffer, bytes)`), for a renderer's own passes
    /// that read the effect's buffers (a composite).
    #[must_use]
    pub fn bindings(&self, parity: u32) -> Vec<(u32, vk::Buffer, u64)> {
        let mut v = vec![
            (
                FRAME,
                self.frame[(parity & 1) as usize].buf,
                self.frame[0].size,
            ),
            (6, self.depth.buf, self.depth.size),
            (7, self.normal.buf, self.normal.size),
            (8, self.albedo.buf, self.albedo.size),
            (21, self.gloss.buf, self.gloss.size),
            (22, self.ddgi.buf, self.ddgi.size),
        ];
        for (k, b) in self.work.iter().enumerate() {
            v.push((9 + k as u32, b.buf, b.size));
        }
        v
    }

    /// The result after [`Fx::record`]: filtered radiance (or visibility for AO), four
    /// halves a pixel at [`Fx::size`].
    #[must_use]
    pub fn output(&self) -> vk::Buffer {
        self.work[6].buf
    }

    /// Replaces the material table: by instance user value, the material word GI reads for a
    /// hit ([`perihelion_rt::material`], the Metal kernel's format too) and the gloss
    /// reflections use.
    ///
    /// # Errors
    /// A failed allocation.
    pub fn set_materials(&mut self, table: &[(u32, f32)]) -> Result<(), String> {
        let bytes = size_of_val(table) as u64;
        if bytes > self.albedo.size {
            let nb = self.ctx.buffer(bytes)?;
            let old = std::mem::replace(&mut self.albedo, nb);
            // SAFETY: called between frames by contract (the table changes with the level).
            unsafe {
                self.ctx
                    .device
                    .device_wait_idle()
                    .map_err(|e| e.to_string())?;
            }
            self.ctx.free(old);
            self.scene_generation = u32::MAX;
        }
        let dst = self.albedo.bytes();
        for (k, &(m, gloss)) in table.iter().enumerate() {
            dst[k * 8..k * 8 + 4].copy_from_slice(&m.to_le_bytes());
            dst[k * 8 + 4..k * 8 + 8].copy_from_slice(&gloss.to_le_bytes());
        }
        Ok(())
    }

    fn write_sets(&mut self, scene: Option<&SceneBuffers>) {
        let mut infos: Vec<(u32, vk::Buffer, u64)> = Vec::new();
        for parity in 0..2u32 {
            infos.clear();
            infos.extend(self.bindings(parity));
            match scene {
                Some(s) => infos.extend(
                    s.bufs
                        .iter()
                        .enumerate()
                        .map(|(i, b)| (i as u32, b.buf, b.size)),
                ),
                // Until a scene arrives, any buffer keeps the set valid.
                None => infos.extend((0..5).map(|i| (i, self.depth.buf, self.depth.size))),
            }
            let bi: Vec<[vk::DescriptorBufferInfo; 1]> = infos
                .iter()
                .map(|&(_, b, s)| {
                    [vk::DescriptorBufferInfo::default()
                        .buffer(b)
                        .offset(0)
                        .range(s)]
                })
                .collect();
            let set = self.sets[parity as usize];
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .zip(&bi)
                .map(|(&(b, _, _), info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(b)
                        .descriptor_type(if b == FRAME {
                            vk::DescriptorType::UNIFORM_BUFFER
                        } else {
                            vk::DescriptorType::STORAGE_BUFFER
                        })
                        .buffer_info(info)
                })
                .collect();
            // SAFETY: valid sets, not in use by a pending command buffer when the scene
            // buffers were replaced (the caller retires old buffers only after those frames).
            unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
        }
    }

    /// Writes `fp` (with the sizes set) into its parity's frame slot and returns the
    /// parity. [`Fx::record`] does this; a renderer's own passes that read binding 5 between
    /// records call it directly.
    pub fn write_frame(&mut self, fp: &FrameParams) -> u32 {
        let mut fp = *fp;
        fp.size = self.size;
        fp.full_size = self.full;
        let parity = fp.frame & 1;
        // SAFETY: FrameParams is plain repr(C) data; the slot fits it.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                std::ptr::from_ref(&fp).cast::<u8>(),
                size_of::<FrameParams>(),
            )
        };
        self.frame[parity as usize].bytes()[..bytes.len()].copy_from_slice(bytes);
        parity
    }

    fn barrier(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        // SAFETY: recording into the caller's command buffer.
        unsafe {
            self.ctx.device.cmd_pipeline_barrier(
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

    /// Records the effect for one frame into `cb` (outside a render pass). `fp.size` and
    /// `fp.full_size` are set here. With `stamps`, writes four timestamps from the given
    /// index: after prepare, trace, temporal and the a-trous. The caller makes the depth
    /// (and normals or gloss) visible to compute shaders before, and waits on compute
    /// writes before reading [`Fx::output`].
    pub fn record(
        &mut self,
        cb: vk::CommandBuffer,
        scene: &SceneBuffers,
        fp: &FrameParams,
        stamps: Option<(vk::QueryPool, u32)>,
    ) {
        if scene.generation != self.scene_generation && scene.bufs.len() == 5 {
            self.write_sets(Some(scene));
            self.scene_generation = scene.generation;
        }
        let parity = self.record_prepare(cb, fp, stamps);
        self.dispatch(cb, parity, 1, [0, parity, 0, 0], self.ray_groups(fp));
        // GI: refresh one probe in DDGI_STRIDE (a group of 32 rays each), after the screen
        // rays read last frame's probes.
        if self.passes.len() > 4 {
            self.dispatch(
                cb,
                parity,
                4,
                [0, parity, 0, 0],
                [DDGI_PROBES / DDGI_STRIDE, 1],
            );
        }
        self.stamp(cb, stamps, 1);
        self.record_denoise(cb, parity, stamps);
    }

    /// The first part of [`Fx::record`] for a renderer whose rays are traced elsewhere (an
    /// external tracer between the parts reads bindings 9 and 10 or 11 and writes radiance,
    /// binding 12, for the threads of [`FrameParams::ray_grid`]): writes `fp` and records
    /// prepare. Returns the frame's parity, for [`Fx::record_denoise`]. Stamps as `record`'s
    /// first.
    pub fn record_prepare(
        &mut self,
        cb: vk::CommandBuffer,
        fp: &FrameParams,
        stamps: Option<(vk::QueryPool, u32)>,
    ) -> u32 {
        let parity = self.write_frame(fp);
        self.dispatch(cb, parity, 0, [0, parity, 0, 0], self.groups());
        self.stamp(cb, stamps, 0);
        parity
    }

    /// The last part of [`Fx::record`]: temporal and the a-trous iterations over this
    /// parity's radiance. Stamps as `record`'s third and fourth.
    pub fn record_denoise(
        &self,
        cb: vk::CommandBuffer,
        parity: u32,
        stamps: Option<(vk::QueryPool, u32)>,
    ) {
        let ge = self.groups();
        self.dispatch(cb, parity, 2, [0, parity, 0, 0], ge);
        self.stamp(cb, stamps, 2);
        let mut src = 2;
        for (k, step) in [1u32, 2, 4].into_iter().enumerate() {
            let dst = (k & 1) as u32;
            self.dispatch(cb, parity, 3, [step, parity, src, dst], ge);
            src = dst;
        }
        self.stamp(cb, stamps, 3);
    }

    /// The device memory behind a binding of [`Fx::bindings`] (6 to 16, 21, 22), for a renderer
    /// that hands it to another API (an external tracer).
    #[must_use]
    pub fn memory(&self, binding: u32) -> Option<vk::DeviceMemory> {
        match binding {
            6 => Some(self.depth.mem),
            7 => Some(self.normal.mem),
            8 => Some(self.albedo.mem),
            21 => Some(self.gloss.mem),
            22 => Some(self.ddgi.mem),
            9..=16 => self.work.get((binding - 9) as usize).map(|b| b.mem),
            _ => None,
        }
    }

    const fn groups(&self) -> [u32; 2] {
        [self.size[0].div_ceil(8), self.size[1].div_ceil(8)]
    }

    const fn ray_groups(&self, fp: &FrameParams) -> [u32; 2] {
        let r = FrameParams {
            size: self.size,
            ..*fp
        }
        .ray_grid();
        [r[0].div_ceil(8), r[1].div_ceil(8)]
    }

    fn dispatch(
        &self,
        cb: vk::CommandBuffer,
        parity: u32,
        p: usize,
        push: [u32; 4],
        grid: [u32; 2],
    ) {
        let d = &self.ctx.device;
        let mut pb = [0u8; 16];
        for (k, v) in push.iter().enumerate() {
            pb[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        // SAFETY: recording into the caller's command buffer with our layout.
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.passes[p].pipeline);
            d.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.sets[(parity & 1) as usize]],
                &[],
            );
            d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &pb);
            d.cmd_dispatch(cb, grid[0], grid[1], 1);
        }
        self.barrier(cb);
    }

    fn stamp(&self, cb: vk::CommandBuffer, stamps: Option<(vk::QueryPool, u32)>, k: u32) {
        if let Some((qp, first)) = stamps {
            // SAFETY: recording into the caller's command buffer; the caller sized and reset
            // the pool.
            unsafe {
                self.ctx.device.cmd_write_timestamp(
                    cb,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    qp,
                    first + k,
                );
            }
        }
    }
}

impl Drop for Fx {
    fn drop(&mut self) {
        let d = &self.ctx.device;
        // SAFETY: the owner drops the effect once the GPU is done with it.
        unsafe {
            for p in &self.passes {
                d.destroy_pipeline(p.pipeline, None);
                d.destroy_shader_module(p.module, None);
            }
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
        let bufs: Vec<Buf> = self
            .work
            .drain(..)
            .chain(self.frame.iter_mut().map(take))
            .chain(
                [
                    &mut self.depth,
                    &mut self.normal,
                    &mut self.albedo,
                    &mut self.gloss,
                    &mut self.ddgi,
                ]
                .into_iter()
                .map(take),
            )
            .collect();
        for b in bufs {
            self.ctx.free(b);
        }
    }
}

const fn take(b: &mut Buf) -> Buf {
    std::mem::replace(
        b,
        Buf {
            buf: vk::Buffer::null(),
            mem: vk::DeviceMemory::null(),
            size: 0,
            ptr: std::ptr::null_mut(),
        },
    )
}
