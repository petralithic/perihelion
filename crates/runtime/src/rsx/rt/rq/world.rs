//! World-space structures on native Vulkan (on when the game names its view-projection;
//! `PH_RT_NATIVE_WORLD=0` keeps ray space): the executor for
//! [`perihelion_rt::world::Planner`], as `perihelion_rt::metal::world` is on Metal. The
//! capture is in each draw's object space with its model matrix and the frame's world-to-trace
//! transform at the capture buffer's end; each frame the planner decides which draws get a
//! bottom level of their own (kept across frames), share one with their copies, or go in the
//! level built every frame, and the instance level puts them in trace space.
//!
//! The kernels are `ph_rt_world_vk.slang` (Metal's `ph_wm_*`): the draws' measurements (read
//! back [`STAGING`] frames later, when their slot comes round again), the model matrices as
//! `VkTransformMatrixKHR` rows for builds through them, shared levels' reference records, and
//! each instance's transform written straight into its `VkAccelerationStructureInstanceKHR`.
//! Unlike Metal, the per-frame level is built again every frame rather than refitted: a
//! Vulkan update may not change which triangles are inactive, and captured positions go NaN
//! (sky, skipped shells) from frame to frame.

use std::rc::Rc;

use ash::vk;
use perihelion_rt::world::{
    ARENA_IDXS, ARENA_VERTS, Build, MAX_REFS, NO_SLOT, PlanDraw, Planner, REF_BYTES, STAT_FLOATS,
    WorldStats,
};

use super::{Buf, STAGING, Tracer, barrier, grown, spv_words};
use crate::rsx::rt::capture::MAX_SLOTS;

/// The kernels' source and its hash (the modules below are built from it by `rt-spirv`).
pub use perihelion_rt::world::VK_SOURCE as WORLD_SOURCE;
/// FNV-1a of [`WORLD_SOURCE`] the modules were built from (`rt-spirv OUT`, then copy
/// `OUT/ph_rt_world_vk.*.spv` into `spv/`).
pub const WORLD_SPV_SOURCE: u64 = 0xddc4_69bd_3a39_043e;

/// A runtime setting (`crate::env`, where a game can set it at start).
fn env_is(name: &str, value: &str) -> bool {
    let p = crate::env::get(name.as_bytes());
    // SAFETY: the table hands out NUL-terminated values that live for the process.
    !p.is_null() && unsafe { std::ffi::CStr::from_ptr(p) }.to_bytes() == value.as_bytes()
}
/// One module per entry: measure, rows, anchor, gather, transform, arena copies.
pub const WORLD_SPV: [(&str, &[u8]); 6] = [
    ("stats", include_bytes!("../spv/ph_rt_world_vk.stats.spv")),
    ("rows", include_bytes!("../spv/ph_rt_world_vk.rows.spv")),
    ("anchor", include_bytes!("../spv/ph_rt_world_vk.anchor.spv")),
    ("gather", include_bytes!("../spv/ph_rt_world_vk.gather.spv")),
    ("xform", include_bytes!("../spv/ph_rt_world_vk.xform.spv")),
    ("arena", include_bytes!("../spv/ph_rt_world_vk.arena.spv")),
];
const STATS: usize = 0;
const ROWS: usize = 1;
const ANCHOR: usize = 2;
const GATHER: usize = 3;
const XFORM: usize = 4;
const ARENA: usize = 5;
/// Bytes of push constants the layout gives every kernel.
const PUSH_BYTES: u32 = 64;
/// The transform's bytes at the capture's end: three float4 rows, then a model matrix a slot.
pub const XFORM_BYTES: u64 = 48 + MAX_SLOTS as u64 * 48;

#[repr(C)]
#[derive(Clone, Copy)]
struct StatsPush {
    v: u64,
    draws: u64,
    out: u64,
    mats: u64,
    idx: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RowsPush {
    mats: u64,
    out: u64,
    n: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AnchorPush {
    v: u64,
    mats: u64,
    idx: u64,
    refs: u64,
    d: [u32; 4],
    r: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GatherPush {
    v: u64,
    tab: u64,
    mats: u64,
    refs: u64,
    q: u64,
    n: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct XformPush {
    rows: u64,
    mats: u64,
    slots: u64,
    inst: u64,
    refs: u64,
    q: u64,
    fails: u64,
    n: u32,
    pad: u32,
}

/// The arena copy kernel: the frame's positions and indices, the copies' table (two rows a
/// copy), the model matrices, and the arena's vertices and indices.
#[repr(C)]
#[derive(Clone, Copy)]
struct ArenaPush {
    v: u64,
    idx: u64,
    tab: u64,
    mats: u64,
    av: u64,
    ai: u64,
}

const _: () = assert!(size_of::<XformPush>() as u32 <= PUSH_BYTES);
const _: () = assert!(size_of::<ArenaPush>() as u32 <= PUSH_BYTES);
const _: () = assert!(size_of::<AnchorPush>() as u32 <= PUSH_BYTES);

/// `v`'s bytes (the push structs have no padding).
const fn bytes<T: Copy>(v: &T) -> &[u8] {
    // SAFETY: a plain `repr(C)` value with every byte a field's.
    unsafe { std::slice::from_raw_parts(std::ptr::from_ref(v).cast::<u8>(), size_of::<T>()) }
}

/// A bottom level and its storage.
pub struct Blas {
    accel: vk::AccelerationStructureKHR,
    buf: Buf,
    addr: vk::DeviceAddress,
}

type Level = Rc<Blas>;

/// A bottom level waiting to be built this frame: its geometries and their triangles.
struct Pending {
    accel: vk::AccelerationStructureKHR,
    geoms: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
    ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
    scratch: u64,
    flags: vk::BuildAccelerationStructureFlagsKHR,
}

/// One frame in flight's host buffers: the draw table, measurements (and the keys they are
/// of), instances, instance slots and the gather table.
#[derive(Default)]
struct Ring {
    table: Buf,
    stats: Buf,
    keys: Vec<(u64, u32)>,
    inst: Buf,
    slots: Buf,
    gtab: Buf,
    hits: Buf,
    /// New arena meshes' copy table (two rows a mesh).
    atab: Buf,
}

/// See the module docs.
pub struct WorldVk {
    plan: Planner<Level>,
    layout: vk::PipelineLayout,
    pipes: [vk::Pipeline; 6],
    /// The capture's transform region (copied each frame), the model matrices as rows, the
    /// reference records, their failure flags (mapped) and the gathered positions.
    mats: Buf,
    xrows: Buf,
    refs: Buf,
    fails: Buf,
    q: Buf,
    /// The hit table for the GI kernel (copied in from the frame's host copy).
    hits: Buf,
    /// The top level's build scratch (apart from the bottom levels', recorded before it).
    top_scratch: Buf,
    /// The arena (vertices as packed float3, indices as u32): world-space copies of kept
    /// scenery, so its draws can skip their capture ([`WorldVk::arena_of`]). Made with the
    /// first mesh placed in it.
    arena: Option<(Buf, Buf)>,
    ring: [Ring; STAGING],
    /// The per-frame level (kept for its storage).
    frame_level: Option<Level>,
    /// Every bottom level made, and those no longer used waiting out the frames in flight.
    all: Vec<Level>,
    retired: Vec<(u64, Blas)>,
    frame: u64,
}

/// The arena kernel's table for the plan's new arena meshes (`(draw, [first arena vertex,
/// first arena index])`): two rows each, the draw's first vertex, vertex count, model slot and
/// arena vertex, then its first index, index count and arena index. A draw out of range (never
/// expected) copies nothing but keeps its rows, one workgroup each.
fn arena_table(copies: &[(usize, [u32; 2])], draws: &[PlanDraw]) -> Vec<[u32; 4]> {
    copies
        .iter()
        .flat_map(|&(di, [v, i])| match draws.get(di) {
            Some(d) => [
                [d.vertex_first, d.vertex_count, d.slot, v],
                [d.index_first, d.triangles * 3, i, 0],
            ],
            None => [[0, 0, NO_SLOT, v], [0, 0, i, 0]],
        })
        .collect()
}

/// A device address's place in a buffer.
fn at(t: &Tracer, b: &Buf, off: u64) -> u64 {
    t.addr(b.buf) + off
}

impl WorldVk {
    /// The kernels' pipelines and the fixed buffers.
    ///
    /// # Errors
    /// When a Vulkan object can't be made.
    pub fn new(t: &Tracer) -> Result<Self, String> {
        let e = |r: vk::Result| r.to_string();
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let input =
            storage | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        // SAFETY: valid create infos on the tracer's device; destroyed by `destroy`.
        unsafe {
            let range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(PUSH_BYTES)];
            let layout = t
                .dev
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range),
                    None,
                )
                .map_err(e)?;
            let mut pipes = [vk::Pipeline::null(); 6];
            for (k, (_, spv)) in WORLD_SPV.iter().enumerate() {
                let words = spv_words(spv);
                let m = t
                    .dev
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                    .map_err(e)?;
                let info = vk::ComputePipelineCreateInfo::default()
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(m)
                            .name(c"main"),
                    )
                    .layout(layout);
                let p = t
                    .dev
                    .create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
                t.dev.destroy_shader_module(m, None);
                pipes[k] = p.map_err(|(_, r)| r.to_string())?[0];
            }
            let mats = t.buffer(
                XFORM_BYTES,
                storage | vk::BufferUsageFlags::TRANSFER_DST,
                false,
            )?;
            let xrows = t.buffer(u64::from(MAX_SLOTS) * 48, input, false)?;
            let refs = t.buffer(u64::from(MAX_REFS) * REF_BYTES as u64, storage, false)?;
            let fails = t.buffer(u64::from(MAX_REFS) * 4, storage, true)?;
            if let Some(p) = fails.ptr {
                std::ptr::write_bytes(p.as_ptr(), 0, MAX_REFS as usize * 4);
            }
            let mut plan = Planner::new();
            // No refits (see the module docs).
            plan.set_refit_frames(0);
            plan.set_static_only(env_is("PH_RT_WORLD_STATIC", "1"));
            plan.set_shared(
                !crate::rsx::rt::setting("PH_RT_WORLD_SHARED").is_some_and(|v| v == "0"),
            );
            Ok(Self {
                plan,
                layout,
                pipes,
                mats,
                xrows,
                refs,
                fails,
                q: Buf::default(),
                hits: Buf::default(),
                top_scratch: Buf::default(),
                arena: None,
                ring: Default::default(),
                frame_level: None,
                all: Vec::new(),
                retired: Vec::new(),
                frame: 0,
            })
        }
    }

    /// The buffer the capture's transform region is copied into each frame.
    #[must_use]
    pub const fn mats_buffer(&self) -> vk::Buffer {
        self.mats.buf
    }

    /// The GI kernel's world buffers: the hit table and the transform region (the table null
    /// before the first frame), then the arena's indices and vertices (`None` before it is
    /// made: no hit reads it then).
    #[must_use]
    pub fn gi_buffers(&self) -> (vk::Buffer, vk::Buffer, Option<(vk::Buffer, vk::Buffer)>) {
        (
            self.hits.buf,
            self.mats.buf,
            self.arena.as_ref().map(|(v, i)| (i.buf, v.buf)),
        )
    }

    /// Whether the mesh under capture key `key` is kept in the arena: its draws may then skip
    /// their capture and come in through [`Self::add_uncaptured`] (as Metal's
    /// `WorldMeshes::arena_of`).
    #[must_use]
    pub fn arena_of(&self, key: u64) -> bool {
        self.arena.is_some() && self.plan.arena_of(key).is_some()
    }

    /// A draw of an arena mesh that skipped its capture this frame: an instance of its kept
    /// level, its hits read from the arena.
    pub fn add_uncaptured(&mut self, key: u64, material: u32) {
        self.plan.add_uncaptured(key, material);
    }

    /// The arena's two buffers, made once when the first mesh gets a place in it; without
    /// them no mesh has a place ([`Planner::lose_arena`]). Waits for the device first, as the
    /// GI sets are pointed at them.
    fn ensure_arena(&mut self, t: &mut Tracer) -> bool {
        if self.arena.is_some() {
            return true;
        }
        t.idle();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let v = t.buffer(u64::from(ARENA_VERTS) * 12, usage, false);
        let i = t.buffer(u64::from(ARENA_IDXS) * 4, usage, false);
        match (v, i) {
            (Ok(v), Ok(i)) => {
                self.arena = Some((v, i));
                t.gi_dirty = true;
                true
            }
            (v, i) => {
                for mut b in [v, i].into_iter().flatten() {
                    t.free(&mut b);
                }
                eprintln!(
                    "[rt] world: no memory for the arena; kept meshes are captured every frame"
                );
                self.plan.lose_arena();
                false
            }
        }
    }

    /// The last frame's counts.
    #[must_use]
    pub const fn stats(&self) -> WorldStats {
        self.plan.stats()
    }

    /// Frees everything (the device idle).
    pub fn destroy(&mut self, t: &Tracer) {
        // SAFETY: ours, the device idle.
        unsafe {
            for p in self.pipes {
                t.dev.destroy_pipeline(p, None);
            }
            t.dev.destroy_pipeline_layout(self.layout, None);
        }
        self.plan = Planner::new();
        self.frame_level = None;
        let levels: Vec<Blas> = std::mem::take(&mut self.all)
            .into_iter()
            .filter_map(|l| Rc::try_unwrap(l).ok())
            .chain(std::mem::take(&mut self.retired).into_iter().map(|r| r.1))
            .collect();
        for mut b in levels {
            Self::free_level(t, &mut b);
        }
        for mut b in [
            std::mem::take(&mut self.mats),
            std::mem::take(&mut self.xrows),
            std::mem::take(&mut self.refs),
            std::mem::take(&mut self.fails),
            std::mem::take(&mut self.q),
            std::mem::take(&mut self.hits),
            std::mem::take(&mut self.top_scratch),
        ]
        .into_iter()
        .chain(
            std::mem::take(&mut self.ring)
                .into_iter()
                .flat_map(|r| [r.table, r.stats, r.inst, r.slots, r.gtab, r.hits, r.atab]),
        )
        .chain(self.arena.take().into_iter().flat_map(|(v, i)| [v, i]))
        {
            if b.buf != vk::Buffer::null() {
                t.free(&mut b);
            }
        }
    }

    fn free_level(t: &Tracer, b: &mut Blas) {
        // SAFETY: ours; no frame in flight uses it (retired long enough, or the device idle).
        unsafe { t.asx.destroy_acceleration_structure(b.accel, None) };
        t.free(&mut b.buf);
    }

    /// A host buffer of at least `bytes` in `slot`, made (with room to grow) when smaller. The
    /// GPU last used it [`STAGING`] frames ago.
    fn host(t: &Tracer, slot: &mut Buf, bytes: u64, usage: vk::BufferUsageFlags) -> Option<u64> {
        if slot.size < bytes {
            let mut old = std::mem::take(slot);
            if old.buf != vk::Buffer::null() {
                t.free(&mut old);
            }
            *slot = t.buffer(grown(0, bytes), usage, true).ok()?;
        }
        Some(t.addr(slot.buf))
    }

    /// Writes `v` into the mapped `b`.
    fn put<T: Copy>(b: &Buf, v: &[T]) {
        if let Some(p) = b.ptr {
            // SAFETY: the mapped buffer holds at least `v`'s bytes (sized by `host`).
            unsafe {
                std::ptr::copy_nonoverlapping(v.as_ptr().cast::<u8>(), p.as_ptr(), size_of_val(v));
            }
        }
    }

    /// A bottom level for `geoms` (with their triangle counts): `reuse` when it has the room,
    /// else a new one, and its build.
    fn level(
        t: &Tracer,
        geoms: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
        counts: &[u32],
        flags: vk::BuildAccelerationStructureFlagsKHR,
        reuse: Option<&Level>,
    ) -> Result<(Option<Blas>, Pending), String> {
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(flags)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geoms);
        let mut sz = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: a valid build description.
        unsafe {
            t.asx.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &info,
                counts,
                &mut sz,
            );
        }
        let ranges = counts
            .iter()
            .map(|&c| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(c))
            .collect();
        if let Some(l) = reuse.filter(|l| l.buf.size >= sz.acceleration_structure_size) {
            // Built again in place: the frames in flight that trace it come first on the queue,
            // and the upload's barrier orders every earlier command before this frame's builds.
            return Ok((
                None,
                Pending {
                    accel: l.accel,
                    geoms,
                    ranges,
                    scratch: sz.build_scratch_size,
                    flags,
                },
            ));
        }
        // Room to grow for the per-frame level (built again in place while it fits); a kept
        // level is built once.
        let size = if flags.contains(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD) {
            grown(0, sz.acceleration_structure_size)
        } else {
            sz.acceleration_structure_size
        };
        let buf = t.buffer(
            size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
            false,
        )?;
        // SAFETY: a valid create info over our buffer.
        let accel = unsafe {
            t.asx.create_acceleration_structure(
                &vk::AccelerationStructureCreateInfoKHR::default()
                    .buffer(buf.buf)
                    .size(buf.size)
                    .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                None,
            )
        }
        .map_err(|r| r.to_string())?;
        // SAFETY: a live structure.
        let addr = unsafe {
            t.asx.get_acceleration_structure_device_address(
                &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                    .acceleration_structure(accel),
            )
        };
        Ok((
            Some(Blas { accel, buf, addr }),
            Pending {
                accel,
                geoms,
                ranges,
                scratch: sz.build_scratch_size,
                flags,
            },
        ))
    }

    /// Draw `d`'s triangles from the frame's positions and indices, through the model matrix
    /// at `model` (its rows) when given.
    fn geometry(
        t: &Tracer,
        xrows: &Buf,
        d: &PlanDraw,
        model: Option<u32>,
    ) -> vk::AccelerationStructureGeometryKHR<'static> {
        let tri = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR {
                device_address: at(t, &t.pos, u64::from(d.vertex_first) * 12),
            })
            .vertex_stride(12)
            .max_vertex(d.vertex_count.saturating_sub(1))
            .index_type(vk::IndexType::UINT32)
            .index_data(vk::DeviceOrHostAddressConstKHR {
                device_address: at(t, &t.idx, u64::from(d.index_first) * 4),
            })
            .transform_data(vk::DeviceOrHostAddressConstKHR {
                device_address: model.map_or(0, |s| at(t, xrows, u64::from(s) * 48)),
            });
        vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: tri })
            .flags(vk::GeometryFlagsKHR::OPAQUE)
    }

    /// Binds kernel `k` with `push` and dispatches `groups` workgroups.
    unsafe fn run(&self, t: &Tracer, cmd: vk::CommandBuffer, k: usize, push: &[u8], groups: u32) {
        if groups == 0 {
            return;
        }
        // SAFETY: recording into the caller's command buffer with our pipeline and layout.
        unsafe {
            t.dev
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipes[k]);
            t.dev
                .cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            t.dev.cmd_dispatch(cmd, groups, 1, 1);
        }
    }

    /// Hands the measurements from `STAGING` frames ago (this slot's) and the failure flags to
    /// the planner.
    fn collect(&mut self, k: usize) {
        if let Some(p) = self.fails.ptr {
            // SAFETY: mapped, MAX_REFS u32s; the GPU only ever sets them to 1.
            let flags =
                unsafe { std::slice::from_raw_parts(p.as_ptr().cast::<u32>(), MAX_REFS as usize) };
            self.plan.fail_refs(flags);
        }
        let r = &mut self.ring[k];
        let keys = std::mem::take(&mut r.keys);
        if let Some(p) = r.stats.ptr
            && !keys.is_empty()
        {
            // SAFETY: mapped, written for these keys by work `STAGING` frames old (finished).
            let v = unsafe {
                std::slice::from_raw_parts(p.as_ptr().cast::<f32>(), keys.len() * STAT_FLOATS)
            };
            self.plan.observe(&keys, v);
        }
    }

    /// Records the frame's world structures into `cmd` (after [`Tracer::upload`] of its
    /// positions, local indices and the transform region): measurements, new bottom levels,
    /// the per-frame level, reference records and the instance level, ending in the top level
    /// the shadow and GI passes trace. False when nothing is in it or a step failed.
    ///
    /// # Safety
    /// `cmd` is recording on the tracer's queue after the upload; `draws` are this frame's,
    /// inside the uploaded positions and indices.
    #[allow(clippy::too_many_lines, reason = "one frame's steps in order")]
    pub unsafe fn record(
        &mut self,
        t: &mut Tracer,
        cmd: vk::CommandBuffer,
        draws: &[PlanDraw],
    ) -> bool {
        let k = (self.frame % STAGING as u64) as usize;
        self.frame += 1;
        self.collect(k);
        // Bottom levels nothing holds any more, freed once the frames in flight are done.
        let frame = self.frame;
        let (gone, keep): (Vec<Level>, Vec<Level>) = std::mem::take(&mut self.all)
            .into_iter()
            .partition(|l| Rc::strong_count(l) == 1);
        self.all = keep;
        self.retired.extend(
            gone.into_iter()
                .filter_map(|l| Rc::try_unwrap(l).ok())
                .map(|b| (frame, b)),
        );
        let (old, young): (Vec<_>, Vec<_>) = std::mem::take(&mut self.retired)
            .into_iter()
            .partition(|(f, _)| frame > f + STAGING as u64);
        self.retired = young;
        for (_, mut b) in old {
            Self::free_level(t, &mut b);
        }
        let d = t.dev.clone();
        let host = vk::BufferUsageFlags::STORAGE_BUFFER;
        // Model matrices up to the highest slot a draw names (a slot is its place among all the
        // frame's draws, captured or not).
        let slots = draws
            .iter()
            .filter(|d| d.slot != NO_SLOT)
            .map(|d| d.slot + 1)
            .max()
            .unwrap_or(0)
            .min(MAX_SLOTS);
        let mats = t.addr(self.mats.buf);
        let models = mats + 48;
        let pos = t.addr(t.pos.buf);
        let idx = t.addr(t.idx.buf);

        // 1. The model matrices as rows, and every draw measured (read back later).
        let rows = RowsPush {
            mats: models,
            out: t.addr(self.xrows.buf),
            n: slots,
            pad: 0,
        };
        let n = draws.len() as u64;
        let r = &mut self.ring[k];
        let (Some(tab), Some(out)) = (
            Self::host(t, &mut r.table, n * 16, host),
            Self::host(t, &mut r.stats, n * STAT_FLOATS as u64 * 4, host),
        ) else {
            return false;
        };
        let table: Vec<[u32; 4]> = draws.iter().map(PlanDraw::stats_row).collect();
        Self::put(&r.table, &table);
        r.keys = draws.iter().map(|d| (d.key, d.vertex_count)).collect();
        let stats = StatsPush {
            v: pos,
            draws: tab,
            out,
            mats: models,
            idx,
        };
        // SAFETY: recording after the upload; the buffers hold what the kernels read.
        unsafe {
            self.run(t, cmd, ROWS, bytes(&rows), slots.div_ceil(64));
            self.run(t, cmd, STATS, bytes(&stats), draws.len() as u32);
            barrier(
                &d,
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR
                    | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ,
            );
        }

        // 2. The plan, its new bottom levels made as it asks.
        let mut pending: Vec<Pending> = Vec::new();
        let mut made: Vec<Level> = Vec::new();
        let xrows = &self.xrows;
        let tr: &Tracer = t;
        let Ok(plan) = self.plan.plan(draws, |b: Build| {
            let g = Self::geometry(tr, xrows, &draws[b.draw], b.model);
            let (blas, p) = Self::level(
                tr,
                vec![g],
                &[draws[b.draw].triangles],
                vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE,
                None,
            )?;
            pending.push(p);
            let l = Rc::new(blas.ok_or("no level")?);
            made.push(l.clone());
            Ok::<_, String>(l)
        }) else {
            self.all.extend(made);
            return false;
        };
        self.all.extend(made);
        // New shared levels' reference records (failure flags cleared first).
        if let Some(p) = self.fails.ptr {
            for &(_, r) in &plan.anchors {
                // SAFETY: mapped, MAX_REFS u32s; r < MAX_REFS.
                unsafe { *p.as_ptr().cast::<u32>().add(r as usize) = 0 };
            }
        }
        for &(di, r) in &plan.anchors {
            let a = AnchorPush {
                v: pos,
                mats: models,
                idx,
                refs: t.addr(self.refs.buf),
                d: draws[di].stats_row(),
                r,
                pad: 0,
            };
            // SAFETY: as above.
            unsafe { self.run(t, cmd, ANCHOR, bytes(&a), 1) };
        }
        // New arena meshes' world-space vertices (through their model matrices, as their
        // levels are built) and local indices, for hits on later frames' uncaptured draws.
        if !plan.arena_copies.is_empty() && self.ensure_arena(t) {
            let tab = arena_table(&plan.arena_copies, draws);
            let r = &mut self.ring[k];
            let Some(tb) = Self::host(t, &mut r.atab, size_of_val(tab.as_slice()) as u64, host)
            else {
                return false;
            };
            Self::put(&r.atab, &tab);
            if let Some((av, ai)) = &self.arena {
                let a = ArenaPush {
                    v: pos,
                    idx,
                    tab: tb,
                    mats: models,
                    av: t.addr(av.buf),
                    ai: t.addr(ai.buf),
                };
                // SAFETY: as above; the planner checked each copy fits the arena.
                unsafe { self.run(t, cmd, ARENA, bytes(&a), plan.arena_copies.len() as u32) };
            }
        }

        // 3. The per-frame level, built again every frame through each draw's model matrix.
        let mut frame_level = None;
        if let Some(dfm) = &plan.deforming {
            let live: Vec<usize> = dfm.now.iter().flatten().copied().collect();
            if !live.is_empty() {
                let geoms: Vec<_> = live
                    .iter()
                    .map(|&di| {
                        let s = draws[di].slot;
                        Self::geometry(t, &self.xrows, &draws[di], (s != NO_SLOT).then_some(s))
                    })
                    .collect();
                let counts: Vec<u32> = live.iter().map(|&di| draws[di].triangles).collect();
                let Ok((blas, p)) = Self::level(
                    t,
                    geoms,
                    &counts,
                    vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD,
                    self.frame_level.as_ref(),
                ) else {
                    return false;
                };
                pending.push(p);
                frame_level = match blas {
                    Some(b) => {
                        let l = Rc::new(b);
                        self.all.push(l.clone());
                        Some(l)
                    }
                    None => self.frame_level.clone(),
                };
            }
        }
        self.frame_level.clone_from(&frame_level);
        let fresh = if plan.fresh.is_empty() {
            None
        } else {
            // Not with refits off: every per-frame draw is in the level above.
            return false;
        };

        // 4. The bottom levels in one command, scratch suballocated.
        if !pending.is_empty() {
            let a = t.scratch_align;
            let mut offs = Vec::with_capacity(pending.len());
            let mut total = 0u64;
            for p in &pending {
                offs.push(total);
                total += p.scratch.div_ceil(a) * a;
            }
            if !t.ensure_scratch(total + a) {
                return false;
            }
            let base = t.addr(t.scratch.buf).div_ceil(a) * a;
            let infos: Vec<_> = pending
                .iter()
                .zip(&offs)
                .map(|(p, &o)| {
                    vk::AccelerationStructureBuildGeometryInfoKHR::default()
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                        .flags(p.flags)
                        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                        .geometries(&p.geoms)
                        .dst_acceleration_structure(p.accel)
                        .scratch_data(vk::DeviceOrHostAddressKHR {
                            device_address: base + o,
                        })
                })
                .collect();
            let ranges: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> =
                pending.iter().map(|p| p.ranges.as_slice()).collect();
            // SAFETY: recording into the caller's command buffer; each structure is new and
            // sized for its build, the scratch ranges apart.
            unsafe {
                t.asx
                    .cmd_build_acceleration_structures(cmd, &infos, &ranges);
                barrier(
                    &d,
                    cmd,
                    vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                    vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
                    vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                    vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR,
                );
            }
        }

        // 5. The instance level: an instance per draw, its transform from the GPU.
        let Some(inst) = self.plan.finish(plan, draws, frame_level, fresh) else {
            return false;
        };
        let count = inst.structures.len() as u64;
        let r = &mut self.ring[k];
        let input = host | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let (Some(ib), Some(sb)) = (
            Self::host(t, &mut r.inst, count * 64, input),
            Self::host(t, &mut r.slots, count * 8, host),
        ) else {
            return false;
        };
        let records: Vec<vk::AccelerationStructureInstanceKHR> = inst
            .structures
            .iter()
            .enumerate()
            .map(|(i, &s)| vk::AccelerationStructureInstanceKHR {
                transform: vk::TransformMatrixKHR {
                    matrix: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                },
                instance_custom_index_and_mask: vk::Packed24_8::new(i as u32 & 0x00ff_ffff, 0xff),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                    0,
                    u8::try_from(
                        vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw(),
                    )
                    .unwrap_or(0),
                ),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                    device_handle: inst.resident[s as usize].addr,
                },
            })
            .collect();
        Self::put(&r.inst, &records);
        Self::put(&r.slots, &inst.slots);
        if self.q.size < (count * 64).max(64) {
            t.idle();
            let mut old = std::mem::take(&mut self.q);
            if old.buf != vk::Buffer::null() {
                t.free(&mut old);
            }
            let Ok(b) = t.buffer(grown(0, (count * 64).max(64)), host, false) else {
                return false;
            };
            self.q = b;
        }
        let q = t.addr(self.q.buf);
        let refs = t.addr(self.refs.buf);
        if !inst.gathers.is_empty() {
            let r = &mut self.ring[k];
            let Some(gt) = Self::host(t, &mut r.gtab, inst.gathers.len() as u64 * 16, host) else {
                return false;
            };
            let table: Vec<[u32; 4]> = inst.gathers.iter().map(|g| g.1).collect();
            Self::put(&r.gtab, &table);
            let g = GatherPush {
                v: pos,
                tab: gt,
                mats: models,
                refs,
                q,
                n: table.len() as u32,
                pad: 0,
            };
            // SAFETY: as above; the anchors' records written before (same queue, barrier).
            unsafe {
                barrier(
                    &d,
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_READ,
                );
                self.run(t, cmd, GATHER, bytes(&g), (table.len() as u32).div_ceil(64));
            }
        }
        let x = XformPush {
            rows: mats,
            mats: models,
            slots: sb,
            inst: ib,
            refs,
            q,
            fails: t.addr(self.fails.buf),
            n: count as u32,
            pad: 0,
        };
        // SAFETY: as above.
        unsafe {
            barrier(
                &d,
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ,
            );
            self.run(t, cmd, XFORM, bytes(&x), (count as u32).div_ceil(64));
        }
        // The hit table for GI's rays (after the top level, before the passes).
        let table = self.plan.hit_table();
        let tb = size_of_val(table) as u64;
        if self.hits.size < tb {
            t.idle();
            let mut old = std::mem::take(&mut self.hits);
            if old.buf != vk::Buffer::null() {
                t.free(&mut old);
            }
            let Ok(b) = t.buffer(
                grown(0, tb),
                host | vk::BufferUsageFlags::TRANSFER_DST,
                false,
            ) else {
                return false;
            };
            self.hits = b;
            t.gi_dirty = true;
        }
        let r = &mut self.ring[k];
        if Self::host(t, &mut r.hits, tb, vk::BufferUsageFlags::TRANSFER_SRC).is_none() {
            return false;
        }
        Self::put(&r.hits, table);
        // SAFETY: recording into the caller's command buffer; both buffers hold the table.
        unsafe {
            d.cmd_copy_buffer(
                cmd,
                r.hits.buf,
                self.hits.buf,
                &[vk::BufferCopy::default().size(tb)],
            );
        }
        // SAFETY: the caller's contract.
        unsafe {
            t.build_top(
                cmd,
                self.ring[k].inst.buf,
                count as u32,
                &mut self.top_scratch,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rsx::rt::rq::fnv1a;

    /// Every module is SPIR-V with one compute entry, needs nothing past buffer device
    /// addresses (which ray query's device already has), and is built from today's source.
    #[test]
    fn the_world_kernels_are_current_and_need_only_addresses() {
        assert_eq!(
            fnv1a(WORLD_SOURCE.as_bytes()),
            WORLD_SPV_SOURCE,
            "rebuild ph_rt_world_vk.*.spv"
        );
        for (name, spv) in WORLD_SPV {
            let w = spv_words(spv);
            assert_eq!(w[0], 0x0723_0203, "{name}: SPIR-V magic");
            let caps: Vec<u32> = w
                .windows(2)
                .filter(|p| p[0] == (2 << 16) | 17)
                .map(|p| p[1])
                .collect();
            // Shader (1) and PhysicalStorageBufferAddresses (5347) only: Int64 (11) would need
            // a feature the device isn't created with.
            assert!(
                caps.iter().all(|c| [1, 5347].contains(c)),
                "{name}: {caps:?}"
            );
        }
        assert_eq!(
            WORLD_SPV.map(|e| e.0),
            perihelion_rt::world::VK_ENTRIES,
            "the modules are the source's entries"
        );
    }

    /// The push constants are laid out as the kernels' blocks: eight-byte addresses, then the
    /// counts (offsets as `slangc` gives them).
    #[test]
    fn push_blocks_match_the_kernels() {
        assert_eq!(std::mem::offset_of!(AnchorPush, d), 32);
        assert_eq!(std::mem::offset_of!(AnchorPush, r), 48);
        assert_eq!(std::mem::offset_of!(RowsPush, n), 16);
        assert_eq!(std::mem::offset_of!(GatherPush, n), 40);
        assert_eq!(std::mem::offset_of!(XformPush, n), 56);
        assert_eq!(size_of::<StatsPush>(), 40);
        assert_eq!(std::mem::offset_of!(ArenaPush, ai), 40);
        assert_eq!(size_of::<ArenaPush>(), 48);
        for block in [
            "struct StatsPush { float* v; uint4* draws; float* outp; float* mats; uint* idx; };",
            "struct RowsPush { float* mats; float* outp; uint n; };",
            "struct AnchorPush { float* v; float* mats; uint* idx; uint* refs; uint4 d; uint r; };",
            "struct GatherPush { float* v; uint4* tab; float* mats; uint* refs; float* q; uint n; };",
            "struct XformPush { float* rows; float* mats; uint2* slots; uint* inst; uint* refs; float* q; uint* fails; uint n; };",
            "struct ArenaPush { float* v; uint* idx; uint4* tab; float* mats; float* av; uint* ai; };",
        ] {
            assert!(WORLD_SOURCE.contains(block), "{block}");
        }
    }

    /// Each new arena mesh is two rows of the arena kernel's table (its vertices through its
    /// model slot, then its indices), in the planner's order; a draw out of range copies
    /// nothing but keeps its rows, so the rows stay one workgroup's each.
    #[test]
    fn arena_rows_follow_the_plans_copies() {
        let d = |vertex_first, vertex_count, index_first, triangles, slot| PlanDraw {
            key: 1,
            group: 1,
            vertex_first,
            vertex_count,
            index_first,
            triangles,
            slot,
            volatile: false,
            material: 0,
        };
        let draws = [d(0, 30, 0, 12, 0), d(30, 8, 36, 4, NO_SLOT)];
        let tab = arena_table(&[(1, [100, 200]), (0, [108, 212]), (9, [138, 248])], &draws);
        assert_eq!(
            tab,
            [
                [30, 8, NO_SLOT, 100],
                [36, 12, 200, 0],
                [0, 30, 0, 108],
                [0, 36, 212, 0],
                [0, 0, NO_SLOT, 138],
                [0, 0, 248, 0],
            ]
        );
    }

    /// The arena kernel reads two table rows a workgroup and writes three floats a vertex
    /// and one index a word, as the table above and the GI kernel's arena reads expect.
    #[test]
    fn the_arena_kernel_reads_two_rows_a_mesh() {
        assert!(
            WORLD_SOURCE.contains("uint4 a = arp.tab[gid.x * 2u], b = arp.tab[gid.x * 2u + 1u];")
        );
        assert!(WORLD_SOURCE.contains("float* o = arp.av + (a.w + i) * 3u;"));
        assert!(WORLD_SOURCE.contains("arp.ai[b.z + i] = arp.idx[b.x + i];"));
    }
}
