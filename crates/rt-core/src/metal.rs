//! The Metal hardware backend (feature `metal`, Apple platforms): a primitive acceleration
//! structure per scene mesh, an instance structure per frame, and a compute kernel that
//! traces [`RayRequest`] batches into [`HitResult`]s with Metal's intersector.
//!
//! This is the shadow path of `feat/rt-shadows` (`crates/runtime/src/rsx/rt/metal.rs`) moved
//! behind [`Backend`] and onto the two-level scene: where that path rebuilds or refits one
//! structure over the frame's whole triangle soup, this one builds a bottom level only for a
//! mesh the scene changed ([`Dirty::tris`] is one range per new or moved mesh) and rebuilds
//! just the instance level each frame. The request and result buffers can be the renderer's
//! own (exported from Vulkan with `VK_EXT_metal_objects`, [`MetalBackend::set_batch_buffers`])
//! or the backend's ([`MetalBackend::trace_host`], for tests and tools).

use std::collections::HashMap;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::{
    MTLAccelerationStructure, MTLAccelerationStructureCommandEncoder,
    MTLAccelerationStructureGeometryDescriptor, MTLAccelerationStructureTriangleGeometryDescriptor,
    MTLAccelerationStructureUsage, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLIndexType,
    MTLInstanceAccelerationStructureDescriptor, MTLLibrary,
    MTLPrimitiveAccelerationStructureDescriptor, MTLResource, MTLResourceOptions, MTLResourceUsage,
    MTLSize,
};

use crate::abi::{GpuInstance, GpuTri, HitResult, INST_MASK, RayRequest};
use crate::backend::{Backend, BackendKind, Error, Timings};
use crate::math::Affine;
use crate::scene::{Dirty, GpuView};

type Device = Retained<ProtocolObject<dyn MTLDevice>>;
/// A Metal buffer.
pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Accel = Retained<ProtocolObject<dyn MTLAccelerationStructure>>;
type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;
type Kernel = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

const KERNEL: &str = "
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
struct Req { packed_float3 o; float tmin; packed_float3 d; float tmax; uint slot; uint flags; uint mask; uint pad; };
struct Res { float t; packed_float2 bary; uint prim; uint inst; uint user; uint material; uint pad; };
struct Tri { float4 v0; float4 e1; float4 e2; };
struct Inst { float4 w2o[3]; uint node_base; uint tri_base; uint flags; uint user; };
kernel void ph_rt_batch(device const Req* req [[buffer(0)]], device Res* res [[buffer(1)]],
                        constant uint& n [[buffer(2)]],
                        instance_acceleration_structure as [[buffer(3)]],
                        device const Tri* tris [[buffer(4)]], device const Inst* inst [[buffer(5)]],
                        device const uint4* attrs [[buffer(6)]],
                        uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    Req r = req[i];
    ray q(float3(r.o), float3(r.d), r.tmin, r.tmax);
    intersector<triangle_data, instancing> it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    it.accept_any_intersection((r.flags & 1u) != 0u);
    auto h = it.intersect(q, as, r.mask);
    Res o = { -1.0, packed_float2(0.0), 0u, 0u, 0u, 0u, 0u };
    if (h.type != intersection_type::none) {
        Inst in = inst[h.instance_id];
        uint prim = as_type<uint>(tris[in.tri_base + h.primitive_id].v0.w);
        o.t = h.distance;
        o.bary = packed_float2(h.triangle_barycentric_coord);
        o.prim = prim;
        o.inst = h.instance_id;
        o.user = in.user;
        o.material = attrs[in.tri_base + prim].x;
    }
    res[r.slot] = o;
}
";

/// The default instance descriptor (`MTLAccelerationStructureInstanceDescriptor`): object to
/// world as four packed columns, options, mask, function table offset, structure index.
#[repr(C)]
#[derive(Clone, Copy)]
struct InstanceDescriptor {
    columns: [[f32; 3]; 4],
    options: u32,
    mask: u32,
    function_table_offset: u32,
    structure: u32,
}

const _: () = assert!(size_of::<InstanceDescriptor>() == 64);

struct Blas {
    count: u32,
    accel: Accel,
    _verts: Buffer,
}

/// The Metal backend. See the module docs.
pub struct MetalBackend {
    device: Device,
    queue: Queue,
    kernel: Kernel,
    /// Bottom levels by their first triangle in the scene's triangle buffer.
    blas: HashMap<u32, Blas>,
    tlas: Option<Accel>,
    scratch: Option<Buffer>,
    descs: Option<Buffer>,
    /// Shared copies of the scene's triangles, attributes and instances (the kernel maps a
    /// hit back to the caller's triangle, user value and material through them).
    tris: Option<Buffer>,
    attrs: Option<Buffer>,
    instances: Option<Buffer>,
    req: Option<(Buffer, Buffer, u32)>,
    pending: Vec<(CommandBuffer, bool)>,
    gpu_s: [f64; 2],
}

fn shared(device: &Device, bytes: usize) -> Result<Buffer, Error> {
    device
        .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
        .ok_or_else(|| Error::Unavailable("Metal buffer".into()))
}

fn copy_bytes(dst: &Buffer, src: &[u8]) {
    let n = src.len().min(dst.length());
    // SAFETY: a shared buffer's contents are CPU-visible for `length` bytes; the GPU work that
    // read the old contents has finished (sync waits for the frame before).
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.contents().as_ptr().cast(), n) };
}

const fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: the core's plain repr(C) GPU records; every byte is initialised.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

/// Whether the system's default device can trace from compute kernels.
#[must_use]
pub fn supported() -> bool {
    objc2_metal::MTLCreateSystemDefaultDevice().is_some_and(|d| d.supportsRaytracing())
}

impl MetalBackend {
    /// The backend on `device`, or why not.
    ///
    /// # Errors
    /// [`Error::Unavailable`] when the device can't trace or the kernel doesn't compile.
    pub fn new(device: Device) -> Result<Self, Error> {
        let un = |s: &str| Error::Unavailable(s.into());
        if !device.supportsRaytracing() {
            return Err(un("no Metal ray tracing on this device"));
        }
        let queue = device.newCommandQueue().ok_or_else(|| un("Metal queue"))?;
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(KERNEL), None)
            .map_err(|e| Error::Unavailable(e.localizedDescription().to_string()))?;
        let f = lib
            .newFunctionWithName(&NSString::from_str("ph_rt_batch"))
            .ok_or_else(|| un("ph_rt_batch"))?;
        let kernel = device
            .newComputePipelineStateWithFunction_error(&f)
            .map_err(|e| Error::Unavailable(e.localizedDescription().to_string()))?;
        Ok(Self {
            device,
            queue,
            kernel,
            blas: HashMap::new(),
            tlas: None,
            scratch: None,
            descs: None,
            tris: None,
            attrs: None,
            instances: None,
            req: None,
            pending: Vec::new(),
            gpu_s: [0.0; 2],
        })
    }

    /// The system's default device.
    ///
    /// # Errors
    /// As [`MetalBackend::new`], or no device.
    pub fn system_default() -> Result<Self, Error> {
        let d = objc2_metal::MTLCreateSystemDefaultDevice()
            .ok_or_else(|| Error::Unavailable("no Metal device".into()))?;
        Self::new(d)
    }

    /// The renderer's request and result buffers (`cap` records each), traced by
    /// [`Backend::trace_batch`].
    pub fn set_batch_buffers(&mut self, req: Buffer, res: Buffer, cap: u32) {
        self.req = Some((req, res, cap));
    }

    fn wait(&mut self) {
        for (cb, build) in self.pending.drain(..) {
            cb.waitUntilCompleted();
            self.gpu_s[usize::from(!build)] += (cb.GPUEndTime() - cb.GPUStartTime()).max(0.0);
        }
    }

    fn scratch_for(&mut self, bytes: usize) -> Result<Buffer, Error> {
        if self.scratch.as_ref().is_none_or(|s| s.length() < bytes) {
            self.scratch = Some(
                self.device
                    .newBufferWithLength_options(
                        bytes + bytes / 4,
                        MTLResourceOptions::StorageModePrivate,
                    )
                    .ok_or_else(|| Error::Unavailable("Metal scratch".into()))?,
            );
        }
        self.scratch
            .clone()
            .ok_or_else(|| Error::Unavailable("Metal scratch".into()))
    }

    /// Builds one bottom level over `tris` (corners rebuilt from the core's edge form;
    /// degenerate and NaN entries become zero-area triangles, which Metal skips).
    fn build_blas(&mut self, cb: &CommandBuffer, tris: &[GpuTri]) -> Result<Blas, Error> {
        let mut v = Vec::with_capacity(tris.len() * 9);
        for t in tris {
            let p0 = [t.v0[0], t.v0[1], t.v0[2]];
            let ok = p0
                .iter()
                .chain(&t.e1[..3])
                .chain(&t.e2[..3])
                .all(|x| x.is_finite());
            for e in [
                [0.0; 3],
                [t.e1[0], t.e1[1], t.e1[2]],
                [t.e2[0], t.e2[1], t.e2[2]],
            ] {
                if ok {
                    v.extend([p0[0] + e[0], p0[1] + e[1], p0[2] + e[2]]);
                } else {
                    v.extend([0.0f32; 3]);
                }
            }
        }
        let verts = shared(&self.device, v.len() * 4)?;
        copy_bytes(&verts, bytes_of(&v));
        let g = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
        g.setVertexBuffer(Some(&verts));
        g.setVertexStride(12);
        g.setTriangleCount(tris.len());
        g.setOpaque(true);
        let geos: [Retained<MTLAccelerationStructureGeometryDescriptor>; 1] =
            [Retained::into_super(g)];
        let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
        desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&geos)));
        desc.setUsage(MTLAccelerationStructureUsage::Refit);
        let sizes = self.device.accelerationStructureSizesWithDescriptor(&desc);
        let accel = self
            .device
            .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
            .ok_or_else(|| Error::Unavailable("Metal structure".into()))?;
        let scratch = self.scratch_for(sizes.buildScratchBufferSize)?;
        let enc = cb
            .accelerationStructureCommandEncoder()
            .ok_or_else(|| Error::Unavailable("Metal encoder".into()))?;
        enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
            &accel, &desc, &scratch, 0,
        );
        enc.endEncoding();
        Ok(Blas {
            count: tris.len() as u32,
            accel,
            _verts: verts,
        })
    }

    /// Traces `rays` on the backend's own buffers and returns the results (by `slot`), waiting
    /// for the GPU: for tests and tools.
    ///
    /// # Errors
    /// [`Error::Unavailable`] on a Metal failure, [`Error::Invalid`] for a slot out of range.
    pub fn trace_host(&mut self, rays: &[RayRequest]) -> Result<Vec<HitResult>, Error> {
        if rays.iter().any(|r| r.slot as usize >= rays.len()) {
            return Err(Error::Invalid("slot past the batch".into()));
        }
        let req = shared(&self.device, size_of_val(rays))?;
        let res = shared(&self.device, rays.len() * size_of::<HitResult>())?;
        copy_bytes(&req, bytes_of(rays));
        let keep = self.req.take();
        self.set_batch_buffers(req, res.clone(), rays.len() as u32);
        let r = self.trace_batch(rays.len() as u32);
        self.wait();
        self.req = keep;
        r?;
        let mut out = vec![HitResult::default(); rays.len()];
        // SAFETY: the shared result buffer holds `rays.len()` records and the GPU is done.
        unsafe {
            std::ptr::copy_nonoverlapping(
                res.contents().as_ptr().cast::<HitResult>(),
                out.as_mut_ptr(),
                out.len(),
            );
        }
        Ok(out)
    }
}

impl Backend for MetalBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Metal
    }

    fn sync(&mut self, scene: &GpuView<'_>, dirty: &Dirty) -> Result<(), Error> {
        // The last frame's builds and traces read the buffers rewritten below.
        self.wait();
        let un = |s: &str| Error::Unavailable(s.into());
        let cb = self
            .queue
            .commandBuffer()
            .ok_or_else(|| un("Metal command buffer"))?;
        for r in &dirty.tris {
            // A new or moved mesh: its range replaces whatever bottom levels it overlaps.
            self.blas
                .retain(|&base, b| base + b.count <= r.start || base >= r.end);
            let tris = &scene.tris[r.start as usize..(r.end as usize).min(scene.tris.len())];
            if !tris.is_empty() {
                let b = self.build_blas(&cb, tris)?;
                self.blas.insert(r.start, b);
            }
        }
        let mut order: Vec<u32> = self.blas.keys().copied().collect();
        order.sort_unstable();
        let index: HashMap<u32, u32> = order
            .iter()
            .enumerate()
            .map(|(i, &b)| (b, i as u32))
            .collect();
        let descs: Vec<InstanceDescriptor> = scene
            .instances
            .iter()
            .map(|i: &GpuInstance| {
                // A singular transform (a flattened instance) can't be inverted: it never hits.
                let o2w = Affine(i.world_to_object).inverse();
                let m = o2w.map_or([[0.0; 4]; 3], |a| a.0);
                let k = index.get(&i.tri_base).copied().filter(|_| o2w.is_some());
                InstanceDescriptor {
                    columns: [0, 1, 2, 3].map(|c| [m[0][c], m[1][c], m[2][c]]),
                    options: 0,
                    // An instance of an empty mesh never hits.
                    mask: if k.is_some() { i.flags & INST_MASK } else { 0 },
                    function_table_offset: 0,
                    structure: k.unwrap_or(0),
                }
            })
            .collect();
        let grow = |b: &mut Option<Buffer>, bytes: usize, dev: &Device| -> Result<Buffer, Error> {
            if b.as_ref().is_none_or(|x| x.length() < bytes) {
                *b = Some(shared(dev, bytes + bytes / 4)?);
            }
            b.clone()
                .ok_or_else(|| Error::Unavailable("Metal buffer".into()))
        };
        let tris = grow(&mut self.tris, size_of_val(scene.tris), &self.device)?;
        let attrs = grow(&mut self.attrs, size_of_val(scene.attrs), &self.device)?;
        let insts = grow(
            &mut self.instances,
            size_of_val(scene.instances),
            &self.device,
        )?;
        let dbuf = grow(&mut self.descs, size_of_val(descs.as_slice()), &self.device)?;
        copy_bytes(&tris, bytes_of(scene.tris));
        copy_bytes(&attrs, bytes_of(scene.attrs));
        copy_bytes(&insts, bytes_of(scene.instances));
        copy_bytes(&dbuf, bytes_of(&descs));
        self.tlas = None;
        if !descs.is_empty() && !order.is_empty() {
            let list: Vec<Retained<ProtocolObject<dyn MTLAccelerationStructure>>> =
                order.iter().map(|b| self.blas[b].accel.clone()).collect();
            let desc = MTLInstanceAccelerationStructureDescriptor::descriptor();
            desc.setInstancedAccelerationStructures(Some(&NSArray::from_retained_slice(&list)));
            desc.setInstanceCount(descs.len());
            desc.setInstanceDescriptorBuffer(Some(&dbuf));
            desc.setUsage(MTLAccelerationStructureUsage::PreferFastBuild);
            let sizes = self.device.accelerationStructureSizesWithDescriptor(&desc);
            let accel = self
                .device
                .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
                .ok_or_else(|| un("Metal structure"))?;
            let scratch = self.scratch_for(sizes.buildScratchBufferSize)?;
            let enc = cb
                .accelerationStructureCommandEncoder()
                .ok_or_else(|| un("Metal encoder"))?;
            enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                &accel, &desc, &scratch, 0,
            );
            enc.endEncoding();
            self.tlas = Some(accel);
        }
        cb.commit();
        self.pending.push((cb, true));
        Ok(())
    }

    fn trace_batch(&mut self, rays: u32) -> Result<(), Error> {
        let un = |s: &str| Error::Unavailable(s.into());
        let (req, res, cap) = self.req.clone().ok_or_else(|| un("no batch buffers"))?;
        let n = rays.min(cap);
        let cb = self
            .queue
            .commandBuffer()
            .ok_or_else(|| un("Metal command buffer"))?;
        let enc = cb
            .computeCommandEncoder()
            .ok_or_else(|| un("Metal encoder"))?;
        enc.setComputePipelineState(&self.kernel);
        // SAFETY: indices and sizes match ph_rt_batch's arguments; `n` lives through the call.
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&req), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&res), 0, 1);
            enc.setBytes_length_atIndex(NonNull::from(&n).cast(), 4, 2);
            enc.setAccelerationStructure_atBufferIndex(self.tlas.as_deref(), 3);
            enc.setBuffer_offset_atIndex(self.tris.as_deref(), 0, 4);
            enc.setBuffer_offset_atIndex(self.instances.as_deref(), 0, 5);
            enc.setBuffer_offset_atIndex(self.attrs.as_deref(), 0, 6);
        }
        // The instance level reaches its bottom levels indirectly: make them resident.
        for b in self.blas.values() {
            enc.useResource_usage(ProtocolObject::from_ref(&*b.accel), MTLResourceUsage::Read);
        }
        if self.tlas.is_some() {
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: n as usize,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            );
        }
        enc.endEncoding();
        cb.commit();
        self.pending.push((cb, false));
        Ok(())
    }

    fn end_frame(&mut self) -> Option<Timings> {
        self.wait();
        let [b, t] = std::mem::take(&mut self.gpu_s);
        Some(Timings {
            build_ms: b * 1e3,
            trace_ms: t * 1e3,
            denoise_ms: 0.0,
        })
    }
}

/// One mesh whose positions are already on the GPU, for [`GpuMeshes::add`]: `triangles`
/// triangles of u32 indices at `index_offset` bytes into `indices`, indexing float3 positions
/// (12-byte stride) from `vertex_offset` bytes into `vertices`. `key` names the same mesh from
/// frame to frame; `tag` is the caller's (reported back by [`GpuMeshes::tags`]).
pub struct GpuMesh<'a> {
    /// The caller's identity for the mesh across frames.
    pub key: u64,
    /// Positions, three f32 each.
    pub vertices: &'a ProtocolObject<dyn MTLBuffer>,
    /// Byte offset of index 0's position.
    pub vertex_offset: usize,
    /// u32 triangle indices.
    pub indices: &'a ProtocolObject<dyn MTLBuffer>,
    /// Byte offset of the mesh's first index.
    pub index_offset: usize,
    /// Triangles (three indices each).
    pub triangles: u32,
    /// The caller can't tell this mesh from others under its key (the same mesh drawn in
    /// several places): it goes in the structure rebuilt every frame.
    pub volatile: bool,
    /// The caller's value for the mesh, for mapping hits back.
    pub tag: u32,
}

struct Geo {
    desc: Retained<MTLAccelerationStructureTriangleGeometryDescriptor>,
    triangles: u32,
    /// Consecutive frames it was added in, up to this one, and the last of them.
    streak: u32,
    seen: u64,
    volatile: bool,
    tag: u32,
}

#[derive(Default)]
struct Bucket {
    accel: Option<Accel>,
    size: usize,
    desc: Option<Retained<MTLPrimitiveAccelerationStructureDescriptor>>,
    /// The keys it was last built over, and their geometries, in order.
    members: Vec<u64>,
    geos: Vec<Retained<MTLAccelerationStructureTriangleGeometryDescriptor>>,
    triangles: u64,
    build_scratch: usize,
    refit_scratch: usize,
}

/// What the last [`GpuMeshes::encode`] did, for a log line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshStats {
    /// Meshes in the frame, and those in the structure rebuilt every frame.
    pub meshes: u32,
    pub volatile: u32,
    /// Bottom levels built from scratch, and their triangles.
    pub built: u32,
    pub built_triangles: u64,
    /// Bottom levels refitted, and their triangles.
    pub refitted: u32,
    pub refitted_triangles: u64,
    /// Meshes known (kept for meshes that may come back).
    pub cached: u32,
}

/// Instance descriptor buffers in flight: the CPU writes one per frame while up to this many
/// earlier frames' builds may still read theirs.
const DESC_RING: usize = 4;
/// Scratch for one encoder's worth of builds; a frame that needs more uses several encoders
/// in turn, reusing it (the encoders run one after another, ordered by Metal's tracking).
const SCRATCH_BUDGET: usize = 64 << 20;
const SCRATCH_ALIGN: usize = 256;

/// Two-level structures over geometry that is already on the GPU and moves every frame
/// (positions a renderer captured from its draws, in one shared space), kept cheap where Metal
/// is expensive: each build or refit command costs about 0.04 to 0.25 ms of GPU time on an M1
/// Pro whatever its size, so one bottom level per draw (about 850 a frame) costs more than
/// rebuilding everything. Instead a mesh seen in [`GpuMeshes::set_stable_after`] frames running
/// joins one of [`GpuMeshes::set_buckets`] bottom levels (by its key), as one geometry of it;
/// a bucket whose meshes are the same as last frame is refitted to their new positions, and
/// rebuilt when they change or every [`GpuMeshes::set_rebuild_every`] frames (staggered).
/// New and volatile meshes go in one more bottom level rebuilt every frame. One instance level
/// a frame (identity transforms) holds the buckets.
///
/// A refit only moves a bucket's boxes, and a bucket only holds meshes that keep their
/// identity, so meshes coming, going or trading places can't spoil the structure for long.
///
/// Per frame: [`GpuMeshes::add`] each mesh, then [`GpuMeshes::encode`] into a command buffer
/// that runs after the positions are written; tracing kernels bind [`GpuMeshes::tlas`] and
/// call [`GpuMeshes::use_resources`] on their encoder. A hit's instance and geometry index
/// map back to the mesh's tag through [`GpuMeshes::tags`].
pub struct GpuMeshes {
    device: Device,
    geos: HashMap<u64, Geo>,
    /// The bucket each stable mesh was last built into.
    home: HashMap<u64, usize>,
    zeros: Option<Buffer>,
    /// This frame's meshes (keys), in the order added.
    frame_list: Vec<u64>,
    buckets: Vec<Bucket>,
    /// The last encoded frame: its bottom levels (instance order), and per instance the
    /// offset of its first geometry's tag in `tags`.
    resident: Vec<Accel>,
    first_tag: Vec<u32>,
    tags: Vec<u32>,
    frame: u64,
    rebuild_every: u64,
    stable_after: u32,
    keep_frames: u64,
    descs: [Option<Buffer>; DESC_RING],
    ring: usize,
    tlas: Option<Accel>,
    tlas_size: usize,
    scratch: Option<Buffer>,
    stats: MeshStats,
}

pub mod world;

const fn mix(k: u64) -> u64 {
    (k ^ (k >> 31))
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .rotate_left(17)
}

impl GpuMeshes {
    /// An empty set: 16 buckets, meshes stable after 4 frames, buckets rebuilt at least
    /// every 16 frames, meshes kept 30 frames after their last use.
    #[must_use]
    pub fn new(device: Device) -> Self {
        let mut m = Self {
            device,
            geos: HashMap::new(),
            home: HashMap::new(),
            zeros: None,
            frame_list: Vec::new(),
            buckets: Vec::new(),
            resident: Vec::new(),
            first_tag: Vec::new(),
            tags: Vec::new(),
            frame: 0,
            rebuild_every: 16,
            stable_after: 4,
            keep_frames: 30,
            descs: Default::default(),
            ring: 0,
            tlas: None,
            tlas_size: 0,
            scratch: None,
            stats: MeshStats::default(),
        };
        m.set_buckets(16);
        m
    }

    /// Uses `n` buckets for stable meshes (at least 1); the next frame rebuilds them all.
    pub fn set_buckets(&mut self, n: u32) {
        self.buckets = (0..=n.max(1)).map(|_| Bucket::default()).collect();
    }

    /// Rebuilds each bucket at least every `n` frames (1: every frame, no refits; 0: only when
    /// its meshes change).
    pub const fn set_rebuild_every(&mut self, n: u32) {
        self.rebuild_every = if n == 0 { u64::MAX } else { n as u64 };
    }

    /// A mesh joins a bucket once added this many frames running (0 or 1: at once).
    pub const fn set_stable_after(&mut self, n: u32) {
        self.stable_after = n;
    }

    /// Keeps a mesh's entry this many frames after it was last added.
    pub const fn set_keep_frames(&mut self, n: u32) {
        self.keep_frames = n as u64;
    }

    /// Takes a mesh into this frame. A key added twice in one frame names two meshes.
    pub fn add(&mut self, mesh: &GpuMesh<'_>) {
        if mesh.triangles == 0 {
            return;
        }
        let frame = self.frame;
        let mut key = mesh.key;
        while self.geos.get(&key).is_some_and(|g| g.seen == frame + 1) {
            key = mix(key);
        }
        let fresh = self
            .geos
            .get(&key)
            .is_none_or(|g| g.triangles != mesh.triangles);
        if fresh {
            let desc = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
            desc.setVertexStride(12);
            desc.setIndexType(MTLIndexType::UInt32);
            desc.setTriangleCount(mesh.triangles as usize);
            desc.setOpaque(true);
            self.geos.insert(
                key,
                Geo {
                    desc,
                    triangles: mesh.triangles,
                    streak: 0,
                    seen: 0,
                    volatile: false,
                    tag: 0,
                },
            );
        }
        let Some(g) = self.geos.get_mut(&key) else {
            return;
        };
        // SAFETY: the caller's buffers hold the mesh at these offsets (its contract); Metal
        // reads them only when the encoded build or refit runs.
        unsafe {
            g.desc.setVertexBuffer(Some(mesh.vertices));
            g.desc.setVertexBufferOffset(mesh.vertex_offset);
            g.desc.setIndexBuffer(Some(mesh.indices));
            g.desc.setIndexBufferOffset(mesh.index_offset);
        }
        g.streak = if g.seen == frame { g.streak + 1 } else { 1 };
        g.seen = frame + 1;
        g.volatile = mesh.volatile;
        g.tag = mesh.tag;
        self.frame_list.push(key);
    }

    /// A buffer of at least `bytes` zero bytes (degenerate stand-in geometry).
    fn zeros(&mut self, bytes: usize) -> Result<Buffer, Error> {
        if self.zeros.as_ref().is_none_or(|z| z.length() < bytes) {
            let n = bytes.max(4096).next_power_of_two();
            let z = shared(&self.device, n)?;
            copy_bytes(&z, &vec![0u8; n]);
            self.zeros = Some(z);
        }
        self.zeros
            .clone()
            .ok_or_else(|| Error::Unavailable("Metal buffer".into()))
    }

    fn scratch(&mut self, bytes: usize) -> Result<Buffer, Error> {
        if self.scratch.as_ref().is_none_or(|s| s.length() < bytes) {
            self.scratch = self
                .device
                .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModePrivate);
        }
        self.scratch
            .clone()
            .ok_or_else(|| Error::Unavailable("Metal scratch".into()))
    }

    /// Encodes this frame's bottom-level builds and refits and its instance level into `cb`
    /// (no encoder open), drops meshes unused for long enough, and starts the next frame.
    /// With no meshes the frame has no structure ([`GpuMeshes::tlas`] is `None`).
    ///
    /// # Errors
    /// [`Error::Unavailable`] on a Metal allocation or encoder failure.
    pub fn encode(
        &mut self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<MeshStats, Error> {
        let un = |s: &str| Error::Unavailable(s.into());
        let list = std::mem::take(&mut self.frame_list);
        let k = self.buckets.len() - 1;
        let frame = self.frame;
        let mut stats = MeshStats {
            meshes: list.len() as u32,
            ..MeshStats::default()
        };
        // A bucket keeps its members until it is due: present ones refit to their new
        // positions, absent ones become degenerate (zero indices). Stable meshes not in a
        // bucket wait in the volatile level for their bucket's next rebuild.
        let due: Vec<bool> = (0..k)
            .map(|bi| {
                let b = &self.buckets[bi];
                b.desc.is_none()
                    || (self.rebuild_every != u64::MAX
                        && (frame + bi as u64).is_multiple_of(self.rebuild_every))
            })
            .collect();
        let mut present: Vec<Vec<u64>> = vec![Vec::new(); k];
        let mut joins: Vec<Vec<u64>> = vec![Vec::new(); k];
        let mut volatile = Vec::new();
        for &key in &list {
            let g = &self.geos[&key];
            if let Some(&bi) = self.home.get(&key)
                && self.buckets[bi]
                    .geos
                    .iter()
                    .any(|d| Retained::as_ptr(d) == Retained::as_ptr(&g.desc))
            {
                present[bi].push(key);
            } else if !g.volatile && g.streak >= self.stable_after {
                let bi = (mix(key) % k as u64) as usize;
                if due[bi] {
                    joins[bi].push(key);
                } else {
                    volatile.push(key);
                }
            } else {
                volatile.push(key);
            }
        }
        stats.volatile = volatile.len() as u32;
        let mut jobs: Vec<(usize, bool, usize)> = Vec::new();
        for bi in 0..=k {
            let rebuild =
                bi == k || due[bi] || present[bi].len() * 2 < self.buckets[bi].members.len();
            if !rebuild {
                if present[bi].is_empty() {
                    continue;
                }
                // Absent members' geometries read zeros: degenerate triangles.
                let mut here: Vec<u64> = present[bi].clone();
                here.sort_unstable();
                let b = &self.buckets[bi];
                let max = b
                    .geos
                    .iter()
                    .zip(&b.members)
                    .filter(|(_, key)| here.binary_search(key).is_err())
                    .map(|(d, _)| d.triangleCount())
                    .max();
                if let Some(t) = max {
                    let zeros = self.zeros(t * 12)?;
                    let b = &self.buckets[bi];
                    for (d, key) in b.geos.iter().zip(&b.members) {
                        if here.binary_search(key).is_err() {
                            // SAFETY: the zero buffer holds at least this many indices, all
                            // naming its first (zero) position.
                            unsafe {
                                d.setVertexBuffer(Some(&zeros));
                                d.setVertexBufferOffset(0);
                                d.setIndexBuffer(Some(&zeros));
                                d.setIndexBufferOffset(0);
                            }
                        }
                    }
                }
                let b = &self.buckets[bi];
                if b.accel.is_some() {
                    jobs.push((bi, false, b.refit_scratch.next_multiple_of(SCRATCH_ALIGN)));
                }
                continue;
            }
            let mut m = if bi == k {
                std::mem::take(&mut volatile)
            } else {
                let mut m = std::mem::take(&mut present[bi]);
                m.append(&mut joins[bi]);
                m
            };
            m.sort_unstable();
            let b = &mut self.buckets[bi];
            for key in b.members.drain(..) {
                if self.home.get(&key) == Some(&bi) {
                    self.home.remove(&key);
                }
            }
            b.geos.clear();
            if m.is_empty() {
                b.desc = None;
                continue;
            }
            for key in &m {
                if bi < k {
                    self.home.insert(*key, bi);
                }
                b.geos.push(self.geos[key].desc.clone());
            }
            let geos: Vec<Retained<MTLAccelerationStructureGeometryDescriptor>> = b
                .geos
                .iter()
                .map(|d| Retained::into_super(d.clone()))
                .collect();
            let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
            desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&geos)));
            desc.setUsage(if bi < k {
                MTLAccelerationStructureUsage::Refit
            } else {
                MTLAccelerationStructureUsage::PreferFastBuild
            });
            let sizes = self.device.accelerationStructureSizesWithDescriptor(&desc);
            if b.accel.is_none() || b.size < sizes.accelerationStructureSize {
                let size = sizes.accelerationStructureSize + sizes.accelerationStructureSize / 4;
                b.accel = self.device.newAccelerationStructureWithSize(size);
                b.size = if b.accel.is_some() { size } else { 0 };
            }
            b.desc = Some(desc);
            b.build_scratch = sizes.buildScratchBufferSize;
            b.refit_scratch = sizes.refitScratchBufferSize;
            b.triangles = m
                .iter()
                .map(|key| u64::from(self.geos[key].triangles))
                .sum();
            b.members = m;
            jobs.push((bi, true, b.build_scratch.next_multiple_of(SCRATCH_ALIGN)));
        }
        let biggest = jobs.iter().map(|j| j.2).max().unwrap_or(0);
        let total: usize = jobs.iter().map(|j| j.2).sum();
        let scratch = self.scratch(biggest.max(SCRATCH_BUDGET.min(total)))?;
        let mut i = 0;
        while i < jobs.len() {
            let enc = cb
                .accelerationStructureCommandEncoder()
                .ok_or_else(|| un("Metal encoder"))?;
            let mut off = 0;
            while i < jobs.len() {
                let (bi, rebuild, n) = jobs[i];
                if off > 0 && off + n > scratch.length() {
                    break;
                }
                let b = &self.buckets[bi];
                let (Some(accel), Some(desc)) = (b.accel.as_ref(), b.desc.as_ref()) else {
                    i += 1;
                    continue;
                };
                if rebuild {
                    enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                        accel, desc, &scratch, off,
                    );
                    stats.built += 1;
                    stats.built_triangles += b.triangles;
                } else {
                    // SAFETY: refits in place over the geometries it was built with (their
                    // triangle counts unchanged), with scratch of the reported refit size.
                    unsafe {
                        enc.refitAccelerationStructure_descriptor_destination_scratchBuffer_scratchBufferOffset(
                            accel, desc, None, Some(&scratch), off,
                        );
                    }
                    stats.refitted += 1;
                    stats.refitted_triangles += b.triangles;
                }
                off += n;
                i += 1;
            }
            enc.endEncoding();
        }
        let next = frame + 1;
        let keep = self.keep_frames;
        self.geos.retain(|_, g| g.seen + keep >= next);
        stats.cached = self.geos.len() as u32;
        self.resident.clear();
        self.first_tag.clear();
        self.tags.clear();
        for b in &self.buckets {
            if let (Some(a), Some(_)) = (b.accel.as_ref(), b.desc.as_ref())
                && !b.members.is_empty()
            {
                self.resident.push(a.clone());
                self.first_tag.push(self.tags.len() as u32);
                self.tags.extend(
                    b.members
                        .iter()
                        .map(|key| self.geos.get(key).map_or(0, |g| g.tag)),
                );
            }
        }
        self.frame = next;
        self.ring = (self.ring + 1) % DESC_RING;
        self.stats = stats;
        if self.resident.is_empty() {
            self.tlas = None;
            return Ok(stats);
        }
        let descs: Vec<InstanceDescriptor> = (0..self.resident.len() as u32)
            .map(|i| InstanceDescriptor {
                columns: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0; 3]],
                options: 0,
                mask: 0xff,
                function_table_offset: 0,
                structure: i,
            })
            .collect();
        let bytes = size_of_val(descs.as_slice());
        let slot = &mut self.descs[self.ring];
        if slot.as_ref().is_none_or(|b| b.length() < bytes) {
            *slot = Some(shared(&self.device, bytes + bytes / 4)?);
        }
        let dbuf = slot.clone().ok_or_else(|| un("Metal buffer"))?;
        copy_bytes(&dbuf, bytes_of(&descs));
        let desc = MTLInstanceAccelerationStructureDescriptor::descriptor();
        desc.setInstancedAccelerationStructures(Some(&NSArray::from_retained_slice(
            &self.resident,
        )));
        desc.setInstanceCount(descs.len());
        desc.setInstanceDescriptorBuffer(Some(&dbuf));
        desc.setUsage(MTLAccelerationStructureUsage::PreferFastBuild);
        let sizes = self.device.accelerationStructureSizesWithDescriptor(&desc);
        if self.tlas.is_none() || self.tlas_size < sizes.accelerationStructureSize {
            let size = sizes.accelerationStructureSize + sizes.accelerationStructureSize / 4;
            self.tlas = self.device.newAccelerationStructureWithSize(size);
            self.tlas_size = if self.tlas.is_some() { size } else { 0 };
        }
        let scratch = self.scratch(sizes.buildScratchBufferSize)?;
        let tlas = self.tlas.clone().ok_or_else(|| un("Metal structure"))?;
        let enc = cb
            .accelerationStructureCommandEncoder()
            .ok_or_else(|| un("Metal encoder"))?;
        enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
            &tlas, &desc, &scratch, 0,
        );
        enc.endEncoding();
        Ok(stats)
    }

    /// The last encoded frame's instance level (`None` with no meshes).
    #[must_use]
    pub fn tlas(&self) -> Option<&ProtocolObject<dyn MTLAccelerationStructure>> {
        self.tlas.as_deref()
    }

    /// The last encoded frame's mesh tags: per instance, the offset of its first geometry's
    /// tag; then the tags (a hit's tag is `tags[first[instance] + geometry]`).
    #[must_use]
    pub fn tags(&self) -> (&[u32], &[u32]) {
        (&self.first_tag, &self.tags)
    }

    /// Makes the last encoded frame's bottom levels resident for a compute encoder that traces
    /// [`GpuMeshes::tlas`] (the instance level reaches them indirectly).
    pub fn use_resources(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let ptrs: Vec<NonNull<ProtocolObject<dyn MTLResource>>> = self
            .resident
            .iter()
            .map(|a| NonNull::from(ProtocolObject::<dyn MTLResource>::from_ref(&**a)))
            .collect();
        if let Some(first) = NonNull::new(ptrs.as_ptr().cast_mut()) {
            // SAFETY: `ptrs` holds `len` live resources for the duration of the call.
            unsafe { enc.useResources_count_usage(first, ptrs.len(), MTLResourceUsage::Read) };
        }
    }

    /// The last [`GpuMeshes::encode`]'s counts.
    #[must_use]
    pub const fn stats(&self) -> MeshStats {
        self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::RAY_ANY_HIT;
    use crate::math::V3;
    use crate::scene::{Materials, MeshData, MeshFlags, MeshKind, Scene, Settings};
    use crate::trace::{Ray, any, closest};

    #[allow(
        clippy::suboptimal_flops,
        reason = "test geometry reads clearer as written"
    )]
    /// Metal agrees with the CPU reference on a two-level scene: instanced, rotated and
    /// scaled meshes, closest and any hits, masks, user values and materials, across a
    /// frame where one mesh deforms (its bottom level is rebuilt) and one is added.
    #[test]
    fn metal_agrees_with_the_cpu_reference() {
        if !supported() {
            eprintln!("no Metal ray tracing here: skipped");
            return;
        }
        let mut be = MetalBackend::system_default().unwrap();
        let mut s = Scene::new(Settings::default());
        let grid = |n: usize, z: f32| -> (Vec<V3>, Vec<u32>) {
            let mut p = Vec::new();
            let mut idx = Vec::new();
            for y in 0..=n {
                for x in 0..=n {
                    let (fx, fy) = (x as f32 / n as f32, y as f32 / n as f32);
                    p.push([fx - 0.5, fy - 0.5, z * (fx * 7.0).sin() * (fy * 5.0).cos()]);
                }
            }
            for y in 0..n {
                for x in 0..n {
                    let a = (y * (n + 1) + x) as u32;
                    let b = a + 1;
                    let c = a + (n + 1) as u32;
                    idx.extend([a, b, c + 1, a, c + 1, c]);
                }
            }
            (p, idx)
        };
        let (pa, ia) = grid(12, 0.2);
        let (pb, ib) = grid(5, 0.0);
        let mut rng = 0x1234_5678u32;
        let mut rnd = move || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            (rng as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        for frame in 0..3u32 {
            s.begin_frame();
            let mats: Vec<u32> = (0..ia.len() as u32 / 3).collect();
            let a = s.mesh(1, MeshKind::Deforming, MeshFlags::default(), || MeshData {
                positions: &pa,
                indices: Some(&ia),
                uvs: None,
                materials: Materials::PerTriangle(&mats),
            });
            if frame == 1 {
                let moved: Vec<V3> = pa.iter().map(|p| [p[0], p[1], p[2] * -2.0]).collect();
                s.update_positions(a, &moved);
            }
            let b = s.mesh(2, MeshKind::Static, MeshFlags::default(), || MeshData {
                positions: &pb,
                indices: Some(&ib),
                uvs: None,
                materials: Materials::One(9),
            });
            for k in 0..6 {
                let ang = k as f32 * 0.7;
                let (c, sn) = (ang.cos(), ang.sin());
                let sc = 0.5 + 0.2 * k as f32;
                let t = Affine([
                    [c * sc, 0.0, sn * sc, k as f32 * 0.8 - 2.0],
                    [0.0, sc, 0.0, 0.1 * k as f32],
                    [-sn * sc, 0.0, c * sc, 3.0],
                ]);
                s.add_instance(
                    if k % 2 == 0 { a } else { b },
                    t,
                    if k == 3 { 2 } else { 1 },
                    100 + k,
                );
            }
            if frame == 2 {
                let (pc, ic) = grid(3, 0.5);
                let m = s.mesh(3, MeshKind::Static, MeshFlags::default(), || MeshData {
                    positions: &pc,
                    indices: Some(&ic),
                    uvs: None,
                    materials: Materials::One(4),
                });
                s.add_instance(m, Affine::translation([0.0, 0.0, 2.0]), 1, 777);
            }
            s.end_frame();
            let dirty = s.take_dirty();
            let view = s.gpu();
            be.sync(&view, &dirty).unwrap();
            let mut rays = Vec::new();
            for i in 0..2000u32 {
                let o = [rnd() * 3.0, rnd() * 1.5, -1.0];
                let d = [rnd() * 0.4, rnd() * 0.3, 1.0];
                rays.push(RayRequest {
                    origin: o,
                    tmin: 0.0,
                    dir: d,
                    tmax: 100.0,
                    slot: i,
                    flags: if i % 3 == 0 { RAY_ANY_HIT } else { 0 },
                    mask: if i % 5 == 0 { 2 } else { 0xff },
                    pad: 0,
                });
            }
            let got = be.trace_host(&rays).unwrap();
            let mut hits = 0;
            for (r, g) in rays.iter().zip(&got) {
                let ray = Ray {
                    o: r.origin,
                    tmin: r.tmin,
                    d: r.dir,
                    tmax: r.tmax,
                };
                if r.flags & RAY_ANY_HIT != 0 {
                    assert_eq!(
                        g.t >= 0.0,
                        any(&view, &ray, r.mask),
                        "frame {frame} any {r:?}"
                    );
                    continue;
                }
                match closest(&view, &ray, r.mask) {
                    None => assert!(
                        g.t < 0.0,
                        "frame {frame}: Metal hit, CPU missed {r:?} {g:?} inst {:?}",
                        view.instances.get(g.instance as usize)
                    ),
                    Some(h) => {
                        hits += 1;
                        assert!(
                            (g.t - h.t).abs() < 1e-3 * h.t.max(1.0),
                            "frame {frame} t {} vs {}",
                            g.t,
                            h.t
                        );
                        // Ties between coincident triangles can resolve either way.
                        if (g.t - h.t).abs() < 1e-5 && g.instance == h.instance {
                            assert_eq!((g.prim, g.user, g.material), (h.prim, h.user, h.material));
                            assert!(
                                (g.bary[0] - h.u).abs() < 1e-3 && (g.bary[1] - h.v).abs() < 1e-3
                            );
                        }
                    }
                }
            }
            assert!(hits > 200, "frame {frame}: only {hits} hits");
            assert!(be.end_frame().is_some());
        }
    }

    /// Down rays at `xs` (from z = 1 to z = -1) through `GpuMeshes`' structure: which hit.
    const OCCLUDE: &str = "
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
kernel void occl(device const float* xs [[buffer(0)]], device uint* hit [[buffer(1)]],
                 raytracing::instance_acceleration_structure as [[buffer(2)]],
                 uint i [[thread_position_in_grid]])
{
    raytracing::ray q(float3(xs[i], 0.5, 1.0), float3(0, 0, -2), 0.0, 1.0);
    raytracing::intersector<raytracing::instancing> it;
    it.assume_geometry_type(raytracing::geometry_type::triangle);
    it.accept_any_intersection(true);
    hit[i] = it.intersect(q, as).type != raytracing::intersection_type::none ? 1u : 0u;
}
";

    /// Meshes whose positions move between frames on the GPU follow them through refits and
    /// rebuilds; a mesh that is not added is gone; a key added twice is two meshes.
    #[test]
    fn gpu_meshes_follow_moving_positions() {
        if !supported() {
            eprintln!("no Metal ray tracing here: skipped");
            return;
        }
        let device = objc2_metal::MTLCreateSystemDefaultDevice().unwrap();
        let queue = device.newCommandQueue().unwrap();
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(OCCLUDE), None)
            .unwrap();
        let f = lib
            .newFunctionWithName(&NSString::from_str("occl"))
            .unwrap();
        let kernel = device
            .newComputePipelineStateWithFunction_error(&f)
            .unwrap();
        let verts = shared(&device, 8 * 12).unwrap();
        // Two quads (two triangles each) over vertices 0..4 and 4..8.
        let idx: [u32; 12] = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
        let ibuf = shared(&device, 48).unwrap();
        copy_bytes(&ibuf, bytes_of(&idx));
        let xs: Vec<f32> = (0..8).map(|i| i as f32 + 0.5).collect();
        let xbuf = shared(&device, 32).unwrap();
        copy_bytes(&xbuf, bytes_of(&xs));
        let hits = shared(&device, 32).unwrap();
        // A unit quad at z = 0 over [x0, x0 + 1] x [0, 1].
        let quad = |x0: f32| -> [f32; 12] {
            [
                x0,
                0.0,
                0.0,
                x0 + 1.0,
                0.0,
                0.0,
                x0 + 1.0,
                1.0,
                0.0,
                x0,
                1.0,
                0.0,
            ]
        };
        for every in [8, 1] {
            let mut m = GpuMeshes::new(device.clone());
            m.set_rebuild_every(every);
            m.set_keep_frames(1);
            m.set_stable_after(1);
            // (first quad's x, second quad's x or none, the same key for both)
            let frames: [(f32, Option<f32>, bool); 5] = [
                (0.0, Some(3.0), false),
                (1.0, Some(4.0), false),
                (2.0, None, false),
                (5.0, Some(6.0), true),
                (7.0, None, true),
            ];
            for (n, &(a, b, same)) in frames.iter().enumerate() {
                let mut v = quad(a).to_vec();
                v.extend(quad(b.unwrap_or(-10.0)));
                copy_bytes(&verts, bytes_of(&v));
                let mesh = |key, first: usize| GpuMesh {
                    key,
                    vertices: &verts,
                    vertex_offset: 0,
                    indices: &ibuf,
                    index_offset: first * 4,
                    triangles: 2,
                    volatile: false,
                    tag: 0,
                };
                m.add(&mesh(1, 0));
                if b.is_some() {
                    m.add(&mesh(if same { 1 } else { 2 }, 6));
                }
                let cb = queue.commandBuffer().unwrap();
                let st = m.encode(&cb).unwrap();
                assert_eq!(st.meshes, 1 + u32::from(b.is_some()));
                let enc = cb.computeCommandEncoder().unwrap();
                enc.setComputePipelineState(&kernel);
                // SAFETY: indices match the kernel's arguments.
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&xbuf), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&hits), 0, 1);
                    enc.setAccelerationStructure_atBufferIndex(m.tlas(), 2);
                }
                m.use_resources(&enc);
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: 8,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 8,
                        height: 1,
                        depth: 1,
                    },
                );
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                let mut got = [0u32; 8];
                // SAFETY: eight u32s, the GPU is done.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        hits.contents().as_ptr().cast::<u32>(),
                        got.as_mut_ptr(),
                        8,
                    );
                }
                let want: Vec<u32> = (0..8)
                    .map(|i| u32::from(i == a as u32 || b.map(|b| b as u32) == Some(i)))
                    .collect();
                assert_eq!(
                    got.to_vec(),
                    want,
                    "rebuild every {every}, frame {n}: {st:?}"
                );
                if every == 1 {
                    assert_eq!(st.refitted, 0);
                } else if n == 1 {
                    assert!(st.refitted >= 1, "{st:?}");
                }
            }
        }
    }

    /// GPU time of `GpuMeshes` frames: `PH_MESHES` meshes of `PH_TRIS` triangles each, built,
    /// then refitted (`cargo test --release --features metal gpu_meshes_cost -- --ignored`).
    #[test]
    #[ignore = "a measurement"]
    #[allow(
        clippy::suboptimal_flops,
        reason = "test geometry reads clearer as written"
    )]
    fn gpu_meshes_cost() {
        if !supported() {
            return;
        }
        let env = |k: &str, d: usize| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let (meshes, tris) = (env("PH_MESHES", 850), env("PH_TRIS", 210));
        let device = objc2_metal::MTLCreateSystemDefaultDevice().unwrap();
        let queue = device.newCommandQueue().unwrap();
        let mut v = Vec::with_capacity(meshes * tris * 9);
        for m in 0..meshes {
            for t in 0..tris {
                let (x, y) = (
                    (m % 30) as f32 * 3.0 + (t % 15) as f32 * 0.2,
                    (m / 30) as f32 * 3.0 + (t / 15) as f32 * 0.2,
                );
                v.extend([x, y, 0.0, x + 0.2, y, 0.1, x, y + 0.2, 0.05]);
            }
        }
        let idx: Vec<u32> = (0..(meshes * tris * 3) as u32).collect();
        let vb = shared(&device, v.len() * 4).unwrap();
        copy_bytes(&vb, bytes_of(&v));
        let ib = shared(&device, idx.len() * 4).unwrap();
        copy_bytes(&ib, bytes_of(&idx));
        for every in [8u32, 1, 0] {
            let mut m = GpuMeshes::new(device.clone());
            m.set_rebuild_every(every);
            let mut times = Vec::new();
            for _ in 0..12 {
                for k in 0..meshes {
                    m.add(&GpuMesh {
                        key: k as u64,
                        vertices: &vb,
                        vertex_offset: 0,
                        indices: &ib,
                        index_offset: k * tris * 12,
                        triangles: tris as u32,
                        volatile: false,
                        tag: 0,
                    });
                }
                let cb = queue.commandBuffer().unwrap();
                let st = m.encode(&cb).unwrap();
                cb.commit();
                cb.waitUntilCompleted();
                times.push((
                    (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3,
                    st.built,
                    st.refitted,
                ));
            }
            eprintln!("rebuild every {every}: {meshes} meshes x {tris}: {times:.3?}");
        }
        // One structure over everything, for scale.
        let mut m = GpuMeshes::new(device.clone());
        m.set_rebuild_every(1);
        let mut t1 = Vec::new();
        for _ in 0..5 {
            m.add(&GpuMesh {
                key: 1,
                vertices: &vb,
                vertex_offset: 0,
                indices: &ib,
                index_offset: 0,
                triangles: (meshes * tris) as u32,
                volatile: false,
                tag: 0,
            });
            let cb = queue.commandBuffer().unwrap();
            m.encode(&cb).unwrap();
            cb.commit();
            cb.waitUntilCompleted();
            t1.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1e3);
        }
        eprintln!(
            "one structure of {} triangles, rebuilt: {t1:.3?} ms",
            meshes * tris
        );
    }
}
