//! World-space structures on Metal: the GPU half of [`crate::world`]. The shared
//! [`Planner`] decides, each frame, which captured draws are kept (a bottom level of their
//! own, in object space or world space), share a level with their copies, or go in the
//! per-frame levels; this file measures the draws, builds what the plan asks for, places the
//! per-frame draws, and builds the instance level with each instance's transform worked out on
//! the GPU (the trace space's transform times the draw's model matrix, or for a copy of a
//! shared level the affine map its own positions take from the level's reference record).

use std::ptr::NonNull;

use objc2::Message;
use objc2::rc::Retained;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::{
    MTLAccelerationStructureCommandEncoder, MTLAccelerationStructureGeometryDescriptor,
    MTLAccelerationStructureTriangleGeometryDescriptor, MTLAccelerationStructureUsage, MTLBuffer,
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLDevice, MTLIndexType, MTLInstanceAccelerationStructureDescriptor, MTLLibrary,
    MTLPrimitiveAccelerationStructureDescriptor, MTLResource, MTLResourceOptions, MTLResourceUsage,
    MTLSize,
};

use super::{
    Accel, Buffer, CommandBuffer, Device, Error, InstanceDescriptor, Kernel, ProtocolObject,
    SCRATCH_ALIGN, bytes_of, copy_bytes, shared,
};
pub use crate::world::{ARENA_BIT, MATRIX_BYTES, NO_SLOT, WorldStats};
use crate::world::{
    ARENA_IDXS, ARENA_VERTS, Build, MAX_REFS, PlanDraw, Planner, REF_BYTES, STAT_FLOATS,
};

const KERNELS: &str = "
#include <metal_stdlib>
using namespace metal;
// Per draw (first vertex, index count, model slot, first index): min, max and mean of the
// finite positions its indices name (a draw's range can hold vertices it doesn't draw, which
// the capture never writes), in object space and then in world space (through its model
// matrix).
kernel void ph_wm_stats(device const packed_float3* v [[buffer(0)]],
                        device const uint4* draws [[buffer(1)]],
                        device float* out [[buffer(2)]],
                        device const float* mats [[buffer(3)]],
                        device const uint* idx [[buffer(4)]],
                        uint g [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]]) {
    threadgroup float3 mn[2][64]; threadgroup float3 mx[2][64]; threadgroup float4 sm[2][64];
    uint4 d = draws[g];
    float3 c0 = float3(1, 0, 0), c1 = float3(0, 1, 0), c2 = float3(0, 0, 1), c3 = float3(0);
    if (d.z != 0xffffffffu) {
        device const float* m = mats + d.z * 12u;
        c0 = float3(m[0], m[1], m[2]); c1 = float3(m[3], m[4], m[5]);
        c2 = float3(m[6], m[7], m[8]); c3 = float3(m[9], m[10], m[11]);
    }
    float3 a[2] = { float3(INFINITY), float3(INFINITY) }, b[2] = { float3(-INFINITY), float3(-INFINITY) };
    float4 s[2] = { float4(0.0), float4(0.0) };
    for (uint i = t; i < d.y; i += 64u) {
        float3 p = float3(v[d.x + idx[d.w + i]]);
        float3 w = c0 * p.x + c1 * p.y + c2 * p.z + c3;
        if (all(isfinite(p)) && all(isfinite(w))) {
            a[0] = min(a[0], p); b[0] = max(b[0], p); s[0] += float4(p, 1.0);
            a[1] = min(a[1], w); b[1] = max(b[1], w); s[1] += float4(w, 1.0);
        }
    }
    for (uint j = 0u; j < 2u; j++) { mn[j][t] = a[j]; mx[j][t] = b[j]; sm[j][t] = s[j]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 32u; k > 0u; k >>= 1) {
        if (t < k) {
            for (uint j = 0u; j < 2u; j++) {
                mn[j][t] = min(mn[j][t], mn[j][t + k]); mx[j][t] = max(mx[j][t], mx[j][t + k]); sm[j][t] += sm[j][t + k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u) {
        for (uint j = 0u; j < 2u; j++) {
            device float* o = out + g * 18u + j * 9u;
            float3 c = sm[j][0].w > 0.0 ? sm[j][0].xyz / sm[j][0].w : float3(0.0);
            o[0] = mn[j][0].x; o[1] = mn[j][0].y; o[2] = mn[j][0].z;
            o[3] = mx[j][0].x; o[4] = mx[j][0].y; o[5] = mx[j][0].z;
            o[6] = c.x; o[7] = c.y; o[8] = c.z;
        }
    }
}
// Per draw (first vertex, count, model slot, first placed vertex): its vertices through its
// model matrix (identity for NO_SLOT) into the placed buffer.
kernel void ph_wm_place(device const packed_float3* v [[buffer(0)]], device const uint4* draws [[buffer(1)]],
                        device packed_float3* out [[buffer(2)]], device const float* mats [[buffer(3)]],
                        uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    uint4 d = draws[g];
    float3 c0 = float3(1, 0, 0), c1 = float3(0, 1, 0), c2 = float3(0, 0, 1), c3 = float3(0);
    if (d.z != 0xffffffffu) {
        device const float* m = mats + d.z * 12u;
        c0 = float3(m[0], m[1], m[2]); c1 = float3(m[3], m[4], m[5]);
        c2 = float3(m[6], m[7], m[8]); c3 = float3(m[9], m[10], m[11]);
    }
    for (uint i = t; i < d.y; i += 64u) {
        float3 p = float3(v[d.x + i]);
        out[d.w + i] = packed_float3(c0 * p.x + c1 * p.y + c2 * p.z + c3);
    }
}
// Per draw (first index, count, first arena index): its indices into the arena.
kernel void ph_wm_copy_idx(device const uint* idx [[buffer(0)]], device const uint4* draws [[buffer(1)]],
                           device uint* out [[buffer(2)]],
                           uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    uint4 d = draws[g];
    for (uint i = t; i < d.y; i += 64u) out[d.z + i] = idx[d.x + i];
}
// Instance i's transform: the frame's (three float4 rows) times its draw's model matrix (four
// float3 columns at its slot; identity for NO_SLOT), into its 64-byte descriptor. An instance
// of a mesh's shared bottom level (its reference record not NO_SLOT) instead takes the affine
// map that carries the record's four positions onto this copy's (gathered by ph_wm_gather):
// exact for a rigid, uniformly scaled copy; a copy the fourth position disagrees with (not one
// rigid mesh after all) is masked out and its record marked failed for the CPU.
struct PhRef { uint4 idx; float4 p[4]; };
kernel void ph_wm_xform(device const float4* rows [[buffer(0)]], device const float* mats [[buffer(1)]],
                        device const uint2* slots [[buffer(2)]], device float* d [[buffer(3)]],
                        constant uint& n [[buffer(4)]], device const PhRef* refs [[buffer(5)]],
                        device const float4* q [[buffer(6)]], device uint* fails [[buffer(7)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float3 c[4] = { float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1), float3(0, 0, 0) };
    uint2 s = slots[i];
    device float* o = d + i * 16u;
    if (s.y != 0xffffffffu) {
        PhRef R = refs[s.y];
        float3 p0 = R.p[0].xyz, p3 = R.p[3].xyz;
        float3 q0 = q[i * 4u].xyz, q3 = q[i * 4u + 3u].xyz;
        float3 e1 = R.p[1].xyz - p0, e2 = R.p[2].xyz - p0;
        float3 f1 = q[i * 4u + 1u].xyz - q0, f2 = q[i * 4u + 2u].xyz - q0;
        float3 x = cross(e1, e2), y = cross(f1, f2);
        bool flat = !(length(x) > 1e-6 * length_squared(e1));
        // The normals scaled by the square root of their length scale like the edges.
        float3 e3 = x * rsqrt(max(length(x), 1e-30)), f3 = y * rsqrt(max(length(y), 1e-30));
        float det = dot(e1, cross(e2, e3));
        float3 r0 = cross(e2, e3) / det, r1 = cross(e3, e1) / det, r2 = cross(e1, e2) / det;
        for (uint k = 0u; k < 3u; k++) c[k] = f1 * r0[k] + f2 * r1[k] + f3 * r2[k];
        c[3] = q0 - (c[0] * p0.x + c[1] * p0.y + c[2] * p0.z);
        float err = length(c[0] * p3.x + c[1] * p3.y + c[2] * p3.z + c[3] - q3);
        float tol = 2e-3 * (length(f1) + 0.1 * max(length(q0), length(q3)) + 1.0);
        bool seen = all(isfinite(q0)) && all(isfinite(q3)) && all(isfinite(f1)) && all(isfinite(f2));
        bool ok = seen && !flat && err <= tol && all(isfinite(c[0] + c[1] + c[2] + c[3]));
        // An unwritten copy (no positions this frame) is only left out; a wrong one fails.
        if (seen && !ok) fails[s.y] = 1u;
        ((device uint*)o)[13] = ok ? 0xffu : 0u;
        if (!ok) for (uint k = 0u; k < 4u; k++) c[k] = float3(0.0);
    } else if (s.x != 0xffffffffu) {
        device const float* m = mats + s.x * 12u;
        for (uint k = 0u; k < 4u; k++) c[k] = float3(m[k * 3u], m[k * 3u + 1u], m[k * 3u + 2u]);
    }
    for (uint k = 0u; k < 4u; k++) {
        for (uint r = 0u; r < 3u; r++) {
            o[k * 3u + r] = dot(rows[r].xyz, c[k]) + (k == 3u ? rows[r].w : 0.0);
        }
    }
}
// Vertex `li` of a draw through its model matrix (columns c0..c3).
float3 ph_wm_at(device const packed_float3* v, uint li, float3 c0, float3 c1, float3 c2, float3 c3) {
    float3 p = float3(v[li]);
    return c0 * p.x + c1 * p.y + c2 * p.z + c3;
}
void ph_wm_cols(device const float* mats, uint s, thread float3& c0, thread float3& c1,
                thread float3& c2, thread float3& c3) {
    c0 = float3(1, 0, 0); c1 = float3(0, 1, 0); c2 = float3(0, 0, 1); c3 = float3(0);
    if (s != 0xffffffffu) {
        device const float* m = mats + s * 12u;
        c0 = float3(m[0], m[1], m[2]); c1 = float3(m[3], m[4], m[5]);
        c2 = float3(m[6], m[7], m[8]); c3 = float3(m[9], m[10], m[11]);
    }
}
// The vertex (of those the draw's indices name) with the largest score in the threadgroup.
uint ph_wm_best(float score, uint li, threadgroup float* bv, threadgroup uint* bi, uint t) {
    bv[t] = score; bi[t] = li;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 32u; k > 0u; k >>= 1) {
        if (t < k && bv[t + k] > bv[t]) { bv[t] = bv[t + k]; bi[t] = bi[t + k]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint r = bi[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}
// A shared bottom level's reference record (one threadgroup of 64, for the draw it is built
// from: first vertex, index count, model slot, first index): four well-spread vertices, by
// their place in the draw, and their positions as built. The first drawn vertex, the one
// farthest from it, the one farthest from their line, the one farthest from their plane.
kernel void ph_wm_anchor(device const packed_float3* v [[buffer(0)]], constant uint4& d [[buffer(1)]],
                         device const float* mats [[buffer(2)]], device const uint* idx [[buffer(3)]],
                         device PhRef* refs [[buffer(4)]], constant uint& r [[buffer(5)]],
                         uint t [[thread_index_in_threadgroup]]) {
    threadgroup float bv[64]; threadgroup uint bi[64];
    float3 c0, c1, c2, c3;
    ph_wm_cols(mats, d.z, c0, c1, c2, c3);
    device const packed_float3* vd = v + d.x;
    uint first = 0xffffffffu;
    for (uint i = t; i < d.y && first == 0xffffffffu; i += 64u) {
        if (all(isfinite(ph_wm_at(vd, idx[d.w + i], c0, c1, c2, c3)))) first = i;
    }
    uint fi = ph_wm_best(first == 0xffffffffu ? -INFINITY : -float(first), first, bv, bi, t);
    uint ia = fi == 0xffffffffu ? 0u : idx[d.w + fi];
    float3 a = ph_wm_at(vd, ia, c0, c1, c2, c3);
    float s = -1.0; uint li = ia;
    for (uint i = t; i < d.y; i += 64u) {
        uint j = idx[d.w + i]; float3 p = ph_wm_at(vd, j, c0, c1, c2, c3);
        float k = distance_squared(p, a);
        if (all(isfinite(p)) && k > s) { s = k; li = j; }
    }
    uint ib = ph_wm_best(s, li, bv, bi, t);
    float3 b = ph_wm_at(vd, ib, c0, c1, c2, c3);
    s = -1.0; li = ia;
    for (uint i = t; i < d.y; i += 64u) {
        uint j = idx[d.w + i]; float3 p = ph_wm_at(vd, j, c0, c1, c2, c3);
        float k = length_squared(cross(b - a, p - a));
        if (all(isfinite(p)) && k > s) { s = k; li = j; }
    }
    uint ic = ph_wm_best(s, li, bv, bi, t);
    float3 c = ph_wm_at(vd, ic, c0, c1, c2, c3);
    float3 nrm = cross(b - a, c - a);
    s = -1.0; li = ia;
    for (uint i = t; i < d.y; i += 64u) {
        uint j = idx[d.w + i]; float3 p = ph_wm_at(vd, j, c0, c1, c2, c3);
        float k = abs(dot(nrm, p - a));
        if (all(isfinite(p)) && k > s) { s = k; li = j; }
    }
    uint id = ph_wm_best(s, li, bv, bi, t);
    if (t == 0u) {
        refs[r].idx = uint4(ia, ib, ic, id);
        refs[r].p[0] = float4(a, 1.0); refs[r].p[1] = float4(b, 1.0); refs[r].p[2] = float4(c, 1.0);
        refs[r].p[3] = float4(ph_wm_at(vd, id, c0, c1, c2, c3), 1.0);
    }
}
// Per instance of a shared bottom level (first vertex, model slot, reference record, instance):
// this copy's positions of its record's four vertices, through its model matrix.
kernel void ph_wm_gather(device const packed_float3* v [[buffer(0)]], device const uint4* tab [[buffer(1)]],
                         device const float* mats [[buffer(2)]], device const PhRef* refs [[buffer(3)]],
                         device float4* q [[buffer(4)]], constant uint& n [[buffer(5)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint4 e = tab[i];
    float3 c0, c1, c2, c3;
    ph_wm_cols(mats, e.y, c0, c1, c2, c3);
    uint4 ix = refs[e.z].idx;
    for (uint k = 0u; k < 4u; k++) q[e.w * 4u + k] = float4(ph_wm_at(v + e.x, ix[k], c0, c1, c2, c3), 1.0);
}
";

/// One captured draw for [`WorldMeshes::add`]: `vertex_count` float3 object-space positions
/// (12-byte stride) at `vertex_offset` bytes into `vertices`, `triangles` triangles of u32
/// indices local to them at `index_offset` bytes into `indices`, and its model matrix at
/// `slot` of the matrices ([`WorldMeshes::set_matrices`]).
pub struct WorldDraw<'a> {
    /// The draw's identity across frames (for copies of one mesh, each copy's own).
    pub key: u64,
    /// The mesh's identity whatever the copy: copies share one bottom level, each placed by
    /// the affine map its own positions take from it.
    pub group: u64,
    pub vertices: &'a ProtocolObject<dyn MTLBuffer>,
    pub vertex_offset: usize,
    pub vertex_count: u32,
    pub indices: &'a ProtocolObject<dyn MTLBuffer>,
    pub index_offset: usize,
    pub triangles: u32,
    pub slot: u32,
    /// Never keep it.
    pub volatile: bool,
    /// The draw's material for hits on it: its albedo as RGBA8 (R in the low byte), A nonzero
    /// when known (0: unknown, the tracer's own stand-in).
    pub material: u32,
}

struct Pending {
    cb: CommandBuffer,
    keys: Vec<(u64, u32)>,
    out: Buffer,
}

struct FrameDraw {
    plan: PlanDraw,
    vertices: Buffer,
    indices: Buffer,
}

/// See the module docs.
pub struct WorldMeshes {
    device: Device,
    stats_kernel: Kernel,
    xform_kernel: Kernel,
    place_kernel: Kernel,
    anchor_kernel: Kernel,
    gather_kernel: Kernel,
    copy_idx_kernel: Kernel,
    plan: Planner<Accel>,
    /// The reference records and failure flags (by record), and the gathered positions.
    refs: Buffer,
    fails: Buffer,
    gathered: Option<Buffer>,
    placed: Option<Buffer>,
    nan: Option<Buffer>,
    matrices: Option<(Buffer, usize)>,
    pending: Vec<Pending>,
    frame_draws: Vec<FrameDraw>,
    /// The deforming level and the level for the frame's other per-frame draws.
    volatile: Option<(Accel, usize)>,
    fresh: Option<(Accel, usize)>,
    zeros: Option<Buffer>,
    tlas: Option<(Accel, usize)>,
    resident: Vec<Accel>,
    ring: usize,
    descs: [Option<Buffer>; 4],
    slots: [Option<Buffer>; 4],
    scratch: Option<Buffer>,
    /// The arena (vertices, indices).
    arena: Option<(Buffer, Buffer)>,
}

fn kernel(
    device: &Device,
    lib: &ProtocolObject<dyn MTLLibrary>,
    name: &str,
) -> Result<Kernel, Error> {
    let f = lib
        .newFunctionWithName(&NSString::from_str(name))
        .ok_or_else(|| Error::Unavailable(name.into()))?;
    device
        .newComputePipelineStateWithFunction_error(&f)
        .map_err(|e| Error::Unavailable(e.localizedDescription().to_string()))
}

fn triangle_geometry(
    vertices: &ProtocolObject<dyn MTLBuffer>,
    vertex_offset: usize,
    indices: &ProtocolObject<dyn MTLBuffer>,
    index_offset: usize,
    triangles: u32,
) -> Retained<MTLAccelerationStructureTriangleGeometryDescriptor> {
    let g = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
    g.setVertexStride(12);
    g.setIndexType(MTLIndexType::UInt32);
    g.setTriangleCount(triangles as usize);
    g.setOpaque(true);
    // SAFETY: the caller's draw, alive until the frame's work has run.
    unsafe {
        g.setVertexBuffer(Some(vertices));
        g.setVertexBufferOffset(vertex_offset);
        g.setIndexBuffer(Some(indices));
        g.setIndexBufferOffset(index_offset);
    }
    g
}

/// Draw `d`'s geometry, through the model matrix at `model` of the frame's matrices.
fn draw_geometry(
    d: &FrameDraw,
    model: Option<u32>,
    mats: &Buffer,
    mats_off: usize,
) -> Retained<MTLAccelerationStructureTriangleGeometryDescriptor> {
    let g = triangle_geometry(
        &d.vertices,
        d.plan.vertex_first as usize * 12,
        &d.indices,
        d.plan.index_first as usize * 4,
        d.plan.triangles,
    );
    if let Some(s) = model {
        // SAFETY: the matrices buffer holds this slot's matrix.
        unsafe {
            g.setTransformationMatrixBuffer(Some(mats));
            g.setTransformationMatrixBufferOffset(
                mats_off + MATRIX_BYTES + s as usize * MATRIX_BYTES,
            );
        }
    }
    g
}

/// A new structure for `desc` and its build's scratch size.
fn accel_for(
    device: &Device,
    desc: &MTLPrimitiveAccelerationStructureDescriptor,
) -> Result<(Accel, usize), Error> {
    let sizes = device.accelerationStructureSizesWithDescriptor(desc);
    let a = device
        .newAccelerationStructureWithSize(sizes.accelerationStructureSize)
        .ok_or_else(|| Error::Unavailable("Metal structure".into()))?;
    Ok((a, sizes.buildScratchBufferSize))
}

const ONE: MTLSize = MTLSize {
    width: 1,
    height: 1,
    depth: 1,
};
const GROUP: MTLSize = MTLSize {
    width: 64,
    height: 1,
    depth: 1,
};

const fn line(n: usize) -> MTLSize {
    MTLSize {
        width: n,
        height: 1,
        depth: 1,
    }
}

impl WorldMeshes {
    /// An empty set on `device`.
    ///
    /// # Errors
    /// [`Error::Unavailable`] when its kernels don't compile.
    pub fn new(device: Device) -> Result<Self, Error> {
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(KERNELS), None)
            .map_err(|e| Error::Unavailable(e.localizedDescription().to_string()))?;
        let refs = shared(&device, MAX_REFS as usize * REF_BYTES)?;
        let fails = shared(&device, MAX_REFS as usize * 4)?;
        Ok(Self {
            stats_kernel: kernel(&device, &lib, "ph_wm_stats")?,
            xform_kernel: kernel(&device, &lib, "ph_wm_xform")?,
            place_kernel: kernel(&device, &lib, "ph_wm_place")?,
            anchor_kernel: kernel(&device, &lib, "ph_wm_anchor")?,
            gather_kernel: kernel(&device, &lib, "ph_wm_gather")?,
            copy_idx_kernel: kernel(&device, &lib, "ph_wm_copy_idx")?,
            device,
            plan: Planner::new(),
            refs,
            fails,
            gathered: None,
            placed: None,
            nan: None,
            matrices: None,
            pending: Vec::new(),
            frame_draws: Vec::new(),
            volatile: None,
            fresh: None,
            zeros: None,
            tlas: None,
            resident: Vec::new(),
            ring: 0,
            descs: Default::default(),
            slots: Default::default(),
            scratch: None,
            arena: None,
        })
    }

    /// A kept mesh's place in the arena (first vertex, first index), when it has one: its
    /// draws can then skip their capture and go in through [`WorldMeshes::add_uncaptured`].
    #[must_use]
    pub fn arena_of(&self, key: u64) -> Option<[u32; 2]> {
        self.plan.arena_of(key)
    }

    /// The arena (vertices as packed float3, indices as u32), for hits whose record carries
    /// [`ARENA_BIT`].
    #[must_use]
    pub fn arena(&self) -> Option<(&Buffer, &Buffer)> {
        self.arena.as_ref().map(|(v, i)| (v, i))
    }

    /// Takes a draw of a mesh with an arena place ([`WorldMeshes::arena_of`]) that wasn't
    /// captured this frame: an instance of its kept level, its hits read from the arena.
    pub fn add_uncaptured(&mut self, key: u64, material: u32) {
        self.plan.add_uncaptured(key, material);
    }

    /// Where the GPU leaves each frame's matrices: at `offset` bytes into `buffer`, the
    /// world-to-trace transform (three float4 rows), then from `offset + 48` one model matrix
    /// per slot (four float3 columns, 48 bytes), all written before the frame's command buffer
    /// runs.
    pub fn set_matrices(&mut self, buffer: &ProtocolObject<dyn MTLBuffer>, offset: usize) {
        self.matrices = Some((buffer.retain(), offset));
    }

    /// [`Planner::set_tolerance`].
    pub const fn set_tolerance(&mut self, tol: f32) {
        self.plan.set_tolerance(tol);
    }

    /// [`Planner::set_max_new`] (Metal charges a fixed cost per build command).
    pub const fn set_max_new(&mut self, n: u32) {
        self.plan.set_max_new(n);
    }

    /// [`Planner::set_refit_frames`].
    pub const fn set_refit_frames(&mut self, n: u32) {
        self.plan.set_refit_frames(n);
    }

    /// [`Planner::set_static_only`].
    pub const fn set_static_only(&mut self, on: bool) {
        self.plan.set_static_only(on);
    }

    /// [`Planner::set_shared`].
    pub const fn set_shared(&mut self, on: bool) {
        self.plan.set_shared(on);
    }

    /// [`Planner::set_evict_after`].
    pub const fn set_evict_after(&mut self, frames: u32) {
        self.plan.set_evict_after(frames);
    }

    /// Takes a draw into this frame. Its buffers must hold its data until this frame's
    /// command buffer from [`WorldMeshes::encode`] has run.
    pub fn add(&mut self, d: &WorldDraw<'_>) {
        if d.triangles == 0 || d.vertex_count == 0 {
            return;
        }
        self.frame_draws.push(FrameDraw {
            plan: PlanDraw {
                key: d.key,
                group: d.group,
                vertex_first: (d.vertex_offset / 12) as u32,
                vertex_count: d.vertex_count,
                index_first: (d.index_offset / 4) as u32,
                triangles: d.triangles,
                slot: d.slot,
                volatile: d.volatile,
                material: d.material,
            },
            vertices: d.vertices.retain(),
            indices: d.indices.retain(),
        });
    }

    /// Hands finished frames' measurements and the failure flags to the planner.
    fn collect(&mut self) {
        // SAFETY: shared, MAX_REFS u32s, only ever set to 1 by the GPU.
        let flags = unsafe {
            std::slice::from_raw_parts(
                self.fails.contents().as_ptr().cast::<u32>(),
                MAX_REFS as usize,
            )
        };
        self.plan.fail_refs(flags);
        let (done, rest): (Vec<Pending>, Vec<Pending>) = std::mem::take(&mut self.pending)
            .into_iter()
            .partition(|p| p.cb.status() == MTLCommandBufferStatus::Completed);
        self.pending = rest;
        for Pending { keys, out, .. } in done {
            // SAFETY: a shared buffer of STAT_FLOATS floats per key, written by finished work.
            let v = unsafe {
                std::slice::from_raw_parts(
                    out.contents().as_ptr().cast::<f32>(),
                    keys.len() * STAT_FLOATS,
                )
            };
            self.plan.observe(&keys, v);
        }
    }

    /// A structure of at least `size` bytes in `slot`, made (with room to grow) when smaller.
    fn sized(
        device: &Device,
        slot: &mut Option<(Accel, usize)>,
        size: usize,
    ) -> Result<Accel, Error> {
        if slot.as_ref().is_none_or(|v| v.1 < size) {
            let size = size * 5 / 4;
            let a = device
                .newAccelerationStructureWithSize(size)
                .ok_or_else(|| Error::Unavailable("Metal structure".into()))?;
            *slot = Some((a, size));
        }
        slot.as_ref()
            .map(|v| v.0.clone())
            .ok_or_else(|| Error::Unavailable("Metal structure".into()))
    }

    fn scratch(&mut self, bytes: usize) -> Result<Buffer, Error> {
        if self.scratch.as_ref().is_none_or(|s| s.length() < bytes) {
            self.scratch = Some(
                self.device
                    .newBufferWithLength_options(
                        bytes.next_power_of_two().max(16),
                        MTLResourceOptions::StorageModePrivate,
                    )
                    .ok_or_else(|| Error::Unavailable("Metal scratch".into()))?,
            );
        }
        self.scratch
            .clone()
            .ok_or_else(|| Error::Unavailable("Metal scratch".into()))
    }

    /// A private buffer of at least `bytes` in `slot`, made (with room to grow) when smaller.
    fn private(device: &Device, slot: &mut Option<Buffer>, bytes: usize) -> Result<Buffer, Error> {
        if slot.as_ref().is_none_or(|p| p.length() < bytes) {
            *slot = Some(
                device
                    .newBufferWithLength_options(
                        (bytes * 5 / 4).next_multiple_of(256),
                        MTLResourceOptions::StorageModePrivate,
                    )
                    .ok_or_else(|| Error::Unavailable("Metal buffer".into()))?,
            );
        }
        slot.clone()
            .ok_or_else(|| Error::Unavailable("Metal buffer".into()))
    }

    /// Encodes `kernel` over runs of `rows` (one threadgroup of 64 a row, or one thread a row
    /// with `threads`) sharing a vertex buffer, `bind` setting each run's buffers.
    fn dispatch_runs(
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        same: impl Fn(usize, usize) -> bool,
        n: usize,
        threads: bool,
        mut bind: impl FnMut(usize, usize),
    ) {
        let mut i = 0;
        while i < n {
            let mut j = i + 1;
            while j < n && same(i, j) {
                j += 1;
            }
            bind(i, j);
            if threads {
                enc.dispatchThreads_threadsPerThreadgroup(line(j - i), GROUP);
            } else {
                enc.dispatchThreadgroups_threadsPerThreadgroup(line(j - i), GROUP);
            }
            i = j;
        }
    }

    /// Encodes this frame into `cb` (no encoder open): the draws' measurements, the plan's new
    /// bottom levels, the per-frame levels and the instance level. Starts the next frame.
    /// Without [`WorldMeshes::set_matrices`] the frame has no structure.
    ///
    /// # Errors
    /// [`Error::Unavailable`] on a Metal allocation or encoder failure.
    #[allow(clippy::too_many_lines, reason = "one frame's steps in order")]
    #[allow(
        clippy::useless_let_if_seq,
        reason = "the deforming level also sets the refit"
    )]
    pub fn encode(
        &mut self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<WorldStats, Error> {
        let un = |s: &str| Error::Unavailable(s.into());
        self.collect();
        let draws = std::mem::take(&mut self.frame_draws);
        self.ring = (self.ring + 1) % self.descs.len();
        let Some((mats, mats_off)) = self.matrices.clone() else {
            self.tlas = None;
            self.plan.skip(draws.len() as u32);
            return Ok(self.plan.stats());
        };
        let same_vb = |a: &FrameDraw, b: &FrameDraw| {
            Retained::as_ptr(&a.vertices) == Retained::as_ptr(&b.vertices)
        };

        // 1. Measure every draw (read back in a later frame).
        if !draws.is_empty() {
            let table: Vec<[u32; 4]> = draws.iter().map(|d| d.plan.stats_row()).collect();
            let tb = shared(&self.device, size_of_val(table.as_slice()))?;
            copy_bytes(&tb, bytes_of(&table));
            let out = shared(&self.device, draws.len() * STAT_FLOATS * 4)?;
            let enc = cb
                .computeCommandEncoder()
                .ok_or_else(|| un("Metal encoder"))?;
            enc.setLabel(Some(&NSString::from_str("rt world: measure")));
            enc.setComputePipelineState(&self.stats_kernel);
            Self::dispatch_runs(
                &enc,
                |i, j| {
                    same_vb(&draws[i], &draws[j])
                        && Retained::as_ptr(&draws[j].indices)
                            == Retained::as_ptr(&draws[i].indices)
                },
                draws.len(),
                false,
                |i, _| {
                    // SAFETY: indices match the kernel; the table and output hold these draws.
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&draws[i].vertices), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(&tb), i * 16, 1);
                        enc.setBuffer_offset_atIndex(Some(&out), i * STAT_FLOATS * 4, 2);
                        enc.setBuffer_offset_atIndex(Some(&mats), mats_off + MATRIX_BYTES, 3);
                        enc.setBuffer_offset_atIndex(Some(&draws[i].indices), 0, 4);
                    }
                },
            );
            enc.endEncoding();
            self.pending.push(Pending {
                cb: cb.retain(),
                keys: draws
                    .iter()
                    .map(|d| (d.plan.key, d.plan.vertex_count))
                    .collect(),
                out,
            });
        }

        // 2. The plan, its new bottom levels made as it asks.
        let pd: Vec<PlanDraw> = draws.iter().map(|d| d.plan).collect();
        let mut builds: Vec<(
            Accel,
            Retained<MTLPrimitiveAccelerationStructureDescriptor>,
            usize,
        )> = Vec::new();
        let device = &self.device;
        let plan = self.plan.plan(&pd, |b: Build| {
            let g = draw_geometry(&draws[b.draw], b.model, &mats, mats_off);
            let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
            desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&[
                Retained::into_super(g),
            ])));
            let (accel, scratch) = accel_for(device, &desc)?;
            builds.push((accel.clone(), desc, scratch));
            Ok(accel)
        })?;
        // New shared levels' reference records (their failure flags cleared first: no work in
        // flight uses a cooled record), from the draws they are built from.
        if !plan.anchors.is_empty() {
            for &(_, r) in &plan.anchors {
                // SAFETY: shared, MAX_REFS u32s; r < MAX_REFS.
                unsafe { *self.fails.contents().as_ptr().cast::<u32>().add(r as usize) = 0 };
            }
            let enc = cb
                .computeCommandEncoder()
                .ok_or_else(|| un("Metal encoder"))?;
            enc.setLabel(Some(&NSString::from_str("rt world: references")));
            enc.setComputePipelineState(&self.anchor_kernel);
            for &(di, r) in &plan.anchors {
                let d = &draws[di];
                let row = d.plan.stats_row();
                // SAFETY: indices match ph_wm_anchor; the bytes outlive the calls.
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&d.vertices), 0, 0);
                    enc.setBytes_length_atIndex(NonNull::from(&row).cast(), 16, 1);
                    enc.setBuffer_offset_atIndex(Some(&mats), mats_off + MATRIX_BYTES, 2);
                    enc.setBuffer_offset_atIndex(Some(&d.indices), 0, 3);
                    enc.setBuffer_offset_atIndex(Some(&self.refs), 0, 4);
                    enc.setBytes_length_atIndex(NonNull::from(&r).cast(), 4, 5);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(ONE, GROUP);
                }
            }
            enc.endEncoding();
        }
        // New arena meshes' world-space vertices (through their model matrices, as their levels
        // were built) and indices, for hits on later frames' uncaptured draws of them.
        if !plan.arena_copies.is_empty() && self.arena.is_none() {
            let private = |n: usize| {
                self.device
                    .newBufferWithLength_options(n, MTLResourceOptions::StorageModePrivate)
            };
            self.arena = private(ARENA_VERTS as usize * 12).zip(private(ARENA_IDXS as usize * 4));
            if self.arena.is_none() {
                self.plan.lose_arena();
            }
        }
        if !plan.arena_copies.is_empty()
            && let Some((av, ai)) = self.arena.clone()
        {
            let vt: Vec<[u32; 4]> = plan
                .arena_copies
                .iter()
                .map(|&(di, [v, _])| {
                    let d = &draws[di].plan;
                    [d.vertex_first, d.vertex_count, d.slot, v]
                })
                .collect();
            let it: Vec<[u32; 4]> = plan
                .arena_copies
                .iter()
                .map(|&(di, [_, i])| {
                    let d = &draws[di].plan;
                    [d.index_first, d.triangles * 3, i, 0]
                })
                .collect();
            let vtb = shared(&self.device, size_of_val(vt.as_slice()))?;
            copy_bytes(&vtb, bytes_of(&vt));
            let itb = shared(&self.device, size_of_val(it.as_slice()))?;
            copy_bytes(&itb, bytes_of(&it));
            let enc = cb
                .computeCommandEncoder()
                .ok_or_else(|| un("Metal encoder"))?;
            enc.setLabel(Some(&NSString::from_str("rt world: arena")));
            for (n, &(di, _)) in plan.arena_copies.iter().enumerate() {
                let d = &draws[di];
                // SAFETY: indices match ph_wm_place and ph_wm_copy_idx; the tables hold these
                // draws and the arena their places (the planner checked the room).
                unsafe {
                    enc.setComputePipelineState(&self.place_kernel);
                    enc.setBuffer_offset_atIndex(Some(&d.vertices), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&vtb), n * 16, 1);
                    enc.setBuffer_offset_atIndex(Some(&av), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&mats), mats_off + MATRIX_BYTES, 3);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(ONE, GROUP);
                    enc.setComputePipelineState(&self.copy_idx_kernel);
                    enc.setBuffer_offset_atIndex(Some(&d.indices), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&itb), n * 16, 1);
                    enc.setBuffer_offset_atIndex(Some(&ai), 0, 2);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(ONE, GROUP);
                }
            }
            enc.endEncoding();
        }

        // 3. The per-frame levels: the deforming level's vertices placed in world space by a
        // kernel first, each member at a fixed place, so its builds and refits read plain
        // vertices; the fresh level through each geometry's model matrix.
        let mut refit = None;
        let mut deforming = None;
        if let Some(dfm) = &plan.deforming {
            let placed = Self::private(
                &self.device,
                &mut self.placed,
                (dfm.verts as usize * 12).max(16),
            )?;
            let live: Vec<(usize, u32)> = dfm
                .now
                .iter()
                .zip(&dfm.dst)
                .filter_map(|(p, &o)| p.map(|di| (di, o)))
                .collect();
            if !live.is_empty() {
                let table: Vec<[u32; 4]> = live
                    .iter()
                    .map(|&(di, o)| {
                        let d = &draws[di].plan;
                        [d.vertex_first, d.vertex_count, d.slot, o]
                    })
                    .collect();
                let tb = shared(&self.device, size_of_val(table.as_slice()))?;
                copy_bytes(&tb, bytes_of(&table));
                let enc = cb
                    .computeCommandEncoder()
                    .ok_or_else(|| un("Metal encoder"))?;
                enc.setLabel(Some(&NSString::from_str("rt world: place")));
                enc.setComputePipelineState(&self.place_kernel);
                Self::dispatch_runs(
                    &enc,
                    |i, j| same_vb(&draws[live[i].0], &draws[live[j].0]),
                    live.len(),
                    false,
                    |i, _| {
                        // SAFETY: indices match ph_wm_place; the table holds these draws and
                        // the placed buffer every member's vertices.
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&draws[live[i].0].vertices), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(&tb), i * 16, 1);
                            enc.setBuffer_offset_atIndex(Some(&placed), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(&mats), mats_off + MATRIX_BYTES, 3);
                        }
                    },
                );
                enc.endEncoding();
            }
            let most = dfm
                .tris
                .iter()
                .map(|&t| (t as usize * 12).max(12))
                .max()
                .unwrap_or(12);
            if self.zeros.as_ref().is_none_or(|z| z.length() < most) {
                self.zeros = Some(shared(&self.device, most.next_power_of_two())?);
            }
            if self.nan.is_none() {
                // A stand-in's vertex: NaN, so its triangles are inactive and widen no boxes.
                let b = shared(&self.device, 16)?;
                copy_bytes(&b, bytes_of(&[f32::NAN; 4]));
                self.nan = Some(b);
            }
            let nan = self.nan.clone().ok_or_else(|| un("Metal buffer"))?;
            let zeros = self.zeros.clone().ok_or_else(|| un("Metal buffer"))?;
            let geos: Vec<Retained<MTLAccelerationStructureGeometryDescriptor>> = dfm
                .now
                .iter()
                .zip(&dfm.tris)
                .zip(&dfm.dst)
                .map(|((p, &tris), &o)| {
                    Retained::into_super(p.map_or_else(
                        || triangle_geometry(&nan, 0, &zeros, 0, tris),
                        |di| {
                            let d = &draws[di];
                            triangle_geometry(
                                &placed,
                                o as usize * 12,
                                &d.indices,
                                d.plan.index_first as usize * 4,
                                d.plan.triangles,
                            )
                        },
                    ))
                })
                .collect();
            let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
            desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&geos)));
            desc.setUsage(
                MTLAccelerationStructureUsage::PreferFastBuild
                    | MTLAccelerationStructureUsage::Refit,
            );
            let sizes = self.device.accelerationStructureSizesWithDescriptor(&desc);
            let a = if dfm.rebuild {
                let a = Self::sized(
                    &self.device,
                    &mut self.volatile,
                    sizes.accelerationStructureSize,
                )?;
                builds.push((a.clone(), desc, sizes.buildScratchBufferSize));
                a
            } else {
                let a = self
                    .volatile
                    .as_ref()
                    .map(|v| v.0.clone())
                    .ok_or_else(|| un("Metal structure"))?;
                refit = Some((a.clone(), desc, sizes.refitScratchBufferSize));
                a
            };
            deforming = Some(a);
        }
        let mut fresh = None;
        if !plan.fresh.is_empty() {
            let geos: Vec<Retained<MTLAccelerationStructureGeometryDescriptor>> = plan
                .fresh
                .iter()
                .map(|&di| {
                    let d = &draws[di];
                    let model = (d.plan.slot != NO_SLOT).then_some(d.plan.slot);
                    Retained::into_super(draw_geometry(d, model, &mats, mats_off))
                })
                .collect();
            let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
            desc.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&geos)));
            desc.setUsage(MTLAccelerationStructureUsage::PreferFastBuild);
            let sizes = self.device.accelerationStructureSizesWithDescriptor(&desc);
            let a = Self::sized(
                &self.device,
                &mut self.fresh,
                sizes.accelerationStructureSize,
            )?;
            builds.push((a.clone(), desc, sizes.buildScratchBufferSize));
            fresh = Some(a);
        }

        // 4. Build them in one encoder (scratch suballocated), and the refit.
        if !builds.is_empty() || refit.is_some() {
            let total: usize = builds
                .iter()
                .chain(refit.iter())
                .map(|b| b.2.next_multiple_of(SCRATCH_ALIGN))
                .sum();
            let scratch = self.scratch(total)?;
            let enc = cb
                .accelerationStructureCommandEncoder()
                .ok_or_else(|| un("Metal encoder"))?;
            enc.setLabel(Some(&NSString::from_str("rt world: bottom levels")));
            let mut off = 0;
            for (a, desc, s) in &builds {
                enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                    a, desc, &scratch, off,
                );
                off += s.next_multiple_of(SCRATCH_ALIGN);
            }
            if let Some((a, desc, _)) = &refit {
                // SAFETY: refits in place over the geometries it was built with (the same
                // draws and counts), with scratch of the reported refit size.
                unsafe {
                    enc.refitAccelerationStructure_descriptor_destination_scratchBuffer_scratchBufferOffset(
                        a, desc, None, Some(&scratch), off,
                    );
                }
            }
            enc.endEncoding();
        }

        // 5. The instance level: a descriptor per instance, its transform from the GPU.
        let Some(inst) = self.plan.finish(plan, &pd, deforming, fresh) else {
            self.resident.clear();
            self.tlas = None;
            return Ok(self.plan.stats());
        };
        self.resident = inst.resident;
        let records: Vec<InstanceDescriptor> = inst
            .structures
            .iter()
            .map(|&s| InstanceDescriptor {
                columns: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0; 3]],
                options: 0,
                mask: 0xff,
                function_table_offset: 0,
                structure: s,
            })
            .collect();
        let bytes = size_of_val(records.as_slice());
        let ring = self.ring;
        if self.descs[ring].as_ref().is_none_or(|b| b.length() < bytes) {
            self.descs[ring] = Some(shared(&self.device, bytes * 2)?);
        }
        if self.slots[ring]
            .as_ref()
            .is_none_or(|b| b.length() < inst.slots.len() * 8)
        {
            self.slots[ring] = Some(shared(&self.device, inst.slots.len() * 16)?);
        }
        let dbuf = self.descs[ring].clone().ok_or_else(|| un("Metal buffer"))?;
        let sbuf = self.slots[ring].clone().ok_or_else(|| un("Metal buffer"))?;
        copy_bytes(&dbuf, bytes_of(&records));
        copy_bytes(&sbuf, bytes_of(&inst.slots));
        let n = records.len() as u32;
        // Shared levels' copies: their reference positions, gathered for the transforms.
        let qbuf = Self::private(
            &self.device,
            &mut self.gathered,
            (records.len() * 64 * 2).max(128),
        )?;
        if !inst.gathers.is_empty() {
            let gathers = &inst.gathers;
            let table: Vec<[u32; 4]> = gathers.iter().map(|g| g.1).collect();
            let tb = shared(&self.device, size_of_val(table.as_slice()))?;
            copy_bytes(&tb, bytes_of(&table));
            let enc = cb
                .computeCommandEncoder()
                .ok_or_else(|| un("Metal encoder"))?;
            enc.setLabel(Some(&NSString::from_str("rt world: gather")));
            enc.setComputePipelineState(&self.gather_kernel);
            Self::dispatch_runs(
                &enc,
                |i, j| same_vb(&draws[gathers[i].0], &draws[gathers[j].0]),
                gathers.len(),
                true,
                |i, j| {
                    let count = (j - i) as u32;
                    // SAFETY: indices match ph_wm_gather; the table holds these instances and
                    // the gathered buffer four positions an instance.
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&draws[gathers[i].0].vertices), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(&tb), i * 16, 1);
                        enc.setBuffer_offset_atIndex(Some(&mats), mats_off + MATRIX_BYTES, 2);
                        enc.setBuffer_offset_atIndex(Some(&self.refs), 0, 3);
                        enc.setBuffer_offset_atIndex(Some(&qbuf), 0, 4);
                        enc.setBytes_length_atIndex(NonNull::from(&count).cast(), 4, 5);
                    }
                },
            );
            enc.endEncoding();
        }
        let enc = cb
            .computeCommandEncoder()
            .ok_or_else(|| un("Metal encoder"))?;
        enc.setLabel(Some(&NSString::from_str("rt world: instances")));
        enc.setComputePipelineState(&self.xform_kernel);
        // SAFETY: indices match ph_wm_xform; the buffers hold `n` instances and their slots.
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&mats), mats_off, 0);
            enc.setBuffer_offset_atIndex(Some(&mats), mats_off + MATRIX_BYTES, 1);
            enc.setBuffer_offset_atIndex(Some(&sbuf), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&dbuf), 0, 3);
            enc.setBytes_length_atIndex(NonNull::from(&n).cast(), 4, 4);
            enc.setBuffer_offset_atIndex(Some(&self.refs), 0, 5);
            enc.setBuffer_offset_atIndex(Some(&qbuf), 0, 6);
            enc.setBuffer_offset_atIndex(Some(&self.fails), 0, 7);
            enc.dispatchThreads_threadsPerThreadgroup(line(n as usize), GROUP);
        }
        enc.endEncoding();
        let desc = MTLInstanceAccelerationStructureDescriptor::descriptor();
        desc.setInstancedAccelerationStructures(Some(&NSArray::from_retained_slice(
            &self.resident,
        )));
        desc.setInstanceCount(records.len());
        desc.setInstanceDescriptorBuffer(Some(&dbuf));
        desc.setUsage(MTLAccelerationStructureUsage::PreferFastBuild);
        let sizes = self.device.accelerationStructureSizesWithDescriptor(&desc);
        let tlas = Self::sized(
            &self.device,
            &mut self.tlas,
            sizes.accelerationStructureSize,
        )?;
        let scratch = self.scratch(sizes.buildScratchBufferSize)?;
        let enc = cb
            .accelerationStructureCommandEncoder()
            .ok_or_else(|| un("Metal encoder"))?;
        enc.setLabel(Some(&NSString::from_str("rt world: instance level")));
        enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
            &tlas, &desc, &scratch, 0,
        );
        enc.endEncoding();
        Ok(self.plan.stats())
    }

    /// The last encoded frame's instance level (`None` with nothing in it).
    #[must_use]
    pub fn tlas(&self) -> Option<&ProtocolObject<dyn objc2_metal::MTLAccelerationStructure>> {
        self.tlas.as_ref().map(|t| &*t.0)
    }

    /// Makes the last frame's bottom levels resident for an encoder that traces the instance
    /// level.
    pub fn use_resources(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let ptrs: Vec<NonNull<ProtocolObject<dyn MTLResource>>> = self
            .resident
            .iter()
            .map(|a| NonNull::from(ProtocolObject::<dyn MTLResource>::from_ref(&**a)))
            .collect();
        if let Some(first) = NonNull::new(ptrs.as_ptr().cast_mut()) {
            // SAFETY: `ptrs` holds `len` live resources for the call.
            unsafe { enc.useResources_count_usage(first, ptrs.len(), MTLResourceUsage::Read) };
        }
    }

    /// For hit normals, the last frame's instances: [`Planner::hit_table`]. A hit's record is
    /// at `table[instance] + geometry * 4`.
    #[must_use]
    pub fn hit_table(&self) -> &[u32] {
        self.plan.hit_table()
    }

    /// The last [`WorldMeshes::encode`]'s counts.
    #[must_use]
    pub const fn stats(&self) -> WorldStats {
        self.plan.stats()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::supported;
    use objc2_metal::{MTLCommandQueue, MTLCreateSystemDefaultDevice};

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

    /// A rigid quad drawn twice (two model matrices, one moving) is kept after two agreeing
    /// measurements and instanced; a deforming quad stays in the per-frame level, placed by its
    /// matrix; a still quad under a model matrix it does not follow is kept in world space; the
    /// camera moves through the frame transform alone.
    #[test]
    fn rigid_meshes_are_kept_and_instanced() {
        for share in [true, false] {
            rigid_meshes(share);
        }
    }

    fn rigid_meshes(share: bool) {
        if !supported() {
            return;
        }
        let device = MTLCreateSystemDefaultDevice().unwrap();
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
        let quad = |w: f32| [0.0, 0.0, 0.0, w, 0.0, 0.0, w, 1.0, 0.0, 0.0, 1.0, 0.0];
        let idx: [u32; 6] = [0, 1, 2, 0, 2, 3];
        let ibuf = shared(&device, 24).unwrap();
        copy_bytes(&ibuf, bytes_of(&idx));
        let verts = shared(&device, 20 * 12).unwrap();
        let xs: Vec<f32> = (0..16).map(|i| (i as f32).mul_add(0.5, 0.25)).collect();
        let xbuf = shared(&device, 64).unwrap();
        copy_bytes(&xbuf, bytes_of(&xs));
        let hits = shared(&device, 64).unwrap();
        let mats = shared(&device, MATRIX_BYTES * 5).unwrap();
        let translate = |x: f32| [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, x, 0.0, 0.0];
        let mut m = WorldMeshes::new(device.clone()).unwrap();
        m.set_matrices(&mats, 0);
        m.set_shared(share);
        for frame in 0..9u32 {
            // The frame transform shifts world x by +shift; the rigid copies sit at world 0
            // and at 3 - shift (moving), the deforming quad at world 5, 0.6 + frame / 5 wide (no edge on a ray).
            let shift = frame as f32 * 0.5;
            let (a, b) = (0.0, 3.0 - shift);
            let wide = (frame as f32).mul_add(0.2, 0.6);
            let mut mb = vec![1.0, 0.0, 0.0, shift, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            // The fourth draw keeps still at world 7 under a model matrix it doesn't follow.
            let stale = frame as f32;
            for x in [a, b, 5.0, stale] {
                mb.extend(translate(x));
            }
            copy_bytes(&mats, bytes_of(&mb));
            let mut v = quad(1.0).to_vec();
            v.extend(quad(1.0));
            v.extend(quad(wide));
            v.extend(
                quad(1.0)
                    .iter()
                    .enumerate()
                    .map(|(i, c)| if i % 3 == 0 { c + 7.0 - stale } else { *c }),
            );
            // A fifth quad, off every ray, bends (one corner rises): not rigid.
            let bend = frame as f32 * 0.3;
            v.extend([
                0.0, 10.0, 0.0, 1.0, 10.0, 0.0, 1.0, 11.0, bend, 0.0, 11.0, 0.0,
            ]);
            copy_bytes(&verts, bytes_of(&v));
            // With shared levels the rigid mesh's two copies trade places every other frame.
            let order = if share && frame % 2 == 1 {
                [(1u32, 1u64), (0, 1), (2, 2), (3, 3), (4, 4)]
            } else {
                [(0u32, 1u64), (1, 1), (2, 2), (3, 3), (4, 4)]
            };
            for (n, key) in order {
                m.add(&WorldDraw {
                    key,
                    group: key,
                    vertices: &verts,
                    vertex_offset: n as usize * 48,
                    vertex_count: 4,
                    indices: &ibuf,
                    index_offset: 0,
                    triangles: 2,
                    slot: if n < 4 { n } else { NO_SLOT },
                    volatile: false,
                    material: 0,
                });
            }
            let cb = queue.commandBuffer().unwrap();
            let st = m.encode(&cb).unwrap();
            let enc = cb.computeCommandEncoder().unwrap();
            enc.setComputePipelineState(&kernel);
            // SAFETY: indices match the kernel.
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&xbuf), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&hits), 0, 1);
                enc.setAccelerationStructure_atBufferIndex(m.tlas(), 2);
            }
            m.use_resources(&enc);
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: 16,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 16,
                    height: 1,
                    depth: 1,
                },
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "{:?}", cb.error());
            // SAFETY: shared, finished.
            let h =
                unsafe { std::slice::from_raw_parts(hits.contents().as_ptr().cast::<u32>(), 16) };
            let want: Vec<u32> = xs
                .iter()
                .map(|&x| {
                    let on = |x0: f32, w: f32| x > x0 + shift && x < x0 + shift + w;
                    u32::from(on(a, 1.0) || on(b, 1.0) || on(5.0, wide) || on(7.0, 1.0))
                })
                .collect();
            assert_eq!(h, want.as_slice(), "frame {frame} (shared {share}): {st:?}");
            // Shared: the copies, the stretching quad (an affine map holds it exactly) and the
            // still one placed by their positions; the bent quad fails and goes back to the
            // per-frame level.
            if share && frame >= 7 {
                assert_eq!(
                    (st.instanced, st.derived, st.shared, st.volatile),
                    (4, 4, 3, 1),
                    "frame {frame}: {st:?}"
                );
            }
            if !share && frame >= 3 {
                assert_eq!(
                    (st.instanced, st.volatile, st.meshes),
                    (3, 2, 2),
                    "frame {frame}: {st:?}"
                );
            }
            if frame >= 8 {
                assert_eq!(
                    (st.builds, st.refitted),
                    (0, true),
                    "frame {frame}: the per-frame level refitted: {st:?}"
                );
            }
        }
    }
}
