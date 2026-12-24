//! The GPU-side ABI: buffer layouts, bindings, ray and hit records, and the HLSL that every
//! backend's shaders include.
//!
//! An effect shader is written once against `ph_rt.hlsli` (types and the two queries,
//! `ph_trace_any` and `ph_trace_closest`) and compiled with one backend define:
//!
//! - `PH_RT_SW`: the software traversal in `ph_rt_sw.hlsli`, over the storage buffers below
//!   (any Vulkan or Metal GPU, no ray tracing hardware needed);
//! - `PH_RT_RQ`: `VK_KHR_ray_query` over a `RaytracingAccelerationStructure`
//!   (`ph_rt_rq.hlsli`), for Vulkan drivers that expose it;
//! - `PH_RT_BATCH`: no inline tracing; the effect files [`RayRequest`]s and reads
//!   [`HitResult`]s one pass later, and a backend that traces somewhere else (Metal through
//!   `VK_EXT_metal_objects` interop, as the existing shadow path does) services the batch.
//!
//! Layouts here are `#[repr(C)]` and asserted against their HLSL twins by size.

use crate::math::{Affine, V3, sub};

/// A triangle as the software traversal reads it: the first corner and the two edges from
/// it (what Möller-Trumbore wants), with the mesh-local triangle index in `v0[3]`'s bits.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuTri {
    pub v0: [f32; 4],
    pub e1: [f32; 4],
    pub e2: [f32; 4],
}

const _: () = assert!(size_of::<GpuTri>() == 48);

impl GpuTri {
    #[must_use]
    pub fn new(v: &[V3; 3], prim: u32) -> Self {
        let e1 = sub(v[1], v[0]);
        let e2 = sub(v[2], v[0]);
        Self {
            v0: [v[0][0], v[0][1], v[0][2], f32::from_bits(prim)],
            e1: [e1[0], e1[1], e1[2], 0.0],
            e2: [e2[0], e2[1], e2[2], 0.0],
        }
    }

    #[must_use]
    pub const fn prim(&self) -> u32 {
        self.v0[3].to_bits()
    }
}

/// Instance mask bits (the low 8 of [`GpuInstance::flags`], as hardware APIs have them).
pub const INST_MASK: u32 = 0xff;
/// The mesh is alpha-tested (see `MeshFlags`).
pub const INST_ALPHA_TESTED: u32 = 1 << 8;
/// Hit from both sides.
pub const INST_DOUBLE_SIDED: u32 = 1 << 9;

/// An instance: world-to-object rows (the ray goes into the mesh's space; a hit's world
/// normal is `n.x * row0 + n.y * row1 + n.z * row2` of the 3x3 part), the mesh's node and
/// triangle bases, flags (mask in the low 8 bits) and the caller's user value. 64 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuInstance {
    pub world_to_object: [[f32; 4]; 3],
    pub node_base: u32,
    pub tri_base: u32,
    pub flags: u32,
    pub user: u32,
}

const _: () = assert!(size_of::<GpuInstance>() == 64);

impl GpuInstance {
    #[must_use]
    pub const fn new(w2o: &Affine, node_base: u32, tri_base: u32, flags: u32, user: u32) -> Self {
        Self {
            world_to_object: w2o.0,
            node_base,
            tri_base,
            flags,
            user,
        }
    }
}

/// `RayRequest::flags`: stop at the first hit (shadows, AO).
pub const RAY_ANY_HIT: u32 = 1;
/// `RayRequest::flags`: the nearest hit with barycentrics (GI, reflections).
pub const RAY_CLOSEST_HIT: u32 = 0;

/// One ray in a batch (`PH_RT_BATCH`). 48 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RayRequest {
    pub origin: [f32; 3],
    pub tmin: f32,
    pub dir: [f32; 3],
    pub tmax: f32,
    /// Where the result goes (the effect's own index, usually the pixel).
    pub slot: u32,
    pub flags: u32,
    pub mask: u32,
    pub pad: u32,
}

const _: () = assert!(size_of::<RayRequest>() == 48);

/// One result. `t < 0` is a miss; for an any-hit ray only `t` is meaningful. 32 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HitResult {
    pub t: f32,
    pub bary: [f32; 2],
    /// The mesh-local triangle.
    pub prim: u32,
    /// The instance's index in this frame's instance buffer.
    pub instance: u32,
    pub user: u32,
    pub material: u32,
    pub pad: u32,
}

const _: () = assert!(size_of::<HitResult>() == 32);

/// Bindings of the software backend's buffers, in descriptor set `PH_RT_SET` (default 0):
/// all `StructuredBuffer`s, read-only.
pub mod binding {
    /// Bottom-level nodes, `float4` x 7 per node.
    pub const BLAS_NODES: u32 = 0;
    /// Triangles, `float4` x 3 each.
    pub const TRIS: u32 = 1;
    /// Attributes, `uint4` per triangle slot: material, then three half2 UVs.
    pub const ATTRS: u32 = 2;
    /// Top-level nodes, `float4` x 7 per node.
    pub const TLAS_NODES: u32 = 3;
    /// Instances, `float4` x 4 each.
    pub const INSTANCES: u32 = 4;
}

/// Entries a software traversal stack holds per level. A 4-wide tree pushes at most three
/// children per level, so 64 entries hold any tree up to depth 21; the builder's trees on
/// real meshes stay far below that, and an overflowing push drops the farthest child.
pub const STACK_SIZE: u32 = 64;

/// The shared types and query declarations.
pub const HLSL_COMMON: &str = include_str!("../shaders/ph_rt.hlsli");
/// The software traversal.
pub const HLSL_SW: &str = include_str!("../shaders/ph_rt_sw.hlsli");
/// The `VK_KHR_ray_query` implementation.
pub const HLSL_RQ: &str = include_str!("../shaders/ph_rt_rq.hlsli");
/// Sampling helpers (hashes, cosine hemisphere) the effects share.
pub const HLSL_SAMPLING: &str = include_str!("../shaders/ph_rt_sampling.hlsli");
/// DDGI probe layout and math (`ph_ddgi.h`), one source for every backend: HLSL effects
/// include it, and the Metal kernels take it ahead of their own source (it compiles as MSL).
pub const DDGI_H: &str = include_str!("../shaders/ph_ddgi.h");

/// Every include by the name shaders use, for a compiler's include handler.
pub const INCLUDES: &[(&str, &str)] = &[
    ("ph_rt.hlsli", HLSL_COMMON),
    ("ph_rt_sw.hlsli", HLSL_SW),
    ("ph_rt_rq.hlsli", HLSL_RQ),
    ("ph_rt_sampling.hlsli", HLSL_SAMPLING),
    ("ph_ddgi.h", DDGI_H),
];
