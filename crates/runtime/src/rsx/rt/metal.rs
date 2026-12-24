//! The Metal side of ray-traced shadows: the frame's captured triangles, their acceleration
//! structure, and the kernel that traces the rays the light shaders file.
//!
//! Each frame the scene draws (pipelines the backend gave a capture vertex program,
//! [`super::hlsl`]) store their vertices in ray space into one capture buffer, and
//! [`State::capture`] appends each draw's triangles, rebased onto that buffer, to one index
//! list. A light draw's request pass files one ray per pixel into the request buffer; then
//! [`State::trace`] brings the frame's two-level structure up to date over every draw the GPU
//! has finished by then (`perihelion_rt::metal::GpuMeshes`: draws that keep their identity
//! across frames sit in a few bottom levels that are refitted to their new positions and
//! rebuilt when their draws change; the rest in one rebuilt every frame; one instance level
//! per frame) and traces the filed rays, clearing the pixel's bit in the
//! visibility buffer where something is in the way. The buffers are the Vulkan backend's own,
//! exported as `MTLBuffer`s (VK_EXT_metal_objects). One structure rebuilt over the whole frame
//! cost about 7 ms of GPU time a frame on an M1 Pro (A Crack in Time at 2x), and refitting it
//! made tracing 20 to 40 times slower, as draws that come, go or trade places stretch boxes
//! across the whole frame; here a refit only covers draws that kept their identity.
//!
//! Synchronisation: the index lists are written by the CPU while earlier frames may still be
//! reading theirs, so there is one per frame in flight ([`SLOTS`]). With the backend's shared
//! event ([`State::set_event`]) nothing waits on the CPU: [`State::trace`]'s command buffer
//! waits on the GPU for the value the backend's request submit signals and signals the next
//! one, which the backend's following submit waits for, so the buffers are never used by both
//! APIs at once. Without one it waits for its own command buffer.

use std::ffi::c_void;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLEvent,
    MTLLibrary, MTLResourceOptions, MTLSharedEvent, MTLSize,
};
use perihelion_rt::metal::world::{NO_SLOT, WorldDraw, WorldMeshes, WorldStats};
use perihelion_rt::metal::{GpuMesh, GpuMeshes, MeshStats};

pub use super::capture::Captured;
use super::capture::{Draw, Frame, Room, SLOTS, XFORM_VERTS, occurrences};

type Device = Retained<ProtocolObject<dyn MTLDevice>>;
pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;
type Kernel = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Event = Retained<ProtocolObject<dyn MTLSharedEvent>>;
type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// The request buffer: a u32 count, padding to 16 bytes, then this many bytes per ray: the
/// origin (3 floats) and the pixel, the end (3 floats) and the bit, as the light shaders'
/// `rt_visible` writes them.
pub const REQUEST_HEADER: usize = 16;
pub const REQUEST_BYTES: usize = 32;

/// Traces the filed rays: a ray that hits anything clears its bit in its pixel's word. The
/// count is the request buffer's first word (at most `cap`); `ph_rt_args` turns it into the
/// threadgroup count of an indirect dispatch, so the CPU never reads it.
const KERNEL: &str = "
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
struct ph_rt_req { packed_float3 o; uint pix; packed_float3 e; uint bit; };
kernel void ph_rt_args(device const uint* hdr [[buffer(0)]], device uint* args [[buffer(1)]],
                       constant uint& cap [[buffer(2)]])
{
    args[0] = (min(hdr[0], cap) + 63u) / 64u;
    args[1] = 1u;
    args[2] = 1u;
}
kernel void ph_rt_trace(device const ph_rt_req* req [[buffer(0)]],
                        device atomic_uint* vis [[buffer(1)]],
                        device const uint* hdr [[buffer(2)]],
                        raytracing::instance_acceleration_structure as [[buffer(3)]],
                        constant uint& cap [[buffer(4)]],
                        uint i [[thread_position_in_grid]])
{
    if (i >= min(hdr[0], cap)) return;
    ph_rt_req r = req[i];
    float3 o = float3(r.o);
    raytracing::ray q(o, float3(r.e) - o, 0.0, 1.0);
    raytracing::intersector<raytracing::instancing> it;
    it.assume_geometry_type(raytracing::geometry_type::triangle);
    it.force_opacity(raytracing::forced_opacity::opaque);
    it.accept_any_intersection(true);
    if (it.intersect(q, as).type != raytracing::intersection_type::none)
        atomic_fetch_and_explicit(&vis[r.pix], ~(1u << (r.bit & 31u)), memory_order_relaxed);
}
";

/// Each bucket of stable draws is rebuilt from scratch at least every this many frames,
/// staggered, and refitted in between (`PH_RT_REBUILD` overrides; 0 rebuilds only when its
/// draws change). 1, no refits: positions are captured in ray space, which moves with the
/// camera, so a refitted tree's boxes balloon and tracing grew 4 to 7 times slower on grcap2
/// (2026-12-15) even with every bucket's draws unchanged.
const REBUILD_EVERY: u32 = 1;

/// Whether `name` is `value` in the runtime's environment table (the OS environment, plus
/// what the game set there at start).
fn env_is(name: &str, value: &str) -> bool {
    let p = crate::env::get(name.as_bytes());
    // SAFETY: the table hands out NUL-terminated values that live for the process.
    !p.is_null() && unsafe { std::ffi::CStr::from_ptr(p) }.to_bytes() == value.as_bytes()
}
pub use super::gip::{DDGI_BYTES, DDGI_PROBES, GiParams};

/// The byte offset of world mode's transform in a capture buffer of `cap_len` vertices (as the
/// capture shader computes it from [`State::xform_slot`]).
const fn xform_offset(cap_len: u32) -> usize {
    ((cap_len.saturating_sub(XFORM_VERTS) as usize * 12) + 15) & !15
}
/// Buckets of stable draws (`PH_RT_BUCKETS` overrides). Every build command costs Metal a
/// fixed 0.04 to 0.25 ms and every bucket is another tree each ray walks, so with no refits
/// one bucket (plus the level for new draws) is cheapest.
const BUCKETS: u32 = 1;

fn rebuild_every() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("PH_RT_REBUILD")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(REBUILD_EVERY)
    })
}

pub struct State {
    device: Device,
    cap: Option<Buffer>,
    cap_len: u32,
    idx: [Option<Buffer>; SLOTS],
    idx_len: [u32; SLOTS],
    slot: usize,
    /// This frame's captures ([`Frame`]: the draws, the index list's fill, the scene's depth target).
    f: Frame,
    /// The frame's structures: in ray space, or kept in world space when the capture is
    /// ([`super::world_vp`]).
    meshes: GpuMeshes,
    world: Option<WorldMeshes>,
    /// The capture buffer is the backend's ([`Self::set_buffers`]), not grown here.
    external: bool,
    req: Option<Buffer>,
    req_cap: u32,
    vis: Option<Buffer>,
    queue: Option<Queue>,
    kernel: Option<Kernel>,
    args_kernel: Option<Kernel>,
    args: Option<Buffer>,
    event: Option<Event>,
    /// Committed command buffers not yet counted in `gpu_s`, with their slot there.
    inflight: Vec<(CommandBuffer, usize)>,
    /// GPU seconds of finished builds and traces.
    gpu_s: [f64; 3],
    /// Ray-traced GI's rays ([`State::set_gi`]).
    gi: Option<GiTrace>,
    traces: u32,
    /// A byte range of the visibility buffer the next trace zeroes after it is done.
    clear: Option<(usize, usize)>,
}

/// Ray-traced diffuse GI's rays (`PH_RT_GI=1`, [`super::gi`]): Perihelion rt-vk's passes run
/// in the Vulkan backend at quarter resolution, and between its prepare and its denoiser this
/// traces their rays against the frame's structure (as an external tracer, `ph_rtgi.hlsl`'s
/// batched form). The positions are in ray space ([`super::gi`] sets the passes' matrices so);
/// the kernel samples its cosine lobes in an approximate view space (`f`, `cx`, `cy`: the
/// focal length and centre in pixels, from `PH_RT_GI_FOV`) and maps them into ray space.
/// The sun is the light shaders' (stored in ray space beside their depths). A bounce
/// surface's albedo is its draw's material where known (world mode, [`super::material`]; an
/// emissive material adds its glow to the light the ray brings back), else
/// the game's scene colour where the hit shows on screen (its shaders store a hue and depth
/// per grid pixel in the exchange, `coff`), else a grey stand-in;
/// misses add nothing (the game keeps its sky light).
/// The GI kernels' source: the shared DDGI header ([`perihelion_rt::abi::DDGI_H`]), then
/// [`GI_KERNEL`].
fn gi_source() -> String {
    format!("{}\n{GI_KERNEL}", perihelion_rt::abi::DDGI_H)
}
const GI_KERNEL: &str = "
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
struct GiP { uint2 size; uint frame; uint rays_x4; float f; float cx; float cy; float tmax; packed_float3 sun; float pad; uint xoff; float sky; uint coff; uint voff; float ao_r; uint poff; float pspace; uint roff; };
uint gi_hash(uint x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
float3 v2r(float3 v, constant GiP& p) { return float3(p.f * v.x + p.cx * v.z, -p.f * v.y + p.cy * v.z, v.z); }
float3 r2v(float3 r, constant GiP& p) { return float3((r.x - p.cx * r.z) / p.f, -(r.y - p.cy * r.z) / p.f, r.z); }
float3 n2v(float3 n, constant GiP& p) { return normalize(float3(p.f * n.x, -p.f * n.y, p.cx * n.x + p.cy * n.y + n.z)); }
float3x3 inv3(float3 a, float3 b, float3 c);
// The DDGI probes' light on a world surface at `wp` facing `wn` (mean radiance over its
// hemisphere; w their weight, 0 with no settled probe near), as rt-vk's ddgi_light: the eight
// probes round it, trilinear, wrap-shaded, settled ones more, and each by its visibility
// (ph_ddgi.h). `pr0`: the first probe record; `c0` the grid's first cell this frame.
float4 ddgi_light(device const float4* pr0, int3 c0, float s, float3 wp, float3 wn) {
    float3 gp = (wp + wn * (0.2 * s)) / s - 0.5;
    float3 bc = floor(gp), fr = gp - bc;
    float3 sum = float3(0.0);
    float sw = 0.0;
    for (uint k = 0u; k < 8u; k++) {
        int3 o = int3(int(k & 1u), int((k >> 1) & 1u), int(k >> 2));
        int3 c = int3(bc) + o;
        int3 rel = c - c0;
        if (any(rel < 0) || rel.x >= int(PH_DDGI_PX) || rel.y >= int(PH_DDGI_PY) || rel.z >= int(PH_DDGI_PZ)) continue;
        device const float4* e = pr0 + ph_ddgi_slot(c) * (PH_DDGI_PROBE_BYTES / 16u);
        float4 e0 = e[0], e1 = e[1], e2 = e[2], e3 = e[3];
        if (e0.w != ph_ddgi_tag(c) || !(e2.w > 0.0) || e1.w > PH_DDGI_INSIDE) continue;
        float3 tri = mix(1.0 - fr, fr, float3(o));
        float3 tp = (float3(c) + 0.5) * s - wp + 1e-5;
        float3 pd = normalize(tp);
        uint4 dh = as_type<uint4>(e[4]);
        float4 m1, m2;
        for (uint q = 0u; q < 4u; q++) {
            float2 v = float2(as_type<half2>(dh[q]));
            m1[q] = v.x;
            m2[q] = v.y;
        }
        float wt = ph_ddgi_weight(tri.x * tri.y * tri.z, pd, wn, e2.w) * ph_ddgi_visibility(m1, m2, -pd, length(tp) / s);
        float3 irr = ph_ddgi_irradiance(e0.rgb, e1.rgb, e2.rgb, e3.rgb, wn);
        if (!all(isfinite(irr))) continue;
        sum += wt * max(irr, 0.0);
        sw += wt;
    }
    return sw > 1e-6 ? float4(sum / sw, saturate(sw * 4.0)) : float4(0.0);
}
// The light a GI ray takes from its hit (instance, geometry, primitive) at `hp` (ray space),
// arriving along view direction `dv`: one bounce of sunlight off the hit's albedo (sky light
// stays the game's own), plus in world mode the DDGI probes' light round it (further
// bounces, as rt-vk's hits take; `fill` adds to it). w is 1 when it hit a back face.
float4 gi_hit_light(uint inst, uint geom, uint prim, float3 hp, float3 dv, device const uint* tags,
                    device const uint* idx, device const packed_float3* verts,
                    device const packed_float3* averts, device const uint* aidx, constant GiP& p,
                    device float4* sunr, float3 sun, float3 sun_r, float3 fill,
                    raytracing::instance_acceleration_structure as) {
    float3 hn;
    uint mat = 0u;
    float3 probe = float3(0.0);
    if (p.pad < 0.5) {
        uint base = tags[tags[inst] + geom] + prim * 3u;
        float3 v0 = float3(verts[idx[base]]), v1 = float3(verts[idx[base + 1u]]), v2 = float3(verts[idx[base + 2u]]);
        hn = n2v(cross(v1 - v0, v2 - v0), p);
    } else {
        // World mode: the hit's own draw (its record: first index, first vertex, model slot,
        // material) taken into ray space through its model matrix and the frame's transform.
        uint r = tags[inst] + geom * 4u;
        // A record whose first index has the top bit is an arena mesh's (uncaptured this
        // frame): world-space vertices and indices in the arena.
        uint ib0 = tags[r];
        bool ar = (ib0 & 0x80000000u) != 0u;
        uint ib = (ib0 & 0x7fffffffu) + prim * 3u, vb = tags[r + 1u], sl = tags[r + 2u];
        mat = tags[r + 3u];
        device const float* x = (device const float*)verts + p.xoff;
        float4 t0 = float4(x[0], x[1], x[2], x[3]), t1 = float4(x[4], x[5], x[6], x[7]), t2 = float4(x[8], x[9], x[10], x[11]);
        float3 o[3];
        for (uint k = 0u; k < 3u; k++) {
            float3 v = ar ? float3(averts[vb + aidx[ib + k]]) : float3(verts[vb + idx[ib + k]]);
            if (sl != 0xffffffffu) {
                device const float* m = x + 12u + sl * 12u;
                v = float3(m[0], m[1], m[2]) * v.x + float3(m[3], m[4], m[5]) * v.y + float3(m[6], m[7], m[8]) * v.z + float3(m[9], m[10], m[11]);
            }
            float4 h = float4(v, 1.0);
            o[k] = float3(dot(t0, h), dot(t1, h), dot(t2, h));
        }
        hn = n2v(cross(o[1] - o[0], o[2] - o[0]), p);
        // The probes' light round the hit (world mode with probes): the hit and its triangle
        // back in world space through this frame's transform (ph_rt_ddgi_frame's inverse; its
        // header is written after this kernel), the normal turned against the ray.
        if (p.poff != 0u && p.pspace > 0.0) {
            float3 tt = float3(t0.w, t1.w, t2.w);
            float3x3 ai = inv3(t0.xyz, t1.xyz, t2.xyz);
            float3 w0 = ai * (o[0] - tt), w1 = ai * (o[1] - tt), w2 = ai * (o[2] - tt);
            float3 wn = cross(w1 - w0, w2 - w0);
            float3 wd = ai * v2r(dv, p);
            if (dot(wn, wd) > 0.0) wn = -wn;
            float3 cam = -(ai * tt);
            int3 c0 = int3(floor(cam / p.pspace)) - int3(int(PH_DDGI_PX / 2u), int(PH_DDGI_PY / 2u), int(PH_DDGI_PZ / 2u));
            device const float4* pr0 = (device const float4*)((device const uchar*)sunr + p.poff) + PH_DDGI_HEADER_BYTES / 16u;
            float4 pl = ddgi_light(pr0, c0, p.pspace, ai * (hp - tt), normalize(wn));
            if (all(isfinite(pl)) && dot(wn, wn) > 0.0) probe = pl.rgb * pl.w;
        }
    }
    bool back = dot(hn, dv) > 0.0;
    if (back) hn = -hn;
    float ndl = dot(hn, sun);
    float vis = 0.0;
    if (ndl > 0.0) {
        raytracing::ray s(hp, sun_r, 0.02 + 0.004 * hp.z, 250.0);
        raytracing::intersector<raytracing::instancing> sit;
        sit.assume_geometry_type(raytracing::geometry_type::triangle);
        sit.force_opacity(raytracing::forced_opacity::opaque);
        sit.accept_any_intersection(true);
        vis = sit.intersect(s, as).type == raytracing::intersection_type::none ? ndl : 0.0;
    }
    // The surface's albedo: the draw's material, else the scene colour's hue the game stored
    // for the grid pixel the hit lands on (last frame's, where that pixel's depth agrees with
    // the hit's, so a hit hidden on screen doesn't take a nearer surface's colour), else grey.
    // The material is the shared word (ph_ddgi.h; a glowing one adds its glow too).
    float3 alb = ph_material_albedo(mat, float3(0.5)), emit = ph_material_emission(mat);
    if ((mat >> 24) == 0u && p.coff != 0u && hp.z > 0.0) {
        float2 sp = hp.xy / hp.z * 0.25;
        if (all(sp >= 0.0) && sp.x < float(p.size.x) && sp.y < float(p.size.y)) {
            uint j = uint(sp.y) * p.size.x + uint(sp.x);
            device const uint* cw = (device const uint*)sunr + p.coff / 4u + j * 2u;
            float iz = as_type<float>(cw[1]);
            if (iz > 0.0 && abs(1.0 / iz - hp.z) < 0.05 * hp.z + 0.05)
                alb = min(unpack_unorm4x8_to_float(cw[0]).rgb, float3(0.9));
        }
    }
    // ph_ddgi.h's shared bounce, its ambient the probes' light (further bounces, carried from
    // frame to frame) plus `fill` (0 for GI; reflections take a share of sky light). Plus the
    // hit's own glow (front faces only).
    return float4(ph_gi_bounce(alb, float3(1.0, 0.95, 0.85), vis, fill + probe) + (back ? float3(0.0) : emit), back ? 1.0 : 0.0);
}
// DDGI probes (world mode, p.poff != 0): the layout and math are ph_ddgi.h's (ahead of this
// source), shared with the HLSL backends; the section is at p.poff from the sun binding.
float3x3 inv3(float3 a, float3 b, float3 c) {
    // The inverse of the matrix with rows a, b, c: its columns are b x c, c x a, a x b over
    // the determinant.
    float3 x = cross(b, c), y = cross(c, a), z = cross(a, b);
    return float3x3(x, y, z) * (1.0 / dot(a, x));
}
// The frame's header: ray space (x z, y z, z for target pixel (x, y) at view depth z) to
// world, A^-1 (r - t), with the camera; the grid's corner round the camera and the spacing;
// the target's size.
kernel void ph_rt_ddgi_frame(device const packed_float3* verts [[buffer(6)]], constant GiP& p [[buffer(7)]],
                             device float4* sunr [[buffer(8)]]) {
    device const float* x = (device const float*)verts + p.xoff;
    float3 a0 = float3(x[0], x[1], x[2]), a1 = float3(x[4], x[5], x[6]), a2 = float3(x[8], x[9], x[10]);
    float3 tt = float3(x[3], x[7], x[11]);
    float3x3 ai = inv3(a0, a1, a2);
    float3 cam = -(ai * tt);
    device float4* h = (device float4*)((device uchar*)sunr + p.poff);
    float3x3 r = transpose(ai);
    h[0] = float4(r[0], cam.x); h[1] = float4(r[1], cam.y); h[2] = float4(r[2], cam.z);
    float3 c0 = floor(cam / p.pspace) - float3(float(PH_DDGI_PX / 2u), float(PH_DDGI_PY / 2u), float(PH_DDGI_PZ / 2u));
    bool ok = all(isfinite(cam)) && all(isfinite(r[0])) && all(isfinite(r[1])) && all(isfinite(r[2]));
    h[3] = float4(c0 * p.pspace, ok ? p.pspace : 0.0);
    h[4] = float4(2.0 * p.cx, 2.0 * p.cy, 0.0, 0.0);
}
// One probe a threadgroup (one in PH_DDGI_STRIDE a frame), one ray a thread: the light its
// rays bring (gi_hit_light, as the screen rays), projected and blended into its running mean.
kernel void ph_rt_ddgi_update(raytracing::instance_acceleration_structure as [[buffer(3)]],
                              device const uint* tags [[buffer(4)]], device const uint* idx [[buffer(5)]],
                              device const packed_float3* verts [[buffer(6)]], constant GiP& p [[buffer(7)]],
                              device float4* sunr [[buffer(8)]],
                              device const packed_float3* averts [[buffer(9)]], device const uint* aidx [[buffer(10)]],
                              uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float4 acc[4][PH_DDGI_RAYS];
    threadgroup float2 dacc[4][PH_DDGI_RAYS];
    device float4* h = (device float4*)((device uchar*)sunr + p.poff);
    float s = h[3].w;
    uint j = g * PH_DDGI_STRIDE + (p.frame % PH_DDGI_STRIDE);
    if (s <= 0.0 || j >= PH_DDGI_PX * PH_DDGI_PY * PH_DDGI_PZ) return;
    int3 c = ph_ddgi_cell(j, int3(round(h[3].xyz / s)));
    device float4* pr = h + PH_DDGI_HEADER_BYTES / 16u + j * (PH_DDGI_PROBE_BYTES / 16u);
    float tag = ph_ddgi_tag(c);
    // The whole group returns together, before any barrier.
    if (ph_ddgi_rest(pr[0], pr[2], tag, g, p.frame)) return;
    float3 pw = (float3(c) + 0.5) * s;
    device const float* x = (device const float*)verts + p.xoff;
    float4 t0 = float4(x[0], x[1], x[2], x[3]), t1 = float4(x[4], x[5], x[6], x[7]), t2 = float4(x[8], x[9], x[10], x[11]);
    float3 o = float3(dot(t0, float4(pw, 1.0)), dot(t1, float4(pw, 1.0)), dot(t2, float4(pw, 1.0)));
    float3 d = ph_ddgi_dir(t, gi_hash(p.frame * 7919u + j));
    // World to ray space: the ray's parameter stays in world units.
    float3 dr = float3(dot(t0.xyz, d), dot(t1.xyz, d), dot(t2.xyz, d));
    raytracing::ray q(o, dr, 0.0, p.tmax);
    raytracing::intersector<raytracing::triangle_data, raytracing::instancing> it;
    it.assume_geometry_type(raytracing::geometry_type::triangle);
    it.force_opacity(raytracing::forced_opacity::opaque);
    auto hit = it.intersect(q, as);
    float3 sr = sunr[0].xyz;
    bool real_sun = dot(sr, sr) > 0.0;
    float3 sun = real_sun ? normalize(r2v(sr, p)) : float3(p.sun);
    float3 sun_r = real_sun ? sr : v2r(sun, p);
    float4 L = float4(float3(p.sky), 0.0);
    if (hit.type != raytracing::intersection_type::none)
        L = gi_hit_light(hit.instance_id, hit.geometry_id, hit.primitive_id, o + dr * hit.distance, r2v(dr, p),
                         tags, idx, verts, averts, aidx, p, sunr, sun, sun_r, float3(0.0), as);
    // How far the ray went, in spacings, for the depth harmonics: at most 32 (a miss counts as
    // far; the test only asks about surfaces within two spacings, and squares stay in a half).
    float rd = min((hit.type != raytracing::intersection_type::none ? hit.distance : p.tmax) / s, 32.0);
    for (uint e = 0u; e < 4u; e++) {
        acc[e][t] = float4(ph_ddgi_project(L.rgb, d, e), e == 0u ? L.w : 0.0);
        dacc[e][t] = ph_ddgi_depth_project(rd, d, e);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = PH_DDGI_RAYS / 2u; m > 0u; m >>= 1) {
        if (t < m) for (uint e = 0u; e < 4u; e++) { acc[e][t] += acc[e][t + m]; dacc[e][t] += dacc[e][t + m]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t != 0u) return;
    bool same = pr[0].w == tag && pr[2].w > 0.0;
    float n = same ? min(pr[2].w + 1.0, 32.0) : 1.0;
    float a = 1.0 / n;
    float back = acc[0][0].w / float(PH_DDGI_RAYS);
    pr[0] = float4(same ? mix(pr[0].rgb, acc[0][0].rgb, a) : acc[0][0].rgb, tag);
    pr[1] = float4(same ? mix(pr[1].rgb, acc[1][0].rgb, a) : acc[1][0].rgb, same ? mix(pr[1].w, back, a) : back);
    pr[2] = float4(same ? mix(pr[2].rgb, acc[2][0].rgb, a) : acc[2][0].rgb, n);
    pr[3] = float4(same ? mix(pr[3].rgb, acc[3][0].rgb, a) : acc[3][0].rgb, 0.0);
    // The depth harmonics, as halves (ph_ddgi.h): (distance, squared) a coefficient.
    uint4 old = as_type<uint4>(pr[4]);
    uint4 nd;
    for (uint e = 0u; e < 4u; e++) {
        float2 o2 = float2(as_type<half2>(old[e]));
        float2 m = same ? mix(o2, dacc[e][0], a) : dacc[e][0];
        nd[e] = as_type<uint>(half2(clamp(m, -65000.0, 65000.0)));
    }
    pr[4] = as_type<float4>(nd);
}
kernel void ph_rt_gi(device const float4* gpos [[buffer(0)]], device const float4* guide [[buffer(1)]],
                     device uint2* radiance [[buffer(2)]],
                     raytracing::instance_acceleration_structure as [[buffer(3)]],
                     device const uint* tags [[buffer(4)]], device const uint* idx [[buffer(5)]],
                     device const packed_float3* verts [[buffer(6)]], constant GiP& p [[buffer(7)]],
                     device float4* sunr [[buffer(8)]],
                     device const packed_float3* averts [[buffer(9)]], device const uint* aidx [[buffer(10)]],
                     uint2 t [[thread_position_in_grid]])
{
    uint2 px = t;
    if (p.rays_x4 < 2u) { uint o = p.frame & 3u; px = t * 2u + uint2(o & 1u, o >> 1); }
    else if (p.rays_x4 < 4u) { px = uint2(t.x * 2u + ((t.y + p.frame) & 1u), t.y); }
    if (px.x >= p.size.x || px.y >= p.size.y) return;
    uint i = px.y * p.size.x + px.x;
    float4 g = gpos[i];
    if (g.w < 0.0) return;
    float3 n = n2v(guide[i].xyz, p);
    uint h = gi_hash(i * 9781u + p.frame * 6271u);
    float u1 = float(h & 0xffffu) / 65536.0, u2 = float(h >> 16) / 65536.0;
    float3 b1 = normalize(abs(n.x) > 0.5 ? cross(n, float3(0, 1, 0)) : cross(n, float3(1, 0, 0)));
    float3 b2 = cross(n, b1);
    float r = sqrt(u1), a = 6.2831853 * u2;
    float3 dv = r * cos(a) * b1 + r * sin(a) * b2 + sqrt(max(0.0, 1.0 - u1)) * n;
    raytracing::ray q(g.xyz, v2r(dv, p), 0.02 + 0.004 * g.w, p.tmax);
    raytracing::intersector<raytracing::triangle_data, raytracing::instancing> it;
    it.assume_geometry_type(raytracing::geometry_type::triangle);
    it.force_opacity(raytracing::forced_opacity::opaque);
    auto hit = it.intersect(q, as);
    // The light shaders' sun direction in ray space where they stored one (else the stand-in).
    float3 sr = sunr[0].xyz;
    bool real_sun = dot(sr, sr) > 0.0;
    float3 sun = real_sun ? normalize(r2v(sr, p)) : float3(p.sun);
    float3 sun_r = real_sun ? sr : v2r(sun, p);
    float3 L = float3(0.0);
    if (hit.type != raytracing::intersection_type::none) {
        L = gi_hit_light(hit.instance_id, hit.geometry_id, hit.primitive_id, g.xyz + q.direction * hit.distance, dv,
                         tags, idx, verts, averts, aidx, p, sunr, sun, sun_r, float3(0.0), as).xyz;
    } else {
        L = float3(p.sky);
    }
    radiance[i] = uint2(as_type<uint>(half2(half(L.x), half(L.y))), as_type<uint>(half2(half(L.z), half(1.0))));
    // Visibility (ambient occlusion) for the game to darken by: 1 with nothing within ao_r
    // (view units) along the ray, falling to 0 for a hit at the surface. Accumulated per grid
    // pixel (a 16-frame running mean, restarted where the depth moved), into this pixel and
    // the block-mates the ray stands for when they are the same surface, so every pixel
    // takes a sample every frame.
    if (p.voff != 0u) {
        float v = 1.0;
        float3 ov = r2v(g.xyz, p);
        if (hit.type != raytracing::intersection_type::none) {
            float d = length(r2v(g.xyz + q.direction * hit.distance, p) - ov);
            // Hits right at the origin are the surface itself (acne), not an occluder.
            v = d < 0.01 * ov.z ? 1.0 : saturate(d / p.ao_r);
        }
        // The pixel's own sun term (N.L times a shadow ray), for the game to tell how much of
        // its colour is direct light: occlusion darkens only the rest.
        float sl = dot(n, sun);
        if (sl > 0.0) {
            raytracing::ray s0(g.xyz, sun_r, 0.02 + 0.004 * g.w, 250.0);
            raytracing::intersector<raytracing::instancing> s0i;
            s0i.assume_geometry_type(raytracing::geometry_type::triangle);
            s0i.force_opacity(raytracing::forced_opacity::opaque);
            s0i.accept_any_intersection(true);
            if (s0i.intersect(s0, as).type != raytracing::intersection_type::none) sl = 0.0;
        } else {
            sl = 0.0;
        }
        device float4* vs = (device float4*)((device uchar*)sunr + p.voff);
        uint2 b0 = p.rays_x4 < 2u ? t * 2u : px;
        uint nb = p.rays_x4 < 2u ? 4u : 1u;
        for (uint k = 0u; k < nb; k++) {
            uint2 bp = b0 + uint2(k & 1u, k >> 1);
            if (bp.x >= p.size.x || bp.y >= p.size.y) continue;
            uint j = bp.y * p.size.x + bp.x;
            float4 gj = gpos[j];
            if (gj.w < 0.0 || abs(gj.w - g.w) > 0.05 * g.w) continue;
            float4 h = vs[j];
            bool same = h.z > 0.0 && abs(h.z - gj.w) < 0.03 * gj.w;
            // w counts the samples behind it (to 16): the game weights a fresh restart less
            // than its settled neighbours, so a restarted pixel's one ray doesn't show as a speck.
            float nn = same ? min(h.w + 1.0, 16.0) : 1.0;
            vs[j] = float4(same ? mix(h.xy, float2(v, sl), 1.0 / nn) : float2(v, sl), gj.w, nn);
        }
    }
    // Reflections (p.roff != 0, `PH_RT_REFLECT`): where the game stored a gloss for this grid
    // pixel (the section's x, its screen-space reflection's own gloss), one ray about the
    // mirror direction, spread by a roughness from that gloss. The light it brings back is the
    // hit's sun bounce and glow plus a share of sky light on its albedo (the hit's own fill),
    // with weight 1 for a hit and 0 for a miss (the game keeps its fallback there). A running
    // mean (to 8 samples, restarted where the depth moved) into this pixel and the block-mates
    // the ray stands for on the same surface, as half4 in zw; y is the depth it was taken at.
    if (p.roff != 0u) {
        device uint4* rs = (device uint4*)((device uchar*)sunr + p.roff);
        float gl = as_type<float>(rs[i].x);
        // Water (ph_refl_water): the surface on this pixel's ray (ray space is linear along it,
        // so the G-buffer point scaled by the depths), its plane from the right and lower grid
        // pixels' water surfaces; a mirror of PH_REFL_WATER_GLOSS. Without both, no ray.
        bool water = ph_refl_water(gl);
        float3 ro = g.xyz, rn = n;
        float rz = g.w;
        if (water) {
            rz = -gl;
            ro = g.xyz * (rz / max(g.w, 1e-6));
            uint2 pa = uint2(px.x + 1u < p.size.x ? px.x + 1u : px.x - 1u, px.y);
            uint2 pb = uint2(px.x, px.y + 1u < p.size.y ? px.y + 1u : px.y - 1u);
            uint ia = pa.y * p.size.x + pa.x, ib = pb.y * p.size.x + pb.x;
            float wa = as_type<float>(rs[ia].x), wb = as_type<float>(rs[ib].x);
            float4 ga = gpos[ia], gb = gpos[ib];
            water = ia != i && ib != i && ph_refl_water(wa) && ph_refl_water(wb) && ga.w > 0.0 && gb.w > 0.0;
            if (water) {
                float3 v0 = r2v(ro, p);
                float3 va = r2v(ga.xyz * (-wa / ga.w), p), vb = r2v(gb.xyz * (-wb / gb.w), p);
                rn = cross(va - v0, vb - v0);
                water = all(isfinite(rn)) && dot(rn, rn) > 0.0;
                if (water) {
                    rn = normalize(rn);
                    if (dot(rn, v0) > 0.0) rn = -rn; // towards the camera
                    gl = PH_REFL_WATER_GLOSS;
                }
            }
        }
        if (gl > 0.02 && isfinite(gl)) {
            float3 vv = normalize(r2v(ro, p));
            float rough = ph_refl_rough(gl);
            uint hr = gi_hash(h ^ 0x9e3779b9u);
            float3 jit = float3(float(hr & 0x3ffu) / 1023.0, float((hr >> 10) & 0x3ffu) / 1023.0, float(hr >> 20) / 4095.0) * 2.0 - 1.0;
            float3 rd = normalize(reflect(vv, rn) + rough * jit);
            float up = dot(rd, rn);
            if (up < 0.02) rd = normalize(rd + rn * (0.02 - up));
            raytracing::ray rq(ro, v2r(rd, p), 0.02 + 0.004 * rz, p.tmax * 4.0);
            raytracing::intersector<raytracing::triangle_data, raytracing::instancing> ri;
            ri.assume_geometry_type(raytracing::geometry_type::triangle);
            ri.force_opacity(raytracing::forced_opacity::opaque);
            float4 R = float4(0.0);
            if (gl >= PH_REFL_MIN_GLOSS) {
                auto rh = ri.intersect(rq, as);
                if (rh.type != raytracing::intersection_type::none) {
                    float4 hl = gi_hit_light(rh.instance_id, rh.geometry_id, rh.primitive_id, ro + rq.direction * rh.distance, rd,
                                             tags, idx, verts, averts, aidx, p, sunr, sun, sun_r, float3(0.3), as);
                    R = float4(hl.xyz, 1.0);
                }
            }
            uint2 b0 = p.rays_x4 < 2u ? t * 2u : px;
            uint nb = p.rays_x4 < 2u ? 4u : 1u;
            for (uint k = 0u; k < nb; k++) {
                uint2 bp = b0 + uint2(k & 1u, k >> 1);
                if (bp.x >= p.size.x || bp.y >= p.size.y) continue;
                uint j = bp.y * p.size.x + bp.x;
                float4 gj = gpos[j];
                uint4 o = rs[j];
                // A block-mate on the same surface: the water's own depth for water.
                float dj = water ? -as_type<float>(o.x) : gj.w;
                if (gj.w < 0.0 || (water != ph_refl_water(as_type<float>(o.x))) || abs(dj - rz) > 0.05 * rz) continue;
                float od = as_type<float>(o.y);
                float4 prev = float4(float2(as_type<half2>(o.z)), float2(as_type<half2>(o.w)));
                bool same = od > 0.0 && abs(od - dj) < 0.03 * dj && all(isfinite(prev));
                // The count rides in the hit weight's integer part (0..7), the weight in its
                // fraction scaled to 0.875 (so 1 stays below the next count).
                float cnt = same ? floor(prev.w) : 0.0;
                float pw = same ? (prev.w - cnt) / 0.875 : 0.0;
                float nn = min(cnt + 1.0, 8.0);
                float3 rgb = same ? mix(prev.rgb, R.rgb, 1.0 / nn) : R.rgb;
                float wv = same ? mix(pw, R.w, 1.0 / nn) : R.w;
                rs[j] = uint4(o.x, as_type<uint>(dj), as_type<uint>(half2(half(rgb.x), half(rgb.y))),
                              as_type<uint>(half2(half(rgb.z), half(min(nn, 7.0) + wv * 0.875))));
            }
        }
    }
}
";

/// The GI passes' buffers (rt-vk's, exported to Metal) and this frame's constants.
pub struct GiTrace {
    /// Bindings 9 (positions), 10 and 11 (guides by parity), 12 (radiance) and 6 (the depth
    /// the light shaders store, zeroed after each frame's rays).
    pub gpos: Buffer,
    pub guide: [Buffer; 2],
    pub radiance: Buffer,
    pub depth: Buffer,
    /// The light shaders' exchange buffer and the byte offset of the sun direction in it.
    pub sun: (Buffer, usize),
    pub params: GiParams,
    /// This frame's parity, set by the prepare pass; `None` once traced.
    pub pending: Option<u32>,
    kernel: Option<Kernel>,
    /// The DDGI probes' kernels (the frame's header, then the probes' rays).
    ddgi: Option<(Kernel, Kernel)>,
    starts: [Option<Buffer>; SLOTS],
}

impl GiTrace {
    #[must_use]
    pub fn new(
        gpos: Buffer,
        guide: [Buffer; 2],
        radiance: Buffer,
        depth: Buffer,
        sun: (Buffer, usize),
        params: GiParams,
    ) -> Self {
        Self {
            gpos,
            guide,
            radiance,
            depth,
            sun,
            params,
            pending: None,
            kernel: None,
            ddgi: None,
            starts: Default::default(),
        }
    }
}

impl State {
    #[must_use]
    pub fn new(device: Device) -> Self {
        let mut meshes = GpuMeshes::new(device.clone());
        meshes.set_rebuild_every(rebuild_every());
        meshes.set_buckets(
            std::env::var("PH_RT_BUCKETS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(BUCKETS),
        );
        let world = super::world_vp().and_then(|_| {
            WorldMeshes::new(device.clone())
                .inspect_err(|e| eprintln!("[rt] world structures: {e}"))
                .ok()
                .map(|mut w| {
                    // PH_RT_WORLD_STATIC=1: only kept (rigid) meshes cast ray-traced shadows.
                    // Through the runtime's table, where a game can set it at start (crate::env::set).
                    w.set_static_only(env_is("PH_RT_WORLD_STATIC", "1"));
                    // PH_RT_WORLD_SHARED=0: a bottom level per copy instead of one per mesh.
                    w.set_shared(!std::env::var("PH_RT_WORLD_SHARED").is_ok_and(|v| v == "0"));
                    w
                })
        });
        Self {
            meshes,
            world,
            device,
            cap: None,
            cap_len: 0,
            idx: Default::default(),
            idx_len: [0; SLOTS],
            slot: 0,
            f: Frame::default(),
            external: false,
            req: None,
            req_cap: 0,
            vis: None,
            queue: None,
            kernel: None,
            args_kernel: None,
            args: None,
            event: None,
            inflight: Vec::new(),
            gpu_s: [0.0; 3],
            gi: None,
            traces: 0,
            clear: None,
        }
    }

    /// The backend's buffers: the capture buffer (`cap_verts` vertices of 12 bytes), the
    /// request buffer (`req_cap` rays after its header) and the visibility words.
    pub fn set_buffers(
        &mut self,
        cap: Buffer,
        cap_verts: u32,
        req: Buffer,
        req_cap: u32,
        vis: Buffer,
    ) {
        self.cap = Some(cap);
        self.cap_len = cap_verts;
        self.external = true;
        self.req = Some(req);
        self.req_cap = req_cap;
        self.vis = Some(vis);
    }

    /// The backend's shared event (a Vulkan timeline semaphore's `MTLSharedEvent`): traces
    /// then wait for and signal it on the GPU instead of waiting on the CPU.
    pub fn set_event(&mut self, event: Event) {
        self.event = Some(event);
    }

    /// The backend's own command queue: traces go on it, behind the Vulkan work.
    pub fn set_queue(&mut self, queue: Queue) {
        self.queue = Some(queue);
    }

    /// Waits for every command buffer this state committed (for the backend replacing its
    /// buffers).
    pub fn wait_idle(&mut self) {
        for (cb, _) in &self.inflight {
            cb.waitUntilCompleted();
        }
    }

    fn buffer(&self, bytes: usize, opts: MTLResourceOptions) -> Option<Buffer> {
        self.device.newBufferWithLength_options(bytes.max(16), opts)
    }

    /// Takes a scene draw into this frame's geometry. `None` when it stays out (another depth
    /// target, the frame's structure already built, or no room; the next frame then has more).
    pub fn capture(
        &mut self,
        vertex_count: u32,
        indices: Option<&[u32]>,
        strip: bool,
        depth: u32,
    ) -> Option<Captured> {
        self.capture_with(vertex_count, indices, strip, depth, 0, false)
    }

    /// [`Self::capture`] with the draw's material for GI's hits on it (packed RGBA8 albedo, A
    /// nonzero when known; [`super::material`]). With `may_skip` (the backend can draw it with
    /// the game's own vertex program), a draw of a kept mesh with an arena copy isn't captured
    /// ([`Captured::uncaptured`]) once another draw this frame has been, which leaves the
    /// frame's transform.
    pub fn capture_with(
        &mut self,
        vertex_count: u32,
        indices: Option<&[u32]>,
        strip: bool,
        depth: u32,
        material: u32,
        may_skip: bool,
    ) -> Option<Captured> {
        if self.cap.is_none() || self.idx[self.slot].is_none() {
            self.grow();
        }
        let world = &self.world;
        let arena = |key| world.as_ref().is_some_and(|w| w.arena_of(key).is_some());
        let room = Room {
            verts: self.cap_len.saturating_sub(XFORM_VERTS),
            idxs: self.idx_len[self.slot],
            world: world.is_some(),
            arena: &arena,
        };
        let buf = self.idx[self.slot].as_ref();
        let d = Draw {
            vertex_count,
            indices,
            strip,
            depth,
            material,
            may_skip,
        };
        self.f.capture(&d, &room, |start, len| {
            let buf = buf?;
            // SAFETY: the slot's index list holds `room.idxs` u32s (the capture checked the
            // draw fits), is shared storage, and no GPU work reads this slot until the frame
            // that writes it is encoded (SLOTS is more than the frames the backend keeps in
            // flight).
            Some(unsafe {
                std::slice::from_raw_parts_mut(
                    buf.contents().as_ptr().cast::<u32>().add(start),
                    len,
                )
            })
        })
    }

    /// (Re)allocates the capture buffer and this slot's index list at the wanted sizes.
    fn grow(&mut self) {
        if !self.external && (self.cap.is_none() || self.cap_len < self.f.want_verts) {
            self.cap = self.buffer(
                self.f.want_verts as usize * 12,
                MTLResourceOptions::StorageModePrivate,
            );
            self.cap_len = if self.cap.is_some() {
                self.f.want_verts
            } else {
                0
            };
        }
        let s = self.slot;
        if self.idx[s].is_none() || self.idx_len[s] < self.f.want_idxs {
            self.idx[s] = self.buffer(
                self.f.want_idxs as usize * 4,
                MTLResourceOptions::StorageModeShared,
            );
            self.idx_len[s] = if self.idx[s].is_some() {
                self.f.want_idxs
            } else {
                0
            };
        }
    }

    /// A captured draw has been encoded: its triangles are on the GPU's way to the build.
    pub fn note_encoded(&mut self, idx_end: u32) {
        self.f.encoded = self.f.encoded.max(idx_end);
    }

    /// Whether the next tracing draw needs [`Self::build`] first.
    #[must_use]
    pub const fn needs_build(&self) -> bool {
        !self.f.built
    }

    /// Encodes this frame's structures into `cb` (no other encoder open) over the draws
    /// within the encoded indices ([`GpuMeshes`]: stable draws' buckets refitted, or rebuilt
    /// when their draws change or every [`REBUILD_EVERY`] frames; the rest rebuilt), then the
    /// instance level. With nothing
    /// captured the frame has no structure and its rays all see the light. Returns whether it
    /// encoded anything.
    pub fn build(&mut self, cb: &ProtocolObject<dyn MTLCommandBuffer>) -> bool {
        if !self.needs_build() {
            return false;
        }
        self.f.built = true;
        if let (Some(vb), Some(ib)) = (self.cap.clone(), self.idx[self.slot].clone()) {
            let draws: Vec<_> = occurrences(&self.f.draws, self.f.encoded).collect();
            // A mesh drawn more than once a frame: which draw is which can change between
            // frames, so it goes in the structure rebuilt every frame.
            let mut many = std::collections::HashMap::<u64, u32>::new();
            for ((key, _), _) in &draws {
                *many.entry(*key).or_default() += 1;
            }
            if let Some(w) = self.world.as_mut() {
                let off = xform_offset(self.cap_len);
                w.set_matrices(&vb, off);
                for &(k, m) in &self.f.uncaptured {
                    w.add_uncaptured(k, m);
                }
                // A draw's model slot is its place in the frame's draws (found by first index).
                let slots: std::collections::HashMap<u32, u32> = self
                    .f
                    .draws
                    .iter()
                    .enumerate()
                    .map(|(i, d)| (d.1, i as u32))
                    .collect();
                for ((key, n), (start, tris, base, vc, material)) in draws {
                    w.add(&WorldDraw {
                        // Each copy its own draw (copies whose model matrix isn't their own
                        // disagree in object space), all sharing one bottom level.
                        key: key ^ u64::from(n).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                        group: key,
                        slot: slots.get(&start).copied().unwrap_or(NO_SLOT),
                        vertices: &vb,
                        vertex_offset: base as usize * 12,
                        vertex_count: vc,
                        indices: &ib,
                        index_offset: start as usize * 4,
                        triangles: tris,
                        volatile: false,
                        material,
                    });
                }
                return w.encode(cb).inspect_err(|e| eprintln!("[rt] {e}")).is_ok();
            }
            for ((key, n), (start, tris, _, _, _)) in draws {
                let mesh = GpuMesh {
                    key: key ^ u64::from(n).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                    vertices: &vb,
                    vertex_offset: 0,
                    indices: &ib,
                    index_offset: start as usize * 4,
                    triangles: tris,
                    volatile: many.get(&key).is_some_and(|c| *c > 1),
                    tag: start,
                };
                self.meshes.add(&mesh);
            }
        }
        self.meshes
            .encode(cb)
            .inspect_err(|e| eprintln!("[rt] {e}"))
            .is_ok()
    }

    /// Traces the rays filed since the last call (their count is the request buffer's first
    /// word, which it then sets back to 0), against a structure over every triangle captured
    /// so far. With the shared event, first waits on the GPU for it to reach `wait` (the
    /// backend's submit that filed the rays) and afterwards signals `signal`; nothing waits on
    /// the CPU. Without one, the backend has waited for its work and this waits for its own.
    /// Returns whether it committed its command buffer (and so signals `signal`).
    pub fn trace(&mut self, wait: u64, signal: u64) -> bool {
        let (Some(req), Some(vis)) = (self.req.clone(), self.vis.clone()) else {
            return false;
        };
        if self.queue.is_none() {
            self.queue = self.device.newCommandQueue();
        }
        if self.kernel.is_none() {
            self.kernel = self.make_kernel("ph_rt_trace");
        }
        if self.args_kernel.is_none() {
            self.args_kernel = self.make_kernel("ph_rt_args");
        }
        if self.args.is_none() {
            self.args = self.buffer(16, MTLResourceOptions::StorageModePrivate);
        }
        let (Some(queue), Some(kernel), Some(args_kernel), Some(args)) = (
            self.queue.clone(),
            self.kernel.clone(),
            self.args_kernel.clone(),
            self.args.clone(),
        ) else {
            return false;
        };
        let event = self.event.clone();
        let wait_on = |cb: &ProtocolObject<dyn MTLCommandBuffer>| {
            if let Some(ev) = &event {
                cb.encodeWaitForEvent_value(ProtocolObject::<dyn MTLEvent>::from_ref(&**ev), wait);
            }
        };
        self.note_encoded(self.f.idxs);
        // The build in a command buffer of its own (timed on its own), before the trace's.
        if self.needs_build()
            && let Some(bcb) = queue.commandBuffer()
        {
            wait_on(&bcb);
            self.build(&bcb);
            bcb.commit();
            self.inflight.push((bcb, 0));
        }
        let Some(cb) = queue.commandBuffer() else {
            return false;
        };
        wait_on(&cb);
        let cap = self.req_cap;
        let traced = self.tlas().is_some();
        if let Some(accel) = self.tlas()
            && let Some(enc) = cb.computeCommandEncoder()
        {
            enc.setLabel(Some(&objc2_foundation::NSString::from_str(
                "rt: shadow rays",
            )));
            self.use_resources(&enc);
            // SAFETY: buffer indices and the cap's bytes match the kernels' arguments; the cap
            // lives until the bytes are copied by the call; the indirect arguments are the three
            // u32s ph_rt_args writes first.
            unsafe {
                enc.setComputePipelineState(&args_kernel);
                enc.setBuffer_offset_atIndex(Some(&req), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&args), 0, 1);
                enc.setBytes_length_atIndex(std::ptr::NonNull::from(&cap).cast(), 4, 2);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                );
                enc.setComputePipelineState(&kernel);
                enc.setBuffer_offset_atIndex(Some(&req), REQUEST_HEADER, 0);
                enc.setBuffer_offset_atIndex(Some(&vis), 0, 1);
                enc.setBuffer_offset_atIndex(Some(&req), 0, 2);
                enc.setAccelerationStructure_atBufferIndex(Some(accel), 3);
                enc.setBytes_length_atIndex(std::ptr::NonNull::from(&cap).cast(), 4, 4);
                enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    &args,
                    0,
                    MTLSize { width: 64, height: 1, depth: 1 },
                );
            }
            enc.endEncoding();
        }
        // The request list starts empty again for the next draw.
        if let Some(blit) = cb.blitCommandEncoder() {
            blit.fillBuffer_range_value(&req, objc2_foundation::NSRange::new(0, 4), 0);
            if let Some((off, len)) = self.clear.take()
                && off + len <= vis.length()
            {
                blit.fillBuffer_range_value(&vis, objc2_foundation::NSRange::new(off, len), 0);
            }
            blit.endEncoding();
        }
        let gi_cb = self.encode_gi(&queue);
        let last = gi_cb.as_ref().unwrap_or(&cb);
        if let Some(ev) = &event {
            last.encodeSignalEvent_value(ProtocolObject::<dyn MTLEvent>::from_ref(&**ev), signal);
        }
        cb.commit();
        if let Some(g) = &gi_cb {
            g.commit();
        }
        if event.is_none() {
            last.waitUntilCompleted();
        }
        self.inflight.push((cb, 1));
        if let Some(gcb) = gi_cb {
            self.inflight.push((gcb, 2));
        }
        self.traces += u32::from(traced);
        true
    }

    /// Has the next trace zero `len` bytes of the visibility buffer from `off` once its rays are
    /// done (where the next frame files, when frames read the frame before's results).
    pub const fn set_clear(&mut self, off: usize, len: usize) {
        self.clear = Some((off, len));
    }

    /// Drops the command buffers the GPU has finished, adding their GPU time to `gpu_s`. One
    /// that failed is logged (the first few) rather than kept: before, only `PH_RT_LOG` frames
    /// pruned the list, so without it every frame's buffers (and what they hold) stayed alive.
    fn prune(&mut self) {
        static FAILED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        self.inflight.retain(|(cb, slot)| match cb.status() {
            MTLCommandBufferStatus::Completed => {
                self.gpu_s[*slot] += (cb.GPUEndTime() - cb.GPUStartTime()).max(0.0);
                false
            }
            MTLCommandBufferStatus::Error => {
                if FAILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                    let what = ["build", "trace", "GI"][*slot];
                    let why = cb
                        .error()
                        .map_or_else(|| "no error given".to_owned(), |e| e.to_string());
                    eprintln!("[rt] Metal {what} command buffer failed: {why}");
                }
                false
            }
            _ => true,
        });
    }

    /// Command buffers still held (committed and not yet seen finished).
    #[cfg(test)]
    pub(crate) const fn inflight_len(&self) -> usize {
        self.inflight.len()
    }

    /// GPU seconds of this state's finished builds, traces and GI rays since the last call.
    pub fn take_gpu_seconds(&mut self) -> [f64; 3] {
        self.prune();
        std::mem::take(&mut self.gpu_s)
    }

    /// Hands the GI passes' buffers over ([`GiTrace`]).
    pub fn set_gi(&mut self, gi: GiTrace) {
        self.gi = Some(gi);
    }

    /// The GI prepare pass for `frame` (parity `parity`) is in the backend's submit before the
    /// next trace: that trace also traces its rays.
    pub fn gi_frame(&mut self, frame: u32, parity: u32) {
        if let Some(g) = self.gi.as_mut() {
            g.params.frame = frame;
            g.pending = Some(parity);
        }
    }

    /// A command buffer tracing the pending GI frame's rays, or `None` with nothing pending or
    /// no structure. Not committed; commit it after the trace's.
    fn encode_gi(&mut self, queue: &Queue) -> Option<CommandBuffer> {
        let parity = self.gi.as_mut()?.pending.take()?;
        if self.gi.as_ref()?.kernel.is_none() {
            let k = self.make_kernel_from(&gi_source(), "ph_rt_gi");
            self.gi.as_mut()?.kernel = k;
        }
        if self.world.is_some()
            && self.gi.as_ref()?.params.poff != 0
            && self.gi.as_ref()?.ddgi.is_none()
        {
            let src = gi_source();
            let f = self.make_kernel_from(&src, "ph_rt_ddgi_frame");
            let u = self.make_kernel_from(&src, "ph_rt_ddgi_update");
            self.gi.as_mut()?.ddgi = f.zip(u);
        }
        let slot = self.slot;
        // Per instance, where its geometries' first indices start in the list (offset by the
        // instance count); then those first indices.
        // In world mode, the world meshes' hit table instead.
        let starts: Vec<u32> = if let Some(w) = &self.world {
            w.hit_table().to_vec()
        } else {
            let (first, tags) = self.meshes.tags();
            let n = first.len() as u32;
            first
                .iter()
                .map(|f| f + n)
                .chain(tags.iter().copied())
                .collect()
        };
        let bytes = (starts.len() * 4).max(16);
        let need = self.gi.as_ref()?.starts[slot]
            .as_ref()
            .is_none_or(|b| b.length() < bytes);
        if need {
            let b = self.buffer(bytes * 2, MTLResourceOptions::StorageModeShared);
            self.gi.as_mut()?.starts[slot] = b;
        }
        let tlas = self.tlas()?;
        let (vb, ib) = (self.cap.as_ref()?, self.idx[slot].as_ref()?);
        let g = self.gi.as_ref()?;
        let (kernel, sb) = (g.kernel.as_ref()?, g.starts[slot].as_ref()?);
        // SAFETY: the slot's starts buffer holds `bytes` (checked); the GPU reads this slot's
        // only after this frame's commit.
        unsafe {
            std::ptr::copy_nonoverlapping(
                starts.as_ptr(),
                sb.contents().as_ptr().cast::<u32>(),
                starts.len(),
            );
        }
        // No event wait: it runs after the trace's command buffer on the same queue, which
        // waited, so its GPU time is the GI rays' own.
        let cb = queue.commandBuffer()?;
        let enc = cb.computeCommandEncoder()?;
        enc.setLabel(Some(&objc2_foundation::NSString::from_str("rt: GI rays")));
        self.use_resources(&enc);
        let mut p = g.params;
        // World mode: hit normals through the world meshes' records and the frame's matrices.
        p.pad = if self.world.is_some() { 1.0 } else { 0.0 };
        p.xoff = (xform_offset(self.cap_len) / 4) as u32;
        let [w, h] = p.size;
        let grid = match p.rays_x4 {
            4.. => [w, h],
            2 | 3 => [w.div_ceil(2), h],
            _ => [w.div_ceil(2), h.div_ceil(2)],
        };
        // SAFETY: indices and the constants' bytes match ph_rt_gi's arguments; `p` lives
        // through the call.
        unsafe {
            enc.setComputePipelineState(kernel);
            enc.setBuffer_offset_atIndex(Some(&g.gpos), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&g.guide[(parity & 1) as usize]), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&g.radiance), 0, 2);
            enc.setAccelerationStructure_atBufferIndex(Some(tlas), 3);
            enc.setBuffer_offset_atIndex(Some(sb), 0, 4);
            enc.setBuffer_offset_atIndex(Some(ib), 0, 5);
            enc.setBuffer_offset_atIndex(Some(vb), 0, 6);
            enc.setBuffer_offset_atIndex(Some(&g.sun.0), g.sun.1, 8);
            let (av, ai) = self
                .world
                .as_ref()
                .and_then(|w| w.arena())
                .map_or((vb, ib), |(v, i)| (v, i));
            enc.setBuffer_offset_atIndex(Some(av), 0, 9);
            enc.setBuffer_offset_atIndex(Some(ai), 0, 10);
            enc.setBytes_length_atIndex(
                std::ptr::NonNull::from(&p).cast(),
                size_of::<GiParams>(),
                7,
            );
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: grid[0] as usize,
                    height: grid[1] as usize,
                    depth: 1,
                },
                MTLSize {
                    width: 8,
                    height: 8,
                    depth: 1,
                },
            );
            // DDGI: the frame's header (camera, grid corner), then an eighth of the probes'
            // 32 rays each (same bindings; the serial encoder orders the two).
            if p.pad > 0.5
                && p.poff != 0
                && let Some((fk, uk)) = g.ddgi.as_ref()
            {
                let one = MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                };
                enc.setComputePipelineState(fk);
                enc.dispatchThreadgroups_threadsPerThreadgroup(one, one);
                enc.setComputePipelineState(uk);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: DDGI_PROBES / 8,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                );
            }
        }
        enc.endEncoding();
        // The light shaders store next frame's depths into a cleared buffer.
        if let Some(blit) = cb.blitCommandEncoder() {
            blit.fillBuffer_range_value(
                &g.depth,
                objc2_foundation::NSRange::new(0, g.depth.length()),
                0,
            );
            blit.endEncoding();
        }
        Some(cb)
    }

    fn make_kernel(&self, name: &str) -> Option<Kernel> {
        self.make_kernel_from(KERNEL, name)
    }

    fn make_kernel_from(&self, src: &str, name: &str) -> Option<Kernel> {
        let lib = self
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(src), None)
            .inspect_err(|e| eprintln!("[rt] {name}: {}", e.localizedDescription()))
            .ok()?;
        let f = lib.newFunctionWithName(&NSString::from_str(name))?;
        self.device
            .newComputePipelineStateWithFunction_error(&f)
            .inspect_err(|e| eprintln!("[rt] trace kernel: {}", e.localizedDescription()))
            .ok()
    }

    #[must_use]
    pub fn accel_ptr(&self) -> *mut c_void {
        self.tlas().map_or(std::ptr::null_mut(), |a| {
            std::ptr::from_ref(a).cast_mut().cast()
        })
    }

    /// The frame has been handed to the GPU: the next one starts empty, in the next slot, with
    /// the buffers a full frame wanted.
    pub fn end_frame(&mut self) {
        self.prune();
        self.f.end();
        self.slot = (self.slot + 1) % SLOTS;
        if self.cap.is_some() {
            self.grow();
        }
    }

    /// This frame's captured triangles, the last build's counts and the traces so far, for a
    /// log line.
    #[must_use]
    pub const fn counts(&self) -> (u32, MeshStats, u32) {
        (self.f.idxs / 3, self.meshes.stats(), self.traces)
    }

    /// The world structures' last counts, in world mode.
    #[must_use]
    pub fn world_stats(&self) -> Option<WorldStats> {
        self.world.as_ref().map(WorldMeshes::stats)
    }

    /// The slot (in vertices) where world-mode capture leaves the frame's transform.
    #[must_use]
    pub const fn xform_slot(&self) -> u32 {
        self.cap_len.saturating_sub(XFORM_VERTS)
    }

    fn tlas(&self) -> Option<&ProtocolObject<dyn objc2_metal::MTLAccelerationStructure>> {
        match &self.world {
            Some(w) => w.tlas(),
            None => self.meshes.tlas(),
        }
    }

    fn use_resources(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        match &self.world {
            Some(w) => w.use_resources(enc),
            None => self.meshes.use_resources(enc),
        }
    }
}

/// Whether `device` can trace from a compute kernel.
pub fn supported(device: &ProtocolObject<dyn MTLDevice>) -> bool {
    device.supportsRaytracing()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device() -> Option<Device> {
        objc2_metal::MTLCreateSystemDefaultDevice()
    }

    /// The GI source (screen GI with its visibility and reflection rays, and the probe
    /// kernels) compiles on this device, and its constants match `GiParams` in size.
    #[test]
    fn the_gi_kernels_compile() {
        let Some(dev) = device() else { return };
        if !supported(&dev) {
            return;
        }
        let s = State::new(dev);
        let src = gi_source();
        for name in ["ph_rt_gi", "ph_rt_ddgi_frame", "ph_rt_ddgi_update"] {
            assert!(s.make_kernel_from(&src, name).is_some(), "{name}");
        }
        // GiP: 20 four-byte words (packed_float3 is three), as GiParams.
        assert_eq!(size_of::<GiParams>(), 20 * 4);
    }

    #[test]
    fn captures_rebase_onto_one_list_and_stop_after_the_build() {
        let Some(dev) = device() else { return };
        if !supported(&dev) {
            return;
        }
        let mut s = State::new(dev);
        let a = s.capture(3, None, false, 7).expect("first");
        assert_eq!(
            a,
            Captured {
                base: 0,
                idx_end: 3,
                slot: 0,
                uncaptured: false,
            }
        );
        let b = s
            .capture(4, Some(&[0, 1, 2, 3, 2, 1]), false, 7)
            .expect("second");
        assert_eq!(
            b,
            Captured {
                base: 3,
                idx_end: 9,
                slot: 1,
                uncaptured: false,
            }
        );
        // The list holds the second draw rebased by 3.
        let ib = s.idx[s.slot].as_ref().unwrap();
        // SAFETY: nine u32s written above, no GPU work.
        let v = unsafe { std::slice::from_raw_parts(ib.contents().as_ptr().cast::<u32>(), 9) };
        assert_eq!(v, &[0, 1, 2, 3, 4, 5, 6, 5, 4]);
        assert!(s.needs_build());
        s.note_encoded(b.idx_end);
        let q = s.device.newCommandQueue().unwrap();
        let cb = q.commandBuffer().unwrap();
        assert!(s.build(&cb));
        cb.commit();
        cb.waitUntilCompleted();
        assert!(cb.error().is_none());
        assert!(!s.needs_build() && !s.accel_ptr().is_null());
        assert!(
            s.capture(3, None, false, 7).is_none(),
            "the frame's structure is built"
        );
        s.end_frame();
        // Depth 7 had every triangle: only it is taken now.
        assert!(s.capture(3, None, false, 8).is_none());
        assert!(s.capture(3, None, false, 7).is_some());
    }

    #[test]
    fn a_frame_with_nothing_captured_has_no_structure() {
        let Some(dev) = device() else { return };
        if !supported(&dev) {
            return;
        }
        let mut s = State::new(dev);
        assert!(s.needs_build());
        let q = s.device.newCommandQueue().unwrap();
        let cb = q.commandBuffer().unwrap();
        assert!(s.build(&cb));
        cb.commit();
        cb.waitUntilCompleted();
        assert!(cb.error().is_none() && s.accel_ptr().is_null());
    }

    #[test]
    fn draws_keep_their_bottom_levels_across_frames() {
        let Some(dev) = device() else { return };
        if !supported(&dev) {
            return;
        }
        let q = dev.newCommandQueue().unwrap();
        let mut s = State::new(dev);
        let frame = |s: &mut State, draws: &[&[u32]]| {
            let mut end = 0;
            for idx in draws {
                end = s.capture(4, Some(idx), false, 7).expect("captured").idx_end;
            }
            s.note_encoded(end);
            let cb = q.commandBuffer().unwrap();
            assert!(s.build(&cb));
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none());
            s.end_frame();
            s.counts().1
        };
        let a: &[u32] = &[0, 1, 2, 0, 2, 3];
        let b: &[u32] = &[0, 1, 3, 1, 2, 3];
        let mut many = vec![a; 16];
        many.push(b);
        let st = frame(&mut s, &many);
        assert_eq!(
            (st.meshes, st.volatile, st.built),
            (17, 17, 1),
            "first frame: {st:?}"
        );
        for _ in 0..4 {
            frame(&mut s, &many);
        }
        // b is stable now and keeps its bucket; the sixteen a's can't be told apart.
        let st = frame(&mut s, &many);
        assert_eq!(st.meshes, 17);
        assert_eq!(st.volatile, 16, "{st:?}");
        assert!(st.refitted <= 1 && st.built + st.refitted == 2, "{st:?}");
    }
}
