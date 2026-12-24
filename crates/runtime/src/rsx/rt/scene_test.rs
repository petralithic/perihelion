//! End to end on this Mac's GPU: a small scene drawn through a vertex function that stores its
//! positions the way the capture edit ([`super::hlsl`]) does, a pixel shader in the light
//! shaders' terms (view space from the depth buffer, ray space by the same formula as their
//! `rt_space`) that files its rays the way their request pass does, and [`State::trace`]
//! building the structure and tracing them. It checks the conventions the two sides share: the
//! viewport and its y flip, pixels against texture coordinates, the sign of w, the far-plane
//! rule, the request layout, and the rebasing of several draws onto one list.

use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer as _, MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLCompareFunction, MTLCreateSystemDefaultDevice, MTLDepthStencilDescriptor, MTLDevice,
    MTLIndexType, MTLLibrary, MTLLoadAction, MTLOrigin, MTLPixelFormat, MTLPrimitiveType,
    MTLRegion, MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor,
    MTLResourceOptions, MTLSharedEvent as _, MTLSize, MTLStorageMode, MTLStoreAction, MTLTexture,
    MTLTextureDescriptor, MTLTextureUsage, MTLVertexDescriptor, MTLVertexFormat, MTLViewport,
};

use super::metal::{REQUEST_BYTES, REQUEST_HEADER, State, supported};

const W: usize = 128;
const H: usize = 96;
const NEAR: f32 = 0.5;
const FAR: f32 = 100.0;
const F: f32 = 1.732_050_8; // 60 degree vertical field of view
const ASPECT: f32 = W as f32 / H as f32;
const LIGHT: [f32; 3] = [0.0, 2.0, -7.0];

const SCENE: &str = "#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;

struct VP
{
    float4x4 mvp;
};

struct main0_out
{
    float4 gl_Position [[position]];
};

struct main0_in
{
    float4 input_a0 [[attribute(0)]];
};

struct ph_rt_ctl { float4 vp; int base; uint on; float scale; uint pad; };

vertex main0_out main0(main0_in in [[stage_in]], constant VP& _20 [[buffer(0)]],
                       constant ph_rt_ctl& c [[buffer(28)]], device float* cap [[buffer(29)]],
                       uint vid [[vertex_id]])
{
    main0_out out = {};
    out.gl_Position = _20.mvp * in.input_a0;
    float4 p = out.gl_Position;
    float w = p.w;
    float k = (w > 0.0 && p.z >= w * 0.99999) ? as_type<float>(0x7fc00000u) : c.scale;
    uint i = uint(c.base + int(vid)) * 3u;
    cap[i] = (c.vp.x * w + (p.x + w) * 0.5 * c.vp.z) * k;
    cap[i + 1u] = (c.vp.y * w + (w - p.y) * 0.5 * c.vp.w) * k;
    cap[i + 2u] = w * k;
    return out;
}
";

const SCENE_FS: &str = "
fragment float4 scene_fs() { return float4(1.0); }
";

/// The light shaders' tracing, in spirv-cross's spelling: view position from depth, ray space
/// as their `rt_space` builds it, and the `rt_ray` sample.
const TRACE: &str = "#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;

struct P
{
    float4 proj;  // f / aspect, f, z_ndc = proj.z + proj.w / z_view inverted below
    float4 ab;    // a.xy, b.xy: texture coordinate = a * tc + b, tc = p.xy * znum / p.z
    float4 light;
    float4 px;    // pixels per texture coordinate
};

struct main0_out
{
    float4 _entryPointOutput [[color(0)]];
};

struct fsq_out
{
    float4 gl_Position [[position]];
};

vertex fsq_out fsq(uint v [[vertex_id]])
{
    fsq_out out = {};
    float2 p = float2(float((v << 1u) & 2u), float(v & 2u));
    out.gl_Position = float4(p * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

fragment main0_out main0(float4 gl_FragCoord [[position]], constant P& _30 [[buffer(1)]], depth2d<float> dep [[texture(0)]], device atomic_uint* req [[buffer(2)]], device atomic_uint* vis [[buffer(3)]])
{
    main0_out out = {};
    float d = dep.read(uint2(gl_FragCoord.xy));
    if (d >= 1.0)
    {
        out._entryPointOutput = float4(2.0);
        return out;
    }
    float2 ndc = float2(gl_FragCoord.x / _30.px.x * 2.0 - 1.0, 1.0 - gl_FragCoord.y / _30.px.y * 2.0);
    float z = _30.proj.w / (d - _30.proj.z);
    float3 p = float3(-ndc.x * z / _30.proj.x, -ndc.y * z / _30.proj.y, z);
    float s = p.z < 0.0 ? -1.0 : 1.0;
    float3 l = normalize(_30.light.xyz - p);
    float3 o = p + l * (0.02 + 0.004 * abs(p.z));
    float3 e = _30.light.xyz;
    float3 go = s * float3((_30.ab.xy * o.xy + _30.ab.zw * o.z) * _30.px.xy, o.z);
    float3 ge = s * float3((_30.ab.xy * e.xy + _30.ab.zw * e.z) * _30.px.xy, e.z);
    float3 dd = ge - go;
    // The request pass: mark the pixel lit, then file the ray (as rt_visible's mode 1).
    uint pix = uint(gl_FragCoord.y) * uint(_30.px.x) + uint(gl_FragCoord.x);
    atomic_fetch_or_explicit(&vis[pix], 1u << 5u, memory_order_relaxed);
    uint n = atomic_fetch_add_explicit(&req[0], 1u, memory_order_relaxed);
    device uint* r = (device uint*)req + 4u + n * 8u;
    r[0] = as_type<uint>(go.x); r[1] = as_type<uint>(go.y); r[2] = as_type<uint>(go.z); r[3] = pix;
    r[4] = as_type<uint>(ge.x); r[5] = as_type<uint>(ge.y); r[6] = as_type<uint>(ge.z); r[7] = 5u;
    out._entryPointOutput = float4(1.0);
    return out;
}
";

/// Metal's right-handed perspective (depth 0 at the near plane), column-major.
fn projection() -> [f32; 16] {
    let a = FAR / (NEAR - FAR);
    let b = NEAR * FAR / (NEAR - FAR);
    [
        F / ASPECT,
        0.0,
        0.0,
        0.0, //
        0.0,
        F,
        0.0,
        0.0, //
        0.0,
        0.0,
        a,
        -1.0, //
        0.0,
        0.0,
        b,
        0.0,
    ]
}

/// The pixel a view-space point lands on.
fn pixel(p: [f32; 3]) -> (usize, usize) {
    let ndc = [F / ASPECT * p[0] / -p[2], F * p[1] / -p[2]];
    (
        ((ndc[0] + 1.0) * 0.5 * W as f32) as usize,
        ((1.0 - ndc[1]) * 0.5 * H as f32) as usize,
    )
}

/// A horizontal quad at height `y` over x0..x1, z0..z1: four float4 vertices, two triangles.
fn quad(y: f32, x0: f32, x1: f32, z0: f32, z1: f32) -> ([f32; 16], [u32; 6]) {
    (
        [
            x0, y, z0, 1.0, x1, y, z0, 1.0, x1, y, z1, 1.0, x0, y, z1, 1.0,
        ],
        [0, 1, 2, 0, 2, 3],
    )
}

type Tex = Retained<ProtocolObject<dyn MTLTexture>>;

fn texture(
    dev: &ProtocolObject<dyn MTLDevice>,
    fmt: MTLPixelFormat,
    usage: MTLTextureUsage,
    storage: MTLStorageMode,
) -> Tex {
    // SAFETY: a plain 2D descriptor with a valid size.
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            fmt, W, H, false,
        )
    };
    td.setUsage(usage);
    td.setStorageMode(storage);
    dev.newTextureWithDescriptor(&td).expect("texture")
}

fn library(
    dev: &ProtocolObject<dyn MTLDevice>,
    src: &str,
) -> Retained<ProtocolObject<dyn MTLLibrary>> {
    dev.newLibraryWithSource_options_error(&NSString::from_str(src), None)
        .unwrap_or_else(|e| panic!("{}\n{src}", e.localizedDescription()))
}

#[test]
fn a_captured_scene_shadows_what_the_light_shaders_trace() {
    let Some(dev) = MTLCreateSystemDefaultDevice() else {
        return;
    };
    if !supported(&dev) {
        return;
    }
    let queue = dev.newCommandQueue().expect("queue");

    // The scene: a ground plane under a floating slab, under a point light.
    let mut state = State::new(dev.clone());
    let (ground_v, ground_i) = quad(-2.0, -6.0, 6.0, -3.0, -14.0);
    let (slab_v, slab_i) = quad(-1.0, -1.0, 1.0, -6.0, -8.0);
    let ground = state.capture(4, Some(&ground_i), false, 1).expect("ground");
    let slab = state.capture(4, Some(&slab_i), false, 1).expect("slab");
    assert_eq!((ground.base, slab.base), (0, 4));
    // A sheet reaching past the far plane between the light and part of the ground: like a
    // sky, it is dropped from the structure and shadows nothing.
    let (sky_v, sky_i) = quad(1.0, 0.5, 3.5, -6.0, -200.0);
    let sky = state.capture(4, Some(&sky_i), false, 1).expect("sky");

    let scene_src = SCENE.to_owned() + SCENE_FS;
    let lib = library(&dev, &scene_src);
    let vd = MTLVertexDescriptor::vertexDescriptor();
    // SAFETY: indices within the descriptor's arrays.
    unsafe {
        let a = vd.attributes().objectAtIndexedSubscript(0);
        a.setFormat(MTLVertexFormat::Float4);
        a.setOffset(0);
        a.setBufferIndex(30);
        vd.layouts().objectAtIndexedSubscript(30).setStride(16);
    }
    let pd = MTLRenderPipelineDescriptor::new();
    pd.setVertexFunction(Some(
        &lib.newFunctionWithName(&NSString::from_str("main0"))
            .unwrap(),
    ));
    pd.setFragmentFunction(Some(
        &lib.newFunctionWithName(&NSString::from_str("scene_fs"))
            .unwrap(),
    ));
    pd.setVertexDescriptor(Some(&vd));
    // SAFETY: attachment 0 exists.
    unsafe {
        pd.colorAttachments()
            .objectAtIndexedSubscript(0)
            .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
    }
    pd.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
    let scene_pso = dev
        .newRenderPipelineStateWithDescriptor_error(&pd)
        .expect("scene pso");
    let dsd = MTLDepthStencilDescriptor::new();
    dsd.setDepthCompareFunction(MTLCompareFunction::Less);
    dsd.setDepthWriteEnabled(true);
    let ds = dev.newDepthStencilStateWithDescriptor(&dsd).expect("ds");

    let color = texture(
        &dev,
        MTLPixelFormat::RGBA8Unorm,
        MTLTextureUsage::RenderTarget,
        MTLStorageMode::Private,
    );
    let depth = texture(
        &dev,
        MTLPixelFormat::Depth32Float,
        MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead,
        MTLStorageMode::Private,
    );
    let vis = texture(
        &dev,
        MTLPixelFormat::R32Float,
        MTLTextureUsage::RenderTarget,
        MTLStorageMode::Shared,
    );

    let cb = queue.commandBuffer().expect("cb");
    let rp = MTLRenderPassDescriptor::renderPassDescriptor();
    // SAFETY: attachment 0 exists.
    unsafe {
        let c = rp.colorAttachments().objectAtIndexedSubscript(0);
        c.setTexture(Some(&color));
        c.setLoadAction(MTLLoadAction::Clear);
        c.setStoreAction(MTLStoreAction::DontCare);
    }
    let da = rp.depthAttachment();
    da.setTexture(Some(&depth));
    da.setLoadAction(MTLLoadAction::Clear);
    da.setStoreAction(MTLStoreAction::Store);
    da.setClearDepth(1.0);
    let enc = cb.renderCommandEncoderWithDescriptor(&rp).expect("enc");
    enc.setRenderPipelineState(&scene_pso);
    enc.setDepthStencilState(Some(&ds));
    enc.setViewport(MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: W as f64,
        height: H as f64,
        znear: 0.0,
        zfar: 1.0,
    });
    let mvp = projection();
    let shared = |n: usize| {
        dev.newBufferWithLength_options(n, MTLResourceOptions::StorageModeShared)
            .unwrap()
    };
    let cap = shared(12 * 64);
    let req = shared(REQUEST_HEADER + REQUEST_BYTES * W * H);
    let visb = shared(4 * W * H);
    state.set_buffers(cap.clone(), 64, req.clone(), (W * H) as u32, visb.clone());
    for (verts, idx, got) in [
        (&ground_v, &ground_i, ground),
        (&slab_v, &slab_i, slab),
        (&sky_v, &sky_i, sky),
    ] {
        // ph_rt_ctl: viewport, base, on, scale.
        let mut ctl = [0u32; 8];
        for (k, v) in [0.0f32, 0.0, W as f32, H as f32].iter().enumerate() {
            ctl[k] = v.to_bits();
        }
        ctl[4] = got.base;
        ctl[5] = 1;
        ctl[6] = 1.0f32.to_bits();
        let vb = dev
            .newBufferWithLength_options(64, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let ib = dev
            .newBufferWithLength_options(24, MTLResourceOptions::StorageModeShared)
            .unwrap();
        // SAFETY: fresh shared buffers of the sizes copied; the borrowed byte slices outlive
        // the calls that copy them.
        unsafe {
            std::ptr::copy_nonoverlapping(verts.as_ptr(), vb.contents().as_ptr().cast(), 16);
            std::ptr::copy_nonoverlapping(idx.as_ptr(), ib.contents().as_ptr().cast(), 6);
            enc.setVertexBytes_length_atIndex(NonNull::from(&mvp).cast(), 64, 0);
            enc.setVertexBytes_length_atIndex(NonNull::from(&ctl).cast(), 32, 28);
            enc.setVertexBuffer_offset_atIndex(Some(&cap), 0, 29);
            enc.setVertexBuffer_offset_atIndex(Some(&vb), 0, 30);
            enc.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset(
                MTLPrimitiveType::Triangle,
                6,
                MTLIndexType::UInt32,
                &ib,
                0,
            );
        }
        let _ = got.idx_end;
    }
    enc.endEncoding();

    // The trace pass.
    let tlib = library(&dev, TRACE);
    let tpd = MTLRenderPipelineDescriptor::new();
    tpd.setVertexFunction(Some(
        &tlib
            .newFunctionWithName(&NSString::from_str("fsq"))
            .unwrap(),
    ));
    tpd.setFragmentFunction(Some(
        &tlib
            .newFunctionWithName(&NSString::from_str("main0"))
            .unwrap(),
    ));
    // SAFETY: attachment 0 exists.
    unsafe {
        tpd.colorAttachments()
            .objectAtIndexedSubscript(0)
            .setPixelFormat(MTLPixelFormat::R32Float);
    }
    let trace_pso = dev
        .newRenderPipelineStateWithDescriptor_error(&tpd)
        .expect("trace pso");
    let rp = MTLRenderPassDescriptor::renderPassDescriptor();
    // SAFETY: attachment 0 exists.
    unsafe {
        let c = rp.colorAttachments().objectAtIndexedSubscript(0);
        c.setTexture(Some(&vis));
        c.setLoadAction(MTLLoadAction::Clear);
        c.setClearColor(MTLClearColor {
            red: -1.0,
            green: 0.0,
            blue: 0.0,
            alpha: 0.0,
        });
        c.setStoreAction(MTLStoreAction::Store);
    }
    let enc = cb.renderCommandEncoderWithDescriptor(&rp).expect("enc");
    enc.setRenderPipelineState(&trace_pso);
    // view z from depth: z = Q / (d - P), with d = -a - b / z for the projection's a, b.
    let a = FAR / (NEAR - FAR);
    let b = NEAR * FAR / (NEAR - FAR);
    let params: [f32; 16] = [
        F / ASPECT,
        F,
        -a,
        -b,
        -F / ASPECT * 0.5,
        F * 0.5,
        0.5,
        0.5,
        LIGHT[0],
        LIGHT[1],
        LIGHT[2],
        1.0,
        W as f32,
        H as f32,
        0.0,
        0.0,
    ];
    // SAFETY: the parameter block outlives the call that copies it.
    unsafe {
        enc.setFragmentBytes_length_atIndex(NonNull::from(&params).cast(), 64, 1);
        enc.setFragmentTexture_atIndex(Some(&depth), 0);
        enc.setFragmentBuffer_offset_atIndex(Some(&req), 0, 2);
        enc.setFragmentBuffer_offset_atIndex(Some(&visb), 0, 3);
        enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
    }
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    assert!(cb.error().is_none(), "{:?}", cb.error());
    // The backend's part: its submit signals the shared event (here the CPU, its work being
    // done); the trace waits for that on the GPU and signals the next value.
    let event = dev.newSharedEvent().expect("shared event");
    state.set_event(event.clone());
    event.setSignaledValue(1);
    assert!(state.trace(1, 2));
    let t0 = std::time::Instant::now();
    while event.signaledValue() < 2 {
        assert!(t0.elapsed().as_secs() < 10, "the trace signals its value");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    state.wait_idle();
    // The frame end lets go of the finished command buffers without a PH_RT_LOG frame asking
    // for their GPU time, and keeps that time for the next one that does.
    state.end_frame();
    assert_eq!(
        state.inflight_len(),
        0,
        "finished command buffers are dropped"
    );
    assert!(
        state.take_gpu_seconds()[..2].iter().all(|&t| t > 0.0),
        "build and trace took GPU time"
    );
    // SAFETY: shared buffers the finished work wrote.
    let bits = unsafe { std::slice::from_raw_parts(visb.contents().as_ptr().cast::<u32>(), W * H) };
    // SAFETY: as above.
    assert_eq!(
        unsafe { req.contents().as_ptr().cast::<u32>().read() },
        0,
        "the list is emptied"
    );

    let mut out = vec![0f32; W * H];
    // SAFETY: `out` holds the whole R32Float texture, which the finished pass wrote.
    unsafe {
        vis.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            NonNull::new(out.as_mut_ptr().cast()).unwrap(),
            W * 4,
            MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                size: MTLSize {
                    width: W,
                    height: H,
                    depth: 1,
                },
            },
            0,
        );
    }
    let at = |p: [f32; 3]| {
        let (x, y) = pixel(p);
        if out[y * W + x] == 2.0 {
            2.0
        } else {
            ((bits[y * W + x] >> 5) & 1) as f32
        }
    };
    // Under the slab (its shadow on the ground spans x -1.33..1.33, z -8.33..-5.67).
    assert_eq!(at([0.0, -2.0, -7.0]), 0.0, "ground under the slab");
    assert_eq!(
        at([0.5, -2.0, -6.5]),
        0.0,
        "ground under the slab, off centre"
    );
    // Lit: ground beside it, and the slab's own top.
    assert_eq!(
        at([4.0, -2.0, -7.0]),
        1.0,
        "ground beside the slab, under the far sheet"
    );
    assert_eq!(at([-3.0, -2.0, -10.0]), 1.0, "ground behind the slab");
    assert_eq!(at([0.0, -1.0, -7.0]), 1.0, "the slab's top");
    // Sky.
    assert_eq!(out[W / 2], 2.0, "nothing drawn");
    let shadowed = (0..W * H)
        .filter(|&i| out[i] == 1.0 && bits[i] == 0)
        .count();
    assert!(shadowed > 50, "{shadowed} shadowed pixels");
}
