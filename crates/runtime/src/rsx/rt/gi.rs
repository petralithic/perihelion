//! Ray-traced diffuse GI beside the shadows (`PH_RT_GI=1` with `PH_RT_LATE=1`, the Vulkan
//! backend on Apple): Perihelion rt-vk's passes (`ph_rtgi.hlsl` prepare, temporal and a-trous)
//! at quarter resolution in the backend's command buffers, with their rays traced in Metal
//! against the shadows' structure ([`super::metal::GiTrace`]).
//!
//! The backend has no world space: the light shaders store each fourth pixel's view depth `w`
//! (as `1 / w`, 0 for none) into the depth buffer [`ph_rt_gi_init`] returns, and the passes'
//! matrices are set so that their "world" is the shadows' ray space, `(x * w, y * w, w)` for
//! the target pixel `(x, y)`: `world_at` turns a quarter-resolution pixel and `1 / w` into
//! exactly that, and the normals from depth come out as ray-space plane normals, which the
//! Metal kernel maps back into view space. The camera doesn't move in ray space, so the
//! temporal pass reprojects to the same pixel. Frame by frame: the backend records
//! [`ph_rt_gi_prepare`] before the frame's trace (the light shaders have stored the depths),
//! the trace traces the rays after the shadows', and [`ph_rt_gi_denoise`] goes first in the
//! next submit, which waits for the trace. The light shaders store into an exchange buffer
//! (set 1, binding 3): their depths, copied into the passes' depth input before prepare, and
//! the sun's direction in ray space, which the Metal kernel lights its bounces with; after the
//! denoiser the filtered GI is copied back into it for the next frame's light shaders to add.

#[cfg(target_os = "macos")]
use super::ffi::with_metal as with;
use super::gip::{DDGI_BYTES, GiParams};
#[cfg(target_os = "macos")]
use super::metal::GiTrace;
use ash::vk;
#[cfg(target_os = "macos")]
use objc2::rc::Retained;
#[cfg(target_os = "macos")]
use objc2::runtime::ProtocolObject;
#[cfg(target_os = "macos")]
use objc2_metal::MTLBuffer;
use perihelion_rt::effects::FrameParams;
use perihelion_rt_vk::{Config, Ctx, Effect, Fx, strip_names};
use std::ffi::{c_char, c_int, c_void};
use std::sync::Mutex;

/// The backend's HLSL to SPIR-V entry (`rsx_hlsl_to_spirv`).
type SpirvFn =
    unsafe extern "C" fn(*const c_char, c_int, *mut u32, u32, *mut u32, *mut c_char, u32) -> c_int;
const STAGE_COMPUTE: c_int = 2;
/// The exchange buffer's header: the pixel count `q` and the grid (width, height in 16 bits
/// each) at byte 0, [`MAGIC`] at byte 8, the composite's strength ([`gain`]) at byte 12, the
/// sun's direction in ray space at byte 16, and [`ALBEDO`] at byte 28 when the albedo section
/// exists; the depths (4 bytes a pixel) follow it, then the GI (8 bytes a pixel), then the
/// albedo section (8 bytes a pixel: the scene colour's hue as RGBA8, then 1 / view z), which
/// the game's full-screen pass fills for GI's hits to take their colour from, then the
/// visibility section (16 bytes a pixel: the GI rays' running ambient visibility, 0..1, the
/// pixel's running sun term, N.L times a shadow ray, the depth they were taken at, and the
/// samples behind them, to 16), which the game darkens its ambient light by.
const HEADER: u64 = 32;
/// The shaders' sign that binding 3 is the exchange (with GI off it is a zeroed 16-byte
/// buffer). They can't tell by its size: `GetDimensions` on a storage buffer reads wrong
/// through MoltenVK, and checking it had made every store and read a no-op.
const MAGIC: u32 = 0x5845_4947; // "GIEX"
/// The header word (byte 28): bit 0, the albedo section follows the GI; bit 1, the
/// visibility section follows that.
const ALBEDO: u32 = 1;
const VISIBILITY: u32 = 2;
/// Bit 2: the DDGI probe section follows the visibility section ([`super::metal::DDGI_BYTES`]:
/// a header with view to world and the grid, then the probes; world mode only).
const PROBES: u32 = 4;
/// Bit 3: show the probes' GI alone, in place of the screen GI (`PH_RT_DDGI_SHOW=1`, a check).
const PROBES_ONLY: u32 = 8;
/// Bit 4: the reflection section follows the visibility section (16 bytes a pixel: the
/// game's gloss, which it stores; the depth of the running mean; its light and hit weight as
/// half4), and the probes, when there are any, follow it.
const REFLECT: u32 = 16;

/// Where the exchange's optional sections start, in bytes from its start, and its size.
#[derive(Debug, PartialEq, Eq)]
struct Layout {
    reflect: Option<u64>,
    probes: Option<u64>,
    size: u64,
}

/// The exchange's layout for `q` grid pixels: the header, the depths (4 bytes a pixel), GI
/// (8), albedo (8) and visibility (16), then reflections (16) and the DDGI probes when on.
const fn layout(q: u64, reflect: bool, probes: bool) -> Layout {
    let mut at = HEADER + q * 36;
    let r = if reflect {
        let o = at;
        at += q * 16;
        Some(o)
    } else {
        None
    };
    let p = if probes {
        let o = at;
        at += DDGI_BYTES;
        Some(o)
    } else {
        None
    };
    Layout {
        reflect: r,
        probes: p,
        size: at,
    }
}

/// How strongly the game should add the bounce light (`PH_RT_GI_GAIN`, 1 by default, up to
/// 16), handed to its shaders in the exchange header; the scale is the game's. 0 reads as
/// the default (an older runtime leaves the word zeroed), so turn GI off with `PH_RT_GI=0`.
fn gain() -> f32 {
    std::env::var("PH_RT_GI_GAIN")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|g| g.is_finite())
        .map_or(1.0, |g| g.clamp(0.0, 16.0))
}

struct Gi {
    fx: Fx,
    /// The light shaders' exchange buffer (set 1, binding 3, laid out as [`HEADER`] says):
    /// the quarter-resolution depths they store, the frame before's filtered GI they read and
    /// the sun direction in ray space they store.
    exchange: perihelion_rt_vk::Buf,
    /// Quarter-resolution pixels.
    q: u64,
    device: ash::Device,
    frame: u32,
    parity: Option<u32>,
    params: FrameParams,
}

struct SharedGi(Gi);
// SAFETY: only the backend's encoding thread calls in (as for the shadows' state); the lock
// gives one thread at a time the mapped buffers.
unsafe impl Send for SharedGi {}

static GI: Mutex<Option<SharedGi>> = Mutex::new(None);

fn with_gi<R>(f: impl FnOnce(&mut Gi) -> R) -> Option<R> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut g = GI.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        g.as_mut().map(|s| f(&mut s.0))
    }))
    .ok()
    .flatten()
}

/// GI on native Vulkan (ray query): on, as the shadows are, unless `PH_RT_NATIVE_GI=0`. It
/// still needs `PH_RT_GI=1`, the late trace and a device with ray query.
fn native_gi_wanted() -> bool {
    native_gi_setting(std::env::var("PH_RT_NATIVE_GI").ok().as_deref())
}

/// [`native_gi_wanted`] for a `PH_RT_NATIVE_GI` value.
fn native_gi_setting(v: Option<&str>) -> bool {
    v.is_none_or(|v| v.trim() != "0")
}

fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(default)
}

/// The passes' constants for a `wf` x `hf` target: ray space as their world (see the module
/// docs), depth stored as `1 / w` with 0 for the sky (`reversed_z`).
fn frame_params(wf: f32, hf: f32) -> FrameParams {
    let view_proj = [
        [2.0 / wf, 0.0, -1.0, 0.0],
        [0.0, -2.0 / hf, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
    let inv = [
        [wf / 2.0, 0.0, 0.0, wf / 2.0],
        [0.0, -hf / 2.0, 0.0, hf / 2.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
    FrameParams {
        view_proj,
        inv_view_proj: inv,
        prev_view_proj: view_proj,
        cam_pos: [0.0; 4],
        sun_dir: [0.0, 1.0, 0.0, 0.0],
        sun_color: [1.0, 1.0, 1.0, 1.0],
        sky_color: [0.5, 0.6, 0.7, 0.0],
        full_size: [0; 2],
        size: [0; 2],
        frame: 0,
        rays_x4: 1,
        reversed_z: 1,
        // Reuse: a pixel not traced this frame takes its block-mate's ray when the two are the
        // same surface (twice the samples for the same rays).
        flags: 2,
    }
}

/// Starts GI for a `width` x `height` target: compiles rt-vk's passes with `compile` (the
/// backend's `rsx_hlsl_to_spirv`), exports their buffers to Metal through
/// `vkExportMetalObjectsEXT` and hands them to the trace. Returns the `VkBuffer` the light
/// shaders store depths into (set 1, binding 3), or 0 when GI isn't available.
///
/// # Safety
/// The handles are the backend's live instance, physical device and device, created through
/// `gipa`; `compile` is null or `rsx_hlsl_to_spirv`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ph_rt_gi_init(
    gipa: *mut c_void,
    instance: *mut c_void,
    phys: *mut c_void,
    device: *mut c_void,
    width: u32,
    height: u32,
    compile: Option<SpirvFn>,
) -> u64 {
    if gipa.is_null() || instance.is_null() || device.is_null() || width < 16 || height < 16 {
        return 0;
    }
    let Some(compile) = compile else { return 0 };
    std::panic::catch_unwind(|| {
        // SAFETY: the caller's contract.
        unsafe { init(gipa, instance, phys, device, width, height, compile) }
            .inspect_err(|e| eprintln!("[rt] GI: {e}"))
            .unwrap_or(0)
    })
    .unwrap_or(0)
}

/// Writes the exchange's header for a `qw` x `qh` grid and zeroes every section after it. The
/// buffer's memory starts undefined, and the scene pass composites the GI section from the
/// first frame, before any GI is written there.
fn init_exchange(b: &mut [u8], qw: u32, qh: u32, gain: f32, flags: u32) {
    b.fill(0);
    b[..4].copy_from_slice(&(qw * qh).to_le_bytes());
    b[4..8].copy_from_slice(&(qw | (qh << 16)).to_le_bytes());
    b[8..12].copy_from_slice(&MAGIC.to_le_bytes());
    b[12..16].copy_from_slice(&gain.to_le_bytes());
    b[28..32].copy_from_slice(&flags.to_le_bytes());
}

unsafe fn init(
    gipa: *mut c_void,
    instance: *mut c_void,
    phys: *mut c_void,
    device: *mut c_void,
    width: u32,
    height: u32,
    compile: SpirvFn,
) -> Result<u64, String> {
    use vk::Handle;
    // SAFETY: `gipa` is vkGetInstanceProcAddr (the caller's contract).
    let gipa: vk::PFN_vkGetInstanceProcAddr = unsafe { std::mem::transmute(gipa) };
    // SAFETY: a valid vkGetInstanceProcAddr.
    let entry = unsafe {
        ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr: gipa,
        })
    };
    let instance = vk::Instance::from_raw(instance as u64);
    let phys = vk::PhysicalDevice::from_raw(phys as u64);
    let device = vk::Device::from_raw(device as u64);
    // SAFETY: live handles from the backend.
    let (inst, dev) = unsafe {
        let inst = ash::Instance::load(entry.static_fn(), instance);
        let dev = ash::Device::load(inst.fp_v1_0(), device);
        (inst, dev)
    };
    // SAFETY: as above.
    let mem_props = unsafe { inst.get_physical_device_memory_properties(phys) };
    let native = super::NATIVE.load(std::sync::atomic::Ordering::Acquire);
    if native && !native_gi_wanted() {
        return Err("off on native Vulkan (PH_RT_NATIVE_GI=0)".into());
    }
    if native && super::ffi::with_native(|s| s.gpu()) != Some(true) {
        return Err("native Vulkan without ray query (the CPU tracer has no GI)".into());
    }
    // GI starting again at a larger size: the Metal queue isn't the device's, so its idle wait
    // doesn't cover the GI rays still reading and writing the old exchange and passes. Every
    // command buffer Metal committed finishes before the old GiTrace and Gi go below.
    #[cfg(target_os = "macos")]
    if !native {
        with(super::metal::State::wait_idle);
    }
    let device = dev.clone();
    let side = Ctx {
        device: dev.clone(),
        mem_props,
    };
    let ctx = Ctx {
        device: dev,
        mem_props,
    };
    let mut comp = |src: &str| -> Result<Vec<u32>, String> {
        let text = std::ffi::CString::new(src).map_err(|e| e.to_string())?;
        let mut words = vec![0u32; 1 << 20];
        let mut n = 0u32;
        let mut log = vec![0 as c_char; 2048];
        // SAFETY: the buffers hold the sizes given.
        let r = unsafe {
            compile(
                text.as_ptr(),
                STAGE_COMPUTE,
                words.as_mut_ptr(),
                words.len() as u32,
                &raw mut n,
                log.as_mut_ptr(),
                log.len() as u32,
            )
        };
        if r != 0 {
            // SAFETY: the backend NUL-terminates its log.
            let msg = unsafe { std::ffi::CStr::from_ptr(log.as_ptr()) };
            return Err(msg.to_string_lossy().into_owned());
        }
        words.truncate(n as usize);
        Ok(strip_names(&words))
    };
    let (qw, qh) = (width / 4, height / 4);
    let fx = Fx::new(
        ctx,
        &mut comp,
        &Config {
            width: qw,
            height: qh,
            scale: 1,
            effect: Effect::Gi,
            defines: &[],
        },
    )?;
    let q = u64::from(qw) * u64::from(qh);
    // World mode adds the DDGI probes after the visibility section, and reflections (on
    // unless PH_RT_REFLECT=0) their section before the probes.
    let probes =
        super::world_vp().is_some() && std::env::var("PH_RT_DDGI").map_or(true, |v| v != "0");
    let reflect = std::env::var("PH_RT_REFLECT").map_or(true, |v| v != "0");
    let lay = layout(q, reflect, probes);
    let mut exchange = side.buffer(lay.size)?;
    let show = probes && std::env::var("PH_RT_DDGI_SHOW").is_ok_and(|v| v == "1");
    let flags = ALBEDO
        | VISIBILITY
        | if probes { PROBES } else { 0 }
        | if show { PROBES_ONLY } else { 0 }
        | if reflect { REFLECT } else { 0 };
    init_exchange(exchange.bytes(), qw, qh, gain(), flags);
    #[cfg(target_os = "macos")]
    let metal = ash::ext::metal_objects::Device::new(&inst, &device);
    #[cfg(target_os = "macos")]
    let export_mem =
        |mem: vk::DeviceMemory| -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, String> {
            let mut bi = vk::ExportMetalBufferInfoEXT::default().memory(mem);
            let mut oi = vk::ExportMetalObjectsInfoEXT::default().push_next(&mut bi);
            // SAFETY: a live device and memory.
            unsafe { (metal.fp().export_metal_objects_ext)(metal.device(), &raw mut oi) };
            let p = bi.mtl_buffer;
            // SAFETY: MoltenVK hands out the memory's live id<MTLBuffer>; retain keeps it.
            unsafe { Retained::retain(p.cast::<ProtocolObject<dyn MTLBuffer>>()) }
                .ok_or_else(|| "no MTLBuffer".to_owned())
        };
    #[cfg(target_os = "macos")]
    let export = |binding: u32| export_mem(fx.memory(binding).ok_or("no such binding")?);
    let fov = env_f32("PH_RT_GI_FOV", 60.0).to_radians();
    let (wf, hf) = (width as f32, height as f32);
    let params = GiParams {
        size: [qw, qh],
        frame: 0,
        rays_x4: 1,
        f: hf / 2.0 / (fov / 2.0).tan(),
        cx: wf / 2.0,
        cy: hf / 2.0,
        tmax: env_f32("PH_RT_GI_DIST", 60.0),
        sun: {
            let s = [0.35f32, 0.8, 0.45];
            let l = s.iter().map(|x| x * x).sum::<f32>().sqrt();
            s.map(|x| x / l)
        },
        pad: 0.0,
        xoff: 0,
        // From the sun's offset (16) to the albedo section.
        coff: (HEADER + q * 12 - 16) as u32,
        voff: (HEADER + q * 20 - 16) as u32,
        ao_r: env_f32("PH_RT_GI_AO", 16.0),
        poff: lay.probes.map_or(0, |o| (o - 16) as u32),
        roff: lay.reflect.map_or(0, |o| (o - 16) as u32),
        pspace: env_f32("PH_RT_DDGI_SPACING", 2.0),
        sky: std::env::var("PH_RT_GI_SKY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0.0),
    };
    if native {
        // The passes' own buffers, for the ray query kernel (ph_rt_gi_trace.hlsl).
        let at = |binding: u32| {
            fx.bindings(0)
                .iter()
                .find(|b| b.0 == binding)
                .map(|b| b.1)
                .ok_or("no such binding")
        };
        let bufs = super::rq::GiBufs {
            gpos: at(9)?,
            guide: [at(10)?, at(11)?],
            radiance: at(12)?,
            depth: (at(6)?, q * 4),
            exchange: exchange.buf,
        };
        super::ffi::with_native(|s| s.set_gi(bufs, params))
            .flatten()
            .ok_or("the ray query tracer couldn't take GI")?;
    } else {
        #[cfg(target_os = "macos")]
        {
            let trace = GiTrace::new(
                export(9)?,
                [export(10)?, export(11)?],
                export(12)?,
                export(6)?,
                (export_mem(exchange.memory())?, 16),
                params,
            );
            with(|s| s.set_gi(trace)).ok_or("ray tracing isn't running")?;
        }
        #[cfg(not(target_os = "macos"))]
        return Err("no Metal here".into());
    }
    let binding3 = exchange.buf;
    *GI.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(SharedGi(Gi {
        fx,
        exchange,
        q,
        device,
        frame: 0,
        parity: None,
        params: frame_params(wf, hf),
    }));
    eprintln!(
        "[rt] GI: {qw}x{qh}, rays {} beside the shadows'",
        if native {
            "on the GPU with ray query"
        } else {
            "in Metal"
        }
    );
    Ok(binding3.as_raw())
}

/// Logs what the exchange buffer holds (the light shaders' depths and sun, and the GI the
/// last denoiser left), as the CPU sees it now.
fn exchange_report(g: &mut Gi) {
    let (q, d0, g0) = (g.q as usize, 8, 8 + g.q as usize);
    let b = g.exchange.bytes();
    let word = |i: usize| u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
    let depths = (0..q).filter(|&i| word(d0 + i) != 0).count();
    let gi = (0..q * 2)
        .filter(|&i| word(g0 + i) & 0x7fff_7fff != 0)
        .count();
    // The largest red half (its exponent and mantissa as an f16 bit pattern).
    let red = (0..q).map(|i| word(g0 + i * 2) & 0x7fff).max().unwrap_or(0);
    let sun: Vec<f32> = (0..3).map(|k| f32::from_bits(word(4 + k))).collect();
    eprintln!(
        "[rt] GI exchange: {depths} of {q} depths, {gi} GI words nonzero (largest red {red:#06x} as f16 bits), sun {sun:?}"
    );
}

/// A transfer barrier between `src` and `dst` (access masks and stages) for all memory.
fn barrier(
    d: &ash::Device,
    cb: vk::CommandBuffer,
    (src, src_stage): (vk::AccessFlags, vk::PipelineStageFlags),
    (dst, dst_stage): (vk::AccessFlags, vk::PipelineStageFlags),
) {
    let mb = [vk::MemoryBarrier::default()
        .src_access_mask(src)
        .dst_access_mask(dst)];
    // SAFETY: recording into the caller's command buffer.
    unsafe {
        d.cmd_pipeline_barrier(
            cb,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &mb,
            &[],
            &[],
        );
    }
}

/// Records the GI prepare pass into `cmd` (outside a render pass, after the light shaders'
/// depth stores, which it waits for) and has the next trace trace its rays. Returns 1 when
/// recorded.
///
/// # Safety
/// `cmd` is a command buffer of the device [`ph_rt_gi_init`] was given, recording.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ph_rt_gi_prepare(cmd: *mut c_void) -> c_int {
    use vk::Handle;
    let cb = vk::CommandBuffer::from_raw(cmd as u64);
    let r = with_gi(|g| {
        g.frame = g.frame.wrapping_add(1);
        if g.frame % 50 == 0 && std::env::var_os("PH_RT_LOG").is_some() {
            exchange_report(g);
        }
        let fp = FrameParams {
            frame: g.frame,
            ..g.params
        };
        // The light shaders' depths into the passes' depth input, then zeroed for the next
        // frame (the backend's full barrier before this made their stores visible).
        let depth = g.fx.bindings(0).iter().find(|b| b.0 == 6).map(|b| b.1);
        if let Some(depth) = depth {
            let n = g.q * 4;
            // SAFETY: both buffers hold `n` bytes; recording outside a render pass.
            unsafe {
                g.device.cmd_copy_buffer(
                    cb,
                    g.exchange.buf,
                    depth,
                    &[vk::BufferCopy {
                        src_offset: HEADER,
                        dst_offset: 0,
                        size: n,
                    }],
                );
            }
            barrier(
                &g.device,
                cb,
                (
                    vk::AccessFlags::TRANSFER_READ,
                    vk::PipelineStageFlags::TRANSFER,
                ),
                (
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::TRANSFER,
                ),
            );
            // SAFETY: as above.
            unsafe { g.device.cmd_fill_buffer(cb, g.exchange.buf, HEADER, n, 0) };
            barrier(
                &g.device,
                cb,
                (
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::TRANSFER,
                ),
                (
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::FRAGMENT_SHADER,
                ),
            );
        }
        let parity = g.fx.record_prepare(cb, &fp, None);
        g.parity = Some(parity);
        (g.frame, parity)
    });
    match r {
        Some((frame, parity)) => {
            super::ffi::gi_frame(frame, parity);
            1
        }
        None => 0,
    }
}

/// Records the GI denoiser (temporal and a-trous) for the frame [`ph_rt_gi_prepare`] last
/// recorded, into `cmd` (the submit after the trace).
///
/// # Safety
/// As [`ph_rt_gi_prepare`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ph_rt_gi_denoise(cmd: *mut c_void) {
    use vk::Handle;
    let cb = vk::CommandBuffer::from_raw(cmd as u64);
    let _ = with_gi(|g| {
        if let Some(p) = g.parity.take() {
            g.fx.record_denoise(cb, p, None);
            // The filtered GI to the light shaders, for the next frame's composite (the
            // backend's full barrier after this makes it visible to them).
            barrier(
                &g.device,
                cb,
                (
                    vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                ),
                (
                    vk::AccessFlags::TRANSFER_READ,
                    vk::PipelineStageFlags::TRANSFER,
                ),
            );
            // SAFETY: the output holds 8 bytes a quarter-resolution pixel, the exchange room
            // for them after the depths.
            unsafe {
                g.device.cmd_copy_buffer(
                    cb,
                    g.fx.output(),
                    g.exchange.buf,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: HEADER + g.q * 4,
                        size: g.q * 8,
                    }],
                );
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// GI on native Vulkan (Windows, Linux, Android) is on like the shadows; only 0 turns it off.
    #[test]
    fn native_gi_is_on_unless_turned_off() {
        assert!(native_gi_setting(None));
        assert!(native_gi_setting(Some("1")));
        assert!(!native_gi_setting(Some("0")));
        assert!(!native_gi_setting(Some(" 0 ")));
    }

    /// Every section after the header starts at zero: the depths, the GI the scene pass
    /// composites from the first frame, the albedo, visibility and probe sections.
    #[test]
    fn the_exchange_starts_zeroed_after_its_header() {
        let (qw, qh) = (6u32, 4u32);
        let q = u64::from(qw * qh);
        let mut b = vec![0xAAu8; (HEADER + q * 36 + 64) as usize];
        init_exchange(&mut b, qw, qh, 1.5, ALBEDO | VISIBILITY);
        assert!(b[HEADER as usize..].iter().all(|&x| x == 0));
        assert_eq!(u32::from_le_bytes(b[..4].try_into().unwrap()), qw * qh);
        assert_eq!(
            u32::from_le_bytes(b[4..8].try_into().unwrap()),
            qw | (qh << 16)
        );
        assert_eq!(u32::from_le_bytes(b[8..12].try_into().unwrap()), MAGIC);
        assert_eq!(f32::from_le_bytes(b[12..16].try_into().unwrap()), 1.5);
        assert!(b[16..28].iter().all(|&x| x == 0));
        assert_eq!(
            u32::from_le_bytes(b[28..32].try_into().unwrap()),
            ALBEDO | VISIBILITY
        );
    }

    /// The reflection section sits right after visibility, the probes after it (or after
    /// visibility without reflections), and the game's offsets (`32 + q * 36`, plus `q * 16`
    /// with bit 4) find them.
    #[test]
    fn reflections_sit_between_visibility_and_the_probes() {
        let q = 24u64;
        let none = layout(q, false, false);
        assert_eq!(
            none,
            Layout {
                reflect: None,
                probes: None,
                size: HEADER + q * 36
            }
        );
        let both = layout(q, true, true);
        assert_eq!(both.reflect, Some(HEADER + q * 36));
        assert_eq!(both.probes, Some(HEADER + q * 52));
        assert_eq!(both.size, HEADER + q * 52 + DDGI_BYTES);
        let probes = layout(q, false, true);
        assert_eq!(probes.probes, Some(HEADER + q * 36));
        assert_eq!(layout(q, true, false).size, HEADER + q * 52);
        // 16-byte aligned for the kernel's uint4 and float4 reads.
        assert_eq!(both.reflect.unwrap() % 16, 0);
        assert_eq!(both.probes.unwrap() % 16, 0);
        assert_eq!(REFLECT & (ALBEDO | VISIBILITY | PROBES | PROBES_ONLY), 0);
    }
}
