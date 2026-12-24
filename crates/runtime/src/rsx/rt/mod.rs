//! Ray-traced shadows for a game's light shaders (the Vulkan backend on Apple, through Metal).
//!
//! A game turns the effect on with [`set_enabled`] and writes light shaders that file rays and
//! read their results through the declarations in [`hlsl::PUSH`] (see Aphelion's
//! `crates/engine/shaders`). The Vulkan backend (`ps3recomp/libs/video/rsx_vulkan_backend.c`),
//! on MoltenVK with VK_EXT_metal_objects, then through the C functions below:
//!
//! - hands [`ph_rt_vk_init`] the `MTLDevice` behind its device, and [`ph_rt_vk_buffers`] the
//!   `MTLBuffer`s behind its capture, request and visibility buffers;
//! - builds a capture variant of each scene draw's vertex program while the effect is on
//!   ([`ph_rt_patch_vs`]) and hands each such draw's triangles to [`ph_rt_capture`];
//! - draws each light draw whose pixel program traces twice: first a request pass (no
//!   colour, depth or stencil writes) that files a ray per pixel, then, after
//!   [`ph_rt_vk_trace`], the real draw, which reads each pixel's result. With a timeline
//!   semaphore's `MTLSharedEvent` ([`ph_rt_vk_event`]) the order is kept on the GPU: the
//!   request submit signals a value the trace waits for, and the trace signals the one the next
//!   submit waits for; without one the backend waits for the GPU first.
//!
//! In late mode each half of the visibility buffer also has a light-list page ([`list`]): 32
//! light slots a filing pixel, for a pass that shades a list of lights at once and files a ray
//! per light, and for lit programs that read those answers (the exchange class, [`ps_class`]).
//!
//! Nothing runs while the effect is off: no capture variants are built, and the light draws'
//! push constants say mode 0, which keeps the game's raster shadows. Other backends never call
//! these, and a game should only define its tracing shaders where [`available`] says the
//! backend can trace. Nothing here panics across the C boundary.

pub mod capture;
pub mod gi;
pub mod gip;
pub mod hlsl;
pub mod late_bits;
pub mod list;
pub mod material;
pub use material::set_emissive_source;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod native;
pub mod rq;
#[cfg(all(test, target_os = "macos"))]
mod scene_test;
pub mod window;

use std::ffi::{CStr, c_char, c_int};
use std::sync::atomic::{AtomicBool, Ordering};

/// Set by the game (Relaxed: a flag read when pipelines are built; a stale read builds one
/// pipeline in the previous mode, as the pipeline key salt already allows).
static ENABLED: AtomicBool = AtomicBool::new(false);
/// Set once by a backend that can trace (Release; Acquire in [`available`]).
static AVAILABLE: AtomicBool = AtomicBool::new(false);
/// The native path traces on the GPU (ray query), set when its tracer starts (Release; Acquire
/// in [`hardware`]).
static NATIVE_GPU: AtomicBool = AtomicBool::new(false);

/// The first vertex-constant row of the frame's view-projection for world-space capture
/// (`u32::MAX`: ray-space capture). Relaxed like [`ENABLED`].
static WORLD_VP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

/// Captures in world space for pipelines built from now on, the game's view-projection being
/// in vertex constants `reg`..`reg + 3` (rows, clip = row . (world, 1)); `None` captures in ray
/// space. `PH_RT_WORLD_VP` overrides it.
pub fn set_world_vp(reg: Option<u32>) {
    WORLD_VP.store(reg.unwrap_or(u32::MAX), Ordering::Relaxed);
}

/// The first of the three vertex-constant rows holding each draw's model (object-to-world)
/// matrix, for object-space capture with [`set_world_vp`] (`u32::MAX`: none).
static MODEL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

/// Captures in each draw's object space too, its model matrix being in vertex constants
/// `reg`..`reg + 2` (rows, translation in w). A draw whose program doesn't use them is still
/// placed right (its matrix only has to invert). `PH_RT_WORLD_MODEL` overrides it.
pub fn set_model(reg: Option<u32>) {
    MODEL.store(reg.unwrap_or(u32::MAX), Ordering::Relaxed);
}

/// The object-space register in force.
#[must_use]
pub fn model() -> Option<u32> {
    static ENV: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| {
        std::env::var("PH_RT_WORLD_MODEL")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    });
    env.or_else(|| Some(MODEL.load(Ordering::Relaxed)).filter(|&r| r != u32::MAX))
}

/// The native path is running ([`native`]): it captures in ray space unless its GPU tracer
/// has world mode ([`NATIVE_WORLD`]), so world capture stays off whatever the game asked for.
static NATIVE: AtomicBool = AtomicBool::new(false);
/// The native GPU tracer runs world mode (set at its start, before any pipeline is built:
/// [`native_world_setting`] and a named view-projection).
static NATIVE_WORLD: AtomicBool = AtomicBool::new(false);

/// `PH_RT_NATIVE_WORLD`: world mode on the native GPU tracer, as on Metal, whenever the game
/// names its view-projection; only `0` keeps ray space.
fn native_world_setting(v: Option<&str>) -> bool {
    v.is_none_or(|v| v.trim() != "0")
}

/// The world-capture register in force (`None` on the native path without world mode, which
/// captures in ray space).
#[must_use]
pub fn world_vp() -> Option<u32> {
    if NATIVE.load(Ordering::Acquire) && !NATIVE_WORLD.load(Ordering::Acquire) {
        return None;
    }
    named_world_vp()
}

/// The world-capture register the game (or `PH_RT_WORLD_VP`) named, whatever the backend does
/// with it.
fn named_world_vp() -> Option<u32> {
    static ENV: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| {
        std::env::var("PH_RT_WORLD_VP")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    });
    env.or_else(|| Some(WORLD_VP.load(Ordering::Relaxed)).filter(|&r| r != u32::MAX))
}

/// Turns capture on or off for pipelines built from now on.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Whether the running backend can trace (the Vulkan backend on MoltenVK with
/// VK_EXT_metal_objects, on a device that ray traces, once it has started).
#[must_use]
pub fn available() -> bool {
    AVAILABLE.load(Ordering::Acquire)
}

/// Whether the running backend traces in hardware: Metal through MoltenVK on a device that ray
/// traces, or plain Vulkan with ray query. False where only the native CPU tracer runs (no ray
/// query), which works but is too slow to be anyone's default.
#[must_use]
pub fn hardware() -> bool {
    available() && (!NATIVE.load(Ordering::Acquire) || NATIVE_GPU.load(Ordering::Acquire))
}

/// `PH_RT_WSCALE`: the clip `w` the game's projection gives per unit of view depth (1 for the
/// usual projection; a game whose view space is scaled sets its own). Read once.
fn w_scale() -> f32 {
    static S: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("PH_RT_WSCALE")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|s| s.is_finite() && *s != 0.0)
            .unwrap_or(1.0)
    })
}

/// 1 when pipelines built now take capture variants.
#[unsafe(no_mangle)]
pub extern "C" fn ph_rt_enabled() -> c_int {
    c_int::from(ENABLED.load(Ordering::Relaxed))
}

/// The factor capture multiplies ray-space positions by (1 / `PH_RT_WSCALE`).
#[unsafe(no_mangle)]
pub extern "C" fn ph_rt_scale() -> f32 {
    1.0 / w_scale()
}

/// The room [`ph_rt_patch_vs`] needs past the program's own length (plus its NUL).
#[unsafe(no_mangle)]
pub extern "C" fn ph_rt_patch_vs_growth() -> u32 {
    hlsl::PATCH_GROWTH as u32
}

/// A warning when a capture-eligible draw's program can't take the capture edit, which leaves
/// that draw out of the ray-traced scene: the first few of each kind, then every 1024th. Every
/// program refused (the buffer once too small for world capture) gave a scene with nothing in
/// it and no other sign.
fn refused(kind: &str, count: &std::sync::atomic::AtomicU32, detail: &str) {
    let n = count.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 3 || n.is_multiple_of(1024) {
        eprintln!("[rt] warning: vertex program not captured ({kind}, {n} so far): {detail}");
    }
}

/// The capture edit of a decompiled vertex program ([`hlsl::patch_vertex`]). Returns 1 with
/// the result in `out` (`out_size` bytes, NUL-terminated), 0 when it doesn't apply or fit
/// (with a warning: the draw then casts no ray-traced shadow).
///
/// # Safety
/// `hlsl` is a NUL-terminated string; `out` holds `out_size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ph_rt_patch_vs(
    hlsl: *const c_char,
    out: *mut c_char,
    out_size: u32,
) -> c_int {
    use std::sync::atomic::AtomicU32;
    static SHAPE: AtomicU32 = AtomicU32::new(0);
    static ROOM: AtomicU32 = AtomicU32::new(0);
    if hlsl.is_null() || out.is_null() {
        return 0;
    }
    std::panic::catch_unwind(|| {
        // SAFETY: the caller's contract.
        let Ok(text) = unsafe { CStr::from_ptr(hlsl) }.to_str() else {
            refused("not UTF-8", &SHAPE, "");
            return 0;
        };
        let Some(p) = hlsl::patch_vertex(text, world_vp(), model()) else {
            let main = text
                .lines()
                .find(|l| l.contains("main("))
                .unwrap_or("no main");
            refused("unrecognised shape", &SHAPE, main.trim());
            return 0;
        };
        if p.len() + 1 > out_size as usize {
            refused(
                "edit too large",
                &ROOM,
                &format!("{} bytes for a {out_size}-byte buffer", p.len() + 1),
            );
            return 0;
        }
        // SAFETY: `out` holds out_size bytes, checked above.
        unsafe {
            std::ptr::copy_nonoverlapping(p.as_ptr(), out.cast::<u8>(), p.len());
            *out.add(p.len()) = 0;
        }
        1
    })
    .unwrap_or(0)
}

/// What a replacement pixel program does with ray tracing, from its text: nothing; files rays
/// (names `ph_rt_req`: a late bit, and a request pass without `PH_RT_LATE`); or only reads and
/// writes the GI exchange or reads the visibility buffer (names `ph_rt_gi` or `ph_rt_vis`
/// without `ph_rt_req`: set 1 and mode 3, no bit, no request pass, so water and glass taking
/// traced reflections, and lit programs reading a light list's shadows ([`list`]), leave the
/// light draws' 32 bits alone).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PsClass {
    None = 0,
    Trace = 1,
    Exchange = 2,
}

#[must_use]
pub fn ps_class(ps: &[u8]) -> PsClass {
    let has = |n: &[u8]| ps.windows(n.len()).any(|w| w == n);
    if has(b"ph_rt_req") {
        PsClass::Trace
    } else if has(b"ph_rt_gi") || has(b"ph_rt_vis") {
        PsClass::Exchange
    } else {
        PsClass::None
    }
}

mod ffi {
    use super::capture::Captured;
    #[cfg(target_os = "macos")]
    use super::metal::State;
    use super::native;
    use super::{AVAILABLE, Ordering};
    #[cfg(target_os = "macos")]
    use objc2::rc::Retained;
    #[cfg(target_os = "macos")]
    use objc2::runtime::ProtocolObject;
    #[cfg(target_os = "macos")]
    use objc2_metal::{MTLBuffer, MTLCommandQueue, MTLDevice, MTLSharedEvent};
    use std::ffi::{c_int, c_void};
    use std::sync::Mutex;

    /// The backend's state. Only the backend's encoding thread calls in, so the lock is never
    /// contended; it is there so the state needs no `unsafe` to be shared.
    static STATE: Mutex<Option<Shared>> = Mutex::new(None);

    /// Which backend builds and traces: Metal through MoltenVK's interop, or plain Vulkan
    /// ([`super::native`]).
    pub(super) enum Backend {
        #[cfg(target_os = "macos")]
        Metal(Box<State>),
        Native(Box<native::State>),
    }

    /// The state behind the lock.
    struct Shared(Backend);
    // SAFETY: the Metal objects it can hold (a device, buffers, an acceleration structure) are
    // thread-safe to use from any thread (Metal documents them so), and the lock gives one
    // thread at a time the buffers' CPU-side contents. The native state is plain data.
    unsafe impl Send for Shared {}

    fn with<R>(f: impl FnOnce(&mut Backend) -> R) -> Option<R> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut g = STATE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            g.as_mut().map(|s| f(&mut s.0))
        }))
        .ok()
        .flatten()
    }

    /// [`with`] the Metal state, when that is the backend.
    #[cfg(target_os = "macos")]
    pub(super) fn with_metal<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
        with(|b| match b {
            Backend::Metal(s) => Some(f(s)),
            Backend::Native(_) => None,
        })
        .flatten()
    }

    /// [`with`] the native backend's state, when that is the backend.
    pub(super) fn with_native<R>(f: impl FnOnce(&mut native::State) -> R) -> Option<R> {
        with(|b| match b {
            Backend::Native(s) => Some(f(s)),
            #[cfg(target_os = "macos")]
            Backend::Metal(_) => None,
        })
        .flatten()
    }

    /// GI's prepare pass for `frame` (parity `parity`) is in the backend's submit before the
    /// next trace, which then traces its rays too (either backend).
    pub(super) fn gi_frame(frame: u32, parity: u32) {
        let _ = with(|b| match b {
            #[cfg(target_os = "macos")]
            Backend::Metal(s) => s.gi_frame(frame, parity),
            Backend::Native(s) => s.gi_frame(frame, parity),
        });
    }

    /// Starts ray tracing on plain Vulkan (no Metal interop): the backend captures its scene
    /// draws into its own buffers ([`super::native`]). Returns 1 when started. On a Mac this
    /// is what `PH_RT_NATIVE=1` asks the backend for.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_rt_vk_init_native() -> c_int {
        std::panic::catch_unwind(|| {
            *STATE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) =
                Some(Shared(Backend::Native(Box::new(native::State::new()))));
            super::NATIVE.store(true, Ordering::Release);
            AVAILABLE.store(true, Ordering::Release);
            1
        })
        .unwrap_or(0)
    }

    /// The native backend's mapped buffers: capture (`cap_verts` vertices), requests
    /// (`req_cap` rays after the header) and visibility (`vis_bytes`). Returns 1 when taken.
    ///
    /// # Safety
    /// Each pointer is null or mapped, host-coherent memory of at least the size given, live
    /// until the next call; the backend has the GPU finished with them before each trace.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ph_rt_vk_buffers_native(
        cap: *const f32,
        cap_verts: u32,
        req: *mut u8,
        req_cap: u32,
        vis: *mut u32,
        vis_bytes: u64,
    ) -> c_int {
        let Ok(vis_bytes) = usize::try_from(vis_bytes) else {
            return 0;
        };
        with(|b| match b {
            Backend::Native(s) => {
                // SAFETY: the caller's contract.
                unsafe { s.set_buffers(cap, cap_verts, req, req_cap, vis, vis_bytes) };
                1
            }
            #[cfg(target_os = "macos")]
            Backend::Metal(_) => 0,
        })
        .unwrap_or(0)
    }

    /// After [`ph_rt_vk_init_native`], on a device [`super::rq::ph_rt_vk_rq_create_device`]
    /// created with ray query: moves the trace to the GPU. Returns 1 when it did, 0 when the
    /// CPU keeps tracing (no ray query, or a step failed).
    ///
    /// # Safety
    /// `gipa` is `vkGetInstanceProcAddr`; `instance`, `phys` and `device` live handles.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ph_rt_vk_rq_init(
        gipa: *mut c_void,
        instance: *mut c_void,
        phys: *mut c_void,
        device: *mut c_void,
    ) -> c_int {
        std::panic::catch_unwind(|| {
            // SAFETY: the caller's contract.
            let Some(t) = (unsafe { super::rq::start(gipa, instance, phys, device) }) else {
                return 0;
            };
            let desc = t.desc().clone();
            with(|b| match b {
                Backend::Native(s) => {
                    s.set_gpu(t);
                    super::NATIVE_GPU.store(true, Ordering::Release);
                    // World-space structures (kept meshes, instances, DDGI, materials) as on
                    // Metal (`metal::State::new`): when the game has named its view-projection
                    // by now, unless PH_RT_NATIVE_WORLD=0. Without a named one the capture
                    // stays in ray space, so world mode would trace the wrong positions.
                    if super::native_world_setting(
                        std::env::var("PH_RT_NATIVE_WORLD").ok().as_deref(),
                    ) && super::named_world_vp().is_some()
                        && s.start_world()
                    {
                        super::NATIVE_WORLD.store(true, Ordering::Release);
                    }
                    eprintln!("{}", desc.line(super::NATIVE_WORLD.load(Ordering::Acquire)));
                    1
                }
                #[cfg(target_os = "macos")]
                Backend::Metal(_) => 0,
            })
            .unwrap_or(0)
        })
        .unwrap_or(0)
    }

    /// The native backend's buffers as `VkBuffer`s, for the GPU tracer: capture, requests
    /// (`req_cap` rays after the header), visibility (`vis_bytes`). Each needs transfer use.
    /// Returns 1 when the GPU tracer took them.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_rt_vk_buffers_rq(
        cap: u64,
        req: u64,
        req_cap: u32,
        vis: u64,
        vis_bytes: u64,
    ) -> c_int {
        use ash::vk::Handle;
        with(|b| match b {
            Backend::Native(s) => c_int::from(s.set_gpu_buffers(
                ash::vk::Buffer::from_raw(cap),
                ash::vk::Buffer::from_raw(req),
                req_cap,
                ash::vk::Buffer::from_raw(vis),
                vis_bytes,
            )),
            #[cfg(target_os = "macos")]
            Backend::Metal(_) => 0,
        })
        .unwrap_or(0)
    }

    /// 1 when the native backend traces on the GPU ([`ph_rt_vk_trace_cmd`] in place of
    /// [`ph_rt_vk_trace`]).
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_rt_vk_native_gpu() -> c_int {
        with(|b| match b {
            Backend::Native(s) => c_int::from(s.gpu()),
            #[cfg(target_os = "macos")]
            Backend::Metal(_) => 0,
        })
        .unwrap_or(0)
    }

    /// Records the native GPU trace into `cmd` (outside a render pass, after the frame's draws;
    /// [`ph_rt_vk_clear`] first). Returns 1 when it traced.
    ///
    /// # Safety
    /// `cmd` is a command buffer recording on the backend's queue.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ph_rt_vk_trace_cmd(cmd: *mut c_void) -> c_int {
        use ash::vk::Handle;
        if cmd.is_null() {
            return 0;
        }
        let cb = ash::vk::CommandBuffer::from_raw(cmd as u64);
        with(|b| match b {
            // SAFETY: the caller's contract.
            Backend::Native(s) => c_int::from(unsafe { s.record_gpu(cb) }),
            #[cfg(target_os = "macos")]
            Backend::Metal(_) => 0,
        })
        .unwrap_or(0)
    }

    /// Starts the effect's state on `device` (the `id<MTLDevice>` behind the Vulkan device).
    /// Returns 1 when the device can trace, else 0 and nothing else runs.
    ///
    /// # Safety
    /// `device` is null or a live `id<MTLDevice>`.
    #[cfg(target_os = "macos")]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ph_rt_vk_init(device: *mut c_void) -> c_int {
        if device.is_null() {
            return 0;
        }
        std::panic::catch_unwind(|| {
            // SAFETY: the caller's contract; retain keeps the device for the state's life.
            let Some(dev) =
                (unsafe { Retained::retain(device.cast::<ProtocolObject<dyn MTLDevice>>()) })
            else {
                return 0;
            };
            if !super::metal::supported(&dev) {
                return 0;
            }
            *STATE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) =
                Some(Shared(Backend::Metal(Box::new(State::new(dev)))));
            AVAILABLE.store(true, Ordering::Release);
            1
        })
        .unwrap_or(0)
    }

    /// The backend's buffers (borrowed `id<MTLBuffer>`s, retained here): capture (`cap_verts`
    /// vertices), requests (`req_cap` rays after the header) and visibility.
    ///
    /// # Safety
    /// Each pointer is null or a live `id<MTLBuffer>` of at least the sizes given.
    #[cfg(target_os = "macos")]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ph_rt_vk_buffers(
        cap: *mut c_void,
        cap_verts: u32,
        req: *mut c_void,
        req_cap: u32,
        vis: *mut c_void,
    ) -> c_int {
        if cap.is_null() || req.is_null() || vis.is_null() {
            return 0;
        }
        let retain = |p: *mut c_void| {
            // SAFETY: the caller's contract.
            unsafe { Retained::retain(p.cast::<ProtocolObject<dyn MTLBuffer>>()) }
        };
        let (Some(c), Some(r), Some(v)) = (retain(cap), retain(req), retain(vis)) else {
            return 0;
        };
        with_metal(|s| {
            s.wait_idle();
            s.set_buffers(c, cap_verts, r, req_cap, v);
        })
        .map_or(0, |()| 1)
    }

    /// The `id<MTLCommandQueue>` behind the backend's queue (borrowed, retained here): traces
    /// go on it. Returns 1 when taken.
    ///
    /// # Safety
    /// `queue` is null or a live `id<MTLCommandQueue>`.
    #[cfg(target_os = "macos")]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ph_rt_vk_queue(queue: *mut c_void) -> c_int {
        // SAFETY: the caller's contract.
        let Some(q) =
            (unsafe { Retained::retain(queue.cast::<ProtocolObject<dyn MTLCommandQueue>>()) })
        else {
            return 0;
        };
        with_metal(|s| s.set_queue(q)).map_or(0, |()| 1)
    }

    /// The `id<MTLSharedEvent>` behind the backend's timeline semaphore (borrowed, retained
    /// here): traces wait for and signal it on the GPU. Returns 1 when taken.
    ///
    /// # Safety
    /// `event` is null or a live `id<MTLSharedEvent>`.
    #[cfg(target_os = "macos")]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ph_rt_vk_event(event: *mut c_void) -> c_int {
        // SAFETY: the caller's contract.
        let Some(ev) =
            (unsafe { Retained::retain(event.cast::<ProtocolObject<dyn MTLSharedEvent>>()) })
        else {
            return 0;
        };
        with_metal(|s| s.set_event(ev)).map_or(0, |()| 1)
    }

    /// The backend could not set ray tracing up after [`ph_rt_vk_init`] (its pipeline layout
    /// has no set 1): games must not ask for it.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_rt_vk_lost() {
        AVAILABLE.store(false, Ordering::Release);
    }

    /// Traces the rays the request passes filed since the last call, building the frame's
    /// structure first if it isn't yet. With the event, on the GPU after it reaches `wait`, then
    /// signals `signal`; without, the backend has waited for its work and this waits for its
    /// own. Returns 1 when it committed its work (with the event, it then signals `signal`).
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_rt_vk_trace(wait: u64, signal: u64) -> c_int {
        with(|b| match b {
            #[cfg(target_os = "macos")]
            Backend::Metal(s) => c_int::from(s.trace(wait, signal)),
            Backend::Native(s) => c_int::from(s.trace(wait, signal)),
        })
        .unwrap_or(0)
    }

    /// Has the next [`ph_rt_vk_trace`] zero `len` bytes of the visibility buffer from `off`
    /// after its rays.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_rt_vk_clear(off: u64, len: u64) {
        if let (Ok(off), Ok(len)) = (usize::try_from(off), usize::try_from(len)) {
            let _ = with(|b| match b {
                #[cfg(target_os = "macos")]
                Backend::Metal(s) => s.set_clear(off, len),
                Backend::Native(s) => s.set_clear(off, len),
            });
        }
    }

    /// Takes a scene draw's triangles: `vertex_count` vertices, `index_count` u32 indices at
    /// `indices` (or none, a plain list), a strip when `strip` is nonzero, into depth target
    /// `depth`, drawn with backend texture `tex` first (0: none; its material for GI's hits,
    /// [`super::material`]). Returns 1 with the draw's first vertex in the capture buffer and the end of its
    /// indices and its model-matrix slot in `out` (three u32), 0 when it isn't captured, or 2
    /// when, with `may_skip` (the backend has the draw's pipeline with the game's own vertex
    /// program ready), it needs no capture: a kept mesh whose hits read its arena copy.
    ///
    /// # Safety
    /// `indices` is null or holds `index_count` u32s; `out` holds three u32s.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ph_rt_capture(
        vertex_count: u32,
        indices: *const u32,
        index_count: u32,
        strip: c_int,
        depth: u32,
        tex: u32,
        may_skip: c_int,
        out: *mut u32,
    ) -> c_int {
        if out.is_null() {
            return 0;
        }
        let idx = (!indices.is_null() && index_count > 0)
            // SAFETY: the caller's contract.
            .then(|| unsafe { std::slice::from_raw_parts(indices, index_count as usize) });
        let material = super::material::ph_rt_tex_material(tex);
        let (strip, may_skip) = (strip != 0, may_skip != 0);
        match with(|b| match b {
            #[cfg(target_os = "macos")]
            Backend::Metal(s) => {
                s.capture_with(vertex_count, idx, strip, depth, material, may_skip)
            }
            Backend::Native(s) => {
                s.capture_with(vertex_count, idx, strip, depth, material, may_skip)
            }
        })
        .flatten()
        {
            Some(Captured {
                uncaptured: true, ..
            }) => 2,
            Some(Captured {
                base,
                idx_end,
                slot,
                uncaptured: false,
            }) => {
                // SAFETY: `out` holds three u32s.
                unsafe {
                    *out = base;
                    *out.add(1) = idx_end;
                    *out.add(2) = slot;
                }
                1
            }
            None => 0,
        }
    }

    /// The capture push constant's `pad` for scene draws: where world-mode capture leaves the
    /// frame's transform (in vertices; 0 when not tracing).
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_rt_xform_slot() -> u32 {
        with(|b| match b {
            #[cfg(target_os = "macos")]
            Backend::Metal(s) => s.xform_slot(),
            Backend::Native(s) => s.xform_slot(),
        })
        .unwrap_or(0)
    }

    /// `PH_RT_LATE=2`'s bit table ([`super::late_bits`]).
    static LATE_BITS: std::sync::Mutex<super::late_bits::LateBits> =
        std::sync::Mutex::new(super::late_bits::LateBits::new());

    fn late_bits<R>(f: impl FnOnce(&mut super::late_bits::LateBits) -> R) -> R {
        f(&mut LATE_BITS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner))
    }

    /// [`super::ps_class`] of a NUL-terminated pixel program (0 for null).
    ///
    /// # Safety
    /// `ps` is null or a NUL-terminated string.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ph_rt_ps_class(ps: *const std::ffi::c_char) -> u32 {
        if ps.is_null() {
            return 0;
        }
        // SAFETY: the caller's contract.
        let s = unsafe { std::ffi::CStr::from_ptr(ps) };
        super::ps_class(s.to_bytes()) as u32
    }

    /// `PH_RT_LATE=2`: the visibility bit for the next late draw of pixel program `fs` this
    /// frame, or `u32::MAX` (none: the draw keeps its raster shadows).
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_rt_late_bit(fs: u64) -> u32 {
        late_bits(|t| t.take(fs))
    }

    /// `PH_RT_LATE=2`: the frame's late draws are done (their names are the next frame's).
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_rt_late_end() {
        late_bits(super::late_bits::LateBits::end_frame);
    }

    /// `PH_RT_LATE=2`: the visibility buffer was made again, empty: no draw has an answer.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_rt_late_reset() {
        late_bits(super::late_bits::LateBits::reset);
    }

    /// `PH_RT_LOG`: unset, nothing; `window`, only the ten-second summary
    /// ([`super::window`]); anything else, a line or two a frame as well.
    fn log_modes() -> (bool, bool) {
        static LOG: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
        *LOG.get_or_init(|| match std::env::var_os("PH_RT_LOG") {
            None => (false, false),
            Some(v) if v == "window" => (false, true),
            Some(_) => (true, true),
        })
    }

    /// One frame into the summary window, printing its line when the window ends.
    /// The frame's light draws, traced and untraced (the backend's count, before
    /// [`ph_rt_end_frame`]).
    static LIGHTS: [std::sync::atomic::AtomicU32; 2] = [
        std::sync::atomic::AtomicU32::new(0),
        std::sync::atomic::AtomicU32::new(0),
    ];

    /// `PH_RT_LOG`: this frame's light draws that traced and those left untraced.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_rt_lights(traced: u32, untraced: u32) {
        LIGHTS[0].store(traced, Ordering::Relaxed);
        LIGHTS[1].store(untraced, Ordering::Relaxed);
    }

    fn window_frame(gpu_ms: [f32; 3], w: Option<&perihelion_rt::world::WorldStats>) {
        static WIN: std::sync::Mutex<super::window::Window> =
            std::sync::Mutex::new(super::window::Window::new());
        let mut win = WIN
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(line) = win.frame(
            std::time::Instant::now(),
            gpu_ms,
            w.map_or(0, |w| w.builds),
            w.map_or(0, |w| w.built_triangles),
            [
                LIGHTS[0].swap(0, Ordering::Relaxed),
                LIGHTS[1].swap(0, Ordering::Relaxed),
            ],
        ) {
            eprintln!("{line}");
        }
    }

    /// The frame has been committed: start the next one.
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_rt_end_frame() {
        let (log, win) = log_modes();
        let _ = with(|b| match b {
            #[cfg(target_os = "macos")]
            Backend::Metal(s) => end_metal(s, log, win),
            Backend::Native(s) => {
                let gpu_ms = if log || win {
                    s.take_gpu_ms()
                } else {
                    [0.0; 3]
                };
                if win {
                    window_frame(gpu_ms, s.world_stats().as_ref());
                }
                if log {
                    let (tris, draws, traces, rays) = s.counts();
                    if s.gpu() {
                        let [b, t, gi] = gpu_ms;
                        eprintln!(
                            "[rt] frame: {tris} triangles captured in {draws} draws; native Vulkan, traced on the GPU (ray query): {traces} traces so far; GPU {b:.3} ms building, {t:.3} ms tracing, {gi:.3} ms GI rays, read back since the last frame"
                        );
                        if let Some(w) = s.world_stats() {
                            log_world(&w);
                        }
                    } else {
                        eprintln!(
                            "[rt] frame: {tris} triangles captured in {draws} draws; native Vulkan, traced on the CPU: {traces} traces, {rays} rays so far"
                        );
                    }
                }
                s.end_frame();
            }
        });
    }

    /// World mode's frame line (with `PH_RT_LOG`), on either backend.
    fn log_world(w: &perihelion_rt::world::WorldStats) {
        eprintln!(
            "[rt] world: {} draws ({} instanced, {} of them placed from shared levels, {} per-frame); {} builds, {} triangles built; {} meshes kept ({} shared, {} triangles); deforming level {} ({} members), {} fresh; not instanced: {} unmeasured, {} unsteady, {} waiting",
            w.draws,
            w.instanced,
            w.derived,
            w.volatile,
            w.builds,
            w.built_triangles,
            w.meshes,
            w.shared,
            w.kept_triangles,
            if w.members == 0 {
                "empty"
            } else if w.refitted {
                "refitted"
            } else {
                "built"
            },
            w.members,
            w.fresh,
            w.unmeasured,
            w.unsteady,
            w.waiting
        );
    }
    /// The Metal frame's log line (with `PH_RT_LOG`) and summary window, then its end.
    #[cfg(target_os = "macos")]
    fn end_metal(s: &mut State, log: bool, win: bool) {
        {
            let gpu = (log || win).then(|| s.take_gpu_seconds().map(|x| x * 1e3));
            if win && let Some(g) = gpu {
                #[allow(clippy::cast_possible_truncation)]
                window_frame(g.map(|x| x as f32), s.world_stats().as_ref());
            }
            if log && let Some([b, t, gi]) = gpu {
                let (captured, m, traces) = s.counts();
                let world = s.world_stats();
                // The ray-space buckets' counts, or (in world mode) a pointer to the world line.
                let structure = if world.is_some() {
                    "world-space levels (below)".to_owned()
                } else {
                    format!(
                        "{} draws in the structure ({} built, {} triangles; {} refitted, {} triangles; {} kept)",
                        m.meshes,
                        m.built,
                        m.built_triangles,
                        m.refitted,
                        m.refitted_triangles,
                        m.cached
                    )
                };
                eprintln!(
                    "[rt] frame: {captured} triangles captured; {structure}, {traces} traces so far; Metal GPU {b:.3} ms building, {t:.3} ms tracing, {gi:.3} ms GI rays, finished since the last frame",
                );
                if let Some(w) = world {
                    log_world(&w);
                }
            }
            s.end_frame();
        }
    }
}

#[cfg(test)]
mod class_tests {
    use super::{PsClass, ps_class};

    #[test]
    fn pixel_programs_are_classed_by_what_they_name() {
        assert_eq!(ps_class(b"float4 main() { return 1; }"), PsClass::None);
        // A light shader files rays (it also names the exchange: still a tracing draw).
        let light = b"RWByteAddressBuffer ph_rt_req; RWByteAddressBuffer ph_rt_vis; RWByteAddressBuffer ph_rt_gi;";
        assert_eq!(ps_class(light), PsClass::Trace);
        // Water reading traced reflections: the exchange alone, no bit.
        let water = b"[[vk::binding(3, 1)]] RWByteAddressBuffer ph_rt_gi;";
        assert_eq!(ps_class(water), PsClass::Exchange);
        // A lit program reading a light list's shadows from the visibility buffer: no bit either.
        let lit = b"[[vk::binding(2, 1)]] RWByteAddressBuffer ph_rt_vis;";
        assert_eq!(ps_class(lit), PsClass::Exchange);
        assert_eq!(ps_class(b""), PsClass::None);
        // SAFETY: a literal with its NUL; null is allowed.
        unsafe {
            assert_eq!(super::ffi::ph_rt_ps_class(c"ph_rt_gi".as_ptr()), 2);
            assert_eq!(super::ffi::ph_rt_ps_class(std::ptr::null()), 0);
        }
    }
}

#[cfg(test)]
mod world_tests {
    use super::native_world_setting;

    /// Native world mode is on like Metal's, unless the setting is 0.
    #[test]
    fn native_world_mode_is_on_unless_turned_off() {
        assert!(native_world_setting(None));
        assert!(native_world_setting(Some("1")));
        assert!(!native_world_setting(Some("0")));
        assert!(!native_world_setting(Some(" 0 ")));
    }
}
