//! The ray tracer's part in the game's drawing ([`crate::rsx::rt`]): in a draw, before it is recorded, and in the
//! end of a frame.
//!
//! MoltenVK has no Vulkan ray tracing, so on a Mac the tracing runs in Metal on the `MTLBuffer`s behind three Vulkan
//! buffers (`VK_EXT_metal_objects`); elsewhere, and there with `PH_RT_NATIVE=1`, on the GPU with ray query or on the
//! CPU. The buffers are descriptor set 1 of every pipeline of the game's: the capture (scene vertices in ray space,
//! which variants of the scene's vertex programs write), the requests (rays the light shaders file) and the
//! visibility (what became of them).
//!
//! A light draw is drawn twice: a pass that only files its rays, then, once they are traced, the draw itself, which
//! reads them. With `PH_RT_LATE` it is drawn once, filing rays for the one trace at the frame's end and reading the
//! frame before's, so that shadows trail the picture by a frame.

use super::bound::{Draw, Into};
use super::draw::draw;
use super::objects::Kind;
use super::open::{First, here};
use super::state::{Call, Table};
use super::{Engine, batches};
use crate::rsx::msaa;
use crate::rsx::rt::{self, gi, host, list};
use crate::rsx::vulkan::geometry::ffi::indices as mesh_indices;
use crate::rsx::vulkan::memory::{Buffer, Memory, memory};
use crate::rsx::vulkan::metal;
use crate::rsx::vulkan::programs::{Program, ffi as programs};
use crate::rsx::vulkan::{device, instance};
use ash::vk;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// The capture's room, 48 MB: a frame's scene vertices.
const VERTICES: u32 = 4 << 20;
/// Of each buffer until a draw wants to trace: set 1 is always there.
const LITTLE: u32 = 64;
/// The bits a pixel's visibility has, one a light draw.
const BITS: u32 = 32;
/// `rsx_topology`'s triangles and triangle strip.
const TRIANGLES: u32 = 4;
const STRIP: u32 = 5;

/// The push constants, as [`rt::hlsl::PUSH`] declares them. All 0 keeps the game's own shadows.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Push {
    viewport: [f32; 4],
    base: i32,
    on: u32,
    scale: f32,
    pad: u32,
    mode: u32,
    bit: u32,
    width: u32,
    cap: u32,
    height: u32,
    list: u32,
}
const _: () = assert!(size_of::<Push>() == 56);

/// What the device was made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// With `VK_EXT_metal_objects`, and timeline semaphores.
    Metal {
        timeline: bool,
    },
    Native,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Late {
    /// Each light draw waits for its own rays.
    No,
    /// A draw's bit is its place in the frame's order.
    ByPlace,
    /// It follows the draw's pixel program and its place among that program's draws, so a light draw added, dropped
    /// or moved doesn't make the others read each other's shadows for a frame.
    ByName,
}

/// The game sets these at its first frame's end, after the device and the first, little buffers are there, so they
/// are read when a draw first wants to trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Settings {
    /// `PH_RT_LATE`.
    late: Late,
    /// `PH_RT_STEP`: a ray every so many pixels each way, the light shaders blending the rest.
    step: u32,
    /// `PH_RT_GI` with `PH_RT_LATE`: diffuse GI at quarter resolution ([`gi`]).
    gi: bool,
}

impl Settings {
    /// `value` of a variable's name.
    fn new(value: impl Fn(&str) -> Option<&'static [u8]>) -> Self {
        let late = match value("PH_RT_LATE").and_then(<[u8]>::first) {
            Some(b'1') => Late::ByPlace,
            Some(b'2') => Late::ByName,
            _ => Late::No,
        };
        let step = value("PH_RT_STEP")
            .and_then(|v| str::from_utf8(v).ok()?.trim().parse().ok())
            .filter(|n| (1..=8).contains(n));
        Self {
            late,
            step: step.unwrap_or(2),
            gi: late != Late::No && value("PH_RT_GI").is_some_and(|v| v.starts_with(b"1")),
        }
    }
}

struct Rays {
    device: ash::Device,
    native: bool,
    layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    /// The capture, the requests and the visibility, the set's first three bindings.
    buffers: [Buffer; 3],
    /// What they have room for: vertices, requests, pixels, and light-list entries in a half of the visibility
    /// ([`list`]).
    vertices: u32,
    requests: u32,
    pixels: u32,
    listed: u32,
    /// The pixels of a larger target seen this frame: the buffers grow at its end.
    wants: u32,
    settings: Option<Settings>,
    /// The Metal traces go between the submits on the GPU ([`metal`]). Without it the CPU waits for the GPU before
    /// each trace.
    ordered: bool,
    /// Draws filed under a bit this frame, and which half of the visibility into. The other one is read.
    late_draws: u32,
    second_half: bool,
    /// The set's fourth binding: GI's exchange, or something too small for the shaders' stores while it is off.
    exchange: vk::Buffer,
    no_exchange: Buffer,
    /// The size GI was started at, and a larger one seen this frame.
    gi: [u32; 2],
    gi_wants: Option<[u32; 2]>,
    /// This frame's light draws, traced and not.
    lights: [u32; 2],
    /// Another for each traced draw, 1 to 255: marks the pixels it filed.
    tag: u32,
}

/// The thread that draws has it to itself.
static RAYS: Mutex<Option<Rays>> = Mutex::new(None);

/// It can trace: set 1 is there and its buffers are. Apart from [`RAYS`], since programs are made while that is held.
static THERE: AtomicBool = AtomicBool::new(false);

fn rays() -> MutexGuard<'static, Option<Rays>> {
    RAYS.lock().unwrap_or_else(PoisonError::into_inner)
}

pub fn there() -> bool {
    THERE.load(Relaxed)
}

const fn area(size: [u32; 2]) -> u64 {
    size[0] as u64 * size[1] as u64
}

/// Gives the open batch to the GPU, `wait`: and until it has nothing left. There is no engine at the start.
fn submit(e: Option<&mut Engine>, wait: bool) {
    let none = vk::Semaphore::null();
    // SAFETY: no semaphores, and without an engine no pass.
    unsafe {
        match e {
            Some(e) => e.submit(wait, none, none),
            None => batches::submit(wait, none, none),
        }
    };
}

/// Readies the tracer on the attached device: the layout of its set, and the bytes it pushes. None when
/// this device can't. After the batches, before the pipelines' layout; [`close`] is needed either way.
pub fn open(how: How) -> Option<(vk::DescriptorSetLayout, u32)> {
    let (device, _) = device()?;
    let mut r = Rays {
        device,
        native: how == How::Native,
        layout: vk::DescriptorSetLayout::null(),
        pool: vk::DescriptorPool::null(),
        set: vk::DescriptorSet::null(),
        buffers: [Buffer::default(); 3],
        vertices: 0,
        requests: 0,
        pixels: 0,
        listed: 0,
        wants: 0,
        settings: None,
        ordered: false,
        late_draws: 0,
        second_half: false,
        exchange: vk::Buffer::null(),
        no_exchange: Buffer::default(),
        gi: [0; 2],
        gi_wants: None,
        lights: [0; 2],
        tag: 0,
    };
    let started = match how {
        #[cfg(target_os = "macos")]
        How::Metal { .. } => r.start_metal(),
        #[cfg(not(target_os = "macos"))]
        How::Metal { .. } => false,
        How::Native => start_native(&r.device),
    };
    let ready = started
        && match r.bind() {
            Ok(()) => r.make(None, [LITTLE; 3]),
            Err(e) => {
                eprintln!("[RSX vulkan] ray-traced shadows: no descriptor set ({e})");
                false
            }
        };
    if started && !ready {
        host::lost();
    }
    let layout = r.layout;
    THERE.store(ready, Relaxed);
    *rays() = Some(r);
    ready.then_some((layout, size_of::<Push>() as u32))
}

/// Destroys it all, once nothing uses it: after the pipelines and the batches.
pub fn close() {
    THERE.store(false, Relaxed);
    let Some(r) = rays().take() else { return };
    if let Some(m) = memory() {
        for b in r.buffers.into_iter().chain([r.no_exchange]) {
            m.destroy_buffer(b);
        }
    }
    // SAFETY: the device is live, and nothing uses them. Vulkan takes a null one.
    unsafe {
        r.device.destroy_descriptor_pool(r.pool, None);
        r.device.destroy_descriptor_set_layout(r.layout, None);
    }
}

fn start_native(device: &ash::Device) -> bool {
    host::start_native();
    let on_gpu = instance().is_some_and(|(instance, physical)| {
        // SAFETY: the attached device, of that physical one and that instance.
        unsafe { host::start_ray_query(&instance, physical, device) }
    });
    let how = if on_gpu {
        "on the GPU (ray query)"
    } else {
        "on the CPU"
    };
    eprintln!("[RSX vulkan] ray-traced shadows: native Vulkan, traced {how}");
    true
}

#[cfg(target_os = "macos")]
impl Rays {
    fn start_metal(&mut self) -> bool {
        // SAFETY: `MoltenVK`'s live device, or null.
        let ok = unsafe { host::start_metal(metal::own_device()) };
        eprintln!(
            "[RSX vulkan] ray-traced shadows: {}",
            if ok {
                "available (Metal through VK_EXT_metal_objects)"
            } else {
                "unavailable (the Metal device does not ray trace)"
            }
        );
        if !ok {
            return false;
        }
        if let Some(event) = metal::event() {
            // SAFETY: `MoltenVK`'s live event.
            self.ordered = unsafe { host::set_event(event) };
        }
        eprintln!(
            "[RSX vulkan] ray-traced shadows: {}",
            if self.ordered {
                "ordered on the GPU (timeline semaphore as MTLSharedEvent)"
            } else {
                "the CPU waits for the GPU before each trace"
            }
        );
        true
    }

    /// Hands Metal the buffers.
    fn give_metal(&self, vertices: u32, requests: u32) -> bool {
        let behind = self.buffers.map(|b| {
            let mut found = vk::ExportMetalBufferInfoEXT::default().memory(b.memory);
            metal::exported(&mut found);
            found.mtl_buffer
        });
        // SAFETY: `MoltenVK`'s live buffers, or null, of those sizes.
        unsafe { host::set_metal_buffers(behind, vertices, requests) }
    }
}

impl Rays {
    fn settings(&mut self) -> Settings {
        *self
            .settings
            .get_or_insert_with(|| Settings::new(|name| crate::env::value(name.as_bytes())))
    }

    /// The buffers have been made for a scene.
    const fn full(&self) -> bool {
        self.vertices >= VERTICES
    }

    /// The trace's end can be waited for on the GPU, or is on it.
    const fn follows(&self) -> bool {
        self.ordered || self.native
    }

    /// The set, with nothing in it.
    fn bind(&mut self) -> Result<(), vk::Result> {
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let kind = vk::DescriptorType::STORAGE_BUFFER;
        let bindings: [_; 4] = std::array::from_fn(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(kind)
                .descriptor_count(1)
                .stage_flags(stages)
        });
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(kind)
            .descriptor_count(4)];
        let pool = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&sizes);
        // SAFETY: the device is live, and what each is made from was made just before.
        unsafe {
            self.layout = self.device.create_descriptor_set_layout(&info, None)?;
            self.pool = self.device.create_descriptor_pool(&pool, None)?;
            let layouts = [self.layout];
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.pool)
                .set_layouts(&layouts);
            self.set = self.device.allocate_descriptor_sets(&info)?[0];
        }
        Ok(())
    }

    /// Makes the three buffers anew, for so many vertices, requests and pixels, once the GPU is done with the old ones,
    /// and points the set and the tracer at them. Whether it did.
    fn make(&mut self, e: Option<&mut Engine>, [vertices, requests, pixels]: [u32; 3]) -> bool {
        submit(e, true);
        let Some(m) = memory() else { return false };
        for b in &mut self.buffers {
            m.destroy_buffer(std::mem::take(b));
        }
        (self.vertices, self.requests, self.pixels, self.listed) = (0, 0, 0, 0);
        // The little ones come before the settings can be read, and are made for either.
        let settings = (vertices >= VERTICES).then(|| self.settings());
        let (listed, bytes) = visibility(settings, pixels);
        if !self.fill(&m, vertices, requests, bytes) {
            eprintln!(
                "[RSX vulkan] ray-traced shadows: no memory for {vertices} vertices and {pixels} pixels"
            );
            return false;
        }
        (self.late_draws, self.second_half) = (0, false);
        if settings.is_some_and(|s| s.late == Late::ByName) {
            host::late_reset();
        }
        if !self.give(vertices, requests, bytes) {
            eprintln!("[RSX vulkan] ray-traced shadows: the tracer didn't take the buffers");
            return false;
        }
        self.point();
        (self.vertices, self.requests) = (vertices, requests);
        (self.pixels, self.listed) = (pixels, listed);
        true
    }

    fn fill(&mut self, m: &Memory, vertices: u32, requests: u32, bytes: u64) -> bool {
        use vk::BufferUsageFlags as Usage;
        // The GPU's tracer copies the capture, and zeroes the count and the half that is next.
        let copied = if self.native {
            Usage::TRANSFER_SRC | Usage::TRANSFER_DST
        } else {
            Usage::empty()
        };
        let usage = Usage::STORAGE_BUFFER | copied;
        let sizes = [
            u64::from(vertices) * 12,
            16 + u64::from(requests) * 32,
            bytes,
        ];
        for (b, size) in self.buffers.iter_mut().zip(sizes) {
            let Ok(made) = m.buffer(size, usage, true) else {
                return false;
            };
            *b = made;
        }
        if self.no_exchange.buffer == vk::Buffer::null() {
            let Ok(made) = m.buffer(16, usage, true) else {
                return false;
            };
            self.no_exchange = made;
        }
        let [_, requests, visibility] = &self.buffers;
        if requests.coherent == 0 {
            return false;
        }
        for (b, n) in [(requests, 16), (visibility, bytes), (&self.no_exchange, 16)] {
            // SAFETY: mapped, at least so large, and the GPU has not been told of it.
            unsafe { b.at.cast::<u8>().write_bytes(0, n as usize) };
        }
        true
    }

    /// Hands the tracer the buffers.
    fn give(&self, vertices: u32, requests: u32, bytes: u64) -> bool {
        #[cfg(target_os = "macos")]
        if !self.native {
            return self.give_metal(vertices, requests);
        }
        let [c, r, v] = &self.buffers;
        // The CPU reads and writes them where they are.
        let null = std::ptr::null_mut();
        let [at_c, at_r, at_v] = if self.buffers.iter().all(|b| b.coherent != 0) {
            [c.at, r.at, v.at]
        } else {
            [null; 3]
        };
        // SAFETY: null, or mapped and coherent, that large, and there until the next ones are given.
        let taken = unsafe {
            host::set_mapped(
                at_c.cast(),
                vertices,
                at_r.cast(),
                requests,
                at_v.cast(),
                bytes as usize,
            )
        };
        taken
            && (!host::on_gpu()
                || host::set_gpu_buffers([c.buffer, r.buffer, v.buffer], requests, bytes))
    }

    /// Points the set at the buffers, which nothing on the GPU uses it for now.
    fn point(&self) {
        let [c, r, v] = self.buffers.map(|b| b.buffer);
        let exchange = if self.exchange == vk::Buffer::null() {
            self.no_exchange.buffer
        } else {
            self.exchange
        };
        let whole = [c, r, v, exchange].map(|b| {
            [vk::DescriptorBufferInfo::default()
                .buffer(b)
                .range(vk::WHOLE_SIZE)]
        });
        let writes: [_; 4] = std::array::from_fn(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&whole[i])
        });
        // SAFETY: the device, the set and the buffers are live, and no batch that uses the set is still to run.
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
    }

    /// The words in one half of the visibility: the draws' page, three a pixel, then the light lists', three an entry.
    const fn half(&self) -> u32 {
        (self.pixels + self.listed) * 3
    }

    /// Where this frame's half starts, in words, or the one it reads.
    const fn from(&self, files: bool) -> u32 {
        if self.second_half == files {
            self.half()
        } else {
            0
        }
    }

    /// Whether the buffers do for a target of `size`. When they don't, the draw keeps the game's shadows, and they grow
    /// at the frame's end: growing at once replaced what earlier draws of the frame had bound, and began the count
    /// of late draws again in its middle.
    fn does(&mut self, size: [u32; 2]) -> bool {
        // GI goes by the largest target that traces: the scene's, not a smaller one that happens to come first.
        let known = area(self.gi).max(self.gi_wants.map_or(0, area));
        if self.full() && area(size) > known && self.settings().gi {
            self.gi_wants = Some(size);
        }
        let pixels = size[0] * size[1];
        if self.full() && self.pixels >= pixels {
            return true;
        }
        self.wants = self.wants.max(pixels);
        false
    }

    fn grow(&mut self, e: &mut Engine) {
        let wants = std::mem::take(&mut self.wants);
        if wants == 0 {
            return;
        }
        let pixels = wants.max(self.pixels);
        // The set stays good for the pipelines that have it.
        if !self.make(Some(e), [VERTICES, pixels, pixels]) && !self.make(Some(e), [LITTLE; 3]) {
            THERE.store(false, Relaxed);
        }
    }

    /// Between frames: nothing is being recorded, and the thread that submits waits here until the device is idle (the
    /// Metal rays go before the Vulkan work that waited for them). The frame just over keeps the old grid.
    fn start_gi(&mut self, e: &mut Engine, size: [u32; 2]) {
        self.gi = size;
        if batches::recording().is_some() {
            submit(Some(e), true);
        }
        let Some((instance, physical)) = instance() else {
            return;
        };
        // SAFETY: the attached device, of that physical one and that instance, which nothing uses once it is idle.
        let exchange = unsafe {
            let _ = self.device.device_wait_idle();
            gi::open(&instance, physical, &self.device, size)
        };
        let said = if exchange.is_some() {
            "on (quarter resolution)"
        } else {
            "unavailable"
        };
        eprintln!("[RSX vulkan] ray-traced GI: {said}");
        if let Some(exchange) = exchange {
            self.exchange = exchange;
            self.point();
        }
    }

    /// The frame's one trace, after its work. It zeroes the half the frame read, where the next one files, and the next
    /// frame's work waits for it on the GPU.
    fn trace(&mut self, e: &mut Engine) {
        let Some(now) = e.operation(First::All, here()) else {
            return;
        };
        // After the light shaders have stored their depths.
        let has_gi = self.exchange != vk::Buffer::null();
        // SAFETY: it is being recorded outside a pass, after a barrier.
        let has_gi = has_gi && unsafe { gi::prepare(now.cmd) };
        host::clear(u64::from(self.from(false)) * 4, u64::from(self.half()) * 4);
        let traced = if self.native && host::on_gpu() {
            // SAFETY: as above.
            let traced = unsafe { host::record(now.cmd) };
            submit(Some(e), false);
            traced
        } else if self.ordered {
            metal::between(
                || submit(Some(e), false),
                |[wait, signal]| host::trace(wait, signal),
            )
        } else {
            submit(Some(e), true);
            host::trace(0, 0)
        };
        self.second_half = !self.second_half;
        // First in the next submit, which waits for the rays. None traced: no new samples.
        if has_gi
            && traced
            && let Some(now) = e.operation(First::All, here())
        {
            // SAFETY: as above.
            unsafe {
                gi::denoise(now.cmd);
                batches::barrier(&self.device, now.cmd);
            }
        }
    }

    /// A captured draw's constants; or None when it needs no capture, and has the pipeline of the pair without one.
    fn capture(&self, t: &Table, p: &Program, c: &Call, d: &mut Draw) -> Option<Push> {
        let none = Some(Push::default());
        let mut swapped = Vec::new();
        // SAFETY: the draw's own, good for the call.
        let Some(indices) = (unsafe { indices(d, &mut swapped) }) else {
            return none;
        };
        // The pair without the capture, if it is built (never waited for).
        let handle = p.plain.load(Relaxed);
        let bare = if p.units == 0 {
            programs::get(handle).and_then(|p| t.pipeline(&p, handle, c.topology, true))
        } else {
            None
        };
        let b = &t.state.bindings;
        let texture = if b.units & 1 == 0 { 0 } else { b.textures[0] };
        let into = [t.state.depth, texture];
        let strip = c.topology == STRIP;
        let Some(got) = host::capture(d.vertex_count, indices, strip, into, bare.is_some()) else {
            return none;
        };
        if got.uncaptured {
            d.pipeline = bare?.0;
            return None;
        }
        let mut viewport = [0.0, 0.0, d.size[0] as f32, d.size[1] as f32];
        if let Some(v) = b.viewport() {
            viewport = std::array::from_fn(|i| v[i] * d.scale[i % 2]);
        }
        Some(Push {
            viewport,
            base: got.base.cast_signed(),
            on: 1,
            scale: rt::ray_scale(),
            // Where the frame's transform goes, for a capture in the world's space, and the draw's model matrix.
            pad: host::transform_slot(),
            bit: got.slot,
            // Its first vertex, which stores the matrices: vertex 0 never runs when the indices skip it.
            width: indices.and_then(|i| i.iter().copied().min()).unwrap_or(0),
            // Its slots: a larger index stores nothing.
            cap: d.vertex_count,
            ..Push::default()
        })
    }

    /// What a draw that reads or files late has in common.
    fn late(&mut self, size: [u32; 2]) -> Push {
        Push {
            base: self.from(true).cast_signed(),
            on: self.settings().step,
            pad: self.half(),
            mode: 3,
            bit: BITS,
            width: size[0],
            height: size[1],
            // The light lists' page, after the draws'.
            list: self.pixels * 3,
            ..Push::default()
        }
    }

    /// A light draw with `PH_RT_LATE`: it files its rays for this frame's trace and reads the last one's.
    fn file(&mut self, p: &Program, size: [u32; 2]) -> Push {
        let bit = if self.late_draws >= BITS || !self.follows() {
            None
        } else if self.settings().late == Late::ByName {
            host::late_bit(p.fragment.load(Relaxed))
        } else {
            Some(self.late_draws)
        };
        let Some(bit) = bit else {
            self.lights[1] += 1;
            return Push::default();
        };
        self.late_draws += 1;
        self.lights[0] += 1;
        Push {
            bit,
            cap: self.requests,
            ..self.late(size)
        }
    }

    /// Has `d` read this set and `push`.
    fn give_draw(&self, d: &mut Draw, push: &Push) {
        d.second = self.set;
        d.push = std::ptr::from_ref(push).cast();
        d.push_bytes = size_of::<Push>() as u32;
    }

    /// A light draw that waits for its rays: the pass that files them, and the trace.
    ///
    /// # Safety
    /// As [`look`]'s.
    unsafe fn request(
        &mut self,
        t: &mut Table,
        p: &Program,
        c: &Call,
        d: &Draw,
        into: &Into,
    ) -> Push {
        let handle = p.request.load(Relaxed);
        let pipeline =
            programs::get(handle).and_then(|p| t.pipeline(&p, handle, c.topology, false));
        let Some((pipeline, _)) = pipeline else {
            self.lights[1] += 1;
            return Push::default();
        };
        self.lights[0] += 1;
        self.tag = self.tag % 255 + 1;
        let files = Push {
            base: self.tag.cast_signed(),
            on: self.settings().step,
            mode: 1,
            width: d.size[0],
            height: d.size[1],
            cap: self.requests,
            ..Push::default()
        };
        let mut request = Draw { pipeline, ..*d };
        self.give_draw(&mut request, &files);
        // SAFETY: the caller's contract; the constants are good for the call.
        unsafe { draw(&mut t.engine, &mut t.state.bindings, &request, into) };
        if self.ordered {
            // Nothing waits on the CPU.
            if batches::recording().is_none()
                || !metal::between(
                    || submit(Some(&mut t.engine), false),
                    |[wait, signal]| host::trace(wait, signal),
                )
            {
                return Push::default();
            }
        } else {
            submit(Some(&mut t.engine), true);
            host::trace(0, 0);
        }
        Push {
            mode: 2,
            // The visibility's words, which bound the shader's reads: `GetDimensions` is wrong through MoltenVK.
            pad: self.pixels * 2,
            ..files
        }
    }

    /// As [`look`].
    ///
    /// # Safety
    /// As [`look`]'s.
    unsafe fn look(
        &mut self,
        t: &mut Table,
        p: &Program,
        c: &Call,
        d: &mut Draw,
        into: &Into,
    ) -> Option<Push> {
        // Water or glass in a scene drawn at two samples a pixel: the exchange goes by the light passes' pixels, half as
        // many a row, so it keeps the game's look.
        if p.exchanges != 0 {
            let to = t.engine.get(t.state.colours[0], Kind::Colour);
            if to.is_some_and(|o| {
                let [w, h] = [0, 1].map(|i| {
                    if o.guest[i] == 0 {
                        o.size[i]
                    } else {
                        o.guest[i]
                    }
                });
                msaa::is_wide(w, h)
            }) {
                return Some(Push::default());
            }
        }
        if !rt::enabled() || !self.does(d.size) {
            return Some(Push::default());
        }
        let late = self.settings().late != Late::No;
        if p.exchanges != 0 {
            // It only reads and writes GI's exchange, or reads a light list's shadows: no bit, and no pass before it.
            return Some(if late && self.follows() {
                self.late(d.size)
            } else {
                Push::default()
            });
        }
        // Pieces of a mesh aren't captured: its block holds every level of detail, and the tracer has a stand-in.
        if p.captures != 0 && d.ranges.is_null() {
            return if matches!(c.topology, TRIANGLES | STRIP) {
                self.capture(t, p, c, d)
            } else {
                Some(Push::default())
            };
        }
        Some(if late {
            self.file(p, d.size)
        } else {
            // SAFETY: the caller's contract.
            unsafe { self.request(t, p, c, d, into) }
        })
    }
}

/// The light-list entries of a half of the visibility for so many pixels, and all its bytes. Late: two halves, each
/// three words a pixel (lit bits, filed bits, depth) and three an entry; else two words a pixel. The little ones, before
/// there are settings, are laid out as late without lists.
const fn visibility(settings: Option<Settings>, pixels: u32) -> (u32, u64) {
    match settings {
        Some(Settings { late: Late::No, .. }) => (0, pixels as u64 * 8),
        Some(s) => {
            let listed = list::list_px(pixels, s.step);
            (listed, (pixels as u64 + listed as u64) * 24)
        }
        None => (0, pixels as u64 * 24),
    }
}

/// The draw's indices as its vertex indices, the inner None for a plain list. None when they can't be had.
///
/// # Safety
/// What `d` points to is readable, and stays for as long as the slice.
unsafe fn indices<'a>(d: &Draw, swapped: &'a mut Vec<u32>) -> Option<Option<&'a [u32]>> {
    let n = d.index_count as usize;
    if n == 0 {
        return Some(None);
    }
    if d.mesh != 0 && d.own_indices == 0 {
        let (at, there) = mesh_indices(d.mesh);
        // SAFETY: the mesh's, which stay until it goes.
        return (!at.is_null() && there as usize >= n)
            .then(|| Some(unsafe { std::slice::from_raw_parts(at, n) }));
    }
    if d.indices.is_null() {
        return None;
    }
    let based = |i: u32| i.wrapping_add_signed(d.base);
    if d.kept.is_some() {
        // SAFETY: the list's, which stays until the next frame's: 16 bits each.
        let own = unsafe { std::slice::from_raw_parts(d.indices.cast::<u16>(), n) };
        swapped.extend(own.iter().map(|&i| based(i.into())));
        return Some(Some(swapped));
    }
    if d.guest_indices != 0 {
        // SAFETY: the caller's contract: 16 bits each, big-endian.
        let bytes = unsafe { std::slice::from_raw_parts(d.indices, n * 2) };
        let all = bytes.as_chunks().0.iter();
        swapped.extend(all.map(|i| based(u16::from_be_bytes(*i).into())));
        return Some(Some(swapped));
    }
    // SAFETY: the caller's contract: 32 bits each.
    let own = unsafe { std::slice::from_raw_parts(d.indices.cast::<u32>(), n) };
    if d.base == 0 {
        return Some(Some(own));
    }
    swapped.extend(own.iter().map(|&i| based(i)));
    Some(Some(swapped))
}

/// The look at a draw with one of the tracer's programs, before it is recorded: a capturing one hands its triangles
/// over, and a light draw files its rays. What `d` pushes ([`give`]); None when it is drawn as if there were no tracer.
///
/// # Safety
/// `d` and `into` are what [`Table::prepare`] made of `c`, with what is still bound.
pub unsafe fn look(
    t: &mut Table,
    p: &Program,
    c: &Call,
    d: &mut Draw,
    into: &Into,
) -> Option<Push> {
    if !there() {
        return None;
    }
    // SAFETY: the caller's contract.
    unsafe { rays().as_mut()?.look(t, p, c, d, into) }
}

/// Has `d` read the tracer's set and `push`, which stays until it is recorded.
pub fn give(d: &mut Draw, push: &Push) {
    if let Some(r) = &*rays() {
        r.give_draw(d, push);
    }
}

/// The end of a frame, before what it shows is taken.
pub fn presented(e: &mut Engine) {
    let mut lock = rays();
    let Some(r) = lock.as_mut().filter(|_| there()) else {
        return;
    };
    if r.late_draws > 0 && r.follows() {
        r.trace(e);
    }
    r.late_draws = 0;
    if r.settings.is_some_and(|s| s.late == Late::ByName) {
        host::late_end();
    }
    r.grow(e);
    if let Some(size) = r.gi_wants.take()
        && there()
        && r.full()
    {
        r.start_gi(e, size);
    }
    // The next frame captures afresh.
    host::end_frame(std::mem::take(&mut r.lights));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(of: &'static [(&str, &str)]) -> Settings {
        Settings::new(|name| {
            let found = of.iter().find(|(n, _)| *n == name);
            found.map(|(_, v)| v.as_bytes())
        })
    }

    #[test]
    fn a_game_gets_the_mode_it_asks_for() {
        assert_eq!(settings(&[]).late, Late::No);
        assert_eq!(settings(&[("PH_RT_LATE", "0")]).late, Late::No);
        assert_eq!(settings(&[("PH_RT_LATE", "1")]).late, Late::ByPlace);
        assert_eq!(settings(&[("PH_RT_LATE", "2")]).late, Late::ByName);
    }

    #[test]
    fn gi_needs_the_late_trace() {
        assert!(!settings(&[("PH_RT_GI", "1")]).gi);
        assert!(settings(&[("PH_RT_GI", "1"), ("PH_RT_LATE", "2")]).gi);
        assert!(!settings(&[("PH_RT_GI", "0"), ("PH_RT_LATE", "2")]).gi);
    }

    #[test]
    fn a_step_out_of_range_is_half_resolution() {
        for (text, step) in [("1", 1), ("8", 8), ("0", 2), ("9", 2), ("x", 2)] {
            let s = Settings::new(|n| (n == "PH_RT_STEP").then_some(text.as_bytes()));
            assert_eq!(s.step, step, "{text}");
        }
    }

    #[test]
    fn the_visibility_has_two_halves_when_late() {
        let late = settings(&[("PH_RT_LATE", "1")]);
        let (listed, bytes) = visibility(Some(late), 1000);
        assert_eq!(listed, list::list_px(1000, 2));
        assert_eq!(bytes, 2 * 4 * list::half_words(1000, 2));
        assert_eq!(visibility(Some(settings(&[])), 1000), (0, 8000));
        assert_eq!(visibility(None, 64), (0, 64 * 24));
    }

    #[test]
    fn indices_are_the_vertices_the_draw_runs() {
        let guest = [0u8, 3, 1, 0];
        let mut d = Draw {
            indices: guest.as_ptr(),
            index_count: 2,
            guest_indices: 1,
            base: -1,
            ..Draw::default()
        };
        // SAFETY: the arrays outlive the slices.
        unsafe {
            assert_eq!(indices(&d, &mut Vec::new()), Some(Some(&[2, 255][..])));
            let own = [7u32, 9];
            d.indices = own.as_ptr().cast();
            d.guest_indices = 0;
            assert_eq!(indices(&d, &mut Vec::new()), Some(Some(&[6, 8][..])));
            d.base = 0;
            assert_eq!(indices(&d, &mut Vec::new()), Some(Some(&own[..])));
            d.indices = std::ptr::null();
            assert_eq!(indices(&d, &mut Vec::new()), None);
            d.index_count = 0;
            assert_eq!(indices(&d, &mut Vec::new()), Some(None));
        }
    }
}
