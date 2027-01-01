//! The start and the end: the loader, the window, the GPU and its device, and the renderer's parts on it, one after
//! another; then the draw engine on top of them. What can't be had is said, and what was made so far goes again.

mod choose;
mod create;
pub mod events;
pub mod fault;
mod loader;
pub mod window;

use super::engine::bound::With;
use super::engine::display::{self, Sizes};
use super::{batches, geometry, layout, memory, programs, screen};
use crate::rsx::be_proxy::rsx_be_proxy_wrap;
use crate::rsx::draw::engine::ffi as draw;
use crate::rsx::draw::engine::scale::{g_rsx_shadow_scale, g_rsx_vram_budget_mb};
use crate::rsx::draw::programs::pipelines::rsx_draw_engine_fx_lights_ok;
use crate::rsx::draw::programs::text::CLIP_BY_PIXEL;
use crate::rsx::soft_texture::rsx_soft_textures;
use crate::{clock, env, host_ui};
use ash::{khr, vk};
use events::keep_responsive;
use loader::Loader;
use screen::Surface;
use std::ffi::{CStr, c_char, c_int};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, MutexGuard, PoisonError};

const ANDROID: bool = cfg!(target_os = "android");

/// What was made, in this order.
#[derive(Default)]
struct State {
    loader: Option<Loader>,
    instance: Option<ash::Instance>,
    /// The window's, until the screen has it.
    surface: Option<(khr::surface::Instance, vk::SurfaceKHR)>,
    /// With what an engine draws with on it.
    device: Option<(ash::Device, With)>,
    sizes: Sizes,
    /// The draw engine runs.
    drawing: bool,
}

/// Not held while a part is called that may ask for the engine to be opened or closed.
static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `APH_SHADOW_RES`: shadow maps have this many times the scene's pixels each way, 1 to 4. By default 2 on a
/// dedicated card, where it is next to free (0.03 ms a frame on an RTX 3070 Ti at 2x), and 1 on an integrated GPU,
/// which shares its memory's bandwidth with the CPU (60 to 53 fps in Zolar Forest on an AMD one at 1x), and on a card
/// with little memory: under 5 GB of budget, 0 for unknown. With why.
fn shadows(
    asked: Option<&[u8]>,
    kind: vk::PhysicalDeviceType,
    budget_mb: u32,
) -> (f32, &'static str) {
    if let Some(text) = asked.filter(|t| !t.is_empty()) {
        let v = std::str::from_utf8(text).ok();
        let v = v.and_then(|t| t.trim().parse::<f32>().ok());
        let v = v.filter(|v| *v >= 1.0).map_or(1.0, |v| v.min(4.0));
        return (v, "APH_SHADOW_RES");
    }
    if kind == vk::PhysicalDeviceType::INTEGRATED_GPU {
        return (1.0, "integrated GPU; APH_SHADOW_RES=2 for sharper shadows");
    }
    if budget_mb != 0 && budget_mb < 5000 {
        return (
            1.0,
            "under 5 GB of video memory; APH_SHADOW_RES=2 for sharper shadows",
        );
    }
    (2.0, "")
}

/// The shadow maps' scale, for a scene drawn at `scene` times the game's size.
fn set_shadows(scene: f32, gpu: &vk::PhysicalDeviceProperties) {
    let asked = env::value(b"APH_SHADOW_RES");
    let (by, why) = shadows(asked, gpu.device_type, g_rsx_vram_budget_mb.load(Relaxed));
    let own = by > 1.0;
    let scale = if own { scene * by } else { 0.0 };
    g_rsx_shadow_scale.store(scale.to_bits(), Relaxed);
    if own {
        eprintln!(
            "[RSX vulkan] shadow maps at x{by:.2} the scene's resolution (x{scale:.2}; 128x128 -> {}, 2048 a side at \
             most)",
            (128.0 * scale + 0.5) as u32
        );
    } else {
        eprintln!("[RSX vulkan] shadow maps at the scene's resolution ({why})");
    }
}

impl State {
    /// A surface of the window. Without one the run goes on without the window.
    fn make_surface(&mut self, entry: &ash::Entry, instance: &ash::Instance) {
        if !window::is_open() {
            return;
        }
        let call = c"vkGetPhysicalDeviceSurfaceSupportKHR".as_ptr();
        // SAFETY: the live instance, and a C string.
        if unsafe { entry.get_instance_proc_addr(instance.handle(), call) }.is_none() {
            window::give_up("the driver has no surface functions");
            return;
        }
        let surface = window::surface(instance.handle());
        if surface == vk::SurfaceKHR::null() {
            window::give_up("it has no surface");
            return;
        }
        self.surface = Some((khr::surface::Instance::new(entry, instance), surface));
    }

    fn drop_surface(&mut self) {
        if let Some((calls, surface)) = self.surface.take() {
            // SAFETY: the instance is live, and nothing was made on the surface.
            unsafe { calls.destroy_surface(surface, None) };
        }
    }

    /// The GPU to use: one that can show on the window, or without the window any.
    fn choose(&mut self, instance: &ash::Instance) -> Option<choose::Gpu> {
        let shows = self.surface.as_ref().map(|(calls, s)| (calls, *s));
        let found = choose::pick(instance, shows);
        if found.is_some() || shows.is_none() {
            return found;
        }
        self.drop_surface();
        window::give_up("no device can present to the window");
        choose::pick(instance, None)
    }

    /// Everything up to an empty screen. None when it can't be, which was said.
    fn open(&mut self, guest: [u32; 2], title: &CStr) -> Option<()> {
        // SDL has to be told on Apple's systems which loader there is, before the window.
        if cfg!(target_vendor = "apple") {
            self.loader = Some(loader::load()?);
        }
        let library = self.loader.as_ref().map(|l| l.name.as_c_str());
        let extensions = window::open(title, guest, library);
        keep_responsive();
        self.sizes = display::plan(guest, window::size());
        memory::budget::follow();
        if self.loader.is_none() {
            self.loader = Some(loader::load()?);
        }
        let entry = self.loader.as_ref()?.entry.clone();

        let made = create::instance(&entry, &extensions)?;
        let instance = &made.calls;
        self.instance = Some(instance.clone());
        self.make_surface(&entry, instance);
        keep_responsive();
        let gpu = self.choose(instance)?;
        self.sizes = display::fit(&gpu.properties.limits);

        let device = create::device(&made, &gpu, self.surface.is_some())?;
        let (has, limits) = (&device.features, &gpu.properties.limits);
        let anisotropic = has.sampler_anisotropy != 0;
        let with = With {
            shading_rate: device.shading_rate,
            tallest: limits.max_image_dimension2_d,
            bc: has.texture_compression_bc,
            astc: has.texture_compression_astc_ldr,
            stores: has.fragment_stores_and_atomics,
            anisotropy: if anisotropic {
                limits.max_sampler_anisotropy
            } else {
                0.0
            },
        };
        // Vulkan makes BC optional, and Mali and PowerVR lack it.
        rsx_soft_textures(c_int::from(with.bc == 0));
        // Many Mali lack this one too.
        CLIP_BY_PIXEL.store(has.shader_clip_distance == 0, Relaxed);
        rsx_draw_engine_fx_lights_ok.store(c_int::from(with.stores != 0), Relaxed);
        fault::set(device.fault);
        super::attach(instance.clone(), gpu.physical, device.calls.clone());
        // SAFETY: the device was made with a queue of the family.
        let queue = unsafe { device.calls.get_device_queue(gpu.family, 0) };
        self.device = Some((device.calls, with));

        batches::start(queue, gpu.family).ok()?;
        let on = layout::On {
            queue,
            rays: device.rays,
            depth_clamp: has.depth_clamp != 0,
            asks_cache: device.asks_cache,
            half_rate: with.shading_rate.is_some(),
        };
        // SAFETY: that is what the attached device was made with.
        if !unsafe { layout::open(&on) } || !display::open() {
            return None;
        }
        // They may have shrunk to the memory there is.
        self.sizes = display::sizes();
        set_shadows(self.sizes.scale, &gpu.properties);
        let none = vk::Semaphore::null();
        // SAFETY: there is no engine, and no semaphores.
        if !unsafe { display::submit(true, none, none) } {
            return None;
        }
        keep_responsive();

        let surface = self.surface.take().map(|(calls, surface)| Surface {
            calls,
            instance: instance.clone(),
            physical: gpu.physical,
            family: gpu.family,
            surface,
        });
        // SAFETY: they are the attached device's, whose instance has the extensions when there is a surface.
        unsafe { screen::open(surface, queue) };
        Some(())
    }

    /// The device and all before it. The engine, the screen and the window have gone.
    fn close(self) {
        if let Some((device, _)) = self.device {
            batches::stop();
            // SAFETY: the device is live; a lost one is idle too.
            let _ = unsafe { device.device_wait_idle() };
            layout::close();
            display::close();
            geometry::ffi::close_all();
            super::outside::detach();
            super::detach();
            fault::set(None);
            // SAFETY: nothing made on it is left.
            unsafe { device.destroy_device(None) };
        }
        if let Some(instance) = self.instance {
            // SAFETY: its device is gone.
            unsafe { instance.destroy_instance(None) };
        }
        // The loader goes last.
        drop(self.loader);
    }
}

/// The draw engine's images and tables, on the device. It is there already when the proxy asked before.
pub fn open_engine() -> bool {
    if super::engine::table::is_open() {
        return true;
    }
    let with = state().as_ref().and_then(|s| Some(s.device.as_ref()?.1));
    // SAFETY: what it has is the device's, which goes after the engine.
    with.is_some_and(|with| unsafe { super::engine::table::open(with) })
}

/// With everything it made, and the programs.
pub fn close_engine() {
    programs::ffi::close();
    // SAFETY: the draw engine has stopped, or never started.
    unsafe { super::engine::table::close() };
}

/// `int rsx_vulkan_backend_init(u32 width, u32 height, const char* title)`: Vulkan, the window when one is wanted, and
/// the draw engine on them, for a game that renders for that size, 1280x720 when 0. 0 when they are there; -1,
/// having said why, when they can't be. On the thread that then has the window's events.
///
/// # Safety
/// `title` is null or a C string. On the walker's thread, or before there is one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vulkan_backend_init(
    width: u32,
    height: u32,
    title: *const c_char,
) -> c_int {
    if screen::is_stuck() {
        return -1;
    }
    let title = if title.is_null() {
        c""
    } else {
        // SAFETY: the caller's contract.
        unsafe { CStr::from_ptr(title) }
    };
    #[cfg(target_vendor = "apple")]
    events::owner::is_here();
    let or = |v: u32, other| if v == 0 { other } else { v };
    let guest = [or(width, 1280), or(height, 720)];

    let mut s = State::default();
    let opened = s.open(guest, title).is_some();
    let sizes = s.sizes;
    *state() = Some(s);
    // SAFETY: the caller's contract.
    let failed = if opened {
        unsafe { draw_on(guest) }.err()
    } else {
        Some("")
    };
    if let Some(why) = failed {
        if !why.is_empty() {
            eprintln!("[RSX vulkan] {why}");
        }
        // SAFETY: the caller's contract.
        unsafe { rsx_vulkan_backend_shutdown() };
        return -1;
    }
    if let Some((_, with)) = state().as_mut().and_then(|s| {
        s.drawing = true;
        s.device.as_ref()
    }) && window::is_open()
    {
        host_ui::attach(window::handle(), with.anisotropy, sizes.scale);
    }
    let [w, h] = sizes.size;
    eprintln!(
        "[RSX vulkan] offscreen target {w}x{h} ready ({})",
        title.to_string_lossy()
    );
    0
}

/// The draw engine, on what was opened.
///
/// # Safety
/// As [`rsx_vulkan_backend_init`]'s.
unsafe fn draw_on(guest: [u32; 2]) -> Result<(), &'static str> {
    // A phone's game is nothing without its window, and on Linux one that was asked for has to be there.
    if window::is_wanted() && !screen::has_chain() {
        if ANDROID {
            return Err("Android gameplay requires a working Vulkan window and swapchain");
        }
        if cfg!(target_os = "linux") {
            return Err("a Vulkan window was requested, but no swapchain is available");
        }
    }
    draw::rsx_draw_engine_set_report(Some(super::engine::report::rsx_vulkan_engine_stats_report));
    // Before the proxy, which makes a texture to see what the GPU takes.
    if !open_engine() {
        return Err("the draw engine's images could not be set up");
    }
    // SAFETY: the table stays for the process, and the rest is the caller's contract.
    let started = unsafe {
        draw::rsx_draw_engine_set_backend(rsx_be_proxy_wrap(super::engine::backend::table()));
        draw::rsx_draw_engine_set_default(1);
        draw::rsx_draw_engine_enabled() != 0 && draw::rsx_draw_engine_init(guest[0], guest[1]) == 0
    };
    started.then_some(()).ok_or("the draw engine did not start")
}

/// `PS3RECOMP_VK_HOLD`: seconds the last frame stays in the window at the end, for a look at a short run's.
fn hold_last_frame() {
    let text = env::value(b"PS3RECOMP_VK_HOLD").and_then(|v| std::str::from_utf8(v).ok());
    let seconds = text.and_then(|t| t.trim().parse::<f64>().ok());
    let Some(seconds) = seconds.filter(|s| *s > 0.0 && screen::has_chain() && screen::has_shown())
    else {
        return;
    };
    eprintln!(
        "[RSX vulkan] holding the last frame on screen for {seconds:.1} s (Esc or closing the window ends it early)"
    );
    let end = clock::us().saturating_add((seconds * 1e6) as u64);
    while window::is_open() && clock::us() < end {
        if events::rsx_vulkan_backend_pump_messages() != 0 {
            break;
        }
        // The display paces it.
        screen::again();
    }
}

/// `void rsx_vulkan_backend_shutdown(void)`: everything goes, also what a failed start left. Nothing does when the
/// driver is stuck: the process has to end.
///
/// # Safety
/// On the walker's thread, or after it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vulkan_backend_shutdown() {
    if screen::is_stuck() {
        return;
    }
    let drawing = state()
        .as_mut()
        .is_some_and(|s| std::mem::take(&mut s.drawing));
    // SAFETY: the caller's contract.
    unsafe {
        if drawing {
            draw::rsx_draw_engine_shutdown();
        }
        // It may be open without the draw engine having started.
        close_engine();
        draw::rsx_draw_engine_set_backend(std::ptr::null());
    }
    hold_last_frame();
    screen::close();
    if screen::is_stuck() {
        return;
    }
    let taken = state().take();
    let Some(mut s) = taken else { return };
    // When the screen was never opened.
    s.drop_surface();
    window::close();
    s.close();
}

/// `void rsx_vulkan_backend_present(void)`: the frame is drawn: it is shown, and read back for whoever wants it.
///
/// # Safety
/// On the walker's thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vulkan_backend_present() {
    // SAFETY: the caller's contract.
    unsafe { draw::rsx_draw_engine_present() };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadows_go_by_the_gpu_unless_asked() {
        use vk::PhysicalDeviceType as T;
        let of = |asked: Option<&str>, kind, mb| shadows(asked.map(str::as_bytes), kind, mb).0;
        let is = |a: f32, b: f32| assert_eq!(a.to_bits(), b.to_bits());
        is(of(None, T::DISCRETE_GPU, 8000), 2.0);
        is(of(None, T::DISCRETE_GPU, 0), 2.0);
        is(of(None, T::DISCRETE_GPU, 4000), 1.0);
        is(of(None, T::INTEGRATED_GPU, 8000), 1.0);
        is(of(Some(""), T::INTEGRATED_GPU, 8000), 1.0);
        is(of(Some("3"), T::INTEGRATED_GPU, 0), 3.0);
        is(of(Some("9"), T::DISCRETE_GPU, 0), 4.0);
        for bad in ["0", "nan", "many"] {
            is(of(Some(bad), T::DISCRETE_GPU, 8000), 1.0);
        }
    }
}
