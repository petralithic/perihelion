//! AMD FSR for a game that speaks `upscale-link`. A library with the interface of AMD's FidelityFX SDK does the work:
//! AMD's own `amd_fidelityfx_vk.dll` (FSR 3.1, for the cards of all makers) from beside this one, or what `PH_FSR` names.
//!
//! `PH_FSR_DRY=1`: all but AMD's part, which leaves a plainly enlarged picture. It works on every system.

mod ffx;

use ash::vk::{self, StructureType as Kind};
use ffx::{Backend, Context, Create, Dispatch, Ffx, Header, Pair, Resource, Size, flags, state};
use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicPtr, Ordering::Relaxed};
use upscale_common::{Maker, Pictures, calls, chain, copy, raw, table};
use upscale_link::{Camera, Host, Upscaler, VERSION};

struct Amd {
    x: &'static Ffx,
    device: Backend,
    context: Context,
}

fn failed(what: &str, said: u32) {
    eprintln!("[fsr] {what} failed ({said})");
}

/// AMD's shaders are for this Vulkan.
const API: u32 = vk::API_VERSION_1_2;

/// What its library uses wherever the card has it, whether or not the device was made with it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Wants {
    /// Numbers of 16 bits.
    halves: bool,
    /// Groups of 64 on cards whose own are of 32.
    sizes: bool,
}

/// # Safety
/// The host is live.
unsafe fn wants(i: &ash::Instance, gpu: vk::PhysicalDevice) -> Wants {
    let mut halves = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut sizes = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    // SAFETY: the caller's contract. Structures a card doesn't know it leaves alone.
    unsafe {
        let mut all = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut halves)
            .push_next(&mut sizes);
        i.get_physical_device_features2(gpu, &mut all);
        let named = i.enumerate_device_extension_properties(gpu);
        let has = named.is_ok_and(|all| {
            all.iter()
                .any(|e| e.extension_name_as_c_str() == Ok(SIZES[0]))
        });
        Wants {
            halves: halves.shader_float16 != 0,
            sizes: has && sizes.subgroup_size_control != 0,
        }
    }
}

const SIZES: [&CStr; 1] = [vk::EXT_SUBGROUP_SIZE_CONTROL_NAME];

/// The host's `vkGetDeviceProcAddr`, for [`lookup`].
static CALLS: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

/// What AMD's part finds its functions with. It asks for `vkGetBufferMemoryRequirements2KHR` and calls it wherever the
/// card has `VK_KHR_dedicated_allocation`, but the device has that name only when it was made with the extension. In
/// [`API`] the function is Vulkan's own, by its name without `KHR`.
unsafe extern "system" fn lookup(
    device: vk::Device,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    let calls = CALLS.load(Relaxed);
    if calls.is_null() || name.is_null() {
        return None;
    }
    // SAFETY: what `Host` says it is, set before AMD's part is started, and Vulkan's own contract.
    unsafe {
        let calls = std::mem::transmute::<*mut c_void, vk::PFN_vkGetDeviceProcAddr>(calls);
        calls(device, name).or_else(|| {
            let known = c"vkGetBufferMemoryRequirements2KHR";
            (CStr::from_ptr(name) == known)
                .then(|| calls(device, c"vkGetBufferMemoryRequirements2".as_ptr()))
                .flatten()
        })
    }
}

impl Amd {
    fn drop_context(&mut self) {
        if !self.context.is_null() {
            // SAFETY: AMD's interface; made by it, and the device is idle.
            let said = unsafe { (self.x.destroy)(&raw mut self.context, std::ptr::null()) };
            if said != 0 {
                failed("ending it", said);
            }
            self.context = std::ptr::null_mut();
        }
    }
}

/// What is known of the camera, else what most games have. AMD's part tells by it which of the last frame's pixels
/// something came out from behind of.
fn camera(c: Camera) -> Camera {
    let or = |v: f32, other| if v > 0.0 { v } else { other };
    Camera {
        near: or(c.near, 0.1),
        angle: or(c.angle, 1.0).min(3.0),
    }
}

impl Maker for Amd {
    const NAME: &'static CStr = c"AMD FSR";
    const TAG: &'static str = "fsr";
    const DRY: &'static str = "PH_FSR_DRY";

    /// As far as its settings go, three times as large.
    fn fits(from: [u32; 2], to: [u32; 2]) -> bool {
        (0..2).all(|i| from[i] <= to[i] && to[i] <= from[i] * 3)
    }

    unsafe fn instance(_: *mut *const c_char, _: u32, api: *mut u32) -> u32 {
        // SAFETY: the caller's.
        unsafe { *api = API };
        0
    }

    unsafe fn extensions(h: &Host, out: *mut *const c_char, room: u32) -> u32 {
        // SAFETY: the caller's contract; the names stay.
        unsafe {
            if !wants(&calls(h), raw(h.gpu)).sizes {
                return 0;
            }
            let names = SIZES.map(CStr::as_ptr);
            copy(names.as_ptr(), 1, out, room)
        }
    }

    unsafe fn features(h: &Host, chain: *mut c_void) -> *mut c_void {
        if ffx::ffx().is_none() {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller's contract, and structures of the kinds they are found by.
        unsafe {
            let (i, gpu) = (calls(h), raw(h.gpu));
            let has = i.get_physical_device_features(gpu);
            let version = i.get_physical_device_properties(gpu).api_version;
            let Some(plain) =
                chain::find::<vk::PhysicalDeviceFeatures2>(chain, Kind::PHYSICAL_DEVICE_FEATURES_2)
            else {
                return std::ptr::null_mut();
            };
            let f = &mut plain.features;
            // Images named without their format, which all its shaders write.
            if version < API || has.shader_storage_image_write_without_format == 0 {
                eprintln!("[fsr] the graphics card hasn't what it needs");
                return std::ptr::null_mut();
            }
            f.shader_storage_image_write_without_format = 1;
            f.shader_storage_image_read_without_format |=
                has.shader_storage_image_read_without_format;
            f.shader_int16 |= has.shader_int16;
            let wants = wants(&i, gpu);
            if wants.halves {
                type V12 = vk::PhysicalDeviceVulkan12Features<'static>;
                type Own = vk::PhysicalDeviceShaderFloat16Int8Features<'static>;
                if let Some(s) =
                    chain::find::<V12>(chain, Kind::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
                {
                    s.shader_float16 = 1;
                } else if let Some(s) =
                    chain::find::<Own>(chain, Kind::PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES)
                {
                    s.shader_float16 = 1;
                } else {
                    let own = Own::default().shader_float16(true);
                    chain::add(chain, Box::leak(Box::new(own)));
                }
            }
            if wants.sizes {
                type V13 = vk::PhysicalDeviceVulkan13Features<'static>;
                type Own = vk::PhysicalDeviceSubgroupSizeControlFeatures<'static>;
                if let Some(s) =
                    chain::find::<V13>(chain, Kind::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES)
                {
                    s.subgroup_size_control = 1;
                } else if let Some(s) =
                    chain::find::<Own>(chain, Kind::PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES)
                {
                    s.subgroup_size_control = 1;
                } else {
                    let own = Own::default().subgroup_size_control(true);
                    chain::add(chain, Box::leak(Box::new(own)));
                }
            }
        }
        chain
    }

    unsafe fn open(h: &Host) -> Option<Self> {
        CALLS.store(h.device_calls.cast_mut(), Relaxed);
        Some(Self {
            x: ffx::ffx()?,
            device: Backend {
                header: Header::of(ffx::BACKEND),
                device: h.device,
                gpu: h.gpu,
                calls: lookup as *const c_void,
            },
            context: std::ptr::null_mut(),
        })
    }

    unsafe fn ready(&mut self, from: [u32; 2], to: [u32; 2]) -> bool {
        self.drop_context();
        let size = |[x, y]: [u32; 2]| Size { x, y };
        let create = Create {
            header: Header {
                kind: ffx::CREATE,
                next: (&raw const self.device).cast(),
            },
            flags: flags::ENDLESS,
            most: size(from),
            picture: size(to),
            said: Some(ffx::said),
        };
        // SAFETY: AMD's interface, and the caller's contract.
        let said = unsafe {
            (self.x.create)(
                &raw mut self.context,
                (&raw const create).cast(),
                std::ptr::null(),
            )
        };
        if said != 0 {
            failed("making it ready", said);
            self.context = std::ptr::null_mut();
        }
        said == 0
    }

    unsafe fn run(&mut self, cmd: *const c_void, it: &Pictures) -> bool {
        let f = it.frame;
        let c = camera(f.camera);
        let scene = Size {
            x: it.scene.width,
            y: it.scene.height,
        };
        let all = Dispatch {
            header: Header::of(ffx::DISPATCH),
            cmd,
            colour: Resource::of(&it.scene, state::READ),
            depth: Resource::of(&f.depth, state::READ),
            motion: Resource::of(&f.motion, state::READ),
            exposure: Resource::NONE,
            reactive: Resource::NONE,
            blended: Resource::NONE,
            output: Resource::of(&it.picture, state::WRITE),
            jitter: Pair {
                x: f.jitter[0],
                y: f.jitter[1],
            },
            // Its motion goes back to the last frame, the game's comes from there.
            motion_scale: Pair { x: -1.0, y: -1.0 },
            scene,
            picture: Size {
                x: it.picture.width,
                y: it.picture.height,
            },
            sharpen: false,
            sharpness: 0.0,
            // Milliseconds, a frame at 60 a second for the first.
            time: if f.seconds > 0.0 {
                f.seconds * 1e3
            } else {
                16.7
            },
            exposed: 1.0,
            reset: it.reset,
            near: c.near,
            // Depth 1 is taken to be endlessly far, as `ENDLESS` says.
            far: f32::MAX,
            angle: c.angle,
            metres: 1.0,
            flags: 0,
        };
        // SAFETY: AMD's interface, and the caller's contract.
        let said = unsafe { (self.x.dispatch)(&raw mut self.context, (&raw const all).cast()) };
        if said != 0 {
            failed("a frame", said);
        }
        said == 0
    }

    unsafe fn close(mut self) {
        self.drop_context();
    }
}

static FSR: Upscaler = table::<Amd>();

/// `upscale-link`'s entry.
#[unsafe(no_mangle)]
pub extern "C" fn ph_upscaler(version: u32) -> *const Upscaler {
    if version == VERSION {
        &raw const FSR
    } else {
        std::ptr::null()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unknown_camera_is_one_amds_part_takes() {
        let c = camera(Camera::default());
        assert!(c.near >= 0.075);
        assert!(c.angle > 0.0 && c.angle < std::f32::consts::PI);
        let game = Camera {
            near: 1.0,
            angle: 0.9,
        };
        assert_eq!(camera(game), game);
    }

    /// A device made without the extension, as the game's is.
    #[test]
    fn amds_part_gets_the_function_it_calls_without_asking() {
        unsafe extern "system" fn there() {}
        unsafe extern "system" fn core(
            _: vk::Device,
            name: *const c_char,
        ) -> vk::PFN_vkVoidFunction {
            // SAFETY: the test's names.
            let name = unsafe { CStr::from_ptr(name) };
            [c"vkGetBufferMemoryRequirements2", c"vkCreateBuffer"]
                .contains(&name)
                .then_some(there as _)
        }
        // SAFETY: names, and a function of the right type.
        let has = |name: &CStr| unsafe { lookup(vk::Device::null(), name.as_ptr()) }.is_some();
        assert!(!has(c"vkCreateBuffer"));
        CALLS.store(core as *mut c_void, Relaxed);
        assert!(has(c"vkCreateBuffer") && has(c"vkGetBufferMemoryRequirements2KHR"));
        assert!(!has(c"vkCmdWriteBufferMarkerAMD"));
        CALLS.store(std::ptr::null_mut(), Relaxed);
    }

    #[test]
    fn it_enlarges_up_to_three_times() {
        assert!(Amd::fits([960, 704], [1280, 720]) && Amd::fits([1280, 720], [3840, 2160]));
        assert!(!Amd::fits([1280, 720], [3841, 2160]) && !Amd::fits([1280, 720], [1280, 704]));
    }
}
