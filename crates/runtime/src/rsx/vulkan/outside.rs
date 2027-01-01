//! The upscaler's library the player installed (`upscale-link`), loaded once, and the device it works on.

use crate::rsx::outside;
use ash::vk::{self, Handle};
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::{Mutex, OnceLock, PoisonError};
use upscale_link::{Entry, Frame, Host, NAME, Upscaler, VERSION};

static HOST: Mutex<Option<Host>> = Mutex::new(None);
/// The GPU a device is being made on, while the library is to have its features there.
static ASKS: Mutex<Option<Host>> = Mutex::new(None);

/// The library's functions, or those built in. It stays loaded: the driver may still know functions of it.
pub fn library() -> Option<&'static Upscaler> {
    static IT: OnceLock<Option<&Upscaler>> = OnceLock::new();
    if let Some(it) = outside::built_in() {
        return Some(it);
    }
    *IT.get_or_init(|| {
        let path = outside::library()?;
        let said = |what: &str| eprintln!("[RSX vulkan] upscaler {}: {what}", path.display());
        // SAFETY: a library the player chose to run inside the game.
        let lib = unsafe { libloading::Library::new(&path) }
            .map_err(|e| said(&e.to_string()))
            .ok()?;
        let lib = Box::leak(Box::new(lib));
        // SAFETY: `upscale-link`'s libraries export it with this type.
        let entry = unsafe { lib.get::<Entry>(NAME.to_bytes()) }
            .map_err(|e| said(&e.to_string()))
            .ok()?;
        // SAFETY: as above; what it gives stays.
        let it = unsafe { entry(VERSION).as_ref() };
        match it {
            // SAFETY: a name that stays.
            Some(it) => said(&unsafe { CStr::from_ptr(it.name) }.to_string_lossy()),
            None => said("made for another version of the game"),
        }
        it
    })
}

/// The names `write` gives, of at most 32.
fn names(write: impl FnOnce(*mut *const c_char, u32) -> u32) -> Vec<CString> {
    let mut names = [std::ptr::null::<c_char>(); 32];
    let n = write(names.as_mut_ptr(), 32) as usize;
    let given = names.iter().take(n).filter(|n| !n.is_null());
    // SAFETY: `upscale-link`: names, which stay.
    given
        .map(|n| unsafe { CStr::from_ptr(*n) }.to_owned())
        .collect()
}

/// The instance extensions the library wants, and the Vulkan version, 0 for any.
pub fn instance() -> (Vec<CString>, u32) {
    let Some(it) = library() else {
        return (Vec::new(), 0);
    };
    let mut api = 0;
    // SAFETY: `upscale-link`'s contract: no more are written than there is room for.
    let names = names(|out, room| unsafe { (it.instance)(out, room, &raw mut api) });
    (names, api)
}

/// The device extensions the library wants on `host`'s GPU.
pub fn extensions(host: &Host) -> Vec<CString> {
    let Some(it) = library() else {
        return Vec::new();
    };
    // SAFETY: `upscale-link`'s contract: no more are written than there is room for.
    names(|out, room| unsafe { (it.extensions)(host, out, room) })
}

/// From here on [`create_device`] gives the library its features on `host`'s GPU, or no longer.
pub fn ask(host: Option<Host>) {
    *ASKS.lock().unwrap_or_else(PoisonError::into_inner) = host;
}

/// Whether the device made last has them.
pub fn asked() -> bool {
    ASKS.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .is_some()
}

/// `vkCreateDevice`, with the library's features beside the game's. When the GPU hasn't them or the driver refuses
/// them, the device is made as `info` says and the library isn't used.
///
/// # Safety
/// As `vkCreateDevice`'s.
pub unsafe fn create_device(
    calls: &ash::Instance,
    gpu: vk::PhysicalDevice,
    info: &vk::DeviceCreateInfo<'_>,
) -> Result<ash::Device, vk::Result> {
    let host = *ASKS.lock().unwrap_or_else(PoisonError::into_inner);
    if let (Some(host), Some(it)) = (host, library()) {
        // SAFETY: the caller's contract.
        let made = unsafe {
            with_features(
                info,
                |chain| (it.features)(&raw const host, chain),
                |info| calls.create_device(gpu, info, None),
            )
        };
        match made {
            Some(Ok(device)) => return Ok(device),
            Some(Err(e)) => {
                eprintln!("[RSX vulkan] upscaler: its device features were refused ({e})")
            }
            None => eprintln!("[RSX vulkan] upscaler: this GPU hasn't the features it needs"),
        }
        ask(None);
    }
    // SAFETY: the caller's contract.
    unsafe { calls.create_device(gpu, info, None) }
}

/// `make` with `info` and what `add` puts into its chain. None when `add` gives no chain.
///
/// # Safety
/// `info` is valid, and its chain may be written to.
unsafe fn with_features<T>(
    info: &vk::DeviceCreateInfo<'_>,
    add: impl FnOnce(*mut c_void) -> *mut c_void,
    make: impl FnOnce(&vk::DeviceCreateInfo<'_>) -> T,
) -> Option<T> {
    // SAFETY: the caller's contract: null or the features.
    let own = unsafe { info.p_enabled_features.as_ref() };
    let mut all = vk::PhysicalDeviceFeatures2::default().features(own.copied().unwrap_or_default());
    all.p_next = info.p_next.cast_mut();
    let chain = add((&raw mut all).cast());
    (!chain.is_null()).then(|| {
        // Features stand either there or in the chain.
        let info = vk::DeviceCreateInfo {
            p_next: chain,
            p_enabled_features: std::ptr::null(),
            ..*info
        };
        make(&info)
    })
}

/// The device that was made, with all the library wants.
pub fn attach(host: Host) {
    *HOST.lock().unwrap_or_else(PoisonError::into_inner) = Some(host);
}

/// The device goes. What works on it has gone.
pub fn detach() {
    *HOST.lock().unwrap_or_else(PoisonError::into_inner) = None;
}

/// The library at work on the device.
pub struct Work {
    it: &'static Upscaler,
    state: *mut c_void,
}

// SAFETY: `upscale-link`: called from any thread, one at a time.
unsafe impl Send for Work {}

impl Work {
    pub fn open() -> Option<Self> {
        let host = (*HOST.lock().unwrap_or_else(PoisonError::into_inner))?;
        let it = library()?;
        // SAFETY: the live device, with the extensions the library named.
        let state = unsafe { (it.open)(&raw const host) };
        let there = !state.is_null();
        let says = if there { "ready" } else { "can't work here" };
        eprintln!("[RSX vulkan] upscaler: {says}");
        there.then_some(Self { it, state })
    }

    /// Records a frame. Whether it did.
    ///
    /// # Safety
    /// `cmd` is being recorded, outside a pass, and the frame's images are live.
    pub unsafe fn run(&self, cmd: vk::CommandBuffer, frame: &Frame) -> bool {
        let cmd = std::ptr::with_exposed_provenance(usize::try_from(cmd.as_raw()).unwrap_or(0));
        // SAFETY: the caller's contract.
        unsafe { (self.it.run)(self.state, cmd, frame) == 0 }
    }

    /// # Safety
    /// The device is live, and idle.
    pub unsafe fn close(self) {
        // SAFETY: the caller's contract.
        unsafe { (self.it.close)(self.state) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_library_gets_the_games_features_and_can_add_to_them() {
        let mut own =
            vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
        let on = vk::PhysicalDeviceFeatures::default().sampler_anisotropy(true);
        let info = vk::DeviceCreateInfo::default()
            .enabled_features(&on)
            .push_next(&mut own);
        let mut its = vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true);
        let add = |chain: *mut c_void| {
            // SAFETY: it starts with these.
            let all = unsafe { &mut *chain.cast::<vk::PhysicalDeviceFeatures2>() };
            assert_eq!(all.features.sampler_anisotropy, 1);
            all.features.shader_int16 = 1;
            its.p_next = all.p_next;
            all.p_next = (&raw mut its).cast();
            chain
        };
        let see = |info: &vk::DeviceCreateInfo| {
            assert!(
                info.p_enabled_features.is_null(),
                "features stand in one place"
            );
            // SAFETY: the chain made above.
            unsafe {
                let all = &*info.p_next.cast::<vk::PhysicalDeviceFeatures2>();
                assert_eq!(
                    (all.features.sampler_anisotropy, all.features.shader_int16),
                    (1, 1)
                );
                let half = &*all
                    .p_next
                    .cast::<vk::PhysicalDeviceShaderFloat16Int8Features>();
                assert_eq!(half.shader_float16, 1);
                let own = &*half
                    .p_next
                    .cast::<vk::PhysicalDeviceTimelineSemaphoreFeatures>();
                assert_eq!(own.timeline_semaphore, 1);
            }
        };
        // SAFETY: a valid create info.
        assert!(unsafe { with_features(&info, add, see) }.is_some());
        // SAFETY: as above.
        let none = unsafe { with_features(&info, |_| std::ptr::null_mut(), |_| ()) };
        assert!(none.is_none(), "the GPU hasn't what it needs");
    }
}
