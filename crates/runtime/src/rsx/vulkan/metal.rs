//! The Metal under `MoltenVK`'s Vulkan (`VK_EXT_metal_objects`), for work that only Metal can do: the ray tracer's
//! and MetalFX's. Each piece is a Metal command buffer between two of the renderer's submits, ordered on the GPU by one
//! timeline semaphore, which is an `MTLSharedEvent` there. It goes on a queue of its own, never `MoltenVK`'s: it can be
//! committed before the renderer's work it waits for, which on one queue would then never start.

use super::{batches, device, instance};
use ash::vk;
use std::ffi::c_void;
use std::sync::{Mutex, MutexGuard, PoisonError};

struct Metal {
    device: ash::Device,
    export: vk::PFN_vkExportMetalObjectsEXT,
    timeline: Option<Timeline>,
}

struct Timeline {
    semaphore: vk::Semaphore,
    event: *mut c_void,
    /// The last value asked for.
    value: u64,
}

// SAFETY: names of things that are used from any thread, one at a time.
unsafe impl Send for Metal {}

static METAL: Mutex<Option<Metal>> = Mutex::new(None);

fn metal() -> MutexGuard<'static, Option<Metal>> {
    METAL.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Metal {
    fn exported<T: vk::ExtendsExportMetalObjectsInfoEXT>(&self, what: &mut T) {
        let mut info = vk::ExportMetalObjectsInfoEXT::default().push_next(what);
        // SAFETY: the device is live, as is what is asked for.
        unsafe { (self.export)(self.device.handle(), &raw mut info) };
    }

    fn timeline(&self) -> Option<Timeline> {
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        // SAFETY: the device is live, and has timeline semaphores (`open`).
        let semaphore = unsafe { self.device.create_semaphore(&info, None) }.ok()?;
        let mut found = vk::ExportMetalSharedEventInfoEXT::default().semaphore(semaphore);
        self.exported(&mut found);
        if found.mtl_shared_event.is_null() {
            // SAFETY: nothing has used it.
            unsafe { self.device.destroy_semaphore(semaphore, None) };
            return None;
        }
        Some(Timeline {
            semaphore,
            event: found.mtl_shared_event,
            value: 0,
        })
    }
}

/// Finds the Metal of the attached device, which was made with the extension, and with timeline semaphores if
/// `timeline`. Whether it is there. [`close`] ends it.
pub fn open(timeline: bool) -> bool {
    let (Some((device, _)), Some((instance, _))) = (device(), instance()) else {
        return false;
    };
    let name = c"vkExportMetalObjectsEXT";
    // SAFETY: the device is that instance's.
    let Some(export) = (unsafe { instance.get_device_proc_addr(device.handle(), name.as_ptr()) })
    else {
        return false;
    };
    let mut m = Metal {
        device,
        // SAFETY: the name is the function's of that type.
        export: unsafe {
            std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkExportMetalObjectsEXT>(
                export,
            )
        },
        timeline: None,
    };
    m.timeline = timeline.then(|| m.timeline()).flatten();
    *metal() = Some(m);
    true
}

/// The GPU has nothing left, and nothing asks for work any more.
pub fn close() {
    if let Some(Metal {
        device,
        timeline: Some(t),
        ..
    }) = metal().take()
    {
        // SAFETY: the device is live, and nothing uses the semaphore.
        unsafe {
            batches::order(vk::Semaphore::null(), 0, 0);
            device.destroy_semaphore(t.semaphore, None);
        }
    }
}

/// Asks for the Metal object behind a Vulkan one, which is live. Where there is no Metal, `what` stays as it is.
pub fn exported<T: vk::ExtendsExportMetalObjectsInfoEXT>(what: &mut T) {
    if let Some(m) = &*metal() {
        m.exported(what);
    }
}

/// The `id<MTLDevice>`, null without one.
pub fn own_device() -> *mut c_void {
    let mut found = vk::ExportMetalDeviceInfoEXT::default();
    exported(&mut found);
    found.mtl_device.cast()
}

/// The `id<MTLSharedEvent>` [`between`] counts on. None: work has to wait for the GPU instead.
pub fn event() -> Option<*mut c_void> {
    Some(metal().as_ref()?.timeline.as_ref()?.event)
}

/// The `id<MTLTexture>` behind a view, null without one.
pub fn texture(view: vk::ImageView) -> *mut c_void {
    let mut found = vk::ExportMetalTextureInfoEXT::default()
        .image_view(view)
        .plane(vk::ImageAspectFlags::PLANE_0);
    exported(&mut found);
    found.mtl_texture.cast()
}

/// Puts `work` between what was recorded so far and what comes: `submit` gives the open batch to the GPU, `work` gives
/// Metal a command buffer that waits for the first value and signals the second, and the next submit waits for that.
/// Whether it did: `work` says false when it gave Metal nothing.
pub fn between(submit: impl FnOnce(), work: impl FnOnce([u64; 2]) -> bool) -> bool {
    let next = || {
        let lock = metal();
        let t = lock.as_ref()?.timeline.as_ref()?;
        Some((t.semaphore, t.value + 1))
    };
    let Some((semaphore, before)) = next() else {
        return false;
    };
    // SAFETY: it is live until `close`, which takes it back.
    unsafe { batches::order(semaphore, before, 0) };
    submit();
    let done = work([before, before + 1]);
    if done {
        // SAFETY: as above.
        unsafe { batches::order(semaphore, 0, before + 1) };
    }
    if let Some(t) = metal().as_mut().and_then(|m| m.timeline.as_mut()) {
        t.value = before + u64::from(done);
    }
    done
}
