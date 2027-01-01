//! The images a swapchain hands out, one a frame: each batch slot has a semaphore its submit waits for
//! and a fence, since the semaphore can go back to the swapchain only once both have been signalled.

use super::NOW;
use crate::rsx::vulkan::batches;
use ash::vk;
use std::sync::atomic::Ordering::Relaxed;

const PATIENCE_NS: u64 = 2_000_000_000;

#[derive(Default)]
pub(super) struct Acquire {
    pub ready: vk::Semaphore,
    pub done: vk::Fence,
    /// An image was asked for with them, and the fence not waited for since.
    pub pending: bool,
}

impl Acquire {
    /// Until the driver is done with them. If it never is, neither they nor the swapchain can be freed or
    /// used again, and the game has to end.
    pub fn wait(&mut self, d: &ash::Device) -> Result<(), vk::Result> {
        if !self.pending {
            return Ok(());
        }
        // SAFETY: the device and the fence are live.
        let waited = unsafe { d.wait_for_fences(&[self.done], true, PATIENCE_NS) };
        waited.inspect_err(|&e| {
            batches::failed(e);
            eprintln!(
                "[RSX vulkan] acquisition completion failed ({e}); requesting game process exit"
            );
            NOW.stuck.store(1, Relaxed);
        })?;
        self.pending = false;
        Ok(())
    }

    /// Ready to ask for an image with.
    pub fn renew(&mut self, d: &ash::Device) -> Result<(), vk::Result> {
        self.wait(d)?;
        // SAFETY: the device is live, and nothing waits for the fence.
        unsafe {
            if self.ready == vk::Semaphore::null() {
                self.ready = d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
            }
            if self.done == vk::Fence::null() {
                self.done = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            }
            d.reset_fences(&[self.done])
        }
    }

    /// The device is idle. A semaphore may have been signalled for nobody, so it isn't kept.
    fn destroy(&mut self, d: &ash::Device) {
        let was = std::mem::take(self);
        // SAFETY: nothing uses them.
        unsafe {
            d.destroy_semaphore(was.ready, None);
            d.destroy_fence(was.done, None);
        }
    }
}

/// All of them, before the swapchain goes; the device is idle.
pub(super) fn drop_all(all: &mut [Acquire], d: &ash::Device) -> Result<(), vk::Result> {
    for a in &mut *all {
        a.wait(d)?;
    }
    for a in all {
        a.destroy(d);
    }
    Ok(())
}
