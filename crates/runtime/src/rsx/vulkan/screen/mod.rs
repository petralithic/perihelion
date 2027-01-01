//! Where a finished frame goes: into the window's swapchain ([`window`]), or, for a run without one, into
//! `RSX_PP_OFFSCREEN`'s image; and back to the CPU when a file or a capture wants its pixels ([`dump`]).
//!
//! SDL's window itself is [`start::window`](super::start::window)'s. One thread at a time presents; what another may ask is in [`NOW`].

mod acquire;
mod dump;
mod pace;
mod swapchain;
mod window;

#[cfg(test)]
mod tests;

use super::batches;
use super::engine::display;
use super::memory::{self, Buffer};
use super::present;
use super::start::window as sdl;
use crate::rsx::capture;
use ash::{khr, vk};
use dump::Dump;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Mutex, MutexGuard, PoisonError};
pub use swapchain::Surface;
use window::Window;

/// What any thread can ask of the screen.
pub struct Now {
    /// The swapchain's; zeros before there is one.
    size: [AtomicU32; 2],
    /// `hdr::OUT_*`: what a shown frame carries.
    out: AtomicI32,
    /// The touch buttons were last drawn with their pictures, and nothing shows a frame without them.
    icons: AtomicU32,
    /// There is a swapchain.
    chain: AtomicU32,
    /// The driver no longer hands images back: nothing more can be shown or freed.
    stuck: AtomicU32,
    /// Frames so far.
    frames: AtomicU32,
}

pub static NOW: Now = Now {
    size: [const { AtomicU32::new(0) }; 2],
    out: AtomicI32::new(0),
    icons: AtomicU32::new(0),
    chain: AtomicU32::new(0),
    stuck: AtomicU32::new(0),
    frames: AtomicU32::new(0),
};

impl Now {
    /// `stuck` stays: it is the process's.
    fn reset(&self) {
        for n in [
            &self.size[0],
            &self.size[1],
            &self.icons,
            &self.chain,
            &self.frames,
        ] {
            n.store(0, Relaxed);
        }
        self.out.store(0, Relaxed);
    }

    pub(super) fn size(&self) -> [u32; 2] {
        self.size.each_ref().map(|n| n.load(Relaxed))
    }

    pub(super) fn icons(&self) -> bool {
        self.icons.load(Relaxed) != 0
    }

    fn is_stuck(&self) -> bool {
        self.stuck.load(Relaxed) != 0
    }
}

/// Android: the app is in the background, and its native window was replaced. The event thread's.
static BACKGROUND: AtomicBool = AtomicBool::new(false);
static REPLACED: AtomicBool = AtomicBool::new(false);

/// Gives the open batch to the GPU, to start when `after` is signalled and to signal `then`, if they aren't null.
fn submit(wait: bool, after: vk::Semaphore, then: vk::Semaphore) -> bool {
    // SAFETY: the screen's own semaphores, or null.
    unsafe { display::submit(wait, after, then) }
}

/// Nothing waits for the frame.
fn send() -> bool {
    submit(false, vk::Semaphore::null(), vk::Semaphore::null())
}

/// Until the GPU has nothing left.
fn finish() -> bool {
    submit(true, vk::Semaphore::null(), vk::Semaphore::null())
}

/// The batch a frame was shown in is with the GPU: what it was copied or timed for.
fn shown() {
    if present::waits() {
        present::done(finish());
    }
}

/// How long the last present waited for an image, composed and submitted, and queued: microseconds.
#[derive(Clone, Copy, Default)]
struct Spent {
    acquire: u64,
    submit: u64,
    queue: u64,
}

/// The frame is drawn. `hold`: the last one stays up.
pub(super) fn present(hold: bool) {
    with(|s| s.present(hold));
}

/// Whether the display can show a made picture before each frame.
pub(super) fn has_room() -> bool {
    with(|s| s.window.as_ref().is_some_and(Window::has_room)).unwrap_or_default()
}

/// The last present: [`Spent`].
pub(super) fn spent() -> [u64; 3] {
    let s = with(|s| s.spent).unwrap_or_default();
    [s.acquire, s.submit, s.queue]
}

/// The window's pixels, 0 without one.
pub(super) fn window_size() -> [u32; 2] {
    with(|s| {
        if s.window.is_some() {
            sdl::size()
        } else {
            [0; 2]
        }
    })
    .unwrap_or_default()
}

struct Screen {
    device: ash::Device,
    window: Option<Window>,
    dump: Dump,
    /// The pixels of a frame someone reads: made by the first one read, since a game in a window never
    /// reads any (15 MB at 2x).
    pixels: Buffer,
    spent: Spent,
    /// The window is given up, and SDL's still open.
    closed: bool,
}

static SCREEN: Mutex<Option<Screen>> = Mutex::new(None);

/// The driver no longer hands images back: nothing more can be shown or freed, and the process has to end.
pub fn is_stuck() -> bool {
    NOW.is_stuck()
}

/// There is a swapchain.
pub fn has_chain() -> bool {
    NOW.chain.load(Relaxed) != 0
}

/// A frame was presented.
pub fn has_shown() -> bool {
    NOW.frames.load(Relaxed) != 0
}

/// After the batches. With the window's `surface`, this part's from now on, its first swapchain is made;
/// [`has_chain`] says whether there is one.
///
/// # Safety
/// The queue is the attached device's, and the surface, which its family can present to, of the device's instance.
/// Until [`close`].
pub unsafe fn open(surface: Option<Surface>, queue: vk::Queue) {
    let Some((device, _)) = super::device() else {
        return;
    };
    NOW.reset();
    BACKGROUND.store(false, Relaxed);
    REPLACED.store(false, Relaxed);
    let mut screen = Screen {
        window: None,
        dump: Dump::new(),
        pixels: Buffer::default(),
        spent: Spent::default(),
        closed: false,
        device,
    };
    if let Some(surface) = surface {
        let calls = khr::swapchain::Device::new(&surface.instance, &screen.device);
        let mut w = Window::new(surface, calls, queue, &screen.device);
        let made = w.rebuild(&screen.device);
        screen.window = Some(w);
        screen.close_if(made);
    }
    *lock() = Some(screen);
    with(|_| ());
}

/// With the window, when there is one, unless the driver is stuck. No batch is open, or what it recorded doesn't
/// matter.
pub fn close() {
    with(|s| s.close(None));
    if NOW.is_stuck() {
        return;
    }
    let taken = lock().take();
    if let (Some(s), Some(m)) = (taken, memory::memory()) {
        m.free_buffer(s.pixels);
    }
    NOW.reset();
}

/// Shows the last frame once more, in the window.
pub fn again() {
    with(Screen::show);
}

/// Android: the app went to the background, or is back. Its native window is another afterwards. Any thread.
pub fn background(on: bool) {
    // Whoever sees the window replaced must not take the app to be in front, nor the other way round.
    if on {
        BACKGROUND.store(true, SeqCst);
        REPLACED.store(true, SeqCst);
    } else {
        REPLACED.store(true, SeqCst);
        BACKGROUND.store(false, SeqCst);
    }
}

fn lock() -> MutexGuard<'static, Option<Screen>> {
    SCREEN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether frames are shown with more than SDR's brightness.
pub(super) fn is_hdr() -> bool {
    NOW.out.load(Relaxed) != crate::rsx::hdr::OUT_SDR
}

/// `f` on the screen, when it is open. A window it gave up is closed with the lock open.
fn with<R>(f: impl FnOnce(&mut Screen) -> R) -> Option<R> {
    let mut lock = lock();
    let s = lock.as_mut()?;
    let r = f(s);
    let closed = std::mem::take(&mut s.closed);
    drop(lock);
    if closed {
        sdl::close();
    }
    Some(r)
}

impl Screen {
    /// Shows the frame, or only finishes it. `hold`: the last one stays up.
    fn present(&mut self, hold: bool) {
        if self.window.is_none()
            && let Some(out) = present::offscreen()
        {
            NOW.out.store(out, Relaxed);
            if let Some(f) = display::shown(false) {
                // SAFETY: the hook opened a batch outside a pass, and its handles are the device's.
                let icons = unsafe { present::show_offscreen(&f) };
                self.icons(icons);
                shown();
            }
        }
        // Asked once a frame: a gate closed while this frame is read must not lose it.
        let n = NOW.frames.fetch_add(1, Relaxed) + 1;
        let dump = self.dump.wants(n);
        let output = capture::rsx_frame_output_wanted() != 0;
        if (dump || output)
            && let Some(size) = self.read()
        {
            // SAFETY: the GPU is done with it, and only this thread has it written again.
            let pixels = unsafe { self.pixels.bytes() };
            if dump {
                self.dump.write(pixels, size, n);
            }
            if output {
                let [w, h] = size;
                // SAFETY: `h` rows of `w` pixels, four bytes each.
                unsafe { capture::rsx_frame_output(pixels.as_ptr(), w, h, w * 4) };
            }
        }
        if hold || self.window.is_none() {
            send();
        } else {
            self.show();
        }
    }

    fn icons(&self, drawn: bool) {
        // A dump has the frame before the picture's overlay, so its buttons keep their shapes.
        let icons = drawn && !self.dump.is_on();
        NOW.icons.store(icons.into(), Relaxed);
    }

    /// Reads the frame into `pixels`: its size.
    fn read(&mut self) -> Option<[u32; 2]> {
        let m = memory::memory()?;
        let f = display::shown(false)?;
        let bytes = u64::from(f.size[0]) * u64::from(f.size[1]) * 4;
        if self.pixels.size != bytes {
            m.free_buffer(std::mem::take(&mut self.pixels));
            self.pixels = m
                .buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST, true)
                .inspect_err(|e| eprintln!("[RSX vulkan] no buffer to read a frame into ({e})"))
                .ok()?;
        }
        let cmd = batches::recording()?.cmd;
        let region = [vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: f.size[0],
                height: f.size[1],
                depth: 1,
            })];
        let host = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(self.pixels.buffer)
            .size(vk::WHOLE_SIZE)];
        let general = vk::ImageLayout::GENERAL;
        // SAFETY: the hook opened the batch outside a pass; the image is in the general layout, and the
        // buffer holds all of it.
        unsafe {
            self.device.cmd_copy_image_to_buffer(
                cmd,
                f.image,
                general,
                self.pixels.buffer,
                &region,
            );
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &host,
                &[],
            );
        }
        (finish() && m.read_back(&self.pixels).is_ok()).then_some(f.size)
    }

    /// Gives the window up when that failed.
    fn close_if(&mut self, r: Result<(), &str>) {
        if let Err(why) = r {
            self.close(Some(why));
        }
    }

    /// The window goes, with what was made on it. `why`: a failure; the run goes on without it.
    fn close(&mut self, why: Option<&str>) {
        let Some(w) = &mut self.window else { return };
        if let Some(why) = why {
            eprintln!("[RSX vulkan] window disabled, continuing headless: {why}");
        }
        if w.destroy(&self.device).is_err() {
            return;
        }
        self.window = None;
        self.closed = true;
    }
}
