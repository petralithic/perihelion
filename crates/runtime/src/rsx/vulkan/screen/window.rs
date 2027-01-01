//! The window's side of a present: its surface and swapchain, made again when the driver, the player or
//! the system wants another.

use super::acquire::{Acquire, drop_all};
use super::pace::{self, Pace};
use super::swapchain::{ANY, Chain, Made, Surface, geometry};
use super::{BACKGROUND, NOW, REPLACED, Screen, Spent, send, shown, submit};
use crate::rsx::outside;
use crate::rsx::vulkan::batches::{self, SLOTS};
use crate::rsx::vulkan::engine::display;
use crate::rsx::vulkan::present;
use crate::rsx::vulkan::start::window as sdl;
use crate::{clock, host_ui};
use ash::{khr, vk};
use std::sync::atomic::Ordering::{Relaxed, SeqCst};

const ANDROID: bool = cfg!(target_os = "android");
/// How long to wait for an image. On Android the native window can go between our look at it and this
/// call, so the thread has to come back and see.
const PATIENCE_NS: u64 = if ANDROID { 100_000_000 } else { u64::MAX };
/// Between two tries at a surface, on Android.
const RETRY_US: u64 = 250_000;

/// Android: there is no surface to show on, until the app has a native window again.
#[derive(Default)]
struct Waiting {
    on: bool,
    /// When to try again, on [`clock::us`].
    at: u64,
    tries: u32,
}

pub(super) struct Window {
    surface: Surface,
    calls: khr::swapchain::Device,
    queue: vk::Queue,
    chain: Chain,
    acquires: [Acquire; SLOTS],
    /// `HostOptions::swap_gen` when it was made.
    settings: u32,
    /// It has no pixels to show in. Giving the window up for that left the game without a picture for
    /// good, while it ran on with its sound.
    minimised: bool,
    waiting: Waiting,
    pace: Pace,
}

/// Why a window can't go on.
type Gone = &'static str;

impl Window {
    pub fn new(
        surface: Surface,
        calls: khr::swapchain::Device,
        queue: vk::Queue,
        d: &ash::Device,
    ) -> Self {
        Self {
            pace: Pace::new(&surface.instance, d),
            surface,
            calls,
            queue,
            chain: Chain::default(),
            acquires: Default::default(),
            settings: host_ui::options().swap_gen,
            minimised: false,
            waiting: Waiting::default(),
        }
    }

    pub fn has_room(&self) -> bool {
        self.pace.has_room()
    }

    const fn has_chain(&self) -> bool {
        !matches!(self.chain.images.as_slice(), [])
    }

    fn told(&self) {
        let size = self.chain.size;
        NOW.size[0].store(size.width, Relaxed);
        NOW.size[1].store(size.height, Relaxed);
        NOW.out.store(self.chain.out, Relaxed);
        NOW.chain.store(self.has_chain().into(), Relaxed);
    }

    /// Until nothing uses the swapchain: then it can be replaced or go.
    fn idle(&mut self, d: &ash::Device) -> Result<(), vk::Result> {
        // SAFETY: the device is live. A lost one is idle too.
        let _ = unsafe { d.device_wait_idle() };
        drop_all(&mut self.acquires, d)
    }

    fn drop_chain(&mut self, d: &ash::Device) {
        self.chain.destroy(d, &self.calls);
        self.told();
    }

    fn drop_surface(&mut self) {
        let s = std::mem::take(&mut self.surface.surface);
        // SAFETY: its swapchain is gone.
        unsafe { self.surface.calls.destroy_surface(s, None) };
    }

    /// Fails when the driver never gives an image back: then nothing here can be freed.
    pub fn destroy(&mut self, d: &ash::Device) -> Result<(), vk::Result> {
        self.idle(d)?;
        self.drop_chain(d);
        self.drop_surface();
        Ok(())
    }

    /// Another swapchain on the surface. The device is idle.
    fn remake(&mut self, d: &ash::Device) -> Made {
        let o = host_ui::options();
        let made = Chain::make(
            (d, &self.calls),
            &self.surface,
            &o,
            sdl::size,
            self.chain.handle,
        );
        match made {
            Made::New(c) => {
                self.drop_chain(d);
                self.chain = c;
                self.pace.renew(self.chain.handle);
                self.told();
                Made::New(Chain::default())
            }
            Made::NoArea => Made::NoArea,
            Made::Failed => {
                self.drop_chain(d);
                Made::Failed
            }
        }
    }

    /// As [`Self::remake`]; a window without pixels waits for some.
    pub fn rebuild(&mut self, d: &ash::Device) -> Result<(), Gone> {
        let had = std::mem::replace(&mut self.minimised, true);
        match self.remake(d) {
            Made::NoArea => {
                if !had {
                    eprintln!(
                        "[RSX vulkan] window has no drawable area (minimised) -- presenting paused"
                    );
                }
            }
            Made::New(_) => {
                if had {
                    eprintln!("[RSX vulkan] window restored -- presenting resumed");
                }
                self.minimised = false;
            }
            Made::Failed if ANDROID => self.defer("the swapchain could not be recreated"),
            Made::Failed => return Err("the swapchain could not be recreated"),
        }
        Ok(())
    }

    /// The swapchain is no longer right for the window.
    fn out_of_date(&mut self, d: &ash::Device) -> Result<(), Gone> {
        if self.idle(d).is_err() {
            return Ok(());
        }
        self.rebuild(d)
    }

    /// The native window behind the surface went: Android destroys it when the app goes to the
    /// background, and makes another when it is back.
    fn lost(&mut self, d: &ash::Device) -> Result<(), Gone> {
        if self.idle(d).is_err() {
            return Ok(());
        }
        self.drop_chain(d);
        self.drop_surface();
        if ANDROID {
            self.defer("native surface changed or was lost");
            self.waiting.at = 0;
            return Ok(());
        }
        self.surface.surface = sdl::surface(self.surface.instance.handle());
        if self.surface.surface == vk::SurfaceKHR::null() {
            return Err("the window has no surface any more");
        }
        if !self.surface.takes_us() {
            return Err("the recreated surface cannot be presented from the graphics queue");
        }
        eprintln!("[RSX vulkan] window surface recreated");
        self.rebuild(d)
    }

    /// Android: tries again later, with another surface. The window and the game go on.
    fn defer(&mut self, why: &str) {
        self.drop_surface();
        self.minimised = true;
        let w = &mut self.waiting;
        w.on = true;
        w.at = clock::us() + RETRY_US;
        w.tries += 1;
        if w.tries <= 3 || w.tries.is_power_of_two() {
            let n = w.tries;
            eprintln!("[RSX vulkan] Android presentation waiting for surface ({n}): {why}");
        }
    }

    /// Android: whether there is a surface and a swapchain, made now if there can be.
    fn restored(&mut self, d: &ash::Device) -> bool {
        if !self.waiting.on {
            return self.has_chain();
        }
        if clock::us() < self.waiting.at {
            return false;
        }
        if self.surface.surface == vk::SurfaceKHR::null() {
            self.surface.surface = sdl::surface(self.surface.instance.handle());
            if self.surface.surface == vk::SurfaceKHR::null() {
                self.defer("no surface yet");
                return false;
            }
        }
        if !self.surface.takes_us() {
            self.defer("graphics queue cannot present to the current native window");
            return false;
        }
        match self.remake(d) {
            Made::NoArea => {
                self.waiting.at = clock::us() + RETRY_US;
                false
            }
            Made::Failed => {
                self.defer("swapchain recreation failed");
                false
            }
            Made::New(_) => {
                self.waiting = Waiting::default();
                self.minimised = false;
                eprintln!(
                    "[RSX vulkan] Android surface and swapchain restored; presentation resumed"
                );
                true
            }
        }
    }

    /// Whether there is a swapchain to show in, after the settings and the window's size had their say.
    fn is_ready(&mut self, d: &ash::Device) -> Result<bool, Gone> {
        let settings = host_ui::options().swap_gen;
        if std::mem::replace(&mut self.settings, settings) != settings {
            self.out_of_date(d)?;
        } else if self.minimised {
            match self.surface.capabilities() {
                Err(vk::Result::ERROR_SURFACE_LOST_KHR) => {
                    self.lost(d)?;
                    return Ok(false);
                }
                Ok(c) if c.current_extent.width != 0 && c.current_extent.height != 0 => {
                    self.out_of_date(d)?;
                }
                _ => return Ok(false),
            }
        }
        Ok(!self.minimised && self.has_chain())
    }

    /// "Suboptimal" comes with every frame shown upright on a turned panel, so only another size or
    /// transform counts.
    fn suboptimal(&mut self, d: &ash::Device) -> Result<(), Gone> {
        let caps = match self.surface.capabilities() {
            Ok(c) => c,
            Err(vk::Result::ERROR_SURFACE_LOST_KHR) => return self.lost(d),
            Err(_) => return Ok(()),
        };
        if caps.current_extent.width == ANY {
            return Ok(());
        }
        let now = geometry(&caps, || [0; 2], ANDROID);
        if now == (self.chain.size, self.chain.transform) {
            return Ok(());
        }
        self.out_of_date(d)
    }

    /// Records the frame, or the `made` picture before it, into image `i`. Whether the touch buttons have their pictures; none when no
    /// batch could be opened.
    fn record(&self, d: &ash::Device, i: usize, made: bool) -> Option<bool> {
        let mut f = display::shown(made)?;
        let cmd = batches::recording()?.cmd;
        let (image, size) = (self.chain.images[i], self.chain.size);
        let to = |from: (vk::AccessFlags, vk::ImageLayout),
                  to: (vk::AccessFlags, vk::ImageLayout)| {
            [vk::ImageMemoryBarrier::default()
                .src_access_mask(from.0)
                .dst_access_mask(to.0)
                .old_layout(from.1)
                .new_layout(to.1)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(present::COLOUR)]
        };
        let none = vk::AccessFlags::empty();
        let written = (vk::AccessFlags::TRANSFER_WRITE, present::SHOWN);
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let flags = vk::DependencyFlags::empty();
        f.to = image;
        f.to_size = [size.width, size.height];
        f.to_format = self.chain.draws_as;
        f.out = self.chain.out;
        // SAFETY: the hook opened the batch outside a pass, and the image is ours until it is presented.
        unsafe {
            let ours = to((none, vk::ImageLayout::UNDEFINED), written);
            d.cmd_pipeline_barrier(cmd, transfer, transfer, flags, &[], &[], &ours);
            let icons = present::show(&f);
            let theirs = to(written, (none, vk::ImageLayout::PRESENT_SRC_KHR));
            let last = vk::PipelineStageFlags::BOTTOM_OF_PIPE;
            d.cmd_pipeline_barrier(cmd, transfer, last, flags, &[], &[], &theirs);
            Some(icons)
        }
    }

    /// The frame, after the made picture where it has one. Whether the touch buttons have their pictures.
    fn show(&mut self, d: &ash::Device) -> Result<(Spent, Option<bool>), Gone> {
        self.pace.frame(pace::clock());
        let mut first = Spent::default();
        let made = display::has_made() && !outside::shows_made();
        if made {
            first = self.show_one(d, Some(true))?.0;
        }
        let (mut spent, icons) = self.show_one(d, made.then_some(false))?;
        spent.acquire += first.acquire;
        spent.submit += first.submit;
        spent.queue += first.queue;
        Ok((spent, icons))
    }

    /// The frame, in the next image. `made`: of a frame with a made picture before it, that picture, or the frame.
    fn show_one(
        &mut self,
        d: &ash::Device,
        made: Option<bool>,
    ) -> Result<(Spent, Option<bool>), Gone> {
        let mut spent = Spent::default();
        let nothing = |spent| Ok((spent, None));
        if ANDROID {
            // The game's own work goes even while nothing can be shown: its fences wait for it, and a
            // batch that never went would grow without end.
            send();
            if BACKGROUND.load(SeqCst) {
                return nothing(spent);
            }
            if REPLACED.swap(false, SeqCst) {
                self.lost(d)?;
            }
            if !self.restored(d) {
                return nothing(spent);
            }
        }
        if !self.is_ready(d)? {
            send();
            return nothing(spent);
        }
        // The slot's last submit is done with its semaphore, so it can be asked for an image with.
        let Some(slot) = batches::next_slot() else {
            return nothing(spent);
        };
        let a = &mut self.acquires[slot];
        if let Err(e) = a.renew(d) {
            eprintln!("[RSX vulkan] no semaphore for a swapchain image ({e})");
            return nothing(spent);
        }
        let mut from = clock::us();
        let mut lap = || {
            let now = clock::us();
            now.saturating_sub(std::mem::replace(&mut from, now))
        };
        // SAFETY: the swapchain is live, and nothing else is to signal the two.
        let asked = unsafe {
            self.calls
                .acquire_next_image(self.chain.handle, PATIENCE_NS, a.ready, a.done)
        };
        spent.acquire = lap();
        let i = match asked {
            Ok((i, _)) => i,
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => return nothing(spent),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.out_of_date(d)?;
                return nothing(spent);
            }
            Err(vk::Result::ERROR_SURFACE_LOST_KHR) => {
                self.lost(d)?;
                return nothing(spent);
            }
            Err(e) => {
                batches::failed(e);
                eprintln!("[RSX vulkan] vkAcquireNextImageKHR failed ({e})");
                return nothing(spent);
            }
        };
        a.pending = true;
        let ready = a.ready;
        let drawn = self.chain.drawn[i as usize];
        let icons = self
            .record(d, i as usize, made == Some(true))
            .filter(|_| submit(false, ready, drawn));
        if icons.is_none() {
            eprintln!("[RSX vulkan] the window's frame could not be submitted");
            self.abandon(d, slot)?;
            return nothing(spent);
        }
        spent.submit = lap();
        let (waits, chains, images) = ([drawn], [self.chain.handle], [i]);
        let times = [match made {
            Some(true) => self.pace.made(pace::clock()),
            Some(false) => self.pace.real(self.chain.handle),
            None => vk::PresentTimeGOOGLE::default(),
        }];
        let mut timed = vk::PresentTimesInfoGOOGLE::default().times(&times);
        let mut info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&chains)
            .image_indices(&images);
        if made.is_some() && self.pace.is_timed() {
            info = info.push_next(&mut timed);
        }
        // SAFETY: the image is ours, in the layout to present, and the submit signals the semaphore.
        let queued = unsafe { self.calls.queue_present(self.queue, &info) };
        spent.queue = lap();
        shown();
        match queued {
            Ok(false) => {}
            Ok(true) => self.suboptimal(d)?,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.out_of_date(d)?,
            Err(vk::Result::ERROR_SURFACE_LOST_KHR) => self.lost(d)?,
            Err(e) => {
                batches::failed(e);
                eprintln!("[RSX vulkan] vkQueuePresentKHR failed ({e})");
            }
        }
        Ok((spent, icons))
    }

    /// An image was handed out and won't be presented, and its semaphore is signalled for nobody: the
    /// swapchain goes, and what the batch recorded.
    fn abandon(&mut self, d: &ash::Device, slot: usize) -> Result<(), Gone> {
        if self.acquires[slot].wait(d).is_err() {
            return Ok(());
        }
        // SAFETY: the device is live.
        let _ = unsafe { d.device_wait_idle() };
        batches::drop_open();
        present::done(false);
        self.lost(d)
    }
}

impl Screen {
    /// The frame, in the window.
    pub(super) fn show(&mut self) {
        self.spent = Spent::default();
        if NOW.is_stuck() {
            return;
        }
        let Some(w) = &mut self.window else { return };
        match w.show(&self.device) {
            Ok((spent, icons)) => {
                self.spent = spent;
                if let Some(icons) = icons {
                    self.icons(icons);
                }
            }
            Err(why) => self.close(Some(why)),
        }
    }
}
