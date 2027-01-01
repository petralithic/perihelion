//! The open render pass, and what is recorded outside of one.

use super::Engine;
use super::begin::{COLOURS, Next};
use super::bound::{Bindings, units};
use super::objects::{Kind, LIMIT};
use crate::rsx::ffi::{
    rsx_fx_pass_ended, rsx_gpu_dead_store, rsx_gpu_op, rsx_gpu_pass_begin, rsx_gpu_pass_end,
};
use crate::rsx::vk_submit;
use crate::rsx::vulkan::batches::{self, Recording, barrier};
use crate::rsx::vulkan::memory::{Desc, Image, memory};
use ash::vk::{self, Handle, ImageAspectFlags as Aspects};
use std::panic::Location;

#[derive(Clone, Copy)]
pub struct Open {
    pub framebuffer: vk::Framebuffer,
    pub size: [u32; 2],
    pub next: Next,
}

/// Which waiting clears are recorded before an operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum First {
    All,
    /// The operation has to do with no other target: theirs go on waiting for their passes.
    Of(u32),
    /// None: it writes something no clear is of.
    None,
}

/// The caller's line, for the pass stats, which know the C's by theirs: these start at 10,000.
#[track_caller]
pub fn here() -> u32 {
    Location::caller().line() + 10_000
}

pub fn pixels(size: [u32; 2]) -> u64 {
    u64::from(size[0]) * u64::from(size[1])
}

/// Into the general layout, where images stay, after everything before it. What it held is lost.
///
/// # Safety
/// `cmd` is being recorded, outside a render pass, and `image` live.
pub unsafe fn settle(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    aspects: Aspects,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspects,
            level_count: vk::REMAINING_MIP_LEVELS,
            layer_count: vk::REMAINING_ARRAY_LAYERS,
            ..Default::default()
        });
    let all = vk::PipelineStageFlags::ALL_COMMANDS;
    let none = vk::DependencyFlags::empty();
    // SAFETY: the caller's contract.
    unsafe { device.cmd_pipeline_barrier(cmd, all, all, none, &[], &[], &[barrier]) };
}

impl Engine {
    /// The open pass's framebuffer, or null.
    pub(super) fn in_pass(&self) -> vk::Framebuffer {
        self.open.map_or(vk::Framebuffer::null(), |o| o.framebuffer)
    }

    pub(super) fn end_pass(&mut self, why: u32) {
        self.shut_query();
        let (Some(open), Some(now)) = (self.open.take(), batches::recording()) else {
            return;
        };
        // SAFETY: the open pass is in the open batch.
        unsafe { self.device.cmd_end_render_pass(now.cmd) };
        rsx_fx_pass_ended();
        if !self.timed {
            return;
        }
        // SAFETY: that pass's end was just recorded.
        unsafe { batches::timed_pass_end(now.cmd) };
        rsx_gpu_pass_end(open.framebuffer.as_raw(), why, pixels(open.size));
        for &o in &open.next.objects[..=(open.next.targets as usize).min(COLOURS)] {
            if self.objects.is(o, Kind::Colour) || self.objects.is(o, Kind::Depth) {
                self.objects.at_mut(o).unread = 1;
            }
        }
        if self.trace.on {
            eprintln!("[pass-trace] end L{why}");
        }
    }

    /// Records the waiting clears on their own.
    pub(super) fn flush(&mut self, first: First, why: u32) {
        let only = match first {
            First::All => None,
            First::Of(object) => Some(object),
            First::None => return,
        };
        if !self.clears.any(only) || !batches::open() {
            return;
        }
        self.end_pass(why);
        let clears = self.clears.alone(only);
        if let Some(now) = batches::recording() {
            // SAFETY: the pass is over, and a target is forgotten before its image goes.
            unsafe { self.clear(now.cmd, &clears) };
        }
    }

    /// Starts something that isn't a draw: in the open batch, outside a pass, after everything so far.
    pub(super) fn operation(&mut self, first: First, why: u32) -> Option<Recording> {
        if !batches::open() {
            return None;
        }
        self.flush(first, why);
        self.end_pass(why);
        let now = batches::recording()?;
        // SAFETY: it is being recorded, and the pass is over.
        unsafe { barrier(&self.device, now.cmd) };
        if self.trace.on {
            eprintln!("[pass-trace] op L{why}");
        }
        Some(now)
    }

    /// Gives the open batch to the GPU: whether it went well. Clears never wait across one.
    ///
    /// # Safety
    /// The semaphores are live or null.
    pub(super) unsafe fn submit(
        &mut self,
        wait: bool,
        after: vk::Semaphore,
        then: vk::Semaphore,
    ) -> bool {
        if batches::recording().is_some() {
            self.flush(First::All, here());
            self.end_pass(here());
            self.batch_draws = 0;
        }
        // SAFETY: the caller's contract, and the pass is over.
        unsafe { batches::submit(wait, after, then) }
    }

    /// Makes sure the pass of `next` is open in `framebuffer`, with the clears that wait for its targets.
    ///
    /// # Safety
    /// They go together, `size` large, and are live.
    pub(super) unsafe fn enter(
        &mut self,
        framebuffer: vk::Framebuffer,
        size: [u32; 2],
        next: &Next,
    ) {
        let Some(now) = batches::recording() else {
            return;
        };
        let same = self.is_open(framebuffer, size);
        // SAFETY: that pass is open in the open batch.
        if same && unsafe { self.goes_on(now.cmd, next, size) } {
            return;
        }
        self.end_pass(here());
        // SAFETY: no pass is open now, and the caller's contract.
        let cleared = unsafe { self.begin(now.cmd, next, framebuffer, size) };
        self.open = Some(Open {
            framebuffer,
            size,
            next: *next,
        });
        if self.timed {
            self.began(framebuffer, size, next, cleared);
        }
    }

    pub(super) fn is_open(&self, framebuffer: vk::Framebuffer, size: [u32; 2]) -> bool {
        self.open
            .is_some_and(|o| o.framebuffer == framebuffer && o.size == size)
    }

    /// For the stats: what the pass just opened loads and clears. What it loads, it reads.
    fn began(&mut self, fb: vk::Framebuffer, size: [u32; 2], next: &Next, cleared: u32) {
        let depth = (next.targets as usize).min(COLOURS);
        let colours = (1u32 << depth) - 1;
        let mut flags = if cleared & 16 == 0 { 4 } else { 8 };
        if next.depth_only == 0 {
            flags |=
                u32::from(cleared & colours != colours) | u32::from(cleared & colours != 0) << 1;
        }
        for (i, o) in next.written() {
            if cleared & 1 << (if i == depth { 4 } else { i }) == 0 {
                self.objects.at_mut(o).unread = 0;
            }
        }
        rsx_gpu_pass_begin(fb.as_raw(), pixels(size), flags);
        if self.trace.on {
            let name = |i: usize| if i == depth { "d" } else { "c" };
            let of = |i: usize| {
                let o = next.objects[i];
                let [w, h] = self.objects.at(o).size;
                format!(" {}#{o}({w}x{h})", name(i))
            };
            let targets: String = (0..=depth).map(of).collect();
            let only = if next.depth_only != 0 {
                " depth-only"
            } else {
                ""
            };
            let [w, h] = size;
            eprintln!("[pass-trace] pass {w}x{h}{targets}{only} clear-mask {cleared:x}");
        }
    }

    /// What the GPU is asked to do, for the stats: `rsx_gpu_op`'s kind, and how many pixels.
    pub(super) fn count(&self, kind: u32, pixels: u64) {
        if self.timed {
            rsx_gpu_op(kind, pixels);
        }
    }

    /// Before a draw into `framebuffer` takes anything from the open batch: gives the GPU what is recorded
    /// so far when the draw needs another pass and the batch holds enough draws (`vk_submit`). A frame used
    /// to go to it whole at the present: it idled while the CPU recorded, then the present waited.
    pub(super) fn about_to_draw(&mut self, framebuffer: vk::Framebuffer, size: [u32; 2]) {
        let (recording, switch) = (
            batches::recording().is_some(),
            !self.is_open(framebuffer, size),
        );
        if vk_submit::early_submit(
            self.batch_draws,
            vk_submit::submit_draws(),
            recording,
            switch,
        ) {
            // SAFETY: there are no semaphores.
            unsafe { self.submit(false, vk::Semaphore::null(), vk::Semaphore::null()) };
        }
        self.batch_draws += 1;
    }

    /// The next draw samples the targets among `b`'s textures: their waiting clears go first.
    pub(super) fn targets_sampled(&mut self, b: &Bindings) {
        if !self.timed && !self.clears.any(None) {
            return;
        }
        for t in units(b.units).map(|u| b.textures[u]) {
            let o = self.objects.at(t);
            let target = match o.kind {
                Kind::View => o.copy,
                Kind::Texture if o.source != 0 => o.source,
                _ => t,
            };
            if matches!(self.objects.at(target).kind, Kind::Colour | Kind::Depth) {
                self.flush(First::Of(target), here());
                self.read(target);
            }
        }
    }

    /// The textures bound are the open batch's from now on: uploads to them stay in order.
    pub(super) fn sampled(&mut self, b: &Bindings) {
        let Some(now) = batches::recording() else {
            return;
        };
        for t in units(b.units).map(|u| b.textures[u]) {
            if t != 0 && t < LIMIT {
                self.objects.at_mut(t).epoch = now.epoch;
            }
        }
    }

    /// For the stats: `object` is about to be overwritten whole. Was what a pass stored in it read?
    pub(super) fn overwritten(&mut self, object: u32) {
        let o = self.objects.at_mut(object);
        if std::mem::take(&mut o.unread) != 0 && self.timed {
            let (depth, size) = (o.kind == Kind::Depth, o.size);
            rsx_gpu_dead_store(u32::from(depth), pixels(size));
        }
    }

    pub(super) fn read(&mut self, object: u32) {
        self.objects.at_mut(object).unread = 0;
    }

    /// An image, or what went wrong said.
    pub(super) fn image(desc: &Desc) -> Option<Image> {
        let made = memory().map(|m| m.image(desc))?;
        made.inspect_err(|&e| batches::failed(e)).ok()
    }
}

/// `RSX_PASS_TRACE=1` (with `RSX_GPU_TIME=1`): a frame's passes, clears and operations as `[pass-trace]`
/// lines, for every 1800th frame, 8 in all.
#[derive(Default)]
pub struct Trace {
    wanted: bool,
    pub on: bool,
    frame: u64,
    done: u32,
}

impl Trace {
    pub fn new(timed: bool) -> Self {
        let wanted = std::env::var("RSX_PASS_TRACE").is_ok_and(|v| v.starts_with('1'));
        Self {
            wanted: wanted && timed,
            ..Self::default()
        }
    }

    pub fn next_frame(&mut self) {
        self.on = false;
        if !self.wanted || self.done == 8 {
            return;
        }
        self.frame += 1;
        self.on = self.frame.is_multiple_of(1800);
        if self.on {
            self.done += 1;
            eprintln!("[pass-trace] frame {}", self.frame);
        }
    }
}
