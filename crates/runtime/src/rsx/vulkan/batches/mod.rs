//! The renderer's command batches. Everything is recorded into one command buffer, a frame's worth
//! or less, that the GPU gets whole; [`ring::SLOTS`] of them take turns. A batch has its own arena
//! for the data its draws read and its own descriptor pool, so nothing a recorded draw reads is
//! overwritten before it runs, and what is destroyed while a batch may use it waits on that batch
//! ([`defer`]).
//!
//! One thread at a time records into the open batch ([`NOW`]) and says when it goes.

mod ring;
mod timing;

#[cfg(test)]
mod tests;

use super::geometry;
use super::memory::{self, Buffer, Image};
use super::stamps;
use super::start::fault;
use crate::clock;
use crate::rsx::draw::diag::watchers::g_rsx_gpu_wait_us;
use crate::rsx::ffi::{gpu_passes_on, gpu_time_on};
use crate::rsx::state::TEXTURES;
use ash::vk::{self, Handle};
use ring::Ring;
pub(super) use ring::SLOTS;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};
use timing::Timers;

/// A frame at 2x takes 16 to 20 MB, most of it vertex constants. A batch that fills its arena goes to
/// the GPU early, nothing else: arenas of 48 MB took some 170 MB more for the same frame time, and
/// ones of 16 MB cost the thread about 0.4 ms a frame in submits.
const ARENA: u64 = 24 << 20;
/// A pool's sets stay from batch to batch, and go once half of them are taken: a batch finds room for
/// as many again. A frame of A Crack in Time's Galacton Ship takes 2,700: with half of 4,096 they
/// went after each batch, before the next one could use them. Phones keep fewer until it's
/// measured there what they take.
pub(super) const SETS: u32 = if cfg!(any(target_os = "android", target_os = "ios")) {
    4096
} else {
    8192
};
/// How long to wait for a batch before saying so.
const PATIENCE_NS: u64 = 2_000_000_000;

/// The open batch. The handles are zero and the arena empty between batches, `slot` and `epoch` stay.
struct Now {
    cmd: AtomicU64,
    arena: AtomicU64,
    sets: AtomicU64,
    /// The arena, mapped.
    at: AtomicPtr<u8>,
    size: AtomicU64,
    used: AtomicU64,
    number: AtomicU64,
    /// The alignment of a uniform block.
    align: AtomicU64,
    /// Another for each batch: what is bound in one is its own.
    epoch: AtomicU32,
    slot: AtomicU32,
    /// The slot's [`Slot::filling`].
    filling: AtomicU32,
    /// How many sets each slot's pool has given.
    taken: [AtomicU32; SLOTS],
    open: AtomicU32,
    /// The batches are there.
    ready: AtomicU32,
}

static NOW: Now = Now {
    cmd: AtomicU64::new(0),
    arena: AtomicU64::new(0),
    sets: AtomicU64::new(0),
    at: AtomicPtr::new(null_mut()),
    size: AtomicU64::new(0),
    used: AtomicU64::new(0),
    number: AtomicU64::new(0),
    align: AtomicU64::new(256),
    epoch: AtomicU32::new(0),
    slot: AtomicU32::new(0),
    filling: AtomicU32::new(0),
    taken: [const { AtomicU32::new(0) }; SLOTS],
    open: AtomicU32::new(0),
    ready: AtomicU32::new(0),
};

impl Now {
    /// Room in the arena, and where it starts there; None when the batch is full.
    fn take(&self, bytes: u64, span: u64, align: u64) -> Option<(*mut u8, u64)> {
        let (at, used) = ring::bump(
            self.used.load(Relaxed),
            self.size.load(Relaxed),
            bytes,
            span,
            align,
        )?;
        self.used.store(used, Relaxed);
        Some((self.at.load(Relaxed).wrapping_add(at as usize), at))
    }

    fn show(&self, slot: &Slot, number: u64) {
        self.cmd.store(slot.cmd.as_raw(), Relaxed);
        self.arena.store(slot.arena.buffer.as_raw(), Relaxed);
        self.sets.store(slot.sets.as_raw(), Relaxed);
        self.filling.store(slot.filling, Relaxed);
        self.at.store(slot.arena.at.cast(), Relaxed);
        self.size.store(slot.arena.size, Relaxed);
        self.used.store(0, Relaxed);
        self.number.store(number, Relaxed);
        self.epoch.fetch_add(1, Relaxed);
        self.open.store(1, Relaxed);
    }

    fn hide(&self, next: usize) {
        for handle in [&self.cmd, &self.arena, &self.sets, &self.size, &self.used] {
            handle.store(0, Relaxed);
        }
        self.at.store(null_mut(), Relaxed);
        self.slot.store(next as u32, Relaxed);
        self.open.store(0, Relaxed);
    }
}

/// For the stats: waits for the GPU and submits, and their microseconds.
#[derive(Default)]
struct Spent {
    waits: AtomicU64,
    wait_us: AtomicU64,
    submits: AtomicU64,
    submit_us: AtomicU64,
}

static SPENT: Spent = Spent {
    waits: AtomicU64::new(0),
    wait_us: AtomicU64::new(0),
    submits: AtomicU64::new(0),
    submit_us: AtomicU64::new(0),
};

/// Waits for the GPU and their microseconds, submits and theirs, since the last call.
pub(super) fn spent() -> [u64; 4] {
    [
        &SPENT.waits,
        &SPENT.wait_us,
        &SPENT.submits,
        &SPENT.submit_us,
    ]
    .map(|n| n.swap(0, Relaxed))
}

/// What goes once the GPU is done with it.
pub enum Garbage {
    Image(Image),
    Buffer(Buffer),
    Framebuffer(vk::Framebuffer),
    Sampler(vk::Sampler),
    Pipeline(vk::Pipeline),
    Sets(vk::DescriptorPool),
    /// A mesh, by its handle.
    Geometry(u32),
}

// SAFETY: a mapped buffer's address is only an address here, and the rest are handles.
unsafe impl Send for Garbage {}

struct Slot {
    /// Both command buffers', reset whole.
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    /// Goes to the GPU just before `cmd` ([`Batches::ahead`]).
    ahead: vk::CommandBuffer,
    ahead_open: bool,
    /// Signalled when the batch is done.
    fence: vk::Fence,
    arena: Buffer,
    sets: vk::DescriptorPool,
    /// Another each time the pool starts empty, in no other slot. Never 0.
    filling: u32,
    garbage: Vec<Garbage>,
    timers: Option<Timers>,
}

/// The semaphore the ray tracer's work is ordered with, and what the next submit does to it: 0 is
/// nothing.
#[derive(Default)]
struct Order {
    semaphore: vk::Semaphore,
    signal: u64,
    wait: u64,
}

struct Batches {
    device: ash::Device,
    queue: vk::Queue,
    /// Nanoseconds a timestamp's tick, when batches are timed.
    tick: Option<f64>,
    slots: Vec<Slot>,
    ring: Ring,
    order: Order,
    /// Waiting for a batch failed, and that was said.
    lost: bool,
}

// SAFETY: as for `Garbage`; the arenas are written through `NOW` alone.
unsafe impl Send for Batches {}

static BATCHES: Mutex<Option<Batches>> = Mutex::new(None);

/// `f` on the batches, then what the GPU turned out to be done with is freed, with the lock open:
/// freeing one thing can destroy another.
fn with<R>(f: impl FnOnce(&mut Batches, &mut Vec<Garbage>) -> R) -> Option<R> {
    let mut gone = Vec::new();
    let mut lock = BATCHES.lock().unwrap_or_else(PoisonError::into_inner);
    let b = lock.as_mut()?;
    let device = b.device.clone();
    let r = f(b, &mut gone);
    drop(lock);
    for g in gone {
        free(&device, g);
    }
    Some(r)
}

fn free(device: &ash::Device, g: Garbage) {
    // SAFETY: the device is live, and nothing uses it any more.
    unsafe {
        match g {
            Garbage::Image(im) => {
                if let Some(m) = memory::memory() {
                    m.free_image(im);
                }
            }
            Garbage::Buffer(b) => {
                if let Some(m) = memory::memory() {
                    m.free_buffer(b);
                }
            }
            Garbage::Framebuffer(f) => device.destroy_framebuffer(f, None),
            Garbage::Sampler(s) => {
                stamps::gone(s);
                device.destroy_sampler(s, None);
            }
            Garbage::Pipeline(p) => device.destroy_pipeline(p, None),
            Garbage::Sets(p) => device.destroy_descriptor_pool(p, None),
            Garbage::Geometry(block) => geometry::freed(block),
        }
    }
}

/// Keeps it for the last batch that may use it. Gives it back when there is none: it can go now.
pub(super) fn defer(g: Garbage) -> Result<(), Garbage> {
    let mut lock = BATCHES.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(b) = lock.as_mut() else {
        return Err(g);
    };
    let Some(slot) = b.ring.last_user() else {
        return Err(g);
    };
    b.slots[slot].garbage.push(g);
    Ok(())
}

/// Destroys it once the GPU is done with it.
pub(super) fn let_go(g: Garbage) {
    if let Err(g) = defer(g)
        && let Some(b) = memory::memory()
    {
        free(b.device(), g);
    }
}

fn another_filling() -> u32 {
    static LAST: AtomicU32 = AtomicU32::new(0);
    LAST.fetch_add(1, Relaxed) + 1
}

/// A set of the open batch's pool was taken, or it had none left.
pub(super) fn set_taken(given: bool) {
    if let Some(n) = NOW.taken.get(NOW.slot.load(Relaxed) as usize) {
        n.fetch_add(if given { 1 } else { SETS / 2 }, Relaxed);
    }
}

/// What is being recorded, and where its data goes.
#[derive(Clone, Copy)]
pub(super) struct Recording {
    pub cmd: vk::CommandBuffer,
    pub sets: vk::DescriptorPool,
    pub arena: vk::Buffer,
    /// [`Now::epoch`].
    pub epoch: u32,
    pub slot: usize,
    /// [`Slot::filling`]: the sets made in the slot since it became this are still there.
    pub filling: u32,
}

/// The open batch.
pub(super) fn recording() -> Option<Recording> {
    (NOW.open.load(Relaxed) != 0).then(|| Recording {
        cmd: vk::CommandBuffer::from_raw(NOW.cmd.load(Relaxed)),
        sets: vk::DescriptorPool::from_raw(NOW.sets.load(Relaxed)),
        arena: vk::Buffer::from_raw(NOW.arena.load(Relaxed)),
        epoch: NOW.epoch.load(Relaxed),
        slot: NOW.slot.load(Relaxed) as usize,
        filling: NOW.filling.load(Relaxed),
    })
}

/// Room in the open batch's arena, for the thread that draws to write.
pub(super) struct Room {
    to: *mut u8,
    at: u64,
    bytes: usize,
}

impl Room {
    /// `bytes` at a multiple of `align`, with `span` bytes from there in the arena too. None when it is
    /// full.
    pub fn take(bytes: u64, span: u64, align: u64) -> Option<Self> {
        let (to, at) = NOW.take(bytes, span, align)?;
        Some(Self {
            to,
            at,
            bytes: bytes as usize,
        })
    }

    /// Where it starts in the arena.
    pub const fn at(&self) -> u64 {
        self.at
    }

    pub const fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: mapped memory taken for this alone, which the GPU reads once the batch is submitted.
        unsafe { std::slice::from_raw_parts_mut(self.to, self.bytes) }
    }
}

/// Puts `bytes` in the open batch's arena: where they start there, aligned to 16. None when they don't
/// fit.
pub(super) fn keep(bytes: &[u8]) -> Option<u64> {
    let mut room = Room::take(bytes.len() as u64, 0, 16)?;
    room.bytes().copy_from_slice(bytes);
    Some(room.at())
}

/// How much of the arena is taken, for [`rewind`].
pub(super) fn used() -> u64 {
    NOW.used.load(Relaxed)
}

/// Gives back what was taken since [`used`] was this.
pub(super) fn rewind(used: u64) {
    NOW.used.fetch_min(used, Relaxed);
}

/// A uniform block's.
pub(super) fn alignment() -> u64 {
    NOW.align.load(Relaxed)
}

/// `f` on the timers of the open batch, if `cmd` is its command buffer.
fn timers(cmd: vk::CommandBuffer, f: impl FnOnce(&mut Timers, &ash::Device)) {
    let raw = cmd.as_raw();
    if !gpu_passes_on() || raw == 0 || NOW.cmd.load(Relaxed) != raw {
        return;
    }
    with(|b, _| {
        if let Some(t) = &mut b.slots[b.ring.now()].timers {
            f(t, &b.device);
        }
    });
}

/// For the pass timers: a draw with the programs of these hashes.
pub(super) fn timed_draw(cmd: vk::CommandBuffer, [vertex, fragment]: [u64; 2]) {
    timers(cmd, |t, _| t.draw(vertex, fragment));
}

/// Nanoseconds a timestamp's tick, when batches are timed.
pub(super) fn tick() -> Option<f64> {
    with(|b, _| b.tick).flatten()
}

/// For the pass timers: one `size` large is about to begin.
///
/// # Safety
/// `cmd` is being recorded, outside a render pass.
pub(super) unsafe fn timed_pass(cmd: vk::CommandBuffer, size: [u32; 2]) {
    // SAFETY: the caller's contract.
    timers(cmd, |t, device| unsafe { t.pass(device, cmd, size) });
}

pub(super) fn are_open() -> bool {
    NOW.ready.load(Relaxed) != 0
}

/// The open batch's, or the last one's.
pub(super) fn number() -> u64 {
    NOW.number.load(Relaxed)
}

/// The number of the oldest batch not done: what only earlier ones used is free.
pub(super) fn oldest() -> u64 {
    with(|b, _| b.ring.oldest()).unwrap_or(1)
}

/// Waits for the batches submitted, which frees what they held.
pub(super) fn reclaim() {
    with(|b, gone| {
        for slot in 0..b.slots.len() {
            // One that failed keeps what it held.
            let _ = b.wait(slot, gone);
        }
    });
}

/// The slot the next batch gets, once the GPU is done with it.
pub(super) fn next_slot() -> Option<usize> {
    with(|b, gone| {
        let now = b.ring.now();
        b.wait(now, gone).ok().map(|()| now)
    })
    .flatten()
}

/// Forgets what the open batch recorded.
pub(super) fn drop_open() {
    with(|b, _| {
        if b.ring.is_open() {
            b.ring.drop_open();
            NOW.hide(b.ring.now());
        }
    });
}

/// A call outside the batches failed: says what the driver knows when the device is lost.
pub(super) fn failed(e: vk::Result) {
    fault::report(e);
}

/// Makes sure one is open: whether it is.
pub(super) fn open() -> bool {
    NOW.open.load(Relaxed) != 0 || matches!(with(|b, gone| b.open(gone)), Some(Ok(())))
}

/// [`Batches::ahead`].
pub(super) fn ahead() -> Option<vk::CommandBuffer> {
    with(|b, gone| b.ahead(gone))?.ok()
}

/// Gives the open batch to the GPU ([`Batches::submit`]). `wait`: until the GPU has nothing left. Whether
/// it went well.
///
/// # Safety
/// The semaphores are live or null, and no render pass is open.
pub(super) unsafe fn submit(wait: bool, after: vk::Semaphore, then: vk::Semaphore) -> bool {
    let sent = with(|b, gone| {
        b.submit(after, then)?;
        if wait { b.finish(gone) } else { Ok(()) }
    });
    matches!(sent, Some(Ok(())))
}

/// The next submit signals this value of the timeline semaphore, and waits for that one (0: as it was). A null
/// one: neither.
///
/// # Safety
/// The semaphore is live until it is replaced here.
pub(super) unsafe fn order(semaphore: vk::Semaphore, signal: u64, wait: u64) {
    with(|b, _| {
        let o = &mut b.order;
        o.semaphore = semaphore;
        for (now, new) in [(&mut o.signal, signal), (&mut o.wait, wait)] {
            if new != 0 || semaphore == vk::Semaphore::null() {
                *now = new;
            }
        }
    });
}

/// For the pass timers: it ended.
///
/// # Safety
/// `cmd` is being recorded, outside a render pass.
pub(super) unsafe fn timed_pass_end(cmd: vk::CommandBuffer) {
    // SAFETY: the caller's contract.
    timers(cmd, |t, device| unsafe { t.pass_ended(device, cmd) });
}

/// Everything recorded so far before everything after.
///
/// # Safety
/// `cmd` is being recorded, outside a render pass.
pub(super) unsafe fn barrier(device: &ash::Device, cmd: vk::CommandBuffer) {
    let all = vk::PipelineStageFlags::ALL_COMMANDS;
    let memory = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    // SAFETY: the caller's contract.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            all,
            all,
            vk::DependencyFlags::empty(),
            &[memory],
            &[],
            &[],
        );
    }
}

impl Slot {
    fn new(device: &ash::Device, family: u32, timed: bool) -> Result<Self, vk::Result> {
        let mut slot = Self {
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            ahead: vk::CommandBuffer::null(),
            ahead_open: false,
            fence: vk::Fence::null(),
            arena: Buffer::default(),
            sets: vk::DescriptorPool::null(),
            filling: another_filling(),
            garbage: Vec::new(),
            timers: None,
        };
        // SAFETY: the device is live, and `family` one of its queues'.
        let made = unsafe { slot.fill(device, family) };
        if let Err(e) = made {
            slot.destroy(device);
            return Err(e);
        }
        if timed {
            slot.timers = Timers::new(device);
        }
        Ok(slot)
    }

    /// # Safety
    /// The device is live, and has a queue of `family`.
    unsafe fn fill(&mut self, device: &ash::Device, family: u32) -> Result<(), vk::Result> {
        // SAFETY: the caller's contract.
        unsafe {
            let info = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                .queue_family_index(family);
            self.pool = device.create_command_pool(&info, None)?;
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(2);
            let made = device.allocate_command_buffers(&info)?;
            (self.cmd, self.ahead) = (made[0], made[1]);
            self.fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
        }
        let usage = vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC;
        let memory = memory::memory().ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
        self.arena = memory.buffer(ARENA, usage, true)?;
        if self.arena.coherent == 0 {
            eprintln!("[RSX vulkan] batch arena: no host-coherent memory");
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        let textures = TEXTURES as u32;
        let sizes = [
            (vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC, 2),
            (vk::DescriptorType::SAMPLED_IMAGE, 2 * textures + 8),
            (vk::DescriptorType::SAMPLER, textures),
            // Flash lights, velocity.
            (vk::DescriptorType::STORAGE_BUFFER, 2),
            // The history store, HDR highlights.
            (vk::DescriptorType::STORAGE_IMAGE, 2),
        ]
        .map(|(ty, each)| vk::DescriptorPoolSize {
            ty,
            descriptor_count: each * SETS,
        });
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(SETS)
            .pool_sizes(&sizes);
        // SAFETY: the caller's contract.
        self.sets = unsafe { device.create_descriptor_pool(&info, None) }?;
        Ok(())
    }

    /// The GPU is done with it, and its garbage taken.
    fn destroy(self, device: &ash::Device) {
        if let Some(m) = memory::memory() {
            m.free_buffer(self.arena);
        }
        // SAFETY: the device is live, and nothing here is in use; its buffers go with the pool.
        unsafe {
            device.destroy_descriptor_pool(self.sets, None);
            device.destroy_fence(self.fence, None);
            device.destroy_command_pool(self.pool, None);
            if let Some(t) = self.timers {
                t.destroy(device);
            }
        }
    }
}

impl Batches {
    /// Says which call failed.
    fn said(call: &'static str) -> impl Fn(&vk::Result) {
        move |e| {
            fault::report(*e);
            eprintln!("[RSX vulkan] {call} failed ({e})");
        }
    }

    /// Until the GPU is done with a slot's batch; what it held goes to `gone`. After a failure (a lost
    /// device) nothing of the slot is reset or freed.
    fn wait(&mut self, slot: usize, gone: &mut Vec<Garbage>) -> Result<(), vk::Result> {
        if !self.ring.is_submitted(slot) {
            return Ok(());
        }
        let from = clock::us();
        let fence = [self.slots[slot].fence];
        for tries in 1.. {
            // SAFETY: the device and the fence are live.
            match unsafe { self.device.wait_for_fences(&fence, true, PATIENCE_NS) } {
                Ok(()) => break,
                Err(vk::Result::TIMEOUT) => eprintln!(
                    "[RSX vulkan] batch slot {slot}: GPU has not finished after {} s",
                    2 * tries
                ),
                Err(e) => {
                    if !std::mem::replace(&mut self.lost, true) {
                        Self::said("vkWaitForFences")(&e);
                    }
                    return Err(e);
                }
            }
        }
        let us = clock::us().saturating_sub(from);
        SPENT.waits.fetch_add(1, Relaxed);
        SPENT.wait_us.fetch_add(us, Relaxed);
        g_rsx_gpu_wait_us.fetch_add(us, Relaxed);
        let s = &mut self.slots[slot];
        if let (Some(t), Some(tick)) = (&mut s.timers, self.tick) {
            t.report(&self.device, tick);
        }
        gone.append(&mut s.garbage);
        self.ring.done(slot);
        // SAFETY: the fence is signalled, and nothing waits for it.
        unsafe { self.device.reset_fences(&fence) }.inspect_err(Self::said("vkResetFences"))
    }

    fn open(&mut self, gone: &mut Vec<Garbage>) -> Result<(), vk::Result> {
        if self.ring.is_open() {
            return Ok(());
        }
        let now = self.ring.now();
        self.wait(now, gone)?;
        let (device, s) = (&self.device, &mut self.slots[now]);
        s.ahead_open = false;
        // SAFETY: the GPU is done with the slot, so its pools can be reset and its buffers begun again.
        let begun = unsafe {
            device
                .reset_command_pool(s.pool, vk::CommandPoolResetFlags::empty())
                .and_then(|()| {
                    if NOW.taken[now].load(Relaxed) < SETS / 2 {
                        return Ok(());
                    }
                    NOW.taken[now].store(0, Relaxed);
                    s.filling = another_filling();
                    device.reset_descriptor_pool(s.sets, vk::DescriptorPoolResetFlags::empty())
                })
                .and_then(|()| begin(device, s.cmd))
        };
        begun.inspect_err(Self::said("beginning a batch"))?;
        let (device, s) = (&self.device, &mut self.slots[now]);
        if let Some(t) = &mut s.timers {
            // SAFETY: just begun.
            unsafe { t.begin(device, s.cmd) };
        }
        let number = self.ring.open();
        NOW.show(&self.slots[now], number);
        Ok(())
    }

    /// The command buffer that runs just before the open batch, after everything earlier. An upload
    /// into a texture nothing in the batch has used goes there: a copy can't be recorded in a render
    /// pass, and ending the pass for it stored and loaded the targets' pixels for nothing.
    fn ahead(&mut self, gone: &mut Vec<Garbage>) -> Result<vk::CommandBuffer, vk::Result> {
        self.open(gone)?;
        let s = &mut self.slots[self.ring.now()];
        let cmd = s.ahead;
        if !s.ahead_open {
            // SAFETY: the slot's pool was reset when its batch was opened.
            unsafe {
                begin(&self.device, cmd)?;
                barrier(&self.device, cmd);
            }
            s.ahead_open = true;
        }
        Ok(cmd)
    }

    /// Gives the open batch to the GPU. `after`: starts when that is signalled. `then`: signalled when
    /// it is done. A batch that can't go is dropped.
    fn submit(&mut self, after: vk::Semaphore, then: vk::Semaphore) -> Result<(), vk::Result> {
        if !self.ring.is_open() {
            return Ok(());
        }
        let sent = self.send(after, then);
        if sent.is_ok() {
            self.ring.submit();
        } else {
            self.ring.drop_open();
        }
        NOW.hide(self.ring.now());
        sent
    }

    fn send(&mut self, after: vk::Semaphore, then: vk::Semaphore) -> Result<(), vk::Result> {
        let tracer = self.order.semaphore;
        let signal = std::mem::take(&mut self.order.signal);
        let wait = std::mem::take(&mut self.order.wait);
        let said = Self::said("vkEndCommandBuffer");
        let (device, s) = (&self.device, &mut self.slots[self.ring.now()]);
        // SAFETY: both are being recorded, outside a render pass (the caller of the submit ended it).
        unsafe {
            if let Some(t) = &mut s.timers {
                t.end(device, s.cmd);
            }
            device.end_command_buffer(s.cmd).inspect_err(&said)?;
            if s.ahead_open {
                // What goes ahead, then everything after sees it.
                barrier(device, s.ahead);
                device.end_command_buffer(s.ahead).inspect_err(&said)?;
            }
        }
        let both = [s.ahead, s.cmd];
        let commands = &both[usize::from(!s.ahead_open)..];
        s.ahead_open = false;
        let waits = semaphores(after, (tracer, wait));
        let signals = semaphores(then, (tracer, signal));
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS; 2];
        let mut values = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&waits.values[..waits.n])
            .signal_semaphore_values(&signals.values[..signals.n]);
        let mut info = vk::SubmitInfo::default()
            .wait_semaphores(&waits.all[..waits.n])
            .wait_dst_stage_mask(&stages[..waits.n])
            .command_buffers(commands)
            .signal_semaphores(&signals.all[..signals.n]);
        // Only a device with the ray tracer's semaphore knows these.
        if waits.timeline || signals.timeline {
            info = info.push_next(&mut values);
        }
        let fence = s.fence;
        let from = clock::us();
        // SAFETY: the command buffers are complete, the semaphores live, and the fence unsignalled.
        unsafe { self.device.queue_submit(self.queue, &[info], fence) }
            .inspect_err(Self::said("vkQueueSubmit"))?;
        SPENT.submits.fetch_add(1, Relaxed);
        SPENT
            .submit_us
            .fetch_add(clock::us().saturating_sub(from), Relaxed);
        Ok(())
    }

    /// Until the GPU has nothing left.
    fn finish(&mut self, gone: &mut Vec<Garbage>) -> Result<(), vk::Result> {
        let mut all = Ok(());
        for slot in 0..self.slots.len() {
            all = self.wait(slot, gone).and(all);
        }
        all
    }
}

/// # Safety
/// The device is live, and `cmd` in its first state.
unsafe fn begin(device: &ash::Device, cmd: vk::CommandBuffer) -> Result<(), vk::Result> {
    let info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: the caller's contract.
    unsafe { device.begin_command_buffer(cmd, &info) }
}

/// The present's semaphore, whose value is ignored, and the ray tracer's, for a submit.
struct Semaphores {
    all: [vk::Semaphore; 2],
    values: [u64; 2],
    n: usize,
    /// The ray tracer's is among them.
    timeline: bool,
}

fn semaphores(present: vk::Semaphore, (tracer, value): (vk::Semaphore, u64)) -> Semaphores {
    let mut s = Semaphores {
        all: [present, vk::Semaphore::null()],
        values: [0; 2],
        n: usize::from(present != vk::Semaphore::null()),
        timeline: tracer != vk::Semaphore::null() && value != 0,
    };
    if s.timeline {
        (s.all[s.n], s.values[s.n]) = (tracer, value);
        s.n += 1;
    }
    s
}

/// The batches of the device attached. `family` is `queue`'s.
pub(super) fn start(queue: vk::Queue, family: u32) -> Result<(), vk::Result> {
    let (device, properties) = super::device().ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
    let limits = properties.limits;
    let wanted = gpu_time_on();
    let can = limits.timestamp_compute_and_graphics != 0 && limits.timestamp_period > 0.0;
    let tick = (wanted && can).then_some(f64::from(limits.timestamp_period));
    eprintln!(
        "[RSX vulkan] GPU frame time {}",
        match (wanted, can) {
            (false, _) => "off",
            (true, false) => "unavailable: no graphics timestamps",
            (true, true) => "on ([gpu-time] lines)",
        }
    );
    let mut slots = Vec::with_capacity(SLOTS);
    for _ in 0..SLOTS {
        match Slot::new(&device, family, tick.is_some()) {
            Ok(s) => slots.push(s),
            Err(e) => {
                eprintln!("[RSX vulkan] making the batches failed ({e})");
                for s in slots {
                    s.destroy(&device);
                }
                return Err(e);
            }
        }
    }
    let align = limits.min_uniform_buffer_offset_alignment;
    NOW.align
        .store(if align == 0 { 256 } else { align }, Relaxed);
    NOW.hide(0);
    *BATCHES.lock().unwrap_or_else(PoisonError::into_inner) = Some(Batches {
        device,
        queue,
        tick,
        slots,
        ring: Ring::default(),
        order: Order::default(),
        lost: false,
    });
    NOW.ready.store(1, Relaxed);
    Ok(())
}

/// Finishes the batches and frees what they hold. What is destroyed from now on goes at once.
pub(super) fn stop() {
    NOW.ready.store(0, Relaxed);
    let taken = BATCHES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take();
    let Some(mut b) = taken else { return };
    let mut gone = Vec::new();
    // The device is going, lost or not.
    let _ = b.finish(&mut gone);
    NOW.hide(0);
    for s in &mut b.slots {
        gone.append(&mut s.garbage);
    }
    for g in gone {
        free(&b.device, g);
    }
    for s in b.slots {
        s.destroy(&b.device);
    }
}
