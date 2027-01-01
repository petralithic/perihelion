//! The renderer's images and buffers and the memory behind them: small images share blocks
//! ([`pool`]), released render targets wait for the next one like them ([`parked`]), and the card's
//! budget is watched where the system tells it ([`budget`]).
//!
//! What the GPU may be using goes to the batches when it is destroyed ([`batches::defer`]), and comes
//! back to be freed once the GPU is done.

pub mod budget;
mod parked;
mod pool;

#[cfg(test)]
mod tests;

use super::batches::{self, Garbage};
use super::stamps;
use crate::clock;
use crate::rsx::draw::engine::scale::{g_rsx_vram_pressure, g_rsx_vram_tight};
use ash::vk;
pub(super) use parked::Like;
use parked::Parked;
use pool::Pool;
use std::ffi::{c_int, c_uint, c_void};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};

/// An image, or with zeros none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Image {
    pub(super) image: vk::Image,
    /// A pool block's when `piece` is set.
    memory: vk::DeviceMemory,
    pub(super) view: vk::ImageView,
    /// [`pool::Piece::number`], 0 for an allocation of its own.
    piece: u32,
}

impl Image {
    /// A view of an image that is someone else's.
    pub(super) fn view_alone(view: vk::ImageView) -> Self {
        Self {
            view,
            ..Self::default()
        }
    }

    fn is_empty(&self) -> bool {
        self.image == vk::Image::null()
    }
}

/// A buffer, or with zeros none.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Buffer {
    pub(super) buffer: vk::Buffer,
    pub(super) memory: vk::DeviceMemory,
    /// Where it is mapped, null for the GPU's own.
    pub(super) at: *mut c_void,
    pub(super) size: u64,
    pub(super) coherent: c_int,
}

impl Default for Buffer {
    fn default() -> Self {
        Self {
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            at: std::ptr::null_mut(),
            size: 0,
            coherent: 0,
        }
    }
}

// SAFETY: a mapping is no thread's own.
unsafe impl Send for Buffer {}

impl Buffer {
    /// What it holds.
    ///
    /// # Safety
    /// It is mapped, and neither the GPU nor anyone else writes it for as long.
    pub(super) unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: the caller's contract.
        unsafe { std::slice::from_raw_parts(self.at.cast(), self.size as usize) }
    }
}

/// The image to make.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Desc {
    format: vk::Format,
    width: u32,
    height: u32,
    levels: u32,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
    /// Six square faces.
    cube: c_int,
    /// Zeros leave the channels where they are.
    swizzle: vk::ComponentMapping,
}

impl Desc {
    /// A colour image with one level.
    pub(super) fn flat(format: vk::Format, size: [u32; 2], usage: vk::ImageUsageFlags) -> Self {
        Self {
            format,
            width: size[0],
            height: size[1],
            levels: 1,
            usage,
            aspect: vk::ImageAspectFlags::COLOR,
            cube: 0,
            swizzle: vk::ComponentMapping::default(),
        }
    }

    pub(super) const fn levels(self, levels: u32) -> Self {
        Self { levels, ..self }
    }

    pub(super) const fn aspects(self, aspect: vk::ImageAspectFlags) -> Self {
        Self { aspect, ..self }
    }

    /// Six faces.
    pub(super) const fn cube(self) -> Self {
        Self { cube: 1, ..self }
    }

    pub(super) const fn swizzle(self, swizzle: vk::ComponentMapping) -> Self {
        Self { swizzle, ..self }
    }
}

/// How many objects were made, for the stats.
#[derive(Default)]
struct Made {
    images: AtomicU64,
    allocations: AtomicU64,
    views: AtomicU64,
    buffers: AtomicU64,
}

/// The images, allocations, views and buffers made since the last call.
pub fn made() -> [u64; 4] {
    memory().map_or([0; 4], |m| {
        let n = &m.made;
        [&n.images, &n.allocations, &n.views, &n.buffers].map(|n| n.swap(0, Relaxed))
    })
}

/// The memory types of the card.
struct Types(vk::PhysicalDeviceMemoryProperties);

type Flags = vk::MemoryPropertyFlags;

impl Types {
    fn all(&self) -> &[vk::MemoryType] {
        self.0.memory_types_as_slice()
    }

    /// The first type of `bits` with all of `want`.
    fn find(&self, bits: u32, want: Flags) -> Option<u32> {
        let has = |(i, t): &(usize, &vk::MemoryType)| {
            bits & (1 << i) != 0 && t.property_flags.contains(want)
        };
        let (i, _) = self.all().iter().enumerate().find(has)?;
        Some(i as u32)
    }

    /// The GPU's own memory, or else any.
    fn local(&self, bits: u32) -> Option<u32> {
        self.find(bits, Flags::DEVICE_LOCAL)
            .or_else(|| self.find(bits, Flags::empty()))
    }

    /// The memory a mapped buffer of `usage` wants, and what a stand-in must have too.
    fn mapped(&self, bits: u32, usage: vk::BufferUsageFlags) -> Option<(u32, Flags)> {
        let visible = Flags::HOST_VISIBLE;
        let coherent = visible | Flags::HOST_COHERENT;
        // A readback is read by the CPU: through an uncached mapping, a 1280x720 frame took 200 ms.
        let readback = usage == vk::BufferUsageFlags::TRANSFER_DST;
        let cached = [
            (coherent | Flags::HOST_CACHED, coherent),
            (visible | Flags::HOST_CACHED, visible),
        ];
        let wants = cached.iter().filter(|_| readback);
        wants
            .chain(&[(coherent, coherent), (visible, visible)])
            .find_map(|&(want, must)| Some((self.find(bits, want)?, must)))
    }

    /// The types to try for `bytes`, `first` before the rest, one in each heap: a full heap doesn't
    /// mean another is, and several types can share one.
    fn in_other_heaps(&self, first: u32, bits: u32, must: Flags, bytes: u64) -> Vec<u32> {
        let mut heaps = 0_u32;
        let mut tried = Vec::new();
        for i in std::iter::once(first).chain(0..self.0.memory_type_count) {
            let t = self.all()[i as usize];
            let heap = 1 << t.heap_index;
            let fits = bits & (1 << i) != 0
                && t.property_flags.contains(must)
                && !t.property_flags.contains(Flags::DEVICE_COHERENT_AMD);
            if !fits || heaps & heap != 0 {
                continue;
            }
            heaps |= heap;
            if bytes <= self.0.memory_heaps[t.heap_index as usize].size {
                tried.push(i);
            }
        }
        tried
    }
}

pub struct Memory {
    device: ash::Device,
    types: Types,
    /// The longest side an image may have.
    side: u32,
    pool: Pool,
    parked: Mutex<Parked>,
    watch: Mutex<(budget::Watch, u64)>,
    made: Made,
    /// The driver's allocations alive: Windows drivers allow 4096 at once.
    alive: AtomicU64,
    /// Lines already written about memory that ran out, and about lazy memory.
    said: AtomicU32,
    said_lazy: AtomicU32,
    said_large: AtomicU32,
}

static MEMORY: RwLock<Option<Arc<Memory>>> = RwLock::new(None);

/// The attached device's. Any thread.
pub(super) fn memory() -> Option<Arc<Memory>> {
    MEMORY
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

/// Of the device just attached.
pub(super) fn open(device: ash::Device, types: vk::PhysicalDeviceMemoryProperties, side: u32) {
    let m = Memory {
        device,
        types: Types(types),
        side,
        pool: Pool::new(pooled(), spares()),
        parked: Mutex::new(Parked::new(recycled())),
        watch: Mutex::default(),
        made: Made::default(),
        alive: AtomicU64::new(0),
        said: AtomicU32::new(0),
        said_lazy: AtomicU32::new(0),
        said_large: AtomicU32::new(0),
    };
    *MEMORY.write().unwrap_or_else(PoisonError::into_inner) = Some(Arc::new(m));
}

/// Frees the blocks and the parked images. The device is idle, and nothing else made here is left.
pub(super) fn close() {
    let open = MEMORY
        .write()
        .unwrap_or_else(PoisonError::into_inner)
        .take();
    if let Some(m) = open {
        let parked = m.parked().empty();
        for image in parked {
            m.free_image(image);
        }
        m.pool.close(&*m);
    }
}

fn number(name: &str) -> Option<u64> {
    std::env::var(name).ok()?.trim().parse().ok()
}

fn off(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.starts_with('0'))
}

/// The largest image that shares a block: `RSX_VK_POOL_KB`, none with `RSX_VK_POOL=0`.
fn pooled() -> u64 {
    if off("RSX_VK_POOL") {
        return 0;
    }
    let kb = number("RSX_VK_POOL_KB").filter(|&kb| kb > 0);
    kb.unwrap_or(4096).saturating_mul(1024)
}

/// The most bytes of released targets kept: `RSX_VK_RECYCLE_MB`, 256 at most and by default, none
/// with `RSX_VK_RECYCLE=0`.
fn recycled() -> u64 {
    if off("RSX_VK_RECYCLE") {
        return 0;
    }
    number("RSX_VK_RECYCLE_MB")
        .filter(|&mb| mb <= 256)
        .unwrap_or(256)
        << 20
}

/// The most empty blocks kept while the pool grows: `APH_POOL_SPARE`, 2 to 64. On a phone, up to
/// 512 MB of them where there is memory for it.
fn spares() -> usize {
    let own = || match physical_mb() {
        11_001.. => 32,
        7_001.. => 16,
        _ => 2,
    };
    number("APH_POOL_SPARE")
        .filter(|&n| n >= 2)
        .unwrap_or_else(own)
        .min(64) as usize
}

/// This phone's memory.
#[cfg(target_os = "android")]
pub(in crate::rsx) fn physical_mb() -> u64 {
    // SAFETY: plain calls.
    let [size, pages] =
        [libc::_SC_PAGESIZE, libc::_SC_PHYS_PAGES].map(|n| unsafe { libc::sysconf(n) });
    let [size, pages] = [size, pages].map(|n| u64::try_from(n).unwrap_or(0));
    (size * pages) >> 20
}

/// Not asked for elsewhere.
#[cfg(not(target_os = "android"))]
pub(in crate::rsx) const fn physical_mb() -> u64 {
    0
}

impl pool::Driver for Memory {
    fn make(&self, kind: u32) -> Option<vk::DeviceMemory> {
        self.allocate(kind, pool::BLOCK).ok()
    }

    fn free(&self, block: vk::DeviceMemory) {
        self.release(block);
    }
}

impl Memory {
    pub(super) const fn device(&self) -> &ash::Device {
        &self.device
    }

    fn parked(&self) -> MutexGuard<'_, Parked> {
        self.parked.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn allocate(&self, kind: u32, bytes: u64) -> Result<vk::DeviceMemory, vk::Result> {
        self.made.allocations.fetch_add(1, Relaxed);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(bytes)
            .memory_type_index(kind);
        // SAFETY: the device is live while this is open, and `kind` is one of its types.
        let memory = unsafe { self.device.allocate_memory(&info, None) }?;
        self.alive.fetch_add(1, Relaxed);
        Ok(memory)
    }

    fn release(&self, memory: vk::DeviceMemory) {
        if memory != vk::DeviceMemory::null() {
            // SAFETY: made by `allocate`, and nothing uses it any more.
            unsafe { self.device.free_memory(memory, None) };
            self.alive.fetch_sub(1, Relaxed);
        }
    }

    /// An image with its memory and, unless it is only copied, a view of all of it.
    pub(super) fn image(&self, d: &Desc) -> Result<Image, vk::Result> {
        let (levels, layers) = (d.levels.max(1), if d.cube != 0 { 6 } else { 1 });
        let flags = if d.cube != 0 {
            vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            vk::ImageCreateFlags::empty()
        };
        let info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(d.format)
            .extent(vk::Extent3D {
                width: d.width,
                height: d.height,
                depth: 1,
            })
            .mip_levels(levels)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(d.usage);
        // What a driver does with a larger one isn't defined.
        if d.width > self.side || d.height > self.side {
            if self.said_large.fetch_add(1, Relaxed) < 8 {
                eprintln!(
                    "[RSX vulkan] an image of {}x{} is not made: this GPU takes {} a side; lower the internal resolution",
                    d.width, d.height, self.side
                );
            }
            return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
        }
        self.made.images.fetch_add(1, Relaxed);
        // SAFETY: the device is live while this is open.
        let image =
            unsafe { self.device.create_image(&info, None) }.inspect_err(said("vkCreateImage"))?;
        let mut im = Image {
            image,
            ..Image::default()
        };
        let made = self.back(&mut im, d.usage).and_then(|()| {
            // Vulkan has no views of an image that is only copied.
            let copied = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
            if (d.usage & !copied).is_empty() {
                return Ok(vk::ImageView::null());
            }
            // SAFETY: the image is live and has its memory.
            unsafe { self.view(image, d) }
        });
        match made {
            Ok(view) => Ok(Image { view, ..im }),
            Err(e) => {
                self.free_image(im);
                Err(e)
            }
        }
    }

    /// A view of all of `image`, which `d` describes.
    ///
    /// # Safety
    /// It is live, with its memory.
    pub(super) unsafe fn view(
        &self,
        image: vk::Image,
        d: &Desc,
    ) -> Result<vk::ImageView, vk::Result> {
        let (kind, layer_count) = if d.cube != 0 {
            (vk::ImageViewType::CUBE, 6)
        } else {
            (vk::ImageViewType::TYPE_2D, 1)
        };
        let info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(kind)
            .format(d.format)
            .components(d.swizzle)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: d.aspect,
                base_mip_level: 0,
                level_count: d.levels.max(1),
                base_array_layer: 0,
                layer_count,
            });
        self.made.views.fetch_add(1, Relaxed);
        // SAFETY: the caller's contract.
        unsafe { self.device.create_image_view(&info, None) }.inspect_err(said("vkCreateImageView"))
    }

    /// Gives a new image its memory: a piece of a block, or an allocation of its own.
    fn back(&self, im: &mut Image, usage: vk::ImageUsageFlags) -> Result<(), vk::Result> {
        // SAFETY: the image is live.
        let needs = unsafe { self.device.get_image_memory_requirements(im.image) };
        let bits = needs.memory_type_bits;
        // SAFETY: the image has no memory yet; what is bound is the size and type it asked for.
        let bind =
            |memory, offset| unsafe { self.device.bind_image_memory(im.image, memory, offset) };
        // Memory that exists only while a pass runs, where the driver has it (tile memory).
        if usage.contains(vk::ImageUsageFlags::TRANSIENT_ATTACHMENT)
            && let Some(kind) = self.types.find(bits, Flags::LAZILY_ALLOCATED)
            && let Ok(memory) = self.allocate(kind, needs.size)
        {
            if bind(memory, 0).is_ok() {
                if self.said_lazy.swap(1, Relaxed) == 0 {
                    eprintln!(
                        "[RSX vulkan] engine: transient attachments in lazily allocated memory (type {kind})"
                    );
                }
                im.memory = memory;
                return Ok(());
            }
            self.release(memory);
        }
        let Some(kind) = self.types.local(bits) else {
            eprintln!("[RSX vulkan] no memory type for an image");
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        };
        if self.pool.takes(needs.size)
            && let Some(piece) =
                self.pool
                    .alloc(self, (kind, needs.size, needs.alignment), clock::us())
        {
            if bind(piece.memory, piece.offset).is_ok() {
                (im.memory, im.piece) = (piece.memory, piece.number);
                return Ok(());
            }
            self.pool.free(self, piece.number, clock::us());
        }
        let memory = self
            .allocate(kind, needs.size)
            .or_else(|e| self.make_room(kind, needs.size, e))?;
        // Freed with the image if this fails.
        im.memory = memory;
        bind(memory, 0).inspect_err(said("vkBindImageMemory"))
    }

    /// Tries once more after freeing what the GPU can let go of, before a target or a texture goes
    /// missing.
    fn make_room(
        &self,
        kind: u32,
        bytes: u64,
        first: vk::Result,
    ) -> Result<vk::DeviceMemory, vk::Result> {
        g_rsx_vram_tight.store(1, Relaxed);
        self.empty_parked();
        batches::reclaim();
        let made = self.allocate(kind, bytes);
        if self.said.fetch_add(1, Relaxed) < 64 || made.is_err() {
            let u = budget::in_use();
            eprintln!(
                "[RSX vulkan] vkAllocateMemory(image, {} KB) failed ({first}), {}; video memory {}, {} pool blocks, {} allocations alive",
                bytes >> 10,
                if made.is_ok() {
                    "fine once the GPU caught up"
                } else {
                    "again after the GPU caught up"
                },
                u.map_or_else(
                    || "unknown".to_owned(),
                    |u| format!("{} MB used of {} MB budget", u.used, u.budget)
                ),
                self.pool.stats().blocks,
                self.alive.load(Relaxed)
            );
        }
        if made.is_err() {
            g_rsx_vram_pressure.store(1, Relaxed);
        }
        made
    }

    /// Destroys it once the GPU is done with it.
    pub(super) fn destroy_image(&self, im: Image) {
        if im != Image::default()
            && let Err(Garbage::Image(im)) = batches::defer(Garbage::Image(im))
        {
            self.free_image(im);
        }
    }

    /// Nothing uses it any more.
    pub(super) fn free_image(&self, im: Image) {
        // SAFETY: made here (or null), and no longer in use.
        unsafe {
            stamps::gone(im.view);
            self.device.destroy_image_view(im.view, None);
            self.device.destroy_image(im.image, None);
        }
        if im.piece == 0 {
            self.release(im.memory);
        } else {
            self.pool.free(self, im.piece, clock::us());
        }
    }

    pub(super) fn empty_parked(&self) {
        let gone = self.parked().empty();
        for im in gone {
            self.destroy_image(im);
        }
    }

    /// Keeps a released target of `bytes` for the next like it, or destroys it.
    pub(super) fn park(&self, im: Image, like: Like, bytes: u64) {
        let parked = self.parked().park(im, like, bytes, clock::us());
        for im in parked.unwrap_or_else(|im| vec![im]) {
            self.destroy_image(im);
        }
    }

    /// One released that is like this, if there is one. The open batch may use it still.
    pub(super) fn unpark(&self, like: Like) -> Option<Image> {
        self.parked().take(like)
    }

    /// A buffer: mapped, or the GPU's own.
    pub(super) fn buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        mapped: bool,
    ) -> Result<Buffer, vk::Result> {
        self.made.buffers.fetch_add(1, Relaxed);
        let info = vk::BufferCreateInfo::default().size(size).usage(usage);
        // SAFETY: the device is live while this is open.
        let buffer = unsafe { self.device.create_buffer(&info, None) }
            .inspect_err(said("vkCreateBuffer"))?;
        let mut b = Buffer {
            buffer,
            size,
            ..Buffer::default()
        };
        match self.fill(&mut b, usage, mapped) {
            Ok(()) => Ok(b),
            Err(e) => {
                self.free_buffer(b);
                Err(e)
            }
        }
    }

    fn fill(
        &self,
        b: &mut Buffer,
        usage: vk::BufferUsageFlags,
        mapped: bool,
    ) -> Result<(), vk::Result> {
        // SAFETY: the buffer is live.
        let needs = unsafe { self.device.get_buffer_memory_requirements(b.buffer) };
        let bits = needs.memory_type_bits;
        let (first, others) = if mapped {
            let Some((first, must)) = self.types.mapped(bits, usage) else {
                eprintln!("[RSX vulkan] no host-visible memory for a buffer");
                return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
            };
            (
                first,
                self.types.in_other_heaps(first, bits, must, needs.size),
            )
        } else {
            let Some(first) = self.types.local(bits) else {
                eprintln!("[RSX vulkan] no memory for a device buffer");
                return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
            };
            (first, vec![first])
        };
        let mut made = Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        let mut kind = first;
        for t in others {
            kind = t;
            made = self.allocate(t, needs.size);
            if !matches!(made, Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)) {
                break;
            }
        }
        let t = self.types.all()[kind as usize];
        b.memory = made.inspect_err(|e| {
            eprintln!(
                "[RSX vulkan] vkAllocateMemory({} buffer) failed ({e}): {} bytes for {}, usage {:#X}, memory type {kind} ({:?}) of {bits:#X}, heap {} of {} MB",
                if mapped { "mapped" } else { "device" },
                needs.size,
                b.size,
                usage.as_raw(),
                t.property_flags,
                t.heap_index,
                self.types.0.memory_heaps[t.heap_index as usize].size >> 20
            );
        })?;
        // SAFETY: the memory is the buffer's own, and mapped once.
        unsafe {
            self.device
                .bind_buffer_memory(b.buffer, b.memory, 0)
                .inspect_err(said("vkBindBufferMemory"))?;
            if mapped {
                b.coherent = c_int::from(t.property_flags.contains(Flags::HOST_COHERENT));
                b.at = self
                    .device
                    .map_memory(b.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                    .inspect_err(said("vkMapMemory"))?;
            }
        }
        Ok(())
    }

    pub(super) fn destroy_buffer(&self, b: Buffer) {
        if (b.buffer, b.memory) != Default::default()
            && let Err(Garbage::Buffer(b)) = batches::defer(Garbage::Buffer(b))
        {
            self.free_buffer(b);
        }
    }

    /// Nothing uses it any more.
    pub(super) fn free_buffer(&self, b: Buffer) {
        // SAFETY: made here (or null), and no longer in use.
        unsafe {
            if !b.at.is_null() {
                self.device.unmap_memory(b.memory);
            }
            stamps::gone(b.buffer);
            self.device.destroy_buffer(b.buffer, None);
        }
        self.release(b.memory);
    }

    /// Fills a new mapped buffer, `bytes` large.
    pub(super) fn write(&self, b: &Buffer, bytes: &[u8]) -> Result<(), vk::Result> {
        debug_assert!(b.size as usize >= bytes.len() && !b.at.is_null());
        // SAFETY: mapped, large enough, and the GPU has not been told of it.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.at.cast(), bytes.len()) };
        if b.coherent != 0 {
            return Ok(());
        }
        let range = vk::MappedMemoryRange::default()
            .memory(b.memory)
            .size(vk::WHOLE_SIZE);
        // SAFETY: the buffer is live and mapped.
        unsafe { self.device.flush_mapped_memory_ranges(&[range]) }
    }

    /// Makes what the GPU wrote in a mapped buffer readable.
    pub(super) fn read_back(&self, b: &Buffer) -> Result<(), vk::Result> {
        if b.coherent != 0 {
            return Ok(());
        }
        let range = vk::MappedMemoryRange::default()
            .memory(b.memory)
            .size(vk::WHOLE_SIZE);
        // SAFETY: the buffer is live and mapped.
        unsafe { self.device.invalidate_mapped_memory_ranges(&[range]) }
    }

    /// Once a presented frame. `shadows`: the shadow maps made at their own scale so far, and the
    /// ones put back to the scene's.
    pub(super) fn frame(&self, now: u64, shadows: [u64; 2]) {
        let gone = self.parked().age(now);
        for im in gone {
            self.destroy_image(im);
        }
        let mut watch = self.watch.lock().unwrap_or_else(PoisonError::into_inner);
        watch.0.frame(now);
        if now.saturating_sub(watch.1) < 60_000_000 {
            return;
        }
        watch.1 = now;
        drop(watch);
        let card = budget::in_use().map_or_else(String::new, |u| {
            format!("{} MB used of {} MB budget, ", u.used, u.budget)
        });
        let pool = self.pool.stats();
        let parked = self.parked();
        let (kept, bytes) = parked.held();
        eprintln!(
            "[RSX vulkan] memory: {card}{} pool blocks of {} MB with {} MB in {} images, {} allocations alive; render targets recycled {} of {} released, {kept} waiting ({} MB); shadow maps at their own scale {} made, {} back to the scene's",
            pool.blocks,
            pool::BLOCK >> 20,
            pool.live >> 20,
            pool.pieces,
            self.alive.load(Relaxed),
            parked.taken,
            parked.released,
            bytes >> 20,
            shadows[0],
            shadows[1]
        );
    }
}

/// Says which call failed.
fn said(call: &'static str) -> impl Fn(&vk::Result) {
    move |e| eprintln!("[RSX vulkan] {call} failed ({e})")
}

/// `void rsx_vk_pool_stats(u64* live, u64* cap, unsigned* blocks)`, for a game's log: the image pool's bytes in use,
/// its blocks' total and their count. Blocks that keep being added while `live` stays well below the total mean
/// pieces scattered over them.
///
/// # Safety
/// Each is writable or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vk_pool_stats(live: *mut u64, cap: *mut u64, blocks: *mut c_uint) {
    let s = memory().map_or_else(Default::default, |m| m.pool.stats());
    // SAFETY: the caller's contract.
    unsafe {
        if let Some(live) = live.as_mut() {
            *live = s.live;
        }
        if let Some(cap) = cap.as_mut() {
            *cap = s.blocks as u64 * pool::BLOCK;
        }
        if let Some(blocks) = blocks.as_mut() {
            *blocks = s.blocks as c_uint;
        }
    }
}
