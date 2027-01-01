//! A draw's render pass, from what it draws into: which clears it makes, and whether it needs its depth
//! and stencil at all.

use super::Engine;
use super::clears::Clear;
use super::open::pixels;
use super::passes::Pass;
use crate::rsx::ffi::{rsx_gpu_clear, rsx_gpu_op};
use crate::rsx::vulkan::batches::{barrier, timed_pass};
use crate::rsx::vulkan::pipelines;
use ash::vk::{self, ImageAspectFlags as Aspects};

pub(super) const COLOURS: usize = pipelines::TARGETS;

/// What the next draw draws into.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct Next {
    /// Colours, 1 to 4.
    pub targets: u32,
    /// Their format: 0 RGBA8, 1 half floats.
    pub floats: u32,
    /// The colours are left undefined: a shadow map's.
    pub depth_only: u32,
    /// The depth is the scratch one because the draw ignores depth, not for want of its own.
    pub depth_free: u32,
    /// The colours' engine objects, then the depth's, 0 for the scratch one.
    pub objects: [u32; COLOURS + 1],
}

impl Next {
    /// The targets the pass writes, and their places.
    pub fn written(&self) -> impl Iterator<Item = (usize, u32)> + use<> {
        let depth = (self.targets as usize).min(COLOURS);
        let from = if self.depth_only != 0 { depth } else { 0 };
        let objects = self.objects;
        (from..=depth)
            .map(move |i| (i, objects[i]))
            .filter(|&(_, o)| o != 0)
    }

    fn depth(&self) -> u32 {
        self.objects[(self.targets as usize).min(COLOURS)]
    }
}

/// Sets of colour targets whose draws that ignore depth stay on the set's own depth.
///
/// Draws that ignore depth open a pass on the scratch depth. When the next pass is the same colours with
/// their depth (a sky, then the scene), the colour is stored and loaded again in between. Such a set is
/// remembered here. A stale entry (a handle used again) only gives up the pass without depth for it.
pub struct Splits {
    sets: [u32; 64],
    /// The last pass's colours, when it was without depth; or 0.
    last: u32,
}

impl Default for Splits {
    fn default() -> Self {
        Self {
            sets: [0; 64],
            last: 0,
        }
    }
}

impl Splits {
    fn key(colours: &[u32]) -> u32 {
        let start = (colours.len() as u32 + 1).wrapping_mul(0x9E37_79B1);
        let mix = |k: u32, &c: &u32| (k ^ c).wrapping_mul(0x85EB_CA6B);
        colours.iter().fold(start, mix) | 1
    }

    pub fn has(&self, colours: &[u32]) -> bool {
        let key = Self::key(colours);
        self.sets[key as usize % self.sets.len()] == key
    }

    /// At each pass's start.
    pub fn learn(&mut self, next: &Next) {
        let colours = &next.objects[..(next.targets as usize).min(COLOURS)];
        let key = if next.depth_only != 0 {
            0
        } else {
            Self::key(colours)
        };
        let free = next.depth_free != 0;
        if self.last != 0 && !free && next.depth() != 0 && key == self.last {
            self.sets[key as usize % self.sets.len()] = key;
        }
        self.last = if free { key } else { 0 };
    }
}

/// How a pass waits for what came before it. The next one's fragment work waits for everything the
/// previous ones wrote, and its vertex input and shading wait for transfers and host writes (uploaded
/// geometry), but not for the previous pass's fragment output, so on a tile-based GPU the next pass's
/// vertex work can overlap it. Vertex textures would need the full barrier, but draws whose vertex
/// program samples one are never drawn.
///
/// Measured on an M1 Pro in Zolar Forest: 74 full barriers a frame, 46 of them here; with this, 49.0 to
/// 52.3 FPS. On by default on Apple, where it was measured, and on Android, whose tiling GPUs pay more
/// for a full barrier than Apple's. `RSX_PASS_BARRIER=narrow` or `full` says which.
pub fn narrow() -> bool {
    let set = std::env::var("RSX_PASS_BARRIER").ok();
    if cfg!(any(target_vendor = "apple", target_os = "android")) {
        set.as_deref() != Some("full")
    } else {
        set.as_deref() == Some("narrow")
    }
}

/// # Safety
/// `cmd` is being recorded, outside a render pass.
unsafe fn narrow_barrier(device: &ash::Device, cmd: vk::CommandBuffer) {
    use vk::{AccessFlags as A, PipelineStageFlags as S};
    let memory = |src, dst| {
        [vk::MemoryBarrier::default()
            .src_access_mask(src)
            .dst_access_mask(dst)]
    };
    let none = vk::DependencyFlags::empty();
    let fragment = S::EARLY_FRAGMENT_TESTS
        | S::FRAGMENT_SHADER
        | S::LATE_FRAGMENT_TESTS
        | S::COLOR_ATTACHMENT_OUTPUT
        | S::TRANSFER;
    let all = memory(A::MEMORY_WRITE, A::MEMORY_READ | A::MEMORY_WRITE);
    let vertex = S::VERTEX_INPUT | S::VERTEX_SHADER;
    let given = memory(
        A::TRANSFER_WRITE | A::HOST_WRITE,
        A::VERTEX_ATTRIBUTE_READ | A::INDEX_READ | A::UNIFORM_READ | A::SHADER_READ,
    );
    // SAFETY: the caller's contract.
    unsafe {
        device.cmd_pipeline_barrier(cmd, S::ALL_COMMANDS, fragment, none, &all, &[], &[]);
        let from = S::TRANSFER | S::HOST;
        device.cmd_pipeline_barrier(cmd, from, vertex, none, &given, &[], &[]);
    }
}

impl Engine {
    /// Records `clears` on their own, after everything before them.
    ///
    /// # Safety
    /// `cmd` is being recorded, outside a render pass, and the images are live.
    pub(super) unsafe fn clear(&self, cmd: vk::CommandBuffer, clears: &[Clear]) {
        if clears.is_empty() {
            return;
        }
        let d = &self.device;
        // SAFETY: the caller's contract.
        unsafe { barrier(d, cmd) };
        for c in clears {
            let layout = vk::ImageLayout::GENERAL;
            let range = vk::ImageSubresourceRange {
                aspect_mask: c.aspects,
                level_count: 1,
                layer_count: 1,
                ..Default::default()
            };
            let value = c.value.vulkan(c.aspects);
            // SAFETY: the caller's contract, and the value is of the aspects' kind.
            unsafe {
                if c.aspects.contains(Aspects::COLOR) {
                    let image = c.target.image;
                    d.cmd_clear_color_image(cmd, image, layout, &value.color, &[range]);
                } else {
                    let (image, value) = (c.target.image, &value.depth_stencil);
                    d.cmd_clear_depth_stencil_image(cmd, image, layout, value, &[range]);
                }
            }
            if self.timed {
                rsx_gpu_op(1, 0);
                rsx_gpu_clear(2, pixels(c.target.size));
            }
            self.say(c, "on its own");
        }
    }

    fn say(&self, c: &Clear, how: &str) {
        if self.trace.on {
            let ([w, h], object) = (c.target.size, c.target.object);
            eprintln!("[pass-trace] clear #{object} {w}x{h} {how}");
        }
    }

    /// Whether the pass open on `next`'s targets, `size` large, can go on for the draw. The clears that
    /// wait for them are made in it.
    ///
    /// # Safety
    /// `cmd` is being recorded, inside that pass.
    pub(super) unsafe fn goes_on(
        &mut self,
        cmd: vk::CommandBuffer,
        next: &Next,
        size: [u32; 2],
    ) -> bool {
        // One that left the stencil alone ends before a draw that uses it.
        let depth = next.depth();
        if self.stencil_left && depth != 0 && self.clears.stencil_used(depth) {
            return false;
        }
        if !self.clears.any(None) {
            return true;
        }
        let Some(clears) = self.clears.in_pass(next, size) else {
            return false;
        };
        if clears.is_empty() {
            return true;
        }
        let attachment = |&(i, c): &(u32, Clear)| vk::ClearAttachment {
            aspect_mask: c.aspects,
            color_attachment: i,
            clear_value: c.value.vulkan(c.aspects),
        };
        let all: Vec<_> = clears.iter().map(attachment).collect();
        // Drivers make it a draw, whose pixels are none of the game's.
        self.shut_query();
        let rect = vk::ClearRect {
            rect: area(size),
            base_array_layer: 0,
            layer_count: 1,
        };
        // SAFETY: the caller's contract.
        unsafe { self.device.cmd_clear_attachments(cmd, &all, &[rect]) };
        for (_, c) in &clears {
            if self.timed {
                rsx_gpu_clear(1, pixels(size));
            }
            self.say(c, "in the open pass");
        }
        true
    }

    /// Begins a pass in `framebuffer` for `next`'s targets, `size` large. What it clears:
    /// `clears::Taken::mask`'s bits.
    ///
    /// # Safety
    /// `cmd` is being recorded, outside a render pass, and `framebuffer` goes with the targets.
    pub(super) unsafe fn begin(
        &mut self,
        cmd: vk::CommandBuffer,
        next: &Next,
        framebuffer: vk::Framebuffer,
        size: [u32; 2],
    ) -> u32 {
        let (mut taken, alone) = self.clears.for_pass(next, size);
        // SAFETY: the caller's contract.
        unsafe {
            self.settle_visible(cmd);
            self.clear(cmd, &alone);
        }
        let depth = next.depth();
        // On the scratch depth for a draw that ignores depth: cleared as the pass begins, not stored. A
        // draw that tests depth there, for want of one of its size, keeps what earlier passes left.
        let free = next.depth_only == 0 && depth == 0 && next.depth_free != 0;
        if free {
            taken.values[(next.targets as usize).min(COLOURS)] = vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            };
        }
        let left = depth != 0 && taken.mask & 32 == 0 && !self.clears.stencil_used(depth);
        let of = |clear| Pass {
            targets: next.targets,
            floats: next.floats,
            depth_only: next.depth_only,
            clear,
        };
        let free = if free { 64 } else { 0 };
        let mut pass = of(taken.mask | free | if left { 128 } else { 0 });
        let mut made = self.pass(pass);
        self.stencil_left = left && made != vk::RenderPass::null();
        if made == vk::RenderPass::null() {
            // It can't be made: the clears go on their own, and the plain one is there, since the
            // framebuffer is made for it.
            let alone: Vec<_> = next
                .written()
                .flat_map(|(_, o)| self.clears.alone(Some(o)))
                .collect();
            // SAFETY: the caller's contract.
            unsafe { self.clear(cmd, &alone) };
            taken.mask = 0;
            pass = of(0);
            made = self.pass(pass);
        }
        for _ in 0..self.clears.took(next, size) {
            if self.timed {
                rsx_gpu_clear(0, pixels(size));
            }
        }
        let info = vk::RenderPassBeginInfo::default()
            .render_pass(made)
            .framebuffer(framebuffer)
            .render_area(area(size))
            .clear_values(&taken.values[..=(next.targets as usize).min(COLOURS)]);
        // SAFETY: the caller's contract.
        unsafe {
            if self.narrow {
                narrow_barrier(&self.device, cmd);
            } else {
                barrier(&self.device, cmd);
            }
            if self.timed {
                count(pass, pixels(size));
                timed_pass(cmd, size);
            }
            self.device
                .cmd_begin_render_pass(cmd, &info, vk::SubpassContents::INLINE);
        }
        self.splits.learn(next);
        for (_, o) in next.written() {
            self.clears.drawn(o, size);
        }
        taken.mask | if pass.clear & 64 != 0 { 16 } else { 0 }
    }
}

fn area(size: [u32; 2]) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: vk::Extent2D {
            width: size[0],
            height: size[1],
        },
    }
}

/// For the stats: a pass over `pixels`, and the targets it loads, clears and stores.
fn count(pass: Pass, pixels: u64) {
    let has = |bit| pass.clear & bit != 0;
    let colours = if pass.depth_only != 0 {
        0
    } else {
        pass.targets
    };
    let cleared = (pass.clear & ((1 << colours) - 1)).count_ones();
    let (scratch, depth, stencil, left) = (has(64), has(16), has(32), has(128));
    let depth_loads = !scratch && (!depth || !(stencil || left));
    let loads = colours - cleared + u32::from(depth_loads);
    let clears = cleared + u32::from(scratch || depth || stencil);
    let stores = colours + u32::from(!scratch);
    rsx_gpu_op(0, pixels);
    for (kind, n) in [(4, loads), (5, clears), (6, stores)] {
        for _ in 0..n {
            rsx_gpu_op(kind, pixels);
        }
    }
}
