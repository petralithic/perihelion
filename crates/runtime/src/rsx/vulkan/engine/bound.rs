//! What the engine has bound for its next draw, and the draw.

use super::begin::Next;
use super::lists::Kept;
use crate::rsx::be_proxy::backend::{MAX_TEXTURES, SamplerDesc};
use ash::vk;

/// The vertex constant block: 512 constants, then the viewport transform.
pub const BLOCK: usize = CONSTANTS + TRANSFORM;
pub const CONSTANTS: usize = 512 * 16;
pub const TRANSFORM: usize = 2 * 16;

/// The units in `mask`, from the lowest.
pub(super) fn units(mask: u32) -> impl Iterator<Item = usize> {
    let mut left = mask & ((1 << MAX_TEXTURES) - 1);
    std::iter::from_fn(move || {
        let unit = left.trailing_zeros() as usize;
        left &= left.wrapping_sub(1);
        (unit < MAX_TEXTURES).then_some(unit)
    })
}

/// What is bound for the next draw.
#[derive(Default)]
#[repr(C)]
pub struct Bindings {
    /// The constant blocks. The vertex one is the engine's own, which stays as it is until it is bound
    /// again: copying its 7.5 KB at each bind as well was most of a draw.
    pub(super) vertex: *const u8,
    pub(super) pixel: *const u8,
    /// 0 for none.
    pub(super) vertex_bytes: u32,
    pub(super) pixel_bytes: u32,
    /// Bound since the last draw.
    pub(super) vertex_new: u32,
    pub(super) pixel_new: u32,
    pub(super) textures_new: u32,
    /// The units bound.
    pub(super) units: u32,
    pub(super) textures: [u32; MAX_TEXTURES],
    pub(super) samplers: [SamplerDesc; MAX_TEXTURES],
    /// In the guest's pixels; one with no area is the whole target.
    pub(super) viewport: [f32; 4],
    pub(super) scissor: [u32; 4],
    pub(super) has_viewport: u32,
    pub(super) has_scissor: u32,
    pub(super) stencil: u32,
    /// The game's half-resolution particles: shaded once for 2x2 pixels.
    pub(super) half_rate: u32,
    /// Depth units, and the factor of the slope.
    pub(super) bias: [f32; 2],
    pub(super) blend: [f32; 4],
    /// The pipeline blends with it.
    pub(super) blends: u32,
    /// The viewport's, in the target's pixels.
    pub(super) jitter: [f32; 2],
    /// The engine's own `Inputs::bound`, as the last draw had them.
    pub(super) inputs: [u32; 7],
    /// Another whenever an engine object's image or view is another.
    pub(super) objects: u32,
    /// Something else was bound in the command buffer since the last draw.
    pub(super) foreign: u32,
}
const _: () = assert!(size_of::<Bindings>() == 544);

/// A slice of what C gives, None when there is none.
///
/// # Safety
/// `at` is null or readable for `bytes`, which stay as they are while the slice lives.
unsafe fn given<'a>(at: *const u8, bytes: usize) -> Option<&'a [u8]> {
    // SAFETY: the caller's contract.
    (!at.is_null() && bytes != 0).then(|| unsafe { std::slice::from_raw_parts(at, bytes) })
}

impl Bindings {
    /// # Safety
    /// The vertex block is readable.
    pub(super) unsafe fn vertex_block(&self) -> Option<&[u8]> {
        // SAFETY: the caller's contract.
        unsafe { given(self.vertex, self.vertex_bytes as usize) }
    }

    /// # Safety
    /// The pixel block is readable.
    pub(super) unsafe fn pixel_block(&self) -> Option<&[u8]> {
        // SAFETY: the caller's contract.
        unsafe { given(self.pixel, self.pixel_bytes as usize) }
    }

    /// The viewport, unless it is the whole target.
    pub(super) fn viewport(&self) -> Option<[f32; 4]> {
        let v = self.viewport;
        (self.has_viewport != 0 && v[2] > 0.0 && v[3] > 0.0).then_some(v)
    }

    /// Whether a draw reaches all of a target of `size` pixels, `scale` of them a guest pixel.
    pub(super) fn covers(&self, size: [u32; 2], scale: [f32; 2]) -> bool {
        let viewport = self.viewport().is_none_or(|v| {
            (0..2).all(|i| {
                let from = v[i] * scale[i];
                let to = v[i + 2].mul_add(scale[i], from);
                from <= 0.5 && to >= size[i] as f32 - 0.5
            })
        });
        viewport && Dynamic::of(self, size, scale).scissor == [0, 0, size[0], size[1]]
    }

    /// A draw has taken what was new.
    pub(super) const fn taken(&mut self) {
        self.vertex_new = 0;
        self.pixel_new = 0;
        self.textures_new = 0;
        self.foreign = 0;
    }
}

/// A draw to record.
#[derive(Default)]
#[repr(C)]
pub struct Draw {
    pub(super) pipeline: vk::Pipeline,
    pub(super) vertices: *const u8,
    pub(super) vertex_bytes: u64,
    pub(super) indices: *const u8,
    /// The pieces of the mesh's indices to draw, each from where and how many; null for all.
    pub(super) ranges: *const [u32; 2],
    /// Last frame's constants, for a pipeline that writes the draw's motion; or null.
    pub(super) before: *const u8,
    /// Another descriptor set and push constants for the ray tracer's pipelines; or 0 and null.
    pub(super) second: vk::DescriptorSet,
    pub(super) push: *const u8,
    /// The programs' hashes, for the pass timers.
    pub(super) programs: [u64; 2],
    /// The target's, in its own pixels, and how many of them a guest pixel is.
    pub(super) size: [u32; 2],
    pub(super) scale: [f32; 2],
    pub(super) index_count: u32,
    pub(super) vertex_count: u32,
    /// A mesh on the GPU instead of the vertices, and unless `own_indices` instead of the indices too.
    pub(super) mesh: u32,
    pub(super) own_indices: u32,
    /// The base vertex, with `own_indices`.
    pub(super) base: i32,
    /// The indices are the guest's: 16 bits, big-endian.
    pub(super) guest_indices: u32,
    pub(super) range_count: u32,
    /// The vertex program reads its block with the transform first, and this many bytes of it; or 0.
    pub(super) reordered: u32,
    pub(super) before_bytes: u32,
    pub(super) push_bytes: u32,
    /// A vertex's bytes, 0 for a draw whose vertices are bound where they start.
    pub(super) stride: u32,
    /// `indices` are of a list that is kept: 16 bits, in the host's order.
    pub(super) kept: Option<Kept>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Indices {
    None,
    Mesh,
    /// The draw's own, of this many bytes.
    Own(u64),
    /// In a list's page.
    Kept,
}

impl Draw {
    pub(super) fn indices(&self) -> Indices {
        let short = self.guest_indices != 0 || self.kept.is_some();
        let each = if short { 2 } else { 4 };
        match () {
            () if self.index_count == 0 => Indices::None,
            () if self.mesh != 0 && self.own_indices == 0 => Indices::Mesh,
            () if self.kept.is_some_and(|k| k.buffer != vk::Buffer::null()) => Indices::Kept,
            () if self.indices.is_null() => Indices::None,
            () => Indices::Own(u64::from(self.index_count) * each),
        }
    }

    /// # Safety
    /// The draw's last constants are readable.
    pub(super) unsafe fn before(&self) -> Option<&[u8]> {
        // One with none of them still wants room for them, as zeros.
        (!self.before.is_null()).then(|| {
            let bytes = (self.before_bytes as usize).min(CONSTANTS);
            // SAFETY: the caller's contract.
            unsafe { std::slice::from_raw_parts(self.before, bytes) }
        })
    }
}

/// What the bindings are images of, stand-ins where nothing is bound.
#[derive(Default)]
pub struct Views {
    /// Null for a unit without one, whose stand-ins are `nothing` and `sampler`.
    pub(super) textures: [vk::ImageView; MAX_TEXTURES],
    pub(super) nothing: vk::ImageView,
    pub(super) nothing_cube: vk::ImageView,
    pub(super) sampler: vk::Sampler,
    /// The frame's depth and colour, the two kept textures, and last frame's picture.
    pub(super) inputs: [vk::ImageView; 5],
    /// Stored to: next frame's picture, and the highlights.
    pub(super) stored: [vk::ImageView; 2],
    /// The first unit's normal map, roughness and metal, and light given off.
    pub(super) maps: [vk::ImageView; 3],
    /// The units with a view, and those whose texture is a cube.
    pub(super) used: u32,
    pub(super) cubes: u32,
}

/// A draw's targets, and a framebuffer of them.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Into {
    pub(super) framebuffer: vk::Framebuffer,
    pub(super) next: Next,
}
const _: () = assert!(size_of::<Into>() == 48);

/// What an engine draws with.
#[derive(Clone, Copy)]
pub struct With {
    /// Null without variable shading rates.
    pub shading_rate: Option<vk::PFN_vkCmdSetFragmentShadingRateKHR>,
    /// The GPU's largest image's height.
    pub tallest: u32,
    /// The GPU has these texture formats.
    pub bc: u32,
    pub astc: u32,
    /// Pixel programs can store.
    pub stores: u32,
    /// The most the GPU's samplers have, under 2 for none.
    pub anisotropy: f32,
}

/// The state set apart from the pipeline.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dynamic {
    /// From where, and how large.
    pub viewport: [f32; 4],
    pub scissor: [u32; 4],
    pub stencil: u32,
    pub half_rate: bool,
    pub bias: [f32; 2],
}

impl Dynamic {
    /// For a target of `size` pixels, `scale` of them a guest pixel.
    pub(super) fn of(b: &Bindings, size: [u32; 2], scale: [f32; 2]) -> Self {
        let mut viewport = [0.0, 0.0, size[0] as f32, size[1] as f32];
        if let Some(v) = b.viewport() {
            viewport = std::array::from_fn(|i| v[i] * scale[i % 2]);
        }
        let mut scissor = [0, 0, size[0], size[1]];
        if b.has_scissor != 0 {
            // Within the target: Vulkan takes no other.
            let edge = |at: u32, i: usize| pixels(at, scale[i]).min(size[i]);
            for i in 0..2 {
                let from = edge(b.scissor[i], i);
                let to = edge(b.scissor[i].wrapping_add(b.scissor[i + 2]), i);
                (scissor[i], scissor[i + 2]) = (from, to.saturating_sub(from));
            }
        }
        Self {
            viewport: [
                viewport[0] + b.jitter[0],
                viewport[1] + b.jitter[1],
                viewport[2],
                viewport[3],
            ],
            scissor,
            stencil: b.stencil & 0xFF,
            half_rate: b.half_rate != 0,
            // GL's polygon offset is Vulkan's depth bias, units of the smallest step and all. The slope is
            // a pixel's, though, and each of N on a side spans 1/N of the depth the guest's did.
            bias: [b.bias[0], b.bias[1] * scale[0].max(scale[1])],
        }
    }
}

fn pixels(guest: u32, scale: f32) -> u32 {
    if scale.to_bits() == 1.0f32.to_bits() {
        guest
    } else {
        (guest as f32 * scale + 0.5) as u32
    }
}
