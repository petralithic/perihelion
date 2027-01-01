//! Records a draw. Its data goes in the batch's arena, its render pass stays open for the next one into
//! the same targets, and what the draw before it left bound is not bound again: all of it for every draw
//! was about 15% of the drawing thread in Zolar Forest.

use super::Engine;
use super::bound::{
    BLOCK, Bindings, CONSTANTS, Draw, Dynamic, Indices, Into, TRANSFORM, Views, units,
};
use super::inputs::at;
use super::objects::Kind;
use super::sets;
use crate::rsx::be_proxy::backend::MAX_TEXTURES;
use crate::rsx::index::swap16;
use crate::rsx::vulkan::batches::{self, Room, recording};
use crate::rsx::vulkan::geometry;
use ash::vk;

/// Where the last draw's data is, for the next one in the batch.
#[derive(Default)]
struct Last {
    /// The batch; 0 for none.
    epoch: u32,
    objects: u32,
    set: vk::DescriptorSet,
    offsets: [u64; 2],
    /// The blocks' bytes as the descriptor set has them.
    rooms: [u32; 2],
    /// How much of the vertex block is there with the transform first; 0 for all of it, as given.
    reordered: u32,
}

/// What the command buffer has bound.
#[derive(Default)]
struct Bound {
    /// The batch; 0 for nothing.
    epoch: u32,
    pipeline: vk::Pipeline,
    set: vk::DescriptorSet,
    offsets: [u64; 2],
    state: Option<Dynamic>,
    blend: [f32; 4],
    vertices: (vk::Buffer, u64),
    /// Bound whole: a draw's own begin at its first index, so that most draws bind none.
    indices: (vk::Buffer, vk::IndexType),
}

#[derive(Default)]
pub struct Draws {
    last: Last,
    bound: Bound,
    /// Said once each.
    said_order: bool,
    said_room: bool,
}

/// A draw's data, in the open batch.
struct Placed {
    vertices: (vk::Buffer, u64),
    /// With the number of the first in the buffer.
    indices: Option<(vk::Buffer, u32, vk::IndexType)>,
    set: vk::DescriptorSet,
    /// The set is the last draw's.
    same_set: bool,
    offsets: [u64; 2],
    /// The first vertex in the buffer as it is bound.
    first: u32,
}

/// Where to bind vertices `stride` apart that start at `at`, and the first one's number there: as near the
/// buffer's start as they allow, so that draws from the same buffer mostly share a binding.
pub(super) fn bind_at(at: u64, stride: u32) -> (u64, u32) {
    match (u32::try_from(at), stride) {
        (Ok(at), 1..) if at < 1 << 31 => (u64::from(at % stride), at / stride),
        _ => (at, 0),
    }
}

/// The vertex block as its program reads it: the first `reordered` bytes with the transform before the
/// constants, or for 0 as `given`. A program that reads it so gets zeros for a block that isn't whole.
/// `before` goes after a block's room.
pub(super) fn vertex_block(
    to: &mut [u8],
    given: Option<&[u8]>,
    reordered: usize,
    before: Option<&[u8]>,
) {
    let (to, was) = if before.is_some() {
        to.split_at_mut(BLOCK)
    } else {
        (to, &mut [][..])
    };
    match given {
        Some(g) if reordered != 0 && g.len() == BLOCK => {
            let (constants, transform) = g.split_at(CONSTANTS);
            let (first, rest) = to[..reordered].split_at_mut(TRANSFORM);
            first.copy_from_slice(transform);
            rest.copy_from_slice(&constants[..rest.len()]);
        }
        Some(g) if reordered == 0 => to[..g.len()].copy_from_slice(g),
        _ => to.fill(0),
    }
    if let Some(before) = before {
        let (there, not) = was.split_at_mut(before.len());
        there.copy_from_slice(before);
        not.fill(0);
    }
}

/// `view`, or `none` for null.
fn or(view: vk::ImageView, none: vk::ImageView) -> vk::ImageView {
    if view == vk::ImageView::null() {
        none
    } else {
        view
    }
}

impl Engine {
    /// The view object `n` is sampled through, null for none and for a depth: that has a texture to read it.
    pub(super) fn sampled_view(&self, n: u32) -> vk::ImageView {
        let o = self.objects.at(n);
        match o.kind {
            Kind::Texture | Kind::Colour | Kind::View => o.image.view,
            Kind::Free | Kind::Depth => vk::ImageView::null(),
        }
    }

    fn views(&self, b: &Bindings) -> Views {
        let none = &self.layout.nothing;
        let texture = |n| {
            let o = self.objects.at(n);
            (o.kind == Kind::Texture).then_some(o)
        };
        let view = |n, none| or(self.sampled_view(n), none);
        let first = if b.units & 1 == 0 { 0 } else { b.textures[0] };
        let maps = texture(first).map_or([0; 3], |t| t.maps);
        let bound = &b.inputs;
        let mut textures = [vk::ImageView::null(); MAX_TEXTURES];
        let (mut used, mut cubes) = (0, 0);
        for i in units(b.units) {
            let o = self.objects.at(b.textures[i]);
            if matches!(o.kind, Kind::Texture | Kind::Colour | Kind::View) {
                textures[i] = o.image.view;
                used |= u32::from(o.image.view != vk::ImageView::null()) << i;
                cubes |= u32::from(o.kind == Kind::Texture && o.cube != 0) << i;
            }
        }
        Views {
            textures,
            nothing: none.texture,
            nothing_cube: none.cube,
            sampler: none.sampler,
            inputs: std::array::from_fn(|i| view(bound[i], none.input)),
            // A stored image wants its own view, without any other order of channels.
            stored: [bound[at::NEXT], bound[at::HIGHLIGHTS]]
                .map(|n| texture(n).map_or(none.stored, |t| or(t.image.view, none.stored))),
            maps: maps.map(|n| view(n, none.map)),
            used,
            cubes,
        }
    }

    /// `RSX_VK_SAMPLER_LOG=1`: `new`'s samplers are the first of their state.
    fn say_samplers(&self, b: &Bindings, new: u32) {
        for i in units(new) {
            let (d, o) = (&b.samplers[i], self.objects.at(b.textures[i]));
            let [w, h] = o.guest_size();
            eprintln!(
                "[RSX vulkan] new sampler state: unit {i} min {} mag {} mip {}/{} wrap {},{},{} lod \
                 {:.2}-{:.2} border {:08X} | {:?} {w}x{h} fmt {} rsx_fmt 0x{:X}",
                d.min_linear,
                d.mag_linear,
                d.mip_present,
                d.mip_linear,
                d.wrap_s,
                d.wrap_t,
                d.wrap_r,
                d.min_lod,
                d.max_lod,
                d.border,
                o.kind,
                o.format.as_raw(),
                o.rsx_format
            );
        }
    }

    /// The open batch's descriptor set for these bindings, and blocks of `rooms` bytes. None when its pool
    /// is empty.
    ///
    /// # Safety
    /// What is bound is live.
    pub(super) unsafe fn set(
        &mut self,
        b: &Bindings,
        rooms: [u32; 2],
    ) -> Option<vk::DescriptorSet> {
        let now = recording()?;
        let v = self.views(b);
        let states = (&b.samplers, self.samplers.times);
        let contents = sets::contents(rooms, &v, &self.stores, states);
        let place = match self.sets.find(contents, now.slot, now.filling) {
            Ok(set) => return Some(set),
            Err(place) => place,
        };
        let mut samplers = [vk::Sampler::null(); _];
        let device = &self.device;
        let first = self
            .samplers
            .of_units(&b.samplers, v.used, &mut samplers, |info| {
                // SAFETY: the device is live while the engine is.
                unsafe { device.create_sampler(info, None) }.ok()
            });
        if self.says_samplers {
            self.say_samplers(b, first);
        }
        // Making them can make room for more, and then those kept are of others.
        let whole = self.samplers.times == states.1
            && units(v.used).all(|i| samplers[i] != vk::Sampler::null());
        let layouts = [self.layout.set];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(now.sets)
            .set_layouts(&layouts);
        // SAFETY: the open batch's pool, which this thread alone uses, and a live layout.
        let made = unsafe { self.device.allocate_descriptor_sets(&info) };
        batches::set_taken(made.is_ok());
        let set = *made.ok()?.first()?;
        // SAFETY: a new set of the layout, and the caller's contract.
        unsafe {
            sets::write(
                &self.device,
                set,
                (now.arena, rooms),
                &v,
                &self.stores,
                &samplers,
                self.layout.cubes,
            );
        }
        if whole {
            self.sets.keep(now.slot, place, contents, set);
        }
        Some(set)
    }

    /// Puts the draw's data in the open batch, `mesh` being the mesh it names. None when something doesn't
    /// fit; what was taken by then is the caller's to give back.
    ///
    /// # Safety
    /// As for [`draw`].
    unsafe fn place(
        &mut self,
        b: &Bindings,
        d: &Draw,
        mesh: Option<geometry::At>,
    ) -> Option<Placed> {
        let now = recording()?;
        if b.foreign != 0 {
            self.draws.last.epoch = 0;
            self.draws.bound.epoch = 0;
        }
        let vertices = match mesh {
            Some(_) => None,
            // At a whole number of vertices from the arena's start.
            None => {
                // A multiple of the stride and of 16.
                let stride = u64::from(d.stride.max(1));
                let align = stride << (4 - stride.trailing_zeros().min(4));
                Some(Room::take(d.vertex_bytes, 0, align)?)
            }
        };
        let kind = d.indices();
        let indices = match kind {
            Indices::Own(bytes) => Some(Room::take(bytes, 0, 4)?),
            Indices::None | Indices::Mesh | Indices::Kept => None,
        };

        // SAFETY: the caller's contract.
        let (vertex, pixel, before) = unsafe { (b.vertex_block(), b.pixel_block(), d.before()) };
        let whole = vertex.is_some_and(|v| v.len() == BLOCK);
        // A program that reads the transform first can't be given the block in the other order.
        let reordered = match d.reordered {
            0 => 0,
            n if whole => n.clamp(TRANSFORM as u32, BLOCK as u32),
            _ => BLOCK as u32,
        };
        if reordered != 0 && !whole && !self.draws.said_order {
            self.draws.said_order = true;
            eprintln!(
                "[RSX vulkan] engine: a reordered vertex program with a {}-byte constant block; constants \
                 zeroed",
                b.vertex_bytes
            );
        }
        let rooms = [
            if before.is_some() {
                (BLOCK + CONSTANTS) as u32
            } else {
                vertex.map_or(16, |v| v.len() as u32)
            },
            pixel.map_or(16, |p| p.len() as u32),
        ];
        let last = &self.draws.last;
        let same = last.epoch == now.epoch;
        let keeps_vertex = same
            && before.is_none()
            && b.vertex_new == 0
            && last.rooms[0] == rooms[0]
            && if reordered == 0 {
                last.reordered == 0
            } else {
                last.reordered >= reordered
            };
        let keeps_pixel = same && b.pixel_new == 0 && last.rooms[1] == rooms[1];
        let keeps_set = same
            && b.textures_new == 0
            && last.set != vk::DescriptorSet::null()
            && last.rooms == rooms
            && last.objects == b.objects;
        let (mut offsets, set) = (last.offsets, last.set);
        let align = batches::alignment();
        let vertex_room = if keeps_vertex {
            None
        } else {
            // The descriptor spans the whole block whatever is copied, over bytes the program never reads:
            // they must exist.
            let bytes = if before.is_some() || reordered == 0 {
                rooms[0]
            } else {
                reordered
            };
            Some(Room::take(bytes.into(), rooms[0].into(), align)?)
        };
        let pixel_room = if keeps_pixel {
            None
        } else {
            Some(Room::take(rooms[1].into(), 0, align)?)
        };
        // SAFETY: the caller's contract.
        let set = if keeps_set {
            set
        } else {
            unsafe { self.set(b, rooms) }?
        };

        // Everything is there.
        let mut placed = Placed {
            vertices: mesh
                .as_ref()
                .map_or_else(Default::default, |m| (m.buffer, m.vertices)),
            indices: None,
            set,
            same_set: keeps_set,
            offsets,
            first: 0,
        };
        if let Some(mut to) = vertices {
            placed.vertices = (now.arena, to.at());
            let bytes = to.bytes();
            // SAFETY: the caller's contract.
            bytes.copy_from_slice(unsafe { std::slice::from_raw_parts(d.vertices, bytes.len()) });
        }
        if let Some(mut to) = indices {
            let at = to.at();
            let bytes = to.bytes();
            // SAFETY: the caller's contract.
            let from = unsafe { std::slice::from_raw_parts(d.indices, bytes.len()) };
            if d.guest_indices != 0 {
                swap16(bytes, from);
            } else {
                bytes.copy_from_slice(from);
            }
            let (each, ty) = if d.guest_indices != 0 || d.kept.is_some() {
                (2, vk::IndexType::UINT16)
            } else {
                (4, vk::IndexType::UINT32)
            };
            placed.indices = Some((now.arena, (at / each) as u32, ty));
        } else if let (Indices::Kept, Some(k)) = (kind, &d.kept) {
            self.lists.drawn(k, batches::number());
            placed.indices = Some((k.buffer, k.first, vk::IndexType::UINT16));
        } else if kind == Indices::Mesh
            && let Some(m) = mesh
        {
            placed.indices = Some((m.buffer, (m.indices / 4) as u32, vk::IndexType::UINT32));
        }
        let last = &mut self.draws.last;
        if let Some(mut to) = vertex_room {
            offsets[0] = to.at();
            vertex_block(to.bytes(), vertex, reordered as usize, before);
            last.reordered = reordered;
        }
        if let Some(mut to) = pixel_room {
            offsets[1] = to.at();
            match pixel {
                Some(p) => to.bytes().copy_from_slice(p),
                None => to.bytes().fill(0),
            }
        }
        placed.offsets = offsets;
        (placed.vertices.1, placed.first) = bind_at(placed.vertices.1, d.stride);
        *last = Last {
            epoch: now.epoch,
            objects: b.objects,
            set,
            offsets,
            rooms,
            reordered: last.reordered,
        };
        Some(placed)
    }

    /// Records the draw in the open batch, whose open pass is the draw's.
    ///
    /// # Safety
    /// As for [`draw`].
    unsafe fn record(&mut self, b: &Bindings, d: &Draw, p: &Placed) {
        let Some(now) = recording() else { return };
        self.visible.recorded += 1;
        let (device, cmd, layout) = (&self.device, now.cmd, self.layout.pipeline);
        let graphics = vk::PipelineBindPoint::GRAPHICS;
        let bound = &mut self.draws.bound;
        if bound.epoch != now.epoch {
            *bound = Bound {
                epoch: now.epoch,
                ..Bound::default()
            };
        }
        // SAFETY: the caller's contract, and everything placed is live while the batch is.
        unsafe {
            let rebound = bound.pipeline != d.pipeline;
            if rebound {
                bound.pipeline = d.pipeline;
                device.cmd_bind_pipeline(cmd, graphics, d.pipeline);
            }
            // A pipeline that doesn't blend with the constant undoes it.
            if b.blends != 0 && (rebound || bound.blend != b.blend) {
                bound.blend = b.blend;
                device.cmd_set_blend_constants(cmd, &b.blend);
            }
            let state = Dynamic::of(b, d.size, d.scale);
            if bound.state != Some(state) {
                let was = bound.state.replace(state);
                set_state(device, cmd, was, &state, self.with.shading_rate);
            }
            if bound.set != p.set || bound.offsets != p.offsets {
                (bound.set, bound.offsets) = (p.set, p.offsets);
                let offsets = p.offsets.map(|o| o as u32);
                device.cmd_bind_descriptor_sets(cmd, graphics, layout, 0, &[p.set], &offsets);
            }
            if d.second != vk::DescriptorSet::null() {
                device.cmd_bind_descriptor_sets(cmd, graphics, layout, 1, &[d.second], &[]);
                let both = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
                let push = std::slice::from_raw_parts(d.push, d.push_bytes as usize);
                device.cmd_push_constants(cmd, layout, both, 0, push);
            }
            if bound.vertices != p.vertices {
                bound.vertices = p.vertices;
                device.cmd_bind_vertex_buffers(cmd, 0, &[p.vertices.0], &[p.vertices.1]);
            }
            if let Some((buffer, _, ty)) = p.indices
                && bound.indices != (buffer, ty)
            {
                bound.indices = (buffer, ty);
                device.cmd_bind_index_buffer(cmd, buffer, 0, ty);
            }
            let timed = || {
                if self.timed {
                    batches::timed_draw(cmd, d.programs);
                }
            };
            let Some((_, begin, _)) = p.indices else {
                timed();
                match self.visible.waits(1) {
                    Some(w) => {
                        self.visible.fill(w, 0, d.vertex_count, [p.first, 0, 0]);
                        let (draws, at) = w.at(0);
                        device.cmd_draw_indirect(cmd, draws, at, 1, 0);
                    }
                    None => device.cmd_draw(cmd, d.vertex_count, 1, p.first, 0),
                }
                return;
            };
            let first = p.first.cast_signed();
            if d.own_indices == 0 && d.mesh != 0 && !d.ranges.is_null() {
                let waits = self.visible.waits(d.range_count);
                let ranges = std::slice::from_raw_parts(d.ranges, d.range_count as usize);
                for (piece, &[from, count]) in (0..).zip(ranges) {
                    timed();
                    let Some(w) = waits else {
                        device.cmd_draw_indexed(cmd, count, 1, begin + from, first, 0);
                        continue;
                    };
                    self.visible
                        .fill(w, piece, count, [begin + from, p.first, 0]);
                    let (draws, at) = w.at(piece);
                    device.cmd_draw_indexed_indirect(cmd, draws, at, 1, 0);
                }
            } else {
                timed();
                let base = first + if d.own_indices != 0 { d.base } else { 0 };
                match self.visible.waits(1) {
                    Some(w) => {
                        let rest = [begin, base.cast_unsigned(), 0];
                        self.visible.fill(w, 0, d.index_count, rest);
                        let (draws, at) = w.at(0);
                        device.cmd_draw_indexed_indirect(cmd, draws, at, 1, 0);
                    }
                    None => device.cmd_draw_indexed(cmd, d.index_count, 1, begin, base, 0),
                }
            }
        }
    }
}

/// Sets what isn't as it `was`; all of it for None.
///
/// # Safety
/// `cmd` is being recorded.
unsafe fn set_state(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    was: Option<Dynamic>,
    s: &Dynamic,
    shading_rate: Option<vk::PFN_vkCmdSetFragmentShadingRateKHR>,
) {
    let [x, y, width, height] = s.viewport;
    let viewport = vk::Viewport {
        x,
        y,
        width,
        height,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let [x, y, width, height] = s.scissor;
    let scissor = vk::Rect2D {
        offset: vk::Offset2D {
            x: x as i32,
            y: y as i32,
        },
        extent: vk::Extent2D { width, height },
    };
    // SAFETY: the caller's contract.
    unsafe {
        if was.is_none_or(|w| w.viewport != s.viewport) {
            device.cmd_set_viewport(cmd, 0, &[viewport]);
        }
        if was.is_none_or(|w| w.scissor != s.scissor) {
            device.cmd_set_scissor(cmd, 0, &[scissor]);
        }
        if was.is_none_or(|w| w.stencil != s.stencil) {
            let both = vk::StencilFaceFlags::FRONT_AND_BACK;
            device.cmd_set_stencil_reference(cmd, both, s.stencil);
        }
        if let Some(set) = shading_rate
            && was.is_none_or(|w| w.half_rate != s.half_rate)
        {
            let n = if s.half_rate { 2 } else { 1 };
            let rate = vk::Extent2D {
                width: n,
                height: n,
            };
            set(
                cmd,
                &raw const rate,
                &[vk::FragmentShadingRateCombinerOpKHR::KEEP; 2],
            );
        }
        if was.is_none_or(|w| w.bias != s.bias) {
            device.cmd_set_depth_bias(cmd, s.bias[0], 0.0, s.bias[1]);
        }
    }
}

/// Records `d` with `b` bound, into `into`, in the open batch or, when that is full, the next one.
///
/// # Safety
/// What `b` and `d` point to is readable, their objects live, `d`'s pipeline one for its pass, and `into`'s
/// framebuffer its targets', `d`'s size at least.
pub(super) unsafe fn draw(e: &mut Engine, b: &mut Bindings, d: &Draw, into: &Into) {
    e.about_to_draw(into.framebuffer, d.size);
    b.objects = e.objects.generation;
    if b.inputs != e.inputs.bound {
        b.inputs = e.inputs.bound;
        b.textures_new = 1;
    }
    for attempt in 0..2 {
        if !batches::open() {
            return;
        }
        let mesh = match d.mesh {
            0 => None,
            m => match geometry::whereabouts(m) {
                None => return,
                found => found,
            },
        };
        let used = batches::used();
        // SAFETY: the caller's contract.
        if let Some(placed) = unsafe { e.place(b, d, mesh) } {
            b.taken();
            // The last draw's set is of the same textures, which are the batch's already.
            if !placed.same_set {
                e.sampled(b);
            }
            // SAFETY: the caller's contract.
            unsafe {
                e.enter(into.framebuffer, d.size, &into.next);
                e.open_query();
                e.record(b, d, &placed);
            }
            return;
        }
        // The arena or the pool is full: this batch goes to the GPU, and the draw into the next one.
        batches::rewind(used);
        // SAFETY: there are no semaphores.
        if attempt == 0 && unsafe { e.submit(false, vk::Semaphore::null(), vk::Semaphore::null()) }
        {
            continue;
        }
        if !std::mem::replace(&mut e.draws.said_room, true) {
            eprintln!(
                "[RSX vulkan] engine: a draw does not fit an empty batch ({} KB of vertices, {} indices); \
                 dropped",
                d.vertex_bytes >> 10,
                d.index_count
            );
        }
        return;
    }
}
