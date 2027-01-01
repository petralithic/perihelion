//! What the draw engine has bound (`rsx_draw_backend`'s `bind_*` and `set_*`), and its draws from that: their
//! targets, render pass, framebuffer and pipeline, before [`super::draw`] records them.

use super::Engine;
use super::begin::Next;
use super::bound::{BLOCK, Bindings, Draw, Into, units};
use super::draw::draw;
use super::framebuffers::Key;
use super::inputs::Drawing;
use super::lists::Kept;
use super::objects::{Kind, Object};
use super::passes::Pass;
use super::rays;
use super::samplers::Quality;
use super::targets::Shared;
use crate::rsx::be_proxy::backend::{MAX_TEXTURES, SamplerDesc};
use crate::rsx::depth_maps::zonly_scene_on;
use crate::rsx::velocity;
use crate::rsx::vulkan::pipelines::TARGETS;
use crate::rsx::vulkan::programs::{Program, ffi as programs};
use ash::vk::{self, Format, Handle};
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

/// Why a draw was left out, in the order `RSX_ENG_STATS` prints them; or that it wasn't.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Left {
    /// No pipeline is bound, or it has no vertices.
    Nothing,
    Topology,
    Stride,
    /// Not the targets its pipeline is for.
    Targets,
    /// A target is no more, or can't have an image.
    Missing,
    Depth,
    /// Its pipeline isn't there yet, or its framebuffer can't be made.
    Pipeline,
    Drawn,
}

/// Depths that are no engine object, as a framebuffer's key: a scratch one, and the one of draws that ignore
/// theirs.
const SCRATCH: u32 = u32::MAX;
const IGNORED: u32 = u32::MAX - 1;

/// What a draw is given beside what is bound.
#[derive(Clone, Copy)]
pub struct Call {
    /// `rsx_topology`, which counts from 1: points, lines, a line strip, triangles, a triangle strip.
    pub topology: u32,
    pub vertices: *const u8,
    pub vertex_count: u32,
    pub stride: u32,
    pub indices: *const u8,
    pub index_count: u32,
    /// As [`Draw`]'s.
    pub mesh: u32,
    pub own_indices: bool,
    pub base: i32,
    pub guest_indices: bool,
    pub kept: Option<Kept>,
    pub ranges: *const [u32; 2],
    pub range_count: u32,
}

impl Call {
    pub const fn new(topology: u32, vertex_count: u32, stride: u32) -> Self {
        Self {
            topology,
            vertices: std::ptr::null(),
            vertex_count,
            stride,
            indices: std::ptr::null(),
            index_count: 0,
            mesh: 0,
            own_indices: false,
            base: 0,
            guest_indices: false,
            kept: None,
            ranges: std::ptr::null(),
            range_count: 0,
        }
    }
}

/// What of a program its targets go by.
fn uses(p: &Program) -> [u32; 5] {
    let (tests, position) = (tests(p).into(), (p.position != 0).into());
    [p.targets, p.floats, p.state.color_mask, tests, position]
}

/// Whether its draws test depth or stencil.
const fn tests(p: &Program) -> bool {
    p.state.depth_test != 0 || p.state.stencil_enable != 0
}

/// Where the last draw went. Most go where the one before them did: in a heavy frame 80 of 11,000 work it
/// out. It holds until other targets are bound or the engine does anything but draw ([`Table::engine`]).
#[derive(Clone, Copy)]
struct Went {
    /// [`uses`] of its program.
    uses: [u32; 5],
    into: Into,
    /// Only what its targets say.
    fx: Drawing,
}

/// The specialised pipeline of the last draw that had one, and what it was chosen by.
struct Chosen {
    handle: u32,
    topology: u32,
    unorm: u16,
    /// The pixel block's.
    bytes: u32,
    modes: [u8; MODES],
    /// And its pixel program's name.
    pipeline: (vk::Pipeline, u64),
}

/// The bytes of a pixel block's texture modes.
const MODES: usize = 256;

/// A draw that can be recorded.
pub struct Prepared {
    draw: Draw,
    into: Into,
    fx: Drawing,
    /// It is the ray tracer's.
    traced: bool,
}

#[derive(Default)]
pub(super) struct State {
    pub(super) bindings: Bindings,
    pub(super) colours: [u32; TARGETS],
    targets: u32,
    pub(super) depth: u32,
    pipeline: u32,
    program: Option<Arc<Program>>,
    /// The pixel constants, which are small, so copied when they change.
    pixel: Vec<u8>,
    went: Option<Went>,
    chosen: Option<Chosen>,
    /// Draws by what became of them since the last look.
    counts: [u64; 9],
    /// Said once each: vertex constants cut, pixel ones, vertex textures, targets, format.
    said: [bool; 5],
}

/// The engine and what is bound in it. C has it as the engine, which is first.
#[repr(C)]
pub struct Table {
    pub(super) engine: Engine,
    pub(super) state: State,
}

/// Whether `said` was false until now.
fn first(said: &mut bool) -> bool {
    !std::mem::replace(said, true)
}

/// The key of a draw's motion: the same draw of the next frame has it again.
pub fn motion_key(of: [u32; 4]) -> u64 {
    of.iter().fold(1_469_598_103_934_665_603, |k, &v| {
        (k ^ u64::from(v)).wrapping_mul(1_099_511_628_211)
    })
}

/// Whether a texture of this format holds values in [0, 1].
const fn is_unorm(format: Format) -> bool {
    matches!(
        format,
        Format::R8G8B8A8_UNORM
            | Format::R8_UNORM
            | Format::R8G8_UNORM
            | Format::R16_UNORM
            | Format::R16G16_UNORM
            | Format::BC1_RGBA_UNORM_BLOCK
            | Format::BC2_UNORM_BLOCK
            | Format::BC3_UNORM_BLOCK
    )
}

/// `program`'s own pipeline for a topology, 0 when it isn't there yet.
fn plain(program: &Program, handle: u32, topology: u32, optional: bool) -> u64 {
    match program.pipelines[topology as usize - 1].load(Relaxed) {
        0 => programs::pipeline(handle, topology, optional),
        p => p,
    }
}

/// Whether draws that test neither depth nor stencil leave the bound depth out of their pass (`RSX_ZFREE`).
fn ignores_depth() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::is_on("RSX_ZFREE"))
}

impl State {
    /// As many of `bytes` as `most` allows.
    fn cut(&mut self, bytes: u32, most: u32, kind: usize) -> u32 {
        if bytes > most && first(&mut self.said[kind]) {
            let what = ["VS", "PS"][kind];
            eprintln!("[RSX vulkan] engine: {what} constants truncated");
        }
        bytes.min(most)
    }
}

impl Table {
    pub fn new(engine: Engine) -> Self {
        Self {
            engine,
            state: State::default(),
        }
    }

    pub fn close(self) {
        self.engine.close();
    }

    /// The engine, for anything but a draw: it may change what the last draw's choices went by.
    pub fn engine(&mut self) -> &mut Engine {
        self.state.went = None;
        self.state.chosen = None;
        &mut self.engine
    }

    pub fn bind_targets(&mut self, colours: &[u32], depth: u32) {
        let s = &mut self.state;
        let n = colours.len().min(TARGETS);
        let mut to = [0; TARGETS];
        to[..n].copy_from_slice(&colours[..n]);
        if (s.colours, s.targets, s.depth) != (to, n as u32, depth) {
            (s.colours, s.targets, s.depth) = (to, n as u32, depth);
            s.went = None;
        }
    }

    pub fn bind_pipeline(&mut self, pipeline: u32) {
        if self.state.pipeline != pipeline || self.state.program.is_none() {
            self.state.pipeline = pipeline;
            self.state.program = programs::get(pipeline);
        }
    }

    /// Pair `pipeline` goes, and its number can become another's.
    pub fn pipeline_released(&mut self, pipeline: u32) {
        self.state.chosen = None;
        self.state.bindings.foreign = 1;
        if self.state.pipeline == pipeline {
            (self.state.pipeline, self.state.program) = (0, None);
        }
    }

    /// Something else was bound in the command buffer.
    pub const fn bound_elsewhere(&mut self) {
        self.state.bindings.foreign = 1;
    }

    pub fn filtering(&mut self, quality: Quality) {
        self.engine.samplers.set(quality);
        self.state.bindings.textures_new = 1;
    }

    /// `block` stays as it is until another is bound.
    pub fn bind_vertex_constants(&mut self, block: *const u8, bytes: u32) {
        let bytes = if block.is_null() { 0 } else { bytes };
        let bytes = self.state.cut(bytes, self.engine.layout.most[0], 0);
        let b = &mut self.state.bindings;
        b.vertex_bytes = bytes;
        if bytes != 0 {
            (b.vertex, b.vertex_new) = (block, 1);
        }
    }

    pub fn bind_pixel_constants(&mut self, block: &[u8]) {
        let bytes = self
            .state
            .cut(block.len() as u32, self.engine.layout.most[1], 1);
        let block = &block[..bytes as usize];
        let s = &mut self.state;
        // One that is the same keeps its copy in the batch.
        if !block.is_empty() && (bytes != s.bindings.pixel_bytes || !s.pixel.starts_with(block)) {
            s.pixel.clear();
            s.pixel.extend_from_slice(block);
            s.bindings.pixel = s.pixel.as_ptr();
            s.bindings.pixel_new = 1;
        }
        s.bindings.pixel_bytes = bytes;
    }

    pub fn bind_textures(
        &mut self,
        textures: &[u32; MAX_TEXTURES],
        samplers: Option<&[SamplerDesc; MAX_TEXTURES]>,
        units: u32,
    ) {
        let b = &mut self.state.bindings;
        let mut new = units != b.units;
        // The rest have none, and had none.
        for i in super::bound::units(units | b.units) {
            let on = units & (1 << i) != 0;
            let t = if on { textures[i] } else { 0 };
            if self.engine.objects.at(t).imageless != 0 {
                // A target drawn into by nobody gets its image here.
                self.engine.is_there(t, Kind::Colour);
                self.state.went = None;
            }
            new |= t != b.textures[i];
            b.textures[i] = t;
            if let Some(s) = samplers.filter(|s| on && s[i] != b.samplers[i]) {
                b.samplers[i] = s[i];
                new = true;
            }
        }
        b.units = units;
        b.textures_new |= u32::from(new);
    }

    pub fn bind_vertex_textures(&mut self, units: u32) {
        if units != 0 && first(&mut self.state.said[2]) {
            eprintln!("[RSX vulkan] engine: vertex textures not supported yet");
        }
    }

    /// What the settings between draws write to.
    pub const fn bindings(&mut self) -> &mut Bindings {
        &mut self.state.bindings
    }

    /// Draws by what became of them since the last call.
    pub fn counts(&mut self) -> [u64; 9] {
        std::mem::take(&mut self.state.counts)
    }

    /// `program`'s pipeline for a draw with what is bound: its specialisation for the draw's texture modes
    /// once that is built. And the name of its pixel program. None when there is none yet: the draw is left
    /// out. `optional`: the draw has another to use, so nothing waits for this one.
    pub fn pipeline(
        &self,
        program: &Program,
        handle: u32,
        topology: u32,
        optional: bool,
    ) -> Option<(vk::Pipeline, u64)> {
        let there = plain(program, handle, topology, optional);
        if there == 0 {
            return None;
        }
        let special = (program.units != 0).then(|| self.special(program, handle, topology));
        let (pipeline, name) = special
            .flatten()
            .unwrap_or_else(|| (there, program.fragment.load(Relaxed)));
        Some((vk::Pipeline::from_raw(pipeline), name))
    }

    /// [`Self::pipeline`] for the draw being prepared, which mostly has the last one's texture modes.
    fn chosen(&mut self, p: &Program, handle: u32, topology: u32) -> Option<(vk::Pipeline, u64)> {
        let b = &self.state.bindings;
        let last = self.state.chosen.as_ref();
        if let Some(c) = last.filter(|c| c.handle == handle && c.topology == topology)
            && ((b.pixel_new | b.textures_new == 0 && c.bytes == b.pixel_bytes)
                || self.modes(p) == Some((&c.modes, c.unorm)))
        {
            return Some(c.pipeline);
        }
        let pipeline = self.pipeline(p, handle, topology, false)?;
        // The plain one would hide the special one once that is built.
        if pipeline.0.as_raw() != plain(p, handle, topology, false) {
            self.state.chosen = self.modes(p).map(|(modes, unorm)| Chosen {
                handle,
                topology,
                unorm,
                bytes: self.state.bindings.pixel_bytes,
                modes: *modes,
                pipeline,
            });
        }
        Some(pipeline)
    }

    /// The bytes of the bound pixel block's texture modes, and the units whose texture holds values in [0, 1].
    fn modes(&self, program: &Program) -> Option<(&[u8; MODES], u16)> {
        let b = &self.state.bindings;
        let block = &self.state.pixel[..(b.pixel_bytes as usize).min(self.state.pixel.len())];
        // The modes are the last 16 float4s before the frame's parameters, which follow at least one constant.
        let end = block.len().checked_sub(program.parameters as usize)?;
        let from = end.checked_sub(MODES).filter(|&from| from >= 16)?;
        // Units whose texture holds values in [0, 1]: their sRGB curve needs no branch for values above 1.
        let unorm = units(program.units)
            .filter(|&i| b.textures[i] != 0)
            .filter(|&i| is_unorm(self.engine.objects.at(b.textures[i]).format))
            .fold(0, |all, i| all | 1 << i);
        Some((block[from..end].as_array()?, unorm))
    }

    fn special(&self, program: &Program, handle: u32, topology: u32) -> Option<(u64, u64)> {
        let (bytes, unorm) = self.modes(program)?;
        let mut modes = [0.0; MODES / 4];
        for (m, bytes) in modes.iter_mut().zip(bytes.as_chunks().0) {
            *m = f32::from_ne_bytes(*bytes);
        }
        programs::special(handle, topology, &modes, unorm)
    }

    /// Works out a draw: what it goes into and the pipeline, and binds what its program needs beside.
    ///
    /// # Safety
    /// The bound constants are readable, and the bound objects live.
    pub unsafe fn prepare(&mut self, c: &Call) -> Option<Prepared> {
        // Out of the state while it is used, back afterwards.
        let program = self.state.program.take();
        let what = match &program {
            // SAFETY: the caller's contract.
            Some(p) => unsafe { self.prepare_with(p, c) },
            None => Err(Left::Nothing),
        };
        self.state.program = program;
        self.state.counts[what.as_ref().err().map_or(Left::Drawn, |l| *l) as usize] += 1;
        what.ok()
    }

    /// # Safety
    /// As [`Self::prepare`]'s.
    unsafe fn prepare_with(&mut self, p: &Program, c: &Call) -> Result<Prepared, Left> {
        if (c.vertices.is_null() && c.mesh == 0) || c.vertex_count == 0 || c.stride == 0 {
            return Err(Left::Nothing);
        }
        if !(1..=p.pipelines.len() as u32).contains(&c.topology) {
            return Err(Left::Topology);
        }
        if c.stride != p.stride {
            return Err(Left::Stride);
        }
        let went = self.state.went.filter(|w| {
            // One that tests nothing takes the open pass's depth or none.
            w.uses == uses(p) && (tests(p) || self.engine.in_pass() == w.into.framebuffer)
        });
        // Its targets come before its pipeline: a draw into none waits for none.
        let went = match went {
            Some(went) => Ok(went),
            None => Err(self.targets(p)?),
        };
        let handle = self.state.pipeline;
        let (mut pipeline, name) = self.chosen(p, handle, c.topology).ok_or(Left::Pipeline)?;
        let mut names = [p.vertex.load(Relaxed), name];
        self.state.bindings.blends = p.blend_constant;
        let Went { into, fx, .. } = match went {
            Ok(went) => went,
            Err(to) => self.enter(p, &to)?,
        };
        let depth = fx.depth;
        // What such a program has done for it can end the pass and make other images.
        let traced = p.captures | p.traces | p.exchanges != 0;
        let more = p.inputs | p.half | p.motion | p.upscaled | p.keeps | p.reads_velocity;
        if traced || more != 0 {
            self.state.went = None;
        }

        let e = &mut self.engine;
        let b = &mut self.state.bindings;
        if p.state.stencil_enable != 0 && depth != 0 {
            let target = e.target(depth);
            e.clears.use_stencil(target);
        }
        // A target it samples has its waiting clear first.
        e.targets_sampled(b);
        let fx = Drawing {
            needs: p.inputs,
            half: p.half,
            motion: p.motion,
            upscaled: p.upscaled,
            keeps: p.keeps,
            tests_depth: p.state.depth_test,
            writes_depth: p.state.depth_write,
            ..fx
        };
        // SAFETY: the caller's contract.
        unsafe { e.before(b, &fx) };

        let mut reordered = p.constants;
        let mut before: Option<&'static [u8]> = None;
        let twin = p.velocity.load(Relaxed);
        if twin != 0 && fx.depth_only == 0 && depth != 0 {
            // SAFETY: the caller's contract.
            let past = unsafe { self.past(twin, c, fx.size) };
            // Not there yet: this draw keeps the plain one.
            if let Some((v, past)) = past
                && let moving @ 1.. = plain(&v, twin, c.topology, true)
                && self.engine.motion_written()
            {
                pipeline = vk::Pipeline::from_raw(moving);
                names = [&v.vertex, &v.fragment].map(|n| n.load(Relaxed));
                reordered = v.constants;
                before = Some(past);
            }
        }
        if p.reads_velocity != 0 && fx.depth_only == 0 {
            self.engine.motion_read();
        }
        Ok(Prepared {
            draw: Draw {
                pipeline,
                vertices: c.vertices,
                vertex_bytes: u64::from(c.vertex_count) * u64::from(c.stride),
                indices: c.indices,
                ranges: c.ranges,
                before: before.map_or(std::ptr::null(), <[u8]>::as_ptr),
                programs: names,
                size: fx.size,
                scale: fx.scale,
                index_count: c.index_count,
                vertex_count: c.vertex_count,
                mesh: c.mesh,
                own_indices: c.own_indices.into(),
                base: c.base,
                guest_indices: c.guest_indices.into(),
                kept: c.kept,
                range_count: c.range_count,
                reordered,
                before_bytes: before.map_or(0, |b| b.len() as u32),
                stride: c.stride,
                ..Draw::default()
            },
            into,
            fx,
            traced,
        })
    }

    /// The twin of a draw that moved since the last frame, and that frame's constants, which stay as they are
    /// until the next present.
    ///
    /// # Safety
    /// As [`Self::prepare`]'s.
    unsafe fn past(
        &self,
        twin: u32,
        c: &Call,
        size: [u32; 2],
    ) -> Option<(Arc<Program>, &'static [u8])> {
        // SAFETY: the caller's contract.
        let block = unsafe { self.state.bindings.vertex_block() }?;
        if block.len() != BLOCK || !velocity::wanted() {
            return None;
        }
        let v = programs::get(twin)?;
        let key = motion_key([self.state.pipeline, c.mesh, c.vertex_count, c.index_count]);
        let past = velocity::with(|h| {
            h.draw(key, block, v.past, size[0], size[1])
                .map(|p| (p.as_ptr(), p.len()))
        });
        // SAFETY: the history keeps them until the next present.
        past.map(|(at, n)| (v, unsafe { std::slice::from_raw_parts(at, n) }))
    }

    /// What a draw of `p` draws into. Every target of a set is as large as the first.
    fn targets(&mut self, p: &Program) -> Result<To, Left> {
        let (e, s) = (&mut self.engine, &mut self.state);
        let n = s.targets as usize;
        if n == 0 || s.targets != p.targets {
            if first(&mut s.said[3]) {
                eprintln!(
                    "[RSX vulkan] engine: draw with {n} colour targets for a {}-target pipeline skipped",
                    p.targets
                );
            }
            return Err(Left::Targets);
        }
        // Read without giving it an image: a depth-only pass into a shadow map never uses it.
        let colour = *e.objects.at(s.colours[0]);
        if colour.kind != Kind::Colour
            || !s.colours[1..n].iter().all(|&c| e.is_there(c, Kind::Colour))
        {
            return Err(Left::Missing);
        }
        let floats = match colour.format {
            Format::R8G8B8A8_UNORM => Some(0),
            // SET_SURFACE_FORMAT 0xB: A Crack in Time's pause menu has a 240x176 one behind it.
            Format::R16G16B16A16_SFLOAT => Some(1),
            _ => None,
        };
        if floats != Some(p.floats) {
            if first(&mut s.said[4]) {
                eprintln!(
                    "[RSX vulkan] engine: draw into a colour format its pipeline was not built for; skipped"
                );
            }
            return Err(Left::Targets);
        }
        let mut to = To {
            size: colour.size,
            whole: colour.size,
            scale: e.axes.of(colour.guest_size()),
            colours: s.colours,
            depth: e.get(s.depth, Kind::Depth),
            own_depth: s.depth,
            depth_only: false,
        };
        let only_depth = n == 1 && p.state.color_mask == 0 && p.position == 0;
        let mut own_scale = 0.0;
        if let Some(z) = to.depth.filter(|z| z.scale > 0.0) {
            // A shadow map (`APH_SHADOW_RES`): a depth-only pass draws at its scale, the guest's area of the
            // pass's colour target over it.
            let unwritten = only_depth
                .then(|| e.scratch_colour(p.floats != 0, z.size))
                .flatten();
            if let Some(unwritten) = unwritten {
                let area = z.pixels(colour.guest_size(), &e.axes);
                to.size = std::array::from_fn(|i| area[i].min(z.size[i]));
                to.whole = z.size;
                to.instead(unwritten);
                own_scale = z.scale;
                to.scale = [z.scale; 2];
            } else if tests(p) {
                let why = Shared {
                    colour_mask: p.state.color_mask,
                    targets: s.targets,
                    reads_position: p.position != 0,
                };
                e.demote(s.depth, why);
                to.depth = e.get(s.depth, Kind::Depth);
            }
            // With neither test the pass never touches the buffer (A Crack in Time leaves its depth on the
            // sun map's address while it draws a 256x176 bloom level there), so the scratch depth stands in.
        } else if only_depth && colour.imageless != 0 && zonly_scene_on() {
            // The same stand-in at the scene's scale while the colour target has no image: a shadow map that
            // isn't a power of two, or one past the memory cap. Each would get an image nothing draws into (5
            // MB at 2x for 544x544), one per address the game's pool moves a map to, and the engine counts a
            // target nothing has drawn into as no bytes, so no budget let them go.
            if let Some(unwritten) = e.scratch_colour(p.floats != 0, to.size) {
                to.instead(unwritten);
            }
        }
        if !to.depth_only && !e.is_there(s.colours[0], Kind::Colour) {
            return Err(Left::Missing);
        }
        if let Some(z) = to.depth.filter(|z| z.scale <= 0.0)
            && z.axes(&e.axes) != to.scale
        {
            // Over a picture sharper than the scene.
            to.own_depth = if tests(p) { e.over_depth(s.depth) } else { 0 };
            to.depth = e.get(to.own_depth, Kind::Depth);
        }
        // Only at the scale the pass draws at: a shadow map that could not be put back isn't.
        let fits = |z: &Object| {
            z.scale.to_bits() == f32::to_bits(own_scale) && (0..2).all(|i| z.size[i] >= to.size[i])
        };
        to.depth = to.depth.filter(fits);
        Ok(to)
    }

    /// The pass and the framebuffer of a draw into `to`, kept for the next one.
    fn enter(&mut self, p: &Program, to: &To) -> Result<Went, Left> {
        let (e, s) = (&mut self.engine, &mut self.state);
        let n = s.targets as usize;
        let pass = e.pass(Pass {
            targets: s.targets,
            floats: p.floats,
            depth_only: u32::from(to.depth_only),
            clear: 0,
        });
        let mut key = Key {
            pass,
            size: to.whole,
            targets: s.targets,
            ..Key::default()
        };
        for i in 0..n {
            key.objects[i] = to.colours[i];
            key.views[i] = e.objects.at(to.colours[i]).image.view;
        }
        (key.views[TARGETS], key.objects[TARGETS]) = match &to.depth {
            Some(z) => (z.image.view, to.own_depth),
            None => (e.scratch_depth(false, to.size), SCRATCH),
        };
        if key.views[TARGETS] == vk::ImageView::null() {
            return Err(Left::Depth);
        }
        // A draw that tests neither depth nor stencil leaves the depth as it is: unless the open pass already
        // has it, its pass takes the scratch depth instead, which is neither loaded nor stored.
        let mut free = false;
        if to.depth.is_some()
            && !to.depth_only
            && !tests(p)
            && ignores_depth()
            && !e.splits.has(&to.colours[..n])
        {
            let instead = e.scratch_depth(true, to.size);
            if instead != vk::ImageView::null() {
                let own = e.framebuffer(&key);
                if own == vk::Framebuffer::null() || e.in_pass() != own {
                    (key.views[TARGETS], key.objects[TARGETS]) = (instead, IGNORED);
                    free = true;
                }
            }
        }
        let framebuffer = e.framebuffer(&key);
        if pass == vk::RenderPass::null() || framebuffer == vk::Framebuffer::null() {
            return Err(Left::Pipeline);
        }
        let depth = if to.depth.is_some() && !free {
            to.own_depth
        } else {
            0
        };
        let mut next = Next {
            targets: s.targets,
            floats: p.floats,
            depth_only: u32::from(to.depth_only),
            depth_free: u32::from(free),
            ..Next::default()
        };
        next.objects[..n].copy_from_slice(&to.colours[..n]);
        next.objects[n] = depth;
        let fx = Drawing {
            framebuffer,
            colour: to.colours[0],
            depth,
            depth_only: next.depth_only,
            size: to.size,
            scale: to.scale,
            ..Drawing::default()
        };
        let into = Into { framebuffer, next };
        Ok(*s.went.insert(Went {
            uses: uses(p),
            into,
            fx,
        }))
    }

    /// Records a draw [`Self::prepare`] made.
    ///
    /// # Safety
    /// As [`Self::prepare`]'s, for what was bound then and still is.
    unsafe fn finish(&mut self, d: &Prepared) {
        let (e, b) = (&mut self.engine, &mut self.state.bindings);
        // SAFETY: the caller's contract; the rest is `prepare`'s own.
        unsafe { draw(e, b, &d.draw, &d.into) };
        e.after(b, &d.fx);
    }
}

/// A draw's targets.
struct To {
    size: [u32; 2],
    /// The framebuffer's.
    whole: [u32; 2],
    /// Of its pixels a guest pixel.
    scale: [f32; 2],
    colours: [u32; TARGETS],
    depth: Option<Object>,
    own_depth: u32,
    /// The colour is one nothing reads.
    depth_only: bool,
}

impl To {
    const fn instead(&mut self, unwritten: u32) {
        self.colours[0] = unwritten;
        self.depth_only = true;
    }
}

/// Draws `c` with what is bound. The ray tracer has a look at its own programs' between the two halves.
///
/// # Safety
/// [`Table::prepare`]'s; what `c` points to is readable.
pub unsafe fn draw_bound(t: &mut Table, c: &Call) {
    let before = t.engine.visible.recorded;
    // SAFETY: the caller's contract.
    unsafe { draw_with(t, c) };
    if t.engine.visible.recorded == before {
        t.engine.visible.lost();
    }
}

/// # Safety
/// As [`draw_bound`]'s.
unsafe fn draw_with(t: &mut Table, c: &Call) {
    // SAFETY: the caller's contract.
    let Some(mut d) = (unsafe { t.prepare(c) }) else {
        return;
    };
    let program = t.state.program.as_ref().filter(|_| d.traced).cloned();
    // SAFETY: as above, and it is what was made of `c`.
    let push = program.and_then(|p| unsafe { rays::look(t, &p, c, &mut d.draw, &d.into) });
    if let Some(push) = &push {
        rays::give(&mut d.draw, push);
    }
    // SAFETY: the caller's contract; the constants are there until it returns.
    unsafe { t.finish(&d) };
}
