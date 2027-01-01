//! A draw, at END.

use std::mem::offset_of;
use std::ptr::null;
use std::sync::atomic::{AtomicPtr, Ordering::Acquire, Ordering::Relaxed};

use super::constants::{Modes, Terms};
use super::memory::{guest, scales, world};
use super::units::{Around, Bound, VertexUnits};
use super::{Drawing, WIND, Z16, grid, rgba, scale, scissor};
use crate::rsx::be_proxy::backend::{Enum, MAX_COLOR_TARGETS, MAX_TEXTURES};
use crate::rsx::dispatch::ffi::Surface;
use crate::rsx::dispatch::{NUM_CONSTANTS, Rsx};
use crate::rsx::draw::diag::counts::{Counts, SUBMITTED, add, count, ended, wanted};
use crate::rsx::draw::diag::{self, flag, hitch::ticks, view};
use crate::rsx::draw::geometry::guest::Live;
use crate::rsx::draw::geometry::{ahead, build::Dropped};
use crate::rsx::draw::programs::pipelines::Ask;
use crate::rsx::draw::programs::text::Variant;
use crate::rsx::draw::render_state::{RenderState, surface_format};
use crate::rsx::draw::textures::replace::Marks;
use crate::rsx::draw::watched::Watched;
use crate::rsx::fp_decompile::{alpha_ref, alpha_scale};
use crate::rsx::own_scene::{self, Take};
use crate::rsx::wind_set;

const BLEND_COLOUR: u32 = 0x31C;

const POINTS: u32 = 1;
const LINES: u32 = 2;
const LINE_LOOP: u32 = 3;
const LINE_STRIP: u32 = 4;
const TRIANGLES: u32 = 5;
const QUADS: u32 = 8;
const POLYGON: u32 = 10;
/// `RSX_TOPOLOGY_TRIANGLES`.
const TRIANGLE_LIST: Enum = 4;

/// `RSX_BE_CLEAR_DEPTH` and `_STENCIL`.
pub(super) const CLEAR_DEPTH: u32 = 1;
pub(super) const CLEAR_STENCIL: u32 = 2;

/// Why a draw stopped, an index of [`diag::counts::OUTCOMES`].
type Outcome = usize;
const BAD_TOPOLOGY: Outcome = 1;
const NO_TARGET: Outcome = 6;
const NO_PIPELINE: Outcome = 7;
const ALPHA_NEVER: Outcome = 9;
const EMPTY_SCISSOR: Outcome = 10;

/// `rsx_draw_info`: a draw of the guest's own programs, for a tool.
#[repr(C)]
pub struct Info {
    hash: u64,
    constants: *const [u32; 4],
    n_constants: u32,
    target_w: u32,
    target_h: u32,
    blend: u32,
    /// The units on something the GPU drew.
    from_gpu: u32,
    vertex_constants: *const [u32; 4],
    n_vertex_constants: u32,
    /// Each unit's texture by the name a dump gave it, or null without a dump.
    names: *const u64,
}

/// `rsx_draw_observer_fn`.
pub type Observer = unsafe extern "C" fn(*const Info);
/// An [`Observer`], or null. Set from any thread.
pub(super) static OBSERVER: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

/// What a draw follows from besides its geometry: two draws of which this is the same have the same
/// render state and programs.
#[derive(Clone, Copy, Default, PartialEq)]
struct Same {
    state: u32,
    vertex_program: u32,
    textures: u32,
    vertex_textures: u32,
    epoch: u32,
    frame: u32,
    primitive: u32,
    /// The fragment program's serial, 0 without one.
    fragment: u32,
    grid: (u32, u32),
    scale: [f32; 2],
}

/// The last draw's derived state. About half of A Crack in Time's draws are the meshes of one
/// material, one after another, and keep it. Not kept from a draw with vertex textures, a copy for
/// the depth bounds, or a read of its own target.
#[derive(Default)]
pub(super) struct Last {
    pub valid: bool,
    same: Same,
    targets: ([usize; MAX_COLOR_TARGETS], usize),
    depth: Option<usize>,
    state: RenderState,
    sampled: u32,
    bound: Bound,
    /// All it bound is bound for a draw that is the [`Same`], while [`Held::serial`] is `serial`,
    /// the window `size` and the blend constant `blend`.
    ///
    /// [`Held::serial`]: crate::rsx::draw::held::Held::serial
    settled: bool,
    serial: u64,
    size: [u32; 2],
    blend: u32,
}

/// Times the stages of a draw while the statistics want it.
struct Clock(Option<u64>);

impl Clock {
    fn start() -> Self {
        Self(diag::on(flag::STATS).then(ticks))
    }

    #[inline]
    fn stage(&mut self, i: usize) {
        if let Some(at) = &mut self.0 {
            let now = ticks();
            add(
                offset_of!(Counts, stage_ticks) / 8 + i,
                now.wrapping_sub(*at),
            );
            *at = now;
        }
    }
}

/// The host's topology for a primitive that is drawn as the guest issued it. All that become
/// triangles are rebuilt into a list: a host's strips cannot say where the guest cuts one.
const fn topology(primitive: u32) -> Option<Enum> {
    match primitive {
        POINTS => Some(1),
        LINES => Some(2),
        // The loop lacks its closing edge.
        LINE_LOOP | LINE_STRIP => Some(3),
        TRIANGLES..=POLYGON => Some(TRIANGLE_LIST),
        _ => None,
    }
}

/// What the game's chooser is told of a draw.
fn seen(rsx: &Rsx, vertices: u64) -> own_scene::Draw {
    let (sf, state) = (rsx.surface(), RenderState::decode(rsx));
    own_scene::Draw {
        colour: sf.color_offset[0],
        depth: sf.zeta_offset,
        size: [sf.clip_w, sf.clip_h],
        formats: [sf.color_format, sf.depth_format],
        writes: state.color_mask,
        blends: state.blend_enable != 0,
        tests_depth: state.depth_test != 0,
        writes_depth: state.depth_write != 0,
        vertices,
        primitive: rsx.current_primitive,
    }
}

impl Drawing {
    pub(super) fn draw(&mut self, rsx: &Rsx) {
        let clock = Clock::start();
        let began = if wanted() { ticks() } else { 0 };
        count!(calls);
        if !self.geometry.group.drawable(rsx) {
            return;
        }
        if (self.conditional.as_mut()).is_some_and(|c| c.draw(rsx)) {
            return;
        }
        if let Some(choose) = self.chooser {
            match choose(&seen(rsx, self.geometry.group.vertices())) {
                Take::Draw => {}
                Take::Leave => return,
                Take::Over => self.put_scene(rsx),
                Take::Put => return self.put_scene(rsx),
            }
        }
        if let Some(v) = &mut self.visible {
            v.draw(rsx, self.be);
        }
        match self.submit(rsx, clock) {
            Ok(()) => count!(draw_ticks, ticks().wrapping_sub(began)),
            Err(outcome) => {
                if let Some(v) = &self.visible {
                    v.left_out(self.be);
                }
                ended(outcome);
            }
        }
    }

    /// Has the game's own renderer put its scene in the targets of the draw that comes.
    fn put_scene(&mut self, rsx: &Rsx) {
        let Some(put) = self.be.put_scene else { return };
        let (sf, grid) = (rsx.surface(), grid(rsx));
        let slots = self.targets(&sf, grid);
        let depth = self.pass_depth(&sf, grid);
        let (Some(&to), Some(z)) = (slots.0[..slots.1].first(), depth) else {
            return;
        };
        self.last.valid = false;
        let colour = self.held.colour()[to];
        // The game may draw in a corner of its target and enlarge that later.
        let (vp, whole) = (rsx.viewport(), [colour.w, colour.h]);
        let scales = scales().of(whole);
        let [w, h] = std::array::from_fn(|k| match (vp.scale[k].abs() * 2.0 * scales[k]).round() {
            0.0 => whole[k],
            n => (n as u32).min(whole[k]),
        });
        let z_handle = self.held.depth()[z].handle;
        // SAFETY: the live backend's function with its own `user` and handles it gave.
        unsafe { put(self.be.user, colour.handle, z_handle, w, h) };
        let memory = guest();
        let mut mem = Watched(&memory);
        let mut world = super::world(self.be, &mut mem, self.frames);
        self.held.wrote_depth(&mut world, z, sf.zeta_pitch);
        self.held.wrote_colour(&mut world, &[to], true);
        // As a display takes it, which is how the game's own draws pack a scene.
        self.held.packs_srgb(to, true);
    }

    /// A draw that leaves no trace, or should not.
    fn invisible(&mut self, rsx: &Rsx) -> bool {
        // The alpha test never passes, and what fails it writes no depth or stencil either. A Crack
        // in Time's refraction quads.
        if rsx.reg(0x304) & 1 != 0 && rsx.reg(0x308) & !0x200 == 0 {
            return true;
        }
        // The band below a movie's subtitles: a quad with a 16x16 DXT1 at display buffer 0's
        // address, remapped to constant one. As the registers say it is a dark box, and on the PS3
        // there is none; why was not found. The text is another draw.
        if rsx.reg(0x1A00) != 0 {
            return false;
        }
        let t = rsx.texture(0);
        let backdrop = t.enabled != 0
            && (t.location, t.offset) == (0, 0)
            && t.format & 0x9F == 0x86
            && (t.width, t.height) == (16, 16)
            && t.remap & 0xFFFF == 0x55FF;
        if backdrop && self.said.backdrop.first(1) {
            eprintln!(
                "[rsx engine] movie subtitle backdrop skipped (16x16 DXT1 at 0:0, remap 55FF)"
            );
        }
        backdrop
    }

    /// Whether this is the draw that adds A Crack in Time's glow, and the menu has it off: one quad
    /// over the whole target that samples a single target of a quarter its size, and adds it by its
    /// alpha.
    fn bloom(&mut self, rsx: &Rsx, state: &RenderState, target: usize) -> bool {
        if scale::g_aph_bloom.load(Relaxed) != 0 || rsx.current_primitive != QUADS {
            return false;
        }
        let t = rsx.texture(0);
        let to = &self.held.colour()[target];
        // Other units may still be enabled from earlier draws.
        let glow = t.enabled != 0
            && t.location == 0
            && t.format & 0x9F == 0x85
            && (t.width * 4, t.height * 4) == (to.w, to.h)
            && self.shaders.programs.sampled() == 1
            && state.blend_enable != 0
            && (state.sf_rgb, state.df_rgb, state.eq_rgb) == (0x302, 1, 0x8006);
        if glow && self.said.bloom.first(1) {
            eprintln!(
                "[rsx engine] bloom composite: {}x{} at 0x{:08X} into 0x{:08X}, off",
                t.width, t.height, t.offset, to.offset
            );
        }
        glow
    }

    fn submit(&mut self, rsx: &Rsx, mut clock: Clock) -> Result<(), Outcome> {
        let be = self.be;
        let primitive = rsx.current_primitive;
        if self.invisible(rsx) {
            return Err(ALPHA_NEVER);
        }
        let topology = topology(primitive).ok_or(BAD_TOPOLOGY)?;
        let memory = guest();
        // Once a draw: nothing in one writes guest memory.
        self.shaders.programs.read(rsx, &Live(&memory));
        let grid = grid(rsx);
        let scales = scales();
        let same = self
            .shaders
            .programs
            .fragment()
            .filter(|_| self.options.reuse)
            .map(|f| Same {
                state: rsx.state_gen,
                vertex_program: rsx.vp_gen,
                textures: rsx.tex_gen_all,
                vertex_textures: rsx.vtex_gen,
                epoch: self.held.bind_epoch(),
                frame: self.frames,
                primitive,
                fragment: f.serial,
                grid,
                scale: [scales.x, scales.y],
            });
        let mut reuse = self.last.valid && same == Some(self.last.same);
        self.last.valid = false;
        // A run of draws that differ in geometry and transform constants alone, with nothing in
        // between: targets, depth, textures and the rest are looked up and bound already.
        let steady = reuse
            && self.last.settled
            && self.last.serial == self.held.serial()
            && self.last.size == self.size;

        let layout = *self.shaders.programs.layout();
        let triangles = topology == TRIANGLE_LIST;
        let drawn = if self.ahead {
            // Its thread finds out whether they can be read. A draw it leaves out has bound what it
            // names all the same.
            if self.geometry.group.vertices() == 0 {
                return Err(Dropped::NoVertices as Outcome);
            }
            None
        } else {
            // SAFETY: the dispatcher keeps an inline stream until the next BEGIN, and `be` is the
            // one backend until the geometry is cleared.
            let drawn = unsafe {
                self.geometry.get(
                    rsx,
                    &layout,
                    primitive,
                    triangles,
                    self.frames,
                    &Live(&memory),
                    be,
                )
            };
            Some(drawn.map_err(|why| why as Outcome)?)
        };
        clock.stage(0);

        let state = if reuse {
            self.last.state
        } else {
            RenderState::decode(rsx)
        };
        let sf = rsx.surface();
        let slots = if steady {
            self.last.targets
        } else {
            self.targets(&sf, grid)
        };
        let targets = &slots.0[..slots.1];
        let &target = targets.first().ok_or(NO_TARGET)?;
        let to = &self.held.colour()[target];
        let [across, down] = scales.of([to.w, to.h]);
        let scissor = scissor(rsx, grid, [to.w, to.h]);
        // The backend reads an empty one as none.
        if scissor[2] == 0 || scissor[3] == 0 {
            return Err(EMPTY_SCISSOR);
        }
        if self.bloom(rsx, &state, target) {
            return Err(NO_TARGET);
        }
        let (depth, bounds) = if steady {
            (self.last.depth, None)
        } else {
            let depth = self.pass_depth(&sf, grid);
            (depth, self.bounds(rsx, &state, depth))
        };
        reuse &= bounds.is_none() && self.last.targets == slots && self.last.depth == depth;

        // Programs that do not translate have no stand-in: geometry in the wrong colours would hide
        // it better than none.
        let mut ask = Ask {
            state: &state,
            format: surface_format(sf.color_format),
            targets: slots.1 as u32,
            bounds: bounds.map_or(0, |b| b.unit + 1),
            variant: Variant::default(),
            frame: self.frames,
        };
        let shaders = &mut self.shaders;
        if !reuse
            && !shaders
                .pipelines
                .get(&shaders.programs, rsx, be, &ask, &mut self.pipeline)
        {
            return Err(NO_PIPELINE);
        }

        clock.stage(1);
        // The textures before anything is bound: the backend may submit while it makes one. A
        // replacement can sample unit 0 where the game's program does not, for the albedo's alpha.
        let sampled = if reuse {
            self.last.sampled
        } else {
            let own = shaders.programs.sampled();
            own | if self.pipeline.fixed == 0 {
                self.pipeline.sampled & 1
            } else {
                0
            }
        };
        let copy = bounds.map_or(0, |b| 1 << b.unit);
        if !steady && self.textures.make_room(self.frames, be) {
            self.held.rebind();
        }
        let mut mem = Watched(&memory);
        let mut world = world(be, &mut mem, self.frames);
        let mut around = Around {
            be,
            rsx,
            held: &mut self.held,
            textures: &mut self.textures,
            pipelines: &mut shaders.pipelines,
            world: &mut world,
            guest: Live(&memory),
            dynamic: self.options.dynamic,
            targets,
            depth,
            rebound: false,
        };
        let marks = if steady {
            Marks::default()
        } else {
            self.units.bind(sampled & !copy, &mut around);
            around.textures.pack().marks(&self.units.bound.handles)
        };
        if around.rebound {
            self.vertex.unbind();
            self.fragment.unbind();
        }
        let dynamic = self.options.dynamic && self.pipeline.fixed == 0;
        // A replacement in vectors or layers needs a program built for its units. Without one the
        // first draws.
        if marks.layered | marks.msdf != 0 && dynamic {
            ask.variant = Variant {
                layered: marks.layered,
                msdf: marks.msdf,
            };
            shaders
                .pipelines
                .get(&shaders.programs, rsx, be, &ask, &mut self.pipeline);
        }
        // The fragment block follows from what the units bound too.
        let kept = steady
            || (reuse
                && self.units.own.is_empty()
                && self.pipeline.fx == 0
                && self.last.bound.same(&self.units.bound));
        // On a reused state there are none.
        let vertex_units = if reuse {
            VertexUnits::default()
        } else {
            VertexUnits::bind(
                self.pipeline.masks.vtex,
                &mut Around {
                    be,
                    rsx,
                    held: &mut self.held,
                    textures: &mut self.textures,
                    pipelines: &mut shaders.pipelines,
                    world: &mut world,
                    guest: Live(&memory),
                    dynamic: self.options.dynamic,
                    targets,
                    depth,
                    rebound: false,
                },
            )
        };
        clock.stage(2);
        ended(SUBMITTED);

        let [w, h] = sf.extent();
        let size = [
            if w == 0 { self.size[0] } else { w },
            if h == 0 { self.size[1] } else { h },
        ]
        .map(|v| v as f32);
        let epilogue = self.epilogue(rsx, &sf, &state, size);
        self.vertex.update(rsx, epilogue);
        if kept {
            self.last.valid = true;
        } else {
            let constants = if self.pipeline.fixed == 0 {
                self.shaders
                    .programs
                    .fragment()
                    .map_or(&[][..], |f| &f.constants)
            } else {
                &[]
            };
            self.fragment.fill(&Terms {
                constants,
                alpha: [
                    alpha_ref(state.alpha_ref_raw, state.alpha_ref_format),
                    1.0 / (across * grid.0 as f32),
                    alpha_scale(state.alpha_ref_format),
                    1.0 / (down * grid.1 as f32),
                ],
                bounds: bounds.map(|b| b.range),
                modes: dynamic.then_some(Modes {
                    rsx,
                    masks: &self.pipeline.masks,
                    bound: &self.units.bound,
                    marks,
                    sampled,
                    fx: self.pipeline.fx != 0,
                }),
            });
            if let Some(same) = same
                && bounds.is_none()
                && vertex_units.mask == 0
                && self.units.own.is_empty()
            {
                let last = &mut self.last;
                last.valid = true;
                // As it is after the textures: a unit that made one may have moved it.
                last.same = Same {
                    epoch: self.held.bind_epoch(),
                    ..same
                };
                (last.targets, last.depth) = (slots, depth);
                (last.state, last.sampled) = (state, sampled);
                last.bound.follow(&self.units.bound);
            }
        }

        // The copy's unit is not among the guest's.
        let mut handles = self.units.bound.handles;
        if let Some(b) = bounds {
            handles[b.unit as usize] = b.handle;
        }
        let mask = self.units.bound.mask | copy;
        self.tell(target, &state, &handles, mask);
        if diag::on(flag::DRAWS) {
            diag::draw(
                &self.view(rsx),
                &view::Draw {
                    targets: view::Targets::new(targets, depth),
                    rs: &state,
                    textures: &handles,
                    fp_hash: self.pipeline.hash,
                    pipeline: self.pipeline.handle,
                    primitive,
                    count: drawn.map_or_else(|| self.geometry.group.vertices() as u32, |d| d.draw),
                    bound: mask,
                    sampled: sampled & !copy,
                    from_gpu: self.units.from_gpu,
                },
            );
        }

        let blend = rsx.reg(BLEND_COLOUR);
        if !steady {
            self.bind_targets(targets, depth, &state);
        }
        self.vertex.bind(be);
        self.fragment.bind(be);
        if !steady {
            let area = [size[0] * grid.0 as f32, size[1] * grid.1 as f32];
            // SAFETY: the live backend's functions with its own `user`; the arrays outlive the calls.
            unsafe {
                if let Some(f) = be.bind_textures {
                    f(
                        be.user,
                        handles.as_ptr(),
                        self.units.bound.samplers.as_ptr(),
                        mask,
                    );
                }
                if let Some(f) = be.bind_vertex_textures {
                    let v = &vertex_units;
                    f(be.user, v.handles.as_ptr(), v.samplers.as_ptr(), v.mask);
                }
                if let Some(f) = be.set_viewport {
                    f(be.user, 0.0, 0.0, area[0], area[1]);
                }
                if let Some(f) = be.set_scissor {
                    let [x, y, w, h] = scissor;
                    f(be.user, x, y, w, h);
                }
            }
        }
        if !steady || self.last.blend != blend {
            self.dynamic_state(rsx, &state, target);
        }
        clock.stage(3);
        if let Some(drawn) = drawn {
            // SAFETY: of this draw, and nothing has touched the geometry since.
            unsafe { self.geometry.issue(&drawn, be, topology, layout.stride) };
        } else {
            let group = &self.geometry.group;
            ahead::draw(
                rsx,
                group,
                &layout,
                primitive,
                topology,
                triangles,
                self.frames,
            );
        }
        clock.stage(4);

        self.guest_draws += u32::from(self.pipeline.fixed == 0);
        let mut mem = Watched(&memory);
        let mut world = super::world(be, &mut mem, self.frames);
        if let Some(z) = depth.filter(|_| state.depth_test != 0 && state.depth_write != 0) {
            self.held.wrote_depth(&mut world, z, sf.zeta_pitch);
        }
        if state.color_mask != 0 {
            self.held.wrote_colour(&mut world, targets, true);
        }
        let last = &mut self.last;
        last.settled = last.valid && self.pipeline.fx == 0 && self.units.settled();
        (last.serial, last.size, last.blend) = (self.held.serial(), self.size, blend);
        // Its own write does not make the copy it read an old one.
        for slot in self.units.own.drain(..) {
            self.held.own_copy_kept(slot);
        }
        Ok(())
    }

    /// The two rows after the transform constants: window coordinates into clip space, as a scale
    /// and an offset, whose last lanes are the wind.
    fn epilogue(
        &self,
        rsx: &Rsx,
        sf: &Surface,
        state: &RenderState,
        [w, h]: [f32; 2],
    ) -> [[f32; 4]; 2] {
        let [time, strength] = WIND.each_ref().map(|v| v.load(Relaxed));
        // Only an array marked as foliage sways, each with its own height and anchor. It is known
        // by where attribute 0 is and its format (effects reuse a scratch offset in another), and by
        // where its indices start: the meshes of a level share one buffer. Told even of a program
        // that does not sway, which may mark one.
        let array = if strength == 0 {
            0
        } else {
            let group = &self.geometry.group;
            let index = if group.indexed.is_empty() {
                0
            } else {
                let ia = rsx.index_array();
                ia.offset ^ ia.location << 31
            };
            (rsx.reg(0x1680)
                ^ rsx.reg(0x1740).wrapping_mul(0x9E37_79B1)
                ^ index.wrapping_mul(0x85EB_CA77)
                ^ group.first().wrapping_mul(0xC2B2_AE3D))
                | 1
        };
        let sway = wind_set::draw(array, self.pipeline.wind as u8, strength);
        let mut scale = [1.0, 1.0, 1.0, f32::from_bits(sway)];
        let mut offset = [0.0, 0.0, 0.0, f32::from_bits(time)];
        let vp = rsx.viewport();
        if vp.scale[0] != 0.0 || vp.translate[0] != 0.0 {
            let half = [w * 0.5, h * 0.5];
            scale[0] = vp.scale[0] / half[0];
            scale[1] = -(vp.scale[1] / half[1]);
            scale[2] = vp.scale[2];
            // Quest for Booty draws its last passes, each with a viewport of its own from 0, into
            // a window that starts at row 8 of the display buffer.
            let [x, y] = rsx.window_offset().map(f32::from);
            offset[0] = (vp.translate[0] + x - half[0]) / half[0];
            offset[1] = -((vp.translate[1] + y - half[1]) / half[1]);
            offset[2] = vp.translate[2];
        }
        // The constant part of a polygon offset, in steps of the guest's depth format. A host adds
        // it in steps of its own float format at the triangle's depth, thousands of times less near
        // the front, and shadow casters shadowed themselves. The slope's part stays the host's.
        if !self.options.host_bias && state.poly_bias != 0.0 {
            let steps = if sf.depth_format == Z16 {
                65_536.0
            } else {
                16_777_216.0
            };
            offset[2] += state.poly_bias * (1.0 / steps);
        }
        [scale, offset]
    }

    /// Tells a tool of the draw.
    fn tell(
        &mut self,
        target: usize,
        state: &RenderState,
        handles: &[u32; MAX_TEXTURES],
        mask: u32,
    ) {
        let observer = OBSERVER.load(Acquire);
        if observer.is_null() || self.pipeline.fixed != 0 {
            return;
        }
        let names: Option<[u64; MAX_TEXTURES]> = self.textures.pack().dumping().then(|| {
            std::array::from_fn(|u| {
                if mask >> u & 1 == 0 {
                    0
                } else {
                    self.textures.name(handles[u])
                }
            })
        });
        let to = &self.held.colour()[target];
        let constants = self
            .shaders
            .programs
            .fragment()
            .map_or(&[][..], |f| &f.constants);
        let info = Info {
            hash: self.pipeline.hash,
            constants: constants.as_ptr(),
            n_constants: constants.len() as u32,
            target_w: to.w,
            target_h: to.h,
            blend: u32::from(state.blend_enable != 0),
            from_gpu: mask & self.units.from_gpu,
            vertex_constants: self.vertex.constants().as_ptr(),
            n_vertex_constants: NUM_CONSTANTS as u32,
            names: names.as_ref().map_or(null(), |n| n.as_ptr()),
        };
        // SAFETY: only `Observer`s are stored there, and `info` and what it points to live through
        // the call.
        unsafe { std::mem::transmute::<*mut (), Observer>(observer)(&raw const info) };
    }

    /// Clears a depth buffer that nothing has cleared yet, both its planes: what a title never
    /// clears is still tested against something.
    pub(super) fn first_clear(&mut self, depth: usize) {
        let z = &self.held.depth()[depth];
        if z.cleared {
            return;
        }
        if let Some(f) = self.be.clear_depth_stencil {
            // SAFETY: the live backend's function with its own `user` and a handle it gave.
            unsafe { f(self.be.user, z.handle, CLEAR_DEPTH | CLEAR_STENCIL, 1.0, 0) };
        }
        self.held.cleared_depth(depth, true);
    }

    fn bind_targets(&mut self, targets: &[usize], depth: Option<usize>, state: &RenderState) {
        if let Some(z) = depth {
            self.first_clear(z);
        }
        let depth = depth.map(|z| self.held.depth()[z]);
        if let Some(z) = &depth
            && state.color_mask != 0
            && (state.depth_test | state.stencil_enable) != 0
            && !scales().as_scene(z.w, z.h)
            // The backend sends it back to the scene's scale.
            && self.said.shadow_size.first(8)
        {
            let to = &self.held.colour()[targets[0]];
            eprintln!(
                "[rsx engine] colour pass over shadow-size depth {}:0x{:08X} {}x{}: colour \
                 0x{:08X} {}x{} mask {:08X}, frame {}",
                z.location,
                z.offset,
                z.w,
                z.h,
                to.offset,
                to.w,
                to.h,
                state.color_mask,
                self.frames
            );
        }
        let srgb = self.pipeline.srgb != 0;
        let mut handles = [0; MAX_COLOR_TARGETS];
        for (handle, &slot) in handles.iter_mut().zip(targets) {
            let c = &self.held.colour()[slot];
            *handle = c.handle;
            if state.color_mask != 0 && c.srgb != srgb {
                self.held.packs_srgb(slot, srgb);
            }
        }
        let be = self.be;
        // SAFETY: the live backend's functions with its own `user` and handles it gave.
        unsafe {
            if let Some(f) = be.bind_targets {
                let depth = depth.map_or(0, |z| z.handle);
                f(be.user, handles.as_ptr(), targets.len() as u32, depth);
            }
            if let Some(f) = be.bind_pipeline {
                f(be.user, self.pipeline.handle);
            }
        }
    }

    /// What a draw sets outside its pipeline.
    fn dynamic_state(&mut self, rsx: &Rsx, state: &RenderState, target: usize) {
        let be = self.be;
        // CONSTANT_COLOR and CONSTANT_ALPHA factors, and one less them. A Crack in Time writes a
        // material's flag into its G-buffer's alpha with one.
        let factors = [state.sf_rgb, state.df_rgb, state.sf_a, state.df_a];
        let constant = state.blend_enable != 0 && factors.iter().any(|f| f & 0x8000 != 0);
        let colour = rsx.reg(BLEND_COLOUR);
        // SAFETY: the live backend's functions with its own `user`; the colour outlives the call.
        unsafe {
            if let Some(f) = be.set_stencil_ref {
                f(be.user, rsx.reg(0x334) & 0xFF);
            }
            // A 4x surface shades once a pixel, and is drawn at its samples ([`grid`]).
            if let Some(f) = be.set_half_rate {
                f(be.user, u32::from(grid(rsx) == (2, 2)));
            }
            if let Some(f) = be.set_depth_bounds {
                let [least, most] = super::bounds::raw(rsx);
                f(be.user, least, most);
            }
            if let Some(f) = be.set_depth_bias {
                let bias = if self.options.host_bias {
                    state.poly_bias
                } else {
                    0.0
                };
                f(be.user, bias, state.poly_scale);
            }
            if let Some(f) = be.set_blend_color.filter(|_| constant) {
                f(be.user, rgba(colour).as_ptr());
            }
        }
        if !constant || be.set_blend_color.is_none() {
            return;
        }
        let used = [
            factors[0] << 16 | factors[1],
            factors[2] << 16 | factors[3],
            colour,
        ];
        if self.said.blends.len() < 24 && !self.said.blends.contains(&used) {
            self.said.blends.push(used);
            eprintln!(
                "[rsx engine] blend constant {colour:08X}: colour factors {:04X},{:04X} alpha \
                 {:04X},{:04X}, target 0x{:08X}",
                factors[0],
                factors[1],
                factors[2],
                factors[3],
                self.held.colour()[target].offset
            );
        }
    }
}
