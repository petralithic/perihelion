//! The game's program pairs and the pipelines its draws use. A pair has a pipeline for each topology
//! it has drawn, built by threads of its own ([`builders`]): the driver's compiler takes from
//! milliseconds to over a second for one, which stopped the whole game when a new effect or material
//! first appeared. A draw whose pipeline isn't there yet is left out and tries again, or waits for it
//! ([`Mode`]); [`hold`] keeps frames with draws left out off the screen.
//!
//! A pair whose texture modes come from constants also gets specialisations: the same program with
//! the modes its draws use written in, which run faster. Nothing waits for one of those.
//!
//! The thread that draws is the only one that asks for anything here.

mod builders;
pub mod ffi;
mod gpu;
mod hold;
mod shaders;
mod state;

#[cfg(test)]
mod tests;

pub use builders::Load;

use super::lists::ffi as lists;
use super::lists::programs::Record;
use super::lists::transform_first;
use super::lists::variants::{MAX_WORDS, Variant};
use crate::rsx::draw::render_state::RenderState;
use crate::rsx::rt::{self, PsClass};
use crate::rsx::shader_cache::Id;
use crate::rsx::{fp_texmode, frame_fx, fx_half, motion, outside, shader_keys, velocity};
use ash::vk;
use builders::{Builders, Job};
use hold::Hold;
use shaders::{Build, Pair, Shader, Stage, Translation, Vertex, ids};
use state::{Clamp, Shape, TOPOLOGIES};
use std::ffi::{CStr, CString};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// The engine retires its own at 8192, its helpers and the twins take some more, and there are as
/// many again for specialisations.
const MOST: usize = 2 * (8192 + 256);
const MOST_SPECIAL: usize = 8192;
/// The specialisations of a pair: a unit read with and without sRGB, say.
const SPECIAL: usize = 4;
/// The bytes of the vertex constants: 512, and the viewport's transform.
const VERTEX_BLOCK: u32 = (512 + 2) * 16;
/// The bytes of the frame inputs after a program's own constants (`RSX_FX_PARAMS`).
const FRAME_PARAMETERS: u32 = 48 * 16;
const UNITS: u32 = 16;
/// How often a pipeline the driver could not make is tried.
const TRIES: u8 = 3;

/// The cache a pipeline goes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cache {
    /// The builder's of this number: a driver locks one for a whole compile.
    Worker(usize),
    Main,
    /// Only when the main one has it: `PIPELINE_COMPILE_REQUIRED` otherwise.
    MainAlone,
}

/// A pipeline that was built before a draw asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ahead {
    None,
    /// Ask again.
    Building,
    /// It is the caller's now. `listed`: the list of this run has it.
    Ready {
        pipeline: u64,
        listed: bool,
    },
}

/// The driver and the caches, as the pairs use them. Any thread.
trait Maker: Send + Sync {
    /// Whether the program was translated before.
    fn is_cached(&self, hlsl: &CStr, stage: Stage, words: &mut [u32]) -> bool;
    /// A module of the program, translated in `words`.
    fn shader(&self, hlsl: &CStr, stage: Stage, words: &mut [u32]) -> Result<(u64, Id), String>;
    /// The variant's pipeline, with these modules (vertex, fragment).
    fn pipeline(&self, v: &Variant, modules: [u64; 2], cache: Cache) -> Result<u64, vk::Result>;
    fn ahead(&self, v: &Variant) -> Ahead;
    /// A draw has the variant, for the list. `compiled`: the cache's file may lack it.
    fn made(&self, v: &Variant, compiled: bool);
    /// Nothing uses these.
    fn destroy_shader(&self, module: u64);
    fn destroy_pipeline(&self, pipeline: u64);
    /// Destroys it once the GPU is done with it.
    fn retire(&self, pipeline: u64);
    /// Once a frame. `more`: the builders' caches have more than the main one. Whether it has it all
    /// now.
    fn frame(&self, more: bool) -> bool;
}

/// `APH_ASYNC_PIPELINES`: what a draw does when its pipeline isn't there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// `0`: builds it itself.
    Here,
    /// The default: it is left out.
    Skip,
    /// `wait`: waits for it. Nothing is left out but while the title screen is held for the compile
    /// before play, whose progress bar a wait would freeze.
    Wait,
}

#[derive(Clone, Copy, Debug)]
struct Settings {
    mode: Mode,
    /// Every new pipeline goes to the builders, even one the driver's cache has: `MoltenVK` compiles
    /// the Metal library for those too. `APH_ASYNC_PIPELINES_ALL=0` tries the cache first.
    all: bool,
    /// The driver can say whether its cache has a pipeline without building it.
    asks_cache: bool,
    clamp: Clamp,
    /// `RSX_FP_TEXMODE_SPEC=0`: no specialisations.
    special: bool,
    /// `APH_LOAD_STATS=1`: tell of slow builds on the thread that draws.
    tell_slow: bool,
}

/// A pair. It stays where it is until the pair
/// is released.
#[repr(C)]
#[derive(Default)]
pub struct Program {
    /// Its SPIR-V's names, 0 until it is translated.
    pub(in crate::rsx::vulkan) vertex: AtomicU64,
    pub(in crate::rsx::vulkan) fragment: AtomicU64,
    /// By topology, 0 for one not there yet.
    pub(in crate::rsx::vulkan) pipelines: [AtomicU64; TOPOLOGIES.len()],
    pub(in crate::rsx::vulkan) state: RenderState,
    pub(in crate::rsx::vulkan) stride: u32,
    pub(in crate::rsx::vulkan) targets: u32,
    /// 1 when they are half floats.
    pub(in crate::rsx::vulkan) floats: u32,
    /// It blends with the blend constant.
    pub(in crate::rsx::vulkan) blend_constant: u32,
    /// The fragment program reads the pixel's position, baked at the scene's scale.
    pub(in crate::rsx::vulkan) position: u32,
    /// The bytes of the reordered constant block its vertex program reads, 0 when it isn't reordered.
    pub(in crate::rsx::vulkan) constants: u32,
    /// The frame inputs its fragment program declares ([`frame_fx`]), and the units it keeps.
    pub(in crate::rsx::vulkan) inputs: u32,
    pub(in crate::rsx::vulkan) keeps: u32,
    /// The bytes of frame parameters after the texture modes.
    pub(in crate::rsx::vulkan) parameters: u32,
    /// It reads the half-resolution passes' result.
    pub(in crate::rsx::vulkan) half: u32,
    /// It reads the frame's motion.
    pub(in crate::rsx::vulkan) motion: u32,
    /// It reads an upscaler's picture of the frame.
    pub(in crate::rsx::vulkan) upscaled: u32,
    /// The units whose texture modes come from the constants: a draw may use a specialisation.
    pub(in crate::rsx::vulkan) units: u32,
    /// Ray tracing: it captures its triangles; its fragment program files rays; or it only reads and
    /// writes the exchange.
    pub(in crate::rsx::vulkan) captures: u32,
    pub(in crate::rsx::vulkan) traces: u32,
    pub(in crate::rsx::vulkan) exchanges: u32,
    /// Handles: the pass that only files its rays, and the pair without the capture. A vertex
    /// program that can write a buffer made the game's draws about 2.5 times slower on Apple GPUs.
    pub(in crate::rsx::vulkan) request: AtomicU32,
    pub(in crate::rsx::vulkan) plain: AtomicU32,
    /// The pair that also writes where each pixel moved, and the constants it reads of last frame's.
    pub(in crate::rsx::vulkan) velocity: AtomicU32,
    pub(in crate::rsx::vulkan) past: u32,
    /// Its fragment program reads what those wrote.
    pub(in crate::rsx::vulkan) reads_velocity: u32,
}

/// What a pair is made for beside its texts and state.
#[derive(Clone, Copy, Default)]
struct Role {
    /// [`Program::constants`], and [`Program::past`].
    constants: u32,
    past: u32,
    captures: bool,
    class: Option<PsClass>,
}

/// What the device can do.
#[derive(Clone, Copy, Debug, Default)]
pub struct Can {
    /// Fragment programs may write buffers.
    pub write: bool,
    /// Both constant blocks fit one range.
    pub velocity: bool,
    pub trace: bool,
}

struct Ask<'a> {
    vertex: &'a CStr,
    fragment: &'a CStr,
    shape: Shape,
    can: Can,
}

/// A pair's programs.
enum Code {
    Translating(Arc<Translation>, Option<Box<Record>>),
    Made(Pair),
    Failed,
}

/// A pair's pipeline for a topology, until it is there.
#[derive(Default)]
struct Wanted {
    build: Option<Arc<Build>>,
    /// The draws left out meanwhile.
    skipped: u32,
    failed: u8,
}

struct Entry {
    program: Arc<Program>,
    shape: Shape,
    code: Code,
    wanted: [Wanted; TOPOLOGIES.len()],
    /// The fragment program, while there is room for another specialisation.
    source: Option<CString>,
    /// By the units' classes.
    special: [Option<([u8; UNITS as usize], u32)>; SPECIAL],
}

/// Counted for `RSX_ENG_STATS`: the first four since the last look, the rest since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Spent {
    /// Translated on the thread that draws, and its microseconds.
    translated: u64,
    translated_us: u64,
    /// Built there.
    built: u64,
    built_us: u64,
    /// By the builders.
    translated_behind: u64,
    built_behind: u64,
    /// There now.
    special: u64,
}

impl std::fmt::Display for Spent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ms = |us: u64| us as f64 / 1000.0;
        writeln!(
            f,
            "[RSX vulkan] shader translations {} ({:.1} ms), pipeline variants {} ({:.1} ms)",
            self.translated,
            ms(self.translated_us),
            self.built,
            ms(self.built_us)
        )?;
        write!(
            f,
            "[RSX vulkan] since start: background translations {}, background pipelines {}, texture-mode \
             specialisations {}",
            self.translated_behind, self.built_behind, self.special
        )
    }
}

/// What came of asking for a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// 0: the draw does without.
    Done(u64),
    /// Ask again in a moment.
    Wait,
}

const NONE: Step = Step::Done(0);

struct Programs {
    maker: Arc<dyn Maker>,
    settings: Settings,
    builders: Builders,
    hold: Hold,
    pairs: Vec<Option<Entry>>,
    /// Handles to use again.
    free: Vec<u32>,
    words: Vec<u32>,
    spent: Spent,
    /// [`Spent::built_behind`] when the main cache last had it all.
    merged: u64,
    said_full: bool,
}

/// Messages of a kind stop after 40 but for every 64th.
const fn tells(n: u64) -> bool {
    n <= 40 || n.is_multiple_of(64)
}

fn micros(from: Instant) -> u64 {
    u64::try_from(from.elapsed().as_micros()).unwrap_or(u64::MAX)
}

fn has(text: &CStr, what: &str) -> bool {
    text.to_str().is_ok_and(|t| t.contains(what))
}

/// It hides what is behind it: opaque and written to the depth.
fn is_solid(s: &RenderState) -> bool {
    s.depth_test != 0
        && s.depth_write != 0
        && s.color_mask != 0
        && (s.blend_enable == 0 || (s.sf_rgb, s.df_rgb) == (1, 0))
}

impl Programs {
    fn new(maker: Arc<dyn Maker>, settings: Settings, builders: Builders, hold: Hold) -> Self {
        Self {
            maker,
            settings,
            builders,
            hold,
            pairs: Vec::new(),
            free: Vec::new(),
            words: vec![0; MAX_WORDS as usize],
            spent: Spent::default(),
            merged: 0,
            said_full: false,
        }
    }

    /// Whether draws are left out rather than wait.
    fn skips(&self) -> bool {
        match self.settings.mode {
            Mode::Here => false,
            Mode::Skip => true,
            Mode::Wait => crate::prewarm::ffi::held(),
        }
    }

    fn entry(&self, handle: u32) -> Option<&Entry> {
        self.pairs.get(handle.checked_sub(1)? as usize)?.as_ref()
    }

    fn program(&self, handle: u32) -> Option<&Arc<Program>> {
        self.entry(handle).map(|e| &e.program)
    }

    /// Makes a pair and the twins it needs. Its handle, 0 when it can't be made.
    fn create(&mut self, ask: &Ask) -> u32 {
        let state = &ask.shape.state;
        let mut vertex = ask.vertex.to_bytes().to_vec();
        let constants = transform_first(&mut vertex).unwrap_or(0);
        let Ok(vertex) = CString::new(vertex) else {
            return 0;
        };
        let class = ask.can.trace.then(|| rt::ps_class(ask.fragment.to_bytes()));
        let traces = class == Some(PsClass::Trace);
        let captured = (ask.can.trace
            && !traces
            && rt::enabled()
            && is_solid(state)
            && state.alpha_test_enable == 0
            && !has(ask.fragment, "discard")
            && !has(ask.fragment, "clip("))
        .then(|| rt::captured(&vertex))
        .flatten();

        let role = Role {
            constants,
            captures: captured.is_some(),
            class,
            past: 0,
        };
        let first = captured.as_deref().unwrap_or(&vertex);
        let handle = self.add(ask, first, ask.fragment, state, role);
        if handle == 0 {
            return 0;
        }
        let twin = Role {
            constants,
            ..Role::default()
        };
        let plain = if role.captures {
            self.add(ask, &vertex, ask.fragment, state, twin)
        } else {
            0
        };
        let request = if traces {
            // The same coverage, with nothing written to the targets.
            let quiet = RenderState {
                color_mask: 0,
                color_mask_mrt: 0,
                blend_enable: 0,
                blend_mrt: 0,
                depth_write: 0,
                s_write_mask: 0,
                ..*state
            };
            self.add(ask, &vertex, ask.fragment, &quiet, twin)
        } else {
            0
        };
        let velocity = self.add_velocity(ask, &vertex, constants, traces);
        if let Some(p) = self.program(handle) {
            p.plain.store(plain, Relaxed);
            p.request.store(request, Relaxed);
            p.velocity.store(velocity, Relaxed);
        }
        handle
    }

    /// The twin that runs the vertex program on last frame's constants too. Only with the constants
    /// reordered, and only while motion blur asks: pairs made before that draw without.
    fn add_velocity(&mut self, ask: &Ask, vertex: &CStr, constants: u32, traces: bool) -> u32 {
        let state = &ask.shape.state;
        // The buffer keeps the nearest fragment, by a depth that is smaller when nearer.
        let nearer = matches!(
            state::compare(state.depth_func),
            vk::CompareOp::LESS | vk::CompareOp::LESS_OR_EQUAL
        );
        if !(ask.can.velocity
            && ask.can.write
            && constants != 0
            && velocity::wanted()
            && !has(ask.fragment, "rsx_velocity")
            && !traces
            && is_solid(state)
            && nearer)
        {
            return 0;
        }
        let text = vertex.to_string_lossy();
        let patched =
            velocity::patch_vs(&text).zip(velocity::patch_ps(&ask.fragment.to_string_lossy()));
        let Some((Ok(vs), Ok(ps))) = patched.map(|(v, p)| (CString::new(v), CString::new(p)))
        else {
            return 0;
        };
        let role = Role {
            constants: VERTEX_BLOCK,
            past: velocity::constants_read(&text),
            ..Role::default()
        };
        self.add(ask, &vs, &ps, state, role)
    }

    fn add(
        &mut self,
        ask: &Ask,
        vertex: &CStr,
        fragment: &CStr,
        state: &RenderState,
        role: Role,
    ) -> u32 {
        if !self.has_room() {
            if !std::mem::replace(&mut self.said_full, true) {
                eprintln!("[RSX vulkan] engine: pipeline table full ({MOST}); draws dropped");
            }
            return 0;
        }
        shader_keys::kick(); // new programs may have come into memory
        let Some(code) = self.code(vertex, fragment) else {
            return 0;
        };
        let shape = Shape {
            state: *state,
            ..ask.shape
        };
        let text = fragment.to_string_lossy();
        let (inputs, keeps) = frame_fx::program_inputs(&text, ask.can.write, UNITS);
        let units = if self.settings.special && text.contains("rsx_texmode(") {
            u32::from(fp_texmode::units(&text))
        } else {
            0
        };
        let flag = u32::from;
        let program = Program {
            position: flag(text.contains("input.position")),
            constants: role.constants,
            inputs,
            keeps,
            parameters: if text.contains("rsx_fx_params") {
                FRAME_PARAMETERS
            } else {
                0
            },
            half: flag(fx_half::reads(&text)),
            motion: flag(motion::reads(&text)),
            upscaled: flag(outside::reads(&text)),
            units,
            captures: flag(role.captures),
            traces: flag(role.class == Some(PsClass::Trace)),
            exchanges: flag(role.class == Some(PsClass::Exchange)),
            past: role.past,
            reads_velocity: flag(text.contains("rsx_velocity")),
            ..Program::default()
        };
        let source = (units != 0).then(|| fragment.to_owned());
        self.insert(Entry::new(program, shape, code, source))
    }

    /// Translated now, or by the builders when draws are left out and a program is new: glslang takes
    /// several milliseconds for each, and a new area brings dozens at once.
    fn code(&mut self, vertex: &CStr, fragment: &CStr) -> Option<Code> {
        let mut record = None;
        if self.skips() && !self.builders.are_off() {
            let words = &mut self.words;
            let known = self.maker.is_cached(vertex, Stage::Vertex, words)
                && self.maker.is_cached(fragment, Stage::Fragment, words);
            if !known {
                record = lists::claim();
                let job = Translation::new(Vertex::Text(vertex.to_owned()), fragment.to_owned());
                let job = Arc::new(job);
                if self
                    .builders
                    .queue(&self.maker, Job::Translate(Arc::clone(&job)))
                {
                    return Some(Code::Translating(job, record.map(Box::new)));
                }
            }
        }
        let vertex = self.translate(vertex, Stage::Vertex)?;
        let fragment = self.translate(fragment, Stage::Fragment)?;
        let pair = [vertex, fragment];
        if let Some(record) = record.or_else(lists::claim) {
            lists::add_program(record, ids(&pair));
        }
        Some(Code::Made(pair))
    }

    fn translate(&mut self, hlsl: &CStr, stage: Stage) -> Option<Arc<Shader>> {
        let from = Instant::now();
        let made = Shader::new(&self.maker, hlsl, stage, &mut self.words, "");
        self.spent.translated += 1;
        self.spent.translated_us += micros(from);
        made
    }

    const fn has_room(&self) -> bool {
        !self.free.is_empty() || self.pairs.len() < MOST
    }

    fn insert(&mut self, e: Entry) -> u32 {
        let handle = self.free.pop().unwrap_or_else(|| {
            self.pairs.push(None);
            self.pairs.len() as u32
        });
        self.pairs[handle as usize - 1] = Some(e);
        handle
    }

    /// Forgets a pair with its twins and specialisations. What a thread or the GPU still uses goes
    /// when they are done.
    fn release(&mut self, handle: u32) {
        let Some(at) = (handle as usize).checked_sub(1) else {
            return;
        };
        let Some(e) = self.pairs.get_mut(at).and_then(Option::take) else {
            return;
        };
        self.free.push(handle);
        for p in &e.program.pipelines {
            let pipeline = p.load(Relaxed);
            if pipeline != 0 {
                self.maker.retire(pipeline);
            }
        }
        for (_, special) in e.special.into_iter().flatten() {
            self.spent.special -= 1;
            self.release(special);
        }
        for twin in [&e.program.request, &e.program.plain, &e.program.velocity] {
            self.release(twin.load(Relaxed));
        }
    }

    /// Stops the builders and releases every pair.
    fn close(mut self) {
        self.builders.stop();
        for handle in 1..=self.pairs.len() as u32 {
            self.release(handle);
        }
    }

    /// The pair's pipeline for a topology. `optional`: the draw has another to use, so this one is
    /// never waited for, nor built on this thread while there are builders.
    fn pipeline(&mut self, handle: u32, topology: usize, optional: bool) -> Step {
        let skips = self.skips();
        let waits = !optional && (!skips || self.hold.waits());
        let Self {
            maker,
            settings,
            builders,
            hold,
            pairs,
            spent,
            ..
        } = self;
        let entry = (handle as usize)
            .checked_sub(1)
            .and_then(|at| pairs.get_mut(at)?.as_mut());
        let Some(e) = entry.filter(|_| topology < TOPOLOGIES.len()) else {
            return NONE;
        };
        let there = e.program.pipelines[topology].load(Relaxed);
        if there != 0 {
            return Step::Done(there);
        }
        let mut not_yet = |wanted: &mut Wanted| {
            if waits {
                return Step::Wait;
            }
            wanted.skipped += 1;
            if !optional {
                hold.skip();
            }
            NONE
        };

        let wanted = &mut e.wanted[topology];
        e.code.settle(&e.program, spent);
        let pair = match &e.code {
            Code::Translating(..) => return not_yet(wanted),
            Code::Failed => return NONE,
            Code::Made(pair) => pair,
        };
        let ready = |pipeline| {
            e.program.pipelines[topology].store(pipeline, Relaxed);
            Step::Done(pipeline)
        };

        if let Some(job) = &wanted.build {
            let Some((made, ms)) = job.made.get() else {
                return not_yet(wanted);
            };
            spent.built_behind += 1;
            let pipeline = made.as_ref().map(shaders::Pipeline::take);
            let step = if let Some(pipeline) = pipeline {
                maker.made(&job.variant, true);
                if tells(spent.built_behind) {
                    eprintln!(
                        "[RSX vulkan] new pipeline compiled in the background in {ms} ms, {} draws \
                         skipped meanwhile ({} so far)",
                        wanted.skipped, spent.built_behind
                    );
                }
                ready(pipeline)
            } else {
                eprintln!("[RSX vulkan] engine: vkCreateGraphicsPipelines failed (background)");
                wanted.failed += 1;
                NONE
            };
            wanted.build = None;
            return step;
        }
        if wanted.failed >= TRIES {
            return NONE;
        }

        let v = e.shape.variant(ids(pair), topology, settings.clamp);
        match maker.ahead(&v) {
            Ahead::Building => return not_yet(wanted),
            Ahead::Ready { pipeline, listed } => {
                if !listed {
                    maker.made(&v, true);
                }
                return ready(pipeline);
            }
            Ahead::None => {}
        }

        let queue = |builders: &mut Builders, wanted: &mut Wanted| {
            let job = Arc::new(Build::new(v, pair.clone()));
            let queued = builders.queue(maker, Job::Build(Arc::clone(&job)));
            if queued {
                wanted.build = Some(job);
                wanted.skipped = 0;
            }
            queued
        };
        let has_builders = settings.mode != Mode::Here;
        if optional && has_builders {
            // Never ahead of one a draw waits for.
            if !builders.load.is_active() {
                queue(builders, wanted);
            }
            return NONE;
        }
        // While a builder compiles, this thread makes none: the driver runs one creation at a time,
        // and even a look in its cache waited a whole background compile out (166 ms).
        let straight =
            (skips && settings.all) || (settings.asks_cache && builders.load.is_active());
        if has_builders && straight && queue(builders, wanted) {
            return not_yet(wanted);
        }
        // The queue is full.
        if skips && settings.all && !builders.are_off() && !waits {
            return not_yet(wanted);
        }

        let from = Instant::now();
        let modules = pair.each_ref().map(|s| s.module);
        let mut here = |cache| {
            let made = maker.pipeline(&v, modules, cache);
            if made != Err(vk::Result::PIPELINE_COMPILE_REQUIRED) {
                spent.built += 1;
                spent.built_us += micros(from);
            }
            made
        };
        if has_builders && settings.asks_cache && !builders.are_off() {
            match here(Cache::MainAlone) {
                Ok(pipeline) => {
                    maker.made(&v, false);
                    return ready(pipeline);
                }
                Err(vk::Result::PIPELINE_COMPILE_REQUIRED) if queue(builders, wanted) => {
                    return not_yet(wanted);
                }
                Err(_) => {}
            }
        }
        let made = here(Cache::Main);
        let us = micros(from);
        if settings.tell_slow && us >= 20_000 {
            let ms = us as f64 / 1e3;
            eprintln!("[RSX vulkan] [pipe-slow] render-thread pipeline build {ms:.1} ms");
        }
        if let Ok(pipeline) = made {
            maker.made(&v, true);
            ready(pipeline)
        } else {
            eprintln!("[RSX vulkan] engine: vkCreateGraphicsPipelines failed");
            wanted.failed += 1;
            NONE
        }
    }

    /// The pipeline of the pair's specialisation for a draw's texture modes, once it is built, and
    /// its fragment program's name. `modes` are the draw's `fp_texp` constants, `unorm` the units
    /// whose texture holds values in [0, 1].
    fn special(
        &mut self,
        handle: u32,
        topology: usize,
        modes: &[f32; 64],
        unorm: u16,
    ) -> Option<(u64, u64)> {
        let units = self.program(handle)?.units as u16;
        let class = fp_texmode::classify(modes, units, unorm);
        if class == [0; UNITS as usize] {
            return None;
        }
        let mut made = self.entry(handle)?.special.iter().flatten();
        let made = made.find(|(c, _)| *c == class).map(|(_, special)| *special);
        let special = match made {
            Some(special) => special,
            None => self.specialise(handle, class)?,
        };
        let Step::Done(pipeline) = self.pipeline(special, topology, true) else {
            return None;
        };
        let name = self.program(special)?.fragment.load(Relaxed);
        (pipeline != 0).then_some((pipeline, name))
    }

    /// Another specialisation of a pair, when it has room for one.
    fn specialise(&mut self, handle: u32, class: [u8; UNITS as usize]) -> Option<u32> {
        let at = handle as usize - 1;
        // Work nothing waits for: only while the builders are idle.
        let behind = self.settings.mode != Mode::Here;
        if !self.has_room()
            || self.spent.special >= MOST_SPECIAL as u64
            || behind && self.builders.load.is_active()
        {
            return None;
        }
        let e = self.pairs[at].as_mut()?;
        let free = e.special.iter().position(Option::is_none)?;
        e.code.settle(&e.program, &mut self.spent); // it shares the vertex module
        let Code::Made([vertex, _]) = &e.code else {
            return None;
        };
        let vertex = Arc::clone(vertex);
        let source = e.source.as_ref()?.to_str().ok();
        let text = source.and_then(|s| fp_texmode::specialize(s, &class));
        let Some(text) = text.and_then(|t| CString::new(t).ok()) else {
            e.source = None; // not the decompiler's form: it never can be
            return None;
        };
        let (shape, constants) = (e.shape, e.program.constants);

        let code = if behind {
            let job = Arc::new(Translation::new(Vertex::Made(vertex), text));
            if !self
                .builders
                .queue(&self.maker, Job::Translate(Arc::clone(&job)))
            {
                return None;
            }
            Code::Translating(job, None)
        } else if let Some(fragment) = self.translate(&text, Stage::Fragment) {
            Code::Made([vertex, fragment])
        } else {
            self.pairs[at].as_mut()?.source = None;
            return None;
        };
        let program = Program {
            constants,
            ..Program::default()
        };
        let special = self.insert(Entry::new(program, shape, code, None));
        self.spent.special += 1;
        let e = self.pairs[at].as_mut()?;
        e.special[free] = Some((class, special));
        if e.special.iter().all(Option::is_some) {
            e.source = None;
        }
        Some(special)
    }

    /// Once a frame: the driver's cache is saved when it is time to.
    fn frame(&mut self) {
        let built = self.spent.built_behind;
        if self.maker.frame(self.merged != built) {
            self.merged = built;
        }
    }

    /// At each present: whether to keep the last complete frame up.
    fn present(&mut self) -> bool {
        let never = self.settings.mode == Mode::Wait;
        self.hold.present(crate::prewarm::ffi::held(), never)
    }

    fn spent(&mut self) -> Spent {
        let now = self.spent;
        self.spent = Spent {
            translated: 0,
            translated_us: 0,
            built: 0,
            built_us: 0,
            ..now
        };
        now
    }
}

impl Entry {
    fn new(mut program: Program, shape: Shape, code: Code, source: Option<CString>) -> Self {
        program.state = shape.state;
        program.stride = shape.stride;
        program.targets = shape.targets;
        program.floats = shape.floats.into();
        program.blend_constant = state::blends_with_constant(&shape.state).into();
        if let Code::Made(pair) = &code {
            program.name(pair);
        }
        Self {
            program: Arc::new(program),
            shape,
            code,
            wanted: Default::default(),
            source,
            special: Default::default(),
        }
    }
}

impl Program {
    fn name(&self, pair: &Pair) {
        let [vertex, fragment] = ids(pair).map(|id| id.parts().0);
        self.vertex.store(vertex, Relaxed);
        self.fragment.store(fragment, Relaxed);
    }
}

impl Code {
    /// Takes what the builders translated, once they have.
    fn settle(&mut self, program: &Program, spent: &mut Spent) {
        let Self::Translating(job, record) = self else {
            return;
        };
        let Some((made, ms)) = job.made.get() else {
            return;
        };
        let Some(pair) = made.clone() else {
            *self = Self::Failed; // it was said why
            return;
        };
        program.name(&pair);
        if let Some(record) = record.take() {
            lists::add_program(*record, ids(&pair));
        }
        spent.translated_behind += 1;
        if tells(spent.translated_behind) {
            eprintln!(
                "[RSX vulkan] new programs translated in the background in {ms} ms ({} so far)",
                spent.translated_behind
            );
        }
        *self = Self::Made(pair);
    }
}
