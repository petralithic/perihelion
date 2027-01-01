//! The game's program pairs, as the engine and the start have them.

use super::builders::{self, Builders};
use super::gpu::Gpu;
use super::hold::Hold;
use super::state::{Clamp, SLOTS, Shape, TARGETS};
use super::{Ask, Can, Mode, Program, Programs, Settings, Spent, Step, has};
use crate::rsx::draw::coherence::{BE_FP16, BE_RGBA8};
use crate::rsx::draw::render_state::RenderState;
use crate::rsx::vulkan::pipelines::{self, Pipelines};
use crate::rsx::vulkan::start::events::keep_responsive;
use std::ffi::{CStr, c_int};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

static OPEN: Mutex<Option<Programs>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Programs) -> R) -> Option<R> {
    OPEN.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_mut()
        .map(f)
}

fn setting(name: &str) -> Option<String> {
    pipelines::setting(name)
}

fn number(name: &str) -> Option<u32> {
    setting(name)?.trim().parse().ok()
}

/// Not off by a leading 0.
fn is_on(name: &str) -> bool {
    !setting(name).is_some_and(|v| v.starts_with('0'))
}

/// With the pipelines and their caches just opened.
pub fn open(at: &Arc<Pipelines>, clamps: bool, asks_cache: bool) {
    const MOST_THREADS: u32 = 8;
    let mode = match setting("APH_ASYNC_PIPELINES").as_deref() {
        Some("wait") => Mode::Wait,
        Some(v) if v.starts_with('0') => Mode::Here,
        _ => Mode::Skip,
    };
    // Two leave the other cores to the game.
    let threads = match (mode, number("APH_ASYNC_PIPELINE_THREADS")) {
        (Mode::Here, _) => 0,
        (_, None | Some(0)) => 2,
        (_, Some(n)) => n.min(MOST_THREADS),
    };
    let (gpu, threads) = Gpu::new(Arc::clone(at), threads);
    let builders = builders::Settings {
        threads,
        delay: Duration::from_millis(number("APH_PIPELINE_TEST_DELAY_MS").unwrap_or(0).into()),
    };
    let settings = Settings {
        mode,
        all: is_on("APH_ASYNC_PIPELINES_ALL"),
        asks_cache,
        clamp: match setting("RSX_DEPTH_CLAMP") {
            _ if !clamps => Clamp::Never,
            None => Clamp::Asked,
            Some(v) if v.starts_with('0') => Clamp::Never,
            Some(_) => Clamp::Always,
        },
        special: is_on("RSX_FP_TEXMODE_SPEC"),
        tell_slow: setting("APH_LOAD_STATS").is_some_and(|v| v.starts_with('1')),
    };
    let hold = Hold::new(number("APH_HOLD_INCOMPLETE_FRAMES").unwrap_or(30));
    let builders = Builders::new(builders, Arc::clone(&at.load));
    let programs = Programs::new(Arc::new(gpu), settings, builders, hold);
    *OPEN.lock().unwrap_or_else(PoisonError::into_inner) = Some(programs);
}

/// Stops the builders and releases every pair. Before the layout closes.
pub fn close() {
    let programs = OPEN.lock().unwrap_or_else(PoisonError::into_inner).take();
    if let Some(p) = programs {
        p.close();
    }
}

/// A program pair to make.
pub struct New<'a> {
    pub vertex: &'a CStr,
    pub fragment: &'a CStr,
    pub state: RenderState,
    /// Vertex attributes, and a vertex's bytes.
    pub slots: u32,
    pub stride: u32,
    /// `rsx_be_format`.
    pub format: c_int,
    pub targets: u32,
    pub can: Can,
}

/// The pair, and the twins the effects that are on need. Its handle, counted from 1, 0 when it can't be made.
pub fn create(i: &New) -> u32 {
    static SAID: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];
    let (vertex, fragment) = (i.vertex, i.fragment);
    // The shared layout has none, and reading a descriptor it lacks faults some drivers.
    if has(vertex, "rsx_vtex") {
        if !SAID[0].swap(true, Relaxed) {
            eprintln!("[RSX vulkan] engine: vertex textures not supported yet; draws dropped");
        }
        return 0;
    }
    if has(fragment, "rsx_texcube") && pipelines::current().is_some_and(|p| !p.has_cubes()) {
        return 0;
    }
    if ![BE_RGBA8, BE_FP16].contains(&i.format) {
        if !SAID[1].swap(true, Relaxed) {
            eprintln!(
                "[RSX vulkan] engine: colour format {} not supported yet",
                i.format
            );
        }
        return 0;
    }
    if i.slots > SLOTS {
        return 0;
    }
    let ask = Ask {
        vertex,
        fragment,
        shape: Shape {
            state: i.state,
            slots: i.slots,
            stride: i.stride,
            targets: i.targets.clamp(1, TARGETS),
            floats: i.format == BE_FP16,
        },
        can: i.can,
    };
    with(|p| p.create(&ask)).unwrap_or(0)
}

pub fn release(program: u32) {
    with(|p| p.release(program));
}

/// None when there is none.
pub fn get(program: u32) -> Option<Arc<Program>> {
    with(|p| p.program(program).cloned()).flatten()
}

/// The topology of a draw as an index, from `rsx_topology`, which counts from 1.
const fn index(topology: u32) -> usize {
    (topology as usize).wrapping_sub(1)
}

/// The pipeline to draw `topology` with, 0 when it isn't there: the draw is left out. `optional`: the draw has
/// another, so this one is not waited for.
pub fn pipeline(program: u32, topology: u32, optional: bool) -> u64 {
    let Some(at) = pipelines::current() else {
        return 0;
    };
    at.load.urgent.fetch_add(1, Relaxed);
    keep_responsive();
    let pipeline = loop {
        match with(|p| p.pipeline(program, index(topology), optional)) {
            None => break 0,
            Some(Step::Done(p)) => break p,
            Some(Step::Wait) => {
                keep_responsive();
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    };
    at.load.urgent.fetch_sub(1, Relaxed);
    pipeline
}

/// The pipeline of the pair's specialisation for a draw's 64 `fp_texp` values, and its fragment program's name.
/// None until it is built. `unorm`: the units whose texture holds values in [0, 1].
pub fn special(program: u32, topology: u32, modes: &[f32; 64], unorm: u16) -> Option<(u64, u64)> {
    with(|p| p.special(program, index(topology), modes, unorm)).flatten()
}

/// Once a frame: saves the driver's cache when it is time to.
pub fn next_frame() {
    with(Programs::frame);
}

/// At each present: whether to keep the last complete frame up instead of one with draws left out.
pub fn hold() -> bool {
    with(Programs::present).unwrap_or(false)
}

pub fn spent() -> Spent {
    with(Programs::spent).unwrap_or_default()
}
