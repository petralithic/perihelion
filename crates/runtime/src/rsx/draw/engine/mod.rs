//! The engine itself: a draw, a clear and a flip of the RSX's registers as calls on the backend.
//!
//! - [`draw`]: what happens at END.
//! - [`units`]: what the texture units sample.
//! - [`constants`]: the blocks the shaders read.
//! - [`bounds`]: the depth-bounds test where the backend has none.
//! - [`frame`]: clears and presents.
//! - [`conditional`]: counts of the draws that depend on a report.
//! - [`visible`]: which draws are counted, and which wait for a count.
//! - [`memory`], [`scale`]: what the engine asks of the rest.
//! - [`ffi`]: the one engine there is, by its names in C.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "sizes and counts of the RSX fit"
)]

mod bounds;
mod conditional;
mod constants;
mod draw;
pub mod ffi;
mod frame;
mod memory;
pub mod scale;
#[cfg(test)]
mod tests;
mod units;
mod visible;

use std::sync::atomic::{AtomicI32, AtomicU32, Ordering::Relaxed};

use self::memory::{guest, scales, world};
use super::diag::{self, flag, view};
use super::geometry::{self, Geometry, ahead};
use super::held::{self, Held, Often};
use super::programs::current::Programs;
use super::programs::ffi::Shaders;
use super::programs::pipelines::{self, Found, Pipelines};
use super::textures;
use super::textures::ffi::Cache;
use super::watched::Watched;
use crate::rsx::be_proxy::backend::Backend;
use crate::rsx::be_proxy::prog_tls;
use crate::rsx::dispatch::Rsx;
use crate::rsx::dispatch::ffi::Surface;
use crate::rsx::msaa;
use crate::rsx::own_scene;

/// `RSX_BE_FLUSH_GUEST_REFERENCE` and `_SHUTDOWN`: why the backend is waited for.
const FLUSH_GUEST_REFERENCE: u32 = 1;
const FLUSH_SHUTDOWN: u32 = 2;

fn var(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// The switches, read once at the start.
struct Options {
    /// `RSX_ENG_REUSE` is not 0, and nothing is verified.
    reuse: bool,
    /// `RSX_FP_DYNAMIC_TEX` is not 0: the texture modes are constants of a program, not baked in.
    dynamic: bool,
    /// `PS3RECOMP_ENG_DEPTH_BOUNDS` is not 0.
    bounds: bool,
    /// `RSX_ENG_DBIAS_HOST`: the backend adds the constant part of a depth bias too.
    host_bias: bool,
    /// `RSX_ENG_MEMLOG`: the memory report every 120 frames.
    memory: bool,
    /// `RSX_ENG_STATS`: the presents between two reports of the statistics.
    stats_every: u32,
}

impl Options {
    fn new(var: impl Fn(&str) -> Option<String>, verify: bool) -> Self {
        let on = |name| var(name).is_none_or(|v| !v.starts_with('0'));
        Self {
            reuse: on("RSX_ENG_REUSE") && !verify,
            dynamic: on("RSX_FP_DYNAMIC_TEX"),
            bounds: var("PS3RECOMP_ENG_DEPTH_BOUNDS")
                .is_none_or(|v| v.is_empty() || textures::config::digits(&v).unwrap_or(0) != 0),
            host_bias: var("RSX_ENG_DBIAS_HOST").is_some(),
            memory: var("RSX_ENG_MEMLOG").is_some(),
            stats_every: (var("RSX_ENG_STATS").and_then(|v| v.parse().ok()))
                .filter(|&n| n > 1)
                .unwrap_or(120),
        }
    }
}

/// What has been worth a line in the log.
#[derive(Default)]
struct Said {
    backdrop: Often,
    bloom: Often,
    bounds: Often,
    shadow_size: Often,
    slow: Often,
    /// Each use of the blend constant: the factors and the colour.
    blends: Vec<[u32; 3]>,
    clears: Vec<u32>,
}

/// Everything of a running engine but the registers, which call it.
struct Drawing {
    be: &'static Backend,
    /// The picture's size, for a surface without a clip.
    size: [u32; 2],
    options: Options,

    /// With [`Self::ahead`] only its group is used.
    geometry: Geometry,
    /// The geometry has its own thread.
    ahead: bool,
    shaders: Shaders,
    textures: Cache,
    held: Held,
    units: units::Units,
    vertex: constants::Vertex,
    fragment: constants::Fragment,

    /// The last draw's pipeline, which a draw of the same state keeps.
    pipeline: Found,
    last: draw::Last,

    frames: u32,
    /// Draws through the guest's own programs so far this frame. A draw through the built-in pair
    /// is no evidence that a program was understood.
    guest_draws: u32,
    /// `RSX_COND_DRAWS`.
    conditional: Option<conditional::Conditional>,
    visible: Option<visible::Visible>,
    /// Says which draws the game's own renderer stands in for.
    chooser: Option<own_scene::Chooser>,
    said: Said,
}

impl Drawing {
    /// `be` has just started.
    fn new(be: &'static Backend, size: [u32; 2]) -> Self {
        let budget = scale::g_rsx_vram_budget_mb.load(Relaxed);
        let expand = scale::g_rsx_tex_expand.load(Relaxed);
        // A phone's share is of what it has installed.
        let images = if cfg!(target_os = "android") {
            0
        } else {
            budget
        };
        let config = held::Config::new(var, textures::ffi::device(images, 1), size, scales().scene);
        eprintln!(
            "[rsx mem] colour targets {} MB, depth buffers {} MB, shadow maps {} MB",
            config.colour_bytes >> 20,
            config.depth_bytes >> 20,
            config.shadow_bytes >> 20
        );
        let on = |name| var(name).is_none_or(|v| !v.starts_with('0'));
        let keep = geometry::Config {
            caches: on("RSX_ENG_GEOM_CACHE"),
            blocks: on("RSX_ENG_VBLOCK"),
            same: on("RSX_ENG_VBLOCK_SAME"),
            resets: on("RSX_GEO_AUTO_RESET"),
        };
        Self {
            be,
            size,
            options: Options::new(var, diag::on(flag::VERIFY)),
            geometry: Geometry::new(keep),
            // SAFETY: the engine starts on the walker's thread.
            ahead: unsafe { ahead::start(be, keep, memory::guest) },
            shaders: Shaders {
                programs: Programs::default(),
                pipelines: Pipelines::new(pipelines::Config::new(var), Some(prog_tls::record)),
            },
            textures: textures::ffi::cache(images, expand),
            held: Held::new(config),
            units: units::Units::new(on("RSX_ENG_SNAP_REUSE")),
            vertex: constants::Vertex::new(),
            fragment: constants::Fragment::default(),
            pipeline: Found::default(),
            last: draw::Last::default(),
            frames: 0,
            guest_draws: 0,
            conditional: conditional::Conditional::new(var("RSX_COND_DRAWS").as_deref()),
            visible: visible::Visible::new(var("RSX_VISIBILITY").as_deref()),
            chooser: own_scene::chooser(),
            said: Said::default(),
        }
    }

    /// Waits for the GPU to have done all it was given.
    fn finish(&self, why: u32) {
        if let Some(f) = self.be.submit_and_wait {
            // SAFETY: the live backend's function with its own `user`.
            unsafe { f(self.be.user, why) };
        }
    }

    /// Lets everything of the backend's go but its pipelines. It is idle.
    fn clear(&mut self) {
        self.textures.clear(self.be);
        self.held.clear(self.be);
        if self.ahead {
            ahead::clear();
        } else {
            self.geometry.clear(self.be);
        }
        self.units.forget();
        self.last.valid = false;
    }

    /// Another backend, which draws into what this one made.
    fn take(&mut self, be: &'static Backend) {
        if std::ptr::eq(be, self.be) {
            return;
        }
        // One around ours sees every call, so all of them come from this thread.
        if std::mem::take(&mut self.ahead) {
            ahead::clear();
            ahead::settle();
        }
        self.be = be;
    }

    /// The backend shuts down.
    fn end(mut self) {
        self.finish(FLUSH_SHUTDOWN);
        self.clear();
        self.shaders.pipelines.clear(self.be);
        if let Some(f) = self.be.shutdown {
            // SAFETY: the live backend's function with its own `user`; nothing of it is held.
            unsafe { f(self.be.user) };
        }
    }

    /// As after a start, but for the pipelines (they are what their keys say) and the counters
    /// other caches compare with, which only ever go up. A capture begins so, in the game and
    /// before each pass over it in a replay, and both then draw the same.
    fn restart(&mut self) {
        let idle = |d: &Self| {
            d.finish(FLUSH_SHUTDOWN);
            crate::rsx::be_proxy::rsx_be_proxy_sync();
        };
        idle(self);
        self.clear();
        if let Some(f) = self.be.geom_reset {
            // SAFETY: the live backend's function with its own `user`; nothing of its heap is held.
            unsafe { f(self.be.user) };
        }
        self.vertex = constants::Vertex::new();
        self.fragment.unbind();
        self.shaders.reset(self.frames);
        // Its constants went with the programs.
        self.pipeline = Found::default();
        if let Some(v) = &mut self.visible {
            v.restart();
        }
        (self.frames, self.guest_draws) = (0, 0);
        idle(self);
    }

    fn view<'a>(&'a self, rsx: &'a Rsx) -> view::View<'a> {
        view::View {
            be: self.be,
            rsx,
            surfaces: view::Rows::colour(self.held.colour()),
            depths: view::Rows::depth(self.held.depth()),
            frame: self.frames,
            guest_draws: self.guest_draws,
        }
    }

    /// The zeta's buffer, for a pass of the clip's size.
    fn pass_depth(&mut self, sf: &Surface, (aa_x, aa_y): (u32, u32)) -> Option<usize> {
        let [w, h] = sf.extent();
        // The backend draws without a buffer that does not cover the colour.
        let [cover_w, cover_h] = image_size(sf);
        let guest = guest();
        let mut mem = Watched(&guest);
        self.held.depth_for(
            &mut world(self.be, &mut mem, self.frames),
            [sf.zeta_location, sf.zeta_offset],
            [w * aa_x, h * aa_y],
            [cover_w * aa_x, cover_h * aa_y],
            if sf.depth_format == Z16 { 2 } else { 4 },
        )
    }

    /// The bound surface's colour targets, its first `n`.
    fn targets(&mut self, sf: &Surface, grid: (u32, u32)) -> ([usize; 4], usize) {
        let guest = guest();
        let mut mem = Watched(&guest);
        let mut world = world(self.be, &mut mem, self.frames);
        self.held
            .targets(&mut world, sf, image_size(sf), grid.0 | grid.1 << 8)
    }
}

/// The size of colour target A, in pixels.
fn image_size(sf: &Surface) -> [u32; 2] {
    let at = [sf.color_location[0], sf.color_offset[0]];
    frame::image_size(at, sf.color_pitch[0], sf.extent())
}

/// `SURFACE_FORMAT`'s 16-bit depth.
const Z16: u32 = 1;

/// Samples a pixel of the bound surface. A 4x square multisampled surface is laid out as a 1x one
/// twice as wide and high, and A Crack in Time draws its half-resolution particles that way straight
/// over the 1x image, so it is that image.
fn grid(rsx: &Rsx) -> (u32, u32) {
    msaa::grid(rsx.reg(0x208), msaa::active())
}

/// The guest's scissor within a `w` x `h` target and the surface's clip, in samples: x, y, width and
/// height. One that is empty lets nothing through.
fn scissor(rsx: &Rsx, (aa_x, aa_y): (u32, u32), [w, h]: [u32; 2]) -> [u32; 4] {
    const HORIZONTAL: u32 = 0x8C0;
    const VERTICAL: u32 = 0x8C4;
    let written = |m: u32| rsx.seen[(m >> 2) as usize] != 0;
    let [x, y, w, h] = crate::rsx::scissor::rect(
        crate::rsx::scissor::Scissor {
            horizontal: rsx.reg(HORIZONTAL),
            vertical: rsx.reg(VERTICAL),
            horizontal_written: written(HORIZONTAL),
            vertical_written: written(VERTICAL),
            offset: rsx.window_offset(),
            aa_x,
            aa_y,
        },
        w,
        h,
    );
    // What is around the clip stays: the target may be a display buffer with more rows.
    let sf = rsx.surface();
    let end = |len: u32, extent: u32, aa: u32| if len == 0 { u32::MAX } else { extent * aa };
    let [right, bottom] = sf.extent();
    let right = end(sf.clip_w, right, aa_x).min(x + w);
    let bottom = end(sf.clip_h, bottom, aa_y).min(y + h);
    let (left, top) = (x.max(sf.clip_x * aa_x), y.max(sf.clip_y * aa_y));
    [
        left,
        top,
        right.saturating_sub(left),
        bottom.saturating_sub(top),
    ]
}

/// ARGB as the backend takes colours: R, G, B, A.
fn rgba(argb: u32) -> [f32; 4] {
    [16, 8, 0, 24].map(|shift| (argb >> shift & 0xFF) as f32 / 255.0)
}

/// What the wind is now: its time and strength as float bits, set from any thread.
static WIND: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

/// The buffer the last flip named.
static LAST_FLIP: AtomicU32 = AtomicU32::new(0);
/// The last frame's [`Drawing::guest_draws`].
static LAST_DRAWS: AtomicU32 = AtomicU32::new(0);
/// Whether the engine draws when nothing in the environment says.
static DEFAULT_ON: AtomicI32 = AtomicI32::new(0);
