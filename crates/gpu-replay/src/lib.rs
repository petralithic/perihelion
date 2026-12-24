//! `rsx-gpu-replay`: a GPU capture (`RSX_CAPTURE`, perihelion-runtime's `rsx::capture`) fed
//! through the same RSX walker, draw engine and Vulkan backend the game uses, with no game,
//! no PPU and no SPU, as many times as asked.
//!
//! ```text
//! rsx-gpu-replay CAPTURE_DIR [--scale N] [--loops N] [--no-hash] [--hash-all] [--check-hashes]
//!                [--png DIR] [--ref DIR] [--cache DIR] [--texpack DIR] [--texdump DIR]
//! ```
//!
//! Each loop puts guest memory and the walker's variables back to the capture's start,
//! resets the draw engine the way the capture did, then plays the capture's events: before
//! each drain the memory and variables that changed and the live clock, then the drain; at
//! each present the display buffer, then the present. The first loop compiles every shader
//! and pipeline and is reported on its own. The second (unless `--no-hash`) reads every
//! frame back and compares its hash with the one the game recorded (only at the capture's
//! resolution); `--png` saves those frames and `--ref` compares them pixel by pixel with an
//! earlier run's `--png` folder. The remaining `--loops` (default 5) are timed with no
//! readback: GPU time a frame from the backend's timestamps, the walker's CPU time (this
//! thread: drains and presents) and everyone else's (the backend proxy, the driver).
//!
//! The frame check (exit status 1 when it fails, 2 on an error):
//!
//! - by default, every frame's hash against the game's (`frames.txt`, at the capture's scale);
//! - `--hashes-out FILE` writes loop 2's hashes (main's build: a baseline) and
//!   `--hashes-against FILE` makes that baseline the check, the game's hashes then only
//!   printed;
//! - `--ref DIR` (an earlier run's `--png` folder) makes the pixels the check: a frame fails
//!   when more than `--ref-pixels N` (default 0) of its pixels differ. The renderer is not yet
//!   deterministic to the pixel (about a fifth of the frames differ between two runs by a few
//!   pixels), so this is the check that holds today, with N about 200.
//!
//! `--texpack DIR` draws a texture pack's images in place of the capture's textures
//! (texpack.rs), as the game's pack hook would. `--texdump DIR` writes each texture's guest
//! bytes for a game's tools to decode.

pub use perihelion_runtime;

mod geometry;
mod host;
mod texpack;

use perihelion_runtime::rsx::capfile::{self, Event};
use perihelion_runtime::rsx::capture::{self, CapOps, FrameView};
use perihelion_runtime::rsx::ffi::with_gpu_time;
use perihelion_runtime::rsx::gpu_time::{self, Frame, OPS};
use perihelion_runtime::rsx::{pass_report, png};
use std::ffi::{c_char, c_int, c_void};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// The guest address space the C side reads through (`extern uint8_t* vm_base`).
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static mut vm_base: *mut u8 = std::ptr::null_mut();

#[repr(C)]
struct Timespec {
    sec: i64,
    nsec: i64,
}

unsafe extern "C" {
    fn cellGcm_capture_ops() -> *const CapOps;
    fn cellGcm_rsx_process_fifo();
    fn rsx_vulkan_backend_init(w: u32, h: u32, title: *const c_char) -> c_int;
    fn rsx_draw_engine_set_ps_replace(
        f: Option<unsafe extern "C" fn(u64, *const c_char) -> *const c_char>,
    );
    fn rsx_draw_engine_set_ps_salt(salt: u64);
    fn rsx_draw_engine_set_vs_replace(
        f: Option<unsafe extern "C" fn(u64, u64, *const c_char, *const c_char) -> *const c_char>,
    );
    fn rsx_draw_engine_set_wind(time: f32, strength: f32);
    fn rsx_vulkan_backend_present();
    fn rsx_draw_engine_note_flip(id: u32);
    /// Prints (stderr) and resets the backend's counters: shader translations and
    /// pipeline variants made since the last report, among others.
    fn rsx_vulkan_engine_stats_report();
    fn mmap(
        a: *mut c_void,
        n: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        off: i64,
    ) -> *mut c_void;
    fn clock_gettime(clock: c_int, ts: *mut Timespec) -> c_int;
}

const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_PRIVATE: c_int = 2;
#[cfg(target_os = "macos")]
const MAP_ANON: c_int = 0x1000;
#[cfg(not(target_os = "macos"))]
const MAP_ANON: c_int = 0x20;
#[cfg(target_os = "macos")]
const MAP_NORESERVE: c_int = 0x40;
#[cfg(not(target_os = "macos"))]
const MAP_NORESERVE: c_int = 0x4000;
#[cfg(target_os = "macos")]
const CLOCK_THREAD: c_int = 16;
#[cfg(not(target_os = "macos"))]
const CLOCK_THREAD: c_int = 3;
#[cfg(target_os = "macos")]
const CLOCK_PROCESS: c_int = 12;
#[cfg(not(target_os = "macos"))]
const CLOCK_PROCESS: c_int = 2;

/// The game's window, which the backend scales by `APH_RES_SCALE`.
const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;

fn cpu_ns(clock: c_int) -> u64 {
    let mut t = Timespec { sec: 0, nsec: 0 };
    // SAFETY: a valid timespec.
    unsafe { clock_gettime(clock, &mut t) };
    t.sec as u64 * 1_000_000_000 + t.nsec as u64
}

fn map_file(p: &Path) -> std::io::Result<&'static [u8]> {
    let f = std::fs::File::open(p)
        .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", p.display())))?;
    let n = f.metadata()?.len() as usize;
    if n == 0 {
        return Ok(&[]);
    }
    // SAFETY: a read-only private mapping of a file this process keeps for its whole life.
    let a = unsafe {
        mmap(
            std::ptr::null_mut(),
            n,
            PROT_READ,
            MAP_PRIVATE,
            f.as_raw_fd(),
            0,
        )
    };
    if a as isize == -1 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `n` mapped bytes, never unmapped.
    Ok(unsafe { std::slice::from_raw_parts(a.cast::<u8>(), n) })
}

#[derive(Default)]
struct Opts {
    dir: PathBuf,
    scale: Option<u32>,
    loops: u32,
    hash: bool,
    hash_all: bool,
    png: Option<PathBuf>,
    reference: Option<PathBuf>,
    cache: Option<PathBuf>,
    passes: usize,
    hashes_out: Option<PathBuf>,
    hashes_against: Option<PathBuf>,
    /// `--check-hashes`: frames whose hash differs from the capture's fail the run (without
    /// it they are counted and printed only; `--hashes-against` and `--ref` gate as before).
    check_hashes: bool,
    ref_pixels: u64,
    /// `APH_ASYNC_PIPELINES` for the backend: "0" (compiled where needed, the default),
    /// "wait" (the desktop game's background builders, the draw waiting) or "1".
    pipelines: String,
    /// Seconds to leave the shader keys (`RSX_SHADER_KEYS`) before loop 1, as a level load
    /// does: they find the capture's programs in its memory and build the listed pipelines.
    keys_settle: u64,
    /// `--pace FPS`: no present sooner than 1/FPS after the last one, as a display paces the
    /// game (0: as fast as it goes). A cold cache's stalls and holds then last what they would.
    pace: f64,
    /// `--geometry`: draws and triangles a frame, by pass (geometry.rs).
    geometry: bool,
    /// `--rigid`: the same draws split by vertex program, rigid or skinned (geometry.rs).
    rigid: bool,
    /// `--ps-dir DIR`: replacement pixel shaders, `DIR/<fragment program hash>.hlsl`, served
    /// through the draw engine's replacement hook, each with `#define NAME 1` for every
    /// `--ps-define NAME` first. Lets a game's shader replacements be tried on a capture.
    ps_dir: Option<PathBuf>,
    ps_defines: Vec<String>,
    /// `--draw-log FILE`: every programmable draw (fragment program hash, target, blend).
    draw_log: Option<PathBuf>,
    /// `--fx-params F,F,...`: the replacement programs' `rsx_fx_params` (float4s, in order),
    /// as a game sets them once a frame (a light's direction, a screen effect's strength).
    fx_params: Vec<f32>,
    /// `--fx-half DIR`: the half-resolution passes' programs, `DIR/fx_half_0.hlsl` and
    /// `DIR/fx_half_1.hlsl` (`rsx::fx_half`); by default the `--ps-dir`'s, when it has them.
    /// Wanted in the frames the capture recorded as a cutscene (as the game wants them), or
    /// every frame when it recorded no fx params.
    fx_half: Option<PathBuf>,
    /// `--texpack DIR`: a texture pack's images in place of the capture's (texpack.rs).
    texpack: Option<PathBuf>,
    /// `--texdump DIR`: every texture's guest bytes, `<key>.raw` and `<key>.meta` (texpack.rs).
    texdump: Option<PathBuf>,
    /// `--mesh-dump DIR`: each new mesh the capture draws, as `DIR/<key>.glb` (perihelion-mesh).
    mesh_dump: Option<PathBuf>,
    /// `--mesh-dir DIR`: a mesh pack (`pack.txt` and `<key>.glb`) drawn in place of the
    /// capture's rigid meshes.
    mesh_dir: Option<PathBuf>,
    /// `--wind auto|all|FILE`: foliage wind (perihelion-mesh `wind`) on the vertex arrays that
    /// alpha-tested pipelines draw, that every pipeline draws (a check), or that the vertex
    /// programs FILE lists draw, in every pass (hex hashes, one a line); time
    /// advances 1/60 s a frame.
    wind: Option<String>,
    /// `--wind-strength F`: the sway's strength (1: the default, 4% of each sway's height).
    wind_strength: Option<f32>,
    /// `--fur FILE`: shell fur (perihelion-mesh `fur`) on the `--mesh-dir` pack's `fur.txt`
    /// surfaces, with the programs FILE lists patched: `vs HASH REG` (a vertex program and its
    /// texture coordinate register) and `ps HASH` (a pixel program) a line, and optionally
    /// `sheen VP N T D0 C0 D1 C1` (the coat lit as fur: the view-projection's first register,
    /// the normal's and tangent's inputs, two lights' direction and colour registers) and
    /// `albedo EXPR` (the coat's unlit colour in the pixel program, an HLSL expression: the
    /// sheen then scales by the light reaching the coat). Not with `--ps-dir`.
    fur: Option<PathBuf>,
    /// `--foliage DENSITY,NEAR,FAR,VP[,MODEL]`: denser foliage (perihelion-mesh `fade`) on the
    /// `--mesh-dir` pack's `scatter.txt`: copies scaled by DENSITY and thinned from clip w NEAR
    /// to FAR, the view read from vertex-constant registers VP (and MODEL).
    foliage: Option<perihelion_mesh::fade::Foliage>,
    /// `--fur-lod VP,POS,HALF`: with `--fur`, furry draws take fewer shells far away
    /// (perihelion-mesh `fur::FurLod`): the view-projection's first register, the register
    /// holding the position scale (w) and offset (xyz), half the largest viewport's longer side.
    fur_lod: Option<perihelion_mesh::fur::FurLod>,
    /// `--velocity`: per-object motion on (`rsx::velocity`), as a game's motion blur asks for
    /// it: scene pipelines get velocity twins and a `--ps-dir` blur pass can read
    /// `rsx_velocity`. Each loop starts with no history, as the capture's first frame did.
    velocity: bool,
    /// `--msaa`: the game's two-sample scene passes at both samples (`rsx::msaa`).
    /// `--msaa-flip N` turns that on and off every N frames, as a player changing the setting.
    msaa: bool,
    msaa_flip: usize,
}

const USAGE: &str = "rsx-gpu-replay CAPTURE_DIR [--scale N] [--loops N] [--no-hash] [--hash-all] [--png DIR] [--ref DIR] [--cache DIR] [--passes N (0: no per-pass timestamps)] [--hashes-out FILE] [--hashes-against FILE] [--ref-pixels N] [--pipelines 0|wait|1] [--keys-settle SECONDS] [--pace FPS] [--geometry] [--rigid] [--ps-dir DIR [--ps-define NAME]...] [--draw-log FILE] [--fx-params F,F,...] [--fx-half DIR] [--mesh-dump DIR] [--mesh-dir DIR] [--texpack DIR] [--texdump DIR] [--wind auto|all|FILE [--wind-strength F]] [--fur FILE [--fur-lod VP,POS,HALF]] [--foliage DENSITY,NEAR,FAR,VP[,MODEL]] [--velocity] [--msaa] [--msaa-flip N]";

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts {
        loops: 5,
        hash: true,
        passes: 20,
        pipelines: "0".into(),
        ..Opts::default()
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--scale" => o.scale = Some(val()?.parse().map_err(|_| "--scale N")?),
            "--loops" => o.loops = val()?.parse().map_err(|_| "--loops N")?,
            "--no-hash" => o.hash = false,
            "--hash-all" => o.hash_all = true,
            "--png" => o.png = Some(val()?.into()),
            "--ref" => o.reference = Some(val()?.into()),
            "--cache" => o.cache = Some(val()?.into()),
            "--passes" => o.passes = val()?.parse().map_err(|_| "--passes N")?,
            "--hashes-out" => o.hashes_out = Some(val()?.into()),
            "--hashes-against" => o.hashes_against = Some(val()?.into()),
            "--check-hashes" => o.check_hashes = true,
            "--ref-pixels" => o.ref_pixels = val()?.parse().map_err(|_| "--ref-pixels N")?,
            "--pipelines" => {
                o.pipelines = Some(val()?)
                    .filter(|p| matches!(p.as_str(), "0" | "wait" | "1"))
                    .ok_or("--pipelines 0|wait|1")?;
            }
            "--pace" => o.pace = val()?.parse().map_err(|_| "--pace FPS")?,
            "--keys-settle" => {
                o.keys_settle = val()?.parse().map_err(|_| "--keys-settle SECONDS")?;
            }
            "--geometry" => o.geometry = true,
            "--rigid" => o.rigid = true,
            "--ps-dir" => o.ps_dir = Some(val()?.into()),
            "--ps-define" => o.ps_defines.push(val()?),
            "--draw-log" => o.draw_log = Some(val()?.into()),
            "--fx-params" => {
                o.fx_params = val()?
                    .split(',')
                    .map(|f| f.trim().parse::<f32>())
                    .collect::<Result<_, _>>()
                    .map_err(|_| "--fx-params F,F,...")?;
            }
            "--fx-half" => o.fx_half = Some(val()?.into()),
            "--texpack" => o.texpack = Some(val()?.into()),
            "--texdump" => o.texdump = Some(val()?.into()),
            "--mesh-dump" => o.mesh_dump = Some(val()?.into()),
            "--mesh-dir" => o.mesh_dir = Some(val()?.into()),
            "--wind" => o.wind = Some(val()?),
            "--fur" => o.fur = Some(val()?.into()),
            "--foliage" => o.foliage = Some(foliage_arg(&val()?)?),
            "--fur-lod" => {
                let v = val()?;
                let n: Vec<&str> = v.split(',').map(str::trim).collect();
                let bad = || "--fur-lod VP,POS,HALF".to_string();
                let [vp, pos, half] = n[..] else {
                    return Err(bad());
                };
                o.fur_lod = Some(perihelion_mesh::fur::FurLod {
                    view_projection: vp.parse().map_err(|_| bad())?,
                    model: None,
                    position: Some(pos.parse().map_err(|_| bad())?),
                    half_extent: half.parse().map_err(|_| bad())?,
                });
            }
            "--wind-strength" => {
                o.wind_strength = Some(val()?.parse().map_err(|_| "--wind-strength F")?);
            }
            "--velocity" => o.velocity = true,
            "--msaa" => o.msaa = true,
            "--msaa-flip" => o.msaa_flip = val()?.parse().map_err(|_| "--msaa-flip N")?,
            "-h" | "--help" => return Err(String::new()),
            s if s.starts_with('-') => return Err(format!("unknown option {s}")),
            s if o.dir.as_os_str().is_empty() => o.dir = s.into(),
            s => return Err(format!("one capture folder, not also {s}")),
        }
    }
    if o.dir.as_os_str().is_empty() {
        return Err("no capture folder".into());
    }
    // The same file for both would replace the baseline with this run's hashes, and the
    // next run would compare against this one rather than the recorded build.
    if o.hashes_out.is_some() && o.hashes_out == o.hashes_against {
        return Err("--hashes-out and --hashes-against name the same file".into());
    }
    Ok(o)
}

/// The renderer's environment as the game had it, less what would make this process
/// record, dump or touch the game's own caches, plus what a replay needs.
fn set_env(meta: &capfile::Meta, o: &Opts, tmp: &Path, cache: &Path) {
    let skip = |k: &str| {
        k.starts_with("RSX_CAPTURE")
            || k.starts_with("PS3RECOMP_VK_DUMP")
            || k.starts_with("RSX_PIPELINE_PREWARM")
            || k.starts_with("APH_PREPARE")
            || matches!(
                k,
                "RSX_PIPELINE_CACHE"
                    | "RSX_PIPELINE_CACHE_LOAD"
                    | "RSX_SHADER_CACHE"
                    | "RSX_PROGRAM_LIST"
                    | "RSX_PIPELINE_LIST"
                    | "RSX_GPU_TIME"
                    | "PS3RECOMP_VK_WINDOW"
            )
    };
    let keys: Vec<String> = std::env::vars()
        .map(|(k, _)| k)
        .filter(|k| k.starts_with("RSX_CAPTURE"))
        .collect();
    // SAFETY (each set_var/remove_var): single-threaded; nothing has started a thread yet.
    for k in keys {
        unsafe { std::env::remove_var(k) };
    }
    for (k, v) in &meta.env {
        if !skip(k) {
            unsafe { std::env::set_var(k, v) };
        }
    }
    let scale = o.scale.map(|s| s.to_string());
    let fixed: [(&str, String); 10] = [
        ("SDL_VIDEODRIVER", "dummy".into()),
        ("SDL_AUDIODRIVER", "dummy".into()),
        ("PS3RECOMP_VK_WINDOW", "0".into()),
        ("RSX_GPU_TIME", "1".into()),
        // Per-pass timestamps only for the pass report (`--passes N`, N > 0): MoltenVK records
        // each as a blit encoder of its own between the render encoders, which costs the
        // measured GPU time about 0.47 ms a frame at 2x (10%) and the game never pays.
        (
            "RSX_GPU_PASSES",
            if o.passes > 0 { "1" } else { "0" }.into(),
        ),
        // By default pipelines compile where they are needed: no draw skipped for one still
        // building. `--pipelines wait` is the desktop game's mode, for a cold-cache run.
        ("APH_ASYNC_PIPELINES", o.pipelines.clone()),
        // A dump path whose gate never opens: the backend's no-readback present.
        (
            "PS3RECOMP_VK_DUMP",
            tmp.join("never.ppm").to_string_lossy().into(),
        ),
        (
            "PS3RECOMP_VK_DUMP_GATE",
            tmp.join("no-gate").to_string_lossy().into(),
        ),
        (
            "RSX_PIPELINE_CACHE",
            cache.join("pipelines.bin").to_string_lossy().into(),
        ),
        (
            "RSX_SHADER_CACHE",
            cache.join("shaders.spv").to_string_lossy().into(),
        ),
    ];
    for (k, v) in fixed {
        unsafe { std::env::set_var(k, v) };
    }
    if let Some(s) = scale {
        unsafe { std::env::set_var("APH_RES_SCALE", s) };
    }
}

/// One loop's numbers.
#[derive(Default, Clone)]
struct LoopStats {
    frames: Vec<Frame>,
    presents: u32,
    wall_s: f64,
    walker_ns: u64,
    other_ns: u64,
    /// Wall time from one present to the next (the first from the loop's start), ms.
    frame_ms: Vec<f64>,
    /// The walker's CPU time from one present's end to the next's (the first from the
    /// loop's start), ns: the drains of one frame plus its present.
    walker_frame_ns: Vec<u64>,
    /// With `--geometry`, each frame's draws and triangles.
    geo: Vec<geometry::GeoFrame>,
}

impl LoopStats {
    /// The longest frame (index, ms), frames over 33.3 ms and the p99, from wall time.
    fn long_frames(&self) -> String {
        let (worst_i, worst) = self
            .frame_ms
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, 0.0));
        let over = self.frame_ms.iter().filter(|&&m| m > 33.3).count();
        let mut v = self.frame_ms.clone();
        v.sort_by(f64::total_cmp);
        let p99 = v
            .get((v.len() * 99).div_ceil(100).saturating_sub(1))
            .copied()
            .unwrap_or(0.0);
        format!(
            "frame wall times: worst {worst:.1} ms (frame {worst_i}), {over} over 33.3 ms, p99 {p99:.1} ms"
        )
    }
    fn per_frame_ms(&self, ns: u64) -> f64 {
        ns as f64 / 1e6 / f64::from(self.presents.max(1))
    }
    fn gpu_ms(&self) -> Option<f64> {
        (!self.frames.is_empty()).then(|| {
            self.frames.iter().map(|f| f.ns).sum::<u64>() as f64 / 1e6 / self.frames.len() as f64
        })
    }
}

/// One frame against `--ref`: the largest channel difference, the pixels that differ, and
/// the box around them (x0, y0, x1, y1, inclusive).
#[derive(Clone, Copy)]
struct Diff {
    max: u8,
    n: u64,
    bbox: (u32, u32, u32, u32),
}

/// Comparison results of the frames read back in one loop.
#[derive(Default)]
struct Seen {
    hashes: Vec<(u32, u32, u64)>,
    /// Per frame against `--ref`: (largest channel difference, pixels that differ).
    diffs: Vec<Option<Diff>>,
    errors: Vec<String>,
}

struct Replay {
    ops: &'static CapOps,
    guest: *mut u8,
    base: capfile::Base<'static>,
    events: Vec<Event<'static>>,
    zero: Vec<(u32, u32)>,
    /// The capture's variable index -> (pointer, bytes) here.
    vars: Vec<(*mut u8, usize)>,
    display_vars: Vec<u16>,
    current_display: Option<usize>,
    /// The shortest time from one present to the next (`--pace`).
    pace: std::time::Duration,
    /// Each frame's recorded fx params (`None` before format 3, or with `--fx-params`, which
    /// overrides them), set before the frame's drains.
    frame_fx: Vec<Option<[[f32; 4]; perihelion_runtime::rsx::fx_params::N]>>,
    /// `--msaa-flip`'s frames, 0 for none.
    msaa_flip: usize,
}

impl Replay {
    /// Frame `k`'s recorded fx params, and whether it wants the half-resolution passes.
    fn frame_start(&self, k: usize, fx_half: bool) {
        if let Some(half) = k.checked_div(self.msaa_flip) {
            perihelion_runtime::rsx::msaa::set(half % 2 == 0);
        }
        let p = self.frame_fx.get(k).copied().flatten();
        if let Some(p) = &p {
            perihelion_runtime::rsx::fx_params::set(p);
        }
        if fx_half {
            // `STATE.y`, the cutscene amount (as Aphelion's `fx_params::cutscene`).
            perihelion_runtime::rsx::fx_half::set_frame(p.is_none_or(|p| p[1][1] > 0.01));
        }
    }

    /// Guest memory, the walker's variables and the draw engine as the capture started.
    fn restore(&self) {
        self.restore_memory_only();
        // Per-object motion matches draws to last frame's: none before the capture's first.
        perihelion_runtime::rsx::velocity::with(perihelion_runtime::rsx::velocity::History::reset);
        let (dp, dn) = self
            .base
            .dispatch
            .map_or((std::ptr::null(), 0), |d| (d.as_ptr(), d.len() as u32));
        // SAFETY: rsx_capture.h; this thread is the walker.
        unsafe {
            if let Some(f) = self.ops.engine_reset {
                f(dp.cast(), dn);
            }
            if let Some(f) = self.ops.display_buffers_to_engine {
                f();
            }
            rsx_draw_engine_note_flip(self.display());
        }
    }

    fn display(&self) -> u32 {
        self.current_display.map_or(0, |i| {
            let mut v = [0u8; 4];
            // SAFETY: a 4-byte C static.
            unsafe { capture::copy(v.as_mut_ptr(), self.vars[i].0, 4) };
            u32::from_ne_bytes(v)
        })
    }

    /// Every GPU batch retired and the frames it closed since the last call; a trailing
    /// part-frame (batches that retired after the last present) is folded into the last.
    fn retire(&self) -> Vec<Frame> {
        // SAFETY: rsx_capture.h.
        unsafe {
            if let Some(f) = self.ops.backend_sync {
                f();
            }
            // A reset with no register file: submit, wait, drop the caches (the next loop
            // resets again with the capture's).
            if let Some(f) = self.ops.engine_reset {
                f(std::ptr::null(), 0);
            }
        }
        with_gpu_time(|w| {
            w.frame(Instant::now());
            let mut f = w.take_frames();
            perihelion_runtime::rsx::gpu_time::fold_trailing(&mut f);
            f
        })
        .unwrap_or_default()
    }

    fn run(&self) -> LoopStats {
        self.restore();
        let _ = self.retire();
        let (w0, p0, t0) = (cpu_ns(CLOCK_THREAD), cpu_ns(CLOCK_PROCESS), Instant::now());
        let mut presents = 0;
        let mut frame_ms = Vec::new();
        let mut walker_frame_ns = Vec::new();
        let mut geo = Vec::new();
        let _ = geometry::take();
        let fx_half = !perihelion_runtime::rsx::fx_half::program(0).is_null();
        let mut last = t0;
        let mut last_cpu = w0;
        // The capture's clock drives the flash lights only for this loop: handed back to the
        // live clock however the loop ends (an error return or a panic included).
        struct ClockBack;
        impl Drop for ClockBack {
            fn drop(&mut self) {
                perihelion_runtime::rsx::frame_fx::set_clock_ms(None);
            }
        }
        let _clock = ClockBack;
        self.frame_start(0, fx_half);
        for ev in &self.events {
            match ev {
                Event::Drain { ms, mem, vars } => {
                    // Flash lights fade on the capture's clock, not the replay's speed.
                    perihelion_runtime::rsx::frame_fx::set_clock_ms(Some(*ms));
                    for &(ea, d) in mem {
                        // SAFETY: the guest mapping; the mapped capture.
                        unsafe { capture::copy(self.guest.add(ea as usize), d.as_ptr(), d.len()) };
                    }
                    let mut display = false;
                    for &(i, off, d) in vars {
                        if let Some(&(p, n)) = self.vars.get(i as usize)
                            && off as usize + d.len() <= n
                        {
                            // SAFETY: inside a C static of `n` bytes.
                            unsafe { capture::copy(p.add(off as usize), d.as_ptr(), d.len()) };
                            display |= self.display_vars.contains(&i);
                        }
                    }
                    // SAFETY: rsx_capture.h; this thread is the walker.
                    unsafe {
                        if display && let Some(f) = self.ops.display_buffers_to_engine {
                            f();
                        }
                        // The recorded clock for this drain only, then the live one again, so
                        // nothing between drains (the backend's threads, rate logs) sees a
                        // frozen clock. Other threads read it: an atomic, Relaxed, as it orders
                        // nothing else.
                        let clock = std::sync::atomic::AtomicU64::from_ptr(self.ops.replay_ms);
                        clock.store(*ms, std::sync::atomic::Ordering::Relaxed);
                        cellGcm_rsx_process_fifo();
                        clock.store(0, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                Event::Present { display } => {
                    if let Some(i) = self.current_display {
                        let b = display.to_ne_bytes();
                        // SAFETY: a 4-byte C static.
                        unsafe { capture::copy(self.vars[i].0, b.as_ptr(), 4) };
                    }
                    // SAFETY: the backend is up; this thread is the walker.
                    unsafe {
                        rsx_draw_engine_note_flip(*display);
                        rsx_vulkan_backend_present();
                    }
                    wind::frame();
                    draw_log::present();
                    presents += 1;
                    self.frame_start(presents as usize, fx_half);
                    std::thread::sleep(self.pace.saturating_sub(last.elapsed()));
                    let now = Instant::now();
                    frame_ms.push((now - last).as_secs_f64() * 1e3);
                    last = now;
                    let cpu = cpu_ns(CLOCK_THREAD);
                    walker_frame_ns.push(cpu - last_cpu);
                    geo.extend(geometry::take());
                    last_cpu = cpu;
                }
                // Applied at the frame's start (above), not here.
                Event::FxParams(_) => {}
            }
        }
        let walker_ns = cpu_ns(CLOCK_THREAD) - w0;
        let wall_s = t0.elapsed().as_secs_f64();
        let frames = self.retire();
        let other_ns = (cpu_ns(CLOCK_PROCESS) - p0).saturating_sub(cpu_ns(CLOCK_THREAD) - w0);
        LoopStats {
            frames,
            presents,
            wall_s,
            walker_ns,
            other_ns,
            frame_ms,
            walker_frame_ns,
            geo,
        }
    }
}

fn frame_sink(seen: Arc<Mutex<Seen>>, png_dir: Option<PathBuf>, reference: Option<PathBuf>) {
    capture::set_frame_sink(Some(Box::new(move |f: &FrameView| {
        let Ok(mut s) = seen.lock() else { return };
        let i = s.hashes.len();
        s.hashes
            .push((f.w, f.h, capture::frame_hash(f.rgba, f.w, f.h, f.pitch)));
        let name = format!("frame_{i:04}.png");
        if let Some(d) = &png_dir
            && let Err(e) = png::write(&d.join(&name), f.rgba, f.w, f.h, f.pitch)
        {
            s.errors.push(format!("{name}: {e}"));
        }
        if let Some(r) = &reference {
            let d = std::fs::read(r.join(&name))
                .ok()
                .and_then(|b| png::decode(&b))
                .filter(|(w, h, _)| (*w, *h) == (f.w, f.h))
                .map(|(_, _, px)| {
                    let row = f.w as usize * 4;
                    let (mut max, mut n) = (0u8, 0u64);
                    let mut bbox = (u32::MAX, u32::MAX, 0u32, 0u32);
                    for y in 0..f.h as usize {
                        let a = &f.rgba[y * f.pitch as usize..y * f.pitch as usize + row];
                        let b = &px[y * row..(y + 1) * row];
                        for (x, (p, q)) in a
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .zip(b.as_chunks::<4>().0)
                            .enumerate()
                        {
                            let m = p.iter().zip(q).map(|(x, y)| x.abs_diff(*y)).max();
                            let m = m.unwrap_or(0);
                            if m != 0 {
                                n += 1;
                                max = max.max(m);
                                let (x, y) = (x as u32, y as u32);
                                bbox = (bbox.0.min(x), bbox.1.min(y), bbox.2.max(x), bbox.3.max(y));
                            }
                        }
                    }
                    Diff { max, n, bbox }
                });
            s.diffs.push(d);
        }
    })));
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        return 0.0;
    }
    let m = v.len() / 2;
    if v.len() % 2 == 1 {
        v[m]
    } else {
        (v[m - 1] + v[m]) / 2.0
    }
}

/// Compare `mine` with `theirs` (same frames, in order); print one line and return how many
/// differ (counting missing frames). Frames of another size are not compared.
fn compare(
    name: &str,
    what: &str,
    mine: &[(u32, u32, u64)],
    theirs: &[(u32, u32, u64)],
) -> Option<usize> {
    let size = |v: &[(u32, u32, u64)]| v.first().map(|h| (h.0, h.1));
    if size(mine) != size(theirs) {
        println!(
            "  {name}: frames {:?} here, {:?} in {what}: hashes not compared",
            size(mine),
            size(theirs)
        );
        return None;
    }
    let n = mine.len().min(theirs.len());
    let miss: Vec<usize> = (0..n).filter(|&i| mine[i].2 != theirs[i].2).collect();
    println!(
        "  {name}: {}/{} frame hashes match {what}{}",
        n - miss.len(),
        theirs.len(),
        if miss.is_empty() {
            String::new()
        } else {
            format!(" (differ: frames {})", ranges(&miss))
        }
    );
    Some(miss.len() + theirs.len().abs_diff(mine.len()))
}

/// Indices as runs: `0-3, 26, 40-59`.
fn ranges(v: &[usize]) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < v.len() {
        let mut j = i;
        while j + 1 < v.len() && v[j + 1] == v[j] + 1 {
            j += 1;
        }
        out.push(if i == j {
            v[i].to_string()
        } else {
            format!("{}-{}", v[i], v[j])
        });
        i = j + 1;
    }
    out.join(", ")
}

fn live_avg_ms(line: &str) -> Option<f64> {
    let s = &line[line.find(" avg ")? + 5..];
    s.split_whitespace().next()?.parse().ok()
}

fn describe(name: &str, s: &LoopStats) -> String {
    format!(
        "{name}: {} frames in {:.2} s; GPU {} ms a frame; walker CPU {:.3} ms; other CPU {:.3} ms",
        s.presents,
        s.wall_s,
        s.gpu_ms().map_or("n/a".to_string(), |g| format!("{g:.3}")),
        s.per_frame_ms(s.walker_ns),
        s.per_frame_ms(s.other_ns)
    )
}

/// The capture's cache when no `--cache` names one: a folder per replay binary
/// (`replay-cache/<build>`, keyed by the executable's size and modification time). On macOS the
/// pipeline cache file holds MoltenVK's MSL for each shader, and a file saved by a build with
/// another descriptor layout handed that MSL back to this one: the game's cube-map fragment
/// programs then came back with their 2D and cube texture arrays both at `texture(0)`, Metal
/// refused them ("cannot reserve 'texture' resource locations at index 0"), and those draws
/// were lost, a yellow-white wash over Classic replays (rcap02, 2026-12-16). Builds that share a
/// capture no longer share its pipelines.
fn default_cache(capture: &Path) -> PathBuf {
    let base = capture.join("replay-cache");
    let Some(meta) = std::env::current_exe()
        .ok()
        .and_then(|p| std::fs::metadata(p).ok())
    else {
        return base;
    };
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    let key = format!("{} {mtime}", meta.len())
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
    base.join(format!("{key:016x}"))
}

fn real_main(o: &Opts) -> Result<i32, String> {
    let e = |x: std::io::Error| x.to_string();
    let meta = capfile::read_meta(&o.dir).map_err(e)?;
    let live = capfile::read_frames(&o.dir).map_err(e)?;
    let base = capfile::parse_base(map_file(&o.dir.join("base.bin")).map_err(e)?).map_err(e)?;
    let events =
        capfile::parse_events(map_file(&o.dir.join("events.bin")).map_err(e)?).map_err(e)?;

    let tmp = std::env::temp_dir().join(format!("rsx-gpu-replay-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).map_err(e)?;
    let cache = o.cache.clone().unwrap_or_else(|| default_cache(&o.dir));
    std::fs::create_dir_all(&cache).map_err(e)?;
    if let Some(d) = &o.png {
        std::fs::create_dir_all(d).map_err(e)?;
    }
    set_env(&meta, o, &tmp, &cache);
    #[cfg(not(test))]
    if let Some(d) = &o.texpack {
        eprintln!(
            "[texpack] {} images in {}",
            texpack::install(d)?,
            d.display()
        );
    }
    #[cfg(not(test))]
    if let Some(d) = &o.texdump {
        texpack::install_dump(d)?;
    }

    // SAFETY: the C side's ops live for the process.
    let ops = unsafe { cellGcm_capture_ops().as_ref() }.ok_or("no capture ops")?;
    if ops.version != capture::OPS_VERSION {
        return Err(format!(
            "the C side's capture ops are version {}, this reads {}",
            ops.version,
            capture::OPS_VERSION
        ));
    }
    let here = capture::vars(ops);
    let mut vars = Vec::with_capacity(meta.vars.len());
    for (name, bytes) in &meta.vars {
        let Some((_, p, n)) = here.iter().find(|(h, _, _)| h == name) else {
            return Err(format!(
                "the capture's variable {name} is not in this build"
            ));
        };
        if n != bytes {
            return Err(format!(
                "{name} is {n} bytes here and {bytes} in the capture: replay with the build that captured"
            ));
        }
        vars.push((*p, *n));
    }
    let index = |n: &str| meta.vars.iter().position(|(v, _)| v == n);
    let display_vars: Vec<u16> = ["s_display_buffers", "s_display_buffer_set"]
        .iter()
        .filter_map(|n| index(n).map(|i| i as u16))
        .collect();
    let current_display = index("s_current_display_buffer_id").filter(|&i| vars[i].1 == 4);

    // Every range the capture writes, zeroed before each loop's restore.
    let mut zero: Vec<(u64, u64)> = base
        .regions
        .iter()
        .map(|&(a, n)| (u64::from(a), u64::from(a) + u64::from(n)))
        .collect();
    for ev in &events {
        if let Event::Drain { mem, .. } = ev {
            zero.extend(
                mem.iter()
                    .map(|&(a, d)| (u64::from(a), u64::from(a) + d.len() as u64)),
            );
        }
    }
    zero.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (a, b) in zero {
        match merged.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let zero: Vec<(u32, u32)> = merged
        .into_iter()
        .map(|(a, b)| (a as u32, (b.min(1 << 32) - a) as u32))
        .collect();

    // SAFETY: an anonymous 4 GiB reservation, touched only where the capture writes.
    let g = unsafe {
        mmap(
            std::ptr::null_mut(),
            1 << 32,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANON | MAP_NORESERVE,
            -1,
            0,
        )
    };
    if g as isize == -1 {
        return Err(format!(
            "4 GiB guest space: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: set once, before any C code reads it.
    unsafe { vm_base = g.cast() };
    // Frame k's params: the record before its present.
    let mut frame_fx = Vec::new();
    let mut pending = None;
    for ev in &events {
        match ev {
            Event::FxParams(p) => pending = Some(**p),
            Event::Present { .. } => frame_fx.push(pending.take()),
            Event::Drain { .. } => {}
        }
    }
    if !o.fx_params.is_empty() {
        frame_fx.clear();
    }
    let r = Replay {
        pace: if o.pace > 0.0 {
            std::time::Duration::from_secs_f64(1.0 / o.pace)
        } else {
            std::time::Duration::ZERO
        },
        ops,
        guest: g.cast(),
        base,
        events,
        frame_fx,
        msaa_flip: o.msaa_flip,
        zero,
        vars,
        display_vars,
        current_display,
    };
    if let Some(dir) = &o.ps_dir {
        ps_replace::install(dir, &o.ps_defines)?;
        let baked = std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .any(|e| {
                std::fs::read_to_string(e.path()).is_ok_and(|t| t.contains("#define RT_SHADOWS"))
            });
        if baked || o.ps_defines.iter().any(|d| d == "RT_SHADOWS") {
            perihelion_runtime::rsx::rt::set_enabled(true);
        }
    }
    if !o.fx_params.is_empty() {
        let v: Vec<[f32; 4]> = o
            .fx_params
            .chunks(4)
            .map(|c| std::array::from_fn(|i| c.get(i).copied().unwrap_or(0.0)))
            .collect();
        perihelion_runtime::rsx::fx_params::set(&v);
    }
    let fx_half = o.fx_half.clone().or_else(|| {
        o.ps_dir
            .clone()
            .filter(|d| (0..2).all(|i| d.join(format!("fx_half_{i}.hlsl")).is_file()))
    });
    if let Some(dir) = &fx_half {
        let read = |i: u32| {
            let f = dir.join(format!("fx_half_{i}.hlsl"));
            std::fs::read_to_string(&f).map_err(|e| format!("{}: {e}", f.display()))
        };
        perihelion_runtime::rsx::fx_half::set_programs(&read(0)?, &read(1)?);
        perihelion_runtime::rsx::fx_half::set_frame(true);
    }
    if let Some(p) = &o.draw_log {
        draw_log::install(p)?;
    }
    // Before the backend makes its pipelines, so scene pipelines get their velocity twins.
    perihelion_runtime::rsx::velocity::set_wanted(o.velocity);
    if let Some(w) = &o.wind {
        wind::install(w, o.wind_strength.unwrap_or(1.0))?;
    }
    if let Some(f) = &o.fur {
        if o.ps_dir.is_some() {
            return Err("--fur and --ps-dir both replace pixel programs".into());
        }
        fur::install(f, o.wind.is_none())?;
        if let Some(c) = o.fur_lod {
            perihelion_mesh::hook::set_fur_lod(c);
        }
    }
    // Memory first: the backend's init reads nothing of the guest, but the engine's reset
    // after it does.
    r.restore_memory_only();
    // SAFETY: the title is a C string literal.
    let started = unsafe { rsx_vulkan_backend_init(WIDTH, HEIGHT, c"rsx-gpu-replay".as_ptr()) };
    // After the backend, which loads the options from the environment.
    perihelion_runtime::rsx::msaa::set(o.msaa);
    perihelion_runtime::rsx::msaa::new_frame();
    if started != 0 {
        return Err("the Vulkan backend did not start".into());
    }
    with_gpu_time(|w| w.keep_frames(true));
    if o.mesh_dump.is_some() || o.mesh_dir.is_some() {
        let pack = o
            .mesh_dir
            .as_deref()
            .map(perihelion_mesh::pack::Pack::open)
            .transpose()
            .map_err(|e| format!("--mesh-dir: {e}"))?;
        if let Some(f) = o.foliage {
            perihelion_mesh::hook::set_foliage(f);
        }
        perihelion_mesh::hook::configure(perihelion_mesh::hook::Config {
            dump_dir: o.mesh_dump.clone(),
            pack,
            replace_on: || true,
            virt: None,
        });
        // The pack's `wind.txt` surfaces sway with `--wind`.
        perihelion_mesh::hook::set_wind_mark(
            perihelion_runtime::rsx::ffi::rsx_draw_engine_wind_word,
        );
        // SAFETY: the engine's table lives for the process; this thread is the walker.
        unsafe {
            geometry::rsx_draw_engine_set_backend(
                perihelion_mesh::hook::wrap(geometry::rsx_draw_engine_backend().cast()).cast(),
            )
        };
    }
    if o.geometry || o.rigid {
        geometry::install()?;
    }
    if o.keys_settle > 0 {
        perihelion_runtime::rsx::shader_keys::kick();
        std::thread::sleep(std::time::Duration::from_secs(o.keys_settle));
    }

    let drains = r
        .events
        .iter()
        .filter(|e| matches!(e, Event::Drain { .. }))
        .count();
    println!(
        "capture {}: {} frames, {} drains; live {}",
        o.dir.display(),
        meta.frames,
        drains,
        if meta.live_gpu.is_empty() {
            "(no [gpu-time] line)"
        } else {
            &meta.live_gpu
        }
    );

    // Read before loop 1, the slow one that compiles every shader: a bad path or a bad line
    // fails now.
    let against = match &o.hashes_against {
        Some(p) => Some(capfile::read_frames_file(p).map_err(e)?),
        None => None,
    };
    let first = r.run();
    println!("{}", describe("loop 1 (compiles)", &first));
    println!("  loop 1 {}", first.long_frames());
    // SAFETY: the backend is up; this thread is the walker. Its counters (stderr) are loop
    // 1's: what a cold cache compiles.
    unsafe { rsx_vulkan_engine_stats_report() };

    let mut status = 0;
    let check = |s: &Seen, name: &str| -> i32 {
        for x in &s.errors {
            println!("  {name}: {x}");
        }
        // With --hashes-against the recorded baseline is the gate and the game's own
        // hashes only a sanity check; without it, the game's (capfile::loop_failures).
        let capture_bad = compare(name, "the capture", &s.hashes, &live).unwrap_or(0);
        let against_bad = against
            .as_ref()
            .map(|a| compare(name, "--hashes-against", &s.hashes, a).unwrap_or(1));
        let mut ref_over = None;
        if !s.diffs.is_empty() {
            let have: Vec<Diff> = s.diffs.iter().flatten().copied().collect();
            let max = have.iter().map(|d| d.max).max().unwrap_or(0);
            let px: u64 = have.iter().map(|d| d.n).sum();
            let changed = have.iter().filter(|d| d.n != 0).count();
            let over = have.iter().filter(|d| d.n > o.ref_pixels).count()
                + s.diffs.iter().filter(|d| d.is_none()).count();
            ref_over = Some(over);
            println!(
                "  {name} against --ref: {} of {} frames compared, {changed} differ, {over} by more than {} pixels; max channel difference {max}, {px} pixels in all",
                have.len(),
                s.diffs.len(),
                o.ref_pixels
            );
            for (i, d) in s.diffs.iter().enumerate() {
                if let Some(d) = d
                    && d.n != 0
                {
                    println!(
                        "    frame {i}: {} pixels, max {}, in x {}..{} y {}..{}",
                        d.n, d.max, d.bbox.0, d.bbox.2, d.bbox.1, d.bbox.3
                    );
                }
            }
        }
        // With --ref the pixel comparison is the gate: a frame fails when more than
        // --ref-pixels pixels differ (or it has no reference frame), and so does every
        // frame missing against the capture.
        let bad = capfile::loop_failures(&capfile::LoopChecks {
            ref_mode: o.reference.is_some(),
            ref_over,
            frames: s.hashes.len(),
            capture_frames: live.len(),
            capture_bad,
            against_bad,
            check_hashes: o.check_hashes,
        });
        i32::from(bad != 0)
    };
    let mut first_hashes: Vec<(u32, u32, u64)> = Vec::new();
    // Loop 2 is where the hashes are compared and written, so a baseline to check or write
    // runs it too, --no-hash or not.
    if o.hash
        || o.png.is_some()
        || o.reference.is_some()
        || o.hashes_out.is_some()
        || o.hashes_against.is_some()
    {
        let seen = Arc::new(Mutex::new(Seen::default()));
        frame_sink(seen.clone(), o.png.clone(), o.reference.clone());
        let s = r.run();
        capture::set_frame_sink(None);
        println!("{}", describe("loop 2 (reads every frame back)", &s));
        if let Ok(s) = seen.lock() {
            status |= check(&s, "loop 2");
            first_hashes = s.hashes.clone();
            if let Some(p) = &o.hashes_out {
                std::fs::write(p, capfile::frames_text(&s.hashes)).map_err(e)?;
                println!("  loop 2: hashes written to {}", p.display());
            }
        }
    }

    let mut timed = Vec::new();
    for i in 0..o.loops {
        let seen = Arc::new(Mutex::new(Seen::default()));
        if o.hash_all {
            frame_sink(seen.clone(), None, None);
        }
        let s = r.run();
        capture::set_frame_sink(None);
        let name = format!("timed loop {}", i + 1);
        println!("{}", describe(&name, &s));
        if o.hash_all
            && let Ok(s) = seen.lock()
        {
            status |= check(&s, &name);
            if !first_hashes.is_empty() {
                let d: Vec<usize> = (0..s.hashes.len().min(first_hashes.len()))
                    .filter(|&k| s.hashes[k] != first_hashes[k])
                    .collect();
                println!(
                    "  {name}: {}/{} frames the same as loop 2{}",
                    s.hashes.len() - d.len(),
                    s.hashes.len(),
                    if d.is_empty() {
                        String::new()
                    } else {
                        format!(" (differ: {})", ranges(&d))
                    }
                );
            }
        }
        timed.push(s);
    }
    if !timed.is_empty() {
        let col = |f: &dyn Fn(&LoopStats) -> f64| {
            let mut v: Vec<f64> = timed.iter().map(f).collect();
            let (lo, hi) = (
                v.iter().copied().fold(f64::INFINITY, f64::min),
                v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            );
            (median(&mut v), lo, hi)
        };
        let gpu = col(&|s| s.gpu_ms().unwrap_or(0.0));
        let walker = col(&|s| s.per_frame_ms(s.walker_ns));
        let other = col(&|s| s.per_frame_ms(s.other_ns));
        let wall = col(&|s| s.wall_s * 1e3 / f64::from(s.presents.max(1)));
        let mut per: Vec<u64> = timed
            .iter()
            .flat_map(|s| s.frames.iter().map(|f| f.ns))
            .collect();
        per.sort_unstable();
        let ms = |ns: u64| ns as f64 / 1e6;
        println!(
            "timed ({} loops), ms a frame as median (min..max) of the loops' averages:",
            timed.len()
        );
        println!(
            "  GPU {:.3} ({:.3}..{:.3}); per frame p50 {:.3}, p99 {:.3}, max {:.3}",
            gpu.0,
            gpu.1,
            gpu.2,
            ms(gpu_time::rank(&per, 50.0)),
            ms(gpu_time::rank(&per, 99.0)),
            ms(per.last().copied().unwrap_or(0))
        );
        let nloop = timed.len() as f64;
        let mut by_frame: Vec<(usize, f64)> =
            (0..timed.iter().map(|s| s.frames.len()).min().unwrap_or(0))
                .map(|k| {
                    (
                        k,
                        timed.iter().map(|s| s.frames[k].ns as f64).sum::<f64>() / nloop / 1e6,
                    )
                })
                .collect();
        by_frame.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!(
            "  slowest frames (ms, mean over the loops): {}",
            by_frame
                .iter()
                .take(6)
                .map(|(k, v)| format!("{k} {v:.1}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        println!(
            "  walker CPU {:.3} ({:.3}..{:.3}); other CPU {:.3} ({:.3}..{:.3}); wall {:.3} ({:.3}..{:.3})",
            walker.0, walker.1, walker.2, other.0, other.1, other.2, wall.0, wall.1, wall.2
        );
        // The walker's CPU per frame, each frame's mean over the loops: the heavy frames set
        // the game's p99 (present interval = main interval + the change in drain length).
        // Frame 0 is left out: it re-uploads what the loop's reset dropped, which the game
        // never does.
        let nw = timed
            .iter()
            .map(|s| s.walker_frame_ns.len())
            .min()
            .unwrap_or(0);
        let mut wf: Vec<u64> = (1..nw)
            .map(|k| timed.iter().map(|s| s.walker_frame_ns[k]).sum::<u64>() / timed.len() as u64)
            .collect();
        wf.sort_unstable();
        let heavy = &wf[wf.len() - wf.len().div_ceil(20)..];
        println!(
            "  walker per frame (frames 1.., mean of the loops) p50 {:.3}, p95 {:.3}, max {:.3}; heaviest 5% mean {:.3}; frame 0 {:.3}",
            ms(gpu_time::rank(&wf, 50.0)),
            ms(gpu_time::rank(&wf, 95.0)),
            ms(wf.last().copied().unwrap_or(0)),
            heavy.iter().sum::<u64>() as f64 / 1e6 / heavy.len().max(1) as f64,
            ms(timed
                .iter()
                .filter_map(|s| s.walker_frame_ns.first())
                .sum::<u64>()
                / timed.len() as u64)
        );
        let nf = per.len().max(1) as f64;
        let mut ops = [(0u64, 0u64); 7];
        for f in timed.iter().flat_map(|s| s.frames.iter()) {
            for (a, b) in ops.iter_mut().zip(f.ops) {
                a.0 += b.0;
                a.1 += b.1;
            }
        }
        println!(
            "  a frame: {}",
            ops.iter()
                .zip(OPS)
                .map(|((n, px), k)| format!(
                    "{k} {:.1} ({:.2} MPix)",
                    *n as f64 / nf,
                    *px as f64 / 1e6 / nf
                ))
                .collect::<Vec<_>>()
                .join(", ")
        );
        if let Some(l) = live_avg_ms(&meta.live_gpu) {
            println!(
                "  replay GPU / live GPU: {:.3} / {l:.3} ms = {:.1}%",
                gpu.0,
                gpu.0 / l * 100.0
            );
        }
        let frames: Vec<&Frame> = timed.iter().flat_map(|s| s.frames.iter()).collect();
        if o.passes > 0 {
            print!("{}", pass_report::report(&frames, o.passes));
        }
        // The same draws every loop: the first timed loop's.
        if o.geometry {
            print!("{}", geometry::report(&timed[0].geo));
        }
        if o.rigid {
            print!("{}", geometry::rigid_report(&timed[0].geo));
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(status)
}

impl Replay {
    /// [`Replay::restore`] without the engine, for before the backend exists.
    fn restore_memory_only(&self) {
        for &(ea, len) in &self.zero {
            // SAFETY: the 4 GiB guest mapping covers every 32-bit range.
            unsafe { std::ptr::write_bytes(self.guest.add(ea as usize), 0, len as usize) };
        }
        for &(ea, d) in &self.base.mem {
            // SAFETY: the guest mapping; the mapped capture.
            unsafe { capture::copy(self.guest.add(ea as usize), d.as_ptr(), d.len()) };
        }
        for &(i, d) in &self.base.vars {
            if let Some(&(p, n)) = self.vars.get(i as usize) {
                // SAFETY: a C static of `n` bytes.
                unsafe { capture::copy(p, d.as_ptr(), n.min(d.len())) };
            }
        }
    }
}

/// The executable's entry point (the C runtime calls it).
///
/// # Safety
///
/// Called once by the C runtime with the process's arguments.
#[unsafe(no_mangle)]
pub extern "C" fn main(_argc: c_int, _argv: *const *const c_char) -> c_int {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let o = match parse(&args) {
        Ok(o) => o,
        Err(m) => {
            if !m.is_empty() {
                eprintln!("rsx-gpu-replay: {m}");
            }
            eprintln!("usage: {USAGE}");
            return 2;
        }
    };
    match real_main(&o) {
        Ok(s) => s,
        Err(m) => {
            eprintln!("rsx-gpu-replay: {m}");
            2
        }
    }
}

/// `--ps-dir`: the replacement hook, serving `DIR/<hash>.hlsl` with the `--ps-define`s.
/// The pipeline salt is shared: each option that changes the programs mixes its part in, so
/// `--wind` with `--ps-dir` keys pipelines by both (one would overwrite the other).
unsafe fn add_salt(part: u64) {
    static SALT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let s = SALT.fetch_xor(part, std::sync::atomic::Ordering::Relaxed) ^ part;
    // SAFETY: a plain store on the C side, any thread.
    unsafe { rsx_draw_engine_set_ps_salt(s) };
}

mod wind {
    use std::collections::HashSet;
    use std::ffi::{CStr, CString, c_char};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Mutex, OnceLock};

    use perihelion_mesh::wind::{Wind, alpha_tested, patch};

    /// `None`: every alpha-tested pipeline.
    static LIST: OnceLock<Option<HashSet<u64>>> = OnceLock::new();
    /// The last program returned, kept valid until the next call as the hook asks.
    static LAST: Mutex<Option<CString>> = Mutex::new(None);
    static ON: AtomicU32 = AtomicU32::new(0);
    static FRAME: AtomicU32 = AtomicU32::new(0);
    static STRENGTH: AtomicU32 = AtomicU32::new(0);

    /// The vertex hook alone, for `--fur` without `--wind`: no program marked, no sway.
    pub fn install_hook_only() {
        let _ = LIST.set(Some(std::iter::once(u64::MAX).collect()));
        // SAFETY: `replace` has the hook's signature and never unwinds.
        unsafe { super::rsx_draw_engine_set_vs_replace(Some(replace)) };
    }

    pub fn install(arg: &str, strength: f32) -> Result<(), String> {
        STRENGTH.store(strength.to_bits(), Ordering::Relaxed);
        let list = if arg == "auto" {
            None
        } else if arg == "all" {
            Some(HashSet::new())
        } else {
            let t = std::fs::read_to_string(arg).map_err(|e| format!("--wind {arg}: {e}"))?;
            let list: HashSet<u64> = t
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty() && !l.starts_with('#'))
                .map(|l| u64::from_str_radix(l.trim_start_matches("0x"), 16))
                .collect::<Result<_, _>>()
                .map_err(|e| format!("--wind {arg}: {e}"))?;
            // An empty set means `all`: a file listing nothing marks nothing.
            if list.is_empty() {
                eprintln!("[wind] {arg} lists no program: nothing marked");
                Some(std::iter::once(u64::MAX).collect())
            } else {
                Some(list)
            }
        };
        let _ = LIST.set(list);
        ON.store(1, Ordering::Relaxed);
        // SAFETY: `replace` has the hook's signature and never unwinds.
        unsafe {
            super::add_salt(0x7769_6e64);
            super::rsx_draw_engine_set_vs_replace(Some(replace));
            super::rsx_draw_engine_set_wind(0.0, strength);
        }
        Ok(())
    }

    pub fn frame() {
        if ON.load(Ordering::Relaxed) != 0 {
            let n = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
            // SAFETY: two floats, any thread.
            let s = f32::from_bits(STRENGTH.load(Ordering::Relaxed));
            unsafe { super::rsx_draw_engine_set_wind(n as f32 / 60.0, s) };
        }
    }

    unsafe extern "C" fn replace(
        vp: u64,
        fp: u64,
        vs: *const c_char,
        ps: *const c_char,
    ) -> *const c_char {
        // No pairing from an earlier pipeline survives into this one, whatever returns early.
        super::fur::unpair();
        // SAFETY: the engine passes two NUL-terminated programs for the call's duration.
        let (vs, ps) = unsafe { (CStr::from_ptr(vs), CStr::from_ptr(ps)) };
        let (Ok(vs), Ok(ps)) = (vs.to_str(), ps.to_str()) else {
            return std::ptr::null();
        };
        let chosen = match LIST.get() {
            Some(Some(l)) => l.is_empty() || l.contains(&vp),
            _ => alpha_tested(ps),
        };
        // Every program sways (strength 0 unless its arrays are foliage); the chosen mark.
        let patched = patch(vs, Wind::default(), chosen);
        if chosen {
            let what = if patched.is_some() {
                "marks foliage"
            } else {
                "no position input to sway"
            };
            eprintln!(
                "[wind] vp {vp:016x}: {what} ({})",
                perihelion_mesh::classify(vs).name()
            );
        }
        // Fur after wind (the RT capture patch, later in the backend, finds `ph_fur_k`).
        let patched = super::fur::vs(vp, fp, vs, patched.as_deref()).or(patched);
        let Some(p) = patched else {
            return std::ptr::null();
        };
        let Ok(c) = CString::new(p) else {
            return std::ptr::null();
        };
        let mut last = LAST
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        last.insert(c).as_ptr()
    }
}

/// `--fur FILE`: the shell-fur programs (perihelion-mesh `fur`). Lines: `vs HASH REG` (the
/// draw engine's vertex program hash), `text HASH REG` (xxh3 of the program text, a mesh
/// dump's `vertex_program`), `ps HASH` (a pixel program to patch on its own; the pixel program
/// built with a patched vertex program is patched anyway).
mod fur {
    use std::cell::Cell;
    use std::collections::{HashMap, HashSet};
    use std::ffi::{CStr, CString, c_char};
    use std::path::Path;
    use std::sync::OnceLock;

    use perihelion_mesh::fur::{Sheen, Strands, add_view, patch_ps_lit, patch_vs, text_hash};

    static VS: OnceLock<HashMap<u64, u8>> = OnceLock::new();
    /// The `sheen` line: the view-projection's first register and the lighting.
    static SHEEN: OnceLock<Option<(u32, Sheen)>> = OnceLock::new();
    static TEXT: OnceLock<HashMap<u64, u8>> = OnceLock::new();
    static PS: OnceLock<HashSet<u64>> = OnceLock::new();

    thread_local! {
        /// The vertex hook patched this pipeline's program: the hash of its pixel program,
        /// which the engine's pixel hook is asked for next on this thread (if it is asked at
        /// all), to be cut too. Keyed by that hash so a pipeline whose pixel hook is skipped
        /// can't pass its pairing on; and whether the vertex program passes the view (lit).
        static PAIRED: Cell<Option<(u64, bool)>> = const { Cell::new(None) };
    }

    /// Forgets any pairing (the start of each vertex hook call).
    pub fn unpair() {
        PAIRED.set(None);
    }

    pub fn install(path: &Path, vs_hook: bool) -> Result<(), String> {
        let t =
            std::fs::read_to_string(path).map_err(|e| format!("--fur {}: {e}", path.display()))?;
        let hex = |w: &str| u64::from_str_radix(w.trim_start_matches("0x"), 16).ok();
        let (mut vs, mut text, mut ps) = (HashMap::new(), HashMap::new(), HashSet::new());
        let (mut sheen, mut albedo) = (None, None);
        for l in t
            .lines()
            .map(|l| l.split('#').next().unwrap_or("").trim())
            .filter(|l| !l.is_empty())
        {
            // `albedo EXPR`: the coat's unlit colour in the pixel program, for the sheen's
            // light (the rest of the line, an HLSL expression).
            if let Some(expr) = l.strip_prefix("albedo ") {
                albedo = Some(&*Box::leak(expr.trim().to_owned().into_boxed_str()));
                continue;
            }
            let w: Vec<&str> = l.split_whitespace().collect();
            match w.as_slice() {
                [kind @ ("vs" | "text"), h, r] => {
                    let to = if *kind == "vs" { &mut vs } else { &mut text };
                    to.insert(
                        hex(h).ok_or("--fur: bad hash")?,
                        r.parse().map_err(|_| "--fur: bad register")?,
                    );
                }
                ["ps", h] => {
                    ps.insert(hex(h).ok_or("--fur: bad hash")?);
                }
                ["sheen", n @ ..] if n.len() == 7 => {
                    let r: Vec<u32> = n
                        .iter()
                        .map(|x| x.parse().map_err(|_| format!("--fur: `{l}`")))
                        .collect::<Result<_, _>>()?;
                    let b = |i: usize| u8::try_from(r[i]).map_err(|_| format!("--fur: `{l}`"));
                    sheen = Some((
                        r[0],
                        Sheen::new(b(1)?, b(2)?, [(b(3)?, b(4)?), (b(5)?, b(6)?)]),
                    ));
                }
                _ => return Err(format!("--fur: `{l}`")),
            }
        }
        if let Some((_, sh)) = &mut sheen {
            sh.albedo = albedo;
        }
        eprintln!(
            "[fur] {} vertex programs by hash, {} by text, {} pixel programs",
            vs.len(),
            text.len(),
            ps.len()
        );
        let _ = VS.set(vs);
        let _ = TEXT.set(text);
        let _ = PS.set(ps);
        let _ = SHEEN.set(sheen);
        perihelion_mesh::hook::set_fur(true);
        if vs_hook {
            super::wind::install_hook_only();
        }
        // SAFETY: `ps` has the hook's signature and never unwinds.
        unsafe { super::rsx_draw_engine_set_ps_replace(Some(ps_hook)) };
        Ok(())
    }

    /// `swayed` (or `vs`, as translated) patched when `vp` or either text is listed; pairs the
    /// pixel program `fp` with it.
    pub fn vs(vp: u64, fp: u64, vs: &str, swayed: Option<&str>) -> Option<String> {
        let text = TEXT.get();
        let reg = VS.get().and_then(|m| m.get(&vp)).or_else(|| {
            let t = text?;
            t.get(&text_hash(vs))
                .or_else(|| swayed.and_then(|s| t.get(&text_hash(s))))
        });
        let out = reg.and_then(|&r| patch_vs(swayed.unwrap_or(vs), r));
        let view = SHEEN.get().copied().flatten().map(|(v, _)| v);
        let (out, lit) = match (out, view) {
            (Some(p), Some(v)) => add_view(&p, v).map_or((Some(p), false), |l| (Some(l), true)),
            (out, _) => (out, false),
        };
        PAIRED.set(out.is_some().then_some((fp, lit)));
        out
    }

    unsafe extern "C" fn ps_hook(hash: u64, hlsl: *const c_char) -> *const c_char {
        let pair = PAIRED.take().filter(|&(h, _)| h == hash);
        let paired = pair.is_some();
        let sheen = pair
            .filter(|&(_, lit)| lit)
            .and(SHEEN.get().copied().flatten())
            .map(|(_, s)| s);
        if hlsl.is_null() || !(paired || PS.get().is_some_and(|p| p.contains(&hash))) {
            return std::ptr::null();
        }
        // SAFETY: the engine passes NUL-terminated text for the call's duration.
        let Ok(text) = unsafe { CStr::from_ptr(hlsl) }.to_str() else {
            return std::ptr::null();
        };
        let Some(c) = patch_ps_lit(text, Strands::default(), sheen.as_ref())
            .and_then(|p| CString::new(p).ok())
        else {
            return std::ptr::null();
        };
        // Kept for the process, as `--ps-dir`'s are: a few programs.
        Box::leak(c.into_boxed_c_str()).as_ptr()
    }
}

mod ps_replace {
    use std::collections::HashMap;
    use std::ffi::{CString, c_char};
    use std::path::Path;
    use std::sync::OnceLock;

    /// Hash to program, read once before the backend starts; leaked for the process.
    static PROGRAMS: OnceLock<HashMap<u64, CString>> = OnceLock::new();

    pub fn install(dir: &Path, defines: &[String]) -> Result<(), String> {
        let head: String = defines.iter().map(|d| format!("#define {d} 1\n")).collect();
        let mut map = HashMap::new();
        for e in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
            let path = e.map_err(|e| e.to_string())?.path();
            let Some(hash) = path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|_| path.extension().is_some_and(|x| x == "hlsl"))
                .and_then(|s| u64::from_str_radix(s, 16).ok())
            else {
                continue;
            };
            let src =
                std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let src = CString::new(format!("{head}{src}"))
                .map_err(|_| format!("{}: a NUL byte", path.display()))?;
            map.insert(hash, src);
        }
        eprintln!(
            "[ps-dir] {} replacement programs from {}, defines {defines:?}",
            map.len(),
            dir.display()
        );
        let salt = salt(&map);
        let _ = PROGRAMS.set(map);
        // SAFETY: `replace` has the hook's signature and never unwinds; the salt only keys pipelines.
        unsafe {
            super::add_salt(salt);
            super::rsx_draw_engine_set_ps_replace(Some(replace));
        }
        Ok(())
    }

    /// One salt per set of replacement programs (their text, defines included) and world-capture
    /// registers, so a `--cache` never hands back pipelines built from other programs: keyed by
    /// the defines alone, an RT directory got the plain directory's pipelines (no tracing, no
    /// capture) from a shared cache.
    fn salt(map: &HashMap<u64, CString>) -> u64 {
        let mut keys: Vec<_> = map.keys().copied().collect();
        keys.sort_unstable();
        let regs = format!(
            "{:?} {:?}",
            perihelion_runtime::rsx::rt::world_vp(),
            perihelion_runtime::rsx::rt::model()
        );
        keys.iter()
            .flat_map(|k| {
                k.to_le_bytes()
                    .into_iter()
                    .chain(map[k].as_bytes().iter().copied())
                    .chain([0])
            })
            .chain(regs.bytes())
            .fold(0x7073_2d64_6972_0001_u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
            })
    }

    unsafe extern "C" fn replace(hash: u64, _hlsl: *const c_char) -> *const c_char {
        PROGRAMS
            .get()
            .and_then(|m| m.get(&hash))
            .map_or(std::ptr::null(), |s| s.as_ptr())
    }
}

/// `--draw-log FILE`: one line per programmable draw from the draw engine's observer (fragment
/// program hash, first colour target size, blend on, texture units reading a target), with a
/// `present` line at each flip. Finds which programs draw particles, decals and full-screen passes.
mod draw_log {
    use std::fs::File;
    use std::io::{BufWriter, Write};
    use std::path::Path;
    use std::sync::Mutex;

    #[repr(C)]
    struct DrawInfo {
        fp_hash: u64,
        fc: *const f32,
        n_fc: u32,
        rt_w: u32,
        rt_h: u32,
        blend: u32,
        rt_tex_mask: u32,
        vc: *const f32,
        n_vc: u32,
        tex_hash: *const u64,
    }

    unsafe extern "C" {
        fn rsx_draw_engine_set_draw_observer(f: Option<unsafe extern "C" fn(*const DrawInfo)>);
    }

    static OUT: Mutex<Option<BufWriter<File>>> = Mutex::new(None);

    fn fc_wanted(hash: u64) -> bool {
        static WANTED: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
        hashes(&WANTED, "RSX_DRAW_LOG_FC").contains(&hash)
    }

    fn vc_wanted(hash: u64) -> bool {
        static WANTED: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
        hashes(&WANTED, "RSX_DRAW_LOG_VC").contains(&hash)
    }

    fn hashes<'a>(cell: &'a std::sync::OnceLock<Vec<u64>>, var: &str) -> &'a [u64] {
        cell.get_or_init(|| {
            std::env::var(var)
                .unwrap_or_default()
                .split(',')
                .filter_map(|h| u64::from_str_radix(h.trim(), 16).ok())
                .collect()
        })
    }

    pub fn install(path: &Path) -> Result<(), String> {
        let f = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        *OUT.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(BufWriter::new(f));
        // SAFETY: `observe` has the observer's signature and never unwinds.
        unsafe { rsx_draw_engine_set_draw_observer(Some(observe)) };
        Ok(())
    }

    pub fn present() {
        FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(w) = OUT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_mut()
        {
            let _ = writeln!(w, "present");
            let _ = w.flush();
        }
    }

    /// `RSX_FX_VIEW=HASH:SLOT:CAM:VIEW` (hex hash, decimal rows): for that program's draws, the
    /// view to world rows of the rigid 3x4 world to view transform in vertex constants
    /// VIEW..VIEW+2, with the camera position from constant CAM in their w, go to `fx_params`
    /// slots SLOT..SLOT+2, as a game's own observer would set them.
    fn fx_view() -> Option<(u64, usize, usize, usize)> {
        static V: std::sync::OnceLock<Option<(u64, usize, usize, usize)>> =
            std::sync::OnceLock::new();
        *V.get_or_init(|| {
            let s = std::env::var("RSX_FX_VIEW").ok()?;
            let mut it = s.split(':');
            let hash = u64::from_str_radix(it.next()?.trim(), 16).ok()?;
            let mut n = || it.next()?.trim().parse::<usize>().ok();
            Some((hash, n()?, n()?, n()?))
        })
    }

    fn set_fx_view(d: &DrawInfo) {
        let Some((hash, slot, cam, view)) = fx_view() else {
            return;
        };
        use perihelion_runtime::rsx::{camera, fx_params};
        if d.fp_hash != hash || d.vc.is_null() {
            return;
        }
        // SAFETY: the engine passes n_vc float4s at vc, valid for the call.
        let vc = unsafe { std::slice::from_raw_parts(d.vc.cast::<[f32; 4]>(), d.n_vc as usize) };
        let Some(c) = camera::from_constants(vc, camera::Layout { cam, view }) else {
            return;
        };
        camera::publish(c);
        let mut all = fx_params::get();
        if let Some(dst) = all.get_mut(slot..slot.saturating_add(3)) {
            dst.copy_from_slice(&c.view_to_world);
            fx_params::set(&all);
        }
    }

    static FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// `RSX_FX_REPROJ=HASH:SLOT:CLIP` (hex hash, decimal rows): at that program's first draw of
    /// each frame, the world to clip rows in vertex constants CLIP..CLIP+3 against the last
    /// frame's give where each pixel (by its depth) was last frame (`camera::reprojection`, rows x, y
    /// and w), into `fx_params` slots SLOT..SLOT+2, with SLOT+3's x 1 while it holds, as a game's own
    /// observer would set them for a temporal pass.
    fn set_fx_reproj(d: &DrawInfo) {
        type State = (u64, Option<camera::Mat4>);
        static SPEC: std::sync::OnceLock<Option<(u64, usize, usize)>> = std::sync::OnceLock::new();
        static LAST: Mutex<State> = Mutex::new((u64::MAX, None));
        use perihelion_runtime::rsx::{camera, fx_params};
        let Some((hash, slot, clip)) = *SPEC.get_or_init(|| {
            let s = std::env::var("RSX_FX_REPROJ").ok()?;
            let mut it = s.split(':');
            let hash = u64::from_str_radix(it.next()?.trim(), 16).ok()?;
            let mut n = || it.next()?.trim().parse::<usize>().ok();
            Some((hash, n()?, n()?))
        }) else {
            return;
        };
        if d.fp_hash != hash || d.vc.is_null() {
            return;
        }
        let frame = FRAME.load(std::sync::atomic::Ordering::Relaxed);
        let mut last = LAST
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if last.0 == frame {
            return;
        }
        // SAFETY: the engine passes n_vc float4s at vc, valid for the call.
        let vc = unsafe { std::slice::from_raw_parts(d.vc.cast::<[f32; 4]>(), d.n_vc as usize) };
        let now = camera::clip_rows(vc, clip);
        let h = last
            .1
            .zip(now)
            .and_then(|(l, n)| camera::reprojection(&l, &n));
        *last = (frame, now);
        let mut all = fx_params::get();
        if let Some(dst) = all.get_mut(slot..slot.saturating_add(4)) {
            let ok = if h.is_some() { 1.0 } else { 0.0 };
            let h = h.unwrap_or([
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]);
            dst[..3].copy_from_slice(&h);
            dst[3] = [ok, 0.0, 0.0, 0.0];
            fx_params::set(&all);
        }
    }

    /// `RSX_FX_INVCLIP=HASH:SLOT:CLIP` (hex hash, decimal rows): at that program's draws, the
    /// inverse of the world to clip rows in vertex constants CLIP..CLIP+3 (clip to world, four
    /// rows) into `fx_params` slots SLOT..SLOT+3, as a game's own observer would set them for
    /// passes that rebuild a pixel's world position from its depth.
    fn set_fx_invclip(d: &DrawInfo) {
        static SPEC: std::sync::OnceLock<Option<(u64, usize, usize)>> = std::sync::OnceLock::new();
        use perihelion_runtime::rsx::{camera, fx_params};
        let Some((hash, slot, clip)) = *SPEC.get_or_init(|| {
            let s = std::env::var("RSX_FX_INVCLIP").ok()?;
            let mut it = s.split(':');
            let hash = u64::from_str_radix(it.next()?.trim(), 16).ok()?;
            let mut n = || it.next()?.trim().parse::<usize>().ok();
            Some((hash, n()?, n()?))
        }) else {
            return;
        };
        if d.fp_hash != hash || d.vc.is_null() {
            return;
        }
        // SAFETY: the engine passes n_vc float4s at vc, valid for the call.
        let vc = unsafe { std::slice::from_raw_parts(d.vc.cast::<[f32; 4]>(), d.n_vc as usize) };
        let Some(inv) = camera::clip_rows(vc, clip).and_then(|m| camera::invert(&m)) else {
            return;
        };
        let mut all = fx_params::get();
        if let Some(dst) = all.get_mut(slot..slot.saturating_add(4)) {
            for (o, r) in dst.iter_mut().zip(inv) {
                #[allow(clippy::cast_possible_truncation)] // shader floats
                {
                    *o = r.map(|v| v as f32);
                }
            }
            fx_params::set(&all);
        }
    }

    unsafe extern "C" fn observe(d: *const DrawInfo) {
        let _ = std::panic::catch_unwind(|| {
            // SAFETY: the engine passes a valid record for the call.
            let Some(d) = (unsafe { d.as_ref() }) else {
                return;
            };
            set_fx_view(d);
            set_fx_reproj(d);
            set_fx_invclip(d);
            if let Some(w) = OUT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_mut()
            {
                let _ = write!(
                    w,
                    "{:016x} {}x{} blend {} rt_tex {:04x}",
                    d.fp_hash, d.rt_w, d.rt_h, d.blend, d.rt_tex_mask
                );
                // With --texdump: the textures it samples, by the dump's content hash.
                if !d.tex_hash.is_null() {
                    // SAFETY: the engine passes 16 hashes at tex_hash, valid for the call.
                    let th = unsafe { std::slice::from_raw_parts(d.tex_hash, 16) };
                    for (u, h) in th.iter().enumerate().filter(|(_, h)| **h != 0) {
                        let _ = write!(w, " t{u}={h:016x}");
                    }
                }
                // `RSX_DRAW_LOG_FC=HASH[,HASH]...`: those programs' fragment constants too.
                if fc_wanted(d.fp_hash) && !d.fc.is_null() {
                    // SAFETY: the engine passes n_fc float4s at fc, valid for the call.
                    let fc = unsafe { std::slice::from_raw_parts(d.fc, d.n_fc as usize * 4) };
                    for (i, c) in fc.as_chunks::<4>().0.iter().enumerate() {
                        let _ = write!(w, " c{i}=({},{},{},{})", c[0], c[1], c[2], c[3]);
                    }
                }
                // `RSX_DRAW_LOG_VC=HASH[,HASH]...`: the non-zero vertex constants of those draws.
                if vc_wanted(d.fp_hash) && !d.vc.is_null() {
                    // SAFETY: the engine passes n_vc float4s at vc, valid for the call.
                    let vc = unsafe { std::slice::from_raw_parts(d.vc, d.n_vc as usize * 4) };
                    for (i, c) in vc.as_chunks::<4>().0.iter().enumerate() {
                        if c.iter().any(|v| *v != 0.0) {
                            let _ = write!(w, " v{i}=({},{},{},{})", c[0], c[1], c[2], c[3]);
                        }
                    }
                }
                let _ = writeln!(w);
            }
        });
    }
}

/// `--foliage DENSITY,NEAR,FAR,VP[,MODEL]`.
fn foliage_arg(v: &str) -> Result<perihelion_mesh::fade::Foliage, String> {
    let bad = || format!("--foliage {v}: DENSITY,NEAR,FAR,VP[,MODEL]");
    let p: Vec<&str> = v.split(',').map(str::trim).collect();
    let f = |i: usize| p.get(i).and_then(|x| x.parse::<f32>().ok()).ok_or_else(bad);
    let r = |i: usize| p.get(i).and_then(|x| x.parse::<u32>().ok());
    if !(4..=5).contains(&p.len()) {
        return Err(bad());
    }
    Ok(perihelion_mesh::fade::Foliage {
        density: f(0)?,
        near: f(1)?,
        far: f(2)?,
        view_projection: r(3).ok_or_else(bad)?,
        model: if p.len() == 5 {
            Some(r(4).ok_or_else(bad)?)
        } else {
            None
        },
    })
}
