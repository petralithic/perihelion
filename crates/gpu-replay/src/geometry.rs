//! `--geometry`: triangles a frame draws, split by pass.
//!
//! The draw engine draws through a table of backend functions (`rsx_draw_backend` in
//! ps3recomp/libs/video/rsx_draw_engine.h). [`install`] copies the table the engine uses,
//! swaps in counting wrappers for the pipeline, target and draw entries, and hands the copy
//! back to the engine, so nothing in the engine changes and a run without the flag runs no
//! wrapper at all. Every wrapper forwards to the function it replaced with the same `user`.
//!
//! By the time a draw reaches the backend, quads, quad strips, fans and polygons are
//! triangle lists, so the topology is one of points, lines, line strip, triangles and
//! triangle strip.
//!
//! Each draw goes to one pass:
//! - depth only: no colour target bound, or colour bound with every channel masked off
//!   (shadow maps);
//! - scene: a colour target, depth test or write on, no blending (opaque and alpha-tested
//!   geometry, the shadow-caster candidates);
//! - other: everything else (blended or without depth: particles, HUD, post-processing).
//!
//! `--rigid` splits the same draws by vertex program. A program that reads constants
//! through the address register (`vp_c[(N + aK.c)]` in the decompiled text, how skinning
//! indexes its bone matrices) with an address loaded from a vertex input or a temporary
//! (a per-vertex index) is skinned; one whose addresses all come from constants (a
//! per-draw index) is counted apart as "per-draw index", since that can be a rigid draw or a
//! per-draw deformation; any other program is rigid. Rigid draws of cached geometry name
//! their geometry block, so the blocks they use bound the static meshes a frame draws.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_void};

unsafe extern "C" {
    pub(crate) fn rsx_draw_engine_backend() -> *const Table;
    pub(crate) fn rsx_draw_engine_set_backend(be: *const Table);
}

/// `sizeof(rsx_draw_backend)` on 64-bit hosts: 59 pointer-sized slots (its one `int`
/// field is padded to a slot). Checked against the C header with offsetof.
const SLOTS: usize = 59;
const PIPELINE_CREATE: usize = 16;
const BIND_TARGETS: usize = 18;
const BIND_PIPELINE: usize = 19;
const DRAW: usize = 29;
const DRAW_CACHED: usize = 38;
const DRAW_CACHED_VI: usize = 40;
const DRAW_CACHED_VI16: usize = 51;
/// Empty in the hook's table: a list sent by name alone has no indices to look at, so each comes with its
/// bytes, by `draw_cached_vi16`.
const DRAW_CACHED_KEPT16: usize = 57;

/// `rsx_be_render_state` word indices.
const RS_BLEND: usize = 4;
const RS_DEPTH_TEST: usize = 11;
const RS_DEPTH_WRITE: usize = 12;
const RS_COLOR_MASK: usize = 17;
const RS_COLOR_MASK_MRT: usize = 18;
const RS_BLEND_MRT: usize = 19;

/// `rsx_topology`.
const TOPO_TRIANGLES: u32 = 4;
const TOPO_TRIANGLE_STRIP: u32 = 5;

#[repr(C)]
pub(crate) struct Table([usize; SLOTS]);

pub const PASSES: [&str; 3] = ["depth only", "scene", "other"];

pub use perihelion_mesh::Src;

/// The classes `--rigid` splits draws into.
pub const CLASSES: [&str; 3] = ["rigid", "skinned", "per-draw index"];

/// A vertex program with indexed constant reads: its number (in order of first use), the
/// indexed reads in its text, and where its addresses come from.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Indexed {
    pub id: u32,
    pub reads: u32,
    pub src: Src,
}

impl Indexed {
    /// The index into [`CLASSES`].
    const fn class(self) -> usize {
        match self.src {
            Src::Input | Src::Temp => 1,
            Src::Constant => 2,
        }
    }
}

/// One frame's counts.
#[derive(Default, Clone)]
pub struct GeoFrame {
    pub draws: [u64; 3],
    pub tris: [u64; 3],
    pub largest: u64,
    /// `draws` and `tris` by class ([`CLASSES`]) and pass.
    pub class_draws: [[u64; 3]; 3],
    pub class_tris: [[u64; 3]; 3],
    /// Rigid draws of vertices uploaded with the draw (no cached geometry block).
    pub rigid_uploaded: u64,
    /// The cached geometry blocks rigid draws used.
    pub rigid_geoms: HashSet<u32>,
    /// Draws and triangles by indexed vertex program.
    pub by_prog: HashMap<Indexed, (u64, u64)>,
}

#[derive(Clone, Copy, Default)]
struct Pipe {
    depth: bool,
    blend: bool,
    writes_color: bool,
    indexed: Option<Indexed>,
}

struct State {
    real: &'static Table,
    pipes: HashMap<u32, Pipe>,
    /// Indexed vertex programs by their text.
    progs: HashMap<String, Indexed>,
    pipe: Pipe,
    color_bound: bool,
    frame: GeoFrame,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
}

/// Triangles a host draw of `n` vertices or indices makes.
pub const fn triangles(topology: u32, n: u32) -> u64 {
    match topology {
        TOPO_TRIANGLES => (n / 3) as u64,
        TOPO_TRIANGLE_STRIP => n.saturating_sub(2) as u64,
        _ => 0,
    }
}

pub use perihelion_mesh::indexed_reads;

/// The pass a draw goes to (an index into [`PASSES`]).
pub const fn pass(color_bound: bool, writes_color: bool, depth: bool, blend: bool) -> usize {
    if !color_bound || !writes_color {
        0
    } else if depth && !blend {
        1
    } else {
        2
    }
}

fn real<T: Copy>(slot: usize) -> T {
    STATE.with_borrow(|s| {
        let v = s.as_ref().expect("geometry hook installed").real.0[slot];
        // SAFETY: `T` is the slot's function-pointer type and the slot is non-null (only
        // non-null slots are wrapped).
        unsafe { std::mem::transmute_copy::<usize, T>(&v) }
    })
}

fn count(topology: u32, n: u32, geom: Option<u32>) {
    STATE.with_borrow_mut(|s| {
        let Some(s) = s.as_mut() else { return };
        let t = triangles(topology, n);
        let p = pass(
            s.color_bound,
            s.pipe.writes_color,
            s.pipe.depth,
            s.pipe.blend,
        );
        s.frame.draws[p] += 1;
        s.frame.tris[p] += t;
        s.frame.largest = s.frame.largest.max(t);
        let c = s.pipe.indexed.map_or(0, Indexed::class);
        s.frame.class_draws[c][p] += 1;
        s.frame.class_tris[c][p] += t;
        if let Some(k) = s.pipe.indexed {
            let e = s.frame.by_prog.entry(k).or_default();
            e.0 += 1;
            e.1 += t;
        } else if let Some(g) = geom {
            s.frame.rigid_geoms.insert(g);
        } else {
            s.frame.rigid_uploaded += 1;
        }
    });
}

type PipelineCreate = unsafe extern "C" fn(
    *mut c_void,
    *const i8,
    *const i8,
    *const u32,
    *const c_void,
    u32,
    u32,
    u32,
) -> u32;
unsafe extern "C" fn pipeline_create(
    user: *mut c_void,
    vs: *const i8,
    ps: *const i8,
    rs: *const u32,
    layout: *const c_void,
    stride: u32,
    fmt: u32,
    rt_count: u32,
) -> u32 {
    // SAFETY: forwarding the engine's own arguments.
    let h = unsafe {
        real::<PipelineCreate>(PIPELINE_CREATE)(user, vs, ps, rs, layout, stride, fmt, rt_count)
    };
    if h != 0 && !rs.is_null() {
        // SAFETY: `rs` is an rsx_be_render_state, valid for the call.
        let w = |i: usize| unsafe { *rs.add(i) };
        let mut p = Pipe {
            depth: w(RS_DEPTH_TEST) != 0 || w(RS_DEPTH_WRITE) != 0,
            blend: w(RS_BLEND) != 0 || w(RS_BLEND_MRT) != 0,
            writes_color: w(RS_COLOR_MASK) != 0 || w(RS_COLOR_MASK_MRT) != 0,
            indexed: None,
        };
        // SAFETY: the engine's NUL-terminated vertex shader text, valid for the call.
        let text = (!vs.is_null()).then(|| unsafe { CStr::from_ptr(vs) }.to_string_lossy());
        STATE.with_borrow_mut(|s| {
            if let Some(s) = s.as_mut() {
                if let Some(text) = text
                    && let Some((reads, src)) = indexed_reads(&text)
                {
                    let id = u32::try_from(s.progs.len()).unwrap_or(u32::MAX);
                    p.indexed = Some(*s.progs.entry(text.into_owned()).or_insert(Indexed {
                        id,
                        reads,
                        src,
                    }));
                }
                s.pipes.insert(h, p);
            }
        });
    }
    h
}

type BindPipeline = unsafe extern "C" fn(*mut c_void, u32);
unsafe extern "C" fn bind_pipeline(user: *mut c_void, h: u32) {
    STATE.with_borrow_mut(|s| {
        if let Some(s) = s.as_mut() {
            s.pipe = s.pipes.get(&h).copied().unwrap_or_default();
        }
    });
    // SAFETY: forwarding.
    unsafe { real::<BindPipeline>(BIND_PIPELINE)(user, h) };
}

type BindTargets = unsafe extern "C" fn(*mut c_void, *const u32, u32, u32);
unsafe extern "C" fn bind_targets(user: *mut c_void, surfaces: *const u32, n: u32, depth: u32) {
    let bound = !surfaces.is_null()
        // SAFETY: `n` handles at `surfaces`, valid for the call.
        && unsafe { std::slice::from_raw_parts(surfaces, n as usize) }
            .iter()
            .any(|&h| h != 0);
    STATE.with_borrow_mut(|s| {
        if let Some(s) = s.as_mut() {
            s.color_bound = bound;
        }
    });
    // SAFETY: forwarding.
    unsafe { real::<BindTargets>(BIND_TARGETS)(user, surfaces, n, depth) };
}

type Draw = unsafe extern "C" fn(*mut c_void, u32, *const c_void, u32, u32, *const u32, u32);
unsafe extern "C" fn draw(
    user: *mut c_void,
    topo: u32,
    v: *const c_void,
    vc: u32,
    stride: u32,
    idx: *const u32,
    ic: u32,
) {
    count(topo, if idx.is_null() { vc } else { ic }, None);
    // SAFETY: forwarding.
    unsafe { real::<Draw>(DRAW)(user, topo, v, vc, stride, idx, ic) };
}

type DrawCached = unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32);
unsafe extern "C" fn draw_cached(
    user: *mut c_void,
    topo: u32,
    geom: u32,
    vc: u32,
    stride: u32,
    ic: u32,
) {
    count(topo, if ic != 0 { ic } else { vc }, Some(geom));
    // SAFETY: forwarding.
    unsafe { real::<DrawCached>(DRAW_CACHED)(user, topo, geom, vc, stride, ic) };
}

type DrawCachedVi = unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, *const u32, u32, i32);
unsafe extern "C" fn draw_cached_vi(
    user: *mut c_void,
    topo: u32,
    geom: u32,
    vc: u32,
    stride: u32,
    idx: *const u32,
    ic: u32,
    vofs: i32,
) {
    count(topo, ic, Some(geom));
    // SAFETY: forwarding.
    unsafe { real::<DrawCachedVi>(DRAW_CACHED_VI)(user, topo, geom, vc, stride, idx, ic, vofs) };
}

type DrawCachedVi16 = unsafe extern "C" fn(*mut c_void, u32, u32, u32, *const u8, u32, i32);
unsafe extern "C" fn draw_cached_vi16(
    user: *mut c_void,
    geom: u32,
    vc: u32,
    stride: u32,
    idx: *const u8,
    ic: u32,
    vofs: i32,
) {
    count(TOPO_TRIANGLES, ic, Some(geom));
    // SAFETY: forwarding.
    unsafe { real::<DrawCachedVi16>(DRAW_CACHED_VI16)(user, geom, vc, stride, idx, ic, vofs) };
}

/// Wraps the engine's backend. Call once, on the walker thread, after the backend is up.
pub fn install() -> Result<(), String> {
    // SAFETY: the engine's current table, `SLOTS` slots, alive for the process.
    let cur = unsafe { rsx_draw_engine_backend() };
    if cur.is_null() {
        return Err("--geometry: the draw engine has no backend".into());
    }
    // SAFETY: as above; the engine never frees its table.
    let real: &'static Table = unsafe { &*cur };
    let mut t = Box::new(Table(real.0));
    t.0[DRAW_CACHED_KEPT16] = 0;
    let wraps: [(usize, usize); 7] = [
        (PIPELINE_CREATE, pipeline_create as *const () as usize),
        (BIND_TARGETS, bind_targets as *const () as usize),
        (BIND_PIPELINE, bind_pipeline as *const () as usize),
        (DRAW, draw as *const () as usize),
        (DRAW_CACHED, draw_cached as *const () as usize),
        (DRAW_CACHED_VI, draw_cached_vi as *const () as usize),
        (DRAW_CACHED_VI16, draw_cached_vi16 as *const () as usize),
    ];
    for (slot, f) in wraps {
        if real.0[slot] != 0 {
            t.0[slot] = f;
        }
    }
    STATE.set(Some(State {
        real,
        pipes: HashMap::new(),
        progs: HashMap::new(),
        pipe: Pipe::default(),
        color_bound: true,
        frame: GeoFrame::default(),
    }));
    // SAFETY: a table that lives for the process; this thread is the walker.
    unsafe { rsx_draw_engine_set_backend(Box::leak(t)) };
    Ok(())
}

/// The counts since the last call (one frame when called at each present).
pub fn take() -> Option<GeoFrame> {
    STATE.with_borrow_mut(|s| s.as_mut().map(|s| std::mem::take(&mut s.frame)))
}

/// p50, p95 and max of draws and triangles per pass over `frames`, and the largest draw.
pub fn report(frames: &[GeoFrame]) -> String {
    let pick = |v: &mut Vec<u64>| -> (u64, u64, u64) {
        v.sort_unstable();
        let r = |p: usize| {
            v.get((v.len() * p).div_ceil(100).saturating_sub(1))
                .copied()
                .unwrap_or(0)
        };
        (r(50), r(95), v.last().copied().unwrap_or(0))
    };
    let mut out = format!(
        "  geometry over {} frames (p50 / p95 / max a frame):\n",
        frames.len()
    );
    let mut line = |name: &str, d: &dyn Fn(&GeoFrame) -> u64, t: &dyn Fn(&GeoFrame) -> u64| {
        let (d50, d95, dm) = pick(&mut frames.iter().map(d).collect());
        let (t50, t95, tm) = pick(&mut frames.iter().map(t).collect());
        out +=
            &format!("    {name:<11} draws {d50} / {d95} / {dm}; triangles {t50} / {t95} / {tm}\n");
    };
    for (i, n) in PASSES.iter().enumerate() {
        line(n, &|f| f.draws[i], &|f| f.tris[i]);
    }
    line("all", &|f| f.draws.iter().sum(), &|f| f.tris.iter().sum());
    out += &format!(
        "    largest single draw: {} triangles\n",
        frames.iter().map(|f| f.largest).max().unwrap_or(0)
    );
    out
}

fn pct(a: u64, b: u64) -> f64 {
    #[allow(clippy::cast_precision_loss, reason = "a share for a report")]
    if b == 0 {
        0.0
    } else {
        a as f64 * 100.0 / b as f64
    }
}

/// `--rigid`: draws and triangles by pass and class ([`CLASSES`]), a frame (p50 / p95 /
/// max) and over all `frames` with each class's share; the cached geometry blocks rigid
/// draws use; the indexed programs.
pub fn rigid_report(frames: &[GeoFrame]) -> String {
    let pick = |mut v: Vec<u64>| -> String {
        v.sort_unstable();
        let r = |p: usize| {
            v.get((v.len() * p).div_ceil(100).saturating_sub(1))
                .copied()
                .unwrap_or(0)
        };
        format!("{} / {} / {}", r(50), r(95), v.last().copied().unwrap_or(0))
    };
    let mut out = format!(
        "  rigid vs skinned over {} frames (a frame p50 / p95 / max; capture total, share):\n",
        frames.len()
    );
    let rows: [(&str, &[usize]); 4] = [
        (PASSES[0], &[0]),
        (PASSES[1], &[1]),
        (PASSES[2], &[2]),
        ("all", &[0, 1, 2]),
    ];
    for (name, ps) in rows {
        let col = |what: &str, by: fn(&GeoFrame) -> &[[u64; 3]; 3]| {
            let per: Vec<Vec<u64>> = (0..CLASSES.len())
                .map(|c| {
                    frames
                        .iter()
                        .map(|f| ps.iter().map(|&p| by(f)[c][p]).sum())
                        .collect()
                })
                .collect();
            let totals: Vec<u64> = per.iter().map(|v| v.iter().sum()).collect();
            let all: u64 = totals.iter().sum();
            let mut s = format!("    {name:<11} {what:<9}");
            for (c, v) in per.into_iter().enumerate() {
                s += &format!(
                    " {} {} ({}, {:.1}%);",
                    CLASSES[c],
                    pick(v),
                    totals[c],
                    pct(totals[c], all)
                );
            }
            s.pop();
            s + "\n"
        };
        out += &col("draws", |f| &f.class_draws);
        out += &col("triangles", |f| &f.class_tris);
    }
    let all: HashSet<u32> = frames
        .iter()
        .flat_map(|f| f.rigid_geoms.iter().copied())
        .collect();
    out += &format!(
        "    rigid cached geometry blocks a frame {}; {} distinct over the capture\n    rigid draws of uploaded vertices a frame {}\n",
        pick(frames.iter().map(|f| f.rigid_geoms.len() as u64).collect()),
        all.len(),
        pick(frames.iter().map(|f| f.rigid_uploaded).collect())
    );
    let mut progs: HashMap<Indexed, (u64, u64)> = HashMap::new();
    for f in frames {
        for (k, v) in &f.by_prog {
            let e = progs.entry(*k).or_default();
            e.0 += v.0;
            e.1 += v.1;
        }
    }
    let mut progs: Vec<_> = progs.into_iter().collect();
    progs.sort_unstable_by_key(|(k, v)| (std::cmp::Reverse(v.1), k.id));
    out += &format!(
        "    indexed vertex programs drawn: {} (capture totals)\n",
        progs.len()
    );
    for (k, (d, t)) in progs {
        out += &format!(
            "      program {:>3}: {:>3} indexed reads, address from {:?}; {d} draws, {t} triangles\n",
            k.id, k.reads, k.src
        );
    }
    out
}
