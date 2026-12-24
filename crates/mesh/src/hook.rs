//! The backend hook: dumps each new mesh once, and draws a pack's replacement in place of
//! the draw it replaces.
//!
//! [`wrap`] takes the draw engine's backend table (`rsx_draw_backend`) and returns a copy
//! whose pipeline, geometry and draw entries go through here first, as `rsx-gpu-replay
//! --geometry` does. A game hands [`wrap`] to `rsx_draw_engine_set_backend_wrap`, which the
//! engine calls on its own thread at the next present; the replay calls it directly. Nothing
//! is wrapped until [`configure`] has been called with a dump folder or a pack.
//!
//! What it keeps: each pipeline's vertex program class ([`crate::classify`]), its attribute
//! registers (`rsx_vertex_layout_plan.mask`) and whether it tests or writes depth; a copy of
//! each cached geometry block (`geom_upload`) with a hash of it, so a later draw of the block
//! can be keyed. A draw is keyed when its pipeline has depth (3D geometry, not the HUD or
//! full-screen passes) and it draws triangles: the key of its [`Mesh`], memoised by a hash of
//! what the draw names (the block's hash or the uploaded bytes, its indices, base vertex and
//! layout), so a mesh drawn every frame is cut out of its block once.
//!
//! Every draw goes through a fast path first: an identity built on the stack from what the
//! draw names (its pipeline, the block's content hash, counts, base vertex, the guest address
//! of 16-bit indices) and the first and last few indices and vertices. A frame draws in the
//! same order as the last, so the identity is first compared with the next entry of the
//! previous sequence (read in order, so the memory stays ahead of it), and looked up in a
//! table only when the order changes. A known draw costs that and no hashing of its data, no
//! allocation, no lock and no reference count; a replaced one draws the resident block
//! straight from the entry. One draw in 256 is checked against its full fingerprint, and a draw
//! site whose contents change every frame (particles, streamed geometry) stops being keyed
//! after 64 different contents, but for one in 16, when nothing is being dumped.
//!
//! A pack's replacement for a rigid draw is read and encoded ([`crate::encode`]) on a loader
//! thread the first time its key is drawn (the original is drawn until then), uploaded once
//! as a geometry block by the drawing thread, and drawn with `draw_cached` in place
//! of the original, with the same pipeline, constants and textures, so the rest of the frame
//! is untouched. Skinned draws are replaced likewise when the pack says `skinned 1` (their
//! bind pose is the key; the vertex program still skins). Per-draw index draws, points and
//! lines are drawn as they are.
//! `Config::replace_on` (the game's look switch) is asked every 256 draws.
//!
//! Foliage from the pack's lists ([`crate::pack`]): a draw of a surface in `scatter.txt` is
//! replaced, held by the pack or not, with copies of each plant added ([`crate::scatter`]); a
//! draw of a surface in `wind.txt` (with any program but a per-draw index one) gets its sway
//! word from the engine's `rsx_draw_engine_wind_word` ([`set_wind_mark`]) each time it is drawn
//! while replacements are on, and is drawn with that word in `vp_posscale.w` (the vertex
//! constants rebound around the draw), so it sways in every pass alike, scaled to the surface's
//! own plants (measured once per key on the draw's mesh, [`sway_of`]: 16-bit positions reach the
//! program in thousands of units). Either list makes draws of more pipelines go through here.
//!
//! The dump writes `<key>.glb` ([`crate::glb`], with the class, layout and vertex program in
//! its extras) and a line in `index.txt` on a writer thread, once per key and run; files
//! already there are kept. A key first keyed by an alpha-tested pipeline (plants and other
//! cards) is logged as `KEY: drawn alpha-tested`, for a level's foliage lists.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char, c_void};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};

use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::fade::Foliage;
use crate::pack::{Pack, dump_extras, key_name};
use crate::skin_lod::{SkinLod, Track};
use crate::wind::{Sway, sway_of};
use crate::{
    Class, Indices, Mesh, TOPO_TRIANGLE_STRIP, TOPO_TRIANGLES, bone_base, bone_index_input,
    classify, glb,
};

/// Android's backend has one more slot, `set_half_rate`, right after `set_depth_bounds`
/// (slot 27), so every later slot is one further on (a game's Android patch asserts it).
const AFTER_27: usize = cfg!(target_os = "android") as usize;

/// `sizeof(rsx_draw_backend)` in pointer slots, and the slots wrapped (checked against the
/// C header by `_Static_assert`s in `rsx_draw_engine.c`).
const SLOTS: usize = 55 + AFTER_27;
const SHUTDOWN: usize = 2;
const PIPELINE_CREATE: usize = 16;
const BIND_PIPELINE: usize = 19;
const DRAW: usize = 28 + AFTER_27;
const GEOM_UPLOAD: usize = 35 + AFTER_27;
const GEOM_RELEASE: usize = 36 + AFTER_27;
const DRAW_CACHED: usize = 37 + AFTER_27;
const DRAW_CACHED_VI: usize = 39 + AFTER_27;
const DRAW_CACHED_VI16: usize = 50 + AFTER_27;
const BIND_VS_CONSTANTS: usize = 20;
const SET_VIEWPORT: usize = 24;
const PRESENT: usize = 31 + AFTER_27;
const BIND_VS_CONSTANTS_DELTA: usize = 38 + AFTER_27;
const DRAW_CACHED_RANGES: usize = 52 + AFTER_27;
const GEOM_FAILED: usize = 53 + AFTER_27;
const GEOM_RESET: usize = 54 + AFTER_27;

/// `rsx_be_render_state` word indices.
const RS_DEPTH_TEST: usize = 11;
const RS_DEPTH_WRITE: usize = 12;

#[repr(C)]
pub struct Table([usize; SLOTS]);

/// What the hook does.
pub struct Config {
    /// Write each new mesh here.
    pub dump_dir: Option<PathBuf>,
    /// Draw these replacements.
    pub pack: Option<Pack>,
    /// Whether replacements are drawn now (asked per draw; a look switch).
    pub replace_on: fn() -> bool,
    /// Draw the pack's virtualized meshes ([`crate::virt`]) where it has them: off when `None`.
    pub virt: Option<VirtConfig>,
}

/// Virtualized geometry's settings.
#[derive(Clone, Copy, Debug)]
pub struct VirtConfig {
    /// The game's view-projection: its first vertex-constant register (four rows).
    pub view_projection: u32,
    /// The draw's model matrix: its first register (three rows), when the game has one.
    pub model: Option<u32>,
    /// The error a cluster may show, in pixels (the controller raises it to hold the budget).
    pub tau: f32,
    /// Triangles a frame for virtualized meshes.
    pub budget: usize,
}

struct Pipe {
    class: Class,
    depth: bool,
    attrs: Vec<u8>,
    /// The attribute registers, a bit each.
    mask: u16,
    vs_hash: u64,
    bone: Option<u8>,
    /// A skinned program's first bone register ([`bone_base`]).
    bone_base: Option<u32>,
    /// Its vertex program takes shell heights off (`crate::fur::patch_vs`): it draws a furry
    /// replacement with its shells. Any other program draws only the base mesh, so a pass the
    /// game hasn't paired with a fur program (whose texture coordinates would carry the
    /// heights) never draws shells.
    fur: bool,
    /// Its pixel program cuts by alpha (`discard`, `clip`): leaves, grass and other cards.
    alpha: bool,
}

struct Block {
    bytes: Arc<[u8]>,
    indices: Option<Arc<[u32]>>,
    hash: u64,
}

struct Repl {
    /// The uploaded block, or 0: drawn from `mesh` with `draw`. Updated atomically if the
    /// backend evicts or resets the geometry heap and the draw re-uploads it.
    geom: AtomicU32,
    mesh: Mesh,
    /// The indices of the mesh without its shells (all of them when it has none): they come
    /// first ([`crate::fur::shells`]).
    base_ic: u32,
    /// Its shells, when it has some.
    shells: Option<Shells>,
    /// A virtualized mesh: its clusters (`mesh.indices` holds every cluster's triangles) and
    /// the ray-tracing proxy's pieces, drawn when the view isn't known.
    virt: Option<Virt>,
    /// A scattered mesh: where each plant's copies are, thinned with distance.
    fade: Option<Fade>,
}

/// A scattered mesh's originals (its first `base` indices) and plants' copies
/// ([`crate::fade`]).
struct Fade {
    base: u32,
    clumps: Vec<crate::scatter::Clump>,
}

impl Repl {
    /// Its resident block, or 0 when it has none or the heap reset took it.
    fn live(&self) -> u32 {
        match self.geom.load(Ordering::Acquire) {
            NEEDS_UPLOAD => 0,
            g => g,
        }
    }

    /// How many indices a draw with `pipe` takes: the shells only for a fur program.
    const fn ic(&self, pipe: &Pipe) -> u32 {
        if pipe.fur {
            self.mesh.indices.len() as u32
        } else {
            self.base_ic
        }
    }
}

/// A furry replacement's shells ([`crate::fur::shells`]): after the base, in rank order.
#[derive(Clone, Copy, Debug)]
struct Shells {
    /// The surface's shell count ([`crate::fur::Fur::shells`]).
    count: u8,
    /// Indices a shell.
    ic: u32,
    /// A strand cell, in mesh units ([`crate::fur::CELL_PER_LENGTH`] of the fur length).
    cell: f32,
}

/// A furry draw whose shells thin with distance ([`set_fur_lod`]).
#[derive(Clone, Copy)]
struct FurSite {
    /// Its program's first bone register.
    base: u32,
    base_ic: u32,
    shells: Shells,
}

struct Virt {
    clusters: Vec<crate::cluster::Cluster>,
    proxy: Vec<u32>,
}

/// For keys that are already hashes (and small handles): one multiply, no `SipHash`.
#[derive(Default)]
struct Fast(u64);

impl Hasher for Fast {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 ^= self.0 >> 29;
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<Fast>>;
type FastSet<K> = HashSet<K, BuildHasherDefault<Fast>>;

/// What a known draw does: drawn as it is, or replaced.
#[derive(Clone)]
enum Hit {
    Pass,
    /// A resident block: `draw_cached(TRIANGLES, geom, vc, stride, ic)`, re-uploaded when
    /// the backend evicted or reset it, or drawn from the mesh when the upload is refused.
    Cached {
        r: Arc<Repl>,
        ic: u32,
    },
    /// No block upload in this backend: drawn from the mesh each time, with this many of its
    /// indices ([`Repl::ic`]).
    Mesh(Arc<Repl>, u32),
    /// A virtualized mesh's resident block: a cluster cut a draw.
    Virtual(Arc<Repl>),
    /// A scattered mesh's resident block: its originals and the copies its view shows.
    Faded(Arc<Repl>),
    /// Being read and encoded: drawn as it is until then.
    Pending {
        key: u64,
    },
}

/// A draw seen before, by identity.
struct Seen {
    /// Whether it is replaced (when the look switch is on).
    hit: Hit,
    /// Its place in [`Hot::seq`].
    pos: u32,
    /// Its surface sways (the pack's `wind.txt`): each draw marks its arrays with this.
    wind: Option<Sway>,
}

/// A skinned replacement that takes distance levels ([`crate::skin_lod`]).
#[derive(Clone, Copy)]
struct LodSite {
    key: u64,
    /// Its program's first bone register.
    base: u32,
    /// The original's triangles, to tell the pack's own replacement's levels.
    tris: u64,
}

struct Job {
    key: u64,
    mesh: Mesh,
    class: Class,
    vs_hash: u64,
    bone: Option<u8>,
}

/// A replacement read and encoded by the loader thread, waiting for the drawing thread.
/// With the index count of the mesh without its shells, and a virtualized mesh's clusters.
type Loaded = (
    u64,
    Result<(Mesh, u32, Option<Shells>, Option<Virt>, Option<Fade>), String>,
);

struct State {
    real: &'static Table,
    pack: Option<Arc<Pack>>,
    /// To the loader thread: a key and the live draw's mesh to encode against (and the
    /// levels to smooth it at, for [`skin_lod`]).
    load: Option<Sender<Request>>,
    loaded: Option<Receiver<Loaded>>,
    /// Sent to the loader, not yet back.
    pending: FastSet<u64>,
    /// Installed since the drawing thread last looked.
    ready: Vec<u64>,
    shut: bool,
    dump: Option<Sender<Job>>,
    pipes: FastMap<u32, Arc<Pipe>>,
    blocks: FastMap<u32, Block>,
    memo: FastMap<u64, Option<u64>>,
    dumped: FastSet<u64>,
    /// Keys a dump saw drawn by an alpha-tested pipeline (logged once each, for a level's
    /// foliage lists).
    alpha_seen: FastSet<u64>,
    repl: FastMap<u64, Option<Arc<Repl>>>,
    sites: FastMap<u64, u32>,
    /// Block contents by hash, shared by every block holding them.
    contents: FastMap<u64, Contents>,
    /// Every block handle uploaded so far.
    handles: FastSet<u32>,
    /// Surfaces with a version that couldn't be smoothed like the rest: none is replaced.
    banned: FastSet<u64>,
    /// Versions of pack surfaces the pack doesn't hold, smoothed on the loader: their surface.
    derived: FastMap<u64, u64>,
    /// How many versions of each surface have been smoothed on the loader.
    versions: FastMap<u64, u32>,
    /// How many versions of each surface have been dumped.
    dumped_versions: FastMap<u64, u32>,
    /// Replacements dropped by [`refur`], their blocks released once no thread draws them.
    retired: Vec<Arc<Repl>>,
    /// How each key's surface sways (the pack's `wind.txt`), found once per key.
    sways: FastMap<u64, Option<Sway>>,
    /// What the last [`slow`] found for [`Seen::wind`].
    last_wind: Option<Sway>,
    /// What the last [`slow`] found for [`Hot::lod_site`]: a skinned replacement's
    /// distance-level site.
    last_lod: Option<LodSite>,
    /// What the last [`slow`] found for [`Hot::fur_site`].
    last_fur: Option<FurSite>,
}

static CONFIG: Mutex<Option<Config>> = Mutex::new(None);
static STATE: Mutex<Option<State>> = Mutex::new(None);
static REAL: OnceLock<&'static Table> = OnceLock::new();

/// Sets what [`wrap`] will do. Call before it; later calls are ignored once wrapped.
pub fn configure(cfg: Config) {
    if let Ok(mut c) = CONFIG.lock() {
        *c = Some(cfg);
    }
}

fn log(msg: &str) {
    let _ = writeln!(std::io::stderr(), "[mesh] {msg}");
}

/// More new contents than this from one vertex program in one layout is streamed geometry
/// (terrain or culled index lists rebuilt every frame): never the same again, so not worth a
/// pack entry. The dump drops the whole group and its files.
const MAX_DUMP_GROUP: usize = 4096;

fn start_dump(dir: PathBuf) -> Option<Sender<Job>> {
    if let Err(e) = std::fs::create_dir_all(&dir) {
        log(&format!("dump {}: {e}", dir.display()));
        return None;
    }
    let (tx, rx) = std::sync::mpsc::channel::<Job>();
    std::thread::Builder::new()
        .name("mesh-dump".into())
        .spawn(move || {
            let mut index = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join("index.txt"))
                .ok();
            let mut n = 0u64;
            let mut groups: HashMap<(u64, Vec<u8>), Vec<PathBuf>> = HashMap::new();
            let mut streamed: HashSet<(u64, Vec<u8>)> = HashSet::new();
            for j in rx {
                let name = key_name(j.key);
                let path = dir.join(format!("{name}.glb"));
                let group = (j.vs_hash, j.mesh.attrs.clone());
                if streamed.contains(&group) {
                    continue;
                }
                let files = groups.entry(group.clone()).or_default();
                if files.len() >= MAX_DUMP_GROUP {
                    let mut gone = HashSet::new();
                    for f in files.drain(..) {
                        let _ = std::fs::remove_file(&f);
                        if let Some(n) = f.file_stem().and_then(|x| x.to_str()) {
                            gone.insert(n.to_string());
                        }
                    }
                    // Their lines leave the index too (rewritten whole, then appended to again).
                    drop(index.take());
                    let idx = dir.join("index.txt");
                    let kept: String = std::fs::read_to_string(&idx)
                        .unwrap_or_default()
                        .lines()
                        .filter(|l| !l.split(' ').next().is_some_and(|n| gone.contains(n)))
                        .flat_map(|l| [l, "\n"])
                        .collect();
                    let tmp = dir.join("index.txt.tmp");
                    if let Err(e) =
                        std::fs::write(&tmp, kept).and_then(|()| std::fs::rename(&tmp, &idx))
                    {
                        log(&format!("{}: {e}", idx.display()));
                    }
                    index = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&idx)
                        .ok();
                    log(&format!(
                        "vertex program {} layout {:?}: streamed (over {MAX_DUMP_GROUP} contents), not dumped",
                        key_name(group.0),
                        group.1
                    ));
                    groups.remove(&group);
                    streamed.insert(group);
                    continue;
                }
                files.push(path.clone());
                let layout: Vec<String> = j.mesh.attrs.iter().map(u8::to_string).collect();
                let note = match j.class {
                    Class::Rigid => "",
                    Class::Skinned => "bind-pose; bones raw, no glTF skin",
                    Class::PerDraw => "per-draw index; not replaced",
                };
                if !path.exists() {
                    let extras = dump_extras(&j.mesh, j.key, j.class.name(), j.vs_hash, j.bone);
                    let bytes = glb::write(&j.mesh, &j.mesh.semantics(), &name, extras);
                    if let Err(e) = std::fs::write(&path, bytes) {
                        log(&format!("{}: {e}", path.display()));
                        continue;
                    }
                    if let Some(f) = index.as_mut() {
                        let _ = writeln!(
                            f,
                            "{name} {} {} {} {} {note}",
                            j.class.name(),
                            j.mesh.vertex_count(),
                            j.mesh.triangle_count(),
                            layout.join(",")
                        );
                    }
                }
                n += 1;
                if n.is_power_of_two() {
                    log(&format!("dumped {n} meshes into {}", dir.display()));
                }
            }
        })
        .ok()?;
    Some(tx)
}

/// Whether furry surfaces grow shell fur (read as each replacement loads).
static FUR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Furry surfaces a game lists in code, beside its pack's `fur.txt` (which wins).
static FUR_SURFACES: std::sync::RwLock<Vec<(u64, crate::fur::Fur)>> =
    std::sync::RwLock::new(Vec::new());

/// A change of [`FUR`] not yet applied to installed replacements.
static FUR_CHANGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turns shell fur on or off (the Remastered look's switch, and thermal shedding; Classic never
/// draws a replacement). On a change the drawing thread drops the furry surfaces' installed
/// replacements, which load again with or without shells, and releases their blocks once no
/// thread draws them (this thread checks the epoch before it draws).
pub fn set_fur(on: bool) {
    if FUR.swap(on, Ordering::Relaxed) != on {
        FUR_CHANGED.store(true, Ordering::Release);
        // Every thread's cached decisions start over, so the next draw reaches `install`.
        EPOCH.fetch_add(1, Ordering::Relaxed);
    }
}

/// After a [`set_fur`] change (drawing thread): the furry surfaces' replacements leave
/// `repl`, to load again, and wait in `retired` until no thread's [`Hot`] holds them.
fn refur(s: &mut State) {
    if FUR_CHANGED.swap(false, Ordering::Acquire)
        && let Some(pack) = s.pack.clone()
    {
        let furry: Vec<u64> = s
            .repl
            .iter()
            .filter(|(_, r)| r.is_some())
            .map(|(&k, _)| k)
            .filter(|k| {
                s.derived
                    .get(k)
                    .copied()
                    .or_else(|| pack.surface_of(*k))
                    .is_some_and(|sf| fur_of(&pack, sf).is_some())
            })
            .collect();
        for k in &furry {
            if let Some(Some(r)) = s.repl.remove(k) {
                s.retired.push(r);
            }
        }
        if !furry.is_empty() {
            log(&format!(
                "fur switched: {} replacements reload",
                furry.len()
            ));
            EPOCH.fetch_add(1, Ordering::Relaxed);
        }
    }
    if s.retired.is_empty() {
        return;
    }
    // Another drawing thread may hold a block handle from before the epoch bump in its `Hot`
    // until its next draw: with more than one, the blocks are kept (as many as switches).
    if HOTS.load(Ordering::Relaxed) > 1 {
        return;
    }
    let can_release = s.real.0[GEOM_RELEASE] != 0;
    s.retired.retain(|r| {
        if Arc::strong_count(r) > 1 {
            return true;
        }
        let geom = r.live();
        if geom != 0 && can_release {
            // SAFETY: the backend's own release of a block this hook uploaded, which no
            // thread draws any more (no other holder of its `Repl`).
            unsafe { real::<GeomRelease>(GEOM_RELEASE)(user(), geom) };
        }
        false
    });
}

/// Adds furry surfaces ([`crate::subdiv::surface_key`]) for packs whose `fur.txt` doesn't
/// list them; a surface already added keeps its first settings.
pub fn add_fur(surfaces: &[(u64, crate::fur::Fur)]) {
    let mut s = FUR_SURFACES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for &(k, f) in surfaces {
        if !s.iter().any(|(x, _)| *x == k) {
            s.push((k, f));
        }
    }
}

/// Where fur grows on surfaces a game gives a coverage for ([`add_fur_coverage`]).
static FUR_COVERAGE: std::sync::RwLock<Vec<(u64, std::sync::Arc<crate::fur::Coverage>)>> =
    std::sync::RwLock::new(Vec::new());

/// Fur on `surface` grows only where `c` says ([`crate::fur::Coverage`]): a coat that stops at
/// a face, a hand or a sleeve. Without one, the whole surface grows fur. The first given wins.
pub fn add_fur_coverage(surface: u64, c: crate::fur::Coverage) {
    let mut s = FUR_COVERAGE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !s.iter().any(|(k, _)| *k == surface) {
        s.push((surface, std::sync::Arc::new(c)));
    }
}

fn fur_coverage(surface: u64) -> Option<std::sync::Arc<crate::fur::Coverage>> {
    FUR_COVERAGE
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|(k, _)| *k == surface)
        .map(|(_, c)| c.clone())
}

/// How `surface` grows fur: the pack's `fur.txt`, else the game's list.
fn fur_of(pack: &Pack, surface: u64) -> Option<crate::fur::Fur> {
    pack.fur_of(surface).or_else(|| {
        FUR_SURFACES
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .find(|(k, _)| *k == surface)
            .map(|(_, f)| *f)
    })
}

/// The draw engine's `rsx_draw_engine_wind_word`, for draws of surfaces the pack's `wind.txt`
/// lists: `(height, anchor, hanging)`, the surface's [`Sway`], to the draw's `vp_posscale.w`
/// word at the wind's strength (0: the wind is off).
pub type WindMark = unsafe extern "C" fn(f32, f32, i32) -> u32;
static WIND_MARK: OnceLock<WindMark> = OnceLock::new();

/// Gives the hook the draw engine's `rsx_draw_engine_wind_word`, which it calls for each draw
/// of a surface the pack's `wind.txt` lists (only while replacements are on); the draw then
/// runs with that word, so the surface sways in every pass alike, scaled to its plants
/// ([`sway_of`]). Without it `wind.txt` does nothing. The first call counts.
pub fn set_wind_mark(f: WindMark) {
    let _ = WIND_MARK.set(f);
}

/// Bumped by the loader thread for each replacement it finishes.
static LOADED: AtomicU32 = AtomicU32::new(0);

/// The loader thread's way in and out.
type Loader = (Sender<Request>, Receiver<Loaded>);

/// A key, the live draw's mesh, and the levels to smooth it at instead of the pack's own (a
/// distance level, kept under [`crate::skin_lod::key_at`]).
type Request = (u64, Mesh, Option<u8>);

/// The replacement for the draw keyed `key` whose own mesh is `orig`, and how it was made (for
/// the log). The pack's mesh when it holds the key; else a version of a pack surface smoothed
/// as the pack smoothed the surface, or the draw's own mesh when only `scatter.txt` lists its
/// surface. Then the copies around each plant when `scatter.txt` lists the surface, in the same
/// layout.
fn replacement(
    pack: &Pack,
    key: u64,
    orig: &Mesh,
) -> (Result<(Mesh, Option<Fade>), String>, &'static str) {
    let own = pack.contains(key);
    let sf = pack
        .surface_of(key)
        .unwrap_or_else(|| crate::subdiv::surface_key(orig));
    let r = if own {
        pack.load(key).and_then(|g| crate::encode::encode(&g, orig))
    } else {
        pack.unheld(orig)
    };
    // The density setting scales the listed copies (none: the surface isn't scattered).
    let scatter = pack.scatter_of(sf).and_then(|mut s| {
        if let Some(f) = FOLIAGE.get() {
            s.copies = crate::fade::copies(s.copies, f.density);
        }
        (s.copies > 0).then_some(s)
    });
    let only_scattered = !own && !pack.has_surface(sf);
    let r = r.and_then(|mut m| {
        let Some(s) = scatter else {
            // Smoothing makes ~4x the vertices a level in subdivision order: put them in
            // vertex cache and fetch order (scattered copies keep theirs).
            m.optimize_order();
            return Ok((m, None));
        };
        match crate::scatter::scatter_with(&m, &m.semantics(), s, sf) {
            Some((x, clumps)) => Ok((
                x,
                Some(Fade {
                    base: m.indices.len() as u32,
                    clumps,
                }),
            )),
            // The game's own mesh again: drawn as it is.
            None if only_scattered => Err("no plant in it to scatter".into()),
            None => Ok((m, None)),
        }
    });
    let smoothed = !own && !only_scattered;
    let how = match (smoothed, scatter.is_some()) {
        (false, false) => "",
        (false, true) => ", scattered",
        (true, false) => ", smoothed like its surface",
        (true, true) => ", smoothed like its surface and scattered",
    };
    (r, how)
}

fn start_loader(pack: Arc<Pack>, virt: bool) -> Option<Loader> {
    let (tx, rx) = std::sync::mpsc::channel::<Request>();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<Loaded>();
    std::thread::Builder::new()
        .name("mesh-load".into())
        .spawn(move || {
            for (key, orig, levels) in rx {
                if let Some(l) = levels {
                    let r = pack.derive_at(&orig, Some(u32::from(l)));
                    match &r {
                        Ok(m) => log(&format!(
                            "{}: {} triangles at {l} level(s), by distance",
                            key_name(key),
                            m.triangle_count()
                        )),
                        Err(e) => log(&format!("{}: no {l}-level version: {e}", key_name(key))),
                    }
                    let r = r.map(|m| {
                        let ic = m.indices.len() as u32;
                        (m, ic, None, None, None)
                    });
                    if done_tx.send((crate::skin_lod::key_at(key, l), r)).is_err() {
                        break;
                    }
                    LOADED.fetch_add(1, Ordering::Release);
                    continue;
                }
                if virt && pack.has_virtual(key) {
                    let r = pack.load_virtual(key).and_then(|c| {
                        if c.mesh.attrs != orig.attrs {
                            return Err("its layout isn't the draw's".into());
                        }
                        let mut proxy = crate::virt::Scratch::default();
                        for &i in &c.proxy {
                            let k = c
                                .clusters
                                .get(i as usize)
                                .ok_or("proxy index out of range")?;
                            proxy.ranges.extend([3 * k.first, 3 * k.count]);
                        }
                        log(&format!(
                            "{}: virtualized, {} clusters, {} vertices",
                            key_name(key),
                            c.clusters.len(),
                            c.mesh.vertex_count()
                        ));
                        Ok((
                            Mesh {
                                attrs: c.mesh.attrs,
                                verts: c.mesh.verts,
                                indices: c.indices,
                            },
                            Some(Virt {
                                clusters: c.clusters,
                                proxy: proxy.ranges,
                            }),
                        ))
                    });
                    if let Err(e) = &r {
                        log(&format!("{}: not drawn: {e}", key_name(key)));
                    }
                    let r = r.map(|(m, v)| {
                        let ic = m.indices.len() as u32;
                        (m, ic, None, v, None)
                    });
                    if done_tx.send((key, r)).is_err() {
                        break;
                    }
                    LOADED.fetch_add(1, Ordering::Release);
                    continue;
                }
                let (r, how) = replacement(&pack, key, &orig);
                // Shells over a furry surface's replacement, in the same layout.
                let r = r.map(|(m, fade)| {
                    let base_ic = m.indices.len() as u32;
                    let fur = FUR.load(Ordering::Relaxed).then(|| {
                        let sf = pack
                            .surface_of(key)
                            .unwrap_or_else(|| crate::subdiv::surface_key(&orig));
                        fur_of(&pack, sf).map(|f| (sf, f))
                    });
                    match fur.flatten() {
                        Some((sf, f)) => {
                            // Depth and shadow layouts have no texture coordinate: no shells.
                            let sem = m.semantics();
                            let mask = fur_coverage(sf).map_or_else(
                                || vec![1.0; m.vertex_count()],
                                |c| c.vertex_mask(&m, &sem),
                            );
                            let cell =
                                crate::fur::CELL_PER_LENGTH * crate::fur::length_for(&m, &sem, f);
                            crate::fur::shells(&m, &sem, f, &mask).map_or(
                                (m, base_ic, None, fade),
                                |s| {
                                    log(&format!("{}: fur, {} shells", key_name(key), f.shells));
                                    let n = u32::from(f.shells).min(crate::fur::STEPS);
                                    let ic = (s.indices.len() as u32 - base_ic) / n.max(1);
                                    let sh = Shells {
                                        count: f.shells,
                                        ic,
                                        cell,
                                    };
                                    // Shells after the copies: drawn whole, never thinned.
                                    (s, base_ic, Some(sh), None)
                                },
                            )
                        }
                        None => (m, base_ic, None, fade),
                    }
                });
                match &r {
                    Ok((m, ..)) => log(&format!(
                        "{}: {} vertices, {} triangles in place of {} and {}{how} (surface {})",
                        key_name(key),
                        m.vertex_count(),
                        m.triangle_count(),
                        orig.vertex_count(),
                        orig.triangle_count(),
                        // Its surface, for exclude.txt (`Pack` docs).
                        key_name(
                            pack.surface_of(key)
                                .unwrap_or_else(|| crate::subdiv::surface_key(&orig))
                        )
                    )),
                    Err(e) => log(&format!("{}: not drawn: {e}", key_name(key))),
                }
                if done_tx
                    .send((key, r.map(|(m, ic, sh, f)| (m, ic, sh, None, f))))
                    .is_err()
                {
                    break;
                }
                LOADED.fetch_add(1, Ordering::Release);
            }
        })
        .ok()?;
    Some((tx, done_rx))
}

/// Uploads what the loader finished (on the drawing thread, which owns the backend) and
/// notes the keys in `ready`.
fn install(s: &mut State) {
    refur(s);
    let Some(rx) = &s.loaded else { return };
    while let Ok((key, r)) = rx.try_recv() {
        s.pending.remove(&key);
        if s.shut {
            continue;
        }
        // A version that couldn't be smoothed like the rest of its surface: the whole surface
        // is drawn as it is, so its passes still meet.
        if r.is_err()
            && let Some(sf) = s.derived.get(&key).copied()
            && s.banned.insert(sf)
        {
            log(&format!("surface {}: drawn as it is", key_name(sf)));
            EPOCH.fetch_add(1, Ordering::Relaxed);
        }
        let r = r.ok().and_then(|(m, base_ic, shells, virt, fade)| {
            let geom = if s.real.0[GEOM_UPLOAD] != 0 && s.real.0[DRAW_CACHED] != 0 {
                // SAFETY: the backend's own upload, with this mesh's bytes for the call.
                unsafe {
                    real::<GeomUpload>(GEOM_UPLOAD)(
                        user(),
                        m.vertex_bytes().as_ptr().cast(),
                        m.vertex_bytes().len() as u32,
                        m.indices.as_ptr(),
                        (m.indices.len() * 4) as u32,
                    )
                }
            } else {
                0
            };
            // A virtualized mesh is drawn from its resident block or not at all (its
            // indices hold every level at once), so the original shows instead.
            if virt.is_some() && geom == 0 {
                return None;
            }
            Some(Arc::new(Repl {
                geom: AtomicU32::new(geom),
                mesh: m,
                base_ic,
                shells,
                virt,
                fade,
            }))
        });
        s.repl.insert(key, r);
        s.ready.push(key);
    }
}

fn real<T: Copy>(slot: usize) -> T {
    let t = REAL.get().expect("wrapped");
    // SAFETY: `T` is the slot's function-pointer type and the slot is non-null (only
    // non-null slots are wrapped).
    unsafe { std::mem::transmute_copy::<usize, T>(&t.0[slot]) }
}

fn user() -> *mut c_void {
    REAL.get()
        .map_or(std::ptr::null_mut(), |t| t.0[0] as *mut c_void)
}

/// The backend table to use instead of `be` (an `rsx_draw_backend*`): `be` itself when
/// nothing is configured or it is already wrapped.
///
/// # Safety
/// `be` is null or a backend table that lives for the process.
pub unsafe extern "C" fn wrap(be: *const c_void) -> *const c_void {
    if be.is_null() || REAL.get().is_some() {
        return be;
    }
    let Some(cfg) = CONFIG.lock().ok().and_then(|mut c| c.take()) else {
        return be;
    };
    if cfg.dump_dir.is_none() && cfg.pack.is_none() {
        return be;
    }
    // SAFETY: the caller's contract.
    let realt: &'static Table = unsafe { &*be.cast::<Table>() };
    let _ = REAL.set(realt);
    let mut t = Box::new(Table(realt.0));
    let virt_ok = cfg.virt.is_some()
        && realt.0[DRAW_CACHED_RANGES] != 0
        && realt.0[GEOM_UPLOAD] != 0
        && realt.0[DRAW_CACHED] != 0;
    if cfg.virt.is_some() && !virt_ok {
        log("virtualized geometry: this backend has no draw_cached_ranges, off");
    }
    if virt_ok && let Some(v) = cfg.virt {
        let _ = VIRT.set(v);
        TAU.store(v.tau.to_bits(), Ordering::Relaxed);
    }
    // Scattered copies thin with distance where the backend draws index ranges.
    let fade_ok =
        realt.0[DRAW_CACHED_RANGES] != 0 && realt.0[GEOM_UPLOAD] != 0 && realt.0[DRAW_CACHED] != 0;
    if let Some(&f) = FOLIAGE.get() {
        if fade_ok {
            let _ = FADE.set(f);
        } else {
            log("foliage: this backend has no draw_cached_ranges, copies don't thin with distance");
        }
    }
    // Distance levels read the vertex constants and count frames.
    // Swaying surfaces rebind the vertex constants around their draws.
    let wind = WIND_MARK.get().is_some() && cfg.pack.as_ref().is_some_and(Pack::has_wind);
    let consts = virt_ok
        || SKIN_LOD.get().is_some()
        || FADE.get().is_some()
        || FUR_LOD.get().is_some()
        || wind;
    let wraps: [(usize, usize); 14] = [
        (SHUTDOWN, shutdown as *const () as usize),
        (PIPELINE_CREATE, pipeline_create as *const () as usize),
        (BIND_PIPELINE, bind_pipeline as *const () as usize),
        (DRAW, draw as *const () as usize),
        (GEOM_UPLOAD, geom_upload as *const () as usize),
        (GEOM_RELEASE, geom_release as *const () as usize),
        (DRAW_CACHED, draw_cached as *const () as usize),
        (DRAW_CACHED_VI, draw_cached_vi as *const () as usize),
        (DRAW_CACHED_VI16, draw_cached_vi16 as *const () as usize),
        (
            BIND_VS_CONSTANTS,
            if consts {
                bind_vs_constants as *const () as usize
            } else {
                0
            },
        ),
        (
            BIND_VS_CONSTANTS_DELTA,
            if consts {
                bind_vs_constants_delta as *const () as usize
            } else {
                0
            },
        ),
        (
            SET_VIEWPORT,
            if virt_ok {
                set_viewport as *const () as usize
            } else {
                0
            },
        ),
        (
            PRESENT,
            if consts {
                present as *const () as usize
            } else {
                0
            },
        ),
        (GEOM_RESET, geom_reset as *const () as usize),
    ];
    for (slot, f) in wraps {
        if realt.0[slot] != 0 && f != 0 {
            t.0[slot] = f;
        }
    }
    let dump = cfg.dump_dir.and_then(start_dump);
    let _ = SWITCH.set((cfg.replace_on, dump.is_some()));
    if let Some(p) = &cfg.pack {
        log(&format!(
            "{} replacements in the pack, {} scattered and {} swaying surfaces",
            p.len(),
            p.scatter_len(),
            p.wind_len()
        ));
    }
    // A pack of lists alone (scatter.txt, wind.txt, no models) is still used.
    let pack = cfg.pack.filter(Pack::in_use).map(Arc::new);
    let (load, loaded) = pack.clone().and_then(|p| start_loader(p, virt_ok)).unzip();
    if let Ok(mut s) = STATE.lock() {
        *s = Some(State {
            real: realt,
            pack,
            load,
            loaded,
            pending: FastSet::default(),
            ready: Vec::new(),
            shut: false,
            dump,
            pipes: FastMap::default(),
            blocks: FastMap::default(),
            memo: FastMap::default(),
            dumped: FastSet::default(),
            alpha_seen: FastSet::default(),
            repl: FastMap::default(),
            sites: FastMap::default(),
            handles: FastSet::default(),
            banned: FastSet::default(),
            derived: FastMap::default(),
            versions: FastMap::default(),
            dumped_versions: FastMap::default(),
            retired: Vec::new(),
            sways: FastMap::default(),
            last_wind: None,
            last_lod: None,
            last_fur: None,
            contents: FastMap::default(),
        });
    }
    std::ptr::from_ref::<Table>(Box::leak(t)).cast::<c_void>()
}

fn with<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
    STATE.lock().ok().and_then(|mut g| g.as_mut().map(f))
}

type Shutdown = unsafe extern "C" fn(*mut c_void);
unsafe extern "C" fn shutdown(u: *mut c_void) {
    with(|s| {
        s.blocks.clear();
        s.contents.clear();
        s.repl.clear();
        s.banned.clear();
        s.derived.clear();
        s.versions.clear();
        s.dumped_versions.clear();
        s.memo.clear();
        s.sites.clear();
        s.shut = true;
    });
    EPOCH.fetch_add(1, Ordering::Relaxed);
    // SAFETY: forwarding.
    unsafe { real::<Shutdown>(SHUTDOWN)(u) };
}

type PipelineCreate = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    *const c_char,
    *const u32,
    *const u32,
    u32,
    u32,
    u32,
) -> u32;
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn pipeline_create(
    u: *mut c_void,
    vs: *const c_char,
    ps: *const c_char,
    rs: *const u32,
    layout: *const u32,
    stride: u32,
    fmt: u32,
    rt_count: u32,
) -> u32 {
    // SAFETY: forwarding the engine's own arguments.
    let h = unsafe {
        real::<PipelineCreate>(PIPELINE_CREATE)(u, vs, ps, rs, layout, stride, fmt, rt_count)
    };
    if h != 0 && !vs.is_null() && !rs.is_null() && !layout.is_null() {
        // SAFETY: the engine's NUL-terminated vertex shader text, render state words and
        // layout plan (whose first word is the attribute mask), valid for the call.
        let (text, depth, mask) = unsafe {
            (
                CStr::from_ptr(vs).to_string_lossy(),
                *rs.add(RS_DEPTH_TEST) != 0 || *rs.add(RS_DEPTH_WRITE) != 0,
                *layout & 0xFFFF,
            )
        };
        let attrs: Vec<u8> = (0..16u8).filter(|a| mask >> a & 1 != 0).collect();
        let class = classify(&text);
        let pipe = Arc::new(Pipe {
            class,
            depth,
            attrs,
            mask: mask as u16,
            vs_hash: xxh3_64(text.as_bytes()),
            bone: (class == Class::Skinned)
                .then(|| bone_index_input(&text))
                .flatten(),
            bone_base: (class == Class::Skinned)
                .then(|| bone_base(&text))
                .flatten(),
            fur: text.contains("ph_fur_k"),
            // SAFETY: the engine's NUL-terminated pixel shader text, valid for the call.
            alpha: !ps.is_null()
                && crate::wind::alpha_tested(&unsafe { CStr::from_ptr(ps) }.to_string_lossy()),
        });
        // A reused handle: what was keyed under its old program goes.
        if with(|s| s.pipes.insert(h, pipe).is_some()) == Some(true) {
            EPOCH.fetch_add(1, Ordering::Relaxed);
        }
    }
    h
}

type BindPipeline = unsafe extern "C" fn(*mut c_void, u32);
unsafe extern "C" fn bind_pipeline(u: *mut c_void, h: u32) {
    hot(|t| {
        t.cur = h;
        t.cur_ok = if let Some(&ok) = t.pipe_ok.get(&h) {
            ok
        } else {
            let ok = with(|s| eligible(s, h)).unwrap_or(false);
            t.pipe_ok.insert(h, ok);
            ok
        };
    });
    // SAFETY: forwarding.
    unsafe { real::<BindPipeline>(BIND_PIPELINE)(u, h) };
}

type GeomUpload = unsafe extern "C" fn(*mut c_void, *const c_void, u32, *const u32, u32) -> u32;
unsafe extern "C" fn geom_upload(
    u: *mut c_void,
    v: *const c_void,
    vbytes: u32,
    idx: *const u32,
    ibytes: u32,
) -> u32 {
    // SAFETY: forwarding.
    let h = unsafe { real::<GeomUpload>(GEOM_UPLOAD)(u, v, vbytes, idx, ibytes) };
    if h != 0 && !v.is_null() {
        // SAFETY: `vbytes` bytes at `v` and `ibytes` at `idx`, valid for the call.
        let raw = unsafe { std::slice::from_raw_parts(v.cast::<u8>(), vbytes as usize) };
        let raw_idx = (!idx.is_null() && ibytes >= 4)
            // SAFETY: as above.
            .then(|| unsafe { std::slice::from_raw_parts(idx, ibytes as usize / 4) });
        let mut hs = Xxh3::new();
        hs.update(raw);
        if let Some(i) = raw_idx {
            hs.update(bytemuck::cast_slice(i));
        }
        let hash = hs.digest();
        let reused = with(|s| {
            // The same contents again (a block the engine uploads every frame): shared, not
            // copied.
            let (bytes, indices) = s
                .contents
                .entry(hash)
                .or_insert_with(|| (raw.into(), raw_idx.map(Into::into)))
                .clone();
            s.blocks.insert(
                h,
                Block {
                    bytes,
                    indices,
                    hash,
                },
            );
            !s.handles.insert(h)
        });
        // A handle used before, uploaded where other drawing threads can't see it: they
        // start over rather than name the old content.
        if (!note_geom(h, Some(hash)) || HOTS.load(Ordering::Relaxed) > 1) && reused == Some(true) {
            EPOCH.fetch_add(1, Ordering::Relaxed);
        }
    }
    h
}

type GeomRelease = unsafe extern "C" fn(*mut c_void, u32);
unsafe extern "C" fn geom_release(u: *mut c_void, h: u32) {
    with(|s| {
        if let Some(b) = s.blocks.remove(&h)
            && s.contents
                .get(&b.hash)
                .is_some_and(|(c, _)| Arc::strong_count(c) <= 2)
        {
            s.contents.remove(&b.hash);
        }
    });
    note_geom(h, None);
    // SAFETY: forwarding.
    unsafe { real::<GeomRelease>(GEOM_RELEASE)(u, h) };
}

type GeomFailed = unsafe extern "C" fn(*mut c_void, u32) -> i32;
type GeomReset = unsafe extern "C" fn(*mut c_void);
unsafe extern "C" fn geom_reset(u: *mut c_void) {
    with(|s| {
        s.blocks.clear();
        s.contents.clear();
        // The backend freed every block, and it will hand the same handle ids to new uploads:
        // mark ours for re-upload, so the next draw uploads instead of drawing another mesh's
        // block. Meshes the heap refused at load stay on their CPU arrays.
        for r in s.repl.values().flatten() {
            if r.geom.load(Ordering::Acquire) != 0 {
                r.geom.store(NEEDS_UPLOAD, Ordering::Release);
            }
        }
    });
    EPOCH.fetch_add(1, Ordering::Relaxed);
    // SAFETY: forwarding.
    unsafe { real::<GeomReset>(GEOM_RESET)(u) };
}

/// A block's vertices and its own indices, as kept.
type Contents = (Arc<[u8]>, Option<Arc<[u32]>>);

/// A block's vertices and its own indices.
type Shared = (Option<Arc<[u8]>>, Option<Arc<[u32]>>);

/// What a draw names.
enum Source<'a> {
    Upload(&'a [u8]),
    Block(u32),
}

/// `n`, the first and last four of `n` values and eight spread between: what tells apart
/// draws that share everything else (an index array rewritten in place), from data the
/// backend reads next anyway.
fn ends(n: usize, at: impl Fn(usize) -> u64) -> [u64; SAMPLE] {
    let mut o = [0u64; SAMPLE];
    o[0] = n as u64;
    if n == 0 {
        return o;
    }
    for k in 0..4.min(n) {
        o[1 + k] = at(k);
        o[5 + k] = at(n - 1 - k);
    }
    for k in 0..8 {
        o[9 + k] = at((2 * k + 1) * (n - 1) / 16);
    }
    o
}

const SAMPLE: usize = 17;

/// The cheap part of a draw's identity: everything it names but the data's contents.
#[derive(Clone, Copy)]
struct Head {
    path: u64,
    pipe: u32,
    topology: u32,
    stride: u32,
    vc: u32,
    vofs: i32,
    /// The block's content hash (0: an upload).
    block: u64,
    /// The guest address of 16-bit indices (stable across frames; 0 for scratch arrays).
    addr: usize,
}

impl Head {
    /// Where the draw comes from, not what it holds (no block contents): a site streaming
    /// new geometry every frame keeps it, while static meshes drawn from one buffer at
    /// other counts or base vertices are sites of their own.
    fn site(self) -> u64 {
        hash_words(&[
            self.path,
            u64::from(self.pipe),
            u64::from(self.topology) | u64::from(self.stride) << 32,
            u64::from(self.vc) | u64::from(self.vofs as u32) << 32,
            self.addr as u64,
        ])
    }

    fn words(self) -> [u64; 7] {
        [
            self.path,
            u64::from(self.pipe),
            u64::from(self.topology) | u64::from(self.stride) << 32,
            u64::from(self.vc),
            u64::from(self.vofs as u32),
            self.block,
            self.addr as u64,
        ]
    }
}

fn hash_words(w: &[u64]) -> u64 {
    xxh3_64(bytemuck::cast_slice(w))
}

/// What a draw names, besides its pipeline.
struct Draw1<'a> {
    src: Source<'a>,
    topology: u32,
    stride: u32,
    idx: Indices<'a>,
    block_idx: bool,
    vofs: i32,
    vc: u32,
    addr: usize,
}

/// The per-draw state, owned by the thread that draws (the engine's): the bound pipeline and
/// every draw seen, so a known draw takes no lock and touches no shared table.
#[derive(Default)]
struct Hot {
    /// The bound pipeline's handle.
    cur: u32,
    /// Whether draws with the bound pipeline can be dumped or replaced at all.
    cur_ok: bool,
    pipe_ok: FastMap<u32, bool>,
    seen: FastMap<u64, Seen>,
    /// Draws in the order they came, and where this frame has got to in it.
    seq: Vec<(u64, Hit, Option<Sway>)>,
    cursor: usize,
    /// Each block's content hash by handle (a draw's identity names the content, so a block
    /// the engine uploads again every frame under a new handle is still a known draw).
    /// Indexed by handle (the backends hand out small recycled ones); 0: not known here.
    geoms: Vec<u64>,
    on: bool,
    tick: u32,
    epoch: u32,
    replaced: u64,
    /// [`LOADED`] when this thread last took what the loader finished.
    loaded: u32,
    /// The identities waiting on each key's replacement.
    waiting: FastMap<u64, Vec<u64>>,
    /// The identity of the draw [`route`] last looked at.
    last_id: u64,
    /// Draws that take distance levels, by identity.
    lod_site: FastMap<u64, LodSite>,
    /// Furry draws whose shells thin with distance, by identity.
    fur_site: FastMap<u64, FurSite>,
    /// Each distance level's replacement by its key ([`crate::skin_lod::key_at`]) and
    /// pipeline: `Pass` when it has none (the pack's own is drawn), `Pending` while it loads.
    alt: FastMap<(u64, u32), Hit>,
    /// [`LOADED`] when `alt`'s pending entries were last dropped.
    alt_loaded: u32,
    track: Track,
}

impl Hot {
    fn set_geom(&mut self, geom: u32, hash: u64) {
        let i = geom as usize;
        if i >= GEOM_HANDLES {
            return;
        }
        if i >= self.geoms.len() {
            if hash == 0 {
                return;
            }
            self.geoms.resize(i + 1, 0);
        }
        self.geoms[i] = hash;
    }

    /// Forgets the draws whose replacements are ready, so they are looked up again.
    fn take_ready(&mut self, keys: Vec<u64>) {
        for k in keys {
            for id in self.waiting.remove(&k).unwrap_or_default() {
                self.seen.remove(&id);
                self.seq.clear();
            }
        }
    }

    /// A known draw: marks its arrays as foliage when its surface sways (and replacements
    /// are on: the Remastered look), then [`Hot::count`].
    fn take(&mut self, hit: Hit, wind: Option<Sway>) -> Option<Hit> {
        if let Some(w) = wind
            && self.on
            && let Some(&f) = WIND_MARK.get()
        {
            // SAFETY: the engine's `rsx_draw_engine_wind_word`, a pure lookup.
            let word = unsafe { f(w.height, w.anchor, i32::from(w.hanging)) };
            WORD.set(word);
        }
        self.count(hit)
    }

    fn count(&mut self, hit: Hit) -> Option<Hit> {
        if matches!(hit, Hit::Pass | Hit::Pending { .. }) || !self.on {
            return None;
        }
        self.replaced += 1;
        if self.replaced.is_power_of_two() && self.replaced >= 1024 {
            log(&format!("{} replaced draws so far", self.replaced));
        }
        Some(hit)
    }
}

thread_local! {
    static HOT: RefCell<Option<Hot>> = const { RefCell::new(None) };
}

/// Bumped when every thread's [`Hot`] has to start over: a block released or a pipeline
/// handle reused where the drawing thread can't forget just those, and shutdown.
/// `Repl::geom` after a heap reset: the block is gone and the next draw re-uploads.
const NEEDS_UPLOAD: u32 = u32::MAX;

static EPOCH: AtomicU32 = AtomicU32::new(0);

/// The most versions of one surface smoothed on the loader before it is drawn as it is.
const MAX_DERIVED: u32 = 32;
/// Handles past this are looked up under the lock every time.
const GEOM_HANDLES: usize = 1 << 20;
/// How many threads have drawn.
static HOTS: AtomicU32 = AtomicU32::new(0);
/// `Config::replace_on`, and whether meshes are dumped.
static SWITCH: OnceLock<(fn() -> bool, bool)> = OnceLock::new();

/// Runs `f` on this thread's [`Hot`] (made on first use).
fn hot<R>(f: impl FnOnce(&mut Hot) -> R) -> Option<R> {
    let &(replace_on, _) = SWITCH.get()?;
    HOT.try_with(|c| {
        let mut b = c.try_borrow_mut().ok()?;
        let h = b.get_or_insert_with(|| {
            HOTS.fetch_add(1, Ordering::Relaxed);
            Hot {
                on: replace_on(),
                epoch: EPOCH.load(Ordering::Relaxed),
                ..Hot::default()
            }
        });
        Some(f(h))
    })
    .ok()
    .flatten()
}

/// Notes block `geom`'s content hash (`None`: released) in this thread's [`Hot`]; true when
/// this thread draws.
fn note_geom(geom: u32, hash: Option<u64>) -> bool {
    HOT.try_with(|c| {
        c.try_borrow_mut()
            .ok()
            .and_then(|mut b| {
                b.as_mut().map(|h| match hash {
                    Some(x) => {
                        h.set_geom(geom, x);
                    }
                    None => {
                        h.set_geom(geom, 0);
                    }
                })
            })
            .is_some()
    })
    .unwrap_or(false)
}

/// Whether pipeline `h`'s draws can be dumped (3D: it tests or writes depth), replaced (also
/// rigid, in a layout the pack has) or sway (not per-draw index, when the pack has `wind.txt`).
fn eligible(s: &State, h: u32) -> bool {
    s.pipes.get(&h).is_some_and(|p| {
        p.depth
            && (s.dump.is_some()
                || s.pack.as_ref().is_some_and(|k| {
                    (p.class == Class::Rigid || p.class == Class::Skinned && k.skinned())
                        && k.accepts(p.mask)
                        || p.class != Class::PerDraw && k.has_wind()
                }))
    })
}

/// How `key`'s surface sways (the pack's `wind.txt`), found once per key: `built` is the
/// draw's mesh when already built, `build` builds it (the sway is measured on it).
fn sways(
    s: &mut State,
    pack: &Pack,
    key: u64,
    built: &mut Option<Mesh>,
    build: impl FnOnce() -> Option<Mesh>,
) -> Option<Sway> {
    if !pack.has_wind() {
        return None;
    }
    if let Some(&w) = s.sways.get(&key) {
        return w;
    }
    let mut build = Some(build);
    let mut mesh = |b: &mut Option<Mesh>| {
        if b.is_none() {
            *b = build.take().and_then(|f| f());
        }
    };
    let sf = pack.surface_of(key).or_else(|| {
        mesh(built);
        built.as_ref().map(crate::subdiv::surface_key)
    });
    let w = sf
        .and_then(|sf| pack.sways(sf).map(|hang| (sf, hang)))
        .and_then(|(sf, hang)| {
            mesh(built);
            let w = built.as_ref().and_then(|m| sway_of(m, hang));
            log(&format!(
                "{}: sways (wind.txt surface {}{})",
                key_name(key),
                key_name(sf),
                w.map_or_else(
                    || ", no triangles".into(),
                    |w| format!(
                        ", {} {:.6} from {:.6}",
                        if hang { "hanging" } else { "height" },
                        w.height,
                        w.anchor
                    )
                )
            ));
            w
        });
    if s.sways.len() > 1 << 20 {
        s.sways.clear();
    }
    s.sways.insert(key, w);
    w
}

/// The replacement to draw instead, if any; dumps the mesh on the way.
#[allow(clippy::significant_drop_tightening)]
fn route(d: &Draw1<'_>) -> Option<Hit> {
    let hit = route_known(d)?;
    let hit = match SKIN_LOD.get() {
        Some(c) if matches!(hit, Hit::Cached { .. } | Hit::Mesh(..)) => {
            hot(|h| lod(h, d, hit.clone(), c)).unwrap_or(Some(hit))
        }
        _ => Some(hit),
    }?;
    match FUR_LOD.get() {
        Some(c) if matches!(hit, Hit::Cached { .. } | Hit::Mesh(..)) => {
            Some(hot(|h| thin(h, hit.clone(), c)).unwrap_or(hit))
        }
        _ => Some(hit),
    }
}

/// Furry draw `hit` with only the shells its distance keeps ([`crate::fur::draw_share`]).
fn thin(h: &Hot, hit: Hit, c: &crate::fur::FurLod) -> Hit {
    let Some(site) = h.fur_site.get(&h.last_id) else {
        return hit;
    };
    let st = crate::fur::Strands::default();
    let Some(share) = CONSTS
        .with_borrow(|regs| crate::fur::draw_share(regs, site.base, site.shells.cell, &st, c))
    else {
        return hit;
    };
    let ic = site.base_ic + crate::fur::kept(site.shells.count, share) * site.shells.ic;
    match hit {
        Hit::Cached { r, ic: all } => Hit::Cached { r, ic: ic.min(all) },
        Hit::Mesh(r, all) => Hit::Mesh(r, ic.min(all)),
        other => other,
    }
}

/// [`route`] before distance levels: the draw's replacement as the pack makes it.
fn route_known(d: &Draw1<'_>) -> Option<Hit> {
    if d.topology != TOPO_TRIANGLES && d.topology != TOPO_TRIANGLE_STRIP {
        return None;
    }
    let &(replace_on, dumping) = SWITCH.get()?;
    hot(|h| {
        let epoch = EPOCH.load(Ordering::Relaxed);
        if epoch != h.epoch {
            h.seen.clear();
            h.seq.clear();
            h.geoms.clear();
            h.pipe_ok.clear();
            h.lod_site.clear();
            h.fur_site.clear();
            h.alt.clear();
            h.cur_ok = true;
            h.epoch = epoch;
        }
        h.tick = h.tick.wrapping_add(1);
        if h.tick.trailing_zeros() >= 8 {
            h.on = replace_on();
        }
        if !h.cur_ok || !h.on && !dumping {
            return None;
        }
        let (path, block) = match d.src {
            Source::Upload(_) => (1, 0),
            Source::Block(g) => {
                let x = if let Some(&x) = h.geoms.get(g as usize)
                    && x != 0
                {
                    x
                } else {
                    // Uploaded on another thread, or before the hook: the handle itself
                    // when the hook never saw it.
                    let x = with(|s| s.blocks.get(&g).map(|b| b.hash))
                        .flatten()
                        .unwrap_or_else(|| u64::from(g) | 1 << 63);
                    h.set_geom(g, x);
                    x
                };
                (2 + u64::from(d.block_idx), x)
            }
        };
        let head = Head {
            path,
            pipe: h.cur,
            topology: d.topology,
            stride: d.stride,
            vc: d.vc,
            vofs: d.vofs,
            block,
            addr: d.addr,
        };
        let sample = match (&d.src, d.idx) {
            (_, Indices::U32(i)) if !i.is_empty() => ends(i.len(), |k| u64::from(i[k])),
            (_, Indices::Be16(b)) => ends(b.len() / 2, |k| {
                u64::from(u16::from_be_bytes([b[2 * k], b[2 * k + 1]]))
            }),
            (Source::Upload(v), _) => ends(v.len() / 8, |k| {
                u64::from_le_bytes(v[8 * k..8 * k + 8].try_into().unwrap_or_default())
            }),
            _ => [0; SAMPLE],
        };
        let mut words = [0u64; 7 + SAMPLE];
        words[..7].copy_from_slice(&head.words());
        words[7..].copy_from_slice(&sample);
        let id = hash_words(&words);
        h.last_id = id;
        let loaded = LOADED.load(Ordering::Acquire);
        if loaded != h.loaded && !h.waiting.is_empty() {
            h.loaded = loaded;
            let keys = with(|s| {
                install(s);
                std::mem::take(&mut s.ready)
            })
            .unwrap_or_default();
            h.take_ready(keys);
        }
        let recheck = h.tick.wrapping_mul(0x9e37_79b9) >> 24 == 0;
        if let Some((sid, hit, wind)) = h.seq.get(h.cursor)
            && *sid == id
            && !recheck
        {
            let (hit, wind) = (hit.clone(), *wind);
            h.cursor += 1;
            return h.take(hit, wind);
        }
        let known = if let Some(e) = h.seen.get(&id) {
            let pos = e.pos as usize;
            let valid = h.seq.get(pos).is_some_and(|(sid, ..)| *sid == id);
            // At the end of the sequence (its first frame) a known draw again is a repeat
            // within the frame, kept in order; the sequence's first draw starts a new frame.
            let repeat = h.cursor >= h.seq.len() && pos != 0 && h.seq.len() < 4 * h.seen.len() + 64;
            if valid && !repeat {
                h.cursor = pos + 1;
            } else if valid {
                let entry = (id, e.hit.clone(), e.wind);
                h.seq.push(entry);
                h.cursor = h.seq.len();
            } else {
                h.cursor = h.seq.len() + 1;
                let entry = (id, e.hit.clone(), e.wind);
                h.seq.push(entry);
                if let Some(e) = h.seen.get_mut(&id) {
                    e.pos = (h.cursor - 1) as u32;
                }
            }
            if !recheck {
                let (_, hit, wind) = h.seq[h.cursor - 1].clone();
                return h.take(hit, wind);
            }
            true
        } else {
            false
        };
        let (hit, wind) = {
            let mut g = STATE.lock().ok()?;
            let s = g.as_mut()?;
            if !known {
                // A site whose contents change all the time is keyed (and dumped) only now
                // and then.
                let n = s.sites.entry(head.site()).or_insert(0);
                *n = n.saturating_add(1);
                if *n > 64 && *n % 16 != 0 {
                    return None;
                }
            }
            s.last_wind = None;
            s.last_lod = None;
            s.last_fur = None;
            let hit = slow(s, d, h.cur);
            let wind = s.last_wind;
            match s.last_lod.take() {
                Some(site) => h.lod_site.insert(id, site),
                None => h.lod_site.remove(&id),
            };
            match s.last_fur.take() {
                Some(site) => h.fur_site.insert(id, site),
                None => h.fur_site.remove(&id),
            };
            let keys = std::mem::take(&mut s.ready);
            drop(g);
            h.take_ready(keys);
            (hit, wind)
        };
        if h.seen.len() > 1 << 18 {
            h.seen.clear();
            h.seq.clear();
        }
        // New draws every frame (streamed geometry) lengthen the sequence: start it over.
        if h.seq.len() > 4 * h.seen.len() + 64 {
            h.seq.clear();
        }
        let pos = match h.seen.get(&id).map(|e| e.pos as usize) {
            Some(pos) if h.seq.get(pos).is_some_and(|(sid, ..)| *sid == id) => {
                h.seq[pos].1 = hit.clone();
                h.seq[pos].2 = wind;
                pos
            }
            _ => {
                h.seq.push((id, hit.clone(), wind));
                h.seq.len() - 1
            }
        };
        h.cursor = pos + 1;
        h.seen.insert(
            id,
            Seen {
                hit: hit.clone(),
                pos: pos as u32,
                wind,
            },
        );
        if let Hit::Pending { key } = hit {
            h.waiting.entry(key).or_default().push(id);
        }
        h.take(hit, wind)
    })
    .flatten()
}

/// Keys a draw from its data (memoised by its full fingerprint), dumps it, and finds its
/// replacement.
#[allow(clippy::significant_drop_tightening)]
fn slow(s: &mut State, d: &Draw1<'_>, cur: u32) -> Hit {
    let Some(pipe) = s.pipes.get(&cur).cloned() else {
        return Hit::Pass;
    };
    if !pipe.depth || pipe.attrs.len() * 16 != d.stride as usize {
        return Hit::Pass;
    }
    let replace = s.pack.as_ref().is_some_and(|p| {
        p.replaces_any()
            && (pipe.class == Class::Rigid || pipe.class == Class::Skinned && p.skinned())
    });
    // The vertices: the draw's own (borrowed for the call) or the block's copy.
    let (block, own_idx): Shared = match d.src {
        Source::Upload(_) => (None, None),
        Source::Block(h) => {
            // A block uploaded before the hook went in can't be keyed: drawn as it is.
            let Some(b) = s.blocks.get(&h) else {
                return Hit::Pass;
            };
            (
                Some(b.bytes.clone()),
                if d.block_idx { b.indices.clone() } else { None },
            )
        }
    };
    let data: &[u8] = match (&d.src, &block) {
        (Source::Upload(b), _) => b,
        (_, Some(b)) => b,
        _ => return Hit::Pass,
    };
    let idx = match (&own_idx, d.idx) {
        (Some(i), _) => Indices::U32(i),
        (None, i) => i,
    };
    let mut fp = Xxh3::new();
    match d.src {
        Source::Upload(b) => fp.update(b),
        Source::Block(h) => fp.update(&s.blocks[&h].hash.to_le_bytes()),
    }
    fp.update(&[d.topology as u8, d.block_idx.into()]);
    fp.update(&pipe.attrs);
    fp.update(&d.vofs.to_le_bytes());
    match idx {
        Indices::None(n) => fp.update(&n.to_le_bytes()),
        Indices::U32(i) => {
            if own_idx.is_none() {
                fp.update(bytemuck::cast_slice(i));
            }
        }
        Indices::Be16(b) => fp.update(b),
    }
    let fp = fp.digest();
    let (topology, stride, vofs) = (d.topology, d.stride, d.vofs);
    let build = || Mesh::from_draw(&pipe.attrs, topology, data, stride, idx, vofs);
    let mut built: Option<Mesh> = None;
    let key = if let Some(&k) = s.memo.get(&fp) {
        k
    } else {
        built = build();
        let k = built.as_ref().map(Mesh::key);
        if s.memo.len() > 1 << 20 {
            s.memo.clear();
        }
        s.memo.insert(fp, k);
        k
    };
    let Some(key) = key else {
        return Hit::Pass;
    };
    // Plants are drawn alpha-tested: the dump notes which keys were, for a level's lists.
    if s.dump.is_some() && pipe.alpha && s.alpha_seen.insert(key) {
        log(&format!("{}: drawn alpha-tested", key_name(key)));
    }
    if let Some(tx) = &s.dump
        && s.dumped.insert(key)
    {
        if built.is_none() {
            built = build();
        }
        // Streamed contents (a surface drawn in ever new versions) are dumped a few times,
        // not once per frame: past MAX_DERIVED versions of a surface, no more.
        let streamed = built.as_ref().is_some_and(|m| {
            let n = s
                .dumped_versions
                .entry(crate::subdiv::surface_key(m))
                .or_default();
            *n += 1;
            *n > MAX_DERIVED
        });
        if let Some(m) = built.clone().filter(|_| !streamed) {
            let _ = tx.send(Job {
                key,
                mesh: m,
                class: pipe.class,
                vs_hash: pipe.vs_hash,
                bone: pipe.bone,
            });
        }
    }
    let Some(pack) = s.pack.clone() else {
        return Hit::Pass;
    };
    s.last_wind = sways(s, &pack, key, &mut built, build);
    if !replace {
        return Hit::Pass;
    }
    // One surface, several draws (a depth or normal pass, the material pass, an instance's own
    // data): every version has to get the same points or the passes no longer meet. A version
    // the pack doesn't hold is smoothed on the loader like the rest of its surface, or only
    // scattered when `scatter.txt` lists a surface the pack doesn't have (its surface found
    // once per new contents); one that can't be bans the surface.
    let surface = if pack.contains(key) || (VIRT.get().is_some() && pack.has_virtual(key)) {
        pack.surface_of(key)
    } else if let Some(&sf) = s.derived.get(&key) {
        Some(sf)
    } else if let Some(sf) = built.as_ref().map(crate::subdiv::surface_key)
        && pack.wants(sf)
    {
        if s.banned.contains(&sf) {
            return Hit::Pass;
        }
        // Contents that change every frame (streamed grass, debris) would be smoothed and
        // uploaded again each frame and kept for good: past a few versions the surface is
        // drawn as it is.
        let n = s.versions.entry(sf).or_default();
        *n += 1;
        if *n > MAX_DERIVED {
            s.banned.insert(sf);
            log(&format!(
                "surface {}: drawn as it is (more than {MAX_DERIVED} versions)",
                key_name(sf)
            ));
            EPOCH.fetch_add(1, Ordering::Relaxed);
            return Hit::Pass;
        }
        s.derived.insert(key, sf);
        Some(sf)
    } else {
        return Hit::Pass;
    };
    if surface.is_some_and(|sf| s.banned.contains(&sf)) {
        return Hit::Pass;
    }
    if SKIN_LOD.get().is_some() && pipe.class == Class::Skinned {
        if built.is_none() {
            built = build();
        }
        let tris = built.as_ref().map_or(0, |m| m.triangle_count() as u64);
        s.last_lod = lod_site(&pipe, &pack, key, surface, tris);
    }
    install(s);
    if !s.repl.contains_key(&key) {
        if s.pending.insert(key) {
            let (Some(tx), Some(orig)) = (&s.load, built.or_else(build)) else {
                s.pending.remove(&key);
                return Hit::Pass;
            };
            if tx.send((key, orig, None)).is_err() {
                s.pending.remove(&key);
                return Hit::Pass;
            }
        }
        return Hit::Pending { key };
    }
    let repl = s.repl.get(&key).and_then(Option::as_ref);
    if FUR_LOD.get().is_some()
        && pipe.fur
        && let Some(r) = repl
        && let (Some(base), Some(shells)) = (pipe.bone_base, r.shells)
    {
        s.last_fur = Some(FurSite {
            base,
            base_ic: r.base_ic,
            shells,
        });
    }
    match repl {
        None => Hit::Pass,
        // A block the heap reset took (`NEEDS_UPLOAD`) still counts: the emit uploads it again.
        Some(r) if r.virt.is_some() => {
            if r.geom.load(Ordering::Relaxed) == 0 {
                Hit::Pass
            } else {
                Hit::Virtual(r.clone())
            }
        }
        Some(r)
            if r.geom.load(Ordering::Relaxed) != 0 && r.fade.is_some() && FADE.get().is_some() =>
        {
            Hit::Faded(r.clone())
        }
        Some(r) if r.geom.load(Ordering::Relaxed) != 0 => Hit::Cached {
            r: r.clone(),
            ic: r.ic(&pipe),
        },
        Some(r) => Hit::Mesh(r.clone(), r.ic(&pipe)),
    }
}

/// Distance levels' settings ([`set_skin_lod`]): off when unset.
static SKIN_LOD: OnceLock<SkinLod> = OnceLock::new();
/// Fewer shells far away's settings ([`set_fur_lod`]): off when unset.
static FUR_LOD: OnceLock<crate::fur::FurLod> = OnceLock::new();

/// Turns on fewer shells far away for furry draws ([`crate::fur::FurLod`]). Call before
/// [`wrap`]; off unless called.
pub fn set_fur_lod(c: crate::fur::FurLod) {
    if FUR_LOD.set(c).is_ok() {
        log(&format!(
            "fur shells thin with distance (viewports up to {} pixels)",
            2.0 * c.half_extent
        ));
    }
}

/// Bumped at each present: the frame [`Track`] counts in.
static FRAME: AtomicU32 = AtomicU32::new(0);

/// Turns on distance levels for skinned replacements ([`crate::skin_lod`]). Call before
/// [`wrap`]; off unless called.
pub fn set_skin_lod(c: SkinLod) {
    if SKIN_LOD.set(c).is_ok() {
        log(&format!(
            "skinned distance levels: 2 nearer than {}, 1 nearer than {}, margin {}",
            c.near, c.far, c.margin
        ));
    }
}

/// Denser foliage's settings ([`set_foliage`]): off when unset.
static FOLIAGE: OnceLock<Foliage> = OnceLock::new();
/// [`FOLIAGE`], once the backend can draw index ranges: scattered copies thin with distance.
static FADE: OnceLock<Foliage> = OnceLock::new();

/// Denser foliage's density and distance fade ([`crate::fade`]): `scatter.txt`'s copies
/// scaled by `density`, thinned between `near` and `far`. Call before [`wrap`]; without it
/// every listed copy shows at every distance.
pub fn set_foliage(f: Foliage) {
    if FOLIAGE.set(f).is_ok() {
        log(&format!(
            "foliage: density {}, copies thin out from {} to {}",
            f.density, f.near, f.far
        ));
    }
}

/// Each scattered block's copy counts from the last perspective view, for orthographic
/// passes (shadow maps), and the scratch for this draw's counts and ranges.
type FadeScratch = (FastMap<u32, Vec<u8>>, Vec<u8>, Vec<u32>);

thread_local! {
    static FADE_LAST: RefCell<FadeScratch> = RefCell::new((FastMap::default(), Vec::new(), Vec::new()));
}

/// Draws a scattered mesh's originals and the copies the bound view shows.
fn emit_faded(u: *mut c_void, r: &Repl, stride: u32) -> bool {
    // No block (the heap refused it): the original shows.
    let geom = resident(u, r);
    if geom == 0 {
        return false;
    }
    let (Some(f), Some(fade)) = (FADE.get(), &r.fade) else {
        return false;
    };
    let (rows, ok, _) = VIEW.with_borrow(|w| *w);
    let w = ok
        .then(|| {
            let mut c = [[0.0f32; 4]; 8];
            c[..4].copy_from_slice(&rows[..4]);
            c[4..7].copy_from_slice(&rows[4..]);
            crate::virt::object_to_clip(&c, 0, f.model.map(|_| 4))
        })
        .flatten()
        .and_then(|m| crate::fade::w_row(&m));
    FADE_LAST.with_borrow_mut(|(last, counts, ranges)| {
        crate::fade::counts(
            &fade.clumps,
            w,
            f.near,
            f.far,
            last.get(&geom).map(Vec::as_slice),
            counts,
        );
        if w.is_some() {
            if last.len() > 1 << 16 {
                last.clear();
            }
            last.entry(geom).or_default().clone_from(counts);
        }
        crate::fade::ranges(fade.base, &fade.clumps, counts, ranges);
        if !ranges.is_empty() {
            // SAFETY: our own resident block; the ranges live through the call.
            unsafe {
                real::<DrawCachedRanges>(DRAW_CACHED_RANGES)(
                    u,
                    geom,
                    r.mesh.vertex_count() as u32,
                    stride,
                    ranges.as_ptr(),
                    (ranges.len() / 2) as u32,
                );
            }
        }
    });
    true
}

/// Whether a skinned draw of `key` (surface `surface`) with `pipe` takes distance levels:
/// its program's bone registers are known, and it isn't virtualized or furry (its shells are
/// made once, at the pack's levels).
fn lod_site(
    pipe: &Pipe,
    pack: &Pack,
    key: u64,
    surface: Option<u64>,
    tris: u64,
) -> Option<LodSite> {
    let base = pipe.bone_base?;
    let virt = VIRT.get().is_some() && pack.has_virtual(key);
    let furry = pipe.fur || surface.is_some_and(|sf| fur_of(pack, sf).is_some());
    (!virt && !furry && tris > 0).then_some(LodSite { key, base, tris })
}

/// The draw `route` last looked at, at the levels its root's distance picks: the pack's own
/// replacement `hit`, the game's mesh (`None`), or a version smoothed at the picked levels
/// once the loader has it (the pack's own until then).
fn lod(h: &mut Hot, d: &Draw1<'_>, hit: Hit, c: &SkinLod) -> Option<Hit> {
    let Some(&site) = h.lod_site.get(&h.last_id) else {
        return Some(hit);
    };
    let (&Hit::Cached { ic, .. } | &Hit::Mesh(_, ic)) = &hit else {
        return Some(hit);
    };
    let own = crate::skin_lod::levels_of(u64::from(ic / 3), site.tris);
    let frame = FRAME.load(Ordering::Relaxed);
    let picked = CONSTS.with_borrow(|regs| {
        let p = crate::skin_lod::root(regs, site.base)?;
        let w = crate::skin_lod::depth(regs, p, c)?;
        let view = regs.get(c.view_projection as usize + 3).map_or(0, |r| {
            r.iter().fold(0u32, |a, x| a.rotate_left(7) ^ x.to_bits())
        });
        Some((p, view, w))
    });
    let Some((p, view, w)) = picked else {
        return Some(hit);
    };
    let level = h.track.level(frame, p, view, w, c);
    // An adaptive replacement has no whole levels: it is drawn or, far off, the game's.
    let Some(own) = own else {
        return (level > 0).then_some(hit);
    };
    if level == own {
        return Some(hit);
    }
    if level == 0 {
        return None;
    }
    let loaded = LOADED.load(Ordering::Acquire);
    if loaded != h.alt_loaded {
        h.alt.retain(|_, x| !matches!(x, Hit::Pending { .. }));
        h.alt_loaded = loaded;
    }
    let at = (crate::skin_lod::key_at(site.key, level), h.cur);
    let alt = if let Some(x) = h.alt.get(&at) {
        x.clone()
    } else {
        let cur = h.cur;
        let x = with(|s| alt_hit(s, d, cur, site.key, level)).unwrap_or(Hit::Pass);
        h.alt.insert(at, x.clone());
        x
    };
    match alt {
        Hit::Cached { .. } | Hit::Mesh(..) => Some(alt),
        _ => Some(hit),
    }
}

/// Draw `d`'s replacement smoothed at `level` levels, asked of the loader the first time.
fn alt_hit(s: &mut State, d: &Draw1<'_>, cur: u32, key: u64, level: u8) -> Hit {
    let Some(pipe) = s.pipes.get(&cur).cloned() else {
        return Hit::Pass;
    };
    let at = crate::skin_lod::key_at(key, level);
    install(s);
    match s.repl.get(&at) {
        Some(Some(r)) if r.geom.load(Ordering::Relaxed) != 0 => Hit::Cached {
            r: r.clone(),
            ic: r.ic(&pipe),
        },
        Some(Some(r)) => Hit::Mesh(r.clone(), r.ic(&pipe)),
        Some(None) => Hit::Pass,
        None => {
            if s.pending.insert(at) {
                let sent = draw_mesh(s, d, &pipe)
                    .zip(s.load.as_ref())
                    .is_some_and(|(m, tx)| tx.send((key, m, Some(level))).is_ok());
                if !sent {
                    s.pending.remove(&at);
                    s.repl.insert(at, None);
                    return Hit::Pass;
                }
            }
            Hit::Pending { key: at }
        }
    }
}

/// Draw `d`'s own mesh, cut from its vertices (the draw's or its block's copy).
fn draw_mesh(s: &State, d: &Draw1<'_>, pipe: &Pipe) -> Option<Mesh> {
    let block = match d.src {
        Source::Upload(_) => None,
        Source::Block(h) => Some(s.blocks.get(&h)?),
    };
    let data: &[u8] = match (&d.src, block) {
        (Source::Upload(b), _) => b,
        (_, Some(b)) => &b.bytes,
        _ => return None,
    };
    let idx = match (block.and_then(|b| b.indices.as_ref()), d.block_idx) {
        (Some(i), true) => Indices::U32(i),
        _ => d.idx,
    };
    Mesh::from_draw(&pipe.attrs, d.topology, data, d.stride, idx, d.vofs)
}

/// Virtualized geometry's settings, once the backend can draw cluster cuts.
static VIRT: OnceLock<VirtConfig> = OnceLock::new();
/// The error threshold now, in pixels (its bits): steered each frame to hold the budget.
static TAU: AtomicU32 = AtomicU32::new(0);
/// Triangles of virtualized meshes drawn this frame.
static VIRT_TRIS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    /// The drawing thread's view: the matrix registers of the vertex constants bound last
    /// (view-projection rows, then model rows), and half the viewport's height.
    static VIEW: RefCell<([[f32; 4]; 7], bool, f32)> = const { RefCell::new(([[0.0; 4]; 7], false, 360.0)) };
    static CUT: RefCell<crate::virt::Scratch> = RefCell::new(crate::virt::Scratch::default());
    /// The drawing thread's vertex constants as last bound, for distance levels (kept only
    /// when they are on).
    static CONSTS: RefCell<Vec<[f32; 4]>> = const { RefCell::new(Vec::new()) };
}

/// Keeps the matrix registers of a vertex-constant block (float4 registers from 0), and the
/// registers in bytes `changed` (all of them: `None`) for distance levels.
fn note_constants(data: *const c_void, bytes: u32, changed: Option<(u32, u32)>) {
    if data.is_null() {
        return;
    }
    // SAFETY: the engine's block, `bytes` long, readable for the call.
    let b = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), bytes as usize) };
    if SKIN_LOD.get().is_some() || FUR_LOD.get().is_some() {
        CONSTS.with_borrow_mut(|c| keep_constants(c, b, changed));
    }
    // The view's registers: virtualized geometry's, or denser foliage's.
    let Some((view_projection, model)) = VIRT
        .get()
        .map(|v| (v.view_projection, v.model))
        .or_else(|| FADE.get().map(|f| (f.view_projection, f.model)))
    else {
        return;
    };
    let reg = |r: u32| -> Option<[f32; 4]> {
        let at = r as usize * 16;
        let c = b.get(at..at + 16)?;
        Some(std::array::from_fn(|i| {
            f32::from_ne_bytes([c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]])
        }))
    };
    let mut rows = [[0.0f32; 4]; 7];
    let mut ok = true;
    for (i, row) in rows.iter_mut().enumerate().take(4) {
        match reg(view_projection + i as u32) {
            Some(x) => *row = x,
            None => ok = false,
        }
    }
    if let Some(m) = model {
        for i in 0..3 {
            match reg(m + i as u32) {
                Some(x) => rows[4 + i] = x,
                None => ok = false,
            }
        }
    }
    VIEW.with_borrow_mut(|w| {
        w.0 = rows;
        w.1 = ok;
    });
}

/// Copies the float4 registers of block `b` that bytes `changed` touch into `c` (all of them
/// when `None`, or when the block's size changed).
fn keep_constants(c: &mut Vec<[f32; 4]>, b: &[u8], changed: Option<(u32, u32)>) {
    let n = b.len() / 16;
    let (lo, hi) = match changed {
        Some((lo, hi)) if c.len() == n => (lo as usize / 16, (hi as usize).div_ceil(16).min(n)),
        _ => (0, n),
    };
    c.resize(n, [0.0; 4]);
    for (r, chunk) in c[lo.min(hi)..hi]
        .iter_mut()
        .zip(b[lo.min(hi) * 16..hi * 16].as_chunks::<16>().0)
    {
        *r = std::array::from_fn(|i| {
            f32::from_ne_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ])
        });
    }
}

thread_local! {
    /// The sway word [`Hot::take`] found for the draw in progress (0: none).
    static WORD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// The vertex-constant block last bound on this thread (address, bytes), and a copy of it
    /// carrying a draw's sway word.
    static BLOCK: std::cell::Cell<(usize, u32)> = const { std::cell::Cell::new((0, 0)) };
    static SWAYED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Byte offset of `vp_posscale.w` in a block of `bytes`: the viewport transform's 8 floats
/// end it (`rsx_draw_engine.c`), the scale's `w` the fourth.
const fn word_at(bytes: u32) -> Option<usize> {
    if bytes < 32 {
        None
    } else {
        Some(bytes as usize - 32 + 12)
    }
}

/// Runs `draw` with the sway word [`Hot::take`] left for it in `vp_posscale.w`: the bound
/// block is rebound as a copy carrying the word, then restored, so this draw (whatever its
/// pass and arrays) and no other sways.
fn with_word(u: *mut c_void, draw: impl FnOnce()) {
    let word = WORD.replace(0);
    let (at, bytes) = BLOCK.get();
    let Some(o) = word_at(bytes).filter(|_| word != 0 && at != 0) else {
        draw();
        return;
    };
    // SAFETY: the engine's block (`g.vp_cb`), `bytes` long, lives as long as the engine.
    let b = unsafe { std::slice::from_raw_parts(at as *const u8, bytes as usize) };
    if b[o..o + 4] == word.to_ne_bytes() {
        draw();
        return;
    }
    let bind = |data: *const c_void| {
        let t = REAL.get().expect("wrapped");
        let delta = t.0[BIND_VS_CONSTANTS_DELTA];
        if delta == 0 {
            // SAFETY: forwarding a whole block.
            unsafe { real::<BindConstants>(BIND_VS_CONSTANTS)(u, data, bytes) };
        } else {
            // SAFETY: forwarding a whole block of which only the word differs.
            unsafe {
                real::<BindConstantsDelta>(BIND_VS_CONSTANTS_DELTA)(
                    u,
                    data,
                    bytes,
                    o as u32,
                    o as u32 + 4,
                );
            }
        }
    };
    SWAYED.with_borrow_mut(|c| {
        c.clear();
        c.extend_from_slice(b);
        c[o..o + 4].copy_from_slice(&word.to_ne_bytes());
        bind(c.as_ptr().cast());
    });
    draw();
    bind(at as *const c_void);
}

type BindConstants = unsafe extern "C" fn(*mut c_void, *const c_void, u32);
unsafe extern "C" fn bind_vs_constants(u: *mut c_void, data: *const c_void, bytes: u32) {
    BLOCK.set((data as usize, bytes));
    note_constants(data, bytes, None);
    // SAFETY: forwarding.
    unsafe { real::<BindConstants>(BIND_VS_CONSTANTS)(u, data, bytes) };
}

type BindConstantsDelta = unsafe extern "C" fn(*mut c_void, *const c_void, u32, u32, u32);
unsafe extern "C" fn bind_vs_constants_delta(
    u: *mut c_void,
    data: *const c_void,
    bytes: u32,
    lo: u32,
    hi: u32,
) {
    // `data` is the whole block from register 0 (rsx_draw_engine.c passes `g.vp_cb` and
    // its full size); `lo..hi` only says which bytes changed.
    BLOCK.set((data as usize, bytes));
    note_constants(data, bytes, Some((lo, hi)));
    // SAFETY: forwarding.
    unsafe { real::<BindConstantsDelta>(BIND_VS_CONSTANTS_DELTA)(u, data, bytes, lo, hi) };
}

type SetViewport = unsafe extern "C" fn(*mut c_void, f32, f32, f32, f32);
unsafe extern "C" fn set_viewport(u: *mut c_void, x: f32, y: f32, w: f32, h: f32) {
    if h.is_finite() && h.abs() > 1.0 {
        VIEW.with_borrow_mut(|v| v.2 = h.abs() * 0.5);
    }
    // SAFETY: forwarding.
    unsafe { real::<SetViewport>(SET_VIEWPORT)(u, x, y, w, h) };
}

type Present = unsafe extern "C" fn(*mut c_void, u32);
unsafe extern "C" fn present(u: *mut c_void, surface: u32) {
    FRAME.fetch_add(1, Ordering::Relaxed);
    if let Some(v) = VIRT.get() {
        let drawn = VIRT_TRIS.swap(0, Ordering::Relaxed);
        let tau = f32::from_bits(TAU.load(Ordering::Relaxed));
        TAU.store(
            crate::virt::steer(tau, v.tau, drawn, v.budget).to_bits(),
            Ordering::Relaxed,
        );
    }
    // SAFETY: forwarding.
    unsafe { real::<Present>(PRESENT)(u, surface) };
}

type DrawCachedRanges = unsafe extern "C" fn(*mut c_void, u32, u32, u32, *const u32, u32);

/// Draws a virtualized mesh's cut for the bound view (its proxy when the view isn't known).
fn emit_virtual(u: *mut c_void, r: &Repl, stride: u32) -> bool {
    // No block (the heap refused it): the original shows.
    let geom = resident(u, r);
    if geom == 0 {
        return false;
    }
    let (Some(v), Some(virt)) = (VIRT.get(), &r.virt) else {
        return false;
    };
    let (rows, ok, half_height) = VIEW.with_borrow(|w| *w);
    let view = ok
        .then(|| {
            let mut c = [[0.0f32; 4]; 8];
            c[..4].copy_from_slice(&rows[..4]);
            c[4..7].copy_from_slice(&rows[4..]);
            crate::virt::object_to_clip(&c, 0, v.model.map(|_| 4))
        })
        .flatten();
    let tau = f32::from_bits(TAU.load(Ordering::Relaxed));
    CUT.with_borrow_mut(|cut| {
        let tris = if let Some(m) = view {
            crate::virt::cut(
                &virt.clusters,
                &crate::virt::View {
                    rows: m,
                    half_height,
                },
                tau,
                cut,
            )
        } else {
            cut.ranges.clone_from(&virt.proxy);
            virt.proxy
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| p[1] as usize / 3)
                .sum()
        };
        VIRT_TRIS.fetch_add(tris, Ordering::Relaxed);
        if !cut.ranges.is_empty() {
            // SAFETY: our own resident block; the pieces live through the call.
            unsafe {
                real::<DrawCachedRanges>(DRAW_CACHED_RANGES)(
                    u,
                    geom,
                    r.mesh.vertex_count() as u32,
                    stride,
                    cut.ranges.as_ptr(),
                    (cut.ranges.len() / 2) as u32,
                );
            }
        }
    });
    // Culled away entirely is still drawn (as nothing): the original must not show.
    true
}

type Draw = unsafe extern "C" fn(*mut c_void, u32, *const c_void, u32, u32, *const u32, u32);

/// Whether the backend fills `slot`.
fn has_slot(slot: usize) -> bool {
    REAL.get().is_some_and(|t| t.0[slot] != 0)
}

/// `r`'s resident block, uploaded again first when the heap reset took it or the backend
/// reports it failed; 0 when it has none.
fn resident(u: *mut c_void, r: &Repl) -> u32 {
    let geom = r.geom.load(Ordering::Acquire);
    let dead = geom == NEEDS_UPLOAD
        || (geom != 0
            && has_slot(GEOM_FAILED)
            // SAFETY: querying liveness of our own geometry handle.
            && unsafe { real::<GeomFailed>(GEOM_FAILED)(u, geom) } != 0);
    if !dead {
        return geom;
    }
    // Claim the handle, so two draws of this mesh on different threads never both release it
    // (a double free) and both upload (a leaked block). The loser draws without it this once.
    if r.geom
        .compare_exchange(geom, 0, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return 0;
    }
    if geom != NEEDS_UPLOAD && has_slot(GEOM_RELEASE) {
        // SAFETY: releasing our dead handle before re-uploading.
        unsafe { real::<GeomRelease>(GEOM_RELEASE)(u, geom) };
    }
    let geom = if has_slot(GEOM_UPLOAD) && has_slot(DRAW_CACHED) {
        // SAFETY: re-uploading this replacement mesh's bytes.
        unsafe {
            real::<GeomUpload>(GEOM_UPLOAD)(
                u,
                r.mesh.vertex_bytes().as_ptr().cast(),
                r.mesh.vertex_bytes().len() as u32,
                r.mesh.indices.as_ptr(),
                (r.mesh.indices.len() * 4) as u32,
            )
        }
    } else {
        0
    };
    r.geom.store(geom, Ordering::Release);
    geom
}

/// Draws `r` from its CPU arrays; false when the backend has no `draw` slot (the engine then
/// draws its original).
fn draw_arrays(u: *mut c_void, r: &Repl, stride: u32, ic: u32) -> bool {
    if !has_slot(DRAW) {
        return false;
    }
    // SAFETY: the mesh's arrays, alive through the call (the backend copies them).
    unsafe {
        real::<Draw>(DRAW)(
            u,
            TOPO_TRIANGLES,
            r.mesh.vertex_bytes().as_ptr().cast(),
            r.mesh.vertex_count() as u32,
            stride,
            r.mesh.indices.as_ptr(),
            ic,
        );
    }
    true
}

/// Draws `h` with the bound state.
fn emit(u: *mut c_void, h: &Hit, stride: u32) -> bool {
    match h {
        Hit::Pass | Hit::Pending { .. } => false,
        &Hit::Cached { ref r, ic } => match resident(u, r) {
            0 => draw_arrays(u, r, stride, ic),
            geom => {
                let vc = r.mesh.vertex_count() as u32;
                // SAFETY: our own resident block, drawn like the engine's.
                unsafe { real::<DrawCached>(DRAW_CACHED)(u, TOPO_TRIANGLES, geom, vc, stride, ic) };
                true
            }
        },
        Hit::Virtual(r) => emit_virtual(u, r, stride),
        Hit::Faded(r) => emit_faded(u, r, stride),
        &Hit::Mesh(ref r, ic) => draw_arrays(u, r, stride, ic),
    }
}

/// [`emit`] with the draw's sway word ([`with_word`]); false (word kept for the forward)
/// when it draws nothing.
fn with_emit(u: *mut c_void, r: &Hit, stride: u32) -> bool {
    let word = WORD.get();
    let mut done = false;
    with_word(u, || done = emit(u, r, stride));
    if !done {
        WORD.set(word);
    }
    done
}

unsafe extern "C" fn draw(
    u: *mut c_void,
    topo: u32,
    v: *const c_void,
    vc: u32,
    stride: u32,
    idx: *const u32,
    ic: u32,
) {
    if !v.is_null() {
        // SAFETY: `vc` vertices of `stride` bytes at `v` and `ic` indices at `idx`, valid for
        // the call.
        let (bytes, ix) = unsafe {
            (
                std::slice::from_raw_parts(v.cast::<u8>(), vc as usize * stride as usize),
                if idx.is_null() {
                    Indices::None(vc)
                } else {
                    Indices::U32(std::slice::from_raw_parts(idx, ic as usize))
                },
            )
        };
        if let Some(r) = route(&Draw1 {
            src: Source::Upload(bytes),
            topology: topo,
            stride,
            idx: ix,
            block_idx: false,
            vofs: 0,
            vc,
            addr: 0,
        }) && with_emit(u, &r, stride)
        {
            return;
        }
    }
    // SAFETY: forwarding.
    with_word(u, || unsafe {
        real::<Draw>(DRAW)(u, topo, v, vc, stride, idx, ic);
    });
}

type DrawCached = unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32);
unsafe extern "C" fn draw_cached(
    u: *mut c_void,
    topo: u32,
    geom: u32,
    vc: u32,
    stride: u32,
    ic: u32,
) {
    let ix = if ic == 0 {
        Indices::None(vc)
    } else {
        Indices::U32(&[])
    };
    if let Some(r) = route(&Draw1 {
        src: Source::Block(geom),
        topology: topo,
        stride,
        idx: ix,
        block_idx: ic != 0,
        vofs: 0,
        // The index count is part of what it names (its indices are the block's own).
        vc: vc ^ ic << 20,
        addr: 0,
    }) && with_emit(u, &r, stride)
    {
        return;
    }
    // SAFETY: forwarding.
    with_word(u, || unsafe {
        real::<DrawCached>(DRAW_CACHED)(u, topo, geom, vc, stride, ic);
    });
}

type DrawCachedVi = unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, *const u32, u32, i32);
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn draw_cached_vi(
    u: *mut c_void,
    topo: u32,
    geom: u32,
    vc: u32,
    stride: u32,
    idx: *const u32,
    ic: u32,
    vofs: i32,
) {
    if !idx.is_null() {
        // SAFETY: `ic` indices at `idx`, valid for the call.
        let ix = Indices::U32(unsafe { std::slice::from_raw_parts(idx, ic as usize) });
        if let Some(r) = route(&Draw1 {
            src: Source::Block(geom),
            topology: topo,
            stride,
            idx: ix,
            block_idx: false,
            vofs,
            vc,
            addr: 0,
        }) && with_emit(u, &r, stride)
        {
            return;
        }
    }
    // SAFETY: forwarding.
    with_word(u, || unsafe {
        real::<DrawCachedVi>(DRAW_CACHED_VI)(u, topo, geom, vc, stride, idx, ic, vofs);
    });
}

type DrawCachedVi16 = unsafe extern "C" fn(*mut c_void, u32, u32, u32, *const u8, u32, i32);
unsafe extern "C" fn draw_cached_vi16(
    u: *mut c_void,
    geom: u32,
    vc: u32,
    stride: u32,
    idx: *const u8,
    ic: u32,
    vofs: i32,
) {
    if !idx.is_null() {
        // SAFETY: `ic` 16-bit indices at `idx`, valid for the call.
        let ix = Indices::Be16(unsafe { std::slice::from_raw_parts(idx, ic as usize * 2) });
        if let Some(r) = route(&Draw1 {
            src: Source::Block(geom),
            topology: TOPO_TRIANGLES,
            stride,
            idx: ix,
            block_idx: false,
            vofs,
            vc,
            addr: idx as usize,
        }) && with_emit(u, &r, stride)
        {
            return;
        }
    }
    // SAFETY: forwarding.
    with_word(u, || unsafe {
        real::<DrawCachedVi16>(DRAW_CACHED_VI16)(u, geom, vc, stride, idx, ic, vofs);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    static DRAWN: Mutex<Vec<(&'static str, u32, u32, u32)>> = Mutex::new(Vec::new());
    static NEXT: AtomicU32 = AtomicU32::new(100);

    unsafe extern "C" fn f_shutdown(_: *mut c_void) {}
    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn f_pipe(
        _: *mut c_void,
        _: *const c_char,
        _: *const c_char,
        _: *const u32,
        _: *const u32,
        _: u32,
        _: u32,
        _: u32,
    ) -> u32 {
        NEXT.fetch_add(1, Ordering::Relaxed)
    }
    unsafe extern "C" fn f_bind(_: *mut c_void, _: u32) {}
    /// The vertex constants the fake backend has bound (address, bytes), and the
    /// `vp_posscale.w` word each draw saw.
    static BOUND: Mutex<(usize, u32)> = Mutex::new((0, 0));
    static WORDS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    unsafe extern "C" fn f_consts(_: *mut c_void, data: *const c_void, bytes: u32) {
        *BOUND.lock().unwrap() = (data as usize, bytes);
    }
    unsafe extern "C" fn f_delta(_: *mut c_void, data: *const c_void, bytes: u32, _: u32, _: u32) {
        *BOUND.lock().unwrap() = (data as usize, bytes);
    }
    fn bound_word() -> u32 {
        let (at, bytes) = *BOUND.lock().unwrap();
        word_at(bytes).filter(|_| at != 0).map_or(0, |o| {
            // SAFETY: the block last bound, alive for the test (the hook's copy or the test's).
            let b = unsafe { std::slice::from_raw_parts(at as *const u8, bytes as usize) };
            u32::from_ne_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
        })
    }
    fn note_word() {
        let w = bound_word();
        WORDS.lock().unwrap().push(w);
    }
    unsafe extern "C" fn f_draw(
        _: *mut c_void,
        _: u32,
        _: *const c_void,
        vc: u32,
        _: u32,
        _: *const u32,
        ic: u32,
    ) {
        DRAWN.lock().unwrap().push(("draw", 0, vc, ic));
        note_word();
    }
    unsafe extern "C" fn f_up(
        _: *mut c_void,
        _: *const c_void,
        _: u32,
        _: *const u32,
        _: u32,
    ) -> u32 {
        NEXT.fetch_add(1, Ordering::Relaxed)
    }
    static RELEASED: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    unsafe extern "C" fn f_rel(_: *mut c_void, g: u32) {
        RELEASED.lock().unwrap().push(g);
    }
    unsafe extern "C" fn f_cached(_: *mut c_void, _: u32, g: u32, vc: u32, _: u32, ic: u32) {
        DRAWN.lock().unwrap().push(("cached", g, vc, ic));
        note_word();
    }
    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn f_vi(
        _: *mut c_void,
        _: u32,
        g: u32,
        vc: u32,
        _: u32,
        _: *const u32,
        ic: u32,
        _: i32,
    ) {
        DRAWN.lock().unwrap().push(("vi", g, vc, ic));
        note_word();
    }
    unsafe extern "C" fn f_vi16(
        _: *mut c_void,
        g: u32,
        vc: u32,
        _: u32,
        _: *const u8,
        ic: u32,
        _: i32,
    ) {
        DRAWN.lock().unwrap().push(("vi16", g, vc, ic));
        note_word();
    }

    /// Furry surfaces from the game's list, with the pack's `fur.txt` winning.
    #[test]
    fn fur_surfaces_come_from_fur_txt_then_the_game() {
        let dir = std::env::temp_dir().join(format!("perihelion-mesh-fur-{}", std::process::id()));
        crate::pack::init(&dir).unwrap();
        std::fs::write(dir.join("fur.txt"), "00000000000000a1 6 40\n").unwrap();
        let pack = Pack::open(&dir).unwrap();
        let f = |shells, length| crate::fur::Fur {
            shells,
            length,
            ..crate::fur::Fur::default()
        };
        add_fur(&[(0xa1, f(9, 0.0)), (0xb2, f(10, 0.0))]);
        add_fur(&[(0xb2, f(11, 0.0))]);
        assert_eq!(
            fur_of(&pack, 0xa1).map(|x| (x.shells, x.length)),
            Some((6, 40.0))
        );
        assert_eq!(
            fur_of(&pack, 0xb2).map(|x| x.shells),
            Some(10),
            "first settings kept"
        );
        assert!(fur_of(&pack, 0xc3).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A vertical card 1 wide and 1 tall at `x` (position, normal, uv), and a flat sheet.
    fn card(x: f32, wide: f32) -> Mesh {
        let mut verts = Vec::new();
        for (dx, y) in [(-0.5, 0.0), (0.5, 0.0), (0.5, 1.0), (-0.5, 1.0)] {
            verts.extend([
                [x + dx * wide, y, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
                [dx + 0.5, y, 0.0, 0.0],
            ]);
        }
        Mesh {
            attrs: vec![0, 2, 8],
            verts,
            indices: vec![0, 1, 2, 0, 2, 3],
        }
    }

    /// A pack with no meshes but `scatter.txt`: a listed plant is replaced by itself with its
    /// copies; a listed surface with nothing plant-like in it, and an unlisted one, are not.
    #[test]
    fn scatter_reaches_surfaces_the_pack_does_not_hold() {
        let dir =
            std::env::temp_dir().join(format!("perihelion-mesh-scatter-{}", std::process::id()));
        crate::pack::init(&dir).unwrap();
        let (plant, strip, other) = (card(0.0, 1.0), card(5.0, 40.0), card(9.0, 1.0));
        let sf = |m: &Mesh| key_name(crate::subdiv::surface_key(m));
        std::fs::write(
            dir.join("scatter.txt"),
            format!("{} 2\n{}\n", sf(&plant), sf(&strip)),
        )
        .unwrap();
        let pack = Pack::open(&dir).unwrap();
        let (r, how) = replacement(&pack, plant.key(), &plant);
        let (r, fade) = r.unwrap();
        assert_eq!(how, ", scattered");
        let fade = fade.unwrap();
        assert_eq!(fade.base as usize, plant.indices.len());
        assert_eq!(
            fade.clumps.iter().map(|c| u32::from(c.copies)).sum::<u32>(),
            2
        );
        assert_eq!(r.vertex_count(), 4 * 3);
        assert_eq!(&r.verts[..plant.verts.len()], &plant.verts[..]);
        assert!(replacement(&pack, strip.key(), &strip).0.is_err());
        assert!(replacement(&pack, other.key(), &other).0.is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    static MARKS: AtomicU32 = AtomicU32::new(0);
    const WORD: u32 = 0x4040_1234;
    unsafe extern "C" fn f_mark(height: f32, _anchor: f32, hanging: i32) -> u32 {
        assert!(height > 0.0 && hanging == 0);
        MARKS.fetch_add(1, Ordering::Relaxed);
        WORD
    }

    /// The whole path on a fake backend: a dump, a smoothed pack from it, and the draw of
    /// a guest mesh through 16-bit indices replaced by the pack's block.
    #[test]
    fn dumps_then_replaces_through_a_fake_backend() {
        let base =
            std::env::temp_dir().join(format!("perihelion-mesh-hook-{}", std::process::id()));
        let (dump, packdir) = (base.join("dump"), base.join("pack"));
        let cube = glb::cube();
        // The pack: the cube smoothed, as `mesh-pack smooth` would make it.
        crate::pack::init(&packdir).unwrap();
        let s = crate::subdiv::smooth(&cube, &crate::subdiv::Options::default());
        let key = cube.key();
        std::fs::write(
            packdir.join(format!("{}.glb", key_name(key))),
            glb::write(&s, &s.semantics(), "c", serde_json::json!({})),
        )
        .unwrap();
        // Its surface, how it was smoothed and the surface's reference (the cube unsmoothed),
        // so another version of the cube can be smoothed the same way.
        let surface = crate::subdiv::surface_key(&cube);
        std::fs::write(
            packdir.join("surfaces.txt"),
            format!("{} {}\n", key_name(key), key_name(surface)),
        )
        .unwrap();
        let manifest = std::fs::read_to_string(packdir.join("pack.txt")).unwrap();
        std::fs::write(
            packdir.join("pack.txt"),
            manifest + &crate::pack::smooth_line(&crate::subdiv::Options::default()),
        )
        .unwrap();
        std::fs::create_dir_all(packdir.join("surfaces")).unwrap();
        std::fs::write(
            packdir
                .join("surfaces")
                .join(format!("{}.glb", key_name(surface))),
            glb::write(
                &cube,
                &cube.semantics(),
                "c",
                crate::pack::dump_extras(&cube, key, "rigid", 0, None),
            ),
        )
        .unwrap();
        // The cube's surface sways: each of its draws, in any program, marks its arrays.
        std::fs::write(packdir.join("wind.txt"), format!("{}\n", key_name(surface))).unwrap();
        set_wind_mark(f_mark);
        configure(Config {
            dump_dir: Some(dump.clone()),
            pack: Some(Pack::open(&packdir).unwrap()),
            replace_on: || true,
            virt: None,
        });
        let mut t = Table([0; SLOTS]);
        t.0[SHUTDOWN] = f_shutdown as *const () as usize;
        t.0[PIPELINE_CREATE] = f_pipe as *const () as usize;
        t.0[BIND_PIPELINE] = f_bind as *const () as usize;
        t.0[DRAW] = f_draw as *const () as usize;
        t.0[GEOM_UPLOAD] = f_up as *const () as usize;
        t.0[GEOM_RELEASE] = f_rel as *const () as usize;
        t.0[DRAW_CACHED] = f_cached as *const () as usize;
        t.0[DRAW_CACHED_VI] = f_vi as *const () as usize;
        t.0[DRAW_CACHED_VI16] = f_vi16 as *const () as usize;
        t.0[BIND_VS_CONSTANTS] = f_consts as *const () as usize;
        t.0[BIND_VS_CONSTANTS_DELTA] = f_delta as *const () as usize;
        let t: &'static Table = Box::leak(Box::new(t));
        // SAFETY: a table that lives for the process.
        let w = unsafe { &*wrap(std::ptr::from_ref::<Table>(t).cast()).cast::<Table>() };
        assert!(!std::ptr::eq(w, t));
        let call = |slot: usize| w.0[slot];
        let mut rs = [0u32; 32];
        rs[RS_DEPTH_TEST] = 1;
        let layout = [1u32 | 4 | 256, 48, 0];
        let g_cube;
        // The engine's vertex constants: 512 registers and the viewport transform, no sway.
        let consts: &'static [u8] = Box::leak(vec![0u8; (512 + 2) * 16].into_boxed_slice());
        // SAFETY: the wrapped entries with arguments shaped as the engine passes them.
        unsafe {
            let bc: BindConstants = std::mem::transmute(call(BIND_VS_CONSTANTS));
            bc(
                std::ptr::null_mut(),
                consts.as_ptr().cast(),
                consts.len() as u32,
            );
            let pc: PipelineCreate = std::mem::transmute(call(PIPELINE_CREATE));
            let rigid = pc(
                std::ptr::null_mut(),
                c"o[0] = v[0];".as_ptr(),
                c"".as_ptr(),
                rs.as_ptr(),
                layout.as_ptr(),
                48,
                0,
                1,
            );
            let skin = pc(
                std::ptr::null_mut(),
                c"a0 = (int4)floor(v[7].x);\nr[0] = vp_c[(16 + a0.x) & 511u];".as_ptr(),
                c"".as_ptr(),
                rs.as_ptr(),
                layout.as_ptr(),
                48,
                0,
                1,
            );
            // The cube at vertex 5 of a block, behind five other vertices.
            let mut block = vec![[3.0f32; 4]; 15];
            block.extend(cube.verts.iter().copied());
            let bytes: &[u8] = bytemuck::cast_slice(&block);
            let up: GeomUpload = std::mem::transmute(call(GEOM_UPLOAD));
            g_cube = up(
                std::ptr::null_mut(),
                bytes.as_ptr().cast(),
                bytes.len() as u32,
                std::ptr::null(),
                0,
            );
            let g = g_cube;
            let be: Vec<u8> = cube
                .indices
                .iter()
                .flat_map(|&i| (i as u16).to_be_bytes())
                .collect();
            let bind: BindPipeline = std::mem::transmute(call(BIND_PIPELINE));
            let vi16: DrawCachedVi16 = std::mem::transmute(call(DRAW_CACHED_VI16));
            bind(std::ptr::null_mut(), skin);
            vi16(std::ptr::null_mut(), g, 29, 48, be.as_ptr(), 36, 5);
            bind(std::ptr::null_mut(), rigid);
            // Drawn as it is while the loader reads and encodes its replacement.
            vi16(std::ptr::null_mut(), g, 29, 48, be.as_ptr(), 36, 5);
            assert_eq!(DRAWN.lock().unwrap()[1].0, "vi16");
            for _ in 0..200 {
                if LOADED.load(Ordering::Acquire) > 0 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            DRAWN.lock().unwrap().truncate(1);
            // The pending draw swayed too.
            assert_eq!(WORDS.lock().unwrap().split_off(1), [WORD]);
            vi16(std::ptr::null_mut(), g, 29, 48, be.as_ptr(), 36, 5);
            vi16(std::ptr::null_mut(), g, 29, 48, be.as_ptr(), 36, 5);
            // From the cache, through a full recheck at the 256th use.
            for _ in 0..300 {
                vi16(std::ptr::null_mut(), g, 29, 48, be.as_ptr(), 36, 5);
            }
            // The same array rewritten in place, its count and ends unchanged: not the cube,
            // so drawn as it is.
            let mut other = be.clone();
            other.swap(30, 32);
            other.swap(31, 33);
            vi16(std::ptr::null_mut(), g, 29, 48, other.as_ptr(), 36, 5);
            // Another version of the cube's surface (its texture coordinates moved, as another
            // instance's data would be) that the pack doesn't hold: drawn as it is until the
            // loader has smoothed it like the cube, then from its own block.
            let mut moved = cube.verts.clone();
            for v in moved.chunks_mut(3) {
                v[2][0] += 0.5;
            }
            let mb: &[u8] = bytemuck::cast_slice(&moved);
            let g2 = up(
                std::ptr::null_mut(),
                mb.as_ptr().cast(),
                mb.len() as u32,
                std::ptr::null(),
                0,
            );
            let before = LOADED.load(Ordering::Acquire);
            vi16(std::ptr::null_mut(), g2, 29, 48, be.as_ptr(), 36, 0);
            for _ in 0..200 {
                if LOADED.load(Ordering::Acquire) > before {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            vi16(std::ptr::null_mut(), g2, 29, 48, be.as_ptr(), 36, 0);
        }
        let drawn = DRAWN.lock().unwrap().clone();
        assert_eq!(drawn.len(), 306, "{drawn:?}");
        assert!(drawn[3..303].iter().all(|d| *d == drawn[1]));
        assert_eq!(drawn[303].0, "vi16");
        assert_eq!(drawn[304].0, "vi16");
        assert_eq!(drawn[305].0, "cached");
        assert_ne!(drawn[305].1, drawn[1].1, "its own block");
        assert_eq!((drawn[305].2, drawn[305].3), (drawn[1].2, drawn[1].3));
        // The skinned draw as it was; both rigid draws the pack's block, 4x the triangles.
        assert_eq!(drawn[0], ("vi16", 100 + 3 - 1, 29, 36));
        assert_eq!(drawn[1].0, "cached");
        assert_eq!(
            (drawn[1].2 as usize, drawn[1].3),
            (s.vertex_count(), 36 * 4)
        );
        assert_eq!(drawn[1], drawn[2]);
        // Every draw of the cube's surface marked (skinned, pending, cached, the other
        // version: 306 of the 307), the rewritten array (another surface) not.
        assert_eq!(MARKS.load(Ordering::Relaxed), 306);
        // Each of those drew with its sway word in `vp_posscale.w`, the other without, and
        // the engine's own block is bound again after them.
        let words = WORDS.lock().unwrap().clone();
        assert_eq!(words.len(), 306);
        assert_eq!(
            words.iter().filter(|&&w| w == WORD).count(),
            305,
            "{words:x?}"
        );
        assert_eq!(bound_word(), 0);
        assert_eq!(BOUND.lock().unwrap().0, consts.as_ptr() as usize);
        // Fur switched on for the cube's surface: its installed replacement is dropped (drawn as
        // it is while it loads again), comes back with two shells, and its old block is
        // released by the hook. A plain program draws only its base; a fur program (one that
        // takes the heights off) draws the shells too.
        add_fur(&[(
            surface,
            crate::fur::Fur {
                shells: 2,
                ..crate::fur::Fur::default()
            },
        )]);
        DRAWN.lock().unwrap().clear();
        let before = LOADED.load(Ordering::Acquire);
        set_fur(true);
        // SAFETY: as above.
        unsafe {
            let vi16: DrawCachedVi16 = std::mem::transmute(call(DRAW_CACHED_VI16));
            let be: Vec<u8> = cube
                .indices
                .iter()
                .flat_map(|&i| (i as u16).to_be_bytes())
                .collect();
            vi16(std::ptr::null_mut(), g_cube, 29, 48, be.as_ptr(), 36, 5);
            for _ in 0..200 {
                if LOADED.load(Ordering::Acquire) > before {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            vi16(std::ptr::null_mut(), g_cube, 29, 48, be.as_ptr(), 36, 5);
            let pc: PipelineCreate = std::mem::transmute(call(PIPELINE_CREATE));
            let furp = pc(
                std::ptr::null_mut(),
                c"float ph_fur_k = 0.0;\no[0] = v[0];".as_ptr(),
                c"".as_ptr(),
                rs.as_ptr(),
                layout.as_ptr(),
                48,
                0,
                1,
            );
            let bind: BindPipeline = std::mem::transmute(call(BIND_PIPELINE));
            bind(std::ptr::null_mut(), furp);
            vi16(std::ptr::null_mut(), g_cube, 29, 48, be.as_ptr(), 36, 5);
        }
        let furry = DRAWN.lock().unwrap().clone();
        assert_eq!(furry[0].0, "vi16", "{furry:?}");
        assert_eq!(furry[1].0, "cached", "{furry:?}");
        assert_eq!(furry[2].0, "cached", "{furry:?}");
        assert_eq!(
            (furry[1].2 as usize, furry[1].3),
            (3 * s.vertex_count(), 36 * 4),
            "the plain program: the base only"
        );
        assert_eq!(
            (furry[2].1, furry[2].2 as usize, furry[2].3),
            (furry[1].1, 3 * s.vertex_count(), 3 * 36 * 4),
            "the fur program: the same block with its shells"
        );
        assert!(RELEASED.lock().unwrap().contains(&drawn[1].1));
        set_fur(false);
        // The dump has the mesh once, keyed as the pack names it.
        let path = dump.join(format!("{}.glb", key_name(key)));
        for _ in 0..200 {
            if path.exists()
                && std::fs::read_to_string(dump.join("index.txt"))
                    .unwrap_or_default()
                    .lines()
                    .filter(|l| l.starts_with(&key_name(key)))
                    .count()
                    == 1
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let g = glb::read(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(crate::pack::mesh_of_dump(&g).unwrap(), cube);
        let _ = std::fs::remove_dir_all(&base);
    }
}
