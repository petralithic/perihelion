//! The backend-neutral half of world-space structures: which captured draws get a bottom level
//! of their own (kept), share one with their copies, or go in the per-frame levels, and the
//! instance level and hit table that follow. A backend ([`crate::metal::world`], the native
//! Vulkan tracer) runs a [`Planner`] each frame and does only the GPU work it asks for.
//!
//! A renderer that captures each draw's vertices in the draw's own object space sees a rigid
//! mesh with the same positions every frame, however it moves, and every copy of a mesh with
//! the same positions. Such a mesh gets one bottom level, once, and each frame only an instance
//! level with one instance per draw, its transform the trace space's times the draw's model
//! matrix (both left on the GPU by the capture, multiplied into the instances by a kernel).
//!
//! Which meshes are rigid is measured, not guessed: a kernel takes each draw's bounds and
//! centroid every frame ([`Planner::observe`]), and a mesh whose last two measurements agree
//! (within [`Planner::set_tolerance`]) with unchanged counts gets its bottom level, at most
//! [`Planner::set_max_new`] a frame. A kept mesh one of whose draws measures differently is
//! dropped. Copies of one mesh (one group) share a bottom level built from one copy, each copy
//! placed by the affine map its own positions take from the built one's reference record. Draws
//! that aren't kept go into a deforming level (refitted between rebuilds) or a small level
//! built every frame, each geometry carrying its draw's model matrix so the levels are in world
//! space.

use std::collections::{HashMap, HashSet};

/// The world kernels for native Vulkan (Slang, buffer device addresses; one module an entry,
/// built by `rt-spirv`).
pub const VK_SOURCE: &str = include_str!("../shaders/ph_rt_world_vk.slang");
/// [`VK_SOURCE`]'s entries: measure, rows, anchor, gather, transform.
pub const VK_ENTRIES: [&str; 6] = ["stats", "rows", "anchor", "gather", "xform", "arena"];

/// Bytes of one model matrix (four float3 columns) and of the transform's three float4 rows.
pub const MATRIX_BYTES: usize = 48;
/// The slot that means "no model matrix" (identity).
pub const NO_SLOT: u32 = u32::MAX;
/// The arena's vertices and indices: world-space copies of kept scenery, so a draw of it can
/// skip its capture. Space isn't reused when a mesh is dropped; a full arena keeps no more.
pub const ARENA_VERTS: u32 = 2 << 20;
pub const ARENA_IDXS: u32 = 6 << 20;
/// A hit record's first index with this bit set is in the arena (and its first vertex too).
pub const ARENA_BIT: u32 = 1 << 31;
/// Reference records (each 80 bytes: four vertex numbers, four positions).
pub const MAX_REFS: u32 = 8192;
pub const REF_BYTES: usize = 80;
/// Measurements a mesh needs before it gets a shared level: short-lived meshes (particles,
/// effects) would otherwise cost a build each and be gone.
const SHARED_SIGHTINGS: u32 = 4;
/// Frames before a freed record is used again (earlier frames' work may still read it).
const REF_COOL: u64 = 8;
/// Floats a draw's measurement takes: min, max and mean in object space, then in world space.
pub const STAT_FLOATS: usize = 18;

/// What the last frame did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorldStats {
    /// Draws this frame: instanced from kept meshes (new ones included), and in the
    /// per-frame level.
    pub draws: u32,
    pub instanced: u32,
    pub volatile: u32,
    /// Bottom levels built this frame (new meshes plus the per-frame level) and their
    /// triangles.
    pub builds: u32,
    pub built_triangles: u64,
    /// Kept meshes and their triangles.
    pub meshes: u32,
    pub kept_triangles: u64,
    /// Whether the per-frame level was refitted rather than built.
    pub refitted: bool,
    /// The deforming level's members (0: no deforming level, as in static-only mode).
    pub members: u32,
    /// Why per-frame draws aren't instanced: not measured yet, measured differently from
    /// last time (or between copies), or measured steady but past this frame's new builds.
    pub unmeasured: u32,
    pub unsteady: u32,
    pub waiting: u32,
    /// Per-frame draws outside the deforming level's members (rebuilt this frame).
    pub fresh: u32,
    /// Instances of shared bottom levels (placed by their positions), and those levels.
    pub derived: u32,
    pub shared: u32,
    /// Draws of arena meshes that skipped their capture (in `draws` and `instanced`).
    pub uncaptured: u32,
}

/// One captured draw as the planner sees it: `vertex_count` float3 positions from vertex
/// `vertex_first` of its vertex buffer, `triangles` triangles of u32 indices (local to its
/// vertices) from index `index_first` of its index buffer, its model matrix at `slot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanDraw {
    /// The draw's identity across frames (for copies of one mesh, each copy's own).
    pub key: u64,
    /// The mesh's identity whatever the copy.
    pub group: u64,
    pub vertex_first: u32,
    pub vertex_count: u32,
    pub index_first: u32,
    pub triangles: u32,
    pub slot: u32,
    /// Never keep it.
    pub volatile: bool,
    /// Its albedo as RGBA8 (R in the low byte), A nonzero when known.
    pub material: u32,
}

impl PlanDraw {
    /// Its hit record: first index (in u32s), first vertex (12-byte), model slot, material.
    #[must_use]
    pub const fn hit_record(&self) -> [u32; 4] {
        [
            self.index_first,
            self.vertex_first,
            self.slot,
            self.material,
        ]
    }

    /// Its row for the measuring kernel: first vertex, index count, model slot, first index.
    #[must_use]
    pub const fn stats_row(&self) -> [u32; 4] {
        [
            self.vertex_first,
            self.triangles * 3,
            self.slot,
            self.index_first,
        ]
    }
}

/// A bottom level the backend builds for the planner: draw `draw`'s triangles, through the
/// model matrix at `model` when it is `Some` (the level then in world space).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Build {
    pub draw: usize,
    pub model: Option<u32>,
}

struct Mesh<A> {
    accel: A,
    v_count: u32,
    tris: u32,
    stats: [f32; 9],
    seen: u64,
    /// Built in world space (steady there but not in object space: a model matrix the draw
    /// doesn't use); else in object space.
    world: bool,
    arena: Option<[u32; 2]>,
}

struct Shared<A> {
    accel: A,
    v_count: u32,
    tris: u32,
    seen: u64,
    r: u32,
}

#[derive(Clone, Copy)]
struct Obs {
    vertex_count: u32,
    /// Object space, then world space.
    stats: [[f32; 9]; 2],
    stable: [bool; 2],
    /// Frames in a row it was measured (with the same vertex count).
    seen: u32,
}

/// An instance before the instance level: its level (shared by group, or kept by key), its
/// draw's hit record, its model slot, its reference record ([`NO_SLOT`]: none) and its draw.
type Instance = ((bool, u64), [u32; 4], u32, u32, usize);

/// The deforming level this frame: its members in order, each this frame's draw of it (`None`:
/// not drawn, a degenerate stand-in of `tris` triangles), placed from vertex `dst` of the
/// placed buffer (`verts` vertices in all), built again or refitted.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Deforming {
    pub rebuild: bool,
    pub now: Vec<Option<usize>>,
    pub dst: Vec<u32>,
    pub tris: Vec<u32>,
    pub verts: u32,
    records: Vec<[u32; 4]>,
}

/// What the backend does for a frame, after [`Planner::plan`] (in this order): measure every
/// draw, build [`Plan::builds`] (made through the closure), write the new shared levels'
/// reference records ([`Plan::anchors`]), copy new arena meshes ([`Plan::arena_copies`]),
/// place and build or refit the deforming level, build the fresh level, then
/// [`Planner::finish`].
#[derive(Default)]
pub struct Plan {
    /// New shared levels' draws and their reference records (their failure flags to clear).
    pub anchors: Vec<(usize, u32)>,
    /// New arena meshes' draws and their places (first vertex, first index).
    pub arena_copies: Vec<(usize, [u32; 2])>,
    pub deforming: Option<Deforming>,
    /// Per-frame draws outside the deforming level, in a level built this frame.
    pub fresh: Vec<usize>,
    instances: Vec<Instance>,
    stats: WorldStats,
}

/// The instance level, after [`Planner::finish`]: the bottom levels in it (each once), per
/// instance its level's place in them and its slots (model slot, reference record), and the
/// shared levels' copies whose reference positions the backend gathers (draw, then first
/// vertex, model slot, reference record, instance).
pub struct Instances<A> {
    pub resident: Vec<A>,
    pub structures: Vec<u32>,
    pub slots: Vec<[u32; 2]>,
    pub gathers: Vec<(usize, [u32; 4])>,
}

/// Two measurements agree when each value is within `tol` times (the extent, plus a share of
/// the distance from the origin) of the other.
#[must_use]
pub fn matches(a: &[f32; 9], b: &[f32; 9], tol: f32) -> bool {
    let extent = (0..3)
        .map(|i| (a[i + 3] - a[i]).abs())
        .fold(0.0f32, f32::max);
    // Positions recovered from clip space carry float error that grows with their distance
    // from the origin (a few thousandths at 250 units), whatever the mesh's own size.
    let far = a
        .iter()
        .filter(|x| x.is_finite())
        .fold(1.0f32, |m, x| m.max(x.abs()));
    let t = tol.mul_add(extent, tol * 0.1f32.mul_add(far, 1.0));
    a.iter()
        .zip(b)
        .all(|(x, y)| (x - y).abs() <= t || (x.is_infinite() && x.to_bits() == y.to_bits()))
}

/// See the module docs. `A` is the backend's bottom-level handle.
pub struct Planner<A> {
    shared: HashMap<u64, Shared<A>>,
    failed: HashMap<u64, u64>,
    free_refs: Vec<(u32, u64)>,
    next_ref: u32,
    derive: bool,
    meshes: HashMap<u64, Mesh<A>>,
    obs: HashMap<u64, Obs>,
    /// The deforming level's members since its last build (key, vertices, triangles) and its
    /// frames since.
    members: Vec<(u64, u32, u32)>,
    vol_age: u32,
    refit_frames: u32,
    static_only: bool,
    tolerance: f32,
    max_new: u32,
    evict_after: u64,
    frame: u64,
    stats: WorldStats,
    hits: Vec<u32>,
    arena_next: [u32; 2],
    /// This frame's draws of arena meshes that weren't captured (key, material).
    uncaptured: Vec<(u64, u32)>,
}

impl<A> Default for Planner<A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<A> Planner<A> {
    /// Nothing kept yet.
    #[must_use]
    pub fn new() -> Self {
        Self {
            shared: HashMap::new(),
            failed: HashMap::new(),
            free_refs: Vec::new(),
            next_ref: 0,
            derive: true,
            meshes: HashMap::new(),
            obs: HashMap::new(),
            members: Vec::new(),
            vol_age: 0,
            refit_frames: 16,
            static_only: false,
            tolerance: 1e-3,
            max_new: 16,
            evict_after: 600,
            frame: 0,
            stats: WorldStats::default(),
            hits: Vec::new(),
            arena_next: [0; 2],
            uncaptured: Vec::new(),
        }
    }

    /// Two measurements of a draw agree when each value is within `tol` times (its extent plus
    /// one) of the other.
    pub const fn set_tolerance(&mut self, tol: f32) {
        self.tolerance = tol;
    }

    /// At most `n` new bottom levels a frame (the rest wait in the per-frame level).
    pub const fn set_max_new(&mut self, n: u32) {
        self.max_new = n;
    }

    /// Rebuilds the deforming level (the per-frame draws, refitted in between) every `n`
    /// frames, or sooner when half its members are gone or new draws reach a quarter of its
    /// triangles (0: rebuild every frame).
    pub const fn set_refit_frames(&mut self, n: u32) {
        self.refit_frames = n;
    }

    /// Leaves the per-frame draws (deforming, or not yet measured) out of the structure: only
    /// kept meshes are traced, and the renderer keeps its own shadows for the rest.
    pub const fn set_static_only(&mut self, on: bool) {
        self.static_only = on;
    }

    /// Copies of a mesh share one bottom level (on by default); off, each copy keeps its own.
    pub const fn set_shared(&mut self, on: bool) {
        self.derive = on;
    }

    /// A kept mesh not drawn for this many frames is dropped.
    pub const fn set_evict_after(&mut self, frames: u32) {
        self.evict_after = frames as u64;
    }

    /// A kept mesh's place in the arena (first vertex, first index), when it has one: its
    /// draws can then skip their capture and go in through [`Planner::add_uncaptured`].
    #[must_use]
    pub fn arena_of(&self, key: u64) -> Option<[u32; 2]> {
        self.meshes
            .get(&key)
            .filter(|m| m.world)
            .and_then(|m| m.arena)
    }

    /// The backend couldn't make the arena: no mesh has a place in it, and none will.
    pub fn lose_arena(&mut self) {
        for m in self.meshes.values_mut() {
            m.arena = None;
        }
        self.arena_next = [ARENA_VERTS, ARENA_IDXS];
    }

    /// Takes a draw of a mesh with an arena place that wasn't captured this frame.
    pub fn add_uncaptured(&mut self, key: u64, material: u32) {
        self.uncaptured.push((key, material));
    }

    /// The last frame's counts.
    #[must_use]
    pub const fn stats(&self) -> WorldStats {
        self.stats
    }

    /// The last frame's hit table: per instance (in the instance level's order) the word
    /// where its geometries' records start, then the records, four words a geometry (first
    /// index in u32s, first vertex in 12-byte vertices, model slot or [`NO_SLOT`], material).
    #[must_use]
    pub fn hit_table(&self) -> &[u32] {
        &self.hits
    }

    /// Shared levels whose failure flag (by reference record) is set: one of their copies
    /// wasn't the same rigid mesh, so their groups go back to a level per copy.
    pub fn fail_refs(&mut self, flags: &[u32]) {
        let frame = self.frame;
        let gone: Vec<u64> = self
            .shared
            .iter()
            .filter(|(_, s)| flags.get(s.r as usize).is_some_and(|&f| f != 0))
            .map(|(g, _)| *g)
            .collect();
        for g in gone {
            if let Some(s) = self.shared.remove(&g) {
                self.free_refs.push((s.r, frame));
            }
            self.failed.insert(g, frame);
        }
    }

    /// A finished frame's measurements: per draw (key, vertex count) [`STAT_FLOATS`] floats. A
    /// mesh's first draw in it is its observation; any of its draws that disagrees with its
    /// kept bottom level drops it.
    pub fn observe(&mut self, keys: &[(u64, u32)], v: &[f32]) {
        let tol = self.tolerance;
        let mut first = HashSet::new();
        for (i, &(key, vc)) in keys.iter().enumerate() {
            let Some(row) = v.get(i * STAT_FLOATS..(i + 1) * STAT_FLOATS) else {
                break;
            };
            let mut s = [[0.0f32; 9]; 2];
            s[0].copy_from_slice(&row[..9]);
            s[1].copy_from_slice(&row[9..]);
            if first.insert(key) {
                let prev = self.obs.get(&key).filter(|o| o.vertex_count == vc);
                let stable = [0, 1].map(|j| prev.is_some_and(|o| matches(&o.stats[j], &s[j], tol)));
                self.obs.insert(
                    key,
                    Obs {
                        vertex_count: vc,
                        stats: s,
                        stable,
                        seen: prev.map_or(1, |o| o.seen.saturating_add(1)),
                    },
                );
            } else if let Some(o) = self.obs.get_mut(&key) {
                // Copies that differ: not one rigid mesh.
                for j in 0..2 {
                    if !matches(&o.stats[j], &s[j], tol) {
                        o.stable[j] = false;
                    }
                }
            }
            // A kept mesh goes only once it has moved well past the tolerance it was kept by:
            // one that sways or settles slowly would otherwise be dropped and built again
            // every few frames.
            if self.meshes.get(&key).is_some_and(|m| {
                !(m.v_count == vc && matches(&m.stats, &s[usize::from(m.world)], tol * 4.0))
            }) {
                self.meshes.remove(&key);
            }
        }
    }

    /// A free reference record, if any.
    fn take_ref(&mut self) -> Option<u32> {
        let frame = self.frame;
        if let Some(i) = self
            .free_refs
            .iter()
            .position(|&(_, f)| frame.saturating_sub(f) > REF_COOL)
        {
            Some(self.free_refs.swap_remove(i).0)
        } else if self.next_ref < MAX_REFS {
            self.next_ref += 1;
            Some(self.next_ref - 1)
        } else {
            None
        }
    }

    /// Room in the arena for `d`'s vertices and indices, if there is any.
    fn arena_place(&mut self, d: &PlanDraw) -> Option<[u32; 2]> {
        let [v, i] = self.arena_next;
        let (nv, ni) = (
            v.checked_add(d.vertex_count)?,
            i.checked_add(d.triangles.checked_mul(3)?)?,
        );
        if nv > ARENA_VERTS || ni > ARENA_IDXS {
            static FULL: std::sync::Once = std::sync::Once::new();
            FULL.call_once(|| {
                eprintln!(
                    "[rt] world: arena full ({v} of {ARENA_VERTS} vertices, {i} of {ARENA_IDXS} indices); later kept meshes are captured every frame"
                );
            });
            return None;
        }
        self.arena_next = [nv, ni];
        Some([v, i])
    }
}

impl<A: Clone> Planner<A> {
    /// Sorts this frame's `draws` (captured, in the order the backend measures them): instanced
    /// from a kept or shared level (new ones made through `build`, at most
    /// [`Planner::set_max_new`]), or per-frame. Starts the next frame.
    ///
    /// # Errors
    /// The first error `build` returns.
    #[allow(clippy::too_many_lines, reason = "one frame's sorting in order")]
    pub fn plan<E>(
        &mut self,
        draws: &[PlanDraw],
        mut build: impl FnMut(Build) -> Result<A, E>,
    ) -> Result<Plan, E> {
        let frame = self.frame;
        self.frame += 1;
        let mut st = WorldStats {
            draws: draws.len() as u32,
            ..WorldStats::default()
        };
        let mut instances: Vec<Instance> = Vec::new();
        let mut volatile: Vec<usize> = Vec::new();
        let mut new_left = self.max_new;
        let mut anchors = Vec::new();
        let mut arena_copies = Vec::new();
        let mut builds = 0u32;
        // Draws of arena meshes that skipped their capture: their kept levels, hits in the arena.
        let uncaptured = std::mem::take(&mut self.uncaptured);
        st.draws += uncaptured.len() as u32;
        for (key, material) in uncaptured {
            if let Some(m) = self.meshes.get_mut(&key).filter(|m| m.world)
                && let Some([v, i]) = m.arena
            {
                m.seen = frame;
                st.uncaptured += 1;
                instances.push((
                    (false, key),
                    [i | ARENA_BIT, v, NO_SLOT, material],
                    NO_SLOT,
                    NO_SLOT,
                    0,
                ));
            }
        }
        for (di, d) in draws.iter().enumerate() {
            let sharing = self.derive && !d.volatile && !self.failed.contains_key(&d.group);
            if sharing
                && let Some(s) = self
                    .shared
                    .get_mut(&d.group)
                    .filter(|s| s.v_count == d.vertex_count && s.tris == d.triangles)
            {
                s.seen = frame;
                instances.push(((true, d.group), d.hit_record(), d.slot, s.r, di));
                continue;
            }
            let kept = !d.volatile
                && self
                    .meshes
                    .get(&d.key)
                    .is_some_and(|m| m.v_count == d.vertex_count && m.tris == d.triangles);
            if kept {
                let mut xs = d.slot;
                if let Some(m) = self.meshes.get_mut(&d.key) {
                    m.seen = frame;
                    if m.world {
                        xs = NO_SLOT;
                    }
                }
                instances.push(((false, d.key), d.hit_record(), xs, NO_SLOT, di));
                continue;
            }
            let ready = !d.volatile
                && new_left > 0
                && self.obs.get(&d.key).is_some_and(|o| {
                    (o.stable[0] || o.stable[1]) && o.vertex_count == d.vertex_count
                });
            // A shared level needs no two measurements to agree (copies whose order changes
            // never measure the same twice), or a few measurements: one that isn't rigid fails
            // its first copy that moves differently, sending its group back.
            let measured = new_left > 0
                && self.obs.get(&d.key).is_some_and(|o| {
                    o.vertex_count == d.vertex_count
                        && (o.stable[0] || o.stable[1] || o.seen >= SHARED_SIGHTINGS)
                });
            if measured
                && sharing
                && !self.shared.contains_key(&d.group)
                && let Some(r) = self.take_ref()
            {
                new_left -= 1;
                // Built through its model matrix, as the copy's positions are gathered.
                let accel = build(Build {
                    draw: di,
                    model: (d.slot != NO_SLOT).then_some(d.slot),
                })?;
                builds += 1;
                self.shared.insert(
                    d.group,
                    Shared {
                        accel,
                        v_count: d.vertex_count,
                        tris: d.triangles,
                        seen: frame,
                        r,
                    },
                );
                st.built_triangles += u64::from(d.triangles);
                anchors.push((di, r));
                instances.push(((true, d.group), d.hit_record(), d.slot, r, di));
                continue;
            }
            if ready {
                new_left -= 1;
                // World space where steady there (still scenery: an identity instance, whatever
                // its model register holds, which for much of it is stale or another draw's),
                // else object space for a rigid mesh that moves under its model matrix.
                let world = self.obs.get(&d.key).is_some_and(|o| o.stable[1]);
                let accel = build(Build {
                    draw: di,
                    model: (world && d.slot != NO_SLOT).then_some(d.slot),
                })?;
                builds += 1;
                let stats = self
                    .obs
                    .get(&d.key)
                    .map_or([0.0; 9], |o| o.stats[usize::from(world)]);
                let arena = if world { self.arena_place(d) } else { None };
                self.meshes.insert(
                    d.key,
                    Mesh {
                        accel,
                        v_count: d.vertex_count,
                        tris: d.triangles,
                        stats,
                        seen: frame,
                        world,
                        arena,
                    },
                );
                if let Some(a) = arena {
                    arena_copies.push((di, a));
                }
                st.built_triangles += u64::from(d.triangles);
                instances.push((
                    (false, d.key),
                    d.hit_record(),
                    if world { NO_SLOT } else { d.slot },
                    NO_SLOT,
                    di,
                ));
            } else {
                match self.obs.get(&d.key) {
                    None => st.unmeasured += 1,
                    Some(o)
                        if !(o.stable[0] || o.stable[1]) || o.vertex_count != d.vertex_count =>
                    {
                        st.unsteady += 1;
                    }
                    Some(_) => st.waiting += 1,
                }
                volatile.push(di);
            }
        }
        st.instanced = instances.len() as u32;
        st.derived = instances.iter().filter(|i| i.3 != NO_SLOT).count() as u32;
        st.volatile = volatile.len() as u32;
        if self.static_only {
            volatile.clear();
        }

        // The per-frame draws, in world space through each geometry's model matrix: a
        // deforming level whose members stay fixed between rebuilds (refitted every frame, a
        // member not drawn this frame refitted as a degenerate stand-in), and a small level
        // rebuilt every frame for draws that aren't members. Members by key and copy (the nth
        // draw of a key this frame).
        let mut nth: HashMap<u64, u64> = HashMap::new();
        let copy_keys: Vec<u64> = volatile
            .iter()
            .map(|&di| {
                let n = nth.entry(draws[di].key).or_default();
                *n += 1;
                draws[di].key ^ (*n - 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            })
            .collect();
        let by_key: HashMap<u64, usize> = copy_keys
            .iter()
            .zip(&volatile)
            .map(|(k, di)| (*k, *di))
            .collect();
        let present: Vec<Option<usize>> = self
            .members
            .iter()
            .map(|&(k, vc, tris)| {
                by_key
                    .get(&k)
                    .copied()
                    .filter(|&di| draws[di].vertex_count == vc && draws[di].triangles == tris)
            })
            .collect();
        let live: HashSet<u64> = self
            .members
            .iter()
            .zip(&present)
            .filter(|(_, p)| p.is_some())
            .map(|(m, _)| m.0)
            .collect();
        let mut fresh: Vec<usize> = copy_keys
            .iter()
            .zip(&volatile)
            .filter(|(k, _)| !live.contains(k))
            .map(|(_, di)| *di)
            .collect();
        let member_tris: u64 = self.members.iter().map(|m| u64::from(m.2)).sum();
        let fresh_tris: u64 = fresh.iter().map(|&di| u64::from(draws[di].triangles)).sum();
        let rebuild = self.refit_frames == 0
            || self.vol_age >= self.refit_frames
            || live.len() * 2 < self.members.len()
            || fresh_tris * 4 > member_tris;
        if rebuild {
            self.vol_age = 0;
            self.members = copy_keys
                .iter()
                .zip(&volatile)
                .map(|(k, &di)| (*k, draws[di].vertex_count, draws[di].triangles))
                .collect();
            fresh.clear();
        } else {
            self.vol_age += 1;
        }
        let now: Vec<Option<usize>> = if rebuild {
            volatile.iter().map(|&di| Some(di)).collect()
        } else {
            present
        };
        let deforming = (!self.members.is_empty()).then(|| {
            let mut dst = Vec::with_capacity(self.members.len());
            let mut total = 0u32;
            for m in &self.members {
                dst.push(total);
                total += m.1;
            }
            if rebuild {
                st.built_triangles += self.members.iter().map(|m| u64::from(m.2)).sum::<u64>();
                builds += 1;
            } else {
                st.refitted = true;
            }
            Deforming {
                rebuild,
                records: now
                    .iter()
                    .map(|p| p.map_or([0, 0, NO_SLOT, 0], |di| draws[di].hit_record()))
                    .collect(),
                tris: self.members.iter().map(|m| m.2).collect(),
                now,
                dst,
                verts: total,
            }
        });
        st.fresh = fresh.len() as u32;
        st.members = self.members.len() as u32;
        if !fresh.is_empty() {
            st.built_triangles += fresh
                .iter()
                .map(|&di| u64::from(draws[di].triangles))
                .sum::<u64>();
            builds += 1;
        }
        st.builds = builds;
        Ok(Plan {
            anchors,
            arena_copies,
            deforming,
            fresh,
            instances,
            stats: st,
        })
    }

    /// The instance level for `plan`, after the backend made its per-frame levels (the
    /// deforming level's and the fresh level's, when the plan has them). Drops meshes away
    /// too long first, and keeps the frame's hit table ([`Planner::hit_table`]) and counts.
    /// Without anything to instance the frame has no structure (`None`).
    pub fn finish(
        &mut self,
        plan: Plan,
        draws: &[PlanDraw],
        deforming: Option<A>,
        fresh: Option<A>,
    ) -> Option<Instances<A>> {
        let Plan {
            instances,
            deforming: dplan,
            fresh: fresh_draws,
            mut stats,
            ..
        } = plan;
        let frame = self.frame.saturating_sub(1);
        // Drop meshes away too long.
        let evict = self.evict_after;
        self.meshes
            .retain(|_, m| frame.saturating_sub(m.seen) <= evict);
        let mut freed = Vec::new();
        self.shared.retain(|_, s| {
            let keep = frame.saturating_sub(s.seen) <= evict;
            if !keep {
                freed.push((s.r, frame));
            }
            keep
        });
        self.free_refs.extend(freed);
        // A group that failed may try again once it has been away as long.
        self.failed.retain(|_, f| frame.saturating_sub(*f) <= evict);
        let keys_drawn: HashSet<u64> = draws.iter().map(|d| d.key).collect();
        let meshes = &self.meshes;
        self.obs
            .retain(|k, _| keys_drawn.contains(k) || meshes.contains_key(k));
        stats.shared = self.shared.len() as u32;
        stats.meshes = (self.meshes.len() + self.shared.len()) as u32;
        stats.kept_triangles = self
            .meshes
            .values()
            .map(|m| u64::from(m.tris))
            .chain(self.shared.values().map(|s| u64::from(s.tris)))
            .sum();

        // The instance level: an instance per draw, its transform from the GPU.
        let mut index: HashMap<(bool, u64), u32> = HashMap::new();
        let mut resident: Vec<A> = Vec::new();
        let mut structures = Vec::with_capacity(instances.len() + 2);
        let mut slots: Vec<[u32; 2]> = Vec::with_capacity(instances.len() + 2);
        self.hits.clear();
        let mut records: Vec<[u32; 4]> = Vec::with_capacity(instances.len());
        let mut gathers: Vec<(usize, [u32; 4])> = Vec::new();
        for &(src, rec, slot, r, di) in &instances {
            let accel = if src.0 {
                self.shared.get(&src.1).map(|s| &s.accel)
            } else {
                self.meshes.get(&src.1).map(|m| &m.accel)
            };
            let Some(accel) = accel else {
                continue;
            };
            let n = *index.entry(src).or_insert_with(|| {
                resident.push(accel.clone());
                (resident.len() - 1) as u32
            });
            if r != NO_SLOT {
                let d = &draws[di];
                gathers.push((di, [d.vertex_first, d.slot, r, structures.len() as u32]));
            }
            structures.push(n);
            slots.push([slot, r]);
            self.hits.push(records.len() as u32 * 4);
            records.push(rec);
        }
        let levels = [
            deforming.zip(dplan.map(|d| d.records)),
            fresh.map(|a| {
                (
                    a,
                    fresh_draws
                        .iter()
                        .map(|&di| draws[di].hit_record())
                        .collect(),
                )
            }),
        ];
        for (a, recs) in levels.into_iter().flatten() {
            resident.push(a);
            structures.push((resident.len() - 1) as u32);
            self.hits.push(records.len() as u32 * 4);
            records.extend(recs);
            slots.push([NO_SLOT, NO_SLOT]);
        }
        let n_hits = self.hits.len() as u32;
        for h in &mut self.hits {
            *h += n_hits;
        }
        self.hits.extend(records.iter().flatten());
        self.stats = stats;
        (!structures.is_empty()).then_some(Instances {
            resident,
            structures,
            slots,
            gathers,
        })
    }

    /// A frame with no matrices: no structure, and the next frame starts.
    pub fn skip(&mut self, draws: u32) {
        self.frame += 1;
        self.uncaptured.clear();
        self.stats = WorldStats {
            draws,
            ..WorldStats::default()
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(key: u64, slot: u32) -> PlanDraw {
        PlanDraw {
            key,
            group: key,
            vertex_first: 0,
            vertex_count: 4,
            index_first: 0,
            triangles: 2,
            slot,
            volatile: false,
            material: 0,
        }
    }

    fn stats(x: f32) -> Vec<f32> {
        let s = [x, 0.0, 0.0, x + 1.0, 1.0, 0.0, x + 0.5, 0.5, 0.0];
        s.iter().chain(s.iter()).copied().collect()
    }

    /// Builds the plan's levels as numbered handles and finishes the frame.
    fn frame(
        p: &mut Planner<u32>,
        draws: &[PlanDraw],
        next: &mut u32,
    ) -> (Vec<Build>, Option<Instances<u32>>) {
        let mut built = Vec::new();
        let plan = p
            .plan::<()>(draws, |b| {
                built.push(b);
                *next += 1;
                Ok(*next)
            })
            .unwrap();
        let dfm = plan.deforming.as_ref().map(|_| 1000);
        let fresh = (!plan.fresh.is_empty()).then_some(2000);
        (built, p.finish(plan, draws, dfm, fresh))
    }

    #[test]
    fn a_steady_draw_is_kept_after_two_agreeing_measurements() {
        let mut p = Planner::<u32>::new();
        p.set_shared(false);
        let d = [draw(1, 0)];
        let mut next = 0;
        let (b, inst) = frame(&mut p, &d, &mut next);
        assert_eq!(b, []);
        assert_eq!(p.stats().unmeasured, 1);
        // Per-frame: the deforming level holds it.
        assert_eq!(inst.unwrap().resident, vec![1000]);
        p.observe(&[(1, 4)], &stats(0.0));
        p.observe(&[(1, 4)], &stats(0.0));
        let (b, inst) = frame(&mut p, &d, &mut next);
        // Steady in world space too: built there, through its model matrix.
        assert_eq!(
            b,
            vec![Build {
                draw: 0,
                model: Some(0)
            }]
        );
        let inst = inst.unwrap();
        assert_eq!(inst.resident[0], 1);
        assert_eq!(inst.slots[0], [NO_SLOT, NO_SLOT]);
        // Kept: no new build next frame.
        let (b, _) = frame(&mut p, &d, &mut next);
        assert_eq!(b, []);
        assert_eq!(p.stats().instanced, 1);
        // It moves well past the tolerance: dropped.
        p.observe(&[(1, 4)], &stats(50.0));
        let (b, _) = frame(&mut p, &d, &mut next);
        assert_eq!(b, []);
        assert_eq!(p.stats().instanced, 0);
    }

    #[test]
    fn copies_share_one_level_with_a_reference_record() {
        let mut p = Planner::<u32>::new();
        let mut a = draw(1, 0);
        let mut b = draw(2, 1);
        a.group = 9;
        b.group = 9;
        let d = [a, b];
        let mut next = 0;
        for _ in 0..4 {
            p.observe(&[(1, 4), (2, 4)], &[stats(0.0), stats(3.0)].concat());
        }
        let (built, inst) = frame(&mut p, &d, &mut next);
        assert_eq!(built.len(), 1, "one level for the group");
        let inst = inst.unwrap();
        assert_eq!(inst.resident, vec![1]);
        assert_eq!(inst.gathers.len(), 2);
        assert_eq!(p.stats().derived, 2);
        // A copy that wasn't rigid fails the group: its record is flagged.
        let r = inst.slots[0][1] as usize;
        let mut flags = vec![0u32; MAX_REFS as usize];
        flags[r] = 1;
        p.fail_refs(&flags);
        let (_, _) = frame(&mut p, &d, &mut next);
        assert_eq!(p.stats().derived, 0);
    }

    #[test]
    fn the_hit_table_points_at_each_instances_records() {
        let mut p = Planner::<u32>::new();
        let mut d = draw(1, NO_SLOT);
        d.index_first = 12;
        d.vertex_first = 7;
        d.material = 0xff00_00ff;
        let mut next = 0;
        let _ = frame(&mut p, &[d], &mut next);
        let t = p.hit_table();
        // One instance (the deforming level): its records start after the one-word index.
        assert_eq!(t[0], 1);
        assert_eq!(&t[1..5], &[12, 7, NO_SLOT, 0xff00_00ff]);
    }

    #[test]
    fn static_only_leaves_per_frame_draws_out() {
        let mut p = Planner::<u32>::new();
        p.set_static_only(true);
        let mut next = 0;
        let (_, inst) = frame(&mut p, &[draw(1, 0)], &mut next);
        assert!(inst.is_none(), "no instances");
        assert_eq!(p.stats().volatile, 1);
    }
}
