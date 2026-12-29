//! The scene layer: meshes and instances from captured draws, kept across frames, packed into
//! the GPU layout the software backend (and the CPU reference) traverses.
//!
//! Nothing here knows a game. A caller (a renderer backend's capture hook, a replay tool, a
//! game's native renderer) hands in meshes under its own 64-bit keys (a content hash, a vertex
//! buffer address and length: whatever stays stable while the mesh does) and, every frame, the
//! instances to trace: a mesh, an object-to-world transform, a mask and a 32-bit user value
//! the effects read back on a hit (a material table base, a draw id).
//!
//! Static meshes are built once (bottom level) and kept while they are used. Deforming meshes
//! (skinned, morphing, wind) take new positions each frame and are refitted, and rebuilt when
//! the refit has made the tree much worse than a fresh build ([`RefitPolicy`]). The top level
//! is rebuilt every frame by default; at a few thousand instances that is well under a
//! millisecond of CPU.
//!
//! The packed buffers keep a dirty list, so a backend uploads only what changed.

use std::collections::HashMap;
use std::ops::Range;

use crate::abi::{GpuInstance, GpuTri, INST_ALPHA_TESTED, INST_DOUBLE_SIDED};
use crate::bvh::{self, BuildParams, Bvh4, Node4};
use crate::math::{Aabb, Affine, V3};

/// A caller's stable name for a mesh.
pub type MeshKey = u64;

/// A mesh in the scene (valid until it is evicted).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeshId(pub u32);

/// How a mesh's triangles change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshKind {
    /// Built once; only its instances move.
    Static,
    /// New positions arrive through [`Scene::update_positions`] (same topology).
    Deforming,
}

/// Per-mesh flags carried to the instances (the effects and vendor paths read them).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshFlags {
    /// Alpha-tested (foliage, fences). The core traces these as opaque; a backend with opacity
    /// micromaps or an any-hit alpha test reads this bit to do better.
    pub alpha_tested: bool,
    /// Hit from both sides (the default for captured geometry, whose winding isn't trusted).
    pub double_sided: bool,
}

/// Per-triangle material ids.
#[derive(Clone, Copy, Debug)]
pub enum Materials<'a> {
    One(u32),
    PerTriangle(&'a [u32]),
}

/// A mesh as a caller hands it in. Positions are in the mesh's own (object) space.
#[derive(Clone, Copy, Debug)]
pub struct MeshData<'a> {
    pub positions: &'a [V3],
    /// A triangle list; `None` means every three positions are a triangle.
    pub indices: Option<&'a [u32]>,
    /// One per position, for texture lookups at a hit (stored as halves).
    pub uvs: Option<&'a [[f32; 2]]>,
    pub materials: Materials<'a>,
}

impl MeshData<'_> {
    fn triangle_count(&self) -> usize {
        self.indices
            .map_or(self.positions.len() / 3, |i| i.len() / 3)
    }

    fn corner(&self, t: usize, c: usize) -> u32 {
        self.indices.map_or((t * 3 + c) as u32, |i| i[t * 3 + c])
    }
}

/// A mesh built off the scene's thread ([`prepare`]), ready for [`Scene::insert`].
#[derive(Clone, Debug)]
pub struct Prepared {
    kind: MeshKind,
    flags: MeshFlags,
    bvh: Bvh4,
    /// Indices, kept for deforming meshes (refits gather new positions through them).
    indices: Vec<[u32; 3]>,
    tris: Vec<GpuTri>,
    attrs: Vec<[u32; 4]>,
    build_cost: f32,
}

impl Prepared {
    #[must_use]
    pub const fn triangles(&self) -> usize {
        self.attrs.len()
    }

    #[must_use]
    pub const fn bvh(&self) -> &Bvh4 {
        &self.bvh
    }
}

fn half(x: f32) -> u32 {
    // f32 to IEEE half, round to nearest, clamped to the largest finite half.
    let b = x.to_bits();
    let sign = (b >> 16) & 0x8000;
    let e = ((b >> 23) & 0xff).cast_signed() - 127 + 15;
    let m = b & 0x7f_ffff;
    if x.is_nan() {
        return sign | 0x7e00;
    }
    if e >= 31 {
        return sign | 0x7bff;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (m | 0x80_0000) >> (1 - e);
        return sign | ((m + 0x1000) >> 13);
    }
    let v = ((e as u32) << 10) | (m >> 13);
    sign | (v + ((m >> 12) & 1)).min(0x7bff)
}

fn pack_uv(uv: [f32; 2]) -> u32 {
    half(uv[0]) | (half(uv[1]) << 16)
}

fn tri_box(v: &[V3; 3]) -> Aabb {
    let mut b = Aabb::EMPTY;
    for p in v {
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            return Aabb::EMPTY;
        }
        b.grow(*p);
    }
    b
}

fn gather(positions: &[V3], idx: [u32; 3]) -> [V3; 3] {
    let g = |i: u32| positions.get(i as usize).copied().unwrap_or([f32::NAN; 3]);
    [g(idx[0]), g(idx[1]), g(idx[2])]
}

fn pack_tris(bvh: &Bvh4, corners: &[[V3; 3]], out: &mut Vec<GpuTri>) {
    out.clear();
    out.extend(
        bvh.order
            .iter()
            .map(|&p| GpuTri::new(&corners[p as usize], p)),
    );
}

/// Builds a mesh's bottom level (thread-safe; the expensive part of adding a mesh).
#[must_use]
pub fn prepare(data: &MeshData<'_>, kind: MeshKind, flags: MeshFlags) -> Prepared {
    let n = data.triangle_count();
    let mut indices = Vec::with_capacity(n);
    let mut corners = Vec::with_capacity(n);
    let mut boxes = Vec::with_capacity(n);
    let mut attrs = Vec::with_capacity(n);
    for t in 0..n {
        let idx = [data.corner(t, 0), data.corner(t, 1), data.corner(t, 2)];
        let v = gather(data.positions, idx);
        boxes.push(tri_box(&v));
        corners.push(v);
        indices.push(idx);
        let material = match data.materials {
            Materials::One(m) => m,
            Materials::PerTriangle(m) => m.get(t).copied().unwrap_or(0),
        };
        let uv = |c: u32| {
            data.uvs
                .and_then(|u| u.get(c as usize))
                .copied()
                .map_or(0, pack_uv)
        };
        attrs.push([material, uv(idx[0]), uv(idx[1]), uv(idx[2])]);
    }
    let bvh = bvh::build(&boxes, BuildParams::TRIANGLES);
    let mut tris = Vec::new();
    pack_tris(&bvh, &corners, &mut tris);
    let build_cost = bvh.sah_cost();
    let indices = if kind == MeshKind::Static {
        Vec::new()
    } else {
        indices
    };
    Prepared {
        kind,
        flags,
        bvh,
        indices,
        tris,
        attrs,
        build_cost,
    }
}

/// When a deforming mesh is rebuilt instead of refitted.
#[derive(Clone, Copy, Debug)]
pub struct RefitPolicy {
    /// Rebuild once the refitted tree's SAH cost passes this multiple of its build's.
    pub max_cost_ratio: f32,
    /// Rebuild at least every this many refits (0: never by count).
    pub rebuild_every: u32,
}

impl Default for RefitPolicy {
    fn default() -> Self {
        Self {
            max_cost_ratio: 1.5,
            rebuild_every: 64,
        }
    }
}

/// Scene settings.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub refit: RefitPolicy,
    /// Drop a mesh no instance has used for this many frames (0: keep forever).
    pub evict_after: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            refit: RefitPolicy::default(),
            evict_after: 300,
        }
    }
}

/// A first-fit range allocator over a packed array, with the ranges written since the last
/// [`Scene::take_dirty`].
#[derive(Debug, Default)]
struct Alloc {
    len: u32,
    free: Vec<Range<u32>>,
    dirty: Vec<Range<u32>>,
}

impl Alloc {
    fn alloc(&mut self, n: u32) -> Range<u32> {
        let r = if let Some(i) = self.free.iter().position(|r| r.end - r.start >= n) {
            let f = self.free[i].clone();
            if f.end - f.start == n {
                self.free.swap_remove(i);
            } else {
                self.free[i].start += n;
            }
            f.start..f.start + n
        } else {
            self.len += n;
            self.len - n..self.len
        };
        self.dirty.push(r.clone());
        r
    }

    fn release(&mut self, r: Range<u32>) {
        if r.start != r.end {
            self.free.push(r);
        }
    }

    fn used(&self) -> u32 {
        self.len - self.free.iter().map(|r| r.end - r.start).sum::<u32>()
    }
}

fn put<T: Copy + Default>(data: &mut Vec<T>, len: u32, r: &Range<u32>, items: &[T]) {
    data.resize(len as usize, T::default());
    data[r.start as usize..r.start as usize + items.len()].copy_from_slice(items);
}

struct Mesh {
    key: MeshKey,
    p: Prepared,
    nodes: Range<u32>,
    /// Shared by the triangles (leaf order) and the attributes (the caller's order).
    tris: Range<u32>,
    refits: u32,
    last_used: u64,
}

/// What a frame did, for logs and the cost model.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    pub instances: u32,
    pub meshes: u32,
    pub triangles_built: u64,
    pub refits: u32,
    pub rebuilds: u32,
    pub evicted: u32,
    pub tlas_nodes: u32,
}

/// Bottom-level ranges written since the last [`Scene::take_dirty`], in elements (nodes, and
/// triangle slots, which cover both the triangle and the attribute buffers). The lengths are
/// the buffers' current sizes: a backend reallocates when they grow.
#[derive(Clone, Debug, Default)]
pub struct Dirty {
    pub nodes: Vec<Range<u32>>,
    pub tris: Vec<Range<u32>>,
    pub nodes_len: u32,
    pub tris_len: u32,
}

/// The packed scene a software or compute backend uploads. Shapes are documented in
/// [`crate::abi`].
#[derive(Clone, Copy, Debug)]
pub struct GpuView<'a> {
    pub blas_nodes: &'a [Node4],
    pub tris: &'a [GpuTri],
    pub attrs: &'a [[u32; 4]],
    pub tlas_nodes: &'a [Node4],
    pub instances: &'a [GpuInstance],
}

/// Meshes, this frame's instances and the packed buffers.
pub struct Scene {
    settings: Settings,
    by_key: HashMap<MeshKey, u32>,
    meshes: Vec<Option<Mesh>>,
    free_slots: Vec<u32>,
    node_alloc: Alloc,
    tri_alloc: Alloc,
    nodes: Vec<Node4>,
    tris: Vec<GpuTri>,
    attrs: Vec<[u32; 4]>,
    frame: u64,
    pending: Vec<(u32, Affine, u8, u32)>,
    tlas: Bvh4,
    instances: Vec<GpuInstance>,
    stats: FrameStats,
}

impl Scene {
    #[must_use]
    pub fn new(settings: Settings) -> Self {
        Self {
            settings,
            by_key: HashMap::new(),
            meshes: Vec::new(),
            free_slots: Vec::new(),
            node_alloc: Alloc::default(),
            tri_alloc: Alloc::default(),
            nodes: Vec::new(),
            tris: Vec::new(),
            attrs: Vec::new(),
            frame: 0,
            pending: Vec::new(),
            tlas: Bvh4::default(),
            instances: Vec::new(),
            stats: FrameStats::default(),
        }
    }

    /// Starts collecting a frame's instances.
    pub fn begin_frame(&mut self) {
        self.frame += 1;
        self.pending.clear();
        self.stats = FrameStats::default();
    }

    /// The mesh under `key`, if the scene has it.
    #[must_use]
    pub fn find(&self, key: MeshKey) -> Option<MeshId> {
        self.by_key.get(&key).map(|&i| MeshId(i))
    }

    /// The mesh under `key`, built from `data` the first time.
    pub fn mesh<'a>(
        &mut self,
        key: MeshKey,
        kind: MeshKind,
        flags: MeshFlags,
        data: impl FnOnce() -> MeshData<'a>,
    ) -> MeshId {
        if let Some(id) = self.find(key) {
            return id;
        }
        let p = prepare(&data(), kind, flags);
        self.insert(key, p)
    }

    /// Adds a mesh built by [`prepare`] (replacing any under the same key).
    pub fn insert(&mut self, key: MeshKey, p: Prepared) -> MeshId {
        let reuse = self.by_key.remove(&key);
        if let Some(old) = reuse {
            self.drop_mesh(old);
        }
        self.stats.triangles_built += p.attrs.len() as u64;
        let nodes = self.node_alloc.alloc(p.bvh.nodes.len() as u32);
        put(&mut self.nodes, self.node_alloc.len, &nodes, &p.bvh.nodes);
        let tris = self.tri_alloc.alloc(p.attrs.len() as u32);
        let mut t = p.tris.clone();
        t.resize(p.attrs.len(), GpuTri::default());
        put(&mut self.tris, self.tri_alloc.len, &tris, &t);
        put(&mut self.attrs, self.tri_alloc.len, &tris, &p.attrs);
        let m = Mesh {
            key,
            p,
            nodes,
            tris,
            refits: 0,
            last_used: self.frame,
        };
        let slot = if let Some(s) = self.free_slots.pop() {
            self.meshes[s as usize] = Some(m);
            s
        } else {
            self.meshes.push(Some(m));
            (self.meshes.len() - 1) as u32
        };
        self.by_key.insert(key, slot);
        MeshId(slot)
    }

    fn drop_mesh(&mut self, slot: u32) {
        if let Some(m) = self.meshes[slot as usize].take() {
            self.node_alloc.release(m.nodes);
            self.tri_alloc.release(m.tris);
            self.free_slots.push(slot);
        }
    }

    /// New object-space positions for a deforming mesh (same count and topology as when it
    /// was added). Refits, or rebuilds when the refit policy says the tree has degraded.
    pub fn update_positions(&mut self, id: MeshId, positions: &[V3]) {
        let policy = self.settings.refit;
        let Some(m) = self.meshes.get_mut(id.0 as usize).and_then(Option::as_mut) else {
            return;
        };
        if m.p.kind != MeshKind::Deforming {
            return;
        }
        let corners: Vec<[V3; 3]> = m.p.indices.iter().map(|&i| gather(positions, i)).collect();
        let boxes: Vec<Aabb> = corners.iter().map(tri_box).collect();
        m.p.bvh.refit(&boxes);
        m.refits += 1;
        let degraded = m.p.bvh.sah_cost() > m.p.build_cost * policy.max_cost_ratio
            || (policy.rebuild_every != 0 && m.refits >= policy.rebuild_every);
        if degraded {
            m.p.bvh = bvh::build(&boxes, BuildParams::TRIANGLES);
            m.p.build_cost = m.p.bvh.sah_cost();
            m.refits = 0;
            self.stats.rebuilds += 1;
        } else {
            self.stats.refits += 1;
        }
        pack_tris(&m.p.bvh, &corners, &mut m.p.tris);
        if m.p.bvh.nodes.len() as u32 == m.nodes.end - m.nodes.start {
            self.node_alloc.dirty.push(m.nodes.clone());
        } else {
            // A rebuild changed the node count: move the nodes.
            self.node_alloc.release(m.nodes.clone());
            m.nodes = self.node_alloc.alloc(m.p.bvh.nodes.len() as u32);
        }
        self.tri_alloc.dirty.push(m.tris.clone());
        put(
            &mut self.nodes,
            self.node_alloc.len,
            &m.nodes,
            &m.p.bvh.nodes,
        );
        // Triangles dropped as degenerate before may be back: clear the slots' tail.
        let mut t = m.p.tris.clone();
        t.resize(m.p.attrs.len(), GpuTri::default());
        put(&mut self.tris, self.tri_alloc.len, &m.tris, &t);
    }

    /// Adds an instance of `mesh` for this frame. `user` comes back on hits.
    pub fn add_instance(&mut self, mesh: MeshId, object_to_world: Affine, mask: u8, user: u32) {
        self.pending.push((mesh.0, object_to_world, mask, user));
    }

    /// Builds this frame's top level and evicts unused meshes.
    pub fn end_frame(&mut self) -> FrameStats {
        let mut boxes = Vec::with_capacity(self.pending.len());
        let mut insts = Vec::with_capacity(self.pending.len());
        for &(slot, xf, mask, user) in &self.pending {
            let Some(m) = self.meshes.get_mut(slot as usize).and_then(Option::as_mut) else {
                continue;
            };
            let Some(inv) = xf.inverse() else { continue };
            m.last_used = self.frame;
            let mut flags = u32::from(mask);
            if m.p.flags.alpha_tested {
                flags |= INST_ALPHA_TESTED;
            }
            if m.p.flags.double_sided {
                flags |= INST_DOUBLE_SIDED;
            }
            boxes.push(xf.aabb(&m.p.bvh.bounds));
            insts.push(GpuInstance::new(
                &inv,
                m.nodes.start,
                m.tris.start,
                flags,
                user,
            ));
        }
        self.tlas = bvh::build(&boxes, BuildParams::INSTANCES);
        // Instances in leaf order, so a leaf's range indexes them directly.
        self.instances.clear();
        self.instances
            .extend(self.tlas.order.iter().map(|&i| insts[i as usize]));
        self.stats.instances = self.instances.len() as u32;
        self.stats.tlas_nodes = self.tlas.nodes.len() as u32;

        if self.settings.evict_after != 0 {
            let horizon = self
                .frame
                .saturating_sub(u64::from(self.settings.evict_after));
            let stale: Vec<u32> = (0..self.meshes.len() as u32)
                .filter(|&i| {
                    self.meshes[i as usize]
                        .as_ref()
                        .is_some_and(|m| m.last_used < horizon)
                })
                .collect();
            for s in stale {
                if let Some(m) = &self.meshes[s as usize] {
                    self.by_key.remove(&m.key);
                }
                self.drop_mesh(s);
                self.stats.evicted += 1;
            }
        }
        self.stats.meshes = (self.meshes.len() - self.free_slots.len()) as u32;
        self.stats
    }

    /// The packed buffers.
    #[must_use]
    pub fn gpu(&self) -> GpuView<'_> {
        GpuView {
            blas_nodes: &self.nodes,
            tris: &self.tris,
            attrs: &self.attrs,
            tlas_nodes: &self.tlas.nodes,
            instances: &self.instances,
        }
    }

    /// The bottom-level ranges written since the last call (the top level and the instances
    /// are new every frame).
    pub fn take_dirty(&mut self) -> Dirty {
        Dirty {
            nodes: std::mem::take(&mut self.node_alloc.dirty),
            tris: std::mem::take(&mut self.tri_alloc.dirty),
            nodes_len: self.node_alloc.len,
            tris_len: self.tri_alloc.len,
        }
    }

    /// This frame's top level.
    #[must_use]
    pub const fn tlas(&self) -> &Bvh4 {
        &self.tlas
    }

    /// Live nodes and triangle slots, against the buffers' lengths (fragmentation).
    #[must_use]
    pub fn occupancy(&self) -> (u32, u32, u32, u32) {
        (
            self.node_alloc.used(),
            self.node_alloc.len,
            self.tri_alloc.used(),
            self.tri_alloc.len,
        )
    }

    /// Bytes the packed buffers hold.
    #[must_use]
    pub const fn gpu_bytes(&self) -> usize {
        size_of_val(self.nodes.as_slice())
            + size_of_val(self.tris.as_slice())
            + size_of_val(self.attrs.as_slice())
            + size_of_val(self.tlas.nodes.as_slice())
            + size_of_val(self.instances.as_slice())
    }
}

/// Plain-data views as bytes (the GPU element types have no padding or pointers).
const fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: T is one of the core's #[repr(C)] GPU types (f32 and u32 fields only, sizes
    // asserted), so every byte is initialised; the slice covers exactly `v`.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), size_of_val(v)) }
}

impl GpuView<'_> {
    /// Bytes of the five software-backend buffers, in binding order.
    #[must_use]
    pub const fn sizes(&self) -> [usize; 5] {
        [
            size_of_val(self.blas_nodes),
            size_of_val(self.tris),
            size_of_val(self.attrs),
            size_of_val(self.tlas_nodes),
            size_of_val(self.instances),
        ]
    }

    /// Copies what changed into a backend's mapped buffers (binding order): the dirty
    /// bottom-level ranges, and the top level and instances whole (they are new every frame).
    /// `full` copies everything (after the buffers were reallocated). Returns the bytes copied.
    /// Each destination must hold at least [`GpuView::sizes`] bytes.
    pub fn copy_into(&self, dirty: &Dirty, full: bool, dst: &mut [&mut [u8]; 5]) -> usize {
        let srcs: [&[u8]; 5] = [
            as_bytes(self.blas_nodes),
            as_bytes(self.tris),
            as_bytes(self.attrs),
            as_bytes(self.tlas_nodes),
            as_bytes(self.instances),
        ];
        let elem = [size_of::<Node4>(), size_of::<GpuTri>(), 16];
        let mut copied = 0;
        for b in 0..5 {
            let src = srcs[b];
            let d = &mut *dst[b];
            if full || b >= 3 {
                let n = src.len().min(d.len());
                d[..n].copy_from_slice(&src[..n]);
                copied += n;
                continue;
            }
            let ranges = if b == 0 { &dirty.nodes } else { &dirty.tris };
            for r in ranges {
                let s = (r.start as usize * elem[b]).min(src.len());
                let e = (r.end as usize * elem[b]).min(src.len()).min(d.len());
                if s < e {
                    d[s..e].copy_from_slice(&src[s..e]);
                    copied += e - s;
                }
            }
        }
        copied
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Affine;

    #[test]
    fn dirty_copies_reproduce_the_packed_buffers() {
        let quad: [V3; 4] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let idx = [0u32, 1, 2, 0, 2, 3];
        let mut s = Scene::new(Settings::default());
        let mut gpu: [Vec<u8>; 5] = Default::default();
        for f in 0..4u64 {
            s.begin_frame();
            let m = s.mesh(f % 2, MeshKind::Deforming, MeshFlags::default(), || {
                MeshData {
                    positions: &quad,
                    indices: Some(&idx),
                    uvs: None,
                    materials: Materials::One(3),
                }
            });
            let moved: Vec<V3> = quad.iter().map(|p| [p[0], p[1], f as f32]).collect();
            s.update_positions(m, &moved);
            s.add_instance(m, Affine::translation([f as f32, 0.0, 0.0]), 1, 0);
            s.end_frame();
            let dirty = s.take_dirty();
            let v = s.gpu();
            let sizes = v.sizes();
            let grown = (0..5).any(|b| gpu[b].len() < sizes[b]);
            for b in 0..5 {
                gpu[b].resize(sizes[b].max(gpu[b].len()), 0);
            }
            let [a, b, c, d, e] = &mut gpu;
            v.copy_into(&dirty, grown, &mut [a, b, c, d, e]);
            let want = [
                as_bytes(v.blas_nodes),
                as_bytes(v.tris),
                as_bytes(v.attrs),
                as_bytes(v.tlas_nodes),
                as_bytes(v.instances),
            ];
            for b in 0..5 {
                assert_eq!(&gpu[b][..want[b].len()], want[b], "buffer {b} frame {f}");
            }
        }
    }
}
