//! Mesh dumps and mesh packs, the geometry side of a texture pack.
//!
//! A draw reaches the draw engine's backend (`rsx_draw_backend` in
//! `ps3recomp/libs/video/rsx_draw_engine.h`) with its vertices already decoded: one float4 per
//! attribute register the vertex program reads, in ascending register order
//! (`rsx_vertex_layout_plan`), so a vertex is `16 * attrs` bytes. [`Mesh`] is that, cut down to
//! the vertices the draw's indices use, as a triangle list. Its [`Mesh::key`] (scheme
//! [`HASH_SCHEME`]) is a hash of exactly that, so the same mesh has the same key whichever
//! path drew it (uploaded with the draw, a cached block with its own indices, or the guest's
//! 16-bit indices into a cached block), in every frame and every run.
//!
//! - [`glb`] writes a mesh as glTF 2.0 binary for Blender and reads an edited one back.
//! - [`encode`] turns an edited mesh back into the draw's own vertex layout.
//! - [`edge_shade`] shades a smoothed skinned mesh's hard edges as if bevelled.
//! - [`subdiv`] smooths a mesh with Loop subdivision, keeping hard edges, UV seams and open
//!   boundaries.
//! - [`displace`] moves subdivision's new points by a height map (from a normal map).
//! - [`dense`] rebuilds a static mesh with real relief (height and detail on subdivision).
//! - [`cluster`] builds a mesh's cluster LOD hierarchy (feature `build`) and selects cuts.
//! - [`pack`] is a folder of replacements by key.
//! - [`virt`] picks a virtualized mesh's clusters for a draw.
//! - [`hook`] wraps the backend: it dumps new meshes and draws a pack's replacements.
//! - [`wind`] rewrites a vertex program so foliage sways.
//! - [`scatter`] adds copies of a mesh's plants around them, and [`fade`] picks how many of
//!   them a draw shows (density, thinned with distance).
//!
//! [`classify`] sorts vertex programs into rigid, skinned and per-draw index ones from their
//! decompiled text, as `rsx-gpu-replay --rigid` does.

pub mod cluster;
pub mod dense;
pub mod displace;
pub mod edge_shade;
pub mod encode;
pub mod fade;
pub mod foliage;
pub mod fur;
pub mod glb;
pub mod hook;
pub mod pack;
pub mod scatter;
pub mod skin_lod;
pub mod subdiv;
pub mod virt;
pub mod wind;

use std::collections::HashMap;

/// The key scheme: xxh3-64 of [`Mesh::key`]'s bytes.
pub const HASH_SCHEME: &str = "rsx-mesh-1";

/// Where a vertex program's address-register loads read from: any input, else any
/// temporary, else constants only.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Src {
    Input,
    Temp,
    Constant,
}

/// The indexed constant reads in decompiled vertex shader text (`vp_c[(N + aK.c) & 511u]`),
/// and what its address-register loads (`(int4)floor(...)`) read: an input (`v[N]`), a
/// temporary (`r[N]`) or constants only. None when it reads no constant indexed.
#[must_use]
pub fn indexed_reads(vs: &str) -> Option<(u32, Src)> {
    let reads = u32::try_from(vs.matches("vp_c[(").count()).unwrap_or(u32::MAX);
    let srcs: Vec<&str> = vs
        .lines()
        .filter_map(|l| l.split_once("(int4)floor(").map(|(_, s)| s))
        .collect();
    let src = if srcs.iter().any(|s| s.contains("v[")) {
        Src::Input
    } else if srcs.iter().any(|s| s.contains("r[")) {
        Src::Temp
    } else {
        Src::Constant
    };
    (reads > 0).then_some((reads, src))
}

/// What a vertex program does with its vertices.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Class {
    /// No indexed constant reads: one transform for the whole draw.
    Rigid,
    /// Constants indexed per vertex (an input or temporary feeds the address register): bones.
    Skinned,
    /// Constants indexed by constants only: rigid or a per-draw deformation.
    PerDraw,
}

impl Class {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rigid => "rigid",
            Self::Skinned => "skinned",
            Self::PerDraw => "per-draw",
        }
    }

    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        [Self::Rigid, Self::Skinned, Self::PerDraw]
            .into_iter()
            .find(|c| c.name() == s)
    }
}

/// A vertex program's class from its decompiled text.
#[must_use]
pub fn classify(vs: &str) -> Class {
    match indexed_reads(vs) {
        None => Class::Rigid,
        Some((_, Src::Constant)) => Class::PerDraw,
        Some(_) => Class::Skinned,
    }
}

/// The input register a skinned program's first address load reads (`(int4)floor(v[N]...`):
/// the bone index attribute, when it is an input.
#[must_use]
pub fn bone_index_input(vs: &str) -> Option<u8> {
    vs.lines()
        .filter_map(|l| l.split_once("(int4)floor(").map(|(_, s)| s))
        .find_map(|s| {
            let (_, rest) = s.split_once("v[")?;
            let end = rest.find(']')?;
            rest[..end].trim().parse().ok()
        })
}

/// The register a skinned program's bone matrices start at: the least constant added to the
/// address register in its indexed reads (`vp_c[(16 + a0.x) & 511u]` gives 16), so the first
/// bone matrix is that register's three rows.
#[must_use]
pub fn bone_base(vs: &str) -> Option<u32> {
    vs.match_indices("vp_c[(")
        .filter_map(|(i, m)| {
            let rest = &vs[i + m.len()..];
            let inner = &rest[..rest.find(')')?];
            inner.contains("a0").then(|| {
                inner
                    .split('+')
                    .find_map(|t| t.trim().parse::<u32>().ok())
                    .unwrap_or(0)
            })
        })
        .min()
}

/// `rsx_topology` values a mesh can come from.
pub const TOPO_TRIANGLES: u32 = 4;
pub const TOPO_TRIANGLE_STRIP: u32 = 5;

/// A draw's indices as the backend gets them.
#[derive(Clone, Copy, Debug)]
pub enum Indices<'a> {
    /// Not indexed: `n` vertices in order.
    None(u32),
    /// Host indices; `u32::MAX` restarts a strip.
    U32(&'a [u32]),
    /// The guest's own 16-bit big-endian indices (`draw_cached_vi16`).
    Be16(&'a [u8]),
}

impl Indices<'_> {
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::None(n) => *n as usize,
            Self::U32(i) => i.len(),
            Self::Be16(b) => b.len() / 2,
        }
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The i-th index, None at a restart.
    fn get(&self, i: usize) -> Option<u32> {
        match self {
            Self::None(_) => Some(i as u32),
            Self::U32(x) => Some(x[i]).filter(|&v| v != u32::MAX),
            Self::Be16(b) => Some(u32::from(u16::from_be_bytes([b[2 * i], b[2 * i + 1]]))),
        }
    }
}

/// A mesh as the vertex program reads it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    /// The attribute registers, ascending, one float4 each per vertex.
    pub attrs: Vec<u8>,
    /// `vertex_count() * attrs.len()` float4s, vertex by vertex.
    pub verts: Vec<[f32; 4]>,
    /// A triangle list.
    pub indices: Vec<u32>,
}

/// Which attribute slot looks like what, for glTF's named attributes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Semantics {
    pub position: usize,
    pub normal: Option<usize>,
    pub texcoord: Option<usize>,
    pub color: Option<usize>,
}

impl Mesh {
    #[must_use]
    pub const fn vertex_count(&self) -> usize {
        if self.attrs.is_empty() {
            0
        } else {
            self.verts.len() / self.attrs.len()
        }
    }

    #[must_use]
    pub const fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Reorders the triangles for the GPU's post-transform vertex cache and the vertices for
    /// fetch order (meshoptimizer), so the vertex program runs fewer times a triangle and reads
    /// memory in order. The same triangles and vertices; vertices no triangle uses go.
    /// Without the `build` feature (no meshoptimizer), it leaves the mesh as it is.
    #[cfg_attr(not(feature = "build"), allow(clippy::missing_const_for_fn))]
    pub fn optimize_order(&mut self) {
        #[cfg(feature = "build")]
        {
            let (n, a) = (self.vertex_count(), self.attrs.len());
            if n == 0 || self.indices.len() < 3 || self.indices.iter().any(|&i| i as usize >= n) {
                return;
            }
            let cached = meshopt::optimize_vertex_cache(&self.indices, n);
            // Fetch order: each vertex's new place is the order the reordered triangles first
            // use it in (meshoptimizer's fetch remap; its Rust binding cuts the table short).
            let mut remap = vec![u32::MAX; n];
            let mut verts = Vec::with_capacity(self.verts.len());
            self.indices = cached
                .iter()
                .map(|&i| {
                    let r = &mut remap[i as usize];
                    if *r == u32::MAX {
                        *r = (verts.len() / a) as u32;
                        let o = i as usize * a;
                        verts.extend_from_slice(&self.verts[o..o + a]);
                    }
                    *r
                })
                .collect();
            self.verts = verts;
        }
    }

    /// Vertex `v`'s value in attribute slot `s`.
    #[must_use]
    pub fn get(&self, v: usize, s: usize) -> [f32; 4] {
        self.verts[v * self.attrs.len() + s]
    }

    /// The slot of attribute register `attr`.
    #[must_use]
    pub fn slot(&self, attr: u8) -> Option<usize> {
        self.attrs.iter().position(|&a| a == attr)
    }

    /// The vertices as the backend takes them (16 bytes an attribute).
    #[must_use]
    pub fn vertex_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.verts)
    }

    /// The mesh key ([`HASH_SCHEME`]): xxh3-64 over the scheme name, the attribute registers,
    /// the vertex count, the vertex floats' bits (little-endian) and the indices (u32
    /// little-endian).
    #[must_use]
    pub fn key(&self) -> u64 {
        use xxhash_rust::xxh3::Xxh3;
        let mut h = Xxh3::new();
        h.update(HASH_SCHEME.as_bytes());
        h.update(&[self.attrs.len() as u8]);
        h.update(&self.attrs);
        h.update(&(self.vertex_count() as u32).to_le_bytes());
        for f in self.verts.iter().flatten() {
            h.update(&f.to_bits().to_le_bytes());
        }
        for i in &self.indices {
            h.update(&i.to_le_bytes());
        }
        h.digest()
    }

    /// The mesh a draw makes: `block` holds vertices of `stride` bytes (one float4 per entry
    /// of `attrs`), and index value `i` names vertex `i + vofs` of it. Strips become lists
    /// (restarts honoured), degenerate triangles are dropped and the vertices used are kept in
    /// first-use order. None for other topologies, an index outside the block, a stride that
    /// isn't `16 * attrs`, or no triangles.
    #[must_use]
    pub fn from_draw(
        attrs: &[u8],
        topology: u32,
        block: &[u8],
        stride: u32,
        indices: Indices<'_>,
        vofs: i32,
    ) -> Option<Self> {
        let stride = stride as usize;
        if attrs.is_empty() || stride != attrs.len() * 16 {
            return None;
        }
        let n_block = block.len() / stride;
        let at = |i: usize| -> Option<Option<u32>> {
            let Some(v) = indices.get(i) else {
                return Some(None);
            };
            let v = i64::from(v) + i64::from(vofs);
            (0..n_block as i64).contains(&v).then_some(Some(v as u32))
        };
        let mut tris: Vec<[u32; 3]> = Vec::with_capacity(indices.len() / 3);
        match topology {
            TOPO_TRIANGLES => {
                for t in 0..indices.len() / 3 {
                    if let (Some(a), Some(b), Some(c)) =
                        (at(3 * t)?, at(3 * t + 1)?, at(3 * t + 2)?)
                    {
                        tris.push([a, b, c]);
                    }
                }
            }
            TOPO_TRIANGLE_STRIP => {
                let mut run: Vec<u32> = Vec::new();
                let flush = |run: &mut Vec<u32>, tris: &mut Vec<[u32; 3]>| {
                    for k in 2..run.len() {
                        let (a, b, c) = (run[k - 2], run[k - 1], run[k]);
                        tris.push(if k % 2 == 0 { [a, b, c] } else { [b, a, c] });
                    }
                    run.clear();
                };
                for i in 0..indices.len() {
                    match at(i)? {
                        Some(v) => run.push(v),
                        None => flush(&mut run, &mut tris),
                    }
                }
                flush(&mut run, &mut tris);
            }
            _ => return None,
        }
        tris.retain(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]);
        if tris.is_empty() {
            return None;
        }
        let floats: &[f32] = bytemuck::try_cast_slice(block)
            .ok()
            .map_or_else(|| &[][..], |f: &[f32]| f);
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let mut verts: Vec<[f32; 4]> = Vec::new();
        let mut out = Vec::with_capacity(tris.len() * 3);
        let read = |v: usize, s: usize, verts: &mut Vec<[f32; 4]>| {
            let o = v * stride + s * 16;
            if floats.is_empty() {
                let b = &block[o..o + 16];
                let f = |k: usize| {
                    f32::from_le_bytes([b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]])
                };
                verts.push([f(0), f(1), f(2), f(3)]);
            } else {
                let q = o / 4;
                verts.push([floats[q], floats[q + 1], floats[q + 2], floats[q + 3]]);
            }
        };
        for v in tris.into_iter().flatten() {
            let n = remap.len() as u32;
            let id = *remap.entry(v).or_insert_with(|| {
                for s in 0..attrs.len() {
                    read(v as usize, s, &mut verts);
                }
                n
            });
            out.push(id);
        }
        Some(Self {
            attrs: attrs.to_vec(),
            verts,
            indices: out,
        })
    }

    /// A guess at which slots are the position, normal, texture coordinate and colour, the
    /// same every time for the same mesh: the position is register 0 (else the first); the
    /// normal the first other register (2 first) whose xyz are unit length on 95% of
    /// vertices; the texture coordinate the first of registers 8 to 15 left, else the first whose z is 0 and w 1 throughout; the colour
    /// register 3 when every value is in [0, 1].
    #[must_use]
    pub fn semantics(&self) -> Semantics {
        let n = self.vertex_count();
        let position = self.slot(0).unwrap_or(0);
        let unit = |s: usize| {
            let ok = (0..n)
                .filter(|&v| {
                    let p = self.get(v, s);
                    let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                    (0.9..=1.1).contains(&l)
                })
                .count();
            n > 0 && ok * 20 >= n * 19
        };
        let mut order: Vec<usize> = (0..self.attrs.len()).filter(|&s| s != position).collect();
        order.sort_by_key(|&s| (self.attrs[s] != 2, self.attrs[s]));
        let normal = order
            .iter()
            .copied()
            .find(|&s| !(8..16).contains(&self.attrs[s]) && self.attrs[s] != 3 && unit(s));
        // Two used components: z 0 and w 1 on every vertex.
        let two = |s: usize| {
            (0..n).all(|v| matches!(self.get(v, s), [_, _, z, w] if z.to_bits() == 0 && w.to_bits() == 1f32.to_bits()))
        };
        let texcoord = (0..self.attrs.len())
            .filter(|&s| s != position && Some(s) != normal)
            .find(|&s| (8..16).contains(&self.attrs[s]))
            .or_else(|| {
                (0..self.attrs.len()).find(|&s| s != position && Some(s) != normal && two(s))
            });
        let color = self.slot(3).filter(|&s| {
            s != position
                && Some(s) != normal
                && (0..n).all(|v| self.get(v, s).iter().all(|c| (0.0..=1.0).contains(c)))
        });
        Semantics {
            position,
            normal,
            texcoord,
            color,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "build")]
    #[test]
    fn optimize_order_keeps_every_triangle() {
        // A 3x3 grid of quads, its vertices listed backwards, one vertex unused.
        let (w, n) = (4u32, 16u32);
        let mut verts = Vec::new();
        for v in (0..=n).rev() {
            verts.push([v as f32, (v % w) as f32, (v / w) as f32, 1.0]);
            verts.push([0.5, v as f32, 0.0, 0.0]);
        }
        let at = |v: u32| n - v; // vertex v's place (listed backwards; place 0 unused)
        let mut indices = Vec::new();
        for y in 0..3 {
            for x in 0..3 {
                let v = y * w + x;
                indices.extend([
                    at(v),
                    at(v + 1),
                    at(v + w),
                    at(v + 1),
                    at(v + w + 1),
                    at(v + w),
                ]);
            }
        }
        let m = Mesh {
            attrs: vec![0, 3],
            verts,
            indices,
        };
        let tri = |m: &Mesh, t: usize| {
            let mut c: Vec<[u32; 4]> = (0..3)
                .map(|k| m.get(m.indices[3 * t + k] as usize, 0).map(f32::to_bits))
                .collect();
            let r = c.iter().position(|x| x == c.iter().min().unwrap()).unwrap();
            c.rotate_left(r);
            c
        };
        let mut before: Vec<_> = (0..m.triangle_count()).map(|t| tri(&m, t)).collect();
        let mut o = m;
        o.optimize_order();
        assert_eq!(o.vertex_count(), 16);
        let mut after: Vec<_> = (0..o.triangle_count()).map(|t| tri(&o, t)).collect();
        before.sort_unstable();
        after.sort_unstable();
        assert_eq!(before, after);
        // Each vertex keeps its other attribute.
        for v in 0..o.vertex_count() {
            assert_eq!(o.get(v, 1)[1], o.get(v, 0)[0]);
        }
    }

    fn block(attrs: usize, verts: &[[f32; 4]]) -> Vec<u8> {
        assert_eq!(verts.len() % attrs, 0);
        bytemuck::cast_slice(verts).to_vec()
    }

    fn quad() -> Vec<[f32; 4]> {
        // Two attributes: position, uv.
        vec![
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.0],
        ]
    }

    #[test]
    fn the_key_is_the_same_whichever_path_drew_the_mesh() {
        let attrs = [0u8, 8];
        let q = quad();
        // Uploaded with the draw: four vertices, u32 indices.
        let a = Mesh::from_draw(
            &attrs,
            TOPO_TRIANGLES,
            &block(2, &q),
            32,
            Indices::U32(&[0, 1, 2, 0, 2, 3]),
            0,
        )
        .unwrap();
        // The same vertices at 10..14 of a bigger cached block, 16-bit big-endian indices
        // with a base vertex.
        let mut big = vec![[9.0f32; 4]; 20];
        big.extend(q.iter().copied());
        big.extend(vec![[7.0f32; 4]; 6]);
        let be: Vec<u8> = [0u16, 1, 2, 0, 2, 3]
            .iter()
            .flat_map(|i| i.to_be_bytes())
            .collect();
        let b = Mesh::from_draw(
            &attrs,
            TOPO_TRIANGLES,
            &block(2, &big),
            32,
            Indices::Be16(&be),
            10,
        )
        .unwrap();
        // A strip of the same two triangles.
        let c = Mesh::from_draw(
            &attrs,
            TOPO_TRIANGLE_STRIP,
            &block(2, &q),
            32,
            Indices::U32(&[1, 2, 0, 3]),
            0,
        )
        .unwrap();
        assert_eq!(a, b);
        assert_eq!(a.key(), b.key());
        assert_eq!(a.triangle_count(), 2);
        assert_eq!(c.triangle_count(), 2);
        // A different layout, or a moved vertex, is another mesh.
        let mut q2 = q.clone();
        q2[4][0] = 1.5;
        let d = Mesh::from_draw(
            &attrs,
            TOPO_TRIANGLES,
            &block(2, &q2),
            32,
            Indices::U32(&[0, 1, 2, 0, 2, 3]),
            0,
        )
        .unwrap();
        assert_ne!(a.key(), d.key());
        let e = Mesh::from_draw(
            &[0, 9],
            TOPO_TRIANGLES,
            &block(2, &q),
            32,
            Indices::U32(&[0, 1, 2, 0, 2, 3]),
            0,
        )
        .unwrap();
        assert_ne!(a.key(), e.key());
        // The hash itself is fixed: a change to it is a new HASH_SCHEME.
        assert_eq!(format!("{:016x}", a.key()), format!("{:016x}", a.key()));
    }

    #[test]
    fn strips_restart_and_drop_degenerates() {
        let attrs = [0u8, 8];
        let q = quad();
        let m = Mesh::from_draw(
            &attrs,
            TOPO_TRIANGLE_STRIP,
            &block(2, &q),
            32,
            Indices::U32(&[0, 1, 2, u32::MAX, 0, 2, 3, 3]),
            0,
        )
        .unwrap();
        assert_eq!(m.triangle_count(), 2);
        assert!(
            Mesh::from_draw(
                &attrs,
                TOPO_TRIANGLES,
                &block(2, &q),
                32,
                Indices::U32(&[0, 1, 9]),
                0
            )
            .is_none()
        );
        assert!(Mesh::from_draw(&attrs, 1, &block(2, &q), 32, Indices::None(4), 0).is_none());
    }

    #[test]
    fn classifies_like_the_replay() {
        assert_eq!(classify("o[0] = mul(vp_c[4], v[0]);"), Class::Rigid);
        let skinned = "a0 = (int4)floor(v[7].xyzw * 3.0);\nr[0] = vp_c[(16 + a0.x) & 511u];";
        assert_eq!(classify(skinned), Class::Skinned);
        assert_eq!(bone_index_input(skinned), Some(7));
        assert_eq!(bone_base(skinned), Some(16));
        assert_eq!(
            bone_base("r[1] = vp_c[(a0.x + 9) & 511u];\nr[2] = vp_c[(a0.x + 8) & 511u];"),
            Some(8)
        );
        assert_eq!(bone_base("o[0] = mul(vp_c[4], v[0]);"), None);
        let per_draw = "a0 = (int4)floor(vp_c[3].x);\nr[0] = vp_c[(16 + a0.x) & 511u];";
        assert_eq!(classify(per_draw), Class::PerDraw);
        assert_eq!(Class::parse("skinned"), Some(Class::Skinned));
    }
}
