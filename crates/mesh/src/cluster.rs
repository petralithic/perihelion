//! Cluster LOD hierarchies: the offline half of virtualized geometry.
//!
//! [`build`] (feature `build`, offline tools only) clusters a static mesh and builds its LOD DAG
//! with meshoptimizer's clusterlod: [`Cluster`]s of at most 124 triangles and 64 vertices, each
//! with a culling sphere and normal cone, and two LOD spheres with errors: its own (from the
//! finer group it was simplified from, zero at the base level) and its group's simplified one
//! (`f32::MAX` at the root). Simplification is regular only, weighted by normals and texture
//! coordinates, so split vertices (UV seams, hard edges) stay seams.
//!
//! A view draws the cut [`Clustered::select`] gives: the clusters whose own error projects to at
//! most the threshold and whose group's projects over it. Errors grow toward the root and group
//! borders are locked, so every cut covers the surface exactly once, without cracks.
//! [`Clustered::proxy`] is one cut at about the original triangle count, for ray tracing.
//!
//! The vertices stay in the game's layout ([`Mesh`]), shared by every level.

use crate::Mesh;

/// A cluster as the cull pass reads it: 80 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cluster {
    /// Culling sphere.
    pub center: [f32; 3],
    pub radius: f32,
    /// Normal cone: axis, and the cutoff (back-facing when `dot(view, axis) >= cutoff`).
    pub cone: [f32; 4],
    /// Its own LOD sphere and error (the finer group it was simplified from; error 0 for the
    /// base level).
    pub lod_center: [f32; 3],
    pub lod_radius: f32,
    pub lod_error: f32,
    /// Its group's simplified error (`f32::MAX` at the root).
    pub parent_error: f32,
    /// Its triangles: `indices[3 * first .. 3 * (first + count)]`.
    pub first: u32,
    pub count: u32,
    /// Its group's simplified LOD sphere.
    pub parent_center: [f32; 3],
    pub parent_radius: f32,
}

// SAFETY: `repr(C)`, only f32 and u32 fields, 80 bytes with no padding.
unsafe impl bytemuck::Zeroable for Cluster {}
// SAFETY: as above; every bit pattern is a valid f32 or u32.
unsafe impl bytemuck::Pod for Cluster {}

/// A static mesh with its cluster hierarchy.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Clustered {
    /// The dense vertices, in the game's layout, and its base triangles.
    pub mesh: Mesh,
    /// Every cluster's triangles, in the mesh's vertex numbering.
    pub indices: Vec<u32>,
    pub clusters: Vec<Cluster>,
    /// The clusters of the ray-tracing cut.
    pub proxy: Vec<u32>,
}

/// The file magic of [`Clustered::to_bytes`].
pub const MAGIC: &[u8; 8] = b"PHCLUST1";

impl Clustered {
    /// The cut for one view: the clusters whose own error projects (by `projected`, from a
    /// sphere's center, radius and error) to at most `tau` and whose group's projects over it.
    pub fn select(&self, projected: impl Fn([f32; 3], f32, f32) -> f32, tau: f32) -> Vec<u32> {
        (0..self.clusters.len() as u32)
            .filter(|&i| {
                let c = &self.clusters[i as usize];
                let parent = if c.parent_error >= f32::MAX {
                    f32::MAX
                } else {
                    projected(c.parent_center, c.parent_radius, c.parent_error)
                };
                parent > tau && projected(c.lod_center, c.lod_radius, c.lod_error) <= tau
            })
            .collect()
    }

    /// The same hierarchy over another layout of the same surface (`to`: a depth or shadow
    /// pass's version, with exactly the same points): each vertex maps to `to`'s vertex at the
    /// same position whose shared attribute registers are equal, else any at that position, so
    /// every pass draws the same cut, depth for depth. `None` when a position has no match.
    #[must_use]
    pub fn remap(&self, to: &Mesh) -> Option<Self> {
        let (fs, ts) = (self.mesh.semantics(), to.semantics());
        let bits = |p: [f32; 4]| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
        let mut at: std::collections::HashMap<[u32; 3], Vec<u32>> =
            std::collections::HashMap::new();
        for v in 0..to.vertex_count() {
            at.entry(bits(to.get(v, ts.position)))
                .or_default()
                .push(v as u32);
        }
        let shared: Vec<(usize, usize)> = self
            .mesh
            .attrs
            .iter()
            .enumerate()
            .filter_map(|(i, &a)| Some((i, to.slot(a)?)))
            .collect();
        let map: Vec<u32> = (0..self.mesh.vertex_count())
            .map(|v| {
                let cands = at.get(&bits(self.mesh.get(v, fs.position)))?;
                let same = |&&c: &&u32| {
                    shared.iter().all(|&(i, j)| {
                        self.mesh.get(v, i).map(f32::to_bits)
                            == to.get(c as usize, j).map(f32::to_bits)
                    })
                };
                cands.iter().find(same).or_else(|| cands.first()).copied()
            })
            .collect::<Option<_>>()?;
        Some(Self {
            mesh: to.clone(),
            indices: self.indices.iter().map(|&i| map[i as usize]).collect(),
            clusters: self.clusters.clone(),
            proxy: self.proxy.clone(),
        })
    }

    /// Triangles in a cut.
    #[must_use]
    pub fn triangles(&self, cut: &[u32]) -> usize {
        cut.iter()
            .map(|&i| self.clusters[i as usize].count as usize)
            .sum()
    }

    /// The pack file: [`MAGIC`], then little-endian u32 counts and arrays: attribute registers
    /// (one byte each), vertex count, vertex floats, base indices, cluster indices, clusters,
    /// proxy cluster ids.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        let mut put = |n: usize, bytes: &[u8]| {
            out.extend_from_slice(&(n as u32).to_le_bytes());
            out.extend_from_slice(bytes);
        };
        put(self.mesh.attrs.len(), &self.mesh.attrs);
        put(
            self.mesh.vertex_count(),
            bytemuck::cast_slice(&self.mesh.verts),
        );
        put(
            self.mesh.indices.len(),
            bytemuck::cast_slice(&self.mesh.indices),
        );
        put(self.indices.len(), bytemuck::cast_slice(&self.indices));
        put(self.clusters.len(), bytemuck::cast_slice(&self.clusters));
        put(self.proxy.len(), bytemuck::cast_slice(&self.proxy));
        out
    }

    /// [`Clustered::to_bytes`] read back; `None` when it isn't one or is cut short.
    #[must_use]
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        let mut r = b.strip_prefix(MAGIC)?;
        let mut take = |each: usize| -> Option<(usize, &[u8])> {
            let (n, rest) = r.split_first_chunk::<4>()?;
            let n = u32::from_le_bytes(*n) as usize;
            let (data, rest) = rest.split_at_checked(n.checked_mul(each)?)?;
            r = rest;
            Some((n, data))
        };
        let (na, attrs) = take(1)?;
        if na == 0 {
            return None;
        }
        let (_, verts) = take(na.checked_mul(16)?)?;
        let (_, base) = take(4)?;
        let (_, indices) = take(4)?;
        let (_, clusters) = take(size_of::<Cluster>())?;
        let (_, proxy) = take(4)?;
        let floats = |d: &[u8]| -> Vec<[f32; 4]> { copy_out(d) };
        let words = |d: &[u8]| -> Vec<u32> { copy_out(d) };
        let out = Self {
            mesh: Mesh {
                attrs: attrs.to_vec(),
                verts: floats(verts),
                indices: words(base),
            },
            indices: words(indices),
            clusters: copy_out(clusters),
            proxy: words(proxy),
        };
        let nv = out.mesh.vertex_count() as u32;
        let ok = out.indices.iter().chain(&out.mesh.indices).all(|&i| i < nv)
            && out
                .clusters
                .iter()
                .all(|c| (u64::from(c.first) + u64::from(c.count)) * 3 <= out.indices.len() as u64)
            && out.proxy.iter().all(|&i| (i as usize) < out.clusters.len());
        ok.then_some(out)
    }
}

/// `d` (any alignment) copied out as `T`s.
fn copy_out<T: bytemuck::Pod>(d: &[u8]) -> Vec<T> {
    let n = d.len() / size_of::<T>();
    let mut out = vec![T::zeroed(); n];
    bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(&d[..n * size_of::<T>()]);
    out
}

/// A cluster as clusterlod gives it.
#[cfg(feature = "build")]
struct Raw {
    group: usize,
    refined: i32,
    center: [f32; 3],
    radius: f32,
    indices: Vec<u32>,
}

/// Builds the cluster hierarchy of a static mesh (offline: meshoptimizer's clusterlod), and a
/// ray-tracing proxy cut of at most about `proxy_triangles` triangles.
#[cfg(feature = "build")]
#[must_use]
pub fn build(m: &Mesh, proxy_triangles: usize) -> Clustered {
    use meshopt::{ClodCluster, ClodGroup, ClodMesh, VertexDataAdapter};

    let sem = m.semantics();
    let stride = 16 * m.attrs.len();
    let Ok(adapter) = VertexDataAdapter::new(m.vertex_bytes(), stride, 16 * sem.position) else {
        return Clustered {
            mesh: m.clone(),
            ..Clustered::default()
        };
    };
    // Normals and texture coordinates guide the simplification, so the coarse levels keep
    // the shading and the texture's placement.
    let mut weights = Vec::new();
    let mut attr_slots = Vec::new();
    if let Some(s) = sem.normal {
        attr_slots.push((s, 3));
        weights.extend([0.5f32; 3]);
    }
    if let Some(s) = sem.texcoord {
        attr_slots.push((s, 2));
        weights.extend([1.0f32; 2]);
    }
    let per = weights.len();
    let attributes: Vec<f32> = (0..m.vertex_count())
        .flat_map(|v| {
            attr_slots
                .iter()
                .flat_map(move |&(s, k)| m.get(v, s).into_iter().take(k))
        })
        .collect();
    let mut mesh = ClodMesh::new(&m.indices, &adapter);
    mesh.vertex_attributes = &attributes;
    mesh.vertex_attributes_stride = 4 * per;
    mesh.attribute_weights = &weights;
    let mut config = meshopt::clod_default_config(124);
    config.max_vertices = 64;
    // Regular simplification only: split vertices (UV seams, hard edges) stay seams, and no
    // sloppy pass moves a seam's two sides apart.
    config.simplify_permissive = false;
    config.simplify_fallback_permissive = false;
    config.simplify_fallback_sloppy = false;

    let mut groups: Vec<ClodGroup> = Vec::new();
    let mut raw: Vec<Raw> = Vec::new();
    meshopt::clod_build(config, &mesh, |g: ClodGroup, cs: &[ClodCluster<'_>]| {
        let id = groups.len();
        groups.push(g);
        for c in cs {
            raw.push(Raw {
                group: id,
                refined: c.refined,
                center: c.bounds.center,
                radius: c.bounds.radius,
                indices: c.indices.to_vec(),
            });
        }
        id as i32
    });
    let mut indices = Vec::new();
    let clusters: Vec<Cluster> = raw
        .iter()
        .map(|r| {
            let b = meshopt::compute_cluster_bounds(&r.indices, &adapter);
            let own = usize::try_from(r.refined)
                .ok()
                .map(|g| groups[g].simplified);
            let parent = groups[r.group].simplified;
            let first = (indices.len() / 3) as u32;
            indices.extend_from_slice(&r.indices);
            Cluster {
                center: b.center,
                radius: b.radius,
                cone: [
                    b.cone_axis[0],
                    b.cone_axis[1],
                    b.cone_axis[2],
                    b.cone_cutoff,
                ],
                lod_center: own.map_or(r.center, |s| s.center),
                lod_radius: own.map_or(r.radius, |s| s.radius),
                lod_error: own.map_or(0.0, |s| s.error),
                parent_error: parent.error,
                first,
                count: (r.indices.len() / 3) as u32,
                parent_center: parent.center,
                parent_radius: parent.radius,
            }
        })
        .collect();
    let mut out = Clustered {
        mesh: m.clone(),
        indices,
        clusters,
        proxy: Vec::new(),
    };
    out.proxy = proxy_cut(&out, proxy_triangles);
    out
}

/// The cut at the smallest object-space error whose triangles fit `target` (the root when
/// none does).
#[cfg(feature = "build")]
fn proxy_cut(d: &Clustered, target: usize) -> Vec<u32> {
    let by_error = |tau: f32| d.select(|_, _, e| e, tau);
    let top = d
        .clusters
        .iter()
        .map(|c| c.lod_error)
        .fold(0.0f32, f32::max);
    if d.triangles(&by_error(0.0)) <= target {
        return by_error(0.0);
    }
    let (mut lo, mut hi) = (0.0f32, top);
    for _ in 0..40 {
        let mid = f32::midpoint(lo, hi);
        if d.triangles(&by_error(mid)) <= target {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    by_error(hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Mesh;

    /// A `size` x `size` grid over [0, 1]², z a gentle bump, normals +z, texture coordinates
    /// the xy (registers 0, 2, 8), with its left column of quads given its own texture copy of
    /// the seam vertices (a UV seam down x = 1/size).
    fn grid(size: u32, bump: f32) -> Mesh {
        let mut verts = Vec::new();
        let row = size + 1;
        let at = |x: u32, y: u32| {
            let (fx, fy) = (x as f32 / size as f32, y as f32 / size as f32);
            [fx, fy, bump * (fx * 3.0).sin() * (fy * 3.0).cos(), 1.0]
        };
        for y in 0..=size {
            for x in 0..=size {
                let p = at(x, y);
                verts.extend([p, [0.0, 0.0, 1.0, 0.0], [p[0], p[1], 0.0, 1.0]]);
            }
        }
        // The seam copies: column 1 again, with u shifted.
        let seam0 = row * row;
        for y in 0..=size {
            let p = at(1, y);
            verts.extend([p, [0.0, 0.0, 1.0, 0.0], [p[0] + 0.5, p[1], 0.0, 1.0]]);
        }
        let mut indices = Vec::new();
        for y in 0..size {
            for x in 0..size {
                let i = y * row + x;
                let (a, b, c, d) = (i, i + 1, i + row + 1, i + row);
                let (b, c) = if x == 0 {
                    (seam0 + y, seam0 + y + 1)
                } else {
                    (b, c)
                };
                indices.extend([a, b, c, a, c, d]);
            }
        }
        Mesh {
            attrs: vec![0, 2, 8],
            verts,
            indices,
        }
    }

    #[test]
    fn a_position_only_layout_takes_the_same_cut() {
        let m = grid(2, 0.1);
        let d = Clustered {
            indices: m.indices.clone(),
            clusters: vec![Cluster {
                count: (m.indices.len() / 3) as u32,
                parent_error: f32::MAX,
                ..Cluster::default()
            }],
            proxy: vec![0],
            mesh: m.clone(),
        };
        // Positions only, one vertex a point, in reverse order.
        let mut pts: Vec<[f32; 4]> = Vec::new();
        for v in (0..m.vertex_count()).rev() {
            let p = m.get(v, 0);
            if !pts.contains(&p) {
                pts.push(p);
            }
        }
        let depth = Mesh {
            attrs: vec![0],
            indices: Vec::new(),
            verts: pts,
        };
        let r = d.remap(&depth).unwrap();
        for (a, b) in d.indices.iter().zip(&r.indices) {
            assert_eq!(m.get(*a as usize, 0), depth.get(*b as usize, 0));
        }
        let other = Mesh {
            attrs: vec![0],
            indices: Vec::new(),
            verts: vec![[9.0; 4]],
        };
        assert!(d.remap(&other).is_none());
    }

    #[test]
    fn bytes_round_trip() {
        let m = grid(2, 0.0);
        let d = Clustered {
            indices: m.indices.clone(),
            clusters: vec![Cluster {
                count: (m.indices.len() / 3) as u32,
                parent_error: f32::MAX,
                ..Cluster::default()
            }],
            proxy: vec![0],
            mesh: m,
        };
        let b = d.to_bytes();
        assert_eq!(Clustered::from_bytes(&b), Some(d));
        assert_eq!(Clustered::from_bytes(&b[..b.len() - 1]), None);
    }

    #[cfg(feature = "build")]
    mod hierarchy {
        use super::*;

        /// Each triangle's area projected on the xy plane: a cut of a height field covers the
        /// unit square exactly once.
        fn xy_area(d: &Clustered, cut: &[u32]) -> f64 {
            cut.iter()
                .flat_map(|&c| {
                    let c = d.clusters[c as usize];
                    d.indices[3 * c.first as usize..3 * (c.first + c.count) as usize]
                        .as_chunks::<3>()
                        .0
                        .to_vec()
                })
                .map(|t| {
                    let [a, b, c] = t.map(|v| d.mesh.get(v as usize, 0));
                    0.5 * f64::from(
                        (b[0] - a[0]).mul_add(c[1] - a[1], -((c[0] - a[0]) * (b[1] - a[1]))),
                    )
                    .abs()
                })
                .sum()
        }

        #[test]
        fn every_cut_covers_the_surface_once() {
            let m = grid(64, 0.1);
            let d = build(&m, m.triangle_count() / 8);
            assert!(d.clusters.len() > 32);
            for c in &d.clusters {
                assert!(c.count <= 124);
                assert!(
                    c.parent_error >= c.lod_error,
                    "error shrinks toward the root"
                );
            }
            let base = d.select(|_, _, e| e, 0.0);
            assert_eq!(d.triangles(&base), m.triangle_count());
            let eye = [0.5f32, -0.5, 0.4];
            let projected = |c: [f32; 3], r: f32, e: f32| {
                let dist = (0..3).map(|i| (c[i] - eye[i]).powi(2)).sum::<f32>().sqrt();
                e / (dist - r).max(1e-3)
            };
            let mut counts = Vec::new();
            for tau in [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, f32::MAX / 2.0] {
                let cut = d.select(projected, tau);
                let area = xy_area(&d, &cut);
                assert!((area - 1.0).abs() < 1e-4, "tau {tau}: area {area}");
                counts.push(d.triangles(&cut));
            }
            assert!(counts.windows(2).all(|w| w[0] >= w[1]));
            assert!(counts.last() < counts.first());
            assert!(d.triangles(&d.proxy) <= m.triangle_count() / 8);
            assert!((xy_area(&d, &d.proxy) - 1.0).abs() < 1e-4);
            assert_eq!(Clustered::from_bytes(&d.to_bytes()), Some(d));
        }
    }
}
