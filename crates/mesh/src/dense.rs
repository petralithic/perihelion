//! Dense rebuilds: real relief on a static mesh, for virtualized geometry.
//!
//! [`rebuild`] keeps the game's mesh as the base (its UVs, vertex colours and outline) and adds
//! detail on top:
//! - Loop subdivision ([`subdiv`]), to about [`Rebuild::texel_edge`] texels an edge in the (4x)
//!   texture, capped by levels and triangles;
//! - every new point (and with [`Rebuild::pin`] off, every one of the game's points too) moves along its normal by the texture's height ([`Height`], authored or
//!   derived from the normal map) plus a procedural detail layer (ridged noise, strata along an
//!   axis, wear on convex edges);
//! - the move is the same for every copy of a point (UV seams and split normals don't crack),
//!   zero on open borders and half beside them (meshes still meet their neighbours), and capped
//!   at [`Rebuild::cap`] of the mesh's diagonal, so the silhouette moves by less than that;
//! - with [`Rebuild::outward`] (ground the game walks on) points only rise: stones stand up from
//!   the surface and break the ground line at grazing views, and nothing sinks below the game's
//!   collision surface;
//! - normals are recomputed from the moved surface with the base's hard edges.
//!
//! The cluster hierarchy is [`crate::cluster`]'s.
//!
//! The vertex layout is the game's ([`Mesh`]), unchanged, so the translated vertex program reads
//! a dense mesh like the original.

use std::collections::{HashMap, HashSet};

use crate::displace::Height;
use crate::{Mesh, subdiv};

/// How [`rebuild`] adds detail.
#[derive(Clone, Copy, Debug)]
pub struct Rebuild {
    /// The texture's size in texels (the 4x upscale's), for the edge target and the relief.
    pub texture: [u32; 2],
    /// Subdivide until the median edge is about this many texels long.
    pub texel_edge: f32,
    /// At most this many levels (each makes four triangles of one).
    pub max_levels: u32,
    /// And at most this many triangles.
    pub max_triangles: usize,
    /// The height map's peak, in texels of `texture` (converted to object units by the mesh's
    /// own texel size).
    pub relief: f32,
    /// The detail layer's amplitude, a fraction of the mesh's bounding diagonal.
    pub detail: f32,
    /// The largest move of any point, a fraction of the mesh's bounding diagonal.
    pub cap: f32,
    /// The strata's axis in object space; `None` takes the mesh's longest principal axis.
    pub strata_axis: Option<[f32; 3]>,
    /// Keep the game's own vertices where they are (the outline passes through them exactly).
    /// Off for ground, so relief is even rather than only between the game's vertices.
    pub pin: bool,
    /// Points only move outward: the height's lowest value is the surface, and the rest rises.
    pub outward: bool,
    /// Seed for the detail layer.
    pub seed: u64,
}

impl Default for Rebuild {
    fn default() -> Self {
        Self {
            texture: [512, 512],
            texel_edge: 4.0,
            max_levels: 4,
            max_triangles: 1 << 20,
            relief: 6.0,
            detail: 0.006,
            cap: 0.015,
            strata_axis: None,
            pin: true,
            outward: false,
            seed: 0,
        }
    }
}

/// [`rebuild`]'s result.
#[derive(Clone, Debug)]
pub struct Rebuilt {
    pub mesh: Mesh,
    /// Subdivision levels used.
    pub levels: u32,
    /// The largest move of any point, in object units.
    pub max_offset: f32,
}

type V3 = [f64; 3];

fn v3(p: [f32; 4]) -> V3 {
    [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1].mul_add(b[2], -(a[2] * b[1])),
        a[2].mul_add(b[0], -(a[0] * b[2])),
        a[0].mul_add(b[1], -(a[1] * b[0])),
    ]
}
fn len(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: V3) -> V3 {
    let l = len(a);
    if l > 0.0 { scale(a, 1.0 / l) } else { a }
}

fn median(mut xs: Vec<f64>) -> Option<f64> {
    if xs.is_empty() {
        return None;
    }
    let mid = xs.len() / 2;
    let (_, m, _) = xs.select_nth_unstable_by(mid, f64::total_cmp);
    Some(*m)
}

/// The mesh's bounding-box diagonal.
fn diagonal(m: &Mesh, pos: usize) -> f64 {
    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for v in 0..m.vertex_count() {
        let p = v3(m.get(v, pos));
        for c in 0..3 {
            lo[c] = lo[c].min(p[c]);
            hi[c] = hi[c].max(p[c]);
        }
    }
    if m.vertex_count() == 0 {
        0.0
    } else {
        len(sub(hi, lo))
    }
}

/// Each triangle edge once per triangle, as vertex pairs.
fn edges(m: &Mesh) -> impl Iterator<Item = (usize, usize)> + '_ {
    m.indices.as_chunks::<3>().0.iter().flat_map(|t| {
        [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])].map(|(a, b)| (a as usize, b as usize))
    })
}

/// The median edge length in texels of `o.texture`, and object units per texel, from the
/// mesh's texture coordinates; `None` without them.
fn texel_scale(m: &Mesh, o: &Rebuild) -> Option<(f64, f64)> {
    let sem = m.semantics();
    let ts = sem.texcoord?;
    let [tw, th] = o.texture.map(f64::from);
    let mut texels = Vec::new();
    let mut ratio = Vec::new();
    for (a, b) in edges(m) {
        let (ta, tb) = (m.get(a, ts), m.get(b, ts));
        let du = f64::from(ta[0] - tb[0]) * tw;
        let dv = f64::from(ta[1] - tb[1]) * th;
        let t = du.hypot(dv);
        let l = len(sub(v3(m.get(a, sem.position)), v3(m.get(b, sem.position))));
        if t > 0.0 && l > 0.0 {
            texels.push(t);
            ratio.push(l / t);
        }
    }
    Some((median(texels)?, median(ratio)?))
}

/// How many subdivision levels [`rebuild`] uses for `m`.
#[must_use]
pub fn levels(m: &Mesh, o: &Rebuild) -> u32 {
    let want = texel_scale(m, o).map_or(0, |(texels, _)| {
        let r = texels / f64::from(o.texel_edge.max(1e-3));
        if r <= 1.0 { 0 } else { r.log2().ceil() as u32 }
    });
    let mut l = want.min(o.max_levels);
    while l > 0
        && 1usize
            .checked_shl(2 * l)
            .map_or(usize::MAX, |s| m.triangle_count().saturating_mul(s))
            > o.max_triangles
    {
        l -= 1;
    }
    l
}

/// A 64-bit mix (splitmix64's finaliser).
const fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// A lattice value in [-1, 1].
fn lattice(i: [i64; 3], seed: u64) -> f64 {
    let h = mix(seed
        ^ mix(i[0] as u64 ^ mix(i[1] as u64 ^ mix(i[2] as u64).rotate_left(17)).rotate_left(29)));
    (h >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// Smooth value noise in [-1, 1].
fn noise(p: V3, seed: u64) -> f64 {
    let f = p.map(f64::floor);
    let t = [0, 1, 2].map(|c| {
        let x = p[c] - f[c];
        x * x * 2.0f64.mul_add(-x, 3.0)
    });
    let i = f.map(|x| x as i64);
    let mut out = 0.0;
    for corner in 0..8 {
        let o = [corner & 1, (corner >> 1) & 1, (corner >> 2) & 1];
        let w: f64 = (0..3)
            .map(|c| if o[c] == 1 { t[c] } else { 1.0 - t[c] })
            .product();
        out += w * lattice([i[0] + o[0], i[1] + o[1], i[2] + o[2]], seed);
    }
    out
}

/// Ridged multifractal noise in about [-1, 1]: sharp crests like weathered rock.
fn ridged(p: V3, seed: u64) -> f64 {
    let (mut sum, mut amp, mut total, mut q) = (0.0, 1.0, 0.0, p);
    for o in 0..4u64 {
        let r = 1.0 - noise(q, seed.wrapping_add(o)).abs();
        sum += r * r * amp;
        total += amp;
        amp *= 0.5;
        q = scale(q, 2.03);
    }
    2.0f64.mul_add(sum / total, -1.0)
}

/// The longest principal axis of points `ps` (power iteration on their covariance).
fn principal_axis(ps: &[V3]) -> V3 {
    let n = ps.len().max(1) as f64;
    let mean = scale(ps.iter().fold([0.0; 3], |a, &p| add(a, p)), 1.0 / n);
    let mut c = [[0.0f64; 3]; 3];
    for &p in ps {
        let d = sub(p, mean);
        for (i, row) in c.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                *x += d[i] * d[j];
            }
        }
    }
    let mut v = unit([1.0, 0.7, 0.3]);
    for _ in 0..32 {
        let w = [dot(c[0], v), dot(c[1], v), dot(c[2], v)];
        if len(w) == 0.0 {
            break;
        }
        v = unit(w);
    }
    v
}

/// `orig` rebuilt dense: subdivided to the texture's resolution, with height and detail on the
/// new points. `hgt` is the texture's height (sampled at the texture coordinates); `None`, or a
/// mesh without texture coordinates, gets the detail layer alone.
#[must_use]
pub fn rebuild(orig: &Mesh, hgt: Option<&Height>, o: &Rebuild) -> Rebuilt {
    rebuild_group(&[orig], hgt, o)
        .pop()
        .unwrap_or_else(|| Rebuilt {
            mesh: orig.clone(),
            levels: 0,
            max_offset: 0.0,
        })
}

/// Every layout of one surface (the same [`subdiv::surface_key`]: a depth pass, a shadow pass
/// and the material pass) rebuilt together: one subdivision ([`subdiv::smooth_group`]) and one
/// move per point, from the heights of every layout with texture coordinates and the topology
/// of the reference layout ([`subdiv::reference_of`]), so all of them get exactly the same
/// points and the passes still meet depth for depth. Each comes back in its own layout.
#[must_use]
pub fn rebuild_group(ms: &[&Mesh], hgt: Option<&Height>, o: &Rebuild) -> Vec<Rebuilt> {
    if ms.is_empty() {
        return Vec::new();
    }
    let sopts = subdiv::Options::default();
    let r = subdiv::reference_of(ms, &sopts).unwrap_or(0);
    let orig = ms[r];
    let sem = orig.semantics();
    let textured = ms
        .iter()
        .copied()
        .find(|m| m.semantics().texcoord.is_some())
        .unwrap_or(orig);
    let levels = levels(textured, o);
    let bases = subdiv::smooth_group(ms, &subdiv::Options { levels, ..sopts });
    let base = &bases[r];
    let n = base.vertex_count();
    // Weld by position: every copy of a point moves the same.
    let mut weld: HashMap<[u32; 3], u32> = HashMap::new();
    let mut wpos: Vec<V3> = Vec::new();
    let mut wbits: Vec<[u32; 3]> = Vec::new();
    let wid: Vec<u32> = (0..n)
        .map(|v| {
            let p = base.get(v, sem.position);
            let b = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
            *weld.entry(b).or_insert_with(|| {
                wpos.push(v3(p));
                wbits.push(b);
                wpos.len() as u32 - 1
            })
        })
        .collect();
    let nw = wpos.len();
    let mut normal = vec![[0.0; 3]; nw];
    let mut edge_count: HashMap<(u32, u32), u32> = HashMap::new();
    let mut nbrs: Vec<HashSet<u32>> = vec![HashSet::new(); nw];
    for t in base.indices.as_chunks::<3>().0 {
        let w = t.map(|v| wid[v as usize]);
        let f = cross(
            sub(wpos[w[1] as usize], wpos[w[0] as usize]),
            sub(wpos[w[2] as usize], wpos[w[0] as usize]),
        );
        for k in 0..3 {
            let (a, b) = (w[k], w[(k + 1) % 3]);
            normal[a as usize] = add(normal[a as usize], f);
            if a != b {
                *edge_count.entry((a.min(b), a.max(b))).or_default() += 1;
                nbrs[a as usize].insert(b);
                nbrs[b as usize].insert(a);
            }
        }
    }
    let normal: Vec<V3> = normal.into_iter().map(unit).collect();
    let mut fade = vec![1.0f64; nw];
    for (&(a, b), &c) in &edge_count {
        if c != 2 {
            fade[a as usize] = 0.0;
            fade[b as usize] = 0.0;
        }
    }
    let border: Vec<u32> = (0..nw as u32)
        .filter(|&w| fade[w as usize] == 0.0)
        .collect();
    for w in border {
        for &x in &nbrs[w as usize] {
            if fade[x as usize] > 0.0 {
                fade[x as usize] = 0.5;
            }
        }
    }
    let pinned = crate::displace::positions(orig);
    let diag = diagonal(orig, sem.position);
    let to_object = texel_scale(textured, o).map_or(0.0, |(_, per_texel)| per_texel);
    // The texture's height per welded point: the mean over its copies' texture coordinates, in
    // every layout that has them.
    let mut height = vec![(0.0f64, 0u32); nw];
    if let Some(h) = hgt {
        for b in &bases {
            let bs = b.semantics();
            let Some(ts) = bs.texcoord else { continue };
            for v in 0..b.vertex_count() {
                let p = b.get(v, bs.position);
                let Some(&w) = weld.get(&[p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]) else {
                    continue;
                };
                let t = b.get(v, ts);
                let e = &mut height[w as usize];
                e.0 += f64::from(h.sample(t[0], t[1]));
                e.1 += 1;
            }
        }
    }
    let axis = o
        .strata_axis
        .map_or_else(|| principal_axis(&wpos), |a| unit(a.map(f64::from)));
    let (freq, strata_freq) = if diag > 0.0 {
        (8.0 / diag, 20.0 / diag)
    } else {
        (0.0, 0.0)
    };
    let amp = f64::from(o.detail) * diag;
    let cap = f64::from(o.cap) * diag;
    let offset: Vec<f64> = (0..nw)
        .map(|w| {
            if fade[w] == 0.0 || (o.pin && pinned.contains(&wbits[w])) {
                return 0.0;
            }
            let p = wpos[w];
            let (hs, hn) = height[w];
            let h = if hn > 0 {
                let h = hs / f64::from(hn);
                // Heights run about -1 to 1; outward, -1 is the surface.
                let h = if o.outward {
                    f64::midpoint(h, 1.0).max(0.0)
                } else {
                    h
                };
                h * f64::from(o.relief) * to_object
            } else {
                0.0
            };
            let strata = noise([dot(p, axis) * strata_freq, 0.5, 0.5], o.seed ^ 0x5EED);
            let detail = 0.6f64.mul_add(ridged(scale(p, freq), o.seed), 0.4 * strata) * amp;
            // Wear: convex points (above their neighbours' mean) lose a little.
            let ns = &nbrs[w];
            let wear = if ns.is_empty() {
                0.0
            } else {
                let mean = scale(
                    ns.iter().fold([0.0; 3], |a, &x| add(a, wpos[x as usize])),
                    1.0 / ns.len() as f64,
                );
                let reach = ns
                    .iter()
                    .map(|&x| len(sub(wpos[x as usize], p)))
                    .sum::<f64>()
                    / ns.len() as f64;
                if reach > 0.0 {
                    (dot(normal[w], sub(p, mean)) / reach).clamp(0.0, 1.0) * 0.5 * amp
                } else {
                    0.0
                }
            };
            let lo = if o.outward { 0.0 } else { -cap };
            (h + detail - wear).clamp(lo, cap) * fade[w]
        })
        .collect();
    let max_offset = offset.iter().fold(0.0f64, |a, x| a.max(x.abs())) as f32;
    bases
        .iter()
        .map(|b| {
            let bs = b.semantics();
            let mut mesh = b.clone();
            let slots = mesh.attrs.len();
            for v in 0..b.vertex_count() {
                let p = b.get(v, bs.position);
                let Some(&w) = weld.get(&[p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]) else {
                    continue;
                };
                let w = w as usize;
                if offset[w] == 0.0 {
                    // Untouched, bit for bit (adding zero would turn a -0.0 into 0.0).
                    continue;
                }
                let d = scale(normal[w], offset[w]);
                let q = &mut mesh.verts[v * slots + bs.position];
                for c in 0..3 {
                    q[c] = (f64::from(q[c]) + d[c]) as f32;
                }
            }
            subdiv::renormal_moved(&mut mesh, b, 0.766);
            Rebuilt {
                mesh,
                levels,
                max_offset,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn levels_follow_the_texture_resolution() {
        let m = grid(4, 0.0);
        // A quarter of the texture per edge: 128 texels of 512, 32 times the 4-texel target.
        let o = Rebuild::default();
        assert_eq!(levels(&m, &o), 4);
        let small = Rebuild {
            texture: [64, 64],
            ..o
        };
        assert_eq!(levels(&m, &small), 2);
        let capped = Rebuild {
            max_triangles: 32 * 16,
            ..o
        };
        assert_eq!(levels(&m, &capped), 2);
    }

    #[test]
    fn a_rebuild_keeps_the_original_points_borders_and_cap() {
        let m = grid(4, 0.05);
        let hgt = Height {
            w: 8,
            h: 8,
            data: (0..64)
                .map(|i| ((i * 37 % 17) as f32 / 8.0) - 1.0)
                .collect(),
        };
        let o = Rebuild {
            max_levels: 2,
            ..Rebuild::default()
        };
        let r = rebuild(&m, Some(&hgt), &o);
        assert_eq!(r.levels, 2);
        assert_eq!(r.mesh.attrs, m.attrs);
        assert_eq!(r.mesh.triangle_count(), m.triangle_count() * 16);
        let diag = diagonal(&m, 0) as f32;
        assert!(r.max_offset > 0.0 && r.max_offset <= o.cap * diag * 1.0001);
        let flat = rebuild(&m, None, &Rebuild { detail: 0.0, ..o });
        let pos: HashMap<[u32; 3], usize> = (0..flat.mesh.vertex_count())
            .map(|v| {
                let p = flat.mesh.get(v, 0);
                ([p[0].to_bits(), p[1].to_bits(), p[2].to_bits()], v)
            })
            .collect();
        // The game's vertices stay, and so does the open border.
        for v in 0..m.vertex_count() {
            let p = m.get(v, 0);
            assert!(pos.contains_key(&[p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]));
        }
        let smooth = subdiv::smooth(
            &m,
            &subdiv::Options {
                levels: 2,
                ..subdiv::Options::default()
            },
        );
        for v in 0..r.mesh.vertex_count() {
            let (a, b) = (smooth.get(v, 0), r.mesh.get(v, 0));
            let on_border = [a[0], a[1]].iter().any(|&c| c <= 0.0 || c >= 1.0);
            if on_border {
                assert_eq!(a, b, "border vertex {v} moved");
            }
        }
    }

    #[test]
    fn outward_ground_only_rises_and_moves_the_games_points_too() {
        let m = grid(4, 0.0);
        let hgt = Height {
            w: 4,
            h: 4,
            data: (0..16)
                .map(|i| if i % 3 == 0 { -1.0 } else { 0.8 })
                .collect(),
        };
        let o = Rebuild {
            max_levels: 2,
            pin: false,
            outward: true,
            ..Rebuild::default()
        };
        let r = rebuild(&m, Some(&hgt), &o);
        let mut rose = 0;
        for v in 0..r.mesh.vertex_count() {
            let z = r.mesh.get(v, 0)[2];
            assert!(z >= 0.0, "vertex {v} sank to {z}");
            rose += usize::from(z > 0.0);
        }
        assert!(rose > 0);
        // The game's interior vertices (x, y in 1/4, 1/2, 3/4) rise too, unless pinned.
        let games_rose = |r: &Rebuilt| {
            (0..r.mesh.vertex_count())
                .map(|v| r.mesh.get(v, 0))
                .filter(|p| {
                    [p[0], p[1]]
                        .iter()
                        .all(|&c| [0.25, 0.5, 0.75].iter().any(|&g| (c - g).abs() < 1e-6))
                })
                .filter(|p| p[2] > 0.0)
                .count()
        };
        assert!(games_rose(&r) > 0);
        assert_eq!(
            games_rose(&rebuild(&m, Some(&hgt), &Rebuild { pin: true, ..o })),
            0
        );
    }

    #[test]
    fn every_layout_of_a_surface_gets_the_same_points() {
        let m = grid(4, 0.05);
        // The depth pass's version: positions only, one vertex a point.
        let mut pts: Vec<[f32; 4]> = Vec::new();
        let mut idx = Vec::new();
        for &i in &m.indices {
            let p = m.get(i as usize, 0);
            let at = pts
                .iter()
                .position(|q| q.map(f32::to_bits) == p.map(f32::to_bits))
                .unwrap_or_else(|| {
                    pts.push(p);
                    pts.len() - 1
                });
            idx.push(at as u32);
        }
        let depth = Mesh {
            attrs: vec![0],
            verts: pts,
            indices: idx,
        };
        let hgt = Height {
            w: 2,
            h: 2,
            data: vec![1.0, -1.0, 0.5, 0.0],
        };
        let o = Rebuild {
            max_levels: 2,
            ..Rebuild::default()
        };
        let out = rebuild_group(&[&depth, &m], Some(&hgt), &o);
        assert_eq!(out.len(), 2);
        assert!(out[1].max_offset > 0.0);
        let bits = |p: [f32; 4]| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
        let a: HashSet<_> = (0..out[0].mesh.vertex_count())
            .map(|v| bits(out[0].mesh.get(v, 0)))
            .collect();
        let b: HashSet<_> = (0..out[1].mesh.vertex_count())
            .map(|v| bits(out[1].mesh.get(v, 0)))
            .collect();
        assert_eq!(a, b);
        assert_eq!(out[0].mesh.triangle_count(), out[1].mesh.triangle_count());
    }

    #[test]
    fn copies_of_a_point_move_together() {
        let m = grid(4, 0.05);
        let hgt = Height {
            w: 4,
            h: 4,
            data: vec![
                1.0, -1.0, 0.5, -0.5, 0.2, 0.9, -0.3, 0.1, 1.0, -1.0, 0.5, -0.5, 0.2, 0.9, -0.3,
                0.1,
            ],
        };
        let o = Rebuild {
            max_levels: 2,
            ..Rebuild::default()
        };
        let smooth = subdiv::smooth(
            &m,
            &subdiv::Options {
                levels: 2,
                ..subdiv::Options::default()
            },
        );
        let r = rebuild(&m, Some(&hgt), &o);
        let mut moved_to: HashMap<[u32; 3], [u32; 3]> = HashMap::new();
        let bits = |p: [f32; 4]| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
        let mut seams = 0;
        for v in 0..smooth.vertex_count() {
            let (a, b) = (bits(smooth.get(v, 0)), bits(r.mesh.get(v, 0)));
            if let Some(&prev) = moved_to.get(&a) {
                assert_eq!(prev, b, "a seam's two copies of one point parted");
                seams += 1;
            }
            moved_to.insert(a, b);
        }
        assert!(seams > 0);
    }
}
