//! Denser foliage: extra copies of the plants in a mesh around the originals, in the same draw.
//!
//! A pack's `scatter.txt` names plant surfaces (grass tufts, ferns, cards) and how many copies
//! to add; the hook appends them to the replacement in the draw's own layout, so they take
//! the plant's material, passes and wind with no new draws.
//!
//! One surface is often many plants merged into one mesh (a hedge, a canopy cluster), so the
//! mesh is split into its pieces first: triangles joined by shared vertices or by vertices at
//! the same point. Each piece is copied on its own: turned about the vertical axis (y) through
//! its base, moved out by a multiple of its own width, a little smaller or larger, all from a
//! hash of the surface so every run and pass agrees. A piece much wider than it is tall (a
//! strip of hedge or a ground sheet, not a plant) is never copied. A copy stands on the ground
//! the surface's plants show: its base at the height their bases have nearby (a slope, a
//! step), read from the four nearest, so copies on a hillside neither float nor sink.

use crate::{Mesh, Semantics};

/// How a plant surface is thickened.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scatter {
    /// Copies added around the original.
    pub copies: u8,
    /// How far out they go, in the mesh's units, as a multiple of the plant's own width.
    pub spread: f32,
}

impl Default for Scatter {
    fn default() -> Self {
        Self {
            copies: 3,
            spread: 1.2,
        }
    }
}

/// A small deterministic generator (splitmix64).
fn next(s: &mut u64) -> f32 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 24) as f32
}

/// A piece wider (in x or z) than this many times its height is not a plant: never copied.
const MAX_SPRAWL: f32 = 3.0;

const fn find(p: &mut [u32], mut x: u32) -> u32 {
    while p[x as usize] != x {
        p[x as usize] = p[p[x as usize] as usize];
        x = p[x as usize];
    }
    x
}

/// Each triangle's piece (index into the returned count), joined by shared vertices and by
/// vertices at the same position.
pub(crate) fn pieces(m: &Mesh, ps: usize) -> (Vec<u32>, usize) {
    let n = m.vertex_count();
    let mut parent: Vec<u32> = (0..n as u32).collect();
    let join = |p: &mut Vec<u32>, a: u32, b: u32| {
        let (ra, rb) = (find(p, a), find(p, b));
        if ra != rb {
            p[ra.max(rb) as usize] = ra.min(rb);
        }
    };
    let mut at: std::collections::HashMap<[u32; 3], u32> = std::collections::HashMap::new();
    for v in 0..n as u32 {
        let q = m.get(v as usize, ps);
        let k = [q[0].to_bits(), q[1].to_bits(), q[2].to_bits()];
        let first = *at.entry(k).or_insert(v);
        join(&mut parent, first, v);
    }
    for t in m.indices.as_chunks::<3>().0 {
        join(&mut parent, t[0], t[1]);
        join(&mut parent, t[0], t[2]);
    }
    let mut id = vec![u32::MAX; n];
    let mut count = 0usize;
    let tri = m
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| {
            let r = find(&mut parent, t[0]) as usize;
            if id[r] == u32::MAX {
                id[r] = count as u32;
                count += 1;
            }
            id[r]
        })
        .collect();
    (tri, count)
}

/// One plant's copies in a scattered mesh: its `copies` copies are `tris` triangles each, one
/// after the other from index `first`, so drawing the first `k` of them is one index range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clump {
    /// Where the copies stand: the middle of the plant's base.
    pub centre: [f32; 3],
    /// The first copy's first index.
    pub first: u32,
    /// Triangles in one copy.
    pub tris: u32,
    /// Copies, in order.
    pub copies: u8,
}

/// The ground's height at `(x, z)` from the plants' bases: the four nearest, weighted by
/// inverse square distance. `None` with fewer than three plants (no slope to read).
fn ground_at(ground: &[[f32; 3]], x: f32, z: f32) -> Option<f32> {
    if ground.len() < 3 {
        return None;
    }
    let mut near = [(f32::MAX, 0.0f32); 4];
    for g in ground {
        let d = (g[0] - x).mul_add(g[0] - x, (g[2] - z) * (g[2] - z));
        if d < near[3].0 {
            near[3] = (d, g[1]);
            near.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
    }
    let (mut sum, mut wsum) = (0.0f32, 0.0f32);
    for &(d, y) in near.iter().filter(|n| n.0 < f32::MAX) {
        let w = 1.0 / (d + 1e-6);
        sum = w.mul_add(y, sum);
        wsum += w;
    }
    (wsum > 0.0 && sum.is_finite()).then_some(sum / wsum)
}

/// `m` with `s.copies` turned and moved copies of each of its plants added. `seed` picks the
/// layout (the surface key). `None` when nothing in it is a plant to copy.
#[must_use]
pub fn scatter(m: &Mesh, sem: &Semantics, s: Scatter, seed: u64) -> Option<Mesh> {
    scatter_with(m, sem, s, seed).map(|x| x.0)
}

/// [`scatter`], with where each plant's copies are (for thinning them with distance). The
/// original's indices stay first, so `m.indices.len()` of them draw the game's plants alone.
#[must_use]
pub fn scatter_with(
    m: &Mesh,
    sem: &Semantics,
    s: Scatter,
    seed: u64,
) -> Option<(Mesh, Vec<Clump>)> {
    let n = m.vertex_count();
    if n == 0 || s.copies == 0 {
        return None;
    }
    let ps = sem.position;
    let (tri, count) = pieces(m, ps);
    let tris = m.indices.as_chunks::<3>().0;
    // Each piece's vertices (once each) and triangles.
    let mut verts_of: Vec<Vec<u32>> = vec![Vec::new(); count];
    let mut tris_of: Vec<Vec<u32>> = vec![Vec::new(); count];
    let mut seen = vec![false; n];
    for (i, (t, &p)) in tris.iter().zip(&tri).enumerate() {
        tris_of[p as usize].push(i as u32);
        for &v in t {
            if !std::mem::replace(&mut seen[v as usize], true) {
                verts_of[p as usize].push(v);
            }
        }
    }
    let slots = m.attrs.len();
    let mut verts = m.verts.clone();
    let mut indices = m.indices.clone();
    let mut rng = seed;
    let mut clumps = Vec::new();
    let mut local = vec![u32::MAX; n];
    // Each piece's bounds, and whether it is a plant (not a strip or sheet).
    let bounds: Vec<([f32; 3], [f32; 3], bool)> = verts_of
        .iter()
        .map(|vs| {
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for &v in vs {
                let q = m.get(v as usize, ps);
                for c in 0..3 {
                    lo[c] = lo[c].min(q[c]);
                    hi[c] = hi[c].max(q[c]);
                }
            }
            let width = (hi[0] - lo[0]).max(hi[2] - lo[2]);
            let plant = width > 0.0 && width.is_finite() && width <= MAX_SPRAWL * (hi[1] - lo[1]);
            (lo, hi, plant)
        })
        .collect();
    // The ground the plants stand on: each plant's base, its middle at its lowest point.
    let ground: Vec<[f32; 3]> = bounds
        .iter()
        .filter(|b| b.2)
        .map(|(lo, hi, _)| {
            [
                f32::midpoint(lo[0], hi[0]),
                lo[1],
                f32::midpoint(lo[2], hi[2]),
            ]
        })
        .collect();
    for (p, vs) in verts_of.iter().enumerate() {
        let (lo, hi, plant) = bounds[p];
        if !plant {
            continue;
        }
        let width = (hi[0] - lo[0]).max(hi[2] - lo[2]);
        let height = hi[1] - lo[1];
        // Triangles sharing a vertex share a piece, so each slot is only written and read for
        // its own piece: one table for all, no reset. Linear in the mesh, not pieces × vertices.
        for (j, &v) in vs.iter().enumerate() {
            local[v as usize] = j as u32;
        }
        // Turned about the base's centre, so copies stand where they are put.
        let (cx, cz) = (f32::midpoint(lo[0], hi[0]), f32::midpoint(lo[2], hi[2]));
        clumps.push(Clump {
            centre: [cx, lo[1], cz],
            first: indices.len() as u32,
            tris: tris_of[p].len() as u32,
            copies: s.copies,
        });
        for _ in 0..s.copies {
            let a = next(&mut rng) * std::f32::consts::TAU;
            let r = (0.5 + 0.5 * next(&mut rng)) * s.spread * width;
            let b = next(&mut rng) * std::f32::consts::TAU;
            let k = 0.8 + 0.4 * next(&mut rng);
            let (sa, ca) = a.sin_cos();
            let (dx, dz) = (r * b.cos(), r * b.sin());
            // Its base on the ground the nearby plants stand on (a slope, a step), within a
            // plant's height of this one's.
            let floor = ground_at(&ground, cx + dx, cz + dz)
                .map_or(lo[1], |g| g.clamp(lo[1] - height, lo[1] + height));
            let base = (verts.len() / slots) as u32;
            for &v in vs {
                for sl in 0..slots {
                    let mut val = m.get(v as usize, sl);
                    if sl == ps {
                        let (x, z) = ((val[0] - cx) * k, (val[2] - cz) * k);
                        val[0] = cx + x * ca - z * sa + dx;
                        val[2] = cz + x * sa + z * ca + dz;
                        val[1] = floor + (val[1] - lo[1]) * k;
                    } else if Some(sl) == sem.normal {
                        let (x, z) = (val[0], val[2]);
                        val[0] = x * ca - z * sa;
                        val[2] = x * sa + z * ca;
                    }
                    verts.push(val);
                }
            }
            for &t in &tris_of[p] {
                indices.extend(tris[t as usize].map(|i| base + local[i as usize]));
            }
        }
    }
    (!clumps.is_empty()).then(|| {
        (
            Mesh {
                attrs: m.attrs.clone(),
                verts,
                indices,
            },
            clumps,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vertical card 1 wide, 1 tall: position (r0), normal (r2), uv (r8).
    fn card() -> Mesh {
        let mut verts = Vec::new();
        for (x, y) in [(-0.5, 0.0), (0.5, 0.0), (0.5, 1.0), (-0.5, 1.0)] {
            verts.extend([
                [x, y, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
                [x + 0.5, y, 0.0, 0.0],
            ]);
        }
        Mesh {
            attrs: vec![0, 2, 8],
            verts,
            indices: vec![0, 1, 2, 0, 2, 3],
        }
    }

    #[test]
    fn copies_follow_the_slope_the_plants_stand_on() {
        // Cards 1 wide and 2 tall every 4 units up a 1-in-2 slope.
        let mut m = Mesh {
            attrs: vec![0],
            verts: Vec::new(),
            indices: Vec::new(),
        };
        for i in 0..5u32 {
            let (x, y) = (4.0 * i as f32, 2.0 * i as f32);
            for (dx, dy) in [(-0.5, 0.0), (0.5, 0.0), (0.5, 2.0), (-0.5, 2.0)] {
                m.verts.push([x + dx, y + dy, 0.0, 1.0]);
            }
            let b = 4 * i;
            m.indices.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        let (s, clumps) = scatter_with(&m, &m.semantics(), Scatter::default(), 5).unwrap();
        assert_eq!(clumps.len(), 5);
        let n = m.vertex_count();
        for c in (n..s.vertex_count()).step_by(4) {
            let q: Vec<[f32; 4]> = (c..c + 4).map(|v| s.get(v, 0)).collect();
            let low = q.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
            let mid = q.iter().map(|p| p[0]).sum::<f32>() / 4.0;
            // Between the outer plants (past them the ground is a guess), on the slope
            // (y = x / 2) within a quarter of a plant's height.
            if !(0.0..=16.0).contains(&mid) {
                continue;
            }
            assert!(
                (low - mid / 2.0).abs() < 0.5,
                "copy at x {mid} stands at {low}"
            );
        }
    }

    #[test]
    fn each_plants_copies_are_one_index_range_after_the_originals() {
        let m = card();
        let sem = m.semantics();
        let (s, clumps) = scatter_with(&m, &sem, Scatter::default(), 7).unwrap();
        assert_eq!(
            clumps,
            [Clump {
                centre: [0.0, 0.0, 0.0],
                first: 6,
                tris: 2,
                copies: 3,
            }]
        );
        assert_eq!(s.indices.len(), 6 + 3 * 2 * 3);
        // The first copy's range draws copy 1 alone: its 4 vertices, after the card's.
        assert!(s.indices[6..12].iter().all(|&i| (4..8).contains(&i)));
    }

    #[test]
    fn copies_stand_on_the_same_ground_around_the_plant() {
        let m = card();
        let sem = m.semantics();
        let s = scatter(&m, &sem, Scatter::default(), 7).unwrap();
        assert_eq!(s.vertex_count(), 4 * 4);
        assert_eq!(s.triangle_count(), 2 * 4);
        assert_eq!(&s.verts[..m.verts.len()], &m.verts[..]);
        for v in 4..16 {
            let p = s.get(v, sem.position);
            let nrm = s.get(v, sem.normal.unwrap());
            // Bottom corners stay on the ground, tops at most 1.2 up; all within reach.
            assert!(p[1] >= -1e-6 && p[1] <= 1.2 + 1e-6, "{p:?}");
            assert!(p[0].hypot(p[2]) <= 1.2 * 1.2 + 0.6, "{p:?}");
            assert!(
                (nrm[0].hypot(nrm[2]) - 1.0).abs() < 1e-5,
                "normals turn with the card"
            );
            // Texture coordinates are the card's.
            assert_eq!(
                s.get(v, sem.texcoord.unwrap()),
                m.get(v % 4, sem.texcoord.unwrap())
            );
        }
        // The same seed, the same layout.
        assert_eq!(scatter(&m, &sem, Scatter::default(), 7), Some(s));
    }

    /// Two plants in one mesh are copied each around itself; a long low strip is not copied.
    #[test]
    fn each_plant_is_copied_around_itself_and_strips_are_not() {
        let mut m = card();
        let far = card();
        let mut strip = card();
        for v in 0..4 {
            strip.verts[v * 3][0] *= 20.0;
        }
        for (other, dx) in [(far, 100.0f32), (strip, -100.0)] {
            let base = m.vertex_count() as u32;
            for v in 0..4 {
                let mut p = other.get(v, 0);
                p[0] += dx;
                m.verts.extend([p, other.get(v, 1), other.get(v, 2)]);
            }
            m.indices.extend(other.indices.iter().map(|&i| base + i));
        }
        let sem = m.semantics();
        let s = scatter(&m, &sem, Scatter::default(), 3).unwrap();
        // Two cards copied 3 times each; the strip not at all.
        assert_eq!(s.vertex_count(), 12 + 2 * 3 * 4);
        for v in 12..s.vertex_count() {
            let x = s.get(v, sem.position)[0];
            assert!(
                x.abs() < 3.0 || (x - 100.0).abs() < 3.0,
                "copy at x {x} left its plant"
            );
        }
    }

    #[test]
    fn nothing_to_spread_over() {
        let mut m = card();
        for v in 0..4 {
            m.verts[v * 3][0] = 0.0;
        }
        assert!(scatter(&m, &m.semantics(), Scatter::default(), 1).is_none());
    }
}
