//! Hard edges of a smoothed skinned mesh shaded as if bevelled, by their normals alone.
//!
//! [`crate::subdiv`]'s bevel ([`crate::subdiv::Options::bevel`]) chamfers a rigid mesh's
//! hard edges, but leaves skinned meshes alone (new geometry between bones has no one bone to
//! follow). Weapons in hand and other skinned machinery are mostly hard edges, so for them
//! the same setting does this instead: after smoothing has put new points along a hard edge
//! (creases stay straight), each new point on it takes the mean of its sides' normals on every
//! copy, and the triangles beside it blend from that to their own face's. The edge catches
//! the light like a narrow bevel one subdivided triangle wide. It needs full levels: an
//! adaptive level ([`crate::subdiv::Options::adaptive`]) never splits a hard edge, so it puts
//! no new points there to shade.
//!
//! The game's own vertices keep their normals and no position moves, so every other layout of
//! the surface (depth, shadow) still meets it depth for depth. [`shade_skinned`] runs after
//! smoothing both at pack time and in [`crate::pack::Pack::derive_at`], so every version and
//! distance level of a surface shades alike.

use std::collections::HashMap;

use crate::Mesh;

type Point = [u32; 3];

const fn point(p: [f32; 4]) -> Point {
    [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]
}

fn unit(n: [f32; 4]) -> Option<[f32; 3]> {
    let l = n[0].mul_add(n[0], n[1].mul_add(n[1], n[2] * n[2])).sqrt();
    (l > 1e-6).then(|| [n[0] / l, n[1] / l, n[2] / l])
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

/// Two normals at one point closer than this (about 6 degrees) are one normal: the game's are
/// quantised.
const SAME_DOT: f32 = 0.995;

/// [`normals`] at `o`'s hard edges when `o` is a skinned mesh's with [`Options::bevel`] set
/// (a rigid mesh's bevel is subdiv's chamfer). Returns how many vertices changed.
pub fn shade_skinned(original: &Mesh, smoothed: &mut Mesh, o: &crate::subdiv::Options) -> usize {
    if o.bevel.is_none() || o.bones.is_none() {
        return 0;
    }
    normals(original, smoothed, o.hard_dot)
}

/// Shades `smoothed`'s hard edges (two normals at one point meeting at a dot product below
/// `hard_dot`), at its points that aren't any of `original`'s (the game's vertices keep their
/// normals). Each copy keeps its normal's length. Returns how many vertices changed; a mesh
/// without normals is unchanged.
pub fn normals(original: &Mesh, smoothed: &mut Mesh, hard_dot: f32) -> usize {
    let Some(ns) = smoothed.semantics().normal else {
        return 0;
    };
    let ps = smoothed.semantics().position;
    let op = original.semantics().position;
    let game: std::collections::HashSet<Point> = (0..original.vertex_count())
        .map(|v| point(original.get(v, op)))
        .collect();
    let mut at: HashMap<Point, Vec<usize>> = HashMap::new();
    for v in 0..smoothed.vertex_count() {
        let p = point(smoothed.get(v, ps));
        if !game.contains(&p) {
            at.entry(p).or_default().push(v);
        }
    }
    let slots = smoothed.attrs.len();
    let mut changed = 0;
    // In vertex order, so the sum rounds the same way every run.
    let mut groups: Vec<Vec<usize>> = at.into_values().filter(|g| g.len() > 1).collect();
    groups.sort_unstable();
    for g in groups {
        // The distinct directions at this point: one per side of the edge.
        let mut dirs: Vec<[f32; 3]> = Vec::new();
        for &v in &g {
            if let Some(d) = unit(smoothed.get(v, ns))
                && !dirs.iter().any(|&e| dot(e, d) > SAME_DOT)
            {
                dirs.push(d);
            }
        }
        let hard = dirs
            .iter()
            .enumerate()
            .any(|(i, &a)| dirs[i + 1..].iter().any(|&b| dot(a, b) < hard_dot));
        if !hard {
            continue;
        }
        let sum = dirs.iter().fold([0.0f32; 4], |s, d| {
            [s[0] + d[0], s[1] + d[1], s[2] + d[2], 0.0]
        });
        let Some(mean) = unit(sum) else {
            continue;
        };
        for &v in &g {
            let n = &mut smoothed.verts[v * slots + ns];
            let len = n[0].mul_add(n[0], n[1].mul_add(n[1], n[2] * n[2])).sqrt();
            n[0] = mean[0] * len;
            n[1] = mean[1] * len;
            n[2] = mean[2] * len;
            changed += 1;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subdiv::ANY_BONE;
    use crate::subdiv::{self, Options};

    /// Two quads folded at 90 degrees along x = 0..1, y = 0, each with its own flat normal
    /// (split normals at the fold, as the game draws a hard edge). Registers 0 (position) and
    /// 2 (normal).
    fn fold() -> Mesh {
        let up = [0.0, 0.0, 1.0, 0.0];
        let out = [0.0, -1.0, 0.0, 0.0];
        let p = |x: f32, y: f32, z: f32| [x, y, z, 1.0];
        let quad = [
            (p(0.0, 0.0, 0.0), up),
            (p(1.0, 0.0, 0.0), up),
            (p(1.0, 1.0, 0.0), up),
            (p(0.0, 1.0, 0.0), up),
            (p(0.0, 0.0, 0.0), out),
            (p(1.0, 0.0, 0.0), out),
            (p(1.0, 0.0, -1.0), out),
            (p(0.0, 0.0, -1.0), out),
        ];
        Mesh {
            attrs: vec![0, 2],
            verts: quad.iter().flat_map(|&pn| <[_; 2]>::from(pn)).collect(),
            indices: vec![0, 1, 2, 0, 2, 3, 4, 7, 6, 4, 6, 5],
        }
    }

    #[test]
    fn new_points_on_a_hard_edge_share_the_mean_normal() {
        let m = fold();
        let mut s = subdiv::smooth(
            &m,
            &Options {
                levels: 2,
                ..Options::default()
            },
        );
        let before = s.clone();
        let n = normals(&m, &mut s, 0.766);
        // Two levels put three new points on the fold, one copy each side.
        assert_eq!(n, 6);
        let k = std::f32::consts::FRAC_1_SQRT_2;
        let mut on_fold = 0;
        for v in 0..s.vertex_count() {
            let p = s.get(v, 0);
            let nn = s.get(v, 1);
            let game = p[0].fract() == 0.0 && p[1].fract() == 0.0 && p[2].fract() == 0.0;
            if p[1] == 0.0 && p[2] == 0.0 && !game {
                on_fold += 1;
                assert!(
                    (nn[1] + k).abs() < 1e-5 && (nn[2] - k).abs() < 1e-5,
                    "{nn:?}"
                );
            } else {
                assert_eq!(nn, before.get(v, 1), "only the fold's new points change");
            }
        }
        assert_eq!(on_fold, 6);
        assert_eq!(s.indices, before.indices);
        assert!(
            (0..s.vertex_count())
                .all(|v| s.get(v, 0).map(f32::to_bits) == before.get(v, 0).map(f32::to_bits))
        );
    }

    #[test]
    fn soft_folds_and_meshes_without_normals_stay_as_they_are() {
        let m = fold();
        let mut s = subdiv::smooth(&m, &Options::default());
        // A threshold below the fold's 90 degrees: not hard.
        assert_eq!(normals(&m, &mut s, -0.5), 0);
        let mut flat = Mesh {
            attrs: vec![0],
            verts: m.verts.iter().step_by(2).copied().collect(),
            indices: m.indices.clone(),
        };
        flat = subdiv::smooth(&flat, &Options::default());
        assert_eq!(normals(&m, &mut flat, 0.766), 0);
    }

    #[test]
    fn only_skinned_meshes_with_a_bevel_are_shaded() {
        let m = fold();
        let o = Options {
            levels: 2,
            ..Options::default()
        };
        let mut s = subdiv::smooth(&m, &o);
        let before = s.clone();
        shade_skinned(&m, &mut s, &o);
        assert_eq!(s, before, "no bevel set");
        let o = Options {
            bevel: Some(0.05),
            ..o
        };
        shade_skinned(&m, &mut s, &o);
        assert_eq!(s, before, "rigid: subdiv's chamfer does it");
        let o = Options {
            bones: Some(ANY_BONE),
            ..o
        };
        shade_skinned(&m, &mut s, &o);
        assert_ne!(s, before);
    }
}
