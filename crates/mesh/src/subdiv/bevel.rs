//! Bevelled hard edges: a narrow chamfer along every hard edge of a rigid mesh, so a crate's or
//! a pad's corners catch the light instead of ending in a razor line.
//!
//! The faces on each side of a hard edge (a smoothing group: the triangles around a point that
//! meet across soft edges) are pulled in from it by a width, in their own plane, and the gap
//! is filled by a strip in two halves. Each half keeps its own side's attributes (texture
//! coordinates, colour) as they were at the edge, so a UV seam along the edge stays a seam, and
//! the two halves meet on the edge's midline with the mean of the two sides' normals: the
//! game's normals then turn across the strip, a rounded edge in shading on a flat chamfer.
//! Where three or more groups meet (a box's corner) a small fan closes the hole.
//!
//! A point is bevelled only where every group around it is bounded by exactly two hard edges
//! and no open edge: corners and runs of a hard edge. A hard edge that ends inside a surface,
//! a mesh's open border and very sharp wedges stay as they were (their strips narrow to
//! nothing there). The width is a share of the mesh's diagonal, at most a quarter of the
//! shortest edge at the point, so small details keep their shape.
//!
//! Like Loop's levels, the result depends only on the positions, the triangles and the hard
//! edges, so every layout of a surface (depth, shadow, material) gets the same points.

use std::collections::{HashMap, HashSet};

use super::{Rule, V3, add, cross, dot, find, scale, shape, sub, unit};
use crate::{Mesh, Semantics};

/// No point moves further than this share of its shortest edge.
const EDGE_SHARE: f64 = 0.25;
/// Two hard edges at a point meeting sharper than this (one plus the dot product of their
/// inward directions) leave the point as it is: the inset would run far along the wedge.
const MIN_SPREAD: f64 = 0.3;

/// `m` with its hard edges (by `rule`) bevelled `width` of its diagonal wide.
pub(super) fn bevel(m: &Mesh, sem: &Semantics, rule: Rule<'_>, width: f32) -> Mesh {
    let s = shape(m, sem, rule);
    let nt = s.tris.len();
    if nt == 0 || width <= 0.0 || s.pos.is_empty() {
        return m.clone();
    }
    let nw = s.pos.len();
    let wp = |v: u32| s.wid[v as usize];
    let pos_of = |v: u32| s.pos[wp(v) as usize];

    // Smoothing groups: corners joined across soft edges.
    let mut parent: Vec<u32> = (0..3 * nt as u32).collect();
    for (e, ts) in s.edge_tris.iter().enumerate() {
        if s.crease[e] {
            continue;
        }
        let (t1, k1) = (ts[0].0 as usize, ts[0].1 as usize);
        let (t2, k2) = (ts[1].0 as usize, ts[1].1 as usize);
        for c1 in [k1, (k1 + 1) % 3] {
            for c2 in [k2, (k2 + 1) % 3] {
                if wp(s.tris[t1][c1]) == wp(s.tris[t2][c2]) {
                    let (x, y) = (
                        find(&mut parent, (3 * t1 + c1) as u32),
                        find(&mut parent, (3 * t2 + c2) as u32),
                    );
                    parent[x as usize] = y;
                }
            }
        }
    }
    let group: Vec<u32> = (0..3 * nt as u32).map(|c| find(&mut parent, c)).collect();
    let corner_at = |t: usize, w: u32| (0..3).find(|&k| wp(s.tris[t][k]) == w);

    // Per point: its edges, whether any is open, and the shortest.
    let mut ends = vec![(0u32, 0u32); s.edge_tris.len()];
    for (&(a, b), &e) in &s.edge_of {
        ends[e] = (a, b);
    }
    let mut bad = vec![false; nw];
    let mut shortest = vec![f64::INFINITY; nw];
    for (e, &(a, b)) in ends.iter().enumerate() {
        let l = dot(
            sub(s.pos[a as usize], s.pos[b as usize]),
            sub(s.pos[a as usize], s.pos[b as usize]),
        )
        .sqrt();
        for p in <[u32; 2]>::from((a, b)) {
            shortest[p as usize] = shortest[p as usize].min(l);
            bad[p as usize] |= s.open[e];
        }
    }
    // Per (point, group): the hard edges at the point between it and another group, each with
    // its triangle on this group's side.
    let mut seps: HashMap<(u32, u32), Vec<(usize, usize)>> = HashMap::new();
    for (e, ts) in s.edge_tris.iter().enumerate() {
        if !s.crease[e] || s.open[e] {
            continue;
        }
        for p in <[u32; 2]>::from(ends[e]) {
            let side = |i: usize| {
                let t = ts[i].0 as usize;
                corner_at(t, p).map(|k| (t, group[3 * t + k]))
            };
            if let (Some((t1, g1)), Some((t2, g2))) = (side(0), side(1))
                && g1 != g2
            {
                seps.entry((p, g1)).or_default().push((e, t1));
                seps.entry((p, g2)).or_default().push((e, t2));
            }
        }
    }
    // Per (point, group): the face normal (area weighted) of the group's triangles there, and
    // the group's vertex normal when the mesh has normals.
    let mut normal: HashMap<(u32, u32), V3> = HashMap::new();
    let mut vert_normal: HashMap<(u32, u32), V3> = HashMap::new();
    let mut groups_at: Vec<Vec<u32>> = vec![Vec::new(); nw];
    for t in 0..nt {
        let [a, b, c] = s.tris[t].map(pos_of);
        let f = cross(sub(b, a), sub(c, a));
        for k in 0..3 {
            let v = s.tris[t][k];
            let (p, g) = (wp(v), group[3 * t + k]);
            let n = normal.entry((p, g)).or_insert([0.0; 3]);
            *n = add(*n, f);
            if let Some(ns) = sem.normal {
                let vn = vert_normal.entry((p, g)).or_insert([0.0; 3]);
                *vn = add(*vn, unit(super::v3(m.get(v as usize, ns))));
            }
            if !groups_at[p as usize].contains(&g) {
                groups_at[p as usize].push(g);
            }
        }
    }

    let (lo, hi) = s.pos.iter().fold(
        ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
        |(lo, hi), p| {
            (
                [0, 1, 2].map(|i| lo[i].min(p[i])),
                [0, 1, 2].map(|i| hi[i].max(p[i])),
            )
        },
    );
    let diag = dot(sub(hi, lo), sub(hi, lo)).sqrt();
    let wide = f64::from(width) * diag;

    // Where each group's copy of a point moves to.
    let mut moved: HashMap<(u32, u32), V3> = HashMap::new();
    for p in 0..nw as u32 {
        let gs = &groups_at[p as usize];
        if bad[p as usize] || gs.len() < 2 {
            continue;
        }
        let w = wide.min(EDGE_SHARE * shortest[p as usize]);
        let here = s.pos[p as usize];
        let offsets: Option<Vec<(u32, V3)>> = gs
            .iter()
            .map(|&g| {
                let [(ea, ta), (eb, tb)] = seps.get(&(p, g))?.as_slice() else {
                    return None;
                };
                let n = unit(normal[&(p, g)]);
                let inward = |e: usize, t: usize| {
                    let (a, b) = ends[e];
                    let q = if a == p { b } else { a };
                    let d = unit(sub(s.pos[q as usize], here));
                    let side = unit(cross(n, d));
                    let third = s.tris[t].into_iter().map(wp).find(|&x| x != p && x != q)?;
                    let o = sub(s.pos[third as usize], here);
                    Some(if dot(side, o) < 0.0 {
                        scale(side, -1.0)
                    } else {
                        side
                    })
                };
                let (na, nb) = (inward(*ea, *ta)?, inward(*eb, *tb)?);
                let spread = 1.0 + dot(na, nb);
                (spread >= MIN_SPREAD).then(|| (g, scale(add(na, nb), w / spread)))
            })
            .collect();
        for (g, o) in offsets.into_iter().flatten() {
            moved.insert((p, g), add(here, o));
        }
    }
    let at = |p: u32, g: u32| moved.get(&(p, g)).copied().unwrap_or(s.pos[p as usize]);

    // The output: every vertex once per group it is used in, moved, then the strips' and the
    // corners' own vertices.
    let slots = m.attrs.len();
    let mut verts = m.verts.clone();
    let mut copy: HashMap<(u32, u32), u32> = HashMap::new();
    let mut used: HashSet<u32> = HashSet::new();
    let to4 = |p: V3, w: f32| [p[0] as f32, p[1] as f32, p[2] as f32, w];
    let len3 = |p: [f32; 4]| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    let mut indices = Vec::with_capacity(m.indices.len() * 2);
    for t in 0..nt {
        for k in 0..3 {
            let v = s.tris[t][k];
            let (p, g) = (wp(v), group[3 * t + k]);
            let id = *copy.entry((v, g)).or_insert_with(|| {
                let id = if used.insert(v) {
                    v
                } else {
                    let id = (verts.len() / slots) as u32;
                    verts.extend_from_within(v as usize * slots..(v as usize + 1) * slots);
                    id
                };
                if let Some(&to) = moved.get(&(p, g)) {
                    let [a, b, c] = s.tris[t];
                    let l = barycentric([pos_of(a), pos_of(b), pos_of(c)], to);
                    for sl in 0..slots {
                        let o = id as usize * slots + sl;
                        if sl == sem.position {
                            verts[o] = to4(to, verts[o][3]);
                            continue;
                        }
                        // Only texture coordinates and normals follow the move; anything else
                        // (colour, data packed in a register) stays the vertex's own. A
                        // component the three corners share is kept bit for bit.
                        if Some(sl) != sem.texcoord && Some(sl) != sem.normal {
                            continue;
                        }
                        let [x, y, z] = [a, b, c].map(|u| m.get(u as usize, sl));
                        verts[o] = [0, 1, 2, 3].map(|i| {
                            if x[i].to_bits() == y[i].to_bits() && y[i].to_bits() == z[i].to_bits()
                            {
                                return x[i];
                            }
                            (l[0] * f64::from(x[i])
                                + l[1] * f64::from(y[i])
                                + l[2] * f64::from(z[i])) as f32
                        });
                        if Some(sl) == sem.normal {
                            let (want, have) = (len3(m.get(v as usize, sl)), len3(verts[o]));
                            if have > 0.0 {
                                for c in 0..3 {
                                    verts[o][c] *= want / have;
                                }
                            }
                        }
                    }
                }
                id
            });
            indices.push(id);
        }
    }

    // A vertex like `v` (its own attributes as they were) at `p`, with `n` for its normal's
    // direction when there is one.
    let extra = |v: u32, p: V3, n: Option<V3>, verts: &mut Vec<[f32; 4]>| -> u32 {
        let id = (verts.len() / slots) as u32;
        for sl in 0..slots {
            let x = m.get(v as usize, sl);
            verts.push(if sl == sem.position {
                to4(p, x[3])
            } else if let (Some(n), true) = (n, Some(sl) == sem.normal) {
                let u = unit(n);
                let l = f64::from(len3(x));
                [
                    (u[0] * l) as f32,
                    (u[1] * l) as f32,
                    (u[2] * l) as f32,
                    x[3],
                ]
            } else {
                x
            });
        }
        id
    };
    let normal_of = |v: u32| sem.normal.map(|ns| super::v3(m.get(v as usize, ns)));

    // Edges in point order, so the output is the same in every run and layout.
    let mut order: Vec<usize> = (0..ends.len())
        .filter(|&e| s.crease[e] && !s.open[e])
        .collect();
    order.sort_unstable_by_key(|&e| (s.bits[ends[e].0 as usize], s.bits[ends[e].1 as usize]));
    // The midline vertex at point `p` of edge `e`, on the side of layout vertex `v`.
    let mut mids: HashMap<(u32, usize), u32> = HashMap::new();
    let mut strips = Vec::new();
    let mut corners: Vec<(u32, usize, usize, usize, bool)> = Vec::new();
    for &e in &order {
        let ts = &s.edge_tris[e];
        let side = |i: usize| {
            let (t, k) = (ts[i].0 as usize, ts[i].1 as usize);
            let (x, y) = (s.tris[t][k], s.tris[t][(k + 1) % 3]);
            (t, k, x, y)
        };
        let (s0, s1) = (side(0), side(1));
        let moves = [s0.2, s0.3].into_iter().any(|v| {
            groups_at[wp(v) as usize]
                .iter()
                .any(|&g| moved.contains_key(&(wp(v), g)))
        });
        if !moves {
            continue;
        }
        for (me, other) in [(s0, s1), (s1, s0)] {
            let (t, k, x, y) = me;
            // The other side's layout vertex at a point.
            let theirs = |w: u32| {
                let (ot, _, ox, oy) = other;
                let v = if wp(ox) == w { ox } else { oy };
                let c = corner_at(ot, w).unwrap_or(0);
                (v, group[3 * ot + c])
            };
            let mut mid = |v: u32, c: usize, verts: &mut Vec<[f32; 4]>| {
                let w = wp(v);
                let (ov, og) = theirs(w);
                *mids.entry((v, e)).or_insert_with(|| {
                    let p = scale(add(at(w, group[3 * t + c]), at(w, og)), 0.5);
                    let n = normal_of(v)
                        .zip(normal_of(ov))
                        .map(|(a, b)| add(unit(a), unit(b)));
                    extra(v, p, n, verts)
                })
            };
            let xm = mid(x, k, &mut verts);
            let ym = mid(y, (k + 1) % 3, &mut verts);
            let xi = copy[&(x, group[3 * t + k])];
            let yi = copy[&(y, group[3 * t + (k + 1) % 3])];
            strips.extend([yi, xi, xm, yi, xm, ym]);
            corners.push((x, t, k, e, true));
            corners.push((y, t, (k + 1) % 3, e, false));
        }
    }
    let before_strips = indices.len();
    indices.extend(strips);

    // Corner fans: at a moved point, between each group's copy, its edges' midlines and the
    // centre of all the copies.
    let mut centres: HashMap<u32, u32> = HashMap::new();
    let mut fans = Vec::new();
    corners.sort_unstable_by_key(|&(v, t, k, e, leaves)| (s.bits[wp(v) as usize], t, k, e, leaves));
    for (v, t, k, e, leaves) in corners {
        let (p, g) = (wp(v), group[3 * t + k]);
        if !moved.contains_key(&(p, g)) {
            continue;
        }
        let gs = &groups_at[p as usize];
        if gs.len() < 3 {
            continue;
        }
        let centre = *centres.entry(v).or_insert_with(|| {
            let c = gs.iter().fold([0.0; 3], |acc, &h| add(acc, at(p, h)));
            let c = scale(c, 1.0 / gs.len() as f64);
            let n = sem.normal.map(|_| {
                gs.iter()
                    .fold([0.0; 3], |acc, &h| add(acc, unit(vert_normal[&(p, h)])))
            });
            extra(v, c, n, &mut verts)
        });
        let (me, mv) = (copy[&(v, g)], mids[&(v, e)]);
        // A strip leaving this corner ran me -> mid; one arriving, mid -> me.
        fans.extend(if leaves {
            [mv, me, centre]
        } else {
            [me, mv, centre]
        });
    }
    indices.extend(fans);

    let mut out = Mesh {
        attrs: m.attrs.clone(),
        verts,
        indices,
    };
    drop_degenerate(&mut out, before_strips, sem.position, diag);
    out
}

/// The barycentric coordinates of `p` in triangle `t`, projected onto its plane.
fn barycentric(t: [V3; 3], p: V3) -> [f64; 3] {
    let (v0, v1, v2) = (sub(t[1], t[0]), sub(t[2], t[0]), sub(p, t[0]));
    let (d00, d01, d11) = (dot(v0, v0), dot(v0, v1), dot(v1, v1));
    let (d20, d21) = (dot(v2, v0), dot(v2, v1));
    let den = d00.mul_add(d11, -d01.powi(2));
    if den.abs() < f64::EPSILON {
        return [1.0, 0.0, 0.0];
    }
    let b = (d11 * d20 - d01 * d21) / den;
    let c = (d00 * d21 - d01 * d20) / den;
    [1.0 - b - c, b, c]
}

/// Drops the new triangles (from index `from` on) with no area: a strip's end at a point that
/// didn't move.
fn drop_degenerate(m: &mut Mesh, from: usize, position: usize, diag: f64) {
    let tiny = (diag * 1e-6).powi(2);
    let p = |v: u32| super::v3(m.get(v as usize, position));
    let keep: Vec<u32> = m.indices[from..]
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|t| {
            let c = cross(sub(p(t[1]), p(t[0])), sub(p(t[2]), p(t[0])));
            dot(c, c) > tiny
        })
        .flatten()
        .copied()
        .collect();
    m.indices.truncate(from);
    m.indices.extend(keep);
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::super::{Options, Point, edge, point, smooth, smooth_group};
    use crate::{Mesh, glb};

    fn bevelled(m: &Mesh, width: f32) -> Mesh {
        smooth(
            m,
            &Options {
                levels: 0,
                bevel: Some(width),
                ..Options::default()
            },
        )
    }

    /// Each edge by position, counted once a direction.
    fn directed(m: &Mesh) -> HashMap<(Point, Point), i32> {
        let mut n = HashMap::new();
        for t in m.indices.as_chunks::<3>().0 {
            for k in 0..3 {
                let (a, b) = (
                    point(m.get(t[k] as usize, 0)),
                    point(m.get(t[(k + 1) % 3] as usize, 0)),
                );
                *n.entry(edge(a, b)).or_insert(0) += if a < b { 1 } else { -1 };
            }
        }
        n
    }

    #[test]
    fn a_box_gets_a_closed_chamfer_on_every_edge_and_corner() {
        let m = glb::cube();
        let b = bevelled(&m, 0.05);
        // 12 faces' triangles, 12 edges of two half strips (two triangles each), 8 corners
        // of three groups (two triangles each).
        assert_eq!(b.triangle_count(), 12 + 12 * 4 + 8 * 6);
        // Closed and wound one way: every edge is crossed once each way.
        let d = directed(&b);
        assert!(d.values().all(|&n| n == 0), "a crack or a flipped triangle");
        // No point is left on a corner of the box, every point is inside it, and the faces
        // are still flat: a point on a face's plane is at least the bevel's inset from its
        // edges.
        for v in 0..b.vertex_count() {
            let p = b.get(v, 0);
            let c: Vec<f32> = p[..3].iter().map(|x| x.abs()).collect();
            assert!(c.iter().all(|&x| x <= 1.0 + 1e-5), "{p:?}");
            assert!(c.iter().filter(|&&x| x > 1.0 - 1e-5).count() <= 1, "{p:?}");
            let n = b.get(v, 1);
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((l - 1.0).abs() < 1e-4, "{n:?}");
            // The face index in the uv z is kept exactly, never blended.
            let z = b.get(v, 2)[2];
            assert!(z.fract() == 0.0 && (0.0..6.0).contains(&z), "{z}");
        }
        // The normals turn across the strip: some are between two faces'.
        assert!((0..b.vertex_count()).any(|v| {
            let n = b.get(v, 1);
            n[..3].iter().filter(|c| c.abs() > 0.5).count() >= 2
        }));
    }

    #[test]
    fn every_layout_gets_the_same_bevel() {
        let m = glb::cube();
        // The depth pass's layout: positions only, the same triangles.
        let mut depth = Mesh {
            attrs: vec![m.attrs[0]],
            verts: (0..m.vertex_count()).map(|v| m.get(v, 0)).collect(),
            indices: m.indices.clone(),
        };
        // Weld it as a depth pass would be: one vertex a position.
        let mut seen: HashMap<Point, u32> = HashMap::new();
        let mut verts = Vec::new();
        depth.indices = depth
            .indices
            .iter()
            .map(|&i| {
                let p = depth.verts[i as usize];
                *seen.entry(point(p)).or_insert_with(|| {
                    verts.push(p);
                    verts.len() as u32 - 1
                })
            })
            .collect();
        depth.verts = verts;
        let o = Options {
            levels: 1,
            bevel: Some(0.05),
            ..Options::default()
        };
        let out = smooth_group(&[&m, &depth], &o);
        let tris = |x: &Mesh| {
            let mut t: Vec<[Point; 3]> = x
                .indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|t| t.map(|i| point(x.get(i as usize, 0))))
                .collect();
            t.sort_unstable();
            t
        };
        assert_eq!(tris(&out[0]), tris(&out[1]));
    }

    #[test]
    fn a_flat_or_skinned_mesh_is_left_alone() {
        // A flat square: no hard edge inside, an open border.
        let m = Mesh {
            attrs: vec![0],
            verts: vec![
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
        };
        assert_eq!(bevelled(&m, 0.05), m);
        let cube = glb::cube();
        let skinned = smooth(
            &cube,
            &Options {
                levels: 0,
                bevel: Some(0.05),
                bones: Some(3),
                ..Options::default()
            },
        );
        assert_eq!(skinned, cube);
    }

    #[test]
    fn the_smooth_line_keeps_the_bevel() {
        let o = Options {
            bevel: Some(0.01),
            ..Options::default()
        };
        let line = crate::pack::smooth_line(&o);
        assert!(line.trim_end().ends_with(" - 0.01"), "{line}");
        let back = crate::pack::parse_smooth(line.trim_end().trim_start_matches("smooth "));
        assert_eq!(back.and_then(|o| o.bevel), Some(0.01));
        assert_eq!(back.and_then(|o| o.adaptive), None);
    }

    #[test]
    fn trailing_indices_do_not_shift_drop_degenerate() {
        let mut cube = glb::cube();
        cube.indices.push(0);
        let b = bevelled(&cube, 0.05);
        assert!(b.indices.len().is_multiple_of(3));
        assert_eq!(b.triangle_count(), 12 + 12 * 4 + 8 * 6);
        assert!(directed(&b).values().all(|&n| n == 0));

        // A mesh with no bevelled edges and a trailing index must not panic.
        let flat = Mesh {
            attrs: vec![0],
            verts: vec![
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
            ],
            indices: vec![0, 1, 2, 0, 2, 3, 0],
        };
        let bf = bevelled(&flat, 0.05);
        assert_eq!(bf.triangle_count(), 2);
        assert_eq!(bf.indices.len(), 6);
    }

    #[test]
    fn mirrored_mesh_keeps_outward_corner_normals() {
        let mut m = glb::cube();
        let slots = m.attrs.len();
        for v in 0..m.vertex_count() {
            m.verts[v * slots][0] = -m.verts[v * slots][0];
            m.verts[v * slots + 1][0] = -m.verts[v * slots + 1][0];
        }
        let b = bevelled(&m, 0.05);
        assert_eq!(b.triangle_count(), 12 + 12 * 4 + 8 * 6);
        assert!(directed(&b).values().all(|&n| n == 0));
        for v in 0..b.vertex_count() {
            let p = b.get(v, 0);
            let n = b.get(v, 1);
            let d = p[0] * n[0] + p[1] * n[1] + p[2] * n[2];
            assert!(d > 0.5, "inverted normal at {p:?}: {n:?}");
        }
    }
}
