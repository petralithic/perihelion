//! The CPU reference: the same two-level traversal as `ph_rt_sw.hlsli`, over the same packed
//! buffers. Tests check the GPU against it, and a CPU-only caller (a tool, a bake, a platform
//! with no usable GPU compute) can trace with it directly.

use crate::abi::{GpuInstance, GpuTri, INST_MASK};
use crate::bvh::{INVALID, LEAF, Node4, WIDTH, leaf_range};
use crate::math::{V3, cross, dot};
use crate::scene::GpuView;

/// A ray. `d` need not be normalised; `t` is in units of `d`.
#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub o: V3,
    pub tmin: f32,
    pub d: V3,
    pub tmax: f32,
}

/// The nearest hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub t: f32,
    /// Barycentrics of corners 1 and 2.
    pub u: f32,
    pub v: f32,
    pub prim: u32,
    pub instance: u32,
    pub user: u32,
    pub material: u32,
}

/// Möller-Trumbore, both sides. Returns `(t, u, v)`.
#[inline]
fn tri_hit(tri: &GpuTri, o: V3, d: V3, tmin: f32, tmax: f32) -> Option<(f32, f32, f32)> {
    let e1 = [tri.e1[0], tri.e1[1], tri.e1[2]];
    let e2 = [tri.e2[0], tri.e2[1], tri.e2[2]];
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det.abs() < 1e-20 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    let s = [o[0] - tri.v0[0], o[1] - tri.v0[1], o[2] - tri.v0[2]];
    let u = dot(s, p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(s, e1);
    let v = dot(d, q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot(e2, q) * inv;
    (t > tmin && t < tmax).then_some((t, u, v))
}

#[inline]
fn inv_dir(d: V3) -> V3 {
    let f = |x: f32| {
        if x.abs() < 1e-30 {
            1e30f32.copysign(x)
        } else {
            1.0 / x
        }
    };
    [f(d[0]), f(d[1]), f(d[2])]
}

/// Slab test of the four children; returns the entry distance or infinity.
#[inline]
fn boxes(n: &Node4, o: V3, id: V3, tmin: f32, tmax: f32) -> [f32; WIDTH] {
    let mut out = [f32::INFINITY; WIDTH];
    for i in 0..WIDTH {
        let tx0 = (n.min_x[i] - o[0]) * id[0];
        let tx1 = (n.max_x[i] - o[0]) * id[0];
        let ty0 = (n.min_y[i] - o[1]) * id[1];
        let ty1 = (n.max_y[i] - o[1]) * id[1];
        let tz0 = (n.min_z[i] - o[2]) * id[2];
        let tz1 = (n.max_z[i] - o[2]) * id[2];
        let near = tx0.min(tx1).max(ty0.min(ty1)).max(tz0.min(tz1)).max(tmin);
        let far = tx0.max(tx1).min(ty0.max(ty1)).min(tz0.max(tz1)).min(tmax);
        if near <= far {
            out[i] = near;
        }
    }
    out
}

/// Visits a tree's leaves front to back, calling `leaf(first, count, &mut tmax)`; returns
/// early when `leaf` returns true.
fn walk(
    nodes: &[Node4],
    base: u32,
    o: V3,
    d: V3,
    tmin: f32,
    tmax: &mut f32,
    mut leaf: impl FnMut(u32, u32, &mut f32) -> bool,
) -> bool {
    let id = inv_dir(d);
    let mut stack = [0u32; 64];
    let mut sp = 1usize;
    stack[0] = 0;
    while sp > 0 {
        sp -= 1;
        let n = &nodes[(base + stack[sp]) as usize];
        let t = boxes(n, o, id, tmin, *tmax);
        // Leaves near to far now; inner nodes pushed far to near so the nearest pops first.
        let mut order = [0usize, 1, 2, 3];
        order.sort_by(|&a, &b| t[a].total_cmp(&t[b]));
        for &i in &order {
            let c = n.child[i];
            if t[i] < *tmax && c != INVALID && c & LEAF != 0 {
                let (first, count) = leaf_range(c);
                if leaf(first, count, tmax) {
                    return true;
                }
            }
        }
        for &i in order.iter().rev() {
            let c = n.child[i];
            if t[i] < *tmax && c != INVALID && c & LEAF == 0 && sp < stack.len() {
                stack[sp] = c;
                sp += 1;
            }
        }
    }
    false
}

fn object_ray(inst: &GpuInstance, o: V3, d: V3) -> (V3, V3) {
    let m = &inst.world_to_object;
    let p = |r: &[f32; 4]| r[0].mul_add(o[0], r[1].mul_add(o[1], r[2].mul_add(o[2], r[3])));
    let v = |r: &[f32; 4]| r[0].mul_add(d[0], r[1].mul_add(d[1], r[2] * d[2]));
    (
        [p(&m[0]), p(&m[1]), p(&m[2])],
        [v(&m[0]), v(&m[1]), v(&m[2])],
    )
}

/// The nearest hit along `ray` among instances whose mask shares a bit with `mask`.
#[must_use]
pub fn closest(s: &GpuView<'_>, ray: &Ray, mask: u32) -> Option<Hit> {
    if s.instances.is_empty() {
        return None;
    }
    let mut best: Option<Hit> = None;
    let mut tmax = ray.tmax;
    walk(
        s.tlas_nodes,
        0,
        ray.o,
        ray.d,
        ray.tmin,
        &mut tmax,
        |first, count, tmax| {
            for ii in first..first + count {
                let inst = &s.instances[ii as usize];
                if inst.flags & INST_MASK & mask == 0 {
                    continue;
                }
                let (o, d) = object_ray(inst, ray.o, ray.d);
                let mut tm = *tmax;
                walk(
                    s.blas_nodes,
                    inst.node_base,
                    o,
                    d,
                    ray.tmin,
                    &mut tm,
                    |f, c, tm| {
                        for k in f..f + c {
                            let tri = &s.tris[(inst.tri_base + k) as usize];
                            if let Some((t, u, v)) = tri_hit(tri, o, d, ray.tmin, *tm) {
                                *tm = t;
                                let prim = tri.prim();
                                best = Some(Hit {
                                    t,
                                    u,
                                    v,
                                    prim,
                                    instance: ii,
                                    user: inst.user,
                                    material: s.attrs[(inst.tri_base + prim) as usize][0],
                                });
                            }
                        }
                        false
                    },
                );
                *tmax = tm;
            }
            false
        },
    );
    best
}

/// Whether anything blocks `ray` (shadows, occlusion).
#[must_use]
pub fn any(s: &GpuView<'_>, ray: &Ray, mask: u32) -> bool {
    if s.instances.is_empty() {
        return false;
    }
    let mut tmax = ray.tmax;
    walk(
        s.tlas_nodes,
        0,
        ray.o,
        ray.d,
        ray.tmin,
        &mut tmax,
        |first, count, tmax| {
            for ii in first..first + count {
                let inst = &s.instances[ii as usize];
                if inst.flags & INST_MASK & mask == 0 {
                    continue;
                }
                let (o, d) = object_ray(inst, ray.o, ray.d);
                let mut tm = *tmax;
                let hit = walk(
                    s.blas_nodes,
                    inst.node_base,
                    o,
                    d,
                    ray.tmin,
                    &mut tm,
                    |f, c, tm| {
                        (f..f + c).any(|k| {
                            tri_hit(&s.tris[(inst.tri_base + k) as usize], o, d, ray.tmin, *tm)
                                .is_some()
                        })
                    },
                );
                if hit {
                    return true;
                }
            }
            false
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Affine;
    use crate::scene::{Materials, MeshData, MeshFlags, MeshKind, Scene, Settings};

    /// A unit quad in z = 0 from (0,0) to (1,1), two triangles.
    const QUAD: [V3; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    const QUAD_IDX: [u32; 6] = [0, 1, 2, 0, 2, 3];

    fn brute(tris: &[[V3; 3]], o: V3, d: V3) -> Option<f32> {
        let mut best: Option<f32> = None;
        for (i, t) in tris.iter().enumerate() {
            let g = GpuTri::new(t, i as u32);
            if let Some((t, _, _)) = tri_hit(&g, o, d, 0.0, best.unwrap_or(f32::INFINITY)) {
                best = Some(t);
            }
        }
        best
    }

    #[test]
    fn instances_place_meshes_and_report_who_was_hit() {
        let mut s = Scene::new(Settings::default());
        s.begin_frame();
        let mats = [7u32, 9];
        let q = s.mesh(1, MeshKind::Static, MeshFlags::default(), || MeshData {
            positions: &QUAD,
            indices: Some(&QUAD_IDX),
            uvs: None,
            materials: Materials::PerTriangle(&mats),
        });
        s.add_instance(q, Affine::translation([0.0, 0.0, 5.0]), 1, 100);
        s.add_instance(q, Affine::translation([0.0, 0.0, 2.0]), 2, 200);
        let st = s.end_frame();
        assert_eq!(st.instances, 2);
        let v = s.gpu();
        let down = Ray {
            o: [0.75, 0.25, 10.0],
            tmin: 0.0,
            d: [0.0, 0.0, -1.0],
            tmax: 100.0,
        };
        let h = closest(&v, &down, 0xff).unwrap();
        assert!((h.t - 5.0).abs() < 1e-5);
        assert_eq!((h.user, h.material), (100, 7));
        let h = closest(&v, &down, 2).unwrap();
        assert!((h.t - 8.0).abs() < 1e-5);
        assert_eq!(h.user, 200);
        let other_tri = Ray {
            o: [0.25, 0.75, 10.0],
            ..down
        };
        assert_eq!(closest(&v, &other_tri, 1).unwrap().material, 9);
        assert!(any(&v, &down, 0xff));
        assert!(!any(&v, &Ray { tmax: 4.0, ..down }, 0xff));
        assert!(!any(
            &v,
            &Ray {
                o: [2.0, 2.0, 10.0],
                ..down
            },
            0xff
        ));
    }

    #[test]
    fn matches_brute_force_on_a_random_soup() {
        let mut seed = 0x1234_5678u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32).mul_add(2.0, -1.0)
        };
        let mut pos = Vec::new();
        for _ in 0..3000 {
            let c = [rnd() * 10.0, rnd() * 10.0, rnd() * 10.0];
            for _ in 0..3 {
                pos.push([c[0] + rnd(), c[1] + rnd(), c[2] + rnd()]);
            }
        }
        let tris: Vec<[V3; 3]> = pos.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
        let mut s = Scene::new(Settings::default());
        s.begin_frame();
        let m = s.mesh(5, MeshKind::Static, MeshFlags::default(), || MeshData {
            positions: &pos,
            indices: None,
            uvs: None,
            materials: Materials::One(0),
        });
        // A rotated, scaled, moved instance: rays go through the inverse.
        let xf = Affine([
            [0.0, -2.0, 0.0, 3.0],
            [2.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 2.0, 7.0],
        ]);
        s.add_instance(m, xf, 1, 0);
        s.end_frame();
        let v = s.gpu();
        let mut hits = 0;
        for _ in 0..2000 {
            let o = [rnd() * 40.0, rnd() * 40.0, rnd() * 40.0];
            let d = [rnd(), rnd(), rnd()];
            let r = Ray {
                o,
                tmin: 0.0,
                d,
                tmax: f32::INFINITY,
            };
            let got = closest(&v, &r, 1).map(|h| h.t);
            let inv = xf.inverse().unwrap();
            let want = brute(&tris, inv.point(o), inv.vector(d));
            match (got, want) {
                (Some(a), Some(b)) => {
                    assert!((a - b).abs() <= 1e-3 * b.abs().max(1.0), "{a} {b}");
                    hits += 1;
                }
                (None, None) => {}
                _ => panic!("{got:?} vs {want:?}"),
            }
            assert_eq!(any(&v, &r, 1), want.is_some());
        }
        assert!(hits > 100, "the test should hit something: {hits}");
    }

    #[test]
    fn deforming_meshes_refit_and_rebuild() {
        let mut s = Scene::new(Settings::default());
        s.begin_frame();
        let m = s.mesh(9, MeshKind::Deforming, MeshFlags::default(), || MeshData {
            positions: &QUAD,
            indices: Some(&QUAD_IDX),
            uvs: None,
            materials: Materials::One(1),
        });
        s.add_instance(m, Affine::IDENTITY, 1, 0);
        s.end_frame();
        let ray = Ray {
            o: [0.5, 0.5, 10.0],
            tmin: 0.0,
            d: [0.0, 0.0, -1.0],
            tmax: 100.0,
        };
        assert!((closest(&s.gpu(), &ray, 1).unwrap().t - 10.0).abs() < 1e-5);
        // Lift it to z = 4.
        s.begin_frame();
        let lifted: Vec<V3> = QUAD.iter().map(|p| [p[0], p[1], 4.0]).collect();
        s.update_positions(m, &lifted);
        s.add_instance(m, Affine::IDENTITY, 1, 0);
        let st = s.end_frame();
        assert_eq!(st.refits + st.rebuilds, 1);
        assert!((closest(&s.gpu(), &ray, 1).unwrap().t - 6.0).abs() < 1e-5);
        assert_ne!(s.take_dirty().tris.len(), 0);
    }

    #[test]
    fn unused_meshes_are_evicted_and_their_space_reused() {
        let mut s = Scene::new(Settings {
            evict_after: 2,
            ..Settings::default()
        });
        for f in 0..6u64 {
            s.begin_frame();
            let m = s.mesh(f, MeshKind::Static, MeshFlags::default(), || MeshData {
                positions: &QUAD,
                indices: Some(&QUAD_IDX),
                uvs: None,
                materials: Materials::One(0),
            });
            s.add_instance(m, Affine::IDENTITY, 1, 0);
            s.end_frame();
        }
        let (_, nodes_len, used, tris_len) = s.occupancy();
        assert!(used <= 8 && tris_len <= 10, "{used} of {tris_len}");
        assert!(nodes_len <= 5);
    }
}
