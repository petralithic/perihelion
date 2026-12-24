//! Per-draw cluster selection for virtualized meshes: which clusters of a [`Clustered`] mesh a
//! draw takes, from the draw's object-to-clip matrix.
//!
//! The matrix comes from the game's vertex constants: its view-projection's four rows and, when
//! the game has one, the draw's model matrix (three rows), at registers the game names
//! ([`object_to_clip`]). A cluster is drawn when
//! - its own error projects to at most `tau` pixels and its group's over it (the DAG cut);
//! - its culling sphere is inside the frustum's side planes and in front of the eye;
//! - its normal cone doesn't face wholly away from the eye.
//!
//! Selected clusters become `(first index, index count)` pieces of the mesh's index block,
//! neighbours merged, for the backend's `draw_cached_ranges`. This is the CPU form of the
//! design's cull pass; the GPU form with the depth pyramid follows it.

use crate::cluster::Cluster;

/// A draw's view of a mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    /// Object to clip space, row by row (`clip[i] = dot(rows[i], (p, 1))`).
    pub rows: [[f32; 4]; 4],
    /// Half the viewport's height in pixels.
    pub half_height: f32,
}

fn mul_rows(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

/// The object-to-clip matrix from vertex constants `c` (float4 registers): the
/// view-projection's rows at `vp..vp + 4`, times the model matrix's rows at `model..model + 3`
/// (with `0 0 0 1` below) when there is one. `None` when a register is past `c` or a value
/// isn't finite.
#[must_use]
pub fn object_to_clip(c: &[[f32; 4]], vp: u32, model: Option<u32>) -> Option<[[f32; 4]; 4]> {
    let row = |r: u32| c.get(r as usize).copied();
    let v = [row(vp)?, row(vp + 1)?, row(vp + 2)?, row(vp + 3)?];
    let m = match model {
        Some(m) => mul_rows(
            &v,
            &[row(m)?, row(m + 1)?, row(m + 2)?, [0.0, 0.0, 0.0, 1.0]],
        ),
        None => v,
    };
    m.iter().flatten().all(|x| x.is_finite()).then_some(m)
}

const fn dot4(r: [f32; 4], p: [f32; 3]) -> f32 {
    r[0].mul_add(p[0], r[1].mul_add(p[1], r[2].mul_add(p[2], r[3])))
}

fn len3(r: [f32; 4]) -> f32 {
    r[0].mul_add(r[0], r[1].mul_add(r[1], r[2] * r[2])).sqrt()
}

/// The eye in object space: where clip x, y and w are all zero. `None` for a degenerate
/// matrix (no single point).
fn eye(rows: &[[f32; 4]; 4]) -> Option<[f32; 3]> {
    let (a, b, c) = (rows[0], rows[1], rows[3]);
    let m = [[a[0], a[1], a[2]], [b[0], b[1], b[2]], [c[0], c[1], c[2]]];
    let rhs = [-a[3], -b[3], -c[3]];
    let det = |m: [[f32; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(m);
    if d.abs() < 1e-12 {
        return None;
    }
    let mut out = [0.0; 3];
    for (k, o) in out.iter_mut().enumerate() {
        let mut mk = m;
        for i in 0..3 {
            mk[i][k] = rhs[i];
        }
        *o = det(mk) / d;
    }
    Some(out)
}

/// What [`cut`] reuses from draw to draw.
#[derive(Clone, Debug, Default)]
pub struct Scratch {
    pub ranges: Vec<u32>,
}

/// The clusters `view` draws at `tau` pixels of error, as merged `(first, count)` index pieces
/// in `s.ranges`; returns the triangles drawn.
pub fn cut(clusters: &[Cluster], view: &View, tau: f32, s: &mut Scratch) -> usize {
    s.ranges.clear();
    let r = &view.rows;
    // Object units to pixels at clip w = 1, and how fast w grows with distance.
    let scale = len3(r[0]).max(len3(r[1])) * view.half_height;
    let w_rate = len3(r[3]);
    let px = |c: [f32; 3], rad: f32, e: f32| {
        if e >= f32::MAX {
            return f32::INFINITY;
        }
        let w = rad.mul_add(-w_rate, dot4(r[3], c)).max(1e-4);
        e * scale / w
    };
    let planes = [0usize, 1].map(|i| {
        [
            [
                r[3][0] + r[i][0],
                r[3][1] + r[i][1],
                r[3][2] + r[i][2],
                r[3][3] + r[i][3],
            ],
            [
                r[3][0] - r[i][0],
                r[3][1] - r[i][1],
                r[3][2] - r[i][2],
                r[3][3] - r[i][3],
            ],
        ]
    });
    let eye = eye(r);
    let mut tris = 0;
    for c in clusters {
        if !(px(c.parent_center, c.parent_radius, c.parent_error) > tau
            && px(c.lod_center, c.lod_radius, c.lod_error) <= tau)
        {
            continue;
        }
        let outside = planes
            .iter()
            .flatten()
            .chain(std::iter::once(&r[3]))
            .any(|p| dot4(*p, c.center) < -c.radius * len3(*p));
        if outside {
            continue;
        }
        if let Some(e) = eye
            && c.cone[3] < 1.0
        {
            let d = [c.center[0] - e[0], c.center[1] - e[1], c.center[2] - e[2]];
            let dl = d[0].mul_add(d[0], d[1].mul_add(d[1], d[2] * d[2])).sqrt();
            let along = d[0].mul_add(c.cone[0], d[1].mul_add(c.cone[1], d[2] * c.cone[2]));
            if along >= c.cone[3].mul_add(dl, c.radius) {
                continue;
            }
        }
        tris += c.count as usize;
        let (first, count) = (3 * c.first, 3 * c.count);
        match s.ranges.as_mut_slice() {
            [.., f, n] if *f + *n == first => *n += count,
            _ => s.ranges.extend([first, count]),
        }
    }
    tris
}

/// The error threshold for the next frame: `tau` raised while a frame draws more than
/// `budget` triangles, lowered back toward `base` while it draws under 80% of it, always
/// within `base` to 8 times `base`.
#[must_use]
pub fn steer(tau: f32, base: f32, drawn: usize, budget: usize) -> f32 {
    let next = if drawn > budget {
        tau * 1.25
    } else if drawn * 5 < budget * 4 {
        tau / 1.1
    } else {
        tau
    };
    next.clamp(base, base * 8.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A perspective camera at the origin looking down +z (D3D-style clip w = z), 90 degrees.
    fn camera() -> [[f32; 4]; 4] {
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -0.1],
            [0.0, 0.0, 1.0, 0.0],
        ]
    }

    /// Two levels of one patch at `z`: four base clusters (error 0) under one coarse one.
    fn patch(z: f32, coarse_error: f32) -> Vec<Cluster> {
        let mut v: Vec<Cluster> = (0..4u32)
            .map(|i| Cluster {
                center: [0.0, 0.0, z],
                radius: 1.0,
                lod_center: [0.0, 0.0, z],
                lod_radius: 1.0,
                lod_error: 0.0,
                parent_center: [0.0, 0.0, z],
                parent_radius: 1.0,
                parent_error: coarse_error,
                first: i * 10,
                count: 10,
                cone: [0.0, 0.0, 0.0, 1.0],
            })
            .collect();
        v.push(Cluster {
            center: [0.0, 0.0, z],
            radius: 1.0,
            lod_center: [0.0, 0.0, z],
            lod_radius: 1.0,
            lod_error: coarse_error,
            parent_center: [0.0, 0.0, z],
            parent_radius: 1.0,
            parent_error: f32::MAX,
            first: 40,
            count: 10,
            cone: [0.0, 0.0, 0.0, 1.0],
        });
        v
    }

    #[test]
    fn near_draws_the_base_and_far_the_coarse_level() {
        let view = View {
            rows: camera(),
            half_height: 500.0,
        };
        let mut s = Scratch::default();
        // Error 0.01 at distance 5 is 1.25 px (over 1): the base, merged into one piece.
        assert_eq!(cut(&patch(5.0, 0.01), &view, 1.0, &mut s), 40);
        assert_eq!(s.ranges, vec![0, 120]);
        // At distance 100 it is about 0.05 px: the coarse cluster alone.
        assert_eq!(cut(&patch(100.0, 0.01), &view, 1.0, &mut s), 10);
        assert_eq!(s.ranges, vec![120, 30]);
    }

    #[test]
    fn clusters_outside_the_frustum_or_behind_are_dropped() {
        let view = View {
            rows: camera(),
            half_height: 500.0,
        };
        let mut s = Scratch::default();
        assert_eq!(cut(&patch(-10.0, 0.01), &view, 1.0, &mut s), 0);
        let mut side = patch(5.0, 0.01);
        for c in &mut side {
            c.center = [50.0, 0.0, 5.0];
        }
        assert_eq!(cut(&side, &view, 1.0, &mut s), 0);
        assert_eq!(s.ranges, Vec::<u32>::new());
    }

    #[test]
    fn a_cone_facing_away_is_dropped() {
        let view = View {
            rows: camera(),
            half_height: 500.0,
        };
        let mut s = Scratch::default();
        let mut away = patch(5.0, 0.01);
        for c in &mut away {
            // Every triangle faces +z, away from the eye at the origin.
            c.cone = [0.0, 0.0, 1.0, 0.5];
        }
        assert_eq!(cut(&away, &view, 1.0, &mut s), 0);
        for c in &mut away {
            c.cone = [0.0, 0.0, -1.0, 0.5];
        }
        assert_eq!(cut(&away, &view, 1.0, &mut s), 40);
    }

    #[test]
    fn the_matrix_comes_from_the_constants() {
        let mut c = vec![[0.0f32; 4]; 16];
        c[4..8].copy_from_slice(&camera());
        // A model matrix moving the object 5 along z.
        c[10] = [1.0, 0.0, 0.0, 0.0];
        c[11] = [0.0, 1.0, 0.0, 0.0];
        c[12] = [0.0, 0.0, 1.0, 5.0];
        let m = object_to_clip(&c, 4, Some(10)).unwrap();
        assert!((dot4(m[3], [0.0, 0.0, 0.0]) - 5.0).abs() < 1e-6);
        assert_eq!(object_to_clip(&c, 4, None), Some(camera()));
        assert_eq!(object_to_clip(&c, 14, None), None);
        assert_eq!(
            eye(&m).map(|e| e.map(|x| (x * 1e3).round())),
            Some([0.0, 0.0, -5000.0])
        );
    }

    #[test]
    fn steering_holds_the_budget() {
        assert!((steer(1.0, 1.0, 2000, 1000) - 1.25).abs() < 1e-6);
        assert!((steer(2.0, 1.0, 100, 1000) - 2.0 / 1.1).abs() < 1e-6);
        assert!((steer(1.0, 1.0, 100, 1000) - 1.0).abs() < 1e-6);
        assert!((steer(8.0, 1.0, 5000, 1000) - 8.0).abs() < 1e-6);
        assert!((steer(1.5, 1.0, 900, 1000) - 1.5).abs() < 1e-6);
    }
}
