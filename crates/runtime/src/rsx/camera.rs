//! A game's camera and object transforms, read from the vertex constants the draw observer
//! sees (`rsx_draw_info::vc`, `rsx_draw_engine.h`). Which constants hold what is the game's
//! (its [`Layout`]); this module does the arithmetic and keeps the latest camera for every
//! consumer (replacement shaders' `fx_params`, ray-traced shadows in world space).
//!
//! Transforms are rigid-ish 3x4 row matrices as the RSX vertex programs use them:
//! `out_i = dot(row_i.xyz, p) + row_i.w`.

use std::sync::Mutex;

/// Where a game keeps its camera in the vertex constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// The camera position in world space (w 1).
    pub cam: usize,
    /// The first of three world to view rows (rotation, translation in w).
    pub view: usize,
}

/// One frame's camera.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Camera {
    /// View to world rows: world_i = dot(row_i.xyz, view) + row_i.w (so the w are the
    /// camera position).
    pub view_to_world: [[f32; 4]; 3],
    /// World to view rows, as the game gave them.
    pub world_to_view: [[f32; 4]; 3],
    /// The camera position in world space, w 1.
    pub position: [f32; 4],
}

fn is_unit(v: [f32; 4]) -> bool {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (0.98..=1.02).contains(&l)
}

/// The camera in a draw's vertex constants, when the view rows are a rotation (rows of unit
/// length within 2%) and the position a finite point (w 1).
#[must_use]
pub fn from_constants(vc: &[[f32; 4]], layout: Layout) -> Option<Camera> {
    let position = *vc.get(layout.cam)?;
    let r = vc.get(layout.view..layout.view.checked_add(3)?)?;
    if position[3] != 1.0
        || !position.iter().all(|v| v.is_finite())
        || !r.iter().all(|row| is_unit(*row))
    {
        return None;
    }
    let col = |i: usize| [r[0][i], r[1][i], r[2][i], position[i]];
    Some(Camera {
        view_to_world: [col(0), col(1), col(2)],
        world_to_view: [r[0], r[1], r[2]],
        position,
    })
}

/// A 3x4 row transform applied to a point.
#[must_use]
pub fn apply(m: &[[f32; 4]; 3], p: [f32; 3]) -> [f32; 3] {
    m.map(|r| r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[3])
}

/// A 4x4 matrix by rows.
pub type Mat4 = [[f64; 4]; 4];

/// Rows x, y and w of a 4x4 by rows, as a shader takes them (three float4s).
pub type Rows3 = [[f32; 4]; 3];

/// The world to clip transform (four rows from `first`: x, y, z, w, with
/// `clip_i = dot(row_i.xyz, p) + row_i.w`). `None` without finite rows or with a zero w row.
#[must_use]
pub fn clip_rows(vc: &[[f32; 4]], first: usize) -> Option<Mat4> {
    let c = vc.get(first..first.checked_add(4)?)?;
    let m: Mat4 = std::array::from_fn(|r| c[r].map(f64::from));
    (m.iter().flatten().all(|v| v.is_finite()) && m[3][..3].iter().any(|v| *v != 0.0)).then_some(m)
}

/// `m`'s inverse (Gauss-Jordan with partial pivoting), `None` when it is singular.
#[must_use]
pub fn invert(m: &Mat4) -> Option<Mat4> {
    let mut a = *m;
    let mut inv: Mat4 =
        std::array::from_fn(|i| std::array::from_fn(|j| f64::from(u8::from(i == j))));
    for col in 0..4 {
        let piv = (col..4).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))?;
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        inv.swap(col, piv);
        let d = a[col][col];
        for j in 0..4 {
            a[col][j] /= d;
            inv[col][j] /= d;
        }
        for r in (0..4).filter(|&r| r != col) {
            let f = a[r][col];
            for j in 0..4 {
                a[r][j] -= f * a[col][j];
                inv[r][j] -= f * inv[col][j];
            }
        }
    }
    Some(inv)
}

/// Rows x, y and w of `last * inverse(now)` of two frames' [`clip_rows`]: a pixel's normalised
/// device coordinates and depth this frame, `(x, y, z, 1)`, to its homogeneous clip position last
/// frame, so a temporal pass finds where each pixel's picture was (exact for still geometry under
/// any camera turn, move or zoom). `None` when `now` can't be inverted.
#[must_use]
pub fn reprojection(last: &Mat4, now: &Mat4) -> Option<Rows3> {
    let inv = invert(now)?;
    let h: Rows3 = [0, 1, 3].map(|i| {
        std::array::from_fn(|j| (0..4).map(|k| last[i][k] * inv[k][j]).sum::<f64>() as f32)
    });
    h.iter().flatten().all(|v| v.is_finite()).then_some(h)
}

static LATEST: Mutex<Option<Camera>> = Mutex::new(None);

/// Stores this frame's camera (from the game's draw observer).
pub fn publish(c: Camera) {
    *LATEST
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(c);
}

/// The last camera published.
#[must_use]
pub fn latest() -> Option<Camera> {
    *LATEST
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reprojection_finds_where_a_point_was_last_frame() {
        // A camera looking down +z, focal lengths 2 and 3, depth z/w = 1 - 0.1/w, turned about y
        // and moved between the frames, in world to clip rows as a vertex program has them.
        let rows = |yaw: f32, x: f32| -> [[f32; 4]; 4] {
            let (s, c) = yaw.sin_cos();
            let w = [s, 0.0, c, 7.0 - x * s];
            [
                [2.0 * c, 0.0, -2.0 * s, 5.0 - 2.0 * x * c],
                [0.0, 3.0, 0.0, -1.0],
                [w[0], w[1], w[2], w[3] - 0.1],
                w,
            ]
        };
        let (last, now) = (rows(0.0, 0.0), rows(0.1, 0.5));
        let p = [0.3f32, -0.2, 4.0];
        let ndc = |m: &[[f32; 4]; 4]| -> [f32; 3] {
            let c = m.map(|r| f64::from(r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[3]));
            [c[0] / c[3], c[1] / c[3], c[2] / c[3]].map(|v| v as f32)
        };
        let (n, l) = (ndc(&now), ndc(&last));
        let h = reprojection(&clip_rows(&last, 0).unwrap(), &clip_rows(&now, 0).unwrap()).unwrap();
        let q: [f32; 3] = h.map(|r| r[0] * n[0] + r[1] * n[1] + r[2] * n[2] + r[3]);
        assert!((q[0] / q[2] - l[0]).abs() < 1e-3 && (q[1] / q[2] - l[1]).abs() < 1e-3);
        assert!(reprojection(&clip_rows(&last, 0).unwrap(), &[[0.0; 4]; 4]).is_none());
        assert!(clip_rows(&[[0.0; 4]; 4], 0).is_none());
        assert!(clip_rows(&last, 1).is_none());
    }

    #[test]
    fn a_world_point_goes_to_view_and_back() {
        // A Crack in Time's Great Clock capture: c7 and c25..c27.
        let mut vc = [[0.0f32; 4]; 32];
        vc[7] = [-258.1069, 75.75676, -31.401907, 1.0];
        vc[25] = [-0.999965, -0.000_004_2, 0.008_361_816, -257.835];
        vc[26] = [-0.000_004_5, 1.0, -0.000_033_3, -75.758_965];
        vc[27] = [-0.008_360_979, -0.000_033_3, -0.999_965_1, -33.556_316];
        let c = from_constants(&vc, Layout { cam: 7, view: 25 }).unwrap();
        let x = [10.0, -3.0, 40.0];
        let back = apply(&c.view_to_world, apply(&c.world_to_view, x));
        for i in 0..3 {
            assert!((back[i] - x[i]).abs() < 0.05, "{back:?}");
        }
        // The camera sits at the view origin.
        let o = apply(&c.world_to_view, [vc[7][0], vc[7][1], vc[7][2]]);
        assert!(o.iter().all(|v| v.abs() < 0.05), "{o:?}");
        vc[25][0] = 3.0;
        assert!(from_constants(&vc, Layout { cam: 7, view: 25 }).is_none());
    }
}
