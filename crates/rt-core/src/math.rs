//! The little geometry the builder and the reference tracer need: 3-vectors, boxes and affine
//! transforms. Plain arrays so the types cross the GPU boundary without conversion.

/// A 3-vector.
pub type V3 = [f32; 3];

#[inline]
#[must_use]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
#[must_use]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
#[must_use]
pub fn scale(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
#[must_use]
pub fn dot(a: V3, b: V3) -> f32 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

#[inline]
#[must_use]
pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1].mul_add(b[2], -(a[2] * b[1])),
        a[2].mul_add(b[0], -(a[0] * b[2])),
        a[0].mul_add(b[1], -(a[1] * b[0])),
    ]
}

#[inline]
#[must_use]
pub fn normalize(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    if l > 0.0 { scale(a, 1.0 / l) } else { a }
}

/// An axis-aligned box. The empty box has `min > max` and unions correctly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: V3,
    pub max: V3,
}

impl Default for Aabb {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    #[inline]
    #[must_use]
    pub const fn point(p: V3) -> Self {
        Self { min: p, max: p }
    }

    #[inline]
    pub fn grow(&mut self, p: V3) {
        for k in 0..3 {
            self.min[k] = self.min[k].min(p[k]);
            self.max[k] = self.max[k].max(p[k]);
        }
    }

    #[inline]
    pub fn merge(&mut self, b: &Self) {
        for k in 0..3 {
            self.min[k] = self.min[k].min(b.min[k]);
            self.max[k] = self.max[k].max(b.max[k]);
        }
    }

    #[inline]
    #[must_use]
    pub fn union(mut self, b: &Self) -> Self {
        self.merge(b);
        self
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.min[0] > self.max[0] || self.min[1] > self.max[1] || self.min[2] > self.max[2]
    }

    /// Half the surface area (the SAH only needs ratios). 0 for the empty box.
    #[inline]
    #[must_use]
    pub fn half_area(&self) -> f32 {
        if self.is_empty() {
            return 0.0;
        }
        let d = sub(self.max, self.min);
        d[0].mul_add(d[1], d[2] * (d[0] + d[1]))
    }

    #[inline]
    #[must_use]
    pub fn center(&self) -> V3 {
        scale(add(self.min, self.max), 0.5)
    }
}

/// A row-major 3x4 affine transform (the last row is 0 0 0 1), as GPUs take instances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine(pub [[f32; 4]; 3]);

impl Default for Affine {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Affine {
    pub const IDENTITY: Self = Self([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]);

    #[must_use]
    pub const fn translation(t: V3) -> Self {
        Self([
            [1.0, 0.0, 0.0, t[0]],
            [0.0, 1.0, 0.0, t[1]],
            [0.0, 0.0, 1.0, t[2]],
        ])
    }

    #[must_use]
    pub const fn point(&self, p: V3) -> V3 {
        let m = &self.0;
        [
            m[0][0].mul_add(p[0], m[0][1].mul_add(p[1], m[0][2].mul_add(p[2], m[0][3]))),
            m[1][0].mul_add(p[0], m[1][1].mul_add(p[1], m[1][2].mul_add(p[2], m[1][3]))),
            m[2][0].mul_add(p[0], m[2][1].mul_add(p[1], m[2][2].mul_add(p[2], m[2][3]))),
        ]
    }

    #[must_use]
    pub fn vector(&self, v: V3) -> V3 {
        let m = &self.0;
        [
            m[0][0].mul_add(v[0], m[0][1].mul_add(v[1], m[0][2] * v[2])),
            m[1][0].mul_add(v[0], m[1][1].mul_add(v[1], m[1][2] * v[2])),
            m[2][0].mul_add(v[0], m[2][1].mul_add(v[1], m[2][2] * v[2])),
        ]
    }

    /// The box around this transform of `b` (Arvo's method).
    #[must_use]
    pub fn aabb(&self, b: &Aabb) -> Aabb {
        if b.is_empty() {
            return Aabb::EMPTY;
        }
        let m = &self.0;
        let mut out = Aabb {
            min: [m[0][3], m[1][3], m[2][3]],
            max: [m[0][3], m[1][3], m[2][3]],
        };
        for i in 0..3 {
            for j in 0..3 {
                let e = m[i][j] * b.min[j];
                let f = m[i][j] * b.max[j];
                out.min[i] += e.min(f);
                out.max[i] += e.max(f);
            }
        }
        out
    }

    /// The inverse, or `None` when the 3x3 part is singular.
    #[must_use]
    pub fn inverse(&self) -> Option<Self> {
        let m = &self.0;
        let a = [
            [m[0][0], m[0][1], m[0][2]],
            [m[1][0], m[1][1], m[1][2]],
            [m[2][0], m[2][1], m[2][2]],
        ];
        let c0 = cross([a[0][1], a[1][1], a[2][1]], [a[0][2], a[1][2], a[2][2]]);
        let det = a[0][0].mul_add(c0[0], a[1][0].mul_add(c0[1], a[2][0] * c0[2]));
        if det.abs() < 1e-30 || !det.is_finite() {
            return None;
        }
        let r = 1.0 / det;
        // Rows of the inverse are the cross products of the columns.
        let col = |j: usize| [a[0][j], a[1][j], a[2][j]];
        let r0 = scale(cross(col(1), col(2)), r);
        let r1 = scale(cross(col(2), col(0)), r);
        let r2 = scale(cross(col(0), col(1)), r);
        let t = [m[0][3], m[1][3], m[2][3]];
        Some(Self([
            [r0[0], r0[1], r0[2], -dot(r0, t)],
            [r1[0], r1[1], r1[2], -dot(r1, t)],
            [r2[0], r2[1], r2[2], -dot(r2, t)],
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_round_trips() {
        let m = Affine([
            [0.0, -2.0, 0.0, 3.0],
            [1.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 0.5, 7.0],
        ]);
        let inv = m.inverse().unwrap();
        let p = [0.3, -4.0, 2.5];
        let q = inv.point(m.point(p));
        for k in 0..3 {
            assert!((p[k] - q[k]).abs() < 1e-5, "{p:?} {q:?}");
        }
    }

    #[test]
    fn transformed_box_contains_transformed_corners() {
        let m = Affine([
            [0.6, -0.8, 0.0, 1.0],
            [0.8, 0.6, 0.0, 2.0],
            [0.0, 0.0, 1.0, 3.0],
        ]);
        let b = Aabb {
            min: [-1.0, -2.0, -3.0],
            max: [1.0, 2.0, 3.0],
        };
        let t = m.aabb(&b);
        for i in 0..8 {
            let c = [
                if i & 1 == 0 { b.min[0] } else { b.max[0] },
                if i & 2 == 0 { b.min[1] } else { b.max[1] },
                if i & 4 == 0 { b.min[2] } else { b.max[2] },
            ];
            let p = m.point(c);
            for k in 0..3 {
                assert!(p[k] >= t.min[k] - 1e-5 && p[k] <= t.max[k] + 1e-5);
            }
        }
    }
}
