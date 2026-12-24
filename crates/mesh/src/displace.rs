//! Displacement from normal maps: the points subdivision adds are pushed along the normal by
//! a height recovered from the surface's own normal map, so the bumps the normal map only
//! shades (seams, panel lines, fabric folds) gain real relief up close.
//!
//! The height comes from integrating the normal map's slopes ([`height_from_normals`]): a
//! tangent-space normal `(x, y, z)` has slopes `-x/z` and `-y/z`, and the height whose
//! gradient best matches them is a Poisson solve, done coarse to fine with wraparound (the
//! textures tile). It is scaled to a peak of 1 about a mean of 0, so a mesh's `scale` is the
//! largest offset in object units.
//!
//! The game's own vertices stay exactly where they are ([`displace`]'s `keep`): the silhouette
//! and every point the skin weights and the ray-tracing capture rely on stay on-model, and only
//! the new points between them move. The vertex layout does not change.

use crate::{Mesh, Semantics};

/// A tiling height field, `w * h` values row by row, about 0 with a peak of 1.
#[derive(Clone, Debug, PartialEq)]
pub struct Height {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl Height {
    /// Bilinear sample at texture coordinate `(u, v)`, wrapping.
    #[must_use]
    pub fn sample(&self, u: f32, v: f32) -> f32 {
        if self.w == 0 || self.h == 0 || self.data.len() != self.w * self.h {
            return 0.0;
        }
        let x = u.rem_euclid(1.0) * self.w as f32 - 0.5;
        let y = v.rem_euclid(1.0) * self.h as f32 - 0.5;
        let (fx, fy) = (x.floor(), y.floor());
        let (ax, ay) = (x - fx, y - fy);
        let at = |i: f32, j: f32| {
            let i = (i as isize).rem_euclid(self.w as isize) as usize;
            let j = (j as isize).rem_euclid(self.h as isize) as usize;
            self.data[j * self.w + i]
        };
        let top = at(fx, fy).mul_add(1.0 - ax, at(fx + 1.0, fy) * ax);
        let bot = at(fx, fy + 1.0).mul_add(1.0 - ax, at(fx + 1.0, fy + 1.0) * ax);
        top.mul_add(1.0 - ay, bot * ay)
    }

    /// The `.height` file: `w` and `h` as little-endian `u32`, then the values as `f32`.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(8 + self.data.len() * 4);
        b.extend_from_slice(&(self.w as u32).to_le_bytes());
        b.extend_from_slice(&(self.h as u32).to_le_bytes());
        for x in &self.data {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    }

    /// Reads [`Self::to_bytes`]'s layout; `None` when the sizes disagree.
    #[must_use]
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        let w = u32::from_le_bytes(b.get(0..4)?.try_into().ok()?) as usize;
        let h = u32::from_le_bytes(b.get(4..8)?.try_into().ok()?) as usize;
        let body = b.get(8..)?;
        if w == 0 || h == 0 || body.len() != w.checked_mul(h)?.checked_mul(4)? {
            return None;
        }
        let data = body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Some(Self { w, h, data })
    }
}

/// Gauss-Seidel sweeps of `lap(z) = div` on a wrapping `w x h` grid.
fn relax(z: &mut [f32], div: &[f32], w: usize, h: usize, sweeps: usize) {
    for _ in 0..sweeps {
        for j in 0..h {
            let (up, dn) = ((j + h - 1) % h, (j + 1) % h);
            for i in 0..w {
                let (l, r) = ((i + w - 1) % w, (i + 1) % w);
                let s = z[j * w + l] + z[j * w + r] + z[up * w + i] + z[dn * w + i];
                z[j * w + i] = (s - div[j * w + i]) * 0.25;
            }
        }
    }
}

/// The height whose slopes best match normal map `n` (`w * h` tangent-space normals, row by
/// row, each component -1 to 1). `flip_y`: the map's green channel points down the texture
/// (the DirectX convention), not up.
#[must_use]
pub fn height_from_normals(w: usize, h: usize, n: &[[f32; 3]], flip_y: bool) -> Height {
    if w == 0 || h == 0 || n.len() != w * h {
        return Height {
            w,
            h,
            data: vec![0.0; w * h],
        };
    }
    // Slopes per texel; a normal near the tangent plane is clamped rather than infinite.
    let sy = if flip_y { -1.0 } else { 1.0 };
    let (gx, gy): (Vec<f32>, Vec<f32>) = n
        .iter()
        .map(|&[x, y, z]| {
            let z = z.max(0.2);
            (-x / z, sy * y / z)
        })
        .unzip();
    // Divergence: rows run down the texture, and a +y (green up) normal leans away from a
    // height that rises down the rows, so `gy` is the slope per row. Central differences.
    let mut div = vec![0.0f32; w * h];
    for j in 0..h {
        for i in 0..w {
            let (l, r) = ((i + w - 1) % w, (i + 1) % w);
            let (up, dn) = ((j + h - 1) % h, (j + 1) % h);
            div[j * w + i] =
                0.5 * (gx[j * w + r] - gx[j * w + l]) + 0.5 * (gy[dn * w + i] - gy[up * w + i]);
        }
    }
    let z = solve(&div, w, h);
    let mean = z.iter().sum::<f32>() / z.len() as f32;
    let peak = z.iter().map(|x| (x - mean).abs()).fold(0.0f32, f32::max);
    let k = if peak > 1e-6 { 1.0 / peak } else { 0.0 };
    Height {
        w,
        h,
        data: z.iter().map(|x| (x - mean) * k).collect(),
    }
}

/// Coarse to fine: solve at half size, upsample as the start, then relax.
fn solve(div: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut z = if w >= 16 && h >= 16 && w.is_multiple_of(2) && h.is_multiple_of(2) {
        let (cw, ch) = (w / 2, h / 2);
        let mut cd = vec![0.0f32; cw * ch];
        for j in 0..ch {
            for i in 0..cw {
                let a = |x: usize, y: usize| div[(2 * j + y) * w + 2 * i + x];
                // A coarse cell is twice the size: the Laplacian's right side scales by 4.
                cd[j * cw + i] = a(0, 0) + a(1, 0) + a(0, 1) + a(1, 1);
            }
        }
        let c = solve(&cd, cw, ch);
        let mut z = vec![0.0f32; w * h];
        for j in 0..h {
            for i in 0..w {
                z[j * w + i] = c[(j / 2) * cw + i / 2];
            }
        }
        z
    } else {
        vec![0.0f32; w * h]
    };
    relax(&mut z, div, w, h, if w * h <= 1024 { 400 } else { 40 });
    z
}

const fn bits(p: [f32; 4]) -> [u32; 3] {
    [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]
}

/// The game's own vertex positions in `orig`, for [`displace`]'s `keep`.
#[must_use]
pub fn positions(orig: &Mesh) -> std::collections::HashSet<[u32; 3]> {
    let p = orig.semantics().position;
    (0..orig.vertex_count())
        .map(|v| bits(orig.get(v, p)))
        .collect()
}

/// `m` with every vertex whose position is not in `keep` moved along its normal by
/// `scale * hgt.sample(texcoord)`. `None` without a normal or texture coordinate, or when no
/// vertex moves.
#[must_use]
pub fn displace<S: std::hash::BuildHasher>(
    m: &Mesh,
    sem: &Semantics,
    hgt: &Height,
    scale: f32,
    keep: &std::collections::HashSet<[u32; 3], S>,
) -> Option<Mesh> {
    let (ns, ts) = (sem.normal?, sem.texcoord?);
    let slots = m.attrs.len();
    let mut out = m.clone();
    let mut moved = false;
    for v in 0..m.vertex_count() {
        let p = m.get(v, sem.position);
        if keep.contains(&bits(p)) {
            continue;
        }
        let (n, t) = (m.get(v, ns), m.get(v, ts));
        let l = n[0].mul_add(n[0], n[1].mul_add(n[1], n[2] * n[2])).sqrt();
        if l <= 0.0 {
            continue;
        }
        let d = scale * hgt.sample(t[0], t[1]) / l;
        let q = &mut out.verts[v * slots + sem.position];
        for c in 0..3 {
            q[c] = n[c].mul_add(d, q[c]);
        }
        moved |= d != 0.0;
    }
    moved.then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The normals of height `f(u, v)` on a `w x h` grid (v down the rows).
    fn normals_of(w: usize, h: usize, f: impl Fn(f32, f32) -> f32) -> Vec<[f32; 3]> {
        let (du, dv) = (1.0 / w as f32, 1.0 / h as f32);
        let mut n = Vec::with_capacity(w * h);
        for j in 0..h {
            for i in 0..w {
                let (u, v) = (i as f32 * du, j as f32 * dv);
                // Slopes per texel, as the integration reads them (+y is up the texture).
                let sx = (f(u + du, v) - f(u - du, v)) * 0.5;
                let sy = (f(u, v - dv) - f(u, v + dv)) * 0.5;
                let l = (sx * sx + sy * sy + 1.0).sqrt();
                n.push([-sx / l, -sy / l, 1.0 / l]);
            }
        }
        n
    }

    #[test]
    fn recovers_a_bump_from_its_normals() {
        let (w, h) = (64, 64);
        let tau = std::f32::consts::TAU;
        let f = |u: f32, v: f32| 3.0 * (tau * u).sin() * (tau * v).cos();
        let hgt = height_from_normals(w, h, &normals_of(w, h, f), false);
        // Same shape: strongly correlated with the source, peak 1.
        let src: Vec<f32> = (0..w * h)
            .map(|k| f((k % w) as f32 / w as f32, (k / w) as f32 / h as f32))
            .collect();
        let dot: f32 = src.iter().zip(&hgt.data).map(|(a, b)| a * b).sum();
        let na = src.iter().map(|a| a * a).sum::<f32>().sqrt();
        let nb = hgt.data.iter().map(|b| b * b).sum::<f32>().sqrt();
        assert!(dot / (na * nb) > 0.95, "correlation {}", dot / (na * nb));
        let peak = hgt.data.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!((peak - 1.0).abs() < 1e-4);
        // A flipped green channel inverts the v slope: no longer the same shape.
        let flipped = height_from_normals(w, h, &normals_of(w, h, f), true);
        let d2: f32 = src.iter().zip(&flipped.data).map(|(a, b)| a * b).sum();
        assert!(d2 / (na * nb) < 0.5);
    }

    #[test]
    fn a_flat_map_has_no_height() {
        let hgt = height_from_normals(32, 32, &vec![[0.0, 0.0, 1.0]; 32 * 32], false);
        assert!(hgt.data.iter().all(|&x| x == 0.0));
        assert_eq!(Height::from_bytes(&hgt.to_bytes()), Some(hgt));
        assert_eq!(Height::from_bytes(&[1, 0, 0, 0, 1, 0, 0, 0]), None);
    }

    #[test]
    fn only_new_points_move() {
        // Two vertices: the game's (kept) and a subdivision point, normals +z, uv 0.25.
        let m = Mesh {
            attrs: vec![0, 2, 8],
            verts: vec![
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.25, 0.25, 0.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 2.0, 0.0],
                [0.25, 0.25, 0.0, 0.0],
            ],
            indices: vec![0, 1, 0],
        };
        let sem = Semantics {
            position: 0,
            normal: Some(1),
            texcoord: Some(2),
            color: None,
        };
        let hgt = Height {
            w: 1,
            h: 1,
            data: vec![0.5],
        };
        let keep: std::collections::HashSet<_> = [bits(m.get(0, 0))].into();
        let d = displace(&m, &sem, &hgt, 0.1, &keep).unwrap();
        assert_eq!(d.get(0, 0), m.get(0, 0));
        assert!((d.get(1, 0)[2] - 0.05).abs() < 1e-6);
        assert_eq!(d.attrs, m.attrs);
        assert_eq!(d.indices, m.indices);
    }
}
