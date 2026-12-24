//! An edited mesh back in the draw's own vertex layout.
//!
//! The layout comes from the draw being replaced (its [`Mesh`]), not from the file, so a
//! file that lost its extras on the way through an editor still encodes. Each attribute
//! register of the original is filled, per new vertex:
//! - the position's xyz from POSITION, the normal's xyz from NORMAL (at the original
//!   normals' length), the texture coordinate's xy from `TEXCOORD_0`, the colour from `COLOR_0`,
//!   where the file has them and [`Mesh::semantics`] found that register;
//! - everything else (w components, registers with no glTF name) from the file's
//!   `_ATTR<n>` when it kept them, else from the nearest original vertex: closest in
//!   position, ties (a seam's two copies of one point) broken by texture coordinate and
//!   normal.

use std::collections::HashMap;

use crate::glb::Glb;
use crate::{Mesh, Semantics};

fn d2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Nearest original vertex search over a uniform grid.
struct Nearest<'a> {
    m: &'a Mesh,
    sem: Semantics,
    cell: f32,
    lo: [f32; 3],
    grid: HashMap<[i32; 3], Vec<u32>>,
}

impl<'a> Nearest<'a> {
    fn new(m: &'a Mesh, sem: Semantics) -> Self {
        let n = m.vertex_count();
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for v in 0..n {
            let p = m.get(v, sem.position);
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let ext = (0..3)
            .map(|k| hi[k] - lo[k])
            .fold(0.0f32, f32::max)
            .max(1e-6);
        let cell = ext / (n as f32).cbrt().max(1.0);
        let mut s = Self {
            m,
            sem,
            cell,
            lo,
            grid: HashMap::new(),
        };
        for v in 0..n {
            let c = s.cell_of(&m.get(v, sem.position));
            s.grid.entry(c).or_default().push(v as u32);
        }
        s
    }

    fn cell_of(&self, p: &[f32]) -> [i32; 3] {
        [0, 1, 2].map(|k| ((p[k] - self.lo[k]) / self.cell).floor() as i32)
    }

    fn find(&self, p: [f32; 3], uv: Option<[f32; 2]>, nrm: Option<[f32; 3]>) -> usize {
        let c = self.cell_of(&p);
        let mut best: Vec<u32> = Vec::new();
        let mut best_d = f32::MAX;
        let pos = |v: u32| self.m.get(v as usize, self.sem.position);
        let consider = |v: u32, best: &mut Vec<u32>, best_d: &mut f32| {
            let d = d2(&p, &pos(v)[..3]);
            if d < *best_d - 1e-12 {
                *best_d = d;
                best.clear();
                best.push(v);
            } else if d <= *best_d + 1e-12 {
                best.push(v);
            }
        };
        let mut done = false;
        for r in 0..16i32 {
            for dx in -r..=r {
                for dy in -r..=r {
                    for dz in -r..=r {
                        if dx.abs().max(dy.abs()).max(dz.abs()) != r {
                            continue;
                        }
                        if let Some(vs) = self.grid.get(&[
                            c[0].saturating_add(dx),
                            c[1].saturating_add(dy),
                            c[2].saturating_add(dz),
                        ]) {
                            for &v in vs {
                                consider(v, &mut best, &mut best_d);
                            }
                        }
                    }
                }
            }
            // Every point within r cells is searched, and anything outside is further away.
            let reach = r as f32 * self.cell;
            if best_d <= reach * reach {
                done = true;
                break;
            }
        }
        if !done {
            best_d = f32::MAX;
            best.clear();
            (0..self.m.vertex_count() as u32).for_each(|v| consider(v, &mut best, &mut best_d));
        }
        let tie = |v: u32| {
            let v = v as usize;
            let mut t = 0.0;
            if let (Some(uv), Some(s)) = (uv, self.sem.texcoord) {
                t += d2(&uv, &self.m.get(v, s)[..2]);
            }
            if let (Some(n), Some(s)) = (nrm, self.sem.normal) {
                t += d2(&n, &self.m.get(v, s)[..3]);
            }
            t
        };
        best.into_iter()
            .min_by(|&a, &b| tie(a).total_cmp(&tie(b)).then(a.cmp(&b)))
            .map_or(0, |v| v as usize)
    }
}

/// `g` in the layout of `original` (the draw it replaces).
///
/// # Errors
/// When `g` has no vertices or an index past them, or `original` is empty.
pub fn encode(g: &Glb, original: &Mesh) -> Result<Mesh, String> {
    let n = g.positions.len();
    if n == 0 || original.vertex_count() == 0 {
        return Err("no vertices".into());
    }
    if g.indices.iter().any(|&i| i as usize >= n) || !g.indices.len().is_multiple_of(3) {
        return Err("bad indices".into());
    }
    let sem = original.semantics();
    let slots = original.attrs.len();
    // Which registers need the nearest original vertex for something.
    let custom = |s: usize| g.custom.get(&original.attrs[s]);
    // Every register but a colour from COLOR_0 keeps some components (w at least) from the
    // file's raw copy or the nearest original vertex.
    let needs =
        (0..slots).any(|s| custom(s).is_none() && !(Some(s) == sem.color && g.colors.is_some()));
    let near = needs.then(|| Nearest::new(original, sem));
    let normal_len = sem.normal.map(|s| {
        let k = original.vertex_count();
        (0..k)
            .map(|v| {
                let p = original.get(v, s);
                (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()
            })
            .sum::<f32>()
            / k as f32
    });
    let mut verts = Vec::with_capacity(n * slots);
    for v in 0..n {
        let o = near.as_ref().map(|nr| {
            nr.find(
                g.positions[v],
                g.uvs.as_ref().map(|u| u[v]),
                g.normals.as_ref().map(|x| x[v]),
            )
        });
        for s in 0..slots {
            let mut val = custom(s)
                .map(|c| c[v])
                .or_else(|| o.map(|o| original.get(o, s)))
                .unwrap_or([0.0; 4]);
            if s == sem.position {
                val[..3].copy_from_slice(&g.positions[v]);
            } else if Some(s) == sem.normal
                && let Some(nm) = &g.normals
            {
                // At the raw (or nearest original) normal's own length; the raw one itself
                // when the file's normal is still its direction (an unedited vertex).
                let raw = [val[0], val[1], val[2]];
                let l = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
                let same = l > 0.0 && (0..3).all(|k| (raw[k] / l - nm[v][k]).abs() < 1e-6);
                if !same {
                    let l = if l > 0.0 {
                        l
                    } else {
                        normal_len.unwrap_or(1.0)
                    };
                    val[..3].copy_from_slice(&nm[v].map(|c| c * l));
                }
            } else if Some(s) == sem.texcoord
                && let Some(uv) = &g.uvs
            {
                val[..2].copy_from_slice(&uv[v]);
            } else if Some(s) == sem.color
                && let Some(c) = &g.colors
            {
                val = c[v];
            }
            verts.push(val);
        }
    }
    Ok(Mesh {
        attrs: original.attrs.clone(),
        verts,
        indices: g.indices.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb;

    #[test]
    fn an_unedited_dump_encodes_to_the_same_mesh() {
        let m = glb::cube();
        let g = glb::read(&glb::write(&m, &m.semantics(), "c", serde_json::json!({}))).unwrap();
        assert_eq!(encode(&g, &m).unwrap(), m);
    }

    /// A vertex far from the rest (its grid cell at the end of i32) is still matched.
    #[test]
    fn a_far_out_vertex_still_encodes() {
        let mut m = glb::cube();
        m.verts[0] = [3.0e38, 3.0e38, 3.0e38, 1.0];
        let mut g = glb::read(&glb::write(&m, &m.semantics(), "c", serde_json::json!({}))).unwrap();
        g.custom.clear();
        assert!(encode(&g, &m).is_ok());
    }

    #[test]
    fn an_editor_that_drops_the_raw_attributes_still_encodes() {
        let m = glb::cube();
        let mut g = glb::read(&glb::write(&m, &m.semantics(), "c", serde_json::json!({}))).unwrap();
        g.custom.clear();
        let e = encode(&g, &m).unwrap();
        // Positions, normals and uvs from the named attributes, the w components from the
        // matching original vertex (the seam's copies told apart by uv and normal).
        assert_eq!(e, m);
        // A moved vertex keeps the original's other values.
        g.positions[0][0] += 0.1;
        let e = encode(&g, &m).unwrap();
        assert!((e.get(0, 0)[0] - (m.get(0, 0)[0] + 0.1)).abs() < 1e-6);
        assert_eq!(e.get(0, 2), m.get(0, 2));
    }

    #[test]
    fn more_vertices_than_the_original() {
        let m = glb::cube();
        let s = crate::subdiv::smooth(&m, &crate::subdiv::Options::default());
        let g = glb::read(&glb::write(&s, &s.semantics(), "c", serde_json::json!({}))).unwrap();
        let e = encode(&g, &m).unwrap();
        assert_eq!(e.vertex_count(), s.vertex_count());
        assert_eq!(e.attrs, m.attrs);
        assert_eq!(e.indices.len(), m.indices.len() * 4);
    }
}
