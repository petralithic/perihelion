//! Which surfaces look like plants, from their shape alone: candidates for a pack's
//! `wind.txt` and `scatter.txt` ([`crate::pack`]), each with a confidence, so only the doubtful
//! ones need checking on screen.
//!
//! Ground plants (ferns, grass tufts) and hanging strands (moss, vines) are drawn as cards:
//! small flat pieces of a few triangles, usually standing up, many of them mapping the same
//! part of one texture. Terrain, walls and props are large connected pieces with continuous
//! texture coordinates. So a surface is split into its pieces ([`crate::scatter`]'s split:
//! shared vertices or the same point) and each piece is measured: its triangle count, whether
//! its faces all face one way (a card), whether that way is sideways (standing), whether it is
//! much taller than wide (a strand), and whether another piece maps the same texture rectangle.
//! Up is y, as in [`crate::scatter`].

use crate::Mesh;

/// A piece of at most this many triangles can be a card (a quad, a blade, a small fan).
const CARD_TRIS: usize = 12;
/// A card's faces are within this of its mean direction (cosine, about 30 degrees).
const FLAT: f32 = 0.866;
/// A standing card's mean direction is at most this far up or down (|y| of the unit normal).
const STANDING: f32 = 0.6;
/// A strand is this many times taller than wide.
const STRAND: f32 = 2.5;

/// What a surface's pieces look like.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Features {
    pub pieces: usize,
    pub triangles: usize,
    /// Share of the triangles in card-like pieces.
    pub cards: f32,
    /// Share of the card-like pieces that stand up.
    pub standing: f32,
    /// Share of the card-like pieces much taller than wide.
    pub strands: f32,
    /// Share of the pieces whose texture rectangle another piece also maps (0 without
    /// texture coordinates).
    pub same_uv: f32,
    /// Share of the edges (welded by position) on one triangle only: a sheet (leaves, fronds,
    /// cards) is mostly edge, a closed prop has none and a terrain patch only its rim.
    pub open: f32,
}

/// How a plant surface moves and grows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    /// On the ground: sways, and copies around it ([`crate::scatter`]) make it denser.
    Ground,
    /// Hanging strands: sway only (copies around a base would float).
    Hanging,
}

/// How sure the shape makes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Confidence {
    High,
    Medium,
    Low,
}

impl Confidence {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::High => "high",
            Self::Medium => "medium",
            Self::Low => "low",
        }
    }
}

fn sub(a: [f32; 4], b: [f32; 4]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn len(a: [f32; 3]) -> f32 {
    a[2].mul_add(a[2], a[0].mul_add(a[0], a[1] * a[1])).sqrt()
}

/// One piece: triangles, the area-weighted normal sum, the sum of face areas, whether its
/// faces face one way, bounds, uv bounds.
struct P {
    tris: usize,
    n: [f32; 3],
    area: f32,
    flat: bool,
    lo: [f32; 3],
    hi: [f32; 3],
    uv_lo: [f32; 2],
    uv_hi: [f32; 2],
}

/// Measures `m`'s pieces.
#[must_use]
pub fn features(m: &Mesh) -> Features {
    let sem = m.semantics();
    let ps = sem.position;
    let (tri, count) = crate::scatter::pieces(m, ps);
    let tris = m.indices.as_chunks::<3>().0;
    let mut p: Vec<P> = (0..count)
        .map(|_| P {
            tris: 0,
            n: [0.0; 3],
            area: 0.0,
            flat: true,
            lo: [f32::MAX; 3],
            hi: [f32::MIN; 3],
            uv_lo: [f32::MAX; 2],
            uv_hi: [f32::MIN; 2],
        })
        .collect();
    for (t, &q) in tris.iter().zip(&tri) {
        let e = &mut p[q as usize];
        e.tris += 1;
        let [a, b, c] = t.map(|i| m.get(i as usize, ps));
        let f = cross(sub(b, a), sub(c, a));
        e.area += len(f);
        for k in 0..3 {
            e.n[k] += f[k];
        }
        for v in [a, b, c] {
            for k in 0..3 {
                e.lo[k] = e.lo[k].min(v[k]);
                e.hi[k] = e.hi[k].max(v[k]);
            }
        }
        if let Some(ts) = sem.texcoord {
            for &i in t {
                let uv = m.get(i as usize, ts);
                for k in 0..2 {
                    e.uv_lo[k] = e.uv_lo[k].min(uv[k]);
                    e.uv_hi[k] = e.uv_hi[k].max(uv[k]);
                }
            }
        }
    }
    // Flatness: every face within FLAT of the piece's mean direction.
    for (t, &q) in tris.iter().zip(&tri) {
        let e = &mut p[q as usize];
        let l = len(e.n);
        if !e.flat || l <= 0.0 {
            continue;
        }
        let [a, b, c] = t.map(|i| m.get(i as usize, ps));
        let f = cross(sub(b, a), sub(c, a));
        let lf = len(f);
        if lf > 0.0 {
            let d = (f[0] * e.n[0] + f[1] * e.n[1] + f[2] * e.n[2]) / (lf * l);
            e.flat = d >= FLAT;
        }
    }
    // Edges between welded points, and how many triangles use each.
    let mut weld: std::collections::HashMap<[u32; 3], u32> = std::collections::HashMap::new();
    let id: Vec<u32> = (0..m.vertex_count())
        .map(|v| {
            let q = m.get(v, ps);
            let n = weld.len() as u32;
            *weld
                .entry([q[0].to_bits(), q[1].to_bits(), q[2].to_bits()])
                .or_insert(n)
        })
        .collect();
    let mut uses: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
    for t in tris {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (a, b) = (id[a as usize], id[b as usize]);
            if a != b {
                *uses.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
    }
    let (mut all_edges, mut all_rim) = (0usize, 0usize);
    for &n in uses.values() {
        all_edges += 1;
        all_rim += usize::from(n == 1);
    }
    let mut f = Features {
        pieces: count,
        open: if all_edges > 0 {
            all_rim as f32 / all_edges as f32
        } else {
            0.0
        },
        triangles: tris.len(),
        ..Features::default()
    };
    if count == 0 {
        return f;
    }
    let (mut card_tris, mut cards, mut standing, mut strands) = (0usize, 0usize, 0usize, 0usize);
    for e in &p {
        // A piece that folds (a crossed card, a curved frond or a small 3D prop) only counts as
        // a card when it is a single quad or blade: curved fronds measured on Zolar (one piece
        // of 30 to 90 triangles, a third of their edges rim) look like small props and terrain
        // patches, so they are left to the alpha-tested log (`seen`).
        let card = e.tris <= CARD_TRIS && (e.flat || e.tris <= 2) && e.area > 0.0;
        if !card {
            continue;
        }
        cards += 1;
        card_tris += e.tris;
        let l = len(e.n);
        let up = if l > 0.0 { (e.n[1] / l).abs() } else { 1.0 };
        if up <= STANDING {
            standing += 1;
        }
        let w = (e.hi[0] - e.lo[0]).max(e.hi[2] - e.lo[2]);
        let h = e.hi[1] - e.lo[1];
        if h > STRAND * w {
            strands += 1;
        }
    }
    f.cards = card_tris as f32 / tris.len() as f32;
    if cards > 0 {
        f.standing = standing as f32 / cards as f32;
        f.strands = strands as f32 / cards as f32;
    }
    if sem.texcoord.is_some() {
        let mut rects: std::collections::HashMap<[i32; 4], usize> =
            std::collections::HashMap::new();
        let q = |x: f32| (x * 64.0).round() as i32;
        for e in &p {
            *rects
                .entry([q(e.uv_lo[0]), q(e.uv_lo[1]), q(e.uv_hi[0]), q(e.uv_hi[1])])
                .or_default() += 1;
        }
        let shared: usize = rects.values().filter(|&&n| n > 1).sum();
        f.same_uv = shared as f32 / count as f32;
    }
    f
}

/// Whether `f` looks like plants, how they move, and how sure that is.
#[must_use]
pub fn classify(f: &Features) -> Option<(Kind, Confidence)> {
    if f.pieces == 0 || f.cards < 0.8 {
        return None;
    }
    let kind = if f.strands >= 0.5 {
        Kind::Hanging
    } else {
        Kind::Ground
    };
    let conf = if f.pieces >= 6 && f.cards >= 0.95 && f.same_uv >= 0.5 && f.standing >= 0.6 {
        Confidence::High
    } else if f.pieces >= 3 && f.cards >= 0.9 && (f.same_uv >= 0.3 || f.standing >= 0.6) {
        Confidence::Medium
    } else if f.pieces >= 2 || f.standing >= 0.6 {
        // One standing card: a plant, or a sign, a decal or a light shaft.
        Confidence::Low
    } else {
        return None;
    };
    Some((kind, conf))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cards at `xs`, each `w` wide and `h` tall, standing (or lying flat), mapping the whole
    /// texture: position (r0), uv (r8).
    fn cards(xs: &[f32], w: f32, h: f32, flat: bool) -> Mesh {
        let mut m = Mesh {
            attrs: vec![0, 8],
            verts: Vec::new(),
            indices: Vec::new(),
        };
        for &x in xs {
            let base = m.vertex_count() as u32;
            for (u, v) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                let p = if flat {
                    [x + u * w, 0.0, v * h, 1.0]
                } else {
                    [x + u * w, v * h, 0.0, 1.0]
                };
                m.verts.extend([p, [u, v, 0.0, 1.0]]);
            }
            m.indices.extend([0, 1, 2, 0, 2, 3].map(|i: u32| base + i));
        }
        m
    }

    #[test]
    fn a_patch_of_standing_cards_is_ground_plants() {
        let xs: Vec<f32> = (0..8).map(|i| i as f32 * 3.0).collect();
        let f = features(&cards(&xs, 1.0, 1.0, false));
        assert_eq!(f.pieces, 8);
        assert!(
            (f.cards - 1.0).abs() < 1e-6 && (f.standing - 1.0).abs() < 1e-6,
            "{f:?}"
        );
        assert!((f.same_uv - 1.0).abs() < 1e-6);
        // Every card edge is rim: 4 of a quad's 5 edges, all but its diagonal.
        assert!((f.open - 0.8).abs() < 1e-6, "{f:?}");
        assert_eq!(classify(&f), Some((Kind::Ground, Confidence::High)));
    }

    #[test]
    fn tall_thin_cards_hang() {
        let f = features(&cards(&[0.0, 3.0, 6.0, 9.0], 0.2, 2.0, false));
        assert_eq!(classify(&f).map(|c| c.0), Some(Kind::Hanging));
    }

    /// A grid of quads sharing their corners is one piece of many triangles: ground, not plants.
    #[test]
    fn a_connected_floor_is_not_a_plant() {
        let n = 6u32;
        let mut m = Mesh {
            attrs: vec![0, 8],
            verts: Vec::new(),
            indices: Vec::new(),
        };
        for z in 0..=n {
            for x in 0..=n {
                let (fx, fz) = (x as f32, z as f32);
                m.verts
                    .extend([[fx, 0.0, fz, 1.0], [fx / 6.0, fz / 6.0, 0.0, 1.0]]);
            }
        }
        for z in 0..n {
            for x in 0..n {
                let i = z * (n + 1) + x;
                m.indices
                    .extend([i, i + 1, i + n + 2, i, i + n + 2, i + n + 1]);
            }
        }
        let f = features(&m);
        assert_eq!(f.pieces, 1);
        // Only the rim of 6x6 quads: 24 of 120 edges (84 sides, 36 diagonals).
        assert!((f.open - 0.2).abs() < 1e-6, "{f:?}");
        assert_eq!(classify(&f), None);
    }

    #[test]
    fn a_single_card_is_only_a_doubtful_plant() {
        let f = features(&cards(&[0.0], 1.0, 1.0, false));
        assert_eq!(classify(&f), Some((Kind::Ground, Confidence::Low)));
        let f = features(&cards(&[0.0], 1.0, 1.0, true));
        assert_eq!(classify(&f), None, "a lone flat card is a decal");
    }
}
