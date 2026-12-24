//! Loop subdivision for game meshes.
//!
//! A game mesh splits a vertex wherever any attribute differs (a UV seam, a hard edge), so
//! the shape is found by welding vertices at the same position. Each level splits every
//! triangle in four and moves the points by Loop's rules on that welded shape, with these
//! edges kept as creases:
//! - open edges (one triangle) and edges of three or more: they stay exactly where they were
//!   (their vertices fixed, new points at midpoints), so a mesh still meets the meshes beside
//!   it without cracks;
//! - hard edges: where the faces meet at more than [`Options::hard_dot`]'s angle (40
//!   degrees), and with [`Options::normal_creases`] (the default) also wherever the artist
//!   split the normals (each face has its own normal at the edge's ends). They follow Loop's
//!   crease rule; a vertex on three or more is a fixed corner.
//!
//! With [`Options::pin`] (the default) every original vertex stays where it was and only the
//! new points move: the surface still passes through the game's vertices, so flat ground
//! stays flat and at its height (decals and blob shadows drawn on it still meet it), and
//! nothing shrinks. Without it, Loop's vertex rule pulls corners in.
//!
//! A game draws one surface several times with different vertex layouts (a depth pre-pass and
//! a shadow pass with positions only, then the material pass with normals). [`smooth_group`]
//! smooths every version of one surface ([`surface_key`]) with the creases of the version that
//! has normals, so they all give exactly the same points and the passes still meet depth for
//! depth; the new positions depend on the positions, the triangles and that crease set alone.
//!
//! A UV seam is smooth in shape, but each side keeps its own attributes, interpolated
//! linearly per side, so textures sit where they did (the position's w, which a quantised
//! position can use for data, is copied from one end). Normals are the game's, interpolated,
//! or with [`Options::recompute_normals`] recomputed from the new surface (area weighted,
//! split at the creases) at the original normals' length and facing.

use std::collections::{HashMap, HashSet};

use xxhash_rust::xxh3::Xxh3;

use crate::{Mesh, Semantics};

mod bevel;

/// A welded point: its position's bits.
type Point = [u32; 3];

/// Hard edges as pairs of welded points, the lower first: the same in every layout of a
/// surface, since every layout has the same positions.
pub type Creases = HashSet<(Point, Point)>;

const fn point(p: [f32; 4]) -> Point {
    [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]
}

fn edge(a: Point, b: Point) -> (Point, Point) {
    if a <= b { (a, b) } else { (b, a) }
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Levels: each makes four triangles of one.
    pub levels: u32,
    /// Two faces whose normals have a dot product below this meet at a hard edge.
    pub hard_dot: f32,
    /// Also hard: the edges where the game's normals are split, in a mesh or another layout
    /// of its surface that has normals.
    pub normal_creases: bool,
    /// Keep every original vertex in place (only the new points move).
    pub pin: bool,
    /// Recompute normals from the new surface. Off: the game's normals, interpolated (safer
    /// for foliage cards and other meshes whose normals aren't the surface's).
    pub recompute_normals: bool,
    /// A skinned mesh's bone index register ([`ANY_BONE`] when the program computes its index,
    /// so it isn't known). A new point between two vertices that differ in any register but
    /// position, normal and texture coordinates (bone indices, weights) takes all of those from
    /// one end, so it follows that end's bones instead of an averaged index that names no
    /// bone; between vertices alike there everything is interpolated.
    pub bones: Option<u8>,
    /// A skinned mesh's bone weight register, with [`Options::bones`] known: a new point between
    /// vertices on different bones then takes both ends' bones, each at half its weight (the
    /// four heaviest kept, the total kept), so it bends between them as the skin around it does.
    /// Only when both ends' four weights add up to one; else it follows one end. `None` looks
    /// for it ([`weight_slot`]).
    pub weights: Option<u8>,
    /// Split only the edges where the surface bends: two faces meeting at a dot product below
    /// this (and not at a hard edge). A triangle with one or two such edges splits into two or
    /// three, so neighbours always share their new points, and a point is moved only when every
    /// edge around it splits. Curved outlines get the new points and flat or boxy parts keep
    /// their triangles. `None`: every edge splits (four triangles of one).
    pub adaptive: Option<f32>,
    /// Bevel the hard edges first, this share of the mesh's diagonal wide ([`bevel`]): a
    /// narrow chamfer whose normals turn from one face to the other. Rigid meshes only (a
    /// skinned mesh's [`Options::bones`] leave it off).
    pub bevel: Option<f32>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            levels: 1,
            hard_dot: DIHEDRAL_DOT,
            normal_creases: true,
            pin: true,
            recompute_normals: false,
            bones: None,
            weights: None,
            adaptive: None,
            bevel: None,
        }
    }
}

/// cos 40 degrees.
const DIHEDRAL_DOT: f32 = 0.766;
/// Two normals at one point closer than this (about 6 degrees) are the same normal: the
/// game's are quantised.
const SAME_NORMAL_DOT: f64 = 0.995;

/// How a level finds its hard edges.
#[derive(Clone, Copy)]
enum Rule<'a> {
    /// Faces meeting at a dot product below this.
    Angle(f32),
    /// These edges, and faces meeting at a dot product below this.
    Edges(&'a Creases, f32),
}

type V3 = [f64; 3];

fn v3(p: [f32; 4]) -> V3 {
    [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
}
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn unit(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    if l > 0.0 { scale(a, 1.0 / l) } else { a }
}

/// The welded shape of a mesh and its edges.
struct Shape {
    /// Each welded point's position bits.
    bits: Vec<Point>,
    /// Welded id of each vertex.
    wid: Vec<u32>,
    pos: Vec<V3>,
    tris: Vec<[u32; 3]>,
    /// Welded edge (low, high) to its index.
    edge_of: HashMap<(u32, u32), usize>,
    /// Per edge: the triangles and which of their edges (0: corners 0-1, 1: 1-2, 2: 2-0).
    edge_tris: Vec<Vec<(u32, u8)>>,
    /// Per edge: open (not two triangles) and crease (open or hard).
    open: Vec<bool>,
    crease: Vec<bool>,
}

fn shape(m: &Mesh, sem: &Semantics, rule: Rule<'_>) -> Shape {
    let n = m.vertex_count();
    let mut weld: HashMap<Point, u32> = HashMap::new();
    let mut pos = Vec::new();
    let mut bits = Vec::new();
    let wid: Vec<u32> = (0..n)
        .map(|v| {
            let p = m.get(v, sem.position);
            *weld.entry(point(p)).or_insert_with(|| {
                pos.push(v3(p));
                bits.push(point(p));
                pos.len() as u32 - 1
            })
        })
        .collect();
    let tris: Vec<[u32; 3]> = m
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| [t[0], t[1], t[2]])
        .collect();
    let mut edge_of = HashMap::new();
    let mut edge_tris: Vec<Vec<(u32, u8)>> = Vec::new();
    for (t, tri) in tris.iter().enumerate() {
        for k in 0..3u8 {
            let (a, b) = (
                wid[tri[k as usize] as usize],
                wid[tri[(k as usize + 1) % 3] as usize],
            );
            if a == b {
                continue;
            }
            let e = *edge_of.entry((a.min(b), a.max(b))).or_insert_with(|| {
                edge_tris.push(Vec::new());
                edge_tris.len() - 1
            });
            edge_tris[e].push((t as u32, k));
        }
    }
    let face_n = |t: usize| {
        let [a, b, c] = tris[t].map(|v| pos[wid[v as usize] as usize]);
        unit(cross(sub(b, a), sub(c, a)))
    };
    let open: Vec<bool> = edge_tris.iter().map(|ts| ts.len() != 2).collect();
    let mut ends = vec![(0u32, 0u32); edge_tris.len()];
    for (&(a, b), &e) in &edge_of {
        ends[e] = (a, b);
    }
    let crease: Vec<bool> = edge_tris
        .iter()
        .zip(&open)
        .zip(&ends)
        .map(|((ts, &op), &(a, b))| {
            if op {
                return true;
            }
            let d = dot(face_n(ts[0].0 as usize), face_n(ts[1].0 as usize));
            match rule {
                Rule::Angle(hard) => d < f64::from(hard),
                Rule::Edges(set, sharp) => {
                    d < f64::from(sharp) || set.contains(&edge(bits[a as usize], bits[b as usize]))
                }
            }
        })
        .collect();
    Shape {
        bits,
        wid,
        pos,
        tris,
        edge_of,
        edge_tris,
        open,
        crease,
    }
}

/// Which of `s`'s edges split in a level: all of them, or with [`Options::adaptive`] those whose
/// two faces bend past it without meeting at a hard edge.
fn split_edges(s: &Shape, adaptive: Option<f32>) -> Vec<bool> {
    let Some(soft) = adaptive else {
        return vec![true; s.edge_tris.len()];
    };
    let face_n = |t: u32| {
        let [a, b, c] = s.tris[t as usize].map(|v| s.pos[s.wid[v as usize] as usize]);
        unit(cross(sub(b, a), sub(c, a)))
    };
    s.edge_tris
        .iter()
        .zip(&s.crease)
        .map(|(ts, &hard)| !hard && dot(face_n(ts[0].0), face_n(ts[1].0)) < f64::from(soft))
        .collect()
}

/// The slot of a skinned mesh's bone weights, found from the data: the one register, other than
/// position, normal, texture coordinate and the bone indices (`bones`), whose four values lie in
/// 0..=1 and add up to one on every vertex, and differ from (1,0,0,0) on some. `None` when no
/// register or more than one fits.
#[must_use]
pub fn weight_slot(m: &Mesh, sem: &Semantics, bones: usize) -> Option<usize> {
    let n = m.vertex_count();
    let mut found = None;
    for sl in 0..m.attrs.len() {
        if sl == sem.position || Some(sl) == sem.normal || Some(sl) == sem.texcoord || sl == bones {
            continue;
        }
        let mut blended = false;
        let fits = n > 0
            && (0..n).all(|v| {
                let w = m.get(v, sl);
                let sum: f32 = w.iter().sum();
                blended |= w[1] > 0.0 || w[2] > 0.0 || w[3] > 0.0;
                w.iter().all(|&x| (-1e-4..=1.0001).contains(&x)) && (sum - 1.0).abs() < 0.02
            });
        if fits && blended {
            if found.is_some() {
                return None;
            }
            found = Some(sl);
        }
    }
    found
}

/// Two vertices' bones (indices `ia`, `ib` as the program reads them, raw) and weights blended
/// half and half: equal bones merged, the four heaviest kept (ties by index, so every layout
/// agrees), scaled back to the ends' mean total. `None` unless each end's four weights lie in
/// 0..=1 and add up to one (so the register is weights, all four of them).
#[must_use]
pub fn blend_skin(
    ia: [f32; 4],
    wa: [f32; 4],
    ib: [f32; 4],
    wb: [f32; 4],
) -> Option<([f32; 4], [f32; 4])> {
    let ok = |w: [f32; 4]| {
        let sum: f32 = w.iter().sum();
        w.iter().all(|&x| (-1e-4..=1.0001).contains(&x)) && (sum - 1.0).abs() < 0.02
    };
    if !ok(wa) || !ok(wb) {
        return None;
    }
    let mut all: Vec<(u32, f32)> = Vec::with_capacity(8);
    for (i, w) in ia.iter().zip(wa).chain(ib.iter().zip(wb)) {
        if w <= 0.0 {
            continue;
        }
        let bits = i.to_bits();
        match all.iter_mut().find(|e| e.0 == bits) {
            Some(e) => e.1 += 0.5 * w,
            None => all.push((bits, 0.5 * w)),
        }
    }
    all.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
    all.truncate(4);
    let total: f32 = all.iter().map(|e| e.1).sum();
    let first = all.first()?.0;
    let target = f32::midpoint(wa.iter().sum(), wb.iter().sum());
    let mut i = [f32::from_bits(first); 4];
    let mut w = [0.0; 4];
    for (k, e) in all.iter().enumerate() {
        i[k] = f32::from_bits(e.0);
        w[k] = e.1 * target / total;
    }
    Some((i, w))
}

/// [`Options::bones`] for a skinned mesh whose bone index register isn't known.
pub const ANY_BONE: u8 = u8::MAX;

fn level(m: &Mesh, sem: &Semantics, rule: Rule<'_>, o: &Options) -> Mesh {
    let (pin, bones) = (o.pin, o.bones);
    // The registers compared to tell bones apart: the index register when it is known, else
    // every one but the surface's own (indices and weights, whichever they are).
    let skin: Vec<usize> = match bones {
        None => Vec::new(),
        Some(ANY_BONE) => (0..m.attrs.len())
            .filter(|&sl| sl != sem.position && Some(sl) != sem.normal && Some(sl) != sem.texcoord)
            .collect(),
        Some(r) => m.attrs.iter().position(|&a| a == r).into_iter().collect(),
    };
    // The bone index and weight slots, when both registers are known.
    let blend_slots = match (bones, o.weights) {
        // Not when the index rides in the position's w (one bone a vertex: nothing to blend).
        (Some(r), w) if r != ANY_BONE => m
            .attrs
            .iter()
            .position(|&a| a == r)
            .filter(|&is| is != sem.position)
            .and_then(|is| {
                let ws = match w {
                    Some(w) => m.attrs.iter().position(|&a| a == w)?,
                    None => weight_slot(m, sem, is)?,
                };
                Some((is, ws))
            }),
        _ => None,
    };
    let s = shape(m, sem, rule);
    let nw = s.pos.len();
    let mut nbrs: Vec<Vec<u32>> = vec![Vec::new(); nw];
    let mut creases: Vec<Vec<u32>> = vec![Vec::new(); nw];
    let mut fixed = vec![false; nw];
    let split = split_edges(&s, o.adaptive);
    for (&(a, b), &e) in &s.edge_of {
        if !split[e] {
            fixed[a as usize] = true;
            fixed[b as usize] = true;
        }
        nbrs[a as usize].push(b);
        nbrs[b as usize].push(a);
        if s.crease[e] {
            creases[a as usize].push(b);
            creases[b as usize].push(a);
        }
        if s.open[e] {
            fixed[a as usize] = true;
            fixed[b as usize] = true;
        }
    }
    // Neighbours in point order, not the table's: the sums below then round the same way in
    // every layout of the surface and every run.
    for l in nbrs.iter_mut().chain(creases.iter_mut()) {
        l.sort_unstable_by_key(|&q| s.bits[q as usize]);
    }
    let vp: Vec<V3> = (0..nw)
        .map(|w| {
            let p = s.pos[w];
            if pin || fixed[w] || creases[w].len() >= 3 || nbrs[w].is_empty() {
                return p;
            }
            if creases[w].len() == 2 {
                let c = add(s.pos[creases[w][0] as usize], s.pos[creases[w][1] as usize]);
                return add(scale(p, 0.75), scale(c, 0.125));
            }
            let k = nbrs[w].len() as f64;
            let beta = if nbrs[w].len() == 3 {
                3.0 / 16.0
            } else {
                3.0 / (8.0 * k)
            };
            let sum = nbrs[w]
                .iter()
                .fold([0.0; 3], |acc, &q| add(acc, s.pos[q as usize]));
            add(scale(p, 1.0 - k * beta), scale(sum, beta))
        })
        .collect();
    let ep: Vec<V3> = s
        .edge_tris
        .iter()
        .enumerate()
        .map(|(e, ts)| {
            let t0 = &s.tris[ts[0].0 as usize];
            let k0 = ts[0].1 as usize;
            let (a, b) = (
                s.wid[t0[k0] as usize] as usize,
                s.wid[t0[(k0 + 1) % 3] as usize] as usize,
            );
            let mid = scale(add(s.pos[a], s.pos[b]), 0.5);
            if s.crease[e] {
                return mid;
            }
            let opp = |(t, k): (u32, u8)| {
                s.pos[s.wid[s.tris[t as usize][(k as usize + 2) % 3] as usize] as usize]
            };
            add(
                scale(add(s.pos[a], s.pos[b]), 0.375),
                scale(add(opp(ts[0]), opp(ts[1])), 0.125),
            )
        })
        .collect();
    let slots = m.attrs.len();
    let n = m.vertex_count();
    let to4 = |p: V3, w: f32| [p[0] as f32, p[1] as f32, p[2] as f32, w];
    let mut verts = m.verts.clone();
    for v in 0..n {
        let w = verts[v * slots + sem.position][3];
        verts[v * slots + sem.position] = to4(vp[s.wid[v] as usize], w);
    }
    let mut mids: HashMap<(u32, u32), u32> = HashMap::new();
    let mut mid = |a: u32, b: u32, verts: &mut Vec<[f32; 4]>| -> u32 {
        let key = (a.min(b), a.max(b));
        if let Some(&i) = mids.get(&key) {
            return i;
        }
        let id = (verts.len() / slots) as u32;
        let bits = |v: usize, b: usize| m.get(v, b).map(f32::to_bits);
        let split = skin
            .iter()
            .any(|&b| bits(key.0 as usize, b) != bits(key.1 as usize, b));
        // Bones and weights blended from both ends, where they can be.
        let blended = blend_slots.filter(|_| split).and_then(|(is, ws)| {
            let (ka, kb) = (key.0 as usize, key.1 as usize);
            blend_skin(m.get(ka, is), m.get(ka, ws), m.get(kb, is), m.get(kb, ws))
                .map(|(i, w)| (is, i, ws, w))
        });
        for sl in 0..slots {
            if let Some((is, i, ws, w)) = blended {
                if sl == is {
                    verts.push(i);
                    continue;
                }
                if sl == ws {
                    verts.push(w);
                    continue;
                }
            }
            // The bone register is copied even where it looks like a texture coordinate (a
            // program reading its indices from the TEX0 slot): an averaged index names no bone.
            if split
                && sl != sem.position
                && (skin.contains(&sl) || (Some(sl) != sem.normal && Some(sl) != sem.texcoord))
            {
                verts.push(m.get(key.0 as usize, sl));
                continue;
            }
            // Every register is interpolated but the position's w, which can hold data of its
            // own (packed bits in a quantised position) and is copied from the lower vertex.
            let (x, y) = (m.get(key.0 as usize, sl), m.get(key.1 as usize, sl));
            let lerp = if sl == sem.position { 3 } else { 4 };
            verts.push([0, 1, 2, 3].map(|k| {
                if k < lerp {
                    f32::midpoint(x[k], y[k])
                } else {
                    x[k]
                }
            }));
        }
        // An interpolated normal keeps its ends' mean length.
        if let Some(ns) = sem.normal {
            let len = |p: [f32; 4]| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            let (x, y) = (m.get(a as usize, ns), m.get(b as usize, ns));
            let at = id as usize * slots + ns;
            let l = len(verts[at]);
            if l > 0.0 {
                let k = f32::midpoint(len(x), len(y)) / l;
                for c in 0..3 {
                    verts[at][c] *= k;
                }
            }
        }
        let (wa, wb) = (s.wid[a as usize], s.wid[b as usize]);
        let p = if wa == wb {
            vp[wa as usize]
        } else {
            ep[s.edge_of[&(wa.min(wb), wa.max(wb))]]
        };
        let at = id as usize * slots + sem.position;
        verts[at] = to4(p, verts[at][3]);
        mids.insert(key, id);
        id
    };
    let mut indices = Vec::with_capacity(m.indices.len() * 4);
    let splits = |a: u32, b: u32| {
        let (wa, wb) = (s.wid[a as usize], s.wid[b as usize]);
        wa != wb
            && s.edge_of
                .get(&(wa.min(wb), wa.max(wb)))
                .is_some_and(|&e| split[e])
    };
    for &[a, b, c] in &s.tris {
        if o.adaptive.is_none() {
            let ab = mid(a, b, &mut verts);
            let bc = mid(b, c, &mut verts);
            let ca = mid(c, a, &mut verts);
            indices.extend([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca]);
            continue;
        }
        let corner = [a, b, c];
        // Corner k's edge runs to corner k + 1.
        let cut = [0, 1, 2].map(|k| splits(corner[k], corner[(k + 1) % 3]));
        let at = |k: usize| corner[k % 3];
        match cut.iter().filter(|&&x| x).count() {
            0 => indices.extend(corner),
            1 => {
                let k = cut.iter().position(|&x| x).unwrap_or(0);
                let m0 = mid(at(k), at(k + 1), &mut verts);
                indices.extend([at(k), m0, at(k + 2), m0, at(k + 1), at(k + 2)]);
            }
            2 => {
                // Corner k's edge stays whole; the two after it split.
                let k = cut.iter().position(|&x| !x).unwrap_or(0);
                let m1 = mid(at(k + 1), at(k + 2), &mut verts);
                let m2 = mid(at(k + 2), at(k), &mut verts);
                indices.extend([at(k), at(k + 1), m1, at(k), m1, m2, m1, at(k + 2), m2]);
            }
            _ => {
                let ab = mid(a, b, &mut verts);
                let bc = mid(b, c, &mut verts);
                let ca = mid(c, a, &mut verts);
                indices.extend([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca]);
            }
        }
    }
    Mesh {
        attrs: m.attrs.clone(),
        verts,
        indices,
    }
}

const fn find(p: &mut [u32], mut x: u32) -> u32 {
    while p[x as usize] != x {
        p[x as usize] = p[p[x as usize] as usize];
        x = p[x as usize];
    }
    x
}

/// Normals from the surface: each corner's normal is the area-weighted sum of the faces
/// around its point that it reaches without crossing a crease.
fn renormal(m: &mut Mesh, sem: &Semantics, ns: usize, length: f32, rule: Rule<'_>) {
    let s = shape(m, sem, rule);
    let nt = s.tris.len();
    let mut parent: Vec<u32> = (0..3 * nt as u32).collect();
    for (e, ts) in s.edge_tris.iter().enumerate() {
        if s.crease[e] {
            continue;
        }
        let (t1, k1) = (ts[0].0 as usize, ts[0].1 as usize);
        let (t2, k2) = (ts[1].0 as usize, ts[1].1 as usize);
        // Corner k1 and k1+1 of t1 sit on the edge; match them to t2's by welded point.
        for c1 in [k1, (k1 + 1) % 3] {
            let w = s.wid[s.tris[t1][c1] as usize];
            for c2 in [k2, (k2 + 1) % 3] {
                if s.wid[s.tris[t2][c2] as usize] == w {
                    let (x, y) = (
                        find(&mut parent, (3 * t1 + c1) as u32),
                        find(&mut parent, (3 * t2 + c2) as u32),
                    );
                    parent[x as usize] = y;
                }
            }
        }
    }
    let mut group_n: HashMap<u32, V3> = HashMap::new();
    for t in 0..nt {
        let [a, b, c] = s.tris[t].map(|v| s.pos[s.wid[v as usize] as usize]);
        let f = cross(sub(b, a), sub(c, a));
        for k in 0..3 {
            let r = find(&mut parent, (3 * t + k) as u32);
            let g = group_n.entry(r).or_insert([0.0; 3]);
            *g = add(*g, f);
        }
    }
    let n = m.vertex_count();
    let mut vert_groups: Vec<Vec<u32>> = vec![Vec::new(); n];
    for t in 0..nt {
        for k in 0..3 {
            let r = find(&mut parent, (3 * t + k) as u32);
            let v = s.tris[t][k] as usize;
            if !vert_groups[v].contains(&r) {
                vert_groups[v].push(r);
            }
        }
    }
    let new: Vec<Option<V3>> = vert_groups
        .iter()
        .map(|gs| {
            let sum = gs.iter().fold([0.0; 3], |acc, g| add(acc, group_n[g]));
            (dot(sum, sum) > 0.0).then(|| unit(sum))
        })
        .collect();
    let facing: f64 = (0..n)
        .filter_map(|v| new[v].map(|nn| dot(nn, v3(m.get(v, ns)))))
        .sum();
    let sign = if facing < 0.0 {
        -f64::from(length)
    } else {
        f64::from(length)
    };
    let slots = m.attrs.len();
    for (v, nn) in new.iter().enumerate() {
        if let Some(nn) = nn {
            let at = v * slots + ns;
            let w = m.verts[at][3];
            m.verts[at] = [
                (nn[0] * sign) as f32,
                (nn[1] * sign) as f32,
                (nn[2] * sign) as f32,
                w,
            ];
        }
    }
}

/// The edges along which `m`'s normals are split: at one of the edge's ends, the two faces
/// have different normals. Empty when `m` has no normals.
#[must_use]
pub fn normal_creases(m: &Mesh) -> Creases {
    let sem = m.semantics();
    let mut out = Creases::new();
    let Some(ns) = sem.normal else {
        return out;
    };
    let s = shape(m, &sem, Rule::Angle(-2.0));
    let unit_n = |v: u32| unit(v3(m.get(v as usize, ns)));
    for (&(a, b), &e) in &s.edge_of {
        let ts = &s.edge_tris[e];
        if ts.len() != 2 {
            continue;
        }
        let (t0, k0) = (s.tris[ts[0].0 as usize], ts[0].1 as usize);
        let (t1, k1) = (s.tris[ts[1].0 as usize], ts[1].1 as usize);
        let split = [k0, (k0 + 1) % 3].into_iter().any(|c0| {
            let v0 = t0[c0];
            [k1, (k1 + 1) % 3]
                .into_iter()
                .map(|c1| t1[c1])
                .find(|&v1| s.wid[v1 as usize] == s.wid[v0 as usize])
                .is_some_and(|v1| v1 != v0 && dot(unit_n(v0), unit_n(v1)) < SAME_NORMAL_DOT)
        });
        if split {
            out.insert(edge(s.bits[a as usize], s.bits[b as usize]));
        }
    }
    out
}

/// `m`'s normals recomputed from its surface after its points moved from `before` (the same
/// vertices in the same order, only positions changed). The hard edges are `before`'s (its split
/// normals, and faces meeting past `hard_dot`), carried to the moved points, so a fold the move
/// made doesn't become a new hard edge. The normals keep `before`'s mean length and facing.
pub fn renormal_moved(m: &mut Mesh, before: &Mesh, hard_dot: f32) {
    let sem = before.semantics();
    let Some(ns) = sem.normal else { return };
    let to: HashMap<Point, Point> = (0..before.vertex_count())
        .map(|v| {
            (
                point(before.get(v, sem.position)),
                point(m.get(v, sem.position)),
            )
        })
        .collect();
    let s = shape(before, &sem, Rule::Angle(hard_dot));
    let mut set: Creases = normal_creases(before);
    for (&(a, b), &e) in &s.edge_of {
        if s.crease[e] {
            set.insert(edge(s.bits[a as usize], s.bits[b as usize]));
        }
    }
    let set: Creases = set
        .into_iter()
        .filter_map(|(a, b)| Some(edge(*to.get(&a)?, *to.get(&b)?)))
        .collect();
    if before.vertex_count() == 0 {
        return;
    }
    let n = before.vertex_count();
    let length = (0..n)
        .map(|v| {
            let p = before.get(v, ns);
            (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()
        })
        .sum::<f32>()
        / n as f32;
    renormal(m, &sem, ns, length, Rule::Edges(&set, -2.0));
}

/// A hash of a mesh's surface: the position of every triangle corner in order. Every layout
/// a game draws one surface with (depth only, shadow, material) has the same one.
#[must_use]
pub fn surface_key(m: &Mesh) -> u64 {
    let pos = m.semantics().position;
    let mut h = Xxh3::new();
    for &i in &m.indices {
        for c in point(m.get(i as usize, pos)) {
            h.update(&c.to_le_bytes());
        }
    }
    h.digest()
}

/// `m` smoothed by `o.levels` levels of Loop subdivision.
#[must_use]
pub fn smooth(m: &Mesh, o: &Options) -> Mesh {
    smooth_group(&[m], o).pop().unwrap_or_else(|| m.clone())
}

/// Every layout of one surface (the same [`surface_key`]) smoothed by `o.levels` levels, with
/// one set of hard edges for all of them: from the normals of the layout that has the most
/// attributes among those with normals ([`Options::normal_creases`]), else by angle. Each
/// comes back in its own layout, and all of them have exactly the same points.
#[must_use]
pub fn smooth_group(ms: &[&Mesh], o: &Options) -> Vec<Mesh> {
    smooth_with_reference(ms, o, reference_of(ms, o))
}

/// Which of a group [`smooth_group`] takes its hard edges from: the layout with the most
/// attributes among those with normals, the first of equals; none without
/// [`Options::normal_creases`] or normals (then hard edges come by angle alone).
#[must_use]
pub fn reference_of(ms: &[&Mesh], o: &Options) -> Option<usize> {
    (0..ms.len())
        .filter(|&i| o.normal_creases && ms[i].semantics().normal.is_some())
        .max_by_key(|&i| (ms[i].attrs.len(), std::cmp::Reverse(i)))
}

/// `m` smoothed exactly as it would have been in its surface's group, given that group's
/// [`reference_of`] (unsmoothed): a version of the surface drawn later (another instance's
/// data) gets the same points as the others, in its own layout and with its own values.
#[must_use]
pub fn smooth_like(reference: Option<&Mesh>, m: &Mesh, o: &Options) -> Mesh {
    let mut out = reference.map_or_else(
        || smooth_with_reference(&[m], o, None),
        |r| smooth_with_reference(&[r, m], o, Some(0)),
    );
    out.pop().unwrap_or_else(|| m.clone())
}

fn smooth_with_reference(ms: &[&Mesh], o: &Options, reference: Option<usize>) -> Vec<Mesh> {
    let sems: Vec<Semantics> = ms.iter().map(|m| m.semantics()).collect();
    let mut cur: Vec<Mesh> = ms.iter().map(|&m| m.clone()).collect();
    let mut set = Creases::new();
    if let (Some(width), None) = (o.bevel, o.bones) {
        if let Some(r) = reference {
            set = normal_creases(&cur[r]);
        }
        let rule = reference.map_or(Rule::Angle(o.hard_dot), |_| Rule::Edges(&set, o.hard_dot));
        cur = cur
            .iter()
            .zip(&sems)
            .map(|(m, sem)| bevel::bevel(m, sem, rule, width))
            .collect();
    }
    for _ in 0..o.levels {
        if let Some(r) = reference {
            set = normal_creases(&cur[r]);
        }
        let rule = reference.map_or(Rule::Angle(o.hard_dot), |_| Rule::Edges(&set, o.hard_dot));
        cur = cur
            .iter()
            .zip(&sems)
            .map(|(m, sem)| level(m, sem, rule, o))
            .collect();
    }
    if o.recompute_normals {
        if let Some(r) = reference {
            set = normal_creases(&cur[r]);
        }
        let rule = reference.map_or(Rule::Angle(o.hard_dot), |_| Rule::Edges(&set, o.hard_dot));
        for ((c, m), sem) in cur.iter_mut().zip(ms).zip(&sems) {
            let Some(ns) = sem.normal else { continue };
            let n = m.vertex_count().max(1);
            let length = (0..n)
                .map(|v| {
                    let p = m.get(v, ns);
                    (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()
                })
                .sum::<f32>()
                / n as f32;
            renormal(c, sem, ns, length, rule);
        }
    }
    cur
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb;

    fn tetra_smooth() -> Mesh {
        // A closed tetrahedron with shared vertices and smooth normals.
        let p = [
            [1.0f32, 1.0, 1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0],
        ];
        let mut verts = Vec::new();
        for q in p {
            let l = 3.0f32.sqrt();
            verts.push([q[0], q[1], q[2], 1.0]);
            verts.push([q[0] / l, q[1] / l, q[2] / l, 0.0]);
        }
        Mesh {
            attrs: vec![0, 2],
            verts,
            indices: vec![0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2],
        }
    }

    #[test]
    fn a_hard_edged_box_stays_a_box() {
        let m = glb::cube();
        let s = smooth(
            &m,
            &Options {
                levels: 2,
                ..Options::default()
            },
        );
        assert_eq!(s.triangle_count(), m.triangle_count() * 16);
        // Every point is still on the box's surface and every normal is still a face normal.
        for v in 0..s.vertex_count() {
            let p = s.get(v, 0);
            let on = p[..3].iter().map(|c| c.abs()).fold(0.0f32, f32::max);
            assert!((on - 1.0).abs() < 1e-5, "{p:?}");
            let n = s.get(v, 1);
            assert!(
                n[..3].iter().filter(|c| c.abs() > 0.999).count() == 1,
                "{n:?}"
            );
            // UVs interpolate linearly, the face index in z is kept.
            let uv = s.get(v, 2);
            assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]));
        }
    }

    #[test]
    fn a_smooth_closed_mesh_rounds_off() {
        let m = tetra_smooth();
        // Normals from the new surface here; interpolated ones are checked the same way below.
        let s = smooth(
            &m,
            &Options {
                levels: 2,
                recompute_normals: true,
                // A tetrahedron's faces meet at 109 degrees: smooth them anyway, and let
                // Loop move the corners.
                hard_dot: -1.0,
                pin: false,
                ..Options::default()
            },
        );
        assert_eq!(s.triangle_count(), 4 * 16);
        // Loop pulls the corners in: the furthest point is now well inside the old corners.
        let r = |p: [f32; 4]| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let max = (0..s.vertex_count())
            .map(|v| r(s.get(v, 0)))
            .fold(0.0f32, f32::max);
        assert!(max < 0.8 * 3.0f32.sqrt(), "{max}");
        // Outward normals of unit length.
        for v in 0..s.vertex_count() {
            let (p, n) = (s.get(v, 0), s.get(v, 1));
            assert!((r(n) - 1.0).abs() < 1e-4);
            assert!(p[0] * n[0] + p[1] * n[1] + p[2] * n[2] > 0.0);
        }
        // Watertight: each welded edge has two triangles.
        let sh = shape(&s, &s.semantics(), Rule::Angle(-2.0));
        assert!(sh.open.iter().all(|o| !o));
    }

    #[test]
    fn every_layout_of_a_mesh_smooths_to_the_same_surface() {
        // A depth pass draws the cube with positions only; the material pass with its split
        // normals. Smoothed as one group, both give the same points, triangle by triangle, with
        // the material pass's creases (every edge, from the normals; no angle rule here).
        let full = glb::cube();
        let n = full.vertex_count();
        let depth = Mesh {
            attrs: vec![0],
            verts: (0..n).map(|v| full.get(v, 0)).collect(),
            indices: full.indices.clone(),
        };
        assert_eq!(surface_key(&full), surface_key(&depth));
        let o = Options {
            levels: 2,
            hard_dot: -1.0,
            ..Options::default()
        };
        let g = smooth_group(&[&full, &depth], &o);
        let (a, b) = (&g[0], &g[1]);
        assert_eq!(a.indices.len(), b.indices.len());
        for (&i, &j) in a.indices.iter().zip(&b.indices) {
            assert_eq!(a.get(i as usize, 0), b.get(j as usize, 0));
        }
        // On its own the depth pass has no normals to say its edges are hard, and rounds.
        let alone = smooth(&depth, &o);
        assert!(
            a.indices
                .iter()
                .zip(&alone.indices)
                .any(|(&i, &j)| point(a.get(i as usize, 0)) != point(alone.get(j as usize, 0)))
        );
    }

    #[test]
    fn split_normals_make_the_creases() {
        // The cube's normals are split at every edge: all twelve edges are hard, so it stays a
        // box. The smooth tetrahedron's are shared: no edge is.
        assert_eq!(normal_creases(&glb::cube()).len(), 12);
        assert!(normal_creases(&tetra_smooth()).is_empty());
    }

    #[test]
    fn pinned_vertices_stay_put() {
        // By default every original vertex keeps its position, so the smoothed tetrahedron
        // still reaches its corners (Loop's vertex rule would pull them in).
        let m = tetra_smooth();
        let s = smooth(
            &m,
            &Options {
                hard_dot: -1.0,
                ..Options::default()
            },
        );
        for v in 0..m.vertex_count() {
            let p = point(m.get(v, 0));
            assert!((0..s.vertex_count()).any(|w| point(s.get(w, 0)) == p));
        }
    }

    #[test]
    // Exact: copied or the midpoint of small integers.
    #[allow(clippy::float_cmp)]
    fn a_new_point_between_two_bones_follows_one_end() {
        let attrs = vec![0u8, 7, 8];
        let v = |p: [f32; 4], b: f32, w: f32| [p, [b, 0.0, 0.0, 0.0], [w, 1.0 - w, 0.0, 0.0]];
        let verts: Vec<[f32; 4]> = [
            v([0.0, 0.0, 0.0, 1.0], 1.0, 1.0),
            v([1.0, 0.0, 0.0, 1.0], 2.0, 0.5),
            v([0.0, 1.0, 0.0, 1.0], 1.0, 0.0),
        ]
        .concat();
        let m = Mesh {
            attrs,
            verts,
            indices: vec![0, 1, 2],
        };
        let o = Options {
            bones: Some(7),
            ..Options::default()
        };
        let s = smooth(&m, &o);
        for v in 3..s.vertex_count() {
            let b = s.get(v, 1)[0];
            assert!(b == 1.0 || b == 2.0, "bone index {b} names no bone");
        }
        // Between the two vertices on bone 1 the weights are interpolated.
        assert!((3..s.vertex_count()).any(|v| s.get(v, 2)[0] == 0.5 && s.get(v, 1)[0] == 1.0));
        let plain = smooth(&m, &Options::default());
        assert!((3..plain.vertex_count()).any(|v| plain.get(v, 1)[0] == 1.5));
    }

    /// A program that computes its bone index: the register isn't known, so a new point between
    /// vertices with other indices or weights takes both from one end, never a blend.
    #[test]
    #[allow(clippy::float_cmp)]
    fn an_unknown_bone_register_keeps_whole_bone_sets() {
        let v = |p: [f32; 4], b: f32, w: f32| [p, [b, 0.0, 0.0, 0.0], [w, 1.0 - w, 0.0, 0.0]];
        let verts: Vec<[f32; 4]> = [
            v([0.0, 0.0, 0.0, 1.0], 3.0, 1.0),
            v([1.0, 0.0, 0.0, 1.0], 9.0, 0.5),
            v([0.0, 1.0, 0.0, 1.0], 3.0, 0.25),
        ]
        .concat();
        let m = Mesh {
            attrs: vec![0, 6, 7],
            verts,
            indices: vec![0, 1, 2],
        };
        let o = Options {
            bones: Some(ANY_BONE),
            levels: 2,
            ..Options::default()
        };
        let s = smooth(&m, &o);
        let sets: Vec<([f32; 4], [f32; 4])> = (0..3).map(|i| (m.get(i, 1), m.get(i, 2))).collect();
        for i in 3..s.vertex_count() {
            assert!(
                sets.contains(&(s.get(i, 1), s.get(i, 2))),
                "vertex {i} blends bones"
            );
        }
    }

    #[test]
    fn open_edges_stay_put() {
        // One quad: every edge is open, so subdivision only splits it.
        let mut m = glb::cube();
        m.indices.truncate(6);
        let s = smooth(&m, &Options::default());
        for &v in &s.indices {
            let v = v as usize;
            assert!((s.get(v, 0)[0] - 1.0).abs() < 1e-6, "{v} {:?}", s.get(v, 0));
        }
    }

    /// A 5x5-point grid, position only, flat for x <= 2 and bent up by `deg` past it.
    fn folded(deg: f32) -> Mesh {
        let (sn, cs) = deg.to_radians().sin_cos();
        let mut verts = Vec::new();
        for y in 0..5u8 {
            for x in 0..5u8 {
                let (x, y) = (f32::from(x), f32::from(y));
                let (px, pz) = if x <= 2.0 {
                    (x, 0.0)
                } else {
                    (2.0 + (x - 2.0) * cs, (x - 2.0) * sn)
                };
                verts.push([px, y, pz, 1.0]);
            }
        }
        let mut indices = Vec::new();
        for y in 0..4u32 {
            for x in 0..4u32 {
                let v = y * 5 + x;
                indices.extend([v, v + 1, v + 5, v + 1, v + 6, v + 5]);
            }
        }
        Mesh {
            attrs: vec![0],
            verts,
            indices,
        }
    }

    /// A flat skinned strip, 5 by 3, along x: columns 0 and 1 on bone 0, column 2 half on each,
    /// columns 3 and 4 on bone 1. Registers: position (0), normal (2), weights (1), bone
    /// indices (7) raw as a program reads them (bone times three).
    fn skinned_strip() -> Mesh {
        let mut verts = Vec::new();
        for y in 0..3u8 {
            for x in 0..5u8 {
                let (bones, weights) = match x {
                    0 | 1 => ([0.0; 4], [1.0, 0.0, 0.0, 0.0]),
                    2 => ([0.0, 3.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]),
                    _ => ([3.0; 4], [1.0, 0.0, 0.0, 0.0]),
                };
                verts.extend([
                    [f32::from(x), f32::from(y), 0.0, 1.0],
                    [0.0, 0.0, 1.0, 0.0],
                    weights,
                    bones,
                ]);
            }
        }
        let mut indices = Vec::new();
        for y in 0..2u32 {
            for x in 0..4u32 {
                let v = y * 5 + x;
                indices.extend([v, v + 1, v + 5, v + 1, v + 6, v + 5]);
            }
        }
        Mesh {
            attrs: vec![0, 2, 1, 7],
            verts,
            indices,
        }
    }

    /// How much of `m`'s vertex `v` follows the bone read as `bone` (raw).
    fn weight_on(m: &Mesh, v: usize, bone: f32) -> f32 {
        let (i, w) = (m.get(v, 3), m.get(v, 2));
        (0..4)
            .filter(|&k| i[k].to_bits() == bone.to_bits())
            .map(|k| w[k])
            .sum()
    }

    /// A hard-edged box skinned to two bones (an armour plate or a boot): smoothed with its skin it
    /// keeps its hard edges and flat faces, every weight stays a weight, and adaptive smoothing
    /// leaves its flat faces alone.
    #[test]
    fn a_skinned_hard_box_keeps_its_edges_and_weights() {
        let cube = glb::cube();
        let mut m = Mesh {
            attrs: [cube.attrs.clone(), vec![1, 7]].concat(),
            verts: Vec::new(),
            indices: cube.indices.clone(),
        };
        for v in 0..cube.vertex_count() {
            let x = cube.get(v, 0)[0];
            let (w, i) = if x > 0.0 {
                ([0.5, 0.5, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0])
            } else {
                ([1.0, 0.0, 0.0, 0.0], [0.0; 4])
            };
            m.verts
                .extend((0..cube.attrs.len()).map(|sl| cube.get(v, sl)));
            m.verts.push(w);
            m.verts.push(i);
        }
        let (ws, is) = (cube.attrs.len(), cube.attrs.len() + 1);
        assert_eq!(weight_slot(&m, &m.semantics(), is), Some(ws));
        let o = Options {
            levels: 2,
            bones: Some(7),
            ..Options::default()
        };
        let s = smooth(&m, &o);
        assert_eq!(s.triangle_count(), m.triangle_count() * 16);
        for v in 0..s.vertex_count() {
            let p = s.get(v, 0);
            let on = p[..3].iter().map(|c| c.abs()).fold(0.0f32, f32::max);
            assert!((on - 1.0).abs() < 1e-5, "{p:?}");
            let w = s.get(v, ws);
            assert!(w.iter().all(|&x| (0.0..=1.0).contains(&x)), "{w:?}");
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{w:?}");
        }
        let flat = smooth(
            &m,
            &Options {
                adaptive: Some(0.99),
                ..o
            },
        );
        assert_eq!(flat.triangle_count(), m.triangle_count());
    }

    /// The dumped heroes' two shapes of skin: the bone index in the position's w (one bone a
    /// vertex, most of them) and indices read from the TEX0 slot (which looks like a texture
    /// coordinate). Neither may average an index.
    #[test]
    fn bone_indices_in_position_w_or_tex0_are_never_averaged() {
        // Index in position w (register 0): new points take one end's w.
        let mut m = skinned_strip();
        for v in 0..m.vertex_count() {
            let b = if m.get(v, 0)[0] < 2.0 { 0.0 } else { 3.0 };
            m.verts[v * 4][3] = b;
        }
        m.attrs.truncate(2);
        m.verts = m.verts.chunks(4).flat_map(|v| [v[0], v[1]]).collect();
        let s = smooth(
            &m,
            &Options {
                bones: Some(0),
                ..Options::default()
            },
        );
        for v in 0..s.vertex_count() {
            let w = s.get(v, 0)[3];
            assert!(
                [0.0f32, 3.0].map(f32::to_bits).contains(&w.to_bits()),
                "index {w}"
            );
        }
        // Indices in register 8 (TEX0), weights in 1: blended, never averaged.
        let mut m = skinned_strip();
        m.attrs = vec![0, 2, 1, 8];
        assert_eq!(m.semantics().texcoord, Some(3));
        let s = smooth(
            &m,
            &Options {
                bones: Some(8),
                ..Options::default()
            },
        );
        for v in 0..s.vertex_count() {
            let i = s.get(v, 3);
            assert!(
                i.iter()
                    .all(|b| [0.0f32, 3.0].map(f32::to_bits).contains(&b.to_bits())),
                "{i:?}"
            );
            assert!((s.get(v, 2).iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn the_weight_register_is_found_from_the_data() {
        let m = skinned_strip();
        assert_eq!(weight_slot(&m, &m.semantics(), 3), Some(2));
        // Weights that are one bone's everywhere say nothing: no register is taken.
        let mut rigid = m;
        for v in 0..rigid.vertex_count() {
            rigid.verts[v * 4 + 2] = [1.0, 0.0, 0.0, 0.0];
        }
        assert_eq!(weight_slot(&rigid, &rigid.semantics(), 3), None);
    }

    #[test]
    fn blended_skin_keeps_the_four_heaviest_and_the_total() {
        let (i, w) = blend_skin(
            [0.0, 3.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [3.0; 4],
            [1.0, 0.0, 0.0, 0.0],
        )
        .unwrap();
        assert_eq!((i[0], w[0]), (3.0, 0.75));
        assert_eq!((i[1], w[1]), (0.0, 0.25));
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        // Five bones between the ends: the lightest goes, the rest scale back to one.
        let (i, w) = blend_skin(
            [1.0, 2.0, 3.0, 4.0],
            [0.4, 0.3, 0.2, 0.1],
            [5.0, 1.0, 2.0, 3.0],
            [0.4, 0.3, 0.2, 0.1],
        )
        .unwrap();
        assert!(!i.contains(&4.0));
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        // Not weights: nothing blended.
        assert!(blend_skin([0.0; 4], [0.5; 4], [3.0; 4], [1.0, 0.0, 0.0, 0.0]).is_none());
    }

    #[test]
    fn new_points_between_bones_take_both_bones() {
        let m = skinned_strip();
        let o = Options {
            bones: Some(7),
            ..Options::default()
        };
        let s = smooth(&m, &o);
        let n = m.vertex_count();
        // The game's vertices keep every register, so they pose exactly as before.
        assert_eq!(s.verts[..n * 4], m.verts[..]);
        for v in 0..s.vertex_count() {
            let w = s.get(v, 2);
            assert!(w.iter().all(|&x| (0.0..=1.0).contains(&x)), "{w:?}");
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{w:?}");
            let x = s.get(v, 0)[0];
            let on1 = weight_on(&s, v, 3.0);
            // Bone 1's share grows along the strip, a quarter at a time across the joint.
            let want = ((x - 1.0) / 2.0).clamp(0.0, 1.0);
            assert!(
                (on1 - want).abs() < 1e-5,
                "x {x}: {on1} on bone 1, want {want}"
            );
            assert!((weight_on(&s, v, 0.0) + on1 - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn without_weights_a_new_point_follows_one_end() {
        let mut m = skinned_strip();
        // Bone indices but no weight register: the old rule, one end's bones.
        m.attrs.truncate(2);
        m.attrs.push(7);
        m.verts = m.verts.chunks(4).flat_map(|v| [v[0], v[1], v[3]]).collect();
        let s = smooth(
            &m,
            &Options {
                bones: Some(7),
                ..Options::default()
            },
        );
        for v in 0..s.vertex_count() {
            let i = s.get(v, 2);
            assert!(
                [[0.0; 4], [0.0, 3.0, 0.0, 0.0], [3.0; 4]].contains(&i),
                "{i:?} names no vertex's bones"
            );
        }
    }

    /// How many triangles use each edge, by position.
    fn edge_uses(m: &Mesh) -> HashMap<(Point, Point), u32> {
        let mut n = HashMap::new();
        for t in m.indices.as_chunks::<3>().0 {
            for k in 0..3 {
                let (a, b) = (
                    point(m.get(t[k] as usize, 0)),
                    point(m.get(t[(k + 1) % 3] as usize, 0)),
                );
                *n.entry(edge(a, b)).or_insert(0) += 1;
            }
        }
        n
    }

    #[test]
    fn adaptive_splits_only_where_the_surface_bends() {
        let o = Options {
            levels: 2,
            adaptive: Some(0.995),
            ..Options::default()
        };
        // Flat: nothing to split.
        let flat = folded(0.0);
        let s = smooth(&flat, &o);
        assert_eq!(s.indices, flat.indices);
        // Bent by 20 degrees along x = 2: only the triangles at the fold split.
        let m = folded(20.0);
        let s = smooth(&m, &o);
        let tris = s.indices.len() / 3;
        assert!(tris > 32, "{tris}: nothing split");
        assert!(tris < 32 * 16, "{tris}: everything split");
        // No cracks: every edge inside is shared by two triangles; the 16 border edges are
        // still whole.
        let uses = edge_uses(&s);
        assert!(
            uses.values().all(|&n| n <= 2),
            "an edge with three triangles"
        );
        assert_eq!(
            uses.values().filter(|&&n| n == 1).count(),
            16,
            "a crack or a split border"
        );
        // A fold past the hard angle is a hard edge: not split.
        let hard = smooth(&folded(60.0), &o);
        assert_eq!(hard.indices.len(), m.indices.len());
        // The full split is unchanged without it.
        let full = smooth(
            &m,
            &Options {
                adaptive: None,
                ..o
            },
        );
        assert_eq!(full.indices.len(), m.indices.len() * 16);
    }

    #[test]
    fn the_smooth_line_keeps_the_adaptive_bend() {
        let o = Options {
            adaptive: Some(0.97),
            ..Options::default()
        };
        let line = crate::pack::smooth_line(&o);
        assert!(line.trim_end().ends_with(" 0.97"), "{line}");
        assert!(!crate::pack::smooth_line(&Options::default()).contains("0.97"));
    }
}
