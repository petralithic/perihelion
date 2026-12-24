//! Candidate `wind.txt` and `scatter.txt` for one level, from a pack and the level's dump index,
//! by shape ([`perihelion_mesh::foliage`]). No game run.
//!
//! `cargo run --release -p perihelion-mesh --example foliage_candidates -- PACK INDEX OUT`
//!
//! `INDEX` is the level's dump `index.txt` (`key class vertices triangles layout ...`); each
//! rigid key's surface comes from the pack's `surfaces.txt` and its shape from the surface's
//! reference (or the pack's own mesh when the surface has none). With `PACK` `-` (a level
//! with no pack yet), or for keys the pack lacks, both come from the dump's own `<key>.glb`
//! beside `INDEX`. `OUT` gets `wind.txt` and
//! `scatter.txt`, every line `SURFACE ... # confidence kind features vertex-program`, best first;
//! a table of the vertex programs (surfaces, candidates) goes to stderr.
//!
//! `KNOWN` (optional) lists surfaces or keys seen drawn by an alpha-tested pipeline (the dump's
//! `[mesh] KEY: drawn alpha-tested` log, or an older `foliage KEY surface S`): plants whatever their
//! shape, so they are listed for wind at high confidence (`seen` in the note), and the ones the
//! shape alone misses go to stderr with their features.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;

use perihelion_mesh::Mesh;
use perihelion_mesh::foliage::{Confidence, Kind, classify, features};
use perihelion_mesh::glb::Glb;
use perihelion_mesh::pack::{Pack, key_name, mesh_of_dump, parse_key};

fn mesh_of(g: &Glb) -> Mesh {
    if let Some(m) = mesh_of_dump(g) {
        return m;
    }
    let uv = g.uvs.as_ref();
    let mut m = Mesh {
        attrs: if uv.is_some() { vec![0, 8] } else { vec![0] },
        verts: Vec::new(),
        indices: g.indices.clone(),
    };
    for (i, p) in g.positions.iter().enumerate() {
        m.verts.push([p[0], p[1], p[2], 1.0]);
        if let Some(u) = uv {
            m.verts.push([u[i][0], u[i][1], 0.0, 1.0]);
        }
    }
    m
}

fn vp_of(g: &Glb) -> String {
    g.extras
        .as_ref()
        .and_then(|e| e.get("vertex_program"))
        .and_then(|v| v.as_str())
        .unwrap_or("?")
        .to_string()
}

struct Indexed {
    /// Surface -> (versions drawn, one of its keys, a key of it was seen alpha-tested).
    surfaces: HashMap<u64, (usize, u64, bool)>,
    /// Seen surfaces not covered by the rigid index, sorted and deduplicated.
    extra: Vec<u64>,
    rigid: usize,
    unmapped: usize,
}

/// Rigid surfaces from `index` plus seen surfaces from `known` that `index`'s rigid lines don't
/// cover (skinned canopies, or older logs listing surfaces directly). `known` may hold mesh keys
/// (`KEY: drawn alpha-tested`), surface keys, or both; mesh keys resolve to their surfaces so none
/// is emitted as a duplicate or raw key.
fn collect_surfaces(
    index: &str,
    known: &HashSet<u64>,
    has_pack: bool,
    mut surface_of: impl FnMut(u64) -> Option<u64>,
) -> Indexed {
    let mut surfaces: HashMap<u64, (usize, u64, bool)> = HashMap::new();
    let mut index_keys: HashSet<u64> = HashSet::new();
    let mut rigid_keys: HashSet<u64> = HashSet::new();
    let (mut rigid, mut unmapped) = (0usize, 0usize);
    for l in index.lines() {
        let mut w = l.split_whitespace();
        let Some(k) = w.next().and_then(parse_key) else {
            continue;
        };
        index_keys.insert(k);
        if w.next() != Some("rigid") {
            continue;
        }
        rigid += 1;
        rigid_keys.insert(k);
        match surface_of(k) {
            Some(s) => {
                let e = surfaces.entry(s).or_insert((0, k, false));
                e.0 += 1;
                // KNOWN lists surfaces (an older log) or keys (`KEY: drawn alpha-tested`).
                e.2 |= known.contains(&k) || known.contains(&s);
            }
            None => unmapped += 1,
        }
    }
    // Seen surfaces the rigid index didn't cover (skinned canopies): wind only, shape unknown.
    let mut extra: BTreeSet<u64> = BTreeSet::new();
    for &x in known {
        if surfaces.contains_key(&x) || rigid_keys.contains(&x) {
            continue;
        }
        match surface_of(x) {
            Some(s) => {
                if let Some(e) = surfaces.get_mut(&s) {
                    e.2 = true;
                    continue;
                }
                extra.insert(s);
            }
            None if has_pack && !index_keys.contains(&x) => {
                extra.insert(x);
            }
            None => {}
        }
    }
    Indexed {
        surfaces,
        extra: extra.into_iter().collect(),
        rigid,
        unmapped,
    }
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (pack, index, out, known) = match a.as_slice() {
        [p, i, o] => (p, i, o, None),
        [p, i, o, k] => (p, i, o, Some(k)),
        _ => return Err("usage: foliage_candidates PACK|- INDEX OUT [KNOWN]".into()),
    };
    // The dump's own meshes, beside its index: a level with no pack yet.
    let dump = Path::new(index.as_str()).parent().map(Path::to_path_buf);
    let from_dump = |k: u64| -> Option<Glb> {
        let b = std::fs::read(dump.as_ref()?.join(format!("{}.glb", key_name(k)))).ok()?;
        perihelion_mesh::glb::read(&b).ok()
    };
    let known: HashSet<u64> = match known {
        Some(k) => std::fs::read_to_string(k)
            .map_err(|e| format!("{k}: {e}"))?
            .lines()
            .filter_map(|l| parse_key(l.trim()))
            .collect(),
        None => HashSet::new(),
    };
    let pack = if pack == "-" {
        None
    } else {
        Some(Pack::open(Path::new(pack))?)
    };
    let index = std::fs::read_to_string(index).map_err(|e| format!("{index}: {e}"))?;
    let Indexed {
        surfaces,
        extra,
        rigid,
        unmapped,
    } = collect_surfaces(&index, &known, pack.is_some(), |k| {
        pack.as_ref()
            .and_then(|p| p.surface_of(k))
            .or_else(|| from_dump(k).map(|g| perihelion_mesh::subdiv::surface_key(&mesh_of(&g))))
    });
    eprintln!(
        "{rigid} rigid meshes, {} surfaces, {unmapped} unread",
        surfaces.len()
    );
    let mut rows = Vec::new();
    let mut vps: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut unread = 0usize;
    for (&s, &(versions, key, seen)) in &surfaces {
        let Some(g) = pack
            .as_ref()
            .and_then(|p| {
                p.reference_glb(s)
                    .ok()
                    .flatten()
                    .or_else(|| p.load(key).ok())
            })
            .or_else(|| from_dump(key))
        else {
            unread += 1;
            continue;
        };
        let vp = vp_of(&g);
        let f = features(&mesh_of(&g));
        let shape = classify(&f);
        if seen && shape.is_none() {
            eprintln!("seen but not plant-shaped: {} {f:?} vp={vp}", key_name(s));
        }
        let e = vps.entry(vp.clone()).or_default();
        e.0 += 1;
        // Wind: plant-shaped, or seen alpha-tested (high). Scatter: by shape only, since an
        // alpha-tested surface may be a canopy, whose copies around a base would hang in air.
        let wind = if seen {
            Some(Confidence::High)
        } else {
            shape.map(|x| x.1)
        };
        if let Some(w) = wind {
            e.1 += 1;
            let kind = shape.map_or(Kind::Ground, |x| x.0);
            let scatter = shape.filter(|x| x.0 == Kind::Ground).map(|x| x.1);
            let vp = if seen { format!("{vp} seen") } else { vp };
            rows.push((w, kind, s, versions, Some(f), vp, scatter));
        }
    }
    // Seen surfaces the rigid index didn't cover (skinned canopies): wind only, shape unknown.
    for s in extra {
        rows.push((
            Confidence::High,
            Kind::Ground,
            s,
            0,
            None,
            "? seen, not in the pack".into(),
            None,
        ));
    }
    rows.sort_by(|a, b| {
        let p = |r: &Option<perihelion_mesh::foliage::Features>| r.map_or(0, |f| f.pieces);
        (a.0, a.1, std::cmp::Reverse(p(&a.4)), a.2).cmp(&(
            b.0,
            b.1,
            std::cmp::Reverse(p(&b.4)),
            b.2,
        ))
    });
    let head = "# Candidates (perihelion-mesh foliage_candidates), not yet seen on screen. \
                high: seen drawn alpha-tested (wind) or plant-shaped; medium likely; low \
                needs a check.\n";
    let (mut wind, mut scatter) = (head.to_string(), head.to_string());
    let mut n = [[0usize; 3]; 2];
    for (conf, kind, s, versions, f, vp, sc) in &rows {
        let k = match kind {
            Kind::Ground => "ground",
            Kind::Hanging => "hanging",
        };
        let shape = f.map_or_else(String::new, |f| {
            format!(
                " pieces={} tris={} cards={:.2} standing={:.2} strands={:.2} same_uv={:.2} open={:.2} versions={versions}",
                f.pieces, f.triangles, f.cards, f.standing, f.strands, f.same_uv, f.open
            )
        });
        // Hanging strands sway from their tops (`hang`).
        let hang = if *kind == Kind::Hanging { " hang" } else { "" };
        let _ = writeln!(
            wind,
            "{}{hang} # {} {k}{shape} vp={vp}",
            key_name(*s),
            conf.name()
        );
        n[0][*conf as usize] += 1;
        // Copies only of ground plants by shape, and fewer where the shape is less sure.
        if let Some(c) = sc {
            let copies = match c {
                Confidence::High => 3,
                Confidence::Medium => 2,
                Confidence::Low => 1,
            };
            let _ = writeln!(
                scatter,
                "{} {copies} 1.2 # {} {k}{shape} vp={vp}",
                key_name(*s),
                c.name()
            );
            n[1][*c as usize] += 1;
        }
    }
    let out = Path::new(out);
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    std::fs::write(out.join("wind.txt"), wind).map_err(|e| e.to_string())?;
    std::fs::write(out.join("scatter.txt"), scatter).map_err(|e| e.to_string())?;
    eprintln!(
        "unread {unread}; wind high/medium/low {:?}; scatter {:?}",
        n[0], n[1]
    );
    eprintln!("vertex program: surfaces, candidates");
    let mut v: Vec<_> = vps.into_iter().filter(|x| x.1.1 > 0).collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1.1));
    for (vp, (s, c)) in v.iter().take(30) {
        eprintln!("{vp} {s} {c}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_mesh_keys_do_not_emit_duplicates_in_extra() {
        let (k1, k2, k3, k_other) = (1u64, 2, 3, 4);
        let (k_skin1, k_skin2, k_unmapped, k_skin_missing) = (5u64, 6, 7, 8);
        let (s1, s2, s_skin, s_old) = (101u64, 102, 103, 104);
        let map = HashMap::from([
            (k1, s1),
            (k2, s1),
            (k3, s2),
            (k_other, s2),
            (k_skin1, s_skin),
            (k_skin2, s_skin),
        ]);
        let index = format!(
            "{} rigid 10 4 0,8\n\
             {} rigid 10 4 0,8\n\
             {} rigid 10 4 0,8\n\
             {} rigid 10 4 0,8\n\
             {} skinned 10 4 0,8\n\
             {} skinned 10 4 0,8\n\
             {} skinned 10 4 0,8\n",
            key_name(k1),
            key_name(k2),
            key_name(k3),
            key_name(k_unmapped),
            key_name(k_skin1),
            key_name(k_skin2),
            key_name(k_skin_missing),
        );
        // Minimal case: KNOWN lists a rigid mesh key mapped to s1; extra must stay empty.
        let one = collect_surfaces(&index, &HashSet::from([k1]), true, |k| map.get(&k).copied());
        assert_eq!(one.surfaces.get(&s1), Some(&(2, k1, true)));
        assert_eq!(one.extra, Vec::<u64>::new());

        let known = HashSet::from([
            k1,
            k2,
            k_other,
            k_skin1,
            k_skin2,
            k_unmapped,
            k_skin_missing,
            s_old,
        ]);
        let out = collect_surfaces(&index, &known, true, |k| map.get(&k).copied());
        assert_eq!(out.rigid, 4);
        assert_eq!(out.unmapped, 1);
        assert_eq!(out.surfaces.get(&s1), Some(&(2, k1, true)));
        assert_eq!(out.surfaces.get(&s2), Some(&(1, k3, true)));
        // Only the resolved unseen skinned surface (once) and the older raw surface key:
        // no rigid mesh keys, no raw skinned mesh keys, no unreadable index keys.
        assert_eq!(out.extra, vec![s_skin, s_old]);

        // Without a pack, unresolved entries in KNOWN are not emitted as surface keys.
        let no_pack = collect_surfaces(&index, &known, false, |k| map.get(&k).copied());
        assert_eq!(no_pack.extra, vec![s_skin]);
    }
}
