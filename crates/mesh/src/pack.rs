//! Mesh packs and mesh dumps on disk.
//!
//! A pack is a folder of `.glb` files, one per replaced mesh, named by its key as 16 hex
//! digits (`0123456789abcdef.glb`), plus `pack.txt`:
//!
//! ```text
//! format 1
//! hash rsx-mesh-1
//! layouts 0,1,2 0,2
//! ```
//!
//! `layouts` (optional) lists the vertex layouts (attribute registers) of the pack's meshes,
//! so draws of other layouts skip the lookup; [`smooth_dump`] writes it. A mesh copied in by
//! hand with a layout not listed is not drawn until its layout is added or the line removed.
//!
//! A dump folder (the backend hook's dump) holds the same names, plus `index.txt`: one line a
//! mesh, `key class vertices triangles layout note`. A dumped rigid mesh copied into a pack
//! unchanged draws exactly as the game's; edited in Blender (import glTF, edit, export glTF
//! binary with the same name) it draws the edit. [`smooth_dump`] makes a pack of every rigid
//! mesh in a dump, subdivided.
//!
//! `exclude.txt` (optional) leaves surfaces out of a pack without repacking it: one key a line
//! (16 hex digits, `#` starts a comment), a surface ([`subdiv::surface_key`]) or a single
//! mesh. Every mesh of an excluded surface is dropped when the pack opens, and the surface
//! isn't smoothed at runtime either, so it draws exactly as the game's in every pass.
//!
//! `fur.txt` (optional) names the surfaces that grow shell fur ([`crate::fur`]) when the hook's
//! fur switch is on: `SURFACE [SHELLS LENGTH]` a line, 16 hex digits then the
//! [`Fur`](crate::fur::Fur) settings (defaults where left out; LENGTH in the mesh's own position
//! units, 0 for a share of its size). Surfaces can also be listed in code
//! ([`crate::hook::add_fur`]).
//!
//! Two optional lists make foliage denser and sway, by surface ([`subdiv::surface_key`], 16
//! hex digits a line, `#` comments), whether or not the pack holds a mesh of the surface:
//!
//! - `scatter.txt`: `SURFACE [COPIES SPREAD]` ([`crate::scatter`]). A surface the pack doesn't
//!   hold is replaced by the draw's own mesh with the copies added.
//! - `wind.txt`: `SURFACE [hang]`. Every draw of the surface, in any pass and with any
//!   vertex program, sways with the foliage wind ([`crate::wind`]) as an alpha-tested canopy
//!   does, scaled to the surface's own plants ([`crate::wind::sway_of`]): for ferns, grass and
//!   hanging moss, whose vertex and pixel programs plants share with ground and walls. `hang`:
//!   it hangs (moss, vines), still at the top.
//!
//! With `scatter.txt`, draws of every layout are looked at, not only `layouts`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::cluster::Clustered;
use crate::glb::{self, Glb};
use crate::subdiv::{self, Options};
use crate::{HASH_SCHEME, Mesh};

/// A key as a file stem.
#[must_use]
pub fn key_name(key: u64) -> String {
    format!("{key:016x}")
}

/// A file stem's key: exactly 16 hex digits, any case.
#[must_use]
pub fn parse_key(s: &str) -> Option<u64> {
    (s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| u64::from_str_radix(s, 16).ok())
        .flatten()
}

/// `pack.txt`.
#[must_use]
pub fn manifest() -> String {
    format!("format 1\nhash {HASH_SCHEME}\n")
}

/// Writes `pack.txt` into `dir` (made if missing) unless one is there; true when written.
///
/// # Errors
/// When the folder or file can't be made.
pub fn init(dir: &Path) -> Result<bool, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join("pack.txt");
    if path.exists() {
        return Ok(false);
    }
    std::fs::write(&path, manifest()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(true)
}

fn glbs(dir: &Path) -> Result<Vec<(u64, PathBuf)>, String> {
    let mut v: Vec<(u64, PathBuf)> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("glb")))
        .filter_map(|p| {
            let k = parse_key(p.file_stem()?.to_str()?)?;
            Some((k, p))
        })
        .collect();
    v.sort();
    Ok(v)
}

/// Where a mesh's `.glb` bytes are: a file of its own (a pack made by hand or by an older
/// `mesh-pack`) or a range of a shard (`shard-NNN.bin`, listed in `index.txt`).
#[derive(Clone, Debug)]
enum Loc {
    File(PathBuf),
    Shard { shard: u32, off: u64, len: u64 },
}

fn shard_path(dir: &Path, shard: u32) -> PathBuf {
    dir.join(format!("shard-{shard:03}.bin"))
}

fn read_loc(dir: &Path, loc: &Loc) -> Result<Vec<u8>, String> {
    use std::io::{Read as _, Seek as _, SeekFrom};
    match loc {
        Loc::File(p) => std::fs::read(p).map_err(|e| format!("{}: {e}", p.display())),
        Loc::Shard { shard, off, len } => {
            let p = shard_path(dir, *shard);
            let mut f = std::fs::File::open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            // A corrupt index line must be an error, not a huge allocation.
            let size = f
                .metadata()
                .map_err(|e| format!("{}: {e}", p.display()))?
                .len();
            if off.checked_add(*len).is_none_or(|end| end > size) {
                return Err(format!(
                    "{}: {len} bytes at {off} run past its {size}",
                    p.display()
                ));
            }
            let mut b = vec![0; usize::try_from(*len).map_err(|e| e.to_string())?];
            f.seek(SeekFrom::Start(*off))
                .and_then(|_| f.read_exact(&mut b))
                .map_err(|e| format!("{}: {e}", p.display()))?;
            Ok(b)
        }
    }
}

/// `index.txt`: `m <key> <shard> <offset> <length>` for a mesh, `r <surface> ...` for a
/// surface's unsmoothed reference, `v <key> ...` for a virtualized mesh ([`Clustered`] bytes).
fn read_index(dir: &Path) -> (HashMap<u64, Loc>, HashMap<u64, Loc>, HashMap<u64, Loc>) {
    let (mut ms, mut rs, mut vs) = (HashMap::new(), HashMap::new(), HashMap::new());
    for line in std::fs::read_to_string(dir.join("index.txt"))
        .unwrap_or_default()
        .lines()
    {
        let w: Vec<&str> = line.split_whitespace().collect();
        let [kind, k, s, o, n] = w.as_slice() else {
            continue;
        };
        let (Some(k), Ok(shard), Ok(off), Ok(len)) =
            (parse_key(k), s.parse(), o.parse(), n.parse())
        else {
            continue;
        };
        let loc = Loc::Shard { shard, off, len };
        match *kind {
            "m" => {
                ms.insert(k, loc);
            }
            "r" => {
                rs.insert(k, loc);
            }
            "v" => {
                vs.insert(k, loc);
            }
            _ => {}
        }
    }
    (ms, rs, vs)
}

/// A pack folder: its meshes by key, read when first drawn.
pub struct Pack {
    files: HashMap<u64, Loc>,
    /// Each surface's unsmoothed reference, in a shard.
    refs: HashMap<u64, Loc>,
    /// The meshes' layouts, when `pack.txt` lists them.
    layouts: Option<std::collections::HashSet<u16>>,
    /// Each mesh's surface ([`subdiv::surface_key`]), when `surfaces.txt` lists them.
    surfaces: HashMap<u64, u64>,
    /// The surfaces of `surfaces`.
    surface_set: std::collections::HashSet<u64>,
    /// How the pack was smoothed (`pack.txt`'s `smooth` line), to smooth a version of one of
    /// its surfaces that it doesn't hold the same way.
    smooth: Option<Options>,
    /// `pack.txt`'s `skinned 1`: it may replace skinned meshes too.
    skinned: bool,
    /// `fur.txt`: the furry surfaces and how.
    fur: HashMap<u64, crate::fur::Fur>,
    /// `scatter.txt`: the plant surfaces drawn denser, and how.
    scatter: HashMap<u64, crate::scatter::Scatter>,
    /// `wind.txt`: the surfaces that sway, and whether each hangs.
    wind: HashMap<u64, bool>,
    /// Virtualized meshes by key ([`Clustered`]).
    virtuals: HashMap<u64, Loc>,
    /// `smooth.txt`: surfaces smoothed otherwise than the `smooth` line (a merged pack's).
    smooth_of: HashMap<u64, Options>,
    dir: PathBuf,
}

impl Pack {
    /// Reads `pack.txt`, `index.txt` (shards) and any loose `.glb` files.
    ///
    /// # Errors
    /// When `pack.txt` is missing, or names another format or key scheme.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let p = dir.join("pack.txt");
        let manifest = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let (mut format, mut scheme, mut layouts, mut smooth) = (None, None, None, None);
        let mut skinned = false;
        for line in manifest.lines() {
            match line.split_once(' ') {
                Some(("format", v)) => format = Some(v.trim().to_string()),
                Some(("hash", v)) => scheme = Some(v.trim().to_string()),
                Some(("layouts", v)) => {
                    layouts = Some(v.split_whitespace().map(layout_mask).collect());
                }
                Some(("smooth", v)) => smooth = parse_smooth(v),
                Some(("skinned", v)) => skinned = v.trim() == "1",
                _ => {}
            }
        }
        if format.as_deref() != Some("1") {
            return Err(format!("pack.txt: format {format:?}, this reads 1"));
        }
        if scheme.as_deref() != Some(HASH_SCHEME) {
            return Err(format!(
                "pack.txt: hash {scheme:?}, this computes {HASH_SCHEME}"
            ));
        }
        let mut surfaces = read_surfaces(dir);
        let (mut files, mut refs, mut virtuals) = read_index(dir);
        for (k, p) in glbs(dir)? {
            files.insert(k, Loc::File(p));
        }
        let out = read_exclude(dir);
        // An excluded surface draws as the game's: no copies either.
        let mut scatter = read_scatter(dir);
        if !out.is_empty() {
            scatter.retain(|s, _| !out.contains(s));
            files.retain(|k, _| {
                !out.contains(k) && surfaces.get(k).is_none_or(|s| !out.contains(s))
            });
            surfaces.retain(|k, s| !out.contains(k) && !out.contains(s));
            refs.retain(|s, _| !out.contains(s));
            virtuals.retain(|k, _| !out.contains(k));
        }
        Ok(Self {
            files,
            refs,
            layouts,
            surface_set: surfaces.values().copied().collect(),
            surfaces,
            smooth,
            skinned,
            fur: read_fur(dir),
            scatter,
            wind: read_wind(dir),
            virtuals,
            smooth_of: read_smooth_of(dir),
            dir: dir.to_path_buf(),
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.files.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// Whether it may replace skinned meshes (made with [`Filter::skinned`]).
    #[must_use]
    pub const fn skinned(&self) -> bool {
        self.skinned
    }

    /// Whether the pack may hold a mesh with these attribute registers (a bit each).
    #[must_use]
    pub fn accepts(&self, mask: u16) -> bool {
        !self.scatter.is_empty() || self.layouts.as_ref().is_none_or(|l| l.contains(&mask))
    }

    /// Whether the hook has anything to do with it: a mesh it holds, or a surface it scatters
    /// or sways (a pack of lists alone counts).
    #[must_use]
    pub fn in_use(&self) -> bool {
        self.replaces_any() || self.has_wind()
    }

    /// How many surfaces `scatter.txt` lists.
    #[must_use]
    pub fn scatter_len(&self) -> usize {
        self.scatter.len()
    }

    /// How many surfaces `wind.txt` lists.
    #[must_use]
    pub fn wind_len(&self) -> usize {
        self.wind.len()
    }

    /// Whether it replaces anything: a mesh it holds, or a surface it scatters.
    #[must_use]
    pub fn replaces_any(&self) -> bool {
        !self.files.is_empty() || !self.scatter.is_empty() || !self.virtuals.is_empty()
    }

    /// Whether a version of `surface` that it doesn't hold is replaced: smoothed like the
    /// pack's versions, or scattered.
    #[must_use]
    pub fn wants(&self, surface: u64) -> bool {
        self.has_surface(surface) || self.scatter.contains_key(&surface)
    }

    /// How `surface` is thickened, when `scatter.txt` lists it.
    #[must_use]
    pub fn scatter_of(&self, surface: u64) -> Option<crate::scatter::Scatter> {
        self.scatter.get(&surface).copied()
    }

    /// Whether `wind.txt` lists any surface.
    #[must_use]
    pub fn has_wind(&self) -> bool {
        !self.wind.is_empty()
    }

    /// Whether `surface` sways (`wind.txt`): `Some(hangs)`.
    #[must_use]
    pub fn sways(&self, surface: u64) -> Option<bool> {
        self.wind.get(&surface).copied()
    }

    #[must_use]
    pub fn contains(&self, key: u64) -> bool {
        self.files.contains_key(&key)
    }

    /// Every key the pack holds, in order.
    #[must_use]
    pub fn keys(&self) -> Vec<u64> {
        let mut k: Vec<u64> = self.files.keys().copied().collect();
        k.sort_unstable();
        k
    }

    /// The surface `key`'s mesh is a version of, when the pack lists it.
    #[must_use]
    pub fn surface_of(&self, key: u64) -> Option<u64> {
        self.surfaces.get(&key).copied()
    }

    /// Whether some mesh of the pack is a version of `surface`.
    #[must_use]
    pub fn has_surface(&self, surface: u64) -> bool {
        self.surface_set.contains(&surface)
    }

    /// `surface`'s unsmoothed reference, when its group had one (in a shard, or in
    /// `surfaces/<surface>.glb` in an older pack), with its bone index and weight registers
    /// ([`Options::bones`], [`Options::weights`]).
    ///
    /// # Errors
    /// When the reference doesn't read.
    #[allow(clippy::type_complexity)]
    pub fn reference(
        &self,
        surface: u64,
    ) -> Result<Option<(Mesh, Option<u8>, Option<u8>)>, String> {
        let Some(g) = self.reference_glb(surface)? else {
            return Ok(None);
        };
        mesh_of_dump(&g)
            .map(|m| {
                let e = g.extras.as_ref();
                Some((m, bones_of(e), weights_of(e)))
            })
            .ok_or_else(|| format!("{}: reference not a dump", key_name(surface)))
    }

    /// [`Pack::reference`] as read, with the dump's extras (class, layout, vertex program).
    ///
    /// # Errors
    /// When the reference doesn't read.
    pub fn reference_glb(&self, surface: u64) -> Result<Option<Glb>, String> {
        let bytes = if let Some(loc) = self.refs.get(&surface) {
            read_loc(&self.dir, loc)?
        } else {
            let p = self
                .dir
                .join("surfaces")
                .join(format!("{}.glb", key_name(surface)));
            if !p.exists() {
                return Ok(None);
            }
            std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?
        };
        glb::read(&bytes).map(Some)
    }

    /// `m`, a version of one of the pack's surfaces that the pack doesn't hold (another
    /// instance's data), smoothed as the pack smoothed that surface: with the surface's
    /// reference when it had one, so it gets exactly the same points as the versions in the
    /// pack, in its own layout with its own values.
    ///
    /// # Errors
    /// When the pack doesn't hold `m`'s surface, has no `smooth` line, or its reference
    /// doesn't read.
    pub fn derive(&self, m: &Mesh) -> Result<Mesh, String> {
        self.derive_at(m, None)
    }

    /// [`Pack::derive`] at `levels` levels of smoothing instead of the surface's own (`None`:
    /// its own), for distance levels ([`crate::skin_lod`]).
    ///
    /// # Errors
    /// As [`Pack::derive`].
    pub fn derive_at(&self, m: &Mesh, levels: Option<u32>) -> Result<Mesh, String> {
        let surface = subdiv::surface_key(m);
        if !self.has_surface(surface) {
            return Err("not a surface of the pack".into());
        }
        let o = self
            .smooth_of
            .get(&surface)
            .copied()
            .or(self.smooth)
            .ok_or("pack.txt has no smooth line")?;
        let r = self.reference(surface)?;
        let o = Options {
            bones: r.as_ref().and_then(|x| x.1),
            weights: r.as_ref().and_then(|x| x.2),
            levels: levels.unwrap_or(o.levels),
            ..o
        };
        let mut s = subdiv::smooth_like(r.as_ref().map(|x| &x.0), m, &o);
        // As at pack time, so every version and level shades alike.
        crate::edge_shade::shade_skinned(m, &mut s, &o);
        Ok(s)
    }

    /// How `surface` grows fur, when `fur.txt` lists it.
    #[must_use]
    pub fn fur_of(&self, surface: u64) -> Option<crate::fur::Fur> {
        self.fur.get(&surface).copied()
    }

    /// The base of the replacement for `m`, a mesh the pack doesn't hold: smoothed like its
    /// surface ([`Pack::derive`]) when the pack has the surface, else `m` itself when
    /// `scatter.txt` lists it (the copies are added after).
    ///
    /// # Errors
    /// When the pack neither has nor scatters `m`'s surface, or [`Pack::derive`] fails.
    pub fn unheld(&self, m: &Mesh) -> Result<Mesh, String> {
        let surface = subdiv::surface_key(m);
        if self.has_surface(surface) {
            self.derive(m)
        } else if self.scatter.contains_key(&surface) {
            Ok(m.clone())
        } else {
            Err("not a surface of the pack".into())
        }
    }

    /// Whether `key` has a virtualized version.
    #[must_use]
    pub fn has_virtual(&self, key: u64) -> bool {
        self.virtuals.contains_key(&key)
    }

    /// The virtualized meshes' keys, ascending.
    #[must_use]
    pub fn virtual_keys(&self) -> Vec<u64> {
        let mut v: Vec<u64> = self.virtuals.keys().copied().collect();
        v.sort_unstable();
        v
    }

    /// The virtualized version of `key`.
    ///
    /// # Errors
    /// When the pack has none, or it doesn't read.
    pub fn load_virtual(&self, key: u64) -> Result<Clustered, String> {
        let loc = self.virtuals.get(&key).ok_or("no virtualized version")?;
        Clustered::from_bytes(&read_loc(&self.dir, loc)?)
            .ok_or_else(|| format!("{}: not a clustered mesh", key_name(key)))
    }

    /// The replacement for `key`.
    ///
    /// # Errors
    /// When the pack has none, or it doesn't read.
    pub fn load(&self, key: u64) -> Result<Glb, String> {
        let loc = self.files.get(&key).ok_or("not in the pack")?;
        glb::read(&read_loc(&self.dir, loc)?).map_err(|e| format!("{}: {e}", key_name(key)))
    }
}

/// `smooth.txt`: `SURFACE levels hard_dot normal_creases pin recompute_normals` a line (the
/// `smooth` line's values), for the surfaces smoothed otherwise; `#` starts a comment.
fn read_smooth_of(dir: &Path) -> HashMap<u64, Options> {
    std::fs::read_to_string(dir.join("smooth.txt"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let (k, v) = l.split('#').next()?.trim().split_once(' ')?;
            Some((parse_key(k)?, parse_smooth(v)?))
        })
        .collect()
}

/// `pack.txt`'s `smooth` line: `levels hard_dot normal_creases pin recompute_normals`, then
/// optionally the bend dot product past which edges split ([`Options::adaptive`], `-` for none)
/// and then the bevel's width ([`Options::bevel`]).
pub(crate) fn parse_smooth(v: &str) -> Option<Options> {
    let w: Vec<&str> = v.split_whitespace().collect();
    let flag = |s: &str| match s {
        "1" => Some(true),
        "0" => Some(false),
        _ => None,
    };
    let opt = |s: &str| {
        if s == "-" {
            Some(None)
        } else {
            s.parse().ok().map(Some)
        }
    };
    let (base, adaptive, bevel) = match w.as_slice() {
        [base @ .., a, b] if w.len() == 7 => (base, opt(a)?, Some(b.parse().ok()?)),
        [base @ .., a] if w.len() == 6 => (base, opt(a)?, None),
        base => (base, None, None),
    };
    match base {
        [l, h, n, p, r] => Some(Options {
            levels: l.parse().ok()?,
            hard_dot: h.parse().ok()?,
            normal_creases: flag(n)?,
            pin: flag(p)?,
            recompute_normals: flag(r)?,
            bones: None,
            weights: None,
            adaptive,
            bevel,
        }),
        _ => None,
    }
}

/// `pack.txt`'s `smooth` line for `o`.
#[must_use]
pub fn smooth_line(o: &Options) -> String {
    let adaptive = match (o.adaptive, o.bevel) {
        (a, Some(b)) => format!(
            " {} {b}",
            a.map_or_else(|| "-".to_owned(), |a| a.to_string())
        ),
        (Some(a), None) => format!(" {a}"),
        (None, None) => String::new(),
    };
    format!(
        "smooth {} {} {} {} {}{adaptive}\n",
        o.levels,
        o.hard_dot,
        u8::from(o.normal_creases),
        u8::from(o.pin),
        u8::from(o.recompute_normals)
    )
}

/// `exclude.txt`: the keys left out of the pack.
fn read_exclude(dir: &Path) -> std::collections::HashSet<u64> {
    std::fs::read_to_string(dir.join("exclude.txt"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| parse_key(l.split('#').next()?.trim()))
        .collect()
}

/// A list's lines: the first word a surface key, then the rest; `#` starts a comment.
fn list_lines(dir: &Path, name: &str) -> Vec<(u64, Vec<String>)> {
    std::fs::read_to_string(dir.join(name))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let mut w = l.split('#').next()?.split_whitespace();
            let k = parse_key(w.next()?)?;
            Some((k, w.map(str::to_string).collect()))
        })
        .collect()
}

/// `scatter.txt`: `SURFACE [COPIES SPREAD]` a line.
fn read_scatter(dir: &Path) -> HashMap<u64, crate::scatter::Scatter> {
    let d = crate::scatter::Scatter::default();
    list_lines(dir, "scatter.txt")
        .into_iter()
        .map(|(k, w)| {
            let copies = w
                .first()
                .and_then(|x| x.parse().ok())
                .unwrap_or(d.copies)
                .min(16);
            let spread = w
                .get(1)
                .and_then(|x| x.parse().ok())
                .filter(|x: &f32| x.is_finite() && *x >= 0.0)
                .unwrap_or(d.spread);
            (k, crate::scatter::Scatter { copies, spread })
        })
        .collect()
}

/// `fur.txt`: `SURFACE [SHELLS LENGTH]` a line (a third number, the old density, is ignored).
fn read_fur(dir: &Path) -> HashMap<u64, crate::fur::Fur> {
    let d = crate::fur::Fur::default();
    list_lines(dir, "fur.txt")
        .into_iter()
        .map(|(k, w)| {
            let shells = w
                .first()
                .and_then(|x| x.parse().ok())
                .unwrap_or(d.shells)
                .clamp(1, 32);
            let length = w.get(1).and_then(|x| x.parse().ok()).unwrap_or(d.length);
            (
                k,
                crate::fur::Fur {
                    shells,
                    length,
                    ..d
                },
            )
        })
        .collect()
}

/// `wind.txt`: `SURFACE [hang]` a line.
fn read_wind(dir: &Path) -> HashMap<u64, bool> {
    list_lines(dir, "wind.txt")
        .into_iter()
        .map(|(k, w)| (k, w.first().is_some_and(|w| w == "hang")))
        .collect()
}

/// `surfaces.txt`: a line `<key> <surface>` per mesh, both 16 hex digits.
fn read_surfaces(dir: &Path) -> HashMap<u64, u64> {
    std::fs::read_to_string(dir.join("surfaces.txt"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let (k, s) = l.split_once(' ')?;
            Some((parse_key(k)?, parse_key(s.trim())?))
        })
        .collect()
}

/// What [`check`] or [`smooth_dump`] found: each line names a file.
#[derive(Debug, Default)]
pub struct Report {
    pub meshes: usize,
    pub skipped: usize,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

/// Checks a pack: its manifest and that every mesh reads.
///
/// # Errors
/// When the manifest is missing or wrong, so nothing would load the pack.
pub fn check(dir: &Path) -> Result<Report, String> {
    let pack = Pack::open(dir)?;
    let mut r = Report::default();
    // Files the pack never loads: not named <16 hex digits>.glb.
    for e in std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
    {
        let p = e.path();
        if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("glb"))
            && p.file_stem()
                .and_then(|x| x.to_str())
                .and_then(parse_key)
                .is_none()
        {
            r.errors
                .push(format!("{}: not <16 hex digits>.glb", p.display()));
        }
    }
    for key in pack.keys() {
        let name = key_name(key);
        match pack.load(key) {
            Ok(g) => {
                r.meshes += 1;
                if g.normals.is_none() && g.custom.is_empty() {
                    r.warnings.push(format!(
                        "{name}: no normals; they come from the nearest original vertex"
                    ));
                }
            }
            Err(e) => r.errors.push(format!("{name}: {e}")),
        }
    }
    Ok(r)
}

/// The extras a dump writes on a mesh.
#[must_use]
pub fn dump_extras(m: &Mesh, key: u64, class: &str, vs_hash: u64, bone_attr: Option<u8>) -> Value {
    let sem = m.semantics();
    let mut e = json!({
        "key": key_name(key),
        "hash": HASH_SCHEME,
        "class": class,
        "layout": m.attrs,
        "semantics": {
            "POSITION": m.attrs[sem.position],
            "NORMAL": sem.normal.map(|s| m.attrs[s]),
            "TEXCOORD_0": sem.texcoord.map(|s| m.attrs[s]),
            "COLOR_0": sem.color.map(|s| m.attrs[s]),
        },
        "vertex_program": format!("{vs_hash:016x}"),
    });
    if let Some(b) = bone_attr {
        e["bone_index_attr"] = b.into();
        e["note"] = "bind pose as the vertex program reads it; the bone index register is kept raw in _ATTR<n>, no glTF skin (weights found from the data when the mesh is smoothed)".into();
    }

    e
}

/// A dumped mesh back as it was drawn, or `None` when it isn't a dump; see [`read_dump`].
#[must_use]
pub fn mesh_of_dump(g: &Glb) -> Option<Mesh> {
    read_dump(g).ok()
}

/// A dumped mesh, possibly edited in Blender, back in its own layout.
///
/// The registers the `semantics` extras name take their values from the standard glTF
/// attributes (POSITION, NORMAL, `TEXCOORD_0`, `COLOR_0`), put back in the register's own
/// format: the w of a position, the length and w of a normal, the z and w of a texture
/// coordinate are kept from the raw `_ATTR<n>` copy. A value within rounding of the raw copy
/// keeps the raw bits, so an unedited dump reads back exactly. Every other register comes from
/// its raw `_ATTR<n>` column; when the vertex count changed and that column didn't travel with
/// the vertices, it's an error naming the register.
///
/// # Errors
/// No `layout` extras, or a register with no values for the vertices.
pub fn read_dump(g: &Glb) -> Result<Mesh, String> {
    let e = g.extras.as_ref().ok_or("not a dump: no mesh extras")?;
    let layout: Vec<u8> = e
        .get("layout")
        .and_then(Value::as_array)
        .ok_or("not a dump: no layout in the extras")?
        .iter()
        .map(|v| v.as_u64().and_then(|x| u8::try_from(x).ok()))
        .collect::<Option<_>>()
        .ok_or("not a dump: a bad register in the layout")?;
    let sem = |name: &str| {
        e.get("semantics")
            .and_then(|s| s.get(name))
            .and_then(Value::as_u64)
            .and_then(|x| u8::try_from(x).ok())
    };
    let (sp, sn, st, sc) = (
        sem("POSITION"),
        sem("NORMAL"),
        sem("TEXCOORD_0"),
        sem("COLOR_0"),
    );
    let n = g.positions.len();
    let normals = g.normals.as_deref().unwrap_or_default();
    let uvs = g.uvs.as_deref().unwrap_or_default();
    let colors = g.colors.as_deref().unwrap_or_default();
    let mut cols: Vec<Vec<[f32; 4]>> = Vec::with_capacity(layout.len());
    for &a in &layout {
        let raw = g.custom.get(&a).filter(|c| c.len() == n);
        let std_kind = if Some(a) == sp {
            Some(Std::Position)
        } else if Some(a) == sn && g.normals.is_some() {
            Some(Std::Normal)
        } else if Some(a) == st && g.uvs.is_some() {
            Some(Std::Uv)
        } else if Some(a) == sc && g.colors.is_some() {
            Some(Std::Color)
        } else {
            None
        };
        let Some(kind) = std_kind else {
            let raw = raw.ok_or_else(|| {
                format!(
                    "_ATTR{a} (register {a}) has no values for the {n} vertices: the vertex count or order changed and the raw attribute didn't travel with the vertices (export with custom attributes on), and it isn't a position, normal, texture coordinate or colour that can be rebuilt"
                )
            })?;
            cols.push(raw.clone());
            continue;
        };
        // The raw copy's format for vertices without one (new vertices after an edit that
        // dropped the column): w 1 for positions, 0 for normals, z 0 w 1 for UVs.
        let fallback = match kind {
            Std::Position | Std::Uv => [0.0, 0.0, 0.0, 1.0],
            Std::Normal | Std::Color => [0.0; 4],
        };
        let col = (0..n)
            .map(|v| {
                let r = raw.map_or(fallback, |c| c[v]);
                match kind {
                    Std::Position => merge(r, &g.positions[v], 1e-5),
                    Std::Uv => merge(r, &uvs[v], 1e-5),
                    Std::Color => merge(r, &colors[v], 2e-3),
                    Std::Normal => {
                        let s = normals[v];
                        let l = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                        let unit = if l > 0.0 {
                            [r[0] / l, r[1] / l, r[2] / l]
                        } else {
                            [0.0, 0.0, 1.0]
                        };
                        // Keep the raw bits only when there are some: a new vertex has the zero
                        // fallback, which must take the rebuilt normal, never stay zero.
                        if l > 0.0 && close(&unit, &s, 1e-4) {
                            r
                        } else {
                            let k = if l > 0.0 { l } else { 1.0 };
                            [s[0] * k, s[1] * k, s[2] * k, r[3]]
                        }
                    }
                }
            })
            .collect();
        cols.push(col);
    }
    let verts = (0..n)
        .flat_map(|v| cols.iter().map(move |c| c[v]))
        .collect();
    Ok(Mesh {
        attrs: layout,
        verts,
        indices: g.indices.clone(),
    })
}

#[derive(Clone, Copy)]
enum Std {
    Position,
    Normal,
    Uv,
    Color,
}

fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
    a.iter()
        .zip(b)
        .all(|(x, y)| (x - y).abs() <= tol * x.abs().max(1.0))
}

/// `raw` with its first components from `std`, unless they're within rounding already.
fn merge(raw: [f32; 4], std: &[f32], tol: f32) -> [f32; 4] {
    if close(&raw[..std.len()], std, tol) {
        return raw;
    }
    let mut out = raw;
    out[..std.len()].copy_from_slice(std);
    out
}

/// Which dumped meshes [`smooth_dump`] takes.
#[derive(Clone, Debug, Default)]
pub struct Filter {
    /// Only these keys (all when empty).
    pub keys: Vec<u64>,
    /// Skip meshes with more triangles than this (0: no limit).
    pub max_tris: usize,
    /// Skip meshes with fewer triangles than this.
    pub min_tris: usize,
    /// Also skinned meshes (characters): new points between bones follow one end's bones
    /// ([`Options::bones`]).
    pub skinned: bool,
    /// Skinned meshes only (heroes at their own level count, packed in a run of their own).
    pub only_skinned: bool,
}

/// A bone weight register a dump names (`bone_weight_attr`, set by hand), else found from the
/// data ([`subdiv::weight_slot`]).
fn weights_of(extras: Option<&Value>) -> Option<u8> {
    extras?
        .get("bone_weight_attr")
        .and_then(Value::as_u64)
        .and_then(|b| u8::try_from(b).ok())
}

/// A dump's bone index register ([`dump_extras`]'s `bone_index_attr`), or
/// [`subdiv::ANY_BONE`] for a skinned mesh whose program computes its index.
fn bones_of(extras: Option<&Value>) -> Option<u8> {
    let e = extras?;
    e.get("bone_index_attr")
        .and_then(Value::as_u64)
        .and_then(|b| u8::try_from(b).ok())
        .or_else(|| (e.get("class")?.as_str()? == "skinned").then_some(subdiv::ANY_BONE))
}

/// `0,1,2` as a mask with those bits.
fn layout_mask(l: &str) -> u16 {
    l.split(',')
        .filter_map(|a| a.parse::<u8>().ok())
        .filter(|&a| a < 16)
        .fold(0, |m, a| m | 1 << a)
}

/// A mask as `0,1,2`.
fn layout_name(mask: u16) -> String {
    (0..16u8)
        .filter(|a| mask >> a & 1 != 0)
        .map(|a| a.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

/// Every rigid mesh in the dump `src`, subdivided, into the pack `dst` (made and given a
/// `pack.txt` if missing). A pack already in `dst` is added to, one shard a run: keys it
/// has are skipped, and a surface it has is smoothed against its stored reference.
///
/// # Errors
/// When `src` can't be listed or `dst` can't be made.
pub fn smooth_dump(src: &Path, dst: &Path, o: &Options, f: &Filter) -> Result<Report, String> {
    init(dst)?;
    // A pack already there (an earlier level's run) is added to: its meshes are kept, and a
    // surface it already has is smoothed against its reference, so every run gives a surface
    // the same points. The layouts line covers the pack's meshes: kept up to date only when
    // the pack starts empty or already has one.
    let old = Pack::open(dst).ok();
    if let Some(p) = &old
        && let Some(po) = &p.smooth
        && !p.is_empty()
        && smooth_line(po) != smooth_line(o)
    {
        return Err(format!(
            "{}: smoothed with other settings ({})",
            dst.display(),
            smooth_line(po).trim()
        ));
    }
    let mut layouts = old.as_ref().and_then(|p| {
        if p.is_empty() {
            Some(std::collections::BTreeSet::new())
        } else {
            p.layouts.clone().map(|l| l.into_iter().collect())
        }
    });
    let mut r = Report::default();
    // Every rigid mesh first, then each surface (all its layouts) smoothed as one group, so a
    // depth or shadow pass and the material pass of one surface get the same points.
    let meshes = rigid_meshes(src, f, &mut r)?;
    let mut groups: std::collections::BTreeMap<u64, Vec<usize>> = std::collections::BTreeMap::new();
    for (i, (key, m, _)) in meshes.iter().enumerate() {
        if old.as_ref().is_some_and(|p| p.contains(*key)) {
            r.skipped += 1;
            continue;
        }
        groups.entry(subdiv::surface_key(m)).or_default().push(i);
    }
    // Each mesh's surface goes in `surfaces.txt`, so the hook can tell a version of a smoothed
    // surface that the pack doesn't hold (another instance's data) and smooth it alike.
    let mut surfaces: std::collections::BTreeMap<u64, u64> =
        read_surfaces(dst).into_iter().collect();
    // One new shard for this run: the meshes and new references, listed in `index.txt`.
    let shard = (0..u32::MAX)
        .find(|&n| !shard_path(dst, n).exists())
        .unwrap_or_default();
    let mut out = ShardOut {
        path: shard_path(dst, shard),
        shard,
        bytes: Vec::new(),
        index: String::new(),
    };
    for (&surface, members) in &groups {
        let ms: Vec<&Mesh> = members.iter().map(|&i| &meshes[i].1).collect();
        let bones = members.iter().find_map(|&i| bones_of(meshes[i].2.as_ref()));
        let weights = members
            .iter()
            .find_map(|&i| weights_of(meshes[i].2.as_ref()));
        let o = &Options {
            bones,
            weights,
            ..*o
        };
        let known = old.as_ref().filter(|p| p.has_surface(surface));
        let smoothed: Vec<Mesh> = if let Some(p) = known {
            let reference = match p.reference(surface) {
                Ok(x) => x,
                Err(e) => {
                    r.errors.push(e);
                    continue;
                }
            };
            ms.iter()
                .map(|m| subdiv::smooth_like(reference.as_ref().map(|x| &x.0), m, o))
                .collect()
        } else {
            // The surface's reference, unsmoothed, for versions drawn later that the dump
            // missed.
            if let Some(ri) = subdiv::reference_of(&ms, o) {
                let (key, m, extras) = &meshes[members[ri]];
                out.push(
                    'r',
                    surface,
                    &glb::write(
                        m,
                        &m.semantics(),
                        &key_name(*key),
                        extras.clone().unwrap_or_else(|| json!({})),
                    ),
                );
            }
            subdiv::smooth_group(&ms, o)
        };
        for (&i, mut s) in members.iter().zip(smoothed) {
            let (key, m, extras) = &meshes[i];
            let mut extras = extras.clone().unwrap_or_else(|| json!({}));
            let shaded = crate::edge_shade::shade_skinned(m, &mut s, o);
            if shaded > 0 {
                extras["edge_shaded"] = json!(shaded);
            }
            extras["smoothed"] = json!({
                "levels": o.levels,
                "hard_dot": o.hard_dot,
                "normal_creases": o.normal_creases,
                "pin": o.pin,
                "layouts_in_group": members.len(),
            });
            out.push(
                'm',
                *key,
                &glb::write(&s, &m.semantics(), &key_name(*key), extras),
            );
            r.meshes += 1;
            surfaces.insert(*key, surface);
            if let Some(l) = layouts.as_mut() {
                l.insert(
                    s.attrs
                        .iter()
                        .filter(|&&a| a < 16)
                        .fold(0u16, |m, &a| m | 1 << a),
                );
            }
        }
    }
    out.finish(dst)?;
    let mut text = String::new();
    for (&k, &s) in &surfaces {
        text.push_str(&key_name(k));
        text.push(' ');
        text.push_str(&key_name(s));
        text.push('\n');
    }
    std::fs::write(dst.join("surfaces.txt"), text).map_err(|e| format!("surfaces.txt: {e}"))?;
    if let Some(l) = layouts {
        let names: Vec<String> = l.into_iter().map(layout_name).collect();
        let skinned = f.skinned || f.only_skinned || old.as_ref().is_some_and(Pack::skinned);
        let text = format!(
            "{}layouts {}\n{}{}",
            manifest(),
            names.join(" "),
            smooth_line(o),
            if skinned { "skinned 1\n" } else { "" }
        );
        std::fs::write(dst.join("pack.txt"), text).map_err(|e| format!("pack.txt: {e}"))?;
    }
    Ok(r)
}

/// How [`virtual_dump`] treats one surface it rebuilds.
#[cfg(feature = "build")]
#[derive(Clone, Debug)]
pub struct RebuildSurface {
    /// Ground the game walks on: heights only rise, and the game's own points move too.
    pub ground: bool,
    /// The texture's height, when there is one (else the detail layer alone).
    pub height: Option<crate::displace::Height>,
}

/// Every rigid mesh in the dump `src`, virtualized into the pack `dst` (made and given a
/// `pack.txt` if missing; a surface whose keys it all has is skipped, a partly done one
/// redone whole): each surface in `rebuild` rebuilt with [`crate::dense::rebuild_group`] first, then every layout of a surface clustered as one
/// ([`crate::cluster::build`] on the reference layout, [`Clustered::remap`] to the others),
/// with a ray-tracing proxy at about the original's triangle count. `pack.txt` says
/// `virtual 1` and lists the layouts, keeping its other lines.
///
/// # Errors
/// When `src` can't be listed or `dst` can't be made.
#[cfg(feature = "build")]
pub fn virtual_dump<S: std::hash::BuildHasher>(
    src: &Path,
    dst: &Path,
    rebuild: &HashMap<u64, RebuildSurface, S>,
    o: &crate::dense::Rebuild,
    f: &Filter,
) -> Result<Report, String> {
    init(dst)?;
    let old = Pack::open(dst).ok();
    let mut layouts: std::collections::BTreeSet<u16> = old
        .as_ref()
        .and_then(|p| p.layouts.clone())
        .map_or_default(|l| l.into_iter().collect());
    let mut r = Report::default();
    let meshes = rigid_meshes(src, f, &mut r)?;
    let mut groups: std::collections::BTreeMap<u64, Vec<usize>> = std::collections::BTreeMap::new();
    for (i, (_, m, _)) in meshes.iter().enumerate() {
        groups.entry(subdiv::surface_key(m)).or_default().push(i);
    }
    // A surface is redone whole, or not at all, so its passes keep one hierarchy.
    groups.retain(|_, members| {
        let done = members
            .iter()
            .all(|&i| old.as_ref().is_some_and(|p| p.has_virtual(meshes[i].0)));
        if done {
            r.skipped += members.len();
        }
        !done
    });
    let shard = (0..u32::MAX)
        .find(|&n| !shard_path(dst, n).exists())
        .unwrap_or_default();
    let mut out = ShardOut {
        path: shard_path(dst, shard),
        shard,
        bytes: Vec::new(),
        index: String::new(),
    };
    for (surface, members) in &groups {
        let ms: Vec<&Mesh> = members.iter().map(|&i| &meshes[i].1).collect();
        let original = ms.iter().map(|m| m.triangle_count()).max().unwrap_or(0);
        let dense: Vec<Mesh> = rebuild.get(surface).map_or_else(
            || ms.iter().map(|&m| m.clone()).collect(),
            |s| {
                let ro = crate::dense::Rebuild {
                    outward: s.ground || o.outward,
                    pin: o.pin && !s.ground,
                    ..*o
                };
                crate::dense::rebuild_group(&ms, s.height.as_ref(), &ro)
                    .into_iter()
                    .map(|x| x.mesh)
                    .collect()
            },
        );
        let refs: Vec<&Mesh> = dense.iter().collect();
        let ri = subdiv::reference_of(&refs, &Options::default())
            .or_else(|| (0..refs.len()).max_by_key(|&i| refs[i].attrs.len()))
            .unwrap_or(0);
        let built = crate::cluster::build(refs[ri], original);
        for (&i, d) in members.iter().zip(&dense) {
            let key = meshes[i].0;
            let Some(c) = (if std::ptr::eq(d, refs[ri]) {
                Some(built.clone())
            } else {
                built.remap(d)
            }) else {
                r.errors.push(format!(
                    "{}: its layout doesn't share the surface's points",
                    key_name(key)
                ));
                continue;
            };
            out.push('v', key, &c.to_bytes());
            r.meshes += 1;
            layouts.insert(
                d.attrs
                    .iter()
                    .filter(|&&a| a < 16)
                    .fold(0u16, |m, &a| m | 1 << a),
            );
        }
    }
    if r.meshes == 0 {
        return Ok(r);
    }
    out.finish(dst)?;
    let names: Vec<String> = layouts.into_iter().map(layout_name).collect();
    // Every other line (`smooth` and the like) carries over.
    let kept: String = std::fs::read_to_string(dst.join("pack.txt"))
        .unwrap_or_default()
        .lines()
        .filter(|l| {
            let word = l.split_whitespace().next().unwrap_or("");
            !matches!(word, "format" | "hash" | "layouts" | "virtual")
        })
        .flat_map(|l| [l, "\n"])
        .collect();
    std::fs::write(
        dst.join("pack.txt"),
        format!(
            "{}layouts {}\n{kept}virtual 1\n",
            manifest(),
            names.join(" ")
        ),
    )
    .map_err(|e| format!("pack.txt: {e}"))?;
    Ok(r)
}

/// Every rigid mesh of the dump `src` that `f` takes (skinned ones too when `f` asks), with its extras; the rest counted in
/// `r` as skipped, unreadable ones as errors.
/// What smoothing would make of a dump's meshes, without writing a pack: per mesh its key,
/// class, triangles, whether its skin blends ([`subdiv::weight_slot`] found a weight register
/// beside a known bone index register), and its triangles at `o`'s levels split fully and,
/// with `adaptive`, split only where the surface bends. A last line gives the totals.
///
/// # Errors
/// When the dump folder doesn't read.
pub fn survey(src: &Path, o: &Options, adaptive: f32, f: &Filter) -> Result<String, String> {
    use std::fmt::Write as _;
    let mut r = Report::default();
    let meshes = rigid_meshes(src, f, &mut r)?;
    let mut out = String::new();
    let (mut tris, mut full, mut bent, mut blends) = (0usize, 0usize, 0usize, 0usize);
    for (key, m, extras) in &meshes {
        let e = extras.as_ref();
        let bones = bones_of(e);
        let class = e
            .and_then(|e| e.get("class"))
            .and_then(Value::as_str)
            .unwrap_or("?");
        let sem = m.semantics();
        let blend = bones
            .filter(|&b| b != subdiv::ANY_BONE)
            .and_then(|b| m.attrs.iter().position(|&a| a == b))
            .filter(|&is| is != sem.position)
            .and_then(|is| {
                weights_of(e)
                    .and_then(|w| m.attrs.iter().position(|&a| a == w))
                    .or_else(|| subdiv::weight_slot(m, &sem, is))
            })
            .is_some();
        let o = Options {
            bones,
            weights: weights_of(e),
            ..*o
        };
        let a = subdiv::smooth(
            m,
            &Options {
                adaptive: Some(adaptive),
                ..o
            },
        )
        .triangle_count();
        let fl = subdiv::smooth(
            m,
            &Options {
                adaptive: None,
                ..o
            },
        )
        .triangle_count();
        let t = m.triangle_count();
        let _ = writeln!(
            out,
            "{} {class} tris {t} full {fl} adaptive {a} blend {}",
            key_name(*key),
            u8::from(blend)
        );
        tris += t;
        full += fl;
        bent += a;
        blends += usize::from(blend);
    }
    let _ = writeln!(
        out,
        "total meshes {} tris {tris} full {full} adaptive {bent} blend {blends} skipped {} errors {}",
        meshes.len(),
        r.skipped,
        r.errors.len()
    );
    Ok(out)
}

fn rigid_meshes(
    src: &Path,
    f: &Filter,
    r: &mut Report,
) -> Result<Vec<(u64, Mesh, Option<Value>)>, String> {
    let mut meshes: Vec<(u64, Mesh, Option<Value>)> = Vec::new();
    for (key, p) in glbs(src)? {
        if !f.keys.is_empty() && !f.keys.contains(&key) {
            continue;
        }
        let name = p
            .file_name()
            .map_or_default(|n| n.to_string_lossy().into_owned());
        let g = match std::fs::read(&p)
            .map_err(|e| e.to_string())
            .and_then(|b| glb::read(&b))
        {
            Ok(g) => g,
            Err(e) => {
                r.errors.push(format!("{name}: {e}"));
                continue;
            }
        };
        let class = g
            .extras
            .as_ref()
            .and_then(|e| e.get("class"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let skinned_ok = (f.skinned || f.only_skinned) && class == "skinned";
        if !(skinned_ok || (class == "rigid" && !f.only_skinned)) {
            r.skipped += 1;
            continue;
        }
        let m = match read_dump(&g) {
            Ok(m) => m,
            Err(e) => {
                r.errors.push(format!("{name}: {e}"));
                continue;
            }
        };
        if m.key() != key {
            r.warnings.push(format!(
                "{name}: its contents hash to {}, not its name",
                key_name(m.key())
            ));
        }
        let t = m.triangle_count();
        if t < f.min_tris || (f.max_tris > 0 && t > f.max_tris) {
            r.skipped += 1;
            continue;
        }
        meshes.push((key, m, g.extras));
    }
    Ok(meshes)
}

/// One run's shard: `.glb`s back to back, and their `index.txt` lines.
struct ShardOut {
    path: PathBuf,
    shard: u32,
    bytes: Vec<u8>,
    index: String,
}

impl ShardOut {
    fn push(&mut self, kind: char, key: u64, glb: &[u8]) {
        use std::fmt::Write as _;
        let _ = writeln!(
            self.index,
            "{kind} {} {} {} {}",
            key_name(key),
            self.shard,
            self.bytes.len(),
            glb.len()
        );
        self.bytes.extend_from_slice(glb);
    }

    /// Writes the shard, then its lines (so `index.txt` never names bytes not yet there).
    fn finish(self, dst: &Path) -> Result<(), String> {
        if self.bytes.is_empty() {
            return Ok(());
        }
        std::fs::write(&self.path, &self.bytes)
            .map_err(|e| format!("{}: {e}", self.path.display()))?;
        // The whole index rewritten and renamed into place: a failure or a kill leaves the
        // old one, never a torn line, and the unlisted shard is removed.
        let (idx, tmp) = (dst.join("index.txt"), dst.join("index.txt.tmp"));
        let mut text = std::fs::read_to_string(&idx).unwrap_or_default();
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str(&self.index);
        let r = std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, &idx));
        if let Err(e) = r {
            let _ = std::fs::remove_file(&tmp);
            let _ = std::fs::remove_file(&self.path);
            return Err(format!("index.txt: {e}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `scatter.txt` and `wind.txt` by surface, in a pack that holds no mesh: the scattered
    /// surface is replaced by its own mesh, every layout is looked at, bad lines are skipped.
    #[test]
    fn foliage_lists_reach_surfaces_the_pack_does_not_hold() {
        let dir =
            std::env::temp_dir().join(format!("perihelion-mesh-lists-{}", std::process::id()));
        init(&dir).unwrap();
        let m = std::fs::read_to_string(dir.join("pack.txt")).unwrap();
        std::fs::write(dir.join("pack.txt"), m + "layouts 0,2\n").unwrap();
        let cube = glb::cube();
        let sf = subdiv::surface_key(&cube);
        std::fs::write(
            dir.join("scatter.txt"),
            format!(
                "# plants\n{} 5 2.5\n00000000000000aa\n00000000000000bb 99 -1 # clamped\nnot-a-key 3\n",
                key_name(sf)
            ),
        )
        .unwrap();
        std::fs::write(
            dir.join("wind.txt"),
            "00000000000000cc  # fern\n\n00000000000000dd hang\n",
        )
        .unwrap();
        let p = Pack::open(&dir).unwrap();
        // No models, but lists: the hook still uses it.
        assert!(p.is_empty() && p.replaces_any() && p.in_use());
        assert_eq!((p.scatter_len(), p.wind_len()), (3, 2));
        assert!(
            p.accepts(0b1_0000_0101),
            "any layout once something scatters"
        );
        let s = p.scatter_of(sf).unwrap();
        assert_eq!((s.copies, s.spread), (5, 2.5));
        let d = crate::scatter::Scatter::default();
        assert_eq!(p.scatter_of(0xaa), Some(d));
        let s = p.scatter_of(0xbb).unwrap();
        assert_eq!((s.copies, s.spread), (16, d.spread));
        assert!(p.wants(sf) && !p.has_surface(sf) && !p.wants(0xcc));
        assert_eq!(p.unheld(&cube).unwrap(), cube);
        let mut other = cube;
        other.verts[0][0] += 9.0;
        assert!(p.unheld(&other).is_err());
        assert!(p.has_wind());
        assert_eq!(
            (p.sways(0xcc), p.sways(0xdd), p.sways(sf)),
            (Some(false), Some(true), None)
        );
        // An excluded surface draws as the game's: no copies.
        std::fs::write(dir.join("exclude.txt"), "00000000000000aa\n").unwrap();
        let p = Pack::open(&dir).unwrap();
        assert!(p.scatter_of(0xaa).is_none() && p.scatter_of(0xbb).is_some());
        std::fs::remove_file(dir.join("exclude.txt")).unwrap();
        // Without the lists: neither, and the layouts line holds again.
        std::fs::remove_file(dir.join("scatter.txt")).unwrap();
        std::fs::remove_file(dir.join("wind.txt")).unwrap();
        let p = Pack::open(&dir).unwrap();
        assert!(!p.replaces_any() && !p.has_wind() && !p.wants(sf) && !p.in_use());
        assert!(!p.accepts(0b1_0000_0101) && p.accepts(0b101));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A version of a surface the dump never saw (another instance's texture coordinates)
    /// gets exactly the pack's points for that surface, with its own values.
    /// A corrupt index line is an error, not an abort; a misnamed `.glb` is reported.
    #[test]
    fn bad_index_lines_and_names_are_errors() {
        let dir = std::env::temp_dir().join(format!("perihelion-mesh-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        init(&dir).unwrap();
        std::fs::write(shard_path(&dir, 0), [0u8; 16]).unwrap();
        std::fs::write(
            dir.join("index.txt"),
            "m 0000000000000001 0 8 99999999999999\n",
        )
        .unwrap();
        std::fs::write(dir.join("not-a-key.glb"), b"x").unwrap();
        let pack = Pack::open(&dir).unwrap();
        assert!(pack.load(1).unwrap_err().contains("run past"));
        let r = check(&dir).unwrap();
        assert!(r.errors.iter().any(|e| e.contains("not-a-key.glb")));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_version_outside_the_pack_smooths_to_the_same_points() {
        let base =
            std::env::temp_dir().join(format!("perihelion-mesh-derive-{}", std::process::id()));
        let (src, dst) = (base.join("dump"), base.join("pack"));
        std::fs::create_dir_all(&src).unwrap();
        let cube = glb::cube();
        let key = cube.key();
        std::fs::write(
            src.join(format!("{}.glb", key_name(key))),
            glb::write(
                &cube,
                &cube.semantics(),
                "c",
                dump_extras(&cube, key, "rigid", 0, None),
            ),
        )
        .unwrap();
        let o = Options::default();
        let r = smooth_dump(&src, &dst, &o, &Filter::default()).unwrap();
        assert_eq!(r.meshes, 1, "{r:?}");
        let pack = Pack::open(&dst).unwrap();
        assert_eq!(pack.surface_of(key), Some(subdiv::surface_key(&cube)));
        let mut moved = cube.clone();
        for v in moved.verts.chunks_mut(cube.attrs.len()) {
            v[2][0] += 0.5;
        }
        assert!(!pack.contains(moved.key()));
        let d = pack.derive(&moved).unwrap();
        let smoothed =
            mesh_of_dump(&pack.load(key).unwrap()).unwrap_or_else(|| subdiv::smooth(&cube, &o));
        let points = |m: &Mesh| -> Vec<[u32; 3]> {
            let s = m.semantics().position;
            (0..m.vertex_count())
                .map(|v| {
                    let p = m.get(v, s);
                    [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]
                })
                .collect()
        };
        assert_eq!(points(&d), points(&smoothed));
        assert_eq!(d.indices, smoothed.indices);
        // Its own texture coordinates, moved like its corners.
        assert!((0..d.vertex_count()).all(|v| d.get(v, 2)[0] >= 0.5 - 1e-6));
        // smooth.txt smooths the surface otherwise (a merged pack's hero levels).
        let two = Options { levels: 2, ..o };
        std::fs::write(
            dst.join("smooth.txt"),
            format!(
                "{} {}",
                key_name(subdiv::surface_key(&cube)),
                smooth_line(&two).trim_start_matches("smooth ")
            ),
        )
        .unwrap();
        let d2 = Pack::open(&dst).unwrap().derive(&moved).unwrap();
        assert_eq!(d2.triangle_count(), 4 * d.triangle_count());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn keys_round_trip() {
        assert_eq!(
            parse_key(&key_name(0x0123_4567_89ab_cdef)),
            Some(0x0123_4567_89ab_cdef)
        );
        assert_eq!(parse_key("0123456789ABCDEF"), Some(0x0123_4567_89ab_cdef));
        assert_eq!(parse_key("0123"), None);
        assert_eq!(parse_key("0123456789abcdeg"), None);
    }

    #[test]
    fn a_dump_smooths_into_a_pack_that_loads() {
        let base =
            std::env::temp_dir().join(format!("perihelion-mesh-test-{}", std::process::id()));
        let (src, dst) = (base.join("dump"), base.join("pack"));
        std::fs::create_dir_all(&src).unwrap();
        let m = glb::cube();
        let key = m.key();
        let bytes = glb::write(
            &m,
            &m.semantics(),
            "c",
            dump_extras(&m, key, "rigid", 1, None),
        );
        std::fs::write(src.join(format!("{}.glb", key_name(key))), bytes).unwrap();
        let mut skinned = m.clone();
        skinned.verts[0][0] = 5.0;
        let k2 = skinned.key();
        let b2 = glb::write(
            &skinned,
            &skinned.semantics(),
            "s",
            dump_extras(&skinned, k2, "skinned", 2, Some(7)),
        );
        std::fs::write(src.join(format!("{}.glb", key_name(k2))), b2).unwrap();
        let r = smooth_dump(&src, &dst, &Options::default(), &Filter::default()).unwrap();
        assert_eq!((r.meshes, r.skipped), (1, 1), "{r:?}");
        let pack = Pack::open(&dst).unwrap();
        assert!(pack.contains(key) && !pack.contains(k2));
        // Its layouts line lists the cube's registers (0, 2 and 8) and nothing else.
        assert!(pack.accepts(1 | 4 | 256) && !pack.accepts(1));
        let g = pack.load(key).unwrap();
        let e = crate::encode::encode(&g, &m).unwrap();
        assert_eq!(e.triangle_count(), 48);
        let c = check(&dst).unwrap();
        assert_eq!((c.meshes, c.errors.len()), (1, 0));
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// A skinned strip across a joint: the survey finds its weight register, and adaptive
    /// smoothing of a flat strip adds nothing.
    #[test]
    fn a_survey_finds_a_skins_weights() {
        let base =
            std::env::temp_dir().join(format!("perihelion-mesh-survey-{}", std::process::id()));
        let src = base.join("dump");
        std::fs::create_dir_all(&src).unwrap();
        let mut verts = Vec::new();
        for y in 0..2u8 {
            for x in 0..3u8 {
                let (i, w) = match x {
                    0 => ([0.0; 4], [1.0, 0.0, 0.0, 0.0]),
                    1 => ([0.0, 3.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]),
                    _ => ([3.0; 4], [1.0, 0.0, 0.0, 0.0]),
                };
                verts.extend([
                    [f32::from(x), f32::from(y), 0.0, 1.0],
                    [0.0, 0.0, 1.0, 0.0],
                    w,
                    i,
                ]);
            }
        }
        let m = Mesh {
            attrs: vec![0, 2, 1, 7],
            verts,
            indices: vec![0, 1, 3, 1, 4, 3, 1, 2, 4, 2, 5, 4],
        };
        let k = m.key();
        std::fs::write(
            src.join(format!("{}.glb", key_name(k))),
            glb::write(
                &m,
                &m.semantics(),
                "s",
                dump_extras(&m, k, "skinned", 2, Some(7)),
            ),
        )
        .unwrap();
        let f = Filter {
            skinned: true,
            ..Filter::default()
        };
        let out = survey(&src, &Options::default(), 0.9, &f).unwrap();
        assert!(
            out.contains("skinned tris 4 full 16 adaptive 4 blend 1"),
            "{out}"
        );
        assert!(out.ends_with("blend 1 skipped 0 errors 0\n"), "{out}");
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// Two runs (two levels' dumps) make one pack of two shards, and a surface's version
    /// from the second run gets exactly the points the first run gave it.
    #[test]
    fn runs_add_shards_and_keep_a_surface_alike() {
        let base =
            std::env::temp_dir().join(format!("perihelion-mesh-runs-{}", std::process::id()));
        let (a, b, dst) = (base.join("a"), base.join("b"), base.join("pack"));
        let cube = glb::cube();
        let mut moved = cube.clone();
        for v in moved.verts.chunks_mut(cube.attrs.len()) {
            v[2][0] += 0.5;
        }
        for (dir, m) in [(&a, &cube), (&b, &moved)] {
            std::fs::create_dir_all(dir).unwrap();
            let k = m.key();
            std::fs::write(
                dir.join(format!("{}.glb", key_name(k))),
                glb::write(m, &m.semantics(), "c", dump_extras(m, k, "rigid", 1, None)),
            )
            .unwrap();
        }
        let o = Options::default();
        assert_eq!(
            smooth_dump(&a, &dst, &o, &Filter::default())
                .unwrap()
                .meshes,
            1
        );
        // Again: the key is already there.
        assert_eq!(
            smooth_dump(&a, &dst, &o, &Filter::default())
                .unwrap()
                .meshes,
            0
        );
        assert_eq!(
            smooth_dump(&b, &dst, &o, &Filter::default())
                .unwrap()
                .meshes,
            1
        );
        assert!(shard_path(&dst, 0).exists() && shard_path(&dst, 1).exists());
        assert!(!shard_path(&dst, 2).exists());
        assert!(glbs(&dst).unwrap().is_empty(), "no loose files");
        let pack = Pack::open(&dst).unwrap();
        let mesh = |k: u64| mesh_of_dump(&pack.load(k).unwrap()).unwrap();
        let points = |m: &Mesh| -> Vec<[u32; 3]> {
            (0..m.vertex_count())
                .map(|v| {
                    let p = m.get(v, 0);
                    [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]
                })
                .collect()
        };
        assert_eq!(points(&mesh(cube.key())), points(&mesh(moved.key())));
        assert_eq!(check(&dst).unwrap().meshes, 2);
        // Left out by exclude.txt: every mesh of the surface, and no runtime smoothing of it.
        let surface = pack.surface_of(cube.key()).unwrap();
        std::fs::write(
            dst.join("exclude.txt"),
            format!("# a sign\n{}  # off-model\n", key_name(surface)),
        )
        .unwrap();
        let out = Pack::open(&dst).unwrap();
        assert!(out.is_empty() && !out.has_surface(surface));
        assert!(out.derive(&cube).is_err());
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// A dump virtualizes into a pack whose meshes load back as hierarchies over the same
    /// vertices, rebuilt where asked.
    #[cfg(feature = "build")]
    #[test]
    fn a_dump_virtualizes_into_a_pack_that_loads() {
        let base =
            std::env::temp_dir().join(format!("perihelion-mesh-virtual-{}", std::process::id()));
        let (src, dst) = (base.join("dump"), base.join("pack"));
        std::fs::create_dir_all(&src).unwrap();
        let cube = glb::cube();
        let key = cube.key();
        std::fs::write(
            src.join(format!("{}.glb", key_name(key))),
            glb::write(
                &cube,
                &cube.semantics(),
                "c",
                dump_extras(&cube, key, "rigid", 0, None),
            ),
        )
        .unwrap();
        let mut rebuild = HashMap::new();
        rebuild.insert(
            subdiv::surface_key(&cube),
            RebuildSurface {
                ground: false,
                height: None,
            },
        );
        let o = crate::dense::Rebuild {
            max_levels: 2,
            ..crate::dense::Rebuild::default()
        };
        let r = virtual_dump(&src, &dst, &rebuild, &o, &Filter::default()).unwrap();
        assert_eq!(r.meshes, 1, "{r:?}");
        let pack = Pack::open(&dst).unwrap();
        assert!(pack.has_virtual(key));
        assert_eq!(pack.virtual_keys(), vec![key]);
        let c = pack.load_virtual(key).unwrap();
        assert_eq!(c.mesh.attrs, cube.attrs);
        assert!(c.mesh.triangle_count() > cube.triangle_count());
        assert!(c.clusters.len() > 1);
        assert!(c.triangles(&c.proxy) <= cube.triangle_count().max(c.triangles(&c.proxy)));
        // A second run skips what's there.
        let again = virtual_dump(&src, &dst, &rebuild, &o, &Filter::default()).unwrap();
        assert_eq!(again.meshes, 0);
        assert!(
            std::fs::read_to_string(dst.join("pack.txt"))
                .unwrap()
                .contains("virtual 1")
        );
        std::fs::remove_dir_all(&base).unwrap();
    }

    fn dumped(m: &Mesh, bone: Option<u8>) -> Glb {
        let e = dump_extras(m, m.key(), "rigid", 1, bone);
        glb::read(&glb::write(m, &m.semantics(), "m", e)).unwrap()
    }

    /// The Blender check (crates/mesh/README.md): `MESH_DUMP_OUT=cube.glb cargo test -p
    /// perihelion-mesh blender_cube -- --ignored` writes the dump; after the script,
    /// `MESH_EDITED=out.glb MESH_EDIT_TEST=1 cargo test ... blender_cube -- --ignored` checks it.
    #[test]
    #[ignore = "needs Blender; run by hand"]
    fn blender_cube() {
        let cube = glb::cube();
        if let Ok(p) = std::env::var("MESH_DUMP_OUT") {
            let e = dump_extras(&cube, cube.key(), "rigid", 1, None);
            std::fs::write(p, glb::write(&cube, &cube.semantics(), "cube", e)).unwrap();
        }
        if let Ok(p) = std::env::var("MESH_EDITED") {
            let g = glb::read(&std::fs::read(p).unwrap()).unwrap();
            let m = read_dump(&g).unwrap();
            assert_eq!(m.triangle_count(), 12);
            if std::env::var("MESH_EDIT_TEST").is_ok() {
                // Blender re-derives the tilted face's normals and may split its vertices, so
                // check the positions: the moved one is there, the rest are the cube's.
                let p = |m: &Mesh, v: usize| m.get(v, 0).map(f32::to_bits);
                let mut ok: Vec<[u32; 4]> = (0..24).map(|v| p(&cube, v)).collect();
                let mut moved = cube.get(0, 0);
                moved[0] += 0.25;
                ok.push(moved.map(f32::to_bits));
                let got: Vec<_> = (0..m.vertex_count()).map(|v| p(&m, v)).collect();
                assert!(got.contains(&moved.map(f32::to_bits)));
                assert!(got.iter().all(|x| ok.contains(x)));
                return;
            }
            let moved = false;
            // Blender may reorder vertices; compare as sets of vertex records.
            let mut got: Vec<Vec<u32>> = (0..m.vertex_count())
                .map(|v| (0..3).flat_map(|s| m.get(v, s)).map(f32::to_bits).collect())
                .collect();
            let mut want: Vec<Vec<u32>> = (0..24)
                .map(|v| {
                    (0..3)
                        .flat_map(|s| {
                            let mut x = cube.get(v, s);
                            if moved && v == 0 && s == 0 {
                                x[0] += 0.25;
                            }
                            x
                        })
                        .map(f32::to_bits)
                        .collect()
                })
                .collect();
            got.sort();
            want.sort();
            assert_eq!(got, want);
            assert_eq!(m.triangle_count(), 12);
        }
    }

    #[test]
    fn an_unedited_dump_reads_back_identical() {
        let cube = glb::cube();
        assert_eq!(read_dump(&dumped(&cube, None)).unwrap(), cube);
    }

    #[test]
    fn a_new_vertex_without_its_raw_normal_takes_the_rebuilt_one() {
        let cube = glb::cube();
        let mut g = dumped(&cube, None);
        // The vertex count changed and the raw normal column was dropped.
        let reg = cube.attrs[1];
        assert!(g.custom.remove(&reg).is_some());
        let m = read_dump(&g).unwrap();
        let normals = g.normals.as_ref().unwrap();
        for v in 0..m.vertex_count() {
            let n = m.get(v, 1);
            assert_eq!(&n[..3], &normals[v][..], "vertex {v}");
        }
    }

    #[test]
    fn a_moved_vertex_lands_in_its_register_in_its_format() {
        let cube = glb::cube();
        let mut g = dumped(&cube, None);
        // What Blender writes back: POSITION moved, the raw _ATTR0 copy untouched.
        g.positions[5][0] += 0.25;
        g.uvs.as_mut().unwrap()[3] = [0.5, 0.75];
        let m = read_dump(&g).unwrap();
        let (p, o) = (m.get(5, 0), cube.get(5, 0));
        assert_eq!(p, [o[0] + 0.25, o[1], o[2], o[3]]);
        // The UV register keeps its own z and w.
        let (t, u) = (m.get(3, 2), cube.get(3, 2));
        assert_eq!(t, [0.5, 0.75, u[2], u[3]]);
        // Nothing else moved.
        for v in (0..24).filter(|&v| v != 5 && v != 3) {
            for s in 0..3 {
                assert_eq!(m.get(v, s), cube.get(v, s));
            }
        }
        assert_eq!(m.indices, cube.indices);
    }

    #[test]
    fn a_new_vertex_count_without_the_bone_register_is_an_error() {
        let mut cube = glb::cube();
        // A bone index register (7) beside position, normal and UV.
        cube.attrs = vec![0, 2, 7, 8];
        cube.verts = cube
            .verts
            .chunks(3)
            .flat_map(|c| [c[0], c[1], [1.0, 2.0, 0.0, 0.0], c[2]])
            .collect();
        let mut g = dumped(&cube, Some(7));
        // Blender dropped four vertices and, with them, every raw column.
        let n = 20;
        g.positions.truncate(n);
        g.normals.as_mut().unwrap().truncate(n);
        g.uvs.as_mut().unwrap().truncate(n);
        g.custom.clear();
        g.indices.retain(|&i| (i as usize) < n);
        g.indices.truncate(g.indices.len() / 3 * 3);
        let err = read_dump(&g).unwrap_err();
        assert!(err.contains("_ATTR7"), "{err}");
    }
}
