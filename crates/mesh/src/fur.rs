//! Shell fur: a furry mesh drawn with offset copies of itself (shells), each pushed out along
//! the normals a little further and cut into round strands that taper to their tips.
//!
//! The shells are baked into the replacement mesh ([`shells`]), in the draw's own vertex
//! layout, so the draw, its passes and the ray-tracing capture see ordinary triangles, and a
//! skinned mesh's shells keep their vertices' bones and follow the skeleton. Each shell's
//! height rides in its texture coordinate as a step of [`STEPS`] (`u + SHELL_U * e`, `e` the
//! shell's height in steps), which the patched vertex program ([`patch_vs`]) takes off again and
//! hands to the pixel program in the fog interpolant's w (`fog.x + FOG_STEP * e`; the game's
//! programs read fog from x), with the texture coordinate in its y and z. The patched pixel
//! program ([`patch_ps`]) restores the fog, runs the program's own body, then drops the pixels
//! of shell `e` outside a strand: one per noise cell of that coordinate, at a jittered spot, with its own length and a radius that
//! narrows to the tip. Lower shells are shaded a little darker, the light the coat keeps from
//! its roots. Shell 0 is the mesh itself and draws exactly as before, so the patched programs
//! draw meshes without shells unchanged.
//!
//! A texture's coordinates stretch over a mesh unevenly (the tail's strip of the atlas covers
//! more of the body per unit than the face's), so strands cut by the coordinate alone would
//! come out coarse in one place and fine in another. Each shell vertex also carries a strand
//! scale in its v (`v + SHELL_V * j`, `j` in quarter octaves about [`SCALE_MID`]): the
//! coordinate's stretch around it against a strand cell [`CELL_PER_LENGTH`] of the fur's
//! length, so every surface's strands come out the same size on the model. The vertex program
//! takes it off too and scales the strand coordinate it passes on; the texture is read with
//! the coordinate as it was.
//!
//! Encoding the height rather than the shell number keeps the pixel program independent of
//! how many shells a surface has (`fur.txt` may give each its own). The texture coordinate
//! register must reach the vertex program as a float (a packed 16-bit coordinate can't hold
//! the offsets); [`shells`] refuses a mesh whose coordinates lie outside `±SHELL_U / 2`.

use std::fmt::Write as _;

use crate::{Mesh, Semantics};

/// Added to a shell's u per step of height.
pub const SHELL_U: f32 = 16.0;
/// Added to a shell's v per step of strand scale.
pub const SHELL_V: f32 = 16.0;
/// The strand scale step of scale 1; steps run from 0 to twice this.
pub const SCALE_MID: u32 = 8;
/// Strand scale steps per octave.
pub const SCALE_STEPS: f32 = 4.0;
/// A strand cell's width on the model, as a share of the fur's length.
pub const CELL_PER_LENGTH: f32 = 0.25;
/// Steps of height from the mesh (0) to the outermost shell; also the most shells a surface has.
pub const STEPS: u32 = 32;
/// Added to the fog interpolant's w per step of height.
pub const FOG_STEP: f32 = 1024.0;
/// The fur length when a surface gives none: this share of its bounding box's diagonal.
pub const AUTO_LENGTH: f32 = 0.008;

/// How a surface grows fur.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fur {
    /// Offset copies over the base mesh (1 to [`STEPS`]; 8 to 16 look right).
    pub shells: u8,
    /// The outermost shell's distance along the normal, in the mesh's own position units
    /// (before the program's position scale). 0: [`AUTO_LENGTH`] of the surface's size.
    pub length: f32,
    /// Strands per texture unit along u and v in the pixel program ([`patch_ps`], so per
    /// program, not per surface: `fur.txt`'s value is ignored). The shells take it as given to
    /// size their strand scale ([`CELL_PER_LENGTH`]).
    pub density: f32,
}

impl Default for Fur {
    fn default() -> Self {
        Self {
            shells: 12,
            length: 0.0,
            density: 384.0,
        }
    }
}

/// One creature's coat, from a recipe file ([`parse_recipes`]): the surfaces that grow it, how
/// (shells and length, per surface), the strands its pixel programs cut ([`Strands`], per
/// program), and where on each texture fur grows.
#[derive(Clone, Debug, PartialEq)]
pub struct Recipe {
    pub name: String,
    pub surfaces: Vec<u64>,
    pub fur: Fur,
    pub strands: Strands,
    /// `(surface key, file)`: where fur grows on that surface, an image in its texture's
    /// coordinates, red 0 for fur (other values are skin, eyes, cloth and the like:
    /// [`Coverage`]).
    pub masks: Vec<(u64, String)>,
}

/// Recipes from text: a `[name]` line starts one, then a setting a line, `#` starting a comment:
///
/// ```text
/// [name]
/// surfaces HEX...       surface keys (repeatable)
/// shells N              offset copies, 1 to STEPS
/// length F              the outermost shell's distance in mesh units (0: AUTO_LENGTH)
/// density F             strands per texture unit
/// radius F              a strand's root radius, a share of its cell
/// min_length F          the shortest strand, a share of the length
/// root_shade F          the colour scale at the roots
/// clump F               how far strands lean together, 0 to 1
/// tone F                strand-to-strand colour variation
/// lod_px F, lod_min F   distance thinning
/// mask HEX FILE         where fur grows on surface HEX: an image in its texture's
///                       coordinates, red 0 for fur (repeatable)
/// ```
///
/// Unset values are the defaults ([`Fur::default`], [`Strands::default`]).
///
/// # Errors
/// A setting outside a recipe, an unknown setting, a bad number or key, a repeated name, or a
/// recipe without surfaces, with the line number.
pub fn parse_recipes(text: &str) -> Result<Vec<Recipe>, String> {
    let mut out: Vec<Recipe> = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let n = i + 1;
        let l = raw.split('#').next().unwrap_or("").trim();
        if l.is_empty() {
            continue;
        }
        if let Some(name) = l.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
            let name = name.trim();
            if name.is_empty() || out.iter().any(|r| r.name == name) {
                return Err(format!("line {n}: empty or repeated recipe name `{name}`"));
            }
            out.push(Recipe {
                name: name.to_owned(),
                surfaces: Vec::new(),
                fur: Fur::default(),
                strands: Strands::default(),
                masks: Vec::new(),
            });
            continue;
        }
        let r = out
            .last_mut()
            .ok_or_else(|| format!("line {n}: a setting before any [recipe]"))?;
        let (key, rest) = l.split_once(char::is_whitespace).unwrap_or((l, ""));
        let rest = rest.trim();
        let hex = |w: &str| {
            u64::from_str_radix(w.trim_start_matches("0x"), 16)
                .map_err(|_| format!("line {n}: `{w}` is no key"))
        };
        let num = || {
            rest.parse::<f32>()
                .ok()
                .filter(|x| x.is_finite() && *x >= 0.0)
                .ok_or_else(|| format!("line {n}: `{key}` needs a number, not `{rest}`"))
        };
        match key {
            "surfaces" => {
                for w in rest.split_whitespace() {
                    r.surfaces.push(hex(w)?);
                }
            }
            "shells" => {
                let s: u8 = rest
                    .parse()
                    .ok()
                    .filter(|&s| (1..=STEPS).contains(&u32::from(s)))
                    .ok_or_else(|| format!("line {n}: shells 1 to {STEPS}"))?;
                r.fur.shells = s;
            }
            "length" => r.fur.length = num()?,
            "density" => {
                r.strands.density = num()?;
                r.fur.density = r.strands.density;
            }
            "radius" => r.strands.radius = num()?.min(0.5),
            "min_length" => r.strands.min_length = num()?.min(1.0),
            "root_shade" => r.strands.root_shade = num()?,
            "clump" => r.strands.clump = num()?.min(1.0),
            "tone" => r.strands.tone = num()?,
            "lod_px" => r.strands.lod_px = num()?,
            "lod_min" => r.strands.lod_min = num()?.min(1.0),
            "mask" => {
                let (k, file) = rest
                    .split_once(char::is_whitespace)
                    .ok_or_else(|| format!("line {n}: mask SURFACE FILE"))?;
                r.masks.push((hex(k)?, file.trim().to_owned()));
            }
            _ => return Err(format!("line {n}: unknown setting `{key}`")),
        }
    }
    if let Some(r) = out.iter().find(|r| r.surfaces.is_empty()) {
        return Err(format!("recipe `{}` names no surfaces", r.name));
    }
    Ok(out)
}

/// Where fur grows on a surface: per texel of its texture, fur or not. From a part mask (the
/// materials tool's: red 0 for fur, other values skin, eyes, cloth and the like), read
/// nearest-texel at the texture coordinate the shells carry, repeating past 0..1, row 0 at
/// v = 0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Coverage {
    width: usize,
    height: usize,
    fur: Vec<bool>,
}

impl Coverage {
    /// From each texel's red value, row by row; `None` when the sizes don't match.
    #[must_use]
    pub fn from_red(width: usize, height: usize, red: &[u8]) -> Option<Self> {
        (width > 0 && height > 0 && red.len() == width * height).then(|| Self {
            width,
            height,
            fur: red.iter().map(|&r| r == 0).collect(),
        })
    }

    /// Whether fur grows at texture coordinate `(u, v)`.
    #[must_use]
    pub fn at(&self, u: f32, v: f32) -> bool {
        let texel = |c: f32, n: usize| {
            let f = c - c.floor();
            ((f * n as f32) as usize).min(n - 1)
        };
        self.fur[texel(v, self.height) * self.width + texel(u, self.width)]
    }

    /// [`shells`]'s mask for `m`: 1 at each vertex whose texel grows fur, else 0, so shells stop
    /// at a face or a sleeve, tapering over the triangles across the edge.
    #[must_use]
    pub fn vertex_mask(&self, m: &Mesh, sem: &Semantics) -> Vec<f32> {
        let n = m.vertex_count();
        sem.texcoord.map_or_else(
            || vec![1.0; n],
            |ts| {
                (0..n)
                    .map(|v| {
                        let t = m.get(v, ts);
                        if self.at(t[0], t[1]) { 1.0 } else { 0.0 }
                    })
                    .collect()
            },
        )
    }
}

/// `f`'s length for `m`: its own, or [`AUTO_LENGTH`] of `m`'s bounding box diagonal.
#[must_use]
pub fn length_for(m: &Mesh, sem: &Semantics, f: Fur) -> f32 {
    if f.length > 0.0 {
        return f.length;
    }
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for v in 0..m.vertex_count() {
        let p = m.get(v, sem.position);
        for c in 0..3 {
            lo[c] = lo[c].min(p[c]);
            hi[c] = hi[c].max(p[c]);
        }
    }
    let d: f32 = (0..3).map(|c| (hi[c] - lo[c]).max(0.0).powi(2)).sum();
    d.sqrt() * AUTO_LENGTH
}

/// Height step `e`'s place (0 to [`STEPS`] - 1) in the order shells drop with distance: its
/// step's bits reversed, so any number of the lowest-ranked steps spread evenly over the height.
/// The pixel program ranks steps the same way ([`patch_ps`]).
#[must_use]
pub const fn rank(e: u32) -> u32 {
    const { assert!(STEPS == 32) };
    (e.wrapping_sub(1) & (STEPS - 1)).reverse_bits() >> 27
}

/// How many of `shells` shells ([`step_of`]) the pixel program keeps any of when it keeps
/// `share` of the steps ([`Strands::lod_px`]): those ranked below it, which [`shells`] lays out
/// first, so a draw of that many leaves out only shells the pixel program would cut.
#[must_use]
pub fn kept(shells: u8, share: f32) -> u32 {
    let n = u32::from(shells.clamp(1, STEPS as u8));
    (1..=n)
        .filter(|&k| (rank(step_of(k, shells)) as f32) < share * STEPS as f32)
        .count() as u32
}

/// Fewer shells drawn far away ([`crate::hook::set_fur_lod`]): a furry draw takes only the
/// shells the pixel program could keep any of ([`kept`]) at its distance and on-screen size,
/// so a far-off character's coat costs few vertices as well as few pixels. Off unless set.
///
/// The pixel program keeps [`Strands::lod_px`] over the strand cells a pixel spans; the draw
/// works the same share out once, from its root bone (as [`crate::skin_lod`] does): the
/// strand cell ([`CELL_PER_LENGTH`] of the fur length) through the program's position scale
/// and offset, the root bone's scale and the view-projection, at the largest viewport the game draws, so
/// a draw never leaves out a shell the pixel program would show some of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FurLod {
    /// The game's view-projection: its first vertex-constant register (four rows).
    pub view_projection: u32,
    /// The draw's model matrix: its first register (three rows), when bones aren't in world
    /// space.
    pub model: Option<u32>,
    /// The register whose w scales the mesh's positions before the bones (1 when unset, zero
    /// or not finite) and whose xyz the program adds after them (the skinned programs' `c18`).
    pub position: Option<u32>,
    /// Half the longer side of the largest viewport the game draws at, in pixels.
    pub half_extent: f32,
}

/// The share of steps a furry draw keeps ([`kept`]): the pixel program's share for a strand
/// cell `cell` (mesh units) on the draw's root bone at `base` in constants `c`. `None` when
/// the view has no depth in w (orthographic), the root is behind the eye, or a register is
/// missing: every shell is drawn.
#[must_use]
pub fn draw_share(c: &[[f32; 4]], base: u32, cell: f32, st: &Strands, cfg: &FurLod) -> Option<f32> {
    let mut p = crate::skin_lod::root(c, base)?;
    let pos = cfg.position.and_then(|r| c.get(r as usize)).copied();
    if let Some(o) = pos.filter(|o| o[..3].iter().all(|x| x.is_finite())) {
        for i in 0..3 {
            p[i] += o[i];
        }
    }
    let m = crate::virt::object_to_clip(c, cfg.view_projection, cfg.model)?;
    let w = m[3];
    if w[0].abs() + w[1].abs() + w[2].abs() < 1e-6 {
        return None;
    }
    let depth = w[0].mul_add(p[0], w[1].mul_add(p[1], w[2].mul_add(p[2], w[3])));
    if !depth.is_finite() || depth <= 0.0 {
        return None;
    }
    let len = |r: [f32; 4]| r[0].mul_add(r[0], r[1].mul_add(r[1], r[2] * r[2])).sqrt();
    // The bone's largest axis and the program's own scale: mesh units to world.
    let rows = [
        c.get(base as usize)?,
        c.get(base as usize + 1)?,
        c.get(base as usize + 2)?,
    ];
    let bone = (0..3)
        .map(|i| (rows[0][i].powi(2) + rows[1][i].powi(2) + rows[2][i].powi(2)).sqrt())
        .fold(0.0f32, f32::max);
    let own = pos
        .map(|r| r[3].abs())
        .filter(|x| x.is_finite() && *x > 0.0)
        .unwrap_or(1.0);
    // Pixels a strand cell spans at most, in either screen direction.
    let world = cell * bone * own;
    let px = world * len(m[0]).max(len(m[1])) * cfg.half_extent / depth;
    let share = st.lod_px * px;
    share.is_finite().then(|| share.clamp(st.lod_min, 1.0))
}

/// Shell `k` of `shells`'s height in steps (1 to [`STEPS`]).
#[must_use]
pub fn step_of(k: u32, shells: u8) -> u32 {
    let n = u32::from(shells.clamp(1, STEPS as u8));
    ((k * STEPS + n / 2) / n).clamp(1, STEPS)
}

/// `m` with `f.shells` shells over it. `mask` gives each vertex's fur length (0 to 1); a
/// triangle with no fur on any corner gets no shells. `None` when the mesh has no normal or
/// texture coordinate, a coordinate is too far out to carry the height, or no vertex has fur.
#[must_use]
pub fn shells(m: &Mesh, sem: &Semantics, f: Fur, mask: &[f32]) -> Option<Mesh> {
    let (ns, ts) = (sem.normal?, sem.texcoord?);
    let n = m.vertex_count();
    let count = u32::from(f.shells).min(STEPS);
    if mask.len() != n || count == 0 || !mask.iter().any(|&x| x > 0.0) {
        return None;
    }
    if (0..n).any(|v| {
        let t = m.get(v, ts);
        t[0].abs() >= SHELL_U / 2.0 || t[1].abs() >= SHELL_V / 2.0
    }) {
        return None;
    }
    let length = length_for(m, sem, f);
    if length.is_nan() || length <= 0.0 {
        return None;
    }
    let slots = m.attrs.len();
    let furry: Vec<[u32; 3]> = m
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .copied()
        .filter(|t| t.iter().any(|&i| mask[i as usize] > 0.0))
        .collect();
    // The vertices the furry triangles use, renumbered per shell.
    let mut used: Vec<u32> = furry.iter().flatten().copied().collect();
    used.sort_unstable();
    used.dedup();
    let mut at = vec![u32::MAX; n];
    for (j, &v) in used.iter().enumerate() {
        at[v as usize] = j as u32;
    }
    let scale = strand_scales(m, sem, ts, &furry, f.density * CELL_PER_LENGTH * length);
    let mut verts = m.verts.clone();
    let mut indices = m.indices.clone();
    // In rank order ([`rank`]): the first `n` shells spread over the whole height, so a draw
    // that takes fewer ([`kept`]) thins the coat rather than shortening it.
    let mut order: Vec<u32> = (1..=count).collect();
    order.sort_by_key(|&k| rank(step_of(k, f.shells)));
    for k in order {
        let base = (verts.len() / slots) as u32;
        let e = step_of(k, f.shells);
        let h = length * k as f32 / count as f32;
        for &v in &used {
            let v = v as usize;
            let nrm = m.get(v, ns);
            let l = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt();
            let d = if l > 0.0 { h * mask[v] / l } else { 0.0 };
            for s in 0..slots {
                let mut val = m.get(v, s);
                if s == sem.position {
                    for c in 0..3 {
                        val[c] += nrm[c] * d;
                    }
                } else if s == ts {
                    val[0] += SHELL_U * e as f32;
                    val[1] += SHELL_V * scale[v] as f32;
                }
                verts.push(val);
            }
        }
        for t in &furry {
            indices.extend(t.map(|i| base + at[i as usize]));
        }
    }
    Some(Mesh {
        attrs: m.attrs.clone(),
        verts,
        indices,
    })
}

/// Each vertex's strand scale step: how far the texture coordinate stretches around it (the
/// furry triangles it is a corner of, by area: model units per coordinate unit) over `cell`
/// (model units per coordinate unit at which a strand cell is [`CELL_PER_LENGTH`] of the fur's
/// length), in quarter octaves about [`SCALE_MID`], clamped to a quarter to four times. Scale 1
/// where the coordinate doesn't stretch (no area).
fn strand_scales(m: &Mesh, sem: &Semantics, ts: usize, furry: &[[u32; 3]], cell: f32) -> Vec<u32> {
    let mut area = vec![(0.0f64, 0.0f64); m.vertex_count()];
    for t in furry {
        let [a, b, c] = t.map(|i| m.get(i as usize, sem.position));
        let (e1, e2) = (
            [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
            [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
        );
        let x = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let world = f64::from(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
        let [a, b, c] = t.map(|i| m.get(i as usize, ts));
        let tex = f64::from((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs();
        for &i in t {
            let s = &mut area[i as usize];
            s.0 += world;
            s.1 += tex;
        }
    }
    let top = 2 * SCALE_MID;
    area.iter()
        .map(|&(world, tex)| {
            if tex <= 0.0 || world <= 0.0 || cell <= 0.0 {
                return SCALE_MID;
            }
            let s = (world / tex).sqrt() / f64::from(cell);
            let j = (s.log2() * f64::from(SCALE_STEPS)).round() + f64::from(SCALE_MID);
            j.clamp(0.0, f64::from(top)) as u32
        })
        .collect()
}

const MAIN: &str = "VSOutput main(VSInput input) {\n";
const BODY: &str = "float4 r[32];";
const FOG: &str = "Out.fog = o[5].xxxx;";

/// `vs` taking the shell height off texture coordinate register `reg` (`v[reg].x`) and passing
/// it on in `fog.w`, and the strand scale off `v[reg].y`, with the coordinate itself, scaled, in
/// `fog.yz` for the strand pattern (a pixel
/// program may sample it through any interpolant, scaled by any constant, so the cut doesn't
/// guess which; `fog` is `o[5].xxxx` in every translated program, so `y` and `z` are spare). The height is the local `float ph_fur_k = `: the ray-tracing capture patch
/// finds shells by that name (it runs on this text later, in the backend), so keep it. `None`
/// when it is not a translated program that reads that register, or is patched already.
#[must_use]
pub fn patch_vs(vs: &str, reg: u8) -> Option<String> {
    let read = format!("v[{reg}]=input.a{reg};");
    if !vs.contains(&read) || vs.contains("ph_fur_k") || !vs.contains(FOG) {
        return None;
    }
    let main = vs.find(MAIN)?;
    let body = vs[main..].find(BODY).map(|i| main + i)?;
    let body = vs[..body].rfind('\n').map_or(body, |i| i + 1);
    if body < main {
        return None;
    }
    let mut out = String::with_capacity(vs.len() + 256);
    out.push_str(&vs[..body]);
    let _ = write!(
        out,
        "    float ph_fur_k = floor((v[{reg}].x + {h:.1}) / {u:.1});\n    v[{reg}].x -= ph_fur_k * {u:.1};\n    float ph_fur_j = floor((v[{reg}].y + {hv:.1}) / {sv:.1});\n    v[{reg}].y -= ph_fur_j * {sv:.1};\n    float2 ph_fur_uv = v[{reg}].xy * exp2((ph_fur_j - {mid:.1}) / {steps:.1});\n",
        h = SHELL_U / 2.0,
        u = SHELL_U,
        hv = SHELL_V / 2.0,
        sv = SHELL_V,
        mid = SCALE_MID as f32,
        steps = SCALE_STEPS
    );
    out.push_str(&vs[body..]);
    Some(out.replacen(
        FOG,
        &format!("Out.fog = float4(o[5].x, ph_fur_uv, o[5].x + ph_fur_k * {FOG_STEP:.1});"),
        1,
    ))
}

/// How the strands look, per pixel program.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strands {
    /// Strands per texture unit along u and v, at strand scale 1 (the shells scale the
    /// coordinate so a strand cell is [`CELL_PER_LENGTH`] of the fur length on the model).
    pub density: f32,
    /// A strand's radius at its root, as a share of its noise cell (at most 0.5).
    pub radius: f32,
    /// The shortest strand, as a share of the full length (the longest is 1).
    pub min_length: f32,
    /// The colour scale at the roots (1 at the tips); the coat's own shade.
    pub root_shade: f32,
    /// Shell level of detail: every shell is drawn while a strand cell is at least
    /// `1 / lod_px` pixels wide; past that the share kept is `lod_px` over the cells a pixel
    /// spans (further away, fewer shells), never below [`Strands::lod_min`]. The shells kept
    /// are spread over the height (bit-reversed order of their step).
    pub lod_px: f32,
    /// The least share of shells kept, however far away.
    pub lod_min: f32,
    /// How far strands lean together in clumps of four (0 apart, 1 meeting at their clump's
    /// middle): a wet or coarse coat.
    pub clump: f32,
    /// How much one strand's colour differs from the next (a share of the coat's, either way).
    pub tone: f32,
}

impl Default for Strands {
    fn default() -> Self {
        Self {
            density: Fur::default().density,
            radius: 0.42,
            min_length: 0.6,
            root_shade: 0.72,
            lod_px: 0.5,
            lod_min: 0.25,
            clump: 0.0,
            tone: 0.1,
        }
    }
}

const ENTRY: &str = "main(PSInput input)";
const BODY_FN: &str = "ph_fur_body(PSInput input)";

/// `ps` cutting shells into strands ([`Strands`]) and giving the program its fog back. The
/// program's own `main` becomes `ph_fur_body`, called from a new `main`.
///
/// The new `main` decides first, from the strand noise alone (a few instructions, no
/// texture), whether the pixel is cut: outside its strand, past its strand's length, or on a
/// shell the distance drops ([`Strands::lod_px`]). When all four pixels of its 2x2 quad are
/// cut it discards before the body runs, so cut pixels cost no texture or lighting work; the
/// quad test keeps every pixel whose body runs beside neighbours that run too, so its texture
/// reads keep their slopes. A pixel cut in a quad that isn't all cut runs the body and is
/// dropped after it. A backend without quad operations in pixel programs defines
/// `PH_FUR_NO_QUAD`, which leaves only the after-body cut. Shell 0 runs the body unchanged.
/// `None` when it is not a translated pixel program or is patched already.
#[must_use]
pub fn patch_ps(ps: &str, s: Strands) -> Option<String> {
    patch_ps_lit(ps, s, None)
}

/// [`patch_ps`] with the coat lit as fur ([`Sheen`]) when `sheen` is given and the program
/// can take it: it declares the view direction's texture coordinate ([`VIEW_TC`]) without
/// reading it, declares the normal's and tangent's, and its `fp_constants` hold the lights'
/// registers. Otherwise as [`patch_ps`]. Only for a program paired with a vertex program
/// [`add_view`] wrote the view direction into.
#[must_use]
pub fn patch_ps_lit(ps: &str, s: Strands, sheen: Option<&Sheen>) -> Option<String> {
    if ps.contains("ph_fur") {
        return None;
    }
    // Every definition of `main` (a patched program may keep one per preprocessor branch),
    // each with the same return type and semantic.
    let defs: Vec<usize> = ps
        .match_indices(ENTRY)
        .map(|(i, _)| i)
        .filter(|&i| ps[..i].ends_with(' ') && !ps[i + ENTRY.len()..].starts_with(';'))
        .collect();
    let shape = |at: usize| {
        let line = ps[..at].rfind('\n').map_or(0, |i| i + 1);
        let after = &ps[at + ENTRY.len()..];
        let sem = [" : SV_TARGET {", " : SV_Target {", " {"]
            .into_iter()
            .find(|x| after.starts_with(x))?;
        Some((ps[line..at].trim(), sem))
    };
    let (ret, sem) = shape(*defs.first()?)?;
    if defs.iter().any(|&at| shape(at) != Some((ret, sem))) {
        return None;
    }
    let target = match ret {
        "float4" => "",
        "PSOutput" => ".t0",
        _ => return None,
    };
    let mut out = String::with_capacity(ps.len() + 1024);
    let mut from = 0;
    for at in defs {
        out.push_str(&ps[from..at]);
        out.push_str(BODY_FN);
        out.push_str(" {");
        from = at + ENTRY.len() + sem.len();
    }
    out.push_str(&ps[from..]);
    if !out.ends_with('\n') {
        out.push('\n');
    }
    let sem = &sem[..sem.len() - 2];
    let lit = sheen.filter(|sh| sheen_fits(ps, sh));
    let _ = write!(
        out,
        "{ret} main(PSInput input){sem} {{\n\
         \x20   float ph_fur = round((input.fog.w - input.fog.x) / {step:.1});\n\
         \x20   float2 g = input.fog.yz * {d:.1};\n\
         \x20   input.fog = input.fog.xxxx;\n\
         \x20   float ph_fur_shade = 1.0;\n\
         \x20   bool ph_fur_cut = false;\n\
         \x20   float2 ph_fur_px = fwidth(g);\n\
         \x20   if (ph_fur > 0.5) {{\n\
         \x20       float t = ph_fur / {steps:.1};\n\
         \x20       float ph_fur_keep = clamp({lp:.3} / max(max(ph_fur_px.x, ph_fur_px.y), 1e-6), {lm:.3}, 1.0);\n\
         \x20       float ph_fur_rank = float(reversebits(uint(ph_fur) - 1u) >> 27) / {steps:.1};\n\
         \x20       float2 c = floor(g);\n\
         \x20       float2 h = frac(sin(float2(dot(c, float2(12.9898, 78.233)), dot(c, float2(39.3468, 11.1351)))) * 43758.5453);\n\
         \x20       float len = {ml:.3} + {mr:.3} * h.y;\n\
         \x20       float2 ph_fur_at = 0.5 + ({jr:.3}) * (h - 0.5);\n\
         {clump}\
         \x20       float2 q = frac(g) - ph_fur_at;\n\
         \x20       float rad = {r:.3} * saturate(1.0 - t / len);\n\
         \x20       float ph_fur_fade = saturate((ph_fur_keep - ph_fur_rank) * {steps:.1});\n\
         \x20       ph_fur_cut = h.x >= ph_fur_fade || t > len || dot(q, q) > rad * rad;\n\
         \x20       ph_fur_shade = lerp({rs:.3}, 1.0, t) * (1.0 + {tone:.3} * (h.x - 0.5));\n\
         \x20   }}\n\
         #ifndef PH_FUR_NO_QUAD\n\
         \x20   uint ph_fur_q = ph_fur_cut ? 1u : 0u;\n\
         \x20   if ((ph_fur_q & QuadReadAcrossX(ph_fur_q) & QuadReadAcrossY(ph_fur_q) & QuadReadAcrossDiagonal(ph_fur_q)) != 0u) discard;\n\
         #endif\n\
         \x20   {ret} ph_fur_o = ph_fur_body(input);\n\
         \x20   if (ph_fur_cut) discard;\n\
         {lit}\
         \x20   ph_fur_o{target}.rgb *= ph_fur_shade;\n\
         \x20   return ph_fur_o;\n\
         }}\n",
        step = FOG_STEP,
        steps = STEPS as f32,
        d = s.density,
        ml = s.min_length,
        mr = 1.0 - s.min_length,
        // The strand's spot moves at most as far as its root radius leaves room for.
        jr = (1.0 - 2.0 * s.radius.min(0.5)).max(0.0),
        r = s.radius.min(0.5),
        rs = s.root_shade,
        lp = s.lod_px,
        lm = s.lod_min,
        lit = lit.map_or_else(String::new, |sh| sheen_code(sh, s, target)),
        tone = s.tone,
        // Each strand's spot leans towards the corner its clump of four cells shares.
        clump = if s.clump > 0.0 {
            format!(
                "        ph_fur_at = lerp(ph_fur_at, 1.0 - (c - 2.0 * floor(c * 0.5)), {:.3});\n",
                s.clump.min(1.0)
            )
        } else {
            String::new()
        },
    );
    Some(out)
}

/// The vertex program output [`add_view`] writes the view direction to (`o[14]`, `TEXCOORD7`).
pub const VIEW_OUT: u8 = 14;
/// The pixel program input the view direction arrives in ([`VIEW_OUT`]).
pub const VIEW_TC: &str = "tc7";

/// `vs` (patched by [`patch_vs`]) also passing the world direction towards the eye in
/// [`VIEW_OUT`], for [`Sheen`]: the eye ray through the vertex's clip position (`o[0]`, before
/// the backend's scale), from the view-projection's rows at `vp`..`vp + 3` (x, y, z, w): the
/// cross of the x and y planes through it, turned to face the eye. `None` when the program
/// writes that output itself, or isn't a [`patch_vs`] program.
#[must_use]
pub fn add_view(vs: &str, vp: u32) -> Option<String> {
    let o = format!("o[{VIEW_OUT}]");
    if !vs.contains("ph_fur_k")
        || vs.contains("ph_fur_view")
        || vs.contains(&format!("{o}."))
        || vs.contains(&format!("{o} ="))
        || vs.contains(&format!("{o}="))
    {
        return None;
    }
    let at = vs.find("    VSOutput Out;")?;
    let (x, y, w) = (vp, vp + 1, vp + 3);
    let code = format!(
        "    {{ float3 ph_fur_view = float3(0.0, 0.0, 0.0);\n      \
         if (abs(o[0].w) > 1e-6) {{\n        \
         float2 ph_fur_s = o[0].xy / o[0].w;\n        \
         float3 ph_fur_a = vp_c[{x}].xyz - ph_fur_s.x * vp_c[{w}].xyz;\n        \
         float3 ph_fur_b = vp_c[{y}].xyz - ph_fur_s.y * vp_c[{w}].xyz;\n        \
         ph_fur_view = cross(ph_fur_a, ph_fur_b);\n        \
         if (dot(ph_fur_view, vp_c[{w}].xyz) > 0.0) ph_fur_view = -ph_fur_view;\n      }}\n      \
         {o} = float4(ph_fur_view, 0.0); }}\n"
    );
    let mut out = String::with_capacity(vs.len() + code.len());
    out.push_str(&vs[..at]);
    out.push_str(&code);
    out.push_str(&vs[at..]);
    Some(out)
}

/// How a coat is lit as fur, per pixel program, over what the game's own program draws (its
/// lights, shadows and any screen-space light already in the coat's colour):
///
/// - Two highlights along the strands (Kajiya-Kay: the strand direction against the half
///   vector of each of the program's two lights), one sharp and light-coloured, one broad and
///   tinted by the coat's own colour, their strands tilted apart along the surface tangent. A
///   light the surface faces away from gives none, and both scale with the light reaching the
///   coat there ([`coat_light`]), so the game's shadows and any ambient occlusion take them
///   too, and a dark coat in full light shines as much as a pale one.
/// - Self-shadowing: deeper shells darker, less so where the light meets the surface head on
///   (in place of [`Strands::root_shade`]'s flat darkening, around the same level).
/// - A soft rim at silhouettes, the light the strands' tips catch, in the coat's hue, as bright
///   as the light reaching it.
///
/// All of it grows with the shell's height, so the base mesh (shell 0) draws as before.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sheen {
    /// The pixel program input holding the world normal (`tcN`).
    pub normal: u8,
    /// The pixel program input holding the world tangent.
    pub tangent: u8,
    /// The program's two lights: the `fp_constants` registers of the direction towards each
    /// and of its colour.
    pub lights: [(u8, u8); 2],
    /// The sharp highlight's strength and gloss.
    pub primary: (f32, f32),
    /// The broad, coat-tinted highlight's strength and gloss.
    pub secondary: (f32, f32),
    /// How far each highlight's strands tilt along the tangent.
    pub shift: (f32, f32),
    /// How much the light meeting the surface lightens the deeper shells.
    pub self_shadow: f32,
    /// The rim's strength.
    pub rim: f32,
    /// Text the program must hold for these inputs and registers to mean what they say (its
    /// own lighting, say): none, any program that declares them.
    pub needs: &'static [&'static str],
    /// An expression (`float3` or `float4`) for the coat's unlit colour in the program: its albedo
    /// texture as the program samples it, times any tint. With it, the light reaching the coat
    /// is the drawn colour over this; without, the drawn colour's brightness stands in (and
    /// a dark coat shines less).
    pub albedo: Option<&'static str>,
    /// The light reaching the coat (as a share of full light) at or below which it counts as in
    /// shadow: no highlight or rim. The game's ambient light, about.
    pub shadow_floor: f32,
}

impl Sheen {
    /// Settings for a program with these inputs and lights: small enough that the coat's mean
    /// colour stays the game's (a few percent brighter where lit).
    #[must_use]
    pub const fn new(normal: u8, tangent: u8, lights: [(u8, u8); 2]) -> Self {
        Self {
            normal,
            tangent,
            lights,
            primary: (0.10, 80.0),
            secondary: (0.06, 16.0),
            shift: (-0.15, 0.20),
            self_shadow: 0.25,
            rim: 0.12,
            needs: &[],
            albedo: None,
            shadow_floor: 0.3,
        }
    }
}

/// Whether `ps` can take `sh`: the inputs declared (the view's unread) and the lights'
/// registers inside `fp_constants`.
fn sheen_fits(ps: &str, sh: &Sheen) -> bool {
    let declared =
        |tc: &str| ps.contains(&format!("float4 {tc}:")) || ps.contains(&format!("float4 {tc} :"));
    let size = ps
        .split("float4 fp_constants[")
        .nth(1)
        .and_then(|r| r.split(']').next())
        .and_then(|x| x.trim().parse::<u32>().ok());
    let regs = sh
        .lights
        .iter()
        .flat_map(|&l| <[u8; 2]>::from(l))
        .max()
        .map_or(0, u32::from);
    sh.needs.iter().all(|x| ps.contains(x))
        && declared(VIEW_TC)
        && !ps.contains(&format!("input.{VIEW_TC}"))
        && declared(&format!("tc{}", sh.normal))
        && declared(&format!("tc{}", sh.tangent))
        && size.is_some_and(|s| regs < s)
}

/// The lighting [`patch_ps_lit`] adds after the cut, on the body's output `ph_fur_o{target}`.
fn sheen_code(sh: &Sheen, s: Strands, target: &str) -> String {
    let mut c = String::new();
    let _ = write!(
        c,
        "    if (ph_fur > 0.5) {{\n\
         \x20       float t = ph_fur / {steps:.1};\n\
         \x20       float3 n = normalize(input.tc{n}.xyz + float3(0.0, 0.0, 1e-9));\n\
         \x20       float3 tg = input.tc{tg}.xyz - n * dot(input.tc{tg}.xyz, n);\n\
         \x20       tg = dot(tg, tg) > 1e-12 ? normalize(tg) : float3(0.0, 0.0, 0.0);\n\
         \x20       float3 v = normalize(input.{vt}.xyz + float3(0.0, 0.0, 1e-9));\n\
         \x20       float3 coat = ph_fur_o{target}.rgb;\n\
         \x20       float cl = max(dot(coat, float3(0.299, 0.587, 0.114)), 1e-4);\n\
         {light}\
         \x20       float3 t1 = normalize(n + {s1:.3} * tg);\n\
         \x20       float3 t2 = normalize(n + {s2:.3} * tg);\n\
         \x20       float3 sp = float3(0.0, 0.0, 0.0);\n",
        steps = STEPS as f32,
        n = sh.normal,
        tg = sh.tangent,
        vt = VIEW_TC,
        s1 = sh.shift.0,
        s2 = sh.shift.1,
        light = light_code(sh),
    );
    for &(d, col) in &sh.lights {
        let _ = write!(
            c,
            "        {{ float3 l = normalize(fp_constants[{d}].xyz + float3(0.0, 0.0, 1e-9));\n\
             \x20           float3 hv = normalize(l + v);\n\
             \x20           float a = dot(t1, hv);\n\
             \x20           float b = dot(t2, hv);\n\
             \x20           float k1 = pow(sqrt(saturate(1.0 - a * a)), {g1:.1});\n\
             \x20           float k2 = pow(sqrt(saturate(1.0 - b * b)), {g2:.1});\n\
             \x20           float vis = smoothstep(-0.1, 0.3, dot(n, l));\n\
             \x20           sp += fp_constants[{col}].rgb * vis * ({p:.3} * k1 + {q:.3} * k2 * tint); }}\n",
            g1 = sh.primary.1,
            g2 = sh.secondary.1,
            p = sh.primary.0,
            q = sh.secondary.0,
        );
    }
    let (d0, _) = sh.lights[0];
    let _ = write!(
        c,
        "        float nl = saturate(dot(n, normalize(fp_constants[{d0}].xyz + float3(0.0, 0.0, 1e-9))));\n\
         \x20       float ph_flat = lerp({rs:.3}, 1.0, t);\n\
         \x20       float deep = lerp(saturate({rs:.3} + {ss:.3} * (nl - 0.4)), 1.0, t);\n\
         \x20       float rim = pow(1.0 - saturate(dot(n, v)), 3.0) * {rim:.3};\n\
         \x20       ph_fur_shade *= deep / max(ph_flat, 1e-3);\n\
         \x20       ph_fur_o{target}.rgb += (sp * lit + rim * glow) * t / max(ph_fur_shade, 1e-3);\n\
         \x20   }}\n",
        rs = s.root_shade,
        ss = sh.self_shadow,
        rim = sh.rim,
    );
    c
}

/// Below this brightness an albedo's hue is noise: it counts as this dark.
const DARKEST_ALBEDO: f32 = 0.02;
/// [`coat_light`]'s stand-in without an albedo: the drawn brightness, times this.
const LIT_FROM_COLOUR: f32 = 3.0;

/// How lit a coat counts for its highlights and rim, 0 (in shadow) to 1 (in full light): the
/// light reaching it, the drawn colour's brightness over the albedo's, above
/// `shadow_floor`. Without an albedo, the drawn brightness times [`LIT_FROM_COLOUR`]. The
/// shader [`Sheen`] adds computes the same.
#[must_use]
pub fn coat_light(coat: [f32; 3], albedo: Option<[f32; 3]>, shadow_floor: f32) -> f32 {
    let lum = |c: [f32; 3]| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
    let cl = lum(coat).max(1e-4);
    albedo.map_or_else(
        || (cl * LIT_FROM_COLOUR).clamp(0.0, 1.0),
        |a| {
            let light = cl / lum(a).max(DARKEST_ALBEDO);
            ((light - shadow_floor) / (1.0 - shadow_floor).max(1e-3)).clamp(0.0, 1.0)
        },
    )
}

/// [`coat_light`] in the shader, with the coat's hue (`tint`, brightness 1) and the rim's
/// colour (`glow`): the hue at half brightness as lit as the coat.
fn light_code(sh: &Sheen) -> String {
    sh.albedo.map_or_else(
        || {
            format!(
                "        float3 tint = coat / cl;\n\
                 \x20       float lit = saturate(cl * {LIT_FROM_COLOUR:.1});\n\
                 \x20       float3 glow = coat;\n"
            )
        },
        |a| {
            format!(
                "        float3 alb = max((float3)({a}), float3(0.0, 0.0, 0.0));\n\
                 \x20       float al = max(dot(alb, float3(0.299, 0.587, 0.114)), {DARKEST_ALBEDO:.3});\n\
                 \x20       float3 tint = alb / al;\n\
                 \x20       float lit = saturate((cl / al - {f:.3}) / {r:.3});\n\
                 \x20       float3 glow = 0.5 * lit * tint;\n",
                f = sh.shadow_floor,
                r = (1.0 - sh.shadow_floor).max(1e-3),
            )
        },
    )
}

/// The dump's and the mesh hook's name for a vertex program: xxh3-64 of its text as the
/// backend receives it (`index.txt` and each `.glb`'s `vertex_program`).
#[must_use]
pub fn text_hash(vs: &str) -> u64 {
    xxhash_rust::xxh3::xxh3_64(vs.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit quad facing +z: position (r0), normal (r2), uv (r8).
    fn quad() -> Mesh {
        let mut verts = Vec::new();
        for (x, y) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            verts.extend([[x, y, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0], [x, y, 0.0, 0.0]]);
        }
        Mesh {
            attrs: vec![0, 2, 8],
            verts,
            indices: vec![0, 1, 2, 0, 2, 3],
        }
    }

    #[test]
    fn shells_rise_along_the_normal_and_carry_their_height() {
        let m = quad();
        let sem = m.semantics();
        let f = Fur {
            shells: 8,
            length: 0.08,
            density: 64.0,
        };
        let s = shells(&m, &sem, f, &[1.0; 4]).unwrap();
        assert_eq!(s.vertex_count(), 4 * 9);
        assert_eq!(s.triangle_count(), 2 * 9);
        // The base mesh is untouched.
        assert_eq!(&s.verts[..m.verts.len()], &m.verts[..]);
        // The outermost shell: 8 cm out, the full height in u.
        let last = 4 * 8;
        let p = s.get(last, sem.position);
        let t = s.get(last, sem.texcoord.unwrap());
        assert!((p[2] - 0.08).abs() < 1e-6, "{p:?}");
        assert!((t[0] - STEPS as f32 * SHELL_U).abs() < 1e-3, "{t:?}");
        // The first: an eighth of the way, 4 steps.
        let t = s.get(4, sem.texcoord.unwrap());
        assert!((t[0] - 4.0 * SHELL_U).abs() < 1e-3, "{t:?}");
        // Bones and every other attribute come along unchanged.
        assert_eq!(s.get(4, 1), m.get(0, 1));
    }

    /// The shells' heights (steps) in the order the mesh holds them.
    fn steps_in_order(s: &Mesh, base_verts: usize, per_shell: usize) -> Vec<u32> {
        let ts = s.semantics().texcoord.unwrap();
        (base_verts..s.vertex_count())
            .step_by(per_shell)
            .map(|v| ((s.get(v, ts)[0] + SHELL_U / 2.0) / SHELL_U).floor() as u32)
            .collect()
    }

    #[test]
    fn shells_lie_in_the_order_distance_drops_them() {
        let m = quad();
        let f = Fur {
            shells: 12,
            length: 0.1,
            density: 64.0,
        };
        let s = shells(&m, &m.semantics(), f, &[1.0; 4]).unwrap();
        let e = steps_in_order(&s, 4, 4);
        assert_eq!(e.len(), 12);
        assert!(e.windows(2).all(|w| rank(w[0]) < rank(w[1])), "{e:?}");
        // The first few reach across the coat, and each shell's height matches its step.
        let first: Vec<u32> = e[..super::kept(12, 0.25) as usize].to_vec();
        assert!(
            first.iter().any(|&x| x < STEPS / 3) && first.iter().any(|&x| x > 2 * STEPS / 3),
            "{first:?}"
        );
        for (i, &x) in e.iter().enumerate() {
            let z = s.get(4 + 4 * i, 0)[2];
            let k = (1..=12u32).find(|&k| step_of(k, 12) == x).unwrap();
            assert!((z - 0.1 * k as f32 / 12.0).abs() < 1e-6, "{i} {x} {z}");
        }
        // Rank is a permutation of the steps.
        let mut r: Vec<u32> = (1..=STEPS).map(rank).collect();
        r.sort_unstable();
        assert_eq!(r, (0..STEPS).collect::<Vec<_>>());
        assert_eq!(super::kept(12, 0.0), 0);
    }

    #[test]
    fn far_draws_take_fewer_shells_and_near_ones_all() {
        // View-projection in 0..4 with clip w = z; the root bone in 8..11 at (0, 0, z), scale
        // `b`; the position scale in 12.w.
        let consts = |z: f32, b: f32, own: f32| {
            let mut c = vec![[0.0f32; 4]; 13];
            c[0] = [1.0, 0.0, 0.0, 0.0];
            c[1] = [0.0, 1.0, 0.0, 0.0];
            c[2] = [0.0, 0.0, 1.0, 0.0];
            c[3] = [0.0, 0.0, 1.0, 0.0];
            c[8] = [b, 0.0, 0.0, 0.0];
            c[9] = [0.0, b, 0.0, 0.0];
            c[10] = [0.0, 0.0, b, z];
            c[12] = [0.0, 0.0, 0.0, own];
            c
        };
        let cfg = FurLod {
            view_projection: 0,
            model: None,
            position: Some(12),
            half_extent: 500.0,
        };
        let st = Strands::default();
        let share = |z, b, own| draw_share(&consts(z, b, own), 8, 1.0, &st, &cfg).unwrap();
        // A cell spans 500 / z pixels; the pixel program keeps lod_px of a cell's pixels.
        assert!((share(100.0, 1.0, 1.0) - 1.0).abs() < 1e-6);
        assert!((share(500.0, 1.0, 1.0) - st.lod_px).abs() < 1e-6);
        assert!((share(1e6, 1.0, 1.0) - st.lod_min).abs() < 1e-6);
        // The program's offset moves the root.
        let mut c = consts(1000.0, 1.0, 1.0);
        c[12] = [0.0, 0.0, -500.0, 1.0];
        assert!((draw_share(&c, 8, 1.0, &st, &cfg).unwrap() - share(500.0, 1.0, 1.0)).abs() < 1e-6);
        // The bone's and the program's scales count like distance does.
        assert!((share(1000.0, 2.0, 1.0) - share(500.0, 1.0, 1.0)).abs() < 1e-6);
        assert!((share(1000.0, 1.0, 2.0) - share(500.0, 1.0, 1.0)).abs() < 1e-6);
        let n: Vec<u32> = [100.0, 400.0, 700.0, 1e6]
            .map(|z| kept(12, share(z, 1.0, 1.0)))
            .to_vec();
        assert_eq!(n[0], 12);
        assert!(
            n.windows(2).all(|w| w[0] >= w[1]) && n[3] > 0 && n[3] < 12,
            "{n:?}"
        );
        // Behind the eye, or an orthographic view: every shell.
        assert!(draw_share(&consts(-5.0, 1.0, 1.0), 8, 1.0, &st, &cfg).is_none());
        let mut ortho = consts(100.0, 1.0, 1.0);
        ortho[3] = [0.0, 0.0, 0.0, 1.0];
        assert!(draw_share(&ortho, 8, 1.0, &st, &cfg).is_none());
    }

    #[test]
    fn heights_spread_over_the_steps_whatever_the_count() {
        for n in 1..=STEPS as u8 {
            let e: Vec<u32> = (1..=u32::from(n)).map(|k| step_of(k, n)).collect();
            assert_eq!(*e.last().unwrap(), STEPS, "{n}");
            assert!(e.windows(2).all(|w| w[0] < w[1]), "{n}: {e:?}");
            assert!(e[0] >= 1);
        }
    }

    #[test]
    fn no_length_takes_one_from_the_surface_size() {
        // Positions in a game's integer units: a 4000-unit quad gets fur ~45 units long.
        let mut m = quad();
        for v in 0..4 {
            for c in 0..2 {
                m.verts[v * 3][c] *= 4000.0;
            }
        }
        let sem = m.semantics();
        let l = length_for(&m, &sem, Fur::default());
        assert!((l - 4000.0 * 2f32.sqrt() * AUTO_LENGTH).abs() < 1e-2, "{l}");
        let s = shells(&m, &sem, Fur::default(), &[1.0; 4]).unwrap();
        let top = s.get(4 * usize::from(Fur::default().shells), sem.position);
        assert!((top[2] - l).abs() < 1e-3, "{top:?}");
    }

    #[test]
    fn no_fur_no_shells_and_far_coordinates_refused() {
        let m = quad();
        let sem = m.semantics();
        // Only vertex 1 furry: the first triangle gets shells, the second (0, 2, 3) none.
        let s = shells(&m, &sem, Fur::default(), &[0.0, 1.0, 0.0, 0.0]).unwrap();
        assert_eq!(s.triangle_count(), 2 + usize::from(Fur::default().shells));
        assert!(shells(&m, &sem, Fur::default(), &[0.0; 4]).is_none());
        let mut far = m.clone();
        far.verts[2][0] = SHELL_U;
        assert!(shells(&far, &far.semantics(), Fur::default(), &[1.0; 4]).is_none());
        let mut far = m;
        far.verts[2][1] = -SHELL_V;
        assert!(shells(&far, &far.semantics(), Fur::default(), &[1.0; 4]).is_none());
    }

    /// The strand scale step a shell vertex carries in v.
    fn scale_step(s: &Mesh, v: usize) -> u32 {
        let t = s.get(v, s.semantics().texcoord.unwrap());
        ((t[1] + SHELL_V / 2.0) / SHELL_V).floor() as u32
    }

    #[test]
    fn strands_come_out_the_same_size_however_the_coordinate_stretches() {
        // A 1x1 quad over the whole coordinate square, fur 1 long, 4 strands a unit: a cell is a
        // quarter of the length, as wanted, so scale 1.
        let f = Fur {
            shells: 4,
            length: 1.0,
            density: 1.0 / CELL_PER_LENGTH,
        };
        let m = quad();
        let s = shells(&m, &m.semantics(), f, &[1.0; 4]).unwrap();
        assert!((4..s.vertex_count()).all(|v| scale_step(&s, v) == SCALE_MID));
        // The base keeps its coordinate.
        assert!((0..4).all(|v| scale_step(&s, v) == 0));
        // Twice the size on the model for the same coordinates: an octave finer strands per
        // coordinate unit, so the cells stay the same size.
        let mut big = quad();
        for v in 0..4 {
            for c in 0..2 {
                big.verts[v * 3][c] *= 2.0;
            }
        }
        let s = shells(&big, &big.semantics(), f, &[1.0; 4]).unwrap();
        let up = SCALE_MID + SCALE_STEPS as u32;
        assert!((4..s.vertex_count()).all(|v| scale_step(&s, v) == up));
        // Far beyond the range: clamped.
        for v in 0..4 {
            for c in 0..2 {
                big.verts[v * 3][c] *= 1000.0;
            }
        }
        let s = shells(&big, &big.semantics(), f, &[1.0; 4]).unwrap();
        assert!((4..s.vertex_count()).all(|v| scale_step(&s, v) == 2 * SCALE_MID));
        // The coordinate the vertex program gets back is the original one.
        for v in 4..s.vertex_count() {
            let t = s.get(v, 2);
            let j = scale_step(&s, v) as f32;
            assert!((t[1] - j * SHELL_V - big.get(v % 4, 2)[1]).abs() < 1e-4);
        }
    }

    const VS: &str = "struct VSOutput { float4 pos:SV_Position; };\nVSOutput main(VSInput input) {\n    float4 v[16];\n    v[0]=input.a0;\n    v[8]=input.a8;\n    precise float4 r[32];\n    o[7] = v[8];\n    VSOutput Out;\n    Out.col0 = o[1]; Out.col1 = o[2]; Out.fog = o[5].xxxx;\n    return Out;\n}\n";

    #[test]
    fn the_vertex_program_takes_the_height_off_and_passes_it_on() {
        let p = patch_vs(VS, 8).unwrap();
        let k = p.find("ph_fur_k = floor((v[8].x + 8.0) / 16.0)").unwrap();
        assert!(k > p.find("v[8]=input.a8;").unwrap() && k < p.find("float4 r[32]").unwrap());
        assert!(p.contains("Out.fog = float4(o[5].x, ph_fur_uv, o[5].x + ph_fur_k * 1024.0);"));
        // The coordinate passed on is the one with the height taken off.
        let uv = p
            .find("float2 ph_fur_uv = v[8].xy * exp2((ph_fur_j - 8.0) / 4.0);")
            .unwrap();
        assert!(uv > p.find("v[8].x -= ph_fur_k * 16.0;").unwrap());
        assert!(uv > p.find("v[8].y -= ph_fur_j * 16.0;").unwrap());
        assert!(patch_vs(&p, 8).is_none(), "once");
        assert!(patch_vs(VS, 9).is_none(), "a register it doesn't read");
    }

    /// The decode the patched vertex program does, on every shell's coordinate.
    #[test]
    fn the_decode_gives_back_the_coordinate_and_the_height() {
        for u in [-7.9f32, -0.5, 0.0, 0.25, 1.0, 7.9] {
            for e in 0..=STEPS {
                let x = u + SHELL_U * e as f32;
                let k = ((x + SHELL_U / 2.0) / SHELL_U).floor();
                assert_eq!(k as u32, e, "{u} {e}");
                assert!((x - k * SHELL_U - u).abs() < 1e-4, "{u} {e}");
            }
        }
    }

    const PS: &str = "struct PSInput { float4 fog : FOG; float4 tc0:TEXCOORD0; };\nfloat4 main(PSInput input) : SV_TARGET {\n    float4 c = input.fog.wwww;\n    return c;\n}\n";

    #[test]
    fn the_pixel_program_runs_its_body_then_cuts_strands() {
        let p = patch_ps(PS, Strands::default()).unwrap();
        // The old entry is the body, with no semantic; the new one wraps it.
        assert!(p.contains("float4 ph_fur_body(PSInput input) {\n    float4 c"));
        let main = p.find("float4 main(PSInput input) : SV_TARGET {").unwrap();
        assert!(main > p.find("ph_fur_body(PSInput input) {").unwrap());
        let body = p[main..].find("ph_fur_o = ph_fur_body(input)").unwrap();
        let cut = p[main..].find("if (ph_fur_cut) discard;").unwrap();
        assert!(
            body < cut,
            "the body's texture reads run before any discard"
        );
        // The strand pattern reads the coordinate the vertex patch passed, then the fog is the
        // game's again (o[5].xxxx) before the body runs.
        let g = p.find("float2 g = input.fog.yz *").unwrap();
        let restore = p.find("input.fog = input.fog.xxxx;").unwrap();
        assert!(g < restore && restore < p.find("ph_fur_body(input)").unwrap());
        assert!(!p.contains("input.tc0"));
        assert!(p.contains("ph_fur_o.rgb *= ph_fur_shade;"));
        assert_eq!(p.matches("main(PSInput input)").count(), 1);
        assert!(patch_ps(&p, Strands::default()).is_none(), "once");
        assert!(patch_ps("float4 other() { return 0; }", Strands::default()).is_none());
    }

    #[test]
    fn cut_quads_leave_before_the_body_and_others_after() {
        let p = patch_ps(PS, Strands::default()).unwrap();
        let main = p.find("float4 main(PSInput input)").unwrap();
        let w = &p[main..];
        let slope = w.find("fwidth(g)").unwrap();
        let branch = w.find("if (ph_fur > 0.5)").unwrap();
        assert!(
            slope < branch,
            "slopes taken where every pixel of the quad runs"
        );
        let guard = w.find("#ifndef PH_FUR_NO_QUAD").unwrap();
        let early = w
            .find("QuadReadAcrossDiagonal(ph_fur_q)) != 0u) discard;")
            .unwrap();
        let body = w.find("ph_fur_body(input)").unwrap();
        let late = w.find("if (ph_fur_cut) discard;").unwrap();
        assert!(guard < early && early < w.find("#endif").unwrap());
        assert!(early < body && body < late);
        assert!(w.contains("h.x >= ph_fur_fade"));
    }

    /// The shells the distance keeps (the pixel program's bit-reversed rank of each step
    /// against the share kept): spread over the height, never only the inner or outer ones.
    #[test]
    fn far_shells_thin_out_evenly() {
        let kept = |n: u8, keep: f32| -> Vec<u32> {
            let mut e: Vec<u32> = (1..=u32::from(n))
                .map(|k| step_of(k, n))
                .filter(|&e| (rank(e) as f32) < keep * STEPS as f32)
                .collect();
            assert_eq!(e.len() as u32, super::kept(n, keep));
            e.sort_unstable();
            e
        };
        assert_eq!(kept(12, 1.0).len(), 12);
        let half = kept(12, 0.5);
        let quarter = kept(12, 0.25);
        assert!((5..=8).contains(&half.len()), "{half:?}");
        assert!((2..=4).contains(&quarter.len()), "{quarter:?}");
        // The kept ones reach from the lower third to the upper third of the coat.
        assert!(
            quarter[0] <= STEPS / 3 && *quarter.last().unwrap() >= 2 * STEPS / 3,
            "{quarter:?}"
        );
        assert!(
            quarter.iter().all(|e| half.contains(e)),
            "nested as the distance grows"
        );
    }

    #[test]
    fn a_program_with_two_targets_shades_the_first() {
        let ps = "struct PSOutput { float4 t0 : SV_TARGET0; float4 t1 : SV_TARGET1; };\nPSOutput main(PSInput input) {\n    PSOutput _out;\n    return _out;\n}\n";
        let p = patch_ps(ps, Strands::default()).unwrap();
        assert!(p.contains("PSOutput ph_fur_body(PSInput input) {"));
        assert!(p.contains("PSOutput main(PSInput input) {\n"));
        assert!(p.contains("ph_fur_o.t0.rgb *= ph_fur_shade;"));
    }

    #[test]
    fn the_view_direction_goes_out_in_a_free_output() {
        let p = patch_vs(VS, 8).unwrap();
        let v = add_view(&p, 8).unwrap();
        let at = v.find("o[14] = float4(ph_fur_view, 0.0);").unwrap();
        assert!(at < v.find("    VSOutput Out;").unwrap());
        assert!(v.contains("vp_c[8].xyz - ph_fur_s.x * vp_c[11].xyz"));
        assert!(v.contains("vp_c[9].xyz - ph_fur_s.y * vp_c[11].xyz"));
        assert!(add_view(&v, 8).is_none(), "once");
        assert!(add_view(VS, 8).is_none(), "only after patch_vs");
        let busy = p.replacen(
            "    o[7] = v[8];",
            "    o[7] = v[8];\n    o[14].x = 1.0;",
            1,
        );
        assert!(add_view(&busy, 8).is_none(), "the program's own output");
    }

    /// The eye ray the vertex patch works out, on a view-projection with the eye at the origin
    /// looking down +z: towards the eye from any point.
    #[test]
    fn the_view_direction_faces_the_eye() {
        let rows = [
            [1.0f32, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -1.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let cross = |a: [f32; 3], b: [f32; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        for p in [[3.0f32, -2.0, 10.0], [0.0, 0.0, 5.0], [-7.0, 4.0, 2.0]] {
            let clip: Vec<f32> = rows
                .iter()
                .map(|r| dot([r[0], r[1], r[2]], p) + r[3])
                .collect();
            let (sx, sy) = (clip[0] / clip[3], clip[1] / clip[3]);
            let x3 = |r: [f32; 4]| [r[0], r[1], r[2]];
            let w = x3(rows[3]);
            let a = [
                rows[0][0] - sx * w[0],
                rows[0][1] - sx * w[1],
                rows[0][2] - sx * w[2],
            ];
            let b = [
                rows[1][0] - sy * w[0],
                rows[1][1] - sy * w[1],
                rows[1][2] - sy * w[2],
            ];
            let mut d = cross(a, b);
            if dot(d, w) > 0.0 {
                d = d.map(|x| -x);
            }
            let l = dot(d, d).sqrt();
            let to_eye = p.map(|x| -x);
            let le = dot(to_eye, to_eye).sqrt();
            assert!(
                (dot(d, to_eye) / (l * le) - 1.0).abs() < 1e-5,
                "{p:?} {d:?}"
            );
        }
    }

    const LIT_PS: &str = "struct PSInput {\n    float4 position : SV_POSITION;\n    float4 fog : FOG;\n    float4 tc0:TEXCOORD0; float4 tc1:TEXCOORD1; float4 tc2:TEXCOORD2; float4 tc3:TEXCOORD3;\n    float4 tc4:TEXCOORD4; float4 tc5:TEXCOORD5; float4 tc6:TEXCOORD6; float4 tc7:TEXCOORD7;\n};\ncbuffer C { float4 fp_constants[10]; };\nfloat4 main(PSInput input) : SV_TARGET {\n    return float4(normalize(input.tc3.xyz), 1.0);\n}\n";

    #[test]
    fn a_lit_coat_adds_its_highlights_rim_and_self_shadow_on_shells_only() {
        let sh = Sheen::new(3, 1, [(0, 3), (1, 2)]);
        let p = patch_ps_lit(LIT_PS, Strands::default(), Some(&sh)).unwrap();
        let w = &p[p.find("float4 main(PSInput input)").unwrap()..];
        let cut = w.find("if (ph_fur_cut) discard;").unwrap();
        let lit = w.find("float3 v = normalize(input.tc7.xyz").unwrap();
        assert!(cut < lit && lit < w.find("ph_fur_o.rgb *= ph_fur_shade;").unwrap());
        for x in [
            "fp_constants[0].xyz",
            "fp_constants[1].xyz",
            "fp_constants[3].rgb",
            "fp_constants[2].rgb",
            "input.tc1.xyz",
            "pow(1.0 - saturate(dot(n, v)), 3.0)",
        ] {
            assert!(w.contains(x), "{x}");
        }
        // Shell 0 is left alone: the lighting is inside the shells' branch.
        assert_eq!(w.matches("if (ph_fur > 0.5)").count(), 2);
        // Not lit: a program that reads the view's input, lacks the inputs or the registers.
        let unlit = |ps: &str| {
            !patch_ps_lit(ps, Strands::default(), Some(&sh))
                .unwrap()
                .contains("input.tc7")
        };
        assert!(unlit(PS));
        assert!(unlit(
            &LIT_PS.replace("fp_constants[10]", "fp_constants[3]")
        ));
        let reads = patch_ps_lit(
            &LIT_PS.replace("normalize(input.tc3.xyz)", "input.tc7.xyz"),
            Strands::default(),
            Some(&sh),
        )
        .unwrap();
        assert_eq!(reads.matches("input.tc7").count(), 1);
        let picky = Sheen {
            needs: &["normalize(input.tc3.xyz)", "something else"],
            ..sh
        };
        assert!(
            !patch_ps_lit(LIT_PS, Strands::default(), Some(&picky))
                .unwrap()
                .contains("input.tc7")
        );
        assert_eq!(
            patch_ps_lit(LIT_PS, Strands::default(), None),
            patch_ps(LIT_PS, Strands::default())
        );
    }

    #[test]
    fn dark_fur_in_full_light_shines_and_shadowed_fur_stays_dark() {
        let floor = Sheen::new(3, 1, [(0, 3), (1, 2)]).shadow_floor;
        let lit = |albedo: f32, light: f32| {
            let a = [albedo; 3];
            coat_light(a.map(|c| c * light), Some(a), floor)
        };
        for albedo in [0.05, 0.7] {
            // Full light: all the highlight, whatever the coat's own colour.
            assert!((lit(albedo, 1.0) - 1.0).abs() < 1e-4, "{albedo}");
            // In shadow (the ambient light alone): none.
            assert!(lit(albedo, 0.25) < 1e-4, "{albedo}");
            // Half way: the same share for a dark coat and a light one.
            assert!((lit(albedo, 0.65) - 0.5).abs() < 1e-3, "{albedo}");
        }
        // Without the albedo the drawn brightness stands in, and a dark coat in full light
        // took a quarter of its highlight or less: the limitation this fixes.
        assert!(coat_light([0.05; 3], None, floor) < 0.2);
        assert!((coat_light([0.7; 3], None, floor) - 1.0).abs() < 1e-4);
        // The shader computes it from the albedo the program samples, and tints by its hue.
        let sh = Sheen {
            albedo: Some("rsx_tex[0].Sample(rsx_samp[0], input.tc0.zw)"),
            ..Sheen::new(3, 1, [(0, 3), (1, 2)])
        };
        let p = patch_ps_lit(LIT_PS, Strands::default(), Some(&sh)).unwrap();
        for x in [
            "float3 alb = max((float3)(rsx_tex[0].Sample(rsx_samp[0], input.tc0.zw))",
            "float3 tint = alb / al;",
            "float lit = saturate((cl / al - 0.300) / 0.700);",
            "float3 glow = 0.5 * lit * tint;",
            "rim * glow",
        ] {
            assert!(p.contains(x), "{x}");
        }
        let plain = patch_ps_lit(
            LIT_PS,
            Strands::default(),
            Some(&Sheen::new(3, 1, [(0, 3), (1, 2)])),
        )
        .unwrap();
        assert!(plain.contains("float lit = saturate(cl * 3.0);") && !plain.contains("alb"));
    }

    #[test]
    fn recipes_parse_with_defaults_and_refuse_mistakes() {
        let r = parse_recipes(
            "# coats\n[lombax]\nsurfaces f3a6c59a6dbb55d4 b748e11edb43ed72\nshells 12\nlength 90\n\
             clump 0.3 # wet\ntone 0.15\nmask 00ab 0xab.png\n\n[critter]\nsurfaces 1\n",
        )
        .unwrap();
        assert_eq!(r.len(), 2);
        let l = &r[0];
        assert_eq!(l.name, "lombax");
        assert_eq!(l.surfaces, [0xf3a6_c59a_6dbb_55d4, 0xb748_e11e_db43_ed72]);
        assert_eq!((l.fur.shells, l.fur.length), (12, 90.0));
        assert_eq!((l.strands.clump, l.strands.tone), (0.3, 0.15));
        assert_eq!(l.strands.radius, Strands::default().radius);
        assert_eq!(l.masks, [(0xab, "0xab.png".to_owned())]);
        assert_eq!(r[1].fur, Fur::default());
        assert_eq!(r[1].strands, Strands::default());
        for bad in [
            "shells 4\n",
            "[a]\nsurfaces 1\nfluff 2\n",
            "[a]\nsurfaces 1\nshells 40\n",
            "[a]\nsurfaces zz\n",
            "[a]\nsurfaces 1\nlength -1\n",
            "[a]\nsurfaces 1\n[a]\nsurfaces 2\n",
            "[a]\n",
        ] {
            assert!(parse_recipes(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn coverage_keeps_shells_to_the_furry_texels() {
        // Left half of a 4x2 texture is fur (red 0), the right half skin (80).
        let c = Coverage::from_red(4, 2, &[0, 0, 80, 80, 0, 0, 80, 80]).unwrap();
        assert!(c.at(0.1, 0.2) && c.at(0.4, 0.9) && !c.at(0.6, 0.1) && !c.at(0.99, 0.99));
        // Coordinates repeat.
        assert!(c.at(1.1, -0.8) && !c.at(-0.3, 2.5));
        assert_eq!(Coverage::from_red(4, 2, &[0; 7]), None);
        // A strip across the texture, fur only in its first quarter: shells only over the
        // triangles touching it.
        let c = Coverage::from_red(4, 1, &[0, 80, 80, 80]).unwrap();
        let mut verts = Vec::new();
        for (u, v) in [
            (0.0, 0.0),
            (0.3, 0.0),
            (0.9, 0.0),
            (0.0, 0.9),
            (0.3, 0.9),
            (0.9, 0.9),
        ] {
            verts.extend([[u, v, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0], [u, v, 0.0, 0.0]]);
        }
        let m = Mesh {
            attrs: vec![0, 2, 8],
            verts,
            indices: vec![0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4],
        };
        let sem = m.semantics();
        let mask = c.vertex_mask(&m, &sem);
        assert_eq!(mask, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let furry = mask.iter().filter(|&&x| x > 0.0).count();
        assert!(furry > 0 && furry < mask.len(), "{mask:?}");
        let f = Fur {
            length: 0.1,
            ..Fur::default()
        };
        let all = shells(&m, &sem, f, &vec![1.0; m.vertex_count()]).unwrap();
        let some = shells(&m, &sem, f, &mask).unwrap();
        // Half the triangles take shells.
        let shell_tris = |x: &Mesh| x.indices.len() - m.indices.len();
        assert_eq!(2 * shell_tris(&some), shell_tris(&all));
        // No fur anywhere: no shells.
        let skin = Coverage::from_red(1, 1, &[80]).unwrap();
        assert_eq!(shells(&m, &sem, f, &skin.vertex_mask(&m, &sem)), None);
    }

    #[test]
    fn clumps_and_tone_reach_the_pixel_program() {
        let plain = patch_ps(PS, Strands::default()).unwrap();
        assert!(!plain.contains("floor(c * 0.5)"));
        assert!(plain.contains("(1.0 + 0.100 * (h.x - 0.5))"));
        let wet = patch_ps(
            PS,
            Strands {
                clump: 0.4,
                tone: 0.2,
                ..Strands::default()
            },
        )
        .unwrap();
        assert!(
            wet.contains("ph_fur_at = lerp(ph_fur_at, 1.0 - (c - 2.0 * floor(c * 0.5)), 0.400);")
        );
        assert!(wet.contains("(1.0 + 0.200 * (h.x - 0.5))"));
    }

    #[test]
    fn a_program_with_a_main_per_branch_wraps_them_all() {
        // As the water patch leaves a program: one `main` under `#if`, another under `#else`.
        let ps = "#if WATER\nfloat4 main(PSInput input) : SV_TARGET {\n    return 1;\n}\n#else\nfloat4 main(PSInput input) : SV_TARGET {\n    return 0;\n}\n#endif\n";
        let p = patch_ps(ps, Strands::default()).unwrap();
        assert_eq!(p.matches("float4 ph_fur_body(PSInput input) {").count(), 2);
        assert_eq!(p.matches("main(PSInput input)").count(), 1);
        assert!(
            p.find("float4 main(PSInput input) : SV_TARGET {").unwrap() > p.find("#endif").unwrap()
        );
        // Mains of different shapes can't share one wrapper.
        let odd = ps.replacen(
            "float4 main(PSInput input) : SV_TARGET",
            "float4 main(PSInput input)",
            1,
        );
        assert!(patch_ps(&odd, Strands::default()).is_none());
    }

    #[test]
    fn the_text_hash_is_xxh3_of_the_text() {
        assert_eq!(text_hash(""), xxhash_rust::xxh3::xxh3_64(b""));
        assert_ne!(text_hash(VS), text_hash(PS));
    }
}

/// Patches a folder of dumped programs for a shader compile check (`ps-check`, glslang):
/// `FUR_IN=DIR FUR_OUT=DIR cargo test -p perihelion-mesh -- --ignored fur_patch_dumped`
/// writes each `*.ps.hlsl` cut into strands and each `*.vs.hlsl` taking its height off
/// register `FUR_REG` (default 3).
#[cfg(test)]
mod dumped {
    #[test]
    #[ignore = "needs FUR_IN and FUR_OUT"]
    fn fur_patch_dumped() {
        let (Some(i), Some(o)) = (std::env::var_os("FUR_IN"), std::env::var_os("FUR_OUT")) else {
            return;
        };
        let reg: u8 = std::env::var("FUR_REG")
            .ok()
            .and_then(|r| r.parse().ok())
            .unwrap_or(3);
        std::fs::create_dir_all(&o).unwrap();
        // FUR_SHEEN: Ratchet's program family's lighting (normal tc3, tangent tc1, lights c0
        // and c1 with colours c3 and c2).
        // FUR_ALBEDO: the coat's unlit colour, an expression in the programs that hold
        // FUR_ALBEDO_NEEDS (the others are lit without it).
        let albedo = std::env::var("FUR_ALBEDO")
            .ok()
            .map(|a| &*Box::leak(a.into_boxed_str()));
        let sheen = std::env::var_os("FUR_SHEEN").map(|_| super::Sheen {
            albedo,
            ..super::Sheen::new(3, 1, [(0, 3), (1, 2)])
        });
        let (mut ps, mut vs) = (0, 0);
        for e in std::fs::read_dir(&i).unwrap().flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let Ok(text) = std::fs::read_to_string(e.path()) else {
                continue;
            };
            let out = if name.ends_with(".ps.hlsl") {
                let needs = std::env::var("FUR_ALBEDO_NEEDS").unwrap_or_default();
                let sheen = sheen.map(|sh| super::Sheen {
                    albedo: sh.albedo.filter(|_| text.contains(&needs)),
                    ..sh
                });
                // FUR_CLUMP: strands clumped this much (the clump code compiles too).
                let strands = super::Strands {
                    clump: std::env::var("FUR_CLUMP")
                        .ok()
                        .and_then(|c| c.parse().ok())
                        .unwrap_or(0.0),
                    ..super::Strands::default()
                };
                super::patch_ps_lit(&text, strands, sheen.as_ref()).inspect(|_| ps += 1)
            } else if name.ends_with(".vs.hlsl") {
                // With FUR_SHEEN, programs patched already (a dump from a fur run) take the
                // view too.
                let p = super::patch_vs(&text, reg).or_else(|| {
                    sheen.and_then(|_| text.contains("ph_fur_k").then(|| text.clone()))
                });
                p.map(|p| match sheen {
                    Some(_) => super::add_view(&p, 8).unwrap_or(p),
                    None => p,
                })
                .inspect(|_| vs += 1)
            } else {
                None
            };
            if let Some(t) = out {
                std::fs::write(std::path::Path::new(&o).join(&name), t).unwrap();
            }
        }
        eprintln!("fur: patched {ps} pixel and {vs} vertex programs");
    }
}
