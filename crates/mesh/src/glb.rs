//! glTF 2.0 binary (`.glb`) out and in.
//!
//! [`write`] puts a [`Mesh`] in one node with no transform, so Blender shows it in the
//! mesh's own space: POSITION, NORMAL (normalised), `TEXCOORD_0` and `COLOR_0` from
//! [`Mesh::semantics`], every attribute register as it was as `_ATTR<n>` (VEC4 float, so the
//! exact values and the w components survive), u32 indices, and `extras.perihelion_mesh` on
//! the mesh with the key, class and layout.
//!
//! [`read`] takes what Blender or any other exporter writes back: every triangle primitive of
//! every mesh node in the scene, merged, with the node transforms applied; any component type
//! (normalised integers included), interleaved or not. Buffers must be inside the file
//! (`.glb`), and sparse accessors aren't read.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::{Mesh, Semantics};

/// A mesh read back from a `.glb`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Glb {
    pub positions: Vec<[f32; 3]>,
    pub normals: Option<Vec<[f32; 3]>>,
    pub uvs: Option<Vec<[f32; 2]>>,
    pub colors: Option<Vec<[f32; 4]>>,
    /// `_ATTR<n>` by register.
    pub custom: BTreeMap<u8, Vec<[f32; 4]>>,
    /// A triangle list.
    pub indices: Vec<u32>,
    /// The first mesh's `extras`.
    pub extras: Option<Value>,
}

struct Out {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Out {
    fn push(
        &mut self,
        bytes: &[u8],
        count: usize,
        kind: &str,
        component: u32,
        target: u32,
        extra: Value,
    ) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let view = self.views.len();
        self.views.push(json!({
            "buffer": 0, "byteOffset": self.bin.len(), "byteLength": bytes.len(), "target": target
        }));
        self.bin.extend_from_slice(bytes);
        let mut a =
            json!({ "bufferView": view, "componentType": component, "count": count, "type": kind });
        if let (Value::Object(a), Value::Object(e)) = (&mut a, extra) {
            a.extend(e);
        }
        self.accessors.push(a);
        self.accessors.len() - 1
    }

    fn floats(&mut self, data: &[f32], width: usize, kind: &str, extra: Value) -> usize {
        self.push(
            bytemuck::cast_slice(data),
            data.len() / width,
            kind,
            5126,
            34962,
            extra,
        )
    }
}

#[allow(clippy::needless_pass_by_value)]
/// `mesh` as a `.glb`, with `extras` on the mesh (`{"perihelion_mesh": extras}`).
#[must_use]
pub fn write(mesh: &Mesh, sem: &Semantics, name: &str, extras: Value) -> Vec<u8> {
    let n = mesh.vertex_count();
    let mut o = Out {
        bin: Vec::new(),
        views: Vec::new(),
        accessors: Vec::new(),
    };
    let mut attributes = serde_json::Map::new();
    let pos: Vec<f32> = (0..n)
        .flat_map(|v| mesh.get(v, sem.position)[..3].to_vec())
        .collect();
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in pos.as_chunks::<3>().0 {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let a = o.floats(&pos, 3, "VEC3", json!({ "min": lo, "max": hi }));
    attributes.insert("POSITION".into(), a.into());
    if let Some(s) = sem.normal {
        let nrm: Vec<f32> = (0..n)
            .flat_map(|v| {
                let p = mesh.get(v, s);
                let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                if l > 0.0 {
                    [p[0] / l, p[1] / l, p[2] / l]
                } else {
                    [0.0, 0.0, 1.0]
                }
            })
            .collect();
        attributes.insert("NORMAL".into(), o.floats(&nrm, 3, "VEC3", json!({})).into());
    }
    if let Some(s) = sem.texcoord {
        let uv: Vec<f32> = (0..n).flat_map(|v| mesh.get(v, s)[..2].to_vec()).collect();
        attributes.insert(
            "TEXCOORD_0".into(),
            o.floats(&uv, 2, "VEC2", json!({})).into(),
        );
    }
    if let Some(s) = sem.color {
        let c: Vec<f32> = (0..n).flat_map(|v| mesh.get(v, s)).collect();
        attributes.insert("COLOR_0".into(), o.floats(&c, 4, "VEC4", json!({})).into());
    }
    for (s, &attr) in mesh.attrs.iter().enumerate() {
        let c: Vec<f32> = (0..n).flat_map(|v| mesh.get(v, s)).collect();
        attributes.insert(
            format!("_ATTR{attr}"),
            o.floats(&c, 4, "VEC4", json!({})).into(),
        );
    }
    let idx = o.push(
        bytemuck::cast_slice(&mesh.indices),
        mesh.indices.len(),
        "SCALAR",
        5125,
        34963,
        json!({}),
    );
    while !o.bin.len().is_multiple_of(4) {
        o.bin.push(0);
    }
    let doc = json!({
        "asset": { "version": "2.0", "generator": "perihelion-mesh" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0, "name": name }],
        "meshes": [{
            "name": name,
            "primitives": [{ "attributes": attributes, "indices": idx, "mode": 4 }],
            "extras": { "perihelion_mesh": extras }
        }],
        "buffers": [{ "byteLength": o.bin.len() }],
        "bufferViews": o.views,
        "accessors": o.accessors,
    });
    let mut js = serde_json::to_vec(&doc).unwrap_or_default();
    while !js.len().is_multiple_of(4) {
        js.push(b' ');
    }
    let total = 12 + 8 + js.len() + 8 + o.bin.len();
    let mut f = Vec::with_capacity(total);
    f.extend_from_slice(b"glTF");
    f.extend_from_slice(&2u32.to_le_bytes());
    f.extend_from_slice(&(total as u32).to_le_bytes());
    f.extend_from_slice(&(js.len() as u32).to_le_bytes());
    f.extend_from_slice(b"JSON");
    f.extend_from_slice(&js);
    f.extend_from_slice(&(o.bin.len() as u32).to_le_bytes());
    f.extend_from_slice(b"BIN\0");
    f.extend_from_slice(&o.bin);
    f
}

type Mat4 = [f32; 16];
const IDENTITY: Mat4 = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

/// Column-major a * b.
fn mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut r = [0.0; 16];
    for c in 0..4 {
        for row in 0..4 {
            r[c * 4 + row] = (0..4).map(|k| a[k * 4 + row] * b[c * 4 + k]).sum();
        }
    }
    r
}

fn floats_of(v: &Value) -> Option<Vec<f32>> {
    v.as_array()?
        .iter()
        .map(|x| x.as_f64().map(|f| f as f32))
        .collect()
}

fn local(node: &Value) -> Mat4 {
    if let Some(m) = node
        .get("matrix")
        .and_then(floats_of)
        .filter(|m| m.len() == 16)
    {
        let mut r = [0.0; 16];
        r.copy_from_slice(&m);
        return r;
    }
    let t = node
        .get("translation")
        .and_then(floats_of)
        .unwrap_or_else(|| vec![0.0; 3]);
    let q = node
        .get("rotation")
        .and_then(floats_of)
        .unwrap_or_else(|| vec![0.0, 0.0, 0.0, 1.0]);
    let s = node
        .get("scale")
        .and_then(floats_of)
        .unwrap_or_else(|| vec![1.0; 3]);
    if t.len() != 3 || q.len() != 4 || s.len() != 3 {
        return IDENTITY;
    }
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let r = [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + z * w),
        2.0 * (x * z - y * w),
        2.0 * (x * y - z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z + x * w),
        2.0 * (x * z + y * w),
        2.0 * (y * z - x * w),
        1.0 - 2.0 * (x * x + y * y),
    ];
    [
        r[0] * s[0],
        r[1] * s[0],
        r[2] * s[0],
        0.0,
        r[3] * s[1],
        r[4] * s[1],
        r[5] * s[1],
        0.0,
        r[6] * s[2],
        r[7] * s[2],
        r[8] * s[2],
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ]
}

/// The inverse transpose of `m`'s upper 3x3, column-major 3x3, for normals.
fn normal_matrix(m: &Mat4) -> [f32; 9] {
    let a = [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]];
    // Columns c0, c1, c2 of A; (A^-1)^T has columns c1xc2, c2xc0, c0xc1 over det.
    let c = |i: usize| [a[3 * i], a[3 * i + 1], a[3 * i + 2]];
    let cross = |p: [f32; 3], q: [f32; 3]| {
        [
            p[1] * q[2] - p[2] * q[1],
            p[2] * q[0] - p[0] * q[2],
            p[0] * q[1] - p[1] * q[0],
        ]
    };
    let (x, y, z) = (cross(c(1), c(2)), cross(c(2), c(0)), cross(c(0), c(1)));
    let det = c(0)[0] * x[0] + c(0)[1] * x[1] + c(0)[2] * x[2];
    let d = if det.abs() > 1e-20 { 1.0 / det } else { 1.0 };
    [
        x[0] * d,
        x[1] * d,
        x[2] * d,
        y[0] * d,
        y[1] * d,
        y[2] * d,
        z[0] * d,
        z[1] * d,
        z[2] * d,
    ]
}

struct Doc<'a> {
    json: Value,
    bin: &'a [u8],
}

impl Doc<'_> {
    /// Accessor `i` as float4s (missing components 0), normalised integers mapped to floats.
    /// Whether `count` elements of `elem` bytes, `stride` apart from `base`, lie in the buffer:
    /// checked before anything is allocated, so a bad count or offset is an error, not an
    /// abort.
    fn fits(&self, base: usize, count: usize, stride: usize, elem: usize) -> bool {
        count == 0
            || (count - 1)
                .checked_mul(stride)
                .and_then(|x| x.checked_add(base))
                .and_then(|x| x.checked_add(elem))
                .is_some_and(|end| end <= self.bin.len())
    }

    fn accessor(&self, i: u64) -> Result<Vec<[f32; 4]>, String> {
        let a = &self.json["accessors"][i as usize];
        if a.is_null() {
            return Err(format!("accessor {i} missing"));
        }
        if a.get("sparse").is_some() {
            return Err(format!("accessor {i}: sparse accessors aren't read"));
        }
        let count = a["count"].as_u64().ok_or("accessor without count")? as usize;
        let width = match a["type"].as_str() {
            Some("SCALAR") => 1,
            Some("VEC2") => 2,
            Some("VEC3") => 3,
            Some("VEC4") => 4,
            t => return Err(format!("accessor {i}: type {t:?}")),
        };
        let ct = a["componentType"].as_u64().unwrap_or(0);
        let size = match ct {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            _ => return Err(format!("accessor {i}: component type {ct}")),
        };
        let norm = a["normalized"].as_bool().unwrap_or(false);
        let Some(view) = a["bufferView"].as_u64() else {
            return Ok(vec![[0.0; 4]; count]);
        };
        let v = &self.json["bufferViews"][view as usize];
        if v["buffer"].as_u64().unwrap_or(0) != 0 {
            return Err("only the .glb's own buffer is read".into());
        }
        let base = (v["byteOffset"].as_u64().unwrap_or(0) as usize)
            .saturating_add(a["byteOffset"].as_u64().unwrap_or(0) as usize);
        let stride = v["byteStride"]
            .as_u64()
            .map_or(width * size, |s| s as usize);
        if !self.fits(base, count, stride, width * size) {
            return Err(format!("accessor {i} runs past the buffer"));
        }
        let mut out = Vec::with_capacity(count);
        for e in 0..count {
            let mut p = [0.0f32; 4];
            for (k, slot) in p.iter_mut().enumerate().take(width) {
                let o = base + e * stride + k * size;
                let b = self
                    .bin
                    .get(o..o + size)
                    .ok_or_else(|| format!("accessor {i} runs past the buffer"))?;
                *slot = match ct {
                    5126 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    5125 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
                    5123 => {
                        let x = f32::from(u16::from_le_bytes([b[0], b[1]]));
                        if norm { x / 65535.0 } else { x }
                    }
                    5122 => {
                        let x = f32::from(i16::from_le_bytes([b[0], b[1]]));
                        if norm { (x / 32767.0).max(-1.0) } else { x }
                    }
                    5121 => {
                        let x = f32::from(b[0]);
                        if norm { x / 255.0 } else { x }
                    }
                    _ => {
                        let x = f32::from(b[0] as i8);
                        if norm { (x / 127.0).max(-1.0) } else { x }
                    }
                };
            }
            out.push(p);
        }
        Ok(out)
    }

    /// Indices exactly (u32 accessors read as integers, not through f32).
    fn indices(&self, i: u64) -> Result<Vec<u32>, String> {
        let a = &self.json["accessors"][i as usize];
        let count = a["count"].as_u64().ok_or("index accessor without count")? as usize;
        let ct = a["componentType"].as_u64().unwrap_or(0);
        let size = match ct {
            5121 => 1,
            5123 => 2,
            5125 => 4,
            _ => return Err(format!("index component type {ct}")),
        };
        let view = a["bufferView"]
            .as_u64()
            .ok_or("index accessor without a view")?;
        let v = &self.json["bufferViews"][view as usize];
        let base = (v["byteOffset"].as_u64().unwrap_or(0) as usize)
            .saturating_add(a["byteOffset"].as_u64().unwrap_or(0) as usize);
        let stride = v["byteStride"].as_u64().map_or(size, |s| s as usize);
        if !self.fits(base, count, stride, size) {
            return Err("indices run past the buffer".into());
        }
        (0..count)
            .map(|e| {
                let o = base + e * stride;
                let b = self
                    .bin
                    .get(o..o + size)
                    .ok_or("indices run past the buffer")?;
                Ok(match size {
                    1 => u32::from(b[0]),
                    2 => u32::from(u16::from_le_bytes([b[0], b[1]])),
                    _ => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                })
            })
            .collect()
    }
}

/// Reads a `.glb`.
///
/// # Errors
/// When it isn't a glTF 2.0 binary this reader takes, or holds no triangles.
pub fn read(bytes: &[u8]) -> Result<Glb, String> {
    let u32_at = |o: usize| -> Result<u32, String> {
        bytes
            .get(o..o + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .ok_or_else(|| "truncated".to_string())
    };
    if bytes.get(..4) != Some(b"glTF") || u32_at(4)? != 2 {
        return Err("not a glTF 2.0 binary (.glb)".into());
    }
    let mut at = 12;
    let (mut json, mut bin): (Option<Value>, &[u8]) = (None, &[]);
    while at + 8 <= bytes.len() {
        let len = u32_at(at)? as usize;
        let kind = &bytes[at + 4..at + 8];
        let body = bytes
            .get(at + 8..at + 8 + len)
            .ok_or("chunk runs past the file")?;
        match kind {
            b"JSON" => json = Some(serde_json::from_slice(body).map_err(|e| e.to_string())?),
            b"BIN\0" => bin = body,
            _ => {}
        }
        at += 8 + len;
    }
    let doc = Doc {
        json: json.ok_or("no JSON chunk")?,
        bin,
    };
    // Mesh nodes and their world transforms.
    let nodes = doc.json["nodes"].as_array().cloned().unwrap_or_default();
    let mut todo: Vec<(usize, Mat4)> = Vec::new();
    let scene = doc.json["scene"].as_u64().unwrap_or(0) as usize;
    if let Some(roots) = doc.json["scenes"][scene]["nodes"].as_array() {
        todo.extend(
            roots
                .iter()
                .filter_map(Value::as_u64)
                .map(|n| (n as usize, IDENTITY)),
        );
    } else {
        todo.extend((0..nodes.len()).map(|n| (n, IDENTITY)));
    }
    let mut placed: Vec<(u64, Mat4)> = Vec::new();
    let mut guard = 0;
    while let Some((n, parent)) = todo.pop() {
        guard += 1;
        if guard > 100_000 {
            return Err("node graph loops".into());
        }
        let Some(node) = nodes.get(n) else { continue };
        let world = mul(&parent, &local(node));
        if let Some(m) = node["mesh"].as_u64() {
            placed.push((m, world));
        }
        if let Some(ch) = node["children"].as_array() {
            todo.extend(
                ch.iter()
                    .filter_map(Value::as_u64)
                    .map(|c| (c as usize, world)),
            );
        }
    }
    if placed.is_empty() && doc.json["meshes"].as_array().is_some_and(|m| !m.is_empty()) {
        placed.push((0, IDENTITY));
    }
    placed.sort_by_key(|p| p.0);
    let mut g = Glb::default();
    let (mut has_n, mut has_uv, mut has_c) = (true, true, true);
    let mut custom_ok: Option<Vec<u8>> = None;
    let (mut normals, mut uvs, mut colors) = (Vec::new(), Vec::new(), Vec::new());
    for (m, world) in placed {
        let mesh = &doc.json["meshes"][m as usize];
        if g.extras.is_none() {
            g.extras = mesh
                .get("extras")
                .and_then(|e| e.get("perihelion_mesh"))
                .cloned();
        }
        let nm = normal_matrix(&world);
        for p in mesh["primitives"].as_array().cloned().unwrap_or_default() {
            let mode = p["mode"].as_u64().unwrap_or(4);
            if mode != 4 {
                return Err(format!(
                    "primitive mode {mode}: only triangle lists are read"
                ));
            }
            let at = &p["attributes"];
            let pos = doc.accessor(
                at["POSITION"]
                    .as_u64()
                    .ok_or("a primitive without POSITION")?,
            )?;
            let base = g.positions.len() as u32;
            for q in &pos {
                let t = |r: usize| {
                    world[r] * q[0] + world[4 + r] * q[1] + world[8 + r] * q[2] + world[12 + r]
                };
                g.positions.push([t(0), t(1), t(2)]);
            }
            let get = |name: &str| at[name].as_u64().map(|i| doc.accessor(i)).transpose();
            match get("NORMAL")? {
                Some(v) if has_n => normals.extend(v.iter().map(|q| {
                    let t = |r: usize| nm[r] * q[0] + nm[3 + r] * q[1] + nm[6 + r] * q[2];
                    let n = [t(0), t(1), t(2)];
                    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-20);
                    [n[0] / l, n[1] / l, n[2] / l]
                })),
                _ => has_n = false,
            }
            match get("TEXCOORD_0")? {
                Some(v) if has_uv => uvs.extend(v.iter().map(|q| [q[0], q[1]])),
                _ => has_uv = false,
            }
            match at["COLOR_0"].as_u64() {
                Some(i) if has_c => {
                    let three = doc.json["accessors"][i as usize]["type"] == "VEC3";
                    colors.extend(doc.accessor(i)?.into_iter().map(|mut c| {
                        if three {
                            c[3] = 1.0;
                        }
                        c
                    }));
                }
                _ => has_c = false,
            }
            let mut here = Vec::new();
            if let Some(obj) = at.as_object() {
                for (k, v) in obj {
                    if let Some(r) = k.strip_prefix("_ATTR").and_then(|r| r.parse::<u8>().ok())
                        && let Some(i) = v.as_u64()
                    {
                        let vals = doc.accessor(i)?;
                        if vals.len() == pos.len() {
                            g.custom.entry(r).or_default().extend(vals);
                            here.push(r);
                        }
                    }
                }
            }
            here.sort_unstable();
            custom_ok = Some(match custom_ok {
                None => here,
                Some(prev) => prev.into_iter().filter(|r| here.contains(r)).collect(),
            });
            let idx = match p["indices"].as_u64() {
                Some(i) => doc.indices(i)?,
                None => (0..pos.len() as u32).collect(),
            };
            if idx.iter().any(|&i| i as usize >= pos.len()) {
                return Err("an index past the primitive's vertices".into());
            }
            g.indices
                .extend(idx.as_chunks::<3>().0.iter().flatten().map(|i| i + base));
        }
    }
    let keep = custom_ok.unwrap_or_default();
    g.custom
        .retain(|r, v| keep.contains(r) && v.len() == g.positions.len());
    g.normals = has_n
        .then_some(normals)
        .filter(|v| v.len() == g.positions.len());
    g.uvs = has_uv
        .then_some(uvs)
        .filter(|v| v.len() == g.positions.len());
    g.colors = has_c
        .then_some(colors)
        .filter(|v| v.len() == g.positions.len());
    if g.indices.is_empty() {
        return Err("no triangles".into());
    }
    Ok(g)
}

#[cfg(test)]
pub use tests::cube;

#[cfg(test)]
mod tests {
    use super::*;

    #[must_use]
    #[allow(clippy::missing_panics_doc)]
    pub fn cube() -> Mesh {
        // Position (0), normal (2), uv (8); a box with split normals, 24 vertices.
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
        ];
        for (f, (n, u, v)) in faces.iter().enumerate() {
            for (k, (a, b)) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                .iter()
                .enumerate()
            {
                let p = [
                    n[0] + a * u[0] + b * v[0],
                    n[1] + a * u[1] + b * v[1],
                    n[2] + a * u[2] + b * v[2],
                ];
                verts.push([p[0], p[1], p[2], 1.0]);
                verts.push([n[0], n[1], n[2], 0.0]);
                verts.push([
                    f32::from(u8::try_from(k % 2).unwrap()),
                    f32::from(u8::try_from(k / 2).unwrap()),
                    f as f32,
                    0.5,
                ]);
            }
            let b = 4 * f as u32;
            indices.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        Mesh {
            attrs: vec![0, 2, 8],
            verts,
            indices,
        }
    }

    #[test]
    fn a_dump_reads_back_exactly() {
        let m = cube();
        let sem = m.semantics();
        assert_eq!(
            sem,
            Semantics {
                position: 0,
                normal: Some(1),
                texcoord: Some(2),
                color: None
            }
        );
        let bytes = write(&m, &sem, "cube", json!({ "key": "x" }));
        let g = read(&bytes).unwrap();
        assert_eq!(g.positions.len(), 24);
        assert_eq!(g.indices, m.indices);
        assert_eq!(g.custom.keys().copied().collect::<Vec<_>>(), vec![0, 2, 8]);
        assert_eq!(g.custom[&8][5], m.get(5, 2));
        assert_eq!(g.normals.as_ref().unwrap()[0], [1.0, 0.0, 0.0]);
        assert_eq!(g.extras, Some(json!({ "key": "x" })));
    }

    /// `bytes` with its JSON chunk changed by `f` (the binary chunk kept).
    fn with_json(bytes: &[u8], f: impl FnOnce(&mut Value)) -> Vec<u8> {
        let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let mut json: Value = serde_json::from_slice(&bytes[20..20 + len]).unwrap();
        f(&mut json);
        let mut j = serde_json::to_vec(&json).unwrap();
        while !j.len().is_multiple_of(4) {
            j.push(b' ');
        }
        let rest = &bytes[20 + len..];
        let mut out = b"glTF".to_vec();
        out.extend(2u32.to_le_bytes());
        out.extend(
            u32::try_from(20 + j.len() + rest.len())
                .unwrap()
                .to_le_bytes(),
        );
        out.extend(u32::try_from(j.len()).unwrap().to_le_bytes());
        out.extend(b"JSON");
        out.extend(j);
        out.extend(rest);
        out
    }

    /// A pack file with impossible counts or offsets is an error, not an abort.
    #[test]
    fn a_bad_count_or_offset_is_an_error() {
        let m = cube();
        let good = write(&m, &m.semantics(), "c", serde_json::json!({}));
        let huge = with_json(&good, |j| {
            for a in j["accessors"].as_array_mut().unwrap() {
                a["count"] = (1u64 << 60).into();
            }
        });
        assert!(read(&huge).is_err());
        let far = with_json(&good, |j| {
            for a in j["accessors"].as_array_mut().unwrap() {
                a["byteOffset"] = u64::MAX.into();
            }
        });
        assert!(read(&far).is_err());
        assert!(read(&with_json(&good, |_| {})).is_ok());
    }

    #[test]
    fn node_transforms_apply() {
        let m = cube();
        let bytes = write(&m, &m.semantics(), "cube", json!({}));
        // Re-wrap the JSON with a translated, rotated node, as an editor might export it.
        let jl = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let mut j: Value = serde_json::from_slice(&bytes[20..20 + jl]).unwrap();
        j["nodes"][0]["translation"] = json!([10.0, 0.0, 0.0]);
        // 90 degrees about z.
        let h = std::f32::consts::FRAC_1_SQRT_2;
        j["nodes"][0]["rotation"] = json!([0.0, 0.0, h, h]);
        let mut js = serde_json::to_vec(&j).unwrap();
        while !js.len().is_multiple_of(4) {
            js.push(b' ');
        }
        let rest = &bytes[20 + jl..];
        let mut f = b"glTF".to_vec();
        f.extend(2u32.to_le_bytes());
        f.extend(((20 + js.len() + rest.len()) as u32).to_le_bytes());
        f.extend((js.len() as u32).to_le_bytes());
        f.extend(b"JSON");
        f.extend(&js);
        f.extend(rest);
        let g = read(&f).unwrap();
        // Vertex 0 is (1, -1, -1): rotated to (1, 1, -1), moved to (11, 1, -1).
        let p = g.positions[0];
        assert!(
            (p[0] - 11.0).abs() < 1e-5 && (p[1] - 1.0).abs() < 1e-5 && (p[2] + 1.0).abs() < 1e-5,
            "{p:?}"
        );
        let n = g.normals.unwrap()[0];
        assert!((n[1] - 1.0).abs() < 1e-5, "{n:?}");
    }
}
