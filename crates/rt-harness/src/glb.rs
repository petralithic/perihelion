//! Just enough glTF binary reading for test scenes: every triangle primitive's positions,
//! texture coordinates and indices, node transforms ignored (mesh dumps put each mesh in its
//! own space).

use serde_json::Value;

pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub uvs: Option<Vec<[f32; 2]>>,
    pub indices: Vec<u32>,
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn accessor<'a>(
    js: &Value,
    bin: &'a [u8],
    i: usize,
) -> Option<(&'a [u8], usize, usize, u64, usize)> {
    // (bytes from the first element, count, stride, component type, components)
    let a = &js["accessors"][i];
    let view = &js["bufferViews"][a["bufferView"].as_u64()? as usize];
    let comps = match a["type"].as_str()? {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        _ => return None,
    };
    let ct = a["componentType"].as_u64()?;
    let csize = match ct {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        _ => return None,
    };
    let off = usize::try_from(view["byteOffset"].as_u64().unwrap_or(0))
        .ok()?
        .checked_add(usize::try_from(a["byteOffset"].as_u64().unwrap_or(0)).ok()?)?;
    let stride = match view["byteStride"].as_u64() {
        Some(s) => usize::try_from(s).ok()?,
        None => csize * comps,
    };
    // A stride shorter than an element would read elements over each other.
    if stride < csize * comps {
        return None;
    }
    let count = usize::try_from(a["count"].as_u64()?).ok()?;
    // Checked: a crafted count or stride wrapped the end past the length check before.
    let end = stride
        .checked_mul(count.saturating_sub(1))?
        .checked_add(csize * comps)?
        .checked_add(off)?;
    if end > bin.len() {
        return None;
    }
    Some((&bin[off..], count, stride, ct, comps))
}

fn floats<const N: usize>(js: &Value, bin: &[u8], i: usize) -> Option<Vec<[f32; N]>> {
    let (b, count, stride, ct, comps) = accessor(js, bin, i)?;
    if ct != 5126 || comps < N {
        return None;
    }
    Some(
        (0..count)
            .map(|k| {
                let mut v = [0.0f32; N];
                for (c, x) in v.iter_mut().enumerate() {
                    let at = k * stride + c * 4;
                    *x = f32::from_le_bytes(b[at..at + 4].try_into().unwrap_or_default());
                }
                v
            })
            .collect(),
    )
}

fn indices(js: &Value, bin: &[u8], i: usize) -> Option<Vec<u32>> {
    let (b, count, stride, ct, _) = accessor(js, bin, i)?;
    Some(match ct {
        5125 => (0..count).filter_map(|k| u32_at(b, k * stride)).collect(),
        5123 => (0..count)
            .map(|k| u32::from(u16::from_le_bytes([b[k * stride], b[k * stride + 1]])))
            .collect(),
        5121 => (0..count).map(|k| u32::from(b[k * stride])).collect(),
        _ => return None,
    })
}

/// Reads every triangle primitive of every mesh, merged.
pub fn read(bytes: &[u8]) -> Option<Mesh> {
    if bytes.get(0..4)? != b"glTF" {
        return None;
    }
    let jlen = u32_at(bytes, 12)? as usize;
    let js: Value = serde_json::from_slice(bytes.get(20..20 + jlen)?).ok()?;
    let bstart = 20 + jlen;
    let bin = bytes.get(bstart + 8..).unwrap_or(&[]);
    let mut out = Mesh {
        positions: Vec::new(),
        uvs: Some(Vec::new()),
        indices: Vec::new(),
    };
    for mesh in js["meshes"].as_array()? {
        for prim in mesh["primitives"].as_array()? {
            if prim["mode"].as_u64().unwrap_or(4) != 4 {
                continue;
            }
            let attrs = &prim["attributes"];
            let Some(pi) = attrs["POSITION"].as_u64() else {
                continue;
            };
            let pos: Vec<[f32; 3]> = floats(&js, bin, pi as usize)?;
            let base = out.positions.len() as u32;
            let idx = match prim["indices"].as_u64() {
                Some(i) => indices(&js, bin, i as usize)?,
                None => (0..pos.len() as u32).collect(),
            };
            let uv = attrs["TEXCOORD_0"]
                .as_u64()
                .and_then(|i| floats::<2>(&js, bin, i as usize));
            match (&mut out.uvs, uv) {
                (Some(all), Some(uv)) if uv.len() == pos.len() => all.extend(uv),
                (u, _) => *u = None,
            }
            out.indices.extend(whole_triangles(&idx, pos.len(), base));
            out.positions.extend(pos);
        }
    }
    out.indices.truncate(out.indices.len() / 3 * 3);
    Some(out)
}

/// The triangles of `idx` whose three corners all lie in the primitive's `n` vertices, offset
/// by `base`. Dropping a single bad index instead would shift every later triangle's corners.
fn whole_triangles(idx: &[u32], n: usize, base: u32) -> impl Iterator<Item = u32> + '_ {
    idx.as_chunks::<3>()
        .0
        .iter()
        .filter(move |t| t.iter().all(|&i| (i as usize) < n))
        .flatten()
        .map(move |&i| i + base)
}

#[cfg(test)]
mod tests {
    use super::{accessor, whole_triangles};

    #[test]
    fn a_bad_index_drops_its_whole_triangle() {
        let idx = [0, 1, 2, 3, 9, 1, 2, 3, 0];
        let got: Vec<u32> = whole_triangles(&idx, 4, 10).collect();
        assert_eq!(got, [10, 11, 12, 12, 13, 10]);
    }

    /// A count or stride that would wrap the end past the length check is refused, as is a
    /// stride shorter than one element; a sound accessor still reads.
    #[test]
    fn accessors_that_overflow_or_overlap_are_refused() {
        let bin = vec![0u8; 64];
        let js = |count: u64, stride: u64| {
            serde_json::json!({
                "accessors": [{ "bufferView": 0, "type": "VEC3", "componentType": 5126, "count": count }],
                "bufferViews": [{ "byteOffset": 0, "byteStride": stride }],
            })
        };
        assert!(accessor(&js(u64::MAX / 2, 12), &bin, 0).is_none());
        assert!(accessor(&js(4, u64::MAX / 3), &bin, 0).is_none());
        assert!(accessor(&js(4, 4), &bin, 0).is_none());
        assert_eq!(
            accessor(&js(4, 12), &bin, 0).map(|a| (a.1, a.2)),
            Some((4, 12))
        );
        assert!(accessor(&js(6, 12), &bin, 0).is_none());
    }
}
