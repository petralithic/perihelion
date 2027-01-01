//! Ray-traced GI's material table: an albedo per texture, so a GI ray that hits a surface
//! off screen still takes its colour (warm bounce off orange ground, green under foliage).
//!
//! The draw engine notes each 2D texture it decodes ([`ph_rt_tex_note`]): the backend's
//! handle, the texture's content hash and its smallest decoded level. The table keeps the
//! level's mean colour (alpha-weighted, so an alpha-tested leaf's cut-out texels don't grey
//! it), as the texture's bytes hold it. A material pack overrides it: `PH_RT_MATERIALS` names
//! a folder whose `materials.tsv` has one row per texture key (`<hash>-<w>x<h>-<fmt>`, the
//! rsx-content-1 key texture packs use) with the de-lit albedo mean in linear RGB:
//!
//! ```text
//! key class albedo_mean_r g b roughness metal emissive_r g b emissive_strength flags
//! ```
//!
//! The capture looks up the draw's first texture ([`ph_rt_tex_material`]) and the world
//! structure carries it in each draw's hit record for the GI kernel.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

/// The backend's 2D formats as `rsx_draw_engine.h` numbers them (`RSX_BE_FMT_*`).
const FMT_RGBA8: u32 = 3;
const FMT_BC1: u32 = 4;
const FMT_BC2: u32 = 5;
const FMT_BC3: u32 = 6;

/// Backend texture handle to packed RGBA8 albedo (A = 255).
fn table() -> &'static Mutex<HashMap<u32, u32>> {
    static T: OnceLock<Mutex<HashMap<u32, u32>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The material pack's albedos by texture key (packed RGBA8, display-encoded like the
/// texture bytes), or `None` without a pack.
fn pack() -> Option<&'static HashMap<String, u32>> {
    static P: OnceLock<Option<HashMap<String, u32>>> = OnceLock::new();
    P.get_or_init(|| {
        let dir = super::setting("PH_RT_MATERIALS").filter(|d| !d.is_empty())?;
        let path = std::path::Path::new(&dir).join("materials.tsv");
        let text = std::fs::read_to_string(&path)
            .inspect_err(|e| eprintln!("[rt] materials {}: {e}", path.display()))
            .ok()?;
        let m = parse_pack(&text);
        eprintln!("[rt] materials: {} from {}", m.len(), path.display());
        Some(m)
    })
    .as_ref()
}

/// `materials.tsv`'s rows (a header row and `#` comments skipped) as packed albedos.
fn parse_pack(text: &str) -> HashMap<String, u32> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            let rgb: Vec<f32> = f.get(2..5)?.iter().filter_map(|v| v.parse().ok()).collect();
            let [r, g, b] = rgb[..] else { return None };
            // Linear to display-encoded (a gamma of 2: the light shaders' own approximation).
            let enc = |v: f32| (v.clamp(0.0, 1.0).sqrt() * 255.0).round() as u32;
            Some((
                f[0].to_ascii_lowercase(),
                enc(r) | enc(g) << 8 | enc(b) << 16 | 0xff << 24,
            ))
        })
        .collect()
}

/// A texture key as texture packs name it.
fn key(hash: u64, fmt: u32, w: u32, h: u32) -> String {
    format!("{hash:016x}-{w}x{h}-{:02x}", fmt & 0xFF)
}

/// Where a texture's emission comes from: by content hash, linear RGB times strength in `rgb`
/// (the game's texture pack, for one). Set once by the game ([`set_emissive_source`]).
type EmissiveSource = fn(u64) -> Option<[f32; 4]>;
static EMISSIVE: OnceLock<EmissiveSource> = OnceLock::new();

/// Gives GI the emission of the game's textures by content hash: a GI ray that hits a
/// glowing surface brings back its glow. `None` (or no source) is no emission.
pub fn set_emissive_source(f: EmissiveSource) {
    let _ = EMISSIVE.set(f);
}

/// The material word for an emissive texture (the shared format, [`perihelion_rt::material`]:
/// the glow's hue in RGB, its brightness in A); `None` for no emission.
fn emissive_material(e: [f32; 4]) -> Option<u32> {
    perihelion_rt::material::glowing([e[0], e[1], e[2]])
}

/// An RGB565 colour as three bytes.
fn rgb565(c: u16) -> [u32; 3] {
    let (r, g, b) = (
        u32::from(c >> 11),
        u32::from((c >> 5) & 63),
        u32::from(c & 31),
    );
    [
        (r * 255 + 15) / 31,
        (g * 255 + 31) / 63,
        (b * 255 + 15) / 31,
    ]
}

/// The mean colour of `rows` rows of `row_bytes` each in backend format `fmt` (RGBA8 or
/// BC1-3 blocks), alpha-weighted; `None` for other formats or no opaque texel.
fn mean(fmt: u32, data: &[u8], row_bytes: usize, rows: usize, w: usize) -> Option<u32> {
    let mut sum = [0u64; 3];
    let mut wsum = 0u64;
    match fmt {
        FMT_RGBA8 => {
            for row in data.chunks(row_bytes).take(rows) {
                for p in row.as_chunks::<4>().0.iter().take(w) {
                    let a = u64::from(p[3]);
                    for (s, &c) in sum.iter_mut().zip(p) {
                        *s += u64::from(c) * a;
                    }
                    wsum += a;
                }
            }
        }
        FMT_BC1 | FMT_BC2 | FMT_BC3 => {
            // The two endpoint colours of each block, equally: close to the block's mean for
            // a mean over many blocks, without decoding the indices.
            let bb = if fmt == FMT_BC1 { 8 } else { 16 };
            let co = bb - 8;
            for row in data.chunks(row_bytes).take(rows) {
                for blk in row.chunks_exact(bb).take(w.div_ceil(4)) {
                    for e in 0..2 {
                        let c = u16::from_le_bytes([blk[co + e * 2], blk[co + e * 2 + 1]]);
                        for (s, v) in sum.iter_mut().zip(rgb565(c)) {
                            *s += u64::from(v);
                        }
                        wsum += 1;
                    }
                }
            }
            sum.iter_mut().for_each(|s| *s *= 255);
            wsum *= 255;
        }
        _ => return None,
    }
    if wsum == 0 {
        return None;
    }
    let [r, g, b] = sum.map(|s| ((s + wsum / 2) / wsum).min(255) as u32);
    Some(r | g << 8 | b << 16 | 0xff << 24)
}

/// Whether the draw engine should hash new textures for [`ph_rt_tex_note`] (a material pack
/// or an emissive source is set up). Without either the hash is 0 and only the runtime means
/// are kept.
#[unsafe(no_mangle)]
pub extern "C" fn ph_rt_tex_wants_hash() -> i32 {
    i32::from(pack().is_some() || EMISSIVE.get().is_some())
}

/// Notes a 2D texture the draw engine decoded: backend `handle`, its content `hash` (0 when
/// not hashed), guest format byte `fmt` and top-level size `w` x `h` (its key), and its
/// smallest decoded level: `lw` texels wide, `rows` rows of `row_bytes` at `data` in backend
/// format `bfmt`.
///
/// # Safety
/// `data` is null or holds `rows * row_bytes` readable bytes for the call.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ph_rt_tex_note(
    handle: u32,
    hash: u64,
    fmt: u32,
    w: u32,
    h: u32,
    bfmt: u32,
    data: *const u8,
    lw: u32,
    row_bytes: u32,
    rows: u32,
) {
    if handle == 0 {
        return;
    }
    let from_pack = (hash != 0)
        .then(|| pack().and_then(|p| p.get(&key(hash, fmt, w, h)).copied()))
        .flatten();
    let m = from_pack.or_else(|| {
        if data.is_null() || row_bytes == 0 || rows == 0 {
            return None;
        }
        // SAFETY: the caller's contract.
        let bytes = unsafe { std::slice::from_raw_parts(data, row_bytes as usize * rows as usize) };
        mean(bfmt, bytes, row_bytes as usize, rows as usize, lw as usize)
    });
    // An emissive texture keeps its glow in place of its albedo (a glowing surface is mostly
    // its glow; its bounce takes the glow's hue).
    let m = (hash != 0)
        .then(|| {
            EMISSIVE
                .get()
                .and_then(|f| f(hash))
                .and_then(emissive_material)
        })
        .flatten()
        .or(m);
    let Ok(mut t) = table().lock() else {
        return;
    };
    match m {
        Some(m) => t.insert(handle, m),
        None => t.remove(&handle),
    };
    // With PH_RT_LOG, the table's size as it grows (at powers of two).
    static NOTED: AtomicU32 = AtomicU32::new(0);
    let n = NOTED.fetch_add(1, Ordering::Relaxed) + 1;
    static LOG: OnceLock<bool> = OnceLock::new();
    if n.is_power_of_two() && *LOG.get_or_init(|| super::setting("PH_RT_LOG").is_some()) {
        eprintln!(
            "[rt] materials: {n} textures noted, {} with a colour{}",
            t.len(),
            if from_pack.is_some() {
                " (this one from the pack)"
            } else {
                ""
            }
        );
    }
}

/// The material for a draw whose first texture is backend `handle` (0: none): packed RGBA8
/// albedo with A = 255, an emissive material with A 1..=254 ([`emissive_material`]), or 0
/// when unknown.
#[unsafe(no_mangle)]
pub extern "C" fn ph_rt_tex_material(handle: u32) -> u32 {
    if handle == 0 {
        return 0;
    }
    table()
        .lock()
        .ok()
        .and_then(|t| t.get(&handle).copied())
        .unwrap_or(0)
}

/// Forgets the material of `handle`, whose image is released: the backend may give the handle to
/// another texture.
pub fn forget(handle: u32) {
    if let Ok(mut t) = table().lock() {
        t.remove(&handle);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgba8_mean_is_alpha_weighted() {
        // Two texels: opaque red, and a cut-out green (alpha 0) that mustn't count.
        let d = [255, 0, 0, 255, 0, 255, 0, 0];
        assert_eq!(mean(FMT_RGBA8, &d, 8, 1, 2), Some(0xff00_00ff));
        assert_eq!(mean(FMT_RGBA8, &[0, 0, 0, 0], 4, 1, 1), None);
    }

    #[test]
    fn bc1_mean_averages_endpoints() {
        // Endpoints pure red (0xF800) and pure blue (0x001F).
        let blk = [0x00, 0xF8, 0x1F, 0x00, 0, 0, 0, 0];
        assert_eq!(mean(FMT_BC1, &blk, 8, 1, 4), Some(0xff80_0080));
    }

    /// With an emissive source the draw engine hashes textures, and a glowing texture's
    /// material is its emission; one without emission keeps its mean colour.
    #[test]
    fn a_glowing_texture_takes_its_emission() {
        fn source(hash: u64) -> Option<[f32; 4]> {
            (hash == 0xabc).then_some([4.0, 2.0, 0.0, 4.0])
        }
        set_emissive_source(source);
        assert_eq!(ph_rt_tex_wants_hash(), 1);
        let px = [255u8, 0, 0, 255];
        // SAFETY: `px` holds one row of 4 bytes.
        unsafe {
            ph_rt_tex_note(901, 0xabc, 0x85, 1, 1, FMT_RGBA8, px.as_ptr(), 1, 4, 1);
            ph_rt_tex_note(902, 0xdef, 0x85, 1, 1, FMT_RGBA8, px.as_ptr(), 1, 4, 1);
        }
        let glow = ph_rt_tex_material(901);
        assert_eq!(Some(glow), emissive_material([4.0, 2.0, 0.0, 4.0]));
        assert!(perihelion_rt::material::emission(glow)[0] > 3.9);
        assert_eq!(ph_rt_tex_material(902), 0xff00_00ff);
    }

    #[test]
    fn pack_rows_parse_and_encode() {
        let m = parse_pack(
            "key\tclass\tr\tg\tb\n0123456789abcdef-256x256-86\tstone\t1\t0.25\t0\t0.5\t0\t0\t0\t0\t0\t0\n",
        );
        assert_eq!(m.get("0123456789abcdef-256x256-86"), Some(&0xff00_80ff));
        assert_eq!(
            key(0x0123_4567_89ab_cdef, 0x186, 256, 256),
            "0123456789abcdef-256x256-86"
        );
    }
}
