//! `--texpack DIR`: a texture pack's images and material maps in place of the capture's textures,
//! served through `rsx_draw_engine_set_texture_replace2` and `rsx_draw_engine_set_texture_maps`
//! the way a game's pack hook puts them in.
//!
//! File naming and precedence match the game texture pack loader:
//! - `<key>.dds`, `<key>.dds.zst` or `<key>.png` where `<key>` is
//!   `<content hash, 16 hex>-<w>x<h>-<format byte, 2 hex>`. DDS (`BC1`, `BC2`, `BC3`, `BC5`,
//!   `BC7`, `ASTC 4x4` or `RGBA8`, with mip chain) wins over PNG for the same stem; uncompressed
//!   `.dds` wins over `.dds.zst`.
//! - `<key>.msdf.{png,dds,dds.zst}` (`RSX_TEX_REPLACE_MSDF`) and
//!   `<key>.layers.{png,dds,dds.zst}` (`RSX_TEX_REPLACE_LAYERED`); layered wins over MSDF, which
//!   wins over plain.
//! - Material maps `<key>.n.dds[.zst]` (normal, slot 0), `<key>.r.dds[.zst]` (roughness/metal,
//!   slot 1) and `<key>.e.dds[.zst]` (emissive, slot 2), DDS only.
//!
//! Images are decoded on first use and kept for the process.
//!
//! `--texdump DIR` writes each new 2D texture the replay creates as it is in guest memory, for a
//! game's tools to decode (`rsx_draw_engine_set_texture_dump`): `DIR/<key>.raw` (its bytes from
//! the top level on) and `DIR/<key>.meta` (`pitch control1`, decimal). Each key is written once.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
#[cfg(not(test))]
use std::sync::{Mutex, Once, OnceLock};

/// `RSX_TEX_REPLACE_MSDF` and `RSX_TEX_REPLACE_LAYERED` (`rsx_draw_engine.h`).
const MSDF: u32 = 1;
const LAYERED: u32 = 2;

/// `rsx_be_format` values (`rsx_draw_engine.h`).
const FMT_RGBA8: u32 = 3;
const FMT_BC1: u32 = 4;
const FMT_BC2: u32 = 5;
const FMT_BC3: u32 = 6;
const FMT_BC5: u32 = 13;
const FMT_BC7: u32 = 14;
const FMT_ASTC_4X4: u32 = 15;

/// The extension a zstd-compressed DDS adds after `.dds`.
const ZST: &str = "zst";

/// Material map suffixes by engine slot (`t20` normal, `t21` roughness/metal, `t22` emissive).
const MAP_SUFFIXES: [&str; 3] = ["n", "r", "e"];

const DDS_MAGIC: &[u8; 4] = b"DDS ";
const DDS_HEADER_SIZE: u32 = 124;
const DDS_MIN_BYTES: usize = 4 + 124;
const DDS_DX10_BYTES: usize = 20;
const DDS_PF_SIZE: u32 = 32;
const DDSD_MIPMAPCOUNT: u32 = 0x2_0000;
const DDPF_ALPHAPIXELS: u32 = 0x1;
const DDPF_FOURCC: u32 = 0x4;
const DDPF_RGB: u32 = 0x40;
const DXGI_RESOURCE_DIM_TEX2D: u32 = 3;

/// `rsx_tex_image` (`rsx_draw_engine.h`).
#[repr(C)]
struct TexImage {
    fmt: u32,
    w: u32,
    h: u32,
    levels: u32,
    data: *const c_void,
    len: u64,
    flags: u32,
}

#[cfg(not(test))]
type Replace2Hook = unsafe extern "C" fn(u64, u32, u32, u32, u32, u32, *mut TexImage) -> i32;
#[cfg(not(test))]
type MapsHook = unsafe extern "C" fn(u64, u32, u32, u32, u32, u32, *mut TexImage) -> u32;
#[cfg(not(test))]
type DumpHook = unsafe extern "C" fn(u64, u32, u32, u32, u32, u32, *const u8, usize);

#[cfg(not(test))]
unsafe extern "C" {
    fn rsx_draw_engine_set_texture_replace2(hook: Option<Replace2Hook>);
    fn rsx_draw_engine_set_texture_maps(hook: Option<MapsHook>);
    fn rsx_draw_engine_set_texture_dump(hook: Option<DumpHook>);
}

#[cfg(not(test))]
static DUMP: OnceLock<PathBuf> = OnceLock::new();
#[cfg(not(test))]
static DUMP_ERR_SAID: Once = Once::new();
#[cfg(not(test))]
static PACK: OnceLock<Mutex<Pack>> = OnceLock::new();

/// A texture's key: `<16 hex>-<w>x<h>-<2 hex>`.
fn key(hash: u64, fmt: u32, w: u32, h: u32) -> String {
    let f = fmt & 0xFF;
    format!("{hash:016x}-{w}x{h}-{f:02x}")
}

/// Reads a key (`<16 hex>-<w>x<h>-<2 hex>`, any case) as [`key`] writes it.
fn parse_key(s: &str) -> Option<(u64, u32, u32, u8)> {
    let (hash, rest) = s.split_once('-')?;
    let (size, fmt) = rest.split_once('-')?;
    let (w, h) = size.split_once('x')?;
    let digits = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit());
    let hexes = |t: &str, n| t.len() == n && t.bytes().all(|b| b.is_ascii_hexdigit());
    if !hexes(hash, 16) || !hexes(fmt, 2) || !digits(w) || !digits(h) {
        return None;
    }
    Some((
        u64::from_str_radix(hash, 16).ok()?,
        w.parse().ok().filter(|&v| v > 0)?,
        h.parse().ok().filter(|&v| v > 0)?,
        u8::from_str_radix(fmt, 16).ok()?,
    ))
}

/// Whether `path` is a zstd-compressed DDS (`*.dds.zst`).
fn is_zst(path: &Path) -> bool {
    path.extension()
        .is_some_and(|x| x.eq_ignore_ascii_case(ZST))
}

/// A pack file's stem and extension with a `.zst` after `.dds` taken as part of the extension:
/// `k.n.dds.zst` is (`k.n`, `dds`), like `k.n.dds`. Lowercase.
fn stem_ext(path: &Path) -> Option<(String, String)> {
    let name = path.file_name()?.to_str()?.to_ascii_lowercase();
    let name = name
        .strip_suffix(".zst")
        .filter(|n| n.as_bytes().ends_with(b".dds"))
        .unwrap_or(&name);
    let (stem, ext) = name.rsplit_once('.')?;
    Some((stem.to_owned(), ext.to_owned()))
}

/// One decoded replacement or material map, ready to hand over.
#[derive(Debug)]
struct Texture {
    fmt: u32,
    w: u32,
    h: u32,
    levels: u32,
    data: Box<[u8]>,
}

fn to_tex_image(t: &Texture, flags: u32) -> TexImage {
    TexImage {
        fmt: t.fmt,
        w: t.w,
        h: t.h,
        levels: t.levels,
        data: t.data.as_ptr().cast::<c_void>(),
        len: u64::try_from(t.data.len()).unwrap_or(u64::MAX),
        flags,
    }
}

const fn block_bytes(fmt: u32) -> Option<u64> {
    match fmt {
        FMT_BC1 => Some(8),
        FMT_BC2 | FMT_BC3 | FMT_BC5 | FMT_BC7 | FMT_ASTC_4X4 => Some(16),
        _ => None,
    }
}

/// Level `l`'s side for a top-level side `v` (1 past the end of the chain, never a shift of 32
/// or more).
const fn level_dim(v: u32, l: u32) -> u32 {
    match v.checked_shr(l) {
        Some(d) if d > 0 => d,
        _ => 1,
    }
}

/// A `w` x `h` image's levels, checked: at least 1, at most its full chain down to 1x1.
fn check_levels(w: u32, h: u32, levels: u32) -> Result<(), String> {
    if w == 0 || h == 0 {
        return Err(format!("a {w}x{h} image"));
    }
    let full = w.max(h).ilog2() + 1;
    if levels == 0 || levels > full {
        return Err(format!("{levels} levels for {w}x{h} (at most {full})"));
    }
    Ok(())
}

/// Bytes of one level of a `w` x `h` image in `fmt`.
fn level_bytes(fmt: u32, w: u32, h: u32) -> Result<usize, String> {
    let bytes = match block_bytes(fmt) {
        Some(b) => u64::from(w.div_ceil(4))
            .checked_mul(u64::from(h.div_ceil(4)))
            .and_then(|blocks| blocks.checked_mul(b)),
        None => u64::from(w)
            .checked_mul(u64::from(h))
            .and_then(|px| px.checked_mul(4)),
    }
    .ok_or_else(|| "texture level size overflow".to_owned())?;
    usize::try_from(bytes).map_err(|_| "texture level too large".to_owned())
}

const fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    if off + 4 > bytes.len() {
        return None;
    }
    Some(u32::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
    ]))
}

fn dds_format(bytes: &[u8]) -> Result<(u32, usize), String> {
    let pf_size = read_u32_le(bytes, 76).ok_or("truncated DDS pixel format")?;
    if pf_size != DDS_PF_SIZE {
        return Err(format!("unexpected DDS pixel format size {pf_size}"));
    }
    let pf_flags = read_u32_le(bytes, 80).ok_or("truncated DDS pixel format")?;
    let fourcc = &bytes[84..88];
    if pf_flags & DDPF_FOURCC != 0 {
        if fourcc == b"DX10" {
            if bytes.len() < DDS_MIN_BYTES + DDS_DX10_BYTES {
                return Err("truncated DX10 header".to_owned());
            }
            let dxgi = read_u32_le(bytes, 128).ok_or("truncated DX10 header")?;
            let dim = read_u32_le(bytes, 132).ok_or("truncated DX10 header")?;
            if dim != DXGI_RESOURCE_DIM_TEX2D {
                return Err(format!("DX10 resource dimension {dim} is not 2D"));
            }
            let fmt = match dxgi {
                28 | 29 => FMT_RGBA8,
                71 | 72 => FMT_BC1,
                74 | 75 => FMT_BC2,
                77 | 78 => FMT_BC3,
                83 => FMT_BC5,
                98 | 99 => FMT_BC7,
                134 => FMT_ASTC_4X4,
                other => return Err(format!("DXGI format {other} isn't one a pack uses")),
            };
            return Ok((fmt, DDS_MIN_BYTES + DDS_DX10_BYTES));
        }
        let fmt = match fourcc {
            b"DXT1" => FMT_BC1,
            b"DXT2" | b"DXT3" => FMT_BC2,
            b"DXT4" | b"DXT5" => FMT_BC3,
            b"ATI2" | b"BC5U" => FMT_BC5,
            _ => {
                let code = String::from_utf8_lossy(fourcc);
                return Err(format!("FourCC {code:?} isn't one a pack uses"));
            }
        };
        return Ok((fmt, DDS_MIN_BYTES));
    }
    if pf_flags & (DDPF_RGB | DDPF_ALPHAPIXELS) == (DDPF_RGB | DDPF_ALPHAPIXELS) {
        let bits = read_u32_le(bytes, 88).ok_or("truncated DDS pixel format")?;
        let r = read_u32_le(bytes, 92).ok_or("truncated DDS pixel format")?;
        let g = read_u32_le(bytes, 96).ok_or("truncated DDS pixel format")?;
        let b = read_u32_le(bytes, 100).ok_or("truncated DDS pixel format")?;
        let a = read_u32_le(bytes, 104).ok_or("truncated DDS pixel format")?;
        if bits == 32
            && r == 0x0000_00FF
            && g == 0x0000_FF00
            && b == 0x00FF_0000
            && a == 0xFF00_0000
        {
            return Ok((FMT_RGBA8, DDS_MIN_BYTES));
        }
    }
    Err("unsupported DDS pixel format".to_owned())
}

/// Parses a DDS buffer (legacy `FourCC`, uncompressed `RGBA8`, or `DX10` header) and checks it
/// against `formats` (a bit per `rsx_be_format` the backend accepts). `Ok(None)` when the backend
/// does not offer the image's format.
fn parse_dds(bytes: &[u8], formats: u32) -> Result<Option<Texture>, String> {
    if bytes.len() < DDS_MIN_BYTES || &bytes[0..4] != DDS_MAGIC {
        return Err("not a DDS file".to_owned());
    }
    let header_size = read_u32_le(bytes, 4).ok_or("truncated DDS header")?;
    if header_size != DDS_HEADER_SIZE {
        return Err(format!("unexpected DDS header size {header_size}"));
    }
    let flags = read_u32_le(bytes, 8).ok_or("truncated DDS header")?;
    let h = read_u32_le(bytes, 12).ok_or("truncated DDS header")?;
    let w = read_u32_le(bytes, 16).ok_or("truncated DDS header")?;
    let raw_mips = read_u32_le(bytes, 28).ok_or("truncated DDS header")?;
    let levels = if flags & DDSD_MIPMAPCOUNT != 0 {
        raw_mips.max(1)
    } else {
        1
    };
    let (fmt, data_off) = dds_format(bytes)?;
    check_levels(w, h, levels)?;
    let mut total = 0usize;
    for l in 0..levels {
        let n = level_bytes(fmt, level_dim(w, l), level_dim(h, l))?;
        total = total
            .checked_add(n)
            .ok_or_else(|| "DDS size overflow".to_owned())?;
    }
    let payload = &bytes[data_off..];
    if payload.len() < total {
        return Err(format!(
            "{} bytes for {total} in {levels} levels",
            payload.len()
        ));
    }
    if formats & (1u32 << fmt) == 0 {
        return Ok(None);
    }
    Ok(Some(Texture {
        fmt,
        w,
        h,
        levels,
        data: payload[..total].into(),
    }))
}

/// Reads a `.dds` or `.dds.zst` file and parses it for `formats`.
fn from_dds(path: &Path, formats: u32) -> Result<Option<Texture>, String> {
    let bytes = if is_zst(path) {
        let packed = std::fs::read(path).map_err(|e| format!("{e}"))?;
        let t = std::time::Instant::now();
        let raw = zstd::decode_all(packed.as_slice()).map_err(|e| format!("zstd: {e}"))?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let file = path.file_name().unwrap_or_default().to_string_lossy();
        let packed_len = packed.len();
        let raw_len = raw.len();
        eprintln!("[texpack] zstd {file} {ms:.2} ms ({packed_len} to {raw_len} bytes)");
        raw
    } else {
        std::fs::read(path).map_err(|e| format!("{e}"))?
    };
    parse_dds(&bytes, formats)
}

/// Decodes a PNG as one `RGBA8` level.
fn decode_png(path: &Path) -> Result<Texture, String> {
    let f = std::fs::File::open(path).map_err(|e| format!("{e}"))?;
    let mut d = png::Decoder::new(std::io::BufReader::new(f));
    d.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut r = d.read_info().map_err(|e| format!("{e}"))?;
    let mut buf = vec![0; r.output_buffer_size().ok_or("too large")?];
    let info = r.next_frame(&mut buf).map_err(|e| format!("{e}"))?;
    let n = usize::try_from(u64::from(info.width) * u64::from(info.height))
        .map_err(|_| "too large".to_owned())?;
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf[..n * 4].to_vec(),
        png::ColorType::Rgb => buf[..n * 3]
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect(),
        png::ColorType::GrayscaleAlpha => buf[..n * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|c| [c[0], c[0], c[0], c[1]])
            .collect(),
        png::ColorType::Grayscale => buf[..n].iter().flat_map(|&g| [g, g, g, 255]).collect(),
        png::ColorType::Indexed => return Err("a palette after EXPAND".to_owned()),
    };
    Ok(Texture {
        fmt: FMT_RGBA8,
        w: info.width,
        h: info.height,
        levels: 1,
        data: rgba.into_boxed_slice(),
    })
}

/// Format priority for files sharing the same stem: uncompressed `.dds` > `.dds.zst` > `.png`.
fn file_rank(path: &Path, ext: &str) -> u8 {
    match ext {
        "dds" if !is_zst(path) => 3,
        "dds" => 2,
        "png" => 1,
        _ => 0,
    }
}

struct Pack {
    /// Stem (`<key>`, `<key>.msdf`, `<key>.layers`, `<key>.n`, `<key>.r`, `<key>.e`) to its
    /// candidate files, best priority rank first (a later one is tried when an earlier one fails
    /// or is in a format the backend lacks).
    files: HashMap<String, Vec<(PathBuf, u8)>>,
    /// Number of non-map replacement entries indexed.
    images: usize,
    /// Number of material map files indexed.
    maps: usize,
    /// Decoded images by stem, `None` for one that failed or was unsupported (logged once).
    decoded: HashMap<String, Option<Texture>>,
}

impl Pack {
    fn from_paths(paths: impl Iterator<Item = PathBuf>) -> Self {
        let mut files: HashMap<String, Vec<(PathBuf, u8)>> = HashMap::new();
        let mut images = 0usize;
        let mut maps = 0usize;
        for p in paths {
            let Some((stem, ext)) = stem_ext(&p) else {
                continue;
            };
            let rank = file_rank(&p, &ext);
            if rank == 0 {
                continue;
            }
            let is_map = if let Some((k, "n" | "r" | "e")) = stem.rsplit_once('.') {
                if ext != "dds" || parse_key(k).is_none() {
                    continue;
                }
                true
            } else {
                let bare = stem
                    .strip_suffix(".msdf")
                    .or_else(|| stem.strip_suffix(".layers"))
                    .unwrap_or(&stem);
                if parse_key(bare).is_none() {
                    continue;
                }
                false
            };
            match files.entry(stem) {
                Entry::Occupied(mut e) => {
                    let list = e.get_mut();
                    let at = list.partition_point(|(_, r)| *r >= rank);
                    list.insert(at, (p, rank));
                }
                Entry::Vacant(e) => {
                    e.insert(vec![(p, rank)]);
                    if is_map {
                        maps += 1;
                    } else {
                        images += 1;
                    }
                }
            }
        }
        Self {
            files,
            images,
            maps,
            decoded: HashMap::new(),
        }
    }

    fn image_count(&self) -> usize {
        self.images
    }

    fn map_count(&self) -> usize {
        self.maps
    }

    fn has_maps(&self) -> bool {
        self.maps > 0
    }

    fn load_stem(&mut self, stem: &str, formats: u32) -> Option<&Texture> {
        if !self.decoded.contains_key(stem) {
            let candidates = self.files.get(stem)?;
            let picked = candidates.iter().find_map(|(path, _)| {
                let dds = stem_ext(path).is_some_and(|(_, x)| x == "dds");
                let r = if dds {
                    from_dds(path, formats)
                } else {
                    decode_png(path).map(Some)
                };
                r.unwrap_or_else(|e| {
                    eprintln!("[texpack] {}: {e}", path.display());
                    None
                })
            });
            self.decoded.insert(stem.to_owned(), picked);
        }
        self.decoded.get(stem)?.as_ref()
    }

    /// Picks the replacement for `k`: layered, else MSDF, else plain (loaded once and cached).
    /// The engine draws layered and MSDF images only as `RGBA8`, so those stems load only an
    /// `RGBA8` candidate and otherwise fall through to the plain one.
    fn pick(&mut self, k: &str, formats: u32) -> Option<(&Texture, u32)> {
        let layers_key = format!("{k}.layers");
        let msdf_key = format!("{k}.msdf");
        let vector_formats = formats & (1u32 << FMT_RGBA8);
        let (chosen, flags, fmts) = [(layers_key.as_str(), LAYERED), (msdf_key.as_str(), MSDF)]
            .into_iter()
            .find(|(vk, _)| self.load_stem(vk, vector_formats).is_some())
            .map_or((k, 0, formats), |(vk, f)| (vk, f, vector_formats));
        self.load_stem(chosen, fmts).map(|t| (t, flags))
    }

    /// Loads material map `slot` (`0` normal, `1` roughness/metal, `2` emissive) for `k`.
    fn load_map(&mut self, k: &str, slot: usize, formats: u32) -> Option<&Texture> {
        let suffix = *MAP_SUFFIXES.get(slot)?;
        let stem = format!("{k}.{suffix}");
        self.load_stem(&stem, formats)
    }
}

/// Writes `<key>.raw` then `<key>.meta` unless the texture is in `dir` already. The `.meta`,
/// written last, marks a texture done, so one whose `.meta` failed is written again later.
fn write_dump(
    dir: &Path,
    key: &str,
    pitch: u32,
    control1: u32,
    bytes: &[u8],
) -> std::io::Result<()> {
    let meta = dir.join(format!("{key}.meta"));
    if meta.exists() {
        return Ok(());
    }
    std::fs::write(dir.join(format!("{key}.raw")), bytes)?;
    std::fs::write(meta, format!("{pitch} {control1}\n"))
}

/// The dump hook: writes a texture not written yet. Errors are said once and dropped.
#[cfg(not(test))]
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn dump(
    hash: u64,
    fmt: u32,
    w: u32,
    h: u32,
    pitch: u32,
    control1: u32,
    src: *const u8,
    len: usize,
) {
    let Some(dir) = DUMP.get() else { return };
    if src.is_null() || len == 0 {
        return;
    }
    let k = key(hash, fmt, w, h);
    // SAFETY: the engine passes `len` readable bytes, valid for the call.
    let bytes = unsafe { std::slice::from_raw_parts(src, len) };
    if let Err(e) = write_dump(dir, &k, pitch, control1, bytes) {
        DUMP_ERR_SAID.call_once(|| eprintln!("[texdump] {}: {e}", dir.join(&k).display()));
    }
}

/// Makes `dir` and puts the dump hook in.
///
/// # Errors
/// When `dir` cannot be created or a texture dump is already installed.
#[cfg(not(test))]
pub fn install_dump(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    DUMP.set(dir.to_path_buf())
        .map_err(|_| "a texture dump is already on")?;
    // SAFETY: `dump` has the hook's signature and lives for the process.
    unsafe { rsx_draw_engine_set_texture_dump(Some(dump)) };
    Ok(())
}

/// The draw engine's `replace2` hook (RSX thread): fills `out` and returns `1`
/// (`RSX_TEX_REPLACE_READY`) to replace the texture, or `0` (`RSX_TEX_REPLACE_NONE`) to keep
/// the guest's.
#[cfg(not(test))]
unsafe extern "C" fn replace2(
    hash: u64,
    fmt: u32,
    w: u32,
    h: u32,
    _levels: u32,
    formats: u32,
    out: *mut TexImage,
) -> i32 {
    if out.is_null() {
        return 0;
    }
    let Some(Ok(mut p)) = PACK.get().map(Mutex::lock) else {
        return 0;
    };
    let k = key(hash, fmt, w, h);
    let Some((tex, flags)) = p.pick(&k, formats) else {
        return 0;
    };
    let img = to_tex_image(tex, flags);
    let (tw, th, tf, tl) = (tex.w, tex.h, tex.fmt, tex.levels);
    let kind = match flags {
        MSDF => " (MSDF)",
        LAYERED => " (layered)",
        _ => "",
    };
    eprintln!("[texpack] replaced {k} with {tw}x{th} format {tf} {tl} levels{kind}");
    // SAFETY: the draw engine passes a writable `rsx_tex_image`. The bytes stay put for the
    // process: `PACK` is never dropped and `Box<[u8]>`'s buffer does not move on map rehash.
    unsafe { *out = img };
    1
}

/// The draw engine's material-maps hook (RSX thread): fills up to 3 `rsx_tex_image` entries in
/// `out` (`0` normal, `1` roughness/metal, `2` emissive) and returns the bitmask of filled slots.
#[cfg(not(test))]
unsafe extern "C" fn maps(
    hash: u64,
    fmt: u32,
    w: u32,
    h: u32,
    _levels: u32,
    formats: u32,
    out: *mut TexImage,
) -> u32 {
    if out.is_null() {
        return 0;
    }
    let Some(Ok(mut p)) = PACK.get().map(Mutex::lock) else {
        return 0;
    };
    let k = key(hash, fmt, w, h);
    let mut mask = 0u32;
    for slot in 0..MAP_SUFFIXES.len() {
        if let Some(tex) = p.load_map(&k, slot, formats) {
            let img = to_tex_image(tex, 0);
            // SAFETY: the draw engine passes a writable 3-element `rsx_tex_image` array.
            unsafe { *out.add(slot) = img };
            mask |= 1u32 << slot;
        }
    }
    mask
}

/// Reads `dir`'s file names and installs the `replace2` (and, when material maps are present,
/// `maps`) hooks; returns the number of replacement images offered.
///
/// # Errors
/// When `dir` cannot be read or a texture pack is already installed.
#[cfg(not(test))]
pub fn install(dir: &Path) -> Result<usize, String> {
    let paths = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path());
    let pack = Pack::from_paths(paths);
    let n = pack.image_count();
    let n_maps = pack.map_count();
    let has_maps = pack.has_maps();
    if has_maps {
        eprintln!("[texpack] {n_maps} material maps in {}", dir.display());
    }
    PACK.set(Mutex::new(pack))
        .map_err(|_| "a texture pack is already in")?;
    // SAFETY: `replace2` and `maps` match the engine's C hook signatures and live for the process.
    unsafe {
        rsx_draw_engine_set_texture_replace2(Some(replace2));
        if has_maps {
            rsx_draw_engine_set_texture_maps(Some(maps));
        }
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::{
        DDPF_ALPHAPIXELS, DDPF_FOURCC, DDPF_RGB, DDS_HEADER_SIZE, DDS_MAGIC, DDS_PF_SIZE,
        DDSD_MIPMAPCOUNT, DXGI_RESOURCE_DIM_TEX2D, FMT_ASTC_4X4, FMT_BC1, FMT_BC2, FMT_BC3,
        FMT_BC5, FMT_BC7, FMT_RGBA8, LAYERED, MSDF, Pack, check_levels, is_zst, key, level_bytes,
        level_dim, parse_dds, parse_key, stem_ext, to_tex_image, write_dump,
    };

    fn tmp_dir(name: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("gpu-replay-texpack-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    /// Builds a minimal valid `DX10` DDS with `levels` mip levels filled with `fill`.
    fn synthetic_dx10_dds(dxgi: u32, fmt: u32, w: u32, h: u32, levels: u32, fill: u8) -> Vec<u8> {
        let mut hdr = vec![0u8; 4 + 124 + 20];
        hdr[0..4].copy_from_slice(DDS_MAGIC);
        write_u32(&mut hdr, 4, DDS_HEADER_SIZE);
        let flags = 0x1007u32 | if levels > 1 { DDSD_MIPMAPCOUNT } else { 0 };
        write_u32(&mut hdr, 8, flags);
        write_u32(&mut hdr, 12, h);
        write_u32(&mut hdr, 16, w);
        write_u32(&mut hdr, 28, levels);
        write_u32(&mut hdr, 76, DDS_PF_SIZE);
        write_u32(&mut hdr, 80, DDPF_FOURCC);
        hdr[84..88].copy_from_slice(b"DX10");
        write_u32(&mut hdr, 128, dxgi);
        write_u32(&mut hdr, 132, DXGI_RESOURCE_DIM_TEX2D);
        write_u32(&mut hdr, 140, 1);

        for l in 0..levels {
            let n = level_bytes(fmt, level_dim(w, l), level_dim(h, l)).unwrap();
            let byte = fill.wrapping_add(u8::try_from(l).unwrap());
            hdr.extend(std::iter::repeat_n(byte, n));
        }
        hdr
    }

    /// Builds a legacy `FourCC` DDS (128-byte header, no `DX10` extension).
    fn synthetic_fourcc_dds(fourcc: &[u8; 4], fmt: u32, w: u32, h: u32) -> Vec<u8> {
        let mut hdr = vec![0u8; 4 + 124];
        hdr[0..4].copy_from_slice(DDS_MAGIC);
        write_u32(&mut hdr, 4, DDS_HEADER_SIZE);
        write_u32(&mut hdr, 8, 0x1007);
        write_u32(&mut hdr, 12, h);
        write_u32(&mut hdr, 16, w);
        write_u32(&mut hdr, 76, DDS_PF_SIZE);
        write_u32(&mut hdr, 80, DDPF_FOURCC);
        hdr[84..88].copy_from_slice(fourcc);
        let n = level_bytes(fmt, w, h).unwrap();
        hdr.extend(std::iter::repeat_n(0x5Au8, n));
        hdr
    }

    fn write_tiny_png(path: &Path, rgba: [u8; 4]) {
        let f = std::fs::File::create(path).unwrap();
        let mut enc = png::Encoder::new(std::io::BufWriter::new(f), 1, 1);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut wr = enc.write_header().unwrap();
        wr.write_image_data(&rgba).unwrap();
    }

    #[test]
    fn stem_ext_strips_zst_only_after_dds() {
        assert_eq!(
            stem_ext(Path::new("0123456789abcdef-64x64-86.DDS.ZST")),
            Some(("0123456789abcdef-64x64-86".to_owned(), "dds".to_owned()))
        );
        assert_eq!(
            stem_ext(Path::new("/pack/0123456789abcdef-64x64-86.N.dds.zst")),
            Some(("0123456789abcdef-64x64-86.n".to_owned(), "dds".to_owned()))
        );
        assert_eq!(
            stem_ext(Path::new("0123456789abcdef-64x64-86.png.zst")),
            Some(("0123456789abcdef-64x64-86.png".to_owned(), "zst".to_owned()))
        );
        assert_eq!(
            stem_ext(Path::new("0123456789abcdef-64x64-86.msdf.PNG")),
            Some((
                "0123456789abcdef-64x64-86.msdf".to_owned(),
                "png".to_owned()
            ))
        );
        assert!(is_zst(Path::new("a.dds.ZST")));
        assert!(!is_zst(Path::new("a.dds")));
    }

    #[test]
    fn keys_round_trip_and_reject_invalid_names() {
        let k = key(0x0123_4567_89ab_cdef, 0x186, 256, 128);
        assert_eq!(k, "0123456789abcdef-256x128-86");
        assert_eq!(parse_key(&k), Some((0x0123_4567_89ab_cdef, 256, 128, 0x86)));
        for bad in [
            "0123-256x128-86",
            "0123456789abcdef-256x128-8",
            "0123456789abcdef-0x4-86",
            "0123456789abcdeg-4x4-86",
            "0123456789abcdef-4x4",
            "not-a-key",
        ] {
            assert!(parse_key(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn naming_and_precedence_rules_match_pack_layout() {
        let k = key(1, 0x86, 64, 64);
        let all = [
            format!("{k}.png"),
            format!("{k}.dds.zst"),
            format!("{k}.dds"),
            format!("{k}.msdf.png"),
            format!("{k}.layers.png"),
            format!("{k}.n.dds.zst"),
            format!("{k}.r.dds"),
            format!("{k}.e.dds.zst"),
            format!("{k}.n.png"),   // ignored: maps are DDS only
            format!("{k}.png.zst"), // ignored: zst is DDS only
            "not-a-key.dds".to_owned(),
            "pack.txt".to_owned(),
        ];
        for reversed in [false, true] {
            let iter: Box<dyn Iterator<Item = PathBuf>> = if reversed {
                Box::new(all.iter().rev().map(PathBuf::from))
            } else {
                Box::new(all.iter().map(PathBuf::from))
            };
            let p = Pack::from_paths(iter);
            assert_eq!(p.image_count(), 3);
            assert_eq!(p.map_count(), 3);
            assert!(p.has_maps());
            assert_eq!(p.files[&k][0].0, PathBuf::from(format!("{k}.dds")));
            assert_eq!(
                p.files[&format!("{k}.n")][0].0,
                PathBuf::from(format!("{k}.n.dds.zst"))
            );
            assert_eq!(
                p.files[&format!("{k}.r")][0].0,
                PathBuf::from(format!("{k}.r.dds"))
            );
            assert_eq!(
                p.files[&format!("{k}.e")][0].0,
                PathBuf::from(format!("{k}.e.dds.zst"))
            );
        }
    }

    #[test]
    fn check_levels_and_level_dim_bounds() {
        assert!(check_levels(2048, 1024, 12).is_ok());
        assert!(check_levels(2048, 1024, 13).is_err());
        assert!(check_levels(1, 1, 1).is_ok());
        assert!(check_levels(4, 4, 40).is_err());
        assert!(check_levels(0, 4, 1).is_err());
        assert!(check_levels(4, 4, 0).is_err());
        assert_eq!(level_dim(4, 40), 1);
        assert_eq!(level_dim(u32::MAX, 31), 1);
        assert_eq!(level_dim(512, 2), 128);
    }

    #[test]
    fn synthetic_dds_parses_bc1_through_bc7_astc_and_mips() {
        let all_formats = (1 << FMT_RGBA8)
            | (1 << FMT_BC1)
            | (1 << FMT_BC2)
            | (1 << FMT_BC3)
            | (1 << FMT_BC5)
            | (1 << FMT_BC7)
            | (1 << FMT_ASTC_4X4);

        // 8x4 BC7 with full 4-level chain: 32 + 16 + 16 + 16 = 80 bytes.
        let raw = synthetic_dx10_dds(98, FMT_BC7, 8, 4, 4, 0x10);
        let tex = parse_dds(&raw, all_formats).unwrap().unwrap();
        assert_eq!((tex.fmt, tex.w, tex.h, tex.levels), (FMT_BC7, 8, 4, 4));
        assert_eq!(tex.data.len(), 80);
        assert_eq!(tex.data[0], 0x10);
        assert_eq!(tex.data[32], 0x11);
        assert_eq!(tex.data[48], 0x12);
        assert_eq!(tex.data[64], 0x13);
        let c_img = to_tex_image(&tex, 0);
        assert!(!c_img.data.is_null());
        assert_eq!(
            (
                c_img.fmt,
                c_img.w,
                c_img.h,
                c_img.levels,
                c_img.len,
                c_img.flags
            ),
            (FMT_BC7, 8, 4, 4, 80, 0)
        );

        // Format not offered by the backend -> Ok(None).
        assert!(parse_dds(&raw, 1 << FMT_RGBA8).unwrap().is_none());

        // Other DX10 formats: BC1, BC2, BC3, BC5, ASTC 4x4, RGBA8.
        for (dxgi, expected) in [
            (71, FMT_BC1),
            (74, FMT_BC2),
            (77, FMT_BC3),
            (83, FMT_BC5),
            (134, FMT_ASTC_4X4),
            (28, FMT_RGBA8),
        ] {
            let d = synthetic_dx10_dds(dxgi, expected, 4, 4, 1, 1);
            let t = parse_dds(&d, all_formats).unwrap().unwrap();
            assert_eq!(t.fmt, expected, "dxgi {dxgi}");
        }

        // Legacy FourCCs.
        for (fourcc, expected) in [
            (b"DXT1", FMT_BC1),
            (b"DXT3", FMT_BC2),
            (b"DXT5", FMT_BC3),
            (b"ATI2", FMT_BC5),
            (b"BC5U", FMT_BC5),
        ] {
            let d = synthetic_fourcc_dds(fourcc, expected, 4, 4);
            let t = parse_dds(&d, all_formats).unwrap().unwrap();
            assert_eq!(t.fmt, expected);
        }

        // Legacy uncompressed RGBA8.
        let mut rgba_dds = vec![0u8; 4 + 124 + 16];
        rgba_dds[0..4].copy_from_slice(DDS_MAGIC);
        write_u32(&mut rgba_dds, 4, DDS_HEADER_SIZE);
        write_u32(&mut rgba_dds, 8, 0x1007);
        write_u32(&mut rgba_dds, 12, 2);
        write_u32(&mut rgba_dds, 16, 2);
        write_u32(&mut rgba_dds, 76, DDS_PF_SIZE);
        write_u32(&mut rgba_dds, 80, DDPF_RGB | DDPF_ALPHAPIXELS);
        write_u32(&mut rgba_dds, 88, 32);
        write_u32(&mut rgba_dds, 92, 0x0000_00FF);
        write_u32(&mut rgba_dds, 96, 0x0000_FF00);
        write_u32(&mut rgba_dds, 100, 0x00FF_0000);
        write_u32(&mut rgba_dds, 104, 0xFF00_0000);
        let t = parse_dds(&rgba_dds, all_formats).unwrap().unwrap();
        assert_eq!(
            (t.fmt, t.w, t.h, t.levels, t.data.len()),
            (FMT_RGBA8, 2, 2, 1, 16)
        );

        // Reject bad magic, truncated payload, excess mip levels, unsupported DXGI format.
        assert!(parse_dds(b"NOPE", all_formats).is_err());
        assert!(parse_dds(&raw[..raw.len() - 1], all_formats).is_err());
        let mut bad_mips = raw.clone();
        write_u32(&mut bad_mips, 28, 9);
        assert!(parse_dds(&bad_mips, all_formats).is_err());
        let mut bad_dxgi = raw;
        write_u32(&mut bad_dxgi, 128, 95); // BC6H_UF16
        assert!(parse_dds(&bad_dxgi, all_formats).is_err());
    }

    #[test]
    fn unusable_dds_falls_back_to_png() {
        let d = tmp_dir("fallback");
        let k = key(0x44, 0x86, 8, 8);
        std::fs::write(
            d.join(format!("{k}.dds")),
            synthetic_dx10_dds(98, FMT_BC7, 8, 8, 1, 0x20),
        )
        .unwrap();
        write_tiny_png(&d.join(format!("{k}.png")), [7, 8, 9, 255]);
        let mut pack = Pack::from_paths(std::fs::read_dir(&d).unwrap().flatten().map(|e| e.path()));
        assert_eq!(pack.image_count(), 1);
        // A backend without BC7 gets the PNG instead of nothing.
        let (t, flags) = pack.pick(&k, 1 << FMT_RGBA8).unwrap();
        assert_eq!(
            (t.fmt, flags, &*t.data),
            (FMT_RGBA8, 0, &[7u8, 8, 9, 255][..])
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn non_rgba8_vector_image_falls_back_to_plain() {
        let d = tmp_dir("vecfmt");
        let k = key(0x45, 0x86, 8, 8);
        std::fs::write(
            d.join(format!("{k}.msdf.dds")),
            synthetic_dx10_dds(98, FMT_BC7, 8, 8, 1, 0x20),
        )
        .unwrap();
        std::fs::write(
            d.join(format!("{k}.layers.dds")),
            synthetic_dx10_dds(98, FMT_BC7, 8, 8, 1, 0x30),
        )
        .unwrap();
        write_tiny_png(&d.join(format!("{k}.png")), [1, 1, 1, 255]);
        let mut pack = Pack::from_paths(std::fs::read_dir(&d).unwrap().flatten().map(|e| e.path()));
        let (t, flags) = pack.pick(&k, (1 << FMT_RGBA8) | (1 << FMT_BC7)).unwrap();
        assert_eq!((t.fmt, flags), (FMT_RGBA8, 0));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn pack_loads_dds_zst_maps_and_vector_priority() {
        let d = tmp_dir("roundtrip");
        let k = key(0x42, 0x86, 64, 64);
        let k_vec = key(0x43, 0x85, 32, 32);
        let all_formats = (1 << FMT_RGBA8) | (1 << FMT_BC5) | (1 << FMT_BC7);

        let albedo_raw = synthetic_dx10_dds(98, FMT_BC7, 8, 8, 4, 0x20);
        let albedo_zst = zstd::encode_all(albedo_raw.as_slice(), 1).unwrap();
        std::fs::write(d.join(format!("{k}.dds.zst")), &albedo_zst).unwrap();
        // PNG beside DDS: DDS must win.
        write_tiny_png(&d.join(format!("{k}.png")), [1, 2, 3, 4]);

        // Material maps: .n and .e compressed, .r uncompressed.
        let norm_raw = synthetic_dx10_dds(83, FMT_BC5, 4, 4, 1, 0x80);
        let norm_zst = zstd::encode_all(norm_raw.as_slice(), 1).unwrap();
        std::fs::write(d.join(format!("{k}.n.dds.zst")), &norm_zst).unwrap();
        std::fs::write(
            d.join(format!("{k}.r.dds")),
            synthetic_dx10_dds(98, FMT_BC7, 4, 4, 1, 0x40),
        )
        .unwrap();
        let emis_raw = synthetic_dx10_dds(98, FMT_BC7, 4, 4, 1, 0x60);
        std::fs::write(
            d.join(format!("{k}.e.dds.zst")),
            zstd::encode_all(emis_raw.as_slice(), 1).unwrap(),
        )
        .unwrap();

        // Vector HUD priority: layers > msdf > plain.
        write_tiny_png(&d.join(format!("{k_vec}.png")), [10, 0, 0, 255]);
        write_tiny_png(&d.join(format!("{k_vec}.msdf.png")), [20, 0, 0, 255]);
        write_tiny_png(&d.join(format!("{k_vec}.layers.png")), [30, 0, 0, 255]);

        let paths = std::fs::read_dir(&d).unwrap().flatten().map(|e| e.path());
        let mut pack = Pack::from_paths(paths);
        assert_eq!(pack.image_count(), 4);
        assert_eq!(pack.map_count(), 3);

        let (alb, flags) = pack.pick(&k, all_formats).unwrap();
        assert_eq!(
            (alb.fmt, alb.w, alb.h, alb.levels, flags),
            (FMT_BC7, 8, 8, 4, 0)
        );

        let n = pack.load_map(&k, 0, all_formats).unwrap();
        assert_eq!((n.fmt, n.w, n.h), (FMT_BC5, 4, 4));
        let r = pack.load_map(&k, 1, all_formats).unwrap();
        assert_eq!((r.fmt, r.w, r.h), (FMT_BC7, 4, 4));
        let e = pack.load_map(&k, 2, all_formats).unwrap();
        assert_eq!((e.fmt, e.w, e.h), (FMT_BC7, 4, 4));
        assert!(pack.load_map(&k_vec, 0, all_formats).is_none());

        let (vec_tex, vec_flags) = pack.pick(&k_vec, all_formats).unwrap();
        assert_eq!(vec_flags, LAYERED);
        assert_eq!(&*vec_tex.data, &[30, 0, 0, 255]);

        // Without .layers, .msdf wins over plain.
        std::fs::remove_file(d.join(format!("{k_vec}.layers.png"))).unwrap();
        let mut pack2 =
            Pack::from_paths(std::fs::read_dir(&d).unwrap().flatten().map(|e| e.path()));
        let (msdf_tex, msdf_flags) = pack2.pick(&k_vec, all_formats).unwrap();
        assert_eq!(msdf_flags, MSDF);
        assert_eq!(&*msdf_tex.data, &[20, 0, 0, 255]);

        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_dump_without_its_meta_is_written_again() {
        let d = tmp_dir("dump");
        std::fs::write(d.join("k.raw"), b"old").unwrap();
        write_dump(&d, "k", 64, 7, b"new").unwrap();
        assert_eq!(std::fs::read(d.join("k.raw")).unwrap(), b"new");
        assert_eq!(std::fs::read_to_string(d.join("k.meta")).unwrap(), "64 7\n");
        write_dump(&d, "k", 64, 7, b"newer").unwrap();
        assert_eq!(std::fs::read(d.join("k.raw")).unwrap(), b"new");
        let _ = std::fs::remove_dir_all(&d);
    }
}
