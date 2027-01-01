//! Block-compressed guest textures on a GPU that takes none: most Mali phones have no BC1-3,
//! the form nearly every PS3 texture ships in, and the backend refuses to create one. This
//! layer, under the proxy, creates an ASTC 4x4 texture instead and converts each level as it is
//! uploaded (`astc-blocks`), on the backend's thread. It takes twice BC1's memory and as much as
//! BC2's and BC3's. Where the GPU has no ASTC either, and for 3D textures, it is RGBA8: eight
//! and four times as much.
//!
//! The backend is asked once, by creating a 4x4 image of each; where it takes BC1 nothing is
//! wrapped. `RSX_NO_BC=1` takes that answer as no, to test this on a GPU that has BC, and
//! `RSX_NO_ASTC=1` the other.

use super::backend::{Backend, Enum};
use super::handles::Fx;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::hash::BuildHasherDefault;
use std::sync::{Mutex, OnceLock, PoisonError};

/// `RSX_BE_FMT_R8G8B8A8`, `_BC1`, `_BC2` and `_BC3`.
const RGBA8: Enum = 3;
const BC1: Enum = 4;
const BC2: Enum = 5;
const BC3: Enum = 6;
/// `RSX_BE_FMT_ASTC_4X4`.
const ASTC: Enum = 15;

/// How a texture's uploads are packed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Blocks {
    Bc1,
    Bc2,
    Bc3,
}

impl Blocks {
    /// What to unpack for a create of `fmt` for the guest format `rsx_fmt`. A create with no
    /// guest format is the engine asking which formats a texture pack may use: the answer to
    /// that stays the GPU's own, so a pack goes up in one it has.
    const fn wanted(fmt: Enum, rsx_fmt: u32) -> Option<Self> {
        match fmt {
            _ if rsx_fmt == 0 => None,
            BC1 => Some(Self::Bc1),
            BC2 => Some(Self::Bc2),
            BC3 => Some(Self::Bc3),
            _ => None,
        }
    }

    const fn bytes(self) -> usize {
        self.astc().block_bytes()
    }

    const fn astc(self) -> astc_blocks::From {
        match self {
            Self::Bc1 => astc_blocks::From::Bc1,
            Self::Bc2 => astc_blocks::From::Bc2,
            Self::Bc3 => astc_blocks::From::Bc3,
        }
    }
}

/// What a texture is here in place of its blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Kept {
    from: Blocks,
    astc: bool,
}

/// Turns a `w` x `h` image, whose block rows are `row_bytes` apart, into tight rows of ASTC
/// blocks. Blocks past the end of `src` are left out of the last row.
fn convert(from: Blocks, src: &[u8], row_bytes: usize, w: usize, h: usize, out: &mut Vec<u8>) {
    out.clear();
    let (across, down) = (w.div_ceil(4), h.div_ceil(4));
    for row in src.chunks(row_bytes.max(1)).take(down) {
        let row = &row[..row.len().min(across * from.bytes())];
        astc_blocks::convert(from.astc(), astc_blocks::Maps::Colours, row, out);
    }
    // The backend reads as much as the size asks for.
    out.resize(across * down * astc_blocks::BLOCK, 0);
}

/// Unpacks a `w` x `h` image, whose block rows are `row_bytes` apart, into tight RGBA8 rows.
/// Blocks past the end of `src` stay transparent black.
fn unpack(kind: Blocks, src: &[u8], row_bytes: usize, w: usize, h: usize, out: &mut Vec<u8>) {
    out.clear();
    out.resize(w * h * 4, 0);
    let n = kind.bytes();
    let mut px = [0u8; 64];
    for by in 0..h.div_ceil(4) {
        let Some(row) = src.get(by * row_bytes..) else {
            break;
        };
        for (bx, block) in row.chunks_exact(n).take(w.div_ceil(4)).enumerate() {
            match kind {
                Blocks::Bc1 => bcdec_rs::bc1(block, &mut px, 16),
                Blocks::Bc2 => bcdec_rs::bc2(block, &mut px, 16),
                Blocks::Bc3 => bcdec_rs::bc3(block, &mut px, 16),
            }
            let (x, y) = (bx * 4, by * 4);
            let len = (w - x).min(4) * 4;
            for (line, texels) in px.as_chunks::<16>().0.iter().take(h - y).enumerate() {
                out[((y + line) * w + x) * 4..][..len].copy_from_slice(&texels[..len]);
            }
        }
    }
}

struct Layer {
    real: Backend,
    /// Where the C table `real` was copied from.
    real_at: usize,
    table: Backend,
    /// Whether the GPU takes ASTC.
    astc: bool,
    /// The textures created here, by the backend's handle. Calls come from one thread at a
    /// time (the worker, or the render thread after a sync), so the lock is never contended.
    made: Mutex<HashMap<u32, Kept, BuildHasherDefault<Fx>>>,
}

// SAFETY: the C table is called by one thread at a time, as the proxy above guarantees; the
// rest is immutable or behind the lock.
unsafe impl Sync for Layer {}
// SAFETY: as above.
unsafe impl Send for Layer {}

static LAYER: OnceLock<Layer> = OnceLock::new();

thread_local! {
    /// The converted level, kept between uploads.
    static SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// The most scratch kept once an upload is done.
const KEEP: usize = 4 << 20;

impl Layer {
    fn kind(&self, texture: u32) -> Option<Kept> {
        self.made
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&texture)
            .copied()
    }

    fn note(&self, texture: u32, kind: Kept) -> u32 {
        if texture != 0 {
            self.made
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(texture, kind);
        }
        texture
    }
}

/// Converts a level at `data` and gives it to `up` with its new row size and rows.
///
/// # Safety
///
/// `data` has `rows` block rows, `row_bytes` apart, the last at least one row of blocks long.
unsafe fn with_converted(
    kind: Kept,
    (w, h): (u32, u32),
    data: *const c_void,
    row_bytes: u32,
    rows: u32,
    up: impl FnOnce(*const c_void, u32, u32),
) {
    if data.is_null() || w == 0 || h == 0 || rows == 0 {
        return;
    }
    let (w, h, row) = (w as usize, h as usize, row_bytes as usize);
    let len = (rows as usize - 1) * row + row.min(w.div_ceil(4) * kind.from.bytes());
    // SAFETY: the caller's contract.
    let src = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), len) };
    SCRATCH.with_borrow_mut(|out| {
        let (row, rows) = if kind.astc {
            convert(kind.from, src, row, w, h, out);
            (w.div_ceil(4) * astc_blocks::BLOCK, h.div_ceil(4))
        } else {
            unpack(kind.from, src, row, w, h, out);
            (w * 4, h)
        };
        up(out.as_ptr().cast(), row as u32, rows as u32);
        if out.capacity() > KEEP {
            *out = Vec::new();
        }
    });
}

unsafe extern "C" fn create(
    user: *mut c_void,
    fmt: Enum,
    w: u32,
    h: u32,
    mips: u32,
    faces: u32,
    remap: u32,
    rsx_fmt: u32,
) -> u32 {
    let Some((l, f)) = LAYER.get().and_then(|l| Some((l, l.real.texture_create?))) else {
        return 0;
    };
    let make = |fmt| {
        // SAFETY: the backend's own function with the engine's arguments.
        unsafe { f(user, fmt, w, h, mips, faces, remap, rsx_fmt) }
    };
    let Some(from) = Blocks::wanted(fmt, rsx_fmt) else {
        return make(fmt);
    };
    let astc = if l.astc { make(ASTC) } else { 0 };
    if astc != 0 {
        return l.note(astc, Kept { from, astc: true });
    }
    l.note(make(RGBA8), Kept { from, astc: false })
}

unsafe extern "C" fn create_3d(
    user: *mut c_void,
    fmt: Enum,
    w: u32,
    h: u32,
    d: u32,
    mips: u32,
    remap: u32,
    rsx_fmt: u32,
) -> u32 {
    let Some((l, f)) = LAYER
        .get()
        .and_then(|l| Some((l, l.real.texture_create_3d?)))
    else {
        return 0;
    };
    let kind = Blocks::wanted(fmt, rsx_fmt);
    let fmt = if kind.is_some() { RGBA8 } else { fmt };
    // SAFETY: as in `create`.
    let t = unsafe { f(user, fmt, w, h, d, mips, remap, rsx_fmt) };
    kind.map_or(t, |from| l.note(t, Kept { from, astc: false }))
}

#[allow(clippy::too_many_arguments)] // the C table's slot
unsafe extern "C" fn upload(
    user: *mut c_void,
    texture: u32,
    face: u32,
    mip: u32,
    w: u32,
    h: u32,
    data: *const c_void,
    row_bytes: u32,
    rows: u32,
) {
    let Some((l, f)) = LAYER.get().and_then(|l| Some((l, l.real.texture_upload?))) else {
        return;
    };
    match l.kind(texture) {
        // SAFETY: the engine passes `rows` rows of blocks; the backend copies what it is given
        // before it returns.
        Some(kind) => unsafe {
            with_converted(kind, (w, h), data, row_bytes, rows, |p, row, rows| {
                f(user, texture, face, mip, w, h, p, row, rows);
            });
        },
        // SAFETY: the engine's own arguments.
        None => unsafe { f(user, texture, face, mip, w, h, data, row_bytes, rows) },
    }
}

unsafe extern "C" fn upload_3d(
    user: *mut c_void,
    texture: u32,
    z: u32,
    mip: u32,
    w: u32,
    h: u32,
    data: *const c_void,
    row_bytes: u32,
) {
    let Some((l, f)) = LAYER
        .get()
        .and_then(|l| Some((l, l.real.texture_upload_3d?)))
    else {
        return;
    };
    match l.kind(texture) {
        // SAFETY: as in `upload`; a slice's rows follow from its height.
        Some(kind) => unsafe {
            with_converted(kind, (w, h), data, row_bytes, h.div_ceil(4), |p, row, _| {
                f(user, texture, z, mip, w, h, p, row);
            });
        },
        // SAFETY: the engine's own arguments.
        None => unsafe { f(user, texture, z, mip, w, h, data, row_bytes) },
    }
}

unsafe extern "C" fn release(user: *mut c_void, texture: u32) {
    let Some((l, f)) = LAYER.get().and_then(|l| Some((l, l.real.texture_release?))) else {
        return;
    };
    l.made
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove(&texture);
    // SAFETY: the engine's own arguments.
    unsafe { f(user, texture) };
}

/// Whether the backend takes a format, by asking it for a small image.
///
/// # Safety
///
/// `real` is a live backend, on the thread that may call it.
unsafe fn has(real: &Backend, fmt: Enum) -> bool {
    let (Some(create), Some(release)) = (real.texture_create, real.texture_release) else {
        return fmt == BC1; // nothing to stand in for
    };
    // SAFETY: the caller's contract.
    let t = unsafe { create(real.user, fmt, 4, 4, 1, 1, 0, 0) };
    if t != 0 {
        // SAFETY: the handle just made.
        unsafe { release(real.user, t) };
    }
    t != 0
}

/// `real`, or a table over it that unpacks compressed textures when its GPU takes none.
///
/// # Safety
///
/// `real` points at a live backend table that outlives the process's use of the result, on the
/// thread that may call it.
pub unsafe fn wrap(real: *const Backend) -> *const Backend {
    if let Some(l) = LAYER.get() {
        return if l.real_at == real as usize {
            &raw const l.table
        } else {
            real
        };
    }
    // SAFETY: the caller's contract.
    let table = unsafe { *real };
    let off = |name| std::env::var(name).is_ok_and(|e| e.starts_with('1'));
    // SAFETY: the caller's contract.
    let takes = |name, fmt| !off(name) && unsafe { has(&table, fmt) };
    if takes("RSX_NO_BC", BC1) {
        return real;
    }
    let astc = takes("RSX_NO_ASTC", ASTC);
    let into = if astc { "ASTC" } else { "RGBA8" };
    eprintln!("[rsx] this GPU takes no BC textures: they become {into}");
    let l = LAYER.get_or_init(|| Layer {
        real: table,
        real_at: real as usize,
        astc,
        table: Backend {
            texture_create: table.texture_create.map(|_| create as _),
            texture_upload: table.texture_upload.map(|_| upload as _),
            texture_release: table.texture_release.map(|_| release as _),
            texture_create_3d: table.texture_create_3d.map(|_| create_3d as _),
            texture_upload_3d: table.texture_upload_3d.map(|_| upload_3d as _),
            ..table
        },
        made: Mutex::default(),
    });
    &raw const l.table
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A BC1 block of one colour (RGB565), every texel index 0.
    fn solid(c: u16) -> [u8; 8] {
        let [a, b] = c.to_le_bytes();
        [a, b, 0, 0, 0, 0, 0, 0]
    }

    #[test]
    fn blocks_land_where_they_belong_and_edges_are_cut() {
        // 6x5: two blocks a row and two rows, the right and bottom ones partly outside.
        let src = [solid(0xF800), solid(0x07E0), solid(0x001F), solid(0xFFFF)].concat();
        let mut out = Vec::new();
        unpack(Blocks::Bc1, &src, 16, 6, 5, &mut out);
        assert_eq!(out.len(), 6 * 5 * 4);
        let at = |x: usize, y: usize| &out[(y * 6 + x) * 4..][..4];
        assert_eq!(at(0, 0), [255, 0, 0, 255]);
        assert_eq!(at(3, 3), [255, 0, 0, 255]);
        assert_eq!(at(4, 0), [0, 255, 0, 255]);
        assert_eq!(at(5, 3), [0, 255, 0, 255]);
        assert_eq!(at(0, 4), [0, 0, 255, 255]);
        assert_eq!(at(5, 4), [255, 255, 255, 255]);
    }

    #[test]
    fn alpha_of_bc1_bc2_and_bc3_survives() {
        let mut out = Vec::new();
        // BC1 with c0 <= c1 and index 3 everywhere: transparent.
        unpack(
            Blocks::Bc1,
            &[0, 0, 1, 0, 255, 255, 255, 255],
            8,
            1,
            1,
            &mut out,
        );
        assert_eq!(out[3], 0);
        // BC2: 4-bit alpha 8 for the first texel. BC3: both end points 0x40.
        let mut b2 = [0u8; 16];
        b2[0] = 0x08;
        unpack(Blocks::Bc2, &b2, 16, 2, 2, &mut out);
        assert_eq!((out[3], out[7]), (0x88, 0));
        let mut b3 = [0u8; 16];
        (b3[0], b3[1]) = (0x40, 0x40);
        unpack(Blocks::Bc3, &b3, 16, 4, 4, &mut out);
        assert!(out.as_chunks::<4>().0.iter().all(|p| p[3] == 0x40));
    }

    #[test]
    fn short_data_leaves_the_rest_empty() {
        let mut out = Vec::new();
        unpack(Blocks::Bc1, &solid(0xFFFF), 16, 8, 8, &mut out);
        assert_eq!(out.len(), 256);
        assert_eq!(out[..4], [255; 4]);
        assert_eq!(out[252..], [0; 4]);
    }

    #[test]
    fn blocks_are_converted_by_rows_and_the_rest_is_filled() {
        // 6x5 again, its rows 24 bytes apart, and nothing after the first block of the second.
        let mut src = [solid(0xF800), solid(0x07E0), [9; 8], solid(0x001F)].concat();
        let mut out = Vec::new();
        convert(Blocks::Bc1, &src, 24, 6, 5, &mut out);
        assert_eq!(out.len(), 4 * 16);
        let block = |b: &[u8]| {
            let mut out = Vec::new();
            astc_blocks::convert(
                astc_blocks::From::Bc1,
                astc_blocks::Maps::Colours,
                b,
                &mut out,
            );
            out
        };
        assert_eq!(out[16..32], block(&solid(0x07E0)));
        assert_eq!(out[32..48], block(&solid(0x001F)));
        assert_eq!(out[48..], [0; 16]);
        src.clear();
        convert(Blocks::Bc3, &src, 0, 4, 4, &mut out);
        assert_eq!(out, [0; 16]);
    }

    #[test]
    fn a_pack_is_offered_only_what_the_gpu_has() {
        assert_eq!(Blocks::wanted(BC1, 0), None);
        assert_eq!(Blocks::wanted(BC1, 0x86), Some(Blocks::Bc1));
        assert_eq!(Blocks::wanted(BC3, 0x88), Some(Blocks::Bc3));
        assert_eq!(Blocks::wanted(RGBA8, 0x85), None);
    }
}
