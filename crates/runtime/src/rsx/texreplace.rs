//! Texture replacement bookkeeping for ps3recomp's draw engine (`libs/video/rsx_draw_engine.c`,
//! `rsx_draw_engine_set_texture_replace2`): which backend images are a pack's replacements, which
//! replacement formats the backend can create, and where each mip level of a replacement sits.
//!
//! A game's pack hands the engine a whole image: a format the backend may or may not have
//! (RGBA8, BC1, BC3, BC5, BC7, ASTC 4x4), its size and every mip level back to back. The engine
//! probes each compressed format once (a 4x4 image it creates and releases), offers the game the
//! set that worked, and uploads what the game picked level by level with [`rsx_texrep_level`].
//!
//! The replaced images used to be a fixed list of 1024 searched front to back; a 4x pack of one
//! level can pass that. They are a set now, as large as `RSX_TEX_REPLACE_MAX` allows (default
//! 16384, 0 for no limit).
//!
//! A replacement can also carry material maps (`rsx_draw_engine_set_texture_maps`): a normal
//! map, a roughness and metal map and an emissive map, each its own backend image. A backend
//! binds them beside the replacement when it is unit 0 of a draw (`texture_maps`), and the engine
//! releases them with it (`rsx_texrep_take_maps`).

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

/// `rsx_be_format` values (`rsx_draw_engine.h`) this module lays out.
pub const FMT_R8G8B8A8: u32 = 3;
pub const FMT_BC1: u32 = 4;
pub const FMT_BC2: u32 = 5;
pub const FMT_BC3: u32 = 6;
pub const FMT_BC5: u32 = 13;
pub const FMT_BC7: u32 = 14;
pub const FMT_ASTC_4X4: u32 = 15;
/// One channel, 8 bytes a block: a material map with a single channel used (roughness).
pub const FMT_BC4: u32 = 16;

/// Bytes per 4x4 block, or `None` for an uncompressed format (RGBA8 is the only one a
/// replacement uses).
#[must_use]
pub const fn block_bytes(fmt: u32) -> Option<u32> {
    match fmt {
        FMT_BC1 | FMT_BC4 => Some(8),
        FMT_BC2 | FMT_BC3 | FMT_BC5 | FMT_BC7 | FMT_ASTC_4X4 => Some(16),
        _ => None,
    }
}

/// One mip level's layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Level {
    pub w: u32,
    pub h: u32,
    /// Bytes per row of texels, or per row of 4x4 blocks.
    pub row_bytes: u32,
    /// Rows of texels, or of blocks.
    pub rows: u32,
    /// Where the level starts in the image's bytes.
    pub offset: u64,
}

/// How many levels a `w` x `h` image has down to 1x1 (0 for an empty one).
#[must_use]
pub const fn full_chain(w: u32, h: u32) -> u32 {
    if w == 0 || h == 0 {
        0
    } else {
        let m = if w > h { w } else { h };
        m.ilog2() + 1
    }
}

/// Level `level` of a `w` x `h` image in `fmt`, or `None` for a format a replacement can't have,
/// a level past the image's chain (Vulkan and Metal refuse more levels than that) or a row too
/// long to count in 32 bits.
#[must_use]
pub fn level(fmt: u32, w: u32, h: u32, level: u32) -> Option<Level> {
    if level >= full_chain(w, h) {
        return None;
    }
    let dims = |l: u32| ((w >> l).max(1), (h >> l).max(1));
    let size = |lw: u32, lh: u32| -> Option<(u32, u32)> {
        match block_bytes(fmt) {
            Some(b) => Some((lw.div_ceil(4).checked_mul(b)?, lh.div_ceil(4))),
            None if fmt == FMT_R8G8B8A8 => Some((lw.checked_mul(4)?, lh)),
            None => None,
        }
    };
    let mut offset = 0u64;
    for l in 0..level {
        let (lw, lh) = dims(l);
        let (rb, rows) = size(lw, lh)?;
        offset = offset.checked_add(u64::from(rb) * u64::from(rows))?;
    }
    let (lw, lh) = dims(level);
    let (row_bytes, rows) = size(lw, lh)?;
    Some(Level {
        w: lw,
        h: lh,
        row_bytes,
        rows,
        offset,
    })
}

/// `int rsx_texrep_level(u32 fmt, u32 w, u32 h, u32 level, rsx_texrep_level_t* out)`: 1 with
/// `out` filled, 0 for a format a replacement can't have.
///
/// # Safety
/// `out` is null or points at a writable `Level`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_texrep_level(
    fmt: u32,
    w: u32,
    h: u32,
    l: u32,
    out: *mut Level,
) -> i32 {
    match (level(fmt, w, h, l), out.is_null()) {
        (Some(v), false) => {
            // SAFETY: the caller passes a writable Level.
            unsafe { *out = v };
            1
        }
        _ => 0,
    }
}

/// How many replaced images [`Replaced::add`] takes: `RSX_TEX_REPLACE_MAX`, 0 for no limit.
fn cap_from(v: Option<&str>) -> usize {
    match v.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => 16_384,
    }
}

/// Material maps a replacement carries, by slot: [`MAP_NORMAL`], [`MAP_ROUGH`], [`MAP_EMISSIVE`].
/// 0 is no map.
pub type Maps = [u32; 3];
/// Tangent-space normal map: X and Y in R and G (BC5, or RGBA8), Z rebuilt.
pub const MAP_NORMAL: usize = 0;
/// Roughness in R, metal in G.
pub const MAP_ROUGH: usize = 1;
/// Emitted light, linear RGB.
pub const MAP_EMISSIVE: usize = 2;

/// The backend images that are replacements, each with its material maps.
pub struct Replaced {
    set: HashMap<u32, Maps>,
    cap: usize,
}

impl Replaced {
    #[must_use]
    pub fn new(cap: usize) -> Self {
        Self {
            set: HashMap::new(),
            cap,
        }
    }

    /// Whether another replacement fits.
    #[must_use]
    pub fn room(&self) -> bool {
        self.set.len() < self.cap
    }

    /// Records `handle`; false when the set is full.
    pub fn add(&mut self, handle: u32) -> bool {
        if !self.room() {
            return false;
        }
        self.set.insert(handle, [0; 3]);
        true
    }

    #[must_use]
    pub fn has(&self, handle: u32) -> bool {
        self.set.contains_key(&handle)
    }

    pub fn remove(&mut self, handle: u32) {
        self.set.remove(&handle);
    }

    /// Gives replacement `handle` its material maps; false when it is not a replacement.
    pub fn set_maps(&mut self, handle: u32, maps: Maps) -> bool {
        self.set.get_mut(&handle).is_some_and(|m| {
            *m = maps;
            true
        })
    }

    /// The material maps of `handle`, all 0 for none or for an image that is not a replacement.
    #[must_use]
    pub fn maps(&self, handle: u32) -> Maps {
        self.set.get(&handle).copied().unwrap_or_default()
    }

    /// The material maps of `handle`, which it no longer has: the caller releases them.
    pub fn take_maps(&mut self, handle: u32) -> Maps {
        self.set
            .get_mut(&handle)
            .map(std::mem::take)
            .unwrap_or_default()
    }
}

static REPLACED: Mutex<Option<Replaced>> = Mutex::new(None);

fn with<T>(f: impl FnOnce(&mut Replaced) -> T) -> T {
    let mut g = REPLACED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(g.get_or_insert_with(|| {
        Replaced::new(cap_from(
            std::env::var("RSX_TEX_REPLACE_MAX").ok().as_deref(),
        ))
    }))
}

/// `int rsx_texrep_room(void)`: 1 while another replacement fits.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_texrep_room() -> i32 {
    i32::from(with(|r| r.room()))
}

/// `int rsx_texrep_add(u32 handle)`: records a replacement image; 0 when the set is full.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_texrep_add(handle: u32) -> i32 {
    i32::from(with(|r| r.add(handle)))
}

/// `int rsx_texrep_has(u32 handle)`: 1 when `handle` is a replacement image.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_texrep_has(handle: u32) -> i32 {
    i32::from(with(|r| r.has(handle)))
}

/// `void rsx_texrep_remove(u32 handle)`: the image was released.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_texrep_remove(handle: u32) {
    with(|r| r.remove(handle));
}

/// `int rsx_texrep_set_maps(u32 handle, const u32 maps[3])`: replacement `handle`'s material
/// maps (0 for none); 0 when `handle` is not a replacement or `maps` is null.
///
/// # Safety
/// `maps` is null or points at 3 readable `u32`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_texrep_set_maps(handle: u32, maps: *const u32) -> i32 {
    if maps.is_null() {
        return 0;
    }
    // SAFETY: the caller passes 3 readable u32s.
    let m: Maps = unsafe { *maps.cast::<Maps>() };
    i32::from(with(|r| r.set_maps(handle, m)))
}

/// `int rsx_texrep_take_maps(u32 handle, u32 out[3])`: `handle`'s material maps into `out` (0
/// for none), which it then forgets: the engine releases them before releasing `handle`. 1 when
/// it had any.
///
/// # Safety
/// `out` is null or points at 3 writable `u32`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_texrep_take_maps(handle: u32, out: *mut u32) -> i32 {
    let m = with(|r| r.take_maps(handle));
    if !out.is_null() {
        // SAFETY: the caller passes 3 writable u32s.
        unsafe { *out.cast::<Maps>() = m };
    }
    i32::from(m != [0; 3])
}

/// The formats the backend could create, bit `fmt` for each, with bit 31 once probed.
static FORMATS: AtomicU32 = AtomicU32::new(0);
/// Bit 31 of [`FORMATS`]: the probe ran.
pub const PROBED: u32 = 1 << 31;

/// `u32 rsx_texrep_formats(void)`: the probed set (bit 31 set), or 0 before the probe. RSX
/// thread only, like the probe; relaxed is enough.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_texrep_formats() -> u32 {
    FORMATS.load(Ordering::Relaxed)
}

/// `void rsx_texrep_set_formats(u32 mask)`: the probe's result; RGBA8 is always in it.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_texrep_set_formats(mask: u32) {
    FORMATS.store(mask | PROBED | (1 << FMT_R8G8B8A8), Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgba_levels_halve_and_follow_each_other() {
        let l0 = level(FMT_R8G8B8A8, 8, 4, 0).unwrap();
        assert_eq!(
            (l0.w, l0.h, l0.row_bytes, l0.rows, l0.offset),
            (8, 4, 32, 4, 0)
        );
        let l1 = level(FMT_R8G8B8A8, 8, 4, 1).unwrap();
        assert_eq!((l1.w, l1.h, l1.offset), (4, 2, 128));
        let l3 = level(FMT_R8G8B8A8, 8, 4, 3).unwrap();
        assert_eq!((l3.w, l3.h, l3.offset), (1, 1, 128 + 32 + 8));
    }

    #[test]
    fn block_levels_round_up_to_whole_blocks() {
        // BC7 8x4: 2 blocks, then 4x2, 2x1 and 1x1 one block each.
        let offsets: Vec<u64> = (0..4)
            .map(|l| level(FMT_BC7, 8, 4, l).unwrap().offset)
            .collect();
        assert_eq!(offsets, [0, 32, 48, 64]);
        let l2 = level(FMT_BC1, 8, 4, 2).unwrap();
        assert_eq!((l2.w, l2.h, l2.row_bytes, l2.rows), (2, 1, 8, 1));
        assert_eq!(level(FMT_ASTC_4X4, 16, 16, 0).unwrap().row_bytes, 64);
        assert_eq!(level(FMT_BC4, 8, 8, 0).unwrap().row_bytes, 16);
        assert_eq!(level(FMT_BC4, 8, 8, 1).unwrap().offset, 32);
    }

    #[test]
    fn formats_a_replacement_cannot_have_are_refused() {
        assert!(level(1, 4, 4, 0).is_none());
        assert!(level(FMT_BC7, 0, 4, 0).is_none());
    }

    #[test]
    fn levels_past_the_chain_and_overflowing_rows_are_refused() {
        assert_eq!(full_chain(2048, 1024), 12);
        assert!(level(FMT_BC7, 2048, 1024, 11).is_some());
        assert!(level(FMT_BC7, 2048, 1024, 12).is_none());
        assert!(level(FMT_R8G8B8A8, 4, 4, 40).is_none());
        assert!(
            level(FMT_R8G8B8A8, u32::MAX, 1, 0).is_none(),
            "w * 4 overflows"
        );
        assert!(
            level(FMT_BC7, u32::MAX, 4, 0).is_none(),
            "blocks * 16 overflow"
        );
    }

    #[test]
    fn the_set_stops_at_its_cap() {
        let mut r = Replaced::new(2);
        assert!(r.add(5) && r.add(9));
        assert!(!r.add(11));
        assert!(r.has(9) && !r.has(11));
        r.remove(9);
        assert!(r.add(11));
        assert_eq!(cap_from(Some("0")), usize::MAX);
        assert_eq!(cap_from(Some("300")), 300);
        assert_eq!(cap_from(None), 16_384);
    }

    #[test]
    fn maps_belong_to_a_replacement_and_go_once_taken() {
        let mut r = Replaced::new(4);
        assert!(!r.set_maps(7, [1, 2, 3]), "not a replacement");
        assert!(r.add(7));
        assert_eq!(r.maps(7), [0; 3]);
        assert!(r.set_maps(7, [11, 0, 13]));
        assert_eq!(r.maps(7)[MAP_NORMAL], 11);
        assert_eq!(r.maps(7)[MAP_EMISSIVE], 13);
        assert_eq!(r.take_maps(7), [11, 0, 13]);
        assert_eq!(r.take_maps(7), [0; 3], "released once");
        assert!(r.has(7));
        assert_eq!(r.maps(99), [0; 3]);
    }
}
