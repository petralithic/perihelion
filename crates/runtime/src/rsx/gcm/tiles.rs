//! Tile and Z-cull regions, as the title describes and binds them.
//!
//! A bound tile changes how every RSX client reads and writes main memory
//! ([`crate::rsx::tiling`]), so each change to one is handed on through `publish`. The Z-cull
//! regions change nothing here; they are kept for a capture.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use crate::rsx::tiling::{TILE_COUNT, Tile};

pub const ZCULL_COUNT: usize = 8;

/// A bound tile as the tiling takes it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Placed {
    pub location: u32,
    pub offset: u32,
    pub size: u32,
    pub pitch: u32,
    pub bank: u32,
}

/// `CellGcmTileInfo`: the four registers a title reads back, then what they were made from.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct TileInfo {
    /// The location in bit 0 (main memory is 1), the pitch from bit 8.
    pub tile: u32,
    pub limit: u32,
    pub pitch: u32,
    pub format: u32,
    pub offset: u32,
    pub size: u32,
    pub base: u32,
    pub bank: u32,
    pub bound: u32,
}

/// `cellGcmSetZcull`'s arguments after the index, in order.
pub type Zcull = [u32; 11];
const ZCULL_BOUND: usize = 11;

/// Words, so that a capture can read them while a title writes one.
pub struct Regions {
    pub tiles: [[AtomicU32; 9]; TILE_COUNT],
    pub zcull: [[AtomicU32; 12]; ZCULL_COUNT],
}

const _: () = assert!(size_of::<TileInfo>() == 36 && size_of::<Regions>() == 15 * 36 + 8 * 48);

impl Regions {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tiles: [const { [const { AtomicU32::new(0) }; 9] }; TILE_COUNT],
            zcull: [const { [const { AtomicU32::new(0) }; 12] }; ZCULL_COUNT],
        }
    }

    pub fn tile(&self, index: u8) -> Option<TileInfo> {
        let w = self.tiles.get(usize::from(index))?;
        let [tile, limit, pitch, format, offset, size, base, bank, bound] =
            std::array::from_fn(|i| w[i].load(Relaxed));
        Some(TileInfo {
            tile,
            limit,
            pitch,
            format,
            offset,
            size,
            base,
            bank,
            bound,
        })
    }

    /// Stores the tile at `index` and hands on whether, and where, it is in force. False for an
    /// index there is none of.
    pub fn set_tile(&self, index: u8, t: TileInfo, publish: impl Fn(u32, Option<Placed>)) -> bool {
        let Some(w) = self.tiles.get(usize::from(index)) else {
            return false;
        };
        let words = [
            t.tile, t.limit, t.pitch, t.format, t.offset, t.size, t.base, t.bank, t.bound,
        ];
        for (w, v) in w.iter().zip(words) {
            w.store(v, Relaxed);
        }
        publish(
            index.into(),
            (t.bound != 0).then_some(Placed {
                location: t.tile & 1,
                offset: t.offset,
                size: t.size,
                pitch: t.pitch,
                bank: t.bank,
            }),
        );
        true
    }

    pub fn bind_tile(&self, index: u8, bound: bool, publish: impl Fn(u32, Option<Placed>)) -> bool {
        self.tile(index).is_some_and(|t| {
            let bound = u32::from(bound);
            self.set_tile(index, TileInfo { bound, ..t }, publish)
        })
    }

    /// Describes the region at `index`, unbound.
    pub fn set_zcull(&self, index: u8, z: Zcull) -> bool {
        let Some(w) = self.zcull.get(usize::from(index)) else {
            return false;
        };
        for (w, v) in w.iter().zip(z.into_iter().chain([0])) {
            w.store(v, Relaxed);
        }
        true
    }

    pub fn bind_zcull(&self, index: u8, bound: bool) -> bool {
        let Some(w) = self.zcull.get(usize::from(index)) else {
            return false;
        };
        w[ZCULL_BOUND].store(bound.into(), Relaxed);
        true
    }

    /// Everything cleared, and every tile taken out of force.
    pub fn reset(&self, publish: impl Fn(u32, Option<Placed>)) {
        for i in 0..ZCULL_COUNT as u8 {
            self.set_zcull(i, Zcull::default());
        }
        for i in 0..TILE_COUNT as u8 {
            self.set_tile(i, TileInfo::default(), &publish);
        }
    }
}

impl Default for Regions {
    fn default() -> Self {
        Self::new()
    }
}

/// The smallest pitch the RSX tiles at that holds `size` bytes, 0 when none does.
#[must_use]
pub fn tiled_pitch(size: u32) -> u32 {
    if size == 0 {
        return 0;
    }
    (size.div_ceil(0x100)..=0x100)
        .map(|cols| cols << 8)
        .find(|&pitch| {
            let t = Tile {
                pitch,
                ..Tile::default()
            };
            t.layout().is_some()
        })
        .unwrap_or(0)
}
