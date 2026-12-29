//! RSX tiled main memory (`libs/video/rsx_tiling.h`, ported from `rsx_tiling.c` 2026-12-21).
//!
//! A tile bound over main memory (cellGcmSetTile with location MAIN) lays the RSX's view of
//! that memory out in 256-byte x 64-row blocks, with banks and partitions interleaved. Every
//! RSX client sees memory through that mapping: render targets, textures, the 2D engines
//! (NV3089, NV309E, NV308A), NV0039 buffer copies, vertex, index and program fetches. The PPU
//! and the SPUs see the bytes where they lie. Local memory tiles are transparent to every
//! client and need nothing. A retail title downsamples its scene into tiled main memory with
//! NV3089 for an SPU depth-of-field job while aiming; the job reads and writes the tiled
//! layout, and sampled linearly its output showed as bands (rows 0-15 of every 64).
//!
//! The address math is envytools' model of the NV40-family tiling, `tile_translate_addr()` in
//! `nvhw/tile.c`
//! (<https://github.com/envytools/envytools/blob/f102b82381f3f11cee113d16374c87091db039d9/nvhw/tile.c>),
//! `PFB_NV41` path, with the RSX's memory configuration: G7x, VRAM mode, mcbits 3, partbits 1,
//! `colbits_lo` 10 (blocks of 256 bytes x 64 rows, 16 KB), partshift 7, the tile's bank as
//! bankoff. Four in-block bits differ from that model on the RSX: bit 4 carries over, and bits
//! 7, 9 and 10 are hashes instead of the NV41 partition bit and its G7x undo. Those bits and the
//! block grid anchored at the tile's first 16 KB block are the RSX's layout as a retail title's
//! depth-of-field job reads and writes it. The pitches are envytools' (`tile_pitch_valid`), the
//! list cellGcmSetTile takes.
//!
//! What changed from the C:
//!
//! - The table is a sequence lock over atomics instead of an SRW lock: a lookup is a handful of
//!   loads and walks only the bound tiles, and `cellGcmSetTile` (rare) takes a mutex.
//! - A copy validates a tile's pitch once ([`Layout`]) and steps the row and column with the
//!   position instead of dividing by the pitch for every 32 bytes.
//! - Guest memory is a [`Guest`] the copies are generic over; the C callbacks are one
//!   implementation of it (`ffi.rs`), the tests another.

// The address math and the copies keep envytools' and the C's short names (x, y, a, t, l).
#![allow(clippy::many_single_char_names)]

pub(super) mod ffi;
#[cfg(test)]
pub(super) mod tests;

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering, fence};

/// Tiles the RSX has (`RSX_TILE_COUNT`).
pub const TILE_COUNT: usize = 15;
/// `RSX_LOCATION_MAIN` (`rsx_dispatch.h`).
pub const LOCATION_MAIN: u32 = 1;
/// The copies ask guest memory for at most one IO page at a time: main memory is IO-mapped in
/// 1 MB pages, and each page is contiguous in guest memory.
const PAGE: u64 = 0x10_0000;
const PAGE32: u32 = 0x10_0000;

/// One bound tile (`rsx_tile`): location offset of its first byte, size, pitch and bank.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tile {
    pub offset: u32,
    pub size: u32,
    pub pitch: u32,
    pub bank: u32,
}

/// A tile whose pitch has a tiling, with what the address math needs from it worked out once.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    offset: u32,
    size: u32,
    pitch: u32,
    /// 256-byte columns per row.
    cols: u32,
    /// Whether the pitch is an even multiple of 256 (the bank is then swizzled by column).
    swizzle: bool,
    /// 16 KB block of the tile's start.
    base: u32,
    bank: u32,
}

impl Tile {
    /// The tile's tiling, or `None` when its pitch is not one cellGcmSetTile takes (512 to
    /// 64 KB, factor 1, 3, 5, 7 or 13 times a power of two times 256).
    #[must_use]
    pub const fn layout(&self) -> Option<Layout> {
        let pitch = self.pitch;
        let cols = pitch >> 8;
        if pitch & 0xff != 0 || cols < 2 || cols > 0x100 {
            return None;
        }
        let shift = cols.trailing_zeros();
        if !matches!(cols >> shift, 1 | 3 | 5 | 7 | 13) {
            return None;
        }
        Some(Layout {
            offset: self.offset,
            size: self.size,
            pitch,
            cols,
            swizzle: shift != 0,
            base: self.offset >> 14,
            bank: self.bank,
        })
    }

    /// Where the RSX keeps the byte at linear location offset `lin` of this tile (`rsx_tile_address`):
    /// a location offset, or `None` when it falls outside the tile or the pitch has no tiling.
    /// Bits 0-4 carry over, so 32 aligned linear bytes stay together.
    #[must_use]
    pub const fn address(&self, lin: u32) -> Option<u32> {
        match self.layout() {
            Some(l) if lin >= l.offset => {
                let a = lin - l.offset;
                l.at(lin, a % l.pitch, a / l.pitch)
            }
            _ => None,
        }
    }
}

impl Layout {
    /// The tiled address of linear offset `lin`, at column byte `x` and row `y` of the tile.
    ///
    /// Derived from envytools' `tile_translate_addr` (see the top of this file):
    ///
    /// Copyright (C) 2012 Marcelina Kościelnicka <mwk@0x04.net>
    /// All Rights Reserved.
    ///
    /// Permission is hereby granted, free of charge, to any person obtaining a copy of this
    /// software and associated documentation files (the "Software"), to deal in the Software
    /// without restriction, including without limitation the rights to use, copy, modify,
    /// merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
    /// permit persons to whom the Software is furnished to do so, subject to the following
    /// conditions:
    ///
    /// The above copyright notice and this permission notice (including the next paragraph)
    /// shall be included in all copies or substantial portions of the Software.
    ///
    /// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
    /// INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
    /// PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
    /// LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT
    /// OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
    /// OTHER DEALINGS IN THE SOFTWARE.
    #[inline]
    const fn at(&self, lin: u32, x: u32, y: u32) -> Option<u32> {
        let ix = lin & 0xff; // byte and row inside the 16 KB block
        let iy = y & 0x3f;
        let bx = x >> 8; // block column and block row
        let by = y >> 6;
        let block = self
            .base
            .wrapping_add(by.wrapping_mul(self.cols))
            .wrapping_add(bx);
        // The bank (block bits 0-1) is swizzled by column unless the pitch is an odd multiple
        // of 256, then offset by the tile's bank.
        let col = self.base.wrapping_add(bx);
        let bank = if self.swizzle {
            ((col >> 1 & 1) | (col << 1 & 2)).wrapping_add(by)
        } else {
            block
        }
        .wrapping_add(self.bank);
        let inner = (ix & 0x1f)
            | (iy & 3) << 5
            | ((iy >> 2 ^ ix >> 6) & 1) << 7
            | (ix >> 5 & 1) << 8
            | ((ix >> 6 ^ iy >> 4 ^ block) & 1) << 9
            | ((ix >> 7 ^ iy >> 3) & 1) << 10
            | (iy >> 3) << 11;
        let r = inner | ((block & !3) | (bank & 3)) << 14;
        if r.wrapping_sub(self.offset) < self.size {
            Some(r)
        } else {
            None
        }
    }
}

/// The bound tiles: written by cellGcmSetTile (PPU thread), read by the FIFO walker and the
/// draw engine. A sequence lock: `seq` is odd while a writer changes the words, and a reader
/// that saw it change retries. `bound` has a bit per bound tile, so a client checks it alone
/// while nothing is bound.
struct Table {
    seq: AtomicU32,
    bound: AtomicU32,
    words: [[AtomicU32; 4]; TILE_COUNT],
    writer: Mutex<()>,
}

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU32 = AtomicU32::new(0);
#[allow(clippy::declare_interior_mutable_const)]
const ZERO_TILE: [AtomicU32; 4] = [ZERO; 4];

static TABLE: Table = Table {
    seq: AtomicU32::new(0),
    bound: AtomicU32::new(0),
    words: [ZERO_TILE; TILE_COUNT],
    writer: Mutex::new(()),
};

/// Tile `index` now covers `[offset, offset + size)` at `location` (`rsx_tiling_set`); a zero
/// size or pitch, or a location other than main memory, unbinds it.
pub fn set(index: u32, location: u32, offset: u32, size: u32, pitch: u32, bank: u32) {
    let Some(words) = TABLE.words.get(index as usize) else {
        return;
    };
    let t = if location == LOCATION_MAIN && size != 0 && pitch != 0 {
        Tile {
            offset,
            size,
            pitch,
            bank: bank & 3,
        }
    } else {
        Tile::default()
    };
    // A poisoned lock still serialises writers; the guarded data is the atomics.
    let _w = TABLE
        .writer
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let s = TABLE.seq.load(Ordering::Relaxed);
    TABLE.seq.store(s.wrapping_add(1), Ordering::Relaxed);
    // Orders the odd sequence before the words: a reader that sees a new word sees it odd or
    // changed.
    fence(Ordering::Release);
    for (w, v) in words.iter().zip([t.offset, t.size, t.pitch, t.bank]) {
        w.store(v, Ordering::Relaxed);
    }
    let bit = 1u32 << index;
    if t.size == 0 {
        TABLE.bound.fetch_and(!bit, Ordering::Relaxed);
    } else {
        TABLE.bound.fetch_or(bit, Ordering::Relaxed);
    }
    TABLE.seq.store(s.wrapping_add(2), Ordering::Release);
}

/// Whether any main-memory tile is bound (`rsx_tiling_active`): the one check a client pays
/// when none is.
#[inline]
#[must_use]
pub fn active() -> bool {
    TABLE.bound.load(Ordering::Acquire) != 0
}

/// Moves whenever a tile is bound or unbound.
#[inline]
#[must_use]
pub fn changes() -> u32 {
    TABLE.seq.load(Ordering::Acquire)
}

/// The bound tile that overlaps `[offset, offset + len)` at `location` and starts lowest
/// (`rsx_tiling_find`).
#[must_use]
pub fn find(location: u32, offset: u32, len: u32) -> Option<Tile> {
    if location != LOCATION_MAIN || len == 0 || !active() {
        return None;
    }
    let end = u64::from(offset) + u64::from(len);
    let mut spins = 0u32;
    loop {
        let s = TABLE.seq.load(Ordering::Acquire);
        if s & 1 == 0 {
            let mut best: Option<Tile> = None;
            let mut mask = TABLE.bound.load(Ordering::Relaxed);
            while mask != 0 {
                let i = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let [o, z, p, b] = &TABLE.words[i];
                let t = Tile {
                    offset: o.load(Ordering::Relaxed),
                    size: z.load(Ordering::Relaxed),
                    pitch: p.load(Ordering::Relaxed),
                    bank: b.load(Ordering::Relaxed),
                };
                if t.size == 0
                    || u64::from(t.offset) >= end
                    || u64::from(t.offset) + u64::from(t.size) <= u64::from(offset)
                {
                    continue;
                }
                if best.is_none_or(|b| t.offset < b.offset) {
                    best = Some(t);
                }
            }
            // Orders the word loads before the second sequence load.
            fence(Ordering::Acquire);
            if TABLE.seq.load(Ordering::Relaxed) == s {
                return best;
            }
        }
        spins += 1;
        if spins < 64 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

/// The guest bytes `(lo, span)` the RSX's view of `[offset, offset + len)` is made of
/// (`rsx_tiling_footprint`).
///
/// The range itself, widened over each tile it touches to whole
/// 64-row bands rounded out to the 64 KB bank groups the band's tiles are interleaved over. A
/// change detector that hashes those bytes sees every write that changes what the RSX reads.
/// The flag is false (and the range is itself) when no tile is touched.
#[must_use]
pub fn footprint(location: u32, offset: u32, len: u32) -> (bool, u32, u32) {
    let end = u64::from(offset) + u64::from(len);
    let (mut l, mut h, mut pos) = (u64::from(offset), end, u64::from(offset));
    let mut any = false;
    while pos < end {
        #[allow(clippy::cast_possible_truncation)] // pos < end <= 2^32 + 2^32, as the C
        let Some(t) = find(location, pos as u32, (end - pos) as u32) else {
            break;
        };
        let t_off = u64::from(t.offset);
        let t_end = t_off + u64::from(t.size);
        let band = 64 * u64::from(t.pitch);
        let a = pos.max(t_off);
        let b = end.min(t_end);
        // A 64-row band of tiles is stored over the 16 KB tiles' own span, each tile in one of
        // the four banks of its 64 KB group.
        let fl = (t_off + (a - t_off) / band * band) & !0xFFFF;
        let fh = (t_off + (b - t_off).div_ceil(band) * band + 0xFFFF) & !0xFFFF;
        l = l.min(fl.max(t_off));
        h = h.max(fh.min(t_end));
        any = true;
        pos = t_end;
    }
    #[allow(clippy::cast_possible_truncation)] // l <= offset, a u32
    (any, l as u32, u32::try_from(h - l).unwrap_or(u32::MAX))
}

/// Guest memory as an RSX client reaches it (`rsx_tiled_mem`).
pub trait Guest {
    /// The host bytes of `[offset, offset + len)` at `location`, or `None`. The copies ask for
    /// no more than one 1 MB IO page at a time.
    fn ptr(&mut self, location: u32, offset: u32, len: u32) -> Option<*mut u8>;

    /// Write `len` bytes from `src` to `dst` (a pointer [`Guest::ptr`] gave): a plain copy
    /// unless the client must tell others about the store.
    ///
    /// # Safety
    ///
    /// `dst` is `len` writable bytes from `ptr`, `src` `len` readable bytes, not overlapping.
    unsafe fn store(&mut self, dst: *mut u8, src: *const u8, len: usize) {
        // SAFETY: the caller's contract.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    }
}

/// Which way a copy goes, with the caller's linear buffer.
#[derive(Clone, Copy)]
enum Dir {
    Read(*mut u8),
    Write(*const u8),
}

impl Dir {
    /// Move `n` bytes between the linear buffer and guest bytes `p` (`None`: unreachable, a
    /// read zero-fills), then step the buffer past them. False when `p` is `None`.
    ///
    /// # Safety
    ///
    /// The buffer has `n` more bytes; `p`, when given, is `n` bytes of guest memory from
    /// [`Guest::ptr`] not overlapping it.
    #[inline]
    unsafe fn step<G: Guest>(&mut self, g: &mut G, p: Option<*mut u8>, n: usize) -> bool {
        // SAFETY: the caller's contract covers every access and the pointer steps.
        unsafe {
            match (self, p) {
                (Self::Read(d), None) => {
                    d.write_bytes(0, n);
                    *d = d.add(n);
                }
                (Self::Read(d), Some(p)) => {
                    std::ptr::copy_nonoverlapping(p, *d, n);
                    *d = d.add(n);
                }
                (Self::Write(s), None) => *s = s.add(n),
                (Self::Write(s), Some(p)) => {
                    g.store(p, *s, n);
                    *s = s.add(n);
                }
            }
        }
        p.is_some()
    }
}

/// `[pos, stop)` as the bytes lie, an IO page at a time.
///
/// # Safety
///
/// The linear buffer in `dir` has `stop - pos` bytes.
unsafe fn copy_linear<G: Guest>(
    g: &mut G,
    location: u32,
    mut pos: u64,
    stop: u64,
    dir: &mut Dir,
) -> bool {
    let mut all = true;
    while pos < stop {
        let page_end = (pos & !(PAGE - 1)) + PAGE;
        #[allow(clippy::cast_possible_truncation)] // at most one page
        let n = (stop.min(page_end) - pos) as u32;
        #[allow(clippy::cast_possible_truncation)] // a location offset
        let p = g.ptr(location, pos as u32, n);
        // SAFETY: `n` of the caller's bytes remain; `p` is `n` bytes from `ptr`.
        all &= unsafe { dir.step(g, p, n as usize) };
        pos += u64::from(n);
    }
    all
}

/// `[pos, stop)` inside tile `t`, 32 bytes at a time through its tiling. The host bytes of the
/// IO page the last run landed in are kept for the next.
///
/// # Safety
///
/// The linear buffer in `dir` has `stop - pos` bytes; `t.offset <= pos <= stop <= t`'s end.
unsafe fn copy_tiled<G: Guest>(
    g: &mut G,
    location: u32,
    t: &Tile,
    mut pos: u64,
    stop: u64,
    dir: &mut Dir,
) -> bool {
    static LOGS: AtomicU32 = AtomicU32::new(0);
    let Some(l) = t.layout().filter(|l| l.at(t.offset, 0, 0).is_some()) else {
        if LOGS.fetch_add(1, Ordering::Relaxed) < 4 {
            eprintln!(
                "[rsx tiling] tile 0x{:X}+0x{:X} pitch {} has no tiling; read as linear",
                t.offset, t.size, t.pitch
            );
        }
        // SAFETY: the caller's contract.
        return unsafe { copy_linear(g, location, pos, stop, dir) };
    };
    let t_end = u64::from(t.offset) + u64::from(t.size);
    let (mut page, mut page_lo) = (u64::MAX, 0u64);
    let mut host: Option<*mut u8> = None;
    let mut all = true;
    #[allow(clippy::cast_possible_truncation)] // pos is a location offset inside the tile
    let rel = (pos as u32).wrapping_sub(t.offset);
    let (mut x, mut y) = (rel % l.pitch, rel / l.pitch);
    while pos < stop {
        let run = (32 - (pos & 31)).min(stop - pos);
        #[allow(clippy::cast_possible_truncation)]
        let a = l.at(pos as u32, x, y);
        if let Some(a) = a
            && u64::from(a & !(PAGE32 - 1)) != page
        {
            page = u64::from(a & !(PAGE32 - 1));
            page_lo = page.max(u64::from(t.offset));
            let page_hi = (page + PAGE).min(t_end);
            #[allow(clippy::cast_possible_truncation)]
            {
                host = g.ptr(location, page_lo as u32, (page_hi - page_lo) as u32);
            }
        }
        // SAFETY: `a` lies in [page_lo, page_hi) of the page `host` covers, and its 32-byte
        // run does not cross out of it (bits 0-4 carry over and pages are 1 MB aligned).
        #[allow(clippy::cast_possible_truncation)]
        let p = match (a, host) {
            (Some(a), Some(h)) => Some(unsafe { h.add((u64::from(a) - page_lo) as usize) }),
            _ => None,
        };
        // SAFETY: `run` of the caller's bytes remain; `p` is `run` bytes inside `host`.
        #[allow(clippy::cast_possible_truncation)]
        {
            all &= unsafe { dir.step(g, p, run as usize) };
            x += run as u32;
        }
        if x >= l.pitch {
            x -= l.pitch;
            y += 1;
        }
        pos += run;
    }
    all
}

/// # Safety
///
/// The linear buffer in `dir` has `len` bytes.
unsafe fn copy<G: Guest>(g: &mut G, location: u32, offset: u32, len: u32, mut dir: Dir) -> bool {
    let end = u64::from(offset) + u64::from(len);
    let mut pos = u64::from(offset);
    let mut all = true;
    // SAFETY (all three calls): each covers the next part of `[offset, end)`, and the buffer
    // steps with them.
    while pos < end {
        #[allow(clippy::cast_possible_truncation)]
        let Some(t) = find(location, pos as u32, (end - pos) as u32) else {
            all &= unsafe { copy_linear(g, location, pos, end, &mut dir) };
            break;
        };
        let t_off = u64::from(t.offset);
        if t_off > pos {
            all &= unsafe { copy_linear(g, location, pos, t_off, &mut dir) };
            pos = t_off;
        }
        let stop = end.min(t_off + u64::from(t.size));
        all &= unsafe { copy_tiled(g, location, &t, pos, stop, &mut dir) };
        pos = stop;
    }
    all
}

/// Copy `[offset, offset + dst.len())` at `location` as the RSX sees it into `dst`
/// (`rsx_tiled_read`).
///
/// Through the tiling where a bound tile covers it, as the bytes lie
/// elsewhere. What guest memory does not back reads as zero, and the result is then false.
pub fn read<G: Guest>(g: &mut G, location: u32, offset: u32, dst: &mut [u8]) -> bool {
    let len = u32::try_from(dst.len()).unwrap_or(u32::MAX);
    // SAFETY: `dst` has at least `len` bytes.
    unsafe { copy(g, location, offset, len, Dir::Read(dst.as_mut_ptr())) }
}

/// Copy `src` into `[offset, offset + src.len())` at `location` as the RSX sees it
/// (`rsx_tiled_write`). Bytes guest memory does not back are skipped, and the result is then
/// false.
pub fn write<G: Guest>(g: &mut G, location: u32, offset: u32, src: &[u8]) -> bool {
    let len = u32::try_from(src.len()).unwrap_or(u32::MAX);
    // SAFETY: `src` has at least `len` bytes.
    unsafe { copy(g, location, offset, len, Dir::Write(src.as_ptr())) }
}
