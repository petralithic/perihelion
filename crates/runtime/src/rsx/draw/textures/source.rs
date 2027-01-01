//! A texture's bytes in guest memory.
//!
//! They are read in two ways. As they are stored, for the hash: it is the key texture packs find
//! their images by, so its value may not change. In the order the RSX sees them, for the decode.
//! The two differ under a tile.

use crate::rsx::draw::geometry::guest::{Host, pieces, together};
use crate::rsx::draw::geometry::streams::{Range, mix};
use crate::rsx::draw::hash;
use crate::rsx::tiling::LOCATION_MAIN;

/// Where a texture's bytes lie. While `Host::arrangement` stands still so does this, and while
/// this is the same, bytes that were not written are the same bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    /// All the bytes it is stored in: a write to any of them may change it.
    pub stored: Range,
    /// A name of the tiles over it, 0 for none. Under other tiles the same stored bytes are
    /// another picture.
    pub tiles: u64,
    /// A name of the host's addresses of them.
    at: u64,
}

impl Place {
    #[must_use]
    pub fn of<H: Host>(host: &H, r: Range) -> Self {
        let (stored, tiles) = host.stored(r);
        let start = |x| host.ptr(x).map_or(0, |p| p as u64);
        let at = if stored.location == LOCATION_MAIN {
            pieces(stored).fold(0, |h, x| mix(h, start(x), 0))
        } else {
            start(stored)
        };
        Self { stored, tiles, at }
    }

    /// A name of how the picture is made of the stored bytes, 0 when it is they in order. Under a
    /// tile a page that is not mapped reads as zero, which the hash of the bytes does not tell.
    #[must_use]
    pub fn reading(&self) -> u64 {
        if self.tiles == 0 {
            0
        } else {
            mix(self.tiles, self.at, 0) | 1
        }
    }
}

/// Whether to read straight on from the start of `r`, at `p`. So it is too when some IO page of it
/// is not mapped: the declared size of a texture may reach past what the game mapped, and packs
/// know such a texture by the bytes that follow in memory.
fn in_one<H: Host>(host: &H, r: Range, p: *const u8) -> bool {
    together(host, r, p) || pieces(r).any(|x| host.ptr(x).is_none())
}

/// The bytes of `r` as they are stored, gathered in `room` when they lie apart. None when they
/// are not mapped.
pub fn stored<'a, H: Host>(host: &H, r: Range, room: &'a mut Vec<u8>) -> Option<&'a [u8]> {
    if !r.sound() {
        return None;
    }
    let p = host.ptr(r)?;
    if in_one(host, r, p) {
        // SAFETY: the host maps `r.len` bytes at `p`.
        return Some(unsafe { std::slice::from_raw_parts(p, r.len as usize) });
    }
    room.clear();
    room.reserve(r.len as usize);
    for x in pieces(r) {
        let p = host.ptr(x)?;
        // SAFETY: the host maps `x.len` bytes at `p`.
        room.extend_from_slice(unsafe { std::slice::from_raw_parts(p, x.len as usize) });
    }
    Some(room)
}

/// The bytes of `r` in the RSX's order.
pub fn ordered<'a, H: Host>(host: &H, r: Range, room: &'a mut Vec<u8>) -> Option<&'a [u8]> {
    if !r.sound() {
        return None;
    }
    if !host.tiled(r) {
        return stored(host, r, room);
    }
    host.ptr(r)?;
    room.clear();
    room.resize(r.len as usize, 0);
    host.detile(r, room);
    Some(room)
}

/// The key of a texture: the hash of the bytes it is stored in. None when they are not mapped.
pub fn key<H: Host>(host: &H, place: &Place, room: &mut Vec<u8>) -> Option<u64> {
    stored(host, place.stored, room).map(|b| hash::content(b, hash::TEXTURE_SEED))
}

/// Whether the write watch has seen no write to the texture since `epoch`.
#[must_use]
pub fn unwritten<H: Host>(host: &H, place: &Place, epoch: u32) -> bool {
    let r = place.stored;
    let clean = |p, len| !host.written_since(p, len, epoch);
    host.ptr(r).is_some_and(|p| {
        if in_one(host, r, p) {
            clean(p, r.len)
        } else {
            pieces(r).all(|x| host.ptr(x).is_some_and(|p| clean(p, x.len)))
        }
    })
}

/// The key the C had for a texture across mapped IO pages that lie apart: the hash of what follows
/// its first page in the host's memory. Packs dumped then know the texture by it. None for any
/// other texture, whose key is the same.
///
/// What follows may be another texture, so this key can change while the texture does not. It
/// still finds what the C found.
pub fn old_key<H: Host>(host: &H, place: &Place) -> Option<u64> {
    let r = place.stored;
    if !r.sound() {
        return None;
    }
    let p = host.ptr(r).filter(|&p| !in_one(host, r, p))?;
    // SAFETY: the host maps `r.len` bytes at `p`.
    let bytes = unsafe { std::slice::from_raw_parts(p, r.len as usize) };
    Some(hash::content(bytes, hash::TEXTURE_SEED))
}
