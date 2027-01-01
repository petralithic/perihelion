//! Guest memory as a draw reads it, and what the write watch knows about it.

use std::cell::{Cell, RefCell};
use std::ffi::c_void;

use super::streams::{Range, mix};
use crate::rsx::draw::hash;
use crate::rsx::gcm;
use crate::rsx::tiling::{self, Guest, ffi::TiledMem};
use crate::rsx::vertex_fetch::Plan;
use crate::rsx::writewatch;

/// What the geometry asks of the world outside.
pub trait Host {
    /// Where the range starts in the host's memory, or None when it is not mapped there or does
    /// not fit.
    fn ptr(&self, r: Range) -> Option<*const u8>;
    /// Whether a tile covers part of it, so that its bytes do not lie in order.
    fn tiled(&self, r: Range) -> bool;
    /// The range in order through the tiling, zero where nothing is mapped.
    fn detile(&self, r: Range, out: &mut [u8]);
    /// The bytes the range is stored in, more than its own under a tile, and a name of the tiles
    /// over it, 0 for none.
    fn stored(&self, r: Range) -> (Range, u64) {
        if !self.tiled(r) {
            return (r, 0);
        }
        let end = u64::from(r.offset) + u64::from(r.len);
        let (mut at, mut name) = (u64::from(r.offset), 1);
        while at < end {
            // Both below `end`, which is at most 4 GB.
            let Some(t) = tiling::find(r.location, at as u32, (end - at) as u32) else {
                break;
            };
            name = mix(name, u64::from(t.offset), u64::from(t.size));
            name = mix(name, u64::from(t.pitch), u64::from(t.bank));
            at = u64::from(t.offset) + u64::from(t.size);
        }
        let (_, offset, len) = tiling::footprint(r.location, r.offset, r.len);
        (Range { offset, len, ..r }, name | 1)
    }
    /// Moves whenever pages are mapped or unmapped or a tile is bound: until then, what lay in
    /// order at an address still does.
    fn arrangement(&self) -> u32;
    /// The write watch's epoch, None without a watch. Writes are seen when it moves.
    fn epoch(&self) -> Option<u32>;
    /// Whether the `len` bytes at `p` may have been written since `epoch`.
    fn written_since(&self, p: *const u8, len: u32, epoch: u32) -> bool;
}

/// The running game's memory.
pub struct Live<'a>(pub &'a TiledMem);

impl Host for Live<'_> {
    #[inline]
    fn ptr(&self, r: Range) -> Option<*const u8> {
        let mut mem = self.0;
        mem.ptr(r.location, r.offset, r.len)
            .map(<*mut u8>::cast_const)
    }

    #[inline]
    fn tiled(&self, r: Range) -> bool {
        tiling::active() && tiling::find(r.location, r.offset, r.len).is_some()
    }

    fn detile(&self, r: Range, out: &mut [u8]) {
        let mut mem = self.0;
        tiling::read(&mut mem, r.location, r.offset, out);
    }

    #[inline]
    fn arrangement(&self) -> u32 {
        // Each only counts up, so the sum moves when either does.
        gcm::io_map_changes().wrapping_add(tiling::changes())
    }

    #[inline]
    fn epoch(&self) -> Option<u32> {
        (writewatch::rsx_ww_on() != 0).then(writewatch::rsx_ww_epoch)
    }

    #[inline]
    fn written_since(&self, p: *const u8, len: u32, epoch: u32) -> bool {
        writewatch::rsx_ww_written_since(p.cast(), len, epoch) != 0
    }
}

/// The RSX maps main memory a megabyte at a time.
const IO_PAGE: u32 = 1 << 20;

/// `r` cut where IO pages meet.
pub fn pieces(r: Range) -> impl Iterator<Item = Range> {
    let end = u64::from(r.offset) + u64::from(r.len);
    let mut at = u64::from(r.offset);
    std::iter::from_fn(move || {
        (at < end).then(|| {
            let next = ((at / u64::from(IO_PAGE) + 1) * u64::from(IO_PAGE)).min(end);
            // Below `end`, which is at most 4 GB.
            let piece = Range {
                offset: at as u32,
                len: (next - at) as u32,
                ..r
            };
            at = next;
            piece
        })
    })
}

/// Whether `r`, found at `p`, lies there in one piece. Pages of main memory that touch for the
/// RSX need not touch in memory.
#[inline]
pub fn together<H: Host>(host: &H, r: Range, p: *const u8) -> bool {
    r.location != tiling::LOCATION_MAIN
        || r.offset / IO_PAGE == r.offset.saturating_add(r.len - 1) / IO_PAGE
        || pieces(r).all(|x| host.ptr(x) == Some(p.wrapping_add((x.offset - r.offset) as usize)))
}

/// The host's copy of a range, or None when it is not there in order in one piece.
#[inline]
pub fn in_place<H: Host>(host: &H, r: Range) -> Option<*const u8> {
    host.ptr(r)
        .filter(|&p| !host.tiled(r) && together(host, r, p))
}

/// The addresses of `ranges` as one hash; None when they do not all lie in order. A page of
/// main memory can get another megabyte behind it, which the write watch may have seen no write
/// to since.
pub fn place<H: Host>(host: &H, ranges: impl IntoIterator<Item = Range>) -> Option<u64> {
    let mut all = ranges.into_iter();
    all.try_fold(0, |h, r| Some(mix(h, in_place(host, r)? as u64, 0)))
}

/// The bytes of `ranges` as one hash, never 0; None when they do not all lie in order.
pub fn content<H: Host>(host: &H, ranges: impl IntoIterator<Item = Range>) -> Option<u64> {
    let mut h = 0x7662_6C6B;
    for r in ranges {
        let p = in_place(host, r)?;
        // SAFETY: the host maps `r.len` bytes at `p`.
        let bytes = unsafe { std::slice::from_raw_parts(p, r.len as usize) };
        h = hash::content(
            bytes,
            h ^ (u64::from(r.location) << 32 | u64::from(r.offset)),
        );
    }
    Some(h | 1)
}

/// Whether the write watch has seen no write to `ranges`, which lie in order, since `epoch`.
#[inline]
pub fn unwritten<H: Host>(host: &H, ranges: impl IntoIterator<Item = Range>, epoch: u32) -> bool {
    ranges.into_iter().all(|r| {
        host.ptr(r)
            .is_some_and(|p| !host.written_since(p, r.len, epoch))
    })
}

/// Copies of what a draw could not read in place: a fetch plan points into them, so a copy stays
/// where it is until the next draw. Their room is reused.
#[derive(Default)]
pub struct Copies {
    /// Each filled up to its capacity at most, never past it.
    chunks: Vec<Vec<u8>>,
}

const CHUNK: usize = 1 << 20;

impl Copies {
    /// `len` zero bytes.
    fn take(&mut self, len: usize) -> &mut [u8] {
        let room = |c: &Vec<u8>| c.capacity() - c.len() >= len;
        let i = self.chunks.iter().position(room).unwrap_or_else(|| {
            self.chunks.push(Vec::with_capacity(len.max(CHUNK)));
            self.chunks.len() - 1
        });
        let c = &mut self.chunks[i];
        let at = c.len();
        c.resize(at + len, 0);
        &mut c[at..]
    }
}

/// The guest memory of one draw.
pub struct Memory<'a, H> {
    host: &'a H,
    copies: RefCell<&'a mut Copies>,
    copied: Cell<bool>,
}

impl<'a, H: Host> Memory<'a, H> {
    pub fn new(host: &'a H, copies: &'a mut Copies) -> Self {
        for c in &mut copies.chunks {
            c.clear();
        }
        Self {
            host,
            copies: RefCell::new(copies),
            copied: Cell::new(false),
        }
    }

    pub const fn host(&self) -> &'a H {
        self.host
    }

    /// Whether something had to be copied: its bytes do not lie in guest memory as they were
    /// read, so nothing may be kept for them.
    pub const fn copied(&self) -> bool {
        self.copied.get()
    }

    /// The range as the RSX reads it, good while the copies are. None when some of it is not
    /// mapped (under a tile only its start must be; the rest reads as zero).
    pub fn fetch(&self, r: Range) -> Option<*const u8> {
        let p = self.host.ptr(r)?;
        let tiled = self.host.tiled(r);
        if !tiled && together(self.host, r, p) {
            return Some(p);
        }
        let mut copies = self.copies.borrow_mut();
        let out = copies.take(r.len as usize);
        self.copied.set(true);
        if tiled {
            self.host.detile(r, out);
        } else {
            for x in pieces(r) {
                let src = self.host.ptr(x)?;
                let at = (x.offset - r.offset) as usize;
                let dst = &mut out[at..at + x.len as usize];
                // SAFETY: the host maps `x.len` bytes at `src`; `dst` is as long and ours.
                unsafe { std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len()) };
            }
        }
        Some(out.as_ptr())
    }

    /// Makes `plan` read through this memory. `self` must stay where it is while it does.
    pub const fn attach(&self, plan: &mut Plan) {
        plan.guest_ptr = Some(fetch::<H>);
        plan.guest_user = std::ptr::from_ref(self).cast_mut().cast();
    }
}

/// [`Memory::fetch`] for a fetch plan.
unsafe extern "C" fn fetch<H: Host>(
    user: *mut c_void,
    location: u32,
    offset: u32,
    len: u32,
) -> *const u8 {
    // SAFETY: `attach` set `user` to a live `Memory<H>`.
    let mem = unsafe { &*user.cast::<Memory<'_, H>>() };
    let r = Range {
        location,
        offset,
        len,
    };
    r.sound()
        .then(|| mem.fetch(r))
        .flatten()
        .unwrap_or(std::ptr::null())
}
