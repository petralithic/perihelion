//! Colour targets and guest memory kept in step.
//!
//! The RSX has one copy of a target's pixels, its memory. Here the GPU has another, which is
//! the newer one after a draw. [`store`] and [`store_rect`] put it into guest memory before
//! something reads that, and [`load_rect`] takes what a 2D transfer wrote there. [`written`]
//! says when the game's bytes are the newer ones.
//!
//! Every access goes through [`tiling`], which knows where the RSX keeps a byte of a tiled
//! region, and asks for an IO page of main memory at a time: two pages next to each other in
//! the RSX's view need not be so in the game's.

use crate::rsx::be_proxy::backend::{Backend, Enum};
use crate::rsx::texture::layout::{log2_ceil, swizzle_offset};
use crate::rsx::tiling::{self, Guest};

/// `RSX_BE_FMT_R8G8B8A8`.
pub const BE_RGBA8: Enum = 3;
/// `RSX_BE_FMT_R16G16B16A16F`.
pub const BE_FP16: Enum = 10;
/// `RSX_BE_FLUSH_GUEST_REFERENCE`.
const FLUSH_GUEST_REFERENCE: u32 = 1;
/// `SURFACE_FORMAT`'s type of a swizzled surface.
pub(super) const SWIZZLED: u32 = 2;
/// No target is larger; a span past it is a register that holds something else.
const MAX_SPAN: u64 = 64 << 20;
/// Main memory is mapped for the RSX in pages of this size.
const IO_PAGE: u64 = 1 << 20;

/// Guest memory with its write watch.
pub trait Memory: Guest {
    /// The watch's granularity, a power of two.
    fn page_size(&self) -> usize;
    /// Whether the game has written these whole pages since `epoch`. False without a watch, or
    /// for pages it does not cover.
    fn written_since(&self, p: *const u8, len: u32, epoch: u32) -> bool;
    /// Around a write of the engine's own, which must not pass for the game's: every target on
    /// those pages would read as overwritten.
    fn own_write(&mut self, p: *mut u8, len: u32, begin: bool);
}

/// A colour target as guest memory sees it (`rsx_target_image`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Image {
    pub handle: u32,
    pub location: u32,
    pub offset: u32,
    pub w: u32,
    pub h: u32,
    /// Bytes a row, 0 for rows without a gap.
    pub pitch: u32,
    /// The host format, `rsx_be_format`.
    pub format: Enum,
    /// `SURFACE_FORMAT`'s colour field when last drawn into. 0 for a target only copies made.
    pub rsx_format: u32,
    /// `SURFACE_FORMAT`'s type then.
    pub raster: u32,
    /// The rows the GPU has written: all, none, or for a copy's target those copied.
    pub rows: u32,
    /// The write watch's epoch at the GPU's last write, or 0.
    pub ww_epoch: u32,
}

/// How a pixel lies in guest memory, against the host's R,G,B,A.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pixel {
    /// The host's order already (`TEX_RGBA`).
    Rgba,
    Argb,
    Abgr,
    /// Big-endian halves, R first.
    Fp16,
}

impl Pixel {
    const fn bytes(self) -> u32 {
        match self {
            Self::Rgba | Self::Argb | Self::Abgr => 4,
            Self::Fp16 => 8,
        }
    }

    /// Host pixels to guest pixels, in place. Whole words, so that the loops vectorise
    /// (upstream 6da059d8: a byte at a time this was a quarter of the walker's time in one
    /// title's boot).
    fn to_guest(self, px: &mut [u8]) {
        match self {
            Self::Rgba => {}
            Self::Argb => words(px, |[r, g, b, a]| [a, r, g, b]),
            Self::Abgr => words(px, |[r, g, b, a]| [a, b, g, r]),
            Self::Fp16 => words(px, |[a, b]| [b, a]),
        }
    }

    fn to_host(self, px: &mut [u8]) {
        match self {
            Self::Argb => words(px, |[a, r, g, b]| [r, g, b, a]),
            // Their own inverses.
            Self::Rgba | Self::Abgr | Self::Fp16 => self.to_guest(px),
        }
    }
}

#[inline]
fn words<const N: usize>(px: &mut [u8], f: impl Fn([u8; N]) -> [u8; N]) {
    for w in px.as_chunks_mut::<N>().0 {
        *w = f(*w);
    }
}

/// What a call of [`store_rect`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stored {
    /// Guest memory has the newer bytes, or could not be given the target's.
    Nothing,
    Part,
    /// The whole target.
    All,
}

impl Image {
    /// None for a target whose bytes this does not know.
    fn pixel(&self, argb_as_rgba: bool) -> Option<Pixel> {
        match (self.format, self.rsx_format) {
            // X8R8G8B8 twice, A8R8G8B8, and what a copy of 32-bit pixels made.
            (BE_RGBA8, 0 | 4 | 5 | 8) if argb_as_rgba => Some(Pixel::Rgba),
            (BE_RGBA8, 0 | 4 | 5 | 8) => Some(Pixel::Argb),
            // X8B8G8R8 twice, A8B8G8R8.
            (BE_RGBA8, 14..=16) => Some(Pixel::Abgr),
            (BE_FP16, _) => Some(Pixel::Fp16),
            _ => None,
        }
    }

    const fn swizzled(&self) -> bool {
        self.raster == SWIZZLED
    }

    const fn row_bytes(&self, pixel: Pixel) -> u32 {
        if self.swizzled() || self.pitch == 0 {
            self.w.wrapping_mul(pixel.bytes())
        } else {
            self.pitch
        }
    }

    /// The guest bytes [`store`] writes, or 0 for a target it cannot store: only one of 32-bit
    /// pixels, drawn into, and a swizzled one only with sides that are powers of two.
    #[must_use]
    pub fn span(&self) -> u32 {
        let known = self.format == BE_RGBA8 && self.rsx_format != 0;
        let pitch = match self.pixel(false) {
            Some(p) if known => self.row_bytes(p),
            _ => return 0,
        };
        if self.swizzled() && !(self.w.is_power_of_two() && self.h.is_power_of_two()) {
            return 0;
        }
        let span = u64::from(pitch) * u64::from(self.h);
        if u64::from(pitch) < u64::from(self.w) * 4 || span > MAX_SPAN {
            return 0;
        }
        #[allow(clippy::cast_possible_truncation)] // at most MAX_SPAN
        let span = span as u32;
        span
    }

    /// Whether the game has written rows `[y, y + h)` since the GPU did: guest memory has the
    /// newer bytes there, and the GPU's would destroy them. Always false for a swizzled target,
    /// whose rows are all over its memory.
    pub fn rows_written(&self, mem: &mut impl Memory, y: u32, h: u32) -> bool {
        if self.swizzled() || self.ww_epoch == 0 || y >= self.h {
            return false;
        }
        let pitch = if self.pitch == 0 {
            self.w.wrapping_mul(4)
        } else {
            self.pitch
        };
        let len = u64::from(pitch) * u64::from(h.min(self.h - y));
        let first = u64::from(self.offset) + u64::from(pitch) * u64::from(y);
        match (u32::try_from(first), u32::try_from(len)) {
            (Ok(first), Ok(len)) if u64::from(len) <= MAX_SPAN => {
                written(mem, self.location, first, len, self.ww_epoch)
            }
            _ => false,
        }
    }
}

/// `[offset, offset + len)` in pieces that lie in one piece in the host's memory.
pub(super) fn pieces(location: u32, offset: u32, len: u32) -> impl Iterator<Item = (u32, u32)> {
    let end = u64::from(offset) + u64::from(len);
    let mut at = u64::from(offset);
    std::iter::from_fn(move || {
        let stop = if location == tiling::LOCATION_MAIN {
            end.min((at & !(IO_PAGE - 1)) + IO_PAGE)
        } else {
            end
        };
        #[allow(clippy::cast_possible_truncation)] // below `end`, `len` in all
        let piece =
            (at < stop && at <= u64::from(u32::MAX)).then(|| (at as u32, (stop - at) as u32));
        at = stop;
        piece
    })
}

/// Whether the game has written guest memory in `[offset, offset + len)` since `epoch`.
///
/// Only whole pages count, as the watch is by page: a target that does not start or end on one
/// shares its first and last page with other data, and the game writing that made small targets
/// read as overwritten (they flickered). A range without a whole page cannot be told apart, and
/// the GPU's pixels stand.
pub fn written(mem: &mut impl Memory, location: u32, offset: u32, len: u32, epoch: u32) -> bool {
    let page = mem.page_size() - 1;
    pieces(location, offset, len).any(|(at, n)| {
        let Some(p) = mem.ptr(location, at, n) else {
            return false;
        };
        let skip = p.addr().wrapping_neg() & page;
        let whole = (n as usize).saturating_sub(skip) & !page;
        #[allow(clippy::cast_possible_truncation)] // at most `n`
        let whole = whole as u32;
        whole != 0 && mem.written_since(p.wrapping_add(skip), whole, epoch)
    })
}

/// Runs `f` with the guest bytes the RSX's `[offset, offset + len)` is made of marked as the
/// engine's own write.
fn own_write<M: Memory>(mem: &mut M, location: u32, offset: u32, len: u32, f: impl FnOnce(&mut M)) {
    let (_, lo, len) = tiling::footprint(location, offset, len);
    let mark = |mem: &mut M, begin| {
        for (at, n) in pieces(location, lo, len) {
            if let Some(p) = mem.ptr(location, at, n) {
                mem.own_write(p, n, begin);
            }
        }
    };
    mark(mem, true);
    f(mem);
    mark(mem, false);
}

/// Reads `w` x `h` pixels at `x`, `y` of the target into the `h` rows that `px` is.
fn read_back(be: &Backend, image: &Image, [x, y, w, h]: [u32; 4], px: &mut [u8]) -> bool {
    let Ok(row) = u32::try_from(px.len() / h as usize) else {
        return false;
    };
    be.readback.is_some_and(|f| {
        // SAFETY: `px` has `h` rows of `row` bytes.
        unsafe {
            f(
                be.user,
                image.handle,
                x,
                y,
                w,
                h,
                px.as_mut_ptr().cast(),
                row,
            ) == 0
        }
    })
}

/// `n` bytes of the kept buffer. What they hold is left over from another call.
pub(super) fn room(buffer: &mut Vec<u8>, n: usize) -> &mut [u8] {
    if buffer.len() < n {
        buffer.resize(n, 0);
    }
    &mut buffer[..n]
}

/// Puts the whole target into guest memory. False when that cannot be, and nothing is written
/// then: its format or layout is not known ([`Image::span`]), part of its memory is not mapped,
/// or the GPU did not give the pixels.
pub fn store(
    be: &Backend,
    mem: &mut impl Memory,
    image: &Image,
    argb_as_rgba: bool,
    buffer: &mut Vec<u8>,
) -> bool {
    let span = image.span();
    let Some(pixel) = image.pixel(argb_as_rgba).filter(|_| span != 0) else {
        return false;
    };
    let location = image.location;
    if !pieces(location, image.offset, span).all(|(at, n)| mem.ptr(location, at, n).is_some()) {
        return false;
    }
    let row = image.w * 4;
    let bytes = row as usize * image.h as usize;
    let (px, morton) =
        room(buffer, if image.swizzled() { 2 * bytes } else { bytes }).split_at_mut(bytes);
    if !read_back(be, image, [0, 0, image.w, image.h], px) {
        return false;
    }
    pixel.to_guest(px);
    own_write(mem, location, image.offset, span, |mem| {
        if image.swizzled() {
            swizzle(image.w, image.h, px, morton);
            tiling::write(mem, location, image.offset, morton);
        } else {
            let pitch = image.row_bytes(pixel);
            store_rows(
                mem,
                location,
                image.offset,
                pitch,
                px.chunks_exact(row as usize),
            );
        }
    });
    true
}

/// 32-bit pixels, row after row, into Morton order.
fn swizzle(w: u32, h: u32, rows: &[u8], morton: &mut [u8]) {
    let (l2w, l2h) = (log2_ceil(w), log2_ceil(h));
    let morton = morton.as_chunks_mut::<4>().0;
    // The bits of a pixel's place that count x, then those that count y.
    let across = swizzle_offset(w - 1, 0, l2w, l2h);
    for (row, y) in rows.chunks_exact(w as usize * 4).zip(0..) {
        let first = swizzle_offset(0, y, l2w, l2h);
        let mut x = 0u32;
        for px in row.as_chunks::<4>().0 {
            morton[(first | x) as usize] = *px;
            // Counts up in those bits alone.
            x = x.wrapping_sub(across) & across;
        }
    }
}

fn store_rows<'a>(
    mem: &mut impl Memory,
    location: u32,
    offset: u32,
    pitch: u32,
    rows: impl Iterator<Item = &'a [u8]>,
) {
    for (row, y) in rows.zip(0u32..) {
        tiling::write(
            mem,
            location,
            offset.wrapping_add(y.wrapping_mul(pitch)),
            row,
        );
    }
}

/// The part of a target that `h` rows of `w` bytes at `offset` are.
struct Rect {
    /// The first byte's place in its row, and its row.
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

impl Rect {
    /// None where the target has no pixels. `offset` is not below the target's.
    fn of(image: &Image, pixel: Pixel, offset: u32, bytes: u32, h: u32, rows: u32) -> Option<Self> {
        let pitch = image.row_bytes(pixel);
        let at = offset.checked_sub(image.offset)?;
        let (x, y) = (at.checked_rem(pitch)?, at / pitch);
        let w = bytes.min((image.w * pixel.bytes()).checked_sub(x)?);
        let h = h.min(rows.min(image.h).checked_sub(y)?);
        (w != 0 && h != 0).then_some(Self { x, y, w, h })
    }
}

/// Puts the pixels into guest memory that `h` rows of `w` 32-bit words at `offset` are, before a
/// 2D transfer reads them. The rows are the target's own pitch apart.
///
/// Exactly those bytes are written: the transfer counts 32-bit words, and an FP16 pixel is two.
/// Rows past what the GPU wrote, or that the game has written since, are left alone. A swizzled
/// target is stored whole, as the bytes of a row are pixels from all over it.
#[allow(clippy::too_many_arguments)]
pub fn store_rect(
    be: &Backend,
    mem: &mut impl Memory,
    image: &Image,
    offset: u32,
    w: u32,
    h: u32,
    argb_as_rgba: bool,
    buffer: &mut Vec<u8>,
) -> Stored {
    if image.swizzled() {
        let stored = image.rows != 0 && store(be, mem, image, argb_as_rgba, buffer);
        return if stored { Stored::All } else { Stored::Nothing };
    }
    let Some(pixel) = image.pixel(argb_as_rgba) else {
        return Stored::Nothing;
    };
    let Some(r) = Rect::of(image, pixel, offset, w.saturating_mul(4), h, image.rows) else {
        return Stored::Nothing;
    };
    if image.rows_written(mem, r.y, r.h) {
        return Stored::Nothing;
    }
    // Every pixel those bytes touch.
    let size = pixel.bytes();
    let (first, skip) = (r.x / size, (r.x % size) as usize);
    let n = (r.x + r.w).div_ceil(size) - first;
    let row = n * size;
    let px = room(buffer, row as usize * r.h as usize);
    if let Some(submit) = be.submit_and_wait {
        // SAFETY: the backend's own function.
        unsafe { submit(be.user, FLUSH_GUEST_REFERENCE) };
    }
    if !read_back(be, image, [first, r.y, n, r.h], px) {
        return Stored::Nothing;
    }
    pixel.to_guest(px);
    let pitch = image.row_bytes(pixel);
    let span = u64::from(pitch) * u64::from(r.h - 1) + u64::from(r.w);
    let span = u32::try_from(span).unwrap_or(u32::MAX);
    own_write(mem, image.location, offset, span, |mem| {
        let rows = px
            .chunks_exact(row as usize)
            .map(|px| &px[skip..][..r.w as usize]);
        store_rows(mem, image.location, offset, pitch, rows);
    });
    let whole = r.x == 0 && r.y == 0 && r.w == image.w * size && r.h == image.h;
    if whole { Stored::All } else { Stored::Part }
}

/// Gives the target the `h` rows of `w` pixels at `offset` that a 2D transfer wrote. Only one of
/// 32-bit pixels in rows takes them.
#[allow(clippy::too_many_arguments)]
pub fn load_rect(
    be: &Backend,
    mem: &mut impl Memory,
    image: &Image,
    offset: u32,
    w: u32,
    h: u32,
    argb_as_rgba: bool,
    buffer: &mut Vec<u8>,
) {
    let (Some(write), Some(pixel)) = (be.color_target_write, image.pixel(argb_as_rgba)) else {
        return;
    };
    if image.swizzled() || pixel == Pixel::Fp16 {
        return;
    }
    let Some(r) = Rect::of(image, pixel, offset, w.saturating_mul(4), h, image.h) else {
        return;
    };
    // Whole pixels, whatever the offset.
    let (x, n) = (r.x / 4, (r.w / 4).min(image.w - r.x / 4));
    if n == 0 {
        return;
    }
    let row = n * 4;
    let px = room(buffer, row as usize * r.h as usize);
    for (px, y) in px.chunks_exact_mut(row as usize).zip(0u32..) {
        let at = offset.wrapping_add(y.wrapping_mul(image.row_bytes(pixel)));
        if !tiling::read(mem, image.location, at, px) {
            return;
        }
    }
    pixel.to_host(px);
    // SAFETY: `px` has `r.h` rows of `row` bytes.
    unsafe {
        write(
            be.user,
            image.handle,
            x,
            r.y,
            n,
            r.h,
            px.as_ptr().cast(),
            row,
        )
    };
}

/// The `h` rows of `w` 32-bit words, `pitch` bytes apart, that a 2D transfer wrote.
#[derive(Clone, Copy, Debug)]
pub struct Rows {
    pub offset: u32,
    pub pitch: u32,
    pub w: u32,
    pub h: u32,
}

/// [`load_rect`] for a swizzled target. The bytes of a row are pixels from all over it, so the whole
/// target is written: from guest memory, or where the GPU has `newer` pixels, those with the
/// transfer's bytes put in.
pub fn load_swizzled(
    be: &Backend,
    mem: &mut impl Memory,
    image: &Image,
    rows: &Rows,
    newer: bool,
    argb_as_rgba: bool,
    buffer: &mut Vec<u8>,
) {
    let span = image.span() as usize;
    let (Some(write), Some(pixel)) = (be.color_target_write, image.pixel(argb_as_rgba)) else {
        return;
    };
    if !image.swizzled() || span == 0 {
        return;
    }
    let (px, morton) = room(buffer, 2 * span).split_at_mut(span);
    if newer && image.rows != 0 {
        if !read_back(be, image, [0, 0, image.w, image.h], px) {
            return;
        }
        pixel.to_guest(px);
        swizzle(image.w, image.h, px, morton);
        for y in 0..rows.h {
            let at = u64::from(rows.offset) + u64::from(y) * u64::from(rows.pitch);
            let first = at.saturating_sub(u64::from(image.offset));
            let Some(n) = (span as u64).checked_sub(first).filter(|&n| n != 0) else {
                break;
            };
            let n = n.min(u64::from(rows.w) * 4);
            #[allow(clippy::cast_possible_truncation)] // inside the target's span
            let (at, piece) = (at as u32, first as usize..(first + n) as usize);
            if !tiling::read(mem, image.location, at, &mut morton[piece]) {
                return;
            }
        }
    } else if !tiling::read(mem, image.location, image.offset, morton) {
        return;
    }
    unswizzle(image.w, image.h, morton, px);
    pixel.to_host(px);
    // SAFETY: `px` has `h` rows of `w` 32-bit pixels.
    unsafe {
        write(
            be.user,
            image.handle,
            0,
            0,
            image.w,
            image.h,
            px.as_ptr().cast(),
            image.w * 4,
        );
    };
}

/// Back from [`swizzle`].
fn unswizzle(w: u32, h: u32, morton: &[u8], rows: &mut [u8]) {
    let (l2w, l2h) = (log2_ceil(w), log2_ceil(h));
    let morton = morton.as_chunks::<4>().0;
    let across = swizzle_offset(w - 1, 0, l2w, l2h);
    for (row, y) in rows.chunks_exact_mut(w as usize * 4).zip(0..) {
        let first = swizzle_offset(0, y, l2w, l2h);
        let mut x = 0u32;
        for px in row.as_chunks_mut::<4>().0 {
            *px = morton[(first | x) as usize];
            x = x.wrapping_sub(across) & across;
        }
    }
}

#[cfg(test)]
#[path = "coherence_tests.rs"]
mod tests;
