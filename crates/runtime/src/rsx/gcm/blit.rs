//! NV3089, the scaled copy: nearest pixel, no filter, no conversion between pixel formats.

use std::sync::atomic::AtomicU32;

use super::transfer::{Area, Blit, Rect, Rows, Target, World, is_tiled, piece, read, write};
use crate::lv2::cell::first;

/// 1.0 in the 12.20 fixed point of the steps.
const ONE: u32 = 1 << 20;

/// The source pixel under destination pixel `i`: the start is 12.4 fixed point.
const fn sample(start: u32, i: u32, step: u32) -> u64 {
    (((start as u64) << 16) + i as u64 * step as u64) >> 20
}

/// The part of `size` pixels from `at` that the clip leaves, as pixels of the copy.
fn clipped(at: u32, size: u32, clip: u32, clip_size: u32) -> std::ops::Range<u32> {
    let from = clip.saturating_sub(at);
    let to = if clip_size == 0 {
        size
    } else {
        size.min((clip + clip_size).saturating_sub(at))
    };
    from..to.max(from)
}

/// Fills `out` pixels of `T` at `dst` from every `step`th at `src`, which is where `first` (in
/// the steps' fixed point, below 1.0) lies; none past pixel `last`.
///
/// # Safety
/// `dst` has `n` pixels, `src` as many as the steps reach, or `last + 1`.
unsafe fn scale<T: Copy>(dst: *mut u8, src: *const u8, n: u32, first: u64, step: u32, last: u64) {
    let (dst, src) = (dst.cast::<T>(), src.cast::<T>());
    for i in 0..n {
        let at = (first + u64::from(i) * u64::from(step)) >> 20;
        // SAFETY: the caller's contract.
        #[allow(clippy::cast_possible_truncation)]
        unsafe {
            let px = src.add(at.min(last) as usize).read_unaligned();
            dst.add(i as usize).write_unaligned(px);
        }
    }
}

/// The bits a Morton-ordered picture takes its x and y from: alternating while both sides have
/// bits, the longer side's rest above them.
const fn swizzle_masks(log2_w: u32, log2_h: u32) -> (u32, u32) {
    let both = if log2_w < log2_h { log2_w } else { log2_h };
    let low = (1u32 << (2 * both)) - 1;
    let rest = ((1u64 << (log2_w + log2_h)) - 1) as u32 & !low;
    let (x, y) = (low & 0x5555_5555, low & 0xAAAA_AAAA);
    if log2_w > log2_h {
        (x | rest, y)
    } else {
        (x, y | rest)
    }
}

/// `v`'s bits spread over those of `mask`.
const fn spread(mut v: u32, mut mask: u32) -> u32 {
    let mut out = 0;
    while mask != 0 && v != 0 {
        if v & 1 != 0 {
            out |= mask.isolate_lowest_one();
        }
        mask &= mask - 1;
        v >>= 1;
    }
    out
}

/// What one side's pixels are, in bytes.
const fn source_bytes(format: u32) -> Option<u32> {
    match format {
        3 | 0xD => Some(4),
        7 => Some(2), // R5G6B5
        8 => Some(1), // Y8
        _ => None,
    }
}

const fn surface_bytes(format: u32) -> u32 {
    match format {
        4 => 2, // R5G6B5
        1 => 1, // Y8
        _ => 4,
    }
}

impl Blit {
    pub fn run<W: World>(&self, w: &mut W) {
        static LOGS: AtomicU32 = AtomicU32::new(0);
        let (width, height) = self.out_size;
        if width == 0 || height == 0 || self.in_pitch == 0 {
            return;
        }
        if let Target::Linear { pitch } = self.target
            && (pitch == 0 || (w.draws() && self.on_gpu(w, pitch)))
        {
            return;
        }
        let Some(from) = source_bytes(self.format) else {
            if first(&LOGS, 8) {
                println!("[NV3089] {self:?} skipped: its format is not known");
            }
            return;
        };
        // A copy that converts moves 32-bit pixels as it always has.
        let to = surface_bytes(self.surface_format);
        let bpp = if from == to { from } else { 4 };
        if bpp == 4 && w.draws() {
            self.read_back(w);
        }
        match self.target {
            Target::Linear { pitch } => self.linear(w, pitch, bpp),
            Target::Swizzled { log2_w, log2_h } => self.swizzled(w, log2_w, log2_h, bpp),
        }
    }

    /// The copy between two of the draw engine's targets, whose pixels guest memory does not
    /// have. `RSX_BLIT_CPU_TOO=1` copies in guest memory as well.
    fn on_gpu<W: World>(&self, w: &mut W, pitch: u32) -> bool {
        static BOTH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        #[allow(clippy::cast_possible_truncation, reason = "below 2^28")]
        let source = |n: u32, step| (((u64::from(n) * u64::from(step)) >> 20) as u32).max(1);
        let from = Area {
            location: self.in_location,
            offset: self.in_offset,
            pitch: self.in_pitch,
            x: self.in_point.0 >> 4,
            y: self.in_point.1 >> 4,
            w: source(self.out_size.0, self.step.0),
            h: source(self.out_size.1, self.step.1),
        };
        let to = Area {
            location: self.location,
            offset: self.offset,
            pitch,
            x: self.out.0,
            y: self.out.1,
            w: self.out_size.0,
            h: self.out_size.1,
        };
        w.gpu_blit(&from, &to)
            && !*BOTH
                .get_or_init(|| std::env::var("RSX_BLIT_CPU_TOO").is_ok_and(|v| v.starts_with('1')))
    }

    /// Has the draw engine put the source's pixels in guest memory.
    fn read_back<W: World>(&self, w: &mut W) {
        #[allow(clippy::cast_possible_truncation, reason = "below 2^29")]
        let ends = |start, n, step| {
            (
                sample(start, 0, step) as u32,
                sample(start, n - 1, step) as u32,
            )
        };
        let (x0, x1) = ends(self.in_point.0, self.out_size.0, self.step.0);
        let (y0, y1) = ends(self.in_point.1, self.out_size.1, self.step.1);
        w.reads(&Rect {
            location: self.in_location,
            offset: self
                .in_offset
                .wrapping_add(y0.wrapping_mul(self.in_pitch))
                .wrapping_add(x0 * 4),
            pitch: self.in_pitch,
            w: x1 - x0 + 1,
            h: y1 - y0 + 1,
        });
    }

    fn source_tiled(&self) -> bool {
        let len = u64::from(self.in_pitch) * u64::from(self.in_size.1.max(1));
        is_tiled(self.in_location, self.in_offset, len)
    }

    fn linear<W: World>(&self, w: &mut W, pitch: u32, bpp: u32) {
        let (width, height) = self.out_size;
        let xs = clipped(self.out.0, width, self.clip.0, self.clip_size.0);
        let ys = clipped(self.out.1, height, self.clip.1, self.clip_size.1);
        if xs.is_empty() || ys.is_empty() {
            return;
        }
        let len = u64::from(pitch) * u64::from(self.out.1 + height);
        let src_tiled = self.source_tiled();
        let dst_tiled = is_tiled(self.location, self.offset, len);
        let mut row = Row::new(self, &xs, bpp, src_tiled || dst_tiled);
        let row_at = |y| {
            u64::from(self.offset)
                + u64::from(self.out.1 + y) * u64::from(pitch)
                + u64::from(self.out.0 + xs.start) * u64::from(bpp)
        };
        let (first, last) = (row_at(ys.start), row_at(ys.end - 1));
        let dst_rows = Rows::new(w, self.location, first, last - first, row.n * bpp);
        let src_rows = row.rows(w, self, &ys);
        for y in ys.clone() {
            let to = row_at(y);
            let direct = if dst_tiled {
                None
            } else {
                dst_rows.at(w, to, row.n * bpp)
            };
            // A row that is not written in place is put together first, from a source that is
            // not in guest memory then either.
            let Some(src) = row.source(w, self, &src_rows, y, src_tiled || direct.is_none()) else {
                continue;
            };
            match direct {
                // SAFETY: a row's bytes at both ends.
                Some(dst) if row.whole => unsafe { w.store(dst, src, row.n * bpp) },
                // SAFETY: as above, and no SPU has these reserved.
                Some(dst) if !w.reserved(dst, row.n * bpp) => unsafe { row.scale(dst, src) },
                _ => {
                    let mut out = std::mem::take(&mut row.out);
                    out.resize((row.n * bpp) as usize, 0);
                    // SAFETY: `out` holds the row.
                    unsafe { row.scale(out.as_mut_ptr(), src) };
                    match direct {
                        // SAFETY: a row's bytes at both ends.
                        Some(dst) => unsafe { w.store(dst, out.as_ptr(), row.n * bpp) },
                        None => write(w, self.location, to, &out),
                    }
                    row.out = out;
                }
            }
        }
        if w.draws()
            && let (Ok(first), Ok(end)) = (u32::try_from(first), u32::try_from(last))
        {
            w.changed(self.location, first, end - first + row.n * bpp);
        }
        if bpp == 4 && w.draws() {
            let (x, y) = (self.out.0 + xs.start, self.out.1 + ys.start);
            w.wrote(&Rect {
                location: self.location,
                offset: self
                    .offset
                    .wrapping_add(y.wrapping_mul(pitch))
                    .wrapping_add(x * 4),
                pitch,
                w: xs.end - xs.start,
                h: ys.end - ys.start,
            });
        }
    }

    /// Into a texture in Morton order. Titles build the smaller levels of one this way.
    fn swizzled<W: World>(&self, w: &mut W, log2_w: u32, log2_h: u32, bpp: u32) {
        // The RSX's largest texture is 4096 on a side.
        if log2_w > 12 || log2_h > 12 {
            return;
        }
        // What is left of the copy inside the clip and the picture.
        let part = |at, size, clip, clip_size, side: u32| {
            let r = clipped(at, size, clip, clip_size);
            r.start..r.end.min(side.saturating_sub(at)).max(r.start)
        };
        let (width, height) = self.out_size;
        let xs = part(
            self.out.0,
            width,
            self.clip.0,
            self.clip_size.0,
            1 << log2_w,
        );
        let ys = part(
            self.out.1,
            height,
            self.clip.1,
            self.clip_size.1,
            1 << log2_h,
        );
        if xs.is_empty() || ys.is_empty() {
            return;
        }
        let len = bpp << (log2_w + log2_h);
        let at = u64::from(self.offset);
        // Written in place, or as a copy of the picture where memory has it in another order.
        let direct = piece(w, self.location, at, len).filter(|&p| {
            !is_tiled(self.location, self.offset, u64::from(len)) && !w.reserved(p, len)
        });
        let mut picture = Vec::new();
        let dst = if let Some(p) = direct {
            p
        } else if read(w, self.location, at, len, &mut picture) {
            picture.as_mut_ptr()
        } else {
            return;
        };
        let masks = swizzle_masks(log2_w, log2_h);
        let x0 = spread(self.out.0 + xs.start, masks.0);
        let src_tiled = self.source_tiled();
        let mut row = Row::new(self, &xs, bpp, false);
        let src_rows = row.rows(w, self, &ys);
        for y in ys {
            let y0 = spread(self.out.1 + y, masks.1);
            if let Some(src) = row.source(w, self, &src_rows, y, src_tiled) {
                // SAFETY: a row of the source; `x0` and `y0` are a pixel in the picture's
                // `len` bytes and stepping by the mask stays there.
                unsafe {
                    match bpp {
                        1 => row.swizzle::<u8>(dst, src, x0, y0, masks.0),
                        2 => row.swizzle::<u16>(dst, src, x0, y0, masks.0),
                        _ => row.swizzle::<u32>(dst, src, x0, y0, masks.0),
                    }
                }
            }
        }
        if direct.is_none() {
            write(w, self.location, at, &picture);
        }
        if w.draws() {
            w.changed(self.location, self.offset, len);
        }
    }
}

/// What every row of a copy has in common, and room for one.
struct Row {
    /// Pixels to write.
    n: u32,
    bpp: u32,
    /// The first source pixel, and where in it the row starts.
    x: u64,
    start: u64,
    step: u32,
    /// The source pixels of a row, less 1. The steps go no further.
    last: u64,
    /// Its pixels are the source's, one for one.
    whole: bool,
    source: Vec<u8>,
    out: Vec<u8>,
}

impl Row {
    /// `edge` repeats the source's last pixel where the steps go past it.
    fn new(b: &Blit, xs: &std::ops::Range<u32>, bpp: u32, edge: bool) -> Self {
        let n = xs.end - xs.start;
        let step = b.step.0;
        let edge = if edge && b.in_size.0 != 0 {
            u64::from(b.in_size.0 - 1)
        } else {
            u64::MAX
        };
        let at = (u64::from(b.in_point.0) << 16) + u64::from(xs.start) * u64::from(step);
        let past = sample(b.in_point.0, xs.end - 1, step);
        let x = (at >> 20).min(edge);
        let last = past.min(edge) - x;
        Self {
            n,
            bpp,
            x,
            start: at - (x << 20),
            step,
            last,
            whole: step == ONE && last == u64::from(n - 1),
            source: Vec::new(),
            out: Vec::new(),
        }
    }

    fn source_offset(&self, b: &Blit, y: u32) -> u64 {
        u64::from(b.in_offset)
            + sample(b.in_point.1, y, b.step.1) * u64::from(b.in_pitch)
            + self.x * u64::from(self.bpp)
    }

    /// The bytes of a source row; 0, which no memory has, when they are more than 4 GB.
    fn source_len(&self) -> u32 {
        u32::try_from((self.last + 1) * u64::from(self.bpp)).unwrap_or(0)
    }

    /// The source of rows `ys`.
    fn rows<W: World>(&self, w: &W, b: &Blit, ys: &std::ops::Range<u32>) -> Rows {
        let (first, last) = (
            self.source_offset(b, ys.start),
            self.source_offset(b, ys.end - 1),
        );
        Rows::new(w, b.in_location, first, last - first, self.source_len())
    }

    /// The source pixels of row `y`, in place or, when asked, copied.
    fn source<W: World>(
        &mut self,
        w: &mut W,
        b: &Blit,
        rows: &Rows,
        y: u32,
        copied: bool,
    ) -> Option<*const u8> {
        let (from, len) = (self.source_offset(b, y), self.source_len());
        if !copied && let Some(p) = rows.at(w, from, len) {
            return Some(p);
        }
        (len != 0 && read(w, b.in_location, from, len, &mut self.source))
            .then_some(self.source.as_ptr())
    }

    /// # Safety
    /// `dst` has the row's pixels, `src` is from [`Self::source`].
    unsafe fn scale(&self, dst: *mut u8, src: *const u8) {
        let f = match self.bpp {
            1 => scale::<u8>,
            2 => scale::<u16>,
            _ => scale::<u32>,
        };
        // SAFETY: the caller's contract; the steps end at `last`.
        unsafe { f(dst, src, self.n, self.start, self.step, self.last) }
    }

    /// Writes the row to the pixels `y | x`, `x` stepping through the bits of `mask`.
    ///
    /// # Safety
    /// `dst` has every such pixel, `src` is from [`Self::source`].
    unsafe fn swizzle<T: Copy>(&self, dst: *mut u8, src: *const u8, mut x: u32, y: u32, mask: u32) {
        let (dst, src) = (dst.cast::<T>(), src.cast::<T>());
        for i in 0..self.n {
            let at = (self.start + u64::from(i) * u64::from(self.step)) >> 20;
            // SAFETY: the caller's contract; the steps end at `last`.
            #[allow(clippy::cast_possible_truncation)]
            unsafe {
                let px = src.add(at as usize).read_unaligned();
                dst.add((y | x) as usize).write_unaligned(px);
            }
            x = x.wrapping_sub(mask) & mask;
        }
    }
}
