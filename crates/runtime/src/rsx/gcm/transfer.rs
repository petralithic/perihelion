//! The 2D and copy engines, which a title drives on subchannels 1 to 7:
//!
//! - NV3062, the linear surface, and NV309E, the swizzled one: where the next two write.
//! - NV308A: pixels written in the command stream itself. libgcm patches the constants of a
//!   fragment program this way, so a title's shaders depend on it.
//! - NV3089: a scaled copy of a picture ([`super::blit`]).
//! - NV0039: a copy of bytes.
//!
//! They work on guest memory as the RSX sees it: main memory through the IO table and its tiles.
//! Their registers have one owner, [`Engines`], which only the walker's thread uses.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use crate::lv2::cell::first;
use crate::rsx::tiling::{self, LOCATION_MAIN};

/// A context DMA handle for main memory. Every other one is local memory.
const DMA_MAIN: u32 = 0xFEED_0001;
/// `CELL_GCM_CONTEXT_3D`, the handle of the 3D engine.
const OBJECT_3D: u32 = 0x3133_7000;
/// `NV3089_SET_CONTEXT_SURFACE`: the scaled copy writes to the linear or to the swizzled surface.
const SURFACE_LINEAR: u32 = 0x3133_71C3;
const SURFACE_SWIZZLED: u32 = 0x3133_7A73;
/// The IO table's page.
const PAGE: u64 = 1 << 20;
/// More than any row or picture has; a register that says more was never set right.
const MAX_BYTES: u64 = 256 << 20;

/// A rectangle of 32-bit pixels at an RSX address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub location: u32,
    pub offset: u32,
    pub pitch: u32,
    pub w: u32,
    pub h: u32,
}

/// One end of a copy on the GPU: a surface, and the rectangle in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Area {
    pub location: u32,
    pub offset: u32,
    pub pitch: u32,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// What the engines work on: guest memory and the draw engine. The game's is [`super::game`],
/// the tests have their own.
pub trait World {
    /// The guest address of an RSX offset.
    fn ea(&self, location: u32, offset: u32) -> u32;
    /// The host bytes of `[ea, ea + len)`, `None` when guest memory has not got them all.
    fn host(&self, ea: u32, len: u32) -> Option<*mut u8>;
    /// Whether an SPU may hold a reservation on some of these bytes, so that only [`Self::store`]
    /// may write them.
    fn reserved(&self, dst: *const u8, len: u32) -> bool;
    /// `memmove`, telling the SPUs that hold a reservation on what it overwrites.
    ///
    /// # Safety
    /// `dst` is `len` bytes from [`Self::host`], `src` `len` readable bytes.
    unsafe fn store(&mut self, dst: *mut u8, src: *const u8, len: u32);

    /// The draw engine renders, so the pixels of its targets are on the GPU and not in guest
    /// memory.
    fn draws(&self) -> bool;
    /// Copies between two of its targets on the GPU; false when it cannot.
    fn gpu_blit(&mut self, from: &Area, to: &Area) -> bool;
    /// These pixels are about to be read from guest memory, or were written there.
    fn reads(&mut self, r: &Rect);
    fn wrote(&mut self, r: &Rect);
    /// So are these bytes, by an NV0039 copy.
    fn copies(&mut self, location: u32, offset: u32, len: u32);
    /// The bytes in this span of guest memory, or some of them, are others now.
    fn changed(&mut self, location: u32, offset: u32, len: u32);
}

/// Guest memory for the tiled copies.
struct Tiled<'a, W>(&'a mut W);

impl<W: World> tiling::Guest for Tiled<'_, W> {
    fn ptr(&mut self, location: u32, offset: u32, len: u32) -> Option<*mut u8> {
        self.0.host(self.0.ea(location, offset), len)
    }

    unsafe fn store(&mut self, dst: *mut u8, src: *const u8, len: usize) {
        // SAFETY: the trait's contract; `len` is at most a page.
        #[allow(clippy::cast_possible_truncation)]
        unsafe {
            self.0.store(dst, src, len as u32);
        }
    }
}

/// Whether `len` bytes at `offset` touch a tile, so that their order in memory is another.
pub(super) fn is_tiled(location: u32, offset: u32, len: u64) -> bool {
    location == LOCATION_MAIN
        && tiling::active()
        && tiling::find(location, offset, u32::try_from(len).unwrap_or(u32::MAX)).is_some()
}

/// The host bytes of `len` untiled bytes at `offset`, when guest memory has them in one piece.
/// Neighbouring megabytes of the IO space need not be neighbours in main memory.
pub(super) fn piece<W: World>(w: &W, location: u32, offset: u64, len: u32) -> Option<*mut u8> {
    let end = offset + u64::from(len);
    let ea = w.ea(location, u32::try_from(offset).ok()?);
    if end > 1 << 32 {
        return None;
    }
    if location == LOCATION_MAIN {
        let mut page = (offset | (PAGE - 1)) + 1;
        while page < end {
            #[allow(clippy::cast_possible_truncation, reason = "below `end`, so 32 bits")]
            let (at, past) = (page as u32, (page - offset) as u32);
            if w.ea(location, at) != ea.wrapping_add(past) {
                return None;
            }
            page += PAGE;
        }
    }
    w.host(ea, len)
}

/// The untiled rows of a picture, found once when guest memory has them all in one piece.
pub(super) struct Rows {
    location: u32,
    start: u64,
    all: Option<*mut u8>,
}

impl Rows {
    /// The rows that begin `span` bytes apart from the first at `start` to the last, of `len`
    /// bytes each.
    pub fn new<W: World>(w: &W, location: u32, start: u64, span: u64, len: u32) -> Self {
        let all = u32::try_from(span + u64::from(len))
            .ok()
            .and_then(|n| piece(w, location, start, n));
        Self {
            location,
            start,
            all,
        }
    }

    /// The row at `offset`.
    #[inline]
    pub fn at<W: World>(&self, w: &W, offset: u64, len: u32) -> Option<*mut u8> {
        #[allow(clippy::cast_possible_truncation, reason = "inside `all`, below 4 GB")]
        match self.all {
            Some(p) => Some(p.wrapping_add((offset - self.start) as usize)),
            None => piece(w, self.location, offset, len),
        }
    }
}

/// Reads `len` bytes at `offset` as the RSX sees them into `buf`; false when there are none.
pub(super) fn read<W: World>(
    w: &mut W,
    location: u32,
    offset: u64,
    len: u32,
    buf: &mut Vec<u8>,
) -> bool {
    let Ok(at) = u32::try_from(offset) else {
        return false;
    };
    if offset + u64::from(len) > 1 << 32 || u64::from(len) > MAX_BYTES {
        return false;
    }
    buf.resize(len as usize, 0);
    tiling::read(&mut Tiled(w), location, at, buf);
    true
}

/// Writes `bytes` at `offset` as the RSX does.
pub(super) fn write<W: World>(w: &mut W, location: u32, offset: u64, bytes: &[u8]) {
    if let Ok(at) = u32::try_from(offset)
        && offset + bytes.len() as u64 <= 1 << 32
    {
        tiling::write(&mut Tiled(w), location, at, bytes);
    }
}

type Reg = AtomicU32;

fn get(r: &Reg) -> u32 {
    r.load(Relaxed)
}

/// NV3062, and what NV308A adds to it.
#[derive(Default)]
#[repr(C)]
pub struct Surface {
    dma: Reg,
    format: Reg,
    /// The destination's in the upper half.
    pitch: Reg,
    offset: Reg,
    /// NV308A: y above x.
    point: Reg,
    size_out: Reg,
}

/// NV309E. It shares its subchannels with NV308A; only it has the method `SET_FORMAT`, so that is
/// what tells which of the two a subchannel drives.
#[derive(Default)]
#[repr(C)]
pub struct Swizzle {
    /// log2 of the height, log2 of the width, and the pixel format.
    format: Reg,
    offset: Reg,
    /// It has been seen, on this subchannel.
    active: Reg,
    subch: Reg,
}

/// NV3089.
#[derive(Default)]
#[repr(C)]
pub struct Scale {
    dma: Reg,
    surface: Reg,
    format: Reg,
    operation: Reg,
    clip_point: Reg,
    clip_size: Reg,
    out_point: Reg,
    out_size: Reg,
    /// Source pixels per destination pixel, 12.20 fixed point.
    dx: Reg,
    dy: Reg,
    in_size: Reg,
    in_format: Reg,
    in_offset: Reg,
    /// Where the copy starts in the source, 12.4 fixed point.
    in_point: Reg,
}

/// NV0039.
#[derive(Default)]
#[repr(C)]
pub struct Copy {
    dma_in: Reg,
    dma_out: Reg,
    offset_in: Reg,
    offset_out: Reg,
    /// Signed.
    pitch_in: Reg,
    pitch_out: Reg,
    len: Reg,
    lines: Reg,
    format: Reg,
}

/// The registers of all of them. A capture keeps each part.
#[derive(Default)]
pub struct Engines {
    pub surface: Surface,
    pub swizzle: Swizzle,
    /// The context DMA of NV309E's surface, for subchannels 4 and 5.
    pub swizzle_dma: [Reg; 2],
    pub scale: Scale,
    pub copy: Copy,
    /// The object bound to subchannel 1, 0 when none was seen.
    pub subch1: Reg,
}

const fn location(dma: u32) -> u32 {
    if dma == DMA_MAIN { LOCATION_MAIN } else { 0 }
}

/// Two 16-bit halves, the lower first.
const fn halves(v: u32) -> (u32, u32) {
    (v & 0xFFFF, v >> 16)
}

/// Where a scaled copy writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Linear { pitch: u32 },
    Swizzled { log2_w: u32, log2_h: u32 },
}

/// A scaled copy, read out of the registers.
#[derive(Clone, Copy, Debug)]
pub struct Blit {
    pub target: Target,
    pub location: u32,
    pub offset: u32,
    /// The target's pixel format, `CELL_GCM_TRANSFER_SURFACE_FORMAT_*`.
    pub surface_format: u32,
    /// The source's, `CELL_GCM_TRANSFER_SCALE_FORMAT_*`.
    pub format: u32,
    pub clip: (u32, u32),
    /// 0 is no limit.
    pub clip_size: (u32, u32),
    pub out: (u32, u32),
    pub out_size: (u32, u32),
    pub step: (u32, u32),
    pub in_location: u32,
    pub in_offset: u32,
    pub in_pitch: u32,
    pub in_size: (u32, u32),
    pub in_point: (u32, u32),
}

impl Engines {
    #[must_use]
    pub const fn new() -> Self {
        const fn r() -> Reg {
            Reg::new(0)
        }
        Self {
            surface: Surface {
                dma: r(),
                format: r(),
                pitch: r(),
                offset: r(),
                point: r(),
                size_out: r(),
            },
            swizzle: Swizzle {
                format: r(),
                offset: r(),
                active: r(),
                subch: r(),
            },
            swizzle_dma: [r(), r()],
            scale: Scale {
                dma: r(),
                surface: r(),
                format: r(),
                operation: r(),
                clip_point: r(),
                clip_size: r(),
                out_point: r(),
                out_size: r(),
                dx: r(),
                dy: r(),
                in_size: r(),
                in_format: r(),
                in_offset: r(),
                in_point: r(),
            },
            copy: Copy {
                dma_in: r(),
                dma_out: r(),
                offset_in: r(),
                offset_out: r(),
                pitch_in: r(),
                pitch_out: r(),
                len: r(),
                lines: r(),
                format: r(),
            },
            subch1: r(),
        }
    }

    /// A method on subchannel 2 to 7, or on 1 when it is not the 3D engine's. Which object a
    /// title binds where depends on its libgcm: the surface is on 2 or 3, NV309E and NV308A on 4
    /// or 5, NV3089 on 6 or 7.
    pub fn method<W: World>(&self, w: &mut W, subch: u32, method: u32, data: u32) {
        let set = |r: &Reg| r.store(data, Relaxed);
        match subch {
            2 | 3 => {
                let s = &self.surface;
                match method {
                    0x0184 | 0x0188 => set(&s.dma),
                    0x0300 => set(&s.format),
                    0x0304 => set(&s.pitch),
                    0x030C => set(&s.offset),
                    _ => {}
                }
            }
            4 | 5 => self.pixels(w, subch, method, data),
            6 | 7 => {
                let s = &self.scale;
                match method {
                    0x0184 => set(&s.dma),
                    0x0198 => set(&s.surface),
                    0x0300 => set(&s.format),
                    0x0304 => set(&s.operation),
                    0x0308 => set(&s.clip_point),
                    0x030C => set(&s.clip_size),
                    0x0310 => set(&s.out_point),
                    0x0314 => set(&s.out_size),
                    0x0318 => set(&s.dx),
                    0x031C => set(&s.dy),
                    0x0400 => set(&s.in_size),
                    0x0404 => set(&s.in_format),
                    0x0408 => set(&s.in_offset),
                    0x040C => {
                        set(&s.in_point);
                        self.blit().run(w);
                    }
                    _ => {}
                }
            }
            _ => {
                static LOGS: AtomicU32 = AtomicU32::new(0);
                if first(&LOGS, 8) {
                    println!(
                        "[GCM2D] subchannel {subch} method 0x{method:04X} = 0x{data:08X} is no engine's"
                    );
                }
            }
        }
    }

    /// NV309E and NV308A.
    fn pixels<W: World>(&self, w: &mut W, subch: u32, method: u32, data: u32) {
        static LOGS: AtomicU32 = AtomicU32::new(0);
        let z = &self.swizzle;
        match method {
            0x0184 => self.swizzle_dma[(subch - 4) as usize].store(data, Relaxed),
            0x0300 => {
                z.format.store(data, Relaxed);
                z.active.store(1, Relaxed);
                z.subch.store(subch, Relaxed);
                if first(&LOGS, 4) {
                    println!("[NV309E] format=0x{data:08X}");
                }
            }
            0x0304 if get(&z.active) != 0 && get(&z.subch) == subch => {
                z.offset.store(data, Relaxed);
            }
            0x0304 => self.surface.point.store(data, Relaxed),
            0x0308 => self.surface.size_out.store(data, Relaxed),
            0x0400..=0x07FC => self.pixel(w, (method - 0x0400) >> 2, data),
            _ => {}
        }
    }

    /// NV308A's pixel `index` after its point, 32 bits, big-endian.
    fn pixel<W: World>(&self, w: &mut W, index: u32, data: u32) {
        let s = &self.surface;
        let (x, y) = halves(get(&s.point));
        let location = location(get(&s.dma));
        let at = u64::from(get(&s.offset))
            + u64::from(y) * u64::from(get(&s.pitch) >> 16)
            + u64::from(x + index) * 4;
        let bytes = data.to_be_bytes();
        #[allow(
            clippy::cast_possible_truncation,
            reason = "`piece` refuses more than 32 bits"
        )]
        if !is_tiled(location, at as u32, 4)
            && let Some(p) = piece(w, location, at, 4)
        {
            // SAFETY: four bytes each.
            unsafe { w.store(p, bytes.as_ptr(), 4) };
        } else {
            write(w, location, at, &bytes);
        }
        if w.draws() {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "nothing was written past it"
            )]
            w.changed(location, at as u32, 4);
        }
    }

    fn blit(&self) -> Blit {
        let (s, z, c) = (&self.surface, &self.swizzle, &self.scale);
        // The object the copy names as its surface decides. A title that never named one gets
        // the swizzled surface once it has used that.
        let swizzled = match get(&c.surface) {
            SURFACE_LINEAR => false,
            SURFACE_SWIZZLED => true,
            _ => get(&z.active) != 0,
        };
        let format = get(&z.format);
        let (target, dma, offset, surface_format) = if swizzled {
            (
                Target::Swizzled {
                    log2_w: format >> 16 & 0xFF,
                    log2_h: format >> 24,
                },
                get(&self.swizzle_dma[(get(&z.subch) & 1) as usize]),
                get(&z.offset),
                format & 0xFFFF,
            )
        } else {
            (
                Target::Linear {
                    pitch: get(&s.pitch) >> 16,
                },
                get(&s.dma),
                get(&s.offset),
                get(&s.format),
            )
        };
        Blit {
            target,
            location: location(dma),
            offset,
            surface_format,
            format: get(&c.format) & 0xFF,
            clip: halves(get(&c.clip_point)),
            clip_size: halves(get(&c.clip_size)),
            out: halves(get(&c.out_point)),
            out_size: halves(get(&c.out_size)),
            step: (get(&c.dx), get(&c.dy)),
            in_location: location(get(&c.dma)),
            in_offset: get(&c.in_offset),
            in_pitch: get(&c.in_format) & 0xFFFF,
            in_size: halves(get(&c.in_size)),
            in_point: halves(get(&c.in_point)),
        }
    }

    /// `SET_OBJECT` on subchannel 1, where one title has NV0039 and another the 3D engine.
    pub fn bind_subch1(&self, object: u32) {
        if self.subch1.swap(object, Relaxed) != object {
            eprintln!("[NV0039] subchannel 1 bound to object 0x{object:08X}");
        }
    }

    /// A method on subchannel 1. False when it is not NV0039's.
    pub fn copy_method<W: World>(&self, w: &mut W, method: u32, data: u32) -> bool {
        static LOGS: AtomicU32 = AtomicU32::new(0);
        let c = &self.copy;
        let object = get(&self.subch1);
        let known = matches!(method, 0x0180 | 0x0184 | 0x0188 | 0x030C..=0x0328);
        if !known || object == OBJECT_3D {
            if first(&LOGS, 8) {
                eprintln!(
                    "[NV0039] subchannel 1 method 0x{method:04X} not claimed (object 0x{object:08X})"
                );
            }
            return false;
        }
        let set = |r: &Reg| r.store(data, Relaxed);
        match method {
            0x0184 => set(&c.dma_in),
            0x0188 => set(&c.dma_out),
            0x030C => set(&c.offset_in),
            0x0310 => set(&c.offset_out),
            0x0314 => set(&c.pitch_in),
            0x0318 => set(&c.pitch_out),
            0x031C => set(&c.len),
            0x0320 => set(&c.lines),
            0x0324 => set(&c.format),
            0x0328 => c.run(w),
            _ => {}
        }
        true
    }
}

impl Copy {
    fn run<W: World>(&self, w: &mut W) {
        static BAD: AtomicU32 = AtomicU32::new(0);
        static ODD: AtomicU32 = AtomicU32::new(0);
        static COPIES: AtomicU32 = AtomicU32::new(0);
        let (from, to) = (location(get(&self.dma_in)), location(get(&self.dma_out)));
        let (offset_in, offset_out) = (get(&self.offset_in), get(&self.offset_out));
        let (len, lines) = (get(&self.len), get(&self.lines));
        let pitch_in = i64::from(get(&self.pitch_in).cast_signed());
        let pitch_out = i64::from(get(&self.pitch_out).cast_signed());
        if len == 0
            || lines == 0
            || len > 64 << 20
            || lines > 65536
            || u64::from(len) * u64::from(lines) > MAX_BYTES
        {
            if first(&BAD, 8) {
                eprintln!("[NV0039] copy of {len} x {lines} bytes skipped");
            }
            return;
        }
        // The steps between the bytes of a line; nothing has been seen to use one but 1.
        let format = get(&self.format);
        if (format & 0xFF > 1 || format >> 8 & 0xFF > 1) && first(&ODD, 8) {
            eprintln!("[NV0039] format 0x{format:X} copied as bytes");
        }
        // Of all lines, which a negative pitch puts before the first.
        let all = |offset: u32, pitch: i64| {
            let rest = pitch * i64::from(lines - 1);
            let low = u32::try_from(i64::from(offset) + rest.min(0)).ok()?;
            let span = u32::try_from(rest.abs() + i64::from(len)).ok()?;
            (u64::from(span) < MAX_BYTES).then_some((low, span))
        };
        if w.draws()
            && let Some((low, span)) = all(offset_in, pitch_in)
        {
            w.copies(from, low, span);
        }
        let mut buf = Vec::new();
        let (mut at, mut out) = (i64::from(offset_in), i64::from(offset_out));
        for _ in 0..lines {
            let (Ok(src), Ok(dst)) = (u32::try_from(at), u32::try_from(out)) else {
                break;
            };
            line(w, (from, src), (to, dst), len, &mut buf);
            at += pitch_in;
            out += pitch_out;
        }
        if w.draws()
            && let Some((low, span)) = all(offset_out, pitch_out)
        {
            w.changed(to, low, span);
        }
        let n = COPIES.fetch_add(1, Relaxed).wrapping_add(1);
        if n <= 16 || n.is_power_of_two() {
            eprintln!(
                "[NV0039] {from}:0x{offset_in:08X} -> {to}:0x{offset_out:08X}, {len} x {lines} bytes (pitch {pitch_in}/{pitch_out}); {n} copies so far"
            );
        }
    }
}

/// One line of an NV0039 copy between two (location, offset).
fn line<W: World>(w: &mut W, from: (u32, u32), to: (u32, u32), len: u32, buf: &mut Vec<u8>) {
    let (src, dst) = (u64::from(from.1), u64::from(to.1));
    let bytes = u64::from(len);
    if !is_tiled(from.0, from.1, bytes)
        && !is_tiled(to.0, to.1, bytes)
        && let (Some(s), Some(d)) = (piece(w, from.0, src, len), piece(w, to.0, dst, len))
    {
        // SAFETY: `len` bytes of guest memory each.
        unsafe { w.store(d, s, len) };
    } else if read(w, from.0, src, len, buf) {
        write(w, to.0, dst, buf);
    }
}
