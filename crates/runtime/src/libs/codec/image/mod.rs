//! cellPngDec, cellGifDec and cellJpgDec: still-image decoding into a title's buffer.
//!
//! All three share one shape: Create a main handle, Open a source (a guest file or a guest
//! buffer) as a sub handle, ReadHeader, SetParameter (the output colour space and, for JPEG, a
//! downscale), DecodeData into the title's buffer at its row pitch, Close. The pixels come
//! from [`decode`]. Handles are small indices, as before: four main handles and eight sub
//! handles per library.
//!
//! Fixed in the port, each with a test:
//! - cellGifDec and cellJpgDec read `CellGifDecSrc`/`CellJpgDecSrc` with the file name inline
//!   (a 1 KiB array), so every field after it came from the wrong place and no source ever
//!   opened. The name is a pointer at +4, as in `CellPngDecSrc`.
//! - Their DecodeData took four arguments; the firmware's takes five (the fourth is the
//!   control parameter with the row pitch, the fifth the out info), so the status went into
//!   the pitch and the out info was never written. GIF's record type is now IMAGE_DESC (1),
//!   which a title loops for; it was 0.
//! - `CellJpgDecInParam` is commandPtr, downScale, method, outputMode, outputColorSpace,
//!   outputColorAlpha; the C read the colour space from the method's slot. A downscale was
//!   reported by SetParameter but not applied, so DecodeData wrote the full image into a
//!   buffer sized for the smaller one.
//! - `CellGifDecOutParam` has outputBitDepth before the colour space.
//! - PNG to GRAYSCALE_ALPHA was reported and written as RGBA (twice what the title sized for).
//! - An alpha the title fixes (PNG `outputAlphaSelect` FIX_ALPHA, JPEG `outputColorAlpha`) is
//!   applied; it was always 255.

#![allow(non_snake_case, reason = "the firmware's names")]

pub mod decode;

use std::sync::{Mutex, PoisonError};

use decode::{Header, Kind};

use crate::hle::{CELL_OK, err, guest};

const MAINS: usize = 4;
const SUBS: usize = 8;
const FILE: u32 = 0;
const BUFFER: u32 = 1;
const STATUS_FINISH: u32 = 0;
const STATUS_STOP: u32 = 1;
const CODEC_VERSION: u32 = 0x0001_0000;

/// One library's error codes (the C libraries' values).
struct Errors {
    header: i32,
    stream_format: i32,
    arg: i32,
    seq: i32,
    busy: i32,
    open_file: i32,
}

const fn errors(base: u32) -> Errors {
    Errors {
        header: err(base | 1),
        stream_format: err(base | 2),
        arg: err(base | 3),
        seq: err(base | 4),
        busy: err(base | 5),
        open_file: err(base | 7),
    }
}

const PNG_ERR: Errors = errors(0x8061_1200);
const JPG_ERR: Errors = errors(0x8061_1300);
const GIF_ERR: Errors = errors(0x8061_1400);

#[derive(Clone, Default)]
struct Src {
    select: u32,
    name: String,
    offset: u64,
    size: u32,
    stream: u32,
    stream_size: u32,
}

impl Src {
    /// `Cell*DecSrc`: srcSelect, fileName (pointer), fileOffset (s64), fileSize, streamPtr,
    /// streamSize, spuThreadEnable.
    fn read(ea: u32) -> Self {
        let name_at = guest::r32(ea + 4);
        Self {
            select: guest::r32(ea),
            name: if name_at == 0 {
                String::new()
            } else {
                String::from_utf8_lossy(&guest::cstr(name_at, 1024)).into_owned()
            },
            offset: r64(ea + 8),
            size: guest::r32(ea + 16),
            stream: guest::r32(ea + 20),
            stream_size: guest::r32(ea + 24),
        }
    }
}

/// What SetParameter settled.
#[derive(Clone, Copy)]
struct Param {
    comps: u8,
    argb: bool,
    /// Alpha for every pixel, when the title fixed it.
    fixed_alpha: Option<u8>,
    /// Alpha where the image has none.
    alpha: u8,
    downscale: u32,
}

struct Sub {
    main: u32,
    src: Src,
    /// A file source's bytes, read at the first ReadHeader.
    file: Option<Vec<u8>>,
    header: Option<Header>,
    param: Option<Param>,
}

struct State {
    mains: [bool; MAINS],
    subs: [Option<Sub>; SUBS],
}

static PNG: Mutex<State> = Mutex::new(State::new());
static JPG: Mutex<State> = Mutex::new(State::new());
static GIF: Mutex<State> = Mutex::new(State::new());

impl State {
    const fn new() -> Self {
        Self {
            mains: [false; MAINS],
            subs: [const { None }; SUBS],
        }
    }

    fn sub(&mut self, h: u32, e: &Errors) -> Result<&mut Sub, i32> {
        self.subs
            .get_mut(h as usize)
            .and_then(Option::as_mut)
            .ok_or(e.seq)
    }
}

fn lock(m: &Mutex<State>) -> std::sync::MutexGuard<'_, State> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn r64(ea: u32) -> u64 {
    (u64::from(guest::r32(ea)) << 32) | u64::from(guest::r32(ea + 4))
}

fn w64(ea: u32, v: u64) {
    guest::w32(ea, (v >> 32) as u32);
    guest::w32(ea + 4, v as u32);
}

fn rc(r: Result<(), i32>) -> i32 {
    crate::libs::rc(r)
}

// ---- the shared calls ----

fn create(m: &Mutex<State>, e: &Errors, main: u32, thread_out: u32) -> i32 {
    if main == 0 {
        return e.arg;
    }
    let mut s = lock(m);
    let Some(i) = s.mains.iter().position(|&u| !u) else {
        return e.busy;
    };
    s.mains[i] = true;
    guest::w32(main, i as u32);
    if thread_out != 0 {
        guest::w32(thread_out, CODEC_VERSION);
    }
    CELL_OK
}

fn destroy(m: &Mutex<State>, e: &Errors, main: u32) -> i32 {
    let mut s = lock(m);
    if !s.mains.get(main as usize).copied().unwrap_or(false) {
        return e.arg;
    }
    for slot in &mut s.subs {
        if slot.as_ref().is_some_and(|x| x.main == main) {
            *slot = None;
        }
    }
    s.mains[main as usize] = false;
    CELL_OK
}

fn open(m: &Mutex<State>, e: &Errors, main: u32, sub: u32, src: u32, info: u32) -> i32 {
    let mut s = lock(m);
    if !s.mains.get(main as usize).copied().unwrap_or(false) {
        return e.seq;
    }
    if sub == 0 || src == 0 {
        return e.arg;
    }
    let Some(i) = s.subs.iter().position(Option::is_none) else {
        return e.busy;
    };
    s.subs[i] = Some(Sub {
        main,
        src: Src::read(src),
        file: None,
        header: None,
        param: None,
    });
    guest::w32(sub, i as u32);
    if info != 0 {
        guest::w32(info, 0); // initSpaceAllocated
    }
    CELL_OK
}

fn close(m: &Mutex<State>, e: &Errors, sub: u32) -> i32 {
    let mut s = lock(m);
    match s.subs.get_mut(sub as usize) {
        Some(slot @ Some(_)) => {
            *slot = None;
            CELL_OK
        }
        _ => e.seq,
    }
}

/// The source's bytes: a guest buffer as it is now, a file as read the first time.
fn bytes(sub: &mut Sub) -> Option<Vec<u8>> {
    match sub.src.select {
        BUFFER => Some(guest::read(sub.src.stream, sub.src.stream_size)),
        FILE => {
            if sub.file.is_none() {
                sub.file = Some(load(&sub.src)?);
            }
            sub.file.clone()
        }
        _ => None,
    }
}

/// `fileSize` bytes from `fileOffset`, or the rest of the file when that is 0 or past it.
fn load(src: &Src) -> Option<Vec<u8>> {
    let path = crate::libs::network::trophy::translate(&src.name)?;
    let all = std::fs::read(&path).ok()?;
    let from = usize::try_from(src.offset)
        .ok()
        .filter(|&o| o < all.len())?;
    let rest = &all[from..];
    let n = match src.size as usize {
        0 => rest.len(),
        n => n.min(rest.len()),
    };
    Some(rest[..n].to_vec())
}

fn read_header(
    m: &Mutex<State>,
    e: &Errors,
    kind: Kind,
    sub: u32,
) -> Result<(Header, Vec<u8>), i32> {
    let mut s = lock(m);
    let x = s.sub(sub, e)?;
    let data = bytes(x).ok_or(e.open_file)?;
    let h = decode::header(kind, &data).ok_or(e.header)?;
    x.header = Some(h);
    x.param = None;
    Ok((h, data))
}

/// Decodes into the guest buffer at `data`, rows `pitch` apart (at least a row).
fn decode_into(
    m: &Mutex<State>,
    e: &Errors,
    kind: Kind,
    sub: u32,
    data: u32,
    pitch: u64,
) -> Result<u32, i32> {
    let (src, p) = {
        let mut s = lock(m);
        let x = s.sub(sub, e)?;
        let (Some(_), Some(p)) = (x.header, x.param) else {
            return Err(e.seq);
        };
        (bytes(x).ok_or(e.open_file)?, p)
    };
    let img = decode::decode(kind, &src, p.comps < 3).ok_or(e.stream_format)?;
    let mut px = decode::convert(&img, p.comps, p.alpha);
    if let Some(a) = p.fixed_alpha.filter(|_| p.comps == 4) {
        px.as_chunks_mut::<4>().0.iter_mut().for_each(|q| q[3] = a);
    }
    let (w, h, mut px) = decode::downscale(&px, img.width, img.height, p.comps, p.downscale);
    if p.argb && p.comps == 4 {
        decode::to_argb(&mut px);
    }
    let row = w as usize * usize::from(p.comps);
    let pitch = pitch.max(row as u64);
    for (y, line) in px.chunks_exact(row).enumerate() {
        guest::write(data.wrapping_add((y as u64 * pitch) as u32), line);
    }
    Ok(h)
}

// ---- cellPngDec ----

const PNG_GRAYSCALE: u32 = 1;
const PNG_RGB: u32 = 2;
const PNG_GRAYSCALE_ALPHA: u32 = 9;
const PNG_RGBA: u32 = 10;
const PNG_ARGB: u32 = 20;
const PNG_FIX_ALPHA: u32 = 1;

pub fn cellPngDecCreate(main: u32, _thread_in: u32, thread_out: u32) -> i32 {
    create(&PNG, &PNG_ERR, main, thread_out)
}

pub fn cellPngDecDestroy(main: u32) -> i32 {
    destroy(&PNG, &PNG_ERR, main)
}

/// `CellPngDecSrc` at `src`; the sub handle to `sub`.
pub fn cellPngDecOpen(main: u32, sub: u32, src: u32, info: u32) -> i32 {
    open(&PNG, &PNG_ERR, main, sub, src, info)
}

/// `CellPngDecInfo`: width, height, components, colour space, bit depth 8, no interlace, no
/// chunks.
pub fn cellPngDecReadHeader(_main: u32, sub: u32, info: u32) -> i32 {
    if info == 0 {
        return PNG_ERR.arg;
    }
    rc(read_header(&PNG, &PNG_ERR, Kind::Png, sub).map(|(h, _)| {
        let cs = match h.comps {
            1 => PNG_GRAYSCALE,
            2 => PNG_GRAYSCALE_ALPHA,
            3 => PNG_RGB,
            _ => PNG_RGBA,
        };
        for (i, v) in [h.width, h.height, u32::from(h.comps), cs, 8, 0, 0]
            .into_iter()
            .enumerate()
        {
            guest::w32(info + 4 * i as u32, v);
        }
    }))
}

/// `CellPngDecInParam`: commandPtr, outputMode, outputColorSpace, outputBitDepth,
/// outputPackFlag, outputAlphaSelect, outputColorAlpha. `CellPngDecOutParam`:
/// outputWidthByte (u64), width, height, components, bit depth, mode, colour space,
/// useMemorySpace.
pub fn cellPngDecSetParameter(_main: u32, sub: u32, inp: u32, out: u32) -> i32 {
    if inp == 0 || out == 0 {
        return PNG_ERR.arg;
    }
    let mut s = lock(&PNG);
    let x = match s.sub(sub, &PNG_ERR) {
        Ok(x) => x,
        Err(e) => return e,
    };
    let Some(h) = x.header else {
        return PNG_ERR.seq;
    };
    let (cs, comps) = match guest::r32(inp + 8) {
        PNG_GRAYSCALE => (PNG_GRAYSCALE, 1),
        PNG_RGB => (PNG_RGB, 3),
        PNG_GRAYSCALE_ALPHA => (PNG_GRAYSCALE_ALPHA, 2),
        PNG_ARGB => (PNG_ARGB, 4),
        _ => (PNG_RGBA, 4),
    };
    let fixed = (guest::r32(inp + 20) == PNG_FIX_ALPHA).then(|| guest::r32(inp + 24) as u8);
    x.param = Some(Param {
        comps,
        argb: cs == PNG_ARGB,
        fixed_alpha: fixed,
        alpha: 255,
        downscale: 1,
    });
    let wb = u64::from(h.width) * u64::from(comps);
    w64(out, wb);
    let used = (wb * u64::from(h.height)) as u32;
    for (i, v) in [h.width, h.height, u32::from(comps), 8, 0, cs, used]
        .into_iter()
        .enumerate()
    {
        guest::w32(out + 8 + 4 * i as u32, v);
    }
    CELL_OK
}

/// `CellPngDecDataCtrlParam`: outputBytesPerLine (u64). `CellPngDecDataOutInfo`:
/// chunkInformation, numText, numUnknownChunk, status.
pub fn cellPngDecDecodeData(_main: u32, sub: u32, data: u32, ctrl: u32, out: u32) -> i32 {
    if data == 0 {
        return PNG_ERR.arg;
    }
    let pitch = if ctrl == 0 { 0 } else { r64(ctrl) };
    let r = decode_into(&PNG, &PNG_ERR, Kind::Png, sub, data, pitch);
    if out != 0 && r != Err(PNG_ERR.seq) {
        guest::zero(out, 12);
        guest::w32(
            out + 12,
            if r.is_ok() {
                STATUS_FINISH
            } else {
                STATUS_STOP
            },
        );
    }
    rc(r.map(drop))
}

pub fn cellPngDecClose(_main: u32, sub: u32) -> i32 {
    close(&PNG, &PNG_ERR, sub)
}

// ---- cellJpgDec ----

const JPG_GRAYSCALE: u32 = 1;
const JPG_RGB: u32 = 2;
const JPG_RGBA: u32 = 10;
const JPG_ARGB: u32 = 20;

pub fn cellJpgDecCreate(main: u32, _thread_in: u32, thread_out: u32) -> i32 {
    create(&JPG, &JPG_ERR, main, thread_out)
}

pub fn cellJpgDecDestroy(main: u32) -> i32 {
    destroy(&JPG, &JPG_ERR, main)
}

pub fn cellJpgDecOpen(main: u32, sub: u32, src: u32, info: u32) -> i32 {
    open(&JPG, &JPG_ERR, main, sub, src, info)
}

/// `CellJpgDecInfo`: width, height, components, colour space.
pub fn cellJpgDecReadHeader(_main: u32, sub: u32, info: u32) -> i32 {
    if info == 0 {
        return JPG_ERR.arg;
    }
    rc(read_header(&JPG, &JPG_ERR, Kind::Jpeg, sub).map(|(h, _)| {
        let cs = if h.comps == 1 { JPG_GRAYSCALE } else { JPG_RGB };
        for (i, v) in [h.width, h.height, u32::from(h.comps), cs]
            .into_iter()
            .enumerate()
        {
            guest::w32(info + 4 * i as u32, v);
        }
    }))
}

/// `CellJpgDecInParam`: commandPtr, downScale, method, outputMode, outputColorSpace,
/// outputColorAlpha (u8). `CellJpgDecOutParam`: outputWidthByte (u64), width, height,
/// components, mode, colour space, downScale, useMemorySpace.
pub fn cellJpgDecSetParameter(_main: u32, sub: u32, inp: u32, out: u32) -> i32 {
    if inp == 0 || out == 0 {
        return JPG_ERR.arg;
    }
    let mut s = lock(&JPG);
    let x = match s.sub(sub, &JPG_ERR) {
        Ok(x) => x,
        Err(e) => return e,
    };
    let Some(h) = x.header else {
        return JPG_ERR.seq;
    };
    let ds = guest::r32(inp + 4).max(1);
    let (cs, comps) = match guest::r32(inp + 16) {
        JPG_GRAYSCALE => (JPG_GRAYSCALE, 1),
        JPG_RGBA => (JPG_RGBA, 4),
        JPG_ARGB => (JPG_ARGB, 4),
        _ => (JPG_RGB, 3),
    };
    let alpha = guest::read(inp + 20, 1)[0];
    x.param = Some(Param {
        comps,
        argb: cs == JPG_ARGB,
        fixed_alpha: None,
        alpha,
        downscale: ds,
    });
    let (w, hh) = ((h.width / ds).max(1), (h.height / ds).max(1));
    let wb = u64::from(w) * u64::from(comps);
    w64(out, wb);
    let used = (wb * u64::from(hh)) as u32;
    for (i, v) in [w, hh, u32::from(comps), 0, cs, ds, used]
        .into_iter()
        .enumerate()
    {
        guest::w32(out + 8 + 4 * i as u32, v);
    }
    CELL_OK
}

/// `CellJpgDecDataCtrlParam`: outputBytesPerLine (u64). `CellJpgDecDataOutInfo`: mean (f32),
/// outputLines, status.
pub fn cellJpgDecDecodeData(_main: u32, sub: u32, data: u32, ctrl: u32, out: u32) -> i32 {
    if data == 0 || out == 0 {
        return JPG_ERR.arg;
    }
    let pitch = if ctrl == 0 { 0 } else { r64(ctrl) };
    let r = decode_into(&JPG, &JPG_ERR, Kind::Jpeg, sub, data, pitch);
    if r != Err(JPG_ERR.seq) {
        guest::wf32(out, 0.0);
        guest::w32(out + 4, *r.as_ref().unwrap_or(&0));
        guest::w32(
            out + 8,
            if r.is_ok() {
                STATUS_FINISH
            } else {
                STATUS_STOP
            },
        );
    }
    rc(r.map(drop))
}

pub fn cellJpgDecClose(_main: u32, sub: u32) -> i32 {
    close(&JPG, &JPG_ERR, sub)
}

// ---- cellGifDec ----

const GIF_RGBA: u32 = 10;
const GIF_ARGB: u32 = 20;
const GIF_RECORD_IMAGE_DESC: u32 = 1;

pub fn cellGifDecCreate(main: u32, _thread_in: u32, thread_out: u32) -> i32 {
    create(&GIF, &GIF_ERR, main, thread_out)
}

pub fn cellGifDecDestroy(main: u32) -> i32 {
    destroy(&GIF, &GIF_ERR, main)
}

pub fn cellGifDecOpen(main: u32, sub: u32, src: u32, info: u32) -> i32 {
    open(&GIF, &GIF_ERR, main, sub, src, info)
}

/// `CellGifDecInfo`: the logical screen descriptor, eight words.
pub fn cellGifDecReadHeader(_main: u32, sub: u32, info: u32) -> i32 {
    if info == 0 {
        return GIF_ERR.arg;
    }
    rc(
        read_header(&GIF, &GIF_ERR, Kind::Gif, sub).and_then(|(_, data)| {
            let s = decode::gif_screen(&data).ok_or(GIF_ERR.header)?;
            let f = s.flags;
            let words = [
                s.width,
                s.height,
                u32::from(f >> 7),
                u32::from((f >> 4) & 7) + 1,
                u32::from((f >> 3) & 1),
                1 << ((f & 7) + 1),
                u32::from(s.background),
                u32::from(s.aspect),
            ];
            for (i, v) in words.into_iter().enumerate() {
                guest::w32(info + 4 * i as u32, v);
            }
            Ok(())
        }),
    )
}

/// `CellGifDecInParam`: commandPtr, colorSpace, outputColorAlpha. `CellGifDecOutParam`:
/// outputWidthByte (u64), width, height, components, bit depth, colour space,
/// useMemorySpace.
pub fn cellGifDecSetParameter(_main: u32, sub: u32, inp: u32, out: u32) -> i32 {
    if inp == 0 || out == 0 {
        return GIF_ERR.arg;
    }
    let mut s = lock(&GIF);
    let x = match s.sub(sub, &GIF_ERR) {
        Ok(x) => x,
        Err(e) => return e,
    };
    let Some(h) = x.header else {
        return GIF_ERR.seq;
    };
    let cs = if guest::r32(inp + 4) == GIF_ARGB {
        GIF_ARGB
    } else {
        GIF_RGBA
    };
    x.param = Some(Param {
        comps: 4,
        argb: cs == GIF_ARGB,
        fixed_alpha: None,
        alpha: 255,
        downscale: 1,
    });
    let wb = u64::from(h.width) * 4;
    w64(out, wb);
    let used = (wb * u64::from(h.height)) as u32;
    for (i, v) in [h.width, h.height, 4, 8, cs, used].into_iter().enumerate() {
        guest::w32(out + 8 + 4 * i as u32, v);
    }
    CELL_OK
}

/// `CellGifDecDataCtrlParam`: outputBytesPerLine (u64). `CellGifDecDataOutInfo`: recordType,
/// the extension (label, data pointer), status.
pub fn cellGifDecDecodeData(_main: u32, sub: u32, data: u32, ctrl: u32, out: u32) -> i32 {
    if data == 0 || out == 0 {
        return GIF_ERR.arg;
    }
    let pitch = if ctrl == 0 { 0 } else { r64(ctrl) };
    let r = decode_into(&GIF, &GIF_ERR, Kind::Gif, sub, data, pitch);
    if r != Err(GIF_ERR.seq) {
        guest::w32(out, if r.is_ok() { GIF_RECORD_IMAGE_DESC } else { 0 });
        guest::zero(out + 4, 8);
        guest::w32(
            out + 12,
            if r.is_ok() {
                STATUS_FINISH
            } else {
                STATUS_STOP
            },
        );
    }
    rc(r.map(drop))
}

pub fn cellGifDecClose(_main: u32, sub: u32) -> i32 {
    close(&GIF, &GIF_ERR, sub)
}

#[cfg(test)]
mod tests;
