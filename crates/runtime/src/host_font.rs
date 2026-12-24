//! The host UI's font: the 95 printable ASCII glyphs rasterized at the size the menu draws,
//! packed into an R8 coverage atlas (`rsx_ui_font`) that the backends upload. Ported from
//! `libs/video/rsx_host_ui.c`.
//!
//! Each platform's own text engine where it has one, so the text looks native: Segoe UI
//! Semibold through GDI on Windows, the system UI font (semibold) through Core Text on Apple,
//! Roboto Medium through the Android companion (JNI). `APH_UI_FONT=<.ttf/.otf/.ttc>` (Apple and
//! Linux) and Linux's fontconfig sans-serif are rasterized with `ab_glyph`. If none works, a
//! built-in 5x7 pixel font scaled up by whole pixels.
//!
//! The atlas layout is the same for every path: cells in rows of a 1024-wide atlas from x = 8,
//! each glyph drawn `pad` in from its cell's left with its baseline at the cell's top + 1 +
//! ascent, and glyph 127 a solid 4x4 block in the top-left corner (the UV every rectangle
//! samples).

use std::ffi::{c_int, c_short, c_uint, c_void};

/// `rsx_ui_glyph`: a glyph's cell in the atlas and how it advances.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Glyph {
    pub x: c_short,
    pub y: c_short,
    pub w: c_short,
    pub h: c_short,
    pub xoff: c_short,
    pub adv: c_short,
}

/// `rsx_ui_font` (rsx_host_ui.h). `pixels` is the C heap's (`calloc`): a backend frees it.
#[repr(C)]
pub struct Font {
    pub px: c_int,
    pub line_h: c_int,
    pub ascent: c_int,
    pub atlas_w: c_int,
    pub atlas_h: c_int,
    pub pixels: *mut u8,
    pub g: [Glyph; 96],
    pub gen_: c_uint,
}
#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<Font>() == 1192);

unsafe extern "C" {
    fn calloc(n: usize, size: usize) -> *mut c_void;
    fn free(p: *mut c_void);
}

/// A built atlas, before it goes into the C struct.
#[derive(Debug)]
pub struct Atlas {
    pub w: usize,
    pub h: usize,
    pub pixels: Vec<u8>,
    pub glyphs: [Glyph; 95],
    pub line_h: i32,
    pub ascent: i32,
}

#[cfg(not(target_os = "android"))]
const ATLAS_W: usize = 1024;

#[allow(
    clippy::cast_possible_truncation,
    reason = "atlas coordinates fit an i16"
)]
const fn short(v: i32) -> c_short {
    v as c_short
}

#[cfg(not(target_os = "android"))]
/// Cells `widths` wide packed into rows `row_h` tall of the 1024-wide atlas: each cell's
/// corner, and the atlas' height.
fn pack(widths: &[i32; 95], row_h: i32) -> ([(i32, i32); 95], usize) {
    let (mut x, mut y) = (8, 0);
    let mut at = [(0, 0); 95];
    for (c, &w) in widths.iter().enumerate() {
        if x + w > ATLAS_W as i32 {
            x = 8;
            y += row_h;
        }
        at[c] = (x, y);
        x += w;
    }
    (at, usize::try_from(y + row_h + 4).unwrap_or(0))
}

#[cfg(not(target_os = "android"))]
/// The space a glyph gets either side, for the scaled-down text's filtering.
const fn pad(px: i32) -> i32 {
    px / 6 + 2
}

const FONT5X7: [[u8; 7]; 95] = [
    [0, 0, 0, 0, 0, 0, 0],
    [4, 4, 4, 4, 4, 0, 4],
    [10, 10, 10, 0, 0, 0, 0],
    [10, 10, 31, 10, 31, 10, 10],
    [4, 15, 20, 14, 5, 30, 4],
    [24, 25, 2, 4, 8, 19, 3],
    [12, 18, 20, 8, 21, 18, 13],
    [12, 4, 8, 0, 0, 0, 0],
    [2, 4, 8, 8, 8, 4, 2],
    [8, 4, 2, 2, 2, 4, 8],
    [0, 4, 21, 14, 21, 4, 0],
    [0, 4, 4, 31, 4, 4, 0],
    [0, 0, 0, 0, 12, 4, 8],
    [0, 0, 0, 31, 0, 0, 0],
    [0, 0, 0, 0, 0, 12, 12],
    [0, 1, 2, 4, 8, 16, 0],
    [14, 17, 19, 21, 25, 17, 14],
    [4, 12, 4, 4, 4, 4, 14],
    [14, 17, 1, 2, 4, 8, 31],
    [31, 2, 4, 2, 1, 17, 14],
    [2, 6, 10, 18, 31, 2, 2],
    [31, 16, 30, 1, 1, 17, 14],
    [6, 8, 16, 30, 17, 17, 14],
    [31, 1, 2, 4, 8, 8, 8],
    [14, 17, 17, 14, 17, 17, 14],
    [14, 17, 17, 15, 1, 2, 12],
    [0, 12, 12, 0, 12, 12, 0],
    [0, 12, 12, 0, 12, 4, 8],
    [2, 4, 8, 16, 8, 4, 2],
    [0, 0, 31, 0, 31, 0, 0],
    [8, 4, 2, 1, 2, 4, 8],
    [14, 17, 1, 2, 4, 0, 4],
    [14, 17, 1, 13, 21, 21, 14],
    [14, 17, 17, 17, 31, 17, 17],
    [30, 17, 17, 30, 17, 17, 30],
    [14, 17, 16, 16, 16, 17, 14],
    [28, 18, 17, 17, 17, 18, 28],
    [31, 16, 16, 30, 16, 16, 31],
    [31, 16, 16, 30, 16, 16, 16],
    [14, 17, 16, 23, 17, 17, 15],
    [17, 17, 17, 31, 17, 17, 17],
    [14, 4, 4, 4, 4, 4, 14],
    [7, 2, 2, 2, 2, 18, 12],
    [17, 18, 20, 24, 20, 18, 17],
    [16, 16, 16, 16, 16, 16, 31],
    [17, 27, 21, 21, 17, 17, 17],
    [17, 17, 25, 21, 19, 17, 17],
    [14, 17, 17, 17, 17, 17, 14],
    [30, 17, 17, 30, 16, 16, 16],
    [14, 17, 17, 17, 21, 18, 13],
    [30, 17, 17, 30, 20, 18, 17],
    [15, 16, 16, 14, 1, 1, 30],
    [31, 4, 4, 4, 4, 4, 4],
    [17, 17, 17, 17, 17, 17, 14],
    [17, 17, 17, 17, 17, 10, 4],
    [17, 17, 17, 21, 21, 21, 10],
    [17, 17, 10, 4, 10, 17, 17],
    [17, 17, 17, 10, 4, 4, 4],
    [31, 1, 2, 4, 8, 16, 31],
    [14, 8, 8, 8, 8, 8, 14],
    [0, 16, 8, 4, 2, 1, 0],
    [14, 2, 2, 2, 2, 2, 14],
    [4, 10, 17, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 31],
    [8, 4, 2, 0, 0, 0, 0],
    [0, 0, 14, 1, 15, 17, 15],
    [16, 16, 22, 25, 17, 17, 30],
    [0, 0, 14, 16, 16, 17, 14],
    [1, 1, 13, 19, 17, 17, 15],
    [0, 0, 14, 17, 31, 16, 14],
    [6, 9, 8, 28, 8, 8, 8],
    [0, 15, 17, 17, 15, 1, 14],
    [16, 16, 22, 25, 17, 17, 17],
    [4, 0, 12, 4, 4, 4, 14],
    [2, 0, 6, 2, 2, 18, 12],
    [16, 16, 18, 20, 24, 20, 18],
    [12, 4, 4, 4, 4, 4, 14],
    [0, 0, 26, 21, 21, 17, 17],
    [0, 0, 22, 25, 17, 17, 17],
    [0, 0, 14, 17, 17, 17, 14],
    [0, 0, 30, 17, 30, 16, 16],
    [0, 0, 13, 19, 15, 1, 1],
    [0, 0, 22, 25, 16, 16, 16],
    [0, 0, 14, 16, 14, 1, 30],
    [8, 8, 28, 8, 8, 9, 6],
    [0, 0, 17, 17, 17, 19, 13],
    [0, 0, 17, 17, 17, 10, 4],
    [0, 0, 17, 17, 21, 21, 10],
    [0, 0, 17, 10, 4, 10, 17],
    [0, 0, 17, 17, 15, 1, 14],
    [0, 0, 31, 2, 4, 8, 31],
    [2, 4, 4, 8, 4, 4, 2],
    [4, 4, 4, 4, 4, 4, 4],
    [8, 4, 4, 2, 4, 4, 8],
    [0, 0, 8, 21, 2, 0, 0],
];

/// The built-in 5x7 font, scaled up by whole pixels: 7 rows and spacing in `px`.
#[must_use]
pub fn pixel(px: i32) -> Atlas {
    let s = (px / 9).max(1);
    let (cw, ch, per_row) = (6 * s, 9 * s, 16);
    let w = usize::try_from(8 + per_row * cw).unwrap_or(0);
    let h = usize::try_from(4 + 6 * ch + 8).unwrap_or(0);
    let mut pixels = vec![0u8; w * h];
    let mut glyphs = [Glyph::default(); 95];
    let us = |v: i32| usize::try_from(v).unwrap_or(0);
    for (c, rows) in FONT5X7.iter().enumerate() {
        let c_i = i32::try_from(c).unwrap_or(0);
        let (gx, gy) = (8 + (c_i % per_row) * cw, 4 + (c_i / per_row) * ch);
        for (r, &bits) in (0i32..).zip(rows) {
            for b in 0..5 {
                if bits & (16 >> b) != 0 {
                    for yy in 0..s {
                        let at = us(gy + s + r * s + yy) * w + us(gx + b * s);
                        pixels[at..at + us(s)].fill(255);
                    }
                }
            }
        }
        glyphs[c] = Glyph {
            x: short(gx),
            y: short(gy),
            w: short(cw),
            h: short(ch),
            xoff: 0,
            adv: short(cw),
        };
    }
    Atlas {
        w,
        h,
        pixels,
        glyphs,
        line_h: ch,
        ascent: 8 * s,
    }
}

/// Any font file, with `ab_glyph`: the stb_truetype layout (the em mapped to `px`).
#[cfg(not(any(windows, target_os = "android")))]
#[must_use]
pub fn from_file_data(data: Vec<u8>, px: i32) -> Option<Atlas> {
    use ab_glyph::{Font as _, FontVec, ScaleFont as _};
    #[allow(clippy::cast_precision_loss, reason = "a text size")]
    let pxf = px as f32;
    let font = FontVec::try_from_vec_and_index(data, 0).ok()?;
    let scale = font.pt_to_px_scale(pxf)?;
    let sf = font.as_scaled(scale);
    #[allow(clippy::cast_possible_truncation, reason = "pixel metrics")]
    let (asc, desc) = (sf.ascent().ceil() as i32, (-sf.descent()).ceil() as i32);
    let (pad, row_h) = (pad(px), asc + desc + 2);
    let mut boxes = [(0i32, 0i32, 0i32, 0i32); 95];
    let mut widths = [0; 95];
    let mut outlines = Vec::with_capacity(95);
    let mut adv = [0; 95];
    for c in 0..95u8 {
        let i = usize::from(c);
        let id = font.glyph_id(char::from(32 + c));
        #[allow(clippy::cast_possible_truncation, reason = "pixel metrics")]
        {
            adv[i] = sf.h_advance(id).round() as i32;
        }
        let og = font.outline_glyph(id.with_scale(scale));
        if let Some(g) = &og {
            let b = g.px_bounds();
            #[allow(clippy::cast_possible_truncation, reason = "pixel bounds are whole")]
            {
                boxes[i] = (
                    b.min.x as i32,
                    b.min.y as i32,
                    b.width() as i32,
                    b.height() as i32,
                );
            }
        }
        widths[i] = boxes[i].2.max(0) + 2 * pad;
        outlines.push(og);
    }
    let (at, h) = pack(&widths, row_h);
    let mut pixels = vec![0u8; ATLAS_W * h];
    let mut glyphs = [Glyph::default(); 95];
    for (i, og) in outlines.iter().enumerate() {
        let (gx, gy) = at[i];
        let (bx0, by0, bw, bh) = boxes[i];
        let top = gy + 1 + asc + by0;
        // Cut to the cell: a glyph reaching above it is left out, as the C did.
        if let Some(g) = og.as_ref().filter(|_| bw > 0 && top >= gy) {
            let h_max = (gy + row_h - top).min(bh);
            g.draw(|x, y, v| {
                let (x, y) = (x.cast_signed(), y.cast_signed());
                if y < h_max && x < bw {
                    let at = usize::try_from(top + y).unwrap_or(0) * ATLAS_W
                        + usize::try_from(gx + pad + x).unwrap_or(0);
                    #[allow(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "coverage 0..=1"
                    )]
                    {
                        pixels[at] = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                }
            });
        }
        glyphs[i] = Glyph {
            x: short(gx),
            y: short(gy),
            w: short(widths[i]),
            h: short(row_h),
            xoff: short(bx0 - pad),
            adv: short(adv[i]),
        };
    }
    Some(Atlas {
        w: ATLAS_W,
        h,
        pixels,
        glyphs,
        line_h: row_h,
        ascent: asc + 1,
    })
}

/// A font file at `path` (at most 64 MiB). The data is kept for the process: the text size
/// changes with the window.
#[cfg(not(any(windows, target_os = "android")))]
fn from_file(path: &str, px: i32) -> Option<Atlas> {
    use std::sync::Mutex;
    static LAST: Mutex<Option<(String, Vec<u8>)>> = Mutex::new(None);
    let mut last = LAST
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if last.as_ref().is_none_or(|(p, _)| p != path) {
        let data = std::fs::read(path).ok().filter(|d| d.len() < 64 << 20)?;
        *last = Some((path.to_owned(), data));
    }
    from_file_data(last.as_ref()?.1.clone(), px)
}

#[cfg(all(target_os = "linux", not(target_os = "android")))]
mod linux {
    use std::ffi::{CStr, c_char, c_int, c_void};

    /// The file fontconfig matches for sans-serif at medium weight, loaded at run time so the
    /// build needs nothing new.
    fn fontconfig() -> Option<String> {
        type Init = unsafe extern "C" fn() -> *mut c_void;
        type Parse = unsafe extern "C" fn(*const u8) -> *mut c_void;
        type Subst = unsafe extern "C" fn(*mut c_void, *mut c_void, c_int) -> c_int;
        type Dflt = unsafe extern "C" fn(*mut c_void);
        type Match = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_int) -> *mut c_void;
        type Gets =
            unsafe extern "C" fn(*mut c_void, *const c_char, c_int, *mut *const u8) -> c_int;
        type Destroy = unsafe extern "C" fn(*mut c_void);
        // SAFETY: dlopen/dlsym of fontconfig's documented C API, called with its signatures.
        unsafe {
            let lib = libc::dlopen(
                c"libfontconfig.so.1".as_ptr(),
                libc::RTLD_NOW | libc::RTLD_LOCAL,
            );
            if lib.is_null() {
                return None;
            }
            let sym = |n: &CStr| {
                let p = libc::dlsym(lib, n.as_ptr());
                (!p.is_null()).then_some(p)
            };
            let init: Init = std::mem::transmute(sym(c"FcInitLoadConfigAndFonts")?);
            let parse: Parse = std::mem::transmute(sym(c"FcNameParse")?);
            let subst: Subst = std::mem::transmute(sym(c"FcConfigSubstitute")?);
            let dflt: Dflt = std::mem::transmute(sym(c"FcDefaultSubstitute")?);
            let matcher: Match = std::mem::transmute(sym(c"FcFontMatch")?);
            let gets: Gets = std::mem::transmute(sym(c"FcPatternGetString")?);
            let destroy: Destroy = std::mem::transmute(sym(c"FcPatternDestroy")?);
            let cfg = init();
            if cfg.is_null() {
                return None;
            }
            let pat = parse(c"sans-serif:weight=100".as_ptr().cast()); // FC_WEIGHT_MEDIUM
            if pat.is_null() {
                return None;
            }
            subst(cfg, pat, 0); // FcMatchPattern
            dflt(pat);
            let mut res = 0;
            let m = matcher(cfg, pat, &raw mut res);
            let mut file: *const u8 = std::ptr::null();
            let path = (!m.is_null()
                && gets(m, c"file".as_ptr(), 0, &raw mut file) == 0
                && !file.is_null())
            .then(|| CStr::from_ptr(file.cast()).to_string_lossy().into_owned());
            if !m.is_null() {
                destroy(m);
            }
            destroy(pat);
            path
        }
    }

    const PATHS: [&str; 9] = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/noto/NotoSans-Medium.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Medium.ttf",
        "/usr/share/fonts/google-noto/NotoSans-Medium.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ];

    /// The desktop's sans-serif, else the usual DejaVu, Noto and Liberation paths.
    pub fn build(px: i32) -> Option<super::Atlas> {
        static FC: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        FC.get_or_init(fontconfig)
            .as_deref()
            .and_then(|p| super::from_file(p, px))
            .or_else(|| PATHS.iter().find_map(|p| super::from_file(p, px)))
    }
}

#[cfg(target_vendor = "apple")]
mod apple {
    //! The system UI font, semibold (as Segoe UI is on Windows), through Core Text.
    use super::{ATLAS_W, Atlas, Glyph, pack, pad, short};
    use std::ffi::c_void;

    type Ref = *const c_void;
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Point {
        x: f64,
        y: f64,
    }
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Size {
        w: f64,
        h: f64,
    }
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Rect {
        origin: Point,
        size: Size,
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFTypeDictionaryKeyCallBacks: c_void;
        static kCFTypeDictionaryValueCallBacks: c_void;
        fn CFNumberCreate(alloc: Ref, ty: isize, value: *const c_void) -> Ref;
        fn CFDictionaryCreate(
            alloc: Ref,
            keys: *const Ref,
            values: *const Ref,
            n: isize,
            kcb: *const c_void,
            vcb: *const c_void,
        ) -> Ref;
        fn CFRelease(r: Ref);
    }
    #[link(name = "CoreText", kind = "framework")]
    unsafe extern "C" {
        static kCTFontWeightTrait: Ref;
        static kCTFontTraitsAttribute: Ref;
        fn CTFontCreateUIFontForLanguage(ty: u32, size: f64, lang: Ref) -> Ref;
        fn CTFontDescriptorCreateWithAttributes(attrs: Ref) -> Ref;
        fn CTFontCreateCopyWithAttributes(font: Ref, size: f64, m: *const c_void, desc: Ref)
        -> Ref;
        fn CTFontGetGlyphsForCharacters(
            font: Ref,
            chars: *const u16,
            glyphs: *mut u16,
            n: isize,
        ) -> bool;
        fn CTFontGetAdvancesForGlyphs(
            font: Ref,
            o: u32,
            glyphs: *const u16,
            adv: *mut Size,
            n: isize,
        ) -> f64;
        fn CTFontGetBoundingRectsForGlyphs(
            font: Ref,
            o: u32,
            glyphs: *const u16,
            r: *mut Rect,
            n: isize,
        ) -> Rect;
        fn CTFontGetAscent(font: Ref) -> f64;
        fn CTFontGetDescent(font: Ref) -> f64;
        fn CTFontDrawGlyphs(font: Ref, glyphs: *const u16, at: *const Point, n: usize, cx: Ref);
    }
    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGColorSpaceCreateDeviceGray() -> Ref;
        fn CGColorSpaceRelease(s: Ref);
        fn CGBitmapContextCreate(
            data: *mut c_void,
            w: usize,
            h: usize,
            bpc: usize,
            stride: usize,
            space: Ref,
            info: u32,
        ) -> Ref;
        fn CGContextSetGrayFillColor(cx: Ref, gray: f64, alpha: f64);
        fn CGContextSetShouldAntialias(cx: Ref, on: bool);
        fn CGContextSetShouldSmoothFonts(cx: Ref, on: bool);
        fn CGContextFlush(cx: Ref);
        fn CGContextRelease(cx: Ref);
    }
    const UI_FONT_SYSTEM: u32 = 2; // kCTFontUIFontSystem
    const NUMBER_CGFLOAT: isize = 16; // kCFNumberCGFloatType
    const WEIGHT_SEMIBOLD: f64 = 0.3; // NSFontWeightSemibold

    /// Releases a Core Foundation object when dropped.
    struct Owned(Ref);
    impl Drop for Owned {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: an object this module created.
                unsafe { CFRelease(self.0) };
            }
        }
    }

    pub fn build(px: i32) -> Option<Atlas> {
        let size = f64::from(px);
        let weight = WEIGHT_SEMIBOLD;
        // SAFETY: Core Foundation and Core Text calls with valid arguments; every created
        // object is released (Owned) and the bitmap context draws into `pixels`, which
        // outlives it.
        unsafe {
            let base = Owned(CTFontCreateUIFontForLanguage(
                UI_FONT_SYSTEM,
                size,
                std::ptr::null(),
            ));
            if base.0.is_null() {
                return None;
            }
            let wnum = Owned(CFNumberCreate(
                std::ptr::null(),
                NUMBER_CGFLOAT,
                (&raw const weight).cast(),
            ));
            let traits = Owned(CFDictionaryCreate(
                std::ptr::null(),
                &raw const kCTFontWeightTrait,
                &raw const wnum.0,
                1,
                &raw const kCFTypeDictionaryKeyCallBacks,
                &raw const kCFTypeDictionaryValueCallBacks,
            ));
            let attrs = Owned(CFDictionaryCreate(
                std::ptr::null(),
                &raw const kCTFontTraitsAttribute,
                &raw const traits.0,
                1,
                &raw const kCFTypeDictionaryKeyCallBacks,
                &raw const kCFTypeDictionaryValueCallBacks,
            ));
            let desc = Owned(CTFontDescriptorCreateWithAttributes(attrs.0));
            let font = Owned(CTFontCreateCopyWithAttributes(
                base.0,
                size,
                std::ptr::null(),
                desc.0,
            ));
            if font.0.is_null() {
                return None;
            }
            let chars: [u16; 95] = std::array::from_fn(|c| 32 + u16::try_from(c).unwrap_or(0));
            let (mut glyph_ids, mut advs, mut boxes) =
                ([0u16; 95], [Size::default(); 95], [Rect::default(); 95]);
            CTFontGetGlyphsForCharacters(font.0, chars.as_ptr(), glyph_ids.as_mut_ptr(), 95);
            CTFontGetAdvancesForGlyphs(font.0, 0, glyph_ids.as_ptr(), advs.as_mut_ptr(), 95);
            CTFontGetBoundingRectsForGlyphs(font.0, 0, glyph_ids.as_ptr(), boxes.as_mut_ptr(), 95);
            #[allow(clippy::cast_possible_truncation, reason = "pixel metrics")]
            let (asc, desc_px) = (
                CTFontGetAscent(font.0).ceil() as i32,
                CTFontGetDescent(font.0).ceil() as i32,
            );
            let (pad, row_h) = (pad(px), asc + desc_px + 2);
            let mut left = [0i32; 95];
            let mut widths = [0i32; 95];
            for (c, b) in boxes.iter().enumerate() {
                #[allow(clippy::cast_possible_truncation, reason = "pixel bounds")]
                {
                    left[c] = b.origin.x.floor() as i32;
                    widths[c] = (b.origin.x + b.size.w).ceil() as i32 - left[c] + 2 * pad;
                }
            }
            let (at, h) = pack(&widths, row_h);
            let mut pixels = vec![0u8; ATLAS_W * h];
            let gray = CGColorSpaceCreateDeviceGray();
            // Row 0 of the bitmap is the top of the image; Core Graphics' y runs up from the bottom.
            let cx =
                CGBitmapContextCreate(pixels.as_mut_ptr().cast(), ATLAS_W, h, 8, ATLAS_W, gray, 0);
            CGColorSpaceRelease(gray);
            if cx.is_null() {
                return None;
            }
            CGContextSetGrayFillColor(cx, 1.0, 1.0);
            CGContextSetShouldAntialias(cx, true);
            CGContextSetShouldSmoothFonts(cx, false);
            let mut glyphs = [Glyph::default(); 95];
            #[allow(
                clippy::cast_possible_wrap,
                clippy::cast_possible_truncation,
                reason = "atlas sizes"
            )]
            let h_i = h as i32;
            for c in 0..95 {
                let (gx, gy) = at[c];
                let p = Point {
                    x: f64::from(gx + pad - left[c]),
                    y: f64::from(h_i - (gy + 1 + asc)),
                };
                CTFontDrawGlyphs(font.0, &raw const glyph_ids[c], &raw const p, 1, cx);
                #[allow(clippy::cast_possible_truncation, reason = "an advance in pixels")]
                let adv = advs[c].w.round() as i32;
                glyphs[c] = Glyph {
                    x: short(gx),
                    y: short(gy),
                    w: short(widths[c]),
                    h: short(row_h),
                    xoff: short(left[c] - pad),
                    adv: short(adv),
                };
            }
            CGContextFlush(cx);
            CGContextRelease(cx);
            Some(Atlas {
                w: ATLAS_W,
                h,
                pixels,
                glyphs,
                line_h: row_h,
                ascent: asc + 1,
            })
        }
    }
}

#[cfg(windows)]
mod windows {
    //! Segoe UI Semibold rasterized by GDI at exactly the size drawn, grey anti-aliasing.
    use super::{ATLAS_W, Atlas, Glyph, pack, pad, short};
    use windows_sys::Win32::Graphics::Gdi::{
        ABC, ANTIALIASED_QUALITY, BI_RGB, BITMAPINFO, CLIP_DEFAULT_PRECIS, CreateCompatibleDC,
        CreateDIBSection, CreateFontW, DEFAULT_CHARSET, DIB_RGB_COLORS, DeleteDC, DeleteObject,
        FF_SWISS, FW_SEMIBOLD, GdiFlush, GetCharABCWidthsW, GetTextExtentPoint32W, GetTextMetricsW,
        OUT_TT_PRECIS, SelectObject, SetBkMode, SetTextColor, TEXTMETRICW, TRANSPARENT, TextOutW,
        VARIABLE_PITCH,
    };

    pub fn build(px: i32) -> Option<Atlas> {
        let face: Vec<u16> = "Segoe UI\0".encode_utf16().collect();
        // SAFETY: GDI calls with valid handles and buffers; every object made is deleted.
        unsafe {
            let dc = CreateCompatibleDC(std::ptr::null_mut());
            if dc.is_null() {
                return None;
            }
            let font = CreateFontW(
                -px,
                0,
                0,
                0,
                FW_SEMIBOLD as i32,
                0,
                0,
                0,
                u32::from(DEFAULT_CHARSET),
                u32::from(OUT_TT_PRECIS),
                u32::from(CLIP_DEFAULT_PRECIS),
                u32::from(ANTIALIASED_QUALITY),
                u32::from(VARIABLE_PITCH) | u32::from(FF_SWISS),
                face.as_ptr(),
            );
            let mut out = None;
            if !font.is_null() {
                let oldf = SelectObject(dc, font);
                let mut tm: TEXTMETRICW = std::mem::zeroed();
                GetTextMetricsW(dc, &raw mut tm);
                let (lh, pad) = (tm.tmHeight, pad(px));
                let mut abc: [ABC; 95] = std::mem::zeroed();
                if GetCharABCWidthsW(dc, 32, 126, abc.as_mut_ptr()) == 0 {
                    for (c, a) in abc.iter_mut().enumerate() {
                        let ch = 32 + u16::try_from(c).unwrap_or(0);
                        let mut sz = std::mem::zeroed();
                        GetTextExtentPoint32W(dc, &raw const ch, 1, &raw mut sz);
                        *a = ABC {
                            abcA: 0,
                            abcB: sz.cx.cast_unsigned(),
                            abcC: 0,
                        };
                    }
                }
                let row_h = lh + 2;
                let widths: [i32; 95] =
                    std::array::from_fn(|c| abc[c].abcB.cast_signed() + 2 * pad);
                let (at, h) = pack(&widths, row_h);
                let mut bi: BITMAPINFO = std::mem::zeroed();
                bi.bmiHeader.biSize = u32::try_from(size_of_val(&bi.bmiHeader)).unwrap_or(0);
                bi.bmiHeader.biWidth = ATLAS_W as i32;
                bi.bmiHeader.biHeight = -i32::try_from(h).unwrap_or(0);
                bi.bmiHeader.biPlanes = 1;
                bi.bmiHeader.biBitCount = 32;
                bi.bmiHeader.biCompression = BI_RGB;
                let mut bits = std::ptr::null_mut();
                let bmp = CreateDIBSection(
                    dc,
                    &raw const bi,
                    DIB_RGB_COLORS,
                    &raw mut bits,
                    std::ptr::null_mut(),
                    0,
                );
                if !bmp.is_null() && !bits.is_null() {
                    let oldb = SelectObject(dc, bmp);
                    std::ptr::write_bytes(bits.cast::<u8>(), 0, ATLAS_W * h * 4);
                    SetTextColor(dc, 0x00FF_FFFF);
                    SetBkMode(dc, TRANSPARENT as i32);
                    let mut glyphs = [Glyph::default(); 95];
                    for c in 0..95 {
                        let ch = 32 + u16::try_from(c).unwrap_or(0);
                        let (gx, gy) = at[c];
                        TextOutW(dc, gx + pad - abc[c].abcA, gy + 1, &raw const ch, 1);
                        glyphs[c] = Glyph {
                            x: short(gx),
                            y: short(gy),
                            w: short(widths[c]),
                            h: short(row_h),
                            xoff: short(abc[c].abcA - pad),
                            adv: short(abc[c].abcA + abc[c].abcB.cast_signed() + abc[c].abcC),
                        };
                    }
                    GdiFlush();
                    let src = std::slice::from_raw_parts(bits.cast::<u8>(), ATLAS_W * h * 4);
                    let pixels = src.as_chunks::<4>().0.iter().map(|p| p[1]).collect(); // green: grey AA
                    out = Some(Atlas {
                        w: ATLAS_W,
                        h,
                        pixels,
                        glyphs,
                        line_h: row_h,
                        ascent: tm.tmAscent + 1,
                    });
                    SelectObject(dc, oldb);
                }
                if !bmp.is_null() {
                    DeleteObject(bmp);
                }
                SelectObject(dc, oldf);
                DeleteObject(font);
            }
            DeleteDC(dc);
            out
        }
    }
}

#[cfg(target_os = "android")]
mod android {
    //! Roboto Medium drawn by the platform's own text engine (the Android companion's
    //! HostFont.java, through JNI). The 5x7 fallback read as wide block capitals.
    use super::{Atlas, Glyph};
    use std::ffi::{c_int, c_short, c_void};

    unsafe extern "C" {
        fn aph_android_font(
            px: c_int,
            aw: *mut c_int,
            ah: *mut c_int,
            line_h: *mut c_int,
            ascent: *mut c_int,
            glyph: *mut [c_short; 6],
            pixels: *mut *mut u8,
        ) -> c_int;
        fn free(p: *mut c_void);
    }

    pub fn build(px: i32) -> Option<Atlas> {
        let (mut aw, mut ah, mut lh, mut asc) = (0, 0, 0, 0);
        let mut g = [[0 as c_short; 6]; 95];
        let mut pix = std::ptr::null_mut();
        // SAFETY: the companion fills the outs and mallocs `pix` (aw * ah bytes), freed here.
        unsafe {
            let r = aph_android_font(
                px,
                &raw mut aw,
                &raw mut ah,
                &raw mut lh,
                &raw mut asc,
                g.as_mut_ptr(),
                &raw mut pix,
            );
            if r != 0 || pix.is_null() {
                return None;
            }
            let (w, h) = (usize::try_from(aw).ok()?, usize::try_from(ah).ok()?);
            let pixels = std::slice::from_raw_parts(pix, w * h).to_vec();
            free(pix.cast());
            Some(Atlas {
                w,
                h,
                pixels,
                glyphs: g.map(|v| Glyph {
                    x: v[0],
                    y: v[1],
                    w: v[2],
                    h: v[3],
                    xoff: v[4],
                    adv: v[5],
                }),
                line_h: lh,
                ascent: asc,
            })
        }
    }
}

/// The atlas for text `px` tall: the platform's engine, else the pixel font.
#[must_use]
pub fn build(px: i32) -> Atlas {
    #[cfg(windows)]
    let a = windows::build(px);
    #[cfg(target_os = "android")]
    let a = android::build(px);
    #[cfg(not(any(windows, target_os = "android")))]
    let a = std::env::var("APH_UI_FONT")
        .ok()
        .filter(|p| !p.is_empty())
        .and_then(|p| from_file(&p, px));
    #[cfg(target_vendor = "apple")]
    let a = a.or_else(|| apple::build(px));
    #[cfg(all(target_os = "linux", not(target_os = "android")))]
    let a = a.or_else(|| linux::build(px));
    a.unwrap_or_else(|| pixel(px))
}

impl Font {
    /// Puts `rows` (whole rows of the atlas) under its first `h` ones, in place of what is there.
    /// False when there is no memory for it.
    pub fn set_below(&mut self, h: i32, rows: &[u8]) -> bool {
        let (Ok(w), Ok(top)) = (usize::try_from(self.atlas_w), usize::try_from(h)) else {
            return false;
        };
        if w == 0 || self.pixels.is_null() || h > self.atlas_h {
            return false;
        }
        let n = rows.len() / w;
        // SAFETY: calloc of the new atlas; the old one holds `atlas_h` >= `h` rows and is the C
        // heap's.
        unsafe {
            let p = calloc(w * (top + n), 1).cast::<u8>();
            if p.is_null() {
                return false;
            }
            std::ptr::copy_nonoverlapping(self.pixels, p, w * top);
            std::ptr::copy_nonoverlapping(rows.as_ptr(), p.add(w * top), w * n);
            free(self.pixels.cast());
            self.pixels = p;
        }
        self.atlas_h = h + i32::try_from(n).unwrap_or(0);
        self.gen_ = self.gen_.wrapping_add(1);
        true
    }

    /// Puts `a` in place of the old atlas: the C heap's copy, glyph 127 the solid block.
    fn install(&mut self, a: &Atlas, px: i32) -> bool {
        // SAFETY: calloc of the atlas' size; the old buffer was this module's (or null).
        let p = unsafe { calloc(a.w * a.h, 1) }.cast::<u8>();
        if p.is_null() {
            return false;
        }
        // SAFETY: `p` holds w * h bytes; the old pixels are the C heap's.
        unsafe {
            std::ptr::copy_nonoverlapping(a.pixels.as_ptr(), p, a.w * a.h);
            for y in 0..4 {
                std::ptr::write_bytes(p.add(y * a.w), 255, 4);
            }
            free(self.pixels.cast());
        }
        self.pixels = p;
        self.atlas_w = i32::try_from(a.w).unwrap_or(0);
        self.atlas_h = i32::try_from(a.h).unwrap_or(0);
        self.g[..95].copy_from_slice(&a.glyphs);
        self.g[95] = Glyph {
            x: 0,
            y: 0,
            w: 4,
            h: 4,
            xoff: 0,
            adv: 0,
        };
        self.line_h = a.line_h;
        self.ascent = a.ascent;
        self.px = px;
        self.gen_ = self.gen_.wrapping_add(1);
        true
    }
}

/// `int ph_font_build(rsx_ui_font* f, int px)`: rebuilds `f` for text `px` tall unless it is
/// already that size; 1 when it changed (the GPU copy must be refreshed).
///
/// # Safety
/// `f` is null or a valid `rsx_ui_font` whose `pixels` is null or the C heap's.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ph_font_build(f: *mut Font, px: c_int) -> c_int {
    // SAFETY: as the caller promises.
    let Some(f) = (unsafe { f.as_mut() }) else {
        return 0;
    };
    if f.px == px && !f.pixels.is_null() {
        return 0;
    }
    c_int::from(f.install(&build(px), px))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_font_as_the_c_drew_it() {
        let a = pixel(27);
        assert_eq!(
            (a.w, a.h, a.line_h, a.ascent),
            (8 + 16 * 18, 4 + 6 * 27 + 8, 27, 24)
        );
        let g = a.glyphs[usize::from(b'A' - 32)];
        assert_eq!(
            (g.x, g.y, g.w, g.h, g.adv),
            (8 + 18, 4 + 2 * 27, 18, 27, 18)
        );
        // 'A' row 0 is 0b01110: its top row lit at columns 1-3, scaled by 3.
        let row = usize::try_from(g.y + 3).unwrap() * a.w;
        let x0 = usize::try_from(g.x).unwrap();
        assert_eq!(
            &a.pixels[row + x0..row + x0 + 15],
            &[
                0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0
            ]
        );
    }

    #[test]
    fn installs_with_the_block() {
        let mut f = Font {
            px: 0,
            line_h: 0,
            ascent: 0,
            atlas_w: 0,
            atlas_h: 0,
            pixels: std::ptr::null_mut(),
            g: [Glyph::default(); 96],
            gen_: 0,
        };
        // SAFETY: a valid font.
        assert_eq!(unsafe { ph_font_build(&raw mut f, 20) }, 1);
        assert_eq!(unsafe { ph_font_build(&raw mut f, 20) }, 0, "same size");
        assert_eq!((f.px, f.gen_), (20, 1));
        // SAFETY: the atlas just built.
        let px = unsafe { std::slice::from_raw_parts(f.pixels, 4) };
        assert_eq!(px, &[255; 4]);
        assert_eq!(f.g[95].w, 4);
        assert!(f.line_h > 0 && f.g[usize::from(b'W' - 32)].adv > 0);
        // SAFETY: the C heap's.
        unsafe { free(f.pixels.cast()) };
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn core_text() {
        let a = apple::build(24).expect("the system UI font");
        let p = pixel(24);
        assert_eq!(a.w, ATLAS_W);
        assert!(a.line_h > 24 && a.line_h < 40, "{}", a.line_h);
        let (i, m) = (
            a.glyphs[usize::from(b'i' - 32)].adv,
            a.glyphs[usize::from(b'm' - 32)].adv,
        );
        assert!(
            m > 2 * i,
            "proportional, unlike the pixel font: i {i}, m {m}"
        );
        assert_ne!(a.pixels.len(), p.pixels.len());
        let lit = a.pixels.iter().filter(|&&v| v > 128).count();
        assert!(lit > 2000, "{lit}");
    }

    #[cfg(not(any(windows, target_os = "android")))]
    #[test]
    fn a_font_file() {
        let path = [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        .into_iter()
        .find(|p| std::path::Path::new(p).exists());
        let Some(path) = path else { return };
        let a = from_file(path, 24).expect("font");
        assert_eq!(a.w, ATLAS_W);
        let g = a.glyphs[usize::from(b'H' - 32)];
        assert!(g.adv > 10 && g.adv < 24, "{}", g.adv);
        let lit = a.pixels.iter().filter(|&&v| v > 128).count();
        assert!(lit > 2000, "{lit}");
    }
}
