//! Still images for cellPngDec, cellGifDec and cellJpgDec: the header a title asks for first,
//! the decoded pixels, and the conversion to the component count it asked for. No guest
//! memory here.
//!
//! The libraries decoded with stb_image before, and the answers here match it: the header's
//! component count is stb's, PNGs decode bit for bit as stb did (checked by the parity harness
//! on real files), GIFs are the first frame composed as stb composed it, and component
//! conversion uses stb's rules (grey from `(77 r + 150 g + 29 b) >> 8`, alpha 255 when the
//! source has none). JPEG goes through zune-jpeg, whose IDCT and chroma upsampling differ from
//! stb's by a few levels per sample.

use std::io::Cursor;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Png,
    Gif,
    Jpeg,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Header {
    pub width: u32,
    pub height: u32,
    /// Components as stb_image reports them: PNG its channels (a palette 3, or 4 with a
    /// transparency chunk before the image data), GIF 4, JPEG 1 or 3.
    pub comps: u8,
}

/// A decoded image at its own component count (1 to 4, interleaved, rows top to bottom).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub comps: u8,
    pub pixels: Vec<u8>,
}

/// The largest image decoded: 16384 x 16384 RGBA is 1 GiB, past any PS3 title's memory.
const MAX_PIXELS: u64 = 1 << 28;

pub fn header(kind: Kind, data: &[u8]) -> Option<Header> {
    match kind {
        Kind::Png => png_header(data),
        Kind::Gif => {
            let s = gif_screen(data)?;
            Some(Header {
                width: s.width,
                height: s.height,
                comps: 4,
            })
        }
        Kind::Jpeg => {
            let mut d = zune_jpeg::JpegDecoder::new(Cursor::new(data));
            d.decode_headers().ok()?;
            let (w, h) = d.dimensions()?;
            let comps = d.input_colorspace()?.num_components();
            Some(Header {
                width: w as u32,
                height: h as u32,
                comps: if comps >= 3 { 3 } else { 1 },
            })
        }
    }
}

/// `gray`: the title wants no colour, so a JPEG gives its luminance plane as stb did, rather
/// than grey worked out from its red, green and blue.
pub fn decode(kind: Kind, data: &[u8], gray: bool) -> Option<Image> {
    let img = match kind {
        Kind::Png => png_decode(data),
        Kind::Gif => gif_decode(data),
        Kind::Jpeg => jpeg_decode(data, gray),
    }?;
    (img.pixels.len() == img.width as usize * img.height as usize * usize::from(img.comps))
        .then_some(img)
}

fn too_big(w: u32, h: u32) -> bool {
    w == 0 || h == 0 || u64::from(w) * u64::from(h) > MAX_PIXELS
}

// ---- PNG ----

fn png_header(data: &[u8]) -> Option<Header> {
    let r = png::Decoder::new(Cursor::new(data)).read_info().ok()?;
    let info = r.info();
    let comps = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => 3 + u8::from(info.trns.is_some()),
    };
    Some(Header {
        width: info.width,
        height: info.height,
        comps,
    })
}

fn png_decode(data: &[u8]) -> Option<Image> {
    let mut d = png::Decoder::new(Cursor::new(data));
    // Palettes and low bit depths to 8-bit samples, a transparency chunk to alpha, 16-bit
    // samples to their high byte: what stb did.
    d.set_transformations(png::Transformations::normalize_to_color8());
    let mut r = d.read_info().ok()?;
    let (w, h) = (r.info().width, r.info().height);
    if too_big(w, h) {
        return None;
    }
    let mut buf = vec![0; r.output_buffer_size()?];
    let out = r.next_frame(&mut buf).ok()?;
    buf.truncate(out.buffer_size());
    let comps = u8::try_from(out.color_type.samples()).ok()?;
    Some(Image {
        width: out.width,
        height: out.height,
        comps,
        pixels: buf,
    })
}

// ---- GIF ----

/// The logical screen descriptor, bytes 6 to 12 of the file.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Screen {
    pub width: u32,
    pub height: u32,
    pub flags: u8,
    pub background: u8,
    pub aspect: u8,
}

pub fn gif_screen(data: &[u8]) -> Option<Screen> {
    if data.len() < 13 || !data.starts_with(b"GIF") {
        return None;
    }
    Some(Screen {
        width: u32::from(u16::from_le_bytes([data[6], data[7]])),
        height: u32::from(u16::from_le_bytes([data[8], data[9]])),
        flags: data[10],
        background: data[11],
        aspect: data[12],
    })
}

/// The first frame on a cleared screen: its pixels from the local or global palette, its
/// transparent pixels and everything outside it (0, 0, 0, 0). With a background index other
/// than 0 the pixels outside the frame are the background colour, opaque (stb's rule; stb
/// wrote that colour blue first, fixed here).
fn gif_decode(data: &[u8]) -> Option<Image> {
    let mut o = gif::DecodeOptions::new();
    o.set_color_output(gif::ColorOutput::Indexed);
    o.check_frame_consistency(true);
    let mut d = o.read_info(data).ok()?;
    let (w, h) = (u32::from(d.width()), u32::from(d.height()));
    if too_big(w, h) {
        return None;
    }
    let global: Vec<u8> = d.global_palette().map(<[u8]>::to_vec).unwrap_or_default();
    let bg = d.bg_color();
    let f = d.read_next_frame().ok()??;
    let (fx, fy, fw, fh) = (
        u32::from(f.left),
        u32::from(f.top),
        u32::from(f.width),
        u32::from(f.height),
    );
    if fx + fw > w || fy + fh > h {
        return None;
    }
    let pal = f.palette.as_deref().unwrap_or(&global);
    let mut px = vec![0u8; w as usize * h as usize * 4];
    let mut drawn = vec![false; w as usize * h as usize];
    for (i, &c) in f.buffer.iter().enumerate().take(fw as usize * fh as usize) {
        let (x, y) = (fx + i as u32 % fw, fy + i as u32 / fw);
        let at = (y * w + x) as usize;
        drawn[at] = true;
        if f.transparent == Some(c) {
            continue;
        }
        let c = usize::from(c) * 3;
        if let Some(rgb) = pal.get(c..c + 3) {
            px[at * 4..at * 4 + 3].copy_from_slice(rgb);
            px[at * 4 + 3] = 255;
        }
    }
    if let Some(b) = bg.filter(|&b| b > 0) {
        let rgb: [u8; 3] = global
            .get(b * 3..b * 3 + 3)
            .and_then(|s| s.try_into().ok())
            .unwrap_or([0; 3]);
        for (p, _) in px
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&drawn)
            .filter(|(_, d)| !**d)
        {
            p.copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
        }
    }
    Some(Image {
        width: w,
        height: h,
        comps: 4,
        pixels: px,
    })
}

// ---- JPEG ----

fn jpeg_decode(data: &[u8], gray: bool) -> Option<Image> {
    let mut d = zune_jpeg::JpegDecoder::new(Cursor::new(data));
    d.decode_headers().ok()?;
    let gray = gray || d.input_colorspace()?.num_components() < 3;
    let cs = if gray {
        zune_core::colorspace::ColorSpace::Luma
    } else {
        zune_core::colorspace::ColorSpace::RGB
    };
    let mut d = zune_jpeg::JpegDecoder::new_with_options(
        Cursor::new(data),
        zune_core::options::DecoderOptions::default().jpeg_set_out_colorspace(cs),
    );
    let pixels = d.decode().ok()?;
    let (w, h) = d.dimensions()?;
    let (w, h) = (w as u32, h as u32);
    if too_big(w, h) {
        return None;
    }
    Some(Image {
        width: w,
        height: h,
        comps: if gray { 1 } else { 3 },
        pixels,
    })
}

// ---- conversion ----

const fn luma(r: u8, g: u8, b: u8) -> u8 {
    ((r as u32 * 77 + g as u32 * 150 + b as u32 * 29) >> 8) as u8
}

/// `img` at `want` components (1 to 4), by stb_image's rules; `alpha` is the alpha written
/// where the source has none.
pub fn convert(img: &Image, want: u8, alpha: u8) -> Vec<u8> {
    let n = usize::from(img.comps);
    if img.comps == want {
        return img.pixels.clone();
    }
    let mut out = Vec::with_capacity(img.pixels.len() / n * usize::from(want));
    for p in img.pixels.chunks_exact(n) {
        let (r, g, b, a) = match *p {
            [v] => (v, v, v, alpha),
            [v, a] => (v, v, v, a),
            [r, g, b] => (r, g, b, alpha),
            [r, g, b, a] => (r, g, b, a),
            _ => unreachable!("1 to 4 components"),
        };
        // Grey stays grey (stb copies it rather than weighting equal channels).
        let y = if n <= 2 { r } else { luma(r, g, b) };
        match want {
            1 => out.push(y),
            2 => out.extend_from_slice(&[y, a]),
            3 => out.extend_from_slice(&[r, g, b]),
            _ => out.extend_from_slice(&[r, g, b, a]),
        }
    }
    out
}

/// RGBA to ARGB, in place.
pub fn to_argb(px: &mut [u8]) {
    for p in px.as_chunks_mut::<4>().0 {
        p.rotate_right(1);
    }
}

/// Every `ds`-th pixel of every `ds`-th row, `ds` >= 1: a downscaled image at
/// `max(1, w / ds)` x `max(1, h / ds)`, the size SetParameter reported.
pub fn downscale(px: &[u8], w: u32, h: u32, comps: u8, ds: u32) -> (u32, u32, Vec<u8>) {
    if ds <= 1 {
        return (w, h, px.to_vec());
    }
    let (ow, oh) = ((w / ds).max(1), (h / ds).max(1));
    let n = usize::from(comps);
    let mut out = Vec::with_capacity(ow as usize * oh as usize * n);
    for y in 0..oh {
        let sy = (y * ds).min(h - 1);
        for x in 0..ow {
            let sx = (x * ds).min(w - 1);
            let at = (sy as usize * w as usize + sx as usize) * n;
            out.extend_from_slice(&px[at..at + n]);
        }
    }
    (ow, oh, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png_rgb(w: u32, h: u32, px: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        let mut e = png::Encoder::new(&mut v, w, h);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Eight);
        e.write_header().unwrap().write_image_data(px).unwrap();
        v
    }

    #[test]
    fn png_round_trip_and_conversions() {
        let px = [10, 20, 30, 200, 100, 50];
        let f = png_rgb(2, 1, &px);
        assert_eq!(
            header(Kind::Png, &f),
            Some(Header {
                width: 2,
                height: 1,
                comps: 3
            })
        );
        let img = decode(Kind::Png, &f, false).unwrap();
        assert_eq!(img.pixels, px);
        assert_eq!(convert(&img, 4, 255), [10, 20, 30, 255, 200, 100, 50, 255]);
        assert_eq!(
            convert(&img, 1, 255),
            [luma(10, 20, 30), luma(200, 100, 50)]
        );
        let mut argb = convert(&img, 4, 0x80);
        to_argb(&mut argb);
        assert_eq!(argb, [0x80, 10, 20, 30, 0x80, 200, 100, 50]);
    }

    fn gif(bg: u8, transparent: Option<u8>) -> Vec<u8> {
        // 4x2 screen, global palette red/green/blue/white, a 2x1 frame at (1, 1).
        let mut v = Vec::new();
        {
            let mut e = gif::Encoder::new(
                &mut v,
                4,
                2,
                &[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255],
            )
            .unwrap();
            let mut f = gif::Frame {
                left: 1,
                top: 1,
                width: 2,
                height: 1,
                ..Default::default()
            };
            f.buffer = std::borrow::Cow::Owned(vec![1, 2]);
            f.transparent = transparent;
            e.write_frame(&f).unwrap();
        }
        v[11] = bg;
        v
    }

    #[test]
    fn gif_first_frame_as_stb_composed_it() {
        let img = decode(Kind::Gif, &gif(0, Some(2)), false).unwrap();
        assert_eq!(
            header(Kind::Gif, &gif(0, None)).unwrap(),
            Header {
                width: 4,
                height: 2,
                comps: 4
            }
        );
        let mut want = vec![0u8; 32];
        want[(4 + 1) * 4..(4 + 1) * 4 + 4].copy_from_slice(&[0, 255, 0, 255]);
        assert_eq!(
            img.pixels, want,
            "outside the frame and transparent pixels stay clear"
        );
    }

    /// stb filled the undrawn pixels with the background colour's bytes in blue, green, red
    /// order: white survived, red came out blue.
    #[test]
    fn gif_background_is_red_green_blue() {
        let img = decode(Kind::Gif, &gif(0, None), false).unwrap();
        assert_eq!(&img.pixels[..4], [0, 0, 0, 0]);
        let mut f = gif(0, None);
        f[11] = 0; // index 0 is red, but stb fills only for an index above 0
        assert_eq!(
            &decode(Kind::Gif, &f, false).unwrap().pixels[..4],
            [0, 0, 0, 0]
        );
        let mut pal_red_at_1 = gif(1, None);
        pal_red_at_1[13..16].copy_from_slice(&[0, 0, 0]);
        pal_red_at_1[16..19].copy_from_slice(&[255, 0, 0]);
        assert_eq!(
            &decode(Kind::Gif, &pal_red_at_1, false).unwrap().pixels[..4],
            [255, 0, 0, 255]
        );
    }

    #[test]
    fn downscale_matches_the_reported_size() {
        let px: Vec<u8> = (0..5 * 3).map(|v| v as u8).collect();
        let (w, h, out) = downscale(&px, 5, 3, 1, 2);
        assert_eq!((w, h), (2, 1));
        assert_eq!(out, [0, 2]);
        assert_eq!(downscale(&px, 5, 3, 1, 8).0, 1);
    }
}
