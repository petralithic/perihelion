//! Just enough PNG for the GPU replay's frames: RGBA8 written with stored (uncompressed)
//! deflate blocks, so any viewer opens them, and read back only in that same form, for
//! comparing a run's frames with an earlier run's. No dependencies, no compression.

use std::io::Write;

fn crc32(data: &[&[u8]]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            *e = c;
        }
        t
    });
    let mut c = !0u32;
    for d in data {
        for &b in *d {
            c = t[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8);
        }
    }
    !c
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(&[kind, data]).to_be_bytes());
}

/// An RGBA8 image (`h` rows of `pitch` bytes, `w * 4` used) as PNG bytes.
pub fn encode(rgba: &[u8], w: u32, h: u32, pitch: u32) -> Vec<u8> {
    let row = w as usize * 4;
    let mut raw = Vec::with_capacity((row + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0); // filter: none
        raw.extend_from_slice(&rgba[y * pitch as usize..y * pitch as usize + row]);
    }
    // zlib: header, stored blocks of at most 65535 bytes, Adler-32.
    let mut z = vec![0x78, 0x01];
    let mut blocks = raw.chunks(65535).peekable();
    if blocks.peek().is_none() {
        z.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
    }
    while let Some(b) = blocks.next() {
        z.push(u8::from(blocks.peek().is_none()));
        z.extend_from_slice(&(b.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(b.len() as u16)).to_le_bytes());
        z.extend_from_slice(b);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8 bits, RGBA, deflate, filter 0, no interlace
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    out
}

/// Write [`encode`]'s bytes to `path`.
pub fn write(
    path: &std::path::Path,
    rgba: &[u8],
    w: u32,
    h: u32,
    pitch: u32,
) -> std::io::Result<()> {
    std::fs::File::create(path)?.write_all(&encode(rgba, w, h, pitch))
}

/// An image [`encode`] wrote: (width, height, tight RGBA rows). `None` for anything else.
pub fn decode(png: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let mut p = png.strip_prefix(b"\x89PNG\r\n\x1a\n")?;
    let (mut w, mut h) = (0u32, 0u32);
    let mut z = Vec::new();
    while p.len() >= 12 {
        let n = u32::from_be_bytes(p[..4].try_into().ok()?) as usize;
        let kind = &p[4..8];
        let data = p.get(8..8 + n)?;
        match kind {
            b"IHDR" if n == 13 => {
                w = u32::from_be_bytes(data[..4].try_into().ok()?);
                h = u32::from_be_bytes(data[4..8].try_into().ok()?);
                if data[8..10] != [8, 6] || data[12] != 0 {
                    return None;
                }
            }
            b"IDAT" => z.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        p = p.get(12 + n..)?;
    }
    let mut q = z.get(2..)?;
    let mut raw = Vec::new();
    loop {
        let fin = *q.first()? & 1;
        if *q.first()? & 6 != 0 {
            return None; // compressed: not ours
        }
        let len = u16::from_le_bytes(q.get(1..3)?.try_into().ok()?) as usize;
        raw.extend_from_slice(q.get(5..5 + len)?);
        q = &q[5 + len..];
        if fin == 1 {
            break;
        }
    }
    let row = w as usize * 4;
    if raw.len() != (row + 1) * h as usize {
        return None;
    }
    let mut px = Vec::with_capacity(row * h as usize);
    for r in raw.chunks_exact(row + 1) {
        if r[0] != 0 {
            return None;
        }
        px.extend_from_slice(&r[1..]);
    }
    Some((w, h, px))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_through_several_stored_blocks() {
        let (w, h, pitch) = (300u32, 70u32, 1204u32);
        let mut img = vec![0u8; (pitch * h) as usize];
        for (i, x) in img.iter_mut().enumerate() {
            *x = (i % 253) as u8;
        }
        let png = encode(&img, w, h, pitch);
        assert_eq!(&png[1..4], b"PNG");
        let (dw, dh, px) = decode(&png).expect("decodes");
        assert_eq!((dw, dh), (w, h));
        for y in 0..h as usize {
            assert_eq!(
                &px[y * w as usize * 4..(y + 1) * w as usize * 4],
                &img[y * pitch as usize..y * pitch as usize + w as usize * 4]
            );
        }
    }

    #[test]
    fn crc_matches_the_standard_check_value() {
        assert_eq!(crc32(&[b"123456789"]), 0xCBF4_3926);
    }
}
