//! Writes a picture as a PNG in the photos folder.
//!
//! `APH_PHOTO_DIR` names the folder; without it, it is `photos` beside the folder the settings
//! file is in (the launcher's data folder), else in the working folder.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use flate2::{Compression, Crc, write::ZlibEncoder};
use perihelion_photo::name;

/// Unix seconds now and the local zone's offset from UTC.
fn local_now() -> (i64, i32) {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(0));
    (now, crate::local_time::utc_offset(now))
}

/// Today as `YYMMDD`, for the stamp; looked up again each minute.
pub fn today_yymmdd() -> u32 {
    /// The minute it was looked up in, and the date.
    static DATE: Mutex<(u64, u32)> = Mutex::new((u64::MAX, 0));
    let minute = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() / 60);
    let mut date = super::lock(&DATE);
    if date.0 != minute {
        let (now, off) = local_now();
        let (y, m, d, ..) = name::civil(now, off);
        let y = u32::try_from(y.rem_euclid(100)).unwrap_or(0);
        *date = (minute, y * 10_000 + m * 100 + d);
    }
    date.1
}

/// The photos folder.
fn folder() -> PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty());
    folder_from(
        var("APH_PHOTO_DIR").map(PathBuf::from),
        var("APH_SETTINGS_FILE").map(PathBuf::from),
    )
}

fn folder_from(set: Option<PathBuf>, settings: Option<PathBuf>) -> PathBuf {
    set.unwrap_or_else(|| {
        settings
            .as_deref()
            .and_then(Path::parent)
            .and_then(Path::parent)
            .unwrap_or_else(|| Path::new(""))
            .join("photos")
    })
}

/// Saves `rgb` (`w` x `h`, 3 bytes a pixel) and says where.
pub fn picture(rgb: &[u8], w: u32, h: u32) -> io::Result<PathBuf> {
    let dir = folder();
    std::fs::create_dir_all(&dir)?;
    let (now, off) = local_now();
    write_in(&dir, now, off, rgb, w, h)
}

fn write_in(dir: &Path, now: i64, off: i32, rgb: &[u8], w: u32, h: u32) -> io::Result<PathBuf> {
    let png = encode(rgb, w, h)?;
    let (mut f, path) = name::claim(dir, "Aphelion", now, off)?;
    let written = f.write_all(&png).and_then(|()| f.sync_all());
    if let Err(e) = written {
        drop(f);
        let _ = std::fs::remove_file(&path); // no half a picture
        return Err(e);
    }
    Ok(path)
}

/// An RGB8 PNG: each row filtered with whichever of Up and Paeth leaves the smaller residual.
fn encode(rgb: &[u8], w: u32, h: u32) -> io::Result<Vec<u8>> {
    let row = w as usize * 3;
    if row == 0 || rgb.len() != row * h as usize {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "wrong size"));
    }
    let mut z = ZlibEncoder::new(Vec::with_capacity(rgb.len() / 2), Compression::new(6));
    let zero = vec![0u8; row];
    let mut prev: &[u8] = &zero;
    let (mut up, mut paeth) = (vec![0u8; row], vec![0u8; row]);
    let cost = |v: &[u8]| -> u64 {
        v.iter()
            .map(|b| u64::from(b.cast_signed().unsigned_abs()))
            .sum()
    };
    for cur in rgb.chunks_exact(row) {
        for i in 0..row {
            let (a, c) = if i >= 3 {
                (cur[i - 3], prev[i - 3])
            } else {
                (0, 0)
            };
            up[i] = cur[i].wrapping_sub(prev[i]);
            paeth[i] = cur[i].wrapping_sub(predict(a, prev[i], c));
        }
        let (kind, best) = if cost(&up) <= cost(&paeth) {
            (2, &up)
        } else {
            (4, &paeth)
        };
        z.write_all(&[kind])?;
        z.write_all(best)?;
        prev = cur;
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut head = Vec::with_capacity(13);
    head.extend(w.to_be_bytes());
    head.extend(h.to_be_bytes());
    head.extend([8, 2, 0, 0, 0]); // 8-bit RGB
    chunk(&mut out, *b"IHDR", &head)?;
    chunk(&mut out, *b"sRGB", &[0])?;
    chunk(&mut out, *b"IDAT", &z.finish()?)?;
    chunk(&mut out, *b"IEND", &[])?;
    Ok(out)
}

/// PNG's Paeth predictor from the left, upper and upper-left bytes.
fn predict(a: u8, b: u8, c: u8) -> u8 {
    let (ia, ib, ic) = (i16::from(a), i16::from(b), i16::from(c));
    let p = ia + ib - ic;
    let (pa, pb, pc) = ((p - ia).abs(), (p - ib).abs(), (p - ic).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn chunk(out: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) -> io::Result<()> {
    let len = u32::try_from(data.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too big"))?;
    out.extend(len.to_be_bytes());
    out.extend(kind);
    out.extend(data);
    let mut crc = Crc::new();
    crc.update(&kind);
    crc.update(data);
    out.extend(crc.sum().to_be_bytes());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    /// Undoes [`encode`] the way any viewer does.
    fn decode(png: &[u8]) -> (u32, u32, Vec<u8>) {
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let be = |o: usize| u32::from_be_bytes(png[o..o + 4].try_into().unwrap());
        let (mut o, mut w, mut h, mut idat) = (8, 0, 0, Vec::new());
        while o < png.len() {
            let n = be(o) as usize;
            let kind = &png[o + 4..o + 8];
            let mut crc = Crc::new();
            crc.update(&png[o + 4..o + 8 + n]);
            assert_eq!(crc.sum(), be(o + 8 + n));
            match kind {
                b"IHDR" => (w, h) = (be(o + 8), be(o + 12)),
                b"IDAT" => idat.extend(&png[o + 8..o + 8 + n]),
                _ => {}
            }
            o += n + 12;
        }
        let mut raw = Vec::new();
        flate2::read::ZlibDecoder::new(&idat[..])
            .read_to_end(&mut raw)
            .unwrap();
        let row = w as usize * 3;
        let mut px = vec![0u8; row * h as usize];
        for y in 0..h as usize {
            let line = &raw[y * (row + 1)..(y + 1) * (row + 1)];
            for i in 0..row {
                let a = if i >= 3 { px[y * row + i - 3] } else { 0 };
                let b = if y > 0 { px[(y - 1) * row + i] } else { 0 };
                let c = if i >= 3 && y > 0 {
                    px[(y - 1) * row + i - 3]
                } else {
                    0
                };
                let p = if line[0] == 2 { b } else { predict(a, b, c) };
                px[y * row + i] = line[i + 1].wrapping_add(p);
            }
        }
        (w, h, px)
    }

    #[test]
    fn a_picture_reads_back_the_same() {
        let (w, h) = (37u32, 19u32);
        let px: Vec<u8> = (0..w * h * 3)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8 ^ (i / 111) as u8)
            .collect();
        assert_eq!(decode(&encode(&px, w, h).unwrap()), (w, h, px));
        assert!(encode(&[0; 5], 1, 2).is_err());
    }

    #[test]
    fn pictures_go_beside_the_data_folder() {
        let s = Path::new("home").join("data").join("settings.txt");
        assert_eq!(
            folder_from(None, Some(s.clone())),
            Path::new("home").join("photos")
        );
        assert_eq!(
            folder_from(Some("mine".into()), Some(s)),
            PathBuf::from("mine")
        );
        assert_eq!(folder_from(None, None), PathBuf::from("photos"));
    }

    #[test]
    fn a_picture_lands_in_its_folder() {
        let dir = std::env::temp_dir().join(format!("photo-save-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = write_in(&dir, 0, 0, &[1, 2, 3, 4, 5, 6], 2, 1).unwrap();
        let got = decode(&std::fs::read(&p).unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(got, (2, 1, vec![1, 2, 3, 4, 5, 6]));
        assert_eq!(p.file_name().unwrap(), "Aphelion_1970-01-01_00-00-00.png");
    }

    #[test]
    fn today_is_a_date() {
        let d = today_yymmdd();
        assert!((1..=12).contains(&(d / 100 % 100)) && (1..=31).contains(&(d % 100)));
    }
}
