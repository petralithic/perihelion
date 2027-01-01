//! PARAM.SFO, the PS3's key and value file: a game's own (its title and id) and a save's.
//!
//! All little-endian: magic `\0PSF`, version, where the keys and the values start, and the
//! entry count; then an entry each of key offset (u16), format (u16), length, room and value
//! offset (u32); then the keys, NUL-terminated and in alphabetical order; then the values, each
//! padded with zeros to its room.

use std::ffi::CStr;

const MAGIC: [u8; 4] = *b"\0PSF";
const VERSION: [u8; 4] = [1, 1, 0, 0];
const HEADER: usize = 20;
const ENTRY: usize = 16;
/// More entries than any real file has.
const ENTRIES_MAX: usize = 256;

/// Text that need not end in a NUL, and raw bytes.
const BYTES: u16 = 0x0004;
/// Text, its NUL counted in the length.
const TEXT: u16 = 0x0204;
const INT: u16 = 0x0404;

fn u16_at(b: &[u8], at: usize) -> Option<usize> {
    let b = b.get(at..)?.first_chunk()?;
    Some(usize::from(u16::from_le_bytes(*b)))
}

fn u32_at(b: &[u8], at: usize) -> Option<usize> {
    let b = b.get(at..)?.first_chunk()?;
    usize::try_from(u32::from_le_bytes(*b)).ok()
}

/// A PARAM.SFO's entries. One that points outside the file is skipped.
pub struct Psf<'a> {
    entries: Vec<(&'a [u8], u16, &'a [u8])>,
}

impl<'a> Psf<'a> {
    /// None when `file` is not a PARAM.SFO.
    #[must_use]
    pub fn parse(file: &'a [u8]) -> Option<Self> {
        if !file.starts_with(&MAGIC) {
            return None;
        }
        let (keys, values, count) = (u32_at(file, 8)?, u32_at(file, 12)?, u32_at(file, 16)?);
        let (keys, values) = (file.get(keys..)?, file.get(values..)?);
        if count > ENTRIES_MAX {
            return None;
        }
        let index = file.get(HEADER..HEADER + ENTRY * count)?;
        let entry = |e: &'a [u8; ENTRY]| {
            let key = CStr::from_bytes_until_nul(keys.get(u16_at(e, 0)?..)?).ok()?;
            let value = values.get(u32_at(e, 12)?..)?.get(..u32_at(e, 4)?)?;
            Some((key.to_bytes(), u16_at(e, 2)? as u16, value))
        };
        Some(Self {
            entries: index.as_chunks().0.iter().filter_map(entry).collect(),
        })
    }

    fn find(&self, key: &str, format: u16) -> Option<&'a [u8]> {
        self.entries
            .iter()
            .find(|e| e.0 == key.as_bytes() && e.1 == format)
            .map(|e| e.2)
    }

    /// A text value, up to its NUL.
    #[must_use]
    pub fn text(&self, key: &str) -> Option<&'a [u8]> {
        self.find(key, TEXT)
            .map(|v| v.split(|&b| b == 0).next().unwrap_or(v))
    }

    #[must_use]
    pub fn int(&self, key: &str) -> Option<u32> {
        Some(u32::from_le_bytes(self.find(key, INT)?.try_into().ok()?))
    }
}

/// What a title says about a save.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Save<'a> {
    pub directory: &'a [u8],
    pub title: &'a [u8],
    pub subtitle: &'a [u8],
    pub detail: &'a [u8],
    pub attribute: u32,
    pub list_param: &'a [u8],
}

impl Save<'_> {
    /// The save's PARAM.SFO, with the fields the console writes. Text too long for its room is
    /// cut.
    #[must_use]
    pub fn to_psf(&self) -> Vec<u8> {
        // PARAMS holds the console's own data on the save. Only its first byte, always 1, is
        // known to matter.
        let mut params = [0; 1024];
        params[0] = 1;
        let attribute = self.attribute.to_le_bytes();
        // Alphabetical, as in the console's files: key, format, room, value.
        let entries: [(&str, u16, usize, &[u8]); 11] = [
            // An account that isn't registered.
            ("ACCOUNT_ID", BYTES, 16, &[b'0'; 16]),
            ("ATTRIBUTE", INT, 4, &attribute),
            ("CATEGORY", TEXT, 4, b"SD"),
            ("DETAIL", TEXT, 1024, self.detail),
            ("PARAMS", BYTES, 1024, &params),
            ("PARAMS2", BYTES, 12, &[0; 12]),
            ("PARENTAL_LEVEL", INT, 4, &[0; 4]),
            ("SAVEDATA_DIRECTORY", TEXT, 64, self.directory),
            ("SAVEDATA_LIST_PARAM", TEXT, 8, self.list_param),
            ("SUB_TITLE", TEXT, 128, self.subtitle),
            ("TITLE", TEXT, 128, self.title),
        ];
        file_of(&entries)
    }
}

/// What a title says about a data folder it has made, which holds no program.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GameData {
    pub title: Vec<u8>,
    /// The title in the system's languages, from Japanese on. An empty one is left out.
    pub titles: Vec<Vec<u8>>,
    pub id: Vec<u8>,
    pub version: Vec<u8>,
    pub parental_level: u32,
    pub attribute: u32,
    pub resolution: u32,
    pub sound_format: u32,
}

impl GameData {
    /// The folder's PARAM.SFO.
    #[must_use]
    pub fn to_psf(&self) -> Vec<u8> {
        let ints = [
            self.attribute,
            self.parental_level,
            self.resolution,
            self.sound_format,
        ]
        .map(u32::to_le_bytes);
        let keys: Vec<String> = (0..self.titles.len())
            .map(|n| format!("TITLE_{n:02}"))
            .collect();
        let mut entries: Vec<Entry> = vec![
            ("ATTRIBUTE", INT, 4, &ints[0]),
            ("CATEGORY", TEXT, 4, b"GD"),
            ("PARENTAL_LEVEL", INT, 4, &ints[1]),
            ("RESOLUTION", INT, 4, &ints[2]),
            ("SOUND_FORMAT", INT, 4, &ints[3]),
            ("TITLE", TEXT, 128, &self.title),
        ];
        let named = keys.iter().zip(&self.titles).filter(|(_, t)| !t.is_empty());
        entries.extend(named.map(|(k, t)| (k.as_str(), TEXT, 128, &t[..])));
        entries.push(("TITLE_ID", TEXT, 16, &self.id));
        entries.push(("VERSION", TEXT, 8, &self.version));
        file_of(&entries)
    }
}

/// Key, format, room and value.
type Entry<'a> = (&'a str, u16, usize, &'a [u8]);

/// A PARAM.SFO of `entries`, which are in the alphabetical order of their keys. Text too long for
/// its room is cut.
fn file_of(entries: &[Entry]) -> Vec<u8> {
    let (mut index, mut keys, mut values) = (Vec::new(), Vec::new(), Vec::new());
    for (key, format, room, value) in entries.iter().copied() {
        let (key_at, value_at) = (keys.len() as u16, values.len() as u32);
        keys.extend(key.bytes().chain([0]));
        let kept = if format == TEXT {
            &value[..value.len().min(room - 1)]
        } else {
            value
        };
        let len = kept.len() + usize::from(format == TEXT);
        values.extend(kept);
        values.resize(value_at as usize + room, 0);
        index.extend(key_at.to_le_bytes());
        index.extend(format.to_le_bytes());
        for n in [len as u32, room as u32, value_at] {
            index.extend(n.to_le_bytes());
        }
    }
    keys.resize(keys.len().next_multiple_of(4), 0);
    let keys_at = HEADER + index.len();
    let mut file = [MAGIC, VERSION].concat();
    for n in [keys_at, keys_at + keys.len(), entries.len()] {
        file.extend((n as u32).to_le_bytes());
    }
    [file, index, keys, values].concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The files the C wrote (`ps3_psf.h` at `b6e6f834`), by SHA-1. A save made before the
    /// port and one made after it are the same bytes.
    #[test]
    fn a_save_is_written_byte_for_byte_as_before() {
        let long = [b'x'; 1999];
        let cases = [
            (
                Save {
                    directory: b"BCUS98124-SAVE-0",
                    title: b"Ratchet & Clank",
                    subtitle: b"Agorian Arena",
                    detail: b"12:34\n56 %",
                    attribute: 1,
                    list_param: b"7",
                },
                "8311e7e75f89870ab2ba638bab4d5e10fb4d4eb3",
            ),
            (
                Save {
                    directory: b"D",
                    ..Save::default()
                },
                "ade0976562db7c5b3032bffb35dae9ead29070ce",
            ),
            (
                Save {
                    directory: &long,
                    title: &long,
                    subtitle: &long,
                    detail: &long,
                    attribute: u32::MAX,
                    list_param: &long,
                },
                "29bdf8d4ea69b8f64258e99fe1d741d8ee2dbd94",
            ),
            (
                Save {
                    directory: "é".as_bytes(),
                    title: "ラチェ".as_bytes(),
                    subtitle: "®".as_bytes(),
                    attribute: 2,
                    ..Save::default()
                },
                "627bd2fa7b6143e2798a2cfd44004d649ae914d7",
            ),
        ];
        for (save, sha) in cases {
            let file = save.to_psf();
            assert_eq!(sha1_smol::Sha1::from(&file).digest().to_string(), sha);
        }
    }

    #[test]
    fn a_save_reads_back() {
        let save = Save {
            directory: b"D",
            title: b"Title",
            subtitle: b"Sub",
            detail: b"",
            attribute: 1,
            list_param: b"12345678",
        };
        let file = save.to_psf();
        let psf = Psf::parse(&file).unwrap();
        assert_eq!(psf.text("TITLE"), Some(&b"Title"[..]));
        assert_eq!(psf.text("DETAIL"), Some(&b""[..]));
        assert_eq!(psf.text("SAVEDATA_LIST_PARAM"), Some(&b"1234567"[..]));
        assert_eq!(psf.text("CATEGORY"), Some(&b"SD"[..]));
        assert_eq!(psf.int("ATTRIBUTE"), Some(1));
        assert_eq!(psf.text("ATTRIBUTE"), None);
        assert_eq!(psf.text("NONE"), None);
    }

    #[test]
    fn a_data_folders_file_reads_back() {
        let file = GameData {
            title: b"Title".to_vec(),
            titles: vec![Vec::new(), b"English".to_vec()],
            id: b"BCES00301".to_vec(),
            version: b"01.00".to_vec(),
            resolution: 63,
            ..GameData::default()
        }
        .to_psf();
        let psf = Psf::parse(&file).unwrap();
        for (key, want) in [
            ("CATEGORY", Some(&b"GD"[..])),
            ("TITLE", Some(b"Title")),
            ("TITLE_00", None),
            ("TITLE_01", Some(b"English")),
            ("TITLE_ID", Some(b"BCES00301")),
            ("VERSION", Some(b"01.00")),
        ] {
            assert_eq!(psf.text(key), want, "{key}");
        }
        assert_eq!(psf.int("RESOLUTION"), Some(63));
        assert!(psf.entries.is_sorted_by_key(|e| e.0));
    }

    /// Every cut and every byte damaged: no panic, and never a value from outside the file.
    #[test]
    fn a_damaged_file_never_panics() {
        let whole = Save {
            title: b"Title",
            ..Save::default()
        }
        .to_psf();
        let read = |f: &[u8]| {
            Psf::parse(f).map(|p| (p.text("TITLE").map(<[u8]>::len), p.int("ATTRIBUTE")))
        };
        for n in 0..whole.len() {
            read(&whole[..n]);
        }
        assert!(read(&whole[..HEADER - 1]).is_none());
        for i in 0..HEADER + ENTRY * 11 + 200 {
            for v in [0, 0x7F, 0xFF] {
                let mut f = whole.clone();
                f[i] = v;
                read(&f);
            }
        }
    }
}
