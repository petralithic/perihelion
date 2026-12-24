//! `PARAM.PFD`, the console's signed table of a save's protected files, as far as we need it:
//! which files it lists. A save copied from a console brings one along, and we leave it as it
//! is: only a console can sign it, and the tools that sign an edited save start from it.
//!
//! The layout, checked against saves from a console: 32,768 bytes; a 16-byte header (four zero
//! bytes, `PFDB`, a version); 80 bytes of keys; at 0x60 the sizes of the hash table and of the
//! file table and how many files are in it (64 bits each); the hash table, 8 bytes an entry;
//! and the file table, 0x110 bytes an entry with the file's name 8 bytes in.

use super::store::is_plain_name;

pub const SIZE: usize = 0x8000;
const MAGIC: [u8; 8] = *b"\0\0\0\0PFDB";
const COUNTS: usize = 0x60;
const TABLES: usize = 0x78;
const ENTRY: usize = 0x110;
const NAME: std::ops::Range<usize> = 8..8 + 65;

pub fn is_console(file: &[u8]) -> bool {
    file.len() >= SIZE && file.starts_with(&MAGIC)
}

/// The names in a list of ours, one a line, if that is what `text` is.
pub fn lines(text: &[u8]) -> Option<Vec<String>> {
    let text = std::str::from_utf8(text).ok()?;
    let names: Vec<String> = text.lines().map(str::to_owned).collect();
    names
        .iter()
        .all(|n| is_plain_name(n) && !n.contains(char::is_control))
        .then_some(names)
}

/// The files the console signed, without PARAM.SFO, which it always does.
fn signed(file: &[u8]) -> Vec<String> {
    let count = |i: usize| {
        let at = COUNTS + 8 * i;
        let bytes = file.get(at..at + 8)?.try_into().ok()?;
        usize::try_from(u64::from_be_bytes(bytes)).ok()
    };
    let (Some(hashes), Some(room), Some(used)) = (count(0), count(1), count(2)) else {
        return Vec::new();
    };
    let Some(files) = hashes
        .checked_mul(8)
        .and_then(|n| file.get(TABLES..)?.get(n..))
    else {
        return Vec::new();
    };
    files
        .as_chunks::<ENTRY>()
        .0
        .iter()
        .take(used.min(room))
        .filter_map(|e| {
            let name = e[NAME].split(|&b| b == 0).next()?;
            let name = std::str::from_utf8(name).ok()?;
            (is_plain_name(name) && name != super::store::SFO).then(|| name.to_owned())
        })
        .collect()
}

/// The secure files a console's table lists, with those older builds added to it.
pub fn names(file: &[u8]) -> Vec<String> {
    if !is_console(file) {
        return Vec::new();
    }
    let mut names = signed(&file[..SIZE]);
    for name in lines(&file[SIZE..]).unwrap_or_default() {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

/// The console's own bytes and the names after them, when what follows is what older builds
/// added: whole lines (`GAME.SAV`, one a save), each a name a title can give a file.
pub fn added(file: &[u8]) -> Option<(&[u8], Vec<String>)> {
    if file.len() <= SIZE || !is_console(file) || !file.ends_with(b"\n") {
        return None;
    }
    let (whole, rest) = file.split_at(SIZE);
    let names = lines(rest)?;
    names
        .iter()
        .all(|n| n.len() <= 12)
        .then_some((whole, names))
}

/// A made-up console table that signs `names`.
#[cfg(test)]
pub fn made_up(names: &[&str]) -> Vec<u8> {
    let mut f: Vec<u8> = (0..SIZE).map(|i| (i * 31 % 251) as u8 | 0x80).collect();
    f[..8].copy_from_slice(&MAGIC);
    f[8..16].copy_from_slice(&3u64.to_be_bytes());
    for (i, n) in [57, 114, names.len() as u64].into_iter().enumerate() {
        f[COUNTS + 8 * i..][..8].copy_from_slice(&n.to_be_bytes());
    }
    for (i, name) in names.iter().enumerate() {
        let e = &mut f[TABLES + 57 * 8 + i * ENTRY..][NAME];
        e.fill(0);
        e[..name.len()].copy_from_slice(name.as_bytes());
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_console_table_gives_its_names() {
        let f = made_up(&["PARAM.SFO", "GAME.SAV", "OTHER.BIN"]);
        assert_eq!(names(&f), ["GAME.SAV", "OTHER.BIN"]);
        assert_eq!(added(&f), None);
        // As it is in a console's: the second file's name at 0x358.
        assert_eq!(&f[0x358..0x361], b"GAME.SAV\0");

        let mut grown = f.clone();
        grown.extend_from_slice(b"GAME.SAV\nGAME.SAV\r\nNEW\n");
        assert_eq!(names(&grown), ["GAME.SAV", "OTHER.BIN", "NEW"]);
        let lines = ["GAME.SAV", "GAME.SAV", "NEW"].map(str::to_owned).to_vec();
        assert_eq!(added(&grown), Some((f.as_slice(), lines)));

        // Not ours to cut.
        for rest in [
            &b"\0\x01\x02\xFF"[..],
            b"GAME.SAV",
            b"GAME.SAV\n\n",
            b"GAME.SAV\n\0",
            b"../x\n",
            b"FAR_TOO_LONG_A_NAME\n",
        ] {
            assert_eq!(added(&[&f, rest].concat()), None, "{rest:?}");
        }
    }

    #[test]
    fn nonsense_lists_nothing() {
        let mut f = made_up(&["PARAM.SFO", "GAME.SAV"]);
        f[COUNTS..COUNTS + 24].fill(0xFF);
        assert!(names(&f).is_empty());
        assert!(names(&MAGIC).is_empty());
        assert!(names(b"").is_empty());
        assert_eq!(lines(b"GAME.SAV\nB\n").unwrap(), ["GAME.SAV", "B"]);
    }
}
