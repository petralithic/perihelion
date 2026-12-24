//! `[save-flags]`: a log of the story flags in A Crack in Time's saves (files that start
//! `IGSD`), to find how a save went wrong.
//!
//! The level scripts' table is a chain of entries, `name\0`, a type and a value. A story flag
//! never goes back to false; one save did, and its story had no way on. Each save is compared
//! with the one read or written before it.

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

const MAGIC: &[u8] = b"IGSD";
/// The table comes after the file's header.
const START: usize = 0x100;
const NAME_MAX: usize = 47;

type Flags = BTreeMap<String, bool>;

static LAST: Mutex<Option<Flags>> = Mutex::new(None);

const fn in_name(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// The entry at `at`: its end, and its name and value when it is a flag.
fn entry(file: &[u8], at: usize) -> Option<(usize, Option<(String, bool)>)> {
    let rest = &file[at..];
    let n = rest
        .iter()
        .take(NAME_MAX)
        .take_while(|b| in_name(**b))
        .count();
    if n < 3 || rest[0].is_ascii_digit() || rest.get(n) != Some(&0) {
        return None;
    }
    let value = n + 2;
    match rest.get(n + 1)? {
        1 => {
            let on = *rest.get(value).filter(|v| **v <= 1)? == 1;
            let name = String::from_utf8_lossy(&rest[..n]).into_owned();
            Some((at + value + 1, Some((name, on))))
        }
        3 => Some((at + value + 4, None)), // a number
        4 => {
            // Text: its length, then as many bytes.
            let len = u32::from_be_bytes(*rest.get(value..)?.first_chunk()?);
            (len < 256).then_some((at + value + 4 + len as usize, None))
        }
        _ => None,
    }
}

/// The flags in the longest unbroken chain of entries: bytes elsewhere can look like one.
fn flags(file: &[u8]) -> Flags {
    let (mut best, mut best_len) = (Flags::new(), 0);
    let mut at = START;
    while at < file.len() {
        let (mut run, mut len) = (Flags::new(), 0);
        while at < file.len()
            && let Some((end, flag)) = entry(file, at)
        {
            run.extend(flag);
            len += 1;
            at = end;
        }
        if len > best_len {
            (best, best_len) = (run, len);
        }
        // On to the start of the next name.
        at += file
            .get(at..)
            .map_or(1, |r| r.iter().take_while(|b| in_name(**b)).count() + 1);
    }
    best
}

/// What changed from `old` to `new`: the flags now true, and those no longer.
fn changes<'a>(old: &'a Flags, new: &'a Flags) -> (Vec<&'a str>, Vec<&'a str>) {
    let gained = |a: &'a Flags, b: &'a Flags| {
        b.iter()
            .filter(|(n, on)| **on && a.get(*n) != Some(&true))
            .map(|(n, _)| n.as_str())
            .collect()
    };
    (gained(old, new), gained(new, old))
}

/// Notes a file just read or written.
pub fn note(file: &[u8], written: bool) {
    if !file.starts_with(MAGIC) {
        return;
    }
    let new = flags(file);
    let mut last = LAST.lock().unwrap_or_else(PoisonError::into_inner);
    match &*last {
        Some(old) if written => {
            let (gained, lost) = changes(old, &new);
            if !gained.is_empty() {
                eprintln!("[save-flags] save: +{}", gained.join(" +"));
            }
            for name in lost {
                eprintln!("[save-flags] WARNING {name}: no longer true");
            }
        }
        Some(_) => {}
        None => eprintln!("[save-flags] {} story flags", new.len()),
    }
    *last = Some(new);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(entries: &[u8]) -> Vec<u8> {
        let mut f = b"IGSD".to_vec();
        f.resize(START, 0);
        f.extend(b"stray\0\x01\x01\xFF\xFF"); // looks like an entry, alone
        f.extend(entries);
        f.extend([0xFF; 8]);
        f
    }

    #[test]
    fn the_longest_chain_is_the_table() {
        let f = file(
            b"met_clank\0\x01\x01bolts\0\x03\0\0\0\x07place\0\x04\0\0\0\x05arena\
              boss_dead\0\x01\0level2_open\0\x01\x01",
        );
        let want = [
            ("met_clank", true),
            ("boss_dead", false),
            ("level2_open", true),
        ];
        assert_eq!(flags(&f), want.map(|(n, on)| (n.to_owned(), on)).into());
    }

    #[test]
    fn a_flag_that_goes_back_is_reported() {
        let old = flags(&file(b"aaa\0\x01\x01bbb\0\x01\0ccc\0\x01\x01"));
        let new = flags(&file(b"aaa\0\x01\0bbb\0\x01\x01ddd\0\x01\0"));
        assert_eq!(changes(&old, &new), (vec!["bbb"], vec!["aaa", "ccc"]));
    }

    #[test]
    fn cut_files_do_not_panic() {
        let f = file(b"place\0\x04\0\0\0\x05arenabbb\0\x01\x01num\0\x03\0\0\0\0");
        for n in 0..=f.len() {
            flags(&f[..n]);
        }
    }
}
