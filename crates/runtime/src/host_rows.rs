//! The settings file's rewrite the menu saves with ([`rewrite_settings`]): each key replaces its
//! own line (or the commented `#KEY=` template line of the shipped file), later duplicates of a
//! key go, and keys the file never had are appended under a header. The menu's rows are
//! [`crate::host_ui::items`].

use std::ffi::c_char;

/// The header keys the file never had are appended under.
pub const HEADER: &str = "# --- Set from the in-game Settings menu (F1 / Esc) ---";

/// A `KEY=value` line's key.
fn key_of(l: &str) -> &str {
    l.split_once('=').map_or(l, |(k, _)| k)
}

/// `text` (a settings file) with each of `kv`'s `KEY=value` lines in place: the first line for
/// a key (`KEY=` or the commented `#KEY=`) takes the value and later duplicates go (a commented
/// duplicate stays); keys it never had are appended under [`HEADER`]. Keeps the file's line
/// endings (CRLF when it has any). A key `kv` gives twice takes its last value.
#[must_use]
pub fn rewrite_settings(text: &str, kv: &[String]) -> String {
    String::from_utf8(rewrite_settings_bytes(text.as_bytes(), kv)).unwrap_or_default()
}

/// [`rewrite_settings`] on the file's bytes: lines it doesn't touch stay byte for byte, so a
/// file saved in another encoding (an ANSI `NAME=Müller` from Notepad) keeps them.
#[must_use]
pub fn rewrite_settings_bytes(text: &[u8], kv: &[String]) -> Vec<u8> {
    let nl: &[u8] = if text.windows(2).any(|w| w == b"\r\n") {
        b"\r\n"
    } else {
        b"\n"
    };
    let mut seen = std::collections::HashSet::new();
    let mut kv: Vec<&str> = kv
        .iter()
        .rev()
        .map(String::as_str)
        .filter(|l| seen.insert(key_of(l)))
        .collect();
    kv.reverse();
    let keys: Vec<&[u8]> = kv.iter().map(|l| key_of(l).as_bytes()).collect();
    let mut done = vec![false; kv.len()];
    let mut out = Vec::with_capacity(text.len() + 64 * kv.len());
    let mut rest = text;
    while !rest.is_empty() {
        let (line, ended, next) = match rest.iter().position(|&c| c == b'\n') {
            Some(e) => (&rest[..e], true, &rest[e + 1..]),
            None => (rest, false, &[][..]),
        };
        let body = line.strip_suffix(b"\r").unwrap_or(line);
        let bare = body.strip_prefix(b"#").unwrap_or(body);
        let hit = keys.iter().position(|k| {
            bare.strip_prefix(*k)
                .is_some_and(|after| after.first() == Some(&b'='))
        });
        match hit {
            Some(i) if !done[i] => {
                out.extend_from_slice(kv[i].as_bytes());
                out.extend_from_slice(nl);
                done[i] = true;
            }
            Some(_) if body.starts_with(b"#") => {
                out.extend_from_slice(body);
                out.extend_from_slice(nl);
            }
            Some(_) => {}
            None => {
                out.extend_from_slice(body);
                if ended {
                    out.extend_from_slice(nl);
                }
            }
        }
        rest = next;
    }
    let mut header = false;
    for (line, _) in kv.iter().zip(&done).filter(|(_, d)| !**d) {
        if !header {
            header = true;
            out.extend_from_slice(nl);
            out.extend_from_slice(HEADER.as_bytes());
            out.extend_from_slice(nl);
        }
        out.extend_from_slice(line.as_bytes());
        out.extend_from_slice(nl);
    }
    out
}

/// Copies `s` into `out` (`cap` bytes) NUL-terminated, cut at a char boundary.
///
/// # Safety
/// `out` is null or points at `cap` writable bytes.
pub(crate) unsafe fn put(s: &str, out: *mut c_char, cap: usize) -> i32 {
    if out.is_null() || cap == 0 {
        return 0;
    }
    let mut n = s.len().min(cap - 1);
    while !s.is_char_boundary(n) {
        n -= 1;
    }
    // SAFETY: the caller passes `cap` writable bytes; `n < cap`.
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr().cast::<c_char>(), out, n);
        *out.add(n) = 0;
    }
    1
}

/// [`rewrite_settings_bytes`] of the file at `path` (empty when missing), written beside it,
/// flushed to disk and renamed over, so a crash or power cut leaves the old file or the new one.
///
/// # Errors
/// When the file is there but can't be read (locked, no access) or is over 1 MiB: writing then
/// would drop every line the menu doesn't set. Also when the new file can't be written or
/// renamed.
pub fn save_file(path: &std::path::Path, kv: &[String]) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind, Write};
    let old = match std::fs::metadata(path) {
        Err(e) if e.kind() == ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(e),
        Ok(m) if m.len() >= 1 << 20 => {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "settings file over 1 MiB",
            ));
        }
        Ok(_) => std::fs::read(path)?,
    };
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp);
    let write = || -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&rewrite_settings_bytes(&old, kv))?;
        f.sync_all()
    };
    write()
        .and_then(|()| std::fs::rename(&tmp, path))
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })?;
    // The rename itself on disk too (ext4, f2fs): else a power cut can leave an empty file.
    #[cfg(unix)]
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        let _ = std::fs::File::open(dir).and_then(|d| d.sync_all());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rewrite_matches_the_menus_rules() {
        let kv = ["A=1".to_string(), "B=2".to_string(), "C=3".to_string()];
        let text = "# notes\r\n#A=0\r\nB=9\r\nX=5\r\nB=8\r\n#B=7\r\n";
        assert_eq!(
            rewrite_settings(text, &kv),
            format!("# notes\r\nA=1\r\nB=2\r\nX=5\r\n#B=7\r\n\r\n{HEADER}\r\nC=3\r\n")
        );
        // A key is matched whole: AB= isn't A=.
        assert_eq!(
            rewrite_settings("AB=1", &kv[..1]),
            format!("AB=1\n{HEADER}\nA=1\n")
        );
        assert_eq!(rewrite_settings("", &[]), "");
    }

    #[test]
    fn rewrite_keeps_other_bytes_and_takes_a_repeated_keys_last_value() {
        let kv = ["A=1".to_string(), "A=0".to_string()];
        assert_eq!(
            rewrite_settings_bytes(b"NAME=M\xfcller\nA=5\n", &kv),
            b"NAME=M\xfcller\nA=0\n"
        );
    }

    #[test]
    fn save_file_refuses_an_unreadable_file() {
        let d = std::env::temp_dir().join(format!("ph-host-rows-dir-{}", std::process::id()));
        std::fs::create_dir_all(d.join("settings.txt")).unwrap();
        // A directory reads as an error other than NotFound: nothing is written over it.
        assert!(save_file(&d.join("settings.txt"), &["A=1".to_string()]).is_err());
        assert!(d.join("settings.txt").is_dir());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn save_file_writes_and_renames() {
        let d = std::env::temp_dir().join(format!("ph-host-rows-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let f = d.join("settings.txt");
        std::fs::write(&f, "A=0\n").unwrap();
        save_file(&f, &["A=1".to_string()]).unwrap();
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "A=1\n");
        assert!(!d.join("settings.txt.tmp").exists());
        let _ = std::fs::remove_dir_all(&d);
    }
}
