//! Picture file names: `<prefix>_<YYYY-MM-DD>_<HH-MM-SS>.png`, with `_2`, `_3`... when two
//! pictures land in the same second.

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

/// The civil date and time of `unix` seconds, shifted by `offset` seconds (the local zone).
#[must_use]
#[allow(
    clippy::many_single_char_names,
    reason = "the published algorithm's names"
)]
pub fn civil(unix: i64, offset: i32) -> (i64, u32, u32, u32, u32, u32) {
    let t = unix + i64::from(offset);
    let days = t.div_euclid(86_400);
    let secs = t.rem_euclid(86_400) as u32;
    // Days to a proleptic Gregorian date, from Howard Hinnant's `civil_from_days`.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d, secs / 3600, secs / 60 % 60, secs % 60)
}

/// The file name for a picture taken at `unix` seconds in a zone `offset` seconds from UTC.
#[must_use]
pub fn file_name(prefix: &str, unix: i64, offset: i32) -> String {
    let (y, mo, d, h, mi, s) = civil(unix, offset);
    format!("{prefix}_{y:04}-{mo:02}-{d:02}_{h:02}-{mi:02}-{s:02}.png")
}

/// A new, empty file in `dir` for a picture, and its path. Creating it claims the name, so two
/// pictures saved at once never share one.
///
/// # Errors
/// When `dir` can't be written.
pub fn claim(dir: &Path, prefix: &str, unix: i64, offset: i32) -> io::Result<(File, PathBuf)> {
    let base = file_name(prefix, unix, offset);
    let stem = base.trim_end_matches(".png");
    let mut path = dir.join(&base);
    let mut n = 2u32;
    loop {
        match File::create_new(&path) {
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists && n < 10_000 => {
                path = dir.join(format!("{stem}_{n}.png"));
                n += 1;
            }
            r => return r.map(|f| (f, path)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_dates() {
        assert_eq!(civil(0, 0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(civil(951_782_400, 0), (2000, 2, 29, 0, 0, 0));
        assert_eq!(civil(1_798_243_199, 0), (2026, 12, 25, 23, 59, 59));
        assert_eq!(civil(-1, 0), (1969, 12, 31, 23, 59, 59));
    }

    #[test]
    fn the_zone_moves_the_day() {
        // 2026-12-21 03:00 UTC is still the 20th in New York (UTC-5).
        assert_eq!(civil(1_797_822_000, -5 * 3600), (2026, 12, 20, 22, 0, 0));
    }

    #[test]
    fn names_sort_by_time() {
        let a = file_name("Aphelion", 1_797_822_000, 0);
        let b = file_name("Aphelion", 1_797_822_061, 0);
        assert_eq!(a, "Aphelion_2026-12-21_03-00-00.png");
        assert!(a < b);
    }

    #[test]
    fn pictures_in_the_same_second_each_get_a_file() {
        let dir = std::env::temp_dir().join(format!("photo-name-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let names = std::sync::Mutex::new(std::collections::BTreeSet::new());
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    names
                        .lock()
                        .unwrap()
                        .insert(claim(&dir, "T", 0, 0).unwrap().1)
                });
            }
        });
        let names = names.into_inner().unwrap();
        assert_eq!(names.len(), 8);
        assert!(names.contains(&dir.join("T_1970-01-01_00-00-00_2.png")));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
