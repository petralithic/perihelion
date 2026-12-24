//! The host's time zone.

/// The local date and time now for a file's name: `2026-12-22-191500`.
#[must_use]
pub fn stamp() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(0));
    stamp_of(now, utc_offset(now))
}

fn stamp_of(unix: i64, offset: i32) -> String {
    let (y, m, d, h, min, s) = perihelion_photo::name::civil(unix, offset);
    format!("{y:04}-{m:02}-{d:02}-{h:02}{min:02}{s:02}")
}

/// The local zone's offset from UTC at `unix` seconds, in seconds, daylight saving included.
#[cfg(unix)]
#[must_use]
pub fn utc_offset(unix: i64) -> i32 {
    let t: libc::time_t = unix;
    // SAFETY: localtime_r reads `t` and fills `tm`, both live here.
    unsafe {
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&raw const t, &raw mut tm).is_null() {
            return 0;
        }
        i32::try_from(tm.tm_gmtoff).unwrap_or(0)
    }
}

/// The local zone's offset from UTC at `unix` seconds, in seconds, daylight saving included.
#[cfg(windows)]
#[must_use]
pub fn utc_offset(unix: i64) -> i32 {
    /// The CRT's `struct tm`.
    #[repr(C)]
    #[derive(Default)]
    struct Tm {
        sec: i32,
        min: i32,
        hour: i32,
        mday: i32,
        mon: i32,
        year: i32,
        wday: i32,
        yday: i32,
        isdst: i32,
    }
    unsafe extern "C" {
        fn _localtime64_s(tm: *mut Tm, t: *const i64) -> i32;
        fn _mkgmtime64(tm: *mut Tm) -> i64;
    }
    let mut tm = Tm::default();
    // SAFETY: the first call fills `tm`, the second reads it.
    unsafe {
        if _localtime64_s(&raw mut tm, &raw const unix) != 0 {
            return 0;
        }
        i32::try_from(_mkgmtime64(&raw mut tm) - unix).unwrap_or(0)
    }
}

/// No zone to ask: UTC.
#[cfg(not(any(unix, windows)))]
#[must_use]
pub const fn utc_offset(_unix: i64) -> i32 {
    0
}

#[cfg(all(test, unix, not(target_os = "android")))]
mod tests {
    use super::{stamp_of, utc_offset};
    use std::process::Command;

    #[test]
    fn a_stamp_is_the_local_time() {
        assert_eq!(stamp_of(1_705_320_000, 0), "2024-01-15-120000");
        assert_eq!(stamp_of(1_705_320_000, -5 * 3600), "2024-01-15-070000");
    }

    const JANUARY: i64 = 1_705_320_000;
    const JULY: i64 = 1_721_044_800;

    /// Summer time counts: cellRtc.c asked `mktime` for the difference and lost the hour. `TZ`
    /// is the whole process's, so a child of this test binary runs each zone.
    #[test]
    fn offsets_follow_the_zone_and_its_summer_time() {
        const CHILD: &str = "PH_TEST_UTC_OFFSET";
        if let Ok(want) = std::env::var(CHILD) {
            let got = format!("{} {}", utc_offset(JANUARY), utc_offset(JULY));
            assert_eq!(got, want);
            return;
        }
        for (tz, want) in [
            ("UTC0", "0 0"),
            ("PST8PDT,M3.2.0,M11.1.0", "-28800 -25200"),
            ("NPT-5:45", "20700 20700"),
            ("LHST-10:30LHDT-11,M10.1.0,M4.1.0", "39600 37800"),
        ] {
            let ok = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "local_time::tests::offsets_follow_the_zone_and_its_summer_time",
                ])
                .env("TZ", tz)
                .env(CHILD, want)
                .output()
                .unwrap();
            assert!(
                ok.status.success(),
                "{tz}: {}",
                String::from_utf8_lossy(&ok.stdout)
            );
        }
    }
}
