//! cellRtc: the clock. A tick is a microsecond since 0001-01-01 00:00 UTC.

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{CELL_EINVAL, CELL_OK, guest};
use crate::local_time;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub mod calendar;

const USEC: u64 = 1_000_000;
/// Seconds from the PS3's epoch to Unix's.
const EPOCH_GAP: u64 = 62_135_596_800;

fn since_unix() -> Duration {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
}

/// A tick moved by a zone's offset from UTC.
const fn shifted(tick: u64, offset_secs: i32) -> u64 {
    tick.wrapping_add_signed(offset_secs as i64 * USEC.cast_signed())
}

pub fn cellRtcGetCurrentTick(tick: u32) -> i32 {
    if tick == 0 {
        return CELL_EINVAL;
    }
    let now = since_unix().as_micros() as u64 + EPOCH_GAP * USEC;
    guest::write(tick, &now.to_be_bytes());
    CELL_OK
}

/// Uses the zone's offset now, whatever date the tick is, as the console does with its time
/// zone and summer time settings.
pub fn cellRtcConvertUtcToLocalTime(utc: u32, local: u32) -> i32 {
    if utc == 0 || local == 0 {
        return CELL_EINVAL;
    }
    let offset = local_time::utc_offset(since_unix().as_secs().cast_signed());
    guest::write(local, &shifted(guest::r64(utc), offset).to_be_bytes());
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    const Y2024: u64 = 63_839_664_000;

    #[test]
    fn the_tick_counts_from_year_one() {
        guest::reset();
        assert_eq!(cellRtcGetCurrentTick(0x100), CELL_OK);
        // Between 2024 and 2100.
        let secs = guest::r64(0x100) / USEC;
        assert!((Y2024..Y2024 + 76 * 31_557_600).contains(&secs), "{secs}");
        assert_eq!(cellRtcGetCurrentTick(0), CELL_EINVAL);
    }

    #[test]
    fn local_time_is_utc_plus_the_offset() {
        guest::reset();
        guest::write(0x100, &(Y2024 * USEC + 7).to_be_bytes());
        assert_eq!(cellRtcConvertUtcToLocalTime(0x100, 0x108), CELL_OK);
        let now = since_unix().as_secs().cast_signed();
        let moved = guest::r64(0x108).cast_signed() - guest::r64(0x100).cast_signed();
        assert_eq!(
            moved,
            i64::from(local_time::utc_offset(now)) * USEC.cast_signed()
        );
        assert_eq!(cellRtcConvertUtcToLocalTime(0, 0x108), CELL_EINVAL);
        assert_eq!(cellRtcConvertUtcToLocalTime(0x100, 0), CELL_EINVAL);
        assert_eq!(shifted(USEC * 7200, -3600), USEC * 3600);
    }
}
