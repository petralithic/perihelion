//! Ticks as dates, and back.
//!
//! `CellRtcDateTime` is `u16 year, month, day, hour, minute, second; u32 microsecond`. The
//! structures and behaviour are those of this repository's earlier C cellRtc.

use super::{EPOCH_GAP, USEC, guest, shifted, since_unix};
use crate::hle::{CELL_EINVAL, CELL_OK};
use crate::local_time;

const DAY: u64 = 86_400;
/// Days in the calendar's cycle of 400 years.
const CYCLE: u64 = 146_097;

const fn leap(year: u32) -> bool {
    year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400))
}

/// 0 for a month there isn't.
const fn days_in_month(year: u32, month: u32) -> u32 {
    match month {
        2 => 28 + leap(year) as u32,
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => 0,
    }
}

/// Days from 0001-01-01 to January 1 of `year`.
const fn days_before(year: u32) -> u64 {
    let y = year as u64 - 1;
    y * 365 + y / 4 - y / 100 + y / 400
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Date {
    /// Year, month, day, hour, minute, second.
    parts: [u16; 6],
    usec: u32,
}

impl Date {
    fn of(tick: u64) -> Self {
        let (secs, usec) = (tick / USEC, (tick % USEC) as u32);
        let (days, clock) = (secs / DAY, secs % DAY);
        // An estimate that is never too late, then the year itself.
        let mut year = (days * 400 / CYCLE) as u32;
        year = year.max(1);
        while days_before(year + 1) <= days {
            year += 1;
        }
        let mut day = (days - days_before(year)) as u32;
        let mut month = 1;
        while day >= days_in_month(year, month) {
            day -= days_in_month(year, month);
            month += 1;
        }
        Self {
            parts: [
                year as u16,
                month as u16,
                day as u16 + 1,
                (clock / 3600) as u16,
                (clock / 60 % 60) as u16,
                (clock % 60) as u16,
            ],
            usec,
        }
    }

    /// None when it is no date.
    fn tick(self) -> Option<u64> {
        let [year, month, day, hour, minute, second] = self.parts.map(u32::from);
        let ok = (1..=9999).contains(&year)
            && (1..=days_in_month(year, month)).contains(&day)
            && hour < 24
            && minute < 60
            && second < 60
            && u64::from(self.usec) < USEC;
        ok.then(|| {
            let days = days_before(year)
                + (1..month)
                    .map(|m| u64::from(days_in_month(year, m)))
                    .sum::<u64>()
                + u64::from(day - 1);
            let clock = u64::from(hour * 3600 + minute * 60 + second);
            (days * DAY + clock) * USEC + u64::from(self.usec)
        })
    }

    fn read(at: u32) -> Self {
        Self {
            parts: std::array::from_fn(|i| guest::r16(at + 2 * i as u32)),
            usec: guest::r32(at + 12),
        }
    }

    fn write(self, at: u32) {
        for (i, v) in (0..).zip(self.parts) {
            guest::w16(at + 2 * i, v);
        }
        guest::w32(at + 12, self.usec);
    }
}

pub fn cellRtcGetCurrentClockLocalTime(date: u32) -> i32 {
    if date == 0 {
        return CELL_EINVAL;
    }
    let now = since_unix();
    let tick = now.as_micros() as u64 + EPOCH_GAP * USEC;
    let offset = local_time::utc_offset(now.as_secs().cast_signed());
    Date::of(shifted(tick, offset)).write(date);
    CELL_OK
}

/// With the zone's offset now, as `cellRtcConvertUtcToLocalTime`, which it undoes.
pub fn cellRtcConvertLocalTimeToUtc(local: u32, utc: u32) -> i32 {
    if local == 0 || utc == 0 {
        return CELL_EINVAL;
    }
    let offset = local_time::utc_offset(since_unix().as_secs().cast_signed());
    guest::w64(utc, shifted(guest::r64(local), -offset));
    CELL_OK
}

/// 0 for a month there isn't.
pub const fn cellRtcGetDaysInMonth(year: i32, month: i32) -> i32 {
    if year < 1 || month < 1 {
        return 0;
    }
    days_in_month(year.cast_unsigned(), month.cast_unsigned()).cast_signed()
}

/// The date of a tick.
pub fn cellRtcSetTick(date: u32, tick: u32) -> i32 {
    if date == 0 || tick == 0 {
        return CELL_EINVAL;
    }
    Date::of(guest::r64(tick)).write(date);
    CELL_OK
}

/// The tick of a date.
pub fn cellRtcGetTick(date: u32, tick: u32) -> i32 {
    if date == 0 || tick == 0 {
        return CELL_EINVAL;
    }
    let Some(t) = Date::read(date).tick() else {
        return CELL_EINVAL;
    };
    guest::w64(tick, t);
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_dates() {
        for (secs, parts) in [
            (0, [1, 1, 1, 0, 0, 0]),
            (EPOCH_GAP - 1, [1969, 12, 31, 23, 59, 59]),
            (EPOCH_GAP, [1970, 1, 1, 0, 0, 0]),
            (EPOCH_GAP + 951_782_400, [2000, 2, 29, 0, 0, 0]),
            (EPOCH_GAP + 1_709_210_096, [2024, 2, 29, 12, 34, 56]),
        ] {
            let date = Date { parts, usec: 7 };
            assert_eq!(Date::of(secs * USEC + 7), date);
            assert_eq!(date.tick(), Some(secs * USEC + 7));
        }
    }

    /// Every day of 800 years, in order.
    #[test]
    fn every_day_round_trips() {
        let (mut year, mut month, mut day) = (1601, 1, 1);
        for days in days_before(1601)..days_before(2401) {
            let d = Date::of(days * DAY * USEC);
            assert_eq!(d.parts[..3], [year, month, day]);
            assert_eq!(d.tick(), Some(days * DAY * USEC));
            day += 1;
            if u32::from(day) > days_in_month(year.into(), month.into()) {
                (month, day) = (month + 1, 1);
            }
            if month > 12 {
                (year, month) = (year + 1, 1);
            }
        }
        assert_eq!(year, 2401);
    }

    #[test]
    fn what_is_no_date_has_no_tick() {
        guest::reset();
        let good = Date::of(63_839_664_000 * USEC);
        good.write(0x100);
        assert_eq!(cellRtcGetTick(0x100, 0x200), CELL_OK);
        assert_eq!(guest::r64(0x200), 63_839_664_000 * USEC);
        for (field, v) in [(0, 0), (1, 0), (1, 13), (2, 0), (2, 32), (3, 24), (5, 60)] {
            good.write(0x100);
            guest::w16(0x100 + 2 * field, v);
            assert_eq!(cellRtcGetTick(0x100, 0x200), CELL_EINVAL, "{field} {v}");
        }
        assert_eq!(cellRtcGetDaysInMonth(1900, 2), 28);
        assert_eq!(cellRtcGetDaysInMonth(2000, 2), 29);
        assert_eq!(cellRtcGetDaysInMonth(2013, 13), 0);
        assert_eq!(cellRtcGetDaysInMonth(2013, -1), 0);
    }

    #[test]
    fn local_time_goes_there_and_back() {
        guest::reset();
        guest::w64(0x100, 63_839_664_000 * USEC + 9);
        super::super::cellRtcConvertUtcToLocalTime(0x100, 0x108);
        assert_eq!(cellRtcConvertLocalTimeToUtc(0x108, 0x110), CELL_OK);
        assert_eq!(guest::r64(0x110), guest::r64(0x100));

        super::super::cellRtcGetCurrentTick(0x100);
        super::super::cellRtcConvertUtcToLocalTime(0x100, 0x108);
        assert_eq!(cellRtcGetCurrentClockLocalTime(0x120), CELL_OK);
        assert_eq!(cellRtcGetTick(0x120, 0x110), CELL_OK);
        assert!(guest::r64(0x110).abs_diff(guest::r64(0x108)) < 60 * USEC);
    }
}
