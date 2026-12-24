//! The FPS counter's modes and its compact line (`APH_FPS`, Settings > General > FPS counter,
//! F3 in play).
//!
//! Off, compact or full. Compact is one short line in the top-left corner, the frame rate and
//! the frame time over the last 10 s, in a box a little larger than the text. Full is the
//! summary line with the lows and the three graphs (`host_draw.rs`). F3 cycles
//! off, compact, full and back to off; the Settings menu row goes the same way.
//!
//! The C side (`libs/video/rsx_host_ui.c`) keeps the frame-interval rings and draws the
//! [`Op`]s [`compact_layout`] returns with its overlay font; the modes, their names, the text
//! and the compact layout are here.

use crate::msg_dialog::{Font, Op};

/// What the counter shows. The discriminants are the `APH_FPS` setting values, so a
/// settings.txt from before compact existed (0 or 1) reads as it did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Off = 0,
    Full = 1,
    Compact = 2,
}

impl Mode {
    /// From an `APH_FPS` value: `2` or `compact` compact, `0`, empty or `off` off, anything
    /// else (`1`, `on`, `full`, another number) full, as any non-zero value was before.
    #[must_use]
    pub fn parse(text: &str) -> Self {
        match text.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" => Self::Off,
            "2" | "compact" => Self::Compact,
            _ => Self::Full,
        }
    }

    /// From the value the C side keeps (`rsx_host_options.fps`).
    #[must_use]
    pub const fn from_setting(v: i32) -> Self {
        match v {
            0 => Self::Off,
            2 => Self::Compact,
            _ => Self::Full,
        }
    }

    /// The `APH_FPS` value.
    #[must_use]
    pub const fn setting(self) -> i32 {
        self as i32
    }

    /// The next mode for `dir` > 0 (F3, Right in the menu): off, compact, full, off. `dir` < 0
    /// goes the other way.
    #[must_use]
    pub const fn next(self, dir: i32) -> Self {
        const ORDER: [Mode; 3] = [Mode::Off, Mode::Compact, Mode::Full];
        let i = match self {
            Self::Off => 0,
            Self::Compact => 1,
            Self::Full => 2,
        };
        ORDER[if dir < 0 { (i + 2) % 3 } else { (i + 1) % 3 }]
    }

    /// The name the Settings menu shows.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Compact => "Compact (FPS and frame time)",
            Self::Full => "Full (lows and graphs)",
        }
    }
}

/// The full counter's summary line, or `None`'s placeholder before the first frames.
#[must_use]
pub fn full_text(stats: Option<Stats>) -> String {
    stats.map_or_else(
        || "-- FPS".to_owned(),
        |s| {
            format!(
                "{:.0} FPS  {:.1} ms  1% low {:.0}  0.1% low {:.0}",
                s.avg, s.ms, s.low1, s.low01
            )
        },
    )
}

/// The compact line.
#[must_use]
pub fn compact_text(stats: Option<Stats>) -> String {
    stats.map_or_else(
        || "-- FPS  -- ms".to_owned(),
        |s| format!("{:.0} FPS  {:.1} ms", s.avg, s.ms),
    )
}

/// The last 10 s of frames: average frame rate and frame time, and the 1% and 0.1% lows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stats {
    pub avg: f32,
    pub ms: f32,
    pub low1: f32,
    pub low01: f32,
}

/// The compact counter: a dark box in the top-left corner and the line in it, the box padded
/// by a third of the font size around the text.
#[must_use]
pub fn compact_layout(f: &Font, text: &str) -> [Op; 2] {
    let text = if text.is_empty() {
        compact_text(None)
    } else {
        text.to_owned()
    };
    let pad = f.px / 3.0;
    let (x, y) = (pad * 1.5, pad);
    let w = f.width(&text);
    [
        Op::Rect {
            x0: 0.0,
            y0: 0.0,
            x1: x + w + pad * 1.5,
            y1: y + f.line_h + pad,
            rgba: rgba(0, 0, 0, 170),
        },
        Op::Text {
            x,
            y,
            text,
            rgba: rgba(255, 230, 120, 255),
        },
    ]
}

/// The frames the counter, the lows graph, the pacing hint and the `[perf]` line read: the
/// newest frame intervals back to 10 s (at most the ring's length of them), summed.
///
/// The lows are the frame rate over the slowest 1% (0.1%) of frames, as the headless
/// benchmark computes them. Only that slowest 1% is put in order (a partial select, then a
/// sort of those few), not the whole window.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Window {
    /// Frames in the window.
    pub n: u32,
    /// Their total, ms.
    pub sum_ms: f64,
    /// Average frame rate.
    pub avg: f32,
    /// Average frame time, ms.
    pub mean_ms: f32,
    /// The 1% and 0.1% lows, FPS.
    pub low1: f32,
    pub low01: f32,
    /// The frame time 1% of frames reach, ms.
    pub p99_ms: f32,
    /// The slowest frame, ms.
    pub worst_ms: f32,
    /// Frames slower than 30 FPS (over 33.4 ms).
    pub over_33ms: u32,
}

impl Window {
    /// The window over `ring`, a ring of frame intervals (ms) that `count` frames have been
    /// written into, the newest at `(count - 1) % ring.len()`. `count` wraps, as the C side's
    /// `unsigned` does; the ring's length divides 2^32.
    #[must_use]
    pub fn of(ring: &[f32], count: u32) -> Self {
        let len = ring.len().min(count as usize);
        let mut v = Vec::with_capacity(len);
        let mut sum = 0.0f64;
        for i in 0..len {
            if sum >= 10_000.0 {
                break;
            }
            #[allow(
                clippy::cast_possible_truncation,
                reason = "i < ring.len() <= u32::MAX"
            )]
            let at = count.wrapping_sub(1).wrapping_sub(i as u32) as usize % ring.len();
            v.push(ring[at]);
            sum += f64::from(ring[at]);
        }
        #[allow(clippy::cast_possible_truncation, reason = "v.len() <= ring.len()")]
        let n = v.len() as u32;
        if n == 0 || sum <= 0.0 {
            return Self {
                n,
                sum_ms: sum,
                worst_ms: v.iter().copied().fold(0.0, f32::max),
                ..Self::default()
            };
        }
        let slow = n.div_ceil(100) as usize;
        if slow < v.len() {
            v.select_nth_unstable_by(slow - 1, |a, b| b.total_cmp(a));
        }
        v[..slow].sort_unstable_by(|a, b| b.total_cmp(a));
        let tail = |k: usize| {
            let s: f64 = v[..k].iter().copied().map(f64::from).sum();
            #[allow(clippy::cast_precision_loss, reason = "k is a frame count")]
            if s > 0.0 { k as f64 * 1000.0 / s } else { 0.0 }
        };
        #[allow(clippy::cast_possible_truncation, reason = "display values")]
        Self {
            n,
            sum_ms: sum,
            avg: (f64::from(n) * 1000.0 / sum) as f32,
            mean_ms: (sum / f64::from(n)) as f32,
            low1: tail(slow) as f32,
            low01: tail(n.div_ceil(1000) as usize) as f32,
            p99_ms: v[(n as usize - 1) / 100],
            worst_ms: v[0],
            #[allow(clippy::cast_possible_truncation, reason = "<= n")]
            over_33ms: v.iter().filter(|&&d| d > 33.4).count() as u32,
        }
    }

    /// The `[perf]` log line (every 10 s): the window's numbers in logfmt, then the host's
    /// `extra` fields (each with its leading space), so a log alone says how the game ran.
    #[must_use]
    pub fn perf_line(&self, extra: &str) -> String {
        format!(
            "[perf] window_s=10 fps_avg={:.1} fps_low1={:.1} fps_low01={:.1} frame_mean_ms={:.2} frame_p99_ms={:.2} frame_worst_ms={:.1} frames_over_33ms={} frames={}{extra}",
            self.avg,
            self.low1,
            self.low01,
            self.sum_ms / f64::from(self.n.max(1)),
            self.p99_ms,
            self.worst_ms,
            self.over_33ms,
            self.n,
        )
    }
}

const fn rgba(r: u32, g: u32, b: u32, a: u32) -> u32 {
    r | (g << 8) | (b << 16) | (a << 24)
}

/// The C interface (`libs/video/rsx_host_ui.c`).
pub mod ffi {
    use super::Mode;
    use std::ffi::{CStr, c_char, c_int};

    /// Writes `s` into `out` (`n` bytes), cut to fit and NUL-terminated.
    ///
    /// # Safety
    /// `out` is null or points to `n` writable bytes.
    unsafe fn put(s: &str, out: *mut c_char, n: usize) {
        if out.is_null() || n == 0 {
            return;
        }
        let len = s.len().min(n - 1);
        // SAFETY: the caller's contract; len + 1 <= n.
        unsafe {
            std::ptr::copy_nonoverlapping(s.as_ptr(), out.cast::<u8>(), len);
            out.add(len).write(0);
        }
    }

    /// `int rsx_fps_hud_parse(const char* text)`: [`Mode::parse`] of an `APH_FPS` value (null
    /// reads as off).
    ///
    /// # Safety
    /// `text` is null or a NUL-terminated string.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn rsx_fps_hud_parse(text: *const c_char) -> c_int {
        if text.is_null() {
            return 0;
        }
        // SAFETY: the caller's contract.
        let s = unsafe { CStr::from_ptr(text) }.to_string_lossy();
        Mode::parse(&s).setting()
    }

    /// `int rsx_fps_hud_next(int mode, int dir)`: [`Mode::next`].
    #[unsafe(no_mangle)]
    pub extern "C" fn rsx_fps_hud_next(mode: c_int, dir: c_int) -> c_int {
        Mode::from_setting(mode).next(dir).setting()
    }

    /// `void rsx_fps_hud_label(int mode, char* out, size_t n)`: [`Mode::label`].
    ///
    /// # Safety
    /// `out` is null or points to `n` writable bytes.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn rsx_fps_hud_label(mode: c_int, out: *mut c_char, n: usize) {
        // SAFETY: the caller's contract.
        unsafe { put(Mode::from_setting(mode).label(), out, n) };
    }
}

#[cfg(test)]
mod tests {
    use super::{Mode, Stats, compact_layout, compact_text, full_text};
    use crate::msg_dialog::{Font, Op};

    #[test]
    fn parses_old_and_new_values() {
        assert_eq!(Mode::parse(""), Mode::Off);
        assert_eq!(Mode::parse("0"), Mode::Off);
        assert_eq!(Mode::parse("1"), Mode::Full);
        assert_eq!(Mode::parse(" 2\n"), Mode::Compact);
        assert_eq!(Mode::parse("compact"), Mode::Compact);
        assert_eq!(Mode::parse("5"), Mode::Full);
        for m in [Mode::Off, Mode::Full, Mode::Compact] {
            assert_eq!(Mode::from_setting(m.setting()), m);
            assert_eq!(Mode::parse(&m.setting().to_string()), m);
        }
    }

    #[test]
    fn cycles_off_compact_full() {
        assert_eq!(Mode::Off.next(1), Mode::Compact);
        assert_eq!(Mode::Compact.next(1), Mode::Full);
        assert_eq!(Mode::Full.next(1), Mode::Off);
        for m in [Mode::Off, Mode::Full, Mode::Compact] {
            assert_eq!(m.next(1).next(-1), m);
        }
    }

    #[test]
    fn texts() {
        let s = Stats {
            avg: 59.6,
            ms: 16.78,
            low1: 41.2,
            low01: 30.0,
        };
        assert_eq!(
            full_text(Some(s)),
            "60 FPS  16.8 ms  1% low 41  0.1% low 30"
        );
        assert_eq!(full_text(None), "-- FPS");
        assert_eq!(compact_text(Some(s)), "60 FPS  16.8 ms");
    }

    /// At 1080p (the overlay font's 25 px size and 32 px line there, glyphs about 0.55 em
    /// wide) the compact box stays under 2% of the screen, even at 3 digits.
    #[test]
    fn compact_is_small_at_1080p() {
        let adv = [25.0 * 0.6; 95];
        let f = Font {
            adv: &adv,
            px: 25.0,
            line_h: 32.0,
        };
        let s = Stats {
            avg: 240.0,
            ms: 4.17,
            low1: 0.0,
            low01: 0.0,
        };
        let [Op::Rect { x0, y0, x1, y1, .. }, Op::Text { x, y, .. }] =
            compact_layout(&f, &compact_text(Some(s)))
        else {
            panic!("a box, then the text");
        };
        let area = (x1 - x0) * (y1 - y0);
        assert!(area / (1920.0 * 1080.0) < 0.02, "{area}");
        assert!(x > x0 && y > y0 && x < x1 && y + f.line_h <= y1);
    }
}

#[cfg(test)]
mod window_tests {
    use super::Window;

    /// The C counter's way (rsx_host_ui.c before the port): collect, sort all, then read.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn reference(ring: &[f32], count: u32) -> Window {
        let mut v = Vec::new();
        let mut sum = 0.0f64;
        let mut i = 0usize;
        while i < ring.len() && (i as u32) < count && sum < 10_000.0 {
            let d = ring[count.wrapping_sub(1).wrapping_sub(i as u32) as usize % ring.len()];
            v.push(d);
            sum += f64::from(d);
            i += 1;
        }
        let n = v.len() as u32;
        if n == 0 || sum <= 0.0 {
            return Window {
                n,
                sum_ms: sum,
                worst_ms: v.first().copied().unwrap_or(0.0),
                ..Window::default()
            };
        }
        v.sort_by(|a, b| b.total_cmp(a));
        let tail = |k: usize| {
            let s: f64 = v[..k].iter().map(|&d| f64::from(d)).sum();
            if s > 0.0 { k as f64 * 1000.0 / s } else { 0.0 }
        };
        Window {
            n,
            sum_ms: sum,
            avg: (f64::from(n) * 1000.0 / sum) as f32,
            mean_ms: (sum / f64::from(n)) as f32,
            low1: tail((n as usize).div_ceil(100)) as f32,
            low01: tail((n as usize).div_ceil(1000)) as f32,
            p99_ms: v[(n as usize - 1) / 100],
            worst_ms: v[0],
            over_33ms: v.iter().filter(|&&d| d > 33.4).count() as u32,
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn matches_the_full_sort() {
        let mut seed = 0x2545_f491_u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for case in 0..200u32 {
            let mut ring = [0f32; 4096];
            for d in &mut ring {
                // Mostly 8-17 ms, some hitches to 120 ms.
                let r = rnd();
                *d = if r % 37 == 0 {
                    30.0 + (r % 90) as f32
                } else {
                    8.0 + (r % 900) as f32 / 100.0
                };
            }
            // Short histories, full ones, and a count that has wrapped.
            let count = match case % 4 {
                0 => case * 3,
                1 => 4096 + case,
                2 => u32::MAX - case,
                _ => rnd(),
            };
            assert_eq!(
                Window::of(&ring, count),
                reference(&ring, count),
                "case {case} count {count}"
            );
        }
    }

    #[test]
    fn empty_and_line() {
        assert_eq!(Window::of(&[], 5), Window::default());
        assert_eq!(Window::of(&[16.0; 8], 0), Window::default());
        let w = Window::of(&[20.0, 40.0, 20.0, 20.0], 4);
        assert_eq!((w.n, w.worst_ms, w.over_33ms), (4, 40.0, 1));
        assert_eq!(
            w.perf_line(" heat=ok"),
            "[perf] window_s=10 fps_avg=40.0 fps_low1=25.0 fps_low01=25.0 frame_mean_ms=25.00 frame_p99_ms=40.00 frame_worst_ms=40.0 frames_over_33ms=1 frames=4 heat=ok"
        );
    }

    #[test]
    fn c_layout() {
        // unsigned n; double sum_ms; float avg, mean_ms, low1, low01, p99_ms, worst_ms; unsigned over_33ms;
        assert_eq!(std::mem::size_of::<Window>(), 48);
        assert_eq!(std::mem::offset_of!(Window, sum_ms), 8);
        assert_eq!(std::mem::offset_of!(Window, over_33ms), 40);
    }
}
