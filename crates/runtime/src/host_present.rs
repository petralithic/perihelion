//! The host's per-present work (`rsx_host_ui_on_present`): the display's refresh rate and the
//! notice about a rate 60 fps cannot divide, the frame-time ring behind the `[perf]` log line,
//! and the frame pacing hint. Ported from `libs/video/rsx_host_ui.c` (`display_check` and the
//! FPS counter); the C hook asks SDL for the display and shows the notices.

use std::ffi::{CStr, c_char, c_int};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::fps_hud::{Stats, Window, compact_text, full_text};
use crate::host_options::{DISPLAY_BORDERLESS, DISPLAY_EXCLUSIVE};
use crate::host_ui::words::{fill, tr};

/// A notice for the window to show: a heading and up to two lines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Notice {
    pub head: String,
    pub l1: String,
    pub l2: String,
}

/// The display the window is on, as last logged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mode {
    pub id: u32,
    pub w: i32,
    pub h: i32,
    pub hz: i32,
}

static SEEN: Mutex<Option<Mode>> = Mutex::new(None);
/// The display's refresh rate for other threads: the game thread paces to it with the
/// frame-rate cap at Display refresh. A lone int, read for its latest value.
static HZ: AtomicI32 = AtomicI32::new(0);

/// The display's refresh rate, 0 unknown.
#[must_use]
pub fn display_hz() -> i32 {
    HZ.load(Ordering::Relaxed)
}

/// Whether 60 fps shows evenly at `hz`: each frame for the same number of refreshes. 59.94 Hz
/// modes come as 59 or 119.
#[must_use]
pub const fn even(hz: i32) -> bool {
    let r = if hz > 0 { hz % 60 } else { 0 };
    hz <= 61 || r <= 1 || r >= 59
}

/// Where the player sets the display's rate.
const WHERE: &str = if cfg!(windows) {
    "in Windows display settings"
} else if cfg!(target_vendor = "apple") {
    "in System Settings > Displays"
} else {
    "in the system display settings"
};

/// The game makes 60 frames a second and frame pacing spaces them 16.7 ms apart. A 60, 120
/// or 240 Hz display shows each for the same number of refreshes; a 144 or 165 Hz one cannot
/// (2, 3, 2, 2, 3 ... at 144): a judder at a steady 60 fps, unless G-Sync or FreeSync runs
/// the display at the game's rate. Each new display mode is logged; the first time the game
/// runs at a rate 60 does not divide, a notice says so once (`hint_hz`, settings.txt's
/// `APH_REFRESH_HINT_HZ`: the rate it was shown for, -1 never).
///
/// Returns the log line when the mode changed, and the notice to show.
#[must_use]
pub fn display_seen(
    mut m: Mode,
    test_hz: Option<i32>,
    display_mode: c_int,
    vsync: c_int,
    hint_hz: i32,
) -> Option<(String, Option<Notice>)> {
    if let Some(t) = test_hz.filter(|&t| t > 0) {
        m.hz = t;
    }
    {
        let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
        if *seen == Some(m) {
            return None;
        }
        *seen = Some(m);
    }
    HZ.store(m.hz.max(0), Ordering::Relaxed);
    let shown = match display_mode {
        DISPLAY_EXCLUSIVE => "fullscreen",
        DISPLAY_BORDERLESS => "borderless",
        _ => "windowed",
    };
    let token = crate::rsx::present_mode::choice(vsync).0.to_string_lossy();
    let even = even(m.hz);
    let line = format!(
        "[display] display {}: {}x{} at {} Hz, {shown}, presentation {token}{}",
        m.id,
        m.w,
        m.h,
        m.hz,
        if even {
            ""
        } else {
            "; 60 fps does not divide this rate: motion judders unless G-Sync/FreeSync is on"
        }
    );
    let hz = m.hz.to_string();
    let notice = (!even && hint_hz >= 0 && hint_hz != m.hz).then(|| Notice {
        head: fill("Display at {} Hz", &[&hz]),
        l1: fill(
            "60 fps can't be shown evenly at {} Hz: without G-Sync/FreeSync, motion judders.",
            &[&hz],
        ),
        l2: fill(
            "Turn on G-Sync/FreeSync, or set the display to 60, 120 or 240 Hz {}.",
            &[tr(WHERE)],
        ),
    });
    Some((line, notice))
}

/// Frame intervals for the lows (34 s at 120 FPS).
const RING: usize = 4096;

/// Every present's interval, and the half-second tick over the last 10 s of them.
pub struct Frames {
    ring: Vec<f32>,
    count: u32,
    last: Option<Instant>,
    first: Option<Instant>,
    tick: Option<Instant>,
    perf: Option<Instant>,
    /// Uneven half seconds, less the even ones.
    pace_score: u32,
    pace_hinted: bool,
    /// For the FPS counter: the last 128 intervals, ms.
    bars: [f64; BARS],
    /// Every half second: average, 1% low and 0.1% low FPS over the 10 s before (the last 60 s).
    lows: [[f32; 3]; LOWS],
    lows_n: u32,
    /// The full counter's line and the compact one; empty before the first half second.
    full: String,
    compact: String,
}

const BARS: usize = 128;
const LOWS: usize = 120;

/// What one present asks of the window.
#[derive(Debug, Default, PartialEq)]
pub struct Present {
    /// The `[perf]` line is due (every 10 s, not the first): the window over the last 10 s.
    pub perf: Option<Window>,
    /// Show the frame pacing hint, with its log line.
    pub hint: Option<(String, Notice)>,
}

impl Default for Frames {
    fn default() -> Self {
        Self::new()
    }
}

impl Frames {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ring: vec![0.0; RING],
            count: 0,
            last: None,
            first: None,
            tick: None,
            perf: None,
            pace_score: 0,
            pace_hinted: false,
            bars: [0.0; BARS],
            lows: [[0.0; 3]; LOWS],
            lows_n: 0,
            full: String::new(),
            compact: String::new(),
        }
    }

    /// A present at `now`. `quiet`: frame pacing is off and neither the menu nor a notice is
    /// up, so the pacing hint may show.
    pub fn present(&mut self, now: Instant, quiet: bool) -> Present {
        if let Some(last) = self.last {
            #[allow(clippy::cast_possible_truncation, reason = "a frame time, ms")]
            let d = ((now - last).as_secs_f64() * 1000.0) as f32;
            self.ring[self.count as usize % RING] = d;
            self.bars[self.count as usize % BARS] = (now - last).as_secs_f64() * 1000.0;
            self.count = self.count.wrapping_add(1);
        }
        self.last = Some(now);
        let first = *self.first.get_or_insert(now);
        if self.tick.is_some_and(|t| now < t) {
            return Present::default();
        }
        self.tick = Some(now + Duration::from_millis(500));
        let w = Window::of(&self.ring, self.count);
        let stats = (w.n > 0 && w.sum_ms > 0.0).then_some(Stats {
            avg: w.avg,
            ms: w.mean_ms,
            low1: w.low1,
            low01: w.low01,
        });
        self.full = full_text(stats);
        self.compact = compact_text(stats);
        self.lows[self.lows_n as usize % LOWS] = [w.avg, w.low1, w.low01];
        self.lows_n = self.lows_n.wrapping_add(1);
        let mut out = Present::default();
        if w.n > 0 && w.sum_ms > 0.0 && self.perf.is_none_or(|p| now >= p) {
            if self.perf.is_some() {
                out.perf = Some(w);
            }
            self.perf = Some(now + Duration::from_secs(10));
        }
        // Uneven (a frame twice the average and past 25 ms) or low (under 45 fps; on Android
        // uneven at about 60 fps only) for about
        // 10 s more than it was even, past the first 90 s of boot and loading, with pacing
        // off: show the hint once.
        if !self.pace_hinted
            && quiet
            && w.n >= 15
            && w.sum_ms > 0.0
            && now - first > Duration::from_secs(90)
        {
            let avg_ms = w.sum_ms / f64::from(w.n);
            let fps = f64::from(w.n) * 1000.0 / w.sum_ms;
            let worst = f64::from(w.worst_ms);
            let uneven = worst > avg_ms * 2.0 && worst > 25.0;
            // Android's pacing holds only at the game's own 60 fps cadence (rsx_be_proxy.c):
            // below it the hint's advice would do nothing, so only uneven frames at ~60 count.
            let bad = if cfg!(target_os = "android") {
                fps >= 55.0 && uneven
            } else {
                uneven || fps < 45.0
            };
            self.pace_score = if bad {
                self.pace_score + 1
            } else {
                self.pace_score.saturating_sub(1)
            };
            if self.pace_score >= 20 {
                self.pace_hinted = true;
                out.hint = Some((
                    format!(
                        "[settings] frame rate uneven with pacing off ({fps:.0} fps, worst {worst:.0} ms): showing the frame pacing hint"
                    ),
                    Notice {
                        head: tr("Frame rate uneven?").into(),
                        l1: tr("Even frame pacing, in Settings under Advanced, can even it out.")
                            .into(),
                        l2: tr("It can lower the frame rate when the GPU is busy.").into(),
                    },
                ));
            }
        }
        out
    }
}

static FRAMES: Mutex<Option<Frames>> = Mutex::new(None);

/// `ph_fps_snap`: what the FPS counter draws, oldest first.
#[repr(C)]
pub struct FpsSnap {
    pub full: [c_char; 64],
    pub compact: [c_char; 32],
    pub bars: [f64; BARS],
    pub nbars: u32,
    pub lows: [[f32; 3]; LOWS],
    pub nlows: u32,
}

const _: () = assert!(size_of::<FpsSnap>() == 2568);

impl Frames {
    fn snap(&self, out: &mut FpsSnap) {
        // SAFETY: each buffer is its array's length.
        unsafe {
            crate::host_rows::put(&self.full, out.full.as_mut_ptr(), out.full.len());
            crate::host_rows::put(&self.compact, out.compact.as_mut_ptr(), out.compact.len());
        }
        let nb = (self.count as usize).min(BARS);
        for i in 0..nb {
            out.bars[i] = self.bars[(self.count as usize - nb + i) % BARS];
        }
        let nl = (self.lows_n as usize).min(LOWS);
        for i in 0..nl {
            out.lows[i] = self.lows[(self.lows_n as usize - nl + i) % LOWS];
        }
        #[allow(clippy::cast_possible_truncation, reason = "at most 128")]
        {
            out.nbars = nb as u32;
            out.nlows = nl as u32;
        }
    }
}

/// `void ph_fps_snap(ph_fps_snap* out)`: the FPS counter's text and graphs.
///
/// # Safety
/// `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ph_fps_snap(out: *mut FpsSnap) {
    // SAFETY: as the caller promises.
    let Some(out) = (unsafe { out.as_mut() }) else {
        return;
    };
    match &*FRAMES.lock().unwrap_or_else(PoisonError::into_inner) {
        Some(f) => f.snap(out),
        None => {
            out.full[0] = 0;
            out.compact[0] = 0;
            out.nbars = 0;
            out.nlows = 0;
        }
    }
}

/// One `fputs`: the first present comes while boot threads print, and a line written in pieces
/// mixed into theirs.
fn log_line(s: &str) {
    use std::io::Write;
    let _ = std::io::stderr().write_all(format!("{s}\n").as_bytes());
}

/// `int ph_display_seen(unsigned id, int w, int h, int hz, int display_mode, int vsync, int
/// hint_hz)`: [`display_seen`], logging the line and showing its notice. 1 when it showed one
/// (the window saves `hz` as the rate the hint was shown for).
#[unsafe(no_mangle)]
pub extern "C" fn ph_display_seen(
    id: u32,
    w: c_int,
    h: c_int,
    hz: c_int,
    display_mode: c_int,
    vsync: c_int,
    hint_hz: c_int,
) -> c_int {
    static TEST: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    let test = *TEST.get_or_init(|| {
        std::env::var("APH_DISPLAY_HZ_TEST")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    });
    let Some((line, n)) = display_seen(Mode { id, w, h, hz }, test, display_mode, vsync, hint_hz)
    else {
        return 0;
    };
    log_line(&line);
    n.map_or(0, |n| {
        crate::host_overlays::show(n);
        1
    })
}

/// `int rsx_host_ui_display_hz(void)`: [`display_hz`].
#[unsafe(no_mangle)]
pub extern "C" fn rsx_host_ui_display_hz() -> c_int {
    display_hz()
}

/// `int ph_present_frame(int quiet, const char* (*perf_extra)(void))`: a present
/// ([`Frames::present`]), writing the `[perf]` line (with the host's extra fields) when due
/// and showing the pacing hint. `quiet`: no hint now (a notice showing is quiet too).
///
/// # Safety
/// `perf_extra` returns null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ph_present_frame(
    quiet: c_int,
    perf_extra: Option<unsafe extern "C" fn() -> *const c_char>,
) -> c_int {
    let p = FRAMES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get_or_insert_with(Frames::new)
        .present(
            Instant::now(),
            quiet != 0 || crate::host_overlays::note_on(),
        );
    if let Some(w) = p.perf {
        let extra = perf_extra
            // SAFETY: as the caller promises.
            .map(|f| unsafe { f() })
            .filter(|s| !s.is_null())
            // SAFETY: as above.
            .map(|s| unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned())
            .unwrap_or_default();
        log_line(&w.perf_line(&extra));
    }
    let Some((line, n)) = p.hint else { return 0 };
    log_line(&line);
    crate::host_overlays::show(n);
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refresh_rates() {
        for hz in [0, 50, 59, 60, 61, 119, 120, 240, 239] {
            assert!(even(hz), "{hz}");
        }
        for hz in [75, 90, 144, 165] {
            assert!(!even(hz), "{hz}");
        }
        let m = Mode {
            id: 3,
            w: 2560,
            h: 1440,
            hz: 144,
        };
        let (line, n) = display_seen(m, None, DISPLAY_BORDERLESS, 0, 0).unwrap();
        assert!(
            line.starts_with("[display] display 3: 2560x1440 at 144 Hz, borderless, presentation ")
        );
        assert!(line.ends_with("unless G-Sync/FreeSync is on"));
        assert_eq!(n.unwrap().head, "Display at 144 Hz");
        assert_eq!(display_hz(), 144);
        assert!(
            display_seen(m, None, DISPLAY_BORDERLESS, 0, 0).is_none(),
            "unchanged"
        );
        let (_, n) = display_seen(m, Some(165), DISPLAY_BORDERLESS, 0, 165).unwrap();
        assert!(n.is_none(), "already shown for 165");
        let (_, n) = display_seen(Mode { hz: 120, ..m }, None, DISPLAY_EXCLUSIVE, 0, 0).unwrap();
        assert!(n.is_none(), "even");
        let (_, n) = display_seen(Mode { hz: 75, ..m }, None, DISPLAY_EXCLUSIVE, 0, -1).unwrap();
        assert!(n.is_none(), "never");
    }

    #[test]
    #[cfg(not(target_os = "android"))]
    fn perf_line_and_pacing_hint() {
        let mut f = Frames::new();
        let t0 = Instant::now();
        let mut perf = 0;
        let mut hint = None;
        // 2 minutes at 30 fps (low): the hint after 90 s and ~10 s of bad half seconds.
        for i in 0..3600u64 {
            let now = t0 + Duration::from_millis(i * 100 / 3);
            let p = f.present(now, true);
            perf += usize::from(p.perf.is_some());
            if let Some((_, n)) = p.hint {
                assert!(hint.is_none(), "once");
                hint = Some((now - t0, n));
            }
        }
        let (at, n) = hint.expect("hint shown");
        assert!(
            at > Duration::from_secs(99) && at < Duration::from_secs(101),
            "{at:?}"
        );
        assert_eq!(n.head, "Frame rate uneven?");
        assert!((10..=12).contains(&perf), "{perf}");
        // SAFETY: zeroed is a valid FpsSnap (plain arrays and ints).
        let mut s: FpsSnap = unsafe { std::mem::zeroed() };
        f.snap(&mut s);
        assert_eq!((s.nbars, s.nlows), (128, 120));
        assert!((s.bars[127] - 100.0 / 3.0).abs() < 1.0, "{}", s.bars[127]);
        assert!((s.lows[119][0] - 30.0).abs() < 0.5, "{}", s.lows[119][0]);
        // SAFETY: NUL-terminated by snap.
        let full = unsafe { CStr::from_ptr(s.full.as_ptr()) }.to_string_lossy();
        assert!(full.starts_with("30 FPS"), "{full}");
        let mut g = Frames::new();
        for i in 0..3600u64 {
            let p = g.present(t0 + Duration::from_millis(i * 100 / 3), false);
            assert!(p.hint.is_none(), "not while pacing is on or the menu is up");
        }
    }
}
