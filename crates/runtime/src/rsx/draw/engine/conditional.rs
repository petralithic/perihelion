//! `RSX_COND_DRAWS`: how many draws the game makes depend on a report of visible pixels
//! (SET_RENDER_ENABLE), which nothing here looks at: they are all drawn. A line every 120 presents.
//!
//! - `count`: counts them.
//! - `skip`: leaves them out as well, for the most that looking at the reports can save. The picture lacks them.
//! - `trace`: counts, and lists one frame's draws with its reports in order, every 1800 presents, 4 in all.

use crate::rsx::dispatch::Rsx;

const CLEAR_REPORT: u32 = 0x17C8;
const COUNT_PIXELS: u32 = 0x17CC;
const GET_REPORT: u32 = 0x1800;
const RENDER_ENABLE: u32 = 0x1E98;

const EVERY: u32 = 120;
const TRACE_EVERY: u32 = 1800;
const TRACES: u32 = 4;

/// What the registers say at a draw. The last three count writes.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Now {
    enable: u32,
    counting: bool,
    report: u32,
    clears: u32,
    reports: u32,
    moves: u32,
}

impl Now {
    fn of(rsx: &Rsx) -> Self {
        let written = |m: u32| rsx.seen[(m >> 2) as usize];
        Self {
            enable: rsx.reg(RENDER_ENABLE),
            counting: rsx.reg(COUNT_PIXELS) != 0,
            report: rsx.reg(GET_REPORT),
            clears: written(CLEAR_REPORT),
            reports: written(GET_REPORT),
            moves: written(RENDER_ENABLE),
        }
    }

    /// Mode 2: only when the report at the offset isn't 0. Mode 1 is always.
    const fn conditional(self) -> bool {
        self.enable >> 24 == 2
    }
}

pub(super) struct Conditional {
    skip: bool,
    trace: bool,
    frames: u32,
    draws: u64,
    conditional: u64,
    /// The most in one frame, and this frame's.
    most: u64,
    frame: u64,
    traced: u32,
    /// The last draw's, and how many went like it, while a frame is listed.
    last: Now,
    run: u32,
}

impl Conditional {
    pub(super) fn new(said: Option<&str>) -> Option<Self> {
        let (skip, trace) = match said? {
            "count" => (false, false),
            "skip" => (true, false),
            "trace" => (false, true),
            _ => return None,
        };
        Some(Self {
            skip,
            trace,
            frames: 0,
            draws: 0,
            conditional: 0,
            most: 0,
            frame: 0,
            traced: 0,
            last: Now::default(),
            run: 0,
        })
    }

    const fn tracing(&self) -> bool {
        self.trace && self.traced < TRACES && self.frames % TRACE_EVERY == TRACE_EVERY - 1
    }

    /// A draw: whether to leave it out.
    pub(super) fn draw(&mut self, rsx: &Rsx) -> bool {
        self.at(Now::of(rsx))
    }

    fn at(&mut self, now: Now) -> bool {
        self.draws += 1;
        self.frame += u64::from(now.conditional());
        if self.tracing() {
            if now != self.last {
                self.said();
                self.last = now;
            }
            self.run += 1;
        }
        self.skip && now.conditional()
    }

    /// The draws alike so far, as a line.
    fn said(&mut self) {
        let (n, l) = (std::mem::take(&mut self.run), self.last);
        if n != 0 {
            eprintln!(
                "[cond-draws]   {n} draws: enable {:08X}, counting {}, last report {:08X}; so far {} clears, {} \
                 reports, {} enables",
                l.enable, l.counting, l.report, l.clears, l.reports, l.moves
            );
        }
    }

    pub(super) fn present(&mut self) {
        if self.tracing() {
            self.said();
            self.traced += 1;
        }
        self.frames = self.frames.wrapping_add(1);
        self.conditional += self.frame;
        self.most = self.most.max(std::mem::take(&mut self.frame));
        if self.tracing() {
            eprintln!("[cond-draws] frame {}, in order:", self.frames);
        }
        if self.frames.is_multiple_of(EVERY) {
            eprintln!("{}", self.line());
            (self.draws, self.conditional, self.most) = (0, 0, 0);
        }
    }

    fn line(&self) -> String {
        let each = |n: u64| n as f64 / f64::from(EVERY);
        format!(
            "[cond-draws] frame {}: {:.1} of {:.1} draws a frame wait for a report (most {}), {}",
            self.frames,
            each(self.conditional),
            each(self.draws),
            self.most,
            if self.skip { "left out" } else { "drawn" }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn enable(enable: u32) -> Now {
        Now {
            enable,
            counting: false,
            report: 0,
            clears: 0,
            reports: 0,
            moves: 0,
        }
    }

    #[test]
    fn only_draws_on_a_report_are_left_out_and_only_when_asked() {
        assert!(Conditional::new(None).is_none());
        assert!(Conditional::new(Some("0")).is_none());
        for (said, left_out) in [("count", false), ("trace", false), ("skip", true)] {
            let mut c = Conditional::new(Some(said)).expect(said);
            assert!(!c.at(enable(0)), "never said");
            assert!(!c.at(enable(0x0100_0000)), "always");
            assert_eq!(c.at(enable(0x0200_0040)), left_out, "{said}");
        }
    }

    #[test]
    fn a_line_has_the_mean_and_the_most() {
        let mut c = Conditional::new(Some("skip")).expect("on");
        for frame in 1..EVERY {
            c.at(enable(0x0100_0000));
            if frame == 7 {
                for _ in 0..60 {
                    c.at(enable(0x0200_0040));
                }
            }
            c.present();
        }
        // The last frame's present prints it.
        assert_eq!((c.draws, c.conditional, c.most), (179, 60, 60));
        c.frames = EVERY;
        assert_eq!(
            c.line(),
            "[cond-draws] frame 120: 0.5 of 1.5 draws a frame wait for a report (most 60), left out"
        );
        c.frames = EVERY - 1;
        c.present();
        assert_eq!((c.draws, c.conditional, c.most), (0, 0, 0));
    }
}
