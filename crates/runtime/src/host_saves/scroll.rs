//! The save list under a finger: how far it is scrolled, in pixels, and how that moves. A drag
//! follows the finger, a flick coasts to a stop as Android's lists do, a pull past an end gives
//! less and less and springs back, and a key's step glides.
//!
//! Every motion is a formula of the time since it began, never a step per frame, so a list
//! drawn at 30 Hz is at the same place at the same moment as one drawn at 165 Hz.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// How far a finger moves before it is a drag, in dp (Android's touch slop).
pub const SLOP: f32 = 8.0;
/// The slowest and the fastest flick, in dp a second (Android's).
const FLICK: (f32, f32) = (50.0, 8000.0);
/// A finger on a list slower than this presses what is there; faster, it only stops the list.
const CREEP: f32 = 30.0;
/// The moves a flick's speed is read from, and how long a finger rests before it has none.
const WINDOW_MS: u32 = 100;
const REST_MS: u32 = 40;

/// Android's fling (`OverScroller`): the friction of a list, on a screen of 160 dots an inch,
/// as the speed in dp a second it is measured against; and how the speed dies away,
/// `ln 0.78 / ln 0.9`.
const INFLEXION: f32 = 0.35;
const REFERENCE: f32 = 0.015 * 9.806_65 * 39.37 * 160.0 * 0.84 / INFLEXION;
const DECAY: f32 = 2.358_202;

/// The springs, per second: back from past an end, and to a row a key chose.
const BACK: f32 = 14.0;
const GLIDE: f32 = 22.0;
/// How much of a pull past an end shows, at first; and how much of the list's height a flick
/// into an end goes past it at most.
const GIVE: f32 = 0.55;
const PAST: f32 = 0.12;

#[derive(Clone, Copy, Debug)]
enum Motion {
    Still(f32),
    /// Coasting from an offset at a speed.
    Fling {
        from: f32,
        speed: f32,
        begun: Instant,
    },
    /// A critically damped spring to an offset.
    Spring {
        to: f32,
        from: f32,
        speed: f32,
        rate: f32,
        begun: Instant,
    },
}

#[derive(Debug)]
struct Finger {
    /// Where it went down, and the offset then (past an end: as pulled, not as shown).
    down: f32,
    offset: f32,
    dragging: bool,
    /// It stopped a moving list.
    caught: bool,
    /// Its latest places, by the events' own clock: the events of a frame arrive together.
    seen: VecDeque<(u32, f32)>,
}

impl Finger {
    fn see(&mut self, ms: u32, y: f32) {
        self.seen.push_back((ms, y));
        while self
            .seen
            .front()
            .is_some_and(|s| ms.wrapping_sub(s.0) > WINDOW_MS)
        {
            self.seen.pop_front();
        }
    }

    /// Its speed when it left at `ms`, in pixels a second: the slope of the line through its
    /// latest places.
    #[allow(clippy::cast_precision_loss, reason = "at most 100 ms")]
    fn speed(&self, ms: u32) -> f32 {
        let Some(&(last, y0)) = self.seen.back() else {
            return 0.0;
        };
        if ms.wrapping_sub(last) > REST_MS {
            return 0.0;
        }
        let at = |s: &(u32, f32)| (-(last.wrapping_sub(s.0) as f32) / 1000.0, s.1 - y0);
        let n = self.seen.len() as f32;
        let (t, y) = self
            .seen
            .iter()
            .map(at)
            .fold((0.0, 0.0), |m, p| (m.0 + p.0 / n, m.1 + p.1 / n));
        let (up, over) = self.seen.iter().map(at).fold((0.0, 0.0), |m, p| {
            (
                (p.0 - t).mul_add(p.1 - y, m.0),
                (p.0 - t).mul_add(p.0 - t, m.1),
            )
        });
        if over > 0.0 { up / over } else { 0.0 }
    }
}

#[derive(Debug)]
pub struct Scroll {
    motion: Motion,
    finger: Option<Finger>,
    /// The list's height on screen, and how far it scrolls.
    view: f32,
    max: f32,
    /// Pixels in a dp.
    dp: f32,
}

impl Default for Scroll {
    fn default() -> Self {
        Self {
            motion: Motion::Still(0.0),
            finger: None,
            view: 1.0,
            max: 0.0,
            dp: 1.0,
        }
    }
}

fn since(begun: Instant, now: Instant) -> f32 {
    now.saturating_duration_since(begun).as_secs_f32()
}

/// How long a fling at `speed` lasts, in seconds, and how far it goes.
fn fling(speed: f32, dp: f32) -> (f32, f32) {
    let lasts = DECAY * INFLEXION * (speed.abs() / dp / REFERENCE).powf(1.0 / (DECAY - 1.0));
    (lasts, speed * lasts / DECAY)
}

impl Motion {
    /// The offset and the speed.
    fn at(self, now: Instant, dp: f32) -> (f32, f32) {
        match self {
            Self::Still(o) => (o, 0.0),
            Self::Fling { from, speed, begun } => {
                let (lasts, far) = fling(speed, dp);
                let left = (1.0 - since(begun, now) / lasts).clamp(0.0, 1.0);
                (
                    far.mul_add(1.0 - left.powf(DECAY), from),
                    speed * left.powf(DECAY - 1.0),
                )
            }
            Self::Spring {
                to,
                from,
                speed,
                rate,
                begun,
            } => {
                let (t, off) = (since(begun, now), from - to);
                let k = rate.mul_add(off, speed);
                let fade = (-rate * t).exp();
                (
                    k.mul_add(t, off).mul_add(fade, to),
                    (rate * k).mul_add(-t, speed) * fade,
                )
            }
        }
    }
}

impl Scroll {
    /// The motion that holds at `now`: a fling that met an end is a spring there by then, and
    /// one that is over is still.
    fn motion(&self, now: Instant) -> Motion {
        let mut m = self.motion;
        if let Motion::Fling { from, speed, begun } = m {
            let (lasts, far) = fling(speed, self.dp);
            let end = if speed > 0.0 { self.max } else { 0.0 };
            let share = (end - from) / far;
            let t = since(begun, now);
            if share < 1.0 {
                let meets = lasts * (1.0 - (1.0 - share.max(0.0)).powf(1.0 / DECAY));
                if t >= meets {
                    let met = begun + Duration::from_secs_f32(meets);
                    m = self.back(end, end, m.at(met, self.dp).1, met);
                }
            } else if t >= lasts {
                m = Motion::Still(from + far);
            }
        }
        if let Motion::Spring { to, .. } = m {
            let (o, v) = m.at(now, self.dp);
            if (o - to).abs() < 0.5 && v.abs() < 10.0 * self.dp {
                m = Motion::Still(to);
            }
        }
        m
    }

    /// The spring to the end `to`, from past it, at a speed that neither goes far past the end
    /// nor through it into the list.
    fn back(&self, to: f32, from: f32, speed: f32, begun: Instant) -> Motion {
        let most = BACK * std::f32::consts::E * PAST * self.view;
        let through = -BACK * (from - to);
        let speed = if from > to || (from == to && to > 0.0) {
            speed.clamp(through.min(most), most)
        } else {
            speed.clamp(-most, through.max(-most))
        };
        Motion::Spring {
            to,
            from,
            speed,
            rate: BACK,
            begun,
        }
    }

    /// Takes the list's size: `view` pixels of `content` on screen, `dp` pixels to a dp.
    pub fn fit(&mut self, view: f32, content: f32, dp: f32, now: Instant) {
        self.motion = self.motion(now);
        let max = (content - view).max(0.0);
        (self.view, self.max, self.dp) = (view.max(1.0), max, dp);
        if self.finger.is_some() {
            return;
        }
        match self.motion {
            // Shorter than it was: a save was deleted.
            Motion::Still(o) if o > max => self.glide(max, now),
            Motion::Spring { to, .. } if to > max => self.glide(max, now),
            _ => {}
        }
    }

    /// The same place in a list `k` times the size.
    pub fn scale(&mut self, k: f32, now: Instant) {
        self.motion = Motion::Still(self.at(now) * k);
        self.finger = None;
    }

    /// How far the list is scrolled at `now`, in pixels; below 0 or past the end while pulled.
    pub fn at(&self, now: Instant) -> f32 {
        self.motion(now).at(now, self.dp).0
    }

    /// How far it can be.
    pub const fn max(&self) -> f32 {
        self.max
    }

    /// Whether the next frame shows it elsewhere, or could.
    pub fn moving(&self, now: Instant) -> bool {
        self.finger.is_some() || !matches!(self.motion(now), Motion::Still(_))
    }

    fn glide(&mut self, to: f32, now: Instant) {
        let (from, speed) = self.motion(now).at(now, self.dp);
        self.motion = Motion::Spring {
            to,
            from,
            speed,
            rate: GLIDE,
            begun: now,
        };
    }

    /// Brings the row from `top` to `bottom` on screen, at once or gliding.
    pub fn reveal(&mut self, top: f32, bottom: f32, at_once: bool, now: Instant) {
        if self.finger.is_some() {
            return;
        }
        let from = match self.motion(now) {
            Motion::Spring { to, .. } => to,
            m => m.at(now, self.dp).0,
        };
        let to = from.max(bottom - self.view).min(top).clamp(0.0, self.max);
        if at_once {
            self.motion = Motion::Still(to);
        } else if (to - from).abs() > 0.01 || matches!(self.motion, Motion::Fling { .. }) {
            self.glide(to, now);
        }
    }

    /// An offset as pulled to the one shown: all of it inside the list, less and less past it.
    fn shown(&self, pulled: f32) -> f32 {
        let end = pulled.clamp(0.0, self.max);
        let past = pulled - end;
        let give = self.view * (1.0 - 1.0 / (past.abs() * GIVE / self.view + 1.0));
        give.mul_add(past.signum(), end)
    }

    /// [`Self::shown`] the other way.
    fn pulled(&self, shown: f32) -> f32 {
        let end = shown.clamp(0.0, self.max);
        let past = shown - end;
        let part = (past.abs() / self.view).min(0.99);
        (self.view / GIVE * (1.0 / (1.0 - part) - 1.0)).mul_add(past.signum(), end)
    }

    /// A finger goes down on the list and holds it where it is.
    pub fn down(&mut self, y: f32, ms: u32, now: Instant) {
        let (o, speed) = self.motion(now).at(now, self.dp);
        let past = o < -0.5 || o > self.max + 0.5;
        let mut f = Finger {
            down: y,
            offset: self.pulled(o),
            dragging: false,
            caught: past || speed.abs() > CREEP * self.dp,
            seen: VecDeque::new(),
        };
        f.see(ms, y);
        self.motion = Motion::Still(o);
        self.finger = Some(f);
    }

    /// It moved. The list follows it from where it became a drag, so nothing jumps.
    pub fn drag(&mut self, y: f32, ms: u32) {
        let slop = SLOP * self.dp;
        let Some(f) = self.finger.as_mut() else {
            return;
        };
        f.see(ms, y);
        let moved = y - f.down;
        if !f.dragging {
            if moved.abs() <= slop {
                return;
            }
            f.dragging = true;
            f.down += slop.copysign(moved);
        }
        let pulled = f.offset - (y - f.down);
        if self.max > 0.0 {
            self.motion = Motion::Still(self.shown(pulled));
        }
    }

    /// It let go. Whether that was a tap: it neither dragged nor stopped a moving list.
    pub fn up(&mut self, ms: u32, now: Instant) -> bool {
        let Some(f) = self.finger.take() else {
            return false;
        };
        let o = self.motion.at(now, self.dp).0;
        let speed = if f.dragging && self.max > 0.0 {
            -f.speed(ms)
        } else {
            0.0
        };
        let end = o.clamp(0.0, self.max);
        if (o - end).abs() > f32::EPSILON {
            self.motion = self.back(end, o, speed, now);
        } else if speed.abs() >= FLICK.0 * self.dp {
            let most = FLICK.1 * self.dp;
            self.motion = Motion::Fling {
                from: o,
                speed: speed.clamp(-most, most),
                begun: now,
            };
        }
        !f.dragging && !f.caught
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VIEW: f32 = 500.0;

    fn list(content: f32) -> (Scroll, Instant) {
        let (mut s, t) = (Scroll::default(), Instant::now());
        s.fit(VIEW, content, 2.0, t);
        (s, t)
    }

    fn after(t: Instant, ms: u32) -> Instant {
        t + Duration::from_millis(ms.into())
    }

    /// A finger from `y` moving `step` pixels every 8 ms, six times; when it let go.
    fn flick(s: &mut Scroll, t: Instant, y: f32, step: f32) -> (bool, Instant) {
        s.down(y, 1000, t);
        let mut y = y;
        for k in 1..=6 {
            y += step;
            s.drag(y, 1000 + k * 8);
        }
        let end = after(t, 50);
        (s.up(1050, end), end)
    }

    /// Drawn at `hz` until it is still: where it stops, and where it was after 200 ms.
    fn run(hz: u32, step: f32, content: f32) -> (f32, f32) {
        let (mut s, t) = list(content);
        let (tap, end) = flick(&mut s, t, 400.0, step);
        assert!(!tap && s.moving(end));
        let mut n = 0;
        let at = |n: u32| end + Duration::from_secs(1) * n / hz;
        while s.moving(at(n)) {
            // As a frame does.
            s.fit(VIEW, content, 2.0, at(n));
            let o = s.at(at(n));
            assert!(o > -VIEW * 0.2 && o < s.max() + VIEW * 0.2, "{o}");
            n += 1;
            assert!(n < hz * 10, "never stops");
        }
        let (mut again, _) = list(content);
        let (_, end) = flick(&mut again, t, 400.0, step);
        for k in 0..hz / 5 {
            again.fit(VIEW, content, 2.0, end + Duration::from_secs(1) * k / hz);
        }
        (s.at(at(n)), again.at(after(end, 200)))
    }

    #[test]
    fn a_fling_is_the_same_at_any_frame_rate() {
        let (far, early) = run(60, -20.0, 20_000.0);
        assert!(far > 400.0 && early > 100.0 && early < far, "{far} {early}");
        for hz in [30, 120, 165] {
            let (f, e) = run(hz, -20.0, 20_000.0);
            assert!((f - far).abs() < 0.1, "{hz} Hz stops at {f}, not {far}");
            assert!((e - early).abs() < 0.1, "{hz} Hz is at {e}, not {early}");
        }
    }

    #[test]
    fn a_harder_flick_goes_further_and_slows_all_the_way() {
        assert!(run(60, -20.0, 20_000.0).0 > run(60, -10.0, 20_000.0).0 * 1.5);
        let (mut s, t) = list(20_000.0);
        let (_, end) = flick(&mut s, t, 400.0, -20.0);
        let step = |k: u32| s.at(after(end, (k + 1) * 16)) - s.at(after(end, k * 16));
        // It leaves the finger at the finger's speed, 2500 pixels a second.
        assert!((step(0) - 40.0).abs() < 2.0, "{}", step(0));
        for k in 0..30 {
            assert!(step(k) >= step(k + 1));
        }
    }

    #[test]
    fn a_drag_follows_the_finger_and_a_tap_moves_nothing() {
        let (mut s, t) = list(2000.0);
        s.down(300.0, 0, t);
        s.drag(290.0, 8);
        assert_eq!(s.at(t), 0.0, "inside the slop");
        assert!(s.up(16, t), "a tap");
        s.down(300.0, 0, t);
        s.drag(280.0, 8);
        assert_eq!(s.at(t), 4.0, "no jump at the slop");
        s.drag(180.0, 16);
        assert_eq!(s.at(t), 104.0, "1:1 from there");
        // Held still before it lets go: the list stays.
        assert!(!s.up(200, t), "a drag");
        assert_eq!(s.at(after(t, 500)), 104.0);
        assert!(!s.moving(t));
    }

    #[test]
    fn a_touch_stops_a_fling_and_is_no_tap() {
        let (mut s, t) = list(20_000.0);
        let (_, end) = flick(&mut s, t, 400.0, -20.0);
        let touched = after(end, 100);
        let o = s.at(touched);
        s.down(200.0, 1150, touched);
        assert_eq!(s.at(after(touched, 300)), o, "held where it was");
        assert!(!s.up(1200, after(touched, 50)));
        assert_eq!(s.at(after(touched, 900)), o, "and it stays");
        s.down(200.0, 3000, after(touched, 1000));
        assert!(s.up(3050, after(touched, 1050)), "the next one is a tap");
    }

    #[test]
    fn the_ends_give_and_spring_back() {
        let (mut s, t) = list(2000.0);
        s.down(100.0, 0, t);
        s.drag(116.0, 8);
        s.drag(216.0, 16);
        let first = -s.at(t);
        s.drag(316.0, 24);
        let more = -s.at(t) - first;
        assert!(first > 0.0 && first < 100.0 && more > 0.0 && more < first);
        s.up(200, t);
        let mut was = s.at(t);
        for k in 1..60 {
            let o = s.at(after(t, k * 16));
            assert!(o >= was && o <= 0.0, "{was} to {o}");
            was = o;
        }
        assert!(!s.moving(after(t, 1000)));
        assert_eq!(s.at(after(t, 1000)), 0.0);
        // A flick into the end goes a little past it, back, and stops there, at any rate.
        for hz in [30, 60, 165] {
            assert_eq!(run(hz, -40.0, 800.0).0, 300.0);
        }
        let (mut s, t) = list(800.0);
        let (_, end) = flick(&mut s, t, 400.0, -40.0);
        assert!((0..60).any(|k| s.at(after(end, k * 8)) > 310.0));
    }

    #[test]
    fn a_list_that_fits_stays() {
        let (mut s, t) = list(300.0);
        let (tap, end) = flick(&mut s, t, 400.0, -20.0);
        assert!(!tap, "still a drag");
        assert_eq!(s.at(after(end, 100)), 0.0);
        assert!(!s.moving(end));
    }

    #[test]
    fn a_key_glides_to_its_row() {
        let (mut s, t) = list(2000.0);
        s.reveal(500.0, 600.0, false, t);
        let mid = s.at(after(t, 50));
        assert!(mid > 0.0 && mid < 100.0);
        // Another press on the way goes on from there.
        s.reveal(600.0, 700.0, false, after(t, 50));
        assert!((s.at(after(t, 50)) - mid).abs() < 0.01);
        assert_eq!(s.at(after(t, 1500)), 200.0);
        s.reveal(650.0, 700.0, false, after(t, 1500));
        assert!(!s.moving(after(t, 1500)), "on screen already");
        s.reveal(0.0, 100.0, true, after(t, 1500));
        assert_eq!(s.at(after(t, 1500)), 0.0);
        // Fewer rows than before: the end comes to the list.
        s.reveal(1900.0, 2000.0, true, t);
        s.fit(VIEW, 1800.0, 2.0, t);
        assert_eq!(s.at(after(t, 1500)), 1300.0);
    }
}
