//! When a frame is shown that has a made one before it: half a frame after that. `VK_GOOGLE_display_timing`, which
//! `MoltenVK` has as `presentDrawable:atTime:`, holds it back, so that no thread sleeps for it.

use ash::{google::display_timing, vk};

/// Frames further apart than this are a pause.
const LONGEST_US: f64 = 60_000.0;

/// How much of a new measurement counts.
const WEIGHT: f64 = 0.1;

/// Mixes `new` into `mean`, 0 for none so far.
fn mixed(mean: f64, new: f64) -> f64 {
    if mean > 0.0 {
        (new - mean).mul_add(WEIGHT, mean)
    } else {
        new
    }
}

#[derive(Default)]
pub(super) struct Pace {
    calls: Option<display_timing::Device>,
    /// The display's refresh, and the frames': microseconds, 0 before they are known.
    refresh: f64,
    interval: f64,
    last: u64,
    /// From a made picture's present to when its frame is to be seen. What they were apart on the display corrects it:
    /// a made picture's own delay doesn't tell, since behind a late frame it is late as well.
    hold: f64,
    /// The made picture last seen, and when.
    seen_made: (u32, u64),
    /// When the last made picture was presented, and its number.
    asked: u64,
    number: u32,
    seen: Option<Seen>,
}

/// `PH_FRAME_GEN_LOG=1`: how far apart the pictures were on the display.
#[derive(Default)]
struct Seen {
    last: u64,
    /// From a frame to the made picture after it, and from that to its frame.
    gaps: [Vec<u64>; 2],
}

impl Seen {
    /// A picture was seen at `at`.
    fn picture(&mut self, made: bool, at: u64) {
        let gap = at.saturating_sub(std::mem::replace(&mut self.last, at));
        if (gap as f64) < LONGEST_US {
            self.gaps[usize::from(!made)].push(gap);
        }
        if self.gaps[1].len() < 240 {
            return;
        }
        let [before, after] = std::mem::take(&mut self.gaps).map(|mut g| {
            g.sort_unstable();
            let at = |p: usize| g.get(g.len() * p / 100).map_or(0.0, |v| *v as f64 / 1000.0);
            [at(5), at(50), at(95)]
                .map(|v| format!("{v:.1}"))
                .join(" / ")
        });
        eprintln!(
            "[RSX vulkan] frame generation: ms on the display, 5th / 50th / 95th percentile: to a made picture {before}, \
             from it to its frame {after}"
        );
    }
}

impl Pace {
    pub fn new(instance: &ash::Instance, d: &ash::Device) -> Self {
        let name = c"vkGetPastPresentationTimingGOOGLE";
        // SAFETY: the device is live and the name a C string.
        let there = unsafe { instance.get_device_proc_addr(d.handle(), name.as_ptr()) }.is_some();
        Self {
            calls: there.then(|| display_timing::Device::new(instance, d)),
            seen: crate::env::value(b"PH_FRAME_GEN_LOG")
                .is_some_and(|v| v.starts_with(b"1"))
                .then(Seen::default),
            ..Self::default()
        }
    }

    pub const fn is_timed(&self) -> bool {
        self.calls.is_some()
    }

    /// There is another swapchain.
    pub fn renew(&mut self, chain: vk::SwapchainKHR) {
        let Some(c) = &self.calls else { return };
        // SAFETY: a live swapchain of that device.
        let r = unsafe { c.get_refresh_cycle_duration(chain) };
        self.refresh = r.map_or(0.0, |r| r.refresh_duration as f64 / 1000.0);
    }

    /// A frame is about to be shown, at `now`.
    pub fn frame(&mut self, now: u64) {
        let since = now.saturating_sub(std::mem::replace(&mut self.last, now)) as f64;
        self.interval = if since > LONGEST_US {
            0.0
        } else {
            mixed(self.interval, since)
        };
    }

    /// Whether the display can show two pictures a frame. A bit of a refresh is let go: the frames' rate wavers.
    pub fn has_room(&self) -> bool {
        self.refresh > 0.0 && self.interval >= 1.8 * self.refresh
    }

    /// A made frame's present at `now`: what to give it. Its frame has the next number, an even one.
    pub fn made(&mut self, now: u64) -> vk::PresentTimeGOOGLE {
        self.number = self.number.wrapping_add(2) | 1;
        self.asked = now;
        vk::PresentTimeGOOGLE {
            present_id: self.number,
            desired_present_time: 0,
        }
    }

    /// The same for the frame after it.
    pub fn real(&mut self, chain: vk::SwapchainKHR) -> vk::PresentTimeGOOGLE {
        if let Some(c) = &self.calls {
            // SAFETY: a live swapchain of that device.
            let past = unsafe { c.get_past_presentation_timing(chain) };
            for p in past.unwrap_or_default() {
                self.shown(p.present_id, p.actual_present_time / 1000);
            }
        }
        if self.hold <= 0.0 {
            self.hold = self.interval;
        }
        let at = self.asked as f64 + self.hold;
        vk::PresentTimeGOOGLE {
            present_id: self.number.wrapping_add(1),
            desired_present_time: at as u64 * 1000,
        }
    }

    fn shown(&mut self, number: u32, at: u64) {
        let made = number & 1 != 0;
        if let Some(s) = &mut self.seen {
            s.picture(made, at);
        }
        if made {
            self.seen_made = (number, at);
            return;
        }
        let (n, before) = self.seen_made;
        let apart = at.saturating_sub(before) as f64;
        if n.wrapping_add(1) == number && apart < LONGEST_US && self.interval > 0.0 {
            let off = self.interval.mul_add(0.5, -apart);
            self.hold = off
                .mul_add(WEIGHT, self.hold)
                .clamp(0.0, 2.0 * self.interval);
        }
    }
}

/// The time the display's clock has, in microseconds.
pub(super) fn clock() -> u64 {
    #[cfg(target_os = "macos")]
    {
        let mut t = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: it writes the time there.
        unsafe { libc::clock_gettime(libc::CLOCK_UPTIME_RAW, &raw mut t) };
        t.tv_sec as u64 * 1_000_000 + t.tv_nsec as u64 / 1000
    }
    #[cfg(not(target_os = "macos"))]
    crate::clock::us()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at_60_on_120() -> Pace {
        let mut p = Pace {
            refresh: 8333.0,
            ..Pace::default()
        };
        for n in 1..20 {
            p.frame(n * 16_667);
        }
        p
    }

    /// Made pictures are ready 7 ms after they are asked for, and none is seen before the frame ahead of it.
    #[test]
    fn a_frame_comes_half_a_frame_after_the_made_one_wherever_it_starts() {
        for start in [1000.0, 9000.0, 25_000.0, 33_000.0] {
            let mut p = at_60_on_120();
            assert!(p.has_room());
            p.hold = start;
            let (mut last, mut apart) = (0, 0);
            for n in 0..300 {
                let now = 1_000_000 + n * 16_667;
                let made = p.made(now);
                assert_eq!((made.present_id & 1, made.desired_present_time), (1, 0));
                let real = p.real(vk::SwapchainKHR::null());
                let made_at = (now + 7000).max(last + 3000);
                last = (real.desired_present_time / 1000).max(made_at + 500);
                p.shown(made.present_id, made_at);
                p.shown(real.present_id, last);
                apart = last - made_at;
            }
            assert!(apart.abs_diff(8333) < 50, "{start}: {apart}");
            assert!((p.hold - 15_333.0).abs() < 50.0, "{start}: {}", p.hold);
        }
    }

    #[test]
    fn a_display_as_fast_as_the_game_has_no_room() {
        let mut p = at_60_on_120();
        p.refresh = 16_667.0;
        assert!(!p.has_room());
        assert!(!Pace::default().has_room());
    }

    #[test]
    fn a_pause_and_a_late_answer_dont_count() {
        let mut p = at_60_on_120();
        p.frame(20 * 16_667 + 2_000_000);
        assert!(!p.has_room());
        p.shown(4, 5);
        assert!(p.hold.abs() < f64::EPSILON);
    }
}
