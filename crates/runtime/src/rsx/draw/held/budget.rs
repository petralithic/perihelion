//! What goes at the end of a frame.
//!
//! A level draws into new addresses and sizes all the time. Memory is bounded in bytes: over the
//! budget, what no draw of the last second used goes, the oldest first, and only what loses
//! nothing. Over twice the budget, what does lose something goes too.

use super::colour::{Loss, Retired};
use super::{Evicted, Held, Watch, World};
use crate::rsx::depth_maps;

/// A second, in frames.
const SECOND: u32 = 60;
/// A list over its budget but not over twice that is looked through this often.
const PATIENCE: u32 = 30;

/// How full each list is, for the memory report.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub colour_bytes: u64,
    pub colour_budget: u64,
    pub depth_bytes: u64,
    pub depth_budget: u64,
    pub evicted: Evicted,
}

/// What a pass over one list may do.
struct Pass {
    /// It ends at this many bytes.
    to: u64,
    /// Only what loses nothing goes, even under the budget.
    sweep: bool,
    /// Anything may go.
    hard: bool,
}

impl Pass {
    /// Whether there is one now. `waited` is the frames since the last.
    const fn new(
        bytes: u64,
        budget: u64,
        pressure: bool,
        sweeps: bool,
        waited: u32,
    ) -> Option<Self> {
        let hard = bytes > budget.saturating_mul(2);
        let sweep = sweeps && !pressure && bytes <= budget && waited >= SECOND;
        let over = bytes > budget && (hard || waited >= PATIENCE);
        if !(over || sweep || (pressure && bytes != 0)) {
            return None;
        }
        let below = budget / 10 * 9;
        // The card ran out: below the budget, which is a fixed size and not what the card has.
        let less = bytes / 4 * 3;
        let to = if sweep {
            0
        } else if pressure && less < below {
            less
        } else {
            below
        };
        Some(Self { to, sweep, hard })
    }
}

impl Held {
    /// A frame ends. Its number is `world.frame`, which the next one's draws have.
    pub fn end_frame<M: Watch>(&mut self, world: &mut World<'_, M>, pressure: bool) -> Usage {
        let frame = world.frame;
        // What this frame used is above the clock at the end of the one before.
        let this = self.began_at(frame.wrapping_sub(1));
        self.frame_began = self.serial;
        self.began[(frame % 64) as usize] = self.serial;
        let second = self.began_at(frame.wrapping_sub(SECOND));
        let idle = this.min(second);
        if pressure && self.said.pressure.say(16) {
            eprintln!("[rsx mem] frame {frame}: video memory ran out: evicting below the budgets");
        }

        self.trim_parts(world, if pressure { this } else { idle });
        let mut colour_bytes = self.colour_bytes(world);
        let waited = frame.wrapping_sub(self.colour_scan);
        let budget = self.config.colour_bytes;
        if let Some(pass) = Pass::new(colour_bytes, budget, pressure, self.config.sweep, waited) {
            self.colour_scan = frame;
            colour_bytes = self.trim_colour(world, &pass, colour_bytes, idle);
        }

        if self.config.sweep && frame.is_multiple_of(2) {
            self.sweep_shadows(world, self.began_at(frame.wrapping_sub(2)));
        }
        let mut depth_bytes = self.depth.iter().map(|z| z.bytes(world)).sum();
        let waited = frame.wrapping_sub(self.depth_scan);
        let budget = self.config.depth_bytes;
        if let Some(pass) = Pass::new(depth_bytes, budget, pressure, self.config.sweep, waited) {
            self.depth_scan = frame;
            depth_bytes = self.trim_depth(world, &pass, depth_bytes, idle);
        }
        Usage {
            colour_bytes,
            colour_budget: self.config.colour_bytes,
            depth_bytes,
            depth_budget: self.config.depth_bytes,
            evicted: self.evicted,
        }
    }

    const fn began_at(&self, frame: u32) -> u64 {
        self.began[(frame % 64) as usize]
    }

    fn colour_bytes<M>(&self, world: &World<'_, M>) -> u64 {
        self.colour
            .iter()
            .map(|c| world.scales.bytes(c.bytes(), [c.w, c.h]))
            .sum()
    }

    fn trim_colour<M: Watch>(
        &mut self,
        world: &mut World<'_, M>,
        pass: &Pass,
        mut bytes: u64,
        idle: u64,
    ) -> u64 {
        let most = match pass {
            Pass { sweep: true, .. } => Loss::Nothing,
            Pass { hard: true, .. } => Loss::Pixels,
            Pass { .. } => Loss::WriteBack,
        };
        let mut order = Vec::new();
        for i in 0..self.colour.len() {
            let last_use = self.colour[i].last_use;
            if Some(i) != self.shown && last_use <= idle {
                let loss = self.loss(world, i);
                if loss <= most {
                    order.push((loss, last_use, i));
                }
            }
        }
        order.sort_unstable();
        let mut gone = vec![false; self.colour.len()];
        for (loss, _, i) in order {
            // A target the GPU never wrote takes nothing, so the sweep ends only at the last.
            if bytes <= pass.to && !(pass.sweep && loss == Loss::Nothing) {
                break;
            }
            if loss != Loss::Nothing && self.retire(world, i) == Retired::Stays {
                continue;
            }
            let c = &self.colour[i];
            bytes = bytes.saturating_sub(world.scales.bytes(c.bytes(), [c.w, c.h]));
            gone[i] = true;
        }
        self.let_colour_go(world, &gone);
        bytes
    }

    fn trim_depth<M: Watch>(
        &mut self,
        world: &World<'_, M>,
        pass: &Pass,
        mut bytes: u64,
        idle: u64,
    ) -> u64 {
        let mut order: Vec<_> = (0..self.depth.len())
            .filter(|&i| self.depth[i].last_use <= idle)
            .map(|i| (!self.depth_is_dead(i), self.depth[i].last_use, i))
            .filter(|&(lossy, ..)| !lossy || (pass.hard && !pass.sweep))
            .collect();
        order.sort_unstable();
        let mut gone = vec![false; self.depth.len()];
        for (lossy, _, i) in order {
            if bytes <= pass.to {
                break;
            }
            if lossy {
                self.lost(i, "over the hard limit");
            }
            bytes = bytes.saturating_sub(self.depth[i].bytes(world));
            gone[i] = true;
        }
        self.let_depth_go(world, &gone);
        bytes
    }

    /// Shadow maps that another was drawn over go two frames later. The pool moves in every frame,
    /// and a second's worth of dead maps is a lot of memory.
    fn sweep_shadows<M: Watch>(&mut self, world: &World<'_, M>, idle: u64) {
        let gone: Vec<bool> = self
            .depth
            .iter()
            .map(|z| {
                z.last_use <= idle
                    && depth_maps::sweepable(z.w, z.h, self.config.square)
                    && (!z.written
                        || self.depth.iter().any(|o| {
                            o.location == z.location
                                && o.last_write > z.last_write
                                && super::overlap(z.offset, z.span(), o.offset, o.span())
                        }))
            })
            .collect();
        self.let_depth_go(world, &gone);
    }

    fn let_depth_go<M>(&mut self, world: &World<'_, M>, gone: &[bool]) {
        let n = gone.iter().filter(|&&g| g).count();
        if n == 0 {
            return;
        }
        let mut marks = gone.iter();
        self.depth.retain(|z| {
            let gone = marks.next().is_some_and(|&g| g);
            if gone {
                z.release(world.be);
            }
            !gone
        });
        self.evicted.depth += n as u64;
        self.moved();
    }
}
