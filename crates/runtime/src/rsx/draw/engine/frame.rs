//! Clears, and the end of a frame.

use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering::Acquire, Ordering::Relaxed};

use super::draw::{CLEAR_DEPTH, CLEAR_STENCIL};
use super::memory::{guest, world};
use super::{Drawing, LAST_DRAWS, Z16, grid, rgba, scale, scissor};
use crate::clock;
use crate::rsx::be_proxy::backend::Backend;
use crate::rsx::dispatch::Rsx;
use crate::rsx::draw::diag::{self, flag, stats, view};
use crate::rsx::draw::geometry::ahead;
use crate::rsx::draw::textures::config::MAX_ENTRIES;
use crate::rsx::draw::watched::Watched;
use crate::rsx::{gcm, msaa};

/// `CLEAR_SURFACE`'s bits.
const DEPTH: u32 = 1;
const STENCIL: u32 = 2;
const COLOUR: u32 = 0xF0;

const M_CLEAR_COLOUR: u32 = 0x1D90;
/// Z24S8, whatever the buffer's format.
const M_CLEAR_DEPTH: u32 = 0x1D8C;

/// `rsx_backend_wrap_fn`: gets the table the engine draws through, returns the one to draw through
/// from then on, or null to keep it.
pub type Wrap = unsafe extern "C" fn(*const Backend) -> *const Backend;
/// A [`Wrap`] that the next present takes, or null. Set from any thread.
pub(super) static WRAP: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

/// A display buffer: location, offset, pitch, width and height. One without a size is none.
pub(super) struct Display([AtomicU32; 5]);

/// Those the title registered, by its buffer ids. Set from any thread, each before a flip names it.
pub(super) static DISPLAYS: [Display; 8] = [const { Display([const { AtomicU32::new(0) }; 5]) }; 8];

impl Display {
    pub fn set(&self, info: [u32; 5]) {
        for (to, v) in self.0.iter().zip(info) {
            to.store(v, Relaxed);
        }
    }

    /// Where it is and its size.
    fn get(&self) -> Option<([u32; 2], [u32; 2])> {
        let [location, offset, _, w, h] = self.0.each_ref().map(|v| v.load(Relaxed));
        (w != 0 && h != 0).then_some(([location, offset], [w, h]))
    }
}

/// The size of the image for a pass of `extent` pixels at `at`: all of the display buffer there, for
/// a pass that is as wide and at most a quarter shorter.
///
/// Quest for Booty fills its 1280x720 buffer with black, then draws the scene into rows 8 to 711 of
/// it. As an image of its own, the scene's had whatever colour was in the rows above, and was
/// stretched over the screen.
pub(super) fn image_size(at: [u32; 2], pitch: u32, extent: [u32; 2]) -> [u32; 2] {
    let [w, h] = extent;
    let whole = |d: &Display| {
        let [location, offset, row, dw, dh] = d.0.each_ref().map(|v| v.load(Relaxed));
        ([location, offset] == at && (row, dw) == (pitch, w) && h < dh && h >= dh - dh / 4)
            .then_some([w, dh])
    };
    DISPLAYS.iter().find_map(whole).unwrap_or(extent)
}

/// The clear value as the depth it means. The game's shadow maps are 16-bit and it clears them with
/// `0xFFFFFF00`, whose low half would be a little less than the far plane: the ground behind every
/// caster was a dark slab.
fn far(value: u32) -> f32 {
    if value == 0 {
        1.0
    } else {
        (value >> 8) as f32 / 16_777_215.0
    }
}

impl Drawing {
    /// `CLEAR_SURFACE`.
    pub(super) fn clear_surface(&mut self, rsx: &Rsx, mask: u32) {
        let be = self.be;
        let sf = rsx.surface();
        let grid = grid(rsx);
        let slots = self.targets(&sf, grid);
        let targets = &slots.0[..slots.1];
        let Some(&first) = targets.first() else {
            return;
        };
        let to = self.held.colour()[first];
        // A clear is cut by the scissor and the clip.
        let [x, y, w, h] = scissor(rsx, grid, [to.w, to.h]);
        if w == 0 || h == 0 {
            return;
        }
        let whole = [x, y, w, h] == [0, 0, to.w, to.h];
        let depth = if mask & (DEPTH | STENCIL) == 0 {
            None
        } else {
            self.pass_depth(&sf, grid)
        };
        if diag::on(flag::DRAWS) {
            diag::clear(&self.view(rsx), &view::Targets::new(targets, depth));
        }
        let memory = guest();
        // Without a colour target, though the set above has A, it is of depth and stencil alone.
        if mask & COLOUR != 0 && sf.color_target != 0 {
            let colour = rgba(rsx.reg(M_CLEAR_COLOUR));
            // Each of them: a deferred pass clears its whole G-buffer with one.
            for &slot in targets {
                let handle = self.held.colour()[slot].handle;
                // SAFETY: the live backend's functions with its own `user` and a handle it gave.
                unsafe {
                    match (be.clear_color_rect, be.clear_color) {
                        (Some(f), _) if !whole => f(be.user, handle, colour.as_ptr(), x, y, w, h),
                        (_, Some(f)) => f(be.user, handle, colour.as_ptr()),
                        _ => {}
                    }
                }
            }
            let mut mem = Watched(&memory);
            self.held
                .wrote_colour(&mut world(be, &mut mem, self.frames), targets, false);
        }
        let Some(z) = depth else { return };
        let mut planes = 0;
        if mask & DEPTH != 0 {
            planes |= CLEAR_DEPTH;
        }
        if mask & STENCIL != 0 {
            planes |= CLEAR_STENCIL;
        }
        // One that leaves something of a new buffer alone must not leave it undefined.
        if !whole || planes != CLEAR_DEPTH | CLEAR_STENCIL {
            self.first_clear(z);
        }
        let value = rsx.reg(M_CLEAR_DEPTH);
        let (d, s) = (far(value), (value & 0xFF) as u8);
        let key = value & 0xFFFF_FFF0 ^ sf.depth_format & 7;
        if self.said.clears.len() < 16 && !self.said.clears.contains(&key) {
            self.said.clears.push(key);
            eprintln!(
                "[rsx engine] depth clear: {} zeta {}:0x{:08X} {}x{}, value 0x{value:08X} -> {d:.6}",
                if sf.depth_format == Z16 {
                    "Z16"
                } else {
                    "Z24S8"
                },
                sf.zeta_location,
                sf.zeta_offset,
                sf.clip_w,
                sf.clip_h
            );
        }
        let handle = self.held.depth()[z].handle;
        // SAFETY: the live backend's functions with its own `user` and a handle it gave.
        unsafe {
            match (be.clear_depth_stencil_rect, be.clear_depth_stencil) {
                (Some(f), _) if !whole => f(be.user, handle, planes, d, s, x, y, w, h),
                (_, Some(f)) => f(be.user, handle, planes, d, s),
                _ => {}
            }
        }
        // The RSX fills the buffer's memory, so this is a write: a shadow map with nothing in it
        // reads as the far plane.
        if mask & DEPTH != 0 {
            let mut mem = Watched(&memory);
            let mut world = world(be, &mut mem, self.frames);
            self.held.wrote_depth(&mut world, z, sf.zeta_pitch);
        } else {
            self.held.cleared_depth(z, false);
        }
    }

    /// The image of display buffer `id`. Not whatever is bound: at a flip that is often a shadow
    /// map or a step of a post process.
    fn shown(&mut self, rsx: &Rsx, id: u32) -> Option<usize> {
        let registered = DISPLAYS.get(id as usize).and_then(|d| {
            d.get().or_else(|| {
                let info = gcm::DISPLAYS.get(id)?;
                d.set([0, info.offset, info.pitch, info.width, info.height]);
                d.get()
            })
        });
        if let Some(([location, offset], size)) = registered {
            // One nothing has drawn into yet shows the last frame again.
            let found = self.held.front(location, offset, size);
            if let Some(slot) = found.or_else(|| self.held.shown()) {
                return Some(slot);
            }
        }
        let (slots, n) = self.targets(&rsx.surface(), grid(rsx));
        slots[..n].first().copied()
    }

    /// A flip to display buffer `id` ends the frame.
    pub(super) fn present(&mut self, rsx: &Rsx, id: u32) {
        let Some(slot) = self.shown(rsx, id) else {
            return;
        };
        if diag::on(flag::DRAWS) {
            diag::present(&self.view(rsx), slot as u32);
        }
        self.held.show(slot);
        if let Some(f) = self.be.present {
            // SAFETY: the live backend's function with its own `user` and a handle it gave.
            unsafe { f(self.be.user, self.held.colour()[slot].handle) };
        }
        self.wrap();
        if let Some(c) = &mut self.conditional {
            c.present();
        }
        let be = self.be;
        let pressure = scale::g_rsx_vram_pressure.swap(0, Relaxed) != 0;
        let late = self.textures.pack().late();
        // The textures by the number of the frame that drew with them.
        let another = self.textures.poll(self.frames, late, be);
        if self.textures.trim(self.frames, pressure, be) || another {
            self.held.rebind();
        }
        self.frames = self.frames.wrapping_add(1);
        let memory = guest();
        let mut mem = Watched(&memory);
        let mut world = world(be, &mut mem, self.frames);
        if msaa::new_frame() {
            self.held.drop_two_sample(&world);
        }
        if diag::on(flag::STATS) && self.frames.is_multiple_of(self.options.stats_every) {
            self.statistics();
        }
        let began = clock::us();
        let held = self.held.end_frame(&mut world, pressure);
        let every = if self.options.memory { 120 } else { 3600 };
        if self.frames.is_multiple_of(every) {
            self.memory_report(&held);
        }
        if self.ahead {
            ahead::present(began, self.frames, self.guest_draws);
        } else {
            self.geometry
                .present(began, self.frames, self.guest_draws, be);
        }
        let took = clock::us().saturating_sub(began);
        if took >= 20_000 && self.said.slow.first(100) {
            eprintln!(
                "[present-slow] frame {}: memory budget enforcement {:.1} ms",
                self.frames,
                took as f64 / 1e3
            );
        }
        LAST_DRAWS.store(self.guest_draws, Relaxed);
        self.guest_draws = 0;
    }

    /// Takes a backend that a mesh replacement put around this one.
    fn wrap(&mut self) {
        if WRAP.load(Relaxed).is_null() {
            return;
        }
        let wrap = WRAP.swap(std::ptr::null_mut(), Acquire);
        if wrap.is_null() {
            return;
        }
        // SAFETY: only `Wrap`s are stored there. What one returns is null or a table that stays.
        let another = unsafe { std::mem::transmute::<*mut (), Wrap>(wrap)(self.be).as_ref() };
        if let Some(be) = another {
            self.take(be);
            super::ffi::set(be);
        }
    }

    fn statistics(&self) {
        let (geom_bytes, block_bytes) = if self.ahead {
            ahead::statistics();
            ahead::held()
        } else {
            self.geometry.held()
        };
        diag::report(&stats::Held {
            geom_bytes,
            block_bytes,
            textures: self.textures.held().0 as u32,
            max_textures: MAX_ENTRIES,
            surfaces: self.held.colour().len() as u32,
            depths: self.held.depth().len() as u32,
        });
        if let Some(report) = super::ffi::backend_report() {
            // SAFETY: the backend's own, set for this.
            unsafe { report() };
        }
    }

    fn memory_report(&self, held: &crate::rsx::draw::held::Usage) {
        let mb = |bytes: u64| bytes as f64 / 1_048_576.0;
        let (n, bytes) = self.textures.held();
        let totals = self.textures.totals();
        eprintln!(
            "[rsx mem] frame {}: textures {n} ({:.0} MB / {:.0}), targets {} ({:.0} MB / {:.0}), \
             depth {} ({:.0} MB / {:.0}); evicted {} / {} / {}; evicted textures decoded again {}",
            self.frames,
            mb(bytes),
            mb(self.textures.config.limits.bytes),
            self.held.colour().len(),
            mb(held.colour_bytes),
            mb(held.colour_budget),
            self.held.depth().len(),
            mb(held.depth_bytes),
            mb(held.depth_budget),
            totals.evicted,
            held.evicted.colour,
            held.evicted.depth,
            totals.remade
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_far_plane() {
        assert_eq!(far(0), 1.0);
        assert_eq!(far(0xFFFF_FF00), 1.0);
        assert_eq!(far(0x8000_0000), 8_388_608.0 / 16_777_215.0);
    }
}
