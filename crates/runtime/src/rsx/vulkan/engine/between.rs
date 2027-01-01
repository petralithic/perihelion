//! Frame generation: the picture halfway between the last frame and this one, shown before it ([`crate::rsx::outside`]
//! says who makes it).
//!
//! It takes what a temporal pass has: the scene's depth and motion. The picture is kept right after that pass, before
//! the game draws its HUD over it, so that only the scene moves; the HUD is taken from the finished frame.

use super::Engine;
use super::bound::Bindings;
use super::inputs::at;
use super::objects::Kind;
use super::open::{First, here};
use crate::rsx::metalfx::{Interpolator, On, Pair, Seen};
use crate::rsx::outside;
use crate::rsx::vulkan::memory::Image;
use crate::rsx::vulkan::metal;
use ash::vk::{self, Format, ImageUsageFlags as Usage};
use std::time::Instant;

/// The frame's scene, by its objects.
#[derive(Clone, Copy)]
struct Scene {
    frame: u32,
    depth: u32,
    motion: u32,
    jitter: [f32; 2],
    cut: bool,
}

#[derive(Default)]
pub struct Between {
    /// None once it is known that there is none.
    by: Option<Option<Box<Interpolator>>>,
    scene: Option<Scene>,
    /// This frame's picture before its HUD and the last one's, engine objects (0 for none), and their frames.
    plain: [(u32, Option<u32>); 2],
    /// The last frame one was made for, and when.
    made_in: Option<u32>,
    at: Option<Instant>,
    runs: u64,
}

impl Between {
    /// Object `n` is going.
    pub(super) fn released(&mut self, n: u32) {
        for (held, _) in &mut self.plain {
            if *held == n {
                *held = 0;
            }
        }
        if self.scene.is_some_and(|s| s.depth == n || s.motion == n) {
            self.scene = None;
        }
    }
}

impl Engine {
    /// Before the temporal pass, once what it reads is bound.
    ///
    /// # Safety
    /// As [`Self::before`]'s.
    pub(super) unsafe fn scene_seen(&mut self, b: &mut Bindings, frame: u32) {
        if !outside::makes_frames() || self.inputs.between.scene.is_some_and(|s| s.frame == frame) {
            return;
        }
        let depth = self.inputs.bound[at::DEPTH];
        let deep = self.objects.at(depth);
        if (deep.kind, deep.format) != (Kind::Texture, Format::R32_SFLOAT) {
            return;
        }
        let size = deep.size;
        // SAFETY: the caller's contract.
        let Some(motion) = (unsafe { self.motion_image(b, frame) }) else {
            return;
        };
        if self.objects.at(motion).size != size {
            return;
        }
        self.inputs.between.scene = Some(Scene {
            frame,
            depth,
            motion,
            jitter: self.inputs.jitter(),
            // The upscaler, which comes first, may have taken it.
            cut: outside::take_cut() || self.inputs.upscaled.cut_in == Some(frame),
        });
    }

    /// After the temporal pass into `colour`, before the HUD.
    pub(super) fn scene_shown(&mut self, colour: u32, frame: u32) {
        let seen = self.inputs.between.scene.is_some_and(|s| s.frame == frame);
        let Some(c) = self.get(colour, Kind::Colour).filter(|_| seen) else {
            return;
        };
        let mut plain = self.inputs.between.plain;
        if plain[0].1 != Some(frame) {
            plain.swap(0, 1);
        }
        self.inputs.between.plain = plain;
        let made = self.remade(
            plain[0].0,
            (c.format, c.bpp),
            c.size,
            c.guest_size(),
            Usage::TRANSFER_DST,
        );
        let n = made.map_or(0, |(n, _)| n);
        let copied = n != 0 && self.copy_into(colour, n);
        self.inputs.between.plain[0] = (n, copied.then_some(frame));
    }

    /// The picture between the last frame and the one just drawn, made in `into` from `whole`, the finished frame.
    /// Whether there is one.
    pub(super) fn made_between(&mut self, whole: &Image, into: &Image, size: [u32; 2]) -> bool {
        // The count went on when the frame's draws were over.
        let frame = self.inputs.frame().wrapping_sub(1);
        let now = Instant::now();
        let u = &mut self.inputs.between;
        let last = u.at.replace(now);
        let Some(s) = u.scene.filter(|s| s.frame == frame && !s.cut) else {
            return false;
        };
        let [(new, new_in), (old, old_in)] = u.plain;
        if new_in != Some(frame) || old_in != Some(frame.wrapping_sub(1)) {
            return false;
        }
        let [a, b] = [new, old].map(|n| *self.objects.at(n));
        if a.size != size || b.size != size || a.format != b.format {
            return false;
        }
        let mut by = self.inputs.between.by.take();
        let maker = by.get_or_insert_with(|| {
            let event = metal::event().unwrap_or_default();
            // SAFETY: `MoltenVK`'s live objects, or null.
            let on = unsafe { On::of([metal::own_device(), event]) };
            on.and_then(Interpolator::new).map(Box::new)
        });
        let done = maker.as_mut().is_some_and(|m| {
            let views = [
                a.image.view,
                b.image.view,
                whole.view,
                self.objects.at(s.depth).image.view,
                self.objects.at(s.motion).image.view,
                into.view,
            ];
            // SAFETY: `MoltenVK`'s live textures, or null.
            let Some(pair) = (unsafe { Pair::of(views.map(metal::texture)) }) else {
                return false;
            };
            // It splits the batch, which has to be open.
            let Some(open) = self.operation(First::All, here()) else {
                return false;
            };
            // SAFETY: the batch is outside a pass.
            unsafe { super::upscaled::barrier(&self.device, open.cmd) };
            let camera = outside::camera();
            let seen = Seen {
                jitter: s.jitter,
                seconds: last.map_or(1.0 / 60.0, |t| (now - t).as_secs_f32()),
                near: if camera.near > 0.0 { camera.near } else { 0.1 },
                angle: if camera.angle > 0.0 {
                    camera.angle
                } else {
                    1.0
                },
            };
            let follows = self.inputs.between.made_in == Some(frame.wrapping_sub(1));
            let none = vk::Semaphore::null();
            metal::between(
                || {
                    // SAFETY: no semaphores.
                    unsafe { self.submit(false, none, none) };
                },
                |turn| m.run(&pair, seen, !follows, turn),
            )
        });
        let u = &mut self.inputs.between;
        u.by = by;
        if done {
            u.made_in = Some(frame);
            u.runs += 1;
            if u.runs.is_power_of_two() {
                eprintln!("[RSX vulkan] frame generation: picture {}", u.runs);
            }
        }
        done
    }
}
