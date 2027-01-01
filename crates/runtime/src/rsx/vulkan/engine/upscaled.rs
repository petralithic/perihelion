//! The picture of an upscaler's library, for a draw that reads `rsx_upscaled` ([`crate::rsx::outside`]).

use super::Engine;
use super::bound::Bindings;
use super::inputs::{Drawing, at};
use super::objects::{Kind, Object};
use super::open::{First, here};
use crate::rsx::vulkan::outside::Work;
#[cfg(target_os = "macos")]
use crate::rsx::{
    metalfx::{On, Pictures, Scaler},
    vulkan::metal,
};
use crate::rsx::{outside, own_scene};
use ash::vk::{self, Format, Handle, ImageUsageFlags as Usage};
use std::time::Instant;
use upscale_link::{Frame, Image};

/// What makes the picture.
enum By {
    Library(Work),
    #[cfg(target_os = "macos")]
    MetalFx(Box<Scaler>),
}

#[derive(Default)]
pub struct Upscaled {
    /// None once it is known that there is none.
    by: Option<Option<By>>,
    /// The picture, an engine object, 0 for none.
    output: u32,
    size: [u32; 2],
    /// The frame it was last asked for in, as the history counts them, and when.
    made_in: Option<u32>,
    at: Option<Instant>,
    /// The frame that last began with a cut.
    pub(super) cut_in: Option<u32>,
    /// Frames asked for.
    runs: u64,
    /// Draws whose scene and depth don't go together.
    unfit: u64,
}

impl Upscaled {
    /// # Safety
    /// The device is live, and idle.
    pub(super) unsafe fn close(self) {
        if let Some(Some(By::Library(work))) = self.by {
            // SAFETY: the caller's contract.
            unsafe { work.close() };
        }
    }
}

/// All before it is done, and seen by all after it.
///
/// # Safety
/// `cmd` is being recorded, outside a pass.
pub(super) unsafe fn barrier(d: &ash::Device, cmd: vk::CommandBuffer) {
    let all = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
    let all = vk::MemoryBarrier::default()
        .src_access_mask(all)
        .dst_access_mask(all);
    let stage = vk::PipelineStageFlags::ALL_COMMANDS;
    let none = vk::DependencyFlags::empty();
    // SAFETY: the caller's contract.
    unsafe { d.cmd_pipeline_barrier(cmd, stage, stage, none, &[all], &[], &[]) };
}

fn named(o: &Object, image: vk::Image) -> Image {
    Image {
        image: image.as_raw(),
        view: o.image.view.as_raw(),
        format: o.format.as_raw(),
        width: o.size[0],
        height: o.size[1],
    }
}

impl By {
    fn open() -> Option<Self> {
        // The built-in one draws the scene itself, then.
        if own_scene::chooser().is_some() {
            return None;
        }
        #[cfg(target_os = "macos")]
        if outside::metal_fx() {
            let event = metal::event().unwrap_or_default();
            // SAFETY: `MoltenVK`'s live objects, or null.
            let on = unsafe { On::of([metal::own_device(), event]) };
            let scaler = on.and_then(Scaler::new);
            let says = if scaler.is_some() {
                "ready"
            } else {
                "can't work here"
            };
            eprintln!("[RSX vulkan] upscaler: MetalFX {says}");
            return scaler.map(|s| Self::MetalFx(Box::new(s)));
        }
        Work::open().map(Self::Library)
    }
}

impl Engine {
    /// The image it makes its picture in, `size` large.
    fn upscaled_target(&mut self, u: &mut Upscaled, size: [u32; 2]) -> bool {
        if u.size == size {
            return u.output != 0;
        }
        self.release(std::mem::take(&mut u.output));
        u.size = size;
        let usage = Usage::STORAGE | Usage::TRANSFER_DST;
        let made = self.own_texture((Format::R16G16B16A16_SFLOAT, 8), size, size, usage);
        u.output = made.unwrap_or(0);
        u.output != 0
    }

    /// The upscaled picture, asked for by the frame's first draw that reads it. None where there is none this frame.
    ///
    /// # Safety
    /// What `b` points to is readable, and its objects live.
    pub(super) unsafe fn upscaled_image(
        &mut self,
        b: &mut Bindings,
        d: &Drawing,
        frame: u32,
    ) -> Option<u32> {
        if self.inputs.upscaled.made_in == Some(frame) {
            return Some(self.inputs.upscaled.output).filter(|n| *n != 0);
        }
        let mut u = std::mem::take(&mut self.inputs.upscaled);
        // SAFETY: the caller's contract.
        let made = unsafe { self.upscale(&mut u, b, d, frame) };
        self.inputs.upscaled = u;
        made
    }

    /// # Safety
    /// As [`Self::upscaled_image`]'s.
    unsafe fn upscale(
        &mut self,
        u: &mut Upscaled,
        b: &mut Bindings,
        d: &Drawing,
        frame: u32,
    ) -> Option<u32> {
        u.by.get_or_insert_with(By::open).as_ref()?;
        let scene = (b.units & 1 != 0).then_some(b.textures[0])?;
        let from = *self.objects.at(scene);
        let depth = self.inputs.bound[at::DEPTH];
        let deep = *self.objects.at(depth);
        let out = self.get(d.colour, Kind::Colour)?.size;
        // The scene is a copy, the target itself, or a view of it.
        let fits = matches!(from.kind, Kind::Texture | Kind::Colour | Kind::View)
            && from.image.view != vk::ImageView::null()
            && deep.kind == Kind::Texture
            && (deep.format, deep.size) == (Format::R32_SFLOAT, from.size);
        if !fits {
            // The first frames have no history, and so no depth.
            u.unfit += 1;
            if u.unfit.is_power_of_two() {
                let ([w, h], [a, b]) = (from.size, deep.size);
                eprintln!(
                    "[RSX vulkan] upscaler: left out {} times: {:?} {w}x{h}, depth {:?} {a}x{b}",
                    u.unfit, from.kind, deep.format
                );
            }
            return None;
        }
        if !self.upscaled_target(u, out) {
            return None;
        }
        // SAFETY: the caller's contract.
        let motion = unsafe { self.motion_image(b, frame) }?;
        let moved = *self.objects.at(motion);
        if moved.size != from.size {
            return None;
        }

        let now = self.operation(First::All, here())?;
        let (at, last) = (Instant::now(), u.at);
        let follows = u.made_in.is_some_and(|m| m.wrapping_add(1) == frame);
        let cut = outside::take_cut();
        if cut {
            u.cut_in = Some(frame);
        }
        let to = *self.objects.at(u.output);
        // A view is of its target's image.
        let whole = if from.kind == Kind::View {
            self.objects.at(from.copy).image.image
        } else {
            from.image.image
        };
        let ask = Frame {
            number: u64::from(frame),
            colour: named(&from, whole),
            depth: named(&deep, deep.image.image),
            motion: named(&moved, moved.image.image),
            output: named(&to, to.image.image),
            jitter: self.inputs.jitter(),
            exposure: 1.0,
            seconds: last.map_or(0.0, |t| (at - t).as_secs_f32()),
            reset: u32::from(cut || !follows || u.runs == 0),
            camera: outside::camera(),
        };
        // SAFETY: live images in the layout it wants, in a batch outside a pass.
        let done = match u.by.as_mut()?.as_mut()? {
            By::Library(work) => unsafe {
                barrier(&self.device, now.cmd);
                let done = work.run(now.cmd, &ask);
                barrier(&self.device, now.cmd);
                done
            },
            #[cfg(target_os = "macos")]
            By::MetalFx(scaler) => {
                // SAFETY: as above.
                unsafe {
                    barrier(&self.device, now.cmd);
                    self.metal_fx(scaler, &ask)
                }
            }
        };
        // The draw binds its own again.
        b.foreign = 1;
        if !done {
            return None;
        }
        (u.made_in, u.at) = (Some(frame), Some(at));
        u.runs += 1;
        if u.runs.is_power_of_two() {
            let ([w, h], [a, b]) = (from.size, out);
            eprintln!(
                "[RSX vulkan] upscaler: frame {}, {w}x{h} to {a}x{b}",
                u.runs
            );
        }
        Some(u.output)
    }
}

/// The game's own renderer ([`own_scene`]).
#[derive(Default)]
pub struct Scene {
    /// None until it is asked for, and inside when it can't work.
    work: Option<Option<Work>>,
    /// Frames it drew, and when the last was.
    runs: u64,
    at: Option<Instant>,
}

impl Scene {
    /// # Safety
    /// The device is live, and idle.
    pub(super) unsafe fn close(self) {
        if let Some(Some(work)) = self.work {
            // SAFETY: the caller's contract.
            unsafe { work.close() };
        }
    }
}

impl Engine {
    /// The scene of the game's own renderer into a colour and a depth target, `size` large from their
    /// first corner: whether it is there.
    ///
    /// # Safety
    /// The two are live.
    pub(super) unsafe fn put_scene(&mut self, into: [u32; 2], size: [u32; 2]) -> bool {
        let mut s = std::mem::take(&mut self.scene);
        // SAFETY: the caller's contract.
        let done = unsafe { self.draw_scene(&mut s, into, size) }.unwrap_or(false);
        self.scene = s;
        done
    }

    /// # Safety
    /// As [`Self::put_scene`]'s.
    unsafe fn draw_scene(
        &mut self,
        s: &mut Scene,
        [colour, depth]: [u32; 2],
        size: [u32; 2],
    ) -> Option<bool> {
        let to = self.get(colour, Kind::Colour)?;
        let deep = self.get(depth, Kind::Depth)?;
        s.work.get_or_insert_with(Work::open).as_ref()?;
        let corner = |o: &Object| Image {
            width: size[0].min(o.size[0]),
            height: size[1].min(o.size[1]),
            ..named(o, o.image.image)
        };
        let now = self.operation(First::All, here())?;
        let (at, last) = (Instant::now(), s.at.replace(Instant::now()));
        let ask = Frame {
            number: s.runs,
            colour: corner(&to),
            depth: corner(&deep),
            motion: Image::default(),
            output: Image::default(),
            jitter: self.inputs.jitter(),
            exposure: 1.0,
            seconds: last.map_or(0.0, |t| (at - t).as_secs_f32()),
            reset: u32::from(s.runs == 0),
            camera: outside::camera(),
        };
        let work = s.work.as_mut()?.as_mut()?;
        // SAFETY: live images in the layout it wants, in a batch outside a pass.
        let done = unsafe {
            barrier(&self.device, now.cmd);
            let done = work.run(now.cmd, &ask);
            barrier(&self.device, now.cmd);
            done
        };
        if done {
            for o in [colour, depth] {
                self.clears.written(o);
                self.overwritten(o);
            }
            s.runs += 1;
            if s.runs.is_power_of_two() {
                let ([w, h], [x, y], [a, b]) = (size, to.size, deep.size);
                eprintln!(
                    "[RSX vulkan] own scene: frame {}, {w}x{h} of {x}x{y} {:?}, depth {a}x{b} {:?}",
                    s.runs, to.format, deep.format
                );
            }
        }
        Some(done)
    }
}

#[cfg(target_os = "macos")]
impl Engine {
    /// The picture through MetalFX, between what was recorded so far and what comes. Whether it is made.
    ///
    /// # Safety
    /// `f` names live images, and the pass is over.
    unsafe fn metal_fx(&mut self, scaler: &mut Scaler, f: &Frame) -> bool {
        let images = [f.colour, f.depth, f.motion, f.output];
        let behind = images.map(|i| metal::texture(vk::ImageView::from_raw(i.view)));
        // SAFETY: `MoltenVK`'s live textures, or null.
        let Some(pictures) = (unsafe { Pictures::of(behind) }) else {
            return false;
        };
        let none = vk::Semaphore::null();
        metal::between(
            // SAFETY: no semaphores.
            || {
                unsafe { self.submit(false, none, none) };
            },
            |turn| scaler.run(&pictures, f.jitter, f.reset != 0, turn),
        )
    }
}
