//! What an `upscale-link` library does around its maker's upscaler ([`Maker`]). The makers want linear light, in and
//! out, and the game's scene and picture are as the display takes them: [`table`] gives the library's functions, which
//! turn one into the other, keep the images for that, and call the maker's part between.
//!
//! With the maker's `DRY` variable set to `1` all but that part is done, which leaves a plainly enlarged picture. That
//! works on every system.

pub mod chain;
mod passes;

use ash::vk::{self, Handle, ImageLayout as Layout};
use passes::{FORMAT, Own, Passes};
use std::ffi::{CStr, OsString, c_char, c_void};
use std::path::PathBuf;
use upscale_link::{Frame, Host, Image, Upscaler};

pub use passes::WHOLE;

/// A frame for a maker. Scene, motion and depth are in the layout `SHADER_READ_ONLY_OPTIMAL`, the picture in `GENERAL`.
pub struct Pictures<'a> {
    /// In linear light, `R16G16B16A16_SFLOAT`.
    pub scene: Image,
    /// As the scene.
    pub picture: Image,
    pub frame: &'a Frame,
    /// Nothing of the frames before belongs here.
    pub reset: bool,
}

/// A maker's upscaler.
pub trait Maker: Sized {
    const NAME: &'static CStr;
    /// What its lines in the log begin with.
    const TAG: &'static str;
    /// The variable that leaves it out.
    const DRY: &'static str;

    /// Whether it makes a picture of `to` from a scene of `from`.
    fn fits(from: [u32; 2], to: [u32; 2]) -> bool;

    /// As [`Upscaler::instance`].
    ///
    /// # Safety
    /// There is the room.
    unsafe fn instance(out: *mut *const c_char, room: u32, api: *mut u32) -> u32;
    /// As [`Upscaler::extensions`].
    ///
    /// # Safety
    /// The host is live and there is the room.
    unsafe fn extensions(host: &Host, out: *mut *const c_char, room: u32) -> u32;
    /// As [`Upscaler::features`].
    ///
    /// # Safety
    /// The host is live, and `chain` begins with a `VkPhysicalDeviceFeatures2`.
    unsafe fn features(host: &Host, chain: *mut c_void) -> *mut c_void;

    /// None when it can't work there, which it says.
    ///
    /// # Safety
    /// The host is live.
    unsafe fn open(host: &Host) -> Option<Self>;
    /// Gets ready for sizes that [`Self::fits`] took.
    ///
    /// # Safety
    /// The device is idle.
    unsafe fn ready(&mut self, from: [u32; 2], to: [u32; 2]) -> bool;
    /// Records a frame's work. False when it couldn't.
    ///
    /// # Safety
    /// `cmd` is being recorded, outside a pass, and the images are live.
    unsafe fn run(&mut self, cmd: *const c_void, it: &Pictures) -> bool;
    /// # Safety
    /// The device is idle.
    unsafe fn close(self);
}

fn dry<M: Maker>() -> bool {
    std::env::var_os(M::DRY).is_some_and(|v| v == "1")
}

/// Where a maker's file is: what the variable `named` says, or `file` beside our library, which the game was told by
/// `PH_UPSCALER`.
#[must_use]
pub fn place(named: &str, file: &str) -> PathBuf {
    let of = |name| std::env::var_os(name).filter(|v| !v.is_empty());
    beside(of(named), of("PH_UPSCALER"), file)
}

fn beside(named: Option<OsString>, own: Option<OsString>, file: &str) -> PathBuf {
    named.map_or_else(
        || {
            own.map(PathBuf::from)
                .and_then(|p| p.parent().map(|d| d.join(file)))
                .unwrap_or_else(|| file.into())
        },
        PathBuf::from,
    )
}

/// Copies up to `room` of the `n` names at `from`, and gives how many there are.
///
/// # Safety
/// There are as many names, and as much room.
pub unsafe fn copy(from: *const *const c_char, n: u32, out: *mut *const c_char, room: u32) -> u32 {
    if !from.is_null() {
        // SAFETY: the caller's contract.
        unsafe { std::ptr::copy_nonoverlapping(from, out, n.min(room) as usize) };
    }
    n
}

/// Vulkan's handle of a link's.
#[must_use]
pub fn raw<T: Handle>(p: *const c_void) -> T {
    T::from_raw(p.expose_provenance() as u64)
}

/// The functions of the host's instance.
///
/// # Safety
/// The host is live.
#[must_use]
pub unsafe fn calls(host: &Host) -> ash::Instance {
    // SAFETY: a function of this type, as `Host` says, and a live instance.
    unsafe {
        let load = ash::StaticFn {
            get_instance_proc_addr: std::mem::transmute::<
                *const c_void,
                vk::PFN_vkGetInstanceProcAddr,
            >(host.instance_calls),
        };
        ash::Instance::load(&load, raw(host.instance))
    }
}

struct Work<M> {
    passes: Passes,
    /// Not there when dry.
    maker: Option<M>,
    /// The scene and the picture in linear light, for these sizes.
    images: Option<([Own; 2], [[u32; 2]; 2])>,
    /// Sizes that can't be had, said once.
    unfit: [[u32; 2]; 2],
}

unsafe extern "C" fn instance<M: Maker>(out: *mut *const c_char, room: u32, api: *mut u32) -> u32 {
    if dry::<M>() {
        return 0;
    }
    // SAFETY: the game's room.
    unsafe { M::instance(out, room, api) }
}

unsafe extern "C" fn extensions<M: Maker>(
    host: *const Host,
    out: *mut *const c_char,
    room: u32,
) -> u32 {
    if dry::<M>() {
        return 0;
    }
    // SAFETY: the game's live instance and GPU, and its room.
    unsafe { M::extensions(&*host, out, room) }
}

unsafe extern "C" fn features<M: Maker>(host: *const Host, chain: *mut c_void) -> *mut c_void {
    if dry::<M>() {
        return chain;
    }
    // SAFETY: the game's live instance and GPU, and its chain.
    unsafe { M::features(&*host, chain) }
}

unsafe extern "C" fn open<M: Maker>(host: *const Host) -> *mut c_void {
    // SAFETY: the game's Vulkan, as `Host` says.
    unsafe {
        let h = &*host;
        if h.instance_calls.is_null() || h.device.is_null() {
            return std::ptr::null_mut();
        }
        let calls = calls(h);
        let device = ash::Device::load(calls.fp_v1_0(), raw(h.device));
        let memory = calls.get_physical_device_memory_properties(raw(h.gpu));
        let maker = if dry::<M>() {
            None
        } else {
            let Some(maker) = M::open(h) else {
                return std::ptr::null_mut();
            };
            Some(maker)
        };
        match Passes::new(device, &memory) {
            Ok(passes) => Box::into_raw(Box::new(Work {
                passes,
                maker,
                images: None,
                unfit: [[0; 2]; 2],
            }))
            .cast(),
            Err(e) => {
                eprintln!("[{}] {e}", M::TAG);
                if let Some(maker) = maker {
                    maker.close();
                }
                std::ptr::null_mut()
            }
        }
    }
}

impl<M: Maker> Work<M> {
    /// Images and the maker's upscaler for `sizes`, the scene's and the picture's. Whether they are there.
    ///
    /// # Safety
    /// The device is to itself, and the command buffer being recorded doesn't use them yet.
    unsafe fn fit(&mut self, sizes: [[u32; 2]; 2]) -> bool {
        if self.images.is_some_and(|i| i.1 == sizes) {
            return true;
        }
        if self.unfit == sizes {
            return false;
        }
        self.unfit = sizes;
        let ([from, to], tag) = (sizes, M::TAG);
        if !M::fits(from, to) {
            eprintln!("[{tag}] {from:?} to {to:?} is more than it can do");
            return false;
        }
        // SAFETY: the caller's contract; after the wait nothing uses the old ones.
        unsafe {
            if let Err(e) = self.passes.device.device_wait_idle() {
                eprintln!("[{tag}] {e}");
                return false;
            }
            if let Some((old, _)) = self.images.take() {
                for i in old {
                    self.passes.drop_image(i);
                }
            }
            if let Some(maker) = &mut self.maker
                && !maker.ready(from, to)
            {
                return false;
            }
            let made = self.passes.image(from).and_then(|scene| {
                let picture = self.passes.image(to);
                picture
                    .inspect_err(|_| self.passes.drop_image(scene))
                    .map(|picture| [scene, picture])
            });
            match made {
                Ok(made) => self.images = Some((made, sizes)),
                Err(e) => {
                    eprintln!("[{tag}] its images: {e}");
                    return false;
                }
            }
        }
        self.unfit = [[0; 2]; 2];
        eprintln!("[{tag}] {from:?} to {to:?}");
        true
    }
}

fn of_own(i: &Own, [width, height]: [u32; 2]) -> Image {
    Image {
        image: i.image.as_raw(),
        view: i.view.as_raw(),
        format: FORMAT.as_raw(),
        width,
        height,
    }
}

unsafe extern "C" fn run<M: Maker>(
    it: *mut c_void,
    cmd: *const c_void,
    frame: *const Frame,
) -> i32 {
    const READ: Layout = Layout::SHADER_READ_ONLY_OPTIMAL;
    const ANY: Layout = Layout::GENERAL;
    // SAFETY: what `open` gave, one call at a time, and the game's frame.
    let (w, f) = unsafe { (&mut *it.cast::<Work<M>>(), &*frame) };
    let sizes = [&f.colour, &f.output].map(|i| [i.width, i.height]);
    let anew = w.images.is_none_or(|i| i.1 != sizes);
    // SAFETY: nothing of ours is recorded yet.
    if !unsafe { w.fit(sizes) } {
        return 1;
    }
    let Some(([scene, picture], _)) = w.images else {
        return 1;
    };
    let seen = |i: &Image| vk::ImageView::from_raw(i.view);
    let [motion, depth] = [&f.motion, &f.depth].map(|i| vk::Image::from_raw(i.image));
    let to = cmd;
    let cmd: vk::CommandBuffer = raw(cmd);
    // SAFETY: live images in the layouts said, and a command buffer outside a pass.
    unsafe {
        let p = &mut w.passes;
        let lost = Layout::UNDEFINED;
        p.turn(cmd, &[(scene.image, lost, ANY), (picture.image, lost, ANY)]);
        let display = (seen(&f.colour), ANY);
        p.light(cmd, display, (scene.view, sizes[0]), false);
        p.turn(cmd, &[scene.image, motion, depth].map(|i| (i, ANY, READ)));
        let done = w.maker.as_mut().is_none_or(|maker| {
            let all = Pictures {
                scene: of_own(&scene, sizes[0]),
                picture: of_own(&picture, sizes[1]),
                frame: f,
                reset: f.reset != 0 || anew,
            };
            maker.run(to, &all)
        });
        // The game's back as they came, and the picture written.
        let back = [
            (motion, READ, ANY),
            (depth, READ, ANY),
            (picture.image, ANY, ANY),
        ];
        p.turn(cmd, &back);
        if !done {
            return 1;
        }
        let from = if w.maker.is_some() {
            (picture.view, ANY)
        } else {
            (scene.view, READ)
        };
        p.light(cmd, from, (seen(&f.output), sizes[1]), true);
    }
    0
}

unsafe extern "C" fn close<M: Maker>(it: *mut c_void) {
    // SAFETY: what `open` gave, for the last time, and an idle device.
    unsafe {
        let w = Box::from_raw(it.cast::<Work<M>>());
        if let Some(maker) = w.maker {
            maker.close();
        }
        if let Some((images, _)) = w.images {
            for i in images {
                w.passes.drop_image(i);
            }
        }
        w.passes.close();
    }
}

/// The library's functions.
#[must_use]
pub const fn table<M: Maker>() -> Upscaler {
    Upscaler {
        name: M::NAME.as_ptr(),
        instance: instance::<M>,
        extensions: extensions::<M>,
        features: features::<M>,
        open: open::<M>,
        run: run::<M>,
        close: close::<M>,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_makers_file_is_beside_ours_unless_named() {
        let of = |s: &str| Some(OsString::from(s));
        assert_eq!(
            beside(of("/a/x.dll"), of("/b/u.dll"), "m.dll"),
            PathBuf::from("/a/x.dll")
        );
        assert_eq!(
            beside(None, of("/b/u.dll"), "m.dll"),
            PathBuf::from("/b/m.dll")
        );
        assert_eq!(beside(None, None, "m.dll"), PathBuf::from("m.dll"));
    }
}
