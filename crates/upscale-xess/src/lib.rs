//! Intel XeSS for a game that speaks `upscale-link`. Intel's `libxess.dll` does the work; the player installs it, and
//! it is loaded from beside this library.
//!
//! `PH_XESS_DRY=1`: all but Intel's part, which leaves a plainly enlarged picture. It works on every system.
//!
//! `PH_XESS_TRY="mask=1 exposure=2"`: other settings than ours, to find what a fault in the picture comes from ([`Try`]).

mod trial;
mod xess;

use ash::vk::{self, Handle};
use std::ffi::{CStr, c_char, c_void};
use trial::Try;
use upscale_common::{Maker, Pictures, WHOLE, copy, table};
use upscale_link::{Host, Image, Upscaler, VERSION};
use xess::{Context, Execute, Init, LOW_RANGE, MASK, Pair, View, Xess, quality, xess};

struct Intel {
    x: &'static Xess,
    context: Context,
    with: Try,
}

fn failed(what: &str, said: i32) {
    eprintln!("[xess] {what} failed ({said})");
}

fn view(i: &Image) -> View {
    View {
        seen: vk::ImageView::from_raw(i.view),
        image: vk::Image::from_raw(i.image),
        range: WHOLE,
        format: vk::Format::from_raw(i.format),
        width: i.width,
        height: i.height,
    }
}

impl Maker for Intel {
    const NAME: &'static CStr = c"Intel XeSS";
    const TAG: &'static str = "xess";
    const DRY: &'static str = "PH_XESS_DRY";

    fn fits(from: [u32; 2], to: [u32; 2]) -> bool {
        quality(from, to).is_some()
    }

    unsafe fn instance(out: *mut *const c_char, room: u32, api: *mut u32) -> u32 {
        let Some(x) = xess() else {
            return 0;
        };
        let (mut n, mut names) = (0, std::ptr::null());
        // SAFETY: Intel's interface, and the caller's room.
        unsafe {
            let said = (x.instance)(&raw mut n, &raw mut names, api);
            if said < 0 {
                failed("what it needs of Vulkan", said);
                return 0;
            }
            copy(names, n, out, room)
        }
    }

    unsafe fn extensions(h: &Host, out: *mut *const c_char, room: u32) -> u32 {
        let Some(x) = xess() else {
            return 0;
        };
        let (mut n, mut names) = (0, std::ptr::null());
        // SAFETY: Intel's interface, and the caller's contract.
        unsafe {
            let said = (x.extensions)(h.instance, h.gpu, &raw mut n, &raw mut names);
            if said < 0 {
                failed("what it needs of the graphics card", said);
                return 0;
            }
            copy(names, n, out, room)
        }
    }

    unsafe fn features(h: &Host, mut chain: *mut c_void) -> *mut c_void {
        let Some(x) = xess() else {
            return std::ptr::null_mut();
        };
        // SAFETY: Intel's interface, and the caller's contract.
        let said = unsafe { (x.features)(h.instance, h.gpu, &raw mut chain) };
        if said < 0 {
            failed("the features it needs", said);
            return std::ptr::null_mut();
        }
        chain
    }

    unsafe fn open(h: &Host) -> Option<Self> {
        let x = xess()?;
        let mut context = std::ptr::null_mut();
        // SAFETY: Intel's interface, and the caller's contract.
        unsafe {
            let said = (x.create)(h.instance, h.gpu, h.device, &raw mut context);
            if said < 0 {
                failed("starting it", said);
                return None;
            }
            // Its motion goes back to the last frame, the game's comes from there.
            (x.motion_scale)(context, -1.0, -1.0);
        }
        Some(Self {
            x,
            context,
            with: Try::asked(),
        })
    }

    unsafe fn ready(&mut self, from: [u32; 2], to: [u32; 2]) -> bool {
        let Some(quality) = quality(from, to) else {
            return false;
        };
        let init = Init {
            output: Pair { x: to[0], y: to[1] },
            quality: self.with.quality.unwrap_or(quality),
            flags: self.with.flags.unwrap_or(LOW_RANGE) | if self.with.mask { MASK } else { 0 },
            ..Init::default()
        };
        // SAFETY: Intel's interface, and the caller's contract.
        let said = unsafe { (self.x.init)(self.context, &raw const init) };
        if said < 0 {
            failed("making it ready", said);
            return false;
        }
        eprintln!("[xess] setting {}, flags {}", init.quality, init.flags);
        true
    }

    unsafe fn run(&mut self, cmd: *const c_void, it: &Pictures) -> bool {
        let all = Execute {
            colour: view(&it.scene),
            motion: view(&it.frame.motion),
            depth: view(&it.frame.depth),
            output: view(&it.picture),
            mask: if self.with.mask {
                view(&it.scene)
            } else {
                View::default()
            },
            jitter: it.frame.jitter.map(|j| j * self.with.jitter),
            exposure: self.with.exposure,
            reset: u32::from(it.reset || self.with.reset),
            input: Pair {
                x: it.scene.width,
                y: it.scene.height,
            },
            ..Execute::default()
        };
        // SAFETY: Intel's interface, and the caller's contract.
        let said = unsafe { (self.x.execute)(self.context, cmd, &raw const all) };
        if said < 0 {
            failed("a frame", said);
        }
        said >= 0
    }

    unsafe fn close(self) {
        // SAFETY: the caller's contract.
        unsafe { (self.x.destroy)(self.context) };
    }
}

static XESS: Upscaler = table::<Intel>();

/// `upscale-link`'s entry.
#[unsafe(no_mangle)]
pub extern "C" fn ph_upscaler(version: u32) -> *const Upscaler {
    if version == VERSION {
        &raw const XESS
    } else {
        std::ptr::null()
    }
}
