//! Apple's MetalFX on the renderer's own Metal device: a temporal upscaler for the scene.
//!
//! Metal can't record into a Vulkan command buffer, so its work is a command buffer of its own, between two of the renderer's submits ([`metal`](super::vulkan::metal)). The game's colours are as the display
//! takes them and MetalFX wants linear light, so a kernel turns them there first and another turns the result back.
//!
//! What it is given, checked against pictures drawn at three times the size (2026-12-30): the jitter as it is, the
//! motion (this place minus the last) times -1, and the depth buffer's own values, 0 near.

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyClass, ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLDevice, MTLEvent, MTLLibrary, MTLPixelFormat, MTLSharedEvent,
    MTLSize, MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};
use objc2_metal_fx::{MTLFXTemporalScaler, MTLFXTemporalScalerBase, MTLFXTemporalScalerDescriptor};
use std::ffi::{CStr, c_void};
use std::sync::OnceLock;

mod interpolate;

pub use interpolate::{Interpolator, Pair, Seen};

type Of<T> = Retained<ProtocolObject<T>>;
pub type Texture = Of<dyn MTLTexture>;
type Kernel = Of<dyn MTLComputePipelineState>;

/// sRGB's curve, both ways.
const KERNELS: &str = "
#include <metal_stdlib>
using namespace metal;
kernel void to_light(texture2d<float, access::read> from [[texture(0)]],
                     texture2d<float, access::write> to [[texture(1)]], uint2 p [[thread_position_in_grid]])
{
    float3 c = max(from.read(p).rgb, 0.0);
    to.write(float4(select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045), 1.0), p);
}
kernel void to_display(texture2d<float, access::read> from [[texture(0)]],
                       texture2d<float, access::write> to [[texture(1)]], uint2 p [[thread_position_in_grid]])
{
    float3 c = max(from.read(p).rgb, 0.0);
    to.write(float4(select(1.055 * pow(c, 1.0 / 2.4) - 0.055, c * 12.92, c <= 0.0031308), 1.0), p);
}
";

/// Where the work goes, and what orders it among the renderer's.
///
/// The queue is its own: `MoltenVK` gives the renderer's work to its queue from another thread, so work put there could
/// come before the work it waits for, and wait for ever.
#[derive(Clone)]
pub struct On {
    pub device: Of<dyn MTLDevice>,
    pub queue: Of<dyn MTLCommandQueue>,
    pub event: Of<dyn MTLSharedEvent>,
}

/// A frame's pictures: the scene, its depth (R32F) and its motion (RG16F), all of one size, and where to.
pub struct Pictures {
    pub colour: Texture,
    pub depth: Texture,
    pub motion: Texture,
    pub output: Texture,
}

impl On {
    /// Of the device and the event, with a new queue. None if one is null.
    ///
    /// # Safety
    /// Each is null, or a live `id<MTLDevice>` and `id<MTLSharedEvent>`.
    #[must_use]
    pub unsafe fn of([device, event]: [*mut c_void; 2]) -> Option<Self> {
        // SAFETY: the caller's contract.
        unsafe {
            let device = Retained::retain(device.cast::<ProtocolObject<dyn MTLDevice>>())?;
            Some(Self {
                queue: device.newCommandQueue()?,
                device,
                event: Retained::retain(event.cast::<ProtocolObject<dyn MTLSharedEvent>>())?,
            })
        }
    }
}

impl Pictures {
    /// Of the scene, its depth, its motion and the output. None if one is null.
    ///
    /// # Safety
    /// Each is null or a live `id<MTLTexture>`.
    #[must_use]
    pub unsafe fn of(all: [*mut c_void; 4]) -> Option<Self> {
        // SAFETY: the caller's contract.
        let kept =
            all.map(|p| unsafe { Retained::retain(p.cast::<ProtocolObject<dyn MTLTexture>>()) });
        let [Some(colour), Some(depth), Some(motion), Some(output)] = kept else {
            return None;
        };
        Some(Self {
            colour,
            depth,
            motion,
            output,
        })
    }
}

impl Pair {
    /// Of the two scenes, the whole picture, the depth, the motion and the output. None if one is null.
    ///
    /// # Safety
    /// As [`Pictures::of`].
    #[must_use]
    pub unsafe fn of(all: [*mut c_void; 6]) -> Option<Self> {
        // SAFETY: the caller's contract.
        let kept =
            all.map(|p| unsafe { Retained::retain(p.cast::<ProtocolObject<dyn MTLTexture>>()) });
        let [
            Some(scene),
            Some(last),
            Some(whole),
            Some(depth),
            Some(motion),
            Some(output),
        ] = kept
        else {
            return None;
        };
        Some(Self {
            scene,
            last,
            whole,
            depth,
            motion,
            output,
        })
    }
}

struct Fitted {
    /// The scene's and the picture's.
    sizes: [[usize; 2]; 2],
    scaler: Of<dyn MTLFXTemporalScaler>,
    /// Both in linear light.
    light: [Texture; 2],
}

pub struct Scaler {
    on: On,
    to_light: Kernel,
    to_display: Kernel,
    /// For the sizes last asked for; None within: it can't do those.
    fitted: Option<([[usize; 2]; 2], Option<Fitted>)>,
}

// SAFETY: Metal's objects may be used from any thread, and one at a time has this.
unsafe impl Send for Scaler {}

/// Whether the system has the class. The framework is loaded for it: a game linked by CMake doesn't name it.
fn has(class: &CStr) -> bool {
    static FRAMEWORK: OnceLock<Option<libloading::Library>> = OnceLock::new();
    let there = FRAMEWORK.get_or_init(|| {
        let path = "/System/Library/Frameworks/MetalFX.framework/MetalFX";
        // SAFETY: the system's own.
        unsafe { libloading::Library::new(path) }.ok()
    });
    there.is_some() && AnyClass::get(class).is_some()
}

fn size(t: &ProtocolObject<dyn MTLTexture>) -> [usize; 2] {
    [t.width(), t.height()]
}

impl Scaler {
    /// None where the Mac or the system can't, which is said.
    #[must_use]
    pub fn new(on: On) -> Option<Self> {
        let said = |what: &str| eprintln!("[RSX vulkan] MetalFX: {what}");
        // SAFETY: a live device, and the class is there.
        let can = has(c"MTLFXTemporalScalerDescriptor")
            && unsafe { MTLFXTemporalScalerDescriptor::supportsDevice(&on.device) };
        if !can {
            said("not on this Mac");
            return None;
        }
        let source = NSString::from_str(KERNELS);
        let library = on.device.newLibraryWithSource_options_error(&source, None);
        let library = library
            .map_err(|e| said(&e.localizedDescription().to_string()))
            .ok()?;
        let kernel = |name: &str| {
            let f = library.newFunctionWithName(&NSString::from_str(name))?;
            on.device
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| said(&e.localizedDescription().to_string()))
                .ok()
        };
        let (to_light, to_display) = (kernel("to_light")?, kernel("to_display")?);
        Some(Self {
            on,
            to_light,
            to_display,
            fitted: None,
        })
    }

    fn fit(&self, sizes: [[usize; 2]; 2]) -> Option<Fitted> {
        let [[w, h], [out_w, out_h]] = sizes;
        let light = MTLPixelFormat::RGBA16Float;
        // SAFETY: plain settings of a new descriptor, and a live device.
        let scaler = unsafe {
            let d = MTLFXTemporalScalerDescriptor::new();
            d.setColorTextureFormat(light);
            d.setOutputTextureFormat(light);
            d.setDepthTextureFormat(MTLPixelFormat::R32Float);
            d.setMotionTextureFormat(MTLPixelFormat::RG16Float);
            d.setInputWidth(w);
            d.setInputHeight(h);
            d.setOutputWidth(out_w);
            d.setOutputHeight(out_h);
            d.newTemporalScalerWithDevice(&self.on.device)
        }?;
        let texture = |[w, h]: [usize; 2], usage| {
            // SAFETY: a size a scaler was just made for.
            let d = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    light, w, h, false,
                )
            };
            d.setUsage(usage | MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
            d.setStorageMode(MTLStorageMode::Private);
            self.on.device.newTextureWithDescriptor(&d)
        };
        // SAFETY: a live scaler; the values were tried (this module's text).
        let usage = unsafe {
            scaler.setMotionVectorScaleX(-1.0);
            scaler.setMotionVectorScaleY(-1.0);
            scaler.setDepthReversed(false);
            scaler.setPreExposure(1.0);
            [scaler.colorTextureUsage(), scaler.outputTextureUsage()]
        };
        let light = [texture(sizes[0], usage[0])?, texture(sizes[1], usage[1])?];
        Some(Fitted {
            sizes,
            scaler,
            light,
        })
    }

    fn turn(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        kernel: &Kernel,
        [from, to]: [&Texture; 2],
    ) -> Option<()> {
        let e = commands.computeCommandEncoder()?;
        let [width, height] = size(to);
        let all = MTLSize {
            width,
            height,
            depth: 1,
        };
        let group = MTLSize {
            width: 8,
            height: 8,
            depth: 1,
        };
        e.setComputePipelineState(kernel);
        // SAFETY: the kernels read 0 and write 1, which is as large as the grid.
        unsafe {
            e.setTexture_atIndex(Some(&**from), 0);
            e.setTexture_atIndex(Some(&**to), 1);
        }
        e.dispatchThreads_threadsPerThreadgroup(all, group);
        e.endEncoding();
        Some(())
    }

    /// Makes a frame's picture once the event has `wait`, and gives it `signal` then. Whether it was given to the GPU:
    /// if not, the event stays as it is.
    ///
    /// `reset`: nothing of the frames before belongs here.
    #[must_use]
    pub fn run(
        &mut self,
        p: &Pictures,
        jitter: [f32; 2],
        reset: bool,
        [wait, signal]: [u64; 2],
    ) -> bool {
        let sizes = [size(&p.colour), size(&p.output)];
        let new = self.fitted.as_ref().is_none_or(|(s, _)| *s != sizes);
        if new {
            let fitted = self.fit(sizes);
            if fitted.is_none() {
                let [[w, h], [x, y]] = sizes;
                eprintln!("[RSX vulkan] MetalFX: can't make {x}x{y} of {w}x{h}");
            }
            self.fitted = Some((sizes, fitted));
        }
        let Some((_, Some(f))) = &self.fitted else {
            return false;
        };
        debug_assert_eq!(f.sizes, sizes);
        autoreleasepool(|_| self.encode(f, p, jitter, reset || new, [wait, signal])).is_some()
    }

    fn encode(
        &self,
        f: &Fitted,
        p: &Pictures,
        jitter: [f32; 2],
        reset: bool,
        [wait, signal]: [u64; 2],
    ) -> Option<()> {
        let commands = self.on.queue.commandBuffer()?;
        let event = ProtocolObject::<dyn MTLEvent>::from_ref(&*self.on.event);
        commands.encodeWaitForEvent_value(event, wait);
        let [scene, picture] = &f.light;
        self.turn(&commands, &self.to_light, [&p.colour, scene])?;
        // SAFETY: textures of the formats and sizes the scaler was made for.
        unsafe {
            f.scaler.setColorTexture(Some(scene));
            f.scaler.setDepthTexture(Some(&p.depth));
            f.scaler.setMotionTexture(Some(&p.motion));
            f.scaler.setOutputTexture(Some(picture));
            f.scaler.setJitterOffsetX(jitter[0]);
            f.scaler.setJitterOffsetY(jitter[1]);
            f.scaler.setReset(reset);
            f.scaler.encodeToCommandBuffer(&commands);
        }
        self.turn(&commands, &self.to_display, [picture, &p.output])?;
        commands.encodeSignalEvent_value(event, signal);
        commands.commit();
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLOrigin, MTLRegion};
    use std::ptr::NonNull;

    fn filled(
        on: &On,
        format: MTLPixelFormat,
        [w, h]: [usize; 2],
        pixel: &[u8],
        of: impl Fn(usize, usize) -> bool,
    ) -> Texture {
        // SAFETY: a small texture.
        let d = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format, w, h, false,
            )
        };
        d.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        d.setStorageMode(MTLStorageMode::Shared);
        let t = on.device.newTextureWithDescriptor(&d).unwrap();
        let mut all: Vec<u8> = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let nothing = vec![0; pixel.len()];
                all.extend_from_slice(if of(x, y) { pixel } else { &nothing });
            }
        }
        // SAFETY: as many bytes as the region has.
        unsafe {
            t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                area([w, h]),
                0,
                NonNull::new(all.as_mut_ptr().cast()).unwrap(),
                w * pixel.len(),
            );
        }
        t
    }

    const fn area([width, height]: [usize; 2]) -> MTLRegion {
        MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width,
                height,
                depth: 1,
            },
        }
    }

    #[test]
    fn a_still_scene_comes_out_larger_and_in_its_colours() {
        let Some(device) = objc2_metal::MTLCreateSystemDefaultDevice() else {
            return;
        };
        let on = On {
            queue: device.newCommandQueue().unwrap(),
            event: device.newSharedEvent().unwrap(),
            device,
        };
        let Some(mut s) = Scaler::new(on.clone()) else {
            return;
        };
        let (small, large) = ([480, 352], [960, 540]);
        let p = Pictures {
            // Half red on the left; nothing on the right.
            colour: filled(
                &on,
                MTLPixelFormat::RGBA8Unorm,
                small,
                &[128, 0, 0, 255],
                |x, _| x < 240,
            ),
            depth: filled(
                &on,
                MTLPixelFormat::R32Float,
                small,
                &0.5f32.to_ne_bytes(),
                |_, _| true,
            ),
            motion: filled(&on, MTLPixelFormat::RG16Float, small, &[0; 4], |_, _| true),
            output: filled(&on, MTLPixelFormat::RGBA16Float, large, &[0; 8], |_, _| {
                true
            }),
        };
        for n in 0..8 {
            assert!(s.run(&p, [0.0; 2], n == 0, [n * 2, n * 2 + 1]));
            // As the renderer's submits do between.
            assert!(on.event.waitUntilSignaledValue_timeoutMS(n * 2 + 1, 10_000));
            on.event.setSignaledValue(n * 2 + 2);
        }
        let mut out = vec![0u16; large[0] * large[1] * 4];
        // SAFETY: room for the region.
        unsafe {
            p.output.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::new(out.as_mut_ptr().cast()).unwrap(),
                large[0] * 8,
                area(large),
                0,
            );
        }
        let red = |x: usize, y: usize| {
            let v = out[(y * large[0] + x) * 4];
            // A half float from 2^-14 to 2.
            f32::from(v & 0x3ff).mul_add(1.0 / 1024.0, 1.0)
                * f32::from(v >> 10).mul_add(1.0, -15.0).exp2()
        };
        for (x, want) in [(200, 0.5), (440, 0.5), (520, 0.0), (900, 0.0)] {
            assert!((red(x, 270) - want).abs() < 0.02, "{x}: {}", red(x, 270));
        }
    }
}
