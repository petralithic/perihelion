//! `MetalFX`'s frame interpolation: the picture halfway between the last frame and this one, on macOS 26 and later.
//!
//! What it is given, checked with a square that moves over still ground (2026-12-30): the motion and the depth as the
//! scaler gets them; the square then lies exactly halfway. The colours are the ones the display takes.

use super::{Of, On, Texture, has, size};
use objc2::rc::autoreleasepool;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLEvent, MTLPixelFormat, MTLTexture};
use objc2_metal_fx::{
    MTLFXFrameInterpolator, MTLFXFrameInterpolatorBase, MTLFXFrameInterpolatorDescriptor,
};

/// Two frames' pictures, and where the one between them goes.
pub struct Pair {
    /// This frame's before anything is drawn over the scene, and the last one's.
    pub scene: Texture,
    pub last: Texture,
    /// This frame's as it is shown: what is drawn over the scene stays where it is here.
    pub whole: Texture,
    /// Of this frame's scene, of one size (R32F, RG16F).
    pub depth: Texture,
    pub motion: Texture,
    pub output: Texture,
}

/// How a frame was seen.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub jitter: [f32; 2],
    /// Since the last frame.
    pub seconds: f32,
    /// How far away depth 0 is.
    pub near: f32,
    /// From top to bottom, in radians.
    pub angle: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Fit {
    scene: [usize; 2],
    picture: [usize; 2],
    formats: [MTLPixelFormat; 3],
}

pub struct Interpolator {
    on: On,
    /// For what was last asked for; None within: it can't do that.
    fitted: Option<(Fit, Option<Of<dyn MTLFXFrameInterpolator>>)>,
}

// SAFETY: as the scaler's.
unsafe impl Send for Interpolator {}

impl Interpolator {
    /// None where the Mac or the system can't, which is said.
    #[must_use]
    pub fn new(on: On) -> Option<Self> {
        // SAFETY: a live device, and the class is there.
        let can = has(c"MTLFXFrameInterpolatorDescriptor")
            && unsafe { MTLFXFrameInterpolatorDescriptor::supportsDevice(&on.device) };
        if !can {
            eprintln!(
                "[RSX vulkan] frame generation: needs macOS 26 and a Mac that MetalFX makes frames on"
            );
            return None;
        }
        Some(Self { on, fitted: None })
    }

    fn fit(&self, f: Fit) -> Option<Of<dyn MTLFXFrameInterpolator>> {
        // SAFETY: plain settings of a new descriptor, and a live device; the values were tried (this module's text).
        unsafe {
            let d = MTLFXFrameInterpolatorDescriptor::new();
            d.setColorTextureFormat(f.formats[0]);
            d.setUITextureFormat(f.formats[1]);
            d.setOutputTextureFormat(f.formats[2]);
            d.setDepthTextureFormat(MTLPixelFormat::R32Float);
            d.setMotionTextureFormat(MTLPixelFormat::RG16Float);
            d.setInputWidth(f.scene[0]);
            d.setInputHeight(f.scene[1]);
            d.setOutputWidth(f.picture[0]);
            d.setOutputHeight(f.picture[1]);
            let made = d.newFrameInterpolatorWithDevice(&self.on.device)?;
            made.setMotionVectorScaleX(-1.0);
            made.setMotionVectorScaleY(-1.0);
            made.setDepthReversed(false);
            made.setIsUITextureComposited(true);
            Some(made)
        }
    }

    /// Makes the picture between once the event has `wait`, and gives it `signal` then. Whether it was given to the
    /// GPU: if not, the event stays as it is.
    ///
    /// `reset`: nothing before the last frame belongs here.
    #[must_use]
    pub fn run(&mut self, p: &Pair, seen: Seen, reset: bool, [wait, signal]: [u64; 2]) -> bool {
        let fit = Fit {
            scene: size(&p.depth),
            picture: size(&p.scene),
            formats: [&p.scene, &p.whole, &p.output].map(|t| t.pixelFormat()),
        };
        let new = self.fitted.as_ref().is_none_or(|(was, _)| *was != fit);
        if new {
            let made = self.fit(fit);
            let ([w, h], [x, y]) = (fit.scene, fit.picture);
            let says = if made.is_some() {
                "makes"
            } else {
                "can't make"
            };
            eprintln!(
                "[RSX vulkan] frame generation: MetalFX {says} {x}x{y} pictures with {w}x{h} motion"
            );
            self.fitted = Some((fit, made));
        }
        let Some((_, Some(f))) = &self.fitted else {
            return false;
        };
        let picture = fit.picture.map(|n| n as f32);
        autoreleasepool(|_| {
            let commands = self.on.queue.commandBuffer()?;
            let event = ProtocolObject::<dyn MTLEvent>::from_ref(&*self.on.event);
            commands.encodeWaitForEvent_value(event, wait);
            // SAFETY: textures of the formats and sizes it was made for.
            unsafe {
                f.setColorTexture(Some(&p.scene));
                f.setPrevColorTexture(Some(&p.last));
                f.setUITexture(Some(&p.whole));
                f.setDepthTexture(Some(&p.depth));
                f.setMotionTexture(Some(&p.motion));
                f.setOutputTexture(Some(&p.output));
                f.setJitterOffsetX(seen.jitter[0]);
                f.setJitterOffsetY(seen.jitter[1]);
                f.setDeltaTime(seen.seconds);
                f.setNearPlane(seen.near);
                f.setFarPlane(seen.near * FAR);
                f.setFieldOfView(seen.angle.to_degrees());
                f.setAspectRatio(picture[0] / picture[1]);
                f.setShouldResetHistory(reset || new);
                f.encodeToCommandBuffer(&commands);
            }
            commands.encodeSignalEvent_value(event, signal);
            commands.commit();
            Some(())
        })
        .is_some()
    }
}

/// The far plane over the near one: a game doesn't say, and further away nothing changes any more.
const FAR: f32 = 100_000.0;
