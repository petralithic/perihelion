//! How much memory the images may take, and at what scale the backend draws them.

use crate::rsx::depth_maps;
use crate::rsx::draw::textures::config::{Device, digits};

/// The longest side a shadow map is drawn at, whatever the scale.
const SHADOW_SIDE: f32 = 2048.0;

/// The backend's scales (`g_rsx_res_scale` and the others).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scales {
    /// The scene's, and each axis's, which differ where the picture is wider than the guest's.
    pub scene: f32,
    pub x: f32,
    pub y: f32,
    /// Times those for a target of the picture's size: the last pass and what is drawn over it may be sharper than
    /// the scene.
    pub shown: f32,
    pub picture: [u32; 2],
    /// Shadow maps', 0 for the scene's.
    pub shadow: f32,
    /// Bytes a pixel of a depth image.
    pub depth_bytes: u32,
}

impl Scales {
    /// Each axis's for a colour target of the guest's `size`. A depth is always at the scene's.
    #[must_use]
    pub fn of(&self, size: [u32; 2]) -> [f32; 2] {
        let more = if size == self.picture {
            self.shown
        } else {
            1.0
        };
        [self.x * more, self.y * more]
    }

    /// The scale a depth buffer of the guest's `w` x `h` is drawn at (`rsx_depth_target_scale`).
    ///
    /// At the scene's a shadow map's texels stay large enough to see as steps on the ground.
    #[must_use]
    pub fn depth(&self, w: u32, h: u32) -> f32 {
        if !depth_maps::is_map(w, h) {
            return self.scene;
        }
        #[allow(clippy::cast_precision_loss, reason = "a map's side is at most 1024")]
        let most = SHADOW_SIDE / w.max(h) as f32;
        self.shadow.max(self.scene).min(most)
    }

    /// Whether a depth buffer of this size is drawn at the scene's scale.
    #[must_use]
    #[allow(clippy::float_cmp, reason = "`depth` hands the scene's on as it is")]
    pub fn as_scene(&self, w: u32, h: u32) -> bool {
        self.depth(w, h) == self.scene
    }

    /// The bytes `guest` bytes of a target of `size` take.
    pub(super) fn bytes(&self, guest: u64, size: [u32; 2]) -> u64 {
        let [x, y] = self.of(size);
        scaled(guest, f64::from(x) * f64::from(y))
    }
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "sizes of images, to the nearest few bytes"
)]
pub(super) fn scaled(bytes: u64, by: f64) -> u64 {
    (bytes as f64 * by) as u64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// The size of the picture. A pass that says none has this one.
    pub canvas: [u32; 2],
    /// Colour targets kept, and how many more there may be when none of them can go.
    pub targets: usize,
    pub spare: usize,
    pub depths: usize,
    /// GPU bytes of colour targets and of depth buffers.
    pub colour_bytes: u64,
    pub depth_bytes: u64,
    /// GPU bytes of the shadow maps drawn at a scale of their own.
    pub shadow_bytes: u64,
    /// `RSX_ENG_DEAD_SWEEP`: what holds nothing any more goes once a second, whatever the budget.
    pub sweep: bool,
    /// `RSX_ENG_Z_SQUARE`: square shadow maps keep their size, a power of two or not.
    pub square: bool,
}

/// By memory: a phone shares its own with the GPU, and the system ends a game that takes too much.
const fn megabytes(device: Device) -> u64 {
    match device {
        Device::Desktop(_) => 768,
        Device::Phone { memory, .. } => match memory {
            0 | 9001.. => 768,
            7001.. => 640,
            5001.. => 448,
            3501.. => 256,
            _ => 160,
        },
    }
}

impl Config {
    /// `scene` is the scene's scale: more pixels get more memory, but not as much more, so that a
    /// fight's targets are not let go all the time.
    #[must_use]
    pub fn new(
        var: impl Fn(&str) -> Option<String>,
        device: Device,
        canvas: [u32; 2],
        scene: f32,
    ) -> Self {
        let set = |name| var(name).as_deref().and_then(digits).filter(|&n| n > 0);
        let on = |name| depth_maps::knob_on(var(name).as_deref());
        let budget = |name| {
            let megabytes = set(name).unwrap_or_else(|| megabytes(device));
            scaled(megabytes.saturating_mul(1 << 20), f64::from(scene.max(1.0)))
        };
        // Zolar Forest's eight maps of 512x512 take 450 MB at 7 GB.
        let shadows = set("APH_SHADOW_MB").unwrap_or_else(|| {
            let (Device::Desktop(memory) | Device::Phone { memory, .. }) = device;
            u64::from(memory / 16).clamp(192, 512)
        });
        Self {
            canvas,
            targets: 1024,
            spare: 256,
            depths: 512,
            colour_bytes: budget("RSX_ENG_RT_MB"),
            depth_bytes: budget("RSX_ENG_Z_MB"),
            shadow_bytes: shadows.saturating_mul(1 << 20),
            sweep: on("RSX_ENG_DEAD_SWEEP"),
            square: on("RSX_ENG_Z_SQUARE"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn scales(scene: f32, shadow: f32) -> Scales {
        Scales {
            scene,
            x: scene,
            y: scene,
            shown: 1.0,
            picture: [1280, 720],
            shadow,
            depth_bytes: 8,
        }
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn only_what_has_the_pictures_size_is_drawn_larger_than_the_scene() {
        let s = Scales {
            x: 1.5,
            shown: 2.0,
            ..scales(1.0, 0.0)
        };
        assert_eq!(s.of([1280, 720]), [3.0, 2.0]);
        assert_eq!(s.of([960, 704]), [1.5, 1.0]);
        assert_eq!(s.bytes(100, [1280, 720]), 600);
        assert_eq!(s.bytes(100, [720, 1280]), 150);
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn a_shadow_map_has_a_scale_of_its_own_up_to_2048_a_side() {
        let s = scales(2.0, 4.0);
        assert_eq!(s.depth(1280, 720), 2.0);
        assert_eq!(s.depth(512, 256), 4.0);
        assert_eq!(s.depth(1024, 1024), 2.0);
        assert!(s.as_scene(1024, 1024) && !s.as_scene(512, 512));
        assert_eq!(scales(4.0, 0.0).depth(1024, 512), 2.0, "below the scene's");
        assert_eq!(scales(2.0, 1.0).depth(512, 512), 2.0, "never less");
    }

    #[test]
    fn budgets_follow_the_device_and_the_scale() {
        let mb = |b: u64| b >> 20;
        let none = |_: &str| None;
        let card = Config::new(none, Device::Desktop(8192), [1280, 720], 2.0);
        assert_eq!((mb(card.colour_bytes), mb(card.depth_bytes)), (1536, 1536));
        assert_eq!(mb(card.shadow_bytes), 512);
        let phone = |memory| {
            let device = Device::Phone { memory, expand: 5 };
            mb(Config::new(none, device, [1280, 720], 0.5).colour_bytes)
        };
        assert_eq!(
            [0, 12000, 7500, 6000, 4000, 3000].map(phone),
            [768, 768, 640, 448, 256, 160]
        );
        let set = |name: &str| (name == "RSX_ENG_Z_MB").then(|| "64".to_owned());
        let c = Config::new(set, Device::Desktop(0), [1280, 720], 1.0);
        assert_eq!((mb(c.depth_bytes), mb(c.shadow_bytes)), (64, 192));
        assert!(c.sweep && c.square);
    }
}
