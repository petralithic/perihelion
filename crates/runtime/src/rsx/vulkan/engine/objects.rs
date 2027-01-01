//! The engine's objects: render targets, textures and views, each known to the draw engine by a number.

use crate::rsx::vulkan::memory::Image;
use ash::vk;
use std::ptr::NonNull;

/// The draw engine keeps half as many textures, and its targets, depths and views come on top.
pub const LIMIT: u32 = if cfg!(target_os = "android") {
    32_768
} else {
    65_536
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    #[default]
    Free,
    Colour,
    Depth,
    Texture,
    /// A colour target's image with its channels in another order.
    View,
}

/// One of the engine's images. Zeros are a free one.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct Object {
    pub kind: Kind,
    /// A colour target nothing has used yet, which has no image.
    pub imageless: u8,
    /// A texture decoded as it is uploaded: `soft_texture`'s kind, 0 for none.
    pub soft: u8,
    /// A texture with six square faces.
    pub cube: u8,
    /// `copy` holds the depth as of the last time a copy was asked for.
    pub copied: u8,
    /// For the stats: a pass stored it, and nothing has read it since.
    pub unread: u8,
    /// A depth at the picture's scale, [`Over`]'s.
    pub sharp: u8,
    pub(super) unused: u8,
    pub format: vk::Format,
    /// Bytes per texel, 0 for depths and blocks.
    pub bpp: u32,
    /// The image's, and the guest's: a target is drawn larger or smaller than the guest asked.
    pub size: [u32; 2],
    pub guest: [u32; 2],
    /// A shadow map's own scale, which its copies have too; or 0 for the scene's.
    pub scale: f32,
    /// Only `view` is its own in a view and in a depth read in place.
    pub image: Image,
    /// Bytes per 4x4 block, 0 for texels.
    pub block: u32,
    /// A target's copy, or the target a view is of.
    pub copy: u32,
    pub remap: u32,
    pub rsx_format: u32,
    /// A colour target's first view, and a view's next one.
    pub views: u32,
    pub next_view: u32,
    /// A depth's copy at the other size it is read at.
    pub spare: u32,
    /// The texture that reads a depth in place, and that texture's depth.
    pub alias: u32,
    pub source: u32,
    /// The last batch a draw sampled the texture in.
    pub epoch: u32,
    /// `source`'s image as the view was made.
    pub source_image: vk::Image,
    /// A replacement's material maps: normals, roughness and metal, light given off.
    pub maps: [u32; 3],
}
const _: () = assert!(size_of::<Object>() == 136);

impl Object {
    pub fn texture(format: vk::Format, bpp: u32, size: [u32; 2], image: Image) -> Self {
        Self {
            kind: Kind::Texture,
            format,
            bpp,
            size,
            image,
            ..Self::default()
        }
    }

    /// The size the guest gave it: the image's own unless that differs.
    pub const fn guest_size(&self) -> [u32; 2] {
        const fn or(a: u32, b: u32) -> u32 {
            if a == 0 { b } else { a }
        }
        [
            or(self.guest[0], self.size[0]),
            or(self.guest[1], self.size[1]),
        ]
    }

    /// A target's guest pixels in its image's.
    pub fn pixels(&self, at: [u32; 2], axes: &Axes) -> [u32; 2] {
        if self.scale > 0.0 {
            at.map(|v| (v as f32 * self.scale + 0.5) as u32)
        } else {
            scaled(at, self.axes(axes))
        }
    }

    /// A target's scale each way, but a shadow map's. A title makes its depths as large as the picture, whatever is
    /// drawn with them, so their size says nothing.
    pub fn axes(&self, axes: &Axes) -> [f32; 2] {
        match self.kind {
            Kind::Depth if self.sharp == 0 => axes.scene,
            Kind::Depth => axes.shown,
            _ => axes.of(self.guest_size()),
        }
    }
}

/// How many pixels of a target a guest pixel is, each way, but for shadow maps.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Axes {
    pub scene: [f32; 2],
    /// A target of the picture's size: what is shown, and drawn over the scene.
    pub shown: [f32; 2],
    pub picture: [u32; 2],
}

impl Axes {
    /// For a target of the guest's `size`.
    pub fn of(&self, size: [u32; 2]) -> [f32; 2] {
        if size == self.picture {
            self.shown
        } else {
            self.scene
        }
    }
}

/// The depth of what is drawn over a picture sharper than the scene, where the title gives it the scene's: that
/// one's size doesn't fit. It starts far away and has that one's clears.
#[derive(Clone, Copy, Debug, Default)]
pub struct Over {
    /// The object, 0 until a draw needs one.
    pub depth: u32,
    /// The scene's it stands in for.
    pub of: u32,
}

/// Guest pixels in an image's, `by` as large.
pub fn scaled(at: [u32; 2], by: [f32; 2]) -> [u32; 2] {
    std::array::from_fn(|i| {
        if by[i].to_bits() == 1.0f32.to_bits() {
            at[i]
        } else {
            (at[i] as f32 * by[i] + 0.5) as u32
        }
    })
}

/// They stay where they are, for the C that still reads them between calls.
pub struct Objects {
    all: NonNull<[Object]>,
    /// Where the search for a free one goes on. Copies and refreshed textures come every frame, and a
    /// search from the start walked over everything alive.
    next: u32,
    /// Another whenever a number stands for another image or view.
    pub generation: u32,
}

impl Default for Objects {
    fn default() -> Self {
        // SAFETY: zeros are free objects.
        let all = unsafe { Box::new_zeroed_slice(LIMIT as usize).assume_init() };
        Self {
            all: NonNull::from(Box::leak(all)),
            next: 1,
            generation: 0,
        }
    }
}

impl Drop for Objects {
    fn drop(&mut self) {
        // SAFETY: leaked by `default`, and gone from now on.
        drop(unsafe { Box::from_raw(self.all.as_ptr()) });
    }
}

impl Objects {
    /// Object `n`, a free one for none.
    pub fn at(&self, n: u32) -> &Object {
        // SAFETY: the thread that draws has them alone, and C's hold on them ends with each of its calls.
        let all = unsafe { self.all.as_ref() };
        &all[if n < LIMIT { n as usize } else { 0 }]
    }

    pub fn at_mut(&mut self, n: u32) -> &mut Object {
        assert!(n != 0 && n < LIMIT, "engine object {n}");
        // SAFETY: as in `at`.
        let all = unsafe { self.all.as_mut() };
        &mut all[n as usize]
    }

    pub fn is(&self, n: u32, kind: Kind) -> bool {
        self.at(n).kind == kind
    }

    /// A number stands for another image or view now.
    pub const fn changed(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    /// A free one, still marked so.
    pub fn free(&mut self) -> Option<u32> {
        self.changed();
        let from = self.next - 1;
        let found = (0..LIMIT - 1)
            .map(|k| 1 + (from + k) % (LIMIT - 1))
            .find(|&n| self.is(n, Kind::Free));
        if let Some(n) = found {
            self.next = n + 1;
        } else {
            eprintln!("[RSX vulkan] engine: object table full ({LIMIT})");
        }
        found
    }
}
