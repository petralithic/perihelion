//! A texture decoded into an image of the backend's.

use std::ffi::c_int;

use super::ask::Id;
use crate::rsx::be_proxy::backend::{Backend, Enum};
use crate::rsx::draw::texels::{Extent, level_bytes, slice};
use crate::rsx::texture::argb_is_rgba;
use crate::rsx::texture::layout::{Level, cube_face_stride};

/// How many of a texture's largest levels are left out to save memory. Only textures with levels
/// lose any, down to a shorter side of 128 or 64: the HUD, fonts and menus have one level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Quality {
    #[default]
    High,
    Medium,
    Low,
}

impl Quality {
    /// `APH_TEX_QUALITY`, as the options menu reads it, but no higher than the device affords
    /// (`g_rsx_tex_quality_floor`: 1 for medium, 2 for low).
    #[must_use]
    pub fn new(asked: Option<&str>, floor: c_int) -> Self {
        let asked = match asked {
            Some("low" | "2") => 2,
            Some("medium" | "1") => 1,
            _ => 0,
        };
        match floor.max(asked) {
            ..=0 => Self::High,
            1 => Self::Medium,
            _ => Self::Low,
        }
    }

    fn left_out(self, chain: &[Level]) -> usize {
        let (most, side) = match self {
            Self::High => return 0,
            Self::Medium => (1, 128),
            Self::Low => (2, 64),
        };
        let large = |l: &&Level| l.w >= side && l.h >= side;
        chain.iter().skip(1).take(most).take_while(large).count()
    }
}

/// `rsx_be_format`, which has a zero for none and then the decoded formats in their order.
fn format(level: &Level) -> Enum {
    level.tl.tex_fmt() as Enum + 1
}

/// Room for one decoded slice, kept from one upload to the next.
#[derive(Default)]
pub struct Staging {
    room: Vec<u8>,
    last: Option<Level>,
}

/// A decoded slice.
#[derive(Clone, Copy, Debug)]
pub struct Decoded<'a> {
    /// In the backend's format.
    pub format: Enum,
    /// Texels across.
    pub w: u32,
    pub row_bytes: u32,
    pub rows: u32,
    pub bytes: &'a [u8],
}

impl Staging {
    /// Decodes slice `z` of a level of `depth` slices, from the level's bytes on in `src`.
    fn decode(&mut self, id: &Id, level: &Level, depth: u32, z: u32, src: &[u8]) -> &[u8] {
        let n = level.tl.dst_row_bytes as usize * level.tl.rows as usize;
        if self.room.len() < n {
            self.room.resize(n, 0);
        }
        let out = &mut self.room[..n];
        slice(level, depth, z, src, argb_is_rgba(), id.signed, out);
        self.last = Some(*level);
        out
    }

    /// The slice decoded last: of a 2D image just uploaded, its smallest level.
    #[must_use]
    pub fn last(&self) -> Option<Decoded<'_>> {
        let level = self.last.as_ref()?;
        let (row_bytes, rows) = (level.tl.dst_row_bytes, level.tl.rows);
        Some(Decoded {
            format: format(level),
            w: level.w,
            row_bytes,
            rows,
            bytes: &self.room[..row_bytes as usize * rows as usize],
        })
    }
}

/// The texture `id` from its bytes in the RSX's order, all [`Id::range`] of them. An image `into`,
/// made for the same `id` and quality, takes the new bytes, except a volume, which is always made
/// anew. The backend orders an upload after the draws before it. None when no image could be made.
pub fn image(
    be: &Backend,
    id: &Id,
    src: &[u8],
    quality: Quality,
    into: Option<u32>,
    staging: &mut Staging,
) -> Option<u32> {
    match id.extent {
        Extent::Volume(depth) => volume(be, id, depth, src, staging),
        Extent::Flat | Extent::Cube => flat(be, id, src, quality, into, staging),
    }
}

fn flat(
    be: &Backend,
    id: &Id,
    src: &[u8],
    quality: Quality,
    into: Option<u32>,
    staging: &mut Staging,
) -> Option<u32> {
    let (chain, n) = id.chain();
    let skip = quality.left_out(&chain[..n]);
    let kept = &chain[skip..n];
    let first = kept.first()?;
    let (faces, stride) = if id.extent == Extent::Cube {
        let stride = cube_face_stride(id.format, id.w, id.h, id.levels, id.pitch);
        (6, stride as usize)
    } else {
        (1, 0)
    };
    let (create, upload) = (be.texture_create?, be.texture_upload?);
    let handle = into.or_else(|| {
        // SAFETY: the live backend's function with its own `user`.
        let handle = unsafe {
            create(
                be.user,
                format(first),
                first.w,
                first.h,
                kept.len() as u32,
                faces,
                id.remap.into(),
                id.format,
            )
        };
        (handle != 0).then_some(handle)
    })?;
    for face in 0..faces {
        let src = &src[face as usize * stride..];
        for (mip, level) in (0..).zip(kept) {
            let rows = staging.decode(id, level, 1, 0, &src[level.offset as usize..]);
            // SAFETY: as above; `rows` holds the level, and the backend copies it.
            unsafe {
                upload(
                    be.user,
                    handle,
                    face,
                    mip,
                    level.w,
                    level.h,
                    rows.as_ptr().cast(),
                    level.tl.dst_row_bytes,
                    level.tl.rows,
                );
            }
        }
    }
    Some(handle)
}

fn volume(be: &Backend, id: &Id, depth: u32, mut src: &[u8], staging: &mut Staging) -> Option<u32> {
    let (chain, n) = id.chain();
    let first = chain[..n].first()?;
    let (create, upload) = (be.texture_create_3d?, be.texture_upload_3d?);
    // SAFETY: the live backend's function with its own `user`.
    let handle = unsafe {
        create(
            be.user,
            format(first),
            id.w,
            id.h,
            depth,
            n as u32,
            id.remap.into(),
            id.format,
        )
    };
    if handle == 0 {
        return None;
    }
    for (mip, level) in (0..).zip(&chain[..n]) {
        let depth = (depth >> mip).max(1);
        // The span of all levels fits in memory, so one of them does.
        let (here, rest) = src.split_at(level_bytes(level, depth) as usize);
        for z in 0..depth {
            let rows = staging.decode(id, level, depth, z, here);
            // SAFETY: as above; `rows` holds the slice, and the backend copies it.
            unsafe {
                upload(
                    be.user,
                    handle,
                    z,
                    mip,
                    level.w,
                    level.h,
                    rows.as_ptr().cast(),
                    level.tl.dst_row_bytes,
                );
            }
        }
        src = rest;
    }
    Some(handle)
}
