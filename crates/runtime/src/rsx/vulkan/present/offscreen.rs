//! `RSX_PP_OFFSCREEN=WxH:OUT` ([`hdr::parse_offscreen`]): a run without a window puts each frame into an
//! image of that size and kind as a window's present would, so the pass can be measured and looked at in
//! gpu-replay. With `RSX_GPU_TIME=1` its GPU time is printed every 100 frames; that takes a wait for the
//! GPU each frame, which `RSX_PP_STAMPS=0` leaves out (the whole frame's time then shows the pass's).
//!
//! `RSX_PP_SHOT=PATH`: frame `RSX_PP_SHOT_AT` (30) as a 16-bit PPM of PQ values, so an HDR frame can be
//! looked at.

use super::super::batches;
use super::super::memory::{Desc, Image, Memory};
use super::passes::{COLOUR, SHOWN};
use super::pictures::For;
use super::{At, Presenter, Shown};
use crate::rsx::hdr;
use ash::vk;

/// How many frames an average is over.
const FRAMES: u32 = 100;

#[derive(Default)]
struct Stamps {
    pool: vk::QueryPool,
    /// Nanoseconds a tick.
    tick: f64,
    /// Recorded and not read.
    waits: bool,
    frames: u32,
    sum: f64,
    most: f64,
}

struct Target {
    size: [u32; 2],
    out: i32,
    image: Image,
    stamps: Option<Stamps>,
    shot: Option<(String, u32)>,
    frame: u32,
}

/// None before the first frame, and None within when it isn't asked for or couldn't be made.
#[derive(Default)]
pub(super) struct Offscreen(Option<Option<Target>>);

/// What `RSX_PP_OFFSCREEN` asks for.
pub(super) fn asked() -> Option<([u32; 2], i32)> {
    let (w, h, out) = hdr::parse_offscreen(&std::env::var("RSX_PP_OFFSCREEN").ok()?)?;
    Some(([w, h], out))
}

const fn name(out: i32) -> &'static str {
    match out {
        hdr::OUT_PQ => "HDR10",
        hdr::OUT_LINEAR => "EDR",
        _ => "SDR",
    }
}

const fn format(out: i32) -> vk::Format {
    match out {
        hdr::OUT_PQ => vk::Format::A2B10G10R10_UNORM_PACK32,
        hdr::OUT_LINEAR => vk::Format::R16G16B16A16_SFLOAT,
        _ => vk::Format::B8G8R8A8_UNORM,
    }
}

impl Target {
    fn new(d: &ash::Device, m: &Memory) -> Option<Self> {
        let (size, out) = asked()?;
        let usage = vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        let image = m.image(&Desc::flat(format(out), size, usage)).ok()?;
        let split = std::env::var("RSX_PP_STAMPS").is_ok_and(|v| v.starts_with('0'));
        let stamps = batches::tick().filter(|_| !split).and_then(|tick| {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2);
            // SAFETY: the device is live.
            let pool = unsafe { d.create_query_pool(&info, None) }.ok()?;
            Some(Stamps {
                pool,
                tick,
                ..Stamps::default()
            })
        });
        let shot = std::env::var("RSX_PP_SHOT").ok().filter(|p| !p.is_empty());
        let at = std::env::var("RSX_PP_SHOT_AT").ok();
        let at = at.map_or(30, |v| v.trim().parse().unwrap_or(0));
        eprintln!(
            "[RSX vulkan] [pp-offscreen] composing into {}x{} {}{}",
            size[0],
            size[1],
            name(out),
            if stamps.is_some() {
                ", timed"
            } else {
                " (RSX_GPU_TIME=1 times it)"
            }
        );
        Some(Self {
            size,
            out,
            image,
            stamps,
            shot: shot.map(|p| (p, at)),
            frame: 0,
        })
    }

    /// The image from `from`, whatever it held when that is undefined, to `to`.
    ///
    /// # Safety
    /// Recording outside a pass.
    unsafe fn turn(&self, at: At<'_>, from: vk::ImageLayout, to: vk::ImageLayout) {
        let barrier = [vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(from)
            .new_layout(to)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image.image)
            .subresource_range(COLOUR)];
        // SAFETY: the caller's contract.
        unsafe {
            at.d.cmd_pipeline_barrier(
                at.r.cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barrier,
            );
        }
    }
}

impl Offscreen {
    pub const fn waits(&self) -> bool {
        matches!(
            &self.0,
            Some(Some(Target {
                stamps: Some(Stamps { waits: true, .. }),
                ..
            }))
        )
    }

    /// The stamps' batch is done.
    pub fn report(&mut self, d: &ash::Device) {
        let Some(Some(i)) = &mut self.0 else { return };
        let Some(s) = i.stamps.as_mut().filter(|s| s.waits) else {
            return;
        };
        s.waits = false;
        let mut at = [0u64; 2];
        let how = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        // SAFETY: both were written by a batch that is done.
        if unsafe { d.get_query_pool_results(s.pool, 0, &mut at, how) }.is_err() {
            return;
        }
        let ms = at[1].wrapping_sub(at[0]) as f64 * s.tick / 1e6;
        s.sum += ms;
        s.most = s.most.max(ms);
        s.frames += 1;
        if s.frames == FRAMES {
            eprintln!(
                "[RSX vulkan] [pp-offscreen] {}x{} {}: {:.3} ms average, {:.3} ms most, over {FRAMES} frames",
                i.size[0],
                i.size[1],
                name(i.out),
                s.sum / f64::from(FRAMES),
                s.most
            );
            (s.frames, s.sum, s.most) = (0, 0.0, 0.0);
        }
    }

    /// Nothing uses it any more.
    pub fn destroy(self, d: &ash::Device, m: &Memory) {
        let Some(Some(i)) = self.0 else { return };
        m.destroy_image(i.image);
        if let Some(s) = i.stamps {
            // SAFETY: the caller's contract.
            unsafe { d.destroy_query_pool(s.pool, None) };
        }
    }
}

impl Presenter {
    /// Records the frame into the offscreen image, where `f` lacks what it is shown in.
    ///
    /// # Safety
    /// As [`Self::show`].
    pub(super) unsafe fn show_offscreen(&mut self, at: At<'_>, f: &Shown) -> bool {
        let made = &mut self.offscreen.0;
        if made
            .get_or_insert_with(|| Target::new(at.d, at.m))
            .is_none()
        {
            return false;
        }
        // Out of `self` while it draws.
        let Some(Some(mut i)) = self.offscreen.0.take() else {
            return false;
        };
        let f = Shown {
            to: i.image.image,
            to_size: i.size,
            to_format: format(i.out),
            out: i.out,
            ..*f
        };
        // SAFETY: the caller's contract. The stamps are in the frame's own batch, behind a barrier, so
        // they hold the pass alone and the GPU is as busy, and clocked, as in a real frame.
        let icons = unsafe {
            let (d, cmd) = (at.d, at.r.cmd);
            if let Some(s) = &i.stamps {
                at.barrier();
                d.cmd_reset_query_pool(cmd, s.pool, 0, 2);
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, s.pool, 0);
            }
            i.turn(at, vk::ImageLayout::UNDEFINED, SHOWN);
            let icons = self.show(at, &f);
            if let Some(s) = &mut i.stamps {
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, s.pool, 1);
                s.waits = true;
            }
            i.frame += 1;
            if let Some((path, _)) = i.shot.take_if(|s| s.1 == i.frame) {
                let what = For::Offscreen { path, out: i.out };
                if let Ok((to, region)) = self.pictures.take(at.m, what, [0; 2], i.size) {
                    let read = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                    i.turn(at, SHOWN, read);
                    d.cmd_copy_image_to_buffer(cmd, f.to, read, to, &[region]);
                }
            }
            icons
        };
        self.offscreen.0 = Some(Some(i));
        icons
    }
}
