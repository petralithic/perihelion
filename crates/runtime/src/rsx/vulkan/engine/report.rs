//! What the backend adds to the draw engine's statistics (`RSX_ENG_STATS=1`).

use super::backend::Asked;
use super::table;
use super::{framebuffers, samplers, targets};
use crate::rsx::shader_cache;
use crate::rsx::vulkan::{batches, memory, programs};
use std::fmt::{self, Display, Formatter};
use std::sync::atomic::Ordering::Relaxed;

/// Counts by name, as ` name=1 other=2`.
pub struct Named<'a, const N: usize>(pub [(&'a str, u64); N]);

impl<const N: usize> Display for Named<'_, N> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        self.0
            .iter()
            .try_for_each(|(name, n)| write!(f, " {name}={n}"))
    }
}

fn ms(us: u64) -> f64 {
    us as f64 / 1000.0
}

/// `void rsx_vulkan_engine_stats_report(void)`: since the last one, unless it says otherwise.
///
/// # Safety
/// On the thread that draws, with nothing of the engine in use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vulkan_engine_stats_report() {
    // SAFETY: the caller's contract.
    let left = unsafe { table::counts() };
    // By what became of them (state::Left). Most say nothing where it happens.
    let names = [
        "no-pipeline-or-verts",
        "bad-topology",
        "stride-mismatch",
        "rt-count-mismatch",
        "rt-missing",
        "no-depth-view",
        "no-pipe-rp-fb",
        "drawn-batched",
        "drawn",
    ];
    let left = Named(std::array::from_fn::<_, 9, _>(|i| (names[i], left[i])));
    eprintln!("[RSX vulkan] engine draws:{left}");

    // SAFETY: the caller's contract.
    let [asked, made] = unsafe { table::waited() };
    if asked + made != 0 {
        eprintln!(
            "[RSX vulkan] {asked} draws waited for whether something was seen, {made} more could not"
        );
    }

    let [waits, waited, submits, submitted] = batches::spent();
    eprintln!(
        "[RSX vulkan] GPU waits {waits} ({:.1} ms), submits {submits} ({:.1} ms)",
        ms(waited),
        ms(submitted)
    );
    eprintln!("{}", programs::ffi::spent());
    let (hits, translated) = shader_cache::counts();
    eprintln!("[RSX vulkan] spirv cache since start: {hits} hits, {translated} translated");

    let [images, allocations, views, buffers] = memory::made();
    let framebuffers = framebuffers::MADE.swap(0, Relaxed);
    let samplers = samplers::MADE.swap(0, Relaxed);
    eprintln!(
        "[RSX vulkan] created: images {images} memory {allocations} framebuffers {framebuffers} samplers \
         {samplers} views {views} buffers {buffers}"
    );
    let [colour, depth, texture, colour_copy, depth_copy] =
        targets::MADE.each_ref().map(|n| n.swap(0, Relaxed));
    eprintln!(
        "[RSX vulkan] images by purpose: colour {colour} depth {depth} texture {texture} colour-snap \
         {colour_copy} depth-snap {depth_copy}"
    );
    let asked = Named(
        [
            ("texcreate", Asked::Texture),
            ("colorcreate", Asked::Colour),
            ("view", Asked::View),
            ("depthcreate", Asked::Depth),
            ("dsnap", Asked::DepthCopy),
            ("csnap", Asked::ColourCopy),
            ("pipe", Asked::Pipeline),
            ("geom", Asked::Mesh),
            ("readback", Asked::ReadBack),
            ("blit", Asked::Blit),
        ]
        .map(|(name, a)| (name, a.take())),
    );
    eprintln!("[RSX vulkan] sync calls:{asked}");
}
