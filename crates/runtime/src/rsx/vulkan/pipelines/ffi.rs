//! The pipelines' opening and closing, for the layout they are built on.

use super::cache::{Cache, Driver};
use super::prewarm::Prewarm;
use super::{Builder, OPEN, Pipelines, current, keys, prepare, setting};
use crate::rsx::vulkan::layout::Layout;
use crate::rsx::vulkan::lists::ffi as lists;
use crate::rsx::vulkan::programs;
use crate::rsx::vulkan::start::events::keep_responsive;
use ash::vk::Handle;
use std::ffi::c_int;
use std::sync::{Arc, PoisonError};

/// How the game's pipelines are built.
pub struct Builds {
    /// This build and descriptor layout ([`pipeline_key`](crate::rsx::pipeline_key)).
    pub key: u64,
    pub depth_clamp: bool,
    /// The driver can say whether its cache has a pipeline (`VK_EXT_pipeline_creation_cache_control`).
    pub asks_cache: bool,
    /// The shading rate is dynamic.
    pub half_rate: bool,
}

/// The pipeline cache, loaded from its file, the threads that build listed pipelines started, and the program pairs
/// ready to be made. When the driver makes no cache, no pipeline is built ahead. Until [`close`].
///
/// # Safety
/// The layout is the attached device's.
pub unsafe fn open(layout: &Layout, i: &Builds) {
    let Some((device, properties)) = crate::rsx::vulkan::device() else {
        return;
    };
    let builder = Builder {
        device,
        layout: layout.pipeline,
        depth: layout.depth,
        clamps: i.depth_clamp,
        rates: i.half_rate,
        cubes: layout.cubes,
        salt: salt(),
    };
    // SAFETY: the device is live until it is detached, after the close.
    let (cache, data, rebuild) = unsafe {
        Cache::open(
            &builder.device,
            Driver::new(&properties),
            i.key,
            keep_responsive,
        )
    };
    let p = Arc::new(Pipelines {
        builder,
        cache,
        warm: Prewarm::default(),
        load: Arc::default(),
    });
    let handle = p.cache.handle.as_raw();
    if handle != 0 {
        p.prewarm(rebuild, data);
    }
    if let Some(path) = lists::programs_path() {
        lists::open_programs(&path);
    }
    if handle != 0 {
        keys::start(&p);
    }
    programs::ffi::open(&p, i.depth_clamp, i.asks_cache);
    *OPEN.write().unwrap_or_else(PoisonError::into_inner) = Some(p);
}

/// `RSX_PIPELINE_SALT`, decimal or `0x`.
fn salt() -> u32 {
    let text = setting("RSX_PIPELINE_SALT").unwrap_or_default();
    let n = text
        .strip_prefix("0x")
        .map_or_else(|| text.parse(), |hex| u32::from_str_radix(hex, 16));
    n.unwrap_or(0)
}

/// Stops the threads and destroys what no draw took. Before the layout and the device go.
pub fn close() {
    super::close();
}

/// The cache is being written to its file.
pub fn is_saving() -> bool {
    current().is_some_and(|p| p.cache.is_saving())
}

/// `int rsx_vulkan_prepare_shaders(void)`: [`prepare::run`], after the backend came up with
/// `APH_PREPARE=1`. 0 when no variant failed.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_vulkan_prepare_shaders() -> c_int {
    -c_int::from(!prepare::run(current().as_ref()))
}

/// `void rsx_vulkan_prepare_progress(int out[5])`: [`prepare::progress`]. The state is 0 starting,
/// 1 reading, 2 building, 3 done, 4 failed or 5 regenerating.
///
/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vulkan_prepare_progress(out: *mut [c_int; 5]) {
    // SAFETY: the caller's contract.
    unsafe { out.write(prepare::progress().map(u32::cast_signed)) };
}

/// The compile before play ([`crate::prewarm`]).
pub mod before_play {
    use super::super::prewarm::Counts;
    use super::current;

    /// Joins the pre-warm with workers up to `threads` in all; how many variants are listed, 0 when
    /// there is nothing to build.
    pub fn join(threads: u32) -> u32 {
        current().map_or(0, |p| p.join(threads as usize))
    }

    pub fn counts() -> Counts {
        current().map_or_else(Counts::default, |p| p.warm.counts())
    }

    /// Whether the joined workers stop after the pipeline each is building; the start's own go on.
    pub fn skip(on: bool) {
        if let Some(p) = current() {
            p.warm.skip(on);
        }
    }
}
