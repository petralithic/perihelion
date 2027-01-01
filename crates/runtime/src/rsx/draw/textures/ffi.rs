//! The engine's cache, and the hooks a game sets (`rsx_draw_engine.h`), from any thread.

use std::sync::PoisonError;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::cache::Textures;
use super::config::{Config, Device};
use super::replace::{Dump, HOOKS, Hooks, Material, Replacements, Rules, Single, Whole};
use super::upload::Quality;
use crate::host_ui::g_rsx_tex_quality_floor;
use crate::rsx::be_proxy::rsx_be_proxy_sync;

/// The engine's textures.
pub type Cache = Textures<Replacements>;

/// Textures decoded since the start, and their guest bytes, for the walker's reports.
pub static UPLOADS: AtomicU64 = AtomicU64::new(0);
pub static UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);

fn sync() {
    rsx_be_proxy_sync();
}

/// What budgets are a share of: `memory_mb` of a card, or of a phone, which says itself what it has
/// when that is 0.
pub(in crate::rsx::draw) fn device(memory_mb: u32, expand: u32) -> Device {
    #[cfg(target_os = "android")]
    {
        // SAFETY: only asks.
        let (page, pages) = unsafe {
            (
                libc::sysconf(libc::_SC_PAGESIZE),
                libc::sysconf(libc::_SC_PHYS_PAGES),
            )
        };
        let installed = u64::try_from(page).unwrap_or(0) * u64::try_from(pages).unwrap_or(0);
        let memory = if memory_mb == 0 {
            u32::try_from(installed >> 20).unwrap_or(0)
        } else {
            memory_mb
        };
        Device::Phone { memory, expand }
    }
    #[cfg(not(target_os = "android"))]
    {
        // A card holds what blocks it was given.
        let _ = expand;
        Device::Desktop(memory_mb)
    }
}

/// The cache, once the backend is up, which knows both: the card's memory budget, or a phone's
/// memory, 0 when it is not known; and how many bytes an image takes for each of the guest's
/// (`g_rsx_tex_expand`), which only a phone tells.
pub fn cache(memory_mb: u32, expand: u32) -> Cache {
    let var = |name: &str| std::env::var(name).ok();
    let device = device(memory_mb, expand);
    let (Device::Desktop(memory_mb)
    | Device::Phone {
        memory: memory_mb, ..
    }) = device;
    let floor = g_rsx_tex_quality_floor.load(Relaxed);
    let quality = Quality::new(var("APH_TEX_QUALITY").as_deref(), floor);
    let config = Config::new(var, device, quality);
    eprintln!(
        "[rsx mem] texture budget {} MB, at most {} MB ({memory_mb} MB of memory), quality {quality:?}",
        config.limits.bytes >> 20,
        config.limits.ceiling >> 20,
    );
    let dynamic = var("RSX_FP_DYNAMIC_TEX").is_none_or(|v| !v.starts_with('0'));
    let pack = Replacements::new(&HOOKS, Rules::new(var, dynamic), sync);
    Textures::new(config, pack)
}

fn set(f: impl FnOnce(&mut Hooks)) {
    f(&mut HOOKS.write().unwrap_or_else(PoisonError::into_inner));
}

/// `void rsx_draw_engine_set_texture_replace(rsx_tex_replace_fn fn)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_set_texture_replace(hook: Option<Single>) {
    set(|h| h.single = hook);
}

/// `void rsx_draw_engine_set_texture_replace2(rsx_tex_replace2_fn fn)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_set_texture_replace2(hook: Option<Whole>) {
    set(|h| h.whole = hook);
}

/// `void rsx_draw_engine_set_texture_maps(rsx_tex_maps_fn fn)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_set_texture_maps(hook: Option<Material>) {
    set(|h| h.maps = hook);
}

/// `void rsx_draw_engine_set_texture_dump(rsx_tex_dump_fn fn)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_set_texture_dump(hook: Option<Dump>) {
    set(|h| h.dump = hook);
}

/// `void rsx_draw_engine_set_texture_replace_pending_limit(u32 max_per_frame)`: `~0` for all.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_set_texture_replace_pending_limit(most: u32) {
    set(|h| h.late = Some(most));
}
