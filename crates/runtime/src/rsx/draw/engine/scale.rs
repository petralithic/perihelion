//! What the backend and the menu tell the draws, by name from C.
//!
//! Each is a lone value: its writer stores it whole, on any thread, and the draws read it anew.
#![allow(non_upper_case_globals, reason = "C names")]

use std::sync::atomic::{AtomicI32, AtomicU32};

const ONE: u32 = 1.0f32.to_bits();

/// The backend's factor on the guest's resolution (a `float`), and each axis's: the aspect setting
/// makes some targets wider or taller.
#[unsafe(no_mangle)]
pub static g_rsx_res_scale: AtomicU32 = AtomicU32::new(ONE);
#[unsafe(no_mangle)]
pub static g_rsx_res_scale_x: AtomicU32 = AtomicU32::new(ONE);
#[unsafe(no_mangle)]
pub static g_rsx_res_scale_y: AtomicU32 = AtomicU32::new(ONE);
/// How much larger yet than that a target of the picture's size is drawn (a `float`), and that size: `Scales::of`.
pub static SHOWN: AtomicU32 = AtomicU32::new(ONE);
pub static PICTURE: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
/// Its factor for shadow maps (a `float`), 0 for the scene's.
#[unsafe(no_mangle)]
pub static g_rsx_shadow_scale: AtomicU32 = AtomicU32::new(0);
/// Its depth images' bytes a pixel.
#[unsafe(no_mangle)]
pub static g_rsx_depth_bpp: AtomicU32 = AtomicU32::new(4);
/// The card's memory budget in MB, 0 when it is not known.
#[unsafe(no_mangle)]
pub static g_rsx_vram_budget_mb: AtomicU32 = AtomicU32::new(0);
/// The card runs short of memory.
#[unsafe(no_mangle)]
pub static g_rsx_vram_tight: AtomicI32 = AtomicI32::new(0);
/// It ran out: the end of the next frame evicts below the budgets.
#[unsafe(no_mangle)]
pub static g_rsx_vram_pressure: AtomicI32 = AtomicI32::new(0);
/// How many bytes an image takes for each of the guest's: a GPU without DXT stores it decoded.
pub static g_rsx_tex_expand: AtomicU32 = AtomicU32::new(1);
/// `APH_BLOOM`: 0 off, else the game's own glow.
#[unsafe(no_mangle)]
pub static g_aph_bloom: AtomicI32 = AtomicI32::new(1);
