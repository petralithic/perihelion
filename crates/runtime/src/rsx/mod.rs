//! The RSX, the PS3's GPU: what the runtime needs to read its state the way the hardware does.

pub mod be_proxy;
pub mod block_heap;
pub mod camera;
pub mod capfile;
pub mod capture;
pub mod depth_maps;
pub mod dispatch;
pub mod ffi;
pub mod fifo;
pub mod fifo_edge;
pub mod fp_decompile;
pub mod fp_div;
pub mod fp_no_end;
pub mod fp_regs;
pub mod fp_srgb;
pub mod fp_texmode;
pub mod frame_fx;
pub mod frame_hold;
pub mod fx_half;
pub mod fx_params;
pub mod geo_heap;
pub mod gpu_time;
pub mod hdr;
pub mod hlsl_memo;
pub mod host_events;
pub mod index;
pub mod msaa;
pub mod pass_report;
pub mod pass_stats;
pub mod pipeline_key;
pub mod png;
pub mod present;
pub mod present_mode;
pub mod reshape;
pub mod rt;
pub mod scissor;
pub mod shader_keys;
pub mod texmask;
pub mod texreplace;
pub mod texture;
pub mod tiling;
pub mod unbound;
pub mod upscale;
pub mod velocity;
pub mod vertex_fetch;
pub mod vk_submit;
pub mod vp_decompile;
pub mod vp_flow;
pub mod walker;
pub mod wind_set;
// Not on Android: Aphelion's Android build carries its own C watch (with a cap on the
// mappings protection changes split), and plain builds there hash, as before. Not in
// WebAssembly either, which has no page protection to build it from.
#[cfg(all(unix, not(target_os = "android"), not(target_family = "wasm")))]
pub mod writewatch;
