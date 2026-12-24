//! Perihelion's ray and path tracing core, independent of any game.
//!
//! - [`scene`]: meshes (built once, or refitted when they deform) and per-frame instances,
//!   fed by whatever captures the draws, packed for the GPU with dirty tracking.
//! - [`bvh`]: the binned-SAH builder, 4-wide nodes, refit.
//! - [`abi`]: buffer layouts, ray and hit records, and the HLSL every backend includes.
//! - [`backend`]: the backend trait, the startup probe's view of the GPU and the plan it
//!   picks (backend order, denoiser, vendor options).
//! - [`trace`]: the CPU reference traversal over the same buffers.
//! - [`effects`]: the HLSL effects (RTGI, AO, reflections, the path-traced reference) and
//!   their parameter blocks.
//!
//! docs/raytracing-core.md has the design, the costs and how a game plugs in.

pub mod abi;
pub mod backend;
pub mod bvh;
pub mod effects;
pub mod material;
pub mod math;
#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub mod metal;
pub mod scene;
pub mod trace;
pub mod world;
