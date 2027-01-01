//! The draw engine: the RSX's registers into backend calls (`docs/draw-engine-port.md`).
//!
//! - [`engine`]: a draw, a clear and a flip, out of the parts below.
//! - [`render_state`]: the fixed-function state a pipeline is built from, and its identity.
//! - [`programs`]: shader text and the identity of a pipeline.
//! - [`topology`]: strips, fans, quads and polygons as triangle lists.
//! - [`sampler`]: a texture unit's sampler.
//! - [`targets`]: the colour targets a draw names.
//! - [`texels`]: a texture's bytes: their span, and its slices as the host takes them.
//! - [`textures`]: the textures the units name, as images on the GPU.
//! - [`coherence`]: targets into guest memory and back, and which of the two is newer.
//! - [`geometry`]: what a draw names, and its vertices and indices.
//! - [`hash`]: the content hashes the caches compare and texture packs name textures by.
//! - [`diag`]: what the engine tells about itself when asked.
//!
//! Ported from ps3recomp (MIT, Copyright (c) 2026 Ned Heller / sp00nznet and contributors,
//! notice in `ps3recomp/LICENSE`).

pub mod coherence;
pub mod diag;
pub mod engine;
pub mod geometry;
pub mod hash;
pub mod held;
pub mod programs;
pub mod render_state;
pub mod sampler;
pub mod targets;
pub mod texels;
pub mod textures;
pub mod topology;
mod watched;
