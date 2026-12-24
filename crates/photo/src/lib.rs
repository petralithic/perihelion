//! Photo mode for any game on the runtime.
//!
//! The pieces that don't depend on a game or a graphics API:
//!
//! - [`Photo`]: the panel's values, page by page ([`Page`], [`Row`]), changed by the menu's
//!   left and right ([`Photo::step`]) and reset per page.
//! - [`look`]: each [`Look`] is one 3x4 colour matrix, plus a pass of its own for the few that
//!   redraw the picture (glow, ink, pixels); strength, saturation, temperature and tint fold into
//!   that matrix on the CPU ([`look::grade`]).
//! - [`frame`]: the crop rectangle for an aspect, borders, and [`frame::constants`], everything
//!   the post pass reads packed into 32 floats (128 bytes, the push-constant size every Vulkan
//!   device has). [`POST_HLSL`] is that pass.
//! - [`camera`]: a free camera flown from the pad, keyboard or mouse, held on a leash around
//!   where it started. The game's hook gives it the starting pose and takes its view each frame.
//! - [`name`]: picture file names, `Aphelion_<date>_<time>.png`.
//!
//! The backend draws [`POST_HLSL`] only while photo mode is open, so it costs nothing when off.

pub mod camera;
pub mod frame;
pub mod look;
pub mod name;
mod panel;

pub use camera::{Basis, FreeCamera, Move};
pub use frame::{Border, Crop, Focus, Output, Stamp};
pub use look::Look;
pub use panel::{Page, Photo, Row, Time};

/// The post pass, HLSL for glslang as the Vulkan backend's other passes.
///
/// A full-screen-triangle fragment shader reading the finished frame on `t0`/`s0` and [`frame::constants`] as
/// a push-constant block of eight `float4`s.
pub const POST_HLSL: &str = include_str!("post.hlsl");
