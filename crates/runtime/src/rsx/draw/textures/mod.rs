//! Textures: from what a unit's registers name to an image on the GPU.
//!
//! - [`ask`]: what the registers name, and what makes two textures the same.
//! - [`cache`]: the textures there are images of, when they are made anew and when they go.
//! - [`config`]: how much is kept.
//! - [`ffi`]: all of it for C, and the hooks' setters.
//! - [`pack`]: where a texture pack's images come in.
//! - [`replace`]: the pack made of the game's hooks.
//! - [`source`]: its bytes in guest memory, and the key a texture pack finds it by.
//! - [`upload`]: its levels, faces and slices, decoded and handed to the backend.
//!
//! The engine ([`super::engine`]) resolves the units that name a target or a depth buffer, and asks here for
//! the rest.

pub mod ask;
pub mod cache;
pub mod config;
pub mod ffi;
pub mod pack;
pub mod replace;
pub mod source;
pub mod upload;

pub use cache::{Bound, Textures};

#[cfg(test)]
mod cache_tests;
#[cfg(test)]
mod replace_tests;
#[cfg(test)]
mod tests;
