//! Where a texture pack's images come in.
//!
//! The cache asks a [`Pack`] before it decodes a 2D texture, and tells it when an image it gave is
//! let go. What a pack is made of is its own business: [`super::replace`] has the game's.

use super::ask::Id;
use crate::rsx::be_proxy::backend::Backend;

/// A texture to find an image for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wanted<'a> {
    /// The hash of its bytes in guest memory.
    pub key: u64,
    pub id: &'a Id,
    /// The level count as the registers have it.
    pub levels: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer {
    /// The pack has none, or it cannot be used.
    Nothing,
    /// It is being loaded: ask again. The guest's own is drawn until then.
    Later,
    /// The backend's handle of a new image. The cache releases it.
    Image(u32),
}

pub trait Pack {
    /// Whether there is anything to ask, and room for one more image.
    fn asks(&self) -> bool;
    fn find(&mut self, be: &Backend, wanted: &Wanted<'_>) -> Answer;
    /// `handle`, which [`Self::find`] gave, is about to be released. What belongs to it goes too:
    /// the backend may give the handle to another texture.
    fn released(&mut self, be: &Backend, handle: u32);
    /// Whether to hand each 2D texture to [`Self::dump`] when it is made or its bytes changed.
    fn dumps(&self) -> bool {
        false
    }
    /// The bytes of `wanted` in the RSX's order, before it is asked for. Its key is the hash of them
    /// as they are stored, which differs under a tile.
    fn dump(&mut self, _wanted: &Wanted<'_>, _bytes: &[u8]) {}
}

/// No pack.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoPack;

impl Pack for NoPack {
    fn asks(&self) -> bool {
        false
    }
    fn find(&mut self, _: &Backend, _: &Wanted<'_>) -> Answer {
        Answer::Nothing
    }
    fn released(&mut self, _: &Backend, _: u32) {}
}

/// Asks by `key`, and when that finds nothing by the key the C had for the same texture.
pub fn find<P: Pack>(pack: &mut P, be: &Backend, wanted: Wanted<'_>, old: Option<u64>) -> Answer {
    match (pack.find(be, &wanted), old) {
        (Answer::Nothing, Some(key)) => pack.find(be, &Wanted { key, ..wanted }),
        (answer, _) => answer,
    }
}
