//! A game's own renderer inside its frame: which of the game's draws it stands in for, and where
//! in the frame its picture goes.
//!
//! The renderer is the built-in one of [`super::outside`]. With a chooser ([`choose`]) it draws no
//! upscaled picture. Instead the chooser sees every draw before anything is read for it. What it
//! says to leave out costs nothing more. At the draw it wants the scene under, or in place of, the
//! renderer's [`run`](upscale_link::Upscaler::run) gets that draw's colour and depth target
//! ([`Frame::colour`](upscale_link::Frame::colour), [`Frame::depth`](upscale_link::Frame::depth))
//! and writes the scene into both, `width` by `height` from their first corner, the colours as
//! sRGB. The game's effects,
//! menus and passes over the whole picture then work on it as on their own.

use std::sync::{Mutex, PoisonError};

/// A draw, before anything is read for it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Draw {
    /// Where its first colour target is in the console's memory, and its depth target.
    pub colour: u32,
    pub depth: u32,
    /// The window of the targets it draws in.
    pub size: [u32; 2],
    /// The console's numbers for the formats.
    pub formats: [u32; 2],
    /// Which channels it writes: 0 for depth alone.
    pub writes: u32,
    pub blends: bool,
    pub tests_depth: bool,
    pub writes_depth: bool,
    /// Vertices it starts with, and the console's primitive.
    pub vertices: u64,
    pub primitive: u32,
}

/// What becomes of a [`Draw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Take {
    /// It is drawn.
    Draw,
    /// It isn't: the renderer draws what it would.
    Leave,
    /// It is drawn over the renderer's scene, which goes into its targets first.
    Over,
    /// The renderer's scene goes into its targets in place of it.
    Put,
}

/// Called for each draw, in order, on the thread that reads the game's commands.
pub type Chooser = fn(&Draw) -> Take;

static CHOOSER: Mutex<Option<Chooser>> = Mutex::new(None);

/// Sets the chooser, or takes it away. The draw engine asks for it once, as it starts.
pub fn choose(by: Option<Chooser>) {
    *CHOOSER.lock().unwrap_or_else(PoisonError::into_inner) = by;
}

#[must_use]
pub(super) fn chooser() -> Option<Chooser> {
    *CHOOSER.lock().unwrap_or_else(PoisonError::into_inner)
}
