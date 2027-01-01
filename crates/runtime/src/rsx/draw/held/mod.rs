//! The colour targets and depth buffers there are images of.
//!
//! A title draws into guest memory at an address, and later reads that address as a texture, copies
//! from it, or draws something else there. [`Held`] has one image for each address, size and format
//! drawn into, knows which of those at an address is the newest, and when the game's own bytes are
//! newer than all of them.
//!
//! Three clocks order what happens. `serial` counts binds and writes of colour and depth together;
//! `writes` counts writes alone; `bind_epoch` moves whenever a texture unit could resolve to
//! something else though its registers did not change.
//!
//! Slots are places in a list. They move when images are let go, which moves `bind_epoch`.

mod blit;
mod budget;
mod colour;
mod config;
mod depth;
mod index;
mod part;

pub use blit::{Copy, Side};
pub use budget::Usage;
pub use colour::{Colour, Sought};
pub use config::{Config, Scales};
pub use depth::{Depth, Read};
pub use part::Within;

use index::Index;
use part::Part;

use crate::rsx::be_proxy::backend::{Backend, Enum};
use crate::rsx::draw::coherence::{self, Memory};

/// No target is larger. A clip past it is a register that holds something else.
const MAX_SIDE: u32 = 8192;
/// `RSX_LOCATION_MAIN`.
const MAIN: u32 = 1;
/// How many of the oldest are looked at before all are.
const CANDIDATES: usize = 16;

/// Guest memory whose write watch may not know the past.
///
/// A desktop's knows of every write. A phone's watches pages from when they are first asked about:
/// there a target's are armed at its first write, and what cannot be watched counts as written.
pub trait Watch: Memory {
    /// The epoch now, None without a watch.
    fn epoch(&self) -> Option<u32>;
    /// Pages are watched only from when they were first asked about, and whose write it was is not
    /// kept.
    fn watches_when_asked(&self) -> bool;
    /// Whether anyone, the engine too, has written any page of these bytes since `epoch`. True when
    /// that is not known.
    fn touched_since(&self, p: *const u8, len: u32, epoch: u32) -> bool;
    /// As [`Self::touched_since`], but by the game.
    fn game_touched_since(&self, p: *const u8, len: u32, epoch: u32) -> bool;
}

/// What a call needs from the rest of the engine.
pub struct World<'a, M> {
    pub be: &'a Backend,
    pub mem: &'a mut M,
    pub frame: u32,
    pub scales: Scales,
    /// `g_rsx_vram_tight`: the card is short of memory.
    pub tight: bool,
    /// `TEX_RGBA` ([`crate::rsx::texture::argb_is_rgba`]).
    pub argb_as_rgba: bool,
}

/// When the game was last seen to have written over an image, asked once a frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Verdict {
    frame: Option<u32>,
    stale: bool,
}

/// Has the watch look at the `span` bytes of an image that the GPU writes now, once a frame.
///
/// A desktop's watch stamps all that was ever written to memory when it is first asked about it, and
/// again some seconds after it was last asked. Left until the image is read, that made what the game
/// had put there before the draw, at boot even, pass for a write after it. The caller takes the
/// epoch after this.
fn settle<M: Watch>(
    world: &mut World<'_, M>,
    settled: &mut Option<(u32, u64)>,
    [location, offset]: [u32; 2],
    span: u64,
) {
    let now = Some((world.frame, span));
    if *settled == now || world.mem.watches_when_asked() || world.mem.epoch().is_none() {
        return;
    }
    *settled = now;
    let span = u32::try_from(span).unwrap_or(u32::MAX);
    for (at, n) in coherence::pieces(location, offset, span) {
        if let Some(p) = world.mem.ptr(location, at, n) {
            // What it answers is about the past.
            world.mem.touched_since(p, n, u32::MAX);
        }
    }
}

/// Says something the first times it happens, then ever more rarely.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::rsx::draw) struct Often(u64);

impl Often {
    pub(in crate::rsx::draw) const fn say(&mut self, first: u64) -> bool {
        self.0 += 1;
        self.0 <= first || self.0.is_power_of_two()
    }

    /// Whether it is among the first `n`.
    pub(in crate::rsx::draw) const fn first(&mut self, n: u64) -> bool {
        self.0 += 1;
        self.0 <= n
    }

    /// How often it has happened.
    pub(in crate::rsx::draw) const fn count(self) -> u64 {
        self.0
    }
}

/// How often each thing worth a line in the log has happened.
#[derive(Clone, Copy, Debug, Default)]
struct Said {
    made: Often,
    implausible: Often,
    grown: Often,
    refused: Often,
    retired: Often,
    stored: Often,
    not_stored: Often,
    lossy: Often,
    colour_over: Often,
    depth_over: Often,
    depth_made: Often,
    depth_full: Often,
    depth_remade: Often,
    past_cap: Often,
    pressure: Often,
    synced: Often,
    copy_grown: Often,
    copy_made: Often,
    copy_past: Often,
    copy_stale: Often,
    part: Often,
}

/// How many were let go since the start, for the memory report.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Evicted {
    pub colour: u64,
    pub depth: u64,
}

pub struct Held {
    config: Config,
    colour: Vec<Colour>,
    depth: Vec<Depth>,
    /// Copies of what textures read from inside a target.
    parts: Vec<Part>,
    colour_at: Index,
    depth_at: Index,

    serial: u64,
    writes: u64,
    bind_epoch: u32,
    /// `serial` when the last frame ended: what is above it was used in this one.
    frame_began: u64,
    /// The same of the last 64 frames, by number.
    began: [u64; 64],
    colour_scan: u32,
    depth_scan: u32,
    /// The colour target last shown, which stays.
    shown: Option<usize>,

    evicted: Evicted,
    said: Said,
    /// What pixels pass through on their way to or from guest memory.
    pixels: Vec<u8>,
}

impl Held {
    #[must_use]
    pub fn new(config: Config) -> Self {
        Self {
            config,
            colour: Vec::new(),
            depth: Vec::new(),
            parts: Vec::new(),
            colour_at: Index::default(),
            depth_at: Index::default(),
            serial: 0,
            writes: 0,
            bind_epoch: 0,
            frame_began: 0,
            began: [0; 64],
            colour_scan: 0,
            depth_scan: 0,
            shown: None,
            evicted: Evicted::default(),
            said: Said::default(),
            pixels: Vec::new(),
        }
    }

    #[must_use]
    pub fn colour(&self) -> &[Colour] {
        &self.colour
    }

    #[must_use]
    pub fn depth(&self) -> &[Depth] {
        &self.depth
    }

    /// Moves whenever a unit could resolve to something else.
    #[must_use]
    pub const fn bind_epoch(&self) -> u32 {
        self.bind_epoch
    }

    /// Another part of the engine says that units resolve anew.
    pub const fn rebind(&mut self) {
        self.bind_epoch = self.bind_epoch.wrapping_add(1);
    }

    /// Moves with every use, write, clear and copy of an image: while it stays, nothing but the last
    /// draw has touched them.
    #[must_use]
    pub const fn serial(&self) -> u64 {
        self.serial
    }

    const fn next(&mut self) -> u64 {
        self.serial += 1;
        self.serial
    }

    /// After images came or went.
    fn moved(&mut self) {
        self.colour_at
            .build(self.colour.iter().map(|c| (c.location, c.offset)));
        self.depth_at
            .build(self.depth.iter().map(|z| (z.location, z.offset)));
        self.rebind();
    }

    /// Lets every image go and forgets the past, as after a start. The backend is idle.
    pub fn clear(&mut self, be: &Backend) {
        for c in self.colour.drain(..) {
            release_colour(be, c.handle);
        }
        for p in self.parts.drain(..) {
            release_colour(be, p.handle());
        }
        for z in self.depth.drain(..) {
            z.release(be);
        }
        let config = self.config;
        let bind_epoch = self.bind_epoch;
        let pixels = std::mem::take(&mut self.pixels);
        *self = Self::new(config);
        self.pixels = pixels;
        // A unit that remembers an epoch from before must not find it again.
        self.bind_epoch = bind_epoch.wrapping_add(1);
    }
}

/// The entries no draw of this frame used, by age: at most [`CANDIDATES`], oldest first.
fn oldest(uses: impl Iterator<Item = u64>, frame_began: u64, skip: Option<usize>) -> Vec<usize> {
    let mut idle: Vec<(u64, usize)> = uses
        .enumerate()
        .filter(|&(i, used)| Some(i) != skip && used <= frame_began)
        .map(|(i, used)| (used, i))
        .collect();
    if idle.len() > CANDIDATES {
        idle.select_nth_unstable(CANDIDATES);
        idle.truncate(CANDIDATES);
    }
    idle.sort_unstable();
    idle.into_iter().map(|(_, i)| i).collect()
}

/// Whether `[a, a + a_len)` and `[b, b + b_len)` share a byte.
const fn overlap(a: u32, a_len: u64, b: u32, b_len: u64) -> bool {
    let (a, b) = (a as u64, b as u64);
    a < b + b_len && b < a + a_len
}

fn make_colour(
    be: &Backend,
    format: Enum,
    w: u32,
    h: u32,
    first: Option<(&[u8], u32)>,
) -> Option<u32> {
    let create = be.color_target_create?;
    let (px, row) = first.map_or((std::ptr::null(), 0), |(px, row)| (px.as_ptr().cast(), row));
    // SAFETY: the live backend's function with its own `user`; `px` is null or has `h` rows of
    // `row` bytes.
    let handle = unsafe { create(be.user, format, w, h, px, row) };
    (handle != 0).then_some(handle)
}

fn release_colour(be: &Backend, handle: u32) {
    if let Some(release) = be.color_target_release.filter(|_| handle != 0) {
        // SAFETY: the live backend's function with its own `user`, and a handle it gave.
        unsafe { release(be.user, handle) };
    }
}

#[cfg(test)]
mod tests;
