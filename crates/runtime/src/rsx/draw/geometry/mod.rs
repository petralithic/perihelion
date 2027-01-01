//! Geometry: from what a BEGIN/END group names to vertices and indices for the backend.
//!
//! - [`group`]: the batches and immediate vertices between BEGIN and END.
//! - [`guest`]: guest memory in the order the RSX reads it.
//! - [`streams`]: the bytes a draw's vertex arrays take.
//! - [`build`]: a draw converted from guest memory.
//! - [`elements`]: a draw's indices as elements of the arrays.
//! - [`blocks`]: arrays converted once and kept on the GPU, for every draw that reads them.
//! - [`runs`]: what is known of the guest's index runs, and [`lists`]: which the backend keeps.
//! - [`kept`]: whole draws converted once, those no block serves.
//! - [`table`], [`heap`]: where both keep what they keep.
//! - [`levels`]: when to let all of it go.
//! - [`ahead`]: all of it on a thread of its own.
//!
//! [`Geometry`] is all of it for the engine.

pub mod ahead;
pub mod blocks;
pub mod build;
pub mod elements;
pub mod group;
pub mod guest;
pub mod heap;
pub mod kept;
pub mod levels;
pub mod lists;
pub mod runs;
pub mod streams;
pub mod table;
#[cfg(test)]
mod tests;

use std::ffi::c_int;

use crate::rsx::be_proxy::backend::{Backend, Enum};
use crate::rsx::dispatch::Rsx;
use crate::rsx::draw::diag::counts::count;
use crate::rsx::vertex_fetch::Layout;
use blocks::Blocks;
use build::{Builder, Built, Dropped};
use group::Group;
use guest::Host;
use heap::Use;
use kept::Kept;
use levels::Levels;
use lists::{Lists, Name};
use streams::Streams;

/// One draw to make.
pub struct Ask<'a, H> {
    pub rsx: &'a Rsx,
    pub group: &'a Group,
    pub layout: &'a Layout,
    pub primitive: u32,
    /// Drawn as triangles, else as its vertices in order.
    pub triangles: bool,
    pub frame: u32,
    pub host: &'a H,
    pub be: &'a Backend,
}

/// A draw for the backend. Its pointers are good until the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drawn {
    pub source: Source,
    /// Vertices at the source.
    pub vertices: u32,
    /// Indices, or without them vertices, to draw.
    pub draw: u32,
}

/// Where a draw's vertices and indices are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// In memory; `indices` is null when the vertices are drawn in order.
    Memory {
        vertices: *const u8,
        indices: *const u32,
    },
    /// All on the GPU.
    Whole { gpu: u32, indexed: bool },
    /// The vertices in a block on the GPU: an index and `base` give its vertex.
    Block {
        gpu: u32,
        base: c_int,
        indices: List,
    },
}

/// The indices of a draw from a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum List {
    /// Big-endian 16-bit ones where the guest wrote them, and their name if the backend keeps them.
    Guest(*const u8, Option<Name>),
    Elements(*const u32),
}

impl Drawn {
    /// Hands the draw to the backend.
    ///
    /// # Safety
    ///
    /// It is [`Geometry::get`]'s last answer, and `be` the backend it was given.
    unsafe fn issue(&self, be: &Backend, topology: Enum, stride: u32, lists: Option<&mut Lists>) {
        let (vertices, n) = (self.vertices, self.draw);
        // SAFETY: the live backend's functions with its own `user`; the caller's contract for the
        // rest.
        unsafe {
            match self.source {
                Source::Memory {
                    vertices: from,
                    indices,
                } => {
                    let n = if indices.is_null() { 0 } else { n };
                    if let Some(f) = be.draw {
                        f(be.user, topology, from.cast(), vertices, stride, indices, n);
                    }
                }
                Source::Whole { gpu, indexed } => {
                    let n = if indexed { n } else { 0 };
                    if let Some(f) = be.draw_cached {
                        f(be.user, topology, gpu, vertices, stride, n);
                    }
                }
                Source::Block { gpu, base, indices } => match indices {
                    List::Elements(p) => {
                        if let Some(f) = be.draw_cached_vi {
                            f(be.user, topology, gpu, vertices, stride, p, n, base);
                        }
                    }
                    List::Guest(p, name) => {
                        let named = name.zip(lists);
                        if let Some((f, (name, lists))) = be.draw_cached_kept16.zip(named) {
                            let bytes = std::slice::from_raw_parts(p, n as usize * 2);
                            let sent = lists.send(name, bytes);
                            let p = if sent { std::ptr::null() } else { p };
                            f(be.user, gpu, vertices, stride, p, n, base, name.get());
                        } else if let Some(f) = be.draw_cached_vi16 {
                            f(be.user, gpu, vertices, stride, p, n, base);
                        }
                    }
                },
            }
        }
    }
}

/// The draw `builder` has just converted.
fn fresh(builder: &Builder, built: &Built) -> Drawn {
    let indices = if built.indexed {
        builder.indices().as_ptr()
    } else {
        std::ptr::null()
    };
    Drawn {
        source: Source::Memory {
            vertices: builder.vertices().as_ptr(),
            indices,
        },
        vertices: built.vertices,
        draw: built.draw,
    }
}

/// What is kept from draw to draw.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// `RSX_ENG_GEOM_CACHE=0` leaves out both caches.
    pub caches: bool,
    /// `RSX_ENG_VBLOCK=0`: no blocks.
    pub blocks: bool,
    /// `RSX_ENG_VBLOCK_SAME=0`: a block seen written is made again though its bytes stayed.
    pub same: bool,
    /// `RSX_GEO_AUTO_RESET=0`: nothing goes when the game leaves a level.
    pub resets: bool,
}

/// The caches hold handles of the backend, so [`Self::clear`] comes before the end of either.
pub struct Geometry {
    pub group: Group,
    builder: Builder,
    blocks: Option<Blocks>,
    kept: Option<Kept>,
    /// None with `RSX_GEO_AUTO_RESET=0`.
    levels: Option<Levels>,
}

impl Geometry {
    #[must_use]
    pub fn new(config: Config) -> Self {
        let Config {
            caches,
            blocks,
            same,
            resets,
        } = config;
        Self {
            group: Group::default(),
            builder: Builder::default(),
            blocks: (caches && blocks).then(|| Blocks::new(!same)),
            kept: caches.then(Kept::default),
            levels: resets.then(Levels::default),
        }
    }

    /// The group's draw, or why nothing is drawn.
    ///
    /// # Safety
    ///
    /// The pointers `host` and the group's inline stream give are readable; `be` is live, and the
    /// same one until [`Self::clear`].
    #[allow(
        clippy::too_many_arguments,
        reason = "one call a draw, from the engine's state"
    )]
    pub unsafe fn get<H: Host>(
        &mut self,
        rsx: &Rsx,
        layout: &Layout,
        primitive: u32,
        triangles: bool,
        frame: u32,
        host: &H,
        be: &Backend,
    ) -> Result<Drawn, Dropped> {
        let Self {
            group,
            builder,
            blocks,
            kept,
            ..
        } = self;
        let ask = Ask {
            rsx,
            group,
            layout,
            primitive,
            triangles,
            frame,
            host,
            be,
        };
        // Vertices in the FIFO are named by no register.
        let named = group.immediate.is_empty() && group.inline.is_none() && layout.stride != 0;
        if named && let Some(kept) = kept {
            let streams = Streams::new(rsx, layout);
            // SAFETY (both): the caller's contract.
            if let Some(blocks) = blocks
                && let Some(drawn) = unsafe { blocks.draw(builder, &ask, &streams) }
            {
                return drawn;
            }
            return unsafe { kept.draw(builder, &ask, &streams) };
        }
        count!(geom_uncached);
        // SAFETY: the caller's contract.
        let built =
            unsafe { builder.build(rsx, group, layout, primitive, triangles, host, |_| ()) }?;
        Ok(fresh(builder, &built))
    }

    /// Hands `drawn` to the backend.
    ///
    /// # Safety
    ///
    /// It is [`Self::get`]'s last answer, and `be` the backend that was given.
    pub unsafe fn issue(&mut self, drawn: &Drawn, be: &Backend, topology: Enum, stride: u32) {
        let lists = self.blocks.as_mut().map(Blocks::lists);
        // SAFETY: the caller's contract.
        unsafe { drawn.issue(be, topology, stride, lists) }
    }

    /// Bytes held for whole draws, and in blocks.
    #[must_use]
    pub fn held(&self) -> (u64, u64) {
        (
            self.kept.as_ref().map_or(0, Kept::held),
            self.blocks.as_ref().map_or(0, Blocks::held),
        )
    }

    /// After a present with `draws` draws: lets everything go when the game has left a level.
    pub fn present(&mut self, now_us: u64, frame: u32, draws: u32, be: &Backend) {
        let (whole, blocks) = self.held();
        let Some(levels) = self.levels.as_mut().filter(|_| be.geom_reset.is_some()) else {
            return;
        };
        let left = levels.present(now_us, frame, draws, whole + blocks, || {
            let u = Use::default();
            let u = self.kept.as_ref().map_or(u, |k| k.in_use(u, frame));
            self.blocks.as_ref().map_or(u, |b| b.in_use(u, frame))
        });
        if let Some(left) = left {
            self.reset(frame, left.name(), be);
        }
    }

    /// Lets everything go and has the backend pack its heap.
    pub fn reset(&mut self, frame: u32, why: &str, be: &Backend) {
        let (whole, blocks) = self.held();
        self.give_back(be);
        if let Some(reset) = be.geom_reset {
            // SAFETY: nothing refers to its handles any more.
            unsafe { reset(be.user) };
        }
        if let Some(levels) = &mut self.levels {
            levels.reset(frame);
        }
        let mb = |bytes: u64| bytes as f64 / f64::from(1 << 20);
        eprintln!(
            "[rsx engine] geometry cache reset ({why}): dropped {:.1} MB full + {:.1} MB blocks",
            mb(whole),
            mb(blocks)
        );
    }

    /// As new: for the end of the backend, or frames that count from 0 again.
    pub fn clear(&mut self, be: &Backend) {
        self.give_back(be);
        if let Some(levels) = &mut self.levels {
            *levels = Levels::default();
        }
    }

    fn give_back(&mut self, be: &Backend) {
        if let Some(blocks) = &mut self.blocks {
            blocks.clear(be);
        }
        if let Some(kept) = &mut self.kept {
            kept.clear(be);
        }
    }
}
