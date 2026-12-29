//! Geometry: from what a BEGIN/END group names to vertices and indices for the backend.
//!
//! - [`group`]: the batches and immediate vertices between BEGIN and END.
//! - [`guest`]: guest memory in the order the RSX reads it.
//! - [`streams`]: the bytes a draw's vertex arrays take.
//! - [`build`]: a draw converted from guest memory.
//! - [`elements`]: a draw's indices as elements of the arrays.
//! - [`blocks`]: arrays converted once and kept on the GPU, for every draw that reads them.
//! - [`kept`]: whole draws converted once, those no block serves.
//! - [`table`], [`heap`]: where both keep what they keep.
//! - [`levels`]: when to let all of it go.
//!
//! [`Geometry`] is all of it for the engine.

pub mod blocks;
pub mod build;
pub mod elements;
mod ffi;
pub mod group;
pub mod guest;
pub mod heap;
pub mod kept;
pub mod levels;
pub mod streams;
pub mod table;
#[cfg(test)]
mod tests;

use std::ffi::c_int;

use crate::rsx::be_proxy::backend::Backend;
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
    /// Big-endian 16-bit ones where the guest wrote them.
    Guest(*const u8),
    Elements(*const u32),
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

/// `RSX_ENG_GEOM_CACHE=0` leaves out both caches, `RSX_ENG_VBLOCK=0` the blocks. They hold
/// handles of the backend, so [`Self::clear`] comes before the end of either.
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
    pub fn new(caches: bool, blocks: bool, resets: bool) -> Self {
        Self {
            group: Group::default(),
            builder: Builder::default(),
            blocks: (caches && blocks).then(Blocks::default),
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
