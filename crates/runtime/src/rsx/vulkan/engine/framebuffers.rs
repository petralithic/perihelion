//! The draws' framebuffers, kept by what they are made of.

use crate::rsx::vulkan::batches::{Garbage, let_go};
use crate::rsx::vulkan::pipelines::TARGETS;
use ash::vk;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What a framebuffer is of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Key {
    pub pass: vk::RenderPass,
    /// The colours' views, then the depth's; null past the last.
    pub views: [vk::ImageView; TARGETS + 1],
    /// The engine objects they belong to, the depth's always last. A depth that is no object has a
    /// number past them all.
    pub objects: [u32; TARGETS + 1],
    pub size: [u32; 2],
    /// Colours.
    pub targets: u32,
}

/// More than these start over.
const MOST: usize = 64;

/// How many were made, for the stats.
pub static MADE: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
pub struct Framebuffers {
    all: Vec<(Key, vk::Framebuffer)>,
    /// Where the last one asked for is: most draws go on in the same pass.
    last: usize,
}

impl Framebuffers {
    /// The one of `key`, by `make` when there is none yet; null when it can't be made.
    pub fn get(
        &mut self,
        key: &Key,
        make: impl FnOnce(&Key) -> Option<vk::Framebuffer>,
    ) -> vk::Framebuffer {
        if let Some((_, f)) = self.all.get(self.last).filter(|(k, _)| k == key) {
            return *f;
        }
        if let Some(i) = self.all.iter().position(|(k, _)| k == key) {
            self.last = i;
            return self.all[i].1;
        }
        if self.all.len() >= MOST {
            self.clear();
        }
        MADE.fetch_add(1, Relaxed);
        let Some(f) = make(key) else {
            return vk::Framebuffer::null();
        };
        self.last = self.all.len();
        self.all.push((*key, f));
        f
    }

    /// Gives up those with engine object `object` in them; whether `open` was one. Only those: a level
    /// releases a few targets a frame, and starting over each time made some twenty framebuffers a
    /// frame in A Crack in Time's Axiom City.
    pub fn drop_using(&mut self, object: u32, open: vk::Framebuffer) -> bool {
        let mut was_open = false;
        self.all.retain(|&(k, f)| {
            let uses = k.objects.contains(&object);
            if uses {
                was_open |= f == open;
                let_go(Garbage::Framebuffer(f));
            }
            !uses
        });
        was_open
    }

    /// Gives them all up. A pass open in one goes on: they are destroyed once the GPU is done with them.
    pub fn clear(&mut self) {
        for (_, f) in self.all.drain(..) {
            let_go(Garbage::Framebuffer(f));
        }
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.all.len()
    }
}
