//! The index lists of a frame that more than one of its draws may use, swapped once and kept on the GPU.
//!
//! The render thread names them (`draw::geometry::lists`): the upper half of a name is its frame's number, and
//! the first name of another frame ends the last. The lists lie in pages, each of one frame's, which are
//! filled again once the last batch that drew from them is done.

use crate::rsx::index::swap16;
use crate::rsx::vulkan::geometry::Host;
use crate::rsx::vulkan::memory::Buffer;
use ash::vk;

const PAGE: u64 = 1 << 20;
/// The render thread names 8 MB a frame at most, and three or four frames are on their way.
const MOST: usize = 40;
/// A page not filled for this many frames goes.
const IDLE: u32 = 120;

/// `RSX_INDEX_LISTS=0`: each draw brings its indices.
pub(super) fn wanted() -> bool {
    super::is_on("RSX_INDEX_LISTS")
}

struct Page {
    buffer: Buffer,
    used: u64,
    /// The last batch that draws from it.
    batch: u64,
    /// The frame it was last filled in.
    frame: u32,
}

/// A list where a draw takes it from.
#[derive(Clone, Copy, Debug)]
pub struct Kept {
    /// 16-bit indices in the host's order.
    pub at: *const u8,
    /// Null for one that found no room: its bytes are only at `at`.
    pub buffer: vk::Buffer,
    /// The first index in the buffer.
    pub first: u32,
    page: u32,
}

/// See the module's text.
#[derive(Default)]
pub struct Lists {
    pages: Vec<Page>,
    filling: usize,
    /// The upper half of the frame's names.
    frame: u32,
    /// By the lower half.
    lists: Vec<Option<Kept>>,
    /// Those without room on the GPU.
    here: Vec<Box<[u16]>>,
}

// SAFETY: the mappings are written and read on the backend's thread alone.
unsafe impl Send for Lists {}

impl Lists {
    /// A page with room for `bytes`.
    fn page(&mut self, bytes: u64, gpu: &impl Host) -> Option<usize> {
        let frame = self.frame;
        let fits = |p: &Page| p.frame == frame && p.used + bytes <= PAGE;
        if bytes > PAGE {
            return None;
        }
        if self.pages.get(self.filling).is_some_and(fits) {
            return Some(self.filling);
        }
        let oldest = gpu.oldest();
        let done = |p: &Page| p.frame != frame && p.batch < oldest;
        let i = self.pages.iter().position(done);
        let i = i.or_else(|| {
            let buffer = (self.pages.len() < MOST).then(|| gpu.chunk(PAGE))??;
            let (used, batch) = (0, 0);
            self.pages.push(Page {
                buffer,
                used,
                batch,
                frame,
            });
            Some(self.pages.len() - 1)
        })?;
        (self.pages[i].used, self.pages[i].frame) = (0, frame);
        self.filling = i;
        Some(i)
    }

    /// Keeps the big-endian indices in `from` as `name`.
    pub(super) fn keep(&mut self, name: u32, from: &[u8], gpu: &impl Host) -> Kept {
        let (frame, i) = (name >> 16, (name & 0xFFFF) as usize);
        if self.frame != frame {
            self.frame = frame;
            self.lists.clear();
            self.here.clear();
            let oldest = gpu.oldest();
            // The numbers have 16 bits.
            let idle = |p: &Page| (frame.wrapping_sub(p.frame) & 0xFFFF) > IDLE;
            let gone = self.pages.extract_if(.., |p| p.batch < oldest && idle(p));
            gone.for_each(|p| gpu.free(p.buffer));
        }
        let kept = if let Some(page) = self.page(from.len() as u64, gpu) {
            let p = &mut self.pages[page];
            let start = p.used as usize;
            p.used = (start + from.len()).next_multiple_of(4) as u64;
            // SAFETY: `page` found room for it in a mapped page, and no draw reads there yet.
            let to = unsafe {
                std::slice::from_raw_parts_mut(p.buffer.at.cast::<u8>().add(start), from.len())
            };
            swap16(to, from);
            Kept {
                at: to.as_ptr(),
                buffer: p.buffer.buffer,
                first: (start / 2) as u32,
                page: page as u32,
            }
        } else {
            let list = from.as_chunks().0.iter().map(|&i| u16::from_be_bytes(i));
            let list: Box<[u16]> = list.collect();
            let at = list.as_ptr().cast();
            self.here.push(list);
            Kept {
                at,
                buffer: vk::Buffer::null(),
                first: 0,
                page: 0,
            }
        };
        if self.lists.len() <= i {
            self.lists.resize(i + 1, None);
        }
        self.lists[i] = Some(kept);
        kept
    }

    /// The list kept as `name`.
    pub(super) fn find(&self, name: u32) -> Option<Kept> {
        let list = self.lists.get((name & 0xFFFF) as usize);
        *list.filter(|_| self.frame == name >> 16)?
    }

    /// `batch` draws from it.
    pub(super) fn drawn(&mut self, k: &Kept, batch: u64) {
        self.pages[k.page as usize].batch = batch;
    }

    /// Every page goes. The GPU uses none.
    pub(super) fn close(self, gpu: &impl Host) {
        self.pages.into_iter().for_each(|p| gpu.free(p.buffer));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rsx::vulkan::geometry::tests::Fake;

    /// A driver with `pages` left once the meshes have a chunk.
    fn with(pages: usize) -> Fake {
        Fake::new(64, pages + 1)
    }

    /// The first of a list's indices, `n` of them.
    fn read(k: Kept, n: usize) -> Vec<u16> {
        // SAFETY: the tests ask for as many as they kept.
        unsafe { std::slice::from_raw_parts(k.at.cast(), n) }.into()
    }

    #[test]
    fn a_list_is_found_until_the_next_frame() {
        let (gpu, mut l) = (with(1), Lists::default());
        l.keep(0x1_0001, &[0, 1, 0, 2, 1, 0], &gpu);
        l.keep(0x1_0002, &[0, 9], &gpu);
        let (a, b) = (l.find(0x1_0001).unwrap(), l.find(0x1_0002).unwrap());
        assert_eq!((read(a, 3), a.first), (vec![1, 2, 256], 0));
        assert_eq!((read(b, 1), b.first), (vec![9], 4));
        assert!(l.find(0x1_0003).is_none() && l.find(0x2_0001).is_none());
        l.keep(0x2_0002, &[0, 7], &gpu);
        assert!(l.find(0x1_0001).is_none() && l.find(0x2_0001).is_none());
    }

    #[test]
    fn a_page_waits_for_its_last_batch() {
        let (gpu, mut l) = (with(3), Lists::default());
        let mut keep = |name, from: &[u8], oldest, batch| {
            gpu.oldest.set(oldest);
            let k = l.keep(name, from, &gpu);
            l.drawn(&k, batch);
            k.at
        };
        let a = keep(0x1_0001, &[0, 1], 1, 5);
        let b = keep(0x2_0001, &[0, 2], 5, 6);
        assert_ne!(a, b, "batch 5 is not done");
        assert_eq!(a, keep(0x3_0001, &[0, 3], 6, 0));
        // A frame's own pages are never filled again in it, done or not.
        let c = keep(0x3_0002, &[0; PAGE as usize], 6, 0);
        assert!(c != a && c != b);
        assert_eq!(read(l.find(0x3_0001).unwrap(), 1), [3]);
    }

    #[test]
    fn idle_pages_go() {
        let (gpu, mut l) = (with(2), Lists::default());
        gpu.oldest.set(9);
        l.keep(0x1_0001, &[0; PAGE as usize], &gpu);
        l.keep(0x1_0002, &[0; PAGE as usize], &gpu);
        for frame in 2..=IDLE + 3 {
            l.keep(frame << 16 | 1, &[0, 1], &gpu);
        }
        assert_eq!((gpu.freed.get(), l.pages.len()), (1, 1));
        l.close(&gpu);
        assert_eq!(gpu.freed.get(), 2);
    }

    #[test]
    fn without_room_the_bytes_are_kept_here() {
        let (gpu, mut l) = (with(0), Lists::default());
        l.keep(0x1_0001, &[0, 1, 0, 2], &gpu);
        let long = l.keep(0x1_0002, &[0; PAGE as usize + 2], &gpu);
        let k = l.find(0x1_0001).unwrap();
        assert!(k.buffer == vk::Buffer::null() && read(k, 2) == [1, 2]);
        assert!(long.buffer == vk::Buffer::null());
    }
}
