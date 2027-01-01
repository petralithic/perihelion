//! Draws that wait for whether earlier ones were seen (`rsx::draw::engine::visible`), decided by the GPU.
//!
//! Counted draws run in an occlusion query, a new one at each report, each clear of the count and each render
//! pass. A report is the run of queries since the last clear. Before the next pass begins, the counts are copied
//! to a buffer and a small program (`spv/visible.comp`) writes 0 or 1 as the instance count of the report's
//! draws: indirect ones, whose other words the CPU fills in as it records them. Conditional rendering would do
//! the same, and MoltenVK has none.
//!
//! What isn't known in time is drawn: a report in the same pass, one with more draws than it has [`LANES`], or
//! one too old.

use super::Engine;
use crate::rsx::be_proxy::backend::visibility as say;
use crate::rsx::vulkan::batches::{self, recording};
use crate::rsx::vulkan::memory::{Buffer, Memory, memory};
use crate::rsx::vulkan::module;
use ash::vk::{self, BufferUsageFlags as Usage};
use std::ops::Range;
use std::slice::from_ref;

/// The rings: as in `visible.comp`. MoltenVK has room for 8192 queries in all.
const QUERIES: u32 = 8192;
const REPORTS: u32 = 8192;
/// Draws a report has room for.
const LANES: u32 = 4;
/// A `VkDrawIndexedIndirectCommand`, which begins as the one without indices does: count, instances.
const WORDS: u32 = 5;
/// Queries made ready at a time, and kept ready ahead of the next.
const AHEAD: u32 = 2048;
/// Reports whose room is taken again together, once the GPU is done with the last batch that used one.
const CHUNK: u32 = 1024;
const CHUNKS: usize = (REPORTS / CHUNK) as usize;
/// A count is 64 bits: MoltenVK 1.4.2 copies 32-bit ones only where the pool's first queries, not the ones
/// copied, are ready, and the rest stay as they were.
const COUNT_BYTES: u64 = 8;
/// The program's group.
const GROUP: u32 = 64;

/// A report the draws can wait for, or not when `id` is 0.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Report {
    id: u32,
    /// Its place, counted on and on.
    at: u64,
    lanes: u32,
}

/// Which query and which report comes next. Queries and reports are counted on and on; their places in the
/// rings are the remainders.
#[derive(Default)]
struct Book {
    counting: bool,
    /// The next query, and whether the one before it is still open.
    next: u64,
    open: bool,
    /// Queries reset so far, and those whose counts were copied.
    ready: u64,
    copied: u64,
    /// The first query since the last clear, and whether a draw since then went uncounted.
    since: u64,
    lost: bool,
    /// Nothing was cleared since the last report. A title clears before it counts the next object, so what it
    /// draws until then is not counted, only lost.
    told: bool,
    /// Reports so far, and those the program has done.
    reports: u64,
    done: u64,
    /// By place.
    book: Vec<Report>,
    /// What the draws wait for.
    wait: Report,
}

impl Book {
    /// Whether a query has to be opened for the next draw, and which.
    fn query(&mut self) -> Option<u32> {
        if !self.counting || self.open {
            return None;
        }
        if self.told || self.next == self.ready {
            self.lost = true;
            return None;
        }
        self.open = true;
        self.next += 1;
        Some(((self.next - 1) % u64::from(QUERIES)) as u32)
    }

    /// The open query, which ends.
    fn shut(&mut self) -> Option<u32> {
        std::mem::take(&mut self.open).then(|| ((self.next - 1) % u64::from(QUERIES)) as u32)
    }

    const fn clear(&mut self) {
        self.since = self.next;
        self.lost = false;
        self.told = false;
    }

    /// The place of report `id`, and its first query and how many. None when the count isn't whole.
    fn report(&mut self, id: u32) -> Option<(u32, [u32; 2])> {
        self.told = true;
        let n = self.next - self.since;
        // As many queries again are still to come before the ring takes one of these.
        if self.lost || n > u64::from(QUERIES - 2 * AHEAD) {
            return None;
        }
        let at = self.reports;
        self.reports += 1;
        let place = (at % u64::from(REPORTS)) as usize;
        if self.book.len() <= place {
            self.book.resize(place + 1, Report::default());
        }
        self.book[place] = Report { id, at, lanes: 0 };
        let first = (self.since % u64::from(QUERIES)) as u32;
        Some((place as u32, [first, n as u32]))
    }

    /// The draws from here on wait for report `id`, or for none.
    fn wait(&mut self, id: u32) {
        // Numbers and places go up together, but for the reports that weren't whole.
        let from = self.reports.saturating_sub(u64::from(REPORTS - CHUNK));
        let (mut low, mut high) = (from, self.reports);
        while low < high {
            let mid = low.midpoint(high);
            let r = self.book[(mid % u64::from(REPORTS)) as usize];
            if r.id < id { low = mid + 1 } else { high = mid }
        }
        let found = (id != 0 && low < self.reports)
            .then(|| self.book[(low % u64::from(REPORTS)) as usize])
            .filter(|r| r.id == id);
        self.wait = found.unwrap_or_default();
    }

    /// Room among the report's draws for `n` more: the first one's number. None when they are just made.
    fn lanes(&mut self, n: u32) -> Option<u32> {
        let w = self.wait;
        if w.id == 0 || w.at >= self.done {
            return None;
        }
        // The ring may have taken its place since.
        if w.at + u64::from(REPORTS - CHUNK) < self.reports {
            return None;
        }
        let place = (w.at % u64::from(REPORTS)) as u32;
        let r = &mut self.book[place as usize];
        if r.lanes + n > LANES {
            return None;
        }
        r.lanes += n;
        Some(place * LANES + r.lanes - n)
    }

    /// Outside a pass: the queries to reset, those to copy and the reports to work out, by their numbers.
    fn settle(&mut self) -> [Range<u64>; 3] {
        let pending = self.done < self.reports;
        // Nobody asked for those before the last clear.
        let from = if pending {
            self.copied
        } else {
            self.copied.max(self.since)
        };
        let copy = from..if pending { self.next } else { from };
        let work = self.done..self.reports;
        (self.copied, self.done) = (copy.end, work.end);
        // One is only made ready again once its last count was copied.
        let most = (self.copied + u64::from(QUERIES)).min(self.since + u64::from(QUERIES));
        let want = (self.next + u64::from(AHEAD)).min(most);
        // Not a few at every pass.
        let reset = if want > self.ready + u64::from(AHEAD / 2) {
            self.ready..want.min(self.next + u64::from(2 * AHEAD))
        } else {
            self.ready..self.ready
        };
        self.ready = reset.end;
        [reset, copy, work]
    }
}

/// A run of numbers as the one or two runs of a ring `of` places.
fn runs(r: &Range<u64>, of: u32) -> impl Iterator<Item = (u32, u32)> + use<> {
    let (from, n) = ((r.start % u64::from(of)) as u32, (r.end - r.start) as u32);
    let first = n.min(of - from);
    [(from, first), (0, n - first)]
        .into_iter()
        .filter(|&(_, n)| n != 0)
}

/// What it takes on the GPU.
struct Gpu {
    queries: vk::QueryPool,
    counts: Buffer,
    /// Mapped.
    reports: Buffer,
    /// Mapped: the draws, [`LANES`] to a report.
    draws: Buffer,
    shader: vk::ShaderModule,
    layouts: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
}

impl Gpu {
    fn new(d: &ash::Device, m: &Memory) -> Result<Self, vk::Result> {
        let mut g = Self {
            queries: vk::QueryPool::null(),
            counts: Buffer::default(),
            reports: Buffer::default(),
            draws: Buffer::default(),
            shader: vk::ShaderModule::null(),
            layouts: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
        };
        // SAFETY: the engine's live device.
        match unsafe { g.make(d, m) } {
            Ok(()) => Ok(g),
            Err(why) => {
                // SAFETY: nothing has used it.
                unsafe { g.close(d, m) };
                Err(why)
            }
        }
    }

    /// # Safety
    /// The device is live.
    unsafe fn make(&mut self, d: &ash::Device, m: &Memory) -> Result<(), vk::Result> {
        let stored = Usage::STORAGE_BUFFER;
        let words = |n: u32| u64::from(n) * 4;
        self.counts = m.buffer(
            u64::from(QUERIES) * COUNT_BYTES,
            stored | Usage::TRANSFER_DST,
            false,
        )?;
        self.reports = m.buffer(words(REPORTS * 2), stored, true)?;
        let draws = words(REPORTS * LANES * WORDS);
        self.draws = m.buffer(draws, stored | Usage::INDIRECT_BUFFER, true)?;
        // The GPU and the CPU write words side by side: neither may flush the other's.
        if self.draws.coherent == 0 || self.reports.coherent == 0 {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        let stage = vk::ShaderStageFlags::COMPUTE;
        let bindings: [_; 3] = std::array::from_fn(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(stage)
        });
        let which = vk::PushConstantRange::default().stage_flags(stage).size(8);
        let size = vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(3);
        // SAFETY: the caller's contract; the infos borrow live locals.
        unsafe {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::OCCLUSION)
                .query_count(QUERIES);
            self.queries = d.create_query_pool(&info, None)?;
            self.shader = module(d, include_bytes!("../spv/visible.comp.spv"))?;
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            self.layouts = d.create_descriptor_set_layout(&info, None)?;
            let info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(from_ref(&self.layouts))
                .push_constant_ranges(from_ref(&which));
            self.layout = d.create_pipeline_layout(&info, None)?;
            let program = vk::PipelineShaderStageCreateInfo::default()
                .stage(stage)
                .module(self.shader)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(program)
                .layout(self.layout);
            let made = d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
            self.pipeline = made.map_err(|(_, why)| why)?[0];
            let info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(from_ref(&size));
            self.pool = d.create_descriptor_pool(&info, None)?;
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.pool)
                .set_layouts(from_ref(&self.layouts));
            self.set = d.allocate_descriptor_sets(&info)?[0];
            let buffers = [&self.counts, &self.reports, &self.draws].map(|b| {
                vk::DescriptorBufferInfo::default()
                    .buffer(b.buffer)
                    .range(vk::WHOLE_SIZE)
            });
            let writes: [_; 3] = std::array::from_fn(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(from_ref(&buffers[i]))
            });
            d.update_descriptor_sets(&writes, &[]);
        }
        Ok(())
    }

    /// # Safety
    /// The device is live, and done with it.
    unsafe fn close(self, d: &ash::Device, m: &Memory) {
        // SAFETY: the caller's contract; null ones are ignored.
        unsafe {
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.layouts, None);
            d.destroy_shader_module(self.shader, None);
            d.destroy_query_pool(self.queries, None);
        }
        for b in [self.counts, self.reports, self.draws] {
            m.destroy_buffer(b);
        }
    }

    /// Fills `words` in from word `at` of a mapped buffer.
    fn put(b: &Buffer, at: u32, words: &[u32]) {
        debug_assert!((u64::from(at) + words.len() as u64) * 4 <= b.size);
        // SAFETY: within the mapped buffer; the GPU writes only the words left out here.
        unsafe {
            let to = b.at.cast::<u32>().add(at as usize);
            to.copy_from_nonoverlapping(words.as_ptr(), words.len());
        }
    }

    /// # Safety
    /// `cmd` is being recorded, outside a pass.
    unsafe fn settle(&self, d: &ash::Device, cmd: vk::CommandBuffer, what: &[Range<u64>; 3]) {
        use vk::{AccessFlags as To, PipelineStageFlags as At};
        let [reset, copy, work] = what;
        let whole = |b: &Buffer, from, to| {
            vk::BufferMemoryBarrier::default()
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(b.buffer)
                .size(vk::WHOLE_SIZE)
                .src_access_mask(from)
                .dst_access_mask(to)
        };
        let none = vk::DependencyFlags::empty();
        // SAFETY: the caller's contract; the queries copied have ended, and those reset were copied.
        unsafe {
            for (at, n) in runs(copy, QUERIES) {
                let flags = vk::QueryResultFlags::WAIT | vk::QueryResultFlags::TYPE_64;
                let to = self.counts.buffer;
                d.cmd_copy_query_pool_results(
                    cmd,
                    self.queries,
                    at,
                    n,
                    to,
                    u64::from(at) * COUNT_BYTES,
                    COUNT_BYTES,
                    flags,
                );
            }
            if work.start != work.end {
                let copied = whole(&self.counts, To::TRANSFER_WRITE, To::SHADER_READ);
                let (from, to) = (At::TRANSFER, At::COMPUTE_SHADER);
                d.cmd_pipeline_barrier(cmd, from, to, none, &[], &[copied], &[]);
                let point = vk::PipelineBindPoint::COMPUTE;
                d.cmd_bind_pipeline(cmd, point, self.pipeline);
                d.cmd_bind_descriptor_sets(cmd, point, self.layout, 0, &[self.set], &[]);
                // The program wraps.
                let first = (work.start % u64::from(REPORTS)) as u32;
                let n = (work.end - work.start) as u32;
                let which = [first, n].map(u32::to_ne_bytes);
                let stage = vk::ShaderStageFlags::COMPUTE;
                d.cmd_push_constants(cmd, self.layout, stage, 0, which.as_flattened());
                d.cmd_dispatch(cmd, n.div_ceil(GROUP), 1, 1);
                let made = whole(&self.draws, To::SHADER_WRITE, To::INDIRECT_COMMAND_READ);
                let (from, to) = (At::COMPUTE_SHADER, At::DRAW_INDIRECT);
                d.cmd_pipeline_barrier(cmd, from, to, none, &[], &[made], &[]);
            }
            for (at, n) in runs(reset, QUERIES) {
                d.cmd_reset_query_pool(cmd, self.queries, at, n);
            }
        }
    }
}

/// A draw that waits: where its words are.
#[derive(Clone, Copy)]
pub struct Waits {
    draws: vk::Buffer,
    lane: u32,
}

impl Waits {
    pub fn at(self, piece: u32) -> (vk::Buffer, u64) {
        (
            self.draws,
            u64::from(self.lane + piece) * u64::from(WORDS * 4),
        )
    }
}

#[derive(Default)]
pub struct Visible {
    book: Book,
    /// Some(None) when it couldn't be made: nothing waits then.
    gpu: Option<Option<Gpu>>,
    /// The last batch that used each chunk of the reports.
    used: [u64; CHUNKS],
    /// Draws recorded, ever.
    pub(super) recorded: u64,
    /// Draws that waited since the last look, and those that should have but were just made.
    pub waited: u64,
    pub made: u64,
}

impl Visible {
    /// # Safety
    /// The device is live, and done with it.
    pub(super) unsafe fn close(self, d: &ash::Device) {
        if let (Some(Some(g)), Some(m)) = (self.gpu, memory()) {
            // SAFETY: the caller's contract.
            unsafe { g.close(d, &m) };
        }
    }

    /// A draw wasn't recorded: if it is counted, the count isn't whole.
    pub(super) const fn lost(&mut self) {
        self.book.lost |= self.book.counting;
    }

    /// Room for `n` draws that wait for the report they are to, if they can.
    pub(super) fn waits(&mut self, n: u32) -> Option<Waits> {
        if self.book.wait.id == 0 {
            return None;
        }
        let Some(Some(gpu)) = &self.gpu else {
            return None;
        };
        let Some(lane) = self.book.lanes(n) else {
            self.made += 1;
            return None;
        };
        self.waited += 1;
        self.used[(lane / LANES / CHUNK) as usize] = batches::number();
        Some(Waits {
            draws: gpu.draws.buffer,
            lane,
        })
    }

    /// The words of piece `piece`, but for the one the GPU writes: `count` vertices or indices, then the first
    /// index or vertex, the first vertex and the first instance.
    pub(super) fn fill(&self, w: Waits, piece: u32, count: u32, rest: [u32; 3]) {
        if let Some(Some(gpu)) = &self.gpu {
            let at = (w.lane + piece) * WORDS;
            Gpu::put(&gpu.draws, at, &[count]);
            Gpu::put(&gpu.draws, at + 2, &rest);
        }
    }
}

impl Engine {
    /// The backend's entry: `what` of [`say`].
    pub(super) fn visibility(&mut self, what: u32, arg: u32) {
        if matches!(self.visible.gpu, Some(None)) {
            return;
        }
        if self.visible.gpu.is_none() {
            let made = memory().map(|m| Gpu::new(&self.device, &m));
            let made = made.and_then(|g| {
                g.inspect_err(|why| {
                    eprintln!("[RSX vulkan] engine: visibility isn't counted ({why})");
                })
                .ok()
            });
            self.visible.gpu = Some(made);
        }
        if what != say::WAIT {
            self.shut_query();
        }
        let v = &mut self.visible;
        match what {
            say::COUNT => v.book.counting = arg != 0,
            say::CLEAR => v.book.clear(),
            say::LOST => v.book.lost = true,
            say::REPORT => {
                if v.book.reports.is_multiple_of(CHUNK.into()) && !Self::chunk_free(v) {
                    return;
                }
                if let (Some((place, run)), Some(Some(gpu))) = (v.book.report(arg), &v.gpu) {
                    v.used[(place / CHUNK) as usize] = batches::number();
                    Gpu::put(&gpu.reports, place * 2, &run);
                }
            }
            say::WAIT => v.book.wait(arg),
            _ => {}
        }
    }

    /// Whether the GPU is done with the reports whose places come next.
    fn chunk_free(v: &Visible) -> bool {
        let next = v.book.reports;
        if next < REPORTS.into() {
            return true;
        }
        let used = v.used[(next % u64::from(REPORTS)) as usize / CHUNK as usize];
        if used >= batches::oldest() {
            batches::reclaim();
        }
        used < batches::oldest()
    }

    /// Before a draw, in its pass.
    pub(super) fn open_query(&mut self) {
        let Some(query) = self.visible.book.query() else {
            return;
        };
        if let (Some(Some(gpu)), Some(now)) = (&self.visible.gpu, recording()) {
            let any = vk::QueryControlFlags::empty();
            // SAFETY: the pass is open in this batch, and the query ready.
            unsafe {
                self.device
                    .cmd_begin_query(now.cmd, gpu.queries, query, any);
            }
        }
    }

    /// The draws since [`Self::open_query`] are one count. A query ends in the pass it began in.
    pub(super) fn shut_query(&mut self) {
        let Some(query) = self.visible.book.shut() else {
            return;
        };
        if let (Some(Some(gpu)), Some(now)) = (&self.visible.gpu, recording()) {
            // SAFETY: it began in the open pass, which is in this batch.
            unsafe { self.device.cmd_end_query(now.cmd, gpu.queries, query) };
        }
    }

    /// Before a pass begins, after the last one ended: the reports so far are worked out.
    ///
    /// # Safety
    /// `cmd` is the open batch's, outside a pass.
    pub(super) unsafe fn settle_visible(&mut self, cmd: vk::CommandBuffer) {
        if let Some(Some(gpu)) = &self.visible.gpu {
            let what = self.visible.book.settle();
            // SAFETY: the caller's contract.
            unsafe { gpu.settle(&self.device, cmd, &what) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn book() -> Book {
        let mut b = Book {
            counting: true,
            ..Book::default()
        };
        let [reset, copy, work] = b.settle();
        assert_eq!((reset, copy, work), (0..u64::from(AHEAD), 0..0, 0..0));
        b
    }

    #[test]
    fn a_draw_waits_once_its_report_is_worked_out() {
        let mut b = book();
        b.clear();
        assert_eq!(b.query(), Some(0));
        assert_eq!(b.query(), None, "one goes on");
        assert_eq!(b.shut(), Some(0));
        assert_eq!(b.report(1), Some((0, [0, 1])));
        // A pass that ends in between makes a count two queries.
        b.clear();
        assert_eq!((b.query(), b.shut()), (Some(1), Some(1)));
        assert_eq!((b.query(), b.shut()), (Some(2), Some(2)));
        assert_eq!(b.report(2), Some((1, [1, 2])));
        b.wait(2);
        assert_eq!(b.lanes(1), None, "still in the pass that counts");
        assert_eq!(b.settle()[1..], [0..3, 0..2]);
        assert_eq!((b.lanes(1), b.lanes(2)), (Some(LANES), Some(LANES + 1)));
        assert_eq!(b.lanes(2), None, "no room");
        assert_eq!(b.lanes(1), Some(LANES + 3));
        b.wait(1);
        assert_eq!(b.lanes(1), Some(0));
        b.wait(3);
        assert_eq!(b.lanes(1), None, "never counted");
        b.wait(0);
        assert_eq!(b.lanes(1), None);
        assert_eq!(b.settle()[1..], [3..3, 2..2], "nothing new");
    }

    #[test]
    fn nothing_is_counted_between_a_report_and_the_next_clear() {
        let mut b = book();
        b.clear();
        assert_eq!((b.query(), b.shut()), (Some(0), Some(0)));
        assert_eq!(b.report(1), Some((0, [0, 1])));
        assert_eq!(b.report(2), Some((1, [0, 1])), "the same count");
        assert_eq!(b.query(), None);
        assert_eq!(b.report(3), None, "it misses a draw");
        b.clear();
        assert_eq!(b.query(), Some(1));
    }

    #[test]
    fn an_empty_count_is_a_report_of_nothing() {
        let mut b = book();
        b.clear();
        assert_eq!(b.report(5), Some((0, [0, 0])));
        b.settle();
        b.wait(5);
        assert_eq!(b.lanes(1), Some(0));
    }

    #[test]
    fn a_count_that_ran_out_of_queries_is_not_believed() {
        let mut b = book();
        for _ in 0..AHEAD {
            assert!(b.query().is_some());
            b.shut();
        }
        b.clear();
        assert_eq!(b.query(), None);
        assert_eq!(b.report(1), None);
        b.clear();
        b.settle();
        assert_eq!(b.query(), Some(AHEAD));
        b.shut();
        assert_eq!(b.report(2), Some((0, [AHEAD, 1])));
    }

    #[test]
    fn a_count_that_misses_a_draw_is_not_believed() {
        let mut v = Visible::default();
        v.lost();
        assert!(!v.book.lost, "nothing is counted");
        v.book = book();
        v.book.clear();
        v.lost();
        assert_eq!(v.book.report(1), None);
        v.book.clear();
        assert_eq!(v.book.report(2), Some((0, [0, 0])));
    }

    #[test]
    fn counting_without_a_report_ends_with_the_next_clear() {
        let mut b = book();
        for _ in 0..3 * QUERIES {
            b.query();
            b.shut();
            b.settle();
        }
        assert_eq!(b.query(), None, "all used, and kept for a report");
        assert_eq!(b.report(1), None);
        b.clear();
        b.settle();
        let query = b.query().expect("free again");
        b.shut();
        assert_eq!(b.report(2), Some((0, [query, 1])));
    }

    #[test]
    fn the_rings_go_round() {
        let mut b = book();
        for id in 1..=3 * REPORTS {
            b.clear();
            assert!(b.query().is_some(), "{id}");
            b.shut();
            let (place, [_, n]) = b.report(id).expect("whole");
            assert_eq!((place, n), ((id - 1) % REPORTS, 1));
            if id % 700 != 0 {
                continue;
            }
            let [reset, copy, work] = b.settle();
            assert_eq!(copy.end, u64::from(id));
            assert_eq!(work.end, u64::from(id));
            // A place is ready again only after its count was copied.
            assert!(reset.end <= copy.end + u64::from(QUERIES));
            assert!(b.ready >= b.next + 700);
            b.wait(id - 650);
            assert_eq!(b.lanes(1), Some((id - 651) % REPORTS * LANES));
            if id > REPORTS {
                b.wait(id - REPORTS + CHUNK / 2);
                assert_eq!(b.lanes(1), None, "about to be taken");
            }
        }
    }

    #[test]
    fn a_run_wraps_into_two() {
        let all = |r| runs(&r, 8).collect::<Vec<_>>();
        assert_eq!(all(3..3), []);
        assert_eq!(all(3..6), [(3, 3)]);
        assert_eq!(all(14..18), [(6, 2), (0, 2)]);
        assert_eq!(all(8..16), [(0, 8)]);
    }
}
