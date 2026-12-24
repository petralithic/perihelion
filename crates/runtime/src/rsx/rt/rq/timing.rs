//! GPU times of the native tracer's work, for `PH_RT_LOG` (as Metal's command buffer times):
//! four timestamps a frame round the trace recorded into the backend's submit (start, after the
//! structures, after the shadow rays, after the GI rays), in a ring of [`SLOTS`] frames. A
//! slot is read back without waiting when it comes round again, by when its submit has long
//! finished; a slot whose results aren't ready yet is skipped, never waited for.

use ash::vk;

/// Frames of timestamps in the ring (more than the backend keeps in flight).
pub const SLOTS: usize = 4;
/// Timestamps a frame: start, structures built, shadow rays traced, GI rays traced.
const STAMPS: u32 = 4;

/// The three spans between a frame's four timestamps, in milliseconds: building, shadow rays,
/// GI rays. Ticks are `period_ns` nanoseconds; only the low `valid_bits` of each count, so a
/// span across the counter's wrap still comes out right.
#[must_use]
pub fn spans_ms(ts: [u64; 4], period_ns: f32, valid_bits: u32) -> [f32; 3] {
    let mask = if valid_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << valid_bits) - 1
    };
    let ms = |a: u64, b: u64| {
        #[allow(
            clippy::cast_precision_loss,
            reason = "a span of ticks is far below f32's exact range"
        )]
        let ticks = (b.wrapping_sub(a) & mask) as f32;
        ticks * period_ns / 1e6
    };
    [ms(ts[0], ts[1]), ms(ts[1], ts[2]), ms(ts[2], ts[3])]
}

/// The timestamp ring and the milliseconds gathered since the last [`GpuTimer::take`].
pub struct GpuTimer {
    pool: vk::QueryPool,
    period_ns: f32,
    valid_bits: u32,
    /// The slot this frame writes, and which slots hold a frame's timestamps.
    slot: usize,
    written: [bool; SLOTS],
    acc: [f32; 3],
}

impl GpuTimer {
    /// The ring on `dev`, for a queue whose timestamps have `valid_bits` bits of `period_ns`
    /// nanoseconds. `None` when the queue has no timestamps or the pool can't be made.
    #[must_use]
    pub fn new(dev: &ash::Device, period_ns: f32, valid_bits: u32) -> Option<Self> {
        if valid_bits == 0 || period_ns.is_nan() || period_ns <= 0.0 {
            return None;
        }
        let ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(STAMPS * SLOTS as u32);
        // SAFETY: a valid create info on a live device; destroyed in `destroy`.
        let pool = unsafe { dev.create_query_pool(&ci, None) }.ok()?;
        Some(Self {
            pool,
            period_ns,
            valid_bits,
            slot: 0,
            written: [false; SLOTS],
            acc: [0.0; 3],
        })
    }

    const fn first(&self) -> u32 {
        self.slot as u32 * STAMPS
    }

    /// Starts this frame's slot in `cmd`: the frame that last used it is read back (when its
    /// results are ready), the slot reset and the first timestamp written.
    ///
    /// # Safety
    /// `cmd` is recording on `dev`'s queue, outside a render pass.
    pub unsafe fn begin(&mut self, dev: &ash::Device, cmd: vk::CommandBuffer) {
        self.slot = (self.slot + 1) % SLOTS;
        if self.written[self.slot] {
            let mut ts = [0u64; 4];
            // SAFETY: the pool's queries for this slot; no wait (NOT_READY leaves it unread).
            if unsafe {
                dev.get_query_pool_results(
                    self.pool,
                    self.first(),
                    &mut ts,
                    vk::QueryResultFlags::TYPE_64,
                )
            }
            .is_ok()
            {
                for (a, s) in self
                    .acc
                    .iter_mut()
                    .zip(spans_ms(ts, self.period_ns, self.valid_bits))
                {
                    *a += s;
                }
            }
        }
        self.written[self.slot] = false;
        // SAFETY: the caller's contract; the queries are the pool's.
        unsafe {
            dev.cmd_reset_query_pool(cmd, self.pool, self.first(), STAMPS);
            dev.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                self.pool,
                self.first(),
            );
        }
    }

    /// Writes timestamp `k` (1 to 3) of this frame's slot once the work recorded before it is
    /// done; the slot holds a whole frame after the third.
    ///
    /// # Safety
    /// As [`Self::begin`], after it in the same command buffer.
    pub unsafe fn mark(&mut self, dev: &ash::Device, cmd: vk::CommandBuffer, k: u32) {
        debug_assert!((1..STAMPS).contains(&k));
        // SAFETY: the caller's contract.
        unsafe {
            dev.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.pool,
                self.first() + k,
            );
        }
        if k == STAMPS - 1 {
            self.written[self.slot] = true;
        }
    }

    /// Milliseconds of building, shadow rays and GI rays read back since the last call.
    pub fn take(&mut self) -> [f32; 3] {
        std::mem::take(&mut self.acc)
    }

    /// Frees the pool.
    ///
    /// # Safety
    /// The device has finished every command buffer that wrote it.
    pub unsafe fn destroy(&mut self, dev: &ash::Device) {
        // SAFETY: the caller's contract.
        unsafe { dev.destroy_query_pool(self.pool, None) };
        self.pool = vk::QueryPool::null();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Spans are differences of ticks times the period; a span across the counter's wrap
    /// (36 valid bits here) comes out as the ticks that really passed.
    #[test]
    fn spans_are_ticks_times_the_period_across_the_wrap() {
        let s = spans_ms([1_000, 3_001_000, 3_501_000, 4_501_000], 1.0, 64);
        assert_eq!(s, [3.0, 0.5, 1.0]);
        // NVIDIA's 1 ns ticks against AMD's 10 ns-ish ones: the period scales.
        let s = spans_ms([0, 100_000, 100_000, 200_000], 10.0, 64);
        assert_eq!(s, [1.0, 0.0, 1.0]);
        // The counter wraps 500 ticks after the first timestamp.
        let top = (1u64 << 36) - 500;
        let s = spans_ms([top, 1_000, 1_500, 2_500], 1.0, 36);
        assert!((s[0] - 0.0015).abs() < 1e-7, "across the wrap: {s:?}");
        assert!((s[1] - 0.0005).abs() < 1e-7, "{s:?}");
        assert!((s[2] - 0.001).abs() < 1e-7, "{s:?}");
    }

    /// Bits above the valid ones are noise and don't count.
    #[test]
    fn bits_above_the_valid_ones_are_ignored() {
        let noise = 0xff00_0000_0000_0000u64;
        assert_eq!(
            spans_ms([noise, 2_000_000, noise | 3_000_000, 3_000_000], 1.0, 56),
            [2.0, 1.0, 0.0]
        );
    }
}
