//! `RSX_HITCH=<ms>`: what the render thread did in each frame that took that long or longer.

use super::counts::{Counts, SUBMITTED};

/// Lines before it falls silent.
const LINES: u32 = 2000;

/// The host's cycle counter, which the engine's times are in: the TSC on x86-64, the virtual
/// counter on ARM64, else 0. `eng_cycles` in C reads the same one.
#[inline]
pub fn ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: every x86-64 has the instruction.
    unsafe {
        std::arch::x86_64::_rdtsc()
    }
    #[cfg(target_arch = "aarch64")]
    {
        let v: u64;
        // SAFETY: reads the counter, which every host lets user code do.
        unsafe { std::arch::asm!("mrs {}, cntvct_el0", out(reg) v, options(nomem, nostack)) };
        v
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    0
}

/// Ticks in a microsecond.
#[derive(Debug)]
pub enum Rate {
    /// ARM64 has it in a register.
    Exact(f64),
    /// Elsewhere it is measured over the frames themselves.
    Measured { per_us: Option<f64>, last: u64 },
}

impl Rate {
    #[must_use]
    pub fn new() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            let hz: u64;
            // SAFETY: as in `ticks`.
            unsafe { std::arch::asm!("mrs {}, cntfrq_el0", out(reg) hz, options(nomem, nostack)) };
            if hz != 0 {
                return Self::Exact(hz as f64 / 1e6);
            }
        }
        Self::Measured {
            per_us: None,
            last: 0,
        }
    }

    /// A frame of `us` ended at `now`.
    fn frame(&mut self, now: u64, us: u64) {
        if let Self::Measured { per_us, last } = self {
            // A shorter one measures badly, and in a longer one the machine may have slept.
            if *last != 0 && (1_001..1_000_000).contains(&us) {
                let one = now.wrapping_sub(*last) as f64 / us as f64;
                *per_us = Some(per_us.map_or(one, |r| r.mul_add(0.98, one * 0.02)));
            }
            *last = now;
        }
    }

    fn ms(&self, ticks: u64) -> f64 {
        let per_us = match self {
            Self::Exact(r) => *r,
            Self::Measured { per_us, .. } => per_us.unwrap_or(3000.0),
        };
        ticks as f64 / per_us / 1e3
    }
}

impl Default for Rate {
    fn default() -> Self {
        Self::new()
    }
}

/// Totals kept outside the engine, in microseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct Waits {
    /// The frame clock's drains of the FIFO and its presents.
    pub drain: u64,
    pub present: u64,
    /// The backend's waits on the GPU.
    pub gpu: u64,
}

#[derive(Debug, Default)]
pub struct Hitch {
    threshold_us: u64,
    rate: Rate,
    counts: Counts,
    waits: Waits,
    lines: u32,
}

impl Hitch {
    #[must_use]
    pub fn new(threshold_ms: u64) -> Self {
        Self {
            threshold_us: threshold_ms.saturating_mul(1000),
            ..Self::default()
        }
    }

    /// Frame `frame` ended at tick `now`, `us` after the one before. The line, if it was slow.
    pub fn frame(
        &mut self,
        frame: u32,
        us: u64,
        now: u64,
        counts: Counts,
        waits: Waits,
    ) -> Option<String> {
        self.rate.frame(now, us);
        let c = counts.since(std::mem::replace(&mut self.counts, counts));
        let was = std::mem::replace(&mut self.waits, waits);
        if us < self.threshold_us || self.lines == LINES {
            return None;
        }
        self.lines += 1;
        let ms = |ticks| self.rate.ms(ticks);
        let wait = |now: u64, was: u64| now.wrapping_sub(was) as f64 / 1e3;
        let (drain, present) = (
            wait(waits.drain, was.drain),
            wait(waits.present, was.present),
        );
        let whole = us as f64 / 1e3;
        Some(format!(
            "[hitch] frame {frame} {whole:.1} ms: {} draws, sink {:.1} ms, {} tex uploads {:.1} ms, \
             {} new pipelines {:.1} ms (backend {:.1}), {} new targets ({} depth) {:.1} ms, \
             {} snapshots {:.1} ms, GPU waits {:.1} ms | drain {drain:.1} ms, present {present:.1} ms, \
             idle {:.1} ms",
            c.outcome[SUBMITTED],
            ms(c.draw_ticks),
            c.tex_uploads,
            ms(c.tex_upload_ticks),
            c.pipelines,
            ms(c.pipeline_ticks),
            ms(c.pipeline_backend_ticks),
            c.color_targets,
            c.depth_targets,
            ms(c.target_ticks),
            c.depth_snapshots + c.depth_as_color,
            ms(c.snapshot_ticks),
            wait(waits.gpu, was.gpu),
            (whole - drain - present).max(0.0),
        ))
    }
}
