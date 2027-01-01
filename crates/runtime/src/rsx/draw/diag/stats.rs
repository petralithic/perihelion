//! `RSX_ENG_STATS=1`: where the draws go. A draw can end early on ten paths, and a frame of
//! thousands of them that shows nothing looks the same whichever took them.

use std::fmt::Write;

use super::counts::{Counts, OUTCOMES, STAGES};

/// What the engine holds now.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Held {
    pub geom_bytes: u64,
    pub block_bytes: u64,
    pub textures: u32,
    pub max_textures: u32,
    pub surfaces: u32,
    pub depths: u32,
}

/// The write watch's counts since the last report.
#[derive(Clone, Copy, Debug, Default)]
pub struct Watch {
    pub polls: u64,
    pub poll_us: u64,
    pub pages: u64,
    pub heap_polls: u64,
    pub heap_us: u64,
    pub heap_mb: u32,
    pub range_us: [u64; 3],
    pub first_checks: u64,
    /// Windows only.
    pub calls: u64,
    pub heap_calls: u64,
    pub heap_pages: u64,
}

/// The counts and the tick of the last report.
#[derive(Debug, Default)]
pub struct Stats {
    counts: Counts,
    tick: u64,
}

impl Stats {
    pub fn report(&mut self, now: u64, counts: Counts, held: &Held, ww: &Watch) -> String {
        let c = counts.since(std::mem::replace(&mut self.counts, counts));
        let window = now.wrapping_sub(std::mem::replace(&mut self.tick, now));
        let first = window == now;
        lines(&c, held, ww, (!first).then_some(window)).unwrap_or_default()
    }
}

fn lines(
    c: &Counts,
    held: &Held,
    ww: &Watch,
    window: Option<u64>,
) -> Result<String, std::fmt::Error> {
    let share = |part: u64, of: u64| 100.0 * part as f64 / of.max(1) as f64;
    let mb = |bytes: u64| bytes as f64 / 1_048_576.0;
    let mcyc = |ticks: u64| ticks as f64 / 1e6;
    let ms = |us: u64| us as f64 / 1e3;
    let mut s = String::from("[rsx engine] draws:");
    for (name, n) in OUTCOMES.iter().zip(c.outcome) {
        write!(s, " {name}={n}")?;
    }
    let total: u64 = c.stage_ticks.iter().sum();
    if total != 0 && c.calls != 0 {
        let per_draw = total as f64 / c.calls as f64 / 1000.0;
        write!(
            s,
            "\n[rsx engine] draw end: {} calls, {per_draw:.2} kcycles each",
            c.calls
        )?;
        if let Some(window) = window {
            write!(s, " [{:.0}% of the thread]", share(total, window))?;
        }
        s.push(':');
        for (name, ticks) in STAGES.iter().zip(c.stage_ticks) {
            write!(s, " {name} {:.0}%", share(ticks, total))?;
        }
    }
    write!(
        s,
        "\n[rsx engine] geometry cache: {} hits, {} misses, {} uncacheable, {:.1} MB held, {} let go\
         \n[rsx engine] geometry misses: new {}, changed {}, promoted {}, no-content {}; {:.1} MB converted\
         \n[rsx engine] vertex blocks: {} hits, {} builds, {} grown, {} written to, of those {} kept, {} fell back; \
         {:.1} MB converted, {:.1} MB held",
        c.geom_hits,
        c.geom_misses,
        c.geom_uncached,
        mb(held.geom_bytes),
        c.geom_swept,
        c.geom_new,
        c.geom_changed,
        c.geom_promoted,
        c.geom_unreadable,
        mb(c.geom_bytes),
        c.block_hits,
        c.block_builds,
        c.block_grown,
        c.block_rewritten,
        c.block_alike,
        c.block_fallback,
        mb(c.block_bytes),
        mb(held.block_bytes),
    )?;
    let per = |n: u64, of: u64| if of == 0 { 0.0 } else { n as f64 / of as f64 };
    write!(
        s,
        "\n[rsx engine] textures: {} lookups, {}/{} cached, {} evicted; \
         {} hashes {:.1} MB {:.1} Mcyc, {} uploads {:.1} Mcyc; {} units kept, {} resolved\
         \n[rsx engine] targets: {} colour, {} depth; depth snapshots {}, depth-as-colour builds {}\
         \n[rsx engine] constants: {} of the draws saw uploads, {:.1} slots each",
        c.tex_lookups,
        held.textures,
        held.max_textures,
        c.tex_evicted,
        c.tex_hashes,
        mb(c.tex_hash_bytes),
        mcyc(c.tex_hash_ticks),
        c.tex_uploads,
        mcyc(c.tex_upload_ticks),
        c.units_kept,
        c.units_resolved,
        held.surfaces,
        held.depths,
        c.depth_snapshots,
        c.depth_as_color,
        c.const_draws,
        per(c.const_slots, c.const_draws),
    )?;
    let [a, b, d] = ww.range_us.map(ms);
    write!(
        s,
        "\n[rsx engine] write watch: {} polls {:.1} ms, {} pages written; skipped hashing {} texture \
         and {} geometry checks\
         \n[rsx engine] write watch split: {} heap polls {:.1} ms (span {} MB); full polls by range \
         {a:.1} / {b:.1} / {d:.1} ms; {} chunks read at their first check\
         \n[rsx engine] write watch calls: {} in all; {} in heap polls, which found {} pages",
        ww.polls,
        ms(ww.poll_us),
        ww.pages,
        c.tex_unwritten,
        c.geom_unwritten,
        ww.heap_polls,
        ms(ww.heap_us),
        ww.heap_mb,
        ww.first_checks,
        ww.calls,
        ww.heap_calls,
        ww.heap_pages,
    )?;
    Ok(s)
}
