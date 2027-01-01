//! What was asked for, and those that watch the engine. It tests [`g_rsx_diag`] before each call.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};

use super::counts::Counts;
use super::frame_log::FrameLog;
use super::hitch::{Hitch, Waits, ticks};
use super::pass_dump::PassDump;
use super::shader_dump::{self, Fragment};
use super::stats::{Held, Stats, Watch};
use super::units::Unbound;
use super::view::{Draw, Targets, View};
use super::{Config, flag};
use crate::rsx::writewatch as ww;

/// What was asked for ([`flag`]). 0 until the engine starts.
#[unsafe(no_mangle)]
pub static g_rsx_diag: AtomicU32 = AtomicU32::new(0);

/// The frame clock's microseconds draining the FIFO and presenting, which a port adds to.
#[unsafe(no_mangle)]
pub static g_rt_drain_total_us: AtomicU64 = AtomicU64::new(0);
#[unsafe(no_mangle)]
pub static g_rt_present_total_us: AtomicU64 = AtomicU64::new(0);
/// The Vulkan backend's microseconds waiting on the GPU.
#[unsafe(no_mangle)]
pub static g_rsx_gpu_wait_us: AtomicU64 = AtomicU64::new(0);

struct Diag {
    hitch: Mutex<Hitch>,
    stats: Mutex<Stats>,
    draws: Mutex<Draws>,
    shaders: Option<PathBuf>,
    failed_shaders: AtomicU32,
}

/// Those that see every draw.
struct Draws {
    passes: Option<PassDump>,
    frame: Option<FrameLog>,
    unbound: Option<Unbound>,
}

static DIAG: OnceLock<Diag> = OnceLock::new();

/// The walker's thread is the only one here, so nothing waits.
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Reads what is asked for, the first time.
pub fn start() {
    DIAG.get_or_init(|| {
        let config = Config::new(|k| std::env::var_os(k));
        let flags = config.flags();
        g_rsx_diag.store(flags, Relaxed);
        Diag {
            hitch: Mutex::new(Hitch::new(config.hitch_ms.unwrap_or(u64::MAX))),
            stats: Mutex::default(),
            draws: Mutex::new(Draws {
                passes: config.passes.map(PassDump::new),
                frame: config.frame_gate.map(FrameLog::new),
                unbound: (flags & flag::VERIFY_UNITS != 0).then(Unbound::default),
            }),
            shaders: config.shaders,
            failed_shaders: AtomicU32::new(0),
        }
    });
}

/// A draw about to go to the backend.
pub fn draw(v: &View, d: &Draw) {
    let Some(diag) = DIAG.get() else { return };
    let mut to = lock(&diag.draws);
    if let Some(p) = to.passes.as_mut().filter(|p| !p.done()) {
        p.draw(v, d);
    }
    if let Some(line) = to.frame.as_mut().and_then(|f| f.draw(v, d)) {
        eprintln!("{line}");
    }
    for line in to.unbound.as_mut().map_or_else(Vec::new, |u| u.draw(v, d)) {
        eprintln!("{line}");
    }
}

/// A clear about to go to the backend. `t` names a depth buffer only when that is cleared.
pub fn clear(v: &View, t: &Targets) {
    let Some(diag) = DIAG.get() else { return };
    if let Some(p) = lock(&diag.draws).passes.as_mut().filter(|p| !p.done()) {
        p.clear(v, t);
    }
}

/// The frame ends with colour target slot `shown`.
pub fn present(v: &View, shown: u32) {
    let Some(diag) = DIAG.get() else { return };
    let mut to = lock(&diag.draws);
    if let Some(p) = to.passes.as_mut().filter(|p| !p.done()) {
        p.present(v, shown);
    }
    if let Some(line) = to.frame.as_mut().and_then(|f| f.present(v.frame)) {
        eprintln!("{line}");
    }
}

/// Prints the counts since the last call.
pub fn report(held: &Held) {
    let Some(diag) = DIAG.get() else { return };
    let take = |c: &AtomicU64| c.swap(0, Relaxed);
    let watch = Watch {
        polls: take(&ww::g_rsx_ww_polls),
        poll_us: take(&ww::g_rsx_ww_poll_us),
        pages: take(&ww::g_rsx_ww_pages),
        heap_polls: take(&ww::g_rsx_ww_heap_polls),
        heap_us: take(&ww::g_rsx_ww_heap_us),
        heap_mb: ww::rsx_ww_heap_span_mb(),
        range_us: std::array::from_fn(|i| take(&ww::g_rsx_ww_range_us[i])),
        first_checks: take(&ww::g_rsx_ww_demand_pulls),
        calls: take(&ww::WW_CALLS),
        heap_calls: take(&ww::WW_HEAP_CALLS),
        heap_pages: take(&ww::WW_HEAP_PAGES),
    };
    let report = lock(&diag.stats).report(ticks(), Counts::now(), held, &watch);
    eprintln!("{report}");
    crate::rsx::ffi::rsx_fp_no_end_report();
}

/// A flip of the guest's, `us` after the one before.
pub fn frame(frame: u32, us: u64) {
    let Some(diag) = DIAG.get() else { return };
    let waits = Waits {
        drain: g_rt_drain_total_us.load(Relaxed),
        present: g_rt_present_total_us.load(Relaxed),
        gpu: g_rsx_gpu_wait_us.load(Relaxed),
    };
    if let Some(line) = lock(&diag.hitch).frame(frame, us, ticks(), Counts::now(), waits) {
        eprintln!("{line}");
    }
}

/// Whether to log one more mismatch of this kind, a bit of `RSX_ENG_VERIFY`: the first 40, then each
/// 500th.
pub fn verify_say(kind: u32) -> bool {
    static SEEN: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
    let n = SEEN[kind.trailing_zeros().min(3) as usize].fetch_add(1, Relaxed) + 1;
    n <= 40 || n.is_multiple_of(500)
}

/// A pipeline just made (`handle`, 0 when it failed) and the game's fragment program behind it.
pub fn shader_made(vs: &[u8], ps: &[u8], fp: Option<Fragment>, handle: u32) {
    let Some(diag) = DIAG.get() else { return };
    let Some(dir) = &diag.shaders else { return };
    if let Err(e) = shader_dump::write(dir, &diag.failed_shaders, handle, vs, ps, fp.as_ref()) {
        eprintln!("[rsx engine] shader dump to {}: {e}", dir.display());
    }
}
